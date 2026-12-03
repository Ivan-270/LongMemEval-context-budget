"""Stream LongMemEval histories and evaluate retrieval at fixed token budgets."""
import argparse
from collections import Counter, deque
from contextlib import closing, nullcontext
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import resource
import sys
from time import perf_counter

import ijson
import numpy as np

from embedding import QWEN_MODEL, QWEN_REVISION, Embedder, EmbeddingCache
import retrieval_methods as retrieval

TYPES = ("knowledge-update", "temporal-reasoning", "multi-session")
BUDGETS = (256, 512, 1024, 2048, 4096, 8192)


def stream(path):
    with path.open("rb") as file:
        yield from ijson.items(file, "item")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def index_dataset(path, out):
    stat = path.stat()
    info = {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    manifest = out / "dataset.json"
    if manifest.exists():
        index = read_json(manifest)
        if index["file"] != info:
            raise ValueError("Dataset changed. Pick a new run name.")
        return index
    start = perf_counter()
    print(f"Indexing {path.name} ({stat.st_size / 1e9:.2f} GB) ...", flush=True)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    records = {}
    for entry in stream(path):
        qid = entry["question_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", qid) or qid in records:
            raise ValueError(f"Invalid or duplicate question ID: {qid!r}")
        sessions = entry["haystack_sessions"]
        if any(len(entry[key]) != len(sessions) for key in ("haystack_dates", "haystack_session_ids")):
            raise ValueError(f"Mismatched history arrays: {qid}")
        gold = sorted(t["content"].strip() for session in sessions for t in session
                      if t.get("has_answer") is True and t.get("role") == "user"
                      and t.get("content", "").strip())
        records[qid] = {
            "type": entry["question_type"], "sessions": len(sessions), "gold_turns": len(gold),
            "question_sha256": hashlib.sha256(entry["question"].encode()).hexdigest(),
            "gold_sha256": hashlib.sha256(json.dumps(gold, ensure_ascii=False).encode()).hexdigest(),
        }
    if not records:
        raise ValueError("Expected a JSON array containing LongMemEval questions.")
    index = {"file": info, "sha256": digest, "questions": records}
    write_json(manifest, index)
    print(f"Indexed {len(records)} questions in {perf_counter() - start:.1f}s", flush=True)
    return index


def stratified_ids(records, types, n, seed):
    selected = set()
    for qtype in types:
        rng = random.Random(f"{seed}:{qtype}")
        pool = sorted(qid for qid, row in records.items()
                      if row["type"] == qtype and not qid.endswith("_abs"))
        selected.update(rng.sample(pool, min(len(pool), n)) if n else pool)
    return selected


def packed_context(order, units, costs, budget, tokenizer):
    chosen, pilot_tokens = retrieval.pack(order, units, costs, budget)
    context = retrieval.render_context(chosen, units)
    tokens = len(tokenizer.encode(context, add_special_tokens=False))
    if tokens > budget:
        priority = {unit: position for position, unit in enumerate(order)}
        while tokens > budget:
            last = max(chosen, key=priority.__getitem__)
            chosen.remove(last)
            pilot_tokens -= costs[last]
            context = retrieval.render_context(chosen, units)
            tokens = len(tokenizer.encode(context, add_special_tokens=False))
    return chosen, pilot_tokens, tokens, context


def evaluate(entry, args, tokenizer, cache, store_contexts):
    start = perf_counter()
    question = entry["question"]
    time_range = retrieval.extract_time_range(question, retrieval.parse_date(entry["question_date"]))
    turns, sentences, gold = retrieval.build_units(entry)
    groups = {"turn": turns, "sent": sentences}
    specs = {method: retrieval.method_spec(method) for method in args.methods}
    required = {group for group, _, _, _ in specs.values()}
    costs = {}
    for group in required:
        lines = [retrieval.render_line(u) for u in groups[group]]
        costs[group] = [n + 1 for n in tokenizer(
            lines, add_special_tokens=False, return_length=True, verbose=False)["length"]]
    dense_groups = [group for group in groups
                    if any(g == group and scorer == "dense" for g, scorer, _, _ in specs.values())]
    unique = misses = 0
    model_seconds = 0.0
    similarities, embeddings = {}, {}
    if dense_groups:
        texts = [unit["text"] for group in dense_groups for unit in groups[group]]
        matrix, unique, misses, model_seconds = cache.encode(texts)
        query = cache.embedder.query(question)
        offset = 0
        for group in dense_groups:
            end = offset + len(groups[group])
            embeddings[group] = matrix[offset:end]
            similarities[group] = embeddings[group] @ query
            offset = end

    common = {"qid": entry["question_id"], "qtype": entry["question_type"],
              "n_gold_turns": len(gold), "n_sessions": len(entry["haystack_sessions"]),
              "has_time_range": time_range is not None}
    gold_keys = {key for key, _ in gold}
    gold_fragments = {group: Counter(u["key"] for u in groups[group] if u["key"] in gold_keys)
                      for group in required}
    rows, contexts = [], []
    for method, (group, scorer, time_mode, use_versions) in specs.items():
        units = groups[group]
        if scorer == "recent":
            order = sorted(range(len(units)), key=lambda i: (units[i]["date"], units[i]["key"]),
                           reverse=True)
        elif scorer == "bm25":
            scores = retrieval.bm25_scores(question, [u["text"] for u in units])
            order = retrieval.rank_units(units, scores)
        else:
            order = retrieval.rank_units(units, similarities[group], embeddings[group],
                                     time_mode, time_range, use_versions)
        for budget in args.budgets:
            chosen, pilot_tokens, tokens, context = packed_context(
                order, units, costs[group], budget, tokenizer
            )
            chosen_gold = Counter(units[i]["key"] for i in chosen if units[i]["key"] in gold_keys)
            row = {**common, "method": method, "budget": budget, "tokens": tokens,
                   "pilot_tokens": pilot_tokens, "n_units": len(chosen), "unit_type": group,
                   "selected_fragments": [[*units[i]["key"], units[i]["sent"]] for i in chosen],
                   "matched_gold_turns": sorted(chosen_gold),
                   "n_gold_turns_with_all_fragments": sum(
                       chosen_gold[key] == count for key, count in gold_fragments[group].items()
                   )}
            metrics = retrieval.retrieval_metrics(chosen, units, gold)
            row.update(metrics or dict.fromkeys(("rec_all", "rec_any", "rec_frac", "rec_latest")))
            rows.append(row)
            if store_contexts and method in {"ours", "dense_s", "dense_t"}:
                contexts.append({**row, "question": question, "question_date": entry["question_date"],
                                 "answer": entry["answer"], "context": context})
    if store_contexts:
        oracle = sorted((i for i, turn in enumerate(turns) if turn["key"] in gold_keys),
                        key=lambda i: (turns[i]["date"], turns[i]["key"]))
        context = retrieval.render_context(oracle, turns)
        contexts.append({**common, "method": "oracle", "budget": 0, "question": question,
                         "question_date": entry["question_date"], "answer": entry["answer"],
                         "context": context,
                         "tokens": len(tokenizer.encode(context, add_special_tokens=False))})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"rows": rows, "contexts": contexts, "timing": {
        "qid": common["qid"], "qtype": common["qtype"], "seconds": perf_counter() - start,
        "model_seconds": model_seconds, "unique_texts": unique, "new_texts": misses,
        "turns": len(turns), "sentences": len(sentences), "n_sessions": common["n_sessions"],
        "peak_rss_mib": rss / (1024**2 if sys.platform == "darwin" else 1024),
    }}


def aggregate(out, selected):
    files = {"rows": "retrieval_rows.jsonl", "contexts": "qa_contexts.jsonl", "timing": "timings.jsonl"}
    for key, filename in files.items():
        target = out / filename
        temp = target.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8") as output:
            for qid in sorted(selected):
                value = read_json(out / "questions" / f"{qid}.json")[key]
                for row in [value] if key == "timing" else value:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temp, target)


def run_locked(args, out):
    from transformers import AutoTokenizer

    start = perf_counter()
    index = index_dataset(args.data, out)
    records = index["questions"]
    if args.split != "custom":
        median = np.median([row["sessions"] for row in records.values()])
        if len(records) != 500 or median < 20 or (median >= 300) != (args.split == "m"):
            raise ValueError(f"Expected the complete official {args.split.upper()} dataset.")
    selected = stratified_ids(records, args.types, args.sample_per_type, args.seed)
    if not selected:
        raise ValueError("No questions selected.")
    qa_pool = {qid: row for qid, row in records.items() if row["gold_turns"] > 0}
    qa_ids = (stratified_ids(qa_pool, args.types, args.contexts_per_type, args.seed)
              if args.contexts_per_type else set())
    counts = Counter(records[qid]["type"] for qid in sorted(selected))
    missing_gold = sum(not records[qid]["gold_turns"] for qid in selected)
    print(f"Selected {len(selected)} questions {dict(counts)} | no user evidence: {missing_gold}",
          flush=True)
    if missing_gold and not args.allow_missing_gold:
        raise ValueError("Questions without annotated user evidence. Check the split or use --allow-missing-gold.")

    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, revision=QWEN_REVISION, use_fast=True)
    tokenizer_digest = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    dense = any(retrieval.method_spec(method)[1] == "dense" for method in args.methods)
    embedder = Embedder(args.device, args.precision, args.batch_size) if dense else None
    versions = {name: version(name) for name in ("numpy", "transformers", "tokenizers", "torch",
                                                "sentence-transformers")}
    code_paths = [Path(__file__).parent / name for name in ("retrieval.py", "retrieval_methods.py", "embedding.py")]
    code_hash = hashlib.sha256(b"".join(path.read_bytes() for path in code_paths)).hexdigest()
    meta = {
        "code_sha256": code_hash, "dataset_sha256": index["sha256"], "split": args.split, "pipeline": 2,
        "methods": args.methods, "budgets": args.budgets, "versions": versions,
        "embedding": embedder.signature if embedder else None, "context_budget":
        "pilot line tokens + 1, with exact-token ceiling on rendered context",
        "tokenizer": QWEN_MODEL, "tokenizer_revision": QWEN_REVISION,
        "tokenizer_sha256": tokenizer_digest, "batch_size": args.batch_size,
        "contexts_per_type": args.contexts_per_type, "seed": args.seed,
    }
    meta_path = out / "config.json"
    if meta_path.exists() and read_json(meta_path) != meta:
        raise ValueError("Configuration changed. Pick a new run name.")
    write_json(meta_path, meta)
    checkpoint = out / "questions"
    checkpoint.mkdir(exist_ok=True)
    missing = {qid for qid in selected if not (checkpoint / f"{qid}.json").exists()}
    print(f"Embedding {meta['embedding']} | resume {len(selected) - len(missing)}/{len(selected)}",
          flush=True)
    recent = deque(maxlen=20)
    elapsed = model_seconds = 0.0
    new = total = 0
    if missing:
        manager = (closing(EmbeddingCache(args.cache_dir or out / "cache", embedder, versions))
                   if embedder else nullcontext())
        with manager as cache:
            for entry in stream(args.data):
                qid = entry["question_id"]
                if qid not in missing:
                    continue
                result = evaluate(entry, args, tokenizer, cache, qid in qa_ids)
                write_json(checkpoint / f"{qid}.json", result)
                missing.remove(qid)
                row = result["timing"]
                recent.append(row["seconds"])
                elapsed += row["seconds"]
                model_seconds += row["model_seconds"]
                new += row["new_texts"]
                total += row["unique_texts"]
                eta = sum(recent) / len(recent) * len(missing)
                print(f"[{len(selected)-len(missing)}/{len(selected)}] {qid} {row['qtype']} | "
                      f"{row['seconds']:.2f}s | embed {row['model_seconds']:.2f}s | "
                      f"{row['new_texts']:,}/{row['unique_texts']:,} new | "
                      f"RSS peak {row['peak_rss_mib']:.0f} MiB | compute ETA ≈{eta/60:.1f} min",
                      flush=True)
                if not missing:
                    break
    if missing:
        raise RuntimeError(f"Missing question IDs: {sorted(missing)}")
    aggregate(out, selected)
    write_json(out / "selection.json", {"qids": sorted(selected), "types": args.types,
                                       "sample_per_type": args.sample_per_type})
    print(f"Wall {perf_counter()-start:.1f}s | questions {elapsed:.1f}s | "
          f"model {model_seconds:.1f}s | new/unique {new:,}/{total:,} | {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("m", "s", "custom"), default="m")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--methods", nargs="+", choices=retrieval.RET_METHODS, default=retrieval.RET_METHODS)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    parser.add_argument("--types", nargs="+", choices=TYPES, default=list(TYPES))
    parser.add_argument("--sample-per-type", type=int, default=0)
    parser.add_argument("--contexts-per-type", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "float16", "float32"), default="auto")
    parser.add_argument("--allow-missing-gold", action="store_true")
    args = parser.parse_args()
    if min(args.budgets) <= 0 or args.batch_size <= 0 or min(args.sample_per_type,
                                                          args.contexts_per_type) < 0:
        parser.error("budgets and batch size must be positive; sample and context sizes nonnegative")
    args.methods = list(dict.fromkeys(args.methods))
    args.types = list(dict.fromkeys(args.types))
    args.budgets = sorted(set(args.budgets))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another process is using {args.out}\n")
        run_locked(args, args.out.resolve())


if __name__ == "__main__":
    main()
