"""Reconstruct and freeze the exact contexts from the completed retrieval run."""
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import version
from pathlib import Path

import ijson

from retrieval_methods import build_units, render_line
from qa_protocol import (
    ARMS, BUDGET_TOKENIZER, DATASET, INPUTS, N_QUESTIONS, QTYPE, SOURCE,
    active_inputs, read_json, read_lines, sha_file, stable_id, write_json, write_lines,
)


def keys(units):
    return {(*unit["key"], unit["sent"]): unit for unit in units}


def retrieve_context(row, units):
    ids = [tuple(unit) for unit in row["selected_fragments"]]
    if len(ids) != row["n_units"] or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid fragment identifiers for {row['qid']}")
    return "\n".join(render_line(units[unit]) for unit in ids)


def prepare():
    from transformers import AutoTokenizer

    config = read_json(SOURCE / "config.json")
    selection = read_json(SOURCE / "selection.json")
    metadata = read_json(SOURCE / "dataset.json")
    if config["split"] != "m" or selection["sample_per_type"]:
        raise ValueError("QA requires the completed full M retrieval run.")
    original_code = (Path(__file__).with_name(name) for name in ("retrieval.py", "retrieval_methods.py", "embedding.py"))
    code_hash = hashlib.sha256(b"".join(path.read_bytes() for path in original_code)).hexdigest()
    if code_hash != config["code_sha256"]:
        raise RuntimeError("Retrieval code differs from the version that produced the stored fragments.")
    if config["dataset_sha256"] != metadata["sha256"] or sha_file(DATASET) != metadata["sha256"]:
        raise RuntimeError("Dataset does not match the completed retrieval run.")
    qids = {
        qid for qid, entry in metadata["questions"].items()
        if entry["type"] == QTYPE and not qid.endswith("_abs")
    }
    if len(qids) != N_QUESTIONS or not qids <= set(selection["qids"]):
        raise ValueError(f"Expected all {N_QUESTIONS} multi-session questions.")
    target = {(method, budget) for method, budget in ARMS.values()}
    retrieval = {}
    for row in read_lines(SOURCE / "retrieval_rows.jsonl"):
        key = row["qid"], row["method"], row["budget"]
        if row["qid"] in qids and (row["method"], row["budget"]) in target:
            if key in retrieval:
                raise ValueError(f"Duplicate retrieval row {key}")
            retrieval[key] = row
    prior = {
        (row["qid"], row["method"], row["budget"]): row
        for row in read_lines(SOURCE / "qa_contexts.jsonl")
        if row["qid"] in qids and (row["method"], row["budget"]) in target
    }
    model, revision = BUDGET_TOKENIZER
    tok = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True, local_files_only=True)
    tokenizer_digest = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    print(f"Rebuilding contexts for {len(qids)} questions from the indexed M histories.", flush=True)
    output, verified = [], Counter()
    with DATASET.open("rb") as dataset:
        for entry in ijson.items(dataset, "item"):
            qid = entry["question_id"]
            if qid not in qids:
                continue
            turns, sentences, evidence = build_units(entry)
            units = {"turn": keys(turns), "sent": keys(sentences)}
            gold_keys = {key for key, _ in evidence}
            oracle = sorted((unit for unit in turns if unit["key"] in gold_keys),
                            key=lambda unit: (unit["date"], unit["key"]))
            if not oracle:
                raise ValueError(f"No annotated user turns for {qid}")
            for arm, (method, budget) in ARMS.items():
                key = qid, method, budget
                row = retrieval.get(key) if budget else None
                if budget and row is None:
                    raise ValueError(f"Missing retrieval row {key}")
                context = (retrieve_context(row, units[row["unit_type"]]) if row is not None
                           else "\n".join(map(render_line, oracle)))
                # Compare exact token counts even if tokenizer versions serialize differently.
                count = len(tok.encode(context, add_special_tokens=False, verbose=False))
                if row is not None and (count != row["tokens"] or count > budget):
                    raise ValueError(f"Reconstructed token count differs for {key}")
                if key in prior:
                    if context != prior[key]["context"] or count != prior[key]["tokens"]:
                        raise ValueError(f"Reconstructed context differs for {key}")
                    verified[arm] += 1
                output.append(dict(
                    id=stable_id(qid, arm), qid=qid, arm=arm, method=method,
                    budget=budget, question=entry["question"], gold=entry["answer"],
                    question_date=entry["question_date"], context=context, context_tokens=count,
                    rec_all=row["rec_all"] if row is not None else None,
                ))
    if Counter(row["arm"] for row in output) != Counter(dict.fromkeys(ARMS, N_QUESTIONS)):
        raise ValueError("Not all contexts were reconstructed.")
    candidate = INPUTS / "contexts.jsonl"
    write_lines(candidate, sorted(output, key=lambda row: (row["qid"], row["arm"])))
    manifest = {
        "question_type": QTYPE, "n_questions": len(qids), "arms": ARMS,
        "contexts_sha256": sha_file(candidate), "dataset_sha256": metadata["sha256"],
        "retrieval_config_sha256": sha_file(SOURCE / "config.json"),
        "retrieval_rows_sha256": sha_file(SOURCE / "retrieval_rows.jsonl"),
        "previously_saved_contexts_verified": dict(verified),
        "budget_tokenizer": model, "budget_tokenizer_revision": revision,
        "budget_tokenizer_sha256": tokenizer_digest,
        "retrieval_tokenizer_sha256": config["tokenizer_sha256"],
        "tokenizers": version("tokenizers"),
    }
    write_json(INPUTS / "manifest.json", manifest)
    print(f"Frozen {len(output)} contexts, exact matches to saved subset: {dict(verified)}.", flush=True)


if __name__ == "__main__":
    INPUTS.mkdir(parents=True, exist_ok=True)
    with (INPUTS / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (INPUTS / "manifest.json").exists():
            active_inputs(False)
            print(f"Using verified frozen inputs in {INPUTS}", flush=True)
        else:
            prepare()
