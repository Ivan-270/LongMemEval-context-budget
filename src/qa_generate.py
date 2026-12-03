"""Generate local answers and blind automatic judgments with per-item checkpoints."""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
from pathlib import Path
import random
import re
from time import perf_counter

from qa_protocol import (
    BOOTSTRAP, JUDGE_PROMPT, MARGIN, MAX_TOKENS, MODELS, PREFILL_STEP, READER_PROMPT, SEED,
    active_inputs, read_json, read_lines, write_json, write_lines,
)

MODEL_FILES = ("*.safetensors", "*.json", "*.jinja", "*.model", "*.txt")
WEIGHT_BYTES = {"reader": 4351884216, "judge": 2560876251}


def model_path(role, offline=True):
    from huggingface_hub import snapshot_download

    repo, revision = MODELS[role]
    path = Path(snapshot_download(repo, revision=revision, local_files_only=offline,
                                  allow_patterns=MODEL_FILES, max_workers=4))
    if sum(file.stat().st_size for file in path.glob("*.safetensors")) != WEIGHT_BYTES[role]:
        raise RuntimeError(f"Incomplete {role} weights in {path}. Run setup to resume the download.")
    return path


def make_config(smoke, manifest):
    code = [Path(__file__), Path(__file__).with_name("qa_protocol.py")]
    return {
        "mode": "smoke" if smoke else "full",
        "context_sha256": manifest["contexts_sha256"], "dataset_sha256": manifest["dataset_sha256"],
        "generation_code_sha256": hashlib.sha256(b"".join(path.read_bytes() for path in code)).hexdigest(),
        "reader_prompt": READER_PROMPT, "judge_prompt": JUDGE_PROMPT,
        "models": {role: {"repo": repo, "revision": rev} for role, (repo, rev) in MODELS.items()},
        "packages": {key: version(key) for key in ("mlx", "mlx-lm", "transformers",
                                                     "tokenizers", "huggingface-hub", "numpy")},
        "decode": "greedy", "reader_enable_thinking": False, "max_new_tokens": MAX_TOKENS,
        "prefill_step_size": PREFILL_STEP, "seed": SEED, "bootstrap_draws": BOOTSTRAP,
        "noninferiority_margin_pp": MARGIN * 100,
    }


def answer(model, tokenizer, role, prompt):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    kwargs = {"enable_thinking": False} if role == "reader" else {}
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, **kwargs,
    )
    token_ids = tokenizer.encode(template, add_special_tokens=False)
    start = perf_counter()
    chunks = []
    for step in stream_generate(model, tokenizer, token_ids, max_tokens=MAX_TOKENS[role],
                                sampler=make_sampler(temp=0), prefill_step_size=PREFILL_STEP):
        chunks.append(step.text)
    return {
        "text": "".join(chunks).strip(), "elapsed_s": perf_counter()-start,
        "prompt_tokens": step.prompt_tokens, "generated_tokens": step.generation_tokens,
        "prompt_tps": step.prompt_tps, "generation_tps": step.generation_tps,
        "peak_mlx_gb": step.peak_memory, "finish_reason": step.finish_reason,
    }


def parse_verdict(text):
    match = re.fullmatch(r"(yes|no|unsure)\s*\.?\s*", text, flags=re.IGNORECASE)
    return match[1].lower() if match else "unsure"


def generate(role, out, smoke):
    manifest, inputs = active_inputs(smoke)
    config = make_config(smoke, manifest)
    config_path = out / "protocol.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("Run protocol differs. Use a new run name.")
    write_json(config_path, config)
    random.Random(SEED).shuffle(inputs)
    expected = {row["id"] for row in inputs}
    prior = {}
    if role == "judge":
        rows = read_lines(out / "reader.jsonl")
        prior = {row["id"]: row for row in rows}
        if len(rows) != len(prior) or expected != prior.keys():
            raise RuntimeError("The reader stage must be completed before judging.")
    state = out / "checkpoints" / role
    state.mkdir(parents=True, exist_ok=True)
    completed = {path.stem for path in state.glob("*.json")}
    if not completed <= expected:
        raise RuntimeError(f"Unexpected checkpoints in {state}")
    todo = [row for row in inputs if row["id"] not in completed]
    print(f"{role}: {len(completed)}/{len(inputs)} already saved, {len(todo)} pending.", flush=True)
    if todo:
        from mlx_lm import load

        start = perf_counter()
        model, tokenizer = load(str(model_path(role)))
        print(f"{role}: loaded in {perf_counter()-start:.1f}s.", flush=True)
        total = 0.0
        for j, row in enumerate(todo, 1):
            if role == "reader":
                prompt = READER_PROMPT.format(
                    context=row["context"], date=row["question_date"], question=row["question"],
                )
            else:
                prompt = JUDGE_PROMPT.format(
                    question=row["question"], gold=row["gold"], prediction=prior[row["id"]]["text"],
                )
            reply = answer(model, tokenizer, role, prompt)
            record = {"id": row["id"], **reply}
            if role == "reader":
                record.update(qid=row["qid"], arm=row["arm"])
            else:
                record["verdict"] = parse_verdict(reply["text"])
            write_json(state / f"{row['id']}.json", record)
            total += reply["elapsed_s"]
            eta = total/j*(len(todo)-j)/60
            print(f"{role} {len(completed)+j}/{len(inputs)} {row['id']} | "
                  f"{reply['elapsed_s']:.2f}s | {reply['prompt_tokens']}+{reply['generated_tokens']} tokens | "
                  f"MLX peak {reply['peak_mlx_gb']:.2f} GB | ETA {eta:.1f} min", flush=True)
    write_lines(out / f"{role}.jsonl", [read_json(state / f"{key}.json") for key in sorted(expected)])
    print(f"Saved complete {role} outputs in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("reader", "judge", "fetch", "check"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.role in {"fetch", "check"}:
        for role in MODELS:
            print(f"{role}: {model_path(role, offline=args.role == 'check')}", flush=True)
        return
    if args.out is None:
        parser.error("--out is required for inference")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        generate(args.role, args.out, args.smoke)


if __name__ == "__main__":
    main()
