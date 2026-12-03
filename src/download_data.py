"""Download and verify an official cleaned split. Interrupted downloads can resume."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time

REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
BASE = f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/{REVISION}"
SPLITS = {
    "m": (2737100077, "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"),
    "s": (277383467, "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"),
}


def fetch(name, size, partial):
    offset = partial.stat().st_size if partial.exists() else 0
    print(f"Downloading {name} from {offset / 1e6:,.1f} MB", flush=True)
    command = ["curl", "--fail", "--location", "--silent", "--show-error",
               "--connect-timeout", "20", "--speed-limit", "4096", "--speed-time", "90",
               "--continue-at", "-", "--output", str(partial), f"{BASE}/{name}"]
    start = time.monotonic()
    with subprocess.Popen(command) as curl:
        try:
            while True:
                try:
                    return curl.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    received = partial.stat().st_size if partial.exists() else offset
                    rate = (received - offset) / (time.monotonic() - start)
                    print(f"{received / 1e6:,.1f}/{size / 1e6:,.1f} MB "
                          f"({received/size:.1%}) at {rate/1e6:.2f} MB/s", flush=True)
        except KeyboardInterrupt:
            if curl.poll() is None:
                curl.terminate()
            raise


def download(split, directory):
    name = f"longmemeval_{split}_cleaned.json"
    target = directory / name
    partial = target.with_suffix(".json.part")
    size, expected_sha256 = SPLITS[split]
    with target.with_suffix(".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = target if target.exists() else partial
        no_progress = 0
        while path == partial and (offset := partial.stat().st_size if partial.exists() else 0) < size:
            if fetch(name, size, partial) == 0:
                break
            no_progress = 0 if partial.exists() and partial.stat().st_size > offset else no_progress + 1
            if no_progress >= 3:
                raise SystemExit(f"Download stalled. Rerun the command to resume {partial}.")
        if not path.exists() or path.stat().st_size != size:
            raise SystemExit(f"Unexpected file size: {path}. Rerun to resume if incomplete.")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected_sha256:
                raise SystemExit(f"SHA-256 mismatch: {path}. Move it aside before retrying.")
        if path == partial:
            os.replace(partial, target)
        print(f"Verified {target} ({size:,} bytes, SHA-256 {expected_sha256})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="m")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    download(args.split, args.data_dir)


if __name__ == "__main__":
    main()
