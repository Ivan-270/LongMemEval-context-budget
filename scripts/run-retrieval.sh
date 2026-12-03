#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="$ROOT/.venv/bin/python"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export HF_HOME="${HF_HOME:-$ROOT/models}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"

usage() {
    cat <<'HELP'
Usage
  ./scripts/run-retrieval.sh setup
  ./scripts/run-retrieval.sh download <m|s>
  ./scripts/run-retrieval.sh run <m|s> <name> [retrieval.py options]
  ./scripts/run-retrieval.sh report <m|s> <name>
  ./scripts/run-retrieval.sh compare <name>

A single name groups M and S runs for the paired report.
The run command downloads the selected split if needed and generates its report.
HELP
}

die() {
    printf '%s\n' "$*" >&2
    exit 2
}

timestamp() {
    date '+%Y-%m-%d %H:%M:%S %z'
}

start_log() {
    local folder="$1" action="$2"
    mkdir -p "$folder"
    LOG="$folder/$(date '+%Y%m%d-%H%M%S')-$action-$$.log"
    printf 'Log: %s\n' "$LOG" | tee -a "$LOG"
}

logged() {
    local phase="$1" status start end
    shift
    start="$(date +%s)"
    {
        printf '[%s] %s started\n' "$(timestamp)" "$phase"
        printf 'Command:'
        printf ' [%s]' "$@"
        printf '\n'
    } | tee -a "$LOG"
    if "$@" 2>&1 | tee -a "$LOG"; then
        status=0
    else
        status=$?
    fi
    end="$(date +%s)"
    printf '[%s] %s finished (exit=%d, elapsed=%ds)\n' \
        "$(timestamp)" "$phase" "$status" "$((end - start))" | tee -a "$LOG"
    return "$status"
}

check_split() {
    [[ "$1" == "m" || "$1" == "s" ]] || die "Expected split m or s."
}

check_name() {
    [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || die "Use letters, digits, underscores or dashes for the run name."
}

check_python() {
    [[ -x "$PYTHON" ]] || die "Run ./scripts/run-retrieval.sh setup first."
}

download() {
    local split="$1"
    local runner=("$PYTHON" "$ROOT/src/download_data.py")
    if command -v caffeinate >/dev/null 2>&1; then
        runner=(caffeinate -i "${runner[@]}")
    fi
    logged "download-$split" "${runner[@]}" --split "$split" --data-dir "$ROOT/data"
}

command="${1:-help}"
if [[ "$#" -gt 0 ]]; then
    shift
fi

case "$command" in
    setup)
        [[ "$#" == 0 ]] || die "Usage: ./scripts/run-retrieval.sh setup"
        if command -v uv >/dev/null 2>&1; then
            uv_cmd="$(command -v uv)"
        elif [[ -x "$HOME/.local/bin/uv" ]]; then
            uv_cmd="$HOME/.local/bin/uv"
        else
            die "uv was not found. Install uv and rerun setup."
        fi
        start_log "$ROOT/logs" setup
        if [[ ! -x "$PYTHON" ]]; then
            logged create-venv "$uv_cmd" venv --python 3.12 "$ROOT/.venv"
        fi
        logged install "$uv_cmd" pip install --python "$PYTHON" -r "$ROOT/requirements/retrieval.txt"
        logged verify-env "$PYTHON" -c 'import platform, torch; print(platform.platform()); print("torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())'
        ;;
    download)
        [[ "$#" == 1 ]] || die "Usage: ./scripts/run-retrieval.sh download <m|s>"
        check_split "$1"
        check_python
        start_log "$ROOT/logs" "download-$1"
        download "$1"
        ;;
    run|report)
        [[ "$#" -ge 2 ]] || die "Usage: ./scripts/run-retrieval.sh $command <m|s> <name>"
        split="$1"
        name="$2"
        shift 2
        check_split "$split"
        check_name "$name"
        check_python
        dir="$ROOT/results/$name"
        start_log "$dir/logs" "$command-$split"
        if [[ "$command" == run ]]; then
            for option in "$@"; do
                case "$option" in
                    --data|--data=*|--out|--out=*|--split|--split=*|--cache-dir|--cache-dir=*)
                        die "$option is managed by the launcher."
                        ;;
                esac
            done
            dataset="$ROOT/data/longmemeval_${split}_cleaned.json"
            if [[ ! -f "$dataset" ]]; then
                download "$split"
            fi
            runner=("$PYTHON" "$ROOT/src/retrieval.py")
            if command -v caffeinate >/dev/null 2>&1; then
                runner=(caffeinate -i "${runner[@]}")
            fi
            logged "retrieval-$split" "${runner[@]}" --data "$dataset" --split "$split" \
                --out "$dir/$split" --cache-dir "$ROOT/.cache/embeddings" --device mps "$@"
        elif [[ "$#" != 0 ]]; then
            die "Usage: ./scripts/run-retrieval.sh report <m|s> <name>"
        fi
        logged "report-$split" "$PYTHON" "$ROOT/src/retrieval_report.py" --run "$dir/$split"
        printf 'Report: %s\n' "$dir/$split/summary.md" | tee -a "$LOG"
        ;;
    compare)
        [[ "$#" == 1 ]] || die "Usage: ./scripts/run-retrieval.sh compare <name>"
        check_name "$1"
        check_python
        dir="$ROOT/results/$1"
        start_log "$dir/logs" compare
        logged compare "$PYTHON" "$ROOT/src/retrieval_report.py" --run "$dir/m" --compare-s "$dir/s"
        printf 'Paired table: %s\n' "$dir/m/paired_m_minus_s.csv" | tee -a "$LOG"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        usage
        die "Unknown command: $command"
        ;;
esac
