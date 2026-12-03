#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
export HF_HOME="${HF_HOME:-$ROOT/models}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
QA="$ROOT/.venv-qa/bin/python"
RET="$ROOT/.venv/bin/python"

usage() {
    cat <<'HELP'
./scripts/run-qa.sh setup
./scripts/run-qa.sh prepare
./scripts/run-qa.sh run <name> [--smoke]
./scripts/run-qa.sh report <name>
HELP
}

start_log() {
    mkdir -p "$1"
    LOG="$1/$(date '+%Y%m%d-%H%M%S')-$2-$$.log"
    printf 'Log: %s\n' "$LOG" | tee -a "$LOG"
}

logged() {
    local phase="$1" start end status
    shift
    start="$(date +%s)"
    printf '[%s] %s started\n' "$(date '+%F %T %z')" "$phase" | tee -a "$LOG"
    if "$@" 2>&1 | tee -a "$LOG"; then status=0; else status=$?; fi
    end="$(date +%s)"
    printf '[%s] %s finished (exit=%d, elapsed=%ds)\n' \
        "$(date '+%F %T %z')" "$phase" "$status" "$((end-start))" | tee -a "$LOG"
    return "$status"
}

prepare() {
    [[ -x "$RET" ]] || { printf 'Run ./scripts/run-retrieval.sh setup to restore the retrieval environment.\n' >&2; exit 2; }
    logged prepare env HF_HUB_OFFLINE=1 "$RET" src/qa_prepare.py
}

action="${1:-help}"
case "$action" in
    setup)
        [[ $# == 1 ]] || { usage; exit 2; }
        uv_cmd="$(command -v uv || true)"
        uv_cmd="${uv_cmd:-$HOME/.local/bin/uv}"
        [[ -x "$uv_cmd" ]] || { printf 'uv is required.\n' >&2; exit 2; }
        start_log "$ROOT/logs" qa-setup
        if [[ ! -x "$QA" ]]; then
            logged venv "$uv_cmd" venv --python 3.12 "$ROOT/.venv-qa"
        fi
        logged install "$uv_cmd" pip install --python "$QA" -r requirements/qa.txt
        logged weights "$QA" src/qa_generate.py fetch
        prepare
        ;;
    prepare)
        [[ $# == 1 ]] || { usage; exit 2; }
        start_log "$ROOT/results/qa_m_inputs/logs" prepare
        prepare
        ;;
    run|report)
        [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9_-]+$ ]] || { usage; exit 2; }
        name="$2"
        shift 2
        [[ -x "$QA" ]] || { printf 'Run ./scripts/run-qa.sh setup first.\n' >&2; exit 2; }
        mkdir -p "$ROOT/results/qa_m/$name"
        out="$ROOT/results/qa_m/$name"
        start_log "$out/logs" "$action"
        if [[ "$action" == run ]]; then
            [[ $# == 0 || ( $# == 1 && "$1" == --smoke ) ]] || { usage; exit 2; }
            if [[ ! -f "$ROOT/results/qa_m_inputs/manifest.json" ]]; then prepare; fi
            logged check-models env HF_HUB_OFFLINE=1 "$QA" src/qa_generate.py check
            runner=(env HF_HUB_OFFLINE=1 "$QA")
            if command -v caffeinate >/dev/null 2>&1; then
                runner=(caffeinate -i "${runner[@]}")
            fi
            logged reader "${runner[@]}" src/qa_generate.py reader --out "$out" "$@"
            logged judge "${runner[@]}" src/qa_generate.py judge --out "$out" "$@"
        else
            [[ $# == 0 ]] || { usage; exit 2; }
        fi
        logged report "$QA" src/qa_report.py --out "$out"
        printf 'Report: %s/summary.md\n' "$out" | tee -a "$LOG"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        usage
        exit 2
        ;;
esac
