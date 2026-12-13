#!/usr/bin/env bash
# Record docs/demo.gif on Linux, for when no Mac can. chad's MLX engine needs Apple
# Silicon, so this drives the same model through `--backend llama` against the
# llama-server that benchmarks/polyglot/server.py starts (it must be up first).
#
# What differs from a Mac take, so nobody mistakes it for one:
#   * the engine is llama.cpp on this box's GPU, so there is no "[warm start]" line
#     (that backend has no disk checkpoint) and the speed is not the Mac's;
#   * startup chatter only Linux prints is hidden: stderr goes to /dev/null, the
#     environment is emptied so the env-guard line has no credential names to list, and
#     docs/demo_linux.py drops the yolo UNCONFINED notice.
#
# Needs vhs and ttyd on PATH.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
tok=$(uv run --no-sync python -c 'import sys; sys.path.insert(0, "benchmarks/polyglot")
import run; print(run.tokenizer_dir())' 2>/dev/null | tail -1)
[ -n "$tok" ] || { echo "no local tokenizer for the served model; run chad once" >&2; exit 1; }
exec env -i HOME="$HOME" PATH="$PATH" LANG=C.UTF-8 \
    CHAD_DEMO_ARGS="--backend llama" CHAD_DEMO_ENTRY="python $repo/docs/demo_linux.py" \
    CHAD_LLAMA_BASE_URL="${CHAD_LLAMA_BASE_URL:-http://127.0.0.1:8081}" CHAD_TOKENIZER="$tok" \
    vhs docs/demo.tape
