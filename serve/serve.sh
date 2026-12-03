#!/bin/bash
# usage: serve/serve.sh [PORT [MODEL [CONTEXT [extra llama-server args]]]]
# Serves Peregrine v2 with an OpenAI-compatible API, 3-draft probabilistic MTP,
# a 2048-token thinking budget with soft landing, and zero-distortion 8-gram loop protection.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PORT="${1:-8087}"
MODEL="${2:-$REPO_ROOT/models/Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf}"
CONTEXT="${3:-262144}"
shift $(($# >= 3 ? 3 : $#))

HOST="${HOST:-127.0.0.1}"
CACHE_RAM="${CACHE_RAM:-8192}"
THINK_BUDGET="${THINK_BUDGET:-2048}"
THREADS="${THREADS:-8}"
LLAMA_SERVER="${LLAMA_SERVER:-$REPO_ROOT/.engine/strix-llama.cpp/build/bin/llama-server}"

SLOTS="$HOME/.cache/peregrine-slots-$PORT"
mkdir -p "$SLOTS"
find "$SLOTS" -type f -mtime +7 -delete

[ -x "$LLAMA_SERVER" ] || { echo "Missing $LLAMA_SERVER (run engine/build.sh first)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "Missing model $MODEL (run models/make.sh first)" >&2; exit 1; }

exec "$LLAMA_SERVER" \
    -m "$MODEL" \
    -a peregrine \
    -ngl 99 -fa on -c "$CONTEXT" -np 1 -b 2048 -ub 2048 -t "$THREADS" \
    --cache-ram "$CACHE_RAM" \
    --slot-save-path "$SLOTS" \
    --host "$HOST" --port "$PORT" \
    --jinja \
    --temp 0.6 --top-p 0.95 --top-k 20 \
    --reasoning-budget-enable \
    --reasoning-budget "$THINK_BUDGET" \
    --reasoning-budget-soft-ratio 0.65 \
    --reasoning-budget-soft-message "\n[Thinking budget nearly used; wrap up analysis and emit tool calls now.]\n" \
    --reasoning-budget-grace-tokens 64 \
    --reasoning-budget-intro-message "" \
    --reasoning-budget-message "\nThinking budget reached. Acting now.</think>\n\n" \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-mtp-vocab -1 \
    --spec-draft-sampling probabilistic --spec-n-rs-seq 3 \
    "$@"
