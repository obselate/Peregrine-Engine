#!/bin/bash
# usage: models/make.sh
# Downloads or builds the Peregrine v2 GGUF in models/.
#   Default (MODE=q5-exps)     : download verified 23.75 GiB hybrid GGUF from Hugging Face
#   BUILD_FROM_SOURCE=1        : build 23.75 GiB hybrid Q8_0 trunk + Q5_0 experts from vendor weights
#   MODE=q8                    : build 35.28 GiB Q8_0 + Q4_0 65k draft head (no BF16 shard download)
#   PEREGRINE_GGUF_URL=<url>   : download a pre-built GGUF from a custom URL
set -euo pipefail

MODELS_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$MODELS_DIR/.." && pwd)
ENGINE_ROOT="${ENGINE_ROOT:-$REPO_ROOT/.engine}"
MODE="${MODE:-q5-exps}"

HF_REPO="xazzzzzzz/Peregrine-v2-35B-A3B-GGUF"
PINNED_HF_REV="16de476d52545a57767e589d755325be49abf925"
DEFAULT_Q5_SHA256="2ab3c5997177059cd80db89390e6eb07835deee3199d97043ecb7742a5211a61"

cd "$MODELS_DIR"

if [ "$MODE" = "q8" ]; then
    OUT_GGUF="Ornith-1.5-35B-peregrine-v2-Q8_0.gguf"
else
    OUT_GGUF="Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf"
fi

if [ -f "$OUT_GGUF" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "Already exists: $MODELS_DIR/$OUT_GGUF (set FORCE=1 to rebuild or redownload)"
    exit 0
fi

if [ "$MODE" != "q8" ] && [ "${BUILD_FROM_SOURCE:-0}" != "1" ] && [ -z "${PEREGRINE_GGUF_URL:-}" ]; then
    PEREGRINE_GGUF_URL="https://huggingface.co/$HF_REPO/resolve/$PINNED_HF_REV/$OUT_GGUF"
    PEREGRINE_GGUF_SHA256="$DEFAULT_Q5_SHA256"
fi

if [ -n "${PEREGRINE_GGUF_URL:-}" ]; then
    echo "Downloading pre-built GGUF to models/$OUT_GGUF..."
    curl -fL -C - -o "$OUT_GGUF.part" "$PEREGRINE_GGUF_URL"
    if [ -n "${PEREGRINE_GGUF_SHA256:-}" ]; then
        echo "$PEREGRINE_GGUF_SHA256  $OUT_GGUF.part" | sha256sum -c --quiet
    fi
    mv "$OUT_GGUF.part" "$OUT_GGUF"
    echo "Ready: $MODELS_DIR/$OUT_GGUF"
    exit 0
fi

VENDOR_GGUF="Ornith-1.5-35B-Q8_0.gguf"
VENDOR_REV="12393612fd4f730ff5aadc23e9b8f9648aa49ceb"
VENDOR_SHA256="de46c4baf4b4dd85ea438bb0f757f21c38841a353506579979bba114311658c3"

if [ ! -f "$VENDOR_GGUF" ]; then
    echo "Downloading vendor $VENDOR_GGUF..."
    curl -fL -C - -o "$VENDOR_GGUF.part" \
        "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/$VENDOR_REV/$VENDOR_GGUF"
    echo "$VENDOR_SHA256  $VENDOR_GGUF.part" | sha256sum -c --quiet
    mv "$VENDOR_GGUF.part" "$VENDOR_GGUF"
fi

[ -d "$ENGINE_ROOT/strix-llama.cpp/gguf-py" ] || {
    echo "Run engine/build.sh first so .engine/strix-llama.cpp exists." >&2
    exit 1
}

if [ ! -x "$ENGINE_ROOT/venv/bin/python" ]; then
    python3 -m venv "$ENGINE_ROOT/venv"
fi
PYTHON="$ENGINE_ROOT/venv/bin/python"
"$PYTHON" -m pip install -q numpy pyyaml

LIBGGML="$ENGINE_ROOT/strix-llama.cpp/build/bin/libggml-base.so"
export PYTHONPATH="$ENGINE_ROOT/strix-llama.cpp/gguf-py${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" "$MODELS_DIR/export_peregrine.py" \
    --source-q8 "$MODELS_DIR/$VENDOR_GGUF" \
    --output "$MODELS_DIR/$OUT_GGUF" \
    --draft-ids "$MODELS_DIR/draft-ids-65536.npy" \
    --mode "$MODE" \
    --libggml "$LIBGGML" \
    --threads "${THREADS:-16}"
