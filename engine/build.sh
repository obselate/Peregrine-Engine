#!/bin/bash
# usage: engine/build.sh [BUILD_ROOT]
# Clones halo-box/strix-llama.cpp at the pinned base commit, applies engine/peregrine-v2.patch,
# and builds llama-server for AMD Strix Halo (gfx1151, ROCm HIP + HIP graphs + Flash Attention).
set -euo pipefail

ENGINE_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(mkdir -p "${1:-$ENGINE_DIR/../.engine}" && cd "${1:-$ENGINE_DIR/../.engine}" && pwd)
BASE_REPO="${STRIX_LLAMA_REPO:-https://github.com/halo-box/strix-llama.cpp.git}"
BASE_COMMIT="ee30b949e8bf9827b06cc4de925c040b91045c56"
GPU_TARGETS="${GPU_TARGETS:-gfx1151}"
JOBS="${JOBS:-$(nproc)}"

cd "$ROOT"

if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    [ -x venv/bin/cmake ] || { python3 -m venv venv && venv/bin/pip install -q cmake ninja; }
    export PATH="$ROOT/venv/bin:$PATH"
fi

if [ ! -d strix-llama.cpp/.git ]; then
    rm -rf strix-llama.cpp
    git init strix-llama.cpp
    git -C strix-llama.cpp remote add origin "$BASE_REPO"
fi

git -C strix-llama.cpp fetch --depth 1 origin "$BASE_COMMIT"
git -C strix-llama.cpp checkout -f FETCH_HEAD
git -C strix-llama.cpp clean -fd
git -C strix-llama.cpp apply --index "$ENGINE_DIR/peregrine-v2.patch"

cmake -S strix-llama.cpp -B strix-llama.cpp/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGPU_TARGETS="$GPU_TARGETS" \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_CUDA_FA=ON \
    -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build strix-llama.cpp/build --target llama-server -j "$JOBS"
echo "Built $ROOT/strix-llama.cpp/build/bin/llama-server"
