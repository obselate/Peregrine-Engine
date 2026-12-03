# Setup Guide

Tested configuration:

| Item | Tested Value |
|---|---|
| APU / GPU | AMD Ryzen AI Max+ 395, Radeon 8060S (`gfx1151`, RDNA 3.5) |
| Unified Memory | 128 GB LPDDR5X (120 GB GTT allocation) |
| Minimum Memory | 32 GB for 64k context (`23.75 GiB` model), 48 GB+ recommended for 262k context + 8 GB prompt cache |
| OS / ROCm | Linux (Debian 13 / kernel 7.x), ROCm HIP 7.x with `hipcc` |

## Prerequisites

- Working ROCm toolchain (`hipcc` on `PATH` targeting `gfx1151`)
- `git`, `curl`, `python3` (with `venv`), `sha256sum`
- `cmake` and `ninja` (if missing from `PATH`, `engine/build.sh` installs them into `.engine/venv`)
- Disk space:
  - Downloading the pre-built `Q5_0-exps` GGUF with `models/make.sh` requires `25 GB`.
  - Building `q5-exps` locally via `BUILD_FROM_SOURCE=1 models/make.sh` requires about `65 GB` temporary free space (`35.3 GB` vendor `Q8_0` GGUF + `23.75 GB` output GGUF + one `~4 GB` BF16 shard at a time). You can delete `models/Ornith-1.5-35B-Q8_0.gguf` once the export finishes.

## 1. Build the Engine

```bash
engine/build.sh
```

What `engine/build.sh` does:

1. Clones `https://github.com/halo-box/strix-llama.cpp.git` into `.engine/strix-llama.cpp` at pinned commit `ee30b949e8bf9827b06cc4de925c040b91045c56`.
2. Applies `engine/peregrine-v2.patch`.
3. Builds `llama-server` and `libggml-base.so` with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON`.

Optional environment overrides:

- `GPU_TARGETS=gfx1151` to target a different ROCm architecture.
- `JOBS=16` to control parallel Ninja build jobs.

## 2. Obtain or Build the Model

### Option A: Download Pre-Built `Q5_0-exps` (`23.75 GiB`, Default)

```bash
models/make.sh
```

Downloads `Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf` from [xazzzzzzz/Peregrine-v2-35B-A3B-GGUF](https://huggingface.co/xazzzzzzz/Peregrine-v2-35B-A3B-GGUF) at the pinned revision and verifies its SHA256 checksum. Pass `PEREGRINE_GGUF_URL="https://..."` (and optionally `PEREGRINE_GGUF_SHA256="<sha256>"`) to fetch from a custom mirror.

### Option B: Build `Q5_0-exps` from Vendor Weights (`23.75 GiB`)

```bash
BUILD_FROM_SOURCE=1 models/make.sh
```

Downloads the pinned vendor `Ornith-1.5-35B-Q8_0.gguf` (SHA256 verified), streams each of the 16 BF16 shards from `ornith-ai/Ornith-1.5-35B-A3B` one at a time, quantizes all 123 routed expert tensors (`41 layers x 3`) directly from BF16 to `Q5_0` via `libggml-base.so`, attaches the 65,536-row `Q4_0` MTP draft head (`models/draft-ids-65536.npy`), and writes `models/Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf`.

### Option C: Build Lossless-Trunk `Q8_0` (`35.28 GiB`)

```bash
MODE=q8 models/make.sh
```

Keeps all vendor `Q8_0` routed experts untouched and attaches only the 65,536-row `Q4_0` MTP draft head (`0.000` KLD vs vendor `Q8_0`, no BF16 shard download).

## 3. Serve Peregrine

### Foreground

```bash
serve/serve.sh [PORT [MODEL [CONTEXT [extra llama-server args]]]]
```

Defaults:

| Variable / Arg | Default | Purpose |
|---|---|---|
| `PORT` (`$1`) | `8087` | Listen port |
| `MODEL` (`$2`) | `models/Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf` | GGUF file |
| `CONTEXT` (`$3`) | `262144` | Context window (`-c`) |
| `HOST` | `127.0.0.1` | Bind address (set `HOST=0.0.0.0` for LAN/VPN access) |
| `CACHE_RAM` | `8192` | Prompt cache in MiB (`--cache-ram`) |
| `THINK_BUDGET` | `2048` | Per-turn thinking token cap (soft landing at 65%) |
| `THREADS` | `8` | CPU helper threads (`-t`) |

### Systemd User Service

```bash
serve/install.sh
systemctl --user start peregrine
```

Enable lingering so the service starts at boot without an interactive login:

```bash
loginctl enable-linger "$USER"
```

## 4. Verify Health and Speed

```bash
# Health check
curl -sf http://127.0.0.1:8087/health

# Confirm active context size and alias
curl -sf http://127.0.0.1:8087/v1/models

# Live slot telemetry
curl -sf http://127.0.0.1:8087/slots

# Quick completion with timings
curl -sf http://127.0.0.1:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"peregrine","messages":[{"role":"user","content":"Write a TypeScript LRU cache class with O(1) get and set."}],"max_tokens":512,"chat_template_kwargs":{"enable_thinking":false}}' \
  | jq '.timings'
```

## Memory Sizing

Because only 10 of 40 layers in `Ornith-1.5-35B-A3B` use full KV attention (30 layers are constant-memory Gated DeltaNet recurrent states), long context is unusually cheap:

| Component | Memory |
|---|---:|
| `Peregrine v2 Q5_0-exps` weights | `23.75 GiB` |
| KV cache at `65,536` context (`~20 KiB/tok`) | `~1.25 GiB` |
| KV cache at `262,144` context (`~20 KiB/tok`) | `~5.00 GiB` |
| Host prompt cache (`--cache-ram 8192`) | `8.00 GiB` |
| **Total at 262k context** | **`~37 GiB`** |

32 GB unified memory fits Peregrine v2 up to 64k context (`~25 GiB`), 48 GB+ fits the full 262k context window plus an 8 GiB host prompt cache (`~37 GiB`), and 128 GB Strix Halo systems retain over 80 GiB of free GTT memory.

## Important Serving Note: Do Not Enable `--dry-*`

Do not pass `--dry-multiplier` to `llama-server` when serving code or agent workloads. `llama.cpp` DRY ingests prompt tokens and penalizes exact identifier sequences copied from the user prompt, corrupting TypeScript types and string literals. Peregrine v2 includes a zero-distortion C++ 8-gram repeat guard that stops loops cleanly without altering normal token probabilities. See [docs/architecture.md](architecture.md) for details.
