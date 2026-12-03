<p align="center">
  <img src="docs/lockup.svg" alt="Peregrine" width="640">
</p>

# Peregrine

Peregrine is a high-throughput inference runtime and hybrid GGUF export of `Ornith-1.5-35B-A3B` (`Qwen3.5-35B-A3B` hybrid Gated DeltaNet + MoE) built for AMD Strix Halo (`Ryzen AI Max+ 395`, `Radeon 8060S`, `gfx1151`). It combines RDNA 3.5 fused ROCm/HIP kernels, a 65,536-row `Q4_0` empirical multi-token prediction (MTP) draft head, BF16-sourced `Q5_0` routed experts, and a zero-distortion C++ 8-gram loop guard with zero model training.

## Highlights

| Setup | Footprint | Coding Decode | 1k Cold Decode | 1k TTFT | Fidelity vs Q8_0 | SWE-bench Verified (13-task) |
|---|---:|---:|---:|---:|---:|---:|
| Stock `Ornith-1.5-35B-A3B` (`Q8_0` AR) | `35.28 GiB` | `50.2 tok/s` | `48.0 tok/s` | `464 ms` | Reference | `9 / 13` (`69.2%`, `10.2h`) |
| Stock `Ornith-1.5-35B-A3B` (`Q8_0` MTP3) | `35.28 GiB` | `61 to 70 tok/s` | `62 tok/s` | `480 ms` | Reference | - |
| Peregrine v2 (`Q8_0` exact) | `35.28 GiB` | `93.4 tok/s` | `80.5 tok/s` | `615 ms` | `0.000` KLD | - |
| **Peregrine v2 (`Q5_0-exps`)** | **`23.75 GiB`** | **`109.3 tok/s` (`121.1` peak)** | **`98.6 tok/s`** | **`468 ms`** | **`99.08%` (`0.0093` KLD)** | **`8 / 13` (`61.5%`, `3.65h` solve)** |

- **2.2x faster coding decode** than autoregressive stock `Q8_0` and **1.6x faster** than stock MTP3 on Strix Halo, while cutting model footprint by **37%** (`23.75 GiB`) so it fits in 32 GB+ unified memory with ample headroom for a 262k context window.
- **Exact routing and high fidelity**: No expert pooling approximation. All attention, Gated DeltaNet, shared experts, routers, embeddings, and `lm_head` stay at `Q8_0`. Only the 256 routed experts per layer are quantized directly from vendor BF16 weights to `Q5_0`.
- **262k context and loop-safe serving**: Only 10 of 40 layers are full attention (`~20 KiB/token` KV cache, about `5.0 GiB` at `262,144` context). Built-in 8-gram C++ repeat breaking stops degenerate loops without DRY signature corruption.

## Quick Start (AMD Strix Halo / ROCm)

Full requirements, environment options, and troubleshooting are in [docs/setup.md](docs/setup.md).

```bash
# 1. Build the patched HIP llama-server for gfx1151 (about 3 to 5 minutes)
engine/build.sh

# 2. Download the SHA256-verified 23.75 GiB Peregrine v2 GGUF from Hugging Face
#    (https://huggingface.co/xazzzzzzz/Peregrine-v2-35B-A3B-GGUF)
#    Or set BUILD_FROM_SOURCE=1 to build locally from vendor weights
models/make.sh

# 3. Install and start the systemd user service (default: 127.0.0.1:8087, 262k ctx)
serve/install.sh
systemctl --user start peregrine
```

Verify the OpenAI-compatible endpoint:

```bash
curl -sf http://127.0.0.1:8087/health
curl -sf http://127.0.0.1:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"peregrine","messages":[{"role":"user","content":"Reply OK"}],"max_tokens":16}'
```

To run in the foreground without systemd:

```bash
serve/serve.sh 8087 models/Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf 262144
```

## Documentation

| Document | Contents |
|---|---|
| [docs/setup.md](docs/setup.md) | Hardware/ROCm requirements, build flags, model download and export modes (`q5-exps` vs `q8`), serving knobs, and unified memory sizing |
| [docs/architecture.md](docs/architecture.md) | Fused RDNA 3.5 GDN/Attention/MoE kernels, recurrent state update records, 65k `Q4_0` MTP draft head, BF16-to-`Q5_0` experts, and zero-distortion loop protection |
| [docs/benchmarks.md](docs/benchmarks.md) | Full Strix Halo context scaling (`1k` to `64k`), 6-model comparison, TypeScript 6.0 / Python / Math / Loop grading, KL divergence, and air-gapped SWE-bench Verified results |

## Repository Layout

| Path | Purpose |
|---|---|
| `engine/build.sh` | Clones `halo-box/strix-llama.cpp` at pinned commit `ee30b949e8`, applies `engine/peregrine-v2.patch`, and compiles `llama-server` for `gfx1151` |
| `engine/peregrine-v2.patch` | Complete Peregrine v2 kernel, MTP, and loop-guard patchset |
| `models/make.sh` | Downloads vendor weights (or a pre-built GGUF) and runs the Peregrine v2 exporter |
| `models/export_peregrine.py` | Builds `Q5_0-exps` (`23.75 GiB`) or `Q8_0` (`35.28 GiB`) GGUFs with the 65,536-row `Q4_0` MTP draft head |
| `models/draft-ids-65536.npy` | Empirical top-65,536 token vocabulary table for fast MTP drafting |
| `serve/serve.sh` | Production `llama-server` launcher with MTP3, soft-landing thinking budget, and 262k context |
| `serve/install.sh` | Installs and enables `~/.config/systemd/user/peregrine.service` |
| `docs/` | Setup guide, architecture notes, benchmarks, lockup, and visual assets |

## License

MIT ([LICENSE](LICENSE)).

| Component | Source | License |
|---|---|---|
| Scripts, docs, and `engine/peregrine-v2.patch` | This repository | MIT |
| Base inference engine | `halo-box/strix-llama.cpp` / `ggml-org/llama.cpp` | MIT |
| Model weights (not included in git) | [xazzzzzzz/Peregrine-v2-35B-A3B-GGUF](https://huggingface.co/xazzzzzzz/Peregrine-v2-35B-A3B-GGUF) (`ornith-ai/Ornith-1.5-35B-A3B`) | MIT |
