# Architecture and Engine Internals

<p align="center">
  <img src="assets/peregrine-breakdown-infographic@2x.png" alt="Peregrine v2 Breakdown Infographic" width="760">
</p>

Peregrine v2 starts from `ornith-ai/Ornith-1.5-35B-A3B` (`Qwen3.5-35B-A3B` architecture: 40 trunk layers with 30 Gated DeltaNet + 10 full attention layers, 256 routed experts with top-8 active + 1 shared expert, 248,320 vocabulary, plus 1 resident MTP layer `blk.40`) and optimizes both the ROCm/HIP execution graph and the routed-expert memory footprint for AMD Strix Halo's 256 GB/s LPDDR5X unified memory bus.

## 1. Fused RDNA 3.5 Decode Kernels and Recurrent Update Records

On stock `llama.cpp`, a 4-token speculative verify pass over 40 hybrid layers builds a graph of roughly 2,400 nodes and pays heavy launch overhead and redundant global memory traffic on every decode cycle.

Peregrine v2 fuses the hot decode subgraphs (`n_tokens <= 8`) into dedicated RDNA 3.5 HIP kernels and replaces full Gated DeltaNet state snapshots with compact recurrent `s_delta` update records:

| Fused Op | Replaces | Effect |
|---|---|---|
| `GGML_OP_MOE_FFN_EXACT` | Norm, router logits, top-8 selection, compacted exact-union routed gate/up/SwiGLU/down, shared expert, residual | Eliminates intermediate activations and reads each unique active expert once per verify batch (`Q8_0`, `Q5_0`, and `Q4_0` routed experts) |
| `ggml_gdn_proj` | `attn_norm`, 4 GDN projections, sigmoid, softplus (`MMB_TQ8` `128x2` tiles) | Single fused launch for linear-attention projections |
| `ggml_ssm_conv_state` | State row copy, concat, causal conv1d, SiLU, L2 norms, state writeback | Cuts per-layer conv/state latency by ~3x |
| `ggml_gdn_out` | Gated DeltaNet recurrence, `s_delta` update records, RMS norm, SiLU, output projection, residual | Single recurrent state buffer with fast MTP rollback instead of 4 full state copies |
| `ggml_attn_proj` / `ggml_attn_out` | `attn_norm`, Q/K/V projections, QK-norm, IMRoPE, sigmoid gate, output projection, residual | Collapses full-attention decode wrappers into two fused ops |

Together, these shrink the 4-token verify pass from ~2,400 nodes down to ~184 nodes executing inside a single captured HIP graph, and add a contiguous prefill transpose before conv concatenation to avoid strided prefill copies.

## 2. Resident MTP with 65,536-Row `Q4_0` Draft Head

Reading the full 248,320-row `Q8_0` `lm_head` (`~540 MB`) on every speculative draft step dominates draft latency on a 256 GB/s memory bus.

- **Empirical draft shortlist**: `models/draft-ids-65536.npy` stores the 65,536 highest-frequency tokens. `export_peregrine.py` slices those rows from `output.weight` and quantizes them to `Q4_0` as `blk.40.nextn.draft_head.weight` (`~76 MB`, 7x smaller than the full `Q8_0` head), paired with `blk.40.nextn.draft_ids.weight`.
- **Zero target distortion**: The `Q4_0` shortlist head is used **only** to propose drafts in `blk.40`. Every draft token is verified against the full 248,320-row `Q8_0` `output.weight` using exact probabilistic rejection sampling (`--spec-draft-sampling probabilistic --spec-draft-n-max 3`), with an early EOG stop so draft tokens past end-of-generation are never accepted.

## 3. Exact Routing + BF16-Sourced `Q5_0` Routed Experts

Earlier Strix Halo experiments (Peregrine v1) used expert pooling (restricting a 4-token verify batch to a shared pool of 12 or 16 experts), which reduced bandwidth at the cost of `~0.10` KLD and lower agentic accuracy (`7/13` on SWE-bench Verified).

Peregrine v2 drops expert pooling completely (`GGML_OP_MOE_FFN_EXACT` executes the exact top-8 routing for every token) and instead saves bandwidth with a **precision-split hybrid GGUF**:

| Tensor Group | Format | Share of Size | Rationale |
|---|---|---:|---|
| Embeddings, `lm_head`, all Attention & GDN weights, routers, shared experts, norms | `Q8_0` / `F32` | `~2.2 GiB` | Highest sensitivity per byte. Preserves exact routing and attention precision |
| Routed MoE experts (`41 layers x 3` tensors, 256 experts/layer) | `Q5_0` (from BF16) | `~21.5 GiB` | Quantized directly from vendor BF16 safetensors (avoiding double-quantization from `Q8_0`), cutting routed expert traffic by ~35% |
| MTP draft head (`65,536` rows) | `Q4_0` | `~0.08 GiB` | Draft-only proposal head verified against full `Q8_0` `lm_head` |

Measured on a 260-position forward-KL verification gate against GPU `Q8_0`:

- **Mean KLD vs `Q8_0`**: `0.0093` (**`99.08%`** token probability retention)
- **Footprint reduction**: `35.28 GiB` -> **`23.75 GiB`** (`-32.7%`)
- **Coding decode gain**: `93.4 tok/s` (`Q8_0` exact) -> **`109.3 tok/s`** (`Q5_0-exps`), peaking at `121.1 tok/s`

## 4. Zero-Distortion Loop Protection vs DRY

Long reasoning models on coding/agent tasks can occasionally fall into repetitive loops. Testing two approaches on strict TypeScript 6.0 grading proved a clear difference:

1. **Why `--dry-*` fails for code**: `llama.cpp`'s DRY penalty ingests prompt tokens, so any 4+ token sequence copied verbatim from the prompt gets penalized during generation. Under `--dry-multiplier 0.5 --dry-allowed-length 4`, TypeScript 6.0 scores fell from `13/15` to `7/15` due to mutated signatures (`Record<string, unknown>` became `Record, unknown>`, `'refunded'` became `'refund\u00aded'`).
2. **Peregrine v2 C++ 8-gram repeat guard (`common_reasoning_repeat`)**: Tracks a 128-token rolling window of 8-gram token hashes across all states (`REASONING_BUDGET_IDLE`, `COUNTING`, and `DONE`). When `>= 90%` of the last 128 tokens repeat earlier 8-grams within the same block, it cleanly terminates the thinking block (forcing the budget close sequence) or terminates the looping answer with EOG. Because it applies zero logit bias before triggering, token probabilities on normal code stay 100% untouched.
3. **Full-prefill `<think>` state scan**: `common_reasoning_budget_prefill` scans the entire prompt to verify whether a `<think>` block is actually unclosed before activating the reasoning budget, preventing budget text from ever firing when `enable_thinking: false` pre-closes `<think></think>`.
