# Benchmarks

<p align="center">
  <img src="assets/peregrine-v2-radar@2x.png" alt="Peregrine v2 Strix Halo Radar Chart" width="760">
</p>

All measurements below were run on one AMD Strix Halo system (`Ryzen AI Max+ 395`, `Radeon 8060S` `gfx1151`, `128 GB` unified LPDDR5X, `120 GB` GTT limit, ROCm HIP 7.x).

## 1. Context-Window Scaling (`1k` to `64k`, Cold Prefill)

Single-stream prompts with `cache_prompt: false`, temperature `0.6`, top_p `0.95`, top_k `20`:

| Model | Size | 1k tg | 8k tg | 16k tg | 32k tg | 64k tg | Peak pp | 1k TTFT | 64k TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Peregrine v2 (`Q5_0-exps` MTP3)** | `23.75 GiB` | **98.6** | **81.4** | **82.3** | **60.2** | **54.7** | `2,313` | `468 ms` | `44.4 s` |
| Peregrine v2 (`Q8_0` MTP3) | `35.28 GiB` | `80.5` | `67.8` | `64.0` | `63.2` | `48.6` | `2,473` | `615 ms` | `54.4 s` |
| Stock `Ornith-1.5-35B-A3B` (`Q8_0` AR) | `35.28 GiB` | `48.0` | `48.4` | `46.8` | `43.8` | `39.0` | `2,904` | `464 ms` | `37.4 s` |
| `Qwen3.5-35B-A3B` (`UD-Q4_K_XL` AR) | `20.71 GiB` | `58.7` | `56.4` | `54.1` | `50.1` | `44.4` | `2,716` | `413 ms` | `52.4 s` |
| `Qwen3.5-35B-A3B` (`Q8_0` AR) | `34.37 GiB` | `54.0` | `52.3` | `50.8` | `46.8` | `42.1` | `2,605` | `462 ms` | `47.0 s` |
| `Qwen3.8-27B` Dense (`Q4_K_XL` MTP) | `16.45 GiB` | `25.0` | `24.6` | `18.1` | `18.7` | `18.0` | `418` | `2.45 s` | `341.6 s` |

## 2. Coding, Strict TypeScript 6.0, Math, and Loop Stability

Graded with Deno `2.9.8` (strict TypeScript `6.0.3`, zero-`any` check, negative `@ts-expect-error` type check, and runtime unit tests) and Python `3.14` (5-second execution timeout):

| Model | Coding Mean | TS (`15`) | Py (`15`) | Math (`4`) | Loop (`4`) | Total (`38`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Peregrine v2 (`Q5_0-exps`)** | **109.3 tok/s** | **13/15** | `4/15` | `2/4` | **4/4** | `23/38` | `121.1 tok/s` `ts_ttl`, `115.9` `ts_bus`, `113.7` `ts_orders`, 100% TS runtime pass |
| Peregrine v2 (`Q8_0` exact) | `93.4 tok/s` | `9/15` | `7/15` | `2/4` | `4/4` | `22/38` | `0.000` engine KLD vs vendor `Q8_0` |
| Stock `Ornith-1.5-35B` (`Q8_0` AR) | `50.2 tok/s` | `15/15` | `7/15` | `3/4` | `4/4` | `29/38` | `79.0%` published BF16 SWE-bench Verified |
| `Qwen3.5-35B-A3B` (`Q8_0` AR) | `55.6 tok/s` | `11/15` | `11/15` | `1/4` | `4/4` | `27/38` | Hit length limit on `ts_ttl` and `py_expr` |
| `Qwen3.5-35B-A3B` (`UD-Q4_K_XL` AR) | `59.2 tok/s` | `13/15` | `7/15` | `1/4` | `4/4` | `25/38` | Hit length limit on `py_dag` |
| `Qwen3.8-27B` Dense (`Q4_K_XL` MTP) | `29.3 tok/s` | `13/15` | `14/15` | `2/4` | `4/4` | `33/38` | Strongest single-turn code score, `3.7x` slower decode and `5.2x` slower `1k` TTFT |

## 3. Fidelity (260-Position Forward-KL Gate)

| Variant | Mean KLD vs GPU `Q8_0` | Token Probability Retention | Notes |
|---|---:|---:|---|
| Peregrine v2 (`Q8_0` exact) | `0.0000` | `100.00%` | Fused GDN/Attn/MoE + `Q4_0` draft-only head |
| **Peregrine v2 (`Q5_0-exps`)** | **`0.0093`** | **`99.08%`** | BF16-sourced `Q5_0` routed experts, `Q8_0` trunk/attention/shared experts |
| Peregrine v1 (`pool-12` `Q8_0`) | `~0.1030` | `~90.2%` | Legacy pooled expert approximation (removed in v2) |

## 4. SWE-bench Verified (Air-Gapped OpenHands, 13-Task Stock Comparison Slice)

Evaluated inside `--internal` air-gapped Docker containers (zero internet/DNS, `.git` history squashed to a single `base` commit) using the official `swebench.harness.run_evaluation` grader on the 13-task comparison slice (`3` `astropy` + `10` `django` tasks):

| Run | Model / Footprint | Harness / Sampling | Resolved | Rate | Time | Calls |
|---|---|---|---:|---:|---:|---:|
| **Peregrine v2 Default (`Q5_0-exps`)** | `23.75 GiB` | Default OpenHands (`temp 1.0`, no think cap) | **8 / 13** | **61.5%** | `3.65h` solve (`5.37h` wall) | `833` |
| Peregrine v2 Lean v2 (`Q5_0-exps`) | `23.75 GiB` | Lean 4-step, `/testbed` unified, finish guard, `temp 0.3`, `4096` think cap | `7 / 13` | `53.8%` | **`1.19h` solve (`5m 29s/task`)** | **`490`** |
| Peregrine v2 Lean v1 (`Q5_0-exps`) | `23.75 GiB` | Lean 4-step, `temp 0.6`, `2048` think cap (`1331` soft) | `6 / 13` | `46.2%` | `2.41h` solve | `630` |
| Stock `Ornith-1.5-35B-A3B` (`Q8_0`) | `35.28 GiB` | Default OpenHands (`temp 1.0`) | `9 / 13` | `69.2%` | `10.2h` total (`47.3m/task`) | - |
| Peregrine v1 (`pool-16` `Q8_0`) | `35.28 GiB` | Default OpenHands (`temp 1.0`) | `7 / 13` | `53.8%` | - | - |
| Peregrine v1 (`nopool` `Q8_0`) | `35.28 GiB` | Default OpenHands (`temp 1.0`) | `7 / 13` | `53.8%` | `6.5h` total | - |

### Per-Task Breakdown

| # | Instance | v2 Default | v2 Lean v2 | v2 Lean v1 | Stock `Q8_0` | Default Solve | Lean v2 Solve (Calls) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `astropy__astropy-13033` | FAIL | FAIL | FAIL | FAIL | `9m 16s` | `4m 12s` (`27`) |
| 2 | `astropy__astropy-14995` | **PASS** | **PASS** | PASS | PASS | `10m 37s` | `4m 12s` (`30`) |
| 3 | `astropy__astropy-7336` | **PASS** | **PASS** | PASS | PASS | `9m 36s` | `2m 08s` (`24`) |
| 4 | `django__django-10097` | FAIL | FAIL | FAIL | FAIL | `41m 23s` | `13m 30s` (`67`) |
| 5 | `django__django-10880` | **PASS** | **PASS** | PASS | PASS | `7m 55s` | `6m 46s` (`65`) |
| 6 | `django__django-10973` | FAIL | **PASS** | FAIL | PASS | `6m 34s` | `4m 52s` (`31`) |
| 7 | `django__django-10999` | FAIL | FAIL | FAIL | FAIL | `2m 53s` | `2m 40s` (`21`) |
| 8 | `django__django-11066` | **PASS** | **PASS** | PASS | PASS | `12m 28s` | `0m 59s` (`11`) |
| 9 | `django__django-11292` | **PASS** | FAIL | FAIL | PASS | `13m 50s` | `16m 31s` (`68`) |
| 10 | `django__django-11728` | **PASS** | FAIL | FAIL | PASS | `12m 24s` | `3m 23s` (`24`) |
| 11 | `django__django-11740` | **PASS** | **PASS** | PASS | PASS | `13m 14s` | `3m 47s` (`52`) |
| 12 | `django__django-11820` | FAIL | FAIL | NOPATCH | FAIL | `1h 15m` | `5m 04s` (`40`) |
| 13 | `django__django-11880` | **PASS** | **PASS** | PASS | PASS | `3m 01s` | `3m 11s` (`30`) |

- **12 / 13 agreement with Stock (v2 Default)**: Peregrine v2 Default matched Stock `Q8_0` on 12 of 13 tasks (all 4 Stock failures and 8 passes, including `django__django-11728` where both Peregrine v1 variants failed), in roughly half the wall time and 37% smaller memory footprint.
- **Lean harness ablation (Lean v1 -> Lean v2)**: Dropping unused public skills, `think`, and `task_tracker` cut Turn 1 prompt overhead by **79.4%** (`17,442` -> `3,588` tokens). Adding `/testbed` symlink unification, a 4-gate pre-`finish` verification guard, `temperature: 0.3`, a `4096`-token thinking cap (`3072` soft), and `90`-event condensation lifted Lean accuracy from `6 / 13` to `7 / 13` (recovering `django__django-10973` with `13 / 13` exact gold file localization and zero `NOPATCH` or max-iteration timeouts) while cutting total solve time to **`1.19h`** (`3.1x` faster and `41.2%` fewer calls than v2 Default, `8.6x` faster than Stock `Q8_0`).
