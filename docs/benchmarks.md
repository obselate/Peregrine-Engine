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
| `Qwen3.8-Flash-Next` (Halogen MTP ref) | `99.7 GiB` | `68.0` | `68.0` | - | - | `55.0` | `1,950` | `520 ms` | `34.0 s` |
| `Qwen3.8-Flash-Next` (Gufo MTP ref) | `99.7 GiB` | `44.5` | `44.5` | `40.6` | `40.0` | `39.2` | `1,749` | `580 ms` | `41.0 s` |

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

Evaluated inside `--internal` air-gapped Docker containers (zero internet/DNS, `.git` history squashed to a single `base` commit) using the official `swebench.harness.run_evaluation` grader on the 13-task comparison slice (`3` `astropy` + `10` `django` tasks), identical OpenHands configuration (`temperature: 1.0`, `262,144` context):

| Run | Model / Footprint | Resolved | Rate | Time |
|---|---|---:|---:|---:|
| **Peregrine v2 (`Q5_0-exps`)** | `23.75 GiB` | **8 / 13** | **61.5%** | `3.65h` solve (`5.37h` wall) |
| Stock `Ornith-1.5-35B-A3B` (`Q8_0`) | `35.28 GiB` | `9 / 13` | `69.2%` | `10.2h` total (`47.3m/task`) |
| Peregrine v1 (`pool-16` `Q8_0`) | `35.28 GiB` | `7 / 13` | `53.8%` | - |
| Peregrine v1 (`nopool` `Q8_0`) | `35.28 GiB` | `7 / 13` | `53.8%` | `6.5h` total |

### Per-Task Breakdown

| # | Instance | Peregrine v2 | Stock `Q8_0` | v1 `pool-16` | v1 `nopool` | v2 Solve Time |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `astropy__astropy-13033` | FAIL | FAIL | FAIL | FAIL | `9m 16s` |
| 2 | `astropy__astropy-14995` | **PASS** | PASS | PASS | PASS | `10m 37s` |
| 3 | `astropy__astropy-7336` | **PASS** | PASS | PASS | PASS | `9m 36s` |
| 4 | `django__django-10097` | FAIL | FAIL | FAIL | FAIL | `41m 23s` |
| 5 | `django__django-10880` | **PASS** | PASS | FAIL | PASS | `7m 55s` |
| 6 | `django__django-10973` | FAIL | PASS | PASS | FAIL | `6m 34s` |
| 7 | `django__django-10999` | FAIL | FAIL | FAIL | FAIL | `2m 53s` |
| 8 | `django__django-11066` | **PASS** | PASS | PASS | PASS | `12m 28s` |
| 9 | `django__django-11292` | **PASS** | PASS | PASS | PASS | `13m 50s` |
| 10 | `django__django-11728` | **PASS** | PASS | FAIL | FAIL | `12m 24s` |
| 11 | `django__django-11740` | **PASS** | PASS | PASS | PASS | `13m 14s` |
| 12 | `django__django-11820` | FAIL | FAIL | FAIL | FAIL | `1h 15m` |
| 13 | `django__django-11880` | **PASS** | PASS | PASS | PASS | `3m 01s` |

- **12 / 13 agreement with Stock**: Peregrine v2 matched Stock `Q8_0` on 12 of 13 tasks (all 4 Stock failures and 8 passes, including `django__django-11728` where both Peregrine v1 variants failed), in roughly half the wall time and 37% smaller memory footprint.
- **Agent harness overhead note**: Removing unused OpenHands public skills, dropping `think` and `task_tracker` tools, replacing the 8-phase prompt with a direct 4-step workflow, and setting `temperature: 0.6` with a `2048`-token per-turn thinking cap (`1331` soft landing) reduced Turn 1 prompt overhead by **79.4%** (`17,442` -> `3,588` tokens) and cut `astropy__astropy-14995` solve time from `10m 37s` (`57` calls) down to `3m 07s` (`29` calls).
