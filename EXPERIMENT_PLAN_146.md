# EXPERIMENT_PLAN_146 — Wave 127 Sub-`0.23 EF` Pure-Quantum Speedrun Pilot (`Arm C1: WY c_sz=128` vs `Arm C2: No WY`)

## 1. Objective & North Star
Attack the **Modded-NanoGPT `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE in `< 39s` on `8xH100`** (`5.8–6.0 PF/s` sustained FP8 → hard compute ceiling **`<= 0.22–0.23 EF`**). Wave 125/126's `8L x d_real=2048` trunk sits at `~1.55–2.07 EF` (`~7x` above budget). Wave 127 tests a **`3x` smaller dense trunk** (`~0.53–0.61 GFLOPs/tok`) paired with **`16M`-row zero-FLOP indexed-sparse n-grams** (`8M x 32` Bigram + `8M x 32` Trigram) over **`330M` tokens** (`~0.175–0.202 EF`) on our active GCP `v6e-1` (`qdl-v6e-test`, deleting it immediately on completion).

## 2. Paired Experimental Design & Hypotheses
- **Pre-Flight Gate (`~60s`, `--preflight-only`)**:
  - Sweep `mb in {2, 4}` at `T=2048, B=64K` on `v6e-1` (`BQ=256, BK=512`, `c_sz=128`).
  - **Hard Guardrail**: Verify `5_opt` (Muon + AdamW + indexed sparse Adagrad) stays **`< 10%`** of step time (zero `8M`-row dense scan, zero dense `m/v` allocation over `536.9M` sparse weights).
- **Arm C1 (`w127_c1_wy128_330m`, `330M` tokens, `~0.202 EF`)**:
  - Compact `B1-poly` dense trunk: `8L x d_c=512` (`d_real=1024`), `H=4 x 128r` (`1024 -> 512 -> 1024`, `BQ=256, BK=512`), `3072r` `qt3_mlp` INT8 MLP, real `Compact-WY` (`c_sz=128, d_wy_h=64`), direct real `8xVE`, static cooldown MTP skip (`tau >= 0.35`), `A2+S2` readout.
  - Indexed-sparse `8M x 32` Bigram + `8M x 32` Trigram (`<BOS>`-isolated, `1.07 GB` BF16 tables + `134 MB` 1D per-row Adagrad `v/cnt` state with exact in-batch count deduplication `c_batch = row_cnt[h] - c_old`) projected `64 -> 1024` into `x0` (`real_unitary`) + zero-init causal skip into `x_final` (`real_muon`).
  - `330M`-tuned schedule: `16K -> 32K -> 64K` batch ramp (`0.0:16384,0.25:32768,0.65:65536`), `cd = 0.65 linear`, `min_lr_ratio = 0.10`, `muon_lr = 0.015`, `adam_lr = 0.00045`, `sparse_lr = 0.05`, tail EMA (`16M–27M` horizon).
- **Arm C2 (`w127_c2_nowy_330m`, `330M` tokens, `~0.175 EF`)**:
  - Exact same trunk & schedule with `wy_kind="none"` to isolate real `Compact-WY`'s quality vs. wall-clock/EF tradeoff on both Official `10.49M` **`baseline`** (primary Modded-NanoGPT metric) and **`carry_kv_wy`**.

## 3. Named Constants (Rule 7 Synchronized with `src/qdlblocks_jax/wave127_speedrun_model.py` & `scripts/run_wave127_speedrun.py`)
| Constant | Value | Rationale |
| --- | --- | --- |
| `WAVE127_DEFAULT_SPARSE_BI_ROWS` | `8_388_608` | High-row low-collision `<BOS>` bigram table (`512 MB` BF16) |
| `WAVE127_DEFAULT_SPARSE_TRI_ROWS` | `8_388_608` | High-row low-collision `<BOS>` trigram table (`512 MB` BF16) |
| `WAVE127_DEFAULT_SPARSE_DIM` | `32` | Narrow per-row dim keeping active gathered `(mb, T, 32)` tiny (`~256 KB`) |
| `WAVE127_DEFAULT_WY_CHUNK_SIZE` | `128` | Trillium `v6e-1` profiler winner (`-28.8%` WY latency at locked `d_wy_h=64`) |
| `WAVE127_DEFAULT_BLOCK_Q` / `BLOCK_K` | `256` / `512` | Trillium `256x256` MXU Pallas winner (`-31.6%` attn latency) |
| `WAVE127_SPARSE_IN_LAMBDA_INIT` | `0.15` | Matches Wave 123/126 non-disruptive Step-0 injection into `x0` |
| `WAVE127_SPARSE_OUT_LAMBDA_INIT` | `1.0` | Paired with exact zero-init `out_proj_real` for 1-hop rare n-gram skip |
| `WAVE127_SPARSE_TABLE_INIT_STD` | `0.02` | Small BF16 init ensuring row-0 exact zero and smooth Step-0 CE |
| `WAVE127_SPARSE_LR_DEFAULT` | `0.05` | Per-row Adagrad LR staying cleanly above BF16 ULP over `330M` tokens |
| `WAVE127_SPARSE_WD_DEFAULT` | `1.0e-4` | Gentle active-row decay (applied once per batch via `1 / c_batch`) |
| `WAVE127_SPARSE_STEP_CLIP` | `0.25` | Hard per-update bound guarding BF16 numerical stability |
| `WAVE127_SPARSE_RMS_EPS` | `1.0e-8` | Denominator floor for `_rsqrt_jax` (0 forbidden ops, Gate G4 PASS) |
| `WAVE127_DEFAULT_BATCH_STAGES` | `0.0:16384,0.25:32768,0.65:65536` | High-step-count `330M` speedrun ramp (`~8,000+` optimizer steps) |
| `WAVE127_DEFAULT_MIN_LR_RATIO` | `0.10` | Raised cooldown floor preventing late-step stall on `330M` horizon |
| `WAVE127_DEFAULT_MUON_LR` / `ADAM_LR` | `0.015` / `0.00045` | `1.5x` peak LR tuned for narrower `d_real=1024` & shorter `330M` run |
| `WAVE127_PREFLIGHT_OPT_CEILING_PCT` | `10.0` | Hard pre-flight gate ensuring indexed sparse updates never bottleneck TPU |

## 4. Verification & Certification Plan
1. `pytest -q tests/test_wave127_speedrun_model.py`: Arm C1 & C2 JAX→CUDA round-trip, `<BOS>` isolation + chunk carry, in-batch duplicate-hash deduplication (`1-hit == 50-hit` bounded step), `INT8_DELTA == 0.0`, and `EF <= 0.22`.
2. `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`).
3. `60s` `v6e-1` `--preflight-only` gate (`mb in {2, 4}` + `5_opt < 10%`).
4. Sequential `Arm C1` + `Arm C2` (`330M` each) on `qdl-v6e-test`, immediate checkpoint harvest, **immediate `qdl-v6e-test` deletion**, and local RTX 5060 Ti Official `10.49M` **`baseline`** + **`carry_kv_wy`** certification via `scripts/eval_wave127_cuda.py`.

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used**: `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts**: `scripts/run_wave127_speedrun.py` (with integrated `--preflight-only` `mb` & `5_opt` gate) and `scripts/eval_wave127_cuda.py`.
- **`Nice-to-Have` Scripts**: (1) A unified `scripts/gcp_tpu_fleet.py` wrapper for deterministic `v6e-1` bundle sync, detached queue launch, checkpoint harvest, and auto-delete-on-exit; (2) An `EF` vs. Official `10.49M` Pareto frontier plotter (`scripts/plot_ef_pareto.py`) comparing our sub-`0.23 EF` pilots against the `< 3.280 @ 0.23 EF` speedrun frontier.
