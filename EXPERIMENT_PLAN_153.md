# EXPERIMENT_PLAN_153 — Wave 134: `4H (0,1,2,3) + Walsh` CPLM, `tau_full=0.92` + `sparse_min_mult=0.30`, `8L×512 + 20M` Width Floor, & `4×` Sparse-Row Slope Anchor

**Wave:** `W134` | **Base:** Wave 133 `Arm H3` (`8L × 768`, `mlp = 1536r`, `3H (1,2,3) + Walsh-128 + Purity`, `3.413253` baseline / `3.385069` carry_kv @ `0.2250` Strat-HT EF)
**Target Hardware:** Single GCP TPU `v6e-1` (`<= 4.0h` wall-clock cap, `<= 29.0 GiB` HBM guardrail, `$0` HF shard downloads up to `14` shards, unconditional deletion on completion/error)
**North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) inside `<= 0.225` exact Strat-HT EF (`< 39s` on `8×H100`).

---

## 1. Hypotheses

1. **H1 (`Arm I1` — `4H (0,1,2,3) + Walsh-128` + `tau_full = 0.92` + `sparse_min_mult = 0.30`):**
   - Adding unshifted `H0 (shift = 0)` (pure entity/topic repeat, which claimed `36.34%` of copy mass on 3090 `SR-4a`) alongside `shifts = 1, 2, 3` + frozen `128`-D Walsh-Hadamard exact-ID head (`4H` power-of-2 MXU alignment, `< 0.5%` EF) improves Official `10.49M` `baseline` and `carry_kv`.
   - Holding Stratified-HT (`K = 4,096`, `top-1,024 povm_w`) from `tau = 0.85 -> 0.92` incurs zero transition spike while reinvesting `~16.7 MF/tok` saved readout FLOPs into `+45M` tokens (`783M -> ~828M` @ exact `0.2250` Strat-HT EF).
   - Raising `sparse_min_mult = 0.30` (while dense LR continues decaying linearly to `0.10`) lifts late-cooldown BF16 `nz_frac` from `0.797` to `> 0.90` without destabilizing dense weights (`0` NaN skips).
   - Together, `Arm I1` breaks **`< 3.400` Official `10.49M` `baseline`** and **`< 3.375` `carry_kv`** inside `0.2250` EF.
2. **H2 (`Arm I2` — `8L × 512`, `mlp = 1536r`, `20M × 512` Sparse @ `~1.15B` tok, exact `0.2250` EF):**
   - Tests the width floor (`d_real: 768 -> 512`, `2×256` MXU-aligned, `H = 4×128r`, `20M × 512 = 20.48 GB` BF16 `+50%` sparse rows, `~1.15B` tokens = `+39%` more tokens than `I1` across `13` zero-overlap FineWeb shards) to locate the exact width-vs-tokens optimum inside `0.2250` EF.
3. **H3 (`Arm I3` — Exact `4×` Sparse-Row Scaling Anchor, `3.325M × 768`):**
   - Bit-for-bit identical to `Arm I1` except `sparse_rows: 13.3M -> 3.325M` (`-2.0` row doublings), yielding an unconfounded measurement of `mnats_per_row_doubling = (CE_I3 - CE_I1) / 2` and a direct quantitative projection of scaling `13.3M -> 85M` sharded rows (`+2.676` doublings) on `8×H100`.

---

## 2. Planned Changes (Zero Edits to Frozen Wave 103–133 Files)

- [`src/qdlblocks_jax/wave134_4h_cplm_and_flops.py`](src/qdlblocks_jax/wave134_4h_cplm_and_flops.py): `Wave134VariantSpec`, `4H (0,1,2,3)` (and `3H (0,1,2)` fallback) batched `CPLM` + Walsh-128 + Purity forward/step, decoupled `sparse_min_mult = 0.30` schedule, exact per-component FLOPs/tok calculator, and `I3 vs I1` sparse-row slope & `85M` projection helper.
- [`src/qdlblocks_jax/wave134_eval_and_autopsy.py`](src/qdlblocks_jax/wave134_eval_and_autopsy.py): Official `10.49M` `baseline` + `carry_kv` certifiers for `4H (0,1,2,3) + Walsh + Purity` (`< 1e-5` `2×128` vs `1×256` carry parity) + 5-bucket Rank-CE, `R_PR`, and per-shift `mean_g_0..3`, `mean_g_wh` autopsy.
- [`scripts/run_wave134_frontier_and_slope.py`](scripts/run_wave134_frontier_and_slope.py): Autonomous `v6e-1` runner with 1-step `<= 29.0 GiB` HBM pre-flight (`4H -> 3H (0,1,2)` auto-fallback for `I1`, plus `I2` `20M × 512` check), per-component FLOP table printout, `I1 -> I2 -> I3` sequential execution, `<= 4.0h` wall-clock guardrail, and `8×H100` `85M`-row projection report.
- [`tests/test_wave134_frontier_and_slope.py`](tests/test_wave134_frontier_and_slope.py): Unit & live-TPU integration tests covering FLOPs sum, `shift=0` causality + `2×128` vs `1×256` carry parity, `sparse_min_mult=0.30` schedule, `8L × 512` init/partition, and JAX end-to-end steps.
- [`configs/wave134_frontier_and_slope.json`](configs/wave134_frontier_and_slope.json): Declarative Wave 134 arm manifest.

---

## 3. Named Constants & Rationale (Rule 7 Synchronized)

| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `WAVE134_COPY_SHIFTS_4H` | `(0, 1, 2, 3)` | Adds `H0 (shift=0)` entity/topic repeat to `H1..H3 (1,2,3)` with power-of-2 `4H` MXU alignment. |
| `WAVE134_COPY_SHIFTS_3H_FALLBACK` | `(0, 1, 2)` | Automatic HBM guardrail fallback if `4H` exceeds `29.0 GiB` in 1-step pre-flight. |
| `WAVE134_DEFAULT_FULL_VOCAB_TAU` | `0.92` | Holds Stratified-HT (`K=4,096`, `top-1,024 povm_w`) through `92%` of tokens, saving `~16.7 MF/tok`. |
| `WAVE134_DEFAULT_SPARSE_MIN_MULT` | `0.30` | Keeps BF16 sparse SGD above half-ULP floor through `tau = 1.0` (`nz_frac > 0.90`) while dense LR decays to `0.10`. |
| `WAVE134_TARGET_STRAT_HT_EF` | `0.2250` | Exact Strat-HT EF compute ceiling (`<= 39s` on `8×H100`), matching Wave 133 ruler. |
| `WAVE134_I1_SPARSE_ROWS` | `13_300_000` | `13.3M × 768` BF16 (`20.43 GB`) case-canonicalized sign-trick table. |
| `WAVE134_I2_SPARSE_ROWS` | `20_000_000` | `20.0M × 512` BF16 (`20.48 GB`, `+50%` rows) iso-HBM table for `8L × 512`. |
| `WAVE134_I3_SPARSE_ROWS` | `3_325_000` | Exact `1/4` (`-2.0` doublings) of `I1` rows (`5.11 GB`) for unconfounded row-slope measurement. |
| `WAVE134_H100_8X_TARGET_SPARSE_ROWS` | `85_000_000` | Reference sharded `8×H100` sparse row count (`+2.676` doublings over `13.3M`). |
| `WAVE134_PREFLIGHT_MAX_HBM_GIB` | `29.0` | Peak HBM guardrail on `31.25 GiB` `v6e-1`. |
| `WAVE134_MAX_WALL_HOURS` | `4.0` | Hard autonomous TPU session wall-clock cap. |

---

## 4. Verification & Testing Gate

1. Local AST `--strict` lint (`<= 1,000` SLOC, `<= 8` args, `<= 40` nested SLOC) and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `0` forbidden ops, `0` frozen-file edits).
2. Local `pytest tests/test_wave134_frontier_and_slope.py` PASS + live `v6e-1` TPU `pytest` PASS (verifying `4H (0,1,2,3) + Walsh` `2×128` vs `1×256` carry parity `< 1e-5` and `8L × 512` training step `0` NaNs).
3. TPU 1-step Peak-HBM pre-flight (`<= 29.0 GiB`) for `I1` and `I2` before launching training.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py` (Rule 1–5 static AST audit)
  - `scripts/verify_agent_compliance.py` (6-gate + `pytest` verification)
- **`Build-Before-Launch` Script:**
  - `scripts/run_wave134_frontier_and_slope.py`: Autonomous 3-arm runner with 1-step HBM pre-flight, per-component FLOP breakdown printer, `sparse_min_mult=0.30` decoupled schedule, Official `10.49M` TPU certifier, and `I3 vs I1` `8×H100` `85M`-row projection calculator.
- **`Nice-to-Have` Scripts (Surfaced for Backlog):**
  - `scripts/tpu_v6e_lifecycle.py`: Reusable single-CLI launcher to race-queue `v6e-1` across zones, auto-cancel losing queues, bootstrap `~/qdl`, stream logs, harvest `.cache/{diagnostics,live_logs,model_cards}`, and unconditionally delete the TPU in a `try/finally` wrapper.
  - `scripts/speedrun_pareto_report.py`: Aggregates all `.cache/diagnostics/w127..w134*.json` files into a unified EF vs Val CE Pareto table + sparse-row / width / depth regression fit.
