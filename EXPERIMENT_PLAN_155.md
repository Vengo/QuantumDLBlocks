# EXPERIMENT_PLAN_155: Wave 136 — Uncapped Split-Gated Sparse, Gate-G4 `E=4 Top-2 (512r)` MoE MLP, & Zero-FLOP `SmearGate` + `Backout` (`<= 0.225 EF`)

**Wave:** `W136` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF)
**Anchor Base:** Wave 135 `Arm J3` (`w135_j3_auto_branch`: `8L × d_real = 768`, `mlp = 1536r`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `4H (0,1,2,3) + Walsh-128 + Purity`, `sparse_min_mult = 0.30`, `234.98 MF/tok`, `958M` tok @ `0.2251` EF -> Official `10.49M` **`3.393737` `baseline` / `3.357909` `carry_kv`**, projected `8×H100` `85M`-row `3.3736` / `3.3327`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.0h` wall-clock cap, `<= 29.0 GiB` Peak HBM guardrail, `>= 220k tok/s` MoE pre-flight gate (with automatic fallback to `4:1` Local MQA + `W=128` on `L0, L1, L2`), `\$0` HF FineWeb shard downloads (up to `14` shards for `0` overlap), unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Pre-Coding Audit of Wave 135 `Arm J2` `carry_kv` Path

A full line-by-line audit of [`src/qdlblocks_jax/wave135_eval_and_autopsy.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave135_eval_and_autopsy.py) (`_w135_carry_step_core`, lines 118–140 & 227–231) and [`tests/test_wave135_sssl_split_gqa.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave135_sssl_split_gqa.py) confirmed **zero code bug** in `split_gated_sparse` `carry_kv` wiring:
- `carry["prev_tok2"]` (`xb[:, -2:]`) and `carry["prev_doc2"]` (`doc_ids[:, -2:]`) pass through `case_lut` into `compute_wave128_sign_hashes_jax` and `gather_wave135_sparse_features_jax(..., split_gated=True)`, which concatenates `(tbl_bi[h_bi] * s_bi, tbl_tri[h_tri] * s_tri)` and applies `compute_wave135_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])` identically to `baseline` (verified `< 1e-3` on `2×128` vs `1×256` live TPU `pytest`).
- Instead, `J2`'s reduced `carry_kv` lift (`-7.5m` vs `-35.8m` on `J3`) was a genuine optimization side-effect of the `g_max = 2.0` cap: starving effective sparse injection amplitude by `13.5×` (`0.0358` vs `0.483`) pushed global attention sharpness `gam` to `125.43` (highest of any Wave 134/135 run) while weakening the `x0` lexical anchor. Wave 136 `Arm K1` removes this ceiling cleanly.

---

## 2. Hypotheses & 3-Arm Autonomous Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm K1 (`w136_k1_uncapped_split_sparse` — Clean 1-Var Fix of `J2` on `J3`, `958M` tok, `234.98 MF/tok`, `0.2251` EF):**
   - *Hypothesis:* Decoupling global amplitude from per-token gating — `scale_o(x0) = in_lambda_o * (0.2 + 1.6 * rational_sigmoid_01(W_o @ x0 + b_o))` for `o in {bi, tri}` (`in_lambda_bi = in_lambda_tri = 1.0`, `W = 0`, `b = 0` -> Step-0 exact `1.0`, unconstrained `in_lambda_o` free to grow to `~7–8`, per-token gate strictly inside `(0.2, 1.8)`) — eliminates `J2`'s `13.5×` sparse starvation while removing cross-order bigram/trigram hash collisions inside the exact same `20.43 GB` HBM (`13.3M × 384` bigram + `13.3M × 384` trigram).
   - *Observables:* `in_lambda_bi`, `in_lambda_tri`, `mean ± std(g_bi, g_tri)`, `sp_rms_bi`, `sp_rms_tri`, and `< 1e-5` `2×128` vs `1×256` `carry_kv` parity.

2. **Arm K2 (`w136_k2_moe4_top2_512r` — Gate-G4 `E=4, Top-2 (512r)` Sparse MoE MLP on `J3`, `~1,140M` tok, `197.38 MF/tok`, `0.2250` EF):**
   - *Hypothesis:* `MLP` owns `46.6%` (`113.25 MF/tok`) of `J3`. Replacing dense `1536r` with `E = 4` `QuadKerr` experts of `512r` (`2×256` exact `v6e` MXU multiple) and `Top-2` active (`1024r` active) cuts `37.75 MF/tok` (net `-37.60 MF/tok` including `0.15 MF/tok` router -> **`1,140M` tokens** @ `0.2250` EF, `13` HF shards, `0` overlap) while increasing total MLP capacity `+33%` (`2048r` vs `1536r`, `+6.3M` params).
   - *100% Gate-G4 Algebraic Router (`0` `exp`/`softmax`):* `u = rational_sigmoid_01(W_r @ h)`, `s = u^2 + 1e-6`, `Top-2` selection, `w_k = s_k / (s_1 + s_2)`, load-balance loss `0.01 * 4 * sum_e(f_e * P_e)` averaged across layers.
   - *True Token-Sorted `jax.lax.ragged_dot`:* Token assignments sorted by expert ID `(2N,)`, `group_sizes = bincount(sorted_exp, 4)`, two `jax.lax.ragged_dot` contractions (`(2N, 768) x (4, 768, 512)` -> `QuadKerr` -> `(2N, 512) x (4, 512, 768)`), and deterministic gather-sum via `inv_order = argsort(order)`. Stiefel `moe_up_real (4, 512, 768)` has `512 < 768` orthonormal rows (`f_scale_moe = 1.0` matches exact `1/sqrt(768)` activation std!) and runs `512×512` short-side Grams in `ANVIL2`.
   - *Automatic Pre-Flight Fallback (`w136_k2_mqa4_w128_fallback`):* If `ragged_dot` fails, exceeds `29.0 GiB` Peak HBM, or runs `< 220k tok/s` in steady `(mb=2, T=2048, ga=16, samp=True)` TPU pre-flight, `Arm K2` automatically falls back to **`4:1` Local MQA (`1` KV head on `L0,1,2,4,5,6`) + `W = 128` on `L0, L1, L2`** (`W=256` on `L4,5,6`, `T=2048` on `L3,7`, `225.54 MF/tok` -> `998M` tok @ `0.2250` EF).

3. **Arm K3 (`w136_k3_smear_backout_stack` — Auto-Winner/Stack + Zero-FLOP `SmearGate` & `Backout`, Exact `0.2250` EF):**
   - *Auto-Selection:* Stack `K1 + K2` if BOTH `K1` and `K2` beat `J3` (`3.393737` `baseline`) by `>= 2.5` mnats (`<= 3.391237`); otherwise start from the best of `{J3, K1, K2}`.
   - *Zero-FLOP Gate-G4 `SmearGate` at `x0`:* `x0' = x0 + (2 * rational_sigmoid_01(W_sm @ x0 + b_sm) * same_prev) * x0_prev`, strictly `<BOS>`-masked (`b_sm = -2.064742` -> Step-0 gentle `0.10` smear), carrying `prev_x0 (B, 1, 768)` across `carry_kv` chunks for `< 1e-5` chunk parity.
   - *Zero-FLOP `Backout` before `flat_homodyne`:* `x_ro = x_final - lam_back * x_L3` (`x_L3` = post-`L3` hidden state, learnable scalar `lam_back` init `0.0`). Log `mean/std(g_smear)` and learned `lam_back`.

---

## 3. Named Constants (Rule 7 Synchronization)

All constants are declared at top-of-file in `src/qdlblocks_jax/wave136_moe_and_sparse.py` and `scripts/run_wave136_moe_and_sparse.py`:
- `WAVE136_SPARSE_GATE_LO = 0.2`, `WAVE136_SPARSE_GATE_SPAN = 1.6` (`g_tok in (0.2, 1.8)`, exact `1.0` at `z = 0`).
- `WAVE136_SPARSE_IN_LAMBDA_INIT = 1.0` (unconstrained per-order `in_lambda_bi`, `in_lambda_tri`).
- `WAVE136_MOE_NUM_EXPERTS = 4`, `WAVE136_MOE_TOP_K = 2`, `WAVE136_MOE_EXPERT_DIM = 512`, `WAVE136_MOE_ROUTER_EPS = 1.0e-6`, `WAVE136_MOE_LB_COEFF = 0.01`, `WAVE136_MOE_STIEFEL_SCALE = 1.0`.
- `WAVE136_SMEAR_BIAS_INIT = -2.064742` (`2 * rational_sigmoid_01(b) == 0.10`), `WAVE136_BACKOUT_LAMBDA_INIT = 0.0`.
- `WAVE136_FALLBACK_LAYER_WINDOWS = (128, 128, 128, 0, 256, 256, 256, 0)`, `WAVE136_FALLBACK_GQA_KV_HEADS = 1`.
- `WAVE136_TARGET_STRAT_HT_EF = 0.2250`, `WAVE136_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE136_MOE_MIN_TPS = 220_000.0`, `WAVE136_MAX_WALL_HOURS = 4.0`, `WAVE136_J3_REF_BASELINE_CE = 3.393737`, `WAVE136_STACK_MARGIN_NATS = 0.0025`, `WAVE136_MAX_SHARDS_CAP = 14`.

---

## 4. Verification Plan
1. Local `pytest tests/test_wave136_moe_and_sparse.py` (budgets, uncapped gate bounds, MoE algebra + LB loss, `SmearGate` `<BOS>` isolation, `Backout` Step-0 identity, `ANVIL2` 3D routing).
2. Local `scripts/ast_signature_and_length_linter.py --strict` and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`).
3. Live TPU `pytest tests/test_wave136_moe_and_sparse.py` verifying `ragged_dot` forward+backward, `SmearGate` `prev_x0` + uncapped split-sparse `< 1e-5` `2×128` vs `1×256` `carry_kv` parity, and `retract_wave136_real_stiefel_ema`.
4. TPU 1-step HBM (`<= 29.0 GiB`) + 3-step `K2` MoE throughput (`>= 220k tok/s`) pre-flight gate before launching `K1 -> K2 -> Auto-K3`.

---

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/run_wave135_sssl_split_gqa.py` (frozen reference), `scripts/monitor_colab_runs.py`.
- **`Build-Before-Launch` Script:** [`scripts/run_wave136_moe_and_sparse.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave136_moe_and_sparse.py) (autonomous pre-flight HBM + MoE `tok/s` gate + automatic `4:1` MQA fallback + `K1 -> K2 -> Auto-K3` runner).
- **`Nice-to-Have` Scripts (Tracked in `scripts/TOOLING_BACKLOG.md`):**
  1. `scripts/tpu_v6e_lifecycle.py`: Declarative multi-zone `v6e-1` queue race, backup cancellation, code sync, detached run monitor, and guaranteed teardown.
  2. `scripts/speedrun_pareto_report.py`: Cross-wave `<= 0.225 EF` Pareto tracker aggregating `.cache/diagnostics/w127..w136*.json`.
