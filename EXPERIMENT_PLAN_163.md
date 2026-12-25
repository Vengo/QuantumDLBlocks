# EXPERIMENT_PLAN_163 — Wave 144: Zero-Init `G1-MLP` (`r = 16`), Contextualized `Engram-L7` Pre-Readout Injection, & Conditional `S1+S2` Stack / `12L × 640` Depth Re-Test

**Wave:** `W144`
**Anchor Base:** **`W142 Q1` (`w142_q1_p3a_cwd25_adamw02`)** — Certified Official `10.49M` FineWeb Shard-0 **`3.356143 baseline` (`38.36%`) / `3.316025 carry_kv` (`38.80%`)**, `-40.12m` carry bonus, `0` NaNs, `23.09 GiB` HBM, `946M` tokens @ `0.2249` Strat-HT EF (`0.2324` All-In EF), projected `8×H100` `85M`-row **`3.3360 baseline / 3.2908 carry_kv`**.
**Optimizer Locked (Across Both TPU & 3090 Rigs):** `ANVIL2` Update-Cautious WD `2.5×` (`0.025`), dense `AdamW` Update-Cautious WD `0.02` (`w_vocab`, `w_embed`, `N×VE`; `0.0` on scalars, biases, `theta_x0`, `Canon-ABCDE/E7`, `G1`, `G1-MLP`, `Engram-L7` gate & projection), `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `sparse_min_mult = 0.30`, `1×` `adam_lr = 4.5e-4` on all gate/conv/projection leaves.

---

## 1. Scientific Hypotheses & Arm Matrix

With optimizer hyperparameters cleanly saturated around `W142 Q1`, Wave 144 pivots 100% back to high-leverage architectural upgrades inside our strict **`0.2250 ± 0.002` exact Strat-HT EF** compute envelope (logging BOTH `exact_strat_ht_ef` and `all_in_ef`):

| Arm | Run Key / Config | Geometry | Sparse Memory (`Iso-HBM`) | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | Target Tokens (`Shards`) | Hypothesis / Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S1`** | `w144_s1_g1_mlp_r16` | `8L × 768`, `1536r` `QuadKerr` + **`G1-MLP r=16`** | `13.3M × (256,128,128,256)` (`20.43 GB`) | `239.54` (`0.2249`) | `247.39` (`0.2323`) | `939M` (`12`) | Zero-init low-rank `768 -> 16 -> 1536` Gate-G4 gate right before `W_down` keeps 100% of `1536r` `QuadKerr` width (avoiding `W142 Q3`'s `1024r` collapse) for dynamic channel suppression at `+0.74%` EF. |
| **`S2`** | `w144_s2_engram_l7_pre_readout` | `8L × 768`, `x0(bi+tri)`, `L2(skip)`, **`L7(4g -> 768d)`** | `13.3M × (256,128,128,256)` (`20.43 GB`) | `238.36` (`0.2250`) | `246.21` (`0.2324`) | `944M` (`12`) | Moving `4-gram (128d)` from `L2` to post-`L7` (gated on final 8-layer globally-contextualized `h_L7`, `Canon-E7`, projected `128 -> 768` + `N1` RMS-invariant fusion right before `flat_homodyne`) injects rare 4-gram specificity directly into readout with `0` KV-cache perturbation and `+0.25%` EF. |
| **`S3_A`** *(if BOTH `S1` & `S2` win)* | `w144_s3_auto_branch` (`Stack_S1_S2`) | `8L × 768`, **`G1-MLP r=16 + Engram-L7`** | `13.3M × (256,128,128,256)` (`20.43 GB`) | `240.13` (`0.2250`) | `247.98` (`0.2324`) | `937M` (`12`) | Tests additive synergy between MLP gating (`S1`) and post-`L7` contextualized 4-gram readout injection (`S2`). |
| **`S3_B`** *(otherwise)* | `w144_s3_auto_branch` (`12L640_on_Best`) | **`12L × 640`**, `1024r` `QuadKerr`, `12×VE`, `9:3` `SSSL` (`L3,L7,L11` global) | **`16.0M × (256,128,128,128)`** (`20.48 GB`) | `242.60–244.52` (`0.2250`) | `248.97–250.88` (`0.2308–0.2310`) | `920M–927M` (`12`) | Tests 50% deeper trunk (`8L -> 12L`, `3` global layers, `12×VE`, `6` `su2_cayley` U-Net skips) + `+20%` more sparse rows (`16.0M` vs `13.3M`, `0%` TPU padding) at iso-EF and iso-HBM on top of the winner of `{Q1, S1, S2}`. |

### Automated Branch Selection Rule (`select_wave144_s3_arm`)
- An arm `X ∈ {S1, S2}` **beats `W142 Q1`** iff `(Q1_base - X_base >= 2.0m OR Q1_carry - X_carry >= 2.0m)` AND neither metric regresses by `> 1.5m` (`X_base - Q1_base <= 1.5m` AND `X_carry - Q1_carry <= 1.5m`).
- **Branch A (`S3_A_STACK`):** Triggered iff **BOTH** `S1` and `S2` beat `W142 Q1`.
- **Branch B (`S3_B_12L640_{Q1|S1|S2}`):** Triggered otherwise, inheriting the single winning architectural toggle from `{Q1, S1, S2}` (ranked by `carry_kv` with `baseline` tiebreak among qualifying winners, defaulting to `Q1` if neither `S1` nor `S2` beats `Q1`).

---

## 2. Top-of-File Named Constants & Mathematical Rationale (Rule 7)

All Wave 144 constants in `src/qdlblocks_jax/wave144_g1mlp_engraml7_12l640.py` and `scripts/run_wave144_arch_suite.py`:

| Constant | Value | File | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE144_G1_MLP_RANK` | `16` | `wave144_g1mlp_engraml7_12l640.py` | Low-rank MLP gate bottleneck (`768 -> 16 -> 1536`, `+1.77 MF/tok` = `+0.74%` EF; preflight-verified `20.65 GiB` in Wave 143). |
| `WAVE144_ENGRAM4_DIMS_768` | `(256, 128, 128, 256)` | `wave144_g1mlp_engraml7_12l640.py` | `128`-lane TPU-aligned `(bi, tri, 4g, skip)` widths at `d_real = 768` (`13.3M × 768 × 2B = 20.43 GB`). |
| `WAVE144_ENGRAM4_DIMS_640` | `(256, 128, 128, 128)` | `wave144_g1mlp_engraml7_12l640.py` | `128`-lane TPU-aligned `(bi, tri, 4g, skip)` widths at `d_real = 640` (`16.0M × 640 × 2B = 20.48 GB`, `0%` TPU padding). |
| `WAVE144_S3B_NUM_LAYERS` | `12` | `run_wave144_arch_suite.py` | 50% deeper trunk with `SSSL` (`9` local `2:1` GQA + `3` global `4:4` MHA at `L3, L7, L11`) and `6` `su2_cayley` mirror skips. |
| `WAVE144_S3B_D_C` | `320` | `run_wave144_arch_suite.py` | `d_real = 640 = 5 × 128` MXU-aligned quadrature width (`-16.7%` readout FLOPs). |
| `WAVE144_S3B_MLP_DIM` | `1024` | `run_wave144_arch_suite.py` | `4 × 256` exact `v6e` MXU multiple for `12L × 640` `qt3_all_int8` `QuadKerr` MLP. |
| `WAVE144_S3B_SPARSE_ROWS` | `16_000_000` | `run_wave144_arch_suite.py` | `+20.3%` more sparse buckets per order at `20.48 GB` iso-HBM (`16.0M × 640 × 2B`). |
| `WAVE144_TARGET_STRAT_HT_EF` | `0.2250` | `run_wave144_arch_suite.py` | Locked speedrun compute ceiling (`± 0.002`), logging BOTH `exact_strat_ht_ef` and `all_in_ef`. |
| `WAVE144_MIN_GAIN_MNATS` | `2.0` | `run_wave144_arch_suite.py` | Minimum gain on `baseline` or `carry_kv` over `W142 Q1` required to promote `S1` or `S2` into `S3`. |
| `WAVE144_MAX_REGRESS_MNATS` | `1.5` | `run_wave144_arch_suite.py` | Maximum tolerable regression on the companion metric when promoting `S1` or `S2`. |
| `WAVE144_Q1_BASE_CE` / `WAVE144_Q1_CARRY_CE` | `3.356143` / `3.316025` | `run_wave144_arch_suite.py` | Certified `W142 Q1` Official `10.49M` anchor baselines. |
| `WAVE144_MAX_HBM_GIB` | `29.0` | `run_wave144_arch_suite.py` | Strict `v6e-1` HBM guardrail verified during 1-step preflight across all 4 variants (`S1, S2, S3_A, S3_B`). |

### Critical Initialization & Causality Invariant (`Engram-L7`)
- At Step 0, the `4-gram` sparse table is zero-initialized (`sp_4g == 0`), so `W_e7 @ sp_4g == 0` and `N1` RMS-invariant fusion `rms_norm(x + 0) * stop_gradient(rms(x)) == x` is **bit-identical to `W142 Q1`**.
- `W_e7` (`(d_ri, w_4g)`) MUST be initialized with variance-preserving `N(0, 1 / sqrt(w_4g))` (NOT zeros!) so Step-1 backward propagates non-zero gradient `W_e7^T @ d(sp_l7)` into the `4-gram` sparse table immediately.
- `Canon-E7` (`(4, w_4g)`) is zero-initialized `fp32`, `<BOS>`-masked via `doc_ids`, and carries a tiny `(B, 3, w_4g)` activation buffer in `carry_kv` (reusing `prev_doc3`, zero KV-cache perturbation across `L0..L_last`).

---

## 3. Planned Code Artifacts (Strict Rule 1–9 Compliance, Zero Legacy Edits)

1. `configs/wave144_arch_suite.json` — Declarative manifest for `S1`, `S2`, `S3_A`, and `S3_B_{Q1,S1,S2}`.
2. `src/qdlblocks_jax/wave144_g1mlp_engraml7_12l640.py` — Flag-free Wave 144 primitives (`Wave144Spec`, `resolve_wave144_engram4_dims`, `init_wave144_sparse_table`, `apply_wave144_l7_engram_inject_jax`, `init_wave144_jax_params`, `partition_wave144_jax_params`, `build_wave144_jax_train_state`, `prepare_wave144_step_weights`, `compute_wave144_per_component_flops_per_token`, `forward_trunk_w144_jax`, `wave144_forward_blended_loss_from_sp_sum`, `make_wave144_jax_train_step`).
3. `src/qdlblocks_jax/wave144_eval_and_autopsy.py` — Continuous `carry_kv` evaluator (supporting `Canon-E7` carry buffer, `G1-MLP` per-layer stats, `L2` skip-only vs `4g+skip` injection, and `12L × 640`) + 5-bucket Rank-CE, `R_PR`, `ParamRMS`, and `p0..255 / p256..2047` autopsy.
4. `scripts/run_wave144_arch_suite.py` — Preflight (`<= 29.0 GiB` across `S1, S2, S3_A, S3_B`) + autonomous `S1 -> S2 -> Auto-S3` runner with `EMA@70%`, Official `10.49M` `baseline` + `carry_kv` certification, and dashboard JSON/log emission.
5. `tests/test_wave144_g1mlp_engraml7_12l640.py` — Unit tests covering Gate-G4 op purity, Step-0 identity for `S1`/`S2`/`S3_A`, non-zero Step-1 `4g` gradient through `W_e7`, exact `< 2e-5` `2×128 == 1×256` `carry_kv` parity across ALL 4 configs (`S1`, `S2`, `S3_A`, `12L×640 S3_B`), `128`-lane alignment of `640d`, `AdamW` CWD leaf scoping, and `select_wave144_s3_arm` decision rules.

---

## 4. Verification & Execution Protocol

1. **Local Verification (Before TPU Provisioning):**
   - `pytest -q tests/test_wave144_g1mlp_engraml7_12l640.py` (`0` skipped)
   - `scripts/ast_signature_and_length_linter.py --strict` across all 4 new Python files (`<= 1,000` SLOC soft, `<= 8` args, zero semicolon packing)
   - `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`)
2. **TPU `v6e-1` Execution (`<= 4.8h` cap):**
   - Race queues across `europe-west4-a`, `us-east5-a`, `us-east5-b`; cancel backups immediately on first `PROVISIONING`.
   - Run live TPU `pytest -q tests/test_wave144_g1mlp_engraml7_12l640.py` before launching detached `setsid nohup` runner.
   - Harvest `.cache/{diagnostics,live_logs,model_cards}/`, unconditionally delete the `v6e-1`, verify `Listed 0 items` across all touched zones, and write `WAVE144_SUMMARY.md`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py --strict`
  - `scripts/verify_agent_compliance.py`
  - `scripts/monitor_colab_runs.py` / dashboard `.cache/{live_logs,model_cards,diagnostics}/`
- **`Build-Before-Launch` Script:**
  - `scripts/run_wave144_arch_suite.py` (deterministic preflight + `S1 -> S2 -> Auto-S3` launcher & Official `10.49M` certifier).
- **`Nice-to-Have` Scripts (Logged to `scripts/TOOLING_BACKLOG.md`):**
  1. `scripts/tpu_v6e_lifecycle.py` — Unified CLI for multi-zone `v6e-1` queue racing, automatic backup cancellation, tarball SCP + `jax[tpu]` bootstrap, detached launch, harvest, and verified zero-item teardown across all zones.
  2. `scripts/wave_ablation_scoreboard.py` — Auto-aggregates `.cache/diagnostics/w13*`–`w144*` JSONs into a live Pareto table (`Strat-HT EF`, `All-In EF`, `Off10M baseline`, `Off10M carry_kv`, `85M`-row projection, `R_PR`, and 5-bucket CE deltas).
