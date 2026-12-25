# EXPERIMENT_PLAN_164 — Wave 145: Full-`768d` Projected 3-Depth Engram (`T1`), `8H` Phrase-Convolved `Canon-CPLM` + `Walsh-m4` (`T2`), & Conditional Triple-Crown / Bounded Rational Born Sharpness (`T3`)

**Wave:** `W145`
**Anchor Base:** **`W144 S2` (`w144_s2_engram_l7_pre_readout`)** — Certified Official `10.49M` FineWeb Shard-0 **`3.352752 baseline` (`38.43%`) / `3.312694 carry_kv` (`38.87%`)**, `-40.06m` carry bonus, `0` NaNs, `23.12 GiB` HBM, `944M` tokens @ `0.2250` Strat-HT EF (`0.2324` All-In EF), projected `8×H100` `85M`-row **`3.3326 baseline / 3.2875 carry_kv`** (just **`7.5 mnats` above `< 3.280`**!).
**Optimizer Locked (Across Both TPU & 3090 Rigs):** `ANVIL2` Update-Cautious WD `2.5×` (`0.025`), dense `AdamW` Update-Cautious WD `0.02` (`w_vocab`, `w_embed`, `8×VE`; `0.0` on scalars, biases, `theta_x0`, `Canon-ABCDE/E0/E2/E7/Cq/Ck`, `G1`, `G1-MLP`, `W_e0/W_e2/W_e7`, and Born sharpness `W_γ / b_γ`), `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `sparse_min_mult = 0.30`, `1×` `adam_lr = 4.5e-4` on all gate/conv/projection/sharpness leaves.

---

## 1. Scientific Hypotheses & Arm Matrix

Wave 145 scales up `W144 S2`'s breakthrough (`Engram-L7` full-width projection: `-3.39m / -3.33m` at `+0.25%` EF & `0` wall-clock tax) and attacks the two biggest remaining orthogonal levers inside our strict **`0.2250 ± 0.002` exact Strat-HT EF** compute ceiling (logging BOTH `exact_strat_ht_ef` and `all_in_ef`):

| Arm | Run Key / Config | Sparse Layout (`20.43 GB` Iso-HBM) | Copy Head (`CPLM` + Walsh) | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | Target Tokens (`Shards`) | Hypothesis / Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T1`** | `w145_t1_fullproj_3depth_engram` | `x0`: `bi(256)->768`, `L2`: `skip(256)->768`, `L7`: `tri(128)+4g(128)->768` | `4H (0..3) + Walsh-m3` | `241.31` (`0.2249`) | `249.16` (`0.2322`) | `932M` (`12`) | Extends `S2`'s full-`768d` projection across all 3 depths (`W_e0`, `W_e2`, `W_e7`) and promotes `trigram (128d)` alongside `4-gram (128d)` to pre-readout `L7` (`Canon-E7 256d`, `N1` RMS-invar, `0` KV-cache perturbation, `+1.24%` EF). |
| **`T2`** | `w145_t2_8h_canon_cplm_walsh_m4` | `S2` (`x0: bi+tri`, `L2: skip`, `L7: 4g->768`) | **`8H (0,0,1,1,2,2,3,3) + Canon-Cq/Ck (512d) + Walsh-m4`** | `243.89` (`0.2251`) | `251.74` (`0.2324`) | `923M` (`12`) | Doubles copy heads (`4H -> 8H` with independent `64×64` Grams), adds `<BOS>`-isolated causal `k=4` `Canon-Cq/Ck` for 4-token contextual phrase matching, and extends Walsh exact-ID to 4-token lock-in `m4` (`a^2 = [1, 8, 32, 128]`). |
| **`T3_A`** *(if BOTH `T1` & `T2` win)* | `w145_t3_auto_branch` (`TripleStack_T1_T2_S1`) | `T1` 3-depth full-`768d` | `T2` `8H Canon-CPLM + Walsh-m4` | `248.61` (`0.2250`) | `256.46` (`0.2321`) | `905M` (`11`) | Triple-crown stack combining `T1` (`3-depth Engram`) + `T2` (`8H Canon-CPLM + Walsh-m4`) + `W144 S1` (`Zero-Init G1-MLP r=16`, `-8.7m` on `Ranks 6–50`). |
| **`T3_B`** *(otherwise)* | `w145_t3_auto_branch` (`Winner_S1_BornSharp`) | Winner of `{S2, T1, T2}` | Winner of `{S2, T1, T2}` | `240.13–245.66` (`0.2250`) | `247.98–253.51` (`0.2322–0.2324`) | `916M–937M` (`12`) | Stacks `W144 S1` (`Zero-Init G1-MLP r=16`) + Gate-G4 Per-Token Bounded Rational Born Sharpness `s2*(1 + γ(h)*s2/(1+s2))` (`0` extra GEMMs, `0` extra HBM, 100% unbiased under Stratified-HT) onto the single best config across `{S2, T1, T2}`. |

### Automated Branch Selection Rule (`select_wave145_t3_arm`)
- An arm `X ∈ {T1, T2}` **beats `W144 S2`** iff `(S2_base - X_base >= 1.5m OR S2_carry - X_carry >= 1.5m)` AND neither metric regresses by `> 1.5m` (`X_base - S2_base <= 1.5m` AND `X_carry - S2_carry <= 1.5m`).
- **Branch A (`T3_A_TRIPLE_STACK`):** Triggered iff **BOTH** `T1` and `T2` beat `W144 S2`.
- **Branch B (`T3_B_G1MLP_SHARP_{S2|T1|T2}`):** Triggered otherwise, inheriting the qualifying winner (if 1 beats `S2`) or `S2` (if neither clears `>= 1.5m`), and stacking `G1-MLP r=16` + Bounded Rational Born Sharpness.

---

## 2. Top-of-File Named Constants & Mathematical Rationale (Rule 7)

All Wave 145 constants in `src/qdlblocks_jax/wave145_cplm8_and_sharp_born.py`, `src/qdlblocks_jax/wave145_fullproj_engram_and_suite.py`, and `scripts/run_wave145_arch_suite.py`:

| Constant | Value | File | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE145_COPY_SHIFTS_8H` | `(0, 0, 1, 1, 2, 2, 3, 3)` | `wave145_cplm8_and_sharp_born.py` | `8H` CPLM: 2 independent `64d` heads at each shift `0..3` (`512d` Q/K total, `8` `64×64` Grams in `ANVIL2`). |
| `WAVE145_WALSH_A4_RAW_INIT` | `11.313708` (`sqrt(128)`) | `wave145_cplm8_and_sharp_born.py` | Initializes `a^2 = [1, 8, 32, 128]` for exact `[m1, m2, m3, m4]` 4-token Walsh phrase lock-in. |
| `WAVE145_SHARP_GAMMA_MAX` | `4.0` | `wave145_cplm8_and_sharp_born.py` | Bounded rational Born sharpness `γ(h) = 4.0 * rational_sigmoid_01(W_γ @ rms_norm(h) + b_γ)` (`∈ (0, 4)`). |
| `WAVE145_SHARP_BIAS_INIT` | `-6.0` | `wave145_cplm8_and_sharp_born.py` | Near-zero Step-0 sharpness (`γ_0 ≈ 0.027`) with algebraic non-vanishing gradient (`W_γ = 0.0`, `1×` LR, `0` WD). |
| `WAVE145_SHARP_UP_SAT_CAP` | `1.0e3` | `wave145_cplm8_and_sharp_born.py` | Overflow-free cap (`1e3^8 = 1e24 << 3.4e38`) for `s2 = up^8`, ensuring `sat = s2/(1+s2)` is independent of `up_max` (100% unbiased under Stratified-HT!). |
| `WAVE145_TARGET_STRAT_HT_EF` | `0.2250` | `run_wave145_arch_suite.py` | Locked speedrun compute ceiling (`± 0.002`), logging BOTH `exact_strat_ht_ef` and `all_in_ef`. |
| `WAVE145_S2_BASE_CE` / `WAVE145_S2_CARRY_CE` | `3.352752` / `3.312694` | `run_wave145_arch_suite.py` | Certified `W144 S2` Official `10.49M` all-time anchor records. |
| `WAVE145_MIN_GAIN_MNATS` / `WAVE145_MAX_REGRESS_MNATS` | `1.5` / `1.5` | `run_wave145_arch_suite.py` | Auto-T3 promotion threshold (`>= 1.5m`) and companion regression guard (`<= 1.5m`). |
| `WAVE145_MAX_HBM_GIB` | `29.0` | `run_wave145_arch_suite.py` | Strict `v6e-1` HBM guardrail verified across `T1`, `T2`, `T3_A`, and `T3_B` in 1-step full-vocab preflight. |
| `WAVE145_MAX_WALL_HOURS` | `5.0` | `run_wave145_arch_suite.py` | Session wall-clock cap accommodating all 3 `~85m` arms + preflight + Official `10.49M` certs comfortably. |

### Critical Mathematical & Causality Invariants
1. **Unbiased Stratified-HT Under Bounded Rational Born Sharpness:**
   - Because `sat(i, v) = s2 / (1 + s2)` uses the **unscaled** `s2 = min(up, 1e3)^8` (strictly independent of candidate-set `up_max`), `score(i, v) = phi_raw(i, v) * (1 + γ(h_i) * sat(i, v))` depends exclusively on `(h_i, v)`. Therefore `E[Z_hat] == Z_full` holds **identically** under Stratified-HT, and the single-pass Rule-9 `custom_vjp` backward computes exact `(d_z, d_w_eff, d_w_pos, d_s, d_d, d_gamma_coinc, d_gamma_tok)` with `O(1)` gradient at large `s2` (`(8 * inv_rad) * [1 + γ * sat * (1 - sat) / M]`).
2. **Exact Zero `<BOS>` Leakage & Cross-Chunk `carry_kv` Parity:**
   - `Canon-Cq` & `Canon-Ck` (`(4, 512)`) apply `<BOS>`-masked causal `k=4` depthwise convolution on `q_copy_proj` and `k_copy_proj` using `(B, 3, 512)` carry buffers (`canon_cq_cache`, `canon_ck_cache`) and `prev_doc3`.
   - `Walsh-128 m4` extends `prev_q2 -> prev_q3` (reusing `carry["copy_tok_cache"][:, -3:]` and `carry["copy_doc_cache"][:, -3:]`, `0` new token carry arrays) and masks every lag `1..3` strictly by `q_doc[t] == q_doc[t - lag]`.
3. **Exact Step-0 Identity & Step-1 Sparse Gradient Flow (`T1`):**
   - `W_e0 (768, 256)`, `W_e2 (768, 256)`, `W_e7 (768, 256)` are variance-preserving `N(0, 1/sqrt(w_in))` (NOT zeros), while all 4 sparse tables start at `0.0` -> Step-0 output is bit-identical to `W144 S2`, and Step-1 backward immediately delivers non-zero gradients into all 4 tables (`bi`, `tri`, `4g`, `skip`).

---

## 3. Planned Code Artifacts (Strict Rule 1–9 Compliance, Zero Legacy Edits)

1. `configs/wave145_arch_suite.json` — Declarative manifest for `T1`, `T2`, `T3_A_TRIPLE_STACK`, and `T3_B_G1MLP_SHARP_{S2,T1,T2}`.
2. `src/qdlblocks_jax/wave145_cplm8_and_sharp_born.py` — `8H` phrase-convolved `Canon-CPLM` + `Walsh-128 m4` + single-pass Rule-9 `custom_vjp` Bounded Rational Born Sharpness readout.
3. `src/qdlblocks_jax/wave145_fullproj_engram_and_suite.py` — `Wave145Spec`, 3-depth full-`768d` projected Engram, init/partition/train-state/hoist/dual-EF FLOP audit, trunk, blended loss, and donated train step.
4. `src/qdlblocks_jax/wave145_eval_and_autopsy.py` — Continuous `carry_kv` certifier (`make_wave145_tpu_eval_fns`) + full Wave 145 autopsy (`run_wave145_full_autopsy`).
5. `scripts/run_wave145_arch_suite.py` — Autonomous preflight (`<= 29.0 GiB`) + `T1 -> T2 -> Auto-T3` runner (`<= 5.0h` cap) + Official `10.49M` certifier.
6. `tests/test_wave145_arch_suite.py` — Comprehensive `pytest` verification suite.

---

## 4. Verification & Execution Protocol

1. **Local Verification (Before TPU Provisioning):**
   - `pytest -q tests/test_wave145_arch_suite.py` (`0` skipped)
   - `scripts/ast_signature_and_length_linter.py --strict` across all 5 new Python files (`<= 1,000` SLOC soft, `<= 8` args, zero semicolon packing)
   - `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`)
2. **TPU `v6e-1` Execution (`<= 5.0h` cap):**
   - Race queues across `europe-west4-a`, `us-east5-a`, `us-east5-b`; cancel backups immediately on first `PROVISIONING`.
   - Run live TPU `pytest -q tests/test_wave145_arch_suite.py` before launching detached `setsid nohup` runner.
   - Harvest `.cache/{diagnostics,live_logs,model_cards}/`, unconditionally delete the `v6e-1`, verify `Listed 0 items` across all touched zones, and write `WAVE145_SUMMARY.md`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py --strict`
  - `scripts/verify_agent_compliance.py`
  - `scripts/monitor_colab_runs.py` / dashboard `.cache/{live_logs,model_cards,diagnostics}/`
- **`Build-Before-Launch` Script:**
  - `scripts/run_wave145_arch_suite.py` (deterministic preflight + `T1 -> T2 -> Auto-T3` launcher & Official `10.49M` certifier).
- **`Nice-to-Have` Scripts (Deferred per user direction until post-Wave 145):**
  1. `scripts/tpu_v6e_lifecycle.py` — Multi-zone `v6e-1` race, bootstrap, harvest, and verified zero-item teardown CLI.
  2. `scripts/wave_ablation_scoreboard.py` — Auto-aggregated W130–W145 dual-EF Pareto table generator.
