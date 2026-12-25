# EXPERIMENT_PLAN_161 — Wave 142: `ANVIL2` Cautious WD `2.5×` + Dense `AdamW` Cautious WD `0.02`, `n = 2` Exact Birkhoff `mHC`, & Iso-FLOP `1024r` Gate-G4 `GLU-QuadKerr` MLP

**Wave:** `W142` | **Hardware:** Single GCP `v6e-1` (`31.25 GiB` HBM, `918 BF16 TF`, `<= 4.8h` cap, unconditional deletion)
**Anchor Base:** **`W141 P3_A` (`w141_p3a_canon_abcde_plus_g1`)** — Official `10.49M` FineWeb Shard-0 **`3.365064 baseline` (`38.29%`) / `3.327451 carry_kv` (`38.70%`)** at `0.2249` Strat-HT EF / `0.2324` All-In EF (projected `8×H100` `85M`-row: `3.3450 / 3.3023`).
**Compute Budget:** Exact **`0.2250 ± 0.002` Strat-HT EF** (logging BOTH `exact_strat_ht_ef` and `all_in_ef` including `MTP + Walsh + CPLM + Canon-ABCDE + G1 + mHC`), `<= 29.0 GiB` HBM, `0` edits to frozen Wave 103–141 files, `100%` Gate-G4 op-pure (`0` `exp`/`softmax`/`relu`/`sqrt`).

---

## 1. Hypotheses

1. **H1 (`Arm Q1` — Zero-FLOP Update-Cautious WD Upgrade from 3090 `SR-11b`, `0` Extra FLOPs):**
   - Raising `ANVIL2` Update-Cautious WD (`(u_b * p) > 0`) from `1.5×` (`0.015`) to **`2.5×` (`0.025`)** on `real_muon` matrices AND applying Update-Cautious `AdamW` WD (`(u_adam * p) > 0`, **`wd = 0.02`**) strictly to the dense vocabulary/embedding tables (`readout.w_vocab`, `read_in.fat_readin.phase_table.phase_fp32`, and `ve_banks.{0..7}.phase_table.phase_fp32` — keeping `0.0` WD on `psi0_highway.theta_x0`, scalars, biases, sparse gates, `Canon-ABCDE`, `G1`, and `mHC`) delivered `-9.22m` on 3090 (`SR-11b`, with a `-90.5m` late cooldown slingshot despite `+8–16m` higher plateau CE).
   - **Target:** Break `< 3.356 baseline` / `< 3.320 carry_kv` at `946M` tokens (`0.2249` Strat-HT EF, `0` extra FLOPs), pushing projected `8×H100` `85M`-row `carry_kv` below `3.295`.
2. **H2 (`Arm Q2` — Pre-Verified `n = 2` Exact Birkhoff `mHC` on Winner of `{P3_A, Q1}`, `+0.16%` EF):**
   - Enabling `n = 2` Exact Birkhoff `mHC` (`X = (X0, X1)`, exact `2×2` doubly-stochastic mixing `[[1-alpha, alpha], [alpha, 1-alpha]]`, `0` Sinkhorn iters, `0` `exp`, `b_res = -3.0`, `0` new carry buffers, `1×` `4.5e-4` LR, `0` WD) adds only `0.369 MF/tok` (`+0.16%` EF -> `944M` tok) while enabling dual-stream residual specialization across depth.
   - **Target:** Non-trivial learned `alpha` and `w_pre / w_post` stream divergence with `>= 2.0m` Official `10.49M` improvement over its parent.
3. **H3 (`Arm Q3` — Iso-FLOP Gate-G4 `1024r` `GLU-QuadKerr` MLP on Winner of `{P3_A, Q1, Q2}`, `0.00` Extra Dense FLOPs):**
   - Replacing our 2-matrix ungated `1536r` `QuadKerr` MLP (`2 × 768 × 1536 = 2,359,296` params/layer, `113.25 MF/tok`) with a 3-matrix Gate-G4 algebraic gated `GLU-QuadKerr` MLP at `d_ff = 1024r` (`3 × 768 × 1024 = 2,359,296` params/layer = **exact `0.00` extra dense FLOPs, exact same param count, exact `4 × 256` `v6e` MXU multiple**):
     - `u = W_up @ h_m` (`(1024, 768)`, `real_unitary` Stiefel, `qt3_all_int8`)
     - `g = W_gate @ h_m` (`(1024, 768)`, `real_muon` `ANVIL2`, `qt3_all_int8`)
     - `y = W_down @ (_quad_kerr_jax(CanonD(u)) * (2.0 * rational_sigmoid_01(g)))` (`W_down`: `(768, 1024)`, `real_muon` `ANVIL2`, `qt3_all_int8`)
   - **Target:** Multiplicative input-dependent channel gating inside the MLP improves representational selectivity per FLOP at exact `0` FLOP / `0` HBM overhead, with healthy per-layer `mean ± std(g_mlp)` around `1.0`.

---

## 2. Top-of-File Named Constants & Architectural Equations (Rule 7 Synchronization)

| Constant | Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE142_ANVIL_WD_MULT_2P5X` | `2.5` | `wave142_cwd25_mhc_and_glu.py` | `SR-11b` `2.5×` Update-Cautious WD (`wd_eff = 0.025`) on `real_muon` leaves (`(u_b * p) > 0`). |
| `WAVE142_ANVIL_WD_MULT_1P5X` | `1.5` | `wave142_cwd25_mhc_and_glu.py` | Frozen `W141 P3_A` baseline `1.5×` (`wd_eff = 0.015`) fallback if `Q1` does not win. |
| `WAVE142_ADAMW_TABLE_WD` | `0.02` | `wave142_cwd25_mhc_and_glu.py` | `SR-11b` Update-Cautious `AdamW` WD (`(u_adam * p) > 0`) on `w_vocab`, `w_embed`, `8×VE` only. |
| `WAVE142_GLU_MLP_REAL_DIM` | `1024` | `wave142_cwd25_mhc_and_glu.py` | Iso-FLOP & iso-param `GLU-QuadKerr` width (`3 × 768 × 1024 == 2 × 768 × 1536 == 2,359,296`). |
| `WAVE142_UNGATED_MLP_REAL_DIM` | `1536` | `wave142_cwd25_mhc_and_glu.py` | `W141 P3_A` ungated `QuadKerr` width (`Q1` and `Q2`). |
| `WAVE142_TARGET_STRAT_HT_EF` | `0.2250` | `run_wave142_cwd25_mhc_glu_suite.py` | Locked Wave 131–142 `Strat-HT` compute budget (`± 0.002`). |
| `WAVE142_MAX_WALL_HOURS` | `4.8` | `run_wave142_cwd25_mhc_glu_suite.py` | Session cap ensuring all 3 `~88m` arms complete + certify comfortably. |
| `WAVE142_PREFLIGHT_MAX_HBM_GIB` | `29.0` | `run_wave142_cwd25_mhc_glu_suite.py` | Hard HBM ceiling on `31.25 GiB` `v6e-1`. |
| `WAVE142_P3A_ANCHOR_BASELINE_CE` | `3.365064` | `run_wave142_cwd25_mhc_glu_suite.py` | Certified `W141 P3_A` Official `10.49M` `baseline` anchor. |
| `WAVE142_P3A_ANCHOR_CARRY_CE` | `3.327451` | `run_wave142_cwd25_mhc_glu_suite.py` | Certified `W141 P3_A` Official `10.49M` `carry_kv` anchor. |
| `WAVE142_PROMOTE_MIN_GAIN` | `0.0020` | `run_wave142_cwd25_mhc_glu_suite.py` | `>= 2.0` mnat win threshold to inherit `Q1` into `Q2` and `Q1`/`Q2` into `Q3`. |
| `WAVE142_PROMOTE_MAX_REGRESS` | `0.0015` | `run_wave142_cwd25_mhc_glu_suite.py` | Maximum allowed regression (`1.5m`) on the non-winning metric when promoting. |

### Exact Update-Cautious `AdamW` Equation (`apply_wave142_adamw_cautious_wd_leaf_jax`)
For `p ∈ {readout.w_vocab, read_in.fat_readin.phase_table.phase_fp32, ve_banks.{0..7}.phase_table.phase_fp32}`:
- `m_t = b1 * m_{t-1} + (1 - b1) * g_t`, `v_t = b2 * v_{t-1} + (1 - b2) * g_t^2`
- `u_adam = (m_t / (1 - b1^t)) / (sqrt(v_t / (1 - b2^t)) + eps)`
- `dec = wd * p` if `(u_adam * p) > 0` else `0`
- `p_new = p - lr * (u_adam + dec)` (followed by `[-pi, pi]` wrapping for `phase` leaves).

---

## 3. Planned Arms & Auto-Inheritance

| Arm | Run Key | Inherits | `ANVIL2` WD | `AdamW` Table WD | `mHC n=2` | MLP Mode (`d_ff`) | `Strat-HT` MF/tok (`Tokens`) | `All-In` MF/tok (`EF`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q1`** | `w142_q1_p3a_cwd25_adamw02` | `W141 P3_A` | `2.5×` (`0.025`) | `0.02` | `False` | `quadkerr` (`1536r`) | `237.77` (`946M`) | `245.62` (`0.2324`) |
| **`Q2`** | `w142_q2_birkhoff_mhc` | Winner `{P3_A, Q1}` | Auto | Auto | **`True`** | `quadkerr` (`1536r`) | `238.14` (`945M`) | `245.99` (`0.2324`) |
| **`Q3`** | `w142_q3_isoflop_glu_quadkerr` | Winner `{P3_A, Q1, Q2}` | Auto | Auto | Auto | **`glu_quadkerr` (`1024r`)** | `237.68–238.04` (`945–947M`) | `245.52–245.89` (`0.2324`) |

---

## 4. Verification & Acceptance Criteria

1. **Local Verification (Before Provisioning TPU):**
   - `pytest -q tests/test_wave142_cwd25_mhc_and_glu.py` passes with `0` skips: Gate G4 static scan, exact `GLU-QuadKerr 1024r` vs `QuadKerr 1536r` FLOP & param parity (`0` diff), `w_gate_real -> real_muon` routing, `AdamW` cautious WD `(u_adam * p) > 0` unit test + `0.0` WD on scalars/Canon/G1/mHC, `Q2`/`Q3` auto-inheritance tests, and `carry_kv` parity (`2×32` vs `1×64`) + donated train step across `Q1, Q2, Q3`.
   - `scripts/ast_signature_and_length_linter.py --strict` PASS (`<= 1,000` SLOC soft, `<= 8` args).
   - `scripts/verify_agent_compliance.py` **ALL 6 GATES PASSED** (`0` violations).
2. **Live TPU Verification & Guardrails:**
   - Live TPU `pytest` PASS on `qdl-v6e-w142-*` before launch.
   - 1-step full-vocab (`B=64K, T=2048`) preflight PASS (`<= 29.0 GiB` HBM, finite loss) across `Q1`, `Q2_on_Q1`, and `Q3_worst` (`CWD25 + mHC + GLU-QuadKerr`).
   - Official `10.49M` FineWeb Shard-0 `baseline` + `carry_kv` (`p0..255` vs `p256..2047`, `zero_data_peek_verified = True`), 5-bucket Rank-CE, `R_PR`, final parameter RMS (`trunk_anvil2_free`, `w_vocab`, `w_embed`, `8×VE`), per-layer `mHC` (`alpha`, `w_pre`, `w_post`), and per-layer `g_mlp` (`mean ± std`).
   - Unconditional `v6e-1` deletion with `Listed 0 items` verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py --strict`
  - `scripts/verify_agent_compliance.py`
  - `scripts/run_wave142_cwd25_mhc_glu_suite.py` (new deterministic Wave 142 runner)
- **`Build-Before-Launch` Scripts:**
  - `scripts/run_wave142_cwd25_mhc_glu_suite.py` (autonomous `preflight` + `Q1 -> Auto-Q2 -> Auto-Q3` with standardized `ExperimentIntentSpec`, dashboard live logs, model cards, and `<= 4.8h` cap).
- **`Nice-to-Have` Scripts (Backlog Candidates):**
  - `scripts/tpu_wave_lifecycle.py`: Single deterministic CLI to race multi-zone `v6e-1` queues, auto-cancel losing zones on first `PROVISIONING`, SCP tarball, run remote `pytest`, launch detached runner, harvest `.cache/{diagnostics,live_logs,model_cards}/`, and unconditionally delete + verify `Listed 0 items`.
  - `scripts/compare_wave_autopsies.py`: Diff any two harvested `w1XX_*.json` autopsy records into a compact markdown table (Official `10.49M`, `p0..255` split, 5-bucket Rank-CE, `R_PR`, and parameter RMS).
