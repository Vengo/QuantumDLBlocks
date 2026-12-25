# EXPERIMENT_PLAN_162 — Wave 143: Zero-FLOP `min_lr = 0.00` + Late-EMA Hygiene, Quantum-Native `K = 2` Mixed-State Kraus Born Readout, & `ANVIL2 3.5×` / `w_vocab 0.04` Cautious WD

**Wave:** `W143` | **Hardware:** Single GCP `v6e-1` (`31.25 GiB` HBM, `918 BF16 TF`, `<= 4.8h` cap, unconditional deletion)
**Anchor Base:** **`W142 Q1` (`w142_q1_p3a_cwd25_adamw02`)** — Official `10.49M` FineWeb Shard-0 **`3.356143 baseline` (`38.36%`) / `3.316025 carry_kv` (`38.80%`)** at `0.2249` Strat-HT EF / `0.2324` All-In EF (projected `8×H100` `85M`-row: `3.3360 / 3.2908`).
**Compute Budget:** Exact **`0.2250 ± 0.002` Strat-HT EF** (logging BOTH `exact_strat_ht_ef` and `all_in_ef` including `MTP + Walsh + CPLM + Canon-ABCDE + G1 + Kraus K=2`), `<= 29.0 GiB` HBM, `0` edits to frozen Wave 103–142 files, `100%` Gate-G4 op-pure (`0` `exp`/`softmax`/`relu`/`sqrt`).

---

## 1. Hypotheses

1. **H1 (`Arm R1` — Zero-FLOP Linear Cooldown to `min_lr = 0.00` + Late-EMA Hygiene, `0` Extra FLOPs):**
   - Decaying the dense optimizer LR (`ANVIL2` + `AdamW`) all the way from `1.0 -> 0.00` (instead of stopping at `0.10`) over `cd = 0.65 linear` while keeping **`sparse_min_mult = 0.30` strictly decoupled** lets the CWD-regularized dense weights settle cleanly into the bottom of the loss valley without starving BF16 sparse updates (`nz_frac = 1.000`).
   - Evaluating all three checkpoints (`raw`, `EMA @ 70%`, `EMA @ 88%` with `60M`-token late horizon) on `Rep64K` prevents a slow `70%` Tail-EMA from lagging behind fast late-cooldown convergence, certifying the best checkpoint on Official `10.49M`.
2. **H2 (`Arm R2` — Quantum-Native `K = 2` Mixed-State Kraus Born Readout on Winner of `{Q1, R1}`, Breaking the Rank-1 Softmax/Born Bottleneck):**
   - Upgrading `flat_homodyne` from a single pure state `|ψ_1⟩` to a Rank-2 mixed density matrix `ρ = α_1 |ψ_1⟩⟨ψ_1| + α_2 |ψ_2⟩⟨ψ_2|` (`ψ_2 = complex_rms_norm(U_2 @ h)`, `U_2 ∈ U(384)` in `ANVIL2` complex Stiefel, `α` via Gate-G4 `rational_sigmoid_01(W_mix @ h + b_mix)^2` with `b_mix = [+1.5, -1.5]`) breaks the Rank-1 softmax/Born bottleneck while sharing the exact same `w_vocab` (`50,304 × 768`, `0` extra embedding HBM, `0` new carry buffers).
   - Sharing one per-token `up_max = max(1.0, max_v up_1(v), max_v up_2(v))` yields exact unnormalized linear mixing `I_mix(v) = w_pos(v) * (α_1 phi_1(v) + α_2 phi_2(v)) + born_floor * inv_u^8`, keeping Stratified-HT `K = 4,096` `100%` unbiased (`E[Z_hat] == Z_full`) and enabling a single-pass Rule-9 batched GEMM custom VJP (`ch = 1024` during full-vocab scan so Peak HBM stays `~23.1 GiB <= 29.0 GiB`).
   - *(Auto-Fallback ONLY if `K = 2` Kraus preflight exceeds `29.0 GiB` HBM: switch `R2` to zero-init `G1-MLP` (`r = 16`, `768 -> 16 -> 1536`, Step-0 `g == 1.0`) right before `W_down` on full ungated `1536r` `QuadKerr`.)*
3. **H3 (`Arm R3` — Zero-FLOP Update-Cautious WD Push on Best of `{Q1, R1, R2}`, `0` Extra FLOPs):**
   - Raising `ANVIL2` Update-Cautious WD (`(u_b * p) > 0`) from `2.5×` (`0.025`) to **`3.5×` (`0.035`)** and `w_vocab` `AdamW` Update-Cautious WD (`(u_adam * p) > 0`) from `0.02` to **`0.04`** while holding `w_embed` and `8×VE` at `0.02` tests whether stronger trunk/readout cautious WD extends `W142 Q1`'s `-8.92m / -11.43m` zero-FLOP slingshot even further.

---

## 2. Top-of-File Named Constants & Exact Equations (Rule 7 Synchronization)

| Constant | Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE143_DENSE_MIN_LR_ZERO` | `0.0` | `wave143_kraus2_and_minlr0.py` | `Arm R1` dense cooldown floor (`sparse_min_mult = 0.30` strictly decoupled). |
| `WAVE143_ANVIL_WD_MULT_3P5X` | `3.5` | `wave143_kraus2_and_minlr0.py` | `Arm R3` `ANVIL2` Update-Cautious WD multiplier (`wd_eff = 0.035`). |
| `WAVE143_VOCAB_WD_0P04` | `0.04` | `wave143_kraus2_and_minlr0.py` | `Arm R3` `w_vocab` `AdamW` Update-Cautious WD (holding `phase_wd = 0.02`). |
| `WAVE143_KRAUS_MIX_BIAS_INIT` | `(1.5, -1.5)` | `wave143_kraus2_and_minlr0.py` | Initial `b_mix` so Step-0 starts near pure `ψ_1` with live gradient to `U_2`. |
| `WAVE143_KRAUS_SIMPLEX_EPS` | `1.0e-6` | `wave143_kraus2_and_minlr0.py` | Strictly positive denominator floor for Gate-G4 `α = s / sum(s)`. |
| `WAVE143_KRAUS_FULL_SCAN_CH` | `1024` | `wave143_kraus2_and_minlr0.py` | Full-vocab scan chunk for `K = 2` (`2 × 1024 = 2048` rows -> iso-HBM `~23.1 GiB`). |
| `WAVE143_G1_MLP_FALLBACK_RANK` | `16` | `wave143_kraus2_and_minlr0.py` | Zero-init `G1-MLP` fallback bottleneck rank (`768 -> 16 -> 1536`). |
| `WAVE143_LATE_EMA_START_TAU` | `0.88` | `run_wave143_minlr0_kraus2_suite.py` | Tight late Tail-EMA seed (`0.88 -> 1.00`) for `min_lr = 0.00` convergence. |
| `WAVE143_LATE_EMA_HORIZON_TOKENS` | `60_000_000` | `run_wave143_minlr0_kraus2_suite.py` | Fast decay horizon (`60M` tok) for `EMA @ 88%`. |
| `WAVE143_Q1_ANCHOR_BASELINE_CE` | `3.356143` | `run_wave143_minlr0_kraus2_suite.py` | Certified `W142 Q1` Official `10.49M` `baseline` anchor. |
| `WAVE143_Q1_ANCHOR_CARRY_CE` | `3.316025` | `run_wave143_minlr0_kraus2_suite.py` | Certified `W142 Q1` Official `10.49M` `carry_kv` anchor. |
| `WAVE143_TARGET_STRAT_HT_EF` | `0.2250` | `run_wave143_minlr0_kraus2_suite.py` | Locked Wave 131–143 `Strat-HT` compute budget (`± 0.002`). |
| `WAVE143_MAX_WALL_HOURS` | `4.8` | `run_wave143_minlr0_kraus2_suite.py` | Session cap ensuring all 3 arms complete + certify comfortably. |

---

## 3. Planned Arms & Auto-Inheritance

| Arm | Run Key | Inherits | `min_lr` | Readout / MLP | `ANVIL2` / `vocab` / `phase` WD | `Strat-HT` MF/tok (`Tokens`) | `All-In` MF/tok (`EF`) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`R1`** | `w143_r1_dense_min_lr_0` | `W142 Q1` | **`0.00`** | `K=1` `flat_homodyne` | `2.5× / 0.02 / 0.02` | `237.77` (`946M`) | `245.62` (`0.2324`) |
| **`R2`** | `w143_r2_kraus_k2_readout` | Winner `{Q1, R1}` | Auto | **`K=2` Kraus Born** *(or `G1-MLP` fb)* | `2.5× / 0.02 / 0.02` | `268.88` (`837M`) | `276.72` (`0.2316`) |
| **`R3`** | `w143_r3_cwd35_vocab04` | Winner `{Q1, R1, R2}` | Auto | Auto | **`3.5× / 0.04 / 0.02`** | Auto (`0.2250` EF) | Auto (`0.232` EF) |

---

## 4. Verification & Acceptance Criteria

1. **Local Verification (Before Provisioning TPU):**
   - `pytest -q tests/test_wave143_kraus2_and_minlr0.py` passes with `0` skips:
     - Gate G4 static op-purity (`0` `exp`/`softmax`/`relu`/`sqrt`).
     - Exact `K = 2` Kraus custom-VJP vs `jax.grad` parity (`< 1e-4`), `α = (1, 0)` exact reduction to `K = 1` `flat_homodyne`, and Monte-Carlo Stratified-HT `E[Z_hat] == Z_full` unbiasedness!
     - Exact `min_lr = 0.00` + decoupled `sparse_min_mult = 0.30` schedule test & split `vocab_wd` (`0.04`) vs `phase_wd` (`0.02`) scoping test.
     - `Auto-R2` & `Auto-R3` inheritance logic across all win/loss + fallback cases.
     - `< 2e-5` FP32 `2×32` vs `1×64` `carry_kv` parity & finite donated-buffer train step across `R1`, `R2 (Kraus K=2)`, `R2_FB (G1-MLP)`, and `R3`!
   - `scripts/ast_signature_and_length_linter.py --strict` PASS (`<= 1,000` SLOC soft, `<= 8` args).
   - `scripts/verify_agent_compliance.py` **ALL 6 GATES PASSED** (`0` violations).
2. **Live TPU Verification & Guardrails:**
   - Live TPU `pytest` PASS on `qdl-v6e-w143-*` before launch.
   - 1-step full-vocab (`B=64K, T=2048`) preflight PASS (`<= 29.0 GiB` HBM, finite loss) across `R1`, `R2_K2`, `R2_G1MLP` (fallback check), and `R3_K2`.
   - Official `10.49M` FineWeb Shard-0 `baseline` + `carry_kv` (`p0..255` vs `p256..2047`, `zero_data_peek_verified = True`), 5-bucket Rank-CE, `R_PR`, `ParamRMS`, `mean ± std(α_2)`, `mean |⟨ψ_1|ψ_2⟩|`, and `{raw, EMA@70%, EMA@88%}` `Rep64K` comparison.
   - Unconditional `v6e-1` deletion with `Listed 0 items` verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py --strict`
  - `scripts/verify_agent_compliance.py`
  - `scripts/run_wave143_minlr0_kraus2_suite.py` (new deterministic Wave 143 runner)
- **`Build-Before-Launch` Scripts:**
  - `scripts/run_wave143_minlr0_kraus2_suite.py` (autonomous preflight + `R1 -> Auto-R2 -> Auto-R3`, dual EMA `{raw, 70%, 88%}` selection, standardized `ExperimentIntentSpec`, dashboard live logs, model cards, `<= 4.8h` cap).
- **`Nice-to-Have` Scripts (Backlog Candidates):**
  - `scripts/tpu_wave_lifecycle.py`: Single CLI for multi-zone `v6e-1` race, backup cancellation, tarball upload, remote `pytest`, detached launch, harvest, and verified teardown.
  - `scripts/compare_wave_autopsies.py`: Markdown diff across harvested `w1XX_*.json` Official `10.49M`, 5-bucket Rank-CE, `R_PR`, and `ParamRMS`.
