# EXPERIMENT_PLAN_165 — Wave 146: Final Pre-`8×H100` Lock Wave (`Born Sharpness` Isolation, Zero-FLOP `4H Canon-CPLM + Walsh-m4`, & Iso-HBM Non-Uniform `Engram-L7` Row Reallocation)

**Wave:** `W146`
**Anchor Base:** **`W145 T1` (`w145_t1_fullproj_3depth_engram`)** — Certified Official `10.49M` FineWeb Shard-0 **`3.351220 baseline` (`38.46%`) / `3.309415 carry_kv` (`38.91%`, ALL-TIME CARRY RECORD)**, `-41.81m` carry bonus, `ECE = +0.00%`, `0` NaNs, `23.10 GiB` HBM, `79.3m` wall-clock, `932M` tokens @ `0.2249` Strat-HT EF (`0.2322` All-In EF), projected `8×H100` `85M`-row **`3.3311 baseline / 3.2842 carry_kv`** (just **`4.2 mnats` above `< 3.280`**!).
**Companion Reference:** **`W145 T3_B` (`T1 + G1-MLP r=16 + Bounded Rational Born Sharpness`)** — **`3.347953 baseline` (ALL-TIME BASELINE RECORD, `-4.80m` vs `S2`) / `3.309949 carry_kv`**, projected `8×H100` `85M`-row **`3.3278 baseline / 3.2847 carry_kv`**.
**Optimizer Locked (Across Both TPU & 3090 Rigs):** `ANVIL2` Update-Cautious WD `2.5×` (`0.025`), dense `AdamW` Update-Cautious WD `0.02` (`w_vocab`, `w_embed`, `8×VE`; `0.0` on scalars, biases, `theta_x0`, `Canon-*`, `G1`, `G1-MLP`, `W_e0/W_e2/W_e7`, and `W_γ/b_γ`), `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `sparse_min_mult = 0.30`, `1×` `adam_lr = 4.5e-4` on all gate/conv/projection/sharpness leaves.

---

## 1. Scientific Hypotheses & Arm Matrix

Wave 146 executes 3 fast (`~79–81m`), `0`-FLOP / `0`-extra-HBM arms inside our strict **`0.2250 ± 0.002` exact Strat-HT EF** compute ceiling (logging BOTH `exact_strat_ht_ef` and `all_in_ef`) to lock the final `8×H100` architecture:

| Arm | Run Key / Config | Sparse Rows (`Exact 20.43 GB` Iso-HBM) | Copy Head & Readout | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | Target Tokens (`Shards`) | Hypothesis / Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`U1`** | `w146_u1_t1_sharp_born_only` | Uniform `13.3M × (256,128,128,256)` | `4H + Walsh-m3` + **Bounded Born Sharpness `γ(h)` ONLY** (NO `G1-MLP`) | `241.31` (`0.2249`) | `249.16` (`0.2322`) | `932M` (`12`) | Clean 1-var isolation testing whether `T3_B`'s `-3.27m` baseline win came from `γ(h)` while preserving `T1`'s full `-41.81m` carry bonus (`0` extra FLOPs, `~79m`). |
| **`U2`** | `w146_u2_4h_canon_cplm_walsh_m4` | Uniform `13.3M × (256,128,128,256)` | **`4H Canon-Cq/Ck (256d) + Walsh-m4`** on Winner of `{T1, U1}` | `241.32` (`0.2249`) | `249.17` (`0.2322`) | `932M` (`12`) | Zero-FLOP `T2` salvage: keeps `4H` strictly intact (`mean_g_tot ~ 0.175`, zero `8H` over-delegation or token loss!) while harvesting active `Canon-Cq/Ck` + `Walsh-m4` (`+0.012 MF/tok`). |
| **`U3`** | `w146_u3_nonuniform_l7_rows` | **Non-Uniform `(6.65M×256, 19.95M×128, 26.60M×128, 9.975M×256)`** (`20.4288 GB`) | Best of `{T1, T3_B, U1, U2}` | `241.31–243.09` (`0.2249–0.2251`) | `249.16–250.94` (`0.2322–0.2324`) | `926M–932M` (`12`) | Reallocates sparse rows from saturated `x0` bigram (`0.5×`) & `L2` skip (`0.75×`) directly into high-leverage pre-readout `Engram-L7` trigram (`1.5×`) & 4-gram (`2.0×`, full `+1.0` doubling!) at bit-for-bit identical `20.43 GB` HBM & `0` extra FLOPs. |

### Automated Branch Selection Rules
1. **`select_wave146_u2_arm(res_u1)`:** Inherit `U1` (`Born Sharpness`) iff `(T1_base - U1_base >= 1.5m OR T1_carry - U1_carry >= 1.5m)` AND neither regresses by `> 1.5m` (`U1_base - T1_base <= 1.5m` AND `U1_carry - T1_carry <= 1.5m`); else branch on `T1`.
2. **`select_wave146_u3_arm(res_u1, res_u2)`:** Select the single best architecture across `{T1, T3_B, U1, U2}` ranked by the `carry_kv`-prioritized Pareto score `0.60 * carry_kv + 0.40 * baseline`, and apply exact `20.43 GB` non-uniform `(0.5×, 1.5×, 2.0×, 0.75×)` `Engram-L7` row reallocation.

---

## 2. Top-of-File Named Constants & Mathematical Rationale (Rule 7)

All Wave 146 constants in `src/qdlblocks_jax/wave146_nonuniform_engram.py` and `scripts/run_wave146_lock_suite.py`:

| Constant | Value | File | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE146_NONUNIFORM_ROW_MULTS` | `(0.5, 1.5, 2.0, 0.75)` | `wave146_nonuniform_engram.py` | Exact iso-HBM row multipliers `(bi, tri, 4g, skip)`: `0.5*256 + 1.5*128 + 2.0*128 + 0.75*256 == 768` (`20.4288 GB` exact!). |
| `WAVE146_NONUNIFORM_ROWS_13P3M` | `(6_650_000, 19_950_000, 26_600_000, 9_975_000)` | `wave146_nonuniform_engram.py` | Production `13.3M`-base non-uniform row counts (`10,214,400,000` sparse params == `13.3M × 768` identically). |
| `WAVE146_STATS_ROW_CHUNK` | `1_000_000` | `wave146_nonuniform_engram.py` | Device chunk size for HBM-safe `touched_row_frac` and `sp_rms` profiling (`< 0.5 GiB` temp HBM, `0` `jnp.sqrt`). |
| `WAVE146_TARGET_STRAT_HT_EF` | `0.2250` | `run_wave146_lock_suite.py` | Locked speedrun compute ceiling (`± 0.002`), logging BOTH `exact_strat_ht_ef` and `all_in_ef`. |
| `WAVE146_T1_BASE_CE` / `WAVE146_T1_CARRY_CE` | `3.351220` / `3.309415` | `run_wave146_lock_suite.py` | Certified `W145 T1` Official `10.49M` anchor baselines. |
| `WAVE146_T3B_BASE_CE` / `WAVE146_T3B_CARRY_CE` | `3.347953` / `3.309949` | `run_wave146_lock_suite.py` | Certified `W145 T3_B` companion baseline record candidate for `Auto-U3`. |
| `WAVE146_MIN_GAIN_MNATS` / `WAVE146_MAX_REGRESS_MNATS` | `1.5` / `1.5` | `run_wave146_lock_suite.py` | `Auto-U2` inheritance threshold (`>= 1.5m`) and companion regression guard (`<= 1.5m`). |
| `WAVE146_PARETO_CARRY_WEIGHT` | `0.60` | `run_wave146_lock_suite.py` | Pareto selection weight (`0.60 * carry_kv + 0.40 * baseline`) choosing the best `{T1, T3_B, U1, U2}` base for `U3`. |
| `WAVE146_MAX_HBM_GIB` / `WAVE146_MAX_WALL_HOURS` | `29.0` / `4.8` | `run_wave146_lock_suite.py` | Strict `v6e-1` HBM guardrail & `4.8h` session cap (`3 × ~80m` arms + preflight + certs). |

---

## 3. Planned Code Artifacts (Strict Rule 1–9 Compliance, Zero Legacy Edits)

1. `configs/wave146_lock_suite.json` — Declarative Wave 146 manifest.
2. `src/qdlblocks_jax/wave146_nonuniform_engram.py` — Per-order non-uniform row resolution (`resolve_wave146_sparse_row_counts`), exact iso-HBM allocator (`init_wave146_sparse_table`), `<BOS>`-isolated per-order sign-hash kernel (`compute_wave146_4order_sign_hashes_jax`), HBM-safe per-order `touched_row_frac` + `sp_rms` profiler (`probe_wave146_sparse_stats`), Wave 146 donated step (`make_wave146_jax_train_step`), and Wave 146 eval/autopsy (`make_wave146_tpu_eval_fns`, `run_wave146_full_autopsy`).
3. `scripts/run_wave146_lock_suite.py` — Autonomous preflight (`<= 29.0 GiB`) + `U1 -> Auto-U2 -> Auto-U3` runner (`<= 4.8h` cap) + Official `10.49M` certifier.
4. `tests/test_wave146_lock_suite.py` — Unit tests verifying Gate-G4 op purity, exact `20.4288 GB` byte parity, `0.0` `<BOS>` leakage on non-uniform hashes & `4H Canon-Cq/Ck` + `Walsh-m4`, `< 2e-5` `carry_kv` parity across `U1`, `U2`, and `U3`, `touched_row_frac` accuracy, finite donated steps, exact `0.2250 ± 0.002` Strat-HT EF budgets, and `Auto-U2` / `Auto-U3` selectors.

---

## 4. Verification & Execution Protocol

1. **Local Verification:** `pytest -q tests/test_wave146_lock_suite.py`, `scripts/ast_signature_and_length_linter.py --strict`, and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`).
2. **TPU `v6e-1` Execution (`<= 4.8h` cap):** Multi-zone queue race -> cancel backups immediately -> live TPU `pytest` -> detached `run_wave146_lock_suite.py --mode arms` -> harvest -> unconditional `v6e-1` deletion (`Listed 0 items` verified across all zones) -> `WAVE146_SUMMARY.md` with **Frozen `8×H100` Architecture Lock Table**.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py --strict`, `scripts/verify_agent_compliance.py`, dashboard `.cache/{live_logs,model_cards,diagnostics}/`.
- **`Build-Before-Launch` Script:** `scripts/run_wave146_lock_suite.py`.
- **`Nice-to-Have` Scripts (Deferred until post-Wave 146):** `scripts/tpu_v6e_lifecycle.py` and `scripts/wave_ablation_scoreboard.py`.
