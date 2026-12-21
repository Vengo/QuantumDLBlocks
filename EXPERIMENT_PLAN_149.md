# EXPERIMENT_PLAN_149 — Wave 130: `ANVIL2` Twin-Rail Real-Muon, Calibration Autopsy & Fix, and WSD `1 - sqrt` Schedule (`0.1894 EF`)

## 1. Hypotheses & Motivation
Two converging findings directly upgrade our compact `8L × d_real=1024` (`No-WY`, `10M × 1024` sign-trick, sampled→full `flat_homodyne`, `EOSBestFit`, `0.1894 EF`) speedrun stack after Wave 129 (`3.5803 baseline / 3.5486 carry_kv` @ `330M`):
1. **2×RTX 3090 Pass 1b De-Confound (`SR-1a` vs `SR-1b`)**:
   - **`ANVIL2` Twin-Rail Real-Muon (`SR-1a`)** delivered **`-32.3` mnats Tail-EMA (`+0.31%` Top-1, `0` extra FLOPs, `0` `gnorm` spikes)** at `330M` tokens (`0.1643 EF`).
   - **`MUDD` (`SR-1b`)** landed at `-0.9` mnats and is permanently killed.
2. **Top-1 vs Val CE Calibration Bleed (`~75–95` mnats)**:
   - On our earlier models, `+1.0%` Top-1 buys `~93–104` mnats of Val CE, yet `W127 C2 → W128 D1` (`10M×1024`) jumped `+1.28%` Top-1 for only `-44.5` mnats, and `W129 Stage 2B` (`38.28%` Top-1) finished `+19.8` mnats *worse* than `W126-Fast` (`37.49%` Top-1).
   - **Hypothesis**: Unregularized `10M × 1024` + the direct 1-hop `x_final` sparse bypass drives `beta_eff` and `gamma_coinc` aggressively sharp, creating tail-NLL overconfidence (`rank > 10` / `> 100` blowup) and `T_opt > 1.0`.
3. **Late-Cooldown Schedule & BF16 Sparse Floor (`Arm E3`)**:
   - In Wave 129, `cd = 0.65 linear` + `B = 32K → 64K` double-annealed effective step size `~40×` and drove BF16 `nonzero_upd_frac` down to `0.545` (`330M`) and `0.432` (`900M`).
   - Switching to WSD `20%` `1 - sqrt(progress)` cooldown (`tau = 0.80 → 1.0`), raised `sparse_lr` floor (`min_mult = 0.35`), and fixed `B = 32K` through cooldown preserves `> 0.85` BF16 sparse updates and doubles late-stage optimizer steps.

## 2. Experimental Matrix (Single ~1h 45m `v6e-1` Session, `us-east5-a/b`, Auto-Delete Immediately After Arm E3)
Shared base: `W129 Stage 2A` (`8L × d_real=1024`, `No-WY`, `H=4×128r` `B1-poly`, `3072r qt3_mlp`, `10M × 1024` sign-trick, sampled→full `flat_homodyne`, `EOSBestFit`, `L0` LRs, `0.1894 EF`, Tail EMA seeded at `70%` = `231M`).

| Stage / Arm | Horizon | Changes Over Base | Target / Gate |
|---|---:|---|---|
| **Step 0** (`w130_step0_autopsy_100m`) | `100M` | `L0` control (`cd=0.50 linear`) + full Gate-G4 pure calibration autopsy | Measure `T_opt`, `calib_bleed_mnats`, 4-bucket target-rank NLL, `out_lambda`, `out_lambda=0` counterfactual CE, `train_ce - val_ce` |
| **Arm E1** (`w130_e1_anvil2_330m`) | `330M` | **1-var `ANVIL2` twin-rail Real-Muon** (`β_fast=0.85, β_slow=0.98, w_rail=0.4385` after step `64`, Stiefel tangent proj + vector transport on both rails, slow-rail cautious WD, Tail EMA @ `70%`) | Peak HBM `<= 27.5 GiB`, `0` NaN skips, Official `10.49M` `baseline` + `carry_kv` vs `W129 2A` (`3.5803 / 3.5486`) |
| **Arm E2** (`w130_e2_calib_330m`) | `330M` | `Arm E1` + **Calibration fix**: `x0_only` sparse injection (remove `x_final` bypass) + Step-0-informed `sparse_per_hit_wd` / `born_floor_mult` | Measure `T_opt`, rank-NLL recovery, Top-1, Official `10.49M` `baseline` + `carry_kv` |
| **Arm E3** (`w130_e3_wsd_330m`) | `330M` | `Arm E2` + **WSD `20%` `1-sqrt` cooldown** + **`sparse_min_mult = 0.35`** + **fixed `B = 32K`** cooldown | Verify `nonzero_upd_frac > 0.85` at `tau = 1.0`, Official `10.49M` `baseline` + `carry_kv` |

## 3. Top-of-File Named Constants Synchronization (Rule 7)
All constants in [`wave130_anvil2_and_calibration.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave130_anvil2_and_calibration.py) and [`run_wave130_anvil2_and_calib.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave130_anvil2_and_calib.py):
- `WAVE130_ANVIL2_BETA_FAST = 0.85`, `WAVE130_ANVIL2_BETA_SLOW = 0.98`, `WAVE130_ANVIL2_W_RAIL = 0.4385`, `WAVE130_ANVIL2_ENGAGE_STEP = 64`: Exact `SR-1a` twin-rail parameters.
- `WAVE130_TAIL_EMA_START_TAU = 0.70`: Seeds CPU manifold EMA cleanly at `70%` (`231M` tokens on `330M` runs) instead of Step 0.
- `WAVE130_E3_COOLDOWN_FRAC = 0.20`, `WAVE130_E3_SPARSE_MIN_MULT = 0.35`, `WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES = "0.0:16384,0.25:32768"`: Arm E3 WSD `1-sqrt` schedule parameters.
- `WAVE130_TEMP_GRID = (0.75, 0.80, ..., 1.50)`, `WAVE130_GOLDEN_ITERS = 10`: Gate-G4 pure power-scaling `P_T(v) = (P(v)/P_max)^(1/T) / Z_T` calibration autopsy constants (`0` `exp`/`softmax`/`logsumexp`).

## 4. Verification & Acceptance Gates
1. `pytest -v tests/test_wave130_anvil2_and_calibration.py`: Verifies ANVIL2 twin-rail tangency + Stiefel orthogonality + step-64 rail engagement + slow-rail cautious WD, `x0_only` zero gradient to `out_lambda`, exact calibration autopsy conservation (`sum(ce_contrib) == val_ce_t1`, synthetic `T_opt` recovery), and E3 WSD `1-sqrt` + `sparse_min_mult=0.35` schedule.
2. `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py`: `AST PASS` and `ALL 6 GATES PASSED` (`0` forbidden ops, `0` legacy edits).
3. In-TPU Official `10.49M` FineWeb Shard-0 certification (`training_shards_read == 0`, `zero_data_peek_verified == True`) on `E1`, `E2`, and `E3`, followed by immediate `v6e-1` deletion.

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used**: `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/run_wave128_speedrun.py` helpers (`_build_w128_cfg`, `_eval_rep64k_w128_jax`).
- **`Build-Before-Launch` Scripts**: [`scripts/run_wave130_anvil2_and_calib.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave130_anvil2_and_calib.py) supporting `--mode step0`, `--mode arms`, `--mode single`, and `--mode full` with live calibration autopsy & dashboard logging.
- **`Nice-to-Have` Scripts**:
  1. `scripts/plot_calibration_rank_buckets.py`: Compare rank-NLL bucket histograms (`rank 1 / 2-10 / 11-100 / >100`) and `T_opt` curves across `W129`/`W130` diagnostic JSONs.
  2. `scripts/tpu_v6e_session_launcher.py`: Reusable 1-command `us-east5-a/b` dual-zone queue + bundle upload + bootstrap + auto-teardown wrapper.
