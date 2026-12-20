# EXPERIMENT_PLAN_144 — Wave 125 (`W125-B1poly-Flagship`): `B1-poly` Real Anti-Aliased Born + Optimal `c_sz` Real Compact-WY (`1.00B` `< 3.280` Record Run)

## 1. Motivation & Combined Evidence (Wave 123 + Wave 124 + 2×RTX 3090 Sweep)

Three independent, clean experimental streams converge on a single locked pure-quantum flagship trunk:
1. **Wave 123 ([EXPERIMENT_PLAN_142.md](EXPERIMENT_PLAN_142.md))**:
   - `A2` (`6144r` real `O(2 d_c)` Stiefel MLP): **`-39.5` mnats** on Official `10.49M` (`3.385343` vs `3.424801`) at iso-FLOP.
   - `A3` (`BigramPhaseLift 262K×256 + 8×VE`): **`-23.3` mnats** at `+0.8%` FLOPs (`INT8_DELTA == 0.0`).
2. **Wave 124 ([EXPERIMENT_PLAN_143.md](EXPERIMENT_PLAN_143.md))**:
   - `W124-B2-Full`: **`3.374979`** Official `10.49M` `carry_kv_wy` (`-49.8` mnats vs `A0`, `-10.4` mnats vs `A2`) at **`35,596 tok/s`** (`+15.9%` faster TPU, `+69.5%` faster local CUDA eval), preserving the full **`-34.7` to `-35.4` mnat** `baseline → carry_kv_wy` retention on real contractive `Compact-WY` (`d_wy_h = 64`), and exposing `4a_real_wy` (`24.0%` at `T=2048`) as the top remaining kernel target.
3. **2×RTX 3090 Sweep (Pass A / Pass B / Pass C)**:
   - **`Arm B1-poly` (`H = 8`, `d_real = 128`, anti-aliased `t = 0.5*r*(1+r)`, `s = t^2 = 0.25*r^2*(1+r)^2`, `w_h(s) = s^2 + γ_h s^4`, `vac_scale = 0.005`, `ε_init ≈ 2.94e-4`)** beat complex `B2` (`s = r^2 + m^2`) by **`-19.5` mnats** on `150M` Official `10.49M` (`3.9241` vs `3.9436`) and beat pure real `r^2` by **`-23.6` mnats**, while executing a **single `128`-lane real `QK^T` MXU matmul** (halving score/grad matmuls vs `B2`).
   - Pass C eliminated `r=1` Fermi-Dirac (`+29.9` mnats) and `3:1 GDN-2` (`+107.4` mnats).

### Hypotheses & Guardrails
1. **H1 (Pallas `B1-poly` Parity & Zero Vacuum Damping)**: `wave125_pallas_b1poly_flash_attention` (`H=8, d_real=128`) matches eager FP32 forward and backward (`dQ, dK, dV, d_vac, d_gam`) within **`<= 1e-3`** and exhibits healthy non-damped Step-2 `||dQ||` / `||dK||` grad norms under `vac_scale = 0.005` (`ε_init ≈ 2.94e-4`).
2. **H2 (Exact Real-WY `c_sz ∈ {16, 32, 64}` Speedup With `d_wy_h = 64` Locked)**: Sweeping `c_sz ∈ {16, 32, 64}` preserves the exact mathematical Householder product (`< 1e-5` invariance, `0.0` future leakage, zero risk to `-35` mnat `carry_kv_wy`) while reducing `4a_real_wy`'s `24.0%` `T=2048` slice (`associative_scan` depth `128 → 64 → 32`).
3. **H3 (`1.00B` `< 3.280` Official `10.49M` Record With `100M` Safety Gate)**: Stacking `B1-poly` Pallas + winning `c_sz` real `Compact-WY` (`d_wy_h = 64`) + `6144r` real Stiefel MLP + `BigramPhaseLift 262K×256 + 8×VE` (`cd = 0.65 linear`, `16` FineWeb shards = `1.6B` corpus → `~0.95` clean passes, `overlap == False`) passes the `100M` plateau safety gate (`<= 4.045` target, hard abort `> 4.060`) and reaches **`~3.260–3.270` Official `10.49M` `carry_kv_wy`** (`INT8_DELTA == 0.00e+00`) in **`~6.5–7.2h`** on a single `V5E1` (or faster on `V6E1`).

---

## 2. Run Specification (`W125-B1poly-Flagship`)

| Run Key | Trunk | `H × d_real` | `vac_scale` | `Compact-WY` | `MLP` | Sparse Tables | Schedule / Horizon | Safety Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w125_b1poly_flagship_8l1024_1b` | `8L × 1024` `B1-poly` | `8 × 128r` | `0.005` (`ε_init ≈ 2.94e-4`) | Real contractive, `d_wy_h = 64` locked, winning `c_sz ∈ {16,32,64}` | `6144r` real Stiefel | `Bigram 262K×256 + 8×VE` | `1.00B`, `cd=0.65 linear`, `16` shards (`mb=2`) | Abort if `100M Rep64K > 4.060` |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

- `src/qdlblocks_jax/wave125_pallas_b1poly_kernel.py`: `WAVE125_B1POLY_EPS = 1e-6`, `WAVE125_B1POLY_BLOCK_Q = 256`, `WAVE125_B1POLY_BLOCK_K = 512`, `WAVE125_B1POLY_HALF_COEFF = 0.5`, `WAVE125_B1POLY_DR_COEFF = 2.0`, `WAVE125_B1POLY_P4_DERIV_COEFF = 2.0`
- `src/qdlblocks_jax/wave125_b1poly_flagship.py`: `WAVE125_B1POLY_VAC_SCALE = 0.005`, `WAVE125_VALID_WY_CHUNK_SIZES = (16, 32, 64)`, `WAVE125_REAL_WY_HEAD_DIM_LOCKED = 64`
- `scripts/run_wave125_flagship.py`: `WAVE125_DEFAULT_GATE_100M_MAX_CE = 4.060`, `WAVE125_GATE_100M_TOKENS = 100_000_000`
- `scripts/profile_wave125_preflight.py`: `W125_PREFLIGHT_PARITY_TOL_FP32 = 1e-3`

---

## 4. Verification & Execution Plan

1. **Local Unit, Compliance, & Dry-Run Gate**: `pytest -q tests/test_wave125_b1poly.py`, `ast_signature_and_length_linter.py` (`PASS`), `verify_agent_compliance.py` (`G1–G4` `0` violations), and `colab_multi_accel_dispatcher.py --dry-run`.
2. **TPU Provision (`V6E1` probe → `V5E1` fallback) & 2-Min Pre-Flight Gate**: Run `scripts/profile_wave125_preflight.py` verifying: (a) FP32 eager/Pallas `B1-poly` fwd+bwd parity `<= 1e-3`, (b) Step-2 `Q/K` grad norms (`0` vacuum damping, `0` NaN skips), (c) `c_sz ∈ {16, 32, 64}` (`d_wy_h = 64` locked) speedup sweep, and (d) 6-bucket zero-DCE `(lv, g_norm)` fwd+bwd stage timings. Lock winning `c_sz` into `configs/wave125_b1poly_flagship_1b.json`.
3. **Launch `1.00B` Flagship + `100M` Plateau Check (`~40 min`)**: Monitor locally via `.cache/live_logs/` (`0` competing `colab exec` calls); confirm `100M Rep64K <= 4.045` (`<= 4.060` gate) and `0` NaN skips, then run uninterrupted to `1.00B`.
4. **Harvest, Immediate TPU Stop (`0` Idle CU), & Local Official `10.49M` Certification**: Download `ema_final.pt`, stop TPU immediately (`colab sessions == 0`), certify locally on RTX 5060 Ti in BOTH `carry_kv_wy / continuous` and `baseline` modes (`INT8_DELTA == 0.00e+00`), update Section 6, and sync WebUI.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts Added**:
  - `scripts/profile_wave125_preflight.py`: Unified 2-min TPU pre-flight gate (FP32 Pallas parity + Step-2 `Q/K` grad norms + `c_sz ∈ {16,32,64}` WY sweep + zero-DCE 6-bucket profile).
  - `scripts/run_wave125_flagship.py`: Wave 125 `B1-poly` runner with automatic `100M` plateau safety gate (`--gate-100m-max-ce 4.060`).
  - `scripts/eval_wave125_cuda.py`: Local Official `10.49M` (`carry_kv_wy` + `baseline` + `INT8_DELTA`) certifier.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/auto_select_csz_and_dispatch.py`: Automatically reads `recommended_wy_chunk_size` from a pre-flight profile JSON, patches the target manifest, and launches `colab_multi_accel_dispatcher.py` with zero manual edit.

---

## 6. Results & Verdict *(Certified 2026-12-19 — NEW ALL-TIME PURE-QUANTUM RECORD!)*

**`W125-B1poly-Flagship`** (`w125_b1poly_flagship_8l1024_1b`) completed cleanly on `tpu_w125_slot1` (`V5E1`, `1,000.08M` tokens, `16,557` steps, `0` NaN skips, `0.9553` clean corpus passes, `stream_overlap_detected = False`) in **`7.68h` (`27,638.5s`, `38,436 tok/s`, `40.38%` MFU, `2.07 EF`)**, followed immediately by checkpoint harvest, TPU termination (`colab sessions == 0`, zero idle burn), and local RTX 5060 Ti Official `10,485,760`-token FineWeb Shard-0 certification in BOTH `carry_kv_wy / continuous` and `baseline` modes (`training_shards_read = 0`, `INT8_DELTA == 0.00e+00`).

### Certified Official `10.49M` FineWeb Shard-0 Record Comparison

| Run (`8L × 1024`, `cd=0.65 linear`) | Tokens (`V5E1 Wall`) | Compute (`EF`) | `Rep64K` (TPU EMA) | **Off10M `baseline`** | **Off10M `carry_kv_wy`** | **`Δ_carry`** | `PPL` / `Top-1` (`P4`) | `V5E1 tok/s` (`MFU`) | `INT8 Δ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W125-B1poly-Flagship`** (`B1-poly+c64+6144r+Bi+8VE`) | **`1.00B` (`7.68h`)** | **`2.07 EF`** | **`3.2762`** | **`3.277051`** | **`3.240616`** | **`-0.0364`** | **`25.55` / `38.82%`** | **`38,436`** (`40.4%`) | `0.00e+00` |
| `W121-A2` (Prior record, complex attn/WY/MLP) | `1.50B` (`13.54h`) | `3.93 EF` | `3.2900` | `3.2877` | `3.2540` | `-0.0337` | `25.89` / `38.68%` | `31,520` (`39.4%`) | `0.00e+00` |
| `W122-F1` (`16L × 768` complex) | `1.20B` (`16.0h`) | `3.83 EF` | `3.3106` | `3.3023` | `3.2921` (`kv_only`) | `-0.0103` | `26.90` / `38.22%` | `21,955` (`40.5%`) | `0.00e+00` |
| `W124-B2-Full` (`B2+c16+6144r+Bi+8VE`) | `0.50B` (`4.17h`) | `1.05 EF` | `3.4077` | `3.4097` | `3.3750` | `-0.0347` | `29.22` / `37.49%` | `35,596` (`38.1%`) | `0.00e+00` |

### Pre-Flight Parity, `c_sz` Sweep, & Zero-DCE 6-Bucket Profiler Results (`.cache/diagnostics/w125_preflight_report.json`)
- **FP32 Eager vs. Pallas `B1-poly` Parity (`<= 1e-3`) — PASS**:
  - `global`: `fwd = 9.54e-7`, `dQ = 1.11e-5`, `dK = 1.21e-5`, `dV = 4.70e-7`, `dVac_rel = 6.15e-7`, `dGam_rel = 2.61e-8`
  - `sw256`: `fwd = 9.54e-7`, `dQ = 1.02e-5`, `dK = 1.21e-5`, `dV = 4.59e-7`, `dVac_rel = 4.65e-7`, `dGam_rel = 2.24e-8`
- **Step-2 `Q/K/V` Grad Health (`vac_scale = 0.005`) — PASS**: `||dQ|| = 2.36e-3`, `||dK|| = 2.37e-3`, `||dV|| = 2.28e-3`, `||dVac|| = 9.41e-4`, `skip = 0`.
- **Real Compact-WY `c_sz ∈ {16, 32, 64}` Sweep (`d_wy_h = 64` LOCKED)**:
  - `c_sz = 16`: `11.423 µs/tok` (`|loss - c16| = 0.00e+00`)
  - `c_sz = 32`: `6.960 µs/tok` (`-39.1%`, `|loss - c16| = 1.36e-5`)
  - **`c_sz = 64` (selected)**: **`5.051 µs/tok`** (`2.26×` faster, `|loss - c16| = 4.10e-5`)
- **Zero-DCE `(lv, g_norm)` 6-Bucket Fwd+Bwd Breakdown (`c_sz = 64`, `B = 64K`)**:
  - `T=1024, B=64K`: **`39,777 tok/s`** (`25.14 µs/tok`, `5.49 GB` HBM) — `attn=18.5%`, `mlp=29.2%`, `ro=6.4%`, `real_wy=13.5%`, `other=22.8%`, `opt=9.6%`
  - `T=2048, B=64K`: **`37,030 tok/s`** (`27.01 µs/tok`, `5.49 GB` HBM) — `attn=20.0%`, `mlp=27.5%`, `ro=5.4%`, `real_wy=18.8%`, `other=19.6%`, `opt=8.7%`

### Hypothesis Verdicts & Speedrun Takeaways
1. **H1 (`B1-poly` Pallas Parity & Zero Vacuum Damping) — CONFIRMED**: Exact FP32 parity (`~1e-7` to `1e-5`) and healthy non-damped Step-2 `Q/K` gradients under `vac_scale = 0.005`.
2. **H2 (`c_sz = 64`, `d_wy_h = 64` Locked Real-WY Speedup) — CONFIRMED**: Cut isolated `4a_real_wy` by `2.26×` (`11.42 → 5.05 µs/tok`), lifted steady `V5E1` throughput to **`38,436 tok/s`** (`40.38%` MFU), and delivered **`-36.4` mnats** `baseline → carry_kv_wy` carry retention (`3.2771 → 3.2406`, zero WY drift!).
3. **H3 (`< 3.280` Official `10.49M` Record) — SHATTERED ON BOTH MODES**:
   - Beat `< 3.280` even on **pure uncarried `baseline`** (**`3.277051`**) and crushed it by **`-39.4` mnats** on **`carry_kv_wy / continuous`** (**`3.240616`**, `PPL 25.55`, `Top-1 38.82%`).
   - Beat prior all-time record `W121-A2` (`3.2540`) by **`-13.4` mnats** using **`33.3%` fewer tokens**, **`43.3%` less wall-clock** (`7.68h` vs `13.54h`), and **`47.3%` less compute** (`2.07 EF` vs `3.93 EF`).
   - **Next `< 3.280` Speedrun Target**: With `3.2406` at `1.00B` (`7.68h`), hitting `< 3.280` (`~3.273–3.276` `carry_kv_wy`) with this exact `W125` trunk requires only **`~780M–800M` tokens (`~1.62–1.66 EF`, `~6.0h` on one `V5E1` / `~1.9h` on one `V6E1`)**!

### Artifacts
- Checkpoint: `.cache/checkpoints/wave125/w125_b1poly_flagship_8l1024_1b_ema_final.pt`
- Diagnostics: `.cache/diagnostics/w125_preflight_report.json`, `.cache/diagnostics/wave125_b1poly_1b_official_p4.json`, `.cache/diagnostics/wave125_b1poly_1b_official_baseline.json`
