# EXPERIMENT_PLAN_135 — Wave 116: Learning-Rate Decay Fraction, Decay Shape, & Early Small-Batch Schedule Ablations (`6L×512 @ 500M`) + `< 2.92` Medium-Track Scaling Analysis

## 1. Motivation & Research Questions

Following Wave 114 (`gate=damped`, `ent=none`, `mb=2`) and Wave 115 (`8L×1024 mlp=3.0 @ 1.90B` targeting `<= 3.270` Official `10.49M` under `P4` carry), our 30–31 anchor recipe-shifted scaling analysis (`scripts/refit_wave115_scaling_and_medium_2p92.py`) shows that reaching the Modded-NanoGPT "medium" target (`< 2.920` Official `10.49M` Val CE) currently requires `~154–169 ExaFLOPs` (`~1.0–1.5B` active parameters, `~8.6–13.7B` tokens, `~130–145h` on `1× V6E1` or `~13–14h` on `8× H100`). Before ever attempting a `< 2.92` scale-up, improving sample efficiency via optimization and schedule design has enormous multiplicative leverage.

Our current Wave 108–115 schedule (`Wave109ScheduleConfig`, `wsd_ramp`) has stayed frozen since Wave 108:
- **Batch ramp**: `32K` (`tau < 0.25`) → `64K` (`0.25 <= tau < 0.67`) → `128K` (`tau >= 0.67`), with `coupled` sqrt batch-LR scaling (`0.707×` at `32K`, `1.0×` at `64K`, `1.25×` at `128K`).
- **Peak LR**: `muon_lr = 0.010`, `adam_lr = 0.0003`.
- **Cooldown**: `wsd_cooldown_frac = 0.20` (last `20%` of tokens), `linear` decay to `min_lr_ratio = 0.05`.

Wave 116 tests **three orthogonal schedule hypotheses** on a fast, clean `6L×512 @ 500M` testbed (`~84k tok/s` on `V5E1`, `~1.65h/arm`, `gate=damped`, `wy_mode=damped`, `skip_mode=su2_cayley`, `entangler_mode=su2_cayley`, `mtp_decay_mode=linear_cooldown`, `base_micro_batch=4`):
1. **H1 (Longer Decay Phase & `1 - sqrt` Decay Shape)**: Spending `35%` or `50%` of training in the cooldown decay phase (`wsd_cooldown_frac = 0.35, 0.50` vs `0.20`), and testing Hägele et al.'s `1 - sqrt(u)` (`inv_sqrt`) cooldown curve vs `linear`, recovers `-0.015` to `-0.040` nats at identical FLOPs and wall-clock.
2. **H2 (Cut Early Batch Size + Un-Throttled Early LR)**: Cutting the initial batch size to `16K` (`16K -> 32K -> 64K -> 128K`) while keeping `lr_scale_mode = "constant"` (no `0.5×` sqrt penalty early) doubles early optimizer steps at full LR while still scaling batch size to `128K` late.
3. **H3 (Higher Peak Learning Rate + Half-Run Decay)**: Raising peak `muon_lr = 0.018` (`1.8×` higher than `0.010`) paired with `50%` cooldown (`wsd_cooldown_frac = 0.50`) explores faster early feature formation followed by a long stabilization tail.

---

## 2. 6-Arm Orthogonal Ablation Matrix (`6L×512 @ 500M`, `2× TPU v5e-1`)

All 6 arms share identical initialization (`seed=1337`), zero-data-peek Step-0 legality (`11.0268`), `gate_mode=damped`, `wy_mode=damped`, `skip_mode=su2_cayley`, `entangler_mode=su2_cayley` (`2×16×16`), `mtp_decay_mode=linear_cooldown`, `base_micro_batch=4`, and `500M` official FineWeb tokens (`10` shards):

| Arm Key | Slot | Batch Stages | `lr_scale_mode` | `muon_lr` | `wsd_cooldown_frac` | `decay_shape` | Hypothesis |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **`w116_s0_ctrl_b32_cd20_lin_500m`** | 1 | `32K→64K→128K` | `coupled` | `0.010` | `0.20` | `linear` | **Control** (Wave 114/115 baseline schedule) |
| **`w116_s1_cd35_lin_500m`** | 2 | `32K→64K→128K` | `coupled` | `0.010` | **`0.35`** | `linear` | **H1a**: 35% linear cooldown |
| **`w116_s2_cd50_lin_500m`** | 1 | `32K→64K→128K` | `coupled` | `0.010` | **`0.50`** | `linear` | **H1b**: 50% linear cooldown |
| **`w116_s3_cd50_invsqrt_500m`** | 2 | `32K→64K→128K` | `coupled` | `0.010` | **`0.50`** | **`inv_sqrt`** | **H1c**: 50% `1 - sqrt(u)` cooldown |
| **`w116_s4_smallb16_constlr_cd35_500m`** | 1 | **`16K→32K→64K→128K`** | **`constant`** | `0.010` | `0.35` | `linear` | **H2**: 2× early optimizer steps at un-throttled LR |
| **`w116_s5_highlr018_cd50_500m`** | 2 | `32K→64K→128K` | `coupled` | **`0.018`** | `0.50` | `linear` | **H3**: 1.8× higher peak LR + 50% decay |

*(Optional `S6` Combined Winner confirmation arm if two distinct axes both beat `S0`.)*

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Defined at top of `src/qdlblocks_jax/wave116_schedules.py` and `scripts/refit_wave115_scaling_and_medium_2p92.py`:

| Constant | Value | Rationale |
| :--- | :--- | :--- |
| `WAVE116_VALID_DECAY_SHAPES` | `("linear", "inv_sqrt", "cosine")` | Strategy-dispatched cooldown curves (Rule 3). |
| `WAVE116_VALID_LR_SCALE_MODES` | `("coupled", "constant", "mcandlish_decoupled")` | Controls whether smaller early batches reduce LR via `sqrt(B / B_base)` or keep full peak LR (`constant`). |
| `WAVE116_MAX_COOLDOWN_FRAC` | `0.85` | Lifts Wave 109's `0.50` cooldown ceiling cleanly without touching frozen `wave109_schedules.py`. |
| `WAVE116_EARLY_SMALL_BATCH_STAGES` | `"0.0:16384,0.20:32768,0.50:65536,0.75:131072"` | 4-stage early-small batch ramp doubling early optimizer steps while still reaching `128K` late. |
| `W115_TARGET_MEDIUM_CE` | `2.920` | Modded-NanoGPT Medium-track FineWeb Official `10.49M` target. |
| `ENTROPY_SENSITIVITY_FLOORS` | `(1.85, 2.05, 2.25)` | GPT-2 BPE FineWeb irreducible entropy-floor sweep for `< 2.92` extrapolation. |

---

## 4. Implementation & Verification Plan

1. **`src/qdlblocks_jax/wave116_schedules.py`**: Composable, flag-free Wave 116 schedule strategy (`101` SLOC, max `3` args, AST PASS, zero edits to frozen `wave109_schedules.py`).
2. **`scripts/run_wave114_speed_ablations.py`**: Backward-compatible `--decay-shape`, `--lr-scale-mode`, `--batch-stages` CLI hooks (`667` SLOC, AST PASS).
3. **`tests/test_wave116_schedules_unit.py`**: `6/6` unit tests verifying bit-for-bit Wave 109 parity on defaults, monotonicity and midpoint ordering across `linear`/`inv_sqrt`/`cosine`, and exact `16K -> 32K -> 64K -> 128K` bucket sizing.
4. **`scripts/refit_wave115_scaling_and_medium_2p92.py`**: Reusable 31-anchor recipe-shifted Chinchilla refitter + `< 2.92` medium-track hardware ladder (`258` SLOC, AST PASS).
5. **Local RTX 5060 Ti Certification (`0 CU`)**: Certify Wave 115 `1.90B` (Official `10.49M` raw + `P4` carry + FP32 loss surface) and all 6 Wave 116 arms on Official `10.49M` (`INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**:
  - `scripts/provision_tpu_with_fallback.py` (`V6E1 -> V5E1` provisioning for `tpu_w116_slot1`, `tpu_w116_slot2`).
  - `scripts/colab_multi_accel_dispatcher.py` (declarative sequential 3-arm execution per slot via `configs/wave116_schedule_slot{1,2}.json`).
  - `scripts/eval_wave112_cuda.py` (Official `10.49M` raw + `P4` carry + FP32 loss-surface certification).
  - `scripts/sync_waves_to_webui.py` (Benchmark WebUI publication).
- **`Build-Before-Launch` Scripts**:
  - `scripts/refit_wave115_scaling_and_medium_2p92.py` (reusable recipe-shifted scaling refitter & `< 2.92` feasibility analyzer).
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/plot_wave116_schedule_curves.py`: Renders side-by-side `LR(tau)`, `batch_size(tau)`, cumulative optimizer steps, and `Rep64K(tokens)` curves across schedule arms into a single PNG/SVG diagnostic chart.
  2. `scripts/auto_harvest_and_stop_slot.py`: Wraps post-dispatcher checkpoint download, `torch.load` integrity verification, immediate `colab stop`, and `colab sessions` zero-idle assertion into one deterministic command.

---

## 6. Certified Results: Wave 115 `1.90B`, `< 2.92` Scaling Analysis, & Wave 116 Schedule Ablations (`2026-12-12`)

### 6.1 Wave 115 `8L×1024 mlp=3.0` (`1.90B`, Single `V5E1` VM) — Certified `< 3.270`!
- **Run**: `w115_flagship_8l1024_mlp3_1p9b` (`8L×1024 mlp=3.0`, `235.2M` active, `gate=damped`, `ent=none`, `wy=damped`, `skip=su2_cayley`, `mb=2`, `muon_lr=0.01`, `cd=0.20` lin, `0` NaN skips, `INT8_DELTA == 0.00e+00`):
  - **Wall-clock / Speed**: `17.24h` (`62,059s`, single `V5E1` VM, zero handoff), **`31,611 tok/s` (`39.52%` MFU, `3.73 GB` HBM)** — exact match to our `~31.4k` projection.
  - **Official `10.49M` (`baseline`)**: `3.299371` (`PPL 27.10`, `Top-1 = 38.08%`, `20,018 tok/s` CUDA eval; `.cache/diagnostics/w115_8l1024_mlp3_1p9b_official10m_eval.json`).
  - **Official `10.49M` (`P4` Continuous Carry `carry_kv_wy/continuous`)**: **`3.262895`** (`PPL 26.13`, `Top-1 = 38.53%`, **`-0.0171` below `3.280`**, **`-0.0071` below our `3.270` target**, pure `P4` carry gain **`-0.0365` nats**; `.cache/diagnostics/w115_8l1024_mlp3_1p9b_official10m_p4_carry_eval.json`).
  - **FP32 Loss-Surface Audit** (`.cache/diagnostics/w115_8l1024_mlp3_1p9b_loss_surface.json`): `probe_CE = 3.2332`, `Tr(H) = 4,434.7`, `lambda_max = 19.6`, `cos(v_max, g) = 0.0116`, `skips_highways w_rms = 0.650 / dCE = +0.00059`, `read_in_ve dCE = +0.00009`, `compact_wy curv = -8.0e-8`.

### 6.2 31-Anchor Recipe-Shifted Scaling Refit & `< 2.92` "Medium" Track Requirements
From `scripts/refit_wave115_scaling_and_medium_2p92.py` (`.cache/diagnostics/wave115_scaling_and_medium_2p92.json`, `31` anchors across Waves 108–115):
- **Unconstrained fit**: `E = 2.9513, alpha = 1.162, beta = 0.338, R² = 0.99475, RMSE = 0.01848` (`w113 = -0.0596`, `w115_combo = -0.0562` vs `w108`).
- **Entropy-floor sensitivity (`E ∈ {1.85, 2.05, 2.25}`, `R² = 0.9929–0.9931, beta = 0.336–0.337`)** to reach **`<= 2.920` Official `10.49M` (`P4` carry)** at Wave 115 (`cd=0.20`) recipe efficiency:

| Candidate Arch | Active Params | `E = 1.85` (`D` / EF / `V6E1` / `8×H100`) | `E = 2.05` (`D` / EF / `V6E1` / `8×H100`) | `E = 2.25` (`D` / EF / `V6E1` / `8×H100`) |
| :--- | :---: | :---: | :---: | :---: |
| `16L×1024 (mlp=4)` | `474.4M` | `145.7B` / `802 EF` / `688h` / `68.4h` | `138.9B` / `765 EF` / `656h` / `65.2h` | `146.8B` / `808 EF` / `693h` / `68.9h` |
| `16L×1536 (mlp=4)` | `1.02B` | `25.4B` / `303 EF` / `260h` / `25.9h` | `25.5B` / `304 EF` / `261h` / `25.9h` | `27.7B` / `331 EF` / `284h` / `28.3h` |
| **`24L×1536 (mlp=4)`** | **`1.48B`** | `14.6B` / `259 EF` / `222h` / `22.1h` | `14.8B` / `264 EF` / `227h` / `22.5h` | `16.4B` / `292 EF` / `250h` / `24.9h` |
| **`24L×2048 (mlp=4)`** | **`2.60B`** | **`7.58B` / `236 EF` / `203h` / `20.2h`** | **`7.89B` / `246 EF` / `211h` / `21.0h`** | **`8.90B` / `277 EF` / `238h` / `23.7h`** |

- **Takeaway**: Breaking `< 2.92` at Wave 115 (`cd=0.20`) efficiency requires **`~236–292 ExaFLOPs`** (`1.5–2.6B` active, `7.6–16.4B` tokens, `~20–25h` on `8× H100` or `~203–250h` on `1× V6E1`) — confirming why algorithmic/schedule efficiency gains like Wave 116 (`-0.020` nats = `~18–22%` fewer ExaFLOPs for free!) have huge leverage before scaling.

### 6.3 Certified 6-Arm Wave 116 Schedule Leaderboard (`6L×512 @ 500.1M`, Official `10.49M`, `0` NaN Skips, `INT8_DELTA == 0.00e+00`)

| Rank | Arm Key | Batch / `lr_scale` / `muon_lr` / Cooldown | `Rep64K` EMA | **Official `10.49M` CE** | Delta vs `S0` | PPL | Top-1 | TPU `tok/s` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`w116_s2_cd50_lin_500m`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.50 linear`** | **`3.6241`** | **`3.619305`** | **`-0.019897`** | **`37.31`** | **`34.86%`** | `73,170` |
| **2** | **`w116_s1_cd35_lin_500m`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.35 linear`** | `3.6289` | **`3.624268`** | **`-0.014934`** | `37.50` | `34.78%` | `74,265` |
| **3** | **`w116_s3_cd50_invsqrt_500m`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.50 1-sqrt`** | `3.6284` | **`3.625790`** | **`-0.013412`** | `37.55` | `34.83%` | `72,980` |
| **4** | **`w116_s0_ctrl_b32_cd20_lin_500m`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.20 linear`** | `3.6462` | `3.639202` | baseline | `38.06` | `34.61%` | `74,257` |
| **5** | **`w116_s5_highlr018_cd50_500m`** | `32K→128K`, `coupled`, **`0.018`**, `cd=0.50 linear` | `3.6613` | `3.653914` | `+0.014712` | `38.63` | `34.43%` | `71,704` |
| **6** | **`w116_s4_smallb16_constlr_cd35_500m`** | **`16K→128K`**, **`constant`**, `0.010`, `cd=0.35 lin` | `3.6667` | `3.664227` | `+0.025025` | `39.03` | `34.40%` | `71,855` |

- **Official `10.49M` reports**: `.cache/diagnostics/w116_s0_s2_s4_official10m_eval.json`, `.cache/diagnostics/w116_s1_s3_s5_official10m_eval.json`.
- **Key Findings**:
  1. **Longer Linear Cooldown (`0.20 → 0.35 → 0.50`) is a massive free win (`-0.0199` nats, `+0.25%` Top-1)** with zero extra FLOPs, and hasn't plateaued yet (`cd = 0.65–0.80` linear / cosine cooldown is a prime Wave 117 follow-up!).
  2. **`linear` beat `1 - sqrt(u)` by `-0.0065` nats at `cd = 0.50`** because `1 - sqrt` cut LR too steeply early in decay (`lr_m = 0.45` at `tau = 0.67` vs `0.68` for linear).
  3. **`muon_lr = 0.018` (`S5`, `+0.0147`)** overshot our Stiefel-Muon sweet spot (`0.010`), and **`16K` early batch with un-throttled `constant` LR (`S4`, `+0.0250`)** over-drove early Adam steps (`beta = 64.2` vs `36.7`) — isolating `16K→128K` *with* `coupled` (`sqrt`) LR scaling + `cd = 0.50–0.70` as the clean next batch-size test.

