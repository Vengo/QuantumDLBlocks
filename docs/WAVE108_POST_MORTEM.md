# Wave 108 Post-Mortem: Consistent-`Rep64K` Chinchilla Refit, Scale Selection, & Track A Go/No-Go Gate

**Scope & Provenance**: Independent audit of Wave 108 (`EXPERIMENT_PLAN_128.md`), Wave 107 anchors (`EXPERIMENT_PLAN_127.md`), and `.cache/live_logs/wave108_chinchilla_fit.json`, backed by [`scripts/refit_wave108_chinchilla_laws.py`](../scripts/refit_wave108_chinchilla_laws.py) (`.cache/live_logs/wave108_chinchilla_refit.json`) and [`scripts/wave108_chinchilla_contour_plotter.py`](../scripts/wave108_chinchilla_contour_plotter.py) (`.cache/plots/wave108_*.png`).

---

## 1. Executive Summary & Core Audit Findings

Wave 108 executed `18/18` Stage-1 and Stage-2 runs cleanly (`0` skipped NaN steps, `iso_ema <= 0.00282`) plus `3` Official `10.49M` FineWeb Shard-0 evaluations, locking **`SCHED_STAR = wsd_ramp`** (`3.8120 Rep64K EMA`) and discovering **`8L×768` (`162.63M` active, `3×(16×16)` bipartite)** at `3.5083` Official `10.49M P4` and an all-time project-record **`31.93%` `MQAR-32`**.

However, our post-Wave-108 audit uncovered **four quantitative issues** that invalidated the naive `fit_wave108_chinchilla_laws.py` wall-clock estimate and must gate Wave 109 Track A:

1. **Grid Ceiling `alpha <= 0.600` (`wave108_fused_a2s2_and_schedules.py:101,678`)**: Removing the hard `0.600` ceiling and keeping all points on consistent `Rep64K` yields **`alpha = 0.8734, beta = 0.3005, E = 2.8427`** (`14-pt`, `R^2 = 0.99176`) and **`alpha = 0.6777, beta = 0.2871, E = 2.7503`** (`15-pt + w107_852m`, `R^2 = 0.99266`).
2. **Legacy `C / 6.0` FLOPs Error**: Actual analytical active FLOPs/token (`compute_wave106_analytical_flops_per_token`) are **`8.91–11.20 × N_active`** (**`1.485–1.867 × 6N`**; `10.1226 × N_active = 1.6871 × 6N` for `8L×768`). Fixing `flops_c / k_eff` brings predicted `C_3` minima (`3.5055–3.5133`) into tight agreement with observed `C_3` (`3.5428–3.5437`).
3. **`-27.1%` Live-Training MFU Drop (`46,034 -> 33,548 tok/s` / `38.47% -> 28.03%` on `8L×768`)**: Synchronous full-pytree D2H CPU EMA snapshots every `WAVE105_EMA_UPDATE_EVERY_TOKENS = 262_144` tokens (`run_wave108_chinchilla_scaling.py:387-391`), per-step `xc_cap` host syncs (`:378-380`), and un-cleared XLA `compiled_cache` (`5.28 GB` live vs `2.39 GB` P0 HBM) cause `8L×768` to require **`23.69h–26.57h`** pre-fix on `1×v5e-1` — **failing Colab's `24.0h` VM cutoff (`NO-GO`)** until fixed!
4. **`T=2048 P4` Carry/Cal Regression (`+0.0263` on `w107_900m_cd96`)**: Clean W108 runs gain **`-0.0339` nats** (`-0.0353` on `8L×768`) from `Official 10.49M T=2048 P4` over `Rep64K` (`3.315 Rep64K ≈ 3.280 Official P4`), whereas `w107_900m_cd96` regressed from `3.4116` (`Base`) to `3.4380` (`P4`). An eval-only `T=2048 P4` fix is mandatory so Track A is not forced to chase `3.280 Rep64K` (`+30%` more tokens).

---

## 2. Stage-1 Schedule Audit (`12L×512`, `D = 250M` Tokens)

| `run_key` | Schedule | Batch (`tok`) | Steady `tok/s` | `Rep64K Raw` | `Rep64K EMA` | Best (`min`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w108_sched_wsd_ramp`** | **`wsd_ramp` (`20%` cd, `min=0.05`)** | `32K→64K→128K` | `44,726.71` | **`3.818554`** | **`3.812042`** | **`3.812042`** |
| `w108_sched_cos2x` | `cosine` (`2.0×D`, `min=0.10`) | `64K` flat | `45,137.82` | `3.908461` | `3.818431` | `3.818431` |
| `w108_sched_cos1x` | `cosine` (`1.0×D`, `min=0.10`) | `64K` flat | `45,001.58` | `3.818838` | `3.821957` | `3.818838` |
| `w108_sched_wsd_flat` | `wsd_flat` (`20%` cd, `min=0.05`) | `64K` flat | `43,672.89` | `3.831772` | `3.826549` | `3.826549` |
| `w108_sched_cos4x` | `cosine` (`4.0×D`, `min=0.10`) | `64K` flat | `42,556.80` | `3.970258` | `3.841597` | `3.841597` |

- **`frame_scale` & Stage-2 Parity Fix**: All 5 Stage-1 arms were internally controlled under `frame_scale = 0.5`; before launching any Stage-2 IsoFLOP run, `_hoist_trunk_weights_direct` (`wave108_fused_a2s2_and_schedules.py:209`) was fixed to `sqrt(d_hid / d_c) = 2.0` + `_int8_phase_ste_table_jax` + `bucket_tok_cap = 512`.
- **`w108_sched_wsd_ramp_eval`**: Listed in `configs/wave108_chinchilla_fleet.json` (`lines 91–103`), **never executed** (no `_eval_results.json` exists).

---

## 3. Schedule-Mismatch Check & Wave 107 Anchor Accounting

- **Wave 107 vs Wave 108 `SCHED_STAR` Differences**:
  - `run_wave107_jax_scaling.py` / `run_wave106_jax_scaling.py` uses `min_lr_mult = 0.02` (`lr_m = 0.025` at `tau=1.0`), fixed `6.55M` warmup, `T=512→1024` at `prog=0.10`, and `B=64K→128K` at `prog=0.70`.
  - `wave108_fused_a2s2_and_schedules.py` uses `min_lr_ratio = 0.05` (`lr_m = 0.0625` at `tau=1.0`), proportional `2.0%` warmup, `T=512→1024` at `prog=0.25`, and `B=64K→128K` at `prog=0.67`.
  - Both share identical `12L×1024` active parameter count (`N_active = 371,586,084`).
- **Un-Quenched `w107_900m` (`852M` / `cd96` `864M`) Accounting**:
  - `.cache/live_logs/w107_12l_a2s2_riem_900m.log:352` logged the **only consistent `Rep64K`** point for `w107_900m` at `step=14741, tok=852,066,304` (`tau = 0.9467`): **`Rep64K CE = 3.4258` (RAW, un-quenched `lr_m = 0.3512` at eval / `0.3441` at `step=14750`)**.
  - Checkpoint `w107_12l_a2s2_riem_900m_cd96.pt` (`864M` tokens, `tau=0.96`, un-quenched `lr_m = 0.2700` vs cooled `0.0250`) has keys `['arch', 'cfg', 'state_dict']` (`missing: ['opt_state', 'ema_state', 'streamer_state']`, `cd96_resumable = False`) and no `Rep64K` eval; its Official `10.49M T2048` eval (`3.411647` Base, `3.437954` P4) cannot be mixed into a `Rep64K` fit.

---

## 4. Consistent-`Rep64K` Unconstrained Refit & Sensitivity Table

All fits below use pure-NumPy coarse-to-fine + 12-start Nelder-Mead (`alpha, beta in [1e-3, 3.0]`, zero `0.600` ceiling, zero `0.11` floor) and corrected `k_eff = 10.1226` (`8L×768`):

| Fit Variant | `E` | `A` | `B` | `alpha` | `beta` | `R^2` | `RMSE` | `8L×768 D_req (3.315)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| W108 Legacy Clamped (`14-pt`, `alpha<=0.60`) | `2.7936` | `11,723.6` | `273.00` | `0.6000`* | `0.3000` | `0.99163` | `0.02180` | `3.392B` *(legacy fit)* |
| **`fit_13pt_w108_only` (No W107)** | `2.8433` | `1,540,380.8` | `273.18` | **`0.8811`** | `0.3003` | `0.99157` | `0.02244` | `3.214B` |
| **`fit_14pt_unconstrained` (`+w107_250m`)** | `2.8427` | `1,347,854.1` | `274.28` | **`0.8734`** | `0.3005` | `0.99176` | `0.02163` | **`3.209B`** |
| **`fit_15pt_with_w107_852m` (`3.4258` raw)** | `2.7503` | `47,185.8` | `226.23` | **`0.6777`** | `0.2871` | **`0.99266`** | **`0.02157`** | **`2.861B`** |
| `w107_900m` cd-adj (`-0.025` -> `3.4008@900M`) | `2.6885` | `10,284.6` | `200.67` | `0.5873` | `0.2788` | `0.99223` | `0.02243` | `2.679B` |
| `w107_900m` cd-adj (`-0.035` -> `3.3908@900M`) | `2.6455` | `3,952.9` | `187.61` | `0.5298` | `0.2741` | `0.99179` | `0.02316` | `2.587B` |
| `drop_raw_c1m5_14pt` (drop `36.1M` raw pt) | `2.9863` | `2,901,918.2` | `1,007.08` | `0.9132` | `0.3785` | `0.99264` | `0.01865` | `3.871B` |
| `14pt` `E`-anchored `E = 1.70 / 1.85 / 2.00` | `1.70–2.00` | `4.56–5.23` | `298.7–302.6` | `0.0682–0.0900` | `0.3055–0.3064` | `0.9906–0.9907` | `0.0230` | `3.505B–3.524B` |
| `15pt` `E`-anchored `E = 1.70 / 1.85 / 2.00` | `1.70–2.00` | `4.86–5.78` | `260.8–264.6` | `0.0731–0.0974` | `0.2963–0.2972` | `0.9920–0.9921` | `0.0224–0.0225` | `3.192B–3.226B` |

**Key Conclusions**:
1. **`w107_250m` does not tilt `alpha/beta`**: `13-pt` vs `14-pt` differs by only `delta_alpha = -0.0077` (`w107_250m` residual = `-0.00035` nats).
2. **`w107_852m` (`3.4258` raw) is conservative vs a quenched `900M` anchor**: Including un-quenched `w107_852m` pulls `alpha` from `0.8734` to `0.6777` (`2.861B` tokens on `8L×768`); accounting for `-0.025` to `-0.035` nats of missing cooldown lowers `D_req` further to `2.59B–2.68B`. Keeping `14-pt` (`3.209B`) as the conservative upper bound and `15-pt` (`2.861B`) as primary bounds the true `SCHED_STAR` trajectory cleanly.
3. **`E`-anchoring invariant**: Along the `(E, A, alpha)` ridge (`E in [1.70, 2.84]`), `beta` stays locked at `0.287–0.306`, and `15-pt E=1.85` requires `3.207B` tokens on `8L×768` — matching `14-pt` (`3.209B`).
4. **Corrected FLOPs Ratios (`1.485–1.867 × 6N`)**: `6L×512 = 8.909 * N (1.485×)`, `12L×512 = 10.616 * N (1.769×)`, `8L×768 = 10.123 * N (1.687×)`, `10L×768 = 10.712 * N (1.785×)`, `12L×768 = 10.972 * N (1.829×)`, `8L×1024 = 10.497 * N (1.750×)`, `12L×1024 = 11.204 * N (1.867×)`. At `C_3 = 1.041e18`, `15-pt` corrected optimum is `N* = 71.31M, D* = 1442.05M, pred = 3.5055` (vs legacy `6N` `pred = 3.4299`).

---

## 5. `Official 10.49M P4` Calibration & Iso-Wallclock Scale Selection

| Run | `Rep64K` | `Official T=2048 Base` | `Official T=2048 P4` | `Official P4 - Rep64K` | `P4 - Base` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `w108_c2_m1_6l512` (`6L×512`) | `3.6354` | `3.6331` | `3.6040` | `-0.0314` | `-0.0291` |
| `w108_c3_m2_12l512` (`12L×512`) | `3.5428` | `3.5364` | `3.5078` | `-0.0350` | `-0.0286` |
| `w108_c3_m3_8l768` (`8L×768`) | `3.5437` | `3.5434` | `3.5083` | **`-0.0353`** | `-0.0350` |
| `w107_12l_a2s2_riem_250m` (`12L×1024`) | `3.7076` | `3.7025` | `3.6575` | `-0.0500` | `-0.0449` |
| `w107_12l_a2s2_riem_900m_cd96` (`864M`) | — | `3.4116` | `3.4380` | — | **`+0.0263` (REGRESSION)** |

Mean clean W108 `Official P4 - Rep64K` is `-0.0339` (`-0.0353` on `8L×768`), calibrating `< 3.280 Official P4` to **`3.315 Rep64K`**.

### Iso-Wallclock Frontier to `3.315 Rep64K` (`v5e-1` `197 TF, 3.26 CU/hr` & `v6e-1` `918 TF`)

| Scale | `N_active` | `GFLOP/tok` | `D_req` (`15pt` / `14pt`) | `v5e-1` Pre-Fix (`28.0%`/Live) | **`v5e-1` Post-Fix (`38.5%`/P0)** | Post-Fix `CUs` | `v6e-1` Post-Fix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8L×768` (`#1`)** | **`162.63M`** | `1.6462` | **`2.861B` / `3.209B`** | `23.69h` / `26.57h` (**NO-GO**) | **`17.26h` / `19.36h`** | **`56.27` / `63.11`** | **`3.70h` / `4.16h`** |
| `10L×768` (`#2`) | `192.16M` | `2.0584` | `2.568B` / `2.887B` | `26.58h` / `29.89h` | `19.37h` / `21.78h` | `63.15` / `71.00` | `4.16h` / `4.67h` |
| `12L×512` (`#3`) | `108.20M` | `1.1487` | `4.031B` / `4.586B`* | `26.32h` / `29.95h` | `19.51h` / `22.20h` | `63.60` / `72.37` | `4.19h` / `4.76h` |
| `6L×512` (`#4`) | `69.88M` | `0.6225` | `7.038B` / `8.728B`* | `28.85h` / `35.78h` | `19.84h` / `24.60h` | `64.68` / `80.20` | `4.26h` / `5.28h` |
| `8L×1024` (`#5`) | `268.74M` | `2.8210` | `2.153B` / `2.450B` | `23.88h` / `27.18h` | `20.39h` / `23.21h` | `66.47` / `75.66` | `4.38h` / `4.98h` |
| `12L×768` (`#6`) | `220.49M` | `2.4191` | `2.374B` / `2.681B` | `28.89h` / `32.62h` | `21.05h` / `23.77h` | `68.62` / `77.49` | `4.52h` / `5.10h` |
| `12L×1024` (`#7`) | `371.59M` | `4.1631` | `1.890B` / `2.186B` | `32.47h` / `37.56h` | `26.14h` / `30.23h` | `85.22` / `98.55` | `5.61h` / `6.49h` |

*\*`12L×512` and `6L×512` exceed the `4.0B`-token (`40`-shard) zero-epoch-repeat budget and lag on `MQAR-32` (`6.35%` vs `31.93%`). If targeting raw `3.280 Rep64K` without `P4`, `8L×768` requires `3.828B` (`23.10h` post-fix, `15-pt`) to `4.42B` (`26.67h`, `14-pt`), underscoring why the `T=2048 P4` fix is mandatory.*

**Why `8L×768` Beats Larger Scales**: Although `10L×768`, `12L×768`, and `8L×1024` reduce $D_{\text{req}}$ by `10.2%–24.7%`, their active FLOPs/token jump by `+25.0%`, `+47.0%`, and `+71.4%`, making every larger scale slower on wall-clock and more expensive in CU.

---

## 6. Explicit Track A Go / No-Go Gate (Wave 109 Pre-Flight)

- **Selected Scale & Budget**: **`8L×768`** (`162.63M` active, `3×(16×16)` bipartite), **`target_tokens_B = 2.86B`** (`15-pt`) to **`3.21B`** (`14-pt` conservative, `~3.20B` target inside `4.0B` shard cache).
- **Pre-MFU-Fix Status**: **HARD NO-GO** (`23.69h–26.57h` on `1×v5e-1`, breaching `24.0h` Colab cutoff).
- **Post-MFU-Fix Gate (`GO` only when ALL 4 blockers pass)**:
  1. **`live_8lx768_mfu_fix`**: Live `8L×768` (`mb=2`, async EMA + logging) achieves **`>= 42,500 tok/s` (`>= 35.5%` MFU)** on `v5e-1` (target `~45–46k tok/s`).
  2. **`wallclock_and_cu_gate`**: Estimated wall-clock **`<= 20.0h`** on `1×v5e-1` (`17.26h–19.36h`, `56.27–63.11 CU <= 70.0 CU` gate; `3.70h–4.16h` on `v6e-1`) with verified `.resume.pt` save/restore (`opt_state`, `ema_state`, `streamer_state`).
  3. **`t2048_p4_carry_cal_fix`**: Eval-only `T=2048 P4` fix resolves the `+0.0263` regression on `w107_900m_cd96.pt` (`carry_plus_cal <= baseline`).
  4. **`fineweb_shards_001_040`**: `4.0B` FineWeb tokens cached prior to launch (`0` epoch repeats).
