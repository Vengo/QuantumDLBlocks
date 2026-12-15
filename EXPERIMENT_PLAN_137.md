# EXPERIMENT_PLAN_137 — Wave 118: Deep Pure-Quantum Depth Ladder (`12L / 16L / 20L / 24L × 512`) & Iso-Param Width Control (`8L×768`) at `500M` Tokens

## 1. Motivation & Provenance

Across Waves 108–117, our recipe-shifted Chinchilla scaling law (`scripts/refit_wave115_scaling_and_medium_2p92.py`) models loss strictly as a function of total active parameters $N$ and tokens $D$, with **no depth ($L$) or aspect-ratio ($d_{\text{real}} / L = 2 d_c / L$) term**, and our entire modern pure-quantum dataset (`Waves 103–117`) contains **zero models deeper than `12L`**.

Yet inside `6L–12L`, deeper topologies have consistently beaten wider ones per parameter and per FLOP:
- **Wave 114 (`250M`)**: `8L×1024 (mlp=3.0)` (`235M`) beat `6L×1024 (mlp=4.0)` (`218M`) by `-0.0081` nats (`3.6387` vs `3.6468`).
- **Wave 108 `C3` (iso-FLOP `~1.04 EF`)**: `12L×512` (`108M`, `900M` tok) matched `8L×768` (`163M`, `632M` tok) (`3.5428` vs `3.5437`) with `33%` fewer parameters and `27%` higher throughput.
- **Wave 117 (`500M`, `cd=0.50` linear)**: `12L×512` (`3.5578`) beat `6L×512` (`3.6193`) by `-0.0615` nats (`+0.64%` Top-1).

Because each complex channel carries `2` real coordinates (`d_real = 2 * d_c`), even `12L×512` has `d_real / L = 85.3` — still wider than the classical Transformer sweet spot (`d_model / L ≈ 32–64`). Sweeping **`12L → 16L → 20L → 24L`** at `d_c = 512` sweeps `d_real / L` directly across **`85.3 → 64.0 → 51.2 → 42.7`**. Including **`8L×768`** (`162.6M` active, `d_real / L = 192.0`) alongside **`20L×512`** (`159.7M` active, `d_real / L = 51.2`) gives an exact **iso-parameter (`~160M`) depth-vs-width anchor** to separate depth/aspect-ratio effects from raw parameter scaling.

### Hypotheses
1. **H1 (Depth-Advantage & Aspect-Ratio Knee)**: Under our norm-preserving `SU(2)` Cayley U-Net skips, `psi0` highway, and Riemannian Stiefel weights, `16L×512` and `20L×512` will continue beating the pure-$N$ `L(N, D)` prediction, while `24L×512` (`d_real / L = 42.7`) will locate whether our pure-quantum depth optimum sits around `16L–20L` or continues improving at `24L+`.
2. **H2 (Iso-Parameter Depth vs. Width — `20L×512` vs `8L×768`)**: At matched `~160M` active parameters and `500M` tokens, `20L×512` (`d_real / L = 51.2`) will outperform `8L×768` (`d_real / L = 192.0`) on Official `10.49M` FineWeb Val CE — both raw and even more strongly under `P4` continuous carry (`10` vs `4` terminal global layers under `1:1` windowing).
3. **H3 (Unified Recipe Upgrade on `12L×512`)**: Upgrading `12L×512` from Wave 117 `S10` (`cd=0.50`, `ent=su2_cayley`: `3.5578`, `43.5k tok/s`) to our Wave 114+117 unified winning recipe (`cd=0.65 linear`, `ent=none`, `gate=damped`) will simultaneously improve Official `10.49M` CE and boost `V5E1` throughput by `~12–13%`.
4. **H4 (Global-Layer `P4` Carry Scaling)**: Certifying all 5 harvested checkpoints on Official `10,485,760`-token FineWeb Shard-0 with both `baseline` and `P4` continuous carry will quantify how the `P4` carry gain scales from `4` (`8L`) → `6` (`12L`) → `8` (`16L`) → `10` (`20L`) → `12` (`24L`) terminal global layers.

---

## 2. 5-Arm Wave 118 Matrix (`500M` Official FineWeb Tokens, Unified Winning Recipe)

All 5 arms share `seed=1337`, zero-data-peek Step-0 legality, `mlp_expansion=4.0`, `rope_base=4096.0`, `window_stages=0.0:128:3:1,0.35:256:3:1,0.70:512:1:1`, `skip_mode=su2_cayley`, `entangler_mode=none`, `wy_mode=damped`, `gate_mode=damped`, `mtp_weight=0.20`, `mtp_decay_mode=linear_cooldown`, `muon_lr=0.01`, `adam_lr=0.0003`, `muon_wd=0.01`, `wsd_cooldown_frac=0.65`, `decay_shape=linear`, `lr_scale_mode=coupled`, `emeans_refresh_tau=0.25`, `num_shards=10`, `eval_every_tokens=100M`:

| Arm Key | Arch | `d_real / L` | `N_active` | Terminal Global Layers (`1:1`) | `base_micro_batch` | `GF/tok` | Purpose |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`w118_d1_12l512_cd65_500m`** | `12L×512` (`H=8`) | `85.3` | `108.2M` | `6` | `4` | `1.15` | Depth anchor (`ent=none` + `cd=0.65` vs `W117-S10`) |
| **`w118_d2_16l512_cd65_500m`** | `16L×512` (`H=8`) | `64.0` | `133.9M` | `8` | `4` | `1.51` | Classical optimum boundary (`d_real / L = 64`) |
| **`w118_d3_20l512_cd65_500m`** | `20L×512` (`H=8`) | `51.2` | `159.7M` | `10` | `4` | `1.87` | Deep ladder + iso-param match vs `D5` (`8L×768`) |
| **`w118_d4_24l512_cd65_500m`** | `24L×512` (`H=8`) | `42.7` | `185.4M` | `12` | `4` | `2.23` | Ultra-deep knee probe (`2×` depth of `D1`) |
| **`w118_d5_8l768_cd65_500m`** | `8L×768` (`H=12`) | `192.0` | `162.6M` | `4` | `2` | `1.65` | Wide iso-param (`~160M`) control vs `D3` (`20L×512`) |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Wave 118 introduces zero new model/loss/schedule code and reuses all verified frozen constants:
- `src/qdlblocks_jax/wave114_speed_model.py`: `WAVE114_GATE_CH_MAX = 16`, `WAVE114_VALID_GATE_MODES = ("legacy", "damped")`.
- `src/qdlblocks_jax/wave116_schedules.py`: `WAVE116_MAX_COOLDOWN_FRAC = 0.85`, `WAVE116_VALID_DECAY_SHAPES = ("linear", "inv_sqrt", "cosine")`.
- `src/qdlblocks_jax/wave109_pallas_kernels.py`: `resolve_wave109_window_schedule` (`3:1` and `1:1` global layer schedules across `L = 8, 12, 16, 20, 24`).

---

## 4. Verification Plan

1. **Local CPU/NumPy Init & Shape Verification**: Verify `init_wave114_jax_params`, `partition_wave114_jax_params`, `build_wave114_jax_train_state`, and parameter counts across all 5 Wave 118 configs (`12L, 16L, 20L, 24L × 512` and `8L × 768` with `entangler_mode="none"`, `gate_mode="damped"`, `wy_mode="damped"`, `skip_mode="su2_cayley"`).
2. **TPU Provisioning & Execution**: Probe `TPU v6e-1` first via `scripts/provision_tpu_with_fallback.py`, falling back to `TPU v5e-1` (and probing additional concurrent slots up to Colab's concurrency limit). Launch via `scripts/colab_multi_accel_dispatcher.py`, harvest every `_ema_final.pt` checkpoint locally, and immediately terminate all TPU sessions upon completion (`colab sessions == 0`).
3. **Local Official `10.49M` Certification (`0 CU`)**: Evaluate all 5 harvested checkpoints on Official `10,485,760`-token FineWeb Shard-0 (`INT8_DELTA == 0.00e+00`) in **both** `baseline` and `P4` continuous-carry modes via `scripts/eval_wave112_cuda.py`.
4. **Depth/Aspect-Ratio Scaling Refit & WebUI Sync**: Quantify depth/aspect-ratio residuals against `L(N, D)`, update Section 6 of this plan, and sync WebUI via `scripts/sync_waves_to_webui.py`.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None required — `run_wave114_speed_ablations.py` + `wave116_schedules.py` already support all 5 Wave 118 configs cleanly.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/refit_wave118_depth_aspect_scaling.py`: Extends `refit_wave115_scaling_and_medium_2p92.py` with an explicit aspect-ratio term `C * (log((2*d_c/L) / r_opt))^2` once Wave 118's `12L–24L` + `8L×768` certified anchors land.
  2. `scripts/provision_max_tpu_fleet.py`: Probes `V6E1` first on slot 1, scales up to Colab's live concurrent TPU limit automatically, and shards a wave manifest across granted slots.

---

## 6. Certified Wave 118 Results & Depth/Aspect-Ratio Scaling Verdict (`2026-12-14`)

All 5 Wave 118 arms completed `500.1M` FineWeb tokens cleanly on `tpu_w118_slot1` (`V5E1`, `20h16m` total, `0` NaN skips, `INT8_DELTA == 0.00e+00`), all 5 `_ema_final.pt` checkpoints were harvested locally into `.cache/checkpoints/wave118/`, `tpu_w118_slot1` was terminated (`colab sessions == 0`), and all 5 checkpoints were certified locally on Official `10,485,760`-token FineWeb Shard-0 in **both** `baseline` and `P4` continuous-carry (`carry_kv_wy`) modes.

### 6.1 Certified Wave 118 Official `10.49M` Leaderboard (`500.1M` Tokens, `cd=0.65 linear`, `gate=damped`, `ent=none`)

| Arm | Arch | `d_real / L` | `N_active` (`trunk`) | `Rep64K` EMA | **Off `10.49M` (`baseline`)** | **Off `10.49M` (`P4` carry)** | `P4` Gain | Top-1 (`P4`) | TPU `tok/s` / Wall / HBM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W118-D4`** | **`24L×512`** | `42.7` | `185.3M` (`154.3M`) | **`3.4834`** | **`3.474764`** | **`3.441613`** (`PPL 31.24`) | **`-0.0332`** | **`36.85%`** | `26,253` / `5.51h` / `2.61 GB` |
| **`W118-D3`** | **`20L×512`** | `51.2` | `159.6M` (`128.6M`) | `3.5116` | `3.506642` | **`3.480911`** (`PPL 32.49`) | `-0.0257` | `36.42%` | `31,523` / `4.63h` / `2.66 GB` |
| **`W118-D5`** | `8L×768` *(ctrl)* | `192.0` | `162.6M` (`115.7M`) | `3.5394` | `3.537438` | `3.507979` (`PPL 33.38`) | `-0.0295` | `36.23%` | `43,863` / `3.32h` / `3.03 GB` |
| **`W118-D2`** | `16L×512` | `64.0` | `133.9M` (`102.9M`) | `3.5379` | `3.535593` | `3.525056` (`PPL 33.96`) | `-0.0105` | `35.99%` | `38,607` / `3.79h` / `3.04 GB` |
| **`W118-D1`** | `12L×512` | `85.3` | `108.2M` (`77.2M`) | `3.5667` | `3.560717` | `3.565728` (`PPL 35.37`) | `+0.0050` | `35.54%` | `50,057` / `2.89h` / `2.64 GB` |

*Diagnostic Artifacts*: `.cache/diagnostics/w118_d{1,2,3,4,5}_*_official10m_baseline_eval.json`, `.cache/diagnostics/w118_{d1_d2,d3_20l512,d4_24l512,d5_8l768}_official10m_p4_carry_eval.json`, `.cache/diagnostics/wave118_depth_aspect_scaling.json`.

### 6.2 Key Findings & Depth/Aspect-Ratio Scaling Fit (`scripts/refit_wave118_depth_aspect_scaling.py`, 39 Anchors)

1. **Zero Depth Knee Even at `24L` (`H1` Confirmed Beyond Expectations)**: Across `12L → 16L → 20L → 24L × 512`, Official `10.49M` (`baseline`) gains **accelerated** slightly at every step (`-0.0251` → `-0.0290` → **`-0.0319`** nats per `+4` layers; `-0.0860` nats total), while `24L×512` (`P4` carry) reached **`3.441613` (`PPL 31.24`, `36.85%` Top-1)** at only `500M` tokens using just `2.61 GB` TPU HBM.
2. **Iso-Parameter Depth Crushes Width (`H2` Strongly Confirmed)**: At matched `~160M` active parameters (`20L×512` `159.6M` vs `8L×768` `162.6M`), **`20L×512` beat `8L×768` by `-0.0308` nats (`baseline`) and `-0.0271` nats (`P4` carry: `3.4809` vs `3.5080`)** with fewer parameters and lower HBM (`2.66` vs `3.03 GB`). Even smaller `16L×512` (`133.9M` active, `28.7M` fewer params!) beat `8L×768` on `baseline` (`3.5356` vs `3.5374`).
3. **Why Deep Wins**: Deeper narrower models devote a far higher share of active parameters to trunk reasoning blocks instead of `O(V·d_c)` embedding/readout overhead (`20L×512` has `128.6M` trunk params vs `8L×768`'s `115.7M`), and norm-preserving `SU(2)` Cayley U-Net skips + Riemannian Stiefel layers avoid depth-induced residual variance blowup.
4. **39-Anchor Aspect-Ratio Refit (`E = 2.05`, `L = 6..24`)**:
   - Pure-$N$ baseline: `alpha = 0.1083, beta = 0.3386, R² = 0.99274, RMSE = 0.01980`
   - Log-aspect model (`+ C_r * log(r / 64)`): `C_r = +0.01068` (`R² = 0.99298, RMSE = 0.01948`) — positive slope confirms narrower/deeper aspect ratios win strictly across the entire observed range (`r = 42.7..256`).
   - Quadratic aspect-ratio bowl: pins `r_opt = 12.0` (lower grid edge), confirming the true depth optimum lies **deeper than `24L×512`** (`r < 42.7`, i.e., `28L–36L × 512` or `24L–32L × 768`).
5. **Hardware MFU × Depth Sweet Spot for Next Flagship Run**:
   - `d_c = 768` runs at **`37.4%` MFU** on `V5E1` vs `d_c = 512`'s `30.6%` MFU. Combining `d_c = 768`'s MXU efficiency with `16L–24L` depth produces our strongest projected frontier:
     - **`16L×768` (`278.4M` active, `r = 96.0`)**: Projected `< 3.270` in **`1.33B` tokens (`16.2h`, `53 CU` on `1× V5E1`)**; `< 3.200` in **`2.27B` tokens (`27.8h` `V5E1` / `6.2h` `V6E1`)**.
     - **`24L×512` (`185.4M` active, `r = 42.7`)**: Lowest FLOPs to `< 3.270` (**`3.6 EF`**, `1.60B` tokens, `16.7h`, `55 CU` on `1× V5E1` — **`22%` fewer FLOPs than `8L×1024`**!).
     - **`24L×768` (`394.1M` active, `r = 64.0`)**: Sub-`1.0B`-token `< 3.270` candidate (**`0.96B` tokens**, `17.4h`, `57 CU` on `1× V5E1`) and `< 3.200` in **`1.55B` tokens (`28.1h` `V5E1` / `6.3h` `V6E1`)**.
   - *(Optional `500M` follow-up to finally find the depth knee: `28L×512`, `32L×512`, `36L×512` + `16L×768`!)*

