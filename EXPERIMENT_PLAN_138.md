# EXPERIMENT_PLAN_138 — Wave 119: Ultra-Deep Pure-Quantum Stress Test (`36L×512` & `48L×512` at `500M` Tokens)

## 1. Motivation & Provenance (From Certified Wave 118 Depth Ladder)

Wave 118 (`EXPERIMENT_PLAN_137.md`) swept `12L → 16L → 20L → 24L × 512` (`d_real / L = 85.3 → 42.7`) at `500M` FineWeb tokens alongside an iso-parameter `8L×768` width control (`~160M` active) and made two landmark findings:
1. **No depth knee even at `24L×512`**: Official `10,485,760`-token (`baseline`) gains accelerated slightly across every `+4L` step (`12L: 3.5607 → 16L: 3.5356 [-0.0251] → 20L: 3.5066 [-0.0290] → 24L: 3.4748 [-0.0319]`), while `P4` continuous carry (`carry_kv_wy`) plunged to **`3.441613` (`PPL 31.24`, `36.85%` Top-1)** at `500M` tokens (`-0.0332` `P4` gain from `12` terminal global layers).
2. **Iso-parameter depth crushed width**: `20L×512` (`159.6M` active) beat `8L×768` (`162.6M` active) by `-0.0308` nats (`baseline`) and `-0.0271` nats (`P4` carry), and our 39-anchor aspect-ratio scaling refit (`scripts/refit_wave118_depth_aspect_scaling.py`) pinned the quadratic aspect-ratio optimum at `r_opt = 12.0` (bottom of search grid, well deeper than `24L×512`'s `r = 42.7`).

Wave 119 pushes directly into the ultra-deep regime (`d_real / L = 28.4` and `21.3`) with **`36L×512`** and **`48L×512`** under the exact same unified Wave 118 recipe (`cd=0.65 linear`, `gate=damped`, `wy=damped`, `skip=su2_cayley`, `ent=none`, `muon_lr=0.01`, `500M` tokens) to locate the true depth optimum and stress-test training stability, compile overhead, HBM, and `P4` carry scaling up to `24` terminal global layers.

### Hypotheses
1. **H1 (Locating the True Depth / Aspect-Ratio Knee)**: Pushing `d_real / L` from `42.7` (`24L`) to `28.4` (`36L`) and `21.3` (`48L`) will reveal whether per-layer marginal returns finally bend over (`24L → 36L → 48L`) or whether zero-initialized residual projections + norm-preserving `SU(2)` Cayley U-Net skips + Riemannian Stiefel weights sustain clean optimization and strong gains all the way to `48L`.
2. **H2 (`0` NaN Skips & Well-Conditioned Optimization at `48L`)**: Because every residual output projection (`o_proj`, `w_down`) is zero-initialized and `psi0_highway` / `SU(2)` skips are norm-preserving, both `36L×512` and `48L×512` will train cleanly from Step 0 (`Val CE ≈ 11.02`) with `0` NaN skips at `muon_lr = 0.01` and `< 6 GB` peak TPU HBM (`dots_attn_all` remat).
3. **H3 (Ultra-Deep `P4` Continuous-Carry Scaling)**: With `18` (`36L`) and `24` (`48L`) terminal global attention layers under `1:1` windowing, `P4` continuous carry (`carry_kv_wy`) will push `36L×512` and `48L×512` deep into the `3.3x` regime at only `500M` tokens.

---

## 2. 2-Arm Wave 119 Ultra-Deep Matrix (`500M` Official FineWeb Tokens, Unified Wave 118 Recipe)

Both arms share `seed=1337`, zero-data-peek Step-0 legality, `d_c=512`, `n_heads=8`, `mlp_expansion=4.0`, `rope_base=4096.0`, `window_stages=0.0:128:3:1,0.35:256:3:1,0.70:512:1:1`, `skip_mode=su2_cayley`, `entangler_mode=none`, `wy_mode=damped`, `gate_mode=damped`, `mtp_weight=0.20`, `mtp_decay_mode=linear_cooldown`, `muon_lr=0.01`, `adam_lr=0.0003`, `muon_wd=0.01`, `wsd_cooldown_frac=0.65`, `decay_shape=linear`, `lr_scale_mode=coupled`, `emeans_refresh_tau=0.25`, `base_micro_batch=2` (`36L`) / `1` (`48L`, keeping `V5E1` `16 GB` HLO temporaries HBM-safe while preserving exact `32K→64K→128K` gradient-accumulated batch equivalence), `num_shards=10`, `eval_every_tokens=100M`:

| Arm Key | Arch | `d_real / L` | `N_active` (`trunk`) | Terminal Global Layers (`1:1`) | `GF/tok` | Est. `V5E1` Wall / CU | Safety Checkpoints |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`w119_u1_36l512_cd65_500m`** | **`36L×512`** | `28.4` | `262.6M` (`231.4M`) | `18` | `3.32` | `~8.2h` (`~27 CU`) | Final `_ema_final.pt` |
| **`w119_u2_48l512_cd65_500m`** | **`48L×512`** | `21.3` | `339.7M` (`308.6M`) | `24` | `4.40` | `~10.9h` (`~36 CU`) | Mid-run resume at `250M` + final `_ema_final.pt` |

- Combined single-VM `V5E1` runtime: `~19.1h` (`~62 CU`), fitting cleanly inside one `24h` Colab session with `~4.9h` margin.

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Wave 119 introduces zero new model/loss/schedule code and reuses all verified frozen constants:
- `src/qdlblocks_jax/wave114_speed_model.py`: `WAVE114_GATE_CH_MAX = 16`, `WAVE114_VALID_GATE_MODES = ("legacy", "damped")`.
- `src/qdlblocks_jax/wave116_schedules.py`: `WAVE116_MAX_COOLDOWN_FRAC = 0.85`, `WAVE116_VALID_DECAY_SHAPES = ("linear", "inv_sqrt", "cosine")`.
- `src/qdlblocks_jax/wave109_pallas_kernels.py`: `resolve_wave109_window_schedule` (`3:1` → `1:1` global layers cleanly scales to `36L` and `48L`).

---

## 4. Verification Plan

1. **Local Init & Manifest Verification**: Verify `init_wave114_jax_params`, `partition_wave114_jax_params`, `build_wave114_jax_train_state`, and parameter counts for `36L×512` and `48L×512`, plus `--dry-run` of `configs/wave119_ultradeep_slot1.json`.
2. **TPU Provisioning & Incremental Harvesting**: Probe `V6E1` first (`90s` timeout) → `V5E1` fallback via `scripts/provision_tpu_with_fallback.py`, launch via `scripts/colab_multi_accel_dispatcher.py --no-auto-stop`, harvest `U1` (`36L×512`) immediately upon completion (~`8.2h`) while `U2` (`48L×512`) trains, then harvest `U2` and immediately terminate `tpu_w119_slot1` (`colab sessions == 0`).
3. **Local Official `10.49M` Certification (`0 CU`)**: Certify both `36L×512` and `48L×512` locally on the `RTX 5060 Ti` (`baseline` + `P4` `carry_kv_wy`, `INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`.
4. **41-Anchor Aspect-Ratio Refit & WebUI Sync**: Extend `scripts/refit_wave118_depth_aspect_scaling.py` with `36L` and `48L` anchors to lock the empirical `r_opt`, update Section 6, and sync WebUI via `scripts/sync_waves_to_webui.py`.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/refit_wave118_depth_aspect_scaling.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None needed.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. Add an `--auto-harvest-ckpt-dir <local_dir>` hook directly into `scripts/colab_multi_accel_dispatcher.py` so every completed arm's `_ema_final.pt` is automatically pulled locally as soon as the arm finishes (removing the need for manual mid-wave `colab download` timers!).

---

## 6. Wave 119 Early-Stop Verdict: Depth Knee Located (`2026-12-14`)

`w119_u1_36l512_cd65_500m` (`36L×512`, `mb=2`, `3.60 GB` HBM, `21.1k–21.7k tok/s`, `0` NaN skips) trained cleanly past `320.6M` tokens before being intentionally stopped early (and `48L×512` cancelled) after confirming that **`36L×512` lagged `24L×512` at both `200M` and `300M` tokens**:

| Milestone | `24L×512` (`W118-D4`) | `36L×512` (`W119-U1`) | Delta (`36L - 24L`) |
| :--- | :---: | :---: | :---: |
| `100M` `Rep64K` | `4.0658` | `4.0645` | `-0.0013` |
| `200M` `Rep64K` | **`3.8497`** | `3.8566` | **`+0.0069` (worse)** |
| `300M` `Rep64K` | **`3.6961`** | `3.6996` | **`+0.0035` (worse)** |

**Verdict**:
- After monotonic, accelerating gains across `12L → 16L → 20L → 24L` (`-0.025` to `-0.032` nats per `+4L`), jumping to `36L×512` (`d_real / L = 28.4`, `+77M` params, `1.48×` FLOPs) **reversed sign** at `200M–300M` tokens (`muon_lr=0.01`, `500M` horizon).
- This cleanly locates the practical depth optimum at `d_c = 512` right around **`24L` (`d_real / L ≈ 42.7`)** and saves `~13.3h` (`~43 CU`) by stopping `36L`/`48L` early and pivoting compute directly to a long **`24L×512`** (or deep `d_c=768`) flagship run. `tpu_w119_slot1` was terminated immediately (`colab sessions == 0`).

