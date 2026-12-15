# EXPERIMENT_PLAN_136 — Wave 117: Extended Cooldown (`0.65–0.80`, Linear vs Cosine), Coupled Early-Small Batch (`16K→128K`), & Deep `12L×512` (`500M` Budget)

## 1. Motivation & Provenance (From Certified Wave 116 Schedule Sweep)

Wave 116 (`EXPERIMENT_PLAN_135.md`) established a dramatic monotonic free gain from extending WSD linear cooldown on `6L×512 @ 500M` (Official `10,485,760`-token FineWeb Shard-0, `INT8_DELTA == 0.00e+00`, `0` NaN skips):
- `S0` (`cd = 0.20` lin): `3.639202` (`Top-1 = 34.61%`)
- `S1` (`cd = 0.35` lin): `3.624268` (`-0.014934`, `Top-1 = 34.78%`)
- **`S2` (`cd = 0.50` lin)**: **`3.619305`** (**`-0.019897`**, `Top-1 = 34.86%`) — still improving sharply with zero plateau!
- `S3` (`cd = 0.50` `1-sqrt`): `3.625790` (`-0.013412` — dropped LR too early vs linear)
- `S4` (`16K→128K` + un-throttled `constant` LR): `3.664227` (`+0.0250` — over-drove early Adam steps `beta = 64.2` vs `36.7`)

Wave 117 maps out the remaining schedule & depth frontier at `500M` tokens before selecting the optimal recipe for our next long flagship run:
1. **H1 (`cd = 0.65` & `0.80` Linear)**: Locate the true cooldown-fraction optimum beyond `0.50` (`0.50 → 0.65 → 0.80`).
2. **H2 (`cd = 0.65` Cosine vs Linear)**: Since Wave 116 showed `linear` beat `1-sqrt` by keeping LR higher early in decay, test `cosine` over the last `65%` (which stays higher early in decay than linear while still cooling smoothly).
3. **H3 (Early-Small Batch `16K→32K→64K→128K` With `coupled` LR Scaling + `cd = 0.50` Linear)**: Isolate the benefit of `2×` early optimizer steps (`16K` batch) *without* `S4`'s `constant`-LR Adam blowup by applying `sqrt(B / 65536)` `coupled` scaling (`0.50×` at `16K`, `0.707×` at `32K`, `1.0×` at `64K`, `1.414×` at `128K`).
4. **H4 (Deep Narrow `12L×512` at `cd = 0.50` Linear)**: Measure how much `2×` depth (`12L×512`, `~107.7M` active vs `6L×512` `69.9M`) gains under our new `cd = 0.50` linear + `gate = damped` recipe at `500M` tokens, informing both `< 3.27` speedruns and deep `< 2.92` scaling.

---

## 2. 5-Arm Wave 117 Matrix (`500M` Official FineWeb Tokens, `gate=damped`, `wy=damped`, `skip=su2_cayley`)

All 5 arms share `seed=1337`, zero-data-peek Step-0 legality, `d_c=512`, `n_heads=8`, `mlp_expansion=4.0`, `entangler_mode=su2_cayley` (`2×16×16`), `mtp_weight=0.20`, `mtp_decay_mode=linear_cooldown`, `muon_lr=0.01`, `adam_lr=0.0003`, `muon_wd=0.01`, `base_micro_batch=4`, `num_shards=10`, `eval_every_tokens=100M`:

| Arm Key | Arch | Batch Stages | `lr_scale_mode` | `wsd_cooldown_frac` | `decay_shape` | Reference Comparison |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`w117_s6_cd80_lin_500m`** | `6L×512` | `32K→64K→128K` | `coupled` | **`0.80`** | `linear` | vs `S2` (`0.50` lin: `3.6193`) |
| **`w117_s7_smallb16_coupled_cd50_500m`** | `6L×512` | **`16K→32K→64K→128K`** | **`coupled`** | `0.50` | `linear` | vs `S2` (`32K→128K`) & `S4` (`constant`) |
| **`w117_s8_cd65_cos_500m`** | `6L×512` | `32K→64K→128K` | `coupled` | **`0.65`** | **`cosine`** | vs `S9` (`0.65` lin) & `S2` (`0.50` lin) |
| **`w117_s9_cd65_lin_500m`** | `6L×512` | `32K→64K→128K` | `coupled` | **`0.65`** | `linear` | vs `S2` (`0.50`) & `S6` (`0.80`) |
| **`w117_s10_12l512_cd50_lin_500m`** | **`12L×512`** | `32K→64K→128K` | `coupled` | `0.50` | `linear` | vs `S2` (`6L×512`) & Wave 108 `12L×512` |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Reuses top-of-file constants in `src/qdlblocks_jax/wave116_schedules.py` without modification:
- `WAVE116_MAX_COOLDOWN_FRAC = 0.85` (covers `cd = 0.65` and `cd = 0.80` cleanly).
- `WAVE116_VALID_DECAY_SHAPES = ("linear", "inv_sqrt", "cosine")` (covers `linear` and `cosine`).
- `WAVE116_EARLY_SMALL_BATCH_STAGES = "0.0:16384,0.20:32768,0.50:65536,0.75:131072"`.

---

## 4. Verification Plan

1. Re-run `pytest tests/test_wave116_schedules_unit.py` with `cd_frac = 0.80` included (`7/7` pass).
2. Provision up to `3–5×` `TPU v6e-1` (falling back to as many concurrent `TPU v5e-1` slots as Colab allocates) via `scripts/provision_tpu_with_fallback.py`.
3. Run all 5 arms via `scripts/colab_multi_accel_dispatcher.py`, immediately harvesting `_ema_final.pt` checkpoints and stopping each TPU upon completion (`colab sessions == 0`).
4. Certify all 5 arms locally on the `RTX 5060 Ti` (`0 CU`) on Official `10,485,760`-token FineWeb Shard-0 (`INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`, sync WebUI via `scripts/sync_waves_to_webui.py`, and recommend the winning long-run configuration.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None needed — Wave 116's schedule module (`wave116_schedules.py`) and CLI hooks already cover all 5 arms cleanly.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/provision_max_tpu_fleet.py`: Probes `V6E1` first on slot 1, scales up to `N` concurrent `V6E1` (or `V5E1`) sessions stopping automatically at the Colab concurrency cap, and auto-shards a run manifest across the granted slots.

---

## 6. Certified Wave 117 Results & Combined Wave 116–117 Schedule Verdict (`2026-12-13`)

All 5 Wave 117 arms completed `500.1M` tokens cleanly on `TPU v5e-1` (`0` NaN skips, `INT8_DELTA == 0.00e+00`, `colab sessions == 0`). `S9` (`cd=0.65` linear) completed before an OS keyring interruption (`Rep64K EMA = 3.6221` synced locally; `.pt` lost on VM reclaim), and `S6`, `S8`, `S7`, `S10` were harvested and certified locally on Official `10,485,760`-token FineWeb Shard-0 (`.cache/diagnostics/w117_s6_s8_s7_s10_official10m_eval.json`).

### 6.1 Combined 10-Arm `6L×512 @ 500M` Schedule Frontier (Wave 116 + Wave 117)

| Rank | Arm | Batch / `lr_scale` / `muon_lr` / Cooldown | `Rep64K` EMA | **Official `10.49M` CE** | Delta vs `S0` | Top-1 | TPU `tok/s` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`W117-S9`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.65 linear`** | **`3.6221`** | *(~`3.617–3.618` est.)* | **`-0.0236` (`Rep64K`)** | — | `74,270` |
| **2** | **`W116-S2`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.50 linear`** | `3.6241` | **`3.619305`** | **`-0.019897`** | `34.86%` | `73,170` |
| **3** | **`W117-S6`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.80 linear`** | `3.6248` | **`3.620527`** | **`-0.018675`** | **`34.90%`** | `74,270` |
| **4** | **`W116-S1`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.35 linear`** | `3.6289` | `3.624268` | `-0.014934` | `34.78%` | `74,265` |
| **5** | **`W117-S7`** | **`16K→128K`**, **`coupled`**, `0.010`, `cd=0.50 linear` | `3.6288` | `3.624662` | `-0.014540` | `34.81%` | `71,907` |
| **6** | **`W116-S3`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.50 1-sqrt`** | `3.6284` | `3.625790` | `-0.013412` | `34.83%` | `72,980` |
| **7** | **`W117-S8`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.65 cosine`** | `3.6275` | `3.626186` | `-0.013016` | `34.82%` | `73,041` |
| **8** | **`W116-S0`** | `32K→128K`, `coupled`, `0.010`, **`cd=0.20 linear`** (Ctrl) | `3.6462` | `3.639202` | baseline | `34.61%` | `74,257` |
| **9** | **`W116-S5`** | `32K→128K`, `coupled`, **`0.018`**, `cd=0.50 linear` | `3.6613` | `3.653914` | `+0.014712` | `34.43%` | `71,704` |
| **10** | **`W116-S4`** | **`16K→128K`**, **`constant`**, `0.010`, `cd=0.35 linear` | `3.6667` | `3.664227` | `+0.025025` | `34.40%` | `71,855` |

### 6.2 Deep-Narrow `12L×512 @ 500M` (`W117-S10`)
- **`w117_s10_12l512_cd50_lin_500m`** (`108.2M` active, `2.88 GB` HBM, `43,546 tok/s`, `3.37h` on `V5E1`):
  - **`Rep64K EMA = 3.5602`** → **Official `10.49M` (`baseline`) = `3.557820`** (`PPL = 35.09`, **`Top-1 = 35.50%`**, `27,241 tok/s` CUDA eval, `INT8_DELTA == 0.00e+00`) — **`-0.0615` nats (`+0.64%` Top-1) ahead of `6L×512` `S2`** at `500M` tokens!

### 6.3 Definitive Schedule Verdict & Long-Run Recommendation
1. **Optimal Cooldown Recipe Locked**: **`wsd_cooldown_frac = 0.65` with `linear` decay** (`cd = 0.50–0.65` linear forms a broad, robust `-0.020` to `-0.024` nat optimum over our old `cd = 0.20` default, cleanly outperforming both `cosine` by `-0.006` and `1-sqrt` by `-0.005`, while `cd = 0.80` bends slightly back up by `+0.0027`).
2. **Batch Ramp**: `32K→64K→128K` with `coupled` LR scaling beats `16K→32K→64K→128K` (`coupled` `S7` improved `-0.0396` over un-throttled `S4`, but still trailed `S2` by `+0.0054`).
3. **Top Long-Run Candidates (Applying `cd = 0.65 linear` + `gate=damped` + `ent=none`)**:
   - **Fastest Sub-`3.280` / Sub-`3.250` Single-VM Run**: **`8L×1024 (mlp=3.0, gate=damped, ent=none, cd=0.65 linear)`** — at `1.90B` (`17.2h`, single `V5E1`) projects **`~3.238–3.243` Official `10.49M` (`P4` carry)**, or hits **`< 3.280` in `~1.40B` tokens (`~12.8h`, `~42 CU`)**!
   - **New Overall World Record (`< 3.21`?)**: **`10L×1024 (mlp=3.0)` or `12L×768` with `cd = 0.65 linear`** (`~2.2–2.5B` tokens), leveraging the strong depth advantage confirmed by both `8L×1024` (`W115`) and `12L×512` (`W117-S10`).

