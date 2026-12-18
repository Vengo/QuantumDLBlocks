# EXPERIMENT_PLAN_139 — Wave 120: Deep-Narrow Pure-Quantum Flagship (`24L×512 @ 1.60B` Tokens, Lowest-FLOP `< 3.280` Speedrun Attempt)

## 1. Motivation & Provenance (From Certified Waves 115–119)

Wave 115 (`EXPERIMENT_PLAN_134.md`) broke the `< 3.270` FineWeb barrier with `w115_flagship_8l1024_mlp3_1p9b` (`8L×1024 mlp=3.0`, `235.2M` active, `cd=0.20 linear`, `1.90B` tokens, **`4.98 EF`**, `17.24h` on `1× V5E1`) at **`3.262895` Official `10.49M` (`P4` carry)** / `3.299371` (`baseline`).

Since Wave 115, three independent waves uncovered massive free gains in **both schedule and architecture**:
1. **Waves 116–117 (`EXPERIMENT_PLAN_135/136.md`)**: Extending WSD linear cooldown from `cd = 0.20 → 0.65` delivered a free **`-0.020` to `-0.024` nat** gain at zero extra FLOPs, cleanly beating `cosine` (`-0.006`) and `1-sqrt` (`-0.005`).
2. **Wave 118 (`EXPERIMENT_PLAN_137.md`)**: Sweeping `12L → 16L → 20L → 24L × 512` alongside iso-parameter `8L×768` proved that **depth crushes width** in our norm-preserving pure-quantum architecture (`20L×512` beat `8L×768` by `-0.0308` nats baseline / `-0.0271` nats `P4` carry with fewer parameters), with **`24L×512`** (`185.3M` active, `154.3M` trunk, `d_real / L = 42.7`) hitting **`3.441613` Official `10.49M` (`P4` carry)** (`3.474764` baseline, `P4` carry gain **`-0.0332` nats** across `12` terminal global layers!) at only `500M` tokens (`2.61 GB` HBM, `26,253 tok/s`, `0` NaN skips).
3. **Wave 119 (`EXPERIMENT_PLAN_138.md`)**: Pushing to `36L×512` (`d_real / L = 28.4`) lagged `24L×512` at both `200M` (`+0.0069`) and `300M` (`+0.0035`), confirming **`24L×512`** as the exact depth sweet spot at `d_c = 512`.

Wave 120 combines **all three breakthroughs** (`24L×512` + `cd=0.65 linear` + `gate=damped` + `ent=none` + `wy=damped` + `su2_cayley` skips + `P4` continuous carry) in a single-VM **`1.60B`-token** flagship run (**`3.57 EF`** — **`28%` fewer total FLOPs and `15.8%` fewer tokens than Wave 115 `8L×1024 @ 1.90B`**!) targeting **`<= 3.270` Official `10,485,760`-token FineWeb Shard-0 Val CE** (giving comfortable headroom below the `3.280` speedrun bar).

### Hypotheses
1. **H1 (Lowest-FLOP Sub-`3.280` / Sub-`3.270` Pure-Quantum Flagship)**: Under our 39-anchor aspect-ratio scaling fit (`scripts/refit_wave118_depth_aspect_scaling.py`), `24L×512 @ 1.60B` (`3.57 EF`, `185.3M` active) will achieve **`~3.265–3.270` Official `10.49M` (`P4` carry)** — clearing the `< 3.280` leaderboard threshold in **`28%` fewer FLOPs** and with **`21%` fewer active parameters** than Wave 115 `8L×1024 @ 1.90B` (`4.98 EF`, `235.2M` active).
2. **H2 (Long-Horizon Depth Scaling Beyond `500M`)**: Comparing `24L×512` across `500M → 1.0B → 1.60B` tokens will verify whether the `24L×512` depth advantage (`-0.0332` `P4` carry at `500M` from `12` global layers) persists — or widens further (`-0.038` to `-0.045` nats) — at `1.60B` tokens (`D/N = 8.6`).
3. **H3 (Single-VM Reliability & Hardware Efficiency)**: On a single fresh `TPU v5e-1` (or `v6e-1` if available), `24L×512 @ 1.60B` (`mb=4`, `2.61 GB` HBM, `~26.3k tok/s`) will finish cleanly in **`~17.1h` (`~56 CU`)** (`~7h` buffer inside Colab's `24h` VM limit) with `0` NaN skips and `INT8_DELTA == 0.00e+00`.

---

## 2. Exact Wave 120 Flagship Specification vs. Wave 115 Record

| Parameter | Wave 115 Flagship (`8L×1024 mlp=3.0`) | **Wave 120 Flagship (`24L×512 mlp=4.0`)** |
| :--- | :--- | :--- |
| **Run Key** | `w115_flagship_8l1024_mlp3_1p9b` | **`w120_flagship_24l512_1p6b`** |
| **Topology / `d_real / L`** | `8L × 1024` (`H=16`, `mlp=3.0`) / `256.0` | **`24L × 512` (`H=8`, `mlp=4.0`) / `42.7`** |
| **Active / Trunk / Total Params** | `235.2M` / `172.1M` / `282.8M` | **`185.3M` / `154.3M` / `232.6M`** |
| **Terminal Global Layers (`1:1`)** | `4` | **`12`** (`3×` more `P4`-carry global layers) |
| **WSD Cooldown** | `cd = 0.20` linear | **`cd = 0.65` linear** (`Wave 116–117` optimum) |
| **Recipe** | `gate=damped, ent=none, wy=damped, skip=su2_cayley` | `gate=damped, ent=none, wy=damped, skip=su2_cayley` |
| **Batch / LR / Micro-Batch** | `32K→64K→128K` coupled, `muon=0.01`, `mb=2` | `32K→64K→128K` coupled, `muon=0.01`, **`mb=4`** |
| **Target Horizon / Shards** | `1.90B` tokens / `22` shards | **`1.60B` tokens / `20` shards** (zero epoch repeat) |
| **Total Model FLOPs** | `4.98 EF` | **`3.57 EF` (`-28.3%` FLOPs)** |
| **Checkpoints & Milestones** | `save_every=200M`, milestones `1.5/1.65/1.76B` | `save_every=400M`, milestone `1.40B` + final EMA |
| **Est. `V5E1` Wall / CU** | `17.24h` (`56.2 CU`, measured) | **`~17.1h` (`~55.7 CU`, `~3.1h` on `V6E1`)** |
| **Official `10.49M` (`P4` carry)** | `3.262895` (certified) | **`~3.265–3.270` (projected)** |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Wave 120 introduces zero new model/loss/schedule code and reuses all verified frozen constants:
- `src/qdlblocks_jax/wave114_speed_model.py`: `WAVE114_GATE_CH_MAX = 16`, `WAVE114_VALID_GATE_MODES = ("legacy", "damped")`.
- `src/qdlblocks_jax/wave116_schedules.py`: `WAVE116_MAX_COOLDOWN_FRAC = 0.85`, `WAVE116_VALID_DECAY_SHAPES = ("linear", "inv_sqrt", "cosine")`.
- `scripts/refit_wave118_depth_aspect_scaling.py`: `V5E1_DEEP512_MFU_TFLOPS = 197.0 * 0.307`, `P4_CARRY_GAIN_PER_GLOBAL_LAYER = -0.0028`.

---

## 4. Verification Plan

1. **Manifest Dry-Run**: Validate `configs/wave120_flagship_24l512_1p6b.json` via `scripts/colab_multi_accel_dispatcher.py --dry-run`.
2. **TPU Provisioning & Launch**: Probe `V6E1` first (`90s` timeout → `V5E1` fallback) via `scripts/provision_tpu_with_fallback.py` for `tpu_w120_slot1`, launch via `scripts/colab_multi_accel_dispatcher.py --no-auto-stop`, and verify clean compile (`2.61 GB` HBM, `~26.3k tok/s`).
3. **Monitoring, Harvesting, & Immediate TPU Termination**: Track `100M`-interval `Rep64K` trajectory passively, harvest both `1.40B` EMA milestone and final `1.60B` `_ema_final.pt` locally into `.cache/checkpoints/wave120/`, and immediately execute `colab stop -s tpu_w120_slot1` (`colab sessions == 0`).
4. **Local Official `10.49M` Certification & FP32 Loss-Surface Audit (`0 CU`)**: Certify `w120_flagship_24l512_1p6b_ema_final.pt` locally on the `RTX 5060 Ti` on Official `10,485,760`-token FineWeb Shard-0 in **both** `baseline` and `P4` continuous-carry (`carry_kv_wy`) modes (`INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`, run the `scripts/refit_wave118_depth_aspect_scaling.py` update, update Section 6, and sync WebUI via `scripts/sync_waves_to_webui.py`.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/refit_wave118_depth_aspect_scaling.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None needed.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. Auto-harvest `_ema_final.pt` & milestone `.pt` checkpoints directly inside `scripts/colab_multi_accel_dispatcher.py` (`--auto-harvest-ckpt-dir`) followed by automatic `colab stop` once SHA256/size verification succeeds locally.
  2. `scripts/compare_flagship_trajectories.py`: Plots/tabulates matched-token (`100M..1.90B`) and matched-FLOP (`0.5..5.0 EF`) `Rep64K` & Official `10.49M` curves across `8L×1024` (W115), `24L×512` (W120), and future `16L×768` runs.

---

## 6. Certified Wave 120 Results & Forensic Diagnosis (`2026-12-15`)

`w120_flagship_24l512_1p6b` completed all **`1,600,126,976` FineWeb tokens** cleanly on `tpu_w120_slot1` (`V5E1`, `0` NaN skips, `26,354 tok/s`, `3.28 GB` HBM; resumed cleanly from the `1.20B` `.resume.pt` bundle after a host-RAM OOM inside the extra `1.40B` milestone EMA eval, matching pre-resume `1.30B` `Rep64K` to `0.0002` nats). Both `1.40B` EMA and `1.60B` final EMA checkpoints were harvested locally into `.cache/checkpoints/wave120/`, `tpu_w120_slot1` was terminated (`colab sessions == 0`), and both checkpoints were certified locally on Official `10,485,760`-token FineWeb Shard-0 (`INT8_DELTA == 0.00e+00`).

### 6.1 Certified Wave 120 Official `10.49M` Results vs. Wave 115 Flagship

| Checkpoint | Tokens / FLOPs | `Rep64K` EMA | **Off `10.49M` (`baseline`)** | **Off `10.49M` (`carry_kv_only`)** | **Off `10.49M` (`carry_kv_wy`)** | Best Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W120` `24L×512` `1.40B`** | `1.40B` / `3.12 EF` | `3.371834` | `3.369402` (`PPL 29.06`) | **`3.357913`** (`PPL 28.73`, `-0.0115`) | `3.369880` (`+0.0005` WY drift) | `37.61%` |
| **`W120` `24L×512` `1.60B`** | `1.60B` / `3.57 EF` | `3.350332` | **`3.346848`** (`PPL 28.41`) | **`3.339577`** (`PPL 28.21`, `-0.0073`) | — | **`37.82%`** |
| *Ref `W115` `8L×1024 mlp3`* | `1.90B` / `4.98 EF` | `3.304821` | `3.299371` (`PPL 27.10`) | — | **`3.262895`** (`PPL 26.13`, `-0.0365`) | `38.53%` |

*Diagnostic Artifacts*: `.cache/diagnostics/w120_24l512_1p6b_official10m_{baseline,carry_kv_only}_eval.json`, `.cache/diagnostics/w120_24l512_tok1400m_official10m_{baseline,p4_carry,carry_kv_only}_eval.json`, `.cache/diagnostics/wave120_depth_aspect_scaling.json`.

### 6.2 Three Crucial Scientific Discoveries From Wave 120

1. **Smoking Gun — `d_c = 512` Readout & `beta_cap = 64.0` Saturation Past `1.10B` Tokens**:
   - At `500M` (`W118-D4`), `24L×512` finished unsaturated at `beta = 34.41` (`g_r = 3.90`, `Rep64K = 3.4834`).
   - In `W120`, `24L×512` slammed straight into the hard **`beta_cap = 2 * sqrt(2 * 512) = 64.0`** ceiling around `1.10B` tokens (`beta = 63.30 → 63.89 → 63.78` flatlined for the entire final `500M` tokens) while readout gradient norm `g_r` surged to **`5.64`** (`+45%` higher than `W115`'s `4.00`).
   - By contrast, Wave 115 `8L×1024` (`d_ri = 2048`, `beta_cap = 90.51`) stayed completely unsaturated (`beta = 87.02`, `g_r = 4.00`) all the way to `1.90B`, pulling ahead of `24L×512` already at `200M–400M` plateau (`3.784` vs `3.833`) and delivering a massive `-0.200` quench.
2. **Deep-Model `P4` Carry Mode Discovery (`carry_kv_only` Beats `carry_kv_wy` at `24L`)**:
   - On `24L×512 @ 1.40B`, carrying `6` stacked Compact-WY layers (`carry_kv_wy / continuous`: `3.3699`) drifted `+0.0120` nats worse than **`carry_kv_only / continuous` (`3.3579`)**, and `window_capped` RoPE lost `+0.0434` vs `continuous` (`3.3873` vs `3.3439` on the `0.52M` diagnostic).
   - At `1.60B`, `24L×512` only gained `-0.0073` from `carry_kv_only` (`3.3468 → 3.3396`) vs `8L×1024`'s `-0.0365` (`3.2994 → 3.2629`), showing that `d_c = 512` readout saturation also compresses late-horizon `P4` carry gains.
3. **Updated 40-Anchor Scaling Verdict (`scripts/refit_wave118_depth_aspect_scaling.py`, `R² = 0.99262, RMSE = 0.02010`)**:
   - Deep-narrow `d_c = 512` excels at short horizons (`<= 500M`), while **wider deep models (`d_c = 768` with `beta_cap = 78.4` / `37.4%` MFU, or `d_c = 1024` with `beta_cap = 90.5` / `39.5%` MFU)** are required to break `< 3.26` and push toward `< 3.20` cleanly without readout saturation.
   - Top next candidates: **`16L×768`** (`278.4M` active, `d_real/L = 96.0`, projected `< 3.270` in `1.42B` tokens / `17.4h` on `V5E1`) or **`12L×1024 (mlp=3.0)`** (`321M` active, `d_real/L = 171`, `beta_cap = 90.5`, `39.5%` MFU), plus testing raising `beta_cap` (`2.0 → 3.0 * sqrt(2*d_c)`) if we ever revisit `d_c = 512`.

