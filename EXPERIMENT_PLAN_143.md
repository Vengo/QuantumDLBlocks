# EXPERIMENT_PLAN_143 — Wave 124: Paired `B2` Real-Bottleneck Attention + Real Contractive Compact-WY + `6144r` Real Stiefel MLP (`500M` TPU Ablation on `8L × 1024`)

## 1. Motivation, Wave 123 Evidence, & Pre-Flight Audit

Wave 123 ([EXPERIMENT_PLAN_142.md](EXPERIMENT_PLAN_142.md)) certified two large, orthogonal pure-quantum gains on Official `10,485,760`-token FineWeb Shard-0 (`8L × 1024`, `500M`, `cd=0.65 linear`, `INT8_DELTA == 0.00e+00`):
1. **`A2` (`O(2 d_c)` Real Stiefel MLP `6144r`, iso-FLOP vs `A0`)**: **`3.385343`** vs `A0`'s `3.424801` (**`-0.039458` nats = `-39.5` mnats**, `PPL 29.53`, `Top-1 37.26%`) at identical model FLOPs (`2.466 GFLOPs/tok`) and `30,715 tok/s`. Because `A0 - A2 = 0.0395 > 0.030`, our pre-agreed Wave 124 decision rule selects **`mlp_real_dim = 6144`**.
2. **`A3` (`BigramPhaseLift 262K×256 + 8×VE`, `+0.8%` FLOPs)**: **`3.401515`** vs `A0`'s `3.424801` (**`-0.023286` nats = `-23.3` mnats**, `PPL 30.01`, `Top-1 37.14%`), holding full margin through cooldown (`0.65 linear`). Because `A0 - A3 = 0.0233 >= 0.010`, our decision rule carries **`BigramPhaseLift 262K×256 + 8×VE`** into Wave 124 flagship **`W124-B2-Full`**.
3. **Stage Profiler Bottleneck Confirmation (`w123_a1_5bucket_profile.json`)**:
   - Exact `B = 32K → 64K` `1/B` step-time delta isolated optimizer (`Muon Polar Express + Riemannian NS-2 + AdamW`) at **`94.9 ms/step`** = `5.3%` at `B=64K` / `2.5%` at `B=128K` (not the bottleneck).
   - At `T=2048` (`1:1`, `4` WY layers), **`1_attn_qkv_o_pallas` (`41.9%`)** + **`4_wy_skips_gates_other` (`32.9%`, jumping from `19.3%` at `T=1024 / 3:1`)** own **`74.8%`** of forward time—matching local 3090 CUDA profiling.

### Pre-Flight Optimizer, Gram-Shape, & Lane-Packing Audit (Verified)
- **Short-Side `1024 × 1024` Gram Path (`B2` Real `QKV/O`)**:
  - `qkv_proj_real` has shape `(3, 1024, 2048)` (`8` layers × `3` = `24` batched `(1024, 2048)` matrices in `real_muon`); `_polar_express_real_jax` sees `m = 1024 < n = 2048` and forms `1024 × 1024` Gram (`10.74 GFLOPs/matrix`, `2.4×` cheaper than complex `1024c × 1024c`).
  - `out_proj_real` has shape `(2048, 1024)` (`8` batched matrices in `real_muon`); `_polar_express_real_jax` auto-transposes tall `m = 2048 > n = 1024` → `1024 × 1024` Gram (`10.74 GFLOPs/matrix`), with Muon spectral scale `sqrt(2048/1024) = sqrt(2)`.
- **Consistent Real Riemannian Tangent Projection + Momentum Transport (`real_unitary`)**:
  - `mlp.stiefel_up_real` `(6144, 2048)`, `compact_wy_real.proj_k_real` `(2048, 2048)`, and `ve_proj_real` `(1024, 2048)` all route to `r_groups[("unitary", shp)]` in `_apply_w109_riemannian_muon_updates` (`wave109_optax_muon.py:476-487`), with auto-flip to tall (`min(m, n)` Gram), real tangent projection `_project_real_tangent_jax`, Polar Express tangent step, `NS-2` polar retraction (`fp32` accum), and momentum vector transport onto the new tangent space.
  - EMA export (`retract_wave124_real_stiefel_ema`) projects all 3 `real_unitary` leaf types cleanly onto the real Stiefel manifold.
- **Zero Pallas Lane Waste (`wave109_pallas_flash_born_attention`)**:
  - `H = 8` complex heads @ `d_c_h = 64` pack `(re=64, im=64)` along the full `d2 = 128`-lane minor axis (`[bm, 128] @ [128, bn]`) inside frozen `wave109_pallas_kernels.py` with zero `64 → 128` padding waste.

### Hypotheses
1. **H1 (`W124-B2-NoSparse` vs `A2` — Exact 1-Variable Isolation of `B2` Attention + Real Compact-WY)**: Replacing complex `1024c` attention (`16` heads) + complex Compact-WY with `B2` (`2048→1024` real `QKV`, `1024→2048` real `O`, `H = 8` complex heads @ `d_c_h = 64`, real contractive Compact-WY `I - Y T Y^T`) cuts model FLOPs by `~17%` (`~2.466 → ~2.05 GFLOPs/tok`) and increases steady throughput by `>= +12–18%` (`>= 34.5k–36.5k tok/s` on `V5E1`), while staying within `<= +0.010` nats of `A2` (`3.385343`) on Official `10.49M` (`carry_kv_wy` and `baseline`)—winning decisively on iso-FLOP and iso-wall-clock, with equal or better `carry_kv_wy` retention.
2. **H2 (`W124-B2-Full` vs `W124-B2-NoSparse` — Exact `A3` Additivity)**: Adding `BigramPhaseLift 262K×256 + 8×VE` to `B2 + 6144r` preserves `>= -0.015` to `-0.023` nats on Official `10.49M` (`target ~3.36–3.37` at `500M` in `< 4.2h` on `V5E1`) at `<= 2%` throughput overhead and `INT8_DELTA == 0.00e+00`.
3. **H3 (Fixed `(lv, g_norm)` Fwd+Bwd Stage Profiler Verification)**: On `W124-B2-Full`, real `Compact-WY` + `B2` real-bottleneck attention materially reduce the `T=2048` `Attn` and `WY` shares compared to Wave 123 (`41.9%` + `32.9%` forward share), with zero XLA DCE (`full_fb_us >= analytical_flops / 197 TF`).

---

## 2. Paired Wave 124 `500M` Ablation Matrix (`8L × 1024`, `cd=0.65 linear`, `10` Shards)

| Order | Arm | Run Key | `attn_real_dim` (`H_c × d_c_h`) | `wy_kind` | `mlp_real_dim` | `BigramPhaseLift` | `VE Banks` | Role |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`W124-B2-Full`** | `w124_b2_full_8l1024_6144r_bigram_500m` | `1024` (`8 × 64c`) | `real_damped` | **`6144`** | **`262,144 × 256`** | **`8`** | Flagship combined (`B2 + A2 + A3`) |
| **2** | **`W124-B2-NoSparse`** | `w124_b2_nosparse_8l1024_6144r_500m` | `1024` (`8 × 64c`) | `real_damped` | **`6144`** | `0` | `4` | Exact 1-var isolation vs `A2` (`3.385343`) & `A3` additivity vs Arm 1 |

Both arms share: `8L × 1024`, `skip=su2_cayley`, `ent=none`, `gate=damped`, `cd=0.65 linear`, `mb=2`, `10` shards (`1.0B` corpus → `0.765` passes, `stream_overlap_detected == False`), `eval_every=100M`, `save_every=500M`, `0` forbidden ops.

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Defined at top of `src/qdlblocks_jax/wave124_real_attn_b2.py` (and mirrored in `src/qdlblocks/models/wave124_cuda_quantum_gpt.py`):
- `WAVE124_VALID_ATTN_KINDS = ("b2_real_bottleneck",)`
- `WAVE124_VALID_WY_KINDS = ("real_damped", "none")`
- `WAVE124_DEFAULT_ATTN_REAL_DIM = 1024`, `WAVE124_DEFAULT_ATTN_COMPLEX_HEADS = 8` (`d_c_h = 64`, packed `d2 = 128`)
- `WAVE124_DEFAULT_MLP_REAL_DIM = 3072` (overridden to `6144` via `--mlp-real-dim 6144` for Wave 124)
- `WAVE124_REAL_WY_HEAD_DIM = 64`, `WAVE124_REAL_WY_BETA_MAX = 1.90` (guarantees strict non-expansiveness `||H_t||_2 <= 1` for real rank-1 Householder `I - beta_t v_t v_t^T`), `WAVE124_REAL_WY_CHUNK = 16`
- Fixed fwd+bwd profiler constants in `scripts/profile_wave124_b2_stages.py`: `W124_PROF_WARMUP_STEPS = 2`, `W124_PROF_TIMED_STEPS = 5`

---

## 4. Verification & Execution Plan

1. **Unit, Parity, & AST Verification**: `pytest -q tests/test_wave124_real_attn_b2.py`, `ast_signature_and_length_linter.py` (`PASS`), `verify_agent_compliance.py` (`G1/G3/G4` `0` violations), and `colab_multi_accel_dispatcher.py --dry-run` on `configs/wave124_b2_paired_500m.json`.
2. **TPU Provisioning (`V6E1` probe → `V5E1` fallback)**: Provision `tpu_w124_slot1` via `scripts/provision_tpu_with_fallback.py`.
3. **Pre-Flight 1–2 Min Fixed `(lv, g_norm)` Fwd+Bwd Profiler**: Run `scripts/profile_wave124_b2_stages.py` on `W124-B2-Full` (`mb=2`, `T=1024,2048`, `B=32K,64K`) and harvest `.cache/diagnostics/w124_b2_full_fwd_bwd_profile.json` to verify exact fwd+bwd shares of `Attn`, `MLP`, `Readout`, `Real-WY`, and `Optimizer` before/alongside dispatch.
4. **Paired Wave 124 Dispatch (`W124-B2-Full` → `W124-B2-NoSparse`)**: Run via `scripts/colab_multi_accel_dispatcher.py --no-auto-stop`. While TPU runs, build & unit-test the PyTorch CUDA certifier (`src/qdlblocks/models/wave124_cuda_quantum_gpt.py`, `scripts/eval_wave124_cuda.py`) locally on CPU/GPU.
5. **Immediate Harvest, Zero-Idle TPU Stop, & Local Official `10.49M` Certification (`0 CU`)**: Download both `ema_final.pt` checkpoints, immediately run `colab stop -s tpu_w124_slot1` (`colab sessions == 0`), certify both arms on RTX 5060 Ti Official `10.49M` (`carry_kv_wy` + `baseline`, `INT8_DELTA == 0.00e+00`), update Section 6, and sync WebUI.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave124_ablations.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts Added**:
  - `scripts/profile_wave124_b2_stages.py`: Zero-DCE `(lv, g_norm)` rematted fwd+bwd 6-bucket stage profiler isolating `1_attn_b2_qkv_o_pallas`, `2_mlp_stiefel_6144r`, `3_readout_a2s2`, `4a_real_wy_isolated`, `4b_skips_gates_other`, and `5_optimizer_muon_ns2_adam`.
  - `src/qdlblocks/models/wave124_cuda_quantum_gpt.py` & `scripts/eval_wave124_cuda.py`: Local RTX 5060 Ti Official `10.49M` (`baseline` + `carry_kv_wy` + `INT8`) certifier for Wave 124 `B2` checkpoints.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/tpu_preflight_profile_and_launch.py`: One-command wrapper that provisions TPU (`V6E1 → V5E1`), runs a configured pre-flight profiler JSON check, validates roofline sanity (`fb_us >= flops / peak_tf`), and launches `colab_multi_accel_dispatcher.py`.

---

## 6. Results & Verdict *(Certified 2026-12-19)*

Both paired Wave 124 `B2` arms completed cleanly on `tpu_w124_slot1` (`V5E1`, `500.07M` tokens, `8,279` steps, `0` NaN skips, `0.765` clean corpus passes, `stream_overlap_detected = False`) in `8h25m`, followed immediately by checkpoint download, TPU termination (`colab sessions == 0`, zero idle burn), and local RTX 5060 Ti Official `10,485,760`-token FineWeb Shard-0 certification in BOTH `carry_kv_wy / continuous` and `baseline` modes (`training_shards_read = 0`, `INT8_DELTA == 0.00e+00`).

*(Pre-flight engineering note: our 10-minute startup health check caught a `tril` vs `triu` intra-chunk causality bug in `real_contractive_compact_wy_jax` at Step 500; we immediately aborted, fixed both JAX & PyTorch implementations to upper-mask `vp` and `tvp` (`b <= a <= t`), proved exact `< 1e-5` brute-force sequential Householder equivalence and `0.0` future-perturbation leakage in `tests/test_wave124_real_attn_b2.py`, wiped the poisoned run, and relaunched cleanly.)*

### Certified Official `10.49M` FineWeb Shard-0 & TPU Throughput Comparison (Wave 124 vs Wave 123)

| Run (`8L × 1024`, `500M`, `cd=0.65`) | `Rep64K` (TPU EMA) | `Rep64K` (CUDA) | **Off10M `baseline`** | **Off10M `carry_kv_wy`** | **`Δ_carry`** | `Δ vs A0` (`P4`) | `Δ vs A2` (`P4`) | `PPL` / `Top-1` (`P4`) | `V5E1 tok/s` (`wall`) | `GFLOPs/tok` | `CUDA Eval` (`P4` / `base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W124-B2-Full`** (`B2+6144r+Bi+8VE`) | **`3.4077`** | **`3.4110`** | **`3.409668`** | **`3.374979`** | **`-0.0347`** | **`-0.0498`** | **`-0.0104`** | **`29.22` / `37.49%`** | **`35,596`** (`4.17h`) | **`2.107`** (`-14.5%`) | **`13,958`** / **`27,636`** |
| **`W124-B2-NoSparse`** (`B2+6144r+4VE`) | `3.4288` | `3.4328` | `3.429468` | `3.394110` | **`-0.0354`** | `-0.0307` | `+0.0088` | `29.79` / `37.21%` | `35,380` (`4.19h`) | `2.088` (`-15.3%`) | `13,986` / `27,731` |
| `W123-A2` (`6144r`, complex attn/WY) | `3.4253` | `3.4288` | — | `3.385343` | — | `-0.0395` | `0.0000` | `29.53` / `37.26%` | `30,715` (`4.69h`) | `2.466` (`1.00×`) | `8,253` / — |
| `W123-A3` (complex + `Bigram + 8VE`) | `3.4439` | `3.4471` | — | `3.401515` | — | `-0.0233` | `+0.0162` | `30.01` / `37.14%` | `30,989` (`4.62h`) | `2.485` (`1.01×`) | `8,215` / — |
| `W123-A0` (complex control) | `3.4581` | `3.4616` | — | `3.424801` | — | `0.0000` | `+0.0395` | `30.72` / `36.86%` | `31,483` (`4.52h`) | `2.466` (`1.00×`) | `8,232` / — |
| `W123-A1` (`3072r`, iso-param) | `3.4723` | `3.4756` | — | `3.437239` | — | `+0.0124` | `+0.0519` | `31.10` / `36.71%` | `35,412` (`4.02h`) | `1.862` (`0.76×`) | `8,578` / — |

### Pre-Flight Zero-DCE `(lv, g_norm)` Fwd+Bwd 6-Bucket Stage Profile (`W124-B2-Full`, `mb = 2`, `V5E1`)

| Config | `tok/s` | `GFLOPs/tok` | `Peak HBM` | `fb` / `step` (`µs/tok`) | `1_attn_b2` | `2_mlp_6144r` | `3_readout` | `4a_real_wy` | `4b_other/remat` | `5_opt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=1024, B=32K` (`3:1`) | `33,742` | `2.058` | `4.49 GB` | `24.34` / `29.64` | `4.77` (`16.1%`) | `7.37` (`24.9%`) | `1.62` (`5.5%`) | `4.80` (`16.2%`) | `5.78` (`19.5%`) | `5.29` (`17.9%`) |
| `T=1024, B=64K` (`3:1`) | `36,510` | `2.058` | `4.49 GB` | `24.26` / `27.39` | `4.81` (`17.6%`) | `7.37` (`26.9%`) | `1.63` (`6.0%`) | `4.83` (`17.6%`) | `5.63` (`20.6%`) | `3.13` (`11.4%`) |
| `T=2048, B=32K` (`1:1`) | `31,995` | `2.107` | `4.58 GB` | `26.80` / `31.26` | `5.67` (`18.1%`) | `7.46` (`23.9%`) | `1.48` (`4.8%`) | `6.99` (`22.4%`) | `5.21` (`16.7%`) | `4.45` (`14.2%`) |
| `T=2048, B=64K` (`1:1`) | `34,442` | `2.107` | `4.58 GB` | `26.72` / `29.03` | `5.68` (`19.6%`) | `7.46` (`25.7%`) | `1.48` (`5.1%`) | `6.97` (`24.0%`) | `5.12` (`17.6%`) | `2.31` (`8.0%`) |

### Hypothesis Verdicts
1. **H1 (`W124-B2-NoSparse` vs `A2` — 1-Variable Isolation of `B2` Attn + Real WY) — CONFIRMED**: Cut model FLOPs **`-15.3%`** (`2.466 → 2.088 GFLOPs/tok`), increased `V5E1` steady speed **`+15.2%`** (`30,715 → 35,380 tok/s`, `-30m` wall-clock on `500M`), and boosted local CUDA `P4` eval speed **`+69.5%`** (`8,253 → 13,986 tok/s`, VRAM `6.07 → 4.07 GB`) for only **`+0.0088` nats** (`< +0.010` target) with full **`-0.0354` nats** `baseline → carry_kv_wy` retention (zero WY drift).
2. **H2 (`W124-B2-Full` vs `W124-B2-NoSparse` — Exact `A3` Additivity) — CONFIRMED**: `BigramPhaseLift 262K×256 + 8×VE` delivered **`-0.0191` nats** on Official `10.49M` `carry_kv_wy` (`-0.0198` on `baseline`, `-0.0211` on `Rep64K`) at **zero TPU wall-clock cost** (`4.17h` vs `4.19h`) and **`INT8_DELTA == 0.00e+00`**, pushing `W124-B2-Full` to **`3.374979` Official `10.49M`** (**`-49.8` mnats vs `A0`** and **`-10.4` mnats vs `A2`** at **`+15.9%` higher throughput**!).
3. **H3 (Zero-DCE Fwd+Bwd Stage Profiler) — CONFIRMED**: `1_attn_b2` dropped to `17.6–19.6%` of total fwd+bwd step time (making `2_mlp_6144r` the #1 compute block at `25.7–26.9%`), `full_fb = 26.72 µs/tok` verified roofline-clean (`>= 10.70 µs/tok`), and `4a_real_wy` (`6.97 µs/tok = 24.0%` at `T=2048` due to `T/16 = 128`-chunk `associative_scan` depth) is clearly exposed as the top remaining kernel target (`c_sz = 32` or `d_wy_h = 32`) for Wave 125.

### Artifacts & `< 3.28` Speedrun Projection
- Checkpoints: `.cache/checkpoints/wave124/w124_b2_{full,nosparse}_*_ema_final.pt`
- Diagnostics: `.cache/diagnostics/w124_b2_full_fwd_bwd_profile.json`, `.cache/diagnostics/wave124_both_official_p4.json`, `.cache/diagnostics/wave124_both_official_baseline.json`
- **Next-Step `< 3.28` Flagship Projection**: From `3.3750` at `500M` (`4.17h`, `1.05 EF`) using the calibrated `8L × 1024` clean-stream token slope (`~0.147 nats / e-fold`), `W124-B2-Full` projects to **`~3.275` Official `10.49M` at `~1.00B` tokens (`~7.7–7.9h`, `~2.11 EF` on one `V5E1`)** and **`~3.260–3.265` at `1.10B` (`~8.5h`, `~2.32 EF`)** — cutting `< 3.28` wall-clock nearly in half vs Wave 121 (`14.0h`, `3.93 EF`)!
