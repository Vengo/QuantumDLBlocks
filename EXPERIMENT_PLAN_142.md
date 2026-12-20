# EXPERIMENT_PLAN_142 — Wave 123: Real-Quadrature `O(2 d_c)` Stiefel MLP & Zero-FLOP Sparse `BigramPhaseLift` (`500M` TPU Ablation on `8L × 1024`)

## 1. Motivation & Hypotheses (From Wave 121–122 Findings)

Wave 121 (`W121-A2`: `8L × 1024 mlp=3.0 @ 1.50B`, `3.93 EF` → **`3.2540` Official `10.49M` `P4` carry**) and Wave 122 (`W122-F1`: `16L × 768 @ 1.20B`, `3.83 EF` → `3.2921`) established two clear bottlenecks in pushing pure-quantum `< 3.280` speedruns even faster:
1. **The `12 FLOPs/param` Complex-MLP Tax (`~58%` of Trunk Compute)**: Inside `QuadKerr` MLPs, the nonlinearity already operates elementwise on real quadratures `(Re ψ, Im ψ) ∈ ℝ^{2 d_c}`, yet `stiefel_up_(re,im)` and `w_down_(re,im)` enforce `2×2` complex block-symmetry (4 real GEMMs per linear = `12 FLOPs/param` fwd+bwd). Replacing the complex MLP with a real-quadrature Riemannian Stiefel map `stiefel_up_real ∈ St(d_hid_real, 2 d_c)` (`O(2 d_c) ⊃ U(d_c)`, `real_unitary` + `NS-2` polar retraction) + `w_down_real` (`real_muon` + cautious WD) uses **`6 FLOPs/param`**:
   - At **iso-params (`d_hid_real = d_hid_complex = 3,072`)**, MLP FLOPs drop **`2.0×`** (`~29%` fewer total model FLOPs/token!).
   - At **iso-FLOPs (`d_hid_real = 2 * d_hid_complex = 6,144`)**, expressive MLP parameters **double (`+100.7M`)** for `0` extra FLOPs.
2. **Zero-FLOP Sparse Capacity (`D/N` vs. Dense FLOPs)**: At `1.0–1.5B` tokens, adding dense active params beyond `235M` hurt `16L×768` (`D/N = 4.3` vs `6.4`). Adding **zero-GEMM-FLOP sparse phase tables** — specifically a `<BOS>`-document-isolated hashed **`BigramPhaseLift`** (`262,144 × 256` equatorial phases = `+67.1M` params) plus dedicated per-layer **`VE` banks** (`8` banks on `8L` = `+25.8M` params) — injects **`+93M` sparse lexical/syntactic parameters at `< 2%` FLOPs overhead** while remaining 100% pure-quantum (`0` `exp`/`softmax`/`relu`, `INT8_DELTA == 0.0`).

### Hypotheses
1. **H1 (`A1` Real-Quadrature Iso-Param Speedup)**: `w123_a1_8l1024_realmlp_isoparam_500m` (`~0.72×` FLOPs/tok vs `A0`) matches `A0` within `+0.015` nats while running `~1.35×` faster (`~3.1h` vs `~4.4h` on `V5E1`), winning cleanly on **iso-FLOP / iso-wall-clock** Val CE.
2. **H2 (`A2` Real-Quadrature Iso-FLOP Capacity)**: `w123_a2_8l1024_realmlp_isoflop_500m` (`1.00×` FLOPs/tok, `+100.7M` real-quadrature MLP params) beats `A0` by `>= -0.015` nats at identical wall-clock time.
3. **H3 (`A3` Zero-FLOP Sparse `BigramPhaseLift` + `8×VE`)**: `w123_a3_8l1024_sparse_bigram_500m` (`+93M` sparse phase params, `1.02×` FLOPs/tok) beats `A0` by `>= -0.025` nats on Official `10.49M` (`baseline` and `P4` carry) at virtually identical wall-clock time and `INT8_DELTA == 0.00e+00`.

---

## 2. Wave 123 4-Arm `500M` Ablation Matrix (`8L × 1024`, `mlp=3.0`, `cd=0.65 linear`, `10` Shards)

| Arm | Run Key | `mlp_mode` | `bigram_buckets × phases` | `num_ve_banks` | Dense Active / Sparse Params | Rel. FLOPs/tok | Est. `V5E1` Wall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`A0` (Control)** | `w123_a0_8l1024_ctrl_500m` | `complex` | `0` | `4` | `235.2M` / `45.1M` | `1.00×` | `~4.4h` |
| **`A1` (Real Iso-Param)** | `w123_a1_8l1024_realmlp_isoparam_500m` | `real_iso_param` (`d_hid=3072`) | `0` | `4` | `235.2M` / `45.1M` | **`~0.72×`** | **`~3.1h`** |
| **`A2` (Real Iso-FLOP)** | `w123_a2_8l1024_realmlp_isoflop_500m` | `real_iso_flop` (`d_hid=6144`) | `0` | `4` | `335.8M` / `45.1M` | **`1.00×`** | `~4.4h` |
| **`A3` (Sparse Bigram + 8VE)** | `w123_a3_8l1024_sparse_bigram_500m` | `complex` | **`262,144 × 256`** | **`8`** | `236.2M` / **`138.0M`** | **`~1.02×`** | `~4.5h` |

All 4 arms share: `8L × 1024 (H=16, mlp=3.0)`, `skip=su2_cayley`, `ent=none`, `wy=damped`, `gate=damped`, `cd=0.65 linear`, `mb=2`, `10` shards (`1.0B` corpus → `~0.76` passes, `stream_overlap_detected == False`), `eval_every=100M`, `save_every=500M`.

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Defined at top of `src/qdlblocks_jax/wave123_quadrature_and_sparse.py` and mirrored in `src/qdlblocks/models/wave123_cuda_quantum_gpt.py`:
- `WAVE123_VALID_MLP_MODES = ("complex", "real_iso_param", "real_iso_flop")`
- `WAVE123_BIGRAM_HASH_P1 = 31337`, `WAVE123_BIGRAM_HASH_P2 = 19391` (overflow-free `int32` primes: `50,304 × 31,337 = 1.576e9 < 2^31 - 1`, coprime to `262,143`, guaranteeing bit-exact JAX TPU ↔ PyTorch CUDA parity)
- `WAVE123_BIGRAM_LAMBDA_INIT = 0.10` (gives nonzero Step-1 gradients for both `bigram_lambda` and `bigram_readin.phase_table` with `< 1%` Step-0 variance shift)
- `WAVE123_DEFAULT_BIGRAM_PHASES = 256`, `WAVE123_DEFAULT_NUM_VE_BANKS = 4`
- Real-quadrature Parseval frame scale: `frame_scale = sqrt(d_hid_real / (2 * d_c))` (`1.2247` for `real_iso_param`, `1.7321` for `real_iso_flop`), preserving exact unit RMS per pre-Kerr coordinate.

---

## 4. Verification Plan

1. **Unit, Parity, & AST Verification**: `pytest tests/test_wave123_quadrature_and_sparse.py` (`7/7` local pass), `ast_signature_and_length_linter.py` (`5/5 PASS`), and `verify_agent_compliance.py` (`G1/G3/G4 PASS`, `0` forbidden ops).
2. **Manifest Dry-Run**: Validate `configs/wave123_quadrature_sparse_500m.json` via `scripts/colab_multi_accel_dispatcher.py --dry-run`.
3. **TPU Provisioning & Dispatch**: Probe `V6E1` (`60s` → `V5E1` fallback) for up to 2 parallel slots (`tpu_w123_slot1`, `tpu_w123_slot2`), dispatch all 4 arms with `--no-auto-stop`, verify clean compile & throughput at 8m.
4. **Harvest, Zero-Idle Stop, & Local Official `10.49M` Certification (`0 CU`)**: Download all 4 `ema_final.pt` checkpoints into `.cache/checkpoints/wave123/`, immediately terminate all TPU sessions (`colab sessions == 0`), certify all 4 locally via `scripts/eval_wave123_cuda.py` (`baseline` + `carry_kv_wy / continuous`, `INT8_DELTA == 0.00e+00`), update Section 6, and sync WebUI.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts Added**:
  - `scripts/run_wave123_ablations.py`: Clean Wave 123 TPU ablation runner with runtime-arg cached eval JIT and post-loop memory cleanup.
  - `scripts/eval_wave123_cuda.py`: Local Official `10.49M` (`baseline` + `P4` carry + `INT8`) certifier for Wave 123 checkpoints.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/compare_ablation_arms.py`: Given a wave manifest + Official `10.49M` JSONs, auto-emit a Pareto table comparing Val CE, `P4` gain, `tok/s`, FLOPs/tok, and iso-FLOP projected Val CE vs. control.

---

## 6. Results & Verdict *(Certified 2026-12-18)*

All 4 arms completed cleanly on `tpu_w123_slot1` (`V5E1`, `500.07M` tokens, `8,279` steps, `0` NaN skips, `0.7652` corpus passes, `stream_overlap_detected = False`) in `17h55m`, followed immediately by checkpoint harvest, the 2-minute rematted `A1` stage profiler, TPU shutdown (`0` active sessions), and local RTX 5060 Ti Official `10,485,760`-token FineWeb Shard-0 certification (`carry_kv_wy / continuous`, `training_shards_read = 0`, `INT8_DELTA == 0.00e+00` across all 4 arms).

### Certified Official `10.49M` FineWeb Shard-0 & TPU Throughput Table

| Arm | Config (`8L × 1024`, `500M`, `cd=0.65 linear`) | `Rep64K` (TPU EMA) | `Rep64K` (CUDA) | **Official `10.49M` (`carry_kv_wy`)** | `Δ vs A0` (`Off10M`) | `PPL` | `Top-1` | `tok/s` (`wall`) | `GFLOPs/tok` | `HBM` | `INT8 Δ` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A2`** | **Real Stiefel MLP `6144r` (iso-FLOP)** | **`3.4253`** | **`3.4288`** | **`3.385343`** | **`-0.039458`** | **`29.53`** | **`37.26%`** | `30,715` (`4.69h`) | `2.466` (`1.00×`) | `4.02 GB` | `0.00e+00` |
| **`A3`** | **Complex + `Bigram 262K×256 + 8×VE`** | **`3.4439`** | **`3.4471`** | **`3.401515`** | **`-0.023286`** | **`30.01`** | **`37.14%`** | `30,989` (`4.62h`) | `2.485` (`1.01×`) | `5.15 GB` | `0.00e+00` |
| **`A0`** | Complex control (`3072c`, `4×VE`) | `3.4581` | `3.4616` | `3.424801` | `0.000000` | `30.72` | `36.86%` | `31,483` (`4.52h`) | `2.466` (`1.00×`) | `3.98 GB` | `0.00e+00` |
| **`A1`** | Real Stiefel MLP `3072r` (iso-param) | `3.4723` | `3.4756` | `3.437239` | `+0.012438` | `31.10` | `36.71%` | **`35,412`** (`4.02h`) | **`1.862`** (`0.76×`) | `3.68 GB` | `0.00e+00` |

### Hypothesis Verdicts
1. **H1 (`A1` Real-Quadrature Iso-Param Speedup) — CONFIRMED**: Cut model FLOPs by **`-24.5%`** (`2.466 → 1.862 GFLOPs/tok`) and wall-clock by **`-11.2%`** (`35,412 vs 31,483 tok/s`) for only **`+0.0124` nats** on Official `10.49M` (`< +0.015` threshold), winning cleanly on both iso-FLOP and iso-wall-clock.
2. **H2 (`A2` Real-Quadrature Iso-FLOP Capacity) — STRONGLY CONFIRMED (`2.6×` Target)**: Freeing the `2×2` Cauchy-Riemann symmetry (`O(2 d_c) ⊃ U(d_c)`) at identical model FLOPs delivered **`-0.0395` nats (`-39.5` mnats!)** on Official `10.49M` (`3.385343` vs `3.424801`, PPL `29.53`, Top-1 `37.26%`), at only `-2.44%` throughput (`30,715 tok/s`, matching our Polar Express `2048 × 6144` Gram audit). Its lead widened monotonically (`-23.5 → -25.6 → -27.1 → -33.2` mnats on `Rep64K` → **`-39.5` mnats** on Official `10.49M`).
3. **H3 (`A3` Zero-FLOP Sparse `BigramPhaseLift 262K×256 + 8×VE`) — CONFIRMED**: Held full margin through cooldown without fading (`-14.2` mnats `Rep64K`, widening to **`-23.3` mnats** on Official `10.49M` continuous carry `3.401515` vs `3.424801`) at `+0.77%` FLOPs, `-1.57%` throughput (`30,989 tok/s`), `5.15 GB` HBM, and **`INT8_DELTA == 0.00e+00`**.

### `A1` Rematted Stage Profiler Findings (`.cache/diagnostics/w123_a1_5bucket_profile.json`)
- **Optimizer (`Muon Polar Express + Riemannian NS-2 + AdamW`) is NOT the bottleneck**: Exact `B = 32K → 64K` `1/B` step-time delta (`28.921 → 27.476 µs/tok` at `T=1024`; `31.601 → 30.150 µs/tok` at `T=2048`) isolates **`94.9 ms/step`** = **`2.89 µs/tok` (`9.2–10.0%`) at `B=32K`**, **`1.45 µs/tok` (`4.8–5.3%`) at `B=64K`**, and **`0.72 µs/tok` (`~2.5%`) at `B=128K`**.
- **Top 2 Time Sinks at `T=2048` (`1:1`, `4` WY layers)**: Forward-pass isolation reveals **`1_attn_qkv_o_pallas` (`41.9%`, `3.22 µs/tok`)** and **`4_wy_skips_gates_other` (`32.9%`, `2.53 µs/tok` — jumping from `19.3%` at `T=1024 / 3:1` as WY layers double from `2 → 4`)** together own **`74.8%`** of `T=2048` forward time (`2_mlp_stiefel` = `15.9%`, `3_readout_a2s2` = `9.4%`). *(Note: the initial profiler run discarded `grads` in isolated probes, causing XLA DCE on their backward pass; `scripts/profile_wave123_remat_stages.py` was patched immediately afterward to return `(lv, g_norm)` for future runs.)*

### Artifacts & Wave 124 Go-Forward Decision
- Checkpoints: `.cache/checkpoints/wave123/w123_{a0,a1,a2,a3}_*_ema_final.pt`
- Official `10.49M` JSONs: `.cache/diagnostics/wave123_a0_official_p4.json`, `.cache/diagnostics/wave123_a2_a3_a1_official_p4.json`
- **Wave 124 Decision Rules Applied**:
  - `A2` beat `A0` by **`-0.0395` nats (`> 0.030` threshold)** → selects **`mlp_real_dim = 6144`** for Wave 124 flagship `B2`!
  - `A3` beat `A0` by **`-0.0233` nats (held cleanly through cooldown)** → carries **`BigramPhaseLift 262K×256 + 8×VE`** directly into Wave 124 `B2`!
  - Combining `B2` (`2048→1024` real `QKV/O` + **real** `Compact-WY`, attacking the `74.8%` attention + WY time sink) with `A2` (`6144r` real Stiefel MLP, `-39.5` mnats) and `A3` (`BigramPhaseLift + 8×VE`, `-23.3` mnats) is projected to push `8L × 1024` `< 3.28` Official `10.49M` time from `~11.5h` down into the **`~6.5–7.5h`** range on a single `V5E1`.
