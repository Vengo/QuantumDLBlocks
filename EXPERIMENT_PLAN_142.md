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

## 6. Results & Verdict *(Pending Wave 123 Execution)*
