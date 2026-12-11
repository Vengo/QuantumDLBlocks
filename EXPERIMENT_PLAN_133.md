# EXPERIMENT_PLAN_133 — Wave 114: Faster-to-`3.280` Pure-Quantum Speedrun (`mb` MFU Sweep, Gate/Highway Damping, `6L×1024` Entangler Re-Blocking, & Iso-FLOP `8L×1024`)

## 1. Motivation & Empirical Diagnosis (From Certified Wave 113 `3.20B` Flagships)

Wave 113 decisively shattered the `3.280` FineWeb Official `10,485,760`-token benchmark on **BOTH** `6L×1024` and `8L×768` (`0` NaN steps, `INT8_DELTA == 0.00e+00`, `100%` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`-free):
- **`w113_flagship_6l1024_3p2b`** (`6L×1024`, `218.4M` active): **`3.246805`** Official `10.49M` raw (`PPL 25.71`, `Top-1 = 38.59%`, `-0.0332` below `3.280` without `P4` carry!).
- **`w113_flagship_8l768_3p2b`** (`8L×768`, `162.6M` active): **`3.285715`** raw → **`3.255511`** under `P4` continuous carry (`PPL 25.93`, `Top-1 = 38.58%`, `-0.0245` below `3.280`!).

Now our objective shifts from *breaking `3.280`* to **reaching `< 3.280` Official `10.49M` in minimal wall-clock time and minimal tokens/FLOPs**. Post-mortem telemetry from our Wave 113 FP32 loss-surface audits and weight inspections revealed **four concrete, high-ROI bottlenecks**:

1. **TPU HBM Under-Utilization (`3.94 / 16.0 GB` on `V5E1`, `35.7%` MFU)**:
   - Both Wave 113 runs used `base_micro_batch = 2` (`4,096` tok/microstep, `ga = 16 -> 32`), leaving `75%` of `V5E1` HBM (`87%` of `V6E1` HBM) empty. Sweeping `mb in {2, 4, 8}` and profiling per-stage step times (`fwd_trunk`, `readout`, `bwd`, `muon_step`) targets `+15%–35%` free `tok/s` with mathematically identical gradients.
2. **Remaining Zero-WD `scalar`-Adam Blowups (`attn_gate`, `ve_gate`, `psi0_highway.theta_x0`)**:
   - Wave 112 fixed `compact_wy.alpha_gate_proj.weight` (`w_rms: 1.96 -> 0.048`, `lambda_max` `32.4×` lower, `-0.0093` nats at `250M`), yet `attn_gate.weight` (`max_abs = 5.75`), `ve_gate.weight` (`max_abs = 5.72`), and `psi0_highway.theta_x0` (`max_abs = 57.18`!) remained in `60×` zero-WD `scalar` Adam (`lr = 0.018, wd = 0.0`), leaving `attn_out_gate` `dCE(0.02) = +0.315`–`+0.746` (`1,000×` sharper than `attn_qkv`/`channel_mlp`) and `skips_highways` `Mean Curv = 0.224` (`10,000×` higher than the trunk).
3. **`6L×1024`'s Global `1×(32×32)` Entangler Collapsed While `8L×768`'s `3×(16×16)` Stayed Active**:
   - At `3.20B`, `8L×768` (`3×(16×16)` subspaces of `256` dims) kept `ent_mix_t` active (`mean_rms = 0.0124`, `max = 0.130`, `OBD = 1.661`), whereas `6L×1024` (`1×(32×32)` global block) shrank `ent_mix_t` to `mean_rms = 0.0014` (`max = 0.0063`, `OBD = 0.297`) while paying full compute on all 6 layers.
4. **Iso-FLOP Depth vs MLP Width at `d_c = 1024`**:
   - `6L×1024` (`mlp_expansion = 4.0`, `218.4M` active, `2.187 GF/tok`) beat `8L×768` by `-0.0389` nats. An iso-FLOP **`8L×1024 (mlp_expansion = 3.0)`** (`~245M` active, `~2.28 GF/tok`) adds `+33%` depth (`8L` vs `6L`) at nearly identical compute per token.

---

## 2. Hypotheses & 4-Arm `250M`-Token Speed-to-`3.280` Ablation Matrix (`mb = best`)

First, run the 1-minute `--bench-only` MFU & stage-breakdown profiler on `6L×1024` (`mb in {2, 4, 8}`) and `8L×1024 (mlp=3.0)` to lock in the fastest HBM-safe `base_micro_batch`. Then run all 4 orthogonal `250M`-token arms with Wave 113's winning recipe (`wy_mode=damped`, `skip_mode=su2_cayley`, `--muon-lr 0.01`, `--mtp-decay-mode linear_cooldown`, `0` data-peek Step 0, `100%` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`-free):

| Arm Key | Arch | `gate_mode` | `entangler_mode` (`mat_dim`) | Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| **`w114_b0_6l1024_ctrl_250m`** | `6L×1024` (`mlp=4.0`) | `legacy` | `su2_cayley` (`1×32×32`) | **Control**: Wave 113 `6L×1024` recipe at optimal `mb=best`; baseline `tok/s`, `MFU%`, `250M` Official `10.49M` CE, and FP32 loss surface. |
| **`w114_b1_6l1024_gate_damped_250m`** | `6L×1024` (`mlp=4.0`) | **`damped`** | `su2_cayley` (`1×32×32`) | **H1 (Gate & Highway Damping)**: Scaling `attn_gate` & `ve_gate` logits by `1/sqrt(gate_ch)`, promoting both into `real_muon` (`wd=0.01`), and routing `psi0_highway.theta_x0` to calmer `head` (`25×` vs `60×`) eliminates the `5.75` / `57.2` blowups, slashes `attn_out_gate dCE(0.02)` by `>= 3×`, and beats `B0` at `250M` with `0` extra FLOPs. |
| **`w114_b2_6l1024_ent_none_250m`** | `6L×1024` (`mlp=4.0`) | `legacy` | **`none`** | **H2 (Dead-Entangler Pruning)**: Pruning `6L×1024`'s nearly-zero `1×(32×32)` entangler increases `tok/s` by `+4%–8%` while matching or beating `B0` on `250M` Official `10.49M` CE. |
| **`w114_b3_8l1024_mlp3_250m`** | **`8L×1024` (`mlp=3.0`)** | `legacy` | `su2_cayley` (`1×32×32`) | **H3 (Iso-FLOP Deeper-Wide)**: Trading `mlp=4.0 -> 3.0` for `6L -> 8L` depth (`~2.28 GF/tok`, pure single-variable arch comparison vs `B0`) matches `B0` throughput while beating `B0` by `>= -0.015` nats at `250M` (shortening token horizon to `3.280`). |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Defined at top of `src/qdlblocks_jax/wave114_speed_model.py`, `src/qdlblocks/models/wave114_cuda_quantum_gpt.py`, and `scripts/provision_tpu_with_fallback.py`:

| Constant | Value | Mathematical / Operational Rationale |
| :--- | :--- | :--- |
| `WAVE114_VALID_GATE_MODES` | `("legacy", "damped")` | Flag-free strategy dispatch for attention/VE gate scaling & optimizer routing (Rule 3 & Rule 6). |
| `WAVE114_GATE_CH_MAX` | `16` | Number of leading channels read by `attn_gate` and `ve_gate` (`1/sqrt(gate_ch) = 0.25` when `d_c >= 8`). |
| `WAVE114_DAMPED_GATE_INV_SQRT` | `1.0 / sqrt(gate_ch)` | Normalizes `attn_gate` and `ve_gate` pre-activations to `O(1)` variance before `2 * rational_sigmoid_01`. |
| `WAVE114_BENCH_MICRO_BATCHES` | `(2, 4, 8)` | Candidate micro-batches swept by `--bench-only` to maximize TPU MXU utilization within HBM budget. |
| `WAVE114_V5E1_MAX_HBM_GB` | `14.8` | Safe HBM ceiling on `16 GB` `TPU v5e-1` leaving headroom for eval & checkpoint buffers. |
| `WAVE114_V6E1_MAX_HBM_GB` | `29.0` | Safe HBM ceiling on `32 GB` `TPU v6e-1`. |
| `DEFAULT_PRIMARY_TIMEOUT_SEC` | `180` | Hard wall-clock timeout for `V6E1` provisioning before automatic cleanup and fallback to `V5E1`. |

---

## 4. Implementation & Verification Plan

1. **`src/qdlblocks_jax/wave114_speed_model.py`**: Clean flag-free JAX module composing Wave 112 primitives with `gate_mode` strategy (`damped` scales `attn_gate`/`ve_gate` by `1/sqrt(gate_ch)`, promotes `attn_gate.weight` & `ve_gate.weight` to `real_muon`, routes `psi0_highway.theta_x0` to `head`) and stage-level timing helper.
2. **`src/qdlblocks/models/wave114_cuda_quantum_gpt.py`**: Exact PyTorch CUDA mirror (`Wave114CudaQuantumGPT`, `load_wave114_cuda_checkpoint`) compatible with `eval_wave112_cuda.py`, `wave112_cuda_p4_carry.py`, and `diagnose_wave110_loss_surface.py`.
3. **`scripts/run_wave114_speed_ablations.py`**: Unified JAX TPU profiler (`--bench-only`) + Wave 114 training runner (`--gate-mode`, `--bipartite-mat-dim`, `--base-micro-batch`, `--muon-lr 0.01`, `--mtp-decay-mode linear_cooldown`).
4. **`scripts/provision_tpu_with_fallback.py`**: Reusable `V6E1 -> V5E1` TPU provisioner with timeout cleanup.
5. **`tests/test_wave114_unit.py`**: Unit tests for `gate_mode="damped"` routing, `1/sqrt(gate_ch)` scaling, exact JAX↔PyTorch CUDA parity (`< 1e-4` FP32), `4×(16×16)` layout on `d_c=1024`, `8L×1024 mlp=3.0` smoke step, and AST + 6/6 compliance.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**:
  - `scripts/colab_multi_accel_dispatcher.py` & `scripts/colab_fleet.py` (declarative code push, launch, harvest, model cards).
  - `scripts/eval_wave112_cuda.py` (extended to auto-detect `gate_mode` via `load_wave114_cuda_checkpoint` for Official `10.49M`, `P4` continuous carry, and FP32 loss-surface audits).
  - `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py` (Rules 1–9).
- **`Build-Before-Launch` Scripts**:
  - `scripts/provision_tpu_with_fallback.py` (automatic `V6E1 -> V5E1` provisioning with hard timeout cleanup).
  - `scripts/run_wave114_speed_ablations.py` (MFU micro-batch & stage-time profiler + Wave 114 ablation runner).
- **`Nice-to-Have` Scripts (Surfaced to User at Launch)**:
  1. `scripts/compare_loss_surface_deltas.py`: Side-by-side markdown diff of two FP32 loss-surface JSON reports (`B0` vs `B1`/`B2`/`B3`), highlighting per-group `w_rms`, `Mean Curv`, `OBD Sal`, and `dCE(0.02)` deltas automatically.
  2. `scripts/profile_jax_step_ops.py`: Reusable JAX XLA op-breakdown timer comparing `forward`, `readout`, `backward`, and `optimizer` wall-clock fractions across any Wave 109–114 architecture on `V5E1`/`V6E1`.
