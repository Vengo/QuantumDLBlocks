# GPU/Pallas Backend Gate Verification (`F5` / Milestone `M3`)

**Date:** `2026-12-05`  
**Scope:** Wave 103–109 JAX/Pallas pure-quantum stack (`src/qdlblocks_jax/`), TorchTPU bridge (`src/qdlblocks/kernels/tpu_pallas_born_attn.py`), and multi-accelerator provisioning/dispatch (`scripts/colab_multi_accel_dispatcher.py`).  
**Gate Verdict:** **FAIL / BLOCKED FOR GPU (`H100`, `G4`, `A100`, `L4`, `T4`)**  
**Verified Target Accelerators:** **Cloud TPU `V6E1` (`32 GB` HBM, `918.0 TF` BF16) and `V5E1` (`16 GB` HBM, `197.0 TF` BF16) ONLY.**

---

## 1. Executive Summary

An exhaustive static audit of the QuantumDLBlocks JAX/Pallas kernel stack (`wave103_pallas_kernels.py`, `wave102_pallas_kernels.py`, `pallas_flash_born.py`) and TorchTPU Pallas bridge (`tpu_pallas_born_attn.py`) confirms that **no GPU Pallas (`mosaic_gpu` or `pl.triton`), `jax_triton`, or `jax.ffi` GPU backend exists** for Wave 103–109 models:

1. Every `pl.pallas_call` in `src/qdlblocks_jax/` gates exclusively on `HAS_PALLAS_TPU` (`d.platform == "tpu"`) and hardcodes TPU Mosaic `pltpu.CompilerParams` and TPU VMEM `BlockSpec` shapes.
2. Executing Wave 108/109 JAX runners (`scripts/run_wave108_chinchilla_scaling.py`, `scripts/bench_wave108_roofline_gate.py`) on a Colab GPU runtime (`H100` or `G4`) silently falls back to un-tiled XLA reference loops (`wave103_jax_ref_born_attention` Python `for q0` loop, `_inv_rec_tril_complex_jax` + `jax.lax.scan`, and `wave103_jax_ref_bipartite_32x32`), materializing attention intermediates in HBM and miscomputing MFU against hardcoded TPU `197.0` TFLOPS (`V5E1`).
3. Furthermore, `src/qdlblocks_jax/pallas_flash_born.py` violates the Wave 44 / Wave 91 / Wave 103–109 pure-quantum op-purity invariant by applying real-valued `ReLU` (`jnp.maximum(scores, 0.0)`), and the existing PyTorch CUDA `@triton.jit` kernels (`qubit_born_doc_attn_triton.py`, `flash_born.py`) accept raw `torch.Tensor` pointers via `torch.autograd.Function` with zero `jax_triton` or `jax.ffi` bindings.

Accordingly:
- **Do NOT provision `H100`, `G4`, `A100`, `L4`, or `T4` Colab GPUs for Wave 109.** Provision `V6E1` with `V5E1` fallback (`2 × v5e-1` or `v6e-1 + v5e-1`).
- **`scripts/colab_multi_accel_dispatcher.py` enforces TPU-only execution (`V6E1`, `V5E1`) by default** and rejects GPU manifests/sessions with `BackendGateError` (non-zero exit) unless both `--allow-unverified-gpu-backend` and a non-empty `--gpu-backend-verified-reason` are explicitly provided after satisfying all 6 Unblock Criteria in Section 5.

---

## 2. Module-by-Module Kernel Audit Table

| Module & Symbol | Line Numbers | Hardware Gate & Lowering Params | GPU (`H100` / `G4`) Behavior & Fallback | Pure-Quantum / Correctness Notes |
| :--- | :--- | :--- | :--- | :--- |
| `src/qdlblocks_jax/wave103_pallas_kernels.py` (`HAS_PALLAS_TPU`, `WAVE103_TPU_SUBLANE_ALIGN`) | `L32–39`, `L56` | `from jax.experimental.pallas import tpu as pltpu`; `HAS_PALLAS_TPU = any(d.platform == "tpu" ...)`; sublane align `8`. | `HAS_PALLAS_TPU` evaluates to `False` on CUDA/GPU. Zero `mosaic_gpu` or `pl.triton` imports. | TPU Mosaic only. |
| `wave103_pallas_flash_born_attention` -> `_born_call_pallas_fwd` / `_born_call_pallas_bwd` | `L300–356`, `L385` | Gates on `cfg.use_pallas and HAS_PALLAS_TPU`; hardcodes `pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))` (`L312, L326`) & VMEM `BlockSpec`. | Silently calls `wave103_jax_ref_born_attention` (`L120–176`), a Python `for q0` loop (`block_q=256`) over XLA matmuls. | Pure-quantum compliant (`0` `exp`/`relu`), but loses VMEM SRAM tiling and emits `(B, H, q_chunk, q1-k_lo)` HBM intermediates. |
| `wave103_pallas_bipartite_32x32` -> `_pallas_bip_packed_fn` | `L524–601` | Gates on `HAS_PALLAS_TPU` (`L593`); hardcodes `pltpu.CompilerParams` (`L535, L566`) and `(1, 8, 128)` `pswap_pad` TPU VMEM `BlockSpec`. | Silently calls `wave103_jax_ref_bipartite_32x32` (`L417–442`). | Wave 103 trunk already passes `use_pallas=False` (`wave103_pallas_quantum_gpt.py:1015`) to avoid Pallas custom-call barrier. |
| `wave103_pallas_compact_wy_householder` -> `_pallas_tril_inv_fn` / `_pallas_wy_scan_fn` | `L709–765`, `L809–842` | Gates on `HAS_PALLAS_TPU` (`L809`); hardcodes `pltpu.CompilerParams(dimension_semantics=("parallel",))` (`L717, L733, L747, L763`). | Falls back to `_inv_rec_tril_complex_jax` (`L617–628`, iterative nilpotent loop) + `jax.lax.scan(_scan_body, ...)` (`L831–842`). | Serializes block scan across `n_blk` in XLA HBM on GPU instead of VMEM-resident scan. |
| `wave103_pallas_homodyne_ce_chunk` -> `_pallas_homodyne_fwd_call` / `_pallas_homodyne_bwd_call` | `L1100–1176` | Gates on `cfg.use_pallas_readout and HAS_PALLAS_TPU` (`L1174`); hardcodes `pltpu.CompilerParams(("parallel", "arbitrary"))` (`L1123, L1148, L1161`). | Falls back to `wave103_jax_one_hot_free_ce_chunk` (`L950–970`, pure XLA `custom_vjp`). | Pure XLA readout works functionally, but attention/WY remain un-tiled. |
| `src/qdlblocks_jax/pallas_flash_born.py` (`flash_born_attention_jax`, `_tpu_compiler_params`) | `L19–39`, `L173–210`, `L342–404`, `L640–646` | Imports `pltpu` (`L20`); under `backend="auto"`, sets `on_tpu = jax.default_backend() == "tpu"` (`L645–646`); if forced (`backend="pallas"`), `compiler_params=None` (`L176, L345`) with broad `try ... except Exception:` fallback. | Routes to `_flash_born_scan_forward` / `_flash_born_core_bwd` (`jax.vmap` + `jax.lax.scan`, `L42–102, L480–592`). | **DISQUALIFIED (Invariant Violation):** Computes `a = jnp.where(..., jnp.maximum(scores, 0.0), 0.0)` (`ReLU`) at `L83, L156, L265, L307, L514, L555`; lacks split-`(re, im)` complex support, `<BOS>` `doc_ids`, and `vac_floor`. |
| `src/qdlblocks_jax/wave102_pallas_kernels.py` | `L34–40`, `L352, L377`, `L463`, `L696, L728`, `L756` | Identical `HAS_PALLAS_TPU` + `pltpu.CompilerParams` TPU VMEM pattern for Wave 102 (`P10`). | Falls back to `jax_ref_born_attention`, `jax_ref_bipartite_32x32`, `_inv_rec_tril_complex_jax` + `lax.scan`. | Predecessor to `wave103_pallas_kernels.py`; zero GPU kernels. |
| `src/qdlblocks_jax/__init__.py` | `L60, L140–157`, `L188–320`, `L343, L401–417` | Re-exports `flash_born_attention_jax` (`L60, L343`) and `wave102_pallas_kernels` (`L140–157`); imports `wave104_*`..`wave108_*` (`L188–320`). | Wave 103–108 modules import `wave103_pallas_kernels` directly; no GPU kernel package is exported. | Confirms all Wave 102–108 exports share the TPU-only Pallas dependency. |
| `src/qdlblocks/kernels/tpu_pallas_born_attn.py` (`_should_use_pallas`, `_born_fwd_jax_op_impl`, `_born_bwd_jax_op_impl`) | `L39–53`, `L498, L529, L544, L561`, `L624–632` | Bridges PyTorch TorchTPU to Pallas via `torch.tpu.pallas.jax_op` (`L44`) and `pltpu.CompilerParams` (`L498, L529`). `_should_use_pallas` checks `q_ri.device.type != "tpu"` (`L628`). | On CUDA/CPU PyTorch tensors, falls back to `_tiled_born_fwd_eager` (`L167–222`) & `_tiled_born_bwd_single_pass` (`L225–297`) Python `for q0` eager loops. | Never invokes Triton or GPU Pallas on CUDA. |
| `src/qdlblocks/kernels/qubit_born_doc_attn_triton.py` (`flash_causal_pboson_doc_sw_attn_triton`) | `L28–150` | PyTorch `@triton.jit` CUDA kernel (`tl.load`, `tl.dot`) wrapped in `torch.autograd.Function` for Wave 91 `QubitEnsembleEntangledGPT`. | Incompatible with `qdlblocks_jax` (`jax.Array` / `jax.jit` / `custom_vjp`). | Pure-quantum compliant (`0` `exp`/`relu`), but requires a `jax_triton`/`jax.ffi` bridge to serve JAX. |
| `src/qdlblocks/kernels/flash_born.py` (`flash_born_attention`, `flash_purified_born_attention`) | `L20–150` | PyTorch `@triton.jit` CUDA/HIP kernel for real-valued `max(0, scale * <Q, K>)^2`. | Incompatible with `qdlblocks_jax`. | Real-valued `ReLU` formulation (`max(0, ...)`), not complex split-`(re, im)` Wave 103–109 attention. |

---

## 3. Downstream Wave 103–108 Caller Trace & GPU Failure Modes

Tracing a live Wave 108/109 training step from CLI entrypoint to kernel dispatch confirms the exact GPU degradation path:

1. `scripts/run_wave108_chinchilla_scaling.py:171` (and `scripts/bench_wave108_roofline_gate.py:122`) constructs `Wave106JaxModelConfig` with `attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True)`.
2. `src/qdlblocks_jax/wave108_fused_a2s2_and_schedules.py:476` (`wave108_forward_loss_from_hoisted`) invokes `wave104_forward_features_from_hoisted` (`src/qdlblocks_jax/wave104_sharpening_and_model.py:348–390`).
3. Inside each layer (`wave104_sharpening_and_model.py:377`), `_block_forward_from_hoisted` (`src/qdlblocks_jax/wave103_pallas_quantum_gpt.py:920–1036`) dispatches:
   - **Attention (`L968`)**: `wave103_pallas_flash_born_attention(...)` -> `HAS_PALLAS_TPU == False` on GPU -> silently falls back to `wave103_jax_ref_born_attention` (`L120–176`).
   - **Compact-WY Householder (`L997`, global layers)**: `wave103_pallas_compact_wy_householder(...)` -> `HAS_PALLAS_TPU == False` on GPU -> falls back to `_inv_rec_tril_complex_jax` + `jax.lax.scan` (`L813–842`).
   - **Bipartite `32x32` (`L1011–1015`)**: Explicitly passes `use_pallas=False`, always running `wave103_jax_ref_bipartite_32x32`.

### Concrete Failure Modes on `H100` / `G4`
- **Silent Performance & Memory Regression:** Because `use_pallas=True` does not raise when `HAS_PALLAS_TPU == False`, a GPU run silently executes un-tiled `for q0 in range(0, seq_t, 256)` (`8` Python-unrolled chunks at `T=2048`), materializing `(B, H, 256, q1 - k_lo)` intermediates in HBM and relying on standard XLA reverse-mode autodiff rather than atomic-free SRAM-tiled `dQ` / `dKV` kernels.
- **Compact-WY Serialization:** Falling back to `_inv_rec_tril_complex_jax` + `jax.lax.scan` serializes chunk prefix updates across HBM on GPU instead of running inside TPU VMEM.
- **Miscalibrated MFU Telemetry:** `scripts/run_wave108_chinchilla_scaling.py:246–247` and `scripts/bench_wave108_roofline_gate.py:99–105` resolve peak hardware TFLOPS via `if "v6" in dk or "trillium" in dk: ... else WAVE108_TPU_V5E1_BF16_TFLOPS` (`197.0`), so any GPU run (`H100` `989 TF` / `G4` `503.8 TF`) would report completely bogus `model_mfu_pct`.

---

## 4. Environment & Stack Separation (`.venv` vs. Colab TPU vs. PyTorch Triton)

Direct inspection of the local workspace environment and Colab logs establishes a strict stack boundary:

- **Local `.venv/bin/python` (PyTorch/CUDA/Triton Only):**
  - Verified packages: `torch == 2.14.1+cu130` (`torch.cuda.is_available() == True`), `triton == 3.8.0`, `pytest == 9.2.0`.
  - **`jax` / `jaxlib` / `optax` / `equinox` / `haliax` are NOT installed** in `.venv/bin/python` (`ModuleNotFoundError: No module named 'jax'`). `pyproject.toml` isolates JAX dependencies under `[project.optional-dependencies] jax`.
- **Colab TPU Runtime (JAX + `libtpu`):**
  - Runs system Python 3.13 (`/usr/local/lib/python3.13/dist-packages/jax/`) paired with `libtpu 0.0.50`, where `HAS_PALLAS_TPU == True` and `pltpu.CompilerParams` compiles directly to TPU Mosaic VMEM kernels.
- **Why PyTorch Triton Kernels (`qubit_born_doc_attn_triton.py`, `flash_born.py`) Cannot Be Directly Called by `qdlblocks_jax`:**
  - `src/qdlblocks/kernels/qubit_born_doc_attn_triton.py` is a `@triton.jit` CUDA kernel expecting `torch.Tensor` data pointers and `torch.autograd.Function`. It cannot accept `jax.Array`, lower into `jax.jit` / StableHLO, or differentiate via `jax.custom_vjp` without a dedicated `jax_triton` or `jax.ffi` wrapper.

---

## 5. Mandatory 6-Point Unblock Criteria for Future GPU Support

Before **any** GPU provisioning (`H100`, `G4`, `A100`, `L4`, `T4`) or the `--allow-unverified-gpu-backend` override in `scripts/colab_multi_accel_dispatcher.py` may be enabled for Wave 109+ JAX models, a dedicated GPU backend (via `jax.experimental.pallas.mosaic_gpu`, `pl.triton`, `jax_triton`, or `jax.ffi`) MUST pass all **six** gates on the target GPU hardware:

1. **Zero Silent Reference Fallback (`HAS_PALLAS_GPU` / `HAS_JAX_TRITON_GPU` Guard):**
   - Runtime assertion verifying the fused GPU kernel actually lowered and executed in `forward` and `custom_vjp` `backward` (never silently falling back to `wave103_jax_ref_born_attention` or `jax.lax.scan`).
2. **Numerical & Gradient Parity (`fp32` & `bf16`):**
   - Forward output and `custom_vjp` gradients `(dQ, dK, dV, d_vac_floor, d_g_raw)` match `wave103_jax_ref_born_attention` within `<= 1e-4` (`fp32`) and `<= 5e-3` (`bf16`) across global (`W = 0`), sliding-window (`W = 256`), `<BOS>` `doc_ids`, Wave 109 `gamma_h * s^4` (`gamma_h = g_raw**2`), and non-tile-aligned sequence lengths (`T % block != 0`).
3. **Pure-Quantum & StableHLO Op Purity:**
   - `0` forbidden nonlinearities (`exp`, `exp2`, `softmax`, `log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`, `maximum(..., 0.0)`) in Python AST, Jaxpr, and lowered StableHLO (`0` `complex64`/`complex128`).
4. **$O(T)$ / $O(T \cdot W)$ SRAM Residency & Peak VRAM Headroom:**
   - Zero `(B, H, T, T)` HBM materialization; full `8L×768, mb=2, T=2048` training step fits within target GPU VRAM with `>= 20%` headroom.
5. **Throughput & MFU Gate (`>= 2.0x` vs. XLA Ref, `>= 35%` BF16 MFU):**
   - Steady-state `tok/s` on `H100`/`G4` exceeds `wave103_jax_ref_born_attention` by `>= 2.0x` and achieves `>= 35%` BF16 Tensor-Core MFU with accurate GPU hardware TFLOPS detection (not hardcoded `197.0` TF).
6. **Archived Verification Evidence:**
   - Dedicated `pytest` GPU parity/purity test suite passes with `0` skipped tests, and a roofline gate JSON artifact is archived in `.cache/live_logs/` and referenced in this gate document.
