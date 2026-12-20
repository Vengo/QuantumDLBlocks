r"""Wave 126 Native Zero-Dependency INT8 Quantized Training (`QT-2` / `QT-3`) for TPU `v5e` (`393` INT8 TOPS).

When to Use This Building Block:
- Benchmark or train `W125/W126` dense real linear layers (`2_mlp_6144r`, optionally `QKV/O`) using native
  `jax.lax.dot_general(..., preferred_element_type=jnp.int32)` with symmetric per-token activation `absmax`
  and per-channel weight `absmax` scaling + straight-through rounding (`0` external deps, `0` forbidden ops,
  Gate G4 PASS).
- Supports two clean modes (Rule 3):
  - `qt2_bf16_dw`: INT8 forward + INT8 `dX`, **BF16 `dW`** (protects Riemannian Stiefel tangent projection
    and `NS-2` polar retraction from `dW` quantization noise).
  - `qt3_all_int8`: INT8 forward + INT8 `dX` + INT8 `dW`.

Why It Was Built & Provenance (`Wave 126` Phase-1 Profiling / Rule 6):
- `google/aqt` is EOL/replaced by `google/qwix`; a ~100-line pure-JAX `custom_vjp` `dot_general` primitive
  keeps zero external dependencies and guarantees 100% pure-quantum Gate G4 compliance (`0` `exp`/`softmax`/`relu`/`sqrt`).
"""

from __future__ import annotations

from typing import Any

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
WAVE126_INT8_QMAX: float = 127.0
WAVE126_INT8_SCALE_EPS: float = 1.0e-8
WAVE126_VALID_QT_MODES: tuple[str, ...] = ("bf16", "qt2_bf16_dw", "qt3_all_int8")


def _quantize_sym_int8_jax(x: Any, axis: int) -> tuple[Any, Any]:
    """Symmetric absmax quantization along `axis` returning `(x_int8, scale_fp32)`."""
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=axis, keepdims=True)
    scale = jnp.maximum(amax * (1.0 / WAVE126_INT8_QMAX), WAVE126_INT8_SCALE_EPS)
    xq = jnp.clip(jnp.round(xf / scale), -WAVE126_INT8_QMAX, WAVE126_INT8_QMAX).astype(jnp.int8)
    return xq, scale


def _int8_dot_nt_fwd(x: Any, w: Any) -> Any:
    """Compute `x @ w.T` in native INT8 (`i8 x i8 -> i32`) with per-token `x` & per-channel `w` scaling."""
    xq, sx = _quantize_sym_int8_jax(x, axis=-1)
    wq, sw = _quantize_sym_int8_jax(w, axis=-1)
    y_i32 = jax.lax.dot_general(
        xq, wq, dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.int32
    )
    sw_b = sw.reshape((1,) * (x.ndim - 1) + (w.shape[0],))
    return (y_i32.astype(jnp.float32) * (sx * sw_b)).astype(x.dtype)


def _int8_dx_bwd(go: Any, w: Any) -> Any:
    """Compute `dX = go @ w` in native INT8 (per-token `go` & per-input-channel `w` scaling)."""
    go_q, s_go = _quantize_sym_int8_jax(go, axis=-1)
    w_q, s_w = _quantize_sym_int8_jax(w, axis=0)
    dx_i32 = jax.lax.dot_general(
        go_q, w_q, dimension_numbers=(((go.ndim - 1,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    sw_b = s_w.reshape((1,) * (go.ndim - 1) + (w.shape[1],))
    return (dx_i32.astype(jnp.float32) * (s_go * sw_b)).astype(go.dtype)


def _bf16_dw_bwd(go: Any, x: Any) -> Any:
    """Compute `dW = go^T @ x` in BF16/FP32 accum (protects Stiefel Riemannian tangent projection & NS-2)."""
    go_2d = go.reshape(-1, go.shape[-1]).astype(jnp.bfloat16)
    x_2d = x.reshape(-1, x.shape[-1]).astype(jnp.bfloat16)
    return jax.lax.dot_general(
        go_2d, x_2d, dimension_numbers=(((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(x.dtype)


def _int8_dw_bwd(go: Any, x: Any) -> Any:
    """Compute `dW = go^T @ x` in native INT8 (per-channel `go` & `x` across flattened token dim `M`)."""
    go_2d = go.reshape(-1, go.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    go_q, s_go = _quantize_sym_int8_jax(go_2d, axis=0)
    x_q, s_x = _quantize_sym_int8_jax(x_2d, axis=0)
    dw_i32 = jax.lax.dot_general(
        go_q, x_q, dimension_numbers=(((0,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    return (dw_i32.astype(jnp.float32) * (s_go.reshape(-1, 1) * s_x.reshape(1, -1))).astype(x.dtype)


if HAS_JAX:

    @jax.custom_vjp
    def int8_linear_qt2_jax(x: Any, w: Any) -> Any:
        """`QT-2` linear `x @ w.T`: INT8 forward + INT8 `dX`, **BF16 `dW`**."""
        return _int8_dot_nt_fwd(x, w)

    def _qt2_fwd(x: Any, w: Any) -> tuple[Any, tuple[Any, Any]]:
        return _int8_dot_nt_fwd(x, w), (x, w)

    def _qt2_bwd(saved: tuple[Any, Any], go: Any) -> tuple[Any, Any]:
        x, w = saved
        return _int8_dx_bwd(go, w).astype(x.dtype), _bf16_dw_bwd(go, x).astype(w.dtype)

    int8_linear_qt2_jax.defvjp(_qt2_fwd, _qt2_bwd)

    @jax.custom_vjp
    def int8_linear_qt3_jax(x: Any, w: Any) -> Any:
        """`QT-3` linear `x @ w.T`: INT8 forward + INT8 `dX` + INT8 `dW`."""
        return _int8_dot_nt_fwd(x, w)

    def _qt3_fwd(x: Any, w: Any) -> tuple[Any, tuple[Any, Any]]:
        return _int8_dot_nt_fwd(x, w), (x, w)

    def _qt3_bwd(saved: tuple[Any, Any], go: Any) -> tuple[Any, Any]:
        x, w = saved
        return _int8_dx_bwd(go, w).astype(x.dtype), _int8_dw_bwd(go, x).astype(w.dtype)

    int8_linear_qt3_jax.defvjp(_qt3_fwd, _qt3_bwd)

else:

    def int8_linear_qt2_jax(x: Any, w: Any) -> Any:
        raise RuntimeError("JAX is required to execute int8_linear_qt2_jax.")

    def int8_linear_qt3_jax(x: Any, w: Any) -> Any:
        raise RuntimeError("JAX is required to execute int8_linear_qt3_jax.")


def linear_qt_dispatch_jax(x: Any, w: Any, mode: str) -> Any:
    """Dispatch `x @ w.T` cleanly across `bf16` | `qt2_bf16_dw` | `qt3_all_int8` (`3` args <= 8)."""
    if mode == "qt2_bf16_dw":
        return int8_linear_qt2_jax(x, w)
    if mode == "qt3_all_int8":
        return int8_linear_qt3_jax(x, w)
    return jax.lax.dot_general(
        x, w, dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(x.dtype)


__all__ = [
    "WAVE126_INT8_QMAX",
    "WAVE126_INT8_SCALE_EPS",
    "WAVE126_VALID_QT_MODES",
    "int8_linear_qt2_jax",
    "int8_linear_qt3_jax",
    "linear_qt_dispatch_jax",
]
