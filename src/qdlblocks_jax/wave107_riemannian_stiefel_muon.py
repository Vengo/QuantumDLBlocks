r"""Wave 107 JAX/Pallas Building Block: True Riemannian/Manifold `StiefelMuon` & Complex-Unitary Polar CPU EMA.

When to Use This Building Block:
- Use `partition_wave107_jax_params`, `build_wave107_jax_train_state`, `make_wave107_jax_train_step`,
  `Wave107ManifoldCPUEmaOffloader`, and `compute_manifold_orthogonality_errors` whenever training
  complex unitary / Stiefel quantum models (`Wave106JaxModelConfig`) so all Stiefel/unitary leaves
  remain strictly on-manifold across both optimizer steps and CPU EMA exports.

Why It Was Built & Provenance (`Wave 107` / `EXPERIMENT_PLAN_127.md` / Rule 6):
- Resolves all four geometric mismatches diagnosed after Wave 106's `StiefelMuon` LR sweep without
  modifying frozen legacy files or Waves 95-106:
  1. Projects BOTH momentum state $B$ and Nesterov/Polar Express directions onto the exact Stiefel
     tangent space $T_W \mathrm{St}(m, n) = \{Z : W^\dagger Z + Z^\dagger W = 0\}$.
  2. Replaces weak `0.02` soft retraction with `2`-step quadratic Newton-Schulz polar retraction
     $X \leftarrow X(\frac{3}{2}I - \frac{1}{2}X^\dagger X)$ (`O(\eta^8)` error, pure `bf16` MXU).
  3. Sets exact unit step scale (`scale = 1.0`, `WD = 0.0`) on Stiefel/unitary leaves while keeping
     `sqrt(max(1, m/n))` + weight decay exclusively on unconstrained `complex_free`/`real_muon` leaves.
  4. Polar-retracts ALL `complex_unitary` (2D & batched 3D, including `compact_wy.proj_k` &
     `ve_banks.*.lift_proj` so Compact-WY `(I+M)^{-1}` stays $O(1)$-conditioned at `T=2048`) and
     `real_unitary` leaves inside CPU EMA, and guards updates with `float32` global L2 gradient
     clipping (`WAVE107_GLOBAL_GRAD_CLIP_NORM = 1.0`) + branchless `jnp.isfinite` step-skip rollback.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any

import numpy as np
import torch

from .wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_MUON_WD,
    WAVE103_REAL_MUON_MIN_DIM,
    _adamw_update_leaf,
    _polar_express_complex_jax,
    _polar_express_real_jax,
)
from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import (
    WAVE103_TWO_PI,
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from .wave105_optax_muon import (
    WAVE105_EMA_HORIZON_TOKENS,
    Wave105TokenInvariantCPUEmaOffloader,
)
from .wave106_muon_lr_and_a2s2 import (
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    prepare_wave106_step_weights,
    resolve_wave106_effective_lrs,
    wave106_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_127.md Section 3
# ==============================================================================
WAVE107_STIEFEL_NS_RETRACT_STEPS: int = 2
WAVE107_STIEFEL_UNIT_SCALE: float = 1.0
WAVE107_MUON_LR_SWEEP: tuple[float, ...] = (0.01, 0.02, 0.04, 0.06)
WAVE107_ISO_ERR_GATE_MAX: float = 0.005
WAVE107_MAX_OVERHEAD_PCT: float = 3.0
WAVE107_NS_ALPHA: float = 1.5
WAVE107_NS_BETA: float = 0.5
WAVE107_GLOBAL_GRAD_CLIP_NORM: float = 1.0


def _classify_w107_leaf(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    """Classify every parameter leaf with exact manifold membership (`u_a`/`u_b`/`compact_wy`/`stiefel_up`/`lift_proj` -> unitary)."""
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if any(low.endswith(k) or f".{k}" in low for k in ("b_raw", "beta_raw", "coinc_raw", "coinc_fine_raw", "beta_fine_raw")):
        return "beta"
    if any(k in low for k in ("w_vocab", "w_root", "w_fine")):
        return "head"
    if (low.endswith("p_tail") or ".p_tail" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj")):
        return "povm"
    if path.endswith("_re") and (path[:-3] + "_im") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_re" if is_unit else "complex_free_re"
    if path.endswith("_im") and (path[:-3] + "_re") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_im" if is_unit else "complex_free_im"
    if len(arr_shape) >= 2 and min(arr_shape[-2], arr_shape[-1]) >= WAVE103_REAL_MUON_MIN_DIM and "gate" not in low:
        return "real_muon"
    return "scalar"


def partition_wave107_jax_params(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` covering `100%` of Wave 107 parameter leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(node.shape) if HAS_JAX else tuple(np.asarray(node).shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_w107_leaf(p, shp, all_set) for p, shp in flat_paths.items()}


def _project_complex_tangent_jax(wr: Any, wi: Any, gr: Any, gi: Any) -> tuple[Any, Any]:
    """Orthogonal projection $\\Pi_{T_W}(G) = G - W \\operatorname{Herm}(W^\\dagger G)$ for tall/square `(..., m, n)`."""
    work_dt = jnp.bfloat16
    wrb, wib = wr.astype(work_dt), wi.astype(work_dt)
    grb, gib = gr.astype(work_dt), gi.astype(work_dt)
    wrt, wit = jnp.swapaxes(wrb, -2, -1), jnp.swapaxes(wib, -2, -1)
    # M = W^H G = (W_r^T G_r + W_i^T G_i) + i (W_r^T G_i - W_i^T G_r)
    mr = jnp.matmul(wrt, grb, preferred_element_type=jnp.float32) + jnp.matmul(wit, gib, preferred_element_type=jnp.float32)
    mi = jnp.matmul(wrt, gib, preferred_element_type=jnp.float32) - jnp.matmul(wit, grb, preferred_element_type=jnp.float32)
    # Herm(M) = 0.5 * (M + M^H): real symmetric, imag skew-symmetric
    sr = (0.5 * (mr + jnp.swapaxes(mr, -2, -1))).astype(work_dt)
    si = (0.5 * (mi - jnp.swapaxes(mi, -2, -1))).astype(work_dt)
    ws_r = jnp.matmul(wrb, sr, preferred_element_type=jnp.float32) - jnp.matmul(wib, si, preferred_element_type=jnp.float32)
    ws_i = jnp.matmul(wrb, si, preferred_element_type=jnp.float32) + jnp.matmul(wib, sr, preferred_element_type=jnp.float32)
    return (gr.astype(jnp.float32) - ws_r).astype(gr.dtype), (gi.astype(jnp.float32) - ws_i).astype(gi.dtype)


def _polar_retract_complex_ns2_jax(
    wr: Any, wi: Any, n_steps: int = WAVE107_STIEFEL_NS_RETRACT_STEPS
) -> tuple[Any, Any]:
    """Quadratic `2`-step Newton-Schulz retraction $X \\leftarrow X(\\frac{3}{2}I - \\frac{1}{2}X^\\dagger X)$ (`m >= n`)."""
    work_dt = jnp.bfloat16
    xr, xi = wr.astype(jnp.float32), wi.astype(jnp.float32)
    n_dim = int(xr.shape[-1])
    eye = jnp.eye(n_dim, dtype=jnp.float32)[None, :, :]
    # Guard spectral radius strictly inside NS convergence basin (< sqrt(3)) for un-normalized initial leaves
    frob_norm = jnp.sqrt(jnp.sum(xr * xr + xi * xi, axis=(-2, -1), keepdims=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    pre_s = jnp.where(frob_norm > max_frob, max_frob / frob_norm, 1.0)
    xr, xi = xr * pre_s, xi * pre_s
    for _ in range(max(1, int(n_steps))):
        xrb, xib = xr.astype(work_dt), xi.astype(work_dt)
        xrt, xit = jnp.swapaxes(xrb, -2, -1), jnp.swapaxes(xib, -2, -1)
        # G = X^H X
        gr = jnp.matmul(xrt, xrb, preferred_element_type=jnp.float32) + jnp.matmul(xit, xib, preferred_element_type=jnp.float32)
        gi = jnp.matmul(xrt, xib, preferred_element_type=jnp.float32) - jnp.matmul(xit, xrb, preferred_element_type=jnp.float32)
        # C = 1.5 I - 0.5 G
        cr = (WAVE107_NS_ALPHA * eye - WAVE107_NS_BETA * gr).astype(work_dt)
        ci = (-WAVE107_NS_BETA * gi).astype(work_dt)
        xr = jnp.matmul(xrb, cr, preferred_element_type=jnp.float32) - jnp.matmul(xib, ci, preferred_element_type=jnp.float32)
        xi = jnp.matmul(xrb, ci, preferred_element_type=jnp.float32) + jnp.matmul(xib, cr, preferred_element_type=jnp.float32)
    return xr.astype(wr.dtype), xi.astype(wi.dtype)


def _project_real_tangent_jax(w: Any, g: Any) -> Any:
    """Orthogonal projection $\\Pi_{T_W}(G) = G - W \\operatorname{Sym}(W^\\top G)$ for tall/square real `(..., m, n)`."""
    work_dt = jnp.bfloat16
    wb, gb = w.astype(work_dt), g.astype(work_dt)
    m = jnp.matmul(jnp.swapaxes(wb, -2, -1), gb, preferred_element_type=jnp.float32)
    sym = (0.5 * (m + jnp.swapaxes(m, -2, -1))).astype(work_dt)
    ws = jnp.matmul(wb, sym, preferred_element_type=jnp.float32)
    return (g.astype(jnp.float32) - ws).astype(g.dtype)


def _polar_retract_real_ns2_jax(w: Any, n_steps: int = WAVE107_STIEFEL_NS_RETRACT_STEPS) -> Any:
    """Quadratic `2`-step Newton-Schulz real retraction $X \\leftarrow X(\\frac{3}{2}I - \\frac{1}{2}X^\\top X)$ (`m >= n`)."""
    work_dt = jnp.bfloat16
    x = w.astype(jnp.float32)
    n_dim = int(x.shape[-1])
    eye = jnp.eye(n_dim, dtype=jnp.float32)[None, :, :]
    frob_norm = jnp.sqrt(jnp.sum(x * x, axis=(-2, -1), keepdims=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    x = x * jnp.where(frob_norm > max_frob, max_frob / frob_norm, 1.0)
    for _ in range(max(1, int(n_steps))):
        xb = x.astype(work_dt)
        gram = jnp.matmul(jnp.swapaxes(xb, -2, -1), xb, preferred_element_type=jnp.float32)
        c_mat = (WAVE107_NS_ALPHA * eye - WAVE107_NS_BETA * gram).astype(work_dt)
        x = jnp.matmul(xb, c_mat, preferred_element_type=jnp.float32)
    return x.astype(w.dtype)


def _polar_retract_complex_np(re_arr: np.ndarray, im_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU complex SVD polar retraction handling both 2D `(m, n)` and 3D `(h, m, n)` arrays."""
    z = re_arr.astype(np.float32) + 1j * im_arr.astype(np.float32)
    if not np.all(np.isfinite(z)):
        return re_arr.astype(np.float32), im_arr.astype(np.float32)
    if z.ndim == 2:
        u, _, vh = np.linalg.svd(z, full_matrices=False)
        q = u @ vh
        return q.real.astype(np.float32), q.imag.astype(np.float32)
    out_r = np.empty_like(re_arr, dtype=np.float32)
    out_i = np.empty_like(im_arr, dtype=np.float32)
    for h_i in range(z.shape[0]):
        u, _, vh = np.linalg.svd(z[h_i], full_matrices=False)
        q = u @ vh
        out_r[h_i], out_i[h_i] = q.real.astype(np.float32), q.imag.astype(np.float32)
    return out_r, out_i


def _polar_retract_real_np(arr: np.ndarray) -> np.ndarray:
    """Exact CPU real SVD polar retraction for 2D `(m, n)` Stiefel matrices."""
    a_f = arr.astype(np.float32)
    if not np.all(np.isfinite(a_f)):
        return a_f
    u, _, vt = np.linalg.svd(a_f, full_matrices=False)
    return (u @ vt).astype(np.float32)


class Wave107ManifoldCPUEmaOffloader(Wave105TokenInvariantCPUEmaOffloader):
    """Token-invariant CPU EMA with circular $S^1$ phases AND exact SVD polar retraction on ALL unitary/Stiefel leaves."""

    def __init__(self, horizon_tokens: int = WAVE105_EMA_HORIZON_TOKENS) -> None:
        super().__init__(horizon_tokens=horizon_tokens)

    def export_params(self) -> dict[str, Any]:
        """Export JAX/NumPy parameter pytree strictly on $S^1 \\times \\prod U(d_i) \\times \\prod \\mathrm{St}(m_j, n_j)$."""
        all_keys = set(self._lin.keys())
        buckets = {k: _classify_w107_leaf(k, tuple(v.shape), all_keys) for k, v in self._lin.items()}
        flat_out: dict[str, Any] = {}
        handled: set[str] = set()

        for k, arr in self._lin.items():
            if k in handled:
                continue
            bkt = buckets[k]
            if bkt == "complex_unitary_re":
                k_im = k[:-3] + "_im"
                qr, qi = _polar_retract_complex_np(arr, self._lin[k_im])
                tr, ti = torch.from_numpy(qr), torch.from_numpy(qi)
                flat_out[k] = _torch_tensor_to_leaf(tr.to(torch.bfloat16) if self._orig_bf16.get(k, False) else tr)
                flat_out[k_im] = _torch_tensor_to_leaf(ti.to(torch.bfloat16) if self._orig_bf16.get(k_im, False) else ti)
                handled.add(k)
                handled.add(k_im)
            elif bkt == "complex_unitary_im":
                continue
            elif bkt == "real_unitary" and arr.ndim == 2:
                q_real = _polar_retract_real_np(arr)
                t = torch.from_numpy(q_real)
                flat_out[k] = _torch_tensor_to_leaf(t.to(torch.bfloat16) if self._orig_bf16.get(k, False) else t)
                handled.add(k)
            else:
                t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
                flat_out[k] = _torch_tensor_to_leaf(t.to(torch.bfloat16) if self._orig_bf16.get(k, False) else t)
                handled.add(k)

        for k in self._ph_cos:
            ang = np.arctan2(self._ph_sin[k], self._ph_cos[k]).astype(np.float32)
            ang = np.mod(ang + math.pi, WAVE103_TWO_PI) - math.pi
            flat_out[k] = _torch_tensor_to_leaf(torch.from_numpy(np.asarray(ang, dtype=np.float32)))
        return _unflatten_params(flat_out)


def compute_manifold_orthogonality_errors(params: dict[str, Any]) -> dict[str, float]:
    """Compute normalized Frobenius orthogonality error $\\|W^\\dagger W - I\\|_F / \\sqrt{n}$ on all Stiefel/unitary leaves."""
    flat = _flatten_params(params)
    buckets = partition_wave107_jax_params(params)
    errs: list[float] = []
    worst_name = ""
    worst_val = 0.0

    for k, leaf in flat.items():
        bkt = buckets[k]
        if bkt == "complex_unitary_re":
            re_a = _leaf_to_torch_tensor(leaf).float().numpy()
            im_a = _leaf_to_torch_tensor(flat[k[:-3] + "_im"]).float().numpy()
            re_slices = [re_a] if re_a.ndim == 2 else [re_a[i] for i in range(re_a.shape[0])]
            im_slices = [im_a] if im_a.ndim == 2 else [im_a[i] for i in range(im_a.shape[0])]
            for mr, mi in zip(re_slices, im_slices):
                m_d, n_d = mr.shape
                k_min = min(m_d, n_d)
                eye = np.eye(k_min, dtype=np.float32)
                if m_d >= n_d:
                    gr = mr.T @ mr + mi.T @ mi - eye
                    gi = mr.T @ mi - mi.T @ mr
                else:
                    gr = mr @ mr.T + mi @ mi.T - eye
                    gi = mi @ mr.T - mr @ mi.T
                e = float(math.sqrt(float(np.sum(gr * gr + gi * gi))) / math.sqrt(float(k_min)))
                errs.append(e)
                if (not math.isfinite(e)) or (math.isfinite(worst_val) and e > worst_val):
                    worst_val, worst_name = e, k
        elif bkt == "real_unitary":
            mat = _leaf_to_torch_tensor(leaf).float().numpy()
            m_d, n_d = mat.shape
            gram = (mat.T @ mat) if m_d >= n_d else (mat @ mat.T)
            eye = np.eye(min(m_d, n_d), dtype=np.float32)
            e = float(np.linalg.norm(gram - eye, ord="fro") / math.sqrt(float(min(m_d, n_d))))
            errs.append(e)
            if (not math.isfinite(e)) or (math.isfinite(worst_val) and e > worst_val):
                worst_val, worst_name = e, k

    return {
        "num_manifold_slices": float(len(errs)),
        "max_iso_err": round(float(worst_val), 6),
        "mean_iso_err": round(float(np.mean(errs)) if errs else 0.0, 6),
        "worst_leaf": worst_name,  # type: ignore[dict-item]
    }


def _apply_complex_unitary_group_jax(
    leaves: list[Any], grads: list[Any], new_bufs: dict[str, Any], items: list[tuple[int, int, str, str, int]],
    lr_muon: Any, mom: Any,
) -> None:
    """Stacked tangent-space Riemannian `StiefelMuon` + `NS-2` polar retraction for `complex_unitary` (`6` args <= 8)."""
    one_m = 1.0 - mom
    wr_l, wi_l, gr_l, gi_l, br_l, bi_l, splits = [], [], [], [], [], [], []
    for ir, ii, pr_p, pi_p, n_sl in items:
        wr, wi = leaves[ir], leaves[ii]
        gr, gi = grads[ir], grads[ii]
        br, bi = new_bufs[pr_p], new_bufs[pi_p]
        if n_sl == 0:
            wr, wi, gr, gi, br, bi = wr[None], wi[None], gr[None], gi[None], br[None], bi[None]
        wr_l.append(wr)
        wi_l.append(wi)
        gr_l.append(gr)
        gi_l.append(gi)
        br_l.append(br)
        bi_l.append(bi)
        splits.append(max(1, n_sl))

    wr_s, wi_s = jnp.concatenate(wr_l, 0), jnp.concatenate(wi_l, 0)
    gr_s, gi_s = jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0)
    br_s, bi_s = jnp.concatenate(br_l, 0), jnp.concatenate(bi_l, 0)
    flipped = int(wr_s.shape[-2]) < int(wr_s.shape[-1])
    if flipped:
        wr_s, wi_s = jnp.swapaxes(wr_s, -2, -1), -jnp.swapaxes(wi_s, -2, -1)
        gr_s, gi_s = jnp.swapaxes(gr_s, -2, -1), -jnp.swapaxes(gi_s, -2, -1)
        br_s, bi_s = jnp.swapaxes(br_s, -2, -1), -jnp.swapaxes(bi_s, -2, -1)

    # 1. Project ambient gradient & transported momentum onto exact tangent space T_W St(m, n)
    b_raw_r = mom.astype(br_s.dtype) * br_s + one_m.astype(br_s.dtype) * gr_s.astype(br_s.dtype)
    b_raw_i = mom.astype(bi_s.dtype) * bi_s + one_m.astype(bi_s.dtype) * gi_s.astype(bi_s.dtype)
    bt_r, bt_i = _project_complex_tangent_jax(wr_s, wi_s, b_raw_r, b_raw_i)
    g_raw_r = one_m.astype(gr_s.dtype) * gr_s + mom.astype(gr_s.dtype) * bt_r
    g_raw_i = one_m.astype(gi_s.dtype) * gi_s + mom.astype(gi_s.dtype) * bt_i
    gt_r, gt_i = _project_complex_tangent_jax(wr_s, wi_s, g_raw_r, g_raw_i)

    # 2. Polar Express orthogonalization + tangent re-projection (exact T_W direction, ||U||_2 <= 1)
    u0_r, u0_i = _polar_express_complex_jax(gt_r, gt_i)
    ut_r, ut_i = _project_complex_tangent_jax(wr_s, wi_s, u0_r, u0_i)

    # 3. Exact unit-scale tangent step (scale=1.0, WD=0.0) + 2-step Newton-Schulz polar retraction
    lr_dt = jnp.asarray(lr_muon * WAVE107_STIEFEL_UNIT_SCALE, dtype=wr_s.dtype)
    x0_r = wr_s - lr_dt * ut_r.astype(wr_s.dtype)
    x0_i = wi_s - lr_dt * ut_i.astype(wi_s.dtype)
    wn_r, wn_i = _polar_retract_complex_ns2_jax(x0_r, x0_i, WAVE107_STIEFEL_NS_RETRACT_STEPS)
    bt_r, bt_i = _project_complex_tangent_jax(wn_r, wn_i, bt_r, bt_i)
    if flipped:
        wn_r, wn_i = jnp.swapaxes(wn_r, -2, -1), -jnp.swapaxes(wn_i, -2, -1)
        bt_r, bt_i = jnp.swapaxes(bt_r, -2, -1), -jnp.swapaxes(bt_i, -2, -1)

    off = 0
    for (ir, ii, pr_p, pi_p, n_sl), k_sz in zip(items, splits):
        wr_o, wi_o = wn_r[off : off + k_sz], wn_i[off : off + k_sz]
        br_o, bi_o = bt_r[off : off + k_sz], bt_i[off : off + k_sz]
        leaves[ir] = wr_o[0] if n_sl == 0 else wr_o
        leaves[ii] = wi_o[0] if n_sl == 0 else wi_o
        new_bufs[pr_p] = br_o[0] if n_sl == 0 else br_o
        new_bufs[pi_p] = bi_o[0] if n_sl == 0 else bi_o
        off += k_sz


def _apply_complex_free_group_jax(
    leaves: list[Any], grads: list[Any], new_bufs: dict[str, Any], items: list[tuple[int, int, str, str, int, bool]],
    lr_muon: Any, mom: Any,
) -> None:
    """Stacked Euclidean Joint-Complex Polar Express Muon for `complex_free` leaves (`6` args <= 8)."""
    one_m = 1.0 - mom
    gr_l, gi_l, splits = [], [], []
    for ir, ii, pr_p, pi_p, n_sl, flip_t in items:
        br, bi = new_bufs[pr_p], new_bufs[pi_p]
        gr, gi = grads[ir], grads[ii]
        br_n = mom.astype(br.dtype) * br + one_m.astype(br.dtype) * gr.astype(br.dtype)
        bi_n = mom.astype(bi.dtype) * bi + one_m.astype(bi.dtype) * gi.astype(bi.dtype)
        new_bufs[pr_p], new_bufs[pi_p] = br_n, bi_n
        gnr = one_m.astype(gr.dtype) * gr + mom.astype(gr.dtype) * br_n
        gni = one_m.astype(gi.dtype) * gi + mom.astype(gi.dtype) * bi_n
        if n_sl == 0:
            gnr, gni = gnr[None], gni[None]
        if flip_t:
            gnr, gni = jnp.swapaxes(gnr, -2, -1), -jnp.swapaxes(gni, -2, -1)
        gr_l.append(gnr)
        gi_l.append(gni)
        splits.append(max(1, n_sl))

    ur_b, ui_b = _polar_express_complex_jax(jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0))
    off = 0
    for (ir, ii, _, _, n_sl, flip_t), k_sz in zip(items, splits):
        ur_i, ui_i = ur_b[off : off + k_sz], ui_b[off : off + k_sz]
        if flip_t:
            ur_i, ui_i = jnp.swapaxes(ur_i, -2, -1), -jnp.swapaxes(ui_i, -2, -1)
        pr_i, pi_i = leaves[ir], leaves[ii]
        if n_sl == 0:
            pr_i, pi_i = pr_i[None], pi_i[None]
        m_orig, n_orig = int(pr_i.shape[-2]), int(pr_i.shape[-1])
        scale = math.sqrt(max(1.0, float(m_orig) / float(max(1, n_orig))))
        decay_dt = jnp.asarray(1.0, dtype=pr_i.dtype) - jnp.asarray(lr_muon, dtype=pr_i.dtype) * WAVE103_MUON_WD
        lr_step = jnp.asarray(lr_muon * scale, dtype=pr_i.dtype)
        pr_i = pr_i * decay_dt - lr_step * ur_i.astype(pr_i.dtype)
        pi_i = pi_i * decay_dt - lr_step * ui_i.astype(pi_i.dtype)
        leaves[ir] = pr_i[0] if n_sl == 0 else pr_i
        leaves[ii] = pi_i[0] if n_sl == 0 else pi_i
        off += k_sz


def _apply_wave107_riemannian_muon_updates(
    leaves: list[Any], grads: list[Any], muon_buf_dict: dict[str, Any], paths: list[str],
    buckets: dict[str, str], lr_muon: Any, mom: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Apply Wave 107 Riemannian `StiefelMuon` (`unitary`) & Euclidean Muon (`free`) (`7` args <= 8)."""
    new_leaves, new_bufs = list(leaves), dict(muon_buf_dict)
    path_to_idx = {p: i for i, p in enumerate(paths)}
    cu_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int]]] = {}
    cf_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int, bool]]] = {}
    r_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, int]]] = {}

    for idx, p in enumerate(paths):
        bkt, arr = buckets[p], leaves[idx]
        if bkt == "complex_unitary_re":
            p_im = p[:-3] + "_im"
            shp = (int(arr.shape[-2]), int(arr.shape[-1]))
            cu_groups.setdefault(shp, []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0))
        elif bkt == "complex_free_re":
            p_im = p[:-3] + "_im"
            m_d, n_d = int(arr.shape[-2]), int(arr.shape[-1])
            flip_t = m_d > n_d
            canon = (n_d, m_d) if flip_t else (m_d, n_d)
            cf_groups.setdefault(canon, []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0, flip_t))
        elif bkt in ("real_unitary", "real_muon"):
            kind = "unitary" if bkt == "real_unitary" else "free"
            r_groups.setdefault((kind, tuple(arr.shape[-2:])), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))

    for items in cu_groups.values():
        _apply_complex_unitary_group_jax(new_leaves, grads, new_bufs, items, lr_muon, mom)
    for items in cf_groups.values():
        _apply_complex_free_group_jax(new_leaves, grads, new_bufs, items, lr_muon, mom)

    one_m = 1.0 - mom
    for (kind, shp), items in r_groups.items():
        p_l, g_l, b_l, splits = [], [], [], []
        for idx, p_name, n_sl in items:
            p_a, b_a, g_a = new_leaves[idx], new_bufs[p_name], grads[idx]
            if n_sl == 0:
                p_a, b_a, g_a = p_a[None], b_a[None], g_a[None]
            p_l.append(p_a)
            b_l.append(b_a)
            g_l.append(g_a)
            splits.append(max(1, n_sl))
        p_s, b_s, g_s = jnp.concatenate(p_l, 0), jnp.concatenate(b_l, 0), jnp.concatenate(g_l, 0)
        b_raw = mom.astype(b_s.dtype) * b_s + one_m.astype(b_s.dtype) * g_s.astype(b_s.dtype)
        if kind == "unitary":
            flipped = int(p_s.shape[-2]) < int(p_s.shape[-1])
            if flipped:
                p_s, b_raw, g_s = jnp.swapaxes(p_s, -2, -1), jnp.swapaxes(b_raw, -2, -1), jnp.swapaxes(g_s, -2, -1)
            bt = _project_real_tangent_jax(p_s, b_raw)
            gt = _project_real_tangent_jax(p_s, one_m.astype(g_s.dtype) * g_s + mom.astype(g_s.dtype) * bt)
            ut = _project_real_tangent_jax(p_s, _polar_express_real_jax(gt))
            x0 = p_s - jnp.asarray(lr_muon * WAVE107_STIEFEL_UNIT_SCALE, dtype=p_s.dtype) * ut.astype(p_s.dtype)
            pn = _polar_retract_real_ns2_jax(x0, WAVE107_STIEFEL_NS_RETRACT_STEPS)
            bt = _project_real_tangent_jax(pn, bt)
            if flipped:
                pn, bt = jnp.swapaxes(pn, -2, -1), jnp.swapaxes(bt, -2, -1)
        else:
            bt = b_raw
            u_b = _polar_express_real_jax(one_m.astype(g_s.dtype) * g_s + mom.astype(g_s.dtype) * bt)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
            decay_dt = jnp.asarray(1.0, dtype=p_s.dtype) - jnp.asarray(lr_muon, dtype=p_s.dtype) * WAVE103_MUON_WD
            pn = p_s * decay_dt - jnp.asarray(lr_muon * scale, dtype=p_s.dtype) * u_b.astype(p_s.dtype)
        off = 0
        for (idx, p_name, n_sl), k_sz in zip(items, splits):
            po, bo = pn[off : off + k_sz], bt[off : off + k_sz]
            new_leaves[idx] = po[0] if n_sl == 0 else po
            new_bufs[p_name] = bo[0] if n_sl == 0 else bo
            off += k_sz
    return new_leaves, new_bufs


def build_wave107_jax_train_state(
    params: dict[str, Any], model_cfg: Wave106JaxModelConfig, optim_cfg: Wave106JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 107 optimizer state with exact manifold partitioning & LR metadata."""
    c = optim_cfg if optim_cfg is not None else Wave106JaxOptimConfig()
    buckets = partition_wave107_jax_params(params)
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    muon_bufs, adam_ms, adam_vs = {}, {}, {}
    muon_bkts = ("complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon")
    for kp_tuple, leaf in path_leaves:
        path = ".".join(str(getattr(kp, "key", kp)) for kp in kp_tuple)
        bkt = buckets[path]
        if bkt in muon_bkts:
            muon_bufs[path] = jnp.zeros_like(leaf)
        else:
            mv_dt = jnp.float32 if (bkt != "head" or bool(c.head_adam_fp32_mv)) else leaf.dtype
            adam_ms[path] = jnp.zeros(leaf.shape, dtype=mv_dt)
            adam_vs[path] = jnp.zeros(leaf.shape, dtype=mv_dt)
    lrs = resolve_wave106_effective_lrs(model_cfg, c)
    opt_state = {
        "step": jnp.array(0, dtype=jnp.int32),
        "skipped_steps": jnp.array(0, dtype=jnp.int32),
        "muon_buf": muon_bufs,
        "adam_m": adam_ms,
        "adam_v": adam_vs,
    }
    return opt_state, {"buckets": buckets, **lrs}


def _clip_and_sanitize_grads_jax(
    grad_leaves: list[Any], max_norm: float = WAVE107_GLOBAL_GRAD_CLIP_NORM
) -> tuple[list[Any], Any]:
    """Compute `float32` global L2 norm, clip to `max_norm`, and zero non-finite gradients (`2` args <= 8)."""
    g_norm2 = jnp.array(0.0, dtype=jnp.float32)
    for g in grad_leaves:
        gf = g.astype(jnp.float32)
        g_norm2 = g_norm2 + jnp.sum(gf * gf)
    grads_finite = jnp.isfinite(g_norm2)
    safe_norm = jnp.sqrt(jnp.where(grads_finite, g_norm2, 1.0) + 1.0e-12)
    clip_s = jnp.where(grads_finite, jnp.minimum(1.0, float(max_norm) / safe_norm), 0.0)
    clipped = [
        jnp.where(grads_finite, (g.astype(jnp.float32) * clip_s).astype(g.dtype), jnp.zeros_like(g))
        for g in grad_leaves
    ]
    return clipped, grads_finite


def _wave107_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any],
    static_bundle: tuple[Wave106JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 107 Riemannian step body (`6` args <= 8, Rule 5)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave106_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave106_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave106_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (loss_m, xc_m), g_m = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + loss_m, jax.tree_util.tree_map(lambda ga, gm: ga + gm.astype(jnp.float32), carry[1], g_m)), xc_m

    (loss_sum, g_hoist_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    g_hoist_avg = jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_hoist_sum, hoisted_w)
    (grads,) = hoist_vjp(g_hoist_avg)

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    m_frac = jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP))))
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + m_frac * jnp.asarray(
        WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32
    )

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), WAVE107_GLOBAL_GRAD_CLIP_NORM)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    new_leaves, new_muon = _apply_wave107_riemannian_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, buckets, lr_mult * opt_meta["muon_lr"], mom
    )
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt in ("phase", "head", "povm", "scalar", "beta"):
            lr_leaf = (lr_mult * beta_mult * opt_meta["beta"]) if bkt == "beta" else (lr_mult * opt_meta[bkt])
            pn, mn, vn = _adamw_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], new_adam_m[p], new_adam_v[p], step_f, lr_leaf)
            if bkt == "phase":
                pn = jnp.remainder(pn + math.pi, WAVE103_TWO_PI) - math.pi
            new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    all_new_finite = jnp.array(True)
    for lf in new_leaves:
        all_new_finite = all_new_finite & jnp.all(jnp.isfinite(lf))
    all_ok = jnp.isfinite(loss_sum) & grads_finite & all_new_finite

    safe_leaves = [jnp.where(all_ok, n_lf, o_lf) for n_lf, o_lf in zip(new_leaves, leaves)]
    safe_muon = {k: jnp.where(all_ok, new_muon[k], opt_state["muon_buf"][k]) for k in new_muon}
    safe_adam_m = {k: jnp.where(all_ok, new_adam_m[k], opt_state["adam_m"][k]) for k in new_adam_m}
    safe_adam_v = {k: jnp.where(all_ok, new_adam_v[k], opt_state["adam_v"][k]) for k in new_adam_v}
    step_out = jnp.where(all_ok, step_i, opt_state["step"])
    skip_out = opt_state["skipped_steps"] + jnp.where(all_ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32))

    new_params = jax.tree_util.tree_unflatten(treedef, safe_leaves)
    new_opt = {
        "step": step_out,
        "skipped_steps": skip_out,
        "muon_buf": safe_muon,
        "adam_m": safe_adam_m,
        "adam_v": safe_adam_v,
    }
    xc_raw = xc_all[:cap_k] if (cap_k > 0 and xc_all is not None) else jnp.zeros((1,), dtype=jnp.float32)
    xc_cap = jnp.where(all_ok, xc_raw, jnp.zeros_like(xc_raw))
    loss_out = jnp.where(all_ok, loss_sum * inv_ga, jnp.array(0.0, dtype=jnp.float32))
    return new_params, new_opt, loss_out, xc_cap


def make_wave107_jax_train_step(model_cfg: Wave106JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 107 Riemannian step with `donate_argnums=(0, 1)`."""
    cap_k = max(0, int(k_capture))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave107_grad_accum_and_update(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, beta_mult), (model_cfg, opt_meta, cap_k)
        )

    return _train_step
