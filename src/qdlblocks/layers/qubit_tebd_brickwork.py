r"""Intra-Token TEBD / Partial-SWAP Brickwork & MGS2 Truncated Schmidt Splitter (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `TEBDBrickworkLayer`, `TEBDBrickworkConfig`, `MPSRegisterState`, `from_product_registers`,
  `to_single_site_purifications`, `apply_factorized_two_body_unitary`, and
  `mgs2_truncated_schmidt_split` whenever evolving an $M$-register qubit ensemble
  (`(M=32, d_sub=4, chi=4)` or `(M=16, d_sub=16, chi=4)`) with genuine intra-token
  multi-partite entanglement across bounded Matrix Product State (MPS) bond rank $\chi$:
  1. Matrix-free 3-stage split `(re, im)` `bfloat16` contraction of
     $U_{AB} = (U_L \otimes U_R)\,\operatorname{diag}(e^{i\Phi})\,U_{\text{PSWAP}}(\theta)$
     in $O(2 d_{\text{sub}}^3)$ FLOPs without ever materializing a dense $d_{\text{sub}}^2 \times d_{\text{sub}}^2$ gate.
  2. Supports both Joint-Complex `StiefelMuon`-compatible `(u_re, u_im)` unitaries
     (`unitary_mode="stiefel"`) and exact skew-Hermitian Cayley unitaries
     $U = (I - A)(I + A)^{-1}$ (`unitary_mode="cayley"`), computed once per forward in `float32`
     over the tiny `(N_gates, d_sub, d_sub)` parameter tensor and cast to `bfloat16`.
  3. 2-step QR-stabilized Modified Gram-Schmidt (`MGS2`) subspace iteration
     (`bfloat16` GEMMs + `float32` two-pass orthogonalization, warm-started from $A^{[m+1]}$)
     with **zero `torch.linalg.svd`** and **zero `torch.linalg.qr`**, eliminating cuSOLVER stalls
     and $1/(\sigma_i^2 - \sigma_j^2)$ gradient poles at degenerate Schmidt spectra.
  4. Supports `pairing_mode="even_odd"` and `pairing_mode="born_butterfly"` (dynamic
     Born-routed stride-2 butterfly pairing via exact MPS SWAP routing) with `pair_chunk_size`
     micro-chunking so `(M=16, d_sub=16, chi=4)` fits comfortably on `16 GB` GPUs.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- Replaces unentangled product-register blocks and memory-prohibitive $\chi=8, d_{\text{sub}}=16$
  dense contractions with a `100%` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`-free,
  zero-`torch.complex64`, native `bfloat16` MPS brickwork that grows genuine bond entanglement
  (`tebd_chi_eff > 1.15`) while preserving global state norm $\|A\|_F \equiv 1$.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md
# ==============================================================================
DEFAULT_TEBD_NUM_REGISTERS: int = 32
DEFAULT_TEBD_SUBSPACE_DIM: int = 4
DEFAULT_TEBD_BOND_DIM: int = 4
DEFAULT_TEBD_NUM_SWEEPS: int = 1
DEFAULT_TEBD_MGS_ITERS: int = 2
DEFAULT_TEBD_INIT_PSWAP_ANGLE: float = math.pi / 4.0
DEFAULT_TEBD_PAIR_CHUNK_SIZE: int = 16
DEFAULT_TEBD_LARGE_SUBSPACE_CHUNK_SIZE: int = 2
DEFAULT_TEBD_CHECKPOINT_SUBCHUNK_CAP: int = 2
DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD: int = 8
DEFAULT_TEBD_COMPILED_MGS_MAX_COLS: int = 8

TEBD_MGS_ORTH_EPS: float = 1.0e-7
TEBD_MGS_SEED_MIN_NORM: float = 1.0e-3
TEBD_CHOLESKY_PSD_EPS: float = 1.0e-12
TEBD_NORM_EPS: float = 1.0e-7
TEBD_TIKHONOV_REG_LAMBDA: float = 0.25
TEBD_CAYLEY_INIT_STD: float = 0.05
TEBD_PHI_INIT_STD: float = 0.15
TEBD_BORN_ANGLE_GAIN: float = math.pi / 4.0
TEBD_BORN_GATE_FLOOR: float = 0.25

TEBDUnitaryMode = Literal["stiefel", "cayley"]
TEBDPairingMode = Literal["even_odd", "born_butterfly"]


@dataclass(frozen=True)
class TEBDBrickworkConfig:
    """Configuration for `TEBDBrickworkLayer` (matches `PROJECT.md §4.2`)."""

    num_registers: int = DEFAULT_TEBD_NUM_REGISTERS
    subspace_dim: int = DEFAULT_TEBD_SUBSPACE_DIM
    bond_dim: int = DEFAULT_TEBD_BOND_DIM
    num_sweeps: int = DEFAULT_TEBD_NUM_SWEEPS
    mgs_iters: int = DEFAULT_TEBD_MGS_ITERS
    unitary_mode: TEBDUnitaryMode = "cayley"
    pairing_mode: TEBDPairingMode = "even_odd"
    init_pswap_angle: float = DEFAULT_TEBD_INIT_PSWAP_ANGLE
    pair_chunk_size: int | None = None
    pair_checkpoint: bool | None = None


class MPSRegisterState(NamedTuple):
    """Open-boundary MPS state holding `M` complex site tensors as split `(re, im)` lists."""

    sites_re: list[Tensor]
    sites_im: list[Tensor]


@dataclass(frozen=True)
class TEBDBondDiagnostics:
    """Lightweight Schmidt bond telemetry emitted by `TEBDBrickworkLayer.forward`."""

    last_bond_factors_re: list[Tensor]
    last_bond_factors_im: list[Tensor]
    bond_gram_re: list[Tensor]
    bond_gram_im: list[Tensor]
    pswap_angles_rad: Tensor


def _resolve_compute_dtype(tensor: Tensor) -> torch.dtype:
    """Return active autocast GPU dtype if enabled, else `tensor.dtype`."""
    if tensor.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _complex_bmm(
    a_re: Tensor,
    a_im: Tensor,
    b_re: Tensor,
    b_im: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute `(a_re + i a_im) @ (b_re + i b_im)` via 4 real `torch.matmul` calls."""
    out_re = torch.matmul(a_re, b_re) - torch.matmul(a_im, b_im)
    out_im = torch.matmul(a_re, b_im) + torch.matmul(a_im, b_re)
    return out_re, out_im


_DENSE_PROBE_CACHE: dict[tuple[int, int, str], tuple[Tensor, Tensor]] = {}
_COMPILED_MGS2_CHI2 = None
_COMPILED_MGS2_CHI4 = None
_COMPILED_MGS2_GEN = None


def _mgs2_columns_fp32_eager(
    x_re: Tensor,
    x_im: Tensor,
    eps: float = TEBD_MGS_ORTH_EPS,
) -> tuple[Tensor, Tensor]:
    """Eager 2-pass Modified Gram-Schmidt orthonormalization along columns `(..., rows, cols)` in `float32`."""
    xr = x_re.float()
    xi = x_im.float()
    num_cols = xr.size(-1)
    eps_sq_t = xr.new_tensor(eps * eps)
    q_cols_re: list[Tensor] = []
    q_cols_im: list[Tensor] = []

    for col_idx in range(num_cols):
        vr = xr[..., col_idx]
        vi = xi[..., col_idx]
        for _ in range(2):
            for prev_idx in range(col_idx):
                qr_p = q_cols_re[prev_idx]
                qi_p = q_cols_im[prev_idx]
                dot_re = (qr_p * vr + qi_p * vi).sum(dim=-1, keepdim=True)
                dot_im = (qr_p * vi - qi_p * vr).sum(dim=-1, keepdim=True)
                vr = vr - (dot_re * qr_p - dot_im * qi_p)
                vi = vi - (dot_re * qi_p + dot_im * qr_p)
        norm_sq = (vr * vr + vi * vi).sum(dim=-1, keepdim=True)
        inv_norm = torch.rsqrt(torch.maximum(norm_sq, eps_sq_t))
        q_cols_re.append(vr * inv_norm)
        q_cols_im.append(vi * inv_norm)

    return torch.stack(q_cols_re, dim=-1), torch.stack(q_cols_im, dim=-1)


def _mgs2_col_step_unrolled(
    vr: Tensor,
    vi: Tensor,
    q_re_list: list[Tensor],
    q_im_list: list[Tensor],
    eps_sq_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Perform 2-pass MGS orthogonalization of one column against `q_re_list`/`q_im_list`."""
    for _ in range(2):
        for qr_p, qi_p in zip(q_re_list, q_im_list):
            dot_re = (qr_p * vr + qi_p * vi).sum(dim=-1, keepdim=True)
            dot_im = (qr_p * vi - qi_p * vr).sum(dim=-1, keepdim=True)
            vr = vr - (dot_re * qr_p - dot_im * qi_p)
            vi = vi - (dot_re * qi_p + dot_im * qr_p)
    norm_sq = (vr * vr + vi * vi).sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(torch.maximum(norm_sq, eps_sq_t))
    return vr * inv_norm, vi * inv_norm


def _mgs2_columns_chi2_fp32(
    x_re: Tensor,
    x_im: Tensor,
    eps_sq: float = TEBD_MGS_ORTH_EPS * TEBD_MGS_ORTH_EPS,
) -> tuple[Tensor, Tensor]:
    """Unrolled 2-column MGS2 kernel for `(N, rows, 2)` TorchInductor fusion."""
    xr, xi = x_re.float(), x_im.float()
    eps_sq_t = xr.new_tensor(eps_sq)
    v0r, v0i = xr[..., 0], xi[..., 0]
    inv0 = torch.rsqrt(torch.maximum((v0r * v0r + v0i * v0i).sum(dim=-1, keepdim=True), eps_sq_t))
    q0r, q0i = v0r * inv0, v0i * inv0
    q1r, q1i = _mgs2_col_step_unrolled(xr[..., 1], xi[..., 1], [q0r], [q0i], eps_sq_t)
    return torch.stack([q0r, q1r], dim=-1), torch.stack([q0i, q1i], dim=-1)


def _mgs2_columns_chi4_fp32(
    x_re: Tensor,
    x_im: Tensor,
    eps_sq: float = TEBD_MGS_ORTH_EPS * TEBD_MGS_ORTH_EPS,
) -> tuple[Tensor, Tensor]:
    """Unrolled 4-column MGS2 kernel for `(N, rows, 4)` TorchInductor fusion."""
    xr = x_re.float()
    xi = x_im.float()
    eps_sq_t = xr.new_tensor(eps_sq)
    v0r, v0i = xr[..., 0], xi[..., 0]
    n0 = (v0r * v0r + v0i * v0i).sum(dim=-1, keepdim=True)
    inv0 = torch.rsqrt(torch.maximum(n0, eps_sq_t))
    q0r, q0i = v0r * inv0, v0i * inv0
    q1r, q1i = _mgs2_col_step_unrolled(xr[..., 1], xi[..., 1], [q0r], [q0i], eps_sq_t)
    q2r, q2i = _mgs2_col_step_unrolled(xr[..., 2], xi[..., 2], [q0r, q1r], [q0i, q1i], eps_sq_t)
    q3r, q3i = _mgs2_col_step_unrolled(xr[..., 3], xi[..., 3], [q0r, q1r, q2r], [q0i, q1i, q2i], eps_sq_t)
    return torch.stack([q0r, q1r, q2r, q3r], dim=-1), torch.stack([q0i, q1i, q2i, q3i], dim=-1)


def _get_compiled_mgs2(num_cols: int):
    """Lazily create dynamic-shape CUDA Triton-fused MGS2 kernels avoiding multi-rank recompiles."""
    global _COMPILED_MGS2_CHI2, _COMPILED_MGS2_CHI4, _COMPILED_MGS2_GEN
    if num_cols == 2:
        if _COMPILED_MGS2_CHI2 is None:
            _COMPILED_MGS2_CHI2 = torch.compile(_mgs2_columns_chi2_fp32, dynamic=True, fullgraph=True)
        return _COMPILED_MGS2_CHI2
    if num_cols == 4:
        if _COMPILED_MGS2_CHI4 is None:
            _COMPILED_MGS2_CHI4 = torch.compile(_mgs2_columns_chi4_fp32, dynamic=True, fullgraph=True)
        return _COMPILED_MGS2_CHI4
    if _COMPILED_MGS2_GEN is None:
        _COMPILED_MGS2_GEN = torch.compile(_mgs2_columns_fp32_eager, dynamic=True)
    return _COMPILED_MGS2_GEN


def _mgs2_columns_fp32(
    x_re: Tensor,
    x_im: Tensor,
    eps: float = TEBD_MGS_ORTH_EPS,
) -> tuple[Tensor, Tensor]:
    """Orthonormalize columns of `(..., rows, cols)` in `float32` via 2-pass Modified Gram-Schmidt."""
    if (
        x_re.is_cuda
        and x_re.ndim == 3
        and x_re.dtype != torch.float64
        and 2 <= x_re.size(-1) <= DEFAULT_TEBD_COMPILED_MGS_MAX_COLS
        and torch._C._len_torch_dispatch_stack() == 0
        and not torch.compiler.is_compiling()
    ):
        try:
            torch._dynamo.mark_dynamic(x_re, 0)
            torch._dynamo.mark_dynamic(x_re, 1)
            torch._dynamo.mark_dynamic(x_im, 0)
            torch._dynamo.mark_dynamic(x_im, 1)
            fn = _get_compiled_mgs2(x_re.size(-1))
            if x_re.size(-1) in (2, 4):
                return fn(x_re, x_im, eps * eps)
            return fn(x_re, x_im, eps)
        except Exception:
            pass
    return _mgs2_columns_fp32_eager(x_re, x_im, eps=eps)


def _build_dense_probe_basis(
    rows: int,
    cols: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Construct and cache a deterministic dense complex orthonormal probe `(rows, cols)` in `float32`."""
    key = (int(rows), int(cols), str(device))
    cached = _DENSE_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        row_idx = torch.arange(rows, device=device, dtype=torch.float32).unsqueeze(1)
        col_idx = torch.arange(cols, device=device, dtype=torch.float32).unsqueeze(0)
        angles = (2.0 * math.pi / float(max(rows, 1))) * row_idx * (col_idx + 0.5)
        scale = 1.0 / math.sqrt(float(max(rows, 1)))
        p_re = scale * torch.cos(angles)
        p_im = scale * torch.sin(angles)
        basis = _mgs2_columns_fp32_eager(p_re, p_im)
    _DENSE_PROBE_CACHE[key] = basis
    return basis


def _prepare_subspace_seed(
    m_re: Tensor,
    v_init_re: Tensor | None,
    v_init_im: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Prepare orthonormal initial right probe `V_0` `(N_p, n, chi)` in `float32` without rank traps."""
    n_cols = m_re.size(-1)
    if v_init_re is None or v_init_im is None:
        raise ValueError("_prepare_subspace_seed requires v_init_re and v_init_im when called")
    vr = v_init_re.float()
    vi = v_init_im.float()
    chi = vr.size(-1)
    dense_re, dense_im = _build_dense_probe_basis(n_cols, chi, m_re.device)
    dense_re = dense_re.unsqueeze(0).expand_as(vr)
    dense_im = dense_im.unsqueeze(0).expand_as(vi)
    col_norm_sq = (vr * vr + vi * vi).sum(dim=-2, keepdim=True)
    has_support = col_norm_sq >= (TEBD_MGS_SEED_MIN_NORM * TEBD_MGS_SEED_MIN_NORM)
    seed_re = torch.where(has_support, vr, dense_re)
    seed_im = torch.where(has_support, vi, dense_im)
    return _mgs2_columns_fp32(seed_re, seed_im)


def _hermitian_psd_cholesky_factor(
    h_re: Tensor,
    h_im: Tensor,
    eps: float = TEBD_CHOLESKY_PSD_EPS,
) -> tuple[Tensor, Tensor]:
    """Compute rank-safe lower Cholesky factor `S` (`S @ S^H == H`) for tiny `k x k` Hermitian PSD `H`."""
    hr = 0.5 * (h_re.float() + h_re.float().transpose(-1, -2))
    hi = 0.5 * (h_im.float() - h_im.float().transpose(-1, -2))
    dim = hr.size(-1)
    eps_t = hr.new_tensor(eps)
    cols_re: list[Tensor] = []
    cols_im: list[Tensor] = []

    for k in range(dim):
        diag_k = hr[..., k, k]
        valid = diag_k > eps_t
        safe_diag = torch.where(valid, diag_k, eps_t)
        inv_s = torch.where(valid, torch.rsqrt(safe_diag), torch.zeros_like(diag_k)).unsqueeze(-1)
        col_re = hr[..., :, k] * inv_s
        col_im = hi[..., :, k] * inv_s
        cols_re.append(col_re)
        cols_im.append(col_im)
        outer_re = col_re.unsqueeze(-1) * col_re.unsqueeze(-2) + col_im.unsqueeze(-1) * col_im.unsqueeze(-2)
        outer_im = col_im.unsqueeze(-1) * col_re.unsqueeze(-2) - col_re.unsqueeze(-1) * col_im.unsqueeze(-2)
        hr = hr - outer_re
        hi = hi - outer_im

    return torch.stack(cols_re, dim=-1), torch.stack(cols_im, dim=-1)


def _unpack_sites_if_needed(
    sites_re: list[Tensor] | Tensor,
    sites_im: list[Tensor] | Tensor,
) -> tuple[list[Tensor], list[Tensor]]:
    """Normalize `list[Tensor]` or 6D packed `(B, T, M, chi, d_sub, chi)` into per-site lists."""
    if isinstance(sites_re, Tensor) and isinstance(sites_im, Tensor):
        num_m = sites_re.size(2)
        list_re = [sites_re[:, :, m, :1, :, :] if m == 0 else (sites_re[:, :, m, :, :, :1] if m == num_m - 1 else sites_re[:, :, m]) for m in range(num_m)]
        list_im = [sites_im[:, :, m, :1, :, :] if m == 0 else (sites_im[:, :, m, :, :, :1] if m == num_m - 1 else sites_im[:, :, m]) for m in range(num_m)]
        return list_re, list_im
    return list(sites_re), list(sites_im)


def from_product_registers(
    psi_re: Tensor,
    psi_im: Tensor,
    bond_dim: int = DEFAULT_TEBD_BOND_DIM,
) -> MPSRegisterState:
    """Lift product register kets `(B, T, M, d_sub)` into an exact open-boundary MPS of bond rank `bond_dim`."""
    if psi_re.shape != psi_im.shape or psi_re.ndim != 4:
        raise ValueError(f"Expected matching 4D (B, T, M, d_sub) tensors, got {psi_re.shape} vs {psi_im.shape}")
    bsz, seq_t, num_m, d_sub = psi_re.shape
    chi = int(bond_dim)
    if chi < 1:
        raise ValueError(f"bond_dim must be >= 1, got {chi}")

    dt = _resolve_compute_dtype(psi_re)
    pr = psi_re.float()
    pi = psi_im.float()
    norm_sq = (pr * pr + pi * pi).sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(torch.maximum(norm_sq, pr.new_tensor(TEBD_NORM_EPS * TEBD_NORM_EPS)))
    pr = (pr * inv_norm).to(dtype=dt)
    pi = (pi * inv_norm).to(dtype=dt)

    sites_re: list[Tensor] = []
    sites_im: list[Tensor] = []
    for m in range(num_m):
        chi_l = 1 if m == 0 else chi
        chi_r = 1 if m == num_m - 1 else chi
        s_re = pr.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        s_im = pi.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        s_re[:, :, 0, :, 0] = pr[:, :, m, :]
        s_im[:, :, 0, :, 0] = pi[:, :, m, :]
        sites_re.append(s_re)
        sites_im.append(s_im)

    return MPSRegisterState(sites_re=sites_re, sites_im=sites_im)


def _to_real_block_2x2(re_t: Tensor, im_t: Tensor) -> Tensor:
    """Embed split `(..., m, n)` complex matrix into `2m x 2n` real block `[[re, -im], [im, re]]`."""
    return torch.cat([torch.cat([re_t, -im_t], dim=-1), torch.cat([im_t, re_t], dim=-1)], dim=-2)


def compute_mps_transfer_factors(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
    """Compute left and right environment Cholesky factors `(S_L_re, S_L_im, S_R_re, S_R_im)` for all `M` sites."""
    num_m = len(sites_re)
    bsz, seq_t = sites_re[0].shape[:2]
    dev = sites_re[0].device

    if num_m >= 3:
        chi = sites_re[1].size(2)
        d_sub = sites_re[1].size(3)
        uniform_interior = all(
            s.shape == (bsz, seq_t, chi, d_sub, chi) for s in sites_re[1:-1]
        ) and sites_re[0].size(4) == chi and sites_re[-1].size(2) == chi
    else:
        chi, d_sub, uniform_interior = 0, 0, False

    if uniform_interior:
        n_int = num_m - 2
        int_r = torch.stack(sites_re[1:-1], dim=0).float()
        int_i = torch.stack(sites_im[1:-1], dim=0).float()
        # Pre-pack 2x2 real blocks for all interior sites at once (eliminates per-step cat overhead)
        a_l_blk = _to_real_block_2x2(
            int_r.reshape(n_int, bsz, seq_t, chi, d_sub * chi),
            int_i.reshape(n_int, bsz, seq_t, chi, d_sub * chi),
        )
        ah_l_blk = _to_real_block_2x2(
            int_r.reshape(n_int, bsz, seq_t, chi * d_sub, chi).transpose(-1, -2),
            -int_i.reshape(n_int, bsz, seq_t, chi * d_sub, chi).transpose(-1, -2),
        )
        a_r_blk = _to_real_block_2x2(
            int_r.reshape(n_int, bsz, seq_t, chi * d_sub, chi),
            int_i.reshape(n_int, bsz, seq_t, chi * d_sub, chi),
        )
        ah_r_blk = _to_real_block_2x2(
            int_r.reshape(n_int, bsz, seq_t, chi, d_sub * chi).transpose(-1, -2),
            -int_i.reshape(n_int, bsz, seq_t, chi, d_sub * chi).transpose(-1, -2),
        )

        # Boundary steps m=0 (left) and m=M-1 (right)
        a0_r = sites_re[0].float().reshape(bsz, seq_t, d_sub, chi)
        a0_i = sites_im[0].float().reshape(bsz, seq_t, d_sub, chi)
        l_r0 = torch.matmul(a0_r.transpose(-1, -2), a0_r) + torch.matmul(a0_i.transpose(-1, -2), a0_i)
        l_i0 = torch.matmul(a0_r.transpose(-1, -2), a0_i) - torch.matmul(a0_i.transpose(-1, -2), a0_r)
        l_blk = _to_real_block_2x2(l_r0, l_i0)

        am_r = sites_re[-1].float().reshape(bsz, seq_t, chi, d_sub)
        am_i = sites_im[-1].float().reshape(bsz, seq_t, chi, d_sub)
        r_rm = torch.matmul(am_r, am_r.transpose(-1, -2)) + torch.matmul(am_i, am_i.transpose(-1, -2))
        r_im = torch.matmul(am_i, am_r.transpose(-1, -2)) - torch.matmul(am_r, am_i.transpose(-1, -2))
        r_blk = _to_real_block_2x2(r_rm, r_im)

        l_int_blks: list[Tensor] = [l_blk]
        r_int_blks: list[Tensor] = [r_blk]
        for k in range(n_int):
            la = torch.matmul(l_blk, a_l_blk[k])
            la_b = _to_real_block_2x2(
                la[..., :chi, : d_sub * chi].reshape(bsz, seq_t, chi * d_sub, chi),
                la[..., chi:, : d_sub * chi].reshape(bsz, seq_t, chi * d_sub, chi),
            )
            l_blk = torch.matmul(ah_l_blk[k], la_b)
            l_int_blks.append(l_blk)

            rk_idx = n_int - 1 - k
            ar_r = torch.matmul(a_r_blk[rk_idx], r_blk)
            ar_b = _to_real_block_2x2(
                ar_r[..., : chi * d_sub, :chi].reshape(bsz, seq_t, chi, d_sub * chi),
                ar_r[..., chi * d_sub :, :chi].reshape(bsz, seq_t, chi, d_sub * chi),
            )
            r_blk = torch.matmul(ar_b, ah_r_blk[rk_idx])
            r_int_blks.append(r_blk)

        r_int_blks.reverse()
        all_blks = torch.stack(l_int_blks + r_int_blks, dim=0)
        bat_re, bat_im = _hermitian_psd_cholesky_factor(
            all_blks[..., :chi, :chi],
            all_blks[..., chi:, :chi],
        )
        ones_1 = torch.ones((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)
        zeros_1 = torch.zeros((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)
        n_chi = num_m - 1
        sl_re = [ones_1] + [bat_re[k] for k in range(n_chi)]
        sl_im = [zeros_1] + [bat_im[k] for k in range(n_chi)]
        sr_re = [bat_re[n_chi + k] for k in range(n_chi)] + [ones_1]
        sr_im = [bat_im[n_chi + k] for k in range(n_chi)] + [zeros_1]
        return sl_re, sl_im, sr_re, sr_im

    l_mats_re: list[Tensor] = [torch.ones((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)]
    l_mats_im: list[Tensor] = [torch.zeros((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)]
    for m in range(num_m - 1):
        ar = sites_re[m].float()
        ai = sites_im[m].float()
        chi_l, d_m, chi_r = ar.shape[2], ar.shape[3], ar.shape[4]
        lr = l_mats_re[-1]
        li = l_mats_im[-1]
        la_re, la_im = _complex_bmm(lr, li, ar.reshape(bsz, seq_t, chi_l, d_m * chi_r), ai.reshape(bsz, seq_t, chi_l, d_m * chi_r))
        la_re = la_re.reshape(bsz, seq_t, chi_l * d_m, chi_r)
        la_im = la_im.reshape(bsz, seq_t, chi_l * d_m, chi_r)
        ar_m = ar.reshape(bsz, seq_t, chi_l * d_m, chi_r).transpose(-1, -2)
        ai_m = -ai.reshape(bsz, seq_t, chi_l * d_m, chi_r).transpose(-1, -2)
        l_next_re, l_next_im = _complex_bmm(ar_m, ai_m, la_re, la_im)
        l_mats_re.append(l_next_re)
        l_mats_im.append(l_next_im)

    r_mats_re: list[Tensor] = [torch.empty(0, device=dev) for _ in range(num_m)]
    r_mats_im: list[Tensor] = [torch.empty(0, device=dev) for _ in range(num_m)]
    r_mats_re[-1] = torch.ones((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)
    r_mats_im[-1] = torch.zeros((bsz, seq_t, 1, 1), device=dev, dtype=torch.float32)
    for m in range(num_m - 1, 0, -1):
        ar = sites_re[m].float()
        ai = sites_im[m].float()
        chi_l, d_m, chi_r = ar.shape[2], ar.shape[3], ar.shape[4]
        rr = r_mats_re[m]
        ri = r_mats_im[m]
        ar_r_re, ar_r_im = _complex_bmm(ar.reshape(bsz, seq_t, chi_l * d_m, chi_r), ai.reshape(bsz, seq_t, chi_l * d_m, chi_r), rr, ri)
        ar_r_re = ar_r_re.reshape(bsz, seq_t, chi_l, d_m * chi_r)
        ar_r_im = ar_r_im.reshape(bsz, seq_t, chi_l, d_m * chi_r)
        ah_re = ar.reshape(bsz, seq_t, chi_l, d_m * chi_r).transpose(-1, -2)
        ah_im = -ai.reshape(bsz, seq_t, chi_l, d_m * chi_r).transpose(-1, -2)
        r_prev_re, r_prev_im = _complex_bmm(ar_r_re, ar_r_im, ah_re, ah_im)
        r_mats_re[m - 1] = r_prev_re
        r_mats_im[m - 1] = r_prev_im

    sl_re: list[Tensor] = []
    sl_im: list[Tensor] = []
    sr_re: list[Tensor] = []
    sr_im: list[Tensor] = []
    for m in range(num_m):
        fl_re, fl_im = _hermitian_psd_cholesky_factor(l_mats_re[m], l_mats_im[m])
        fr_re, fr_im = _hermitian_psd_cholesky_factor(r_mats_re[m], r_mats_im[m])
        sl_re.append(fl_re)
        sl_im.append(fl_im)
        sr_re.append(fr_re)
        sr_im.append(fr_im)
    return sl_re, sl_im, sr_re, sr_im


def _contract_site_purifications_batch(
    ar: Tensor,
    ai: Tensor,
    sl_r: Tensor,
    sl_i: Tensor,
    sr_r: Tensor,
    sr_i: Tensor,
    max_r_env: int,
) -> tuple[Tensor, Tensor]:
    """Contract `(..., chi_l, d_sub, chi_r)` MPS sites with `(S_L, S_R)` into normalized `(..., d_sub, max_r_env)`."""
    prefix = ar.shape[:-3]
    chi_l, d_sub, chi_r = ar.shape[-3], ar.shape[-2], ar.shape[-1]
    sl_h_re = sl_r.transpose(-1, -2)
    sl_h_im = -sl_i.transpose(-1, -2)
    la_re, la_im = _complex_bmm(
        sl_h_re,
        sl_h_im,
        ar.reshape(*prefix, chi_l, d_sub * chi_r),
        ai.reshape(*prefix, chi_l, d_sub * chi_r),
    )
    psi_re, psi_im = _complex_bmm(
        la_re.reshape(*prefix, chi_l * d_sub, chi_r),
        la_im.reshape(*prefix, chi_l * d_sub, chi_r),
        sr_r,
        sr_i,
    )
    psi_re = psi_re.reshape(*prefix, chi_l, d_sub, chi_r).permute(*range(len(prefix)), len(prefix) + 1, len(prefix), len(prefix) + 2).reshape(*prefix, d_sub, chi_l * chi_r)
    psi_im = psi_im.reshape(*prefix, chi_l, d_sub, chi_r).permute(*range(len(prefix)), len(prefix) + 1, len(prefix), len(prefix) + 2).reshape(*prefix, d_sub, chi_l * chi_r)

    n_sq = (psi_re * psi_re + psi_im * psi_im).sum(dim=(-2, -1), keepdim=True)
    inv_n = torch.rsqrt(torch.maximum(n_sq, psi_re.new_tensor(TEBD_NORM_EPS * TEBD_NORM_EPS)))
    psi_re = psi_re * inv_n
    psi_im = psi_im * inv_n
    if chi_l * chi_r < max_r_env:
        pad_len = max_r_env - (chi_l * chi_r)
        pad = psi_re.new_zeros((*prefix, d_sub, pad_len))
        psi_re = torch.cat([psi_re, pad], dim=-1)
        psi_im = torch.cat([psi_im, pad], dim=-1)
    return psi_re, psi_im


def to_single_site_purifications(
    sites_re: list[Tensor] | Tensor,
    sites_im: list[Tensor] | Tensor,
    transfers: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] | None = None,
) -> tuple[Tensor, Tensor]:
    """Contract exact MPS environments into per-register purifications `(B, T, M, d_sub, r_env)`."""
    list_re, list_im = _unpack_sites_if_needed(sites_re, sites_im)
    num_m = len(list_re)
    bsz, seq_t, _, d_sub, _ = list_re[0].shape
    out_dtype = _resolve_compute_dtype(list_re[0])
    sl_re, sl_im, sr_re, sr_im = transfers if transfers is not None else compute_mps_transfer_factors(list_re, list_im)
    max_r_env = max(ar.size(2) * ar.size(4) for ar in list_re)

    if num_m >= 3 and all(s.shape == list_re[1].shape for s in list_re[1:-1]):
        p0_r, p0_i = _contract_site_purifications_batch(
            list_re[0].float(), list_im[0].float(), sl_re[0], sl_im[0], sr_re[0], sr_im[0], max_r_env
        )
        pm_r, pm_i = _contract_site_purifications_batch(
            torch.stack(list_re[1:-1], dim=2).float(),
            torch.stack(list_im[1:-1], dim=2).float(),
            torch.stack(sl_re[1:-1], dim=2),
            torch.stack(sl_im[1:-1], dim=2),
            torch.stack(sr_re[1:-1], dim=2),
            torch.stack(sr_im[1:-1], dim=2),
            max_r_env,
        )
        pl_r, pl_i = _contract_site_purifications_batch(
            list_re[-1].float(), list_im[-1].float(), sl_re[-1], sl_im[-1], sr_re[-1], sr_im[-1], max_r_env
        )
        stacked_re = torch.cat([p0_r.unsqueeze(2), pm_r, pl_r.unsqueeze(2)], dim=2).to(dtype=out_dtype)
        stacked_im = torch.cat([p0_i.unsqueeze(2), pm_i, pl_i.unsqueeze(2)], dim=2).to(dtype=out_dtype)
        return stacked_re, stacked_im

    purifs_re: list[Tensor] = []
    purifs_im: list[Tensor] = []
    for m in range(num_m):
        psi_re, psi_im = _contract_site_purifications_batch(
            list_re[m].float(), list_im[m].float(), sl_re[m], sl_im[m], sr_re[m], sr_im[m], max_r_env
        )
        purifs_re.append(psi_re)
        purifs_im.append(psi_im)

    stacked_re = torch.stack(purifs_re, dim=2).to(dtype=out_dtype)
    stacked_im = torch.stack(purifs_im, dim=2).to(dtype=out_dtype)
    return stacked_re, stacked_im


def apply_factorized_two_body_unitary(
    theta_re: Tensor,
    theta_im: Tensor,
    u_l_re: Tensor,
    u_l_im: Tensor,
    u_r_re: Tensor,
    u_r_im: Tensor,
    phi_diag: Tensor,
    pswap_theta: Tensor | float,
) -> tuple[Tensor, Tensor]:
    """Apply matrix-free $U_{AB} = (U_L \\otimes U_R)\\operatorname{diag}(e^{i\\Phi})U_{\\text{PSWAP}}(\\theta)$ in `O(2 d_sub^3)`.

    Args:
        theta_re, theta_im: Split `(re, im)` 2-site tensors with `(..., chi_L, d_sub, d_sub, chi_R)`.
        u_l_re, u_l_im: Local left unitary `(d_sub, d_sub)` or pair-batched `(N_p, d_sub, d_sub)`.
        u_r_re, u_r_im: Local right unitary `(d_sub, d_sub)` or pair-batched `(N_p, d_sub, d_sub)`.
        phi_diag: Controlled-phase angle tensor `(d_sub, d_sub)` or pair-batched `(N_p, d_sub, d_sub)`.
        pswap_theta: Partial-SWAP angle (scalar or broadcastable tensor).
    """
    compute_dtype = _resolve_compute_dtype(theta_re)
    tr = theta_re.to(dtype=compute_dtype)
    ti = theta_im.to(dtype=compute_dtype)

    if isinstance(pswap_theta, Tensor):
        ang = pswap_theta.float()
        while ang.ndim < tr.ndim:
            ang = ang.unsqueeze(-1)
        c_sw = torch.cos(ang).to(dtype=compute_dtype)
        s_sw = torch.sin(ang).to(dtype=compute_dtype)
    else:
        c_sw = math.cos(float(pswap_theta))
        s_sw = math.sin(float(pswap_theta))

    # Stage 1: Partial-SWAP U_PSWAP(theta) = cos(theta)*I + i*sin(theta)*SWAP on axes (-3, -2)
    tr_sw = tr.transpose(-3, -2)
    ti_sw = ti.transpose(-3, -2)
    t1_re = c_sw * tr - s_sw * ti_sw
    t1_im = c_sw * ti + s_sw * tr_sw

    # Stage 2: Controlled-phase diag(exp(i * phi_diag)) along (d_sub, d_sub)
    phi_f = phi_diag.float()
    p_re = torch.cos(phi_f).to(dtype=compute_dtype).unsqueeze(-1)
    p_im = torch.sin(phi_f).to(dtype=compute_dtype).unsqueeze(-1)
    if phi_diag.ndim == 3 and tr.ndim >= 5:
        p_re = p_re.unsqueeze(-4)
        p_im = p_im.unsqueeze(-4)
    while p_re.ndim < t1_re.ndim:
        p_re = p_re.unsqueeze(0)
        p_im = p_im.unsqueeze(0)
    t2_re = p_re * t1_re - p_im * t1_im
    t2_im = p_re * t1_im + p_im * t1_re

    # Stage 3: Local unitaries (U_L x U_R) via factored O(2 * d_sub^3) contractions
    ul_r, ul_i = u_l_re.to(dtype=compute_dtype), u_l_im.to(dtype=compute_dtype)
    ur_r, ur_i = u_r_re.to(dtype=compute_dtype), u_r_im.to(dtype=compute_dtype)
    d_sub, chi_r = tr.size(-3), tr.size(-1)
    if tr.ndim == 7 and ul_r.ndim == 3 and ur_r.ndim == 3 and ul_r.size(0) == tr.size(2) and ur_r.size(0) == tr.size(2):
        bsz, seq_t, chunk_len, chi_l = tr.shape[:4]
        n_l = bsz * seq_t * chi_l * d_sub * chi_r
        xl_r = t2_re.permute(2, 4, 0, 1, 3, 5, 6).reshape(chunk_len, d_sub, n_l)
        xl_i = t2_im.permute(2, 4, 0, 1, 3, 5, 6).reshape(chunk_len, d_sub, n_l)
        yl_r, yl_i = _complex_bmm(ul_r, ul_i, xl_r, xl_i)
        xr_r = yl_r.view(chunk_len, d_sub, bsz, seq_t, chi_l, d_sub, chi_r).permute(0, 5, 1, 2, 3, 4, 6).reshape(chunk_len, d_sub, n_l)
        xr_i = yl_i.view(chunk_len, d_sub, bsz, seq_t, chi_l, d_sub, chi_r).permute(0, 5, 1, 2, 3, 4, 6).reshape(chunk_len, d_sub, n_l)
        yr_r, yr_i = _complex_bmm(ur_r, ur_i, xr_r, xr_i)
        out_re = yr_r.view(chunk_len, d_sub, d_sub, bsz, seq_t, chi_l, chi_r).permute(3, 4, 0, 5, 2, 1, 6).contiguous()
        out_im = yr_i.view(chunk_len, d_sub, d_sub, bsz, seq_t, chi_l, chi_r).permute(3, 4, 0, 5, 2, 1, 6).contiguous()
        return out_re, out_im

    # General N-D fallback: Apply U_L on axis -3, then U_R on axis -2
    leading = t2_re.shape[:-3]
    x_l_re, x_l_im = t2_re.reshape(*leading, d_sub, d_sub * chi_r), t2_im.reshape(*leading, d_sub, d_sub * chi_r)
    if ul_r.ndim == 3 and x_l_re.ndim >= 4:
        ul_r, ul_i = ul_r.unsqueeze(-3), ul_i.unsqueeze(-3)
    while ul_r.ndim < x_l_re.ndim:
        ul_r, ul_i = ul_r.unsqueeze(0), ul_i.unsqueeze(0)
    y_l_re, y_l_im = _complex_bmm(ul_r, ul_i, x_l_re, x_l_im)

    y_r_in_re = y_l_re.reshape(*leading[:-1], leading[-1] * d_sub, d_sub, chi_r)
    y_r_in_im = y_l_im.reshape(*leading[:-1], leading[-1] * d_sub, d_sub, chi_r)
    if ur_r.ndim == 3 and y_r_in_re.ndim >= 4:
        ur_r, ur_i = ur_r.unsqueeze(-3), ur_i.unsqueeze(-3)
    while ur_r.ndim < y_r_in_re.ndim:
        ur_r, ur_i = ur_r.unsqueeze(0), ur_i.unsqueeze(0)
    out_re, out_im = _complex_bmm(ur_r, ur_i, y_r_in_re, y_r_in_im)
    return out_re.reshape_as(tr), out_im.reshape_as(ti)


def _tikhonov_inv_hermitian(
    bbh_re: Tensor,
    bbh_im: Tensor,
    lam: float = TEBD_TIKHONOV_REG_LAMBDA,
) -> tuple[Tensor, Tensor]:
    """Invert `(N, k, k)` Hermitian PSD `B B^H + lam I` analytically (`k<=2`) or via `2k x 2k` SPD solve."""
    acc_dtype = torch.float64 if bbh_re.dtype == torch.float64 else torch.float32
    hr_raw, hi_raw = bbh_re.to(dtype=acc_dtype), bbh_im.to(dtype=acc_dtype)
    k = hr_raw.size(-1)
    if k == 1:
        inv00 = 1.0 / (hr_raw + lam)
        return inv00, torch.zeros_like(inv00)
    if k == 2:
        a, d = hr_raw[:, 0, 0] + lam, hr_raw[:, 1, 1] + lam
        br = 0.5 * (hr_raw[:, 0, 1] + hr_raw[:, 1, 0])
        bi = 0.5 * (hi_raw[:, 0, 1] - hi_raw[:, 1, 0])
        inv_det = 1.0 / (a * d - (br * br + bi * bi))
        inv_re, inv_im = torch.empty_like(hr_raw), torch.empty_like(hi_raw)
        inv_re[:, 0, 0], inv_re[:, 1, 1] = d * inv_det, a * inv_det
        inv_re[:, 0, 1] = inv_re[:, 1, 0] = -br * inv_det
        inv_im[:, 0, 0] = inv_im[:, 1, 1] = 0.0
        inv_im[:, 0, 1], inv_im[:, 1, 0] = -bi * inv_det, bi * inv_det
        return inv_re, inv_im
    eye_k = torch.eye(k, device=hr_raw.device, dtype=acc_dtype)
    h_re = 0.5 * (hr_raw + hr_raw.transpose(-1, -2)) + lam * eye_k
    h_im = 0.5 * (hi_raw - hi_raw.transpose(-1, -2))
    mat_2k = _to_real_block_2x2(h_re, h_im)
    rhs = torch.eye(2 * k, device=hr_raw.device, dtype=acc_dtype).unsqueeze(0).expand(hr_raw.size(0), 2 * k, 2 * k)
    inv_2k = torch.linalg.solve(mat_2k, rhs)
    return inv_2k[:, :k, :k], inv_2k[:, k:, :k]


def mgs2_truncated_schmidt_split(
    m_re: Tensor,
    m_im: Tensor,
    chi: int,
    v_init_re: Tensor | None = None,
    v_init_im: Tensor | None = None,
    iters: int = DEFAULT_TEBD_MGS_ITERS,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Split `(..., m, n)` 2-site matrix via `no_grad` MGS2 + Tikhonov normal-space STE (`0` SVD/QR, `0` poles).

    Returns `(q_re, q_im, b_re, b_im)` where `q` `(..., m, chi)` is left-isometric,
    `b` `(..., chi, n)` holds the renormalized right site + Schmidt weights (`||b||_F = 1`),
    and `b @ b^H` equals the exact `chi x chi` squared Schmidt spectrum.
    """
    compute_dtype = _resolve_compute_dtype(m_re)
    acc_dtype = torch.float64 if m_re.dtype == torch.float64 else torch.float32
    orig_prefix = m_re.shape[:-2]
    m_rows, n_cols = m_re.size(-2), m_re.size(-1)
    mr = m_re.reshape(-1, m_rows, n_cols).to(dtype=compute_dtype)
    mi = m_im.reshape(-1, m_rows, n_cols).to(dtype=compute_dtype)
    num_items = mr.size(0)
    k_rank = min(int(chi), m_rows, n_cols)

    with torch.no_grad():
        mr_d = mr.detach()
        mi_d = mi.detach()
        if v_init_re is not None and v_init_im is not None:
            vr_in = v_init_re.detach().reshape(num_items, n_cols, -1)[..., :k_rank]
            vi_in = v_init_im.detach().reshape(num_items, n_cols, -1)[..., :k_rank]
            v_re_f, v_im_f = _prepare_subspace_seed(mr_d, vr_in, vi_in)
        else:
            b_re, b_im = _build_dense_probe_basis(n_cols, k_rank, mr.device)
            v_re_f = b_re.unsqueeze(0).expand(num_items, n_cols, k_rank)
            v_im_f = b_im.unsqueeze(0).expand(num_items, n_cols, k_rank)

        mr_dt = mr_d.transpose(-1, -2)
        mi_dt = -mi_d.transpose(-1, -2)
        q_re_f = mr.new_zeros((num_items, m_rows, k_rank), dtype=torch.float32)
        q_im_f = mr.new_zeros((num_items, m_rows, k_rank), dtype=torch.float32)
        for _ in range(max(1, int(iters))):
            y_re, y_im = _complex_bmm(mr_d, mi_d, v_re_f.to(dtype=compute_dtype), v_im_f.to(dtype=compute_dtype))
            q_re_f, q_im_f = _mgs2_columns_fp32(y_re, y_im)
            z_re, z_im = _complex_bmm(mr_dt, mi_dt, q_re_f.to(dtype=compute_dtype), q_im_f.to(dtype=compute_dtype))
            v_re_f, v_im_f = _mgs2_columns_fp32(z_re, z_im)

    q_sg_re = q_re_f.to(dtype=compute_dtype)
    q_sg_im = q_im_f.to(dtype=compute_dtype)
    qh_sg_re = q_sg_re.transpose(-1, -2)
    qh_sg_im = -q_sg_im.transpose(-1, -2)

    # Differentiable projection B_bond = Q_sg^H @ M and unit-norm renormalization in acc_dtype
    b_re, b_im = _complex_bmm(qh_sg_re, qh_sg_im, mr, mi)
    bf_re = b_re.to(dtype=acc_dtype)
    bf_im = b_im.to(dtype=acc_dtype)
    b_norm_sq = (bf_re * bf_re + bf_im * bf_im).sum(dim=(-2, -1), keepdim=True)
    inv_b = torch.rsqrt(torch.maximum(b_norm_sq, bf_re.new_tensor(TEBD_NORM_EPS * TEBD_NORM_EPS)))
    b_norm_re = (bf_re * inv_b).to(dtype=compute_dtype)
    b_norm_im = (bf_im * inv_b).to(dtype=compute_dtype)

    # Tikhonov normal-space STE bridge for Q: (I - Q_sg Q_sg^H) M B_sg^H (B_sg B_sg^H + lam I)^{-1}
    with torch.no_grad():
        bs_re = b_norm_re.detach().to(dtype=acc_dtype)
        bs_im = b_norm_im.detach().to(dtype=acc_dtype)
        bsh_re = bs_re.transpose(-1, -2)
        bsh_im = -bs_im.transpose(-1, -2)
        bbh_re, bbh_im = _complex_bmm(bs_re, bs_im, bsh_re, bsh_im)
        inv_re, inv_im = _tikhonov_inv_hermitian(bbh_re, bbh_im, lam=TEBD_TIKHONOV_REG_LAMBDA)
        r_re, r_im = _complex_bmm(bsh_re, bsh_im, inv_re, inv_im)
        r_re = r_re.to(dtype=compute_dtype)
        r_im = r_im.to(dtype=compute_dtype)

    x_re, x_im = _complex_bmm(mr, mi, r_re, r_im)
    qhx_re, qhx_im = _complex_bmm(qh_sg_re, qh_sg_im, x_re, x_im)
    par_re, par_im = _complex_bmm(q_sg_re, q_sg_im, qhx_re, qhx_im)
    br_re = x_re - par_re
    br_im = x_im - par_im
    q_diff_re = q_sg_re + (br_re - br_re.detach())
    q_diff_im = q_sg_im + (br_im - br_im.detach())

    q_out_re = q_diff_re.reshape(*orig_prefix, m_rows, k_rank)
    q_out_im = q_diff_im.reshape(*orig_prefix, m_rows, k_rank)
    b_out_re = b_norm_re.reshape(*orig_prefix, k_rank, n_cols)
    b_out_im = b_norm_im.reshape(*orig_prefix, k_rank, n_cols)

    if k_rank < int(chi):
        pad_q = q_out_re.new_zeros((*orig_prefix, m_rows, int(chi) - k_rank))
        pad_b = b_out_re.new_zeros((*orig_prefix, int(chi) - k_rank, n_cols))
        q_out_re = torch.cat([q_out_re, pad_q], dim=-1)
        q_out_im = torch.cat([q_out_im, pad_q], dim=-1)
        b_out_re = torch.cat([b_out_re, pad_b], dim=-2)
        b_out_im = torch.cat([b_out_im, pad_b], dim=-2)

    return q_out_re, q_out_im, b_out_re, b_out_im


def _cayley_unitaries_from_raw(
    raw_re: Tensor,
    raw_im: Tensor,
    compute_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Compute exact $U = (I - A)(I + A)^{-1}$ from raw `(N_g, d, d)` in `fp32` without `complex64`."""
    d_sub = raw_re.size(-1)
    n_gates = raw_re.size(0)
    wr = raw_re.float()
    wi = raw_im.float()
    a_re = 0.5 * (wr - wr.transpose(-1, -2))
    a_im = 0.5 * (wi + wi.transpose(-1, -2))
    eye_d = torch.eye(d_sub, device=wr.device, dtype=torch.float32).unsqueeze(0).expand(n_gates, d_sub, d_sub)

    # Real 2d x 2d embedding M(I + A) and M(I - A)
    plus_re = eye_d + a_re
    minus_re = eye_d - a_re
    m_plus = torch.cat(
        [torch.cat([plus_re, -a_im], dim=-1), torch.cat([a_im, plus_re], dim=-1)],
        dim=-2,
    )
    m_minus = torch.cat(
        [torch.cat([minus_re, a_im], dim=-1), torch.cat([-a_im, minus_re], dim=-1)],
        dim=-2,
    )
    # U = (I - A)(I + A)^{-1} => M_U^T = solve(M_plus^T, M_minus^T)
    m_u = torch.linalg.solve(m_plus.transpose(-1, -2), m_minus.transpose(-1, -2)).transpose(-1, -2)
    u_re = m_u[:, :d_sub, :d_sub].to(dtype=compute_dtype)
    u_im = m_u[:, d_sub:, :d_sub].to(dtype=compute_dtype)
    return u_re, u_im


class TEBDBrickworkLayer(nn.Module):
    """Intra-token MPS TEBD / Partial-SWAP brickwork layer (`Wave 91` / `EXPERIMENT_PLAN_112.md`)."""

    def __init__(self, cfg: TEBDBrickworkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bond_dim = int(cfg.bond_dim)
        self.num_sweeps = int(cfg.num_sweeps)
        self.mgs_iters = int(cfg.mgs_iters)
        self.unitary_mode = cfg.unitary_mode
        self.pairing_mode = cfg.pairing_mode
        default_chunk = (
            DEFAULT_TEBD_LARGE_SUBSPACE_CHUNK_SIZE
            if self.subspace_dim >= DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD
            else DEFAULT_TEBD_PAIR_CHUNK_SIZE
        )
        self.pair_chunk_size = max(
            1, int(cfg.pair_chunk_size if cfg.pair_chunk_size is not None else default_chunk)
        )
        self.pair_checkpoint = (
            bool(cfg.pair_checkpoint)
            if cfg.pair_checkpoint is not None
            else (self.subspace_dim >= DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD)
        )

        if self.num_registers < 2:
            raise ValueError(f"num_registers must be >= 2, got {self.num_registers}")
        if self.unitary_mode not in ("stiefel", "cayley"):
            raise ValueError(f"Unsupported unitary_mode: {self.unitary_mode!r}")
        if self.pairing_mode not in ("even_odd", "born_butterfly"):
            raise ValueError(f"Unsupported pairing_mode: {self.pairing_mode!r}")

        self.even_pairs: list[tuple[int, int]] = [
            (m, m + 1) for m in range(0, self.num_registers - 1, 2)
        ]
        self.odd_pairs: list[tuple[int, int]] = [
            (m, m + 1) for m in range(1, self.num_registers - 1, 2)
        ]
        self.num_even = len(self.even_pairs)
        self.num_odd = len(self.odd_pairs)
        self.num_butterfly = (
            2 * (self.num_registers // 4)
            if (self.pairing_mode == "born_butterfly" and self.num_registers >= 4)
            else 0
        )
        self.num_gates = self.num_even + self.num_odd + self.num_butterfly

        d_sub = self.subspace_dim
        self.pswap_angles = nn.Parameter(
            torch.full((self.num_gates,), float(cfg.init_pswap_angle), dtype=torch.float32)
        )
        self.phi_diag = nn.Parameter(
            TEBD_PHI_INIT_STD * torch.randn(self.num_gates, d_sub, d_sub, dtype=torch.float32)
        )
        if self.unitary_mode == "stiefel":
            u_l_re, u_l_im = self._init_haar_unitary_stack(self.num_gates, d_sub)
            u_r_re, u_r_im = self._init_haar_unitary_stack(self.num_gates, d_sub)
            self.u_l_re = nn.Parameter(u_l_re)
            self.u_l_im = nn.Parameter(u_l_im)
            self.u_r_re = nn.Parameter(u_r_re)
            self.u_r_im = nn.Parameter(u_r_im)
        else:
            self.cayley_l_re = nn.Parameter(
                TEBD_CAYLEY_INIT_STD * torch.randn(self.num_gates, d_sub, d_sub, dtype=torch.float32)
            )
            self.cayley_l_im = nn.Parameter(
                TEBD_CAYLEY_INIT_STD * torch.randn(self.num_gates, d_sub, d_sub, dtype=torch.float32)
            )
            self.cayley_r_re = nn.Parameter(
                TEBD_CAYLEY_INIT_STD * torch.randn(self.num_gates, d_sub, d_sub, dtype=torch.float32)
            )
            self.cayley_r_im = nn.Parameter(
                TEBD_CAYLEY_INIT_STD * torch.randn(self.num_gates, d_sub, d_sub, dtype=torch.float32)
            )

        self._register_eye_buf(d_sub)

    def _register_eye_buf(self, d_sub: int) -> None:
        """Register identity and zero phase buffers for exact MPS SWAP steps."""
        self.register_buffer("eye_d", torch.eye(d_sub, dtype=torch.float32), persistent=False)
        self.register_buffer("zero_d", torch.zeros((d_sub, d_sub), dtype=torch.float32), persistent=False)

    @staticmethod
    def _init_haar_unitary_stack(num_gates: int, d_sub: int) -> tuple[Tensor, Tensor]:
        """Initialize `(num_gates, d_sub, d_sub)` Haar-like complex unitaries via MGS2 (no QR)."""
        g_re = torch.randn(num_gates, d_sub, d_sub, dtype=torch.float32)
        g_im = torch.randn(num_gates, d_sub, d_sub, dtype=torch.float32)
        return _mgs2_columns_fp32(g_re, g_im)

    def _resolve_gate_unitaries(
        self, compute_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return `(u_l_re, u_l_im, u_r_re, u_r_im)` of shape `(num_gates, d_sub, d_sub)` in `compute_dtype`."""
        if self.unitary_mode == "stiefel":
            return (
                self.u_l_re.to(dtype=compute_dtype),
                self.u_l_im.to(dtype=compute_dtype),
                self.u_r_re.to(dtype=compute_dtype),
                self.u_r_im.to(dtype=compute_dtype),
            )
        ul_re, ul_im = _cayley_unitaries_from_raw(self.cayley_l_re, self.cayley_l_im, compute_dtype)
        ur_re, ur_im = _cayley_unitaries_from_raw(self.cayley_r_re, self.cayley_r_im, compute_dtype)
        return ul_re, ul_im, ur_re, ur_im

    def _run_pair_chunk(
        self,
        a_pair: tuple[Tensor, Tensor],
        b_pair: tuple[Tensor, Tensor],
        u_l_pair: tuple[Tensor, Tensor] | None,
        u_r_pair: tuple[Tensor, Tensor] | None,
        phi_c: Tensor | None,
        pswap_c: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Contract, apply 2-body unitary (or fast SWAP), and MGS2-split one chunk of pairs `(<= 8` args)."""
        a_re, a_im = a_pair
        b_re, b_im = b_pair
        bsz, seq_t, chunk_len, chi_l, d_sub, chi_mid = a_re.shape
        chi_r = b_re.size(-1)

        a_m_re = a_re.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, chi_mid)
        a_m_im = a_im.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, chi_mid)
        b_m_re = b_re.reshape(bsz, seq_t, chunk_len, chi_mid, d_sub * chi_r)
        b_m_im = b_im.reshape(bsz, seq_t, chunk_len, chi_mid, d_sub * chi_r)
        th_re, th_im = _complex_bmm(a_m_re, a_m_im, b_m_re, b_m_im)
        th_re = th_re.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, d_sub, chi_r)
        th_im = th_im.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, d_sub, chi_r)

        if u_l_pair is None or u_r_pair is None or phi_c is None or pswap_c is None:
            th_re, th_im = -th_im.transpose(-3, -2), th_re.transpose(-3, -2)
        else:
            th_re, th_im = apply_factorized_two_body_unitary(
                th_re, th_im, u_l_pair[0], u_l_pair[1], u_r_pair[0], u_r_pair[1], phi_c, pswap_c
            )

        # Warm-start MGS2 from right site B_{m+1}: (B, T, C, chi_mid, d_sub*chi_R) -> (..., d_sub*chi_R, chi_mid)
        v_seed_re = b_m_re.transpose(-1, -2)
        v_seed_im = b_m_im.transpose(-1, -2)
        mat_re = th_re.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, d_sub * chi_r)
        mat_im = th_im.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, d_sub * chi_r)
        q_re, q_im, bond_re, bond_im = mgs2_truncated_schmidt_split(
            mat_re,
            mat_im,
            self.bond_dim,
            v_init_re=v_seed_re,
            v_init_im=v_seed_im,
            iters=self.mgs_iters,
        )

        eff_chi = bond_re.size(-2)
        q_sites_re = q_re.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, eff_chi)
        q_sites_im = q_im.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, eff_chi)
        b_sites_re = bond_re.reshape(bsz, seq_t, chunk_len, eff_chi, d_sub, chi_r)
        b_sites_im = bond_im.reshape(bsz, seq_t, chunk_len, eff_chi, d_sub, chi_r)
        return q_sites_re, q_sites_im, b_sites_re, b_sites_im, bond_re, bond_im

    def _apply_disjoint_pair_batch(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        pairs: list[tuple[int, int]],
        gate_params: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None,
    ) -> list[tuple[int, Tensor, Tensor]]:
        """Apply disjoint adjacent gates `(m, m+1)` in chunks of `pair_chunk_size` and return bond factors."""
        bsz, seq_t = sites_re[0].shape[:2]
        bond_records: list[tuple[int, Tensor, Tensor]] = []
        use_ckpt = self.pair_checkpoint and torch.is_grad_enabled()
        chunk_cap = (
            min(self.pair_chunk_size, DEFAULT_TEBD_CHECKPOINT_SUBCHUNK_CAP)
            if (use_ckpt and self.subspace_dim >= DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD)
            else self.pair_chunk_size
        )

        idx = 0
        while idx < len(pairs):
            m0, m1 = pairs[idx]
            chi_l, chi_r = sites_re[m0].size(2), sites_re[m1].size(4)
            end = idx + 1
            while end < len(pairs) and (end - idx) < chunk_cap:
                pm0, pm1 = pairs[end]
                if sites_re[pm0].size(2) != chi_l or sites_re[pm1].size(4) != chi_r:
                    break
                end += 1

            chunk_len = end - idx
            a_re = torch.stack([sites_re[pairs[k][0]] for k in range(idx, end)], dim=2)
            a_im = torch.stack([sites_im[pairs[k][0]] for k in range(idx, end)], dim=2)
            b_re = torch.stack([sites_re[pairs[k][1]] for k in range(idx, end)], dim=2)
            b_im = torch.stack([sites_im[pairs[k][1]] for k in range(idx, end)], dim=2)

            if gate_params is None:
                ul_p = ur_p = phi_c = pswap_c = None
            else:
                ul_re, ul_im, ur_re, ur_im, phi_g, pswap_g = gate_params
                ul_p, ur_p, phi_c = (ul_re[idx:end], ul_im[idx:end]), (ur_re[idx:end], ur_im[idx:end]), phi_g[idx:end]
                pswap_c = (
                    pswap_g[idx:end].view(1, 1, chunk_len, 1, 1, 1, 1)
                    if pswap_g.ndim == 1
                    else pswap_g[idx:end].permute(1, 2, 0).view(bsz, seq_t, chunk_len, 1, 1, 1, 1)
                )

            if use_ckpt:
                q_sites_re, q_sites_im, b_sites_re, b_sites_im, bond_re, bond_im = torch.utils.checkpoint.checkpoint(
                    self._run_pair_chunk, (a_re, a_im), (b_re, b_im), ul_p, ur_p, phi_c, pswap_c, use_reentrant=False
                )
            else:
                q_sites_re, q_sites_im, b_sites_re, b_sites_im, bond_re, bond_im = self._run_pair_chunk(
                    (a_re, a_im), (b_re, b_im), ul_p, ur_p, phi_c, pswap_c
                )

            for k_local in range(chunk_len):
                pm0, pm1 = pairs[idx + k_local]
                sites_re[pm0], sites_im[pm0] = q_sites_re[:, :, k_local], q_sites_im[:, :, k_local]
                sites_re[pm1], sites_im[pm1] = b_sites_re[:, :, k_local], b_sites_im[:, :, k_local]
                bond_records.append((pm0, bond_re[:, :, k_local].detach(), bond_im[:, :, k_local].detach()))

            idx = end
        return bond_records

    def _compute_born_butterfly_angles(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        pairs: list[tuple[int, int]],
        base_angles: Tensor,
    ) -> Tensor:
        """Compute `exp`/`sigmoid`-free Born-routed PSWAP angles `(B, T, len(pairs))` from site overlaps."""
        bsz, seq_t = sites_re[0].shape[:2]
        overlaps: list[Tensor] = []
        for m0, m1 in pairs:
            # Project each site onto (d_sub,) marginal vector via Frobenius-summed channel trace
            s0_r = sites_re[m0].float()
            s0_i = sites_im[m0].float()
            s1_r = sites_re[m1].float()
            s1_i = sites_im[m1].float()
            # Marginal density diagonal/vector energy proxy: sum_{a, c} |A_{a, :, c}|^2 -> (B, T, d_sub)
            p0 = (s0_r * s0_r + s0_i * s0_i).sum(dim=(2, 4))
            p1 = (s1_r * s1_r + s1_i * s1_i).sum(dim=(2, 4))
            n0 = p0.sum(dim=-1, keepdim=True)
            n1 = p1.sum(dim=-1, keepdim=True)
            sim = (p0 * p1).sum(dim=-1) / (torch.sqrt(torch.maximum(n0 * n1, n0.new_tensor(TEBD_NORM_EPS))).squeeze(-1))
            # Smooth rational Born gate in [0, 1) without exp/sigmoid/tanh/relu
            gate = sim / (sim + TEBD_BORN_GATE_FLOOR)
            overlaps.append(gate)
        gate_t = torch.stack(overlaps, dim=-1)
        return base_angles.view(1, 1, len(pairs)).expand(bsz, seq_t, len(pairs)) + TEBD_BORN_ANGLE_GAIN * gate_t

    def _apply_swap_stage(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        swap_pairs: list[tuple[int, int]],
        compute_dtype: torch.dtype,
    ) -> None:
        """Apply exact MPS SWAP (`PSWAP(pi/2)`) to disjoint pairs `(m, m+1)` without `I` matmuls."""
        del compute_dtype
        if swap_pairs:
            self._apply_disjoint_pair_batch(sites_re, sites_im, swap_pairs, None)

    def forward(
        self,
        sites_re: list[Tensor] | Tensor,
        sites_im: list[Tensor] | Tensor,
        compute_diagnostics: bool = True,
    ) -> tuple[list[Tensor], list[Tensor], TEBDBondDiagnostics]:
        """Evolve MPS register sites through `num_sweeps` of TEBD brickwork + optional Born butterfly."""
        cur_re, cur_im = _unpack_sites_if_needed(sites_re, sites_im)
        compute_dtype = _resolve_compute_dtype(cur_re[0])
        ul_re, ul_im, ur_re, ur_im = self._resolve_gate_unitaries(compute_dtype)

        num_bonds = self.num_registers - 1
        last_bond_re: list[Tensor] = [cur_re[0].new_empty(0) for _ in range(num_bonds)]
        last_bond_im: list[Tensor] = [cur_re[0].new_empty(0) for _ in range(num_bonds)]

        ev_end = self.num_even
        od_end = ev_end + self.num_odd
        ev_params = (ul_re[:ev_end], ul_im[:ev_end], ur_re[:ev_end], ur_im[:ev_end], self.phi_diag[:ev_end], self.pswap_angles[:ev_end])
        od_params = (ul_re[ev_end:od_end], ul_im[ev_end:od_end], ur_re[ev_end:od_end], ur_im[ev_end:od_end], self.phi_diag[ev_end:od_end], self.pswap_angles[ev_end:od_end])

        for _ in range(self.num_sweeps):
            if self.even_pairs:
                for b_idx, br, bi in self._apply_disjoint_pair_batch(cur_re, cur_im, self.even_pairs, ev_params):
                    last_bond_re[b_idx], last_bond_im[b_idx] = br, bi
            if self.odd_pairs:
                for b_idx, br, bi in self._apply_disjoint_pair_batch(cur_re, cur_im, self.odd_pairs, od_params):
                    last_bond_re[b_idx], last_bond_im[b_idx] = br, bi

            if self.pairing_mode == "born_butterfly" and self.num_butterfly > 0:
                num_quads = self.num_registers // 4
                swap_pairs = [(4 * g + 1, 4 * g + 2) for g in range(num_quads)]
                bf_pairs = [(4 * g, 4 * g + 1) for g in range(num_quads)] + [(4 * g + 2, 4 * g + 3) for g in range(num_quads)]
                self._apply_swap_stage(cur_re, cur_im, swap_pairs, compute_dtype)
                bf_angles = self._compute_born_butterfly_angles(cur_re, cur_im, bf_pairs, self.pswap_angles[od_end:])
                bf_params = (ul_re[od_end:], ul_im[od_end:], ur_re[od_end:], ur_im[od_end:], self.phi_diag[od_end:], bf_angles.permute(2, 0, 1))
                self._apply_per_token_angle_pairs(cur_re, cur_im, bf_pairs, bf_params, last_bond_re, last_bond_im)
                self._apply_swap_stage(cur_re, cur_im, swap_pairs, compute_dtype)

        gram_re: list[Tensor] = []
        gram_im: list[Tensor] = []
        if compute_diagnostics:
            for br, bi in zip(last_bond_re, last_bond_im):
                if br.numel() > 0:
                    bf_r, bf_i = br.float(), bi.float()
                    gr, gi = _complex_bmm(bf_r, bf_i, bf_r.transpose(-1, -2), -bf_i.transpose(-1, -2))
                    gram_re.append(gr)
                    gram_im.append(gi)
                else:
                    gram_re.append(br)
                    gram_im.append(bi)

        diag = TEBDBondDiagnostics(
            last_bond_factors_re=last_bond_re,
            last_bond_factors_im=last_bond_im,
            bond_gram_re=gram_re,
            bond_gram_im=gram_im,
            pswap_angles_rad=self.pswap_angles.detach(),
        )
        return cur_re, cur_im, diag

    def _apply_per_token_angle_pairs(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        pairs: list[tuple[int, int]],
        gate_params: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
        last_bond_re: list[Tensor],
        last_bond_im: list[Tensor],
    ) -> None:
        """Apply butterfly gates in chunks of `pair_chunk_size` where `pswap_g` is `(len(pairs), B, T)`."""
        for b_idx, br, bi in self._apply_disjoint_pair_batch(sites_re, sites_im, pairs, gate_params):
            last_bond_re[b_idx] = br
            last_bond_im[b_idx] = bi
