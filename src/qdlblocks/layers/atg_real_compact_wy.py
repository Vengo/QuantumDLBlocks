r"""Compiled Real `O(64)` Damped `Compact-WY` Block Householder (`c_sz = 64`, `0` Complex Overhead).

When to Use This Building Block:
- Use `AtgRealCompactWYModule` and `compact_wy_real64_torch` in `Arm E1` (`AtgRealHilbertGPT`)
  to replace eager complex `Compact-WY` (`c_sz = 32`, `~40 ms` fwd) with compiled real `O(64)`
  `Compact-WY` at `c_sz = 64` (`H_wy = d_real // 64 = 32` real heads, `n_blk = T // 64 = 32`
  chunks, `4×` fewer GEMM FLOPs and `2×` fewer prefix-scan blocks).

Why It Was Built & Compliance Provenance (ATG Pass E / Gate G4 / Rule 9):
- Mirrors TPU Wave 125's real `Compact-WY` (`c_sz = 64`, `2.26×` faster with zero carry loss)
  in pure BF16 Tensor-Core PyTorch + `@torch.compile(dynamic=False)` with automatic eager
  fallback inside `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`, `0` graph breaks).
- Names its orthogonal key projection `proj_k_real_unitary` so `Wave110CudaRiemannianOptimizer`
  and `Wave110CudaAsyncManifoldEma` automatically maintain it on `O(d_real)` via `NS-2` / SVD.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    complex_rms_norm_torch,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    WAVE112_CUDA_WY_ALPHA_MAX,
    WAVE112_CUDA_WY_DAMPED_THETA_INIT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ATG_REAL_WY_CHUNK: int = 64
ATG_REAL_WY_HEAD_DIM: int = 64


def _inv_rec_tril_real_torch(m_mat: Tensor, c_sz: int, use_bf16: bool) -> Tensor:
    """Exact log-depth Neumann inverse `(I - M)^{-1}` for strictly lower-triangular real `c_sz × c_sz`."""
    dt = torch.bfloat16 if use_bf16 else m_mat.dtype
    eye_c = torch.eye(c_sz, device=m_mat.device, dtype=dt).unsqueeze(0)
    p_m = m_mat.to(dt)
    inv_m = eye_c + p_m
    n_iter = max(0, int(math.ceil(math.log2(max(2, int(c_sz))))) - 1)
    for _ in range(n_iter):
        p2 = torch.bmm(p_m, p_m)
        inv_m = inv_m + torch.bmm(inv_m, p2)
        p_m = p2
    return inv_m.float()


def _parallel_reset_matrix_prefix_real_torch(q_m: Tensor, link_b: Tensor) -> Tensor:
    """Log-depth Hillis-Steele document-reset prefix product on real `(N_bh, N_blk, d_h, d_h)`."""
    n_bh, n_blk, d_h, _ = q_m.shape
    dt = q_m.dtype
    eye_1 = torch.eye(d_h, device=q_m.device, dtype=dt).view(1, 1, d_h, d_h).expand(n_bh, 1, d_h, d_h)
    if n_blk <= 1:
        return eye_1
    p_cur, lk = q_m, link_b
    step = 1
    while step < n_blk:
        prod = torch.matmul(p_cur[:, step:], p_cur[:, :-step]).to(dt)
        m_hi = lk[:, step:].unsqueeze(-1).unsqueeze(-1)
        p_cur = torch.cat((p_cur[:, :step], torch.where(m_hi, prod, p_cur[:, step:])), dim=1)
        lk = torch.cat((lk[:, :step], lk[:, step:] & lk[:, :-step]), dim=1)
        step *= 2
    return torch.cat((eye_1, p_cur[:, :-1]), dim=1)


def _compact_wy_real64_eager(psi: Tensor, v_unit: Tensor, tau: Tensor, doc_ids: Tensor) -> Tensor:
    """Real BF16 Tensor-Core Chunk-64 Damped `Compact-WY` (`(B, H, T, d_h)` -> `(B, H, T, d_h)`)."""
    bsz, n_heads, seq_t, d_h = psi.shape
    if seq_t == 0:
        return psi
    dt, c_sz, n_bh = psi.dtype, ATG_REAL_WY_CHUNK, bsz * n_heads
    use_bf16 = bool(psi.is_cuda and dt == torch.bfloat16)
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        z_v = psi.new_zeros((bsz, n_heads, pad_len, d_h))
        z_t = tau.new_zeros((bsz, n_heads, pad_len))
        psi = torch.cat((psi, z_v), dim=2)
        v_unit = torch.cat((v_unit, z_v), dim=2)
        tau = torch.cat((tau, z_t), dim=2)
        doc_pad = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
    else:
        doc_pad = doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_c = psi.reshape(n_bh, n_blk, c_sz, d_h)
    v_c = v_unit.reshape(n_bh, n_blk, c_sz, d_h)
    tau_c = tau.reshape(n_bh, n_blk, c_sz).float()
    doc_c = doc_pad[:, None, :].expand(bsz, n_heads, t_pad).reshape(n_bh, n_blk, c_sz)

    gram = torch.matmul(v_c, v_c.transpose(-1, -2)).float()
    same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
    ones_c = torch.ones((c_sz, c_sz), device=psi.device, dtype=torch.bool)
    tril_s = torch.tril(ones_c, diagonal=-1).view(1, 1, c_sz, c_sz)
    tril_d = torch.tril(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    triu_d = torch.triu(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    z0 = gram.new_zeros(())
    m_mat = tau_c.unsqueeze(-1) * torch.where(same_doc & tril_s, gram, z0)

    inv_f = _inv_rec_tril_real_torch(m_mat.reshape(n_bh * n_blk, c_sz, c_sz), c_sz, use_bf16).reshape(n_bh, n_blk, c_sz, c_sz)
    t_mat = torch.where(same_doc & tril_d, inv_f * tau_c.unsqueeze(-2), z0).to(dt)

    end_m = (doc_c == doc_c[:, :, -1:]).to(dt).unsqueeze(-1)
    v_end = v_c * end_m
    tv = torch.matmul(t_mat, v_end)
    q_u = torch.matmul(v_end.transpose(-1, -2), tv.to(dt))
    eye_d = torch.eye(d_h, device=psi.device, dtype=dt).view(1, 1, d_h, d_h)
    q_m = eye_d + q_u.to(dt)

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    prev_end = torch.cat((doc_c[:, :1, 0] - 1, e_doc[:, :-1]), dim=1) if n_blk > 1 else (doc_c[:, :1, 0] - 1)
    link_b = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1) & (prev_end == s_doc)
    s_in = _parallel_reset_matrix_prefix_real_torch(q_m, link_b)

    carry_m = ((doc_c == prev_end.unsqueeze(-1)) & (doc_c == s_doc.unsqueeze(-1))).unsqueeze(-1)
    p_eff = torch.where(carry_m, torch.matmul(p_c, s_in.transpose(-1, -2)).to(dt), p_c)
    a_m = torch.where(same_doc, torch.matmul(v_c, p_eff.transpose(-1, -2)), z0.to(dt)).to(dt)
    w_m = torch.where(triu_d, torch.matmul(t_mat, a_m), z0.to(dt)).to(dt)
    upd = torch.matmul(w_m.transpose(-1, -2), v_c)
    return (p_eff.float() + upd.float()).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].to(dt)


_compact_wy_real64_compiled = torch.compile(_compact_wy_real64_eager, dynamic=False)


def compact_wy_real64_torch(psi: Tensor, v_unit: Tensor, tau: Tensor, doc_ids: Tensor) -> Tensor:
    """Execute compiled Real `O(64)` Chunk-64 `Compact-WY` with automatic eager fallback under dispatch spies."""
    can_c = bool(
        psi.is_cuda
        and psi.dtype != torch.float64
        and (not torch.compiler.is_compiling())
        and torch._C._len_torch_dispatch_stack() == 0
    )
    fn = _compact_wy_real64_compiled if can_c else _compact_wy_real64_eager
    return fn(psi, v_unit, tau, doc_ids)


class AtgRealCompactWYModule(nn.Module):
    """Real `O(64)` Damped `Compact-WY` module (`proj_k_real_unitary ∈ O(d_real)`, `c_sz = 64`)."""

    def __init__(self, d_real: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.d_real = int(d_real)
        d_wy_h = (
            min(ATG_REAL_WY_HEAD_DIM, self.d_real)
            if (self.d_real % min(ATG_REAL_WY_HEAD_DIM, self.d_real) == 0)
            else math.gcd(self.d_real, ATG_REAL_WY_HEAD_DIM)
        )
        self.d_wy_h = int(d_wy_h)
        self.h_wy = self.d_real // self.d_wy_h
        self.proj_k_real_unitary = nn.Parameter(torch.empty((self.d_real, self.d_real), dtype=dtype))
        self.alpha_gate_proj = nn.Linear(self.d_real, self.h_wy, bias=False, dtype=dtype)
        self.theta_wy = nn.Parameter(torch.full((self.h_wy,), WAVE112_CUDA_WY_DAMPED_THETA_INIT, dtype=torch.float32))

    def forward(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        bsz, seq_t, d_real = x.shape
        dt = x.dtype
        x_in = complex_rms_norm_torch(x)
        k_r = F.linear(x_in, self.proj_k_real_unitary.to(dt))
        k_h = k_r.reshape(bsz, seq_t, self.h_wy, self.d_wy_h).transpose(1, 2)
        kf = k_h.float()
        v_unit = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
        g_raw = self.alpha_gate_proj(x_in.to(self.alpha_gate_proj.weight.dtype)).float() * (1.0 / math.sqrt(float(d_real)))
        th = self.theta_wy.float()
        th_eff = WAVE112_CUDA_WY_ALPHA_MAX * (th * torch.rsqrt(1.0 + th * th))
        alpha = (th_eff.view(1, 1, -1) * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
        tau = ((-2.0 * alpha) / (1.0 + alpha)).to(dt)
        psi_h = x.reshape(bsz, seq_t, self.h_wy, self.d_wy_h).transpose(1, 2)
        y_h = compact_wy_real64_torch(psi_h, v_unit, tau, doc_ids)
        return y_h.transpose(1, 2).reshape(bsz, seq_t, d_real)


__all__ = [
    "ATG_REAL_WY_CHUNK",
    "ATG_REAL_WY_HEAD_DIM",
    "AtgRealCompactWYModule",
    "compact_wy_real64_torch",
]
