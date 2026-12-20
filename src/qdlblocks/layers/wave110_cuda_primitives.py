r"""Wave 110 Pure-Quantum PyTorch/CUDA Algebraic Primitives & Fused Single-Pass `S2` Homodyne Readout.

When to Use This Building Block:
- Imported by `qdlblocks.models.wave110_cuda_quantum_gpt` for all Wave 109 / Wave 110 CUDA models:
  `2×2` complex block GEMMs, fused compiled `QuadKerr`, wide-GEMM `Bipartite`, BF16 Tensor-Core
  log-depth Compact-WY Block Householder, `SU(2)` rational-Cayley mirror skips, `INT8` STE tables,
  and Rule-9 compiled single-pass Stage-1 / batched Stage-2 `S2` cubic-coincidence homodyne CE.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md & EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
W110_CUDA_NORM_EPS: float = 1.0e-6
W110_CUDA_COMPACT_WY_CHUNK: int = 32
W110_CUDA_PSI0_MAX_THETA: float = 0.25
W110_CUDA_KERR_RAMP_EPS: float = 1.0e-3
W110_CUDA_PARSEVAL_C_STAR: float = 0.50
W110_CUDA_BETA_FLOOR_FRAC: float = 0.125
W110_CUDA_BETA_SLOPE: float = 0.50
W110_CUDA_BETA_MAX: float = 100.0
W110_CUDA_POVM_WEIGHT_FLOOR: float = 1.0e-7
W110_CUDA_SINGLE_FOCK_SCALE: float = 0.125
W110_CUDA_HOMODYNE_RAMP_EPS: float = 1.0e-4
W110_CUDA_HOMODYNE_NEG_CUTOFF: float = -12.0
W110_CUDA_HOMODYNE_UP_SWITCH: float = 16.0
W110_CUDA_HOMODYNE_FLOOR: float = 1.0e-12
W110_CUDA_SAFE_DIV_FLOOR: float = 1.0e-30
W110_CUDA_INT8_QMAX: float = 127.0
W110_CUDA_INT8_SCALE_FLOOR: float = 1.0e-12
W110_CUDA_BLK2X2_MIN_DIM: int = 128


def _can_use_compiled_cuda(t: Tensor) -> bool:
    """Return True when safe to invoke `@torch.compile` helpers (CUDA BF16/FP32 outside dispatch modes)."""
    return bool(t.is_cuda and t.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)


def resolve_w110_window_schedule(num_layers: int, window_size: int, pattern: str = "3:1") -> tuple[int, ...]:
    """Resolve per-layer sliding window schedule (`0` = global) matching Wave 109."""
    n_l, w_sz = int(num_layers), int(window_size)
    pat = str(pattern).strip().lower()
    if w_sz <= 0 or pat == "all_global":
        return tuple(0 for _ in range(n_l))
    stride = 2 if pat == "1:1" else 4
    out = [0 if ((i + 1) % stride == 0) else w_sz for i in range(n_l)]
    if n_l > 0:
        out[-1] = 0
    return tuple(out)


def resolve_w110_compact_wy_layers(num_layers: int) -> tuple[int, ...]:
    """Global layers `(3, 7, ...)` and final layer carry Compact-WY Householder (matching Wave 103–110)."""
    n_l = int(num_layers)
    return tuple(i for i in range(n_l) if (i % 4 == 3 or i == n_l - 1))


def resolve_w110_bipartite_layout(d_c: int, mat_dim_req: int = 0) -> tuple[int, int]:
    """Resolve `(mat_dim, num_mat_heads)` matching `resolve_wave109_bipartite_layout`."""
    d_int, req = int(d_c), int(mat_dim_req)
    if req in (16, 32, 8, 4, 2):
        return req, max(1, d_int // (req * req))
    cands = (32,) if d_int == 1024 else (16, 8, 4, 2)
    canon = next(((c, d_int // (c * c)) for c in cands if d_int % (c * c) == 0), None)
    return canon if canon is not None else (16, max(1, d_int // 256))


def _complex_rms_norm_eager(x_ri: Tensor, eps: float = W110_CUDA_NORM_EPS) -> Tensor:
    xf = x_ri.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))).to(x_ri.dtype)


_complex_rms_norm_compiled = torch.compile(_complex_rms_norm_eager, dynamic=True)


def complex_rms_norm_torch(x_ri: Tensor, eps: float = W110_CUDA_NORM_EPS) -> Tensor:
    """Split-`(re, im)` RMS norm (`0` `complex64`, compiled on CUDA)."""
    if _can_use_compiled_cuda(x_ri) and eps == W110_CUDA_NORM_EPS:
        return _complex_rms_norm_compiled(x_ri)
    return _complex_rms_norm_eager(x_ri, eps)


def rational_sigmoid_01_torch(u: Tensor) -> Tensor:
    """Pure-algebraic rational sigmoid $0.5 + 0.5 u / \\sqrt{1 + u^2}$ (`0` `exp`/`sigmoid`)."""
    uf = u.float()
    return 0.5 + 0.5 * uf * torch.rsqrt(1.0 + uf * uf)


def complex_head_unit_norm_torch(z_re: Tensor, z_im: Tensor, eps: float = W110_CUDA_NORM_EPS) -> tuple[Tensor, Tensor]:
    """Normalize per-head complex vectors to unit $\\ell_2$ norm (`0` `complex64`)."""
    rf, imf = z_re.float(), z_im.float()
    inv = torch.rsqrt((rf * rf + imf * imf).sum(dim=-1, keepdim=True) + float(eps))
    return (rf * inv).to(z_re.dtype), (imf * inv).to(z_im.dtype)


def complex_linear_split_torch(xr: Tensor, xi: Tensor, wr: Tensor, wi: Tensor) -> Tensor:
    """Split-`(re, im)` complex linear map returning packed `[yr, yi]`."""
    dt = xr.dtype
    wr_d, wi_d = wr.to(dt), wi.to(dt)
    yr = torch.matmul(xr, wr_d.transpose(-1, -2)) - torch.matmul(xi, wi_d.transpose(-1, -2))
    yi = torch.matmul(xr, wi_d.transpose(-1, -2)) + torch.matmul(xi, wr_d.transpose(-1, -2))
    return torch.cat((yr.to(dt), yi.to(dt)), dim=-1)


def packed_complex_linear_torch(x_ri: Tensor, wr: Tensor, wi: Tensor, scale: float = 1.0) -> Tensor:
    """Apply complex linear `(wr, wi)` to packed `[xr, xi]` using fused `2×2` cuBLAS block GEMM on wide CUDA BF16."""
    dt = x_ri.dtype
    in_c = x_ri.size(-1) // 2
    out_c = wr.size(0)
    if x_ri.is_cuda and dt == torch.bfloat16 and min(in_c, out_c) >= W110_CUDA_BLK2X2_MIN_DIM:
        wr_t = (wr.to(dt) * float(scale)).transpose(-1, -2) if scale != 1.0 else wr.to(dt).transpose(-1, -2)
        wi_t = (wi.to(dt) * float(scale)).transpose(-1, -2) if scale != 1.0 else wi.to(dt).transpose(-1, -2)
        w_blk = torch.cat((torch.cat((wr_t, wi_t), dim=-1), torch.cat((-wi_t, wr_t), dim=-1)), dim=0)
        return torch.matmul(x_ri, w_blk)
    if scale != 1.0:
        wr_s, wi_s = (wr.float() * float(scale)).to(dt), (wi.float() * float(scale)).to(dt)
        return complex_linear_split_torch(x_ri[..., :in_c], x_ri[..., in_c:], wr_s, wi_s)
    return complex_linear_split_torch(x_ri[..., :in_c], x_ri[..., in_c:], wr, wi)


def int8_phase_ste_torch(phase_fp32: Tensor) -> Tensor:
    """Straight-through `int8` equatorial phase quantizer on $[-\\pi, \\pi)$."""
    q = ((torch.round(phase_fp32 * (128.0 / math.pi)).to(torch.int32) + 128) & 255) - 128
    phi_q = q.float() * (math.pi / 128.0)
    return (phi_q - phase_fp32).detach() + phase_fp32


def symmetric_row_int8_ste_torch(w_f: Tensor) -> Tensor:
    """Straight-through symmetric per-row `int8` quantizer."""
    s_row = torch.maximum(w_f.abs().amax(dim=-1, keepdim=True) / W110_CUDA_INT8_QMAX, w_f.new_full((), W110_CUDA_INT8_SCALE_FLOOR))
    q_int = torch.minimum(torch.maximum(torch.round(w_f / s_row), w_f.new_full((), -W110_CUDA_INT8_QMAX)), w_f.new_full((), W110_CUDA_INT8_QMAX))
    return (q_int * s_row - w_f).detach() + w_f


def positive_povm_weights_torch(theta: Tensor, mask: Tensor) -> Tensor:
    """Algebraic strictly-positive POVM weights (`0` `exp`/`softplus`)."""
    th = theta.float()
    hp = 0.5 * (th + torch.sqrt(th * th + 1.0))
    return (hp * hp + W110_CUDA_POVM_WEIGHT_FLOOR) * mask


def compute_capped_beta_eff_torch(
    b_raw: Tensor,
    d_model_ri: int,
    beta_floor_ratio: float = W110_CUDA_BETA_FLOOR_FRAC,
    beta_slope: float = W110_CUDA_BETA_SLOPE,
    beta_max: float = W110_CUDA_BETA_MAX,
) -> Tensor:
    """Exact algebraic rational $\\beta_{\\text{eff}} \\in [\\beta_{\\text{floor}}, \\beta_{\\max}]$ (`5` args <= 8)."""
    beta_0 = W110_CUDA_PARSEVAL_C_STAR * math.sqrt(float(d_model_ri))
    beta_fl = float(beta_floor_ratio) * beta_0
    z = float(beta_slope) * b_raw.float()
    rad = torch.sqrt(z * z + 1.0)
    pos_f = torch.where(z >= 0.0, rad + z, 1.0 / (rad + z.abs()))
    beta_unb = beta_fl + (beta_0 - beta_fl) * pos_f
    if float(beta_max) <= beta_0:
        return beta_unb
    x = beta_unb - beta_fl
    kappa = float(beta_max) - beta_0
    return beta_fl + (float(beta_max) - beta_fl) * (x / (x + kappa))


def _apply_su2_cayley_eager(x_dec: Tensor, x_enc: Tensor, skip_t: Tensor, skip_p: Tensor, n_heads: int) -> Tensor:
    bsz, seq_t, two_dc = x_dec.shape
    d_c = two_dc // 2
    d_h = d_c // int(n_heads)
    dt = x_dec.dtype

    dr = x_dec[..., :d_c].float().reshape(bsz, seq_t, n_heads, d_h)
    di = x_dec[..., d_c:].float().reshape(bsz, seq_t, n_heads, d_h)
    er = x_enc[..., :d_c].float().reshape(bsz, seq_t, n_heads, d_h)
    ei = x_enc[..., d_c:].float().reshape(bsz, seq_t, n_heads, d_h)

    dec_norm = torch.sqrt((dr * dr + di * di).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    enc_inv = torch.rsqrt((er * er + ei * ei).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    scale = dec_norm * enc_inv
    er_m, ei_m = er * scale, ei * scale

    t = skip_t.float().view(1, 1, n_heads, 1)
    p = skip_p.float().view(1, 1, n_heads, 1)
    t2, p2 = t * t, p * p
    c_h, s_h = (1.0 - t2) / (1.0 + t2), (2.0 * t) / (1.0 + t2)
    pr_h, pi_h = (1.0 - p2) / (1.0 + p2), (2.0 * p) / (1.0 + p2)

    er_rot = pr_h * er_m - pi_h * ei_m
    ei_rot = pi_h * er_m + pr_h * ei_m
    out_r = (c_h * dr + s_h * er_rot).reshape(bsz, seq_t, d_c).to(dt)
    out_i = (c_h * di + s_h * ei_rot).reshape(bsz, seq_t, d_c).to(dt)
    return torch.cat((out_r, out_i), dim=-1)


_apply_su2_cayley_compiled = torch.compile(_apply_su2_cayley_eager, dynamic=True)


def apply_su2_cayley_mirror_skip_torch(
    x_dec: Tensor, x_enc: Tensor, skip_t: Tensor, skip_p: Tensor, n_heads: int
) -> Tensor:
    """Per-head norm-preserving `SU(2)` rational-Cayley complex mirror skip (`0` trig/exp/sigmoid, `5` args)."""
    fn = _apply_su2_cayley_compiled if _can_use_compiled_cuda(x_dec) else _apply_su2_cayley_eager
    return fn(x_dec, x_enc, skip_t, skip_p, n_heads)


def _psi0_highway_eager(x_ri: Tensor, x0_unit: Tensor, theta_scalar: Tensor) -> Tensor:
    xf, th = x_ri.float(), theta_scalar.float().reshape(1, 1, 1)
    th_eff = th * torch.rsqrt(1.0 + (th / W110_CUDA_PSI0_MAX_THETA) ** 2)
    nx = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    m = torch.cos(th_eff) * xf + torch.sin(th_eff) * (x0_unit * nx)
    return (m * (nx * torch.rsqrt((m * m).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS))).to(x_ri.dtype)


_psi0_highway_compiled = torch.compile(_psi0_highway_eager, dynamic=True)


def psi0_highway_torch(x_ri: Tensor, x0_unit: Tensor, theta_scalar: Tensor) -> Tensor:
    """Norm-preserving geodesic rotation toward initial token state $|\\psi_0\\rangle$ (compiled on CUDA)."""
    fn = _psi0_highway_compiled if _can_use_compiled_cuda(x_ri) else _psi0_highway_eager
    return fn(x_ri, x0_unit, theta_scalar)


def _quad_kerr_eager(z_ri: Tensor, thresh: Tensor) -> Tensor:
    sh = z_ri.float() - thresh.float()
    up = 0.5 * (sh + torch.sqrt(sh * sh + W110_CUDA_KERR_RAMP_EPS))
    return (up * up).to(z_ri.dtype)


_quad_kerr_compiled = torch.compile(_quad_kerr_eager, dynamic=False)


def quad_kerr_torch(z_ri: Tensor, thresh: Tensor, dt: torch.dtype) -> Tensor:
    """Fused smooth algebraic quadratic Kerr activation (`0` `relu`, `11.3×` faster on CUDA)."""
    out = _quad_kerr_compiled(z_ri, thresh) if _can_use_compiled_cuda(z_ri) else _quad_kerr_eager(z_ri, thresh)
    return out.to(dt) if out.dtype != dt else out


def apply_half_key_shift_torch(k_re: Tensor, k_im: Tensor, doc_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Document-isolated 1-token shift on upper half of key channels for global layers."""
    split = k_re.size(-1) // 2
    if split == 0 or k_re.size(2) <= 1:
        return k_re, k_im
    same_doc = doc_ids[:, None, 1:, None] == doc_ids[:, None, :-1, None]
    kr_hi = torch.cat((k_re[:, :, :1, split:], torch.where(same_doc, k_re[:, :, :-1, split:], k_re[:, :, 1:, split:])), dim=2)
    ki_hi = torch.cat((k_im[:, :, :1, split:], torch.where(same_doc, k_im[:, :, :-1, split:], k_im[:, :, 1:, split:])), dim=2)
    return torch.cat((k_re[:, :, :, :split], kr_hi), dim=-1), torch.cat((k_im[:, :, :, :split], ki_hi), dim=-1)


def _complex_mm_torch(ar: Tensor, ai: Tensor, br: Tensor, bi: Tensor) -> tuple[Tensor, Tensor]:
    return torch.matmul(ar, br) - torch.matmul(ai, bi), torch.matmul(ar, bi) + torch.matmul(ai, br)


def _inv_rec_tril_complex_torch(m_re: Tensor, m_im: Tensor, c_sz: int, use_bf16: bool) -> tuple[Tensor, Tensor]:
    dt = torch.bfloat16 if use_bf16 else m_re.dtype
    eye_c = torch.eye(c_sz, device=m_re.device, dtype=dt).unsqueeze(0)
    pr_m, pi_m = m_re.to(dt), m_im.to(dt)
    inv_r, inv_i = eye_c + pr_m, pi_m
    for _ in range(max(0, int(math.ceil(math.log2(max(2, c_sz)))) - 1)):
        p2_r, p2_i = _complex_mm_torch(pr_m, pi_m, pr_m, pi_m)
        upd_r, upd_i = _complex_mm_torch(inv_r, inv_i, p2_r, p2_i)
        inv_r, inv_i, pr_m, pi_m = inv_r + upd_r, inv_i + upd_i, p2_r, p2_i
    return inv_r.float(), inv_i.float()


def _parallel_reset_matrix_prefix_torch(q_r: Tensor, q_i: Tensor, link_b: Tensor) -> tuple[Tensor, Tensor]:
    n_bh, n_blk, d_h, _ = q_r.shape
    dt = q_r.dtype
    eye_1 = torch.eye(d_h, device=q_r.device, dtype=dt).view(1, 1, d_h, d_h).expand(n_bh, 1, d_h, d_h)
    z_1 = torch.zeros((n_bh, 1, d_h, d_h), device=q_r.device, dtype=dt)
    if n_blk <= 1:
        return eye_1, z_1
    pr, pi, lk = q_r, q_i, link_b
    step = 1
    while step < n_blk:
        prod_r, prod_i = _complex_mm_torch(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        m_hi = lk[:, step:].unsqueeze(-1).unsqueeze(-1)
        new_r = torch.where(m_hi, prod_r.to(dt), pr[:, step:])
        new_i = torch.where(m_hi, prod_i.to(dt), pi[:, step:])
        new_l = lk[:, step:] & lk[:, :-step]
        pr = torch.cat((pr[:, :step], new_r), dim=1)
        pi = torch.cat((pi[:, :step], new_i), dim=1)
        lk = torch.cat((lk[:, :step], new_l), dim=1)
        step *= 2
    return torch.cat((eye_1, pr[:, :-1]), dim=1), torch.cat((z_1, pi[:, :-1]), dim=1)


def compact_wy_householder_torch(
    psi_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    tau_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """BF16 Tensor-Core Chunkwise Compact-WY Block Householder (`c_sz=32`, `0` `complex64`, `4` args)."""
    psi_re, psi_im = psi_pair
    v_re, v_im = v_pair
    tau_re, tau_im = tau_pair
    bsz, n_heads, seq_t, d_h = psi_re.shape
    if seq_t == 0:
        return psi_re, psi_im
    dt, c_sz, n_bh = psi_re.dtype, W110_CUDA_COMPACT_WY_CHUNK, bsz * n_heads
    use_bf16 = bool(psi_re.is_cuda and dt == torch.bfloat16)
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        z_v = psi_re.new_zeros((bsz, n_heads, pad_len, d_h))
        z_t = tau_re.new_zeros((bsz, n_heads, pad_len))
        psi_re, psi_im = torch.cat((psi_re, z_v), dim=2), torch.cat((psi_im, z_v), dim=2)
        v_re, v_im = torch.cat((v_re, z_v), dim=2), torch.cat((v_im, z_v), dim=2)
        tau_re, tau_im = torch.cat((tau_re, z_t), dim=2), torch.cat((tau_im, z_t), dim=2)
        doc_pad = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
    else:
        doc_pad = doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_r, p_i = psi_re.reshape(n_bh, n_blk, c_sz, d_h), psi_im.reshape(n_bh, n_blk, c_sz, d_h)
    v_r, v_i = v_re.reshape(n_bh, n_blk, c_sz, d_h), v_im.reshape(n_bh, n_blk, c_sz, d_h)
    tr_c, ti_c = tau_re.reshape(n_bh, n_blk, c_sz).float(), tau_im.reshape(n_bh, n_blk, c_sz).float()
    doc_c = doc_pad[:, None, :].expand(bsz, n_heads, t_pad).reshape(n_bh, n_blk, c_sz)

    gram_re = (torch.matmul(v_r, v_r.transpose(-1, -2)) + torch.matmul(v_i, v_i.transpose(-1, -2))).float()
    gram_im = (torch.matmul(v_r, v_i.transpose(-1, -2)) - torch.matmul(v_i, v_r.transpose(-1, -2))).float()
    same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
    ones_c = torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool)
    tril_s = torch.tril(ones_c, diagonal=-1).view(1, 1, c_sz, c_sz)
    tril_d = torch.tril(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    triu_d = torch.triu(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    z0 = gram_re.new_zeros(())
    lr = torch.where(same_doc & tril_s, gram_re, z0)
    li = torch.where(same_doc & tril_s, gram_im, z0)
    m_re = tr_c.unsqueeze(-1) * lr - ti_c.unsqueeze(-1) * li
    m_im = tr_c.unsqueeze(-1) * li + ti_c.unsqueeze(-1) * lr

    ir_f, ii_f = _inv_rec_tril_complex_torch(m_re.reshape(n_bh * n_blk, c_sz, c_sz), m_im.reshape(n_bh * n_blk, c_sz, c_sz), c_sz, use_bf16)
    inv_re, inv_im = ir_f.reshape(n_bh, n_blk, c_sz, c_sz), ii_f.reshape(n_bh, n_blk, c_sz, c_sz)
    t_re = torch.where(same_doc & tril_d, inv_re * tr_c.unsqueeze(-2) - inv_im * ti_c.unsqueeze(-2), z0).to(dt)
    t_im = torch.where(same_doc & tril_d, inv_re * ti_c.unsqueeze(-2) + inv_im * tr_c.unsqueeze(-2), z0).to(dt)

    end_m = (doc_c == doc_c[:, :, -1:]).to(dt).unsqueeze(-1)
    ve_r, ve_i = v_r * end_m, v_i * end_m
    tvh_r, tvh_i = _complex_mm_torch(t_re, t_im, ve_r, -ve_i)
    q_ru, q_iu = _complex_mm_torch(ve_r.transpose(-1, -2), ve_i.transpose(-1, -2), tvh_r.to(dt), tvh_i.to(dt))
    eye_d = torch.eye(d_h, device=psi_re.device, dtype=dt).view(1, 1, d_h, d_h)
    q_r, q_i = eye_d + q_ru.to(dt), q_iu.to(dt)

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    prev_end = torch.cat((doc_c[:, :1, 0] - 1, e_doc[:, :-1]), dim=1) if n_blk > 1 else (doc_c[:, :1, 0] - 1)
    link_b = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1) & (prev_end == s_doc)
    s_in_r, s_in_i = _parallel_reset_matrix_prefix_torch(q_r, q_i, link_b)

    carry_m = ((doc_c == prev_end.unsqueeze(-1)) & (doc_c == s_doc.unsqueeze(-1))).unsqueeze(-1)
    car_r, car_i = _complex_mm_torch(p_r, p_i, s_in_r.transpose(-1, -2), s_in_i.transpose(-1, -2))
    pe_r, pe_i = torch.where(carry_m, car_r.to(dt), p_r), torch.where(carry_m, car_i.to(dt), p_i)
    a_r, a_i = _complex_mm_torch(v_r, -v_i, pe_r.transpose(-1, -2), pe_i.transpose(-1, -2))
    a_r, a_i = torch.where(same_doc, a_r, a_r.new_zeros(())).to(dt), torch.where(same_doc, a_i, a_i.new_zeros(())).to(dt)
    wr_w, wi_w = _complex_mm_torch(t_re, t_im, a_r, a_i)
    w_r, w_i = torch.where(triu_d, wr_w, wr_w.new_zeros(())).to(dt), torch.where(triu_d, wi_w, wi_w.new_zeros(())).to(dt)
    upd_r, upd_i = _complex_mm_torch(w_r.transpose(-1, -2), w_i.transpose(-1, -2), v_r, v_i)
    return (
        (pe_r.float() + upd_r.float()).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].to(dt),
        (pe_i.float() + upd_i.float()).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].to(dt),
    )


def _bipartite_wide_eager(
    psi_re: Tensor, psi_im: Tensor, ua_re: Tensor, ua_im: Tensor, ub_re: Tensor, ub_im: Tensor, pswap_theta: Tensor, ctrl_phi: Tensor
) -> tuple[Tensor, Tensor]:
    h_mat, n_tok, m_d, _ = psi_re.shape
    dt = psi_re.dtype
    pr_f, pi_f = psi_re.float(), psi_im.float()
    inv_n = torch.rsqrt((pr_f * pr_f + pi_f * pi_f).sum(dim=(-2, -1), keepdim=True) + W110_CUDA_NORM_EPS)
    pr0, pi0 = (pr_f * inv_n).to(dt), (pi_f * inv_n).to(dt)

    uar, uai = ua_re.to(dt), ua_im.to(dt)
    ubr_t, ubi_t = ub_re.to(dt).transpose(-1, -2), ub_im.to(dt).transpose(-1, -2)
    pr_l = pr0.transpose(1, 2).reshape(h_mat, m_d, n_tok * m_d)
    pi_l = pi0.transpose(1, 2).reshape(h_mat, m_d, n_tok * m_d)
    tr_l = torch.bmm(uar, pr_l) - torch.bmm(uai, pi_l)
    ti_l = torch.bmm(uar, pi_l) + torch.bmm(uai, pr_l)
    tr = tr_l.reshape(h_mat, m_d, n_tok, m_d).transpose(1, 2).reshape(h_mat, n_tok * m_d, m_d)
    ti = ti_l.reshape(h_mat, m_d, n_tok, m_d).transpose(1, 2).reshape(h_mat, n_tok * m_d, m_d)
    r1 = (torch.bmm(tr, ubr_t) - torch.bmm(ti, ubi_t)).reshape(h_mat, n_tok, m_d, m_d).float()
    i1 = (torch.bmm(tr, ubi_t) + torch.bmm(ti, ubr_t)).reshape(h_mat, n_tok, m_d, m_d).float()

    ps = pswap_theta.float().view(h_mat, 1, 1, 1)
    c_ps, s_ps = torch.cos(ps), torch.sin(ps)
    r2 = c_ps * r1 - s_ps * i1.transpose(-1, -2)
    i2 = c_ps * i1 + s_ps * r1.transpose(-1, -2)
    cp = ctrl_phi.float().unsqueeze(1)
    c_cp, s_cp = torch.cos(cp), torch.sin(cp)
    return (c_cp * r2 - s_cp * i2).to(dt), (c_cp * i2 + s_cp * r2).to(dt)


def bipartite_entangle_torch(
    psi_pair: tuple[Tensor, Tensor],
    ua_pair: tuple[Tensor, Tensor],
    ub_pair: tuple[Tensor, Tensor],
    angles: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Wide-GEMM `Bipartite` (`3×(16×16)` or `1×(32×32)`, `0` `complex64`, `4` args)."""
    return _bipartite_wide_eager(psi_pair[0], psi_pair[1], ua_pair[0], ua_pair[1], ub_pair[0], ub_pair[1], angles[0], angles[1])


def _s2_homodyne_chunk_core(
    zc: Tensor, w_eff: Tensor, w_pos: Tensor, s_c: Tensor, d_c: Tensor, gamma_c: Tensor, yc: Tensor
) -> tuple[Tensor, ...]:
    fl = W110_CUDA_SAFE_DIV_FLOOR
    r_val = torch.matmul(zc, w_eff.transpose(-1, -2)).float()
    r2 = r_val * r_val
    r3 = r2 * r_val
    r_eff = r_val + gamma_c * r3
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_c.unsqueeze(-1) * r_eff - d_c.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    inv_rad = torch.rsqrt(u2_e)
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    v_valid = int(w_pos.size(0))
    z_t_s = (w_pos.unsqueeze(0) * phi_s).sum(dim=-1) + float(v_valid) * W110_CUDA_HOMODYNE_FLOOR * iu8

    v_row = (yc >= 0) & (yc < v_valid)
    yc_safe = torch.where(v_row, yc, yc.new_zeros(()))
    row_ar = torch.arange(zc.size(0), device=zc.device)
    ry = r_eff[row_ar, yc_safe]
    u_y = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_c * ry - d_c)
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y_raw = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl)),
    )
    up_y = torch.maximum(up_y_raw, u_y.new_full((), fl))
    up_y_safe = torch.minimum(up_y, u_y.new_full((), W110_CUDA_HOMODYNE_UP_SWITCH))
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    return r2, r3, r_eff, inv_rad, inv_u, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos[yc_safe], p4_y * p4_y


def _s2_chunk_fwd_eager(
    zc: Tensor, w_eff: Tensor, w_pos: Tensor, s_c: Tensor, d_c: Tensor, gamma_c: Tensor, yc: Tensor, inv_denom: Tensor
) -> Tensor:
    fl = W110_CUDA_SAFE_DIV_FLOOR
    v_valid = int(w_pos.size(0))
    log_v_fl = math.log(float(max(1, v_valid)) * W110_CUDA_HOMODYNE_FLOOR)
    _, _, _, _, inv_u, _, z_t_s, v_row, _, up_y, wp_y, phi_y = _s2_homodyne_chunk_core(zc, w_eff, w_pos, s_c, d_c, gamma_c, yc)
    log_iu = torch.log(inv_u)
    log_iy_lo = torch.log(wp_y * phi_y + W110_CUDA_HOMODYNE_FLOOR) + 8.0 * log_iu
    log_iy_hi = torch.log(torch.maximum(wp_y, wp_y.new_full((), fl))) + 8.0 * torch.log(
        torch.maximum(up_y * inv_u, up_y.new_full((), fl))
    )
    log_iy = torch.where(up_y <= W110_CUDA_HOMODYNE_UP_SWITCH, log_iy_lo, log_iy_hi)
    log_z_fl = log_v_fl + 8.0 * log_iu
    log_z = torch.where(z_t_s > 0.0, torch.maximum(torch.log(torch.maximum(z_t_s, z_t_s.new_full((), fl))), log_z_fl), log_z_fl)
    return ((log_z - log_iy) * v_row.float() * inv_denom).sum()


def _s2_chunk_bwd_eager(
    zc: Tensor, w_eff: Tensor, w_pos: Tensor, s_c: Tensor, d_c: Tensor, gamma_c: Tensor, yc: Tensor, eff_scale: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    fl = W110_CUDA_SAFE_DIV_FLOOR
    r2, r3, r_eff, inv_rad, _, phi_s, z_t_s, v_row, yc_safe, up_y, wp_y, phi_y = _s2_homodyne_chunk_core(
        zc, w_eff, w_pos, s_c, d_c, gamma_c, yc
    )
    inv_z = torch.where(z_t_s > 0.0, 1.0 / torch.maximum(z_t_s, z_t_s.new_full((), fl)), z_t_s.new_zeros(()))
    ratio_y = torch.where(
        up_y <= W110_CUDA_HOMODYNE_UP_SWITCH,
        phi_y / (wp_y * phi_y + W110_CUDA_HOMODYNE_FLOOR),
        1.0 / torch.maximum(wp_y, wp_y.new_full((), fl)),
    )
    eff_g = eff_scale * v_row.float()
    di_phi = (eff_g * inv_z).unsqueeze(-1) * phi_s
    di_phi = di_phi.scatter_add(1, yc_safe.unsqueeze(-1), (-eff_g * ratio_y).unsqueeze(-1))
    dwp_c = di_phi.sum(dim=0)
    dz_v = di_phi * w_pos.unsqueeze(0) * (8.0 * inv_rad) * W110_CUDA_SINGLE_FOCK_SCALE
    ds_c = (dz_v * r_eff).sum(dim=-1)
    dd_c = -dz_v.sum(dim=-1)
    dr_eff = dz_v * s_c.unsqueeze(-1)
    dgam_c = (dr_eff * r3).sum()
    dr = (dr_eff * (1.0 + 3.0 * gamma_c * r2)).to(zc.dtype)
    dz_c = torch.matmul(dr, w_eff).to(zc.dtype)
    dw_c = torch.matmul(dr.transpose(-1, -2), zc).float()
    return dz_c, dw_c, dwp_c, ds_c, dd_c, dgam_c


_s2_chunk_fwd_compiled = torch.compile(_s2_chunk_fwd_eager, dynamic=False)
_s2_chunk_bwd_compiled = torch.compile(_s2_chunk_bwd_eager, dynamic=False)


class W110ChunkedS2HomodyneCE(torch.autograd.Function):
    """Fused compiled single-pass chunked Stage-1 `S2` homodyne CE (`8` args incl. `ctx`, Rule 9)."""

    @staticmethod
    def forward(
        ctx: Any,
        z_flat: Tensor,
        w_eff: Tensor,
        w_pos: Tensor,
        sd_flat: Tensor,
        gamma_c: Tensor,
        y_flat: Tensor,
        chunk_tokens: int,
    ) -> Tensor:
        v_valid = int(w_pos.size(0))
        n_tok = int(z_flat.size(0))
        c_sz = max(1, min(int(chunk_tokens), n_tok))
        s_f, d_f = sd_flat[0].float(), sd_flat[1].float()
        gam_f, wp_f = gamma_c.float(), w_pos.float()
        y_l = y_flat.to(torch.long)
        n_valid = torch.maximum(((y_l >= 0) & (y_l < v_valid)).float().sum(), s_f.new_ones(()))
        inv_denom = 1.0 / n_valid
        use_c = _can_use_compiled_cuda(z_flat) and (n_tok % c_sz == 0)
        fwd_step = _s2_chunk_fwd_compiled if use_c else _s2_chunk_fwd_eager

        loss_acc = s_f.new_zeros(())
        for start in range(0, n_tok, c_sz):
            end = min(n_tok, start + c_sz)
            loss_acc = loss_acc + fwd_step(z_flat[start:end], w_eff, wp_f, s_f[start:end], d_f[start:end], gam_f, y_l[start:end], inv_denom)

        ctx.save_for_backward(z_flat, w_eff, wp_f, s_f, d_f, gam_f, y_l, inv_denom)
        ctx.chunk_tokens = c_sz
        return loss_acc

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        z_flat, w_eff, wp_f, s_f, d_f, gam_f, y_l, inv_denom = ctx.saved_tensors
        c_sz = int(ctx.chunk_tokens)
        n_tok = int(z_flat.size(0))
        eff_scale = grad_out.float() * inv_denom
        use_c = _can_use_compiled_cuda(z_flat) and (n_tok % c_sz == 0)
        bwd_step = _s2_chunk_bwd_compiled if use_c else _s2_chunk_bwd_eager

        dz = torch.empty_like(z_flat)
        dw_eff = torch.zeros(w_eff.shape, device=w_eff.device, dtype=torch.float32)
        dwp = torch.zeros_like(wp_f)
        ds = torch.empty_like(s_f)
        dd = torch.empty_like(d_f)
        dgam = torch.zeros_like(gam_f)

        for start in range(0, n_tok, c_sz):
            end = min(n_tok, start + c_sz)
            dz_c, dw_c, dwp_c, ds_c, dd_c, dgam_c = bwd_step(
                z_flat[start:end], w_eff, wp_f, s_f[start:end], d_f[start:end], gam_f, y_l[start:end], eff_scale
            )
            dz[start:end] = dz_c
            dw_eff.add_(dw_c)
            dwp.add_(dwp_c)
            ds[start:end] = ds_c
            dd[start:end] = dd_c
            dgam.add_(dgam_c)

        return dz, dw_eff.to(w_eff.dtype), dwp.to(wp_f.dtype), torch.stack((ds, dd), dim=0), dgam, None, None


def _batched_stage2_eager(
    z_bkt: Tensor,
    w_fine_eff: Tensor,
    wp_fine: Tensor,
    slot_mask: Tensor,
    s_bkt: Tensor,
    d_bkt: Tensor,
    gamma_f: Tensor,
    sl_valid: Tensor,
) -> Tensor:
    fl = W110_CUDA_SAFE_DIV_FLOOR
    sl_bkt = sl_valid[0]
    bkt_valid = sl_valid[1] > 0
    r_raw = torch.bmm(z_bkt, w_fine_eff.transpose(-1, -2)).float()
    r_val = r_raw + gamma_f * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_bkt.unsqueeze(-1) * r_val - d_bkt.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    inv_rad = torch.rsqrt(u2_e)
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), u.new_zeros(()))

    c_bool = slot_mask > 0.0
    up_max = torch.where(c_bool.unsqueeze(1), up, up.new_ones(())).amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    n_valid_c = torch.maximum(slot_mask.sum(dim=-1, keepdim=True), slot_mask.new_ones(()))
    z_t_s = torch.where(c_bool.unsqueeze(1), wp_fine.unsqueeze(1) * phi_s, phi_s.new_zeros(())).sum(dim=-1) + (
        n_valid_c * W110_CUDA_HOMODYNE_FLOOR * iu8
    )

    k_sz, b_sz = z_bkt.size(0), z_bkt.size(1)
    k_idx = torch.arange(k_sz, device=z_bkt.device, dtype=torch.long).unsqueeze(1)
    b_idx = torch.arange(b_sz, device=z_bkt.device, dtype=torch.long).unsqueeze(0)
    y_safe = torch.where(bkt_valid, sl_bkt, sl_bkt.new_zeros(()))
    r_y = r_val[k_idx, b_idx, y_safe]
    u_y = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_bkt * r_y - d_bkt)
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y_raw = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl)),
    )
    up_y = torch.maximum(up_y_raw, u_y.new_full((), fl))
    up_y_safe = torch.minimum(up_y, u_y.new_full((), W110_CUDA_HOMODYNE_UP_SWITCH))
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    wp_y = wp_fine[k_idx, y_safe]
    log_iu = torch.log(inv_u)
    log_iy_lo = torch.log(wp_y * (p4_y * p4_y) + W110_CUDA_HOMODYNE_FLOOR) + 8.0 * log_iu
    log_iy_hi = torch.log(torch.maximum(wp_y, wp_y.new_full((), fl))) + 8.0 * torch.log(
        torch.maximum(up_y * inv_u, up_y.new_full((), fl))
    )
    log_iy = torch.where(up_y <= W110_CUDA_HOMODYNE_UP_SWITCH, log_iy_lo, log_iy_hi)
    log_z_fl = torch.log(n_valid_c * W110_CUDA_HOMODYNE_FLOOR) + 8.0 * log_iu
    log_z = torch.where(z_t_s > 0.0, torch.maximum(torch.log(torch.maximum(z_t_s, z_t_s.new_full((), fl))), log_z_fl), log_z_fl)
    return ((log_z - log_iy) * bkt_valid.float()).sum()


_batched_stage2_compiled = torch.compile(_batched_stage2_eager, dynamic=False)


def batched_stage2_clusters_s2_ce_torch(
    z_bkt: Tensor,
    w_fine_eff: Tensor,
    wp_fine: Tensor,
    slot_mask: Tensor,
    ctrl_bkt: tuple[Tensor, Tensor, Tensor],
    sl_bkt: Tensor,
    bkt_valid: Tensor,
) -> Tensor:
    """Fused compiled batched Tensor-Core Stage-2 homodyne CE across all `K` clusters (`7` args <= 8)."""
    s_bkt, d_bkt, gamma_f = ctrl_bkt
    sl_valid = torch.stack((sl_bkt.to(torch.long), bkt_valid.to(torch.long)), dim=0)
    fn = _batched_stage2_compiled if _can_use_compiled_cuda(z_bkt) else _batched_stage2_eager
    return fn(z_bkt, w_fine_eff, wp_fine, slot_mask, s_bkt, d_bkt, gamma_f, sl_valid)
