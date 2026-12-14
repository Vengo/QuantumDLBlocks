"""Option 2.6 ("1x-FLOP Asymmetric Multi-Beam Highway") Layers & Pure-Quantum Strategy.

When to Use This Building Block:
- Use `Option26FermiDiracMHCHighway`, `Option26GatedKrausDeltaNetLayer`,
  `Option26TracelessBornAttentionLayer`, `Option26QuantumMLP`, `Option26AsymmetricBlock`,
  `Option26BlockSpec`, and `Option26PureQuantumNonlinearityStrategy` when building the
  Option 2.6 (`L = 6, D = 512, H = 8, d_head = 64, r = 2|4`) Asymmetric Multi-Beam Highway LM.
- Highway states stay in contiguous `torch.bfloat16` of shape `(B, T, r, 2*D)` (`||Psi_t||_F == 1.0`),
  while all sublayers (`GDN-2`, `Traceless Attn`, `BornGated 2.5x MLP`) execute ONCE (`1x` Wave 114
  FLOPs) on `(B, T, 2*D)` after an `O(rD)` highway-basis Fermi-Dirac split (`0` `U_h` matmuls) and
  asymmetric orthogonal `H^pre` `r -> 1` compression, then redistribute onto `H^res @ Psi_byp` via
  `H^post` with `0.20`-init learnable residual scales and `U(r)^H` `h_res_unitary_{re,im}`.

Why It Was Built & Mathematical Provenance (Option 2.6 / `PROJECT_OPT26.md` Adjustments #3-#7):
- Eliminates Option 2.5's `2x` beam sublayer FLOP tax and `~26%` block gradient-checkpointing tax
  (`use_grad_checkpoint = False` default, with optional `selective_highway_ckpt` fallback), pairs
  with transpose-free `op26_causal_conv4_btd` and `sqrt`-free Option A `op26_gdn2_chunk64` kernels,
  and exposes `get_profile_components()` for Stage 1 per-component profiling while staying 100%
  `complex64`/`exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free (Gate G4).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..functional import complex_polar_express_orth
from ..kernels.option25_triton_kernels import (
    OP25_TRITON_ATTN_EPS_NORM,
    OP25_TRITON_ATTN_EPS_RAMP,
    OP25_TRITON_ATTN_EPS_SELF,
    Op25TracelessAttnConfig,
    op25_traceless_born_attn,
)
from ..kernels.option26_triton_kernels import (
    OP26_CONV4_TAPS,
    OP26_GDN_CHUNK_SIZE,
    OP26_HEAD_DIM,
    Op26CausalConv4Config,
    Op26GDN2Config,
    op26_causal_conv4_btd,
    op26_gdn2_chunk64,
)
from .option25_purified_highway import (
    OPTION25_EPS_RAMP,
    OPTION25_PURE_ATTN_BETA_RAW_INIT,
    LayerKind,
    Option25Layer0PurifiedEmbedding,
    Option25PureQuantumNonlinearityStrategy,
    alg_ramp,
    complex_l2_normalize_fp32,
    frobenius_normalize_beam_fp32,
    init_complex_stiefel_pair,
    init_real_ortho_2d,
    rational_sigmoid_01,
)
from .packed_complex_register_density_attn import ComplexRoPE
from .wave110_cuda_primitives import packed_complex_linear_torch

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Adjustments #3-#7
# ==============================================================================
OPTION26_D_MODEL: int = 512
OPTION26_NUM_HEADS: int = 8
OPTION26_HEAD_DIM: int = OP26_HEAD_DIM
OPTION26_DEFAULT_RANK: int = 2
OPTION26_CHUNK_SIZE: int = OP26_GDN_CHUNK_SIZE
OPTION26_CONV_KERNEL: int = OP26_CONV4_TAPS
OPTION26_FRAME_K: int = 32
OPTION26_MLP_EXPANSION: float = 2.5
OPTION26_MLP_ALIGN: int = 128
OPTION26_EPS_NORM: float = 1.0e-7
OPTION26_EPS_RAMP: float = OP25_TRITON_ATTN_EPS_RAMP
OPTION26_EPS_BORN: float = 1.0e-6
OPTION26_EPS_SELF: float = OP25_TRITON_ATTN_EPS_SELF
OPTION26_FD_EPS: float = 1.0e-6
OPTION26_FD_ALPHA_INIT: float = 0.10
OPTION26_RESID_SCALE_INIT: float = 0.20
OPTION26_HRES_OFFDIAG_STD: float = 1.0e-2
OPTION26_TAU_MIN: float = -0.15
OPTION26_TAU_MAX: float = 0.80
OPTION26_ROPE_BASE: float = 10000.0
OPTION26_MLP_THETA_INIT: float = 0.50
OPTION26_ATTN_TELEM_CHUNK: int = 256
OPTION26_PROJ_INIT_STD: float = 0.02
OPTION26_DEFAULT_RAMP_POWER: int = 2


def complex_l2_normalize_ri_fp32(z_ri: Tensor, eps: float = OPTION26_EPS_NORM) -> Tensor:
    """Normalize `(2, ..., d_h)` split complex tensor along `(0, -1)` in `fp32`."""
    zf = z_ri.float()
    return zf * torch.rsqrt(zf.square().sum(dim=(0, -1), keepdim=True) + float(eps))


def rmsnorm_complex_fp32(x_ri: Tensor, eps: float = OPTION26_EPS_NORM) -> Tensor:
    """Apply `fp32` RMSNorm along `dim=-1` returning `x_ri.dtype`."""
    xf = x_ri.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))).to(dtype=x_ri.dtype)


def _init_fused_qkv_stiefel_pair(d_model: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Concatenate 3 independent `(D, D)` complex Stiefel unitaries along `dim=0` (`(3*D, D)`)."""
    pairs = [init_complex_stiefel_pair(d_model, d_model, dtype) for _ in range(3)]
    return (
        torch.cat([p[0] for p in pairs], dim=0).contiguous(),
        torch.cat([p[1] for p in pairs], dim=0).contiguous(),
    )


def _init_asymmetric_highway_pairs(num_heads: int, rank: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Initialize non-collinear orthogonal `(H, r)` `fp32` `H^pre` and `H^post` pairs."""
    if rank == 1:
        h_idx = torch.arange(num_heads, dtype=torch.float32).unsqueeze(-1)
        return (
            torch.cos(0.15 * h_idx),
            torch.sin(0.15 * h_idx),
            torch.cos(0.25 * math.pi + 0.15 * h_idx),
            torch.sin(0.25 * math.pi + 0.15 * h_idx),
        )
    a_idx = torch.arange(rank, dtype=torch.float32)
    v_pre = 1.0 / (1.0 + 0.5 * a_idx)
    v_pre = v_pre * torch.rsqrt(v_pre.square().sum())
    signs = torch.where((a_idx.to(torch.int64) % 2) == 0, -1.0, 1.0)
    v_post = torch.flip(v_pre, dims=(0,)) * signs
    v_post = v_post - (v_post * v_pre).sum() * v_pre
    v_post = v_post * torch.rsqrt(v_post.square().sum() + OPTION26_EPS_NORM)
    ph_pre = 0.15 * torch.arange(num_heads, dtype=torch.float32).unsqueeze(-1)
    ph_post = 0.25 * math.pi + ph_pre
    return (
        torch.cos(ph_pre) * v_pre.unsqueeze(0),
        torch.sin(ph_pre) * v_pre.unsqueeze(0),
        torch.cos(ph_post) * v_post.unsqueeze(0),
        torch.sin(ph_post) * v_post.unsqueeze(0),
    )


def _split_qkv_bhtd(qkv_ri: Tensor, num_heads: int, head_dim: int) -> tuple[Tensor, Tensor, Tensor]:
    """Split `(2, B, T, 3*D)` into `(q_ri, k_ri, v_ri)` each `(2, B, H, T, d_h)`."""
    _, bsz, seq_t, three_d = qkv_ri.shape
    d_m = three_d // 3
    q_ri = qkv_ri[..., :d_m].view(2, bsz, seq_t, num_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
    k_ri = qkv_ri[..., d_m : 2 * d_m].view(2, bsz, seq_t, num_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
    v_ri = qkv_ri[..., 2 * d_m :].view(2, bsz, seq_t, num_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
    return q_ri, k_ri, v_ri


class Option26PureQuantumNonlinearityStrategy(Option25PureQuantumNonlinearityStrategy):
    """100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free strategy for Option 2.6."""

    def __init__(self, attn_ramp_power: int = OPTION26_DEFAULT_RAMP_POWER) -> None:
        super().__init__(attn_ramp_power=attn_ramp_power)


Option26Layer0PurifiedEmbedding = Option25Layer0PurifiedEmbedding


class Op26CausalConv4Transform(nn.Module):
    """Transpose-free causal 4-tap QKV shift directly from `(2, B, T, 3*D)` to `(2, B, H, T, d_h)`."""

    def __init__(
        self,
        channels: int,
        head_dim: int = OPTION26_HEAD_DIM,
        kernel_size: int = OPTION26_CONV_KERNEL,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.head_dim = int(head_dim)
        self.kernel_size = int(kernel_size)
        w = torch.zeros((self.kernel_size, self.channels), dtype=torch.float32)
        w[-1].fill_(1.0)
        self.conv_w = nn.Parameter(w)

    def forward(self, qkv_ri: Tensor, doc_ids: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        """Apply fused `op26_causal_conv4_btd` returning `(q_ri, k_ri, v_ri)` `(2, B, H, T, d_h)`."""
        return op26_causal_conv4_btd(
            qkv_ri, self.conv_w, doc_ids, Op26CausalConv4Config(head_dim=self.head_dim)
        )


class Op26IdentityQKVTransform(nn.Module):
    """No-op QKV layout split for `use_conv=False` ablation (Rule 3 strategy)."""

    def __init__(self, num_heads: int, head_dim: int = OPTION26_HEAD_DIM) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

    def forward(self, qkv_ri: Tensor, doc_ids: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        del doc_ids
        return _split_qkv_bhtd(qkv_ri, self.num_heads, self.head_dim)


class Option26FermiDiracMHCHighway(nn.Module):
    """O(rD) highway-basis Fermi-Dirac splitter + asymmetric `H^pre`/`H^post`/`U(r) H^res` `mHC` highway."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION26_D_MODEL,
        num_heads: int = OPTION26_NUM_HEADS,
        rank: int = OPTION26_DEFAULT_RANK,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.rank = int(rank)

        self.alpha_fd = nn.Parameter(torch.full((self.d_model,), OPTION26_FD_ALPHA_INIT, dtype=torch.float32))
        self.b_fd = nn.Parameter(torch.zeros((self.d_model,), dtype=torch.float32))

        hp_r, hp_i, hq_r, hq_i = _init_asymmetric_highway_pairs(self.num_heads, self.rank)
        self.h_pre_re = nn.Parameter(hp_r)
        self.h_pre_im = nn.Parameter(hp_i)
        self.h_post_re = nn.Parameter(hq_r)
        self.h_post_im = nn.Parameter(hq_i)

        eye_r = torch.eye(self.rank, dtype=torch.float32).unsqueeze(0).expand(self.num_heads, self.rank, self.rank)
        raw_r = eye_r + OPTION26_HRES_OFFDIAG_STD * torch.randn(self.num_heads, self.rank, self.rank, dtype=torch.float32)
        raw_i = OPTION26_HRES_OFFDIAG_STD * torch.randn(self.num_heads, self.rank, self.rank, dtype=torch.float32)
        hr_u, hi_u = complex_polar_express_orth(raw_r, raw_i, steps=5, compute_dtype=torch.float32)
        eye_h = eye_r.clone()
        for _ in range(3):
            gr = torch.matmul(hr_u.transpose(-2, -1), hr_u) + torch.matmul(hi_u.transpose(-2, -1), hi_u)
            gi = torch.matmul(hr_u.transpose(-2, -1), hi_u) - torch.matmul(hi_u.transpose(-2, -1), hr_u)
            cr, ci = 1.5 * eye_h - 0.5 * gr, -0.5 * gi
            hr_n = torch.matmul(hr_u, cr) - torch.matmul(hi_u, ci)
            hi_n = torch.matmul(hr_u, ci) + torch.matmul(hi_u, cr)
            hr_u, hi_u = hr_n, hi_n
        self.h_res_unitary_re = nn.Parameter(hr_u.contiguous())
        self.h_res_unitary_im = nn.Parameter(hi_u.contiguous())

    def pre_sublayer(self, x_bf16: Tensor) -> tuple[Tensor, Tensor]:
        """Split `x_bf16` `(B, T, r, 2*D)` into active `1x` RMS-normed ket `(B, T, 2*D)` and bypass `(B, T, r, 2*D)`."""
        bsz, seq_t, rank, _ = x_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        xf = x_bf16.float()
        xr, xi = xf[..., :d_m], xf[..., d_m:]
        energy = (xr.square() + xi.square()).sum(dim=2)
        u_fd = self.alpha_fd.float().view(1, 1, d_m) * (float(d_m) * energy - 1.0) + self.b_fd.float().view(1, 1, d_m)
        g_fd = self.strategy.gate_01(u_fd)
        c_act = torch.sqrt(g_fd + OPTION26_FD_EPS).unsqueeze(2)
        c_byp = torch.sqrt((1.0 - g_fd) + OPTION26_FD_EPS).unsqueeze(2)

        act_r = (xr * c_act).view(bsz, seq_t, rank, n_h, d_h)
        act_i = (xi * c_act).view(bsz, seq_t, rank, n_h, d_h)
        byp_bf16 = torch.cat((xr * c_byp, xi * c_byp), dim=-1).to(dtype=x_bf16.dtype)

        hp_r, hp_i = complex_l2_normalize_fp32(self.h_pre_re, self.h_pre_im)
        hp_r_v = hp_r.transpose(0, 1).view(1, 1, rank, n_h, 1)
        hp_i_v = hp_i.transpose(0, 1).view(1, 1, rank, n_h, 1)
        ket_r = (act_r * hp_r_v - act_i * hp_i_v).sum(dim=2).reshape(bsz, seq_t, d_m)
        ket_i = (act_r * hp_i_v + act_i * hp_r_v).sum(dim=2).reshape(bsz, seq_t, d_m)
        ket_ri = rmsnorm_complex_fp32(torch.cat((ket_r, ket_i), dim=-1)).to(dtype=x_bf16.dtype)
        return ket_ri, byp_bf16

    def post_sublayer(self, psi_byp_bf16: Tensor, y_sub_bf16: Tensor, resid_scale: Tensor) -> Tensor:
        """Merge `H^res @ psi_byp + resid_scale * H^post(y_hat)` and `fp32`-Frobenius-normalize (`||Psi||_F == 1.0`)."""
        bsz, seq_t, rank, _ = psi_byp_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        yf = y_sub_bf16.float()
        y_hat = yf * torch.rsqrt(yf.square().sum(dim=-1, keepdim=True) + OPTION26_EPS_NORM)
        yr = y_hat[..., :d_m].view(bsz, seq_t, 1, n_h, d_h)
        yi = y_hat[..., d_m:].view(bsz, seq_t, 1, n_h, d_h)

        hq_r, hq_i = complex_l2_normalize_fp32(self.h_post_re, self.h_post_im)
        hq_r_v = hq_r.transpose(0, 1).view(1, 1, rank, n_h, 1)
        hq_i_v = hq_i.transpose(0, 1).view(1, 1, rank, n_h, 1)
        sc = resid_scale.float().view(1, 1, 1, 1, 1)
        upd_r = sc * (yr * hq_r_v - yi * hq_i_v)
        upd_i = sc * (yr * hq_i_v + yi * hq_r_v)

        bf = psi_byp_bf16.float()
        br = bf[..., :d_m].view(bsz, seq_t, 1, rank, n_h, d_h)
        bi = bf[..., d_m:].view(bsz, seq_t, 1, rank, n_h, d_h)
        ur = self.h_res_unitary_re.float().permute(1, 2, 0).view(1, 1, rank, rank, n_h, 1)
        ui = self.h_res_unitary_im.float().permute(1, 2, 0).view(1, 1, rank, rank, n_h, 1)
        res_r = (ur * br - ui * bi).sum(dim=3)
        res_i = (ur * bi + ui * br).sum(dim=3)

        out_cat = torch.cat(
            ((res_r + upd_r).reshape(bsz, seq_t, rank, d_m), (res_i + upd_i).reshape(bsz, seq_t, rank, d_m)),
            dim=-1,
        )
        return frobenius_normalize_beam_fp32(out_cat).to(dtype=psi_byp_bf16.dtype)


class _Op26PreProfileView(nn.Module):
    """Lightweight Stage 1 Phase B profiling wrapper around `Option26FermiDiracMHCHighway.pre_sublayer`."""

    def __init__(self, highway: Option26FermiDiracMHCHighway) -> None:
        super().__init__()
        self.highway = highway

    def forward(self, x_bf16: Tensor) -> tuple[Tensor, Tensor]:
        return self.highway.pre_sublayer(x_bf16)


class _Op26PostProfileView(nn.Module):
    """Lightweight Stage 1 Phase B profiling wrapper around `Option26FermiDiracMHCHighway.post_sublayer`."""

    def __init__(self, highway: Option26FermiDiracMHCHighway, scale: nn.Parameter) -> None:
        super().__init__()
        self.highway = highway
        self.scale = scale

    def forward(self, psi_byp_bf16: Tensor, y_sub_bf16: Tensor) -> Tensor:
        return self.highway.post_sublayer(psi_byp_bf16, y_sub_bf16, self.scale)


class Option26GatedKrausDeltaNetLayer(nn.Module):
    """1x-FLOP Option A Gated Kraus-DeltaNet-2 (`(B, T, 2*D) -> (B, T, 2*D)`, `op26_gdn2_chunk64`)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION26_D_MODEL,
        num_heads: int = OPTION26_NUM_HEADS,
        chunk_size: int = OPTION26_CHUNK_SIZE,
        use_conv: bool = True,
        norm_input: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.chunk_size = int(chunk_size)
        self.norm_input = bool(norm_input)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        wqkv_r, wqkv_i = _init_fused_qkv_stiefel_pair(self.d_model, dt)
        wo_r, wo_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wg_r, wg_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        self.w_qkv_re, self.w_qkv_im = nn.Parameter(wqkv_r), nn.Parameter(wqkv_i)
        self.w_o_re, self.w_o_im = nn.Parameter(wo_r), nn.Parameter(wo_i)
        self.w_g_re, self.w_g_im = nn.Parameter(wg_r), nn.Parameter(wg_i)

        self.qkv_conv: nn.Module = (
            Op26CausalConv4Transform(3 * self.d_model, head_dim=self.head_dim)
            if use_conv
            else Op26IdentityQKVTransform(self.num_heads, head_dim=self.head_dim)
        )
        self.lambda_proj_w = nn.Parameter(torch.randn(self.num_heads, 2 * self.d_model, dtype=dt) * OPTION26_PROJ_INIT_STD)
        self.lambda_proj_b = nn.Parameter(torch.full((self.num_heads,), float(strategy.lambda_init_bias), dtype=torch.float32))
        self.bw_proj_w = nn.Parameter(torch.randn(2 * self.d_model, 2 * self.d_model, dtype=dt) * OPTION26_PROJ_INIT_STD)
        bw_b = torch.empty((2 * self.d_model,), dtype=torch.float32)
        bw_b[: self.d_model].fill_(float(strategy.beta_init_bias))
        bw_b[self.d_model :].fill_(float(strategy.gamma_init_bias))
        self.bw_proj_b = nn.Parameter(bw_b)
        self.o_gate_bias = nn.Parameter(torch.full((2 * self.d_model,), float(strategy.o_gate_init_bias), dtype=torch.float32))

    def forward(self, x_bf16: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Transform `(B, T, 2*D)` ket via Option A chunk-64 WY GDN-2 returning `(B, T, 2*D)`."""
        bsz, seq_t, two_d = x_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        dt = x_bf16.dtype
        x_sc = rmsnorm_complex_fp32(x_bf16) if self.norm_input else x_bf16

        qkv_packed = packed_complex_linear_torch(x_sc, self.w_qkv_re, self.w_qkv_im)
        qkv_ri = torch.stack((qkv_packed[..., : 3 * d_m], qkv_packed[..., 3 * d_m :]), dim=0)
        q_ri, k_ri, v_ri = self.qkv_conv(qkv_ri, doc_ids)

        q_n = complex_l2_normalize_ri_fp32(q_ri).to(dt)
        k_n = complex_l2_normalize_ri_fp32(k_ri).to(dt)

        lam_u = F.linear(x_sc, self.lambda_proj_w.to(dt)).float().transpose(1, 2) + self.lambda_proj_b.view(1, n_h, 1)
        lam_t = self.strategy.decay_01(lam_u)
        if doc_ids is not None and seq_t > 1:
            same_prev = torch.cat((doc_ids.new_ones((bsz, 1), dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
            lam_t = torch.where(same_prev.unsqueeze(1), lam_t, 0.0)

        b_u, w_u = (F.linear(x_sc, self.bw_proj_w.to(dt)).float() + self.bw_proj_b.view(1, 1, two_d)).chunk(2, dim=-1)
        b_t_h = self.strategy.gate_01(b_u).view(bsz, seq_t, n_h, d_h).permute(0, 2, 1, 3).unsqueeze(0)
        w_t_h = self.strategy.gate_01(w_u).view(bsz, seq_t, n_h, d_h).permute(0, 2, 1, 3).unsqueeze(0)
        e_ri = (k_n.float() * b_t_h).to(dt)
        z_ri = (v_ri.float() * w_t_h).to(dt)

        o_ri = op26_gdn2_chunk64(q_n, k_n, e_ri, z_ri, lam_t, chunk_size=self.chunk_size)
        o_f = o_ri.float()
        inv_rms = torch.rsqrt((o_f[0].square() + o_f[1].square()).mean(dim=-1, keepdim=True) * 0.5 + OPTION26_EPS_NORM)
        o_re_flat = (o_f[0] * inv_rms).transpose(1, 2).reshape(bsz, seq_t, d_m)
        o_im_flat = (o_f[1] * inv_rms).transpose(1, 2).reshape(bsz, seq_t, d_m)
        o_cat = torch.cat((o_re_flat, o_im_flat), dim=-1)

        g_raw = packed_complex_linear_torch(x_sc, self.w_g_re, self.w_g_im).float() + self.o_gate_bias.view(1, 1, two_d)
        o_gated = (o_cat * self.strategy.gate_01(g_raw)).to(dt)
        return packed_complex_linear_torch(o_gated, self.w_o_re, self.w_o_im)


class Option26TracelessBornAttentionLayer(nn.Module):
    """1x-FLOP Traceless `alg_ramp`/`ReLU^p` Flash Born Attention (`(B, T, 2*D) -> (B, T, 2*D)`)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION26_D_MODEL,
        num_heads: int = OPTION26_NUM_HEADS,
        rope_base: float = OPTION26_ROPE_BASE,
        use_conv: bool = True,
        norm_input: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.norm_input = bool(norm_input)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        wqkv_r, wqkv_i = _init_fused_qkv_stiefel_pair(self.d_model, dt)
        wo_r, wo_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        self.w_qkv_re, self.w_qkv_im = nn.Parameter(wqkv_r), nn.Parameter(wqkv_i)
        self.w_o_re, self.w_o_im = nn.Parameter(wo_r), nn.Parameter(wo_i)

        self.qkv_conv: nn.Module = (
            Op26CausalConv4Transform(3 * self.d_model, head_dim=self.head_dim)
            if use_conv
            else Op26IdentityQKVTransform(self.num_heads, head_dim=self.head_dim)
        )
        self.tau_raw = nn.Parameter(
            torch.full((self.num_heads,), float(strategy.tau_init_bias), dtype=torch.float32),
            requires_grad=bool(getattr(strategy, "uses_tau", True)),
        )
        self.attn_beta_raw = nn.Parameter(
            torch.full(
                (self.num_heads,),
                float(getattr(strategy, "attn_beta_init_bias", OPTION25_PURE_ATTN_BETA_RAW_INIT)),
                dtype=torch.float32,
            ),
            requires_grad=bool(getattr(strategy, "uses_attn_beta", True)),
        )
        self.rope = ComplexRoPE(d_register=self.head_dim, base=float(rope_base))

    def get_tau_h(self) -> Tensor:
        """Return per-head attention thresholds `tau_h in (-0.15, 0.80)` without `clamp_min`."""
        return OPTION26_TAU_MIN + (OPTION26_TAU_MAX - OPTION26_TAU_MIN) * self.strategy.gate_01(self.tau_raw.float())

    def get_beta_h(self) -> Tensor:
        """Return strictly positive per-head attention inverse-temperature/gain `beta_h`."""
        if hasattr(self.strategy, "attn_beta_from_raw"):
            return self.strategy.attn_beta_from_raw(self.attn_beta_raw.float())
        return 1.0 + alg_ramp(self.attn_beta_raw.float(), OPTION26_EPS_RAMP)

    def _project_qkv_rotated(
        self, x_bf16: Tensor, doc_ids: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        _, seq_t, _ = x_bf16.shape
        d_m, d_h = self.d_model, self.head_dim
        dt = x_bf16.dtype
        x_sc = rmsnorm_complex_fp32(x_bf16) if self.norm_input else x_bf16

        qkv_packed = packed_complex_linear_torch(x_sc, self.w_qkv_re, self.w_qkv_im)
        qkv_ri = torch.stack((qkv_packed[..., : 3 * d_m], qkv_packed[..., 3 * d_m :]), dim=0)
        q_ri, k_ri, v_ri = self.qkv_conv(qkv_ri, doc_ids)

        q_n = complex_l2_normalize_ri_fp32(q_ri)
        k_n = complex_l2_normalize_ri_fp32(k_ri)
        cos_2d, sin_2d = self.rope.get_cos_sin(seq_t, x_bf16.device, torch.float32)
        cos_b, sin_b = cos_2d.view(1, 1, seq_t, d_h), sin_2d.view(1, 1, seq_t, d_h)

        qr_rot = (q_n[0] * cos_b - q_n[1] * sin_b).to(dt)
        qi_rot = (q_n[0] * sin_b + q_n[1] * cos_b).to(dt)
        kr_rot = (k_n[0] * cos_b - k_n[1] * sin_b).to(dt)
        ki_rot = (k_n[0] * sin_b + k_n[1] * cos_b).to(dt)
        return qr_rot, qi_rot, kr_rot, ki_rot, v_ri[0].to(dt), v_ri[1].to(dt)

    def forward(self, x_bf16: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Transform `(B, T, 2*D)` ket via Traceless Born (or hybrid Boltzmann) attention."""
        bsz, seq_t, _ = x_bf16.shape
        d_m, dt = self.d_model, x_bf16.dtype
        qr_rot, qi_rot, kr_rot, ki_rot, vr_h, vi_h = self._project_qkv_rotated(x_bf16, doc_ids)
        if getattr(self.strategy, "hybrid_attn_mode", "relu_sq") == "boltzmann_softmax":
            o_r, o_i = self.strategy.boltzmann_softmax_attn(
                (qr_rot, qi_rot), (kr_rot, ki_rot), (vr_h, vi_h), doc_ids, self.attn_beta_raw
            )
        else:
            tau_beta = torch.stack((self.get_tau_h(), self.get_beta_h()), dim=0)
            cfg = Op25TracelessAttnConfig(
                use_relu_sq=(self.strategy.mode == "hybrid"),
                ramp_power=int(getattr(self.strategy, "attn_ramp_power", OPTION26_DEFAULT_RAMP_POWER)),
            )
            o_r, o_i = op25_traceless_born_attn(
                (qr_rot, qi_rot), (kr_rot, ki_rot), (vr_h, vi_h),
                (doc_ids, tau_beta, self.strategy.attn_score_weight), cfg,
            )
        o_flat = torch.cat(
            (o_r.transpose(1, 2).reshape(bsz, seq_t, d_m), o_i.transpose(1, 2).reshape(bsz, seq_t, d_m)),
            dim=-1,
        ).to(dt)
        return packed_complex_linear_torch(o_flat, self.w_o_re, self.w_o_im)

    @torch.no_grad()
    def compute_attention_telemetry(
        self,
        x_bf16: Tensor,
        doc_ids: Tensor | None = None,
        query_chunk_size: int = OPTION26_ATTN_TELEM_CHUNK,
    ) -> dict[str, float]:
        """Compute eval-only chunked `fp32` `S_tilde` stats and attention weight sparsity on `(B, T, 2*D)`."""
        qr_rot, qi_rot, kr_rot, ki_rot, _, _ = self._project_qkv_rotated(x_bf16, doc_ids)
        b_sz, h_num, seq_t, d_h = qr_rot.shape
        inv_dk = 1.0 / float(d_h)
        tau_h, beta_h = self.get_tau_h().float(), self.get_beta_h().float()
        tau_4d, beta_4d = tau_h.view(1, h_num, 1, 1), beta_h.view(1, h_num, 1, 1)
        q_chunk = max(1, min(seq_t, int(query_chunk_size)))
        t_idx = torch.arange(seq_t, device=x_bf16.device)

        valid_cnt, zero_cnt, sub_cnt, lt_1e6_cnt = 0, 0, 0, 0
        s_sum, s_max, off_max = 0.0, -1.0e9, -1.0e9
        for q0 in range(0, seq_t, q_chunk):
            q1 = min(seq_t, q0 + q_chunk)
            qr_c, qi_c = qr_rot[:, :, q0:q1].float(), qi_rot[:, :, q0:q1].float()
            kr_t, ki_t = kr_rot[:, :, :q1].float().transpose(-1, -2), ki_rot[:, :, :q1].float().transpose(-1, -2)
            c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
            c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
            s_tilde = c_re * c_re + c_im * c_im - inv_dk
            qp, kp = t_idx[q0:q1].view(1, 1, -1, 1), t_idx[:q1].view(1, 1, 1, -1)
            valid = (kp <= qp).expand(b_sz, h_num, q1 - q0, q1)
            if doc_ids is not None:
                valid = valid & (doc_ids[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_ids[:, :q1].view(-1, 1, 1, q1))
            is_self = (kp == qp).expand_as(valid)
            w = self.strategy.eval_attn_weights(
                s_tilde, tau_4d, beta_4d, valid, is_self, OPTION26_EPS_SELF, OPTION26_EPS_NORM
            )
            valid_cnt += int(valid.sum().item())
            s_sum += float(torch.where(valid, s_tilde, 0.0).sum().item())
            s_max = max(s_max, float(torch.where(valid, s_tilde, -1.0e9).max().item()))
            off_valid = valid & (~is_self)
            if bool(off_valid.any().item()):
                off_max = max(off_max, float(torch.where(off_valid, s_tilde, -1.0e9).max().item()))
            zero_cnt += int(((w == 0.0) & valid).sum().item())
            sub_cnt += int(((s_tilde <= tau_4d) & valid).sum().item())
            lt_1e6_cnt += int(((w < 1.0e-6) & valid).sum().item())

        denom_cnt = float(max(1, valid_cnt))
        return {
            "s_tilde_mean": s_sum / denom_cnt,
            "s_tilde_max": s_max,
            "s_tilde_offdiag_max": off_max,
            "attn_zero_pct": 100.0 * float(zero_cnt) / denom_cnt,
            "attn_sub_thresh_pct": 100.0 * float(sub_cnt) / denom_cnt,
            "attn_lt_1e6_pct": 100.0 * float(lt_1e6_cnt) / denom_cnt,
            "tau_min": float(tau_h.min().item()),
            "tau_mean": float(tau_h.mean().item()),
            "tau_max": float(tau_h.max().item()),
            "beta_min": float(beta_h.min().item()),
            "beta_mean": float(beta_h.mean().item()),
            "beta_max": float(beta_h.max().item()),
        }


class Option26QuantumMLP(nn.Module):
    """1x-FLOP Dense Real-2D `BornGated 2.5x` Quantum MLP (`(B, T, 2*D) -> (B, T, 2*D)`)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION26_D_MODEL,
        expansion: float = OPTION26_MLP_EXPANSION,
        norm_input: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_in = 2 * int(d_model)
        self.norm_input = bool(norm_input)
        raw_hid = max(32, int(round(float(self.d_in) * float(expansion))))
        self.d_hid = ((raw_hid + OPTION26_MLP_ALIGN - 1) // OPTION26_MLP_ALIGN) * OPTION26_MLP_ALIGN
        if self.d_hid % 2 != 0:
            self.d_hid += 1
        self.d_half = self.d_hid // 2
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.w_mod = nn.Parameter(init_real_ortho_2d(self.d_hid, self.d_in, dt, gain=1.0))
        self.w_up = nn.Parameter(init_real_ortho_2d(self.d_hid, self.d_in, dt, gain=1.0))
        self.w_down = nn.Parameter(init_real_ortho_2d(self.d_in, self.d_hid, dt, gain=1.0))
        self.theta = nn.Parameter(torch.full((self.d_half,), OPTION26_MLP_THETA_INIT, dtype=torch.float32))

    def forward(self, x_bf16: Tensor) -> Tensor:
        """Apply BornGated quadratic MLP on `(B, T, 2*D)` without hard `0.50` clamping."""
        dt = x_bf16.dtype
        x_sc = rmsnorm_complex_fp32(x_bf16) if self.norm_input else x_bf16
        g = F.linear(x_sc, self.w_mod.to(dt))
        u = F.linear(x_sc, self.w_up.to(dt))
        g_re, g_im = g[..., : self.d_half], g[..., self.d_half :]
        u_re, u_im = u[..., : self.d_half], u[..., self.d_half :]
        g_sq = g_re.float().square() + g_im.float().square()
        m = self.strategy.mlp_gate_activation(g_sq, self.theta.float()).to(dt)
        y = torch.cat((m * u_re, m * u_im), dim=-1)
        return F.linear(y, self.w_down.to(dt))


@dataclass(frozen=True)
class Option26BlockSpec:
    """Configuration for a single `Option26AsymmetricBlock` (`8` fields <= 8, Rule 2)."""

    layer_kind: LayerKind = "kraus"
    d_model: int = OPTION26_D_MODEL
    num_heads: int = OPTION26_NUM_HEADS
    rank: int = OPTION26_DEFAULT_RANK
    chunk_size: int = OPTION26_CHUNK_SIZE
    rope_base: float = OPTION26_ROPE_BASE
    mlp_expansion: float = OPTION26_MLP_EXPANSION
    use_conv: bool = True


class Option26AsymmetricBlock(nn.Module):
    """Single Option 2.6 Asymmetric `1x`-FLOP Highway Block (`r -> 1 -> r` sublayers, `0` block ckpt default)."""

    def __init__(
        self,
        spec: Option26BlockSpec,
        strategy: Any,
        selective_highway_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_kind = spec.layer_kind
        self.selective_highway_ckpt = bool(selective_highway_ckpt)
        self.mixer_highway = Option26FermiDiracMHCHighway(
            strategy, d_model=spec.d_model, num_heads=spec.num_heads, rank=spec.rank
        )
        if spec.layer_kind == "kraus":
            self.mixer: nn.Module = Option26GatedKrausDeltaNetLayer(
                strategy, d_model=spec.d_model, num_heads=spec.num_heads,
                chunk_size=spec.chunk_size, use_conv=spec.use_conv, norm_input=False,
            )
        elif spec.layer_kind == "attn":
            self.mixer = Option26TracelessBornAttentionLayer(
                strategy, d_model=spec.d_model, num_heads=spec.num_heads,
                rope_base=spec.rope_base, use_conv=spec.use_conv, norm_input=False,
            )
        else:
            raise ValueError(f"Unknown layer_kind={spec.layer_kind!r}")
        self.mixer_scale = nn.Parameter(torch.full((1,), OPTION26_RESID_SCALE_INIT, dtype=torch.float32))
        self.mlp_highway = Option26FermiDiracMHCHighway(
            strategy, d_model=spec.d_model, num_heads=spec.num_heads, rank=spec.rank
        )
        self.mlp = Option26QuantumMLP(strategy, d_model=spec.d_model, expansion=spec.mlp_expansion, norm_input=False)
        self.mlp_scale = nn.Parameter(torch.full((1,), OPTION26_RESID_SCALE_INIT, dtype=torch.float32))

    def get_mixer_input(self, x_bf16: Tensor) -> Tensor:
        """Return `1x` compressed `(B, T, 2*D)` mixer input ket for attention telemetry."""
        psi_in, _ = self.mixer_highway.pre_sublayer(x_bf16)
        return psi_in

    def get_profile_components(self) -> dict[str, nn.Module]:
        """Construct lightweight per-component wrappers on demand for Stage 1 Phase B profiling."""
        return {
            "highway_pre_1": _Op26PreProfileView(self.mixer_highway),
            "mixer": self.mixer,
            "highway_post_1": _Op26PostProfileView(self.mixer_highway, self.mixer_scale),
            "highway_pre_2": _Op26PreProfileView(self.mlp_highway),
            "mlp": self.mlp,
            "highway_post_2": _Op26PostProfileView(self.mlp_highway, self.mlp_scale),
        }

    def forward(
        self,
        x_bf16: Tensor,
        doc_ids: Tensor | None = None,
        ngram_inject_fn: Callable[..., Tensor] | None = None,
        ngram_feat: Tensor | None = None,
    ) -> Tensor:
        """Transform `(B, T, r, 2*D)` `bf16` highway state via `1x` sublayers preserving `||Psi_t||_F == 1.0`."""
        use_hw_ckpt = bool(self.selective_highway_ckpt and self.training and torch.is_grad_enabled())
        if use_hw_ckpt:
            ket_mix, byp_mix = checkpoint(self.mixer_highway.pre_sublayer, x_bf16, use_reentrant=False)
            if ngram_inject_fn is not None:
                ket_mix = ngram_inject_fn(ket_mix) if ngram_feat is None else ngram_inject_fn(ket_mix, ngram_feat)
            y_mix = self.mixer(ket_mix, doc_ids)
            x_mid = checkpoint(self.mixer_highway.post_sublayer, byp_mix, y_mix, self.mixer_scale, use_reentrant=False)
            ket_mlp, byp_mlp = checkpoint(self.mlp_highway.pre_sublayer, x_mid, use_reentrant=False)
            y_mlp = self.mlp(ket_mlp)
            return checkpoint(self.mlp_highway.post_sublayer, byp_mlp, y_mlp, self.mlp_scale, use_reentrant=False)

        ket_mix, byp_mix = self.mixer_highway.pre_sublayer(x_bf16)
        if ngram_inject_fn is not None:
            ket_mix = ngram_inject_fn(ket_mix) if ngram_feat is None else ngram_inject_fn(ket_mix, ngram_feat)
        y_mix = self.mixer(ket_mix, doc_ids)
        x_mid = self.mixer_highway.post_sublayer(byp_mix, y_mix, self.mixer_scale)
        ket_mlp, byp_mlp = self.mlp_highway.pre_sublayer(x_mid)
        y_mlp = self.mlp(ket_mlp)
        return self.mlp_highway.post_sublayer(byp_mlp, y_mlp, self.mlp_scale)


__all__ = [
    "LayerKind",
    "OPTION26_ATTN_TELEM_CHUNK",
    "OPTION26_CHUNK_SIZE",
    "OPTION26_CONV_KERNEL",
    "OPTION26_DEFAULT_RAMP_POWER",
    "OPTION26_DEFAULT_RANK",
    "OPTION26_D_MODEL",
    "OPTION26_EPS_BORN",
    "OPTION26_EPS_NORM",
    "OPTION26_EPS_RAMP",
    "OPTION26_EPS_SELF",
    "OPTION26_FD_ALPHA_INIT",
    "OPTION26_FD_EPS",
    "OPTION26_FRAME_K",
    "OPTION26_HEAD_DIM",
    "OPTION26_HRES_OFFDIAG_STD",
    "OPTION26_MLP_ALIGN",
    "OPTION26_MLP_EXPANSION",
    "OPTION26_MLP_THETA_INIT",
    "OPTION26_NUM_HEADS",
    "OPTION26_PROJ_INIT_STD",
    "OPTION26_RESID_SCALE_INIT",
    "OPTION26_ROPE_BASE",
    "OPTION26_TAU_MAX",
    "OPTION26_TAU_MIN",
    "Op26CausalConv4Transform",
    "Op26IdentityQKVTransform",
    "Option26AsymmetricBlock",
    "Option26BlockSpec",
    "Option26FermiDiracMHCHighway",
    "Option26GatedKrausDeltaNetLayer",
    "Option26Layer0PurifiedEmbedding",
    "Option26PureQuantumNonlinearityStrategy",
    "Option26QuantumMLP",
    "Option26TracelessBornAttentionLayer",
    "alg_ramp",
    "complex_l2_normalize_fp32",
    "complex_l2_normalize_ri_fp32",
    "frobenius_normalize_beam_fp32",
    "init_complex_stiefel_pair",
    "init_real_ortho_2d",
    "rational_sigmoid_01",
    "rmsnorm_complex_fp32",
]
