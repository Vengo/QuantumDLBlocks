"""Option 2.5 Purified Rank-r Complex Beam Bundle Highway Layers & Pure-Quantum Strategy.

When to Use This Building Block:
- Use `Option25Layer0PurifiedEmbedding`, `Option25GatedKrausDeltaNetLayer`,
  `Option25TracelessBornAttentionLayer`, `Option25QuantumMLP`, `Option25CrossBeamMixer`,
  `Option25PurifiedBlock`, and `Option25PureQuantumNonlinearityStrategy` when building the
  Option 2.5 (`r = 2|4`, `D = 512`, `H = 8`, `d_head = 64`) Purified Rank-r Highway LM.
- All highway residual states stay in contiguous `torch.bfloat16` of shape `(B, T, r, 2*D)`,
  normalized across `(r, D)` in `fp32` (`||Psi_t||_F == 1.0` identically, zero `eigh`), with
  `0` `complex64`/`complex128` allocations and `0` forbidden nonlinearities (`exp`/`softmax`/
  `relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`) under `nonlinearity_mode="pure_quantum"`.

Why It Was Built & Mathematical Provenance (Option 2.5 / `teamwork_explorer_m1_3/handoff.md`):
- Eliminates Option 2's dense `(16x16)` associative matrix scan (`2.15 GB` VRAM wall at `d=64`)
  by maintaining a rank-r purification `Psi_t in C^{r x D}` (`rho_t = Psi_t^T Psi_t^*`), pairing
  `3/4` chunk-64 WY Gated Kraus-DeltaNet layers (`d_k = d_v = 64`) with `1/4` Traceless
  `alg_ramp`/`ReLU^2` Flash Born attention layers, `conv1d(k=4)` pure-linear causal FIR on
  `Q, K, V` (zero `SiLU`), Real-2D `BornGated 2.5x` MLP, and gated `(r x r)` cross-beam mixing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..kernels.option25_triton_kernels import (
    OP25_GDN_CHUNK_SIZE,
    OP25_TRITON_ATTN_EPS_NORM,
    OP25_TRITON_ATTN_EPS_RAMP,
    OP25_TRITON_ATTN_EPS_SELF,
    Op25GDNConfig,
    Op25TracelessAttnConfig,
    op25_gdn_chunk64,
    op25_traceless_born_attn,
)
from .packed_complex_register_density_attn import ComplexRoPE
from .wave110_cuda_primitives import packed_complex_linear_torch

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Option 2.5 Purified Rank-r Highway Design Spec
# ==============================================================================
OPTION25_D_MODEL: int = 512
OPTION25_NUM_HEADS: int = 8
OPTION25_HEAD_DIM: int = 64
OPTION25_DEFAULT_RANK: int = 2
OPTION25_CHUNK_SIZE: int = OP25_GDN_CHUNK_SIZE
OPTION25_CONV_KERNEL: int = 4
OPTION25_FRAME_K: int = 32
OPTION25_MLP_EXPANSION: float = 2.5
OPTION25_MLP_ALIGN: int = 128
OPTION25_EPS_NORM: float = 1.0e-7
OPTION25_EPS_RAMP: float = OP25_TRITON_ATTN_EPS_RAMP
OPTION25_EPS_BORN: float = 1.0e-6
OPTION25_EPS_SELF: float = OP25_TRITON_ATTN_EPS_SELF
OPTION25_POVM_C: float = 0.5
OPTION25_TAU_MIN: float = -0.15
OPTION25_TAU_MAX: float = 0.80
OPTION25_ROPE_BASE: float = 10000.0
OPTION25_IGNORE_INDEX: int = -100
OPTION25_VOCAB_CHUNK_SIZE: int = 4096
OPTION25_CENTER_OFFSET: float = 1.0 / float(OPTION25_D_MODEL)
OPTION25_PURE_W_MIX_RAW_INIT: float = 0.675914
OPTION25_PURE_LAMBDA_RAW_INIT: float = -0.80
OPTION25_PURE_BETA_GATE_RAW_INIT: float = -0.26
OPTION25_PURE_GAMMA_GATE_RAW_INIT: float = -0.26
OPTION25_PURE_BEAM_GATE_RAW_INIT: float = 0.0
OPTION25_PURE_O_GATE_RAW_INIT: float = 0.0
OPTION25_PURE_TAU_RAW_INIT: float = -15.0 / math.sqrt(136.0)
OPTION25_PURE_ATTN_BETA_RAW_INIT: float = 3.0
OPTION25_PURE_ALPHA_RAW_INIT: float = 1.0
OPTION25_MLP_THETA_INIT: float = 0.50
OPTION25_RESID_SCALE_INIT: float = 0.20
OPTION25_ATTN_TELEM_CHUNK: int = 256
OPTION25_BEAM_MIX_OFFDIAG_STD: float = 1.0e-2
OPTION25_PROJ_INIT_STD: float = 0.02

LayerKind = Literal["kraus", "attn"]


def alg_ramp(u: Tensor, eps: float = OPTION25_EPS_RAMP) -> Tensor:
    """Strictly positive algebraic ramp `0.5 * (u + sqrt(u^2 + eps^2))` (`0` `relu`/`clamp_min`)."""
    return 0.5 * (u + torch.sqrt(u.square() + float(eps) * float(eps)))


def rational_sigmoid_01(u: Tensor) -> Tensor:
    """Algebraic rational gate `0.5 + 0.5 * u * rsqrt(1 + u^2)` in `(0, 1)` (`0` `sigmoid`)."""
    return 0.5 + 0.5 * u * torch.rsqrt(1.0 + u.square())


def complex_l2_normalize_fp32(
    z_re: Tensor,
    z_im: Tensor,
    eps: float = OPTION25_EPS_NORM,
) -> tuple[Tensor, Tensor]:
    """Normalize complex vectors `(z_re, z_im)` along `dim=-1` in `fp32` (`0` `clamp_min`)."""
    zr = z_re.float()
    zi = z_im.float()
    norm_sq = zr.square().sum(dim=-1, keepdim=True) + zi.square().sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(norm_sq + float(eps))
    return zr * inv_norm, zi * inv_norm


def frobenius_normalize_beam_fp32(psi_ri: Tensor, eps: float = OPTION25_EPS_NORM) -> Tensor:
    """Normalize `(..., r, 2*D)` beam bundle across `(r, D)` in `fp32` so `||Psi_t||_F == 1.0`."""
    pf = psi_ri.float()
    sq_sum = pf.square().sum(dim=(-2, -1), keepdim=True)
    return pf * torch.rsqrt(sq_sum + float(eps))


def beam_rms_scale_fp32(psi_ri: Tensor, eps: float = OPTION25_EPS_NORM) -> Tensor:
    """Scale unit-Frobenius `(..., r, 2*D)` state to unit coordinate RMS preserving beam ratios."""
    pf = psi_ri.float()
    inv_rms = torch.rsqrt(pf.square().mean(dim=(-2, -1), keepdim=True) + float(eps))
    return (pf * inv_rms).to(dtype=psi_ri.dtype)


def init_complex_stiefel_pair(out_dim: int, in_dim: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Initialize `(out_dim, in_dim)` complex pair via scaled orthogonal/polar initialization."""
    from ..functional import complex_polar_express_orth

    g_re = torch.randn((out_dim, in_dim), dtype=torch.float32)
    g_im = torch.randn((out_dim, in_dim), dtype=torch.float32)
    u_re, u_im = complex_polar_express_orth(g_re, g_im, steps=8, compute_dtype=torch.float32)
    return u_re.to(dtype=dtype).contiguous(), u_im.to(dtype=dtype).contiguous()


def init_real_ortho_2d(out_dim: int, in_dim: int, dtype: torch.dtype, gain: float = 1.0) -> Tensor:
    """Initialize 2D real weight matrix with orthogonal columns/rows scaled by `gain`."""
    w = torch.empty((out_dim, in_dim), dtype=torch.float32)
    nn.init.orthogonal_(w, gain=float(gain))
    return w.to(dtype=dtype).contiguous()


class Option25PureQuantumNonlinearityStrategy:
    """100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free nonlinearity strategy."""

    mode: str = "pure_quantum"
    w_mix_init: float = OPTION25_PURE_W_MIX_RAW_INIT
    lambda_init_bias: float = OPTION25_PURE_LAMBDA_RAW_INIT
    beta_init_bias: float = OPTION25_PURE_BETA_GATE_RAW_INIT
    gamma_init_bias: float = OPTION25_PURE_GAMMA_GATE_RAW_INIT
    beam_gate_init_bias: float = OPTION25_PURE_BEAM_GATE_RAW_INIT
    o_gate_init_bias: float = OPTION25_PURE_O_GATE_RAW_INIT
    tau_init_bias: float = OPTION25_PURE_TAU_RAW_INIT
    attn_beta_init_bias: float = OPTION25_PURE_ATTN_BETA_RAW_INIT
    uses_tau: bool = True
    uses_attn_beta: bool = True

    def __init__(self, attn_ramp_power: int = 2) -> None:
        if int(attn_ramp_power) not in (2, 3):
            raise ValueError(f"Unsupported attn_ramp_power={attn_ramp_power}")
        self.attn_ramp_power: int = int(attn_ramp_power)

    def gate_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to `(0, 1)` via algebraic `rational_sigmoid_01`."""
        return rational_sigmoid_01(u)

    def decay_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to retention decay `1 - rational_sigmoid_01(u)` in `(0, 1)`."""
        return 1.0 - rational_sigmoid_01(u)

    def attn_score_weight(self, excess: Tensor) -> Tensor:
        """Weight positive attention threshold excess `s - tau_h` via `alg_ramp(excess)^p`."""
        r = alg_ramp(excess, OPTION25_EPS_RAMP)
        return r * r.square() if self.attn_ramp_power == 3 else r.square()

    def attn_beta_from_raw(self, raw: Tensor) -> Tensor:
        """Compute strictly positive pre-ramp gain `beta_h = 1.0 + alg_ramp(raw)` (`4.0` at init)."""
        return 1.0 + alg_ramp(raw.float(), OPTION25_EPS_RAMP)

    @torch.no_grad()
    def eval_attn_weights(
        self,
        s_tilde: Tensor,
        tau_4d: Tensor,
        beta_4d: Tensor,
        valid: Tensor,
        is_self: Tensor,
        eps_self: float,
        eps_norm: float,
    ) -> Tensor:
        """Compute eval-only `pure_quantum` attention weights (`fp32`) for sparsity telemetry."""
        w_unnorm = self.attn_score_weight(beta_4d * (s_tilde - tau_4d))
        u = torch.where(valid, w_unnorm, w_unnorm.new_zeros(())) + float(eps_self) * is_self.to(s_tilde.dtype)
        raw_d = u.sum(dim=-1, keepdim=True)
        return u / torch.where(raw_d > float(eps_norm), raw_d, raw_d.new_full((), float(eps_norm)))

    def mlp_gate_activation(self, g_norm_sq: Tensor, theta: Tensor) -> Tensor:
        """Gate Born intensity excess `|g|^2 - theta` via `alg_ramp(excess)^2` (`0` `relu`)."""
        return alg_ramp(g_norm_sq - theta, OPTION25_EPS_RAMP).square()

    def ramp_positive(self, x: Tensor, eps: float = 1.0e-8) -> Tensor:
        """Ensure strictly positive weights via `alg_ramp(x, eps)` without `clamp_min`."""
        return alg_ramp(x, eps=eps)

    def povm_weights_and_grad(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Compute bounded symmetric POVM weight `((1 + 0.5 s) / (1 - 0.5 s))^2` and `dw/dtheta`."""
        th = theta.float()
        inv_sq = torch.rsqrt(1.0 + th.square())
        s = th * inv_sq
        num = 1.0 + OPTION25_POVM_C * s
        den = 1.0 - OPTION25_POVM_C * s
        w = (num / den).square()
        dw_ds = 4.0 * OPTION25_POVM_C * num / (den * den.square())
        ds_dtheta = inv_sq * inv_sq.square()
        return w, dw_ds * ds_dtheta

    def povm_weights_from_theta(self, theta: Tensor) -> Tensor:
        """Compute bounded symmetric POVM weight `w_povm in (1/9, 9)` (`1.0` at `theta=0`)."""
        w, _ = self.povm_weights_and_grad(theta)
        return w

    def effective_readout_scale(self, alpha_raw: Tensor) -> Tensor:
        """Compute strictly positive `alpha_read = 2.0 * (1.0 + alg_ramp(alpha_raw))`."""
        return 2.0 * (1.0 + alg_ramp(alpha_raw.float(), OPTION25_EPS_RAMP))

    def effective_readout_scale_grad_factor(self, alpha_raw: Tensor) -> Tensor:
        """Return `d(alpha_read)/d(alpha_raw) = 1.0 + alpha_raw * rsqrt(alpha_raw^2 + eps^2)`."""
        ar = alpha_raw.float()
        return 1.0 + ar * torch.rsqrt(ar.square() + OPTION25_EPS_RAMP * OPTION25_EPS_RAMP)

    def chunked_readout_slice_loss(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Compute positive-base polynomial Born NLL sum (`0` `exp`/`softmax`) on `(N_s, V)`."""
        alpha_read = self.effective_readout_scale(scale_param)
        w_povm = self.povm_weights_from_theta(povm_theta).float() if povm_theta is not None else 1.0
        z = 1.0 + alpha_read * (score_fp32 - OPTION25_CENTER_OFFSET)
        r = alg_ramp(z, OPTION25_EPS_RAMP)
        intens = r.square().square() * (w_povm.unsqueeze(0) if isinstance(w_povm, Tensor) else 1.0) + OPTION25_EPS_BORN
        z_sum = intens.sum(dim=-1)
        valid_mask = targets_s != OPTION25_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_tok = torch.log(z_sum) - torch.log(i_tgt)
        nll_sum = torch.where(valid_mask, nll_tok, 0.0).sum()
        return nll_sum, valid_mask

    def chunked_readout_slice_grad(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_w: Tensor | None,
        grad_per_token: Tensor,
        need_scale_grad: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Compute static-shape single-pass analytical `(d_score, d_alpha_read, d_povm_w)` on `(N_s, V)`."""
        alpha_read = self.effective_readout_scale(scale_param)
        centered = score_fp32 - OPTION25_CENTER_OFFSET
        z = 1.0 + alpha_read * centered
        rad_z = torch.sqrt(z.square() + OPTION25_EPS_RAMP * OPTION25_EPS_RAMP)
        r = 0.5 * (z + rad_z)
        r_sq = r.square()
        p = r_sq.square()
        w_row = povm_w.unsqueeze(0) if povm_w is not None else 1.0
        intens = p * w_row + OPTION25_EPS_BORN
        z_sum = intens.sum(dim=-1)

        valid_mask = targets_s != OPTION25_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        tok_weight = torch.where(valid_mask, grad_per_token, 0.0)
        i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        d_intens = (tok_weight / z_sum).unsqueeze(-1).expand_as(intens).clone()
        d_intens.scatter_add_(-1, safe_targets.unsqueeze(-1), (-tok_weight / i_tgt).unsqueeze(-1))

        d_povm_w = (d_intens * p).sum(dim=0) if povm_w is not None else None
        d_r = d_intens * (4.0 * r * r_sq * w_row)
        d_z = d_r * (0.5 * (1.0 + z / rad_z))
        d_score = d_z * alpha_read
        d_alpha_read = (d_z * centered).sum() if need_scale_grad else None
        return d_score, d_alpha_read, d_povm_w

    @torch.no_grad()
    def chunked_readout_slice_eval(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_w: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(nll_sum, top1_hits, valid_count)` on `(N_s, V)` without `exp`/`softmax`."""
        alpha_read = self.effective_readout_scale(scale_param)
        w_row = povm_w.unsqueeze(0) if povm_w is not None else 1.0
        z = 1.0 + alpha_read * (score_fp32 - OPTION25_CENTER_OFFSET)
        r = alg_ramp(z, OPTION25_EPS_RAMP)
        intens = r.square().square() * w_row + OPTION25_EPS_BORN
        z_sum = intens.sum(dim=-1)
        valid_mask = targets_s != OPTION25_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_tok = torch.log(z_sum) - torch.log(i_tgt)
        nll_sum = torch.where(valid_mask, nll_tok, 0.0).sum()
        preds = intens.argmax(dim=-1)
        hits = ((preds == safe_targets) & valid_mask).sum()
        return nll_sum, hits, valid_mask.sum()


class Option25Layer0PurifiedEmbedding(nn.Module):
    """Layer-0 Rank-r Purified Embedding: `r=0` private pure ket + `r=1..r-1` shared frame mixture."""

    def __init__(
        self,
        vocab_size: int,
        strategy: Any,
        d_model: int = OPTION25_D_MODEL,
        rank: int = OPTION25_DEFAULT_RANK,
        frame_k: int = OPTION25_FRAME_K,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.frame_k = int(frame_k)
        self.strategy = strategy
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")

        p_re, p_im = complex_l2_normalize_fp32(
            torch.randn(self.vocab_size, self.d_model, dtype=torch.float32),
            torch.randn(self.vocab_size, self.d_model, dtype=torch.float32),
        )
        self.psi_re = nn.Parameter(p_re)
        self.psi_im = nn.Parameter(p_im)
        self.w_mix_raw = nn.Parameter(torch.full((self.vocab_size,), float(strategy.w_mix_init), dtype=torch.float32))

        f_re, f_im = complex_l2_normalize_fp32(
            torch.randn(self.frame_k, self.d_model, dtype=torch.float32),
            torch.randn(self.frame_k, self.d_model, dtype=torch.float32),
        )
        self.frame_re = nn.Parameter(f_re)
        self.frame_im = nn.Parameter(f_im)
        n_shared = max(1, self.rank - 1)
        self.frame_coef = nn.Parameter(torch.randn(self.vocab_size, n_shared, self.frame_k, dtype=torch.float32))

    def _pack_vocab_chunk_fp32(self, p_re_c: Tensor, p_im_c: Tensor) -> Tensor:
        zr = p_re_c.float()
        zi = p_im_c.float()
        norm_sq = (zr * zr).sum(dim=-1, keepdim=True) + (zi * zi).sum(dim=-1, keepdim=True)
        inv_norm = 1.0 / torch.sqrt(norm_sq + float(OPTION25_EPS_NORM))
        return torch.cat((zr * inv_norm, zi * inv_norm), dim=-1)

    def _pack_vocab_chunk_bf16(self, p_re_c: Tensor, p_im_c: Tensor) -> Tensor:
        return self._pack_vocab_chunk_fp32(p_re_c, p_im_c).to(dtype=torch.bfloat16)

    def build_vocab_packed_bf16(
        self,
        valid_vocab_size: int,
        vocab_chunk_size: int = OPTION25_VOCAB_CHUNK_SIZE,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> Tensor:
        """Synthesize `(V_act, 2*D)` normalized target ket table in `target_dtype` via `4,096`-vocab chunks."""
        v_act = int(valid_vocab_size)
        c_sz = max(1, int(vocab_chunk_size))
        need_ckpt = bool(torch.is_grad_enabled() and (self.psi_re.requires_grad or self.psi_im.requires_grad))
        chunk_fn = self._pack_vocab_chunk_bf16 if target_dtype == torch.bfloat16 else self._pack_vocab_chunk_fp32
        chunks: list[Tensor] = []
        for v0 in range(0, v_act, c_sz):
            v1 = min(v_act, v0 + c_sz)
            pr_c = self.psi_re[v0:v1]
            pi_c = self.psi_im[v0:v1]
            blk = checkpoint(chunk_fn, pr_c, pi_c, use_reentrant=False) if need_ckpt else chunk_fn(pr_c, pi_c)
            if blk.dtype != target_dtype:
                blk = blk.to(dtype=target_dtype)
            chunks.append(blk)
        return torch.cat(chunks, dim=0)

    def forward_fp32(self, idx: Tensor) -> Tensor:
        """Compute normalized Layer-0 `(B, T, r, 2*D)` purified beam bundle in `fp32`."""
        p0_re, p0_im = complex_l2_normalize_fp32(self.psi_re[idx], self.psi_im[idx])
        if self.rank == 1:
            return frobenius_normalize_beam_fp32(torch.cat((p0_re, p0_im), dim=-1).unsqueeze(-2))

        w0 = self.strategy.gate_01(self.w_mix_raw[idx].float()).unsqueeze(-1)
        s0 = torch.sqrt(w0 + OPTION25_EPS_NORM)
        b0 = torch.cat((p0_re * s0, p0_im * s0), dim=-1).unsqueeze(-2)

        fr_re, fr_im = complex_l2_normalize_fp32(self.frame_re, self.frame_im)
        coef = self.frame_coef[idx].float()
        m_re = torch.matmul(coef, fr_re)
        m_im = torch.matmul(coef, fr_im)
        mb_re, mb_im = complex_l2_normalize_fp32(m_re, m_im)
        s_rest = torch.sqrt((1.0 - w0) / float(self.rank - 1) + OPTION25_EPS_NORM).unsqueeze(-2)
        b_rest = torch.cat((mb_re * s_rest, mb_im * s_rest), dim=-1)
        return frobenius_normalize_beam_fp32(torch.cat((b0, b_rest), dim=-2))

    def forward(self, idx: Tensor) -> Tensor:
        """Compute Layer-0 `(B, T, r, 2*D)` `bfloat16` highway state with `||Psi_t||_F == 1.0`."""
        return self.forward_fp32(idx).to(dtype=torch.bfloat16)


class Conv4QKVTransform(nn.Module):
    """Pure-linear depthwise causal `conv1d(k=4)` on `(B_eff, T, C)` with `<BOS>` isolation (0 `SiLU`)."""

    def __init__(self, channels: int, kernel_size: int = OPTION25_CONV_KERNEL) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        w = torch.zeros((self.kernel_size, self.channels), dtype=torch.float32)
        w[-1].fill_(1.0)
        self.conv_w = nn.Parameter(w)

    def forward(self, x_re: Tensor, x_im: Tensor, doc_ids: Tensor | None) -> tuple[Tensor, Tensor]:
        """Apply pure-functional 4-tap causal complex FIR in `fp32` returning `x_re.dtype`."""
        b_eff, seq_t, ch = x_re.shape
        xr_f, xi_f = x_re.float(), x_im.float()
        wf = self.conv_w.float()
        acc_re = xr_f * wf[-1].view(1, 1, ch)
        acc_im = xi_f * wf[-1].view(1, 1, ch)
        for lag in range(1, self.kernel_size):
            if seq_t <= lag:
                break
            w_lag = wf[self.kernel_size - 1 - lag].view(1, 1, ch)
            src_re = xr_f[:, :-lag, :]
            src_im = xi_f[:, :-lag, :]
            if doc_ids is not None:
                same = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1)
                src_re = torch.where(same, src_re, 0.0)
                src_im = torch.where(same, src_im, 0.0)
            z_pad = xr_f.new_zeros((b_eff, lag, ch))
            acc_re = acc_re + torch.cat((z_pad, src_re * w_lag), dim=1)
            acc_im = acc_im + torch.cat((z_pad, src_im * w_lag), dim=1)
        return acc_re.to(dtype=x_re.dtype), acc_im.to(dtype=x_im.dtype)


class IdentityQKVTransform(nn.Module):
    """No-op QKV transform for `use_conv=False` ablation (Rule 3 strategy)."""

    def forward(self, x_re: Tensor, x_im: Tensor, doc_ids: Tensor | None) -> tuple[Tensor, Tensor]:
        del doc_ids
        return x_re, x_im


class Option25GatedKrausDeltaNetLayer(nn.Module):
    """3/4 Gated Kraus-DeltaNet (`d_k = d_v = 64`, chunk-64 WY scan, decoupled `beta`/`gamma`, `fp32` decay)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION25_D_MODEL,
        num_heads: int = OPTION25_NUM_HEADS,
        chunk_size: int = OPTION25_CHUNK_SIZE,
        use_conv: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.chunk_size = int(chunk_size)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        wq_r, wq_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wk_r, wk_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wv_r, wv_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wo_r, wo_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wg_r, wg_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        self.w_q_re, self.w_q_im = nn.Parameter(wq_r), nn.Parameter(wq_i)
        self.w_k_re, self.w_k_im = nn.Parameter(wk_r), nn.Parameter(wk_i)
        self.w_v_re, self.w_v_im = nn.Parameter(wv_r), nn.Parameter(wv_i)
        self.w_o_re, self.w_o_im = nn.Parameter(wo_r), nn.Parameter(wo_i)
        self.w_g_re, self.w_g_im = nn.Parameter(wg_r), nn.Parameter(wg_i)

        self.qkv_conv: nn.Module = Conv4QKVTransform(3 * self.d_model) if use_conv else IdentityQKVTransform()
        self.lambda_proj_w = nn.Parameter(torch.randn(self.num_heads, 2 * self.d_model, dtype=dt) * OPTION25_PROJ_INIT_STD)
        self.lambda_proj_b = nn.Parameter(torch.full((self.num_heads,), float(strategy.lambda_init_bias), dtype=torch.float32))
        self.beta_proj_w = nn.Parameter(torch.randn(self.num_heads, 2 * self.d_model, dtype=dt) * OPTION25_PROJ_INIT_STD)
        self.beta_proj_b = nn.Parameter(torch.full((self.num_heads,), float(strategy.beta_init_bias), dtype=torch.float32))
        self.gamma_proj_w = nn.Parameter(torch.randn(self.num_heads, 2 * self.d_model, dtype=dt) * OPTION25_PROJ_INIT_STD)
        self.gamma_proj_b = nn.Parameter(torch.full((self.num_heads,), float(strategy.gamma_init_bias), dtype=torch.float32))
        self.o_gate_bias = nn.Parameter(torch.full((2 * self.d_model,), float(strategy.o_gate_init_bias), dtype=torch.float32))

    def forward(self, x_bf16: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Transform `(B, T, r, 2*D)` state via chunk-64 Gated Kraus-DeltaNet returning `(B, T, r, 2*D)`."""
        bsz, seq_t, rank, two_d = x_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        x_sc = beam_rms_scale_fp32(x_bf16).transpose(1, 2).reshape(bsz * rank, seq_t, two_d)
        doc_eff = doc_ids.unsqueeze(1).expand(bsz, rank, seq_t).reshape(bsz * rank, seq_t) if doc_ids is not None else None

        q_ri = packed_complex_linear_torch(x_sc, self.w_q_re, self.w_q_im)
        k_ri = packed_complex_linear_torch(x_sc, self.w_k_re, self.w_k_im)
        v_ri = packed_complex_linear_torch(x_sc, self.w_v_re, self.w_v_im)
        qkv_re = torch.cat((q_ri[..., :d_m], k_ri[..., :d_m], v_ri[..., :d_m]), dim=-1)
        qkv_im = torch.cat((q_ri[..., d_m:], k_ri[..., d_m:], v_ri[..., d_m:]), dim=-1)
        qkv_re, qkv_im = self.qkv_conv(qkv_re, qkv_im, doc_eff)

        qr_h = qkv_re[..., :d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        qi_h = qkv_im[..., :d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        kr_h = qkv_re[..., d_m : 2 * d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        ki_h = qkv_im[..., d_m : 2 * d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        vr_h = qkv_re[..., 2 * d_m :].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        vi_h = qkv_im[..., 2 * d_m :].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)

        qr_n, qi_n = complex_l2_normalize_fp32(qr_h, qi_h)
        kr_n, ki_n = complex_l2_normalize_fp32(kr_h, ki_h)
        dt = x_bf16.dtype
        qr_n, qi_n, kr_n, ki_n = qr_n.to(dt), qi_n.to(dt), kr_n.to(dt), ki_n.to(dt)

        lam_u = F.linear(x_sc, self.lambda_proj_w.to(dt)).float().transpose(1, 2) + self.lambda_proj_b.view(1, n_h, 1)
        bet_u = F.linear(x_sc, self.beta_proj_w.to(dt)).float().transpose(1, 2) + self.beta_proj_b.view(1, n_h, 1)
        gam_u = F.linear(x_sc, self.gamma_proj_w.to(dt)).float().transpose(1, 2) + self.gamma_proj_b.view(1, n_h, 1)

        lam_t = self.strategy.decay_01(lam_u)
        if doc_eff is not None and seq_t > 1:
            same_prev = torch.cat((doc_eff.new_ones((bsz * rank, 1), dtype=torch.bool), doc_eff[:, 1:] == doc_eff[:, :-1]), dim=1)
            lam_t = torch.where(same_prev.unsqueeze(1), lam_t, 0.0)
        beta_t = self.strategy.gate_01(bet_u)
        gamma_t = self.strategy.gate_01(gam_u)

        o_r, o_i = op25_gdn_chunk64(
            (qr_n, qi_n), (kr_n, ki_n), (vr_h.to(dt), vi_h.to(dt)),
            torch.stack((lam_t, beta_t, gamma_t), dim=0), Op25GDNConfig(chunk_size=self.chunk_size),
        )
        o_rf = o_r.float()
        o_if = o_i.float()
        inv_rms = torch.rsqrt((o_rf.square() + o_if.square()).mean(dim=-1, keepdim=True) * 0.5 + OPTION25_EPS_NORM)
        o_re_flat = (o_rf * inv_rms).transpose(1, 2).reshape(bsz * rank, seq_t, d_m)
        o_im_flat = (o_if * inv_rms).transpose(1, 2).reshape(bsz * rank, seq_t, d_m)
        o_cat = torch.cat((o_re_flat, o_im_flat), dim=-1)

        g_raw = packed_complex_linear_torch(x_sc, self.w_g_re, self.w_g_im).float() + self.o_gate_bias.view(1, 1, two_d)
        o_gated = (o_cat * self.strategy.gate_01(g_raw)).to(dt)
        return packed_complex_linear_torch(o_gated, self.w_o_re, self.w_o_im).reshape(bsz, rank, seq_t, two_d).transpose(1, 2)


class Option25TracelessBornAttentionLayer(nn.Module):
    """1/4 Traceless `alg_ramp`/`ReLU^2` Flash Born Attention (`fp32` `ComplexRoPE`, `tau_h in [-0.15, 0.80]`)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION25_D_MODEL,
        num_heads: int = OPTION25_NUM_HEADS,
        rope_base: float = OPTION25_ROPE_BASE,
        use_conv: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        wq_r, wq_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wk_r, wk_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wv_r, wv_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        wo_r, wo_i = init_complex_stiefel_pair(self.d_model, self.d_model, dt)
        self.w_q_re, self.w_q_im = nn.Parameter(wq_r), nn.Parameter(wq_i)
        self.w_k_re, self.w_k_im = nn.Parameter(wk_r), nn.Parameter(wk_i)
        self.w_v_re, self.w_v_im = nn.Parameter(wv_r), nn.Parameter(wv_i)
        self.w_o_re, self.w_o_im = nn.Parameter(wo_r), nn.Parameter(wo_i)

        self.qkv_conv: nn.Module = Conv4QKVTransform(3 * self.d_model) if use_conv else IdentityQKVTransform()
        self.tau_raw = nn.Parameter(
            torch.full((self.num_heads,), float(strategy.tau_init_bias), dtype=torch.float32),
            requires_grad=bool(getattr(strategy, "uses_tau", True)),
        )
        self.attn_beta_raw = nn.Parameter(
            torch.full((self.num_heads,), float(getattr(strategy, "attn_beta_init_bias", OPTION25_PURE_ATTN_BETA_RAW_INIT)), dtype=torch.float32),
            requires_grad=bool(getattr(strategy, "uses_attn_beta", True)),
        )
        self.rope = ComplexRoPE(d_register=self.head_dim, base=float(rope_base))

    def get_tau_h(self) -> Tensor:
        """Return per-head attention thresholds `tau_h in (-0.15, 0.80)` without `clamp_min`."""
        return OPTION25_TAU_MIN + (OPTION25_TAU_MAX - OPTION25_TAU_MIN) * self.strategy.gate_01(self.tau_raw.float())

    def get_beta_h(self) -> Tensor:
        """Return strictly positive per-head attention inverse-temperature/gain `beta_h`."""
        if hasattr(self.strategy, "attn_beta_from_raw"):
            return self.strategy.attn_beta_from_raw(self.attn_beta_raw.float())
        return 1.0 + alg_ramp(self.attn_beta_raw.float(), OPTION25_EPS_RAMP)

    def _project_qkv_rotated(
        self, x_bf16: Tensor, doc_ids: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        bsz, seq_t, rank, two_d = x_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        x_sc = beam_rms_scale_fp32(x_bf16).transpose(1, 2).reshape(bsz * rank, seq_t, two_d)
        doc_eff = doc_ids.unsqueeze(1).expand(bsz, rank, seq_t).reshape(bsz * rank, seq_t) if doc_ids is not None else None

        q_ri = packed_complex_linear_torch(x_sc, self.w_q_re, self.w_q_im)
        k_ri = packed_complex_linear_torch(x_sc, self.w_k_re, self.w_k_im)
        v_ri = packed_complex_linear_torch(x_sc, self.w_v_re, self.w_v_im)
        qkv_re = torch.cat((q_ri[..., :d_m], k_ri[..., :d_m], v_ri[..., :d_m]), dim=-1)
        qkv_im = torch.cat((q_ri[..., d_m:], k_ri[..., d_m:], v_ri[..., d_m:]), dim=-1)
        qkv_re, qkv_im = self.qkv_conv(qkv_re, qkv_im, doc_eff)

        qr_h = qkv_re[..., :d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        qi_h = qkv_im[..., :d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        kr_h = qkv_re[..., d_m : 2 * d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        ki_h = qkv_im[..., d_m : 2 * d_m].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        vr_h = qkv_re[..., 2 * d_m :].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)
        vi_h = qkv_im[..., 2 * d_m :].view(bsz * rank, seq_t, n_h, d_h).transpose(1, 2)

        qr_n, qi_n = complex_l2_normalize_fp32(qr_h, qi_h)
        kr_n, ki_n = complex_l2_normalize_fp32(kr_h, ki_h)
        cos_2d, sin_2d = self.rope.get_cos_sin(seq_t, x_bf16.device, torch.float32)
        cos_b, sin_b = cos_2d.view(1, 1, seq_t, d_h), sin_2d.view(1, 1, seq_t, d_h)
        dt = x_bf16.dtype
        qr_rot = (qr_n * cos_b - qi_n * sin_b).to(dt)
        qi_rot = (qr_n * sin_b + qi_n * cos_b).to(dt)
        kr_rot = (kr_n * cos_b - ki_n * sin_b).to(dt)
        ki_rot = (kr_n * sin_b + ki_n * cos_b).to(dt)
        return qr_rot, qi_rot, kr_rot, ki_rot, vr_h.to(dt), vi_h.to(dt), doc_eff

    def forward(self, x_bf16: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Transform `(B, T, r, 2*D)` state via Traceless Born (or hybrid Boltzmann) attention."""
        bsz, seq_t, rank, two_d = x_bf16.shape
        d_m, dt = self.d_model, x_bf16.dtype
        qr_rot, qi_rot, kr_rot, ki_rot, vr_h, vi_h, doc_eff = self._project_qkv_rotated(x_bf16, doc_ids)
        if getattr(self.strategy, "hybrid_attn_mode", "relu_sq") == "boltzmann_softmax":
            o_r, o_i = self.strategy.boltzmann_softmax_attn(
                (qr_rot, qi_rot), (kr_rot, ki_rot), (vr_h, vi_h), doc_eff, self.attn_beta_raw
            )
        else:
            tau_beta = torch.stack((self.get_tau_h(), self.get_beta_h()), dim=0)
            cfg = Op25TracelessAttnConfig(
                use_relu_sq=(self.strategy.mode == "hybrid"),
                ramp_power=int(getattr(self.strategy, "attn_ramp_power", 2)),
            )
            o_r, o_i = op25_traceless_born_attn(
                (qr_rot, qi_rot), (kr_rot, ki_rot), (vr_h, vi_h),
                (doc_eff, tau_beta, self.strategy.attn_score_weight), cfg,
            )
        o_flat = torch.cat((o_r.transpose(1, 2).reshape(bsz * rank, seq_t, d_m),
                            o_i.transpose(1, 2).reshape(bsz * rank, seq_t, d_m)), dim=-1).to(dt)
        return packed_complex_linear_torch(o_flat, self.w_o_re, self.w_o_im).reshape(bsz, rank, seq_t, two_d).transpose(1, 2)

    @torch.no_grad()
    def compute_attention_telemetry(
        self,
        x_bf16: Tensor,
        doc_ids: Tensor | None = None,
        query_chunk_size: int = OPTION25_ATTN_TELEM_CHUNK,
    ) -> dict[str, float]:
        """Compute eval-only chunked `fp32` `S_tilde` stats and attention weight sparsity."""
        qr_rot, qi_rot, kr_rot, ki_rot, _, _, doc_eff = self._project_qkv_rotated(x_bf16, doc_ids)
        b_eff, h_num, seq_t, d_h = qr_rot.shape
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
            valid = (kp <= qp).expand(b_eff, h_num, q1 - q0, q1)
            if doc_eff is not None:
                valid = valid & (doc_eff[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_eff[:, :q1].view(-1, 1, 1, q1))
            is_self = (kp == qp).expand_as(valid)
            w = self.strategy.eval_attn_weights(
                s_tilde, tau_4d, beta_4d, valid, is_self, OPTION25_EPS_SELF, OPTION25_EPS_NORM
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


class Option25QuantumMLP(nn.Module):
    """Dense Real-2D `BornGated 2.5x` Quantum MLP (`2*D=1024 -> 2560`, 3 `real_muon` GEMMs)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION25_D_MODEL,
        expansion: float = OPTION25_MLP_EXPANSION,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_in = 2 * int(d_model)
        raw_hid = max(32, int(round(float(self.d_in) * float(expansion))))
        self.d_hid = ((raw_hid + OPTION25_MLP_ALIGN - 1) // OPTION25_MLP_ALIGN) * OPTION25_MLP_ALIGN
        if self.d_hid % 2 != 0:
            self.d_hid += 1
        self.d_half = self.d_hid // 2
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.w_mod = nn.Parameter(init_real_ortho_2d(self.d_hid, self.d_in, dt, gain=1.0))
        self.w_up = nn.Parameter(init_real_ortho_2d(self.d_hid, self.d_in, dt, gain=1.0))
        self.w_down = nn.Parameter(init_real_ortho_2d(self.d_in, self.d_hid, dt, gain=1.0))
        self.theta = nn.Parameter(torch.full((self.d_half,), OPTION25_MLP_THETA_INIT, dtype=torch.float32))

    def forward(self, x_bf16: Tensor) -> Tensor:
        """Apply BornGated quadratic MLP on `(B, T, r, 2*D)` without hard `0.50` clamping."""
        dt = x_bf16.dtype
        pf = x_bf16.float()
        inv_rms = torch.rsqrt(pf.square().mean(dim=-1, keepdim=True) + OPTION25_EPS_NORM)
        x_sc = (pf * inv_rms).to(dt)
        g = F.linear(x_sc, self.w_mod.to(dt))
        u = F.linear(x_sc, self.w_up.to(dt))
        g_re, g_im = g[..., : self.d_half], g[..., self.d_half :]
        u_re, u_im = u[..., : self.d_half], u[..., self.d_half :]
        g_sq = g_re.float().square() + g_im.float().square()
        m = self.strategy.mlp_gate_activation(g_sq, self.theta.float()).to(dt)
        y = torch.cat((m * u_re, m * u_im), dim=-1)
        return F.linear(y, self.w_down.to(dt))


class Option25CrossBeamMixer(nn.Module):
    """Gated `r x r` complex cross-beam mixer + `fp32` Frobenius renormalization (`||Psi_t||_F == 1.0`)."""

    def __init__(
        self,
        strategy: Any,
        d_model: int = OPTION25_D_MODEL,
        num_heads: int = OPTION25_NUM_HEADS,
        rank: int = OPTION25_DEFAULT_RANK,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.rank = int(rank)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        eye_r = torch.eye(self.rank, dtype=torch.float32).unsqueeze(0).expand(self.num_heads, self.rank, self.rank)
        m_re = eye_r + OPTION25_BEAM_MIX_OFFDIAG_STD * torch.randn(self.num_heads, self.rank, self.rank, dtype=torch.float32)
        m_im = OPTION25_BEAM_MIX_OFFDIAG_STD * torch.randn(self.num_heads, self.rank, self.rank, dtype=torch.float32)
        self.m_beam_unitary_re = nn.Parameter(m_re)
        self.m_beam_unitary_im = nn.Parameter(m_im)
        self.w_beam_proj = nn.Parameter(torch.randn(self.num_heads, 2 * self.d_model, dtype=dt) * OPTION25_PROJ_INIT_STD)
        self.b_beam_proj = nn.Parameter(torch.full((self.num_heads,), float(strategy.beam_gate_init_bias), dtype=torch.float32))

    def forward(self, x_res_bf16: Tensor, y_bf16: Tensor) -> Tensor:
        """Mix `y` across `r` beams with `g_beam`, add to `x_res`, and `fp32`-Frobenius-normalize."""
        bsz, seq_t, rank, _ = x_res_bf16.shape
        d_m, n_h, d_h = self.d_model, self.num_heads, self.head_dim
        x_sc = beam_rms_scale_fp32(x_res_bf16)
        g_raw = F.linear(x_sc, self.w_beam_proj.to(x_res_bf16.dtype)).float() + self.b_beam_proj.view(1, 1, 1, n_h)
        g_beam = 2.0 * self.strategy.gate_01(g_raw).unsqueeze(-1)

        yr = y_bf16[..., :d_m].float().view(bsz, seq_t, rank, n_h, d_h).permute(0, 1, 3, 2, 4)
        yi = y_bf16[..., d_m:].float().view(bsz, seq_t, rank, n_h, d_h).permute(0, 1, 3, 2, 4)
        mr = self.m_beam_unitary_re.float().view(1, 1, n_h, rank, rank)
        mi = self.m_beam_unitary_im.float().view(1, 1, n_h, rank, rank)
        mix_r = torch.matmul(mr, yr) - torch.matmul(mi, yi)
        mix_i = torch.matmul(mr, yi) + torch.matmul(mi, yr)
        mix_r = mix_r.permute(0, 1, 3, 2, 4) * g_beam
        mix_i = mix_i.permute(0, 1, 3, 2, 4) * g_beam
        mixed = torch.cat((mix_r.reshape(bsz, seq_t, rank, d_m), mix_i.reshape(bsz, seq_t, rank, d_m)), dim=-1)
        return frobenius_normalize_beam_fp32(x_res_bf16.float() + mixed).to(dtype=x_res_bf16.dtype)


@dataclass(frozen=True)
class Option25BlockSpec:
    """Configuration for a single `Option25PurifiedBlock` (`<= 8` fields, Rule 2)."""

    layer_kind: LayerKind = "kraus"
    d_model: int = OPTION25_D_MODEL
    num_heads: int = OPTION25_NUM_HEADS
    rank: int = OPTION25_DEFAULT_RANK
    chunk_size: int = OPTION25_CHUNK_SIZE
    rope_base: float = OPTION25_ROPE_BASE
    mlp_expansion: float = OPTION25_MLP_EXPANSION
    use_conv: bool = True


class Option25PurifiedBlock(nn.Module):
    """Single Option 2.5 layer with `fp32` Frobenius-normalized sublayers & `0.20`-init residual scales."""

    def __init__(self, spec: Option25BlockSpec, strategy: Any) -> None:
        super().__init__()
        self.spec = spec
        self.layer_kind = spec.layer_kind
        if spec.layer_kind == "kraus":
            self.mixer: nn.Module = Option25GatedKrausDeltaNetLayer(
                strategy, d_model=spec.d_model, num_heads=spec.num_heads,
                chunk_size=spec.chunk_size, use_conv=spec.use_conv,
            )
        elif spec.layer_kind == "attn":
            self.mixer = Option25TracelessBornAttentionLayer(
                strategy, d_model=spec.d_model, num_heads=spec.num_heads,
                rope_base=spec.rope_base, use_conv=spec.use_conv,
            )
        else:
            raise ValueError(f"Unknown layer_kind={spec.layer_kind!r}")
        self.mlp = Option25QuantumMLP(strategy, d_model=spec.d_model, expansion=spec.mlp_expansion)
        self.beam_mixer = Option25CrossBeamMixer(strategy, d_model=spec.d_model, num_heads=spec.num_heads, rank=spec.rank)
        self.mixer_scale = nn.Parameter(torch.full((spec.rank,), OPTION25_RESID_SCALE_INIT, dtype=torch.float32))
        self.mlp_scale = nn.Parameter(torch.full((spec.rank,), OPTION25_RESID_SCALE_INIT, dtype=torch.float32))

    def forward(self, x_bf16: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Transform `(B, T, r, 2*D)` `bfloat16` highway state preserving `||Psi_t||_F == 1.0`."""
        mix_norm = frobenius_normalize_beam_fp32(self.mixer(x_bf16, doc_ids))
        x_mid = frobenius_normalize_beam_fp32(
            x_bf16.float() + self.mixer_scale.view(1, 1, -1, 1) * mix_norm
        ).to(dtype=x_bf16.dtype)
        y_mlp_norm = frobenius_normalize_beam_fp32(self.mlp(x_mid))
        y_scaled = (self.mlp_scale.view(1, 1, -1, 1) * y_mlp_norm).to(dtype=x_mid.dtype)
        return self.beam_mixer(x_mid, y_scaled)


__all__ = [
    "LayerKind",
    "OPTION25_ATTN_TELEM_CHUNK",
    "OPTION25_BEAM_MIX_OFFDIAG_STD",
    "OPTION25_CENTER_OFFSET",
    "OPTION25_CHUNK_SIZE",
    "OPTION25_CONV_KERNEL",
    "OPTION25_DEFAULT_RANK",
    "OPTION25_D_MODEL",
    "OPTION25_EPS_BORN",
    "OPTION25_EPS_NORM",
    "OPTION25_EPS_RAMP",
    "OPTION25_EPS_SELF",
    "OPTION25_FRAME_K",
    "OPTION25_HEAD_DIM",
    "OPTION25_IGNORE_INDEX",
    "OPTION25_MLP_ALIGN",
    "OPTION25_MLP_EXPANSION",
    "OPTION25_MLP_THETA_INIT",
    "OPTION25_NUM_HEADS",
    "OPTION25_POVM_C",
    "OPTION25_PURE_ALPHA_RAW_INIT",
    "OPTION25_PURE_ATTN_BETA_RAW_INIT",
    "OPTION25_RESID_SCALE_INIT",
    "OPTION25_ROPE_BASE",
    "OPTION25_TAU_MAX",
    "OPTION25_TAU_MIN",
    "OPTION25_VOCAB_CHUNK_SIZE",
    "Option25BlockSpec",
    "Option25CrossBeamMixer",
    "Option25GatedKrausDeltaNetLayer",
    "Option25Layer0PurifiedEmbedding",
    "Option25PureQuantumNonlinearityStrategy",
    "Option25PurifiedBlock",
    "Option25QuantumMLP",
    "Option25TracelessBornAttentionLayer",
    "alg_ramp",
    "beam_rms_scale_fp32",
    "complex_l2_normalize_fp32",
    "frobenius_normalize_beam_fp32",
    "rational_sigmoid_01",
]
