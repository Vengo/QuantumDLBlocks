"""Option 2 (`8 x d=16`) Density-Matrix Highway Layers & Pure-Quantum Strategy (`EXPERIMENT_PLAN_134.md`).

When to Use This Building Block:
- Use `Option2Layer0DensityEmbedding`, `KrausDeltaNetLayer`, `TracelessBornAttentionLayer`,
  `PacketUnitaryAndChannel`, `Option2DensityBlock`, and `PureQuantumNonlinearityStrategy` when
  building the `8 x d=16` (`2,048` packed real floats/token) full-rank complex Hermitian density-matrix
  highway architecture (`Option2DensityHighwayGPT`) with a 3:1 Kraus-DeltaNet + Traceless attention stack.
- All highway residual states stay in contiguous `torch.bfloat16` using isometric `sqrt(2)` Hermitian
  triangle packing (`pack_hermitian_isometric` / `unpack_hermitian_isometric`) with `0` `complex64`/`complex128`
  allocations and `0` forbidden nonlinearities (`exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`)
  under `nonlinearity_mode="pure_quantum"`.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_134.md` / `SPEC.md §3.2–§3.4`):
- Preserves full-rank $16 \times 16$ mixed-state superposition per packet across `T = 2048` sequences via
  decoupled-gate Kraus-DeltaNet parallel associative scans (`chunk_size = 64`), decoupled $d_{qk} = 64$
  `ComplexRoPE` traceless Born attention, $U(16)$ packet conjugation, and closed-form $K = 4$ Kraus
  jump / power-sharpening channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..functional import complex_polar_express_orth
from .packed_complex_register_density_attn import ComplexRoPE

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md & SPEC.md §3.2–§3.4
# ==============================================================================
OPTION2_NUM_PACKETS: int = 8
OPTION2_PACKET_DIM: int = 16
OPTION2_PACKED_DIM: int = OPTION2_PACKET_DIM * OPTION2_PACKET_DIM
OPTION2_HIGHWAY_DIM: int = OPTION2_NUM_PACKETS * OPTION2_PACKED_DIM
OPTION2_SQRT2: float = math.sqrt(2.0)
OPTION2_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
OPTION2_INV_D_PKT: float = 1.0 / float(OPTION2_PACKET_DIM)
OPTION2_INV_NUM_PACKETS: float = 1.0 / float(OPTION2_NUM_PACKETS)
OPTION2_EPS_NORM: float = 1.0e-7
OPTION2_EPS_TRACE: float = 1.0e-6
OPTION2_EPS_RAMP: float = 1.0e-3
OPTION2_EPS_BORN: float = 1.0e-6
OPTION2_POVM_C: float = 0.5
OPTION2_FRAME_K: int = 32
OPTION2_PURE_W_MIX_RAW_INIT: float = 0.26
OPTION2_PURE_LAMBDA_RAW_INIT: float = -0.80
OPTION2_PURE_BETA_GATE_RAW_INIT: float = -0.26
OPTION2_PURE_GAMMA_GATE_RAW_INIT: float = -0.26
OPTION2_PURE_ETA_RAW_INIT: float = -0.58
OPTION2_PURE_CHANNEL_GATE_RAW_INIT: float = -0.58
OPTION2_PURE_TAU_RAW_INIT: float = -1.80
OPTION2_PURE_ALPHA_RAW_INIT: float = 1.0
OPTION2_CHUNK_SIZE: int = 64
OPTION2_DEFAULT_DQK: int = 64
OPTION2_TAU_MAX: float = 0.80
OPTION2_EPS_SELF: float = 1.0e-4
OPTION2_KRAUS_JUMPS: int = 4
OPTION2_KRAUS_GAMMA_MAX: float = 0.95
OPTION2_ROPE_BASE: float = 10000.0
OPTION2_IGNORE_INDEX: int = -100
OPTION2_VOCAB_CHUNK_SIZE: int = 4096

ChannelOpMode = Literal["lindblad", "power"]


def alg_ramp(u: Tensor, eps: float = OPTION2_EPS_RAMP) -> Tensor:
    """Strictly positive algebraic ramp `0.5 * (u + sqrt(u^2 + eps^2))` (`0` `relu`/`clamp_min`)."""
    return 0.5 * (u + torch.sqrt(u.square() + float(eps) * float(eps)))


def rational_sigmoid_01(u: Tensor) -> Tensor:
    """Algebraic rational gate `0.5 + 0.5 * u * rsqrt(1 + u^2)` in `(0, 1)` (`0` `sigmoid`)."""
    return 0.5 + 0.5 * u * torch.rsqrt(1.0 + u.square())


class PureQuantumNonlinearityStrategy:
    """100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free nonlinearity strategy."""

    mode: str = "pure_quantum"
    w_mix_init: float = OPTION2_PURE_W_MIX_RAW_INIT
    lambda_init_bias: float = OPTION2_PURE_LAMBDA_RAW_INIT
    beta_init_bias: float = OPTION2_PURE_BETA_GATE_RAW_INIT
    gamma_init_bias: float = OPTION2_PURE_GAMMA_GATE_RAW_INIT
    eta_init_bias: float = OPTION2_PURE_ETA_RAW_INIT
    channel_init_bias: float = OPTION2_PURE_CHANNEL_GATE_RAW_INIT
    tau_init_bias: float = OPTION2_PURE_TAU_RAW_INIT

    def gate_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to `(0, 1)` via algebraic `rational_sigmoid_01`."""
        return rational_sigmoid_01(u)

    def decay_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to retention decay `1 - rational_sigmoid_01(u)` in `(0, 1)`."""
        return 1.0 - rational_sigmoid_01(u)

    def attn_score_weight(self, excess: Tensor) -> Tensor:
        """Weight positive attention threshold excess `s - tau_h` via `alg_ramp(excess)^2`."""
        return alg_ramp(excess, OPTION2_EPS_RAMP).square()

    def ramp_positive(self, x: Tensor, eps: float = 1.0e-8) -> Tensor:
        """Ensure strictly positive weights via `alg_ramp(x, eps)` without `clamp_min`."""
        return alg_ramp(x, eps=eps)

    def povm_weights_and_grad(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Compute bounded symmetric POVM weight `((1 + 0.5 s) / (1 - 0.5 s))^2` and `dw/dtheta`."""
        th = theta.float()
        inv_sq = torch.rsqrt(1.0 + th.square())
        s = th * inv_sq
        num = 1.0 + OPTION2_POVM_C * s
        den = 1.0 - OPTION2_POVM_C * s
        w = (num / den).square()
        dw_ds = 4.0 * OPTION2_POVM_C * num / (den * den.square())
        ds_dtheta = inv_sq * inv_sq.square()
        return w, dw_ds * ds_dtheta

    def povm_weights_from_theta(self, theta: Tensor) -> Tensor:
        """Compute bounded symmetric POVM weight `w_povm in (1/9, 9)` (`1.0` at `theta=0`)."""
        w, _ = self.povm_weights_and_grad(theta)
        return w

    def effective_readout_scale(self, alpha_raw: Tensor) -> Tensor:
        """Compute strictly positive `alpha_read = 2.0 * (1.0 + alg_ramp(alpha_raw))`."""
        return 2.0 * (1.0 + alg_ramp(alpha_raw.float(), OPTION2_EPS_RAMP))

    def effective_readout_scale_grad_factor(self, alpha_raw: Tensor) -> Tensor:
        """Return `d(alpha_read)/d(alpha_raw) = 1.0 + alpha_raw * rsqrt(alpha_raw^2 + eps^2)`."""
        ar = alpha_raw.float()
        return 1.0 + ar * torch.rsqrt(ar.square() + OPTION2_EPS_RAMP * OPTION2_EPS_RAMP)

    def chunked_readout_slice_loss(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Compute positive-base polynomial Born NLL sum (`0` `exp`/`softmax`/`pow`) on `(N_s, V)`."""
        alpha_read = self.effective_readout_scale(scale_param)
        w_povm = self.povm_weights_from_theta(povm_theta).float() if povm_theta is not None else 1.0
        z = 1.0 + alpha_read * (score_fp32 - OPTION2_INV_D_PKT)
        r = alg_ramp(z, OPTION2_EPS_RAMP)
        intens = r.square().square() * (w_povm.unsqueeze(0) if isinstance(w_povm, Tensor) else 1.0) + OPTION2_EPS_BORN
        z_sum = intens.sum(dim=-1)
        valid_mask = targets_s != OPTION2_IGNORE_INDEX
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
        """Compute single-pass analytical `(d_score, d_alpha_read, d_povm_w)` on `(N_s, V)`."""
        alpha_read = self.effective_readout_scale(scale_param)
        centered = score_fp32 - OPTION2_INV_D_PKT
        z = 1.0 + alpha_read * centered
        rad_z = torch.sqrt(z.square() + OPTION2_EPS_RAMP * OPTION2_EPS_RAMP)
        r = 0.5 * (z + rad_z)
        r_sq = r.square()
        p = r_sq.square()
        w_row = povm_w.unsqueeze(0) if povm_w is not None else 1.0
        intens = p * w_row + OPTION2_EPS_BORN
        z_sum = intens.sum(dim=-1)

        valid_mask = targets_s != OPTION2_IGNORE_INDEX
        tok_weight = torch.where(valid_mask, grad_per_token, 0.0)
        d_intens = (tok_weight / z_sum).unsqueeze(-1).expand_as(intens).clone()
        valid_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_rows.numel() > 0:
            valid_tgt = targets_s.index_select(0, valid_rows)
            i_tgt = intens[valid_rows, valid_tgt]
            d_intens[valid_rows, valid_tgt] -= tok_weight.index_select(0, valid_rows) / i_tgt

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
        z = 1.0 + alpha_read * (score_fp32 - OPTION2_INV_D_PKT)
        r = alg_ramp(z, OPTION2_EPS_RAMP)
        intens = r.square().square() * w_row + OPTION2_EPS_BORN
        z_sum = intens.sum(dim=-1)
        valid_mask = targets_s != OPTION2_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_tok = torch.log(z_sum) - torch.log(i_tgt)
        nll_sum = torch.where(valid_mask, nll_tok, 0.0).sum()
        preds = intens.argmax(dim=-1)
        hits = ((preds == safe_targets) & valid_mask).sum()
        return nll_sum, hits, valid_mask.sum()

    def bucket_probs(
        self,
        score_fp32: Tensor,
        valid_mask: Tensor,
        scale_param: Tensor,
        povm_theta_cand: Tensor | None,
    ) -> Tensor:
        """Compute masked within-bucket Born probs `I(t, v) / sum_{v' in V_c} I(t, v')`."""
        alpha_read = self.effective_readout_scale(scale_param)
        w_cand = self.povm_weights_from_theta(povm_theta_cand).float() if povm_theta_cand is not None else 1.0
        z = 1.0 + alpha_read * (score_fp32 - OPTION2_INV_D_PKT)
        r = alg_ramp(z, OPTION2_EPS_RAMP)
        intens_raw = r.square().square() * w_cand + OPTION2_EPS_BORN
        intens = torch.where(valid_mask, intens_raw, 0.0)
        return intens / (intens.sum(dim=-1, keepdim=True) + OPTION2_EPS_NORM)

    def bucket_nll(
        self,
        score_fp32: Tensor,
        targets_local: Tensor,
        valid_mask: Tensor,
        scale_param: Tensor,
        povm_theta_cand: Tensor | None,
    ) -> Tensor:
        """Compute within-bucket polynomial Born NLL `log(sum I) - log(I_target)`."""
        alpha_read = self.effective_readout_scale(scale_param)
        w_cand = self.povm_weights_from_theta(povm_theta_cand).float() if povm_theta_cand is not None else 1.0
        z = 1.0 + alpha_read * (score_fp32 - OPTION2_INV_D_PKT)
        r = alg_ramp(z, OPTION2_EPS_RAMP)
        intens_raw = r.square().square() * w_cand + OPTION2_EPS_BORN
        intens = torch.where(valid_mask, intens_raw, 0.0)
        z_sum = intens.sum(dim=-1) + OPTION2_EPS_NORM
        i_tgt = intens.gather(dim=-1, index=targets_local.unsqueeze(-1)).squeeze(-1)
        return torch.log(z_sum) - torch.log(i_tgt + OPTION2_EPS_BORN * 0.01)


def build_isometric_mask_tensors(
    d_h: int = OPTION2_PACKET_DIM,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build `(pack_re, pack_im_t, unpack_re_half, unpack_im_low, center_offset)` in `float32`."""
    ones = torch.ones((d_h, d_h), device=device, dtype=torch.float32)
    eye = torch.eye(d_h, device=device, dtype=torch.float32)
    upper = torch.triu(ones, diagonal=1)
    lower = torch.tril(ones, diagonal=-1)
    pack_re = eye + upper * OPTION2_SQRT2
    pack_im_t = lower * OPTION2_SQRT2
    unpack_re_half = 0.5 * eye + upper * OPTION2_INV_SQRT2
    unpack_im_low = lower * OPTION2_INV_SQRT2
    center_offset = (-eye / float(d_h)).reshape(d_h * d_h)
    return pack_re, pack_im_t, unpack_re_half, unpack_im_low, center_offset


def pack_hermitian_isometric_with_masks(
    rho_re: Tensor,
    rho_im: Tensor,
    pack_re: Tensor,
    pack_im_t: Tensor,
) -> Tensor:
    """Pack `(..., d, d)` Hermitian `(rho_re, rho_im)` into `(..., d^2)` using module buffers."""
    dt = rho_re.dtype
    pr = pack_re if pack_re.dtype == dt else pack_re.to(dtype=dt)
    pi = pack_im_t if pack_im_t.dtype == dt else pack_im_t.to(dtype=dt)
    return (rho_re * pr + rho_im.transpose(-2, -1) * pi).flatten(start_dim=-2, end_dim=-1)


def unpack_hermitian_isometric_with_masks(
    packed: Tensor,
    unpack_re_half: Tensor,
    unpack_im_low: Tensor,
    d_h: int = OPTION2_PACKET_DIM,
) -> tuple[Tensor, Tensor]:
    """Unpack `(..., d^2)` into `(..., d, d)` Hermitian `(rho_re, rho_im)` using module buffers."""
    dt = packed.dtype
    mat = packed.unflatten(dim=-1, sizes=(d_h, d_h))
    urh = unpack_re_half if unpack_re_half.dtype == dt else unpack_re_half.to(dtype=dt)
    uil = unpack_im_low if unpack_im_low.dtype == dt else unpack_im_low.to(dtype=dt)
    half_re = mat * urh
    low_im = mat * uil
    return half_re + half_re.transpose(-2, -1), low_im.transpose(-2, -1) - low_im


def pack_hermitian_isometric(rho_re: Tensor, rho_im: Tensor) -> Tensor:
    """Standalone isometric `sqrt(2)` Hermitian packer matching `impure_density_mirror_block`."""
    d_h = rho_re.size(-1)
    pack_re, pack_im_t, _, _, _ = build_isometric_mask_tensors(d_h, device=rho_re.device)
    return pack_hermitian_isometric_with_masks(rho_re, rho_im, pack_re, pack_im_t)


def unpack_hermitian_isometric(packed: Tensor, d_h: int = OPTION2_PACKET_DIM) -> tuple[Tensor, Tensor]:
    """Standalone isometric `sqrt(2)` Hermitian unpacker matching `impure_density_mirror_block`."""
    _, _, unpack_re_half, unpack_im_low, _ = build_isometric_mask_tensors(d_h, device=packed.device)
    return unpack_hermitian_isometric_with_masks(packed, unpack_re_half, unpack_im_low, d_h=d_h)


def traceless_center_packed(
    x_packed: Tensor,
    center_offset: Tensor | None = None,
    d_h: int = OPTION2_PACKET_DIM,
) -> Tensor:
    """Subtract `1/d_h` from packed diagonal coordinates in `fp32`, returning `x_packed.dtype`."""
    if center_offset is None:
        _, _, _, _, center_offset = build_isometric_mask_tensors(d_h, device=x_packed.device)
    view_shape = (1,) * (x_packed.ndim - 1) + (center_offset.numel(),)
    centered_fp32 = x_packed.float() + center_offset.view(view_shape)
    return centered_fp32.to(dtype=x_packed.dtype)


def canonicalize_density_fp32(
    rho_re: Tensor,
    rho_im: Tensor,
    eps: float = OPTION2_EPS_NORM,
) -> tuple[Tensor, Tensor]:
    """Enforce exact Hermiticity (`diag(im)==0`) and unit trace (`Tr(rho)==1`) in `fp32` (`0` `clamp_min`)."""
    r_re = 0.5 * (rho_re.float() + rho_re.float().transpose(-2, -1))
    r_im = 0.5 * (rho_im.float() - rho_im.float().transpose(-2, -1))
    tr = torch.diagonal(r_re, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    tr_safe = alg_ramp(tr, eps=eps) + float(eps)
    return r_re / tr_safe, r_im / tr_safe


def complex_l2_normalize_fp32(
    z_re: Tensor,
    z_im: Tensor,
    eps: float = OPTION2_EPS_NORM,
) -> tuple[Tensor, Tensor]:
    """Normalize complex vectors `(z_re, z_im)` along `dim=-1` in `fp32` (`0` `clamp_min`)."""
    zr = z_re.float()
    zi = z_im.float()
    norm_sq = zr.square().sum(dim=-1, keepdim=True) + zi.square().sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(norm_sq + float(eps))
    return zr * inv_norm, zi * inv_norm


def init_complex_unitary_pair_fp32(shape: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    """Initialize 2D or 3D `(u_re, u_im)` on the complex Stiefel/unitary manifold via Polar Express."""
    g_re = torch.randn(shape, dtype=torch.float32)
    g_im = torch.randn(shape, dtype=torch.float32)
    u_re, u_im = complex_polar_express_orth(g_re, g_im, steps=8, compute_dtype=torch.float32)
    return u_re.contiguous(), u_im.contiguous()


class _HermitianBufferMixin(nn.Module):
    """Mixin registering non-persistent isometric `sqrt(2)` packing buffers (`0` global cache)."""

    pack_re: Tensor
    pack_im_t: Tensor
    unpack_re_half: Tensor
    unpack_im_low: Tensor
    center_offset: Tensor

    def _register_hermitian_buffers(self, d_h: int = OPTION2_PACKET_DIM) -> None:
        pr, pi, urh, uil, co = build_isometric_mask_tensors(d_h)
        self.register_buffer("pack_re", pr, persistent=False)
        self.register_buffer("pack_im_t", pi, persistent=False)
        self.register_buffer("unpack_re_half", urh, persistent=False)
        self.register_buffer("unpack_im_low", uil, persistent=False)
        self.register_buffer("center_offset", co, persistent=False)


class Option2Layer0DensityEmbedding(_HermitianBufferMixin):
    """Layer-0 density embedding mixing private `|psi_{v,h}>` and shared `K=32` frame in `C^16`."""

    def __init__(
        self,
        vocab_size: int,
        strategy: Any,
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
        frame_k: int = OPTION2_FRAME_K,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self.frame_k = int(frame_k)
        self.strategy = strategy
        self._register_hermitian_buffers(self.packet_dim)

        p_re, p_im = complex_l2_normalize_fp32(
            torch.randn(self.vocab_size, self.num_packets, self.packet_dim, dtype=torch.float32),
            torch.randn(self.vocab_size, self.num_packets, self.packet_dim, dtype=torch.float32),
        )
        f_re, f_im = complex_l2_normalize_fp32(
            torch.randn(self.num_packets, self.frame_k, self.packet_dim, dtype=torch.float32),
            torch.randn(self.num_packets, self.frame_k, self.packet_dim, dtype=torch.float32),
        )
        self.psi_re = nn.Parameter(p_re)
        self.psi_im = nn.Parameter(p_im)
        self.frame_re = nn.Parameter(f_re)
        self.frame_im = nn.Parameter(f_im)
        self.w_mix_raw = nn.Parameter(
            torch.full((self.vocab_size, self.num_packets), float(strategy.w_mix_init), dtype=torch.float32)
        )

    def compute_frame_packed_fp32(self) -> Tensor:
        """Compute packed shared frame density `rho_frame` of shape `(H_pkt, d_pkt^2)` in `fp32`."""
        f_re, f_im = complex_l2_normalize_fp32(self.frame_re, self.frame_im)
        scale = 1.0 / float(self.frame_k)
        fr_re = (torch.matmul(f_re.transpose(-2, -1), f_re) + torch.matmul(f_im.transpose(-2, -1), f_im)) * scale
        fr_im = (torch.matmul(f_im.transpose(-2, -1), f_re) - torch.matmul(f_re.transpose(-2, -1), f_im)) * scale
        fr_re, fr_im = canonicalize_density_fp32(fr_re, fr_im)
        return pack_hermitian_isometric_with_masks(fr_re, fr_im, self.pack_re, self.pack_im_t)

    def _pack_ket_outer(self, v_re: Tensor, v_im: Tensor) -> Tensor:
        """Pack unit-norm complex kets `(..., d)` into isometric `(..., d^2)` in `fp32`."""
        vr, vi = complex_l2_normalize_fp32(v_re, v_im)
        o_re = vr.unsqueeze(-1) * vr.unsqueeze(-2) + vi.unsqueeze(-1) * vi.unsqueeze(-2)
        o_im = vi.unsqueeze(-1) * vr.unsqueeze(-2) - vr.unsqueeze(-1) * vi.unsqueeze(-2)
        return pack_hermitian_isometric_with_masks(o_re, o_im, self.pack_re, self.pack_im_t)

    def _pack_vocab_chunk_bf16(self, p_re_c: Tensor, p_im_c: Tensor) -> Tensor:
        """Synthesize one `(chunk, H_pkt * d_pkt^2)` `bfloat16` vocab density block."""
        packed_fp32 = self._pack_ket_outer(p_re_c, p_im_c)
        return packed_fp32.reshape(p_re_c.size(0), self.num_packets * self.packet_dim * self.packet_dim).to(
            dtype=torch.bfloat16
        )

    def build_vocab_packed_bf16(
        self,
        valid_vocab_size: int,
        vocab_chunk_size: int = OPTION2_VOCAB_CHUNK_SIZE,
    ) -> Tensor:
        """Synthesize `(V_act, 2048)` `bfloat16` density table in `4,096`-token checkpointed chunks."""
        v_act = int(valid_vocab_size)
        c_sz = max(1, int(vocab_chunk_size))
        need_ckpt = bool(torch.is_grad_enabled() and (self.psi_re.requires_grad or self.psi_im.requires_grad))
        chunks: list[Tensor] = []
        for v0 in range(0, v_act, c_sz):
            v1 = min(v_act, v0 + c_sz)
            pr_c = self.psi_re[v0:v1]
            pi_c = self.psi_im[v0:v1]
            if need_ckpt:
                blk = checkpoint(self._pack_vocab_chunk_bf16, pr_c, pi_c, use_reentrant=False)
            else:
                blk = self._pack_vocab_chunk_bf16(pr_c, pi_c)
            chunks.append(blk)
        return torch.cat(chunks, dim=0)

    def forward_density_fp32(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Compute Layer-0 mixture density matrices `(rho_re, rho_im)` `(B, T, H, d, d)` in `fp32`."""
        p_re, p_im = complex_l2_normalize_fp32(self.psi_re[idx], self.psi_im[idx])
        psi_rho_re = p_re.unsqueeze(-1) * p_re.unsqueeze(-2) + p_im.unsqueeze(-1) * p_im.unsqueeze(-2)
        psi_rho_im = p_im.unsqueeze(-1) * p_re.unsqueeze(-2) - p_re.unsqueeze(-1) * p_im.unsqueeze(-2)

        f_re, f_im = complex_l2_normalize_fp32(self.frame_re, self.frame_im)
        scale = 1.0 / float(self.frame_k)
        fr_re = (torch.matmul(f_re.transpose(-2, -1), f_re) + torch.matmul(f_im.transpose(-2, -1), f_im)) * scale
        fr_im = (torch.matmul(f_im.transpose(-2, -1), f_re) - torch.matmul(f_re.transpose(-2, -1), f_im)) * scale
        w = self.strategy.gate_01(self.w_mix_raw[idx].float()).unsqueeze(-1).unsqueeze(-1)
        mix_re = w * psi_rho_re + (1.0 - w) * fr_re.view(1, 1, self.num_packets, self.packet_dim, self.packet_dim)
        mix_im = w * psi_rho_im + (1.0 - w) * fr_im.view(1, 1, self.num_packets, self.packet_dim, self.packet_dim)
        return canonicalize_density_fp32(mix_re, mix_im)

    def forward(self, idx: Tensor) -> Tensor:
        """Compute packed Layer-0 density highway state `(B, T, 8, 256)` in `bfloat16`."""
        packed_psi = self._pack_ket_outer(self.psi_re[idx], self.psi_im[idx])
        packed_frame = self.compute_frame_packed_fp32().view(1, 1, self.num_packets, -1)
        w = self.strategy.gate_01(self.w_mix_raw[idx].float()).unsqueeze(-1)
        out_fp32 = w * packed_psi + (1.0 - w) * packed_frame
        return out_fp32.to(dtype=torch.bfloat16)


def _compose_kraus_pairs(
    f2_re: Tensor,
    f2_im: Tensor,
    m2_re: Tensor,
    m2_im: Tensor,
    f1_re: Tensor,
    f1_im: Tensor,
    m1_re: Tensor,
    m1_im: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Associative semigroup `(F2, M2) o (F1, M1) = (F2 F1, F2 M1 F2^H + M2)` in `fp32`."""
    fc_re = torch.matmul(f2_re, f1_re) - torch.matmul(f2_im, f1_im)
    fc_im = torch.matmul(f2_re, f1_im) + torch.matmul(f2_im, f1_re)
    t_re = torch.matmul(f2_re, m1_re) - torch.matmul(f2_im, m1_im)
    t_im = torch.matmul(f2_re, m1_im) + torch.matmul(f2_im, m1_re)
    f2t_re = f2_re.transpose(-2, -1)
    f2t_im = f2_im.transpose(-2, -1)
    mc_re = torch.matmul(t_re, f2t_re) + torch.matmul(t_im, f2t_im) + m2_re
    mc_im = torch.matmul(t_im, f2t_re) - torch.matmul(t_re, f2t_im) + m2_im
    return fc_re, fc_im, mc_re, mc_im


def _parallel_associative_scan_kraus(
    a_re: Tensor,
    a_im: Tensor,
    w_re: Tensor,
    w_im: Tensor,
    chunk_size: int = OPTION2_CHUNK_SIZE,
) -> tuple[Tensor, Tensor]:
    """Division-free `chunk_size=64` Hillis-Steele intra+inter-chunk associative scan in `fp32`."""
    bsz, n_pkt, seq_t, d_h, _ = a_re.shape
    c_sz = max(1, int(chunk_size))
    rem = seq_t % c_sz
    pad = (c_sz - rem) % c_sz
    eye = torch.eye(d_h, device=a_re.device, dtype=torch.float32)

    if pad > 0:
        eye_pad = eye.view(1, 1, 1, d_h, d_h).expand(bsz, n_pkt, pad, d_h, d_h)
        zero_pad = torch.zeros((bsz, n_pkt, pad, d_h, d_h), device=a_re.device, dtype=torch.float32)
        f_seq_re = torch.cat((a_re, eye_pad), dim=2)
        f_seq_im = torch.cat((a_im, zero_pad), dim=2)
        m_seq_re = torch.cat((w_re, zero_pad), dim=2)
        m_seq_im = torch.cat((w_im, zero_pad), dim=2)
    else:
        f_seq_re, f_seq_im, m_seq_re, m_seq_im = a_re, a_im, w_re, w_im

    t_pad = f_seq_re.size(2)
    n_c = t_pad // c_sz
    f_re = f_seq_re.view(bsz, n_pkt, n_c, c_sz, d_h, d_h)
    f_im = f_seq_im.view(bsz, n_pkt, n_c, c_sz, d_h, d_h)
    m_re = m_seq_re.view(bsz, n_pkt, n_c, c_sz, d_h, d_h)
    m_im = m_seq_im.view(bsz, n_pkt, n_c, c_sz, d_h, d_h)

    offset = 1
    while offset < c_sz:
        fc_r, fc_i, mc_r, mc_i = _compose_kraus_pairs(
            f_re[:, :, :, offset:], f_im[:, :, :, offset:], m_re[:, :, :, offset:], m_im[:, :, :, offset:],
            f_re[:, :, :, :-offset], f_im[:, :, :, :-offset], m_re[:, :, :, :-offset], m_im[:, :, :, :-offset],
        )
        f_re = torch.cat((f_re[:, :, :, :offset], fc_r), dim=3)
        f_im = torch.cat((f_im[:, :, :, :offset], fc_i), dim=3)
        m_re = torch.cat((m_re[:, :, :, :offset], mc_r), dim=3)
        m_im = torch.cat((m_im[:, :, :, :offset], mc_i), dim=3)
        offset *= 2

    m_init_re = (eye / float(d_h)).view(1, 1, 1, d_h, d_h).expand(bsz, n_pkt, 1, d_h, d_h)
    m_init_im = torch.zeros_like(m_init_re)

    if n_c > 1:
        fs_r = f_re[:, :, :, -1]
        fs_i = f_im[:, :, :, -1]
        ms_r = m_re[:, :, :, -1]
        ms_i = m_im[:, :, :, -1]
        c_off = 1
        while c_off < n_c:
            fc_r, fc_i, mc_r, mc_i = _compose_kraus_pairs(
                fs_r[:, :, c_off:], fs_i[:, :, c_off:], ms_r[:, :, c_off:], ms_i[:, :, c_off:],
                fs_r[:, :, :-c_off], fs_i[:, :, :-c_off], ms_r[:, :, :-c_off], ms_i[:, :, :-c_off],
            )
            fs_r = torch.cat((fs_r[:, :, :c_off], fc_r), dim=2)
            fs_i = torch.cat((fs_i[:, :, :c_off], fc_i), dim=2)
            ms_r = torch.cat((ms_r[:, :, :c_off], mc_r), dim=2)
            ms_i = torch.cat((ms_i[:, :, :c_off], mc_i), dim=2)
            c_off *= 2

        inv_d = 1.0 / float(d_h)
        f_prev_r = fs_r[:, :, :-1]
        f_prev_i = fs_i[:, :, :-1]
        m_tail_r = inv_d * (
            torch.matmul(f_prev_r, f_prev_r.transpose(-2, -1))
            + torch.matmul(f_prev_i, f_prev_i.transpose(-2, -1))
        ) + ms_r[:, :, :-1]
        m_tail_i = inv_d * (
            torch.matmul(f_prev_i, f_prev_r.transpose(-2, -1))
            - torch.matmul(f_prev_r, f_prev_i.transpose(-2, -1))
        ) + ms_i[:, :, :-1]
        m_prev_re = torch.cat((m_init_re, m_tail_r), dim=2).unsqueeze(3)
        m_prev_im = torch.cat((m_init_im, m_tail_i), dim=2).unsqueeze(3)
    else:
        m_prev_re = m_init_re.unsqueeze(3)
        m_prev_im = m_init_im.unsqueeze(3)

    tm_re = torch.matmul(f_re, m_prev_re) - torch.matmul(f_im, m_prev_im)
    tm_im = torch.matmul(f_re, m_prev_im) + torch.matmul(f_im, m_prev_re)
    ft_re = f_re.transpose(-2, -1)
    ft_im = f_im.transpose(-2, -1)
    out_re = (torch.matmul(tm_re, ft_re) + torch.matmul(tm_im, ft_im) + m_re).reshape(bsz, n_pkt, t_pad, d_h, d_h)
    out_im = (torch.matmul(tm_im, ft_re) - torch.matmul(tm_re, ft_im) + m_im).reshape(bsz, n_pkt, t_pad, d_h, d_h)
    return out_re[:, :, :seq_t], out_im[:, :, :seq_t]


class KrausDeltaNetLayer(_HermitianBufferMixin):
    """Kraus-DeltaNet recurrent density layer (`chunk_size=64` parallel scan, decoupled gates)."""

    def __init__(
        self,
        strategy: Any,
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
        chunk_size: int = OPTION2_CHUNK_SIZE,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self.packed_dim = self.packet_dim * self.packet_dim
        self.chunk_size = int(chunk_size)
        self._register_hermitian_buffers(self.packet_dim)

        wk_re, wk_im = init_complex_unitary_pair_fp32((self.num_packets, self.packet_dim, self.packed_dim))
        wv_re, wv_im = init_complex_unitary_pair_fp32((self.num_packets, self.packet_dim, self.packed_dim))
        self.w_k_ket_re = nn.Parameter(wk_re)
        self.w_k_ket_im = nn.Parameter(wk_im)
        self.w_v_ket_re = nn.Parameter(wv_re)
        self.w_v_ket_im = nn.Parameter(wv_im)

        proj_std = 0.02
        self.lambda_proj_w = nn.Parameter(torch.randn(self.num_packets, self.packed_dim) * proj_std)
        self.lambda_proj_b = nn.Parameter(torch.full((self.num_packets,), float(strategy.lambda_init_bias)))
        self.beta_proj_w = nn.Parameter(torch.randn(self.num_packets, self.packed_dim) * proj_std)
        self.beta_proj_b = nn.Parameter(torch.full((self.num_packets,), float(strategy.beta_init_bias)))
        self.gamma_proj_w = nn.Parameter(torch.randn(self.num_packets, self.packed_dim) * proj_std)
        self.gamma_proj_b = nn.Parameter(torch.full((self.num_packets,), float(strategy.gamma_init_bias)))
        self.eta_proj_w = nn.Parameter(torch.randn(self.num_packets, self.packed_dim) * proj_std)
        self.eta_proj_b = nn.Parameter(torch.full((self.num_packets,), float(strategy.eta_init_bias)))

    def _project_kets(self, x_cent_h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project centered packed features `(H, B*T, 256)` to unit `(k_re, k_im, v_re, v_im)`."""
        dt = x_cent_h.dtype
        k_re_raw = torch.bmm(x_cent_h, self.w_k_ket_re.to(dt).transpose(-2, -1))
        k_im_raw = torch.bmm(x_cent_h, self.w_k_ket_im.to(dt).transpose(-2, -1))
        v_re_raw = torch.bmm(x_cent_h, self.w_v_ket_re.to(dt).transpose(-2, -1))
        v_im_raw = torch.bmm(x_cent_h, self.w_v_ket_im.to(dt).transpose(-2, -1))
        k_re, k_im = complex_l2_normalize_fp32(k_re_raw, k_im_raw)
        v_re, v_im = complex_l2_normalize_fp32(v_re_raw, v_im_raw)
        return k_re, k_im, v_re, v_im

    def forward_density(self, x_packed: Tensor) -> tuple[Tensor, Tensor]:
        """Run Kraus-DeltaNet parallel scan returning `(rho_mid_re, rho_mid_im)` in `fp32`."""
        bsz, seq_t, n_pkt, d_p = x_packed.shape
        x_cent = traceless_center_packed(x_packed, self.center_offset, self.packet_dim)
        x_h = x_cent.permute(2, 0, 1, 3).reshape(n_pkt, bsz * seq_t, d_p)
        dt = x_h.dtype

        k_re, k_im, v_re, v_im = self._project_kets(x_h)
        k_re = k_re.view(n_pkt, bsz, seq_t, self.packet_dim).permute(1, 0, 2, 3)
        k_im = k_im.view(n_pkt, bsz, seq_t, self.packet_dim).permute(1, 0, 2, 3)
        v_re = v_re.view(n_pkt, bsz, seq_t, self.packet_dim).permute(1, 0, 2, 3)
        v_im = v_im.view(n_pkt, bsz, seq_t, self.packet_dim).permute(1, 0, 2, 3)

        lam_u = torch.bmm(x_h, self.lambda_proj_w.to(dt).unsqueeze(-1)).squeeze(-1).float()
        lam_u = lam_u.view(n_pkt, bsz, seq_t).permute(1, 0, 2) + self.lambda_proj_b.view(1, n_pkt, 1)
        bet_u = torch.bmm(x_h, self.beta_proj_w.to(dt).unsqueeze(-1)).squeeze(-1).float()
        bet_u = bet_u.view(n_pkt, bsz, seq_t).permute(1, 0, 2) + self.beta_proj_b.view(1, n_pkt, 1)
        gam_u = torch.bmm(x_h, self.gamma_proj_w.to(dt).unsqueeze(-1)).squeeze(-1).float()
        gam_u = gam_u.view(n_pkt, bsz, seq_t).permute(1, 0, 2) + self.gamma_proj_b.view(1, n_pkt, 1)
        eta_u = torch.bmm(x_h, self.eta_proj_w.to(dt).unsqueeze(-1)).squeeze(-1).float()
        eta_u = eta_u.view(n_pkt, bsz, seq_t).permute(1, 0, 2) + self.eta_proj_b.view(1, n_pkt, 1)

        lambda_t = self.strategy.decay_01(lam_u)
        beta_t = self.strategy.gate_01(bet_u)
        gamma_t = self.strategy.gate_01(gam_u)
        eta_t = self.strategy.gate_01(eta_u).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)

        sqrt_lam = torch.sqrt(lambda_t + OPTION2_EPS_NORM).unsqueeze(-1).unsqueeze(-1)
        eye = torch.eye(self.packet_dim, device=x_packed.device, dtype=torch.float32)

        kk_re = k_re.unsqueeze(-1) * k_re.unsqueeze(-2) + k_im.unsqueeze(-1) * k_im.unsqueeze(-2)
        kk_im = k_im.unsqueeze(-1) * k_re.unsqueeze(-2) - k_re.unsqueeze(-1) * k_im.unsqueeze(-2)
        beta_exp = beta_t.unsqueeze(-1).unsqueeze(-1)
        a_re = sqrt_lam * (eye.view(1, 1, 1, self.packet_dim, self.packet_dim) - beta_exp * kk_re)
        a_im = -sqrt_lam * (beta_exp * kk_im)

        vv_re = v_re.unsqueeze(-1) * v_re.unsqueeze(-2) + v_im.unsqueeze(-1) * v_im.unsqueeze(-2)
        vv_im = v_im.unsqueeze(-1) * v_re.unsqueeze(-2) - v_re.unsqueeze(-1) * v_im.unsqueeze(-2)
        gam_exp = gamma_t.unsqueeze(-1).unsqueeze(-1)
        iso_floor = (OPTION2_EPS_TRACE / float(self.packet_dim)) * eye.view(1, 1, 1, self.packet_dim, self.packet_dim)
        w_re = gam_exp * vv_re + iso_floor
        w_im = gam_exp * vv_im

        m_re, m_im = _parallel_associative_scan_kraus(a_re, a_im, w_re, w_im, chunk_size=self.chunk_size)
        s_re, s_im = canonicalize_density_fp32(m_re.permute(0, 2, 1, 3, 4), m_im.permute(0, 2, 1, 3, 4))

        in_re, in_im = unpack_hermitian_isometric_with_masks(
            x_packed.float(), self.unpack_re_half, self.unpack_im_low, self.packet_dim
        )
        rho_mid_re = (1.0 - eta_t) * in_re + eta_t * s_re
        rho_mid_im = (1.0 - eta_t) * in_im + eta_t * s_im
        return canonicalize_density_fp32(rho_mid_re, rho_mid_im)

    def forward(self, x_packed: Tensor) -> Tensor:
        """Apply Kraus-DeltaNet update and pack back to `(B, T, 8, 256)` `bfloat16`."""
        r_re, r_im = self.forward_density(x_packed)
        return pack_hermitian_isometric_with_masks(r_re, r_im, self.pack_re, self.pack_im_t).to(dtype=torch.bfloat16)


class TracelessBornAttentionLayer(_HermitianBufferMixin):
    """Traceless causal Born attention with decoupled `d_qk` probes, `fp32` `ComplexRoPE`, & `tau_h`."""

    def __init__(
        self,
        strategy: Any,
        d_qk: int = OPTION2_DEFAULT_DQK,
        max_seq_len: int = 2048,
        rope_base: float = OPTION2_ROPE_BASE,
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.d_qk = int(d_qk)
        self.max_seq_len = int(max_seq_len)
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self.packed_dim = self.packet_dim * self.packet_dim
        self._register_hermitian_buffers(self.packet_dim)

        wq_re, wq_im = init_complex_unitary_pair_fp32((self.num_packets, self.d_qk, self.packed_dim))
        wk_re, wk_im = init_complex_unitary_pair_fp32((self.num_packets, self.d_qk, self.packed_dim))
        self.w_q_re = nn.Parameter(wq_re)
        self.w_q_im = nn.Parameter(wq_im)
        self.w_k_re = nn.Parameter(wk_re)
        self.w_k_im = nn.Parameter(wk_im)
        self.tau_raw = nn.Parameter(torch.full((self.num_packets,), float(strategy.tau_init_bias)))
        self.rope = ComplexRoPE(d_register=self.d_qk, base=float(rope_base))

        self.register_buffer(
            "tril_mask", torch.tril(torch.ones((self.max_seq_len, self.max_seq_len), dtype=torch.bool)), persistent=False
        )
        self.register_buffer("eye_mask", torch.eye(self.max_seq_len, dtype=torch.float32), persistent=False)

    def get_tau_h(self) -> Tensor:
        """Return current per-head attention thresholds `tau_h in (0, 0.80]`."""
        return OPTION2_TAU_MAX * self.strategy.gate_01(self.tau_raw.float())

    def compute_attention_scores_and_weights(self, x_packed: Tensor) -> tuple[Tensor, Tensor]:
        """Compute centered Born scores `(B, H, T, T)` and causal weights `(B, H, T, T)` in `fp32`."""
        bsz, seq_t, n_pkt, d_p = x_packed.shape
        x_cent = traceless_center_packed(x_packed, self.center_offset, self.packet_dim)
        x_h = x_cent.permute(2, 0, 1, 3).reshape(n_pkt, bsz * seq_t, d_p)
        dt = x_h.dtype

        q_re = torch.bmm(x_h, self.w_q_re.to(dt).transpose(-2, -1)).view(n_pkt, bsz, seq_t, self.d_qk).permute(1, 0, 2, 3)
        q_im = torch.bmm(x_h, self.w_q_im.to(dt).transpose(-2, -1)).view(n_pkt, bsz, seq_t, self.d_qk).permute(1, 0, 2, 3)
        k_re = torch.bmm(x_h, self.w_k_re.to(dt).transpose(-2, -1)).view(n_pkt, bsz, seq_t, self.d_qk).permute(1, 0, 2, 3)
        k_im = torch.bmm(x_h, self.w_k_im.to(dt).transpose(-2, -1)).view(n_pkt, bsz, seq_t, self.d_qk).permute(1, 0, 2, 3)

        q_re, q_im = complex_l2_normalize_fp32(q_re, q_im)
        k_re, k_im = complex_l2_normalize_fp32(k_re, k_im)
        cos_2d, sin_2d = self.rope.get_cos_sin(seq_t, x_packed.device, torch.float32)
        cos_b = cos_2d.unsqueeze(0).unsqueeze(0)
        sin_b = sin_2d.unsqueeze(0).unsqueeze(0)

        qr_rot = q_re * cos_b - q_im * sin_b
        qi_rot = q_re * sin_b + q_im * cos_b
        kr_rot = k_re * cos_b - k_im * sin_b
        ki_rot = k_re * sin_b + k_im * cos_b

        ov_re = torch.matmul(qr_rot, kr_rot.transpose(-2, -1)) + torch.matmul(qi_rot, ki_rot.transpose(-2, -1))
        ov_im = torch.matmul(qr_rot, ki_rot.transpose(-2, -1)) - torch.matmul(qi_rot, kr_rot.transpose(-2, -1))
        scores = ov_re.square() + ov_im.square() - (1.0 / float(self.d_qk))

        tau_h = self.get_tau_h().view(1, n_pkt, 1, 1)
        if seq_t <= self.max_seq_len:
            c_mask = self.tril_mask[:seq_t, :seq_t].view(1, 1, seq_t, seq_t)
            e_mask = self.eye_mask[:seq_t, :seq_t].view(1, 1, seq_t, seq_t)
        else:
            c_mask = torch.tril(torch.ones((seq_t, seq_t), device=x_packed.device, dtype=torch.bool)).view(
                1, 1, seq_t, seq_t
            )
            e_mask = torch.eye(seq_t, device=x_packed.device, dtype=torch.float32).view(1, 1, seq_t, seq_t)

        w_raw = torch.where(c_mask, self.strategy.attn_score_weight(scores - tau_h), 0.0) + OPTION2_EPS_SELF * e_mask
        weights = w_raw / (w_raw.sum(dim=-1, keepdim=True) + OPTION2_EPS_NORM)
        return scores, weights

    def forward_density(self, x_packed: Tensor) -> tuple[Tensor, Tensor]:
        """Mix incoming densities in `bf16` and return canonicalized `fp32` `(rho_re, rho_im)`."""
        _, weights = self.compute_attention_scores_and_weights(x_packed)
        x_h = x_packed.permute(0, 2, 1, 3)
        x_attn = torch.matmul(weights.to(dtype=x_packed.dtype), x_h).permute(0, 2, 1, 3)
        r_re, r_im = unpack_hermitian_isometric_with_masks(
            x_attn.float(), self.unpack_re_half, self.unpack_im_low, self.packet_dim
        )
        return canonicalize_density_fp32(r_re, r_im)

    def forward(self, x_packed: Tensor) -> Tensor:
        """Apply Traceless Born attention and pack back to `(B, T, 8, 256)` `bfloat16`."""
        r_re, r_im = self.forward_density(x_packed)
        return pack_hermitian_isometric_with_masks(r_re, r_im, self.pack_re, self.pack_im_t).to(dtype=torch.bfloat16)


class LindbladChannelOp(nn.Module):
    """Closed-form `K=4` gated rank-1 Kraus jump channel (`gamma_k <= 0.95`, Rule 3 strategy)."""

    def __init__(
        self,
        strategy: Any,
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
        kraus_jumps: int = OPTION2_KRAUS_JUMPS,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self.kraus_jumps = int(kraus_jumps)
        self.packed_dim = self.packet_dim * self.packet_dim

        b_re, b_im = init_complex_unitary_pair_fp32((self.num_packets, self.kraus_jumps, self.packet_dim))
        self.b_re = nn.Parameter(b_re)
        self.b_im = nn.Parameter(b_im)
        a_re, a_im = complex_l2_normalize_fp32(
            torch.randn(self.num_packets, self.kraus_jumps, self.packet_dim, dtype=torch.float32),
            torch.randn(self.num_packets, self.kraus_jumps, self.packet_dim, dtype=torch.float32),
        )
        self.a_re = nn.Parameter(a_re)
        self.a_im = nn.Parameter(a_im)
        self.kraus_gate_proj_w = nn.Parameter(
            torch.randn(self.num_packets, self.kraus_jumps, self.packed_dim, dtype=torch.float32) * 0.02
        )
        self.kraus_gate_proj_b = nn.Parameter(
            torch.full((self.num_packets, self.kraus_jumps), float(strategy.channel_init_bias), dtype=torch.float32)
        )

    def forward(self, rp_re: Tensor, rp_im: Tensor, x_cent_h: Tensor) -> tuple[Tensor, Tensor]:
        """Apply `K_0 rho' K_0^H + sum_k gamma_k <b_k|rho'|b_k> |a_k><a_k|` in `fp32`."""
        bsz_t_shape = rp_re.shape[:2]
        bsz, seq_t = bsz_t_shape
        dt = x_cent_h.dtype

        gate_raw = torch.bmm(x_cent_h, self.kraus_gate_proj_w.to(dt).transpose(-2, -1)).float()
        gate_raw = gate_raw.view(self.num_packets, bsz, seq_t, self.kraus_jumps).permute(1, 2, 0, 3)
        gamma = OPTION2_KRAUS_GAMMA_MAX * self.strategy.gate_01(gate_raw + self.kraus_gate_proj_b.view(1, 1, self.num_packets, self.kraus_jumps))

        br = self.b_re.float()
        bi = self.b_im.float()
        br_view = br.view(1, 1, self.num_packets, self.kraus_jumps, self.packet_dim)
        bi_view = bi.view(1, 1, self.num_packets, self.kraus_jumps, self.packet_dim)

        c_k = (1.0 - torch.sqrt(1.0 - gamma + OPTION2_EPS_NORM)).unsqueeze(-1)
        cb_re = c_k * br_view
        cb_im = c_k * bi_view
        p_re = torch.matmul(cb_re.transpose(-2, -1), br_view) + torch.matmul(cb_im.transpose(-2, -1), bi_view)
        p_im = torch.matmul(cb_im.transpose(-2, -1), br_view) - torch.matmul(cb_re.transpose(-2, -1), bi_view)
        eye = torch.eye(self.packet_dim, device=rp_re.device, dtype=torch.float32).view(
            1, 1, 1, self.packet_dim, self.packet_dim
        )
        k0_re = eye - p_re
        k0_im = -p_im

        t_re = torch.matmul(k0_re, rp_re) - torch.matmul(k0_im, rp_im)
        t_im = torch.matmul(k0_re, rp_im) + torch.matmul(k0_im, rp_re)
        k0t_re = k0_re.transpose(-2, -1)
        k0t_im = k0_im.transpose(-2, -1)
        base_re = torch.matmul(t_re, k0t_re) + torch.matmul(t_im, k0t_im)
        base_im = torch.matmul(t_im, k0t_re) - torch.matmul(t_re, k0t_im)

        br_t = br.transpose(-2, -1).view(1, 1, self.num_packets, self.packet_dim, self.kraus_jumps)
        bi_t = bi.transpose(-2, -1).view(1, 1, self.num_packets, self.packet_dim, self.kraus_jumps)
        rb_re = torch.matmul(rp_re, br_t) - torch.matmul(rp_im, bi_t)
        rb_im = torch.matmul(rp_re, bi_t) + torch.matmul(rp_im, br_t)
        prob_k = (rb_re * br_t + rb_im * bi_t).sum(dim=-2)
        jump_w = (gamma * self.strategy.ramp_positive(prob_k, 1.0e-8)).unsqueeze(-1)

        ar, ai = complex_l2_normalize_fp32(self.a_re, self.a_im)
        ar_v = ar.view(1, 1, self.num_packets, self.kraus_jumps, self.packet_dim)
        ai_v = ai.view(1, 1, self.num_packets, self.kraus_jumps, self.packet_dim)
        ja_re = jump_w * ar_v
        ja_im = jump_w * ai_v
        jump_re = torch.matmul(ja_re.transpose(-2, -1), ar_v) + torch.matmul(ja_im.transpose(-2, -1), ai_v)
        jump_im = torch.matmul(ja_im.transpose(-2, -1), ar_v) - torch.matmul(ja_re.transpose(-2, -1), ai_v)
        return base_re + jump_re, base_im + jump_im


class PowerChannelOp(nn.Module):
    """Gated Bures-Wasserstein power sharpening `rho^2 / Tr(rho^2)` (Rule 3 strategy)."""

    def __init__(
        self,
        strategy: Any,
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self.packed_dim = self.packet_dim * self.packet_dim
        self.power_gate_proj_w = nn.Parameter(
            torch.randn(self.num_packets, self.packed_dim, dtype=torch.float32) * 0.02
        )
        self.power_gate_proj_b = nn.Parameter(
            torch.full((self.num_packets,), float(strategy.channel_init_bias), dtype=torch.float32)
        )

    def forward(self, rp_re: Tensor, rp_im: Tensor, x_cent_h: Tensor) -> tuple[Tensor, Tensor]:
        """Blend `(1 - alpha) * rho' + alpha * (rho'^2 / Tr(rho'^2))` in `fp32`."""
        bsz, seq_t = rp_re.shape[:2]
        dt = x_cent_h.dtype
        alpha_u = torch.bmm(x_cent_h, self.power_gate_proj_w.to(dt).unsqueeze(-1)).squeeze(-1).float()
        alpha_u = alpha_u.view(self.num_packets, bsz, seq_t).permute(1, 2, 0) + self.power_gate_proj_b.view(
            1, 1, self.num_packets
        )
        alpha = self.strategy.gate_01(alpha_u).unsqueeze(-1).unsqueeze(-1)

        sq_re = torch.matmul(rp_re, rp_re) - torch.matmul(rp_im, rp_im)
        sq_im = torch.matmul(rp_re, rp_im) + torch.matmul(rp_im, rp_re)
        sh_re, sh_im = canonicalize_density_fp32(sq_re, sq_im)
        return (1.0 - alpha) * rp_re + alpha * sh_re, (1.0 - alpha) * rp_im + alpha * sh_im


class PacketUnitaryAndChannel(_HermitianBufferMixin):
    """Packet-wise $U(16)$ unitary conjugation followed by `lindblad` or `power` channel op."""

    def __init__(
        self,
        strategy: Any,
        channel_op: ChannelOpMode = "lindblad",
        num_packets: int = OPTION2_NUM_PACKETS,
        packet_dim: int = OPTION2_PACKET_DIM,
        kraus_jumps: int = OPTION2_KRAUS_JUMPS,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.channel_op_name = str(channel_op)
        self.num_packets = int(num_packets)
        self.packet_dim = int(packet_dim)
        self._register_hermitian_buffers(self.packet_dim)

        u_re, u_im = init_complex_unitary_pair_fp32((self.num_packets, self.packet_dim, self.packet_dim))
        self.u_re = nn.Parameter(u_re)
        self.u_im = nn.Parameter(u_im)

        if channel_op == "lindblad":
            self.channel_impl: nn.Module = LindbladChannelOp(strategy, self.num_packets, self.packet_dim, kraus_jumps)
        elif channel_op == "power":
            self.channel_impl = PowerChannelOp(strategy, self.num_packets, self.packet_dim)
        else:
            raise ValueError(f"Unknown channel_op={channel_op!r}; expected 'lindblad' or 'power'.")

    def forward_density(self, rho_re: Tensor, rho_im: Tensor, x_packed_for_gates: Tensor) -> tuple[Tensor, Tensor]:
        """Conjugate `(rho_re, rho_im)` by `U_h` and apply channel op returning canonicalized `fp32`."""
        bsz, seq_t, n_pkt, d_p = x_packed_for_gates.shape
        x_cent = traceless_center_packed(x_packed_for_gates, self.center_offset, self.packet_dim)
        x_h = x_cent.permute(2, 0, 1, 3).reshape(n_pkt, bsz * seq_t, d_p)

        ur = self.u_re.float().view(1, 1, n_pkt, self.packet_dim, self.packet_dim)
        ui = self.u_im.float().view(1, 1, n_pkt, self.packet_dim, self.packet_dim)
        t_re = torch.matmul(ur, rho_re.float()) - torch.matmul(ui, rho_im.float())
        t_im = torch.matmul(ur, rho_im.float()) + torch.matmul(ui, rho_re.float())
        ut_re = ur.transpose(-2, -1)
        ut_im = ui.transpose(-2, -1)
        rp_re = torch.matmul(t_re, ut_re) + torch.matmul(t_im, ut_im)
        rp_im = torch.matmul(t_im, ut_re) - torch.matmul(t_re, ut_im)

        out_re, out_im = self.channel_impl(rp_re, rp_im, x_h)
        return canonicalize_density_fp32(out_re, out_im)

    def forward(self, x_packed: Tensor) -> Tensor:
        """Apply unitary conjugation + channel op to packed `(B, T, 8, 256)` `bfloat16` state."""
        r_re, r_im = unpack_hermitian_isometric_with_masks(
            x_packed.float(), self.unpack_re_half, self.unpack_im_low, self.packet_dim
        )
        out_re, out_im = self.forward_density(r_re, r_im, x_packed)
        return pack_hermitian_isometric_with_masks(out_re, out_im, self.pack_re, self.pack_im_t).to(dtype=torch.bfloat16)


@dataclass(frozen=True)
class Option2BlockSpec:
    """Configuration for a single `Option2DensityBlock` (`<= 8` fields, Rule 2)."""

    layer_kind: Literal["kraus", "attn"] = "kraus"
    channel_op: ChannelOpMode = "lindblad"
    num_packets: int = OPTION2_NUM_PACKETS
    packet_dim: int = OPTION2_PACKET_DIM
    chunk_size: int = OPTION2_CHUNK_SIZE
    d_qk: int = OPTION2_DEFAULT_DQK
    max_seq_len: int = 2048
    rope_base: float = OPTION2_ROPE_BASE


class Option2DensityBlock(_HermitianBufferMixin):
    """Single Option 2 layer combining `KrausDeltaNetLayer` or `TracelessBornAttentionLayer` + `PacketUnitaryAndChannel`."""

    def __init__(self, spec: Option2BlockSpec, strategy: Any, kraus_jumps: int = OPTION2_KRAUS_JUMPS) -> None:
        super().__init__()
        self.spec = spec
        self.layer_kind = spec.layer_kind
        self._register_hermitian_buffers(spec.packet_dim)
        if spec.layer_kind == "kraus":
            self.mixer: nn.Module = KrausDeltaNetLayer(
                strategy, num_packets=spec.num_packets, packet_dim=spec.packet_dim, chunk_size=spec.chunk_size
            )
        elif spec.layer_kind == "attn":
            self.mixer = TracelessBornAttentionLayer(
                strategy,
                d_qk=spec.d_qk,
                max_seq_len=spec.max_seq_len,
                rope_base=spec.rope_base,
                num_packets=spec.num_packets,
                packet_dim=spec.packet_dim,
            )
        else:
            raise ValueError(f"Unknown layer_kind={spec.layer_kind!r}")
        self.channel = PacketUnitaryAndChannel(
            strategy,
            channel_op=spec.channel_op,
            num_packets=spec.num_packets,
            packet_dim=spec.packet_dim,
            kraus_jumps=kraus_jumps,
        )

    def forward_density_and_pack(self, x_packed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run mixer + unitary/channel returning `(x_out_bf16, rho_fp32_re, rho_fp32_im)`."""
        mid_re, mid_im = self.mixer.forward_density(x_packed)
        mid_bf16 = pack_hermitian_isometric_with_masks(mid_re, mid_im, self.pack_re, self.pack_im_t).to(
            dtype=torch.bfloat16
        )
        out_re, out_im = self.channel.forward_density(mid_re, mid_im, mid_bf16)
        out_bf16 = pack_hermitian_isometric_with_masks(out_re, out_im, self.pack_re, self.pack_im_t).to(
            dtype=torch.bfloat16
        )
        return out_bf16, out_re, out_im

    def forward(self, x_packed: Tensor) -> Tensor:
        """Transform `(B, T, 8, 256)` `bfloat16` highway state through mixer and packet channel."""
        out_bf16, _, _ = self.forward_density_and_pack(x_packed)
        return out_bf16


__all__ = [
    "ChannelOpMode",
    "KrausDeltaNetLayer",
    "LindbladChannelOp",
    "OPTION2_CHUNK_SIZE",
    "OPTION2_DEFAULT_DQK",
    "OPTION2_EPS_BORN",
    "OPTION2_EPS_NORM",
    "OPTION2_EPS_RAMP",
    "OPTION2_EPS_SELF",
    "OPTION2_EPS_TRACE",
    "OPTION2_FRAME_K",
    "OPTION2_HIGHWAY_DIM",
    "OPTION2_INV_D_PKT",
    "OPTION2_INV_NUM_PACKETS",
    "OPTION2_KRAUS_GAMMA_MAX",
    "OPTION2_KRAUS_JUMPS",
    "OPTION2_NUM_PACKETS",
    "OPTION2_PACKED_DIM",
    "OPTION2_PACKET_DIM",
    "OPTION2_TAU_MAX",
    "OPTION2_VOCAB_CHUNK_SIZE",
    "Option2BlockSpec",
    "Option2DensityBlock",
    "Option2Layer0DensityEmbedding",
    "PacketUnitaryAndChannel",
    "PowerChannelOp",
    "PureQuantumNonlinearityStrategy",
    "TracelessBornAttentionLayer",
    "alg_ramp",
    "build_isometric_mask_tensors",
    "canonicalize_density_fp32",
    "complex_l2_normalize_fp32",
    "init_complex_unitary_pair_fp32",
    "pack_hermitian_isometric",
    "pack_hermitian_isometric_with_masks",
    "rational_sigmoid_01",
    "traceless_center_packed",
    "unpack_hermitian_isometric",
    "unpack_hermitian_isometric_with_masks",
]
