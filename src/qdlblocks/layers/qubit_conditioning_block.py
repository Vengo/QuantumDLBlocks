"""Quantum Conditioning Block, Controlled McWeeny Purifier, & Bonded MPS Injection (`Wave 91` / `M3`).

When to Use This Building Block:
- Use `QuantumConditioningBlock`, `ConditioningBlockConfig`, `ControlledMcWeenyPurifier`,
  `extract_mps_site_summary`, `inject_purified_to_mps_sites`, and `compute_doc_ids_from_tokens`
  inside `QubitEnsembleEntangledGPT` macro-blocks (`3:1`, `2:1`, or `pure_conditioning`):
  1. Extracts a phase-faithful `(B, T, M * d_sub)` ket summary over all `chi^2` MPS bond
     channels without collapsing bond rank (`extract_mps_site_summary`).
  2. Applies `ComplexLinear` `Q/K/V` projections (with rational-gated `v0` & `int8` VE residuals),
     `ComplexRoPE` / `fused_complex_norm_rope_triton`, `<BOS>`+sliding-window Flash `p=2` Born
     attention (`flash_causal_pboson_doc_sw_attn_triton`), Cross-Head Gram transport, and
     Mach-Zehnder Schur Hadamard coincidence.
  3. Purifies the rank-2 `(y_attn, y_schur)` outcome via `ControlledMcWeenyPurifier`
     (`3 Psi G - 2 Psi G^2`) with an algebraic smooth ramp ceiling (`P_ceil = 0.85`), preventing
     both Q1 pure-ket collapse (`>= 0.95`) and Q2 decoherent mush (`-> 1/d_sub`).
  4. Injects the purified rank-2 register state back into MPS sites via two learned bond probes
     `C_0, C_1` (`inject_purified_to_mps_sites`), preserving full `(chi_L, chi_R)` entanglement
     rank and exact per-site Frobenius norm.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- Native contiguous split `(re, im)` `bfloat16` throughout (`float32` reductions/norms/gates only),
  zero `torch.complex64`, and zero `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from ..kernels.flash_complex_krylov_triton import (
    HAS_COMPLEX_TRITON,
    TRITON_COMPLEX_MAX_DIM,
    TRITON_COMPLEX_MIN_DIM,
    fused_complex_norm_rope_triton,
)
from ..kernels.qubit_born_doc_attn_triton import (
    BornDocSWAttnConfig,
    flash_causal_pboson_doc_sw_attn_triton,
)
from .packed_complex_register_density_attn import ComplexLinear, ComplexRoPE
from .qubit_h3_upgrades import (
    CondSchurMode,
    blend_purity_bounded_mps_sites,
    entangle_purity_bounded_mps_sites,
)
from .qubit_tp_born_attn import TPBornAttnConfig, flash_causal_tp_born_complex_attn
from .qubit_unconstrained_ops import QKVProjMode, make_complex_or_split_linear

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md & explorer_m3_1/handoff.md
# ==============================================================================
DEFAULT_COND_NUM_REGISTERS: int = 32
DEFAULT_COND_SUBSPACE_DIM: int = 4
DEFAULT_COND_BOND_DIM: int = 4
DEFAULT_COND_NUM_HEADS: int = 8
DEFAULT_COND_WINDOW_SIZE: int = 0
DEFAULT_COND_PURITY_CEIL: float = 0.80
DEFAULT_COND_EPS: float = 1.0e-6
DEFAULT_COND_NORM_EPS: float = 1.0e-7
DEFAULT_COND_ROPE_BASE: float = 10000.0
DEFAULT_BOS_TOKEN_ID: int = 50256

COND_VAC_SCALE: float = 1.0e-3
COND_VAC_ACTIVE_SCALE: float = 0.1
COND_VAC_RAW_INIT: float = 0.25
COND_GRAM_MAX_ETA: float = 0.50
COND_GRAM_RAW_INIT: float = 0.20
COND_V0_MAX_GATE: float = 0.70
COND_VE_MAX_GATE: float = 0.85
COND_RESIDUAL_GATE_RAW_INIT: float = 0.50
COND_SCHUR_GAMMA_INIT: float = 0.25
COND_XSA_ALPHA_INIT: float = 0.0
COND_TP_GAMMA_RAW_INIT: float = 0.0

COND_MCW_PHI_INIT: float = 0.45
COND_MCW_ALPHA_INIT: float = 1.0
COND_MCW_RAMP_EPS: float = 1.0e-4
COND_MCW_MIN_DENOM: float = 0.05

COND_INJECT_MAX_ETA: float = 0.35 * (math.pi / 2.0)
COND_INJECT_RAW_INIT: float = 0.91
COND_SITE_PROBE_DIAG_SCALE: float = 0.05
COND_SITE_PROBE_NOISE_STD: float = 1.0e-3
COND_BOND_PROBE_NOISE_STD: float = 0.05


@dataclass(frozen=True)
class ConditioningBlockConfig:
    """Configuration for `QuantumConditioningBlock` (`<= 8` fields-plus-defaults)."""

    num_registers: int = DEFAULT_COND_NUM_REGISTERS
    subspace_dim: int = DEFAULT_COND_SUBSPACE_DIM
    bond_dim: int = DEFAULT_COND_BOND_DIM
    num_attn_heads: int = DEFAULT_COND_NUM_HEADS
    window_size: int = DEFAULT_COND_WINDOW_SIZE
    has_ve: bool = False
    has_v0: bool = False
    purity_ceil: float = DEFAULT_COND_PURITY_CEIL
    eps: float = DEFAULT_COND_EPS
    rope_base: float = DEFAULT_COND_ROPE_BASE
    qkv_proj_mode: QKVProjMode = "c_linear"
    shared_ve_banks: bool = False
    use_xsa: bool = False
    cond_vac_init: float | None = None
    cond_inject_eta_max: float = COND_INJECT_MAX_ETA
    cond_schur_mode: CondSchurMode = "full"
    rope_per_register: bool = False
    use_algebraic_p_vac: bool = False
    attn_tp_k: int = 0
    cond_bond_ortho: bool = False
    inject_purity_ceil: float = 0.0

    def __post_init__(self) -> None:
        if self.complex_dim % self.num_attn_heads != 0:
            raise ValueError(
                f"complex_dim ({self.complex_dim}) must be divisible by num_attn_heads ({self.num_attn_heads})"
            )
        if self.cond_schur_mode not in ("full", "light", "off"):
            raise ValueError(f"Unknown cond_schur_mode: {self.cond_schur_mode!r}")
        if self.attn_tp_k < 0:
            raise ValueError(f"attn_tp_k must be >= 0, got {self.attn_tp_k}")
        if self.attn_tp_k > 0 and self.head_dim % self.subspace_dim != 0:
            raise ValueError(
                f"TP-Born requires head_dim ({self.head_dim}) divisible by subspace_dim ({self.subspace_dim})"
            )
        if float(self.inject_purity_ceil) < 0.0:
            raise ValueError(f"inject_purity_ceil must be >= 0, got {self.inject_purity_ceil}")

    @property
    def complex_dim(self) -> int:
        """Total complex ensemble dimension `M * d_sub`."""
        return int(self.num_registers) * int(self.subspace_dim)

    @property
    def head_dim(self) -> int:
        """Complex head dimension `(M * d_sub) // H`."""
        return self.complex_dim // int(self.num_attn_heads)


def compute_doc_ids_from_tokens(
    tokens: Tensor,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
) -> Tensor:
    """Compute `<BOS>`-delimited document IDs `(B, T)` matching `entanglement_impurity_auditor`."""
    return (tokens == int(bos_token_id)).to(torch.long).cumsum(dim=1)


def _resolve_compute_dtype(tensor: Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype if enabled, else `tensor.dtype`."""
    if tensor.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _smooth_algebraic_ramp(z: Tensor, eps: float = COND_MCW_RAMP_EPS) -> Tensor:
    """Smooth `relu`-free and `clamp_min`-free ramp `0.5 * (z + sqrt(z^2 + eps^2))`."""
    return 0.5 * (z + torch.sqrt(z * z + eps * eps))


def _split_complex_l2_normalize(
    x_re: Tensor,
    x_im: Tensor,
    cos_t: Tensor | None = None,
    sin_t: Tensor | None = None,
    eps: float = DEFAULT_COND_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Normalize `(x_re, x_im)` along `-1` onto unit complex sphere with optional RoPE (`<= 8` args)."""
    d_last = x_re.size(-1)
    if (
        HAS_COMPLEX_TRITON
        and x_re.is_cuda
        and x_re.dtype != torch.float64
        and not torch.compiler.is_compiling()
        and TRITON_COMPLEX_MIN_DIM <= d_last <= TRITON_COMPLEX_MAX_DIM
    ):
        return fused_complex_norm_rope_triton(x_re, x_im, cos_theta=cos_t, sin_theta=sin_t, eps=eps)

    out_dt = _resolve_compute_dtype(x_re)
    acc_dt = torch.float64 if x_re.dtype == torch.float64 else torch.float32
    xr_f = x_re.to(dtype=acc_dt)
    xi_f = x_im.to(dtype=acc_dt)
    norm_sq = xr_f.square().sum(dim=-1, keepdim=True) + xi_f.square().sum(dim=-1, keepdim=True)
    inv_n = torch.rsqrt(norm_sq + eps)
    nr = xr_f * inv_n
    ni = xi_f * inv_n

    if cos_t is not None and sin_t is not None:
        c = cos_t.to(dtype=acc_dt)
        s = sin_t.to(dtype=acc_dt)
        while c.ndim < nr.ndim:
            c = c.unsqueeze(0)
            s = s.unsqueeze(0)
        rot_r = nr * c - ni * s
        rot_i = nr * s + ni * c
        return rot_r.to(dtype=out_dt), rot_i.to(dtype=out_dt)
    return nr.to(dtype=out_dt), ni.to(dtype=out_dt)


def _contract_site_with_probe(
    s_re: Tensor,
    s_im: Tensor,
    p_re: Tensor,
    p_im: Tensor,
) -> tuple[Tensor, Tensor]:
    """Contract site tensor `(..., d_sub, r_env)` with conjugate probe `(..., r_env)` -> `(..., d_sub)`."""
    pr = p_re.to(dtype=s_re.dtype).unsqueeze(-2)
    pi = p_im.to(dtype=s_im.dtype).unsqueeze(-2)
    out_re = (s_re * pr + s_im * pi).sum(dim=-1)
    out_im = (s_im * pr - s_re * pi).sum(dim=-1)
    return out_re, out_im


def extract_mps_site_summary(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    probe_re: Tensor | None = None,
    probe_im: Tensor | None = None,
    eps: float = DEFAULT_COND_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Extract normalized `(B, T, M * d_sub)` complex ket summary across all MPS bond channels (`<= 8` args)."""
    num_m = len(sites_re)
    bsz, seq_t, _, d_sub, _ = sites_re[0].shape

    if all(s.size(2) == 1 and s.size(4) == 1 for s in sites_re):
        raw_re = torch.stack([s[:, :, 0, :, 0] for s in sites_re], dim=2)
        raw_im = torch.stack([s[:, :, 0, :, 0] for s in sites_im], dim=2)
        norm_re, norm_im = _split_complex_l2_normalize(raw_re, raw_im, eps=eps)
        return norm_re.reshape(bsz, seq_t, num_m * d_sub), norm_im.reshape(bsz, seq_t, num_m * d_sub)

    assert probe_re is not None and probe_im is not None
    if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        chi = sites_re[1].size(2)
        s0_r = sites_re[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
        s0_i = sites_im[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
        y0_r, y0_i = _contract_site_with_probe(
            s0_r, s0_i, probe_re[0, : s0_r.size(-1)].view(1, 1, -1), probe_im[0, : s0_r.size(-1)].view(1, 1, -1)
        )

        int_r = torch.stack(sites_re[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, chi * chi)
        int_i = torch.stack(sites_im[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, chi * chi)
        yi_r, yi_i = _contract_site_with_probe(
            int_r, int_i, probe_re[1:-1].view(1, 1, num_m - 2, -1), probe_im[1:-1].view(1, 1, num_m - 2, -1)
        )

        sl_r = sites_re[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
        sl_i = sites_im[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
        yl_r, yl_i = _contract_site_with_probe(
            sl_r, sl_i, probe_re[-1, : sl_r.size(-1)].view(1, 1, -1), probe_im[-1, : sl_r.size(-1)].view(1, 1, -1)
        )

        raw_re = torch.cat([y0_r.unsqueeze(2), yi_r, yl_r.unsqueeze(2)], dim=2)
        raw_im = torch.cat([y0_i.unsqueeze(2), yi_i, yl_i.unsqueeze(2)], dim=2)
    else:
        ys_r: list[Tensor] = []
        ys_i: list[Tensor] = []
        for m in range(num_m):
            sm_r = sites_re[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
            sm_i = sites_im[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)
            r_m = sm_r.size(-1)
            yr, yi = _contract_site_with_probe(sm_r, sm_i, probe_re[m, :r_m].view(1, 1, r_m), probe_im[m, :r_m].view(1, 1, r_m))
            ys_r.append(yr)
            ys_i.append(yi)
        raw_re = torch.stack(ys_r, dim=2)
        raw_im = torch.stack(ys_i, dim=2)

    norm_re, norm_im = _split_complex_l2_normalize(raw_re, raw_im, eps=eps)
    return norm_re.reshape(bsz, seq_t, num_m * d_sub), norm_im.reshape(bsz, seq_t, num_m * d_sub)


def _orthogonalize_bond_probes(
    c0_re: Tensor,
    c0_im: Tensor,
    c1_re: Tensor,
    c1_im: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Gram-Schmidt orthogonalize `C_1` against `C_0` over bond dims and match `||C_1|| = ||C_0||` (`5` args)."""
    eps_sq = eps * eps
    n0_sq = (c0_re * c0_re + c0_im * c0_im).sum(dim=(-3, -2, -1), keepdim=True)
    dot_re = (c0_re * c1_re + c0_im * c1_im).sum(dim=(-3, -2, -1), keepdim=True)
    dot_im = (c0_re * c1_im - c0_im * c1_re).sum(dim=(-3, -2, -1), keepdim=True)
    inv_n0 = 1.0 / (n0_sq + eps_sq)
    coef_re = dot_re * inv_n0
    coef_im = dot_im * inv_n0
    c1_orth_re = c1_re - (coef_re * c0_re - coef_im * c0_im)
    c1_orth_im = c1_im - (coef_re * c0_im + coef_im * c0_re)
    n1_sq = (c1_orth_re * c1_orth_re + c1_orth_im * c1_orth_im).sum(dim=(-3, -2, -1), keepdim=True)
    scale1 = torch.sqrt(n0_sq + eps_sq) * torch.rsqrt(n1_sq + eps_sq)
    return c1_orth_re * scale1, c1_orth_im * scale1


def _inject_site_group(
    a_pair: tuple[Tensor, Tensor],
    pur_pair: tuple[Tensor, Tensor],
    bp_pair: tuple[Tensor, Tensor],
    trig_eta: tuple[Tensor, Tensor],
    eps: float,
    bond_ortho: bool = False,
) -> tuple[Tensor, Tensor]:
    """Inject rank-2 purified states `(..., d_sub, 2)` into batched MPS sites `(..., chi_l, d_sub, chi_r)` (`6` args)."""
    a_re, a_im = a_pair
    pur_sub_re, pur_sub_im = pur_pair
    bp_sub_re, bp_sub_im = bp_pair
    out_dt = _resolve_compute_dtype(a_re)
    acc_dt = torch.float64 if a_re.dtype == torch.float64 else torch.float32
    ar = a_re.to(dtype=acc_dt)
    ai = a_im.to(dtype=acc_dt)
    pr = pur_sub_re.to(dtype=acc_dt)
    pi = pur_sub_im.to(dtype=acc_dt)
    bpr = bp_sub_re.to(dtype=acc_dt)
    bpi = bp_sub_im.to(dtype=acc_dt)

    # Bond projections C_k = sum_d conj(bp_k) * A -> shape (2, B, T, [M_sub], chi_l, chi_r)
    n_lead = ar.ndim - 3
    if n_lead == 3:
        bpr_v = bpr.view(2, 1, 1, bpr.size(1), 1, bpr.size(2), 1)
        bpi_v = bpi.view(2, 1, 1, bpi.size(1), 1, bpi.size(2), 1)
        c_eta, s_eta = trig_eta[0].view(1, 1, -1, 1, 1, 1), trig_eta[1].view(1, 1, -1, 1, 1, 1)
    else:
        bpr_v = bpr.view(2, 1, 1, 1, bpr.size(1), 1)
        bpi_v = bpi.view(2, 1, 1, 1, bpi.size(1), 1)
        c_eta, s_eta = trig_eta[0].view(1, 1, 1, 1, 1), trig_eta[1].view(1, 1, 1, 1, 1)

    c_re = (bpr_v * ar.unsqueeze(0) + bpi_v * ai.unsqueeze(0)).sum(dim=-2, keepdim=True)
    c_im = (bpr_v * ai.unsqueeze(0) - bpi_v * ar.unsqueeze(0)).sum(dim=-2, keepdim=True)
    c0_re, c0_im = c_re[0], c_im[0]
    c1_re, c1_im = c_re[1], c_im[1]
    if bond_ortho and (ar.size(-3) * ar.size(-1) > 1):
        c1_re, c1_im = _orthogonalize_bond_probes(c0_re, c0_im, c1_re, c1_im, eps)

    # Delta = Psi_pur[..., 0] x C_0 + Psi_pur[..., 1] x C_1 -> (..., chi_l, d_sub, chi_r)
    pr0, pi0 = pr[..., 0].unsqueeze(-2).unsqueeze(-1), pi[..., 0].unsqueeze(-2).unsqueeze(-1)
    pr1, pi1 = pr[..., 1].unsqueeze(-2).unsqueeze(-1), pi[..., 1].unsqueeze(-2).unsqueeze(-1)
    d_re = (pr0 * c0_re - pi0 * c0_im) + (pr1 * c1_re - pi1 * c1_im)
    d_im = (pr0 * c0_im + pi0 * c0_re) + (pr1 * c1_im + pi1 * c1_re)

    norm_a = torch.sqrt((ar * ar + ai * ai).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    norm_d = torch.sqrt((d_re * d_re + d_im * d_im).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale_d = norm_a / norm_d
    d_re = d_re * scale_d
    d_im = d_im * scale_d

    blend_re = c_eta.to(dtype=acc_dt) * ar + s_eta.to(dtype=acc_dt) * d_re
    blend_im = c_eta.to(dtype=acc_dt) * ai + s_eta.to(dtype=acc_dt) * d_im
    norm_b = torch.sqrt((blend_re * blend_re + blend_im * blend_im).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale_b = norm_a / norm_b
    return (blend_re * scale_b).to(dtype=out_dt), (blend_im * scale_b).to(dtype=out_dt)


def inject_purified_to_mps_sites(
    sites_pair: tuple[list[Tensor], list[Tensor]],
    purif_pair: tuple[Tensor, Tensor],
    bond_probe_pair: tuple[Tensor, Tensor],
    eta_raw: Tensor,
    max_eta: float = COND_INJECT_MAX_ETA,
    eps: float = DEFAULT_COND_NORM_EPS,
    bond_ortho: bool | str = False,
    inject_purity_ceil: float = 0.0,
) -> tuple[list[Tensor], list[Tensor]]:
    """Inject rank-2 conditioned states into MPS sites preserving bond rank and Frobenius norm (`8 <= 8` args)."""
    sites_re, sites_im = sites_pair
    pur_re, pur_im = purif_pair
    bp_re, bp_im = bond_probe_pair
    num_m = len(sites_re)
    p_ceil = float(inject_purity_ceil)

    eta_f = eta_raw.float()
    eta = float(max_eta) * (eta_f * eta_f / (1.0 + eta_f * eta_f))
    cos_eta = torch.cos(eta)
    sin_eta = torch.sin(eta)

    if all(s.shape == sites_re[0].shape for s in sites_re):
        sr_g, si_g = torch.stack(sites_re, dim=2), torch.stack(sites_im, dim=2)
        out_re, out_im = _inject_site_group(
            (sr_g, si_g), (pur_re, pur_im), (bp_re, bp_im), (cos_eta, sin_eta), eps, bond_ortho=bond_ortho
        )
        cand_re = [out_re[:, :, m] for m in range(num_m)]
        cand_im = [out_im[:, :, m] for m in range(num_m)]
    elif num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        r0, i0 = _inject_site_group(
            (sites_re[0], sites_im[0]), (pur_re[:, :, 0], pur_im[:, :, 0]), (bp_re[:, 0], bp_im[:, 0]),
            (cos_eta[0], sin_eta[0]), eps, bond_ortho=bond_ortho,
        )
        mid_sr, mid_si = torch.stack(sites_re[1:-1], dim=2), torch.stack(sites_im[1:-1], dim=2)
        rm, im = _inject_site_group(
            (mid_sr, mid_si), (pur_re[:, :, 1:-1], pur_im[:, :, 1:-1]), (bp_re[:, 1:-1], bp_im[:, 1:-1]),
            (cos_eta[1:-1], sin_eta[1:-1]), eps, bond_ortho=bond_ortho,
        )
        rl, il = _inject_site_group(
            (sites_re[-1], sites_im[-1]), (pur_re[:, :, -1], pur_im[:, :, -1]), (bp_re[:, -1], bp_im[:, -1]),
            (cos_eta[-1], sin_eta[-1]), eps, bond_ortho=bond_ortho,
        )
        cand_re = [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl]
        cand_im = [i0] + [im[:, :, k] for k in range(num_m - 2)] + [il]
    else:
        cand_re = []
        cand_im = []
        for m in range(num_m):
            rm, im = _inject_site_group(
                (sites_re[m], sites_im[m]), (pur_re[:, :, m], pur_im[:, :, m]), (bp_re[:, m], bp_im[:, m]),
                (cos_eta[m], sin_eta[m]), eps, bond_ortho=bond_ortho,
            )
            cand_re.append(rm)
            cand_im.append(im)

    if p_ceil > 0.0:
        return blend_purity_bounded_mps_sites((sites_re, sites_im), (cand_re, cand_im), p_ceil=p_ceil, eps=eps)
    return cand_re, cand_im


class ControlledMcWeenyPurifier(nn.Module):
    """Rank-2 Controlled McWeeny cubic purification `3 Psi G - 2 Psi G^2` with smooth purity ceiling."""

    def __init__(
        self,
        subspace_dim: int = DEFAULT_COND_SUBSPACE_DIM,
        num_registers: int = DEFAULT_COND_NUM_REGISTERS,
        purity_ceil: float = DEFAULT_COND_PURITY_CEIL,
        eps: float = DEFAULT_COND_NORM_EPS,
    ) -> None:
        super().__init__()
        self.subspace_dim = int(subspace_dim)
        self.num_registers = int(num_registers)
        self.purity_ceil = float(purity_ceil)
        self.eps = float(eps)
        self.mix_phi = nn.Parameter(torch.full((1, 1, self.num_registers, 1), COND_MCW_PHI_INIT, dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.full((self.num_registers,), COND_MCW_ALPHA_INIT, dtype=torch.float32))

    def forward(
        self,
        y_attn_re: Tensor,
        y_attn_im: Tensor,
        y_schur_re: Tensor,
        y_schur_im: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Combine `(y_attn, y_schur)` `(B, T, M, d_sub)` and apply controlled McWeeny purification `(..., 2)`."""
        out_dt = _resolve_compute_dtype(y_attn_re)
        acc_dt = torch.float64 if y_attn_re.dtype == torch.float64 else torch.float32

        c_ph = torch.cos(self.mix_phi.to(dtype=acc_dt))
        s_ph = torch.sin(self.mix_phi.to(dtype=acc_dt))
        psi_re = torch.stack([c_ph * y_attn_re.to(dtype=acc_dt), s_ph * y_schur_re.to(dtype=acc_dt)], dim=-1)
        psi_im = torch.stack([c_ph * y_attn_im.to(dtype=acc_dt), s_ph * y_schur_im.to(dtype=acc_dt)], dim=-1)

        n_sq = (psi_re * psi_re + psi_im * psi_im).sum(dim=(-2, -1), keepdim=True)
        inv_n = torch.rsqrt(n_sq + self.eps)
        psi_re = psi_re * inv_n
        psi_im = psi_im * inv_n

        # 2x2 Hermitian Gram G = Psi^H @ Psi -> (B, T, M, 2, 2)
        pr_t, pi_t = psi_re.transpose(-1, -2), psi_im.transpose(-1, -2)
        g_re = torch.matmul(pr_t, psi_re) + torch.matmul(pi_t, psi_im)
        g_im = torch.matmul(pr_t, psi_im) - torch.matmul(pi_t, psi_re)
        purity = (g_re * g_re + g_im * g_im).sum(dim=(-2, -1))

        # G^2 and McWeeny step: Psi_mcw = 3 Psi G - 2 Psi G^2
        g2_re = torch.matmul(g_re, g_re) - torch.matmul(g_im, g_im)
        g2_im = torch.matmul(g_re, g_im) + torch.matmul(g_im, g_re)
        k_re = 3.0 * g_re - 2.0 * g2_re
        k_im = 3.0 * g_im - 2.0 * g2_im
        mcw_re = torch.matmul(psi_re, k_re) - torch.matmul(psi_im, k_im)
        mcw_im = torch.matmul(psi_re, k_im) + torch.matmul(psi_im, k_re)

        mcw_nsq = (mcw_re * mcw_re + mcw_im * mcw_im).sum(dim=(-2, -1), keepdim=True)
        mcw_inv = torch.rsqrt(mcw_nsq + self.eps)
        mcw_re = mcw_re * mcw_inv
        mcw_im = mcw_im * mcw_inv

        a_f = self.alpha_raw.to(dtype=acc_dt)
        alpha_gate = (a_f * a_f / (1.0 + a_f * a_f)).view(1, 1, self.num_registers)
        denom_p = max(COND_MCW_MIN_DENOM, self.purity_ceil - (1.0 / float(self.subspace_dim)))
        ceil_factor = _smooth_algebraic_ramp(self.purity_ceil - purity, eps=COND_MCW_RAMP_EPS) / denom_p
        alpha_eff = (alpha_gate * torch.minimum(ceil_factor, ceil_factor.new_ones(()))).unsqueeze(-1).unsqueeze(-1)

        pur_re = (1.0 - alpha_eff) * psi_re + alpha_eff * mcw_re
        pur_im = (1.0 - alpha_eff) * psi_im + alpha_eff * mcw_im
        pur_nsq = (pur_re * pur_re + pur_im * pur_im).sum(dim=(-2, -1), keepdim=True)
        pur_inv = torch.rsqrt(pur_nsq + self.eps)
        return (pur_re * pur_inv).to(dtype=out_dt), (pur_im * pur_inv).to(dtype=out_dt)


class QuantumConditioningBlock(nn.Module):
    """Macro-block selective conditioning layer (`100%` `exp`/`softmax`/`relu`/`clamp_min`-free, native `bf16`)."""

    def __init__(self, cfg: ConditioningBlockConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bond_dim = int(cfg.bond_dim)
        self.num_heads = int(cfg.num_attn_heads)
        self.complex_dim = cfg.complex_dim
        self.head_dim = cfg.head_dim
        self.eps = float(cfg.eps)

        self.attn_tp_k = int(cfg.attn_tp_k)
        self.regs_per_head = self.head_dim // self.subspace_dim
        self.attn_cfg = BornDocSWAttnConfig(
            window_size=int(cfg.window_size),
            eps=self.eps,
            normalize_out=False,
            return_p_noclick=bool(cfg.use_algebraic_p_vac),
        )
        self.tp_attn_cfg: TPBornAttnConfig | None = (
            TPBornAttnConfig(
                boson_k=self.attn_tp_k,
                window_size=int(cfg.window_size),
                eps=self.eps,
                return_p_noclick=bool(cfg.use_algebraic_p_vac),
            )
            if self.attn_tp_k > 0
            else None
        )
        self.q_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.k_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.v_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.out_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)

        self.cond_schur_mode: CondSchurMode = cfg.cond_schur_mode
        if self.cond_schur_mode == "full":
            self.beam1_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.beam2_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.schur_out_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.schur_gamma: nn.Parameter | None = nn.Parameter(torch.tensor(COND_SCHUR_GAMMA_INIT, dtype=torch.float32))
        elif self.cond_schur_mode == "light":
            self.register_module("beam1_proj", None)
            self.beam2_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.register_module("schur_out_proj", None)
            self.schur_gamma = nn.Parameter(torch.tensor(COND_SCHUR_GAMMA_INIT, dtype=torch.float32))
        else:
            self.register_module("beam1_proj", None)
            self.register_module("beam2_proj", None)
            self.register_module("schur_out_proj", None)
            self.register_parameter("schur_gamma", None)

        if self.attn_tp_k > 0:
            self.tp_gamma_raw: nn.Parameter | None = nn.Parameter(
                torch.full((self.num_heads, self.regs_per_head), COND_TP_GAMMA_RAW_INIT, dtype=torch.float32)
            )
        else:
            self.register_parameter("tp_gamma_raw", None)

        self.rope_per_register = (bool(cfg.rope_per_register) or self.attn_tp_k > 0) and (self.head_dim % self.subspace_dim == 0)
        rope_dim = self.subspace_dim if self.rope_per_register else self.head_dim
        self.rope = ComplexRoPE(d_register=rope_dim, base=float(cfg.rope_base))

        self.vac_scale: float = COND_VAC_ACTIVE_SCALE if cfg.cond_vac_init is not None else COND_VAC_SCALE
        vac_raw_init = (
            math.sqrt(max(0.0, float(cfg.cond_vac_init)) / self.vac_scale)
            if cfg.cond_vac_init is not None
            else COND_VAC_RAW_INIT
        )
        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), vac_raw_init, dtype=torch.float32))
        self.gram_raw = nn.Parameter(torch.tensor(COND_GRAM_RAW_INIT, dtype=torch.float32))
        if cfg.use_xsa:
            self.xsa_alpha: nn.Parameter | None = nn.Parameter(
                torch.full((self.num_heads,), COND_XSA_ALPHA_INIT, dtype=torch.float32)
            )
        else:
            self.register_parameter("xsa_alpha", None)

        if cfg.has_v0:
            self.v0_raw: nn.Parameter | None = nn.Parameter(torch.full((self.num_heads,), COND_RESIDUAL_GATE_RAW_INIT, dtype=torch.float32))
        else:
            self.register_parameter("v0_raw", None)
        if cfg.has_ve:
            self.ve_raw: nn.Parameter | None = nn.Parameter(torch.full((self.num_heads,), COND_RESIDUAL_GATE_RAW_INIT, dtype=torch.float32))
        else:
            self.register_parameter("ve_raw", None)

        if self.bond_dim > 1:
            chi_sq = self.bond_dim * self.bond_dim
            sp_re = COND_SITE_PROBE_NOISE_STD * torch.randn(self.num_registers, chi_sq, dtype=torch.float32)
            sp_im = COND_SITE_PROBE_NOISE_STD * torch.randn(self.num_registers, chi_sq, dtype=torch.float32)
            sp_re[:, 0] = 1.0
            for alpha in range(1, self.bond_dim):
                diag_idx = alpha * (self.bond_dim + 1)
                if diag_idx < chi_sq:
                    sp_re[:, diag_idx] = COND_SITE_PROBE_DIAG_SCALE
            self.site_probe_re: nn.Parameter | None = nn.Parameter(sp_re)
            self.site_probe_im: nn.Parameter | None = nn.Parameter(sp_im)
        else:
            self.register_parameter("site_probe_re", None)
            self.register_parameter("site_probe_im", None)

        bp_re = COND_BOND_PROBE_NOISE_STD * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_im = COND_BOND_PROBE_NOISE_STD * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_re[0, :, 0] = 1.0
        bp_re[1, :, min(1, self.subspace_dim - 1)] = 1.0
        self.bond_probe_re = nn.Parameter(bp_re)
        self.bond_probe_im = nn.Parameter(bp_im)
        self.inject_eta_max = float(cfg.cond_inject_eta_max)
        self.cond_bond_ortho = bool(cfg.cond_bond_ortho)
        self.inject_eta_raw = nn.Parameter(torch.full((self.num_registers,), COND_INJECT_RAW_INIT, dtype=torch.float32))
        self.purifier = ControlledMcWeenyPurifier(self.subspace_dim, self.num_registers, purity_ceil=float(cfg.purity_ceil), eps=self.eps)

    def forward_with_vac(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        doc_ids: Tensor | None = None,
        v0_pair: tuple[Tensor, Tensor] | None = None,
        ve_pair: tuple[Tensor, Tensor] | None = None,
        unet_mix_pair: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], Tensor | None]:
        """Run Born attention + Gram transport + Schur coincidence + McWeeny + MPS injection + `p_noclick` (`<= 8` args)."""
        bsz, seq_t = sites_re[0].shape[:2]
        m_num, d_sub = self.num_registers, self.subspace_dim
        h_num, d_h, d_c = self.num_heads, self.head_dim, self.complex_dim

        x_re, x_im = (
            unet_mix_pair
            if unet_mix_pair is not None
            else extract_mps_site_summary(sites_re, sites_im, self.site_probe_re, self.site_probe_im, eps=self.eps)
        )
        qr, qi = self.q_proj(x_re, x_im)
        kr, ki = self.k_proj(x_re, x_im)
        vr, vi = self.v_proj(x_re, x_im)

        qr_h = qr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        qi_h = qi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        kr_h = kr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        ki_h = ki.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vr_h = vr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vi_h = vi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)

        if v0_pair is not None and self.v0_raw is not None:
            v0_sq = self.v0_raw.float().square()
            g_v0 = (COND_V0_MAX_GATE * (v0_sq / (1.0 + v0_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
            v0r_h = v0_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vr_h.dtype)
            v0i_h = v0_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vi_h.dtype)
            vr_h = (1.0 - g_v0) * vr_h + g_v0 * v0r_h
            vi_h = (1.0 - g_v0) * vi_h + g_v0 * v0i_h

        if ve_pair is not None and self.ve_raw is not None:
            ver_h = ve_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
            vei_h = ve_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
            if self.cfg.shared_ve_banks:
                sqrt_mh = math.sqrt(max(1.0, float(m_num) / float(h_num)))
                ver_f, vei_f = ver_h.float(), vei_h.float()
                ve_inv_n = torch.rsqrt((ver_f * ver_f + vei_f * vei_f).sum(dim=-1, keepdim=True) + self.eps)
                ve_hat_r = (ver_f * (sqrt_mh * ve_inv_n)).to(dtype=vr_h.dtype)
                ve_hat_i = (vei_f * (sqrt_mh * ve_inv_n)).to(dtype=vi_h.dtype)
                ve_f = self.ve_raw.float()
                g_ve = (0.5 * (1.0 + ve_f * torch.rsqrt(1.0 + ve_f * ve_f))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
                vr_h = vr_h + g_ve * ve_hat_r
                vi_h = vi_h + g_ve * ve_hat_i
            else:
                ve_sq = self.ve_raw.float().square()
                g_ve = (COND_VE_MAX_GATE * (ve_sq / (1.0 + ve_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
                vr_h = vr_h + g_ve * ver_h.to(dtype=vr_h.dtype)
                vi_h = vi_h + g_ve * vei_h.to(dtype=vi_h.dtype)

        cos_2d, sin_2d = self.rope.get_cos_sin(seq_t, qr_h.device, torch.float32)
        vac_floor = self.eps + self.vac_scale * self.vac_raw.float().square()
        vr_h, vi_h = _split_complex_l2_normalize(vr_h, vi_h, eps=self.eps)
        if self.tp_attn_cfg is not None and self.tp_gamma_raw is not None:
            m_per_h = self.regs_per_head
            qr_reg, qi_reg = _split_complex_l2_normalize(
                qr_h.view(bsz, h_num, seq_t, m_per_h, d_sub).transpose(2, 3),
                qi_h.view(bsz, h_num, seq_t, m_per_h, d_sub).transpose(2, 3),
                cos_t=cos_2d,
                sin_t=sin_2d,
                eps=self.eps,
            )
            kr_reg, ki_reg = _split_complex_l2_normalize(
                kr_h.view(bsz, h_num, seq_t, m_per_h, d_sub).transpose(2, 3),
                ki_h.view(bsz, h_num, seq_t, m_per_h, d_sub).transpose(2, 3),
                cos_t=cos_2d,
                sin_t=sin_2d,
                eps=self.eps,
            )
            g_f = self.tp_gamma_raw.float()
            tp_gamma = float(d_sub) * (0.5 + 0.5 * g_f * torch.rsqrt(1.0 + g_f * g_f))
            attn_out = flash_causal_tp_born_complex_attn(
                (qr_reg.transpose(2, 3), qi_reg.transpose(2, 3)),
                (kr_reg.transpose(2, 3), ki_reg.transpose(2, 3)),
                (vr_h, vi_h),
                tp_gamma,
                doc_ids=doc_ids,
                vac_floor=vac_floor,
                cfg=self.tp_attn_cfg,
            )
            ret_pnc = self.tp_attn_cfg.return_p_noclick
        else:
            if self.rope_per_register and d_h > d_sub:
                m_per_h = d_h // d_sub
                cos_2d = cos_2d.repeat(1, m_per_h)
                sin_2d = sin_2d.repeat(1, m_per_h)
            qr_h, qi_h = _split_complex_l2_normalize(qr_h, qi_h, cos_t=cos_2d, sin_t=sin_2d, eps=self.eps)
            kr_h, ki_h = _split_complex_l2_normalize(kr_h, ki_h, cos_t=cos_2d, sin_t=sin_2d, eps=self.eps)
            attn_out = flash_causal_pboson_doc_sw_attn_triton(
                (qr_h, qi_h), (kr_h, ki_h), (vr_h, vi_h), doc_ids=doc_ids, vac_floor=vac_floor, cfg=self.attn_cfg
            )
            ret_pnc = self.attn_cfg.return_p_noclick
        if ret_pnc:
            ar_h, ai_h, p_noclick = attn_out
        else:
            ar_h, ai_h = attn_out
            p_noclick = None

        if self.xsa_alpha is not None:
            ar_f, ai_f = ar_h.float(), ai_h.float()
            vr_f, vi_f = vr_h.float(), vi_h.float()
            dot_re = (ar_f * vr_f + ai_f * vi_f).sum(dim=-1, keepdim=True)
            dot_im = (ai_f * vr_f - ar_f * vi_f).sum(dim=-1, keepdim=True)
            proj_re = dot_re * vr_f - dot_im * vi_f
            proj_im = dot_re * vi_f + dot_im * vr_f
            xa = self.xsa_alpha.float()
            xsa_gate = (0.5 + 0.5 * xa * torch.rsqrt(1.0 + xa * xa)).view(1, h_num, 1, 1)
            ar_h = (ar_f - xsa_gate * proj_re).to(dtype=ar_h.dtype)
            ai_h = (ai_f - xsa_gate * proj_im).to(dtype=ai_h.dtype)

        # Cross-head H x H Gram transport
        ar_t, ai_t = ar_h.transpose(1, 2), ai_h.transpose(1, 2)
        inv_h = 1.0 / float(h_num)
        g_re = (torch.matmul(ar_t, ar_t.transpose(-1, -2)) + torch.matmul(ai_t, ai_t.transpose(-1, -2))) * inv_h
        g_im = (torch.matmul(ai_t, ar_t.transpose(-1, -2)) - torch.matmul(ar_t, ai_t.transpose(-1, -2))) * inv_h
        g_raw = self.gram_raw.float()
        eta_g = (COND_GRAM_MAX_ETA * (g_raw / (1.0 + g_raw.abs()))).to(dtype=ar_t.dtype)
        a_mix_r = (ar_t + eta_g * (torch.matmul(g_re, ar_t) - torch.matmul(g_im, ai_t))).reshape(bsz, seq_t, d_c)
        a_mix_i = (ai_t + eta_g * (torch.matmul(g_re, ai_t) + torch.matmul(g_im, ar_t))).reshape(bsz, seq_t, d_c)

        yr, yi = self.out_proj(a_mix_r, a_mix_i)
        y_attn_re, y_attn_im = _split_complex_l2_normalize(
            yr.view(bsz, seq_t, m_num, d_sub), yi.view(bsz, seq_t, m_num, d_sub), eps=self.eps
        )

        # Mach-Zehnder Schur Hadamard coincidence (full / light / off)
        if self.cond_schur_mode == "full":
            assert self.beam1_proj is not None and self.beam2_proj is not None and self.schur_out_proj is not None and self.schur_gamma is not None
            ya_flat_r, ya_flat_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
            b1_r, b1_i = self.beam1_proj(ya_flat_r, ya_flat_i)
            b2_r, b2_i = self.beam2_proj(ya_flat_r, ya_flat_i)
            coinc_r = b1_r * b2_r + b1_i * b2_i
            coinc_i = b1_i * b2_r - b1_r * b2_i
            gam = (self.schur_gamma.float() * math.sqrt(float(d_h))).to(dtype=b1_r.dtype)
            sr, si = self.schur_out_proj(b1_r + gam * coinc_r, b1_i + gam * coinc_i)
            y_schur_re, y_schur_im = _split_complex_l2_normalize(
                sr.view(bsz, seq_t, m_num, d_sub), si.view(bsz, seq_t, m_num, d_sub), eps=self.eps
            )
        elif self.cond_schur_mode == "light":
            assert self.beam2_proj is not None and self.schur_gamma is not None
            ya_flat_r, ya_flat_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
            b2_r, b2_i = self.beam2_proj(ya_flat_r, ya_flat_i)
            coinc_r = ya_flat_r * b2_r + ya_flat_i * b2_i
            coinc_i = ya_flat_i * b2_r - ya_flat_r * b2_i
            gam = (self.schur_gamma.float() * math.sqrt(float(d_h))).to(dtype=ya_flat_r.dtype)
            y_schur_re, y_schur_im = _split_complex_l2_normalize(
                (ya_flat_r + gam * coinc_r).view(bsz, seq_t, m_num, d_sub),
                (ya_flat_i + gam * coinc_i).view(bsz, seq_t, m_num, d_sub),
                eps=self.eps,
            )
        else:
            y_schur_re, y_schur_im = _split_complex_l2_normalize(
                x_re.view(bsz, seq_t, m_num, d_sub), x_im.view(bsz, seq_t, m_num, d_sub), eps=self.eps
            )

        pur_re, pur_im = self.purifier(y_attn_re, y_attn_im, y_schur_re, y_schur_im)
        new_re, new_im = inject_purified_to_mps_sites(
            (sites_re, sites_im),
            (pur_re, pur_im),
            (self.bond_probe_re, self.bond_probe_im),
            self.inject_eta_raw,
            max_eta=self.inject_eta_max,
            eps=self.eps,
            bond_ortho=bool(getattr(self, "cond_bond_ortho", False)),
            # Wave 91 H3 V8b: keep conditioning injection unthrottled; enforce p_ceil unitarily post-block
            inject_purity_ceil=0.0,
        )
        xc_r, xc_i = _split_complex_l2_normalize(
            pur_re[..., 0] + pur_re[..., 1], pur_im[..., 0] + pur_im[..., 1], eps=self.eps
        )
        return new_re, new_im, (xc_r.reshape(bsz, seq_t, d_c), xc_i.reshape(bsz, seq_t, d_c)), p_noclick

    def forward(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        doc_ids: Tensor | None = None,
        v0_pair: tuple[Tensor, Tensor] | None = None,
        ve_pair: tuple[Tensor, Tensor] | None = None,
        unet_mix_pair: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor]]:
        """Run Born attention + Gram transport + Schur coincidence + McWeeny + MPS injection (`<= 8` args)."""
        new_re, new_im, xc_pair, _ = self.forward_with_vac(
            sites_re, sites_im, doc_ids, v0_pair, ve_pair, unet_mix_pair
        )
        return new_re, new_im, xc_pair


def run_purity_bounded_post_block_steps(
    sites_pair: tuple[list[Tensor], list[Tensor]],
    mlp_mod: nn.Module | None,
    psi0_hw_mod: nn.Module | None,
    layer_ctx: tuple[int, str, tuple[Tensor, Tensor]],
    blk_probes: tuple[Tensor | None, Tensor | None],
    p_ceil: float = 0.0,
    eps: float = DEFAULT_COND_NORM_EPS,
) -> tuple[list[Tensor], list[Tensor]]:
    """Run unthrottled `ChannelMLP` + `Psi0HighwayGate` and unitary `U_PSWAP` purity cap on `cond` layers (`7 <= 8` args)."""
    del eps
    out_re, out_im = sites_pair
    layer_idx, layer_kind, psi0_pair = layer_ctx
    probe_re, probe_im = blk_probes
    if mlp_mod is not None:
        out_re, out_im = mlp_mod(out_re, out_im, probe_re, probe_im)
    if psi0_hw_mod is not None:
        out_re, out_im = psi0_hw_mod(layer_idx, out_re, out_im, psi0_pair[0], psi0_pair[1])
    if float(p_ceil) > 0.0 and layer_kind == "cond":
        out_re, out_im = entangle_purity_bounded_mps_sites((out_re, out_im), p_ceil=float(p_ceil))
    return out_re, out_im


__all__ = [
    "ConditioningBlockConfig",
    "ControlledMcWeenyPurifier",
    "QuantumConditioningBlock",
    "compute_doc_ids_from_tokens",
    "extract_mps_site_summary",
    "inject_purified_to_mps_sites",
    "run_purity_bounded_post_block_steps",
]
