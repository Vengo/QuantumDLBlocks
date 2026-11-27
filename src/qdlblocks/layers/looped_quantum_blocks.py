"""Reusable Looped Quantum Transformer Building Blocks (`Wave 92` / `Track A` / `EXPERIMENT_PLAN_113.md`).

When to Use This Building Block:
- Import these flag-free, `bfloat16`-native, `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free
  primitives when constructing recurrent-depth ("looped") quantum language models (`LoopedQubitEnsembleGPT`):
  1. **Norm- & $U(1)$-Preserving Input Injection (`SU2GeodesicInputInjector`, `IsometricConcatInputInjector`)**:
     Implements Huginn-style persistent Prelude injection in split `(re, im)` MPS form without breaking
     per-site Frobenius norms or $U(1)$ phase equivariance.
  2. **Per-Loop Symmetry Breaking (`LoopStepPhaseConditioner`)**:
     Applies `int8`-exportable diagonal unitary phase rotations $e^{i\\phi_{\\text{step}, t}}$ across
     iterations $t = 1..K$ with zero matmul FLOPs to prevent rank-1 over-smoothing.
  3. **Rational Adaptive Halting & Compaction (`RationalHaltingGate`, `_compacted_causal_pboson_attn`,
     `_compacted_axis2_entangler`)**:
     Implements Ouro stick-breaking halting + MoR causal token-choice routing using pure algebraic
     rational gates $0.5(1 + u(1 + u^2)^{-1/2})$, plus RoPE- and `<BOS>`-causality-exact active-token
     compaction at eval/inference.
  4. **Eval-Only Over-Smoothing & `Q4` Diagnostics (`compute_pairwise_token_fidelity`,
     `compute_iteration_residual_and_cosine`, `summarize_mps_q4_iteration`)**:
     Reuses `entanglement_impurity_auditor.py` strictly under `@torch.no_grad()` (`0` training purity penalty).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_113.md` / `docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md`):
- Synthesizes Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`), MoR (`arXiv:2507.10524`),
  DeepLoop (`arXiv:2607.13491`), and Continuous Depth Batching onto Wave 91 `QubitEnsemble` primitives
  while keeping `LoopedQubitEnsembleGPT` well below `1,000` SLOC `--strict` (`SCRIPT_BEST_PRACTICES.md`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn

from ..benchmarks.entanglement_impurity_auditor import (
    AUDITOR_EIG_EPS,
    _compute_site_and_pair_stats,
    classify_entanglement_quadrant,
    compute_axis2_noncommutativity,
    compute_mps_transfer_factors,
    compute_tebd_bond_metrics,
)
from ..functional import complex_polar_express_orth
from ..kernels.qubit_born_doc_attn_triton import BornDocSWAttnConfig, flash_causal_pboson_doc_sw_attn_triton
from .axis2_householder_entangler import (
    Axis2HouseholderEntangler,
    _SequentialHouseholderAdjointFn,
    _safe_l2_normalize,
)
from .packed_complex_register_density_attn import ComplexLinear
from .qubit_conditioning_block import (
    COND_GRAM_MAX_ETA,
    COND_RESIDUAL_GATE_RAW_INIT,
    COND_V0_MAX_GATE,
    COND_VE_MAX_GATE,
    QuantumConditioningBlock,
    _resolve_compute_dtype,
    _split_complex_l2_normalize,
    extract_mps_site_summary,
    inject_purified_to_mps_sites,
)
from .qubit_phase_lift import Int8EquatorialPhaseTable
from .qubit_tebd_brickwork import to_single_site_purifications
from .qubit_unconstrained_ops import make_complex_or_split_linear

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_113.md §3
# ==============================================================================
LOOP_NORM_EPS: float = 1.0e-7
LOOP_INJECT_MAX_ANGLE: float = 0.35 * (math.pi / 2.0)
LOOP_INJECT_RAW_INIT: float = 0.75
LOOP_CONCAT_INIT_THETA: float = 0.25
LOOP_STEP_PHASE_INIT_STD: float = 0.15
LOOP_HALT_PROJ_INIT_STD: float = 0.0
LOOP_KL_SMOOTH_EPS: float = 1.0e-6
LOOP_MOR_PROB_EPS: float = 1.0e-4
LOOP_OVERSMOOTH_MAX_TOKENS: int = 64

InjectionMode = Literal["su2_geodesic", "isometric_concat"]
KVMode = Literal["per_step", "shared_prefix"]


def stabilize_mps_norms_bf16(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    target_norms: list[Tensor],
    eps: float = LOOP_NORM_EPS,
) -> tuple[list[Tensor], list[Tensor]]:
    """Sandwich stabilization preserving each site's canonical Frobenius norm in `bf16` (`<= 8` args)."""
    out_dt = _resolve_compute_dtype(sites_re[0])
    acc_dt = torch.float64 if sites_re[0].dtype == torch.float64 else torch.float32
    out_re: list[Tensor] = []
    out_im: list[Tensor] = []
    for sr, si, tgt in zip(sites_re, sites_im, target_norms):
        sr_f, si_f = sr.to(dtype=acc_dt), si.to(dtype=acc_dt)
        cur_n = torch.sqrt((sr_f * sr_f + si_f * si_f).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        scale = tgt.to(dtype=acc_dt) / cur_n
        out_re.append((sr_f * scale).to(dtype=out_dt))
        out_im.append((si_f * scale).to(dtype=out_dt))
    return out_re, out_im


def compute_mps_site_norms(sites_re: list[Tensor], sites_im: list[Tensor], eps: float = LOOP_NORM_EPS) -> list[Tensor]:
    """Record per-site canonical Frobenius norms `(B, T, 1, 1, 1)` for sandwich stabilization."""
    norms: list[Tensor] = []
    for sr, si in zip(sites_re, sites_im):
        sr_f, si_f = sr.float(), si.float()
        norms.append(torch.sqrt((sr_f * sr_f + si_f * si_f).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps))
    return norms


def geodesic_blend_sites(
    base_re: list[Tensor],
    base_im: list[Tensor],
    inj_re: list[Tensor],
    inj_im: list[Tensor],
    angle: Tensor,
    eps: float = LOOP_NORM_EPS,
) -> tuple[list[Tensor], list[Tensor]]:
    """Blend `cos(angle)*base + sin(angle)*inj_scaled` sitewise preserving `||base[m]||_F` (`<= 8` args)."""
    out_dt = _resolve_compute_dtype(base_re[0])
    acc_dt = torch.float64 if base_re[0].dtype == torch.float64 else torch.float32
    c_ang = torch.cos(angle.to(dtype=acc_dt))
    s_ang = torch.sin(angle.to(dtype=acc_dt))
    out_re: list[Tensor] = []
    out_im: list[Tensor] = []
    for m, (br, bi, ir, ii) in enumerate(zip(base_re, base_im, inj_re, inj_im)):
        cm = c_ang[m] if c_ang.ndim >= 1 and c_ang.numel() > 1 else c_ang
        sm = s_ang[m] if s_ang.ndim >= 1 and s_ang.numel() > 1 else s_ang
        br_f, bi_f = br.to(dtype=acc_dt), bi.to(dtype=acc_dt)
        ir_f, ii_f = ir.to(dtype=acc_dt), ii.to(dtype=acc_dt)
        nb = torch.sqrt((br_f * br_f + bi_f * bi_f).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        ni = torch.sqrt((ir_f * ir_f + ii_f * ii_f).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        si = nb / ni
        mr = cm * br_f + sm * (ir_f * si)
        mi = cm * bi_f + sm * (ii_f * si)
        nm = torch.sqrt((mr * mr + mi * mi).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        scale = nb / nm
        out_re.append((mr * scale).to(dtype=out_dt))
        out_im.append((mi * scale).to(dtype=out_dt))
    return out_re, out_im


def _apply_register_unitary_to_sites(
    proj: ComplexLinear,
    sites_re: list[Tensor],
    sites_im: list[Tensor],
) -> tuple[list[Tensor], list[Tensor]]:
    """Apply shared `(d_sub, d_sub)` `ComplexLinear` on the physical leg of every MPS site."""
    out_re: list[Tensor] = []
    out_im: list[Tensor] = []
    for sr, si in zip(sites_re, sites_im):
        # (B, T, chi_l, d_sub, chi_r) -> (B, T, chi_l, chi_r, d_sub)
        pr, pi = proj(sr.transpose(-2, -1), si.transpose(-2, -1))
        out_re.append(pr.transpose(-2, -1).contiguous())
        out_im.append(pi.transpose(-2, -1).contiguous())
    return out_re, out_im


class SU2GeodesicInputInjector(nn.Module):
    """Norm- and $U(1)$-preserving $SU(2)$ geodesic Prelude injection across loop steps (`Huginn` -> `MPS`)."""

    def __init__(
        self,
        num_registers: int,
        subspace_dim: int,
        max_loops: int,
        max_angle: float = LOOP_INJECT_MAX_ANGLE,
        eps: float = LOOP_NORM_EPS,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.max_loops = max(1, int(max_loops))
        self.max_angle = float(max_angle)
        self.eps = float(eps)
        self.proj = ComplexLinear(self.subspace_dim, self.subspace_dim)
        self.gamma_raw = nn.Parameter(
            torch.full((self.max_loops, self.num_registers), LOOP_INJECT_RAW_INIT, dtype=torch.float32)
        )

    def compute_gamma(self, loop_idx: int) -> Tensor:
        """Compute bounded $SU(2)$ geodesic angle `(num_registers,)` for `loop_idx`."""
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        gf = self.gamma_raw[idx].float()
        return self.max_angle * (gf * gf / (1.0 + gf * gf))

    def forward_from_gamma(
        self,
        cur_sites: tuple[list[Tensor], list[Tensor]],
        pre_sites: tuple[list[Tensor], list[Tensor]],
        gamma: Tensor,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Blend transformed Prelude MPS `U_inj |Psi_pre>` into `cur_sites` using pre-indexed `gamma` tensor."""
        cur_re, cur_im = cur_sites
        pre_re, pre_im = pre_sites
        u_pre_re, u_pre_im = _apply_register_unitary_to_sites(self.proj, pre_re, pre_im)
        return geodesic_blend_sites(cur_re, cur_im, u_pre_re, u_pre_im, gamma, eps=self.eps)

    def forward(
        self,
        cur_sites: tuple[list[Tensor], list[Tensor]],
        pre_sites: tuple[list[Tensor], list[Tensor]],
        loop_idx: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Blend transformed Prelude MPS `U_inj |Psi_pre>` into `cur_sites` at loop `loop_idx`."""
        return self.forward_from_gamma(cur_sites, pre_sites, self.compute_gamma(loop_idx))


class IsometricConcatInputInjector(nn.Module):
    """Wide-Stiefel `ComplexLinear(2*D_c, D_c)` concatenative Prelude injection (`Huginn` $W_a[s_{t-1}; e]$)."""

    def __init__(
        self,
        num_registers: int,
        subspace_dim: int,
        max_loops: int,
        max_angle: float = LOOP_INJECT_MAX_ANGLE,
        eps: float = LOOP_NORM_EPS,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.complex_dim = self.num_registers * self.subspace_dim
        self.max_loops = max(1, int(max_loops))
        self.max_angle = float(max_angle)
        self.eps = float(eps)

        self.concat_proj = ComplexLinear(2 * self.complex_dim, self.complex_dim)
        with torch.no_grad():
            eye_dc = torch.eye(self.complex_dim, dtype=torch.float32)
            u_r, u_i = complex_polar_express_orth(
                torch.randn(self.complex_dim, self.complex_dim, dtype=torch.float32),
                torch.randn(self.complex_dim, self.complex_dim, dtype=torch.float32),
                iters=8,
                compute_dtype=torch.float32,
            )
            c_th = math.cos(LOOP_CONCAT_INIT_THETA)
            s_th = math.sin(LOOP_CONCAT_INIT_THETA)
            self.concat_proj.weight_re[:, : self.complex_dim].copy_(c_th * eye_dc)
            self.concat_proj.weight_im[:, : self.complex_dim].zero_()
            self.concat_proj.weight_re[:, self.complex_dim :].copy_(s_th * u_r)
            self.concat_proj.weight_im[:, self.complex_dim :].copy_(s_th * u_i)

        self.gamma_raw = nn.Parameter(
            torch.full((self.max_loops, self.num_registers), LOOP_INJECT_RAW_INIT, dtype=torch.float32)
        )
        bp_r = 0.05 * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_i = 0.05 * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_r[0, :, 0] = 1.0
        bp_r[1, :, min(1, self.subspace_dim - 1)] = 1.0
        self.bond_probe_re = nn.Parameter(bp_r)
        self.bond_probe_im = nn.Parameter(bp_i)
        sp_r = 1.0e-3 * torch.randn(self.num_registers, 64, dtype=torch.float32)
        sp_i = 1.0e-3 * torch.randn(self.num_registers, 64, dtype=torch.float32)
        sp_r[:, 0] = 1.0
        self.site_probe_re = nn.Parameter(sp_r)
        self.site_probe_im = nn.Parameter(sp_i)

    def compute_gamma_raw(self, loop_idx: int) -> Tensor:
        """Select `(num_registers,)` raw injection parameter slice for `loop_idx`."""
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        return self.gamma_raw[idx]

    def forward_from_gamma_raw(
        self,
        cur_sites: tuple[list[Tensor], list[Tensor]],
        pre_sites: tuple[list[Tensor], list[Tensor]],
        gamma_raw: Tensor,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Project normalized `[x_cur; x_pre]` through wide Stiefel `W_a` using tensor `gamma_raw`."""
        cur_re, cur_im = cur_sites
        pre_re, pre_im = pre_sites
        bsz, seq_t = cur_re[0].shape[:2]
        chi_sq = (cur_re[1].size(2) ** 2) if len(cur_re) >= 3 else (cur_re[0].size(4) ** 2)
        sp_r = self.site_probe_re[:, :chi_sq] if chi_sq <= self.site_probe_re.size(1) else None
        sp_i = self.site_probe_im[:, :chi_sq] if chi_sq <= self.site_probe_im.size(1) else None
        xc_r, xc_i = extract_mps_site_summary(cur_re, cur_im, sp_r, sp_i, eps=self.eps)
        xp_r, xp_i = extract_mps_site_summary(pre_re, pre_im, sp_r, sp_i, eps=self.eps)

        inv_rt2 = 1.0 / math.sqrt(2.0)
        cat_r = torch.cat([xc_r, xp_r], dim=-1) * inv_rt2
        cat_i = torch.cat([xc_i, xp_i], dim=-1) * inv_rt2
        inj_r, inj_i = self.concat_proj(cat_r, cat_i)
        inj_r, inj_i = _split_complex_l2_normalize(
            inj_r.view(bsz, seq_t, self.num_registers, self.subspace_dim),
            inj_i.view(bsz, seq_t, self.num_registers, self.subspace_dim),
            eps=self.eps,
        )
        pur_r = torch.stack([inj_r, inj_r], dim=-1)
        pur_i = torch.stack([inj_i, inj_i], dim=-1)
        return inject_purified_to_mps_sites(
            (cur_re, cur_im),
            (pur_r, pur_i),
            (self.bond_probe_re, self.bond_probe_im),
            gamma_raw,
            max_eta=self.max_angle,
            eps=self.eps,
            bond_ortho=False,
            inject_purity_ceil=0.0,
        )

    def forward(
        self,
        cur_sites: tuple[list[Tensor], list[Tensor]],
        pre_sites: tuple[list[Tensor], list[Tensor]],
        loop_idx: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Project normalized `[x_cur; x_pre]` through wide Stiefel `W_a` and inject into MPS sites."""
        return self.forward_from_gamma_raw(cur_sites, pre_sites, self.compute_gamma_raw(loop_idx))


class LoopStepPhaseConditioner(nn.Module):
    """Zero-FLOP `int8`-safe diagonal unitary phase rotation $e^{i\\phi_{\\text{step}, t}}$ per iteration."""

    def __init__(self, max_loops: int, num_registers: int, subspace_dim: int) -> None:
        super().__init__()
        self.max_loops = max(1, int(max_loops))
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.complex_dim = self.num_registers * self.subspace_dim
        self.phase_table = Int8EquatorialPhaseTable(self.max_loops, self.complex_dim)
        self.register_buffer("_slot_indices", torch.arange(self.max_loops, dtype=torch.long), persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.phase_table.phase_fp32, mean=0.0, std=LOOP_STEP_PHASE_INIT_STD)
            self.phase_table.wrap_phases_()

    def compute_phi(self, loop_idx: int) -> Tensor:
        """Read `(num_registers, subspace_dim)` phase vector for `loop_idx`."""
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        return self.phase_table(self._slot_indices[idx : idx + 1]).view(self.num_registers, self.subspace_dim)

    def forward_from_phi(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        phi: Tensor,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Multiply each site $m$ by $e^{i\\phi_m}$ using pre-indexed `phi` tensor."""
        out_dt = _resolve_compute_dtype(sites_re[0])
        acc_dt = torch.float64 if sites_re[0].dtype == torch.float64 else torch.float32
        c_ph = torch.cos(phi.to(dtype=acc_dt))
        s_ph = torch.sin(phi.to(dtype=acc_dt))
        out_re: list[Tensor] = []
        out_im: list[Tensor] = []
        for m, (sr, si) in enumerate(zip(sites_re, sites_im)):
            cm = c_ph[m].view(1, 1, 1, self.subspace_dim, 1)
            sm = s_ph[m].view(1, 1, 1, self.subspace_dim, 1)
            sr_f, si_f = sr.to(dtype=acc_dt), si.to(dtype=acc_dt)
            out_re.append((sr_f * cm - si_f * sm).to(dtype=out_dt))
            out_im.append((sr_f * sm + si_f * cm).to(dtype=out_dt))
        return out_re, out_im

    def forward(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        loop_idx: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Multiply each site $m$ by $e^{i\\phi_{t,m}}$ along `d_sub` preserving exact Schmidt spectrum."""
        return self.forward_from_phi(sites_re, sites_im, self.compute_phi(loop_idx))


def _rational_sigmoid(u: Tensor) -> Tensor:
    """Strictly `exp`/`sigmoid`/`tanh`/`clamp_min`-free algebraic gate in `(0, 1)`."""
    u_f = u.float()
    return 0.5 * (1.0 + u_f * torch.rsqrt(1.0 + u_f * u_f))


def _inverse_rational_sigmoid(prob: float) -> float:
    """Exact scalar inverse of `_rational_sigmoid` for uniform Step-0 stick-breaking init."""
    p_c = max(1.0e-4, min(1.0 - 1.0e-4, float(prob)))
    r = 2.0 * p_c - 1.0
    return r / math.sqrt(max(1.0e-12, 1.0 - r * r))


class RationalHaltingGate(nn.Module):
    """Algebraic `exp`-free Ouro halting gate and MoR causal token-choice router (`<= 8` args)."""

    def __init__(self, complex_dim: int, max_loops: int, bias_init: float = 0.0) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.max_loops = max(1, int(max_loops))
        self.halt_proj = nn.Linear(2 * self.complex_dim, 1, bias=True)
        with torch.no_grad():
            if LOOP_HALT_PROJ_INIT_STD > 0.0:
                nn.init.normal_(self.halt_proj.weight, std=LOOP_HALT_PROJ_INIT_STD)
            else:
                self.halt_proj.weight.zero_()
            self.halt_proj.bias.fill_(float(bias_init))

        if self.max_loops > 1:
            # Initialize step biases so u=0 -> pi = (1/K, ..., 1/K) identically
            init_b = [_inverse_rational_sigmoid(1.0 / float(self.max_loops - t)) for t in range(self.max_loops - 1)]
            self.step_bias = nn.Parameter(torch.tensor(init_b, dtype=torch.float32))
        else:
            self.register_parameter("step_bias", None)

        self.register_buffer("_zero_bias", torch.zeros((), dtype=torch.float32), persistent=False)
        self.mor_router = nn.Linear(2 * self.complex_dim, self.max_loops, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.mor_router.weight, std=0.02)
            self.mor_router.bias.zero_()

    def step_bias_for(self, loop_idx: int) -> Tensor:
        """Return scalar step bias tensor for `loop_idx` (zero tensor if final/single loop)."""
        if self.step_bias is not None and loop_idx < self.step_bias.numel():
            return self.step_bias[loop_idx].float()
        return self._zero_bias

    def forward_halt_from_bias(self, x_re: Tensor, x_im: Tensor, step_bias_t: Tensor) -> Tensor:
        """Compute halting probability `h_t in (0, 1)` from pure tensor `step_bias_t` (`0` int specialization)."""
        x_cat = torch.cat([x_re, x_im], dim=-1).float()
        u = torch.nn.functional.linear(x_cat, self.halt_proj.weight.float(), self.halt_proj.bias.float()).squeeze(-1)
        return _rational_sigmoid(u + step_bias_t.float())

    def forward_halt_prob(self, x_re: Tensor, x_im: Tensor, loop_idx: int) -> Tensor:
        """Return halting probability `h_t in (0, 1)` of shape `(B, T)` without `exp` or `sigmoid`."""
        return self.forward_halt_from_bias(x_re, x_im, self.step_bias_for(loop_idx))

    def forward_mor_probs(self, x_pre_re: Tensor, x_pre_im: Tensor) -> Tensor:
        """Return causal token-choice depth probabilities `pi in (0, 1)` of shape `(B, T, K)`."""
        x_cat = torch.cat([x_pre_re, x_pre_im], dim=-1).float()
        u = torch.nn.functional.linear(x_cat, self.mor_router.weight.float(), self.mor_router.bias.float())
        w = _rational_sigmoid(u) + LOOP_MOR_PROB_EPS
        return w / w.sum(dim=-1, keepdim=True)


def compute_ouro_kl_loss(
    exit_probs: Tensor,
    kl_beta: float,
    smooth_eps: float = LOOP_KL_SMOOTH_EPS,
) -> Tensor:
    """Compute Ouro uniform-prior KL regularizer `beta * KL(pi_tilde || 1/K)` at loss readout (`0` `clamp_min`)."""
    k_loops = max(1, int(exit_probs.size(-1)))
    if k_loops <= 1 or float(kl_beta) <= 0.0:
        return exit_probs.new_zeros((), dtype=torch.float32)
    pi_s = (exit_probs.float() + float(smooth_eps)) / (1.0 + float(k_loops) * float(smooth_eps))
    kl = math.log(float(k_loops)) + (pi_s * torch.log(pi_s)).sum(dim=-1).mean()
    return float(kl_beta) * kl


def _l2_norm_and_rotate_at_positions(
    x_re: Tensor,
    x_im: Tensor,
    cos_pos: Tensor,
    sin_pos: Tensor,
    eps: float = LOOP_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Normalize `(..., d_h)` in `float32` and apply RoPE at exact original positions `pos_act`."""
    out_dt = _resolve_compute_dtype(x_re)
    acc_dt = torch.float64 if x_re.dtype == torch.float64 else torch.float32
    xr_f, xi_f = x_re.to(dtype=acc_dt), x_im.to(dtype=acc_dt)
    inv_n = torch.rsqrt((xr_f * xr_f + xi_f * xi_f).sum(dim=-1, keepdim=True) + eps)
    nr, ni = xr_f * inv_n, xi_f * inv_n
    c, s = cos_pos.to(dtype=acc_dt), sin_pos.to(dtype=acc_dt)
    while c.ndim < nr.ndim:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    return (nr * c - ni * s).to(dtype=out_dt), (nr * s + ni * c).to(dtype=out_dt)


def _finish_cond_post_attn(
    blk: QuantumConditioningBlock,
    sites_pair: tuple[list[Tensor], list[Tensor]],
    attn_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    x_shape: tuple[int, int],
    x_pre_pair: tuple[Tensor, Tensor] | None = None,
) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor]]:
    """Run XSA, Cross-Head Gram, `out_proj`, Schur coincidence, McWeeny, and MPS inject (`<= 8` args)."""
    sites_re, sites_im = sites_pair
    ar_h, ai_h = attn_pair
    vr_h, vi_h = v_pair
    bsz, seq_t = x_shape
    h_num, d_h = blk.num_heads, blk.head_dim
    m_num, d_sub, d_c = blk.num_registers, blk.subspace_dim, blk.complex_dim

    if blk.xsa_alpha is not None:
        ar_f, ai_f = ar_h.float(), ai_h.float()
        vr_f, vi_f = vr_h.float(), vi_h.float()
        dot_re = (ar_f * vr_f + ai_f * vi_f).sum(dim=-1, keepdim=True)
        dot_im = (ai_f * vr_f - ar_f * vi_f).sum(dim=-1, keepdim=True)
        xa = blk.xsa_alpha.float()
        xsa_gate = (0.5 + 0.5 * xa * torch.rsqrt(1.0 + xa * xa)).view(1, h_num, 1, 1)
        ar_h = (ar_f - xsa_gate * (dot_re * vr_f - dot_im * vi_f)).to(dtype=ar_h.dtype)
        ai_h = (ai_f - xsa_gate * (dot_re * vi_f + dot_im * vr_f)).to(dtype=ai_h.dtype)

    ar_t, ai_t = ar_h.transpose(1, 2), ai_h.transpose(1, 2)
    inv_h = 1.0 / float(h_num)
    g_re = (torch.matmul(ar_t, ar_t.transpose(-1, -2)) + torch.matmul(ai_t, ai_t.transpose(-1, -2))) * inv_h
    g_im = (torch.matmul(ai_t, ar_t.transpose(-1, -2)) - torch.matmul(ar_t, ai_t.transpose(-1, -2))) * inv_h
    g_raw = blk.gram_raw.float()
    eta_g = (COND_GRAM_MAX_ETA * (g_raw / (1.0 + g_raw.abs()))).to(dtype=ar_t.dtype)
    a_mix_r = (ar_t + eta_g * (torch.matmul(g_re, ar_t) - torch.matmul(g_im, ai_t))).reshape(bsz, seq_t, d_c)
    a_mix_i = (ai_t + eta_g * (torch.matmul(g_re, ai_t) + torch.matmul(g_im, ar_t))).reshape(bsz, seq_t, d_c)

    yr, yi = blk.out_proj(a_mix_r, a_mix_i)
    y_attn_re, y_attn_im = _split_complex_l2_normalize(
        yr.view(bsz, seq_t, m_num, d_sub), yi.view(bsz, seq_t, m_num, d_sub), eps=blk.eps
    )
    if blk.cond_schur_mode == "full":
        assert blk.beam1_proj is not None and blk.beam2_proj is not None and blk.schur_out_proj is not None and blk.schur_gamma is not None
        ya_r, ya_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
        b1_r, b1_i = blk.beam1_proj(ya_r, ya_i)
        b2_r, b2_i = blk.beam2_proj(ya_r, ya_i)
        gam = (blk.schur_gamma.float() * math.sqrt(float(d_h))).to(dtype=b1_r.dtype)
        sr, si = blk.schur_out_proj(b1_r + gam * (b1_r * b2_r + b1_i * b2_i), b1_i + gam * (b1_i * b2_r - b1_r * b2_i))
        y_schur_re, y_schur_im = _split_complex_l2_normalize(sr.view(bsz, seq_t, m_num, d_sub), si.view(bsz, seq_t, m_num, d_sub), eps=blk.eps)
    elif blk.cond_schur_mode == "light":
        assert blk.beam2_proj is not None and blk.schur_gamma is not None
        ya_r, ya_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
        b2_r, b2_i = blk.beam2_proj(ya_r, ya_i)
        gam = (blk.schur_gamma.float() * math.sqrt(float(d_h))).to(dtype=ya_r.dtype)
        y_schur_re, y_schur_im = _split_complex_l2_normalize(
            (ya_r + gam * (ya_r * b2_r + ya_i * b2_i)).view(bsz, seq_t, m_num, d_sub),
            (ya_i + gam * (ya_i * b2_r - ya_r * b2_i)).view(bsz, seq_t, m_num, d_sub),
            eps=blk.eps,
        )
    else:
        pre_r, pre_i = (
            x_pre_pair
            if x_pre_pair is not None
            else extract_mps_site_summary(sites_re, sites_im, blk.site_probe_re, blk.site_probe_im, eps=blk.eps)
        )
        y_schur_re, y_schur_im = _split_complex_l2_normalize(
            pre_r.to(dtype=y_attn_re.dtype).view(bsz, seq_t, m_num, d_sub),
            pre_i.to(dtype=y_attn_im.dtype).view(bsz, seq_t, m_num, d_sub),
            eps=blk.eps,
        )

    pur_re, pur_im = blk.purifier(y_attn_re, y_attn_im, y_schur_re, y_schur_im)
    new_re, new_im = inject_purified_to_mps_sites(
        (sites_re, sites_im), (pur_re, pur_im), (blk.bond_probe_re, blk.bond_probe_im),
        blk.inject_eta_raw, max_eta=blk.inject_eta_max, eps=blk.eps,
        bond_ortho=bool(getattr(blk, "cond_bond_ortho", False)), inject_purity_ceil=0.0,
    )
    xc_r, xc_i = _split_complex_l2_normalize(pur_re[..., 0] + pur_re[..., 1], pur_im[..., 0] + pur_im[..., 1], eps=blk.eps)
    return new_re, new_im, (xc_r.reshape(bsz, seq_t, d_c), xc_i.reshape(bsz, seq_t, d_c))


def _mix_v0_ve_heads(
    blk: QuantumConditioningBlock,
    vr_h: Tensor,
    vi_h: Tensor,
    v0_pair: tuple[Tensor, Tensor] | None,
    ve_pair: tuple[Tensor, Tensor] | None,
    shape_bth: tuple[int, int, int, int],
) -> tuple[Tensor, Tensor]:
    """Mix `v0_pair` and `ve_pair` into head-shaped `(B, H, T, d_h)` values (`<= 8` args)."""
    bsz, seq_t, h_num, d_h = shape_bth
    if v0_pair is not None and blk.v0_raw is not None:
        v0_sq = blk.v0_raw.float().square()
        g_v0 = (COND_V0_MAX_GATE * (v0_sq / (1.0 + v0_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
        v0r = v0_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vr_h.dtype)
        v0i = v0_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vi_h.dtype)
        vr_h = (1.0 - g_v0) * vr_h + g_v0 * v0r
        vi_h = (1.0 - g_v0) * vi_h + g_v0 * v0i
    if ve_pair is not None and blk.ve_raw is not None:
        ver_h = ve_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vei_h = ve_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        if blk.cfg.shared_ve_banks:
            sqrt_mh = math.sqrt(max(1.0, float(blk.num_registers) / float(h_num)))
            ver_f, vei_f = ver_h.float(), vei_h.float()
            ve_inv = torch.rsqrt((ver_f * ver_f + vei_f * vei_f).sum(dim=-1, keepdim=True) + blk.eps)
            ve_f = blk.ve_raw.float()
            g_ve = (0.5 * (1.0 + ve_f * torch.rsqrt(1.0 + ve_f * ve_f))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
            vr_h = vr_h + g_ve * (ver_f * (sqrt_mh * ve_inv)).to(dtype=vr_h.dtype)
            vi_h = vi_h + g_ve * (vei_f * (sqrt_mh * ve_inv)).to(dtype=vi_h.dtype)
        else:
            ve_sq = blk.ve_raw.float().square()
            g_ve = (COND_VE_MAX_GATE * (ve_sq / (1.0 + ve_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
            vr_h = vr_h + g_ve * ver_h.to(dtype=vr_h.dtype)
            vi_h = vi_h + g_ve * vei_h.to(dtype=vi_h.dtype)
    return _split_complex_l2_normalize(vr_h, vi_h, eps=blk.eps)


def run_cond_block_kv_aware(
    blk: QuantumConditioningBlock,
    sites_pair: tuple[list[Tensor], list[Tensor]],
    ctx_pack: tuple[Tensor, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None],
    cached_kv: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    use_shared_prefix: bool = False,
    frozen_kv_pair: tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
    use_fp32_attn_cpu: bool = False,
    compiled_map: dict[Any, Any] | None = None,
) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], Tensor | None, tuple[Tensor, Tensor, Tensor, Tensor] | None]:
    """Run `QuantumConditioningBlock` supporting `per_step`, `shared_prefix`, and frozen adaptive KV (`<= 8` args)."""
    sites_re, sites_im = sites_pair
    doc_ids, v0_pair, ve_pair = ctx_pack
    if (not use_shared_prefix and cached_kv is None and frozen_kv_pair is None) or blk.tp_attn_cfg is not None:
        cond_fn = compiled_map.get(id(blk)) if compiled_map is not None else None
        if cond_fn is not None:
            new_re, new_im, x_p, p_nc = cond_fn(sites_re, sites_im, doc_ids, v0_pair, ve_pair, None)
        else:
            new_re, new_im, x_p, p_nc = blk.forward_with_vac(sites_re, sites_im, doc_ids, v0_pair, ve_pair, None)
        return new_re, new_im, x_p, p_nc, None

    bsz, seq_t = sites_re[0].shape[:2]
    h_num, d_h = blk.num_heads, blk.head_dim
    x_re, x_im = extract_mps_site_summary(sites_re, sites_im, blk.site_probe_re, blk.site_probe_im, eps=blk.eps)
    q_fn = compiled_map.get(("q_proj", id(blk))) if compiled_map is not None else None
    qr, qi = q_fn(x_re, x_im) if q_fn is not None else blk.q_proj(x_re, x_im)
    qr_h = qr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
    qi_h = qi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
    cos_2d, sin_2d = blk.rope.get_cos_sin(seq_t, qr_h.device, torch.float32)
    if blk.rope_per_register and d_h > blk.subspace_dim:
        m_per_h = d_h // blk.subspace_dim
        cos_2d, sin_2d = cos_2d.repeat(1, m_per_h), sin_2d.repeat(1, m_per_h)
    qr_h, qi_h = _split_complex_l2_normalize(qr_h, qi_h, cos_t=cos_2d, sin_t=sin_2d, eps=blk.eps)

    if cached_kv is not None:
        kr_h, ki_h, vr_h, vi_h = cached_kv
    else:
        k_fn = compiled_map.get(("k_proj", id(blk))) if compiled_map is not None else None
        v_fn = compiled_map.get(("v_proj", id(blk))) if compiled_map is not None else None
        kr, ki = k_fn(x_re, x_im) if k_fn is not None else blk.k_proj(x_re, x_im)
        vr, vi = v_fn(x_re, x_im) if v_fn is not None else blk.v_proj(x_re, x_im)
        kr_h = kr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        ki_h = ki.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vr_h = vr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vi_h = vi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        kr_h, ki_h = _split_complex_l2_normalize(kr_h, ki_h, cos_t=cos_2d, sin_t=sin_2d, eps=blk.eps)
        vr_h, vi_h = _mix_v0_ve_heads(blk, vr_h, vi_h, v0_pair, ve_pair, (bsz, seq_t, h_num, d_h))
        if frozen_kv_pair is not None and frozen_kv_pair[1] is not None:
            act_m, (f_kr, f_ki, f_vr, f_vi) = frozen_kv_pair
            m4 = act_m.view(bsz, 1, seq_t, 1)
            kr_h, ki_h = torch.where(m4, kr_h, f_kr), torch.where(m4, ki_h, f_ki)
            vr_h, vi_h = torch.where(m4, vr_h, f_vr), torch.where(m4, vi_h, f_vi)

    vac_floor = blk.eps + blk.vac_scale * blk.vac_raw.float().square()
    use_fp32_cpu = (not qr_h.is_cuda) and (frozen_kv_pair is not None or bool(use_fp32_attn_cpu)) and (not torch.is_autocast_enabled("cpu"))
    q_in = (qr_h.float(), qi_h.float()) if use_fp32_cpu else (qr_h, qi_h)
    k_in = (kr_h.float(), ki_h.float()) if use_fp32_cpu else (kr_h, ki_h)
    v_in = (vr_h.float(), vi_h.float()) if use_fp32_cpu else (vr_h, vi_h)
    attn_out = flash_causal_pboson_doc_sw_attn_triton(
        q_in, k_in, v_in, doc_ids=doc_ids, vac_floor=vac_floor, cfg=blk.attn_cfg
    )
    if blk.attn_cfg.return_p_noclick:
        ar_h, ai_h, p_noclick = attn_out
    else:
        ar_h, ai_h = attn_out
        p_noclick = None
    post_fn = compiled_map.get("cond_post") if compiled_map is not None else None
    if post_fn is not None:
        new_re, new_im, xc_pair = post_fn(blk, (sites_re, sites_im), (ar_h, ai_h), v_in, (bsz, seq_t), x_pre_pair=(x_re, x_im))
    else:
        new_re, new_im, xc_pair = _finish_cond_post_attn(
            blk, (sites_re, sites_im), (ar_h, ai_h), v_in, (bsz, seq_t), x_pre_pair=(x_re, x_im)
        )
    return new_re, new_im, xc_pair, p_noclick, (kr_h, ki_h, vr_h, vi_h)


def compacted_causal_pboson_attn(
    q_act_pair: tuple[Tensor, Tensor],
    kv_all: tuple[Tensor, Tensor, Tensor, Tensor],
    active_coords: tuple[Tensor, Tensor],
    doc_ids: Tensor | None,
    vac_floor: Tensor,
    cfg: BornDocSWAttnConfig,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Evaluate `N_act` queries against full causal `(B, H, T, d_h)` keys/values (`<= 8` args)."""
    q_act_r, q_act_i = q_act_pair
    kr_all, ki_all, vr_all, vi_all = kv_all
    b_act, pos_act = active_coords
    bsz, h_num, seq_t, d_h = kr_all.shape
    n_act = q_act_r.size(2)
    out_dt = _resolve_compute_dtype(q_act_r)
    out_r = q_act_r.new_zeros((1, h_num, n_act, d_h), dtype=out_dt)
    out_i = q_act_i.new_zeros((1, h_num, n_act, d_h), dtype=out_dt)
    pnc_out = q_act_r.new_zeros((1, h_num, n_act), dtype=torch.float32) if cfg.return_p_noclick else None
    s_pos = torch.arange(seq_t, device=kr_all.device, dtype=torch.long).view(1, 1, 1, seq_t)
    vac_term = vac_floor.float().view(1, h_num, 1, 1)

    for b in range(bsz):
        mask_b = b_act == b
        if not bool(mask_b.any().item()):
            continue
        p_b = pos_act[mask_b]
        qr_b = q_act_r[:, :, mask_b, :].float()
        qi_b = q_act_i[:, :, mask_b, :].float()
        kr_b = kr_all[b : b + 1].float()
        ki_b = ki_all[b : b + 1].float()
        vr_b = vr_all[b : b + 1].float()
        vi_b = vi_all[b : b + 1].float()

        c_re = torch.matmul(qr_b, kr_b.transpose(-1, -2)) + torch.matmul(qi_b, ki_b.transpose(-1, -2))
        c_im = torch.matmul(qi_b, kr_b.transpose(-1, -2)) - torch.matmul(qr_b, ki_b.transpose(-1, -2))
        mag_sq = c_re * c_re + c_im * c_im
        t_pos = p_b.view(1, 1, -1, 1)
        valid = s_pos <= t_pos
        if cfg.window_size > 0:
            valid = valid & ((t_pos - s_pos) < int(cfg.window_size))
        if doc_ids is not None:
            valid = valid & (doc_ids[b, p_b].view(1, 1, -1, 1) == doc_ids[b].view(1, 1, 1, seq_t))
        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, u.new_tensor(float(cfg.eps)))
        vb_r = torch.matmul(u, vr_b) / denom
        vb_i = torch.matmul(u, vi_b) / denom
        out_r[:, :, mask_b, :] = vb_r.to(dtype=out_dt)
        out_i[:, :, mask_b, :] = vb_i.to(dtype=out_dt)
        if pnc_out is not None:
            pnc_out[:, :, mask_b] = (vac_term / denom).squeeze(-1)
    return out_r, out_i, pnc_out


def compacted_axis2_entangler(
    axis2: Axis2HouseholderEntangler,
    psi_act_pair: tuple[Tensor, Tensor],
    q_act_pair: tuple[Tensor, Tensor],
    k_all_pair: tuple[Tensor, Tensor],
    active_coords: tuple[Tensor, Tensor],
    doc_ids: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Run causal `<BOS>`-isolated Axis-2 Householder gates on `N_act` queries against `k_all` (`<= 8` args)."""
    psi_r, psi_i = psi_act_pair
    q_r, q_i = q_act_pair
    k_all_r, k_all_i = k_all_pair
    b_act, pos_act = active_coords
    bsz, n_heads, seq_t, d_h = k_all_r.shape
    r_env = psi_r.size(-1)
    n_act = psi_r.size(2)
    if seq_t <= 1 or n_act == 0:
        return psi_r, psi_i

    qn_r, qn_i = _safe_l2_normalize(q_r, q_i)
    kn_r, kn_i = _safe_l2_normalize(k_all_r, k_all_i)
    out_r = psi_r.clone()
    out_i = psi_i.clone()
    k_eff = min(axis2.top_k, seq_t)
    s_pos = torch.arange(seq_t, device=k_all_r.device, dtype=torch.long).view(1, 1, 1, seq_t)

    for b in range(bsz):
        mask_b = b_act == b
        if not bool(mask_b.any().item()):
            continue
        p_b = pos_act[mask_b]
        n_b = int(p_b.numel())
        qr_b, qi_b = qn_r[:, :, mask_b, :], qn_i[:, :, mask_b, :]
        kr_b, ki_b = kn_r[b : b + 1], kn_i[b : b + 1]
        c_re = torch.matmul(qr_b, kr_b.transpose(-1, -2)) + torch.matmul(qi_b, ki_b.transpose(-1, -2))
        c_im = torch.matmul(qr_b, ki_b.transpose(-1, -2)) - torch.matmul(qi_b, kr_b.transpose(-1, -2))
        mag_sq = c_re.float().square() + c_im.float().square()
        s_raw = mag_sq.square() if axis2.boson_power == 2 else (mag_sq if axis2.boson_power == 1 else mag_sq ** axis2.boson_power)
        valid = s_pos < p_b.view(1, 1, n_b, 1)
        if doc_ids is not None:
            valid = valid & (doc_ids[b, p_b].view(1, 1, n_b, 1) == doc_ids[b].view(1, 1, 1, seq_t))
        scores = torch.where(valid, s_raw, s_raw.new_full((), -1.0))
        top_vals, top_idx = torch.topk(scores, k=k_eff, dim=-1, largest=True, sorted=False)
        valid_k = top_vals >= 0.0
        sort_key = torch.where(valid_k, top_idx, top_idx.new_full((), seq_t))
        sorted_idx, perm = torch.sort(sort_key, dim=-1, descending=False)
        sorted_valid = torch.gather(valid_k, dim=-1, index=perm)
        top_clean = torch.where(sorted_valid, sorted_idx, torch.zeros_like(sorted_idx))

        g_idx = top_clean.unsqueeze(-1).expand(1, n_heads, n_b, k_eff, d_h)
        phi_r = torch.gather(kr_b.unsqueeze(3).expand(1, n_heads, seq_t, k_eff, d_h), dim=2, index=g_idx)
        phi_i = torch.gather(ki_b.unsqueeze(3).expand(1, n_heads, seq_t, k_eff, d_h), dim=2, index=g_idx)

        cr_k = (qr_b.float().unsqueeze(3) * phi_r.float() + qi_b.float().unsqueeze(3) * phi_i.float()).sum(dim=-1)
        ci_k = (qr_b.float().unsqueeze(3) * phi_i.float() - qi_b.float().unsqueeze(3) * phi_r.float()).sum(dim=-1)
        msq_k = cr_k * cr_k + ci_k * ci_k
        s_topk = msq_k * msq_k if axis2.boson_power == 2 else (msq_k if axis2.boson_power == 1 else msq_k ** axis2.boson_power)
        tau_r, tau_i = axis2._compute_tau_gates(s_topk, sorted_valid)

        n_items = n_heads * n_b
        pr_b, pi_b = _SequentialHouseholderAdjointFn.apply(
            psi_r[:, :, mask_b, :, :].reshape(n_items, d_h, r_env),
            psi_i[:, :, mask_b, :, :].reshape(n_items, d_h, r_env),
            phi_r.reshape(n_items, k_eff, d_h),
            phi_i.reshape(n_items, k_eff, d_h),
            tau_r.reshape(n_items, k_eff),
            tau_i.reshape(n_items, k_eff),
        )
        out_r[:, :, mask_b, :, :] = pr_b.reshape(1, n_heads, n_b, d_h, r_env)
        out_i[:, :, mask_b, :, :] = pi_b.reshape(1, n_heads, n_b, d_h, r_env)
    return out_r, out_i


def scatter_active_sites(
    full_sites: tuple[list[Tensor], list[Tensor]],
    act_sites: tuple[list[Tensor], list[Tensor]],
    active_flat: Tensor,
    bsz: int,
    seq_t: int,
) -> tuple[list[Tensor], list[Tensor]]:
    """Out-of-place scatter of `(1, N_act, ...)` active MPS sites back into `(B, T, ...)`."""
    full_re, full_im = full_sites
    act_re, act_im = act_sites
    out_re: list[Tensor] = []
    out_im: list[Tensor] = []
    for fr, fi, ar, ai in zip(full_re, full_im, act_re, act_im):
        sh = fr.shape
        ar_s = ar.squeeze(0).to(dtype=fr.dtype)
        ai_s = ai.squeeze(0).to(dtype=fi.dtype)
        out_re.append(fr.reshape(bsz * seq_t, *sh[2:]).index_copy(0, active_flat, ar_s).reshape(sh))
        out_im.append(fi.reshape(bsz * seq_t, *sh[2:]).index_copy(0, active_flat, ai_s).reshape(sh))
    return out_re, out_im


@torch.no_grad()
def compute_pairwise_token_fidelity(x_re: Tensor, x_im: Tensor) -> float:
    """Compute mean off-diagonal Born fidelity `mean_{i!=j} |<psi_i|psi_j>|^2` (rank-1 collapse check)."""
    bsz, seq_t, d_c = x_re.shape
    t_sub = min(seq_t, LOOP_OVERSMOOTH_MAX_TOKENS)
    if t_sub <= 1:
        return 0.0
    xr = x_re[:, :t_sub, :].float()
    xi = x_im[:, :t_sub, :].float()
    inv = torch.rsqrt((xr * xr + xi * xi).sum(dim=-1, keepdim=True) + LOOP_NORM_EPS)
    xr, xi = xr * inv, xi * inv
    ov_r = torch.matmul(xr, xr.transpose(-1, -2)) + torch.matmul(xi, xi.transpose(-1, -2))
    ov_i = torch.matmul(xr, xi.transpose(-1, -2)) - torch.matmul(xi, xr.transpose(-1, -2))
    fid = ov_r * ov_r + ov_i * ov_i
    mask = ~torch.eye(t_sub, device=fid.device, dtype=torch.bool).unsqueeze(0)
    return float(fid.masked_select(mask.expand(bsz, t_sub, t_sub)).mean().item())


@torch.no_grad()
def compute_iteration_residual_and_cosine(
    prev_ket: tuple[Tensor, Tensor],
    cur_ket: tuple[Tensor, Tensor],
) -> tuple[float, float]:
    """Compute relative state residual `||psi^(t) - psi^(t-1)|| / ||psi^(t)||` and Re-cosine."""
    pr, pi = prev_ket[0].float(), prev_ket[1].float()
    cr, ci = cur_ket[0].float(), cur_ket[1].float()
    diff_sq = ((cr - pr).square() + (ci - pi).square()).sum(dim=-1)
    cur_sq = torch.maximum((cr * cr + ci * ci).sum(dim=-1), cr.new_tensor(LOOP_NORM_EPS))
    prev_sq = torch.maximum((pr * pr + pi * pi).sum(dim=-1), pr.new_tensor(LOOP_NORM_EPS))
    res = torch.sqrt(diff_sq / cur_sq).mean()
    dot_re = (cr * pr + ci * pi).sum(dim=-1)
    cos = (dot_re * torch.rsqrt(cur_sq * prev_sq)).mean()
    return float(res.item()), float(cos.item())


@torch.no_grad()
def summarize_mps_q4_iteration(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    tebd_recs: list[dict[str, Any]],
    axis2_recs: list[dict[str, Any]],
    subspace_dim: int,
) -> dict[str, Any]:
    """Summarize eval-only `Q4` entanglement vs. impurity telemetry for a single loop iteration."""
    rec = tebd_recs[-1] if tebd_recs else {"sites_re": sites_re, "sites_im": sites_im, "bond_re": [], "bond_im": []}
    s_re, s_im = rec["sites_re"], rec["sites_im"]
    if len(s_re) >= 2:
        transfers = compute_mps_transfer_factors(s_re, s_im)
        pur_re, pur_im = to_single_site_purifications(s_re, s_im, transfers=transfers)
        purity, loc_ent, mi, shared_frac = _compute_site_and_pair_stats(
            s_re, s_im, transfers, pur_re, pur_im, None, AUDITOR_EIG_EPS
        )
    else:
        purity, loc_ent, mi, shared_frac = 1.0, 0.0, 0.0, 0.0

    bond_re = rec.get("bond_re", [])
    bond_im = rec.get("bond_im", [])
    if bond_re:
        b_ent, chi_eff, sat_ratio = compute_tebd_bond_metrics(bond_re, bond_im)
    else:
        b_ent, chi_eff, sat_ratio = 0.0, 1.0, 0.0

    axis2_dists: list[float] = []
    for ax in axis2_recs:
        axis2_dists.append(
            compute_axis2_noncommutativity(
                ax["module"], ax["psi_re"], ax["psi_im"], ax["q_re"], ax["q_im"],
                ax["k_re"], ax["k_im"], doc_ids=ax.get("doc_ids"),
            )
        )
    axis2_mean = (sum(axis2_dists) / float(len(axis2_dists))) if axis2_dists else 0.0
    quadrant = classify_entanglement_quadrant(
        marginal_purity_mean=purity,
        tebd_chi_eff=chi_eff,
        early_saturation_ratio=sat_ratio,
        shared_entropy_fraction=shared_frac,
        axis2_noncommutativity=axis2_mean,
        subspace_dim=subspace_dim,
        require_axis2=len(axis2_dists) > 0,
    )
    return {
        "marginal_purity_mean": round(float(purity), 6),
        "local_entropy_mean": round(float(loc_ent), 6),
        "tebd_bond_entropy": round(float(b_ent), 6),
        "tebd_chi_eff": round(float(chi_eff), 6),
        "tebd_saturation_ratio": round(float(sat_ratio), 6),
        "mutual_info_mean": round(float(mi), 6),
        "shared_entropy_fraction": round(float(shared_frac), 6),
        "axis2_noncommutativity": round(float(axis2_mean), 6),
        "quadrant": quadrant,
    }


def apply_psi0_highway_from_theta(
    hw_mod: Any,
    th: Tensor,
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    psi0_pair: tuple[Tensor, Tensor],
) -> tuple[list[Tensor], list[Tensor]]:
    """Apply `Psi0HighwayGate` from a 1D `th` tensor (`0` `layer_idx: int` specializations under `torch.compile`)."""
    from .qubit_unconstrained_ops import from_multi_fiber_registers

    psi0_re, psi0_im = psi0_pair
    num_m = len(sites_re)
    c_th, s_th = torch.cos(th), torch.sin(th)
    chi_ref = sites_re[1].size(2) if num_m >= 3 else sites_re[0].size(4)
    mps0 = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=chi_ref)
    p0_re, p0_im = mps0.sites_re, mps0.sites_im
    if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        r0, i0 = hw_mod._blend_site(
            sites_re[0], sites_im[0], p0_re[0], p0_im[0], (c_th[0].view(1, 1, 1, 1, 1), s_th[0].view(1, 1, 1, 1, 1))
        )
        rm, im = hw_mod._blend_site(
            torch.stack(sites_re[1:-1], dim=2),
            torch.stack(sites_im[1:-1], dim=2),
            torch.stack(p0_re[1:-1], dim=2),
            torch.stack(p0_im[1:-1], dim=2),
            (c_th[1:-1].view(1, 1, -1, 1, 1, 1), s_th[1:-1].view(1, 1, -1, 1, 1, 1)),
        )
        rl, il = hw_mod._blend_site(
            sites_re[-1], sites_im[-1], p0_re[-1], p0_im[-1], (c_th[-1].view(1, 1, 1, 1, 1), s_th[-1].view(1, 1, 1, 1, 1))
        )
        return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [im[:, :, k] for k in range(num_m - 2)] + [il]
    out_re, out_im = [], []
    for m in range(num_m):
        rm, im = hw_mod._blend_site(
            sites_re[m], sites_im[m], p0_re[m], p0_im[m], (c_th[m].view(1, 1, 1, 1, 1), s_th[m].view(1, 1, 1, 1, 1))
        )
        out_re.append(rm)
        out_im.append(im)
    return out_re, out_im


def run_layer_dense(
    blk: nn.Module,
    kind: str,
    sites_pair: tuple[list[Tensor], list[Tensor]],
    ctx_pack: tuple[Tensor, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor]],
    post_pack: tuple[Any, ...],
    cached_kv: tuple[Any, ...] | None = None,
    use_shared_prefix: bool = False,
    capture_audit: bool = False,
) -> tuple[list[Tensor], list[Tensor], Tensor | None, tuple[Any, ...] | None, dict[str, Any] | None]:
    """Execute one dense block (`coh` or `cond`) + MLP + `Psi0Highway` (`<= 8` args)."""
    from ..models.qubit_ensemble_entangled_gpt import _pack_mps_for_axis2, _unpack_mps_from_axis2
    from .qubit_conditioning_block import run_purity_bounded_post_block_steps

    sites_re, sites_im = sites_pair
    doc_ids, v0_pair, ve_pair, psi0_pair = ctx_pack
    hw_slot, mlp_mod, psi0_hw = post_pack[:3]
    compiled_map: dict[Any, Any] | None = post_pack[3] if len(post_pack) > 3 else None
    audit_info: dict[str, Any] | None = None
    p_noclick: Tensor | None = None
    new_kv: tuple[Any, ...] | None = None

    frozen_pair = None
    use_fp32_attn_cpu = False
    if isinstance(cached_kv, tuple) and len(cached_kv) == 3 and cached_kv[2] == "shared_adaptive":
        cached_kv_cond = cached_kv[1]
        use_fp32_attn_cpu = True
    elif isinstance(cached_kv, tuple) and len(cached_kv) == 2 and isinstance(cached_kv[0], Tensor):
        frozen_pair = cached_kv
        cached_kv_cond = None
        use_fp32_attn_cpu = True
    else:
        cached_kv_cond = cached_kv

    if kind == "coh" and frozen_pair is not None:
        act_m, prev_k = frozen_pair
        bsz, seq_t = sites_re[0].shape[:2]
        t_re, t_im, _ = blk.tebd(sites_re, sites_im, compute_diagnostics=False)
        x_re, x_im = extract_mps_site_summary(t_re, t_im, blk.site_probe_re, blk.site_probe_im, eps=LOOP_NORM_EPS)
        qr, qi = blk.q_proj(x_re, x_im)
        kr, ki = blk.k_proj(x_re, x_im)
        cos_2d, sin_2d = blk.rope.get_cos_sin(seq_t, qr.device, torch.float32)
        qr_h, qi_h = _split_complex_l2_normalize(qr.view(bsz, seq_t, blk.num_registers, blk.subspace_dim).transpose(1, 2), qi.view(bsz, seq_t, blk.num_registers, blk.subspace_dim).transpose(1, 2), cos_t=cos_2d, sin_t=sin_2d, eps=LOOP_NORM_EPS)
        kr_h, ki_h = _split_complex_l2_normalize(kr.view(bsz, seq_t, blk.num_registers, blk.subspace_dim).transpose(1, 2), ki.view(bsz, seq_t, blk.num_registers, blk.subspace_dim).transpose(1, 2), cos_t=cos_2d, sin_t=sin_2d, eps=LOOP_NORM_EPS)
        if prev_k is not None:
            m4 = act_m.view(bsz, 1, seq_t, 1)
            kr_h, ki_h = torch.where(m4, kr_h, prev_k[0]), torch.where(m4, ki_h, prev_k[1])
        new_kv = (kr_h, ki_h)
        packed_re, packed_im = _pack_mps_for_axis2(t_re, t_im, blk.chi_sq)
        ax_r, ax_i = blk.axis2(packed_re, packed_im, qr_h, qi_h, kr_h, ki_h, doc_ids)
        ax_re, ax_im = _unpack_mps_from_axis2(ax_r, ax_i, t_re)
        out_re, out_im = blk._apply_geodesic_blend_lists(t_re, t_im, ax_re, ax_im, blk.effective_skip_eta())
        b_th = blk.effective_bridge_theta()
        if b_th is not None:
            out_re, out_im = blk._apply_geodesic_blend_lists(sites_re, sites_im, out_re, out_im, b_th)
    elif kind == "coh":
        coh_fn = compiled_map.get(id(blk)) if (compiled_map is not None and not capture_audit) else None
        if coh_fn is not None:
            out_re, out_im, _, audit_info = coh_fn(sites_re, sites_im, doc_ids, False)
        else:
            out_re, out_im, _, audit_info = blk(sites_re, sites_im, doc_ids, capture_audit)
    else:
        assert isinstance(blk, QuantumConditioningBlock)
        out_re, out_im, _, p_noclick, new_kv = run_cond_block_kv_aware(
            blk, (sites_re, sites_im), (doc_ids, v0_pair, ve_pair),
            cached_kv=cached_kv_cond, use_shared_prefix=use_shared_prefix,
            frozen_kv_pair=frozen_pair, use_fp32_attn_cpu=use_fp32_attn_cpu,  # type: ignore[arg-type]
            compiled_map=compiled_map,
        )

    hw_tensor_fn = compiled_map.get("psi0_highway_tensor") if compiled_map is not None else None
    if hw_tensor_fn is not None and isinstance(psi0_hw, nn.Module):
        if mlp_mod is not None:
            out_re, out_im = mlp_mod(out_re, out_im, getattr(blk, "site_probe_re", None), getattr(blk, "site_probe_im", None))
        out_re, out_im = hw_tensor_fn(psi0_hw.effective_theta(hw_slot), out_re, out_im, psi0_pair)
    else:
        out_re, out_im = run_purity_bounded_post_block_steps(
            (out_re, out_im), mlp_mod, psi0_hw, (hw_slot, kind, psi0_pair),
            (getattr(blk, "site_probe_re", None), getattr(blk, "site_probe_im", None)), 0.0, eps=LOOP_NORM_EPS,
        )
    if audit_info is not None:
        audit_info["tebd"]["sites_re"] = [s.detach() for s in out_re]
        audit_info["tebd"]["sites_im"] = [s.detach() for s in out_im]
    return out_re, out_im, p_noclick, new_kv, audit_info


def run_coh_compacted(
    blk: Any,
    act_sites: tuple[list[Tensor], list[Tensor]],
    k_coh_all: tuple[Tensor, Tensor],
    active_info: tuple[Tensor, Tensor, Tensor, int],
    doc_ids: Tensor | None,
) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor]]:
    """Run `QuantumCoherentBlock` on `N_act` active tokens with exact original RoPE positions (`<= 8` args)."""
    from ..models.qubit_ensemble_entangled_gpt import _pack_mps_for_axis2, _unpack_mps_from_axis2

    act_re, act_im = act_sites
    k_all_r, k_all_i = k_coh_all
    active_flat, b_act, pos_act, seq_t = active_info
    bsz, n_act = k_all_r.size(0), int(active_flat.numel())
    m_num, d_sub = blk.num_registers, blk.subspace_dim

    t_re, t_im, _ = blk.tebd(act_re, act_im, compute_diagnostics=False)
    x_re, x_im = extract_mps_site_summary(t_re, t_im, blk.site_probe_re, blk.site_probe_im, eps=LOOP_NORM_EPS)
    qr, qi = blk.q_proj(x_re, x_im)
    kr, ki = blk.k_proj(x_re, x_im)
    cos_full, sin_full = blk.rope.get_cos_sin(seq_t, qr.device, torch.float32)
    cos_p, sin_p = cos_full[pos_act].unsqueeze(1), sin_full[pos_act].unsqueeze(1)
    qr_h, qi_h = _l2_norm_and_rotate_at_positions(qr.view(n_act, m_num, d_sub), qi.view(n_act, m_num, d_sub), cos_p, sin_p, eps=LOOP_NORM_EPS)
    kr_h, ki_h = _l2_norm_and_rotate_at_positions(kr.view(n_act, m_num, d_sub), ki.view(n_act, m_num, d_sub), cos_p, sin_p, eps=LOOP_NORM_EPS)

    kr_all_upd = k_all_r.permute(0, 2, 1, 3).reshape(bsz * seq_t, m_num, d_sub).index_copy(0, active_flat, kr_h.to(dtype=k_all_r.dtype)).reshape(bsz, seq_t, m_num, d_sub).permute(0, 2, 1, 3)
    ki_all_upd = k_all_i.permute(0, 2, 1, 3).reshape(bsz * seq_t, m_num, d_sub).index_copy(0, active_flat, ki_h.to(dtype=k_all_i.dtype)).reshape(bsz, seq_t, m_num, d_sub).permute(0, 2, 1, 3)

    packed_r, packed_i = _pack_mps_for_axis2(t_re, t_im, blk.chi_sq)
    ax_r, ax_i = compacted_axis2_entangler(
        blk.axis2, (packed_r, packed_i), (qr_h.transpose(0, 1).unsqueeze(0), qi_h.transpose(0, 1).unsqueeze(0)),
        (kr_all_upd, ki_all_upd), (b_act, pos_act), doc_ids,
    )
    ax_list_r, ax_list_i = _unpack_mps_from_axis2(ax_r, ax_i, t_re)
    coh_r, coh_i = blk._apply_geodesic_blend_lists(t_re, t_im, ax_list_r, ax_list_i, blk.effective_skip_eta())
    b_th = blk.effective_bridge_theta()
    if b_th is not None:
        coh_r, coh_i = blk._apply_geodesic_blend_lists(act_re, act_im, coh_r, coh_i, b_th)
    return coh_r, coh_i, (kr_all_upd, ki_all_upd)


def run_cond_compacted(
    blk: QuantumConditioningBlock,
    act_sites: tuple[list[Tensor], list[Tensor]],
    kv_all: tuple[Tensor, Tensor, Tensor, Tensor],
    ctx_act: tuple[Tensor | None, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None],
    active_info: tuple[Tensor, Tensor, Tensor, int],
    reuse_kv: bool = False,
) -> tuple[list[Tensor], list[Tensor], Tensor | None, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Run `QuantumConditioningBlock` on `N_act` active queries against full causal `kv_all` (`<= 8` args)."""
    act_re, act_im = act_sites
    kr_all, ki_all, vr_all, vi_all = kv_all
    doc_ids, v0_act, ve_act = ctx_act
    active_flat, b_act, pos_act, seq_t = active_info
    bsz, h_num, _, d_h = kr_all.shape
    n_act = int(active_flat.numel())

    x_re, x_im = extract_mps_site_summary(act_re, act_im, blk.site_probe_re, blk.site_probe_im, eps=blk.eps)
    qr, qi = blk.q_proj(x_re, x_im)
    cos_full, sin_full = blk.rope.get_cos_sin(seq_t, qr.device, torch.float32)
    if blk.rope_per_register and d_h > blk.subspace_dim:
        m_per_h = d_h // blk.subspace_dim
        cos_full, sin_full = cos_full.repeat(1, m_per_h), sin_full.repeat(1, m_per_h)
    cos_p, sin_p = cos_full[pos_act].unsqueeze(1), sin_full[pos_act].unsqueeze(1)
    qr_a, qi_a = _l2_norm_and_rotate_at_positions(qr.view(n_act, h_num, d_h), qi.view(n_act, h_num, d_h), cos_p, sin_p, eps=blk.eps)
    qr_h, qi_h = qr_a.transpose(0, 1).unsqueeze(0), qi_a.transpose(0, 1).unsqueeze(0)

    if not reuse_kv:
        kr, ki = blk.k_proj(x_re, x_im)
        vr, vi = blk.v_proj(x_re, x_im)
        kr_a, ki_a = _l2_norm_and_rotate_at_positions(kr.view(n_act, h_num, d_h), ki.view(n_act, h_num, d_h), cos_p, sin_p, eps=blk.eps)
        vr_h, vi_h = _mix_v0_ve_heads(blk, vr.view(1, n_act, h_num, d_h).transpose(1, 2), vi.view(1, n_act, h_num, d_h).transpose(1, 2), v0_act, ve_act, (1, n_act, h_num, d_h))
        vr_a, vi_a = vr_h.squeeze(0).transpose(0, 1), vi_h.squeeze(0).transpose(0, 1)
        kr_all = kr_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h).index_copy(0, active_flat, kr_a.to(dtype=kr_all.dtype)).reshape(bsz, seq_t, h_num, d_h).permute(0, 2, 1, 3)
        ki_all = ki_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h).index_copy(0, active_flat, ki_a.to(dtype=ki_all.dtype)).reshape(bsz, seq_t, h_num, d_h).permute(0, 2, 1, 3)
        vr_all = vr_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h).index_copy(0, active_flat, vr_a.to(dtype=vr_all.dtype)).reshape(bsz, seq_t, h_num, d_h).permute(0, 2, 1, 3)
        vi_all = vi_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h).index_copy(0, active_flat, vi_a.to(dtype=vi_all.dtype)).reshape(bsz, seq_t, h_num, d_h).permute(0, 2, 1, 3)
    else:
        vr_h = vr_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h)[active_flat].transpose(0, 1).unsqueeze(0)
        vi_h = vi_all.permute(0, 2, 1, 3).reshape(bsz * seq_t, h_num, d_h)[active_flat].transpose(0, 1).unsqueeze(0)

    vac_floor = blk.eps + blk.vac_scale * blk.vac_raw.float().square()
    use_fp32_cpu = (not qr_h.is_cuda) and (not torch.is_autocast_enabled("cpu"))
    q_in = (qr_h.float(), qi_h.float()) if use_fp32_cpu else (qr_h, qi_h)
    kv_in = (kr_all.float(), ki_all.float(), vr_all.float(), vi_all.float()) if use_fp32_cpu else (kr_all, ki_all, vr_all, vi_all)
    v_in = (vr_h.float(), vi_h.float()) if use_fp32_cpu else (vr_h, vi_h)
    ar_h, ai_h, pnc_act = compacted_causal_pboson_attn(q_in, kv_in, (b_act, pos_act), doc_ids, vac_floor, blk.attn_cfg)
    out_re, out_im, _ = _finish_cond_post_attn(
        blk, (act_re, act_im), (ar_h, ai_h), v_in, (1, n_act), x_pre_pair=(x_re, x_im)
    )
    return out_re, out_im, pnc_act, (kr_all, ki_all, vr_all, vi_all)


@torch.no_grad()
def summarize_exit_distribution(exit_probs: Tensor) -> tuple[float, float, list[float]]:
    """Summarize `(B, T, K)` exit distribution into `(expected_loops, exit_entropy, per_step_probs)`."""
    k_loops = int(exit_probs.size(-1))
    mean_p = exit_probs.float().mean(dim=(0, 1))
    per_step = [round(float(x), 6) for x in mean_p.tolist()]
    steps = torch.arange(1, k_loops + 1, device=exit_probs.device, dtype=torch.float32)
    exp_loops = float((exit_probs.float() * steps).sum(dim=-1).mean().item())
    entropy = float((-(mean_p * torch.log(torch.maximum(mean_p, mean_p.new_tensor(1.0e-8)))).sum()).item())
    return round(exp_loops, 4), round(entropy, 6), per_step


__all__ = [
    "InjectionMode",
    "IsometricConcatInputInjector",
    "KVMode",
    "LOOP_CONCAT_INIT_THETA",
    "LOOP_HALT_PROJ_INIT_STD",
    "LOOP_INJECT_MAX_ANGLE",
    "LOOP_INJECT_RAW_INIT",
    "LOOP_KL_SMOOTH_EPS",
    "LOOP_MOR_PROB_EPS",
    "LOOP_NORM_EPS",
    "LOOP_OVERSMOOTH_MAX_TOKENS",
    "LOOP_STEP_PHASE_INIT_STD",
    "LoopStepPhaseConditioner",
    "RationalHaltingGate",
    "SU2GeodesicInputInjector",
    "compacted_axis2_entangler",
    "compacted_causal_pboson_attn",
    "compute_iteration_residual_and_cosine",
    "compute_mps_site_norms",
    "compute_ouro_kl_loss",
    "compute_pairwise_token_fidelity",
    "geodesic_blend_sites",
    "make_complex_or_split_linear",
    "run_coh_compacted",
    "run_cond_compacted",
    "run_cond_block_kv_aware",
    "run_layer_dense",
    "scatter_active_sites",
    "stabilize_mps_norms_bf16",
    "summarize_exit_distribution",
    "summarize_mps_q4_iteration",
]
