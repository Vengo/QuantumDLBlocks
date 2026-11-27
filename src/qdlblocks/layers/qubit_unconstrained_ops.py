"""Unconstrained Split-Real Projections, Psi_0 Highway, Register VE Mixing, & Multi-Fiber Lift (`Wave 91` / `Batch 4`).

When to Use This Building Block:
- Use `SplitRealUnconstrainedLinear` (`qkv_proj_mode="unconstrained_split"`) for `Q/K/V/Out` and
  `beam1/beam2/schur_out` projections when full `4x` (`2D x 2D`) unconstrained real-paired linear
  degrees of freedom are desired without Stiefel retraction (matching `v6d`'s `768x768` dense
  projections while executing natively in contiguous `bfloat16` split `(re, im)` with `0` `complex64`).
- Use `Psi0HighwayGate` (`use_psi0_highway=True`) to inject a learnable norm-preserving `theta_x0`
  geodesic residual highway from the initial `read_in` ket `psi0` into every coherent and
  conditioning layer (`L0..L_{L-1}`), preventing deep-stack gradient attenuation.
- Use `ComplexRegisterVEProj` (`use_ve_proj=True`) to mix `Int8PhaseVEBank` embeddings across all
  `M` registers of `d_sub` via a shared Joint-Complex `StiefelMuon` frame (`ve_generator` style).
- Use `MultiFiberFrameLift` (`initial_fibers >= 2`) and `from_multi_fiber_registers` to lift
  `int8`-quantizable `read_in` states into `r >= 2` mutually orthonormal fibers per register,
  eliminating rank-1 `4`-phase Kronecker starvation while maintaining `0.000` `int8` reload delta.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91 Batch 4`):
- Batch 4 forensic decomposition (`explorer_m4_v6d_forensics/handoff.md`) showed that enforcing
  `stiefel_penalty=0.45` unitary `ComplexLinear` on `Q/K/V/Out/Schur` (`~1/2` DOF, `82.7%/step`
  Gram contraction), omitting the `theta_x0` `Psi_0` highway, leaving Kronecker `VE` banks
  unprojected, and starting Kronecker at rank-1 `purity_0 = 1.0` collectively cost `~0.42–0.60`
  nats on `FineWeb`. All components here are `100%` `exp`/`softmax`/`relu`/`clamp_min`-free
  and `0` `complex64`.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..kernels.fused_parseval_ce import (
    M4_GEOM_EPS_OFFSET,
    M4_GEOM_EPS_SQ,
    M4_INV_SUBSPACE_SCALE,
)
from .packed_complex_register_density_attn import ComplexLinear
from .qubit_tebd_brickwork import (
    MPSRegisterState,
    _mgs2_columns_fp32,
    from_product_registers,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md Section 3 (Wave 91 Batch 4 / Batch 5)
# ==============================================================================
UNCONSTRAINED_NORM_EPS: float = 1.0e-7
DEFAULT_PSI0_HIGHWAY_THETA: float = 0.08
PSI0_HW_MAX_THETA: float = 0.25
DEFAULT_MULTI_FIBER_MINOR_PROB: float = 0.15
DEFAULT_MULTI_FIBER_DECAY_RATIO: float = 0.5
DEFAULT_TRACELESS_GAMMA: float = 0.25
DEFAULT_COINCIDENCE_GAMMA: float = 0.22
DEFAULT_SUBSPACE_VAR_PENALTY: float = 0.14
POLY_BORN_EPS: float = 1.0e-7
POVM_THETA_CLAMP_MIN: float = -3.9
POVM_THETA_CLAMP_MAX: float = 12.0

QKVProjMode = Literal["c_linear", "unconstrained_split"]


def _resolve_compute_dtype(tensor: Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype if enabled, else `tensor.dtype`."""
    if tensor.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _split_l2_norm_bf16(
    x_re: Tensor,
    x_im: Tensor,
    eps: float = UNCONSTRAINED_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Normalize `(x_re, x_im)` along `-1` in `float32` and cast back to compute dtype."""
    out_dt = _resolve_compute_dtype(x_re)
    acc_dt = torch.float64 if x_re.dtype == torch.float64 else torch.float32
    xr_f, xi_f = x_re.to(dtype=acc_dt), x_im.to(dtype=acc_dt)
    inv_n = torch.rsqrt((xr_f * xr_f + xi_f * xi_f).sum(dim=-1, keepdim=True) + eps)
    return (xr_f * inv_n).to(dtype=out_dt).contiguous(), (xi_f * inv_n).to(dtype=out_dt).contiguous()


class SplitRealUnconstrainedLinear(nn.Module):
    """Unconstrained `2*out x 2*in` split-real `(re, im)` linear layer (`0` `complex64`, `0` Stiefel).

    Implements `u_re = W_rr x_re + W_ri x_im`, `u_im = W_ir x_re + W_ii x_im` via a single
    contiguous real GEMM over `[x_re, x_im]`, giving full `4x` linear DOF routed to Euclidean
    `StiefelMuon(..., stiefel_penalty=0.0, weight_decay=0.01)`.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty((2 * self.out_features, 2 * self.in_features), dtype=torch.float32)
        )
        with torch.no_grad():
            if self.out_features >= self.in_features:
                nn.init.orthogonal_(self.weight)
            else:
                nn.init.orthogonal_(self.weight.t())

    def forward(self, x_re: Tensor, x_im: Tensor) -> tuple[Tensor, Tensor]:
        """Project split `(x_re, x_im)` `(..., in_features)` -> `(..., out_features)` in `bf16`/compute dtype."""
        out_dt = _resolve_compute_dtype(x_re)
        w_dt = out_dt if (x_re.is_cuda and torch.is_autocast_enabled()) else self.weight.dtype
        x_cat = torch.cat([x_re, x_im], dim=-1).to(dtype=w_dt)
        out = F.linear(x_cat, self.weight.to(dtype=w_dt)).to(dtype=out_dt)
        out_re, out_im = out.chunk(2, dim=-1)
        return out_re.contiguous(), out_im.contiguous()


def make_complex_or_split_linear(
    in_features: int,
    out_features: int,
    qkv_proj_mode: QKVProjMode = "c_linear",
) -> nn.Module:
    """Construct `ComplexLinear` (`c_linear`) or `SplitRealUnconstrainedLinear` (`unconstrained_split`)."""
    if qkv_proj_mode == "unconstrained_split":
        return SplitRealUnconstrainedLinear(in_features, out_features)
    if qkv_proj_mode == "c_linear":
        return ComplexLinear(in_features, out_features)
    raise ValueError(f"Unknown qkv_proj_mode: {qkv_proj_mode!r}")


class Psi0HighwayGate(nn.Module):
    """Per-layer, per-register norm-preserving `theta_x0` geodesic highway from `psi0` (`0` `complex64`)."""

    def __init__(
        self,
        num_layers: int,
        num_registers: int,
        init_theta: float = DEFAULT_PSI0_HIGHWAY_THETA,
        max_theta: float = PSI0_HW_MAX_THETA,
        layer_max_theta: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_registers = int(num_registers)
        self.max_theta = float(max_theta)
        if self.max_theta <= 0.0:
            raise ValueError(f"Psi0HighwayGate max_theta must be > 0, got {self.max_theta}")
        if layer_max_theta is not None:
            thetas = tuple(float(v) for v in layer_max_theta)
            if len(thetas) != self.num_layers:
                raise ValueError(
                    f"Psi0HighwayGate layer_max_theta length ({len(thetas)}) must match num_layers ({self.num_layers})"
                )
            if any(v <= 0.0 for v in thetas):
                raise ValueError(f"Psi0HighwayGate layer_max_theta entries must all be > 0, got {thetas}")
            self.layer_max_thetas: tuple[float, ...] | None = thetas
        else:
            self.layer_max_thetas = None
        self.theta_x0 = nn.Parameter(
            torch.full((self.num_layers, self.num_registers), float(init_theta), dtype=torch.float32)
        )

    def effective_theta(self, layer_idx: int | None = None) -> Tensor:
        """Compute algebraically bounded highway angle in `(-max_theta, +max_theta)`."""
        raw = (self.theta_x0 if layer_idx is None else self.theta_x0[layer_idx]).float()
        layer_thetas = getattr(self, "layer_max_thetas", None)
        if layer_thetas is not None:
            if layer_idx is not None:
                max_th: float | Tensor = float(layer_thetas[layer_idx])
            else:
                max_th = torch.tensor(layer_thetas, device=raw.device, dtype=torch.float32).unsqueeze(-1)
        else:
            max_th = float(getattr(self, "max_theta", PSI0_HW_MAX_THETA))
        scaled = raw / max_th
        return raw * torch.rsqrt(1.0 + scaled * scaled)

    def _blend_site(
        self,
        s_re: Tensor,
        s_im: Tensor,
        p0_re: Tensor,
        p0_im: Tensor,
        trig_pair: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        out_dt = _resolve_compute_dtype(s_re)
        acc_dt = torch.float64 if s_re.dtype == torch.float64 else torch.float32
        sr, si = s_re.to(dtype=acc_dt), s_im.to(dtype=acc_dt)
        pr, pi = p0_re.to(dtype=acc_dt), p0_im.to(dtype=acc_dt)
        c_th, s_th = trig_pair[0].to(dtype=acc_dt), trig_pair[1].to(dtype=acc_dt)

        norm_s = torch.sqrt((sr * sr + si * si).sum(dim=(-3, -2, -1), keepdim=True) + UNCONSTRAINED_NORM_EPS**2)
        norm_p = torch.sqrt((pr * pr + pi * pi).sum(dim=(-3, -2, -1), keepdim=True) + UNCONSTRAINED_NORM_EPS**2)
        scale_p = norm_s / norm_p
        mr = c_th * sr + s_th * (pr * scale_p)
        mi = c_th * si + s_th * (pi * scale_p)
        norm_m = torch.sqrt((mr * mr + mi * mi).sum(dim=(-3, -2, -1), keepdim=True) + UNCONSTRAINED_NORM_EPS**2)
        scale_m = norm_s / norm_m
        return (mr * scale_m).to(dtype=out_dt), (mi * scale_m).to(dtype=out_dt)

    def forward(
        self,
        layer_idx: int,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        psi0_re: Tensor,
        psi0_im: Tensor,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Blend initial `psi0` `(B, T, M, d_sub[, r0])` into MPS sites preserving per-site norms."""
        num_m = len(sites_re)
        th = self.effective_theta(layer_idx)
        c_th, s_th = torch.cos(th), torch.sin(th)
        chi_ref = sites_re[1].size(2) if num_m >= 3 else sites_re[0].size(4)
        mps0 = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=chi_ref)
        p0_re, p0_im = mps0.sites_re, mps0.sites_im

        if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
            r0, i0 = self._blend_site(
                sites_re[0], sites_im[0], p0_re[0], p0_im[0], (c_th[0].view(1, 1, 1, 1, 1), s_th[0].view(1, 1, 1, 1, 1))
            )
            rm, im = self._blend_site(
                torch.stack(sites_re[1:-1], dim=2),
                torch.stack(sites_im[1:-1], dim=2),
                torch.stack(p0_re[1:-1], dim=2),
                torch.stack(p0_im[1:-1], dim=2),
                (c_th[1:-1].view(1, 1, -1, 1, 1, 1), s_th[1:-1].view(1, 1, -1, 1, 1, 1)),
            )
            rl, il = self._blend_site(
                sites_re[-1], sites_im[-1], p0_re[-1], p0_im[-1], (c_th[-1].view(1, 1, 1, 1, 1), s_th[-1].view(1, 1, 1, 1, 1))
            )
            return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [
                im[:, :, k] for k in range(num_m - 2)
            ] + [il]

        out_re, out_im = [], []
        for m in range(num_m):
            rm, im = self._blend_site(
                sites_re[m], sites_im[m], p0_re[m], p0_im[m], (c_th[m].view(1, 1, 1, 1, 1), s_th[m].view(1, 1, 1, 1, 1))
            )
            out_re.append(rm)
            out_im.append(im)
        return out_re, out_im


class ComplexRegisterVEProj(nn.Module):
    """Shared Joint-Complex Stiefel mixing projection across `M` registers of `d_sub` for VE banks."""

    def __init__(self, num_registers: int, subspace_dim: int) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.complex_dim = self.num_registers * self.subspace_dim
        self.proj = ComplexLinear(self.complex_dim, self.complex_dim)

    def forward(self, ve_re: Tensor, ve_im: Tensor) -> tuple[Tensor, Tensor]:
        """Mix `(B, T, M * d_sub)` VE states across registers and normalize per register (`bf16`)."""
        bsz, seq_t, _ = ve_re.shape
        out_re, out_im = self.proj(ve_re, ve_im)
        n_re, n_im = _split_l2_norm_bf16(
            out_re.view(bsz, seq_t, self.num_registers, self.subspace_dim),
            out_im.view(bsz, seq_t, self.num_registers, self.subspace_dim),
        )
        return n_re.reshape(bsz, seq_t, self.complex_dim), n_im.reshape(bsz, seq_t, self.complex_dim)


class MultiFiberFrameLift(nn.Module):
    """Lift `read_in` ket `(B, T, M, d_sub)` + `z_bot` into `r >= 2` orthonormal fibers via MGS2."""

    def __init__(
        self,
        num_registers: int,
        subspace_dim: int,
        d_bot: int,
        initial_fibers: int,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.d_bot = int(d_bot)
        self.initial_fibers = int(initial_fibers)
        if self.initial_fibers < 2:
            raise ValueError(f"MultiFiberFrameLift requires initial_fibers >= 2, got {self.initial_fibers}")
        if self.initial_fibers > self.subspace_dim:
            raise ValueError(
                f"initial_fibers ({self.initial_fibers}) cannot exceed subspace_dim ({self.subspace_dim})"
            )
        self.extra_frames = ComplexLinear(
            self.d_bot, (self.initial_fibers - 1) * self.num_registers * self.subspace_dim
        )

    def forward(
        self,
        psi0_re: Tensor,
        psi0_im: Tensor,
        z_bot_re: Tensor,
        z_bot_im: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return `(B, T, M, d_sub, initial_fibers)` mutually orthonormal complex fibers in `bf16`."""
        bsz, seq_t, m_num, d_sub = psi0_re.shape
        out_dt = _resolve_compute_dtype(psi0_re)
        ex_re, ex_im = self.extra_frames(z_bot_re, z_bot_im)
        ex_re = ex_re.view(bsz, seq_t, m_num, self.initial_fibers - 1, d_sub).permute(0, 1, 2, 4, 3)
        ex_im = ex_im.view(bsz, seq_t, m_num, self.initial_fibers - 1, d_sub).permute(0, 1, 2, 4, 3)

        cols_re = torch.cat([psi0_re.unsqueeze(-1), ex_re], dim=-1).reshape(-1, d_sub, self.initial_fibers)
        cols_im = torch.cat([psi0_im.unsqueeze(-1), ex_im], dim=-1).reshape(-1, d_sub, self.initial_fibers)
        orth_re, orth_im = _mgs2_columns_fp32(cols_re, cols_im)
        return (
            orth_re.view(bsz, seq_t, m_num, d_sub, self.initial_fibers).to(dtype=out_dt).contiguous(),
            orth_im.view(bsz, seq_t, m_num, d_sub, self.initial_fibers).to(dtype=out_dt).contiguous(),
        )


def from_multi_fiber_registers(
    psi_re: Tensor,
    psi_im: Tensor,
    bond_dim: int = 4,
) -> MPSRegisterState:
    """Lift 4D `(B, T, M, d_sub)` or 5D `(B, T, M, d_sub, r0)` registers into a unit-norm MPS."""
    if psi_re.ndim == 4:
        return from_product_registers(psi_re, psi_im, bond_dim=bond_dim)
    if psi_re.ndim != 5 or psi_re.shape != psi_im.shape:
        raise ValueError(f"Expected 4D or matching 5D (B, T, M, d_sub, r0), got {psi_re.shape} vs {psi_im.shape}")

    bsz, seq_t, num_m, d_sub, r0 = psi_re.shape
    chi = max(1, int(bond_dim))
    if chi == 1:
        mean_re, mean_im = _split_l2_norm_bf16(psi_re.mean(dim=-1), psi_im.mean(dim=-1))
        return from_product_registers(mean_re, mean_im, bond_dim=1)

    eff_r = min(r0, chi)
    if eff_r == 1:
        mean_re, mean_im = _split_l2_norm_bf16(psi_re[..., 0], psi_im[..., 0])
        return from_product_registers(mean_re, mean_im, bond_dim=chi)

    dt = _resolve_compute_dtype(psi_re)
    pr, pi = psi_re[..., :eff_r].float(), psi_im[..., :eff_r].float()
    n_sq = (pr * pr + pi * pi).sum(dim=-2, keepdim=True)
    inv_n = torch.rsqrt(torch.maximum(n_sq, pr.new_tensor(UNCONSTRAINED_NORM_EPS**2)))
    pr = (pr * inv_n).to(dtype=dt)
    pi = (pi * inv_n).to(dtype=dt)
    if eff_r == 2:
        fiber_weights = [
            math.sqrt(1.0 - DEFAULT_MULTI_FIBER_MINOR_PROB),
            math.sqrt(DEFAULT_MULTI_FIBER_MINOR_PROB),
        ]
    else:
        raw_w = [DEFAULT_MULTI_FIBER_DECAY_RATIO ** f for f in range(eff_r)]
        norm_w = math.sqrt(sum(w * w for w in raw_w))
        fiber_weights = [w / norm_w for w in raw_w]

    # Exact right-canonical cyclic Latin-square ansatz preserves unit global MPS trace while
    # guaranteeing non-saturating Schmidt weights across every interior cut even at bond_dim=2.
    sites_re: list[Tensor] = []
    sites_im: list[Tensor] = []
    for m in range(num_m):
        chi_l = 1 if m == 0 else chi
        chi_r = 1 if m == num_m - 1 else chi
        s_re = pr.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        s_im = pi.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        if m == 0:
            for f in range(eff_r):
                s_re[:, :, 0, :, f] = pr[:, :, 0, :, f] * fiber_weights[f]
                s_im[:, :, 0, :, f] = pi[:, :, 0, :, f] * fiber_weights[f]
        elif m == num_m - 1:
            s_re[:, :, :eff_r, :, 0] = pr[:, :, m, :, :].transpose(-1, -2)
            s_im[:, :, :eff_r, :, 0] = pi[:, :, m, :, :].transpose(-1, -2)
        else:
            for bl in range(eff_r):
                for br in range(eff_r):
                    f_idx = (bl + br) % eff_r
                    s_re[:, :, bl, :, br] = pr[:, :, m, :, f_idx] * fiber_weights[br]
                    s_im[:, :, bl, :, br] = pi[:, :, m, :, f_idx] * fiber_weights[br]
        sites_re.append(s_re)
        sites_im.append(s_im)
    return MPSRegisterState(sites_re=sites_re, sites_im=sites_im)


def _init_complex_unit_rays(
    num_registers: int,
    rays_per_register: int,
    subspace_dim: int,
) -> tuple[Tensor, Tensor]:
    """Initialize `(M, C, d_sub)` Haar-isotropic complex unit POVM rays via QR (`float32` init)."""
    rays_re = torch.empty((num_registers, rays_per_register, subspace_dim), dtype=torch.float32)
    rays_im = torch.empty((num_registers, rays_per_register, subspace_dim), dtype=torch.float32)
    for m in range(num_registers):
        if rays_per_register <= subspace_dim:
            z = torch.complex(
                torch.randn(subspace_dim, rays_per_register, dtype=torch.float32),
                torch.randn(subspace_dim, rays_per_register, dtype=torch.float32),
            )
            q, r = torch.linalg.qr(z)
            diag_r = torch.diagonal(r)
            ph = diag_r / diag_r.abs().clamp_min(1.0e-8)
            q_t = (q * ph.unsqueeze(0)).t().contiguous()
            rays_re[m].copy_(q_t.real)
            rays_im[m].copy_(q_t.imag)
        else:
            re_m = torch.randn(rays_per_register, subspace_dim, dtype=torch.float32)
            im_m = torch.randn(rays_per_register, subspace_dim, dtype=torch.float32)
            inv_n = torch.rsqrt((re_m.square() + im_m.square()).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
            rays_re[m].copy_(re_m * inv_n)
            rays_im[m].copy_(im_m * inv_n)
    return rays_re, rays_im


def _init_real_orthogonal_matrix(rows: int, cols: int) -> Tensor:
    """Initialize a `(rows, cols)` real orthonormal/semi-orthogonal matrix via QR."""
    g = torch.randn(max(rows, cols), min(rows, cols), dtype=torch.float32)
    q, _ = torch.linalg.qr(g)
    return (q.t().contiguous() if rows < cols else q).contiguous()


def _online_logsumexp_chunk_update(
    lg: Tensor,
    v0: int,
    v1: int,
    y_flat: Tensor,
    valid: Tensor,
    state: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Update `(max_l, sum_exp, tgt_l, best_l, best_idx)` across a `[v0, v1)` vocab chunk (`<= 8` args)."""
    max_l, sum_exp, tgt_l, best_l, best_idx = state
    c_max, c_arg = lg.max(dim=-1)
    new_max = torch.maximum(max_l, c_max)
    sum_exp = sum_exp * torch.exp(max_l - new_max) + torch.exp(lg - new_max.unsqueeze(1)).sum(dim=-1)
    better = c_max > best_l
    best_l = torch.where(better, c_max, best_l)
    best_idx = torch.where(better, c_arg + v0, best_idx)
    in_c = valid & (y_flat >= v0) & (y_flat < v1)
    if bool(in_c.any().item()):
        y_rel = (y_flat - v0).clamp(0, v1 - v0 - 1)
        tgt_l = torch.where(in_c, lg.gather(1, y_rel.unsqueeze(1)).squeeze(1), tgt_l)
    return new_max, sum_exp, tgt_l, best_l, best_idx


def _init_online_eval_state(n_tok: int, dev: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Allocate `(max_l, sum_exp, tgt_l, best_l, best_idx)` accumulators on `dev`."""
    neg_inf = torch.full((n_tok,), -float("inf"), device=dev, dtype=torch.float32)
    zeros_f = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
    return neg_inf, zeros_f, zeros_f.clone(), neg_inf.clone(), torch.zeros((n_tok,), device=dev, dtype=torch.long)


def _eager_m4_coincidence_chunk_step(
    w_sharp_m: Tensor,
    yc_safe: Tensor,
    valid_and_scale: tuple[Tensor, Tensor],
    scalars: tuple[float, ...],
    log_prior_act: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Eager CPU/parity counterpart of `compiled_m4_coincidence_chunk_step` (`<= 8` args)."""
    valid_f, row_scale = valid_and_scale
    beta_0, _, gamma, gamma_c, lam_var, sub_scale = scalars[:6]

    u_m = sub_scale * w_sharp_m.float()
    c_m = u_m - u_m.mean(dim=-1, keepdim=True)
    c0, c1, c2, c3 = c_m[0], c_m[1], c_m[2], c_m[3]
    c_bar = M4_INV_SUBSPACE_SCALE * (c0 + c1 + c2 + c3)
    c_pos = torch.clamp_min(c_bar, 0.0)

    a0, a1, a2, a3 = torch.clamp_min(c0, 0.0), torch.clamp_min(c1, 0.0), torch.clamp_min(c2, 0.0), torch.clamp_min(c3, 0.0)
    p01 = torch.sqrt(a0 * a1 + M4_GEOM_EPS_SQ)
    p23 = torch.sqrt(a2 * a3 + M4_GEOM_EPS_SQ)
    g_root = torch.sqrt(p01 * p23 + M4_GEOM_EPS_SQ)
    g_coinc = g_root - M4_GEOM_EPS_OFFSET
    v_sub = M4_INV_SUBSPACE_SCALE * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3) - c_bar * c_bar

    o_raw = c_bar + gamma * (c_pos * c_pos) + gamma_c * g_coinc - lam_var * v_sub
    logits = beta_0 * (o_raw - o_raw.mean(dim=-1, keepdim=True))
    if log_prior_act is not None:
        logits = logits + log_prior_act

    l_shift = logits - torch.amax(logits, dim=-1, keepdim=True)
    tgt_l = l_shift.gather(1, yc_safe)
    exp_l = torch.exp(l_shift)
    sum_exp = exp_l.sum(dim=-1, keepdim=True)
    chunk_loss_sum = ((torch.log(sum_exp) - tgt_l) * valid_f).sum()

    probs = exp_l / sum_exp
    v_idx = torch.arange(probs.size(1), device=probs.device).unsqueeze(0)
    g_c = (probs - (v_idx == yc_safe).float()) * row_scale
    dprior_chunk = g_c.sum(dim=0)

    g_o = beta_0 * (g_c - g_c.mean(dim=-1, keepdim=True))
    inv_2g = 0.5 / g_root
    f01 = (p23 * inv_2g) * (0.5 / p01)
    f23 = (p01 * inv_2g) * (0.5 / p23)
    dg_pair = torch.stack((f01 * a1, f01 * a0, f23 * a3, f23 * a2), dim=0)
    dg_dc = torch.where(c_m > 0.0, dg_pair, torch.zeros_like(c_m))
    do_dc = M4_INV_SUBSPACE_SCALE + ((0.5 * gamma) * c_pos).unsqueeze(0) + gamma_c * dg_dc - (0.5 * lam_var) * (c_m - c_bar.unsqueeze(0))
    g_tilde = g_o.unsqueeze(0) * do_dc
    grad_s_m = (sub_scale * (g_tilde - g_tilde.mean(dim=-1, keepdim=True))).to(w_sharp_m.dtype)
    return chunk_loss_sum, grad_s_m, dprior_chunk


def _compute_poly_povm_weights(povm_theta: Tensor) -> tuple[Tensor, Tensor]:
    """Compute strictly positive `exp`-free POVM weights `w_pos = (1 + 0.25 * theta)_+^4 + eps`."""
    t_clamped = povm_theta.float().clamp(POVM_THETA_CLAMP_MIN, POVM_THETA_CLAMP_MAX)
    u_w = 1.0 + 0.25 * t_clamped
    u2 = u_w.square()
    w_pos = u2.square() + POLY_BORN_EPS
    return w_pos, u_w


def _compute_m4_coincidence_observable(c_m: Tensor) -> Tensor:
    """Compute M=4 coincidence observable `c_bar + gamma*Q + gamma_c*G - lam_var*V_sub` from `(4, N, Vc)`."""
    c0, c1, c2, c3 = c_m[0], c_m[1], c_m[2], c_m[3]
    c_bar = M4_INV_SUBSPACE_SCALE * (c0 + c1 + c2 + c3)
    c_pos = torch.clamp_min(c_bar, 0.0)
    p01 = torch.sqrt(torch.clamp_min(c0, 0.0) * torch.clamp_min(c1, 0.0) + M4_GEOM_EPS_SQ)
    p23 = torch.sqrt(torch.clamp_min(c2, 0.0) * torch.clamp_min(c3, 0.0) + M4_GEOM_EPS_SQ)
    g_coinc = torch.sqrt(p01 * p23 + M4_GEOM_EPS_SQ) - M4_GEOM_EPS_OFFSET
    v_sub = M4_INV_SUBSPACE_SCALE * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3) - c_bar * c_bar
    return c_bar + DEFAULT_TRACELESS_GAMMA * (c_pos * c_pos) + DEFAULT_COINCIDENCE_GAMMA * g_coinc - DEFAULT_SUBSPACE_VAR_PENALTY * v_sub


__all__ = [
    "ComplexRegisterVEProj",
    "DEFAULT_PSI0_HIGHWAY_THETA",
    "MultiFiberFrameLift",
    "PSI0_HW_MAX_THETA",
    "Psi0HighwayGate",
    "QKVProjMode",
    "SplitRealUnconstrainedLinear",
    "UNCONSTRAINED_NORM_EPS",
    "_compute_m4_coincidence_observable",
    "_compute_poly_povm_weights",
    "_eager_m4_coincidence_chunk_step",
    "_init_complex_unit_rays",
    "_init_online_eval_state",
    "_init_real_orthogonal_matrix",
    "_online_logsumexp_chunk_update",
    "from_multi_fiber_registers",
    "make_complex_or_split_linear",
]
