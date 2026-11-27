r"""Compiled Shape-Batched `StiefelMuon` PolarExpress Optimizer (`Wave 95` / `EXPERIMENT_PLAN_115.md`).

When to Use This Building Block:
- Use `CompiledBatchedStiefelMuon`, `partition_fat_quantum_parameters`, and `build_fat_quantum_optimizers`
  for `FatQuantumSpeedrunGPT` (and any wide `bfloat16` split-`(re, im)` quantum architecture) to keep
  optimizer step time `<= 5%` of total step time at `batch_tokens = 65,536`.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_115.md` / `Wave 95` & `Wave 44` Track 1):
- Uncompiled per-matrix Python loops in `StiefelMuon.step()` launch dozens of small kernels per step.
- Grouping same-shape real matrices and Joint-Complex `(W_re, W_im)` pairs into contiguous 3D stacks
  processed by `@torch.compile(dynamic=False)` 5-step Remez PolarExpress kernels + `torch._foreach_*`
  multi-tensor updates preserves exact `U(n)` unitarity, `U(1)` phase equivariance, and Stiefel
  retraction while reducing optimizer wall-clock overhead to `< 1–3%`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..functional import (
    COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS,
    COMPLEX_POLAR_NORM_EPS,
    DEFAULT_POLAR_FROBENIUS_MARGIN,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
COMPILED_MUON_DEFAULT_LR: float = 0.03
COMPILED_MUON_DEFAULT_MOMENTUM: float = 0.95
COMPILED_MUON_DEFAULT_MOMENTUM_INIT: float = 0.85
COMPILED_MUON_MOMENTUM_WARMUP_STEPS: int = 300
COMPILED_MUON_DEFAULT_WD: float = 0.01
COMPILED_MUON_DEFAULT_NS_STEPS: int = 5
COMPILED_MUON_UNITARY_STIEFEL_PENALTY: float = 0.02
COMPILED_ADAM_PHASE_LR: float = 0.08
COMPILED_ADAM_HEAD_LR: float = 0.008
COMPILED_ADAM_BIAS_LR: float = 0.03
COMPILED_ADAM_SCALAR_LR: float = 0.04
COMPILED_ADAM_BETA1: float = 0.80
COMPILED_ADAM_BETA2: float = 0.95
COMPILED_ADAM_EPS: float = 1.0e-8


def _polar_express_real_batched_eager(g_stack: Tensor) -> Tensor:
    """5-step Remez PolarExpress over `(K, M, N)` real stack in `bfloat16` via `torch.bmm`."""
    work_dt = torch.bfloat16 if g_stack.is_cuda else torch.float32
    x = g_stack.to(dtype=work_dt)
    norms = torch.sqrt(x.float().square().sum(dim=(-2, -1), keepdim=True)) * DEFAULT_POLAR_FROBENIUS_MARGIN + COMPLEX_POLAR_NORM_EPS
    x = (x.float() / norms).to(dtype=work_dt)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    for a, b, c in COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS:
        gram = torch.bmm(x, x.transpose(-2, -1))
        poly = b * gram + c * torch.bmm(gram, gram)
        x = a * x + torch.bmm(poly, x)
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(dtype=g_stack.dtype)


def _polar_express_complex_batched_eager(g_re: Tensor, g_im: Tensor) -> tuple[Tensor, Tensor]:
    """5-step Joint-Complex PolarExpress over `(K, M, N)` `(re, im)` stacks (`U(1)`-equivariant)."""
    work_dt = torch.bfloat16 if g_re.is_cuda else torch.float32
    frob_c = torch.sqrt(
        g_re.float().square().sum(dim=(-2, -1), keepdim=True)
        + g_im.float().square().sum(dim=(-2, -1), keepdim=True)
    )
    denom = DEFAULT_POLAR_FROBENIUS_MARGIN * frob_c + COMPLEX_POLAR_NORM_EPS
    xr = (g_re.float() / denom).to(dtype=work_dt)
    xi = (g_im.float() / denom).to(dtype=work_dt)

    transposed = xr.size(-2) > xr.size(-1)
    if transposed:
        xr = xr.transpose(-2, -1).contiguous()
        xi = (-xi.transpose(-2, -1)).contiguous()

    for a, b, c in COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS:
        # Hermitian Gram A = X X^H = (xr xr^T + xi xi^T) + i (xi xr^T - xr xi^T)
        xr_t = xr.transpose(-2, -1)
        xi_t = xi.transpose(-2, -1)
        a_re = torch.bmm(xr, xr_t) + torch.bmm(xi, xi_t)
        a_im = torch.bmm(xi, xr_t) - torch.bmm(xr, xi_t)
        # A^2 = (a_re^2 - a_im^2) + i (a_re a_im + a_im a_re)
        a2_re = torch.bmm(a_re, a_re) - torch.bmm(a_im, a_im)
        a2_im = torch.bmm(a_re, a_im) + torch.bmm(a_im, a_re)
        p_re = b * a_re + c * a2_re
        p_im = b * a_im + c * a2_im
        nx_re = a * xr + torch.bmm(p_re, xr) - torch.bmm(p_im, xi)
        nx_im = a * xi + torch.bmm(p_re, xi) + torch.bmm(p_im, xr)
        xr, xi = nx_re, nx_im

    if transposed:
        xr = xr.transpose(-2, -1)
        xi = -xi.transpose(-2, -1)
    return xr.to(dtype=g_re.dtype), xi.to(dtype=g_im.dtype)


def _complex_stiefel_retract_batched_eager(w_re: Tensor, w_im: Tensor, alpha: float) -> tuple[Tensor, Tensor]:
    """Batched Hermitian Stiefel retraction on `(K, M, N)` complex pairs (`W <- W - a * W (W^H W - I) / d`)."""
    wr = w_re.float()
    wi = w_im.float()
    m_dim, n_dim = wr.size(-2), wr.size(-1)
    if m_dim >= n_dim:
        eye = torch.eye(n_dim, device=wr.device, dtype=torch.float32).unsqueeze(0)
        wr_t, wi_t = wr.transpose(-2, -1), wi.transpose(-2, -1)
        g_re = torch.bmm(wr_t, wr) + torch.bmm(wi_t, wi) - eye
        g_im = torch.bmm(wr_t, wi) - torch.bmm(wi_t, wr)
        frob = torch.sqrt(g_re.square().sum(dim=(-2, -1), keepdim=True) + g_im.square().sum(dim=(-2, -1), keepdim=True))
        denom = 1.0 + frob / math.sqrt(float(n_dim))
        dr, di = g_re / denom, g_im / denom
        sr = torch.bmm(wr, dr) - torch.bmm(wi, di)
        si = torch.bmm(wr, di) + torch.bmm(wi, dr)
    else:
        eye = torch.eye(m_dim, device=wr.device, dtype=torch.float32).unsqueeze(0)
        wr_t, wi_t = wr.transpose(-2, -1), wi.transpose(-2, -1)
        g_re = torch.bmm(wr, wr_t) + torch.bmm(wi, wi_t) - eye
        g_im = torch.bmm(wi, wr_t) - torch.bmm(wr, wi_t)
        frob = torch.sqrt(g_re.square().sum(dim=(-2, -1), keepdim=True) + g_im.square().sum(dim=(-2, -1), keepdim=True))
        denom = 1.0 + frob / math.sqrt(float(m_dim))
        dr, di = g_re / denom, g_im / denom
        sr = torch.bmm(dr, wr) - torch.bmm(di, wi)
        si = torch.bmm(dr, wi) + torch.bmm(di, wr)
    return (wr - float(alpha) * sr).to(w_re.dtype), (wi - float(alpha) * si).to(w_im.dtype)


_COMPILED_REAL_POLAR_FN: Any = None
_COMPILED_COMPLEX_POLAR_FN: Any = None
_COMPILED_COMPLEX_RETRACT_FN: Any = None


def compiled_real_polar_express_batched(g_stack: Tensor, use_compile: bool = True) -> Tensor:
    """Dispatch shape-batched real PolarExpress (compiled on CUDA with `dynamic=False`)."""
    global _COMPILED_REAL_POLAR_FN
    if use_compile and g_stack.is_cuda and torch._C._len_torch_dispatch_stack() == 0:
        if _COMPILED_REAL_POLAR_FN is None:
            _COMPILED_REAL_POLAR_FN = torch.compile(_polar_express_real_batched_eager, dynamic=False)
        return _COMPILED_REAL_POLAR_FN(g_stack)
    return _polar_express_real_batched_eager(g_stack)


def compiled_complex_polar_express_batched(
    g_re: Tensor,
    g_im: Tensor,
    use_compile: bool = True,
) -> tuple[Tensor, Tensor]:
    """Dispatch shape-batched Joint-Complex PolarExpress (compiled on CUDA with `dynamic=False`)."""
    global _COMPILED_COMPLEX_POLAR_FN
    if use_compile and g_re.is_cuda and torch._C._len_torch_dispatch_stack() == 0:
        if _COMPILED_COMPLEX_POLAR_FN is None:
            _COMPILED_COMPLEX_POLAR_FN = torch.compile(_polar_express_complex_batched_eager, dynamic=False)
        return _COMPILED_COMPLEX_POLAR_FN(g_re, g_im)
    return _polar_express_complex_batched_eager(g_re, g_im)


def compiled_complex_stiefel_retract_batched(
    w_re: Tensor,
    w_im: Tensor,
    alpha: float,
    use_compile: bool = True,
) -> tuple[Tensor, Tensor]:
    """Dispatch shape-batched Hermitian Stiefel retraction (compiled on CUDA with `dynamic=False`)."""
    global _COMPILED_COMPLEX_RETRACT_FN
    if use_compile and w_re.is_cuda and torch._C._len_torch_dispatch_stack() == 0:
        if _COMPILED_COMPLEX_RETRACT_FN is None:
            _COMPILED_COMPLEX_RETRACT_FN = torch.compile(_complex_stiefel_retract_batched_eager, dynamic=False)
        return _COMPILED_COMPLEX_RETRACT_FN(w_re, w_im, alpha)
    return _complex_stiefel_retract_batched_eager(w_re, w_im, alpha)


class CompiledBatchedStiefelMuon(torch.optim.Optimizer):
    """Shape-batched compiled `StiefelMuon` optimizer keeping PolarExpress overhead `<= 5%`."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = COMPILED_MUON_DEFAULT_LR,
        momentum: float = COMPILED_MUON_DEFAULT_MOMENTUM,
        weight_decay: float = COMPILED_MUON_DEFAULT_WD,
        aspect_scale: bool = True,
        use_compile: bool = True,
        momentum_warmup_steps: int = COMPILED_MUON_MOMENTUM_WARMUP_STEPS,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            momentum_init=COMPILED_MUON_DEFAULT_MOMENTUM_INIT,
            momentum_warmup_steps=int(momentum_warmup_steps),
            weight_decay=float(weight_decay),
            aspect_scale=bool(aspect_scale),
            stiefel_penalty=0.0,
            is_complex_pair_group=False,
            use_compile=bool(use_compile),
        )
        super().__init__(params, defaults)
        self._step_count: int = 0

    def _eff_momentum(self, group: dict[str, Any]) -> float:
        m_hi = float(group["momentum"])
        w_steps = int(group.get("momentum_warmup_steps", 0))
        if w_steps <= 1:
            return m_hi
        m_lo = float(group.get("momentum_init", COMPILED_MUON_DEFAULT_MOMENTUM_INIT))
        frac = min(1.0, max(0.0, float(self._step_count - 1) / float(w_steps - 1)))
        return m_lo + (m_hi - m_lo) * frac

    def _step_real_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        mom = self._eff_momentum(group)
        use_compile = bool(group.get("use_compile", True))
        aspect_scale = bool(group.get("aspect_scale", True))

        buckets: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor]]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            st = self.state[p]
            if "buf" not in st:
                st["buf"] = torch.zeros_like(p.grad)
            buf: Tensor = st["buf"]
            buf.lerp_(p.grad, 1.0 - mom)
            g_in = p.grad.lerp(buf, mom)
            if p.ndim == 3:
                for s in range(p.size(0)):
                    key = (tuple(p[s].shape), p.device, p.dtype)
                    buckets.setdefault(key, []).append((p[s], g_in[s]))
            else:
                key = (tuple(p.shape), p.device, p.dtype)
                buckets.setdefault(key, []).append((p, g_in))

        for (shp, _, _), items in buckets.items():
            ps = [it[0] for it in items]
            g_stack = torch.stack([it[1] for it in items], dim=0)
            u_stack = compiled_real_polar_express_batched(g_stack, use_compile=use_compile)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, list(u_stack.unbind(dim=0)), alpha=-lr * scale)

    def _step_complex_pair_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        mom = self._eff_momentum(group)
        use_compile = bool(group.get("use_compile", True))
        aspect_scale = bool(group.get("aspect_scale", True))
        stiefel_pen = float(group.get("stiefel_penalty", 0.0))

        params = group["params"]
        if len(params) % 2 != 0:
            raise ValueError(f"Complex pair group requires even param count, got {len(params)}")

        buckets: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor, Tensor, Tensor]]] = {}
        for idx in range(0, len(params), 2):
            p_re, p_im = params[idx], params[idx + 1]
            if p_re.grad is None or p_im.grad is None:
                continue
            st_r = self.state[p_re]
            st_i = self.state[p_im]
            if "buf" not in st_r:
                st_r["buf"] = torch.zeros_like(p_re.grad)
                st_i["buf"] = torch.zeros_like(p_im.grad)
            st_r["buf"].lerp_(p_re.grad, 1.0 - mom)
            st_i["buf"].lerp_(p_im.grad, 1.0 - mom)
            gr = p_re.grad.lerp(st_r["buf"], mom)
            gi = p_im.grad.lerp(st_i["buf"], mom)
            if p_re.ndim == 3:
                for s in range(p_re.size(0)):
                    key = (tuple(p_re[s].shape), p_re.device, p_re.dtype)
                    buckets.setdefault(key, []).append((p_re[s], p_im[s], gr[s], gi[s]))
            else:
                key = (tuple(p_re.shape), p_re.device, p_re.dtype)
                buckets.setdefault(key, []).append((p_re, p_im, gr, gi))

        for (shp, _, _), items in buckets.items():
            prs = [it[0] for it in items]
            pis = [it[1] for it in items]
            gr_b = torch.stack([it[2] for it in items], dim=0)
            gi_b = torch.stack([it[3] for it in items], dim=0)
            ur_b, ui_b = compiled_complex_polar_express_batched(gr_b, gi_b, use_compile=use_compile)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
            if wd > 0.0:
                torch._foreach_mul_(prs, 1.0 - lr * wd)
                torch._foreach_mul_(pis, 1.0 - lr * wd)
            torch._foreach_add_(prs, list(ur_b.unbind(dim=0)), alpha=-lr * scale)
            torch._foreach_add_(pis, list(ui_b.unbind(dim=0)), alpha=-lr * scale)
            if stiefel_pen > 0.0:
                wr_b = torch.stack(prs, dim=0)
                wi_b = torch.stack(pis, dim=0)
                nr_b, ni_b = compiled_complex_stiefel_retract_batched(wr_b, wi_b, stiefel_pen, use_compile=use_compile)
                for k_i in range(len(prs)):
                    prs[k_i].copy_(nr_b[k_i])
                    pis[k_i].copy_(ni_b[k_i])

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        for group in self.param_groups:
            if group.get("is_complex_pair_group", False):
                self._step_complex_pair_group(group)
            else:
                self._step_real_group(group)
        return loss


@dataclass(frozen=True)
class FatQuantumOptConfig:
    """Hyperparameters for `build_fat_quantum_optimizers` (`<= 8` fields, Rule 2)."""

    muon_lr: float = COMPILED_MUON_DEFAULT_LR
    phase_lr: float = COMPILED_ADAM_PHASE_LR
    head_lr: float = COMPILED_ADAM_HEAD_LR
    bias_lr: float = COMPILED_ADAM_BIAS_LR
    scalar_lr: float = COMPILED_ADAM_SCALAR_LR
    weight_decay: float = COMPILED_MUON_DEFAULT_WD
    stiefel_penalty: float = COMPILED_MUON_UNITARY_STIEFEL_PENALTY
    use_compile: bool = True


@dataclass(frozen=True)
class FatQuantumParameterPartition:
    """100%-coverage parameter partition for `FatQuantumSpeedrunGPT`."""

    complex_free_pairs: tuple[nn.Parameter, ...]
    complex_unitary_pairs: tuple[nn.Parameter, ...]
    real_muon_matrices: tuple[nn.Parameter, ...]
    phase_params: tuple[nn.Parameter, ...]
    head_params: tuple[nn.Parameter, ...]
    bias_params: tuple[nn.Parameter, ...]
    scalar_params: tuple[nn.Parameter, ...]


def partition_fat_quantum_parameters(model: nn.Module) -> FatQuantumParameterPartition:
    """Deterministically partition 100% of trainable parameters in `FatQuantumSpeedrunGPT`."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assigned: set[int] = set()
    c_free: list[nn.Parameter] = []
    c_unit: list[nn.Parameter] = []
    r_muon: list[nn.Parameter] = []
    phases: list[nn.Parameter] = []
    heads: list[nn.Parameter] = []
    biases: list[nn.Parameter] = []
    scalars: list[nn.Parameter] = []

    for name, p in named.items():
        if id(p) in assigned:
            continue
        low = name.lower()
        if "phase_fp32" in low:
            phases.append(p)
            assigned.add(id(p))
        elif "w_vocab" in low:
            heads.append(p)
            assigned.add(id(p))
        elif "unigram_bias" in low:
            biases.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in named and p.ndim in (2, 3):
            p_im = named[name[:-3] + "_im"]
            if "entangler" in low or "u_even" in low or "u_odd" in low or "lift_proj" in low or "loop_injector" in low:
                c_unit.extend((p, p_im))
            else:
                c_free.extend((p, p_im))
            assigned.add(id(p))
            assigned.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in named and p.ndim in (2, 3):
            continue
        elif p.ndim >= 2 and min(p.shape[-2], p.shape[-1]) >= 8 and "smear_gate" not in low and "attn_gate" not in low and "ve_gate" not in low:
            r_muon.append(p)
            assigned.add(id(p))
        else:
            scalars.append(p)
            assigned.add(id(p))

    all_ids = {id(p) for p in named.values()}
    if assigned != all_ids:
        raise RuntimeError(f"FatQuantum parameter partition missed {len(all_ids - assigned)} parameters.")

    return FatQuantumParameterPartition(
        complex_free_pairs=tuple(c_free),
        complex_unitary_pairs=tuple(c_unit),
        real_muon_matrices=tuple(r_muon),
        phase_params=tuple(phases),
        head_params=tuple(heads),
        bias_params=tuple(biases),
        scalar_params=tuple(scalars),
    )


def build_fat_quantum_optimizers(
    model: nn.Module,
    opt_cfg: FatQuantumOptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(CompiledBatchedStiefelMuon, fused AdamW)` with 100% parameter coverage."""
    cfg = opt_cfg if opt_cfg is not None else FatQuantumOptConfig()
    part = partition_fat_quantum_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    if part.complex_free_pairs:
        muon_groups.append(
            {
                "params": list(part.complex_free_pairs),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part.complex_unitary_pairs:
        muon_groups.append(
            {
                "params": list(part.complex_unitary_pairs),
                "lr": cfg.muon_lr,
                "weight_decay": 0.0,
                "stiefel_penalty": cfg.stiefel_penalty,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part.real_muon_matrices:
        muon_groups.append(
            {
                "params": list(part.real_muon_matrices),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": False,
                "use_compile": cfg.use_compile,
            }
        )
    muon_opt = CompiledBatchedStiefelMuon(muon_groups, lr=cfg.muon_lr, use_compile=cfg.use_compile)

    adam_groups: list[dict[str, Any]] = []
    if part.phase_params:
        adam_groups.append({"params": list(part.phase_params), "lr": cfg.phase_lr, "weight_decay": 0.0})
    if part.head_params:
        adam_groups.append({"params": list(part.head_params), "lr": cfg.head_lr, "weight_decay": 0.0})
    if part.bias_params:
        adam_groups.append({"params": list(part.bias_params), "lr": cfg.bias_lr, "weight_decay": 0.0})
    if part.scalar_params:
        adam_groups.append({"params": list(part.scalar_params), "lr": cfg.scalar_lr, "weight_decay": 0.0})

    is_cuda = any(p.is_cuda for p in model.parameters())
    adam_opt = torch.optim.AdamW(
        adam_groups,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=is_cuda,
    )
    return muon_opt, adam_opt


@torch.no_grad()
def wrap_fat_quantum_phases_(model: nn.Module) -> int:
    """Wrap all `Int8EquatorialPhaseTable.phase_fp32` parameters onto `[-pi, pi)` after `adam_opt.step()`."""
    wrapped = 0
    for mod in model.modules():
        if hasattr(mod, "wrap_phases_") and hasattr(mod, "phase_fp32"):
            mod.wrap_phases_()  # type: ignore[operator]
            wrapped += 1
    return wrapped


__all__ = [
    "COMPILED_MUON_DEFAULT_LR",
    "CompiledBatchedStiefelMuon",
    "FatQuantumOptConfig",
    "FatQuantumParameterPartition",
    "build_fat_quantum_optimizers",
    "compiled_complex_polar_express_batched",
    "compiled_complex_stiefel_retract_batched",
    "compiled_real_polar_express_batched",
    "partition_fat_quantum_parameters",
    "wrap_fat_quantum_phases_",
]
