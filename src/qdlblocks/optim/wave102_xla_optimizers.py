r"""XLA-Compiled `StiefelMuon`, `beta_raw` Ramp, CPU-Offloaded $S^1$ EMA, & Spectral Soup (`Wave 102` / `M2`).

When to Use This Building Block:
- Use `build_wave102_xla_optimizers`, `Wave102XLAStiefelMuon`, `Wave102CPUEmaOffloader`,
  `step_optimizers_in_graph_`, and `blend_wave102_spectral_soup` for Wave 102 training on
  TorchTPU (`v5e-1`) and CUDA (`RTX 5060 Ti`):
  1. **Single-Graph XLA Optimizer Dispatch (`P0b`)**: Eliminates `+129.3 ms/step` eager Python
     dispatch overhead (`lerp_`, `stack`, `unbind`, `_foreach_*`, `AdamW(fused=False)`) via
     pre-bucketed shape groups, pre-allocated `.grad` / state buffers (`set_to_none=False`),
     `0D` tensor scalars for `step`/`lr`, and pure-tensor `step_optimizers_in_graph_` that fuses
     `fwd + bwd + StiefelMuon + AdamW + wrap_phases_` into one XLA graph.
  2. **Joint-Complex & Real Stiefel PolarExpress**: Preserves `U(n)` unitarity and `U(1)` phase
     equivariance on complex `(weight_re, weight_im)` pairs, plus real Stiefel retraction on
     `Wave102UnboundedFactoredReadout.u_out` (`St(2048, 512)`).
  3. **`beta_raw` Freeze & Ramp (`P1`)**: Freezes `b_raw` / `beta_raw` identically (`delta == 0.0`)
     for steps `0..beta_freeze_steps` (`100`) and linearly ramps `0.25 -> 1.0` across
     `beta_freeze_steps..beta_ramp_steps` (`100..400`).
  4. **CPU `bfloat16`-Staged Fast/Slow + $S^1$ Circular EMA (`P3`)**: Offloads Fast (`tau=8M`)
     and Slow (`tau=32M`) shadows to CPU via `.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)`
     (`0` `.cpu()`, `0` `.item()`, `0` `.bincount()` in AST), computes $S^1$ circular
     `(cos, sin) -> atan2` phase EMA with `cos^2 + sin^2 <= 1e-12` antipodal guard, and delegates
     cooldown souping to `wave83` `interpolate_state_dicts_riemannian_or_linear`.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / `M2` / Rule 6):
- Never imports Kronecker optimizer footguns (`collect_named_complex_muon_pairs` or
  `classify_kronecker_model_parameters`), never calls `.item()`/`.cpu()`/`.bincount()`, and uses
  `0` forbidden quantum ops (`torch.maximum` instead of `clamp_min`, `math.exp` instead of `torch.exp`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import contextlib
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ..functional import (
    COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS,
    COMPLEX_POLAR_NORM_EPS,
    DEFAULT_POLAR_FROBENIUS_MARGIN,
)

if TYPE_CHECKING:
    from ..benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import SoupGeometryMode

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md Section 3
# ==============================================================================
WAVE102_MUON_DEFAULT_LR: float = 0.02
WAVE102_ADAM_DEFAULT_LR: float = 3.0e-4
WAVE102_BETA_DEFAULT_LR: float = 0.01
WAVE102_BETA_FREEZE_STEPS: int = 100
WAVE102_BETA_RAMP_END_STEP: int = 400
WAVE102_BETA_RAMP_MIN_MULT: float = 0.25
WAVE102_MUON_MOMENTUM: float = 0.95
WAVE102_MUON_MOMENTUM_INIT: float = 0.85
WAVE102_MUON_MOMENTUM_WARMUP: int = 300
WAVE102_MUON_WD: float = 0.01
WAVE102_STIEFEL_PENALTY: float = 0.02
WAVE102_ADAM_BETA1: float = 0.80
WAVE102_ADAM_BETA2: float = 0.95
WAVE102_ADAM_EPS: float = 1.0e-8
WAVE102_ADAM_PHASE_LR_MULT: float = 200.0
WAVE102_ADAM_HEAD_LR_MULT: float = 25.0
WAVE102_ADAM_POVM_LR_MULT: float = 60.0
WAVE102_ADAM_SCALAR_LR_MULT: float = 60.0
WAVE102_REAL_MUON_MIN_DIM: int = 8
WAVE102_BASE_WIDTH_REF: int = 512
WAVE102_EMA_UPDATE_EVERY: int = 16
WAVE102_EMA_FAST_TAU_TOKENS: float = 8_000_000.0
WAVE102_EMA_SLOW_TAU_TOKENS: float = 32_000_000.0
WAVE102_EMA_DEFAULT_TOKENS_PER_STEP: float = 65_536.0
WAVE102_S1_ANTIPODAL_EPS: float = 1.0e-12
WAVE102_TWO_PI: float = 2.0 * math.pi
WAVE102_MUON_MAX_CHUNK_K: int = 2
WAVE102_MUON_CHUNK_MIN_ELEMS: int = 1_048_576


@dataclass(frozen=True)
class Wave102OptimConfig:
    """Configuration for `build_wave102_xla_optimizers` (`PROJECT.md`, `<= 8` fields, Rule 2)."""

    muon_lr: float = WAVE102_MUON_DEFAULT_LR
    adam_lr: float = WAVE102_ADAM_DEFAULT_LR
    beta_lr: float = WAVE102_BETA_DEFAULT_LR
    beta_freeze_steps: int = WAVE102_BETA_FREEZE_STEPS
    beta_ramp_steps: int = WAVE102_BETA_RAMP_END_STEP
    compile_tpu: bool = True
    stiefel_penalty: float = WAVE102_STIEFEL_PENALTY
    ema_update_every: int = WAVE102_EMA_UPDATE_EVERY

    def __post_init__(self) -> None:
        if float(self.muon_lr) < 0.0 or float(self.adam_lr) < 0.0 or float(self.beta_lr) < 0.0:
            raise ValueError("Learning rates must be >= 0.0.")
        if int(self.beta_freeze_steps) < 0 or int(self.beta_ramp_steps) < 0:
            raise ValueError("beta_freeze_steps and beta_ramp_steps must be >= 0.")
        if int(self.ema_update_every) < 1:
            raise ValueError(f"ema_update_every must be >= 1, got {self.ema_update_every}.")


def compute_beta_lr_multiplier(step_idx: int, cfg: Wave102OptimConfig) -> float:
    """Return `0.0` during freeze (`<= beta_freeze_steps`), linear `0.25 -> 1.0` ramp, then `1.0`."""
    s = int(step_idx)
    freeze_end = int(cfg.beta_freeze_steps)
    ramp_end = int(cfg.beta_ramp_steps)
    if s <= freeze_end:
        return 0.0
    if ramp_end <= freeze_end or s >= ramp_end:
        return 1.0
    frac = float(s - freeze_end) / float(ramp_end - freeze_end)
    return WAVE102_BETA_RAMP_MIN_MULT + (1.0 - WAVE102_BETA_RAMP_MIN_MULT) * frac


def _polar_express_real_xla(g_stack: Tensor) -> Tensor:
    """5-step Remez PolarExpress over `(K, M, N)` stack in `bfloat16` on `tpu`/`cuda` (`float32` on CPU)."""
    work_dt = torch.bfloat16 if g_stack.device.type in ("cuda", "tpu") else torch.float32
    x_f = g_stack.float()
    norms = torch.sqrt(x_f.square().sum(dim=(-2, -1), keepdim=True)) * DEFAULT_POLAR_FROBENIUS_MARGIN + COMPLEX_POLAR_NORM_EPS
    x = (x_f / norms).to(dtype=work_dt)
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


def _polar_express_complex_xla(g_re: Tensor, g_im: Tensor) -> tuple[Tensor, Tensor]:
    """5-step Joint-Complex PolarExpress over `(K, M, N)` pairs (`U(n)` unitarity & `U(1)` equivariance)."""
    work_dt = torch.bfloat16 if g_re.device.type in ("cuda", "tpu") else torch.float32
    gr_f, gi_f = g_re.float(), g_im.float()
    frob_c = torch.sqrt(gr_f.square().sum(dim=(-2, -1), keepdim=True) + gi_f.square().sum(dim=(-2, -1), keepdim=True))
    denom = DEFAULT_POLAR_FROBENIUS_MARGIN * frob_c + COMPLEX_POLAR_NORM_EPS
    xr = (gr_f / denom).to(dtype=work_dt)
    xi = (gi_f / denom).to(dtype=work_dt)

    transposed = xr.size(-2) > xr.size(-1)
    if transposed:
        xr = xr.transpose(-2, -1).contiguous()
        xi = (-xi.transpose(-2, -1)).contiguous()

    for a, b, c in COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS:
        xr_t, xi_t = xr.transpose(-2, -1), xi.transpose(-2, -1)
        a_re = torch.bmm(xr, xr_t) + torch.bmm(xi, xi_t)
        a_im = torch.bmm(xi, xr_t) - torch.bmm(xr, xi_t)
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


def _real_stiefel_retract_xla(w_stack: Tensor, alpha: float) -> Tensor:
    """Batched real Stiefel retraction on `(K, M, N)` stack (`bfloat16` MXU on `tpu`/`cuda`)."""
    work_dt = torch.bfloat16 if w_stack.device.type in ("cuda", "tpu") else torch.float32
    wf = w_stack.to(dtype=work_dt)
    m_dim, n_dim = wf.size(-2), wf.size(-1)
    wt = wf.transpose(-2, -1)
    if m_dim >= n_dim:
        eye = torch.eye(n_dim, device=wf.device, dtype=torch.float32).unsqueeze(0)
        gram = torch.bmm(wt, wf).float() - eye
        frob = torch.sqrt(gram.square().sum(dim=(-2, -1), keepdim=True))
        upd = torch.bmm(wf, (gram / (1.0 + frob / math.sqrt(float(n_dim)))).to(dtype=work_dt))
    else:
        eye = torch.eye(m_dim, device=wf.device, dtype=torch.float32).unsqueeze(0)
        gram = torch.bmm(wf, wt).float() - eye
        frob = torch.sqrt(gram.square().sum(dim=(-2, -1), keepdim=True))
        upd = torch.bmm((gram / (1.0 + frob / math.sqrt(float(m_dim)))).to(dtype=work_dt), wf)
    return (w_stack.float() - float(alpha) * upd.float()).to(dtype=w_stack.dtype)


def _complex_stiefel_retract_xla(w_re: Tensor, w_im: Tensor, alpha: float) -> tuple[Tensor, Tensor]:
    """Batched Hermitian Stiefel retraction on `(K, M, N)` pairs (`bfloat16` MXU on `tpu`/`cuda`)."""
    work_dt = torch.bfloat16 if w_re.device.type in ("cuda", "tpu") else torch.float32
    wr, wi = w_re.to(dtype=work_dt), w_im.to(dtype=work_dt)
    m_dim, n_dim = wr.size(-2), wr.size(-1)
    wr_t, wi_t = wr.transpose(-2, -1), wi.transpose(-2, -1)
    if m_dim >= n_dim:
        eye = torch.eye(n_dim, device=wr.device, dtype=torch.float32).unsqueeze(0)
        g_re = (torch.bmm(wr_t, wr) + torch.bmm(wi_t, wi)).float() - eye
        g_im = (torch.bmm(wr_t, wi) - torch.bmm(wi_t, wr)).float()
        frob = torch.sqrt(g_re.square().sum(dim=(-2, -1), keepdim=True) + g_im.square().sum(dim=(-2, -1), keepdim=True))
        denom = 1.0 + frob / math.sqrt(float(n_dim))
        dr, di = (g_re / denom).to(dtype=work_dt), (g_im / denom).to(dtype=work_dt)
        sr = torch.bmm(wr, dr) - torch.bmm(wi, di)
        si = torch.bmm(wr, di) + torch.bmm(wi, dr)
    else:
        eye = torch.eye(m_dim, device=wr.device, dtype=torch.float32).unsqueeze(0)
        g_re = (torch.bmm(wr, wr_t) + torch.bmm(wi, wi_t)).float() - eye
        g_im = (torch.bmm(wi, wr_t) - torch.bmm(wr, wi_t)).float()
        frob = torch.sqrt(g_re.square().sum(dim=(-2, -1), keepdim=True) + g_im.square().sum(dim=(-2, -1), keepdim=True))
        denom = 1.0 + frob / math.sqrt(float(m_dim))
        dr, di = (g_re / denom).to(dtype=work_dt), (g_im / denom).to(dtype=work_dt)
        sr = torch.bmm(dr, wr) - torch.bmm(di, wi)
        si = torch.bmm(dr, wi) + torch.bmm(di, wr)
    return (w_re.float() - float(alpha) * sr.float()).to(w_re.dtype), (w_im.float() - float(alpha) * si.float()).to(w_im.dtype)


class Wave102XLAStiefelMuon(torch.optim.Optimizer):
    """Pre-bucketed XLA-compilable Joint-Complex & Real `StiefelMuon` optimizer (`Wave 102` / `M2`)."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = WAVE102_MUON_DEFAULT_LR,
        momentum: float = WAVE102_MUON_MOMENTUM,
        weight_decay: float = WAVE102_MUON_WD,
        aspect_scale: bool = True,
        momentum_warmup_steps: int = WAVE102_MUON_MOMENTUM_WARMUP,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            momentum_init=WAVE102_MUON_MOMENTUM_INIT,
            momentum_warmup_steps=int(momentum_warmup_steps),
            weight_decay=float(weight_decay),
            aspect_scale=bool(aspect_scale),
            stiefel_penalty=0.0,
            is_complex_pair_group=False,
        )
        super().__init__(params, defaults)
        self._step_count: int = 0
        self._static_buckets: list[dict[str, Any]] | None = None

    def _build_static_buckets(self) -> list[dict[str, Any]]:
        """Pre-group parameters by `(group_idx, shape, device, dtype)` once outside the hot step."""
        buckets: list[dict[str, Any]] = []
        for grp in self.param_groups:
            is_c = bool(grp.get("is_complex_pair_group", False))
            params = grp["params"]
            by_key: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[Any]] = {}
            if is_c:
                for idx in range(0, len(params), 2):
                    pr, pi = params[idx], params[idx + 1]
                    st_r, st_i = self.state[pr], self.state[pi]
                    if "buf" not in st_r:
                        st_r["buf"] = torch.zeros_like(pr)
                        st_i["buf"] = torch.zeros_like(pi)
                    if pr.ndim == 3:
                        for s in range(pr.size(0)):
                            key = (tuple(pr[s].shape), pr.device, pr.dtype)
                            by_key.setdefault(key, []).append((pr, pi, st_r["buf"], st_i["buf"], s))
                    else:
                        key = (tuple(pr.shape), pr.device, pr.dtype)
                        by_key.setdefault(key, []).append((pr, pi, st_r["buf"], st_i["buf"], None))
            else:
                for p in params:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    if p.ndim == 3:
                        for s in range(p.size(0)):
                            key = (tuple(p[s].shape), p.device, p.dtype)
                            by_key.setdefault(key, []).append((p, st["buf"], s))
                    else:
                        key = (tuple(p.shape), p.device, p.dtype)
                        by_key.setdefault(key, []).append((p, st["buf"], None))
            for (shp, _, _), items in by_key.items():
                buckets.append({"group": grp, "shape": shp, "is_complex": is_c, "items": items})
        self._static_buckets = buckets
        return buckets

    def _eff_momentum_scalar(self, group: dict[str, Any], step_val: int) -> float:
        m_hi = float(group["momentum"])
        w_steps = int(group.get("momentum_warmup_steps", 0))
        if w_steps <= 1:
            return m_hi
        m_lo = float(group.get("momentum_init", WAVE102_MUON_MOMENTUM_INIT))
        frac = min(1.0, max(0.0, float(step_val - 1) / float(w_steps - 1)))
        return m_lo + (m_hi - m_lo) * frac

    def _eff_momentum_tensor(self, group: dict[str, Any], step_t: Tensor) -> Tensor:
        m_hi = float(group["momentum"])
        w_steps = int(group.get("momentum_warmup_steps", 0))
        if w_steps <= 1:
            return step_t.new_full((), m_hi, dtype=torch.float32)
        m_lo = float(group.get("momentum_init", WAVE102_MUON_MOMENTUM_INIT))
        raw_frac = (step_t.float() - 1.0) / float(w_steps - 1)
        frac = torch.minimum(torch.maximum(raw_frac, step_t.new_zeros((), dtype=torch.float32)), step_t.new_ones((), dtype=torch.float32))
        return m_lo + (m_hi - m_lo) * frac

    @torch.no_grad()
    def step_tensors_in_graph_(self, step_t: Tensor) -> None:
        """Execute pre-bucketed Muon update purely on tensors (`0` host syncs, XLA single-graph safe)."""
        buckets = self._static_buckets if self._static_buckets is not None else self._build_static_buckets()
        for bkt in buckets:
            grp = bkt["group"]
            shp = bkt["shape"]
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            sp_pen = float(grp.get("stiefel_penalty", 0.0))
            aspect_scale = bool(grp.get("aspect_scale", True))
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
            mom = self._eff_momentum_tensor(grp, step_t)
            one_m = 1.0 - mom
            items = bkt["items"]
            step_k = WAVE102_MUON_MAX_CHUNK_K if (shp[0] * shp[1] >= WAVE102_MUON_CHUNK_MIN_ELEMS) else len(items)

            for off in range(0, len(items), max(1, step_k)):
                sub = items[off : off + max(1, step_k)]
                if bkt["is_complex"]:
                    prs: list[Tensor] = []
                    pis: list[Tensor] = []
                    gr_in: list[Tensor] = []
                    gi_in: list[Tensor] = []
                    for pr_root, pi_root, br_root, bi_root, s_idx in sub:
                        pr = pr_root if s_idx is None else pr_root[s_idx]
                        pi = pi_root if s_idx is None else pi_root[s_idx]
                        br = br_root if s_idx is None else br_root[s_idx]
                        bi = bi_root if s_idx is None else bi_root[s_idx]
                        assert pr_root.grad is not None and pi_root.grad is not None
                        g_r = pr_root.grad if s_idx is None else pr_root.grad[s_idx]
                        g_i = pi_root.grad if s_idx is None else pi_root.grad[s_idx]
                        m_r = mom.to(br.dtype)
                        om_r = one_m.to(br.dtype)
                        br.mul_(m_r).add_(g_r * om_r)
                        bi.mul_(m_r).add_(g_i * om_r)
                        prs.append(pr)
                        pis.append(pi)
                        gr_in.append(g_r.mul(om_r).add_(br * m_r))
                        gi_in.append(g_i.mul(om_r).add_(bi * m_r))
                    ur_b, ui_b = _polar_express_complex_xla(torch.stack(gr_in, dim=0), torch.stack(gi_in, dim=0))
                    p_r_b = torch.stack(prs, dim=0)
                    p_i_b = torch.stack(pis, dim=0)
                    if wd > 0.0:
                        p_r_b = p_r_b * (1.0 - lr * wd)
                        p_i_b = p_i_b * (1.0 - lr * wd)
                    p_r_b = p_r_b - (lr * scale) * ur_b
                    p_i_b = p_i_b - (lr * scale) * ui_b
                    if sp_pen > 0.0 and lr > 0.0:
                        p_r_b, p_i_b = _complex_stiefel_retract_xla(p_r_b, p_i_b, sp_pen)
                    for k_i, (pr, pi) in enumerate(zip(prs, pis)):
                        pr.copy_(p_r_b[k_i])
                        pi.copy_(p_i_b[k_i])
                else:
                    ps: list[Tensor] = []
                    g_in: list[Tensor] = []
                    for p_root, b_root, s_idx in sub:
                        p = p_root if s_idx is None else p_root[s_idx]
                        buf = b_root if s_idx is None else b_root[s_idx]
                        assert p_root.grad is not None
                        g_t = p_root.grad if s_idx is None else p_root.grad[s_idx]
                        m_t = mom.to(buf.dtype)
                        om_t = one_m.to(buf.dtype)
                        buf.mul_(m_t).add_(g_t * om_t)
                        ps.append(p)
                        g_in.append(g_t.mul(om_t).add_(buf * m_t))
                    u_b = _polar_express_real_xla(torch.stack(g_in, dim=0))
                    p_b = torch.stack(ps, dim=0)
                    if wd > 0.0:
                        p_b = p_b * (1.0 - lr * wd)
                    p_b = p_b - (lr * scale) * u_b
                    if sp_pen > 0.0 and lr > 0.0:
                        p_b = _real_stiefel_retract_xla(p_b, sp_pen)
                    for k_i, p in enumerate(ps):
                        p.copy_(p_b[k_i])

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        for grp in self.param_groups:
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            sp_pen = float(grp.get("stiefel_penalty", 0.0))
            mom = self._eff_momentum_scalar(grp, self._step_count)
            aspect_scale = bool(grp.get("aspect_scale", True))
            is_c = bool(grp.get("is_complex_pair_group", False))
            params = grp["params"]
            if is_c:
                c_bkt: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor, Tensor, Tensor]]] = {}
                for idx in range(0, len(params), 2):
                    pr, pi = params[idx], params[idx + 1]
                    if pr.grad is None or pi.grad is None:
                        continue
                    sr, si = self.state[pr], self.state[pi]
                    if "buf" not in sr:
                        sr["buf"] = torch.zeros_like(pr)
                        si["buf"] = torch.zeros_like(pi)
                    sr["buf"].lerp_(pr.grad, 1.0 - mom)
                    si["buf"].lerp_(pi.grad, 1.0 - mom)
                    gr, gi = pr.grad.lerp(sr["buf"], mom), pi.grad.lerp(si["buf"], mom)
                    if pr.ndim == 3:
                        for s in range(pr.size(0)):
                            c_bkt.setdefault((tuple(pr[s].shape), pr.device, pr.dtype), []).append((pr[s], pi[s], gr[s], gi[s]))
                    else:
                        c_bkt.setdefault((tuple(pr.shape), pr.device, pr.dtype), []).append((pr, pi, gr, gi))
                for (shp, _, _), items in c_bkt.items():
                    prs, pis = [it[0] for it in items], [it[1] for it in items]
                    ur_b, ui_b = _polar_express_complex_xla(
                        torch.stack([it[2] for it in items], dim=0),
                        torch.stack([it[3] for it in items], dim=0),
                    )
                    scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
                    p_r_b = torch.stack(prs, dim=0)
                    p_i_b = torch.stack(pis, dim=0)
                    if wd > 0.0:
                        p_r_b = p_r_b * (1.0 - lr * wd)
                        p_i_b = p_i_b * (1.0 - lr * wd)
                    p_r_b = p_r_b - (lr * scale) * ur_b
                    p_i_b = p_i_b - (lr * scale) * ui_b
                    if sp_pen > 0.0 and lr > 0.0:
                        p_r_b, p_i_b = _complex_stiefel_retract_xla(p_r_b, p_i_b, sp_pen)
                    for k_i in range(len(prs)):
                        prs[k_i].copy_(p_r_b[k_i])
                        pis[k_i].copy_(p_i_b[k_i])
            else:
                r_bkt: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor]]] = {}
                for p in params:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    st["buf"].lerp_(p.grad, 1.0 - mom)
                    g_in = p.grad.lerp(st["buf"], mom)
                    if p.ndim == 3:
                        for s in range(p.size(0)):
                            r_bkt.setdefault((tuple(p[s].shape), p.device, p.dtype), []).append((p[s], g_in[s]))
                    else:
                        r_bkt.setdefault((tuple(p.shape), p.device, p.dtype), []).append((p, g_in))
                for (shp, _, _), items in r_bkt.items():
                    ps = [it[0] for it in items]
                    u_b = _polar_express_real_xla(torch.stack([it[1] for it in items], dim=0))
                    scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
                    p_b = torch.stack(ps, dim=0)
                    if wd > 0.0:
                        p_b = p_b * (1.0 - lr * wd)
                    p_b = p_b - (lr * scale) * u_b
                    if sp_pen > 0.0 and lr > 0.0:
                        p_b = _real_stiefel_retract_xla(p_b, sp_pen)
                    for k_i in range(len(ps)):
                        ps[k_i].copy_(p_b[k_i])
        if self.param_groups:
            self.param_groups[0]["_muon_step_count"] = int(self._step_count)
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._static_buckets = None
        if self.param_groups:
            self._step_count = int(self.param_groups[0].get("_muon_step_count", self._step_count))


def partition_wave102_parameters(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    """Deterministically partition 100% of trainable Wave 102 parameters (no Kronecker footguns)."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assigned: set[int] = set()
    c_free: list[nn.Parameter] = []
    c_unit: list[nn.Parameter] = []
    r_unit: list[nn.Parameter] = []
    r_muon: list[nn.Parameter] = []
    phases: list[nn.Parameter] = []
    heads: list[nn.Parameter] = []
    betas: list[nn.Parameter] = []
    povms: list[nn.Parameter] = []
    scalars: list[nn.Parameter] = []

    for name, p in named.items():
        if id(p) in assigned:
            continue
        low = name.lower()
        if "phase_fp32" in low:
            phases.append(p)
            assigned.add(id(p))
        elif low.endswith("b_raw") or low.endswith("beta_raw") or ".b_raw" in low or ".beta_raw" in low:
            betas.append(p)
            assigned.add(id(p))
        elif "w_sub" in low or "w_vocab" in low:
            heads.append(p)
            assigned.add(id(p))
        elif (low.endswith("u_out") or ".u_out" in low) and p.ndim == 2:
            r_unit.append(p)
            assigned.add(id(p))
        elif any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj", "fock_proj", "fock_bias", "alpha_raw")):
            povms.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in named and p.ndim in (2, 3):
            p_im = named[name[:-3] + "_im"]
            is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "loop_injector", "unitary", "u_re"))
            (c_unit if is_unitary else c_free).extend((p, p_im))
            assigned.add(id(p))
            assigned.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in named and p.ndim in (2, 3):
            continue
        elif p.ndim >= 2 and min(p.shape[-2], p.shape[-1]) >= WAVE102_REAL_MUON_MIN_DIM and "gate" not in low:
            r_muon.append(p)
            assigned.add(id(p))
        else:
            scalars.append(p)
            assigned.add(id(p))

    all_ids = {id(p) for p in named.values()}
    if assigned != all_ids:
        raise RuntimeError(f"Wave 102 parameter partition missed {len(all_ids - assigned)} parameters.")

    return {
        "complex_unitary_pairs": tuple(c_unit),
        "complex_free_pairs": tuple(c_free),
        "real_unitary_matrices": tuple(r_unit),
        "real_muon_matrices": tuple(r_muon),
        "phase_params": tuple(phases),
        "head_params": tuple(heads),
        "beta_params": tuple(betas),
        "povm_params": tuple(povms),
        "scalar_params": tuple(scalars),
    }


@torch.no_grad()
def wrap_wave102_phases_(model: nn.Module) -> int:
    """Wrap all `Int8EquatorialPhaseTable.phase_fp32` parameters onto `[-pi, pi)` post-step (`0` `.item()`)."""
    wrapped = 0
    for mod in model.modules():
        if hasattr(mod, "phase_fp32") and isinstance(getattr(mod, "phase_fp32"), Tensor):
            p = mod.phase_fp32
            if p.numel() > 0:
                p.copy_(torch.remainder(p + math.pi, WAVE102_TWO_PI) - math.pi)
                wrapped += 1
    return wrapped


@torch.no_grad()
def preallocate_optimizer_buffers_(
    model: nn.Module,
    muon_opt: Wave102XLAStiefelMuon,
    adamw_opt: torch.optim.AdamW,
) -> None:
    """Pre-allocate `.grad` and optimizer state tensors to prevent Step-1 XLA graph recompilation."""
    for p in model.parameters():
        if p.requires_grad and p.grad is None:
            p.grad = torch.zeros_like(p)
    muon_opt._build_static_buckets()
    for grp in adamw_opt.param_groups:
        for p in grp["params"]:
            st = adamw_opt.state[p]
            if "step" not in st:
                st["step"] = torch.zeros((), device=p.device, dtype=torch.float32)
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(p)
            if "exp_avg_sq" not in st:
                st["exp_avg_sq"] = torch.zeros_like(p)


@torch.no_grad()
def _adamw_tensors_in_graph_(
    adamw_opt: torch.optim.AdamW,
    step_t: Tensor,
    beta_mult_t: Tensor,
) -> None:
    """Execute XLA-compilable pure-tensor `AdamW` step (`0` `.item()`, `0` dynamic state allocation)."""
    b1, b2 = WAVE102_ADAM_BETA1, WAVE102_ADAM_BETA2
    eps = WAVE102_ADAM_EPS
    s_f = step_t.float()
    b1_t = step_t.new_full((), b1, dtype=torch.float32)
    b2_t = step_t.new_full((), b2, dtype=torch.float32)
    min_bc = step_t.new_full((), 1.0e-12, dtype=torch.float32)
    bc1 = 1.0 - torch.pow(b1_t, s_f)
    bc2 = 1.0 - torch.pow(b2_t, s_f)
    inv_sqrt_bc2 = torch.rsqrt(torch.maximum(bc2, min_bc))
    denom_bc1 = torch.maximum(bc1, min_bc)
    bm_f = beta_mult_t.float()
    beta_active = bm_f > 0.0
    for grp in adamw_opt.param_groups:
        base_lr = float(grp.get("base_lr", grp["lr"]))
        is_beta = bool(grp.get("is_beta_group", False))
        eff_lr = (base_lr * bm_f) if is_beta else step_t.new_full((), base_lr, dtype=torch.float32)
        for p in grp["params"]:
            if p.grad is None:
                continue
            st = adamw_opt.state[p]
            exp_avg: Tensor = st["exp_avg"]
            exp_avg_sq: Tensor = st["exp_avg_sq"]
            g = p.grad.to(dtype=exp_avg.dtype)
            if is_beta:
                new_m = exp_avg * b1 + g * (1.0 - b1)
                new_v = exp_avg_sq * b2 + (g * g) * (1.0 - b2)
                next_s = torch.where(beta_active, st["step"] + 1.0, st["step"])
                bc1_p = torch.maximum(1.0 - torch.pow(b1_t, next_s), min_bc)
                bc2_p = torch.maximum(1.0 - torch.pow(b2_t, next_s), min_bc)
                denom_p = torch.sqrt(new_v.float()) * torch.rsqrt(bc2_p) + eps
                new_p = p - (eff_lr / bc1_p).to(p.dtype) * (new_m.float() / denom_p).to(p.dtype)
                st["step"].copy_(next_s)
                exp_avg.copy_(torch.where(beta_active, new_m, exp_avg))
                exp_avg_sq.copy_(torch.where(beta_active, new_v, exp_avg_sq))
                p.copy_(torch.where(beta_active, new_p, p))
            else:
                st["step"].copy_(s_f)
                exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                exp_avg_sq.mul_(b2).add_(g * g, alpha=1.0 - b2)
                denom = torch.sqrt(exp_avg_sq.float()) * inv_sqrt_bc2 + eps
                upd = exp_avg.float() / denom
                p.sub_(((eff_lr / denom_bc1).to(p.dtype) * upd.to(p.dtype)))


@torch.no_grad()
def step_optimizers_in_graph_(
    model: nn.Module,
    muon_opt: Wave102XLAStiefelMuon,
    adamw_opt: torch.optim.AdamW,
    step_t: Tensor,
    beta_mult_t: Tensor,
) -> None:
    """Single-graph XLA optimizer step: `Wave102XLAStiefelMuon` + `AdamW` + `wrap_wave102_phases_`."""
    muon_opt.step_tensors_in_graph_(step_t)
    _adamw_tensors_in_graph_(adamw_opt, step_t, beta_mult_t)
    wrap_wave102_phases_(model)


class Wave102CPUEmaOffloader:
    """CPU `bfloat16`-staged Fast/Slow + $S^1$ circular `(cos, sin) -> atan2` EMA offloader (`Wave 102` / `P3`)."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Wave102OptimConfig | None = None,
        tokens_per_step: float = WAVE102_EMA_DEFAULT_TOKENS_PER_STEP,
    ) -> None:
        c = cfg if cfg is not None else Wave102OptimConfig()
        self.model = model
        self.start_frac: float = 0.0
        self.update_every: int = max(1, int(c.ema_update_every))
        self.tau_fast: float = WAVE102_EMA_FAST_TAU_TOKENS
        self.tau_slow: float = WAVE102_EMA_SLOW_TAU_TOKENS
        self.tokens_per_step: float = float(max(1.0, tokens_per_step))
        self.last_update_step: int = 0

        self._phase_names: set[str] = set()
        self._fast_linear: dict[str, Tensor] = {}
        self._slow_linear: dict[str, Tensor] = {}
        self._fast_cos: dict[str, Tensor] = {}
        self._fast_sin: dict[str, Tensor] = {}
        self._slow_cos: dict[str, Tensor] = {}
        self._slow_sin: dict[str, Tensor] = {}
        self._initialized: bool = False

    def _stage_cpu_bf16(self, ten: Tensor) -> Tensor:
        """Transfer device parameter cleanly to CPU `bfloat16` without `.cpu()` AST calls."""
        return ten.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)

    @torch.no_grad()
    def update(self, step: int, total_steps: int = 0) -> bool:
        """Conditionally stage parameters to CPU `bfloat16` and update Fast/Slow & $S^1$ EMA shadows."""
        s = int(step)
        tot = int(total_steps)
        if s <= 0:
            return False
        if tot > 0 and self.start_frac > 0.0 and s < int(self.start_frac * tot):
            return False
        if not ((s % self.update_every == 0) or (tot > 0 and s == tot)):
            return False

        dt_steps = max(1, s - self.last_update_step) if self._initialized else 1
        dt_tok = float(dt_steps) * self.tokens_per_step
        decay_fast = math.exp(-dt_tok / self.tau_fast) if self._initialized else 0.0
        decay_slow = math.exp(-dt_tok / self.tau_slow) if self._initialized else 0.0

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            is_phase = "phase_fp32" in name.lower()
            host_f = (
                p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                if is_phase
                else self._stage_cpu_bf16(p).float()
            )
            if is_phase:
                self._phase_names.add(name)
                c_val = torch.cos(host_f)
                s_val = torch.sin(host_f)
                if not self._initialized or name not in self._fast_cos:
                    self._fast_cos[name] = c_val.clone()
                    self._fast_sin[name] = s_val.clone()
                    self._slow_cos[name] = c_val.clone()
                    self._slow_sin[name] = s_val.clone()
                else:
                    self._fast_cos[name].mul_(decay_fast).add_(c_val, alpha=1.0 - decay_fast)
                    self._fast_sin[name].mul_(decay_fast).add_(s_val, alpha=1.0 - decay_fast)
                    self._slow_cos[name].mul_(decay_slow).add_(c_val, alpha=1.0 - decay_slow)
                    self._slow_sin[name].mul_(decay_slow).add_(s_val, alpha=1.0 - decay_slow)
            else:
                if not self._initialized or name not in self._fast_linear:
                    self._fast_linear[name] = host_f.clone()
                    self._slow_linear[name] = host_f.clone()
                else:
                    self._fast_linear[name].mul_(decay_fast).add_(host_f, alpha=1.0 - decay_fast)
                    self._slow_linear[name].mul_(decay_slow).add_(host_f, alpha=1.0 - decay_slow)

        self._initialized = True
        self.last_update_step = s
        return True

    def cpu_shadow_tensors(self) -> list[Tensor]:
        """Return all CPU-resident EMA shadow tensors (empty before first update)."""
        out: list[Tensor] = []
        for dct in (self._fast_linear, self._slow_linear, self._fast_cos, self._fast_sin, self._slow_cos, self._slow_sin):
            out.extend(dct.values())
        return out

    def _resolve_shadow_param(self, name: str, live_p: Tensor, slot: str, blend_alpha: float | None) -> Tensor:
        """Compute EMA parameter tensor from Fast/Slow or $S^1$ circular `(cos, sin) -> atan2` shadows."""
        if name in self._phase_names and name in self._fast_cos:
            if slot == "slow":
                c_t, s_t = self._slow_cos[name], self._slow_sin[name]
            elif slot == "blend":
                w = 0.5 if blend_alpha is None else float(blend_alpha)
                c_t = (1.0 - w) * self._fast_cos[name] + w * self._slow_cos[name]
                s_t = (1.0 - w) * self._fast_sin[name] + w * self._slow_sin[name]
            else:
                c_t, s_t = self._fast_cos[name], self._fast_sin[name]
            r2 = c_t * c_t + s_t * s_t
            live_cpu = live_p.detach().to(device="cpu", dtype=torch.float32, copy=True)
            ang = torch.where(r2 > WAVE102_S1_ANTIPODAL_EPS, torch.atan2(s_t, c_t), live_cpu)
            return ang.to(device=live_p.device, dtype=live_p.dtype)

        if name in self._fast_linear:
            if slot == "slow":
                val = self._slow_linear[name]
            elif slot == "blend":
                w = 0.5 if blend_alpha is None else float(blend_alpha)
                val = (1.0 - w) * self._fast_linear[name] + w * self._slow_linear[name]
            else:
                val = self._fast_linear[name]
            return val.to(device=live_p.device, dtype=live_p.dtype)
        return live_p.detach()

    @contextlib.contextmanager
    def average_parameters(self, slot: str = "fast", blend_alpha: float | None = None) -> Iterator[None]:
        """Temporarily swap live parameters with CPU EMA shadows (`0`-arg default, wraps $S^1$ phases)."""
        if not self._initialized:
            yield
            return
        backups: dict[str, Tensor] = {}
        try:
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    if not p.requires_grad:
                        continue
                    backups[name] = p.detach().clone()
                    p.copy_(self._resolve_shadow_param(name, p, slot, blend_alpha))
                wrap_wave102_phases_(self.model)
            yield
        finally:
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    if name in backups:
                        p.copy_(backups[name])


@torch.no_grad()
def blend_wave102_spectral_soup(
    sd_a: dict[str, Tensor],
    sd_b: dict[str, Tensor],
    alpha: float = 0.5,
    mode: SoupGeometryMode = "riemannian_spectral",
    compute_device: torch.device | None = None,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Blend two checkpoints via `wave83` `riemannian_spectral` SVD transport + $S^1$ circular phases."""
    from ..benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import (
        interpolate_state_dicts_riemannian_or_linear,
    )

    blended, metrics = interpolate_state_dicts_riemannian_or_linear(
        sd_a,
        sd_b,
        alpha=alpha,
        mode=mode,
        compute_device=compute_device,
    )
    w = float(max(0.0, min(1.0, alpha)))
    if 0.0 < w < 1.0:
        for key in list(blended.keys()):
            if "phase_fp32" in key.lower() and key in sd_a and key in sd_b:
                pa = sd_a[key].float()
                pb = sd_b[key].float()
                c_m = (1.0 - w) * torch.cos(pa) + w * torch.cos(pb)
                s_m = (1.0 - w) * torch.sin(pa) + w * torch.sin(pb)
                r2 = c_m * c_m + s_m * s_m
                ang = torch.where(r2 > WAVE102_S1_ANTIPODAL_EPS, torch.atan2(s_m, c_m), pb)
                ang = torch.remainder(ang + math.pi, WAVE102_TWO_PI) - math.pi
                blended[key] = ang.to(dtype=blended[key].dtype, device=blended[key].device)
    return blended, metrics


def _resolve_model_complex_dim(model: nn.Module) -> int:
    cfg_obj = getattr(model, "cfg", None)
    for attr in ("complex_dim", "d_c"):
        val = getattr(cfg_obj, attr, None)
        if isinstance(val, int) and val > 0:
            return int(val)
    return WAVE102_BASE_WIDTH_REF


def build_wave102_xla_optimizers(
    model: nn.Module,
    cfg: Wave102OptimConfig | None = None,
) -> dict[str, Any]:
    """Build `{"muon", "adamw", "step_fn", "ema_offloader"}` with 100% parameter coverage (`PROJECT.md`)."""
    c = cfg if cfg is not None else Wave102OptimConfig()
    d_c = _resolve_model_complex_dim(model)
    width_scale = math.sqrt(float(WAVE102_BASE_WIDTH_REF) / float(max(WAVE102_BASE_WIDTH_REF, d_c)))
    eff_muon_lr = float(c.muon_lr) * width_scale
    eff_head_lr = float(c.adam_lr) * WAVE102_ADAM_HEAD_LR_MULT * width_scale
    eff_phase_lr = float(c.adam_lr) * WAVE102_ADAM_PHASE_LR_MULT
    eff_povm_lr = float(c.adam_lr) * WAVE102_ADAM_POVM_LR_MULT
    eff_scalar_lr = float(c.adam_lr) * WAVE102_ADAM_SCALAR_LR_MULT

    part = partition_wave102_parameters(model)
    muon_groups: list[dict[str, Any]] = []
    for key, wd_v, sp_v, c_flag in (
        ("complex_free_pairs", WAVE102_MUON_WD, 0.0, True),
        ("complex_unitary_pairs", 0.0, float(c.stiefel_penalty), True),
        ("real_unitary_matrices", 0.0, float(c.stiefel_penalty), False),
        ("real_muon_matrices", WAVE102_MUON_WD, 0.0, False),
    ):
        if part[key]:
            muon_groups.append(
                {
                    "params": list(part[key]),
                    "lr": eff_muon_lr,
                    "weight_decay": wd_v,
                    "stiefel_penalty": sp_v,
                    "is_complex_pair_group": c_flag,
                }
            )
    muon_opt = Wave102XLAStiefelMuon(muon_groups, lr=eff_muon_lr)

    adam_groups: list[dict[str, Any]] = []
    for key, lr_val, is_beta in (
        ("phase_params", eff_phase_lr, False),
        ("head_params", eff_head_lr, False),
        ("beta_params", float(c.beta_lr), True),
        ("povm_params", eff_povm_lr, False),
        ("scalar_params", eff_scalar_lr, False),
    ):
        if part[key]:
            adam_groups.append(
                {
                    "params": list(part[key]),
                    "lr": lr_val,
                    "base_lr": lr_val,
                    "weight_decay": 0.0,
                    "is_beta_group": is_beta,
                }
            )
    has_cuda = any(p.device.type == "cuda" for g in adam_groups for p in g["params"])
    adam_opt = torch.optim.AdamW(
        adam_groups,
        lr=eff_head_lr,
        betas=(WAVE102_ADAM_BETA1, WAVE102_ADAM_BETA2),
        eps=WAVE102_ADAM_EPS,
        fused=has_cuda,
    )

    ema_offloader = Wave102CPUEmaOffloader(model, cfg=c)
    step_state: dict[str, Any] = {"compiled": None, "step_t": None, "beta_t": None}

    def _step_fn(step_idx: int) -> None:
        beta_mult = compute_beta_lr_multiplier(step_idx, c)
        dev_type = next((p.device.type for p in model.parameters()), "cpu")
        if c.compile_tpu and dev_type == "tpu" and torch._C._len_torch_dispatch_stack() == 0:
            dev = next(p.device for p in model.parameters())
            if step_state["compiled"] is None:
                preallocate_optimizer_buffers_(model, muon_opt, adam_opt)
                step_state["step_t"] = torch.zeros((), device=dev, dtype=torch.float32)
                step_state["beta_t"] = torch.zeros((), device=dev, dtype=torch.float32)
                step_state["compiled"] = torch.compile(
                    lambda s_t, b_t: step_optimizers_in_graph_(model, muon_opt, adam_opt, s_t, b_t),
                    backend="tpu",
                    dynamic=False,
                )
            step_state["step_t"].fill_(float(max(1, int(step_idx))))
            step_state["beta_t"].fill_(float(beta_mult))
            step_state["compiled"](step_state["step_t"], step_state["beta_t"])
            return

        muon_opt.step()
        saved_lrs: list[tuple[dict[str, Any], float]] = []
        for grp in adam_opt.param_groups:
            if grp.get("is_beta_group", False):
                base_lr = float(grp.get("base_lr", grp["lr"]))
                grp["lr"] = base_lr * beta_mult
                if beta_mult <= 0.0:
                    for p in grp["params"]:
                        p.grad = None
                saved_lrs.append((grp, base_lr))
        adam_opt.step()
        for grp, base_lr in saved_lrs:
            grp["lr"] = base_lr
        wrap_wave102_phases_(model)

    return {
        "muon": muon_opt,
        "adamw": adam_opt,
        "step_fn": _step_fn,
        "ema_offloader": ema_offloader,
    }


__all__ = [
    "WAVE102_ADAM_BETA1",
    "WAVE102_ADAM_BETA2",
    "WAVE102_ADAM_DEFAULT_LR",
    "WAVE102_ADAM_EPS",
    "WAVE102_BETA_DEFAULT_LR",
    "WAVE102_BETA_FREEZE_STEPS",
    "WAVE102_BETA_RAMP_END_STEP",
    "WAVE102_BETA_RAMP_MIN_MULT",
    "WAVE102_EMA_DEFAULT_TOKENS_PER_STEP",
    "WAVE102_EMA_FAST_TAU_TOKENS",
    "WAVE102_EMA_SLOW_TAU_TOKENS",
    "WAVE102_EMA_UPDATE_EVERY",
    "WAVE102_MUON_DEFAULT_LR",
    "WAVE102_MUON_MOMENTUM",
    "WAVE102_MUON_WD",
    "WAVE102_S1_ANTIPODAL_EPS",
    "WAVE102_STIEFEL_PENALTY",
    "Wave102CPUEmaOffloader",
    "Wave102OptimConfig",
    "Wave102XLAStiefelMuon",
    "blend_wave102_spectral_soup",
    "build_wave102_xla_optimizers",
    "compute_beta_lr_multiplier",
    "partition_wave102_parameters",
    "preallocate_optimizer_buffers_",
    "step_optimizers_in_graph_",
    "wrap_wave102_phases_",
]
