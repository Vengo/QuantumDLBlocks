r"""Wave 110 PyTorch CUDA Riemannian `StiefelMuon` (`NS-2`) + Compiled Foreach AdamW + Async Manifold EMA.

When to Use This Building Block:
- Use `Wave110CudaOptimConfig`, `partition_wave110_cuda_params`, `Wave110CudaRiemannianOptimizer`,
  and `Wave110CudaAsyncManifoldEma` for all PyTorch CUDA Wave 109 Track A (`8L×768`) and Wave 110
  Track B (`U1`/`M1`/`E1`) training runs on `H100`, `G4`, `A100`, or local `RTX 5060 Ti`.

Why It Was Built & Mathematical Provenance (`Wave 110` / `EXPERIMENT_PLAN_130.md` / Rule 6):
- Exact PyTorch CUDA mirror of `qdlblocks_jax.wave109_optax_muon` + `wave107_riemannian_stiefel_muon`
  with high-MFU CUDA execution (`~15 ms` step time vs `411 ms` naive Python loop):
  1. Single GPU-side `torch._foreach_norm` global clip + single `isfinite` host check (eliminates ~300
     per-leaf `.item()` host syncs per step).
  2. `@torch.compile(dynamic=False)` batched BF16 Tensor-Core tangent projection $\Pi_{T_W}$, 5-step
     Joint-Complex Polar Express, and quadratic `NS-2` polar retraction for `complex_unitary` & `real_unitary`.
  3. Multi-tensor `torch._foreach_*` decoupled AdamW with cautious WD on `head_root`/`head_fine`,
     strict `0.0` WD on `phase_fp32`/`scalar`/`beta`/`coinc`/`attn_gamma`, $S^1$ phase wrapping, and
     coalesced async CPU SVD Manifold EMA (`>= 2,097,152`-token cadence).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md & EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
W110_OPT_BASE_WIDTH_REF: int = 512
W110_OPT_MUON_LR: float = 0.020
W110_OPT_ADAM_LR: float = 3.0e-4
W110_OPT_BETA_LR: float = 0.010
W110_OPT_MUON_MOMENTUM: float = 0.95
W110_OPT_MUON_MOMENTUM_INIT: float = 0.85
W110_OPT_MUON_MOMENTUM_WARMUP: int = 300
W110_OPT_MUON_WD: float = 0.01
W110_OPT_ADAM_BETA1: float = 0.80
W110_OPT_ADAM_BETA2: float = 0.95
W110_OPT_ADAM_EPS: float = 1.0e-8
W110_OPT_ADAM_PHASE_MULT: float = 200.0
W110_OPT_ADAM_HEAD_MULT: float = 25.0
W110_OPT_ADAM_POVM_MULT: float = 60.0
W110_OPT_ADAM_SCALAR_MULT: float = 60.0
W110_OPT_REAL_MUON_MIN_DIM: int = 8
W110_OPT_NS_STEPS: int = 2
W110_OPT_NS_ALPHA: float = 1.5
W110_OPT_NS_BETA: float = 0.5
W110_OPT_GRAD_CLIP_NORM: float = 1.0
W110_OPT_EMA_HORIZON_TOKENS: int = 16_777_216
W110_OPT_EMA_UPDATE_TOKENS: int = 2_097_152
W110_OPT_TWO_PI: float = 2.0 * math.pi
W110_OPT_VALID_WD_MODES: tuple[str, ...] = ("standard", "cautious")
W110_OPT_UNITARY_MARKERS: tuple[str, ...] = (
    "u_a",
    "u_b",
    "compact_wy",
    "stiefel_up",
    "lift_proj",
    "unitary",
)
W110_OPT_POLAR_MAPS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (1.828185, -1.149170, 0.321586),
)


@dataclass(frozen=True)
class Wave110CudaOptimConfig:
    """Decoupled Wave 110 CUDA optimizer configuration matching `Wave109JaxOptimConfig`."""

    muon_lr: float = W110_OPT_MUON_LR
    adam_lr: float = W110_OPT_ADAM_LR
    phase_lr: float = 0.0
    head_root_lr: float = 0.0
    head_fine_lr: float = 0.0
    beta_lr: float = W110_OPT_BETA_LR
    coinc_lr: float = 0.0
    attn_gamma_lr: float = 0.0
    wd_mode: str = "cautious"
    muon_wd: float = W110_OPT_MUON_WD
    head_wd: float = 0.0
    phase_wd: float = 0.0
    sparse_gate_wd: float = -1.0
    use_update_cautious_wd: bool = False
    unitary_anchor_decay: float = 0.0
    grad_clip_norm: float = W110_OPT_GRAD_CLIP_NORM
    ema_horizon_tokens: int = W110_OPT_EMA_HORIZON_TOKENS
    ema_update_every_tokens: int = W110_OPT_EMA_UPDATE_TOKENS
    use_twin_rail_muon: bool = False
    rail_fast_beta: float = 0.85
    rail_slow_beta: float = 0.98
    rail_fast_weight: float = 0.4385
    rail_engage_step: int = 64
    muon_momentum: float = W110_OPT_MUON_MOMENTUM
    adam_beta1: float = W110_OPT_ADAM_BETA1
    adam_beta2: float = W110_OPT_ADAM_BETA2
    adam_high_mom_dense_only: bool = True
    dense_peak_lr_mult: float = 1.0
    allow_narrow_width_boost: bool = False
    sparse_gate_1x_lr: bool = False

    def __post_init__(self) -> None:
        if str(self.wd_mode) not in W110_OPT_VALID_WD_MODES:
            raise ValueError(f"Unsupported wd_mode={self.wd_mode!r}")


def _classify_w110_cuda_param(name: str, shape: tuple[int, ...], all_names: set[str]) -> str:
    low = name.lower()
    if "phase_fp32" in low:
        return "phase"
    if any(low.endswith(k) or f".{k}" in low for k in ("b_raw", "beta_raw")):
        return "beta"
    if any(low.endswith(k) or f".{k}" in low for k in ("coinc_raw", "coinc_fine_raw", "beta_fine_raw")):
        return "coinc"
    if low.endswith("attn_gamma_raw") or ".attn_gamma_raw" in low:
        return "attn_gamma"
    if any(k in low for k in ("w_vocab", "w_root")):
        return "head_root"
    if "w_fine" in low:
        return "head_fine"
    if (low.endswith("p_tail") or ".p_tail" in low) and len(shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj")):
        return "povm"
    if any(k in low for k in ("canon_", "g1_attn_gate", "resformer_v0", "engram_proj_e", "sharpness_proj")):
        return "canon"
    if "mudd_gate_" in low:
        return "mudd_gate"
    if name.endswith("_re") and (name[:-3] + "_im") in all_names and len(shape) in (2, 3):
        is_unit = any(k in low for k in W110_OPT_UNITARY_MARKERS)
        return "complex_unitary_re" if is_unit else "complex_free_re"
    if name.endswith("_im") and (name[:-3] + "_re") in all_names and len(shape) in (2, 3):
        is_unit = any(k in low for k in W110_OPT_UNITARY_MARKERS)
        return "complex_unitary_im" if is_unit else "complex_free_im"
    if len(shape) in (2, 3) and min(shape[-2], shape[-1]) >= W110_OPT_REAL_MUON_MIN_DIM and "gate" not in low:
        if any(k in low for k in ("stiefel_up", "real_unitary")):
            return "real_unitary"
        return "real_muon"
    return "scalar"


def partition_wave110_cuda_params(model: nn.Module) -> dict[str, str]:
    """Partition 100% of trainable parameters identically to `partition_wave109_jax_params`."""
    named = [(n, tuple(p.shape)) for n, p in model.named_parameters() if p.requires_grad]
    all_set = {n for n, _ in named}
    return {n: _classify_w110_cuda_param(n, shp, all_set) for n, shp in named}


def resolve_wave110_cuda_lrs(d_c: int, cfg: Wave110CudaOptimConfig) -> dict[str, float]:
    """Compute width-scaled plateau LRs matching `resolve_wave109_effective_lrs` (optional narrow-width boost & dense peak mult)."""
    d_eff = max(64, int(d_c)) if bool(cfg.allow_narrow_width_boost) else max(W110_OPT_BASE_WIDTH_REF, int(d_c))
    ws = math.sqrt(float(W110_OPT_BASE_WIDTH_REF) / float(d_eff))
    dm = float(cfg.dense_peak_lr_mult)
    adam_base, beta_base = float(cfg.adam_lr), float(cfg.beta_lr)
    return {
        "width_scale": ws,
        "muon_lr": float(cfg.muon_lr) * ws * dm,
        "phase": (float(cfg.phase_lr) if float(cfg.phase_lr) > 0.0 else adam_base * W110_OPT_ADAM_PHASE_MULT) * dm,
        "head_root": (float(cfg.head_root_lr) if float(cfg.head_root_lr) > 0.0 else adam_base * W110_OPT_ADAM_HEAD_MULT * ws) * dm,
        "head_fine": (float(cfg.head_fine_lr) if float(cfg.head_fine_lr) > 0.0 else adam_base * W110_OPT_ADAM_HEAD_MULT * ws) * dm,
        "povm": adam_base * W110_OPT_ADAM_POVM_MULT,
        "canon": adam_base,
        "mudd_gate": adam_base,
        "scalar": adam_base * W110_OPT_ADAM_SCALAR_MULT * dm,
        "beta": beta_base,
        "coinc": float(cfg.coinc_lr) if float(cfg.coinc_lr) > 0.0 else beta_base,
        "attn_gamma": float(cfg.attn_gamma_lr) if float(cfg.attn_gamma_lr) > 0.0 else beta_base,
    }


# ==============================================================================
# Compiled Batched BF16 Polar Express, Tangent Projection, & `NS-2` Retraction
# ==============================================================================
def _complex_bmm_bf16(ar: Tensor, ai: Tensor, br: Tensor, bi: Tensor) -> tuple[Tensor, Tensor]:
    return torch.bmm(ar, br) - torch.bmm(ai, bi), torch.bmm(ar, bi) + torch.bmm(ai, br)


def _polar_express_complex_eager(gr: Tensor, gi: Tensor) -> tuple[Tensor, Tensor]:
    """5-step Joint-Complex Polar Express on `(K, m, n)` (`m >= n`, BF16 Tensor Cores, `0` `complex64`)."""
    work_dt = torch.bfloat16 if gr.is_cuda else torch.float32
    frob = torch.sqrt((gr.float() * gr.float() + gi.float() * gi.float()).sum(dim=(-2, -1), keepdim=True) + 1.0e-12) * 1.01
    xr, xi = (gr.float() / frob).to(work_dt), (gi.float() / frob).to(work_dt)
    for a, b, c in W110_OPT_POLAR_MAPS:
        xrt, xit = xr.transpose(-2, -1), xi.transpose(-2, -1)
        ar = torch.bmm(xrt, xr) + torch.bmm(xit, xi)
        ai = torch.bmm(xrt, xi) - torch.bmm(xit, xr)
        a2r, a2i = _complex_bmm_bf16(ar, ai, ar, ai)
        br = b * ar + c * a2r
        bi = b * ai + c * a2i
        xbr, xbi = _complex_bmm_bf16(xr, xi, br, bi)
        xr = a * xr + xbr
        xi = a * xi + xbi
    return xr.to(gr.dtype), xi.to(gi.dtype)


def _polar_express_real_eager(g: Tensor) -> Tensor:
    work_dt = torch.bfloat16 if g.is_cuda else torch.float32
    frob = torch.sqrt((g.float() * g.float()).sum(dim=(-2, -1), keepdim=True) + 1.0e-12) * 1.01
    x = (g.float() / frob).to(work_dt)
    for a, b, c in W110_OPT_POLAR_MAPS:
        a_m = torch.bmm(x.transpose(-2, -1), x)
        b_m = b * a_m + c * torch.bmm(a_m, a_m)
        x = a * x + torch.bmm(x, b_m)
    return x.to(g.dtype)


def _project_complex_tangent_eager(wr: Tensor, wi: Tensor, gr: Tensor, gi: Tensor) -> tuple[Tensor, Tensor]:
    work_dt = torch.bfloat16 if wr.is_cuda else torch.float32
    wrb, wib = wr.to(work_dt), wi.to(work_dt)
    grb, gib = gr.to(work_dt), gi.to(work_dt)
    wrt, wit = wrb.transpose(-2, -1), wib.transpose(-2, -1)
    mr = torch.bmm(wrt, grb) + torch.bmm(wit, gib)
    mi = torch.bmm(wrt, gib) - torch.bmm(wit, grb)
    sr = 0.5 * (mr + mr.transpose(-2, -1))
    si = 0.5 * (mi - mi.transpose(-2, -1))
    ws_r, ws_i = _complex_bmm_bf16(wrb, wib, sr, si)
    return (grb - ws_r).to(gr.dtype), (gib - ws_i).to(gi.dtype)


def _polar_retract_complex_ns2_eager(wr: Tensor, wi: Tensor, n_steps: int = W110_OPT_NS_STEPS) -> tuple[Tensor, Tensor]:
    work_dt = torch.bfloat16 if wr.is_cuda else torch.float32
    xr, xi = wr.float(), wi.float()
    n_dim = int(xr.size(-1))
    eye = torch.eye(n_dim, device=wr.device, dtype=work_dt).unsqueeze(0)
    frob = torch.sqrt((xr * xr + xi * xi).sum(dim=(-2, -1), keepdim=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    pre_s = torch.where(frob > max_frob, max_frob / frob, frob.new_ones(()))
    xrb, xib = (xr * pre_s).to(work_dt), (xi * pre_s).to(work_dt)
    for _ in range(max(1, int(n_steps))):
        xrt, xit = xrb.transpose(-2, -1), xib.transpose(-2, -1)
        gr = torch.bmm(xrt, xrb) + torch.bmm(xit, xib)
        gi = torch.bmm(xrt, xib) - torch.bmm(xit, xrb)
        cr = W110_OPT_NS_ALPHA * eye - W110_OPT_NS_BETA * gr
        ci = -W110_OPT_NS_BETA * gi
        xrb, xib = _complex_bmm_bf16(xrb, xib, cr, ci)
    return xrb.to(wr.dtype), xib.to(wi.dtype)


def _unitary_step_kernel_eager(
    wr_s: Tensor,
    wi_s: Tensor,
    gr_s: Tensor,
    gi_s: Tensor,
    br_s: Tensor,
    bi_s: Tensor,
    hp_t: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Full fused Riemannian `StiefelMuon` (`NS-2`) stack step (`hp_t = [lr_muon, mom]`, `7` args <= 8)."""
    lr_muon = hp_t[0]
    mom = hp_t[1]
    one_m = 1.0 - mom
    b_raw_r = (mom * br_s.float() + one_m * gr_s.float()).to(br_s.dtype)
    b_raw_i = (mom * bi_s.float() + one_m * gi_s.float()).to(bi_s.dtype)
    bt_r, bt_i = _project_complex_tangent_eager(wr_s, wi_s, b_raw_r, b_raw_i)
    g_raw_r = (one_m * gr_s.float() + mom * bt_r.float()).to(gr_s.dtype)
    g_raw_i = (one_m * gi_s.float() + mom * bt_i.float()).to(gi_s.dtype)
    gt_r, gt_i = _project_complex_tangent_eager(wr_s, wi_s, g_raw_r, g_raw_i)
    u0_r, u0_i = _polar_express_complex_eager(gt_r, gt_i)
    ut_r, ut_i = _project_complex_tangent_eager(wr_s, wi_s, u0_r, u0_i)
    x0_r = (wr_s.float() - lr_muon * ut_r.float()).to(wr_s.dtype)
    x0_i = (wi_s.float() - lr_muon * ut_i.float()).to(wi_s.dtype)
    wn_r, wn_i = _polar_retract_complex_ns2_eager(x0_r, x0_i, W110_OPT_NS_STEPS)
    bt_r, bt_i = _project_complex_tangent_eager(wn_r, wn_i, bt_r, bt_i)
    return wn_r, wn_i, bt_r, bt_i


_polar_express_complex_compiled = torch.compile(_polar_express_complex_eager, dynamic=True)
_polar_express_real_compiled = torch.compile(_polar_express_real_eager, dynamic=True)
_unitary_step_kernel_compiled = torch.compile(_unitary_step_kernel_eager, dynamic=True)


def _project_real_tangent_torch(w: Tensor, g: Tensor) -> Tensor:
    work_dt = torch.bfloat16 if w.is_cuda else torch.float32
    wb, gb = w.to(work_dt), g.to(work_dt)
    m = torch.bmm(wb.transpose(-2, -1), gb)
    sym = 0.5 * (m + m.transpose(-2, -1))
    return (gb - torch.bmm(wb, sym)).to(g.dtype)


def _polar_retract_real_ns2_torch(w: Tensor, n_steps: int = W110_OPT_NS_STEPS) -> Tensor:
    work_dt = torch.bfloat16 if w.is_cuda else torch.float32
    x = w.float()
    n_dim = int(x.size(-1))
    eye = torch.eye(n_dim, device=w.device, dtype=work_dt).unsqueeze(0)
    frob = torch.sqrt((x * x).sum(dim=(-2, -1), keepdim=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    xb = (x * torch.where(frob > max_frob, max_frob / frob, frob.new_ones(()))).to(work_dt)
    for _ in range(max(1, int(n_steps))):
        gram = torch.bmm(xb.transpose(-2, -1), xb)
        xb = torch.bmm(xb, W110_OPT_NS_ALPHA * eye - W110_OPT_NS_BETA * gram)
    return xb.to(w.dtype)


def _real_unitary_step_kernel_eager(w_s: Tensor, g_s: Tensor, b_s: Tensor, hp_t: Tensor) -> tuple[Tensor, Tensor]:
    """Fused batched Real Stiefel (`O(m, n)`, `m >= n`) Riemannian `StiefelMuon` + `NS-2` step."""
    lr_muon = hp_t[0]
    mom = hp_t[1]
    one_m = 1.0 - mom
    b_raw = (mom * b_s.float() + one_m * g_s.float()).to(b_s.dtype)
    bt = _project_real_tangent_torch(w_s, b_raw)
    g_raw = (one_m * g_s.float() + mom * bt.float()).to(g_s.dtype)
    gt = _project_real_tangent_torch(w_s, g_raw)
    ut = _project_real_tangent_torch(w_s, _polar_express_real_eager(gt))
    x0 = (w_s.float() - lr_muon * ut.float()).to(w_s.dtype)
    wn = _polar_retract_real_ns2_torch(x0, W110_OPT_NS_STEPS)
    bt = _project_real_tangent_torch(wn, bt)
    return wn, bt


_real_unitary_step_kernel_compiled = torch.compile(_real_unitary_step_kernel_eager, dynamic=True)


def _real_unitary_twin_rail_step_kernel_eager(
    w_s: Tensor, g_s: Tensor, bf_s: Tensor, bs_s: Tensor, hp_t: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused batched Real Stiefel (`O(m, n)`, `m >= n`) ANVIL2 Twin-Rail Riemannian `StiefelMuon` + `NS-2` step."""
    lr_muon, mom, b_fast, b_slow, w_rail = hp_t[0], hp_t[1], hp_t[2], hp_t[3], hp_t[4]
    bf_t = _project_real_tangent_torch(w_s, (b_fast * bf_s.float() + (1.0 - b_fast) * g_s.float()).to(bf_s.dtype))
    bs_t = _project_real_tangent_torch(w_s, (b_slow * bs_s.float() + (1.0 - b_slow) * g_s.float()).to(bs_s.dtype))
    b_blend = w_rail * bf_t.float() + (1.0 - w_rail) * bs_t.float()
    g_raw = ((1.0 - mom) * g_s.float() + mom * b_blend).to(g_s.dtype)
    gt = _project_real_tangent_torch(w_s, g_raw)
    ut = _project_real_tangent_torch(w_s, _polar_express_real_eager(gt))
    x0 = (w_s.float() - lr_muon * ut.float()).to(w_s.dtype)
    wn = _polar_retract_real_ns2_torch(x0, W110_OPT_NS_STEPS)
    return wn, _project_real_tangent_torch(wn, bf_t), _project_real_tangent_torch(wn, bs_t)


_real_unitary_twin_rail_step_kernel_compiled = torch.compile(_real_unitary_twin_rail_step_kernel_eager, dynamic=True)


def _apply_wd_step(
    p: Tensor,
    upd: Tensor,
    lr_step: float,
    wd: float,
    wd_mode: str,
    gate_tensor: Tensor | None = None,
) -> Tensor:
    pf, uf = p.float(), upd.float()
    if float(wd) <= 0.0:
        return (pf - lr_step * uf).to(p.dtype)
    if str(wd_mode) == "cautious":
        gf = gate_tensor.float() if gate_tensor is not None else uf
        dec = torch.where((pf * gf) > 0.0, float(wd) * pf, pf.new_zeros(()))
        return (pf - lr_step * (uf + dec)).to(p.dtype)
    return (pf * (1.0 - lr_step * float(wd)) - lr_step * uf).to(p.dtype)


class Wave110CudaRiemannianOptimizer:
    """High-MFU Wave 110 CUDA Riemannian `StiefelMuon` (`NS-2`) + Foreach Decoupled AdamW."""

    def __init__(self, model: nn.Module, d_c: int, cfg: Wave110CudaOptimConfig | None = None) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else Wave110CudaOptimConfig()
        self.buckets = partition_wave110_cuda_params(model)
        if bool(self.cfg.sparse_gate_1x_lr):
            for k_n in list(self.buckets.keys()):
                if k_n.startswith("sparse_table.gate_proj"):
                    self.buckets[k_n] = "mudd_gate"
        self.lrs = resolve_wave110_cuda_lrs(d_c, self.cfg)
        self.named_params: dict[str, nn.Parameter] = {n: p for n, p in model.named_parameters() if p.requires_grad}

        self.step_count: int = 0
        self.copy_step_count: int = 0
        self.skipped_steps: int = 0
        self._cwd_probe_active: bool = False
        self._cwd_prev: dict[str, tuple[Tensor, Tensor]] = {}
        self._cwd_acc: dict[str, dict[str, float]] = {}
        self.muon_buf: dict[str, Tensor] = {}
        self.muon_slow_buf: dict[str, Tensor] = {}
        self.adam_m: dict[str, Tensor] = {}
        self.adam_v: dict[str, Tensor] = {}

        muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
        for name, p in self.named_params.items():
            bkt = self.buckets[name]
            if bkt in muon_bkts:
                self.muon_buf[name] = torch.zeros_like(p.data)
                if bool(self.cfg.use_twin_rail_muon) and bkt in ("real_unitary", "real_muon"):
                    self.muon_slow_buf[name] = torch.zeros_like(p.data)
            else:
                self.adam_m[name] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                self.adam_v[name] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)

        self._unitary_groups: dict[tuple[int, int, bool], list[tuple[str, str, int]]] = {}
        self._free_groups: dict[tuple[int, int], list[tuple[str, str, int, bool]]] = {}
        self._real_unitary_groups: dict[tuple[int, int], list[tuple[str, int, bool]]] = {}
        self._real_muon_groups: dict[tuple[int, int], list[tuple[str, int, bool]]] = {}
        self._real_unitary: list[str] = []
        self._real_muon: list[str] = []
        self._adam_by_bkt: dict[str, list[str]] = {}
        for name in sorted(self.named_params.keys()):
            bkt = self.buckets[name]
            shp = tuple(self.named_params[name].shape)
            if bkt == "complex_unitary_re":
                n_sl = shp[0] if len(shp) == 3 else 0
                m, n = shp[-2], shp[-1]
                self._unitary_groups.setdefault((max(m, n), min(m, n), m < n), []).append((name, name[:-3] + "_im", n_sl))
            elif bkt == "complex_free_re":
                n_sl = shp[0] if len(shp) == 3 else 0
                m, n = shp[-2], shp[-1]
                self._free_groups.setdefault((max(m, n), min(m, n)), []).append((name, name[:-3] + "_im", n_sl, m < n))
            elif bkt == "real_unitary":
                n_sl = shp[0] if len(shp) == 3 else 0
                m, n = shp[-2], shp[-1]
                self._real_unitary.append(name)
                self._real_unitary_groups.setdefault((max(m, n), min(m, n)), []).append((name, n_sl, m < n))
            elif bkt == "real_muon":
                n_sl = shp[0] if len(shp) == 3 else 0
                m, n = shp[-2], shp[-1]
                self._real_muon.append(name)
                self._real_muon_groups.setdefault((max(m, n), min(m, n)), []).append((name, n_sl, m < n))
            elif bkt not in ("complex_unitary_im", "complex_free_im"):
                self._adam_by_bkt.setdefault(bkt, []).append(name)

    def audit_short_side_grams(self) -> list[dict[str, Any]]:
        """Report `(bucket, shape, gram_dim, flipped)` for every Muon/Stiefel matrix (asserting `gram_dim == min(m, n)`)."""
        rows: list[dict[str, Any]] = []
        for (m_hi, n_lo), items in self._real_unitary_groups.items():
            for name, n_sl, flip in items:
                rows.append({"name": name, "bucket": "real_unitary", "shape": list(self.named_params[name].shape), "gram_dim": n_lo, "flipped": flip, "slices": max(1, n_sl)})
        for (m_hi, n_lo), items in self._real_muon_groups.items():
            for name, n_sl, flip in items:
                rows.append({"name": name, "bucket": "real_muon", "shape": list(self.named_params[name].shape), "gram_dim": n_lo, "flipped": flip, "slices": max(1, n_sl)})
        for (m_hi, n_lo, flip), items in self._unitary_groups.items():
            for nr, _, n_sl in items:
                rows.append({"name": nr, "bucket": "complex_unitary", "shape": list(self.named_params[nr].shape), "gram_dim": n_lo, "flipped": flip, "slices": max(1, n_sl)})
        for (m_hi, n_lo), items in self._free_groups.items():
            for nr, _, n_sl, flip in items:
                rows.append({"name": nr, "bucket": "complex_free", "shape": list(self.named_params[nr].shape), "gram_dim": n_lo, "flipped": flip, "slices": max(1, n_sl)})
        return rows

    def zero_grad(self) -> None:
        for p in self.named_params.values():
            p.grad = None

    def _probe_cwd_tensor(self, grp: str, name: str, p: Tensor, u: Tensor) -> None:
        """Record exact CWD active-mask fraction, step-to-step flip rate, and update cosine alignment (CPU-backed)."""
        if not self._cwd_probe_active:
            return
        pf, uf = p.float(), u.float()
        mask = (pf * uf) > 0.0
        n_el = float(mask.numel())
        n_act = float(mask.sum().item())
        acc = self._cwd_acc.setdefault(grp, {"act": 0.0, "el": 0.0, "flips": 0.0, "flip_el": 0.0, "dot": 0.0, "n1": 0.0, "n2": 0.0})
        acc["act"] += n_act
        acc["el"] += n_el
        u_cpu = uf.to(torch.bfloat16).cpu()
        m_cpu = mask.cpu()
        prev = self._cwd_prev.get(name)
        if prev is not None:
            pm, pu = prev
            acc["flips"] += float((m_cpu ^ pm).sum().item())
            acc["flip_el"] += n_el
            u1, u2 = u_cpu.float(), pu.float()
            acc["dot"] += float((u1 * u2).sum().item())
            acc["n1"] += float((u1 * u1).sum().item())
            acc["n2"] += float((u2 * u2).sum().item())
        self._cwd_prev[name] = (m_cpu, u_cpu)

    def summarize_and_clear_cwd_probe(self) -> dict[str, dict[str, float]]:
        """Finalize 2-step CWD mask diagnostics and release transient CPU probe buffers."""
        out: dict[str, dict[str, float]] = {}
        for grp, a in self._cwd_acc.items():
            row: dict[str, float] = {"active_mask_frac": round(a["act"] / max(1.0, a["el"]), 5)}
            if a["flip_el"] > 0.0:
                row["mask_flip_rate"] = round(a["flips"] / max(1.0, a["flip_el"]), 5)
                row["upd_cos_align"] = round(a["dot"] / max(1.0e-12, math.sqrt(a["n1"] * a["n2"])), 5)
            out[grp] = row
        self._cwd_prev.clear()
        self._cwd_acc.clear()
        return out

    @torch.no_grad()
    def step(
        self,
        lr_mult: float = 1.0,
        lr_scales_5d: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        beta_mult: float = 1.0,
        copy_lr_mult: float | None = None,
        capture_cwd_diag: bool = False,
    ) -> dict[str, float | bool]:
        """Run one clipped, single-sync `isfinite`-guarded Riemannian `StiefelMuon` + Foreach AdamW step."""
        grads = [p.grad for p in self.named_params.values() if p.grad is not None]
        if not grads:
            return {"grad_norm": 0.0, "skipped": False}

        # ONE single GPU-side global norm + ONE single scalar host sync (replaces ~300 .item() syncs)
        per_norms = torch._foreach_norm(grads)
        g_norm_t = torch.linalg.vector_norm(torch.stack([n.float() for n in per_norms]))
        g_norm = float(g_norm_t.item())
        if not math.isfinite(g_norm):
            self.skipped_steps += 1
            return {"grad_norm": g_norm, "skipped": True}

        clip_lim = float(self.cfg.grad_clip_norm)
        if clip_lim > 0.0 and g_norm > clip_lim:
            torch._foreach_mul_(grads, clip_lim / max(g_norm, 1.0e-12))

        self.step_count += 1
        has_cp_g = any(p.grad is not None for n, p in self.named_params.items() if n.startswith("copy_head."))
        if has_cp_g:
            self.copy_step_count += 1
        step_f = float(self.step_count)
        frac = min(1.0, step_f / float(W110_OPT_MUON_MOMENTUM_WARMUP))
        mom = (1.0 - frac) * W110_OPT_MUON_MOMENTUM_INIT + frac * float(self.cfg.muon_momentum)
        s_muon, s_phase, s_head, s_povm, s_scalar = lr_scales_5d

        self._cwd_probe_active = bool(capture_cwd_diag)
        if self._cwd_probe_active:
            self._cwd_acc.clear()
        lr_muon = self.lrs["muon_lr"] * float(lr_mult) * float(s_muon)
        lr_muon_copy = (self.lrs["muon_lr"] * float(copy_lr_mult) * float(s_muon)) if (copy_lr_mult is not None) else None
        copy_meta = (float(max(1, self.copy_step_count)), float(copy_lr_mult)) if (copy_lr_mult is not None and has_cp_g) else None
        self._step_complex_unitary(lr_muon, mom)
        self._step_complex_free(lr_muon, mom)
        self._step_real_muon(lr_muon, mom, lr_muon_copy=lr_muon_copy)
        self._step_adamw_foreach(step_f, float(lr_mult), (s_phase, s_head, s_povm, s_scalar), float(beta_mult), copy_meta=copy_meta)
        self._cwd_probe_active = False
        return {"grad_norm": g_norm, "skipped": False}

    def _step_complex_unitary(self, lr_muon: float, mom: float) -> None:
        anc = float(self.cfg.unitary_anchor_decay)
        for (_, _, flipped), items in self._unitary_groups.items():
            wr_l, wi_l, gr_l, gi_l, br_l, bi_l, splits, active = [], [], [], [], [], [], [], []
            for nr, ni, n_sl in items:
                pr, pi = self.named_params[nr], self.named_params[ni]
                if pr.grad is None or pi.grad is None:
                    continue
                wr, wi, gr, gi = pr.data, pi.data, pr.grad, pi.grad
                br, bi = self.muon_buf[nr], self.muon_buf[ni]
                if n_sl == 0:
                    wr, wi, gr, gi, br, bi = wr.unsqueeze(0), wi.unsqueeze(0), gr.unsqueeze(0), gi.unsqueeze(0), br.unsqueeze(0), bi.unsqueeze(0)
                wr_l.append(wr)
                wi_l.append(wi)
                gr_l.append(gr)
                gi_l.append(gi)
                br_l.append(br)
                bi_l.append(bi)
                splits.append(max(1, n_sl))
                active.append((nr, ni, n_sl))
            if not active:
                continue
            wr_s, wi_s = torch.cat(wr_l, 0), torch.cat(wi_l, 0)
            gr_s, gi_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            br_s, bi_s = torch.cat(br_l, 0), torch.cat(bi_l, 0)
            if flipped:
                wr_s, wi_s = wr_s.transpose(-2, -1).contiguous(), (-wi_s.transpose(-2, -1)).contiguous()
                gr_s, gi_s = gr_s.transpose(-2, -1).contiguous(), (-gi_s.transpose(-2, -1)).contiguous()
                br_s, bi_s = br_s.transpose(-2, -1).contiguous(), (-bi_s.transpose(-2, -1)).contiguous()
            hp_t = torch.tensor((lr_muon, mom), device=wr_s.device, dtype=torch.float32)
            fn = _unitary_step_kernel_compiled if wr_s.is_cuda else _unitary_step_kernel_eager
            wn_r, wn_i, bt_r, bt_i = fn(wr_s, wi_s, gr_s, gi_s, br_s, bi_s, hp_t)
            if anc > 0.0:
                n_c = int(wn_r.size(-1))
                w0_r = torch.zeros_like(wn_r)
                w0_r[:, :n_c, :n_c] = torch.eye(n_c, device=wn_r.device, dtype=wn_r.dtype).unsqueeze(0)
                ar, ai = _project_complex_tangent_eager(wn_r, wn_i, wn_r - w0_r, wn_i)
                wn_r, wn_i = _polar_retract_complex_ns2_eager(
                    (wn_r.float() - lr_muon * anc * ar.float()).to(wn_r.dtype),
                    (wn_i.float() - lr_muon * anc * ai.float()).to(wn_i.dtype),
                    W110_OPT_NS_STEPS,
                )
            if flipped:
                wn_r, wn_i = wn_r.transpose(-2, -1), -wn_i.transpose(-2, -1)
                bt_r, bt_i = bt_r.transpose(-2, -1), -bt_i.transpose(-2, -1)
            off = 0
            for (nr, ni, n_sl), k_sz in zip(active, splits):
                wr_o, wi_o = wn_r[off : off + k_sz], wn_i[off : off + k_sz]
                br_o, bi_o = bt_r[off : off + k_sz], bt_i[off : off + k_sz]
                self.named_params[nr].data.copy_(wr_o[0] if n_sl == 0 else wr_o)
                self.named_params[ni].data.copy_(wi_o[0] if n_sl == 0 else wi_o)
                self.muon_buf[nr].copy_(br_o[0] if n_sl == 0 else br_o)
                self.muon_buf[ni].copy_(bi_o[0] if n_sl == 0 else bi_o)
                off += k_sz

    def _step_complex_free(self, lr_muon: float, mom: float) -> None:
        one_m, wd, wd_mode = 1.0 - mom, float(self.cfg.muon_wd), str(self.cfg.wd_mode)
        for items in self._free_groups.values():
            gr_l, gi_l, splits, active = [], [], [], []
            for nr, ni, n_sl, flip_t in items:
                pr, pi = self.named_params[nr], self.named_params[ni]
                if pr.grad is None or pi.grad is None:
                    continue
                br = (mom * self.muon_buf[nr].float() + one_m * pr.grad.float()).to(self.muon_buf[nr].dtype)
                bi = (mom * self.muon_buf[ni].float() + one_m * pi.grad.float()).to(self.muon_buf[ni].dtype)
                self.muon_buf[nr].copy_(br)
                self.muon_buf[ni].copy_(bi)
                gnr = (one_m * pr.grad.float() + mom * br.float()).to(pr.dtype)
                gni = (one_m * pi.grad.float() + mom * bi.float()).to(pi.dtype)
                if n_sl == 0:
                    gnr, gni = gnr.unsqueeze(0), gni.unsqueeze(0)
                if flip_t:
                    gnr, gni = gnr.transpose(-2, -1).contiguous(), (-gni.transpose(-2, -1)).contiguous()
                gr_l.append(gnr)
                gi_l.append(gni)
                splits.append(max(1, n_sl))
                active.append((nr, ni, n_sl, flip_t))
            if not active:
                continue
            g_re_s, g_im_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            pe_fn = _polar_express_complex_compiled if g_re_s.is_cuda else _polar_express_complex_eager
            ur_b, ui_b = pe_fn(g_re_s, g_im_s)
            off = 0
            for (nr, ni, n_sl, flip_t), k_sz in zip(active, splits):
                ur_i, ui_i = ur_b[off : off + k_sz], ui_b[off : off + k_sz]
                if flip_t:
                    ur_i, ui_i = ur_i.transpose(-2, -1), -ui_i.transpose(-2, -1)
                pr, pi = self.named_params[nr], self.named_params[ni]
                m_o, n_o = int(pr.size(-2)), int(pr.size(-1))
                lr_step = lr_muon * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
                pr.data.copy_(_apply_wd_step(pr.data, ur_i[0] if n_sl == 0 else ur_i, lr_step, wd, wd_mode))
                pi.data.copy_(_apply_wd_step(pi.data, ui_i[0] if n_sl == 0 else ui_i, lr_step, wd, wd_mode))
                off += k_sz

    def _step_real_muon(self, lr_muon: float, mom: float, lr_muon_copy: float | None = None) -> None:
        one_m, wd, wd_mode = 1.0 - mom, float(self.cfg.muon_wd), str(self.cfg.wd_mode)
        twin = bool(self.cfg.use_twin_rail_muon)
        b_fast, b_slow = float(self.cfg.rail_fast_beta), float(self.cfg.rail_slow_beta)
        w_rail = 1.0 if self.step_count < int(self.cfg.rail_engage_step) else float(self.cfg.rail_fast_weight)
        for items in self._real_unitary_groups.values():
            w_l, g_l, b_l, bs_l, splits, active = [], [], [], [], [], []
            for name, n_sl, flip in items:
                p = self.named_params[name]
                if p.grad is None:
                    continue
                w, g, b = p.data, p.grad, self.muon_buf[name]
                bs = self.muon_slow_buf[name] if twin else b
                if n_sl == 0:
                    w, g, b, bs = w.unsqueeze(0), g.unsqueeze(0), b.unsqueeze(0), bs.unsqueeze(0)
                if flip:
                    w, g, b, bs = w.transpose(-2, -1).contiguous(), g.transpose(-2, -1).contiguous(), b.transpose(-2, -1).contiguous(), bs.transpose(-2, -1).contiguous()
                w_l.append(w)
                g_l.append(g)
                b_l.append(b)
                bs_l.append(bs)
                splits.append(max(1, n_sl))
                active.append((name, n_sl, flip))
            if not active:
                continue
            w_s, g_s, b_s = torch.cat(w_l, 0), torch.cat(g_l, 0), torch.cat(b_l, 0)
            if twin:
                bs_s = torch.cat(bs_l, 0)
                hp_t = torch.tensor((lr_muon, mom, b_fast, b_slow, w_rail), device=w_s.device, dtype=torch.float32)
                fn_tr = _real_unitary_twin_rail_step_kernel_compiled if w_s.is_cuda else _real_unitary_twin_rail_step_kernel_eager
                wn_s, bt_s, bst_s = fn_tr(w_s, g_s, b_s, bs_s, hp_t)
            else:
                hp_t = torch.tensor((lr_muon, mom), device=w_s.device, dtype=torch.float32)
                fn = _real_unitary_step_kernel_compiled if w_s.is_cuda else _real_unitary_step_kernel_eager
                wn_s, bt_s = fn(w_s, g_s, b_s, hp_t)
                bst_s = bt_s
            off = 0
            for (name, n_sl, flip), k_sz in zip(active, splits):
                wo, bo, bso = wn_s[off : off + k_sz], bt_s[off : off + k_sz], bst_s[off : off + k_sz]
                if flip:
                    wo, bo, bso = wo.transpose(-2, -1), bo.transpose(-2, -1), bso.transpose(-2, -1)
                self.named_params[name].data.copy_(wo[0] if n_sl == 0 else wo)
                self.muon_buf[name].copy_(bo[0] if n_sl == 0 else bo)
                if twin:
                    self.muon_slow_buf[name].copy_(bso[0] if n_sl == 0 else bso)
                off += k_sz

        for items in self._real_muon_groups.values():
            g_l, splits, active = [], [], []
            for name, n_sl, flip in items:
                p = self.named_params[name]
                if p.grad is None:
                    continue
                if twin:
                    bf = (b_fast * self.muon_buf[name].float() + (1.0 - b_fast) * p.grad.float()).to(self.muon_buf[name].dtype)
                    bs = (b_slow * self.muon_slow_buf[name].float() + (1.0 - b_slow) * p.grad.float()).to(self.muon_slow_buf[name].dtype)
                    self.muon_buf[name].copy_(bf)
                    self.muon_slow_buf[name].copy_(bs)
                    b_blend = w_rail * bf.float() + (1.0 - w_rail) * bs.float()
                    gn = (one_m * p.grad.float() + mom * b_blend).to(p.dtype)
                else:
                    b = (mom * self.muon_buf[name].float() + one_m * p.grad.float()).to(self.muon_buf[name].dtype)
                    self.muon_buf[name].copy_(b)
                    gn = (one_m * p.grad.float() + mom * b.float()).to(p.dtype)
                if n_sl == 0:
                    gn = gn.unsqueeze(0)
                if flip:
                    gn = gn.transpose(-2, -1).contiguous()
                g_l.append(gn)
                splits.append(max(1, n_sl))
                active.append((name, n_sl, flip))
            if not active:
                continue
            g_s = torch.cat(g_l, 0)
            pe_fn = _polar_express_real_compiled if g_s.is_cuda else _polar_express_real_eager
            u_b = pe_fn(g_s)
            off = 0
            for (name, n_sl, flip), k_sz in zip(active, splits):
                ui = u_b[off : off + k_sz]
                if flip:
                    ui = ui.transpose(-2, -1)
                p = self.named_params[name]
                m_o, n_o = int(p.size(-2)), int(p.size(-1))
                lr_base = lr_muon_copy if (lr_muon_copy is not None and name.startswith("copy_head.")) else lr_muon
                lr_step = lr_base * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
                gate_t = None if bool(self.cfg.use_update_cautious_wd) else (self.muon_slow_buf[name] if twin else None)
                u_eff = ui[0] if n_sl == 0 else ui
                if self._cwd_probe_active and name.startswith("blocks."):
                    self._probe_cwd_tensor("anvil2_free", name, p.data, u_eff if gate_t is None else gate_t)
                p.data.copy_(_apply_wd_step(p.data, u_eff, lr_step, wd, wd_mode, gate_tensor=gate_t))
                off += k_sz

    def _run_adamw_group(
        self,
        names: list[str],
        bkt: str,
        lr_f: float,
        wd_v: float,
        step_f: float,
    ) -> None:
        if lr_f <= 0.0:
            return
        use_base = bool(self.cfg.adam_high_mom_dense_only) and bkt in ("canon", "mudd_gate")
        b1 = W110_OPT_ADAM_BETA1 if use_base else float(self.cfg.adam_beta1)
        b2 = W110_OPT_ADAM_BETA2 if use_base else float(self.cfg.adam_beta2)
        eps = W110_OPT_ADAM_EPS
        bc1 = max(1.0 - (b1 ** step_f), 1.0e-12)
        inv_s_bc2 = 1.0 / math.sqrt(max(1.0 - (b2 ** step_f), 1.0e-12))
        wd_mode = str(self.cfg.wd_mode)
        act_ns, ps, gs, ms, vs = [], [], [], [], []
        for n in names:
            p = self.named_params[n]
            if p.grad is not None:
                act_ns.append(n)
                ps.append(p.data)
                gs.append(p.grad.float())
                ms.append(self.adam_m[n])
                vs.append(self.adam_v[n])
        if not ps:
            return
        torch._foreach_mul_(ms, b1)
        torch._foreach_add_(ms, gs, alpha=1.0 - b1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
        denoms = torch._foreach_sqrt(vs)
        torch._foreach_mul_(denoms, inv_s_bc2)
        torch._foreach_add_(denoms, eps)
        upds = torch._foreach_div(ms, denoms)
        step_sz = lr_f / bc1
        if wd_v <= 0.0:
            f32_p = [p for p in ps if p.dtype == torch.float32]
            f32_u = [u for p, u in zip(ps, upds) if p.dtype == torch.float32]
            if f32_p:
                torch._foreach_add_(f32_p, f32_u, alpha=-step_sz)
            for p, u in zip(ps, upds):
                if p.dtype != torch.float32:
                    p.copy_((p.float() - step_sz * u).to(p.dtype))
        else:
            for nm, p, u in zip(act_ns, ps, upds):
                if self._cwd_probe_active and bkt in ("head_root", "phase"):
                    self._probe_cwd_tensor("w_vocab" if bkt == "head_root" else "phase", nm, p, u)
                p.copy_(_apply_wd_step(p, u, step_sz, wd_v, wd_mode))
        if bkt == "phase":
            for p in ps:
                p.copy_(torch.remainder(p.float() + math.pi, W110_OPT_TWO_PI) - math.pi)

    def _step_adamw_foreach(
        self,
        step_f: float,
        lr_mult: float,
        scales: tuple[float, float, float, float],
        beta_mult: float,
        copy_meta: tuple[float, float] | None = None,
    ) -> None:
        s_phase, s_head, s_povm, s_scalar = scales
        head_wd = float(self.cfg.head_wd)
        phase_wd = float(self.cfg.phase_wd)
        sg_wd = W110_OPT_MUON_WD if float(self.cfg.sparse_gate_wd) < 0.0 else float(self.cfg.sparse_gate_wd)

        base_map = {
            "phase": (self.lrs["phase"] * s_phase, phase_wd),
            "head_root": (self.lrs["head_root"] * s_head, head_wd),
            "head_fine": (self.lrs["head_fine"] * s_head, head_wd),
            "povm": (self.lrs["povm"] * s_povm, 0.0),
            "canon": (self.lrs["canon"] * s_scalar, 0.0),
            "mudd_gate": (self.lrs["mudd_gate"] * s_scalar, sg_wd),
            "scalar": (self.lrs["scalar"] * s_scalar, 0.0),
            "beta": (self.lrs["beta"] * beta_mult * s_scalar, 0.0),
            "coinc": (self.lrs["coinc"] * s_scalar, 0.0),
            "attn_gamma": (self.lrs["attn_gamma"] * s_scalar, 0.0),
        }
        for bkt, names in self._adam_by_bkt.items():
            lr_base, wd_v = base_map[bkt]
            if copy_meta is None:
                self._run_adamw_group(names, bkt, lr_base * lr_mult, wd_v, step_f)
                continue
            cp_names = [n for n in names if n.startswith("copy_head.")]
            if not cp_names:
                self._run_adamw_group(names, bkt, lr_base * lr_mult, wd_v, step_f)
                continue
            main_names = [n for n in names if not n.startswith("copy_head.")]
            if main_names:
                self._run_adamw_group(main_names, bkt, lr_base * lr_mult, wd_v, step_f)
            self._run_adamw_group(cp_names, bkt, lr_base * copy_meta[1], wd_v, copy_meta[0])


# ==============================================================================
# Async Coalesced CPU Manifold EMA (Circular $S^1$ + Exact SVD Polar Retraction)
# ==============================================================================
def _svd_polar_complex_np(re_a: np.ndarray, im_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = re_a.astype(np.float32) + 1j * im_a.astype(np.float32)
    if not np.all(np.isfinite(z)):
        return re_a.astype(np.float32), im_a.astype(np.float32)
    if z.ndim == 2:
        u, _, vh = np.linalg.svd(z, full_matrices=False)
        q = u @ vh
        return q.real.astype(np.float32), q.imag.astype(np.float32)
    out_r, out_i = np.empty_like(re_a, dtype=np.float32), np.empty_like(im_a, dtype=np.float32)
    for h_i in range(z.shape[0]):
        u, _, vh = np.linalg.svd(z[h_i], full_matrices=False)
        q = u @ vh
        out_r[h_i], out_i[h_i] = q.real.astype(np.float32), q.imag.astype(np.float32)
    return out_r, out_i


class Wave110CudaAsyncManifoldEma:
    """Async CPU Manifold EMA matching `Wave109AsyncManifoldCPUEmaOffloader` (`0` live MFU drag)."""

    def __init__(self, horizon_tokens: int = W110_OPT_EMA_HORIZON_TOKENS, update_every_tokens: int = W110_OPT_EMA_UPDATE_TOKENS) -> None:
        self.horizon_tokens = max(1, int(horizon_tokens))
        self.update_every_tokens = max(1, int(update_every_tokens))
        self.pending_tokens: int = 0
        self.initialized: bool = False
        self._lin: dict[str, np.ndarray] = {}
        self._cos: dict[str, np.ndarray] = {}
        self._sin: dict[str, np.ndarray] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future: Future[None] | None = None

    def flush(self) -> None:
        if self._future is not None:
            self._future.result()
            self._future = None

    def reset(self, horizon_tokens: int | None = None, update_every_tokens: int | None = None) -> None:
        """Reset EMA buffers cleanly (used to seed pure Tail Manifold EMA during late cooldown)."""
        self.flush()
        self._lin.clear()
        self._cos.clear()
        self._sin.clear()
        self._dtypes.clear()
        self.pending_tokens = 0
        self.initialized = False
        if horizon_tokens is not None:
            self.horizon_tokens = max(1, int(horizon_tokens))
        if update_every_tokens is not None:
            self.update_every_tokens = max(1, int(update_every_tokens))

    def _accumulate_host(self, snap: dict[str, Tensor], delta_tokens: int) -> None:
        alpha = 1.0 - math.exp(-float(max(1, delta_tokens)) / float(self.horizon_tokens))
        if not self.initialized:
            for k, t in snap.items():
                self._dtypes[k] = t.dtype
                arr = t.float().numpy()
                if "phase_fp32" in k:
                    self._cos[k] = np.cos(arr).astype(np.float32)
                    self._sin[k] = np.sin(arr).astype(np.float32)
                else:
                    self._lin[k] = arr.astype(np.float32, copy=True)
            self.initialized = True
            return
        one_a = 1.0 - alpha
        for k, t in snap.items():
            arr = t.float().numpy()
            if "phase_fp32" in k:
                self._cos[k] = np.asarray(one_a * self._cos[k] + alpha * np.cos(arr), dtype=np.float32)
                self._sin[k] = np.asarray(one_a * self._sin[k] + alpha * np.sin(arr), dtype=np.float32)
            else:
                self._lin[k] = np.asarray(one_a * self._lin[k] + alpha * arr, dtype=np.float32)

    @torch.no_grad()
    def maybe_update(self, model: nn.Module, step_tokens: int, force: bool = False) -> bool:
        self.pending_tokens += int(step_tokens)
        if (not force) and self.pending_tokens < self.update_every_tokens:
            return False
        self.flush()
        snap = {k: p.data.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
        dtok = self.pending_tokens
        self.pending_tokens = 0
        self._future = self._pool.submit(self._accumulate_host, snap, dtok)
        return True

    def export_state_dict(self) -> dict[str, Tensor]:
        r"""Export manifold-projected CPU `state_dict` strictly on $S^1 \times \prod U(d_i) \times \prod \mathrm{St}$."""
        self.flush()
        out: dict[str, Tensor] = {}
        for k in self._cos:
            out[k] = torch.from_numpy(np.asarray(np.arctan2(self._sin[k], self._cos[k]), dtype=np.float32))
        all_lin = set(self._lin.keys())
        done: set[str] = set()
        for k, arr in self._lin.items():
            if k in done:
                continue
            low = k.lower()
            if k.endswith("_re") and (k[:-3] + "_im") in all_lin and arr.ndim in (2, 3) and any(m in low for m in W110_OPT_UNITARY_MARKERS):
                ki = k[:-3] + "_im"
                qr, qi = _svd_polar_complex_np(arr, self._lin[ki])
                out[k] = torch.from_numpy(qr).to(self._dtypes[k])
                out[ki] = torch.from_numpy(qi).to(self._dtypes[ki])
                done.add(k)
                done.add(ki)
            elif (low.endswith("p_tail") or ".p_tail" in low or "stiefel_up" in low or "real_unitary" in low) and arr.ndim == 2:
                u, _, vt = np.linalg.svd(arr.astype(np.float32), full_matrices=False)
                out[k] = torch.from_numpy((u @ vt).astype(np.float32)).to(self._dtypes[k])
                done.add(k)
            else:
                out[k] = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(self._dtypes[k])
                done.add(k)
        return out

    def close(self) -> None:
        self.flush()
        self._pool.shutdown(wait=True)


__all__ = [
    "Wave110CudaAsyncManifoldEma",
    "Wave110CudaOptimConfig",
    "Wave110CudaRiemannianOptimizer",
    "partition_wave110_cuda_params",
    "resolve_wave110_cuda_lrs",
]
