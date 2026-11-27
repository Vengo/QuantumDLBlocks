"""Parameter Partitioning, $S^1$-Safe Multi-Horizon EMA, & Unitary Error Helpers (`Wave 91` / `Batch 8`).

When to Use This Building Block:
- Extracted from `qubit_ensemble_runner.py` (Rule 1 & Rule 4 of `docs/SCRIPT_BEST_PRACTICES.md`) to
  keep every module `<= 990` SLOC while providing:
  1. `partition_qubit_ensemble_parameters`: 100%-coverage role-based parameter partitioner
     including `ContinuousBottleneckVEGenerator` (`muon_real_stiefel`), `ContinuousBottleneckVEBank`
     (`adamw_ve_embeds`), `CausalBigramKetSmear`, `xsa_alpha`, and `bridge_theta_raw` (`adamw_scalar_gates`).
  2. `QubitEnsembleTailEMA` + `compute_token_invariant_ema_rate`: $S^1$-safe circular + Frobenius EMA
     supporting both late-tail slow EMA (`start_frac=0.75`) and token-invariant `fast_ema_tau_tokens`
     (`409,600` tokens).
  3. `count_qubit_ensemble_active_params` & `compute_qubit_ensemble_unitary_errors` (with
     rectangular Stiefel support for `ContinuousBottleneckVEGenerator`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Iterator

import torch
from torch import Tensor, nn

from ..layers.axis2_householder_entangler import Axis2HouseholderEntangler
from ..layers.packed_complex_register_density_attn import ComplexLinear
from ..layers.qubit_channel_and_copy import RationalGatedChannelMLP
from ..layers.qubit_h3_upgrades import (
    H3_QUENCH_MIN_H_SCALE,
    EMAMode,
    compute_h3_quench_h_scale,
    compute_quenched_ema_rate,
    lerp_u1_aligned_complex_rays_,
)
from ..layers.qubit_phase_lift import (
    Int8EquatorialPhaseTable,
    QubitEnsembleReadout,
    _GroupedCoincidenceReadoutStrategy,
    _ParsevalProtoReadoutStrategy,
)
from ..layers.qubit_tebd_brickwork import TEBDBrickworkLayer
from ..layers.qubit_unconstrained_ops import Psi0HighwayGate, SplitRealUnconstrainedLinear
from ..layers.qubit_ve_and_smear import CausalBigramKetSmear, ContinuousBottleneckVEGenerator
from ..optim.tail_ema import TailWeightAverager
from .active_compute_and_eval_normalizer import ActiveComputeBreakdown

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md §3.5 (Wave 91 Batch 8 / H3)
# ==============================================================================
DEFAULT_QE_TAIL_EMA_START_FRAC: float = 0.75
DEFAULT_QE_TAIL_EMA_RATE: float = 4.0 / 53.0
DEFAULT_QE_TAIL_EMA_BLEND_ALPHA: float = 0.65
DEFAULT_FAST_EMA_BLEND_ALPHA: float = 1.0
MIN_EMA_RATE: float = 1.0e-5


@dataclass(frozen=True)
class QubitEnsembleParameterPartition:
    """Explicit 100%-coverage role-based parameter partition for `QubitEnsembleEntangledGPT`."""

    trunk_complex_pairs: list[nn.Parameter]
    io_complex_pairs: list[nn.Parameter]
    muon_real_stiefel: list[nn.Parameter]
    adamw_s1_phases: list[nn.Parameter]
    adamw_vocab_and_proto: list[nn.Parameter]
    adamw_unigram: list[nn.Parameter]
    adamw_rays: list[nn.Parameter]
    adamw_cayley_and_angles: list[nn.Parameter]
    adamw_scalar_gates: list[nn.Parameter]
    adamw_ve_embeds: list[nn.Parameter]
    phase_tables: list[Int8EquatorialPhaseTable]
    assigned_param_ids: set[int]
    muon_real_euclidean: list[nn.Parameter] = field(default_factory=list)


def _add_param(target: list[nn.Parameter], param: nn.Parameter | None, assigned: set[int]) -> None:
    if param is not None and param.requires_grad and id(param) not in assigned:
        target.append(param)
        assigned.add(id(param))


def _add_pair(target: list[nn.Parameter], p_re: nn.Parameter | None, p_im: nn.Parameter | None, assigned: set[int]) -> None:
    if p_re is None or p_im is None:
        return
    if p_re.requires_grad and p_im.requires_grad:
        if id(p_re) not in assigned and id(p_im) not in assigned:
            target.extend([p_re, p_im])
            assigned.update((id(p_re), id(p_im)))
    else:
        _add_param(target, p_re, assigned)
        _add_param(target, p_im, assigned)


def partition_qubit_ensemble_parameters(
    model: nn.Module,
    coincidence_gate_stiefel: bool = False,
) -> QubitEnsembleParameterPartition:
    """Deterministically partition 100% of trainable parameters by mathematical role (`<= 8` args)."""
    trunk_cx, io_cx, real_st, real_euclid, s1_ph, vocab_p, uni_p, rays_p, cay_p, gate_p, ve_p = ([] for _ in range(11))
    phase_tables: list[Int8EquatorialPhaseTable] = []
    assigned: set[int] = set()

    for mod_name, mod in model.named_modules():
        low_m = mod_name.lower()
        if isinstance(mod, Int8EquatorialPhaseTable):
            phase_tables.append(mod)
            _add_param(s1_ph, mod.phase_fp32, assigned)
        elif isinstance(mod, ComplexLinear):
            is_io = any(tok in low_m for tok in ("read_in", "stiefel_lift", "ve_", "ve_banks", "ve_lifts"))
            _add_pair(io_cx if is_io else trunk_cx, mod.weight_re, mod.weight_im, assigned)
        elif isinstance(mod, ContinuousBottleneckVEGenerator):
            _add_param(real_st, mod.weight, assigned)
        elif isinstance(mod, CausalBigramKetSmear):
            _add_param(gate_p, mod.alpha_raw, assigned)
        elif isinstance(mod, SplitRealUnconstrainedLinear):
            _add_param(real_euclid, mod.weight, assigned)
        elif isinstance(mod, Psi0HighwayGate):
            _add_param(gate_p, mod.theta_x0, assigned)
        elif isinstance(mod, RationalGatedChannelMLP):
            _add_param(real_euclid, mod.w_val.weight, assigned)
            _add_param(real_euclid, mod.w_gate.weight, assigned)
            _add_param(real_euclid, mod.w_up.weight, assigned)
            _add_param(gate_p, mod.schur_scale, assigned)
        elif isinstance(mod, TEBDBrickworkLayer):
            if getattr(mod, "unitary_mode", "cayley") == "stiefel" and hasattr(mod, "u_l_re"):
                _add_pair(trunk_cx, mod.u_l_re, mod.u_l_im, assigned)
                _add_pair(trunk_cx, mod.u_r_re, mod.u_r_im, assigned)
            for attr in ("cayley_l_re", "cayley_l_im", "cayley_r_re", "cayley_r_im", "phi_diag", "pswap_angles"):
                _add_param(cay_p, getattr(mod, attr, None), assigned)
        elif isinstance(mod, Axis2HouseholderEntangler):
            _add_param(cay_p, getattr(mod, "theta_head", None), assigned)
        elif isinstance(mod, QubitEnsembleReadout):
            _add_param(rays_p, mod.rays_re, assigned)
            _add_param(rays_p, mod.rays_im, assigned)
            _add_param(uni_p, mod.unigram_bias, assigned)
            _add_param(gate_p, mod.unigram_scale, assigned)
            if getattr(mod, "copy_gate", None) is not None:
                _add_param(gate_p, mod.copy_gate.copy_gate_proj.weight, assigned)
                _add_param(gate_p, mod.copy_gate.copy_gate_proj.bias, assigned)
            strat = mod.strategy
            if isinstance(strat, _ParsevalProtoReadoutStrategy):
                _add_param(real_st, strat.codebook, assigned)
                coinc_target = real_st if coincidence_gate_stiefel else real_euclid
                _add_param(coinc_target, getattr(strat, "coincidence_gate", None), assigned)
                if strat.tie_proj is not None:
                    _add_param(real_st, strat.tie_proj.weight, assigned)
                _add_param(vocab_p, strat.w_vocab, assigned)
                _add_param(vocab_p, strat.prototypes, assigned)
                _add_param(gate_p, strat.proto_alpha_raw, assigned)
                _add_param(gate_p, strat.log_tau, assigned)
                _add_param(gate_p, strat.log_gain, assigned)
                _add_param(gate_p, getattr(strat, "tie_gate_raw", None), assigned)
            elif isinstance(strat, _GroupedCoincidenceReadoutStrategy):
                _add_param(real_st, strat.group_codebook, assigned)
                _add_param(vocab_p, strat.w_vocab, assigned)
                _add_param(vocab_p, strat.povm_theta, assigned)
        elif type(mod).__name__ == "SU2QuantumKetBridge" or "unet_bridge" in low_m or "gate_proj" in low_m:
            for p in mod.parameters():
                _add_param(gate_p, p, assigned)
        elif isinstance(mod, (nn.Embedding, nn.EmbeddingBag)):
            for p in mod.parameters(recurse=False):
                _add_param(ve_p, p, assigned)

    for p_name, p in model.named_parameters():
        if not p.requires_grad or id(p) in assigned:
            continue
        low = p_name.lower()
        if "phase_fp32" in low:
            _add_param(s1_ph, p, assigned)
        elif any(tok in low for tok in ("rays_re", "rays_im")):
            _add_param(rays_p, p, assigned)
        elif "unigram_bias" in low:
            _add_param(uni_p, p, assigned)
        elif any(tok in low for tok in ("w_vocab", "prototypes", "povm_theta")):
            _add_param(vocab_p, p, assigned)
        elif any(tok in low for tok in ("cayley_", "phi_diag", "pswap_angles", "theta_head")):
            _add_param(cay_p, p, assigned)
        else:
            _add_param(gate_p, p, assigned)

    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if assigned != trainable_ids:
        raise RuntimeError(f"Parameter partition mismatch: missing={len(trainable_ids - assigned)}, extra={len(assigned - trainable_ids)}")

    return QubitEnsembleParameterPartition(
        trunk_complex_pairs=trunk_cx, io_complex_pairs=io_cx, muon_real_stiefel=real_st,
        adamw_s1_phases=s1_ph, adamw_vocab_and_proto=vocab_p, adamw_unigram=uni_p,
        adamw_rays=rays_p, adamw_cayley_and_angles=cay_p, adamw_scalar_gates=gate_p,
        adamw_ve_embeds=ve_p, phase_tables=phase_tables, assigned_param_ids=assigned,
        muon_real_euclidean=real_euclid,
    )


@torch.no_grad()
def wrap_all_phase_tables_(model: nn.Module) -> int:
    """Wrap all `Int8EquatorialPhaseTable.phase_fp32` tensors onto `[-pi, pi)` after `adam_opt.step()`."""
    wrapped = 0
    for mod in model.modules():
        if isinstance(mod, Int8EquatorialPhaseTable):
            mod.wrap_phases_()
            wrapped += 1
    if wrapped == 0 and hasattr(model, "wrap_phases_"):
        model.wrap_phases_()
        wrapped = 1
    return wrapped


class _NonPhaseTailWeightAverager(TailWeightAverager):
    """`TailWeightAverager` subclass excluding `phase_fp32` / rays and vectorizing EMA updates."""

    def __init__(self, model: nn.Module, phase_param_ids: set[int], **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self._phase_param_ids = set(phase_param_ids)
        self._cached_params: list[tuple[str, nn.Parameter]] | None = None
        self._cpu_shadow_flat: Tensor | None = None
        self._cpu_stage_flat: Tensor | None = None
        self._cuda_pair_cache: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] | None = None

    def _named_trainable_params(self, model: nn.Module | None = None) -> list[tuple[str, nn.Parameter]]:
        if model is None and self._cached_params is not None:
            return self._cached_params
        out = [(n, p) for n, p in super()._named_trainable_params(model=model) if id(p) not in self._phase_param_ids]
        if model is None:
            self._cached_params = out
        return out

    def _init_vectorized_buffers(self, params: list[tuple[str, nn.Parameter]]) -> None:
        t_dev = self.shadow_device if self.shadow_device is not None else params[0][1].device
        if t_dev.type == "cpu" and params[0][1].is_cuda and all(p.is_cuda for _, p in params):
            flat_gpu = torch.cat([p.detach().float().reshape(-1) for _, p in params])
            self._cpu_shadow_flat = flat_gpu.to(device="cpu", dtype=torch.float32).clone()
            self._cpu_stage_flat = torch.empty_like(self._cpu_shadow_flat, pin_memory=True)
            offset = 0
            for name, param in params:
                n = param.numel()
                self.shadow[name] = self._cpu_shadow_flat[offset : offset + n].view(param.shape)
                offset += n
            return
        sh_f32, lv_f32, sh_oth, lv_oth = [], [], [], []
        for name, param in params:
            dst = self.shadow_device if self.shadow_device is not None else param.device
            sh = param.detach().to(device=dst, dtype=torch.float32).clone()
            self.shadow[name] = sh
            if param.device == dst and param.dtype == torch.float32:
                sh_f32.append(sh)
                lv_f32.append(param.detach())
            elif param.device == dst:
                sh_oth.append(sh)
                lv_oth.append(param.detach())
        if len(sh_f32) + len(sh_oth) == len(params):
            self._cuda_pair_cache = (sh_f32, lv_f32, sh_oth, lv_oth)

    @torch.no_grad()
    def update(self, step: int, total_steps: int = 0) -> bool:
        """Update EMA shadows via flat pinned DMA (`CPU`) or `torch._foreach_lerp_` (`CUDA`)."""
        s, tot = int(step), int(total_steps)
        min_step = self.start_step_override if self.start_step_override is not None else int(self.start_frac * max(0, tot))
        if s < min_step or ((s % self.update_every != 0) and (tot <= 0 or s != tot)):
            return False
        params = self._named_trainable_params()
        if not self.is_seeded:
            if params:
                self._init_vectorized_buffers(params)
            self.num_updates = 1
            return True
        if self._cpu_shadow_flat is not None and self._cpu_stage_flat is not None and len(params) == len(self.shadow):
            flat_gpu = torch.cat([p.detach().float().reshape(-1) for _, p in params])
            self._cpu_stage_flat.copy_(flat_gpu, non_blocking=False)
            self._cpu_shadow_flat.lerp_(self._cpu_stage_flat, self.ema_rate)
            self.num_updates += 1
            return True
        if self._cuda_pair_cache is not None and len(params) == len(self.shadow):
            sh_f32, lv_f32, sh_oth, lv_oth = self._cuda_pair_cache
            if sh_f32:
                torch._foreach_lerp_(sh_f32, lv_f32, self.ema_rate)
            if sh_oth:
                torch._foreach_lerp_(sh_oth, [p.float() for p in lv_oth], self.ema_rate)
            self.num_updates += 1
            return True
        return super().update(step, total_steps=total_steps)


class QubitEnsembleTailEMA:
    """Optional $S^1$-safe EMA tracker (`legacy` or `U(1)` ray-phase-aligned `ray_quench` mode)."""

    def __init__(
        self,
        model: nn.Module,
        phase_tables: list[Int8EquatorialPhaseTable],
        start_frac: float = DEFAULT_QE_TAIL_EMA_START_FRAC,
        ema_rate: float = DEFAULT_QE_TAIL_EMA_RATE,
        blend_alpha: float = DEFAULT_QE_TAIL_EMA_BLEND_ALPHA,
        shadow_device: str | torch.device = "cpu",
        ema_mode: EMAMode = "legacy",
        cooldown_fraction: float = 0.35,
    ) -> None:
        self.model, self.phase_tables = model, list(phase_tables)
        self.start_frac, self.ema_rate, self.blend_alpha = float(start_frac), float(ema_rate), float(blend_alpha)
        self.shadow_device = torch.device(shadow_device)
        self.ema_mode: EMAMode = ema_mode
        self.cooldown_fraction = float(cooldown_fraction)
        self.cooldown_h_scale: float = H3_QUENCH_MIN_H_SCALE if ema_mode == "ray_quench" else 1.0
        excluded_ids = {id(tbl.phase_fp32) for tbl in self.phase_tables}
        self.ray_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        if self.ema_mode == "ray_quench":
            for mod in model.modules():
                if isinstance(mod, QubitEnsembleReadout) and mod.rays_re.requires_grad and mod.rays_im.requires_grad:
                    self.ray_pairs.append((mod.rays_re, mod.rays_im))
                    excluded_ids.update((id(mod.rays_re), id(mod.rays_im)))
        self.linear_ema = _NonPhaseTailWeightAverager(
            model=model, phase_param_ids=excluded_ids, start_frac=self.start_frac,
            ema_rate=self.ema_rate, blend_alpha=self.blend_alpha, shadow_device=self.shadow_device,
        )
        self.cos_shadow: dict[int, Tensor] = {}
        self.sin_shadow: dict[int, Tensor] = {}
        self.ray_shadows: dict[int, tuple[Tensor, Tensor]] = {}

    def set_cooldown_h_scale(self, min_h_scale: float | None) -> "QubitEnsembleTailEMA":
        """Configure WSD cooldown horizon contraction `h_scale` (`1.0 -> min_h_scale`)."""
        if min_h_scale is not None:
            self.cooldown_h_scale = max(0.05, min(1.0, float(min_h_scale)))
        return self

    @property
    def is_seeded(self) -> bool:
        return self.linear_ema.is_seeded or len(self.cos_shadow) > 0 or len(self.ray_shadows) > 0

    @torch.no_grad()
    def update(self, step: int, total_steps: int = 0) -> bool:
        """Update linear/Stiefel EMA, $S^1$ phase shadows, and optional `U(1)` ray-quench shadows."""
        eff_rate = self.ema_rate
        if int(total_steps) > 0 and self.cooldown_h_scale < 1.0:
            h_scale = compute_h3_quench_h_scale(step, total_steps, self.cooldown_fraction, self.cooldown_h_scale)
            eff_rate = compute_quenched_ema_rate(self.ema_rate, h_scale)
            self.linear_ema.ema_rate = eff_rate

        did_lin = self.linear_ema.update(step, total_steps=total_steps)
        if int(step) < int(self.start_frac * max(0, int(total_steps))):
            return did_lin
        for tbl in self.phase_tables:
            p = tbl.phase_fp32
            if not p.requires_grad:
                continue
            pf = p.detach().to(device=self.shadow_device, dtype=torch.float32)
            c_cur, s_cur, pid = torch.cos(pf), torch.sin(pf), id(p)
            if pid not in self.cos_shadow:
                self.cos_shadow[pid], self.sin_shadow[pid] = c_cur.clone(), s_cur.clone()
            else:
                self.cos_shadow[pid].lerp_(c_cur, eff_rate)
                self.sin_shadow[pid].lerp_(s_cur, eff_rate)

        for r_re, r_im in self.ray_pairs:
            pid = id(r_re)
            hr = r_re.detach().to(device=self.shadow_device, dtype=torch.float32)
            hi = r_im.detach().to(device=self.shadow_device, dtype=torch.float32)
            if pid not in self.ray_shadows:
                self.ray_shadows[pid] = (hr.clone(), hi.clone())
            else:
                sr, si = self.ray_shadows[pid]
                lerp_u1_aligned_complex_rays_(sr, si, hr, hi, eff_rate)
        return True

    @contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Temporarily swap model parameters with EMA blend (circular `atan2` on $S^1$ + `U(1)` ray alignment)."""
        if not self.is_seeded:
            yield
            return
        orig_phases: dict[int, Tensor] = {}
        orig_rays: dict[int, tuple[Tensor, Tensor]] = {}
        alpha = self.blend_alpha
        with torch.no_grad():
            for tbl in self.phase_tables:
                p, pid = tbl.phase_fp32, id(tbl.phase_fp32)
                if pid not in self.cos_shadow:
                    continue
                orig_phases[pid] = p.data.detach().to(device=self.shadow_device).clone()
                p_cur = p.data.detach().float()
                c_ema = self.cos_shadow[pid].to(device=p_cur.device, dtype=torch.float32)
                s_ema = self.sin_shadow[pid].to(device=p_cur.device, dtype=torch.float32)
                p.data.copy_(torch.atan2((1.0 - alpha) * torch.sin(p_cur) + alpha * s_ema, (1.0 - alpha) * torch.cos(p_cur) + alpha * c_ema).to(p.dtype))
                tbl.wrap_phases_()
            for r_re, r_im in self.ray_pairs:
                pid = id(r_re)
                if pid not in self.ray_shadows:
                    continue
                orig_rays[pid] = (
                    r_re.data.detach().to(device=self.shadow_device).clone(),
                    r_im.data.detach().to(device=self.shadow_device).clone(),
                )
                sr = self.ray_shadows[pid][0].to(device=r_re.device, dtype=torch.float32).clone()
                si = self.ray_shadows[pid][1].to(device=r_im.device, dtype=torch.float32).clone()
                if alpha < 1.0:
                    lerp_u1_aligned_complex_rays_(sr, si, r_re.data.detach().float(), r_im.data.detach().float(), 1.0 - alpha)
                r_re.data.copy_(sr.to(r_re.dtype))
                r_im.data.copy_(si.to(r_im.dtype))
        try:
            with self.linear_ema.average_parameters(self.model):
                yield
        finally:
            with torch.no_grad():
                for tbl in self.phase_tables:
                    if id(tbl.phase_fp32) in orig_phases:
                        tbl.phase_fp32.data.copy_(orig_phases[id(tbl.phase_fp32)].to(tbl.phase_fp32.device))
                for r_re, r_im in self.ray_pairs:
                    if id(r_re) in orig_rays:
                        r_re.data.copy_(orig_rays[id(r_re)][0].to(r_re.device))
                        r_im.data.copy_(orig_rays[id(r_re)][1].to(r_im.device))


def compute_token_invariant_ema_rate(batch_tokens: int, tau_tokens: float) -> float:
    """Compute token-volume invariant EMA rate `1 - exp(-batch_tokens / tau_tokens)`."""
    ratio = float(max(1, int(batch_tokens))) / max(1.0, float(tau_tokens))
    return float(max(MIN_EMA_RATE, min(1.0, -math.expm1(-ratio))))


def count_qubit_ensemble_active_params(model: nn.Module) -> ActiveComputeBreakdown:
    """Count active dense GEMM parameters while classifying `phase_fp32` / `Embedding` tables as sparse lookups."""
    sparse_ids: set[int] = set()
    readout_dense_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, Int8EquatorialPhaseTable):
            sparse_ids.add(id(mod.phase_fp32))
        elif isinstance(mod, (nn.Embedding, nn.EmbeddingBag)):
            sparse_ids.update(id(p) for p in mod.parameters(recurse=False))
        elif isinstance(mod, QubitEnsembleReadout):
            sparse_ids.add(id(mod.unigram_bias))
            if getattr(mod.strategy, "povm_theta", None) is not None:
                sparse_ids.add(id(mod.strategy.povm_theta))
            if hasattr(mod.strategy, "w_vocab"):
                readout_dense_ids.add(id(mod.strategy.w_vocab))

    seen: set[int] = set()
    total = sparse = active = lm_head = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = int(p.numel())
        total += n
        if pid in sparse_ids:
            sparse += n
        else:
            active += n
            if pid in readout_dense_ids:
                lm_head += n
    return ActiveComputeBreakdown(total, active, sparse, max(0, active - lm_head), lm_head)


def _complex_orth_rel_err(wr_t: Tensor, wi_t: Tensor) -> float:
    """Compute worst-case `||U^H U - I||_F / sqrt(d)` across 2D or 3D split `(re, im)` tensors."""
    wr, wi = wr_t.float(), wi_t.float()
    rows, cols = wr.size(-2), wr.size(-1)
    if rows >= cols:
        gr = torch.matmul(wr.transpose(-1, -2), wr) + torch.matmul(wi.transpose(-1, -2), wi)
        gi = torch.matmul(wr.transpose(-1, -2), wi) - torch.matmul(wi.transpose(-1, -2), wr)
        d = cols
    else:
        gr = torch.matmul(wr, wr.transpose(-1, -2)) + torch.matmul(wi, wi.transpose(-1, -2))
        gi = torch.matmul(wi, wr.transpose(-1, -2)) - torch.matmul(wr, wi.transpose(-1, -2))
        d = rows
    eye = torch.eye(d, device=gr.device, dtype=torch.float32)
    return float(torch.sqrt((gr - eye).square().sum(dim=(-2, -1)) + gi.square().sum(dim=(-2, -1))).max().item() / math.sqrt(float(d)))


def _real_orth_rel_err(mat: Tensor) -> float:
    """Compute relative Frobenius Stiefel defect for tall/square/wide 2D real matrices."""
    mf = mat.float()
    rows, cols = mf.size(0), mf.size(1)
    if rows >= cols:
        gram = mf.t() @ mf
        d = cols
    else:
        gram = mf @ mf.t()
        d = rows
    eye = torch.eye(d, device=mf.device, dtype=torch.float32)
    return float(torch.linalg.norm(gram - eye).item() / math.sqrt(float(d)))


@torch.no_grad()
def compute_qubit_ensemble_unitary_errors(model: nn.Module) -> float:
    """Compute worst-case relative Frobenius Stiefel/unitary defect across complex & real operators."""
    max_err = 0.0
    for mod in model.modules():
        if isinstance(mod, ComplexLinear):
            max_err = max(max_err, _complex_orth_rel_err(mod.weight_re, mod.weight_im))
        elif isinstance(mod, ContinuousBottleneckVEGenerator):
            max_err = max(max_err, _real_orth_rel_err(mod.weight))
        elif isinstance(mod, TEBDBrickworkLayer) and getattr(mod, "unitary_mode", "cayley") == "stiefel" and hasattr(mod, "u_l_re"):
            max_err = max(max_err, _complex_orth_rel_err(mod.u_l_re, mod.u_l_im), _complex_orth_rel_err(mod.u_r_re, mod.u_r_im))
        elif isinstance(mod, QubitEnsembleReadout):
            strat = mod.strategy
            for mat in (getattr(strat, "codebook", None), getattr(getattr(strat, "tie_proj", None), "weight", None)):
                if mat is not None:
                    max_err = max(max_err, _real_orth_rel_err(mat))
    return round(max_err, 6)


__all__ = [
    "DEFAULT_FAST_EMA_BLEND_ALPHA",
    "DEFAULT_QE_TAIL_EMA_BLEND_ALPHA",
    "DEFAULT_QE_TAIL_EMA_RATE",
    "DEFAULT_QE_TAIL_EMA_START_FRAC",
    "QubitEnsembleParameterPartition",
    "QubitEnsembleTailEMA",
    "_complex_orth_rel_err",
    "compute_qubit_ensemble_unitary_errors",
    "compute_token_invariant_ema_rate",
    "count_qubit_ensemble_active_params",
    "partition_qubit_ensemble_parameters",
    "wrap_all_phase_tables_",
]
