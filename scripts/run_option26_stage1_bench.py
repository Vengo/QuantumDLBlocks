#!/usr/bin/env python3
"""Stage 1 Gate, Invariants, RTX 3090 MFU & Phase B Component Profiler for Option 2.6.

When to Use This Script:
- **Phase A (Unmodified Compiled Model)**: Verify `||Psi_t||_F == 1.0` (`< 1e-3`), Layer-0 purity,
  zero `NaN`/`Inf` gradients/losses, `0` skipped optimizer steps, steady-state `tok/s` (`>= 20k`
  target), peak VRAM (`GB` & `GiB`, checking `<= 18.0 GiB`), and RTX 3090 BF16 MFU (`71.0` TF)
  at `L=6, D=512, B=8, T=2048` with `use_grad_checkpoint=False` default.
- **Phase B (Event-Bracketed Component Profiler)**: Uses `_CudaEventBracketFn` (`0` saved tensors)
  around compiled per-block `get_profile_components()` (`highway_pre_1`, `mixer`, `highway_post_1`,
  `highway_pre_2`, `mlp`, `highway_post_2`), `embed`, `readout`, and `optimizer` with zero intra-step
  `.synchronize()` to log per-component fwd+bwd wall-clock breakdown (`deltanet`, `traceless_attn`,
  `borngated_mlp`, `highway_split_merge`, `readout`, checking `readout > 15%` trigger).
- **Post-Training Audits**: Runs `FlopCounterMode` executed MFU, `torch._dynamo.explain` graph-break
  checks across blocks and `get_profile_components()`, and `StrictQuantumDispatchMode` G4 probe,
  emitting G5/G6-compliant `StandardizedExperimentLogger` artifacts (`"num_steps"`, never `"steps"`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.roofline_h100_projector import measure_model_step_flops  # noqa: E402
from qdlblocks.layers.option26_highway import Option26AsymmetricBlock  # noqa: E402
from qdlblocks.layers.option26_hybrid_nonlinearities import HybridAttnMode, NonlinearityMode  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    OPTION26_DEFAULT_BOS_TOKEN_ID,
    OPTION26_DEFAULT_MAX_SEQ_LEN,
    OPTION26_DEFAULT_NUM_LAYERS,
    OPTION26_DEFAULT_RAMP_POWER,
    OPTION26_DEFAULT_VALID_VOCAB_SIZE,
    OPTION26_DEFAULT_VOCAB_SIZE,
    Option26HighwayConfig,
    Option26HighwayGPT,
    ReadoutType,
    build_option26_optimizer,
    compliance_g4_probe,
    compute_option26_analytical_gf_per_tok,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Feature #8 & verify_option26_e2e.py
# ==============================================================================
STAGE1_RTX3090_PEAK_BF16_TF: float = 71.0
STAGE1_NUM_LAYERS: int = OPTION26_DEFAULT_NUM_LAYERS
STAGE1_D_MODEL: int = 512
STAGE1_NUM_HEADS: int = 8
STAGE1_DEFAULT_RANK: int = 2
STAGE1_SEQ_LEN: int = OPTION26_DEFAULT_MAX_SEQ_LEN
STAGE1_MICRO_BATCH: int = 8
STAGE1_GRAD_ACCUM: int = 1
STAGE1_WARMUP_STEPS: int = 5
STAGE1_MEASURE_STEPS: int = 50
STAGE1_PHASE_B_WARMUP: int = 3
STAGE1_PHASE_B_STEPS: int = 10
STAGE1_SYNTH_VOCAB_MAX: int = 50_256
STAGE1_GRAPH_BREAK_SEQ: int = 256
STAGE1_FROB_TOL: float = 1.0e-3
STAGE1_TARGET_TOK_PER_S: float = 20_000.0
STAGE1_MAX_VRAM_GIB: float = 18.0
STAGE1_READOUT_THRESHOLD_PCT: float = 15.0
STAGE1_COMP_SUM_MIN_RATIO: float = 0.90
STAGE1_COMP_SUM_MAX_RATIO: float = 1.10
STAGE1_SEED: int = 1337
STAGE1_GB_DIVISOR: float = 1.0e9
STAGE1_GIB_DIVISOR: float = float(1024 ** 3)
STAGE1_READOUT_SLICE_TOKENS: int = 1024
STAGE1_GRAD_CHECKPOINT_EVERY: int = 2
STAGE1_PROFILE_BUCKETS: tuple[str, ...] = (
    "embed",
    "deltanet",
    "traceless_attn",
    "borngated_mlp",
    "highway_split_merge",
    "readout",
    "optimizer",
)


@dataclass(frozen=True)
class Stage1BenchSpec:
    """Frozen specification for an Option 2.6 Stage 1 gate & profiler run."""

    mode: NonlinearityMode = "pure_quantum"
    hybrid_attn_mode: HybridAttnMode = "relu_sq"
    attn_ramp_power: int = OPTION26_DEFAULT_RAMP_POWER
    readout_type: ReadoutType = "chunked_flat_born"
    rank: int = STAGE1_DEFAULT_RANK
    micro_batch: int = STAGE1_MICRO_BATCH
    grad_accum: int = STAGE1_GRAD_ACCUM
    seq_len: int = STAGE1_SEQ_LEN
    warmup_steps: int = STAGE1_WARMUP_STEPS
    measure_steps: int = STAGE1_MEASURE_STEPS
    phase_b_warmup: int = STAGE1_PHASE_B_WARMUP
    phase_b_steps: int = STAGE1_PHASE_B_STEPS
    compile_blocks: bool = True
    use_grad_checkpoint: bool = False
    grad_checkpoint_every: int = STAGE1_GRAD_CHECKPOINT_EVERY
    selective_highway_ckpt: bool = False
    readout_slice_tokens: int = STAGE1_READOUT_SLICE_TOKENS
    use_conv: bool = True
    check_graph_breaks: bool = True
    run_flop_counter: bool = True
    run_phase_b: bool = True
    run_g4_probe: bool = True
    seed: int = STAGE1_SEED
    run_key: str = ""
    json_out: str = ".cache/option26_stage1_bench.json"

    def resolved_run_key(self) -> str:
        if str(self.run_key).strip():
            return str(self.run_key).strip()
        ro_tag = "born" if self.readout_type == "chunked_flat_born" else "bach"
        comp_tag = "compiled" if self.compile_blocks else "eager"
        if self.selective_highway_ckpt:
            ckpt_tag = "selhw"
        elif self.use_grad_checkpoint:
            ckpt_tag = f"ckpt{int(self.grad_checkpoint_every)}"
        else:
            ckpt_tag = "nockpt"
        mode_tag = (
            f"pureq_p{int(self.attn_ramp_power)}"
            if self.mode == "pure_quantum" and int(self.attn_ramp_power) != 2
            else (
                "pure_quantum"
                if self.mode == "pure_quantum"
                else f"hybrid_{self.hybrid_attn_mode}"
            )
        )
        return f"op26_s1_{mode_tag}_{ro_tag}_r{self.rank}_{comp_tag}_{ckpt_tag}_mb{self.micro_batch}"


def build_stage1_model_cfg(spec: Stage1BenchSpec) -> Option26HighwayConfig:
    """Build Option 2.6 `6L x 512` Stage 1 configuration."""
    return Option26HighwayConfig(
        vocab_size=OPTION26_DEFAULT_VOCAB_SIZE,
        valid_vocab_size=OPTION26_DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=OPTION26_DEFAULT_BOS_TOKEN_ID,
        num_layers=STAGE1_NUM_LAYERS,
        d_model=STAGE1_D_MODEL,
        num_heads=STAGE1_NUM_HEADS,
        rank=int(spec.rank),
        max_seq_len=int(spec.seq_len),
        mode=spec.mode,
        hybrid_attn_mode=spec.hybrid_attn_mode,
        attn_ramp_power=int(spec.attn_ramp_power),
        use_conv=bool(spec.use_conv),
        readout_type=spec.readout_type,
        readout_slice_tokens=int(spec.readout_slice_tokens),
        use_grad_checkpoint=bool(spec.use_grad_checkpoint),
        grad_checkpoint_every=int(spec.grad_checkpoint_every),
        selective_highway_ckpt=bool(spec.selective_highway_ckpt),
    )


@dataclass
class _EventSlot:
    """Per-invocation CUDA event or CPU timestamp bracket for Phase B profiling."""

    bucket: str
    fwd_start: Any = None
    fwd_end: Any = None
    bwd_start: Any = None
    bwd_end: Any = None
    extra_slots: list[_EventSlot] = field(default_factory=list)


def _record_tick(is_cuda: bool) -> Any:
    if is_cuda:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev
    return time.perf_counter()


def _elapsed_ms(ev0: Any, ev1: Any, is_cuda: bool) -> float:
    if ev0 is None or ev1 is None:
        return 0.0
    if is_cuda:
        return max(0.0, float(ev0.elapsed_time(ev1)))
    return max(0.0, 1000.0 * (float(ev1) - float(ev0)))


class _CudaEventBracketFn(torch.autograd.Function):
    """Zero-copy autograd event bracket (`4` fwd args <= 8, `0` saved tensors)."""

    @staticmethod
    def forward(ctx: Any, slot: _EventSlot, is_exit: bool, *tensors: Tensor) -> Any:
        is_cuda = any(t.is_cuda for t in tensors)
        ev = _record_tick(is_cuda)
        if bool(is_exit):
            slot.fwd_end = ev
        else:
            slot.fwd_start = ev
        ctx.slot = slot
        ctx.is_exit = bool(is_exit)
        ctx.is_cuda = is_cuda
        ctx.n_t = len(tensors)
        outs = tuple(t.view_as(t) if t.is_floating_point() else t for t in tensors)
        return outs[0] if len(outs) == 1 else outs

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        ev = _record_tick(bool(ctx.is_cuda))
        if ctx.is_exit:
            ctx.slot.bwd_start = ev
        else:
            ctx.slot.bwd_end = ev
        return (None, None, *grad_outputs[: ctx.n_t])


def _run_bracketed(
    slot: _EventSlot,
    fn: Any,
    tensor_args: tuple[Tensor, ...],
    extra_args: tuple[Any, ...] = (),
) -> Any:
    """Wrap `fn(*tensor_args, *extra_args)` with enter/exit `_CudaEventBracketFn`."""
    wrapped_in = _CudaEventBracketFn.apply(slot, False, *tensor_args)
    in_tuple = wrapped_in if isinstance(wrapped_in, tuple) else (wrapped_in,)
    raw_out = fn(*in_tuple, *extra_args)
    out_tuple = raw_out if isinstance(raw_out, tuple) else (raw_out,)
    return _CudaEventBracketFn.apply(slot, True, *out_tuple)


def _call_readout_loss(x_in: Tensor, model: Option26HighwayGPT, targets: Tensor) -> Tensor:
    loss_t, _ = model.readout.forward_loss(x_in, targets, model.embed)
    return loss_t


def _run_phase_b_step(
    model: Option26HighwayGPT,
    opt: Any,
    compiled_blocks: list[tuple[str, dict[str, Any]]],
    batch_xy: tuple[Tensor, Tensor],
    grad_accum: int,
    is_cuda: bool,
) -> tuple[Any, Any, list[_EventSlot]]:
    """Execute one event-bracketed Phase B training step with zero `.synchronize()` calls."""
    x_b, y_b = batch_xy
    step_s = _record_tick(is_cuda)
    opt.zero_grad(set_to_none=True)
    doc_ids = model._compute_doc_ids(x_b)
    slots: list[_EventSlot] = []

    for _ga in range(int(grad_accum)):
        emb_slot = _EventSlot("embed")
        emb_slot.fwd_start = _record_tick(is_cuda)
        x = model.embed(x_b)
        x = _CudaEventBracketFn.apply(emb_slot, True, x)

        for kind, comp in compiled_blocks:
            s_pre1 = _EventSlot("highway_split_merge")
            ket_mix, byp_mix = _run_bracketed(s_pre1, comp["highway_pre_1"], (x,))
            s_mix = _EventSlot("deltanet" if kind == "kraus" else "traceless_attn")
            y_mix = _run_bracketed(s_mix, comp["mixer"], (ket_mix,), (doc_ids,))
            s_post1 = _EventSlot("highway_split_merge")
            x_mid = _run_bracketed(s_post1, comp["highway_post_1"], (byp_mix, y_mix))

            s_pre2 = _EventSlot("highway_split_merge")
            ket_mlp, byp_mlp = _run_bracketed(s_pre2, comp["highway_pre_2"], (x_mid,))
            s_mlp = _EventSlot("borngated_mlp")
            y_mlp = _run_bracketed(s_mlp, comp["mlp"], (ket_mlp,))
            s_post2 = _EventSlot("highway_split_merge")
            x = _run_bracketed(s_post2, comp["highway_post_2"], (byp_mlp, y_mlp))
            slots.extend((s_pre1, s_mix, s_post1, s_pre2, s_mlp, s_post2))

        s_ro = _EventSlot("readout")
        loss_t = _run_bracketed(s_ro, _call_readout_loss, (x,), (model, y_b))
        (loss_t / float(grad_accum)).backward()
        emb_slot.bwd_end = _record_tick(is_cuda)
        slots.append(emb_slot)
        slots.append(s_ro)

    s_opt = _EventSlot("optimizer")
    s_opt.fwd_start = _record_tick(is_cuda)
    opt.step()
    s_opt.fwd_end = _record_tick(is_cuda)
    slots.append(s_opt)
    step_e = _record_tick(is_cuda)
    return step_s, step_e, slots


def run_phase_b_component_profile(
    model: Option26HighwayGPT,
    opt: Any,
    x_b: Tensor,
    y_b: Tensor,
    spec: Stage1BenchSpec,
    device: torch.device,
) -> dict[str, Any]:
    """Run Phase B per-component fwd+bwd wall-clock profiler (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    model.disable_compiled_blocks()
    torch._dynamo.reset()
    if is_cuda:
        torch.cuda.empty_cache()
    model.train()

    prev_cache = int(torch._dynamo.config.cache_size_limit)
    prev_recomp = int(getattr(torch._dynamo.config, "recompile_limit", prev_cache))
    if spec.compile_blocks and is_cuda:
        torch._dynamo.config.cache_size_limit = max(prev_cache, 64)
        torch._dynamo.config.recompile_limit = max(prev_recomp, 64)

    try:
        compiled_blocks: list[tuple[str, dict[str, Any]]] = []
        for blk in model.blocks:
            assert isinstance(blk, Option26AsymmetricBlock)
            raw_comps = blk.get_profile_components()
            if spec.compile_blocks and is_cuda:
                comp_map = {k: torch.compile(v, dynamic=False) for k, v in raw_comps.items()}
            else:
                comp_map = raw_comps
            compiled_blocks.append((blk.layer_kind, comp_map))

        for _ in range(max(1, int(spec.phase_b_warmup))):
            _run_phase_b_step(model, opt, compiled_blocks, (x_b, y_b), int(spec.grad_accum), is_cuda)
        if is_cuda:
            torch.cuda.synchronize(device)

        step_records: list[tuple[Any, Any, list[_EventSlot]]] = []
        n_steps = max(1, int(spec.phase_b_steps))
        for _ in range(n_steps):
            step_records.append(
                _run_phase_b_step(model, opt, compiled_blocks, (x_b, y_b), int(spec.grad_accum), is_cuda)
            )
        if is_cuda:
            torch.cuda.synchronize(device)
    finally:
        torch._dynamo.config.cache_size_limit = prev_cache
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = prev_recomp

    fwd_tot = {b: 0.0 for b in STAGE1_PROFILE_BUCKETS}
    bwd_tot = {b: 0.0 for b in STAGE1_PROFILE_BUCKETS}
    step_ms_list: list[float] = []
    for step_s, step_e, slots in step_records:
        step_ms_list.append(_elapsed_ms(step_s, step_e, is_cuda))
        for sl in slots:
            fwd_tot[sl.bucket] += _elapsed_ms(sl.fwd_start, sl.fwd_end, is_cuda)
            bwd_tot[sl.bucket] += _elapsed_ms(sl.bwd_start, sl.bwd_end, is_cuda)

    denom = float(n_steps)
    component_fwd_ms = {b: round(fwd_tot[b] / denom, 4) for b in STAGE1_PROFILE_BUCKETS}
    component_bwd_ms = {b: round(bwd_tot[b] / denom, 4) for b in STAGE1_PROFILE_BUCKETS}
    component_ms = {b: round((fwd_tot[b] + bwd_tot[b]) / denom, 4) for b in STAGE1_PROFILE_BUCKETS}
    phase_b_step_ms_mean = round(statistics.mean(step_ms_list), 4)
    component_sum_ms = round(sum(component_ms.values()), 4)
    return {
        "component_ms": component_ms,
        "component_fwd_ms": component_fwd_ms,
        "component_bwd_ms": component_bwd_ms,
        "phase_b_step_ms_mean": phase_b_step_ms_mean,
        "component_sum_ms": component_sum_ms,
        "component_sum_vs_phase_b_ratio": round(component_sum_ms / max(1.0e-6, phase_b_step_ms_mean), 4),
    }


def inspect_option26_graph_breaks(spec: Stage1BenchSpec, device: torch.device) -> dict[str, Any]:
    """Run `torch._dynamo.explain` on Kraus block `0`, Attn block `3`, and `get_profile_components()`."""
    torch._dynamo.reset()
    cfg = build_stage1_model_cfg(spec)
    model = Option26HighwayGPT(cfg).to(device)
    model.train()
    seq_p = min(int(spec.seq_len), STAGE1_GRAPH_BREAK_SEQ)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    x_in = torch.randn((1, seq_p, cfg.rank, 2 * cfg.d_model), device=device, dtype=dt)
    x_in = (x_in * torch.rsqrt(x_in.float().square().sum(dim=(-2, -1), keepdim=True) + 1.0e-7)).to(dt)
    x_in = x_in.requires_grad_(True)
    doc_ids = torch.zeros((1, seq_p), device=device, dtype=torch.int32)

    report: dict[str, Any] = {}
    for blk_idx in (0, 3):
        blk = model.blocks[blk_idx]
        assert isinstance(blk, Option26AsymmetricBlock)
        exp_out = torch._dynamo.explain(blk)(x_in, doc_ids)
        reasons = [str(r) for r in getattr(exp_out, "break_reasons", [])]
        report[f"block_{blk_idx}_{blk.layer_kind}"] = {
            "graph_count": int(getattr(exp_out, "graph_count", 0)),
            "graph_break_count": int(getattr(exp_out, "graph_break_count", 0)),
            "break_reasons": reasons[:8],
        }
        comps = blk.get_profile_components()
        with torch.no_grad():
            ket_1, byp_1 = comps["highway_pre_1"](x_in.detach())
            y_1 = comps["mixer"](ket_1, doc_ids)
            x_mid = comps["highway_post_1"](byp_1, y_1)
            ket_2, byp_2 = comps["highway_pre_2"](x_mid)
            y_2 = comps["mlp"](ket_2)
        comp_inputs: dict[str, tuple[Any, ...]] = {
            "highway_pre_1": (x_in.detach().requires_grad_(True),),
            "mixer": (ket_1.detach().requires_grad_(True), doc_ids),
            "highway_post_1": (byp_1.detach().requires_grad_(True), y_1.detach().requires_grad_(True)),
            "highway_pre_2": (x_mid.detach().requires_grad_(True),),
            "mlp": (ket_2.detach().requires_grad_(True),),
            "highway_post_2": (byp_2.detach().requires_grad_(True), y_2.detach().requires_grad_(True)),
        }
        for cname, c_args in comp_inputs.items():
            torch._dynamo.reset()
            exp_c = torch._dynamo.explain(comps[cname])(*c_args)
            c_reasons = [str(r) for r in getattr(exp_c, "break_reasons", [])]
            report[f"block_{blk_idx}_{blk.layer_kind}_{cname}"] = {
                "graph_count": int(getattr(exp_c, "graph_count", 0)),
                "graph_break_count": int(getattr(exp_c, "graph_break_count", 0)),
                "break_reasons": c_reasons[:8],
            }
    del model
    torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def measure_option26_flop_counter(spec: Stage1BenchSpec, device: torch.device) -> dict[str, Any]:
    """Measure executed `FlopCounterMode` FLOPs at `mb=1, T=seq_len`."""
    cfg = build_stage1_model_cfg(spec)
    model = Option26HighwayGPT(cfg).to(device)
    model.train()
    counts = model.count_params_breakdown()
    tot_f, fwd_f, bwd_f, src = measure_model_step_flops(
        model,
        active_dense_params=counts["active_trunk_params"],
        seq_len=int(spec.seq_len),
        batch_tokens=int(spec.seq_len),
        vocab_size=STAGE1_SYNTH_VOCAB_MAX,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "flop_counter_gf_per_tok": round(tot_f / float(spec.seq_len) / 1.0e9, 6),
        "flop_counter_fwd_gf_per_tok": round(fwd_f / float(spec.seq_len) / 1.0e9, 6),
        "flop_counter_bwd_gf_per_tok": round(bwd_f / float(spec.seq_len) / 1.0e9, 6),
        "flop_counter_source": src,
    }


def run_compliance_g4_probe(readout_type: ReadoutType) -> dict[str, Any]:
    """Execute `compliance_g4_probe` inside `StrictQuantumDispatchMode` (fwd + bwd)."""
    probe = compliance_g4_probe(readout_type=readout_type)
    complex_allocs: list[str] = []
    forbidden: dict[str, int] = {}
    with StrictQuantumDispatchMode() as mode_t:
        out_t = probe["trunk_fn"]()
        out_t.float().square().sum().backward()
    complex_allocs.extend(mode_t.complex_alloc_ops)
    for k, v in mode_t.forbidden_hits().items():
        forbidden[k] = forbidden.get(k, 0) + int(v)

    with StrictQuantumDispatchMode() as mode_l:
        loss_l = probe["loss_fn"]()
        loss_l.backward()
    complex_allocs.extend(mode_l.complex_alloc_ops)
    for k, v in mode_l.forbidden_hits().items():
        forbidden[k] = forbidden.get(k, 0) + int(v)

    passed = (len(complex_allocs) == 0) and (len(forbidden) == 0)
    return {
        "compliance_g4_passed": bool(passed),
        "g4_complex_allocs": len(complex_allocs),
        "g4_forbidden_hits": forbidden,
    }


def _create_stage1_logger(
    spec: Stage1BenchSpec, counts: dict[str, int], gpu_name: str
) -> StandardizedExperimentLogger:
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    target_tok_m = (float(spec.measure_steps) * float(step_tokens)) / 1.0e6
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="Opt26_M4",
        plan_id="OPTION26_STAGE1",
        task_domain="micro_verification",
        hypothesis_intent=(
            f"Verify Option 2.6 (r={spec.rank}, {spec.mode}/{spec.readout_type}) Stage 1 invariants, "
            f"0 graph breaks, component breakdown, and RTX 3090 MFU at B={spec.micro_batch * spec.grad_accum}, "
            f"T={spec.seq_len}."
        ),
        architecture_summary=f"Option2.6 6Lx512 r={spec.rank} ({spec.mode}, {spec.readout_type})",
        hardware_budget=f"{gpu_name} (24GiB Local RTX 3090)",
        arch_family="option26_asymmetric_highway",
        batch_size=int(spec.micro_batch) * int(spec.grad_accum),
        seq_len=int(spec.seq_len),
        total_steps=int(spec.measure_steps),
        target_tokens_M=round(target_tok_m, 4),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 3),
        embed_dim=STAGE1_D_MODEL,
        num_layers=STAGE1_NUM_LAYERS,
        schedule="stage1_bench_constant",
    )
    return StandardizedExperimentLogger(intent)


def _run_phase_a_loop(
    model: Option26HighwayGPT,
    opt: Any,
    x_b: Tensor,
    y_b: Tensor,
    spec: Stage1BenchSpec,
    device: torch.device,
    logger: StandardizedExperimentLogger,
) -> dict[str, Any]:
    """Run unmodified compiled Phase A warmup and measured steps (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_w0 = time.perf_counter()
    nan_inf_grads = 0
    for _ in range(int(spec.warmup_steps)):
        opt.zero_grad(set_to_none=True)
        for _ga in range(int(spec.grad_accum)):
            loss_t, _ = model.forward_loss(x_b, y_b)
            (loss_t / float(spec.grad_accum)).backward()
        for p in model.parameters():
            if p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())):
                nan_inf_grads += 1
        opt.step()
    if is_cuda:
        torch.cuda.synchronize(device)
    warmup_s = time.perf_counter() - t_w0
    warmup_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    losses: list[float] = []
    skipped_steps, nan_inf_losses = 0, 0
    t_s0 = time.perf_counter()
    for step_i in range(1, int(spec.measure_steps) + 1):
        e0 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        e1 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        if e0 is not None:
            e0.record()
        t_st = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ga in range(int(spec.grad_accum)):
            loss_t, _ = model.forward_loss(x_b, y_b)
            loss_acc += float(loss_t.detach().item())
            (loss_t / float(spec.grad_accum)).backward()
        step_res = opt.step()
        if e1 is not None and e0 is not None:
            e1.record()
            events.append((e0, e1))
        if bool(step_res.get("skipped", False)):
            skipped_steps += 1
        loss_val = loss_acc / float(spec.grad_accum)
        if not math.isfinite(loss_val):
            nan_inf_losses += 1
        losses.append(loss_val)
        approx_tps = float(step_tokens) / max(1.0e-6, time.perf_counter() - t_st)
        if step_i == 1 or step_i % 10 == 0 or step_i == int(spec.measure_steps):
            logger.log_step(step_i, loss_val, approx_tps)

    if is_cuda:
        torch.cuda.synchronize(device)
    steady_total_s = time.perf_counter() - t_s0
    step_ms_list = (
        [float(e0.elapsed_time(e1)) for e0, e1 in events]
        if events
        else [1000.0 * steady_total_s / float(max(1, int(spec.measure_steps)))]
    )
    steady_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0
    return {
        "warmup_s": round(warmup_s, 3),
        "steady_total_s": round(steady_total_s, 3),
        "step_ms_mean": round(statistics.mean(step_ms_list), 4),
        "step_ms_median": round(statistics.median(step_ms_list), 4),
        "peak_bytes": max(warmup_peak_bytes, steady_peak_bytes),
        "skipped_steps": int(skipped_steps),
        "nan_inf_grads": int(nan_inf_grads),
        "nan_inf_losses": int(nan_inf_losses),
        "losses": losses,
    }


def _compute_run_exit_code(out: dict[str, Any], spec: Stage1BenchSpec) -> int:
    if bool(out.get("oom", False)):
        return 1
    bad_cnt = int(out.get("skipped_steps", 0)) + int(out.get("nan_inf_grads", 0)) + int(out.get("nan_inf_losses", 0))
    if bad_cnt > 0:
        return 1
    if spec.check_graph_breaks and int(out.get("total_graph_breaks", -1)) != 0:
        return 1
    if float(out.get("max_frob_err_post", 1.0)) >= STAGE1_FROB_TOL:
        return 1
    if float(out.get("max_frob_err_post_fresh", 1.0)) >= STAGE1_FROB_TOL:
        return 1
    if spec.mode == "pure_quantum" and spec.run_g4_probe and (not bool(out.get("compliance_g4_passed", False))):
        return 1
    return 0


def run_stage1_benchmark(spec: Stage1BenchSpec) -> dict[str, Any]:
    """Execute Option 2.6 Stage 1 Phase A gate, Phase B profiler, FLOPs, graph breaks & G4 probe."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(spec.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)

    cfg = build_stage1_model_cfg(spec)
    analytical_gf = compute_option26_analytical_gf_per_tok(cfg, int(spec.seq_len))
    model = Option26HighwayGPT(cfg).to(device)
    counts = model.count_params_breakdown()
    logger = _create_stage1_logger(spec, counts, gpu_name)
    opt = build_option26_optimizer(model)

    x_b = torch.randint(0, STAGE1_SYNTH_VOCAB_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)
    x_b[:, 0] = OPTION26_DEFAULT_BOS_TOKEN_ID
    y_b = torch.randint(0, STAGE1_SYNTH_VOCAB_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)
    x_probe = torch.randint(
        0, STAGE1_SYNTH_VOCAB_MAX, (1, min(256, spec.seq_len)), device=device, dtype=torch.long
    )
    x_probe[:, 0] = OPTION26_DEFAULT_BOS_TOKEN_ID

    model.eval()
    purity_pre = model.get_layer_purity_and_eff_rank(x_b[:1, : min(256, spec.seq_len)])
    tau_pre = model.get_attention_tau_and_beta_range()

    if spec.compile_blocks:
        model.enable_compiled_blocks(dynamic=False)
    model.train()

    out: dict[str, Any] = {
        "run_key": run_key,
        "num_steps": int(spec.measure_steps),
        "mode": spec.mode,
        "nonlinearity_mode": spec.mode,
        "hybrid_attn_mode": spec.hybrid_attn_mode,
        "attn_ramp_power": int(spec.attn_ramp_power),
        "readout_type": spec.readout_type,
        "rank": int(spec.rank),
        "compile_blocks": bool(spec.compile_blocks),
        "use_grad_checkpoint": bool(spec.use_grad_checkpoint),
        "grad_checkpoint_every": int(spec.grad_checkpoint_every),
        "selective_highway_ckpt": bool(spec.selective_highway_ckpt),
        "readout_slice_tokens": int(spec.readout_slice_tokens),
        "use_conv": bool(spec.use_conv),
        "gpu_name": gpu_name,
        "micro_batch": int(spec.micro_batch),
        "grad_accum": int(spec.grad_accum),
        "seq_len": int(spec.seq_len),
        "step_tokens": step_tokens,
        "analytical_gf_per_tok": round(analytical_gf, 6),
        "layer0_purity_init": purity_pre[0]["mean_purity"],
        "max_frob_err_init": max(row["max_frob_err"] for row in purity_pre),
        "tau_range_init": tau_pre,
        **counts,
        "oom": False,
    }

    try:
        pa = _run_phase_a_loop(model, opt, x_b, y_b, spec, device, logger)
        losses = pa["losses"]
        steady_tok_per_s = float(int(spec.measure_steps) * step_tokens) / max(1.0e-6, float(pa["steady_total_s"]))
        achieved_tflops = steady_tok_per_s * analytical_gf / 1000.0
        mfu_pct = 100.0 * achieved_tflops / STAGE1_RTX3090_PEAK_BF16_TF
        peak_bytes = int(pa["peak_bytes"])
        peak_vram_gib = round(float(peak_bytes) / STAGE1_GIB_DIVISOR, 3)

        model.eval()
        purity_post = model.get_layer_purity_and_eff_rank(x_b[:1, : min(256, spec.seq_len)])
        purity_post_fresh = model.get_layer_purity_and_eff_rank(x_probe)
        out.update(
            {
                "warmup_s": pa["warmup_s"],
                "steady_total_s": pa["steady_total_s"],
                "steady_tok_per_s": round(steady_tok_per_s, 2),
                "step_ms_mean": pa["step_ms_mean"],
                "step_ms_median": pa["step_ms_median"],
                "achieved_tflops_3xfwd": round(achieved_tflops, 3),
                "mfu_71_0_3xfwd_pct": round(mfu_pct, 3),
                "peak_vram_gb": round(float(peak_bytes) / STAGE1_GB_DIVISOR, 3),
                "peak_vram_gib": peak_vram_gib,
                "vram_exceeds_18gib": bool(peak_vram_gib > STAGE1_MAX_VRAM_GIB),
                "meets_20k_target": bool(steady_tok_per_s >= STAGE1_TARGET_TOK_PER_S),
                "skipped_steps": pa["skipped_steps"],
                "nan_inf_grads": pa["nan_inf_grads"],
                "nan_inf_losses": pa["nan_inf_losses"],
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "max_frob_err_post": max(row["max_frob_err"] for row in purity_post),
                "layer_purity_post": purity_post,
                "max_frob_err_post_fresh": max(row["max_frob_err"] for row in purity_post_fresh),
                "layer_purity_post_fresh": purity_post_fresh,
            }
        )

        if spec.run_phase_b:
            pb = run_phase_b_component_profile(model, opt, x_b, y_b, spec, device)
            step_ms_mean = max(1.0e-6, float(pa["step_ms_mean"]))
            ro_ms = float(pb["component_ms"]["readout"])
            ro_pct = 100.0 * ro_ms / step_ms_mean
            comp_ratio = float(pb["component_sum_ms"]) / step_ms_mean
            out.update(pb)
            out["component_sum_ratio"] = round(comp_ratio, 4)
            out["component_sum_within_10pct"] = bool(
                STAGE1_COMP_SUM_MIN_RATIO <= comp_ratio <= STAGE1_COMP_SUM_MAX_RATIO
            )
            out["readout_pct_of_step"] = round(ro_pct, 2)
            out["readout_exceeds_15pct"] = bool(ro_pct > STAGE1_READOUT_THRESHOLD_PCT)

        del opt, model, x_b, y_b, x_probe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if spec.run_flop_counter:
            fc_res = measure_option26_flop_counter(spec, device)
            out.update(fc_res)
            fc_tf = steady_tok_per_s * float(fc_res["flop_counter_gf_per_tok"]) / 1000.0
            out["achieved_tflops_executed"] = round(fc_tf, 3)
            out["mfu_71_0_executed_pct"] = round(100.0 * fc_tf / STAGE1_RTX3090_PEAK_BF16_TF, 3)

        if spec.check_graph_breaks:
            gb_res = inspect_option26_graph_breaks(spec, device)
            out["graph_breaks"] = gb_res
            out["total_graph_breaks"] = sum(int(v["graph_break_count"]) for v in gb_res.values())

        if spec.run_g4_probe:
            out.update(run_compliance_g4_probe(spec.readout_type))

        logger.log_eval(
            int(spec.measure_steps),
            {
                "val_ce": float(losses[-1]),
                "tok_per_s": round(steady_tok_per_s, 1),
                "top1_acc": 0.0,
                "iso_err": float(out["max_frob_err_post"]),
            },
        )
        logger.finalize(extra_summary=out)
    except torch.OutOfMemoryError as exc:
        out["oom"] = True
        out["error"] = str(exc)
        logger.finalize(extra_summary=out)

    out_p = Path(spec.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[Option 2.6 Stage1] {run_key} | oom={out['oom']} | "
        f"tok/s={out.get('steady_tok_per_s', 0.0)} | "
        f"MFU(3xfwd/71TF)={out.get('mfu_71_0_3xfwd_pct', 0.0)}% | "
        f"VRAM={out.get('peak_vram_gib', 0.0)}GiB | "
        f"graph_breaks={out.get('total_graph_breaks', -1)} | "
        f"readout_pct={out.get('readout_pct_of_step', 0.0)}% | "
        f"results={logger.results_path}",
        flush=True,
    )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Option 2.6 Stage 1 gate & profiler."""
    p = argparse.ArgumentParser(description="Option 2.6 Stage 1 Compile, Invariants & Component Profiler.")
    p.add_argument("--mode", type=str, default="pure_quantum", choices=("pure_quantum", "hybrid"))
    p.add_argument("--hybrid-attn-mode", type=str, default="relu_sq", choices=("relu_sq", "boltzmann_softmax"))
    p.add_argument("--attn-ramp-power", type=int, default=OPTION26_DEFAULT_RAMP_POWER, choices=(2, 3))
    p.add_argument(
        "--readout-type", type=str, default="chunked_flat_born", choices=("chunked_flat_born", "bach_hermitian")
    )
    p.add_argument("--rank", type=int, default=STAGE1_DEFAULT_RANK, choices=(2, 4))
    p.add_argument("--micro-batch", type=int, default=STAGE1_MICRO_BATCH)
    p.add_argument("--grad-accum", type=int, default=STAGE1_GRAD_ACCUM)
    p.add_argument("--seq-len", type=int, default=STAGE1_SEQ_LEN)
    p.add_argument("--warmup-steps", "--warmup", dest="warmup_steps", type=int, default=STAGE1_WARMUP_STEPS)
    p.add_argument("--measure-steps", "--steps", dest="measure_steps", type=int, default=STAGE1_MEASURE_STEPS)
    p.add_argument("--phase-b-warmup", type=int, default=STAGE1_PHASE_B_WARMUP)
    p.add_argument("--phase-b-steps", type=int, default=STAGE1_PHASE_B_STEPS)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--use-grad-checkpoint", action="store_true")
    p.add_argument("--grad-checkpoint-every", type=int, default=STAGE1_GRAD_CHECKPOINT_EVERY)
    p.add_argument("--selective-highway-ckpt", action="store_true")
    p.add_argument("--readout-slice-tokens", type=int, default=STAGE1_READOUT_SLICE_TOKENS)
    p.add_argument("--no-conv", action="store_true")
    p.add_argument("--skip-graph-breaks", action="store_true")
    p.add_argument("--skip-flop-counter", action="store_true")
    p.add_argument("--skip-phase-b", action="store_true")
    p.add_argument("--skip-g4-probe", action="store_true")
    p.add_argument("--seed", type=int, default=STAGE1_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default=".cache/option26_stage1_bench.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for Option 2.6 Stage 1 gate & component profiler."""
    ns = parse_args(argv)
    spec = Stage1BenchSpec(
        mode=ns.mode,
        hybrid_attn_mode=ns.hybrid_attn_mode,
        attn_ramp_power=int(ns.attn_ramp_power),
        readout_type=ns.readout_type,
        rank=int(ns.rank),
        micro_batch=int(ns.micro_batch),
        grad_accum=int(ns.grad_accum),
        seq_len=int(ns.seq_len),
        warmup_steps=int(ns.warmup_steps),
        measure_steps=int(ns.measure_steps),
        phase_b_warmup=int(ns.phase_b_warmup),
        phase_b_steps=int(ns.phase_b_steps),
        compile_blocks=not bool(ns.no_compile),
        use_grad_checkpoint=bool(ns.use_grad_checkpoint),
        grad_checkpoint_every=int(ns.grad_checkpoint_every),
        selective_highway_ckpt=bool(ns.selective_highway_ckpt),
        readout_slice_tokens=int(ns.readout_slice_tokens),
        use_conv=not bool(ns.no_conv),
        check_graph_breaks=not bool(ns.skip_graph_breaks),
        run_flop_counter=not bool(ns.skip_flop_counter),
        run_phase_b=not bool(ns.skip_phase_b),
        run_g4_probe=not bool(ns.skip_g4_probe),
        seed=int(ns.seed),
        run_key=str(ns.run_key),
        json_out=str(ns.json_out),
    )
    res = run_stage1_benchmark(spec)
    return _compute_run_exit_code(res, spec)


if __name__ == "__main__":
    raise SystemExit(main())
