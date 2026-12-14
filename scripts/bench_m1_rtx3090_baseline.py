#!/usr/bin/env python3
"""M1 Pure-Ket `6L x 512` Local RTX 3090 Baseline Floor Benchmark.

When to Use This Script:
- Measure uncontended 50-step steady-state throughput (`tok/s`), RTX 3090 MFU (`71.0` / `70.8`
  TFLOP/s BF16 peak), peak VRAM (`GB` & `GiB`), compile warmup (`warmup_s`), and `INT8_DELTA`
  for `Wave110CudaQuantumGPT` and `Wave114CudaQuantumGPT` (`6L x 512`, `T = 2048`) across
  `inner_only` vs. `per_block` compilation and `(mb, ga)` micro-batch configurations.
- Compare analytical `3 * fwd` FLOPs (`compute_wave109_analytical_flops_per_token`) with
  `FlopCounterMode` matmul-only FLOPs and audit `torch._dynamo.explain` / `TORCH_LOGS="graph_breaks"`.

Why It Was Built & Provenance (`M1` / `R1` / Rules 1–9):
- Composes existing `Wave110CudaQuantumGPT`, `Wave114CudaQuantumGPT`, and
  `Wave110CudaRiemannianOptimizer` without mutating any Wave 95–114 model, optimizer, or
  `scripts/run_wave110_cuda_scaling.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
for _path_entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.roofline_h100_projector import measure_model_step_flops  # noqa: E402
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    W110_CUDA_A2_CLUSTER_CAP,
    W110_CUDA_A2_HEAD_VOCAB,
    W110_CUDA_A2_NUM_CLUSTERS,
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_MLP_EXPANSION,
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
    init_wave110_cuda_model,
    measure_wave110_cuda_int8_reload_delta,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import Wave112CudaModelConfig  # noqa: E402
from qdlblocks.models.wave114_cuda_quantum_gpt import (  # noqa: E402
    Wave114CudaModelConfig,
    Wave114CudaQuantumGPT,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    _flatten_params,
    _leaf_to_torch_tensor,
)
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    compute_wave109_analytical_flops_per_token,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import (  # noqa: E402
    Wave114JaxModelConfig,
    init_wave114_aux_state,
    init_wave114_jax_params,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with R1 / M1 RTX 3090 Baseline Specification
# ==============================================================================
M1_RTX3090_PEAK_BF16_TF_SPEC: float = 71.0
M1_RTX3090_PEAK_BF16_TF_WRAPUP: float = 70.8
M1_6L512_ANALYTICAL_GF_PER_TOK: float = 0.622503
M1_NUM_LAYERS: int = 6
M1_D_C: int = 512
M1_N_HEADS: int = 8
M1_MLP_EXPANSION: float = W110_CUDA_MLP_EXPANSION
M1_ROPE_BASE: float = 4096.0
M1_WINDOW_SIZE: int = 256
M1_WINDOW_PATTERN: str = "3:1"
M1_ATTN_MODE: str = "p2_p4"
M1_SKIP_MODE: str = "su2_cayley"
M1_SEQ_LEN: int = 2048
M1_BATCH_TOKEN_TARGET: int = 16_384
M1_WARMUP_STEPS: int = 5
M1_MEASURE_STEPS: int = 50
M1_MTP_WEIGHT_DEFAULT: float = 0.20
M1_VOCAB_SYNTH_MAX: int = 50_256
M1_SEED: int = 1337
M1_INT8_SLICE_SEQ: int = 256
M1_GRAPH_BREAK_PROBE_SEQ: int = 256
M1_GB_DIVISOR: float = 1.0e9
M1_GIB_DIVISOR: float = float(1024 ** 3)
M1_VALID_MODEL_KINDS: tuple[str, ...] = ("wave110", "wave114")
M1_VALID_COMPILE_MODES: tuple[str, ...] = ("inner_only", "per_block")


@dataclass(frozen=True)
class BenchCaseSpec:
    """Frozen specification for a single M1 RTX 3090 `6L x 512` benchmark run."""

    model_kind: str = "wave110"
    compile_mode: str = "inner_only"
    micro_batch: int = 2
    grad_accum: int = 4
    seq_len: int = M1_SEQ_LEN
    warmup_steps: int = M1_WARMUP_STEPS
    measure_steps: int = M1_MEASURE_STEPS
    mtp_weight: float = M1_MTP_WEIGHT_DEFAULT
    seed: int = M1_SEED
    run_key: str = ""
    json_out: str = ".cache/m1_rtx3090_baseline_floor.json"
    check_graph_breaks: bool = False
    run_flop_counter: bool = True

    def __post_init__(self) -> None:
        if str(self.model_kind) not in M1_VALID_MODEL_KINDS:
            raise ValueError(f"Unsupported model_kind={self.model_kind!r}")
        if str(self.compile_mode) not in M1_VALID_COMPILE_MODES:
            raise ValueError(f"Unsupported compile_mode={self.compile_mode!r}")
        if int(self.micro_batch) < 1 or int(self.grad_accum) < 1 or int(self.measure_steps) < 1:
            raise ValueError("micro_batch, grad_accum, and measure_steps must be >= 1")

    def resolved_run_key(self) -> str:
        if str(self.run_key).strip():
            return str(self.run_key).strip()
        return f"m1_{self.model_kind}_{self.compile_mode}_mb{self.micro_batch}_ga{self.grad_accum}"


def build_w110_cuda_cfg(spec: BenchCaseSpec) -> Wave110CudaModelConfig:
    """Build exact `6L x 512` Wave 110/111 pure-ket CUDA configuration."""
    return Wave110CudaModelConfig(
        d_c=M1_D_C,
        n_heads=M1_N_HEADS,
        num_layers=M1_NUM_LAYERS,
        mlp_expansion=M1_MLP_EXPANSION,
        bfloat16_weights=True,
        resid_scale=1.0 / math.sqrt(float(M1_NUM_LAYERS)),
        rope_base=M1_ROPE_BASE,
        window_size=M1_WINDOW_SIZE,
        window_pattern=M1_WINDOW_PATTERN,
        attn_mode=M1_ATTN_MODE,
        gamma_raw_init=float(W110_CUDA_GAMMA_RAW_INIT),
        skip_mode=M1_SKIP_MODE,
        mtp_weight=float(spec.mtp_weight),
        use_triton_attn=True,
        grad_checkpoint_blocks=False,
        readout_cfg=Wave110CudaReadoutConfig(
            d_model_ri=2 * M1_D_C,
            tail_dim=M1_D_C,
            head_vocab=W110_CUDA_A2_HEAD_VOCAB,
            num_clusters=W110_CUDA_A2_NUM_CLUSTERS,
            cluster_cap=W110_CUDA_A2_CLUSTER_CAP,
            enable_int8_ste=False,
        ),
    )


def build_w109_jax_cfg(cfg: Wave110CudaModelConfig) -> Wave109JaxModelConfig:
    """Build matching `Wave109JaxModelConfig` for analytical FLOPs and Wave 114 NumPy init."""
    rc = cfg.readout_cfg
    return Wave109JaxModelConfig(
        d_c=cfg.d_c,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        mlp_expansion=cfg.mlp_expansion,
        max_seq_len=cfg.max_seq_len,
        bipartite_mat_dim=cfg.bipartite_mat_dim,
        ve_num_phases=cfg.ve_num_phases,
        num_ve_banks=cfg.num_ve_banks,
        bos_token_id=cfg.bos_token_id,
        bfloat16_weights=cfg.bfloat16_weights,
        resid_scale=cfg.resid_scale,
        rope_base=cfg.rope_base,
        window_pattern=cfg.window_pattern,
        gamma_raw_init=cfg.gamma_raw_init,
        attn_cfg=Wave109BornAttnConfig(window_size=cfg.window_size, attn_mode=cfg.attn_mode, use_pallas=False),
        readout_cfg=Wave109JaxReadoutConfig(
            readout_mode=rc.readout_mode,
            d_model_ri=rc.d_model_ri,
            vocab_size=rc.vocab_size,
            vocab_pad=rc.vocab_pad,
            chunk_tokens=rc.chunk_tokens,
            head_vocab=rc.head_vocab,
            num_clusters=rc.num_clusters,
            cluster_cap=rc.cluster_cap,
            tail_dim=rc.tail_dim,
            bucket_tok_cap=rc.bucket_tok_cap,
            coinc_max=rc.coinc_max,
            coinc_fine_max=rc.coinc_fine_max,
            beta_max=rc.beta_max,
            beta_floor_ratio=rc.beta_floor_ratio,
            beta_slope=rc.beta_slope,
            enable_int8_ste=rc.enable_int8_ste,
        ),
    )


def init_wave114_cuda_model(
    w114_cfg: Wave114CudaModelConfig,
    seed: int = M1_SEED,
    device: torch.device | str = "cuda",
) -> Wave114CudaQuantumGPT:
    """Initialize `Wave114CudaQuantumGPT` from NumPy via `init_wave114_jax_params` (0 JAX runtime)."""
    w110_cfg = w114_cfg.base.base
    j109_cfg = build_w109_jax_cfg(w110_cfg)
    j110_cfg = Wave110JaxModelConfig(base=j109_cfg, skip_mode=w110_cfg.skip_mode, mtp_weight=w110_cfg.mtp_weight)
    j112_cfg = Wave112JaxModelConfig(
        base=j110_cfg,
        entangler_mode=w114_cfg.base.entangler_mode,
        wy_mode=w114_cfg.base.wy_mode,
    )
    j114_cfg = Wave114JaxModelConfig(base=j112_cfg, gate_mode=w114_cfg.gate_mode)
    params = init_wave114_jax_params(j114_cfg, seed=int(seed))
    aux = init_wave114_aux_state(j114_cfg)
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux is not None:
        for ak, av in aux.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    model = Wave114CudaQuantumGPT(w114_cfg).to(device)
    model.load_flat_jax_state_dict_(flat_sd, strict=True)
    return model


def build_model_and_flops(
    spec: BenchCaseSpec,
    device: torch.device,
) -> tuple[Wave110CudaQuantumGPT, Wave110CudaModelConfig, float]:
    """Instantiate `wave110` or `wave114` model on `device` and compute analytical `GF/tok`."""
    w110_cfg = build_w110_cuda_cfg(spec)
    j109_cfg = build_w109_jax_cfg(w110_cfg)
    batch_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    fl_dict = compute_wave109_analytical_flops_per_token(j109_cfg, int(spec.seq_len), batch_tokens)
    gf_per_tok = float(fl_dict.get("model_flops_per_tok", M1_6L512_ANALYTICAL_GF_PER_TOK * 1.0e9)) / 1.0e9

    if spec.model_kind == "wave110":
        model = init_wave110_cuda_model(w110_cfg, seed=int(spec.seed), device=device)
        return model, w110_cfg, gf_per_tok

    w114_cfg = Wave114CudaModelConfig(
        base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode="none", wy_mode="damped"),
        gate_mode="damped",
    )
    model = init_wave114_cuda_model(w114_cfg, seed=int(spec.seed), device=device)
    return model, w110_cfg, gf_per_tok


def apply_compile_mode(model: Wave110CudaQuantumGPT, compile_mode: str) -> None:
    """Apply `inner_only` (default leaf `@torch.compile`) or `per_block` (`blk.compile(dynamic=False)`)."""
    if compile_mode == "per_block":
        for blk_k in model.blocks:
            model.blocks[blk_k].compile(dynamic=False)


def run_hoisted_step(
    model: Wave110CudaQuantumGPT,
    opt: Wave110CudaRiemannianOptimizer,
    x_b: Tensor,
    y_b: Tensor,
    grad_accum: int,
) -> tuple[float, bool]:
    """Execute one hoisted `A2+S2` readout + `grad_accum` backward + optimizer step."""
    opt.zero_grad()
    ro_orig = model.readout.prepare_step_weights(torch.bfloat16, use_ste=False)
    ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
    loss_acc = 0.0
    for _ in range(int(grad_accum)):
        loss_t = model.forward_loss(x_b, y_b, False, False, ro_leaf)
        loss_acc += float(loss_t.detach().item())
        (loss_t / float(grad_accum)).backward()
    ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
    ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
    if ro_vals:
        torch.autograd.backward(ro_vals, ro_grads)
    step_info = opt.step()
    return loss_acc / float(grad_accum), bool(step_info.get("skipped", False))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (float(pct) / 100.0) * float(len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - float(lo)
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def inspect_block_graph_breaks(spec: BenchCaseSpec, device: torch.device) -> dict[str, Any]:
    """Run `torch._dynamo.explain` on windowed block `0` and global+WY block `3`."""
    torch._dynamo.reset()
    model, _w110_cfg, _gf = build_model_and_flops(spec, device)
    model.train()
    seq_p = M1_GRAPH_BREAK_PROBE_SEQ
    d_ri = 2 * M1_D_C
    d_h = M1_D_C // M1_N_HEADS
    x_in = torch.randn((1, seq_p, d_ri), device=device, dtype=torch.bfloat16, requires_grad=True)
    x0_in = torch.randn((1, seq_p, d_ri), device=device, dtype=torch.bfloat16)
    cos_4d = torch.ones((1, 1, seq_p, d_h), device=device, dtype=torch.bfloat16)
    sin_4d = torch.zeros((1, 1, seq_p, d_h), device=device, dtype=torch.bfloat16)
    doc_ids = torch.zeros((1, seq_p), device=device, dtype=torch.int32)
    ve_in = torch.randn((1, seq_p, d_ri), device=device, dtype=torch.bfloat16)

    report: dict[str, Any] = {}
    for blk_k, win_sz, ve_arg in (("0", M1_WINDOW_SIZE, ve_in), ("3", 0, None)):
        blk = model.blocks[blk_k]
        exp_out = torch._dynamo.explain(blk)(x_in, x0_in, (cos_4d, sin_4d, doc_ids, ve_arg), (win_sz, 1.0 / math.sqrt(6.0)))
        reasons = [str(r) for r in getattr(exp_out, "break_reasons", [])]
        report[f"block_{blk_k}"] = {
            "graph_count": int(getattr(exp_out, "graph_count", 0)),
            "graph_break_count": int(getattr(exp_out, "graph_break_count", 0)),
            "break_reasons": reasons[:8],
        }
    del model
    torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def measure_flop_counter_probe(spec: BenchCaseSpec, device: torch.device) -> dict[str, float | str]:
    """Measure eager `FlopCounterMode` FLOPs (`mb=1, T=2048`) for `mtp=0.0` and `mtp=0.20`."""
    results: dict[str, float | str] = {}
    for mtp_val, tag in ((0.0, "mtp0"), (0.20, "mtp20")):
        probe_spec = BenchCaseSpec(
            model_kind=spec.model_kind,
            compile_mode="inner_only",
            micro_batch=1,
            grad_accum=1,
            seq_len=spec.seq_len,
            mtp_weight=mtp_val,
            seed=spec.seed,
            run_flop_counter=False,
        )
        model, _cfg, _gf = build_model_and_flops(probe_spec, device)
        model.train()
        active_params = sum(p.numel() for p in model.parameters())
        tot_f, fwd_1, bwd_1, src = measure_model_step_flops(
            model,
            active_dense_params=active_params,
            seq_len=spec.seq_len,
            batch_tokens=spec.seq_len,
            vocab_size=M1_VOCAB_SYNTH_MAX,
        )
        results[f"flop_counter_{tag}_gf_per_tok"] = round(tot_f / float(spec.seq_len) / 1.0e9, 6)
        results[f"flop_counter_{tag}_fwd_gf_per_tok"] = round(fwd_1 / float(spec.seq_len) / 1.0e9, 6)
        results[f"flop_counter_{tag}_bwd_gf_per_tok"] = round(bwd_1 / float(spec.seq_len) / 1.0e9, 6)
        results[f"flop_counter_{tag}_source"] = src
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def _count_model_params(model: Wave110CudaQuantumGPT) -> tuple[int, int, int]:
    total_p = sum(p.numel() for p in model.parameters())
    readout_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("readout."))
    trunk_p = total_p - readout_p
    return total_p, trunk_p, readout_p


def _create_m1_logger(spec: BenchCaseSpec, total_p: int, gpu_name: str) -> StandardizedExperimentLogger:
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    target_tok_m = (float(spec.measure_steps) * float(step_tokens)) / 1.0e6
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="M1",
        plan_id="R1",
        task_domain="micro_verification",
        hypothesis_intent=(
            f"Establish local RTX 3090 50-step baseline floor for {spec.model_kind} "
            f"({spec.compile_mode}, mb={spec.micro_batch}, ga={spec.grad_accum})."
        ),
        architecture_summary=f"{spec.model_kind} 6Lx512 Pure-Ket ({spec.compile_mode})",
        hardware_budget=f"{gpu_name} (24GiB Local RTX 3090)",
        arch_family=f"{spec.model_kind}_pure_ket",
        batch_size=int(spec.micro_batch) * int(spec.grad_accum),
        seq_len=int(spec.seq_len),
        total_steps=int(spec.measure_steps),
        target_tokens_M=round(target_tok_m, 4),
        params_M=round(float(total_p) / 1.0e6, 3),
        active_dense_params_M=round(float(total_p) / 1.0e6, 3),
        embed_dim=M1_D_C,
        num_layers=M1_NUM_LAYERS,
        schedule="m1_bench_constant",
    )
    return StandardizedExperimentLogger(intent)


def execute_single_benchmark(spec: BenchCaseSpec) -> dict[str, Any]:
    """Run one isolated M1 RTX 3090 benchmark case and persist JSON + logger artifacts."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(spec.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)

    model, _cfg, analytical_gf_per_tok = build_model_and_flops(spec, device)
    total_p, trunk_p, readout_p = _count_model_params(model)
    logger = _create_m1_logger(spec, total_p, gpu_name)
    opt = Wave110CudaRiemannianOptimizer(model, d_c=M1_D_C, cfg=Wave110CudaOptimConfig())
    apply_compile_mode(model, spec.compile_mode)
    model.train()

    x_b = torch.randint(0, M1_VOCAB_SYNTH_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)
    y_b = torch.randint(0, M1_VOCAB_SYNTH_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)

    out: dict[str, Any] = {
        "run_key": run_key,
        "model_kind": spec.model_kind,
        "compile_mode": spec.compile_mode,
        "gpu_name": gpu_name,
        "micro_batch": int(spec.micro_batch),
        "grad_accum": int(spec.grad_accum),
        "seq_len": int(spec.seq_len),
        "step_tokens": step_tokens,
        "warmup_steps": int(spec.warmup_steps),
        "measure_steps": int(spec.measure_steps),
        "mtp_weight": float(spec.mtp_weight),
        "total_params": total_p,
        "trunk_params": trunk_p,
        "readout_params": readout_p,
        "analytical_gf_per_tok": round(analytical_gf_per_tok, 6),
        "oom": False,
    }

    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t_w0 = time.perf_counter()
        warmup_losses: list[float] = []
        for _ in range(int(spec.warmup_steps)):
            w_loss, _ = run_hoisted_step(model, opt, x_b, y_b, spec.grad_accum)
            warmup_losses.append(w_loss)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        warmup_s = time.perf_counter() - t_w0
        warmup_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        losses: list[float] = []
        skipped_steps = 0
        nan_inf_count = 0
        t_s0 = time.perf_counter()
        for step_i in range(1, int(spec.measure_steps) + 1):
            if device.type == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            else:
                e0 = e1 = None  # type: ignore[assignment]
            t_step0 = time.perf_counter()
            loss_val, skipped = run_hoisted_step(model, opt, x_b, y_b, spec.grad_accum)
            if device.type == "cuda":
                e1.record()
                events.append((e0, e1))
            if skipped:
                skipped_steps += 1
            if not math.isfinite(loss_val):
                nan_inf_count += 1
            losses.append(loss_val)
            approx_tps = float(step_tokens) / max(1.0e-6, time.perf_counter() - t_step0)
            if step_i == 1 or step_i % 10 == 0 or step_i == int(spec.measure_steps):
                logger.log_step(step_i, loss_val, approx_tps)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        steady_total_s = time.perf_counter() - t_s0

        if events:
            step_ms_list = [float(e0.elapsed_time(e1)) for e0, e1 in events]
        else:
            step_ms_list = [1000.0 * steady_total_s / float(spec.measure_steps)]

        steady_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        peak_bytes = max(warmup_peak_bytes, steady_peak_bytes)
        steady_tok_per_s = float(int(spec.measure_steps) * step_tokens) / max(1.0e-6, steady_total_s)
        achieved_tflops = steady_tok_per_s * analytical_gf_per_tok / 1000.0
        mfu_71_0_pct = 100.0 * achieved_tflops / M1_RTX3090_PEAK_BF16_TF_SPEC
        mfu_70_8_pct = 100.0 * achieved_tflops / M1_RTX3090_PEAK_BF16_TF_WRAPUP

        int8_res = measure_wave110_cuda_int8_reload_delta(
            model, x_b[:1, :M1_INT8_SLICE_SEQ], y_b[:1, :M1_INT8_SLICE_SEQ]
        )
        int8_delta = float(int8_res["int8_reload_max_delta"])

        out.update(
            {
                "warmup_s": round(warmup_s, 3),
                "steady_total_s": round(steady_total_s, 3),
                "steady_tok_per_s": round(steady_tok_per_s, 2),
                "step_ms_mean": round(statistics.mean(step_ms_list), 3),
                "step_ms_median": round(statistics.median(step_ms_list), 3),
                "step_ms_p95": round(_percentile(step_ms_list, 95.0), 3),
                "achieved_tflops": round(achieved_tflops, 3),
                "mfu_71_0_pct": round(mfu_71_0_pct, 3),
                "mfu_70_8_pct": round(mfu_70_8_pct, 3),
                "warmup_peak_vram_gb": round(float(warmup_peak_bytes) / M1_GB_DIVISOR, 3),
                "steady_peak_vram_gb": round(float(steady_peak_bytes) / M1_GB_DIVISOR, 3),
                "peak_vram_gb": round(float(peak_bytes) / M1_GB_DIVISOR, 3),
                "peak_vram_gib": round(float(peak_bytes) / M1_GIB_DIVISOR, 3),
                "skipped_steps": int(skipped_steps),
                "nan_inf_count": int(nan_inf_count),
                "warmup_initial_loss": round(warmup_losses[0], 4) if warmup_losses else 0.0,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "int8_reload_max_delta": int8_delta,
            }
        )

        del opt, model, x_b, y_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if spec.run_flop_counter:
            out.update(measure_flop_counter_probe(spec, device))
        if spec.check_graph_breaks:
            out["graph_breaks"] = inspect_block_graph_breaks(spec, device)

        logger.log_eval(
            int(spec.measure_steps),
            {
                "val_ce": float(losses[-1]),
                "tok_per_s": round(steady_tok_per_s, 1),
                "top1_acc": 0.0,
                "iso_err": 0.0,
            },
        )
        logger.finalize(extra_summary=out)
    except torch.OutOfMemoryError as exc:
        out["oom"] = True
        out["error"] = str(exc)
        logger.finalize(extra_summary=out)

    out_path = Path(spec.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[M1 Bench] {run_key} | oom={out['oom']} | "
        f"tok/s={out.get('steady_tok_per_s', 0.0)} | "
        f"MFU(71.0)={out.get('mfu_71_0_pct', 0.0)}% | "
        f"VRAM={out.get('peak_vram_gb', 0.0)}GB ({out.get('peak_vram_gib', 0.0)}GiB) | "
        f"warmup={out.get('warmup_s', 0.0)}s",
        flush=True,
    )
    return out


def merge_benchmark_jsons(json_paths: list[str], out_path_str: str) -> dict[str, Any]:
    """Merge per-run M1 benchmark JSON files into `.cache/m1_rtx3090_baseline_floor.json`."""
    runs: list[dict[str, Any]] = []
    for p_str in json_paths:
        p = Path(p_str)
        if p.is_file():
            runs.append(json.loads(p.read_text(encoding="utf-8")))
    valid_runs = [r for r in runs if not bool(r.get("oom", False))]
    best_w110 = max(
        (r for r in valid_runs if r.get("model_kind") == "wave110"),
        key=lambda r: float(r.get("steady_tok_per_s", 0.0)),
        default=None,
    )
    best_w114 = max(
        (r for r in valid_runs if r.get("model_kind") == "wave114"),
        key=lambda r: float(r.get("steady_tok_per_s", 0.0)),
        default=None,
    )
    payload: dict[str, Any] = {
        "benchmark": "m1_rtx3090_baseline_floor",
        "peak_bf16_tflops_spec": M1_RTX3090_PEAK_BF16_TF_SPEC,
        "peak_bf16_tflops_wrapup": M1_RTX3090_PEAK_BF16_TF_WRAPUP,
        "num_runs": len(runs),
        "best_wave110": best_w110,
        "best_wave114": best_w114,
        "runs": runs,
    }
    out_p = Path(out_path_str)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single M1 benchmark or JSON merge."""
    p = argparse.ArgumentParser(description="M1 Pure-Ket 6Lx512 RTX 3090 Baseline Floor Benchmark.")
    p.add_argument("--model-kind", type=str, default="wave110", choices=M1_VALID_MODEL_KINDS)
    p.add_argument("--compile-mode", type=str, default="inner_only", choices=M1_VALID_COMPILE_MODES)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=M1_SEQ_LEN)
    p.add_argument("--warmup", type=int, default=M1_WARMUP_STEPS)
    p.add_argument("--steps", type=int, default=M1_MEASURE_STEPS)
    p.add_argument("--mtp-weight", type=float, default=M1_MTP_WEIGHT_DEFAULT)
    p.add_argument("--seed", type=int, default=M1_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default=".cache/m1_rtx3090_baseline_floor.json")
    p.add_argument("--check-graph-breaks", action="store_true")
    p.add_argument("--skip-flop-counter", action="store_true")
    p.add_argument("--merge-jsons", nargs="*", default=[])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for M1 RTX 3090 benchmark."""
    ns = parse_args(argv)
    if ns.merge_jsons:
        merged = merge_benchmark_jsons(list(ns.merge_jsons), str(ns.json_out))
        print(f"[M1 Merge] Wrote {merged['num_runs']} runs to {ns.json_out}", flush=True)
        return 0
    spec = BenchCaseSpec(
        model_kind=str(ns.model_kind),
        compile_mode=str(ns.compile_mode),
        micro_batch=int(ns.micro_batch),
        grad_accum=int(ns.grad_accum),
        seq_len=int(ns.seq_len),
        warmup_steps=int(ns.warmup),
        measure_steps=int(ns.steps),
        mtp_weight=float(ns.mtp_weight),
        seed=int(ns.seed),
        run_key=str(ns.run_key),
        json_out=str(ns.json_out),
        check_graph_breaks=bool(ns.check_graph_breaks),
        run_flop_counter=not bool(ns.skip_flop_counter),
    )
    res = execute_single_benchmark(spec)
    if bool(res.get("oom", False)):
        return 0
    return 0 if (int(res.get("skipped_steps", 0)) == 0 and int(res.get("nan_inf_count", 0)) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
