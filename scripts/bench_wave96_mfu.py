#!/usr/bin/env python3
"""Stepwise `>= 50%` BF16 MFU Gate & Programmatic Quantum-Fidelity Verification (`Wave 96` / `Plan 116`).

Measures on the active CUDA GPU (following `SpeedrunHarness` / `Roofline8xH100Projector`):
1. Bare `cuBLAS` BF16 GEMM ceiling (`8192 x 4096 x 1024`).
2. Stepwise M1 Quantum Restoration MFU progression (`seq_len = 1024`, `batch_tokens = 65,536`, `mb = 8`):
   - `M1.0`: Wave 95 `FatQuantumSpeedrunGPT` (`12L d_c=512`) baseline parity anchor.
   - `M1.1`: + `Wave96BornGatedComplexMLP` (`0` `relu`, $U(1)$-equivariant).
   - `M1.2`: + `Wave96BipartiteMatrixEntangler` (`16x16 H=2`, plus `32x32 H=1` & McWeeny ablations).
   - `M1.3`: + `Wave96BornPOVMReadout` (`50,304`-col `p=2`, `0` `exp`/`tanh`/`softmax`).
   - `M1.4`: + `Wave96ChunkwiseCompactWYHouseholder` (`4` & `2` layers) + `Wave96KroneckerInt8ReadIn`
     across `12L` unlooped & `K=3` looped topologies.
3. Programmatic H2a–H2d fidelity & `StrictQuantumDispatchMode` checks (`0` Dynamo breaks,
   `0` `complex64`, `0` forbidden ops, `U(1)` equivariance, `rho_A` purity/entropy, Compact-WY
   non-commutativity, and `INT8_DELTA == 0.0`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import count_active_dense_and_sparse_params
from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.roofline_h100_projector import (
    measure_model_step_flops,
    resolve_gpu_hardware_spec,
)
from qdlblocks.benchmarks.wave96_speedrun_adapter import resolve_wave96_preset
from qdlblocks.layers.wave96_quantum_blocks import (
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96BornGatedComplexMLP,
    Wave96ChunkwiseCompactWYHouseholder,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import FatQuantumConfig, FatQuantumSpeedrunGPT
from qdlblocks.models.wave96_quantum_speedrun_gpt import Wave96QuantumConfig, Wave96QuantumSpeedrunGPT
from qdlblocks.optim.compiled_batched_polar_express import (
    FatQuantumOptConfig,
    build_fat_quantum_optimizers,
    wrap_fat_quantum_phases_,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, build_wave96_optimizers, wrap_wave96_phases_

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_MFU_TARGET_5060TI: float = 0.50
WAVE96_OPT_FRAC_MAX: float = 0.05
WAVE96_V75_MAX_VRAM_MIB: float = 14_848.0
WAVE96_BENCH_SEQ_LEN: int = 1024
WAVE96_BENCH_BATCH_TOKENS: int = 65_536
WAVE96_BENCH_WARMUP_STEPS: int = 3
WAVE96_BENCH_MEASURE_STEPS: int = 5
CUBLAS_CEILING_M: int = 8192
CUBLAS_CEILING_N: int = 4096
CUBLAS_CEILING_K: int = 1024
CUBLAS_CEILING_ITERS: int = 60
FIDELITY_U1_MAX_ERR_FP32: float = 1.0e-5
FIDELITY_U1_MAX_ERR_BF16: float = 2.0e-2
FIDELITY_PURITY_MAX: float = 1.0 - 1.0e-4
FIDELITY_ENTROPY_MIN: float = 0.05
FIDELITY_WY_NONCOMM_MIN: float = 1.0e-3
NON_ABLATION_VARIANTS: frozenset[str] = frozenset({
    "w95_baseline_12l_bf16",
    "w96_m1_1_born_mlp",
    "w96_m1_2_bipartite_16x16_h2",
    "w96_m1_3_born_povm_readout",
    "w96_m1_4_full_12l_wy2",
    "w96_m1_4_full_k3_looped",
})
V75_REQUIRED_VARIANTS: frozenset[str] = frozenset({
    "w96_m2_no_v75_baseline",
    "w96_m2_v75_12l_t1024",
    "w96_m2_v75_k3_t1024",
})


@dataclass(frozen=True)
class Wave96MfuRow:
    """Single row in the Wave 96 M1/M2 MFU & fidelity benchmark table."""

    stage: str
    variant: str
    seq_len: int
    total_params_m: float
    active_params_m: float
    micro_batch: int
    grad_accum: int
    batch_tokens: int
    fwd_bwd_tflops: float
    flop_source: str
    step_ms: float
    fwd_bwd_ms: float
    opt_ms: float
    opt_frac: float
    tok_per_s: float
    achieved_tflops: float
    bf16_mfu: float
    peak_vram_mib: float
    graph_breaks: int
    passed_gate: bool


def measure_cublas_bf16_ceiling(device: torch.device) -> dict[str, Any]:
    """Measure bare `cuBLAS` BF16 Tensor-Core GEMM ceiling on `device`."""
    a = torch.randn(CUBLAS_CEILING_M, CUBLAS_CEILING_K, device=device, dtype=torch.bfloat16)
    b = torch.randn(CUBLAS_CEILING_K, CUBLAS_CEILING_N, device=device, dtype=torch.bfloat16)
    for _ in range(10):
        _ = torch.mm(a, b)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(CUBLAS_CEILING_ITERS):
        _ = torch.mm(a, b)
    torch.cuda.synchronize(device)
    dt = max(1.0e-6, time.perf_counter() - t0)
    flops = 2.0 * CUBLAS_CEILING_M * CUBLAS_CEILING_N * CUBLAS_CEILING_K * CUBLAS_CEILING_ITERS
    achieved = (flops / dt) / 1.0e12
    hw = resolve_gpu_hardware_spec(torch.cuda.get_device_name(device))
    return {
        "gpu_name": hw.gpu_name,
        "spec_bf16_peak_tflops": hw.peak_bf16_tflops,
        "cublas_achieved_tflops": round(achieved, 2),
        "cublas_pct_of_spec": round(100.0 * achieved / max(1.0, hw.peak_bf16_tflops), 2),
    }


def _benchmark_single_model(
    stage: str,
    variant: str,
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    bench_meta: tuple[int, int, int, float, int, int],
) -> Wave96MfuRow:
    """Measure FlopCounterMode FLOPs, Dynamo graph breaks, steady step ms, opt share, and BF16 MFU."""
    seq_len, micro_batch, batch_tokens, mfu_target, warmup_steps, measure_steps = bench_meta
    dev = next(model.parameters()).device
    hw = resolve_gpu_hardware_spec(torch.cuda.get_device_name(dev))
    grad_accum = max(1, batch_tokens // max(1, micro_batch * seq_len))
    eff_batch = micro_batch * seq_len * grad_accum

    bd = count_active_dense_and_sparse_params(model)
    total_flops, _, _, flop_source = measure_model_step_flops(model, bd.active_dense_params, seq_len, eff_batch)
    if flop_source == "analytical_fallback" and isinstance(model, Wave96QuantumSpeedrunGPT):
        from dataclasses import replace as _dc_replace

        cpu_cfg = _dc_replace(
            model.cfg,
            max_seq_len=max(seq_len, int(model.cfg.max_seq_len)),
            bfloat16_weights=False,
            use_triton_attn=False,
            use_triton_ce=False,
        )
        cpu_m = Wave96QuantumSpeedrunGPT(cpu_cfg)
        total_flops, _, _, flop_source = measure_model_step_flops(cpu_m, bd.active_dense_params, seq_len, eff_batch)
        del cpu_m
        torch.cuda.empty_cache()

    graph_breaks = 0
    if hasattr(model, "_run_ar_trunk_eager"):
        torch._dynamo.reset()
        x_chk = torch.randint(0, 50257, (min(2, micro_batch), seq_len), device=dev, dtype=torch.long)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            expl = torch._dynamo.explain(model._run_ar_trunk_eager)(x_chk)  # type: ignore[arg-type]
        graph_breaks = int(expl.graph_break_count)
        del x_chk
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    if hasattr(model, "enable_compiled_backbone"):
        model.enable_compiled_backbone(dynamic=False)  # type: ignore[operator]

    x_mb = torch.randint(0, 50257, (micro_batch, seq_len), device=dev, dtype=torch.long)
    y_mb = torch.randint(0, 50257, (micro_batch, seq_len), device=dev, dtype=torch.long)

    def _run_fwd_bwd() -> None:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _ = model.forward_loss(x_mb, y_mb)  # type: ignore[operator]
                (loss / float(grad_accum)).backward()

    def _run_opt() -> None:
        for opt in optimizers:
            opt.step()
        if isinstance(model, Wave96QuantumSpeedrunGPT):
            wrap_wave96_phases_(model)
        else:
            wrap_fat_quantum_phases_(model)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(max(1, int(warmup_steps))):
        _run_fwd_bwd()
        _run_opt()
    torch.cuda.synchronize(dev)

    fb_times: list[float] = []
    opt_times: list[float] = []
    for _ in range(max(1, int(measure_steps))):
        t0 = time.perf_counter()
        _run_fwd_bwd()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        _run_opt()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        fb_times.append((t1 - t0) * 1000.0)
        opt_times.append((t2 - t1) * 1000.0)

    fb_ms = sum(fb_times) / len(fb_times)
    opt_ms = sum(opt_times) / len(opt_times)
    step_ms = fb_ms + opt_ms
    opt_frac = opt_ms / max(1.0e-6, step_ms)
    tok_per_s = float(eff_batch) / (step_ms * 1.0e-3)
    achieved_tf = (total_flops / (step_ms * 1.0e-3)) / 1.0e12
    mfu = achieved_tf / max(1.0e-6, hw.peak_bf16_tflops)
    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
    vram_ok = (peak_mib <= WAVE96_V75_MAX_VRAM_MIB) if stage == "M2.1" else True
    passed = (mfu >= float(mfu_target)) and (graph_breaks == 0) and (opt_frac <= WAVE96_OPT_FRAC_MAX) and vram_ok

    return Wave96MfuRow(
        stage=stage,
        variant=variant,
        seq_len=int(seq_len),
        total_params_m=round(bd.total_params / 1.0e6, 2),
        active_params_m=round(bd.active_dense_params / 1.0e6, 2),
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        batch_tokens=eff_batch,
        fwd_bwd_tflops=round(total_flops / 1.0e12, 3),
        flop_source=flop_source,
        step_ms=round(step_ms, 2),
        fwd_bwd_ms=round(fb_ms, 2),
        opt_ms=round(opt_ms, 2),
        opt_frac=round(opt_frac, 4),
        tok_per_s=round(tok_per_s, 1),
        achieved_tflops=round(achieved_tf, 2),
        bf16_mfu=round(mfu, 4),
        peak_vram_mib=round(peak_mib, 1),
        graph_breaks=graph_breaks,
        passed_gate=passed,
    )


def _swap_fat_mlp_and_entangler(
    model: FatQuantumSpeedrunGPT,
    use_bipartite: bool,
    bipartite_dim: int = 16,
    use_mcweeny: bool = False,
) -> FatQuantumSpeedrunGPT:
    """Build M1.1 (+BornMLP) and M1.2 (+Bipartite) ablation models from Wave 95 anchor."""
    dev = next(model.parameters()).device
    for blk in model.blocks:
        blk.mlp = Wave96BornGatedComplexMLP(blk.complex_dim, mlp_expansion=4.0, bfloat16_weights=True).to(dev)  # type: ignore[assignment]
        if use_bipartite:
            h_mat = blk.complex_dim // (bipartite_dim * bipartite_dim) if blk.complex_dim % (bipartite_dim * bipartite_dim) == 0 else 1
            b_cfg = Wave96BipartiteConfig(
                d_c=blk.complex_dim, mat_dim=bipartite_dim, num_mat_heads=h_mat, use_mcweeny=use_mcweeny
            )
            blk.entangler = Wave96BipartiteMatrixEntangler(b_cfg).to(dev)  # type: ignore[assignment]
        else:
            blk.entangler = None
    return model


def _build_stage_specs(seq_len: int, stage_arg: str) -> list[tuple[str, str, Any]]:
    """Return ordered `(stage, variant, builder_fn)` list for `--stage`."""
    st = stage_arg.lower()
    want_all = st == "all"
    specs: list[tuple[str, str, Any]] = []

    if want_all or st == "m1.0":
        specs.append(
            (
                "M1.0",
                "w95_baseline_12l_bf16",
                lambda dev: FatQuantumSpeedrunGPT(
                    FatQuantumConfig(complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12, max_seq_len=seq_len)
                ).to(dev),
            )
        )
    if want_all or st == "m1.1":
        specs.append(
            (
                "M1.1",
                "w96_m1_1_born_mlp",
                lambda dev: _swap_fat_mlp_and_entangler(
                    FatQuantumSpeedrunGPT(
                        FatQuantumConfig(complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12, max_seq_len=seq_len)
                    ).to(dev),
                    use_bipartite=False,
                ),
            )
        )
    if want_all or st == "m1.2":
        specs.append(
            (
                "M1.2",
                "w96_m1_2_bipartite_16x16_h2",
                lambda dev: _swap_fat_mlp_and_entangler(
                    FatQuantumSpeedrunGPT(
                        FatQuantumConfig(complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12, max_seq_len=seq_len)
                    ).to(dev),
                    use_bipartite=True,
                    bipartite_dim=16,
                    use_mcweeny=False,
                ),
            )
        )
        if want_all:
            specs.append(
                (
                    "M1.2",
                    "w96_m1_2_bipartite_16x16_mcw",
                    lambda dev: _swap_fat_mlp_and_entangler(
                        FatQuantumSpeedrunGPT(
                            FatQuantumConfig(complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12, max_seq_len=seq_len)
                        ).to(dev),
                        use_bipartite=True,
                        bipartite_dim=16,
                        use_mcweeny=True,
                    ),
                )
            )
            specs.append(
                (
                    "M1.2",
                    "w96_m1_2_bipartite_32x32_h1",
                    lambda dev: _swap_fat_mlp_and_entangler(
                        FatQuantumSpeedrunGPT(
                            FatQuantumConfig(complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12, max_seq_len=seq_len)
                        ).to(dev),
                        use_bipartite=True,
                        bipartite_dim=32,
                        use_mcweeny=False,
                    ),
                )
            )
    if want_all or st == "m1.3":
        specs.append(
            (
                "M1.3",
                "w96_m1_3_born_povm_readout",
                lambda dev: Wave96QuantumSpeedrunGPT(
                    Wave96QuantumConfig(
                        complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12,
                        max_seq_len=seq_len, use_compact_wy=False,
                    )
                ).to(dev),
            )
        )
    if want_all or st == "m1.4":
        specs.append(
            (
                "M1.4",
                "w96_m1_4_full_12l_wy2",
                lambda dev: Wave96QuantumSpeedrunGPT(
                    Wave96QuantumConfig(
                        complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12,
                        max_seq_len=seq_len, use_compact_wy=True, compact_wy_layers=(3, 9),
                    )
                ).to(dev),
            )
        )
        specs.append(
            (
                "M1.4",
                "w96_m1_4_full_12l_wy4",
                lambda dev: Wave96QuantumSpeedrunGPT(
                    Wave96QuantumConfig(
                        complex_dim=512, num_heads=8, topology_mode="unlooped", num_layers=12,
                        max_seq_len=seq_len, use_compact_wy=True, compact_wy_layers=(2, 5, 8, 10),
                    )
                ).to(dev),
            )
        )
        specs.append(
            (
                "M1.4",
                "w96_m1_4_full_k3_looped",
                lambda dev: Wave96QuantumSpeedrunGPT(
                    Wave96QuantumConfig(
                        complex_dim=512, num_heads=8, topology_mode="looped",
                        prelude_layers=1, core_layers=3, coda_layers=1, num_loops=3,
                        max_seq_len=seq_len, use_compact_wy=True,
                    )
                ).to(dev),
            )
        )
    return specs


def run_programmatic_fidelity_checks(device: torch.device) -> dict[str, Any]:
    """Run programmatic H2a–H2d & `StrictQuantumDispatchMode` checks on CUDA/CPU (`0` `.item()`)."""
    torch.manual_seed(96)
    theta = 0.73
    c_th, s_th = math.cos(theta), math.sin(theta)

    # H2a: U(1) phase equivariance in true fp32 (TF32 disabled) & bfloat16
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        mlp_f32 = Wave96BornGatedComplexMLP(64, mlp_expansion=4.0, bfloat16_weights=False).to(device)
        xr = torch.randn(2, 16, 64, device=device)
        xi = torch.randn(2, 16, 64, device=device)
        y = mlp_f32(torch.cat((xr, xi), dim=-1))
        yr, yi = y.chunk(2, dim=-1)
        rx = torch.cat((c_th * xr - s_th * xi, c_th * xi + s_th * xr), dim=-1)
        ry = mlp_f32(rx)
        ryr, ryi = ry.chunk(2, dim=-1)
        u1_err_fp32 = max(
            float((ryr - (c_th * yr - s_th * yi)).abs().max()),
            float((ryi - (c_th * yi + s_th * yr)).abs().max()),
        )

        mlp_bf16 = Wave96BornGatedComplexMLP(64, mlp_expansion=4.0, bfloat16_weights=True).to(device=device, dtype=torch.bfloat16)
        yb = mlp_bf16(torch.cat((xr.bfloat16(), xi.bfloat16()), dim=-1)).float()
        ybr, ybi = yb.chunk(2, dim=-1)
        ryb = mlp_bf16(rx.bfloat16()).float()
        rybr, rybi = ryb.chunk(2, dim=-1)
        u1_err_bf16 = max(
            float((rybr - (c_th * ybr - s_th * ybi)).abs().max()),
            float((rybi - (c_th * ybi + s_th * ybr)).abs().max()),
        )
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # H2c: Compact-WY non-commutativity
    with torch.no_grad():
        wy = Wave96ChunkwiseCompactWYHouseholder(64, head_dim=32, bfloat16_weights=False).to(device)
        x_wy = torch.randn(1, 16, 128, device=device)
        wy_a = wy(x_wy)
        wy_b = wy(x_wy.flip(1)).flip(1)
        wy_noncomm = float((wy_a - wy_b).abs().max())

    # H2b + H2d + StrictQuantumDispatchMode on tiny Wave96QuantumSpeedrunGPT
    tiny_cfg = Wave96QuantumConfig(
        complex_dim=64, num_heads=4, num_phases=32, topology_mode="unlooped",
        num_layers=4, bipartite_dim=8, householder_dim=32, compact_wy_layers=(2,),
        mlp_expansion=2.0, window_size=32, max_seq_len=128, vocab_size=256,
        valid_vocab_size=250, bos_token_id=249, mask_token_id=250,
        readout_chunk_tokens=32, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    model = Wave96QuantumSpeedrunGPT(tiny_cfg).to(device)
    idx = torch.randint(0, 249, (2, 32), device=device)
    y_t = torch.randint(0, 249, (2, 32), device=device)

    with StrictQuantumDispatchMode() as mode:
        loss, _ = model.forward_loss(idx, y_t)
        loss.backward()
        _ = model.generate_parallel_blocks_kv_cached(idx[:, :8], num_blocks=1, block_size=8, decode_steps=2)
    forbidden = mode.forbidden_hits()
    complex_allocs = len(mode.complex_alloc_ops)

    rdm_stats = model.audit_bipartite_entanglement(idx)
    purity_a = float(rdm_stats["mean_purity_a"])
    entropy_a = float(rdm_stats["mean_entropy_a"])

    with torch.no_grad():
        model.eval()
        f1 = model.extract_readout_features(idx)
        codes = model.export_int8_phases()
        model.read_in.phase_table.phase_fp32.add_(3.14)
        model.load_int8_phases_(codes)
        f2 = model.extract_readout_features(idx)
        int8_delta = float((f1 - f2).abs().max())

    h2_pass = (
        u1_err_fp32 < FIDELITY_U1_MAX_ERR_FP32
        and u1_err_bf16 < FIDELITY_U1_MAX_ERR_BF16
        and purity_a < FIDELITY_PURITY_MAX
        and entropy_a > FIDELITY_ENTROPY_MIN
        and wy_noncomm > FIDELITY_WY_NONCOMM_MIN
        and int8_delta == 0.0
        and len(forbidden) == 0
        and complex_allocs == 0
    )
    return {
        "u1_equivariance_err_fp32": u1_err_fp32,
        "u1_equivariance_err_bf16": u1_err_bf16,
        "bipartite_mean_purity_a": purity_a,
        "bipartite_mean_entropy_a": entropy_a,
        "compact_wy_noncommutativity": wy_noncomm,
        "int8_delta": int8_delta,
        "strict_forbidden_hits": forbidden,
        "complex_alloc_ops": complex_allocs,
        "passed": bool(h2_pass),
    }


def _build_v75_stage_specs() -> list[tuple[str, str, int, int, Any]]:
    """Return ordered `(stage, variant, seq_len, micro_batch, builder_fn)` for `--stage v75`."""
    return [
        (
            "M2.1",
            "w96_m2_no_v75_baseline",
            1024,
            8,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("unlooped_12l_d512_no_v75", 1024)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_12l_t512",
            512,
            16,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("unlooped_12l_d512", 512)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_12l_t1024",
            1024,
            8,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("unlooped_12l_d512", 1024)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_12l_t2048_mb4",
            2048,
            4,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("unlooped_12l_d512", 2048)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_12l_t2048_mb2",
            2048,
            2,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("unlooped_12l_d512", 2048)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_k3_t1024",
            1024,
            8,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("looped_k3_d512", 1024)).to(dev),
        ),
        (
            "M2.1",
            "w96_m2_v75_k3_t2048_mb4",
            2048,
            4,
            lambda dev: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("looped_k3_d512", 2048)).to(dev),
        ),
    ]


def _run_one_mfu_spec(
    spec: tuple[str, str, int, int, Any],
    dev: torch.device,
    args_meta: tuple[int, float, int, int],
) -> Wave96MfuRow:
    """Instantiate model/optimizers for one benchmark row and handle OOM gracefully."""
    stage, variant, row_seq, row_mb, builder = spec
    batch_tokens, mfu_target, warmup_steps, measure_steps = args_meta
    bench_meta = (row_seq, row_mb, batch_tokens, mfu_target, warmup_steps, measure_steps)
    model: torch.nn.Module | None = None
    muon_opt: torch.optim.Optimizer | None = None
    adam_opt: torch.optim.Optimizer | None = None
    try:
        model = builder(dev)
        if isinstance(model, Wave96QuantumSpeedrunGPT):
            muon_opt, adam_opt = build_wave96_optimizers(model, Wave96OptConfig(use_compile=True))
        elif stage == "M1.0":
            muon_opt, adam_opt = build_fat_quantum_optimizers(model, FatQuantumOptConfig(use_compile=True))
        else:
            muon_opt, adam_opt = build_wave96_optimizers(model, Wave96OptConfig(use_compile=True))
        row = _benchmark_single_model(stage, variant, model, [muon_opt, adam_opt], bench_meta)
    except torch.OutOfMemoryError:
        grad_accum = max(1, batch_tokens // max(1, row_mb * row_seq))
        row = Wave96MfuRow(
            stage=stage,
            variant=variant,
            seq_len=row_seq,
            total_params_m=0.0,
            active_params_m=0.0,
            micro_batch=row_mb,
            grad_accum=grad_accum,
            batch_tokens=row_mb * row_seq * grad_accum,
            fwd_bwd_tflops=0.0,
            flop_source="oom",
            step_ms=0.0,
            fwd_bwd_ms=0.0,
            opt_ms=0.0,
            opt_frac=1.0,
            tok_per_s=0.0,
            achieved_tflops=0.0,
            bf16_mfu=0.0,
            peak_vram_mib=99999.0,
            graph_breaks=-1,
            passed_gate=False,
        )
    finally:
        del model, muon_opt, adam_opt
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    print(
        f"  [{row.stage}] {row.variant} (T={row.seq_len}, mb={row.micro_batch}): "
        f"{100.0 * row.bf16_mfu:.2f}% BF16 MFU | {row.achieved_tflops:.2f} TF/s | "
        f"{row.tok_per_s:,.1f} tok/s | opt={100.0 * row.opt_frac:.2f}% | "
        f"breaks={row.graph_breaks} | VRAM={row.peak_vram_mib:.0f} MiB | "
        f"{'PASS' if row.passed_gate else 'FAIL'}",
        flush=True,
    )
    return row


def _evaluate_gate_summary(stage_arg: str, rows: list[Wave96MfuRow], fidelity: dict[str, Any]) -> tuple[Wave96MfuRow, bool]:
    """Select primary row and evaluate stage pass criteria."""
    if stage_arg.lower() == "v75":
        by_name = {r.variant: r for r in rows}
        req_ok = all(by_name[k].passed_gate for k in V75_REQUIRED_VARIANTS if k in by_name)
        t512 = by_name.get("w96_m2_v75_12l_t512")
        t512_ok = True if t512 is None else (
            t512.graph_breaks == 0 and t512.opt_frac <= WAVE96_OPT_FRAC_MAX and t512.peak_vram_mib <= WAVE96_V75_MAX_VRAM_MIB
        )
        t2048_12l_ok = any(
            by_name[k].passed_gate for k in ("w96_m2_v75_12l_t2048_mb4", "w96_m2_v75_12l_t2048_mb2") if k in by_name
        )
        t2048_k3_ok = any(
            by_name[k].passed_gate for k in ("w96_m2_v75_k3_t2048_mb4", "w96_m2_v75_k3_t2048_mb2") if k in by_name
        )
        primary = by_name.get("w96_m2_v75_12l_t1024", rows[-1])
        return primary, bool(fidelity["passed"]) and req_ok and t512_ok and t2048_12l_ok and t2048_k3_ok

    m14_rows = [r for r in rows if r.stage == "M1.4"]
    primary = next(
        (r for r in m14_rows if "12l_wy4" in r.variant and r.passed_gate),
        next(
            (r for r in m14_rows if "12l_wy2" in r.variant and r.passed_gate),
            next((r for r in reversed(m14_rows) if r.passed_gate), rows[-1]),
        ),
    )
    required_rows = [r for r in rows if r.variant in NON_ABLATION_VARIANTS]
    passed_required = all(r.passed_gate for r in required_rows) if required_rows else bool(primary.passed_gate)
    return primary, bool(fidelity["passed"]) and bool(primary.passed_gate) and passed_required


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 96 M1/M2 Stepwise >=50% BF16 MFU & Fidelity Gate")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "m1.0", "m1.1", "m1.2", "m1.3", "m1.4", "v75"],
    )
    parser.add_argument("--seq-len", type=int, default=WAVE96_BENCH_SEQ_LEN)
    parser.add_argument("--batch-tokens", type=int, default=WAVE96_BENCH_BATCH_TOKENS)
    parser.add_argument("--micro-batch", "--micro-batch-size", dest="micro_batch", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=WAVE96_BENCH_WARMUP_STEPS)
    parser.add_argument("--measure-steps", type=int, default=WAVE96_BENCH_MEASURE_STEPS)
    parser.add_argument("--mfu-target", type=float, default=WAVE96_MFU_TARGET_5060TI)
    parser.add_argument("--json-out", type=str, default=".cache/w96_m1_mfu_gate.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Wave 96 M1/M2 MFU gate requires a CUDA GPU.")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    cublas_info = measure_cublas_bf16_ceiling(dev)
    print(
        f"[Silicon Ceiling] {cublas_info['gpu_name']} | Spec BF16={cublas_info['spec_bf16_peak_tflops']:.1f} TF | "
        f"cuBLAS GEMM={cublas_info['cublas_achieved_tflops']:.2f} TF ({cublas_info['cublas_pct_of_spec']:.1f}%)",
        flush=True,
    )

    fidelity = run_programmatic_fidelity_checks(dev)
    print(
        f"[Fidelity Gate H2a-H2d] pass={fidelity['passed']} | U1_fp32={fidelity['u1_equivariance_err_fp32']:.2e} | "
        f"U1_bf16={fidelity['u1_equivariance_err_bf16']:.2e} | purity={fidelity['bipartite_mean_purity_a']:.4f} | "
        f"S(rhoA)={fidelity['bipartite_mean_entropy_a']:.3f} | WY_nc={fidelity['compact_wy_noncommutativity']:.3f} | "
        f"INT8_DELTA={fidelity['int8_delta']:.1f} | forbidden={len(fidelity['strict_forbidden_hits'])}",
        flush=True,
    )

    args_meta = (int(args.batch_tokens), float(args.mfu_target), int(args.warmup_steps), int(args.measure_steps))
    rows: list[Wave96MfuRow] = []
    if args.stage.lower() == "v75":
        for spec in _build_v75_stage_specs():
            row = _run_one_mfu_spec(spec, dev, args_meta)
            rows.append(row)
            if row.variant == "w96_m2_v75_k3_t2048_mb4" and not row.passed_gate:
                k3_mb2 = (
                    "M2.1",
                    "w96_m2_v75_k3_t2048_mb2",
                    2048,
                    2,
                    lambda d: Wave96QuantumSpeedrunGPT(resolve_wave96_preset("looped_k3_d512", 2048)).to(d),
                )
                rows.append(_run_one_mfu_spec(k3_mb2, dev, args_meta))
    else:
        for stage, variant, builder in _build_stage_specs(int(args.seq_len), args.stage):
            rows.append(_run_one_mfu_spec((stage, variant, int(args.seq_len), int(args.micro_batch), builder), dev, args_meta))

    primary, passed_all = _evaluate_gate_summary(args.stage, rows, fidelity)

    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "bf16_mfu": primary.bf16_mfu,
        "graph_breaks": primary.graph_breaks,
        "opt_frac": primary.opt_frac,
        "primary_variant": primary.variant,
        "mfu_target": float(args.mfu_target),
        "max_opt_frac": WAVE96_OPT_FRAC_MAX,
        "max_vram_mib": WAVE96_V75_MAX_VRAM_MIB,
        "passed_all_gates": passed_all,
        "cublas_ceiling": cublas_info,
        "fidelity_checks": fidelity,
        "rows": [asdict(r) for r in rows],
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Wave 96 MFU gate -> {out_p} (primary={primary.variant}, passed={passed_all})", flush=True)
    if not passed_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
