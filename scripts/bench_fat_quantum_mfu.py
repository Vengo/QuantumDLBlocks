#!/usr/bin/env python3
"""Phase-0 Hard `>= 50%` BF16 MFU Gate & Roofline Micro-Benchmark (`Wave 95` / `EXPERIMENT_PLAN_115.md`).

Measures on the active CUDA GPU (using the exact `Roofline8xH100Projector` / `SpeedrunHarness`
`FlopCounterMode` FLOP & MFU methodology):
1. Bare `cuBLAS` BF16 GEMM silicon ceiling (`8192 x 4096 x 1024`).
2. `CompiledLeaderboardClassicalGPT` (`classical_modded_anchor`, `12L d=768`, `mb=8`, `B=65536`).
3. `FatQuantumSpeedrunGPT` (`12L` unlooped & `K=3` looped, `d_c=512`, `mb=8`, `B=65536`, BF16 & FP8 readout):
   - Measured BF16 MFU (`>= 50.0%` hard Phase-0 gate on `RTX 5060 Ti`).
   - Exact `torch._dynamo.explain` trunk graph break count (`== 0`).
   - Optimizer (`CompiledBatchedStiefelMuon` + fused `AdamW`) step share (`<= 5.0%`).
   - Optional operator-time breakdown via `torch.profiler` (`--profile-ops`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import count_active_dense_and_sparse_params
from qdlblocks.benchmarks.roofline_h100_projector import (
    measure_model_step_flops,
    resolve_gpu_hardware_spec,
)
from qdlblocks.models.compiled_leaderboard_classical_gpt import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    build_compiled_leaderboard_optimizers,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import FatQuantumConfig, FatQuantumSpeedrunGPT
from qdlblocks.optim.compiled_batched_polar_express import (
    FatQuantumOptConfig,
    build_fat_quantum_optimizers,
    wrap_fat_quantum_phases_,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_QUANTUM_MFU_TARGET_5060TI: float = 0.50
FAT_QUANTUM_MAX_OPT_FRAC: float = 0.05
FAT_QUANTUM_BENCH_SEQ_LEN: int = 1024
FAT_QUANTUM_BENCH_BATCH_TOKENS: int = 65_536
FAT_QUANTUM_BENCH_WARMUP_STEPS: int = 3
FAT_QUANTUM_BENCH_MEASURE_STEPS: int = 5
CUBLAS_CEILING_M: int = 8192
CUBLAS_CEILING_N: int = 4096
CUBLAS_CEILING_K: int = 1024
CUBLAS_CEILING_ITERS: int = 60


@dataclass(frozen=True)
class MfuBenchRow:
    """Single row in the Phase-0 MFU benchmark table."""

    variant: str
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


def measure_cublas_bf16_ceiling(device: torch.device) -> dict[str, float]:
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
    variant: str,
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    seq_len: int,
    micro_batch: int,
    batch_tokens: int,
    is_quantum: bool,
    profile_ops: bool = False,
) -> tuple[MfuBenchRow, str]:
    """Measure FlopCounterMode FLOPs, Dynamo graph breaks, steady step time, opt share, and BF16 MFU."""
    dev = next(model.parameters()).device
    hw = resolve_gpu_hardware_spec(torch.cuda.get_device_name(dev))
    grad_accum = max(1, batch_tokens // max(1, micro_batch * seq_len))
    eff_batch = micro_batch * seq_len * grad_accum

    bd = count_active_dense_and_sparse_params(model)
    total_flops, _, _, flop_source = measure_model_step_flops(model, bd.active_dense_params, seq_len, eff_batch)

    graph_breaks = 0
    if is_quantum and hasattr(model, "_run_ar_trunk_eager"):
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
                if hasattr(model, "forward_loss"):
                    loss, _ = model.forward_loss(x_mb, y_mb)  # type: ignore[operator]
                else:
                    _, loss = model(x_mb, targets=y_mb, return_logits=False)
                assert loss is not None
                (loss / float(grad_accum)).backward()

    def _run_opt() -> None:
        for opt in optimizers:
            opt.step()
        if is_quantum:
            wrap_fat_quantum_phases_(model)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(FAT_QUANTUM_BENCH_WARMUP_STEPS):
        _run_fwd_bwd()
        _run_opt()
    torch.cuda.synchronize(dev)

    fb_times: list[float] = []
    opt_times: list[float] = []
    for _ in range(FAT_QUANTUM_BENCH_MEASURE_STEPS):
        t0 = time.perf_counter()
        _run_fwd_bwd()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        _run_opt()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        fb_times.append((t1 - t0) * 1000.0)
        opt_times.append((t2 - t1) * 1000.0)

    prof_table = ""
    if profile_ops:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            _run_fwd_bwd()
            _run_opt()
            torch.cuda.synchronize(dev)
        prof_table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=18)

    fb_ms = sum(fb_times) / len(fb_times)
    opt_ms = sum(opt_times) / len(opt_times)
    step_ms = fb_ms + opt_ms
    opt_frac = opt_ms / max(1.0e-6, step_ms)
    tok_per_s = float(eff_batch) / (step_ms * 1.0e-3)
    achieved_tf = (total_flops / (step_ms * 1.0e-3)) / 1.0e12
    mfu = achieved_tf / max(1.0e-6, hw.peak_bf16_tflops)
    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
    passed = (mfu >= FAT_QUANTUM_MFU_TARGET_5060TI) and (graph_breaks == 0) and (opt_frac <= FAT_QUANTUM_MAX_OPT_FRAC)

    row = MfuBenchRow(
        variant=variant,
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
    return row, prof_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-0 Hard >= 50% BF16 MFU Gate (Wave 95 / Plan 115)")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=FAT_QUANTUM_BENCH_SEQ_LEN)
    parser.add_argument("--batch-tokens", type=int, default=FAT_QUANTUM_BENCH_BATCH_TOKENS)
    parser.add_argument("--complex-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-expansion", type=float, default=4.0)
    parser.add_argument("--include-fp8", action="store_true")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--profile-ops", action="store_true")
    parser.add_argument("--json-out", type=str, default=".cache/w95_phase0_mfu_gate.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Phase-0 MFU benchmark requires CUDA GPU.")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    cublas_info = measure_cublas_bf16_ceiling(dev)
    print(
        f"[Silicon Ceiling] {cublas_info['gpu_name']} | Spec BF16={cublas_info['spec_bf16_peak_tflops']:.1f} TF | "
        f"cuBLAS GEMM={cublas_info['cublas_achieved_tflops']:.2f} TF ({cublas_info['cublas_pct_of_spec']:.1f}%)",
        flush=True,
    )

    rows: list[MfuBenchRow] = []
    if not args.skip_classical:
        c_cfg = CompiledLeaderboardClassicalConfig(max_seq_len=args.seq_len)
        c_model = CompiledLeaderboardClassicalGPT(c_cfg).to(dev)
        c_muon, c_adam = build_compiled_leaderboard_optimizers(c_model)
        row_c, _ = _benchmark_single_model(
            "classical_modded_anchor", c_model, [c_muon, c_adam], args.seq_len, args.micro_batch, args.batch_tokens, False
        )
        rows.append(row_c)
        print(
            f"  -> {row_c.variant}: {100.0 * row_c.bf16_mfu:.2f}% BF16 MFU | "
            f"{row_c.achieved_tflops:.2f} TF/s | {row_c.tok_per_s:,.1f} tok/s | "
            f"opt={100.0 * row_c.opt_frac:.2f}% | VRAM={row_c.peak_vram_mib:.0f} MiB",
            flush=True,
        )
        del c_model, c_muon, c_adam
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    specs: list[tuple[str, FatQuantumConfig]] = [
        (
            "fat_quantum_12l_unlooped_bf16",
            FatQuantumConfig(
                complex_dim=args.complex_dim, num_heads=args.num_heads, topology_mode="unlooped",
                num_layers=12, mlp_expansion=args.mlp_expansion, max_seq_len=args.seq_len,
            ),
        ),
        (
            "fat_quantum_k3_looped_bf16",
            FatQuantumConfig(
                complex_dim=args.complex_dim, num_heads=args.num_heads, topology_mode="looped",
                prelude_layers=1, core_layers=3, coda_layers=1, num_loops=3,
                mlp_expansion=args.mlp_expansion, max_seq_len=args.seq_len,
            ),
        ),
    ]
    if args.include_fp8:
        specs.append(
            (
                "fat_quantum_12l_unlooped_fp8head",
                FatQuantumConfig(
                    complex_dim=args.complex_dim, num_heads=args.num_heads, topology_mode="unlooped",
                    num_layers=12, mlp_expansion=args.mlp_expansion, max_seq_len=args.seq_len, use_fp8_readout=True,
                ),
            )
        )

    prof_tables: dict[str, str] = {}
    for name, q_cfg in specs:
        q_model = FatQuantumSpeedrunGPT(q_cfg).to(dev)
        q_muon, q_adam = build_fat_quantum_optimizers(q_model, FatQuantumOptConfig(use_compile=True))
        row_q, p_tab = _benchmark_single_model(
            name, q_model, [q_muon, q_adam], args.seq_len, args.micro_batch, args.batch_tokens, True,
            profile_ops=args.profile_ops,
        )
        rows.append(row_q)
        print(
            f"  -> {row_q.variant}: {100.0 * row_q.bf16_mfu:.2f}% BF16 MFU | "
            f"{row_q.achieved_tflops:.2f} TF/s | {row_q.tok_per_s:,.1f} tok/s | "
            f"opt={100.0 * row_q.opt_frac:.2f}% | breaks={row_q.graph_breaks} | VRAM={row_q.peak_vram_mib:.0f} MiB",
            flush=True,
        )
        if p_tab:
            prof_tables[name] = p_tab
        del q_model, q_muon, q_adam
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    print("\n| Variant | Params (Tot/Act M) | Step ms (Opt %) | tok/s | TFLOP/s | BF16 MFU | Breaks | VRAM MiB | Gate |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        gate_str = "PASS" if r.passed_gate else "FAIL"
        print(
            f"| {r.variant} | {r.total_params_m:.1f}/{r.active_params_m:.1f} | "
            f"{r.step_ms:.1f} ({100.0 * r.opt_frac:.2f}%) | {r.tok_per_s:,.1f} | "
            f"{r.achieved_tflops:.2f} | **{100.0 * r.bf16_mfu:.2f}%** | {r.graph_breaks} | "
            f"{r.peak_vram_mib:.0f} | {gate_str} |"
        )

    for name, p_tab in prof_tables.items():
        print(f"\n--- torch.profiler ({name}) ---\n{p_tab}")

    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "cublas_ceiling": cublas_info,
        "mfu_target": FAT_QUANTUM_MFU_TARGET_5060TI,
        "max_opt_frac": FAT_QUANTUM_MAX_OPT_FRAC,
        "rows": [asdict(r) for r in rows],
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase-0 MFU report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
