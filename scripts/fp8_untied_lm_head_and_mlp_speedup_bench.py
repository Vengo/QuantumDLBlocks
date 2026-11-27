#!/usr/bin/env python3
"""Blackwell (`SM120`) `float8_e4m3fn` `lm_head` & Boson-MLP Speedup & Parity Benchmark (`Wave 81`).

Promoted from `Wave 80` (`EXPERIMENT_PLAN_100.md` -> `EXPERIMENT_PLAN_101.md`):
1. Audits `_FP8ScaledLinearFn` forward/backward cosine similarity vs `bfloat16`, Rule-9 single-pass
   backward dispatch count (`bwd_scaled_mm / fwd_scaled_mm == 2.0 <= 3.0`), and exact `50,257`-way
   probability normalization (`|sum P(v) - 1.0| < 1e-5`) under `50,304` Tensor-Core padding.
2. Benchmarks steady-state `tok/s`, `TFLOP/s`, and peak VRAM across `bf16_unpadded (50257)`,
   `bf16_padded (50304)`, `fp8_lm_head`, and `fp8_head_and_mlp` at $d \\in \\{384, 512\\}, T = 1024$.
3. Runs a controlled `FineWeb` Shard-1 validation convergence check comparing `bf16_padded`,
   `fp8_lm_head`, and `fp8_head_and_mlp`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.architecture_mechanistic_probes import evaluate_quick_ce_and_top1
from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    VALID_FINEWEB_VOCAB_SIZE,
    load_fineweb_token_slice,
)
from qdlblocks.benchmarks.wave80_scaling_runner import build_shard0_validation_packs
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import (
    Wave80ScaleVariantKind,
    get_wave80_scale_spec,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (
    W81_PADDED_VOCAB_SIZE,
    LinearPrecisionMode,
    Wave81AcceleratedConfig,
    _FP8ScaledLinearFn,
    build_wave81_accelerated_adapter,
)

PRECISION_MODES_ALL: tuple[LinearPrecisionMode, ...] = (
    "bf16_unpadded",
    "bf16_padded",
    "fp8_lm_head",
    "fp8_head_and_mlp",
)


class _ScaledMMCounter(TorchDispatchMode):
    """Count `aten._scaled_mm` dispatches inside `forward` and `backward` (Rule 9 audit)."""

    def __init__(self) -> None:
        super().__init__()
        self.scaled_mm_calls: int = 0

    def __torch_dispatch__(self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        if "_scaled_mm" in str(func):
            self.scaled_mm_calls += 1
        return func(*args, **(kwargs or {}))


def audit_fp8_kernel_parity_and_rule9(device: torch.device) -> dict[str, Any]:
    """Verify `_FP8ScaledLinearFn` cosine parity & `bwd/fwd == 2.0` single-pass backward (`<= 8` args)."""
    if device.type != "cuda":
        return {"skipped": True, "reason": "CUDA required for torch._scaled_mm"}

    torch.manual_seed(2026081)
    shapes = [
        ("lm_head_4096x768_to_50304", 4096, 768, W81_PADDED_VOCAB_SIZE),
        ("mlp_up_8192x1024_to_3072", 8192, 1024, 3072),
    ]
    shape_reports: list[dict[str, Any]] = []
    for name, m_rows, k_dim, n_out in shapes:
        x_ref = (torch.randn((m_rows, k_dim), device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        w_ref = (torch.randn((n_out, k_dim), device=device, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
        g_out = torch.randn((m_rows, n_out), device=device, dtype=torch.bfloat16) * 0.1

        y_ref = F.linear(x_ref, w_ref)
        (y_ref * g_out).sum().backward()
        assert x_ref.grad is not None and w_ref.grad is not None

        x_fp8 = x_ref.detach().clone().requires_grad_(True)
        w_fp8 = w_ref.detach().clone().requires_grad_(True)
        with _ScaledMMCounter() as fwd_cnt:
            y_fp8 = _FP8ScaledLinearFn.apply(x_fp8, w_fp8)
        loss_fp8 = (y_fp8 * g_out).sum()
        with _ScaledMMCounter() as bwd_cnt:
            loss_fp8.backward()
        assert x_fp8.grad is not None and w_fp8.grad is not None

        fwd_cos = float(F.cosine_similarity(y_ref.float().reshape(1, -1), y_fp8.float().reshape(1, -1)).item())
        gx_cos = float(F.cosine_similarity(x_ref.grad.float().reshape(1, -1), x_fp8.grad.float().reshape(1, -1)).item())
        gw_cos = float(F.cosine_similarity(w_ref.grad.float().reshape(1, -1), w_fp8.grad.float().reshape(1, -1)).item())
        ratio = float(bwd_cnt.scaled_mm_calls) / float(max(1, fwd_cnt.scaled_mm_calls))
        shape_reports.append(
            {
                "shape_id": name,
                "fwd_cosine_vs_bf16": round(fwd_cos, 6),
                "bwd_grad_x_cosine_vs_bf16": round(gx_cos, 6),
                "bwd_grad_w_cosine_vs_bf16": round(gw_cos, 6),
                "fwd_scaled_mm_calls": fwd_cnt.scaled_mm_calls,
                "bwd_scaled_mm_calls": bwd_cnt.scaled_mm_calls,
                "bwd_to_fwd_scaled_mm_ratio": round(ratio, 3),
                "rule9_pass": bool(fwd_cnt.scaled_mm_calls == 1 and bwd_cnt.scaled_mm_calls == 2),
            }
        )

    # Verify exact 50,257-way probability sum == 1.0 under 50,304 padding
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S2_D384_6L_T1024,
        precision_mode="fp8_head_and_mlp",
        compile_backbone=False,
    )
    adapter = build_wave81_accelerated_adapter(w81_cfg, device=device)
    idx_test = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE, (2, 128), device=device)
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = adapter.accel_model(idx_test, targets=None, return_logits=True)
    assert logits is not None
    probs = F.softmax(logits.float(), dim=-1)
    max_prob_sum_err = float((probs.sum(dim=-1) - 1.0).abs().amax().item())
    vocab_width_ok = logits.size(-1) == VALID_FINEWEB_VOCAB_SIZE
    del adapter
    torch.cuda.empty_cache()

    return {
        "shapes": shape_reports,
        "logits_vocab_dim": int(logits.size(-1)),
        "vocab_50257_exact_match": vocab_width_ok,
        "max_prob_sum_error": max_prob_sum_err,
        "all_rule9_and_parity_pass": all(
            r["rule9_pass"] and r["fwd_cosine_vs_bf16"] >= 0.998 and r["bwd_grad_x_cosine_vs_bf16"] >= 0.995
            for r in shape_reports
        )
        and vocab_width_ok
        and max_prob_sum_err < 1.0e-5,
    }


def benchmark_throughput_matrix(
    variants: list[Wave80ScaleVariantKind],
    warmup_steps: int,
    bench_steps: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Benchmark `tok/s`, `TFLOP/s`, and peak VRAM across precision modes (`<= 8` args)."""
    rows: list[dict[str, Any]] = []
    is_cuda = device.type == "cuda"

    for variant in variants:
        spec = get_wave80_scale_spec(variant)
        bsz = spec.effective_batch_size
        seq_len = spec.seq_len
        step_tok = bsz * seq_len
        xb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE, (bsz, seq_len), device=device)
        yb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE, (bsz, seq_len), device=device)
        baseline_tps: float | None = None

        for p_mode in PRECISION_MODES_ALL:
            if is_cuda:
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            w81_cfg = Wave81AcceleratedConfig(
                base_variant=variant,
                precision_mode=p_mode,
                rms_matched_schur=True,
                compile_backbone=True,
            )
            adapter = build_wave81_accelerated_adapter(w81_cfg, device=device)
            p_info = adapter.parameter_breakdown()
            tot_steps = warmup_steps + bench_steps

            for s in range(1, warmup_steps + 1):
                adapter.train_step(xb, yb, step=s, total_steps=tot_steps)
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for s in range(warmup_steps + 1, tot_steps + 1):
                adapter.train_step(xb, yb, step=s, total_steps=tot_steps)
            if is_cuda:
                torch.cuda.synchronize()
            dt = max(1.0e-6, time.perf_counter() - t0)

            tps = float(bench_steps * step_tok) / dt
            if baseline_tps is None:
                baseline_tps = tps
            vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
            )
            flops_per_tok = 6.0 * float(p_info["total_params"]) + 12.0 * spec.num_layers * (
                2.0 * spec.complex_dim
            ) * (0.5 * seq_len)
            tflops_s = (flops_per_tok * tps) / 1.0e12

            rec = {
                "variant": variant.value,
                "complex_dim": spec.complex_dim,
                "seq_len": seq_len,
                "precision_mode": p_mode,
                "total_params": p_info["total_params"],
                "tok_per_s": round(tps, 1),
                "speedup_vs_bf16_unpadded": round(tps / max(1.0, baseline_tps), 4),
                "realized_tflops_per_s": round(tflops_s, 2),
                "peak_vram_mb": round(vram_mb, 1),
                "hours_for_300m_tokens": round((300_000_000.0 / tps) / 3600.0, 2),
                "hours_for_900m_tokens": round((900_000_000.0 / tps) / 3600.0, 2),
            }
            rows.append(rec)
            print(
                f"  [{variant.value} | {p_mode:16s}] {tps:8,.1f} tok/s "
                f"({rec['speedup_vs_bf16_unpadded']:.3f}x) | {tflops_s:5.2f} TFLOP/s | "
                f"VRAM={vram_mb:7.1f} MB | 300M={rec['hours_for_300m_tokens']:.2f}h",
                flush=True,
            )
            del adapter
            if is_cuda:
                torch.cuda.empty_cache()

    return rows


def run_fineweb_fp8_convergence_check(
    steps: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Verify `bf16_padded` vs `fp8_lm_head` vs `fp8_head_and_mlp` Val CE parity (`<= 8` args)."""
    variant = Wave80ScaleVariantKind.S2_D384_6L_T1024
    spec = get_wave80_scale_spec(variant)
    bsz, seq_len = spec.effective_batch_size, spec.seq_len
    step_tok = bsz * seq_len
    val_packs = build_shard0_validation_packs()
    x_val, y_val = val_packs[seq_len]
    train_tokens = load_fineweb_token_slice(
        "fineweb_train_000001.bin", num_tokens=steps * step_tok + seq_len + 16
    )

    out: list[dict[str, Any]] = []
    for p_mode in ("bf16_padded", "fp8_lm_head", "fp8_head_and_mlp"):
        if device.type == "cuda":
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        w81_cfg = Wave81AcceleratedConfig(
            base_variant=variant,
            precision_mode=p_mode,
            rms_matched_schur=True,
            compile_backbone=True,
        )
        adapter = build_wave81_accelerated_adapter(
            w81_cfg, device=device, seed=1337, warmup_steps_override=20
        )
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(1, steps + 1):
            off = (step - 1) * step_tok
            sl = train_tokens[off : off + step_tok + 1]
            xb = sl[:-1].view(bsz, seq_len).to(device)
            yb = sl[1:].view(bsz, seq_len).to(device)
            last_loss = adapter.train_step(xb, yb, step=step, total_steps=steps)
        val_ce, val_top1 = evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=4)
        wall_s = time.perf_counter() - t0
        rec = {
            "precision_mode": p_mode,
            "steps": steps,
            "tokens_M": round((steps * step_tok) / 1.0e6, 4),
            "final_train_loss": round(last_loss, 5),
            "val_ce": round(val_ce, 5),
            "val_top1_acc": round(val_top1, 5),
            "wall_sec": round(wall_s, 2),
        }
        out.append(rec)
        print(
            f"  [Convergence {p_mode:16s}] steps={steps} | train={last_loss:.4f} | "
            f"val_ce={val_ce:.4f} | top1={val_top1*100:.2f}% ({wall_s:.1f}s)",
            flush=True,
        )
        del adapter
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--bench-steps", type=int, default=12)
    p.add_argument("--convergence-steps", type=int, default=120)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave81_fp8_speedup_and_parity.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    print(f"[fp8_untied_lm_head_and_mlp_speedup_bench] Running on {device}...")

    parity = audit_fp8_kernel_parity_and_rule9(device)
    throughput = benchmark_throughput_matrix(
        variants=[
            Wave80ScaleVariantKind.S2_D384_6L_T1024,
            Wave80ScaleVariantKind.S3_D512_6L_T1024,
        ],
        warmup_steps=args.warmup_steps,
        bench_steps=args.bench_steps,
        device=device,
    )
    convergence = (
        run_fineweb_fp8_convergence_check(args.convergence_steps, device)
        if args.convergence_steps > 0
        else []
    )

    payload = {
        "script": "fp8_untied_lm_head_and_mlp_speedup_bench.py",
        "wave_id": "W81",
        "plan_id": "EXPERIMENT_PLAN_101",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "kernel_parity_and_rule9": parity,
        "throughput_matrix": throughput,
        "convergence_parity": convergence,
        "status": "ok",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[fp8_untied_lm_head_and_mlp_speedup_bench] Saved -> {args.json_out}")


if __name__ == "__main__":
    main()
