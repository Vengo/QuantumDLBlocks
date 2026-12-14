#!/usr/bin/env python3
"""Stage 1 Compile, Invariants & RTX 3090 MFU Benchmark for Option 2.5 Purified Rank-r Highway.

When to Use This Script:
- Verify zero `torch.compile(dynamic=False)` graph breaks (`torch._dynamo.explain` and
  `TORCH_LOGS="graph_breaks"`), exact `||Psi_t||_F == 1.0` Frobenius invariant, Layer-0 purity
  `Tr(rho^2) in [0.55, 0.75]`, zero `NaN`/`Inf` gradients, and steady-state 50-step `tok/s`,
  peak VRAM (`GB` & `GiB`), and RTX 3090 BF16 MFU (`71.0` TFLOP/s peak) at `L=6, D=512, B=8, T=2048`.
- Compares analytical `3 * fwd` model FLOPs against `FlopCounterMode` executed FLOPs and
  emits Gate-G5 compliant `StandardizedExperimentLogger` logs & JSON summaries.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.roofline_h100_projector import measure_model_step_flops  # noqa: E402
from qdlblocks.layers.option25_hybrid_nonlinearities import NonlinearityMode  # noqa: E402
from qdlblocks.models.option25_purified_highway_gpt import (  # noqa: E402
    OPTION25_DEFAULT_BOS_TOKEN_ID,
    OPTION25_DEFAULT_MAX_SEQ_LEN,
    OPTION25_DEFAULT_NUM_LAYERS,
    OPTION25_DEFAULT_VALID_VOCAB_SIZE,
    OPTION25_DEFAULT_VOCAB_SIZE,
    Option25PurifiedHighwayConfig,
    Option25PurifiedHighwayGPT,
    build_option25_optimizer,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with R2 / R3 RTX 3090 Stage 1 Specification
# ==============================================================================
STAGE1_RTX3090_PEAK_BF16_TF: float = 71.0
STAGE1_NUM_LAYERS: int = OPTION25_DEFAULT_NUM_LAYERS
STAGE1_D_MODEL: int = 512
STAGE1_NUM_HEADS: int = 8
STAGE1_DEFAULT_RANK: int = 2
STAGE1_SEQ_LEN: int = OPTION25_DEFAULT_MAX_SEQ_LEN
STAGE1_MICRO_BATCH: int = 8
STAGE1_GRAD_ACCUM: int = 1
STAGE1_WARMUP_STEPS: int = 5
STAGE1_MEASURE_STEPS: int = 50
STAGE1_SYNTH_VOCAB_MAX: int = 50_256
STAGE1_GRAPH_BREAK_SEQ: int = 256
STAGE1_SEED: int = 1337
STAGE1_GB_DIVISOR: float = 1.0e9
STAGE1_GIB_DIVISOR: float = float(1024 ** 3)
STAGE1_GRAD_CHECKPOINT_EVERY: int = 1
STAGE1_READOUT_SLICE_TOKENS: int = 1024


@dataclass(frozen=True)
class Stage1BenchSpec:
    """Frozen specification for a single Option 2.5 Stage 1 RTX 3090 benchmark run."""

    nonlinearity_mode: NonlinearityMode = "pure_quantum"
    rank: int = STAGE1_DEFAULT_RANK
    micro_batch: int = STAGE1_MICRO_BATCH
    grad_accum: int = STAGE1_GRAD_ACCUM
    seq_len: int = STAGE1_SEQ_LEN
    warmup_steps: int = STAGE1_WARMUP_STEPS
    measure_steps: int = STAGE1_MEASURE_STEPS
    compile_blocks: bool = True
    use_grad_checkpoint: bool = True
    grad_checkpoint_every: int = STAGE1_GRAD_CHECKPOINT_EVERY
    readout_slice_tokens: int = STAGE1_READOUT_SLICE_TOKENS
    use_conv: bool = True
    check_graph_breaks: bool = True
    run_flop_counter: bool = True
    seed: int = STAGE1_SEED
    run_key: str = ""
    json_out: str = ".cache/option25_stage1_bench.json"

    def resolved_run_key(self) -> str:
        if str(self.run_key).strip():
            return str(self.run_key).strip()
        comp_tag = "compiled" if self.compile_blocks else "eager"
        if not self.use_grad_checkpoint:
            ckpt_tag = "nockpt"
        elif int(self.grad_checkpoint_every) > 1:
            ckpt_tag = f"ckpt{int(self.grad_checkpoint_every)}"
        else:
            ckpt_tag = "ckpt"
        return f"op25_s1_{self.nonlinearity_mode}_r{self.rank}_{comp_tag}_{ckpt_tag}_mb{self.micro_batch}"


def build_stage1_model_cfg(spec: Stage1BenchSpec) -> Option25PurifiedHighwayConfig:
    """Build Option 2.5 `6L x 512` Stage 1 configuration."""
    return Option25PurifiedHighwayConfig(
        vocab_size=OPTION25_DEFAULT_VOCAB_SIZE,
        valid_vocab_size=OPTION25_DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=OPTION25_DEFAULT_BOS_TOKEN_ID,
        num_layers=STAGE1_NUM_LAYERS,
        d_model=STAGE1_D_MODEL,
        num_heads=STAGE1_NUM_HEADS,
        rank=int(spec.rank),
        max_seq_len=int(spec.seq_len),
        nonlinearity_mode=spec.nonlinearity_mode,
        use_conv=bool(spec.use_conv),
        readout_slice_tokens=int(spec.readout_slice_tokens),
        use_grad_checkpoint=bool(spec.use_grad_checkpoint),
        grad_checkpoint_every=int(spec.grad_checkpoint_every),
    )


def compute_option25_analytical_gf_per_tok(cfg: Option25PurifiedHighwayConfig, seq_len: int) -> float:
    """Compute analytical dense GEMM model FLOPs/token (`3 * fwd`, in GFLOPs/tok)."""
    d_m = float(cfg.d_model)
    n_h = float(cfg.num_heads)
    d_h = d_m / n_h
    r_f = float(cfg.rank)
    c_sz = float(cfg.chunk_size)
    n_attn = sum(1 for k in range(cfg.num_layers) if (k % 4 == 3 or (cfg.last_layer_attn and k == cfg.num_layers - 1)))
    n_kraus = cfg.num_layers - n_attn

    # Complex linear = 4 real D x D GEMMs -> 8 D^2 FLOPs/tok/beam
    qkv_o_flops = 4.0 * 8.0 * d_m * d_m
    kraus_flops = qkv_o_flops + 8.0 * d_m * d_m + (64.0 * n_h * c_sz * d_h)
    attn_flops = qkv_o_flops + 6.0 * float(seq_len) * d_m
    raw_hid = max(32, int(round(2.0 * d_m * float(cfg.mlp_expansion))))
    d_hid = float(((raw_hid + 127) // 128) * 128)
    mlp_flops = float(cfg.num_layers) * (3.0 * 2.0 * (2.0 * d_m) * d_hid)

    trunk_fwd = r_f * (float(n_kraus) * kraus_flops + float(n_attn) * attn_flops + mlp_flops)
    readout_fwd = r_f * 2.0 * 2.0 * (2.0 * d_m) * float(cfg.valid_vocab_size)
    return 3.0 * (trunk_fwd + readout_fwd) / 1.0e9


def inspect_option25_graph_breaks(spec: Stage1BenchSpec, device: torch.device) -> dict[str, Any]:
    """Run `torch._dynamo.explain` on Kraus block `0` and Attention block `3`."""
    torch._dynamo.reset()
    cfg = build_stage1_model_cfg(spec)
    model = Option25PurifiedHighwayGPT(cfg).to(device)
    model.train()
    seq_p = min(int(spec.seq_len), STAGE1_GRAPH_BREAK_SEQ)
    x_in = torch.randn((1, seq_p, cfg.rank, 2 * cfg.d_model), device=device, dtype=torch.bfloat16, requires_grad=True)
    x_in = (x_in / x_in.float().norm(dim=(-2, -1), keepdim=True)).to(torch.bfloat16)
    doc_ids = torch.zeros((1, seq_p), device=device, dtype=torch.int32)

    report: dict[str, Any] = {}
    for blk_idx in (0, 3):
        blk = model.blocks[blk_idx]
        exp_out = torch._dynamo.explain(blk)(x_in, doc_ids)
        reasons = [str(r) for r in getattr(exp_out, "break_reasons", [])]
        report[f"block_{blk_idx}_{blk.layer_kind}"] = {
            "graph_count": int(getattr(exp_out, "graph_count", 0)),
            "graph_break_count": int(getattr(exp_out, "graph_break_count", 0)),
            "break_reasons": reasons[:8],
        }
    del model
    torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def measure_option25_flop_counter(spec: Stage1BenchSpec, device: torch.device) -> dict[str, Any]:
    """Measure executed `FlopCounterMode` FLOPs at `mb=1, T=seq_len`."""
    cfg = build_stage1_model_cfg(spec)
    model = Option25PurifiedHighwayGPT(cfg).to(device)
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


def _create_stage1_logger(spec: Stage1BenchSpec, counts: dict[str, int], gpu_name: str) -> StandardizedExperimentLogger:
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    target_tok_m = (float(spec.measure_steps) * float(step_tokens)) / 1.0e6
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="M2",
        plan_id="R3_STAGE1",
        task_domain="micro_verification",
        hypothesis_intent=(
            f"Verify Option 2.5 (r={spec.rank}, {spec.nonlinearity_mode}) Stage 1 invariants, "
            f"0 graph breaks, and RTX 3090 MFU at B={spec.micro_batch * spec.grad_accum}, T={spec.seq_len}."
        ),
        architecture_summary=f"Option2.5 6Lx512 r={spec.rank} ({spec.nonlinearity_mode})",
        hardware_budget=f"{gpu_name} (24GiB Local RTX 3090)",
        arch_family="option25_purified_highway",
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


def run_stage1_benchmark(spec: Stage1BenchSpec) -> dict[str, Any]:
    """Execute Option 2.5 Stage 1 compile, invariant audit, and 50-step RTX 3090 MFU benchmark."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(spec.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    run_key = spec.resolved_run_key()
    step_tokens = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)

    cfg = build_stage1_model_cfg(spec)
    analytical_gf = compute_option25_analytical_gf_per_tok(cfg, int(spec.seq_len))
    model = Option25PurifiedHighwayGPT(cfg).to(device)
    counts = model.count_params_breakdown()
    logger = _create_stage1_logger(spec, counts, gpu_name)
    opt = build_option25_optimizer(model)

    x_b = torch.randint(0, STAGE1_SYNTH_VOCAB_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)
    x_b[:, 0] = OPTION25_DEFAULT_BOS_TOKEN_ID
    y_b = torch.randint(0, STAGE1_SYNTH_VOCAB_MAX, (spec.micro_batch, spec.seq_len), device=device, dtype=torch.long)
    x_probe = torch.randint(
        0, STAGE1_SYNTH_VOCAB_MAX, (1, min(256, spec.seq_len)), device=device, dtype=torch.long
    )
    x_probe[:, 0] = OPTION25_DEFAULT_BOS_TOKEN_ID

    model.eval()
    purity_pre = model.get_layer_purity_and_eff_rank(x_b[:1, : min(256, spec.seq_len)])
    tau_pre = model.get_attention_tau_range()

    if spec.compile_blocks:
        model.enable_compiled_blocks(dynamic=False)
    model.train()

    out: dict[str, Any] = {
        "run_key": run_key,
        "nonlinearity_mode": spec.nonlinearity_mode,
        "rank": int(spec.rank),
        "compile_blocks": bool(spec.compile_blocks),
        "use_grad_checkpoint": bool(spec.use_grad_checkpoint),
        "grad_checkpoint_every": int(spec.grad_checkpoint_every),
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
        if device.type == "cuda":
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
        nan_inf_losses = 0
        t_s0 = time.perf_counter()
        for step_i in range(1, int(spec.measure_steps) + 1):
            if device.type == "cuda":
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
            else:
                e0 = e1 = None  # type: ignore[assignment]
            t_st = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ga in range(int(spec.grad_accum)):
                loss_t, _ = model.forward_loss(x_b, y_b)
                loss_acc += float(loss_t.detach().item())
                (loss_t / float(spec.grad_accum)).backward()
            step_res = opt.step()
            if device.type == "cuda":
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

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        steady_total_s = time.perf_counter() - t_s0
        step_ms_list = (
            [float(e0.elapsed_time(e1)) for e0, e1 in events]
            if events
            else [1000.0 * steady_total_s / float(spec.measure_steps)]
        )
        steady_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        peak_bytes = max(warmup_peak_bytes, steady_peak_bytes)
        steady_tok_per_s = float(int(spec.measure_steps) * step_tokens) / max(1.0e-6, steady_total_s)
        achieved_tflops = steady_tok_per_s * analytical_gf / 1000.0
        mfu_pct = 100.0 * achieved_tflops / STAGE1_RTX3090_PEAK_BF16_TF

        model.eval()
        purity_post = model.get_layer_purity_and_eff_rank(x_b[:1, : min(256, spec.seq_len)])
        purity_post_fresh = model.get_layer_purity_and_eff_rank(x_probe)
        out.update(
            {
                "warmup_s": round(warmup_s, 3),
                "steady_total_s": round(steady_total_s, 3),
                "steady_tok_per_s": round(steady_tok_per_s, 2),
                "step_ms_mean": round(statistics.mean(step_ms_list), 3),
                "step_ms_median": round(statistics.median(step_ms_list), 3),
                "achieved_tflops_3xfwd": round(achieved_tflops, 3),
                "mfu_71_0_3xfwd_pct": round(mfu_pct, 3),
                "peak_vram_gb": round(float(peak_bytes) / STAGE1_GB_DIVISOR, 3),
                "peak_vram_gib": round(float(peak_bytes) / STAGE1_GIB_DIVISOR, 3),
                "skipped_steps": int(skipped_steps),
                "nan_inf_grads": int(nan_inf_grads),
                "nan_inf_losses": int(nan_inf_losses),
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "max_frob_err_post": max(row["max_frob_err"] for row in purity_post),
                "layer_purity_post": purity_post,
                "max_frob_err_post_fresh": max(row["max_frob_err"] for row in purity_post_fresh),
                "layer_purity_post_fresh": purity_post_fresh,
            }
        )

        del opt, model, x_b, y_b, x_probe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if spec.run_flop_counter:
            fc_res = measure_option25_flop_counter(spec, device)
            out.update(fc_res)
            fc_tf = steady_tok_per_s * float(fc_res["flop_counter_gf_per_tok"]) / 1000.0
            out["achieved_tflops_executed"] = round(fc_tf, 3)
            out["mfu_71_0_executed_pct"] = round(100.0 * fc_tf / STAGE1_RTX3090_PEAK_BF16_TF, 3)

        if spec.check_graph_breaks:
            gb_res = inspect_option25_graph_breaks(spec, device)
            out["graph_breaks"] = gb_res
            out["total_graph_breaks"] = sum(int(v["graph_break_count"]) for v in gb_res.values())

        logger.log_eval(
            int(spec.measure_steps),
            {"val_ce": float(losses[-1]), "tok_per_s": round(steady_tok_per_s, 1), "top1_acc": 0.0, "iso_err": 0.0},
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
        f"[Option 2.5 Stage1] {run_key} | oom={out['oom']} | "
        f"tok/s={out.get('steady_tok_per_s', 0.0)} | "
        f"MFU(3xfwd/71TF)={out.get('mfu_71_0_3xfwd_pct', 0.0)}% | "
        f"MFU(exec/71TF)={out.get('mfu_71_0_executed_pct', 0.0)}% | "
        f"VRAM={out.get('peak_vram_gb', 0.0)}GB ({out.get('peak_vram_gib', 0.0)}GiB) | "
        f"graph_breaks={out.get('total_graph_breaks', -1)}",
        flush=True,
    )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Option 2.5 Stage 1 RTX 3090 benchmark."""
    p = argparse.ArgumentParser(description="Option 2.5 Stage 1 Compile, Invariants & MFU Benchmark.")
    p.add_argument("--mode", type=str, default="pure_quantum", choices=("pure_quantum", "hybrid"))
    p.add_argument("--rank", type=int, default=STAGE1_DEFAULT_RANK, choices=(2, 4))
    p.add_argument("--micro-batch", type=int, default=STAGE1_MICRO_BATCH)
    p.add_argument("--grad-accum", type=int, default=STAGE1_GRAD_ACCUM)
    p.add_argument("--seq-len", type=int, default=STAGE1_SEQ_LEN)
    p.add_argument("--warmup", type=int, default=STAGE1_WARMUP_STEPS)
    p.add_argument("--steps", type=int, default=STAGE1_MEASURE_STEPS)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--grad-checkpoint-every", type=int, default=STAGE1_GRAD_CHECKPOINT_EVERY)
    p.add_argument("--readout-slice-tokens", type=int, default=STAGE1_READOUT_SLICE_TOKENS)
    p.add_argument("--no-conv", action="store_true")
    p.add_argument("--skip-graph-breaks", action="store_true")
    p.add_argument("--skip-flop-counter", action="store_true")
    p.add_argument("--seed", type=int, default=STAGE1_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default=".cache/option25_stage1_bench.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for Option 2.5 Stage 1 benchmark."""
    ns = parse_args(argv)
    spec = Stage1BenchSpec(
        nonlinearity_mode=ns.mode,
        rank=int(ns.rank),
        micro_batch=int(ns.micro_batch),
        grad_accum=int(ns.grad_accum),
        seq_len=int(ns.seq_len),
        warmup_steps=int(ns.warmup),
        measure_steps=int(ns.steps),
        compile_blocks=not bool(ns.no_compile),
        use_grad_checkpoint=not bool(ns.no_grad_checkpoint),
        grad_checkpoint_every=int(ns.grad_checkpoint_every),
        readout_slice_tokens=int(ns.readout_slice_tokens),
        use_conv=not bool(ns.no_conv),
        check_graph_breaks=not bool(ns.skip_graph_breaks),
        run_flop_counter=not bool(ns.skip_flop_counter),
        seed=int(ns.seed),
        run_key=str(ns.run_key),
        json_out=str(ns.json_out),
    )
    res = run_stage1_benchmark(spec)
    if bool(res.get("oom", False)):
        return 1
    bad = int(res.get("skipped_steps", 0)) + int(res.get("nan_inf_grads", 0)) + int(res.get("nan_inf_losses", 0))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
