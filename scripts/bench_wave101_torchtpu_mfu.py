#!/usr/bin/env python3
"""Reproducible Wave 101 PyTorch `TorchTPU` (`v5e-1`) 2-Minute Fwd/Bwd & BF16 MFU Benchmark (`Wave 102`).

When to Use This Script:
- Benchmark Wave 101's `8L x d_c = 1024` pure-quantum LM (`Wave102TorchTPUWave101Model`) on a live
  Colab TPU `v5e-1` (`torch.compile(..., backend="tpu")`, `torch.amp.autocast("tpu", dtype=torch.bfloat16)`)
  or run CPU `FlopCounterMode` / op-purity / smoke verification (`CUDA_VISIBLE_DEVICES=""`).
- Separates compile/warmup wall time (`compile_wall_s`) from the steady-state timed window
  (`--duration-s 120.0`), eliminates per-step `.item()`/`bincount` syncs inside `--sync-interval`,
  reports both useful algorithmic `3x` model BF16 MFU (vs. `197.0 TFLOP/s` `v5e-1` peak) and
  total executed FLOPs (if readout activation checkpointing is active), and measures peak HBM vs. `16.91 GB`.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_121.md` / `AGENTS.md §2`):
- Replaces ad-hoc `python -c` benchmarking snippets with a deterministic, JSON-emitting CLI tool
  compatible with `scripts/verify_agent_compliance.py` and `scripts/ast_signature_and_length_linter.py`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.models.wave102_torchtpu_bench_helpers import (  # noqa: E402
    TPU_V5E1_BF16_PEAK_TFLOPS,
    TPU_V5E1_HBM_BYTES,
    TPU_V5E1_HBM_GB,
    WAVE102_DEFAULT_BETA_SPAN,
    WAVE102_DEFAULT_MICRO_BATCH,
    WAVE102_DEFAULT_READOUT_CHUNK,
    WAVE102_DEFAULT_SEQ_LEN,
    WAVE102_DEFAULT_VOCAB_PAD,
    WAVE102_VALID_VOCAB_SIZE,
    WAVE102_VE_PHASES_128,
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    build_wave102_torchtpu_optimizers,
    compute_wave101_analytical_flops_per_token,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_BENCH_DURATION_S: float = 120.0
DEFAULT_WARMUP_STEPS: int = 2
DEFAULT_SYNC_INTERVAL: int = 4
DEFAULT_SYNTH_BATCH_POOL: int = 4
DEFAULT_SEED: int = 1337
DEFAULT_FLOP_PARITY_TOL_PCT: float = 1.0


@dataclass(frozen=True)
class BenchRunSpec:
    """Bundled CLI benchmark execution settings (`<= 8` fields, Rule 2)."""

    device_req: str
    compile_backend: str
    micro_batch: int
    seq_len: int
    duration_s: float
    warmup_steps: int
    sync_interval: int
    include_opt: bool


def _resolve_device(device_req: str) -> torch.device:
    """Resolve target `torch.device` (`tpu` or `cpu`) cleanly without touching CUDA."""
    req = str(device_req).lower().strip()
    if req == "tpu":
        if not hasattr(torch, "tpu"):
            try:
                import torch_tpu  # noqa: F401
            except ImportError:
                pass
        return torch.device("tpu")
    if req == "auto":
        if hasattr(torch, "tpu"):
            return torch.device("tpu")
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_req!r}; expected 'tpu', 'cpu', or 'auto'.")


def _autocast_ctx(device: torch.device, bfloat16_weights: bool) -> Any:
    """Return appropriate BF16 autocast context (`tpu` always BF16, `cpu` BF16 only if requested)."""
    if device.type == "tpu":
        return torch.amp.autocast("tpu", dtype=torch.bfloat16)
    if device.type == "cpu" and bfloat16_weights:
        return torch.amp.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _sync_device(device: torch.device, probe_tensor: torch.Tensor | None = None) -> None:
    """Synchronize TPU/CPU execution cleanly using `torch.accelerator.synchronize` or scalar host read."""
    if device.type == "tpu":
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and hasattr(acc_mod, "synchronize"):
            acc_mod.synchronize()
            return
    if probe_tensor is not None:
        _ = float(probe_tensor.detach().cpu())


def _reset_hbm_peak_stats(device: torch.device) -> None:
    """Reset peak TPU memory counters if exposed by `torch.accelerator`."""
    if device.type != "tpu":
        return
    acc_mod = getattr(torch, "accelerator", None)
    if acc_mod is not None and hasattr(acc_mod, "reset_peak_memory_stats"):
        try:
            acc_mod.reset_peak_memory_stats()
        except Exception:
            pass


def _query_hbm_stats_gb(device: torch.device) -> tuple[float | None, float]:
    """Query `(peak_hbm_gb, hbm_limit_gb)` via `torch.accelerator` or `jax.devices()[0].memory_stats()`."""
    limit_gb = float(TPU_V5E1_HBM_BYTES) / 1e9
    if device.type != "tpu":
        return None, limit_gb
    acc_mod = getattr(torch, "accelerator", None)
    if acc_mod is not None and hasattr(acc_mod, "max_memory_allocated"):
        try:
            peak_bytes = int(acc_mod.max_memory_allocated())
            if peak_bytes > 0:
                return float(peak_bytes) / 1e9, limit_gb
        except Exception:
            pass
    try:
        import jax  # type: ignore[import-not-found]

        stats = jax.devices()[0].memory_stats()
        if isinstance(stats, dict):
            peak_b = stats.get("peak_bytes_in_use")
            lim_b = stats.get("bytes_limit")
            if lim_b:
                limit_gb = float(lim_b) / 1e9
            if peak_b is not None:
                return float(peak_b) / 1e9, limit_gb
    except Exception:
        pass
    return None, limit_gb


def _build_synthetic_batches(
    micro_batch: int,
    seq_len: int,
    valid_vocab: int,
    device: torch.device,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Create deterministic synthetic GPT-2 BPE token batches in `[0, valid_vocab)` (zero FineWeb reads)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    upper = max(2, int(valid_vocab) - 1)
    for _ in range(DEFAULT_SYNTH_BATCH_POOL):
        x = torch.randint(0, upper, (micro_batch, seq_len), generator=gen, dtype=torch.long)
        y = torch.randint(0, upper, (micro_batch, seq_len), generator=gen, dtype=torch.long)
        # Inject realistic <BOS> boundaries at column 0 and periodic mid-sequence splits
        x[:, 0] = int(valid_vocab) - 1
        if seq_len >= 64:
            x[:, seq_len // 2] = int(valid_vocab) - 1
        batches.append((x.to(device), y.to(device)))
    return batches


def _run_hot_step(
    model: Wave102TorchTPUWave101Model,
    fwd_loss_fn: Any,
    batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    opts: tuple[Any, Any] | None,
) -> torch.Tensor:
    """Execute 1 forward+backward (+ optional optimizer) step with ZERO `.item()` / `.cpu()` syncs."""
    x_in, y_tgt = batch
    model.zero_grad(set_to_none=True)
    with _autocast_ctx(device, model.cfg.bfloat16_weights):
        loss_t = fwd_loss_fn(x_in, y_tgt)
    loss_t.backward()
    if opts is not None:
        muon_opt, adam_opt = opts
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
    return loss_t


def _ast_count_item_syncs(py_path: Path, fn_names: tuple[str, ...]) -> int:
    """Count `.item()` or `.cpu()` calls inside target function/method definitions via AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in fn_names:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("item", "cpu"):
                        hits += 1
    return hits


def run_purity_and_int8_self_check(cfg: Wave102TorchTPUConfig) -> dict[str, Any]:
    """Run CPU `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, and AST hot-loop sync audit."""
    small_cfg = Wave102TorchTPUConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=cfg.beta_span,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        attn_q_chunk_size=0,
        bfloat16_weights=False,
        checkpoint_readout=cfg.checkpoint_readout,
    )
    torch.manual_seed(DEFAULT_SEED)
    small_model = Wave102TorchTPUWave101Model(small_cfg)
    idx = torch.randint(0, 248, (2, 32), dtype=torch.long)
    tgt = torch.randint(0, 248, (2, 32), dtype=torch.long)

    with StrictQuantumDispatchMode() as mode:
        loss = small_model.forward_loss(idx, tgt)
        loss.backward()
    forbidden = mode.forbidden_hits()
    complex_allocs = list(mode.complex_alloc_ops)

    # INT8 lossless export -> perturb -> reload parity check
    small_model.eval()
    with torch.no_grad():
        h_before = small_model.forward_features(idx)
        exported = small_model.export_int8_phases()
        small_model.read_in.phase_table.phase_fp32.add_(0.75)
        for bank in small_model.ve_banks:
            bank.phase_table.phase_fp32.sub_(0.50)
        small_model.load_int8_phases_(exported)
        h_after = small_model.forward_features(idx)
        int8_delta = float((h_before - h_after).abs().max())

    helper_path = REPO_ROOT / "src" / "qdlblocks" / "models" / "wave102_torchtpu_bench_helpers.py"
    hot_syncs = _ast_count_item_syncs(Path(__file__), ("_run_hot_step",)) + _ast_count_item_syncs(
        helper_path, ("forward_loss", "forward_features", "_portable_multi_fock_readout_loss")
    )
    passed = (len(forbidden) == 0) and (len(complex_allocs) == 0) and (int8_delta == 0.0) and (hot_syncs == 0)
    return {
        "op_purity_passed": bool(passed),
        "forbidden_ops": forbidden,
        "complex64_allocs": len(complex_allocs),
        "int8_delta_max": float(int8_delta),
        "hot_step_item_syncs": int(hot_syncs),
    }


def measure_cpu_flop_counter(cfg: Wave102TorchTPUConfig, micro_batch: int, seq_len: int) -> dict[str, Any]:
    """Measure exact eager `FlopCounterMode` fwd+bwd FLOPs/tok on CPU and compare to analytical formula."""
    cpu_cfg = Wave102TorchTPUConfig(
        complex_dim=cfg.complex_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        ve_num_phases=cfg.ve_num_phases,
        bipartite_mat_dim=cfg.bipartite_mat_dim,
        beta_span=cfg.beta_span,
        num_ve_banks=cfg.num_ve_banks,
        window_size=cfg.window_size,
        max_seq_len=max(cfg.max_seq_len, seq_len),
        vocab_size=cfg.vocab_size,
        valid_vocab_size=cfg.valid_vocab_size,
        bos_token_id=cfg.bos_token_id,
        readout_chunk_tokens=cfg.readout_chunk_tokens,
        attn_q_chunk_size=cfg.attn_q_chunk_size,
        bfloat16_weights=False,
        checkpoint_readout=cfg.checkpoint_readout,
        checkpoint_blocks=cfg.checkpoint_blocks,
    )
    model = Wave102TorchTPUWave101Model(cpu_cfg)
    x = torch.randint(0, max(2, cpu_cfg.valid_vocab_size - 1), (micro_batch, seq_len), dtype=torch.long)
    y = torch.randint(0, max(2, cpu_cfg.valid_vocab_size - 1), (micro_batch, seq_len), dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        loss = model.forward_loss(x, y)
        loss.backward()
    total_flops = int(fc.get_total_flops())
    n_tok = max(1, micro_batch * seq_len)
    measured_per_tok = float(total_flops) / float(n_tok)
    analytical = compute_wave101_analytical_flops_per_token(cpu_cfg, seq_len)
    expected = analytical["executed_flops_per_tok"]
    rel_err_pct = 100.0 * abs(measured_per_tok - expected) / max(1.0, expected)
    return {
        "flop_counter_micro_batch": int(micro_batch),
        "flop_counter_seq_len": int(seq_len),
        "flop_counter_total_flops": total_flops,
        "flop_counter_flops_per_tok": measured_per_tok,
        "analytical_executed_flops_per_tok": expected,
        "analytical_model_flops_per_tok": analytical["model_flops_per_tok"],
        "flop_parity_rel_err_pct": float(rel_err_pct),
    }


def run_benchmark(cfg: Wave102TorchTPUConfig, spec: BenchRunSpec) -> dict[str, Any]:
    """Execute compile/warmup + steady-state timed forward/backward MFU benchmark."""
    device = _resolve_device(spec.device_req)
    torch.manual_seed(DEFAULT_SEED)
    model = Wave102TorchTPUWave101Model(cfg).to(device)
    model.train()
    params_breakdown = model.count_parameter_breakdown()
    flops_info = compute_wave101_analytical_flops_per_token(cfg, spec.seq_len)

    opts: tuple[Any, Any] | None = None
    if spec.include_opt:
        opts = build_wave102_torchtpu_optimizers(
            model,
            Wave96OptConfig(use_compile=(spec.compile_backend != "eager")),
            compile_backend=spec.compile_backend,
        )

    if spec.compile_backend == "eager":
        fwd_loss_fn: Any = model.forward_loss
    else:
        fwd_loss_fn = torch.compile(model.forward_loss, backend=spec.compile_backend, dynamic=False)

    batches = _build_synthetic_batches(spec.micro_batch, spec.seq_len, cfg.valid_vocab_size, device, DEFAULT_SEED)
    tok_per_step = int(spec.micro_batch) * int(spec.seq_len)

    # 1. Compile / Warmup phase (explicitly excluded from steady-state MFU window)
    _sync_device(device)
    _reset_hbm_peak_stats(device)
    t_compile_0 = time.perf_counter()
    last_loss_t: torch.Tensor | None = None
    for w_i in range(max(1, int(spec.warmup_steps))):
        last_loss_t = _run_hot_step(model, fwd_loss_fn, batches[w_i % len(batches)], device, opts)
        _sync_device(device, last_loss_t)
    compile_wall_s = time.perf_counter() - t_compile_0

    # 2. Steady-state timed window
    sync_iv = max(1, int(spec.sync_interval))
    step_ms_samples: list[float] = []
    steady_steps = 0
    nan_steps = 0
    final_loss_val = float("nan")
    t_steady_0 = time.perf_counter()
    deadline = t_steady_0 + float(spec.duration_s)

    while True:
        t_blk_0 = time.perf_counter()
        for _ in range(sync_iv):
            b_idx = steady_steps % len(batches)
            last_loss_t = _run_hot_step(model, fwd_loss_fn, batches[b_idx], device, opts)
            steady_steps += 1
        _sync_device(device, last_loss_t)
        t_blk_1 = time.perf_counter()
        step_ms_samples.append(1000.0 * (t_blk_1 - t_blk_0) / float(sync_iv))
        if last_loss_t is not None:
            final_loss_val = float(last_loss_t.detach().cpu())
            if not math.isfinite(final_loss_val):
                nan_steps += sync_iv
        if t_blk_1 >= deadline:
            break

    steady_wall_s = time.perf_counter() - t_steady_0
    steady_tokens = steady_steps * tok_per_step
    steady_tok_per_s = float(steady_tokens) / max(1.0e-9, steady_wall_s)

    step_ms_mean = statistics.fmean(step_ms_samples) if step_ms_samples else 0.0
    step_ms_std = statistics.pstdev(step_ms_samples) if len(step_ms_samples) > 1 else 0.0
    step_ms_cv_pct = (100.0 * step_ms_std / step_ms_mean) if step_ms_mean > 0.0 else 0.0

    achieved_tflops = (flops_info["model_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    achieved_exec_tflops = (flops_info["executed_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    mfu_pct = 100.0 * achieved_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    exec_mfu_pct = 100.0 * achieved_exec_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    peak_hbm_gb, hbm_limit_gb = _query_hbm_stats_gb(device)

    return {
        "device": str(device),
        "compile_backend": spec.compile_backend,
        "include_opt": bool(spec.include_opt),
        "config": asdict(cfg),
        "params": params_breakdown,
        "micro_batch": int(spec.micro_batch),
        "seq_len": int(spec.seq_len),
        "tokens_per_step": tok_per_step,
        "compile_wall_s": round(compile_wall_s, 4),
        "steady_steps": int(steady_steps),
        "steady_tokens": int(steady_tokens),
        "steady_wall_s": round(steady_wall_s, 4),
        "steady_tok_per_s": round(steady_tok_per_s, 2),
        "step_ms_mean": round(step_ms_mean, 3),
        "step_ms_std": round(step_ms_std, 3),
        "step_ms_cv_pct": round(step_ms_cv_pct, 3),
        "model_gflops_per_tok": round(flops_info["model_flops_per_tok"] / 1.0e9, 4),
        "executed_gflops_per_tok": round(flops_info["executed_flops_per_tok"] / 1.0e9, 4),
        "achieved_tflops": round(achieved_tflops, 3),
        "achieved_executed_tflops": round(achieved_exec_tflops, 3),
        "mfu_pct": round(mfu_pct, 3),
        "executed_mfu_pct": round(exec_mfu_pct, 3),
        "tpu_v5e1_peak_tflops": TPU_V5E1_BF16_PEAK_TFLOPS,
        "peak_hbm_gb": round(peak_hbm_gb, 4) if peak_hbm_gb is not None else None,
        "hbm_limit_gb": round(hbm_limit_gb, 4),
        "nan_steps": int(nan_steps),
        "final_loss": final_loss_val,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Wave 101 TorchTPU 2-minute benchmark."""
    p = argparse.ArgumentParser(description="Wave 101 TorchTPU (v5e-1) Fwd/Bwd & BF16 MFU Benchmark")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "tpu", "cpu"))
    p.add_argument("--compile-backend", type=str, default="")
    p.add_argument("--micro-batch", type=int, default=WAVE102_DEFAULT_MICRO_BATCH)
    p.add_argument("--seq-len", type=int, default=WAVE102_DEFAULT_SEQ_LEN)
    p.add_argument("--vocab-pad", type=int, default=WAVE102_DEFAULT_VOCAB_PAD)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--complex-dim", type=int, default=1024)
    p.add_argument("--num-heads", type=int, default=0)
    p.add_argument("--bipartite-mat-dim", type=int, default=32)
    p.add_argument("--ve-num-phases", type=int, default=WAVE102_VE_PHASES_128)
    p.add_argument("--readout-chunk-tokens", type=int, default=WAVE102_DEFAULT_READOUT_CHUNK)
    p.add_argument("--attn-q-chunk-size", type=int, default=0)
    p.add_argument("--checkpoint-readout", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bfloat16-weights", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--duration-s", type=float, default=DEFAULT_BENCH_DURATION_S)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--sync-interval", type=int, default=DEFAULT_SYNC_INTERVAL)
    p.add_argument("--include-opt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--self-check-purity", action="store_true")
    p.add_argument("--measure-flop-counter", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for TorchTPU MFU benchmarking, op-purity checks, and FlopCounter parity."""
    args = parse_args(argv)
    dev_preview = _resolve_device(args.device)
    backend = str(args.compile_backend).strip() or ("tpu" if dev_preview.type == "tpu" else "eager")
    n_heads = int(args.num_heads) if int(args.num_heads) > 0 else max(1, int(args.complex_dim) // 64)

    cfg = Wave102TorchTPUConfig(
        complex_dim=int(args.complex_dim),
        num_layers=int(args.num_layers),
        num_heads=n_heads,
        ve_num_phases=int(args.ve_num_phases),
        bipartite_mat_dim=int(args.bipartite_mat_dim),
        beta_span=WAVE102_DEFAULT_BETA_SPAN,
        max_seq_len=max(2048, int(args.seq_len)),
        vocab_size=int(args.vocab_pad),
        valid_vocab_size=min(WAVE102_VALID_VOCAB_SIZE, int(args.vocab_pad)),
        readout_chunk_tokens=int(args.readout_chunk_tokens),
        attn_q_chunk_size=int(args.attn_q_chunk_size),
        bfloat16_weights=bool(args.bfloat16_weights),
        checkpoint_readout=bool(args.checkpoint_readout),
        checkpoint_blocks=bool(args.checkpoint_blocks),
    )

    report: dict[str, Any] = {"torch_version": torch.__version__}
    if args.self_check_purity:
        report["purity_check"] = run_purity_and_int8_self_check(cfg)
    if args.measure_flop_counter:
        report["flop_counter"] = measure_cpu_flop_counter(cfg, max(1, int(args.micro_batch)), int(args.seq_len))
    if not args.skip_bench:
        spec = BenchRunSpec(
            device_req=str(dev_preview.type),
            compile_backend=backend,
            micro_batch=int(args.micro_batch),
            seq_len=int(args.seq_len),
            duration_s=float(args.duration_s),
            warmup_steps=int(args.warmup_steps),
            sync_interval=int(args.sync_interval),
            include_opt=bool(args.include_opt),
        )
        report["benchmark"] = run_benchmark(cfg, spec)

    payload = json.dumps(report, indent=2)
    print(payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
