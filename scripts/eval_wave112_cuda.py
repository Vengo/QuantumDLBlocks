#!/usr/bin/env python3
"""Wave 112 Official `10.49M` FineWeb Shard-0 + `Rep64K` + FP32 Loss-Surface CUDA Certifier.

When to Use This Script:
- Certify any Wave 110–112 `.pt` checkpoint (`entangler_mode` in `none|inline_unitary|su2_cayley|legacy`,
  `wy_mode` in `legacy|damped`) on Official `10,485,760` FineWeb Shard-0 (`T=2048`), stratified
  `Rep64K`, and exact `INT8_DELTA == 0.0` phase-reload parity.
- Optionally run `--loss-surface` (FP32 Central FD-HVP curvature & saliency audit reusing
  `scripts/diagnose_wave110_loss_surface.py`) to verify entangler gradient resurrection and
  Compact-WY curvature reduction.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.wave112_cuda_p4_carry import (  # noqa: E402
    W112_P4_VALID_EVAL_MODES,
    W112_P4_VALID_ROPE_MODES,
    Wave112P4CarryConfig,
    evaluate_official_10m_cuda_p4_carry,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import measure_wave110_cuda_int8_reload_delta  # noqa: E402
from qdlblocks.models.wave114_cuda_quantum_gpt import load_wave114_cuda_checkpoint  # noqa: E402
from scripts.diagnose_wave110_loss_surface import (  # noqa: E402
    W111_DIAG_EPS_DENOM,
    DiagnosticConfig,
    _norm_sq_cpu_list,
    _prepare_probe_batches,
    _print_diagnostic_summary,
    _snapshot_params_cpu,
    build_filter_normalized_gaussian_dir,
    build_parameter_groups,
    collect_layerwise_activation_telemetry,
    collect_structural_telemetry,
    compute_1d_loss_slices,
    compute_first_order_diagnostics,
    compute_group_perturbation_sensitivity,
    compute_second_order_diagnostics,
)
from scripts.eval_wave110_cuda import (  # noqa: E402
    W110_CUDA_EVAL_INT8_SEQ_LEN,
    CudaEvalConfig,
    compute_wave110_param_counts,
    evaluate_official_10m_cuda,
    evaluate_rep64k_cuda,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
WAVE112_EVAL_DEFAULT_BATCH_SIZE: int = 4
WAVE112_EVAL_DEFAULT_SEQ_LEN: int = 2048


def certify_wave112_checkpoint(
    ckpt: Path,
    cfg: CudaEvalConfig,
    device: str,
    fp32: bool,
    use_triton: bool,
    p4_cfg: Wave112P4CarryConfig | None = None,
) -> dict[str, Any]:
    """Run Official `10.49M` (baseline or `P4` continuous carry) + `Rep64K` + `INT8` certification (`6` args <= 8)."""
    model, meta = load_wave114_cuda_checkpoint(ckpt, device=device, fp32=fp32, use_triton=use_triton, grad_checkpoint=False)
    model.eval()
    dev = next(model.parameters()).device
    precomputed_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
    p_counts = compute_wave110_param_counts(model)
    rep_m = evaluate_rep64k_cuda(model, precomputed_ro, cfg.seq_len, cfg.batch_size)
    active_p4 = p4_cfg if p4_cfg is not None else Wave112P4CarryConfig(eval_mode="baseline")
    if cfg.rep64k_only:
        off_m = None
    elif active_p4.eval_mode == "baseline":
        off_m = evaluate_official_10m_cuda(model, precomputed_ro, cfg)
    else:
        off_m = evaluate_official_10m_cuda_p4_carry(model, precomputed_ro, cfg, active_p4)
    int8_d = 0.0
    if not cfg.skip_int8_check:
        v_eff = max(1, int(model.cfg.readout_cfg.vocab_size))
        eff_seq = min(int(cfg.seq_len), W110_CUDA_EVAL_INT8_SEQ_LEN)
        x_p, y_p = load_representative_shard0_64k_eval_pack(
            seq_len=(eff_seq if SHARD0_OFFICIAL_BLOCK_LEN_2048 % eff_seq == 0 else 512)
        )
        int8_out = measure_wave110_cuda_int8_reload_delta(
            model, x_p[:1].to(dev).clamp(0, v_eff - 1), y_p[:1].to(dev).clamp(0, v_eff - 1)
        )
        int8_d = float(int8_out["int8_reload_max_delta"])
    vram_gb = float(torch.cuda.max_memory_allocated(dev)) / 1.0e9 if dev.type == "cuda" else 0.0
    mode_tag = (
        f"Off10M[{active_p4.eval_mode}/{active_p4.rope_offset_mode}]"
        if active_p4.eval_mode != "baseline"
        else "Off10M"
    )
    print(
        f"[W112 CUDA Eval] {ckpt.name} | {meta['num_layers']}Lx{meta['d_c']} ent={meta['entangler_mode']} wy={meta['wy_mode']} "
        f"| Rep64K={rep_m['ce']:.6f} (Top1={rep_m['top1']:.2f}%) "
        + (f"| {mode_tag}={off_m['ce']:.6f} (PPL={off_m['ppl']:.2f}, Top1={off_m['top1']:.2f}%, {off_m['tok_per_s']:.0f} tok/s) " if off_m else "")
        + f"| INT8_DELTA={int8_d:.2e} | VRAM={vram_gb:.2f}GB",
        flush=True,
    )
    return {
        "meta": meta,
        "param_counts": p_counts,
        "eval_mode": str(active_p4.eval_mode),
        "rope_offset_mode": str(active_p4.rope_offset_mode),
        "rep64k": rep_m,
        "official_10m": off_m,
        "int8_reload_max_delta": float(int8_d),
        "peak_vram_gb": round(vram_gb, 3),
    }


def diagnose_wave112_checkpoint_loss_surface(ckpt: Path, diag_cfg: DiagnosticConfig, device: str) -> dict[str, Any]:
    """Run FP32 Central FD-HVP loss-surface & saliency diagnostic on one Wave 112 checkpoint (`3` args <= 8)."""
    t0 = time.perf_counter()
    model, meta = load_wave114_cuda_checkpoint(ckpt, device=device, fp32=True, use_triton=False, grad_checkpoint=True)
    meta["window_size"] = int(model.cfg.window_size)
    meta["window_pattern"] = str(model.cfg.window_pattern)
    model.eval()
    dev = next(model.parameters()).device
    items, group_indices, block_indices = build_parameter_groups(model)
    base_cpu = _snapshot_params_cpu(items)
    rep64k_pack = load_representative_shard0_64k_eval_pack(seq_len=SHARD0_OFFICIAL_BLOCK_LEN_2048)
    grad_batches, hvp_batches, slice_batches = _prepare_probe_batches(rep64k_pack[0], rep64k_pack[1], dev, diag_cfg)

    structural = collect_structural_telemetry(model)
    act_layers = collect_layerwise_activation_telemetry(model, grad_batches[0][0])
    first_ord, g_bar_cpu = compute_first_order_diagnostics(model, items, base_cpu, grad_batches, (group_indices, block_indices))
    second_ord, v_max_cpu = compute_second_order_diagnostics(
        model, items, base_cpu, (hvp_batches, g_bar_cpu, diag_cfg), (group_indices, block_indices)
    )
    g_nrm = math.sqrt(max(0.0, _norm_sq_cpu_list(g_bar_cpu)))
    neg_g_hat = [-t / max(g_nrm, W111_DIAG_EPS_DENOM) for t in g_bar_cpu]
    rand_dir = build_filter_normalized_gaussian_dir(base_cpu, diag_cfg.seed)
    slices = compute_1d_loss_slices(
        model, items, base_cpu, {"neg_grad_hat": neg_g_hat, "v_max": v_max_cpu, "random_filter_norm": rand_dir}, (slice_batches, diag_cfg)
    )
    pert = compute_group_perturbation_sensitivity(model, items, base_cpu, group_indices, (slice_batches, diag_cfg))
    wall_s = time.perf_counter() - t0
    vram_gb = float(torch.cuda.max_memory_allocated(dev)) / 1.0e9 if dev.type == "cuda" else 0.0
    row = {
        "meta": meta,
        "diagnostic_config": asdict(diag_cfg),
        "wall_s": round(wall_s, 2),
        "peak_vram_gb": round(vram_gb, 3),
        "structural": structural,
        "layerwise_activations": act_layers,
        "first_order": first_ord,
        "second_order": second_ord,
        "loss_slices_1d": slices,
        "group_perturbation": pert,
    }
    _print_diagnostic_summary(row)
    return row


def main() -> int:
    """CLI entrypoint for Wave 112 Official `10.49M` & optional FP32 loss-surface certification."""
    ap = argparse.ArgumentParser(description="Wave 112 CUDA Official 10.49M + Loss-Surface Certifier")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=WAVE112_EVAL_DEFAULT_BATCH_SIZE)
    ap.add_argument("--seq-len", type=int, default=WAVE112_EVAL_DEFAULT_SEQ_LEN)
    ap.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--eval-mode", type=str, default="baseline", choices=W112_P4_VALID_EVAL_MODES)
    ap.add_argument("--rope-offset-mode", type=str, default="continuous", choices=W112_P4_VALID_ROPE_MODES)
    ap.add_argument("--rep64k-only", action="store_true")
    ap.add_argument("--skip-int8-check", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--loss-surface", action="store_true")
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()

    eval_cfg = CudaEvalConfig(
        val_path=args.val_path,
        max_eval_tokens=int(args.max_eval_tokens),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        rep64k_only=bool(args.rep64k_only),
        skip_int8_check=bool(args.skip_int8_check),
    )
    p4_cfg = Wave112P4CarryConfig(
        eval_mode=str(args.eval_mode),
        rope_offset_mode=str(args.rope_offset_mode),
    )
    results: list[dict[str, Any]] = []
    for ckpt in args.checkpoints:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if args.loss_surface:
            results.append(diagnose_wave112_checkpoint_loss_surface(ckpt, DiagnosticConfig(), args.device))
        else:
            results.append(certify_wave112_checkpoint(ckpt, eval_cfg, args.device, bool(args.fp32), not bool(args.no_triton), p4_cfg))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"checkpoints": results}, indent=2), encoding="utf-8")
    print(f"Saved Wave 112 CUDA report -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
