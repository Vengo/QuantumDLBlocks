#!/usr/bin/env python3
"""Controlled Local-GPU High-Depth x Smaller-Dimension Runner (`Wave 87` / `EXPERIMENT_PLAN_108.md`).

Executes the 5-arm `Wave 87` ("Deep-Narrow vs. Shallow-Wide") study (`W87A..W87E`) on
`local_rtx5060ti` (`16 GB`) with `<BOS>`-packed official `FineWeb` shards, CompleteP / Depth-muP,
`D2` Aux Ket-Flow (`S=0`), `40%` WSD linear cooldown, zero-bias `Rep64K` + `Legacy 16K` mid-run
screening, and Official `10,485,760`-token `FineWeb` Shard-0 certification.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave87_depth_aspect_and_jacobian_lab import (
    W87_DEFAULT_TARGET_TOKENS,
    W87_LOCAL_EVAL_INTERVAL_TOKENS,
    W87_LOCAL_MAX_BATCH_TOKENS,
    W87_LOCAL_SEQ_LEN_1024,
    Wave87AspectVariant,
    Wave87LocalRuntimeSpec,
    run_wave87_local_aspect_suite,
)

DEFAULT_SUMMARY_JSON: Path = REPO_ROOT / ".cache" / "wave87_deep_narrow_local_summary.json"
SHORT_VARIANT_ALIASES: dict[str, Wave87AspectVariant] = {
    "w87a": Wave87AspectVariant.W87A_6L_D128,
    "w87b": Wave87AspectVariant.W87B_24L_D128,
    "w87c": Wave87AspectVariant.W87C_6L_D256,
    "w87d": Wave87AspectVariant.W87D_16L_D192,
    "w87e": Wave87AspectVariant.W87E_20L_D256,
}


def _resolve_variants(raw_spec: str) -> tuple[Wave87AspectVariant, ...]:
    spec = raw_spec.strip().lower()
    if spec in ("all", "*"):
        return tuple(Wave87AspectVariant)
    out: list[Wave87AspectVariant] = []
    for tok in [t.strip().lower() for t in raw_spec.split(",") if t.strip()]:
        if tok in SHORT_VARIANT_ALIASES:
            out.append(SHORT_VARIANT_ALIASES[tok])
        else:
            out.append(Wave87AspectVariant(tok))
    return tuple(out)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Wave 87 Deep-Narrow vs Shallow-Wide High-Depth Smaller-Dimension study."
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="all",
        help="'all' or comma-separated subset of w87a,w87b,w87c,w87d,w87e.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=W87_DEFAULT_TARGET_TOKENS,
        help="Token budget per arm (default: 25,165,824 = 24 * 2^20).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=W87_LOCAL_SEQ_LEN_1024,
        help="Training and evaluation sequence length (default: 1024).",
    )
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=W87_LOCAL_MAX_BATCH_TOKENS,
        help="Maximum global batch tokens after thermal ramp (default: 65,536).",
    )
    parser.add_argument(
        "--eval-interval-tokens",
        type=int,
        default=W87_LOCAL_EVAL_INTERVAL_TOKENS,
        help="Mid-run Rep64K + Legacy 16K evaluation interval in tokens.",
    )
    parser.add_argument(
        "--shard0-val-tokens",
        type=int,
        default=OFFICIAL_SHARD0_VAL_TOKENS,
        help="Official FineWeb Shard-0 validation budget (default: 10,485,760).",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile on CUDA (useful for fast smoke debugging).",
    )
    parser.add_argument(
        "--reuse-completed",
        action="store_true",
        help="Reuse already-certified Wave 87 arms whose .pt checkpoint and completed _results.json exist.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help="Output JSON summary path.",
    )
    return parser.parse_args()


def _print_suite_table(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 120)
    print("WAVE 87 — HIGH-DEPTH x SMALLER-DIMENSION LOCAL-GPU STUDY SUMMARY (Official 10.49M Shard-0)")
    print("=" * 120)
    print(
        f"{'Variant':<42} {'L x d':<10} {'D/L':>6} {'ActDense':>9} {'TFLOPs':>8} "
        f"{'Off 10.49M':>11} {'Rep64K':>9} {'Leg16K':>9} {'Top-1%':>7} {'tok/s':>8}"
    )
    print("-" * 120)
    for arm in summary["arms"]:
        lxd = f"{arm['num_layers']}L d={arm['complex_dim']}"
        print(
            f"{arm['variant']:<42} {lxd:<10} {arm['aspect_ratio_d_real_over_l']:6.1f} "
            f"{arm['active_dense_params_M']:8.2f}M {arm['compute_tflops']:8.2f} "
            f"{arm['official_10m_val_ce']:11.4f} {arm['final_rep64k_val_ce']:9.4f} "
            f"{arm['final_legacy_16k_val_ce']:9.4f} {arm['official_10m_top1_pct']:6.2f}% "
            f"{arm['tok_per_s']:8.0f}"
        )
    print("-" * 120)
    print("Hypothesis Comparisons:", summary["hypothesis_comparisons"])
    print("Bivariate (L, D) Scaling Fit:", summary["bivariate_depth_width_scaling_law"])
    print("=" * 120 + "\n")


def main() -> int:
    args = _parse_args()
    variants = _resolve_variants(args.variants)
    runtime = Wave87LocalRuntimeSpec(
        target_tokens=args.target_tokens,
        seq_len=args.seq_len,
        max_batch_tokens=args.max_batch_tokens,
        eval_interval_tokens=args.eval_interval_tokens,
        shard0_val_tokens=args.shard0_val_tokens,
        compile_cuda=not bool(args.no_compile),
        ensure_shards=True,
    )
    summary = run_wave87_local_aspect_suite(
        variants=variants,
        runtime=runtime,
        device=torch.device(args.device),
        summary_json_path=args.json_out,
        reuse_completed=bool(args.reuse_completed),
    )
    _print_suite_table(summary)
    print(f"[Saved JSON] {args.json_out} ({summary['elapsed_min']:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
