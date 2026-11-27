#!/usr/bin/env python3
"""Reusable CLI Runner for Wave 85 Branched `600M -> 900M` Early-Cooldown Counterfactuals (`EXPERIMENT_PLAN_106.md`).

Supports both local (`local_rtx5060ti`, `B = 128K`) and Colab fleet (`gpu_g4_w6_1`, `B = 256K`)
execution from any saved `600M` `SlowEMA` `.pt` checkpoint (`W82` or `W83B`) via
`scripts/colab_fleet.py` (`--out-json` compatible).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave85_branched_cooldown_counterfactual import (
    W85_BRANCH_DEFAULT_START_TOKENS,
    W85_BRANCH_DEFAULT_TARGET_TOKENS,
    W85_BRANCH_MIN_LR_FLOOR,
    W85_BRANCH_PRECOND_STEPS,
    W85_BRANCH_RAMP_STEPS,
    W85_BRANCH_START_LR_MULT_128K,
    Wave85BranchedCooldownSpec,
    Wave85BranchedRuntimeSpec,
    run_wave85_branched_cooldown_counterfactual,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a Wave 85 zero-shock branched 600M->900M WSD cooldown counterfactual."
    )
    parser.add_argument("--run-key", type=str, required=True, help="Standardized experiment run_key.")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Path to the saved 600M SlowEMA .pt checkpoint.",
    )
    parser.add_argument(
        "--parent-results-path",
        type=Path,
        default=None,
        help="Optional parent _results.json for exact 128-stream cursor replay and 0..600M WebUI overlay.",
    )
    parser.add_argument("--start-tokens", type=int, default=W85_BRANCH_DEFAULT_START_TOKENS)
    parser.add_argument("--target-tokens", type=int, default=W85_BRANCH_DEFAULT_TARGET_TOKENS)
    parser.add_argument("--batch-tokens", type=int, default=131_072)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--start-lr-mult", type=float, default=W85_BRANCH_START_LR_MULT_128K)
    parser.add_argument("--end-lr-floor", type=float, default=W85_BRANCH_MIN_LR_FLOOR)
    parser.add_argument("--precond-steps", type=int, default=W85_BRANCH_PRECOND_STEPS)
    parser.add_argument("--ramp-steps", type=int, default=W85_BRANCH_RAMP_STEPS)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument("--disable-soup", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def _resolve_repo_path(p: Path | None) -> Path | None:
    if p is None:
        return None
    return p if p.is_absolute() else (REPO_ROOT / p)


def main() -> int:
    args = build_arg_parser().parse_args()
    ckpt_path = _resolve_repo_path(args.checkpoint_path)
    assert ckpt_path is not None
    parent_res_path = _resolve_repo_path(args.parent_results_path)
    out_json = _resolve_repo_path(args.out_json)
    summary_json = _resolve_repo_path(args.summary_json)

    spec = Wave85BranchedCooldownSpec(
        run_key=str(args.run_key),
        checkpoint_path=ckpt_path,
        parent_results_path=parent_res_path,
        start_tokens=int(args.start_tokens),
        target_tokens=int(args.target_tokens),
        batch_tokens=int(args.batch_tokens),
        start_lr_mult=float(args.start_lr_mult),
        end_lr_floor=float(args.end_lr_floor),
    )
    runtime = Wave85BranchedRuntimeSpec(
        micro_batch_size=int(args.micro_batch_size),
        precond_steps=int(args.precond_steps),
        ramp_steps=int(args.ramp_steps),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
        ensure_shards=not bool(args.no_ensure_shards),
        enable_soup=not bool(args.disable_soup),
    )
    dev = torch.device(args.device)
    report = run_wave85_branched_cooldown_counterfactual(
        spec=spec,
        runtime=runtime,
        device=dev,
        out_json_path=out_json,
    )
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n[W85 BRANCHED COOLDOWN COMPLETE] {spec.run_key} | "
        f"600M 16K={report['initial_600m_xray_val_ce']:.4f} -> "
        f"900M 16K={report['best_xray_val_ce']:.4f} (single={report['final_single_xray_val_ce']:.4f}) | "
        f"Official 10.49M Shard-0={report['official_10m_val_ce']:.4f} | "
        f"{report['avg_tok_per_s']:,.0f} tok/s ({report['wall_min']:.2f} min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
