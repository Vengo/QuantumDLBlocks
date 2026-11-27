#!/usr/bin/env python3
"""Master CLI Runner for Wave 86 Deep (`20L` & `24L`) Depth-muP Quantum U-Net Ket-Flow Speedruns (`EXPERIMENT_PLAN_107.md`).

Supports:
1. `--audit-depth-mup-only`: 6-step cross-depth (`8L, 12L, 20L, 24L`) CompleteP / Depth-muP
   coherent trunk `StiefelMuon` coordinate invariance check.
2. Full `Wave 86` `900M`-token rapid-convergence speedruns (`W86A` `20L` & `W86B` `24L`) with
   zero-bias `65,536`-token Corpus-Stratified Representative Shard-0 mid-run screening and
   Official `10,485,760`-token `FineWeb` Shard-0 milestone certifications (`100M, 300M, 600M, 900M`).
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
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MAX_BATCH_TOKENS_256K
from qdlblocks.benchmarks.wave86_deep_rapid_ketflow_runner import (
    W86_COMPLEX_DIM_512,
    W86_MAX_FINEWEB_SHARDS_9,
    W86_NUM_LAYERS_20L,
    W86_NUM_VE_BANKS_4,
    W86_RAPID_COOLDOWN_FRACTION_40,
    W86_SEQ_LEN_2048,
    W86_TARGET_TOKENS_900M,
    DepthMuPScalingMode,
    Wave86DeepRapidConfig,
    Wave86DeepRuntimeSpec,
    audit_depth_mup_coordinate_invariance,
    run_wave86_deep_rapid_ketflow_speedrun,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Wave 86 Deep (20L / 24L) Depth-muP Quantum U-Net Ket-Flow FineWeb speedrun."
    )
    parser.add_argument(
        "--run-key",
        type=str,
        default="w86a_20l_d512_ve4_ketflow_t2048_rapid900m_wsd",
        help="Standardized experiment run_key.",
    )
    parser.add_argument("--num-layers", type=int, default=W86_NUM_LAYERS_20L)
    parser.add_argument("--complex-dim", type=int, default=W86_COMPLEX_DIM_512)
    parser.add_argument("--num-ve-banks", type=int, default=W86_NUM_VE_BANKS_4)
    parser.add_argument("--seq-len", type=int, default=W86_SEQ_LEN_2048)
    parser.add_argument("--target-tokens", type=int, default=W86_TARGET_TOKENS_900M)
    parser.add_argument(
        "--wsd-cooldown-fraction",
        type=float,
        default=W86_RAPID_COOLDOWN_FRACTION_40,
    )
    parser.add_argument(
        "--depth-mup-mode",
        type=str,
        choices=[m.value for m in DepthMuPScalingMode],
        default=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L.value,
    )
    parser.add_argument("--max-batch-tokens", type=int, default=W83C_MAX_BATCH_TOKENS_256K)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--max-shards", type=int, default=W86_MAX_FINEWEB_SHARDS_9)
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--audit-depth-mup-only", action="store_true")
    parser.add_argument("--audit-depths", type=str, default="8,12,20,24")
    parser.add_argument("--audit-steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(".cache/wave86_deep_ketflow_summary.json"),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def _resolve_repo_path(p: Path | None) -> Path | None:
    if p is None:
        return None
    return p if p.is_absolute() else (REPO_ROOT / p)


def main() -> int:
    args = build_arg_parser().parse_args()
    dev = torch.device(args.device)
    summary_path = _resolve_repo_path(args.summary_json)

    if args.audit_depth_mup_only:
        depths = tuple(int(tok.strip()) for tok in str(args.audit_depths).split(",") if tok.strip())
        audit = audit_depth_mup_coordinate_invariance(
            depths=depths,
            complex_dim=128,
            seq_len=64,
            steps=int(args.audit_steps),
            device=dev,
        )
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(
            "[W86 DEPTH-MUP COORDINATE AUDIT] "
            f"unscaled_cv_12l_plus={audit['coherent_bound_cv_12l_plus_unscaled']:.5f} -> "
            f"depth_mup_cv_12l_plus={audit['coherent_bound_cv_12l_plus_depth_mup']:.5f}",
            flush=True,
        )
        return 0

    cfg = Wave86DeepRapidConfig(
        run_key=str(args.run_key),
        num_layers=int(args.num_layers),
        complex_dim=int(args.complex_dim),
        num_ve_banks=int(args.num_ve_banks),
        seq_len=int(args.seq_len),
        target_tokens=int(args.target_tokens),
        wsd_cooldown_fraction=float(args.wsd_cooldown_fraction),
        depth_mup_mode=DepthMuPScalingMode(str(args.depth_mup_mode)),
    )
    runtime = Wave86DeepRuntimeSpec(
        max_batch_tokens=int(args.max_batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
        max_shards=int(args.max_shards),
        ensure_shards=not bool(args.no_ensure_shards),
        compile_cuda=not bool(args.no_compile),
        seed=int(args.seed),
    )
    report = run_wave86_deep_rapid_ketflow_speedrun(
        cfg=cfg,
        runtime=runtime,
        device=dev,
        out_json_path=_resolve_repo_path(args.out_json),
        summary_json_path=summary_path,
    )
    print(
        f"\n[W86 DEEP SPEEDRUN COMPLETE] {cfg.run_key} ({cfg.num_layers}L) | "
        f"Official 10.49M Shard-0={report['val_ce']:.5f} | "
        f"Rep64K={report['final_rep64k_val_ce']:.5f} | "
        f"Leg16K={report['final_legacy_16k_val_ce']:.5f} | "
        f"T=2048={report['official_10m_shard0_primary_best']['official_shard0_val_ce']:.5f} | "
        f"T=1024={report['official_10m_shard0_t1024']['official_shard0_val_ce']:.5f} | "
        f"{report['tok_per_s']:,.0f} tok/s ({report['wall_min']:.2f} min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
