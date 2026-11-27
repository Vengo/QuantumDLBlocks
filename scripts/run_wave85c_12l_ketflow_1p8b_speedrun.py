#!/usr/bin/env python3
"""Master CLI Runner for Wave 85C `12L + D2 Aux Ket-Flow + T=2048` `1.8B` Speedrun (`EXPERIMENT_PLAN_106.md`).

Compatible with `scripts/colab_fleet.py launch --manifest configs/wave85c_12l_ketflow_1p8b_fleet.json`
(`--out-json` live mirroring into `monitor_colab_runs.py` on port `8765`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MAX_BATCH_TOKENS_256K
from qdlblocks.benchmarks.wave85_unified_12l_ketflow_2048_runner import (
    W85C_COMPLEX_DIM_512,
    W85C_COOLDOWN_FRACTION_35,
    W85C_DEFAULT_MICRO_BATCH_80GB,
    W85C_MAX_FINEWEB_SHARDS,
    W85C_NUM_LAYERS_12L,
    W85C_NUM_VE_BANKS_3,
    W85C_SEQ_LEN_2048,
    W85C_TARGET_TOKENS_1P8B,
    Wave85CKetFlowSpeedrunConfig,
    Wave85CRuntimeSpec,
    run_wave85c_12l_ketflow_speedrun,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Wave 85C unified 12L + D2 Ket-Flow (S=0) + T=2048 1.8B FineWeb speedrun."
    )
    parser.add_argument(
        "--run-key",
        type=str,
        default="w85c_12l_d512_ve3_ketflow_t2048_1p8b_wsd",
        help="Standardized experiment run_key.",
    )
    parser.add_argument("--num-layers", type=int, default=W85C_NUM_LAYERS_12L)
    parser.add_argument("--complex-dim", type=int, default=W85C_COMPLEX_DIM_512)
    parser.add_argument("--num-ve-banks", type=int, default=W85C_NUM_VE_BANKS_3)
    parser.add_argument("--seq-len", type=int, default=W85C_SEQ_LEN_2048)
    parser.add_argument("--target-tokens", type=int, default=W85C_TARGET_TOKENS_1P8B)
    parser.add_argument("--max-batch-tokens", type=int, default=W83C_MAX_BATCH_TOKENS_256K)
    parser.add_argument("--wsd-cooldown-fraction", type=float, default=W85C_COOLDOWN_FRACTION_35)
    parser.add_argument("--micro-batch-size", type=int, default=W85C_DEFAULT_MICRO_BATCH_80GB)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--max-shards", type=int, default=W85C_MAX_FINEWEB_SHARDS)
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--disable-soup", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary-json", type=Path, default=Path(".cache/wave85c_12l_ketflow_1p8b_summary.json"))
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def _resolve_repo_path(p: Path | None) -> Path | None:
    if p is None:
        return None
    return p if p.is_absolute() else (REPO_ROOT / p)


def main() -> int:
    args = build_arg_parser().parse_args()
    cfg = Wave85CKetFlowSpeedrunConfig(
        run_key=str(args.run_key),
        num_layers=int(args.num_layers),
        complex_dim=int(args.complex_dim),
        num_ve_banks=int(args.num_ve_banks),
        seq_len=int(args.seq_len),
        target_tokens=int(args.target_tokens),
        max_batch_tokens=int(args.max_batch_tokens),
        wsd_cooldown_fraction=float(args.wsd_cooldown_fraction),
    )
    runtime = Wave85CRuntimeSpec(
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
        max_shards=int(args.max_shards),
        ensure_shards=not bool(args.no_ensure_shards),
        compile_cuda=not bool(args.no_compile),
        enable_soup=not bool(args.disable_soup),
        seed=int(args.seed),
    )
    dev = torch.device(args.device)
    report = run_wave85c_12l_ketflow_speedrun(
        cfg=cfg,
        runtime=runtime,
        device=dev,
        out_json_path=_resolve_repo_path(args.out_json),
        summary_json_path=_resolve_repo_path(args.summary_json),
    )
    print(
        f"\n[W85C SPEEDRUN COMPLETE] {cfg.run_key} | "
        f"Official 10.49M Shard-0={report['val_ce']:.5f} | "
        f"T=2048={report['official_10m_shard0_primary_best']['official_shard0_val_ce']:.5f} | "
        f"T=1024={report['official_10m_shard0_t1024']['official_shard0_val_ce']:.5f} | "
        f"{report['tok_per_s']:,.0f} tok/s ({report['wall_min']:.2f} min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
