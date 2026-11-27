#!/usr/bin/env python3
"""Historical Checkpoint `Rep64K` Backfill & Cross-Wave Dual-Yardstick CLI (`Wave 87` / `EXPERIMENT_PLAN_108.md`).

Promoted from `scripts/TOOLING_BACKLOG.md` (`Wave 87`, Script 1):
1. Batch-evaluates all locally cached real `.pt` checkpoints (`Wave 45B` classical `100M/300M/550M`,
   `Wave 77` `4L d=256`, `Wave 79` `6L d=256`, `Wave 80/81` `6L d=384`, `Wave 82` `8L d=512`,
   `Wave 83B` `8L d=512`, `Wave 85A` `8L d=512`, and `Wave 86/87` Ket-Flow models) on
   `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` (`65,536` tokens) alongside `Legacy 16K` (`16,384` tokens).
2. Harmonizes live & completed `Waves 77..87` `*_results.json` trajectories onto BOTH:
   - `Official 10.49M / Rep64K Equivalent` Val CE, and
   - `Exact Legacy 16K` Val CE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.architecture_xray_diagnostics import DEFAULT_FINEWEB_CACHE_DIR
from qdlblocks.benchmarks.historical_rep64k_backfill_and_comparability import (
    DEFAULT_CHECKPOINTS_ROOT,
    DEFAULT_LIVE_LOGS_DIR,
    backfill_all_local_checkpoints_on_rep64k,
)

DEFAULT_JSON_OUT: Path = REPO_ROOT / ".cache" / "historical_rep64k_backfill_and_comparability.json"
KEY_TRAJECTORY_RUNS: tuple[str, ...] = (
    "w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd",
    "w83b_w82_s4_d512_8l_t1024_ve3_leaky_gatedskip_900m_wsd",
    "w83c_12l_d512_t1024_ve3_b256k_900m_wsd",
    "w84c_8l_d512_quantum_denoiser_900m_wsd",
    "w85c_12l_d512_ve3_ketflow_t2048_1p8b_wsd",
    "w86a_20l_d512_ve4_ketflow_t2048_rapid900m_wsd",
    "w86b_24l_d512_ve4_ketflow_t2048_rapid900m_wsd",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill historical .pt checkpoints on Rep64K and harmonize cross-wave loss scales."
    )
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        default=DEFAULT_CHECKPOINTS_ROOT,
        help="Root directory searched recursively for .pt training checkpoints.",
    )
    parser.add_argument(
        "--live-logs-dir",
        type=Path,
        default=DEFAULT_LIVE_LOGS_DIR,
        help="Directory containing *_results.json run telemetry files.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_FINEWEB_CACHE_DIR,
        help="Directory containing fineweb_val_000000.bin.",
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
        default=DEFAULT_JSON_OUT,
        help="Output JSON report path.",
    )
    return parser.parse_args()


def _print_backfill_and_harmonized_tables(report: dict[str, Any]) -> None:
    gates = report["archive_summary_gates"]
    print("\n" + "=" * 116)
    print("WAVE 87 — HISTORICAL .PT CHECKPOINT REP64K BACKFILL & YARDSTICK AUDIT (EXPERIMENT_PLAN_108)")
    print("=" * 116)
    print(
        f"Checkpoints evaluated: {report['checkpoints_evaluated']} "
        f"(paired w/ Official 10.49M: {report['checkpoints_with_official_10m_ground_truth']}) | "
        f"Mean |Rep64K - 10.49M| = {gates['mean_rep64k_abs_bias_vs_10m_nats']:.5f} nats vs "
        f"Mean |Leg16K - 10.49M| = {gates['mean_legacy_16k_abs_bias_vs_10m_nats']:.5f} nats "
        f"({gates['archive_bias_reduction_factor']:.2f}x bias reduction, r={gates['pearson_r_rep64k_vs_10m']:.6f})"
    )
    print("-" * 116)
    print(
        f"{'Checkpoint':<52} {'L x d':<11} {'Tok(M)':>7} {'Off 10.49M':>11} "
        f"{'Rep64K':>9} {'Leg16K':>9} {'Rep-10M':>9} {'Leg-10M':>9}"
    )
    print("-" * 116)
    for rec in report["checkpoint_backfill_records"]:
        off_str = (
            f"{rec['official_10m_val_ce']:.4f}"
            if rec["official_10m_val_ce"] is not None
            else "   n/a"
        )
        rb_str = (
            f"{rec['rep64k_bias_vs_10m_nats']:+.4f}"
            if rec["rep64k_bias_vs_10m_nats"] is not None
            else "   n/a"
        )
        lb_str = (
            f"{rec['legacy_16k_bias_vs_10m_nats']:+.4f}"
            if rec["legacy_16k_bias_vs_10m_nats"] is not None
            else "   n/a"
        )
        lxd = f"{rec['num_layers']}L d={rec['complex_dim']}"
        print(
            f"{rec['checkpoint_label'][:51]:<52} {lxd:<11} {rec['tokens_M']:7.1f} "
            f"{off_str:>11} {rec['rep64k_val_ce']:9.4f} {rec['legacy_16k_val_ce']:9.4f} "
            f"{rb_str:>9} {lb_str:>9}"
        )

    print("\n" + "=" * 116)
    print("DUAL-YARDSTICK CROSS-RUN TRAJECTORY HARMONIZATION (Official/Rep64K vs. Exact Legacy 16K)")
    print("=" * 116)
    runs_by_key = {r["run_key"]: r for r in report["harmonized_run_trajectories"]["runs"]}
    show_keys = [k for k in KEY_TRAJECTORY_RUNS if k in runs_by_key]
    for rk in sorted(runs_by_key):
        if rk.startswith("w87") and rk not in show_keys:
            show_keys.append(rk)

    horizons = ("10M", "50M", "100M", "300M", "600M", "900M", "1800M")
    header = f"{'Run Key':<46} {'Native':<10} " + " ".join(f"{h:>8}" for h in horizons)
    print("[A] Harmonized Official 10.49M / Zero-Bias Rep64K Scale (True Leaderboard Scale):")
    print(header)
    print("-" * 116)
    for rk in show_keys:
        r = runs_by_key[rk]
        nat = "Rep64K" if r["native_midrun_yardstick"] == "rep_64k_shard0" else "Leg16K"
        cells = []
        for h in horizons:
            m = r["milestones"].get(h)
            cells.append(f"{m['official_or_rep64k_ce']:8.4f}" if m else f"{'---':>8}")
        print(f"{rk[:45]:<46} {nat:<10} " + " ".join(cells))

    print("\n[B] Exact Legacy 16K Scale (Directly Comparable to W85C's Plotted Solid Curve):")
    print(header)
    print("-" * 116)
    for rk in show_keys:
        r = runs_by_key[rk]
        nat = "Rep64K" if r["native_midrun_yardstick"] == "rep_64k_shard0" else "Leg16K"
        cells = []
        for h in horizons:
            m = r["milestones"].get(h)
            cells.append(f"{m['legacy_16k_ce']:8.4f}" if m else f"{'---':>8}")
        print(f"{rk[:45]:<46} {nat:<10} " + " ".join(cells))
    print("=" * 116 + "\n")


def main() -> int:
    args = _parse_args()
    dev = torch.device(args.device)
    report = backfill_all_local_checkpoints_on_rep64k(
        device=dev,
        checkpoints_root=args.checkpoints_root,
        cache_dir=args.cache_dir,
        live_logs_dir=args.live_logs_dir,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_backfill_and_harmonized_tables(report)
    print(f"[Saved JSON] {args.json_out} ({report['elapsed_sec']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
