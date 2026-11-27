#!/usr/bin/env python3
"""Official `FineWeb` Shard-0 Calibration-Gap Analyzer & `65,536`-Token Representative Slice CLI (`Wave 86` / `EXPERIMENT_PLAN_107.md`).

Profiles all `5,120` blocks (`10,485,760` tokens) of `fineweb_val_000000.bin`, attributes the
`+0.0745`-nat bias between legacy `0..16,384` screening and Official `10.49M` Shard-0 across
`Waves 79–85`, constructs the zero-leakage `65,536`-token (`32 x 2,048`) Corpus-Stratified
Representative Slice, and cross-validates exact per-block neural NLLs on held-out checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    DEFAULT_FINEWEB_CACHE_DIR,
    build_full_calibration_gap_and_rep64k_report,
)

DEFAULT_JSON_OUT: Path = REPO_ROOT / ".cache" / "shard0_calibration_gap_and_64k_slice.json"

DEFAULT_HELD_OUT_CHECKPOINTS: tuple[tuple[str, Path], ...] = (
    (
        "W82_8L_ve0_100M",
        REPO_ROOT
        / ".cache/checkpoints/wave82/w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd_milestone_100m_slowema.pt",
    ),
    (
        "W83B_8L_ve3_300M",
        REPO_ROOT
        / ".cache/checkpoints/wave83b/w83b_w82_s4_d512_8l_t1024_ve3_leaky_gatedskip_900m_wsd_milestone_300m_slowema.pt",
    ),
    (
        "W82_8L_ve0_900M_final",
        REPO_ROOT
        / ".cache/checkpoints/wave82/w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd_final.pt",
    ),
    (
        "W85A_8L_ve0_branch900M",
        REPO_ROOT
        / ".cache/checkpoints/wave85/w85a_w82_branch600m_cd33_floor01_900m_certified_final.pt",
    ),
    (
        "W83B_8L_ve3_900M_soup",
        REPO_ROOT
        / ".cache/checkpoints/wave83b/w83b_w82_s4_d512_8l_t1024_ve3_leaky_gatedskip_900m_wsd_trajectory_soup.pt",
    ),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device for in-doc copy mask and held-out checkpoint NLL evaluation.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_FINEWEB_CACHE_DIR,
        help="Directory containing fineweb_val_000000.bin and fineweb_train_000001.bin.",
    )
    parser.add_argument(
        "--skip-checkpoints",
        action="store_true",
        help="Run corpus-only 5,120-block stratification + historical run regression without loading .pt weights.",
    )
    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=5,
        help="Maximum number of held-out .pt checkpoints to cross-validate.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help="Output JSON report path.",
    )
    return parser.parse_args()


def _print_markdown_summary(report: dict) -> None:
    hist = report.get("historical_waves79_85_calibration_regression", {})
    print("\n=== Official FineWeb Shard-0 Calibration-Gap & Representative 64K Slice Report ===")
    print(
        f"Selected 32 x 2048 Block Indices ({report['selected_rep64k_tokens']:,} tok): "
        f"{tuple(report['selected_rep64k_block_indices_2048'])}"
    )
    print(f"Constant tuple matches selected: {report['constant_matches_selected']}")
    if hist.get("pair_count", 0) >= 2:
        print(
            f"\n[Historical Waves 79-85 ({hist['pair_count']} milestone pairs)] "
            f"Mean(CE_10.49M - CE_16K) = +{hist['mean_gap_10m_minus_16k_nats']:.4f} +/- {hist['std_gap_nats']:.4f} nats "
            f"| OLS: CE_10.49M = {hist['ols_slope']:.4f} * CE_16K + {hist['ols_intercept']:+.4f} "
            f"(r = {hist['pearson_r']:.5f}, RMSE = {hist['ols_rmse_nats']:.4f})"
        )

    print("\n[Corpus Covariate Bias vs. Full 10.49M Shard-0 (5,120 blocks)]")
    leg_p = report["corpus_profile_legacy_16k_vs_population"]
    rep_p = report["corpus_profile_rep64k_vs_population"]
    for feat in leg_p:
        print(
            f"  - {feat:20s}: Pop={leg_p[feat]['pop_mean']:.5f} | "
            f"Legacy16K={leg_p[feat]['slice_mean']:.5f} ({leg_p[feat]['z_score_bias']:+.3f} sigma) | "
            f"Rep64K={rep_p[feat]['slice_mean']:.5f} ({rep_p[feat]['z_score_bias']:+.4f} sigma)"
        )

    ckpts = report.get("held_out_checkpoint_slice_comparisons", [])
    if ckpts:
        print("\n[Out-of-Sample Quantum Baton Cross-Validation (0 QuantumDLBlocks Selection Leakage)]")
        print(
            f"{'Checkpoint':24s} | {'Official 10.49M':>15s} | {'Legacy 16K (Bias)':>19s} | "
            f"{'Corpus7D 64K (Bias)':>20s} | {'Rep8D 64K (Bias)':>18s}"
        )
        print("-" * 108)
        for c in ckpts:
            print(
                f"{c['checkpoint_label']:24s} | {c['official_10m_ce']:15.4f} | "
                f"{c['legacy_16k_prefix_ce']:8.4f} ({c['legacy_16k_bias_nats']:+.4f}) | "
                f"{c['corpus_7d_64k_ce']:9.4f} ({c['corpus_7d_64k_bias_nats']:+.4f}) | "
                f"{c['rep_stratified_64k_ce']:7.4f} ({c['rep_stratified_64k_bias_nats']:+.4f})"
            )
        sg = report["summary_gates"]
        print(
            f"\nGates: Mean|Bias_16K| = {sg['mean_legacy_16k_abs_bias_nats']:.5f} -> "
            f"Mean|Bias_Corpus7D| = {sg['mean_corpus7d_64k_abs_bias_nats']:.5f} -> "
            f"Mean|Bias_Rep64K| = {sg['mean_rep64k_abs_bias_nats']:.5f} nats "
            f"(Max = {sg['max_rep64k_abs_bias_nats']:.5f}, {sg['bias_reduction_factor_vs_16k']}x reduction, "
            f"r = {sg['pearson_r_rep64k_vs_10m']:.6f}, PASS={sg['passes_5mnat_bias_gate']})"
        )


def main() -> None:
    args = _parse_args()
    dev = torch.device(args.device)
    ckpts = (
        []
        if args.skip_checkpoints
        else list(DEFAULT_HELD_OUT_CHECKPOINTS[: max(0, int(args.max_checkpoints))])
    )
    report = build_full_calibration_gap_and_rep64k_report(
        checkpoints=ckpts,
        device=dev,
        cache_dir=args.cache_dir,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_markdown_summary(report)
    print(f"\nSaved full JSON report -> {args.json_out}")


if __name__ == "__main__":
    main()
