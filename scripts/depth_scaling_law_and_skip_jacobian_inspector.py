#!/usr/bin/env python3
"""Depth Scaling Law & Layerwise Skip/Jacobian Mechanistic Inspector CLI (`Wave 87` / `EXPERIMENT_PLAN_108.md`).

Promoted from `scripts/TOOLING_BACKLOG.md` (`Wave 87`, Script 2):
1. Audits locally cached smaller/medium Quantum Baton checkpoints (`W77 4L d=256`, `W79 6L d=256`,
   `W80/W81 6L d=384`, `W82/W83B 8L d=512`) and deep-narrow `Wave 87` checkpoints (`6L..24L, d=128..256`)
   on real `Rep64K` `FineWeb` tokens, measuring:
   - Exact autograd CE loss-gradient RMS across layers `0..L`,
   - Hutchinson Rademacher VJP Jacobian propagation norms,
   - Per-layer relative residual velocity & `RMSMatchedHeadGatedUNetSkip` encoder-to-decoder gate openness.
2. Fits bivariate `(L, D)` scaling laws across both controlled `Wave 87` (`25.17M` tok) arms and
   `100M / 300M / 900M` Official `10.49M` Shard-0 milestones (`W77..W86`).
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

from qdlblocks.benchmarks.historical_rep64k_backfill_and_comparability import (
    DEFAULT_CHECKPOINTS_ROOT,
    DEFAULT_LIVE_LOGS_DIR,
)
from qdlblocks.benchmarks.wave87_depth_aspect_and_jacobian_lab import (
    DEFAULT_W87_CKPT_DIR,
    JACOBIAN_HUTCHINSON_PROBES,
    fit_depth_and_aspect_scaling_laws,
    inspect_checkpoint_skip_gates_and_jacobians,
)

from qdlblocks.benchmarks.wave88_bounded_residual_deep_narrow_lab import DEFAULT_W88_CKPT_DIR

DEFAULT_JSON_OUT: Path = REPO_ROOT / ".cache" / "wave87_depth_jacobian_and_scaling_audit.json"
REPRESENTATIVE_HISTORICAL_STEMS: tuple[str, ...] = (
    "w77_w77_r4_mup_4l_d256_100m_confirm_wsd",
    "w79_w79_v3_fused_unified_6l_d256_300m_wsd_spin_100m_quenched",
    "w79_w79_v3_fused_unified_6l_d256_300m_wsd_spin_final",
    "w80_w80_s2_d384_6l_t1024_100m_wsd_spin_final",
    "w81_w80_s2_d384_6l_t1024_bf16_padded_bos_aligned_100pct_ramped_300m_wsd_final",
    "w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd_final",
    "w83b_w82_s4_d512_8l_t1024_ve3_leaky_gatedskip_900m_wsd_trajectory_soup",
    "w85a_w82_branch600m_cd33_floor01_900m_certified_final",
)


def _discover_default_jacobian_checkpoints(checkpoints_root: Path) -> list[Path]:
    by_stem = {p.stem: p for p in sorted(checkpoints_root.rglob("*.pt"))}
    chosen: list[Path] = []
    for stem in REPRESENTATIVE_HISTORICAL_STEMS:
        if stem in by_stem:
            chosen.append(by_stem[stem])
    for sub_name, fallback_dir in (("wave87", DEFAULT_W87_CKPT_DIR), ("wave88", DEFAULT_W88_CKPT_DIR)):
        sub_dir = checkpoints_root / sub_name if (checkpoints_root / sub_name).exists() else fallback_dir
        if sub_dir.exists():
            for pt in sorted(sub_dir.glob("*.pt")):
                low = pt.stem.lower()
                if "smoke" not in low and "screen24l" not in low and pt not in chosen:
                    chosen.append(pt)
    return chosen


def _collect_100m_official_scaling_anchors(live_logs_dir: Path) -> list[dict[str, Any]]:
    """Gather exact `100M`-token Official `10.49M` Shard-0 `(L, D_real)` anchors across `Waves 77..86`."""
    anchors: list[dict[str, Any]] = [
        {"run_key": "w77_4l_d256_100m", "num_layers": 4, "real_dim": 512, "official_10m_val_ce": 4.30871},
        {"run_key": "w79_6l_d256_100m", "num_layers": 6, "real_dim": 512, "official_10m_val_ce": 4.31827},
        {"run_key": "w80_6l_d384_100m", "num_layers": 6, "real_dim": 768, "official_10m_val_ce": 4.14961},
        {"run_key": "w82_8l_d512_100m", "num_layers": 8, "real_dim": 1024, "official_10m_val_ce": 3.98904},
        {"run_key": "w83b_8l_d512_ve3_100m", "num_layers": 8, "real_dim": 1024, "official_10m_val_ce": 3.93855},
        {"run_key": "w83c_12l_d512_ve3_100m", "num_layers": 12, "real_dim": 1024, "official_10m_val_ce": 3.95630},
        {"run_key": "w85c_12l_d512_ketflow_100m", "num_layers": 12, "real_dim": 1024, "official_10m_val_ce": 3.85290},
    ]
    for rk in (
        "w86a_20l_d512_ve4_ketflow_t2048_rapid900m_wsd",
        "w86b_24l_d512_ve4_ketflow_t2048_rapid900m_wsd",
    ):
        rf = live_logs_dir / f"{rk}_results.json"
        if not rf.exists():
            continue
        try:
            data = json.loads(rf.read_text(encoding="utf-8"))
            for m in data.get("official_10m_milestones") or []:
                if abs(float(m.get("tokens_M", 0.0)) - 100.0) <= 5.0 and m.get("val_ce") is not None:
                    anchors.append(
                        {
                            "run_key": f"{rk}_100m",
                            "num_layers": int(data["num_layers"]),
                            "real_dim": int(data["embed_dim"]),
                            "official_10m_val_ce": float(m["val_ce"]),
                        }
                    )
                    break
        except Exception:
            continue
    return anchors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect layerwise Skip/Jacobian propagation across 4L..24L Quantum Baton checkpoints."
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="",
        help="Optional comma-separated .pt paths; defaults to local smaller/medium + Wave 87/88 checkpoints.",
    )
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        default=DEFAULT_CHECKPOINTS_ROOT,
        help="Root checkpoints directory when --checkpoints is omitted.",
    )
    parser.add_argument(
        "--live-logs-dir",
        type=Path,
        default=DEFAULT_LIVE_LOGS_DIR,
        help="Directory containing *_results.json for 100M Official Shard-0 scaling anchors.",
    )
    parser.add_argument(
        "--hutchinson-probes",
        type=int,
        default=JACOBIAN_HUTCHINSON_PROBES,
        help="Number of Rademacher VJP probes per checkpoint.",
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


def _print_jacobian_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 126)
    print("WAVES 87–88 — LAYERWISE SKIP-GATE, OUT-RMS, & AUTOGRAD JACOBIAN MECHANISTIC INSPECTOR (4L..24L)")
    print("=" * 126)
    print(
        f"{'Checkpoint':<50} {'L x d':<10} {'D/L':>6} {'MaxOutRMS':>11} {'x0 Grad':>9} "
        f"{'Grad min/max':>12} {'Jac min/max':>11} {'Skip Gate':>10} {'Gate?':>6}"
    )
    print("-" * 126)
    for rec in report["checkpoint_audits"]:
        lxd = f"{rec['num_layers']}L d={rec['complex_dim']}"
        ok_str = "PASS" if rec["passes_non_vanishing_gate"] else "WARN"
        max_rms = max((float(p["out_rms"]) for p in rec.get("per_layer", [])), default=0.0)
        rms_str = f"{max_rms:11.2f}" if max_rms < 1.0e5 else f"{max_rms:11.2e}"
        print(
            f"{rec['label'][:49]:<50} {lxd:<10} {rec['aspect_ratio_d_real_over_l']:6.1f} {rms_str} "
            f"{rec['x0_ce_grad_rms']:9.5f} {rec['grad_rms_min_over_max']:12.4f} "
            f"{rec['jacobian_min_over_max']:11.4f} {rec['mean_unet_skip_gate']:10.4f} {ok_str:>6}"
        )
    print("-" * 126)
    for tag, fit in (
        ("Wave 87 Swamped 25.17M Local Matrix", report["scaling_laws"]["wave87_25m_local_fit"]),
        ("Wave 88 Anti-Swamping 25.17M Local Matrix", report["scaling_laws"]["wave88_25m_anti_swamping_fit"]),
        ("100M-Token Official 10.49M Cross-Wave Matrix", report["scaling_laws"]["official_100m_cross_wave_fit"]),
    ):
        if fit.get("anchor_count", 0) >= 3 and "r2" in fit:
            print(
                f"[{tag}] n={fit['anchor_count']} | R^2={fit['r2']:.4f} | "
                f"dCE/d(ln L)={fit['slope_d_ce_per_ln_layers']:+.4f} "
                f"({fit['nats_gained_per_doubling_depth_fixed_width']:+.4f} nats/2x L) | "
                f"dCE/d(ln D)={fit['slope_d_ce_per_ln_real_dim']:+.4f} | "
                f"Iso-Trunk-FLOP slope={fit['iso_trunk_flop_slope_bL_minus_half_bD']:+.4f}"
            )
    print("=" * 126 + "\n")


def main() -> int:
    args = _parse_args()
    dev = torch.device(args.device)
    if args.checkpoints.strip():
        ckpt_paths = [Path(s.strip()) for s in args.checkpoints.split(",") if s.strip()]
    else:
        ckpt_paths = _discover_default_jacobian_checkpoints(args.checkpoints_root)

    audits: list[dict[str, Any]] = []
    w87_rows: list[dict[str, Any]] = []
    w88_rows: list[dict[str, Any]] = []
    w87_shallow_6l_by_dim: dict[int, dict[str, Any]] = {}
    w88_has_6l_dims: set[int] = set()
    for pt in ckpt_paths:
        rec = inspect_checkpoint_skip_gates_and_jacobians(
            ckpt_path=pt,
            device=dev,
            hutchinson_probes=args.hutchinson_probes,
        )
        audits.append(rec)
        if pt.stem.startswith("w87") and rec.get("official_10m_val_ce") is not None:
            w87_rows.append(rec)
            if int(rec["num_layers"]) == 6:
                w87_shallow_6l_by_dim[int(rec["complex_dim"])] = rec
        elif pt.stem.startswith("w88") and rec.get("official_10m_val_ce") is not None:
            w88_rows.append(rec)
            if int(rec["num_layers"]) == 6:
                w88_has_6l_dims.add(int(rec["complex_dim"]))

    for c_dim, shallow_rec in sorted(w87_shallow_6l_by_dim.items()):
        if w88_rows and c_dim not in w88_has_6l_dims:
            w88_rows.append(shallow_rec)

    anchors_100m = _collect_100m_official_scaling_anchors(args.live_logs_dir)
    report = {
        "wave_id": "W88" if w88_rows else "W87",
        "plan_id": "EXPERIMENT_PLAN_109" if w88_rows else "EXPERIMENT_PLAN_108",
        "checkpoints_inspected": len(audits),
        "all_pass_non_vanishing_gate": all(bool(a["passes_non_vanishing_gate"]) for a in audits),
        "w88_all_pass_non_vanishing_gate": all(
            bool(a["passes_non_vanishing_gate"])
            for a in audits
            if str(a.get("label", "")).startswith("w88")
        ),
        "checkpoint_audits": audits,
        "official_100m_anchors": anchors_100m,
        "scaling_laws": {
            "wave87_25m_local_fit": fit_depth_and_aspect_scaling_laws(w87_rows),
            "wave88_25m_anti_swamping_fit": fit_depth_and_aspect_scaling_laws(w88_rows),
            "official_100m_cross_wave_fit": fit_depth_and_aspect_scaling_laws(anchors_100m),
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_jacobian_summary(report)
    print(f"[Saved JSON] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
