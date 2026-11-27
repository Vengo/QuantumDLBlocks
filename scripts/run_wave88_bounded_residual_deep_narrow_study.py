#!/usr/bin/env python3
"""Wave 88 Bounded-Residual & Peri-Norm Deep-Narrow Local GPU Study CLI (`EXPERIMENT_PLAN_109.md`).

Executes the two-stage anti-swamping deep-narrow study on `local_rtx5060ti`:
1. **Stage A (`4,194,304`-token `24L, d=128` 3-Mode Anti-Swamping Screen + `Script 2` Jacobian Gate)**:
   Compares `R1` (`ODE_BOUNDED_HIGHWAY`), `R2` (`SPHERICAL_KET_GEODESIC`), and `R3` (`PERI_NORM_ODE_HIGHWAY`)
   to verify `max_layer_out_rms <= 350.0` (vs. `1.31e15` in `W87B`) and `grad_rms_min_over_max >= 0.10`.
2. **Stage B (`25,165,824`-token Controlled Deep-Narrow Matrix + Official `10,485,760`-Token Shard-0 Certification)**:
   Evaluates `W88A` (`24L, d=128`), `W88B` (`16L, d=192`), `W88C` (`20L, d=256`), and `W88D` (`6L, d=256`)
   directly against certified `Wave 87` (`W87A..W87E`) baselines.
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

from qdlblocks.benchmarks.wave87_depth_aspect_and_jacobian_lab import (
    DEFAULT_W87_CKPT_DIR,
    W87_LOCAL_EVAL_INTERVAL_TOKENS,
    W87_LOCAL_MAX_BATCH_TOKENS,
    W87_LOCAL_SEQ_LEN_1024,
    Wave87LocalRuntimeSpec,
)
from qdlblocks.benchmarks.wave88_bounded_residual_deep_narrow_lab import (
    W88_DEFAULT_TARGET_TOKENS,
    W88_SCREEN_TOKENS_4M,
    Wave88AspectVariant,
    Wave88ResidualEnvelopeMode,
    run_wave88_24l_anti_swamping_screen,
    run_wave88_bounded_deep_narrow_suite,
)

DEFAULT_SUMMARY_JSON: Path = REPO_ROOT / ".cache" / "wave88_bounded_residual_deep_narrow_summary.json"


def _resolve_variants(spec_str: str) -> tuple[Wave88AspectVariant, ...]:
    s = spec_str.strip()
    if not s or s.lower() == "all":
        return tuple(Wave88AspectVariant)
    if s.lower() == "core":
        return (
            Wave88AspectVariant.W88A_24L_D128,
            Wave88AspectVariant.W88B_16L_D192,
            Wave88AspectVariant.W88C_20L_D256,
        )
    by_val = {v.value: v for v in Wave88AspectVariant}
    out: list[Wave88AspectVariant] = []
    for raw in s.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok in Wave88AspectVariant.__members__:
            out.append(Wave88AspectVariant[tok])
        elif tok in by_val:
            out.append(by_val[tok])
        else:
            raise ValueError(f"Unknown Wave88AspectVariant {tok!r}")
    return tuple(out)


def _resolve_envelope_mode(raw: str) -> Wave88ResidualEnvelopeMode | None:
    s = raw.strip()
    if not s or s.lower() == "auto":
        return None
    if s in Wave88ResidualEnvelopeMode.__members__:
        return Wave88ResidualEnvelopeMode[s]
    return Wave88ResidualEnvelopeMode(s)


def _load_w87_map() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not DEFAULT_W87_CKPT_DIR.exists():
        return out
    for p in sorted(DEFAULT_W87_CKPT_DIR.glob("*_arm_summary.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("run_key"):
                out[str(rec["run_key"])] = rec
        except Exception:
            continue
    return out


def _print_stage_a_table(screen: dict[str, Any]) -> None:
    print("\n" + "=" * 124)
    print("WAVE 88 STAGE A — 24L d=128 3-MODE ANTI-SWAMPING SCREEN (4.19M TOKENS + SCRIPT 2 GATE)")
    print("=" * 124)
    print(
        f"{'Envelope Mode':<34} {'Rep64K CE':>10} {'Leg16K CE':>10} {'MaxOutRMS':>11} "
        f"{'Grad min/max':>13} {'Jac min/max':>12} {'Tok/s':>9} {'Gate?':>7}"
    )
    print("-" * 124)
    for r in screen["arms"]:
        jac = r["skip_and_jacobian_audit"]
        gate_s = "PASS" if r["passes_anti_swamping_gate"] else "FAIL"
        print(
            f"{r['envelope_mode']:<34} {r['final_rep64k_val_ce']:10.4f} "
            f"{r['final_legacy_16k_val_ce']:10.4f} {r['max_layer_out_rms']:11.2f} "
            f"{jac['grad_rms_min_over_max']:13.4f} {jac['jacobian_min_over_max']:12.4f} "
            f"{r['tok_per_s']:9.0f} {gate_s:>7}"
        )
    print("-" * 124)
    print(
        f"Stage A Winner: {screen['winning_envelope_mode']} | "
        f"Rep64K={screen['winning_rep64k_val_ce']:.4f} | "
        f"MaxOutRMS={screen['winning_max_layer_out_rms']:.2f} (vs 1.31e15 in W87B!) | "
        f"Grad min/max={screen['winning_grad_min_over_max']:.4f}"
    )
    print("=" * 124)


def _print_stage_b_table(summary: dict[str, Any]) -> None:
    w87_map = _load_w87_map()
    print("\n" + "=" * 132)
    print(
        f"WAVE 88 STAGE B — CONTROLLED DEEP-NARROW MATRIX ({summary['chosen_envelope_mode']}) vs. SWAMPED WAVE 87"
    )
    print("=" * 132)
    print(
        f"{'Run Key':<48} {'L x d':<10} {'Off 10.49M':>10} {'vs W87':>9} {'Rep64K':>8} "
        f"{'MaxOutRMS':>10} {'Grad m/M':>9} {'Tok/s':>8} {'Gate?':>6}"
    )
    print("-" * 132)
    for r in summary["arms"]:
        lxd = f"{r['num_layers']}L d={r['complex_dim']}"
        off_ce = r["official_10m_val_ce"]
        off_s = f"{off_ce:10.4f}" if off_ce is not None else "       N/A"
        w87_ref = w87_map.get(r["matched_w87_key"])
        if off_ce is not None and w87_ref and w87_ref.get("official_10m_val_ce") is not None:
            delta_s = f"{off_ce - float(w87_ref['official_10m_val_ce']):+9.4f}"
        else:
            delta_s = "      N/A"
        jac = r["skip_and_jacobian_audit"]
        gate_s = "PASS" if r["passes_anti_swamping_gate"] else "FAIL"
        print(
            f"{r['run_key'][:47]:<48} {lxd:<10} {off_s} {delta_s} {r['final_rep64k_val_ce']:8.4f} "
            f"{r['max_layer_out_rms']:10.2f} {jac['grad_rms_min_over_max']:9.4f} "
            f"{r['tok_per_s']:8.0f} {gate_s:>6}"
        )
    print("-" * 132)
    for k, v in summary["hypothesis_comparisons"].items():
        print(f"  * {k}: {v}")
    fit = summary["bivariate_depth_width_scaling_law"]
    if fit.get("anchor_count", 0) >= 3 and "r2" in fit:
        print(
            f"  * Anti-Swamping Bivariate Fit (n={fit['anchor_count']}, R^2={fit['r2']:.4f}): "
            f"dCE/d(ln L)={fit['slope_d_ce_per_ln_layers']:+.4f} "
            f"({fit['nats_gained_per_doubling_depth_fixed_width']:+.4f} nats/2x L) | "
            f"dCE/d(ln D)={fit['slope_d_ce_per_ln_real_dim']:+.4f} | "
            f"Iso-Trunk-FLOP slope={fit['iso_trunk_flop_slope_bL_minus_half_bD']:+.4f}"
        )
    print("=" * 132 + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Wave 88 Bounded-Residual & Peri-Norm Deep-Narrow Local GPU Study (Plan 109)."
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="all",
        help="'all', 'core' (W88A,W88B,W88C), or comma-separated Wave88AspectVariant names.",
    )
    parser.add_argument(
        "--envelope-mode",
        type=str,
        default="auto",
        help="'auto' (pick Stage A winner) or explicit Wave88ResidualEnvelopeMode value.",
    )
    parser.add_argument(
        "--screen-24l-only",
        action="store_true",
        help="Run only Stage A (4.19M-token 24L d=128 3-mode anti-swamping screen) and exit.",
    )
    parser.add_argument(
        "--no-screen-24l-first",
        action="store_true",
        help="Skip Stage A 24L screen and run Stage B directly with --envelope-mode.",
    )
    parser.add_argument(
        "--screen-tokens",
        type=int,
        default=W88_SCREEN_TOKENS_4M,
        help="Token horizon for Stage A 24L 3-mode screen (default: 4,194,304).",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=W88_DEFAULT_TARGET_TOKENS,
        help="Token horizon per Stage B arm (default: 25,165,824).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=W87_LOCAL_SEQ_LEN_1024,
        help="Sequence length (default: 1024).",
    )
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=W87_LOCAL_MAX_BATCH_TOKENS,
        help="Maximum dynamic batch tokens (default: 65,536).",
    )
    parser.add_argument(
        "--eval-interval-tokens",
        type=int,
        default=W87_LOCAL_EVAL_INTERVAL_TOKENS,
        help="Mid-run Rep64K evaluation interval in tokens (default: 5,242,880).",
    )
    parser.add_argument(
        "--reuse-completed",
        action="store_true",
        help="Reuse already-certified .cache/checkpoints/wave88/*_arm_summary.json arms.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable per-block CUDA torch.compile.",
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
        help="Output summary JSON path.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    dev = torch.device(args.device)
    if args.screen_24l_only:
        screen = run_wave88_24l_anti_swamping_screen(
            device=dev,
            screen_tokens=args.screen_tokens,
            seq_len=args.seq_len,
            reuse_completed=args.reuse_completed,
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(screen, indent=2), encoding="utf-8")
        _print_stage_a_table(screen)
        print(f"[Saved Stage A JSON] {args.json_out}")
        return 0

    variants = _resolve_variants(args.variants)
    env_mode = _resolve_envelope_mode(args.envelope_mode)
    runtime = Wave87LocalRuntimeSpec(
        target_tokens=args.target_tokens,
        seq_len=args.seq_len,
        max_batch_tokens=args.max_batch_tokens,
        eval_interval_tokens=args.eval_interval_tokens,
        compile_cuda=(not args.no_compile),
    )
    summary = run_wave88_bounded_deep_narrow_suite(
        variants=variants,
        runtime=runtime,
        device=dev,
        envelope_mode=env_mode,
        screen_24l_first=(not args.no_screen_24l_first),
        summary_json_path=args.json_out,
        reuse_completed=args.reuse_completed,
    )
    if summary.get("stage_a_24l_screen") is not None:
        _print_stage_a_table(summary["stage_a_24l_screen"])
    _print_stage_b_table(summary)
    print(f"[Saved Wave 88 Summary JSON] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
