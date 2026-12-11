#!/usr/bin/env python3
"""Wave 111 Full-Horizon Unconstrained Chinchilla Refitter (Waves 108-111).

When to Use This Script:
- Refit the consistent-`Rep64K` Chinchilla scaling law `L(N, D) = E + A / N^alpha + B / D^beta`
  after incorporating all completed Wave 109-111 long-horizon anchors (`8Lx768 @ 3.20B`,
  `6Lx512 C1 @ 2.10B`, `8Lx512 C1 @ 1.50B`, `6Lx768 C1 @ 1.50B`, `CUDA 6Lx512 C1 @ 800M`,
  and Wave 110 `250M` controls).
- Rank Wave 112 candidate architectures (`6Lx768`, `8Lx768`, `10Lx768`, `12Lx768`, `6Lx1024`,
  `8Lx1024`, `12Lx1024`) by FLOPs, `V5E1` wall-clock hours, and CU budget to reach both
  `Rep64K <= 3.300` (which certified `3.285` Official `10.49M` with continuous `P4` carry)
  and `Rep64K <= 3.280` (sub-`3.280` raw without carry).

Why It Was Built & Provenance (`Wave 111` / `EXPERIMENT_PLAN_131.md` / Rule 4 & Rule 6):
- Reuses `fit_unconstrained_chinchilla`, `compute_wave108_analytical_flops_and_params`, and
  `load_consistent_rep64k_records` directly from `scripts/refit_wave108_chinchilla_laws.py`
  without modifying any frozen Wave 108/109 module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from refit_wave108_chinchilla_laws import (  # noqa: E402
    ArchSpec,
    DEFAULT_FIT_JSON,
    TPU_V5E1_CU_PER_HOUR,
    compute_wave108_analytical_flops_and_params,
    fit_unconstrained_chinchilla,
    load_consistent_rep64k_records,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_OUT_JSON: Path = REPO_ROOT / ".cache" / "diagnostics" / "wave111_chinchilla_refit.json"
DEFAULT_LIVE_LOGS: Path = REPO_ROOT / ".cache" / "live_logs"

# Calibrated Rep64K targets:
# - 3.300 Rep64K -> ~3.280 Official 10.49M with Wave 109 continuous P4 carry (-0.020 gap observed on w109: 3.3056 -> 3.2852)
# - 3.285 Rep64K -> ~3.265 Official 10.49M with continuous P4 carry (comfortable sub-3.280 margin)
TARGET_REP64K_CARRY_3280: float = 3.300
TARGET_REP64K_SUB3280_SAFE: float = 3.280

# Wave 110 C1 (U1+M1+E1) empirical gain measured on 8Lx768 @ 250M Official 10.49M (-0.00494 -0.00342 -0.00453)
W110_C1_ADDITIVE_GAIN_NATS: float = 0.0129

# Additional Wave 109-112 completed JSON anchors: (run_key, rel_json_path, num_layers, d_c, n_heads, is_c1)
WAVE109_111_ANCHOR_SPECS: tuple[tuple[str, str, int, int, int, bool], ...] = (
    ("w109_track_a_8l768_3p2b", ".cache/live_logs/w109_track_a_8l768_3p2b_results.json", 8, 768, 12, False),
    ("w110_ctrl_w109_combo_250m", ".cache/live_logs/w110_ctrl_w109_combo_250m_results.json", 8, 768, 12, False),
    ("w111_v5e1_6l512_c1_2p1b", ".cache/live_logs/w111_v5e1_6l512_c1_2p1b_results.json", 6, 512, 8, True),
    ("w111_v5e1_8l512_c1_1p5b", ".cache/live_logs/w111_v5e1_8l512_c1_1p5b_results.json", 8, 512, 8, True),
    ("w111_v5e1_6l768_c1_1p5b", ".cache/live_logs/w111_v5e1_6l768_c1_1p5b_results.json", 6, 768, 12, True),
    ("w111_cuda_6l512_c1_800m", ".cache/wave111_cuda_6l512_c1_800m_results.json", 6, 512, 8, True),
    ("w112_a2_ent_cayley_250m", ".cache/live_logs/w112_a2_ent_cayley_250m_results.json", 8, 768, 12, True),
    ("w112_a3_wy_damped_250m", ".cache/live_logs/w112_a3_wy_damped_250m_results.json", 8, 768, 12, True),
    ("w112_frontier_6l1024_1p5b", ".cache/live_logs/w112_frontier_6l1024_1p5b_results.json", 6, 1024, 16, True),
    ("w112_flagship_8l768_3p2b", ".cache/live_logs/w112_flagship_8l768_3p2b_results.json", 8, 768, 12, True),
    ("w113_flagship_8l768_3p2b", ".cache/live_logs/w113_flagship_8l768_3p2b_results.json", 8, 768, 12, True),
    ("w113_flagship_6l1024_3p2b", ".cache/live_logs/w113_flagship_6l1024_3p2b_results.json", 6, 1024, 16, True),
)

# Measured V5E1 steady throughputs (tok/s) for Wave 111/112 candidate architectures
MEASURED_V5E1_TPS: dict[str, float] = {
    "6Lx512": 84_018.0,
    "8Lx512": 68_925.0,
    "6Lx768": 50_405.0,
    "8Lx768": 40_266.0,
    "10Lx768": 36_200.0,
    "12Lx768": 30_800.0,
    "6Lx1024": 31_725.0,
    "8Lx1024": 28_000.0,
    "12Lx1024": 19_500.0,
}

WAVE112_LADDER: tuple[tuple[str, int, int, int], ...] = (
    ("6Lx512", 6, 512, 8),
    ("8Lx512", 8, 512, 8),
    ("6Lx768", 6, 768, 12),
    ("8Lx768", 8, 768, 12),
    ("10Lx768", 10, 768, 12),
    ("12Lx768", 12, 768, 12),
    ("6Lx1024", 6, 1024, 16),
    ("8Lx1024", 8, 1024, 16),
    ("12Lx1024", 12, 1024, 16),
)

HEAD_DIM_DEFAULT: int = 64
EVAL_WALL_HOURS_FIXED: float = 6.5
MIN_DENOM_EPS: float = 1.0e-9
REF_K_EFF_FLOPS_PER_N: float = 9.75


@dataclass(frozen=True)
class Wave111RefitConfig:
    """CLI configuration for the Wave 111 full-horizon Chinchilla refitter."""

    w108_fit_json: Path
    out_json: Path


def _extract_wave109_111_records() -> list[dict[str, Any]]:
    """Load completed Wave 109-111 JSONs with analytical `N_active` & `Rep64K` EMA CE."""
    out: list[dict[str, Any]] = []
    for rk, rel_path, nl, dc, nh, is_c1 in WAVE109_111_ANCHOR_SPECS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        spec = ArchSpec(arch=f"{nl}Lx{dc}", num_layers=nl, d_c=dc, n_heads=nh, tail_dim=dc)
        ana = compute_wave108_analytical_flops_and_params(spec)
        ema_ce = blob.get("rep64k_ema_final", {}).get("val_ce")
        if ema_ce is None:
            ema_ce = blob.get("final_ema_rep64k_ce")
        raw_ce = blob.get("rep64k_final_raw", {}).get("val_ce")
        if raw_ce is None:
            raw_ce = blob.get("final_raw_rep64k_ce")
        val_ce = float(ema_ce if ema_ce is not None else raw_ce)
        tokens = float(blob["tokens_seen"])
        tps = float(blob.get("steady_tok_per_s", blob.get("avg_tok_per_s", 0.0)))
        out.append(
            {
                "run_key": rk,
                "num_layers": nl,
                "d_c": dc,
                "n_active": float(ana["n_active"]),
                "tokens": tokens,
                "val_ce": val_ce,
                "steady_tok_per_s": tps,
                "is_c1": is_c1,
                "flops_per_tok": float(ana["model_flops_per_tok"]),
            }
        )
    return out


def _predict_ce(fit: dict[str, Any], n_active: float, tokens: float) -> float:
    """Evaluate `E + A / N^alpha + B / D^beta` for a fitted Chinchilla law."""
    return (
        float(fit["E"])
        + float(fit["A"]) * (n_active ** (-float(fit["alpha"])))
        + float(fit["B"]) * (tokens ** (-float(fit["beta"])))
    )


def _solve_tokens_for_ce(fit: dict[str, Any], n_active: float, target_ce: float) -> float | None:
    """Invert `L(N, D) = target_ce` for required tokens `D`, or return `None` if unreachable."""
    rem = target_ce - float(fit["E"]) - float(fit["A"]) * (n_active ** (-float(fit["alpha"])))
    if rem <= MIN_DENOM_EPS:
        return None
    return float((float(fit["B"]) / rem) ** (1.0 / float(fit["beta"])))


def build_wave112_ladder(fit: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank Wave 112 candidate architectures on FLOPs, wall-clock, and 6.5h V5E1 budget."""
    rows: list[dict[str, Any]] = []
    for name, nl, dc, nh in WAVE112_LADDER:
        spec = ArchSpec(arch=name, num_layers=nl, d_c=dc, n_heads=nh, tail_dim=dc)
        ana = compute_wave108_analytical_flops_and_params(spec)
        n_act = float(ana["n_active"])
        f_tok = float(ana["model_flops_per_tok"])
        tps = float(MEASURED_V5E1_TPS[name])
        d_6p5h = tps * EVAL_WALL_HOURS_FIXED * 3600.0
        ce_6p5h = _predict_ce(fit, n_act, d_6p5h)
        ce_1p5b = _predict_ce(fit, n_act, 1.5e9)
        ce_3p2b = _predict_ce(fit, n_act, 3.2e9)
        d_3300 = _solve_tokens_for_ce(fit, n_act, TARGET_REP64K_CARRY_3280)
        d_3280 = _solve_tokens_for_ce(fit, n_act, TARGET_REP64K_SUB3280_SAFE)
        rows.append(
            {
                "arch": name,
                "n_active_m": round(n_act / 1e6, 2),
                "gflops_per_tok": round(f_tok / 1e9, 3),
                "v5e1_tps": round(tps, 0),
                "pred_ce_at_1p5b": round(ce_1p5b, 4),
                "pred_ce_at_3p2b": round(ce_3p2b, 4),
                "pred_ce_at_6p5h_v5e1": round(ce_6p5h, 4),
                "tok_b_for_3300": round(d_3300 / 1e9, 2) if d_3300 else None,
                "v5e1_hr_for_3300": round(d_3300 / (tps * 3600.0), 2) if d_3300 else None,
                "v5e1_cu_for_3300": round((d_3300 / (tps * 3600.0)) * TPU_V5E1_CU_PER_HOUR, 1) if d_3300 else None,
                "eflops_for_3300": round((d_3300 * f_tok) / 1e18, 2) if d_3300 else None,
                "tok_b_for_3280": round(d_3280 / 1e9, 2) if d_3280 else None,
                "v5e1_hr_for_3280": round(d_3280 / (tps * 3600.0), 2) if d_3280 else None,
                "v5e1_cu_for_3280": round((d_3280 / (tps * 3600.0)) * TPU_V5E1_CU_PER_HOUR, 1) if d_3280 else None,
                "eflops_for_3280": round((d_3280 * f_tok) / 1e18, 2) if d_3280 else None,
                "n_floor_ce": round(float(fit["E"]) + float(fit["A"]) * (n_act ** (-float(fit["alpha"]))), 4),
            }
        )
    return rows


def run_wave111_refit(cfg: Wave111RefitConfig) -> dict[str, Any]:
    """Execute combined Wave 108-111 unconstrained Chinchilla refit and write JSON report."""
    w108_recs = load_consistent_rep64k_records((cfg.w108_fit_json,))
    new_recs = _extract_wave109_111_records()
    all_recs = w108_recs + new_recs

    # Fit 1: All Wave 108-111 anchors jointly (raw Rep64K EMA)
    fit_all = fit_unconstrained_chinchilla(all_recs, k_eff_ref=REF_K_EFF_FLOPS_PER_N)
    fit_all["label"] = "wave108_111_all_anchors"

    # Fit 2: C1-normalized (adding +0.0129 nats to C1 anchors to align on baseline Wave 108/109 manifold)
    aligned_recs: list[dict[str, Any]] = []
    for rec in all_recs:
        r_copy = dict(rec)
        if r_copy.get("is_c1", False):
            r_copy["val_ce"] = float(r_copy["val_ce"]) + W110_C1_ADDITIVE_GAIN_NATS
        aligned_recs.append(r_copy)
    fit_aligned = fit_unconstrained_chinchilla(aligned_recs, k_eff_ref=REF_K_EFF_FLOPS_PER_N)
    fit_aligned["label"] = "wave108_111_c1_aligned"

    # Fit 3: E-anchored (E = 1.85) across all Wave 108-111 anchors
    fit_e185 = fit_unconstrained_chinchilla(all_recs, k_eff_ref=REF_K_EFF_FLOPS_PER_N, fixed_e=1.85)
    fit_e185["label"] = "wave108_111_E1p85"

    report = {
        "num_w108_anchors": len(w108_recs),
        "num_w109_111_anchors": len(new_recs),
        "total_anchors": len(all_recs),
        "new_anchors": new_recs,
        "fit_all_unconstrained": fit_all,
        "fit_c1_aligned_unconstrained": fit_aligned,
        "fit_all_E1p85": fit_e185,
        "wave112_ladder_all": build_wave112_ladder(fit_all),
        "wave112_ladder_E1p85": build_wave112_ladder(fit_e185),
    }
    cfg.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> Wave111RefitConfig:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Wave 111 Full-Horizon Chinchilla Refitter")
    p.add_argument("--w108-fit-json", type=Path, default=DEFAULT_FIT_JSON)
    p.add_argument("--json-out", type=Path, default=DEFAULT_OUT_JSON)
    ns = p.parse_args(argv)
    return Wave111RefitConfig(w108_fit_json=ns.w108_fit_json, out_json=ns.json_out)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    cfg = parse_args(argv)
    rep = run_wave111_refit(cfg)
    for k in ("fit_all_unconstrained", "fit_c1_aligned_unconstrained", "fit_all_E1p85"):
        f = rep[k]
        print(
            f"[{f['label']}] n={rep['total_anchors']} | E={f['E']:.4f} "
            f"alpha={f['alpha']:.4f} beta={f['beta']:.4f} | R2={f['r2']:.5f} RMSE={f['rmse']:.5f}"
        )
    print("\n=== Wave 112 Candidate Ladder (Unconstrained Full-Horizon Fit) ===")
    print(
        "| Arch | N_act(M) | GF/tok | V5E1 tok/s | Floor CE | @1.5B | @3.2B | @6.5h | Tok->3.30 | V5E1h->3.30 | EF->3.30 | Tok->3.28 | V5E1h->3.28 |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rep["wave112_ladder_all"]:
        t330 = f"{r['tok_b_for_3300']:.2f}B" if r["tok_b_for_3300"] else "UNREACH"
        h330 = f"{r['v5e1_hr_for_3300']:.1f}h" if r["v5e1_hr_for_3300"] else "-"
        e330 = f"{r['eflops_for_3300']:.2f}" if r["eflops_for_3300"] else "-"
        t328 = f"{r['tok_b_for_3280']:.2f}B" if r["tok_b_for_3280"] else "UNREACH"
        h328 = f"{r['v5e1_hr_for_3280']:.1f}h" if r["v5e1_hr_for_3280"] else "-"
        print(
            f"| {r['arch']} | {r['n_active_m']:.1f} | {r['gflops_per_tok']:.3f} | {r['v5e1_tps']:.0f} "
            f"| {r['n_floor_ce']:.4f} | {r['pred_ce_at_1p5b']:.4f} | {r['pred_ce_at_3p2b']:.4f} "
            f"| {r['pred_ce_at_6p5h_v5e1']:.4f} | {t330} | {h330} | {e330} | {t328} | {h328} |"
        )
    print(f"\nSaved -> {cfg.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
