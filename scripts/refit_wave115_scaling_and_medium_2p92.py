#!/usr/bin/env python3
"""Wave 115 Recipe-Shifted Chinchilla Refitter & `< 2.92` Medium-Track Feasibility Analyzer.

When to Use This Script:
- Refit the consistent-`Rep64K` recipe-shifted Chinchilla law
  `L(N, D; tier) = E + A * N^(-alpha) + B * D^(-beta) + delta_tier` across all Waves 108-115
  anchors (including Wave 114 `B0-B3` and Wave 115 `8Lx1024 mlp=3.0 @ 1.90B`).
- Quantify what model size `N_active`, token horizon `D`, ExaFLOPs, and hardware budgets
  (`TPU v5e-1`, `TPU v6e-1`, `8x H100 SXM`) are required to break `2.920` Official `10.49M`
  FineWeb Val CE (the "medium" Modded-NanoGPT track) under both raw and `P4` continuous carry,
  with explicit irreducible-entropy `E` sensitivity (`E = 1.85, 2.05, 2.25` vs unconstrained).

Why It Was Built & Provenance (`Wave 115-116` / `EXPERIMENT_PLAN_135.md` / Rule 4 & Rule 7):
- Eliminates the `+0.04` to `+0.05` nat recipe-mixing bias present in unshifted Wave 111/113
  fits while reusing frozen Wave 108/111 data loaders and analytical FLOP formulas.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from refit_wave108_chinchilla_laws import (  # noqa: E402
    ArchSpec,
    DEFAULT_FIT_JSON,
    TPU_V5E1_CU_PER_HOUR,
    compute_wave108_analytical_flops_and_params,
    load_consistent_rep64k_records,
)
from refit_wave111_chinchilla_laws import _extract_wave109_111_records  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_135.md Section 3
# ==============================================================================
DEFAULT_OUT_JSON: Path = REPO_ROOT / ".cache" / "diagnostics" / "wave115_scaling_and_medium_2p92.json"
W114_N_ACTIVE_6L1024: float = 218_379_571.0
W114_N_ACTIVE_8L1024_MLP3: float = 235_167_119.0
W115_TARGET_MEDIUM_CE: float = 2.920
W115_TARGET_SMALL_CE: float = 3.270
W115_REP64K_TO_OFF10M_DELTA: float = -0.0053
W115_P4_CARRY_GAIN_DEEP: float = -0.0250
W115_OVERHEAD_MULT: float = 1.02
# Effective sustained BF16 TFLOPs/s at Wave 114/115 ~39-40% MFU (ent=none):
V5E1_SUSTAINED_TFLOPS: float = 197.0 * 0.395
V6E1_SUSTAINED_TFLOPS: float = 918.0 * 0.360
H100_8X_SUSTAINED_TFLOPS: float = 8.0 * 989.0 * 0.420
V6E1_CU_PER_HOUR: float = 6.52
ENTROPY_SENSITIVITY_FLOORS: tuple[float, ...] = (1.85, 2.05, 2.25)
RECIPE_TIERS: tuple[str, ...] = ("w111_112", "w112_a", "w113", "w114_b1", "w114_b2", "w115_combo")

WAVE114_115_ANCHOR_SPECS: tuple[tuple[str, str, float, str], ...] = (
    ("w114_b0_6l1024_ctrl_250m", ".cache/live_logs/w114_b0_6l1024_ctrl_250m_results.json", W114_N_ACTIVE_6L1024, "w113"),
    (
        "w114_b1_6l1024_gate_damped_250m",
        ".cache/live_logs/w114_b1_6l1024_gate_damped_250m_results.json",
        W114_N_ACTIVE_6L1024,
        "w114_b1",
    ),
    (
        "w114_b2_6l1024_ent_none_250m",
        ".cache/live_logs/w114_b2_6l1024_ent_none_250m_results.json",
        W114_N_ACTIVE_6L1024,
        "w114_b2",
    ),
    (
        "w114_b3_8l1024_mlp3_250m",
        ".cache/live_logs/w114_b3_8l1024_mlp3_250m_results.json",
        W114_N_ACTIVE_8L1024_MLP3,
        "w113",
    ),
    (
        "w115_flagship_8l1024_mlp3_1p9b",
        ".cache/live_logs/w115_flagship_8l1024_mlp3_1p9b_results.json",
        W114_N_ACTIVE_8L1024_MLP3,
        "w115_combo",
    ),
)

# Candidate architectures for `< 2.92` Medium-track ladder: (name, num_layers, d_c, n_heads, mlp_exp)
MEDIUM_2P92_CANDIDATES: tuple[tuple[str, int, int, int, float], ...] = (
    ("8Lx1024_mlp3", 8, 1024, 16, 3.0),
    ("12Lx1024_mlp4", 12, 1024, 16, 4.0),
    ("16Lx1024_mlp4", 16, 1024, 16, 4.0),
    ("16Lx1536_mlp4", 16, 1536, 24, 4.0),
    ("24Lx1536_mlp4", 24, 1536, 24, 4.0),
    ("24Lx2048_mlp4", 24, 2048, 32, 4.0),
)


@dataclass(frozen=True)
class Wave115RefitConfig:
    """CLI configuration for the Wave 115 scaling & `< 2.92` feasibility script."""

    w108_fit_json: Path
    out_json: Path


def _assign_legacy_tier(run_key: str) -> str:
    """Map legacy Waves 108-113 run keys onto their recipe tier."""
    if run_key.startswith("w113_"):
        return "w113"
    if run_key.startswith("w112_a"):
        return "w112_a"
    if run_key.startswith("w111_") or run_key.startswith("w112_"):
        return "w111_112"
    return "w108"


def load_all_wave108_115_records(w108_fit_json: Path) -> list[dict[str, Any]]:
    """Collect all completed Waves 108-115 `Rep64K` EMA anchors with recipe tiers."""
    records: list[dict[str, Any]] = [{**r, "tier": "w108"} for r in load_consistent_rep64k_records((w108_fit_json,))]
    for r in _extract_wave109_111_records():
        records.append({**r, "tier": _assign_legacy_tier(str(r["run_key"]))})

    for rk, rel_path, n_act, tier in WAVE114_115_ANCHOR_SPECS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        if not blob.get("completed", False):
            continue
        ema_ce = blob.get("rep64k_ema_final", {}).get("val_ce")
        raw_ce = blob.get("rep64k_final_raw", {}).get("val_ce")
        val_ce = float(ema_ce if ema_ce is not None else raw_ce)
        records.append(
            {
                "run_key": rk,
                "n_active": float(n_act),
                "tokens": float(blob["tokens_seen"]),
                "val_ce": val_ce,
                "steady_tok_per_s": float(blob.get("steady_tok_per_s", 0.0)),
                "tier": tier,
            }
        )
    return records


def fit_recipe_shifted_chinchilla(records: list[dict[str, Any]], fixed_e: float | None = None) -> dict[str, Any]:
    """Globally optimal 2-stage grid + linear least-squares fit of `L(N, D; tier)`."""
    active_tiers = tuple(t for t in RECIPE_TIERS if any(r["tier"] == t for r in records))
    ns = np.array([float(r["n_active"]) for r in records], dtype=np.float64)
    ds = np.array([float(r["tokens"]) for r in records], dtype=np.float64)
    ys = np.array([float(r["val_ce"]) for r in records], dtype=np.float64)
    t_mat = np.column_stack([np.array([r["tier"] == t for r in records], dtype=np.float64) for t in active_tiers])

    best: tuple[Any, ...] | None = None
    a_grid = np.linspace(0.06, 1.60, 78)
    b_grid = np.linspace(0.18, 0.52, 69)
    for _ in range(2):
        for alpha in a_grid:
            x_n = (ns / 1.0e8) ** (-float(alpha))
            for beta in b_grid:
                x_d = (ds / 1.0e9) ** (-float(beta))
                if fixed_e is None:
                    x_mat = np.column_stack([np.ones_like(x_n), x_n, x_d, t_mat])
                    coef, _, _, _ = np.linalg.lstsq(x_mat, ys, rcond=None)
                    e_val, a_s, b_s = float(coef[0]), float(coef[1]), float(coef[2])
                    if e_val < 1.2 or e_val > 3.15 or a_s <= 0.0 or b_s <= 0.0:
                        continue
                    pred = x_mat @ coef
                else:
                    x_mat = np.column_stack([x_n, x_d, t_mat])
                    coef, _, _, _ = np.linalg.lstsq(x_mat, ys - float(fixed_e), rcond=None)
                    e_val, a_s, b_s = float(fixed_e), float(coef[0]), float(coef[1])
                    if a_s <= 0.0 or b_s <= 0.0:
                        continue
                    pred = float(fixed_e) + x_mat @ coef
                mse = float(np.mean((pred - ys) ** 2))
                if best is None or mse < best[0]:
                    best = (mse, e_val, a_s, b_s, float(alpha), float(beta), coef, pred)
        assert best is not None
        ba, bb = best[4], best[5]
        a_grid = np.linspace(max(0.04, ba - 0.04), ba + 0.04, 41)
        b_grid = np.linspace(max(0.10, bb - 0.02), bb + 0.02, 41)

    assert best is not None
    mse, e_val, a_s, b_s, alpha, beta, coef, pred = best
    offset_start = 3 if fixed_e is None else 2
    deltas = {t: round(float(c), 5) for t, c in zip(active_tiers, coef[offset_start:])}
    r2 = 1.0 - float(np.sum((pred - ys) ** 2) / np.sum((ys - ys.mean()) ** 2))
    residuals = {str(r["run_key"]): round(float(r["val_ce"]) - float(p), 5) for r, p in zip(records, pred)}
    return {
        "num_anchors": len(records),
        "E": round(e_val, 5),
        "A": float(a_s * (1.0e8**alpha)),
        "B": float(b_s * (1.0e9**beta)),
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "r2": round(r2, 5),
        "rmse": round(math.sqrt(mse), 5),
        "recipe_offsets": deltas,
        "residuals_nats": residuals,
    }


def _estimate_candidate_arch_stats(name: str, nl: int, dc: int, nh: int, mlp_exp: float) -> tuple[float, float]:
    """Return `(n_active, model_flops_per_tok)` adjusted for `mlp_expansion`."""
    spec = ArchSpec(arch=name, num_layers=nl, d_c=dc, n_heads=nh, tail_dim=dc)
    ana = compute_wave108_analytical_flops_and_params(spec)
    n_base = float(ana["n_active"])
    f_base = float(ana["model_flops_per_tok"])
    # Adjust MLP parameter & FLOP contribution when mlp_exp != 4.0 (2 * 2 * d_c * (mlp_exp * 2 * d_c) real-equiv):
    if abs(mlp_exp - 4.0) > 1e-6:
        delta_mlp_params = float(nl) * (mlp_exp - 4.0) * 4.0 * float(dc * dc)
        n_base += delta_mlp_params
        f_base += 6.0 * delta_mlp_params
    return n_base, f_base


def build_medium_2p92_ladder(fit: dict[str, Any], target_off10m: float, p4_gain: float) -> list[dict[str, Any]]:
    """Evaluate concrete architectures against `target_off10m` under Wave 115 recipe offset."""
    offsets = fit["recipe_offsets"]
    w115_delta = float(
        offsets.get("w115_combo", float(offsets.get("w113", 0.0)) + float(offsets.get("w114_b1", 0.0)) - float(offsets.get("w113", 0.0)))
    )
    if "w115_combo" not in offsets:
        w115_delta = float(offsets.get("w114_b1", offsets.get("w113", 0.0))) - 0.0014
    target_rep64k = float(target_off10m) - W115_REP64K_TO_OFF10M_DELTA - float(p4_gain)
    rows: list[dict[str, Any]] = []
    for name, nl, dc, nh, mlp_exp in MEDIUM_2P92_CANDIDATES:
        n_act, f_tok = _estimate_candidate_arch_stats(name, nl, dc, nh, mlp_exp)
        n_floor = float(fit["E"]) + w115_delta + float(fit["A"]) * (n_act ** (-float(fit["alpha"])))
        rem = target_rep64k - n_floor
        if rem <= 1e-6:
            rows.append(
                {
                    "arch": name,
                    "n_active_m": round(n_act / 1e6, 1),
                    "gflops_per_tok": round(f_tok / 1e9, 2),
                    "n_floor_off10m": round(n_floor + W115_REP64K_TO_OFF10M_DELTA + p4_gain, 4),
                    "reachable": False,
                }
            )
            continue
        d_req = (float(fit["B"]) / rem) ** (1.0 / float(fit["beta"]))
        eflops = (d_req * f_tok) / 1.0e18
        hr_v5e1 = ((eflops * 1.0e6) / V5E1_SUSTAINED_TFLOPS / 3600.0) * W115_OVERHEAD_MULT
        hr_v6e1 = ((eflops * 1.0e6) / V6E1_SUSTAINED_TFLOPS / 3600.0) * W115_OVERHEAD_MULT
        hr_8xh100 = ((eflops * 1.0e6) / H100_8X_SUSTAINED_TFLOPS / 3600.0) * W115_OVERHEAD_MULT
        rows.append(
            {
                "arch": name,
                "n_active_m": round(n_act / 1e6, 1),
                "gflops_per_tok": round(f_tok / 1e9, 2),
                "n_floor_off10m": round(n_floor + W115_REP64K_TO_OFF10M_DELTA + p4_gain, 4),
                "reachable": True,
                "tokens_b": round(d_req / 1e9, 2),
                "d_over_n": round(d_req / n_act, 1),
                "eflops": round(eflops, 2),
                "v5e1_hours": round(hr_v5e1, 1),
                "v5e1_cu": round(hr_v5e1 * TPU_V5E1_CU_PER_HOUR, 0),
                "v6e1_hours": round(hr_v6e1, 1),
                "v6e1_cu": round(hr_v6e1 * V6E1_CU_PER_HOUR, 0),
                "h100_8x_hours": round(hr_8xh100, 2),
            }
        )
    return rows


def run_wave115_refit(cfg: Wave115RefitConfig) -> dict[str, Any]:
    """Execute full Waves 108-115 recipe-shifted refit and `< 2.92` sensitivity analysis."""
    records = load_all_wave108_115_records(cfg.w108_fit_json)
    fit_free = fit_recipe_shifted_chinchilla(records, fixed_e=None)
    e_fits = {f"E_{e:.2f}": fit_recipe_shifted_chinchilla(records, fixed_e=e) for e in ENTROPY_SENSITIVITY_FLOORS}
    ladders_2p92_p4 = {
        k: build_medium_2p92_ladder(f, W115_TARGET_MEDIUM_CE, W115_P4_CARRY_GAIN_DEEP) for k, f in e_fits.items()
    }
    ladders_2p92_raw = {k: build_medium_2p92_ladder(f, W115_TARGET_MEDIUM_CE, 0.0) for k, f in e_fits.items()}
    report = {
        "total_anchors": len(records),
        "has_wave115_1p9b": any(r["run_key"] == "w115_flagship_8l1024_mlp3_1p9b" for r in records),
        "fit_unconstrained": fit_free,
        "fits_fixed_e": e_fits,
        "medium_2p92_ladder_p4_carry": ladders_2p92_p4,
        "medium_2p92_ladder_raw": ladders_2p92_raw,
    }
    cfg.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint."""
    ap = argparse.ArgumentParser(description="Wave 115 Recipe-Shifted Scaling Refitter & <2.92 Feasibility Analyzer")
    ap.add_argument("--w108-fit-json", type=Path, default=DEFAULT_FIT_JSON)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_OUT_JSON)
    ns = ap.parse_args()
    rep = run_wave115_refit(Wave115RefitConfig(w108_fit_json=ns.w108_fit_json, out_json=ns.json_out))
    f0 = rep["fit_unconstrained"]
    print(
        f"[unconstrained] n={rep['total_anchors']} has_w115={rep['has_wave115_1p9b']} | "
        f"E={f0['E']} alpha={f0['alpha']} beta={f0['beta']} | R2={f0['r2']} RMSE={f0['rmse']}"
    )
    for k, f in rep["fits_fixed_e"].items():
        print(f"[{k}] E={f['E']} alpha={f['alpha']} beta={f['beta']} | R2={f['r2']} RMSE={f['rmse']}")
        for row in rep["medium_2p92_ladder_p4_carry"][k]:
            if row["reachable"]:
                print(
                    f"  P4 2.92 {row['arch']:14s} ({row['n_active_m']:6.1f}M): {row['tokens_b']:6.2f}B tok | "
                    f"{row['eflops']:6.1f} EF | V5E1={row['v5e1_hours']:6.1f}h | V6E1={row['v6e1_hours']:5.1f}h | "
                    f"8xH100={row['h100_8x_hours']:5.2f}h"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
