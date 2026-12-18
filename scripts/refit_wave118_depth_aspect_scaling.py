#!/usr/bin/env python3
"""Wave 118 Depth & Aspect-Ratio Scaling Law Refitter (`L in {6, 8, 12, 16, 20, 24}`).

When to Use This Script:
- Quantify how depth `L` and real aspect ratio `r = (2 * d_c) / L` affect pure-quantum language
  modeling loss across all Waves 108-118 `Rep64K` anchors (`L = 6..24`, `d_c = 512..1024`),
  including Wave 118's controlled `12L / 16L / 20L / 24L x 512` depth ladder and iso-parameter
  `8L x 768` vs `20L x 512` comparison.
- Compare three nested models:
  1. Pure-`N` recipe-shifted Chinchilla: `L(N, D; tier) = E + A * N^(-alpha) + B * D^(-beta) + delta_tier`
  2. Aspect-ratio power shift: `L(N, r, D; tier) = E + A * N^(-alpha) + C_r * log(r / r_ref) + B * D^(-beta) + delta_tier`
  3. Quadratic aspect-ratio bowl: `L(N, r, D; tier) = E + A * N^(-alpha) + C_q * (log(r / r_opt))^2 + B * D^(-beta) + delta_tier`
- Project single-VM `V5E1` / `V6E1` / `8x H100` wall-clock & token budgets to `< 3.270`, `< 3.200`,
  and `< 2.920` Official `10.49M` Val CE for deep pure-quantum candidates under our unified
  Wave 114+117+118 winning recipe (`cd=0.65 linear`, `gate=damped`, `ent=none`, `P4` carry).

Why It Was Built & Provenance (`Wave 118` / `EXPERIMENT_PLAN_137.md` Section 5 / Rule 4 & Rule 7):
- Promoted directly from `EXPERIMENT_PLAN_137.md` Section 5 Nice-to-Have #1, reusing frozen
  `scripts/refit_wave108_chinchilla_laws.py` and `scripts/refit_wave115_scaling_and_medium_2p92.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from refit_wave108_chinchilla_laws import (  # noqa: E402
    DEFAULT_FIT_JSON,
    TPU_V5E1_CU_PER_HOUR,
)
from refit_wave115_scaling_and_medium_2p92 import (  # noqa: E402
    H100_8X_SUSTAINED_TFLOPS,
    V5E1_SUSTAINED_TFLOPS,
    V6E1_CU_PER_HOUR,
    V6E1_SUSTAINED_TFLOPS,
    W115_OVERHEAD_MULT,
    W115_REP64K_TO_OFF10M_DELTA,
    _estimate_candidate_arch_stats,
    load_all_wave108_115_records,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_137.md Section 3 & Section 6
# ==============================================================================
DEFAULT_OUT_JSON: Path = REPO_ROOT / ".cache" / "diagnostics" / "wave118_depth_aspect_scaling.json"
DEFAULT_FIXED_ENTROPY_E: float = 2.05
ASPECT_RATIO_REF: float = 64.0
ASPECT_OPT_GRID_MIN: float = 12.0
ASPECT_OPT_GRID_MAX: float = 128.0
ASPECT_OPT_GRID_STEPS: int = 47
DEPTH_POWER_ALPHA_MIN: float = 0.04
DEPTH_POWER_ALPHA_MAX: float = 0.45
DEPTH_POWER_BETA_MIN: float = 0.20
DEPTH_POWER_BETA_MAX: float = 0.48
V5E1_DEEP512_MFU_TFLOPS: float = 197.0 * 0.307
V5E1_WIDE768_MFU_TFLOPS: float = 197.0 * 0.375
V5E1_WIDE1024_MFU_TFLOPS: float = 197.0 * 0.395
P4_CARRY_GAIN_PER_GLOBAL_LAYER: float = -0.0028
P4_CARRY_GAIN_CAP_500M_TO_2B: float = -0.0450

WAVE116_118_ANCHOR_SPECS: tuple[tuple[str, str, int, int, float, str], ...] = (
    ("w116_s0_ctrl_cd20_500m", ".cache/live_logs/w116_s0_ctrl_cd20_500m_results.json", 6, 512, 69_877_449.0, "w114_b1"),
    ("w116_s2_cd50_lin_500m", ".cache/live_logs/w116_s2_cd50_lin_500m_results.json", 6, 512, 69_877_449.0, "w116_cd50"),
    ("w117_s9_cd65_lin_500m", ".cache/live_logs/w117_s9_cd65_lin_500m_results.json", 6, 512, 69_877_449.0, "w117_cd65"),
    ("w117_s10_12l512_cd50_lin_500m", ".cache/live_logs/w117_s10_12l512_cd50_lin_500m_results.json", 12, 512, 108_199_512.0, "w116_cd50"),
    ("w118_d1_12l512_cd65_500m", ".cache/live_logs/w118_d1_12l512_cd65_500m_results.json", 12, 512, 108_170_000.0, "w118_cd65"),
    ("w118_d2_16l512_cd65_500m", ".cache/live_logs/w118_d2_16l512_cd65_500m_results.json", 16, 512, 133_880_000.0, "w118_cd65"),
    ("w118_d3_20l512_cd65_500m", ".cache/live_logs/w118_d3_20l512_cd65_500m_results.json", 20, 512, 159_600_000.0, "w118_cd65"),
    ("w118_d4_24l512_cd65_500m", ".cache/live_logs/w118_d4_24l512_cd65_500m_results.json", 24, 512, 185_310_000.0, "w118_cd65"),
    ("w118_d5_8l768_cd65_500m", ".cache/live_logs/w118_d5_8l768_cd65_500m_results.json", 8, 768, 162_600_000.0, "w118_cd65"),
    ("w120_flagship_24l512_1p6b", ".cache/live_logs/w120_flagship_24l512_1p6b_r2_results.json", 24, 512, 185_310_000.0, "w118_cd65"),
    ("w121_a1_16l768_cd65_500m", ".cache/live_logs/w121_a1_16l768_cd65_500m_results.json", 16, 768, 278_290_000.0, "w121_clean"),
    ("w121_a2_8l1024_mlp3_cd65_1p5b", ".cache/live_logs/w121_a2_8l1024_mlp3_cd65_1p5b_results.json", 8, 1024, 235_167_119.0, "w121_clean"),
    ("w122_flagship_16l768_cd65_1p2b", ".cache/live_logs/w122_flagship_16l768_cd65_1p2b_res_results.json", 16, 768, 278_290_000.0, "w121_clean"),
)

ALL_RECIPE_TIERS: tuple[str, ...] = (
    "w111_112",
    "w112_a",
    "w113",
    "w114_b1",
    "w114_b2",
    "w115_combo",
    "w116_cd50",
    "w117_cd65",
    "w118_cd65",
    "w121_clean",
)

# Candidate flagship architectures: (name, L, d_c, n_heads, mlp_exp, v5e1_tflops)
DEEP_FLAGSHIP_CANDIDATES: tuple[tuple[str, int, int, int, float, float], ...] = (
    ("8Lx1024_mlp3", 8, 1024, 16, 3.0, V5E1_WIDE1024_MFU_TFLOPS),
    ("16Lx512_mlp4", 16, 512, 8, 4.0, V5E1_DEEP512_MFU_TFLOPS),
    ("20Lx512_mlp4", 20, 512, 8, 4.0, V5E1_DEEP512_MFU_TFLOPS),
    ("24Lx512_mlp4", 24, 512, 8, 4.0, V5E1_DEEP512_MFU_TFLOPS),
    ("32Lx512_mlp4", 32, 512, 8, 4.0, V5E1_DEEP512_MFU_TFLOPS),
    ("16Lx768_mlp4", 16, 768, 12, 4.0, V5E1_WIDE768_MFU_TFLOPS),
    ("20Lx768_mlp4", 20, 768, 12, 4.0, V5E1_WIDE768_MFU_TFLOPS),
    ("24Lx768_mlp4", 24, 768, 12, 4.0, V5E1_WIDE768_MFU_TFLOPS),
    ("16Lx1024_mlp3", 16, 1024, 16, 3.0, V5E1_WIDE1024_MFU_TFLOPS),
    ("24Lx1024_mlp3", 24, 1024, 16, 3.0, V5E1_WIDE1024_MFU_TFLOPS),
    ("32Lx1024_mlp3", 32, 1024, 16, 3.0, V5E1_WIDE1024_MFU_TFLOPS),
    ("24Lx1536_mlp4", 24, 1536, 24, 4.0, V5E1_SUSTAINED_TFLOPS),
    ("32Lx1536_mlp4", 32, 1536, 24, 4.0, V5E1_SUSTAINED_TFLOPS),
)


@dataclass(frozen=True)
class DepthRefitConfig:
    """CLI configuration for the Wave 118 depth & aspect-ratio scaling refitter."""

    w108_fit_json: Path
    out_json: Path
    fixed_e: float = DEFAULT_FIXED_ENTROPY_E


def _infer_arch_dims(run_key: str) -> tuple[int, int]:
    """Infer `(num_layers, d_c)` from legacy Waves 108-115 run keys."""
    m = re.search(r"(\d+)l(\d+)", run_key.lower())
    if m:
        return int(m.group(1)), int(m.group(2))
    if "12l_" in run_key.lower():
        return 12, 512
    if run_key.startswith(("w110_ctrl", "w112_a")):
        return 8, 768
    raise ValueError(f"Cannot infer (num_layers, d_c) from run_key={run_key!r}")


def load_all_wave108_118_records(w108_fit_json: Path) -> list[dict[str, Any]]:
    """Collect all Waves 108-118 `Rep64K` EMA anchors with `(num_layers, d_c, aspect_real)`."""
    base_recs = load_all_wave108_115_records(w108_fit_json)
    out: list[dict[str, Any]] = []
    for r in base_recs:
        nl, dc = _infer_arch_dims(str(r["run_key"]))
        out.append({**r, "num_layers": nl, "d_c": dc, "aspect_real": (2.0 * float(dc)) / float(nl)})

    for rk, rel_path, nl, dc, n_act, tier in WAVE116_118_ANCHOR_SPECS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        if not blob.get("completed", False):
            continue
        ema_ce = blob.get("rep64k_ema_final", {}).get("val_ce")
        raw_ce = blob.get("rep64k_final_raw", {}).get("val_ce")
        val_ce = float(ema_ce if ema_ce is not None else raw_ce)
        out.append(
            {
                "run_key": rk,
                "num_layers": int(nl),
                "d_c": int(dc),
                "aspect_real": (2.0 * float(dc)) / float(nl),
                "n_active": float(n_act),
                "tokens": float(blob["tokens_seen"]),
                "val_ce": val_ce,
                "steady_tok_per_s": float(blob.get("steady_tok_per_s", 0.0)),
                "tier": tier,
            }
        )
    return out


def _design_base_arrays(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Extract numeric arrays `(ns, ds, rs, ys, tier_matrix, active_tiers)`."""
    active_tiers = tuple(t for t in ALL_RECIPE_TIERS if any(r["tier"] == t for r in records))
    ns = np.array([float(r["n_active"]) for r in records], dtype=np.float64)
    ds = np.array([float(r["tokens"]) for r in records], dtype=np.float64)
    rs = np.array([float(r["aspect_real"]) for r in records], dtype=np.float64)
    ys = np.array([float(r["val_ce"]) for r in records], dtype=np.float64)
    t_mat = np.column_stack([np.array([r["tier"] == t for r in records], dtype=np.float64) for t in active_tiers])
    return ns, ds, rs, ys, t_mat, active_tiers


def _fit_aspect_design(
    records: list[dict[str, Any]],
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]],
    fixed_e: float,
    extra_col: np.ndarray | None,
    allow_neg_extra: bool,
) -> dict[str, Any]:
    """Globally optimal 2-stage grid + least-squares fit for a given extra aspect feature (`5` args <= 8)."""
    ns, ds, ys, t_mat, active_tiers = arrays
    y_adj = ys - float(fixed_e)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    best: tuple[Any, ...] | None = None
    a_grid = np.linspace(DEPTH_POWER_ALPHA_MIN, DEPTH_POWER_ALPHA_MAX, 42)
    b_grid = np.linspace(DEPTH_POWER_BETA_MIN, DEPTH_POWER_BETA_MAX, 42)
    for _ in range(2):
        for alpha in a_grid:
            x_n = (ns / 1.0e8) ** (-float(alpha))
            for beta in b_grid:
                x_d = (ds / 1.0e9) ** (-float(beta))
                cols = [x_n, x_d] if extra_col is None else [x_n, x_d, extra_col]
                x_mat = np.column_stack(cols + [t_mat])
                coef, _, _, _ = np.linalg.lstsq(x_mat, y_adj, rcond=None)
                if float(coef[0]) <= 0.0 or float(coef[1]) <= 0.0:
                    continue
                if extra_col is not None and (not allow_neg_extra) and float(coef[2]) < 0.0:
                    continue
                pred = float(fixed_e) + x_mat @ coef
                mse = float(np.mean((pred - ys) ** 2))
                if best is None or mse < best[0]:
                    best = (mse, float(alpha), float(beta), coef, pred)
        assert best is not None
        ba, bb = best[1], best[2]
        a_grid = np.linspace(max(0.02, ba - 0.025), ba + 0.025, 31)
        b_grid = np.linspace(max(0.12, bb - 0.015), bb + 0.015, 31)
    assert best is not None
    mse, alpha, beta, coef, pred = best
    t_start = 2 if extra_col is None else 3
    deltas = {t: round(float(c), 5) for t, c in zip(active_tiers, coef[t_start:])}
    res_map = {str(r["run_key"]): round(float(r["val_ce"]) - float(p), 5) for r, p in zip(records, pred)}
    return {
        "num_anchors": len(records),
        "E": round(float(fixed_e), 4),
        "A_at_100M": round(float(coef[0]), 5),
        "B_at_1B": round(float(coef[1]), 5),
        "extra_coef": None if extra_col is None else round(float(coef[2]), 5),
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "r2": round(1.0 - float(np.sum((pred - ys) ** 2)) / ss_tot, 5),
        "rmse": round(math.sqrt(mse), 5),
        "recipe_offsets": deltas,
        "residuals_nats": res_map,
    }


def fit_nested_aspect_models(records: list[dict[str, Any]], fixed_e: float) -> dict[str, Any]:
    """Fit pure-`N`, log-aspect-linear, and quadratic-aspect-bowl scaling laws at fixed `E`."""
    ns, ds, rs, ys, t_mat, active_tiers = _design_base_arrays(records)
    arrays = (ns, ds, ys, t_mat, active_tiers)
    m_pure_n = _fit_aspect_design(records, arrays, fixed_e, None, True)
    m_log_aspect = _fit_aspect_design(records, arrays, fixed_e, np.log(rs / ASPECT_RATIO_REF), True)

    best_bowl: dict[str, Any] | None = None
    for r_opt in np.linspace(ASPECT_OPT_GRID_MIN, ASPECT_OPT_GRID_MAX, ASPECT_OPT_GRID_STEPS):
        col = np.log(rs / float(r_opt)) ** 2
        cand = _fit_aspect_design(records, arrays, fixed_e, col, False)
        cand["r_opt_real"] = round(float(r_opt), 2)
        if best_bowl is None or float(cand["rmse"]) < float(best_bowl["rmse"]):
            best_bowl = cand
    assert best_bowl is not None
    return {
        "model_1_pure_n": m_pure_n,
        "model_2_log_aspect": m_log_aspect,
        "model_3_quad_aspect_bowl": best_bowl,
    }


def _project_target_ladder(
    fit: dict[str, Any],
    target_off10m: float,
    use_p4_carry: bool,
    aspect_mode: str,
) -> list[dict[str, Any]]:
    """Project tokens, ExaFLOPs, and wall-hours to hit `target_off10m` under Wave 118 (`cd=0.65`) tier."""
    w118_delta = float(fit["recipe_offsets"].get("w121_clean", fit["recipe_offsets"]["w118_cd65"]))
    rows: list[dict[str, Any]] = []
    for name, nl, dc, nh, mlp_exp, v5_tf in DEEP_FLAGSHIP_CANDIDATES:
        n_act, f_tok = _estimate_candidate_arch_stats(name, nl, dc, nh, mlp_exp)
        r_real = (2.0 * float(dc)) / float(nl)
        n_global_term = nl // 2
        p4_gain = max(P4_CARRY_GAIN_CAP_500M_TO_2B, P4_CARRY_GAIN_PER_GLOBAL_LAYER * float(n_global_term)) if use_p4_carry else 0.0
        target_rep64k = float(target_off10m) - W115_REP64K_TO_OFF10M_DELTA - p4_gain
        extra = 0.0
        if aspect_mode == "log_aspect" and fit["extra_coef"] is not None:
            extra = float(fit["extra_coef"]) * math.log(r_real / ASPECT_RATIO_REF)
        elif aspect_mode == "quad_bowl" and fit["extra_coef"] is not None:
            extra = float(fit["extra_coef"]) * (math.log(r_real / float(fit["r_opt_real"])) ** 2)
        n_floor = float(fit["E"]) + w118_delta + extra + float(fit["A_at_100M"]) * ((n_act / 1.0e8) ** (-float(fit["alpha"])))
        rem = target_rep64k - n_floor
        if rem <= 1e-6:
            rows.append({"arch": name, "reachable": False, "n_active_m": round(n_act / 1e6, 1), "d_real_over_L": round(r_real, 1)})
            continue
        d_req = 1.0e9 * ((float(fit["B_at_1B"]) / rem) ** (1.0 / float(fit["beta"])))
        eflops = (d_req * f_tok) / 1.0e18
        hr_v5 = ((eflops * 1.0e6) / float(v5_tf) / 3600.0) * W115_OVERHEAD_MULT
        hr_v6 = ((eflops * 1.0e6) / V6E1_SUSTAINED_TFLOPS / 3600.0) * W115_OVERHEAD_MULT
        hr_h100 = ((eflops * 1.0e6) / H100_8X_SUSTAINED_TFLOPS / 3600.0) * W115_OVERHEAD_MULT
        rows.append(
            {
                "arch": name,
                "reachable": True,
                "n_active_m": round(n_act / 1e6, 1),
                "d_real_over_L": round(r_real, 1),
                "p4_gain_est": round(p4_gain, 4),
                "tokens_b": round(d_req / 1e9, 2),
                "eflops": round(eflops, 2),
                "v5e1_hours": round(hr_v5, 1),
                "v5e1_cu": round(hr_v5 * TPU_V5E1_CU_PER_HOUR, 0),
                "v6e1_hours": round(hr_v6, 1),
                "v6e1_cu": round(hr_v6 * V6E1_CU_PER_HOUR, 0),
                "h100_8x_hours": round(hr_h100, 2),
            }
        )
    return rows


def run_wave118_depth_refit(cfg: DepthRefitConfig) -> dict[str, Any]:
    """Execute full Waves 108-118 nested depth/aspect-ratio refit and flagship projections."""
    records = load_all_wave108_118_records(cfg.w108_fit_json)
    models = fit_nested_aspect_models(records, fixed_e=cfg.fixed_e)
    m_log = models["model_2_log_aspect"]
    m_bowl = models["model_3_quad_aspect_bowl"]
    report = {
        "total_anchors": len(records),
        "fixed_e": cfg.fixed_e,
        "models": models,
        "projections_log_aspect_p4": {
            "target_3p270": _project_target_ladder(m_log, 3.270, True, "log_aspect"),
            "target_3p200": _project_target_ladder(m_log, 3.200, True, "log_aspect"),
            "target_2p920": _project_target_ladder(m_log, 2.920, True, "log_aspect"),
        },
        "projections_quad_bowl_p4": {
            "target_3p270": _project_target_ladder(m_bowl, 3.270, True, "quad_bowl"),
            "target_3p200": _project_target_ladder(m_bowl, 3.200, True, "quad_bowl"),
            "target_2p920": _project_target_ladder(m_bowl, 2.920, True, "quad_bowl"),
        },
    }
    cfg.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint."""
    ap = argparse.ArgumentParser(description="Wave 118 Depth & Aspect-Ratio Scaling Law Refitter")
    ap.add_argument("--w108-fit-json", type=Path, default=DEFAULT_FIT_JSON)
    ap.add_argument("--fixed-e", type=float, default=DEFAULT_FIXED_ENTROPY_E)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_OUT_JSON)
    ns = ap.parse_args()
    rep = run_wave118_depth_refit(DepthRefitConfig(w108_fit_json=ns.w108_fit_json, out_json=ns.json_out, fixed_e=float(ns.fixed_e)))
    for k, m in rep["models"].items():
        r_str = f" r_opt={m['r_opt_real']}" if "r_opt_real" in m else ""
        print(
            f"[{k}] n={m['num_anchors']} E={m['E']} alpha={m['alpha']} beta={m['beta']} "
            f"extra={m['extra_coef']}{r_str} | R2={m['r2']} RMSE={m['rmse']}"
        )
    print("\n--- Quad-Bowl P4 Carry Projections to 3.270 / 3.200 ---")
    for tgt in ("target_3p270", "target_3p200"):
        print(f"Target {tgt}:")
        for row in rep["projections_quad_bowl_p4"][tgt]:
            if row["reachable"]:
                print(
                    f"  {row['arch']:14s} (N={row['n_active_m']:6.1f}M, r={row['d_real_over_L']:5.1f}, p4={row['p4_gain_est']:+.3f}): "
                    f"{row['tokens_b']:5.2f}B tok | {row['eflops']:5.1f} EF | V5E1={row['v5e1_hours']:5.1f}h ({row['v5e1_cu']:4.0f} CU) | V6E1={row['v6e1_hours']:4.1f}h"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
