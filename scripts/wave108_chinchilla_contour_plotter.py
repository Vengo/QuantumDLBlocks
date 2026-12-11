#!/usr/bin/env python3
"""Wave 108 Quantum Chinchilla Contour & Iso-Wallclock Frontier Plotter.

When to Use This Script:
- Render publication-quality Iso-FLOP parabolas, Iso-Wallclock frontiers (`v5e-1` & `v6e-1`
  pre-fix vs post-fix MFU), and 2D `(N_active, D)` Val CE contours (including `3.280 Official P4`
  / `3.315 Rep64K` and `3.280 Rep64K` isolines) from `fit_wave108_chinchilla_laws.py` and/or
  `refit_wave108_chinchilla_laws.py` JSON outputs.

Why It Was Built & Provenance (`Wave 108 Nice-to-Have` / `Wave 109` / Rules 1-8):
- Promoted from `EXPERIMENT_PLAN_128.md` Section 5 (`Nice-to-Have` #1).
- Pure `matplotlib + numpy` (no `scipy`, `seaborn`, or `plotly`; `MPLCONFIGDIR` defaulted to
  `.cache/mplconfig` instead of `/tmp`; `0` `plt.polar` or forbidden nonlinear ops).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_FIT_JSON: Path = REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_fit.json"
DEFAULT_REFIT_JSON: Path = REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_refit.json"
DEFAULT_OUT_DIR: Path = REPO_ROOT / ".cache" / "plots"
DEFAULT_MPLCONFIG_DIR: Path = REPO_ROOT / ".cache" / "mplconfig"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIG_DIR))
DEFAULT_MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.refit_wave108_chinchilla_laws import (  # noqa: E402
    ARCHITECTURE_LADDER,
    CALIBRATED_REP64K_TARGET_CE,
    COLAB_VM_CUTOFF_HOURS,
    FALLBACK_MEASURED_TPS,
    ISOFLOP_BUDGETS,
    LEGACY_FLOPS_DIVISOR,
    OFFICIAL_TARGET_VAL_CE,
    POST_FIX_P0_MFU_8L768,
    PRE_FIX_LIVE_MFU_8L768,
    RAW_REP64K_TARGET_CE,
    SHARD_40_TOKEN_CAPACITY,
    TPU_V5E1_BF16_TFLOPS,
    TPU_V5E1_CU_PER_HOUR,
    TPU_V6E1_BF16_TFLOPS,
    TRACK_A_SAFE_HOURS_GATE,
    ArchSpec,
    compute_wave108_analytical_flops_and_params,
)

PLOT_DPI: int = 180
CONTOUR_GRID_N: int = 140
CONTOUR_N_MIN_M: float = 40.0
CONTOUR_N_MAX_M: float = 450.0
CONTOUR_D_MIN_M: float = 30.0
CONTOUR_D_MAX_M: float = 12_000.0
PARABOLA_N_MIN_M: float = 35.0
PARABOLA_N_MAX_M: float = 420.0
PARABOLA_GRID_N: int = 120
DEFAULT_KEFF_REF: float = 10.1226
ISOFLOP_TIER_LABELS: tuple[tuple[float, str], ...] = (
    (1.5e17, "C1 = 1.50e17 FLOPs"),
    (4.5e17, "C2 = 4.50e17 FLOPs"),
    (1.041e18, "C3 = 1.041e18 FLOPs"),
)
CONTOUR_LEVELS_CE: tuple[float, ...] = (3.20, 3.38, 3.45, 3.55, 3.65, 3.80, 4.00, 4.25)
OUT_ISOFLOP_PNG: str = "wave108_isoflop_parabolas.png"
OUT_WALLCLOCK_PNG: str = "wave108_iso_wallclock_frontiers.png"
OUT_CONTOURS_PNG: str = "wave108_val_ce_contours.png"
OUT_SUMMARY_JSON: str = "wave108_contour_summary.json"


@dataclass(frozen=True)
class PlotterConfig:
    """CLI configuration for Wave 108 Chinchilla contour and frontier plotting."""

    fit_json: Path | None
    refit_json: Path | None
    out_dir: Path
    target_rep64k: float = CALIBRATED_REP64K_TARGET_CE
    dpi: int = PLOT_DPI


@dataclass(frozen=True)
class ScalingLawFit:
    """Normalized Chinchilla power-law parameter bundle."""

    label: str
    e_asymp: float
    a_coef: float
    b_coef: float
    alpha: float
    beta: float
    r2: float
    k_eff_ref: float
    predicted_3315_flops: float | None = None


@dataclass(frozen=True)
class ScaleProjection:
    """Hardware-aware projection for a single `(L, d_c)` architecture."""

    arch: str
    n_active_m: float
    model_gflops_per_tok: float
    tps_prefix: float
    tps_postfix: float
    tokens_req_b: float | None
    tokens_req_14pt_b: float | None
    hours_v5e1_prefix: float | None
    hours_v5e1_postfix: float | None
    hours_v5e1_postfix_14pt: float | None
    cu_v5e1_postfix: float | None
    hours_v6e1_postfix: float | None


def _to_scaling_fit(label: str, blob: dict[str, Any], k_eff_default: float) -> ScalingLawFit:
    p3315 = blob.get("predicted_3315_optimum") or {}
    return ScalingLawFit(
        label=label,
        e_asymp=float(blob["E"]),
        a_coef=float(blob["A"]),
        b_coef=float(blob["B"]),
        alpha=float(blob["alpha"]),
        beta=float(blob["beta"]),
        r2=float(blob.get("r2", 0.0)),
        k_eff_ref=float(blob.get("k_eff_ref", k_eff_default)),
        predicted_3315_flops=float(p3315["flops"]) if "flops" in p3315 else None,
    )


def _eval_power_law(fit: ScalingLawFit, n_arr: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
    return fit.e_asymp + fit.a_coef * np.power(n_arr, -fit.alpha) + fit.b_coef * np.power(d_arr, -fit.beta)


def _interp_keff(n_m_arr: np.ndarray, flops_map: dict[str, dict[str, Any]]) -> np.ndarray:
    """Interpolate effective FLOPs/N_active ratio smoothly across the architecture ladder."""
    pts = sorted((float(v["n_active"]) / 1.0e6, float(v["flops_per_n_active"])) for v in flops_map.values())
    xs = np.asarray([p[0] for p in pts], dtype=np.float64)
    ys = np.asarray([p[1] for p in pts], dtype=np.float64)
    return np.interp(n_m_arr, xs, ys)


def load_fit_and_records(cfg: PlotterConfig) -> dict[str, Any]:
    """Load fits, records, FLOPs map, and scale projections from `--fit-json` and/or `--refit-json`."""
    flops_map = {
        arch: compute_wave108_analytical_flops_and_params(ArchSpec(arch, nl, dc, nh, dc))
        for arch, nl, dc, nh in ARCHITECTURE_LADDER
    }
    k_eff_ref = float(flops_map["8Lx768"]["flops_per_n_active"])

    fit_blob: dict[str, Any] = {}
    refit_blob: dict[str, Any] = {}
    if cfg.fit_json is not None and cfg.fit_json.is_file():
        fit_blob = json.loads(cfg.fit_json.read_text(encoding="utf-8"))
    if cfg.refit_json is not None and cfg.refit_json.is_file():
        refit_blob = json.loads(cfg.refit_json.read_text(encoding="utf-8"))
    if not fit_blob and not refit_blob:
        raise FileNotFoundError("Neither --fit-json nor --refit-json exists on disk.")

    fits: dict[str, ScalingLawFit] = {}
    if "fit_15pt_with_w107_852m" in refit_blob:
        fits["refit_15pt"] = _to_scaling_fit("15-pt Unconstrained (+W107 852M)", refit_blob["fit_15pt_with_w107_852m"], k_eff_ref)
    if "fit_14pt_unconstrained" in refit_blob:
        fits["refit_14pt"] = _to_scaling_fit("14-pt Unconstrained (Consistent Rep64K)", refit_blob["fit_14pt_unconstrained"], k_eff_ref)

    legacy_src = refit_blob.get("legacy_clamped_fit") or fit_blob.get("chinchilla_fit") or {}
    if legacy_src:
        fits["legacy_clamped"] = _to_scaling_fit("W108 Clamped (alpha<=0.60, 6N)", legacy_src, LEGACY_FLOPS_DIVISOR)

    if "refit_15pt" in fits:
        primary_key = "refit_15pt"
    elif "refit_14pt" in fits:
        primary_key = "refit_14pt"
    else:
        primary_key = "legacy_clamped"

    records = list(refit_blob.get("records_15pt") or refit_blob.get("records_14pt") or fit_blob.get("records") or [])
    if "corrected_flops_ratios" in refit_blob:
        flops_map = dict(refit_blob["corrected_flops_ratios"])

    projections = _build_projections(fits, primary_key, flops_map, records, refit_blob, cfg.target_rep64k)
    return {
        "fits": fits,
        "primary_key": primary_key,
        "records": records,
        "flops_map": flops_map,
        "projections": projections,
        "go_nogo_gate": refit_blob.get("go_nogo_gate", {}),
    }


def _solve_req_tokens_b(fit: ScalingLawFit, n_act: float, target_ce: float) -> float | None:
    rem = float(target_ce) - fit.e_asymp - fit.a_coef * (float(n_act) ** (-fit.alpha))
    if rem <= 1.0e-5:
        return None
    return float((fit.b_coef / rem) ** (1.0 / fit.beta)) / 1.0e9


def _build_projections(
    fits: dict[str, ScalingLawFit],
    primary_key: str,
    flops_map: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    refit_blob: dict[str, Any],
    target_ce: float,
) -> list[ScaleProjection]:
    if isinstance(refit_blob.get("scale_candidates"), list) and abs(target_ce - CALIBRATED_REP64K_TARGET_CE) < 1.0e-6:
        out: list[ScaleProjection] = []
        for row in refit_blob["scale_candidates"]:
            out.append(
                ScaleProjection(
                    arch=str(row["arch"]),
                    n_active_m=float(row["n_active_M"]),
                    model_gflops_per_tok=float(row["model_gflops_per_tok"]),
                    tps_prefix=float(row["tps_v5e1_prefix"]),
                    tps_postfix=float(row["tps_v5e1_postfix"]),
                    tokens_req_b=float(row["tokens_req_15pt_B"]) if row.get("tokens_req_15pt_B") is not None else None,
                    tokens_req_14pt_b=float(row["tokens_req_14pt_B"]) if row.get("tokens_req_14pt_B") is not None else None,
                    hours_v5e1_prefix=float(row["hours_v5e1_prefix_15pt"]) if row.get("hours_v5e1_prefix_15pt") is not None else None,
                    hours_v5e1_postfix=float(row["hours_v5e1_postfix_15pt"]) if row.get("hours_v5e1_postfix_15pt") is not None else None,
                    hours_v5e1_postfix_14pt=float(row["hours_v5e1_postfix_14pt"]) if row.get("hours_v5e1_postfix_14pt") is not None else None,
                    cu_v5e1_postfix=float(row["cu_v5e1_postfix_15pt"]) if row.get("cu_v5e1_postfix_15pt") is not None else None,
                    hours_v6e1_postfix=float(row["hours_v6e1_postfix_15pt"]) if row.get("hours_v6e1_postfix_15pt") is not None else None,
                )
            )
        return out

    primary_fit = fits[primary_key]
    fit_14 = fits.get("refit_14pt", primary_fit)
    rec_tps: dict[str, float] = {}
    for rec in records:
        ak = f"{int(rec['num_layers'])}Lx{int(rec['d_c'])}"
        rec_tps[ak] = max(rec_tps.get(ak, 0.0), float(rec.get("steady_tok_per_s", 0.0)))

    v6e_scale = TPU_V6E1_BF16_TFLOPS / TPU_V5E1_BF16_TFLOPS
    rows: list[ScaleProjection] = []
    for arch, _, _, _ in ARCHITECTURE_LADDER:
        info = flops_map[arch]
        n_act, m_flops = float(info["n_active"]), float(info["model_flops_per_tok"])
        fb = FALLBACK_MEASURED_TPS.get(arch, {})
        tps_pre = fb.get("prefix", rec_tps.get(arch, (PRE_FIX_LIVE_MFU_8L768 * TPU_V5E1_BF16_TFLOPS * 1.0e12) / m_flops))
        tps_post = fb.get("postfix", (POST_FIX_P0_MFU_8L768 * TPU_V5E1_BF16_TFLOPS * 1.0e12) / m_flops)
        tok_b = _solve_req_tokens_b(primary_fit, n_act, target_ce)
        tok_14_b = _solve_req_tokens_b(fit_14, n_act, target_ce)
        h_pre = (tok_b * 1.0e9 / max(1.0, tps_pre)) / 3600.0 if tok_b is not None else None
        h_post = (tok_b * 1.0e9 / max(1.0, tps_post)) / 3600.0 if tok_b is not None else None
        h_post_14 = (tok_14_b * 1.0e9 / max(1.0, tps_post)) / 3600.0 if tok_14_b is not None else None
        rows.append(
            ScaleProjection(
                arch=arch,
                n_active_m=round(n_act / 1.0e6, 2),
                model_gflops_per_tok=round(m_flops / 1.0e9, 4),
                tps_prefix=round(tps_pre, 1),
                tps_postfix=round(tps_post, 1),
                tokens_req_b=round(tok_b, 3) if tok_b is not None else None,
                tokens_req_14pt_b=round(tok_14_b, 3) if tok_14_b is not None else None,
                hours_v5e1_prefix=round(h_pre, 2) if h_pre is not None else None,
                hours_v5e1_postfix=round(h_post, 2) if h_post is not None else None,
                hours_v5e1_postfix_14pt=round(h_post_14, 2) if h_post_14 is not None else None,
                cu_v5e1_postfix=round(h_post * TPU_V5E1_CU_PER_HOUR, 2) if h_post is not None else None,
                hours_v6e1_postfix=round(h_post / v6e_scale, 2) if h_post is not None else None,
            )
        )
    rows.sort(key=lambda r: float(r.hours_v5e1_postfix if r.hours_v5e1_postfix is not None else 1.0e9))
    return rows


def _assign_compute_tier(flops: float) -> int:
    dists = [abs(math.log10(max(1.0, flops)) - math.log10(b)) for b in ISOFLOP_BUDGETS]
    return int(np.argmin(dists))


def plot_isoflop_parabolas(
    fits: dict[str, ScalingLawFit],
    records: list[dict[str, Any]],
    flops_map: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int = PLOT_DPI,
) -> Path:
    """Render 3-tier Iso-FLOP parabolas with corrected FLOPs ratios vs legacy 6N fit."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=False)
    n_grid_m = np.geomspace(PARABOLA_N_MIN_M, PARABOLA_N_MAX_M, PARABOLA_GRID_N)
    n_grid = n_grid_m * 1.0e6
    k_eff_grid = _interp_keff(n_grid_m, flops_map)

    for idx, (budget_c, title) in enumerate(ISOFLOP_TIER_LABELS):
        ax = axes[idx]
        d_corr = budget_c / (k_eff_grid * n_grid)
        d_leg = budget_c / (LEGACY_FLOPS_DIVISOR * n_grid)

        if "legacy_clamped" in fits:
            y_leg = _eval_power_law(fits["legacy_clamped"], n_grid, d_leg)
            ax.plot(n_grid_m, y_leg, linestyle="--", color="#888888", linewidth=1.6, label="W108 Clamped (6N)")
        if "refit_14pt" in fits:
            y_14 = _eval_power_law(fits["refit_14pt"], n_grid, d_corr)
            ax.plot(n_grid_m, y_14, linestyle="-.", color="#1f77b4", linewidth=1.8, label="14-pt Refit (corrected k_eff)")
        if "refit_15pt" in fits:
            y_15 = _eval_power_law(fits["refit_15pt"], n_grid, d_corr)
            ax.plot(n_grid_m, y_15, linestyle="-", color="#d62728", linewidth=2.3, label="15-pt Refit (+W107 852M)")
            i_min = int(np.argmin(y_15))
            ax.scatter([n_grid_m[i_min]], [y_15[i_min]], marker="*", s=160, color="#d62728", zorder=6)

        tier_recs = []
        for r in records:
            ak = f"{int(r['num_layers'])}Lx{int(r['d_c'])}"
            m_fl = float(flops_map.get(ak, {}).get("model_flops_per_tok", LEGACY_FLOPS_DIVISOR * float(r["n_active"])))
            c_obs = float(r["tokens"]) * m_fl
            if _assign_compute_tier(c_obs) == idx and c_obs < 2.0e18:
                tier_recs.append((ak, float(r["n_active"]) / 1.0e6, float(r["val_ce"])))
        if tier_recs:
            xs = [t[1] for t in tier_recs]
            ys = [t[2] for t in tier_recs]
            ax.scatter(xs, ys, s=55, color="#111111", zorder=5, label="Observed Rep64K")
            for lbl, x_v, y_v in tier_recs:
                ax.annotate(lbl, (x_v, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)

        ax.set_xscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Active Params N_active (M)", fontsize=9.5)
        if idx == 0:
            ax.set_ylabel("Rep64K Validation CE (nats)", fontsize=9.5)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Wave 108 Quantum Chinchilla Iso-FLOP Parabolas (Corrected FLOPs vs Legacy 6N)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_iso_wallclock_frontiers(
    projections: list[ScaleProjection],
    target_ce: float,
    out_path: Path,
    dpi: int = PLOT_DPI,
) -> Path:
    """Render Iso-Wallclock bar/frontier comparisons for `v5e-1` pre-fix vs post-fix and `v6e-1`."""
    ordered = sorted(projections, key=lambda p: float(p.hours_v5e1_postfix if p.hours_v5e1_postfix is not None else 999.0))
    labels = [f"{p.arch}\n({p.n_active_m:.0f}M)" for p in ordered]
    h_pre = [float(p.hours_v5e1_prefix or 0.0) for p in ordered]
    h_post = [float(p.hours_v5e1_postfix or 0.0) for p in ordered]
    h_post_14 = [float(p.hours_v5e1_postfix_14pt or 0.0) for p in ordered]
    h_v6e = [float(p.hours_v6e1_postfix or 0.0) for p in ordered]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    x = np.arange(len(ordered), dtype=np.float64)
    w = 0.27
    ax_l.bar(x - w, h_pre, width=w, color="#b0b0b0", label="v5e-1 Pre-Fix (28.0% / Live)")
    ax_l.bar(x, h_post, width=w, color="#1f77b4", label="v5e-1 Post-Fix (38.5% / P0, 15-pt)")
    ax_l.bar(x + w, h_post_14, width=w, color="#ff7f0e", label="v5e-1 Post-Fix (14-pt conservative)")
    ax_l.axhline(COLAB_VM_CUTOFF_HOURS, color="#d62728", linestyle="--", linewidth=1.6, label="Colab 24.0h VM Cutoff")
    ax_l.axhline(TRACK_A_SAFE_HOURS_GATE, color="#2ca02c", linestyle=":", linewidth=1.8, label="Track A Safe Gate (20.0h)")
    for i, val in enumerate(h_post):
        ax_l.text(x[i], val + 0.4, f"{val:.1f}h", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels, fontsize=8.5)
    ax_l.set_ylabel("Wall-Clock Hours on 1x TPU v5e-1", fontsize=9.5)
    ax_l.set_title(f"1x v5e-1 Iso-Wallclock to {target_ce:.3f} Rep64K (~{OFFICIAL_TARGET_VAL_CE:.3f} Official P4)", fontsize=10.5, fontweight="bold")
    ax_l.grid(True, axis="y", alpha=0.25)
    ax_l.legend(fontsize=7.8, loc="upper left")

    by_n = sorted(projections, key=lambda p: p.n_active_m)
    n_acts = [p.n_active_m for p in by_n]
    h_post_by_n = [float(p.hours_v5e1_postfix or 0.0) for p in by_n]
    h_v6e_by_n = [float(p.hours_v6e1_postfix or 0.0) for p in by_n]
    cus_by_n = [float(p.cu_v5e1_postfix or 0.0) for p in by_n]
    ax_r.plot(n_acts, h_post_by_n, "o-", color="#1f77b4", linewidth=2.0, label="v5e-1 Post-Fix Hours")
    ax_r.plot(n_acts, h_v6e_by_n, "s-", color="#2ca02c", linewidth=2.0, label="v6e-1 Post-Fix Hours (918 TF)")
    for p, hv5, cu in zip(by_n, h_post_by_n, cus_by_n):
        dy = -16 if p.arch == "8Lx768" else 7
        ax_r.annotate(f"{p.arch}\n({cu:.0f} CU)", (p.n_active_m, hv5), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5)
    ax_r.axhline(TRACK_A_SAFE_HOURS_GATE, color="#2ca02c", linestyle=":", linewidth=1.5)
    ax_r.set_ylim(0.0, max(h_post_by_n + [TRACK_A_SAFE_HOURS_GATE]) * 1.15)
    ax_r.set_xlabel("Active Params N_active (M)", fontsize=9.5)
    ax_r.set_ylabel("Post-Fix Wall-Clock Hours", fontsize=9.5)
    ax_r.set_title("Hardware Frontier: v5e-1 (197 TF) vs v6e-1 (918 TF)", fontsize=10.5, fontweight="bold")
    ax_r.grid(True, alpha=0.25)
    ax_r.legend(fontsize=8.5, loc="center right")

    fig.suptitle("Wave 108 Iso-Wallclock Target-Scale Selection (8Lx768 Strictly #1)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_val_ce_contours(
    fit: ScalingLawFit,
    records: list[dict[str, Any]],
    projections: list[ScaleProjection],
    flops_map: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int = PLOT_DPI,
) -> Path:
    """Render 2D `(N_active, D)` Val CE contours with `3.315` / `3.280` isolines, Iso-FLOP, & Iso-Wallclock."""
    n_m_vec = np.geomspace(CONTOUR_N_MIN_M, CONTOUR_N_MAX_M, CONTOUR_GRID_N)
    d_m_vec = np.geomspace(CONTOUR_D_MIN_M, CONTOUR_D_MAX_M, CONTOUR_GRID_N)
    n_grid, d_grid = np.meshgrid(n_m_vec * 1.0e6, d_m_vec * 1.0e6)
    z_ce = _eval_power_law(fit, n_grid, d_grid)

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    cf = ax.contourf(n_m_vec, d_m_vec, z_ce, levels=18, cmap="viridis_r", alpha=0.78)
    fig.colorbar(cf, ax=ax, label="Predicted Rep64K Val CE (nats)")

    cs_bg = ax.contour(n_m_vec, d_m_vec, z_ce, levels=list(CONTOUR_LEVELS_CE), colors="#222222", linewidths=0.8, alpha=0.65)
    ax.clabel(cs_bg, fmt="%.3f", fontsize=7.5)

    cs_cal = ax.contour(n_m_vec, d_m_vec, z_ce, levels=[CALIBRATED_REP64K_TARGET_CE], colors=["#ff2a2a"], linewidths=2.6)
    ax.clabel(cs_cal, fmt={CALIBRATED_REP64K_TARGET_CE: "3.315 Rep64K (~3.280 Official P4)"}, fontsize=8.5)
    cs_raw = ax.contour(n_m_vec, d_m_vec, z_ce, levels=[RAW_REP64K_TARGET_CE], colors=["#ffae00"], linewidths=2.2, linestyles="--")
    ax.clabel(cs_raw, fmt={RAW_REP64K_TARGET_CE: "3.280 Rep64K"}, fontsize=8.0)

    k_eff_vec = _interp_keff(n_m_vec, flops_map)
    for b_c, lbl in ISOFLOP_TIER_LABELS:
        d_iso_m = (b_c / (k_eff_vec * n_m_vec * 1.0e6)) / 1.0e6
        ax.plot(n_m_vec, d_iso_m, linestyle=":", color="#ffffff", linewidth=1.2, alpha=0.9)
        ax.text(n_m_vec[-14], d_iso_m[-14], lbl.split("=", 1)[0].strip(), color="#ffffff", fontsize=7.5, fontweight="bold")

    # 20.0h post-fix Iso-Wallclock frontier across measured/interpolated scales
    wc_n = [p.n_active_m for p in sorted(projections, key=lambda r: r.n_active_m)]
    wc_d_20h_m = [(p.tps_postfix * 3600.0 * TRACK_A_SAFE_HOURS_GATE) / 1.0e6 for p in sorted(projections, key=lambda r: r.n_active_m)]
    ax.plot(wc_n, wc_d_20h_m, "D--", color="#00e5ff", linewidth=1.8, markersize=4.5, label="20.0h Post-Fix Iso-Wallclock (1x v5e-1)")
    ax.axhline(SHARD_40_TOKEN_CAPACITY / 1.0e6, color="#ffffff", linestyle="-.", linewidth=1.3, label="4.0B Token Cap (40 FineWeb Shards)")

    # Plot observed Wave 107/108 runs + selected 8Lx768 Track A target
    obs_x = [float(r["n_active"]) / 1.0e6 for r in records]
    obs_y = [float(r["tokens"]) / 1.0e6 for r in records]
    ax.scatter(obs_x, obs_y, c="#ffffff", edgecolors="#111111", s=55, zorder=6, label="Wave 107/108 Observed Runs")
    win = next((p for p in projections if p.arch == "8Lx768"), projections[0])
    if win.tokens_req_b is not None:
        ax.scatter([win.n_active_m], [win.tokens_req_b * 1000.0], marker="*", s=220, color="#ff2a2a", edgecolors="#ffffff", zorder=7, label=f"Track A Target: 8Lx768 ({win.tokens_req_b:.2f}B)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(CONTOUR_N_MIN_M, CONTOUR_N_MAX_M)
    ax.set_ylim(CONTOUR_D_MIN_M, CONTOUR_D_MAX_M)
    ax.set_xlabel("Active Params N_active (M)", fontsize=10)
    ax.set_ylabel("Training Tokens D (M)", fontsize=10)
    ax.set_title(f"Wave 108 Quantum Chinchilla Val CE Contours ({fit.label})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.88)
    ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def run_contour_plotter(cfg: PlotterConfig) -> dict[str, Any]:
    """Render all 3 Wave 108 Chinchilla plots and emit `wave108_contour_summary.json`."""
    bundle = load_fit_and_records(cfg)
    fits: dict[str, ScalingLawFit] = bundle["fits"]
    primary_fit = fits[bundle["primary_key"]]
    records: list[dict[str, Any]] = bundle["records"]
    flops_map: dict[str, dict[str, Any]] = bundle["flops_map"]
    projections: list[ScaleProjection] = bundle["projections"]

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    p_iso = plot_isoflop_parabolas(fits, records, flops_map, cfg.out_dir / OUT_ISOFLOP_PNG, dpi=cfg.dpi)
    p_wc = plot_iso_wallclock_frontiers(projections, cfg.target_rep64k, cfg.out_dir / OUT_WALLCLOCK_PNG, dpi=cfg.dpi)
    p_con = plot_val_ce_contours(primary_fit, records, projections, flops_map, cfg.out_dir / OUT_CONTOURS_PNG, dpi=cfg.dpi)

    winner = projections[0]
    summary = {
        "schema_version": "wave108_contour_summary_v1",
        "primary_fit_key": bundle["primary_key"],
        "primary_fit": {
            "label": primary_fit.label,
            "E": primary_fit.e_asymp,
            "A": primary_fit.a_coef,
            "B": primary_fit.b_coef,
            "alpha": primary_fit.alpha,
            "beta": primary_fit.beta,
            "r2": primary_fit.r2,
        },
        "calibrated_rep64k_target": cfg.target_rep64k,
        "selected_scale": winner.arch,
        "selected_scale_hours_v5e1_postfix": winner.hours_v5e1_postfix,
        "selected_scale_cu_v5e1_postfix": winner.cu_v5e1_postfix,
        "rendered_plots": {
            "isoflop_parabolas": str(p_iso),
            "iso_wallclock_frontiers": str(p_wc),
            "val_ce_contours": str(p_con),
        },
        "scale_projections": [
            {
                "arch": p.arch,
                "n_active_M": p.n_active_m,
                "tokens_req_B": p.tokens_req_b,
                "hours_v5e1_prefix": p.hours_v5e1_prefix,
                "hours_v5e1_postfix": p.hours_v5e1_postfix,
                "cu_v5e1_postfix": p.cu_v5e1_postfix,
                "hours_v6e1_postfix": p.hours_v6e1_postfix,
            }
            for p in projections
        ],
    }
    sum_path = cfg.out_dir / OUT_SUMMARY_JSON
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_json"] = str(sum_path)
    return summary


def parse_args(argv: list[str] | None = None) -> PlotterConfig:
    """Parse CLI arguments into a frozen `PlotterConfig`."""
    ap = argparse.ArgumentParser(description="Wave 108 Chinchilla Iso-FLOP, Iso-Wallclock, & Val CE Contour Plotter")
    ap.add_argument("--fit-json", type=Path, default=DEFAULT_FIT_JSON)
    ap.add_argument("--refit-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-rep64k", type=float, default=CALIBRATED_REP64K_TARGET_CE)
    ap.add_argument("--dpi", type=int, default=PLOT_DPI)
    ns = ap.parse_args(argv)
    return PlotterConfig(
        fit_json=ns.fit_json,
        refit_json=ns.refit_json,
        out_dir=ns.out_dir,
        target_rep64k=float(ns.target_rep64k),
        dpi=int(ns.dpi),
    )


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    summary = run_contour_plotter(cfg)
    print(
        f"[W108 Plotter] primary={summary['primary_fit_key']} winner={summary['selected_scale']} "
        f"({summary['selected_scale_hours_v5e1_postfix']}h, {summary['selected_scale_cu_v5e1_postfix']} CU) -> {cfg.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
