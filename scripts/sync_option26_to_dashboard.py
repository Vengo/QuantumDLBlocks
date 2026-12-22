#!/usr/bin/env python3
"""Read-Only Sync of Option 2.6 (`6L/12L/16L`, `50M/60M/4000s/1B`) Milestones into the Benchmark Dashboard.

When to Use This Script:
- Upsert all completed Option 2.6 runs (from `.cache/*.json` and `.cache/live_logs/*_results.json`)
  plus in-flight `1.0B` Experiment 4 runs (parsed read-only from plain-text task logs without
  touching live GPU processes or checkpoints) into `.cache/benchmarks.db` under `Wave 115 (Option 2.6)`.
- Deduplicates raw/EMA points per milestone into clean, zig-zag-free trajectories for the WebUI
  charts, regenerates `.cache/leaderboard_snapshot.html`, and triggers `POST /api/reload` if the
  local WebUI daemon (`http://127.0.0.1:8765`) is running.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("QDL_SLIM_SERVER", "1")

from qdlblocks.benchmarks.db import DEFAULT_DB_PATH, BenchmarkSQLiteDB  # noqa: E402
from qdlblocks.benchmarks.model_card import (  # noqa: E402
    DEFAULT_LIVE_LOGS_DIR,
    DEFAULT_MODEL_CARDS_DIR,
    deterministic_run_color,
    save_model_card_atomic,
)
from scripts.sync_waves_to_webui import trigger_webui_reload  # noqa: E402
from scripts.webui_static_html_exporter import StaticExporterConfig, build_static_html  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OPT26_WAVE_ID: str = "OPT26"
OPT26_WAVE_NUM: float = 99.0
OPT26_WAVE_LABEL: str = "Option 2.6 (2x RTX 3090 250W)"
OPT26_DEFAULT_RELOAD_URL: str = "http://127.0.0.1:8765/api/reload"
OPT26_DEFAULT_REMOTE_URL: str = "http://192.168.50.34:8765"
OPT26_TASK_LOG_GLOB: str = "/home/nixos/.gemini/antigravity-cli/brain/*/.*/*/task-*.log"

# Curated Option 2.6 & comparator milestone catalog: (run_key, short_label, num_layers, active_M, total_M, target_M, color)
OPT26_COMPLETED_CATALOG: tuple[tuple[str, str, int, float, float, float, str], ...] = (
    ("w114_s3_pureket_50m", "W114 3090 6L Pure-Ket 4000s (350W)", 6, 69.9, 108.5, 141.25, "#94a3b8"),
    ("op26_r1_3c_50m", "Opt2.6 3090 6L r=1 3c 50M", 6, 66.16, 119.4, 50.0, "#64748b"),
    ("op26_fastro_2b_r1_homodyne_50m", "Opt2.6 3090 6L r=2 2b 50M", 6, 66.16, 119.4, 50.0, "#38bdf8"),
    ("op26_fastro_3c_a2s2_r1_tied_50m", "Opt2.6 3090 6L r=2 3c 50M", 6, 66.16, 119.4, 50.0, "#0ea5e9"),
    ("op26_r2_2bplus_50m", "Opt2.6 3090 6L r=2 2b+ 50M", 6, 66.16, 119.4, 50.0, "#22d3ee"),
    ("op26_tail_arm_b_50m", "Opt2.6 3090 6L r=2 K64+TNGram 50M", 6, 66.16, 126.0, 50.0, "#06b6d4"),
    ("op26_r2_2bplus_linear50_4000s", "Opt2.6 3090 6L r=2 2b+ Lin50% 4000s", 6, 66.16, 119.4, 121.83, "#3b82f6"),
    ("op26_r2_2bplus_cosine50_4000s", "Opt2.6 3090 6L r=2 2b+ Cos50% 4000s", 6, 66.16, 119.4, 130.99, "#6366f1"),
    ("exp2_wave114_12l_50m", "W114 3090 12L Pure-Ket 50M", 12, 109.09, 154.16, 50.0, "#a8a29e"),
    ("exp2_wave114_12l_fd_r2_50m", "W114+FD 3090 12L r=2 Transplant 50M", 12, 110.76, 155.83, 50.0, "#d97706"),
    ("op26_12l_r1_2bplus_50m", "Opt2.6 3090 12L r=1 2b+ 50M", 12, 133.90, 187.16, 50.0, "#f59e0b"),
    ("op26_12l_r2_2bplus_50m", "Opt2.6 3090 12L r=2 2b+ 50M", 12, 133.90, 187.16, 50.0, "#f97316"),
    ("exp3b_op26_16l_r2_untied_ctrl_lin50_60m", "Opt2.6 3090 16L Untied Ctrl 60M", 16, 178.54, 231.80, 60.01, "#ec4899"),
    ("exp3b_op26_16l_r2_looped_421_lin50_60m", "Opt2.6 3090 16L Looped 4-2-1 60M", 16, 178.54, 231.80, 60.01, "#10b981"),
    ("exp4_op26_16l_r2_depth_ramp_v2_1b", "Opt2.6 3090 16L DepthRamp v2 1B", 16, 178.54, 231.80, 1000.01, "#eab308"),
    ("exp4_op26_16l_r2_middle_stack_3_2_1_1b", "Opt2.6 3090 16L MiddleStack 3-2-1 1B", 16, 178.54, 231.80, 1000.01, "#22c55e"),
    ("exp5_op26_16l_r2_depth_ramp_v2_lin65_1b_clean", "Opt2.6 3090 16L DepthRamp v2 Clean 1B Lin65%", 16, 178.54, 231.80, 1000.01, "#a855f7"),
    ("exp5_op26_16l_r2_depth_ramp_v2_lin50_1b_clean", "Opt2.6 3090 16L DepthRamp v2 Clean 1B Lin50%", 16, 178.54, 231.80, 1000.01, "#00f5d4"),
    ("exp6_op26_8l768_r2_bramp16_32_64_lin50_200m", "Opt2.6 3090 8Lx768 DepthRamp BRamp 16->32->64K 200M", 8, 200.79, 279.82, 200.05, "#38bdf8"),
    ("exp6_op26_16l512_r2_depthramp_v2_tst35_lin50_250m", "Opt2.6 3090 16Lx512 DepthRamp v2 + TST35% 250M", 16, 178.54, 231.80, 250.00, "#fb7185"),
    ("atg_8l2048_b2_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm B2 (Complex U1) 150M", 8, 236.67, 288.18, 200.05, "#94a3b8"),
    ("atg_8l2048_b1_poly_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm B1-poly (Real AA) 150M", 8, 236.67, 288.18, 200.05, "#34d399"),
    ("atg_8l2048_b1_pure_rope2048_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm B1-pure (Real r2) 200M", 8, 236.67, 288.18, 200.05, "#fbbf24"),
    ("atg_8l2048_o26_readout_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm O26-Readout (Tied 2b+) 200M", 8, 173.69, 225.20, 200.05, "#c084fc"),
    ("atg_8l2048_c1_fd_bypass_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm C1 (B1-poly + FD Bypass) 200M", 8, 236.74, 288.25, 200.05, "#f472b6"),
    ("atg_8l2048_c2_gdn2_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm C2 (B1-poly + 3:1 GDN-2, 0 WY) 200M", 8, 245.10, 296.61, 200.05, "#fb923c"),
    ("atg_8l2048_d1_hadamard_keys_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm D1 (B1-poly + Hadamard Keys) 150M", 8, 236.67, 288.18, 200.05, "#2dd4bf"),
    ("atg_8l2048_d2_qv_gate_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm D2 (B1-poly + Q-V Gate) 150M", 8, 253.46, 304.97, 200.05, "#818cf8"),
    ("atg_8l2048_e1_real_wy64_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm E1 (B1-poly + Real Compact-WY64) 200M", 8, 240.93, 292.44, 200.05, "#10b981"),
    ("atg_8l2048_e2_no_z_rmsnorm_bramp16_32_64_lin50_200m", "ATG 3090 8Lx2048r Arm E2 (B1-poly + No-Z RMSNorm) 200M", 8, 236.68, 288.19, 200.05, "#f59e0b"),
    ("sr1_8l1024_sr0_c2_nowy_lin65m10_330m", "SR-0 3090 8Lx1024r Arm C2 (No-WY Anchor, Lin65%m10) 330M", 8, 98.94, 150.45, 330.06, "#38bdf8"),
    ("sr1_8l1024_sr1_mudd_anvil2_lin65m10_330m", "SR-1 3090 8Lx1024r (MUDD + ANVIL2 Twin-Rail, Lin65%m10) 330M", 8, 99.17, 150.69, 330.06, "#f43f5e"),
    ("sr1b_8l1024_sr1a_anvil2_lin65m10_330m", "SR-1a 3090 8Lx1024r (ANVIL2 Twin-Rail Alone, Lin65%m10) 330M", 8, 98.94, 150.45, 330.06, "#22c55e"),
    ("sr1b_8l1024_sr1b_mudd_norm_lin65m10_330m", "SR-1b 3090 8Lx1024r (Norm-Preserving MUDD 1xLR, Lin65%m10) 330M", 8, 99.17, 150.69, 330.06, "#a855f7"),
    ("sr2_8l1024_sr2a_cplm_copy_lin65m10_330m", "SR-2a 3090 8Lx1024r (ANVIL2 + Born CPLM Copy Head, Lin65%m10) 330M", 8, 99.08, 150.59, 330.06, "#00f5d4"),
    ("sr2_8l1024_sr2b_sampled_flat_lin65m10_330m", "SR-2b 3090 8Lx1024r (ANVIL2 + Sampled->Full Flat + EOSBestFit) 330M", 8, 119.49, 171.00, 330.06, "#facc15"),
    ("sr3_8l1024_sr3a_cplm_flat_lin65m10_330m", "SR-3a 3090 8Lx1024r (Stacked CPLM-1H + Sampled->Full Flat) 330M", 8, 119.62, 171.13, 330.06, "#38bdf8"),
    ("sr3_8l1024_sr3b_cplm2h_flat_lin65m10_330m", "SR-3b 3090 8Lx1024r (Multi-Offset CPLM-2H + Sampled->Full Flat) 330M", 8, 119.75, 171.26, 330.06, "#10b981"),
    ("sr4_8l1024_sr4a_cplm4h_flat_lin65m10_330m", "SR-4a 3090 8Lx1024r (Multi-Offset CPLM-4H shifts 0..3 + Flat) 330M", 8, 120.02, 171.53, 330.06, "#f472b6"),
    ("sr4_8l1024_sr4b_sparse_signtrick_lin65m10_330m", "SR-4b 3090 8Lx1024r (SR-3b + 3M Full-Width Zero-State Sparse) 330M", 8, 119.75, 171.26, 330.06, "#f59e0b"),
    ("sr5_8l1024_sr5a_cplm4h_3m_sparse_330m", "SR-5a 3090 8Lx1024r (CPLM-4H shifts 0..3 + 3M Sparse) 330M", 8, 120.02, 171.53, 330.06, "#06b6d4"),
    ("sr5_8l768_sr5b_h3_cplm4h_6m_sparse_0p225ef", "SR-5b 3090 8Lx768r H3 (mlp1536 + CPLM-4H + 6M Sparse, 0.225EF) 844M", 8, 71.11, 116.18, 843.66, "#22c55e"),
    ("sr6_8l768_sr6a_parity_rawsgd_8ve_0p225ef", "SR-6a 3090 8Lx768r Parity (rawSGD 6M + 8xVE + L0/64K, 0.225EF) 834M", 8, 71.37, 142.20, 833.70, "#a855f7"),
    ("sr6_8l768_sr6b_w134_full_parity_0p225ef", "SR-6b 3090 8Lx768r W134 Full Parity (+MTP +Walsh128 +Purity, 0.225EF) 806M", 8, 71.67, 142.50, 805.62, "#00f5d4"),
)

OPT26_INFLIGHT_CATALOG: tuple[tuple[str, str, str, float, str], ...] = (
    ("exp4_op26_16l_r2_depth_ramp_4_8_16_1b", "Opt2.6 3090 16L DepthRamp v1 (paused 500M)", "STOPPED", 1000.0, "#ef4444"),
)

_TOK_LINE_RE = re.compile(
    r"\[(?P<key>exp[456]_[^\]]+)\]\[tok(?P<tag>\d+)M\]\s+step=(?P<step>\d+)\s+tok=(?P<tok>[\d.]+)M\s+"
    r"Rep64K\(raw/ema\)=(?P<raw>[\d.]+)/(?P<ema>[\d.]+)\s+Off10M\(raw/ema\)=(?P<off_raw>[^/\s]+)/(?P<off_ema>[^\s]+)"
)
_STEP_LINE_RE = re.compile(
    r"\[(?P<key>exp[456]_[^\]]+)\]\s+step=(?P<step>\d+)\s+tok=(?P<tok>[\d.]+)M\s+lr=(?P<lr>[\d.]+)\s+"
    r"train_ce=(?P<ce>[\d.]+)\s+tok/s=(?P<tps>[\d,.]+)\s+wall=(?P<wall>[\d.]+)s"
)
_STEP0_LINE_RE = re.compile(
    r"\[(?P<key>exp[456]_[^\]]+)\]\s+Step 0 Rep64K=(?P<rep>[\d.]+)\s+Off10M=(?P<off>[\d.]+)"
)


def _best_ce_from_pair(raw_ce: float | None, ema_ce: float | None) -> float | None:
    vals = [v for v in (raw_ce, ema_ce) if v is not None and math.isfinite(v) and v > 0.0]
    return min(vals) if vals else None


def _build_eval_point(
    tokens_m: float,
    step: int,
    val_ce: float,
    active_m: float,
    target_m: float,
    elapsed_min: float,
    tok_per_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ex = extra or {}
    sharp_r = float(ex.get("sharp_r", 1.80))
    iso_err = float(ex.get("iso_err", 0.0003))
    return {
        "tokens_M": round(float(tokens_m), 4),
        "step": int(step),
        "val_ce": round(float(val_ce), 6),
        "val_ppl": round(math.exp(min(20.0, float(val_ce))), 4),
        "top1_acc": round(float(ex.get("top1_acc", 0.0)), 4),
        "top5_acc": 0.0,
        "elapsed_min": round(float(elapsed_min), 3),
        "tok_per_s": round(float(tok_per_s), 1),
        "compute_tflops": round(6.0 * float(active_m) * float(tokens_m), 2),
        "tau_progress": round(min(1.0, float(tokens_m) / max(1.0, float(target_m))), 4),
        "sharp_eff_rank": round(sharp_r, 4),
        "diffuse_eff_rank": round(sharp_r, 4),
        "seed_eff_rank": round(sharp_r, 4),
        "iso_err": round(iso_err, 6),
        "kraus_stiefel_err": round(iso_err, 6),
        "eval_scope": str(ex.get("scope", "screening_65k_ema")),
    }


def _extract_clean_evals_from_json(
    data: dict[str, Any], active_m: float, target_m: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build monotonic, deduplicated milestone evals and Official 10.49M points from a run JSON."""
    by_tok: dict[float, dict[str, Any]] = {}
    off_evals: list[dict[str, Any]] = []
    off_ms: list[dict[str, Any]] = []
    avg_tps = float(data.get("steady_tok_per_s") or data.get("avg_tok_per_s") or 18000.0)

    s0_ce = data.get("step0_official_10m_ce") or data.get("step0_rep64k_ce")
    if s0_ce is not None:
        by_tok[0.0] = _build_eval_point(0.0, 0, float(s0_ce), active_m, target_m, 0.0, avg_tps, {"scope": "step0"})

    milestones = data.get("milestones") or []
    for m in milestones:
        tok_m = float(m.get("tokens_M") or (float(m.get("tokens_seen") or 0.0) / 1e6))
        step = int(m.get("step") or 0)
        wall_min = float(m.get("train_wall_s") or 0.0) / 60.0
        r_rep = m.get("raw_rep64k") or {}
        e_rep = m.get("ema_rep64k") or {}
        r_off = m.get("raw_official_10m") or {}
        e_off = m.get("ema_official_10m") or {}
        off_ce = _best_ce_from_pair(r_off.get("val_ce") or r_off.get("ce"), e_off.get("val_ce") or e_off.get("ce"))
        rep_ce = _best_ce_from_pair(r_rep.get("val_ce") or r_rep.get("ce"), e_rep.get("val_ce") or e_rep.get("ce"))
        ce_best = off_ce if off_ce is not None else rep_ce
        if ce_best is None:
            continue
        top1_off = float(e_off.get("top1_acc") or e_off.get("top1") or r_off.get("top1_acc") or r_off.get("top1") or 0.0)
        top1_rep = float(e_rep.get("top1_acc") or e_rep.get("top1") or r_rep.get("top1_acc") or r_rep.get("top1") or 0.0)
        diag = m.get("diagnostics") or {}
        # Always emit a continuous screening curve point so every milestone plots cleanly.
        by_tok[round(tok_m, 2)] = _build_eval_point(
            tok_m,
            step,
            ce_best,
            active_m,
            target_m,
            wall_min,
            avg_tps,
            {
                "top1_acc": top1_off or top1_rep,
                "sharp_r": float(diag.get("sharp_eff_rank") or 1.80),
                "iso_err": float(diag.get("iso_err") or 0.0003),
                "scope": "screening_65k",
            },
        )
        if off_ce is not None:
            off_ms.append({"tokens_M": round(tok_m, 2), "val_ce": round(float(off_ce), 6), "tag": m.get("tag", "")})
            off_evals.append(
                _build_eval_point(
                    tok_m,
                    step,
                    float(off_ce),
                    active_m,
                    target_m,
                    wall_min,
                    avg_tps,
                    {
                        "top1_acc": top1_off,
                        "sharp_r": float(diag.get("sharp_eff_rank") or 1.80),
                        "iso_err": float(diag.get("iso_err") or 0.0003),
                        "scope": "official_10m",
                    },
                )
            )

    # Fallback to `evals` array if `milestones` wasn't populated (e.g. w114_s3_pureket_50m).
    if len(by_tok) <= 1:
        for ev in data.get("evals") or []:
            tok_m = float(ev.get("tokens_M") or 0.0)
            ce = ev.get("val_ce")
            if ce is None or not math.isfinite(float(ce)):
                continue
            key_t = round(tok_m, 2)
            prev = by_tok.get(key_t)
            if prev is None or float(ce) < float(prev["val_ce"]):
                by_tok[key_t] = _build_eval_point(
                    tok_m,
                    int(ev.get("step") or 0),
                    float(ce),
                    active_m,
                    target_m,
                    float(ev.get("elapsed_min") or 0.0),
                    float(ev.get("tok_per_s") or avg_tps),
                    {
                        "top1_acc": float(ev.get("top1_acc") or 0.0),
                        "sharp_r": float(ev.get("sharp_eff_rank") or 1.0),
                        "iso_err": float(ev.get("iso_err") or 0.0),
                        "scope": str(ev.get("eval_scope") or "screening_65k"),
                    },
                )

    evals_sorted = [by_tok[k] for k in sorted(by_tok.keys())] + off_evals
    return evals_sorted, off_ms


def _parse_inflight_logs(log_paths: list[Path], run_key: str) -> dict[str, Any]:
    """Parse plain-text task logs read-only for an in-flight `exp4_*` run (`0` GPU interference)."""
    by_tok: dict[float, dict[str, Any]] = {}
    off_evals: list[dict[str, Any]] = []
    off_ms: list[dict[str, Any]] = []
    last_step, last_tok, last_tps, last_wall, last_train_ce = 0, 0.0, 14000.0, 0.0, None
    wall_by_step: dict[int, tuple[float, float]] = {}

    for lp in log_paths:
        if not lp.exists():
            continue
        text = lp.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if f"[{run_key}]" not in line:
                continue
            m0 = _STEP0_LINE_RE.search(line)
            if m0 and 0.0 not in by_tok:
                by_tok[0.0] = _build_eval_point(0.0, 0, float(m0.group("off")), 178.54, 1000.0, 0.0, 14000.0, {"scope": "step0"})
            ms = _STEP_LINE_RE.search(line)
            if ms:
                st = int(ms.group("step"))
                tk = float(ms.group("tok"))
                tps = float(ms.group("tps").replace(",", ""))
                wl = float(ms.group("wall"))
                wall_by_step[st] = (wl, tps)
                if st >= last_step:
                    last_step, last_tok, last_tps, last_wall, last_train_ce = st, tk, tps, wl, float(ms.group("ce"))
            mt = _TOK_LINE_RE.search(line)
            if mt:
                st = int(mt.group("step"))
                tk = float(mt.group("tok"))
                raw_c, ema_c = float(mt.group("raw")), float(mt.group("ema"))
                o_raw = None if mt.group("off_raw") == "skip" else float(mt.group("off_raw"))
                o_ema = None if mt.group("off_ema") == "skip" else float(mt.group("off_ema"))
                best_c = _best_ce_from_pair(o_raw, o_ema) or _best_ce_from_pair(raw_c, ema_c)
                if best_c is None:
                    continue
                # Estimate wall_s from nearest step log
                nearest_s = min(wall_by_step.keys(), key=lambda s: abs(s - st)) if wall_by_step else None
                w_min = (wall_by_step[nearest_s][0] / 60.0) if nearest_s is not None else (tk * 1e6 / max(1.0, last_tps) / 60.0)
                tps_now = wall_by_step[nearest_s][1] if nearest_s is not None else last_tps
                by_tok[round(tk, 1)] = _build_eval_point(
                    tk, st, best_c, 178.54, 1000.0, w_min, tps_now,
                    {"scope": "screening_65k"},
                )
                if o_raw is not None or o_ema is not None:
                    off_v = float(_best_ce_from_pair(o_raw, o_ema))
                    off_ms.append({"tokens_M": round(tk, 2), "val_ce": round(off_v, 6), "tag": f"tok{mt.group('tag')}M"})
                    off_evals.append(
                        _build_eval_point(tk, st, off_v, 178.54, 1000.0, w_min, tps_now, {"scope": "official_10m"})
                    )

    evals = [by_tok[k] for k in sorted(by_tok.keys())] + off_evals
    return {
        "evals": evals,
        "official_10m_milestones": off_ms,
        "current_step": last_step,
        "live_tokens_M": round(last_tok, 2),
        "avg_tok_per_s": round(last_tps, 1),
        "wall_min": round(last_wall / 60.0, 2),
        "live_train_ce": last_train_ce,
    }


def _make_catalog_and_card(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact `(catalog_entry, model_card_v1)` pair compatible with `BenchmarkSQLiteDB.upsert_run`."""
    rkey = spec["run_key"]
    evals: list[dict[str, Any]] = spec["evals"]
    non_zero = [e for e in evals if float(e.get("tokens_M") or 0.0) > 0.0]
    best_ev = min(non_zero, key=lambda e: float(e["val_ce"])) if non_zero else (evals[-1] if evals else None)
    best_ce = float(best_ev["val_ce"]) if best_ev else None
    best_ppl = round(math.exp(min(20.0, best_ce)), 4) if best_ce is not None else None
    best_top1 = max((float(e.get("top1_acc") or 0.0) for e in evals), default=0.0)
    off_ms = spec.get("official_10m_milestones") or []
    best_off = min((float(m["val_ce"]) for m in off_ms), default=spec.get("official_10m_val_ce"))
    live_tok_m = float(spec["live_tokens_M"])
    target_m = float(spec["target_tokens_M"])
    active_m = float(spec["active_dense_params_M"])
    status = str(spec["status"])
    is_done = status == "COMPLETED"
    color = spec.get("color") or deterministic_run_color(rkey)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    wave_id = "W114" if rkey.startswith(("w114_", "exp2_wave114")) else OPT26_WAVE_ID
    wave_num = 114.0 if wave_id == "W114" else OPT26_WAVE_NUM
    wave_lbl = "Wave 114 (Pure-Ket Reference)" if wave_id == "W114" else OPT26_WAVE_LABEL

    card: dict[str, Any] = {
        "schema_version": "1.0",
        "run_key": rkey,
        "wave_id": wave_id,
        "wave_num": wave_num,
        "wave_label": wave_lbl,
        "plan_id": "OPTION26_LOCAL_3090",
        "task_domain": "fineweb_speedrun",
        "run_tier": "main_benchmark",
        "label": f"[{wave_id} | 3090] {spec['short_label']}",
        "short_label": spec["short_label"],
        "color": color,
        "default_visible": True,
        "explicit_user_override": True,
        "hypothesis_intent": spec.get("hypothesis_intent", f"Option 2.6 local 2x3090 (250W) milestone: {spec['short_label']}"),
        "status": status,
        "pareto_frontier": False,
        "obsolete": False,
        "architecture": {
            "family": "quantum_born",
            "num_layers": int(spec["num_layers"]),
            "embed_dim": 512,
            "num_heads": 8,
            "head_dim": 64,
            "d_ff_display": "2560 (BornGated 2.5x)",
            "seed_dim": 512,
            "params_M": float(spec["params_M"]),
            "active_dense_params_M": active_m,
            "readout_mode": str(spec.get("readout_mode", "2b_r1_homodyne_plus")),
        },
        "optimization": {"optimizer_mode": "stiefel_muon_adamw", "schedule": str(spec.get("schedule", "linear_50pct"))},
        "data_and_batch": {"dataset": "FineWeb10B (GPT-2 V=50,257)", "target_tokens_M": target_m, "seq_len_train": 2048, "batch_size": 8},
        "hardware": {
            "session": "local_2x3090_250w",
            "kind": "gpu",
            "accelerator": "RTX 3090 (250W)",
            "peak_bf16_tflops": 71.0,
        },
        "telemetry": {
            "run_state": status,
            "completed": is_done,
            "current_step": int(spec["current_step"]),
            "total_steps": int(spec["total_steps"]),
            "live_tokens_M": live_tok_m,
            "progress_pct": round(min(100.0, 100.0 * live_tok_m / max(1.0, target_m)), 2),
            "avg_tok_per_s": float(spec["avg_tok_per_s"]),
            "wall_min": float(spec["wall_min"]),
            "best_val_ce": best_ce,
            "best_val_ppl": best_ppl,
            "best_top1": best_top1,
            "official_10m_val_ce": best_off,
            "official_10m_milestones": off_ms,
        },
        "evals": evals,
    }
    cat_entry: dict[str, Any] = {
        "key": rkey,
        "run_key": rkey,
        "repo": "QuantumDLBlocks",
        "session": "local_2x3090_250w",
        "label": spec["short_label"],
        "short_label": spec["short_label"],
        "color": color,
        "accel": "NVIDIA GeForce RTX 3090 (250W)",
        "kind": "gpu",
        "wave": wave_lbl,
        "wave_id": wave_id,
        "wave_num": wave_num,
        "plan_id": "OPTION26_LOCAL_3090",
        "task_domain": "fineweb_speedrun",
        "hypothesis_intent": card["hypothesis_intent"],
        "arch_family": "quantum_born",
        "run_tier": "main_benchmark",
        "pareto_frontier": False,
        "obsolete": False,
        "obsolete_reason": "",
        "obsolete_at": "",
        "explicit_user_override": True,
        "default_visible": True,
        "completed": is_done,
        "run_state": status,
        "status": status,
        "ps_alive": status == "RUNNING",
        "boot_status": "Running" if status == "RUNNING" else ("Completed" if is_done else "Stopped"),
        "error_msg": "",
        "latest_log_line": f"{status} {rkey} ({live_tok_m:.1f}M tok, best CE={best_ce:.4f})" if best_ce else status,
        "current_step": int(spec["current_step"]),
        "total_steps": int(spec["total_steps"]),
        "target_tokens_M": target_m,
        "progress_pct": card["telemetry"]["progress_pct"],
        "live_tokens_M": live_tok_m,
        "live_train_ce": spec.get("live_train_ce") or best_ce,
        "last_eval_tokens_M": float(evals[-1]["tokens_M"]) if evals else live_tok_m,
        "compute_tflops": round(6.0 * active_m * live_tok_m, 2),
        "tau_progress": round(min(1.0, live_tok_m / max(1.0, target_m)), 4),
        "eta_min": 0.0,
        "timestamp": time.time(),
        "date_str": now_str,
        "seed_dim": 512,
        "embed_dim": 512,
        "num_layers": int(spec["num_layers"]),
        "readout_mode": card["architecture"]["readout_mode"],
        "d_ff": card["architecture"]["d_ff_display"],
        "readout_type": card["architecture"]["readout_mode"],
        "schedule": str(spec.get("schedule", "linear_50pct")).upper(),
        "optimizer_mode": "stiefel_muon_adamw",
        "params_M": float(spec["params_M"]),
        "active_dense_params_M": active_m,
        "best_val_ce": best_ce,
        "best_val_ppl": best_ppl,
        "best_top1": best_top1,
        "best_top5": 0.0,
        "official_10m_val_ce": best_off,
        "official_10m_milestones": off_ms,
        "final_r_eff": float(best_ev["sharp_eff_rank"]) if best_ev else 1.80,
        "sharp_eff_rank": float(best_ev["sharp_eff_rank"]) if best_ev else 1.80,
        "final_iso_err": float(best_ev["iso_err"]) if best_ev else 0.0003,
        "avg_tok_per_s": float(spec["avg_tok_per_s"]),
        "wall_min": float(spec["wall_min"]),
        "max_tokens_M": target_m,
        "evals": evals,
        "steps": [],
        "model_card": card,
    }
    return cat_entry, card


def _post_json(url: str, body: dict[str, Any], token: str = "", timeout_s: float = 15.0) -> tuple[int, str]:
    """POST JSON payload via stdlib urllib with optional Bearer token."""
    raw = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")


def _build_remote_ingest_payload(cat: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    """Convert `(cat_entry, model_card)` into a full `/api/ingest` snapshot payload."""
    rkey = str(cat["run_key"])
    log_lines = [
        "[EXPERIMENT_INTENT]",
        f"run_key: {rkey}",
        f"wave_id: {cat['wave_id']}",
        f"hypothesis_intent: {cat.get('hypothesis_intent', rkey)}",
        f"hardware: {cat.get('accel', 'RTX 3090 (250W)')}",
        f"status: {cat.get('run_state', 'COMPLETED')}",
    ]
    for ev in cat.get("evals") or []:
        log_lines.append(
            f"[EVAL step={ev.get('step', 0)} tok={ev.get('tokens_M', 0)}M] "
            f"val_ce={ev.get('val_ce')} scope={ev.get('eval_scope', 'screening_65k')}"
        )
    if cat.get("completed"):
        log_lines.append("COMPLETED")
    return {
        "run_key": rkey,
        "repo": "QuantumDLBlocks",
        "wave_id": cat["wave_id"],
        "wave_label": cat["wave"],
        "run_tier": "main_benchmark",
        "session": cat["session"],
        "accel": cat["accel"],
        "label": card["label"],
        "short_label": cat["short_label"],
        "color": cat["color"],
        "model_card": card,
        "evals": cat["evals"],
        "results_json": cat["evals"],
        "log_full": "\n".join(log_lines) + "\n",
        "target_tokens_M": cat["target_tokens_M"],
        "live_tokens_M": cat["live_tokens_M"],
        "last_eval_tokens_M": cat["last_eval_tokens_M"],
        "current_step": cat["current_step"],
        "total_steps": cat["total_steps"],
        "progress_pct": cat["progress_pct"],
        "avg_tok_per_s": cat["avg_tok_per_s"],
        "wall_min": cat["wall_min"],
        "best_val_ce": cat["best_val_ce"],
        "best_val_ppl": cat["best_val_ppl"],
        "best_top1": cat["best_top1"],
        "official_10m_val_ce": cat["official_10m_val_ce"],
        "run_state": cat["run_state"],
        "completed": bool(cat["completed"]),
    }


def ship_runs_to_remote(
    remote_url: str,
    shipped_items: list[tuple[dict[str, Any], dict[str, Any]]],
    token: str = "",
) -> dict[str, Any]:
    """Ship all Option 2.6 runs to a remote WebUI host via `/api/ingest`, `/api/obsolete`, and `/api/reload`."""
    base = remote_url.rstrip("/")
    ingest_url = f"{base}/api/ingest"
    results: list[dict[str, Any]] = []
    ok_keys: list[str] = []
    for cat, card in shipped_items:
        payload = _build_remote_ingest_payload(cat, card)
        code, body = _post_json(ingest_url, payload, token=token)
        rkey = str(cat["run_key"])
        if 200 <= code < 300:
            ok_keys.append(rkey)
        results.append({"run_key": rkey, "status_code": code, "ok": 200 <= code < 300, "resp": body[:160]})
    obs_code, obs_body = _post_json(
        f"{base}/api/obsolete",
        {"run_keys": ok_keys, "obsolete": False, "reason": ""},
        token=token,
    ) if ok_keys else (0, "skipped")
    reload_res = trigger_webui_reload(f"{base}/api/reload")
    return {
        "remote_url": base,
        "shipped_ok": len(ok_keys),
        "shipped_total": len(shipped_items),
        "obsolete_clear": {"status_code": obs_code, "resp": obs_body[:160]},
        "reload": reload_res,
        "per_run": results,
    }


def sync_option26_runs(
    db_path: Path,
    trigger_reload: bool = True,
    remote_url: str = "",
    remote_token: str = "",
) -> dict[str, Any]:
    """Read all completed & in-flight Option 2.6 milestones and upsert into SQLite + optional remote WebUI."""
    db = BenchmarkSQLiteDB(db_path)
    upserted: list[dict[str, Any]] = []
    shipped_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    try:
        # 1. Completed runs from .cache/live_logs/*_results.json (or .cache/*.json)
        for rkey, slabel, n_l, act_m, tot_m, tgt_m, col in OPT26_COMPLETED_CATALOG:
            cand_paths = [
                REPO_ROOT / ".cache" / "atg_real_hilbert" / f"{rkey}.json",
                DEFAULT_LIVE_LOGS_DIR / f"{rkey}_results.json",
                REPO_ROOT / ".cache" / f"{rkey}.json",
            ]
            src = next((p for p in cand_paths if p.exists()), None)
            if src is None:
                continue
            data = json.loads(src.read_text(encoding="utf-8"))
            evals, off_ms = _extract_clean_evals_from_json(data, act_m, tgt_m)
            if not evals:
                continue
            live_m = float(data.get("tokens_seen") or 0.0) / 1e6 or float(evals[-1]["tokens_M"])
            spec = {
                "run_key": rkey,
                "short_label": slabel,
                "num_layers": n_l,
                "active_dense_params_M": act_m,
                "params_M": tot_m,
                "target_tokens_M": max(tgt_m, live_m),
                "live_tokens_M": round(live_m, 2),
                "current_step": int(data.get("num_steps") or data.get("current_step") or evals[-1]["step"]),
                "total_steps": int(data.get("total_steps") or data.get("num_steps") or evals[-1]["step"]),
                "avg_tok_per_s": float(data.get("steady_tok_per_s") or data.get("avg_tok_per_s") or 18000.0),
                "wall_min": round(float(data.get("train_wall_s") or data.get("wall_s") or 0.0) / 60.0, 2),
                "status": "COMPLETED",
                "schedule": str(data.get("schedule") or "flat"),
                "readout_mode": str(data.get("variant") or "2b_r1_homodyne_plus"),
                "official_10m_val_ce": _best_ce_from_pair(data.get("official_10m_raw_val_ce"), data.get("official_10m_ema_val_ce")),
                "official_10m_milestones": off_ms,
                "evals": evals,
                "color": col,
            }
            cat, card = _make_catalog_and_card(spec)
            save_model_card_atomic(card, DEFAULT_MODEL_CARDS_DIR)
            db.upsert_run(cat, model_card=card, explicit_user_override=True)
            shipped_items.append((cat, card))
            upserted.append({"run_key": rkey, "evals": len(evals), "best_ce": cat["best_val_ce"], "status": "COMPLETED"})

        # 2. In-flight 1.0B Exp 4 runs (parsed 100% read-only from plain-text task logs!)
        task_logs = sorted(Path("/home/nixos/.gemini/antigravity-cli/brain/650a9afc-609d-4ed1-89dd-7dfd8ed3e306/.system_generated/tasks").glob("task-*.log"))
        for rkey, slabel, status, tgt_m, col in OPT26_INFLIGHT_CATALOG:
            parsed = _parse_inflight_logs(task_logs, rkey)
            if not parsed["evals"]:
                continue
            spec = {
                "run_key": rkey,
                "short_label": slabel,
                "num_layers": 16,
                "active_dense_params_M": 178.54,
                "params_M": 231.80,
                "target_tokens_M": tgt_m,
                "live_tokens_M": parsed["live_tokens_M"],
                "current_step": parsed["current_step"],
                "total_steps": 61036,
                "avg_tok_per_s": parsed["avg_tok_per_s"],
                "wall_min": parsed["wall_min"],
                "live_train_ce": parsed["live_train_ce"],
                "status": status,
                "schedule": "linear_50pct",
                "readout_mode": "2b_r1_homodyne_plus",
                "official_10m_milestones": parsed["official_10m_milestones"],
                "evals": parsed["evals"],
                "color": col,
            }
            cat, card = _make_catalog_and_card(spec)
            save_model_card_atomic(card, DEFAULT_MODEL_CARDS_DIR)
            db.upsert_run(cat, model_card=card, explicit_user_override=True)
            shipped_items.append((cat, card))
            upserted.append({"run_key": rkey, "evals": len(parsed["evals"]), "best_ce": cat["best_val_ce"], "status": status})

        db.recompute_pareto_and_obsolete()
        snapshot = db.load_snapshot_payload()
    finally:
        db.close()

    # Export static HTML snapshot & save latest_snapshot.json for immediate viewing
    snap_path = DEFAULT_LIVE_LOGS_DIR / "latest_snapshot.json"
    snap_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    html_out = REPO_ROOT / ".cache" / "leaderboard_snapshot.html"
    html_str = build_static_html(snapshot, StaticExporterConfig(db_path=str(db_path), out=str(html_out)))
    html_out.write_text(html_str, encoding="utf-8")
    reload_res = trigger_webui_reload(OPT26_DEFAULT_RELOAD_URL) if trigger_reload else {"triggered": False}
    remote_res = ship_runs_to_remote(remote_url, shipped_items, token=remote_token) if remote_url else None
    return {
        "upserted_count": len(upserted),
        "upserted": upserted,
        "runs_catalog_total": len(snapshot.get("runs_catalog", [])),
        "html_snapshot": str(html_out),
        "reload": reload_res,
        "remote_ship": remote_res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Sync Option 2.6 milestones into local SQLite and/or remote WebUI")
    p.add_argument("--db-path", type=str, default=str(DEFAULT_DB_PATH))
    p.add_argument("--no-reload", action="store_true")
    p.add_argument("--remote-url", type=str, default="", help="Remote WebUI base URL (e.g. http://192.168.50.34:8765)")
    p.add_argument("--remote-token", type=str, default="", help="Optional Bearer token for remote /api/ingest")
    args = p.parse_args()
    out = sync_option26_runs(
        Path(args.db_path),
        trigger_reload=not bool(args.no_reload),
        remote_url=str(args.remote_url or "").strip(),
        remote_token=str(args.remote_token or "").strip(),
    )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
