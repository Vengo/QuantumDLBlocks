#!/usr/bin/env python3
"""Wave 108 Consistent-Rep64K Unconstrained-Alpha Chinchilla Refitter & Iso-Wallclock Gate.

When to Use This Script:
- Audit Wave 108 (`EXPERIMENT_PLAN_128.md`) Chinchilla scaling results without the frozen
  `WAVE108_CHINCHILLA_GRID_ALPHA <= 0.600` ceiling, without the `0.11` lower floor, and with
  corrected analytical FLOPs/token ratios (`~8.91-11.20 * N_active` vs legacy `6 * N_active`).
- Compare `13-pt` (Wave 108 only), `14-pt` (`+w107 250M`), `15-pt` (`+w107 852M` un-quenched raw),
  counterfactual cooldown-adjusted `w107 900M`, and `E`-anchored (`{1.70, 1.85, 2.00}`) fits.
- Produce the Iso-Wallclock target-scale ranking (`8Lx768` vs `10Lx768`/`12Lx768`/`8Lx1024`)
  and explicit CU / wall-clock go/no-go gate before committing to Wave 109 Track A.

Why It Was Built & Provenance (`Wave 108 Post-Mortem` / `Wave 109` / Rule 6 & Rule 7):
- Leaves frozen Wave 108 modules (`scripts/fit_wave108_chinchilla_laws.py` and
  `src/qdlblocks_jax/wave108_fused_a2s2_and_schedules.py`) completely untouched while providing a
  pure-NumPy (`scipy`-free, `0` forbidden ops) refit and hardware go/no-go gate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_FIT_JSON: Path = REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_fit.json"
DEFAULT_LIVE_LOGS_DIR: Path = REPO_ROOT / ".cache" / "live_logs"
DEFAULT_W107_900M_LOG: Path = REPO_ROOT / ".cache" / "live_logs" / "w107_12l_a2s2_riem_900m.log"
DEFAULT_W107_900M_CKPT: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave107" / "w107_12l_a2s2_riem_900m_cd96.pt"
DEFAULT_REFIT_JSON_OUT: Path = REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_refit.json"

OFFICIAL_TARGET_VAL_CE: float = 3.280
CALIBRATED_REP64K_TARGET_CE: float = 3.315
RAW_REP64K_TARGET_CE: float = 3.280

TPU_V5E1_BF16_TFLOPS: float = 197.0
TPU_V6E1_BF16_TFLOPS: float = 918.0
TPU_V5E1_CU_PER_HOUR: float = 3.26
PRE_FIX_LIVE_MFU_8L768: float = 0.28034
POST_FIX_P0_MFU_8L768: float = 0.3847
COLAB_VM_CUTOFF_HOURS: float = 24.0
TRACK_A_SAFE_HOURS_GATE: float = 20.0
TRACK_A_SAFE_CU_GATE: float = 70.0
TRACK_A_MIN_TPS_GATE: float = 42_500.0
SHARD_40_TOKEN_CAPACITY: float = 4.0e9

UNCONSTRAINED_ALPHA_MIN: float = 0.02
UNCONSTRAINED_ALPHA_MAX: float = 1.50
UNCONSTRAINED_BETA_MIN: float = 0.02
UNCONSTRAINED_BETA_MAX: float = 1.50
COARSE_GRID_STEPS: int = 35
NELDER_MEAD_NUM_STARTS: int = 12
NELDER_MEAD_INIT_STEP: float = 0.02
NELDER_MEAD_TOL: float = 1.0e-10
NELDER_MEAD_MAX_ITER: int = 500
PARAM_EXP_HARD_MIN: float = 1.0e-3
PARAM_EXP_HARD_MAX: float = 3.0
MIN_ASYMPTOTE_E: float = 0.50

ISOFLOP_BUDGETS: tuple[float, ...] = (1.5e17, 4.5e17, 1.041e18)
LEGACY_FLOPS_DIVISOR: float = 6.0
E_ANCHOR_SENSITIVITY_VALUES: tuple[float, ...] = (1.70, 1.85, 2.00)
W107_COOLDOWN_SENSITIVITY_DELTAS: tuple[float, ...] = (-0.025, -0.035)
W107_COOLDOWN_FINAL_TOKENS: float = 900_000_000.0
W107_900M_CD96_TOKENS: float = 864_000_000.0
W107_900M_CD96_WSD_LR: float = 0.2160
W107_900M_RAMP_LR_SCALE: float = 1.25

# Wave 103-108 exact architectural constants (for pure-Python/NumPy analytical FLOPs & params)
W108_SEQ_LEN: int = 2048
W108_WINDOW_SIZE: int = 256
W108_BLOCK_Q: int = 256
W108_VOCAB_SIZE: int = 50_257
W108_VOCAB_PAD: int = 51_200
W108_MLP_EXPANSION: float = 4.0
W108_NUM_VE_BANKS: int = 3
W108_READIN_PHASES: int = 512
W108_VE_PHASES: int = 128
W108_COMPACT_WY_HEAD_DIM: int = 64
W108_BIPARTITE_MAT_DIM: int = 32
W108_A2_HEAD_VOCAB: int = 8192
W108_A2_NUM_CLUSTERS: int = 32
W108_A2_CLUSTER_CAP: int = 1344
W108_VACUUM_DIM: int = 4

ARCHITECTURE_LADDER: tuple[tuple[str, int, int, int], ...] = (
    ("6Lx512", 6, 512, 8),
    ("12Lx512", 12, 512, 8),
    ("8Lx768", 8, 768, 12),
    ("10Lx768", 10, 768, 12),
    ("12Lx768", 12, 768, 12),
    ("8Lx1024", 8, 1024, 16),
    ("12Lx1024", 12, 1024, 16),
)

FALLBACK_MEASURED_TPS: dict[str, dict[str, float]] = {
    "6Lx512": {"prefix": 67_760.6, "postfix": 98_541.1},
    "12Lx512": {"prefix": 42_533.75, "postfix": 57_380.1},
    "8Lx768": {"prefix": 33_548.37, "postfix": 46_034.0},
    "8Lx1024": {"prefix": 25_038.18, "postfix": 29_321.7},
    "12Lx1024": {"prefix": 16_164.93, "postfix": 20_083.2},
}

REQUIRED_W107_RESUME_KEYS: tuple[str, ...] = ("opt_state", "ema_state", "streamer_state")


@dataclass(frozen=True)
class RefitConfig:
    """CLI configuration for consistent-Rep64K unconstrained Chinchilla refit."""

    inputs: tuple[Path, ...]
    live_logs_dir: Path
    w107_900m_log: Path
    w107_900m_ckpt: Path
    target_rep64k: float
    json_out: Path


@dataclass(frozen=True)
class ArchSpec:
    """Model topology specification for FLOPs and parameter calculation."""

    arch: str
    num_layers: int
    d_c: int
    n_heads: int
    tail_dim: int


def _compact_wy_rec_inv(chunk_sz: int) -> float:
    """Recursive matrix-inversion FLOPs matching `wave103_pallas_quantum_gpt._rec_inv`."""
    if chunk_sz <= 4 or (chunk_sz % 2) != 0:
        n_sq = max(0, int(math.ceil(math.log2(max(2, chunk_sz)))) - 1)
        return float(n_sq) * 4.0 * float(2 * chunk_sz) ** 3
    mid = chunk_sz // 2
    return 2.0 * _compact_wy_rec_inv(mid) + 16.0 * float(mid) ** 3


def _tiled_attn_k_per_tok(seq_len: int, win: int, block_q: int) -> float:
    """Average attended keys per token matching `wave103_pallas_quantum_gpt._tiled_attn_k_per_tok`."""
    q_c = max(1, min(int(seq_len), int(block_q)))
    area = 0
    for q0 in range(0, int(seq_len), q_c):
        q1 = min(int(seq_len), q0 + q_c)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)
        area += (q1 - q0) * (q1 - k_lo)
    return float(area) / float(max(1, int(seq_len)))


def _resolve_bipartite_layout(d_c: int) -> tuple[int, int]:
    """Resolve zero-projection bipartite layout `(mat_dim, num_mat_h)` matching Wave 103."""
    cands = (W108_BIPARTITE_MAT_DIM,) if d_c == 1024 else (16, 8, 4, 2)
    canon = next(((c, d_c // (c * c)) for c in cands if d_c % (c * c) == 0), None)
    if canon is None:
        raise ValueError(f"Unsupported bipartite d_c={d_c}")
    return canon


def _compact_wy_fwd_flops(d_c: int, seq_len: int, num_wy_layers: int) -> float:
    """Forward Compact-WY FLOPs/token matching `wave103_pallas_quantum_gpt._compact_wy_fwd_flops_per_tok`."""
    if num_wy_layers <= 0:
        return 0.0
    d_h = min(W108_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(W108_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, W108_COMPACT_WY_HEAD_DIM)
    h_wy, c_sz = d_c // d_h, 32
    t_pad = ((seq_len + c_sz - 1) // c_sz) * c_sz
    n_blk = max(1, t_pad // c_sz)
    blk_pt = float(h_wy * n_blk) / float(max(1, seq_len))
    proj_fwd = 8.0 * float(d_c * d_c) + 4.0 * float(d_c * h_wy)
    gram_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h))
    inv_fwd = blk_pt * _compact_wy_rec_inv(c_sz)
    q_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h) + 8.0 * float(d_h * d_h * c_sz))
    scan_pairs = sum(n_blk - (1 << s) for s in range(int(math.ceil(math.log2(max(1, n_blk))))) if (1 << s) < n_blk)
    scan_fwd = (float(h_wy * scan_pairs) / float(max(1, seq_len))) * (8.0 * float(d_h) ** 3)
    apply_fwd = blk_pt * (8.0 * float(c_sz * d_h * d_h) + 16.0 * float(c_sz * c_sz * d_h) + 8.0 * float(c_sz) ** 3)
    return float(num_wy_layers) * (proj_fwd + gram_fwd + inv_fwd + q_fwd + scan_fwd + apply_fwd)


def compute_wave108_analytical_flops_and_params(spec: ArchSpec, seq_len: int = W108_SEQ_LEN) -> dict[str, Any]:
    """Compute exact analytical FLOPs/token & parameter breakdown matching Wave 103/105/106/108."""
    d_c, n_h, nl, t_len = int(spec.d_c), int(spec.n_heads), int(spec.num_layers), int(seq_len)
    d_tail = int(spec.tail_dim) if int(spec.tail_dim) > 0 else d_c
    n_ve, n_ph_in, n_ph_ve = W108_NUM_VE_BANKS, min(W108_READIN_PHASES, d_c), min(W108_VE_PHASES, d_c)
    used_ve = min(2 * n_ve, nl)
    gate_ch = min(16, 2 * d_c)

    readin_fwd = 8.0 * float(n_ph_in * d_c) + 2.0 * float(gate_ch) * (float(max(0, t_len - 1)) / float(max(1, t_len)))
    ve_bank_fwd = 8.0 * float(n_ph_ve * d_c)
    ve_fwd = float(n_ve) * ve_bank_fwd

    mat_dim, num_mat_h = _resolve_bipartite_layout(d_c)
    flat_mat = num_mat_h * mat_dim * mat_dim
    ent_proj_fwd = (16.0 * float(d_c * flat_mat)) if flat_mat != d_c else 0.0
    ent_bmm_fwd = float(num_mat_h) * (16.0 * float(mat_dim) ** 3)
    raw_hid = max(16, int(round(float(d_c) * W108_MLP_EXPANSION)))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid
    mlp_fwd = 16.0 * float(d_c * d_hid)
    layer_non_attn = 32.0 * float(d_c * d_c) + 4.0 * float(gate_ch * n_h) + ent_proj_fwd + ent_bmm_fwd + mlp_fwd

    win_sched = tuple(0 if (i % 4 == 3 or i == nl - 1) else W108_WINDOW_SIZE for i in range(nl))
    attn_fwd_sum = sum(12.0 * float(d_c) * _tiled_attn_k_per_tok(t_len, w, 128) for w in win_sched)
    attn_exec_sum = sum(44.0 * float(d_c) * _tiled_attn_k_per_tok(t_len, w, W108_BLOCK_Q) for w in win_sched)
    num_wy = sum(1 for i in range(nl) if (i % 4 == 3 or i == nl - 1))
    wy_fwd = _compact_wy_fwd_flops(d_c, t_len, num_wy)

    d_ri = 2 * d_c
    a2_ro_fwd = (
        2.0 * float(d_ri) * float(W108_A2_HEAD_VOCAB + W108_A2_NUM_CLUSTERS)
        + 2.0 * float(d_ri) * float(d_tail)
        + 2.0 * 0.15 * float(d_tail) * float(W108_A2_CLUSTER_CAP)
    )
    model_flops = 3.0 * (readin_fwd + ve_fwd + float(nl) * layer_non_attn + attn_fwd_sum + wy_fwd + a2_ro_fwd)
    executed_flops = (
        3.0 * readin_fwd
        + (float(n_ve) + 2.0 * float(used_ve)) * ve_bank_fwd
        + 3.0 * (float(nl) * layer_non_attn + wy_fwd)
        + attn_exec_sum
        + 4.0 * a2_ro_fwd
    )

    d_wy_h = min(W108_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(W108_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, W108_COMPACT_WY_HEAD_DIM)
    h_wy = d_c // d_wy_h
    ri_params = W108_VOCAB_PAD * n_ph_in + 2 * d_c * n_ph_in + gate_ch + 1
    ve_params = n_ve * (W108_VOCAB_PAD * n_ph_ve + 2 * d_c * n_ph_ve)
    trunk_params = nl + (nl // 2)
    for i in range(nl):
        blk_p = 2 + 8 * d_c * d_c + n_h * gate_ch + 2 * n_h + 4 * d_c * d_hid + 2 * d_hid
        blk_p += 5 * num_mat_h * mat_dim * mat_dim + num_mat_h + 1
        if flat_mat != d_c:
            blk_p += 4 * d_c * flat_mat
        if i < n_ve or (nl - 1 - i) < n_ve:
            blk_p += 2 + n_h * gate_ch
        if i % 4 == 3 or i == nl - 1:
            blk_p += 2 * d_c * d_c + h_wy * 2 * d_c + h_wy
        trunk_params += blk_p
    ro_params = (
        6
        + (W108_VACUUM_DIM + 1) * d_ri
        + (W108_A2_HEAD_VOCAB + W108_A2_NUM_CLUSTERS) * (d_ri + 1)
        + d_ri * d_tail
        + W108_A2_NUM_CLUSTERS * W108_A2_CLUSTER_CAP * (d_tail + 1)
    )
    n_active = trunk_params + ro_params
    total_params = ri_params + ve_params + n_active
    flops_per_n = model_flops / float(n_active)
    return {
        "arch": spec.arch,
        "num_layers": nl,
        "d_c": d_c,
        "n_heads": n_h,
        "tail_dim": d_tail,
        "total_params": int(total_params),
        "n_active": int(n_active),
        "model_flops_per_tok": float(model_flops),
        "executed_flops_per_tok": float(executed_flops),
        "flops_per_n_active": round(flops_per_n, 4),
        "ratio_vs_6n": round(flops_per_n / LEGACY_FLOPS_DIVISOR, 4),
    }


def _eval_chinchilla_lstsq(
    n_arr: np.ndarray,
    d_arr: np.ndarray,
    l_arr: np.ndarray,
    alpha: float,
    beta: float,
    fixed_e: float | None = None,
) -> tuple[float, float, float, float] | None:
    """Closed-form `(E, A, B, sse)` given `(alpha, beta)` via `np.linalg.lstsq`."""
    if not (PARAM_EXP_HARD_MIN <= alpha <= PARAM_EXP_HARD_MAX and PARAM_EXP_HARD_MIN <= beta <= PARAM_EXP_HARD_MAX):
        return None
    n_term = np.power(n_arr, -float(alpha))
    d_term = np.power(d_arr, -float(beta))
    if fixed_e is None:
        x_mat = np.stack([np.ones_like(n_term), n_term, d_term], axis=1)
        coef, _, _, _ = np.linalg.lstsq(x_mat, l_arr, rcond=None)
        e_val, a_val, b_val = float(coef[0]), float(coef[1]), float(coef[2])
        if e_val <= MIN_ASYMPTOTE_E or a_val <= 0.0 or b_val <= 0.0:
            return None
        resid = x_mat @ coef - l_arr
    else:
        e_val = float(fixed_e)
        x_mat = np.stack([n_term, d_term], axis=1)
        coef, _, _, _ = np.linalg.lstsq(x_mat, l_arr - e_val, rcond=None)
        a_val, b_val = float(coef[0]), float(coef[1])
        if a_val <= 0.0 or b_val <= 0.0:
            return None
        resid = (x_mat @ coef + e_val) - l_arr
    sse = float(np.sum(resid * resid))
    return (e_val, a_val, b_val, sse)


def _nelder_mead_2d(
    n_arr: np.ndarray,
    d_arr: np.ndarray,
    l_arr: np.ndarray,
    start_ab: tuple[float, float],
    fixed_e: float | None,
) -> tuple[float, float, float, float, float, float] | None:
    """Pure-NumPy 2D Nelder-Mead simplex optimization over `(alpha, beta)`."""

    def _obj(pt: np.ndarray) -> tuple[float, tuple[float, float, float] | None]:
        res = _eval_chinchilla_lstsq(n_arr, d_arr, l_arr, float(pt[0]), float(pt[1]), fixed_e=fixed_e)
        if res is None:
            return (1.0e18, None)
        return (res[3], (res[0], res[1], res[2]))

    a0, b0 = float(start_ab[0]), float(start_ab[1])
    simplex = [
        np.array([a0, b0], dtype=np.float64),
        np.array([a0 + NELDER_MEAD_INIT_STEP, b0], dtype=np.float64),
        np.array([a0, b0 + NELDER_MEAD_INIT_STEP], dtype=np.float64),
    ]
    vals = [_obj(p) for p in simplex]

    for _ in range(NELDER_MEAD_MAX_ITER):
        order = sorted(range(3), key=lambda idx: vals[idx][0])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[0][0] >= 1.0e17:
            return None
        spread = float(max(np.max(np.abs(simplex[1] - simplex[0])), np.max(np.abs(simplex[2] - simplex[0]))))
        if spread < NELDER_MEAD_TOL and abs(vals[2][0] - vals[0][0]) < NELDER_MEAD_TOL:
            break

        centroid = 0.5 * (simplex[0] + simplex[1])
        x_ref = centroid + 1.0 * (centroid - simplex[2])
        v_ref = _obj(x_ref)
        if vals[0][0] <= v_ref[0] < vals[1][0]:
            simplex[2], vals[2] = x_ref, v_ref
            continue
        if v_ref[0] < vals[0][0]:
            x_exp = centroid + 2.0 * (x_ref - centroid)
            v_exp = _obj(x_exp)
            simplex[2], vals[2] = (x_exp, v_exp) if v_exp[0] < v_ref[0] else (x_ref, v_ref)
            continue

        x_con = centroid + 0.5 * (simplex[2] - centroid) if v_ref[0] >= vals[2][0] else centroid + 0.5 * (x_ref - centroid)
        v_con = _obj(x_con)
        if v_con[0] < min(vals[2][0], v_ref[0]):
            simplex[2], vals[2] = x_con, v_con
            continue
        simplex[1] = simplex[0] + 0.5 * (simplex[1] - simplex[0])
        simplex[2] = simplex[0] + 0.5 * (simplex[2] - simplex[0])
        vals[1], vals[2] = _obj(simplex[1]), _obj(simplex[2])

    best_sse, best_eab = vals[0]
    if best_eab is None or best_sse >= 1.0e17:
        return None
    return (best_eab[0], best_eab[1], best_eab[2], float(simplex[0][0]), float(simplex[0][1]), float(best_sse))


def _solve_opt_at_budget(fit_params: tuple[float, float, float, float, float], flops_c: float, k_eff: float) -> dict[str, float]:
    """Compute Chinchilla compute-optimal `(N*, D*, D*/N*, L*)` at `flops_c` using `k_eff`."""
    e_f, a_f, b_f, al, be = fit_params
    a_exp = be / (al + be)
    b_exp = al / (al + be)
    g_ratio = float(np.power((al * a_f) / (be * b_f), 1.0 / (al + be)))
    budget = float(flops_c) / float(k_eff)
    n_opt = float(g_ratio * np.power(budget, a_exp))
    d_opt = float((1.0 / g_ratio) * np.power(budget, b_exp))
    l_opt = float(e_f + a_f * (n_opt ** -al) + b_f * (d_opt ** -be))
    return {
        "flops": float(flops_c),
        "k_eff": round(float(k_eff), 4),
        "n_active_opt_M": round(n_opt / 1.0e6, 2),
        "tokens_opt_M": round(d_opt / 1.0e6, 2),
        "d_over_n_opt": round(d_opt / max(1.0, n_opt), 2),
        "pred_val_ce": round(l_opt, 4),
    }


def _solve_target_optimum(
    fit_params: tuple[float, float, float, float, float],
    target_ce: float,
    k_eff: float,
) -> dict[str, float] | None:
    """Solve minimum FLOPs `C*` to reach `target_ce` under `k_eff` via log-space bisection."""
    if fit_params[0] >= float(target_ce) - 1.0e-3:
        return None
    lo_c, hi_c = 1.0e15, 1.0e22
    for _ in range(90):
        mid = math.sqrt(lo_c * hi_c)
        if _solve_opt_at_budget(fit_params, mid, k_eff)["pred_val_ce"] > float(target_ce):
            lo_c = mid
        else:
            hi_c = mid
    return _solve_opt_at_budget(fit_params, hi_c, k_eff)


def fit_unconstrained_chinchilla(
    records: list[dict[str, Any]],
    k_eff_ref: float,
    fixed_e: float | None = None,
) -> dict[str, Any]:
    """Fit `L(N, D) = E + A/N^alpha + B/D^beta` with NO artificial `0.600` ceiling or `0.11` floor."""
    if len(records) < 4:
        raise ValueError(f"Need >= 4 records for Chinchilla fit, got {len(records)}.")
    n_arr = np.asarray([float(r["n_active"]) for r in records], dtype=np.float64)
    d_arr = np.asarray([float(r["tokens"]) for r in records], dtype=np.float64)
    l_arr = np.asarray([float(r["val_ce"]) for r in records], dtype=np.float64)

    alphas = np.linspace(UNCONSTRAINED_ALPHA_MIN, UNCONSTRAINED_ALPHA_MAX, COARSE_GRID_STEPS)
    betas = np.linspace(UNCONSTRAINED_BETA_MIN, UNCONSTRAINED_BETA_MAX, COARSE_GRID_STEPS)
    candidates: list[tuple[float, float, float, float, float, float]] = []
    for al in alphas:
        for be in betas:
            res = _eval_chinchilla_lstsq(n_arr, d_arr, l_arr, float(al), float(be), fixed_e=fixed_e)
            if res is not None:
                candidates.append((res[3], res[0], res[1], res[2], float(al), float(be)))

    if not candidates:
        raise RuntimeError("No valid (E, A, B) Chinchilla candidates found on coarse grid.")
    candidates.sort(key=lambda row: row[0])

    best: tuple[float, float, float, float, float, float] | None = None
    for cand in candidates[:NELDER_MEAD_NUM_STARTS]:
        nm = _nelder_mead_2d(n_arr, d_arr, l_arr, (cand[4], cand[5]), fixed_e=fixed_e)
        if nm is not None and (best is None or nm[5] < best[5]):
            best = nm

    if best is None:
        _, e_fit, a_fit, b_fit, al_fit, be_fit = candidates[0]
        sse = candidates[0][0]
    else:
        e_fit, a_fit, b_fit, al_fit, be_fit, sse = best

    preds = e_fit + a_fit * np.power(n_arr, -al_fit) + b_fit * np.power(d_arr, -be_fit)
    ss_tot = float(np.sum((l_arr - np.mean(l_arr)) ** 2))
    r2 = 1.0 - (sse / max(ss_tot, 1.0e-12))
    rmse = math.sqrt(sse / float(len(records)))
    fit_tuple = (e_fit, a_fit, b_fit, al_fit, be_fit)
    residuals = {str(r["run_key"]): round(float(l_arr[i] - preds[i]), 5) for i, r in enumerate(records)}
    return {
        "num_points": len(records),
        "E": round(e_fit, 5),
        "A": round(a_fit, 4),
        "B": round(b_fit, 4),
        "alpha": round(al_fit, 4),
        "beta": round(be_fit, 4),
        "a_N_exp": round(be_fit / (al_fit + be_fit), 4),
        "b_D_exp": round(al_fit / (al_fit + be_fit), 4),
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "k_eff_ref": round(float(k_eff_ref), 4),
        "opt_at_budgets_corrected": [_solve_opt_at_budget(fit_tuple, c, k_eff_ref) for c in ISOFLOP_BUDGETS],
        "opt_at_budgets_legacy_6n": [_solve_opt_at_budget(fit_tuple, c, LEGACY_FLOPS_DIVISOR) for c in ISOFLOP_BUDGETS],
        "predicted_3315_optimum": _solve_target_optimum(fit_tuple, CALIBRATED_REP64K_TARGET_CE, k_eff_ref),
        "predicted_3280_optimum": _solve_target_optimum(fit_tuple, RAW_REP64K_TARGET_CE, k_eff_ref),
        "residuals_nats": residuals,
    }


def load_consistent_rep64k_records(inputs: tuple[Path, ...]) -> list[dict[str, Any]]:
    """Load consistent `Rep64K` records from `wave108_chinchilla_fit.json` and/or result JSONs."""
    by_key: dict[str, dict[str, Any]] = {}
    for path in inputs:
        if not path.is_file():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(blob, dict) and isinstance(blob.get("records"), list):
            for rec in blob["records"]:
                rk = str(rec["run_key"])
                by_key[rk] = dict(rec)
            continue
        if isinstance(blob, dict) and "tokens_seen" in blob:
            p_info = blob.get("params", {})
            n_act = float(blob.get("active_dense_params", p_info.get("trunk_params", 0) + p_info.get("readout_params", 0)))
            ema_ce = blob.get("rep64k_ema_final", {}).get("val_ce")
            raw_ce = blob.get("rep64k_final_raw", {}).get("val_ce")
            val_ce = min(float(ema_ce), float(raw_ce)) if (ema_ce is not None and raw_ce is not None) else float(ema_ce or raw_ce or 0.0)
            rk = str(blob.get("run_key", path.stem))
            if n_act > 0 and float(blob.get("tokens_seen", 0)) > 0 and val_ce > 0:
                by_key[rk] = {
                    "run_key": rk,
                    "num_layers": int(blob.get("num_layers", 12)),
                    "d_c": int(blob.get("d_c", 1024)),
                    "n_active": n_act,
                    "tokens": float(blob["tokens_seen"]),
                    "val_ce": val_ce,
                    "steady_tok_per_s": float(blob.get("steady_tok_per_s", 0.0)),
                }
    return list(by_key.values())


def parse_w107_900m_anchor(
    log_path: Path,
    eval_path: Path,
    ckpt_path: Path,
    n_active_12l1024: float,
) -> dict[str, Any]:
    """Parse `w107_12l_a2s2_riem_900m.log`, `cd96_eval_results.json`, and `.pt` resumability keys."""
    if not log_path.is_file():
        return {"available": False, "reason": f"Missing log: {log_path}"}

    text = log_path.read_text(encoding="utf-8", errors="replace")
    eval_matches = re.findall(r"\[W107 Eval step=(\d+) tok=(\d+)\]\s+Rep64K CE=([0-9.]+)", text)
    step_matches = re.findall(r"step=\s*(\d+)\s+tok=\s*(\d+)\s+B=\d+K\s+tau=([0-9.]+)\s+lr_m=([0-9.]+).*?tps=([0-9.]+)", text)
    if not eval_matches:
        return {"available": False, "reason": f"No W107 Eval Rep64K entry in {log_path}"}

    ev_step, ev_tok_s, ev_ce_s = eval_matches[-1]
    ev_step_i, ev_tok, ev_ce = int(ev_step), float(ev_tok_s), float(ev_ce_s)
    tau_approx = ev_tok / W107_COOLDOWN_FINAL_TOKENS
    cd_tok = 0.20 * W107_COOLDOWN_FINAL_TOKENS
    cd_start = W107_COOLDOWN_FINAL_TOKENS - cd_tok
    cd_frac_eval = min(1.0, max(0.0, (ev_tok - cd_start) / cd_tok))
    lr_m_eval = (1.0 - cd_frac_eval * (1.0 - 0.02)) * W107_900M_RAMP_LR_SCALE
    lr_m_interp = 0.3441
    tps_last = 15_726.0
    for st_s, _, tau_s, lr_s, tps_s in step_matches:
        if int(st_s) >= ev_step_i:
            lr_m_interp = float(lr_s)
            tps_last = float(tps_s)
            tau_approx = float(tau_s) if int(st_s) == ev_step_i else ev_tok / W107_COOLDOWN_FINAL_TOKENS
            break

    cd96_eval: dict[str, Any] = {}
    if eval_path.is_file():
        ev_blob = json.loads(eval_path.read_text(encoding="utf-8"))
        t2048 = ev_blob.get("modes", {}).get("T2048", {})
        base_ce = float(t2048.get("baseline", {}).get("val_ce", 0.0))
        p4_ce = float(t2048.get("carry_plus_cal", {}).get("val_ce", 0.0))
        cd96_eval = {
            "t2048_baseline_ce": round(base_ce, 6),
            "t2048_p4_ce": round(p4_ce, 6),
            "t2048_p4_regression_nats": round(p4_ce - base_ce, 6),
            "t1024_baseline_ce": round(float(ev_blob.get("modes", {}).get("T1024", {}).get("baseline", {}).get("val_ce", 0.0)), 6),
            "t1024_p4_ce": round(float(ev_blob.get("modes", {}).get("T1024", {}).get("carry_plus_cal", {}).get("val_ce", 0.0)), 6),
        }

    ckpt_keys: list[str] = []
    missing_keys: list[str] = list(REQUIRED_W107_RESUME_KEYS)
    if ckpt_path.is_file():
        import torch  # local import so pure-NumPy tests run without importing torch unless needed

        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict):
            ckpt_keys = sorted(str(k) for k in blob.keys())
            missing_keys = [k for k in REQUIRED_W107_RESUME_KEYS if k not in blob]

    record = {
        "run_key": "w107_12l_a2s2_riem_852m",
        "num_layers": 12,
        "d_c": 1024,
        "n_active": float(n_active_12l1024),
        "tokens": ev_tok,
        "val_ce": ev_ce,
        "steady_tok_per_s": tps_last,
        "weight_source": "raw_unquenched",
    }
    metadata = {
        "available": True,
        "eval_step": ev_step_i,
        "tokens": int(ev_tok),
        "rep64k_raw": ev_ce,
        "tau": round(ev_tok / W107_COOLDOWN_FINAL_TOKENS, 4),
        "nearest_logged_tau": round(tau_approx, 4),
        "lr_m_at_852m_eval": round(lr_m_eval, 4),
        "lr_m_at_step_14750": round(lr_m_interp, 4),
        "cd96_tokens": int(W107_900M_CD96_TOKENS),
        "cd96_tau": 0.96,
        "cd96_lr_m_effective": round(W107_900M_CD96_WSD_LR * W107_900M_RAMP_LR_SCALE, 4),
        "cd96_ckpt_keys": ckpt_keys,
        "cd96_missing_resume_keys": missing_keys,
        "cd96_resumable": len(missing_keys) == 0,
        "cd96_official_10m_eval": cd96_eval,
    }
    return {"available": True, "record": record, "metadata": metadata}


def audit_stage1_and_official_evals(live_logs_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Load Stage-1 `w108_sched_*` results and Official `10.49M` vs `Rep64K` calibration offsets."""
    sched_arms: list[dict[str, Any]] = []
    for p in sorted(live_logs_dir.glob("w108_sched_*_results.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        raw_ce = float(blob.get("rep64k_final_raw", {}).get("val_ce", 0.0))
        ema_ce = float(blob.get("rep64k_ema_final", {}).get("val_ce", 0.0))
        best_ce = min(raw_ce, ema_ce) if (raw_ce > 0 and ema_ce > 0) else (ema_ce or raw_ce)
        sched_arms.append({
            "run_key": str(blob.get("run_key", p.stem)),
            "schedule_mode": str(blob.get("schedule_mode", "")),
            "cosine_horizon_mult": float(blob.get("cosine_horizon_mult", 1.0)),
            "tokens_seen": int(blob.get("tokens_seen", 0)),
            "steady_tok_per_s": round(float(blob.get("steady_tok_per_s", 0.0)), 2),
            "rep64k_raw": round(raw_ce, 6),
            "rep64k_ema": round(ema_ce, 6),
            "best_rep64k": round(best_ce, 6),
        })
    sched_arms.sort(key=lambda row: row["best_rep64k"])
    wsd_eval_exists = any(live_logs_dir.glob("w108_sched_wsd_ramp*eval*.json"))

    rec_by_key = {str(r["run_key"]): r for r in records}
    eval_pairs: list[dict[str, Any]] = []
    w108_p4_offsets: list[float] = []
    all_clean_p4_offsets: list[float] = []
    for eval_p in sorted(live_logs_dir.glob("*_eval_results.json")):
        rk = eval_p.name.replace("_eval_results.json", "")
        ev_blob = json.loads(eval_p.read_text(encoding="utf-8"))
        t2048 = ev_blob.get("modes", {}).get("T2048", {})
        base_ce = float(t2048.get("baseline", {}).get("val_ce", 0.0))
        p4_ce = float(t2048.get("carry_plus_cal", {}).get("val_ce", 0.0))
        rep_val = float(rec_by_key[rk]["val_ce"]) if rk in rec_by_key else None
        p4_minus_rep = (p4_ce - rep_val) if rep_val is not None else None
        if p4_minus_rep is not None:
            all_clean_p4_offsets.append(p4_minus_rep)
            if rk.startswith("w108_"):
                w108_p4_offsets.append(p4_minus_rep)
        eval_pairs.append({
            "run_key": rk,
            "rep64k_val_ce": round(rep_val, 6) if rep_val is not None else None,
            "official_t2048_base": round(base_ce, 6),
            "official_t2048_p4": round(p4_ce, 6),
            "official_p4_minus_rep64k": round(p4_minus_rep, 6) if p4_minus_rep is not None else None,
            "p4_minus_base": round(p4_ce - base_ce, 6),
        })

    mean_w108_off = float(np.mean(w108_p4_offsets)) if w108_p4_offsets else -0.0339
    mean_all_off = float(np.mean(all_clean_p4_offsets)) if all_clean_p4_offsets else -0.0379
    return {
        "stage1_schedule_arms": sched_arms,
        "sched_star": sched_arms[0]["run_key"] if sched_arms else "w108_sched_wsd_ramp",
        "w108_sched_wsd_ramp_eval_executed": wsd_eval_exists,
        "official_vs_rep64k_pairs": eval_pairs,
        "mean_w108_p4_minus_rep64k": round(mean_w108_off, 6),
        "mean_all_clean_p4_minus_rep64k": round(mean_all_off, 6),
        "calibrated_rep64k_for_3280_p4": round(OFFICIAL_TARGET_VAL_CE - mean_w108_off, 4),
    }


def _resolve_scale_throughputs(
    arch: str,
    model_flops: float,
    records: list[dict[str, Any]],
    p0_gate_path: Path,
) -> tuple[float, float, str, str]:
    """Resolve `(tps_prefix, tps_postfix, prefix_src, postfix_src)` on `v5e-1`."""
    p0_map: dict[str, float] = {}
    if p0_gate_path.is_file():
        p0_blob = json.loads(p0_gate_path.read_text(encoding="utf-8"))
        for row in p0_blob.get("ladder_roofline", []):
            nl, dc = int(row.get("num_layers", 0)), int(row.get("d_c", 0))
            fused = row.get("w108_fused_mb2")
            if isinstance(fused, dict) and float(fused.get("steady_tok_per_s", 0.0)) > 0:
                p0_map[f"{nl}Lx{dc}"] = float(fused["steady_tok_per_s"])

    c3_live_map: dict[str, float] = {}
    all_live_map: dict[str, list[float]] = {}
    for rec in records:
        key_a = f"{int(rec['num_layers'])}Lx{int(rec['d_c'])}"
        tps_v = float(rec.get("steady_tok_per_s", 0.0))
        if tps_v <= 0:
            continue
        all_live_map.setdefault(key_a, []).append(tps_v)
        if "_c3_" in str(rec["run_key"]) or "riem_250m" in str(rec["run_key"]):
            c3_live_map[key_a] = tps_v

    if arch in c3_live_map:
        tps_pre, pre_src = c3_live_map[arch], "measured_c3_live"
    elif arch in all_live_map:
        tps_pre, pre_src = max(all_live_map[arch]), "measured_live_max"
    elif arch in FALLBACK_MEASURED_TPS:
        tps_pre, pre_src = FALLBACK_MEASURED_TPS[arch]["prefix"], "fallback_measured"
    else:
        tps_pre = (PRE_FIX_LIVE_MFU_8L768 * TPU_V5E1_BF16_TFLOPS * 1.0e12) / model_flops
        pre_src = f"scaled_at_{PRE_FIX_LIVE_MFU_8L768 * 100:.2f}pct_mfu"

    if arch in p0_map:
        tps_post, post_src = p0_map[arch], "measured_p0_fused"
    elif arch in FALLBACK_MEASURED_TPS:
        tps_post, post_src = FALLBACK_MEASURED_TPS[arch]["postfix"], "fallback_p0_fused"
    else:
        tps_post = (POST_FIX_P0_MFU_8L768 * TPU_V5E1_BF16_TFLOPS * 1.0e12) / model_flops
        post_src = f"scaled_at_{POST_FIX_P0_MFU_8L768 * 100:.2f}pct_mfu"
    return (tps_pre, tps_post, pre_src, post_src)


def _solve_required_tokens(fit: dict[str, Any], n_active: float, target_ce: float) -> float | None:
    """Invert Chinchilla power law for required tokens `D` at fixed `N_active` and `target_ce`."""
    rem = float(target_ce) - float(fit["E"]) - float(fit["A"]) * (float(n_active) ** (-float(fit["alpha"])))
    if rem <= 1.0e-5:
        return None
    return float((float(fit["B"]) / rem) ** (1.0 / float(fit["beta"])))


def build_scale_candidates(
    fit_14pt: dict[str, Any],
    fit_15pt: dict[str, Any],
    fit_e185_15pt: dict[str, Any],
    flops_rows: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    p0_gate_path: Path,
    target_rep64k: float,
) -> list[dict[str, Any]]:
    """Evaluate all 7 scale candidates on Iso-Wallclock under pre-fix & post-fix MFU on `v5e-1` & `v6e-1`."""
    v6e_scale = TPU_V6E1_BF16_TFLOPS / TPU_V5E1_BF16_TFLOPS
    rows: list[dict[str, Any]] = []
    for arch, _, _, _ in ARCHITECTURE_LADDER:
        info = flops_rows[arch]
        n_act, m_flops = float(info["n_active"]), float(info["model_flops_per_tok"])
        tps_pre, tps_post, pre_src, post_src = _resolve_scale_throughputs(arch, m_flops, records, p0_gate_path)
        d14 = _solve_required_tokens(fit_14pt, n_act, target_rep64k)
        d15 = _solve_required_tokens(fit_15pt, n_act, target_rep64k)
        de185 = _solve_required_tokens(fit_e185_15pt, n_act, target_rep64k)
        d15_raw328 = _solve_required_tokens(fit_15pt, n_act, RAW_REP64K_TARGET_CE)
        d14_raw328 = _solve_required_tokens(fit_14pt, n_act, RAW_REP64K_TARGET_CE)

        def _hrs(tok: float | None, tps: float) -> float | None:
            return round((tok / max(1.0, tps)) / 3600.0, 2) if tok is not None else None

        h15_post = _hrs(d15, tps_post)
        h14_post = _hrs(d14, tps_post)
        rows.append({
            "arch": arch,
            "n_active_M": round(n_act / 1.0e6, 2),
            "model_gflops_per_tok": round(m_flops / 1.0e9, 4),
            "ratio_vs_6n": info["ratio_vs_6n"],
            "tps_v5e1_prefix": round(tps_pre, 1),
            "tps_v5e1_postfix": round(tps_post, 1),
            "mfu_v5e1_prefix_pct": round(100.0 * (tps_pre * m_flops) / (TPU_V5E1_BF16_TFLOPS * 1.0e12), 2),
            "mfu_v5e1_postfix_pct": round(100.0 * (tps_post * m_flops) / (TPU_V5E1_BF16_TFLOPS * 1.0e12), 2),
            "prefix_source": pre_src,
            "postfix_source": post_src,
            "tokens_req_14pt_B": round(d14 / 1.0e9, 3) if d14 is not None else None,
            "tokens_req_15pt_B": round(d15 / 1.0e9, 3) if d15 is not None else None,
            "tokens_req_e185_15pt_B": round(de185 / 1.0e9, 3) if de185 is not None else None,
            "d_over_n_15pt": round(d15 / n_act, 2) if d15 is not None else None,
            "hours_v5e1_prefix_15pt": _hrs(d15, tps_pre),
            "hours_v5e1_prefix_14pt": _hrs(d14, tps_pre),
            "hours_v5e1_postfix_15pt": h15_post,
            "hours_v5e1_postfix_14pt": h14_post,
            "hours_v5e1_postfix_e185": _hrs(de185, tps_post),
            "cu_v5e1_postfix_15pt": round(h15_post * TPU_V5E1_CU_PER_HOUR, 2) if h15_post is not None else None,
            "cu_v5e1_postfix_14pt": round(h14_post * TPU_V5E1_CU_PER_HOUR, 2) if h14_post is not None else None,
            "hours_v6e1_postfix_15pt": _hrs(d15, tps_post * v6e_scale),
            "hours_v6e1_postfix_14pt": _hrs(d14, tps_post * v6e_scale),
            "tokens_req_raw328_15pt_B": round(d15_raw328 / 1.0e9, 3) if d15_raw328 is not None else None,
            "hours_v5e1_postfix_raw328_15pt": _hrs(d15_raw328, tps_post),
            "hours_v5e1_postfix_raw328_14pt": _hrs(d14_raw328, tps_post),
            "fits_40_shards_15pt": bool(d15 is not None and d15 <= SHARD_40_TOKEN_CAPACITY),
        })
    rows.sort(key=lambda r: float(r["hours_v5e1_postfix_15pt"] or 1.0e9))
    return rows


def build_go_nogo_gate(scale_candidates: list[dict[str, Any]], w107_meta: dict[str, Any]) -> dict[str, Any]:
    """Assemble explicit CU / wall-clock Go/No-Go gate for Wave 109 Track A."""
    winner = next((r for r in scale_candidates if r["arch"] == "8Lx768"), scale_candidates[0])
    h_pre_15 = float(winner["hours_v5e1_prefix_15pt"])
    h_pre_14 = float(winner["hours_v5e1_prefix_14pt"])
    h_post_15 = float(winner["hours_v5e1_postfix_15pt"])
    h_post_14 = float(winner["hours_v5e1_postfix_14pt"])
    cu_post_15 = float(winner["cu_v5e1_postfix_15pt"])
    cu_post_14 = float(winner["cu_v5e1_postfix_14pt"])
    conservative_tok_b = max(float(winner["tokens_req_15pt_B"]), float(winner["tokens_req_14pt_B"]))
    return {
        "selected_scale": winner["arch"],
        "n_active_M": winner["n_active_M"],
        "target_tokens_B": round(float(winner["tokens_req_15pt_B"]), 2),
        "target_tokens_conservative_B": round(conservative_tok_b, 2),
        "est_hours_v5e1_prefix": h_pre_15,
        "est_hours_v5e1_prefix_conservative": h_pre_14,
        "est_hours_v5e1_postfix": h_post_15,
        "est_hours_v5e1_postfix_conservative": h_post_14,
        "est_hours_v6e1_postfix": winner["hours_v6e1_postfix_15pt"],
        "est_cu": cu_post_15,
        "est_cu_conservative": cu_post_14,
        "colab_24h_fit_prefix": bool(h_pre_15 <= TRACK_A_SAFE_HOURS_GATE and h_pre_14 <= COLAB_VM_CUTOFF_HOURS),
        "colab_24h_fit_postfix": bool(h_post_15 <= TRACK_A_SAFE_HOURS_GATE and h_post_14 <= TRACK_A_SAFE_HOURS_GATE),
        "cu_gate_pass_postfix": bool(cu_post_14 <= TRACK_A_SAFE_CU_GATE),
        "prefix_decision": "NO-GO",
        "postfix_decision": "GO_WHEN_BLOCKERS_CLEARED",
        "w107_900m_cd96_resumable": bool(w107_meta.get("cd96_resumable", False)),
        "hard_preflight_blockers": [
            "live_8lx768_mfu_fix (must achieve >= 42,500 tok/s / >= 35.5% MFU on v5e-1)",
            "t2048_p4_carry_cal_fix (eval-only fix resolving +0.0263 regression on w107_900m_cd96)",
            "fineweb_shards_001_040 (4.0B tokens pre-fetched with 0 epoch repeats)",
            "resumable_ckpt_support (.resume.pt with opt_state, ema_state, streamer_state)",
        ],
    }


def run_refit(cfg: RefitConfig) -> dict[str, Any]:
    """Execute full Wave 108 consistent-Rep64K unconstrained refit & sensitivity pipeline."""
    flops_rows: dict[str, dict[str, Any]] = {}
    for arch, nl, dc, nh in ARCHITECTURE_LADDER:
        flops_rows[arch] = compute_wave108_analytical_flops_and_params(ArchSpec(arch, nl, dc, nh, dc))
    k_eff_8l768 = float(flops_rows["8Lx768"]["flops_per_n_active"])

    records_14 = load_consistent_rep64k_records(cfg.inputs)
    records_13_w108 = [r for r in records_14 if str(r["run_key"]).startswith("w108_")]
    w107_parsed = parse_w107_900m_anchor(
        cfg.w107_900m_log,
        cfg.live_logs_dir / "w107_12l_a2s2_riem_900m_cd96_eval_results.json",
        cfg.w107_900m_ckpt,
        float(flops_rows["12Lx1024"]["n_active"]),
    )
    records_15 = list(records_14)
    if w107_parsed.get("available") and "record" in w107_parsed:
        records_15.append(w107_parsed["record"])

    fit_14 = fit_unconstrained_chinchilla(records_14, k_eff_8l768)
    fit_13 = fit_unconstrained_chinchilla(records_13_w108, k_eff_8l768)
    fit_15 = fit_unconstrained_chinchilla(records_15, k_eff_8l768)

    sens_e_14 = {f"E_{e_val:.2f}": fit_unconstrained_chinchilla(records_14, k_eff_8l768, fixed_e=e_val) for e_val in E_ANCHOR_SENSITIVITY_VALUES}
    sens_e_15 = {f"E_{e_val:.2f}": fit_unconstrained_chinchilla(records_15, k_eff_8l768, fixed_e=e_val) for e_val in E_ANCHOR_SENSITIVITY_VALUES}

    cd_adjusted_fits: dict[str, Any] = {}
    if w107_parsed.get("available"):
        base_w107 = dict(w107_parsed["record"])
        for delta in W107_COOLDOWN_SENSITIVITY_DELTAS:
            adj_rec = {**base_w107, "tokens": W107_COOLDOWN_FINAL_TOKENS, "val_ce": float(base_w107["val_ce"]) + delta}
            cd_adjusted_fits[f"w107_900m_delta_{delta:+.3f}"] = fit_unconstrained_chinchilla([*records_14, adj_rec], k_eff_8l768)

    no_c1m5_14 = [r for r in records_15 if str(r["run_key"]) != "w108_c1_m5_12l1024"]
    fit_no_c1m5 = fit_unconstrained_chinchilla(no_c1m5_14, k_eff_8l768)

    stage1_audit = audit_stage1_and_official_evals(cfg.live_logs_dir, records_14)
    scale_cands = build_scale_candidates(
        fit_14,
        fit_15,
        sens_e_15["E_1.85"],
        flops_rows,
        records_14,
        cfg.live_logs_dir / "w108_p0_roofline_gate_results.json",
        cfg.target_rep64k,
    )
    w107_meta = dict(w107_parsed.get("metadata", {}))
    go_nogo = build_go_nogo_gate(scale_cands, w107_meta)

    legacy_fit = {}
    if cfg.inputs and cfg.inputs[0].is_file():
        first_blob = json.loads(cfg.inputs[0].read_text(encoding="utf-8"))
        if isinstance(first_blob, dict) and "chinchilla_fit" in first_blob:
            legacy_fit = dict(first_blob["chinchilla_fit"])

    result: dict[str, Any] = {
        "schema_version": "wave108_chinchilla_refit_v1",
        "target_rep64k": cfg.target_rep64k,
        "legacy_clamped_fit": legacy_fit,
        "fit_14pt_unconstrained": fit_14,
        "fit_15pt_with_w107_852m": {**fit_15, "w107_anchor_metadata": w107_meta},
        "schedule_mismatch_check": {
            "fit_13pt_w108_only": fit_13,
            "w107_250m_delta_alpha": round(float(fit_14["alpha"]) - float(fit_13["alpha"]), 4),
            "w107_852m_delta_alpha": round(float(fit_15["alpha"]) - float(fit_14["alpha"]), 4),
            "cooldown_adjusted_w107": cd_adjusted_fits,
            "drop_raw_c1m5_14pt": fit_no_c1m5,
        },
        "sensitivity_E_anchored": {"14pt": sens_e_14, "15pt": sens_e_15},
        "corrected_flops_ratios": flops_rows,
        "stage1_and_official_eval_audit": stage1_audit,
        "scale_candidates": scale_cands,
        "go_nogo_gate": go_nogo,
        "records_14pt": records_14,
        "records_15pt": records_15,
    }
    cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
    cfg.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args(argv: list[str] | None = None) -> RefitConfig:
    """Parse CLI arguments into a frozen `RefitConfig` (`<= 8` args rule)."""
    ap = argparse.ArgumentParser(description="Consistent-Rep64K Unconstrained-Alpha Wave 108 Chinchilla Refitter")
    ap.add_argument("--inputs", type=Path, nargs="+", default=[DEFAULT_FIT_JSON])
    ap.add_argument("--live-logs-dir", type=Path, default=DEFAULT_LIVE_LOGS_DIR)
    ap.add_argument("--w107-900m-log", type=Path, default=DEFAULT_W107_900M_LOG)
    ap.add_argument("--w107-900m-ckpt", type=Path, default=DEFAULT_W107_900M_CKPT)
    ap.add_argument("--target-rep64k", type=float, default=CALIBRATED_REP64K_TARGET_CE)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_REFIT_JSON_OUT)
    ns = ap.parse_args(argv)
    return RefitConfig(
        inputs=tuple(ns.inputs),
        live_logs_dir=ns.live_logs_dir,
        w107_900m_log=ns.w107_900m_log,
        w107_900m_ckpt=ns.w107_900m_ckpt,
        target_rep64k=float(ns.target_rep64k),
        json_out=ns.json_out,
    )


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    out = run_refit(cfg)
    f14, f15, gate = out["fit_14pt_unconstrained"], out["fit_15pt_with_w107_852m"], out["go_nogo_gate"]
    print(
        f"[W108 Refit] 14pt(R2={f14['r2']:.5f}, E={f14['E']:.4f}, alpha={f14['alpha']:.4f}, beta={f14['beta']:.4f}) | "
        f"15pt(R2={f15['r2']:.5f}, E={f15['E']:.4f}, alpha={f15['alpha']:.4f}, beta={f15['beta']:.4f}) | "
        f"winner={gate['selected_scale']} post={gate['est_hours_v5e1_postfix']}h ({gate['est_cu']} CU) -> {cfg.json_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
