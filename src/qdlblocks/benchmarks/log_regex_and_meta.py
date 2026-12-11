"""Regex patterns and JSON metadata extraction helpers for ``qdlblocks.benchmarks.log_parser``.

Split out during Milestone M3 Iteration-2 remediation and extended in Milestone M2
(WebUI Dashboard Visibility Fix for Waves > 105) so ``log_parser.py`` stays well under
the strict ``1,000`` SLOC soft ceiling (``docs/SCRIPT_BEST_PRACTICES.md``).

Handles both legacy Wave 1–103 result payloads and Wave 104–108 JAX/Pallas TPU schemas:
- Dict-typed ``params`` (``{"total_params": ..., "trunk_params": ..., "readout_params": ...}``).
- ``active_dense_params``, ``steady_tok_per_s``, ``d_c``, ``n_heads``, ``schedule_mode``, ``tokens_seen``.
- ``eval_history``, ``rep64k_step0``, ``rep64k_final_raw``, ``rep64k_ema_final``, ``iso_raw_final``, ``iso_ema_final``.
- ``*_eval_results.json`` (``modes.T2048`` / ``modes.T1024``) and Phase-0 gate JSONs (``gate_passed``, ``best_safe_remat``, ``sweep``).
- Stdout-style TPU logs (``step=... tok=... loss=... tps=...`` and ``[W10x Eval ...]``) + ``[W10x DONE]`` markers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from qdlblocks.benchmarks.db_unified import canonical_repo_name, normalize_accuracy_pct

SECONDS_PER_MINUTE: float = 60.0
DEFAULT_STDOUT_SEQ_LEN: int = 2048
FALLBACK_EVAL_CE_IF_UNSET: float = 0.0
DEFAULT_PLACEHOLDER_PARAMS_M: float = 70.68
DEFAULT_PLACEHOLDER_EMBED_DIM: int = 1024

# Legacy & canonical step/eval log line matchers (QuantumDLBlocks training logs)
STEP_RE = re.compile(
    r"Step\s+(\d+)/(\d+)\s+\(Epoch\s+([\d.]+)\s+\|\s+([\d.]+)M tok\)\s+\|\s+Train CE:\s+([\d.]+)\s+\|\s+Speed:\s+([\d,]+)\s+tok/s"
)
EVAL_RE = re.compile(
    r"\[Epoch\s+([\d.]+)\s+\|\s+Step\s+(\d+)\s+\|\s+([\d.]+)M tok(?:\s+\|\s+T=(\d+))?\].*?Val CE:\s+([\d.]+)\s+\|\s+Val PPL:\s+([\d.]+)\s+\|\s+Top-1:\s+([\d.]+)%\s+\|\s+Top-5:\s+([\d.]+)%\s+\|\s+MedRank:\s+(\d+)\s+\|\s+IsoErr:\s+([\d.]+)"
    r"(?:\s+\|\s+S\(rho_A\):\s+([\d.]+)(?:\s+nats)?\s+\|\s+gamma_h:\s+([\d.]+)\s+\|\s+beta:\s+([\d.]+))?"
)

# Standardized quantum_dl_modular & StandardizedExperimentLogger line matchers
MODULAR_STEP_RE = re.compile(
    r"\[STEP\s+(\d+)\s+\|\s+([\d.]+)M\s+tok\s+\|\s+([\d.]+)m\]\s+train_ce=([\d.]+)\s+tok/s=([\d,.]+)"
)
MODULAR_EVAL_RE = re.compile(
    r"\[EVAL\s+\d+\s+\|\s+step\s+(\d+)\s+\|\s+([\d.]+)M\s+tok\s+\|\s+scope:\s+([^\]]+)\]\s+"
    r"hot=([\d.]+)\s+fast_ema=([\d.]+)\s+slow_ema=([\d.]+)\s+effective=([\d.]+)\s+\(([^)]+)\)\s+"
    r"thermal_gap=([+-]?[\d.]+)\s+top1=([\d.]+)%"
)

# Wave 104–108 TPU stdout-style step/eval & DONE tail matchers
STDOUT_STEP_RE = re.compile(
    r"step=\s*(\d+)\s+tok=\s*(\d+)\b.*?loss=([\d.]+).*?tps=([\d,]+)"
)
STDOUT_EVAL_RE = re.compile(
    r"\[W\d+\s+Eval\s+step=(\d+)\s+tok=(\d+)\]\s+Rep64K\s+CE=([\d.]+)\s+PPL=([\d.]+)\s+iso=([\d.]+)"
)
DONE_TAIL_RE = re.compile(
    r"(?:\bCOMPLETED\b|\[W\d+(?:-P\d+|\s+EVAL|\s+P\d+)?\s+DONE\])"
)

ARCH_SEED_RE = re.compile(r"d_seed=(\d+)")
ARCH_EMBED_RE = re.compile(r"\bd=(\d+)")
ARCH_LAYERS_RE = re.compile(r"\bL=(\d+)")
ARCH_READOUT_MODE_RE = re.compile(r"Readout=([a-zA-Z0-9_]+)")
ARCH_DFF_RE = re.compile(r"d_ff=([^,\)]+(?:\([^\)]+\))?)")
ARCH_ADAPTER_RE = re.compile(r"SeedAdapter=([a-zA-Z0-9_]+)")
ARCH_MTP_RE = re.compile(r"MTP=(\d+)")
ARCH_KRAUS_RE = re.compile(r"KrausBeams=(\d+)")
ARCH_OPT_RE = re.compile(r"Opt=([a-zA-Z0-9_]+)")
ARCH_PARAMS_RE = re.compile(r"Params:\s*([\d,]+)")
SCHED_RE = re.compile(r"Schedule\s*\(([A-Z0-9_+-]+)\)")
SCHED_TOTAL_RE = re.compile(r"=\s*([\d,]+)\s*steps\s*\(([\d,]+)\s*total tokens\)")
TASK_DOMAIN_LINE_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?task[_\s]+domain\s*[:=]\s*([^\n\r|]+)")
TASK_DOMAIN_INLINE_RE = re.compile(r"(?i)\btask_domain\s*[:=]\s*([a-zA-Z0-9_-]+)")
HYPOTHESIS_LINE_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?hypothesis(?:[_\s]+intent)?\s*[:=]\s*([^\n\r]+)")
HYPOTHESIS_INLINE_RE = re.compile(r"(?i)\bhypothesis_intent\s*[:=]\s*([^\n\r|]+)")
REPO_LINE_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?repo\s*[:=]\s*([a-zA-Z0-9_.-]+)")
EXPERIMENT_INTENT_JSON_RE = re.compile(r"\[EXPERIMENT_INTENT\]\s*(\{[^\n\r]*\})")
ARCH_SUMMARY_PARAMS_RE = re.compile(
    r"Architecture:\s*[^\n\r]*?\bparams=([\d.]+)M(?:,\s*active_dense=([\d.]+)M)?(?:,\s*L=(\d+))?(?:,\s*d=(\d+))?"
)
TARGET_HORIZON_RE = re.compile(
    r"Target\s+Horizon:\s*([\d,]+)\s*steps\s*\|\s*([\d.]+)M\s*tokens\s*\|\s*B=(\d+)\s*\|\s*T=(\d+)(?:\s*\|\s*sched=([a-zA-Z0-9_+-]+))?"
)
CHECKPOINT_CLI_RE = re.compile(r"--checkpoint(?:=|\s+)([^\s\"']+)")
EVAL_KEY_RE = re.compile(r"_(?:cd\d+_)?eval(?:_raw)?$", re.IGNORECASE)
CKPT_SUFFIX_RE = re.compile(r"(?:_ema_final|_ema|_final|_soup\d+|_cd\d+)$", re.IGNORECASE)
CKPT_STAGE_SUFFIX_RE = re.compile(r"(?:_direct|_wsd|_ramp)$", re.IGNORECASE)


def _safe_finite_float(val: Any) -> float | None:
    """Convert `val` to a finite float or return `None`."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_pos_int(val: Any) -> int | None:
    """Convert `val` to a finite positive int or return `None`."""
    fval = _safe_finite_float(val)
    if fval is None or fval <= 0.0:
        return None
    return int(round(fval))


def is_json_result_completed(results_json: dict[str, Any] | None) -> bool:
    """Return True if a Wave 1–108 results/eval/gate JSON payload represents a completed run."""
    if not isinstance(results_json, dict) or not results_json:
        return False
    if "completed" in results_json:
        return bool(results_json["completed"])
    if results_json.get("final_val_ce") is not None or results_json.get("best_val_ce") is not None:
        return True
    for rk in ("rep64k_ema_final", "rep64k_final_raw"):
        sub = results_json.get(rk)
        if isinstance(sub, dict) and _safe_finite_float(sub.get("val_ce")) is not None:
            return True
    if isinstance(results_json.get("modes"), dict) and bool(results_json["modes"]):
        return True
    if results_json.get("gate_passed") is not None or results_json.get("best_safe_remat") is not None:
        return True
    if isinstance(results_json.get("sweep"), list) and len(results_json["sweep"]) > 0:
        return True
    return False


def extract_params_m_from_payload(payload: dict[str, Any] | None) -> float | None:
    """Extract parameter count in millions from scalar `params_M`/`params`/`total_params` or dict `params`."""
    if not isinstance(payload, dict):
        return None
    pm = _safe_finite_float(payload.get("params_M"))
    if pm is not None and pm > 0.0:
        return pm
    raw_p = payload.get("params")
    if isinstance(raw_p, dict):
        tot = _safe_finite_float(raw_p.get("total_params"))
        if tot is not None and tot > 0.0:
            return tot / 1e6
        part_sum = 0.0
        has_parts = False
        for pk in ("trunk_params", "readout_params", "ve_params", "readin_params"):
            pv = _safe_finite_float(raw_p.get(pk))
            if pv is not None and pv > 0.0:
                part_sum += pv
                has_parts = True
        if has_parts and part_sum > 0.0:
            return part_sum / 1e6
    else:
        p_num = _safe_finite_float(raw_p)
        if p_num is not None and p_num > 0.0:
            return p_num / 1e6
    tot_p = _safe_finite_float(payload.get("total_params"))
    if tot_p is not None and tot_p > 0.0:
        return tot_p / 1e6
    sweep = payload.get("sweep")
    if isinstance(sweep, list):
        for item in sweep:
            if isinstance(item, dict) and isinstance(item.get("params"), dict):
                tot = _safe_finite_float(item["params"].get("total_params"))
                if tot is not None and tot > 0.0:
                    return tot / 1e6
    ladder = payload.get("ladder_roofline")
    if isinstance(ladder, list):
        for row in ladder:
            if isinstance(row, dict) and isinstance(row.get("w108_fused_mb2"), dict):
                tot_m = _safe_finite_float(row["w108_fused_mb2"].get("total_params_M"))
                if tot_m is not None and tot_m > 0.0:
                    return tot_m
    return None


def extract_active_dense_m_from_payload(payload: dict[str, Any] | None) -> float | None:
    """Extract active dense GEMM parameters (M) from `active_dense_params(_M)` or dict `params`."""
    if not isinstance(payload, dict):
        return None
    explicit_m = _safe_finite_float(payload.get("active_dense_params_M"))
    if explicit_m is not None and explicit_m > 0.0:
        return explicit_m
    raw_ad = _safe_finite_float(payload.get("active_dense_params"))
    if raw_ad is not None and raw_ad > 0.0:
        return raw_ad / 1e6
    raw_p = payload.get("params")
    if isinstance(raw_p, dict):
        trunk = _safe_finite_float(raw_p.get("trunk_params"))
        readout = _safe_finite_float(raw_p.get("readout_params"))
        if trunk is not None and trunk > 0.0 and readout is not None and readout > 0.0:
            return (trunk + readout) / 1e6
    return None


def extract_eval_modes_summary(
    modes: dict[str, Any],
    repo: str = "QuantumDLBlocks",
) -> dict[str, Any] | None:
    """Extract official 10.49M Val CE, throughput, wall_min, and `run_evals`-safe items from `modes`."""
    if not isinstance(modes, dict) or not modes:
        return None
    seq_order = ["T2048", "T1024"] + [k for k in modes.keys() if k not in ("T2048", "T1024")]
    chosen_seq_key = ""
    chosen_mode_name = ""
    chosen_rec: dict[str, Any] | None = None
    tps_vals: list[float] = []
    wall_s_sum = 0.0
    synth_evals: list[dict[str, Any]] = []

    for skey in seq_order:
        sdict = modes.get(skey)
        if not isinstance(sdict, dict):
            continue
        m_seq = re.search(r"(\d+)", str(skey))
        seq_len_i = int(m_seq.group(1)) if m_seq else DEFAULT_STDOUT_SEQ_LEN
        mode_order = ["carry_plus_cal", "baseline"] + [
            k for k in sdict.keys() if k not in ("carry_plus_cal", "baseline")
        ]
        for mname in mode_order:
            rec = sdict.get(mname)
            if not isinstance(rec, dict):
                continue
            v_ce = _safe_finite_float(rec.get("val_ce"))
            if v_ce is None:
                continue
            v_ppl = _safe_finite_float(rec.get("val_ppl")) or round(math.exp(min(20.0, v_ce)), 2)
            tps_v = _safe_finite_float(rec.get("tok_per_s"))
            if tps_v is not None and tps_v > 0.0:
                tps_vals.append(tps_v)
            ws_v = _safe_finite_float(rec.get("wall_s"))
            if ws_v is not None and ws_v > 0.0:
                wall_s_sum += ws_v
            if chosen_rec is None:
                chosen_seq_key = str(skey)
                chosen_mode_name = str(mname)
                chosen_rec = rec
                ev_tok = _safe_finite_float(rec.get("eval_tokens")) or 10_485_760.0
                t1_pct = normalize_accuracy_pct(
                    rec.get("top1_acc_pct", rec.get("top1_acc", 0.0)),
                    repo=repo or "QuantumDLBlocks",
                )
                synth_evals.append(
                    {
                        "step": 1,
                        "epoch": 1.0,
                        "tokens_M": round(ev_tok / 1e6, 4),
                        "seq_len": seq_len_i,
                        "val_ce": round(v_ce, 4),
                        "val_ppl": round(v_ppl, 2),
                        "top1_acc": round(float(t1_pct or 0.0), 2),
                        "iso_err": 0.0,
                        "eval_scope": f"eval_{chosen_seq_key.lower()}_{chosen_mode_name}",
                    }
                )

    if chosen_rec is None:
        return None
    off_ce = float(chosen_rec["val_ce"])
    off_ppl = _safe_finite_float(chosen_rec.get("val_ppl")) or round(math.exp(min(20.0, off_ce)), 2)
    off_t1 = normalize_accuracy_pct(
        chosen_rec.get("top1_acc_pct", chosen_rec.get("top1_acc", 0.0)),
        repo=repo or "QuantumDLBlocks",
    )
    return {
        "official_ce": round(off_ce, 4),
        "official_ppl": round(off_ppl, 2),
        "official_top1": round(float(off_t1 or 0.0), 2),
        "best_ce": round(off_ce, 4),
        "tps": (sum(tps_vals) / len(tps_vals)) if tps_vals else None,
        "wall_min": (wall_s_sum / SECONDS_PER_MINUTE) if wall_s_sum > 0.0 else None,
        "seq_len": synth_evals[0]["seq_len"],
        "eval_items": synth_evals,
    }


def normalize_w104_plus_eval_history(
    results_json: dict[str, Any],
    repo: str = "QuantumDLBlocks",
) -> tuple[list[dict[str, Any]], float | None]:
    """Convert W104–W108 `eval_history` + `rep64k_*` dicts into normalized `eval_items` and `best_ce`."""
    items: list[dict[str, Any]] = []
    raw_hist = results_json.get("eval_history")
    if isinstance(raw_hist, list):
        for idx, row in enumerate(raw_hist):
            if not isinstance(row, dict):
                continue
            v_ce = _safe_finite_float(row.get("val_ce"))
            if v_ce is None:
                continue
            st = int(row.get("step") if row.get("step") is not None else idx)
            tok_m = _safe_finite_float(row.get("tokens_M"))
            if tok_m is None:
                tok_seen = _safe_finite_float(row.get("tokens_seen"))
                tok_m = (tok_seen / 1e6) if tok_seen is not None else 0.0
            v_ppl = _safe_finite_float(row.get("val_ppl")) or round(math.exp(min(20.0, v_ce)), 2)
            iso_v = _safe_finite_float(row.get("max_iso_err", row.get("iso_err"))) or 0.0
            t1 = normalize_accuracy_pct(row.get("top1_acc", 0.0), repo=repo or "QuantumDLBlocks") or 0.0
            items.append(
                {
                    "step": st,
                    "tokens_M": round(tok_m, 4),
                    "val_ce": round(v_ce, 4),
                    "val_ppl": round(v_ppl, 2),
                    "top1_acc": round(float(t1), 2),
                    "iso_err": round(iso_v, 6),
                }
            )

    step0 = results_json.get("rep64k_step0")
    if isinstance(step0, dict):
        ce0 = _safe_finite_float(step0.get("val_ce"))
        if ce0 is not None and not any(int(x.get("step", -1)) == 0 for x in items):
            ppl0 = _safe_finite_float(step0.get("val_ppl")) or round(math.exp(min(20.0, ce0)), 2)
            items.insert(
                0,
                {
                    "step": 0,
                    "tokens_M": 0.0,
                    "val_ce": round(ce0, 4),
                    "val_ppl": round(ppl0, 2),
                    "top1_acc": 0.0,
                    "iso_err": 0.0,
                },
            )

    raw_fin = results_json.get("rep64k_final_raw")
    ema_fin = results_json.get("rep64k_ema_final")
    raw_ce = _safe_finite_float(raw_fin.get("val_ce")) if isinstance(raw_fin, dict) else None
    ema_ce = _safe_finite_float(ema_fin.get("val_ce")) if isinstance(ema_fin, dict) else None
    term_ce = ema_ce if ema_ce is not None else raw_ce
    if term_ce is not None:
        term_ppl = (
            (_safe_finite_float(ema_fin.get("val_ppl")) if isinstance(ema_fin, dict) else None)
            or (_safe_finite_float(raw_fin.get("val_ppl")) if isinstance(raw_fin, dict) else None)
            or round(math.exp(min(20.0, term_ce)), 2)
        )
        term_step = int(results_json.get("steps") or (items[-1]["step"] if items else 1))
        tok_seen_fin = _safe_finite_float(results_json.get("tokens_seen"))
        term_tok_m = (
            round(tok_seen_fin / 1e6, 4)
            if tok_seen_fin is not None and tok_seen_fin > 0.0
            else (items[-1]["tokens_M"] if items else 0.0)
        )
        iso_ema = results_json.get("iso_ema_final")
        iso_raw = results_json.get("iso_raw_final")
        iso_fin = (
            (_safe_finite_float(iso_ema.get("max_iso_err")) if isinstance(iso_ema, dict) else None)
            or (_safe_finite_float(iso_raw.get("max_iso_err")) if isinstance(iso_raw, dict) else None)
            or (items[-1]["iso_err"] if items else 0.0)
        )
        term_item = {
            "step": term_step,
            "tokens_M": term_tok_m,
            "val_ce": round(term_ce, 4),
            "val_ppl": round(term_ppl, 2),
            "top1_acc": 0.0,
            "iso_err": round(float(iso_fin), 6),
            "hot_val_ce": round(raw_ce, 4) if raw_ce is not None else None,
            "slow_ema_val_ce": round(ema_ce, 4) if ema_ce is not None else None,
        }
        if items and int(items[-1]["step"]) == term_step and term_step > 0:
            items[-1] = {**items[-1], **term_item}
        else:
            items.append(term_item)

    pos_ces = [float(x["val_ce"]) for x in items if int(x.get("step") or 0) > 0 or float(x.get("tokens_M") or 0.0) > 0.0]
    best_ce = round(min(pos_ces), 4) if pos_ces else (round(term_ce, 4) if term_ce is not None else None)
    return items, best_ce


def parse_stdout_steps(
    log_text: str,
    peak_tflops: float,
    total_steps: int,
    analytical_flops_per_tok: float,
    hardware_flops_per_tok: float,
) -> list[dict[str, Any]]:
    """Fallback parser for TPU stdout-style `step=... tok=... loss=... tps=...` lines."""
    steps: list[dict[str, Any]] = []
    for m in STDOUT_STEP_RE.finditer(log_text or ""):
        tps = int(m.group(4).replace(",", ""))
        tok_m = int(m.group(2)) / 1e6
        analytical_tflops = (tps * analytical_flops_per_tok) / 1e12
        hw_tflops = (tps * hardware_flops_per_tok) / 1e12
        steps.append(
            {
                "step": int(m.group(1)),
                "total_steps": total_steps,
                "epoch": round(tok_m / 100.0, 4),
                "tokens_M": round(tok_m, 4),
                "elapsed_min": round((tok_m * 1e6) / max(1.0, tps) / SECONDS_PER_MINUTE, 3),
                "train_ce": float(m.group(3)),
                "tok_per_s": tps,
                "analytical_tflops": round(analytical_tflops, 2),
                "hw_tflops": round(hw_tflops, 2),
                "mfu_pct": round(100.0 * analytical_tflops / max(1.0, peak_tflops), 2),
                "hfu_pct": round(100.0 * hw_tflops / max(1.0, peak_tflops), 2),
            }
        )
    return steps


def parse_stdout_evals(
    log_text: str,
    extra_by_step: dict[int, dict[str, Any]],
    dict_seq_len: int | None,
    avg_tps: float,
) -> list[dict[str, Any]]:
    """Fallback parser for `[W10x Eval step=... tok=...] Rep64K CE=... PPL=... iso=...` lines."""
    evals: list[dict[str, Any]] = []
    for m in STDOUT_EVAL_RE.finditer(log_text or ""):
        st = int(m.group(1))
        tok_m = int(m.group(2)) / 1e6
        val_ce = float(m.group(3))
        val_ppl = float(m.group(4))
        iso = float(m.group(5))
        ext = extra_by_step.get(st, {})
        evals.append(
            {
                "epoch": round(tok_m / 100.0, 4),
                "step": st,
                "tokens_M": round(tok_m, 4),
                "elapsed_min": float(ext.get("elapsed_min", round((tok_m * 1e6) / max(1.0, avg_tps) / SECONDS_PER_MINUTE, 3))),
                "seq_len": int(ext.get("seq_len", dict_seq_len or DEFAULT_STDOUT_SEQ_LEN)),
                "val_ce": val_ce,
                "val_ppl": val_ppl,
                "top1_acc": float(ext.get("top1_acc", 0.0)),
                "top5_acc": float(ext.get("top5_acc", 0.0)),
                "top50_acc": 0.0,
                "med_rank": int(ext.get("med_rank", 18)),
                "iso_err": iso,
                "kraus_stiefel_err": float(ext.get("kraus_stiefel_err", iso)),
                "entanglement_nats": float(ext.get("entanglement_nats", 2.5)),
                "gamma_h": float(ext.get("gamma_h", 8.5)),
                "povm_beta": float(ext.get("povm_beta", 24.0)),
                "compute_tflops": float(ext.get("compute_tflops") or 0.0),
                "tau_progress": float(ext.get("tau_progress") or 0.0),
                "sharp_eff_rank": ext.get("sharp_eff_rank"),
                "diffuse_eff_rank": ext.get("diffuse_eff_rank"),
                "seed_eff_rank": ext.get("seed_eff_rank"),
            }
        )
    return evals


def _extract_w104_plus_fields(results_json: dict[str, Any], meta: dict[str, Any], repo: str) -> None:
    """Populate W104–W108 training, eval-modes, and P0-gate metadata fields into `meta`."""
    if meta["active_dense_m"] is None:
        ad_m = extract_active_dense_m_from_payload(results_json)
        if ad_m is not None:
            meta["active_dense_m"] = ad_m

    if meta["tps"] is None:
        st_tps = _safe_finite_float(results_json.get("steady_tok_per_s"))
        if st_tps is not None and st_tps > 0.0:
            meta["tps"] = st_tps

    if meta["embed_dim"] is None and _safe_finite_float(results_json.get("d_c")) is not None:
        meta["embed_dim"] = int(float(results_json["d_c"]))

    if meta["schedule"] is None and results_json.get("schedule_mode") is not None:
        meta["schedule"] = str(results_json["schedule_mode"])

    if meta["target_tok_m"] is None:
        tok_seen = _safe_finite_float(results_json.get("tokens_seen"))
        if tok_seen is not None and tok_seen > 0.0:
            meta["target_tok_m"] = tok_seen / 1e6

    if meta["stiefel_err"] is None:
        for iso_k in ("iso_ema_final", "iso_raw_final"):
            iso_obj = results_json.get(iso_k)
            if isinstance(iso_obj, dict):
                iso_val = _safe_finite_float(iso_obj.get("max_iso_err"))
                if iso_val is not None:
                    meta["stiefel_err"] = iso_val
                    break

    if not meta["eval_items"] and (
        isinstance(results_json.get("eval_history"), list)
        or isinstance(results_json.get("rep64k_ema_final"), dict)
        or isinstance(results_json.get("rep64k_final_raw"), dict)
    ):
        hist_items, hist_best_ce = normalize_w104_plus_eval_history(results_json, repo=repo)
        if hist_items:
            meta["eval_items"] = hist_items
        if meta["best_ce"] is None and hist_best_ce is not None:
            meta["best_ce"] = hist_best_ce
        raw_fin = results_json.get("rep64k_final_raw")
        ema_fin = results_json.get("rep64k_ema_final")
        if meta["hot_val_ce"] is None and isinstance(raw_fin, dict):
            meta["hot_val_ce"] = _safe_finite_float(raw_fin.get("val_ce"))
        if meta["slow_ema_val_ce"] is None and isinstance(ema_fin, dict):
            meta["slow_ema_val_ce"] = _safe_finite_float(ema_fin.get("val_ce"))

    modes = results_json.get("modes")
    if isinstance(modes, dict) and modes:
        m_sum = extract_eval_modes_summary(modes, repo=repo)
        if m_sum is not None:
            if meta["official_ce"] is None:
                meta["official_ce"] = m_sum["official_ce"]
            if meta["official_ppl"] is None:
                meta["official_ppl"] = m_sum["official_ppl"]
            if meta["official_top1"] is None:
                meta["official_top1"] = m_sum["official_top1"]
            if meta["best_ce"] is None:
                meta["best_ce"] = m_sum["best_ce"]
            if meta["tps"] is None and m_sum["tps"] is not None:
                meta["tps"] = m_sum["tps"]
            if meta["wall_min"] is None and m_sum["wall_min"] is not None:
                meta["wall_min"] = m_sum["wall_min"]
            if meta["seq_len"] is None:
                meta["seq_len"] = m_sum["seq_len"]
            if not meta["eval_items"]:
                meta["eval_items"] = m_sum["eval_items"]

    # P0 Gate / Sweep JSONs
    if meta["tps"] is None:
        gate_tps = _safe_finite_float(results_json.get("best_safe_tps_64k"))
        if gate_tps is not None and gate_tps > 0.0:
            meta["tps"] = gate_tps
        elif isinstance(results_json.get("w107_riemannian"), dict):
            gate_tps = _safe_finite_float(results_json["w107_riemannian"].get("steady_tok_per_s"))
            if gate_tps is not None and gate_tps > 0.0:
                meta["tps"] = gate_tps
        elif isinstance(results_json.get("sweep"), list):
            sweep_tps = [
                _safe_finite_float(x.get("steady_tok_per_s"))
                for x in results_json["sweep"]
                if isinstance(x, dict)
            ]
            valid_tps = [t for t in sweep_tps if t is not None and t > 0.0]
            if valid_tps:
                meta["tps"] = max(valid_tps)
        elif isinstance(results_json.get("ladder_roofline"), list):
            lad_tps = [
                _safe_finite_float((x.get("w108_fused_mb2") or {}).get("steady_tok_per_s"))
                for x in results_json["ladder_roofline"]
                if isinstance(x, dict)
            ]
            valid_tps = [t for t in lad_tps if t is not None and t > 0.0]
            if valid_tps:
                meta["tps"] = sum(valid_tps) / len(valid_tps)

    if not meta["completed"]:
        meta["completed"] = is_json_result_completed(results_json)


def _parse_json_metadata(results_json: list[dict[str, Any]] | dict[str, Any] | None) -> dict[str, Any]:
    """Extract normalized scalar metadata and eval items from a raw results JSON payload."""
    meta: dict[str, Any] = {
        "completed": False,
        "best_ce": None,
        "tps": None,
        "wall_min": None,
        "params_m": None,
        "embed_dim": None,
        "num_layers": None,
        "total_steps": None,
        "target_tok_m": None,
        "batch_size": None,
        "seq_len": None,
        "schedule": None,
        "sharp_rank": None,
        "diffuse_rank": None,
        "stiefel_err": None,
        "top1": None,
        "top50": None,
        "task_domain": None,
        "hypothesis_intent": None,
        "active_dense_m": None,
        "arch_summary": "",
        "run_key": "",
        "repo": "",
        "official_ce": None,
        "official_ppl": None,
        "official_top1": None,
        "official_milestones": [],
        "xray_soup_ce": None,
        "fast_ema_val_ce": None,
        "slow_ema_val_ce": None,
        "hot_val_ce": None,
        "best_state": None,
        "thermal_gap": None,
        "mean_purity": None,
        "mean_entropy": None,
        "mean_mcweeny_residual": None,
        "max_mcweeny_residual": None,
        "eval_items": [],
    }
    if isinstance(results_json, list):
        meta["eval_items"] = results_json
        return meta
    if not isinstance(results_json, dict):
        return meta

    raw_repo = str(results_json.get("repo") or "").strip()
    repo = canonical_repo_name(raw_repo) if raw_repo else ""
    meta["repo"] = repo
    meta["run_key"] = str(results_json.get("run_key") or results_json.get("key") or "")
    meta["arch_summary"] = str(results_json.get("architecture_summary") or "")
    if results_json.get("active_dense_params_M") is not None:
        meta["active_dense_m"] = _safe_finite_float(results_json["active_dense_params_M"])
    if results_json.get("official_10m_val_ce") is not None:
        meta["official_ce"] = _safe_finite_float(results_json["official_10m_val_ce"])
    if results_json.get("official_10m_val_ppl") is not None:
        meta["official_ppl"] = _safe_finite_float(results_json["official_10m_val_ppl"])
    if results_json.get("official_10m_top1_acc") is not None:
        meta["official_top1"] = normalize_accuracy_pct(results_json["official_10m_top1_acc"], repo=repo or "QuantumDLBlocks")
    if isinstance(results_json.get("official_10m_milestones"), list):
        meta["official_milestones"] = list(results_json["official_10m_milestones"])
    if results_json.get("xray_soup_val_ce") is not None:
        meta["xray_soup_ce"] = _safe_finite_float(results_json["xray_soup_val_ce"])

    meta["eval_items"] = (
        results_json.get("evals")
        if isinstance(results_json.get("evals"), list)
        else ([results_json] if "val_ce" in results_json else [])
    )
    meta["completed"] = is_json_result_completed(results_json)
    raw_best_ce = results_json.get("best_val_ce", results_json.get("final_val_ce"))
    if raw_best_ce is not None:
        meta["best_ce"] = _safe_finite_float(raw_best_ce)
    if results_json.get("avg_tok_per_s") is not None:
        meta["tps"] = _safe_finite_float(results_json["avg_tok_per_s"])
    if results_json.get("wall_min") is not None:
        meta["wall_min"] = _safe_finite_float(results_json["wall_min"])
    elif results_json.get("elapsed_sec") is not None:
        el_s = _safe_finite_float(results_json["elapsed_sec"])
        if el_s is not None:
            meta["wall_min"] = el_s / SECONDS_PER_MINUTE
    elif results_json.get("wall_s") is not None:
        ws = _safe_finite_float(results_json["wall_s"])
        if ws is not None:
            meta["wall_min"] = ws / SECONDS_PER_MINUTE

    meta["params_m"] = extract_params_m_from_payload(results_json)

    ed_i = _safe_pos_int(results_json.get("embed_dim"))
    if ed_i is not None:
        meta["embed_dim"] = ed_i
    nl_i = _safe_pos_int(results_json.get("num_layers"))
    if nl_i is not None:
        meta["num_layers"] = nl_i
    ts_i = _safe_pos_int(results_json.get("total_steps", results_json.get("steps")))
    if ts_i is not None and isinstance(results_json.get("total_steps", results_json.get("steps")), (int, float)):
        meta["total_steps"] = ts_i
    raw_tot_tok = results_json.get("target_tokens_M", results_json.get("total_tokens_M"))
    if raw_tot_tok is not None:
        meta["target_tok_m"] = _safe_finite_float(raw_tot_tok)
    bs_i = _safe_pos_int(results_json.get("batch_size"))
    if bs_i is not None:
        meta["batch_size"] = bs_i
    sl_i = _safe_pos_int(results_json.get("seq_len"))
    if sl_i is not None:
        meta["seq_len"] = sl_i
    if results_json.get("schedule") is not None:
        meta["schedule"] = str(results_json["schedule"])
    if results_json.get("sharp_eff_rank") is not None:
        meta["sharp_rank"] = _safe_finite_float(results_json["sharp_eff_rank"])
    if results_json.get("diffuse_eff_rank") is not None:
        meta["diffuse_rank"] = _safe_finite_float(results_json["diffuse_eff_rank"])
    raw_st_err = results_json.get("max_kraus_stiefel_err", results_json.get("kraus_stiefel_err"))
    if raw_st_err is not None:
        meta["stiefel_err"] = _safe_finite_float(raw_st_err)
    raw_t1 = results_json.get("final_top1_acc", results_json.get("best_top1"))
    if raw_t1 is not None:
        meta["top1"] = normalize_accuracy_pct(raw_t1, repo=repo or "QuantumDLBlocks")
    raw_t50 = results_json.get("final_top50_acc", results_json.get("top50_acc"))
    if raw_t50 is not None:
        meta["top50"] = normalize_accuracy_pct(raw_t50, repo=repo or "QuantumDLBlocks")
    if results_json.get("task_domain"):
        meta["task_domain"] = str(results_json["task_domain"]).strip()
    if results_json.get("hypothesis_intent"):
        meta["hypothesis_intent"] = str(results_json["hypothesis_intent"]).strip()

    for key_dst, key_src in (
        ("fast_ema_val_ce", "fast_ema_val_ce"),
        ("slow_ema_val_ce", "slow_ema_val_ce"),
        ("hot_val_ce", "hot_val_ce"),
        ("thermal_gap", "thermal_gap"),
        ("mean_purity", "mean_purity"),
        ("mean_entropy", "mean_von_neumann_entropy"),
        ("mean_mcweeny_residual", "mean_mcweeny_residual"),
        ("max_mcweeny_residual", "max_mcweeny_residual"),
    ):
        val = results_json.get(key_src)
        if val is None and key_dst == "mean_entropy":
            val = results_json.get("mean_entropy")
        if val is not None:
            meta[key_dst] = _safe_finite_float(val)
    if results_json.get("best_state"):
        meta["best_state"] = str(results_json["best_state"])

    _extract_w104_plus_fields(results_json, meta, repo or "QuantumDLBlocks")
    return meta


def parse_experiment_intent_metadata(log_text: str) -> dict[str, Any]:
    """Extract `[EXPERIMENT_INTENT]` JSON header and TPU `Architecture:`/`Target Horizon:` lines."""
    out: dict[str, Any] = {}
    txt = log_text or ""
    m_json = EXPERIMENT_INTENT_JSON_RE.search(txt)
    if m_json:
        try:
            raw_obj = json.loads(m_json.group(1))
        except Exception:
            raw_obj = None
        if isinstance(raw_obj, dict):
            for dst, src in (
                ("params_M", "params_M"),
                ("active_dense_params_M", "active_dense_params_M"),
                ("target_tokens_M", "target_tokens_M"),
            ):
                fv = _safe_finite_float(raw_obj.get(src))
                if fv is not None and fv > 0.0:
                    out[dst] = fv
            for dst, keys in (
                ("embed_dim", ("d_c", "embed_dim")),
                ("num_layers", ("num_layers",)),
                ("num_heads", ("n_heads", "num_heads")),
                ("seq_len", ("seq_len",)),
                ("batch_size", ("batch_size",)),
                ("total_steps", ("total_steps",)),
            ):
                for sk in keys:
                    iv = _safe_pos_int(raw_obj.get(sk))
                    if iv is not None:
                        out[dst] = iv
                        break
            for sk in ("arch_family", "schedule", "task_domain", "hypothesis_intent", "architecture_summary"):
                if raw_obj.get(sk):
                    out[sk] = str(raw_obj[sk]).strip()

    m_arch = ARCH_SUMMARY_PARAMS_RE.search(txt)
    if m_arch:
        p_m = _safe_finite_float(m_arch.group(1))
        if p_m is not None and p_m > 0.0:
            out.setdefault("params_M", p_m)
        ad_m = _safe_finite_float(m_arch.group(2))
        if ad_m is not None and ad_m > 0.0:
            out.setdefault("active_dense_params_M", ad_m)
        nl = _safe_pos_int(m_arch.group(3))
        if nl is not None:
            out.setdefault("num_layers", nl)
        dc = _safe_pos_int(m_arch.group(4))
        if dc is not None:
            out.setdefault("embed_dim", dc)

    m_hor = TARGET_HORIZON_RE.search(txt)
    if m_hor:
        st_i = _safe_pos_int(m_hor.group(1).replace(",", ""))
        if st_i is not None:
            out.setdefault("total_steps", st_i)
        tok_m = _safe_finite_float(m_hor.group(2))
        if tok_m is not None and tok_m > 0.0:
            out.setdefault("target_tokens_M", tok_m)
        bs_i = _safe_pos_int(m_hor.group(3))
        if bs_i is not None:
            out.setdefault("batch_size", bs_i)
        sl_i = _safe_pos_int(m_hor.group(4))
        if sl_i is not None:
            out.setdefault("seq_len", sl_i)
        if m_hor.group(5):
            out.setdefault("schedule", str(m_hor.group(5)).strip())
    return out


def merge_intent_metadata_into_meta(meta: dict[str, Any], log_text: str) -> None:
    """Fill missing `meta` fields from `[EXPERIMENT_INTENT]` / `Architecture:` / `Target Horizon:` lines."""
    intent = parse_experiment_intent_metadata(log_text)
    if not intent:
        return
    for meta_k, int_k in (
        ("params_m", "params_M"),
        ("active_dense_m", "active_dense_params_M"),
        ("embed_dim", "embed_dim"),
        ("num_layers", "num_layers"),
        ("total_steps", "total_steps"),
        ("target_tok_m", "target_tokens_M"),
        ("batch_size", "batch_size"),
        ("seq_len", "seq_len"),
        ("schedule", "schedule"),
        ("task_domain", "task_domain"),
        ("hypothesis_intent", "hypothesis_intent"),
    ):
        if not meta.get(meta_k) and intent.get(int_k) is not None:
            meta[meta_k] = intent[int_k]
    if not meta.get("arch_summary") and intent.get("architecture_summary"):
        meta["arch_summary"] = str(intent["architecture_summary"])


def _candidate_eval_parent_keys(run_key: str, payload: dict[str, Any] | None = None) -> list[str]:
    """Return ordered candidate parent run keys from `checkpoint` path and `*_eval*` stem."""
    cands: list[str] = []
    pl = payload if isinstance(payload, dict) else {}
    ckpt_raw = str(pl.get("checkpoint") or "")
    if not ckpt_raw:
        hw_obj = pl.get("hardware")
        cli_str = str(pl.get("cli_args") or (hw_obj.get("cli_args") if isinstance(hw_obj, dict) else "") or "")
        m_ck = CHECKPOINT_CLI_RE.search(cli_str)
        if m_ck:
            ckpt_raw = m_ck.group(1)
    if ckpt_raw:
        stem = Path(ckpt_raw).stem
        trimmed = CKPT_SUFFIX_RE.sub("", stem)
        for cand in (trimmed, CKPT_STAGE_SUFFIX_RE.sub("", trimmed)):
            if cand and cand != run_key and cand not in cands:
                cands.append(cand)
    base = EVAL_KEY_RE.sub("", run_key)
    if base and base != run_key:
        for cand in (base, f"{base}_ramp", re.sub(r"_soup\d+$", "", base, flags=re.IGNORECASE)):
            if cand and cand != run_key and cand not in cands:
                cands.append(cand)
    return cands


def _extract_parent_shape_from_source(src: dict[str, Any], allow_placeholder_params: bool = False) -> dict[str, Any]:
    """Extract normalized `(embed_dim, num_layers, num_heads, params_M, active_dense_params_M, arch_family)`."""
    out: dict[str, Any] = {}
    arch = src.get("architecture") if isinstance(src.get("architecture"), dict) else {}
    dc = _safe_pos_int(src.get("d_c") or src.get("embed_dim") or arch.get("embed_dim"))
    if dc is not None:
        out["embed_dim"] = dc
    nl = _safe_pos_int(src.get("num_layers") or arch.get("num_layers"))
    if nl is not None:
        out["num_layers"] = nl
    nh = _safe_pos_int(src.get("n_heads") or src.get("num_heads") or arch.get("num_heads"))
    if nh is not None:
        out["num_heads"] = nh
    pm = extract_params_m_from_payload(src) or _safe_finite_float(arch.get("params_M"))
    if pm is not None and pm > 0.0 and (allow_placeholder_params or abs(pm - DEFAULT_PLACEHOLDER_PARAMS_M) > 1e-2):
        out["params_M"] = round(pm, 4)
    adm = extract_active_dense_m_from_payload(src) or _safe_finite_float(arch.get("active_dense_params_M"))
    if adm is not None and adm > 0.0 and (allow_placeholder_params or abs(adm - DEFAULT_PLACEHOLDER_PARAMS_M) > 1e-2):
        out["active_dense_params_M"] = round(adm, 4)
    fam = src.get("arch_family") or arch.get("family")
    if fam:
        out["arch_family"] = str(fam)
    return out


def resolve_eval_parent_metadata(
    run_key: str,
    payload: dict[str, Any] | None = None,
    live_logs_dir: Path | None = None,
    model_cards_dir: Path | None = None,
    cards_by_key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve parent `(embed_dim, num_layers, num_heads, params_M, active_dense_params_M, arch_family)` for eval runs."""
    rk_low = str(run_key or "").lower()
    pl = payload if isinstance(payload, dict) else {}
    hw_obj = pl.get("hardware")
    cli_str = str(pl.get("cli_args") or (hw_obj.get("cli_args") if isinstance(hw_obj, dict) else "") or "")
    is_eval = bool(EVAL_KEY_RE.search(rk_low) or "_eval" in rk_low or pl.get("checkpoint") or "--checkpoint" in cli_str)
    if not is_eval:
        return {}
    cands = _candidate_eval_parent_keys(run_key, pl)
    if not cands:
        return {}

    resolved: dict[str, Any] = {}
    ldir = Path(live_logs_dir) if live_logs_dir is not None else None
    mdir = Path(model_cards_dir) if model_cards_dir is not None else (ldir.parent / "model_cards" if ldir is not None and ldir.name == "live_logs" else None)

    def _merge_src(part: dict[str, Any]) -> None:
        for k, v in part.items():
            if v is not None and k not in resolved:
                resolved[k] = v

    for pk in cands:
        if ldir is not None:
            res_p = ldir / f"{pk}_results.json"
            if res_p.exists():
                try:
                    _merge_src(_extract_parent_shape_from_source(json.loads(res_p.read_text(encoding="utf-8"))))
                except Exception:
                    pass
            for log_name in (f"{pk}.log", f"{pk}.stdout.log"):
                lp = ldir / log_name
                if lp.exists():
                    try:
                        _merge_src(_extract_parent_shape_from_source(parse_experiment_intent_metadata(lp.read_text(encoding="utf-8", errors="replace"))))
                    except Exception:
                        pass
        if isinstance(cards_by_key, dict) and isinstance(cards_by_key.get(pk), dict):
            _merge_src(_extract_parent_shape_from_source(cards_by_key[pk]))
        if mdir is not None:
            mc_p = mdir / f"{pk}.json"
            if mc_p.exists():
                try:
                    _merge_src(_extract_parent_shape_from_source(json.loads(mc_p.read_text(encoding="utf-8"))))
                except Exception:
                    pass
        if all(k in resolved for k in ("embed_dim", "num_layers", "params_M", "active_dense_params_M")):
            break
    return resolved


def apply_eval_parent_shape_to_card(
    card: dict[str, Any],
    entry: dict[str, Any],
    live_logs_dir: Path | None,
    model_cards_dir: Path | None,
    cards_by_key: dict[str, Any] | None = None,
) -> None:
    """Inherit parent shape/params onto an `*_eval` Model Card without overriding explicit eval CLI/JSON fields."""
    rkey = str(card.get("run_key") or entry.get("key") or "")
    if not rkey:
        return
    hw_obj = card.get("hardware")
    cli_args = str(entry.get("cli_args") or (hw_obj.get("cli_args") if isinstance(hw_obj, dict) else "") or "")
    eval_payload: dict[str, Any] = {"cli_args": cli_args}
    if live_logs_dir is not None:
        ev_p = Path(live_logs_dir) / f"{rkey}_results.json"
        if ev_p.exists():
            try:
                loaded = json.loads(ev_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    eval_payload.update(loaded)
            except Exception:
                pass
    parent = resolve_eval_parent_metadata(rkey, eval_payload, live_logs_dir, model_cards_dir, cards_by_key)
    if not parent:
        return

    arch = card.setdefault("architecture", {})
    has_cli_dim = any(tok in cli_args for tok in ("--embed-dim", "--complex-dim", "--d-c"))
    has_cli_layers = "--num-layers" in cli_args
    has_cli_heads = any(tok in cli_args for tok in ("--num-heads", "--n-heads"))
    exp_dim = _safe_pos_int(eval_payload.get("d_c") or eval_payload.get("embed_dim"))
    exp_layers = _safe_pos_int(eval_payload.get("num_layers"))
    exp_heads = _safe_pos_int(eval_payload.get("n_heads") or eval_payload.get("num_heads"))
    exp_params = extract_params_m_from_payload(eval_payload)
    exp_active = extract_active_dense_m_from_payload(eval_payload)

    if exp_dim is None and not has_cli_dim and parent.get("embed_dim"):
        arch["embed_dim"] = int(parent["embed_dim"])
    elif exp_dim is not None:
        arch["embed_dim"] = exp_dim
    if exp_layers is None and not has_cli_layers and parent.get("num_layers"):
        arch["num_layers"] = int(parent["num_layers"])
    elif exp_layers is not None:
        arch["num_layers"] = exp_layers
    if exp_heads is None and not has_cli_heads and parent.get("num_heads"):
        arch["num_heads"] = int(parent["num_heads"])
    elif exp_heads is not None:
        arch["num_heads"] = exp_heads
    else:
        arch["num_heads"] = max(1, int(arch.get("embed_dim", 1024)) // 64)
    arch["head_dim"] = int(arch["embed_dim"]) // max(1, int(arch["num_heads"]))

    if exp_params is not None:
        arch["params_M"] = round(exp_params, 4)
    elif parent.get("params_M") and (not arch.get("params_M") or abs(float(arch["params_M"]) - DEFAULT_PLACEHOLDER_PARAMS_M) < 1e-2 or not has_cli_dim):
        arch["params_M"] = float(parent["params_M"])
    if exp_active is not None:
        arch["active_dense_params_M"] = round(exp_active, 4)
    elif parent.get("active_dense_params_M"):
        arch["active_dense_params_M"] = float(parent["active_dense_params_M"])

    if not entry.get("label") and not entry.get("title"):
        lbl = str(card.get("label") or "")
        card["label"] = re.sub(
            r"\(L=\d+,\s*d=\d+",
            f"(L={arch['num_layers']}, d={arch['embed_dim']}",
            lbl,
        )


__all__ = [
    "ARCH_ADAPTER_RE",
    "ARCH_DFF_RE",
    "ARCH_EMBED_RE",
    "ARCH_KRAUS_RE",
    "ARCH_LAYERS_RE",
    "ARCH_MTP_RE",
    "ARCH_OPT_RE",
    "ARCH_PARAMS_RE",
    "ARCH_READOUT_MODE_RE",
    "ARCH_SEED_RE",
    "ARCH_SUMMARY_PARAMS_RE",
    "DONE_TAIL_RE",
    "EVAL_RE",
    "EXPERIMENT_INTENT_JSON_RE",
    "HYPOTHESIS_INLINE_RE",
    "HYPOTHESIS_LINE_RE",
    "MODULAR_EVAL_RE",
    "MODULAR_STEP_RE",
    "REPO_LINE_RE",
    "SCHED_RE",
    "SCHED_TOTAL_RE",
    "STEP_RE",
    "STDOUT_EVAL_RE",
    "STDOUT_STEP_RE",
    "TARGET_HORIZON_RE",
    "TASK_DOMAIN_INLINE_RE",
    "TASK_DOMAIN_LINE_RE",
    "_parse_json_metadata",
    "_safe_finite_float",
    "apply_eval_parent_shape_to_card",
    "extract_active_dense_m_from_payload",
    "extract_eval_modes_summary",
    "extract_params_m_from_payload",
    "is_json_result_completed",
    "merge_intent_metadata_into_meta",
    "normalize_w104_plus_eval_history",
    "parse_experiment_intent_metadata",
    "parse_stdout_evals",
    "parse_stdout_steps",
    "resolve_eval_parent_metadata",
]
