"""Regex patterns and JSON metadata extraction helpers for ``qdlblocks.benchmarks.log_parser``.

Split out during Milestone M3 Iteration-2 remediation so ``log_parser.py`` stays
well under the strict `1,000` SLOC soft ceiling (``docs/SCRIPT_BEST_PRACTICES.md``).
"""

from __future__ import annotations

import re
from typing import Any

from qdlblocks.benchmarks.db_unified import canonical_repo_name, normalize_accuracy_pct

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
        meta["active_dense_m"] = float(results_json["active_dense_params_M"])
    if results_json.get("official_10m_val_ce") is not None:
        meta["official_ce"] = float(results_json["official_10m_val_ce"])
    if results_json.get("official_10m_val_ppl") is not None:
        meta["official_ppl"] = float(results_json["official_10m_val_ppl"])
    if results_json.get("official_10m_top1_acc") is not None:
        meta["official_top1"] = normalize_accuracy_pct(results_json["official_10m_top1_acc"], repo=repo or "QuantumDLBlocks")
    if isinstance(results_json.get("official_10m_milestones"), list):
        meta["official_milestones"] = list(results_json["official_10m_milestones"])
    if results_json.get("xray_soup_val_ce") is not None:
        meta["xray_soup_ce"] = float(results_json["xray_soup_val_ce"])

    meta["eval_items"] = (
        results_json.get("evals")
        if isinstance(results_json.get("evals"), list)
        else ([results_json] if "val_ce" in results_json else [])
    )
    if "completed" in results_json:
        meta["completed"] = bool(results_json["completed"])
    else:
        meta["completed"] = bool(
            results_json.get("final_val_ce") is not None or results_json.get("best_val_ce") is not None
        )
    raw_best_ce = results_json.get("best_val_ce", results_json.get("final_val_ce"))
    if raw_best_ce is not None:
        meta["best_ce"] = float(raw_best_ce)
    if results_json.get("avg_tok_per_s") is not None:
        meta["tps"] = float(results_json["avg_tok_per_s"])
    if results_json.get("wall_min") is not None:
        meta["wall_min"] = float(results_json["wall_min"])
    elif results_json.get("elapsed_sec") is not None:
        meta["wall_min"] = float(results_json["elapsed_sec"]) / 60.0
    elif results_json.get("wall_s") is not None:
        meta["wall_min"] = float(results_json["wall_s"]) / 60.0
    if results_json.get("params_M") is not None:
        meta["params_m"] = float(results_json["params_M"])
    elif results_json.get("params") is not None:
        meta["params_m"] = float(results_json["params"]) / 1e6
    if results_json.get("embed_dim") is not None:
        meta["embed_dim"] = int(results_json["embed_dim"])
    if results_json.get("num_layers") is not None:
        meta["num_layers"] = int(results_json["num_layers"])
    raw_tot_st = results_json.get("total_steps", results_json.get("steps"))
    if isinstance(raw_tot_st, (int, float)):
        meta["total_steps"] = int(raw_tot_st)
    raw_tot_tok = results_json.get("target_tokens_M", results_json.get("total_tokens_M"))
    if raw_tot_tok is not None:
        meta["target_tok_m"] = float(raw_tot_tok)
    if results_json.get("batch_size") is not None:
        meta["batch_size"] = int(results_json["batch_size"])
    if results_json.get("seq_len") is not None:
        meta["seq_len"] = int(results_json["seq_len"])
    if results_json.get("schedule") is not None:
        meta["schedule"] = str(results_json["schedule"])
    if results_json.get("sharp_eff_rank") is not None:
        meta["sharp_rank"] = float(results_json["sharp_eff_rank"])
    if results_json.get("diffuse_eff_rank") is not None:
        meta["diffuse_rank"] = float(results_json["diffuse_eff_rank"])
    raw_st_err = results_json.get("max_kraus_stiefel_err", results_json.get("kraus_stiefel_err"))
    if raw_st_err is not None:
        meta["stiefel_err"] = float(raw_st_err)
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
            meta[key_dst] = float(val)
    if results_json.get("best_state"):
        meta["best_state"] = str(results_json["best_state"])
    return meta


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
    "EVAL_RE",
    "HYPOTHESIS_INLINE_RE",
    "HYPOTHESIS_LINE_RE",
    "MODULAR_EVAL_RE",
    "MODULAR_STEP_RE",
    "REPO_LINE_RE",
    "SCHED_RE",
    "SCHED_TOTAL_RE",
    "STEP_RE",
    "TASK_DOMAIN_INLINE_RE",
    "TASK_DOMAIN_LINE_RE",
    "_parse_json_metadata",
]
