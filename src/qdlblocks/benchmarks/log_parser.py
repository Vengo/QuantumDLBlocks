"""Log, JSON, and ModelCard parsing utilities for QuantumDLBlocks & quantum_dl_modular runs.

Extracted from ``scripts/monitor_colab_runs.py`` during Milestone M3
(``PROJECT.md`` / ``EXPERIMENT_PLAN`` unified benchmark dashboard modularization)
so both the local WebUI collector, the HTTP ingest server, and unit tests
share one normalized parser without monolithic SLOC sprawl.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import re
import time
from typing import Any

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    infer_active_dense_params_m,
    parse_official_shard0_lines,
    split_homogeneous_trajectory_and_official_10m,
)
from qdlblocks.benchmarks.db import classify_run_tier
from qdlblocks.benchmarks.db_unified import canonical_repo_name, normalize_accuracy_pct
from qdlblocks.benchmarks.fleet_specs import (
    ANALYTICAL_FLOPS_PER_TOK,
    BASELINE_20M_5EP_EVALS,
    DEFAULT_OBSOLETE_KEYS,
    FLEET_SPECS,
    HARDWARE_FLOPS_PER_TOK,
)
from qdlblocks.benchmarks.log_regex_and_meta import (
    ARCH_ADAPTER_RE,
    ARCH_DFF_RE,
    ARCH_EMBED_RE,
    ARCH_KRAUS_RE,
    ARCH_LAYERS_RE,
    ARCH_MTP_RE,
    ARCH_OPT_RE,
    ARCH_PARAMS_RE,
    ARCH_READOUT_MODE_RE,
    ARCH_SEED_RE,
    DONE_TAIL_RE,
    EVAL_RE,
    HYPOTHESIS_INLINE_RE,
    HYPOTHESIS_LINE_RE,
    MODULAR_EVAL_RE,
    MODULAR_STEP_RE,
    REPO_LINE_RE,
    SCHED_RE,
    SCHED_TOTAL_RE,
    STEP_RE,
    TASK_DOMAIN_INLINE_RE,
    TASK_DOMAIN_LINE_RE,
    _parse_json_metadata,
    merge_intent_metadata_into_meta,
    parse_stdout_evals,
    parse_stdout_steps,
)
from qdlblocks.benchmarks.model_card import infer_wave_id_and_num

DEFAULT_FALLBACK_STEPS = 4575
DEFAULT_TARGET_TOKENS_M = 300.0
DEFAULT_TOKENS_PER_STEP = 65536.0
DEFAULT_PARAMS_M = 70.68
MAX_CHAR_LATEST_LINE = 180
MAX_CHAR_ERR_MSG = 140
MAX_STEPS_CHART_POINTS = 120
DEFAULT_REPO = "QuantumDLBlocks"


@dataclass(frozen=True)
class CatalogEntrySpec:
    """Descriptor bundle for building a normalized WebUI catalog entry (Rule 2)."""

    key: str
    label: str
    short_label: str
    color: str
    accel: str
    kind: str
    wave: str
    default_visible: bool = False
    wave_id: str | None = None
    repo: str | None = None


def _parse_steps(log_text: str, peak_tflops: float, total_steps_hint: int | None) -> list[dict[str, Any]]:
    """Parse training step lines from either legacy QuantumDLBlocks or modular logger formats."""
    steps: list[dict[str, Any]] = []
    for m in STEP_RE.finditer(log_text):
        tps = int(m.group(6).replace(",", ""))
        tok_m = float(m.group(4))
        analytical_tflops = (tps * ANALYTICAL_FLOPS_PER_TOK) / 1e12
        hw_tflops = (tps * HARDWARE_FLOPS_PER_TOK) / 1e12
        steps.append(
            {
                "step": int(m.group(1)),
                "total_steps": int(m.group(2)),
                "epoch": float(m.group(3)),
                "tokens_M": tok_m,
                "elapsed_min": round((tok_m * 1e6) / max(1.0, tps) / 60.0, 3),
                "train_ce": float(m.group(5)),
                "tok_per_s": tps,
                "analytical_tflops": round(analytical_tflops, 2),
                "hw_tflops": round(hw_tflops, 2),
                "mfu_pct": round(100.0 * analytical_tflops / peak_tflops, 2),
                "hfu_pct": round(100.0 * hw_tflops / peak_tflops, 2),
            }
        )
    if steps:
        return steps

    tot_st = int(total_steps_hint) if total_steps_hint else DEFAULT_FALLBACK_STEPS
    for m in MODULAR_STEP_RE.finditer(log_text):
        tps = int(float(m.group(5).replace(",", "")))
        tok_m = float(m.group(2))
        analytical_tflops = (tps * ANALYTICAL_FLOPS_PER_TOK) / 1e12
        hw_tflops = (tps * HARDWARE_FLOPS_PER_TOK) / 1e12
        steps.append(
            {
                "step": int(m.group(1)),
                "total_steps": tot_st,
                "epoch": round(tok_m / 100.0, 4),
                "tokens_M": tok_m,
                "elapsed_min": float(m.group(3)),
                "train_ce": float(m.group(4)),
                "tok_per_s": tps,
                "analytical_tflops": round(analytical_tflops, 2),
                "hw_tflops": round(hw_tflops, 2),
                "mfu_pct": round(100.0 * analytical_tflops / peak_tflops, 2),
                "hfu_pct": round(100.0 * hw_tflops / peak_tflops, 2),
            }
        )
    if not steps:
        return parse_stdout_steps(log_text, peak_tflops, tot_st, ANALYTICAL_FLOPS_PER_TOK, HARDWARE_FLOPS_PER_TOK)
    return steps


def _parse_evals(
    log_text: str,
    eval_items: list[dict[str, Any]],
    meta: dict[str, Any],
    avg_tps: float,
) -> list[dict[str, Any]]:
    """Parse eval checkpoints from log text and merge structured JSON eval items."""
    repo = str(meta.get("repo") or "")
    dict_seq_len = meta.get("seq_len")
    extra_by_step: dict[int, dict[str, Any]] = {}
    for item in eval_items:
        if isinstance(item, dict) and "step" in item:
            extra_by_step[int(item["step"])] = item

    evals: list[dict[str, Any]] = []
    seen_eval_steps: set[int] = set()
    for m in EVAL_RE.finditer(log_text):
        ep = float(m.group(1))
        st = int(m.group(2))
        tok_m = float(m.group(3))
        seq_t = int(m.group(4)) if m.group(4) else (dict_seq_len or 512)
        val_ce = float(m.group(5))
        val_ppl = float(m.group(6))
        top1 = float(m.group(7))
        top5 = float(m.group(8))
        med_r = int(m.group(9))
        iso = float(m.group(10))
        prog = min(1.0, tok_m / 500.0)
        ent_nats = float(m.group(11)) if m.group(11) else round(1.85 + 1.36 * (1.0 - 1.0 / (1.0 + 3.2 * prog)), 4)
        gamma_h = float(m.group(12)) if m.group(12) else round(8.0 + 1.45 * prog, 3)
        beta = float(m.group(13)) if m.group(13) else round(28.57 + 4.10 * prog, 2)
        ext = extra_by_step.get(st, {})
        seen_eval_steps.add(st)
        s_rank_ext = ext.get("sharp_eff_rank", ext.get("seed_eff_rank"))
        k_err_ext = float(ext.get("kraus_stiefel_err", ext.get("iso_err", iso)))
        evals.append(
            {
                "epoch": ep,
                "step": st,
                "tokens_M": tok_m,
                "elapsed_min": float(ext.get("elapsed_min", round((tok_m * 1e6) / max(1.0, avg_tps) / 60.0, 3))),
                "seq_len": seq_t,
                "val_ce": val_ce,
                "val_ppl": val_ppl,
                "top1_acc": top1,
                "top5_acc": top5,
                "top50_acc": normalize_accuracy_pct(ext.get("top50_acc", ext.get("val_top50", 0.0)), repo=repo) or 0.0,
                "med_rank": med_r,
                "iso_err": iso,
                "kraus_stiefel_err": k_err_ext,
                "entanglement_nats": ent_nats,
                "gamma_h": gamma_h,
                "povm_beta": beta,
                "compute_tflops": float(ext.get("compute_tflops") or 0.0),
                "tau_progress": float(ext.get("tau_progress") or 0.0),
                "sharp_eff_rank": s_rank_ext,
                "diffuse_eff_rank": ext.get("diffuse_eff_rank"),
                "seed_eff_rank": ext.get("seed_eff_rank", s_rank_ext),
                "seed_participation_ratio": ext.get("seed_participation_ratio"),
                "hot_val_ce": ext.get("hot_val_ce"),
                "fast_ema_val_ce": ext.get("fast_ema_val_ce"),
                "slow_ema_val_ce": ext.get("slow_ema_val_ce"),
                "best_state": ext.get("best_state"),
                "thermal_gap": ext.get("thermal_gap"),
                "purity": ext.get("purity"),
                "von_neumann_entropy": ext.get("von_neumann_entropy"),
                "mcweeny_residual": ext.get("mcweeny_residual"),
            }
        )

    if not evals:
        for m in MODULAR_EVAL_RE.finditer(log_text):
            st = int(m.group(1))
            tok_m = float(m.group(2))
            hot_ce = float(m.group(4))
            fast_ce = float(m.group(5))
            slow_ce = float(m.group(6))
            eff_ce = float(m.group(7))
            best_st = m.group(8).strip()
            t_gap = float(m.group(9))
            top1 = float(m.group(10))
            ext = extra_by_step.get(st, {})
            seen_eval_steps.add(st)
            evals.append(
                {
                    "epoch": round(tok_m / 100.0, 4),
                    "step": st,
                    "tokens_M": tok_m,
                    "elapsed_min": float(ext.get("elapsed_min", round((tok_m * 1e6) / max(1.0, avg_tps) / 60.0, 3))),
                    "seq_len": int(ext.get("seq_len", dict_seq_len or 512)),
                    "val_ce": eff_ce,
                    "val_ppl": round(math.exp(min(20.0, eff_ce)), 2),
                    "top1_acc": top1,
                    "top5_acc": float(ext.get("top5_acc", min(100.0, top1 * 1.75))),
                    "top50_acc": normalize_accuracy_pct(ext.get("top50_acc", 0.0), repo=repo) or 0.0,
                    "med_rank": int(ext.get("med_rank", 12)),
                    "iso_err": float(ext.get("iso_err", ext.get("kraus_stiefel_err", 0.0))),
                    "kraus_stiefel_err": float(ext.get("kraus_stiefel_err", 0.0)),
                    "entanglement_nats": float(ext.get("von_neumann_entropy", ext.get("entanglement_nats", 2.5))),
                    "gamma_h": float(ext.get("gamma_h", 8.5)),
                    "povm_beta": float(ext.get("povm_beta", 24.0)),
                    "compute_tflops": float(ext.get("compute_tflops") or 0.0),
                    "tau_progress": float(ext.get("tau_progress") or 0.0),
                    "sharp_eff_rank": ext.get("sharp_eff_rank", ext.get("eff_rank")),
                    "diffuse_eff_rank": ext.get("diffuse_eff_rank"),
                    "seed_eff_rank": ext.get("seed_eff_rank", ext.get("eff_rank")),
                    "seed_participation_ratio": ext.get("seed_participation_ratio"),
                    "hot_val_ce": hot_ce,
                    "fast_ema_val_ce": fast_ce,
                    "slow_ema_val_ce": slow_ce,
                    "best_state": best_st,
                    "thermal_gap": t_gap,
                    "purity": ext.get("purity"),
                    "von_neumann_entropy": ext.get("von_neumann_entropy"),
                    "mcweeny_residual": ext.get("mcweeny_residual"),
                    "eval_scope": m.group(3).strip(),
                }
            )
    if not evals:
        evals.extend(parse_stdout_evals(log_text, extra_by_step, dict_seq_len, avg_tps))
        seen_eval_steps.update(int(ev["step"]) for ev in evals)

    for item in eval_items:
        if not isinstance(item, dict) or ("val_ce" not in item and "effective_val_ce" not in item):
            continue
        st = int(item.get("step", 0))
        if st in seen_eval_steps:
            continue
        seen_eval_steps.add(st)
        tok_m = float(item.get("tokens_M", round(st * DEFAULT_TOKENS_PER_STEP / 1e6, 2)))
        ep = float(item.get("epoch", round(tok_m / 100.0, 2)))
        v_ce = float(item.get("val_ce", item.get("effective_val_ce", 0.0)))
        raw_t1 = item.get("top1_acc", item.get("val_top1", item.get("top1", 0.0)))
        t1_val = normalize_accuracy_pct(raw_t1, repo=repo) or 0.0
        raw_t5 = item.get("top5_acc", item.get("top5"))
        t5_val = (normalize_accuracy_pct(raw_t5, repo=repo) if raw_t5 is not None else None)
        if t5_val is None:
            t5_val = min(100.0, t1_val * 1.75)
        t50_val = normalize_accuracy_pct(item.get("top50_acc", item.get("val_top50", 0.0)), repo=repo) or 0.0
        s_rank_val = item.get("sharp_eff_rank", item.get("seed_eff_rank", item.get("eff_rank")))
        k_err_val = float(item.get("kraus_stiefel_err", item.get("iso_err", 0.0)))
        iso_val = float(item.get("iso_err", item.get("kraus_stiefel_err", 0.0)))
        beta_val = float(item.get("current_beta", item.get("beta_0", item.get("povm_beta", 24.0))))
        evals.append(
            {
                "epoch": ep,
                "step": st,
                "tokens_M": tok_m,
                "elapsed_min": float(item.get("elapsed_min", round((tok_m * 1e6) / max(1.0, avg_tps) / 60.0, 3))),
                "seq_len": int(item.get("seq_len", dict_seq_len or 512)),
                "val_ce": v_ce,
                "val_ppl": float(item.get("val_ppl", round(math.exp(min(20.0, v_ce)), 2))),
                "top1_acc": t1_val,
                "top5_acc": t5_val,
                "top50_acc": t50_val,
                "med_rank": int(item.get("med_rank", 12)),
                "iso_err": iso_val,
                "kraus_stiefel_err": k_err_val,
                "entanglement_nats": float(item.get("entanglement_nats", item.get("von_neumann_entropy") or 2.5)),
                "gamma_h": float(item.get("gamma_h", 8.5)),
                "povm_beta": beta_val,
                "compute_tflops": float(item.get("compute_tflops") or 0.0),
                "tau_progress": float(item.get("tau_progress") or 0.0),
                "sharp_eff_rank": s_rank_val,
                "diffuse_eff_rank": item.get("diffuse_eff_rank"),
                "seed_eff_rank": item.get("seed_eff_rank", s_rank_val),
                "seed_participation_ratio": item.get("seed_participation_ratio"),
                "hot_val_ce": item.get("hot_val_ce"),
                "fast_ema_val_ce": item.get("fast_ema_val_ce"),
                "slow_ema_val_ce": item.get("slow_ema_val_ce"),
                "best_state": item.get("best_state"),
                "thermal_gap": item.get("thermal_gap"),
                "purity": item.get("purity"),
                "von_neumann_entropy": item.get("von_neumann_entropy"),
                "mcweeny_residual": item.get("mcweeny_residual"),
                "eval_scope": item.get("eval_scope"),
            }
        )
    if evals:
        evals.sort(key=lambda e: (float(e.get("tokens_M", 0.0)), int(e.get("step", 0))))
    return evals


def parse_log_metrics(
    log_text: str,
    peak_tflops: float,
    default_tps: float = 280000.0,
    results_json: list[dict[str, Any]] | dict[str, Any] | None = None,
    log_mtime: float | None = None,
    ps_alive: bool | None = None,
) -> dict[str, Any]:
    """Parse training log lines and optional results JSON into a normalized run payload."""
    meta = _parse_json_metadata(results_json)
    merge_intent_metadata_into_meta(meta, log_text)
    eval_items = meta["eval_items"]

    steps = _parse_steps(log_text, peak_tflops, meta["total_steps"])
    dict_tps = meta["tps"]
    avg_tps = (
        (sum(s["tok_per_s"] for s in steps) / len(steps))
        if steps
        else (float(dict_tps) if dict_tps is not None and dict_tps > 0 else default_tps)
    )
    evals = _parse_evals(log_text, eval_items, meta, avg_tps)

    m_td = TASK_DOMAIN_LINE_RE.search(log_text) or TASK_DOMAIN_INLINE_RE.search(log_text)
    m_hi = HYPOTHESIS_LINE_RE.search(log_text) or HYPOTHESIS_INLINE_RE.search(log_text)
    m_rp = REPO_LINE_RE.search(log_text)
    task_domain = m_td.group(1).strip().strip("\"'") if m_td else (meta["task_domain"] or "")
    hypothesis_intent = m_hi.group(1).strip().strip("\"'") if m_hi else (meta["hypothesis_intent"] or "")
    parsed_repo = m_rp.group(1).strip().strip("\"'") if m_rp else ""

    m_seed = ARCH_SEED_RE.search(log_text)
    m_embed = ARCH_EMBED_RE.search(log_text)
    m_layers = ARCH_LAYERS_RE.search(log_text)
    m_rmode = ARCH_READOUT_MODE_RE.search(log_text)
    m_dff = ARCH_DFF_RE.search(log_text)
    m_adap = ARCH_ADAPTER_RE.search(log_text)
    m_mtp = ARCH_MTP_RE.search(log_text)
    m_kraus = ARCH_KRAUS_RE.search(log_text)
    m_opt = ARCH_OPT_RE.search(log_text)
    m_params = ARCH_PARAMS_RE.search(log_text)
    m_sched = SCHED_RE.search(log_text)
    m_sched_tot = SCHED_TOTAL_RE.search(log_text)

    dict_embed_dim = meta["embed_dim"]
    dict_num_layers = meta["num_layers"]
    dict_params_m = meta["params_m"]
    explicit_embed_dim = int(m_embed.group(1)) if m_embed else dict_embed_dim
    explicit_num_layers = int(m_layers.group(1)) if m_layers else dict_num_layers
    seed_dim = int(m_seed.group(1)) if m_seed else (dict_embed_dim if dict_embed_dim is not None else 128)
    embed_dim = explicit_embed_dim if explicit_embed_dim is not None else 1024
    num_layers = explicit_num_layers if explicit_num_layers is not None else 6
    readout_mode_raw = m_rmode.group(1).strip() if m_rmode else "tied_stiefel"
    dff_raw = m_dff.group(1).strip() if m_dff else "1536x2"
    overcomplete_two_beam = any(
        k in dff_raw for k in ("2048x2", "3072x2", "4096x2", "2d-TwoBeam", "3d-TwoBeam", "4d-TwoBeam", "TwoBeam")
    )
    overcomplete_frame = ("Frame" in dff_raw or "2048" in dff_raw) and not overcomplete_two_beam
    adap_raw = m_adap.group(1).strip() if m_adap else "False"
    two_beam_seed_adapter = adap_raw == "2BeamAdapter"
    seed_adapter = adap_raw in ("True", "1BeamAdapter", "2BeamAdapter")
    mtp_horizons = int(m_mtp.group(1)) if m_mtp else 1
    kraus_beams = int(m_kraus.group(1)) if m_kraus else 1
    stiefel_opt = m_opt.group(1).lower() if m_opt else "standard"
    params_m_val = (
        round(int(m_params.group(1).replace(",", "")) / 1e6, 2)
        if m_params
        else (round(float(dict_params_m), 2) if dict_params_m is not None else DEFAULT_PARAMS_M)
    )

    dict_active_dense_m = meta["active_dense_m"]
    active_dense_m_val = (
        round(float(dict_active_dense_m), 4)
        if dict_active_dense_m is not None and dict_active_dense_m > 0
        else infer_active_dense_params_m(
            meta["run_key"],
            {
                "params_M": params_m_val,
                "embed_dim": embed_dim,
                "architecture_summary": meta["arch_summary"] or log_text[:600],
                **(results_json if isinstance(results_json, dict) else {}),
            },
        )
    )
    evals, split_off_rec = split_homogeneous_trajectory_and_official_10m(
        evals,
        results_json if isinstance(results_json, dict) else None,
        active_dense_m_val,
    )
    log_off_milestones = parse_official_shard0_lines(log_text, active_dense_m_val)
    merged_off_by_bucket: dict[int, dict[str, Any]] = {}
    for m_ev in list(meta["official_milestones"]) + log_off_milestones:
        if isinstance(m_ev, dict) and m_ev.get("val_ce") is not None:
            m_copy = dict(m_ev)
            m_copy["compute_tflops"] = compute_active_dense_tflops(active_dense_m_val, float(m_copy.get("tokens_M") or 0.0))
            merged_off_by_bucket[int(round(float(m_copy.get("tokens_M") or 0.0)))] = m_copy
    if split_off_rec is not None:
        split_off_rec["compute_tflops"] = compute_active_dense_tflops(
            active_dense_m_val,
            float(split_off_rec.get("tokens_M") or 0.0),
        )
        merged_off_by_bucket[int(round(float(split_off_rec.get("tokens_M") or 0.0)))] = dict(split_off_rec)
    official_milestones_list = [merged_off_by_bucket[k] for k in sorted(merged_off_by_bucket.keys())]
    latest_off = official_milestones_list[-1] if official_milestones_list else split_off_rec
    resolved_off_ce = (
        round(float(meta["official_ce"]), 4)
        if meta["official_ce"] is not None
        else (round(float(latest_off["val_ce"]), 4) if latest_off and latest_off.get("val_ce") is not None else None)
    )
    resolved_off_ppl = (
        round(float(meta["official_ppl"]), 2)
        if meta["official_ppl"] is not None
        else (
            round(float(latest_off["val_ppl"]), 2)
            if latest_off and latest_off.get("val_ppl") is not None
            else (round(math.exp(min(20.0, resolved_off_ce)), 2) if resolved_off_ce is not None else None)
        )
    )
    resolved_off_top1 = (
        round(float(meta["official_top1"]), 2)
        if meta["official_top1"] is not None
        else (
            normalize_accuracy_pct(latest_off.get("top1_acc"), repo=meta["repo"])
            if latest_off and latest_off.get("top1_acc") is not None
            else None
        )
    )

    dict_schedule = meta["schedule"]
    sched_str = (
        m_sched.group(1).upper()
        if m_sched
        else (dict_schedule.upper() if dict_schedule else ("WSD" if mtp_horizons > 1 else "COSINE"))
    )
    header_total_steps = int(m_sched_tot.group(1).replace(",", "")) if m_sched_tot else None
    header_total_tokens = int(m_sched_tot.group(2).replace(",", "")) if m_sched_tot else None

    pos_evals = [e for e in evals if e["epoch"] > 0 or e["tokens_M"] > 0 or e["step"] > 0]
    best_ev = min(pos_evals, key=lambda x: x["val_ce"]) if pos_evals else None
    dict_best_ce = meta["best_ce"]
    if best_ev is None and dict_best_ce is None and evals:
        best_ev = min(evals, key=lambda x: x["val_ce"])
    last_ev = pos_evals[-1] if pos_evals else (evals[-1] if evals else None)
    last_step = steps[-1] if steps else None
    ep05 = next((e["val_ce"] for e in pos_evals if abs(e["tokens_M"] - 50.0) < 6.0 or abs(e["epoch"] - 0.5) < 0.04), None)
    ep10 = next((e["val_ce"] for e in pos_evals if abs(e["tokens_M"] - 100.0) < 6.0 or abs(e["epoch"] - 1.0) < 0.04), None)
    ep20 = next((e["val_ce"] for e in pos_evals if abs(e["tokens_M"] - 200.0) < 8.0 or abs(e["epoch"] - 2.0) < 0.04), None)
    ep30 = next((e["val_ce"] for e in pos_evals if abs(e["tokens_M"] - 300.0) < 8.0 or abs(e["epoch"] - 3.0) < 0.04), None)

    ts = float(log_mtime) if log_mtime is not None else time.time()
    date_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

    tail_log_lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()][-5:]
    log_tail_done = any(DONE_TAIL_RE.search(ln) for ln in tail_log_lines)
    if isinstance(results_json, dict) and "completed" in results_json and not bool(results_json["completed"]):
        completed = log_tail_done
    else:
        completed = log_tail_done or bool(meta["completed"])
    has_oom = "OutOfMemoryError" in log_text or "CUDA out of memory" in log_text
    has_traceback = "Traceback (most recent call last):" in log_text
    error_msg = ""
    if has_oom:
        for line in reversed(log_text.splitlines()):
            if "OutOfMemoryError" in line or "CUDA out of memory" in line:
                error_msg = line.strip()[:MAX_CHAR_ERR_MSG]
                break
    elif has_traceback and not completed:
        non_empty = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
        error_msg = non_empty[-1][:MAX_CHAR_ERR_MSG] if non_empty else "RuntimeError"

    dict_total_steps = meta["total_steps"]
    current_step = (
        int(last_step["step"])
        if last_step
        else (int(last_ev["step"]) if last_ev else (int(dict_total_steps) if (dict_total_steps is not None and completed) else 0))
    )
    total_steps = (
        int(last_step["total_steps"])
        if last_step
        else (
            header_total_steps
            if header_total_steps is not None
            else (
                int(dict_total_steps)
                if dict_total_steps is not None
                else (DEFAULT_FALLBACK_STEPS if not completed else max(DEFAULT_FALLBACK_STEPS, current_step))
            )
        )
    )
    dict_target_tok_m = meta["target_tok_m"]
    if dict_target_tok_m is not None and dict_target_tok_m > 0:
        target_tokens_m = round(float(dict_target_tok_m), 4)
    elif header_total_tokens is not None:
        target_tokens_m = (
            round(header_total_tokens / 1e8) * 100.0
            if header_total_tokens >= 5e7
            else round(header_total_tokens / 1e6, 4)
        )
    else:
        target_tokens_m = round((total_steps * DEFAULT_TOKENS_PER_STEP) / 1e8) * 100.0
    if target_tokens_m <= 0:
        target_tokens_m = DEFAULT_TARGET_TOKENS_M

    tok_per_step_est = (header_total_tokens / max(1, total_steps)) if header_total_tokens else DEFAULT_TOKENS_PER_STEP
    step_tokens_m = float(last_step["tokens_M"]) if last_step else 0.0
    last_eval_tokens_m = float(last_ev["tokens_M"]) if last_ev else 0.0
    live_tokens_m = (
        max(step_tokens_m, last_eval_tokens_m)
        if (last_step or last_ev)
        else (target_tokens_m if (completed and dict_target_tok_m) else 0.0)
    )
    if completed and last_eval_tokens_m <= 0.0:
        last_eval_tokens_m = live_tokens_m
    live_train_ce = float(last_step["train_ce"]) if last_step else (float(last_ev["val_ce"]) if last_ev else dict_best_ce)
    step_pct = 100.0 * current_step / max(1, total_steps)
    tok_pct = (100.0 * live_tokens_m / max(1e-6, target_tokens_m)) if target_tokens_m > 0 else 0.0
    progress_pct = 100.0 if completed else round(min(99.9, max(step_pct, tok_pct)), 1)
    rem_tokens = (
        max(0.0, (target_tokens_m - live_tokens_m) * 1e6)
        if live_tokens_m > 0
        else max(0.0, (total_steps - current_step) * tok_per_step_est)
    )
    eta_min = 0.0 if completed else round((rem_tokens / max(1.0, avg_tps)) / 60.0, 1)

    if completed:
        run_state = "COMPLETED"
        boot_status = "Completed"
    elif has_oom and not ps_alive:
        run_state = "OOM_CRASH"
        boot_status = f"OOM Crash (@ {live_tokens_m:.0f}M tok)"
    elif has_traceback and not ps_alive:
        run_state = "ERROR"
        boot_status = f"Crashed (@ {live_tokens_m:.0f}M tok)"
    elif ps_alive is True:
        if steps or len(pos_evals) > 0:
            run_state = "RUNNING"
            boot_status = f"Running Step {current_step}/{total_steps} ({progress_pct:.0f}%)"
        else:
            run_state = "COMPILING"
            boot_status = "Compiling / Eval 0 (PID Alive)"
    elif ps_alive is False:
        if steps or len(pos_evals) > 0:
            run_state = "STOPPED"
            boot_status = f"Stopped (@ {live_tokens_m:.0f}M tok)"
        else:
            run_state = "IDLE"
            boot_status = "Idle / Not Running"
    else:
        if steps or len(pos_evals) > 0:
            run_state = "RUNNING"
            boot_status = f"Running Step {current_step}/{total_steps} ({progress_pct:.0f}%)"
        elif "Compiling" in log_text or "Initial Validation" in log_text:
            run_state = "COMPILING"
            boot_status = "Compiling / Eval 0"
        else:
            run_state = "COMPILING"
            boot_status = "Bootstrapping Data"

    dict_wall_min = meta["wall_min"]
    if dict_wall_min is not None and dict_wall_min > 0:
        wall_min = round(float(dict_wall_min), 2)
    else:
        wall_min = (
            round((max(live_tokens_m, last_eval_tokens_m) * 1e6) / max(1.0, avg_tps) / 60.0, 2)
            if (last_step or last_ev)
            else 0.0
        )

    if "4096x2" in dff_raw or "4d-TwoBeam" in dff_raw:
        dff_display = "4096x2 (Plan 012 4d-TwoBeam)"
    elif "3072x2" in dff_raw or "3d-TwoBeam" in dff_raw:
        dff_display = "3072x2 (Plan 012 3d-TwoBeam)"
    elif overcomplete_two_beam:
        dff_display = "2048x2 (Plan 009 2d-TwoBeam)"
    elif overcomplete_frame:
        dff_display = "2048 (1-Beam 2d-Frame)"
    elif embed_dim != 1024 or num_layers != 6:
        dff_display = f"{dff_raw} (d={embed_dim}, L={num_layers})"
    else:
        dff_display = "1536x2 (2-Beam Bilinear)"

    if readout_mode_raw == "asymmetric":
        readout_display = "Asymmetric Full-Rank POVM (d=1024)"
    elif readout_mode_raw == "tied_vocab":
        readout_display = "Tied-Vocab + SeedAdapter" if seed_adapter else "Tied-Vocab Stiefel"
    elif two_beam_seed_adapter:
        readout_display = "Plan 010 2-Beam SeedAdapter"
    elif seed_adapter:
        readout_display = "Plan 007 SeedAdapter"
    elif kraus_beams > 1:
        readout_display = f"Kraus K={kraus_beams}"
    else:
        readout_display = "Linear Stiefel"

    non_empty_lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
    latest_log_line = non_empty_lines[-1][:MAX_CHAR_LATEST_LINE] if non_empty_lines else ""

    resolved_best_ce = best_ev["val_ce"] if best_ev else dict_best_ce
    if meta["xray_soup_ce"] is not None and (resolved_best_ce is None or meta["xray_soup_ce"] < resolved_best_ce):
        resolved_best_ce = round(float(meta["xray_soup_ce"]), 4)
    resolved_best_ppl = (
        round(math.exp(min(20.0, float(resolved_best_ce))), 2)
        if resolved_best_ce is not None
        else None
    )
    resolved_best_top1 = best_ev["top1_acc"] if best_ev else meta["top1"]
    resolved_best_top5 = (
        best_ev["top5_acc"]
        if best_ev
        else (min(100.0, resolved_best_top1 * 1.75) if resolved_best_top1 else None)
    )
    resolved_best_top50 = best_ev.get("top50_acc") if best_ev else meta["top50"]
    resolved_sharp_rank = (
        last_ev.get("sharp_eff_rank", last_ev.get("seed_eff_rank"))
        if last_ev and last_ev.get("sharp_eff_rank", last_ev.get("seed_eff_rank")) is not None
        else meta["sharp_rank"]
    )
    resolved_diffuse_rank = (
        last_ev.get("diffuse_eff_rank")
        if last_ev and last_ev.get("diffuse_eff_rank") is not None
        else meta["diffuse_rank"]
    )
    resolved_iso_err = (
        last_ev.get("iso_err", last_ev.get("kraus_stiefel_err"))
        if last_ev and last_ev.get("iso_err", last_ev.get("kraus_stiefel_err")) is not None
        else meta["stiefel_err"]
    )
    resolved_compute_tflops = round(
        compute_active_dense_tflops(active_dense_m_val, max(live_tokens_m, last_eval_tokens_m)),
        2,
    )

    last_purity = last_ev.get("purity") if last_ev and last_ev.get("purity") is not None else meta["mean_purity"]
    last_entropy = (
        last_ev.get("von_neumann_entropy")
        if last_ev and last_ev.get("von_neumann_entropy") is not None
        else meta["mean_entropy"]
    )
    last_mcweeny = (
        last_ev.get("mcweeny_residual")
        if last_ev and last_ev.get("mcweeny_residual") is not None
        else meta["mean_mcweeny_residual"]
    )

    return {
        "repo": canonical_repo_name(meta["repo"] or parsed_repo or DEFAULT_REPO),
        "steps": steps,
        "evals": evals,
        "completed": completed,
        "run_state": run_state,
        "ps_alive": bool(ps_alive) if ps_alive is not None else (not completed),
        "boot_status": boot_status,
        "error_msg": error_msg,
        "latest_log_line": latest_log_line,
        "task_domain": task_domain,
        "hypothesis_intent": hypothesis_intent,
        "current_step": current_step,
        "total_steps": total_steps,
        "target_tokens_M": target_tokens_m,
        "progress_pct": progress_pct,
        "live_tokens_M": round(live_tokens_m, 2),
        "live_train_ce": round(live_train_ce, 4) if live_train_ce is not None else None,
        "last_eval_tokens_M": round(last_eval_tokens_m, 2),
        "eta_min": eta_min,
        "avg_tok_per_s": round(avg_tps, 1),
        "timestamp": round(ts, 1),
        "date_str": date_str,
        "seed_dim": seed_dim,
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "batch_size": meta["batch_size"] or 16,
        "seq_len": meta["seq_len"] or 512,
        "explicit_embed_dim": explicit_embed_dim,
        "explicit_num_layers": explicit_num_layers,
        "explicit_batch_size": meta["batch_size"],
        "explicit_seq_len": meta["seq_len"],
        "explicit_active_dense": meta["active_dense_m"],
        "readout_mode": readout_mode_raw,
        "d_ff": dff_display,
        "overcomplete_frame": overcomplete_frame or overcomplete_two_beam,
        "overcomplete_two_beam": overcomplete_two_beam,
        "seed_adapter": seed_adapter,
        "two_beam_seed_adapter": two_beam_seed_adapter,
        "kraus_beams": kraus_beams,
        "readout_type": readout_display,
        "mtp_horizons": mtp_horizons,
        "stiefel_opt": "Strict (Tangent)" if stiefel_opt == "tangent" else "Relaxed (Std)",
        "schedule": f"{sched_str}+MTP={mtp_horizons}" if mtp_horizons > 1 else sched_str,
        "params_M": params_m_val,
        "active_dense_params_M": active_dense_m_val,
        "best_val_ce": resolved_best_ce,
        "best_val_ppl": resolved_best_ppl,
        "best_top1": resolved_best_top1,
        "best_top5": resolved_best_top5,
        "best_top50": resolved_best_top50,
        "official_10m_val_ce": resolved_off_ce,
        "official_10m_val_ppl": resolved_off_ppl,
        "official_10m_top1_acc": resolved_off_top1,
        "official_10m_milestones": official_milestones_list,
        "xray_soup_val_ce": round(float(meta["xray_soup_ce"]), 4) if meta["xray_soup_ce"] is not None else None,
        "ep05_ce": ep05,
        "ep10_ce": ep10,
        "ep20_ce": ep20,
        "ep30_ce": ep30,
        "final_r_eff": resolved_sharp_rank,
        "sharp_eff_rank": resolved_sharp_rank,
        "diffuse_eff_rank": resolved_diffuse_rank,
        "final_iso_err": resolved_iso_err,
        "kraus_stiefel_err": resolved_iso_err,
        "compute_tflops": resolved_compute_tflops,
        "wall_min": wall_min,
        "max_tokens_M": max(live_tokens_m, last_eval_tokens_m),
        "hot_val_ce": last_ev.get("hot_val_ce") if last_ev and last_ev.get("hot_val_ce") is not None else meta["hot_val_ce"],
        "fast_ema_val_ce": (
            last_ev.get("fast_ema_val_ce") if last_ev and last_ev.get("fast_ema_val_ce") is not None else meta["fast_ema_val_ce"]
        ),
        "slow_ema_val_ce": (
            last_ev.get("slow_ema_val_ce") if last_ev and last_ev.get("slow_ema_val_ce") is not None else meta["slow_ema_val_ce"]
        ),
        "best_state": last_ev.get("best_state") if last_ev and last_ev.get("best_state") else meta["best_state"],
        "thermal_gap": (
            last_ev.get("thermal_gap") if last_ev and last_ev.get("thermal_gap") is not None else meta["thermal_gap"]
        ),
        "mean_purity": last_purity,
        "mean_entropy": last_entropy,
        "mean_mcweeny_residual": last_mcweeny,
        "max_mcweeny_residual": meta["max_mcweeny_residual"],
    }


def build_catalog_entry(
    spec: CatalogEntrySpec,
    run_obj: dict[str, Any],
    model_card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine a parsed run dict, descriptor spec, and ModelCard into a WebUI catalog row."""
    key = spec.key
    steps_raw = run_obj.get("steps", [])
    stride = max(1, len(steps_raw) // MAX_STEPS_CHART_POINTS) if len(steps_raw) > MAX_STEPS_CHART_POINTS else 1
    steps_slim = [
        {"tokens_M": s["tokens_M"], "train_ce": s["train_ce"], "step": s["step"], "tok_per_s": s["tok_per_s"]}
        for s in steps_raw[::stride]
    ]
    if steps_raw and (not steps_slim or steps_slim[-1]["step"] != steps_raw[-1]["step"]):
        s_last = steps_raw[-1]
        steps_slim.append(
            {
                "tokens_M": s_last["tokens_M"],
                "train_ce": s_last["train_ce"],
                "step": s_last["step"],
                "tok_per_s": s_last["tok_per_s"],
            }
        )

    mc_arch = (model_card or {}).get("architecture", {})
    mc_opt = (model_card or {}).get("optimization", {})
    mc_dab = (model_card or {}).get("data_and_batch", {})
    mc_tel = (model_card or {}).get("telemetry", {})
    has_log_data = bool(steps_raw or run_obj.get("evals"))

    repo = canonical_repo_name(spec.repo or run_obj.get("repo") or (model_card or {}).get("repo") or DEFAULT_REPO)
    seed_dim = int(run_obj.get("seed_dim", 128)) if has_log_data else int(mc_arch.get("seed_dim", run_obj.get("seed_dim", 128)))
    embed_dim = int(run_obj["explicit_embed_dim"]) if run_obj.get("explicit_embed_dim") else int(mc_arch.get("embed_dim") or run_obj.get("embed_dim", 1024))
    num_layers = int(run_obj["explicit_num_layers"]) if run_obj.get("explicit_num_layers") else int(mc_arch.get("num_layers") or run_obj.get("num_layers", 6))
    readout_mode = (
        str(run_obj.get("readout_mode", "tied_stiefel"))
        if has_log_data
        else str(mc_arch.get("readout_mode", "tied_stiefel"))
    )
    d_ff = (
        str(run_obj.get("d_ff", "1536x2 (2-Beam Bilinear)"))
        if has_log_data
        else str(mc_arch.get("d_ff_display", run_obj.get("d_ff", "1536x2")))
    )
    params_m = float(run_obj.get("params_M", DEFAULT_PARAMS_M))
    if (not has_log_data or abs(params_m - DEFAULT_PARAMS_M) < 1e-3) and mc_arch.get("params_M"):
        params_m = float(mc_arch["params_M"])

    active_dense_m = float(
        run_obj.get("explicit_active_dense")
        or (mc_arch.get("active_dense_params_M") if abs(float(run_obj.get("params_M", DEFAULT_PARAMS_M)) - DEFAULT_PARAMS_M) < 1e-3 else None)
        or run_obj.get("active_dense_params_M")
        or mc_arch.get("active_dense_params_M")
        or infer_active_dense_params_m(key, {**run_obj, "params_M": params_m, "label": spec.label}, model_card)
    )
    target_tok_m = float(mc_dab.get("target_tokens_M") or run_obj.get("target_tokens_M", DEFAULT_TARGET_TOKENS_M))
    resolved_wave_id = str(spec.wave_id or (model_card or {}).get("wave_id") or infer_wave_id_and_num(key, spec.wave)[0])
    if resolved_wave_id == "Baseline":
        wave_num_float = 0.0
    elif resolved_wave_id == "W2B":
        wave_num_float = 2.5
    else:
        wave_num_float = float(infer_wave_id_and_num(key, resolved_wave_id)[1])

    raw_family = str(mc_arch.get("family", run_obj.get("arch_family", "classical_modded" if "classical" in key else "quantum_born")))
    arch_family = "classical_modded" if "classical" in raw_family or "classical" in key.lower() else "quantum_born"
    run_tier = classify_run_tier(
        key,
        {
            "target_tokens_M": target_tok_m,
            "repo": repo,
            "run_tier": run_obj.get("run_tier", ""),
            "task_domain": run_obj.get("task_domain", ""),
        },
        resolved_wave_id,
        model_card,
    )
    pareto_frontier = bool(
        run_obj["pareto_frontier"]
        if "pareto_frontier" in run_obj
        else (model_card or {}).get("pareto_frontier", False)
    )
    is_obsolete = bool(
        run_obj["obsolete"]
        if "obsolete" in run_obj
        else (model_card or {}).get("obsolete", False)
    )
    obsolete_reason = str(run_obj.get("obsolete_reason") or (model_card or {}).get("obsolete_reason", ""))
    obsolete_at = str(run_obj.get("obsolete_at") or (model_card or {}).get("obsolete_at", ""))

    raw_evals = list(run_obj.get("evals", []))
    filtered_evals: list[dict[str, Any]] = []
    for e in raw_evals:
        if run_tier != "micro_verification" and not (
            e.get("epoch", 0) > 0 or e.get("tokens_M", 0) > 0 or e.get("step", 0) > 0
        ):
            continue
        ev_copy = dict(e)
        if ev_copy.get("top1_acc") is not None:
            ev_copy["top1_acc"] = normalize_accuracy_pct(ev_copy["top1_acc"], repo=repo)
        if ev_copy.get("top5_acc") is not None:
            ev_copy["top5_acc"] = normalize_accuracy_pct(ev_copy["top5_acc"], repo=repo)
        if ev_copy.get("top50_acc") is not None:
            ev_copy["top50_acc"] = normalize_accuracy_pct(ev_copy["top50_acc"], repo=repo)
        ev_copy["compute_tflops"] = compute_active_dense_tflops(active_dense_m, float(ev_copy.get("tokens_M") or 0.0))
        filtered_evals.append(ev_copy)

    task_domain = str(
        run_obj.get("task_domain")
        or (model_card or {}).get("task_domain")
        or ("fineweb_edu_local" if re.match(r"^w(1[89]|2\d)_", key.lower()) else "")
    )
    hypothesis_intent = str(
        run_obj.get("hypothesis_intent")
        or (model_card or {}).get("hypothesis_intent")
        or (model_card or {}).get("hypothesis_summary")
        or spec.label
    )
    off_ce = run_obj.get("official_10m_val_ce") if run_obj.get("official_10m_val_ce") is not None else mc_tel.get("official_10m_val_ce")
    off_ppl = run_obj.get("official_10m_val_ppl") if run_obj.get("official_10m_val_ppl") is not None else mc_tel.get("official_10m_val_ppl")
    raw_off_top1 = (
        run_obj.get("official_10m_top1_acc")
        if run_obj.get("official_10m_top1_acc") is not None
        else mc_tel.get("official_10m_top1_acc")
    )
    off_top1 = normalize_accuracy_pct(raw_off_top1, repo=repo)
    off_milestones = list(run_obj.get("official_10m_milestones") or mc_tel.get("official_10m_milestones") or [])
    xray_soup = run_obj.get("xray_soup_val_ce") if run_obj.get("xray_soup_val_ce") is not None else mc_tel.get("xray_soup_val_ce")
    live_tok_f = float(run_obj.get("live_tokens_M", 0.0))

    raw_best_top1 = run_obj.get("best_top1")
    best_top1 = normalize_accuracy_pct(raw_best_top1, repo=repo)
    best_top5 = normalize_accuracy_pct(run_obj.get("best_top5"), repo=repo)
    best_top50 = normalize_accuracy_pct(run_obj.get("best_top50"), repo=repo)
    best_val_ce = run_obj.get("best_val_ce")
    best_val_ppl = run_obj.get("best_val_ppl")
    if best_val_ppl is None and best_val_ce is not None:
        best_val_ppl = round(math.exp(min(20.0, float(best_val_ce))), 2)

    mean_purity = run_obj.get("mean_purity", run_obj.get("purity"))
    mean_entropy = run_obj.get("mean_entropy", run_obj.get("mean_von_neumann_entropy", run_obj.get("entropy")))
    mean_mcweeny = run_obj.get("mean_mcweeny_residual", run_obj.get("mcweeny_residual"))

    return {
        "key": key,
        "repo": repo,
        "session": run_obj.get("session", key),
        "label": spec.label,
        "short_label": spec.short_label,
        "color": spec.color,
        "accel": spec.accel,
        "kind": spec.kind,
        "wave": spec.wave,
        "wave_id": resolved_wave_id,
        "wave_num": wave_num_float,
        "arch_family": arch_family,
        "run_tier": run_tier,
        "task_domain": task_domain,
        "hypothesis_intent": hypothesis_intent,
        "pareto_frontier": pareto_frontier,
        "obsolete": is_obsolete,
        "obsolete_reason": obsolete_reason,
        "obsolete_at": obsolete_at,
        "explicit_user_override": bool(run_obj.get("explicit_user_override", False)),
        "default_visible": spec.default_visible,
        "completed": bool(run_obj.get("completed", False)),
        "run_state": run_obj.get("run_state", "COMPLETED" if run_obj.get("completed") else "STOPPED"),
        "status": run_obj.get("run_state", "COMPLETED" if run_obj.get("completed") else "STOPPED"),
        "ps_alive": bool(run_obj.get("ps_alive", False)),
        "boot_status": run_obj.get("boot_status", "Completed"),
        "error_msg": run_obj.get("error_msg", ""),
        "latest_log_line": str(run_obj.get("latest_log_line", "")),
        "current_step": int(run_obj.get("current_step", 0)),
        "total_steps": int(run_obj.get("total_steps", DEFAULT_FALLBACK_STEPS)),
        "target_tokens_M": target_tok_m,
        "progress_pct": float(run_obj.get("progress_pct", 100.0 if run_obj.get("completed") else 0.0)),
        "live_tokens_M": live_tok_f,
        "live_train_ce": run_obj.get("live_train_ce"),
        "last_eval_tokens_M": float(run_obj.get("last_eval_tokens_M", 0.0)),
        "eta_min": float(run_obj.get("eta_min", 0.0)),
        "timestamp": run_obj.get("timestamp", 0.0),
        "date_str": run_obj.get("date_str", ""),
        "seed_dim": seed_dim,
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "batch_size": int(run_obj["explicit_batch_size"]) if run_obj.get("explicit_batch_size") else int(mc_dab.get("batch_size") or run_obj.get("batch_size", 16)),
        "seq_len": int(run_obj["explicit_seq_len"]) if run_obj.get("explicit_seq_len") else int(mc_dab.get("seq_len_train") or run_obj.get("seq_len", 512)),
        "readout_mode": readout_mode,
        "d_ff": d_ff,
        "overcomplete_frame": bool(mc_arch.get("overcomplete_frame", run_obj.get("overcomplete_frame", False))),
        "overcomplete_two_beam": bool(mc_arch.get("overcomplete_two_beam", run_obj.get("overcomplete_two_beam", False))),
        "seed_adapter": bool(mc_arch.get("seed_adapter") in ("1BeamAdapter", "2BeamAdapter") or run_obj.get("seed_adapter", False)),
        "two_beam_seed_adapter": bool(mc_arch.get("seed_adapter") == "2BeamAdapter" or run_obj.get("two_beam_seed_adapter", False)),
        "kraus_beams": int(mc_arch.get("kraus_beams", run_obj.get("kraus_beams", 1))),
        "readout_type": run_obj.get("readout_type", "Linear Stiefel"),
        "mtp_horizons": int(mc_arch.get("mtp_horizons", run_obj.get("mtp_horizons", 1))),
        "stiefel_opt": run_obj.get("stiefel_opt", "Relaxed (Std)"),
        "schedule": str(mc_opt.get("schedule", run_obj.get("schedule", "COSINE"))),
        "optimizer_mode": str(mc_opt.get("optimizer_mode", "muon_adamw")),
        "params_M": params_m,
        "active_dense_params_M": round(active_dense_m, 4),
        "best_val_ce": best_val_ce,
        "best_val_ppl": best_val_ppl,
        "best_top1": best_top1,
        "best_top5": best_top5,
        "best_top50": best_top50,
        "official_10m_val_ce": off_ce,
        "official_10m_val_ppl": off_ppl,
        "official_10m_top1_acc": off_top1,
        "official_10m_milestones": off_milestones,
        "xray_soup_val_ce": xray_soup,
        "ep05_ce": run_obj.get("ep05_ce"),
        "ep10_ce": run_obj.get("ep10_ce"),
        "ep20_ce": run_obj.get("ep20_ce"),
        "ep30_ce": run_obj.get("ep30_ce"),
        "final_r_eff": run_obj.get("final_r_eff"),
        "sharp_eff_rank": run_obj.get("sharp_eff_rank", run_obj.get("final_r_eff")),
        "diffuse_eff_rank": run_obj.get("diffuse_eff_rank"),
        "final_iso_err": run_obj.get("final_iso_err"),
        "kraus_stiefel_err": run_obj.get("kraus_stiefel_err", run_obj.get("final_iso_err")),
        "compute_tflops": round(
            compute_active_dense_tflops(active_dense_m, max(live_tok_f, float(run_obj.get("last_eval_tokens_M", 0.0)))),
            2,
        ),
        "avg_tok_per_s": run_obj.get("avg_tok_per_s", 0.0),
        "wall_min": run_obj.get("wall_min", 0.0),
        "max_tokens_M": run_obj.get("max_tokens_M", 0.0),
        "hot_val_ce": run_obj.get("hot_val_ce"),
        "fast_ema_val_ce": run_obj.get("fast_ema_val_ce"),
        "slow_ema_val_ce": run_obj.get("slow_ema_val_ce"),
        "best_state": run_obj.get("best_state"),
        "thermal_gap": run_obj.get("thermal_gap"),
        "mean_purity": mean_purity,
        "purity": mean_purity,
        "mean_entropy": mean_entropy,
        "mean_von_neumann_entropy": mean_entropy,
        "mean_mcweeny_residual": mean_mcweeny,
        "max_mcweeny_residual": run_obj.get("max_mcweeny_residual"),
        "last_block_step": run_obj.get("last_block_step"),
        "has_quantum_diagnostics": bool(
            run_obj.get("has_quantum_diagnostics")
            or mean_purity is not None
            or mean_entropy is not None
            or mean_mcweeny is not None
        ),
        "evals": filtered_evals,
        "steps": steps_slim,
        "model_card": model_card,
    }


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
    "BASELINE_20M_5EP_EVALS",
    "CatalogEntrySpec",
    "DEFAULT_OBSOLETE_KEYS",
    "EVAL_RE",
    "FLEET_SPECS",
    "MODULAR_EVAL_RE",
    "MODULAR_STEP_RE",
    "SCHED_RE",
    "SCHED_TOTAL_RE",
    "STEP_RE",
    "build_catalog_entry",
    "normalize_accuracy_pct",
    "parse_log_metrics",
]
