"""HTTP ingest payload validators, sanitizers, and event reducers for ``http_server.py``.

Extracted during Milestone M3 Iteration-2 remediation to keep ``http_server.py``
under the `1,000` SLOC budget (`docs/SCRIPT_BEST_PRACTICES.md` Rule 1) while
centralizing:
- Path-traversal-safe ``sanitize_run_key`` / ``_safe_child_path`` guards,
- Multi-scope ``(step, eval_scope)`` eval deduplication (``screening_65k`` vs
  ``official_10m``) and ``official_10m_*`` summary updates,
- Repo canonicalization (``QuantumDLBlocks`` / ``quantum_dl_modular``) and
  cross-repo EMA/McWeeny/purity metric aliasing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any

from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
from qdlblocks.benchmarks.db_unified import canonical_repo_name, normalize_accuracy_pct
from qdlblocks.benchmarks.fleet_specs import BLACKWELL_RTX6000_BF16_PEAK_TFLOPS, DEFAULT_OBSOLETE_KEYS
from qdlblocks.benchmarks.log_parser import CatalogEntrySpec, build_catalog_entry, parse_log_metrics
from qdlblocks.benchmarks.model_card import (
    build_model_card_from_manifest_entry,
    infer_wave_id_and_num,
    save_model_card_atomic,
    update_model_card_telemetry,
)

if TYPE_CHECKING:
    from qdlblocks.benchmarks.http_server import BenchmarkServerState

DEFAULT_INGEST_COLOR = "#00f2fe"
DEFAULT_INGEST_HW = "GPU Worker"
DEFAULT_INGEST_TPS = 225000.0
DEFAULT_REPO = "QuantumDLBlocks"
TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"COMPLETED", "CRASHED", "ERROR", "OOM_CRASH", "STOPPED", "FAILED"}
)
_RUN_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def sanitize_run_key(raw_key: str) -> str:
    """Validate a ``run_key`` against path-traversal and unsafe filesystem characters."""
    key = str(raw_key or "").strip()
    if (
        not key
        or "\x00" in key
        or "/" in key
        or "\\" in key
        or ".." in key
        or key.startswith(".")
        or not _RUN_KEY_PATTERN.fullmatch(key)
    ):
        raise ValueError(f"Invalid run_key: {raw_key!r}")
    return key


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` inside ``base_dir`` and reject directory escapes."""
    root = base_dir.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path escapes base directory: {filename!r}")
    return target


def _load_or_build_card(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Load an existing ModelCard from cache/disk or build a fresh one."""
    run_key = sanitize_run_key(run_key)
    with state.lock:
        existing_card = state.dict_view["cards_by_key"].get(run_key)
    if isinstance(payload.get("model_card"), dict):
        card = dict(payload["model_card"])
        card["run_key"] = run_key
    elif existing_card is not None:
        card = dict(existing_card)
    else:
        disk_path = _safe_child_path(state.config.model_cards_dir, f"{run_key}.json")
        if disk_path.exists():
            try:
                card = json.loads(disk_path.read_text(encoding="utf-8"))
            except Exception:
                card = {}
        else:
            card = {}
        if not card:
            wid, _ = infer_wave_id_and_num(run_key, str(payload.get("wave_id") or ""))
            card = build_model_card_from_manifest_entry(
                {
                    "key": run_key,
                    "session": payload.get("session", run_key),
                    "hardware": payload.get("hardware", payload.get("hardware_budget", DEFAULT_INGEST_HW)),
                    "label": payload.get("label", run_key),
                    "short_label": payload.get("short_label", run_key),
                    "cli_args": payload.get("cli_args", ""),
                    "remote_log": f"/content/{run_key}.log",
                    "remote_json": f"/content/{run_key}_results.json",
                    "run_tier": payload.get("run_tier"),
                },
                wave_id=str(payload.get("wave_id") or wid),
                wave_description=str(payload.get("wave_label") or payload.get("architecture_summary") or ""),
            )
    repo = canonical_repo_name(payload.get("repo") or card.get("repo") or DEFAULT_REPO)
    card["repo"] = repo
    return card


def _db_load_run(db: BenchmarkSQLiteDB, run_key: str) -> dict[str, Any] | None:
    """Load a run row plus its stored evals/steps from ``BenchmarkSQLiteDB`` safely."""
    with db._lock:
        rrow = db._conn.execute("SELECT * FROM runs WHERE run_key = ?", (run_key,)).fetchone()
        if rrow is None:
            return None
        try:
            entry = json.loads(rrow["catalog_entry_json"] or "{}")
        except Exception:
            entry = {}
        entry["key"] = run_key
        entry["run_key"] = run_key
        for col in (
            "repo",
            "source_tier",
            "wave_id",
            "wave_num",
            "arch_family",
            "run_tier",
            "status",
            "params_M",
            "active_dense_params_M",
            "target_tokens_M",
            "live_tokens_M",
            "last_eval_tokens_M",
            "current_step",
            "total_steps",
            "progress_pct",
            "best_val_ce",
            "best_val_ppl",
            "best_top1",
            "best_top5",
            "best_eval_state",
            "latest_hot_val_ce",
            "latest_fast_ema_val_ce",
            "latest_slow_ema_val_ce",
            "latest_thermal_gap",
            "official_10m_val_ce",
            "official_10m_val_ppl",
            "official_10m_top1_acc",
            "mean_purity",
            "mean_von_neumann_entropy",
            "final_kraus_stiefel_err",
            "final_mcweeny_residual",
            "final_eff_rank",
            "wall_min",
            "avg_tok_per_s",
        ):
            if col in rrow.keys() and rrow[col] is not None:
                entry[col] = rrow[col]
        entry["repo"] = canonical_repo_name(entry.get("repo") or DEFAULT_REPO)
        entry["run_state"] = str(rrow["status"] or entry.get("run_state") or "RUNNING")
        # Mirror canonical DB columns to UI/eval aliases
        alias_pairs = (
            ("hot_val_ce", "latest_hot_val_ce"),
            ("fast_ema_val_ce", "latest_fast_ema_val_ce"),
            ("slow_ema_val_ce", "latest_slow_ema_val_ce"),
            ("best_state", "best_eval_state"),
            ("thermal_gap", "latest_thermal_gap"),
            ("mean_mcweeny_residual", "final_mcweeny_residual"),
            ("mean_entropy", "mean_von_neumann_entropy"),
            ("sharp_eff_rank", "final_eff_rank"),
            ("kraus_stiefel_err", "final_kraus_stiefel_err"),
        )
        for ui_k, db_k in alias_pairs:
            if entry.get(ui_k) is None and entry.get(db_k) is not None:
                entry[ui_k] = entry[db_k]
        evals = [
            dict(er)
            for er in db._conn.execute(
                "SELECT * FROM run_evals WHERE run_key = ? ORDER BY step ASC, eval_idx ASC",
                (run_key,),
            ).fetchall()
        ]
        steps = [
            dict(sr)
            for sr in db._conn.execute(
                "SELECT * FROM run_steps WHERE run_key = ? ORDER BY step ASC",
                (run_key,),
            ).fetchall()
        ]
        if evals:
            entry["evals"] = evals
        if steps:
            entry["steps"] = steps
        return entry


def _apply_step_event(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Persist an incremental ``step`` event to DB, live log, and ModelCard."""
    run_key = sanitize_run_key(run_key)
    inner = dict(payload.get("payload") or {}) if isinstance(payload.get("payload"), dict) else {}
    step_data = {**inner, **{k: v for k, v in payload.items() if k not in ("payload", "event", "event_type")}}
    step_num = int(step_data.get("step", 0))
    tok_m = float(step_data.get("tokens_M", 0.0))
    elapsed_m = float(step_data.get("elapsed_min", 0.0))
    train_ce = float(step_data.get("train_ce", 0.0))
    tok_s = float(step_data.get("tok_per_s", 0.0))
    log_line = (
        f"[STEP {step_num:05d} | {tok_m:.3f}M tok | {elapsed_m:.2f}m] "
        f"train_ce={train_ce:.4f} tok/s={tok_s:.1f}\n"
    )
    state.config.live_logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = _safe_child_path(state.config.live_logs_dir, f"{run_key}.log")
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write(log_line)

    card = _load_or_build_card(state, run_key, step_data)
    repo = canonical_repo_name(card.get("repo") or DEFAULT_REPO)
    total_steps = int(step_data.get("total_steps") or card.get("data_and_batch", {}).get("total_steps") or 1000)
    progress_pct = round(min(99.9, 100.0 * float(step_num) / max(1, total_steps)), 1)

    with state.db._lock:
        existing_row = _db_load_run(state.db, run_key) or {}
        existing_steps = list(existing_row.get("steps") or [])
        existing_steps = [s for s in existing_steps if int(s.get("step", -1)) != step_num]
        existing_steps.append(
            {
                "step": step_num,
                "total_steps": total_steps,
                "tokens_M": tok_m,
                "elapsed_min": elapsed_m,
                "train_ce": train_ce,
                "tok_per_s": tok_s,
            }
        )
        existing_steps.sort(key=lambda s: int(s.get("step", 0)))
        merged_entry = {
            **existing_row,
            "key": run_key,
            "run_key": run_key,
            "repo": repo,
            "session": str(step_data.get("session") or existing_row.get("session") or run_key),
            "label": str(step_data.get("label") or existing_row.get("label") or card.get("label") or run_key),
            "short_label": str(step_data.get("short_label") or existing_row.get("short_label") or card.get("short_label") or run_key),
            "color": str(step_data.get("color") or existing_row.get("color") or card.get("color") or DEFAULT_INGEST_COLOR),
            "accel": str(step_data.get("accel") or existing_row.get("accel") or DEFAULT_INGEST_HW),
            "wave_id": str(step_data.get("wave_id") or existing_row.get("wave_id") or card.get("wave_id") or "W1"),
            "run_state": "RUNNING",
            "status": "RUNNING",
            "ps_alive": True,
            "completed": False,
            "current_step": max(step_num, int(existing_row.get("current_step") or 0)),
            "total_steps": total_steps,
            "live_tokens_M": max(tok_m, float(existing_row.get("live_tokens_M") or 0.0)),
            "live_train_ce": train_ce,
            "avg_tok_per_s": tok_s if tok_s > 0 else existing_row.get("avg_tok_per_s"),
            "wall_min": max(elapsed_m, float(existing_row.get("wall_min") or 0.0)),
            "progress_pct": progress_pct,
            "steps": existing_steps[-200:],
            "timestamp": time.time(),
        }
        updated_card = update_model_card_telemetry(card, merged_entry)
        save_model_card_atomic(updated_card, state.config.model_cards_dir)
        state.db.upsert_run(merged_entry, model_card=updated_card)
    return merged_entry, updated_card


def _apply_eval_event(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Persist an incremental ``eval`` checkpoint with multi-scope dedup and EMA aliasing."""
    run_key = sanitize_run_key(run_key)
    inner = dict(payload.get("payload") or {}) if isinstance(payload.get("payload"), dict) else {}
    ev_in = {**inner, **{k: v for k, v in payload.items() if k not in ("payload", "event", "event_type")}}
    card = _load_or_build_card(state, run_key, ev_in)
    repo = canonical_repo_name(ev_in.get("repo") or card.get("repo") or DEFAULT_REPO)

    step_num = int(ev_in.get("step", 0))
    tok_m = float(ev_in.get("tokens_M", 0.0))
    hot = ev_in.get("hot_val_ce")
    fast = ev_in.get("fast_ema_val_ce")
    slow = ev_in.get("slow_ema_val_ce")
    val_ce_raw = ev_in.get("effective_val_ce", ev_in.get("val_ce"))
    if val_ce_raw is None:
        cands = [float(x) for x in (hot, fast, slow) if x is not None]
        val_ce = min(cands) if cands else 0.0
    else:
        val_ce = float(val_ce_raw)
    val_ppl = float(ev_in.get("val_ppl") or round(math.exp(min(20.0, val_ce)), 2))
    top1_pct = normalize_accuracy_pct(ev_in.get("top1_acc"), repo=repo)
    top5_pct = normalize_accuracy_pct(ev_in.get("top5_acc"), repo=repo)
    top50_pct = normalize_accuracy_pct(ev_in.get("top50_acc"), repo=repo)
    purity_v = ev_in.get("purity", ev_in.get("mean_purity"))
    ent_v = ev_in.get("von_neumann_entropy", ev_in.get("mean_entropy"))
    mcw_v = ev_in.get("mcweeny_residual", ev_in.get("mean_mcweeny_residual"))
    stiefel_v = ev_in.get("kraus_stiefel_err", ev_in.get("iso_err"))
    eff_rank_v = ev_in.get("eff_rank", ev_in.get("seed_eff_rank"))
    best_state_v = ev_in.get("best_state") or ev_in.get("best_eval_state")
    if best_state_v is None and hot is not None and fast is not None and slow is not None:
        mval = min(float(hot), float(fast), float(slow))
        best_state_v = "hot" if mval == float(hot) else ("fast_ema" if mval == float(fast) else "slow_ema")
    t_gap_v = ev_in.get("thermal_gap")
    if t_gap_v is None and hot is not None and slow is not None:
        t_gap_v = float(hot) - float(slow)
    ev_scope = str(ev_in.get("eval_scope") or "screening_65k")

    ev_record = {
        "step": step_num,
        "epoch": float(ev_in.get("epoch", round(tok_m / 100.0, 4))),
        "tokens_M": tok_m,
        "elapsed_min": float(ev_in.get("elapsed_min", 0.0)),
        "val_ce": val_ce,
        "effective_val_ce": val_ce,
        "val_ppl": val_ppl,
        "top1_acc": top1_pct if top1_pct is not None else 0.0,
        "top5_acc": top5_pct if top5_pct is not None else min(100.0, (top1_pct or 0.0) * 1.75),
        "top50_acc": top50_pct if top50_pct is not None else 0.0,
        "med_rank": int(ev_in.get("med_rank", 12)),
        "iso_err": float(stiefel_v or 0.0),
        "kraus_stiefel_err": float(stiefel_v) if stiefel_v is not None else None,
        "hot_val_ce": float(hot) if hot is not None else None,
        "fast_ema_val_ce": float(fast) if fast is not None else None,
        "slow_ema_val_ce": float(slow) if slow is not None else None,
        "best_state": best_state_v,
        "thermal_gap": float(t_gap_v) if t_gap_v is not None else None,
        "purity": float(purity_v) if purity_v is not None else None,
        "von_neumann_entropy": float(ent_v) if ent_v is not None else None,
        "mcweeny_residual": float(mcw_v) if mcw_v is not None else None,
        "eff_rank": float(eff_rank_v) if eff_rank_v is not None else None,
        "seed_eff_rank": float(eff_rank_v) if eff_rank_v is not None else None,
        "eval_scope": ev_scope,
    }

    with state.db._lock:
        existing_row = _db_load_run(state.db, run_key) or {}
        existing_evals = list(existing_row.get("evals") or [])
        existing_evals = [
            e
            for e in existing_evals
            if (int(e.get("step", -1)), str(e.get("eval_scope") or "screening_65k")) != (step_num, ev_scope)
        ]
        existing_evals.append(ev_record)
        existing_evals.sort(
            key=lambda e: (
                float(e.get("tokens_M", 0.0)),
                int(e.get("step", 0)),
                str(e.get("eval_scope") or "screening_65k"),
            )
        )

        screening_evals = [
            e for e in existing_evals if str(e.get("eval_scope") or "screening_65k") != "official_10m"
        ]
        best_pool = screening_evals or existing_evals
        best_ev = min(best_pool, key=lambda x: float(x.get("val_ce", 999.0)))
        best_ce = float(best_ev["val_ce"])
        best_ppl = float(best_ev.get("val_ppl") or round(math.exp(min(20.0, best_ce)), 2))
        prev_best_top1 = existing_row.get("best_top1")
        best_top1 = max(
            [x for x in (prev_best_top1, best_ev.get("top1_acc"), top1_pct if ev_scope != "official_10m" else None) if x is not None],
            default=None,
        )

        off_ce = val_ce if ev_scope == "official_10m" else existing_row.get("official_10m_val_ce")
        off_ppl = val_ppl if ev_scope == "official_10m" else existing_row.get("official_10m_val_ppl")
        off_top1 = top1_pct if ev_scope == "official_10m" else existing_row.get("official_10m_top1_acc")

        hot_out = float(hot) if hot is not None else existing_row.get("hot_val_ce", existing_row.get("latest_hot_val_ce"))
        fast_out = float(fast) if fast is not None else existing_row.get("fast_ema_val_ce", existing_row.get("latest_fast_ema_val_ce"))
        slow_out = float(slow) if slow is not None else existing_row.get("slow_ema_val_ce", existing_row.get("latest_slow_ema_val_ce"))
        tgap_out = float(t_gap_v) if t_gap_v is not None else existing_row.get("thermal_gap", existing_row.get("latest_thermal_gap"))
        pur_out = float(purity_v) if purity_v is not None else existing_row.get("mean_purity")
        ent_out = float(ent_v) if ent_v is not None else existing_row.get("mean_von_neumann_entropy")
        mcw_out = float(mcw_v) if mcw_v is not None else existing_row.get("final_mcweeny_residual")
        st_out = float(stiefel_v) if stiefel_v is not None else existing_row.get("final_kraus_stiefel_err")
        rk_out = float(eff_rank_v) if eff_rank_v is not None else existing_row.get("final_eff_rank")
        bstate_out = best_state_v or existing_row.get("best_state", existing_row.get("best_eval_state")) or "hot"

        merged_entry = {
            **existing_row,
            "key": run_key,
            "run_key": run_key,
            "repo": repo,
            "session": str(ev_in.get("session") or existing_row.get("session") or run_key),
            "label": str(ev_in.get("label") or existing_row.get("label") or card.get("label") or run_key),
            "short_label": str(ev_in.get("short_label") or existing_row.get("short_label") or card.get("short_label") or run_key),
            "color": str(ev_in.get("color") or existing_row.get("color") or card.get("color") or DEFAULT_INGEST_COLOR),
            "accel": str(ev_in.get("accel") or existing_row.get("accel") or DEFAULT_INGEST_HW),
            "wave_id": str(ev_in.get("wave_id") or existing_row.get("wave_id") or card.get("wave_id") or "W1"),
            "run_state": str(existing_row.get("run_state") or "RUNNING")
            if str(existing_row.get("run_state") or "").upper() in TERMINAL_STATUSES
            else "RUNNING",
            "ps_alive": str(existing_row.get("run_state") or "").upper() not in TERMINAL_STATUSES,
            "completed": str(existing_row.get("run_state") or "").upper() == "COMPLETED",
            "current_step": max(step_num, int(existing_row.get("current_step") or 0)),
            "live_tokens_M": max(tok_m, float(existing_row.get("live_tokens_M") or 0.0)),
            "last_eval_tokens_M": max(tok_m, float(existing_row.get("last_eval_tokens_M") or 0.0)),
            "best_val_ce": best_ce,
            "best_val_ppl": best_ppl,
            "best_top1": best_top1,
            "official_10m_val_ce": off_ce,
            "official_10m_val_ppl": off_ppl,
            "official_10m_top1_acc": off_top1,
            "hot_val_ce": hot_out,
            "fast_ema_val_ce": fast_out,
            "slow_ema_val_ce": slow_out,
            "latest_hot_val_ce": hot_out,
            "latest_fast_ema_val_ce": fast_out,
            "latest_slow_ema_val_ce": slow_out,
            "best_state": bstate_out,
            "best_eval_state": bstate_out,
            "thermal_gap": tgap_out,
            "latest_thermal_gap": tgap_out,
            "mean_purity": pur_out,
            "purity": pur_out,
            "mean_entropy": ent_out,
            "mean_von_neumann_entropy": ent_out,
            "mean_mcweeny_residual": mcw_out,
            "final_mcweeny_residual": mcw_out,
            "kraus_stiefel_err": st_out,
            "final_kraus_stiefel_err": st_out,
            "sharp_eff_rank": rk_out,
            "final_eff_rank": rk_out,
            "evals": existing_evals,
            "timestamp": time.time(),
        }
        updated_card = update_model_card_telemetry(card, merged_entry)
        save_model_card_atomic(updated_card, state.config.model_cards_dir)
        state.db.upsert_run(merged_entry, model_card=updated_card)
    return merged_entry, updated_card


def _apply_intent_event(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Persist an ``intent`` declaration event (run metadata before step 0)."""
    run_key = sanitize_run_key(run_key)
    inner = dict(payload.get("payload") or {}) if isinstance(payload.get("payload"), dict) else {}
    data = {**inner, **{k: v for k, v in payload.items() if k not in ("payload", "event", "event_type")}}
    repo = canonical_repo_name(data.get("repo") or DEFAULT_REPO)
    card = _load_or_build_card(state, run_key, data)
    if data.get("task_domain"):
        card["task_domain"] = str(data["task_domain"])
    if data.get("hypothesis_intent"):
        card["hypothesis_intent"] = str(data["hypothesis_intent"])
    if data.get("target_tokens_M") is not None:
        card.setdefault("data_and_batch", {})["target_tokens_M"] = float(data["target_tokens_M"])
    if data.get("total_steps") is not None:
        card.setdefault("data_and_batch", {})["total_steps"] = int(data["total_steps"])

    state.config.live_logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = _safe_child_path(state.config.live_logs_dir, f"{run_key}.log")
    if not log_file.exists():
        log_file.write_text(
            f"[EXPERIMENT_INTENT]\nrun_key: {run_key}\nrepo: {repo}\n"
            f"wave_id: {data.get('wave_id', card.get('wave_id', 'W1'))}\n"
            f"hypothesis_intent: {data.get('hypothesis_intent', run_key)}\n",
            encoding="utf-8",
        )

    entry = {
        "key": run_key,
        "run_key": run_key,
        "repo": repo,
        "session": str(data.get("session") or run_key),
        "label": str(data.get("label") or card.get("label") or run_key),
        "short_label": str(data.get("short_label") or card.get("short_label") or run_key),
        "color": str(data.get("color") or card.get("color") or DEFAULT_INGEST_COLOR),
        "accel": str(data.get("accel") or data.get("hardware_budget") or DEFAULT_INGEST_HW),
        "wave_id": str(data.get("wave_id") or card.get("wave_id") or "W1"),
        "task_domain": str(data.get("task_domain") or ""),
        "hypothesis_intent": str(data.get("hypothesis_intent") or ""),
        "total_steps": int(data.get("total_steps") or 1000),
        "target_tokens_M": float(data.get("target_tokens_M") or 100.0),
        "batch_size": int(data.get("batch_size") or 16),
        "seq_len": int(data.get("seq_len") or 512),
        "params_M": float(data.get("params_M") or 0.0),
        "active_dense_params_M": float(data.get("active_dense_params_M") or data.get("params_M") or 0.0),
        "run_state": str(data.get("run_state") or "RUNNING"),
        "status": str(data.get("run_state") or "RUNNING"),
        "ps_alive": True,
        "completed": False,
        "timestamp": time.time(),
    }
    updated_card = update_model_card_telemetry(card, entry)
    save_model_card_atomic(updated_card, state.config.model_cards_dir)
    state.db.upsert_run(entry, model_card=updated_card)
    return entry, updated_card


def _apply_finish_event(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mark a streamed run completed/crashed and force ``ps_alive=False``."""
    run_key = sanitize_run_key(run_key)
    inner = dict(payload.get("payload") or {}) if isinstance(payload.get("payload"), dict) else {}
    data = {**inner, **{k: v for k, v in payload.items() if k not in ("payload", "event", "event_type")}}
    status = str(data.get("status") or data.get("run_state") or "COMPLETED").upper()
    is_done = status == "COMPLETED"
    card = _load_or_build_card(state, run_key, data)
    with state.db._lock:
        existing_row = _db_load_run(state.db, run_key) or {"key": run_key, "run_key": run_key}
        merged_entry = {
            **existing_row,
            "key": run_key,
            "run_key": run_key,
            "repo": canonical_repo_name(data.get("repo") or existing_row.get("repo") or card.get("repo") or DEFAULT_REPO),
            "run_state": status,
            "status": status,
            "completed": is_done,
            "ps_alive": False,
            "progress_pct": 100.0 if is_done else float(existing_row.get("progress_pct") or 0.0),
            "best_val_ce": (
                float(data["best_val_ce"])
                if data.get("best_val_ce") is not None
                else existing_row.get("best_val_ce")
            ),
            "wall_min": float(data.get("wall_min") or existing_row.get("wall_min") or 0.0),
            "timestamp": time.time(),
        }
        updated_card = update_model_card_telemetry(card, merged_entry)
        save_model_card_atomic(updated_card, state.config.model_cards_dir)
        state.db.upsert_run(merged_entry, model_card=updated_card)
    return merged_entry, updated_card


def _apply_block_diagnostics_event(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> int:
    """Insert per-block quantum state rows (purity, S(rho), McWeeny residual) into SQLite."""
    run_key = sanitize_run_key(run_key)
    inner = dict(payload.get("payload") or {}) if isinstance(payload.get("payload"), dict) else {}
    data = {**inner, **{k: v for k, v in payload.items() if k not in ("payload", "event", "event_type")}}
    step = int(data.get("step") or 0)
    blocks = data.get("blocks") or data.get("block_diagnostics") or []
    if not isinstance(blocks, list):
        return 0
    existing_row = _db_load_run(state.db, run_key)
    if existing_row is None:
        card = _load_or_build_card(state, run_key, data)
        repo = canonical_repo_name(data.get("repo") or card.get("repo") or DEFAULT_REPO)
        seed_entry = {
            "key": run_key,
            "run_key": run_key,
            "repo": repo,
            "session": str(data.get("session") or run_key),
            "label": str(data.get("label") or card.get("label") or run_key),
            "short_label": str(data.get("short_label") or card.get("short_label") or run_key),
            "color": str(data.get("color") or DEFAULT_INGEST_COLOR),
            "accel": str(data.get("accel") or DEFAULT_INGEST_HW),
            "wave_id": str(data.get("wave_id") or card.get("wave_id") or "W1"),
            "run_state": "RUNNING",
            "ps_alive": True,
        }
        state.db.upsert_run(seed_entry, model_card=card)
    return state.db.upsert_block_diagnostics(run_key, step, blocks)


def _apply_full_ingest_payload(
    state: BenchmarkServerState,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Process a full snapshot-style ``POST /api/ingest`` payload."""
    run_key = sanitize_run_key(run_key)
    state.config.live_logs_dir.mkdir(parents=True, exist_ok=True)
    state.config.model_cards_dir.mkdir(parents=True, exist_ok=True)
    log_file = _safe_child_path(state.config.live_logs_dir, f"{run_key}.log")
    json_file = _safe_child_path(state.config.live_logs_dir, f"{run_key}_results.json")

    if payload.get("log_full") is not None:
        log_file.write_text(str(payload["log_full"]), encoding="utf-8")
    elif payload.get("log_append"):
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(str(payload["log_append"]))

    res_json = payload.get("results_json")
    if res_json is None and isinstance(payload.get("evals"), list):
        res_json = payload["evals"]
    if res_json is not None:
        json_file.write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    elif json_file.exists():
        try:
            res_json = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            res_json = None

    card = _load_or_build_card(state, run_key, payload)
    repo = canonical_repo_name(payload.get("repo") or card.get("repo") or DEFAULT_REPO)
    log_txt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
    log_mtime = log_file.stat().st_mtime if log_file.exists() else time.time()
    hw_sec = card.get("hardware", {})
    peak_tf = float(hw_sec.get("peak_bf16_tflops", BLACKWELL_RTX6000_BF16_PEAK_TFLOPS))
    explicit_state = str(payload.get("run_state") or "").upper()
    is_finished = bool(
        "COMPLETED" in log_txt
        or payload.get("completed")
        or explicit_state in TERMINAL_STATUSES
    )
    parsed = parse_log_metrics(
        log_txt,
        peak_tf,
        DEFAULT_INGEST_TPS,
        res_json,
        log_mtime=log_mtime,
        ps_alive=False if is_finished else True,
    )
    parsed["repo"] = repo

    dab_sec = card.get("data_and_batch", {})
    if payload.get("target_tokens_M") is not None:
        parsed["target_tokens_M"] = float(payload["target_tokens_M"])
        dab_sec["target_tokens_M"] = float(payload["target_tokens_M"])
        card["data_and_batch"] = dab_sec
    elif dab_sec.get("target_tokens_M"):
        parsed["target_tokens_M"] = float(dab_sec["target_tokens_M"])

    for override_k in (
        "best_val_ce",
        "best_val_ppl",
        "best_top1",
        "best_top5",
        "wall_min",
        "avg_tok_per_s",
        "current_step",
        "total_steps",
        "live_tokens_M",
        "last_eval_tokens_M",
        "progress_pct",
        "run_state",
        "completed",
        "hot_val_ce",
        "fast_ema_val_ce",
        "slow_ema_val_ce",
        "best_state",
        "thermal_gap",
        "mean_purity",
        "mean_entropy",
        "mean_mcweeny_residual",
        "max_mcweeny_residual",
        "official_10m_val_ce",
        "official_10m_val_ppl",
        "official_10m_top1_acc",
    ):
        if payload.get(override_k) is not None:
            parsed[override_k] = payload[override_k]
    if parsed.get("best_top1") is not None:
        parsed["best_top1"] = normalize_accuracy_pct(parsed["best_top1"], repo=repo)
    if parsed.get("best_top5") is not None:
        parsed["best_top5"] = normalize_accuracy_pct(parsed["best_top5"], repo=repo)
    if is_finished:
        parsed["ps_alive"] = False

    if isinstance(payload.get("steps"), list):
        parsed["steps"] = payload["steps"]
    if isinstance(payload.get("evals"), list):
        parsed["evals"] = payload["evals"]
        for ev_it in parsed["evals"]:
            if isinstance(ev_it, dict) and str(ev_it.get("eval_scope") or "") == "official_10m":
                if parsed.get("official_10m_val_ce") is None and ev_it.get("val_ce") is not None:
                    parsed["official_10m_val_ce"] = float(ev_it["val_ce"])
                if parsed.get("official_10m_val_ppl") is None and ev_it.get("val_ppl") is not None:
                    parsed["official_10m_val_ppl"] = float(ev_it["val_ppl"])
                if parsed.get("official_10m_top1_acc") is None and ev_it.get("top1_acc") is not None:
                    parsed["official_10m_top1_acc"] = normalize_accuracy_pct(ev_it["top1_acc"], repo=repo)
    if payload.get("run_tier"):
        card["run_tier"] = str(payload["run_tier"])
    parsed["session"] = str(payload.get("session") or hw_sec.get("session", run_key))
    parsed["accel"] = str(payload.get("accel") or hw_sec.get("accelerator", DEFAULT_INGEST_HW))
    parsed["label"] = str(payload.get("label") or card.get("label", run_key))
    parsed["short_label"] = str(payload.get("short_label") or card.get("short_label", run_key)).split("] ", 1)[-1]
    parsed["color"] = str(payload.get("color") or card.get("color", DEFAULT_INGEST_COLOR))

    updated_card = update_model_card_telemetry(card, parsed)
    if payload.get("run_tier"):
        updated_card["run_tier"] = str(payload["run_tier"])
    updated_card["repo"] = repo
    save_model_card_atomic(updated_card, state.config.model_cards_dir)

    wid = str(updated_card.get("wave_id") or infer_wave_id_and_num(run_key, run_key)[0])
    cat_entry = build_catalog_entry(
        CatalogEntrySpec(
            key=run_key,
            label=str(updated_card.get("label", run_key)),
            short_label=str(updated_card.get("short_label", run_key)),
            color=str(updated_card.get("color", DEFAULT_INGEST_COLOR)),
            accel=str(hw_sec.get("accelerator", DEFAULT_INGEST_HW)),
            kind=str(hw_sec.get("kind", "gpu")).upper(),
            wave=str(updated_card.get("wave_label", f"Wave {infer_wave_id_and_num(run_key, wid)[1]}")),
            default_visible=bool(updated_card.get("default_visible", True)),
            wave_id=wid,
            repo=repo,
        ),
        parsed,
        model_card=updated_card,
    )
    if payload.get("run_tier"):
        cat_entry["run_tier"] = str(payload["run_tier"])

    state.db.upsert_run(cat_entry, model_card=updated_card)
    if isinstance(payload.get("block_diagnostics") or payload.get("blocks"), list):
        _apply_block_diagnostics_event(state, run_key, payload)
    state.db.recompute_pareto_and_obsolete(DEFAULT_OBSOLETE_KEYS)
    return cat_entry, updated_card


def _process_single_ingest_event(
    state: BenchmarkServerState,
    ev: dict[str, Any],
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Dispatch one ingest object (incremental event or full payload)."""
    raw_run_key = str(ev.get("run_key") or "").strip()
    if not raw_run_key and isinstance(ev.get("payload"), dict):
        raw_run_key = str(ev["payload"].get("run_key") or "").strip()
    if not raw_run_key:
        raise ValueError("Missing required field: run_key")
    run_key = sanitize_run_key(raw_run_key)

    ev_type = str(ev.get("event") or ev.get("event_type") or "").strip().lower()
    if ev_type == "intent":
        entry, card = _apply_intent_event(state, run_key, ev)
        return run_key, card, entry
    if ev_type == "step":
        entry, card = _apply_step_event(state, run_key, ev)
        return run_key, card, entry
    if ev_type == "eval":
        entry, card = _apply_eval_event(state, run_key, ev)
        return run_key, card, entry
    if ev_type == "log_chunk":
        inner = dict(ev.get("payload") or {}) if isinstance(ev.get("payload"), dict) else {}
        chunk = str(ev.get("chunk") or ev.get("log_append") or inner.get("chunk") or ev.get("text") or "")
        state.config.live_logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = _safe_child_path(state.config.live_logs_dir, f"{run_key}.log")
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(chunk)
        return run_key, None, None
    if ev_type == "block_diagnostics":
        _apply_block_diagnostics_event(state, run_key, ev)
        return run_key, None, None
    if ev_type == "finish":
        entry, card = _apply_finish_event(state, run_key, ev)
        state.db.recompute_pareto_and_obsolete(DEFAULT_OBSOLETE_KEYS)
        return run_key, card, entry

    entry, card = _apply_full_ingest_payload(state, run_key, ev)
    return run_key, card, entry


__all__ = [
    "DEFAULT_INGEST_COLOR",
    "DEFAULT_INGEST_HW",
    "DEFAULT_INGEST_TPS",
    "DEFAULT_REPO",
    "TERMINAL_STATUSES",
    "_apply_block_diagnostics_event",
    "_apply_eval_event",
    "_apply_finish_event",
    "_apply_full_ingest_payload",
    "_apply_intent_event",
    "_apply_step_event",
    "_db_load_run",
    "_load_or_build_card",
    "_process_single_ingest_event",
    "_safe_child_path",
    "sanitize_run_key",
]
