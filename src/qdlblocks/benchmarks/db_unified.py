"""Unified SQLite Schema Migration, Quantum Block Diagnostics, & Modular DB Ingestion (`qdlblocks.benchmarks.db_unified`).

Implements Milestone M3 (F10–F12 / R4):
1. Idempotent `PRAGMA table_info` schema upgrades (`ensure_unified_schema`) adding `repo`, `source_tier`,
   multi-horizon EMA columns (`hot_val_ce`, `fast_ema_val_ce`, `slow_ema_val_ce`, `effective_val_ce`,
   `thermal_gap_fast`, `thermal_gap_slow`, `best_eval_state`), quantum observables (`mean_purity`,
   `mean_von_neumann_entropy`, `final_kraus_stiefel_err`, `final_mcweeny_residual`, `final_eff_rank`),
   and `quantum_block_diagnostics`.
2. Unit normalization (`normalize_accuracy_pct`) converting `quantum_dl_modular` fractional accuracies
   (`0 < val <= 1.0`) to `0..100` percentages while preserving `w83c_historical_reference` and `QuantumDLBlocks`.
3. Strictly read-only import (`sync_modular_sqlite_db`) of `quantum_dl_modular/.cache/benchmarks.db` runs,
   evals, steps, block diagnostics, and model cards into the unified port `8765` SQLite database.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

from .model_card import (
    build_model_card_from_manifest_entry,
    deterministic_run_color,
    infer_wave_id_and_num,
    update_model_card_telemetry,
)

# Top-of-file named constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
DEFAULT_REPO_NAME: str = "QuantumDLBlocks"
MODULAR_REPO_NAME: str = "quantum_dl_modular"
MODULAR_MIN_MAIN_TOKENS_M: float = 5.0
ACCURACY_FRACTION_THRESHOLD: float = 1.0
ACCURACY_PERCENT_SCALE: float = 100.0
MAX_SAFE_EXP_NATS: float = 20.0
DEFAULT_MODULAR_DB_PATH: Path = Path("/home/festivity/teamwork_projects/quantum_dl_modular/.cache/benchmarks.db")

QUANTUM_BLOCK_DIAGNOSTICS_DDL: str = """
CREATE TABLE IF NOT EXISTS quantum_block_diagnostics (
    run_key TEXT NOT NULL,
    step INTEGER NOT NULL,
    block_index INTEGER NOT NULL,
    block_type TEXT NOT NULL,
    purity REAL NOT NULL,
    entropy REAL NOT NULL,
    eff_rank REAL NOT NULL,
    cptp_stiefel_err REAL NOT NULL,
    mcweeny_residual REAL NOT NULL,
    trace_err REAL NOT NULL,
    PRIMARY KEY (run_key, step, block_index),
    FOREIGN KEY (run_key) REFERENCES runs(run_key) ON DELETE CASCADE
);
"""

RUNS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("repo", "TEXT NOT NULL DEFAULT 'QuantumDLBlocks'"),
    ("source_tier", "TEXT NOT NULL DEFAULT ''"),
    ("active_dense_params_M", "REAL NOT NULL DEFAULT 0.0"),
    ("batch_size", "INTEGER NOT NULL DEFAULT 16"),
    ("seq_len", "INTEGER NOT NULL DEFAULT 512"),
    ("best_eval_state", "TEXT NOT NULL DEFAULT 'hot'"),
    ("latest_hot_val_ce", "REAL"),
    ("latest_fast_ema_val_ce", "REAL"),
    ("latest_slow_ema_val_ce", "REAL"),
    ("latest_thermal_gap", "REAL"),
    ("official_10m_val_ce", "REAL"),
    ("official_10m_top1_acc", "REAL"),
    ("mean_purity", "REAL"),
    ("mean_von_neumann_entropy", "REAL"),
    ("final_kraus_stiefel_err", "REAL"),
    ("final_mcweeny_residual", "REAL"),
    ("final_eff_rank", "REAL"),
)

RUN_EVALS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("eval_scope", "TEXT NOT NULL DEFAULT 'screening_65k'"),
    ("hot_val_ce", "REAL"),
    ("fast_ema_val_ce", "REAL"),
    ("slow_ema_val_ce", "REAL"),
    ("thermal_gap_fast", "REAL"),
    ("thermal_gap_slow", "REAL"),
    ("effective_val_ce", "REAL"),
    ("purity", "REAL"),
    ("von_neumann_entropy", "REAL"),
    ("eff_rank", "REAL"),
    ("kraus_stiefel_err", "REAL"),
    ("mcweeny_residual", "REAL"),
)

RUN_STEPS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("lr_mult", "REAL DEFAULT 1.0"),
    ("batch_tokens", "INTEGER DEFAULT 16384"),
    ("tst_bag_size", "INTEGER DEFAULT 1"),
    ("tst_mce_loss", "REAL DEFAULT 0.0"),
    ("aux_denoising_loss", "REAL DEFAULT 0.0"),
    ("denoise_lambda", "REAL DEFAULT 0.0"),
)

_MODULAR_WAVE_NUM_RE = re.compile(r"W(\d+)(?:_V(\d+))?", flags=re.IGNORECASE)


def canonical_repo_name(repo: Any) -> str:
    """Canonicalize repository identifiers (`'quantumdlblocks'` -> `'QuantumDLBlocks'`)."""
    raw = str(repo or "").strip()
    low = raw.lower()
    if low in ("", "quantumdlblocks", "qdlblocks"):
        return DEFAULT_REPO_NAME
    if low in ("quantum_dl_modular", "quantumdlmodular"):
        return MODULAR_REPO_NAME
    return raw


def normalize_accuracy_pct(val: float | None, *, repo: str = DEFAULT_REPO_NAME) -> float | None:
    """Normalize accuracy to `0..100` percentage, scaling `quantum_dl_modular` fractions `(0, 1]` by `100`."""
    if val is None:
        return None
    v = float(val)
    if math.isnan(v) or math.isinf(v) or v <= 0.0:
        return 0.0
    if canonical_repo_name(repo) == MODULAR_REPO_NAME and v <= ACCURACY_FRACTION_THRESHOLD:
        return round(v * ACCURACY_PERCENT_SCALE, 4)
    return round(v, 4)


def ensure_unified_schema(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Idempotently upgrade an existing SQLite DB with M3 unified columns, tables, and indexes."""
    conn.executescript(QUANTUM_BLOCK_DIAGNOSTICS_DDL)
    added: dict[str, list[str]] = {"runs": [], "run_evals": [], "run_steps": []}
    table_specs = (
        ("runs", RUNS_MIGRATION_COLUMNS),
        ("run_evals", RUN_EVALS_MIGRATION_COLUMNS),
        ("run_steps", RUN_STEPS_MIGRATION_COLUMNS),
    )
    for table_name, col_defs in table_specs:
        existing = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
        for col_name, col_ddl in col_defs:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl};")
                added[table_name].append(col_name)
    conn.execute(
        "UPDATE runs SET repo = 'QuantumDLBlocks' "
        "WHERE LOWER(TRIM(repo)) IN ('', 'quantumdlblocks', 'qdlblocks') AND repo != 'QuantumDLBlocks';"
    )
    conn.execute(
        "UPDATE runs SET repo = 'quantum_dl_modular' "
        "WHERE LOWER(TRIM(repo)) IN ('quantum_dl_modular', 'quantumdlmodular') AND repo != 'quantum_dl_modular';"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_repo_tier ON runs(repo, run_tier);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_qdiag_run_step ON quantum_block_diagnostics(run_key, step);")
    conn.commit()
    return added


def _coerce_diag_item(run_key: str, step: int, idx: int, raw: Any, block_label: str = "") -> dict[str, Any] | None:
    """Normalize dict or object block-diagnostic payloads into canonical `quantum_block_diagnostics` columns."""
    if hasattr(raw, "purity") and not isinstance(raw, dict):
        extra = getattr(raw, "extra_metrics", {})
        return {
            "run_key": run_key,
            "step": int(getattr(raw, "step", step)),
            "block_index": int(getattr(raw, "block_index", getattr(raw, "layer_idx", idx))),
            "block_type": str(block_label or getattr(raw, "block_type", getattr(raw, "block_name", f"block_{idx}"))),
            "purity": float(getattr(raw, "purity", 1.0) or 1.0),
            "entropy": float(getattr(raw, "von_neumann_entropy", getattr(raw, "entropy", 0.0)) or 0.0),
            "eff_rank": float(getattr(raw, "effective_rank", getattr(raw, "eff_rank", 1.0)) or 1.0),
            "cptp_stiefel_err": float(getattr(raw, "cptp_stiefel_error", getattr(raw, "cptp_stiefel_err", 0.0)) or 0.0),
            "mcweeny_residual": float(
                getattr(raw, "mcweeny_idempotency_residual", getattr(raw, "mcweeny_residual", 0.0)) or 0.0
            ),
            "trace_err": float(extra.get("trace_err", 0.0) if isinstance(extra, dict) else 0.0),
        }
    if not isinstance(raw, dict):
        return None
    b_idx = raw.get("block_index", raw.get("layer_idx", idx))
    b_type = block_label or raw.get("block_type") or raw.get("block_name") or raw.get("name") or f"block_{idx}"
    return {
        "run_key": str(raw.get("run_key") or run_key),
        "step": int(raw.get("step") if raw.get("step") is not None else step),
        "block_index": int(b_idx if b_idx is not None else idx),
        "block_type": str(b_type),
        "purity": float(raw.get("purity") if raw.get("purity") is not None else 1.0),
        "entropy": float(raw.get("entropy") if raw.get("entropy") is not None else (raw.get("von_neumann_entropy") or 0.0)),
        "eff_rank": float(raw.get("eff_rank") if raw.get("eff_rank") is not None else (raw.get("effective_rank") or 1.0)),
        "cptp_stiefel_err": float(
            raw.get("cptp_stiefel_err")
            if raw.get("cptp_stiefel_err") is not None
            else (raw.get("cptp_stiefel_error") or raw.get("kraus_stiefel_err") or 0.0)
        ),
        "mcweeny_residual": float(
            raw.get("mcweeny_residual")
            if raw.get("mcweeny_residual") is not None
            else (raw.get("mcweeny_idempotency_residual") or 0.0)
        ),
        "trace_err": float(raw.get("trace_err") or 0.0),
    }


def upsert_block_diagnostics(
    conn: sqlite3.Connection,
    run_key: str,
    step: int,
    diags: Any,
) -> int:
    """Upsert per-block quantum diagnostics into `quantum_block_diagnostics`."""
    items: list[dict[str, Any]] = []
    if isinstance(diags, dict):
        nested = diags.get("blocks") or diags.get("diagnostics") or diags.get("diags")
        eff_step = int(diags.get("step", step)) if isinstance(diags.get("step"), (int, float)) else int(step)
        if isinstance(nested, (list, dict)):
            return upsert_block_diagnostics(conn, run_key, eff_step, nested)
        for idx, (b_label, entry) in enumerate(diags.items()):
            coerced = _coerce_diag_item(run_key, eff_step, idx, entry, block_label=str(b_label))
            if coerced is not None:
                items.append(coerced)
    elif isinstance(diags, list):
        for idx, entry in enumerate(diags):
            coerced = _coerce_diag_item(run_key, step, idx, entry)
            if coerced is not None:
                items.append(coerced)
    if not items:
        return 0

    conn.execute(
        "INSERT OR IGNORE INTO runs (run_key, wave_id, repo, status) VALUES (?, 'W0', 'QuantumDLBlocks', 'RUNNING')",
        (run_key,),
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO quantum_block_diagnostics (
            run_key, step, block_index, block_type, purity,
            entropy, eff_rank, cptp_stiefel_err, mcweeny_residual, trace_err
        ) VALUES (
            :run_key, :step, :block_index, :block_type, :purity,
            :entropy, :eff_rank, :cptp_stiefel_err, :mcweeny_residual, :trace_err
        );
        """,
        items,
    )
    conn.commit()
    return len(items)


def get_block_diagnostics(conn: sqlite3.Connection, run_key: str) -> list[dict[str, Any]]:
    """Fetch per-block quantum diagnostics ordered by `(step, block_index)`."""
    rows = conn.execute(
        """
        SELECT run_key, step, block_index, block_type, purity, entropy,
               eff_rank, cptp_stiefel_err, mcweeny_residual, trace_err
        FROM quantum_block_diagnostics
        WHERE run_key = ?
        ORDER BY step ASC, block_index ASC;
        """,
        (run_key,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["layer_idx"] = d["block_index"]
        d["block_name"] = d["block_type"]
        d["von_neumann_entropy"] = d["entropy"]
        d["effective_rank"] = d["eff_rank"]
        d["cptp_stiefel_error"] = d["cptp_stiefel_err"]
        d["mcweeny_idempotency_residual"] = d["mcweeny_residual"]
        out.append(d)
    return out


def get_eval_diagnostics(conn: sqlite3.Connection, run_key: str) -> list[dict[str, Any]]:
    """Fetch per-eval quantum and multi-horizon observables for `run_key`."""
    rows = conn.execute(
        """
        SELECT eval_idx, step, tokens_M, elapsed_min, eval_scope,
               val_ce, hot_val_ce, fast_ema_val_ce, slow_ema_val_ce,
               effective_val_ce, thermal_gap_fast, thermal_gap_slow,
               top1_acc, purity, von_neumann_entropy, eff_rank,
               kraus_stiefel_err, mcweeny_residual
        FROM run_evals
        WHERE run_key = ?
        ORDER BY step ASC, eval_idx ASC;
        """,
        (run_key,),
    ).fetchall()
    return [dict(r) for r in rows]


def _infer_modular_wave_num(run_key: str, wave_id: str, raw_wave_num: float) -> float:
    """Resolve sortable numeric wave index for modular runs (e.g. `W91_V4` -> `91.4`, `W92_V6_12L` -> `92.6`)."""
    if raw_wave_num > 0.0:
        return float(raw_wave_num)
    m = _MODULAR_WAVE_NUM_RE.search(wave_id or "")
    if m:
        base = float(int(m.group(1)))
        if m.group(2):
            return base + float(int(m.group(2))) / 10.0
        return base
    return float(infer_wave_id_and_num(run_key, wave_id)[1])


def _safe_ppl(ce_val: float | None) -> float | None:
    if ce_val is None:
        return None
    return round(math.exp(min(MAX_SAFE_EXP_NATS, float(ce_val))), 2)


def _opt_round(val: Any, digits: int = 4) -> float | None:
    return round(float(val), digits) if val is not None else None


def _convert_modular_run(
    rrow: sqlite3.Row,
    eval_rows: list[sqlite3.Row],
    step_rows: list[sqlite3.Row],
    cards_dir: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert one `quantum_dl_modular` DB run + evals + steps into unified `(cat_entry, model_card)`."""
    rk = str(rrow["run_key"])
    wave_id = str(rrow["wave_id"] or "W91")
    wave_num = _infer_modular_wave_num(rk, wave_id, float(rrow["wave_num"] or 0.0))
    source_tier = str(rrow["run_tier"] or "component_ablation")
    status = str(rrow["status"] or "COMPLETED").upper()
    completed = status == "COMPLETED"
    target_tok_m = float(rrow["target_tokens_M"] or 16.384)
    params_m = float(rrow["params_M"] or 0.0)
    active_m = float(rrow["active_dense_params_M"] or params_m or 0.0)
    embed_dim = int(rrow["embed_dim"] or 128)
    num_layers = int(rrow["num_layers"] or 4)
    batch_size = int(rrow["batch_size"] or 16)
    seq_len = int(rrow["seq_len"] or 512)
    wall_min = float(rrow["wall_min"] or 0.0)
    avg_tps = float(rrow["avg_tok_per_s"] or 0.0)

    evals_list: list[dict[str, Any]] = []
    for er in eval_rows:
        er_keys = er.keys()
        raw_eff = er["effective_val_ce"] if er["effective_val_ce"] is not None else er["hot_val_ce"]
        if raw_eff is None and "val_ce" in er_keys:
            raw_eff = er["val_ce"]
        eff_ce = float(raw_eff) if raw_eff is not None else 0.0
        top1_pct = normalize_accuracy_pct(er["top1_acc"], repo=MODULAR_REPO_NAME) or 0.0
        top5_pct = normalize_accuracy_pct(er["top5_acc"], repo=MODULAR_REPO_NAME) or 0.0
        tok_m = float(er["tokens_M"] or 0.0)
        evals_list.append(
            {
                "eval_idx": int(er["eval_idx"]),
                "step": int(er["step"]),
                "epoch": round(tok_m / max(1e-6, target_tok_m), 4),
                "tokens_M": round(tok_m, 4),
                "elapsed_min": round(float(er["elapsed_min"] or 0.0), 4),
                "compute_tflops": round(6.0 * active_m * tok_m, 4) if active_m > 0.0 else 0.0,
                "eval_scope": str(er["eval_scope"] or "screening_65k"),
                "val_ce": round(eff_ce, 4),
                "hot_val_ce": _opt_round(er["hot_val_ce"]),
                "fast_ema_val_ce": _opt_round(er["fast_ema_val_ce"]),
                "slow_ema_val_ce": _opt_round(er["slow_ema_val_ce"]),
                "effective_val_ce": round(eff_ce, 4),
                "thermal_gap_fast": _opt_round(er["thermal_gap_fast"]),
                "thermal_gap_slow": _opt_round(er["thermal_gap_slow"]),
                "val_ppl": round(float(er["val_ppl"] if er["val_ppl"] is not None else (_safe_ppl(eff_ce) or 0.0)), 2),
                "top1_acc": top1_pct,
                "top5_acc": top5_pct,
                "purity": float(er["purity"]) if er["purity"] is not None else None,
                "von_neumann_entropy": float(er["von_neumann_entropy"]) if er["von_neumann_entropy"] is not None else None,
                "eff_rank": float(er["eff_rank"]) if er["eff_rank"] is not None else None,
                "seed_eff_rank": float(er["eff_rank"]) if er["eff_rank"] is not None else None,
                "sharp_eff_rank": float(er["eff_rank"]) if er["eff_rank"] is not None else None,
                "kraus_stiefel_err": float(er["kraus_stiefel_err"]) if er["kraus_stiefel_err"] is not None else 0.0,
                "iso_err": float(er["kraus_stiefel_err"]) if er["kraus_stiefel_err"] is not None else 0.0,
                "mcweeny_residual": float(er["mcweeny_residual"]) if er["mcweeny_residual"] is not None else None,
            }
        )

    steps_list = [
        {
            "step": int(sr["step"]),
            "tokens_M": float(sr["tokens_M"] or 0.0),
            "elapsed_min": float(sr["elapsed_min"] or 0.0),
            "train_ce": float(sr["train_ce"]) if sr["train_ce"] is not None else 0.0,
            "tok_per_s": float(sr["tok_per_s"] or 0.0),
            "lr_mult": float(sr["lr_mult"] or 1.0),
            "batch_tokens": int(sr["batch_tokens"] or (batch_size * seq_len)),
            "tst_bag_size": int(sr["tst_bag_size"] or 1),
            "tst_mce_loss": float(sr["tst_mce_loss"] or 0.0),
            "aux_denoising_loss": float(sr["aux_denoising_loss"] or 0.0),
            "denoise_lambda": float(sr["denoise_lambda"] or 0.0),
        }
        for sr in step_rows
    ]

    disk_card: dict[str, Any] = {}
    if cards_dir is not None and (cards_dir / f"{rk}.json").exists():
        try:
            disk_card = json.loads((cards_dir / f"{rk}.json").read_text(encoding="utf-8"))
        except Exception:
            disk_card = {}

    best_ce = float(rrow["best_val_ce"]) if rrow["best_val_ce"] is not None else None
    off_ce = float(rrow["official_10m_val_ce"]) if rrow["official_10m_val_ce"] is not None else None
    off_top1 = normalize_accuracy_pct(rrow["official_10m_top1_acc"], repo=MODULAR_REPO_NAME)
    ev_top1_vals = [float(e["top1_acc"]) for e in evals_list if e.get("top1_acc") is not None]
    best_top1 = off_top1 if off_top1 is not None else (max(ev_top1_vals) if ev_top1_vals else None)
    last_ev = evals_list[-1] if evals_list else {}
    arch_summary = str(disk_card.get("architecture") or f"MultiRegisterModular (L={num_layers}, d={embed_dim})")
    hyp_intent = str(disk_card.get("hypothesis_summary") or f"quantum_dl_modular {source_tier}: {rk}")
    color = deterministic_run_color(rk)

    card = build_model_card_from_manifest_entry(
        {
            "key": rk,
            "session": "modular_local_or_a100",
            "hardware": str(disk_card.get("hardware") or "NVIDIA A100 / Local RTX 5060 Ti"),
            "label": f"[{wave_id}] {rk}",
            "short_label": f"[{wave_id}] {rk}",
            "color": color,
            "cli_args": f"--architecture quantum_modular --num-layers {num_layers} --embed-dim {embed_dim} --batch-size {batch_size} --seq-len {seq_len}",
            "target_tokens_M": target_tok_m,
            "total_steps": int(rrow["total_steps"] or 0),
            "hypothesis_summary": hyp_intent,
            "run_tier": source_tier,
        },
        wave_id=wave_id,
        wave_description=f"{wave_id} ({source_tier})",
        plan_id=str(disk_card.get("plan_id") or "EXPERIMENT_PLAN_MODULAR"),
    )
    card["repo"] = MODULAR_REPO_NAME
    card["source_tier"] = source_tier
    card["wave_num"] = wave_num
    card["architecture"].update(
        {
            "family": str(rrow["arch_family"] or "multi_register_ensemble"),
            "params_M": round(params_m, 4),
            "active_dense_params_M": round(active_m, 4),
            "embed_dim": embed_dim,
            "num_layers": num_layers,
            "d_ff_display": arch_summary[:48],
        }
    )
    card["data_and_batch"].update({"batch_size": batch_size, "seq_len_train": seq_len, "target_tokens_M": target_tok_m})

    from .db import classify_run_tier

    unified_tier = classify_run_tier(
        rk,
        {"target_tokens_M": target_tok_m, "repo": MODULAR_REPO_NAME, "run_tier": source_tier, "task_domain": source_tier},
        wave_id=wave_id,
        model_card=card,
    )
    parsed_for_card = {
        "run_state": status,
        "completed": completed,
        "current_step": int(rrow["current_step"] or 0),
        "total_steps": int(rrow["total_steps"] or 0),
        "live_tokens_M": float(rrow["live_tokens_M"] or 0.0),
        "last_eval_tokens_M": float(last_ev.get("tokens_M") or rrow["live_tokens_M"] or 0.0),
        "progress_pct": 100.0 if completed else float(rrow["progress_pct"] or 0.0),
        "avg_tok_per_s": avg_tps,
        "wall_min": wall_min,
        "best_val_ce": round(best_ce, 4) if best_ce is not None else None,
        "best_val_ppl": _safe_ppl(best_ce),
        "best_top1": best_top1,
        "final_r_eff": rrow["final_eff_rank"],
        "final_iso_err": rrow["final_kraus_stiefel_err"],
        "params_M": params_m,
        "active_dense_params_M": active_m,
        "evals": evals_list,
    }
    card = update_model_card_telemetry(card, parsed_for_card)
    card["run_tier"] = unified_tier
    card["telemetry"]["quantum_observables"].update(
        {
            "purity": rrow["mean_purity"],
            "von_neumann_entropy": rrow["mean_von_neumann_entropy"],
            "eff_rank": rrow["final_eff_rank"],
            "kraus_stiefel_err": rrow["final_kraus_stiefel_err"],
            "mcweeny_residual": rrow["final_mcweeny_residual"],
        }
    )

    cat_entry: dict[str, Any] = {
        "key": rk,
        "run_key": rk,
        "repo": MODULAR_REPO_NAME,
        "source_tier": source_tier,
        "session": "modular_a100_or_local",
        "label": f"[{wave_id}] {rk} ({source_tier})",
        "short_label": f"[{wave_id}] {rk}",
        "color": color,
        "accel": "NVIDIA A100 / Local RTX 5060 Ti",
        "kind": "gpu",
        "wave": f"{wave_id} ({source_tier})",
        "wave_id": wave_id,
        "wave_num": wave_num,
        "arch_family": str(rrow["arch_family"] or "multi_register_ensemble"),
        "run_tier": unified_tier,
        "task_domain": source_tier,
        "hypothesis_intent": hyp_intent,
        "status": status,
        "run_state": status,
        "completed": completed,
        "ps_alive": False,
        "boot_status": "Completed" if completed else status.capitalize(),
        "params_M": round(params_m, 4),
        "active_dense_params_M": round(active_m, 4),
        "seed_dim": embed_dim,
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "d_ff": f"M_reg (L={num_layers}, d={embed_dim})",
        "readout_type": "Sequential Lüders / Born",
        "optimizer_mode": "stiefel_muon",
        "schedule": "WSD",
        "target_tokens_M": target_tok_m,
        "live_tokens_M": float(rrow["live_tokens_M"] or 0.0),
        "last_eval_tokens_M": float(last_ev.get("tokens_M") or rrow["live_tokens_M"] or 0.0),
        "current_step": int(rrow["current_step"] or 0),
        "total_steps": int(rrow["total_steps"] or 0),
        "progress_pct": 100.0 if completed else float(rrow["progress_pct"] or 0.0),
        "best_val_ce": round(best_ce, 4) if best_ce is not None else None,
        "best_val_ppl": _safe_ppl(best_ce),
        "best_top1": best_top1,
        "best_top5": float(last_ev.get("top5_acc") or 0.0) if last_ev else None,
        "best_eval_state": str(rrow["best_eval_state"] or "hot"),
        "best_state": str(rrow["best_eval_state"] or "hot"),
        "latest_hot_val_ce": rrow["latest_hot_val_ce"],
        "hot_val_ce": rrow["latest_hot_val_ce"],
        "latest_fast_ema_val_ce": rrow["latest_fast_ema_val_ce"],
        "fast_ema_val_ce": rrow["latest_fast_ema_val_ce"],
        "latest_slow_ema_val_ce": rrow["latest_slow_ema_val_ce"],
        "slow_ema_val_ce": rrow["latest_slow_ema_val_ce"],
        "latest_thermal_gap": rrow["latest_thermal_gap"],
        "thermal_gap": rrow["latest_thermal_gap"],
        "official_10m_val_ce": round(off_ce, 4) if off_ce is not None else None,
        "official_10m_val_ppl": _safe_ppl(off_ce),
        "official_10m_top1_acc": off_top1,
        "mean_purity": rrow["mean_purity"],
        "purity": rrow["mean_purity"],
        "mean_von_neumann_entropy": rrow["mean_von_neumann_entropy"],
        "mean_entropy": rrow["mean_von_neumann_entropy"],
        "final_kraus_stiefel_err": rrow["final_kraus_stiefel_err"],
        "final_mcweeny_residual": rrow["final_mcweeny_residual"],
        "mean_mcweeny_residual": rrow["final_mcweeny_residual"],
        "final_eff_rank": rrow["final_eff_rank"],
        "final_r_eff": rrow["final_eff_rank"],
        "sharp_eff_rank": rrow["final_eff_rank"],
        "final_iso_err": rrow["final_kraus_stiefel_err"],
        "kraus_stiefel_err": rrow["final_kraus_stiefel_err"],
        "avg_tok_per_s": avg_tps,
        "wall_min": wall_min,
        "timestamp": float(rrow["updated_at"] or 0.0),
        "date_str": datetime.fromtimestamp(float(rrow["updated_at"] or 0.0), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if rrow["updated_at"]
        else "",
        "pareto_frontier": bool(rrow["pareto_frontier"]),
        "obsolete": bool(rrow["obsolete"]),
        "obsolete_reason": str(rrow["obsolete_reason"] or ""),
        "default_visible": not bool(rrow["obsolete"]),
        "evals": evals_list,
        "steps": steps_list,
        "model_card": card,
    }
    return cat_entry, card


def sync_modular_sqlite_db(
    target_db: Any,
    modular_db_path: Path = DEFAULT_MODULAR_DB_PATH,
    *,
    cards_dir: Path | None = None,
) -> dict[str, Any]:
    """Import all runs, evals, steps, and `quantum_block_diagnostics` from `quantum_dl_modular` read-only."""
    src_path = Path(modular_db_path).resolve()
    if not src_path.exists():
        return {"skipped": True, "reason": f"Missing modular DB: {src_path}", "runs_imported": 0}

    eff_cards_dir = cards_dir if cards_dir is not None else (src_path.parent / "model_cards")
    src_conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    src_conn.row_factory = sqlite3.Row
    try:
        run_rows = src_conn.execute("SELECT * FROM runs ORDER BY run_key ASC").fetchall()
        evals_by_run: dict[str, list[sqlite3.Row]] = {}
        for er in src_conn.execute("SELECT * FROM run_evals ORDER BY run_key ASC, eval_idx ASC").fetchall():
            evals_by_run.setdefault(str(er["run_key"]), []).append(er)

        steps_by_run: dict[str, list[sqlite3.Row]] = {}
        for sr in src_conn.execute("SELECT * FROM run_steps ORDER BY run_key ASC, step ASC").fetchall():
            steps_by_run.setdefault(str(sr["run_key"]), []).append(sr)

        diag_rows = src_conn.execute(
            "SELECT run_key, step, block_index, block_type, purity, entropy, eff_rank, "
            "cptp_stiefel_err, mcweeny_residual, trace_err FROM quantum_block_diagnostics"
        ).fetchall()
    finally:
        src_conn.close()

    runs_imported = 0
    evals_imported = 0
    steps_imported = 0
    main_count = 0
    micro_count = 0

    with target_db._lock:
        cur = target_db._conn.cursor()
        for rrow in run_rows:
            rk = str(rrow["run_key"])
            cat_entry, card = _convert_modular_run(
                rrow,
                evals_by_run.get(rk, []),
                steps_by_run.get(rk, []),
                eff_cards_dir if eff_cards_dir.exists() else None,
            )
            target_db._upsert_run_locked(cur, cat_entry, model_card=card)
            runs_imported += 1
            evals_imported += len(cat_entry["evals"])
            steps_imported += len(cat_entry["steps"])
            if cat_entry["run_tier"] == "micro_verification":
                micro_count += 1
            else:
                main_count += 1

        diag_tuples = [
            (
                str(d["run_key"]),
                int(d["step"]),
                int(d["block_index"]),
                str(d["block_type"]),
                float(d["purity"]),
                float(d["entropy"]),
                float(d["eff_rank"]),
                float(d["cptp_stiefel_err"]),
                float(d["mcweeny_residual"]),
                float(d["trace_err"]),
            )
            for d in diag_rows
        ]
        if diag_tuples:
            cur.executemany(
                """
                INSERT OR REPLACE INTO quantum_block_diagnostics (
                    run_key, step, block_index, block_type, purity,
                    entropy, eff_rank, cptp_stiefel_err, mcweeny_residual, trace_err
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                diag_tuples,
            )
        target_db._conn.commit()

    target_db.recompute_pareto_and_obsolete()
    return {
        "skipped": False,
        "modular_db_path": str(src_path),
        "runs_imported": runs_imported,
        "evals_imported": evals_imported,
        "steps_imported": steps_imported,
        "block_diagnostics_imported": len(diag_tuples),
        "main_benchmark_count": main_count,
        "micro_verification_count": micro_count,
    }
