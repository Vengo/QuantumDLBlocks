"""Fleet polling, hardware telemetry, and snapshot aggregation for QuantumDLBlocks & quantum_dl_modular.

Extracted from ``scripts/monitor_colab_runs.py`` during Milestone M3. Supports:
- Thread-safe Colab GPU/TPU fleet polling (skipping unassigned VMs so idle VMs never wake),
- Local GPU / Haliax-XLA telemetry,
- Merging disk manifests/logs/ModelCards with unified SQLite state (including ``quantum_dl_modular``
  synced and ingested runs),
- ``QDL_DATA_DIR`` override for slim cloud container deployments.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from typing import Any

from qdlblocks.benchmarks.colab_poller import (
    KNOWN_COLAB_SESSION_CANDIDATES,
    _poll_assigned_sessions,
    _reset_single_session_token,
    _resolve_colab_bin,
    collect_haliax_xla_telemetry,
    fetch_colab_fleet_member,
    get_lan_ip,
    query_colab_account_status,
    query_local_gpu_hw,
    stop_colab_sessions,
)
from qdlblocks.benchmarks.db import (
    DEFAULT_DB_PATH,
    BenchmarkSQLiteDB,
    backfill_micro_verifications,
)
from qdlblocks.benchmarks.db_unified import canonical_repo_name
from qdlblocks.benchmarks.fleet_specs import (
    BASELINE_20M_5EP_EVALS,
    BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
    DEFAULT_OBSOLETE_KEYS,
    FLEET_SPECS,
    NANOGPT_SPEEDRUN_MINUTES,
    NANOGPT_SPEEDRUN_VAL_CE,
    NANOGPT_SPEEDRUN_VAL_PPL,
    SLOWRUN_RECORD_VAL_CE,
    SLOWRUN_RECORD_VAL_PPL,
    TPU_V5E_BF16_PEAK_TFLOPS,
)
from qdlblocks.benchmarks.log_parser import (
    CatalogEntrySpec,
    build_catalog_entry,
    parse_log_metrics,
)
from qdlblocks.benchmarks.model_card import (
    DEFAULT_CONFIGS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_LIVE_LOGS_DIR,
    DEFAULT_MODEL_CARDS_DIR,
    REPO_ROOT,
    DynamicWaveRegistry,
    build_model_card_from_manifest_entry,
    infer_wave_id_and_num,
    resolve_data_dir,
    save_model_card_atomic,
    update_model_card_telemetry,
)

ROOT = REPO_ROOT
DATA_ROOT = DEFAULT_DATA_DIR
LIVE_DIR = DEFAULT_LIVE_LOGS_DIR
CONFIGS_DIR = DEFAULT_CONFIGS_DIR
MODEL_CARDS_DIR = DEFAULT_MODEL_CARDS_DIR

_SERVER_START_TIME = time.time()

DEFAULT_VIS_KEYS: set[str] = {
    "w2_gpu_seed1024",
    "w2_gpu_seed384",
    "w2_gpu_adapter256",
    "w2_gpu_adapter384",
    "w2_gpu_seed512",
    "hyp_gpu_exp03",
    "w2_gpu_frame256",
}
PRIMARY_COLAB_SESSIONS: list[str] = [
    "gpu_g4_w6_1",
    "gpu_g4_w6_2",
    "gpu_g4_w6_3",
    "gpu_a100_w6_1",
    "gpu_a100_w6_2",
]
STALE_LOG_SEC = 300.0


def _resolve_obsolete_for_run(
    rk: str,
    card: dict[str, Any],
    run_state: str,
    saved_prefs: dict[str, Any],
) -> tuple[bool, str, str]:
    """Determine obsolete flag, reason, and timestamp honoring explicit user overrides first."""
    obsolete_map = {str(k): bool(v) for k, v in (saved_prefs.get("obsoleteMap") or {}).items()}
    obsolete_reasons = {str(k): str(v) for k, v in (saved_prefs.get("obsoleteReasons") or {}).items()}
    explicit_keys = {str(k) for k in (saved_prefs.get("explicitObsoleteKeys") or [])}
    if rk in obsolete_map:
        is_obs = bool(obsolete_map[rk])
    elif rk in explicit_keys and card.get("obsolete") is not None:
        is_obs = bool(card.get("obsolete"))
    else:
        is_obs = (rk in DEFAULT_OBSOLETE_KEYS) or (run_state == "OOM_CRASH")
    if is_obs:
        rsn = (
            obsolete_reasons.get(rk)
            or str(card.get("obsolete_reason") or "")
            or DEFAULT_OBSOLETE_KEYS.get(rk, "OOM crash" if run_state == "OOM_CRASH" else "Marked obsolete")
        )
        obs_at = str(card.get("obsolete_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    else:
        rsn = ""
        obs_at = ""
    return is_obs, rsn, obs_at


def _session_run_priority(row: dict[str, Any]) -> tuple[float, float, float]:
    """Sort key picking the highest-priority active or historical run for a GPU/TPU session."""
    st = str(row.get("run_state") or "IDLE").upper()
    if st in ("RUNNING", "COMPILING"):
        state_prio = 2.0
    elif st == "COMPLETED" or row.get("best_val_ce") is not None or int(row.get("current_step") or 0) > 0:
        state_prio = 1.0
    else:
        state_prio = 0.0
    return (state_prio, float(row.get("wave_num", 0.0)), float(row.get("timestamp", 0.0)))


def _collect_historical_baselines(
    live_logs_dir: Path,
    model_cards_dir: Path,
    saved_prefs: dict[str, Any],
    include_historical_specs: bool,
) -> tuple[list[dict[str, Any]], set[str], dict[str, dict[str, Any]]]:
    """Load the 5 Plan-001 historical baseline runs used in snapshot comparisons."""
    g3_path = live_logs_dir / "gpu_100M.log"
    if include_historical_specs and not g3_path.exists() and (ROOT / ".cache" / "gpu_100M_3ep.log").exists():
        g3_path = ROOT / ".cache" / "gpu_100M_3ep.log"
    g5_path = live_logs_dir / "gpu_100M_5ep.log"
    t3_path = live_logs_dir / "tpu_100M.log"
    g_wsd_path = live_logs_dir / "gpu_wsd_mtp.log"
    t_wsd_path = live_logs_dir / "tpu_wsd_mtp.log"

    r_gpu_3ep = parse_log_metrics(
        g3_path.read_text() if g3_path.exists() else "",
        BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
        311469.0,
        log_mtime=g3_path.stat().st_mtime if g3_path.exists() else 1792270000.0,
        ps_alive=False,
    )
    r_gpu_5ep = parse_log_metrics(
        g5_path.read_text() if g5_path.exists() else "",
        BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
        311469.0,
        log_mtime=g5_path.stat().st_mtime if g5_path.exists() else 1792271000.0,
        ps_alive=False,
    )
    r_tpu_3ep = parse_log_metrics(
        t3_path.read_text() if t3_path.exists() else "",
        TPU_V5E_BF16_PEAK_TFLOPS,
        122072.0,
        log_mtime=t3_path.stat().st_mtime if t3_path.exists() else 1792270500.0,
        ps_alive=False,
    )
    r_gpu_wsd = parse_log_metrics(
        g_wsd_path.read_text() if g_wsd_path.exists() else "",
        BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
        275000.0,
        log_mtime=g_wsd_path.stat().st_mtime if g_wsd_path.exists() else 1792275000.0,
        ps_alive=False,
    )
    r_tpu_wsd = parse_log_metrics(
        t_wsd_path.read_text() if t_wsd_path.exists() else "",
        TPU_V5E_BF16_PEAK_TFLOPS,
        118000.0,
        log_mtime=t_wsd_path.stat().st_mtime if t_wsd_path.exists() else 1792274500.0,
        ps_alive=False,
    )
    raw_baselines = {
        "gpu_3ep": r_gpu_3ep,
        "gpu_5ep": r_gpu_5ep,
        "tpu_3ep": r_tpu_3ep,
        "gpu_wsd_mtp": r_gpu_wsd,
        "tpu_wsd_mtp": r_tpu_wsd,
    }
    catalog: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    if not include_historical_specs:
        return catalog, seen_keys, raw_baselines

    explicit_keys = {str(k) for k in (saved_prefs.get("explicitObsoleteKeys") or [])}
    obsolete_map = {str(k): bool(v) for k, v in (saved_prefs.get("obsoleteMap") or {}).items()}
    baseline_defs = [
        (
            "gpu_5ep",
            r_gpu_5ep,
            "Baseline GPU Cosine 5-Epoch (500M tok, D_seed=128)",
            "Baseline G4 5-Ep (500M, D128)",
            "#3fb950",
            "G4 (RTX PRO 6000 Blackwell)",
            "gpu",
            False,
            "--backend cuda --architecture quantum_born --epochs 5 --num-shards 1 --schedule cosine --seed-dim 128",
        ),
        (
            "gpu_3ep",
            r_gpu_3ep,
            "Baseline GPU Cosine 3-Epoch (300M tok, D_seed=128)",
            "Baseline G4 3-Ep (300M, D128)",
            "#58a6ff",
            "G4 (RTX PRO 6000 Blackwell)",
            "gpu",
            False,
            "--backend cuda --architecture quantum_born --epochs 3 --num-shards 1 --schedule cosine --seed-dim 128",
        ),
        (
            "gpu_wsd_mtp",
            r_gpu_wsd,
            "Baseline GPU WSD + Dense MTP=3 5-Epoch (500M tok, D_seed=128)",
            "Baseline G4 WSD+Dense MTP=3 (500M)",
            "#79c0ff",
            "G4 (RTX PRO 6000 Blackwell)",
            "gpu",
            False,
            "--backend cuda --architecture quantum_born --epochs 5 --num-shards 1 --schedule wsd --mtp-horizons 3 --seed-dim 128",
        ),
        (
            "tpu_3ep",
            r_tpu_3ep,
            "Baseline TPU v5e-1 Cosine 3-Epoch (300M tok, D_seed=128)",
            "Baseline TPU 3-Ep (300M, D128)",
            "#d2a8ff",
            "Cloud TPU v5e-1",
            "tpu",
            False,
            "--backend tpu --architecture quantum_born --epochs 3 --num-shards 1 --schedule cosine --seed-dim 128",
        ),
        (
            "tpu_wsd_mtp",
            r_tpu_wsd,
            "Baseline TPU v5e-1 WSD + Dense MTP=3 3-Epoch (300M tok, D_seed=128)",
            "Baseline TPU WSD+Dense MTP=3 (300M)",
            "#ff7b72",
            "Cloud TPU v5e-1",
            "tpu",
            False,
            "--backend tpu --architecture quantum_born --epochs 3 --num-shards 1 --schedule wsd --mtp-horizons 3 --seed-dim 128",
        ),
    ]
    for b_key, b_obj, b_lbl, b_short, b_col, b_acc, b_kind, b_vis, b_cli in baseline_defs:
        seen_keys.add(b_key)
        existing_b_card: dict[str, Any] = {}
        b_disk_path = model_cards_dir / f"{b_key}.json"
        if b_disk_path.exists():
            try:
                existing_b_card = json.loads(b_disk_path.read_text(encoding="utf-8"))
            except Exception:
                existing_b_card = {}
        b_card = build_model_card_from_manifest_entry(
            {
                "key": b_key,
                "session": b_key,
                "kind": b_kind,
                "accel": b_acc,
                "label": b_lbl,
                "short_label": b_short,
                "color": b_col,
                "cli_args": b_cli,
                "default_visible": b_vis,
                "obsolete": existing_b_card.get("obsolete", True),
                "obsolete_reason": existing_b_card.get("obsolete_reason", DEFAULT_OBSOLETE_KEYS.get(b_key, "")),
                "obsolete_at": existing_b_card.get("obsolete_at", ""),
            },
            wave_id="Baseline",
            wave_description="Baseline (Single-Shard Multi-Epoch Controls)",
            plan_id="EXPERIMENT_PLAN_001",
        )
        b_card = update_model_card_telemetry(b_card, b_obj)
        is_obs, obs_rsn, obs_at = _resolve_obsolete_for_run(b_key, b_card, str(b_obj.get("run_state", "")), saved_prefs)
        b_card["obsolete"] = is_obs
        b_card["obsolete_reason"] = obs_rsn
        b_card["obsolete_at"] = obs_at
        b_obj["obsolete"] = is_obs
        b_obj["obsolete_reason"] = obs_rsn
        b_obj["obsolete_at"] = obs_at
        b_obj["explicit_user_override"] = bool(b_key in explicit_keys or b_key in obsolete_map)
        save_model_card_atomic(b_card, model_cards_dir)
        catalog.append(
            build_catalog_entry(
                CatalogEntrySpec(
                    key=b_key,
                    label=b_lbl,
                    short_label=b_short,
                    color=b_col,
                    accel=b_acc,
                    kind=b_kind,
                    wave="Baseline",
                    default_visible=False if is_obs else b_vis,
                    wave_id="Baseline",
                    repo="QuantumDLBlocks",
                ),
                b_obj,
                model_card=b_card,
            )
        )
    return catalog, seen_keys, raw_baselines


def _discover_local_edu_jsons(
    live_logs_dir: Path,
    model_cards_dir: Path,
    saved_prefs: dict[str, Any],
    seen_catalog_keys: set[str],
    fleet_runs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Discover local Waves 18-29 JSON results inside ``live_logs_dir`` not in manifests."""
    discovered: list[dict[str, Any]] = []
    if not live_logs_dir.exists():
        return discovered
    for jpath in sorted(live_logs_dir.glob("w[12][0-9]_*_results.json")):
        rk = jpath.name[: -len("_results.json")]
        if not rk or rk in seen_catalog_keys:
            continue
        try:
            res_json_local = json.loads(jpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        seen_catalog_keys.add(rk)
        lpath = live_logs_dir / f"{rk}.log"
        ltxt = lpath.read_text(encoding="utf-8", errors="replace") if lpath.exists() else ""
        mtime_val = jpath.stat().st_mtime
        parsed_local = parse_log_metrics(ltxt, 45.0, 24000.0, res_json_local, log_mtime=mtime_val, ps_alive=False)
        wid_loc, wnum_loc = infer_wave_id_and_num(rk, rk)
        wlbl_loc = f"Wave {int(wnum_loc)}"
        card_p = model_cards_dir / f"{rk}.json"
        loc_card: dict[str, Any] = {}
        if card_p.exists():
            try:
                loc_card = json.loads(card_p.read_text(encoding="utf-8"))
            except Exception:
                loc_card = {}
        if not loc_card:
            loc_card = build_model_card_from_manifest_entry(
                {
                    "key": rk,
                    "session": "local_rtx5060ti",
                    "kind": "gpu",
                    "accel": "Local RTX 5060 Ti (16GB)",
                    "label": rk,
                    "short_label": rk,
                    "cli_args": f"--backend cuda --architecture quantum_born --embed-dim {parsed_local['embed_dim']} --num-layers {parsed_local['num_layers']}",
                },
                wave_id=wid_loc,
                wave_description=f"{wlbl_loc} Local FineWeb-Edu / Wavelet-Cholesky",
                plan_id=f"EXPERIMENT_PLAN_{int(wnum_loc) + 16:03d}",
            )
        loc_card = update_model_card_telemetry(loc_card, parsed_local)
        is_obs, obs_rsn, obs_at = _resolve_obsolete_for_run(
            rk, loc_card, str(parsed_local.get("run_state", "")), saved_prefs
        )
        loc_card["obsolete"] = is_obs
        loc_card["obsolete_reason"] = obs_rsn
        loc_card["obsolete_at"] = obs_at
        parsed_local["obsolete"] = is_obs
        parsed_local["obsolete_reason"] = obs_rsn
        parsed_local["obsolete_at"] = obs_at
        fleet_runs[rk] = parsed_local
        repo_loc = canonical_repo_name((res_json_local or {}).get("repo") or loc_card.get("repo") or "QuantumDLBlocks")
        discovered.append(
            build_catalog_entry(
                CatalogEntrySpec(
                    key=rk,
                    label=str(loc_card.get("label") or rk),
                    short_label=str(loc_card.get("short_label") or rk),
                    color=str(loc_card.get("color") or "#00f2fe"),
                    accel="Local RTX 5060 Ti",
                    kind="gpu",
                    wave=wlbl_loc,
                    default_visible=not is_obs,
                    wave_id=wid_loc,
                    repo=repo_loc,
                ),
                parsed_local,
                model_card=loc_card,
            )
        )
    return discovered


def _partition_catalogs(
    db_snap: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition merged DB catalog rows across the 3 UI tabs without misrouting modular flagships."""
    main_catalog: list[dict[str, Any]] = []
    fineweb_edu_catalog: list[dict[str, Any]] = []
    micro_catalog: list[dict[str, Any]] = []
    seen_part_keys: set[str] = set()
    sources = (
        ("edu", list(db_snap.get("fineweb_edu_catalog", []))),
        ("main", list(db_snap.get("runs_catalog", []))),
        ("micro", list(db_snap.get("micro_runs_catalog", []))),
    )
    for src_tag, src_list in sources:
        for item in src_list:
            rk = str(item.get("key") or item.get("run_key") or "").strip()
            if not rk or rk in seen_part_keys:
                continue
            seen_part_keys.add(rk)
            rk_low = rk.lower()
            mc_it = item.get("model_card") if isinstance(item.get("model_card"), dict) else {}
            repo_it = canonical_repo_name(item.get("repo") or mc_it.get("repo") or "QuantumDLBlocks").lower()
            td_it = str(item.get("task_domain") or mc_it.get("task_domain") or "").lower()
            rt_it = str(item.get("run_tier") or mc_it.get("run_tier") or "").lower()
            is_vision_it = any(v in rk_low for v in ("cifar100", "1000class", "imagenet1k")) or td_it == "vision_ablation"
            if repo_it == "quantum_dl_modular":
                if is_vision_it or rt_it == "micro_verification" or td_it == "micro_verification":
                    micro_catalog.append(item)
                elif rt_it == "fineweb_edu" or td_it == "fineweb_edu_local":
                    fineweb_edu_catalog.append(item)
                else:
                    main_catalog.append(item)
                continue

            is_w18_29_it = bool(re.match(r"^w(1[89]|2\d)_", rk_low)) and not is_vision_it
            if is_vision_it:
                micro_catalog.append(item)
            elif is_w18_29_it or td_it == "fineweb_edu_local" or rt_it == "fineweb_edu" or src_tag == "edu":
                fineweb_edu_catalog.append(item)
            elif src_tag == "micro" or rt_it == "micro_verification" or td_it == "micro_verification":
                micro_catalog.append(item)
            else:
                main_catalog.append(item)

    fineweb_edu_catalog.sort(
        key=lambda r: (
            1 if r.get("obsolete") else 0,
            r.get("best_val_ce") is None,
            float(r["best_val_ce"]) if r.get("best_val_ce") is not None else 999.0,
            -float(r.get("wave_num", 0.0)),
        )
    )
    return main_catalog, fineweb_edu_catalog, micro_catalog


def _build_colab_session_rows(
    catalog: list[dict[str, Any]],
    session_targets: dict[str, dict[str, Any]],
    fleet_hw: dict[str, dict[str, Any]],
    assigned_sessions: set[str],
) -> list[dict[str, Any]]:
    """Build per-VM hardware + active run status rows for Colab Monitor cards."""
    sessions_order = list(PRIMARY_COLAB_SESSIONS)
    for s_extra in session_targets:
        if s_extra not in sessions_order and (s_extra.startswith("gpu_") or s_extra.startswith("tpu_")):
            if s_extra in fleet_hw or any(
                r.get("session") == s_extra and r.get("run_state") in ("RUNNING", "COMPILING") for r in catalog
            ):
                sessions_order.append(s_extra)

    rows: list[dict[str, Any]] = []
    for sess_id in sessions_order:
        sess_runs = [
            r
            for r in catalog
            if r.get("session") == sess_id
            and r.get("wave_id") != "Baseline"
            and r.get("run_tier") != "micro_verification"
        ]
        sess_runs.sort(key=_session_run_priority, reverse=True)
        act_r = sess_runs[0] if sess_runs else None
        queued_for_sess = [
            str(r["key"])
            for r in catalog
            if r.get("session") == sess_id
            and str(r.get("run_state") or "IDLE").upper() == "IDLE"
            and r.get("run_tier") == "main_benchmark"
        ]
        hw_info = fleet_hw.get(sess_id, {})
        default_vram_mib = 97887.0 if "g4" in sess_id else 81920.0
        default_dev = "NVIDIA RTX PRO 6000 Blackwell (96GB)" if "g4" in sess_id else "NVIDIA A100-SXM4-80GB"
        rows.append(
            {
                "session": sess_id,
                "device": str(hw_info.get("device") or (act_r.get("accel") if act_r else default_dev)),
                "gpu_util_pct": round(float(hw_info.get("gpu_util_pct", 0.0)), 1),
                "mem_bw_util_pct": round(float(hw_info.get("mem_bw_util_pct", 0.0)), 1),
                "vram_used_gib": round(float(hw_info.get("vram_used_mib", 0.0)) / 1024.0, 2),
                "vram_total_gib": round(float(hw_info.get("vram_total_mib", default_vram_mib)) / 1024.0, 2),
                "power_w": round(float(hw_info.get("power_w", 0.0)), 1),
                "temp_c": round(float(hw_info.get("temp_c", 0.0)), 1),
                "ps_alive": bool(hw_info.get("ps", False) or (act_r and act_r.get("ps_alive", False))),
                "ps_cmd": str(hw_info.get("ps_cmd", "")),
                "vm_assigned": bool(sess_id in assigned_sessions),
                "queued_runs": queued_for_sess,
                "active_run_key": str(act_r["key"]) if act_r else "",
                "wave_id": str(act_r.get("wave_id", "")) if act_r else "",
                "short_label": str(act_r.get("short_label", "")) if act_r else "",
                "arch_family": str(act_r.get("arch_family", "quantum_born")) if act_r else "",
                "run_state": str(act_r.get("run_state", "IDLE")) if act_r else "IDLE",
                "boot_status": str(act_r.get("boot_status", "Idle")) if act_r else "Idle",
                "current_step": int(act_r.get("current_step", 0)) if act_r else 0,
                "total_steps": int(act_r.get("total_steps", 0)) if act_r else 0,
                "live_tokens_M": float(act_r.get("live_tokens_M", 0.0)) if act_r else 0.0,
                "target_tokens_M": float(act_r.get("target_tokens_M", 900.0)) if act_r else 900.0,
                "progress_pct": float(act_r.get("progress_pct", 0.0)) if act_r else 0.0,
                "avg_tok_per_s": float(act_r.get("avg_tok_per_s", 0.0)) if act_r else 0.0,
                "wall_min": float(act_r.get("wall_min", 0.0)) if act_r else 0.0,
                "eta_min": float(act_r.get("eta_min", 0.0)) if act_r else 0.0,
                "live_train_ce": act_r.get("live_train_ce") if act_r else None,
                "best_val_ce": act_r.get("best_val_ce") if act_r else None,
                "best_val_ppl": act_r.get("best_val_ppl") if act_r else None,
                "best_top1": act_r.get("best_top1") if act_r else None,
                "params_M": float(act_r.get("params_M", 0.0)) if act_r else 0.0,
                "num_layers": int(act_r.get("num_layers", 0)) if act_r else 0,
                "embed_dim": int(act_r.get("embed_dim", 0)) if act_r else 0,
                "seed_dim": int(act_r.get("seed_dim", 0)) if act_r else 0,
                "d_ff": str(act_r.get("d_ff", "")) if act_r else "",
                "color": str(act_r.get("color", "#58a6ff")) if act_r else "#58a6ff",
                "latest_log_line": str(act_r.get("latest_log_line", "")) if act_r else "",
                "history_runs_count": len(sess_runs),
            }
        )
    return rows


def collect_snapshot(
    skip_remote_poll: bool = False,
    configs_dir: Path = CONFIGS_DIR,
    model_cards_dir: Path = MODEL_CARDS_DIR,
    live_logs_dir: Path = LIVE_DIR,
    include_historical_specs: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Collect logs, manifests, Colab telemetry, and unified SQLite runs into one snapshot."""
    live_logs_dir.mkdir(parents=True, exist_ok=True)
    model_cards_dir.mkdir(parents=True, exist_ok=True)
    resolved_db_path = (
        db_path
        if db_path is not None
        else (
            (resolve_data_dir() / "benchmarks.db")
            if live_logs_dir == LIVE_DIR
            else (
                (live_logs_dir.parent / "benchmarks.db")
                if live_logs_dir.name == "live_logs"
                else (live_logs_dir / "benchmarks.db")
            )
        )
    )
    haliax_info = collect_haliax_xla_telemetry(live_logs_dir)
    local_gpu_hw = query_local_gpu_hw(skip_subprocess=skip_remote_poll)
    colab_account = query_colab_account_status(skip_subprocess=skip_remote_poll)
    assigned_sessions: set[str] = set(colab_account.get("assigned_sessions") or [])

    ui_prefs_file = live_logs_dir / "ui_prefs.json"
    saved_prefs: dict[str, Any] = {}
    if ui_prefs_file.exists():
        try:
            saved_prefs = json.loads(ui_prefs_file.read_text(encoding="utf-8"))
        except Exception:
            saved_prefs = {}
    explicit_obsolete_keys = {str(k) for k in (saved_prefs.get("explicitObsoleteKeys") or [])}
    obsolete_map = {str(k): bool(v) for k, v in (saved_prefs.get("obsoleteMap") or {}).items()}

    registry = DynamicWaveRegistry(
        configs_dir=configs_dir,
        model_cards_dir=model_cards_dir,
        live_logs_dir=live_logs_dir,
        historical_specs=FLEET_SPECS if include_historical_specs else [],
    )
    discovered_specs = registry.discover_all_specs(persist_cards=False)
    specs_by_key = {s["key"]: s for s in discovered_specs}

    fleet_hw: dict[str, dict[str, Any]] = {}
    if skip_remote_poll and (live_logs_dir / "latest_snapshot.json").exists():
        try:
            prev_snap_disk = json.loads((live_logs_dir / "latest_snapshot.json").read_text(encoding="utf-8"))
            if isinstance(prev_snap_disk.get("fleet_hw"), dict):
                fleet_hw = dict(prev_snap_disk["fleet_hw"])
        except Exception:
            fleet_hw = {}
    fleet_runs: dict[str, dict[str, Any]] = {}
    session_targets = registry.select_session_poll_targets(discovered_specs)
    ps_alive_by_key: dict[str, bool] = {}
    active_poll_keys: set[str] = {str(t["key"]) for t in session_targets.values()}
    if not skip_remote_poll:
        ps_alive_by_key, active_poll_keys = _poll_assigned_sessions(
            session_targets, specs_by_key, assigned_sessions, live_logs_dir, fleet_hw
        )

    local_ps_raw = ""
    if not skip_remote_poll:
        try:
            raw_lps = subprocess.getoutput("pgrep -af '[1]1_fineweb|[r]un_hyp|[r]un_w'")
            lps_lines = [
                ln.strip()
                for ln in raw_lps.splitlines()
                if ln.strip() and "pgrep" not in ln and "monitor_colab_runs" not in ln
            ]
            local_ps_raw = "\n".join(lps_lines)
            if local_gpu_hw:
                fleet_hw["local_rtx5060ti"] = {
                    **local_gpu_hw,
                    "ps": bool(lps_lines),
                    "ps_cmd": lps_lines[0][:160] if lps_lines else "",
                }
        except Exception:
            local_ps_raw = ""

    for spec in discovered_specs:
        sess = spec["session"]
        rkey = spec["key"]
        local_log = live_logs_dir / Path(spec["log"]).name
        local_json = live_logs_dir / Path(spec["json"]).name

        log_txt = local_log.read_text(encoding="utf-8", errors="replace") if local_log.exists() else ""
        res_json = None
        if local_json.exists():
            try:
                res_json = json.loads(local_json.read_text(encoding="utf-8"))
            except Exception:
                res_json = None
        json_explicit_done = (
            bool(res_json.get("completed", False)) if isinstance(res_json, dict) and "completed" in res_json else False
        )
        local_tail_done = any("COMPLETED" in ln for ln in [x.strip() for x in log_txt.splitlines() if x.strip()][-5:])
        already_done = local_tail_done or json_explicit_done
        log_mtime = local_log.stat().st_mtime if local_log.exists() else time.time()
        is_stale_log = local_log.exists() and (time.time() - log_mtime) > STALE_LOG_SEC

        is_local_sess = sess.startswith("local") or ("RTX 5060" in str(spec.get("accel", "")))
        if already_done:
            ps_alive_for_run = False
        elif rkey in ps_alive_by_key:
            ps_alive_for_run = ps_alive_by_key[rkey]
        elif is_local_sess and local_ps_raw:
            ps_alive_for_run = (rkey in local_ps_raw) or (
                not is_stale_log and any(k in local_ps_raw for k in ("run_wave", "11_fineweb"))
            )
        else:
            ps_alive_for_run = False

        has_local_evidence = bool(log_txt.strip() or res_json)
        if already_done or not has_local_evidence:
            eff_ps_alive: bool | None = False
        elif ps_alive_for_run:
            eff_ps_alive = True
        elif (not is_local_sess and rkey not in active_poll_keys) or is_stale_log or skip_remote_poll:
            eff_ps_alive = False
        else:
            eff_ps_alive = False

        parsed = parse_log_metrics(
            log_txt,
            spec["peak_tflops"],
            spec["default_tps"],
            res_json,
            log_mtime=log_mtime,
            ps_alive=eff_ps_alive,
        )
        prev_card = spec.get("model_card", {})
        mc_dab = prev_card.get("data_and_batch", {})
        if mc_dab.get("target_tokens_M"):
            parsed["target_tokens_M"] = float(mc_dab["target_tokens_M"])
        elif "_900m_" in rkey:
            parsed["target_tokens_M"] = 900.0
        mc_tel = prev_card.get("telemetry", {})
        if prev_card.get("repo") and (not res_json or not (isinstance(res_json, dict) and res_json.get("repo"))):
            parsed["repo"] = canonical_repo_name(prev_card["repo"])
        if parsed.get("best_val_ce") is None and mc_tel.get("best_val_ce") is not None:
            parsed["best_val_ce"] = mc_tel["best_val_ce"]
            parsed["best_val_ppl"] = mc_tel.get("best_val_ppl")
            parsed["best_top1"] = mc_tel.get("best_top1")
            parsed["best_top5"] = mc_tel.get("best_top5")
        if mc_tel.get("run_state") == "COMPLETED" and not parsed.get("completed"):
            parsed["completed"] = True
            parsed["run_state"] = "COMPLETED"
            parsed["ps_alive"] = False
            parsed["progress_pct"] = 100.0
        if not has_local_evidence and not ps_alive_for_run:
            if mc_tel.get("run_state") and mc_tel["run_state"] not in ("IDLE", "STOPPED", "RUNNING", "COMPILING"):
                parsed["run_state"] = mc_tel["run_state"]
            elif mc_tel.get("run_state") in ("RUNNING", "COMPILING"):
                parsed["run_state"] = (
                    "STOPPED"
                    if (
                        mc_tel.get("current_step", 0)
                        or mc_tel.get("live_tokens_M", 0.0)
                        or mc_tel.get("best_val_ce") is not None
                    )
                    else "IDLE"
                )
            if mc_tel.get("wall_min"):
                parsed["wall_min"] = float(mc_tel["wall_min"])
            if mc_tel.get("avg_tok_per_s"):
                parsed["avg_tok_per_s"] = float(mc_tel["avg_tok_per_s"])

        parsed["status"] = parsed["run_state"]
        parsed["session"] = sess
        parsed["accel"] = spec["accel"]
        parsed["label"] = spec["label"]
        parsed["short_label"] = spec["short_label"]
        parsed["color"] = spec["color"]
        prev_tel = prev_card.get("telemetry")
        prev_params = prev_card.get("architecture", {}).get("params_M")
        prev_obs = prev_card.get("obsolete")
        prev_obs_rsn = prev_card.get("obsolete_reason")
        updated_card = update_model_card_telemetry(prev_card, parsed)
        updated_card["status"] = parsed["run_state"]
        is_obs, obs_rsn, obs_at = _resolve_obsolete_for_run(
            rkey, updated_card, str(parsed.get("run_state", "")), saved_prefs
        )
        updated_card["obsolete"] = is_obs
        updated_card["obsolete_reason"] = obs_rsn
        updated_card["obsolete_at"] = obs_at
        parsed["obsolete"] = is_obs
        parsed["obsolete_reason"] = obs_rsn
        parsed["obsolete_at"] = obs_at
        parsed["explicit_user_override"] = bool(rkey in explicit_obsolete_keys or rkey in obsolete_map)
        spec["model_card"] = updated_card
        card_disk_path = model_cards_dir / f"{rkey}.json"
        if (
            not card_disk_path.exists()
            or updated_card.get("telemetry") != prev_tel
            or updated_card.get("architecture", {}).get("params_M") != prev_params
            or updated_card.get("obsolete") != prev_obs
            or updated_card.get("obsolete_reason") != prev_obs_rsn
        ):
            save_model_card_atomic(updated_card, model_cards_dir)
        fleet_runs[rkey] = parsed

    gpu_hw = fleet_hw.get("gpu_slowrun") or fleet_hw.get("gpu_exp01") or {
        "device": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "gpu_util_pct": 99.0,
        "mem_bw_util_pct": 59.0,
        "vram_used_mib": 25871.0,
        "vram_total_mib": 97887.0,
        "power_w": 525.5,
        "temp_c": 76.0,
        "clock_mhz": 2392.0,
    }
    tpu_hw = fleet_hw.get("tpu_slowrun") or fleet_hw.get("tpu_exp01") or {
        "device": "Google Cloud TPU v5e-1 (16 GB HBM2e)",
        "hbm_used_bytes": 5760612352,
        "hbm_total_bytes": 16909336064,
        "mxu_duty_cycle_pct": 100.0,
    }

    catalog, seen_catalog_keys, raw_baselines = _collect_historical_baselines(
        live_logs_dir, model_cards_dir, saved_prefs, include_historical_specs
    )

    for spec in discovered_specs:
        rk = spec["key"]
        if rk in seen_catalog_keys:
            continue
        seen_catalog_keys.add(rk)
        robj = fleet_runs[rk]
        wave_id = str(spec.get("wave_id", "W1"))
        wave_num = int(spec.get("wave_num", 1))
        wave_lbl = str(spec.get("wave_label") or f"Wave {wave_num}")
        is_obs = bool(robj.get("obsolete", spec.get("model_card", {}).get("obsolete", False)))
        is_default_vis = False if is_obs else bool(
            (rk in DEFAULT_VIS_KEYS)
            or (wave_num >= 3)
            or spec.get("default_visible", False)
            or (robj.get("run_state") in ("RUNNING", "COMPILING"))
        )
        short_disp = spec["short_label"]
        if not short_disp.startswith("[") and wave_id != "Baseline":
            short_disp = f"[{spec['session']}] {short_disp}"
        catalog.append(
            build_catalog_entry(
                CatalogEntrySpec(
                    key=rk,
                    label=spec["label"],
                    short_label=short_disp,
                    color=spec["color"],
                    accel=spec["accel"],
                    kind=spec["kind"],
                    wave=wave_lbl,
                    default_visible=is_default_vis,
                    wave_id=wave_id,
                    repo=canonical_repo_name(robj.get("repo") or spec.get("model_card", {}).get("repo") or "QuantumDLBlocks"),
                ),
                robj,
                model_card=spec["model_card"],
            )
        )

    catalog.extend(
        _discover_local_edu_jsons(live_logs_dir, model_cards_dir, saved_prefs, seen_catalog_keys, fleet_runs)
    )
    colab_sessions = _build_colab_session_rows(catalog, session_targets, fleet_hw, assigned_sessions)

    db = BenchmarkSQLiteDB(db_path=resolved_db_path)
    try:
        if configs_dir.exists():
            wave_manifests = sorted(
                configs_dir.glob("wave*_fleet.json"),
                key=lambda p: infer_wave_id_and_num(p.stem, p.stem)[1],
                reverse=True,
            )
            for wm in reversed(wave_manifests[:3]):
                try:
                    db.sync_queue_manifest(wm)
                except Exception:
                    pass
        cache_root = (
            live_logs_dir.parent
            if (live_logs_dir.parent / "hypothesis_experiments_019.json").exists()
            else (ROOT / ".cache")
        )
        if include_historical_specs or (live_logs_dir.parent / "hypothesis_experiments_019.json").exists():
            try:
                backfill_micro_verifications(db, cache_dir=cache_root, model_cards_dir=model_cards_dir)
            except Exception:
                pass

        db_snap = db.sync_snapshot(
            catalog=catalog,
            colab_sessions=colab_sessions,
            ui_prefs=saved_prefs,
            default_obsolete_reasons=DEFAULT_OBSOLETE_KEYS,
        )
    finally:
        db.close()

    main_catalog, fineweb_edu_catalog, micro_catalog = _partition_catalogs(db_snap)

    _backfill_fields = (
        "hot_val_ce",
        "fast_ema_val_ce",
        "slow_ema_val_ce",
        "best_state",
        "thermal_gap",
        "mean_mcweeny_residual",
        "mean_purity",
        "mean_entropy",
        "sharp_eff_rank",
        "kraus_stiefel_err",
        "official_10m_val_ce",
        "official_10m_val_ppl",
        "official_10m_top1_acc",
        "best_val_ce",
        "best_val_ppl",
        "best_top1",
        "best_top5",
        "live_val_ce",
        "live_val_ppl",
        "live_top1",
    )
    main_edu_keys = {str(x.get("key") or "") for x in (main_catalog + fineweb_edu_catalog) if x.get("key")}
    for item in main_catalog + fineweb_edu_catalog + micro_catalog:
        rk = str(item.get("key") or "")
        mc = item.get("model_card")
        if (
            isinstance(mc, dict)
            and rk
            and rk in main_edu_keys
            and canonical_repo_name(item.get("repo") or "QuantumDLBlocks") == "QuantumDLBlocks"
        ):
            disk_p = model_cards_dir / f"{rk}.json"
            if not disk_p.exists():
                save_model_card_atomic(mc, model_cards_dir)
            else:
                try:
                    on_disk = json.loads(disk_p.read_text(encoding="utf-8"))
                    if (
                        on_disk.get("pareto_frontier") != mc.get("pareto_frontier")
                        or on_disk.get("obsolete") != mc.get("obsolete")
                        or on_disk.get("obsolete_reason") != mc.get("obsolete_reason")
                    ):
                        save_model_card_atomic(mc, model_cards_dir)
                except Exception:
                    pass
        if rk in fleet_runs:
            fr = fleet_runs[rk]
            fr["pareto_frontier"] = bool(item.get("pareto_frontier", False))
            fr["obsolete"] = bool(item.get("obsolete", False))
            fr["obsolete_reason"] = str(item.get("obsolete_reason") or "")
            if not fr.get("evals") and item.get("evals"):
                fr["evals"] = list(item["evals"])
            if not fr.get("steps") and item.get("steps"):
                fr["steps"] = list(item["steps"])
            for fld in _backfill_fields:
                if fr.get(fld) is None and item.get(fld) is not None:
                    fr[fld] = item[fld]

    db_stats = dict(db_snap.get("db_stats") or {})
    repos_counts = db_snap.get("repos_counts") or db_stats.get("repos_counts") or {}
    block_diag_cnt = int(db_snap.get("block_diagnostics_count", db_stats.get("block_diagnostics_count", 0)) or 0)

    snapshot: dict[str, Any] = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "server_uptime_s": round(max(0.001, time.time() - _SERVER_START_TIME), 4),
        "lan_ip": get_lan_ip(),
        "gpu_hw": gpu_hw,
        "local_gpu_hw": local_gpu_hw,
        "tpu_hw": tpu_hw,
        "fleet_hw": fleet_hw,
        "colab_account": colab_account,
        "colab_sessions": db_snap["colab_sessions"],
        "session_queue": db_snap["session_queue"],
        "db_stats": db_stats,
        "repos_counts": repos_counts,
        "block_diagnostics_count": block_diag_cnt,
        "gpu_3ep": raw_baselines["gpu_3ep"],
        "gpu_5ep": raw_baselines["gpu_5ep"],
        "tpu_3ep": raw_baselines["tpu_3ep"],
        "gpu_wsd_mtp": raw_baselines["gpu_wsd_mtp"],
        "tpu_wsd_mtp": raw_baselines["tpu_wsd_mtp"],
        "gpu_20m_5ep": {"steps": [], "evals": BASELINE_20M_5EP_EVALS, "completed": True, "avg_tok_per_s": 311469.0},
        "haliax_xla": haliax_info,
        "runs_catalog": main_catalog,
        "fineweb_edu_catalog": fineweb_edu_catalog,
        "micro_runs_catalog": micro_catalog,
        "model_cards_count": len(main_catalog) + len(fineweb_edu_catalog) + len(micro_catalog),
        "saved_ui_prefs": saved_prefs,
        "targets": {
            "slowrun_ce": SLOWRUN_RECORD_VAL_CE,
            "slowrun_ppl": SLOWRUN_RECORD_VAL_PPL,
            "speedrun_ce": NANOGPT_SPEEDRUN_VAL_CE,
            "speedrun_ppl": NANOGPT_SPEEDRUN_VAL_PPL,
            "speedrun_min": NANOGPT_SPEEDRUN_MINUTES,
        },
    }
    snapshot.update(fleet_runs)
    snap_path = live_logs_dir / "latest_snapshot.json"
    snap_tmp = live_logs_dir / f".latest_snapshot.{os.getpid()}.{threading.get_ident()}.tmp"
    snap_tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    snap_tmp.replace(snap_path)
    return snapshot


def format_terminal_report(snap: dict[str, Any]) -> str:
    """Format a compact terminal status summary from a collected snapshot."""
    lines = [
        "=" * 124,
        f"QUANTUMDLBLOCKS ZERO-DOWNTIME COLAB FLEET & MODEL CARD MONITOR — Updated: {snap['updated_at']} (LAN: {snap.get('lan_ip')}:8765)",
        "=" * 124,
    ]
    fhw = snap.get("fleet_hw", {})
    catalog = snap.get("runs_catalog", [])
    lines.append("\n[GOOGLE COLAB GPU & TPU FLEET LIVE HARDWARE TELEMETRY]")
    seen_sessions: set[str] = set()
    sess_candidates = sorted(
        catalog,
        key=lambda r: (
            r.get("run_state") == "RUNNING",
            r.get("run_state") == "COMPILING",
            float(r.get("wave_num") or 0.0),
            float(r.get("timestamp") or 0.0),
        ),
        reverse=True,
    )
    for item in sess_candidates:
        sess = item.get("session", "")
        if not sess or sess in seen_sessions or item.get("wave_id") == "Baseline":
            continue
        seen_sessions.add(sess)
        hw = fhw.get(sess, {})
        b_stat = item.get("boot_status", "Idle")
        if item.get("kind") == "gpu":
            dev = hw.get("device", item.get("accel", "GPU"))
            u_gpu = hw.get("gpu_util_pct", 0.0)
            u_mem = hw.get("mem_bw_util_pct", 0.0)
            v_u = hw.get("vram_used_mib", 0.0) / 1024.0
            v_t = hw.get("vram_total_mib", 1.0) / 1024.0
            pwr = hw.get("power_w", 0.0)
            lines.append(
                f"  [{sess:<11}] {dev:<38} | SM:{u_gpu:3.0f}% | MemBW:{u_mem:3.0f}% | VRAM:{v_u:5.1f}/{v_t:5.1f} GiB | {pwr:5.1f}W | {b_stat}"
            )
        else:
            dev = hw.get("device", item.get("accel", "TPU"))
            mxu = hw.get("mxu_duty_cycle_pct", 100.0)
            h_u = hw.get("hbm_used_bytes", 0) / 1e9
            h_t = hw.get("hbm_total_bytes", 16.91e9) / 1e9
            lines.append(
                f"  [{sess:<11}] {dev:<38} | MXU Duty:{mxu:5.1f}% | HBM2e:{h_u:5.2f}/{h_t:5.2f} GB         | TPUv5e | {b_stat}"
            )

    lines.append("\n[WORLD-RECORD TARGET COMPARISONS (5,000,000-Token FineWeb Validation Set, V=50,304, T_val=512)]")
    lines.append(
        f"  * FineWeb 100M Slowrun World Record : {SLOWRUN_RECORD_VAL_CE:.3f} Val CE ({SLOWRUN_RECORD_VAL_PPL:.1f} PPL) on 100M Unique FineWeb Tokens"
    )
    lines.append(
        f"  * Modded-NanoGPT Speedrun Record    : {NANOGPT_SPEEDRUN_VAL_CE:.3f} Val CE ({NANOGPT_SPEEDRUN_VAL_PPL:.1f} PPL) in {NANOGPT_SPEEDRUN_MINUTES:.3f} min (39.9s)"
    )
    lines.append(
        "  Run Configuration                                      | Best Val CE | Val PPL | Wall Time | vs Slowrun (3.183) | vs Speedrun (3.280)"
    )
    lines.append(
        "  -------------------------------------------------------+-------------+---------+-----------+--------------------+--------------------"
    )
    obsolete_hidden = 0
    for item in catalog:
        if item.get("obsolete", False):
            obsolete_hidden += 1
            continue
        r_label = item.get("short_label", item["key"])[:54]
        r_key = item["key"]
        r_obj = snap.get(r_key, item)
        ev_list = [e for e in r_obj.get("evals", []) if e.get("epoch", 0) > 0 or e.get("tokens_M", 0) > 0]
        if not ev_list:
            st_list = r_obj.get("steps", [])
            if st_list:
                s_last = st_list[-1]
                lines.append(
                    f"  {r_label:<54} | (Step {s_last['step']:4d}) |   ---   | {s_last.get('elapsed_min', 0.0):8.2f}m | Train CE: {s_last['train_ce']:.4f}   | {s_last['tok_per_s']:,} tok/s"
                )
            else:
                b_st = r_obj.get("boot_status", "Idle")
                lines.append(
                    f"  {r_label:<54} | ({b_st[:9]:<9}) |   ---   |    0.00m | Model Card Ready   | 5M FineWeb Val Set"
                )
            continue
        best_ev = min(ev_list, key=lambda x: x["val_ce"])
        d_slow = best_ev["val_ce"] - SLOWRUN_RECORD_VAL_CE
        d_speed = best_ev["val_ce"] - NANOGPT_SPEEDRUN_VAL_CE
        lines.append(
            f"  {r_label:<54} |      {best_ev['val_ce']:6.4f} | {best_ev['val_ppl']:7.1f} | {best_ev.get('elapsed_min', 0.0):8.2f}m | "
            f"{d_slow:+18.4f} | {d_speed:+18.4f}"
        )
    if obsolete_hidden > 0:
        lines.append(
            f"  ({obsolete_hidden} obsolete/historical runs hidden — toggle '🗄️ Show Obsolete' in Web UI to inspect)"
        )

    lines.append("\n" + "=" * 124)
    return "\n".join(lines)


__all__ = [
    "CONFIGS_DIR",
    "DATA_ROOT",
    "LIVE_DIR",
    "MODEL_CARDS_DIR",
    "ROOT",
    "collect_haliax_xla_telemetry",
    "collect_snapshot",
    "fetch_colab_fleet_member",
    "format_terminal_report",
    "get_lan_ip",
    "query_colab_account_status",
    "query_local_gpu_hw",
    "stop_colab_sessions",
]
