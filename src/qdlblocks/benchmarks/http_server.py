"""Multi-threaded HTTP API & React WebUI server for unified QuantumDLBlocks monitoring.

Extracted and upgraded from ``scripts/monitor_colab_runs.py`` during Milestone M3.
Features:
- Thread-safe cached snapshot serialization (``/api/snapshot``, ``/api/status``),
- Health probe (``GET /api/health``) for GCP Cloud Run / GCE probes,
- Per-run mixed-state & per-block diagnostics (``GET /api/runs/<key>/diagnostics``),
- Authenticated incremental + batch ``POST /api/ingest`` (Bearer token ``401`` guard,
  strict JSON ``400`` validation, ``intent`` / ``step`` / ``eval`` / ``log_chunk`` /
  ``block_diagnostics`` / ``finish`` / ``batch`` events, restart-safe SQLite WAL
  persistence, and repo/accuracy normalization across ``QuantumDLBlocks`` &
  ``quantum_dl_modular``).
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.parse

from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
from qdlblocks.benchmarks.fleet_specs import DEFAULT_OBSOLETE_KEYS
from qdlblocks.benchmarks.ingest_handlers import (
    DEFAULT_INGEST_COLOR,
    DEFAULT_INGEST_HW,
    DEFAULT_INGEST_TPS,
    DEFAULT_REPO,
    TERMINAL_STATUSES,
    _apply_block_diagnostics_event,
    _apply_eval_event,
    _apply_finish_event,
    _apply_full_ingest_payload,
    _apply_intent_event,
    _apply_step_event,
    _db_load_run,
    _load_or_build_card,
    _process_single_ingest_event,
    _safe_child_path,
    sanitize_run_key,
)
from qdlblocks.benchmarks.model_card import (
    render_model_card_markdown,
    resolve_data_dir,
    save_model_card_atomic,
    set_model_card_obsolete,
)
from qdlblocks.benchmarks.snapshot_collector import (
    CONFIGS_DIR,
    LIVE_DIR,
    MODEL_CARDS_DIR,
    ROOT,
    _partition_catalogs,
    collect_snapshot,
    format_terminal_report,
    query_colab_account_status,
    stop_colab_sessions,
)
from qdlblocks.benchmarks.webui_dashboard import render_html_dashboard

DEFAULT_PORT = 8765
DEFAULT_POLL_INTERVAL_SEC = 20
DEFAULT_REQUEST_QUEUE_SIZE = 128
MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class ServerConfig:
    """Immutable configuration bundle for ``BenchmarkServerState`` (Rule 2)."""

    host: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    configs_dir: Path = CONFIGS_DIR
    model_cards_dir: Path = MODEL_CARDS_DIR
    live_logs_dir: Path = LIVE_DIR
    include_historical_specs: bool = True
    start_bg_poller: bool = False
    poll_interval: int = DEFAULT_POLL_INTERVAL_SEC
    initial_skip_remote_poll: bool = False
    db_path: Path | None = None
    ingest_token: str | None = None
    require_ingest_token: bool = False


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with large listen backlog and SO_REUSEADDR."""

    request_queue_size = DEFAULT_REQUEST_QUEUE_SIZE
    allow_reuse_address = True


class BenchmarkServerState:
    """Thread-safe state container shared across HTTP request handler threads."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.server_t0 = time.time()
        self.lock = threading.Lock()
        self.resolved_db_path = (
            config.db_path
            if config.db_path is not None
            else (
                (resolve_data_dir() / "benchmarks.db")
                if config.live_logs_dir == LIVE_DIR
                else (
                    (config.live_logs_dir.parent / "benchmarks.db")
                    if config.live_logs_dir.name == "live_logs"
                    else (config.live_logs_dir / "benchmarks.db")
                )
            )
        )
        self.db = BenchmarkSQLiteDB(db_path=self.resolved_db_path)

        env_tok = os.environ.get("QDL_INGEST_TOKEN", "").strip()
        self.ingest_token = (config.ingest_token if config.ingest_token is not None else env_tok).strip()
        self.require_ingest_token = bool(
            config.require_ingest_token
            or os.environ.get("QDL_REQUIRE_INGEST_TOKEN", "").strip() == "1"
            or bool(self.ingest_token)
        )
        self.bg_poller_enabled = bool(
            config.start_bg_poller and os.environ.get("QDL_DISABLE_BG_POLLER", "").strip() != "1"
        )

        initial_snap = collect_snapshot(
            skip_remote_poll=config.initial_skip_remote_poll,
            configs_dir=config.configs_dir,
            model_cards_dir=config.model_cards_dir,
            live_logs_dir=config.live_logs_dir,
            include_historical_specs=config.include_historical_specs,
            db_path=self.resolved_db_path,
        )
        cards_by_key = _extract_cards_map(initial_snap)
        status_sfx, cards_sfx, runs_cnt = _encode_cache(initial_snap, cards_by_key)

        self.dict_view: dict[str, Any] = {
            "db": self.db,
            "db_path": self.resolved_db_path,
            "latest_snap": initial_snap,
            "cards_by_key": cards_by_key,
            "server_t0": self.server_t0,
            "status_suffix_bytes": status_sfx,
            "cards_suffix_bytes": cards_sfx,
            "runs_count": runs_cnt,
            "ingest_token": self.ingest_token,
            "require_ingest_token": self.require_ingest_token,
            "bg_poller_enabled": self.bg_poller_enabled,
        }

    def refresh_full(self, skip_remote_poll: bool = True) -> dict[str, Any]:
        """Re-run snapshot collection from manifests, live logs, and SQLite DB."""
        snap = collect_snapshot(
            skip_remote_poll=skip_remote_poll,
            configs_dir=self.config.configs_dir,
            model_cards_dir=self.config.model_cards_dir,
            live_logs_dir=self.config.live_logs_dir,
            include_historical_specs=self.config.include_historical_specs,
            db_path=self.resolved_db_path,
        )
        new_cards = _extract_cards_map(snap)
        status_sfx, cards_sfx, runs_cnt = _encode_cache(snap, new_cards)
        with self.lock:
            self.dict_view["latest_snap"] = snap
            self.dict_view["cards_by_key"] = new_cards
            self.dict_view["status_suffix_bytes"] = status_sfx
            self.dict_view["cards_suffix_bytes"] = cards_sfx
            self.dict_view["runs_count"] = runs_cnt
        return snap

    def sync_view_from_db(
        self,
        run_key: str | None = None,
        updated_card: dict[str, Any] | None = None,
        parsed_run: dict[str, Any] | None = None,
        cards_updates: dict[str, dict[str, Any]] | None = None,
        entries_updates: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Reload catalog slices and statistics synchronously from SQLite into HTTP caches."""
        db_payload = self.db.load_snapshot_payload()
        main_cat, edu_cat, micro_cat = _partition_catalogs(db_payload)
        with self.lock:
            snap = dict(self.dict_view["latest_snap"])
            snap["runs_catalog"] = main_cat
            snap["fineweb_edu_catalog"] = edu_cat
            snap["micro_runs_catalog"] = micro_cat
            snap["session_queue"] = db_payload["session_queue"]
            snap["colab_sessions"] = db_payload["colab_sessions"]
            snap["db_stats"] = db_payload["db_stats"]
            snap["repos_counts"] = db_payload.get("repos_counts") or db_payload["db_stats"].get("repos_counts") or {}
            snap["block_diagnostics_count"] = int(
                db_payload.get("block_diagnostics_count")
                or db_payload["db_stats"].get("block_diagnostics_count", 0)
                or 0
            )
            snap["model_cards_count"] = len(main_cat) + len(edu_cat) + len(micro_cat)
            cards_map = dict(self.dict_view["cards_by_key"])
            if run_key and updated_card is not None:
                cards_map[run_key] = updated_card
            if cards_updates:
                for u_rk, u_card in cards_updates.items():
                    if u_rk and u_card is not None:
                        cards_map[u_rk] = u_card
            fleet_runs_map = dict(snap.get("fleet_runs", {}))
            if run_key and parsed_run is not None:
                fleet_runs_map[run_key] = parsed_run
            if entries_updates:
                for u_rk, u_ent in entries_updates.items():
                    if u_rk and u_ent is not None:
                        fleet_runs_map[u_rk] = u_ent
            if (run_key and parsed_run is not None) or entries_updates:
                snap["fleet_runs"] = fleet_runs_map
            status_sfx, cards_sfx, rcnt = _encode_cache(snap, cards_map)
            self.dict_view["latest_snap"] = snap
            self.dict_view["cards_by_key"] = cards_map
            self.dict_view["status_suffix_bytes"] = status_sfx
            self.dict_view["cards_suffix_bytes"] = cards_sfx
            self.dict_view["runs_count"] = rcnt
        return snap


def _extract_cards_map(snap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(r["key"]): r["model_card"]
        for r in (
            snap.get("runs_catalog", [])
            + snap.get("fineweb_edu_catalog", [])
            + snap.get("micro_runs_catalog", [])
        )
        if isinstance(r.get("model_card"), dict)
    }


def _encode_cache(snap_dict: dict[str, Any], cards_map: dict[str, dict[str, Any]]) -> tuple[bytes, bytes, int]:
    s_clean = {k: v for k, v in snap_dict.items() if k not in ("server_uptime_s", "uptime_s", "runs_count")}
    status_sfx = json.dumps(s_clean)[1:].encode("utf-8")
    cards_sfx = json.dumps({"model_cards": cards_map, "count": len(cards_map)})[1:].encode("utf-8")
    return status_sfx, cards_sfx, len(snap_dict.get("runs_catalog", []))


def _start_bg_poller(state: BenchmarkServerState, interval_sec: int) -> None:
    def _loop() -> None:
        time.sleep(1.0)
        while True:
            try:
                state.refresh_full(skip_remote_poll=False)
            except Exception:
                pass
            time.sleep(max(2, int(interval_sec)))

    threading.Thread(target=_loop, daemon=True, name="qdl-bg-poller").start()


class BenchmarkRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler bound to a ``BenchmarkServerState`` instance."""

    server_state: BenchmarkServerState  # Set via handler subclass binding

    def _send_bytes(self, status_code: int, content_type: str, body: bytes) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        self._send_bytes(status_code, "application/json", json.dumps(payload).encode("utf-8"))

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        state = self.server_state
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        if path == "/api/health":
            with state.lock:
                snap = state.dict_view["latest_snap"]
                rcnt = int(state.dict_view["runs_count"])
                repos_counts = dict(snap.get("repos_counts") or snap.get("db_stats", {}).get("repos_counts") or {})
                diag_cnt = int(snap.get("block_diagnostics_count") or snap.get("db_stats", {}).get("block_diagnostics_count", 0) or 0)
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "status": "healthy",
                    "bg_poller_enabled": state.bg_poller_enabled,
                    "ingest_auth_required": state.require_ingest_token,
                    "db_path": str(state.resolved_db_path),
                    "runs_count": rcnt,
                    "repos_counts": repos_counts,
                    "block_diagnostics_count": diag_cnt,
                    "server_uptime_s": up,
                },
            )
            return

        if path in ("/api/snapshot", "/api/status"):
            with state.lock:
                sfx = state.dict_view["status_suffix_bytes"]
                rcnt = state.dict_view["runs_count"]
                if sfx is None:
                    sfx, cards_sfx, rcnt = _encode_cache(
                        state.dict_view["latest_snap"], state.dict_view["cards_by_key"]
                    )
                    state.dict_view["status_suffix_bytes"] = sfx
                    state.dict_view["cards_suffix_bytes"] = cards_sfx
                    state.dict_view["runs_count"] = rcnt
            up = round(max(0.001, time.time() - state.server_t0), 4)
            prefix = f'{{"server_uptime_s": {up}, "uptime_s": {up}, "runs_count": {rcnt}, '.encode("utf-8")
            self._send_bytes(200, "application/json", prefix + sfx)
            return

        if path.startswith("/api/runs/") and path.endswith("/diagnostics"):
            raw_rk = urllib.parse.unquote(path[len("/api/runs/") : -len("/diagnostics")]).strip("/")
            try:
                run_key = sanitize_run_key(raw_rk)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            diag_bundle = state.db.get_diagnostics(run_key)
            blocks = list(diag_bundle.get("block_diagnostics") or [])
            eval_rows = list(diag_bundle.get("eval_diagnostics") or [])
            run_row = _db_load_run(state.db, run_key)
            with state.lock:
                card = state.dict_view["cards_by_key"].get(run_key)
            if run_row is None and card is None and not blocks:
                self._send_json(404, {"ok": False, "error": f"Run not found: {run_key}"})
                return
            if not eval_rows and isinstance(run_row, dict):
                eval_rows = list(run_row.get("evals") or [])
            summary: dict[str, Any] = {}
            if isinstance(run_row, dict):
                for k in (
                    "mean_purity",
                    "mean_von_neumann_entropy",
                    "final_mcweeny_residual",
                    "final_kraus_stiefel_err",
                    "final_eff_rank",
                    "latest_hot_val_ce",
                    "latest_fast_ema_val_ce",
                    "latest_slow_ema_val_ce",
                    "best_eval_state",
                    "latest_thermal_gap",
                    "hot_val_ce",
                    "fast_ema_val_ce",
                    "slow_ema_val_ce",
                    "best_state",
                    "thermal_gap",
                    "mean_mcweeny_residual",
                    "official_10m_val_ce",
                    "official_10m_val_ppl",
                    "official_10m_top1_acc",
                ):
                    if run_row.get(k) is not None:
                        summary[k] = run_row[k]
            self._send_json(
                200,
                {
                    "ok": True,
                    "run_key": run_key,
                    "blocks": blocks,
                    "evals": eval_rows,
                    "count": len(blocks),
                    "summary": summary,
                },
            )
            return

        if path == "/api/micro-verifications":
            with state.lock:
                micro_runs = list(state.dict_view["latest_snap"].get("micro_runs_catalog", []))
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {"ok": True, "micro_runs": micro_runs, "count": len(micro_runs), "server_uptime_s": up, "uptime_s": up},
            )
            return

        if path == "/api/queue":
            with state.lock:
                queue_items = list(state.dict_view["latest_snap"].get("session_queue", []))
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {"ok": True, "queue": queue_items, "count": len(queue_items), "server_uptime_s": up, "uptime_s": up},
            )
            return

        if path == "/api/colab-sessions":
            with state.lock:
                sessions_list = list(state.dict_view["latest_snap"].get("colab_sessions", []))
                acct = dict(state.dict_view["latest_snap"].get("colab_account", {}))
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "colab_sessions": sessions_list,
                    "colab_account": acct,
                    "count": len(sessions_list),
                    "server_uptime_s": up,
                    "uptime_s": up,
                },
            )
            return

        if path == "/api/model-cards":
            with state.lock:
                sfx = state.dict_view["cards_suffix_bytes"]
                if sfx is None:
                    status_sfx, sfx, rcnt = _encode_cache(
                        state.dict_view["latest_snap"], state.dict_view["cards_by_key"]
                    )
                    state.dict_view["status_suffix_bytes"] = status_sfx
                    state.dict_view["cards_suffix_bytes"] = sfx
                    state.dict_view["runs_count"] = rcnt
            up = round(max(0.001, time.time() - state.server_t0), 4)
            prefix = f'{{"server_uptime_s": {up}, "uptime_s": {up}, '.encode("utf-8")
            self._send_bytes(200, "application/json", prefix + sfx)
            return

        if path.startswith("/api/model-cards/"):
            raw_rk = urllib.parse.unquote(path.split("/api/model-cards/", 1)[1]).strip("/")
            try:
                run_key = sanitize_run_key(raw_rk)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            with state.lock:
                card = state.dict_view["cards_by_key"].get(run_key)
            if card is None:
                disk_card = _safe_child_path(state.config.model_cards_dir, f"{run_key}.json")
                if disk_card.exists():
                    try:
                        card = json.loads(disk_card.read_text(encoding="utf-8"))
                    except Exception:
                        card = None
            if card is None:
                self._send_json(404, {"ok": False, "error": f"Model card not found: {run_key}"})
                return
            fmt = (query.get("format") or ["json"])[0].lower()
            if fmt in ("md", "markdown"):
                self._send_bytes(200, "text/markdown; charset=utf-8", render_model_card_markdown(card).encode("utf-8"))
                return
            self._send_json(200, card)
            return

        if path.startswith("/api/report"):
            with state.lock:
                snap_ref = state.dict_view["latest_snap"]
            self._send_bytes(200, "text/plain; charset=utf-8", (format_terminal_report(snap_ref) + "\n").encode("utf-8"))
            return

        if path == "/api/architecture-graph":
            from qdlblocks.benchmarks.model_block_visualizer import build_architecture_visualizer_payload

            self._send_json(200, build_architecture_visualizer_payload(live_logs_dir=state.config.live_logs_dir))
            return

        if path in ("/architecture", "/architecture/", "/architecture_visualizer.html", "/blocks"):
            arch_file = ROOT / "architecture_visualizer.html"
            if arch_file.exists():
                body = arch_file.read_bytes()
            else:
                from qdlblocks.benchmarks.model_block_visualizer import (
                    build_architecture_visualizer_payload,
                    render_architecture_visualizer_html,
                )

                payload = build_architecture_visualizer_payload(live_logs_dir=state.config.live_logs_dir)
                body = render_architecture_visualizer_html(payload).encode("utf-8")
            self._send_bytes(200, "text/html; charset=utf-8", body)
            return

        if path in ("/visualizer", "/visualizer/", "/visualizer.html", "/playground"):
            vis_file = ROOT / "visualizer.html"
            if not vis_file.exists():
                self._send_json(404, {"ok": False, "error": "visualizer.html not found"})
                return
            self._send_bytes(200, "text/html; charset=utf-8", vis_file.read_bytes())
            return

        with state.lock:
            snap_ref = state.dict_view["latest_snap"]
        self._send_bytes(200, "text/html; charset=utf-8", render_html_dashboard(snap_ref).encode("utf-8"))

    def do_POST(self) -> None:  # noqa: N802
        state = self.server_state
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path == "/api/reload":
            t0 = time.perf_counter()
            snap = state.refresh_full(skip_remote_poll=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "runs_count": len(snap.get("runs_catalog", [])),
                    "fineweb_edu_count": len(snap.get("fineweb_edu_catalog", [])),
                    "micro_runs_count": len(snap.get("micro_runs_catalog", [])),
                    "server_uptime_s": up,
                    "uptime_s": up,
                    "reload_ms": round(dt_ms, 2),
                },
            )
            return

        if path == "/api/ingest":
            t_ing0 = time.perf_counter()
            if state.require_ingest_token:
                auth_hdr = self.headers.get("Authorization", "")
                expected_hdr = f"Bearer {state.ingest_token}"
                if not state.ingest_token or not hmac.compare_digest(
                    auth_hdr.encode("utf-8"), expected_hdr.encode("utf-8")
                ):
                    self._send_json(401, {"ok": False, "error": "Unauthorized ingest token"})
                    return
            try:
                payload = self._read_json_body()
                if str(payload.get("event") or payload.get("event_type") or "").lower() == "batch" or isinstance(
                    payload.get("events"), list
                ):
                    events = list(payload.get("events") or [])
                    if not events:
                        raise ValueError("Batch ingest payload contains empty events list")
                else:
                    events = [payload]

                last_rk = ""
                cards_updates: dict[str, dict[str, Any]] = {}
                entries_updates: dict[str, dict[str, Any]] = {}
                for ev in events:
                    if not isinstance(ev, dict):
                        raise ValueError("Each batch event must be a JSON object")
                    rk_i, card_i, entry_i = _process_single_ingest_event(state, ev)
                    last_rk = rk_i
                    if card_i is not None:
                        cards_updates[rk_i] = card_i
                    if entry_i is not None:
                        entries_updates[rk_i] = entry_i

                snap = state.sync_view_from_db(
                    cards_updates=cards_updates or None,
                    entries_updates=entries_updates or None,
                )
                dt_ing_ms = (time.perf_counter() - t_ing0) * 1000.0
                up = round(max(0.001, time.time() - state.server_t0), 4)
                last_card = cards_updates.get(last_rk)
                last_entry = entries_updates.get(last_rk)
                best_ce = (last_card or {}).get("telemetry", {}).get("best_val_ce")
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "run_key": last_rk,
                        "events_processed": len(events),
                        "run_tier": (last_entry or {}).get("run_tier", "main_benchmark"),
                        "runs_count": len(snap.get("runs_catalog", [])),
                        "fineweb_edu_count": len(snap.get("fineweb_edu_catalog", [])),
                        "micro_runs_count": len(snap.get("micro_runs_catalog", [])),
                        "best_val_ce": best_ce,
                        "ingest_ms": round(dt_ing_ms, 2),
                        "server_uptime_s": up,
                        "uptime_s": up,
                    },
                )
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/api/queue":
            self._handle_queue_post()
            return
        if path == "/api/colab-heartbeat":
            self._handle_heartbeat_post()
            return
        if path == "/api/colab-stop":
            self._handle_colab_stop_post()
            return
        if path == "/api/obsolete" or (path.startswith("/api/model-cards/") and path.endswith("/obsolete")):
            self._handle_obsolete_post(path)
            return
        if path.startswith("/api/ui_prefs"):
            self._handle_ui_prefs_post()
            return

        self.send_response(404)
        self.end_headers()

    def _handle_queue_post(self) -> None:
        state = self.server_state
        t_q0 = time.perf_counter()
        try:
            payload = self._read_json_body()
            action = str(payload.get("action") or "enqueue").lower()
            if action == "sync_manifest":
                manifest_rel = str(payload.get("manifest") or "configs/wave12_fleet.json")
                manifest_path = Path(manifest_rel)
                if not manifest_path.is_absolute():
                    cand = state.config.configs_dir / manifest_path.name
                    manifest_path = cand if cand.exists() else (ROOT / manifest_rel)
                state.db.sync_queue_manifest(manifest_path)
            elif action == "cancel":
                rk = str(payload.get("run_key") or (payload.get("item") or {}).get("run_key") or "")
                if rk:
                    item_obj = payload.get("item") or {}
                    state.db.enqueue_job(
                        session=str(item_obj.get("session") or payload.get("session") or "gpu_g4_w6_1"),
                        run_key=rk,
                        wave_id=str(item_obj.get("wave_id") or payload.get("wave_id") or "W12"),
                        status="CANCELLED",
                    )
            else:
                item = payload.get("item") if isinstance(payload.get("item"), dict) else payload
                state.db.enqueue_job(
                    session=str(item.get("session") or "gpu_g4_w6_1"),
                    run_key=str(item["run_key"]),
                    wave_id=str(item.get("wave_id") or "W12"),
                    arch_family=str(
                        item.get("arch_family")
                        or ("classical_modded" if "classical" in str(item["run_key"]) else "quantum_born")
                    ),
                    hardware=str(item.get("hardware") or "NVIDIA RTX PRO 6000 Blackwell (96GB)"),
                    short_label=str(item.get("short_label") or item["run_key"]),
                    cli_args=str(item.get("cli_args") or ""),
                    status=str(item.get("status") or "QUEUED"),
                    priority=int(item.get("priority", 100)),
                )
            db_payload = state.db.load_snapshot_payload()
            with state.lock:
                snap = dict(state.dict_view["latest_snap"])
                snap["session_queue"] = db_payload["session_queue"]
                snap["db_stats"] = db_payload["db_stats"]
                state.dict_view["latest_snap"] = snap
                state.dict_view["status_suffix_bytes"] = None
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "action": action,
                    "queue": db_payload["session_queue"],
                    "count": len(db_payload["session_queue"]),
                    "queue_ms": round((time.perf_counter() - t_q0) * 1000.0, 2),
                    "server_uptime_s": up,
                },
            )
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def _handle_heartbeat_post(self) -> None:
        state = self.server_state
        t_hb0 = time.perf_counter()
        try:
            payload = self._read_json_body()
            sess_name = str(payload["session"])
            with state.lock:
                existing_sessions = list(state.dict_view["latest_snap"].get("colab_sessions", []))
            base_sess = next((dict(s) for s in existing_sessions if s.get("session") == sess_name), {"session": sess_name})
            base_sess.update(payload)
            if "vm_assigned" not in payload:
                base_sess["vm_assigned"] = True
            state.db.upsert_colab_session(base_sess)
            db_payload = state.db.load_snapshot_payload()
            with state.lock:
                snap = dict(state.dict_view["latest_snap"])
                snap["colab_sessions"] = db_payload["colab_sessions"]
                snap["session_queue"] = db_payload["session_queue"]
                snap["db_stats"] = db_payload["db_stats"]
                state.dict_view["latest_snap"] = snap
                state.dict_view["status_suffix_bytes"] = None
            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "session": sess_name,
                    "colab_sessions": db_payload["colab_sessions"],
                    "session_queue": db_payload["session_queue"],
                    "heartbeat_ms": round((time.perf_counter() - t_hb0) * 1000.0, 2),
                    "server_uptime_s": up,
                },
            )
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def _handle_colab_stop_post(self) -> None:
        state = self.server_state
        t_st0 = time.perf_counter()
        try:
            payload = self._read_json_body()
            dry_run = bool(payload.get("dry_run", False))
            with state.lock:
                curr_sessions = list(state.dict_view["latest_snap"].get("colab_sessions", []))
            target_sessions: list[str] = []
            if payload.get("session"):
                target_sessions = [str(payload["session"])]
            elif isinstance(payload.get("sessions"), list):
                target_sessions = [str(s) for s in payload["sessions"] if str(s)]
            elif payload.get("all"):
                target_sessions = [str(s["session"]) for s in curr_sessions if s.get("session")]
            elif payload.get("all_idle", True):
                target_sessions = [str(s["session"]) for s in curr_sessions if s.get("session") and not s.get("ps_alive")]
            stopped = stop_colab_sessions(target_sessions, dry_run=dry_run)
            stopped_set = set(stopped)
            for s_obj in curr_sessions:
                if s_obj.get("session") in stopped_set:
                    s_upd = dict(s_obj)
                    s_upd["vm_assigned"] = False
                    s_upd["ps_alive"] = False
                    s_upd["ps_cmd"] = ""
                    s_upd["gpu_util_pct"] = 0.0
                    s_upd["mem_bw_util_pct"] = 0.0
                    s_upd["vram_used_gib"] = 0.0
                    state.db.upsert_colab_session(s_upd)
            db_payload = state.db.load_snapshot_payload()
            acct = query_colab_account_status(skip_subprocess=True)
            with state.lock:
                snap = dict(state.dict_view["latest_snap"])
                snap["colab_sessions"] = db_payload["colab_sessions"]
                snap["colab_account"] = acct
                state.dict_view["latest_snap"] = snap
                state.dict_view["status_suffix_bytes"] = None
            self._send_json(
                200,
                {
                    "ok": True,
                    "stopped_sessions": stopped,
                    "colab_account": acct,
                    "stop_ms": round((time.perf_counter() - t_st0) * 1000.0, 2),
                },
            )
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def _handle_obsolete_post(self, path: str) -> None:
        state = self.server_state
        t_obs0 = time.perf_counter()
        try:
            payload = self._read_json_body()
            target_obsolete = bool(payload.get("obsolete", True))
            reason = str(payload.get("reason", "Marked obsolete from dashboard" if target_obsolete else ""))

            keys_raw = payload.get("run_keys")
            if isinstance(keys_raw, list) and keys_raw:
                target_keys = [str(k) for k in keys_raw if str(k)]
            elif payload.get("run_key"):
                target_keys = [str(payload["run_key"])]
            elif path.startswith("/api/model-cards/") and path.endswith("/obsolete"):
                mid = urllib.parse.unquote(path[len("/api/model-cards/") : -len("/obsolete")]).strip("/")
                target_keys = [mid] if mid else []
            else:
                target_keys = []
            if not target_keys:
                self._send_json(400, {"ok": False, "error": "Missing run_key or run_keys"})
                return
            target_keys = [sanitize_run_key(k) for k in target_keys]

            state.config.live_logs_dir.mkdir(parents=True, exist_ok=True)
            state.config.model_cards_dir.mkdir(parents=True, exist_ok=True)
            ui_prefs_path = state.config.live_logs_dir / "ui_prefs.json"
            ui_prefs: dict[str, Any] = {}
            if ui_prefs_path.exists():
                try:
                    ui_prefs = json.loads(ui_prefs_path.read_text(encoding="utf-8"))
                except Exception:
                    ui_prefs = {}

            obs_map: dict[str, bool] = dict(ui_prefs.get("obsoleteMap") or {})
            obs_reasons: dict[str, str] = dict(ui_prefs.get("obsoleteReasons") or {})
            exp_keys: set[str] = set(ui_prefs.get("explicitObsoleteKeys") or [])
            vis_map: dict[str, bool] = dict(ui_prefs.get("visibleMap") or {})

            for rk in target_keys:
                obs_map[rk] = target_obsolete
                exp_keys.add(rk)
                if target_obsolete:
                    obs_reasons[rk] = reason or "Marked obsolete from dashboard"
                    vis_map[rk] = False
                else:
                    obs_reasons.pop(rk, None)

            ui_prefs["obsoleteMap"] = obs_map
            ui_prefs["obsoleteReasons"] = obs_reasons
            ui_prefs["explicitObsoleteKeys"] = sorted(exp_keys)
            ui_prefs["visibleMap"] = vis_map
            ui_prefs_path.write_text(json.dumps(ui_prefs, indent=2), encoding="utf-8")

            db_obs_info = state.db.set_obsolete_override(target_keys, target_obsolete, reason=reason)
            target_key_set = set(target_keys)
            eff_rsn = (reason or "Marked obsolete from dashboard") if target_obsolete else ""

            with state.lock:
                snap = dict(state.dict_view["latest_snap"])
                cards_map = dict(state.dict_view["cards_by_key"])
                for rk in target_keys:
                    card = cards_map.get(rk)
                    if card is None:
                        disk_p = _safe_child_path(state.config.model_cards_dir, f"{rk}.json")
                        if disk_p.exists():
                            try:
                                card = json.loads(disk_p.read_text(encoding="utf-8"))
                            except Exception:
                                card = None
                    if card is not None:
                        updated_card = set_model_card_obsolete(card, target_obsolete, reason=reason)
                        save_model_card_atomic(updated_card, state.config.model_cards_dir)
                        cards_map[rk] = updated_card

                catalog = [dict(r) for r in snap.get("runs_catalog", [])]
                for r_item in catalog:
                    rk_i = str(r_item.get("key") or "")
                    if rk_i in target_key_set:
                        r_item["obsolete"] = target_obsolete
                        r_item["obsolete_reason"] = eff_rsn
                        r_item["explicit_user_override"] = True
                        if target_obsolete:
                            r_item["default_visible"] = False
                        if rk_i in cards_map:
                            r_item["model_card"] = cards_map[rk_i]
                catalog.sort(
                    key=lambda r: (
                        1 if r.get("obsolete") else 0,
                        r.get("best_val_ce") is None,
                        float(r["best_val_ce"]) if r.get("best_val_ce") is not None else 999.0,
                        -float(r.get("wave_num", 0.0)),
                    )
                )
                snap["runs_catalog"] = catalog
                snap["saved_ui_prefs"] = ui_prefs
                state.dict_view["latest_snap"] = snap
                state.dict_view["cards_by_key"] = cards_map
                state.dict_view["status_suffix_bytes"] = None
                state.dict_view["cards_suffix_bytes"] = None
                state.dict_view["runs_count"] = len(catalog)
                obs_cnt = int(db_obs_info.get("obsolete_count", sum(1 for r in catalog if r.get("obsolete"))))
                act_cnt = int(db_obs_info.get("active_count", len(catalog) - obs_cnt))

            up = round(max(0.001, time.time() - state.server_t0), 4)
            self._send_json(
                200,
                {
                    "ok": True,
                    "updated_keys": target_keys,
                    "obsolete": target_obsolete,
                    "obsolete_count": obs_cnt,
                    "active_count": act_cnt,
                    "obsolete_ms": round((time.perf_counter() - t_obs0) * 1000.0, 2),
                    "server_uptime_s": up,
                    "uptime_s": up,
                },
            )
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def _handle_ui_prefs_post(self) -> None:
        state = self.server_state
        try:
            prefs = self._read_json_body()
            ui_prefs_path = state.config.live_logs_dir / "ui_prefs.json"
            ui_prefs_path.parent.mkdir(parents=True, exist_ok=True)
            merged_prefs: dict[str, Any] = {}
            if ui_prefs_path.exists():
                try:
                    merged_prefs = json.loads(ui_prefs_path.read_text(encoding="utf-8"))
                except Exception:
                    merged_prefs = {}
            merged_prefs.update(prefs)
            ui_prefs_path.write_text(json.dumps(merged_prefs, indent=2), encoding="utf-8")
            with state.lock:
                state.dict_view["latest_snap"]["saved_ui_prefs"] = merged_prefs
                status_sfx, cards_sfx, rcnt = _encode_cache(
                    state.dict_view["latest_snap"], state.dict_view["cards_by_key"]
                )
                state.dict_view["status_suffix_bytes"] = status_sfx
                state.dict_view["cards_suffix_bytes"] = cards_sfx
                state.dict_view["runs_count"] = rcnt
            self._send_json(200, {"ok": True})
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def create_benchmark_http_server(
    config: ServerConfig | None = None,
    **kwargs: Any,
) -> tuple[ThreadingHTTPServer, dict[str, Any]]:
    """Create and configure the unified Benchmarking ``ThreadingHTTPServer`` and shared state dict."""
    resolved_cfg = config if config is not None else ServerConfig(**kwargs)
    state = BenchmarkServerState(resolved_cfg)
    if state.bg_poller_enabled:
        _start_bg_poller(state, resolved_cfg.poll_interval)

    handler_cls = type(
        "_BoundBenchmarkHandler",
        (BenchmarkRequestHandler,),
        {"server_state": state},
    )
    server = FastThreadingHTTPServer((resolved_cfg.host, resolved_cfg.port), handler_cls)
    return server, state.dict_view


__all__ = [
    "BenchmarkRequestHandler",
    "BenchmarkServerState",
    "FastThreadingHTTPServer",
    "ServerConfig",
    "create_benchmark_http_server",
]
