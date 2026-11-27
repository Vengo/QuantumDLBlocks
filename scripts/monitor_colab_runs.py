#!/usr/bin/env python3
"""Live Experiment Collector, Colab Fleet Monitor & Unified Multi-Repo Dashboard CLI.

Thin CLI & backward-compatible facade (Milestone M3 modularization) delegating to:
- ``qdlblocks.benchmarks.fleet_specs``
- ``qdlblocks.benchmarks.log_parser``
- ``qdlblocks.benchmarks.snapshot_collector``
- ``qdlblocks.benchmarks.webui_dashboard``
- ``qdlblocks.benchmarks.http_server``
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QDL_SLIM_SERVER", "1")

from qdlblocks.benchmarks.fleet_specs import (
    BASELINE_20M_5EP_EVALS,
    DEFAULT_OBSOLETE_KEYS,
    FLEET_SPECS,
)
from qdlblocks.benchmarks.http_server import (
    BenchmarkRequestHandler,
    BenchmarkServerState,
    ServerConfig,
    create_benchmark_http_server,
)
from qdlblocks.benchmarks.log_parser import (
    EVAL_RE,
    STEP_RE,
    CatalogEntrySpec,
    build_catalog_entry,
    parse_log_metrics,
)
from qdlblocks.benchmarks.snapshot_collector import (
    CONFIGS_DIR,
    LIVE_DIR,
    MODEL_CARDS_DIR,
    collect_haliax_xla_telemetry,
    collect_snapshot,
    fetch_colab_fleet_member,
    format_terminal_report,
    get_lan_ip,
    query_colab_account_status,
    query_local_gpu_hw,
    stop_colab_sessions,
)
from qdlblocks.benchmarks.webui_dashboard import render_html_dashboard

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
DEFAULT_POLL_INTERVAL_SEC = 20
SNAPSHOT_FETCH_TIMEOUT_SEC = 1.5
SNAPSHOT_DISK_TTL_SEC = 35.0


def main() -> None:
    """CLI entrypoint supporting ``--once``, ``--force-poll``, ``--watch``, and ``--serve``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Read latest snapshot from running daemon (or poll once if daemon is down), print summary, and exit.",
    )
    parser.add_argument(
        "--force-poll",
        action="store_true",
        help="Force a direct Colab poll even when the background --serve daemon is running.",
    )
    parser.add_argument("--watch", action="store_true", help="Continuously poll and refresh in terminal.")
    parser.add_argument("--serve", action="store_true", help="Serve live HTML dashboard and HTTP API.")
    parser.add_argument(
        "--no-bg-poller",
        action="store_true",
        help="Disable background Colab polling (for push-only GCP / container deployments).",
    )
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Bind address for --serve (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port for --serve (default: 8765).")
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL_SEC,
        help="Polling interval in seconds (default: 20).",
    )
    args = parser.parse_args()

    if args.serve:
        bg_poller = (not args.no_bg_poller) and (os.environ.get("QDL_DISABLE_BG_POLLER", "").strip() != "1")
        config = ServerConfig(
            host=args.host,
            port=args.port,
            start_bg_poller=bg_poller,
            poll_interval=args.interval,
            initial_skip_remote_poll=True,
        )
        server, state = create_benchmark_http_server(config=config)
        lan_ip = state["latest_snap"].get("lan_ip", DEFAULT_HOST)
        print(
            f"Serving Unified React Colab Fleet & Model Card Monitor on http://{args.host}:{args.port} "
            f"(LAN: http://{lan_ip}:{args.port}, bg_poller={bg_poller})...",
            flush=True,
        )
        server.serve_forever()
    elif args.watch:
        while True:
            snap = collect_snapshot()
            print("\033[2J\033[H" + format_terminal_report(snap), flush=True)
            time.sleep(args.interval)
    else:
        snap = None
        if not args.force_poll:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{args.port}/api/snapshot",
                    timeout=SNAPSHOT_FETCH_TIMEOUT_SEC,
                ) as resp:
                    snap = json.loads(resp.read().decode("utf-8"))
            except Exception:
                snap_file = LIVE_DIR / "latest_snapshot.json"
                if snap_file.exists() and (time.time() - snap_file.stat().st_mtime) < SNAPSHOT_DISK_TTL_SEC:
                    try:
                        snap = json.loads(snap_file.read_text(encoding="utf-8"))
                    except Exception:
                        snap = None
        if snap is None:
            snap = collect_snapshot()
        print(format_terminal_report(snap), flush=True)


__all__ = [
    "BASELINE_20M_5EP_EVALS",
    "BenchmarkRequestHandler",
    "BenchmarkServerState",
    "CONFIGS_DIR",
    "CatalogEntrySpec",
    "DEFAULT_OBSOLETE_KEYS",
    "EVAL_RE",
    "FLEET_SPECS",
    "LIVE_DIR",
    "MODEL_CARDS_DIR",
    "STEP_RE",
    "ServerConfig",
    "build_catalog_entry",
    "collect_haliax_xla_telemetry",
    "collect_snapshot",
    "create_benchmark_http_server",
    "fetch_colab_fleet_member",
    "format_terminal_report",
    "get_lan_ip",
    "main",
    "parse_log_metrics",
    "query_colab_account_status",
    "query_local_gpu_hw",
    "render_html_dashboard",
    "stop_colab_sessions",
]

if __name__ == "__main__":
    main()
