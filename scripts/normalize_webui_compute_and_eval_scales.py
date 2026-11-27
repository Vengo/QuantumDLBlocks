#!/usr/bin/env python3
"""Backfill active-dense `compute_tflops` and separate `16K` vs `10.49M` evals (`EXPERIMENT_PLAN_106.md`).

Provenance & Purpose (`Wave 85` / `Track A` — Option 1):
1. Normalizes `.cache/live_logs/*_results.json`, `.cache/live_logs/*.log`, and
   `.cache/model_cards/*.json` via `normalize_run_artifacts_in_place` so:
   - `compute_tflops` reflects active dense-matmul FLOPs (`6 * active_dense_params * tokens`),
     excluding zero-GEMM-FLOP sparse lookup tables (`wte_ket`, `ve_banks`, hash tables),
   - Post-run `10,485,760`-token Official `FineWeb` Shard-0 certifications are stored on
     `official_10m_val_ce` / `official_10m_milestones` instead of creating an artificial
     `+0.06..+0.09`-nat vertical jump on the final `16,384`-token screening point in `evals`.
2. Re-ingests all normalized artifacts into `.cache/benchmarks.db` (`BenchmarkSQLiteDB`) and
   optionally triggers a live `/api/reload` on `http://127.0.0.1:8765`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import urllib.request

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import (  # noqa: E402
    normalize_run_artifacts_in_place,
)
from qdlblocks.benchmarks.db import BenchmarkSQLiteDB  # noqa: E402
from qdlblocks.benchmarks.wave_ingestor import ingest_all_waves_and_verifications  # noqa: E402

DEFAULT_REPORT_JSON: Path = REPO_ROOT / ".cache" / "wave85_option1_telemetry_normalization_report.json"
DEFAULT_WEBUI_RELOAD_URL: str = "http://127.0.0.1:8765/api/reload"


def normalize_all_cached_benchmark_runs(
    cache_dir: Path,
    trigger_reload: bool = False,
    reload_url: str = DEFAULT_WEBUI_RELOAD_URL,
) -> dict[str, Any]:
    """Normalize all cached runs on disk, sync `BenchmarkSQLiteDB`, and return an audit report."""
    live_logs_dir = cache_dir / "live_logs"
    model_cards_dir = cache_dir / "model_cards"
    db_path = cache_dir / "benchmarks.db"

    norm_summary = normalize_run_artifacts_in_place(
        live_logs_dir=live_logs_dir,
        model_cards_dir=model_cards_dir,
        cache_dir=cache_dir,
    )

    db = BenchmarkSQLiteDB(db_path=db_path)
    ingest_summary = ingest_all_waves_and_verifications(
        db=db,
        cache_dir=cache_dir,
        live_logs_dir=live_logs_dir,
        model_cards_dir=model_cards_dir,
    )

    reload_status: dict[str, Any] = {"triggered": False}
    if trigger_reload:
        req = urllib.request.Request(reload_url, data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                reload_status = {"triggered": True, "response": json.loads(resp.read().decode("utf-8"))}
        except Exception as exc:
            reload_status = {"triggered": True, "error": str(exc)}

    return {
        "status": "ok",
        "runs_normalized_count": norm_summary["updated_results_count"],
        "repaired_logs_count": norm_summary["repaired_logs_count"],
        "official_10m_runs": norm_summary["official_10m_runs"],
        "db_ingest_summary": ingest_summary,
        "webui_reload": reload_status,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser (`<= 8` args)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / ".cache")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--trigger-reload", action="store_true")
    parser.add_argument("--reload-url", type=str, default=DEFAULT_WEBUI_RELOAD_URL)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = normalize_all_cached_benchmark_runs(
        cache_dir=args.cache_dir,
        trigger_reload=bool(args.trigger_reload),
        reload_url=str(args.reload_url),
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[normalize_webui_compute_and_eval_scales] normalized={report['runs_normalized_count']} "
        f"repaired_logs={report['repaired_logs_count']} -> {args.json_out}",
        flush=True,
    )
    for rk, hr in sorted(report["official_10m_runs"].items()):
        print(
            f"  - {rk}: active_dense={hr['active_dense_params_M']}M "
            f"(total={hr['params_M']}M, compute={hr['compute_tflops']} TF) | "
            f"16K={hr['best_16k_val_ce']} (soup={hr['xray_soup_val_ce']}) | "
            f"10.49M={hr['official_10m_val_ce']} | milestones={hr['num_milestones']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
