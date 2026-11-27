"""Comprehensive unit & integration tests for Unified Port-8765 WebUI, Ingest, LogShipper, & Slim Server."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULAR_DB = Path("/home/festivity/teamwork_projects/quantum_dl_modular/.cache/benchmarks.db")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.db import BenchmarkSQLiteDB, classify_run_tier
from qdlblocks.benchmarks.db_unified import (
    ensure_unified_schema,
    normalize_accuracy_pct,
    sync_modular_sqlite_db,
)
from qdlblocks.benchmarks.experiment_logger import (
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.http_server import ServerConfig, create_benchmark_http_server
from qdlblocks.benchmarks.log_shipper import LogShipper
from qdlblocks.benchmarks.webui_dashboard import render_html_dashboard


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return int(err.code), err.read().decode("utf-8")


@contextmanager
def _ephemeral_server(
    tmp_path: Path,
    *,
    ingest_token: str | None = None,
    require_ingest_token: bool = False,
):
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        configs_dir=tmp_path / "configs",
        model_cards_dir=tmp_path / "model_cards",
        live_logs_dir=tmp_path / "live_logs",
        include_historical_specs=False,
        start_bg_poller=False,
        initial_skip_remote_poll=True,
        db_path=tmp_path / "benchmarks.db",
        ingest_token=ingest_token,
        require_ingest_token=require_ingest_token,
    )
    server, state = create_benchmark_http_server(config=cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), state
    finally:
        server.shutdown()
        server.server_close()
        state["db"].close()


def test_accuracy_pct_and_tier_classification() -> None:
    """Verify unit normalization across QuantumDLBlocks (%) and quantum_dl_modular (0..1 & %)."""
    assert normalize_accuracy_pct(0.261671, repo="quantum_dl_modular") == pytest.approx(26.1671, abs=1e-4)
    assert normalize_accuracy_pct(37.93, repo="quantum_dl_modular") == pytest.approx(37.93, abs=1e-4)
    assert normalize_accuracy_pct(0.55, repo="QuantumDLBlocks") == pytest.approx(0.55, abs=1e-4)
    assert normalize_accuracy_pct(None, repo="quantum_dl_modular") is None

    # Modular >= 5M token ablations & historical anchors stay in main_benchmark
    assert (
        classify_run_tier(
            "multi_reg_v6d_learnable_proto256",
            {"target_tokens_M": 16.384, "repo": "quantum_dl_modular", "source_tier": "component_ablation"},
            "W92_V6",
        )
        == "main_benchmark"
    )
    assert (
        classify_run_tier(
            "smoke_tiny_modular",
            {"target_tokens_M": 0.5, "repo": "quantum_dl_modular", "source_tier": "component_ablation"},
            "W92_V6",
        )
        == "micro_verification"
    )
    # Standard <50M QuantumDLBlocks runs still go to micro_verification
    assert classify_run_tier("verify_fast_check", 8.0, "W44") == "micro_verification"


@pytest.mark.skipif(not MODULAR_DB.exists(), reason="Local quantum_dl_modular DB not present")
def test_sync_modular_db_wal_safe_copy(tmp_path: Path) -> None:
    """Sync a WAL-safe backup of quantum_dl_modular DB and verify counts, top-1 normalization, and diagnostics."""
    src_copy = tmp_path / "modular_ro_backup.db"
    src_conn = sqlite3.connect(f"file:{MODULAR_DB}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(src_copy))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    unified_db_path = tmp_path / "unified.db"
    db = BenchmarkSQLiteDB(db_path=unified_db_path)
    try:
        ensure_unified_schema(db._conn)
        summary = sync_modular_sqlite_db(
            db,
            modular_db_path=src_copy,
            cards_dir=tmp_path / "model_cards",
        )
        assert summary["runs_imported"] >= 50
        assert summary["block_diagnostics_imported"] >= 10000

        payload = db.load_snapshot_payload()
        by_key = {r["key"]: r for r in payload["runs_catalog"]}
        assert "multi_reg_v6d_learnable_proto256" in by_key
        proto = by_key["multi_reg_v6d_learnable_proto256"]
        assert proto["repo"] == "quantum_dl_modular"
        assert 25.5 <= float(proto["best_top1"]) <= 27.0
        assert float(proto["slow_ema_val_ce"]) > 0.0
        assert float(proto["mean_purity"]) > 0.0

        diag = db.get_diagnostics("multi_reg_v6d_learnable_proto256")
        assert len(diag["block_diagnostics"]) > 0
        assert "layer_idx" in diag["block_diagnostics"][0]
        assert "von_neumann_entropy" in diag["block_diagnostics"][0]
    finally:
        db.close()


def test_ingest_auth_fail_closed_and_diagnostics_routes(tmp_path: Path) -> None:
    """Verify QDL_REQUIRE_INGEST_TOKEN=1 fail-closed auth, /api/health, and /api/runs/<key>/diagnostics."""
    with _ephemeral_server(tmp_path, ingest_token="", require_ingest_token=True) as (port, _):
        st_health, body_h = _http_req(f"http://127.0.0.1:{port}/api/health")
        assert st_health == 200
        h = json.loads(body_h)
        assert h["ok"] is True
        assert h["ingest_auth_required"] is True

        st_unauth, _ = _http_req(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body=json.dumps({"run_key": "r1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer anything"},
        )
        assert st_unauth == 401

        st_missing_diag, _ = _http_req(f"http://127.0.0.1:{port}/api/runs/does_not_exist/diagnostics")
        assert st_missing_diag == 404


def test_incremental_ingest_ps_alive_and_html_ui(tmp_path: Path) -> None:
    """Verify incremental events, neutral fallback, terminal ps_alive=False, and React dashboard markers."""
    tok = "unit-secret"
    with _ephemeral_server(tmp_path, ingest_token=tok) as (port, state):
        hdrs = {"Content-Type": "application/json", "Authorization": f"Bearer {tok}"}

        st1, _ = _http_req(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body=json.dumps(
                {
                    "event": "batch",
                    "events": [
                        {
                            "event": "intent",
                            "run_key": "unit_modular_run",
                            "repo": "quantum_dl_modular",
                            "wave_id": "W93_V7",
                            "target_tokens_M": 16.384,
                        },
                        {
                            "event": "step",
                            "run_key": "unit_modular_run",
                            "step": 25,
                            "tokens_M": 0.4,
                            "train_ce": 5.3,
                            "tok_per_s": 14000.0,
                        },
                        {
                            "event": "eval",
                            "run_key": "unit_modular_run",
                            "step": 50,
                            "tokens_M": 0.8,
                            "hot_val_ce": 4.95,
                            "fast_ema_val_ce": 4.92,
                            "slow_ema_val_ce": 4.89,
                            "top1_acc": 0.245,
                            "purity": 0.41,
                            "von_neumann_entropy": 1.29,
                            "mcweeny_residual": 0.008,
                        },
                        {
                            "event": "block_diagnostics",
                            "run_key": "unit_modular_run",
                            "step": 50,
                            "blocks": [
                                {
                                    "layer_idx": 0,
                                    "block_name": "ket_mixer_0",
                                    "purity": 0.42,
                                    "von_neumann_entropy": 1.25,
                                    "mcweeny_residual": 0.007,
                                }
                            ],
                        },
                        {
                            "event": "finish",
                            "run_key": "unit_modular_run",
                            "status": "CRASHED",
                            "wall_min": 1.2,
                        },
                    ],
                }
            ).encode("utf-8"),
            headers=hdrs,
        )
        assert st1 == 200

        st_d, body_d = _http_req(f"http://127.0.0.1:{port}/api/runs/unit_modular_run/diagnostics")
        assert st_d == 200
        diag = json.loads(body_d)
        assert diag["count"] == 1
        assert diag["blocks"][0]["block_name"] == "ket_mixer_0"

        st_s, body_s = _http_req(f"http://127.0.0.1:{port}/api/snapshot")
        assert st_s == 200
        snap = json.loads(body_s)
        by_key = {r["key"]: r for r in snap["runs_catalog"]}
        assert "unit_modular_run" in by_key
        row = by_key["unit_modular_run"]
        assert row["repo"] == "quantum_dl_modular"
        assert row["ps_alive"] is False
        assert row["best_top1"] == pytest.approx(24.5, abs=0.05)

        html = render_html_dashboard(state["latest_snap"])
        assert "quantum_dl_modular" in html
        assert "evalHorizonMode" in html
        assert "/api/runs/" in html


def test_experiment_logger_ships_via_log_shipper(tmp_path: Path) -> None:
    """Verify StandardizedExperimentLogger streams intent, step, eval, and finish via LogShipper."""
    tok = "logger-ship-tok"
    with _ephemeral_server(tmp_path / "srv", ingest_token=tok) as (port, _):
        shipper = LogShipper(
            ingest_url=f"http://127.0.0.1:{port}/api/ingest",
            ingest_token=tok,
            repo="quantumdlblocks",
            timeout_s=2.0,
            max_queue=64,
        )
        spec = ExperimentIntentSpec(
            run_key="logger_shipper_test_run",
            wave_id="W94",
            plan_id="EXPERIMENT_PLAN_999",
            task_domain="fineweb_speedrun",
            hypothesis_intent="Verify non-blocking LogShipper delivery from StandardizedExperimentLogger",
            architecture_summary="KetFlowTest d=256",
            hardware_budget="Unit Test",
            batch_size=8,
            seq_len=128,
            total_steps=20,
            target_tokens_M=100.0,
            params_M=12.5,
        )
        logger = StandardizedExperimentLogger(
            spec=spec,
            live_logs_dir=tmp_path / "client_logs",
            model_cards_dir=tmp_path / "client_cards",
            shipper=shipper,
        )
        logger.log_step(step=10, train_ce=5.5, tok_per_s=10000.0, tokens_M=50.0)
        logger.log_eval(step=20, metrics={"tokens_M": 100.0, "val_ce": 4.25, "top1_acc": 31.2})
        logger.finalize()
        shipper.close()

        _, body_s = _http_req(f"http://127.0.0.1:{port}/api/snapshot")
        snap = json.loads(body_s)
        by_key = {r["key"]: r for r in snap["runs_catalog"]}
        assert "logger_shipper_test_run" in by_key
        assert by_key["logger_shipper_test_run"]["best_val_ce"] == pytest.approx(4.25, abs=0.01)


def test_log_shipper_overflow_drops_oldest_nonblocking() -> None:
    """Verify bounded queue drops oldest events when full without blocking or raising."""
    shipper = LogShipper(
        ingest_url="http://127.0.0.1:1/unreachable",
        ingest_token="x",
        max_queue=4,
        timeout_s=0.05,
        batch_interval_s=0.5,
    )
    t0 = time.monotonic()
    for i in range(50):
        shipper.emit("step", "overflow_run", {"step": i})
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert shipper.dropped_count >= 1
    shipper.close(timeout_s=0.2)


def test_slim_server_no_torch_or_numpy_subprocess(tmp_path: Path) -> None:
    """Verify slim server imports cleanly with sys.modules['torch']=None and sys.modules['numpy']=None."""
    code = (
        "import json, sys, tempfile, threading, urllib.request\n"
        "from pathlib import Path\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['numpy'] = None\n"
        "from qdlblocks.benchmarks.http_server import ServerConfig, create_benchmark_http_server\n"
        f"tp = Path({json.dumps(str(tmp_path))})\n"
        "srv, st = create_benchmark_http_server(config=ServerConfig(\n"
        "    host='127.0.0.1', port=0, configs_dir=tp/'c', model_cards_dir=tp/'m',\n"
        "    live_logs_dir=tp/'l', include_historical_specs=False, start_bg_poller=False,\n"
        "    initial_skip_remote_poll=True, db_path=tp/'b.db'))\n"
        "t = threading.Thread(target=srv.serve_forever, daemon=True)\n"
        "t.start()\n"
        "try:\n"
        "    with urllib.request.urlopen(f'http://127.0.0.1:{srv.server_address[1]}/api/health', timeout=2.0) as r:\n"
        "        d = json.loads(r.read().decode('utf-8'))\n"
        "    assert d['ok'] is True and d['status'] == 'healthy'\n"
        "finally:\n"
        "    srv.shutdown(); srv.server_close(); st['db'].close()\n"
    )
    env = {**os.environ, "QDL_SLIM_SERVER": "1", "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Slim server subprocess failed:\n{proc.stderr}\n{proc.stdout}"


def test_qdl_data_dir_subprocess_no_db_path_and_routes(tmp_path: Path) -> None:
    """Track 1: Launching monitor_colab_runs.py with QDL_DATA_DIR and NO --db-path uses QDL_DATA_DIR/benchmarks.db."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    data_dir = tmp_path / "gcp_data"
    env = {
        **os.environ,
        "QDL_DATA_DIR": str(data_dir),
        "QDL_SLIM_SERVER": "1",
        "QDL_DISABLE_BG_POLLER": "1",
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "monitor_colab_runs.py"),
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-bg-poller",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health: dict[str, object] | None = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2.0)
                pytest.fail(f"monitor_colab_runs exited early ({proc.returncode}): {err}\n{out}")
            try:
                st_h, body_h = _http_req(f"http://127.0.0.1:{port}/api/health", timeout=1.0)
                if st_h == 200:
                    health = json.loads(body_h)
                    break
            except Exception:
                time.sleep(0.15)
        assert health is not None and health.get("ok") is True
        assert health.get("db_path") == str(data_dir / "benchmarks.db")
        assert (data_dir / "benchmarks.db").exists()

        st_arch, arch_html = _http_req(f"http://127.0.0.1:{port}/architecture", timeout=5.0)
        assert st_arch == 200 and "<html" in arch_html.lower()
        st_vis, vis_html = _http_req(f"http://127.0.0.1:{port}/visualizer", timeout=5.0)
        assert st_vis == 200 and "<html" in vis_html.lower()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def test_same_step_screening_and_official_eval_scopes_and_reload(tmp_path: Path) -> None:
    """Track 2: Verify screening_65k + official_10m at the same step both survive ingest & /api/reload."""
    tok = "scope-test-tok"
    with _ephemeral_server(tmp_path, ingest_token=tok) as (port, _):
        hdrs = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        events = [
            {"event": "intent", "run_key": "scope_run_1", "repo": "quantum_dl_modular", "total_steps": 500},
            {
                "event": "eval",
                "run_key": "scope_run_1",
                "step": 250,
                "tokens_M": 4.096,
                "eval_scope": "screening_65k",
                "val_ce": 4.12,
                "hot_val_ce": 4.15,
                "fast_ema_val_ce": 4.13,
                "slow_ema_val_ce": 4.12,
                "top1_acc": 0.312,
            },
            {
                "event": "eval",
                "run_key": "scope_run_1",
                "step": 250,
                "tokens_M": 4.096,
                "eval_scope": "official_10m",
                "val_ce": 4.28,
                "top1_acc": 0.295,
            },
        ]
        st_i, _ = _http_req(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body=json.dumps({"event": "batch", "events": events}).encode("utf-8"),
            headers=hdrs,
        )
        assert st_i == 200

        st_r, _ = _http_req(f"http://127.0.0.1:{port}/api/reload", method="POST", body=b"{}")
        assert st_r == 200

        st_s, body_s = _http_req(f"http://127.0.0.1:{port}/api/snapshot")
        assert st_s == 200
        snap = json.loads(body_s)
        by_key = {r["key"]: r for r in snap["runs_catalog"]}
        row = by_key["scope_run_1"]
        assert any(e.get("eval_scope") == "screening_65k" for e in (row.get("evals") or []))
        assert float(row.get("best_val_ce") or 0.0) == pytest.approx(4.12, abs=1e-3)
        assert float(row.get("official_10m_val_ce") or 0.0) == pytest.approx(4.28, abs=1e-3)
        assert float(row.get("official_10m_top1_acc") or 0.0) == pytest.approx(29.5, abs=0.1)

        st_d, body_d = _http_req(f"http://127.0.0.1:{port}/api/runs/scope_run_1/diagnostics")
        assert st_d == 200
        diag_scopes = {e.get("eval_scope") for e in (json.loads(body_d).get("evals") or [])}
        assert diag_scopes == {"screening_65k", "official_10m"}


def test_db_unified_convert_modular_run_handles_nulls(tmp_path: Path) -> None:
    """Track 4: _convert_modular_run must safely handle NULL EMA and thermal gap values."""
    from qdlblocks.benchmarks.db_unified import _convert_modular_run

    class _SqliteDict(dict):
        def __getitem__(self, k: str):
            return self.get(k)

    row = _SqliteDict(
        {
            "run_key": "mod_null_test",
            "wave_id": "W95",
            "wave_num": 95.0,
            "run_tier": "component_ablation",
            "arch_family": "multi_reg",
            "status": "RUNNING",
            "params_M": 12.5,
            "target_tokens_M": 16.0,
            "live_tokens_M": 2.0,
            "current_step": 100,
            "total_steps": 1000,
            "best_val_ce": None,
            "best_val_ppl": None,
            "best_top1_acc": None,
            "best_eval_state": "hot",
            "latest_hot_val_ce": 4.9,
            "latest_fast_ema_val_ce": None,
            "latest_slow_ema_val_ce": None,
            "latest_thermal_gap": None,
            "mean_purity": None,
            "mean_von_neumann_entropy": None,
            "final_mcweeny_residual": None,
            "wall_min": None,
            "avg_tok_per_s": None,
        }
    )
    eval_rows = [
        _SqliteDict(
            {
                "eval_idx": 1,
                "step": 50,
                "tokens_M": 1.0,
                "elapsed_min": 0.2,
                "val_ce": 4.9,
                "val_ppl": None,
                "top1_acc": None,
                "top5_acc": None,
                "hot_val_ce": None,
                "fast_ema_val_ce": None,
                "slow_ema_val_ce": None,
                "effective_val_ce": None,
                "thermal_gap_fast": None,
                "thermal_gap_slow": None,
                "eval_scope": "screening_65k",
            }
        )
    ]
    step_rows = [
        _SqliteDict(
            {
                "step": 10,
                "tokens_M": 0.5,
                "elapsed_min": None,
                "train_ce": None,
                "tok_per_s": None,
            }
        )
    ]
    entry, card = _convert_modular_run(row, eval_rows, step_rows, tmp_path / "cards")
    assert entry["evals"][0]["hot_val_ce"] is None
    assert entry["evals"][0]["fast_ema_val_ce"] is None
    assert entry["evals"][0]["slow_ema_val_ce"] is None
    assert entry["evals"][0]["thermal_gap_fast"] is None
    assert entry["fast_ema_val_ce"] is None
    assert entry["slow_ema_val_ce"] is None
    assert entry["steps"][0]["train_ce"] == 0.0
    assert card["run_key"] == "mod_null_test"


def test_path_traversal_batch_updates_and_repo_canonicalization(tmp_path: Path) -> None:
    """Track 4: Reject traversal run_keys with 400, update all batch runs, and normalize repo casing."""
    db_file = tmp_path / "canonical.db"
    db = BenchmarkSQLiteDB(db_path=db_file)
    try:
        db.upsert_run({"key": "legacy_lower_run", "repo": "quantumdlblocks", "run_state": "COMPLETED"})
        db._conn.execute("UPDATE runs SET repo = 'quantumdlblocks' WHERE run_key = 'legacy_lower_run'")
        db._conn.commit()
    finally:
        db.close()

    con = sqlite3.connect(str(db_file))
    try:
        ensure_unified_schema(con)
        repos = {r[0] for r in con.execute("SELECT DISTINCT repo FROM runs").fetchall()}
        assert "quantumdlblocks" not in repos
        assert "QuantumDLBlocks" in repos
    finally:
        con.close()

    tok = "sec-batch-tok"
    with _ephemeral_server(tmp_path, ingest_token=tok) as (port, state):
        for bad_url in (
            f"http://127.0.0.1:{port}/api/model-cards/..%2F..%2Fetc%2Fpasswd",
            f"http://127.0.0.1:{port}/api/runs/..%2Fsecret/diagnostics",
        ):
            st_bad, _ = _http_req(bad_url)
            assert st_bad == 400

        hdrs = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        st_ing_bad, _ = _http_req(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body=json.dumps({"event": "step", "run_key": "../escape_key", "step": 1}).encode("utf-8"),
            headers=hdrs,
        )
        assert st_ing_bad == 400

        batch = {
            "event": "batch",
            "events": [
                {"event": "eval", "run_key": "batch_run_a", "repo": "quantumdlblocks", "step": 10, "val_ce": 4.5, "tokens_M": 1.0},
                {"event": "eval", "run_key": "batch_run_b", "repo": "quantum_dl_modular", "step": 20, "val_ce": 4.2, "tokens_M": 2.0},
                {"event": "log_chunk", "run_key": "batch_run_b", "text": "[STEP 00020] train_ce=4.20\n"},
            ],
        }
        st_ok, _ = _http_req(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body=json.dumps(batch).encode("utf-8"),
            headers=hdrs,
        )
        assert st_ok == 200
        assert "batch_run_a" in state["cards_by_key"]
        assert "batch_run_b" in state["cards_by_key"]
        st_h, body_h = _http_req(f"http://127.0.0.1:{port}/api/health")
        assert st_h == 200
        rcounts = json.loads(body_h)["repos_counts"]
        assert "quantumdlblocks" not in rcounts
        assert rcounts.get("QuantumDLBlocks", 0) >= 1
        assert rcounts.get("quantum_dl_modular", 0) >= 1

