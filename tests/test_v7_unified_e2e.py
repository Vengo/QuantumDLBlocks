"""Opaque-Box Unified Port 8765 WebUI, Push Ingestion, & GCP Bundle E2E Suite (F10–F12, R5).

Derived strictly from:
    - `/home/festivity/agy/QuantumDLBlocks/.agents/teamwork/ORIGINAL_REQUEST.md`
    - `/home/festivity/agy/QuantumDLBlocks/.agents/teamwork/teamwork_preview_orchestrator_v7/PROJECT.md`

Safety & Isolation Invariants (R5):
    - Every HTTP server test binds `host="127.0.0.1"`, `port=0` (OS-assigned ephemeral port).
    - Every SQLite DB, log directory, model card directory, and config directory lives inside
      pytest's `tmp_path`. Live port `8765` and live `.cache/benchmarks.db` are NEVER touched.
    - GCP verification runs strictly locally (no cloud provisioning).
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from typing import Any, Iterator
import urllib.error
import urllib.request

import pytest

QDLBLOCKS_ROOT = Path("/home/festivity/agy/QuantumDLBlocks")
QDLBLOCKS_SRC = QDLBLOCKS_ROOT / "src"
VENV_PYTHON = str(QDLBLOCKS_ROOT / ".venv" / "bin" / "python")

for _p in (str(QDLBLOCKS_ROOT), str(QDLBLOCKS_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ==============================================================================
# Ephemeral Server & HTTP Helpers (Strictly Ephemeral port=0 + tmp_path)
# ==============================================================================


@contextmanager
def _ephemeral_server(tmp_path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Spin up an isolated benchmark HTTP server on `127.0.0.1:0` backed by `tmp_path`."""
    from scripts.monitor_colab_runs import create_benchmark_http_server

    configs_dir = tmp_path / "configs"
    cards_dir = tmp_path / "model_cards"
    logs_dir = tmp_path / "live_logs"
    db_path = tmp_path / "benchmarks.db"
    for d in (configs_dir, cards_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    server, state = create_benchmark_http_server(
        host="127.0.0.1",
        port=0,
        configs_dir=configs_dir,
        model_cards_dir=cards_dir,
        live_logs_dir=logs_dir,
        include_historical_specs=False,
        start_bg_poller=False,
        initial_skip_remote_poll=True,
        db_path=db_path,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        db_obj = state.get("db")
        if db_obj is not None and hasattr(db_obj, "close"):
            db_obj.close()


def _http_request(
    url: str,
    method: str = "GET",
    body_bytes: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Perform an HTTP request and return `(status_code, response_text)` without raising on 4xx."""
    req = urllib.request.Request(url, data=body_bytes, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return int(err.code), err.read().decode("utf-8", errors="replace")


def _post_ingest_event(
    port: int,
    token: str,
    event_type: str,
    repo: str,
    run_key: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Send a structured incremental event to `POST /api/ingest`."""
    body = json.dumps(
        {
            "event_type": event_type,
            "repo": repo,
            "run_key": run_key,
            "payload": payload,
        }
    ).encode("utf-8")
    status, text = _http_request(
        f"http://127.0.0.1:{port}/api/ingest",
        method="POST",
        body_bytes=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    return status, json.loads(text) if text else {}


def _discover_qdl_log_shipper() -> Any:
    """Resolve `LogShipper` from `qdlblocks.benchmarks` lazily."""
    for mod_name in (
        "qdlblocks.benchmarks.experiment_logger",
        "qdlblocks.benchmarks.log_shipper",
        "qdlblocks.benchmarks",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "LogShipper"):
            return getattr(mod, "LogShipper")
    raise AssertionError("Contracted `LogShipper` class not found in `qdlblocks.benchmarks`.")


def _all_catalog_runs(snap: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect runs across snapshot catalog buckets."""
    runs: list[dict[str, Any]] = []
    for key in ("runs_catalog", "fineweb_edu_catalog", "micro_runs_catalog"):
        items = snap.get(key, [])
        if isinstance(items, list):
            runs.extend(items)
    return runs


# ==============================================================================
# Tier 1: Primary Happy-Path Unified WebUI & Push Ingest Tests (F10, F11)
# ==============================================================================


def test_tier1_f10_unified_snapshot_both_repos_and_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 1 (F10): Unified `/api/snapshot` serves both repos and React HTML exposes filter/EMA/diagnostics."""
    token = "test-unified-token-f10"
    monkeypatch.setenv("QDL_INGEST_TOKEN", token)

    with _ephemeral_server(tmp_path) as (port, _):
        s1, _ = _post_ingest_event(
            port,
            token,
            "intent",
            "QuantumDLBlocks",
            "qdl_w44_kronecker_test",
            {
                "wave_id": "W44",
                "task_domain": "fineweb_speedrun",
                "target_tokens_M": 100.0,
                "architecture_summary": "NgramCalibratedKroneckerBornGPT",
            },
        )
        assert s1 == 200
        s2, _ = _post_ingest_event(
            port,
            token,
            "intent",
            "quantum_dl_modular",
            "mod_v7_16m_ablation",
            {
                "wave_id": "W93_V7",
                "task_domain": "fineweb_speedrun",
                "target_tokens_M": 16.384,
                "architecture_summary": "MultiRegisterV7GPT",
            },
        )
        assert s2 == 200
        s3, _ = _post_ingest_event(
            port,
            token,
            "eval",
            "quantum_dl_modular",
            "mod_v7_16m_ablation",
            {
                "eval_idx": 1,
                "step": 1000,
                "tokens_M": 16.384,
                "hot_val_ce": 4.82,
                "fast_ema_val_ce": 4.81,
                "slow_ema_val_ce": 4.80,
                "top1_acc": 0.2645,
                "purity": 0.34,
                "von_neumann_entropy": 1.42,
                "mcweeny_residual": 0.012,
                "kraus_stiefel_err": 0.0005,
            },
        )
        assert s3 == 200

        st_snap, body_snap = _http_request(f"http://127.0.0.1:{port}/api/snapshot")
        assert st_snap == 200
        snap = json.loads(body_snap)
        by_key = {r["key"]: r for r in _all_catalog_runs(snap)}
        assert "qdl_w44_kronecker_test" in by_key
        assert "mod_v7_16m_ablation" in by_key

        assert by_key["qdl_w44_kronecker_test"].get("repo") == "QuantumDLBlocks"
        mod_run = by_key["mod_v7_16m_ablation"]
        assert mod_run.get("repo") == "quantum_dl_modular"
        assert mod_run.get("slow_ema_val_ce") == pytest.approx(4.80, abs=1e-2) or mod_run.get("best_val_ce") == pytest.approx(4.80, abs=1e-2)
        assert mod_run.get("mean_purity") == pytest.approx(0.34, abs=1e-3) or mod_run.get("purity") == pytest.approx(0.34, abs=1e-3)

        # Verify repo query filtering if supported or client-side UI filter controls
        st_html, html = _http_request(f"http://127.0.0.1:{port}/")
        assert st_html == 200
        html_low = html.lower()
        assert "quantum_dl_modular" in html_low and "quantumdlblocks" in html_low, (
            "React UI HTML must expose repo filter options for both repositories"
        )
        assert "fast_ema" in html_low and "slow_ema" in html_low, (
            "React UI HTML must expose multi-horizon EMA toggle (`hot`/`fast_ema`/`slow_ema`)"
        )
        assert "purity" in html_low and ("entropy" in html_low or "stiefel" in html_low), (
            "React UI HTML must expose quantum diagnostics (purity, entropy, Stiefel error)"
        )


def test_tier1_f11_authenticated_ingest_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 1 (F11): Authenticated `/api/ingest` accepts block diagnostics and `/api/health` returns 200."""
    token = "secret-f11-token"
    monkeypatch.setenv("QDL_INGEST_TOKEN", token)

    with _ephemeral_server(tmp_path) as (port, _):
        st_health, body_health = _http_request(f"http://127.0.0.1:{port}/api/health")
        assert st_health == 200
        health_json = json.loads(body_health)
        assert health_json.get("ok") is True or health_json.get("status") == "ok"

        st_i, _ = _post_ingest_event(
            port,
            token,
            "intent",
            "quantum_dl_modular",
            "v7_diag_run",
            {"wave_id": "W93_V7", "task_domain": "fineweb_speedrun", "target_tokens_M": 16.384},
        )
        assert st_i == 200

        st_d, _ = _post_ingest_event(
            port,
            token,
            "block_diagnostics",
            "quantum_dl_modular",
            "v7_diag_run",
            {
                "step": 200,
                "blocks": [
                    {
                        "layer_idx": 0,
                        "block_name": "attn_0",
                        "purity": 0.31,
                        "von_neumann_entropy": 1.55,
                        "mcweeny_residual": 0.01,
                    }
                ],
            },
        )
        assert st_d == 200

        st_get, body_get = _http_request(f"http://127.0.0.1:{port}/api/runs/v7_diag_run/diagnostics")
        assert st_get == 200
        diag_json = json.loads(body_get)
        assert "v7_diag_run" in json.dumps(diag_json)
        assert "attn_0" in json.dumps(diag_json)


# ==============================================================================
# Tier 2: Boundaries, Auth Errors, Unit & Tier Normalization (F10, F11)
# ==============================================================================


def test_tier2_f10_top1_unit_and_16m_tier_normalization() -> None:
    """Tier 2 (F10): Fractional `top1_acc` normalizes to `0..100`% and `16.384M` FineWeb ablation is not `micro`."""
    from qdlblocks.benchmarks.db import classify_run_tier

    # 16.384M FineWeb ablation from quantum_dl_modular must NOT be demoted to micro_verification
    tier = classify_run_tier(
        "multi_reg_v7_16m_a100",
        {"target_tokens_M": 16.384, "repo": "quantum_dl_modular", "task_domain": "fineweb_speedrun"},
        wave_id="W93_V7",
    )
    assert tier != "micro_verification", (
        f"16.384M quantum_dl_modular ablation misclassified as `{tier}`"
    )

    # Check unit normalization helper or snapshot normalization via wave_ingestor/db
    from qdlblocks.benchmarks.wave_ingestor import normalize_raw_result_to_model_card

    card_frac = normalize_raw_result_to_model_card(
        {
            "run_key": "mod_frac_top1_test",
            "repo": "quantum_dl_modular",
            "best_val_ce": 4.8128,
            "best_top1": 0.2617,
            "target_tokens_M": 16.384,
        }
    )
    top1_frac = float(card_frac.get("telemetry", {}).get("best_top1") or 0.0)
    assert 25.0 <= top1_frac <= 27.0, f"Expected fractional 0.2617 normalized to ~26.17%, got {top1_frac}"

    card_pct = normalize_raw_result_to_model_card(
        {
            "run_key": "qdl_pct_top1_test",
            "repo": "QuantumDLBlocks",
            "best_val_ce": 4.8128,
            "best_top1": 26.17,
            "target_tokens_M": 100.0,
        }
    )
    top1_pct = float(card_pct.get("telemetry", {}).get("best_top1") or 0.0)
    assert 25.0 <= top1_pct <= 27.0, f"Expected percentage 26.17 preserved as ~26.17%, got {top1_pct}"


def test_tier2_f11_ingest_auth_401_and_malformed_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2 (F11): `POST /api/ingest` returns `401` on missing/wrong token and `400` on malformed JSON."""
    token = "strict-bearer-secret"
    monkeypatch.setenv("QDL_INGEST_TOKEN", token)

    with _ephemeral_server(tmp_path) as (port, _):
        valid_body = json.dumps({"run_key": "auth_probe_run", "event_type": "intent", "payload": {}}).encode("utf-8")

        # Missing Authorization header -> 401
        st_missing, _ = _http_request(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body_bytes=valid_body,
            headers={"Content-Type": "application/json"},
        )
        assert st_missing == 401, f"Expected 401 on missing token, got {st_missing}"

        # Wrong Authorization token -> 401
        st_wrong, _ = _http_request(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body_bytes=valid_body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
        )
        assert st_wrong == 401, f"Expected 401 on wrong token, got {st_wrong}"

        # Malformed JSON with valid token -> 400
        st_bad_json, _ = _http_request(
            f"http://127.0.0.1:{port}/api/ingest",
            method="POST",
            body_bytes=b"{malformed-json",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        assert st_bad_json == 400, f"Expected 400 on malformed JSON, got {st_bad_json}"


def test_tier2_f11_qdlblocks_log_shipper_unreachable_nonblocking() -> None:
    """Tier 2 (F11): `qdlblocks` `LogShipper` drops/buffers cleanly when ingest server is unreachable."""
    shipper_cls = _discover_qdl_log_shipper()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    shipper = shipper_cls(
        ingest_url=f"http://127.0.0.1:{dead_port}/api/ingest",
        ingest_token="unused",
        repo="QuantumDLBlocks",
        timeout_s=0.1,
        max_queue=16,
    )
    try:
        for i in range(10):
            shipper.emit("step", "offline_shipper_test", {"step": i, "train_ce": 6.0})
        shipper.flush(timeout_s=0.5)
    finally:
        shipper.close(timeout_s=0.5)


# ==============================================================================
# Tier 3: Cross-Feature E2E Flow & Restart Persistence (F10 + F11)
# ==============================================================================


def test_tier3_f10_f11_shipper_to_ingest_restart_ui_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 3: `LogShipper` -> `POST /api/ingest` -> SQLite persistence across restart and `/api/reload`."""
    token = "restart-e2e-token"
    monkeypatch.setenv("QDL_INGEST_TOKEN", token)
    shipper_cls = _discover_qdl_log_shipper()
    run_key = "v7_shipper_restart_e2e_run"

    # Server Instance #1
    with _ephemeral_server(tmp_path) as (port1, _):
        shipper = shipper_cls(
            ingest_url=f"http://127.0.0.1:{port1}/api/ingest",
            ingest_token=token,
            repo="quantum_dl_modular",
            timeout_s=2.0,
            max_queue=64,
        )
        try:
            shipper.emit(
                "intent",
                run_key,
                {
                    "wave_id": "W93_V7",
                    "task_domain": "fineweb_speedrun",
                    "target_tokens_M": 16.384,
                    "architecture_summary": "MultiRegisterV7GPT",
                },
            )
            shipper.emit("step", run_key, {"step": 50, "train_ce": 5.42, "tokens_M": 0.8192, "tok_per_s": 12000.0})
            shipper.emit(
                "eval",
                run_key,
                {
                    "eval_idx": 1,
                    "step": 100,
                    "tokens_M": 1.6384,
                    "hot_val_ce": 4.91,
                    "fast_ema_val_ce": 4.89,
                    "slow_ema_val_ce": 4.88,
                    "top1_acc": 0.254,
                    "purity": 0.37,
                    "von_neumann_entropy": 1.38,
                    "kraus_stiefel_err": 0.0004,
                },
            )
            shipper.emit("log_chunk", run_key, {"text": "[STEP 00050] train_ce=5.4200\n"})
            shipper.emit("finish", run_key, {"completed": True, "best_val_ce": 4.88})
            shipper.flush(timeout_s=3.0)
        finally:
            shipper.close(timeout_s=0.5)

        st1, body1 = _http_request(f"http://127.0.0.1:{port1}/api/snapshot")
        assert st1 == 200
        keys1 = {r["key"] for r in _all_catalog_runs(json.loads(body1))}
        assert run_key in keys1, f"Ingested run `{run_key}` missing from snapshot before restart"

    # Server Instance #2 on brand new ephemeral port, reusing same `tmp_path` SQLite DB & artifacts
    with _ephemeral_server(tmp_path) as (port2, _):
        st2, body2 = _http_request(f"http://127.0.0.1:{port2}/api/snapshot")
        assert st2 == 200
        snap2 = json.loads(body2)
        by_key2 = {r["key"]: r for r in _all_catalog_runs(snap2)}
        assert run_key in by_key2, f"Run `{run_key}` did not persist across server restart!"
        row2 = by_key2[run_key]
        assert row2.get("repo") == "quantum_dl_modular"
        assert float(row2.get("best_val_ce") or 0.0) == pytest.approx(4.88, abs=0.05)
        evals2 = row2.get("evals") or []
        assert len(evals2) >= 1, "Ingested evals must persist across restart"
        assert float(evals2[0].get("slow_ema_val_ce") or 0.0) == pytest.approx(4.88, abs=1e-3)
        assert float(evals2[0].get("purity") or 0.0) == pytest.approx(0.37, abs=1e-3)

        st_rel, _ = _http_request(f"http://127.0.0.1:{port2}/api/reload", method="POST", body_bytes=b"{}")
        assert st_rel == 200
        st3, body3 = _http_request(f"http://127.0.0.1:{port2}/api/snapshot")
        assert st3 == 200
        row3 = {r["key"]: r for r in _all_catalog_runs(json.loads(body3))}[run_key]
        evals3 = row3.get("evals") or []
        assert len(evals3) >= 1, "Ingested evals wiped on POST /api/reload!"
        assert float(row3.get("hot_val_ce") or 0.0) == pytest.approx(4.91, abs=1e-3)
        assert float(row3.get("fast_ema_val_ce") or 0.0) == pytest.approx(4.89, abs=1e-3)
        assert float(row3.get("slow_ema_val_ce") or 0.0) == pytest.approx(4.88, abs=1e-3)
        assert float(row3.get("mean_purity") or 0.0) == pytest.approx(0.37, abs=1e-3)


# ==============================================================================
# Tier 4: GCP Deployment Bundle & Slim Container Verification (F12, R5)
# ==============================================================================


def test_tier4_f12_gcp_bundle_and_lazy_torch_import() -> None:
    """Tier 4 (F12): Verify slim GCP bundle artifacts and lazy `torch` import in `active_compute_and_eval_normalizer`."""
    required_files = [
        QDLBLOCKS_ROOT / "Dockerfile",
        QDLBLOCKS_ROOT / ".dockerignore",
        QDLBLOCKS_ROOT / "docker-compose.yml",
        QDLBLOCKS_ROOT / ".env.example",
        QDLBLOCKS_ROOT / "docs" / "GCP_DEPLOYMENT.md",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required GCP deployment artifact: {path}"

    dockerfile = (QDLBLOCKS_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.11" in dockerfile.lower()
    assert "monitor_colab_runs" in dockerfile or "uvicorn" in dockerfile or "entrypoint" in dockerfile.lower()
    # Must NOT pull multi-GB CUDA torch wheel inside the lightweight monitoring container
    assert "torch==" not in dockerfile.lower() and "pip install torch" not in dockerfile.lower(), (
        "GCP Dockerfile should remain lightweight without installing multi-GB PyTorch"
    )

    compose = (QDLBLOCKS_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    env_ex = (QDLBLOCKS_ROOT / ".env.example").read_text(encoding="utf-8")
    gcp_doc = (QDLBLOCKS_ROOT / "docs" / "GCP_DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "QDL_INGEST_TOKEN" in env_ex and "QDL_INGEST_TOKEN" in compose
    assert "8765" in compose and "volumes:" in compose
    assert "wal" in gcp_doc.lower() or "persistent" in gcp_doc.lower()

    # Verify `active_compute_and_eval_normalizer` and `db` import cleanly WITHOUT torch present
    probe_code = (
        "import sys; sys.modules['torch'] = None; "
        "import qdlblocks.benchmarks.active_compute_and_eval_normalizer as m; "
        "import qdlblocks.benchmarks.db as db; "
        "print('LAZY_TORCH_OK', hasattr(m, 'compute_active_dense_tflops'))"
    )
    proc = subprocess.run(
        [VENV_PYTHON, "-c", probe_code],
        cwd=str(QDLBLOCKS_ROOT),
        env={**os.environ, "PYTHONPATH": str(QDLBLOCKS_SRC)},
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert proc.returncode == 0 and "LAZY_TORCH_OK True" in proc.stdout, (
        f"Server modules failed lazy-torch import check!\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    )
