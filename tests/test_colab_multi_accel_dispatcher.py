"""Unit tests for `scripts/colab_multi_accel_dispatcher.py` (`Milestone M3 / F6`)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile
import threading
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DISPATCHER_PATH = REPO_ROOT / "scripts" / "colab_multi_accel_dispatcher.py"


def _load_dispatcher():
    spec = importlib.util.spec_from_file_location("colab_multi_accel_dispatcher", DISPATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_exec_file_arg(cmd: list[str]) -> Path:
    idx = cmd.index("-f")
    return Path(cmd[idx + 1])


class _FakeColabSubprocessHarness:
    """Thread-safe fake `colab` CLI subprocess runner for deterministic dispatcher tests."""

    def __init__(self, tmp_path: Path, v6_only_job_key: str = "") -> None:
        self.tmp_path = tmp_path
        self.v6_only_job_key = v6_only_job_key
        self.commands: list[list[str]] = []
        self.stop_order: list[str] = []
        self.in_flight = 0
        self.max_concurrent = 0
        self._state_lock = threading.Lock()
        self.poll_counts: dict[str, int] = {}
        self.active_job_by_session: dict[str, str] = {}

    def __call__(self, cmd: list[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
        del timeout_sec
        with self._state_lock:
            self.in_flight += 1
            if self.in_flight > self.max_concurrent:
                self.max_concurrent = self.in_flight
            self.commands.append(list(cmd))

        try:
            time.sleep(0.01)
            if "new" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "[colab] Session READY.\n", "")
            if "stop" in cmd:
                sess = cmd[cmd.index("-s") + 1]
                self.stop_order.append(sess)
                return subprocess.CompletedProcess(cmd, 0, "[colab] Session terminated.\n", "")
            if "sessions" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if "exec" in cmd:
                return self._handle_exec(cmd)
            return subprocess.CompletedProcess(cmd, 1, "", f"Unsupported fake colab cmd: {cmd}")
        finally:
            with self._state_lock:
                self.in_flight -= 1

    def _handle_exec(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        sess = cmd[cmd.index("-s") + 1]
        script_text = _extract_exec_file_arg(cmd).read_text(encoding="utf-8")
        if "SYNC_OK:" in script_text:
            return subprocess.CompletedProcess(cmd, 0, "SYNC_OK: /content/src/qdlblocks/__init__.py\n", "")
        if "CACHE_JSON:" in script_text:
            payload = {
                "drive_mounted": True,
                "val_ready": True,
                "present_shards": [1, 2, 3, 4],
                "missing_shards": [],
                "linked_from_drive": [],
            }
            return subprocess.CompletedProcess(cmd, 0, "CACHE_JSON:" + json.dumps(payload) + "\n", "")
        if "LAUNCH_DISPATCHED" in script_text:
            for key_cand in ("job_1", "job_2", "job_3_v6_heavy", "job_a", "job_b"):
                if key_cand in script_text:
                    self.active_job_by_session[sess] = key_cand
                    break
            return subprocess.CompletedProcess(cmd, 0, "LAUNCH_DISPATCHED\n", "")
        if "POLL_HARVEST:" in script_text:
            key = self.active_job_by_session.get(sess, "unknown_job")
            count = self.poll_counts.get(key, 0) + 1
            self.poll_counts[key] = count
            # Keep the V6-only job running for 2 extra poll cycles so V5E1 finishes and stops first.
            still_running = (key == self.v6_only_job_key) and (count < 3)
            log_text = f"step 10 Val CE: 3.4100\n" if still_running else f"step 50 Val CE: 3.3100\nCOMPLETED {key}\n"
            res_obj = {"key": key, "completed": not still_running, "best_val_ce": 3.3100}
            payload = {
                "pids": ["12345"] if still_running else [],
                "log_b64": base64.b64encode(log_text.encode("utf-8")).decode("ascii"),
                "stdout_b64": None,
                "json_b64": None if still_running else base64.b64encode(json.dumps(res_obj).encode("utf-8")).decode("ascii"),
                "extras": {},
                "log_tail": log_text,
            }
            return subprocess.CompletedProcess(cmd, 0, "POLL_HARVEST:" + json.dumps(payload) + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "ALIVE\n", "")


def test_tpu_only_enforcement_rejects_gpu_unless_explicit_override(tmp_path: Path) -> None:
    """Reject H100/G4/A100/L4/T4 manifests, slots, and sessions.json unless overridden with reason."""
    mod = _load_dispatcher()

    for gpu_kind in ("H100", "G4", "A100", "L4", "T4"):
        jobs = mod.parse_manifest_jobs(
            [
                {
                    "key": f"gpu_run_{gpu_kind.lower()}",
                    "session": "gpu_slot_1",
                    "gpu_variant": gpu_kind,
                    "script": "scripts/run_wave108_chinchilla_scaling.py",
                    "cli_args": "--target-tokens 1000",
                }
            ]
        )
        slots = [mod.make_session_slot("gpu_slot_1", gpu_kind)]
        with pytest.raises(mod.BackendGateError):
            mod.validate_backend_policy(jobs, slots, mod.BackendPolicy())

        # Override flag WITHOUT reason must still fail.
        with pytest.raises(mod.BackendGateError):
            mod.validate_backend_policy(jobs, slots, mod.BackendPolicy(allow_unverified_gpu=True, gpu_verified_reason="   "))

        # Override flag WITH non-empty reason succeeds and records override_active=True.
        rep = mod.validate_backend_policy(
            jobs,
            slots,
            mod.BackendPolicy(allow_unverified_gpu=True, gpu_verified_reason="Verified mosaic_gpu parity test"),
        )
        assert rep["override_active"] is True
        assert rep["gate_passed"] is True

    # GPU entry in sessions.json for a target slot must also be rejected.
    sess_file = tmp_path / "sessions.json"
    sess_file.write_text(
        json.dumps(
            {
                "tpu_slot_1": {
                    "name": "tpu_slot_1",
                    "variant": "GPU",
                    "accelerator": "G4",
                    "machine_shape": "STANDARD",
                    "running": True,
                }
            }
        ),
        encoding="utf-8",
    )
    sess_map = mod.load_sessions_state(sess_file)
    tpu_jobs = mod.parse_manifest_jobs(
        [{"key": "tpu_run", "session": "tpu_slot_1", "tpu_variant": "V5E1", "script": "scripts/run_wave108_chinchilla_scaling.py"}]
    )
    tpu_slots = [mod.make_session_slot("tpu_slot_1", "V5E1")]
    with pytest.raises(mod.BackendGateError):
        mod.validate_backend_policy(tpu_jobs, tpu_slots, mod.BackendPolicy(), sessions_map=sess_map)


def test_heterogeneous_v6e1_v5e1_dynamic_queue_routing() -> None:
    """Verify HBM bounds, preferred_tpu priority, work-stealing, depends_on affinity, and failed dep blocking."""
    mod = _load_dispatcher()
    slots = [
        mod.make_session_slot("tpu_v6", "V6E1"),
        mod.make_session_slot("tpu_v5", "V5E1"),
    ]
    jobs = mod.parse_manifest_jobs(
        [
            {
                "key": "light_neutral",
                "session": "tpu_v6",
                "tpu_variant": "V5E1",
                "preferred_tpu": "",
                "min_hbm_gb": 8.0,
                "priority": 100,
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--target-tokens 1000",
            },
            {
                "key": "heavy_v6_only",
                "session": "tpu_v6",
                "tpu_variant": "V6E1",
                "allowed_tpus": ["V6E1"],
                "min_hbm_gb": 24.0,
                "priority": 100,
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--target-tokens 1000",
            },
            {
                "key": "prefer_v5_train",
                "session": "tpu_v5",
                "tpu_variant": "V5E1",
                "preferred_tpu": "V5E1",
                "min_hbm_gb": 8.0,
                "priority": 100,
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--target-tokens 1000",
            },
            {
                "key": "eval_after_train",
                "session": "tpu_v5",
                "tpu_variant": "V5E1",
                "script": "scripts/eval_wave106_jax_tpu.py",
                "cli_args": "--checkpoint /content/w108_ckpts/prefer_v5_train_ema_final.pt",
            },
            {
                "key": "doomed_train",
                "session": "tpu_v5",
                "tpu_variant": "V5E1",
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--target-tokens 1000",
            },
            {
                "key": "blocked_eval",
                "session": "tpu_v5",
                "tpu_variant": "V5E1",
                "depends_on": ["doomed_train"],
                "script": "scripts/eval_wave106_jax_tpu.py",
                "cli_args": "--modes baseline",
            },
        ]
    )
    state = mod.DispatcherState(slots=slots, pending_jobs=jobs)

    # V5E1 cannot take heavy_v6_only (>16GB) or eval_after_train (dep incomplete); picks prefer_v5_train first.
    pick_v5 = mod.select_next_job_for_slot(slots[1], state)
    assert pick_v5 is not None and pick_v5.key == "prefer_v5_train"
    # V6E1 prefers heavy_v6_only over light_neutral and prefer_v5_train.
    pick_v6 = mod.select_next_job_for_slot(slots[0], state)
    assert pick_v6 is not None and pick_v6.key == "heavy_v6_only"

    # Once prefer_v5_train completes on tpu_v5, eval_after_train (inferred dep) pins to tpu_v5!
    state.completed_keys.add("prefer_v5_train")
    state.checkpoint_sessions["prefer_v5_train"] = "tpu_v5"
    state.pending_jobs = [j for j in state.pending_jobs if j.key not in ("prefer_v5_train", "heavy_v6_only")]
    assert mod.is_job_eligible_for_slot(
        next(j for j in state.pending_jobs if j.key == "eval_after_train"),
        slots[0],
        state,
        shared_drive_ckpts=False,
    ) is False
    assert mod.is_job_eligible_for_slot(
        next(j for j in state.pending_jobs if j.key == "eval_after_train"),
        slots[1],
        state,
        shared_drive_ckpts=False,
    ) is True

    # Failed dependency propagation blocks blocked_eval cleanly.
    state.failed_keys.add("doomed_train")
    state.pending_jobs = [j for j in state.pending_jobs if j.key != "doomed_train"]
    newly_blocked = mod.propagate_failed_dependencies(state)
    assert newly_blocked == ["blocked_eval"]
    assert "blocked_eval" in state.blocked_jobs


def test_sequential_colab_exec_lock_prevents_concurrency(tmp_path: Path) -> None:
    """Concurrent threads executing `colab exec` are strictly serialized (`max_concurrent == 1`) with flock."""
    mod = _load_dispatcher()
    harness = _FakeColabSubprocessHarness(tmp_path)
    lock_file = tmp_path / "live_logs" / ".colab_cli.lock"
    executor = mod.ColabCliExecutor(
        lock_path=lock_file,
        subprocess_runner=harness,
        dry_run=False,
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(executor.exec_python, f"tpu_slot_{(idx % 2) + 1}", f"print({idx})", 30, 1)
            for idx in range(8)
        ]
        results = [f.result() for f in futs]

    assert all(rc == 0 for rc, _, _ in results)
    assert harness.max_concurrent == 1
    assert lock_file.exists()


def test_wave108_109_bundle_sync_includes_existing_scripts(tmp_path: Path) -> None:
    """Dynamic Wave 108/109 bundle builder captures existing Wave 108 and Wave 109 scripts + jax modules."""
    mod = _load_dispatcher()

    # 1. Verify dynamic globbing in a synthetic mini-repo containing Wave 109 scripts.
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "src" / "qdlblocks_jax").mkdir(parents=True)
    (tmp_path / "scripts" / "run_wave108_chinchilla_scaling.py").write_text("# w108\n", encoding="utf-8")
    (tmp_path / "scripts" / "run_wave109_speedrun.py").write_text("# w109 run\n", encoding="utf-8")
    (tmp_path / "scripts" / "eval_wave109_p4.py").write_text("# w109 eval\n", encoding="utf-8")
    (tmp_path / "scripts" / "diag_wave109_mqar.py").write_text("# w109 diag\n", encoding="utf-8")
    (tmp_path / "scripts" / "custom_manifest_job.py").write_text("# custom\n", encoding="utf-8")

    jobs = mod.parse_manifest_jobs(
        [
            {
                "key": "w109_arm1",
                "session": "tpu_v6",
                "tpu_variant": "V6E1",
                "script": "scripts/custom_manifest_job.py",
                "cli_args": "--steps 10",
            }
        ]
    )
    extra = mod.collect_wave108_109_extra_paths(jobs, repo_root=tmp_path)
    assert "scripts/run_wave108_chinchilla_scaling.py" in extra
    assert "scripts/run_wave109_speedrun.py" in extra
    assert "scripts/eval_wave109_p4.py" in extra
    assert "scripts/diag_wave109_mqar.py" in extra
    assert "scripts/custom_manifest_job.py" in extra

    # 2. Verify real repo bundle tarball builds cleanly and includes `src/qdlblocks_jax` and Wave 108 script.
    real_jobs = mod.parse_manifest_jobs(
        [{"key": "w108_test", "session": "tpu_v5", "tpu_variant": "V5E1", "script": "scripts/run_wave108_chinchilla_scaling.py"}]
    )
    b64_payload, num_bytes, real_extra = mod.build_wave108_109_bundle_b64(real_jobs, repo_root=REPO_ROOT)
    assert num_bytes > 1024
    assert "scripts/run_wave108_chinchilla_scaling.py" in real_extra
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64_payload)), mode="r:xz") as tar:
        names = set(tar.getnames())
    assert "scripts/run_wave108_chinchilla_scaling.py" in names
    assert "src/qdlblocks_jax/wave108_fused_a2s2_and_schedules.py" in names


def _run_drive_symlink_probe(cmd: list[str], fake_drive_root: Path) -> subprocess.CompletedProcess[str]:
    code = _extract_exec_file_arg(cmd).read_text(encoding="utf-8")
    patched = code.replace("'/content/drive/MyDrive'", repr(str(fake_drive_root)))
    ns: dict[str, Any] = {}
    buf = io.StringIO()
    import contextlib

    with contextlib.redirect_stdout(buf):
        exec(patched, ns, ns)
    return subprocess.CompletedProcess(cmd, 0, buf.getvalue(), "")


def _run_unmounted_cache_probe(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    payload = {
        "drive_mounted": False,
        "val_ready": True,
        "present_shards": [1],
        "missing_shards": [2, 3],
        "linked_from_drive": [],
    }
    return subprocess.CompletedProcess(cmd, 0, "CACHE_JSON:" + json.dumps(payload) + "\n", "")


class _FakeDaemonResp:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeDaemonResp":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _poll_running_no_json(cmd: list[str], _t: float) -> subprocess.CompletedProcess[str]:
    payload = {"pids": ["999"], "log_b64": None, "stdout_b64": None, "json_b64": None, "extras": {}, "log_tail": "step 1\n"}
    return subprocess.CompletedProcess(cmd, 0, "POLL_HARVEST:" + json.dumps(payload) + "\n", "")


def _poll_corrupt_early(cmd: list[str], _t: float) -> subprocess.CompletedProcess[str]:
    payload = {
        "pids": [], "log_b64": None, "stdout_b64": None,
        "json_b64": base64.b64encode(b'{"completed": tr').decode("ascii"), "extras": {}, "log_tail": "",
    }
    return subprocess.CompletedProcess(cmd, 0, "POLL_HARVEST:" + json.dumps(payload) + "\n", "")


def test_fineweb_cache_and_drive_mount_verification_hook(tmp_path: Path) -> None:
    """Verify Drive symlink repair and missing-shard / unmounted Drive reporting."""
    mod = _load_dispatcher()
    cache_dir = tmp_path / "colab_cache"
    drive_dir = tmp_path / "drive_fineweb"
    fake_drive_root = tmp_path / "drive" / "MyDrive"
    fake_drive_root.mkdir(parents=True)
    drive_dir.mkdir(parents=True)
    (drive_dir / "fineweb_val_000000.bin").write_bytes(b"val")
    (drive_dir / "fineweb_train_000001.bin").write_bytes(b"s1")
    (drive_dir / "fineweb_train_000002.bin").write_bytes(b"s2")

    slot = mod.make_session_slot("tpu_v5", "V5E1")
    cfg = mod.DispatcherConfig(
        manifest_path=tmp_path / "m.json",
        required_shards=2,
        remote_cache_dir=str(cache_dir),
        drive_fineweb_dir=str(drive_dir),
    )
    executor = mod.ColabCliExecutor(
        lock_path=tmp_path / ".colab.lock",
        subprocess_runner=lambda cmd, _t: _run_drive_symlink_probe(cmd, fake_drive_root),
    )
    res_ok = mod.verify_session_fineweb_cache(executor, slot, cfg)
    assert res_ok.cache_ready is True
    assert res_ok.drive_mounted is True
    assert res_ok.linked_from_drive == (0, 1, 2)
    assert (cache_dir / "fineweb_train_000002.bin").is_symlink()

    cfg_missing = mod.DispatcherConfig(manifest_path=tmp_path / "m.json", required_shards=3)
    exec_missing = mod.ColabCliExecutor(
        lock_path=tmp_path / ".colab2.lock",
        subprocess_runner=lambda cmd, _t: _run_unmounted_cache_probe(cmd),
    )
    res_bad = mod.verify_session_fineweb_cache(exec_missing, slot, cfg_missing)
    assert res_bad.cache_ready is False
    assert res_bad.drive_mounted is False
    assert res_bad.missing_shards == (2, 3)
    assert "Drive not mounted" in res_bad.warning


def test_live_harvest_and_auto_stop_on_empty_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Harvest into tmp_path live_logs and auto-stop V5E1 via `colab stop` before V6E1 finishes."""
    mod = _load_dispatcher()
    monkeypatch.setattr(mod, "cmd_register_cards", lambda runs, manifest=None: 0)
    monkeypatch.setattr(mod, "trigger_benchmark_server_reload", lambda server_url="", timeout=2.0: False)

    manifest = {
        "wave": "W109",
        "plan_id": "EXPERIMENT_PLAN_129",
        "runs": [
            {
                "key": "job_1",
                "session": "tpu_v6",
                "tpu_variant": "V6E1",
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--run-key job_1 --target-tokens 1000",
            },
            {
                "key": "job_2",
                "session": "tpu_v5",
                "tpu_variant": "V5E1",
                "preferred_tpu": "V5E1",
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--run-key job_2 --target-tokens 1000",
            },
            {
                "key": "job_3_v6_heavy",
                "session": "tpu_v6",
                "tpu_variant": "V6E1",
                "allowed_tpus": ["V6E1"],
                "min_hbm_gb": 24.0,
                "script": "scripts/run_wave108_chinchilla_scaling.py",
                "cli_args": "--run-key job_3_v6_heavy --target-tokens 1000",
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    live_logs_dir = tmp_path / "live_logs"

    harness = _FakeColabSubprocessHarness(tmp_path, v6_only_job_key="job_3_v6_heavy")
    executor = mod.ColabCliExecutor(
        lock_path=live_logs_dir / ".colab_cli.lock",
        subprocess_runner=harness,
        dry_run=False,
    )
    cfg = mod.DispatcherConfig(
        manifest_path=manifest_path,
        live_logs_dir=live_logs_dir,
        lock_path=live_logs_dir / ".colab_cli.lock",
        poll_interval_sec=0.0,
        push_code=False,
        prefer_daemon_poll=False,
        tpu_sessions_arg="tpu_v6:V6E1,tpu_v5:V5E1",
    )
    report = mod.run_dispatch_loop(cfg, executor, manifest=manifest)

    assert sorted(report["completed_keys"]) == ["job_1", "job_2", "job_3_v6_heavy"]
    # V5E1 had no eligible remaining jobs once job_2 finished, so it stopped BEFORE tpu_v6 finished job_3_v6_heavy.
    assert harness.stop_order == ["tpu_v5", "tpu_v6"]
    assert all("kill" not in cmd for cmd in harness.commands)
    assert (live_logs_dir / "job_2.log").exists()
    assert (live_logs_dir / "job_2_results.json").exists()
    assert (live_logs_dir / "job_3_v6_heavy_results.json").exists()


def test_sessions_json_state_parsing_and_no_high_mem_on_tpu(tmp_path: Path) -> None:
    """Parse `sessions.json` SessionState and assert `colab new` omits `--high-mem` for TPUs."""
    mod = _load_dispatcher()
    sess_file = tmp_path / "sessions.json"
    sess_file.write_text(
        json.dumps(
            {
                "tpu_w109_v6": {
                    "name": "tpu_w109_v6",
                    "token": "tok_abc",
                    "url": "https://colab.example",
                    "endpoint": "m-s-123",
                    "token_expires_at": "2026-12-05T15:00:00Z",
                    "variant": "TPU",
                    "accelerator": "V6E1",
                    "machine_shape": "STANDARD",
                    "kernel_id": "k-1",
                    "session_id": "s-1",
                    "last_execution": "2026-12-05T14:00:00Z",
                    "running": True,
                }
            }
        ),
        encoding="utf-8",
    )
    parsed = mod.load_sessions_state(sess_file)
    assert parsed["tpu_w109_v6"].accelerator == "V6E1"
    assert parsed["tpu_w109_v6"].variant == "TPU"
    assert parsed["tpu_w109_v6"].running is True

    harness = _FakeColabSubprocessHarness(tmp_path)
    executor = mod.ColabCliExecutor(
        lock_path=tmp_path / ".colab.lock",
        sessions_config_path=sess_file,
        subprocess_runner=harness,
    )
    new_slot = mod.make_session_slot("tpu_w109_v5", "V5E1")
    ok = executor.ensure_tpu_session(new_slot, sessions_map=parsed)
    assert ok is True
    new_cmds = [c for c in harness.commands if "new" in c]
    assert len(new_cmds) == 1
    assert "--config" in new_cmds[0]
    assert "--tpu" in new_cmds[0] and "V5E1" in new_cmds[0]
    assert "--high-mem" not in new_cmds[0]


def test_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    """Execute `--dry-run` end-to-end on TPU manifest and verify GPU manifest rejection exit code."""
    mod = _load_dispatcher()
    out_json = tmp_path / "dry_run_report.json"
    rc = mod.main(
        [
            "--manifest",
            str(REPO_ROOT / "configs" / "wave108_chinchilla_fleet.json"),
            "--dry-run",
            "--live-logs-dir",
            str(tmp_path / "live_logs"),
            "--lock-path",
            str(tmp_path / "live_logs" / ".colab_cli.lock"),
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    manifest_runs = json.loads((REPO_ROOT / "configs" / "wave108_chinchilla_fleet.json").read_text(encoding="utf-8"))["runs"]
    assert data["dry_run"] is True
    assert len(data["dispatched_jobs"]) == len(manifest_runs) == 23
    assert len(data["completed_keys"]) == 23
    assert set(data["auto_stopped_sessions"].keys()) == {"tpu_w108_slot1", "tpu_w108_slot2", "tpu_w108_slot3"}

    # GPU manifest must exit non-zero under default F5 gate policy.
    rc_gpu = mod.main(
        [
            "--manifest",
            str(REPO_ROOT / "configs" / "wave101_colab_g4_fleet.json"),
            "--dry-run",
        ]
    )
    assert rc_gpu != 0


def test_scheduler_deadlocks_missing_cyclic_and_unsatisfiable_terminate_cleanly(tmp_path: Path) -> None:
    """Missing/cyclic/`--only`-filtered deps, V5E1-vs-V6E1, and ckpt-affinity conflicts exit cleanly."""
    mod = _load_dispatcher()

    # 1. Missing dependency and cyclic dependency with max_cycles=0 (must not hang).
    m_missing = {
        "runs": [
            {"key": "orphan_eval", "session": "s1", "tpu_variant": "V5E1", "depends_on": ["NONEXISTENT"], "script": "scripts/eval_wave106_jax_tpu.py"},
            {"key": "cyc_a", "session": "s1", "tpu_variant": "V5E1", "depends_on": ["cyc_b"], "script": "scripts/run_wave108_chinchilla_scaling.py"},
            {"key": "cyc_b", "session": "s1", "tpu_variant": "V5E1", "depends_on": ["cyc_a"], "script": "scripts/run_wave108_chinchilla_scaling.py"},
            {"key": "downstream_c", "session": "s1", "tpu_variant": "V5E1", "depends_on": ["cyc_a"], "script": "scripts/eval_wave106_jax_tpu.py"},
        ]
    }
    cfg_m = mod.DispatcherConfig(
        manifest_path=tmp_path / "m_dep.json", live_logs_dir=tmp_path / "ll1", lock_path=tmp_path / "ll1/.lock",
        dry_run=True, push_code=False, verify_cache_drive=False, max_cycles=0,
    )
    rep_m = mod.run_dispatch_loop(cfg_m, mod.ColabCliExecutor(dry_run=True), manifest=m_missing)
    assert rep_m["blocked_jobs"]["orphan_eval"] == "BLOCKED_MISSING_DEP(NONEXISTENT)"
    assert rep_m["blocked_jobs"]["cyc_a"] == "BLOCKED_CYCLIC_DEP"
    assert rep_m["blocked_jobs"]["cyc_b"] == "BLOCKED_CYCLIC_DEP"
    assert "BLOCKED_FAILED_DEP" in rep_m["blocked_jobs"]["downstream_c"]
    assert "s1" in rep_m["auto_stopped_sessions"]

    # 2. Unsatisfiable V6E1 / >16GB job on V5E1-only slots with max_cycles=0.
    m_unsat = {
        "runs": [
            {
                "key": "v6_only_job", "session": "s1", "tpu_variant": "V6E1",
                "allowed_tpus": ["V6E1"], "min_hbm_gb": 24.0, "script": "scripts/run_wave108_chinchilla_scaling.py",
            }
        ]
    }
    cfg_u = mod.DispatcherConfig(
        manifest_path=tmp_path / "m_u.json", live_logs_dir=tmp_path / "ll2", lock_path=tmp_path / "ll2/.lock",
        dry_run=True, push_code=False, verify_cache_drive=False, max_cycles=0, tpu_sessions_arg="s1:V5E1",
    )
    rep_u = mod.run_dispatch_loop(cfg_u, mod.ColabCliExecutor(dry_run=True), manifest=m_unsat)
    assert rep_u["blocked_jobs"] == {"v6_only_job": "BLOCKED_UNSATISFIABLE"}
    assert "s1" in rep_u["auto_stopped_sessions"]

    # 3. Checkpoint-affinity vs HBM conflict (train_small on V5E1, eval_big depends on train_small but needs V6E1).
    m_ckpt = {
        "runs": [
            {"key": "train_small", "session": "s_v5", "tpu_variant": "V5E1", "script": "scripts/run_wave108_chinchilla_scaling.py"},
            {
                "key": "eval_big", "session": "s_v6", "tpu_variant": "V6E1",
                "allowed_tpus": ["V6E1"], "min_hbm_gb": 24.0, "depends_on": ["train_small"],
                "script": "scripts/eval_wave106_jax_tpu.py",
            },
        ]
    }
    cfg_c = mod.DispatcherConfig(
        manifest_path=tmp_path / "m_c.json", live_logs_dir=tmp_path / "ll3", lock_path=tmp_path / "ll3/.lock",
        dry_run=True, push_code=False, verify_cache_drive=False, shared_drive_ckpts=False, max_cycles=0,
        tpu_sessions_arg="s_v5:V5E1,s_v6:V6E1",
    )
    rep_c = mod.run_dispatch_loop(cfg_c, mod.ColabCliExecutor(dry_run=True), manifest=m_ckpt)
    assert rep_c["completed_keys"] == ["train_small"]
    assert rep_c["blocked_jobs"] == {"eval_big": "BLOCKED_UNSATISFIABLE"}
    assert set(rep_c["auto_stopped_sessions"].keys()) == {"s_v5", "s_v6"}

    # 4. CLI `--only` filtering out an inferred checkpoint dep exits non-zero with BLOCKED_MISSING_DEP.
    out_only = tmp_path / "only_blocked.json"
    rc_only = mod.main([
        "--manifest", str(REPO_ROOT / "configs" / "wave108_chinchilla_fleet.json"),
        "--only", "w108_c3_m3_8l768_eval", "--dry-run",
        "--live-logs-dir", str(tmp_path / "ll4"), "--lock-path", str(tmp_path / "ll4/.lock"),
        "--json-out", str(out_only),
    ])
    assert rc_only != 0
    only_rep = json.loads(out_only.read_text(encoding="utf-8"))
    assert "BLOCKED_MISSING_DEP" in only_rep["blocked_jobs"]["w108_c3_m3_8l768_eval"]


def test_daemon_snapshot_schema_matches_snapshot_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_daemon_reports_run_alive` and `_fetch_daemon_snapshot` parse real `snapshot_collector.py` payloads."""
    mod = _load_dispatcher()
    from datetime import datetime, timedelta

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    snap = {
        "updated_at": now_str,
        "runs_catalog": [
            {"key": "w109_arm_a", "run_state": "COMPILING", "status": "COMPILING", "ps_alive": True},
            {"key": "w109_arm_done", "run_state": "COMPLETED", "status": "COMPLETED", "ps_alive": False},
        ],
        "w109_arm_top_only": {"run_state": "RUNNING", "status": "RUNNING", "ps_alive": True},
    }
    assert mod._daemon_reports_run_alive(snap, "w109_arm_a") is True
    assert mod._daemon_reports_run_alive(snap, "w109_arm_top_only") is True
    assert mod._daemon_reports_run_alive(snap, "w109_arm_done") is False
    assert mod._daemon_reports_run_alive(snap, "nonexistent") is False

    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda url, timeout=2.0: _FakeDaemonResp(json.dumps(snap).encode("utf-8")))
    fetched = mod._fetch_daemon_snapshot("http://127.0.0.1:8765/api/snapshot")
    assert fetched is not None and fetched["updated_at"] == now_str

    stale_snap = dict(snap, updated_at=(datetime.now() - timedelta(seconds=120)).strftime("%Y-%m-%d %H:%M:%S"))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda url, timeout=2.0: _FakeDaemonResp(json.dumps(stale_snap).encode("utf-8")))
    assert mod._fetch_daemon_snapshot("http://127.0.0.1:8765/api/snapshot") is None


def test_stale_local_json_corrupt_json_and_startup_grace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stale local `_results.json`, corrupt remote JSON, and `<3s` startup grace must not misclassify jobs."""
    mod = _load_dispatcher()
    monkeypatch.setattr(mod, "trigger_benchmark_server_reload", lambda server_url="", timeout=2.0: False)

    live_logs = tmp_path / "live_logs"
    live_logs.mkdir(parents=True)
    job = mod.parse_manifest_jobs([{"key": "live_job", "session": "s1", "tpu_variant": "V5E1", "script": "scripts/run_wave108_chinchilla_scaling.py"}])[0]
    slot = mod.make_session_slot("s1", "V5E1")
    cfg = mod.DispatcherConfig(
        manifest_path=tmp_path / "m.json", live_logs_dir=live_logs, lock_path=tmp_path / ".lock",
        prefer_daemon_poll=False, startup_grace_sec=10.0,
    )

    # Pre-seed stale local _results.json; remote returns running pid and json_b64=None.
    (live_logs / "live_job_results.json").write_text(json.dumps({"completed": True, "best_val_ce": 9.99}), encoding="utf-8")
    state = mod.DispatcherState(slots=[slot], pending_jobs=[])
    active = mod.ActiveRun(job=job, slot=slot, dispatched_at=time.time(), started_monotonic=time.monotonic())
    state.active_runs["s1"] = active

    ex_run = mod.ColabCliExecutor(lock_path=tmp_path / ".lock", subprocess_runner=_poll_running_no_json)
    assert mod.poll_and_harvest_slot(ex_run, active, state, cfg) is False
    assert "live_job" not in state.completed_keys

    # Corrupt/partial remote JSON + empty pids during startup grace must not crash or fail immediately.
    ex_corrupt = mod.ColabCliExecutor(lock_path=tmp_path / ".lock", subprocess_runner=_poll_corrupt_early)
    assert mod.poll_and_harvest_slot(ex_corrupt, active, state, cfg) is False
    assert "live_job" not in state.failed_keys

    # dispatch_job_to_slot removes stale local _results.json on launch and wraps pre_upload under executor lock.
    pre_job = mod.parse_manifest_jobs([{
        "key": "live_job", "session": "s1", "tpu_variant": "V5E1",
        "script": "scripts/run_wave108_chinchilla_scaling.py",
        "pre_upload": [{"local": "README.md", "remote": "/content/README.md"}],
    }])[0]
    lock_calls: list[bool] = []
    monkeypatch.setattr(mod, "sync_run_pre_uploads", lambda sess, uploads: lock_calls.append(ex_launch._thread_lock.locked()) or True)
    ex_launch = mod.ColabCliExecutor(lock_path=tmp_path / ".lock", subprocess_runner=lambda cmd, _t: subprocess.CompletedProcess(cmd, 0, "LAUNCH_DISPATCHED\n", ""))
    assert mod.dispatch_job_to_slot(ex_launch, slot, pre_job, state, cfg) is True
    assert lock_calls == [True]
    assert not (live_logs / "live_job_results.json").exists()
    import os
    exec_cmds = [c for c in ex_launch.command_log if "exec" in c]
    assert exec_cmds and f"_{os.getpid()}_" in exec_cmds[0][-1]


def test_broken_symlink_and_zero_byte_shard_repaired_and_gpu_hardening(tmp_path: Path) -> None:
    """Broken symlinks and 0-byte shards are replaced from Drive; G4/CUDA/dual-spec entries are blocked."""
    mod = _load_dispatcher()
    cache_dir = tmp_path / "cache"
    drive_dir = tmp_path / "drive"
    fake_drive_root = tmp_path / "drive_mnt" / "MyDrive"
    cache_dir.mkdir(parents=True)
    drive_dir.mkdir(parents=True)
    fake_drive_root.mkdir(parents=True)

    (drive_dir / "fineweb_val_000000.bin").write_bytes(b"val_ok")
    (drive_dir / "fineweb_train_000001.bin").write_bytes(b"s1_ok")
    (drive_dir / "fineweb_train_000002.bin").write_bytes(b"s2_ok")
    # Broken symlink for val and shard 1; 0-byte file for shard 2.
    (cache_dir / "fineweb_val_000000.bin").symlink_to(tmp_path / "missing_target_val.bin")
    (cache_dir / "fineweb_train_000001.bin").symlink_to(tmp_path / "missing_target_s1.bin")
    (cache_dir / "fineweb_train_000002.bin").write_bytes(b"")

    slot = mod.make_session_slot("tpu_v5", "V5E1")
    cfg = mod.DispatcherConfig(
        manifest_path=tmp_path / "m.json", required_shards=2, remote_cache_dir=str(cache_dir), drive_fineweb_dir=str(drive_dir),
    )
    ex = mod.ColabCliExecutor(lock_path=tmp_path / ".lock", subprocess_runner=lambda cmd, _t: _run_drive_symlink_probe(cmd, fake_drive_root))
    res = mod.verify_session_fineweb_cache(ex, slot, cfg)
    assert res.cache_ready is True
    assert res.val_ready is True
    assert res.linked_from_drive == (0, 1, 2)
    assert (cache_dir / "fineweb_train_000001.bin").read_bytes() == b"s1_ok"
    assert (cache_dir / "fineweb_train_000002.bin").read_bytes() == b"s2_ok"

    # Hardening: hardware="G4"/"CUDA" and dual-spec gpu_variant+tpu_variant must be rejected.
    tpu_slots = [mod.make_session_slot("s1", "V5E1")]
    for bad_entry in (
        {"key": "hw_g4", "hardware": "G4", "script": "scripts/run_wave108_chinchilla_scaling.py"},
        {"key": "hw_cuda", "hardware": "CUDA", "script": "scripts/run_wave108_chinchilla_scaling.py"},
        {"key": "dual_spec", "tpu_variant": "V5E1", "gpu_variant": "H100", "script": "scripts/run_wave108_chinchilla_scaling.py"},
    ):
        bad_jobs = mod.parse_manifest_jobs([bad_entry])
        with pytest.raises(mod.BackendGateError):
            mod.validate_backend_policy(bad_jobs, tpu_slots, mod.BackendPolicy())
