#!/usr/bin/env python3
"""Dynamic Heterogeneous Multi-Accelerator Colab Dispatcher (`Milestone M3 / F6`).

When to Use This Script:
- Dispatch Wave 108 (`EXPERIMENT_PLAN_128.md`) and Wave 109 (`EXPERIMENT_PLAN_129.md`) JAX/Pallas
  training and evaluation manifests dynamically across verified Cloud TPU sessions (`V6E1` and `V5E1`),
  with sequential `colab exec` locking, FineWeb shard cache / Google Drive mount verification,
  live log/JSON harvesting into `.cache/live_logs/`, and immediate per-session `colab stop`
  auto-termination as soon as each session's eligible queue empties.

Why It Was Built & Gate Provenance (`Wave 108/109`, `EXPERIMENT_PLAN_128.md` / `129.md`, `F5/F6`):
- `docs/GPU_PALLAS_BACKEND_GATE.md` (`F5`) established that Wave 103-109 JAX/Pallas kernels are
  strictly TPU-only (`HAS_PALLAS_TPU`, `pltpu.CompilerParams`, TPU VMEM `BlockSpec`), with zero
  GPU Pallas/Triton backend. Consequently, this dispatcher rejects unverified GPU targets
  (`H100`, `G4`, `A100`, `L4`, `T4`) with `BackendGateError` unless explicitly overridden with both
  `--allow-unverified-gpu-backend` and `--gpu-backend-verified-reason`.
- Addresses `scripts/colab_fleet.py`'s static per-session binding and missing cross-process lock by
  reusing its read-only bundle/card/reload helpers while adding `threading.Lock` + `fcntl.flock`
  serialization, heterogeneous `V6E1` (`32 GB` / `918 TF`) + `V5E1` (`16 GB` / `197 TF`) work-stealing
  and dependency routing, and immediate `colab stop -s <session>` shutdown on queue drain.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.request

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.colab_fleet import (  # noqa: E402
    DEFAULT_SERVER_RELOAD_URL,
    build_code_bundle_b64,
    cmd_register_cards,
    filter_runs,
    load_manifest,
    sync_run_pre_uploads,
    trigger_benchmark_server_reload,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with docs/GPU_PALLAS_BACKEND_GATE.md & EXPERIMENT_PLAN_128/129.md
# ==============================================================================
COLAB_BIN_DEFAULT: Path = Path("/home/festivity/.local/bin/colab")
COLAB_STOP_SUBCOMMAND: str = "stop"
COLAB_SESSIONS_SUBCOMMAND: str = "sessions"
DEFAULT_SESSIONS_CONFIG_PATH: Path = Path.home() / ".config" / "colab-cli" / "sessions.json"
DEFAULT_LIVE_LOGS_DIR: Path = REPO_ROOT / ".cache" / "live_logs"
DEFAULT_EXEC_LOCK_PATH: Path = DEFAULT_LIVE_LOGS_DIR / ".colab_cli.lock"
DEFAULT_DAEMON_SNAPSHOT_URL: str = "http://127.0.0.1:8765/api/snapshot"
DEFAULT_DAEMON_FRESHNESS_SEC: float = 30.0

DEFAULT_FINEWEB_REMOTE_CACHE_DIR: str = "/content/.cache/fineweb_100M"
DEFAULT_DRIVE_FINEWEB_DIR: str = "/content/drive/MyDrive/QuantumDLBlocks/fineweb_100M"
DEFAULT_POLL_INTERVAL_SEC: float = 20.0
DEFAULT_STARTUP_GRACE_SEC: float = 6.0
DEFAULT_EXEC_TIMEOUT_SEC: int = 90
DEFAULT_PROVISION_TIMEOUT_SEC: int = 180
DEFAULT_STOP_TIMEOUT_SEC: int = 30
DEFAULT_REQUIRED_SHARDS: int = 9
DEFAULT_MIN_HBM_GB: float = 0.0
DEFAULT_JOB_PRIORITY: int = 100

VERIFIED_TPU_ACCELERATORS: frozenset[str] = frozenset({"V6E1", "V5E1"})
REJECTED_UNVERIFIED_GPU_ACCELERATORS: frozenset[str] = frozenset({"H100", "G4", "A100", "L4", "T4"})
TPU_CAPABILITIES: dict[str, dict[str, float]] = {
    "V6E1": {"hbm_gb": 32.0, "peak_tflops": 918.0, "speed_weight": 4.66},
    "V5E1": {"hbm_gb": 16.0, "peak_tflops": 197.0, "speed_weight": 1.00},
}
GPU_FALLBACK_CAPABILITIES: dict[str, dict[str, float]] = {
    "H100": {"hbm_gb": 80.0, "peak_tflops": 989.0, "speed_weight": 5.02},
    "G4": {"hbm_gb": 96.0, "peak_tflops": 503.8, "speed_weight": 2.56},
    "A100": {"hbm_gb": 80.0, "peak_tflops": 312.0, "speed_weight": 1.58},
    "L4": {"hbm_gb": 24.0, "peak_tflops": 121.0, "speed_weight": 0.61},
    "T4": {"hbm_gb": 16.0, "peak_tflops": 65.0, "speed_weight": 0.33},
}
WAVE108_109_BUNDLE_GLOBS: tuple[str, ...] = (
    "scripts/run_wave108_*.py",
    "scripts/eval_wave106_*.py",
    "scripts/run_wave109_*.py",
    "scripts/run_wave110_*.py",
    "scripts/eval_wave109_*.py",
    "scripts/diag_wave109_*.py",
    "scripts/audit_wave104_local.py",
    "scripts/audit_wave105_local.py",
    "scripts/audit_wave106_local.py",
    "scripts/eval_downstream_ar.py",
    "scripts/eval_wave102_test_time_and_downstream.py",
    "scripts/eval_wave103_downstream_and_ttt.py",
    "scripts/eval_wave103_jax_tpu.py",
    "scripts/eval_wave105_jax_tpu.py",
    "scripts/run_wave103_jax_pallas_scaling.py",
    "scripts/run_wave106_jax_scaling.py",
    "scripts/wave103_critical_batch_probe.py",
)
COMPLETION_MARKERS: tuple[str, ...] = ("COMPLETED", "[W108 DONE]", "[W109 DONE]", "[W109 EVAL DONE]", "[W110 DONE]", "[W107 DONE]")
CKPT_DEP_RE = re.compile(r"--checkpoint\s+(/[^\s]+/([A-Za-z0-9_]+?)(?:_ema)?_final\.pt)")
VAL_CE_RE = re.compile(r"Val CE:\s*([0-9.]+)")

SubprocessRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


class BackendGateError(RuntimeError):
    """Raised when an unverified GPU backend or unsupported accelerator violates F5 gate policy."""


@dataclass(frozen=True)
class BackendPolicy:
    """Accelerator gate policy enforcing verified TPUs (`V6E1`/`V5E1`) unless overridden."""

    allow_unverified_gpu: bool = False
    gpu_verified_reason: str = ""
    allowed_tpus: tuple[str, ...] = ("V6E1", "V5E1")


@dataclass(frozen=True)
class SessionState:
    """Parsed `colab-cli` `sessions.json` entry matching `colab_cli.state.SessionState`."""

    name: str
    token: str = ""
    url: str = ""
    endpoint: str = ""
    token_expires_at: str | None = None
    variant: str = "DEFAULT"
    accelerator: str = "NONE"
    machine_shape: str = "STANDARD"
    kernel_id: str | None = None
    session_id: str | None = None
    last_execution: str | None = None
    running: bool = False


@dataclass(frozen=True)
class TpuSessionSpec:
    """Target Colab accelerator session slot and its hardware capabilities."""

    session: str
    tpu_variant: str
    hbm_gb: float
    speed_weight: float
    peak_tflops: float
    auto_stop: bool = True
    is_gpu: bool = False


@dataclass(frozen=True)
class QueuedJob:
    """Single queued manifest run with heterogeneous routing and dependency metadata."""

    key: str
    script: str
    cli_args: str
    remote_log: str
    remote_json: str
    priority: int = DEFAULT_JOB_PRIORITY
    preferred_tpu: str = ""
    allowed_tpus: tuple[str, ...] = ("V6E1", "V5E1")
    min_hbm_gb: float = DEFAULT_MIN_HBM_GB
    pinned_session: str = ""
    depends_on: tuple[str, ...] = ()
    pre_upload: tuple[dict[str, Any], ...] = ()
    extra_harvest: tuple[dict[str, str], ...] = ()
    raw_entry: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheVerificationResult:
    """Structured outcome of `verify_session_fineweb_cache` on a Colab session."""

    session: str
    cache_ready: bool
    val_ready: bool
    drive_mounted: bool
    present_shards: tuple[int, ...]
    missing_shards: tuple[int, ...]
    linked_from_drive: tuple[int, ...]
    warning: str = ""


@dataclass(frozen=True)
class ActiveRun:
    """In-flight job tracked on an assigned Colab session slot."""

    job: QueuedJob
    slot: TpuSessionSpec
    dispatched_at: float
    last_poll_at: float = 0.0
    started_monotonic: float = 0.0


@dataclass(frozen=True)
class DispatcherConfig:
    """Top-level configuration for `colab_multi_accel_dispatcher.py` (`<= 8` arg builders)."""

    manifest_path: Path
    sessions_config_path: Path | None = None
    live_logs_dir: Path = DEFAULT_LIVE_LOGS_DIR
    lock_path: Path = DEFAULT_EXEC_LOCK_PATH
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC
    startup_grace_sec: float = DEFAULT_STARTUP_GRACE_SEC
    dry_run: bool = False
    auto_stop_on_empty: bool = True
    verify_cache_drive: bool = True
    strict_cache: bool = False
    required_shards: int = DEFAULT_REQUIRED_SHARDS
    drive_fineweb_dir: str = DEFAULT_DRIVE_FINEWEB_DIR
    remote_cache_dir: str = DEFAULT_FINEWEB_REMOTE_CACHE_DIR
    push_code: bool = True
    prefer_daemon_poll: bool = True
    shared_drive_ckpts: bool = False
    max_cycles: int = 0
    json_out: Path | None = None
    backend_policy: BackendPolicy = BackendPolicy()
    tpu_sessions_arg: str = ""
    only_keys: str = ""
    only_sessions: str = ""
    colab_bin: Path = COLAB_BIN_DEFAULT


@dataclass
class DispatcherState:
    """Mutable scheduler state across polling cycles."""

    slots: list[TpuSessionSpec]
    pending_jobs: list[QueuedJob]
    active_runs: dict[str, ActiveRun] = field(default_factory=dict)
    completed_keys: set[str] = field(default_factory=set)
    failed_keys: set[str] = field(default_factory=set)
    blocked_jobs: dict[str, str] = field(default_factory=dict)
    checkpoint_sessions: dict[str, str] = field(default_factory=dict)
    stopped_sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    cache_reports: dict[str, CacheVerificationResult] = field(default_factory=dict)
    dispatched_records: list[dict[str, Any]] = field(default_factory=list)
    harvested_records: list[dict[str, Any]] = field(default_factory=list)


def _default_subprocess_runner(cmd: list[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
    """Run a `colab` CLI command with capture and timeout."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)


class ColabCliExecutor:
    """Thread-safe and cross-process (`fcntl.flock`) serialized wrapper around `colab-cli`.

    Every `colab` CLI invocation acquires both an in-process `threading.Lock` and an exclusive OS
    `fcntl.flock(LOCK_EX)` on `lock_path`, preventing Jupyter WebSocket collisions and
    `sessions.json` races without assuming `~/.config/colab-cli` is writable during tests.
    """

    def __init__(
        self,
        colab_bin: Path = COLAB_BIN_DEFAULT,
        lock_path: Path = DEFAULT_EXEC_LOCK_PATH,
        sessions_config_path: Path | None = None,
        subprocess_runner: SubprocessRunner | None = None,
        dry_run: bool = False,
        stop_hook: Callable[[str], bool] | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.lock_path = lock_path
        self.sessions_config_path = sessions_config_path
        self.subprocess_runner = subprocess_runner or _default_subprocess_runner
        self.dry_run = bool(dry_run)
        self.stop_hook = stop_hook
        self._thread_lock = threading.Lock()
        self.command_log: list[list[str]] = []

    def build_cmd(self, subargs: list[str]) -> list[str]:
        """Construct a `colab` command list, honoring global `--config` when set."""
        cmd = [str(self.colab_bin)]
        if self.sessions_config_path is not None:
            cmd.extend(["--config", str(self.sessions_config_path)])
        cmd.extend(subargs)
        return cmd

    def run_locked(self, fn: Callable[[], Any]) -> Any:
        """Run `fn()` under both `self._thread_lock` and exclusive `fcntl.flock(LOCK_EX)`."""
        with self._thread_lock:
            if self.dry_run:
                return fn()
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.lock_path, "a+", encoding="utf-8") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _run_cli_unlocked(self, cmd: list[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
        self.command_log.append(list(cmd))
        if self.dry_run:
            return subprocess.CompletedProcess(cmd, 0, "[dry-run] OK\n", "")
        return self.subprocess_runner(cmd, float(timeout_sec))

    def run_cli(self, subargs: list[str], timeout_sec: float = DEFAULT_EXEC_TIMEOUT_SEC) -> subprocess.CompletedProcess[str]:
        """Execute a `colab` CLI subcommand under both thread lock and `fcntl.flock(LOCK_EX)`."""
        cmd = self.build_cmd(subargs)
        return self.run_locked(lambda: self._run_cli_unlocked(cmd, timeout_sec))

    def exec_python(
        self,
        session: str,
        python_code: str,
        timeout_sec: int = DEFAULT_EXEC_TIMEOUT_SEC,
        retries: int = 3,
    ) -> tuple[int, str, str]:
        """Execute `python_code` via `colab exec -s <session> --timeout <t> -f <tmp_script>`."""
        if self.dry_run:
            proc = self.run_cli(
                ["exec", "-s", session, "--timeout", str(float(timeout_sec)), "-f", f"<dry-run:{session}>"],
                timeout_sec=float(timeout_sec) + 15.0,
            )
            return proc.returncode, proc.stdout, proc.stderr
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_script = self.lock_path.parent / f"_tmp_dispatch_{session}_{os.getpid()}_{threading.get_ident()}.py"
        tmp_script.write_text(python_code, encoding="utf-8")
        last_rc, last_out, last_err = 1, "", ""
        try:
            for attempt in range(1, max(1, retries) + 1):
                try:
                    proc = self.run_cli(
                        ["exec", "-s", session, "--timeout", str(float(timeout_sec)), "-f", str(tmp_script)],
                        timeout_sec=float(timeout_sec) + 15.0,
                    )
                    last_rc, last_out, last_err = proc.returncode, proc.stdout, proc.stderr
                    if proc.returncode == 0:
                        return 0, proc.stdout, proc.stderr
                except subprocess.TimeoutExpired as exc:
                    last_rc = 124
                    last_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                    last_err = f"Timeout after {timeout_sec}s on attempt {attempt}/{retries}"
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        finally:
            tmp_script.unlink(missing_ok=True)
        return last_rc, last_out, last_err

    def list_sessions(self) -> tuple[int, str, str]:
        """Run `colab sessions` (note: `colab-cli` has no `colab list` subcommand)."""
        proc = self.run_cli([COLAB_SESSIONS_SUBCOMMAND], timeout_sec=30.0)
        return proc.returncode, proc.stdout, proc.stderr

    def ensure_tpu_session(
        self,
        slot: TpuSessionSpec,
        sessions_map: dict[str, SessionState] | None = None,
    ) -> bool:
        """Ensure `slot.session` is alive, provisioning with `--tpu <V6E1|V5E1>` without `--high-mem`."""
        existing = sessions_map or {}
        if slot.session in existing:
            rc, out, _ = self.exec_python(slot.session, 'print("ALIVE")', timeout_sec=45, retries=2)
            if self.dry_run or (rc == 0 and "ALIVE" in out):
                return True
            self.stop_session(slot.session)

        accel_flag = "--gpu" if slot.is_gpu else "--tpu"
        subargs = ["new", "-s", slot.session, accel_flag, slot.tpu_variant]
        # Per colab-cli contract, --high-mem is ignored on V5E1/V6E1 TPUs and must be omitted.
        proc = self.run_cli(subargs, timeout_sec=float(DEFAULT_PROVISION_TIMEOUT_SEC))
        return proc.returncode == 0

    def stop_session(self, session: str) -> bool:
        """Stop `session` via `stop_hook` or `colab stop -s <session>` (never `colab kill`)."""
        if self.stop_hook is not None:
            return bool(self.stop_hook(session))
        proc = self.run_cli([COLAB_STOP_SUBCOMMAND, "-s", session], timeout_sec=float(DEFAULT_STOP_TIMEOUT_SEC))
        return proc.returncode == 0


def load_sessions_state(sessions_path: Path | None = None) -> dict[str, SessionState]:
    """Parse `colab-cli` `sessions.json` into typed `SessionState` records."""
    target = sessions_path or DEFAULT_SESSIONS_CONFIG_PATH
    if not target.exists():
        return {}
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {target}, got {type(raw).__name__}")
    parsed: dict[str, SessionState] = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        parsed[str(name)] = SessionState(
            name=str(entry.get("name") or name), token=str(entry.get("token") or ""),
            url=str(entry.get("url") or ""), endpoint=str(entry.get("endpoint") or ""),
            token_expires_at=entry.get("token_expires_at"), variant=str(entry.get("variant") or "DEFAULT").upper(),
            accelerator=str(entry.get("accelerator") or "NONE").upper(),
            machine_shape=str(entry.get("machine_shape") or "STANDARD").upper(),
            kernel_id=entry.get("kernel_id"), session_id=entry.get("session_id"),
            last_execution=entry.get("last_execution"), running=bool(entry.get("running", False)),
        )
    return parsed


def _override_is_valid(policy: BackendPolicy) -> bool:
    """Return True only when BOTH override flag AND non-empty reason are supplied."""
    return bool(policy.allow_unverified_gpu) and bool(policy.gpu_verified_reason.strip())


def _extract_gpu_indicators(entry: dict[str, Any]) -> list[str]:
    """Return any GPU accelerator indicators present in a raw manifest run entry."""
    found: list[str] = []
    if entry.get("gpu_variant"):
        found.append(str(entry["gpu_variant"]).strip().upper())
    raw_cands = entry.get("gpu_candidates")
    if isinstance(raw_cands, list):
        for item in raw_cands:
            val = item.get("gpu") or item.get("gpu_variant") if isinstance(item, dict) else item
            if val:
                found.append(str(val).strip().upper())
    for field_name in ("tpu_variant", "preferred_tpu"):
        val = str(entry.get(field_name) or "").strip().upper()
        if val in REJECTED_UNVERIFIED_GPU_ACCELERATORS:
            found.append(val)
    for item in entry.get("allowed_tpus") or []:
        val = str(item).strip().upper()
        if val in REJECTED_UNVERIFIED_GPU_ACCELERATORS:
            found.append(val)
    hw_str = str(entry.get("hardware") or "").upper()
    if not entry.get("tpu_variant") and any(
        g in hw_str for g in ("H100", "BLACKWELL", "A100", "NVIDIA", "L4", "T4", "G4", "CUDA")
    ):
        found.append(f"hardware:{entry.get('hardware')}")
    return list(dict.fromkeys(found))


def validate_backend_policy(
    jobs: list[QueuedJob], slots: list[TpuSessionSpec], policy: BackendPolicy,
    sessions_map: dict[str, SessionState] | None = None,
) -> dict[str, Any]:
    """Enforce F5 TPU-only backend gate (`V6E1`/`V5E1`) across jobs, slots, and `sessions.json`."""
    override_active = _override_is_valid(policy)
    if policy.allow_unverified_gpu and not policy.gpu_verified_reason.strip():
        raise BackendGateError(
            "Backend gate blocked: `--allow-unverified-gpu-backend` requires a non-empty "
            "`--gpu-backend-verified-reason` citing GPU verification per docs/GPU_PALLAS_BACKEND_GATE.md."
        )

    violations: list[str] = []
    for job in jobs:
        gpu_hits = _extract_gpu_indicators(job.raw_entry)
        if gpu_hits:
            violations.append(f"Run `{job.key}` targets GPU ({gpu_hits}) without verified GPU/Pallas backend.")
        for accel in job.allowed_tpus:
            if accel not in VERIFIED_TPU_ACCELERATORS and not (override_active and accel in GPU_FALLBACK_CAPABILITIES):
                violations.append(f"Run `{job.key}` requests unverified accelerator `{accel}`.")
        if job.preferred_tpu and job.preferred_tpu not in VERIFIED_TPU_ACCELERATORS:
            if not (override_active and job.preferred_tpu in GPU_FALLBACK_CAPABILITIES):
                violations.append(f"Run `{job.key}` prefers unverified accelerator `{job.preferred_tpu}`.")

    for slot in slots:
        if slot.is_gpu or slot.tpu_variant in REJECTED_UNVERIFIED_GPU_ACCELERATORS:
            violations.append(f"Session slot `{slot.session}` targets GPU `{slot.tpu_variant}`.")
        elif slot.tpu_variant not in VERIFIED_TPU_ACCELERATORS:
            violations.append(f"Session slot `{slot.session}` uses unsupported accelerator `{slot.tpu_variant}`.")

    if sessions_map:
        target_names = {s.session for s in slots}
        check_names = target_names if target_names else set(sessions_map.keys())
        for s_name in sorted(check_names):
            st = sessions_map.get(s_name)
            if st is not None and (st.variant == "GPU" or st.accelerator in REJECTED_UNVERIFIED_GPU_ACCELERATORS):
                violations.append(
                    f"Session `{s_name}` in sessions.json is a GPU runtime (variant={st.variant}, accel={st.accelerator})."
                )

    if violations and not override_active:
        raise BackendGateError("GPU/Pallas Backend Gate FAILED (see docs/GPU_PALLAS_BACKEND_GATE.md): " + "; ".join(violations))
    return {
        "gate_passed": len(violations) == 0 or override_active, "override_active": override_active,
        "gpu_verified_reason": policy.gpu_verified_reason.strip(), "violations": violations,
        "verified_tpus": sorted(VERIFIED_TPU_ACCELERATORS),
    }


def _infer_checkpoint_deps(cli_args: str, known_keys: set[str]) -> tuple[str, ...]:
    """Infer implicit dependency on `<train_key>` when `--checkpoint` references `<train_key>_ema_final.pt`."""
    deps: list[str] = []
    for match in CKPT_DEP_RE.finditer(cli_args):
        stem_key = match.group(2)
        if stem_key in known_keys and stem_key not in deps:
            deps.append(stem_key)
    return tuple(deps)


def parse_manifest_jobs(runs: list[dict[str, Any]], known_keys: set[str] | None = None) -> list[QueuedJob]:
    """Convert raw manifest run dictionaries into typed `QueuedJob` objects."""
    dep_keys = {str(r["key"]) for r in runs if r.get("key")} | (known_keys or set())
    jobs: list[QueuedJob] = []
    for entry in runs:
        key = str(entry["key"])
        raw_tpu = str(entry.get("tpu_variant") or "").strip().upper()
        raw_gpu = str(entry.get("gpu_variant") or "").strip().upper()
        raw_allowed = entry.get("allowed_tpus")
        if isinstance(raw_allowed, list) and raw_allowed:
            allowed_tpus = tuple(str(x).strip().upper() for x in raw_allowed if str(x).strip())
        elif raw_tpu in VERIFIED_TPU_ACCELERATORS:
            allowed_tpus = ("V6E1", "V5E1") if bool(entry.get("allow_heterogeneous", True)) else (raw_tpu,)
        elif raw_tpu or raw_gpu:
            allowed_tpus = (raw_tpu or raw_gpu,)
        else:
            allowed_tpus = ("V6E1", "V5E1")

        raw_pref = entry.get("preferred_tpu")
        preferred_tpu = (raw_tpu if raw_pref is None else str(raw_pref)).strip().upper()
        explicit_deps = tuple(str(d).strip() for d in (entry.get("depends_on") or []) if str(d).strip())
        inferred_deps = _infer_checkpoint_deps(str(entry.get("cli_args") or ""), dep_keys)
        merged_deps = tuple(dict.fromkeys([*explicit_deps, *inferred_deps]))

        jobs.append(QueuedJob(
            key=key, script=str(entry.get("script") or "scripts/run_wave108_chinchilla_scaling.py"),
            cli_args=str(entry.get("cli_args") or ""),
            remote_log=str(entry.get("remote_log") or f"/content/{key}.log"),
            remote_json=str(entry.get("remote_json") or f"/content/{key}_results.json"),
            priority=int(entry.get("priority", DEFAULT_JOB_PRIORITY)), preferred_tpu=preferred_tpu,
            allowed_tpus=allowed_tpus, min_hbm_gb=float(entry.get("min_hbm_gb", DEFAULT_MIN_HBM_GB)),
            pinned_session=str(entry.get("pinned_session") or ""), depends_on=merged_deps,
            pre_upload=tuple(entry.get("pre_upload") or ()), extra_harvest=tuple(entry.get("extra_harvest") or ()),
            raw_entry=dict(entry),
        ))
    return jobs


def make_session_slot(session: str, accel: str, auto_stop: bool = True) -> TpuSessionSpec:
    """Build a `TpuSessionSpec` with hardware HBM and compute weight capabilities."""
    norm = accel.strip().upper()
    if norm in TPU_CAPABILITIES:
        caps = TPU_CAPABILITIES[norm]
        is_gpu = False
    elif norm in GPU_FALLBACK_CAPABILITIES:
        caps = GPU_FALLBACK_CAPABILITIES[norm]
        is_gpu = True
    else:
        raise BackendGateError(f"Unknown accelerator `{accel}` for session `{session}`.")
    return TpuSessionSpec(
        session=session, tpu_variant=norm, hbm_gb=caps["hbm_gb"],
        speed_weight=caps["speed_weight"], peak_tflops=caps["peak_tflops"],
        auto_stop=auto_stop, is_gpu=is_gpu,
    )


def resolve_tpu_slots(runs: list[dict[str, Any]], tpu_sessions_arg: str = "") -> list[TpuSessionSpec]:
    """Resolve heterogeneous accelerator slots from `--tpu-sessions` or manifest runs."""
    slots: list[TpuSessionSpec] = []
    seen: set[str] = set()
    if tpu_sessions_arg.strip():
        for token in tpu_sessions_arg.split(","):
            part = token.strip()
            if not part:
                continue
            if ":" in part:
                sess, accel = part.split(":", 1)
            else:
                sess, accel = part, "V5E1"
            sess_clean = sess.strip()
            if sess_clean and sess_clean not in seen:
                seen.add(sess_clean)
                slots.append(make_session_slot(sess_clean, accel))
        return slots

    for entry in runs:
        sess = str(entry.get("session") or "").strip()
        if not sess or sess in seen:
            continue
        accel = str(entry.get("tpu_variant") or entry.get("gpu_variant") or "").strip().upper()
        if not accel:
            cands = entry.get("gpu_candidates") or []
            if cands:
                first = cands[0]
                accel = str(first.get("gpu") if isinstance(first, dict) else first).upper()
        if not accel:
            accel = "V5E1"
        seen.add(sess)
        slots.append(make_session_slot(sess, accel))
    return slots


def collect_wave108_109_extra_paths(jobs: list[QueuedJob], repo_root: Path = REPO_ROOT) -> list[str]:
    """Dynamically collect existing Wave 108/109 scripts plus manifest job scripts for bundling."""
    extra: list[str] = []
    for pattern in WAVE108_109_BUNDLE_GLOBS:
        for path in sorted(repo_root.glob(pattern)):
            if path.is_file():
                extra.append(str(path.relative_to(repo_root)))
    for job in jobs:
        rel = job.script.strip()
        if rel and (repo_root / rel).is_file():
            extra.append(rel)
    return list(dict.fromkeys(extra))


def build_wave108_109_bundle_b64(jobs: list[QueuedJob], repo_root: Path = REPO_ROOT) -> tuple[str, int, list[str]]:
    """Package `src/qdlblocks`, `src/qdlblocks_jax` (incl. `wave109_*.py`), and Wave 108/109 scripts."""
    extra_paths = collect_wave108_109_extra_paths(jobs, repo_root=repo_root)
    b64_payload, num_bytes = build_code_bundle_b64(extra_paths=extra_paths)
    return b64_payload, num_bytes, extra_paths


def push_bundle_to_session(executor: ColabCliExecutor, session: str, b64_payload: str) -> bool:
    """Upload and extract the Wave 108/109 code bundle onto `/content` sequentially."""
    remote_script = (
        "import base64, io, tarfile, sys\n"
        f"raw = base64.b64decode({b64_payload!r})\n"
        "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz') as tar:\n"
        "    tar.extractall('/content')\n"
        "sys.path.insert(0, '/content/src')\n"
        "import qdlblocks, qdlblocks_jax\n"
        "print('SYNC_OK:', qdlblocks.__file__, qdlblocks_jax.__file__)\n"
    )
    rc, out, _ = executor.exec_python(session, remote_script, timeout_sec=DEFAULT_EXEC_TIMEOUT_SEC, retries=3)
    return executor.dry_run or (rc == 0 and "SYNC_OK:" in out)


def verify_session_fineweb_cache(executor: ColabCliExecutor, slot: TpuSessionSpec, cfg: DispatcherConfig) -> CacheVerificationResult:
    """Probe `/content/.cache/fineweb_100M` and Google Drive mount, auto-symlinking missing shards."""
    probe_code = (
        "import json, os\n"
        f"cache_dir, drive_dir, req = {cfg.remote_cache_dir!r}, {cfg.drive_fineweb_dir!r}, {int(cfg.required_shards)}\n"
        "drive_mounted = os.path.isdir('/content/drive/MyDrive')\n"
        "os.makedirs(cache_dir, exist_ok=True)\n"
        "linked, present, missing = [], [], []\n"
        "def _ensure_shard(dst, drv, idx):\n"
        "    ok = os.path.exists(dst) and os.path.getsize(dst) > 0\n"
        "    if not ok and os.path.exists(drv) and os.path.getsize(drv) > 0:\n"
        "        if os.path.lexists(dst) or os.path.islink(dst):\n"
        "            os.unlink(dst)\n"
        "        os.symlink(drv, dst)\n"
        "        linked.append(idx)\n"
        "val_dst = os.path.join(cache_dir, 'fineweb_val_000000.bin')\n"
        "_ensure_shard(val_dst, os.path.join(drive_dir, 'fineweb_val_000000.bin'), 0)\n"
        "for idx in range(1, req + 1):\n"
        "    fn = f'fineweb_train_{idx:06d}.bin'\n"
        "    dst = os.path.join(cache_dir, fn)\n"
        "    _ensure_shard(dst, os.path.join(drive_dir, fn), idx)\n"
        "    (present if (os.path.exists(dst) and os.path.getsize(dst) > 0) else missing).append(idx)\n"
        "val_ready = os.path.exists(val_dst) and os.path.getsize(val_dst) > 0\n"
        "payload = {'drive_mounted': drive_mounted, 'val_ready': val_ready, "
        "'present_shards': present, 'missing_shards': missing, 'linked_from_drive': linked}\n"
        "print('CACHE_JSON:' + json.dumps(payload))\n"
    )
    if executor.dry_run:
        return CacheVerificationResult(
            session=slot.session, cache_ready=True, val_ready=True, drive_mounted=True,
            present_shards=tuple(range(1, cfg.required_shards + 1)), missing_shards=(),
            linked_from_drive=(), warning="dry-run simulated cache check",
        )
    rc, out, err = executor.exec_python(slot.session, probe_code, timeout_sec=60, retries=2)
    if rc != 0 or "CACHE_JSON:" not in out:
        return CacheVerificationResult(
            session=slot.session, cache_ready=False, val_ready=False, drive_mounted=False,
            present_shards=(), missing_shards=tuple(range(1, cfg.required_shards + 1)),
            linked_from_drive=(), warning=f"Cache probe failed (rc={rc}): {err.strip()[:160]}",
        )
    line = [ln for ln in out.splitlines() if "CACHE_JSON:" in ln][-1]
    info = json.loads(line.split("CACHE_JSON:", 1)[1])
    present = tuple(int(x) for x in info.get("present_shards", []))
    missing = tuple(int(x) for x in info.get("missing_shards", []))
    linked = tuple(int(x) for x in info.get("linked_from_drive", []))
    val_ready = bool(info.get("val_ready", False))
    drive_mounted = bool(info.get("drive_mounted", False))
    cache_ready = val_ready and len(missing) == 0
    warn = ""
    if not drive_mounted and missing:
        warn = f"Google Drive not mounted at /content/drive/MyDrive and {len(missing)} shard(s) missing."
    elif missing or not val_ready:
        warn = f"Incomplete FineWeb cache on {slot.session}: val_ready={val_ready}, missing={list(missing[:8])}"
    return CacheVerificationResult(
        session=slot.session, cache_ready=cache_ready, val_ready=val_ready, drive_mounted=drive_mounted,
        present_shards=present, missing_shards=missing, linked_from_drive=linked, warning=warn,
    )


def propagate_failed_dependencies(state: DispatcherState) -> list[str]:
    """Remove pending jobs whose `depends_on` includes any failed or blocked job key."""
    newly_blocked: list[str] = []
    changed = True
    while changed:
        changed = False
        dead_keys = state.failed_keys | set(state.blocked_jobs.keys())
        remaining: list[QueuedJob] = []
        for job in state.pending_jobs:
            bad_deps = [d for d in job.depends_on if d in dead_keys]
            if bad_deps:
                state.blocked_jobs[job.key] = f"BLOCKED_FAILED_DEP({','.join(bad_deps)})"
                newly_blocked.append(job.key)
                changed = True
            else:
                remaining.append(job)
        state.pending_jobs = remaining
    return newly_blocked


def _resolve_effective_pin(job: QueuedJob, checkpoint_sessions: dict[str, str], shared_drive_ckpts: bool) -> str:
    """Resolve session pinning from explicit `pinned_session` or local dependency checkpoints."""
    if job.pinned_session:
        return job.pinned_session
    if shared_drive_ckpts:
        return ""
    for dep in job.depends_on:
        if dep in checkpoint_sessions:
            return checkpoint_sessions[dep]
    return ""


def is_job_eligible_for_slot(
    job: QueuedJob, slot: TpuSessionSpec, state: DispatcherState, shared_drive_ckpts: bool = False
) -> bool:
    """Return True if `job` satisfies dependencies, hardware bounds, and session affinity for `slot`."""
    if any(dep not in state.completed_keys for dep in job.depends_on):
        return False
    if slot.tpu_variant not in job.allowed_tpus:
        return False
    if slot.hbm_gb < job.min_hbm_gb:
        return False
    eff_pin = _resolve_effective_pin(job, state.checkpoint_sessions, shared_drive_ckpts)
    if eff_pin and eff_pin != slot.session:
        return False
    return True


def select_next_job_for_slot(
    slot: TpuSessionSpec, state: DispatcherState, shared_drive_ckpts: bool = False
) -> QueuedJob | None:
    """Pick the highest-value eligible job for `slot` across heterogeneous `V6E1`/`V5E1` capabilities."""
    candidates: list[tuple[tuple[int, int, float, int], QueuedJob]] = []
    for idx, job in enumerate(state.pending_jobs):
        if not is_job_eligible_for_slot(job, slot, state, shared_drive_ckpts=shared_drive_ckpts):
            continue
        if job.preferred_tpu == slot.tpu_variant:
            pref_score = 1
        elif not job.preferred_tpu:
            pref_score = 0
        else:
            pref_score = -1
        hbm_fit = 1.0 if (slot.hbm_gb > 16.0 and job.min_hbm_gb > 16.0) else (job.min_hbm_gb / max(1.0, slot.hbm_gb))
        score = (int(job.priority), pref_score, hbm_fit, -idx)
        candidates.append((score, job))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def slot_can_ever_run_pending_job(
    slot: TpuSessionSpec, state: DispatcherState, shared_drive_ckpts: bool = False
) -> bool:
    """Return True if any pending job could still execute on `slot` now or after active runs finish."""
    for job in state.pending_jobs:
        if slot.tpu_variant not in job.allowed_tpus or slot.hbm_gb < job.min_hbm_gb:
            continue
        eff_pin = _resolve_effective_pin(job, state.checkpoint_sessions, shared_drive_ckpts)
        if eff_pin and eff_pin != slot.session:
            continue
        if not shared_drive_ckpts and job.depends_on and not job.pinned_session:
            dep_locked_elsewhere = False
            for dep in job.depends_on:
                act_sess = next((s for s, ar in state.active_runs.items() if ar.job.key == dep), None)
                if act_sess is not None and act_sess != slot.session:
                    dep_locked_elsewhere = True
            if dep_locked_elsewhere:
                continue
        return True
    return False


def validate_job_dependencies(state: DispatcherState) -> list[str]:
    """Block jobs with missing/filtered-out or cyclic `depends_on` references up front."""
    blocked_now: list[str] = []
    active_keys = {j.key for j in state.pending_jobs}
    valid_jobs: list[QueuedJob] = []
    for job in state.pending_jobs:
        missing = [d for d in job.depends_on if d not in active_keys]
        if missing:
            state.blocked_jobs[job.key] = f"BLOCKED_MISSING_DEP({','.join(missing)})"
            blocked_now.append(job.key)
        else:
            valid_jobs.append(job)
    state.pending_jobs = valid_jobs
    blocked_now.extend(propagate_failed_dependencies(state))

    dep_map = {j.key: j.depends_on for j in state.pending_jobs}
    cyclic_keys: set[str] = set()
    for start in dep_map:
        stack, seen = list(dep_map[start]), set()
        while stack:
            cur = stack.pop()
            if cur == start:
                cyclic_keys.add(start)
                break
            if cur not in seen and cur in dep_map:
                seen.add(cur)
                stack.extend(dep_map[cur])
    if cyclic_keys:
        state.pending_jobs = [j for j in state.pending_jobs if j.key not in cyclic_keys]
        for k in sorted(cyclic_keys):
            state.blocked_jobs[k] = "BLOCKED_CYCLIC_DEP"
            blocked_now.append(k)
        blocked_now.extend(propagate_failed_dependencies(state))
    return blocked_now


def resolve_unsatisfiable_pending_jobs(state: DispatcherState, shared_drive_ckpts: bool = False) -> list[str]:
    """Block pending jobs that no remaining non-stopped slot can execute when `active_runs` is empty."""
    live_slots = [s for s in state.slots if s.session not in state.stopped_sessions]
    blocked_now: list[str] = []
    remaining: list[QueuedJob] = []
    for job in state.pending_jobs:
        eff_pin = _resolve_effective_pin(job, state.checkpoint_sessions, shared_drive_ckpts)
        can_match = any(
            s.tpu_variant in job.allowed_tpus and s.hbm_gb >= job.min_hbm_gb and eff_pin in ("", s.session)
            for s in live_slots
        )
        if not can_match:
            state.blocked_jobs[job.key] = "BLOCKED_UNSATISFIABLE"
            blocked_now.append(job.key)
        else:
            remaining.append(job)
    state.pending_jobs = remaining
    blocked_now.extend(propagate_failed_dependencies(state))
    for job in state.pending_jobs:
        state.blocked_jobs[job.key] = "BLOCKED_UNSATISFIABLE"
        blocked_now.append(job.key)
    state.pending_jobs = []
    return blocked_now


def _fetch_daemon_snapshot(daemon_url: str = DEFAULT_DAEMON_SNAPSHOT_URL, timeout_sec: float = 2.0) -> dict[str, Any] | None:
    """Read local `monitor_colab_runs.py --serve` JSON snapshot if fresh to avoid `colab exec` contention."""
    try:
        with urllib.request.urlopen(daemon_url, timeout=timeout_sec) as resp:
            if int(resp.status) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                return None
            ts = float(data.get("generated_at_epoch") or data.get("ts") or 0.0)
            if ts <= 0.0 and isinstance(data.get("updated_at"), str) and data["updated_at"].strip():
                try:
                    ts = datetime.strptime(data["updated_at"].strip(), "%Y-%m-%d %H:%M:%S").timestamp()
                except ValueError:
                    ts = 0.0
            if ts > 0.0 and (time.time() - ts) > DEFAULT_DAEMON_FRESHNESS_SEC:
                return None
            return data
    except Exception:
        return None


def _daemon_reports_run_alive(snapshot: dict[str, Any] | None, run_key: str) -> bool:
    """Return True if a fresh daemon snapshot explicitly marks `run_key` as currently running."""
    if not isinstance(snapshot, dict) or not run_key:
        return False
    candidates: list[dict[str, Any]] = []
    top_entry = snapshot.get(run_key)
    if isinstance(top_entry, dict):
        candidates.append(top_entry)
    for list_key in ("runs_catalog", "runs"):
        for item in snapshot.get(list_key) or []:
            if isinstance(item, dict) and item.get("key") == run_key:
                candidates.append(item)
    for item in candidates:
        state_str = str(item.get("run_state") or item.get("status") or "").upper()
        if state_str in ("RUNNING", "COMPILING", "ALIVE") or bool(item.get("ps_alive", False)):
            return True
    return False


def dispatch_job_to_slot(
    executor: ColabCliExecutor, slot: TpuSessionSpec, job: QueuedJob, state: DispatcherState, cfg: DispatcherConfig
) -> bool:
    """Upload pre-uploads if needed and launch `job` detached on `slot.session`."""
    if job.pre_upload and not executor.dry_run:
        if not executor.run_locked(lambda: sync_run_pre_uploads(slot.session, list(job.pre_upload))):
            return False

    script_base = Path(job.script).name
    pgrep_pat = f"[{script_base[0]}]{script_base[1:]}"
    rm_stale = (
        f"rm -f {job.remote_json} {job.remote_log} "
        f"/content/.cache/live_logs/{job.key}.log /content/.cache/live_logs/{job.key}_results.json"
    )
    full_train_cmd = (
        f"{rm_stale} && PYTHONPATH=/content/src /usr/bin/python3 -u /content/{job.script} "
        f"{job.cli_args} --out-json {job.remote_json} > {job.remote_log} 2>&1"
    )
    launch_code = (
        "import os, subprocess\n"
        f"subprocess.run(['pkill', '-9', '-f', {pgrep_pat!r}], check=False)\n"
        "pid = os.getpid()\n"
        f"detached_cmd = f'sleep 1 && kill -9 {{pid}} && sleep 2 && {full_train_cmd}'\n"
        "subprocess.Popen(['bash', '-c', detached_cmd], start_new_session=True)\n"
        "print('LAUNCH_DISPATCHED')\n"
    )
    rc, out, err = executor.exec_python(slot.session, launch_code, timeout_sec=45, retries=2)
    dispatched = executor.dry_run or rc == 0 or "LAUNCH_DISPATCHED" in out or "Websocket closed" in err or "EOF" in err
    if not dispatched:
        return False

    if not executor.dry_run:
        (cfg.live_logs_dir / f"{job.key}_results.json").unlink(missing_ok=True)
    state.pending_jobs = [j for j in state.pending_jobs if j.key != job.key]
    state.active_runs[slot.session] = ActiveRun(
        job=job, slot=slot, dispatched_at=time.time(), last_poll_at=time.time(), started_monotonic=time.monotonic()
    )
    state.dispatched_records.append(
        {"key": job.key, "session": slot.session, "tpu_variant": slot.tpu_variant, "script": job.script}
    )
    return True


def _write_harvested_files(data: dict[str, Any], job: QueuedJob, live_logs_dir: Path) -> tuple[float | None, bool]:
    """Persist harvested `.log`, `.stdout.log`, `_results.json`, and extras to `live_logs_dir`."""
    live_logs_dir.mkdir(parents=True, exist_ok=True)
    local_log = live_logs_dir / f"{job.key}.log"
    local_stdout = live_logs_dir / f"{job.key}.stdout.log"
    local_json = live_logs_dir / f"{job.key}_results.json"

    if data.get("log_b64"):
        local_log.write_bytes(base64.b64decode(data["log_b64"]))
    if data.get("stdout_b64"):
        local_stdout.write_bytes(base64.b64decode(data["stdout_b64"]))

    extras_map = data.get("extras") or {}
    for item in job.extra_harvest:
        r_p, l_p = str(item.get("remote") or ""), str(item.get("local") or "")
        if r_p and l_p and extras_map.get(r_p):
            dst = Path(l_p) if Path(l_p).is_absolute() else (REPO_ROOT / l_p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(extras_map[r_p]))

    best_ce: float | None = None
    json_done = False
    if data.get("json_b64"):
        raw_json = base64.b64decode(data["json_b64"])
        try:
            res_obj = json.loads(raw_json.decode("utf-8"))
        except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
            res_obj = None
        if isinstance(res_obj, dict):
            local_json.write_bytes(raw_json)
            json_done = bool(res_obj.get("completed", True))
            best_ce = res_obj.get("best_val_ce") or res_obj.get("val_ce") or res_obj.get("final_ema_val_ce")
    if best_ce is None and local_log.exists():
        matches = VAL_CE_RE.findall(local_log.read_text(encoding="utf-8", errors="replace"))
        if matches:
            best_ce = min(float(x) for x in matches)
    return best_ce, json_done


def poll_and_harvest_slot(
    executor: ColabCliExecutor, active: ActiveRun, state: DispatcherState,
    cfg: DispatcherConfig, daemon_snapshot: dict[str, Any] | None = None,
) -> bool:
    """Poll `active.slot.session`, harvest artifacts into `live_logs_dir`, and return True if finished."""
    job, slot = active.job, active.slot
    if cfg.prefer_daemon_poll and not executor.dry_run and _daemon_reports_run_alive(daemon_snapshot, job.key):
        return False

    script_base = Path(job.script).name
    pgrep_pat = f"[{script_base[0]}]{script_base[1:]}"
    std_log = f"/content/.cache/live_logs/{job.key}.log"
    std_json = f"/content/.cache/live_logs/{job.key}_results.json"
    extra_remotes = [str(it["remote"]) for it in job.extra_harvest if it.get("remote")]
    probe_code = (
        "import base64, json, os, subprocess\n"
        f"pids = [p for p in subprocess.getoutput(\"pgrep -f '{pgrep_pat}'\").splitlines() if p.strip()]\n"
        f"chosen_log = {std_log!r} if (os.path.exists({std_log!r}) and os.path.getsize({std_log!r}) > 0) else {job.remote_log!r}\n"
        f"chosen_json = {job.remote_json!r} if (os.path.exists({job.remote_json!r}) and os.path.getsize({job.remote_json!r}) > 0) else {std_json!r}\n"
        "res = {'pids': pids, 'log_b64': None, 'stdout_b64': None, 'json_b64': None, 'extras': {}, 'log_tail': ''}\n"
        "if os.path.exists(chosen_log):\n"
        "    raw_l = open(chosen_log, 'rb').read()\n"
        "    res['log_b64'] = base64.b64encode(raw_l).decode('ascii')\n"
        "    res['log_tail'] = raw_l.decode('utf-8', errors='replace')[-2000:]\n"
        f"if chosen_log != {job.remote_log!r} and os.path.exists({job.remote_log!r}) and os.path.getsize({job.remote_log!r}) > 0:\n"
        f"    res['stdout_b64'] = base64.b64encode(open({job.remote_log!r}, 'rb').read()).decode('ascii')\n"
        "if os.path.exists(chosen_json):\n"
        "    res['json_b64'] = base64.b64encode(open(chosen_json, 'rb').read()).decode('ascii')\n"
        f"for ep in {extra_remotes!r}:\n"
        "    if os.path.exists(ep) and os.path.getsize(ep) > 0:\n"
        "        res['extras'][ep] = base64.b64encode(open(ep, 'rb').read()).decode('ascii')\n"
        "print('POLL_HARVEST:' + json.dumps(res))\n"
    )
    if executor.dry_run:
        best_ce, json_done = None, True
        log_tail = "COMPLETED"
        pids: list[str] = []
    else:
        rc, out, _ = executor.exec_python(slot.session, probe_code, timeout_sec=DEFAULT_EXEC_TIMEOUT_SEC, retries=2)
        if rc != 0 or "POLL_HARVEST:" not in out:
            return False
        line = [ln for ln in out.splitlines() if "POLL_HARVEST:" in ln][-1]
        data = json.loads(line.split("POLL_HARVEST:", 1)[1])
        best_ce, json_done = _write_harvested_files(data, job, cfg.live_logs_dir)
        log_tail = str(data.get("log_tail") or "")
        pids = data.get("pids") or []
    marker_done = any(m in log_tail for m in COMPLETION_MARKERS)
    in_startup_grace = not executor.dry_run and active.started_monotonic > 0.0 and (time.monotonic() - active.started_monotonic) < cfg.startup_grace_sec
    if not pids and not json_done and not marker_done and in_startup_grace:
        return False
    if not pids or json_done or marker_done:
        succeeded = json_done or marker_done
        state.active_runs.pop(slot.session, None)
        if succeeded:
            state.completed_keys.add(job.key)
            state.checkpoint_sessions[job.key] = slot.session
        else:
            state.failed_keys.add(job.key)
        state.harvested_records.append({
            "key": job.key, "session": slot.session, "tpu_variant": slot.tpu_variant,
            "status": "COMPLETED" if succeeded else "FAILED", "best_val_ce": best_ce,
        })
        if not executor.dry_run:
            trigger_benchmark_server_reload(server_url=DEFAULT_SERVER_RELOAD_URL, timeout=3.0)
        return True
    return False


def maybe_auto_stop_idle_slots(executor: ColabCliExecutor, state: DispatcherState, cfg: DispatcherConfig) -> list[str]:
    """Immediately stop each idle slot whose remaining eligible work queue is empty (`colab stop -s`)."""
    if not cfg.auto_stop_on_empty:
        return []
    stopped_now: list[str] = []
    for slot in state.slots:
        if not slot.auto_stop or slot.session in state.stopped_sessions or slot.session in state.active_runs:
            continue
        if not slot_can_ever_run_pending_job(slot, state, shared_drive_ckpts=cfg.shared_drive_ckpts):
            reason = "queue_empty" if not state.pending_jobs else "no_eligible_pending_jobs"
            ok = executor.stop_session(slot.session)
            state.stopped_sessions[slot.session] = {
                "session": slot.session, "tpu_variant": slot.tpu_variant,
                "stopped_ok": ok, "reason": reason, "stopped_at_epoch": time.time(),
            }
            stopped_now.append(slot.session)
    return stopped_now


def run_dispatch_loop(
    cfg: DispatcherConfig, executor: ColabCliExecutor, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run the end-to-end heterogeneous TPU dispatch, polling, harvest, and auto-stop loop."""
    loaded_manifest = manifest if manifest is not None else load_manifest(cfg.manifest_path)
    runs = filter_runs(loaded_manifest, only_keys=cfg.only_keys or None, only_sessions=cfg.only_sessions or None)
    if not runs:
        raise ValueError("No matching runs found in manifest after filtering.")

    all_manifest_keys = {str(r["key"]) for r in (loaded_manifest.get("runs") or []) if r.get("key")}
    jobs = parse_manifest_jobs(runs, known_keys=all_manifest_keys)
    slots = resolve_tpu_slots(runs, tpu_sessions_arg=cfg.tpu_sessions_arg)
    sessions_map = load_sessions_state(cfg.sessions_config_path) if cfg.sessions_config_path else load_sessions_state()
    gate_report = validate_backend_policy(jobs, slots, cfg.backend_policy, sessions_map=sessions_map)

    if not cfg.dry_run:
        cmd_register_cards(runs, manifest=loaded_manifest)

    b64_payload, bundle_bytes, extra_paths = build_wave108_109_bundle_b64(jobs, repo_root=REPO_ROOT)
    state = DispatcherState(slots=slots, pending_jobs=jobs)
    validate_job_dependencies(state)

    if state.pending_jobs:
        for slot in state.slots:
            if not cfg.dry_run and not executor.ensure_tpu_session(slot, sessions_map=sessions_map):
                raise RuntimeError(f"Failed to provision/verify session `{slot.session}` ({slot.tpu_variant}).")
            if cfg.push_code and not push_bundle_to_session(executor, slot.session, b64_payload):
                raise RuntimeError(f"Failed to push Wave 108/109 bundle to session `{slot.session}`.")
            if cfg.verify_cache_drive:
                cache_res = verify_session_fineweb_cache(executor, slot, cfg)
                state.cache_reports[slot.session] = cache_res
                if cfg.strict_cache and not cache_res.cache_ready:
                    raise RuntimeError(f"Strict FineWeb cache check failed on {slot.session}: {cache_res.warning}")

    cycle = 0
    while state.pending_jobs or state.active_runs:
        cycle += 1
        propagate_failed_dependencies(state)
        daemon_snap = _fetch_daemon_snapshot() if (cfg.prefer_daemon_poll and not cfg.dry_run) else None

        for sess in list(state.active_runs.keys()):
            poll_and_harvest_slot(executor, state.active_runs[sess], state, cfg, daemon_snapshot=daemon_snap)
        propagate_failed_dependencies(state)

        for slot in state.slots:
            if slot.session in state.active_runs or slot.session in state.stopped_sessions:
                continue
            nxt = select_next_job_for_slot(slot, state, shared_drive_ckpts=cfg.shared_drive_ckpts)
            if nxt is not None:
                dispatch_job_to_slot(executor, slot, nxt, state, cfg)

        maybe_auto_stop_idle_slots(executor, state, cfg)
        if not state.pending_jobs and not state.active_runs:
            break
        if not state.active_runs and state.pending_jobs:
            resolve_unsatisfiable_pending_jobs(state, shared_drive_ckpts=cfg.shared_drive_ckpts)
            maybe_auto_stop_idle_slots(executor, state, cfg)
            break
        if cfg.max_cycles > 0 and cycle >= cfg.max_cycles:
            break
        if not cfg.dry_run:
            time.sleep(cfg.poll_interval_sec)

    maybe_auto_stop_idle_slots(executor, state, cfg)
    return {
        "dry_run": cfg.dry_run, "manifest": str(cfg.manifest_path), "backend_gate": gate_report,
        "bundle_bytes_xz": bundle_bytes, "bundle_extra_paths": extra_paths,
        "slots": [asdict(s) for s in state.slots], "cache_reports": {k: asdict(v) for k, v in state.cache_reports.items()},
        "dispatched_jobs": state.dispatched_records, "harvested_jobs": state.harvested_records,
        "completed_keys": sorted(state.completed_keys), "failed_keys": sorted(state.failed_keys),
        "blocked_jobs": state.blocked_jobs, "auto_stopped_sessions": state.stopped_sessions,
        "cli_commands_count": len(executor.command_log),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `scripts/colab_multi_accel_dispatcher.py`."""
    ap = argparse.ArgumentParser(description="Dynamic Heterogeneous Multi-Accelerator Colab TPU Dispatcher (Wave 108/109).")
    ap.add_argument("--manifest", type=Path, required=True, help="Wave manifest JSON path.")
    ap.add_argument("--tpu-sessions", type=str, default="", help="Comma-separated slot:variant (e.g. tpu_v6:V6E1,tpu_v5:V5E1).")
    ap.add_argument("--only", type=str, default="", help="Comma-separated run keys to filter.")
    ap.add_argument("--sessions", type=str, default="", help="Comma-separated session names to filter.")
    ap.add_argument("--sessions-config", type=Path, default=None, help="Optional path to colab-cli sessions.json.")
    ap.add_argument("--live-logs-dir", type=Path, default=DEFAULT_LIVE_LOGS_DIR, help="Local directory for harvested logs/JSON.")
    ap.add_argument("--lock-path", type=Path, default=DEFAULT_EXEC_LOCK_PATH, help="Cross-process flock file for colab-cli.")
    ap.add_argument("--poll-interval-sec", type=float, default=DEFAULT_POLL_INTERVAL_SEC, help="Polling interval in seconds.")
    ap.add_argument("--required-shards", type=int, default=DEFAULT_REQUIRED_SHARDS, help="Required FineWeb train shards.")
    ap.add_argument("--drive-fineweb-dir", type=str, default=DEFAULT_DRIVE_FINEWEB_DIR, help="Drive FineWeb shard path.")
    ap.add_argument("--remote-cache-dir", type=str, default=DEFAULT_FINEWEB_REMOTE_CACHE_DIR, help="Colab FineWeb cache dir.")
    ap.add_argument("--max-cycles", type=int, default=0, help="Optional maximum scheduler cycles (0 = unlimited).")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    ap.add_argument("--dry-run", action="store_true", help="Validate gate/bundle and simulate queue + auto-stop locally.")
    ap.add_argument("--no-auto-stop", action="store_true", help="Disable auto-stop (`colab stop -s`) when queue empties.")
    ap.add_argument("--no-push-code", action="store_true", help="Skip uploading Wave 108/109 code bundle.")
    ap.add_argument("--no-cache-verify", action="store_true", help="Skip FineWeb cache / Drive mount probe.")
    ap.add_argument("--strict-cache", action="store_true", help="Abort if FineWeb shards or Drive cache are incomplete.")
    ap.add_argument("--no-daemon-poll", action="store_true", help="Disable reading :8765/api/snapshot during polling.")
    ap.add_argument("--shared-drive-ckpts", action="store_true", help="Allow dependent eval jobs across sessions via Drive.")
    ap.add_argument("--allow-unverified-gpu-backend", action="store_true", help="Override F5 TPU-only gate (requires reason).")
    ap.add_argument("--gpu-backend-verified-reason", type=str, default="", help="Mandatory reason if overriding GPU gate.")
    return ap


def _config_from_args(ns: argparse.Namespace) -> DispatcherConfig:
    """Translate parsed CLI arguments into a frozen `DispatcherConfig`."""
    policy = BackendPolicy(
        allow_unverified_gpu=bool(ns.allow_unverified_gpu_backend),
        gpu_verified_reason=str(ns.gpu_backend_verified_reason or ""),
    )
    return DispatcherConfig(
        manifest_path=ns.manifest, sessions_config_path=ns.sessions_config, live_logs_dir=ns.live_logs_dir,
        lock_path=ns.lock_path, poll_interval_sec=float(ns.poll_interval_sec), dry_run=bool(ns.dry_run),
        auto_stop_on_empty=not bool(ns.no_auto_stop), verify_cache_drive=not bool(ns.no_cache_verify),
        strict_cache=bool(ns.strict_cache), required_shards=int(ns.required_shards),
        drive_fineweb_dir=str(ns.drive_fineweb_dir), remote_cache_dir=str(ns.remote_cache_dir),
        push_code=not bool(ns.no_push_code), prefer_daemon_poll=not bool(ns.no_daemon_poll),
        shared_drive_ckpts=bool(ns.shared_drive_ckpts), max_cycles=int(ns.max_cycles),
        json_out=ns.json_out, backend_policy=policy, tpu_sessions_arg=str(ns.tpu_sessions or ""),
        only_keys=str(ns.only or ""), only_sessions=str(ns.sessions or ""),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success or non-zero on gate/runtime errors."""
    cfg = _config_from_args(build_parser().parse_args(argv))
    executor = ColabCliExecutor(
        colab_bin=cfg.colab_bin, lock_path=cfg.lock_path,
        sessions_config_path=cfg.sessions_config_path, dry_run=cfg.dry_run,
    )
    try:
        report = run_dispatch_loop(cfg, executor)
    except BackendGateError as exc:
        print(f"[BACKEND GATE ERROR] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[DISPATCHER ERROR] {exc}", file=sys.stderr)
        return 1

    if cfg.json_out is not None:
        cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[DISPATCHER] dry_run={report['dry_run']} | slots={len(report['slots'])} | "
        f"completed={len(report['completed_keys'])} | failed={len(report['failed_keys'])} | "
        f"blocked={report['blocked_jobs']} | auto_stopped={list(report['auto_stopped_sessions'].keys())}"
    )
    if report["failed_keys"] or report["blocked_jobs"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
