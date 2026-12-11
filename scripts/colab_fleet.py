#!/usr/bin/env python3
"""Declarative Colab GPU/TPU Fleet Manager for QuantumDLBlocks (`scripts/colab_fleet.py`).

Replaces ad-hoc `colab exec` base64 tarballs, manual detached `subprocess.Popen` one-liners,
and manual log/JSON harvesting with a single deterministic CLI tool.

Key Features:
- Sequential execution across sessions to prevent `~/.config/colab-cli/sessions.json` race conditions.
- Automatic retry with exponential backoff on transient Colab WebSocket/proxy disconnects.
- Safe IPython kernel release idiom (`kill -9 <kernel_pid> && sleep 2`) when launching detached runs
  so GPU VRAM and TPU `/dev/accel0` locks are cleanly freed.
- Double-launch guard (refuses to launch on a session that already has an active training process
  unless `--force` is passed).

Subcommands:
  status     Inspect GPU hardware, running PIDs, and latest log tail across a wave manifest.
  push-code  Package `src/qdlblocks`, `src/qdlblocks_jax`, and `examples/11_*.py` and sync to sessions.
  launch     Launch detached training runs from a declarative JSON wave manifest (and verify PIDs).
  harvest    Pull completed `.log` and `_results.json` files into `.cache/live_logs/` and print summary.
  kill       Terminate running training processes on specified sessions.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
COLAB_BIN = Path("/home/festivity/.local/bin/colab")
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "live_logs"
DEFAULT_MODEL_CARDS_DIR = REPO_ROOT / ".cache" / "model_cards"
DEFAULT_SERVER_RELOAD_URL = "http://127.0.0.1:8765/api/reload"
DEFAULT_SERVER_RELOAD_TIMEOUT_SEC = 10.0
# Google Colab's Jupyter `/api/contents/` proxy caps base64 JSON PUT bodies at 32 MiB;
# 18 MiB binary chunks (~24 MiB base64) stay safely below the proxy limit.
PRE_UPLOAD_CHUNK_BYTES = 18 * 1024 * 1024
PRE_UPLOAD_PART_RETRIES = 3


def run_colab_exec(
    session: str,
    python_code: str,
    timeout: int = 90,
    retries: int = 3,
) -> tuple[int, str, str]:
    """Execute Python code on a remote Colab session sequentially with retry backoff.

    Uses `-f <temp_file>` so payloads of any size bypass Linux MAX_ARG_STRLEN limits.
    """
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_script = DEFAULT_CACHE_DIR / f"_tmp_colab_exec_{session}.py"
    tmp_script.write_text(python_code, encoding="utf-8")
    cmd = [
        str(COLAB_BIN),
        "exec",
        "-s",
        session,
        "--timeout",
        str(float(timeout)),
        "-f",
        str(tmp_script),
    ]
    last_rc, last_out, last_err = 1, "", ""
    try:
        for attempt in range(1, retries + 1):
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout + 15,
                    check=False,
                )
                last_rc, last_out, last_err = proc.returncode, proc.stdout, proc.stderr
                if proc.returncode == 0:
                    return 0, proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                last_rc = 124
                last_out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                last_err = f"Timeout after {timeout}s on attempt {attempt}/{retries}"
            if attempt < retries:
                time.sleep(2.0 * attempt)
    finally:
        tmp_script.unlink(missing_ok=True)
    return last_rc, last_out, last_err


def build_code_bundle_b64(
    include_paths: list[str] | None = None,
    extra_paths: list[str] | None = None,
) -> tuple[str, int]:
    """Create an in-memory xz-compressed tarball of `src/`, `examples/11_*.py`, and benchmark scripts."""
    if include_paths is None:
        include_paths = [
            "src/qdlblocks",
            "src/qdlblocks_jax",
            "examples/11_fineweb_100m_multiepoch_gpu_tpu.py",
            "scripts/pure_density_matrix_bench.py",
            "scripts/factored_kraus_density_bench.py",
            "scripts/run_wave103_jax_pallas_scaling.py",
            "scripts/eval_wave103_jax_tpu.py",
            "scripts/eval_wave103_downstream_and_ttt.py",
            "scripts/eval_downstream_ar.py",
            "scripts/eval_wave102_test_time_and_downstream.py",
            "scripts/bench_wave104_v5e1_gate.py",
            "scripts/bench_wave105_v5e1_gate.py",
            "scripts/eval_wave105_jax_tpu.py",
            "scripts/bench_wave106_v5e1_gate.py",
            "scripts/run_wave106_jax_scaling.py",
            "scripts/eval_wave106_jax_tpu.py",
            "scripts/bench_wave107_v5e1_gate.py",
            "scripts/run_wave109_scaling.py",
            "scripts/run_wave110_v6e1_ablations.py",
            "scripts/run_wave112_ablations.py",
        ]
    merged_paths = list(dict.fromkeys(list(include_paths) + list(extra_paths or [])))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tar:
        for rel in merged_paths:
            abs_path = REPO_ROOT / rel
            if not abs_path.exists():
                raise FileNotFoundError(f"Required bundle path not found: {abs_path}")
            tar.add(str(abs_path), arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    raw_bytes = buf.getvalue()
    return base64.b64encode(raw_bytes).decode("ascii"), len(raw_bytes)


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate a wave manifest JSON file."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "runs" not in data or not isinstance(data["runs"], list):
        raise ValueError(f"Manifest {manifest_path} must contain a top-level 'runs' list.")
    return data


def filter_runs(
    manifest: dict[str, Any],
    only_keys: str | None = None,
    only_sessions: str | None = None,
) -> list[dict[str, Any]]:
    runs = list(manifest["runs"])
    if only_keys:
        allowed = {k.strip() for k in only_keys.split(",") if k.strip()}
        runs = [r for r in runs if r["key"] in allowed]
    if only_sessions:
        allowed_s = {s.strip() for s in only_sessions.split(",") if s.strip()}
        runs = [r for r in runs if r["session"] in allowed_s]
    return runs


def _resolve_session_candidates(run: dict[str, Any]) -> list[tuple[str, str, bool]]:
    """Resolve ordered `(accel_flag, accel_val, high_mem)` candidates for a manifest run.

    Honors explicit `gpu_candidates` lists and `no_fallback=True` so high-VRAM manifests
    never silently fall back to 23 GiB `L4` or 15 GiB `T4` runtimes.
    """
    session = str(run["session"])
    is_a100 = "a100" in session.lower() or "a100" in str(run.get("hardware", "")).lower()
    gpu_variant = str(run.get("gpu_variant", "A100" if is_a100 else "G4"))
    tpu_variant = run.get("tpu_variant")
    high_mem = bool(run.get("high_mem", is_a100))

    if tpu_variant:
        return [("tpu", str(tpu_variant), high_mem)]

    raw_candidates = run.get("gpu_candidates")
    if isinstance(raw_candidates, list) and raw_candidates:
        resolved: list[tuple[str, str, bool]] = []
        for item in raw_candidates:
            if isinstance(item, dict):
                cand_gpu = str(item.get("gpu") or item.get("gpu_variant") or gpu_variant).strip()
                cand_hm = bool(item.get("high_mem", high_mem))
            else:
                cand_gpu = str(item).strip()
                cand_hm = high_mem
            if cand_gpu:
                resolved.append(("gpu", cand_gpu, cand_hm))
        if resolved:
            return resolved

    if bool(run.get("no_fallback", False)):
        return [("gpu", gpu_variant, high_mem)]

    fallbacks = [gpu_variant] + [g for g in ("G4", "A100", "L4", "T4") if g != gpu_variant]
    return [("gpu", g, high_mem) for g in fallbacks]


def cmd_ensure_sessions(runs: list[dict[str, Any]]) -> bool:
    """Ensure all sessions in `runs` exist in `~/.config/colab-cli/sessions.json`, creating missing ones sequentially."""
    sessions_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
    existing_sessions: dict[str, Any] = {}
    if sessions_file.exists():
        try:
            existing_sessions = json.loads(sessions_file.read_text(encoding="utf-8"))
        except Exception:
            existing_sessions = {}

    all_ok = True
    for run in runs:
        session = run["session"]
        if session in existing_sessions:
            rc, out, _ = run_colab_exec(session, 'print("ALIVE")', timeout=45, retries=3)
            if rc == 0 and "ALIVE" in out:
                print(f"  [SESSION OK] {session} is already active.")
                continue
            print(f"  [SESSION STALE] {session} not responding after 3 retries; recreating...")
            subprocess.run([str(COLAB_BIN), "stop", "-s", session], capture_output=True, text=True, check=False)

        candidates = _resolve_session_candidates(run)
        provisioned = False
        for accel_flag, accel_val, cand_high_mem in candidates:
            cmd = [str(COLAB_BIN), "new", "-s", session, f"--{accel_flag}", accel_val]
            if cand_high_mem:
                cmd.append("--high-mem")
            print(f"  [PROVISIONING] {' '.join(cmd)} ...")
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
            dt = time.time() - t0
            if proc.returncode == 0:
                print(f"  [PROVISIONED] {session} with {accel_flag.upper()}={accel_val} (high_mem={cand_high_mem}, {dt:.1f}s)")
                provisioned = True
                break
            print(
                f"  [WARN PROVISIONING] {session} ({accel_val}, rc={proc.returncode}, {dt:.1f}s): "
                f"{proc.stdout.strip()} | {proc.stderr.strip()}",
                file=sys.stderr,
            )
        if not provisioned:
            all_ok = False
    return all_ok


def cmd_push_code(runs: list[dict[str, Any]], ensure_sessions: bool = True) -> bool:
    """Push the current local `src/` and `examples/11_*.py` bundle to all unique sessions in `runs`."""
    if ensure_sessions and not cmd_ensure_sessions(runs):
        return False
    extra_scripts = [str(r["script"]) for r in runs if r.get("script")]
    b64_payload, num_bytes = build_code_bundle_b64(extra_paths=extra_scripts)
    sessions = list(dict.fromkeys(r["session"] for r in runs))
    print(f"[push-code] Built xz code bundle ({num_bytes:,} bytes compressed) for {len(sessions)} session(s): {sessions}")

    remote_script = f"""
import base64, io, tarfile, sys
raw = base64.b64decode({b64_payload!r})
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tar:
    tar.extractall("/content")
sys.path.insert(0, "/content/src")
import qdlblocks
print("SYNC_OK:", qdlblocks.__file__)
"""
    all_ok = True
    for session in sessions:
        t0 = time.time()
        rc, out, err = run_colab_exec(session, remote_script, timeout=90)
        dt = time.time() - t0
        if rc == 0 and "SYNC_OK:" in out:
            print(f"  [OK] {session} ({dt:.1f}s): {out.strip().splitlines()[-1]}")
        else:
            all_ok = False
            print(f"  [ERR] {session} (rc={rc}, {dt:.1f}s): {out.strip()} | {err.strip()}", file=sys.stderr)
    return all_ok


def cmd_status(runs: list[dict[str, Any]]) -> int:
    """Check GPU hardware, running processes, and latest log progress for each run."""
    print(f"{'Session':<16} | {'Run Key':<38} | {'GPU':<24} | {'PID':<7} | {'Latest Log Line'}")
    print("-" * 135)
    for run in runs:
        session = run["session"]
        key = run["key"]
        script_rel = run.get("script", "examples/11_fineweb_100m_multiepoch_gpu_tpu.py")
        script_base = Path(script_rel).name
        pgrep_pat = f"[{script_base[0]}]{script_base[1:]}"
        log_path = run.get("remote_log", f"/content/{key}.log")
        std_log_path = f"/content/.cache/live_logs/{key}.log"
        probe_code = f"""
import json, os, subprocess
gpu = subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null").splitlines()
gpu_str = gpu[0].strip() if gpu else "No GPU / TPU"
pids = subprocess.getoutput("pgrep -f '{pgrep_pat}'").splitlines()
last_line = ""
cand_paths = [{std_log_path!r}, {log_path!r}]
chosen = next((p for p in cand_paths if os.path.exists(p) and os.path.getsize(p) > 0), {log_path!r})
if os.path.exists(chosen):
    with open(chosen, "r", errors="replace") as f:
        lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        last_line = lines[-1] if lines else "(empty log)"
else:
    last_line = "(log not found)"
print("STATUS_JSON:" + json.dumps({{"gpu": gpu_str, "pids": pids, "last_line": last_line[-90:]}}))
"""
        rc, out, err = run_colab_exec(session, probe_code, timeout=45, retries=2)
        if rc == 0 and "STATUS_JSON:" in out:
            payload_line = [ln for ln in out.splitlines() if "STATUS_JSON:" in ln][-1]
            info = json.loads(payload_line.split("STATUS_JSON:", 1)[1])
            pid_str = ",".join(info["pids"]) if info["pids"] else "-"
            print(f"{session:<16} | {key:<38} | {info['gpu'][:24]:<24} | {pid_str:<7} | {info['last_line']}")
        else:
            print(f"{session:<16} | {key:<38} | {'ERROR':<24} | {'-':<7} | rc={rc} {err.strip()[:60]}")
    return 0


def trigger_benchmark_server_reload(
    server_url: str = DEFAULT_SERVER_RELOAD_URL,
    timeout: float = DEFAULT_SERVER_RELOAD_TIMEOUT_SEC,
) -> bool:
    """Send a non-blocking POST /api/reload to the permanent benchmarking server if running."""
    import urllib.request

    req = urllib.request.Request(
        server_url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


def cmd_register_cards(
    runs: list[dict[str, Any]],
    manifest: dict[str, Any] | None = None,
    cards_dir: Path = DEFAULT_MODEL_CARDS_DIR,
    server_url: str = DEFAULT_SERVER_RELOAD_URL,
) -> int:
    """Generate `.cache/model_cards/<run_key>.json` for each run and trigger zero-downtime server reload."""
    from qdlblocks.benchmarks.model_card import (
        build_model_card_from_manifest_entry,
        save_model_card_atomic,
    )

    cards_dir.mkdir(parents=True, exist_ok=True)
    wave_id = str((manifest or {}).get("wave", ""))
    wave_desc = str((manifest or {}).get("description", ""))
    plan_id = str((manifest or {}).get("plan_id", ""))

    for run in runs:
        key = str(run["key"])
        existing_path = cards_dir / f"{key}.json"
        existing_telemetry = None
        if existing_path.exists():
            try:
                old_card = json.loads(existing_path.read_text(encoding="utf-8"))
                existing_telemetry = old_card.get("telemetry")
            except Exception:
                existing_telemetry = None

        card = build_model_card_from_manifest_entry(
            run,
            wave_id=wave_id,
            wave_description=wave_desc,
            plan_id=plan_id,
        )
        if existing_telemetry:
            card["telemetry"] = existing_telemetry
        out_file = save_model_card_atomic(card, cards_dir)
        print(f"  [MODEL CARD] {key} -> {out_file}")

    reloaded = trigger_benchmark_server_reload(
        server_url=server_url,
        timeout=DEFAULT_SERVER_RELOAD_TIMEOUT_SEC,
    )
    if reloaded:
        print(f"  [HOT RELOAD] Notified permanent benchmark server at {server_url} (0s downtime).")
    else:
        print(f"  [HOT RELOAD] Benchmark server at {server_url} not reachable (cards saved to disk for next scan).")
    return 0


def _upload_chunked_file_to_session(
    session: str,
    local_path: Path,
    remote_path: str,
    expected_bytes: int,
    upload_timeout_sec: int = 900,
) -> bool:
    """Upload a large artifact (> 18 MiB) in resumable binary chunks and assemble atomically on Colab."""
    num_parts = (expected_bytes + PRE_UPLOAD_CHUNK_BYTES - 1) // PRE_UPLOAD_CHUNK_BYTES
    remote_parts_dir = f"/content/_pre_upload_parts/{local_path.name}"
    probe_parts_code = (
        "import json, os\n"
        f"pdir = {remote_parts_dir!r}\n"
        "os.makedirs(pdir, exist_ok=True)\n"
        "existing = {fn: os.path.getsize(os.path.join(pdir, fn)) for fn in os.listdir(pdir) if fn.endswith('.part')}\n"
        "print('PARTS_JSON:' + json.dumps(existing))\n"
    )
    rc_p, out_p, _ = run_colab_exec(session, probe_parts_code, timeout=45, retries=2)
    existing_parts: dict[str, int] = {}
    if rc_p == 0 and "PARTS_JSON:" in out_p:
        json_line = [ln for ln in out_p.splitlines() if "PARTS_JSON:" in ln][-1]
        existing_parts = json.loads(json_line.split("PARTS_JSON:", 1)[1])

    staging_dir = DEFAULT_CACHE_DIR / "_pre_upload_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    tmp_part_file = staging_dir / f"_{session}_{local_path.name}.part"
    t0 = time.time()
    print(
        f"  [PRE-UPLOAD CHUNKED] {local_path.name} ({expected_bytes / 1.0e6:.1f} MB) -> "
        f"{session}:{remote_path} in {num_parts} x {PRE_UPLOAD_CHUNK_BYTES // (1024 * 1024)} MiB parts ...",
        flush=True,
    )
    try:
        with local_path.open("rb") as src_f:
            for idx in range(num_parts):
                offset = idx * PRE_UPLOAD_CHUNK_BYTES
                part_len = min(PRE_UPLOAD_CHUNK_BYTES, expected_bytes - offset)
                part_name = f"part_{idx:04d}.part"
                if existing_parts.get(part_name) == part_len:
                    src_f.seek(offset + part_len)
                    continue
                src_f.seek(offset)
                chunk_bytes = src_f.read(part_len)
                if len(chunk_bytes) != part_len:
                    print(f"  [PRE-UPLOAD ERR] Short local read at part {idx}/{num_parts}", file=sys.stderr)
                    return False
                tmp_part_file.write_bytes(chunk_bytes)
                remote_part_path = f"{remote_parts_dir}/{part_name}"
                part_ok = False
                for attempt in range(1, PRE_UPLOAD_PART_RETRIES + 1):
                    proc = subprocess.run(
                        [str(COLAB_BIN), "upload", "-s", session, str(tmp_part_file), remote_part_path],
                        capture_output=True,
                        text=True,
                        timeout=min(upload_timeout_sec, 180),
                        check=False,
                    )
                    if proc.returncode == 0:
                        part_ok = True
                        break
                    print(
                        f"  [PRE-UPLOAD PART WARN] part {idx + 1}/{num_parts} attempt {attempt} "
                        f"rc={proc.returncode}: {proc.stderr.strip()[:120]}",
                        file=sys.stderr,
                    )
                    time.sleep(2.0 * attempt)
                if not part_ok:
                    return False
                if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == num_parts:
                    done_mb = (offset + part_len) / 1.0e6
                    elapsed = max(1.0e-3, time.time() - t0)
                    print(
                        f"    [PART {idx + 1:>3d}/{num_parts}] {done_mb:7.1f} / {expected_bytes / 1.0e6:.1f} MB "
                        f"({done_mb / elapsed:.1f} MB/s)",
                        flush=True,
                    )
    finally:
        tmp_part_file.unlink(missing_ok=True)

    assemble_code = (
        "import os, shutil\n"
        f"pdir = {remote_parts_dir!r}\n"
        f"rp = {remote_path!r}\n"
        f"num_parts = {num_parts}\n"
        f"expected = {expected_bytes}\n"
        "os.makedirs(os.path.dirname(rp) or '/content', exist_ok=True)\n"
        "tmp_rp = rp + '.assembling'\n"
        "with open(tmp_rp, 'wb') as out_f:\n"
        "    for idx in range(num_parts):\n"
        "        pf = os.path.join(pdir, f'part_{idx:04d}.part')\n"
        "        with open(pf, 'rb') as in_f:\n"
        "            shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)\n"
        "sz = os.path.getsize(tmp_rp)\n"
        "if sz == expected:\n"
        "    os.replace(tmp_rp, rp)\n"
        "    shutil.rmtree(pdir, ignore_errors=True)\n"
        "print(f'ASSEMBLED_SIZE:{sz}')\n"
    )
    rc_a, out_a, err_a = run_colab_exec(session, assemble_code, timeout=180, retries=2)
    dt = max(1.0e-3, time.time() - t0)
    if rc_a == 0 and f"ASSEMBLED_SIZE:{expected_bytes}" in out_a:
        mb_s = (expected_bytes / 1.0e6) / dt
        print(
            f"  [PRE-UPLOAD OK] {session}:{remote_path} "
            f"({expected_bytes / 1.0e6:.1f} MB assembled in {dt:.1f}s, {mb_s:.1f} MB/s)",
            flush=True,
        )
        return True
    print(
        f"  [PRE-UPLOAD ERR] Remote assembly failed on {session}: rc={rc_a} {out_a.strip()} | {err_a.strip()}",
        file=sys.stderr,
    )
    return False


def sync_run_pre_uploads(
    session: str,
    pre_uploads: list[dict[str, Any]],
    upload_timeout_sec: int = 900,
) -> bool:
    """Upload declarative `pre_upload` artifacts to `session`, skipping files whose byte size matches."""
    for item in pre_uploads:
        if not isinstance(item, dict) or not item.get("local") or not item.get("remote"):
            continue
        raw_local = Path(str(item["local"]))
        local_path = raw_local if raw_local.is_absolute() else (REPO_ROOT / raw_local)
        remote_path = str(item["remote"])
        if not local_path.exists():
            print(f"  [PRE-UPLOAD ERR] Missing local file: {local_path}", file=sys.stderr)
            return False
        expected_bytes = int(local_path.stat().st_size)
        prep_code = (
            "import os\n"
            f"rp = {remote_path!r}\n"
            "os.makedirs(os.path.dirname(rp) or '/content', exist_ok=True)\n"
            "sz = os.path.getsize(rp) if os.path.exists(rp) else -1\n"
            "print(f'REMOTE_SIZE:{sz}')\n"
        )
        rc, out, _ = run_colab_exec(session, prep_code, timeout=45, retries=2)
        if rc == 0 and f"REMOTE_SIZE:{expected_bytes}" in out:
            print(
                f"  [PRE-UPLOAD CACHED] {session}:{remote_path} "
                f"({expected_bytes / 1.0e6:.1f} MB already matches)"
            )
            continue

        if expected_bytes > PRE_UPLOAD_CHUNK_BYTES:
            if not _upload_chunked_file_to_session(
                session=session,
                local_path=local_path,
                remote_path=remote_path,
                expected_bytes=expected_bytes,
                upload_timeout_sec=upload_timeout_sec,
            ):
                return False
            continue

        uploaded_ok = False
        for attempt in range(1, 3):
            print(
                f"  [PRE-UPLOAD] Uploading {local_path.name} ({expected_bytes / 1.0e6:.1f} MB) "
                f"-> {session}:{remote_path} (attempt {attempt}/2) ...",
                flush=True,
            )
            t0 = time.time()
            proc = subprocess.run(
                [str(COLAB_BIN), "upload", "-s", session, str(local_path), remote_path],
                capture_output=True,
                text=True,
                timeout=upload_timeout_sec,
                check=False,
            )
            dt = max(1.0e-3, time.time() - t0)
            rc_v, out_v, _ = run_colab_exec(session, prep_code, timeout=45, retries=2)
            if proc.returncode == 0 and rc_v == 0 and f"REMOTE_SIZE:{expected_bytes}" in out_v:
                mb_s = (expected_bytes / 1.0e6) / dt
                print(
                    f"  [PRE-UPLOAD OK] {session}:{remote_path} "
                    f"({expected_bytes / 1.0e6:.1f} MB in {dt:.1f}s, {mb_s:.1f} MB/s)",
                    flush=True,
                )
                uploaded_ok = True
                break
            print(
                f"  [PRE-UPLOAD WARN] {session} attempt {attempt} rc={proc.returncode}: "
                f"{proc.stdout.strip()} | {proc.stderr.strip()}",
                file=sys.stderr,
            )
            time.sleep(3.0 * attempt)
        if not uploaded_ok:
            return False
    return True


def cmd_launch(
    runs: list[dict[str, Any]],
    push_code: bool = True,
    force: bool = False,
    verify_wait_sec: float = 8.0,
    manifest: dict[str, Any] | None = None,
) -> int:
    """Register model cards, ensure sessions exist, push code bundle (optional), launch detached runs, and verify live PIDs."""
    cmd_register_cards(runs, manifest=manifest)
    if not cmd_ensure_sessions(runs):
        print("[launch] Aborting launch because one or more sessions could not be provisioned.", file=sys.stderr)
        return 1
    if push_code:
        if not cmd_push_code(runs, ensure_sessions=False):
            print("[launch] Aborting launch because code sync failed on one or more sessions.", file=sys.stderr)
            return 1

    for run in runs:
        session = run["session"]
        key = run["key"]
        pre_uploads = run.get("pre_upload") or []
        if pre_uploads and not sync_run_pre_uploads(session, pre_uploads):
            print(f"[launch] Aborting {key} on {session} because pre_upload failed.", file=sys.stderr)
            return 1
        cli_args = run["cli_args"]
        script_rel = run.get("script", "examples/11_fineweb_100m_multiepoch_gpu_tpu.py")
        script_base = Path(script_rel).name
        pgrep_pat = f"[{script_base[0]}]{script_base[1:]}"
        remote_log = run.get("remote_log", f"/content/{key}.log")
        remote_json = run.get("remote_json", f"/content/{key}_results.json")

        full_train_cmd = (
            f"PYTHONPATH=/content/src /usr/bin/python3 -u /content/{script_rel} "
            f"{cli_args} --out-json {remote_json} > {remote_log} 2>&1"
        )

        launch_script = f"""
import os, subprocess, sys
existing = subprocess.getoutput("pgrep -f '{pgrep_pat}'").split()
if existing and not {force!r}:
    print("ALREADY_RUNNING:" + ",".join(existing))
    sys.exit(0)
if existing and {force!r}:
    subprocess.run(["pkill", "-9", "-f", "{pgrep_pat}"], check=False)

pid = os.getpid()
detached_cmd = f"sleep 1 && kill -9 {{pid}} && sleep 2 && {full_train_cmd}"
subprocess.Popen(["bash", "-c", detached_cmd], start_new_session=True)
print("LAUNCH_DISPATCHED")
"""
        print(f"[launch] Dispatching {key} on session {session} ...")
        rc, out, err = run_colab_exec(session, launch_script, timeout=45, retries=2)
        if "ALREADY_RUNNING:" in out:
            print(f"  [SKIP] {session} ({key}) already has running PID(s): {out.strip()} (use --force to restart)")
        elif rc == 0 or "LAUNCH_DISPATCHED" in out or "Websocket closed" in err or "EOF" in err:
            # Note: killing the IPython kernel PID intentionally closes the current execution channel after LAUNCH_DISPATCHED
            print(f"  [DISPATCHED] {session} -> {remote_log}")
        else:
            print(f"  [WARN] {session} returned rc={rc}: {out.strip()} | {err.strip()}")

    trigger_benchmark_server_reload(timeout=DEFAULT_SERVER_RELOAD_TIMEOUT_SEC)
    if verify_wait_sec > 0:
        print(f"\n[launch] Waiting {verify_wait_sec:.1f}s before verifying running PIDs across fleet...")
        time.sleep(verify_wait_sec)
        cmd_status(runs)
    return 0


def cmd_harvest(runs: list[dict[str, Any]], out_dir: Path = DEFAULT_CACHE_DIR) -> int:
    """Download `.log` and `_results.json` from each session into `out_dir` and print a summary table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    import re

    eval_re = re.compile(
        r"Val CE:\s*([0-9.]+)\s*\|\s*Val PPL:\s*([0-9.]+).*?\|\s*([0-9,]+)\s*tok/s"
    )
    ema_eval_re = re.compile(
        r"EMA CE:\s*([0-9.]+)\s*\(raw\s*([0-9.]+)\)"
    )
    summary_rows: list[dict[str, Any]] = []
    for run in runs:
        session = run["session"]
        key = run["key"]
        remote_log = run.get("remote_log", f"/content/{key}.log")
        remote_json = run.get("remote_json", f"/content/{key}_results.json")
        std_log = f"/content/.cache/live_logs/{key}.log"
        std_json = f"/content/.cache/live_logs/{key}_results.json"
        local_log = out_dir / f"{key}.log"
        local_stdout_log = out_dir / f"{key}.stdout.log"
        local_json = out_dir / f"{key}_results.json"

        extra_pairs: list[tuple[str, str]] = []
        for item in run.get("extra_harvest", []) or []:
            if isinstance(item, dict) and item.get("remote") and item.get("local"):
                extra_pairs.append((str(item["remote"]), str(item["local"])))
        if "w84" in key.lower() or "wave84" in key.lower():
            default_w84_extras = [
                ("/content/.cache/wave84_quantum_denoiser_speedrun_summary.json", f".cache/{key}_summary.json"),
                ("/content/.cache/wave84_2l_diffusion_ablation_screen.json", ".cache/wave84_2l_diffusion_ablation_screen.json"),
                ("/content/.cache/wave84_4l_diffusion_ablation_screen.json", ".cache/wave84_4l_diffusion_ablation_screen.json"),
                ("/content/.cache/wave84_8l_diffusion_ablation_screen.json", ".cache/wave84_8l_diffusion_ablation_screen.json"),
            ]
            seen_rem = {r_p for r_p, _ in extra_pairs}
            seen_loc = {l_p for _, l_p in extra_pairs}
            for r_p, l_p in default_w84_extras:
                if r_p not in seen_rem and l_p not in seen_loc:
                    extra_pairs.append((r_p, l_p))

        remote_extra_list = [r_p for r_p, _ in extra_pairs]
        harvest_script = f"""
import base64, json, os
res = {{"log_b64": None, "stdout_b64": None, "json_b64": None, "extras": {{}}}}
chosen_log = {std_log!r} if (os.path.exists({std_log!r}) and os.path.getsize({std_log!r}) > 0) else {remote_log!r}
chosen_json = {remote_json!r} if (os.path.exists({remote_json!r}) and os.path.getsize({remote_json!r}) > 0) else {std_json!r}
if os.path.exists(chosen_log):
    with open(chosen_log, "rb") as f:
        res["log_b64"] = base64.b64encode(f.read()).decode("ascii")
if chosen_log != {remote_log!r} and os.path.exists({remote_log!r}) and os.path.getsize({remote_log!r}) > 0:
    with open({remote_log!r}, "rb") as f:
        res["stdout_b64"] = base64.b64encode(f.read()).decode("ascii")
if os.path.exists(chosen_json):
    with open(chosen_json, "rb") as f:
        res["json_b64"] = base64.b64encode(f.read()).decode("ascii")
for ep in {remote_extra_list!r}:
    if os.path.exists(ep) and os.path.getsize(ep) > 0:
        with open(ep, "rb") as f:
            res["extras"][ep] = base64.b64encode(f.read()).decode("ascii")
print("HARVEST_PAYLOAD:" + json.dumps(res))
"""
        rc, out, _ = run_colab_exec(session, harvest_script, timeout=90, retries=2)
        if rc == 0 and "HARVEST_PAYLOAD:" in out:
            payload_line = [ln for ln in out.splitlines() if "HARVEST_PAYLOAD:" in ln][-1]
            data = json.loads(payload_line.split("HARVEST_PAYLOAD:", 1)[1])
            if data.get("log_b64"):
                local_log.write_bytes(base64.b64decode(data["log_b64"]))
            if data.get("stdout_b64"):
                local_stdout_log.write_bytes(base64.b64decode(data["stdout_b64"]))
            if data.get("json_b64"):
                local_json.write_bytes(base64.b64decode(data["json_b64"]))
            extras_map = data.get("extras") or {}
            for r_p, l_p in extra_pairs:
                if extras_map.get(r_p):
                    dst = Path(l_p) if Path(l_p).is_absolute() else (REPO_ROOT / l_p)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(base64.b64decode(extras_map[r_p]))

        best_ce: float | None = None
        best_ppl: float | None = None
        best_tps: float | None = None
        status_str = f"ERR(rc={rc})"

        if local_json.exists():
            res_raw = json.loads(local_json.read_text(encoding="utf-8"))
            if isinstance(res_raw, list) and res_raw:
                res_obj = min(res_raw, key=lambda r: float(r.get("val_ce", r.get("best_val_loss", 999.0))))
            elif isinstance(res_raw, dict):
                res_obj = res_raw
            else:
                res_obj = {}
            best_ce = (
                res_obj.get("best_val_ce")
                or res_obj.get("val_ce")
                or res_obj.get("best_val_loss")
                or res_obj.get("final_val_loss")
                or res_obj.get("final_ema_val_ce")
            )
            best_ppl = res_obj.get("best_val_ppl") or res_obj.get("val_ppl") or res_obj.get("final_val_ppl")
            best_tps = (
                res_obj.get("avg_tok_per_s")
                or res_obj.get("tok_per_s")
                or res_obj.get("mean_tokens_per_sec")
                or res_obj.get("tokens_per_sec")
                or res_obj.get("mean_tok_per_s")
            )
            is_done = bool(res_obj["completed"]) if "completed" in res_obj else True
            status_str = "COMPLETED" if is_done else f"RUNNING(step={res_obj.get('current_step', '?')})"
        elif local_log.exists():
            log_text = local_log.read_text(encoding="utf-8", errors="replace")
            for ln in log_text.splitlines():
                m = eval_re.search(ln)
                if m:
                    ce_v = float(m.group(1))
                    ppl_v = float(m.group(2))
                    tps_v = float(m.group(3).replace(",", ""))
                    if best_ce is None or ce_v <= best_ce:
                        best_ce, best_ppl, best_tps = ce_v, ppl_v, tps_v
                else:
                    m2 = ema_eval_re.search(ln)
                    if m2:
                        ce_v = float(m2.group(1))
                        if best_ce is None or ce_v <= best_ce:
                            best_ce = ce_v
            status_str = "COMPLETED" if "COMPLETED" in log_text else "IN_PROGRESS"

        summary_rows.append(
            {
                "key": key,
                "session": session,
                "status": status_str,
                "best_val_ce": best_ce,
                "best_val_ppl": best_ppl,
                "tok_per_s": best_tps,
            }
        )

    trigger_benchmark_server_reload(timeout=2.0)
    print(f"\nHarvested {len(summary_rows)} run(s) into {out_dir}:")
    print(f"{'Run Key':<38} | {'Session':<14} | {'Status':<12} | {'Best Val CE':<12} | {'Val PPL':<9} | {'Tok/s'}")
    print("-" * 105)
    for row in summary_rows:
        ce_str = f"{row['best_val_ce']:.4f}" if isinstance(row["best_val_ce"], (int, float)) else "-"
        ppl_str = f"{row['best_val_ppl']:.2f}" if isinstance(row["best_val_ppl"], (int, float)) else "-"
        tps_str = f"{row['tok_per_s']:,.0f}" if isinstance(row["tok_per_s"], (int, float)) else "-"
        print(f"{row['key']:<38} | {row['session']:<14} | {row['status']:<12} | {ce_str:<12} | {ppl_str:<9} | {tps_str}")
    return 0


def cmd_kill(runs: list[dict[str, Any]]) -> int:
    """Kill running training processes on the target sessions."""
    for run in runs:
        session = run["session"]
        script_rel = run.get("script", "examples/11_fineweb_100m_multiepoch_gpu_tpu.py")
        script_base = Path(script_rel).name
        pgrep_pat = f"[{script_base[0]}]{script_base[1:]}"
        rc, out, _ = run_colab_exec(
            session,
            f'import subprocess; subprocess.run(["pkill", "-9", "-f", "{pgrep_pat}"], check=False); print("KILLED")',
            timeout=30,
        )
        print(f"[kill] {session} ({script_base}): rc={rc} {out.strip()}")
    return 0


def cmd_compare(
    waves_str: str = "w6,w7,w8,w9",
    log_dir: Path = DEFAULT_CACHE_DIR,
    optimizer_filter: str | None = None,
    cards_dir: Path = DEFAULT_MODEL_CARDS_DIR,
) -> int:
    """Print an aligned 50M-token trajectory comparison table across waves from `.cache/live_logs/`."""
    import re

    prefixes = [w.strip().lower() for w in waves_str.split(",") if w.strip()]
    opt_filter_norm = optimizer_filter.strip().lower() if optimizer_filter else None
    eval_re = re.compile(
        r"\[\s*Epoch\s+[0-9.]+\s*\|\s*Step\s+([0-9]+)\s*\|\s*([0-9.]+)M\s*tok.*?Val CE:\s*([0-9.]+)\s*\|\s*Val PPL:\s*([0-9.]+).*?IsoErr:\s*([0-9.]+).*?\|\s*([0-9,]+)\s*tok/s"
    )
    milestones = [0, 50, 100, 150, 200, 300, 450, 600, 750, 900]
    rows: list[tuple[str, dict[int, float], float | None, float | None, float | None]] = []

    if log_dir.exists():
        for log_file in sorted(log_dir.glob("*.log")):
            stem = log_file.stem
            if prefixes and not any(stem.lower().startswith(p) for p in prefixes):
                continue
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
            if opt_filter_norm:
                card_file = cards_dir / f"{stem}.json"
                card_opt = ""
                if card_file.exists():
                    try:
                        cdata = json.loads(card_file.read_text(encoding="utf-8"))
                        card_opt = str(cdata.get("optimization", {}).get("optimizer_mode", "")).lower()
                    except Exception:
                        card_opt = ""
                if opt_filter_norm not in card_opt and opt_filter_norm not in stem.lower() and opt_filter_norm not in log_text.lower():
                    continue
            pts: dict[int, float] = {}
            best_ce: float | None = None
            last_iso: float | None = None
            last_tps: float | None = None
            for ln in log_text.splitlines():
                m = eval_re.search(ln)
                if m:
                    tok_m = float(m.group(2))
                    ce_v = float(m.group(3))
                    iso_v = float(m.group(5))
                    tps_v = float(m.group(6).replace(",", ""))
                    nearest_m = min(milestones, key=lambda target: abs(tok_m - target))
                    if abs(tok_m - nearest_m) <= 15.0:
                        pts[nearest_m] = ce_v
                    if best_ce is None or ce_v < best_ce:
                        best_ce = ce_v
                    last_iso = iso_v
                    if tps_v > 0:
                        last_tps = tps_v
            if pts or best_ce is not None:
                rows.append((stem, pts, best_ce, last_iso, last_tps))

    hdr_ms = " | ".join(f"{m:>5}M" for m in (0, 50, 100, 200, 450, 900))
    print(f"{'Run Key':<42} | {hdr_ms} | {'Best CE':>7} | {'IsoErr':>6} | {'Tok/s':>8}")
    print("-" * 120)
    for stem, pts, best_ce, last_iso, last_tps in rows:
        ms_str = " | ".join(f"{pts[m]:6.4f}" if m in pts else f"{'-':>6}" for m in (0, 50, 100, 200, 450, 900))
        b_str = f"{best_ce:7.4f}" if best_ce is not None else f"{'-':>7}"
        i_str = f"{last_iso:6.2f}" if last_iso is not None else f"{'-':>6}"
        t_str = f"{last_tps:8,.0f}" if last_tps is not None else f"{'-':>8}"
        print(f"{stem[:42]:<42} | {ms_str} | {b_str} | {i_str} | {t_str}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Declarative Colab GPU/TPU Fleet Manager for QuantumDLBlocks.")
    parser.add_argument(
        "--compare-waves",
        type=str,
        default=None,
        help="Optional comma-separated wave prefixes (e.g. 'w6,w7,w8,w9') to print aligned trajectory table from .cache/live_logs/.",
    )
    parser.add_argument(
        "--optimizer-filter",
        type=str,
        default=None,
        help="Optional optimizer mode filter (e.g. 'muon_adamw', 'pure_adamw', 'sgd_nesterov') when comparing runs.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=False)

    for name in ("status", "push-code", "launch", "harvest", "kill", "register-cards"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", type=Path, required=True, help="Path to wave manifest JSON file.")
        p.add_argument("--only", type=str, default=None, help="Comma-separated run keys to filter.")
        p.add_argument("--sessions", type=str, default=None, help="Comma-separated session names to filter.")
        if name == "launch":
            p.add_argument("--no-push-code", action="store_true", help="Skip pushing the code bundle before launching.")
            p.add_argument("--force", action="store_true", help="Kill any existing training process on the session before launching.")
            p.add_argument("--verify-wait-sec", type=float, default=8.0, help="Seconds to wait before checking live PIDs.")
        if name == "harvest":
            p.add_argument("--out-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local directory for harvested logs/JSON.")
        if name == "register-cards":
            p.add_argument("--cards-dir", type=Path, default=DEFAULT_MODEL_CARDS_DIR, help="Directory for Model Card JSON files.")
            p.add_argument("--server-url", type=str, default=DEFAULT_SERVER_RELOAD_URL, help="Reload endpoint of benchmarking server.")

    p_cmp = sub.add_parser("compare", help="Compare aligned trajectories across waves from .cache/live_logs/.")
    p_cmp.add_argument("--waves", "--compare-waves", dest="waves", type=str, default="w6,w7,w8,w9", help="Comma-separated wave prefixes.")
    p_cmp.add_argument("--log-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Directory containing synced .log files.")
    p_cmp.add_argument("--optimizer-filter", type=str, default=None, help="Filter runs by optimizer mode (e.g. muon_adamw, pure_adamw).")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.compare_waves:
        return cmd_compare(args.compare_waves, optimizer_filter=args.optimizer_filter)
    if args.subcommand == "compare":
        return cmd_compare(args.waves, log_dir=args.log_dir, optimizer_filter=args.optimizer_filter)
    if not args.subcommand:
        parser.print_help()
        return 1

    manifest = load_manifest(args.manifest)
    runs = filter_runs(manifest, only_keys=args.only, only_sessions=args.sessions)
    if not runs:
        print("No matching runs found in manifest after filtering.", file=sys.stderr)
        return 1

    if args.subcommand == "status":
        return cmd_status(runs)
    if args.subcommand == "push-code":
        return 0 if cmd_push_code(runs) else 1
    if args.subcommand == "register-cards":
        return cmd_register_cards(runs, manifest=manifest, cards_dir=args.cards_dir, server_url=args.server_url)
    if args.subcommand == "launch":
        return cmd_launch(
            runs,
            push_code=not args.no_push_code,
            force=args.force,
            verify_wait_sec=args.verify_wait_sec,
            manifest=manifest,
        )
    if args.subcommand == "harvest":
        return cmd_harvest(runs, out_dir=args.out_dir)
    if args.subcommand == "kill":
        return cmd_kill(runs)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

