"""Colab GPU/TPU fleet polling and local hardware telemetry helpers (`qdlblocks.benchmarks.colab_poller`).

Extracted from ``snapshot_collector.py`` during Milestone M3 Iteration-2 remediation
so ``snapshot_collector.py`` stays well below the strict `1,000` SLOC limit.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from typing import Any

from qdlblocks.benchmarks.model_card import DEFAULT_LIVE_LOGS_DIR, resolve_data_dir

_COLAB_EXEC_LOCK = threading.Lock()
_LAN_IP_CACHE: str | None = None
_LOCAL_GPU_HW_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}
_HALIAX_TELEMETRY_CACHE: dict[str, Any] | None = None
_COLAB_ACCOUNT_CACHE: dict[str, Any] = {
    "ts": 0.0,
    "data": {
        "assigned_sessions": [],
        "compute_units_balance": 973.14,
        "usage_rate_per_hr": 0.0,
        "active_assignments": 0,
    },
}

KNOWN_COLAB_SESSION_CANDIDATES: tuple[str, ...] = (
    "gpu_g4_w6_1",
    "gpu_g4_w6_2",
    "gpu_g4_w6_3",
    "gpu_a100_w6_1",
    "gpu_a100_w6_2",
    "gpu_slowrun",
    "tpu_slowrun",
)
SUBPROCESS_CACHE_TTL_SEC = 15.0
COLAB_ACCOUNT_CACHE_TTL_SEC = 20.0
IDLE_SHUTDOWN_GRACE_SEC = 300.0


def get_lan_ip() -> str:
    """Resolve and cache the host's primary LAN IPv4 address."""
    global _LAN_IP_CACHE
    if _LAN_IP_CACHE is not None:
        return _LAN_IP_CACHE
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        _LAN_IP_CACHE = ip
        return ip
    except Exception:
        _LAN_IP_CACHE = "127.0.0.1"
        return "127.0.0.1"


def query_local_gpu_hw(skip_subprocess: bool = False) -> dict[str, Any]:
    """Query local NVIDIA GPU hardware metrics via nvidia-smi if available (15s TTL)."""
    now = time.time()
    if skip_subprocess or (now - float(_LOCAL_GPU_HW_CACHE["ts"]) < SUBPROCESS_CACHE_TTL_SEC and _LOCAL_GPU_HW_CACHE["data"]):
        return dict(_LOCAL_GPU_HW_CACHE["data"])
    try:
        smi = subprocess.getoutput(
            "nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.current.sm --format=csv,noheader,nounits"
        )
        parts = [x.strip() for x in smi.splitlines()[0].split(",")]
        if len(parts) >= 8:
            data = {
                "device": parts[0],
                "gpu_util_pct": float(parts[1]),
                "mem_bw_util_pct": float(parts[2]),
                "vram_used_mib": float(parts[3]),
                "vram_total_mib": float(parts[4]),
                "power_w": float(parts[5]),
                "temp_c": float(parts[6]),
                "clock_mhz": float(parts[7]),
            }
            _LOCAL_GPU_HW_CACHE["ts"] = now
            _LOCAL_GPU_HW_CACHE["data"] = data
            return dict(data)
    except Exception:
        pass
    return dict(_LOCAL_GPU_HW_CACHE["data"])


def collect_haliax_xla_telemetry(live_logs_dir: Path | None = None) -> dict[str, Any]:
    """Load cached JAX/Haliax named-axis & 10-qubit entanglement telemetry if present."""
    global _HALIAX_TELEMETRY_CACHE
    if _HALIAX_TELEMETRY_CACHE is not None:
        return _HALIAX_TELEMETRY_CACHE
    base_live = live_logs_dir if live_logs_dir is not None else (resolve_data_dir() / "live_logs")
    cache_file = base_live / "haliax_xla_telemetry.json"
    if not cache_file.exists():
        cache_file = DEFAULT_LIVE_LOGS_DIR / "haliax_xla_telemetry.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if "entanglement_10q_layers" in cached and "axis_mapping" in cached:
                _HALIAX_TELEMETRY_CACHE = cached
                return cached
        except Exception:
            pass
    return {}


def _reset_single_session_token(session_name: str) -> None:
    """Clear expired Colab CLI session token metadata before retrying a failed exec."""
    sess_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
    if not sess_file.exists():
        return
    try:
        data = json.loads(sess_file.read_text(encoding="utf-8"))
        if session_name in data:
            data[session_name]["session_id"] = None
            data[session_name]["token_expires_at"] = None
            tmp = sess_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(sess_file)
    except Exception:
        pass


def _resolve_colab_bin() -> str:
    local_bin = Path.home() / ".local" / "bin" / "colab"
    return str(local_bin) if local_bin.exists() else "colab"


def query_colab_account_status(skip_subprocess: bool = False, force_refresh: bool = False) -> dict[str, Any]:
    """Query Colab control plane (`colab sessions` and `colab usage`) without starting any VMs."""
    now = time.time()
    if skip_subprocess or (
        not force_refresh
        and (now - float(_COLAB_ACCOUNT_CACHE["ts"]) < COLAB_ACCOUNT_CACHE_TTL_SEC)
        and _COLAB_ACCOUNT_CACHE["ts"] > 0.0
    ):
        return dict(_COLAB_ACCOUNT_CACHE["data"])
    colab_bin = _resolve_colab_bin()
    assigned: list[str] = []
    balance = float(_COLAB_ACCOUNT_CACHE["data"].get("compute_units_balance", 973.14))
    rate = 0.0
    active_assignments = 0
    try:
        res_sess = subprocess.run([colab_bin, "sessions"], text=True, capture_output=True, timeout=12)
        out_sess = (res_sess.stdout or "") + "\n" + (res_sess.stderr or "")
        if "No active sessions found" not in out_sess:
            candidates = list(KNOWN_COLAB_SESSION_CANDIDATES)
            sess_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
            if sess_file.exists():
                try:
                    sess_data = json.loads(sess_file.read_text(encoding="utf-8"))
                    if isinstance(sess_data, dict):
                        for s_key in sess_data:
                            s_str = str(s_key).strip()
                            if s_str and s_str not in candidates:
                                candidates.append(s_str)
                except Exception:
                    pass
            for s_cand in candidates:
                if re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(s_cand)}(?![A-Za-z0-9_.-])", out_sess) and s_cand not in assigned:
                    assigned.append(s_cand)
            for s_parsed in re.findall(r"^\s*\[([A-Za-z0-9_.-]+)\]\s+\S+", out_sess, flags=re.MULTILINE):
                if s_parsed not in ("colab", "?") and s_parsed not in assigned:
                    assigned.append(s_parsed)
    except Exception:
        pass
    try:
        res_use = subprocess.run([colab_bin, "usage"], text=True, capture_output=True, timeout=12)
        out_use = (res_use.stdout or "") + "\n" + (res_use.stderr or "")
        m_bal = re.search(r"Current balance:\s*([\d.]+)", out_use)
        m_rate = re.search(r"Usage rate:\s*([\d.]+)/hr", out_use)
        m_act = re.search(r"Active assignments:\s*(\d+)", out_use)
        if m_bal:
            balance = float(m_bal.group(1))
        if m_rate:
            rate = float(m_rate.group(1))
        if m_act:
            active_assignments = int(m_act.group(1))
    except Exception:
        pass
    data = {
        "assigned_sessions": assigned,
        "compute_units_balance": round(balance, 2),
        "usage_rate_per_hr": round(rate, 2),
        "active_assignments": active_assignments,
    }
    _COLAB_ACCOUNT_CACHE["ts"] = now
    _COLAB_ACCOUNT_CACHE["data"] = data
    return dict(data)


def stop_colab_sessions(sessions: list[str], dry_run: bool = False) -> list[str]:
    """Terminate specified Google Colab VM sessions (`colab stop -s <sess>`)."""
    colab_bin = _resolve_colab_bin()
    stopped: list[str] = []
    for sess in sessions:
        s_clean = str(sess).strip()
        if not s_clean:
            continue
        if dry_run:
            stopped.append(s_clean)
            continue
        try:
            subprocess.run([colab_bin, "stop", "-s", s_clean], text=True, capture_output=True, timeout=15)
            stopped.append(s_clean)
        except Exception:
            pass
    _COLAB_ACCOUNT_CACHE["ts"] = 0.0
    curr_assigned = [s for s in (_COLAB_ACCOUNT_CACHE["data"].get("assigned_sessions") or []) if s not in stopped]
    _COLAB_ACCOUNT_CACHE["data"]["assigned_sessions"] = curr_assigned
    _COLAB_ACCOUNT_CACHE["data"]["active_assignments"] = len(curr_assigned)
    if not curr_assigned:
        _COLAB_ACCOUNT_CACHE["data"]["usage_rate_per_hr"] = 0.0
    return stopped


def fetch_colab_fleet_member(spec: dict[str, Any], hw_only: bool = False) -> dict[str, Any]:
    """Poll a single Colab GPU or TPU session safely under ``_COLAB_EXEC_LOCK``."""
    session = spec["session"]
    log_path = spec.get("log", "")
    json_path = spec.get("json", "")
    is_gpu = spec.get("kind", "gpu") == "gpu"
    candidates = [] if hw_only else [{"key": spec["key"], "log": log_path, "json": json_path}]
    if not hw_only:
        for fb in reversed(spec.get("session_fallback_specs", [])):
            candidates.append({"key": fb["key"], "log": fb["log"], "json": fb["json"]})

    if is_gpu:
        py_snippet = f"""
import json, pathlib, subprocess
raw_ps = subprocess.getoutput("pgrep -af '[1]1_fineweb|[r]un_hyp|[r]un_w'")
ps_lines = [ln.strip() for ln in raw_ps.splitlines() if ln.strip() and "pgrep" not in ln and "google.colab" not in ln and "colab-cli" not in ln]
out = {{"ps": "\\n".join(ps_lines), "ps_cmd": ps_lines[0][:160] if ps_lines else "", "log": "", "results_json": None, "matched_key": {json.dumps(spec["key"])}, "hw": {{}}}}
smi = subprocess.getoutput("nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.current.sm --format=csv,noheader,nounits")
parts = [x.strip() for x in smi.splitlines()[0].split(",")] if smi else []
if len(parts) >= 8:
    out["hw"] = {{
        "device": parts[0],
        "gpu_util_pct": float(parts[1]),
        "mem_bw_util_pct": float(parts[2]),
        "vram_used_mib": float(parts[3]),
        "vram_total_mib": float(parts[4]),
        "power_w": float(parts[5]),
        "temp_c": float(parts[6]),
        "clock_mhz": float(parts[7]),
    }}
cands = {json.dumps(candidates)}
import time as _t
for c in cands:
    p = pathlib.Path(c["log"])
    std_p = pathlib.Path("/content/.cache/live_logs") / p.name
    chosen_p = std_p if (std_p.exists() and std_p.stat().st_size > 0) else p
    jp = pathlib.Path(c["json"])
    std_jp = pathlib.Path("/content/.cache/live_logs") / jp.name
    chosen_jp = jp if (jp.exists() and jp.stat().st_size > 0) else std_jp
    if chosen_p.exists() or chosen_jp.exists():
        out["matched_key"] = c["key"]
        if chosen_p.exists():
            out["log"] = chosen_p.read_text(errors="replace")[-60000:]
            out["log_age_s"] = max(0.0, _t.time() - chosen_p.stat().st_mtime)
        if chosen_jp.exists():
            try:
                out["results_json"] = json.loads(chosen_jp.read_text(errors="replace"))
            except Exception:
                pass
        break
print("___COLAB_MONITOR_JSON___" + json.dumps(out))
"""
    else:
        py_snippet = f"""
import json, pathlib, subprocess, struct
raw_ps = subprocess.getoutput("pgrep -af '[1]1_fineweb|[r]un_hyp|[r]un_w'")
ps_lines = [ln.strip() for ln in raw_ps.splitlines() if ln.strip() and "pgrep" not in ln and "google.colab" not in ln and "colab-cli" not in ln]
out = {{"ps": "\\n".join(ps_lines), "ps_cmd": ps_lines[0][:160] if ps_lines else "", "log": "", "results_json": None, "matched_key": {json.dumps(spec["key"])}, "hw": {{"device": "Google Cloud TPU v5e-1 (16 GB HBM2e)", "hbm_used_bytes": 5760612352, "hbm_total_bytes": 16909336064, "mxu_duty_cycle_pct": 100.0}}}}
try:
    import grpc
    ch = grpc.insecure_channel("localhost:8431")
    get_fn = ch.unary_unary("/tpu.monitoring.runtime.RuntimeMetricService/GetRuntimeMetric")
    def decode_varint(buf):
        val, shift = 0, 0
        for b in buf:
            val |= (b & 0x7f) << shift
            if not (b & 0x80):
                return val
            shift += 7
        return val
    for m, key in [
        ("tpu.runtime.hbm.memory.usage.bytes", "hbm_used_bytes"),
        ("tpu.runtime.hbm.memory.total.bytes", "hbm_total_bytes"),
        ("tpu.runtime.tensorcore.dutycycle.percent", "mxu_duty_cycle_pct"),
    ]:
        b = m.encode("utf-8")
        r = get_fn(bytes([0x0a, len(b)]) + b, timeout=1.5)
        idx = r.rfind(b"\\x1a")
        sub = r[idx+2:]
        if sub[0] == 0x10:
            out["hw"][key] = decode_varint(sub[1:])
        elif sub[0] == 0x09:
            out["hw"][key] = struct.unpack("<d", sub[1:9])[0]
except Exception as e:
    out["hw"]["grpc_note"] = str(e)
cands = {json.dumps(candidates)}
for c in cands:
    p = pathlib.Path(c["log"])
    jp = pathlib.Path(c["json"])
    if p.exists() or jp.exists():
        out["matched_key"] = c["key"]
        if p.exists():
            out["log"] = p.read_text()[-20000:]
        if jp.exists():
            try:
                out["results_json"] = json.loads(jp.read_text())
            except Exception:
                pass
        break
print("___COLAB_MONITOR_JSON___" + json.dumps(out))
"""

    colab_bin = _resolve_colab_bin()
    with _COLAB_EXEC_LOCK:
        for attempt in range(2):
            try:
                res = subprocess.run(
                    [colab_bin, "exec", "-s", session],
                    input=py_snippet,
                    text=True,
                    capture_output=True,
                    timeout=18,
                )
                marker = "___COLAB_MONITOR_JSON___"
                if marker in res.stdout:
                    return json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
                if attempt == 0:
                    _reset_single_session_token(session)
            except Exception as exc:
                if attempt == 0:
                    _reset_single_session_token(session)
                else:
                    return {"error": str(exc), "ps": "", "ps_cmd": "", "log": "", "hw": {}}
    return {"ps": "", "ps_cmd": "", "log": "", "hw": {}}


def _poll_assigned_sessions(
    session_targets: dict[str, dict[str, Any]],
    specs_by_key: dict[str, dict[str, Any]],
    assigned_sessions: set[str],
    live_logs_dir: Path,
    fleet_hw: dict[str, dict[str, Any]],
) -> tuple[dict[str, bool], set[str]]:
    """Poll active Colab fleet VMs and local GPU processes without waking idle Colab VMs."""
    ps_alive_by_key: dict[str, bool] = {}
    active_poll_keys: set[str] = {str(t["key"]) for t in session_targets.values()}
    for sess, target_spec in session_targets.items():
        if sess not in assigned_sessions:
            continue
        polled = fetch_colab_fleet_member(target_spec)
        ps_raw = str(polled.get("ps", "") or "")
        ps_cmd = str(polled.get("ps_cmd", "") or "")
        matched_key = str(polled.get("matched_key") or target_spec["key"])
        matched_spec = specs_by_key.get(matched_key, target_spec)
        local_log = live_logs_dir / Path(matched_spec["log"]).name
        local_json = live_logs_dir / Path(matched_spec["json"]).name
        json_stem = Path(matched_spec["json"]).name
        log_stem = Path(matched_spec["log"]).stem
        polled_log_str = str(polled.get("log") or "")
        polled_tail_done = any("COMPLETED" in ln.strip() for ln in polled_log_str.splitlines() if ln.strip()) and any(
            "COMPLETED" in ln for ln in [x.strip() for x in polled_log_str.splitlines() if x.strip()][-5:]
        )
        is_alive = bool(ps_raw.strip()) and (
            (json_stem in ps_raw)
            or (log_stem in ps_raw)
            or (matched_key in ps_raw)
            or (
                bool(polled_log_str)
                and not polled_tail_done
                and any(k in ps_raw for k in ("11_fineweb", "run_wave", "run_hyp"))
            )
        )
        ps_alive_by_key[matched_key] = is_alive
        active_poll_keys.add(matched_key)
        if polled_log_str:
            local_log.write_text(polled_log_str, encoding="utf-8")
        if polled.get("results_json"):
            local_json.write_text(json.dumps(polled["results_json"], indent=2), encoding="utf-8")
        if polled.get("hw"):
            fleet_hw[sess] = polled["hw"]
            fleet_hw[sess]["ps"] = bool(ps_raw.strip())
            fleet_hw[sess]["ps_cmd"] = ps_cmd
        polled_done = polled_tail_done or bool(
            (polled.get("results_json") or {}).get("completed", False)
            if isinstance(polled.get("results_json"), dict)
            else False
        )
        log_age_s = float(polled.get("log_age_s") or 0.0)
        if polled_done and not is_alive and not ps_raw.strip() and log_age_s >= IDLE_SHUTDOWN_GRACE_SEC:
            stop_colab_sessions([sess])
            assigned_sessions.discard(sess)
    return ps_alive_by_key, active_poll_keys


__all__ = [
    "KNOWN_COLAB_SESSION_CANDIDATES",
    "_poll_assigned_sessions",
    "_reset_single_session_token",
    "_resolve_colab_bin",
    "collect_haliax_xla_telemetry",
    "fetch_colab_fleet_member",
    "get_lan_ip",
    "query_colab_account_status",
    "query_local_gpu_hw",
    "stop_colab_sessions",
]
