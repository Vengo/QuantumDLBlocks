#!/usr/bin/env python3
"""Declarative Colab TPU Provisioner with Automatic `V6E1 -> V5E1` Fallback.

When to Use This Script:
- Provision one or more named Colab TPU sessions preferring `V6E1` (`trillium`, ~2.8x faster than `V5E1`),
  automatically timing out stalled `V6E1` allocations after `--v6e1-timeout-sec` (default `180s`), cleaning up
  any half-allocated session, and falling back seamlessly to `V5E1` (or custom `--fallback-tpus` list).
- Logs exact provisioned hardware variant, wall time, and final session status to `--json-out`.

Why It Was Built & Provenance (`Wave 114` / `EXPERIMENT_PLAN_133.md` / `EXPERIMENT_PLAN_132.md §5`):
- Promoted from `EXPERIMENT_PLAN_132.md` §5 Nice-to-Have #1 after repeated manual `V6E1` capacity timeouts
  during Waves 112–113.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_133.md Section 3
# ==============================================================================
COLAB_BIN_PATH: Path = Path("/home/festivity/.local/bin/colab")
DEFAULT_PRIMARY_TPU: str = "V6E1"
DEFAULT_FALLBACK_TPUS: str = "V5E1"
DEFAULT_PRIMARY_TIMEOUT_SEC: int = 180
DEFAULT_FALLBACK_TIMEOUT_SEC: int = 600
CLEANUP_STOP_TIMEOUT_SEC: int = 45
SESSION_PROBE_TIMEOUT_SEC: int = 30


@dataclass(frozen=True)
class ProvisionSpec:
    """Configuration for provisioning a Colab TPU session with ordered fallback (`<= 8` fields)."""

    session: str
    tpu_order: tuple[str, ...]
    primary_timeout_sec: int = DEFAULT_PRIMARY_TIMEOUT_SEC
    fallback_timeout_sec: int = DEFAULT_FALLBACK_TIMEOUT_SEC
    colab_bin: Path = COLAB_BIN_PATH


def _cleanup_session_best_effort(session: str, colab_bin: Path) -> None:
    """Terminate a partially allocated or timed-out Colab session cleanly (best-effort)."""
    try:
        subprocess.run(
            [str(colab_bin), "stop", "-s", session],
            capture_output=True,
            text=True,
            timeout=CLEANUP_STOP_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pass


def _attempt_single_tpu_provision(
    session: str,
    tpu_variant: str,
    timeout_sec: int,
    colab_bin: Path,
) -> tuple[bool, float, str]:
    """Attempt `colab new -s <session> --tpu <tpu_variant>` with a hard wall-clock timeout."""
    t0 = time.perf_counter()
    cmd = [str(colab_bin), "new", "-s", session, "--tpu", tpu_variant]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=int(timeout_sec),
            check=False,
        )
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode == 0 and ("READY" in combined or "created" in combined.lower() or "Session" in combined):
            return True, dt, combined.strip()[-400:]
        return False, dt, f"rc={proc.returncode}: {combined.strip()[-400:]}"
    except subprocess.TimeoutExpired:
        dt = time.perf_counter() - t0
        _cleanup_session_best_effort(session, colab_bin)
        return False, dt, f"Timed out after {timeout_sec}s; cleaned up."


def provision_session_with_fallback(spec: ProvisionSpec) -> dict[str, Any]:
    """Try each TPU variant in `spec.tpu_order` sequentially until one becomes READY."""
    attempts: list[dict[str, Any]] = []
    for idx, variant in enumerate(spec.tpu_order):
        t_lim = spec.primary_timeout_sec if idx == 0 else spec.fallback_timeout_sec
        print(f"[provision] Trying {spec.session} -> --tpu {variant} (timeout={t_lim}s) ...", flush=True)
        ok, dt, msg = _attempt_single_tpu_provision(spec.session, variant, t_lim, spec.colab_bin)
        attempts.append({"tpu_variant": variant, "ok": ok, "wall_s": round(dt, 2), "detail": msg})
        if ok:
            print(f"[provision] READY {spec.session} ({variant}) in {dt:.1f}s!", flush=True)
            return {
                "session": spec.session,
                "ready": True,
                "provisioned_tpu": variant,
                "wall_s": round(dt, 2),
                "attempts": attempts,
            }
        print(f"[provision] Failed {spec.session} ({variant}) after {dt:.1f}s: {msg[:180]}", flush=True)
        if idx + 1 < len(spec.tpu_order):
            _cleanup_session_best_effort(spec.session, spec.colab_bin)
    return {
        "session": spec.session,
        "ready": False,
        "provisioned_tpu": None,
        "wall_s": round(sum(float(a["wall_s"]) for a in attempts), 2),
        "attempts": attempts,
    }


def main() -> int:
    """CLI entrypoint for provisioning one or more TPU sessions with automatic fallback."""
    ap = argparse.ArgumentParser(description="Provision Colab TPU sessions with V6E1 -> V5E1 fallback")
    ap.add_argument("--sessions", nargs="+", required=True, help="One or more session names to provision sequentially")
    ap.add_argument("--primary-tpu", type=str, default=DEFAULT_PRIMARY_TPU)
    ap.add_argument("--fallback-tpus", type=str, default=DEFAULT_FALLBACK_TPUS, help="Comma-separated fallback TPUs")
    ap.add_argument("--v6e1-timeout-sec", type=int, default=DEFAULT_PRIMARY_TIMEOUT_SEC)
    ap.add_argument("--fallback-timeout-sec", type=int, default=DEFAULT_FALLBACK_TIMEOUT_SEC)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    fallbacks = [x.strip() for x in str(args.fallback_tpus).split(",") if x.strip()]
    tpu_order = tuple([str(args.primary_tpu).strip()] + [f for f in fallbacks if f != str(args.primary_tpu).strip()])
    reports: list[dict[str, Any]] = []
    all_ok = True
    for s_name in args.sessions:
        spec = ProvisionSpec(
            session=str(s_name),
            tpu_order=tpu_order,
            primary_timeout_sec=int(args.v6e1_timeout_sec),
            fallback_timeout_sec=int(args.fallback_timeout_sec),
        )
        rep = provision_session_with_fallback(spec)
        reports.append(rep)
        if not rep["ready"]:
            all_ok = False

    payload = {"tpu_order": list(tpu_order), "all_ready": all_ok, "sessions": reports}
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[provision] Saved report -> {args.json_out}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
