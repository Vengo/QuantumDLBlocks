"""Non-blocking, pure-stdlib background telemetry shipper for QuantumDLBlocks & cloud runners.

Designed under Milestone M3 (``PROJECT.md`` F11 / ``R4``) so Colab/GCE/local GPU
training loops can stream live ``intent``, ``step``, ``eval``, ``log_chunk``,
``block_diagnostics``, and ``finish`` events to a central WebUI ingest endpoint
(``POST /api/ingest``) without ever blocking CUDA/TPU step execution or crashing
when the collector endpoint is unreachable.

Zero third-party dependencies (no ``torch``, ``numpy``, or ``requests`` required).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
import os
import queue
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import weakref

DEFAULT_TIMEOUT_SEC = 2.0
DEFAULT_MAX_QUEUE = 2048
DEFAULT_BATCH_SIZE = 16
DEFAULT_BATCH_INTERVAL_SEC = 0.25
DEFAULT_FLUSH_TIMEOUT_SEC = 3.0
DEFAULT_REPO = "QuantumDLBlocks"


@dataclass(frozen=True)
class LogShipperConfig:
    """Configuration bundle for ``LogShipper`` (Rule 2)."""

    ingest_url: str = ""
    ingest_token: str = ""
    repo: str = DEFAULT_REPO
    timeout_s: float = DEFAULT_TIMEOUT_SEC
    max_queue: int = DEFAULT_MAX_QUEUE
    batch_size: int = DEFAULT_BATCH_SIZE
    batch_interval_s: float = DEFAULT_BATCH_INTERVAL_SEC


class LogShipper:
    """Bounded, non-blocking HTTP JSON shipper backed by a daemon worker thread."""

    def __init__(
        self,
        config: LogShipperConfig | None = None,
        *,
        ingest_url: str | None = None,
        ingest_token: str | None = None,
        repo: str | None = None,
        timeout_s: float | None = None,
        max_queue: int | None = None,
        batch_size: int | None = None,
        batch_interval_s: float | None = None,
    ) -> None:
        cfg = config or LogShipperConfig()
        raw_url = ingest_url if ingest_url is not None else (cfg.ingest_url or os.environ.get("QDL_INGEST_URL", ""))
        raw_tok = ingest_token if ingest_token is not None else (cfg.ingest_token or os.environ.get("QDL_INGEST_TOKEN", ""))

        self.ingest_url = str(raw_url or "").strip()
        self.ingest_token = str(raw_tok or "").strip()
        self.repo = str(repo if repo is not None else cfg.repo).strip() or DEFAULT_REPO
        self.timeout_s = max(0.05, float(timeout_s if timeout_s is not None else cfg.timeout_s))
        self.max_queue = max(1, int(max_queue if max_queue is not None else cfg.max_queue))
        self.batch_size = max(1, int(batch_size if batch_size is not None else cfg.batch_size))
        self.batch_interval_s = max(0.01, float(batch_interval_s if batch_interval_s is not None else cfg.batch_interval_s))

        self.enabled = bool(self.ingest_url)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self.max_queue)
        self._flush_req = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._stop_event = threading.Event()
        self._stats_lock = threading.Lock()
        self.sent_count = 0
        self.failed_count = 0
        self.dropped_count = 0
        self._worker: threading.Thread | None = None
        self._atexit_cb: Any = None

        if self.enabled:
            self._worker = threading.Thread(
                target=self._run_worker,
                daemon=True,
                name=f"qdl-log-shipper-{self.repo}",
            )
            self._worker.start()
            self_ref = weakref.ref(self)

            def _on_exit() -> None:
                inst = self_ref()
                if inst is not None:
                    inst._atexit_flush()

            self._atexit_cb = _on_exit
            atexit.register(_on_exit)

    def _atexit_flush(self) -> None:
        try:
            self.flush(timeout_s=min(1.5, self.timeout_s + 0.5))
        except Exception:
            pass

    def emit(
        self,
        event_type: str,
        run_key: str,
        payload: dict[str, Any] | None = None,
    ) -> bool:
        """Enqueue an event without blocking the training loop; drops oldest on overflow."""
        if not self.enabled or self._stop_event.is_set():
            return False
        body = {
            **(payload or {}),
            "event": str(event_type),
            "event_type": str(event_type),
            "run_key": str(run_key),
            "repo": str((payload or {}).get("repo") or self.repo),
            "ts": time.time(),
        }
        self._idle_event.clear()
        try:
            self._queue.put_nowait(body)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            with self._stats_lock:
                self.dropped_count += 1
            try:
                self._queue.put_nowait(body)
                return True
            except queue.Full:
                return False

    def flush(self, timeout_s: float = DEFAULT_FLUSH_TIMEOUT_SEC) -> bool:
        """Wait up to ``timeout_s`` for queued events to be posted (or dropped on dead host)."""
        if not self.enabled:
            return True
        self._flush_req.set()
        if self._queue.empty() and self._idle_event.is_set():
            return True
        return self._idle_event.wait(timeout=max(0.01, float(timeout_s)))

    def close(self, timeout_s: float = DEFAULT_FLUSH_TIMEOUT_SEC) -> None:
        """Flush pending events and stop the background shipping thread."""
        if self._atexit_cb is not None:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass
            self._atexit_cb = None
        if not self.enabled:
            return
        self.flush(timeout_s=timeout_s)
        self._stop_event.set()
        self._flush_req.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=max(0.05, min(1.0, float(timeout_s))))

    def _post_events(self, events: list[dict[str, Any]]) -> bool:
        if not events:
            return True
        wire_obj: dict[str, Any] = events[0] if len(events) == 1 else {"event": "batch", "events": events}
        raw_bytes = json.dumps(wire_obj).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.ingest_token:
            headers["Authorization"] = f"Bearer {self.ingest_token}"
        req = urllib.request.Request(self.ingest_url, data=raw_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                ok = 200 <= int(resp.status) < 300
                with self._stats_lock:
                    if ok:
                        self.sent_count += len(events)
                    else:
                        self.failed_count += len(events)
                return ok
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
            with self._stats_lock:
                self.failed_count += len(events)
            return False

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            batch: list[dict[str, Any]] = []
            try:
                wait_s = 0.02 if self._flush_req.is_set() else self.batch_interval_s
                first = self._queue.get(timeout=wait_s)
                batch.append(first)
            except queue.Empty:
                self._flush_req.clear()
                self._idle_event.set()
                continue

            deadline = time.monotonic() + (0.0 if self._flush_req.is_set() else self.batch_interval_s)
            while len(batch) < self.batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0 and not self._flush_req.is_set():
                    break
                try:
                    item = self._queue.get_nowait()
                    batch.append(item)
                except queue.Empty:
                    if self._flush_req.is_set():
                        break
                    time.sleep(min(0.01, max(0.0, rem)))

            self._post_events(batch)
            for _ in batch:
                self._queue.task_done()
            if self._queue.empty():
                self._flush_req.clear()
                self._idle_event.set()


__all__ = [
    "LogShipper",
    "LogShipperConfig",
]
