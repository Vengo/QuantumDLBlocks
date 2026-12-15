"""Atomic Overwrite-in-Place Full Resumable Checkpoint Helpers for Option 2.6 Long Runs.

When to Use This Building Block:
- Use `save_option26_resume_state` and `load_option26_resume_state` for multi-hour (`1.0B`-token)
  runs so a single overwritten `{run_key}_resume.pt` captures `model`, `Option26RiemannianOptimizer`
  (`muon_buf`, `adam_m`, `adam_v`, `step_count`), `Wave110CudaAsyncManifoldEma` host accumulators,
  `ProgressiveUntyingController` phase/events, `BOSAlignedMultiShardStreamer.stream_cursors`, and
  run progress without growing disk footprint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.run_option25_stage3_fineweb import _atomic_torch_save

_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "torch.float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float64": torch.float64,
}


@torch.no_grad()
def save_option26_resume_state(
    path: Path,
    model: torch.nn.Module,
    opt: Any,
    ema: Any,
    untie_ctrl: Any,
    streamer: Any,
    progress: dict[str, Any],
) -> Path:
    """Atomically overwrite `path` with complete resumable training state (`<= 8` args)."""
    ema.flush()
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    opt_state = {
        "step_count": int(opt.step_count),
        "skipped_steps": int(opt.skipped_steps),
        "muon_buf": {name_by_id[pid]: t.detach().cpu() for pid, t in opt.muon_buf.items() if pid in name_by_id},
        "adam_m": {name_by_id[pid]: t.detach().cpu() for pid, t in opt.adam_m.items() if pid in name_by_id},
        "adam_v": {name_by_id[pid]: t.detach().cpu() for pid, t in opt.adam_v.items() if pid in name_by_id},
    }
    ema_state = {
        "initialized": bool(ema.initialized),
        "pending_tokens": int(ema.pending_tokens),
        "_lin": {k: np.array(v, dtype=np.float32, copy=True) for k, v in ema._lin.items()},
        "_cos": {k: np.array(v, dtype=np.float32, copy=True) for k, v in ema._cos.items()},
        "_sin": {k: np.array(v, dtype=np.float32, copy=True) for k, v in ema._sin.items()},
        "_dtypes": {k: str(v) for k, v in ema._dtypes.items()},
    }
    blob = {
        "format": "option26_resume_v1",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "opt_state": opt_state,
        "ema_state": ema_state,
        "untie_state": untie_ctrl.state_dict() if untie_ctrl is not None else None,
        "stream_cursors": list(getattr(streamer, "stream_cursors", [])),
        "stream_advances": list(getattr(streamer, "stream_advances", [])),
        "total_sampled_rows": int(getattr(streamer, "total_sampled_rows", 0)),
        "bos_snapped_rows": int(getattr(streamer, "bos_snapped_rows", 0)),
        "progress": progress,
    }
    return _atomic_torch_save(blob, path)


@torch.no_grad()
def load_option26_resume_state(
    path: Path,
    model: torch.nn.Module,
    opt: Any,
    ema: Any,
    untie_ctrl: Any,
    streamer: Any,
) -> dict[str, Any]:
    """Restore full training state from `path` and return saved `progress` dict (`<= 8` args)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model_state_dict"], strict=True)
    param_by_name = dict(model.named_parameters())

    opt_st = blob["opt_state"]
    opt.step_count = int(opt_st["step_count"])
    opt.skipped_steps = int(opt_st["skipped_steps"])
    for name, t in opt_st["muon_buf"].items():
        if name in param_by_name and id(param_by_name[name]) in opt.muon_buf:
            opt.muon_buf[id(param_by_name[name])].copy_(t.to(device=param_by_name[name].device))
    for name, t in opt_st["adam_m"].items():
        if name in param_by_name and id(param_by_name[name]) in opt.adam_m:
            opt.adam_m[id(param_by_name[name])].copy_(t.to(device=param_by_name[name].device))
    for name, t in opt_st["adam_v"].items():
        if name in param_by_name and id(param_by_name[name]) in opt.adam_v:
            opt.adam_v[id(param_by_name[name])].copy_(t.to(device=param_by_name[name].device))

    ema.flush()
    ema_st = blob["ema_state"]
    ema.initialized = bool(ema_st["initialized"])
    ema.pending_tokens = int(ema_st["pending_tokens"])
    ema._lin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in ema_st["_lin"].items()}
    ema._cos = {k: np.asarray(v, dtype=np.float32).copy() for k, v in ema_st["_cos"].items()}
    ema._sin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in ema_st["_sin"].items()}
    ema._dtypes = {k: _DTYPE_BY_STR.get(v, torch.float32) for k, v in ema_st["_dtypes"].items()}

    if untie_ctrl is not None and blob.get("untie_state") is not None:
        untie_ctrl.load_state_dict(blob["untie_state"])
    if blob.get("stream_cursors") and hasattr(streamer, "stream_cursors"):
        streamer.stream_cursors = list(blob["stream_cursors"])
    if blob.get("stream_advances") and hasattr(streamer, "stream_advances"):
        streamer.stream_advances = list(blob["stream_advances"])
    if "total_sampled_rows" in blob and hasattr(streamer, "total_sampled_rows"):
        streamer.total_sampled_rows = int(blob["total_sampled_rows"])
    if "bos_snapped_rows" in blob and hasattr(streamer, "bos_snapped_rows"):
        streamer.bos_snapped_rows = int(blob["bos_snapped_rows"])
    return dict(blob["progress"])


__all__ = ["load_option26_resume_state", "save_option26_resume_state"]
