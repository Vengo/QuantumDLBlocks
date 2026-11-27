"""Chunked Official FineWeb Shard-0 (`10,485,760` Tokens) & `Rep64K` Evaluators (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `evaluate_qubit_ensemble_shard0_validation` for canonical `10,485,760`-token (`10 * 2^20`)
  FineWeb Shard-0 validation (`fineweb_val_000000.bin`, GPT-2 BPE `V = 50,257`) with zero full-vocabulary
  logit materialization (`eval_vocab_chunk_size = 4096`).
- Use `evaluate_qubit_ensemble_rep64k` for rapid mid-run or local `RTX 5060 Ti` screening on the
  deterministic `65,536`-token zero-quantum-leakage Representative Shard-0 slice
  (`load_representative_shard0_64k_eval_pack`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `AGENTS.md` §1):
- Standard `eval_modded_nanogpt_validation` in `ngram_calibrated_kronecker_born_gpt.py` is coupled
  to `NgramCalibratedKroneckerBornGPT` attributes. `qubit_ensemble_eval.py` provides a clean,
  zero-data-peek evaluator compatible with `QubitEnsembleReadout` (`extract_readout_features` +
  `eval_chunked_logits_loss_top1`), standalone `(read_in, readout)` toy models, and full
  `QubitEnsembleEntangledGPT` models (`M3`).
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .shard0_representative_slice_calibrator import (
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_SHARD0_VAL_TOKENS: int = 10_485_760
DEFAULT_EVAL_BATCH_SIZE: int = 16
DEFAULT_EVAL_SEQ_LEN: int = 1024
DEFAULT_EVAL_VOCAB_CHUNK_SIZE: int = 4096
DEFAULT_VALID_VOCAB_SIZE: int = 50257
FINEWEB_MAGIC_HEADER: int = 20240520
FINEWEB_HEADER_INT32_COUNT: int = 256
FINEWEB_HEADER_BYTES: int = FINEWEB_HEADER_INT32_COUNT * 4
DEFAULT_FINEWEB_VAL_PATH: Path = (
    Path(__file__).resolve().parents[3] / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
)


def _infer_model_device(model: nn.Module) -> torch.device:
    """Infer execution device from `model` parameters or buffers."""
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _infer_valid_vocab_size(model: nn.Module) -> int:
    """Infer `valid_vocab_size` from `model.cfg` or `model.readout.cfg` defaulting to `50257`."""
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "valid_vocab_size"):
        return int(cfg.valid_vocab_size)
    readout = getattr(model, "readout", None)
    r_cfg = getattr(readout, "cfg", None) if readout is not None else None
    if r_cfg is not None and hasattr(r_cfg, "valid_vocab_size"):
        return int(r_cfg.valid_vocab_size)
    return DEFAULT_VALID_VOCAB_SIZE


def _open_token_source(source: Path | str | np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Open a FineWeb `.bin` shard (skipping its `256`-`int32` header if present) or return array/tensor."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        fsize = path.stat().st_size
        offset = 0
        if fsize >= FINEWEB_HEADER_BYTES:
            hdr = np.fromfile(path, dtype=np.int32, count=FINEWEB_HEADER_INT32_COUNT)
            if hdr.shape[0] == FINEWEB_HEADER_INT32_COUNT and (
                int(hdr[0]) == FINEWEB_MAGIC_HEADER or bool(np.all(hdr[4:] == 0))
            ):
                offset = FINEWEB_HEADER_BYTES
        return np.memmap(path, dtype=np.uint16, mode="r", offset=offset)
    return source


def _load_source_slice(
    opened: np.ndarray | torch.Tensor,
    start_idx: int,
    end_idx: int,
    valid_vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Load `[start_idx:end_idx]` tokens onto `device` as `int64` clamped to `[0, valid_vocab_size - 1]`."""
    v_max = max(0, int(valid_vocab_size) - 1)
    if isinstance(opened, np.ndarray):
        sub = np.array(opened.reshape(-1)[start_idx:end_idx], copy=True)
        if sub.dtype == np.uint16:
            t = torch.from_numpy(sub.view(np.int16)).to(device=device).to(torch.int64) & 0xFFFF
            return t.clamp_(0, v_max)
        return torch.from_numpy(sub.astype(np.int64, copy=False)).to(device=device).clamp_(0, v_max)
    return opened.reshape(-1)[start_idx:end_idx].to(device=device, dtype=torch.int64).clamp(0, v_max)


@torch.no_grad()
def _eval_batch_chunked(
    model: Any,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    dev: torch.device,
    eval_vocab_chunk_size: int,
) -> tuple[float, float, int]:
    """Evaluate a single `(x_b, y_b)` batch through `model` without full-vocab materialization."""
    amp_on = dev.type == "cuda"
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
        if hasattr(model, "extract_readout_features") and hasattr(model, "eval_chunked_logits_loss_top1"):
            h_read = model.extract_readout_features(x_b)
            return model.eval_chunked_logits_loss_top1(h_read, y_b, eval_chunk_size=eval_vocab_chunk_size)
        if hasattr(model, "evaluate_chunked_nll_and_top1"):
            nll_s, ok_s, tok_c = model.evaluate_chunked_nll_and_top1(x_b, y_b)
            return float(nll_s), float(ok_s), int(tok_c)
        raise AttributeError(
            "Model must implement `(extract_readout_features, eval_chunked_logits_loss_top1)` "
            "or `evaluate_chunked_nll_and_top1`."
        )


@torch.no_grad()
def evaluate_qubit_ensemble_shard0_validation(
    model: nn.Module,
    val_tokens: Path | str | np.ndarray | torch.Tensor = DEFAULT_FINEWEB_VAL_PATH,
    max_eval_tokens: int = DEFAULT_SHARD0_VAL_TOKENS,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK_SIZE,
) -> dict[str, float]:
    """Evaluate `model` on Official `10,485,760` Shard-0 tokens in vocab chunks (`<= 8` args)."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    dev = _infer_model_device(model)
    v_eff = _infer_valid_vocab_size(model)
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()

    opened = _open_token_source(val_tokens)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    if n_avail < 1:
        raise ValueError("val_tokens must contain at least 2 tokens to form `(x, y)` pairs.")

    t_fixed = min(max(1, int(seq_len)), n_avail)
    b_max = max(1, int(batch_size))
    tokens_per_batch = b_max * t_fixed
    n_target = min(int(max_eval_tokens), (n_avail // t_fixed) * t_fixed)
    if n_target < t_fixed:
        n_target = min(n_avail, int(max_eval_tokens))

    t0 = time.perf_counter()
    total_nll = 0.0
    total_top1 = 0.0
    total_tok = 0

    for offset in range(0, n_target, tokens_per_batch):
        take = min(tokens_per_batch, n_target - offset)
        b_cur, t_cur = (max(1, take // t_fixed), t_fixed) if take >= t_fixed else (1, take)
        span = b_cur * t_cur
        if span < 1:
            break
        seq = _load_source_slice(opened, offset, offset + span + 1, v_eff, dev)
        x_b = seq[:-1].view(b_cur, t_cur).contiguous()
        y_b = seq[1:].view(b_cur, t_cur).contiguous()
        nll_c, hits_c, cnt_c = _eval_batch_chunked(model, x_b, y_b, dev, int(eval_vocab_chunk_size))
        total_nll += float(nll_c)
        total_top1 += float(hits_c)
        total_tok += int(cnt_c)

    if was_training:
        model.train()

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    val_ce = total_nll / float(max(1, total_tok))
    return {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 4),
        "top1_acc": round(100.0 * total_top1 / float(max(1, total_tok)), 4),
        "eval_tokens": float(total_tok),
        "eval_wall_s": round(wall_s, 3),
        "eval_tok_per_s": round(float(total_tok) / wall_s, 1),
    }


@torch.no_grad()
def evaluate_qubit_ensemble_rep64k(
    model: nn.Module,
    eval_pack: tuple[torch.Tensor, torch.Tensor] | None = None,
    seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK_SIZE,
) -> dict[str, float]:
    """Fast `Rep64K` (`65,536`-token) Representative Shard-0 screening wrapper (`<= 8` args)."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    dev = _infer_model_device(model)
    v_eff = _infer_valid_vocab_size(model)
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()

    if eval_pack is None:
        eff_seq = int(seq_len)
        if SHARD0_OFFICIAL_BLOCK_LEN_2048 % eff_seq != 0:
            eff_seq = DEFAULT_EVAL_SEQ_LEN
        x_all, y_all = load_representative_shard0_64k_eval_pack(seq_len=eff_seq)
    else:
        x_all, y_all = eval_pack

    t0 = time.perf_counter()
    total_nll = 0.0
    total_top1 = 0.0
    total_tok = 0
    n_seqs = x_all.size(0)
    step = max(1, int(batch_size))

    for b0 in range(0, n_seqs, step):
        b1 = min(n_seqs, b0 + step)
        xb = x_all[b0:b1].to(device=dev, dtype=torch.long, non_blocking=True).clamp(0, max(0, v_eff - 1))
        yb = y_all[b0:b1].to(device=dev, dtype=torch.long, non_blocking=True).clamp(0, max(0, v_eff - 1))
        nll_c, hits_c, cnt_c = _eval_batch_chunked(model, xb, yb, dev, int(eval_vocab_chunk_size))
        total_nll += float(nll_c)
        total_top1 += float(hits_c)
        total_tok += int(cnt_c)

    if was_training:
        model.train()

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    val_ce = total_nll / float(max(1, total_tok))
    return {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 4),
        "top1_acc": round(100.0 * total_top1 / float(max(1, total_tok)), 4),
        "eval_tokens": float(total_tok),
        "eval_wall_s": round(wall_s, 3),
        "eval_tok_per_s": round(float(total_tok) / wall_s, 1),
    }


__all__ = [
    "evaluate_qubit_ensemble_rep64k",
    "evaluate_qubit_ensemble_shard0_validation",
]
