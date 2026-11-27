"""Eval-Only In-Context Rare / Entity / Acronym Repetition Diagnostic (`Wave 96` / `Plan 116`).

When to Use This Building Block:
- Use `evaluate_shard0_rare_repetition` to quantify in-context induction / copying of rare tail-BPE
  tokens (`tok_id >= 15_000`, `!= 50_256`) and capitalized / acronym entity tokens on Official
  `FineWeb` Shard-0 (`fineweb_val_000000.bin`, `10,485,760` tokens) or synthetic token sequences.
- Use `is_tail_bpe`, `is_entity_or_acronym`, and `build_gpt2_entity_acronym_table` for deterministic,
  zero-training-shard-peek BPE token classification (`tiktoken` if installed, else local `gpt2`
  `vocab.json` cache via `_HFVocabJsonGPT2Decoder`).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96` / `Milestone M4` / `Rule 6`):
- Implements Hypothesis `H5` (`combined_gain_nats = combined_first_nll - combined_repeat_nll >= 1.50`
  nats) strictly in eval mode (`@torch.no_grad()`, restoring `model.training` and clearing temporary
  readout eval caches when entered in `.train()` mode) with `<BOS>`-scoped causal `seen` resets
  inside each independent `seq_len = 1024` window (zero cross-window `seen` leakage).
- Dispatches per-token NLL polymorphically across `Wave96QuantumSpeedrunGPT`
  (`Wave96BornPOVMReadout.per_token_nll_detached`, zero forbidden ops), `FatQuantumSpeedrunGPT`
  (`FusedAlignedVocabReadout.compute_valid_logits`), and `CompiledLeaderboardClassicalGPT`
  (`forward_features` + `compute_logits`), with zero `complex64`, zero `scatter_add`, and zero
  training-shard reads.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
import re
import time
from typing import Any
import warnings

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _infer_model_device,
    _infer_valid_vocab_size,
    _load_source_slice,
    _open_token_source,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_RARE_BPE_ID_MIN: int = 15_000
WAVE96_BOS_TOKEN_ID: int = 50_256
WAVE96_VALID_VOCAB_SIZE: int = 50_257
WAVE96_H5_GAIN_TARGET_NATS: float = 1.50
WAVE96_REP_DEFAULT_SEQ_LEN: int = 1024
WAVE96_REP_DEFAULT_BATCH_SIZE: int = 16
WAVE96_REP_DEFAULT_CHUNK_SIZE: int = 4096
WAVE96_ENTITY_ACRONYM_RE: re.Pattern[str] = re.compile(r"^(?:[A-Z][A-Za-z0-9]{2,}|[A-Z]{2,})$")


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return OpenAI GPT-2 reversible byte-to-unicode lookup table (`256` entries)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class _OfflineVocabJsonGPT2Decoder:
    """Offline GPT-2 BPE token ID decoder backed by local `gpt2/vocab.json`."""

    def __init__(self, vocab_json_path: Path, bos_id: int = WAVE96_BOS_TOKEN_ID) -> None:
        vocab_map: dict[str, int] = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        self.bos_id = int(bos_id)
        self.id_to_token: dict[int, str] = {int(idx): tok for tok, idx in vocab_map.items()}
        self.byte_decoder: dict[str, int] = {v: k for k, v in _gpt2_bytes_to_unicode().items()}

    def decode(self, tok_ids: list[int]) -> str:
        """Decode `tok_ids` into UTF-8 text matching `tiktoken.get_encoding('gpt2')`."""
        pieces: list[str] = []
        buf = bytearray()
        for tid in tok_ids:
            if int(tid) == self.bos_id:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                pieces.append("<|endoftext|>")
                continue
            tok_s = self.id_to_token.get(int(tid), "")
            for ch in tok_s:
                b_val = self.byte_decoder.get(ch)
                if b_val is not None:
                    buf.append(b_val)
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)


def _resolve_gpt2_vocab_json_path() -> Path | None:
    """Locate locally cached `gpt2/vocab.json` without network calls unless needed."""
    try:
        from huggingface_hub import hf_hub_download

        cached = Path(hf_hub_download(repo_id="gpt2", filename="vocab.json", local_files_only=True))
        if cached.is_file():
            return cached
    except Exception:
        pass
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots"
    if snap_root.is_dir():
        for cand in sorted(snap_root.glob("*/vocab.json")):
            if cand.is_file():
                return cand
    try:
        from huggingface_hub import hf_hub_download

        fetched = Path(hf_hub_download(repo_id="gpt2", filename="vocab.json"))
        if fetched.is_file():
            return fetched
    except Exception:
        pass
    return None


def get_wave96_gpt2_decoder(bos_id: int = WAVE96_BOS_TOKEN_ID) -> Any:
    """Return `tiktoken` or offline `gpt2/vocab.json` decoder (`None` if unavailable)."""
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    except Exception:
        pass
    vocab_path = _resolve_gpt2_vocab_json_path()
    if vocab_path is not None:
        try:
            return _OfflineVocabJsonGPT2Decoder(vocab_path, bos_id=bos_id)
        except Exception:
            pass
    return None


def is_tail_bpe(
    tok_id: int,
    bos_id: int = WAVE96_BOS_TOKEN_ID,
    min_id: int = WAVE96_RARE_BPE_ID_MIN,
) -> bool:
    """Return `True` iff `tok_id` belongs to the deterministic tail-BPE bucket (`>= 15_000`, `!= <BOS>`)."""
    tid = int(tok_id)
    return tid >= int(min_id) and tid != int(bos_id)


@functools.lru_cache(maxsize=4)
def build_gpt2_entity_acronym_table(
    valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE,
    bos_id: int = WAVE96_BOS_TOKEN_ID,
) -> tuple[bool, ...]:
    """Precompute cached `tuple[bool, ...]` identifying capitalized/acronym GPT-2 BPE tokens."""
    v_size = max(0, int(valid_vocab_size))
    if v_size == 0:
        return ()
    enc = get_wave96_gpt2_decoder(bos_id=bos_id)
    if enc is None:
        warnings.warn(
            "No local GPT-2 BPE decoder found; `is_entity_or_acronym` will return False.",
            RuntimeWarning,
            stacklevel=2,
        )
        return (False,) * v_size

    out: list[bool] = [False] * v_size
    for tid in range(v_size):
        if tid == int(bos_id):
            continue
        try:
            tok_s = enc.decode([tid])
        except Exception:
            continue
        stripped = tok_s.lstrip(" \u0120")
        if WAVE96_ENTITY_ACRONYM_RE.match(stripped) is not None:
            out[tid] = True
    return tuple(out)


def is_entity_or_acronym(
    tok_id: int,
    bos_id: int = WAVE96_BOS_TOKEN_ID,
    valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE,
) -> bool:
    """Return `True` iff `tok_id` decodes to a capitalized word (`>=3` chars) or `>=2`-char acronym."""
    tid = int(tok_id)
    v_size = int(valid_vocab_size)
    if tid < 0 or tid >= v_size or tid == int(bos_id):
        return False
    return build_gpt2_entity_acronym_table(v_size, int(bos_id))[tid]


@torch.no_grad()
def _compute_batch_per_token_nll(
    model: nn.Module,
    x_b: Tensor,
    y_b: Tensor,
    dev: torch.device,
    eval_vocab_chunk_size: int,
) -> Tensor:
    """Compute detached `(B, T)` `float32` per-token NLL across Wave 96, Wave 95, and Classical models."""
    bsz, seq_t = y_b.shape
    c_sz = max(1, int(eval_vocab_chunk_size))
    amp_on = dev.type == "cuda"
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
        if hasattr(model, "extract_readout_features") and hasattr(model, "readout"):
            h_3d = model.extract_readout_features(x_b)  # type: ignore[operator]
            readout = model.readout  # type: ignore[union-attr]
            read_in = getattr(model, "read_in", None)
            h_flat = h_3d.reshape(-1, h_3d.size(-1))
            y_flat = y_b.reshape(-1)
            n_tok = h_flat.size(0)
            if hasattr(readout, "per_token_nll_detached"):
                r_chunk = int(getattr(readout, "chunk_tokens", c_sz))
                if n_tok <= c_sz or c_sz >= r_chunk:
                    return readout.per_token_nll_detached(  # type: ignore[operator]
                        h_3d, y_b, read_in=read_in, ignore_index=-100
                    )
                chunks: list[Tensor] = []
                for s0 in range(0, n_tok, c_sz):
                    s1 = min(n_tok, s0 + c_sz)
                    nll_c = readout.per_token_nll_detached(  # type: ignore[operator]
                        h_flat[s0:s1].unsqueeze(0),
                        y_flat[s0:s1].unsqueeze(0),
                        read_in=read_in,
                        ignore_index=-100,
                    ).squeeze(0)
                    chunks.append(nll_c)
                return torch.cat(chunks, dim=0).view(bsz, seq_t)
            if hasattr(readout, "compute_valid_logits"):
                chunks_lg: list[Tensor] = []
                for s0 in range(0, n_tok, c_sz):
                    s1 = min(n_tok, s0 + c_sz)
                    lg = readout.compute_valid_logits(  # type: ignore[operator]
                        h_flat[s0:s1].unsqueeze(0), read_in=read_in
                    ).squeeze(0).float()
                    chunks_lg.append(F.cross_entropy(lg, y_flat[s0:s1], reduction="none", ignore_index=-100))
                return torch.cat(chunks_lg, dim=0).view(bsz, seq_t)

        if hasattr(model, "forward_features") and hasattr(model, "compute_logits"):
            feat_out = model.forward_features(x_b)  # type: ignore[operator]
            h_3d = feat_out[0] if isinstance(feat_out, tuple) else feat_out
            h_flat = h_3d.reshape(-1, h_3d.size(-1))
            y_flat = y_b.reshape(-1)
            n_tok = h_flat.size(0)
            chunks_cl: list[Tensor] = []
            for s0 in range(0, n_tok, c_sz):
                s1 = min(n_tok, s0 + c_sz)
                lg = model.compute_logits(h_flat[s0:s1]).float()  # type: ignore[operator]
                chunks_cl.append(F.cross_entropy(lg, y_flat[s0:s1], reduction="none", ignore_index=-100))
            return torch.cat(chunks_cl, dim=0).view(bsz, seq_t)

        logits, _ = model(x_b, return_logits=True)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            y_b.reshape(-1).long(),
            reduction="none",
            ignore_index=-100,
        ).view(bsz, seq_t)


def _zero_repetition_report(eval_tokens: int = 0) -> dict[str, Any]:
    """Return zero-filled deterministic repetition diagnostic report (`<= 8` args)."""
    return {
        "tail_first_nll": 0.0,
        "tail_repeat_nll": 0.0,
        "tail_gain_nats": 0.0,
        "entity_first_nll": 0.0,
        "entity_repeat_nll": 0.0,
        "entity_gain_nats": 0.0,
        "combined_first_nll": 0.0,
        "combined_repeat_nll": 0.0,
        "combined_gain_nats": 0.0,
        "counts": {
            "tail_first": 0,
            "tail_repeat": 0,
            "entity_first": 0,
            "entity_repeat": 0,
            "combined_first": 0,
            "combined_repeat": 0,
        },
        "h5_gain_target_nats": WAVE96_H5_GAIN_TARGET_NATS,
        "h5_passed": False,
        "eval_tokens": int(eval_tokens),
    }


def _finalize_repetition_report(accum: list[float], counts: list[int], total_tok: int) -> dict[str, Any]:
    """Format deterministic rounded NLL means, gains, and counts (`<= 8` args)."""
    tf_sum, tr_sum, ef_sum, er_sum, cf_sum, cr_sum = accum
    tf_cnt, tr_cnt, ef_cnt, er_cnt, cf_cnt, cr_cnt = counts
    tail_first = round(tf_sum / float(tf_cnt), 6) if tf_cnt > 0 else 0.0
    tail_repeat = round(tr_sum / float(tr_cnt), 6) if tr_cnt > 0 else 0.0
    entity_first = round(ef_sum / float(ef_cnt), 6) if ef_cnt > 0 else 0.0
    entity_repeat = round(er_sum / float(er_cnt), 6) if er_cnt > 0 else 0.0
    comb_first = round(cf_sum / float(cf_cnt), 6) if cf_cnt > 0 else 0.0
    comb_repeat = round(cr_sum / float(cr_cnt), 6) if cr_cnt > 0 else 0.0
    tail_gain = round(tail_first - tail_repeat, 6)
    entity_gain = round(entity_first - entity_repeat, 6)
    comb_gain = round(comb_first - comb_repeat, 6)
    return {
        "tail_first_nll": tail_first,
        "tail_repeat_nll": tail_repeat,
        "tail_gain_nats": tail_gain,
        "entity_first_nll": entity_first,
        "entity_repeat_nll": entity_repeat,
        "entity_gain_nats": entity_gain,
        "combined_first_nll": comb_first,
        "combined_repeat_nll": comb_repeat,
        "combined_gain_nats": comb_gain,
        "counts": {
            "tail_first": int(tf_cnt),
            "tail_repeat": int(tr_cnt),
            "entity_first": int(ef_cnt),
            "entity_repeat": int(er_cnt),
            "combined_first": int(cf_cnt),
            "combined_repeat": int(cr_cnt),
        },
        "h5_gain_target_nats": WAVE96_H5_GAIN_TARGET_NATS,
        "h5_passed": bool(cr_cnt > 0 and comb_gain >= WAVE96_H5_GAIN_TARGET_NATS),
        "eval_tokens": int(total_tok),
    }


@torch.no_grad()
def evaluate_shard0_rare_repetition(
    model: nn.Module,
    val_tokens: Path | str | np.ndarray | Tensor = DEFAULT_FINEWEB_VAL_PATH,
    max_eval_tokens: int = DEFAULT_SHARD0_VAL_TOKENS,
    batch_size: int = WAVE96_REP_DEFAULT_BATCH_SIZE,
    seq_len: int = WAVE96_REP_DEFAULT_SEQ_LEN,
    eval_vocab_chunk_size: int = WAVE96_REP_DEFAULT_CHUNK_SIZE,
    bos_id: int = WAVE96_BOS_TOKEN_ID,
) -> dict[str, Any]:
    """Measure `<BOS>`-scoped 1st-vs-2nd+ occurrence NLL for rare/entity tokens (`<= 8` args)."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    dev = _infer_model_device(model)
    v_eff = _infer_valid_vocab_size(model)
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()  # type: ignore[operator]

    try:
        opened = _open_token_source(val_tokens)
        if isinstance(opened, Tensor) and opened.ndim > 1:
            opened = opened.reshape(-1)
        n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
        if n_avail < 1 or int(max_eval_tokens) < 1:
            return _zero_repetition_report()

        t_fixed = min(max(1, int(seq_len)), n_avail)
        b_max = max(1, int(batch_size))
        tokens_per_batch = b_max * t_fixed
        n_target = min(int(max_eval_tokens), (n_avail // t_fixed) * t_fixed)
        if n_target < t_fixed:
            n_target = min(n_avail, int(max_eval_tokens))

        entity_table = build_gpt2_entity_acronym_table(v_eff, int(bos_id))
        accum = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        counts = [0, 0, 0, 0, 0, 0]
        total_tok = 0
        bos_val = int(bos_id)
        t0 = time.perf_counter()

        for offset in range(0, n_target, tokens_per_batch):
            take = min(tokens_per_batch, n_target - offset)
            b_cur, t_cur = (max(1, take // t_fixed), t_fixed) if take >= t_fixed else (1, take)
            span = b_cur * t_cur
            if span < 1:
                break
            seq = _load_source_slice(opened, offset, offset + span + 1, v_eff, dev)
            x_b = seq[:-1].view(b_cur, t_cur).contiguous()
            y_b = seq[1:].view(b_cur, t_cur).contiguous()
            nll_bt = _compute_batch_per_token_nll(model, x_b, y_b, dev, int(eval_vocab_chunk_size))
            total_tok += span

            x_rows = x_b.detach().cpu().tolist()
            y_rows = y_b.detach().cpu().tolist()
            nll_rows = nll_bt.detach().float().cpu().tolist()

            for xr, yr, nr in zip(x_rows, y_rows, nll_rows, strict=True):
                seen: set[int] = set()
                for x_tok, y_tok, nll_v in zip(xr, yr, nr, strict=True):
                    xi = int(x_tok)
                    yi = int(y_tok)
                    if xi == bos_val:
                        seen.clear()
                    else:
                        seen.add(xi)
                    if yi == bos_val or yi < 0 or yi >= v_eff:
                        continue
                    tail_hit = yi >= WAVE96_RARE_BPE_ID_MIN
                    ent_hit = entity_table[yi]
                    if not (tail_hit or ent_hit):
                        continue
                    is_rep = yi in seen
                    val = float(nll_v)
                    if tail_hit:
                        idx_t = 1 if is_rep else 0
                        accum[idx_t] += val
                        counts[idx_t] += 1
                    if ent_hit:
                        idx_e = 3 if is_rep else 2
                        accum[idx_e] += val
                        counts[idx_e] += 1
                    idx_c = 5 if is_rep else 4
                    accum[idx_c] += val
                    counts[idx_c] += 1

        wall_s = max(1.0e-6, time.perf_counter() - t0)
        _ = wall_s
        return _finalize_repetition_report(accum, counts, total_tok)
    finally:
        if was_training:
            model.train()
            ro = getattr(model, "readout", None)
            if ro is not None and hasattr(ro, "clear_eval_cache"):
                ro.clear_eval_cache()


__all__ = [
    "WAVE96_BOS_TOKEN_ID",
    "WAVE96_ENTITY_ACRONYM_RE",
    "WAVE96_H5_GAIN_TARGET_NATS",
    "WAVE96_RARE_BPE_ID_MIN",
    "WAVE96_REP_DEFAULT_BATCH_SIZE",
    "WAVE96_REP_DEFAULT_CHUNK_SIZE",
    "WAVE96_REP_DEFAULT_SEQ_LEN",
    "WAVE96_VALID_VOCAB_SIZE",
    "build_gpt2_entity_acronym_table",
    "evaluate_shard0_rare_repetition",
    "get_wave96_gpt2_decoder",
    "is_entity_or_acronym",
    "is_tail_bpe",
]
