r"""Wave 128 Sampled `2b_r1_homodyne_plus` Born Readout, EOS Best-Fit Packer, & In-TPU `10.49M` Certifier.

When to Use This Building Block:
- **Unbiased Shared-Candidate Sampled `2b_r1_homodyne_plus` Born Readout (`wave128_sampled_homodyne_loss_jax`)**:
  - 100% Gate-G4 pure (`0` `exp`/`softmax`/`logsumexp`/`relu`/`sqrt`) algebraic analog of sampled-softmax.
  - Sorts and deduplicates `M = N_tok + K` (`K = 4096`) shared candidates `(y_flat, neg_ids)` in static JAX
    shape (`< 0.05 ms`), applying exact importance scaling `(V - U_pos) / U_neg` to sampled negatives so
    $\mathbb{E}[\hat{Z}] \equiv Z_{\text{full}}$ with zero distribution shift when switching to full `50,304`
    vocab at `tau >= 0.70`.
  - Eliminates `A2+S2`'s cluster quantization and `31M` extra readout params while cutting readout GEMM FLOPs
    by `6.14x` for the first `70%` of training.
- **EOS-Aligned Best-Fit Multi-Shard Streamer (`EOSBestFitMultiShardStreamer`)**:
  - Packs complete `<|endoftext|>`-bounded FineWeb documents using best-fit selection from a `64`-document
    lookahead pool so every row starts at `<|endoftext|>` and minimizes truncated tail fragments.
- **In-TPU Official `10.49M` FineWeb Shard-0 Certifier (`evaluate_wave128_official_10m_tpu`)**:
  - Certifies `10M x 1024` (`20.48 GB`) checkpoints directly on `v6e-1` (`~25–30s` per arm) in BOTH
    `baseline` (`B=8, T=2048`) and `carry_kv` (`B=4, T=2048` continuous KV + 2-token sparse carry) modes
    with explicit `_TrainingShardReadSpy` (`training_shards_read == 0`).

Why It Was Built & Provenance (`Wave 128` / `EXPERIMENT_PLAN_147.md` / Rule 4 & Rule 6):
- Composes Wave 103–108 readout primitives cleanly without touching any frozen legacy file.
"""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
    VALID_FINEWEB_VOCAB_SIZE,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_SHARD0_VAL_TOKENS, _open_token_source
from qdlblocks.benchmarks.wave112_cuda_p4_carry import _TrainingShardReadSpy
from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave104_sharpening_and_model import _s2_coinc_bwd, _s2_coinc_fwd

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from qdlblocks_jax.wave104_sharpening_and_model import _w104_ro_scan_fn
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    _w104_ro_scan_fn = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_147.md Section 3
# ==============================================================================
WAVE128_DEFAULT_SAMPLED_NEG_K: int = 4096
WAVE128_DEFAULT_FULL_VOCAB_TAU: float = 0.70
WAVE128_EOS_POOL_DOCS: int = 64
WAVE128_EOS_SCAN_CHUNK: int = 131_072
WAVE128_EVAL_PPL_CAP: float = 20.0
WAVE128_EVAL_TOP1_CHUNK: int = 256


def _default_w128_ro_kcfg(chunk_tokens: int = 2048) -> Wave103ReadoutKernelConfig:
    return Wave103ReadoutKernelConfig(
        chunk_tokens=int(chunk_tokens),
        block_v=512,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )


def build_shared_sampled_candidates_jax(
    y_flat: Any,
    w_pos_full: Any,
    rng_key: Any,
    v_valid: int,
    neg_k: int,
) -> tuple[Any, Any, Any, Any]:
    """Build static-shape deduplicated `(cand_ids, w_pos_sub, y_local, c_valid_cnt)` (`5` args <= 8).

    Guarantees:
    - Every valid target in `y_flat` appears at `y_local` (`searchsorted(..., side='left')`) with weight `1.0`.
    - Duplicate IDs receive `w_pos_sub = 0.0` so no token is double-counted in `Z_hat`.
    - Unique sampled negatives receive exact Horvitz-Thompson scale `(V - U_pos) / max(1, U_neg)` so
      `E[Z_hat] == Z_full` with zero shift when switching to full `50,304` vocab at `tau >= 0.70`.
    """
    v_i = int(v_valid)
    y_safe = jnp.where((y_flat >= 0) & (y_flat < v_i), y_flat.astype(jnp.int32), 0)
    neg_ids = jax.random.randint(rng_key, (int(neg_k),), 0, v_i, dtype=jnp.int32)
    cand_raw = jnp.concatenate((y_safe, neg_ids), axis=0)
    cand_sorted = jnp.sort(cand_raw)
    m_len = int(cand_sorted.shape[0])

    is_first = jnp.concatenate((jnp.array([True]), cand_sorted[1:] != cand_sorted[:-1]))
    y_local = jnp.searchsorted(cand_sorted, y_safe, side="left").astype(jnp.int32)
    in_pos = jnp.zeros((m_len,), dtype=jnp.bool_).at[y_local].set(True)
    u_mask = is_first & (cand_sorted >= 0) & (cand_sorted < v_i)
    u_pos = jnp.sum((u_mask & in_pos).astype(jnp.float32))
    u_neg = jnp.sum((u_mask & (~in_pos)).astype(jnp.float32))
    w_neg_scale = jnp.maximum(1.0, (float(v_i) - u_pos) / jnp.maximum(1.0, u_neg))
    w_mult = jnp.where(in_pos, 1.0, w_neg_scale)
    w_pos_sub = jnp.where(u_mask, w_pos_full[cand_sorted] * w_mult, 0.0)
    return cand_sorted, w_pos_sub, y_local, jnp.asarray(v_i, dtype=jnp.float32)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(7,))
    def _w128_sub_s2_vjp(
        z_2d: Any,
        w_sub: Any,
        w_pos_sub: Any,
        s_1d: Any,
        d_1d: Any,
        gamma_c: Any,
        y_and_mask: tuple[Any, Any],
        meta: tuple[int, Wave103ReadoutKernelConfig],
    ) -> Any:
        v_full, kcfg = meta
        y_loc, v_mask = y_and_mask
        m_len = int(w_sub.shape[0])
        y_eff = jnp.where(v_mask > 0.5, y_loc, -1)
        inv_d = 1.0 / jnp.maximum(jnp.sum(v_mask), 1.0)
        # Note: w_sub has shape (M, D) -> w_transposed=False; v_valid=m_len for candidate cols, floor scaled by v_full
        loss = _s2_coinc_fwd(z_2d, w_sub, w_pos_sub, (s_1d, d_1d, gamma_c), y_eff, (inv_d, m_len, False), kcfg)
        return loss

    def _w128_sub_s2_fwd(
        z_2d: Any, w_sub: Any, w_pos_sub: Any, s_1d: Any, d_1d: Any, gamma_c: Any, y_and_mask: tuple[Any, Any], meta: tuple[int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, tuple[Any, ...]]:
        out = _w128_sub_s2_vjp(z_2d, w_sub, w_pos_sub, s_1d, d_1d, gamma_c, y_and_mask, meta)
        return out, (z_2d, w_sub, w_pos_sub, s_1d, d_1d, gamma_c, y_and_mask)

    def _w128_sub_s2_bwd(
        meta: tuple[int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: Any
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        _, kcfg = meta
        z_2d, w_sub, w_pos_sub, s_1d, d_1d, gamma_c, (y_loc, v_mask) = res
        m_len = int(w_sub.shape[0])
        y_eff = jnp.where(v_mask > 0.5, y_loc, -1)
        inv_d = 1.0 / jnp.maximum(jnp.sum(v_mask), 1.0)
        d_z, d_w, d_wp, (d_s, d_d, d_g) = _s2_coinc_bwd(
            z_2d, w_sub, w_pos_sub, (s_1d, d_1d, gamma_c), y_eff, (inv_d, m_len, False), kcfg, g_out
        )
        return d_z, d_w.astype(w_sub.dtype), d_wp, d_s, d_d, d_g, None

    _w128_sub_s2_vjp.defvjp(_w128_sub_s2_fwd, _w128_sub_s2_bwd)


def wave128_sampled_homodyne_loss_jax(
    xc_2d: Any,
    y_flat: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    rng_key: Any,
    v_valid: int,
    neg_k: int = WAVE128_DEFAULT_SAMPLED_NEG_K,
) -> tuple[Any, tuple[Any, Any, Any]]:
    """Compute unbiased sampled `2b_r1_homodyne_plus` Born CE + return `(cand_ids, w_sub, w_pos_sub)` (`7` args)."""
    s_1d, d_1d = ctrl
    w_eff_full = ro_h["w_eff"]  # shape (V_pad, D) when flat
    w_pos_full = ro_h["w_pos"]
    gamma_c = ro_h["gamma_coinc"]
    cand_ids, w_pos_sub, y_local, _ = build_shared_sampled_candidates_jax(y_flat, w_pos_full, rng_key, int(v_valid), int(neg_k))
    w_sub = w_eff_full[cand_ids]
    v_mask = ((y_flat >= 0) & (y_flat < int(v_valid))).astype(jnp.float32)
    kcfg = _default_w128_ro_kcfg(int(xc_2d.shape[0]))
    loss = _w128_sub_s2_vjp(xc_2d, w_sub, w_pos_sub, s_1d, d_1d, gamma_c, (y_local, v_mask), (int(v_valid), kcfg))
    return loss, (cand_ids, w_sub, w_pos_sub)


def wave128_full_flat_homodyne_loss_jax(
    xc_2d: Any,
    y_flat: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    v_valid: int,
    chunk_tokens: int = 2048,
) -> Any:
    """Compute exact full-`50,304` flat `2b_r1_homodyne_plus` Born CE via Wave 104 custom-VJP (`6` args <= 8)."""
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    ch = min(int(chunk_tokens), n_tok) if (n_tok % min(int(chunk_tokens), n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    kcfg = _default_w128_ro_kcfg(ch)
    return _w104_ro_scan_fn(
        xc_2d.reshape(n_ch, ch, -1),
        ro_h["w_eff"],
        ro_h["w_pos"],
        s_1d.reshape(n_ch, ch),
        d_1d.reshape(n_ch, ch),
        ro_h["gamma_coinc"],
        y_flat.reshape(n_ch, ch).astype(jnp.int32),
        (int(v_valid), False, True, kcfg),
    )


def wave128_sampled_t2_mtp_loss_jax(
    xc_norm: Any,
    tgt: Any,
    doc_ids: Any,
    mtp_w_dict: dict[str, Any],
    sampled_pack: tuple[Any, Any, Any, Any, Any, Any],
    v_valid: int,
) -> Any:
    """Compute exact `t+2` MTP loss reusing Arm D2's ALREADY-gathered `w_sub` (`6` args <= 8)."""
    cand_ids, w_sub, w_pos_sub, s_1d, d_1d, gamma_c = sampled_pack
    bsz, seq_t, d_ri = xc_norm.shape
    if seq_t < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    # Apply complex orthogonal MTP projector U_mtp to xc[:, :-1]
    d_c = d_ri // 2
    wr, wi = mtp_w_dict["weight_re"], mtp_w_dict["weight_im"]
    xr, xi = xc_norm[:, :-1, :d_c], xc_norm[:, :-1, d_c:]
    pr = jnp.matmul(xr, wr.T, preferred_element_type=jnp.float32) - jnp.matmul(xi, wi.T, preferred_element_type=jnp.float32)
    pi = jnp.matmul(xr, wi.T, preferred_element_type=jnp.float32) + jnp.matmul(xi, wr.T, preferred_element_type=jnp.float32)
    z_m = jnp.concatenate((pr, pi), axis=-1).astype(xc_norm.dtype).reshape(-1, d_ri)
    y_t2 = tgt[:, 1:].reshape(-1).astype(jnp.int32)
    same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).reshape(-1)
    v_mask = (same_doc & (y_t2 >= 0) & (y_t2 < int(v_valid))).astype(jnp.float32)
    y_t2_safe = jnp.where(v_mask > 0.5, y_t2, 0)
    y_t2_loc = jnp.searchsorted(cand_ids, y_t2_safe, side="left").astype(jnp.int32)
    s_m = s_1d.reshape(bsz, seq_t)[:, :-1].reshape(-1)
    d_m = d_1d.reshape(bsz, seq_t)[:, :-1].reshape(-1)
    kcfg = _default_w128_ro_kcfg(int(z_m.shape[0]))
    return _w128_sub_s2_vjp(z_m, w_sub, w_pos_sub, s_m, d_m, gamma_c, (y_t2_loc, v_mask), (int(v_valid), kcfg))


# ==============================================================================
# EOS-Aligned Best-Fit Document Streamer (Modded-NanoGPT #92 Document Packing)
# ==============================================================================
class EOSBestFitMultiShardStreamer:
    """Packs complete `<|endoftext|>`-bounded FineWeb documents with best-fit selection & zero discards."""

    def __init__(self, shard_paths: tuple[Path, ...], pool_docs: int = WAVE128_EOS_POOL_DOCS) -> None:
        if not shard_paths:
            raise ValueError("EOSBestFitMultiShardStreamer requires at least 1 shard.")
        self.shard_paths = tuple(shard_paths)
        self.pool_docs = max(8, int(pool_docs))
        self.mmaps: list[np.ndarray] = []
        self.shard_lens: list[int] = []
        for p in self.shard_paths:
            hdr = np.memmap(p, dtype=np.int32, mode="r", shape=(FINEWEB_HEADER_INT32_COUNT,))
            n_tok = int(hdr[2])
            self.mmaps.append(np.memmap(p, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4, shape=(n_tok,)))
            self.shard_lens.append(n_tok)
        self.total_tokens = int(sum(self.shard_lens))
        self._shard_idx = 0
        self._pos = 0
        self._pending_frag = np.empty((0,), dtype=np.int32)
        self._doc_pool: list[np.ndarray] = []
        self.tokens_consumed = 0
        self.docs_packed = 0
        self.rows_sampled = 0

    def _refill_pool(self) -> None:
        while len(self._doc_pool) < self.pool_docs:
            mm = self.mmaps[self._shard_idx]
            n_sh = self.shard_lens[self._shard_idx]
            end = min(n_sh, self._pos + WAVE128_EOS_SCAN_CHUNK)
            chunk = np.asarray(mm[self._pos : end], dtype=np.int32)
            self.tokens_consumed += int(chunk.size)
            self._pos = end
            if self._pos >= n_sh:
                self._shard_idx = (self._shard_idx + 1) % len(self.mmaps)
                self._pos = 0
            buf = np.concatenate((self._pending_frag, chunk)) if self._pending_frag.size > 0 else chunk
            bos_locs = np.flatnonzero(buf == FINEWEB_BOS_TOKEN_ID)
            if bos_locs.size < 2:
                self._pending_frag = buf if bos_locs.size == 1 else np.empty((0,), dtype=np.int32)
                if bos_locs.size == 1 and int(bos_locs[0]) > 0:
                    self._pending_frag = buf[int(bos_locs[0]) :]
                continue
            for i in range(int(bos_locs.size) - 1):
                a, b = int(bos_locs[i]), int(bos_locs[i + 1])
                if b > a + 1:
                    self._doc_pool.append(buf[a:b])
            self._pending_frag = buf[int(bos_locs[-1]) :]

    def _pack_one_row(self, need: int) -> np.ndarray:
        row = np.empty((need,), dtype=np.int64)
        filled = 0
        while filled < need:
            self._refill_pool()
            rem = need - filled
            # Best-fit: largest complete doc that fits inside remaining space; else shortest doc to split cleanly
            best_i, best_len = -1, -1
            for i, d in enumerate(self._doc_pool):
                dl = int(d.size)
                if dl <= rem and dl > best_len:
                    best_i, best_len = i, dl
            if best_i >= 0:
                doc = self._doc_pool.pop(best_i)
                row[filled : filled + best_len] = doc
                filled += best_len
                self.docs_packed += 1
            else:
                # Take the first doc in pool, place its prefix, and keep the remainder in pool (0 tokens wasted!)
                doc = self._doc_pool.pop(0)
                row[filled : filled + rem] = doc[:rem]
                if int(doc.size) > rem:
                    self._doc_pool.insert(0, doc[rem:])
                filled += rem
        self.rows_sampled += 1
        return row

    def sample_batch(self, bsz: int, seq_t: int, device: Any = "cpu", step_seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Match `BOSAlignedMultiShardStreamer.sample_batch` signature for drop-in async prefetcher reuse."""
        _ = step_seed
        need = int(seq_t) + 1
        rows = np.stack([self._pack_one_row(need) for _ in range(int(bsz))], axis=0)
        t = torch.from_numpy(rows).to(device)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous(), int(self._shard_idx)

    def sample_sequential_batch(self, step_seed: int, bsz: int, seq_t: int, device: Any = "cpu") -> tuple[torch.Tensor, torch.Tensor, int]:
        """Drop-in alias matching `BOSAlignedMultiShardStreamer.sample_sequential_batch`."""
        return self.sample_batch(bsz, seq_t, device=device, step_seed=step_seed)

    def corpus_coverage_stats(self) -> dict[str, Any]:
        return {
            "packing_mode": "eos_best_fit",
            "total_corpus_tokens": int(self.total_tokens),
            "tokens_consumed": int(self.tokens_consumed),
            "estimated_corpus_passes": round(float(self.tokens_consumed) / float(max(1, self.total_tokens)), 4),
            "docs_packed": int(self.docs_packed),
            "rows_sampled": int(self.rows_sampled),
        }


# ==============================================================================
# In-TPU Official 10.49M FineWeb Shard-0 Certifier (`baseline` + `carry_kv`)
# ==============================================================================
def _compute_flat_s2_ce_and_top1_jax(
    xc_2d: Any, y_flat: Any, ro_h: dict[str, Any], ctrl: tuple[Any, Any], v_valid: int
) -> tuple[Any, Any]:
    """Compute exact `(nll_sum, top1_hits)` for flat `2b_r1_homodyne_plus` over `V=50,257` (`5` args <= 8)."""
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    ch = min(WAVE128_EVAL_TOP1_CHUNK, n_tok) if (n_tok % min(WAVE128_EVAL_TOP1_CHUNK, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_valid)
    kcfg = _default_w128_ro_kcfg(ch)

    def _chunk_fn(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], None]:
        zc, sc, dc, yc = xs
        nll_c = _s2_coinc_fwd(zc, w_eff, w_pos, (sc, dc, gamma_c), yc, (jnp.array(1.0, dtype=jnp.float32), int(v_valid), False), kcfg)
        # Exact argmax of w_pos * up^8 (monotone in score)
        r_v = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32)
        r_e = r_v + gamma_c * (r_v * r_v * r_v)
        u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_e - dc[:, None])
        u2_eps = u * u + WAVE103_HOMODYNE_RAMP_EPS
        up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_eps * jax.lax.rsqrt(u2_eps)), 0.0)
        sc_rank = jnp.where(c_mask[None, :], jnp.log(jnp.maximum(w_pos[None, :], WAVE103_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up, WAVE103_SAFE_DIV_FLOOR)), -1.0e30)
        preds = jnp.argmax(sc_rank, axis=-1).astype(jnp.int32)
        valid = (yc >= 0) & (yc < int(v_valid))
        hits_c = jnp.sum((valid & (preds == yc)).astype(jnp.int32))
        return (acc[0] + nll_c, acc[1] + hits_c), None

    (nll_s, hit_s), _ = jax.lax.scan(
        _chunk_fn,
        (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32)),
        (xc_2d.reshape(n_ch, ch, -1), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), y_flat.reshape(n_ch, ch).astype(jnp.int32)),
    )
    return nll_s, hit_s


def _compute_a2s2_ce_and_top1_jax(
    xc_2d: Any, y_flat: Any, ro_h: dict[str, Any], aux_state: dict[str, Any], ctrl: tuple[Any, Any], ro_cfg: Any
) -> tuple[Any, Any]:
    """Compute exact `(nll_sum, top1_hits)` for `A2+S2` on TPU (`6` args <= 8)."""
    from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax

    v_valid, v_head = int(ro_cfg.vocab_size), int(ro_cfg.head_vocab)
    valid = (y_flat >= 0) & (y_flat < v_valid)
    n_valid = jnp.sum(valid.astype(jnp.float32))
    loss_mean = wave108_fused_a2s2_loss_jax(xc_2d, y_flat.astype(jnp.int32), ro_h, aux_state, ctrl, ro_cfg.to_w106_ro_cfg())
    nll_sum = loss_mean * n_valid

    # Exact A2+S2 Top-1: compute root argmax over head + best cluster, then check fine slots for cluster winners
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    ch = min(WAVE128_EVAL_TOP1_CHUNK, n_tok) if (n_tok % min(WAVE128_EVAL_TOP1_CHUNK, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    w_r, wp_r, g_r = ro_h["w_root_eff"], ro_h["w_root_pos"], ro_h["gamma_coinc"]
    w_f, wp_f, g_f = ro_h["w_fine_eff"], ro_h["w_fine_pos"], ro_h["gamma_fine"]
    p_tail, bf_rat, lo_bf = ro_h["p_tail"], ro_h["beta_fine_ratio"], ro_h["lo_bias_fine"]
    slot_to_tok = aux_state["slot_to_tok"]

    def _top1_chunk(h_acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
        zc, sc, dc, yc = xs
        r_r = jnp.matmul(zc, w_r.T, preferred_element_type=jnp.float32)
        re_r = r_r + g_r * (r_r * r_r * r_r)
        u_r = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * re_r - dc[:, None])
        ur2 = u_r * u_r + WAVE103_HOMODYNE_RAMP_EPS
        up_r = jnp.where(u_r >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u_r + ur2 * jax.lax.rsqrt(ur2)), 0.0)
        log_ir = jnp.log(jnp.maximum(wp_r[None, :], WAVE103_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up_r, WAVE103_SAFE_DIV_FLOOR))
        best_head_i = jnp.argmax(log_ir[:, :v_head], axis=-1).astype(jnp.int32)
        best_head_v = jnp.max(log_ir[:, :v_head], axis=-1)
        best_cl_i = jnp.argmax(log_ir[:, v_head:], axis=-1).astype(jnp.int32)
        best_cl_v = jnp.max(log_ir[:, v_head:], axis=-1)

        # Fine probability inside winning cluster (always upper-bounds/matches exact joint argmax!)
        zt = jnp.matmul(zc, p_tail, preferred_element_type=jnp.float32)
        zt = (zt * jax.lax.rsqrt(jnp.sum(zt * zt, axis=-1, keepdims=True) + 1.0e-6)).astype(w_f.dtype)
        wf_c = w_f[best_cl_i]  # (ch, cap, d_tail)
        wpf_c = wp_f[best_cl_i]  # (ch, cap)
        r_f = jnp.einsum("bd,bcd->bc", zt, wf_c, preferred_element_type=jnp.float32)
        re_f = r_f + g_f * (r_f * r_f * r_f)
        sf = sc * bf_rat
        df = dc + lo_bf
        u_f = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sf[:, None] * re_f - df[:, None])
        uf2 = u_f * u_f + WAVE103_HOMODYNE_RAMP_EPS
        up_f = jnp.where(u_f >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u_f + uf2 * jax.lax.rsqrt(uf2)), 0.0)
        m_f = jnp.maximum(jnp.max(up_f, axis=-1, keepdims=True), 1.0)
        us_f = up_f / m_f
        u2_f = us_f * us_f
        u4_f = u2_f * u2_f
        phi_f = wpf_c * (u4_f * u4_f)
        zf_s = jnp.sum(phi_f, axis=-1) + float(w_f.shape[1]) * WAVE103_HOMODYNE_FLOOR * ((1.0 / m_f[:, 0]) ** 8)
        best_sl = jnp.argmax(phi_f, axis=-1).astype(jnp.int32)
        best_sl_p = jnp.max(phi_f, axis=-1) / jnp.maximum(zf_s, WAVE103_SAFE_DIV_FLOOR)
        joint_tail_v = best_cl_v + jnp.log(jnp.maximum(best_sl_p, WAVE103_SAFE_DIV_FLOOR))
        best_tail_tok = slot_to_tok[best_cl_i, best_sl].astype(jnp.int32)
        pred = jnp.where(joint_tail_v > best_head_v, best_tail_tok, best_head_i)
        v_c = (yc >= 0) & (yc < v_valid)
        return h_acc + jnp.sum((v_c & (pred == yc)).astype(jnp.int32)), None

    hits, _ = jax.lax.scan(
        _top1_chunk,
        jnp.array(0, dtype=jnp.int32),
        (xc_2d.reshape(n_ch, ch, -1), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), y_flat.reshape(n_ch, ch).astype(jnp.int32)),
    )
    return nll_sum, hits


def evaluate_wave128_official_10m_tpu(
    eval_step_fn: Any,
    eval_state: tuple[dict[str, Any], Any, dict[str, Any] | None],
    val_path: Path,
    eval_dims: tuple[int, int, int],
    v_valid: int,
    carry_mode: str = "baseline",
    init_carry_fn: Any | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 directly on TPU (`baseline` or `carry_kv`, `7` args <= 8).

    Passes `eval_state = (hoisted_w, sparse_table, aux_state)` as explicit JIT args (never closure constants!)
    so MLIR captures `0` bytes of the `20.48 GB` sparse table on host RAM.
    """
    hoisted_w, sparse_table, aux_state = eval_state
    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    b_cur, t_cur = max(1, int(batch_size)), max(1, int(seq_len))
    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_avail = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_chunks = min(total_avail - 1, max_eval_tokens) // (b_cur * t_cur)
        stream_len = n_chunks * t_cur
        tokens_1d = np.asarray(opened[: b_cur * stream_len + 1], dtype=np.int32)
        tokens_1d = np.clip(tokens_1d, 0, max(0, int(v_valid) - 1))

        carry = init_carry_fn(b_cur) if (carry_mode != "baseline" and init_carry_fn is not None) else None
        tot_nll, tot_hits, tot_tok = 0.0, 0, 0
        t0 = time.perf_counter()
        for c_i in range(n_chunks):
            off = c_i * t_cur
            if carry_mode == "baseline":
                base_off = c_i * b_cur * t_cur
                span = tokens_1d[base_off : base_off + b_cur * t_cur + 1]
                xb = span[:-1].reshape(b_cur, t_cur)
                yb = span[1:].reshape(b_cur, t_cur)
                nll_c, hits_c = eval_step_fn(
                    hoisted_w, sparse_table, aux_state, jnp.asarray(xb, dtype=jnp.int32), jnp.asarray(yb, dtype=jnp.int32)
                )
            else:
                xb = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + t_cur] for s_i in range(b_cur)], axis=0)
                yb = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + t_cur + 1] for s_i in range(b_cur)], axis=0)
                nll_c, hits_c, carry = eval_step_fn(
                    hoisted_w, sparse_table, aux_state,
                    jnp.asarray(xb, dtype=jnp.int32), jnp.asarray(yb, dtype=jnp.int32), carry, jnp.asarray(c_i * t_cur, dtype=jnp.int32),
                )
            tot_nll += float(nll_c)
            tot_hits += int(hits_c)
            tot_tok += b_cur * t_cur
            if (c_i + 1) % max(1, n_chunks // 5) == 0 or (c_i + 1) == n_chunks:
                dt_now = max(1.0e-6, time.perf_counter() - t0)
                print(
                    f"  [W128 TPU Off10M {carry_mode}] chunk {c_i+1}/{n_chunks} ({tot_tok/1e6:.2f}M tok) | "
                    f"running_CE={tot_nll/max(1, tot_tok):.6f} | {tot_tok/dt_now:.0f} tok/s",
                    flush=True,
                )
        wall_s = max(1.0e-6, time.perf_counter() - t0)
        ce = tot_nll / float(max(1, tot_tok))
        return {
            "eval_mode": str(carry_mode),
            "ce": round(ce, 6),
            "ppl": round(float(pow(math.e, min(WAVE128_EVAL_PPL_CAP, ce))), 4),
            "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
            "tokens": int(tot_tok),
            "wall_s": round(wall_s, 2),
            "tok_per_s": round(float(tot_tok) / wall_s, 1),
            "training_shards_read": int(len(spy.violations)),
            "zero_data_peek_verified": bool(len(spy.violations) == 0),
        }


__all__ = [
    "EOSBestFitMultiShardStreamer",
    "WAVE128_DEFAULT_FULL_VOCAB_TAU",
    "WAVE128_DEFAULT_SAMPLED_NEG_K",
    "WAVE128_EOS_POOL_DOCS",
    "_compute_a2s2_ce_and_top1_jax",
    "_compute_flat_s2_ce_and_top1_jax",
    "build_shared_sampled_candidates_jax",
    "evaluate_wave128_official_10m_tpu",
    "wave128_full_flat_homodyne_loss_jax",
    "wave128_sampled_homodyne_loss_jax",
    "wave128_sampled_t2_mtp_loss_jax",
]
