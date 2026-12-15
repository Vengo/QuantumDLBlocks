"""Wave 81 Blackwell FP8 Linear Kernels, `<BOS>` Shard Packer, & RMS-Matched Schur Baton (`EXPERIMENT_PLAN_101.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 81` (`EXPERIMENT_PLAN_101.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while keeping `Wave 79` and `Wave 80` modules 100% frozen (Rule 6):

1. **Single-Pass Custom Autograd `float8_e4m3fn` Linear (`_FP8ScaledLinearFn`, Rule 9)**:
   - Uses dynamic tensor-wise `amax / 448.0` scaling and CuBLASLt `torch._scaled_mm` in forward
     (`1` FP8 GEMM, saving `1-byte` `x_fp8` and `w_fp8` activations) and computes both `grad_x` and
     `grad_w` in a single backward pass (`2` FP8 GEMMs, `bwd_scaled_mm / fwd_scaled_mm == 2.0 <= 3.0`).
   - Pads `lm_head` output rows from `50,257` (`50,257 % 16 = 1`) to `W81_PADDED_VOCAB_SIZE = 50,304`
     (`786 * 64 = 3,144 * 16`) for hardware Tensor-Core alignment while slicing `[:, :50257]` prior to
     `tanh` softcap and cross-entropy so $\\sum_{v=0}^{50,256} P(v) \\equiv 1.000000$ exact.
2. **Born-Amplitude Coordinate-RMS-Matched Schur Router (`RMSMatchedInAttentionSchurRouter`)**:
   - Replaces linear probability weights $(p, 1-p)$ (`p^2 + (1-p)^2 != 1`) with quantum Born amplitudes
     $(\\sqrt{p_{\\text{and}}}, \\sqrt{1 - p_{\\text{and}}})$ scaled by $\\sqrt{2 d_{\\text{head}}} = \\sqrt{32}$,
     guaranteeing exact squared Hilbert-norm conservation $\\|\\sqrt{p}\\psi_{\\text{AND}}\\|_2^2 +
     \\|\\sqrt{1-p}\\psi_{\\text{comp}}\\|_2^2 = 1$ and `O(1)` coordinate RMS matching `attn_flat`.
3. **9-Shard (`900M` Token) `<BOS>`-Aligned Streamer (`BOSAlignedMultiShardStreamer`)**:
   - Streams across all 9 cached `FineWeb` shards (`fineweb_train_000001..000009.bin`) with selectable
     `strided_legacy`, `bos_aligned_100pct` (`0%` mid-sentence prefix orphans), and `hybrid_50pct_bos`
     (balancing complete first-document prefixes with mid-sentence `pos=0` calibration for Shard-0 eval).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
    REPO_ROOT,
    VALID_FINEWEB_VOCAB_SIZE,
)
from .fused_bf16_four_compartment_baton_lab import normalize_complex_ket
from .wave77_baton_ladder_models import DEFAULT_W77_CE_CHUNK_TOKENS, DEFAULT_W77_LOGIT_SOFTCAP
from .wave77_quantum_routing_primitives import COMPLEX_HEAD_DIM
from .wave79_fused_schur_and_induction_baton import (
    DEFAULT_W78_MLP_EXPANSION,
    FusedUnifiedBatonConfig,
    InAttentionComplementarySchurRouter,
    build_wave79_mup_optimizers,
    zero_matrix_complementary_schur_probe_action,
)
from .wave80_wide_longctx_schur_baton import (
    W80_EVAL_VOCAB_CHUNK_TOKENS,
    Wave80ScaleVariantKind,
    Wave80WideAdapter,
    WideLongCtxSchurBatonLM,
    get_wave80_scale_spec,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_101.md Section 3)
# ==============================================================================
W81_PADDED_VOCAB_SIZE: int = 50304
W81_FP8_MAX_VAL: float = 448.0
W81_INV_FP8_MAX_VAL: float = 1.0 / 448.0
W81_FP8_SCALE_FLOOR: float = 1.0e-12
W81_FP8_ALIGN_MULTIPLE: int = 16
W81_SCHUR_COORD_RMS_SCALE: float = math.sqrt(float(2 * COMPLEX_HEAD_DIM))
W81_BOS_SCAN_LOOKAHEAD: int = 4096

FINEWEB_CACHE_DIR_900M: Path = REPO_ROOT / ".cache" / "fineweb_100M"
FINEWEB_TRAIN_SHARDS_900M: tuple[Path, ...] = tuple(
    FINEWEB_CACHE_DIR_900M / f"fineweb_train_{idx:06d}.bin" for idx in range(1, 10)
)

LinearPrecisionMode = Literal["bf16_unpadded", "bf16_padded", "fp8_lm_head", "fp8_head_and_mlp"]
PackingStrategyMode = Literal["strided_legacy", "bos_aligned_100pct", "hybrid_50pct_bos"]


def discover_available_fineweb_shards(
    max_shards: int = 9,
) -> tuple[Path, ...]:
    """Return existing `fineweb_train_000001..000009.bin` paths up to `max_shards` (`<= 8` args)."""
    found = [p for p in FINEWEB_TRAIN_SHARDS_900M[: max(1, int(max_shards))] if p.exists()]
    if not found:
        raise FileNotFoundError(f"No FineWeb training shards found in {FINEWEB_CACHE_DIR_900M}")
    return tuple(found)


# ==============================================================================
# Pillar 1: Rule-9 Single-Pass Custom Autograd `float8_e4m3fn` Linear Layer
# ==============================================================================
def _quantize_tensor_fp8_e4m3(x_2d: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize contiguous 2D tensor `x_2d` `(R, C)` to `(x_fp8, scale_fp32)` (`<= 8` args)."""
    x_c = x_2d.contiguous()
    scale = (x_c.abs().amax().float() * W81_INV_FP8_MAX_VAL).clamp_min(W81_FP8_SCALE_FLOOR)
    x_fp8 = (x_c.float() / scale).to(torch.float8_e4m3fn)
    return x_fp8, scale


class _FP8ScaledLinearFn(torch.autograd.Function):
    """Single-pass `float8_e4m3fn` CuBLASLt linear autograd kernel (`bwd/fwd _scaled_mm == 2.0`, Rule 9)."""

    @staticmethod
    def forward(ctx: Any, x_2d: Tensor, weight: Tensor) -> Tensor:
        x_fp8, sc_x = _quantize_tensor_fp8_e4m3(x_2d)
        w_fp8, sc_w = _quantize_tensor_fp8_e4m3(weight)
        out_bf16 = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=sc_x,
            scale_b=sc_w,
            out_dtype=torch.bfloat16,
        )
        ctx.save_for_backward(x_fp8, sc_x, w_fp8, sc_w)
        ctx.x_dtype = x_2d.dtype
        ctx.w_dtype = weight.dtype
        return out_bf16 if ctx.x_dtype == torch.bfloat16 else out_bf16.to(ctx.x_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        x_fp8, sc_x, w_fp8, sc_w = ctx.saved_tensors
        need_gx, need_gw = ctx.needs_input_grad
        if not (need_gx or need_gw):
            return None, None

        # Single quantization of grad_out reused for both grad_x and grad_w (Rule 9)
        g_fp8, sc_g = _quantize_tensor_fp8_e4m3(grad_out)

        grad_x: Tensor | None = None
        if need_gx:
            w_col = w_fp8.t().contiguous().t()
            gx_bf16 = torch._scaled_mm(
                g_fp8,
                w_col,
                scale_a=sc_g,
                scale_b=sc_w,
                out_dtype=torch.bfloat16,
            )
            grad_x = gx_bf16 if ctx.x_dtype == torch.bfloat16 else gx_bf16.to(ctx.x_dtype)

        grad_w: Tensor | None = None
        if need_gw:
            g_t_row = g_fp8.t().contiguous()
            x_col = x_fp8.t().contiguous().t()
            gw_bf16 = torch._scaled_mm(
                g_t_row,
                x_col,
                scale_a=sc_g,
                scale_b=sc_x,
                out_dtype=torch.bfloat16,
            )
            grad_w = gw_bf16 if ctx.w_dtype == torch.bfloat16 else gw_bf16.to(ctx.w_dtype)

        return grad_x, grad_w


def fp8_or_bf16_linear(x: Tensor, weight: Tensor, use_fp8: bool = True) -> Tensor:
    """Apply `_FP8ScaledLinearFn` when `(M, N, K)` are `16`-aligned on CUDA, else `F.linear` (`<= 8` args)."""
    k_dim = x.size(-1)
    n_dim = weight.size(0)
    m_rows = x.numel() // max(1, k_dim)
    can_fp8 = (
        bool(use_fp8)
        and x.is_cuda
        and m_rows >= W81_FP8_ALIGN_MULTIPLE
        and (m_rows % W81_FP8_ALIGN_MULTIPLE == 0)
        and (k_dim % W81_FP8_ALIGN_MULTIPLE == 0)
        and (n_dim % W81_FP8_ALIGN_MULTIPLE == 0)
    )
    if not can_fp8:
        return F.linear(x, weight)
    out_2d = _FP8ScaledLinearFn.apply(x.reshape(m_rows, k_dim), weight)
    return out_2d.view(*x.shape[:-1], n_dim)


class FP8CapableLinear(nn.Linear):
    """Drop-in `nn.Linear` subclass supporting Blackwell `float8_e4m3fn` Tensor-Core GEMMs."""

    def __init__(self, in_features: int, out_features: int, use_fp8: bool = True) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.use_fp8 = bool(use_fp8)

    def forward(self, input: Tensor) -> Tensor:
        return fp8_or_bf16_linear(input, self.weight, use_fp8=self.use_fp8)


# ==============================================================================
# Pillar 2: Born-Amplitude Coordinate-RMS-Matched Complementary Schur Router
# ==============================================================================
class RMSMatchedInAttentionSchurRouter(InAttentionComplementarySchurRouter):
    """Born-amplitude $(\\sqrt{p}, \\sqrt{1-p}) \\cdot \\sqrt{32}$ Complementary Schur router (`O(1)` RMS)."""

    def compute_even_odd_packets(
        self, attn_flat: Tensor, h_norm: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return RMS-matched `(even_pkt, odd_pkt, p_and, u_a_re, u_a_im, u_b_re, u_b_im)` (`<= 8` args)."""
        bsz, seq_len, _ = attn_flat.shape
        u_a_re, u_a_im = self._to_trace_unit_pair_beams(attn_flat, bsz, seq_len)
        u_b_re, u_b_im = self._to_trace_unit_pair_beams(self.partner_proj(h_norm), bsz, seq_len)

        pair_heads = attn_flat.view(
            bsz, seq_len, self.num_pairs, self.pair_rank, 2 * COMPLEX_HEAD_DIM
        ).float()
        mean_head = pair_heads.mean(dim=-2)
        psi_re, psi_im = normalize_complex_ket(
            mean_head[..., :COMPLEX_HEAD_DIM], mean_head[..., COMPLEX_HEAD_DIM:]
        )

        and_re, and_im, comp_re, comp_im, p_and = zero_matrix_complementary_schur_probe_action(
            u_a_re, u_a_im, u_b_re, u_b_im, psi_re, psi_im
        )
        and_u_re, and_u_im = normalize_complex_ket(and_re, and_im)
        comp_u_re, comp_u_im = normalize_complex_ket(comp_re, comp_im)
        amp_even = torch.sqrt(p_and.clamp(1.0e-6, 1.0)).unsqueeze(-1) * W81_SCHUR_COORD_RMS_SCALE
        amp_odd = (
            torch.sqrt((1.0 - p_and).clamp(1.0e-6, 1.0)).unsqueeze(-1) * W81_SCHUR_COORD_RMS_SCALE
        )
        even_pkt = amp_even * torch.cat([and_u_re, and_u_im], dim=-1)
        odd_pkt = amp_odd * torch.cat([comp_u_re, comp_u_im], dim=-1)
        return even_pkt, odd_pkt, p_and, u_a_re, u_a_im, u_b_re, u_b_im


# ==============================================================================
# Pillar 3: Cross-Window `<BOS>`-Aligned 9-Shard (`900M`) Streamer & Auditor
# ==============================================================================
class BOSAlignedMultiShardStreamer:
    """Zero-copy `uint16` memmap streamer over up to `900M` `FineWeb` tokens with `<BOS>` alignment."""

    def __init__(
        self,
        shard_paths: tuple[Path, ...] | None = None,
        packing_mode: PackingStrategyMode = "strided_legacy",
        max_streams: int = 128,
        bos_lookahead: int = W81_BOS_SCAN_LOOKAHEAD,
    ) -> None:
        self.shard_paths = shard_paths if shard_paths is not None else discover_available_fineweb_shards()
        self.packing_mode: PackingStrategyMode = packing_mode
        self.bos_lookahead = max(64, int(bos_lookahead))
        self.memmaps: list[np.memmap] = []
        self.shard_lengths: list[int] = []
        self.shard_offsets: list[int] = [0]
        for path in self.shard_paths:
            header = np.memmap(path, dtype=np.int32, mode="r", shape=(FINEWEB_HEADER_INT32_COUNT,))
            n_tok = int(header[2])
            mm = np.memmap(
                path,
                dtype=np.uint16,
                mode="r",
                offset=FINEWEB_HEADER_INT32_COUNT * 4,
                shape=(n_tok,),
            )
            self.memmaps.append(mm)
            self.shard_lengths.append(n_tok)
            self.shard_offsets.append(self.shard_offsets[-1] + n_tok)
        self.total_tokens: int = self.shard_offsets[-1]

        # Evenly spaced multi-stream cursors across the full multi-shard corpus for BOS packing
        n_st = max(1, int(max_streams))
        stride = max(4096, self.total_tokens // n_st)
        self.stream_stride: int = stride
        self.stream_cursors: list[int] = [(i * stride) % self.total_tokens for i in range(n_st)]
        self.stream_advances: list[int] = [0] * n_st
        self.bos_snapped_rows: int = 0
        self.total_sampled_rows: int = 0

    def corpus_coverage_stats(self) -> dict[str, Any]:
        """Report per-stream cursor advance and detect whether any stream has overtaken its neighbor."""
        n_st = max(1, len(self.stream_cursors))
        advs = self.stream_advances if len(self.stream_advances) == n_st else [0] * n_st
        tot_adv = int(sum(advs))
        max_adv = int(max(advs)) if advs else 0
        min_adv = int(min(advs)) if advs else 0
        stride = max(1, int(self.stream_stride))
        tot_tok = max(1, int(self.total_tokens))
        return {
            "total_corpus_tokens": int(self.total_tokens),
            "num_streams": n_st,
            "stream_stride_tokens": stride,
            "min_stream_advance_tokens": min_adv,
            "max_stream_advance_tokens": max_adv,
            "total_cursor_advance_tokens": tot_adv,
            "estimated_corpus_passes": round(float(tot_adv) / float(tot_tok), 4),
            "stream_overlap_detected": bool(max_adv > stride),
        }

    def _locate_shard_and_pos(self, global_pos: int) -> tuple[int, int]:
        """Map `global_pos` to `(shard_idx, local_pos)` (`<= 8` args)."""
        g_wrapped = int(global_pos) % max(1, self.total_tokens)
        for s_idx, length in enumerate(self.shard_lengths):
            start = self.shard_offsets[s_idx]
            if g_wrapped < start + length:
                return s_idx, g_wrapped - start
        return len(self.shard_lengths) - 1, 0

    def _fetch_one_row(self, cursor: int, seq_len: int, snap_to_bos: bool) -> tuple[np.ndarray, int, int]:
        """Fetch `(row_tokens_len_T_plus_1, next_cursor, shard_idx)` (`<= 8` args)."""
        need = int(seq_len) + 1
        s_idx, local_pos = self._locate_shard_and_pos(cursor)
        mm = self.memmaps[s_idx]
        if local_pos + need + self.bos_lookahead >= len(mm):
            s_idx = (s_idx + 1) % len(self.memmaps)
            mm = self.memmaps[s_idx]
            local_pos = 0

        shift = 0
        if snap_to_bos and int(mm[local_pos]) != FINEWEB_BOS_TOKEN_ID:
            scan_end = min(len(mm) - need, local_pos + self.bos_lookahead)
            if scan_end > local_pos:
                hits = np.flatnonzero(mm[local_pos:scan_end] == FINEWEB_BOS_TOKEN_ID)
                if len(hits) > 0:
                    shift = int(hits[0])

        start = min(local_pos + shift, len(mm) - need)
        arr = np.asarray(mm[start : start + need], dtype=np.int64)
        next_global = self.shard_offsets[s_idx] + start + int(seq_len)
        return arr, next_global, s_idx

    def sample_sequential_batch(
        self,
        step_idx: int,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, int]:
        """Fetch `(x_batch, y_batch, shard_idx)` under configured `packing_mode` (`<= 8` args)."""
        bsz = int(batch_size)
        seq_t = int(seq_len)
        if self.packing_mode == "strided_legacy":
            tokens_per_step = bsz * seq_t
            span = bsz * (seq_t + 1)
            s_idx, local_pos = self._locate_shard_and_pos(step_idx * tokens_per_step)
            mm = self.memmaps[s_idx]
            local_pos = max(0, min(local_pos, len(mm) - span - 1))
            raw = np.asarray(mm[local_pos : local_pos + span], dtype=np.int64)
            chunk = torch.from_numpy(raw).view(bsz, seq_t + 1).to(device, non_blocking=True)
            self.total_sampled_rows += bsz
            self.bos_snapped_rows += int((chunk[:, 0] == FINEWEB_BOS_TOKEN_ID).sum().item())
            return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous(), s_idx

        n_streams = max(1, len(self.stream_cursors))
        if len(self.stream_advances) != n_streams:
            self.stream_advances = [0] * n_streams

        rows = np.empty((bsz, seq_t + 1), dtype=np.int64)
        primary_shard = 0
        bos_cutoff = bsz if self.packing_mode == "bos_aligned_100pct" else (bsz // 2)
        tot_tok = max(1, int(self.total_tokens))
        for b in range(bsz):
            snap = b < bos_cutoff
            c_idx = int(self.total_sampled_rows) % n_streams
            prev_cur = int(self.stream_cursors[c_idx])
            row_arr, next_cur, s_idx = self._fetch_one_row(prev_cur, seq_t, snap)
            rows[b] = row_arr
            next_wrapped = int(next_cur) % tot_tok
            self.stream_cursors[c_idx] = next_wrapped
            self.stream_advances[c_idx] += (next_wrapped - prev_cur) % tot_tok
            if b == 0:
                primary_shard = s_idx
            if int(row_arr[0]) == FINEWEB_BOS_TOKEN_ID:
                self.bos_snapped_rows += 1
            self.total_sampled_rows += 1

        chunk = torch.from_numpy(rows).to(device, non_blocking=True)
        return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous(), primary_shard


def audit_fineweb_shard_bos_truncation_stats(
    shard_paths: tuple[Path, ...],
    seq_lens: tuple[int, ...] = (512, 1024, 2048),
    sample_tokens_per_shard: int = 4_194_304,
) -> dict[str, Any]:
    """Measure document-length quantiles & mid-document prefix orphan rates across `seq_lens` (`<= 8` args)."""
    doc_lengths: list[int] = []
    per_seq_stats: dict[str, dict[str, float]] = {
        f"T={t}": {"windows": 0.0, "starts_at_bos": 0.0, "orphan_prefix_tokens": 0.0, "total_tokens": 0.0}
        for t in seq_lens
    }

    for path in shard_paths:
        header = np.memmap(path, dtype=np.int32, mode="r", shape=(FINEWEB_HEADER_INT32_COUNT,))
        n_tok = min(int(header[2]), int(sample_tokens_per_shard))
        mm = np.memmap(
            path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4, shape=(n_tok,)
        )
        arr = np.asarray(mm[:n_tok], dtype=np.uint16)
        bos_idx = np.flatnonzero(arr == FINEWEB_BOS_TOKEN_ID)
        if len(bos_idx) >= 2:
            diffs = np.diff(bos_idx)
            doc_lengths.extend(int(d) for d in diffs[:20_000])

        for seq_t in seq_lens:
            n_win = n_tok // seq_t
            if n_win <= 0:
                continue
            win = arr[: n_win * seq_t].reshape(n_win, seq_t)
            is_bos = win == FINEWEB_BOS_TOKEN_ID
            starts_bos = int(is_bos[:, 0].sum())
            has_any_bos = is_bos.any(axis=1)
            first_bos_pos = np.where(has_any_bos, is_bos.argmax(axis=1), seq_t)
            orphan_toks = int(first_bos_pos.sum())

            rec = per_seq_stats[f"T={seq_t}"]
            rec["windows"] += float(n_win)
            rec["starts_at_bos"] += float(starts_bos)
            rec["orphan_prefix_tokens"] += float(orphan_toks)
            rec["total_tokens"] += float(n_win * seq_t)

    d_np = np.asarray(doc_lengths, dtype=np.float64) if doc_lengths else np.asarray([512.0])
    window_summary: dict[str, Any] = {}
    for key, rec in per_seq_stats.items():
        w_cnt = max(1.0, rec["windows"])
        t_cnt = max(1.0, rec["total_tokens"])
        window_summary[key] = {
            "num_windows_audited": int(rec["windows"]),
            "pct_windows_starting_mid_doc": round(100.0 * (1.0 - rec["starts_at_bos"] / w_cnt), 3),
            "pct_windows_starting_at_bos": round(100.0 * (rec["starts_at_bos"] / w_cnt), 3),
            "pct_tokens_in_orphan_leading_fragment": round(
                100.0 * (rec["orphan_prefix_tokens"] / t_cnt), 3
            ),
        }

    return {
        "num_shards_audited": len(shard_paths),
        "sample_tokens_per_shard": int(sample_tokens_per_shard),
        "doc_length_tokens": {
            "count": int(d_np.size),
            "mean": round(float(d_np.mean()), 2),
            "p25": round(float(np.percentile(d_np, 25)), 1),
            "p50_median": round(float(np.percentile(d_np, 50)), 1),
            "p75": round(float(np.percentile(d_np, 75)), 1),
            "p90": round(float(np.percentile(d_np, 90)), 1),
            "p99": round(float(np.percentile(d_np, 99)), 1),
            "pct_docs_gt_512": round(float(100.0 * (d_np > 512).mean()), 2),
            "pct_docs_gt_1024": round(float(100.0 * (d_np > 1024).mean()), 2),
        },
        "strided_window_orphan_rates": window_summary,
    }


# ==============================================================================
# Pillar 4: `Wave81AcceleratedBatonLM` & Dynamic-Batch / Step-Size Adapter
# ==============================================================================
@dataclass(frozen=True)
class Wave81AcceleratedConfig:
    """Frozen configuration for `Wave81AcceleratedBatonLM` (`<= 8` fields, Rule 2)."""

    base_variant: Wave80ScaleVariantKind = Wave80ScaleVariantKind.S2_D384_6L_T1024
    precision_mode: LinearPrecisionMode = "fp8_head_and_mlp"
    rms_matched_schur: bool = True
    compile_backbone: bool = True
    num_layers_override: int | None = None
    logit_softcap: float = DEFAULT_W77_LOGIT_SOFTCAP


def _softcap_padded_scatter_ce_chunk(
    x_c: Tensor,
    w_head: Tensor,
    uni_bias: Tensor,
    copy_idx_c: Tensor,
    copy_lo_c: Tensor,
    targets_c: Tensor,
    softcap: float,
    use_fp8_head: bool,
) -> Tensor:
    """Chunk step projecting `(B_c, T, D) -> 50,304` (FP8/BF16) then slicing `:50,257` (`<= 8` args)."""
    raw_pad = fp8_or_bf16_linear(x_c, w_head, use_fp8=use_fp8_head)
    lg = raw_pad[..., :VALID_FINEWEB_VOCAB_SIZE] + uni_bias
    lg = lg.scatter_add(dim=-1, index=copy_idx_c, src=copy_lo_c.to(lg.dtype))
    capped = softcap * torch.tanh(lg.float() * (1.0 / softcap))
    return F.cross_entropy(capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE), targets_c.reshape(-1))


class Wave81AcceleratedBatonLM(WideLongCtxSchurBatonLM):
    """`Wave 81` Quantum Schur Baton LM with `50,304`-aligned FP8/BF16 GEMMs & RMS-matched Schur."""

    def __init__(self, cfg: FusedUnifiedBatonConfig, w81_cfg: Wave81AcceleratedConfig) -> None:
        super().__init__(cfg)
        self.w81_cfg = w81_cfg
        self.precision_mode: LinearPrecisionMode = w81_cfg.precision_mode
        self.use_fp8_head = w81_cfg.precision_mode in ("fp8_lm_head", "fp8_head_and_mlp")
        self.use_fp8_mlp = w81_cfg.precision_mode == "fp8_head_and_mlp"

        head_vocab = (
            VALID_FINEWEB_VOCAB_SIZE
            if w81_cfg.precision_mode == "bf16_unpadded"
            else W81_PADDED_VOCAB_SIZE
        )
        self.lm_head = FP8CapableLinear(self.real_dim, head_vocab, use_fp8=self.use_fp8_head)
        nn.init.zeros_(self.lm_head.weight)

        init_std = 0.5 / math.sqrt(float(self.real_dim))
        hidden = DEFAULT_W78_MLP_EXPANSION * self.real_dim
        for blk in self.blocks:
            if w81_cfg.rms_matched_schur and blk.in_attn_schur is not None:
                blk.in_attn_schur = RMSMatchedInAttentionSchurRouter(real_dim=self.real_dim)
            if self.use_fp8_mlp:
                blk.mlp_up = FP8CapableLinear(self.real_dim, hidden, use_fp8=True)
                blk.mlp_phase_gate = FP8CapableLinear(self.real_dim, hidden, use_fp8=True)
                blk.mlp_down = FP8CapableLinear(hidden, self.real_dim, use_fp8=True)
                nn.init.normal_(blk.mlp_up.weight, std=init_std)
                nn.init.normal_(blk.mlp_phase_gate.weight, std=init_std)
                nn.init.zeros_(blk.mlp_down.weight)

    def enable_compilation(self) -> None:
        """Compile pure trunk; keep `_FP8ScaledLinearFn` chunk step eager-dispatched on CuBLASLt."""
        if self._compiled_trunk_fn is None:
            self._compiled_trunk_fn = torch.compile(self._run_unet_blocks_pure, dynamic=False)
        if not self.use_fp8_head and self._compiled_ce_chunk_fn is None:
            self._compiled_ce_chunk_fn = torch.compile(
                _softcap_padded_scatter_ce_chunk, dynamic=False
            )

    def _project_valid_vocab_logits(self, x_feat: Tensor) -> Tensor:
        """Project `x_feat` `(..., D)` through `lm_head` and slice `:50,257` (`<= 8` args)."""
        raw = fp8_or_bf16_linear(x_feat, self.lm_head.weight, use_fp8=self.use_fp8_head)
        return raw[..., :VALID_FINEWEB_VOCAB_SIZE]

    def compute_logits(self, idx: Tensor, x_final: Tensor, copy_log_odds: Tensor) -> Tensor:
        """Compute exact `(B, T, 50257)` softcapped logits with `50,304` Tensor-Core alignment."""
        bsz, seq_len = idx.shape
        uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_final.dtype)
        uni_log_p = torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9)).to(
            x_final.dtype
        )
        base_logits = self._project_valid_vocab_logits(x_final) + uni_scale * uni_log_p.view(
            1, 1, -1
        )
        copy_index = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        combined = base_logits.scatter_add(
            dim=-1, index=copy_index, src=copy_log_odds.to(base_logits.dtype)
        )
        cap = float(self.cfg.logit_softcap)
        return cap * torch.tanh(combined.float() * (1.0 / cap))

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        idx: Tensor,
        targets: Tensor,
        max_chunk_tokens: int = W80_EVAL_VOCAB_CHUNK_TOKENS,
    ) -> tuple[float, int, int]:
        """Evaluate exact `50,257`-vocab NLL sum & Top-1 count in `<= 4,096`-token slices (`<= 8` args)."""
        was_train = self.training
        self.eval()
        bsz, seq_len = idx.shape
        amp_on = idx.is_cuda
        with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on):
            x_final, copy_log_odds, _, _ = self.encode_trunk_features(idx, targets_for_mtp=None)
            uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_final.dtype)
            uni_bias = uni_scale * (
                torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9))
                .to(x_final.dtype)
                .view(1, 1, -1)
            )

        copy_index = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        chunk_b = max(1, int(max_chunk_tokens) // max(1, seq_len))
        cap = float(self.cfg.logit_softcap)

        sum_nll = 0.0
        top1_ok = 0
        for b0 in range(0, bsz, chunk_b):
            b1 = min(bsz, b0 + chunk_b)
            with torch.amp.autocast(
                device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on
            ):
                lg = self._project_valid_vocab_logits(x_final[b0:b1]) + uni_bias
                lg = lg.scatter_add(
                    dim=-1, index=copy_index[b0:b1], src=copy_log_odds[b0:b1].to(lg.dtype)
                )
            capped = cap * torch.tanh(lg.float() * (1.0 / cap))
            tgt_c = targets[b0:b1]
            sum_nll += float(
                F.cross_entropy(
                    capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE),
                    tgt_c.reshape(-1),
                    reduction="sum",
                ).item()
            )
            top1_ok += int((capped.argmax(dim=-1) == tgt_c).sum().item())

        if was_train:
            self.train()
        return sum_nll, top1_ok, int(targets.numel())

    def compute_masked_query_logits(self, idx: Tensor, query_mask: Tensor) -> Tensor:
        """Compute `(N_query, 50257)` softcapped logits at `query_mask` (`<= 8` args)."""
        x_final, copy_log_odds, _, _ = self.encode_trunk_features(idx, targets_for_mtp=None)
        b_idx, t_idx = query_mask.nonzero(as_tuple=True)
        x_q = x_final[b_idx, t_idx]
        copy_lo_q = copy_log_odds[b_idx, t_idx]
        src_idx_q = idx[b_idx]

        uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_q.dtype)
        uni_log_p = (
            torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9))
            .to(x_q.dtype)
            .unsqueeze(0)
        )
        base_q = F.linear(x_q, self.lm_head.weight[:, :])[
            :, :VALID_FINEWEB_VOCAB_SIZE
        ] + uni_scale * uni_log_p
        combined_q = base_q.scatter_add(dim=-1, index=src_idx_q, src=copy_lo_q.to(base_q.dtype))
        cap = float(self.cfg.logit_softcap)
        return cap * torch.tanh(combined_q.float() * (1.0 / cap))

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        ingest_online: bool = False,
        return_logits: bool = False,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Execute chunked FP8/BF16 training or evaluation pass (`<= 8` args)."""
        bsz, seq_len = idx.shape
        x_final, copy_log_odds, _, mtp_aux_loss = self.encode_trunk_features(
            idx, targets_for_mtp=targets if self.training else None
        )
        if return_logits or targets is None:
            logits = self.compute_logits(idx, x_final, copy_log_odds)
            loss: Tensor | None = None
            if targets is not None:
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                loss = ce + mtp_aux_loss if mtp_aux_loss is not None else ce
            if ingest_online:
                self.ingest_online_unigram_batch(idx)
            return logits, loss

        chunk_b = max(1, DEFAULT_W77_CE_CHUNK_TOKENS // max(1, seq_len))
        uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_final.dtype)
        uni_bias = uni_scale * (
            torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9))
            .to(x_final.dtype)
            .view(1, 1, -1)
        )
        copy_index = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        ce_fn = (
            self._compiled_ce_chunk_fn
            if (self._compiled_ce_chunk_fn is not None and idx.is_cuda and not self.use_fp8_head)
            else _softcap_padded_scatter_ce_chunk
        )

        chunk_losses: list[Tensor] = []
        for b0 in range(0, bsz, chunk_b):
            b1 = min(bsz, b0 + chunk_b)
            ce_c = ce_fn(
                x_final[b0:b1],
                self.lm_head.weight,
                uni_bias,
                copy_index[b0:b1],
                copy_log_odds[b0:b1],
                targets[b0:b1],
                float(self.cfg.logit_softcap),
                self.use_fp8_head,
            )
            chunk_losses.append(ce_c * float(b1 - b0))

        total_ce = torch.stack(chunk_losses).sum() / float(bsz)
        total_loss = total_ce + mtp_aux_loss if mtp_aux_loss is not None else total_ce
        if ingest_online:
            self.ingest_online_unigram_batch(idx)
        return None, total_loss


class Wave81ScheduledBatchAdapter(Wave80WideAdapter):
    """`Wave 81` adapter adding tunable `lr_scale` & dynamic batch-size LR scaling (`<= 8` args)."""

    def __init__(
        self,
        key: str,
        label: str,
        model: Wave81AcceleratedBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 8,
        use_wsd_schedule: bool = False,
        lr_scale: float = 1.0,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            micro_batch_size=micro_batch_size,
            use_wsd_schedule=use_wsd_schedule,
        )
        self.accel_model = model
        self.lr_scale = float(lr_scale)
        self.dynamic_batch_lr_scale: float = 1.0

    def _prepare_step_optimizers(self, step: int, total_steps: int) -> float:
        """Apply `schedule_mult * lr_scale * dynamic_batch_lr_scale` to all optimizer groups."""
        sched_mult = self._compute_lr_multiplier(step, total_steps)
        eff_mult = sched_mult * self.lr_scale * self.dynamic_batch_lr_scale
        for opt, base_group_lrs in zip(self.optimizers, self.base_lrs):
            for pg, base_lr in zip(opt.param_groups, base_group_lrs):
                pg["lr"] = base_lr * eff_mult
            opt.zero_grad(set_to_none=True)
        return eff_mult


def build_wave81_accelerated_adapter(
    w81_cfg: Wave81AcceleratedConfig,
    device: torch.device,
    seed: int = 1337,
    use_wsd_schedule: bool = False,
    lr_scale: float = 1.0,
    micro_batch_override: int | None = None,
    warmup_steps_override: int | None = None,
) -> Wave81ScheduledBatchAdapter:
    """Instantiate `Wave81AcceleratedBatonLM` + `StiefelMuon`/`Adam` cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    spec = get_wave80_scale_spec(w81_cfg.base_variant)
    n_layers = (
        int(w81_cfg.num_layers_override)
        if w81_cfg.num_layers_override is not None
        else spec.num_layers
    )
    mb = int(micro_batch_override) if micro_batch_override is not None else spec.micro_batch_size

    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=spec.complex_dim,
        num_layers=n_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=w81_cfg.compile_backbone,
        logit_softcap=w81_cfg.logit_softcap,
    )
    model = Wave81AcceleratedBatonLM(fused_cfg, w81_cfg).to(device)
    if w81_cfg.compile_backbone and device.type == "cuda":
        model.enable_compilation()

    default_warmup = 200 if use_wsd_schedule else 40
    warmup = int(warmup_steps_override) if warmup_steps_override is not None else default_warmup
    opts = build_wave79_mup_optimizers(model, warmup_steps=warmup)
    schur_tag = "RMSSchur" if w81_cfg.rms_matched_schur else "LinSchur"
    key = f"w81_{spec.variant.value}_{w81_cfg.precision_mode}_{schur_tag.lower()}"
    label = (
        f"W81 {spec.num_layers if w81_cfg.num_layers_override is None else n_layers}L "
        f"d={spec.complex_dim} T={spec.seq_len} ({w81_cfg.precision_mode}, {schur_tag}, lr={lr_scale:.2f}x)"
    )
    return Wave81ScheduledBatchAdapter(
        key=key,
        label=label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=mb,
        use_wsd_schedule=use_wsd_schedule,
        lr_scale=lr_scale,
    )
