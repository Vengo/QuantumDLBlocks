"""Option 2 Density-Matrix Readouts: Rule-9 Chunked Flat Born & Coarse-Code DAG (`EXPERIMENT_PLAN_134.md`).

When to Use This Building Block:
- Use `Option2ChunkedFlatBornReadout` for full-vocabulary `512`-token-sliced tied Born readout
  backed by the Rule-9 single-pass `_Option2ChunkedBornCEFn` custom `torch.autograd.Function`.
- Use `Option2CoarseBornDAGReadout` for 2-step `16x16` Stiefel unitary routing to `K = 256` coarse
  codes, `m = 4` routed candidate buckets per token, and aux-loss-free load-balancing bias `b_bal`
  refreshed every `N = 250` steps without reading training data.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_134.md` / `SPEC.md §3.4(5)`):
- Keeps peak readout VRAM well within `16 GB` on RTX 5060 Ti by synthesizing `W_vocab` (`bf16`)
  in `4,096`-vocab checkpointed chunks, executing `_Option2ChunkedBornCEFn` eagerly outside
  `torch.compile` (`bwd_bmm/fwd_bmm <= 3.05`, `bwd_pow/fwd_pow <= 1.05`), and avoiding full
  `(B*T, 50257)` materialization during both training and `10,485,760`-token Shard-0 evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .option2_density_highway import (
    OPTION2_EPS_NORM,
    OPTION2_IGNORE_INDEX,
    OPTION2_INV_NUM_PACKETS,
    OPTION2_NUM_PACKETS,
    OPTION2_PACKET_DIM,
    OPTION2_PURE_ALPHA_RAW_INIT,
    OPTION2_VOCAB_CHUNK_SIZE,
    Option2Layer0DensityEmbedding,
    build_isometric_mask_tensors,
    init_complex_unitary_pair_fp32,
    unpack_hermitian_isometric_with_masks,
)
from .option2_hybrid_nonlinearities import OPTION2_HYBRID_BETA_INIT

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md & SPEC.md §3.4(5)
# ==============================================================================
OPTION2_READOUT_SLICE_TOKENS: int = 512
OPTION2_DAG_SLICE_TOKENS: int = 256
OPTION2_DAG_NUM_CODES: int = 256
OPTION2_DAG_SIDE_CODES: int = 16
OPTION2_DAG_TOP_M: int = 4
OPTION2_DAG_REFRESH_EVERY: int = 250
OPTION2_DAG_BAL_STEP: float = 0.01
OPTION2_DAG_BAL_CLAMP: float = 0.10
OPTION2_DAG_MAX_CAP_MULT: int = 2


@dataclass(frozen=True)
class _ChunkedBornMeta:
    """Non-tensor metadata bundled for `_Option2ChunkedBornCEFn.forward` (`<= 8` args, Rule 2)."""

    strategy: Any
    slice_tokens: int
    has_povm: bool


class _Option2ChunkedBornCEFn(torch.autograd.Function):
    """Rule-9 single-pass `512`-token sliced tied Born CE autograd function (`<= 10` saved tensors)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_flat: Tensor,
        w_vocab: Tensor,
        targets_flat: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor,
        meta: _ChunkedBornMeta,
    ) -> Tensor:
        """Compute mean NLL across `512`-token slices (`1` `bmm` per slice, zero full-vocab logits)."""
        n_tok = x_flat.size(0)
        slice_sz = max(1, int(meta.slice_tokens))
        w_t = w_vocab.t().unsqueeze(0)
        povm_arg = povm_theta if meta.has_povm else None

        total_nll = x_flat.new_zeros((), dtype=torch.float32)
        valid_count = 0
        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            x_s = x_flat[s0:s1]
            t_s = targets_flat[s0:s1]
            score_s = torch.bmm(x_s.unsqueeze(0), w_t).squeeze(0).float() * OPTION2_INV_NUM_PACKETS
            nll_s, valid_mask_s = meta.strategy.chunked_readout_slice_loss(
                score_s, t_s, scale_param, povm_arg
            )
            total_nll = total_nll + nll_s
            valid_count += int(valid_mask_s.sum().item())

        denom = float(max(1, valid_count))
        ctx.save_for_backward(x_flat, w_vocab, targets_flat, scale_param, povm_theta)
        ctx.strategy = meta.strategy
        ctx.slice_tokens = slice_sz
        ctx.has_povm = bool(meta.has_povm)
        ctx.valid_denom = denom
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        """Compute all input gradients in a single `512`-token slice loop (`<= 3` `bmm` per slice)."""
        x_flat, w_vocab, targets_flat, scale_param, povm_theta = ctx.saved_tensors
        n_tok = x_flat.size(0)
        slice_sz = int(ctx.slice_tokens)
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[3])
        need_povm = bool(ctx.has_povm and ctx.needs_input_grad[4])

        grad_per_tok = grad_output.float() / float(ctx.valid_denom)
        grad_x = torch.empty_like(x_flat) if need_x else None
        grad_w = torch.zeros_like(w_vocab, dtype=torch.float32) if need_w else None
        grad_scale = torch.zeros((), device=scale_param.device, dtype=torch.float32) if need_scale else None

        if need_povm or ctx.has_povm:
            povm_w, dw_dtheta = ctx.strategy.povm_weights_and_grad(povm_theta)
        else:
            povm_w, dw_dtheta = None, None
        grad_povm_w = torch.zeros_like(povm_theta, dtype=torch.float32) if need_povm else None

        w_t = w_vocab.t().unsqueeze(0)
        w_u = w_vocab.unsqueeze(0)
        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            x_s = x_flat[s0:s1]
            t_s = targets_flat[s0:s1]
            score_s = torch.bmm(x_s.unsqueeze(0), w_t).squeeze(0).float() * OPTION2_INV_NUM_PACKETS
            g_score_s, g_scale_s, g_pw_s = ctx.strategy.chunked_readout_slice_grad(
                score_s,
                t_s,
                scale_param,
                povm_w if need_povm else povm_w,
                grad_per_tok,
                need_scale,
            )
            g_score_bf16 = (g_score_s * OPTION2_INV_NUM_PACKETS).to(dtype=x_flat.dtype)
            if grad_x is not None:
                grad_x[s0:s1] = torch.bmm(g_score_bf16.unsqueeze(0), w_u).squeeze(0)
            if grad_w is not None:
                grad_w.add_(torch.bmm(g_score_bf16.t().unsqueeze(0), x_s.unsqueeze(0)).squeeze(0).float())
            if grad_scale is not None and g_scale_s is not None:
                grad_scale.add_(g_scale_s)
            if grad_povm_w is not None and g_pw_s is not None:
                grad_povm_w.add_(g_pw_s)

        if grad_scale is not None and hasattr(ctx.strategy, "effective_readout_scale_grad_factor"):
            grad_scale = grad_scale * ctx.strategy.effective_readout_scale_grad_factor(scale_param)
        grad_povm = (grad_povm_w * dw_dtheta).to(dtype=povm_theta.dtype) if (grad_povm_w is not None and dw_dtheta is not None) else None
        grad_w_out = grad_w.to(dtype=w_vocab.dtype) if grad_w is not None else None
        grad_scale_out = grad_scale.to(dtype=scale_param.dtype) if grad_scale is not None else None
        return grad_x, grad_w_out, None, grad_scale_out, grad_povm, None


class Option2ChunkedFlatBornReadout(nn.Module):
    """Tied `512`-token sliced Born readout backed by `_Option2ChunkedBornCEFn`."""

    def __init__(
        self,
        strategy: Any,
        valid_vocab_size: int = 50257,
        slice_tokens: int = OPTION2_READOUT_SLICE_TOKENS,
        vocab_chunk_size: int = OPTION2_VOCAB_CHUNK_SIZE,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.valid_vocab_size = int(valid_vocab_size)
        self.slice_tokens = int(slice_tokens)
        self.vocab_chunk_size = int(vocab_chunk_size)
        self._eval_w_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None

        if strategy.mode == "hybrid":
            self.readout_beta: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION2_HYBRID_BETA_INIT, dtype=torch.float32)
            )
            self.register_parameter("alpha_raw", None)
            self.register_parameter("povm_theta", None)
        else:
            self.register_parameter("readout_beta", None)
            self.alpha_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION2_PURE_ALPHA_RAW_INIT, dtype=torch.float32)
            )
            self.povm_theta: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.valid_vocab_size, dtype=torch.float32)
            )

    def _active_scale_param(self) -> Tensor:
        assert self.readout_beta is not None or self.alpha_raw is not None
        return self.readout_beta if self.readout_beta is not None else self.alpha_raw  # type: ignore[return-value]

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Option2Layer0DensityEmbedding) -> None:
        """Hoist `(V_act, 2048)` `bf16` vocab table once outside chunked Shard-0 validation loops."""
        self._eval_w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        if self.povm_theta is not None:
            self._eval_povm_w = self.strategy.povm_weights_from_theta(self.povm_theta).float()
        else:
            self._eval_povm_w = None

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Clear cached hoisted eval tables after parameter updates."""
        self._eval_w_vocab = None
        self._eval_povm_w = None

    def forward_loss(
        self,
        x_packed: Tensor,
        targets: Tensor,
        embed: Option2Layer0DensityEmbedding,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute tied chunked Born NLL loss without materializing `(B*T, V)` logits."""
        w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        x_flat = x_packed.reshape(-1, x_packed.size(-2) * x_packed.size(-1))
        targets_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        has_povm = self.povm_theta is not None
        povm_arg = self.povm_theta if self.povm_theta is not None else scale_param.new_empty(0)
        meta = _ChunkedBornMeta(strategy=self.strategy, slice_tokens=self.slice_tokens, has_povm=has_povm)
        loss = _Option2ChunkedBornCEFn.apply(x_flat, w_vocab, targets_flat, scale_param, povm_arg, meta)
        aux = {"readout_scale": self.strategy.effective_readout_scale(scale_param.detach())}
        return loss, aux

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        x_packed: Tensor,
        targets: Tensor,
        embed: Option2Layer0DensityEmbedding,
    ) -> tuple[float, float, int]:
        """Evaluate exact NLL sum and Top-1 hits over `512`-token slices across `valid_vocab_size`."""
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != x_packed.device:
            w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        povm_w = (
            self._eval_povm_w
            if (self._eval_povm_w is not None and self._eval_povm_w.device == x_packed.device)
            else (
                self.strategy.povm_weights_from_theta(self.povm_theta).float()
                if self.povm_theta is not None
                else None
            )
        )
        x_flat = x_packed.reshape(-1, x_packed.size(-2) * x_packed.size(-1))
        t_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        w_t = w_vocab.t().unsqueeze(0)

        nll_total = 0.0
        hits_total = 0.0
        tok_total = 0
        n_tok = x_flat.size(0)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            score_s = torch.bmm(x_flat[s0:s1].unsqueeze(0), w_t).squeeze(0).float() * OPTION2_INV_NUM_PACKETS
            nll_s, hits_s, cnt_s = self.strategy.chunked_readout_slice_eval(
                score_s, t_flat[s0:s1], scale_param, povm_w
            )
            nll_total += float(nll_s.item())
            hits_total += float(hits_s.item())
            tok_total += int(cnt_s.item())
        return nll_total, hits_total, tok_total


class Option2CoarseBornDAGReadout(nn.Module):
    """2-step `16x16` Stiefel unitary router to `K=256` buckets, `m=4` candidates, & `b_bal` refresh."""

    vocab_to_code: Tensor
    bucket_tokens: Tensor
    bucket_mask: Tensor
    bucket_sizes: Tensor
    b_bal: Tensor
    route_counts: Tensor
    unpack_re_half: Tensor
    unpack_im_low: Tensor

    def __init__(
        self,
        strategy: Any,
        valid_vocab_size: int = 50257,
        num_codes: int = OPTION2_DAG_NUM_CODES,
        top_m: int = OPTION2_DAG_TOP_M,
        refresh_every: int = OPTION2_DAG_REFRESH_EVERY,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.valid_vocab_size = int(valid_vocab_size)
        self.num_packets = OPTION2_NUM_PACKETS
        self.packet_dim = OPTION2_PACKET_DIM
        self.num_codes = int(num_codes)
        self.side_codes = int(math.isqrt(self.num_codes))
        if self.side_codes * self.side_codes != self.num_codes or not (1 <= self.side_codes <= self.packet_dim):
            raise ValueError(
                f"num_codes must be a perfect square k^2 with 1 <= k <= {self.packet_dim}, got {self.num_codes}"
            )
        self.top_m = int(top_m)
        self.refresh_every = int(refresh_every)
        self.slice_tokens = OPTION2_DAG_SLICE_TOKENS
        self.vocab_chunk_size = OPTION2_VOCAB_CHUNK_SIZE
        self.max_cap = OPTION2_DAG_MAX_CAP_MULT * math.ceil(self.valid_vocab_size / self.num_codes)
        self._eval_w_vocab: Tensor | None = None

        u1_re, u1_im = init_complex_unitary_pair_fp32((self.num_packets, self.packet_dim, self.packet_dim))
        u2_re, u2_im = init_complex_unitary_pair_fp32(
            (self.side_codes * self.num_packets, self.packet_dim, self.packet_dim)
        )
        self.u1_re = nn.Parameter(u1_re)
        self.u1_im = nn.Parameter(u1_im)
        self.u2_re = nn.Parameter(u2_re)
        self.u2_im = nn.Parameter(u2_im)

        if strategy.mode == "hybrid":
            self.readout_beta: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION2_HYBRID_BETA_INIT, dtype=torch.float32)
            )
            self.register_parameter("alpha_raw", None)
            self.register_parameter("povm_theta", None)
        else:
            self.register_parameter("readout_beta", None)
            self.alpha_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION2_PURE_ALPHA_RAW_INIT, dtype=torch.float32)
            )
            self.povm_theta: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.valid_vocab_size, dtype=torch.float32)
            )

        _, _, urh, uil, _ = build_isometric_mask_tensors(self.packet_dim)
        self.register_buffer("unpack_re_half", urh, persistent=False)
        self.register_buffer("unpack_im_low", uil, persistent=False)

        init_v2c = torch.arange(self.valid_vocab_size, dtype=torch.long) % self.num_codes
        self.register_buffer("vocab_to_code", init_v2c)
        self.register_buffer("bucket_tokens", torch.zeros((self.num_codes, self.max_cap), dtype=torch.long))
        self.register_buffer("bucket_mask", torch.zeros((self.num_codes, self.max_cap), dtype=torch.bool))
        self.register_buffer("bucket_sizes", torch.zeros(self.num_codes, dtype=torch.long))
        self.register_buffer("b_bal", torch.zeros(self.num_codes, dtype=torch.float32))
        self.register_buffer("route_counts", torch.zeros(self.num_codes, dtype=torch.float32))
        self.cur_max_len: int = 1
        self._rebuild_bucket_tables_(init_v2c)

    def _active_scale_param(self) -> Tensor:
        assert self.readout_beta is not None or self.alpha_raw is not None
        return self.readout_beta if self.readout_beta is not None else self.alpha_raw  # type: ignore[return-value]

    @torch.no_grad()
    def _rebuild_bucket_tables_(self, new_v2c: Tensor) -> None:
        """Rebuild `(bucket_tokens, bucket_mask, bucket_sizes)` from `vocab_to_code`."""
        self.vocab_to_code.copy_(new_v2c)
        self.bucket_tokens.zero_()
        self.bucket_mask.zero_()
        order = torch.argsort(new_v2c, stable=True)
        sorted_codes = new_v2c.index_select(0, order)
        sizes = torch.bincount(sorted_codes, minlength=self.num_codes)
        self.bucket_sizes.copy_(sizes)
        max_len = max(1, int(sizes.max().item()))
        self.cur_max_len = min(self.max_cap, max_len)

        counts_cpu = sizes.tolist()
        order_cpu = order.tolist()
        pos = 0
        for c, sz in enumerate(counts_cpu):
            take = min(int(sz), self.max_cap)
            if take > 0:
                toks = torch.tensor(order_cpu[pos : pos + take], device=self.bucket_tokens.device, dtype=torch.long)
                self.bucket_tokens[c, :take].copy_(toks)
                self.bucket_mask[c, :take] = True
            pos += int(sz)

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Option2Layer0DensityEmbedding) -> None:
        """Cache `W_vocab` (`bf16`) outside evaluation loops."""
        self._eval_w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Invalidate cached `W_vocab` after optimizer steps."""
        self._eval_w_vocab = None

    def compute_code_probs_from_density(self, rho_re: Tensor, rho_im: Tensor) -> Tensor:
        """Compute 2-step `16x16` Stiefel unitary code probs `(N, 256)` summing strictly to `1.0`."""
        n_tok = rho_re.size(0)
        n_pkt = self.num_packets
        d_pkt = self.packet_dim
        side = self.side_codes

        u1r = self.u1_re[:, :side, :].float().unsqueeze(0)
        u1i = self.u1_im[:, :side, :].float().unsqueeze(0)
        y1_re = torch.matmul(u1r, rho_re) - torch.matmul(u1i, rho_im)
        y1_im = torch.matmul(u1r, rho_im) + torch.matmul(u1i, rho_re)
        diag1 = (y1_re * u1r + y1_im * u1i).sum(dim=-1).mean(dim=1)
        p1_raw = self.strategy.ramp_positive(diag1, 1.0e-8)
        p1 = p1_raw / (p1_raw.sum(dim=-1, keepdim=True) + OPTION2_EPS_NORM)

        u2_4d_re = self.u2_re.float().view(side, n_pkt, d_pkt, d_pkt).permute(1, 0, 2, 3)[:, :, :side, :]
        u2_4d_im = self.u2_im.float().view(side, n_pkt, d_pkt, d_pkt).permute(1, 0, 2, 3)[:, :, :side, :]
        u2_flat_re = u2_4d_re.reshape(n_pkt, self.num_codes, d_pkt)
        u2_flat_im = u2_4d_im.reshape(n_pkt, self.num_codes, d_pkt)

        rho_h_re = rho_re.permute(1, 2, 0, 3).reshape(n_pkt, d_pkt, n_tok * d_pkt)
        rho_h_im = rho_im.permute(1, 2, 0, 3).reshape(n_pkt, d_pkt, n_tok * d_pkt)
        y2_re = torch.bmm(u2_flat_re, rho_h_re) - torch.bmm(u2_flat_im, rho_h_im)
        y2_im = torch.bmm(u2_flat_re, rho_h_im) + torch.bmm(u2_flat_im, rho_h_re)

        y2_re = y2_re.view(n_pkt, side, side, n_tok, d_pkt)
        y2_im = y2_im.view(n_pkt, side, side, n_tok, d_pkt)
        u2_v_re = u2_4d_re.unsqueeze(3)
        u2_v_im = u2_4d_im.unsqueeze(3)
        diag2 = (y2_re * u2_v_re + y2_im * u2_v_im).sum(dim=-1).mean(dim=0).permute(2, 0, 1)
        p2_raw = self.strategy.ramp_positive(diag2, 1.0e-8)
        p2 = p2_raw / (p2_raw.sum(dim=-1, keepdim=True) + OPTION2_EPS_NORM)
        return (p1.unsqueeze(-1) * p2).reshape(n_tok, self.num_codes)

    def compute_code_probs(self, x_packed: Tensor) -> Tensor:
        """Unpack `(N, 8, 256)` densities and compute `P_code(c | rho)` `(N, 256)`."""
        x_pkt = x_packed.reshape(-1, self.num_packets, self.packet_dim * self.packet_dim).float()
        rho_re, rho_im = unpack_hermitian_isometric_with_masks(
            x_pkt, self.unpack_re_half, self.unpack_im_low, self.packet_dim
        )
        return self.compute_code_probs_from_density(rho_re, rho_im)

    def _slice_dag_nll(
        self,
        x_s: Tensor,
        y_s: Tensor,
        w_vocab: Tensor,
        scale_param: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute summed hierarchical NLL and detached top-`m` code indices on a slice."""
        p_code = self.compute_code_probs(x_s)
        c_y = self.vocab_to_code.index_select(0, y_s)
        p_cy = p_code.gather(dim=-1, index=c_y.unsqueeze(-1)).squeeze(-1)
        nll_code = -torch.log(p_cy + OPTION2_EPS_NORM)

        len_b = self.cur_max_len
        cand_toks = self.bucket_tokens[c_y, :len_b]
        cand_mask = self.bucket_mask[c_y, :len_b]
        targets_local = ((cand_toks == y_s.unsqueeze(-1)) & cand_mask).to(torch.int64).argmax(dim=-1)

        w_cand = w_vocab.index_select(0, cand_toks.reshape(-1)).view(x_s.size(0), len_b, -1)
        score_s = torch.bmm(x_s.unsqueeze(1), w_cand.transpose(-2, -1)).squeeze(1).float() * OPTION2_INV_NUM_PACKETS
        povm_cand = self.povm_theta.index_select(0, cand_toks.reshape(-1)).view(x_s.size(0), len_b) if self.povm_theta is not None else None
        nll_within = self.strategy.bucket_nll(score_s, targets_local, cand_mask, scale_param, povm_cand)

        _, top_m_codes = torch.topk(p_code.detach() + self.b_bal.unsqueeze(0), k=self.top_m, dim=-1)
        return (nll_code + nll_within).sum(), top_m_codes

    def forward_loss(
        self,
        x_packed: Tensor,
        targets: Tensor,
        embed: Option2Layer0DensityEmbedding,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute coarse-DAG hierarchical NLL without materializing full-vocab logits."""
        w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        x_flat = x_packed.reshape(-1, self.num_packets * self.packet_dim * self.packet_dim)
        t_flat = targets.reshape(-1)
        valid_idx = torch.nonzero(t_flat != OPTION2_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return x_flat.new_zeros((), dtype=torch.float32), {"top_m_codes": x_flat.new_empty((0, self.top_m), dtype=torch.long)}

        x_val = x_flat.index_select(0, valid_idx)
        y_val = t_flat.index_select(0, valid_idx)
        scale_param = self._active_scale_param()
        need_ckpt = bool(torch.is_grad_enabled() and x_val.requires_grad)

        total_nll = x_flat.new_zeros((), dtype=torch.float32)
        top_m_list: list[Tensor] = []
        n_val = x_val.size(0)
        for s0 in range(0, n_val, self.slice_tokens):
            s1 = min(n_val, s0 + self.slice_tokens)
            x_s = x_val[s0:s1]
            y_s = y_val[s0:s1]
            if need_ckpt:
                nll_s, top_m_s = checkpoint(self._slice_dag_nll, x_s, y_s, w_vocab, scale_param, use_reentrant=False)
            else:
                nll_s, top_m_s = self._slice_dag_nll(x_s, y_s, w_vocab, scale_param)
            total_nll = total_nll + nll_s
            top_m_list.append(top_m_s)

        loss = total_nll / float(n_val)
        return loss, {
            "top_m_codes": torch.cat(top_m_list, dim=0),
            "readout_scale": self.strategy.effective_readout_scale(scale_param.detach()),
        }

    @torch.no_grad()
    def accumulate_route_counts_(self, top_m_codes: Tensor) -> None:
        """Accumulate empirical top-`m=4` bucket routing counts outside compiled/checkpointed regions."""
        if top_m_codes.numel() == 0:
            return
        counts = torch.bincount(top_m_codes.reshape(-1), minlength=self.num_codes).to(dtype=self.route_counts.dtype)
        self.route_counts.add_(counts[: self.num_codes])

    @torch.no_grad()
    def refresh_coarse_dag_(self, embed: Option2Layer0DensityEmbedding) -> None:
        """Update aux-loss-free `b_bal` and reassign `vocab_to_code` zero-peek with `[1, 394]` caps."""
        total_routes = float(self.route_counts.sum().item())
        if total_routes > 0.0:
            mean_cnt = total_routes / float(self.num_codes)
            delta = OPTION2_DAG_BAL_STEP * torch.sign(mean_cnt - self.route_counts)
            self.b_bal.copy_((self.b_bal + delta).clamp(-OPTION2_DAG_BAL_CLAMP, OPTION2_DAG_BAL_CLAMP))
        self.route_counts.zero_()

        device = self.b_bal.device
        scores_list: list[Tensor] = []
        for v0 in range(0, self.valid_vocab_size, self.vocab_chunk_size):
            v1 = min(self.valid_vocab_size, v0 + self.vocab_chunk_size)
            w_c = embed._pack_ket_outer(embed.psi_re[v0:v1], embed.psi_im[v0:v1]).float()
            rho_re, rho_im = unpack_hermitian_isometric_with_masks(
                w_c, self.unpack_re_half, self.unpack_im_low, self.packet_dim
            )
            p_c = self.compute_code_probs_from_density(rho_re, rho_im)
            scores_list.append(p_c + self.b_bal.unsqueeze(0))
        scores_vc = torch.cat(scores_list, dim=0)

        new_v2c = torch.empty(self.valid_vocab_size, dtype=torch.long, device=device)
        assigned = torch.zeros(self.valid_vocab_size, dtype=torch.bool, device=device)
        counts = torch.zeros(self.num_codes, dtype=torch.long, device=device)

        for c in range(self.num_codes):
            col = torch.where(assigned, -1.0e9, scores_vc[:, c])
            v_best = int(col.argmax().item())
            new_v2c[v_best] = c
            assigned[v_best] = True
            counts[c] = 1

        rem = torch.nonzero(~assigned, as_tuple=False).squeeze(-1)
        work_scores = scores_vc.clone()
        while rem.numel() > 0:
            rem_scores = work_scores.index_select(0, rem)
            pref_c = rem_scores.argmax(dim=-1)
            pref_val = rem_scores.gather(dim=-1, index=pref_c.unsqueeze(-1)).squeeze(-1)
            next_rem_parts: list[Tensor] = []
            for c in range(self.num_codes):
                mask_c = pref_c == c
                if not bool(mask_c.any().item()):
                    continue
                toks_c = rem[mask_c]
                cap_rem = int(self.max_cap - int(counts[c].item()))
                if cap_rem <= 0:
                    next_rem_parts.append(toks_c)
                    work_scores[:, c] = -1.0e9
                    continue
                if toks_c.numel() <= cap_rem:
                    new_v2c[toks_c] = c
                    counts[c] += toks_c.numel()
                else:
                    vals_c = pref_val[mask_c]
                    top_idx = torch.topk(vals_c, k=cap_rem, largest=True).indices
                    chosen = toks_c.index_select(0, top_idx)
                    new_v2c[chosen] = c
                    counts[c] += cap_rem
                    keep_mask = torch.ones(toks_c.numel(), dtype=torch.bool, device=device)
                    keep_mask[top_idx] = False
                    next_rem_parts.append(toks_c[keep_mask])
                    work_scores[:, c] = -1.0e9
            rem = torch.cat(next_rem_parts, dim=0) if next_rem_parts else rem.new_empty(0)

        self._rebuild_bucket_tables_(new_v2c)

    @torch.no_grad()
    def maybe_refresh_coarse_dag(self, step: int, embed: Option2Layer0DensityEmbedding) -> bool:
        """Refresh `b_bal` and `vocab_to_code` every `N = 250` training steps."""
        if step > 0 and self.refresh_every > 0 and (step % self.refresh_every == 0):
            self.refresh_coarse_dag_(embed)
            return True
        return False

    @torch.no_grad()
    def predict_full_probs(
        self,
        x_packed: Tensor,
        embed: Option2Layer0DensityEmbedding,
    ) -> Tensor:
        """Materialize full `(N, V_act)` hierarchical probabilities for Stage-1 normalization verification."""
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != x_packed.device:
            w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        x_flat = x_packed.reshape(-1, self.num_packets * self.packet_dim * self.packet_dim)
        n_tok = x_flat.size(0)
        scale_param = self._active_scale_param()
        p_code = self.compute_code_probs(x_flat)
        probs_full = torch.zeros((n_tok, self.valid_vocab_size), device=x_flat.device, dtype=torch.float32)

        len_b = self.cur_max_len
        for c in range(self.num_codes):
            sz = int(self.bucket_sizes[c].item())
            if sz <= 0:
                continue
            toks_c = self.bucket_tokens[c, :sz]
            mask_c = self.bucket_mask[c, :sz]
            w_c = w_vocab.index_select(0, toks_c)
            score_c = torch.bmm(x_flat.unsqueeze(0), w_c.t().unsqueeze(0)).squeeze(0).float() * OPTION2_INV_NUM_PACKETS
            povm_c = self.povm_theta.index_select(0, toks_c).unsqueeze(0).expand(n_tok, sz) if self.povm_theta is not None else None
            p_within = self.strategy.bucket_probs(score_c, mask_c.unsqueeze(0).expand(n_tok, sz), scale_param, povm_c)
            probs_full[:, toks_c] = p_code[:, c : c + 1] * p_within
        return probs_full

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        x_packed: Tensor,
        targets: Tensor,
        embed: Option2Layer0DensityEmbedding,
    ) -> tuple[float, float, int]:
        """Evaluate exact hierarchical NLL and vectorized `m=4` routed-bucket Top-1 accuracy."""
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != x_packed.device:
            w_vocab = embed.build_vocab_packed_bf16(self.valid_vocab_size, self.vocab_chunk_size)
        x_flat = x_packed.reshape(-1, self.num_packets * self.packet_dim * self.packet_dim)
        t_flat = targets.reshape(-1)
        valid_idx = torch.nonzero(t_flat != OPTION2_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return 0.0, 0.0, 0

        x_val = x_flat.index_select(0, valid_idx)
        y_val = t_flat.index_select(0, valid_idx)
        scale_param = self._active_scale_param()
        len_b = self.cur_max_len
        n_val = x_val.size(0)
        nll_total = 0.0
        hits_total = 0.0

        for s0 in range(0, n_val, self.slice_tokens):
            s1 = min(n_val, s0 + self.slice_tokens)
            x_s = x_val[s0:s1]
            y_s = y_val[s0:s1]
            n_s = x_s.size(0)
            p_code = self.compute_code_probs(x_s)

            c_y = self.vocab_to_code.index_select(0, y_s)
            p_cy = p_code.gather(dim=-1, index=c_y.unsqueeze(-1)).squeeze(-1)
            nll_code = -torch.log(p_cy + OPTION2_EPS_NORM)
            c_toks = self.bucket_tokens[c_y, :len_b]
            c_mask = self.bucket_mask[c_y, :len_b]
            t_loc = ((c_toks == y_s.unsqueeze(-1)) & c_mask).to(torch.int64).argmax(dim=-1)
            w_cy = w_vocab.index_select(0, c_toks.reshape(-1)).view(n_s, len_b, -1)
            sc_cy = torch.bmm(x_s.unsqueeze(1), w_cy.transpose(-2, -1)).squeeze(1).float() * OPTION2_INV_NUM_PACKETS
            pv_cy = self.povm_theta.index_select(0, c_toks.reshape(-1)).view(n_s, len_b) if self.povm_theta is not None else None
            nll_w = self.strategy.bucket_nll(sc_cy, t_loc, c_mask, scale_param, pv_cy)
            nll_total += float((nll_code + nll_w).sum().item())

            top_m_c = torch.topk(p_code + self.b_bal.unsqueeze(0), k=self.top_m, dim=-1).indices
            m_toks = self.bucket_tokens[top_m_c, :len_b]
            m_mask = self.bucket_mask[top_m_c, :len_b]
            w_m = w_vocab.index_select(0, m_toks.reshape(-1)).view(n_s, self.top_m * len_b, -1)
            sc_m = torch.bmm(x_s.unsqueeze(1), w_m.transpose(-2, -1)).squeeze(1).float() * OPTION2_INV_NUM_PACKETS
            sc_m = sc_m.view(n_s, self.top_m, len_b)
            pv_m = self.povm_theta.index_select(0, m_toks.reshape(-1)).view(n_s, self.top_m, len_b) if self.povm_theta is not None else None
            p_within_m = self.strategy.bucket_probs(sc_m, m_mask, scale_param, pv_m)
            p_joint_m = p_code.gather(dim=-1, index=top_m_c).unsqueeze(-1) * p_within_m
            p_joint_m = torch.where(m_mask, p_joint_m, -1.0)
            best_idx = p_joint_m.reshape(n_s, -1).argmax(dim=-1)
            pred_tok = m_toks.reshape(n_s, -1).gather(dim=-1, index=best_idx.unsqueeze(-1)).squeeze(-1)
            hits_total += float((pred_tok == y_s).sum().item())

        return nll_total, hits_total, int(n_val)


__all__ = [
    "OPTION2_DAG_BAL_CLAMP",
    "OPTION2_DAG_BAL_STEP",
    "OPTION2_DAG_MAX_CAP_MULT",
    "OPTION2_DAG_NUM_CODES",
    "OPTION2_DAG_REFRESH_EVERY",
    "OPTION2_DAG_SIDE_CODES",
    "OPTION2_DAG_SLICE_TOKENS",
    "OPTION2_DAG_TOP_M",
    "OPTION2_READOUT_SLICE_TOKENS",
    "Option2ChunkedFlatBornReadout",
    "Option2CoarseBornDAGReadout",
    "_Option2ChunkedBornCEFn",
]
