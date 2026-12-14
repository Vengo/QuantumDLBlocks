"""Option 2.5 Compiled Chunked Flat Born Readout (`EXPERIMENT_PLAN_134` / Option 2.5).

When to Use This Building Block:
- Use `Option25ChunkedFlatBornReadout` for full-vocabulary `512`-token-sliced tied Born readout
  on the rank-r purified beam state `Psi_t in C^{r x D}` (`rho_t = Psi_t^T Psi_t^*`), computing
  `score(t, v) = sum_{b=0}^{r-1} |<e_v | psi_{t,b}>|^2 in [0, 1]` without materializing `(B*T, V)`
  logits or `D x D` density matrices.

Why It Was Built & Mathematical Provenance (Option 2.5 / Rule 9):
- Single-pass `_Option25ChunkedBornCEFn` (`torch.autograd.Function`, `<= 10` saved tensors)
  executes `1` `torch.bmm` per slice in forward and `3` `torch.bmm`s per slice in backward
  (`bwd_bmm/fwd_bmm == 3.00 <= 3.05`, `bwd_pow/fwd_pow == 0.0 <= 1.05`, `0` `exp`/`softmax`
  in `pure_quantum` mode), with `@torch.compile(dynamic=False)` per-slice acceleration on CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .option25_hybrid_nonlinearities import OPTION25_HYBRID_BETA_INIT
from .option25_purified_highway import (
    OPTION25_CENTER_OFFSET,
    OPTION25_EPS_BORN,
    OPTION25_EPS_RAMP,
    OPTION25_IGNORE_INDEX,
    OPTION25_PURE_ALPHA_RAW_INIT,
    OPTION25_VOCAB_CHUNK_SIZE,
    Option25Layer0PurifiedEmbedding,
    alg_ramp,
)
from .wave110_cuda_primitives import _can_use_compiled_cuda

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Option 2.5 Purified Rank-r Highway Design Spec
# ==============================================================================
OPTION25_READOUT_SLICE_TOKENS: int = 1024
OPTION25_RO_PAIR_MULT: int = 2


@dataclass(frozen=True)
class _Op25ChunkedBornMeta:
    """Non-tensor metadata bundled for `_Option25ChunkedBornCEFn.forward` (`<= 8` args, Rule 2)."""

    strategy: Any
    slice_tokens: int
    has_povm: bool


def _build_beam_complex_pair(x_s: Tensor) -> Tensor:
    """Pack `(N_s, r, 2*D)` into `(N_s, r, 2, 2*D)` for single-`bmm` complex inner products."""
    d_m = x_s.size(-1) // 2
    xr = x_s[..., :d_m]
    xi = x_s[..., d_m:]
    row_re = torch.cat((xr, xi), dim=-1)
    row_im = torch.cat((xi, -xr), dim=-1)
    return torch.stack((row_re, row_im), dim=2)


def _reduce_beam_complex_pair_grad(grad_pair: Tensor) -> Tensor:
    """Fold `(N_s, r, 2, 2*D)` back into `(N_s, r, 2*D)` (`[d_re, d_im]`)."""
    d_m = grad_pair.size(-1) // 2
    g_re = grad_pair[:, :, 0, :d_m] - grad_pair[:, :, 1, d_m:]
    g_im = grad_pair[:, :, 0, d_m:] + grad_pair[:, :, 1, :d_m]
    return torch.cat((g_re, g_im), dim=-1)


def _pure_slice_fwd_eager(
    x_s: Tensor, w_t: Tensor, t_s: Tensor, scale_param: Tensor, povm_theta: Tensor, has_povm: bool
) -> tuple[Tensor, Tensor]:
    n_s, rank, two_d = x_s.shape
    x_pair = _build_beam_complex_pair(x_s).reshape(1, OPTION25_RO_PAIR_MULT * n_s * rank, two_d)
    ov = torch.bmm(x_pair, w_t).squeeze(0).float().view(n_s, rank, OPTION25_RO_PAIR_MULT, -1)
    score_s = (ov[:, :, 0, :].square() + ov[:, :, 1, :].square()).sum(dim=1)
    alpha_read = 2.0 * (1.0 + alg_ramp(scale_param.float(), OPTION25_EPS_RAMP))
    if has_povm:
        th = povm_theta.float()
        s = th * torch.rsqrt(1.0 + th.square())
        w_povm = ((1.0 + 0.5 * s) / (1.0 - 0.5 * s)).square().unsqueeze(0)
    else:
        w_povm = score_s.new_ones((1, 1))
    z = 1.0 + alpha_read * (score_s - OPTION25_CENTER_OFFSET)
    r = alg_ramp(z, OPTION25_EPS_RAMP)
    intens = r.square().square() * w_povm + OPTION25_EPS_BORN
    z_sum = intens.sum(dim=-1)
    valid_mask = t_s != OPTION25_IGNORE_INDEX
    safe_targets = torch.where(valid_mask, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll_sum = torch.where(valid_mask, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    return nll_sum, valid_mask.sum()


def _pure_slice_bwd_eager(
    x_s: Tensor,
    w_t: Tensor,
    w_u: Tensor,
    t_s: Tensor,
    scale_param: Tensor,
    povm_w: Tensor,
    grad_per_tok: Tensor,
    has_povm: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_s, rank, two_d = x_s.shape
    x_pair = _build_beam_complex_pair(x_s).reshape(1, OPTION25_RO_PAIR_MULT * n_s * rank, two_d)
    ov = torch.bmm(x_pair, w_t).squeeze(0).float().view(n_s, rank, OPTION25_RO_PAIR_MULT, -1)
    ov_re, ov_im = ov[:, :, 0, :], ov[:, :, 1, :]
    score_s = (ov_re.square() + ov_im.square()).sum(dim=1)

    alpha_read = 2.0 * (1.0 + alg_ramp(scale_param.float(), OPTION25_EPS_RAMP))
    centered = score_s - OPTION25_CENTER_OFFSET
    z = 1.0 + alpha_read * centered
    rad_z = torch.sqrt(z.square() + OPTION25_EPS_RAMP * OPTION25_EPS_RAMP)
    r = 0.5 * (z + rad_z)
    r_sq = r.square()
    p = r_sq.square()
    w_row = povm_w.unsqueeze(0) if has_povm else score_s.new_ones((1, 1))
    intens = p * w_row + OPTION25_EPS_BORN
    z_sum = intens.sum(dim=-1)

    valid_mask = t_s != OPTION25_IGNORE_INDEX
    safe_targets = torch.where(valid_mask, t_s, 0)
    tok_weight = torch.where(valid_mask, grad_per_tok, 0.0)
    i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    d_intens = (tok_weight / z_sum).unsqueeze(-1).expand_as(intens).clone()
    d_intens.scatter_add_(-1, safe_targets.unsqueeze(-1), (-tok_weight / i_tgt).unsqueeze(-1))

    d_pw_s = (d_intens * p).sum(dim=0) if has_povm else scale_param.new_zeros((1,))
    d_r = d_intens * (4.0 * r * r_sq * w_row)
    d_z = d_r * (0.5 * (1.0 + z / rad_z))
    d_score = (d_z * alpha_read).unsqueeze(1)
    d_scale_s = (d_z * centered).sum()

    d_ov_re = (2.0 * d_score * ov_re).to(dtype=x_s.dtype)
    d_ov_im = (2.0 * d_score * ov_im).to(dtype=x_s.dtype)
    d_ov = torch.stack((d_ov_re, d_ov_im), dim=2).reshape(1, OPTION25_RO_PAIR_MULT * n_s * rank, -1)
    grad_x_pair = torch.bmm(d_ov, w_u).squeeze(0).view(n_s, rank, OPTION25_RO_PAIR_MULT, two_d)
    grad_x_s = _reduce_beam_complex_pair_grad(grad_x_pair)
    grad_w_s = torch.bmm(d_ov.transpose(1, 2), x_pair).squeeze(0).float()
    return grad_x_s, grad_w_s, d_scale_s, d_pw_s


_pure_slice_fwd_compiled = torch.compile(_pure_slice_fwd_eager, dynamic=False)
_pure_slice_bwd_compiled = torch.compile(_pure_slice_bwd_eager, dynamic=False)


class _Option25ChunkedBornCEFn(torch.autograd.Function):
    """Rule-9 single-pass `512`-token sliced tied Born CE autograd function (`<= 10` saved tensors)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_beam: Tensor,
        w_vocab: Tensor,
        targets_flat: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor,
        meta: _Op25ChunkedBornMeta,
    ) -> Tensor:
        """Compute mean NLL across `512`-token slices (`1` `bmm` per slice, zero full-vocab logits)."""
        n_tok, rank, two_d = x_beam.shape
        orig_w_dtype = w_vocab.dtype
        if w_vocab.dtype != x_beam.dtype:
            w_vocab = w_vocab.to(dtype=x_beam.dtype)
        slice_sz = max(1, int(meta.slice_tokens))
        w_t = w_vocab.t().unsqueeze(0)
        is_pure = meta.strategy.mode == "pure_quantum"
        can_comp = is_pure and _can_use_compiled_cuda(x_beam)

        total_nll = x_beam.new_zeros((), dtype=torch.float32)
        valid_count_t = x_beam.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            x_s = x_beam[s0:s1]
            t_s = targets_flat[s0:s1]
            if is_pure:
                fn_fwd = _pure_slice_fwd_compiled if (can_comp and (s1 - s0) == slice_sz) else _pure_slice_fwd_eager
                nll_s, cnt_s = fn_fwd(x_s, w_t, t_s, scale_param, povm_theta, meta.has_povm)
                total_nll = total_nll + nll_s
                valid_count_t = valid_count_t + cnt_s
            else:
                x_pair = _build_beam_complex_pair(x_s).reshape(1, OPTION25_RO_PAIR_MULT * (s1 - s0) * rank, two_d)
                ov = torch.bmm(x_pair, w_t).squeeze(0).float().view(s1 - s0, rank, OPTION25_RO_PAIR_MULT, -1)
                score_s = (ov[:, :, 0, :].square() + ov[:, :, 1, :].square()).sum(dim=1)
                nll_s, valid_mask_s = meta.strategy.chunked_readout_slice_loss(
                    score_s, t_s, scale_param, povm_theta if meta.has_povm else None
                )
                total_nll = total_nll + nll_s
                valid_count_t = valid_count_t + valid_mask_s.sum()

        denom = torch.maximum(valid_count_t.float(), x_beam.new_ones((), dtype=torch.float32))
        ctx.save_for_backward(x_beam, w_vocab, targets_flat, scale_param, povm_theta, denom)
        ctx.strategy = meta.strategy
        ctx.slice_tokens = slice_sz
        ctx.has_povm = bool(meta.has_povm)
        ctx.orig_w_dtype = orig_w_dtype
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        """Compute all input gradients in a single `1024`-token slice loop (`3` `bmm` per slice)."""
        x_beam, w_vocab, targets_flat, scale_param, povm_theta, denom = ctx.saved_tensors
        n_tok, rank, two_d = x_beam.shape
        slice_sz = int(ctx.slice_tokens)
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[3])
        need_povm = bool(ctx.has_povm and ctx.needs_input_grad[4])

        grad_per_tok = grad_output.float() / denom
        grad_x = torch.empty_like(x_beam) if need_x else None
        grad_w = torch.zeros_like(w_vocab, dtype=torch.float32) if need_w else None
        grad_scale = torch.zeros((), device=scale_param.device, dtype=torch.float32) if need_scale else None

        if ctx.has_povm:
            povm_w, dw_dtheta = ctx.strategy.povm_weights_and_grad(povm_theta)
        else:
            povm_w, dw_dtheta = povm_theta, None
        grad_povm_w = torch.zeros_like(povm_theta, dtype=torch.float32) if need_povm else None

        w_t = w_vocab.t().unsqueeze(0)
        w_u = w_vocab.unsqueeze(0)
        is_pure = ctx.strategy.mode == "pure_quantum"
        can_comp = is_pure and _can_use_compiled_cuda(x_beam)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            x_s = x_beam[s0:s1]
            t_s = targets_flat[s0:s1]
            if is_pure:
                fn_bwd = _pure_slice_bwd_compiled if (can_comp and (s1 - s0) == slice_sz) else _pure_slice_bwd_eager
                gx_s, gw_s, g_sc_s, g_pw_s = fn_bwd(
                    x_s, w_t, w_u, t_s, scale_param, povm_w, grad_per_tok, ctx.has_povm
                )
                if grad_x is not None:
                    grad_x[s0:s1] = gx_s
                if grad_w is not None:
                    grad_w.add_(gw_s)
                if grad_scale is not None:
                    grad_scale.add_(g_sc_s)
                if grad_povm_w is not None:
                    grad_povm_w.add_(g_pw_s)
            else:
                x_pair = _build_beam_complex_pair(x_s).reshape(1, OPTION25_RO_PAIR_MULT * (s1 - s0) * rank, two_d)
                ov = torch.bmm(x_pair, w_t).squeeze(0).float().view(s1 - s0, rank, OPTION25_RO_PAIR_MULT, -1)
                ov_re, ov_im = ov[:, :, 0, :], ov[:, :, 1, :]
                score_s = (ov_re.square() + ov_im.square()).sum(dim=1)
                g_score_s, g_sc_s, g_pw_s = ctx.strategy.chunked_readout_slice_grad(
                    score_s, t_s, scale_param, povm_w if ctx.has_povm else None, grad_per_tok, need_scale
                )
                d_ov_re = (2.0 * g_score_s.unsqueeze(1) * ov_re).to(dtype=x_s.dtype)
                d_ov_im = (2.0 * g_score_s.unsqueeze(1) * ov_im).to(dtype=x_s.dtype)
                d_ov = torch.stack((d_ov_re, d_ov_im), dim=2).reshape(1, OPTION25_RO_PAIR_MULT * (s1 - s0) * rank, -1)
                if grad_x is not None:
                    gx_pair = torch.bmm(d_ov, w_u).squeeze(0).view(s1 - s0, rank, OPTION25_RO_PAIR_MULT, two_d)
                    grad_x[s0:s1] = _reduce_beam_complex_pair_grad(gx_pair)
                if grad_w is not None:
                    grad_w.add_(torch.bmm(d_ov.transpose(1, 2), x_pair).squeeze(0).float())
                if grad_scale is not None and g_sc_s is not None:
                    grad_scale.add_(g_sc_s)
                if grad_povm_w is not None and g_pw_s is not None:
                    grad_povm_w.add_(g_pw_s)

        if grad_scale is not None and hasattr(ctx.strategy, "effective_readout_scale_grad_factor"):
            grad_scale = grad_scale * ctx.strategy.effective_readout_scale_grad_factor(scale_param)
        grad_povm = (
            (grad_povm_w * dw_dtheta).to(dtype=povm_theta.dtype)
            if (grad_povm_w is not None and dw_dtheta is not None)
            else None
        )
        grad_w_out = grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None
        grad_scale_out = grad_scale.to(dtype=scale_param.dtype) if grad_scale is not None else None
        return grad_x, grad_w_out, None, grad_scale_out, grad_povm, None


class Option25ChunkedFlatBornReadout(nn.Module):
    """Tied `512`-token sliced Born readout backed by `_Option25ChunkedBornCEFn`."""

    def __init__(
        self,
        strategy: Any,
        valid_vocab_size: int = 50257,
        slice_tokens: int = OPTION25_READOUT_SLICE_TOKENS,
        vocab_chunk_size: int = OPTION25_VOCAB_CHUNK_SIZE,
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
                torch.tensor(OPTION25_HYBRID_BETA_INIT, dtype=torch.float32)
            )
            self.register_parameter("alpha_raw", None)
            self.register_parameter("povm_theta", None)
        else:
            self.register_parameter("readout_beta", None)
            self.alpha_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION25_PURE_ALPHA_RAW_INIT, dtype=torch.float32)
            )
            self.povm_theta: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.valid_vocab_size, dtype=torch.float32)
            )

    def _active_scale_param(self) -> Tensor:
        assert self.readout_beta is not None or self.alpha_raw is not None
        return self.readout_beta if self.readout_beta is not None else self.alpha_raw  # type: ignore[return-value]

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Option25Layer0PurifiedEmbedding) -> None:
        """Hoist `(V_act, 2*D)` `bf16` vocab table once outside chunked Shard-0 validation loops."""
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
        x_beam: Tensor,
        targets: Tensor,
        embed: Option25Layer0PurifiedEmbedding,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute tied chunked Born NLL loss without materializing `(B*T, V)` logits."""
        w_vocab = embed.build_vocab_packed_bf16(
            self.valid_vocab_size, self.vocab_chunk_size, target_dtype=x_beam.dtype
        )
        x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1))
        targets_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        has_povm = self.povm_theta is not None
        povm_arg = self.povm_theta if self.povm_theta is not None else scale_param.new_empty(0)
        meta = _Op25ChunkedBornMeta(strategy=self.strategy, slice_tokens=self.slice_tokens, has_povm=has_povm)
        loss = _Option25ChunkedBornCEFn.apply(x_flat, w_vocab, targets_flat, scale_param, povm_arg, meta)
        aux = {"readout_scale": self.strategy.effective_readout_scale(scale_param.detach())}
        return loss, aux

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        x_beam: Tensor,
        targets: Tensor,
        embed: Option25Layer0PurifiedEmbedding,
    ) -> tuple[float, float, int]:
        """Evaluate exact NLL sum and Top-1 hits over `1024`-token slices across `valid_vocab_size`."""
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != x_beam.device:
            w_vocab = embed.build_vocab_packed_bf16(
                self.valid_vocab_size, self.vocab_chunk_size, target_dtype=x_beam.dtype
            )
        elif w_vocab.dtype != x_beam.dtype:
            w_vocab = w_vocab.to(dtype=x_beam.dtype)
        povm_w = (
            self._eval_povm_w
            if (self._eval_povm_w is not None and self._eval_povm_w.device == x_beam.device)
            else (
                self.strategy.povm_weights_from_theta(self.povm_theta).float()
                if self.povm_theta is not None
                else None
            )
        )
        x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1))
        t_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        w_t = w_vocab.t().unsqueeze(0)

        nll_total, hits_total, tok_total = 0.0, 0.0, 0
        n_tok, rank, two_d = x_flat.shape
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            x_pair = _build_beam_complex_pair(x_flat[s0:s1]).reshape(1, OPTION25_RO_PAIR_MULT * (s1 - s0) * rank, two_d)
            ov = torch.bmm(x_pair, w_t).squeeze(0).float().view(s1 - s0, rank, OPTION25_RO_PAIR_MULT, -1)
            score_s = (ov[:, :, 0, :].square() + ov[:, :, 1, :].square()).sum(dim=1)
            nll_s, hits_s, cnt_s = self.strategy.chunked_readout_slice_eval(
                score_s, t_flat[s0:s1], scale_param, povm_w
            )
            nll_total += float(nll_s.item())
            hits_total += float(hits_s.item())
            tok_total += int(cnt_s.item())
        return nll_total, hits_total, tok_total


__all__ = [
    "OPTION25_READOUT_SLICE_TOKENS",
    "Option25ChunkedFlatBornReadout",
    "_Option25ChunkedBornCEFn",
]
