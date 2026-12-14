"""Option 2.6 Chunked Readouts: Bach Indefinite Hermitian Log-Density + Chunked Flat Born.

When to Use This Building Block:
- Use `Option26BachHermitianReadout` for the `1024`-dim traceless block-density readout
  (`M = 64` packets x `d_p = 8 -> 4096 -> 1024 -> V = 50257`, `55.71M` params, `0.333945 GF/tok`
  `3xfwd`), invariant to `U(r)` beam rotations and designed to test whether rank-1 Born readout
  forces Layer-5 `EffRank` collapse (`PROJECT_OPT26.md` R4 / Feature #7).
- Re-exports `Option25ChunkedFlatBornReadout` (and `_Option25ChunkedBornCEFn`) as the primary
  tied Born readout (`1.235116 GF/tok` `3xfwd` at `r = 2`).

Why It Was Built & Rule-9 Compliance Provenance (Option 2.6 / Rule 9 & Gate G4):
- `_Option26BachBornChunkedCEFn` (`torch.autograd.Function`, `6` saved tensors `<= 10`) executes
  `1` `torch.bmm` per `1024`-token slice in forward and `3` `torch.bmm`s in backward inside a
  single chunk loop (`bwd_bmm/fwd_bmm == 3.00 <= 3.05`, `bwd_pow/fwd_pow == 0.0 <= 1.05`, `0`
  `exp`/`softmax` in `pure_quantum` mode) with `@torch.compile(dynamic=False)` CUDA support.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .option25_purified_highway import (
    OPTION25_EPS_BORN,
    OPTION25_EPS_RAMP,
    OPTION25_IGNORE_INDEX,
    OPTION25_PURE_ALPHA_RAW_INIT,
    alg_ramp,
    init_real_ortho_2d,
)
from .option25_readout import (
    OPTION25_READOUT_SLICE_TOKENS,
    Option25ChunkedFlatBornReadout,
    _Op25ChunkedBornMeta,
    _Option25ChunkedBornCEFn,
)
from .option26_hybrid_nonlinearities import OPTION26_HYBRID_BETA_INIT
from .option2_density_highway import build_isometric_mask_tensors, pack_hermitian_isometric_with_masks
from .wave110_cuda_primitives import _can_use_compiled_cuda

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Feature #7
# ==============================================================================
OPTION26_READOUT_SLICE_TOKENS: int = OPTION25_READOUT_SLICE_TOKENS
OPTION26_BACH_DEFAULT_D_MODEL: int = 512
OPTION26_BACH_PACKET_DIM: int = 8
OPTION26_BACH_PROJ_DIM: int = 1024
OPTION26_BACH_VOCAB_INIT_STD: float = 0.02
OPTION26_POVM_C: float = 0.5


@dataclass(frozen=True)
class _Op26BachBornMeta:
    """Non-tensor metadata bundled for `_Option26BachBornChunkedCEFn.forward` (`<= 8` args)."""

    strategy: Any
    slice_tokens: int
    has_povm: bool


def _bach_pure_slice_fwd_eager(
    h_s: Tensor, w_t: Tensor, t_s: Tensor, scale_param: Tensor, povm_theta: Tensor, has_povm: bool
) -> tuple[Tensor, Tensor]:
    score_s = torch.bmm(h_s.unsqueeze(0), w_t).squeeze(0).float()
    alpha_read = 2.0 * (1.0 + alg_ramp(scale_param.float(), OPTION25_EPS_RAMP))
    if has_povm:
        th = povm_theta.float()
        s = th * torch.rsqrt(1.0 + th.square())
        w_povm = ((1.0 + OPTION26_POVM_C * s) / (1.0 - OPTION26_POVM_C * s)).square().unsqueeze(0)
    else:
        w_povm = score_s.new_ones((1, 1))
    z = 1.0 + alpha_read * score_s
    r = alg_ramp(z, OPTION25_EPS_RAMP)
    intens = r.square().square() * w_povm + OPTION25_EPS_BORN
    z_sum = intens.sum(dim=-1)
    valid_mask = t_s != OPTION25_IGNORE_INDEX
    safe_targets = torch.where(valid_mask, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll_sum = torch.where(valid_mask, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    return nll_sum, valid_mask.sum()


def _bach_pure_slice_bwd_eager(
    h_s: Tensor,
    w_t: Tensor,
    w_u: Tensor,
    t_s: Tensor,
    scale_param: Tensor,
    povm_w: Tensor,
    grad_per_tok: Tensor,
    has_povm: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    score_s = torch.bmm(h_s.unsqueeze(0), w_t).squeeze(0).float()
    alpha_read = 2.0 * (1.0 + alg_ramp(scale_param.float(), OPTION25_EPS_RAMP))
    z = 1.0 + alpha_read * score_s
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
    d_score = (d_z * alpha_read).to(dtype=h_s.dtype)
    d_scale_s = (d_z * score_s).sum()

    grad_h_s = torch.bmm(d_score.unsqueeze(0), w_u).squeeze(0)
    grad_w_s = torch.bmm(d_score.t().unsqueeze(0), h_s.unsqueeze(0)).squeeze(0).float()
    return grad_h_s, grad_w_s, d_scale_s, d_pw_s


@torch.no_grad()
def _bach_pure_slice_eval(
    h_s: Tensor, w_t: Tensor, t_s: Tensor, scale_param: Tensor, povm_w: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    score_s = torch.bmm(h_s.unsqueeze(0), w_t).squeeze(0).float()
    alpha_read = 2.0 * (1.0 + alg_ramp(scale_param.float(), OPTION25_EPS_RAMP))
    w_row = povm_w.unsqueeze(0) if povm_w is not None else 1.0
    z = 1.0 + alpha_read * score_s
    r = alg_ramp(z, OPTION25_EPS_RAMP)
    intens = r.square().square() * w_row + OPTION25_EPS_BORN
    z_sum = intens.sum(dim=-1)
    valid_mask = t_s != OPTION25_IGNORE_INDEX
    safe_targets = torch.where(valid_mask, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll_sum = torch.where(valid_mask, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    preds = intens.argmax(dim=-1)
    hits = ((preds == safe_targets) & valid_mask).sum()
    return nll_sum, hits, valid_mask.sum()


_bach_pure_slice_fwd_compiled = torch.compile(_bach_pure_slice_fwd_eager, dynamic=False)
_bach_pure_slice_bwd_compiled = torch.compile(_bach_pure_slice_bwd_eager, dynamic=False)


class _Option26BachBornChunkedCEFn(torch.autograd.Function):
    """Rule-9 single-pass `1024`-token sliced Bach Born CE autograd fn (`6` saved tensors <= 10)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: Tensor,
        w_vocab: Tensor,
        targets_flat: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor,
        meta: _Op26BachBornMeta,
    ) -> Tensor:
        """Compute mean NLL across `1024`-token slices (`1` `bmm` per slice, zero full-vocab logits)."""
        n_tok = h_flat.size(0)
        orig_w_dtype = w_vocab.dtype
        if w_vocab.dtype != h_flat.dtype:
            w_vocab = w_vocab.to(dtype=h_flat.dtype)
        slice_sz = max(1, int(meta.slice_tokens))
        w_t = w_vocab.t().unsqueeze(0)
        is_pure = meta.strategy.mode == "pure_quantum"
        can_comp = is_pure and _can_use_compiled_cuda(h_flat)

        total_nll = h_flat.new_zeros((), dtype=torch.float32)
        valid_count_t = h_flat.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            h_s = h_flat[s0:s1]
            t_s = targets_flat[s0:s1]
            if is_pure:
                fn_fwd = _bach_pure_slice_fwd_compiled if (can_comp and (s1 - s0) == slice_sz) else _bach_pure_slice_fwd_eager
                nll_s, cnt_s = fn_fwd(h_s, w_t, t_s, scale_param, povm_theta, meta.has_povm)
                total_nll = total_nll + nll_s
                valid_count_t = valid_count_t + cnt_s
            else:
                score_s = torch.bmm(h_s.unsqueeze(0), w_t).squeeze(0).float()
                nll_s, valid_mask_s = meta.strategy.chunked_readout_slice_loss(
                    score_s, t_s, scale_param, povm_theta if meta.has_povm else None, center_offset=0.0
                )
                total_nll = total_nll + nll_s
                valid_count_t = valid_count_t + valid_mask_s.sum()

        denom = torch.maximum(valid_count_t.float(), h_flat.new_ones((), dtype=torch.float32))
        ctx.save_for_backward(h_flat, w_vocab, targets_flat, scale_param, povm_theta, denom)
        ctx.strategy = meta.strategy
        ctx.slice_tokens = slice_sz
        ctx.has_povm = bool(meta.has_povm)
        ctx.orig_w_dtype = orig_w_dtype
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        """Compute all input gradients in a single `1024`-token slice loop (`3` `bmm` per slice)."""
        h_flat, w_vocab, targets_flat, scale_param, povm_theta, denom = ctx.saved_tensors
        n_tok = h_flat.size(0)
        slice_sz = int(ctx.slice_tokens)
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[3])
        need_povm = bool(ctx.has_povm and ctx.needs_input_grad[4])

        grad_per_tok = grad_output.float() / denom
        grad_h = torch.empty_like(h_flat) if need_h else None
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
        can_comp = is_pure and _can_use_compiled_cuda(h_flat)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            h_s = h_flat[s0:s1]
            t_s = targets_flat[s0:s1]
            if is_pure:
                fn_bwd = _bach_pure_slice_bwd_compiled if (can_comp and (s1 - s0) == slice_sz) else _bach_pure_slice_bwd_eager
                gh_s, gw_s, g_sc_s, g_pw_s = fn_bwd(
                    h_s, w_t, w_u, t_s, scale_param, povm_w, grad_per_tok, ctx.has_povm
                )
                if grad_h is not None:
                    grad_h[s0:s1] = gh_s
                if grad_w is not None:
                    grad_w.add_(gw_s)
                if grad_scale is not None:
                    grad_scale.add_(g_sc_s)
                if grad_povm_w is not None:
                    grad_povm_w.add_(g_pw_s)
            else:
                score_s = torch.bmm(h_s.unsqueeze(0), w_t).squeeze(0).float()
                g_score_s, g_sc_s, g_pw_s = ctx.strategy.chunked_readout_slice_grad(
                    score_s, t_s, scale_param, povm_w if ctx.has_povm else None, grad_per_tok, need_scale,
                    center_offset=0.0,
                )
                g_score_dt = g_score_s.to(dtype=h_s.dtype)
                if grad_h is not None:
                    grad_h[s0:s1] = torch.bmm(g_score_dt.unsqueeze(0), w_u).squeeze(0)
                if grad_w is not None:
                    grad_w.add_(torch.bmm(g_score_dt.t().unsqueeze(0), h_s.unsqueeze(0)).squeeze(0).float())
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
        return grad_h, grad_w_out, None, grad_scale_out, grad_povm, None


class Option26BachHermitianReadout(nn.Module):
    """Bach indefinite Hermitian traceless block-density readout (`4096 -> 1024 -> V`, `U(r)` invariant)."""

    def __init__(
        self,
        strategy: Any = None,
        d_model: int = OPTION26_BACH_DEFAULT_D_MODEL,
        valid_vocab_size: int = 50257,
        packet_dim: int = OPTION26_BACH_PACKET_DIM,
        proj_dim: int = OPTION26_BACH_PROJ_DIM,
        slice_tokens: int = OPTION26_READOUT_SLICE_TOKENS,
    ) -> None:
        super().__init__()
        if strategy is None:
            from .option25_purified_highway import Option25PureQuantumNonlinearityStrategy

            strategy = Option25PureQuantumNonlinearityStrategy()
        self.strategy = strategy
        self.d_model = int(d_model)
        self.valid_vocab_size = int(valid_vocab_size)
        self.packet_dim = int(packet_dim)
        self.proj_dim = int(proj_dim)
        self.slice_tokens = int(slice_tokens)
        if self.d_model % self.packet_dim != 0:
            raise ValueError(f"d_model={self.d_model} must divide packet_dim={self.packet_dim}")

        self.num_packets = self.d_model // self.packet_dim
        self.packed_total_dim = self.num_packets * self.packet_dim * self.packet_dim
        self.feat_dim = self.proj_dim if self.proj_dim > 0 else self.packed_total_dim

        pack_re, pack_im_t, _, _, _ = build_isometric_mask_tensors(self.packet_dim)
        self.register_buffer("pack_re", pack_re, persistent=False)
        self.register_buffer("pack_im_t", pack_im_t, persistent=False)
        self.register_buffer(
            "eye_pkt",
            torch.eye(self.packet_dim, dtype=torch.float32).view(1, 1, self.packet_dim, self.packet_dim),
            persistent=False,
        )

        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if self.proj_dim > 0:
            self.w_proj: nn.Parameter | None = nn.Parameter(
                init_real_ortho_2d(self.proj_dim, self.packed_total_dim, dt, gain=1.0)
            )
        else:
            self.register_parameter("w_proj", None)
        self.w_vocab = nn.Parameter(
            torch.randn(self.valid_vocab_size, self.feat_dim, dtype=dt) * OPTION26_BACH_VOCAB_INIT_STD
        )

        self._eval_w_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None
        if strategy.mode == "hybrid":
            self.readout_beta: nn.Parameter | None = nn.Parameter(
                torch.tensor(OPTION26_HYBRID_BETA_INIT, dtype=torch.float32)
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

    def compute_traceless_packed_fp32(self, x_beam: Tensor) -> Tensor:
        """Pack `(B, T, r, 2*D)` beam into `sqrt(M)`-scaled traceless `(B*T, M*d_p^2)` `fp32`."""
        x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1)).float()
        n_tok, rank, two_d = x_flat.shape
        d_m = two_d // 2
        n_pkt, d_p = self.num_packets, self.packet_dim
        psi_re = x_flat[..., :d_m].view(n_tok, rank, n_pkt, d_p).permute(0, 2, 3, 1)
        psi_im = x_flat[..., d_m:].view(n_tok, rank, n_pkt, d_p).permute(0, 2, 3, 1)

        rho_re = torch.matmul(psi_re, psi_re.transpose(-2, -1)) + torch.matmul(psi_im, psi_im.transpose(-2, -1))
        rho_im = torch.matmul(psi_im, psi_re.transpose(-2, -1)) - torch.matmul(psi_re, psi_im.transpose(-2, -1))
        tr_val = torch.diagonal(rho_re, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        rho_tilde_re = rho_re - (tr_val / float(d_p)) * self.eye_pkt
        packed = pack_hermitian_isometric_with_masks(rho_tilde_re, rho_im, self.pack_re, self.pack_im_t)
        return packed.reshape(n_tok, self.packed_total_dim) * math.sqrt(float(n_pkt))

    def _project_traceless_features(self, x_beam: Tensor) -> Tensor:
        p = self.compute_traceless_packed_fp32(x_beam).to(dtype=x_beam.dtype)
        return F.linear(p, self.w_proj.to(dtype=x_beam.dtype)) if self.w_proj is not None else p

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any = None) -> None:
        """Cache `w_vocab` and `povm_w` outside chunked validation loops."""
        del embed
        self._eval_w_vocab = self.w_vocab.detach()
        if self.povm_theta is not None:
            self._eval_povm_w = self.strategy.povm_weights_from_theta(self.povm_theta).float()
        else:
            self._eval_povm_w = None

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Clear cached eval tables after parameter updates."""
        self._eval_w_vocab = None
        self._eval_povm_w = None

    def forward_loss(
        self,
        x_beam: Tensor,
        targets: Tensor,
        embed: Any = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute chunked Bach indefinite Hermitian Born NLL loss without `(B*T, V)` materialization."""
        del embed
        h_flat = self._project_traceless_features(x_beam)
        targets_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        has_povm = self.povm_theta is not None
        povm_arg = self.povm_theta if self.povm_theta is not None else scale_param.new_empty(0)
        meta = _Op26BachBornMeta(strategy=self.strategy, slice_tokens=self.slice_tokens, has_povm=has_povm)
        loss = _Option26BachBornChunkedCEFn.apply(h_flat, self.w_vocab, targets_flat, scale_param, povm_arg, meta)
        aux = {"readout_scale": self.strategy.effective_readout_scale(scale_param.detach())}
        return loss, aux

    def forward(
        self,
        x_beam: Tensor,
        targets: Tensor,
        embed: Any = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Alias `forward` to `forward_loss` supporting `readout(x_beam, targets)` calls."""
        return self.forward_loss(x_beam, targets, embed=embed)

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        x_beam: Tensor,
        targets: Tensor,
        embed: Any = None,
    ) -> tuple[float, float, int]:
        """Evaluate exact NLL sum and Top-1 hits over `1024`-token slices across `valid_vocab_size`."""
        del embed
        h_flat = self._project_traceless_features(x_beam)
        w_vocab = self._eval_w_vocab if (self._eval_w_vocab is not None and self._eval_w_vocab.device == h_flat.device) else self.w_vocab
        if w_vocab.dtype != h_flat.dtype:
            w_vocab = w_vocab.to(dtype=h_flat.dtype)
        povm_w = (
            self._eval_povm_w
            if (self._eval_povm_w is not None and self._eval_povm_w.device == h_flat.device)
            else (
                self.strategy.povm_weights_from_theta(self.povm_theta).float()
                if self.povm_theta is not None
                else None
            )
        )
        t_flat = targets.reshape(-1)
        scale_param = self._active_scale_param()
        w_t = w_vocab.t().unsqueeze(0)
        is_pure = self.strategy.mode == "pure_quantum"

        nll_total, hits_total, tok_total = 0.0, 0.0, 0
        n_tok = h_flat.size(0)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            if is_pure:
                nll_s, hits_s, cnt_s = _bach_pure_slice_eval(h_flat[s0:s1], w_t, t_flat[s0:s1], scale_param, povm_w)
            else:
                score_s = torch.bmm(h_flat[s0:s1].unsqueeze(0), w_t).squeeze(0).float()
                nll_s, hits_s, cnt_s = self.strategy.chunked_readout_slice_eval(
                    score_s, t_flat[s0:s1], scale_param, povm_w, center_offset=0.0
                )
            nll_total += float(nll_s.item())
            hits_total += float(hits_s.item())
            tok_total += int(cnt_s.item())
        return nll_total, hits_total, tok_total


__all__ = [
    "OPTION26_BACH_DEFAULT_D_MODEL",
    "OPTION26_BACH_PACKET_DIM",
    "OPTION26_BACH_PROJ_DIM",
    "OPTION26_BACH_VOCAB_INIT_STD",
    "OPTION26_READOUT_SLICE_TOKENS",
    "Option25ChunkedFlatBornReadout",
    "Option26BachHermitianReadout",
    "_Op25ChunkedBornMeta",
    "_Op26BachBornMeta",
    "_Option25ChunkedBornCEFn",
    "_Option26BachBornChunkedCEFn",
]
