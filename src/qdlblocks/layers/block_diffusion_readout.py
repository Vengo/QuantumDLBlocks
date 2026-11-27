r"""Track B Vocabulary CE Readout Boundary & G4-Safe Born Sampling Helpers (`EXPERIMENT_PLAN_114.md`).

When to Use This Building Block:
- Separates the standard Cross-Entropy vocabulary readout boundary (`_WeightedParsevalProtoChunkedCEFn`,
  `eval_chunked_per_token_nll`, `compute_cached_readout_logits`) from the `exp`/`softmax`/`tanh`-free
  quantum trunk blocks in `src/qdlblocks/layers/block_diffusion_blocks.py`, mirroring Wave 91's
  separation between `qubit_phase_lift.py` (CE readout) and `qubit_conditioning_block.py` (trunk).
- Provides `born_power_probs(logits)`, an `exp`/`softmax`/`relu`-free rational Born probability
  projection used for sampling and block-diffusion confidence ranking.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .qubit_h3_upgrades import parseval_proto_chunk_logits as _parseval_proto_chunk_logits
from .qubit_phase_lift import LOG_CLAMP_MIN, QubitEnsembleReadout, _ParsevalProtoReadoutStrategy

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
BD_BORN_SAMPLE_POWER_FLOOR: float = 1.0e-12
BD_BORN_LOGIT_CLAMP: float = 1.0e6


def born_power_probs(logits: Tensor) -> Tensor:
    """Compute strictly positive normalized Lorentzian-Born probabilities without `exp`/`softmax`."""
    x = torch.nan_to_num(logits.float(), nan=0.0, posinf=BD_BORN_LOGIT_CLAMP, neginf=-BD_BORN_LOGIT_CLAMP)
    x = x.clamp(-BD_BORN_LOGIT_CLAMP, BD_BORN_LOGIT_CLAMP)
    diff = x.amax(dim=-1, keepdim=True) - x
    inv = 1.0 / (1.0 + diff * diff)
    weights = inv * inv
    denom = torch.maximum(weights.sum(dim=-1, keepdim=True), weights.new_full((), BD_BORN_SAMPLE_POWER_FLOOR))
    return weights / denom


class _WeightedParsevalProtoChunkedCEFn(torch.autograd.Function):
    """Rule-9 single-pass weighted token-chunked Parseval muP CE (`8` args incl. `ctx`, `5` saved)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_flat: Tensor,
        w_centered: Tensor,
        y_flat: Tensor,
        log_prior_act: Tensor | None,
        token_weights: Tensor,
        scalars: tuple[Any, ...],
        beta_tensor: Tensor | None = None,
    ) -> Tensor:
        beta_0 = float(beta_tensor.detach().item()) if beta_tensor is not None else float(scalars[0])
        gamma, chunk_sz = float(scalars[1]), max(1, int(scalars[2]))
        softcap = float(scalars[3]) if len(scalars) >= 4 else 0.0
        weight_denom = float(scalars[4]) if len(scalars) >= 5 else 0.0

        n_tok, v_act = h_flat.size(0), w_centered.size(0)
        acc_dt = torch.float64 if h_flat.dtype == torch.float64 else torch.float32
        work_dt = h_flat.dtype
        w_cent_t = w_centered.detach().to(work_dt).t().contiguous()
        prior_f = log_prior_act.detach().to(acc_dt).view(1, -1) if log_prior_act is not None else None

        valid_all = (y_flat >= 0) & (y_flat < v_act)
        eff_w = torch.where(valid_all, token_weights.to(dtype=acc_dt), token_weights.new_zeros((), dtype=acc_dt))
        w_sum = float(eff_w.sum().item())
        denom = weight_denom if weight_denom > 0.0 else max(1.0, w_sum)
        total_loss = torch.zeros((), device=h_flat.device, dtype=acc_dt)

        if w_sum > 0.0:
            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                wc = eff_w[start:end]
                if not bool((wc > 0.0).any().item()):
                    continue
                h_c = h_flat[start:end].detach().to(work_dt)
                logits, _, _ = _parseval_proto_chunk_logits(h_c, w_cent_t, prior_f, beta_0, gamma)
                if softcap > 0.0:
                    logits = softcap * torch.tanh(logits / softcap)
                l_shift = logits - torch.amax(logits, dim=-1, keepdim=True)
                yc_safe = torch.where(valid_all[start:end], y_flat[start:end], torch.zeros_like(y_flat[start:end]))
                tgt_l = l_shift.gather(1, yc_safe.unsqueeze(1)).squeeze(1)
                nll_c = torch.log(torch.exp(l_shift).sum(dim=-1)) - tgt_l
                total_loss = total_loss + (nll_c.to(acc_dt) * wc).sum()

        empty = torch.empty(0, device=h_flat.device)
        ctx.save_for_backward(
            h_flat.detach(),
            w_centered.detach(),
            y_flat,
            log_prior_act.detach() if log_prior_act is not None else empty,
            eff_w.detach(),
        )
        ctx.has_prior = log_prior_act is not None
        ctx.needs_beta_grad = bool(beta_tensor is not None and ctx.needs_input_grad[6])
        ctx.beta_dtype = beta_tensor.dtype if beta_tensor is not None else torch.float32
        ctx.scalars = (beta_0, gamma, chunk_sz, denom, w_sum, softcap)
        return total_loss / float(denom)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor):  # type: ignore[override]
        h_flat, w_centered, y_flat, prior_saved, eff_w = ctx.saved_tensors
        beta_0, gamma, chunk_sz, denom, w_sum, softcap = ctx.scalars
        n_tok, v_act = h_flat.size(0), w_centered.size(0)
        acc_dt = torch.float64 if h_flat.dtype == torch.float64 else torch.float32
        work_dt = h_flat.dtype

        grad_h = torch.zeros_like(h_flat)
        grad_w = torch.zeros_like(w_centered, dtype=acc_dt)
        grad_prior = torch.zeros_like(prior_saved, dtype=acc_dt) if ctx.has_prior else None
        grad_beta = torch.zeros((), device=h_flat.device, dtype=acc_dt) if ctx.needs_beta_grad else None

        if w_sum <= 0.0:
            gb_out = grad_beta.to(ctx.beta_dtype) if grad_beta is not None else None
            return grad_h, grad_w.to(w_centered.dtype), None, grad_prior, None, None, gb_out

        scale = float(grad_out.detach().item()) / float(denom)
        w_cent_w = w_centered.to(work_dt)
        w_cent_t = w_cent_w.t().contiguous()
        prior_f = prior_saved.to(acc_dt).view(1, -1) if ctx.has_prior else None
        valid_all = (y_flat >= 0) & (y_flat < v_act)
        v_idx = torch.arange(v_act, device=h_flat.device).unsqueeze(0)

        for start in range(0, n_tok, chunk_sz):
            end = min(start + chunk_sz, n_tok)
            wc = eff_w[start:end]
            if not bool((wc > 0.0).any().item()):
                continue
            h_c = h_flat[start:end].to(work_dt)
            logits, c_pos, o_raw = _parseval_proto_chunk_logits(h_c, w_cent_t, prior_f, beta_0, gamma)
            th_sc = None
            if softcap > 0.0:
                th_sc = torch.tanh(logits / softcap)
                logits = softcap * th_sc
            l_shift = logits - torch.amax(logits, dim=-1, keepdim=True)
            exp_l = torch.exp(l_shift)
            probs = exp_l / exp_l.sum(dim=-1, keepdim=True)
            yc_safe = torch.where(valid_all[start:end], y_flat[start:end], torch.zeros_like(y_flat[start:end]))
            g_l = (probs - (v_idx == yc_safe.unsqueeze(1)).to(acc_dt)) * (wc.unsqueeze(1) * scale)
            if th_sc is not None:
                g_l = g_l * (1.0 - th_sc * th_sc)
            if grad_prior is not None:
                grad_prior.add_(g_l.sum(dim=0))
            if grad_beta is not None:
                grad_beta.add_((g_l * o_raw.to(acc_dt)).sum())
            g_c_w = (g_l * (beta_0 * (1.0 + (2.0 * gamma) * c_pos.to(acc_dt)))).to(work_dt) if gamma != 0.0 else (g_l * beta_0).to(work_dt)
            grad_h[start:end] = torch.bmm(g_c_w.unsqueeze(0), w_cent_w.unsqueeze(0)).squeeze(0).to(h_flat.dtype)
            grad_w.add_(torch.mm(g_c_w.t(), h_c).to(acc_dt))

        gb_out = grad_beta.to(ctx.beta_dtype) if grad_beta is not None else None
        return grad_h, grad_w.to(w_centered.dtype), None, (grad_prior.to(prior_saved.dtype) if grad_prior is not None else None), None, None, gb_out


@torch.no_grad()
def eval_chunked_per_token_nll(
    readout: QubitEnsembleReadout,
    h_read: Tensor,
    targets: Tensor,
    eval_chunk_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return `(nll_per_tok, top1_hits, valid_mask)` without materializing `(B, T, V)` (`<= 8` args)."""
    strat = readout.strategy
    if not isinstance(strat, _ParsevalProtoReadoutStrategy):
        logits = readout.compute_explicit_logits(h_read)
        v_act = logits.size(-1)
        y_flat = targets.reshape(-1).long()
        valid = (y_flat >= 0) & (y_flat < v_act)
        l_flat = logits.reshape(-1, v_act).float()
        l_shift = l_flat - l_flat.amax(dim=-1, keepdim=True)
        yc_safe = torch.where(valid, y_flat, torch.zeros_like(y_flat))
        nll = torch.log(torch.exp(l_shift).sum(dim=-1)) - l_shift.gather(1, yc_safe.unsqueeze(1)).squeeze(1)
        nll = torch.where(valid, nll, torch.zeros_like(nll))
        hits = l_flat.argmax(dim=-1) == y_flat
        return nll.view_as(targets), (hits & valid).view_as(targets), valid.view_as(targets)

    if not strat._eval_cache_valid or strat._cached_w_centered.numel() == 0:
        if strat.coupled and readout._resolve_phase_table() is None and readout._resolve_read_in() is None:
            raise ValueError(
                "coupled_proto eval_chunked_per_token_nll requires an attached phase_table or read_in; "
                "call readout.attach_read_in(read_in) or readout.prepare_eval_cache(phase_table, read_in=...)."
            )
        readout.prepare_eval_cache()
    w_cent = strat._cached_w_centered
    h_flat = h_read.reshape(-1, strat.d_read).to(w_cent.dtype)
    y_flat = targets.reshape(-1).long()
    valid = (y_flat >= 0) & (y_flat < strat.v_act)
    beta = float(strat._effective_beta_tensor().detach().item())
    prior_v = readout._current_log_prior()[: strat.v_act].float()
    v_chunk = max(128, int(readout.cfg.eval_chunk_size if eval_chunk_size is None else eval_chunk_size))

    n_tok = h_flat.size(0)
    max_l = torch.full((n_tok,), float("-inf"), device=h_read.device, dtype=torch.float32)
    sum_exp = torch.zeros((n_tok,), device=h_read.device, dtype=torch.float32)
    tgt_l = torch.zeros((n_tok,), device=h_read.device, dtype=torch.float32)
    best_l = torch.full((n_tok,), float("-inf"), device=h_read.device, dtype=torch.float32)
    best_idx = torch.zeros((n_tok,), device=h_read.device, dtype=torch.long)

    for v0 in range(0, strat.v_act, v_chunk):
        v1 = min(strat.v_act, v0 + v_chunk)
        c_hat = torch.matmul(h_flat, w_cent[v0:v1].t()).float()
        o_raw = c_hat + strat.gamma * torch.clamp_min(c_hat, 0.0).square() if strat.gamma != 0.0 else c_hat
        lg = beta * o_raw + prior_v[v0:v1].unsqueeze(0)
        if strat.logit_softcap > 0.0:
            lg = strat.logit_softcap * torch.tanh(lg / strat.logit_softcap)
        c_max, c_arg = lg.max(dim=-1)
        new_max = torch.maximum(max_l, c_max)
        sum_exp = sum_exp * torch.exp(max_l - new_max) + torch.exp(lg - new_max.unsqueeze(1)).sum(dim=-1)
        max_l = new_max
        better = c_max > best_l
        best_l = torch.where(better, c_max, best_l)
        best_idx = torch.where(better, c_arg + v0, best_idx)
        in_c = valid & (y_flat >= v0) & (y_flat < v1)
        if bool(in_c.any().item()):
            tgt_l = torch.where(in_c, lg.gather(1, (y_flat - v0).clamp(0, v1 - v0 - 1).unsqueeze(1)).squeeze(1), tgt_l)

    nll = torch.where(valid, (max_l + torch.log(sum_exp.clamp_min(LOG_CLAMP_MIN))) - tgt_l, torch.zeros_like(tgt_l))
    hits = valid & (best_idx == y_flat)
    return nll.view_as(targets), hits.view_as(targets), valid.view_as(targets)


def compute_cached_readout_logits(readout: QubitEnsembleReadout, h_read: Tensor) -> Tensor:
    """Fast generation logit computation reusing `_cached_w_centered` when valid."""
    strat = readout.strategy
    if isinstance(strat, _ParsevalProtoReadoutStrategy) and strat._eval_cache_valid and strat._cached_w_centered.numel() > 0:
        w_cent = strat._cached_w_centered.to(h_read.dtype)
        c_hat = torch.matmul(h_read.reshape(-1, strat.d_read), w_cent.t()).float()
        o_raw = c_hat + strat.gamma * torch.clamp_min(c_hat, 0.0).square() if strat.gamma != 0.0 else c_hat
        beta = float(strat._effective_beta_tensor().detach().item())
        logits = beta * o_raw + readout._current_log_prior()[: strat.v_act].float().view(1, -1)
        if strat.logit_softcap > 0.0:
            logits = strat.logit_softcap * torch.tanh(logits / strat.logit_softcap)
        return logits.view(*h_read.shape[:-1], strat.v_act)
    if (
        isinstance(strat, _ParsevalProtoReadoutStrategy)
        and strat.coupled
        and readout._resolve_phase_table() is None
        and readout._resolve_read_in() is None
    ):
        raise ValueError(
            "coupled_proto compute_cached_readout_logits requires an attached phase_table or read_in."
        )
    return readout.compute_explicit_logits(h_read)


__all__ = [
    "BD_BORN_LOGIT_CLAMP",
    "BD_BORN_SAMPLE_POWER_FLOOR",
    "_WeightedParsevalProtoChunkedCEFn",
    "born_power_probs",
    "compute_cached_readout_logits",
    "eval_chunked_per_token_nll",
]
