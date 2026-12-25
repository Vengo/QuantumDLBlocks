r"""Speedrun Pass 2 Modules: Gate-G4 Born `CPLM` Copy/Pointer Head, Horvitz-Thompson Sampled→Full Flat Homodyne Readout, & `EOSBestFit` Packer.

When to Use This Building Block:
- `SR-2a`: `AtgBornCopyPointerHead` + `a2s2_per_token_nll_and_prob` for causal Gate-G4 Born in-context
  copy/pointer probability blending `p(v) = (1 - g_t) * p_vocab(v) + g_t * p_copy(v)` (`0` `exp`).
- `SR-2b`: `AtgSampledFlatHomodyneReadout` (exact Horvitz-Thompson shared-candidate `K = 4,096` sampled
  for `tau < 0.70` -> exact full `50,304`-vocab `_FastS2FlatCEFn` Triton for `tau >= 0.70`) and
  `EOSBestFitMultiShardStreamer` (best-fit `<|endoftext|>`-aligned zero-overlap 14-shard packer).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
    VALID_FINEWEB_VOCAB_SIZE,
)
from qdlblocks.layers.option26_homodyne_plus import (
    OP26_HPLUS_SLICE_TOKENS,
    _FastS2FlatCEFn,
    _FastS2FlatPerTokCEFn,
    _S2FlatCEMeta,
    _s2_flat_slice_eval_compiled,
    _s2_flat_slice_eval_eager,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_HOMODYNE_FLOOR,
    W110_CUDA_HOMODYNE_NEG_CUTOFF,
    W110_CUDA_HOMODYNE_RAMP_EPS,
    W110_CUDA_HOMODYNE_UP_SWITCH,
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    W110_CUDA_SINGLE_FOCK_SCALE,
    compute_capped_beta_eff_torch,
    positive_povm_weights_torch,
    rational_sigmoid_01_torch,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_LO_DETUNE_MAX,
    W110_CUDA_VAC_RAW_INIT,
    W110_CUDA_VAC_SCALE,
    W110_CUDA_VACUUM_DIM,
    Wave110CudaReadoutConfig,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR2_COPY_DIM: int = 64
SR2_COPY_GATE_BIAS_INIT: float = -3.5
SR2_COPY_VAC_SCALE: float = W110_CUDA_VAC_SCALE / 40.0
SR2_COPY_VAC_EPS: float = 1.0e-6
SR2_COPY_PROB_FLOOR: float = 1.0e-12
SR2_COPY_EVAL_CHUNK: int = 256
SR2_SAMPLED_K: int = 4096
SR2_SAMPLED_SLICE_TOKENS: int = 2048
SR2_SAMPLED_SWITCH_TAU: float = 0.70
SR2_EOS_BESTFIT_BUF_DOCS: int = 64


# ==============================================================================
# 1. Exact Per-Token `A2+S2` NLL & Algebraic Probability (Zero `exp`, Gate G4)
# ==============================================================================
def _s2_root_chunk_nll_prob_eager(
    z_c: Tensor,
    w_eff: Tensor,
    w_pos: Tensor,
    s_c: Tensor,
    d_c: Tensor,
    gam_f: Tensor,
    y_c: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return per-token `(nll_root, p_root_det)` for a chunk (`0` `exp`, Gate G4 PASS)."""
    fl = W110_CUDA_SAFE_DIV_FLOOR
    v_valid = int(w_pos.size(0))
    valid = (y_c >= 0) & (y_c < v_valid)
    y_safe = torch.where(valid, y_c, y_c.new_zeros(()))
    r_raw = torch.mm(z_c, w_eff.t()).float()
    r_val = r_raw + gam_f * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_c.unsqueeze(-1) * r_val - d_c.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * torch.rsqrt(u2_e)), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    z_t_s = torch.maximum((w_pos.unsqueeze(0) * (u4 * u4)).sum(dim=-1) + (float(v_valid) * W110_CUDA_HOMODYNE_FLOOR) * iu8, z_c.new_full((), fl, dtype=torch.float32))

    row_i = torch.arange(z_c.size(0), device=z_c.device, dtype=torch.long)
    u_y = u[row_i, y_safe]
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl))),
        u_y.new_full((), fl),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = w_pos[y_safe]
    i_y_s = torch.maximum(wp_y * (uy4 * uy4) + W110_CUDA_HOMODYNE_FLOOR * iu8, z_t_s.new_full((), fl))
    nll = torch.where(valid, torch.log(z_t_s) - torch.log(i_y_s), z_t_s.new_zeros(()))
    p_tok = torch.where(valid, i_y_s / z_t_s, z_t_s.new_ones(())).detach()
    return nll, p_tok


_s2_root_chunk_nll_prob_compiled = torch.compile(_s2_root_chunk_nll_prob_eager, dynamic=False)


def _batched_stage2_per_tok_eager(
    z_bkt: Tensor,
    w_fine_eff: Tensor,
    wp_fine: Tensor,
    slot_mask: Tensor,
    s_bkt: Tensor,
    d_bkt: Tensor,
    gamma_f: Tensor,
    sl_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return `(nll_bkt, p_bkt_det)` per cluster-bucket slot (`0` `exp`, Gate G4 PASS)."""
    fl = W110_CUDA_SAFE_DIV_FLOOR
    sl_bkt, bkt_valid = sl_valid[0], sl_valid[1] > 0
    r_raw = torch.bmm(z_bkt, w_fine_eff.transpose(-1, -2)).float()
    r_val = r_raw + gamma_f * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_bkt.unsqueeze(-1) * r_val - d_bkt.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * torch.rsqrt(u2_e)), u.new_zeros(()))
    c_bool = slot_mask > 0.0
    up_max = torch.where(c_bool.unsqueeze(1), up, up.new_ones(())).amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    n_valid_c = torch.maximum(slot_mask.sum(dim=-1, keepdim=True), slot_mask.new_ones(()))
    z_t_s = torch.maximum(
        torch.where(c_bool.unsqueeze(1), wp_fine.unsqueeze(1) * (u4 * u4), u4.new_zeros(())).sum(dim=-1) + (n_valid_c * W110_CUDA_HOMODYNE_FLOOR * iu8),
        u4.new_full((), fl),
    )
    k_idx = torch.arange(z_bkt.size(0), device=z_bkt.device, dtype=torch.long).unsqueeze(1)
    b_idx = torch.arange(z_bkt.size(1), device=z_bkt.device, dtype=torch.long).unsqueeze(0)
    y_safe = torch.where(bkt_valid, sl_bkt, sl_bkt.new_zeros(()))
    u_y = u[k_idx, b_idx, y_safe]
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl))),
        u_y.new_full((), fl),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = wp_fine[k_idx, y_safe]
    i_y_s = torch.maximum(wp_y * (uy4 * uy4) + W110_CUDA_HOMODYNE_FLOOR * iu8, z_t_s.new_full((), fl))
    nll = torch.where(bkt_valid, torch.log(z_t_s) - torch.log(i_y_s), z_t_s.new_zeros(()))
    p_bkt = torch.where(bkt_valid, i_y_s / z_t_s, z_t_s.new_ones(())).detach()
    return nll, p_bkt


_batched_stage2_per_tok_compiled = torch.compile(_batched_stage2_per_tok_eager, dynamic=False)


def a2s2_per_token_nll_and_prob(
    readout: Any,
    xc_norm: Tensor,
    targets: Tensor,
    eval_mode: bool = False,
    precomputed_ro: dict[str, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor], tuple[Tensor, Tensor]]:
    """Compute per-token `(nll_vocab, p_vocab_det, valid_tok, ro_h, ctrl)` from `A2+S2` with `0` `exp`."""
    rc = readout.rc
    work_dt = xc_norm.dtype
    ro_h = (
        precomputed_ro
        if precomputed_ro is not None
        else readout._prepare_weights(work_dt, use_ste=(bool(rc.enable_int8_ste) and not eval_mode))
    )
    s_root, d_root = readout.compute_ctrl(xc_norm, ro_h["beta_eff"])
    z_flat = xc_norm.reshape(-1, int(rc.d_model_ri))
    y_flat = targets.reshape(-1).to(torch.long)
    n_tok, v_valid, v_head, k_cl = int(z_flat.size(0)), int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters)

    valid_tok = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = torch.where(valid_tok, y_flat, y_flat.new_zeros(()))
    is_tail = valid_tok & (y_flat >= v_head)
    cl_y = torch.where(is_tail, readout.aux_tok_cluster[y_safe].to(torch.long), y_flat.new_full((), k_cl))
    sl_y = torch.where(is_tail, readout.aux_tok_slot[y_safe].to(torch.long), y_flat.new_zeros(()))
    y_root = torch.where(valid_tok, torch.where(is_tail, v_head + cl_y, y_safe), y_flat.new_full((), -1))

    c_sz = min(n_tok, max(256, int(rc.chunk_tokens)))
    can_c = bool(z_flat.is_cuda and z_flat.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
    nll_r_parts, p_r_parts = [], []
    for s0 in range(0, n_tok, c_sz):
        s1 = min(n_tok, s0 + c_sz)
        fn = _s2_root_chunk_nll_prob_compiled if (can_c and (s1 - s0) == c_sz) else _s2_root_chunk_nll_prob_eager
        if (not eval_mode) and torch.is_grad_enabled():
            nr_c, pr_c = torch.utils.checkpoint.checkpoint(
                fn, z_flat[s0:s1], ro_h["w_root_eff"], ro_h["w_root_pos"], s_root[s0:s1], d_root[s0:s1], ro_h["gamma_coinc"], y_root[s0:s1], use_reentrant=False
            )
        else:
            nr_c, pr_c = fn(z_flat[s0:s1], ro_h["w_root_eff"], ro_h["w_root_pos"], s_root[s0:s1], d_root[s0:s1], ro_h["gamma_coinc"], y_root[s0:s1])
        nll_r_parts.append(nr_c)
        p_r_parts.append(pr_c)
    nll_root = torch.cat(nll_r_parts, dim=0)
    p_root = torch.cat(p_r_parts, dim=0)

    z_proj = torch.matmul(z_flat, ro_h["p_tail"]).float()
    z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
    s_fine = s_root * ro_h["beta_fine_ratio"]
    d_fine = d_root + readout.lo_bias_fine.float()
    b_cap = min(n_tok, max(int(rc.bucket_tok_cap), int(math.ceil(4.0 * float(n_tok) / float(max(1, k_cl))))))
    order = torch.argsort(cl_y)
    cl_sorted = cl_y[order]
    cl_ids = torch.arange(k_cl, device=z_flat.device, dtype=torch.long)
    starts = torch.searchsorted(cl_sorted, cl_ids, right=False)
    ends = torch.searchsorted(cl_sorted, cl_ids, right=True)
    bkt_ar = torch.arange(b_cap, device=z_flat.device, dtype=torch.long).unsqueeze(0)
    bkt_valid = bkt_ar < (ends - starts).unsqueeze(1)
    tok_idx = order[torch.minimum(starts.unsqueeze(1) + bkt_ar, cl_ids.new_full((), max(0, n_tok - 1)))]
    sl_valid = torch.stack((sl_y[tok_idx].to(torch.long), bkt_valid.to(torch.long)), dim=0)
    fn2 = _batched_stage2_per_tok_compiled if can_c else _batched_stage2_per_tok_eager
    nll_bkt, p_bkt = fn2(z_fine[tok_idx], ro_h["w_fine_eff"], ro_h["w_fine_pos"], readout.aux_slot_mask.float(), s_fine[tok_idx], d_fine[tok_idx], ro_h["gamma_fine"], sl_valid)

    nll_fine = nll_root.new_zeros((n_tok,))
    p_fine = p_root.new_ones((n_tok,))
    valid_flat_idx = tok_idx[bkt_valid]
    nll_fine = nll_fine.index_put((valid_flat_idx,), nll_bkt[bkt_valid])
    p_fine = p_fine.index_put((valid_flat_idx,), p_bkt[bkt_valid])

    nll_vocab = nll_root + nll_fine
    p_vocab_det = torch.maximum(p_root * p_fine, p_root.new_full((), 1.0e-30))
    return nll_vocab, p_vocab_det, valid_tok, ro_h, (s_root, d_root)


# ==============================================================================
# 2. `SR-2a`: Gate-G4 Pure-Quantum Born `CPLM` In-Context Copy/Pointer Head
# ==============================================================================
def _copy_pointer_probs_eager(
    q_c: Tensor,
    k_c: Tensor,
    tokens: Tensor,
    targets: Tensor,
    doc_ids: Tensor,
    gamma_c: Tensor,
    eps_c: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute `(p_copy_tgt, in_ctx_hit)` for strictly causal `s < t` same-doc Born pointer (`0` `exp`)."""
    bsz, seq_t, _ = q_c.shape
    r = torch.bmm(q_c, k_c.transpose(1, 2)).float()
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gamma_c.float() * (s2 * s2)
    t_idx = torch.arange(seq_t, device=q_c.device)
    valid = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
    w_m = torch.where(valid, w, w.new_zeros(()))
    z_c = w_m.sum(dim=-1, keepdim=True) + eps_c.float()
    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = (w_m * match.float()).sum(dim=-1) / z_c.squeeze(-1)
    in_ctx = match.any(dim=-1)
    return p_copy_tgt, in_ctx


_copy_pointer_probs_compiled = torch.compile(_copy_pointer_probs_eager, dynamic=False)


class AtgBornCopyPointerHead(nn.Module):
    """Gate-G4 `pure_quantum` Born `CPLM` causal in-context copy/pointer head (`d_copy = 64`)."""

    def __init__(self, d_real: int, d_copy: int = SR2_COPY_DIM, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.d_real = int(d_real)
        self.d_copy = int(d_copy)
        self.q_copy_proj = nn.Linear(self.d_real, self.d_copy, bias=False, dtype=dtype)
        self.k_copy_proj = nn.Linear(self.d_real, self.d_copy, bias=False, dtype=dtype)
        self.copy_gate_proj = nn.Linear(self.d_real, 1, bias=False, dtype=dtype)
        self.copy_gate_bias = nn.Parameter(torch.full((), SR2_COPY_GATE_BIAS_INIT, dtype=torch.float32))
        self.copy_vac_raw = nn.Parameter(torch.full((), W110_CUDA_VAC_RAW_INIT, dtype=torch.float32))
        self.copy_gamma_raw = nn.Parameter(torch.full((), W110_CUDA_GAMMA_RAW_INIT, dtype=torch.float32))

    @torch.no_grad()
    def reset_copy_parameters(self, rng: Any) -> None:
        """Deterministic semi-ortho init for `q_copy`/`k_copy` and quiet-gate init (`g_t ~ 0.019`)."""
        for proj in (self.q_copy_proj, self.k_copy_proj):
            a = rng.standard_normal(proj.weight.shape).astype(np.float32)
            u, _, vt = np.linalg.svd(a, full_matrices=False)
            proj.weight.copy_(torch.from_numpy((u @ vt).astype(np.float32)).to(proj.weight.dtype))
        self.copy_gate_proj.weight.zero_()
        self.copy_gate_bias.fill_(SR2_COPY_GATE_BIAS_INIT)
        self.copy_vac_raw.fill_(W110_CUDA_VAC_RAW_INIT)
        self.copy_gamma_raw.fill_(W110_CUDA_GAMMA_RAW_INIT)

    def _compute_qk_and_gate(self, xc_norm: Tensor, doc_ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dt = xc_norm.dtype
        q_raw = self.q_copy_proj(xc_norm.to(self.q_copy_proj.weight.dtype)).float()
        k_raw = self.k_copy_proj(xc_norm.to(self.k_copy_proj.weight.dtype)).float()
        q_c = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
        k_n = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
        # Half-key shift on upper d_copy//2 channels enables exact 1-step induction copying (h_{s-1} -> x_s).
        half = self.d_copy // 2
        if k_n.size(1) > 1 and half > 0:
            same_d = (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1)
            k_hi = torch.cat((k_n[:, :1, half:], torch.where(same_d, k_n[:, :-1, half:], k_n[:, 1:, half:])), dim=1)
            k_c = torch.cat((k_n[:, :, :half], k_hi), dim=-1).contiguous()
        else:
            k_c = k_n.contiguous()
        g_raw = self.copy_gate_proj(xc_norm.to(self.copy_gate_proj.weight.dtype)).float().squeeze(-1) + self.copy_gate_bias.float()
        g_t = rational_sigmoid_01_torch(g_raw)
        vr = self.copy_vac_raw.float()
        eps_c = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
        gam_c = self.copy_gamma_raw.float() * self.copy_gamma_raw.float()
        return q_c, k_c, g_t, gam_c, eps_c

    def forward_blended_loss(
        self,
        readout: Any,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        eval_mode: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Compute exact probability-blended NLL `-log((1-g_t) p_vocab + g_t p_copy)` (`0` `exp`)."""
        nll_vocab, p_vocab_det, valid_tok, _, _ = a2s2_per_token_nll_and_prob(
            readout, xc_norm, targets, eval_mode=eval_mode, precomputed_ro=precomputed_ro
        )
        q_c, k_c, g_t, gam_c, eps_c = self._compute_qk_and_gate(xc_norm, doc_ids)
        can_c = bool(q_c.is_cuda and q_c.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
        fn = _copy_pointer_probs_compiled if can_c else _copy_pointer_probs_eager
        p_copy_tgt, _ = fn(q_c, k_c, tokens, targets, doc_ids, gam_c, eps_c)

        g_flat = g_t.reshape(-1)
        pc_flat = p_copy_tgt.reshape(-1)
        p_mix = torch.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + SR2_COPY_PROB_FLOOR, g_flat.new_full((), SR2_COPY_PROB_FLOOR))
        r_vocab = ((1.0 - g_flat) * p_vocab_det / p_mix).detach()
        loss_tok = (-torch.log(p_mix)) + r_vocab * (nll_vocab - nll_vocab.detach())
        inv_den = 1.0 / torch.maximum(valid_tok.float().sum(), g_flat.new_ones(()))
        return torch.where(valid_tok, loss_tok, loss_tok.new_zeros(())).sum() * inv_den

    @torch.no_grad()
    def evaluate_batch_blended(
        self,
        readout: Any,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> dict[str, float]:
        """Evaluate exact blended NLL, vocab-only NLL, copy-hit savings, Top-1, and `g_t` stats."""
        nll_vocab, p_vocab_det, valid_tok, ro_h, ctrl = a2s2_per_token_nll_and_prob(
            readout, xc_norm, targets, eval_mode=True, precomputed_ro=precomputed_ro
        )
        q_c, k_c, g_t, gam_c, eps_c = self._compute_qk_and_gate(xc_norm, doc_ids)
        p_copy_tgt, in_ctx = _copy_pointer_probs_eager(q_c, k_c, tokens, targets, doc_ids, gam_c, eps_c)
        g_flat, pc_flat, hit_flat = g_t.reshape(-1), p_copy_tgt.reshape(-1), in_ctx.reshape(-1) & valid_tok
        p_mix = torch.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat, g_flat.new_full((), 1.0e-30))
        nll_mix = -torch.log(p_mix)

        # Compute exact blended Top-1: compare top vocab token vs top copy context token per position.
        bsz, seq_t, _ = xc_norm.shape
        rc = readout.rc
        v_head = int(rc.head_vocab)
        w_root_eff, w_root_pos = ro_h["w_root_eff"], ro_h["w_root_pos"]
        s_flat, d_flat = ctrl
        xc_flat = xc_norm.reshape(-1, int(rc.d_model_ri))
        y_flat = targets.reshape(-1).to(torch.long)
        t_idx = torch.arange(seq_t, device=q_c.device)
        r_all = torch.bmm(q_c, k_c.transpose(1, 2)).float()
        u_aa = 0.5 * r_all * (1.0 + r_all)
        s_all = u_aa * u_aa
        s2_all = s_all * s_all
        w_all = torch.where((t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :]), s2_all + gam_c * (s2_all * s2_all), s2_all.new_zeros(()))
        alpha_all = w_all / (w_all.sum(dim=-1, keepdim=True) + eps_c)
        # Best copy candidate per (b, t) = argmax_s alpha_{t,s}
        top_copy_pos = alpha_all.argmax(dim=-1)
        top_copy_tok = tokens.gather(dim=1, index=top_copy_pos).reshape(-1)
        top_copy_prob = (alpha_all * ((tokens[:, None, :] == top_copy_tok.view(bsz, seq_t, 1)) & ((t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :]))).float()).sum(dim=-1).reshape(-1)

        hits = 0
        n_tok = int(xc_flat.size(0))
        for c0 in range(0, n_tok, SR2_COPY_EVAL_CHUNK):
            c1 = min(n_tok, c0 + SR2_COPY_EVAL_CHUNK)
            r_raw = torch.mm(xc_flat[c0:c1], w_root_eff.t()).float()
            r_eff = r_raw + ro_h["gamma_coinc"] * (r_raw * r_raw * r_raw)
            u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_flat[c0:c1].unsqueeze(-1) * r_eff - d_flat[c0:c1].unsqueeze(-1))
            up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + torch.sqrt(u * u + W110_CUDA_HOMODYNE_RAMP_EPS)), u.new_zeros(()))
            up_m = up.amax(dim=-1)
            inv_u = 1.0 / torch.where(up_m > W110_CUDA_HOMODYNE_UP_SWITCH, up_m, up_m.new_ones(()))
            u_s = up * inv_u.unsqueeze(-1)
            u4 = (u_s * u_s).pow(2)
            iu8 = inv_u.pow(8)
            intens = w_root_pos.unsqueeze(0) * (u4 * u4) + W110_CUDA_HOMODYNE_FLOOR * iu8.unsqueeze(-1)
            z_r = intens.sum(dim=-1, keepdim=True)
            probs_r = intens / torch.maximum(z_r, z_r.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
            top_v_prob, pred_r = probs_r.max(dim=-1)
            cp_tok_c = top_copy_tok[c0:c1]
            cp_is_head = cp_tok_c < v_head
            row_c = torch.arange(c1 - c0, device=xc_flat.device)
            cp_v_prob = torch.where(cp_is_head, probs_r[row_c, torch.where(cp_is_head, cp_tok_c, cp_tok_c.new_zeros(()))], probs_r.new_zeros(()))
            p_mix_vocab_top = (1.0 - g_flat[c0:c1]) * top_v_prob
            p_mix_copy_top = (1.0 - g_flat[c0:c1]) * cp_v_prob + g_flat[c0:c1] * top_copy_prob[c0:c1]
            pick_copy = p_mix_copy_top > p_mix_vocab_top
            pred_tok = torch.where(pick_copy, cp_tok_c, pred_r)
            y_c = y_flat[c0:c1]
            v_c = valid_tok[c0:c1]
            hits += int(((pred_tok == y_c) & v_c & (pick_copy | (pred_r < v_head))).sum().item())
            # Exact Stage-2 fine-cluster Top-1 when vocab head wins and predicts a tail cluster.
            tail_cl_hit = (~pick_copy) & v_c & (pred_r >= v_head) & (y_c >= v_head)
            if tail_cl_hit.any():
                y_safe_c = torch.where(v_c, y_c, y_c.new_zeros(()))
                y_cl_c = readout.aux_tok_cluster[y_safe_c].to(torch.long)
                y_sl_c = readout.aux_tok_slot[y_safe_c].to(torch.long)
                t_idx_c = torch.nonzero(tail_cl_hit & ((pred_r - v_head) == y_cl_c), as_tuple=False).squeeze(-1)
                if t_idx_c.numel() > 0:
                    zp = torch.matmul(xc_flat[c0:c1][t_idx_c], ro_h["p_tail"]).float()
                    zf = (zp * torch.rsqrt((zp * zp).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(xc_flat.dtype)
                    pcl = pred_r[t_idx_c] - v_head
                    rf_raw = torch.bmm(ro_h["w_fine_eff"][pcl].to(zf.dtype), zf.unsqueeze(-1)).squeeze(-1).float()
                    rf_eff = rf_raw + ro_h["gamma_fine"] * (rf_raw * rf_raw * rf_raw)
                    uf = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * ((s_flat[c0:c1][t_idx_c] * ro_h["beta_fine_ratio"]).unsqueeze(-1) * rf_eff - (d_flat[c0:c1][t_idx_c] + readout.lo_bias_fine.float()).unsqueeze(-1))
                    upf = torch.where(uf >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (uf + torch.sqrt(uf * uf + W110_CUDA_HOMODYNE_RAMP_EPS)), uf.new_zeros(()))
                    upf_s = torch.minimum(upf, upf.new_full((), W110_CUDA_HOMODYNE_UP_SWITCH))
                    pred_sl = torch.argmax(ro_h["w_fine_pos"][pcl] * (upf_s * upf_s).pow(4), dim=-1)
                    hits += int((pred_sl == y_sl_c[t_idx_c]).sum().item())

        v_f = valid_tok.float()
        h_f = hit_flat.float()
        return {
            "nll_sum": float((nll_mix * v_f).sum().item()),
            "vocab_nll_sum": float((nll_vocab * v_f).sum().item()),
            "hit_nll_sum": float((nll_mix * h_f).sum().item()),
            "hit_vocab_nll_sum": float((nll_vocab * h_f).sum().item()),
            "hits": int(hits),
            "n_valid": int(valid_tok.sum().item()),
            "n_in_ctx": int(hit_flat.sum().item()),
            "g_sum": float((g_flat * v_f).sum().item()),
            "g_max": float(g_flat.max().item()),
        }


# ==============================================================================
# 3. `SR-2b`: Horvitz-Thompson Sampled (`K=4096`) -> Full (`50,304`) Flat Homodyne
# ==============================================================================
def _s2_ht_sampled_slice_eager(
    z_s: Tensor,
    w_sub: Tensor,
    s_s: Tensor,
    d_s: Tensor,
    gamma_c: Tensor,
    povm_sub: Tensor,
    ht_mult: Tensor,
    local_t: Tensor,
) -> Tensor:
    """Exact Horvitz-Thompson unbiased `S2` (`u^8`) Homodyne CE over `K` shared candidates (`0` `exp`)."""
    fl = W110_CUDA_SAFE_DIV_FLOOR
    r_raw = torch.mm(z_s, w_sub.t()).float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * torch.rsqrt(u2_e)), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    w_ht = ht_mult * povm_sub
    fl_ht_sum = ht_mult.sum() * W110_CUDA_HOMODYNE_FLOOR
    z_hat = torch.maximum((w_ht.unsqueeze(0) * (u4 * u4)).sum(dim=-1) + fl_ht_sum * iu8, u4.new_full((), fl))

    valid = local_t >= 0
    safe_l = torch.where(valid, local_t, local_t.new_zeros(()))
    row_i = torch.arange(z_s.size(0), device=z_s.device, dtype=torch.long)
    u_y = u[row_i, safe_l]
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl))),
        u_y.new_full((), fl),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = povm_sub[safe_l]
    i_tgt = torch.maximum(wp_y * (uy4 * uy4) + W110_CUDA_HOMODYNE_FLOOR * iu8, z_hat.new_full((), fl))
    nll = torch.where(valid, torch.log(z_hat) - torch.log(i_tgt), z_hat.new_zeros(()))
    return nll.sum()


_s2_ht_sampled_slice_compiled = torch.compile(_s2_ht_sampled_slice_eager, dynamic=False)


def _s2_ht_sampled_slice_per_tok_eager(
    z_s: Tensor,
    w_sub: Tensor,
    s_s: Tensor,
    d_s: Tensor,
    gamma_c: Tensor,
    povm_sub: Tensor,
    ht_mult: Tensor,
    local_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Per-token Horvitz-Thompson `S2` (`u^8`) returning `(nll_tok, p_vocab_det)` (`0` `exp`)."""
    fl = W110_CUDA_SAFE_DIV_FLOOR
    r_raw = torch.mm(z_s, w_sub.t()).float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * torch.rsqrt(u2_e)), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    w_ht = ht_mult * povm_sub
    fl_ht_sum = ht_mult.sum() * W110_CUDA_HOMODYNE_FLOOR
    z_hat = torch.maximum((w_ht.unsqueeze(0) * (u4 * u4)).sum(dim=-1) + fl_ht_sum * iu8, u4.new_full((), fl))

    valid = local_t >= 0
    safe_l = torch.where(valid, local_t, local_t.new_zeros(()))
    row_i = torch.arange(z_s.size(0), device=z_s.device, dtype=torch.long)
    u_y = u[row_i, safe_l]
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl))),
        u_y.new_full((), fl),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = povm_sub[safe_l]
    i_tgt = torch.maximum(wp_y * (uy4 * uy4) + W110_CUDA_HOMODYNE_FLOOR * iu8, z_hat.new_full((), fl))
    nll = torch.where(valid, torch.log(z_hat) - torch.log(i_tgt), z_hat.new_zeros(()))
    p_det = torch.where(valid, torch.maximum(i_tgt / z_hat, z_hat.new_full((), 1.0e-30)), z_hat.new_ones(())).detach()
    return nll, p_det


_s2_ht_sampled_slice_per_tok_compiled = torch.compile(_s2_ht_sampled_slice_per_tok_eager, dynamic=False)


class AtgSampledFlatHomodyneReadout(nn.Module):
    """Native PyTorch/Triton Horvitz-Thompson Sampled (`K=4096`) -> Full (`50,304`) `flat_homodyne` Born readout."""

    def __init__(
        self,
        rc: Wave110CudaReadoutConfig,
        dtype: torch.dtype,
        k_sample: int = SR2_SAMPLED_K,
        use_born_sharpness: bool = False,
    ) -> None:
        super().__init__()
        self.rc = rc
        self.d_ri = int(rc.d_model_ri)
        self.valid_vocab = int(rc.vocab_size)
        self.vocab_pad = int(rc.vocab_pad)
        self.k_sample = min(int(k_sample), self.valid_vocab)
        self.slice_tokens = min(int(rc.chunk_tokens), OP26_HPLUS_SLICE_TOKENS)
        self.sampled_mode: bool = True
        self.use_born_sharpness: bool = bool(use_born_sharpness)

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, W110_CUDA_VACUUM_DIM, bias=False, dtype=dtype)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dtype)
        self.w_vocab = nn.Parameter(torch.empty((self.vocab_pad, self.d_ri), dtype=dtype))
        self.povm_theta = nn.Parameter(torch.zeros((self.valid_vocab,), dtype=torch.float32))
        self.sharpness_proj: nn.Linear | None = None
        if self.use_born_sharpness:
            self.sharpness_proj = nn.Linear(self.d_ri, 1, bias=True, dtype=torch.float32)
            with torch.no_grad():
                self.sharpness_proj.weight.zero_()
                self.sharpness_proj.bias.fill_(-6.0)

    def compute_gamma_sharp(self, z_flat: Tensor) -> Tensor:
        """Per-token Bounded Rational Born Sharpness `γ(h) = 4.0 * rat_sig(W_γ @ rms_norm(h) + b_γ)` (`W145 T3_B`)."""
        assert self.sharpness_proj is not None
        zf = z_flat.float()
        h_rms = zf * torch.rsqrt((zf * zf).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        u_g = torch.nn.functional.linear(h_rms, self.sharpness_proj.weight.float(), self.sharpness_proj.bias.float()).squeeze(-1)
        return 4.0 * rational_sigmoid_01_torch(u_g)

    def _compute_ctrl_and_scalars(self, z_flat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rc = self.rc
        beta_eff = compute_capped_beta_eff_torch(self.b_raw, self.d_ri, rc.beta_floor_ratio, rc.beta_slope, rc.beta_max)
        zp = z_flat.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        s_row = beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        d_row = W110_CUDA_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        g_r = self.coinc_raw.float()
        gamma_c = float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r))
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=z_flat.device, dtype=torch.float32))
        return s_row, d_row, gamma_c, povm_w

    def _row_norm(self, w: Tensor, work_dt: torch.dtype) -> Tensor:
        wf = w.float()
        return (wf * torch.rsqrt((wf * wf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)

    @torch.no_grad()
    def _sample_ht_candidates(self, t_slice: Tensor, povm_w: Tensor, k_sz: int) -> tuple[Tensor, Tensor, Tensor]:
        """Exact stratified without-replacement Horvitz-Thompson candidate set (in-batch targets + top-1024 head deterministic)."""
        dev, v_val = t_slice.device, self.valid_vocab
        valid = (t_slice >= 0) & (t_slice < v_val)
        safe_t = torch.where(valid, t_slice, t_slice.new_zeros(()))
        is_fixed = torch.zeros((v_val,), device=dev, dtype=torch.bool)
        is_fixed.index_fill_(0, safe_t[valid], True)
        if k_sz >= v_val:
            cand_ids = torch.arange(v_val, device=dev, dtype=torch.long)
            ht_mult = torch.ones((v_val,), device=dev, dtype=torch.float32)
            local_t = torch.where(valid, safe_t, t_slice.new_full((), -1))
            return cand_ids, ht_mult, local_t
        # Stratify top-1024 highest-mass POVM head tokens deterministically (q=1) to eliminate Zipf Jensen variance.
        n_head_fix = min(1024, max(0, k_sz - int(t_slice.numel()) - 256))
        if n_head_fix > 0:
            _, top_h = torch.topk(povm_w.detach(), k=n_head_fix, largest=True)
            is_fixed.index_fill_(0, top_h, True)
        keys = torch.rand((v_val,), device=dev, dtype=torch.float32)
        keys = torch.where(is_fixed, keys.new_full((), -1.0), keys)
        _, cand_ids = torch.topk(keys, k=k_sz, largest=False)
        is_c_fix = is_fixed[cand_ids]
        n_fix = is_c_fix.float().sum()
        n_neg = torch.maximum(n_fix.new_full((), float(k_sz)) - n_fix, n_fix.new_ones(()))
        neg_m = (float(v_val) - n_fix) / n_neg
        ht_mult = torch.where(is_c_fix, n_fix.new_ones(()), neg_m)
        v2l = torch.full((v_val,), -1, device=dev, dtype=torch.long)
        v2l[cand_ids] = torch.arange(k_sz, device=dev, dtype=torch.long)
        local_t = torch.where(valid, v2l[safe_t], t_slice.new_full((), -1))
        return cand_ids, ht_mult, local_t

    def forward_loss(self, xc_norm: Tensor, targets: Tensor, eval_mode: bool = False, k_override: int = 0) -> Tensor:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        t_flat = targets.reshape(-1).to(torch.long)
        s_row, d_row, gamma_c, povm_w = self._compute_ctrl_and_scalars(z_flat)
        use_sampled = (not bool(eval_mode)) and (bool(self.sampled_mode) or int(k_override) > 0)
        if use_sampled:
            k_sz = int(k_override) if int(k_override) > 0 else self.k_sample
            n_tok = int(z_flat.size(0))
            sl_sz = min(n_tok, SR2_SAMPLED_SLICE_TOKENS)
            can_c = bool(z_flat.is_cuda and z_flat.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
            nll_sum = z_flat.new_zeros((), dtype=torch.float32)
            for s0 in range(0, n_tok, sl_sz):
                s1 = min(n_tok, s0 + sl_sz)
                cand_ids, ht_mult, local_t = self._sample_ht_candidates(t_flat[s0:s1], povm_w, k_sz)
                w_sub = self._row_norm(self.w_vocab[cand_ids], z_flat.dtype)
                povm_sub = povm_w[cand_ids]
                fn = _s2_ht_sampled_slice_compiled if (can_c and (s1 - s0) == sl_sz and k_sz == self.k_sample) else _s2_ht_sampled_slice_eager
                nll_sum = nll_sum + fn(z_flat[s0:s1], w_sub, s_row[s0:s1], d_row[s0:s1], gamma_c, povm_sub, ht_mult, local_t)
            denom = torch.maximum(((t_flat >= 0) & (t_flat < self.valid_vocab)).float().sum(), nll_sum.new_ones(()))
            return nll_sum / denom

        w_norm = self._row_norm(self.w_vocab, z_flat.dtype)
        meta = _S2FlatCEMeta(slice_tokens=self.slice_tokens, valid_vocab=self.valid_vocab, save_scores_bf16=True, bf16_grad_w_accum=True)
        return _FastS2FlatCEFn.apply(z_flat, w_norm, torch.stack((s_row, d_row), dim=0), gamma_c, povm_w, t_flat, meta)

    def forward_per_token_nll_and_prob(
        self, xc_norm: Tensor, targets: Tensor, eval_mode: bool = False, k_override: int = 0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return per-token `(nll_vocab, p_vocab_det, valid_tok)` for both sampled (`K=4096`) and full (`50,304`) phases."""
        z_flat = xc_norm.reshape(-1, self.d_ri)
        t_flat = targets.reshape(-1).to(torch.long)
        valid_tok = (t_flat >= 0) & (t_flat < self.valid_vocab)
        s_row, d_row, gamma_c, povm_w = self._compute_ctrl_and_scalars(z_flat)
        g_sh = self.compute_gamma_sharp(z_flat) if self.sharpness_proj is not None else None
        use_sampled = (not bool(eval_mode)) and (bool(self.sampled_mode) or int(k_override) > 0)
        if use_sampled:
            k_sz = int(k_override) if int(k_override) > 0 else self.k_sample
            n_tok = int(z_flat.size(0))
            sl_sz = min(n_tok, SR2_SAMPLED_SLICE_TOKENS)
            can_c = bool(z_flat.is_cuda and z_flat.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
            nll_parts: list[Tensor] = []
            p_parts: list[Tensor] = []
            if g_sh is not None:
                from qdlblocks.layers.atg_pass15_modules import (
                    _s2_ht_sampled_sharp_per_tok_compiled,
                    _s2_ht_sampled_sharp_per_tok_eager,
                )
            for s0 in range(0, n_tok, sl_sz):
                s1 = min(n_tok, s0 + sl_sz)
                cand_ids, ht_mult, local_t = self._sample_ht_candidates(t_flat[s0:s1], povm_w, k_sz)
                w_sub = self._row_norm(self.w_vocab[cand_ids], z_flat.dtype)
                povm_sub = povm_w[cand_ids]
                if g_sh is not None:
                    fn_sh = _s2_ht_sampled_sharp_per_tok_compiled if (can_c and (s1 - s0) == sl_sz and k_sz == self.k_sample) else _s2_ht_sampled_sharp_per_tok_eager
                    sdg_s = torch.stack((s_row[s0:s1], d_row[s0:s1], g_sh[s0:s1]), dim=0)
                    ns, ps = fn_sh(z_flat[s0:s1], w_sub, sdg_s, gamma_c, povm_sub, ht_mult, local_t)
                else:
                    fn = _s2_ht_sampled_slice_per_tok_compiled if (can_c and (s1 - s0) == sl_sz and k_sz == self.k_sample) else _s2_ht_sampled_slice_per_tok_eager
                    ns, ps = fn(z_flat[s0:s1], w_sub, s_row[s0:s1], d_row[s0:s1], gamma_c, povm_sub, ht_mult, local_t)
                nll_parts.append(ns)
                p_parts.append(ps)
            return torch.cat(nll_parts, dim=0), torch.cat(p_parts, dim=0), valid_tok

        w_norm = self._row_norm(self.w_vocab, z_flat.dtype)
        meta = _S2FlatCEMeta(slice_tokens=self.slice_tokens, valid_vocab=self.valid_vocab, save_scores_bf16=True, bf16_grad_w_accum=True)
        if g_sh is not None:
            from qdlblocks.layers.atg_pass15_modules import _FastS2FlatSharpPerTokCEFn

            nll_all, p_det = _FastS2FlatSharpPerTokCEFn.apply(z_flat, w_norm, torch.stack((s_row, d_row, g_sh), dim=0), gamma_c, povm_w, t_flat, meta)
            return nll_all, p_det, valid_tok
        nll_all, p_det = _FastS2FlatPerTokCEFn.apply(z_flat, w_norm, torch.stack((s_row, d_row), dim=0), gamma_c, povm_w, t_flat, meta)
        return nll_all, p_det, valid_tok

    @torch.no_grad()
    def prepare_eval_weights(self, work_dt: torch.dtype) -> dict[str, Tensor]:
        w_n = self._row_norm(self.w_vocab[: self.valid_vocab], work_dt)
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=self.povm_theta.device, dtype=torch.float32))
        return {"w_cs_t": w_n.t().contiguous(), "povm_w": povm_w}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self, xc_norm: Tensor, targets: Tensor, precomputed_ro: dict[str, Tensor] | None = None
    ) -> tuple[float, int, int]:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        s_row, d_row, gamma_c, povm_live = self._compute_ctrl_and_scalars(z_flat)
        if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
            w_t, povm_w = precomputed_ro["w_cs_t"].to(dtype=z_flat.dtype), precomputed_ro["povm_w"]
        else:
            w_t, povm_w = self._row_norm(self.w_vocab[: self.valid_vocab], z_flat.dtype).t().contiguous(), povm_live
        t_flat = targets.reshape(-1)
        n_tok = int(z_flat.size(0))
        use_c = bool(z_flat.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_acc, hits_acc, tok_acc = z_flat.new_zeros((), dtype=torch.float32), z_flat.new_zeros((), dtype=torch.int64), z_flat.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            fn = _s2_flat_slice_eval_compiled if (use_c and (s1 - s0) == self.slice_tokens) else _s2_flat_slice_eval_eager
            nll_s, h_s, c_s = fn(z_flat[s0:s1], w_t, t_flat[s0:s1], s_row[s0:s1], d_row[s0:s1], gamma_c, povm_w)
            nll_acc, hits_acc, tok_acc = nll_acc + nll_s, hits_acc + h_s, tok_acc + c_s
        return float(nll_acc.item()), int(hits_acc.item()), int(tok_acc.item())


# ==============================================================================
# 4. `EOSBestFit` Zero-Overlap 14-Shard FineWeb Document Packer
# ==============================================================================
class EOSBestFitMultiShardStreamer:
    """Zero-overlap `EOSBestFit` (`<|endoftext|>`-aligned best-fit decreasing) FineWeb multi-shard packer."""

    def __init__(
        self,
        shard_paths: tuple[Path, ...] | list[Path],
        max_streams: int = 64,
        buf_docs: int = SR2_EOS_BESTFIT_BUF_DOCS,
        bos_token_id: int = FINEWEB_BOS_TOKEN_ID,
    ) -> None:
        self.shard_paths = tuple(Path(p) for p in shard_paths)
        self.bos_id = int(bos_token_id)
        self.buf_docs = max(8, int(buf_docs))
        self.mmaps: list[np.ndarray] = []
        self.offsets: list[int] = [0]
        for p in self.shard_paths:
            mm = np.memmap(p, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
            self.mmaps.append(mm)
            self.offsets.append(self.offsets[-1] + int(mm.size))
        self.total_tokens = int(self.offsets[-1])
        self.num_streams = max(1, int(max_streams))
        self.stream_stride = max(1, self.total_tokens // self.num_streams)
        self.stream_starts = [int((i * self.stream_stride) % self.total_tokens) for i in range(self.num_streams)]
        self.stream_pos = list(self.stream_starts)
        self.stream_adv = [0 for _ in range(self.num_streams)]
        self.doc_queues: list[list[np.ndarray]] = [[] for _ in range(self.num_streams)]
        self.docs_packed: int = 0
        self.docs_cropped: int = 0

    def _read_span(self, pos: int, length: int) -> np.ndarray:
        out = np.empty((length,), dtype=np.int64)
        rem, cur, dst = length, pos % self.total_tokens, 0
        while rem > 0:
            s_i = int(np.searchsorted(self.offsets, cur, side="right")) - 1
            s_i = max(0, min(s_i, len(self.mmaps) - 1))
            local = cur - self.offsets[s_i]
            take = min(rem, int(self.mmaps[s_i].size) - local)
            out[dst : dst + take] = self.mmaps[s_i][local : local + take]
            dst += take
            rem -= take
            cur = (cur + take) % self.total_tokens
        return out

    def _refill_docs(self, s_idx: int, min_docs: int) -> None:
        q = self.doc_queues[s_idx]
        while len(q) < min_docs:
            chunk = self._read_span(self.stream_pos[s_idx], 16384)
            bos_pos = np.flatnonzero(chunk == self.bos_id)
            if bos_pos.size < 2:
                self.stream_pos[s_idx] = (self.stream_pos[s_idx] + 16384) % self.total_tokens
                self.stream_adv[s_idx] += 16384
                continue
            for j in range(int(bos_pos.size) - 1):
                doc = chunk[int(bos_pos[j]) : int(bos_pos[j + 1])]
                if doc.size >= 2:
                    q.append(doc)
            adv = int(bos_pos[-1])
            self.stream_pos[s_idx] = (self.stream_pos[s_idx] + adv) % self.total_tokens
            self.stream_adv[s_idx] += adv

    def _pack_one_seq(self, s_idx: int, need_len: int) -> np.ndarray:
        self._refill_docs(s_idx, self.buf_docs)
        q = self.doc_queues[s_idx]
        out = np.empty((need_len,), dtype=np.int64)
        pos = 0
        while pos < need_len:
            if not q:
                self._refill_docs(s_idx, self.buf_docs)
            rem = need_len - pos
            best_i, best_l = -1, -1
            if pos == 0 and int(q[0].size) <= rem:
                best_i, best_l = 0, int(q[0].size)
            else:
                for i, d in enumerate(q):
                    dl = int(d.size)
                    if dl <= rem and dl > best_l:
                        best_i, best_l = i, dl
            if best_i >= 0:
                doc = q.pop(best_i)
                out[pos : pos + best_l] = doc
                pos += best_l
                self.docs_packed += 1
            else:
                # Crop shortest doc to minimize truncation loss, keeping exact BOS start.
                sh_i = min(range(len(q)), key=lambda idx: int(q[idx].size))
                doc = q.pop(sh_i)
                out[pos : pos + rem] = doc[:rem]
                pos += rem
                self.docs_packed += 1
                self.docs_cropped += 1
        return out

    def sample_sequential_batch(
        self, step_idx: int, batch_size: int, seq_len: int, device: torch.device
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        bsz, need = int(batch_size), int(seq_len) + 1
        arr = np.empty((bsz, need), dtype=np.int64)
        base = int(step_idx) * bsz
        for b in range(bsz):
            arr[b] = self._pack_one_seq((base + b) % self.num_streams, need)
        np.clip(arr, 0, VALID_FINEWEB_VOCAB_SIZE - 1, out=arr)
        t_all = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        return t_all[:, :-1].contiguous(), t_all[:, 1:].contiguous(), {"cropped_pct": round(100.0 * self.docs_cropped / max(1, self.docs_packed), 3)}

    def corpus_coverage_stats(self) -> dict[str, Any]:
        max_adv = max(self.stream_adv) if self.stream_adv else 0
        min_adv = min(self.stream_adv) if self.stream_adv else 0
        tot_adv = sum(self.stream_adv)
        return {
            "packing_mode": "eos_best_fit",
            "total_corpus_tokens": int(self.total_tokens),
            "num_streams": int(self.num_streams),
            "stream_stride_tokens": int(self.stream_stride),
            "min_stream_advance_tokens": int(min_adv),
            "max_stream_advance_tokens": int(max_adv),
            "total_cursor_advance_tokens": int(tot_adv),
            "estimated_corpus_passes": round(float(tot_adv) / float(max(1, self.total_tokens)), 4),
            "stream_overlap_detected": bool(max_adv > self.stream_stride),
            "docs_packed": int(self.docs_packed),
            "docs_cropped": int(self.docs_cropped),
            "doc_cropped_pct": round(100.0 * self.docs_cropped / max(1, self.docs_packed), 3),
        }


__all__ = [
    "AtgBornCopyPointerHead",
    "AtgSampledFlatHomodyneReadout",
    "EOSBestFitMultiShardStreamer",
    "SR2_COPY_DIM",
    "SR2_SAMPLED_K",
    "SR2_SAMPLED_SWITCH_TAU",
    "a2s2_per_token_nll_and_prob",
]
