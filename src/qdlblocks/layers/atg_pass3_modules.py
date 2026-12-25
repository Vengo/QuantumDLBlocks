r"""Speedrun Pass 3 Modules: Stacked `SR-3a`/`SR-3b` Multi-Offset Born `CPLM` + Flat Sampled->Full Homodyne & 5-Bucket Calibration Audit.

When to Use This Building Block:
- `SR-3a` (`n_copy_heads = 1`): Stacks `SR-2a` Gate-G4 Born `CPLM` (`d_copy = 64`, 1-token shifted keys)
  directly onto `SR-2b` Stratified-HT Sampled (`K = 4,096`) -> Full (`50,304`) `flat_homodyne` readout
  with exact log-space responsibility autograd in both sampled and full phases (`0` `exp`).
- `SR-3b` (`n_copy_heads = 2`): Multi-offset 2-head Born `CPLM` (`2 x 64r`, `64x64` short-side Grams):
  Head 0 = 1-token shifted bigram induction (`h_{s-1} -> x_s`) + direct `x_s` repeat;
  Head 1 = 2-token shifted trigram/phrase copy (`h_{s-2} -> x_s`) + direct `x_s` repeat;
  with algebraic hierarchical gates `g_{t,1} = g_tot * w_1`, `g_{t,2} = g_tot * (1 - w_1)`.
- `run_pass3_calibration_audit`: Exact 5-bucket Target-Rank CE decomposition (`Rank 1`, `2-5`, `6-50`,
  `51-1000`, `>1000`), `Top-5 - Top-1` gap, final-layer hidden-state Participation Ratio `R_PR`,
  and per-head `CPLM` copy diagnostics on `Rep64K`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from qdlblocks.layers.atg_pass2_modules import (
    SR2_COPY_DIM,
    SR2_COPY_GATE_BIAS_INIT,
    SR2_COPY_PROB_FLOOR,
    SR2_COPY_VAC_EPS,
    SR2_COPY_VAC_SCALE,
    AtgSampledFlatHomodyneReadout,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_HOMODYNE_FLOOR,
    W110_CUDA_HOMODYNE_NEG_CUTOFF,
    W110_CUDA_HOMODYNE_RAMP_EPS,
    W110_CUDA_HOMODYNE_UP_SWITCH,
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    W110_CUDA_SINGLE_FOCK_SCALE,
    rational_sigmoid_01_torch,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_VAC_RAW_INIT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR3_FLAT_EVAL_T_CHUNK: int = 128
SR3_RANK_BUCKET_NAMES: tuple[str, ...] = ("rank_1", "ranks_2_5", "ranks_6_50", "ranks_51_1000", "ranks_gt_1000")


# ==============================================================================
# 1. Batched Multi-Head Causal Born Pointer Kernel (Gate G4 `0` `exp`)
# ==============================================================================
def _multi_head_copy_probs_eager(
    q_c: Tensor,
    k_c: Tensor,
    tokens: Tensor,
    targets: Tensor,
    doc_ids: Tensor,
    gam_c: Tensor,
    eps_c: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute `(p_copy_h [B, H, T], in_ctx [B, T])` for strictly causal `s < t` same-doc Born pointer."""
    bsz, n_h, seq_t, d_c = q_c.shape
    qf = q_c.reshape(bsz * n_h, seq_t, d_c)
    kf = k_c.reshape(bsz * n_h, seq_t, d_c)
    r = torch.bmm(qf, kf.transpose(1, 2)).float().view(bsz, n_h, seq_t, seq_t)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_c.float().view(1, n_h, 1, 1) * (s2 * s2)
    t_idx = torch.arange(seq_t, device=q_c.device)
    valid = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
    w_m = torch.where(valid.unsqueeze(1), w, w.new_zeros(()))
    z_c = w_m.sum(dim=-1, keepdim=True) + eps_c.float().view(1, n_h, 1, 1)
    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_h = (w_m * match.unsqueeze(1).float()).sum(dim=-1) / z_c.squeeze(-1)
    in_ctx = match.any(dim=-1)
    return p_copy_h, in_ctx


_multi_head_copy_probs_compiled = torch.compile(_multi_head_copy_probs_eager, dynamic=False)


def _causal_half_shift(k_n: Tensor, doc_ids: Tensor, shift: int) -> Tensor:
    """Apply strictly causal `shift`-token shift to upper half of `k_n` (`[B, T, d_c]`) within same document."""
    seq_t, d_c = int(k_n.size(1)), int(k_n.size(2))
    half = d_c // 2
    if shift <= 0 or seq_t <= shift or half <= 0:
        return k_n.contiguous()
    same_d = (doc_ids[:, shift:] == doc_ids[:, :-shift]).unsqueeze(-1)
    k_hi_tail = torch.where(same_d, k_n[:, :-shift, half:], k_n[:, shift:, half:])
    k_hi = torch.cat((k_n[:, :shift, half:], k_hi_tail), dim=1)
    return torch.cat((k_n[:, :, :half], k_hi), dim=-1).contiguous()


def _flat_vocab_probs_chunk(
    z_c: Tensor,
    w_t: Tensor,
    s_c: Tensor,
    d_c: Tensor,
    gamma_c: Tensor,
    povm_w: Tensor,
    g_sh: Tensor | None = None,
) -> Tensor:
    """Compute exact full-vocab `(N_c, V_valid)` `S2` (`u^8`) probabilities (`0` `exp`, optional `γ(h)` sharpness)."""
    r_raw = torch.mm(z_c, w_t).float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_c.unsqueeze(-1) * r_eff - d_c.unsqueeze(-1))
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + torch.sqrt(u * u + W110_CUDA_HOMODYNE_RAMP_EPS)), u.new_zeros(()))
    up_m = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_m > W110_CUDA_HOMODYNE_UP_SWITCH, up_m, up_m.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    s2_s = povm_w.unsqueeze(0) * (u4 * u4)
    if g_sh is not None:
        q_s = s2_s / (iu8.unsqueeze(-1) + s2_s)
        intens = s2_s * (1.0 + g_sh.float().unsqueeze(-1) * q_s) + W110_CUDA_HOMODYNE_FLOOR * iu8.unsqueeze(-1)
    else:
        intens = s2_s + W110_CUDA_HOMODYNE_FLOOR * iu8.unsqueeze(-1)
    z_v = torch.maximum(intens.sum(dim=-1, keepdim=True), intens.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    return intens / z_v


# ==============================================================================
# 2. `AtgMultiOffsetBornCopyHead`: `SR-3a` (1-Head) & `SR-3b` (2-Head Multi-Offset)
# ==============================================================================
class AtgMultiOffsetBornCopyHead(nn.Module):
    """Gate-G4 multi-offset Born `CPLM` copy/pointer head stacked cleanly onto `AtgSampledFlatHomodyneReadout`."""

    def __init__(
        self,
        d_real: int,
        n_copy_heads: int = 1,
        d_copy: int = SR2_COPY_DIM,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if int(n_copy_heads) not in (1, 2, 4):
            raise ValueError(f"Unsupported n_copy_heads={n_copy_heads}; expected 1, 2, or 4.")
        self.d_real = int(d_real)
        self.n_copy_heads = int(n_copy_heads)
        self.d_copy = int(d_copy)
        self.head_shifts: tuple[int, ...] = (1,) if self.n_copy_heads == 1 else ((1, 2) if self.n_copy_heads == 2 else (0, 1, 2, 3))
        # Batched 3D `(H, d_copy, d_real)` weights hit `ANVIL2` `real_muon` with exact `64x64` short-side Grams.
        self.q_copy_proj = nn.Parameter(torch.empty((self.n_copy_heads, self.d_copy, self.d_real), dtype=dtype))
        self.k_copy_proj = nn.Parameter(torch.empty((self.n_copy_heads, self.d_copy, self.d_real), dtype=dtype))
        self.copy_gate_proj = nn.Linear(self.d_real, 1, bias=False, dtype=dtype)
        self.copy_gate_bias = nn.Parameter(torch.full((), SR2_COPY_GATE_BIAS_INIT, dtype=torch.float32))
        if self.n_copy_heads == 2:
            self.copy_split_proj: nn.Linear | None = nn.Linear(self.d_real, 1, bias=False, dtype=dtype)
            self.copy_split_bias: nn.Parameter | None = nn.Parameter(torch.zeros((), dtype=torch.float32))
        elif self.n_copy_heads == 4:
            self.copy_split_proj = nn.Linear(self.d_real, 4, bias=False, dtype=dtype)
            self.copy_split_bias = nn.Parameter(torch.zeros((4,), dtype=torch.float32))
        else:
            self.copy_split_proj = None
            self.copy_split_bias = None
        self.copy_vac_raw = nn.Parameter(torch.full((self.n_copy_heads,), W110_CUDA_VAC_RAW_INIT, dtype=torch.float32))
        self.copy_gamma_raw = nn.Parameter(torch.full((self.n_copy_heads,), W110_CUDA_GAMMA_RAW_INIT, dtype=torch.float32))

    @torch.no_grad()
    def reset_copy_parameters(self, rng: Any) -> None:
        """Deterministic semi-ortho init per head (`64x1024`) and quiet-gate init (`g_tot ~ 0.019`, `w_1 = 0.50`)."""
        for param in (self.q_copy_proj, self.k_copy_proj):
            slices = []
            for _ in range(self.n_copy_heads):
                a = rng.standard_normal((self.d_copy, self.d_real)).astype(np.float32)
                u, _, vt = np.linalg.svd(a, full_matrices=False)
                slices.append((u @ vt).astype(np.float32))
            param.copy_(torch.from_numpy(np.stack(slices, axis=0)).to(param.dtype))
        self.copy_gate_proj.weight.zero_()
        self.copy_gate_bias.fill_(SR2_COPY_GATE_BIAS_INIT)
        if self.copy_split_proj is not None and self.copy_split_bias is not None:
            self.copy_split_proj.weight.zero_()
            self.copy_split_bias.zero_()
        self.copy_vac_raw.fill_(W110_CUDA_VAC_RAW_INIT)
        self.copy_gamma_raw.fill_(W110_CUDA_GAMMA_RAW_INIT)

    def _compute_qk_and_gates(
        self, xc_norm: Tensor, doc_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute `(q_c, k_c, g_tot, g_heads, w_h1, gam_c, eps_c)` with shifts `(1,)` or `(1, 2)`."""
        bsz, seq_t, _ = xc_norm.shape
        dt = xc_norm.dtype
        x_in = xc_norm.to(self.q_copy_proj.dtype).reshape(bsz * seq_t, self.d_real)
        wq = self.q_copy_proj.reshape(self.n_copy_heads * self.d_copy, self.d_real)
        wk = self.k_copy_proj.reshape(self.n_copy_heads * self.d_copy, self.d_real)
        q_raw = torch.mm(x_in, wq.t()).float().view(bsz, seq_t, self.n_copy_heads, self.d_copy).permute(0, 2, 1, 3)
        k_raw = torch.mm(x_in, wk.t()).float().view(bsz, seq_t, self.n_copy_heads, self.d_copy).permute(0, 2, 1, 3)
        q_c = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt).contiguous()
        k_n = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)

        k_c = torch.stack([_causal_half_shift(k_n[:, h_i], doc_ids, shift=sh) for h_i, sh in enumerate(self.head_shifts)], dim=1).contiguous()

        x_g = xc_norm.to(self.copy_gate_proj.weight.dtype)
        g_raw = self.copy_gate_proj(x_g).float().squeeze(-1) + self.copy_gate_bias.float()
        g_tot = rational_sigmoid_01_torch(g_raw)
        if self.n_copy_heads == 2 and self.copy_split_proj is not None and self.copy_split_bias is not None:
            s_raw = self.copy_split_proj(x_g).float().squeeze(-1) + self.copy_split_bias.float()
            w_h1 = rational_sigmoid_01_torch(s_raw)
            w_all = torch.stack((w_h1, 1.0 - w_h1), dim=-1)
            g_heads = g_tot.unsqueeze(1) * w_all.transpose(1, 2)
        elif self.n_copy_heads == 4 and self.copy_split_proj is not None and self.copy_split_bias is not None:
            # Symmetric algebraic simplex gating (0 exp): a_h = rational_sigmoid_01^2 + 1e-6, w_h = a_h / sum(a)
            s_raw = self.copy_split_proj(x_g).float() + self.copy_split_bias.float().view(1, 1, -1)
            u_h = rational_sigmoid_01_torch(s_raw)
            a_h = u_h * u_h + 1.0e-6
            w_all = a_h / a_h.sum(dim=-1, keepdim=True)
            g_heads = g_tot.unsqueeze(1) * w_all.transpose(1, 2)
        else:
            w_all = torch.ones((bsz, seq_t, 1), device=xc_norm.device, dtype=torch.float32)
            g_heads = g_tot.unsqueeze(1)
        vr = self.copy_vac_raw.float()
        eps_c = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
        gam_c = self.copy_gamma_raw.float() * self.copy_gamma_raw.float()
        return q_c, k_c, g_tot, g_heads, w_all, gam_c, eps_c

    def forward_blended_flat_loss(
        self,
        readout: AtgSampledFlatHomodyneReadout,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        eval_mode: bool = False,
        k_override: int = 0,
    ) -> Tensor:
        """Exact zero-`exp` probability-blended NLL over sampled (`K=4096`) or full (`50,304`) flat readout."""
        nll_vocab, p_vocab_det, valid_tok = readout.forward_per_token_nll_and_prob(
            xc_norm, targets, eval_mode=eval_mode, k_override=k_override
        )
        q_c, k_c, g_tot, g_heads, _, gam_c, eps_c = self._compute_qk_and_gates(xc_norm, doc_ids)
        can_c = bool(q_c.is_cuda and q_c.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
        fn = _multi_head_copy_probs_compiled if can_c else _multi_head_copy_probs_eager
        p_copy_h, _ = fn(q_c, k_c, tokens, targets, doc_ids, gam_c, eps_c)

        g_flat = g_tot.reshape(-1)
        pc_w = (g_heads * p_copy_h).sum(dim=1).reshape(-1)
        p_mix = torch.maximum((1.0 - g_flat) * p_vocab_det + pc_w + SR2_COPY_PROB_FLOOR, g_flat.new_full((), SR2_COPY_PROB_FLOOR))
        r_vocab = ((1.0 - g_flat) * p_vocab_det / p_mix).detach()
        loss_tok = (-torch.log(p_mix)) + r_vocab * (nll_vocab - nll_vocab.detach())
        inv_den = 1.0 / torch.maximum(valid_tok.float().sum(), g_flat.new_ones(()))
        return torch.where(valid_tok, loss_tok, loss_tok.new_zeros(())).sum() * inv_den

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
        """Unified signature matching `AtgBornCopyPointerHead.forward_blended_loss`."""
        _ = precomputed_ro
        return self.forward_blended_flat_loss(readout, xc_norm, tokens, targets, doc_ids, eval_mode=eval_mode)

    @torch.no_grad()
    def evaluate_batch_blended(
        self,
        readout: Any,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        """Unified signature matching `AtgBornCopyPointerHead.evaluate_batch_blended`."""
        return self.evaluate_flat_blended_batch(
            readout, xc_norm, tokens, targets, doc_ids, precomputed_ro=precomputed_ro, collect_ranks=False
        )

    @torch.no_grad()
    def _compute_alpha_weighted_full(
        self, q_c: Tensor, k_c: Tensor, g_heads: Tensor, doc_ids: Tensor, gam_c: Tensor, eps_c: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return `(alpha_h [B, H, T, T], alpha_mix [B, T, T])` for strictly causal `s < t` same-doc."""
        bsz, n_h, seq_t, d_c = q_c.shape
        r = torch.bmm(q_c.reshape(bsz * n_h, seq_t, d_c), k_c.reshape(bsz * n_h, seq_t, d_c).transpose(1, 2)).float().view(bsz, n_h, seq_t, seq_t)
        u_aa = 0.5 * r * (1.0 + r)
        s = u_aa * u_aa
        s2 = s * s
        t_idx = torch.arange(seq_t, device=q_c.device)
        valid = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
        w_m = torch.where(valid.unsqueeze(1), s2 + gam_c.view(1, n_h, 1, 1) * (s2 * s2), s2.new_zeros(()))
        alpha_h = w_m / (w_m.sum(dim=-1, keepdim=True) + eps_c.view(1, n_h, 1, 1))
        alpha_mix = (alpha_h * g_heads.unsqueeze(-1)).sum(dim=1)
        return alpha_h, alpha_mix

    @torch.no_grad()
    def evaluate_flat_blended_batch(
        self,
        readout: AtgSampledFlatHomodyneReadout,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        precomputed_ro: dict[str, Tensor] | None = None,
        collect_ranks: bool = False,
    ) -> dict[str, Any]:
        """Exact `50,257`-way blended flat eval: exact NLL, exact Top-1, and optional 5-bucket rank audit."""
        bsz, seq_t, d_ri = xc_norm.shape
        v_val = int(readout.valid_vocab)
        z_flat = xc_norm.reshape(-1, d_ri)
        s_row, d_row, gamma_c, povm_live = readout._compute_ctrl_and_scalars(z_flat)
        if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
            w_t, povm_w = precomputed_ro["w_cs_t"].to(dtype=z_flat.dtype), precomputed_ro["povm_w"]
        else:
            w_t, povm_w = readout._row_norm(readout.w_vocab[:v_val], z_flat.dtype).t().contiguous(), povm_live

        q_c, k_c, g_tot, g_heads, w_all, gam_c, eps_c = self._compute_qk_and_gates(xc_norm, doc_ids)
        alpha_h, alpha_mix = self._compute_alpha_weighted_full(q_c, k_c, g_heads, doc_ids, gam_c, eps_c)
        t_idx = torch.arange(seq_t, device=q_c.device)
        valid_pos = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
        match = (tokens[:, None, :] == targets[:, :, None]) & valid_pos
        p_copy_h = (alpha_h * match.unsqueeze(1).float()).sum(dim=-1)
        in_ctx = match.any(dim=-1)

        s_3d, d_3d = s_row.view(bsz, seq_t), d_row.view(bsz, seq_t)
        nll_sum, vocab_nll_sum, hit_nll_sum, hit_vocab_nll_sum = 0.0, 0.0, 0.0, 0.0
        n_h = self.n_copy_heads
        h_hit_nll_sum = [0.0] * n_h
        hits_top1, hits_top5, hits_top50, hits_top1000, n_valid_tot, n_in_ctx_tot = 0, 0, 0, 0, 0, 0
        bkt_cnt = [0] * 5
        bkt_nll = [0.0] * 5
        fl = 1.0e-30

        for t0 in range(0, seq_t, SR3_FLAT_EVAL_T_CHUNK):
            t1 = min(seq_t, t0 + SR3_FLAT_EVAL_T_CHUNK)
            tc = t1 - t0
            zc = xc_norm[:, t0:t1, :].reshape(bsz * tc, d_ri)
            sc = s_3d[:, t0:t1].reshape(bsz * tc)
            dc = d_3d[:, t0:t1].reshape(bsz * tc)
            pv = _flat_vocab_probs_chunk(zc, w_t, sc, dc, gamma_c, povm_w)

            gc = g_tot[:, t0:t1].reshape(bsz * tc)
            probs_mix = (1.0 - gc).unsqueeze(-1) * pv
            tok_ctx = tokens.unsqueeze(1).expand(bsz, tc, seq_t).reshape(bsz * tc, seq_t)
            am_c = alpha_mix[:, t0:t1, :].reshape(bsz * tc, seq_t)
            probs_mix.scatter_add_(1, tok_ctx, am_c)

            yc = targets[:, t0:t1].reshape(bsz * tc).to(torch.long)
            vc = (yc >= 0) & (yc < v_val)
            ys = torch.where(vc, yc, yc.new_zeros(()))
            row_i = torch.arange(bsz * tc, device=zc.device)
            pv_t = torch.maximum(pv[row_i, ys], pv.new_full((), fl))
            pm_t = torch.maximum(probs_mix[row_i, ys], probs_mix.new_full((), fl))
            nll_v = -torch.log(pv_t)
            nll_m = -torch.log(pm_t)
            vf = vc.float()
            hc = in_ctx[:, t0:t1].reshape(bsz * tc) & vc
            hf = hc.float()

            nll_sum += float((nll_m * vf).sum().item())
            vocab_nll_sum += float((nll_v * vf).sum().item())
            hit_nll_sum += float((nll_m * hf).sum().item())
            hit_vocab_nll_sum += float((nll_v * hf).sum().item())
            n_valid_tot += int(vc.sum().item())
            n_in_ctx_tot += int(hc.sum().item())

            pred = probs_mix.argmax(dim=-1)
            hits_top1 += int(((pred == yc) & vc).sum().item())

            if collect_ranks:
                for hi in range(n_h):
                    gh_c = g_heads[:, hi, t0:t1].reshape(bsz * tc)
                    pch_c = p_copy_h[:, hi, t0:t1].reshape(bsz * tc)
                    pm_hi = torch.maximum((1.0 - gh_c) * pv_t + gh_c * pch_c, pv_t.new_full((), fl))
                    h_hit_nll_sum[hi] += float(((-torch.log(pm_hi)) * hf).sum().item())
                ranks = (probs_mix > pm_t.unsqueeze(-1)).sum(dim=-1) + 1
                hits_top5 += int(((ranks <= 5) & vc).sum().item())
                hits_top50 += int(((ranks <= 50) & vc).sum().item())
                hits_top1000 += int(((ranks <= 1000) & vc).sum().item())
                masks = (
                    (ranks == 1) & vc,
                    (ranks >= 2) & (ranks <= 5) & vc,
                    (ranks >= 6) & (ranks <= 50) & vc,
                    (ranks >= 51) & (ranks <= 1000) & vc,
                    (ranks > 1000) & vc,
                )
                for bi, bm in enumerate(masks):
                    bkt_cnt[bi] += int(bm.sum().item())
                    bkt_nll[bi] += float((nll_m * bm.float()).sum().item())

        v_mask = ((targets >= 0) & (targets < v_val)).float()
        out: dict[str, Any] = {
            "nll_sum": nll_sum,
            "vocab_nll_sum": vocab_nll_sum,
            "hit_nll_sum": hit_nll_sum,
            "hit_vocab_nll_sum": hit_vocab_nll_sum,
            "h_hit_nll_sum": h_hit_nll_sum,
            "hits": hits_top1,
            "hits_top5": hits_top5,
            "hits_top50": hits_top50,
            "hits_top1000": hits_top1000,
            "n_valid": n_valid_tot,
            "n_in_ctx": n_in_ctx_tot,
            "g_tot_sum": float((g_tot * v_mask).sum().item()),
            "g_tot_max": float(g_tot.max().item()),
            "g_h_sum": [float((g_heads[:, hi] * v_mask).sum().item()) for hi in range(n_h)],
            "g_h_max": [float(g_heads[:, hi].max().item()) for hi in range(n_h)],
            "w_h_sum": [float((w_all[..., hi] * v_mask).sum().item()) for hi in range(n_h)],
            "bkt_cnt": bkt_cnt,
            "bkt_nll": bkt_nll,
        }
        return out


# ==============================================================================
# 3. Calibration Audit (`5-Bucket Rank CE`, `R_PR`, & `GradNorm` Balance)
# ==============================================================================
def compute_group_grad_norms(model: nn.Module) -> dict[str, float]:
    """Compute parameter-group gradient L2 norms `(embed, readout, copy_head, backbone)` & ratios."""
    sq_emb, sq_ro, sq_cp, sq_bb = 0.0, 0.0, 0.0, 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g2 = float(p.grad.detach().float().pow(2).sum().item())
        if name.startswith("read_in.") or name.startswith("ve_banks."):
            sq_emb += g2
        elif name.startswith("readout."):
            sq_ro += g2
        elif name.startswith("copy_head."):
            sq_cp += g2
        else:
            sq_bb += g2
    gn_e, gn_r, gn_c, gn_b = sq_emb ** 0.5, sq_ro ** 0.5, sq_cp ** 0.5, sq_bb ** 0.5
    denom = max(gn_b, 1.0e-12)
    return {
        "embed": gn_e,
        "readout": gn_r,
        "copy_head": gn_c,
        "backbone": gn_b,
        "embed_over_backbone": gn_e / denom,
        "readout_over_backbone": gn_r / denom,
        "copy_over_backbone": gn_c / denom,
    }


def _participation_ratio_from_gram(gram: Tensor, mean_vec: Tensor, n_tok: int, centered: bool) -> float:
    """Compute exact Participation Ratio `R_PR = (Tr C)^2 / Tr(C^2)` from accumulated `H^T H` and `sum H`."""
    inv_n = 1.0 / float(max(1, n_tok))
    cov = gram * inv_n
    if centered:
        mu = mean_vec * inv_n
        cov = cov - torch.outer(mu, mu)
    tr1 = float(torch.trace(cov).item())
    tr2 = float((cov * cov).sum().item())
    return float((tr1 * tr1) / max(tr2, 1.0e-12))


@torch.no_grad()
def run_pass3_calibration_audit(
    model: Any,
    x_val: Tensor,
    y_val: Tensor,
    batch_size: int = 8,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run exact `50,257`-way 5-bucket Target-Rank CE, `Top-5 - Top-1`, `R_PR`, and per-head `CPLM` audit on `Rep64K`."""
    was_train = model.training
    model.eval()
    dev = torch.device(device)
    pre_ro = model.prepare_eval_readout()
    n_seq = int(x_val.size(0))
    d_ri = 2 * int(model.cfg.d_c)

    gram_h = torch.zeros((d_ri, d_ri), device=dev, dtype=torch.float64)
    sum_h = torch.zeros((d_ri,), device=dev, dtype=torch.float64)
    gram_x = torch.zeros((d_ri, d_ri), device=dev, dtype=torch.float64)
    sum_x = torch.zeros((d_ri,), device=dev, dtype=torch.float64)
    n_feat_tok = 0

    n_h = int(getattr(model.copy_head, "n_total_slots", model.copy_head.n_copy_heads))
    tot_nll, tot_vnll, tot_hnll, tot_hvnll = 0.0, 0.0, 0.0, 0.0
    tot_h_hnll = [0.0] * n_h
    hits_1, hits_5, hits_50, hits_1000, n_val, n_ctx = 0, 0, 0, 0, 0, 0
    g_tot_s, g_tot_m = 0.0, 0.0
    g_h_s, g_h_m, w_h_s = [0.0] * n_h, [0.0] * n_h, [0.0] * n_h
    bkt_cnt = [0] * 5
    bkt_nll = [0.0] * 5
    kappa_s, rho_val, walsh_a_sq = 0.0, None, None

    for i0 in range(0, n_seq, batch_size):
        xb = x_val[i0 : min(n_seq, i0 + batch_size)].to(device=dev, dtype=torch.long).clamp(0, 50256)
        yb = y_val[i0 : min(n_seq, i0 + batch_size)].to(device=dev, dtype=torch.long).clamp(0, 50256)
        h_ri, doc_ids = model.forward_features(xb, eval_mode=True)
        hf = h_ri.float()
        xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)

        h2 = hf.reshape(-1, d_ri).double()
        x2 = xc_norm.float().reshape(-1, d_ri).double()
        gram_h.add_(h2.t() @ h2)
        sum_h.add_(h2.sum(dim=0))
        gram_x.add_(x2.t() @ x2)
        sum_x.add_(x2.sum(dim=0))
        n_feat_tok += int(h2.size(0))

        d = model.copy_head.evaluate_flat_blended_batch(
            model.readout, xc_norm, xb, yb, doc_ids, precomputed_ro=pre_ro, collect_ranks=True
        )
        tot_nll += d["nll_sum"]
        tot_vnll += d["vocab_nll_sum"]
        tot_hnll += d["hit_nll_sum"]
        tot_hvnll += d["hit_vocab_nll_sum"]
        hits_1 += d["hits"]
        hits_5 += d["hits_top5"]
        hits_50 += d["hits_top50"]
        hits_1000 += d["hits_top1000"]
        n_val += d["n_valid"]
        n_ctx += d["n_in_ctx"]
        g_tot_s += d["g_tot_sum"]
        g_tot_m = max(g_tot_m, d["g_tot_max"])
        for hi in range(n_h):
            tot_h_hnll[hi] += d["h_hit_nll_sum"][hi]
            g_h_s[hi] += d["g_h_sum"][hi]
            g_h_m[hi] = max(g_h_m[hi], d["g_h_max"][hi])
            w_h_s[hi] += d["w_h_sum"][hi]
        for bi in range(5):
            bkt_cnt[bi] += d["bkt_cnt"][bi]
            bkt_nll[bi] += d["bkt_nll"][bi]
        if "kappa_tok_sum" in d:
            kappa_s += float(d["kappa_tok_sum"])
            rho_val = float(d["rho_val"])
            walsh_a_sq = d.get("walsh_a_sq")

    if was_train:
        model.train()

    nv = max(1, n_val)
    nc = max(1, n_ctx)
    ce_tot = tot_nll / nv
    buckets: dict[str, dict[str, float]] = {}
    for bi, bname in enumerate(SR3_RANK_BUCKET_NAMES):
        cnt = bkt_cnt[bi]
        freq = cnt / nv
        cond_nll = (bkt_nll[bi] / cnt) if cnt > 0 else 0.0
        contrib = bkt_nll[bi] / nv
        buckets[bname] = {
            "count": int(cnt),
            "freq_pct": round(100.0 * freq, 3),
            "cond_nll": round(cond_nll, 5),
            "ce_contrib": round(contrib, 6),
            "ce_share_pct": round(100.0 * contrib / max(ce_tot, 1.0e-12), 3),
        }

    top1_p = 100.0 * hits_1 / nv
    top5_p = 100.0 * hits_5 / nv
    top50_p = 100.0 * hits_50 / nv
    top1000_p = 100.0 * hits_1000 / nv
    copy_diag: dict[str, Any] = {
        "n_copy_heads": n_h,
        "head_shifts": list(model.copy_head.head_shifts),
        "mean_g_tot": round(g_tot_s / nv, 5),
        "max_g_tot": round(g_tot_m, 5),
        "in_ctx_pct": round(100.0 * n_ctx / nv, 3),
        "vocab_only_ce": round(tot_vnll / nv, 6),
        "blended_ce": round(ce_tot, 6),
        "overall_copy_delta": round((tot_nll - tot_vnll) / nv, 6),
        "copy_hit_nll_savings": round((tot_hvnll - tot_hnll) / nc, 6),
        "copy_gate_bias": round(float(model.copy_head.copy_gate_bias.item()), 5),
    }
    for hi in range(n_h):
        k_num = hi + 1
        copy_diag[f"mean_g_h{k_num}"] = round(g_h_s[hi] / nv, 5)
        copy_diag[f"max_g_h{k_num}"] = round(g_h_m[hi], 5)
        copy_diag[f"mean_w_h{k_num}"] = round(w_h_s[hi] / nv, 5)
        copy_diag[f"h{k_num}_only_hit_savings"] = round((tot_hvnll - tot_h_hnll[hi]) / nc, 6)
    if model.copy_head.copy_split_bias is not None:
        sb = model.copy_head.copy_split_bias.detach().float().cpu()
        copy_diag["copy_split_bias"] = round(float(sb.item()), 5) if sb.ndim == 0 else [round(float(v), 5) for v in sb.tolist()]
    if rho_val is not None:
        copy_diag["mean_kappa_tok"] = round(kappa_s / nv, 5)
        copy_diag["rho"] = round(rho_val, 5)
        copy_diag["walsh_a_sq"] = walsh_a_sq

    return {
        "n_valid_tokens": int(n_val),
        "blended_ce": round(ce_tot, 6),
        "ce_bucket_sum_check": round(sum(b["ce_contrib"] for b in buckets.values()), 6),
        "buckets_5": buckets,
        "recall": {
            "top1_pct": round(top1_p, 4),
            "top5_pct": round(top5_p, 4),
            "top50_pct": round(top50_p, 4),
            "top1000_pct": round(top1000_p, 4),
            "top5_minus_top1_gap_pct": round(top5_p - top1_p, 4),
        },
        "hidden_r_pr": {
            "centered_r_pr_h_ri": round(_participation_ratio_from_gram(gram_h, sum_h, n_feat_tok, centered=True), 3),
            "centered_r_pr_xc_norm": round(_participation_ratio_from_gram(gram_x, sum_x, n_feat_tok, centered=True), 3),
            "uncentered_r_pr_xc_norm": round(_participation_ratio_from_gram(gram_x, sum_x, n_feat_tok, centered=False), 3),
            "d_real": int(d_ri),
        },
        "copy_head_diag": copy_diag,
    }


__all__ = [
    "SR3_FLAT_EVAL_T_CHUNK",
    "SR3_RANK_BUCKET_NAMES",
    "AtgMultiOffsetBornCopyHead",
    "compute_group_grad_norms",
    "run_pass3_calibration_audit",
]
