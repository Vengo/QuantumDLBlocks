r"""Speedrun Pass 6: Wave 134 `4H (0,1,2,3) + Frozen 128-D GF(2) Walsh Exact-ID Head + Walsh Token Purity` (`SR-6b`).

When to Use This Building Block:
- `SR-6b`: Exact PyTorch/Triton port of TPU Wave 134 `Arm I1`'s 5-slot algebraic simplex copy head:
  - `4` learned multi-offset Born `CPLM` heads (`shifts = (0, 1, 2, 3)`, `(4, 64, d_ri)` batched `Q/K`
    hitting `ANVIL2` `64x64` short-side Grams).
  - Dedicated frozen case-sensitive `128`-D `GF(2)` Walsh-Hadamard exact-ID head (`(50304, 128)` `bf16`,
    `0` trainable params) using smooth `B1-poly` scoring + zero-GEMM `2`-token (`m2`) and `3`-token (`m3`)
    exact phrase coincidence, strictly `<BOS>` / same-doc masked (`0` cross-doc leak).
  - Walsh Token-Level Purity gate: `z_copy(t) = sum_s alpha_bar(t, s) * wh[x_s]`,
    `kappa_tok(t) = min(max(||z_copy(t)||^2 / (m_t + 1e-6), 0), 1)`, `rho = c_r^2 / (1 + c_r^2)`,
    `g_eff = g_tot * ((1 - rho) + rho * kappa_tok)`.
- 100% Gate G4 (`StrictQuantumDispatchMode`) compliant: zero `exp`, `softmax`, `relu`, `sigmoid`, `tanh`,
  `softplus`, `clamp_min`, or `complex64`.
"""

from __future__ import annotations

import math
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
from qdlblocks.layers.atg_pass3_modules import (
    SR3_FLAT_EVAL_T_CHUNK,
    _causal_half_shift,
    _flat_vocab_probs_chunk,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    rational_sigmoid_01_torch,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_VAC_RAW_INIT,
    W110_CUDA_VOCAB_PAD,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with TPU Wave 133/134 (`wave133_walsh_cplm_and_ketflow.py`)
# ==============================================================================
SR6_WALSH_DIM: int = 128
SR6_WALSH_SEED: int = 13301
SR6_COPY_SHIFTS_4H: tuple[int, ...] = (0, 1, 2, 3)
SR6_WALSH_A1_RAW_INIT: float = 1.0
SR6_WALSH_A2_RAW_INIT: float = 2.828427
SR6_WALSH_A3_RAW_INIT: float = 5.656854
SR15_WALSH_A4_RAW_INIT: float = 11.313708
SR6_WALSH_VAC_RAW_INIT: float = 0.25
SR6_PURITY_C_RAW_INIT: float = 1.0
SR6_PURITY_EPS: float = 1.0e-6
SR6_SIMPLEX_EPS: float = 1.0e-4


def build_gf2_walsh128_codebook_torch(
    vocab_pad: int = W110_CUDA_VOCAB_PAD,
    walsh_dim: int = SR6_WALSH_DIM,
    seed: int = SR6_WALSH_SEED,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Build frozen case-sensitive `GF(2)` Walsh-Hadamard codebook `(vocab_pad, 128)` (`0` trainable params)."""
    v_pad, w_dim = int(vocab_pad), int(walsh_dim)
    rng = np.random.default_rng(int(seed))
    g_bin = rng.integers(0, 2, size=(16, w_dim), dtype=np.uint8)
    for r in range(min(16, w_dim)):
        g_bin[r, r] = 1
    ids = np.arange(v_pad, dtype=np.uint32)[:, None]
    bits = ((ids >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    parity = (bits @ g_bin) & 1
    scale = 1.0 / math.sqrt(float(w_dim))
    arr = np.where(parity == 0, scale, -scale).astype(np.float32)
    return torch.from_numpy(arr).to(dtype=dtype)


def _safe_idx_bounds(idx: Tensor, v_pad: int) -> Tensor:
    """Gate-G4-safe index clamp into `[0, v_pad - 1]` without `clamp_min`."""
    z = idx.new_zeros(())
    hi = idx.new_full((), int(v_pad) - 1)
    return torch.minimum(torch.maximum(idx.to(torch.long), z), hi)


def compute_walsh_exact_id_alpha_torch(
    tokens: Tensor,
    doc_ids: Tensor,
    valid_mask: Tensor,
    wh_book: Tensor,
    walsh_a_raw: Tensor,
    walsh_vac_raw: Tensor,
) -> Tensor:
    """Frozen `128`-D `GF(2)` Walsh exact-ID head (`m1..m3` or `m1..m4`, smooth `B1-poly`, `<BOS>`-isolated, `0` `relu`)."""
    bsz, seq_t = tokens.shape
    v_pad = int(wh_book.size(0))
    tok_l = _safe_idx_bounds(tokens, v_pad)
    use_m4 = int(walsh_a_raw.numel()) >= 4
    pad_n = 3 if use_m4 else 2
    q_ext = torch.cat((tok_l.new_zeros((bsz, pad_n)), tok_l), dim=1)
    qd_ext = torch.cat((doc_ids.new_full((bsz, pad_n), -999), doc_ids), dim=1)

    # Shift key tokens by 1 so r[t, s] == 1 iff tok[s - 1] == tok[t] (exact induction predicting tok[s]).
    if seq_t > 1:
        k_prev1 = torch.cat((tok_l.new_zeros((bsz, 1)), tok_l[:, :-1]), dim=1)
        k_has_p1 = torch.cat((doc_ids.new_zeros((bsz, 1), dtype=torch.bool), (doc_ids[:, 1:] == doc_ids[:, :-1]) & (doc_ids[:, 1:] >= 0)), dim=1)
    else:
        k_prev1 = tok_l.new_zeros((bsz, seq_t))
        k_has_p1 = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
    k_prev1_ext = torch.cat((tok_l.new_zeros((bsz, pad_n)), k_prev1), dim=1)
    kp1_mask_ext = torch.cat((doc_ids.new_zeros((bsz, pad_n), dtype=torch.bool), k_has_p1), dim=1)

    q_wh = wh_book.index_select(0, q_ext.reshape(-1)).view(bsz, seq_t + pad_n, -1)
    k_wh = wh_book.index_select(0, k_prev1_ext.reshape(-1)).view(bsz, seq_t + pad_n, -1)
    r_ext = torch.bmm(q_wh, k_wh.transpose(1, 2)).float()
    u_aa = 0.5 * r_ext * (1.0 + r_ext)
    s_ext = torch.where(kp1_mask_ext.unsqueeze(1), u_aa * u_aa, u_aa.new_zeros(()))

    s_wh = s_ext[:, pad_n:, pad_n:]
    q_same_1 = (qd_ext[:, pad_n:] == qd_ext[:, pad_n - 1 : -1]) & (qd_ext[:, pad_n:] >= 0)
    s_m2 = s_wh * torch.where(q_same_1.unsqueeze(-1), s_ext[:, pad_n - 1 : -1, pad_n - 1 : -1], s_wh.new_zeros(()))
    q_same_2 = q_same_1 & (qd_ext[:, pad_n:] == qd_ext[:, pad_n - 2 : -2])
    s_m3 = s_m2 * torch.where(q_same_2.unsqueeze(-1), s_ext[:, pad_n - 2 : -2, pad_n - 2 : -2], s_wh.new_zeros(()))

    a_sq = walsh_a_raw.float() * walsh_a_raw.float()
    w_wh = a_sq[0] * (s_wh * s_wh) + a_sq[1] * (s_m2 * s_m2) + a_sq[2] * (s_m3 * s_m3)
    if use_m4:
        q_same_3 = q_same_2 & (qd_ext[:, pad_n:] == qd_ext[:, :-3])
        s_m4 = s_m3 * torch.where(q_same_3.unsqueeze(-1), s_ext[:, :-3, :-3], s_wh.new_zeros(()))
        w_wh = w_wh + a_sq[3] * (s_m4 * s_m4)
    w_m = torch.where(valid_mask, w_wh, w_wh.new_zeros(()))
    vr = walsh_vac_raw.float()
    eps_wh = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    denom = torch.maximum(w_m.sum(dim=-1, keepdim=True) + eps_wh, w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    return w_m / denom


def compute_walsh_token_purity_torch(
    alpha_bar: Tensor,
    tokens: Tensor,
    wh_book: Tensor,
    g_tot: Tensor,
    purity_c_raw: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Walsh token-level purity gate `kappa_tok = min(max(||sum_s alpha_bar * wh[x_s]||^2 / (m_t + eps), 0), 1)`."""
    bsz, seq_t = tokens.shape
    v_pad = int(wh_book.size(0))
    tok_l = _safe_idx_bounds(tokens, v_pad)
    m_t = alpha_bar.sum(dim=-1)
    wh_k = wh_book.index_select(0, tok_l.reshape(-1)).view(bsz, seq_t, -1)
    z_copy = torch.bmm(alpha_bar.to(wh_book.dtype), wh_k).float()
    raw_k = (z_copy * z_copy).sum(dim=-1) / (m_t + SR6_PURITY_EPS)
    kappa_tok = torch.minimum(torch.maximum(raw_k, raw_k.new_zeros(())), raw_k.new_ones(()))
    c_r = purity_c_raw.float()
    rho = (c_r * c_r) / (1.0 + c_r * c_r)
    g_eff = g_tot * ((1.0 - rho) + rho * kappa_tok)
    return g_eff, kappa_tok, rho


def _walsh_4h_copy_probs_eager(
    q_c: Tensor,
    k_c: Tensor,
    tokens: Tensor,
    targets: Tensor,
    doc_ids: Tensor,
    wh_book: Tensor,
    gates_tuple: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute `(p_copy_tgt, g_eff, kappa_tok, alpha_all [B, 5, T, T], alpha_bar [B, T, T])` (`7` args <= 8)."""
    g_tot, w_simplex, gam_c, eps_c, walsh_a_raw, walsh_vac_raw, purity_c_raw = gates_tuple
    bsz, n_h, seq_t, d_c = q_c.shape
    t_idx = torch.arange(seq_t, device=q_c.device)
    valid = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])

    qf = q_c.reshape(bsz * n_h, seq_t, d_c)
    kf = k_c.reshape(bsz * n_h, seq_t, d_c)
    r = torch.bmm(qf, kf.transpose(1, 2)).float().view(bsz, n_h, seq_t, seq_t)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_c.float().view(1, n_h, 1, 1) * (s2 * s2)
    w_m = torch.where(valid.unsqueeze(1), w, w.new_zeros(()))
    z_c = torch.maximum(w_m.sum(dim=-1, keepdim=True) + eps_c.float().view(1, n_h, 1, 1), w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    al_h = w_m / z_c  # (B, 4, T, T)

    al_wh = compute_walsh_exact_id_alpha_torch(tokens, doc_ids, valid, wh_book, walsh_a_raw, walsh_vac_raw)
    alpha_all = torch.cat((al_h, al_wh.unsqueeze(1)), dim=1)  # (B, 5, T, T)
    alpha_bar = (w_simplex.permute(0, 2, 1).unsqueeze(-1) * alpha_all).sum(dim=1)  # (B, T, T)

    g_eff, kappa_tok, _ = compute_walsh_token_purity_torch(alpha_bar, tokens, wh_book, g_tot, purity_c_raw)
    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = torch.where(match, alpha_bar, alpha_bar.new_zeros(())).sum(dim=-1)
    return p_copy_tgt, g_eff, kappa_tok, alpha_all, alpha_bar


def _walsh_4h_train_probs_eager(
    q_c: Tensor,
    k_c: Tensor,
    tokens: Tensor,
    targets: Tensor,
    doc_ids: Tensor,
    wh_book: Tensor,
    gates_tuple: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Compiled training fast-path returning only `(p_copy_tgt, g_eff)` so intermediate `(B, 5, T, T)` isn't returned."""
    p_copy_tgt, g_eff, _, _, _ = _walsh_4h_copy_probs_eager(q_c, k_c, tokens, targets, doc_ids, wh_book, gates_tuple)
    return p_copy_tgt, g_eff


_walsh_4h_train_probs_compiled = torch.compile(_walsh_4h_train_probs_eager, dynamic=False)


class AtgWalsh4HCplmCopyHead(nn.Module):
    """Wave 134 `4H (0,1,2,3) + Frozen 128-D GF(2) Walsh Exact-ID Head + Walsh Token Purity` (`5`-slot simplex)."""

    def __init__(
        self,
        d_real: int,
        d_copy: int = SR2_COPY_DIM,
        vocab_pad: int = W110_CUDA_VOCAB_PAD,
        dtype: torch.dtype = torch.bfloat16,
        use_canon_qk: bool = False,
        use_walsh_m4: bool = False,
    ) -> None:
        super().__init__()
        from qdlblocks.layers.atg_pass11_modules import AtgCausalCanon4

        self.d_real = int(d_real)
        self.n_copy_heads = 4
        self.n_total_slots = 5  # [H0(sh=0), H1(sh=1), H2(sh=2), H3(sh=3), Walsh-128]
        self.d_copy = int(d_copy)
        self.head_shifts: tuple[int, ...] = SR6_COPY_SHIFTS_4H
        self.slot_names: tuple[str, ...] = ("h0_sh0", "h1_sh1", "h2_sh2", "h3_sh3", "walsh128")
        self.use_canon_qk: bool = bool(use_canon_qk)
        self.use_walsh_m4: bool = bool(use_walsh_m4)

        self.q_copy_proj = nn.Parameter(torch.empty((4, self.d_copy, self.d_real), dtype=dtype))
        self.k_copy_proj = nn.Parameter(torch.empty((4, self.d_copy, self.d_real), dtype=dtype))
        self.canon_cq: AtgCausalCanon4 | None = AtgCausalCanon4(4 * self.d_copy) if self.use_canon_qk else None
        self.canon_ck: AtgCausalCanon4 | None = AtgCausalCanon4(4 * self.d_copy) if self.use_canon_qk else None
        self.copy_gate_proj = nn.Linear(self.d_real, 1, bias=False, dtype=dtype)
        self.copy_gate_bias = nn.Parameter(torch.full((), SR2_COPY_GATE_BIAS_INIT, dtype=torch.float32))
        self.copy_split_proj = nn.Linear(self.d_real, self.n_total_slots, bias=False, dtype=dtype)
        self.copy_split_bias = nn.Parameter(torch.zeros((self.n_total_slots,), dtype=torch.float32))
        self.copy_vac_raw = nn.Parameter(torch.full((4,), W110_CUDA_VAC_RAW_INIT, dtype=torch.float32))
        self.copy_gamma_raw = nn.Parameter(torch.full((4,), W110_CUDA_GAMMA_RAW_INIT, dtype=torch.float32))

        # Dedicated Walsh exact-ID head scalars (m1..m3 or m1..m4) + Purity scalar; frozen codebook buffer (0 params).
        w_init = [SR6_WALSH_A1_RAW_INIT, SR6_WALSH_A2_RAW_INIT, SR6_WALSH_A3_RAW_INIT]
        if self.use_walsh_m4:
            w_init.append(SR15_WALSH_A4_RAW_INIT)
        self.walsh_a_raw = nn.Parameter(torch.tensor(w_init, dtype=torch.float32))
        self.walsh_vac_raw = nn.Parameter(torch.full((), SR6_WALSH_VAC_RAW_INIT, dtype=torch.float32))
        self.purity_c_raw = nn.Parameter(torch.full((), SR6_PURITY_C_RAW_INIT, dtype=torch.float32))
        self.register_buffer("walsh_codebook", build_gf2_walsh128_codebook_torch(vocab_pad=vocab_pad, dtype=dtype), persistent=False)

    @torch.no_grad()
    def reset_copy_parameters(self, rng: Any) -> None:
        """Deterministic semi-ortho init per head (`64 x d_real`) matching TPU Wave 134 `Arm I1`."""
        for param in (self.q_copy_proj, self.k_copy_proj):
            slices = []
            for _ in range(4):
                a = rng.standard_normal((self.d_copy, self.d_real)).astype(np.float32)
                u, _, vt = np.linalg.svd(a, full_matrices=False)
                slices.append((u @ vt).astype(np.float32))
            param.copy_(torch.from_numpy(np.stack(slices, axis=0)).to(param.dtype))
        if self.canon_cq is not None:
            self.canon_cq.weight.zero_()
        if self.canon_ck is not None:
            self.canon_ck.weight.zero_()
        self.copy_gate_proj.weight.zero_()
        self.copy_gate_bias.fill_(SR2_COPY_GATE_BIAS_INIT)
        self.copy_split_proj.weight.zero_()
        self.copy_split_bias.zero_()
        self.copy_vac_raw.fill_(W110_CUDA_VAC_RAW_INIT)
        self.copy_gamma_raw.fill_(W110_CUDA_GAMMA_RAW_INIT)
        w_init = [SR6_WALSH_A1_RAW_INIT, SR6_WALSH_A2_RAW_INIT, SR6_WALSH_A3_RAW_INIT]
        if self.use_walsh_m4:
            w_init.append(SR15_WALSH_A4_RAW_INIT)
        self.walsh_a_raw.copy_(torch.tensor(w_init, dtype=torch.float32))
        self.walsh_vac_raw.fill_(SR6_WALSH_VAC_RAW_INIT)
        self.purity_c_raw.fill_(SR6_PURITY_C_RAW_INIT)

    def _compute_qk_and_gates(self, xc_norm: Tensor, doc_ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute `(q_c, k_c, g_tot, w_simplex [B, T, 5], gam_c, eps_c)` matching `compute_wave134_cplm_qk_and_gates_jax`."""
        bsz, seq_t, _ = xc_norm.shape
        dt = xc_norm.dtype
        x_in = xc_norm.to(self.q_copy_proj.dtype).reshape(bsz * seq_t, self.d_real)
        wq = self.q_copy_proj.reshape(4 * self.d_copy, self.d_real)
        wk = self.k_copy_proj.reshape(4 * self.d_copy, self.d_real)
        q_p = torch.mm(x_in, wq.t()).view(bsz, seq_t, 4 * self.d_copy)
        k_p = torch.mm(x_in, wk.t()).view(bsz, seq_t, 4 * self.d_copy)
        if self.canon_cq is not None:
            q_p = self.canon_cq(q_p, doc_ids)
        if self.canon_ck is not None:
            k_p = self.canon_ck(k_p, doc_ids)
        q_raw = q_p.float().view(bsz, seq_t, 4, self.d_copy).permute(0, 2, 1, 3)
        k_raw = k_p.float().view(bsz, seq_t, 4, self.d_copy).permute(0, 2, 1, 3)
        q_c = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt).contiguous()
        k_n = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
        k_c = torch.stack([_causal_half_shift(k_n[:, h_i], doc_ids, shift=sh) for h_i, sh in enumerate(self.head_shifts)], dim=1).contiguous()

        x_g = xc_norm.to(self.copy_gate_proj.weight.dtype)
        g_raw = self.copy_gate_proj(x_g).float().squeeze(-1) + self.copy_gate_bias.float()
        g_tot = rational_sigmoid_01_torch(g_raw)
        m_raw = self.copy_split_proj(x_g).float() + self.copy_split_bias.float().view(1, 1, -1)
        u_h = rational_sigmoid_01_torch(m_raw) + SR6_SIMPLEX_EPS
        w_simplex = u_h / u_h.sum(dim=-1, keepdim=True)

        vr = self.copy_vac_raw.float()
        eps_c = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
        gam_c = self.copy_gamma_raw.float() * self.copy_gamma_raw.float()
        return q_c, k_c, g_tot, w_simplex, gam_c, eps_c

    def forward_blended_loss(
        self,
        readout: AtgSampledFlatHomodyneReadout,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        eval_mode: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Exact zero-`exp` probability-blended NLL over sampled (`K=4096`) or full (`50,304`) flat readout."""
        _ = precomputed_ro
        nll_vocab, p_vocab_det, valid_tok = readout.forward_per_token_nll_and_prob(xc_norm, targets, eval_mode=eval_mode)
        q_c, k_c, g_tot, w_simplex, gam_c, eps_c = self._compute_qk_and_gates(xc_norm, doc_ids)
        can_c = bool(q_c.is_cuda and q_c.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
        fn = _walsh_4h_train_probs_compiled if can_c else _walsh_4h_train_probs_eager
        gates_t = (g_tot, w_simplex, gam_c, eps_c, self.walsh_a_raw, self.walsh_vac_raw, self.purity_c_raw)
        p_copy_tgt, g_eff = fn(q_c, k_c, tokens, targets, doc_ids, self.walsh_codebook, gates_t)

        g_flat = g_eff.reshape(-1)
        pc_flat = p_copy_tgt.reshape(-1)
        p_mix = torch.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + SR2_COPY_PROB_FLOOR, p_vocab_det.new_full((), SR2_COPY_PROB_FLOOR))
        r_vocab = ((1.0 - g_flat) * p_vocab_det / p_mix).detach()
        loss_tok = (-torch.log(p_mix)) + r_vocab * (nll_vocab - nll_vocab.detach())
        vf = valid_tok.float()
        return (loss_tok * vf).sum() / torch.maximum(vf.sum(), vf.new_ones(()))

    @torch.no_grad()
    def evaluate_batch_blended(
        self,
        readout: AtgSampledFlatHomodyneReadout,
        xc_norm: Tensor,
        tokens: Tensor,
        targets: Tensor,
        doc_ids: Tensor,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        return self.evaluate_flat_blended_batch(readout, xc_norm, tokens, targets, doc_ids, precomputed_ro=precomputed_ro, collect_ranks=False)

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
        """Exact `50,257`-way blended flat eval with 5-slot `[H0..H3, Walsh]` & Purity (`kappa_tok`, `rho`) audit."""
        bsz, seq_t, d_ri = xc_norm.shape
        v_val = int(readout.valid_vocab)
        z_flat = xc_norm.reshape(-1, d_ri)
        s_row, d_row, gamma_c, povm_live = readout._compute_ctrl_and_scalars(z_flat)
        g_sh_all = readout.compute_gamma_sharp(z_flat) if getattr(readout, "sharpness_proj", None) is not None else None
        if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
            w_t, povm_w = precomputed_ro["w_cs_t"].to(dtype=z_flat.dtype), precomputed_ro["povm_w"]
        else:
            w_t, povm_w = readout._row_norm(readout.w_vocab[:v_val], z_flat.dtype).t().contiguous(), povm_live

        q_c, k_c, g_tot, w_simplex, gam_c, eps_c = self._compute_qk_and_gates(xc_norm, doc_ids)
        gates_t = (g_tot, w_simplex, gam_c, eps_c, self.walsh_a_raw, self.walsh_vac_raw, self.purity_c_raw)
        _, g_eff, kappa_tok, alpha_all, alpha_bar = _walsh_4h_copy_probs_eager(q_c, k_c, tokens, targets, doc_ids, self.walsh_codebook, gates_t)

        t_idx = torch.arange(seq_t, device=q_c.device)
        valid_pos = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
        match = (tokens[:, None, :] == targets[:, :, None]) & valid_pos
        p_copy_h = (alpha_all * match.unsqueeze(1).float()).sum(dim=-1)  # (B, 5, T)
        in_ctx = match.any(dim=-1)
        g_heads = g_eff.unsqueeze(1) * w_simplex.permute(0, 2, 1)  # (B, 5, T)
        alpha_mix = g_eff.unsqueeze(-1) * alpha_bar  # (B, T, T)

        s_3d, d_3d = s_row.view(bsz, seq_t), d_row.view(bsz, seq_t)
        gsh_3d = g_sh_all.view(bsz, seq_t) if g_sh_all is not None else None
        nll_sum, vocab_nll_sum, hit_nll_sum, hit_vocab_nll_sum = 0.0, 0.0, 0.0, 0.0
        n_slots = self.n_total_slots
        h_hit_nll_sum = [0.0] * n_slots
        hits_top1, hits_top5, hits_top50, hits_top1000, n_valid_tot, n_in_ctx_tot = 0, 0, 0, 0, 0, 0
        bkt_cnt, bkt_nll = [0] * 5, [0.0] * 5
        fl = 1.0e-30

        for t0 in range(0, seq_t, SR3_FLAT_EVAL_T_CHUNK):
            t1 = min(seq_t, t0 + SR3_FLAT_EVAL_T_CHUNK)
            tc = t1 - t0
            zc = xc_norm[:, t0:t1, :].reshape(bsz * tc, d_ri)
            sc = s_3d[:, t0:t1].reshape(bsz * tc)
            dc = d_3d[:, t0:t1].reshape(bsz * tc)
            gsh_c = gsh_3d[:, t0:t1].reshape(bsz * tc) if gsh_3d is not None else None
            pv = _flat_vocab_probs_chunk(zc, w_t, sc, dc, gamma_c, povm_w, g_sh=gsh_c)

            gc = g_eff[:, t0:t1].reshape(bsz * tc)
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
            nll_v, nll_m = -torch.log(pv_t), -torch.log(pm_t)
            vf = vc.float()
            hc = in_ctx[:, t0:t1].reshape(bsz * tc) & vc
            hf = hc.float()

            nll_sum += float((nll_m * vf).sum().item())
            vocab_nll_sum += float((nll_v * vf).sum().item())
            hit_nll_sum += float((nll_m * hf).sum().item())
            hit_vocab_nll_sum += float((nll_v * hf).sum().item())
            n_valid_tot += int(vc.sum().item())
            n_in_ctx_tot += int(hc.sum().item())
            hits_top1 += int(((probs_mix.argmax(dim=-1) == yc) & vc).sum().item())

            if collect_ranks:
                for hi in range(n_slots):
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
        c_r = float(self.purity_c_raw.item())
        return {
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
            "g_tot_sum": float((g_eff * v_mask).sum().item()),
            "g_tot_max": float(g_eff.max().item()),
            "g_h_sum": [float((g_heads[:, hi] * v_mask).sum().item()) for hi in range(n_slots)],
            "g_h_max": [float(g_heads[:, hi].max().item()) for hi in range(n_slots)],
            "w_h_sum": [float((w_simplex[..., hi] * v_mask).sum().item()) for hi in range(n_slots)],
            "kappa_tok_sum": float((kappa_tok * v_mask).sum().item()),
            "rho_val": (c_r * c_r) / (1.0 + c_r * c_r),
            "walsh_a_sq": [round(x * x, 5) for x in self.walsh_a_raw.detach().float().cpu().tolist()],
            "bkt_cnt": bkt_cnt,
            "bkt_nll": bkt_nll,
        }

    @torch.no_grad()
    def verify_walsh_bos_isolation(self, bos_token_id: int = 50256) -> float:
        """Verify exact `0.0` cross-document leakage in `compute_walsh_exact_id_alpha_torch` across `<BOS>` (`m1..m4`)."""
        dev = self.walsh_codebook.device
        seq_a = torch.tensor([[10, 20, 30, 40, bos_token_id, 50, 60, 70, 80, 50, 60, 70, 80]], device=dev, dtype=torch.long)
        seq_b = torch.tensor([[99, 88, 77, 66, bos_token_id, 50, 60, 70, 80, 50, 60, 70, 80]], device=dev, dtype=torch.long)
        doc_a = torch.cumsum((seq_a == int(bos_token_id)).to(torch.int32), dim=1)
        doc_b = torch.cumsum((seq_b == int(bos_token_id)).to(torch.int32), dim=1)
        t_idx = torch.arange(seq_a.size(1), device=dev)
        va = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_a[:, :, None] == doc_a[:, None, :])
        vb = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_b[:, :, None] == doc_b[:, None, :])
        aa = compute_walsh_exact_id_alpha_torch(seq_a, doc_a, va, self.walsh_codebook, self.walsh_a_raw, self.walsh_vac_raw)
        ab = compute_walsh_exact_id_alpha_torch(seq_b, doc_b, vb, self.walsh_codebook, self.walsh_a_raw, self.walsh_vac_raw)
        leak_doc1 = float((aa[:, 4:, 4:] - ab[:, 4:, 4:]).abs().max().item())
        leak_cross = float(aa[:, 4:, :4].abs().max().item())
        return max(leak_doc1, leak_cross)


__all__ = [
    "SR6_COPY_SHIFTS_4H",
    "SR6_PURITY_C_RAW_INIT",
    "SR6_PURITY_EPS",
    "SR6_SIMPLEX_EPS",
    "SR6_WALSH_A1_RAW_INIT",
    "SR6_WALSH_A2_RAW_INIT",
    "SR6_WALSH_A3_RAW_INIT",
    "SR6_WALSH_DIM",
    "SR6_WALSH_SEED",
    "SR6_WALSH_VAC_RAW_INIT",
    "AtgWalsh4HCplmCopyHead",
    "build_gf2_walsh128_codebook_torch",
    "compute_walsh_exact_id_alpha_torch",
    "compute_walsh_token_purity_torch",
]
