r"""Block-Masked Axis-2 Householder Context Entangler, Isolated Bigram Smear, & `pos % L` RoPE (`EXPERIMENT_PLAN_114.md` / `F11`).

When to Use This Building Block:
- Use `BlockMaskedAxis2Entangler` inside `BlockDiffusionCoherentBlock` to evolve token register
  wavefunctions via Born-top-`k` sequential non-commutative rank-1 Householder phase gates
  $U_{t|s_j} = I + \tau_{t,j}|\phi_{s_j}\rangle\langle\phi_{s_j}|$ under the exact Track B block-diffusion
  mask invariants (`"pure_ar"`, `"joint_2l"`, `"kv_cached_block"`, `"kv_cached_ar"`), preserving
  exact chronological order (`clean_prefix < active_block`) between training and KV-cached decoding.
- Use `BlockIsolatedBigramKetSmear` immediately after `QubitEnsembleReadIn` so `x_0[L-1]` never bleeds
  across the `[x_0 || z_t]` seam and `z_t^{b-1}` never bleeds into noisy block `z_t^b`.
- Use `build_block_diff_rope_cos_sin` to wrap `ComplexRoPE` with exact `pos % L` positions on `2L`
  and `[P : P + Q]` positions during KV-cached decoding.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_114.md` / `M4`):
- Extends `axis2_householder_entangler.py` and `qubit_ve_and_smear.py` cleanly (Rule 6: legacy files
  untouched), fixing `Axis2HouseholderEntangler`'s `seq_t <= 1` KV-cache bypass to `k_seq <= 1` and
  reusing `_SequentialHouseholderAdjointFn` (`6` saved tensors, `0` `complex64`, `0` forbidden ops).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.block_diffusion_born_attn_triton import (
    BD_MODE_BLOCK_ANNEALED,
    BD_MODE_JOINT_2L,
    BD_MODE_KV_CACHED_AR,
    BD_MODE_KV_CACHED_BLOCK,
    BD_MODE_PURE_AR,
    BlockDiffMaskConfig,
    _resolve_mask_geometry,
    compute_block_diffusion_valid_mask,
)
from .axis2_householder_entangler import (
    DEFAULT_AXIS2_BOS_TOKEN_ID,
    DEFAULT_AXIS2_BOSON_POWER,
    DEFAULT_AXIS2_EPS_VAC,
    DEFAULT_AXIS2_INIT_THETA,
    DEFAULT_AXIS2_QUERY_CHUNK_SIZE,
    DEFAULT_AXIS2_TOP_K,
    Axis2GateMode,
    Axis2HouseholderConfig,
    _resolve_compute_dtype,
    _safe_l2_normalize,
    _SequentialHouseholderAdjointFn,
)
from .packed_complex_register_density_attn import ComplexRoPE
from .qubit_ve_and_smear import BIGRAM_SMEAR_DEFAULT_ALPHA, BIGRAM_SMEAR_MAX_ALPHA, BIGRAM_SMEAR_NORM_EPS

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_114.md §3
# ==============================================================================
BD_AXIS2_INVALID_SCORE_SENTINEL: float = -1.0
BD_BIGRAM_SMEAR_DEFAULT_BOS_ID: int = 50256
BD_ROPE_SLICE_DTYPE: torch.dtype = torch.float32


class _AuditAxis2PositionalAdapter(nn.Module):
    """Lightweight adapter exposing `Axis2HouseholderEntangler`'s positional call for `entanglement_impurity_auditor`."""

    def __init__(self, entangler: BlockMaskedAxis2Entangler) -> None:
        super().__init__()
        self.entangler = entangler

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        q_re: Tensor,
        q_im: Tensor,
        k_re: Tensor,
        k_im: Tensor,
        doc_ids: Tensor | None = None,
        reverse_order: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Adapt 8-arg positional audit call to `BlockMaskedAxis2Entangler` (`pure_ar`)."""
        return self.entangler(
            (psi_re, psi_im),
            (q_re, q_im),
            (k_re, k_im),
            doc_ids=doc_ids,
            mask_cfg=BlockDiffMaskConfig(mode="pure_ar"),
            reverse_order=reverse_order,
        )


class BlockMaskedAxis2Entangler(nn.Module):
    """Block-diffusion + AR masked Born-top-`k` sequential rank-1 Householder phase entangler (`EXPERIMENT_PLAN_114.md`)."""

    def __init__(self, cfg: Axis2HouseholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = int(cfg.num_heads)
        self.head_dim = int(cfg.head_dim)
        self.top_k = int(cfg.top_k)
        self.boson_power = int(cfg.boson_power)
        self.query_chunk_size = max(1, int(cfg.query_chunk_size))
        self.gate_mode: Axis2GateMode = cfg.gate_mode
        self.eps_vac = float(cfg.eps_vac)

        if self.gate_mode not in ("trig", "cayley"):
            raise ValueError(f"Unsupported gate_mode: {self.gate_mode!r}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        self.theta_head = nn.Parameter(
            torch.full((self.num_heads, self.top_k), DEFAULT_AXIS2_INIT_THETA, dtype=torch.float32)
        )

    def as_positional_audit_module(self) -> nn.Module:
        """Return an adapter compatible with `entanglement_impurity_auditor.compute_axis2_noncommutativity`."""
        return _AuditAxis2PositionalAdapter(self)

    @torch.no_grad()
    def _select_candidate_key_indices(
        self,
        q0: int,
        q1: int,
        k_all: Tensor,
        mode_code: int,
        base_len: int,
        cfg: BlockDiffMaskConfig,
    ) -> Tensor:
        """Select minimal candidate key index slice for query chunk `[q0, q1)` avoiding `(B, H, T, T)` allocs."""
        if mode_code == BD_MODE_PURE_AR:
            return k_all[:q1]
        if mode_code == BD_MODE_BLOCK_ANNEALED:
            if float(cfg.future_alpha) <= 0.0:
                return k_all[:q1]
            b_blk = int(cfg.block_size)
            hi_c = min(int(k_all.numel()), (((q1 - 1) // b_blk) + 1) * b_blk)
            return k_all[:hi_c]
        if mode_code != BD_MODE_JOINT_2L:
            return k_all
        b_blk = int(cfg.block_size)
        if q1 <= base_len:
            if cfg.clean_mask_mode == "block_causal":
                hi_c = min(base_len, (((q1 - 1) // b_blk) + 1) * b_blk)
            else:
                hi_c = q1
            return k_all[:hi_c]
        if q0 >= base_len:
            n0 = q0 - base_len
            n1 = q1 - base_len
            b_min = n0 // b_blk
            b_max = (n1 - 1) // b_blk
            hi_obc = min(base_len, b_max * b_blk)
            lo_bd = base_len + b_min * b_blk
            hi_bd = min(int(k_all.numel()), base_len + (b_max + 1) * b_blk)
            if hi_obc <= 0:
                return k_all[lo_bd:hi_bd]
            return torch.cat([k_all[:hi_obc], k_all[lo_bd:hi_bd]], dim=0)
        return k_all

    @torch.no_grad()
    def _chunked_masked_topk(
        self,
        q_pair: tuple[Tensor, Tensor],
        k_pair: tuple[Tensor, Tensor],
        doc_ids: Tensor | None,
        mask_cfg: BlockDiffMaskConfig,
    ) -> tuple[Tensor, Tensor]:
        """Search masked `<BOS>`-isolated Born top-`k` indices sorted ascending chronologically (`<= 8` args)."""
        q_re, q_im = q_pair
        k_re, k_im = k_pair
        seq_q = q_re.size(2)
        seq_k = k_re.size(2)
        mode_code, base_len, prefix_len, res_docs = _resolve_mask_geometry(seq_q, seq_k, doc_ids, mask_cfg)
        k_eff = min(self.top_k, seq_k)
        q_chunk = self.query_chunk_size
        k_all = torch.arange(seq_k, device=q_re.device, dtype=torch.long)
        q_all = torch.arange(seq_q, device=q_re.device, dtype=torch.long)
        idx_chunks: list[Tensor] = []
        valid_chunks: list[Tensor] = []

        for q0 in range(0, seq_q, q_chunk):
            q1 = min(seq_q, q0 + q_chunk)
            k_idx_1d = self._select_candidate_key_indices(q0, q1, k_all, mode_code, base_len, mask_cfg)
            if k_idx_1d.numel() == 0:
                bsz, n_heads = q_re.shape[:2]
                idx_chunks.append(q_re.new_zeros((bsz, n_heads, q1 - q0, k_eff), dtype=torch.long))
                valid_chunks.append(q_re.new_zeros((bsz, n_heads, q1 - q0, k_eff), dtype=torch.bool))
                continue

            qr_c, qi_c = q_re[:, :, q0:q1, :], q_im[:, :, q0:q1, :]
            kr_t = k_re[:, :, k_idx_1d, :].transpose(-1, -2)
            ki_t = k_im[:, :, k_idx_1d, :].transpose(-1, -2)
            c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
            c_im = torch.matmul(qr_c, ki_t) - torch.matmul(qi_c, kr_t)
            mag_sq = c_re.float().square() + c_im.float().square()
            s_raw = (
                mag_sq.square()
                if self.boson_power == 2
                else (mag_sq if self.boson_power == 1 else mag_sq ** self.boson_power)
            )

            q_slice = q_all[q0:q1]
            valid_mask = compute_block_diffusion_valid_mask(
                q_slice, k_idx_1d, res_docs, mask_cfg, seq_lens=(seq_q, seq_k)
            )
            global_q = (prefix_len + q_slice).view(1, 1, q1 - q0, 1)
            global_k = k_idx_1d.view(1, 1, 1, -1)
            valid_mask = valid_mask & (global_k != global_q)
            if mask_cfg.mode == "block_annealed":
                s_raw = s_raw * torch.where(
                    global_k > global_q, s_raw.new_full((), float(mask_cfg.future_alpha)), 1.0
                )

            scores = torch.where(valid_mask, s_raw, s_raw.new_full((), BD_AXIS2_INVALID_SCORE_SENTINEL))
            k_chunk = min(k_eff, int(k_idx_1d.numel()))
            top_vals, rel_idx = torch.topk(scores, k=k_chunk, dim=-1, largest=True, sorted=False)
            global_sel = k_idx_1d[rel_idx]
            valid_k = top_vals >= 0.0

            # Ascending chronological sort guarantees clean_prefix (< L or < P) precedes intra-block (>= L or >= P).
            sort_key = torch.where(valid_k, global_sel, global_sel.new_full((), seq_k))
            sorted_idx, perm = torch.sort(sort_key, dim=-1, descending=False)
            sorted_valid = torch.gather(valid_k, dim=-1, index=perm)
            chunk_idx = torch.where(sorted_valid, sorted_idx, torch.zeros_like(sorted_idx))
            if k_chunk < k_eff:
                pad_len = k_eff - k_chunk
                chunk_idx = torch.cat(
                    [chunk_idx, chunk_idx.new_zeros((*chunk_idx.shape[:-1], pad_len))], dim=-1
                )
                sorted_valid = torch.cat(
                    [sorted_valid, sorted_valid.new_zeros((*sorted_valid.shape[:-1], pad_len))], dim=-1
                )
            idx_chunks.append(chunk_idx)
            valid_chunks.append(sorted_valid)

        return torch.cat(idx_chunks, dim=2), torch.cat(valid_chunks, dim=2)

    def _compute_tau_gates(self, s_topk: Tensor, valid_topk: Tensor) -> tuple[Tensor, Tensor]:
        """Compute smooth `exp`/`sigmoid`/`relu`-free phase factors `(tau_re, tau_im)` of shape `(B, H, Q, k)`."""
        k_eff = s_topk.size(-1)
        s_masked = torch.where(valid_topk, s_topk, torch.zeros_like(s_topk))
        denom = s_masked.sum(dim=-1, keepdim=True) + self.eps_vac
        w_tilde = s_masked / denom
        theta_h = self.theta_head[:, :k_eff].view(1, self.num_heads, 1, k_eff)
        angles = w_tilde * theta_h
        if self.gate_mode == "trig":
            return torch.cos(angles) - 1.0, -torch.sin(angles)
        a_sq = angles * angles
        cayley_denom = 1.0 + a_sq
        return (-2.0 * a_sq) / cayley_denom, (-2.0 * angles) / cayley_denom

    def forward(
        self,
        psi_pair: tuple[Tensor, Tensor],
        q_pair: tuple[Tensor, Tensor],
        k_pair: tuple[Tensor, Tensor],
        doc_ids: Tensor | None = None,
        mask_cfg: BlockDiffMaskConfig | None = None,
        reverse_order: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Apply masked Born-top-`k` sequential Householder phase gates (`6 <= 8` args)."""
        psi_re, psi_im = psi_pair
        q_re, q_im = q_pair
        k_re, k_im = k_pair
        cfg = mask_cfg if mask_cfg is not None else BlockDiffMaskConfig(mode="pure_ar")

        is_4d = psi_re.ndim == 4
        psi_in_re = psi_re.unsqueeze(-1) if is_4d else psi_re
        psi_in_im = psi_im.unsqueeze(-1) if is_4d else psi_im
        bsz, n_heads, seq_q, d_h, r_env = psi_in_re.shape
        seq_k = k_re.size(2)
        if seq_k <= 1:
            return psi_re, psi_im

        qn_re, qn_im = _safe_l2_normalize(q_re, q_im)
        kn_re, kn_im = _safe_l2_normalize(k_re, k_im)
        top_idx, valid_topk = self._chunked_masked_topk((qn_re, qn_im), (kn_re, kn_im), doc_ids, cfg)
        k_eff = top_idx.size(-1)

        gather_idx = top_idx.unsqueeze(-1).expand(bsz, n_heads, seq_q, k_eff, d_h)
        k_exp_re = kn_re.unsqueeze(3).expand(bsz, n_heads, seq_k, k_eff, d_h)
        k_exp_im = kn_im.unsqueeze(3).expand(bsz, n_heads, seq_k, k_eff, d_h)
        phi_re = torch.gather(k_exp_re, dim=2, index=gather_idx)
        phi_im = torch.gather(k_exp_im, dim=2, index=gather_idx)

        acc_dtype = torch.float64 if q_re.dtype == torch.float64 else torch.float32
        qr_f = qn_re.to(dtype=acc_dtype).unsqueeze(3)
        qi_f = qn_im.to(dtype=acc_dtype).unsqueeze(3)
        pr_f, pi_f = phi_re.to(dtype=acc_dtype), phi_im.to(dtype=acc_dtype)
        c_re = (qr_f * pr_f + qi_f * pi_f).sum(dim=-1)
        c_im = (qr_f * pi_f - qi_f * pr_f).sum(dim=-1)
        mag_sq = c_re * c_re + c_im * c_im
        s_topk = (
            mag_sq * mag_sq
            if self.boson_power == 2
            else (mag_sq if self.boson_power == 1 else mag_sq ** self.boson_power)
        )
        if cfg.mode == "block_annealed":
            q_col = torch.arange(seq_q, device=q_re.device, dtype=torch.long).view(1, 1, seq_q, 1)
            fut_w = torch.where((top_idx > q_col) & valid_topk, s_topk.new_full((), float(cfg.future_alpha)), 1.0)
            s_topk = s_topk * fut_w

        tau_re, tau_im = self._compute_tau_gates(s_topk, valid_topk)
        if reverse_order:
            phi_re = torch.flip(phi_re, dims=(3,))
            phi_im = torch.flip(phi_im, dims=(3,))
            tau_re = torch.flip(tau_re, dims=(3,))
            tau_im = torch.flip(tau_im, dims=(3,))

        n_items = bsz * n_heads * seq_q
        out_re, out_im = _SequentialHouseholderAdjointFn.apply(
            psi_in_re.reshape(n_items, d_h, r_env),
            psi_in_im.reshape(n_items, d_h, r_env),
            phi_re.reshape(n_items, k_eff, d_h),
            phi_im.reshape(n_items, k_eff, d_h),
            tau_re.reshape(n_items, k_eff),
            tau_im.reshape(n_items, k_eff),
        )
        out_re = out_re.reshape(bsz, n_heads, seq_q, d_h, r_env)
        out_im = out_im.reshape(bsz, n_heads, seq_q, d_h, r_env)
        if is_4d:
            return out_re.squeeze(-1), out_im.squeeze(-1)
        return out_re, out_im


class BlockIsolatedBigramKetSmear(nn.Module):
    """Bigram geodesic ket smear strictly isolated at `<BOS>`, `[x_0 || z_t]` seam, and noisy block boundaries."""

    def __init__(
        self,
        num_registers: int,
        alpha_init: float = BIGRAM_SMEAR_DEFAULT_ALPHA,
        bos_token_id: int = BD_BIGRAM_SMEAR_DEFAULT_BOS_ID,
        isolate_clean_blocks: bool = False,
        smear_noisy: bool = True,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.bos_token_id = int(bos_token_id)
        self.isolate_clean_blocks = bool(isolate_clean_blocks)
        self.smear_noisy = bool(smear_noisy)
        clamped = max(0.0, min(BIGRAM_SMEAR_MAX_ALPHA - 1.0e-4, float(alpha_init)))
        frac = clamped / BIGRAM_SMEAR_MAX_ALPHA
        raw_init = math.sqrt(frac / max(1.0e-6, 1.0 - frac))
        self.alpha_raw = nn.Parameter(torch.full((self.num_registers,), raw_init, dtype=torch.float32))

    def effective_alpha(self) -> Tensor:
        """Return bounded mixing angle `alpha in [0, pi/2)` via rational squashing."""
        r_sq = self.alpha_raw.float().square()
        return BIGRAM_SMEAR_MAX_ALPHA * (r_sq / (1.0 + r_sq))

    def _compute_smear_mask(
        self,
        bsz: int,
        seq_t: int,
        device: torch.device,
        doc_ids: Tensor | None,
        mask_cfg: BlockDiffMaskConfig | None,
        idx: Tensor | None,
    ) -> Tensor:
        """Compute `(B, seq_t - 1)` boolean mask enforcing `<BOS>`, seam, and noisy-block isolation."""
        if doc_ids is not None:
            res_docs = doc_ids
            if mask_cfg is not None and mask_cfg.mode == "joint_2l":
                base_len = (seq_t // 2) if mask_cfg.base_seq_len is None else int(mask_cfg.base_seq_len)
                if doc_ids.size(1) == base_len:
                    res_docs = torch.cat([doc_ids, doc_ids], dim=1)
            mask_bool = res_docs[:, 1:] == res_docs[:, :-1]
        elif idx is not None:
            mask_bool = idx[:, 1:] != self.bos_token_id
        else:
            mask_bool = torch.ones((bsz, seq_t - 1), device=device, dtype=torch.bool)

        if mask_cfg is None:
            return mask_bool

        if mask_cfg.mode == "joint_2l":
            base_len = (seq_t // 2) if mask_cfg.base_seq_len is None else int(mask_cfg.base_seq_len)
            pos_1d = torch.arange(seq_t, device=device, dtype=torch.long)
            is_noisy = pos_1d >= base_len
            rel_pos = torch.where(is_noisy, pos_1d - base_len, pos_1d)
            blk_id = rel_pos // int(mask_cfg.block_size)
            mask_bool = mask_bool & (is_noisy[1:] == is_noisy[:-1]).unsqueeze(0)
            blk_same = (blk_id[1:] == blk_id[:-1]).unsqueeze(0)
            if self.isolate_clean_blocks:
                mask_bool = mask_bool & blk_same
            else:
                mask_bool = mask_bool & ((~is_noisy[1:].unsqueeze(0)) | blk_same)
            if not self.smear_noisy:
                mask_bool = mask_bool & (~is_noisy[1:].unsqueeze(0))
        elif mask_cfg.mode == "kv_cached_block":
            if not self.smear_noisy:
                mask_bool = torch.zeros_like(mask_bool)
        elif self.isolate_clean_blocks and mask_cfg.mode == "pure_ar":
            blk_id = torch.arange(seq_t, device=device, dtype=torch.long) // int(mask_cfg.block_size)
            mask_bool = mask_bool & (blk_id[1:] == blk_id[:-1]).unsqueeze(0)
        return mask_bool

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        doc_ids: Tensor | None = None,
        mask_cfg: BlockDiffMaskConfig | None = None,
        idx: Tensor | None = None,
        prev_ctx: tuple[Tensor, Tensor, Tensor | None] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Mix `psi_t` with `psi_{t-1}` preserving unit norm and block/seam isolation (`6 <= 8` args)."""
        out_dt = _resolve_compute_dtype(psi_re)
        acc_dt = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
        pr = psi_re.to(dtype=acc_dt)
        pi = psi_im.to(dtype=acc_dt)
        bsz, seq_t = pr.shape[:2]

        alpha = self.effective_alpha().to(dtype=acc_dt)
        if pr.ndim == 5:
            b_shape = (1, 1, self.num_registers, 1, 1)
            norm_dim = -2
        else:
            b_shape = (1, 1, self.num_registers, 1)
            norm_dim = -1
        c_a = torch.cos(alpha).view(*b_shape)
        s_a = torch.sin(alpha).view(*b_shape)

        # Handle length >= 1 clean KV-cache continuation when prev_ctx = (prev_re, prev_im, prev_doc_id) is given.
        if prev_ctx is not None and (mask_cfg is None or mask_cfg.mode != "kv_cached_block"):
            prev_r, prev_i, prev_doc = prev_ctx
            pr_cat = torch.cat([prev_r.to(dtype=acc_dt), pr], dim=1)
            pi_cat = torch.cat([prev_i.to(dtype=acc_dt), pi], dim=1)
            if doc_ids is not None and prev_doc is not None:
                docs_cat = torch.cat([prev_doc, doc_ids], dim=1)
                mask_bool = docs_cat[:, 1:] == docs_cat[:, :-1]
            else:
                mask_bool = torch.ones((bsz, seq_t), device=pr.device, dtype=torch.bool)
            m_view = mask_bool.view(bsz, seq_t, *([1] * (pr.ndim - 2)))
            mix_re = c_a * pr + (s_a * m_view.to(dtype=acc_dt)) * pr_cat[:, :-1]
            mix_im = c_a * pi + (s_a * m_view.to(dtype=acc_dt)) * pi_cat[:, :-1]
            inv_n = torch.rsqrt((mix_re * mix_re + mix_im * mix_im).sum(dim=norm_dim, keepdim=True) + BIGRAM_SMEAR_NORM_EPS)
            norm_re = torch.where(m_view, mix_re * inv_n, pr)
            norm_im = torch.where(m_view, mix_im * inv_n, pi)
            return norm_re.to(dtype=out_dt).contiguous(), norm_im.to(dtype=out_dt).contiguous()

        if seq_t <= 1:
            return psi_re, psi_im

        mask_bool = self._compute_smear_mask(bsz, seq_t, pr.device, doc_ids, mask_cfg, idx)
        m_view = mask_bool.view(bsz, seq_t - 1, *([1] * (pr.ndim - 2)))
        s_eff = s_a * m_view.to(dtype=acc_dt)
        mix_re = c_a * pr[:, 1:] + s_eff * pr[:, :-1]
        mix_im = c_a * pi[:, 1:] + s_eff * pi[:, :-1]
        inv_n = torch.rsqrt((mix_re * mix_re + mix_im * mix_im).sum(dim=norm_dim, keepdim=True) + BIGRAM_SMEAR_NORM_EPS)
        norm_re = torch.where(m_view, mix_re * inv_n, pr[:, 1:])
        norm_im = torch.where(m_view, mix_im * inv_n, pi[:, 1:])
        out_re = torch.cat([pr[:, :1], norm_re], dim=1).to(dtype=out_dt).contiguous()
        out_im = torch.cat([pi[:, :1], norm_im], dim=1).to(dtype=out_dt).contiguous()
        return out_re, out_im


def build_block_diff_rope_cos_sin(
    rope: ComplexRoPE,
    seq_q: int,
    mask_cfg: BlockDiffMaskConfig | None,
    device: torch.device,
    prefix_len: int = 0,
) -> tuple[Tensor, Tensor]:
    """Build `(cos_t, sin_t)` with exact `pos % L` in `joint_2l` and `[P : P + Q]` in KV-cache modes (`5 <= 8` args)."""
    if mask_cfg is None or mask_cfg.mode == "pure_ar":
        return rope.get_cos_sin(seq_q, device, BD_ROPE_SLICE_DTYPE)
    if mask_cfg.mode == "joint_2l":
        base_len = (seq_q // 2) if mask_cfg.base_seq_len is None else int(mask_cfg.base_seq_len)
        cos_l, sin_l = rope.get_cos_sin(base_len, device, BD_ROPE_SLICE_DTYPE)
        return torch.cat([cos_l, cos_l], dim=0), torch.cat([sin_l, sin_l], dim=0)
    cos_all, sin_all = rope.get_cos_sin(prefix_len + seq_q, device, BD_ROPE_SLICE_DTYPE)
    return cos_all[prefix_len : prefix_len + seq_q], sin_all[prefix_len : prefix_len + seq_q]


__all__ = [
    "BlockIsolatedBigramKetSmear",
    "BlockMaskedAxis2Entangler",
    "build_block_diff_rope_cos_sin",
]
