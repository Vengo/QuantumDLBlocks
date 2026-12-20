r"""Wave 124 Pure-Quantum PyTorch CUDA Mirror: `B2` Real-Bottleneck Attention + Real Contractive Compact-WY.

When to Use This Building Block:
- Load any Wave 124 `B2` `.pt` checkpoint (`w124_b2_full_*`, `w124_b2_nosparse_*`) onto local CUDA for:
  1. Official `10,485,760`-token FineWeb Shard-0 certification in BOTH `baseline` and `carry_kv_wy / continuous`
     modes (`training_shards_read == 0`, `INT8_DELTA == 0.0` including `bigram_readin` and all `ve_banks`).
  2. Exact real contractive Compact-WY chunk-boundary state carry (`S_in ∈ ℝ^{B × H_wy × d_wy × d_wy}`).

Why It Was Built & Provenance (`Wave 124` / `EXPERIMENT_PLAN_143.md` / Rule 4 & Rule 6):
- Composes frozen Wave 110–123 CUDA building blocks without mutating any legacy wave file (`0` forbidden ops,
  `0` `complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from qdlblocks.benchmarks.wave112_cuda_p4_carry import (
    W112_P4_PROGRESS_EVERY_CHUNKS,
    Wave112P4CarryConfig,
    _open_token_source,
    _TrainingShardReadSpy,
    compute_half_rope_f64_torch,
    kv_cached_quartic_born_attn_torch,
    resolve_w112_p4_kv_carry_len,
    resolve_w112_p4_rope_offset,
)
from qdlblocks.kernels.wave110_triton_quartic_born_attn import (
    TritonQuarticBornConfig,
    W110_TRITON_BORN_EPS,
    triton_quartic_born_attn,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_VAC_SCALE,
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    psi0_highway_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    Wave112CudaModelConfig,
    _extract_w112_base_cfg_dicts,
)
from qdlblocks.models.wave114_cuda_quantum_gpt import Wave114CudaModelConfig
from qdlblocks.models.wave123_cuda_quantum_gpt import (
    Wave123CudaModelConfig,
    Wave123CudaQuantumGPT,
    _RealQuadKerrMLP,
    _extract_w123_cfg_dicts,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_143.md Section 3 & wave124_real_attn_b2.py
# ==============================================================================
WAVE124_CUDA_REAL_WY_HEAD_DIM: int = 64
WAVE124_CUDA_REAL_WY_BETA_MAX: float = 1.90
WAVE124_CUDA_REAL_WY_CHUNK: int = 16
WAVE124_CUDA_PPL_CAP: float = 20.0


@dataclass(frozen=True)
class Wave124CudaModelConfig:
    """Wave 124 `B2` PyTorch CUDA model config composing `Wave123CudaModelConfig` (`6` fields <= 8)."""

    base: Wave123CudaModelConfig = Wave123CudaModelConfig()
    attn_kind: str = "b2_real_bottleneck"
    attn_real_dim: int = 1024
    attn_complex_heads: int = 8
    mlp_real_dim: int = 6144
    wy_kind: str = "real_damped"


def _inv_rec_tril_real_torch(m_mat: Tensor, c_sz: int) -> Tensor:
    """Exact recursive divide-and-conquer inversion `(I + M)^{-1}` for unit lower-triangular `(N, c, c)`."""
    if c_sz == 1:
        return torch.ones_like(m_mat)
    if c_sz == 2:
        out = torch.zeros_like(m_mat)
        out[:, 0, 0] = 1.0
        out[:, 1, 1] = 1.0
        out[:, 1, 0] = -m_mat[:, 1, 0]
        return out
    half = c_sz // 2
    inv_tl = _inv_rec_tril_real_torch(m_mat[:, :half, :half], half)
    inv_br = _inv_rec_tril_real_torch(m_mat[:, half:, half:], c_sz - half)
    bl = -torch.matmul(torch.matmul(inv_br, m_mat[:, half:, :half]), inv_tl)
    top = torch.cat((inv_tl, torch.zeros((m_mat.size(0), half, c_sz - half), device=m_mat.device, dtype=m_mat.dtype)), dim=-1)
    bot = torch.cat((bl, inv_br), dim=-1)
    return torch.cat((top, bot), dim=-2)


def real_contractive_compact_wy_torch(
    psi_r: Tensor,
    v_r: Tensor,
    beta_r: Tensor,
    doc_ids: Tensor,
    seed_carry: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Chunkwise real contractive Compact-WY `I - Y T Y^T` with exact chunk-boundary carry (`5` args <= 8).

    Returns `(y_out, s_end)` where `s_end` has shape `(B, H_wy, d_wy_h, d_wy_h)` (the cumulative orthogonal/contractive
    operator for the sequence's final document, ready to seed the next continuous-carry chunk).
    """
    bsz, n_heads, seq_t, d_h = psi_r.shape
    dev, work_dt = psi_r.device, psi_r.dtype
    if seq_t == 0:
        eye0 = torch.eye(d_h, device=dev, dtype=work_dt).view(1, 1, d_h, d_h).expand(bsz, n_heads, d_h, d_h).clone()
        return psi_r, (seed_carry[0] if seed_carry is not None else eye0)

    c_sz, n_bh = WAVE124_CUDA_REAL_WY_CHUNK, bsz * n_heads
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_p = torch.nn.functional.pad(psi_r, (0, 0, 0, pad_len))
        v_p = torch.nn.functional.pad(v_r, (0, 0, 0, pad_len))
        beta_p = torch.nn.functional.pad(beta_r, (0, pad_len))
        doc_p = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
    else:
        psi_p, v_p, beta_p, doc_p = psi_r, v_r, beta_r, doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_c = psi_p.reshape(n_bh, n_blk, c_sz, d_h)
    v_c = v_p.reshape(n_bh, n_blk, c_sz, d_h)
    b_c = beta_p.reshape(n_bh, n_blk, c_sz).float()
    doc_c = doc_p[:, None, :].expand(bsz, n_heads, t_pad).reshape(n_bh, n_blk, c_sz)

    gram = torch.matmul(v_c.float(), v_c.float().transpose(-1, -2))
    same_doc = doc_c[:, :, :, None] == doc_c[:, :, None, :]
    tril_s = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=-1)[None, None]
    tril_d = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=0)[None, None]
    m_mat = torch.where(same_doc & tril_s, b_c[:, :, :, None] * gram, torch.zeros_like(gram))
    inv_m = _inv_rec_tril_real_torch(m_mat.reshape(n_bh * n_blk, c_sz, c_sz), c_sz).reshape(n_bh, n_blk, c_sz, c_sz)
    t_mat = torch.where(same_doc & tril_d, inv_m * b_c[:, :, None, :], torch.zeros_like(inv_m)).to(work_dt)

    end_m = (doc_c == doc_c[:, :, -1:]).to(work_dt).unsqueeze(-1)
    v_end = v_c * end_m
    tv_end = torch.matmul(t_mat.float(), v_end.float()).to(work_dt)
    eye_d = torch.eye(d_h, device=dev, dtype=torch.float32).view(1, 1, d_h, d_h)
    q_blk = (eye_d - torch.matmul(v_end.float().transpose(-1, -2), tv_end.float())).to(work_dt)

    # Sequential exact prefix product across n_blk chunks (exact match to associative_scan + seed_carry)
    eye_bh = torch.eye(d_h, device=dev, dtype=work_dt).view(1, d_h, d_h).expand(n_bh, d_h, d_h).clone()
    if seed_carry is not None:
        s_seed, prev_doc = seed_carry
        s_cur = s_seed.reshape(n_bh, d_h, d_h).to(work_dt)
        doc_prev = prev_doc[:, None].expand(bsz, n_heads).reshape(n_bh)
    else:
        s_cur = eye_bh
        doc_prev = doc_c[:, 0, 0] - 1

    s_in_list: list[Tensor] = []
    for b_i in range(n_blk):
        link_i = doc_c[:, b_i, 0] == doc_prev
        s_in_b = torch.where(link_i[:, None, None], s_cur, eye_bh)
        s_in_list.append(s_in_b)
        same_end = doc_c[:, b_i, -1] == doc_c[:, b_i, 0]
        q_i = q_blk[:, b_i]
        s_next = torch.matmul(q_i.float(), s_in_b.float()).to(work_dt)
        s_cur = torch.where(same_end[:, None, None], s_next, q_i)
        doc_prev = doc_c[:, b_i, -1]

    s_in_eff = torch.stack(s_in_list, dim=1)
    start_m = (doc_c == doc_c[:, :, :1]).unsqueeze(-1)
    p_rot = torch.matmul(p_c.float(), s_in_eff.float().transpose(-1, -2)).to(work_dt)
    p_eff = torch.where(start_m, p_rot, p_c)
    triu_d = torch.triu(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=0)[None, None]
    vp = torch.matmul(v_c.float(), p_eff.float().transpose(-1, -2))
    vp_m = torch.where(same_doc & triu_d, vp, torch.zeros_like(vp)).to(work_dt)
    tvp = torch.matmul(t_mat.float(), vp_m.float())
    tvp_m = torch.where(same_doc & triu_d, tvp, torch.zeros_like(tvp)).to(work_dt)
    y_c = (p_eff.float() - torch.matmul(tvp_m.float().transpose(-1, -2), v_c.float())).to(work_dt)
    return y_c.reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :], s_cur.reshape(bsz, n_heads, d_h, d_h)


class _Wave124RealCompactWY(nn.Module):
    """Real contractive Compact-WY module mirroring `blocks.*.compact_wy_real.*`."""

    def __init__(self, d_ri: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.d_ri = int(d_ri)
        self.d_wy_h = (
            min(WAVE124_CUDA_REAL_WY_HEAD_DIM, d_ri)
            if (d_ri % min(WAVE124_CUDA_REAL_WY_HEAD_DIM, d_ri) == 0)
            else math.gcd(d_ri, WAVE124_CUDA_REAL_WY_HEAD_DIM)
        )
        self.h_wy = self.d_ri // self.d_wy_h
        self.proj_k_real = nn.Parameter(torch.empty((self.d_ri, self.d_ri), dtype=dtype))
        self.alpha_gate_proj = nn.Linear(self.d_ri, self.h_wy, bias=False, dtype=dtype)
        self.theta_wy = nn.Parameter(torch.zeros((self.h_wy,), dtype=torch.float32))

    def forward(
        self, x: Tensor, doc_ids: Tensor, seed_carry: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        bsz, seq_t, d_ri = x.shape
        dt = x.dtype
        x_in = complex_rms_norm_torch(x)
        k_r = torch.matmul(x_in, self.proj_k_real.to(dt).transpose(-1, -2)).reshape(bsz, seq_t, self.h_wy, self.d_wy_h)
        k_f = k_r.float()
        v_r = (k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
        g_raw = self.alpha_gate_proj(x_in.to(self.alpha_gate_proj.weight.dtype)).float() * (1.0 / math.sqrt(float(d_ri)))
        th = self.theta_wy.float()
        th_eff = WAVE124_CUDA_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th))
        beta_wy = (th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
        y_wy, s_end = real_contractive_compact_wy_torch(
            x.reshape(bsz, seq_t, self.h_wy, self.d_wy_h).transpose(1, 2),
            v_r.transpose(1, 2),
            beta_wy,
            doc_ids,
            seed_carry=seed_carry,
        )
        return y_wy.transpose(1, 2).reshape(bsz, seq_t, d_ri), s_end


class Wave124CudaBlock(nn.Module):
    """Single Wave 124 `B2` block: real `2048->1024->2048` attn + `H=8` complex heads + real WY + real MLP."""

    def __init__(self, w124_cfg: Wave124CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__()
        w110 = w124_cfg.base.base.base.base
        self.d_c = int(w110.d_c)
        self.d_ri = 2 * self.d_c
        self.d_attn = int(w124_cfg.attn_real_dim)
        self.n_h = int(w124_cfg.attn_complex_heads)
        self.d_c_h = self.d_attn // (2 * self.n_h)
        self.d_c_attn = self.n_h * self.d_c_h
        self.gate_ch = min(16, self.d_ri)
        self.g_scale = 1.0 / math.sqrt(float(self.gate_ch))
        dt = torch.bfloat16 if bool(w110.bfloat16_weights) else torch.float32

        self.use_triton_attn = bool(w110.use_triton_attn)
        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.qkv_proj_real = nn.Parameter(torch.empty((3, self.d_attn, self.d_ri), dtype=dt))
        self.out_proj_real = nn.Parameter(torch.zeros((self.d_ri, self.d_attn), dtype=dt))
        self.attn_gate = nn.Linear(self.gate_ch, self.n_h, bias=False, dtype=dt)
        self.vac_raw = nn.Parameter(torch.zeros((self.n_h,), dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.zeros((self.n_h,), dtype=torch.float32))
        self.attn_gamma_raw = nn.Parameter(torch.zeros((self.n_h,), dtype=torch.float32))

        if has_ve:
            self.sa_lambdas = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.ve_gate = nn.Linear(self.gate_ch, self.n_h, bias=False, dtype=dt)
            self.ve_proj_real = nn.Parameter(torch.empty((self.d_attn, self.d_ri), dtype=dt))
        else:
            self.register_parameter("sa_lambdas", None)
            self.ve_gate = None
            self.register_parameter("ve_proj_real", None)

        if has_wy and str(w124_cfg.wy_kind) == "real_damped":
            self.compact_wy_real: _Wave124RealCompactWY | None = _Wave124RealCompactWY(self.d_ri, dt)
        else:
            self.compact_wy_real = None

        self.mlp = _RealQuadKerrMLP(self.d_c, int(w124_cfg.mlp_real_dim), dt)

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor,
        ve_ri: Tensor | None,
        window_size: int,
        resid_scale: float,
    ) -> Tensor:
        bsz, seq_t, _ = x_ri.shape
        dt = x_ri.dtype
        bl = self.block_lambdas.to(dt)
        x = bl[0] * x_ri + bl[1] * x0_ri
        h = complex_rms_norm_torch(x)
        qkv_w = self.qkv_proj_real.to(dt).reshape(3 * self.d_attn, self.d_ri)
        qkv = torch.matmul(h, qkv_w.transpose(-1, -2)).reshape(bsz, seq_t, 3, 2, self.n_h, self.d_c_h)
        q_re, q_im = qkv[:, :, 0, 0], qkv[:, :, 0, 1]
        k_re, k_im = qkv[:, :, 1, 0], qkv[:, :, 1, 1]
        v_re, v_im = qkv[:, :, 2, 0], qkv[:, :, 2, 1]

        if ve_ri is not None and self.ve_gate is not None and self.ve_proj_real is not None and self.sa_lambdas is not None:
            ve_b = torch.matmul(ve_ri.to(dt), self.ve_proj_real.to(dt).transpose(-1, -2))
            vg_w = (self.ve_gate.weight.float() * self.g_scale).to(self.ve_gate.weight.dtype)
            vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : self.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
            s0, s1 = self.sa_lambdas[0].to(dt), self.sa_lambdas[1].to(dt)
            v_re = s0 * v_re + s1 * (ve_b[..., : self.d_c_attn].reshape(bsz, seq_t, self.n_h, self.d_c_h) * vg)
            v_im = s0 * v_im + s1 * (ve_b[..., self.d_c_attn :].reshape(bsz, seq_t, self.n_h, self.d_c_h) * vg)

        q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
        k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
        k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
        if window_size == 0 and seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)

        qk_scale = float(self.d_c_h) ** 0.25
        vr = self.vac_raw.float()
        vac_f = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
        gam = self.attn_gamma_raw.float() * self.attn_gamma_raw.float()
        o_re, o_im = triton_quartic_born_attn(
            (q_re * qk_scale, q_im * qk_scale),
            (k_re * qk_scale, k_im * qk_scale),
            (v_re, v_im),
            (doc_ids, vac_f, gam),
            TritonQuarticBornConfig(window_size=int(window_size), eps=W110_TRITON_BORN_EPS, use_triton=self.use_triton_attn),
        )
        vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xr = self.xsa_raw.float()
        xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, self.n_h, 1, 1)
        o_re = (o_re.float() - xa * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
        o_im = (o_im.float() - xa * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

        ag_w = (self.attn_gate.weight.float() * self.g_scale).to(self.attn_gate.weight.dtype)
        ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : self.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        o_flat = torch.cat(
            ((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.d_c_attn), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.d_c_attn)),
            dim=-1,
        )
        x = x + resid_scale * torch.matmul(o_flat, self.out_proj_real.to(dt).transpose(-1, -2))
        if self.compact_wy_real is not None:
            x, _ = self.compact_wy_real(x, doc_ids, seed_carry=None)
        return x + resid_scale * self.mlp(complex_rms_norm_torch(x))


class Wave124CudaQuantumGPT(Wave123CudaQuantumGPT):
    """Complete Wave 124 `B2` PyTorch CUDA LM (real bottleneck attn + real WY + real MLP + sparse tables)."""

    def __init__(self, w124_cfg: Wave124CudaModelConfig) -> None:
        super().__init__(w124_cfg.base)
        self.w124_cfg = w124_cfg
        w110 = w124_cfg.base.base.base.base
        n_l, n_ve = int(w110.num_layers), int(w110.num_ve_banks)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))
        self.blocks = nn.ModuleDict(
            {str(i): Wave124CudaBlock(w124_cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )

    def forward_features(self, tokens: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor]:
        idx = (tokens.unsqueeze(0) if tokens.ndim == 1 else tokens).to(torch.long)
        doc_ids = torch.cumsum((idx == int(self.cfg.bos_token_id)).to(torch.int32), dim=1)
        use_ste = bool(self.cfg.readout_cfg.enable_int8_ste) and (not bool(eval_mode))
        x0 = self._readin_forward(idx, doc_ids, use_ste=use_ste)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx, use_ste=use_ste) for i in range(len(self.ve_banks))]
        d_c_h = int(self.w124_cfg.attn_real_dim) // (2 * int(self.w124_cfg.attn_complex_heads))
        cos_4d, sin_4d = compute_half_rope_f64_torch(d_c_h, int(idx.size(1)), 0, float(self.cfg.rope_base), (x0.device, dt))
        win_sched = resolve_w110_window_schedule(self.cfg.num_layers, self.cfg.window_size, self.cfg.window_pattern)
        x0_f = x0.float()
        x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        x, n_tot, n_half, enc_states = x0, int(self.cfg.num_layers), int(self.cfg.num_layers) // 2, []
        use_su2 = str(self.cfg.skip_mode) == "su2_cayley" and self.su2_skip_t is not None and self.su2_skip_p is not None
        for l_i in range(n_tot):
            if l_i >= n_half and enc_states:
                enc_x = enc_states.pop()
                dec_i = l_i - n_half
                if use_su2:
                    assert self.su2_skip_t is not None and self.su2_skip_p is not None
                    x = apply_su2_cayley_mirror_skip_torch(x, enc_x, self.su2_skip_t[dec_i], self.su2_skip_p[dec_i], self.cfg.n_heads)
                else:
                    x = x + rational_sigmoid_01_torch(self.skip_weights[dec_i]).to(dt) * enc_x
            x = psi0_highway_torch(x, x0_unit, self.psi0_highway.theta_x0[l_i])
            ve_l = ves[l_i] if l_i < len(ves) else (ves[n_tot - 1 - l_i] if (n_tot - 1 - l_i) < len(ves) else None)
            blk = self.blocks[str(l_i)]
            assert isinstance(blk, Wave124CudaBlock)
            x = blk(x, x0, cos_4d, sin_4d, doc_ids, ve_l, win_sched[l_i], float(self.cfg.resid_scale))
            if l_i < n_half:
                enc_states.append(x)
        return complex_rms_norm_torch(x), doc_ids


def load_wave124_cuda_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cuda",
    fp32: bool = False,
    use_triton: bool = True,
) -> tuple[Wave124CudaQuantumGPT, dict[str, Any]]:
    """Load a Wave 124 `B2` `.pt` checkpoint into `Wave124CudaQuantumGPT` (`strict=True`, `4` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    raw_cfg = dict(blob.get("cfg", {}))
    w123_raw = dict(raw_cfg.get("base", raw_cfg))
    w112_raw, gate_mode, mlp_mode, bi_buckets, bi_phases = _extract_w123_cfg_dicts(w123_raw)
    b109, skip_mode, ent_mode, wy_mode = _extract_w112_base_cfg_dicts(w112_raw)
    rc_raw = dict(b109.get("readout_cfg", {}))
    d_c = int(b109["d_c"])
    ro_cfg = Wave110CudaReadoutConfig(
        readout_mode=str(rc_raw.get("readout_mode", "a2_s2")),
        d_model_ri=int(rc_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(rc_raw.get("vocab_size", 50_257)),
        vocab_pad=int(rc_raw.get("vocab_pad", 50_304)),
        chunk_tokens=int(rc_raw.get("chunk_tokens", 2048)),
        head_vocab=int(rc_raw.get("head_vocab", 8192)),
        num_clusters=int(rc_raw.get("num_clusters", 32)),
        cluster_cap=int(rc_raw.get("cluster_cap", 1344)),
        tail_dim=int(rc_raw.get("tail_dim", d_c)),
        bucket_tok_cap=int(rc_raw.get("bucket_tok_cap", 512)),
        coinc_max=float(rc_raw.get("coinc_max", 12.0)),
        coinc_fine_max=float(rc_raw.get("coinc_fine_max", 24.0)),
        beta_max=float(rc_raw.get("beta_max", 100.0)),
        beta_floor_ratio=float(rc_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(rc_raw.get("beta_slope", 0.5)),
        enable_int8_ste=False,
    )
    ac_raw = dict(b109.get("attn_cfg", {}))
    w110_cfg = Wave110CudaModelConfig(
        d_c=d_c,
        n_heads=int(b109["n_heads"]),
        num_layers=int(b109["num_layers"]),
        mlp_expansion=float(b109.get("mlp_expansion", 3.0)),
        max_seq_len=int(b109.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(b109.get("bipartite_mat_dim", 0)),
        ve_num_phases=int(b109.get("ve_num_phases", 128)),
        num_ve_banks=int(b109.get("num_ve_banks", 4)),
        bos_token_id=int(b109.get("bos_token_id", 50_256)),
        rope_base=float(b109.get("rope_base", 4096.0)),
        resid_scale=float(b109.get("resid_scale", 1.0 / math.sqrt(2.0 * max(1, int(b109["num_layers"]))))),
        window_size=int(ac_raw.get("window_size", 512)),
        window_pattern=str(b109.get("window_pattern", "1:1")),
        attn_mode=str(ac_raw.get("attn_mode", "p2_p4")),
        bfloat16_weights=(not bool(fp32)),
        skip_mode=skip_mode,
        mtp_weight=0.0,
        use_triton_attn=bool(use_triton),
        readout_cfg=ro_cfg,
    )
    w124_cfg = Wave124CudaModelConfig(
        base=Wave123CudaModelConfig(
            base=Wave114CudaModelConfig(
                base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode=ent_mode, wy_mode=wy_mode),
                gate_mode=gate_mode,
            ),
            mlp_mode=mlp_mode,
            bigram_buckets=bi_buckets,
            bigram_phases=bi_phases,
        ),
        attn_kind=str(raw_cfg.get("attn_kind", "b2_real_bottleneck")),
        attn_real_dim=int(raw_cfg.get("attn_real_dim", 1024)),
        attn_complex_heads=int(raw_cfg.get("attn_complex_heads", 8)),
        mlp_real_dim=int(raw_cfg.get("mlp_real_dim", 6144)),
        wy_kind=str(raw_cfg.get("wy_kind", "real_damped")),
    )
    model = Wave124CudaQuantumGPT(w124_cfg)
    model_sd = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd}
    model.load_state_dict(filtered, strict=True)
    model.to(device=torch.device(device))
    meta = {
        "num_layers": int(w110_cfg.num_layers),
        "d_c": d_c,
        "attn_real_dim": int(w124_cfg.attn_real_dim),
        "attn_complex_heads": int(w124_cfg.attn_complex_heads),
        "mlp_real_dim": int(w124_cfg.mlp_real_dim),
        "wy_kind": str(w124_cfg.wy_kind),
        "bigram_buckets": int(bi_buckets),
        "num_ve_banks": int(w110_cfg.num_ve_banks),
    }
    return model, meta


def _init_w124_carry_state(model: Wave124CudaQuantumGPT, b_streams: int, p4_cfg: Wave112P4CarryConfig) -> dict[str, Any]:
    dev = next(model.parameters()).device
    dt = model.readout.w_root.dtype
    n_l = int(model.cfg.num_layers)
    d_ri = 2 * int(model.cfg.d_c)
    n_h = int(model.w124_cfg.attn_complex_heads)
    d_c_h = int(model.w124_cfg.attn_real_dim) // (2 * n_h)
    win_sched = resolve_w110_window_schedule(n_l, model.cfg.window_size, model.cfg.window_pattern)
    carry: dict[str, Any] = {
        "doc_offset": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_doc_last": torch.full((b_streams, 1), -1, device=dev, dtype=torch.int32),
        "prev_tok_last": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_readin_last": torch.zeros((b_streams, 1, d_ri), device=dev, dtype=dt),
        "kv_k_re": {}, "kv_k_im": {}, "kv_v_re": {}, "kv_v_im": {}, "kv_docs": {},
        "k_unshift_re": {}, "k_unshift_im": {}, "wy_s_real": {},
    }
    for l_i in range(n_l):
        keep_l = resolve_w112_p4_kv_carry_len(win_sched[l_i], p4_cfg)
        if keep_l > 0:
            carry["kv_k_re"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_c_h), device=dev, dtype=dt)
            carry["kv_k_im"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_c_h), device=dev, dtype=dt)
            carry["kv_v_re"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_c_h), device=dev, dtype=dt)
            carry["kv_v_im"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_c_h), device=dev, dtype=dt)
            carry["kv_docs"][l_i] = torch.full((b_streams, keep_l), -1, device=dev, dtype=torch.int32)
        if win_sched[l_i] == 0:
            carry["k_unshift_re"][l_i] = torch.zeros((b_streams, n_h, 1, d_c_h), device=dev, dtype=dt)
            carry["k_unshift_im"][l_i] = torch.zeros((b_streams, n_h, 1, d_c_h), device=dev, dtype=dt)
        blk = model.blocks[str(l_i)]
        assert isinstance(blk, Wave124CudaBlock)
        if blk.compact_wy_real is not None:
            wy = blk.compact_wy_real
            carry["wy_s_real"][l_i] = (
                torch.eye(wy.d_wy_h, device=dev, dtype=dt).view(1, 1, wy.d_wy_h, wy.d_wy_h).expand(b_streams, wy.h_wy, wy.d_wy_h, wy.d_wy_h).clone()
            )
    return carry


def _forward_block_w124_carry(
    blk: Wave124CudaBlock,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux_in: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    carry: dict[str, Any],
    meta: tuple[int, int, int, float, int, bool],
) -> Tensor:
    """Forward one `Wave124CudaBlock` with KV, half-key-shift, and real Compact-WY carry (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, win_l, keep_l, resid_scale, q_chunk, use_wy_carry = meta
    bsz, seq_t, _ = x_ri.shape
    dt = x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = complex_rms_norm_torch(x)
    qkv = torch.matmul(h, blk.qkv_proj_real.to(dt).reshape(3 * blk.d_attn, blk.d_ri).transpose(-1, -2)).reshape(bsz, seq_t, 3, 2, blk.n_h, blk.d_c_h)
    q_re, q_im = qkv[:, :, 0, 0], qkv[:, :, 0, 1]
    k_re, k_im = qkv[:, :, 1, 0], qkv[:, :, 1, 1]
    v_re, v_im = qkv[:, :, 2, 0], qkv[:, :, 2, 1]

    if ve_ri is not None and blk.ve_gate is not None and blk.ve_proj_real is not None and blk.sa_lambdas is not None:
        ve_b = torch.matmul(ve_ri.to(dt), blk.ve_proj_real.to(dt).transpose(-1, -2))
        vg_w = (blk.ve_gate.weight.float() * blk.g_scale).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        s0, s1 = blk.sa_lambdas[0].to(dt), blk.sa_lambdas[1].to(dt)
        v_re = s0 * v_re + s1 * (ve_b[..., : blk.d_c_attn].reshape(bsz, seq_t, blk.n_h, blk.d_c_h) * vg)
        v_im = s0 * v_im + s1 * (ve_b[..., blk.d_c_attn :].reshape(bsz, seq_t, blk.n_h, blk.d_c_h) * vg)

    q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
    k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
    v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    if win_l == 0:
        next_ku_r, next_ku_i = k_re[:, :, -1:, :].detach(), k_im[:, :, -1:, :].detach()
        if keep_l > 0:
            kr_e, ki_e = apply_half_key_shift_torch(
                torch.cat((carry["k_unshift_re"][l_idx], k_re), dim=2),
                torch.cat((carry["k_unshift_im"][l_idx], k_im), dim=2),
                torch.cat((prev_doc_eff, doc_ids), dim=1),
            )
            k_re, k_im = kr_e[:, :, 1:, :], ki_e[:, :, 1:, :]
        elif seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)
        carry["k_unshift_re"][l_idx], carry["k_unshift_im"][l_idx] = next_ku_r, next_ku_i

    qk_scale = float(blk.d_c_h) ** 0.25
    q_re, q_im = q_re * qk_scale, q_im * qk_scale
    k_re, k_im = k_re * qk_scale, k_im * qk_scale
    vr = blk.vac_raw.float()
    vac_f = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    gam = blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()
    if keep_l > 0:
        k_rf = torch.cat((carry["kv_k_re"][l_idx], k_re), dim=2)
        k_if = torch.cat((carry["kv_k_im"][l_idx], k_im), dim=2)
        v_rf = torch.cat((carry["kv_v_re"][l_idx], v_re), dim=2)
        v_if = torch.cat((carry["kv_v_im"][l_idx], v_im), dim=2)
        doc_f = torch.cat((carry["kv_docs"][l_idx], doc_ids), dim=1)
        carry["kv_k_re"][l_idx], carry["kv_k_im"][l_idx] = k_rf[:, :, -keep_l:, :].detach(), k_if[:, :, -keep_l:, :].detach()
        carry["kv_v_re"][l_idx], carry["kv_v_im"][l_idx] = v_rf[:, :, -keep_l:, :].detach(), v_if[:, :, -keep_l:, :].detach()
        carry["kv_docs"][l_idx] = doc_f[:, -keep_l:].detach()
    else:
        k_rf, k_if, v_rf, v_if, doc_f = k_re, k_im, v_re, v_im, doc_ids

    o_re, o_im = kv_cached_quartic_born_attn_torch(
        (q_re, q_im), (k_rf, k_if), (v_rf, v_if), (doc_ids, doc_f, vac_f, gam),
        (int(win_l), W110_TRITON_BORN_EPS, int(q_chunk)),
    )
    vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
    ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    xr = blk.xsa_raw.float()
    xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, blk.n_h, 1, 1)
    o_re = (o_re.float() - xa * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
    o_im = (o_im.float() - xa * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

    ag_w = (blk.attn_gate.weight.float() * blk.g_scale).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    o_flat = torch.cat(
        ((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_c_attn), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_c_attn)),
        dim=-1,
    )
    x = x + resid_scale * torch.matmul(o_flat, blk.out_proj_real.to(dt).transpose(-1, -2))
    if blk.compact_wy_real is not None:
        seed_c = (carry["wy_s_real"][l_idx], prev_doc_eff[:, 0]) if use_wy_carry else None
        x, s_end = blk.compact_wy_real(x, doc_ids, seed_carry=seed_c)
        if use_wy_carry:
            carry["wy_s_real"][l_idx] = s_end.detach()
    return x + resid_scale * blk.mlp(complex_rms_norm_torch(x))


@torch.no_grad()
def evaluate_wave124_official_10m_p4_carry(
    model: Wave124CudaQuantumGPT,
    val_path: Path,
    eval_dims: tuple[int, int, int],
    p4_cfg: Wave112P4CarryConfig,
    precomputed_ro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 with `P4` KV + real WY + Bigram carry (`5` args <= 8)."""
    from scripts.eval_wave110_cuda import _compute_a2s2_top1_hits_chunked

    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    b_streams = max(1, int(batch_size))
    dt = model.readout.w_root.dtype
    ro_pre = precomputed_ro if precomputed_ro is not None else model.readout.prepare_step_weights(dt, use_ste=False)
    win_sched = resolve_w110_window_schedule(model.cfg.num_layers, model.cfg.window_size, model.cfg.window_pattern)
    d_c_h = int(model.w124_cfg.attn_real_dim) // (2 * int(model.w124_cfg.attn_complex_heads))

    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_tok_avail = min(total_tokens - 1, max_eval_tokens)
        n_chunks = n_tok_avail // (b_streams * seq_len)
        stream_len = n_chunks * seq_len
        n_eval_tok = b_streams * stream_len
        tokens_1d = np.asarray(opened[: n_eval_tok + 1], dtype=np.int64)
        carry = _init_w124_carry_state(model, b_streams, p4_cfg)

        total_nll, total_top1, total_toks = 0.0, 0, 0
        t0 = time.perf_counter()
        for c_idx in range(n_chunks):
            off = c_idx * seq_len
            xs_np = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_streams)], axis=0)
            ys_np = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_streams)], axis=0)
            xb = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            yb = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            rope_off = resolve_w112_p4_rope_offset(c_idx, seq_len, int(model.cfg.max_seq_len), p4_cfg)
            doc_ids = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1) + carry["doc_offset"]
            prev_doc_eff = carry["prev_doc_last"] if p4_cfg.use_kv_carry else (doc_ids[:, :1] - 1)
            prev_c = (carry["prev_readin_last"], carry["prev_tok_last"], carry["prev_doc_last"]) if p4_cfg.use_kv_carry else None
            x_pre = model._readin_pre_norm(xb, doc_ids, False, prev_carry=prev_c)
            x0 = complex_rms_norm_torch(x_pre)
            ves = [model._ve_forward(model.ve_banks[str(i)], xb, use_ste=False) for i in range(len(model.ve_banks))]
            cos_4d, sin_4d = compute_half_rope_f64_torch(d_c_h, int(xb.size(1)), rope_off, float(model.cfg.rope_base), (dev, x0.dtype))

            x0_f = x0.float()
            x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
            x, n_tot, n_half, enc_states = x0, int(model.cfg.num_layers), int(model.cfg.num_layers) // 2, []
            use_su2 = str(model.cfg.skip_mode) == "su2_cayley" and model.su2_skip_t is not None and model.su2_skip_p is not None
            for l_i in range(n_tot):
                if l_i >= n_half and enc_states:
                    enc_x = enc_states.pop()
                    dec_i = l_i - n_half
                    if use_su2:
                        assert model.su2_skip_t is not None and model.su2_skip_p is not None
                        x = apply_su2_cayley_mirror_skip_torch(x, enc_x, model.su2_skip_t[dec_i], model.su2_skip_p[dec_i], model.cfg.n_heads)
                    else:
                        x = x + rational_sigmoid_01_torch(model.skip_weights[dec_i]).to(x0.dtype) * enc_x
                x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[l_i])
                ve_l = ves[l_i] if l_i < len(ves) else (ves[n_tot - 1 - l_i] if (n_tot - 1 - l_i) < len(ves) else None)
                win_l = win_sched[l_i]
                keep_l = resolve_w112_p4_kv_carry_len(win_l, p4_cfg)
                blk = model.blocks[str(l_i)]
                assert isinstance(blk, Wave124CudaBlock)
                x = _forward_block_w124_carry(
                    blk, x, x0, (cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_l), carry,
                    (l_i, win_l, keep_l, float(model.cfg.resid_scale), int(p4_cfg.q_chunk), bool(p4_cfg.use_wy_carry)),
                )
                if l_i < n_half:
                    enc_states.append(x)

            carry["prev_readin_last"] = x_pre[:, -1:, :].detach()
            carry["prev_tok_last"] = xb[:, -1:].to(torch.int32).detach()
            carry["prev_doc_last"] = doc_ids[:, -1:].detach()
            carry["doc_offset"] = doc_ids[:, -1:].detach()

            h_ri = complex_rms_norm_torch(x)
            hf = h_ri.float()
            xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
            loss_ar, ro_h, ctrl_pair = model.readout.forward_loss(xc_norm, yb, eval_mode=True, precomputed_ro=ro_pre)
            n_valid = int(((yb >= 0) & (yb < v_eff)).sum().item())
            total_nll += float(loss_ar.item()) * float(max(1, n_valid))
            total_top1 += _compute_a2s2_top1_hits_chunked(model, xc_norm, ctrl_pair, yb, ro_h)
            total_toks += n_valid
            if (c_idx + 1) % W112_P4_PROGRESS_EVERY_CHUNKS == 0 or (c_idx + 1) == n_chunks:
                dt_now = max(1.0e-6, time.perf_counter() - t0)
                print(
                    f"  [W124 P4 {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] chunk {c_idx+1}/{n_chunks} "
                    f"({total_toks/1e6:.2f}M tok) | running_CE={total_nll/max(1, total_toks):.6f} | {total_toks/dt_now:.0f} tok/s",
                    flush=True,
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_s = max(1.0e-6, time.perf_counter() - t0)

    ce = total_nll / float(max(1, total_toks))
    return {
        "eval_mode": str(p4_cfg.eval_mode),
        "rope_offset_mode": str(p4_cfg.rope_offset_mode),
        "batch_streams": int(b_streams),
        "ce": round(ce, 6),
        "ppl": round(pow(math.e, min(WAVE124_CUDA_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(total_top1) / float(max(1, total_toks)), 4),
        "tokens": int(total_toks),
        "wall_s": round(dt_s, 3),
        "tok_per_s": round(float(total_toks) / dt_s, 1),
        "training_shards_read": int(len(spy.violations)),
    }


__all__ = [
    "WAVE124_CUDA_PPL_CAP",
    "WAVE124_CUDA_REAL_WY_BETA_MAX",
    "WAVE124_CUDA_REAL_WY_CHUNK",
    "WAVE124_CUDA_REAL_WY_HEAD_DIM",
    "Wave124CudaBlock",
    "Wave124CudaModelConfig",
    "Wave124CudaQuantumGPT",
    "evaluate_wave124_official_10m_p4_carry",
    "load_wave124_cuda_checkpoint",
    "real_contractive_compact_wy_torch",
]
