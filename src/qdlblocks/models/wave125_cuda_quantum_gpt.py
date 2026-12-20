r"""Wave 125 Pure-Quantum PyTorch CUDA Mirror: `B1-poly` Real Anti-Aliased Born + Configurable `c_sz` Real WY.

When to Use This Building Block:
- Certify Wave 125 `B1-poly` `.pt` checkpoints (`w125_b1poly_flagship_*`) locally on RTX 5060 Ti across
  Official `10,485,760`-token FineWeb Shard-0 in BOTH `carry_kv_wy / continuous` and `baseline` modes,
  plus `Rep64K` and `INT8_DELTA == 0.0` (covering `fat_readin`, `bigram_readin`, and all `8` `ve_banks`).

Why It Was Built & Provenance (`Wave 125` / `EXPERIMENT_PLAN_144.md` / Rule 4 & Rule 6):
- Composes frozen Wave 110–124 CUDA building blocks (`Wave124CudaQuantumGPT`, `real_contractive_compact_wy_torch`,
  `_RealQuadKerrMLP`) and `wave125_torch_b1poly_kv_cached_attention` without mutating any legacy wave file.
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
    resolve_w112_p4_kv_carry_len,
    resolve_w112_p4_rope_offset,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_NORM_EPS,
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    apply_su2_cayley_mirror_skip_torch,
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
from qdlblocks.models.wave124_cuda_quantum_gpt import (
    WAVE124_CUDA_PPL_CAP,
    WAVE124_CUDA_REAL_WY_BETA_MAX,
    WAVE124_CUDA_REAL_WY_HEAD_DIM,
    Wave124CudaModelConfig,
    _inv_rec_tril_real_torch,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    WAVE125_B1POLY_EPS,
    WAVE125_B1POLY_TORCH_Q_CHUNK,
    wave125_torch_b1poly_kv_cached_attention,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_144.md Section 3 & wave125_b1poly_flagship.py
# ==============================================================================
WAVE125_CUDA_B1POLY_VAC_SCALE: float = 0.005
WAVE125_CUDA_DEFAULT_WY_CHUNK: int = 16


@dataclass(frozen=True)
class Wave125CudaModelConfig:
    """Wave 125 `B1-poly` PyTorch CUDA model config composing `Wave124CudaModelConfig` (`4` fields <= 8)."""

    base: Wave124CudaModelConfig = Wave124CudaModelConfig()
    attn_score_kind: str = "b1_poly"
    vac_scale: float = WAVE125_CUDA_B1POLY_VAC_SCALE
    wy_chunk_size: int = WAVE125_CUDA_DEFAULT_WY_CHUNK


def real_contractive_compact_wy_chunked_torch(
    psi_r: Tensor,
    v_r: Tensor,
    beta_r: Tensor,
    doc_ids: Tensor,
    chunk_size: int = WAVE125_CUDA_DEFAULT_WY_CHUNK,
    seed_carry: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Strictly causal real Compact-WY `I - Y T Y^T` with configurable `c_sz in {16,32,64}` & carry (`6` args)."""
    bsz, n_heads, seq_t, d_h = psi_r.shape
    dev, work_dt = psi_r.device, psi_r.dtype
    if seq_t == 0:
        eye0 = torch.eye(d_h, device=dev, dtype=work_dt).view(1, 1, d_h, d_h).expand(bsz, n_heads, d_h, d_h).clone()
        return psi_r, (seed_carry[0] if seed_carry is not None else eye0)

    c_sz, n_bh = int(chunk_size), bsz * n_heads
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
    triu_d = torch.triu(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=0)[None, None]
    m_mat = torch.where(same_doc & tril_s, b_c[:, :, :, None] * gram, torch.zeros_like(gram))
    inv_m = _inv_rec_tril_real_torch(m_mat.reshape(n_bh * n_blk, c_sz, c_sz), c_sz).reshape(n_bh, n_blk, c_sz, c_sz)
    t_mat = torch.where(same_doc & tril_d, inv_m * b_c[:, :, None, :], torch.zeros_like(inv_m)).to(work_dt)

    end_m = (doc_c == doc_c[:, :, -1:]).to(work_dt).unsqueeze(-1)
    v_end = v_c * end_m
    tv_end = torch.matmul(t_mat.float(), v_end.float()).to(work_dt)
    eye_d = torch.eye(d_h, device=dev, dtype=torch.float32).view(1, 1, d_h, d_h)
    q_blk = (eye_d - torch.matmul(v_end.float().transpose(-1, -2), tv_end.float())).to(work_dt)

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
    vp = torch.matmul(v_c.float(), p_eff.float().transpose(-1, -2))
    vp_m = torch.where(same_doc & triu_d, vp, torch.zeros_like(vp)).to(work_dt)
    tvp = torch.matmul(t_mat.float(), vp_m.float())
    tvp_m = torch.where(same_doc & triu_d, tvp, torch.zeros_like(tvp)).to(work_dt)
    y_c = (p_eff.float() - torch.matmul(tvp_m.float().transpose(-1, -2), v_c.float())).to(work_dt)
    return y_c.reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :], s_cur.reshape(bsz, n_heads, d_h, d_h)


def _real_unit_norm_torch(x: Tensor) -> Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(x.dtype)


def _apply_real_rope_torch(x: Tensor, cos_4d: Tensor, sin_4d: Tensor) -> Tensor:
    half = int(x.size(-1)) // 2
    xa, xb = x[..., :half], x[..., half:]
    return torch.cat((xa * cos_4d - xb * sin_4d, xa * sin_4d + xb * cos_4d), dim=-1)


def _apply_real_half_key_shift_torch(k: Tensor, doc_ids: Tensor) -> Tensor:
    half = int(k.size(-1)) // 2
    qtr = half // 2
    same_prev = (doc_ids[:, 1:] == doc_ids[:, :-1])[:, None, :, None]
    ka, kb = k[..., :half], k[..., half:]
    ka_hi = torch.cat((ka[:, :, :1, qtr:], torch.where(same_prev, ka[:, :, :-1, qtr:], ka[:, :, 1:, qtr:])), dim=2)
    kb_hi = torch.cat((kb[:, :, :1, qtr:], torch.where(same_prev, kb[:, :, :-1, qtr:], kb[:, :, 1:, qtr:])), dim=2)
    return torch.cat((ka[..., :qtr], ka_hi, kb[..., :qtr], kb_hi), dim=-1)


class _Wave125RealCompactWY(nn.Module):
    """Real contractive Compact-WY module with configurable `c_sz` mirroring `blocks.*.compact_wy_real.*`."""

    def __init__(self, d_ri: int, chunk_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.d_ri, self.chunk_size = int(d_ri), int(chunk_size)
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
        v_r = _real_unit_norm_torch(torch.matmul(x_in, self.proj_k_real.to(dt).transpose(-1, -2)).reshape(bsz, seq_t, self.h_wy, self.d_wy_h))
        g_raw = self.alpha_gate_proj(x_in.to(self.alpha_gate_proj.weight.dtype)).float() * (1.0 / math.sqrt(float(d_ri)))
        th = self.theta_wy.float()
        th_eff = WAVE124_CUDA_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th))
        beta_wy = (th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
        y_wy, s_end = real_contractive_compact_wy_chunked_torch(
            x.reshape(bsz, seq_t, self.h_wy, self.d_wy_h).transpose(1, 2),
            v_r.transpose(1, 2),
            beta_wy,
            doc_ids,
            self.chunk_size,
            seed_carry=seed_carry,
        )
        return y_wy.transpose(1, 2).reshape(bsz, seq_t, d_ri), s_end


class Wave125CudaBlock(nn.Module):
    """Single Wave 125 `B1-poly` block (`H=8, d_real=128`, `vac_scale = 0.005`, real WY, `6144r` real MLP)."""

    def __init__(self, w125_cfg: Wave125CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__()
        w124 = w125_cfg.base
        w110 = w124.base.base.base.base
        self.d_c = int(w110.d_c)
        self.d_ri = 2 * self.d_c
        self.d_attn = int(w124.attn_real_dim)
        self.n_h = int(w124.attn_complex_heads)
        self.d_real = self.d_attn // self.n_h
        self.vac_scale = float(w125_cfg.vac_scale)
        self.gate_ch = min(16, self.d_ri)
        self.g_scale = 1.0 / math.sqrt(float(self.gate_ch))
        dt = torch.bfloat16 if bool(w110.bfloat16_weights) else torch.float32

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

        if has_wy and str(w124.wy_kind) == "real_damped":
            self.compact_wy_real: _Wave125RealCompactWY | None = _Wave125RealCompactWY(self.d_ri, int(w125_cfg.wy_chunk_size), dt)
        else:
            self.compact_wy_real = None

        self.mlp = _RealQuadKerrMLP(self.d_c, int(w124.mlp_real_dim), dt)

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
        qkv = torch.matmul(h, self.qkv_proj_real.to(dt).reshape(3 * self.d_attn, self.d_ri).transpose(-1, -2)).reshape(bsz, seq_t, 3, self.n_h, self.d_real)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if ve_ri is not None and self.ve_gate is not None and self.ve_proj_real is not None and self.sa_lambdas is not None:
            ve_b = torch.matmul(ve_ri.to(dt), self.ve_proj_real.to(dt).transpose(-1, -2)).reshape(bsz, seq_t, self.n_h, self.d_real)
            vg_w = (self.ve_gate.weight.float() * self.g_scale).to(self.ve_gate.weight.dtype)
            vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : self.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
            s0, s1 = self.sa_lambdas[0].to(dt), self.sa_lambdas[1].to(dt)
            v = s0 * v + s1 * (ve_b * vg)

        q = _apply_real_rope_torch(_real_unit_norm_torch(q.transpose(1, 2)), cos_4d, sin_4d)
        k = _apply_real_rope_torch(_real_unit_norm_torch(k.transpose(1, 2)), cos_4d, sin_4d)
        v = v.transpose(1, 2)
        if window_size == 0 and seq_t > 1:
            k = _apply_real_half_key_shift_torch(k, doc_ids)

        vr = self.vac_raw.float()
        vac_f = W110_CUDA_NORM_EPS + self.vac_scale * (vr * vr / (1.0 + vr * vr))
        gam = self.attn_gamma_raw.float() * self.attn_gamma_raw.float()
        o = wave125_torch_b1poly_kv_cached_attention(
            q, k, v, (doc_ids, doc_ids, vac_f, gam), (int(window_size), WAVE125_B1POLY_EPS, WAVE125_B1POLY_TORCH_Q_CHUNK)
        )
        vn = _real_unit_norm_torch(v)
        ov = (o.float() * vn.float()).sum(dim=-1, keepdim=True)
        xr = self.xsa_raw.float()
        xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, self.n_h, 1, 1)
        o = (o.float() - xa * ov * vn.float()).to(dt)

        ag_w = (self.attn_gate.weight.float() * self.g_scale).to(self.attn_gate.weight.dtype)
        ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : self.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        o_flat = (o.transpose(1, 2) * ag).reshape(bsz, seq_t, self.d_attn)
        x = x + resid_scale * torch.matmul(o_flat, self.out_proj_real.to(dt).transpose(-1, -2))
        if self.compact_wy_real is not None:
            x, _ = self.compact_wy_real(x, doc_ids, seed_carry=None)
        return x + resid_scale * self.mlp(complex_rms_norm_torch(x))


class Wave125CudaQuantumGPT(Wave123CudaQuantumGPT):
    """Complete Wave 125 `B1-poly` PyTorch CUDA LM."""

    def __init__(self, w125_cfg: Wave125CudaModelConfig) -> None:
        super().__init__(w125_cfg.base.base)
        self.w125_cfg = w125_cfg
        w110 = w125_cfg.base.base.base.base.base
        n_l, n_ve = int(w110.num_layers), int(w110.num_ve_banks)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))
        self.blocks = nn.ModuleDict(
            {str(i): Wave125CudaBlock(w125_cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )

    def forward_features(self, tokens: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor]:
        idx = (tokens.unsqueeze(0) if tokens.ndim == 1 else tokens).to(torch.long)
        doc_ids = torch.cumsum((idx == int(self.cfg.bos_token_id)).to(torch.int32), dim=1)
        use_ste = bool(self.cfg.readout_cfg.enable_int8_ste) and (not bool(eval_mode))
        x0 = self._readin_forward(idx, doc_ids, use_ste=use_ste)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx, use_ste=use_ste) for i in range(len(self.ve_banks))]
        d_rot = int(self.w125_cfg.base.attn_real_dim) // (2 * int(self.w125_cfg.base.attn_complex_heads))
        cos_4d, sin_4d = compute_half_rope_f64_torch(d_rot, int(idx.size(1)), 0, float(self.cfg.rope_base), (x0.device, dt))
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
            assert isinstance(blk, Wave125CudaBlock)
            x = blk(x, x0, cos_4d, sin_4d, doc_ids, ve_l, win_sched[l_i], float(self.cfg.resid_scale))
            if l_i < n_half:
                enc_states.append(x)
        return complex_rms_norm_torch(x), doc_ids


def load_wave125_cuda_checkpoint(
    ckpt_path: Path, device: torch.device | str = "cuda", fp32: bool = False
) -> tuple[Wave125CudaQuantumGPT, dict[str, Any]]:
    """Load a Wave 125 `B1-poly` `.pt` checkpoint into `Wave125CudaQuantumGPT` (`strict=True`, `3` args)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    raw_cfg = dict(blob.get("cfg", {}))
    w124_raw = dict(raw_cfg.get("base", raw_cfg))
    w123_raw = dict(w124_raw.get("base", w124_raw))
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
        d_c=d_c, n_heads=int(b109["n_heads"]), num_layers=int(b109["num_layers"]),
        mlp_expansion=float(b109.get("mlp_expansion", 3.0)), max_seq_len=int(b109.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(b109.get("bipartite_mat_dim", 0)), ve_num_phases=int(b109.get("ve_num_phases", 128)),
        num_ve_banks=int(b109.get("num_ve_banks", 8)), bos_token_id=int(b109.get("bos_token_id", 50_256)),
        rope_base=float(b109.get("rope_base", 4096.0)),
        resid_scale=float(b109.get("resid_scale", 1.0 / math.sqrt(2.0 * max(1, int(b109["num_layers"]))))),
        window_size=int(ac_raw.get("window_size", 512)), window_pattern=str(b109.get("window_pattern", "1:1")),
        attn_mode=str(ac_raw.get("attn_mode", "p2_p4")), bfloat16_weights=(not bool(fp32)),
        skip_mode=skip_mode, mtp_weight=0.0, use_triton_attn=False, readout_cfg=ro_cfg,
    )
    w124_cfg = Wave124CudaModelConfig(
        base=Wave123CudaModelConfig(
            base=Wave114CudaModelConfig(
                base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode=ent_mode, wy_mode=wy_mode), gate_mode=gate_mode
            ),
            mlp_mode=mlp_mode, bigram_buckets=bi_buckets, bigram_phases=bi_phases,
        ),
        attn_kind=str(w124_raw.get("attn_kind", "b2_real_bottleneck")),
        attn_real_dim=int(w124_raw.get("attn_real_dim", 1024)),
        attn_complex_heads=int(w124_raw.get("attn_complex_heads", 8)),
        mlp_real_dim=int(w124_raw.get("mlp_real_dim", 6144)),
        wy_kind=str(w124_raw.get("wy_kind", "real_damped")),
    )
    w125_cfg = Wave125CudaModelConfig(
        base=w124_cfg,
        attn_score_kind=str(raw_cfg.get("attn_score_kind", "b1_poly")),
        vac_scale=float(raw_cfg.get("vac_scale", WAVE125_CUDA_B1POLY_VAC_SCALE)),
        wy_chunk_size=int(raw_cfg.get("wy_chunk_size", WAVE125_CUDA_DEFAULT_WY_CHUNK)),
    )
    model = Wave125CudaQuantumGPT(w125_cfg)
    model_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in model_sd}, strict=True)
    model.to(device=torch.device(device))
    meta = {
        "num_layers": int(w110_cfg.num_layers), "d_c": d_c,
        "attn_real_dim": int(w124_cfg.attn_real_dim), "attn_complex_heads": int(w124_cfg.attn_complex_heads),
        "mlp_real_dim": int(w124_cfg.mlp_real_dim), "wy_kind": str(w124_cfg.wy_kind),
        "wy_chunk_size": int(w125_cfg.wy_chunk_size), "vac_scale": float(w125_cfg.vac_scale),
        "bigram_buckets": int(bi_buckets), "num_ve_banks": int(w110_cfg.num_ve_banks),
    }
    return model, meta


def _init_w125_carry_state(model: Wave125CudaQuantumGPT, b_streams: int, p4_cfg: Wave112P4CarryConfig) -> dict[str, Any]:
    dev = next(model.parameters()).device
    dt = model.readout.w_root.dtype
    n_l, d_ri = int(model.cfg.num_layers), 2 * int(model.cfg.d_c)
    n_h = int(model.w125_cfg.base.attn_complex_heads)
    d_real = int(model.w125_cfg.base.attn_real_dim) // n_h
    win_sched = resolve_w110_window_schedule(n_l, model.cfg.window_size, model.cfg.window_pattern)
    carry: dict[str, Any] = {
        "doc_offset": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_doc_last": torch.full((b_streams, 1), -1, device=dev, dtype=torch.int32),
        "prev_tok_last": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_readin_last": torch.zeros((b_streams, 1, d_ri), device=dev, dtype=dt),
        "kv_k": {}, "kv_v": {}, "kv_docs": {}, "k_unshift": {}, "wy_s_real": {},
    }
    for l_i in range(n_l):
        keep_l = resolve_w112_p4_kv_carry_len(win_sched[l_i], p4_cfg)
        if keep_l > 0:
            carry["kv_k"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_real), device=dev, dtype=dt)
            carry["kv_v"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_real), device=dev, dtype=dt)
            carry["kv_docs"][l_i] = torch.full((b_streams, keep_l), -1, device=dev, dtype=torch.int32)
        if win_sched[l_i] == 0:
            carry["k_unshift"][l_i] = torch.zeros((b_streams, n_h, 1, d_real), device=dev, dtype=dt)
        blk = model.blocks[str(l_i)]
        assert isinstance(blk, Wave125CudaBlock)
        if blk.compact_wy_real is not None:
            wy = blk.compact_wy_real
            carry["wy_s_real"][l_i] = (
                torch.eye(wy.d_wy_h, device=dev, dtype=dt).view(1, 1, wy.d_wy_h, wy.d_wy_h).expand(b_streams, wy.h_wy, wy.d_wy_h, wy.d_wy_h).clone()
            )
    return carry


def _forward_block_w125_carry(
    blk: Wave125CudaBlock,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux_in: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    carry: dict[str, Any],
    meta: tuple[int, int, int, float, int, bool],
) -> Tensor:
    """Forward one `Wave125CudaBlock` with KV, half-key-shift, and real Compact-WY carry (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, win_l, keep_l, resid_scale, q_chunk, use_wy_carry = meta
    bsz, seq_t, _ = x_ri.shape
    dt = x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = complex_rms_norm_torch(x)
    qkv = torch.matmul(h, blk.qkv_proj_real.to(dt).reshape(3 * blk.d_attn, blk.d_ri).transpose(-1, -2)).reshape(bsz, seq_t, 3, blk.n_h, blk.d_real)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    if ve_ri is not None and blk.ve_gate is not None and blk.ve_proj_real is not None and blk.sa_lambdas is not None:
        ve_b = torch.matmul(ve_ri.to(dt), blk.ve_proj_real.to(dt).transpose(-1, -2)).reshape(bsz, seq_t, blk.n_h, blk.d_real)
        vg_w = (blk.ve_gate.weight.float() * blk.g_scale).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        s0, s1 = blk.sa_lambdas[0].to(dt), blk.sa_lambdas[1].to(dt)
        v = s0 * v + s1 * (ve_b * vg)

    q = _apply_real_rope_torch(_real_unit_norm_torch(q.transpose(1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_torch(_real_unit_norm_torch(k.transpose(1, 2)), cos_4d, sin_4d)
    v = v.transpose(1, 2)
    if win_l == 0:
        next_ku = k[:, :, -1:, :].detach()
        if keep_l > 0:
            k_ext = _apply_real_half_key_shift_torch(torch.cat((carry["k_unshift"][l_idx], k), dim=2), torch.cat((prev_doc_eff, doc_ids), dim=1))
            k = k_ext[:, :, 1:, :]
        elif seq_t > 1:
            k = _apply_real_half_key_shift_torch(k, doc_ids)
        carry["k_unshift"][l_idx] = next_ku

    vr = blk.vac_raw.float()
    vac_f = W110_CUDA_NORM_EPS + blk.vac_scale * (vr * vr / (1.0 + vr * vr))
    gam = blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()
    if keep_l > 0:
        k_f = torch.cat((carry["kv_k"][l_idx], k), dim=2)
        v_f = torch.cat((carry["kv_v"][l_idx], v), dim=2)
        doc_f = torch.cat((carry["kv_docs"][l_idx], doc_ids), dim=1)
        carry["kv_k"][l_idx], carry["kv_v"][l_idx], carry["kv_docs"][l_idx] = k_f[:, :, -keep_l:, :].detach(), v_f[:, :, -keep_l:, :].detach(), doc_f[:, -keep_l:].detach()
    else:
        k_f, v_f, doc_f = k, v, doc_ids

    o = wave125_torch_b1poly_kv_cached_attention(q, k_f, v_f, (doc_ids, doc_f, vac_f, gam), (int(win_l), WAVE125_B1POLY_EPS, int(q_chunk)))
    vn = _real_unit_norm_torch(v)
    ov = (o.float() * vn.float()).sum(dim=-1, keepdim=True)
    xr = blk.xsa_raw.float()
    xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, blk.n_h, 1, 1)
    o = (o.float() - xa * ov * vn.float()).to(dt)

    ag_w = (blk.attn_gate.weight.float() * blk.g_scale).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    o_flat = (o.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_attn)
    x = x + resid_scale * torch.matmul(o_flat, blk.out_proj_real.to(dt).transpose(-1, -2))
    if blk.compact_wy_real is not None:
        seed_c = (carry["wy_s_real"][l_idx], prev_doc_eff[:, 0]) if use_wy_carry else None
        x, s_end = blk.compact_wy_real(x, doc_ids, seed_carry=seed_c)
        if use_wy_carry:
            carry["wy_s_real"][l_idx] = s_end.detach()
    return x + resid_scale * blk.mlp(complex_rms_norm_torch(x))


@torch.no_grad()
def evaluate_wave125_official_10m_p4_carry(
    model: Wave125CudaQuantumGPT,
    val_path: Path,
    eval_dims: tuple[int, int, int],
    p4_cfg: Wave112P4CarryConfig,
    precomputed_ro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 with `P4` KV + real WY + Bigram carry (`5` args)."""
    from scripts.eval_wave110_cuda import _compute_a2s2_top1_hits_chunked

    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    dev = next(model.parameters()).device
    v_eff, b_streams = int(model.cfg.readout_cfg.vocab_size), max(1, int(batch_size))
    dt = model.readout.w_root.dtype
    ro_pre = precomputed_ro if precomputed_ro is not None else model.readout.prepare_step_weights(dt, use_ste=False)
    win_sched = resolve_w110_window_schedule(model.cfg.num_layers, model.cfg.window_size, model.cfg.window_pattern)
    d_rot = int(model.w125_cfg.base.attn_real_dim) // (2 * int(model.w125_cfg.base.attn_complex_heads))

    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_chunks = min(total_tokens - 1, max_eval_tokens) // (b_streams * seq_len)
        stream_len = n_chunks * seq_len
        tokens_1d = np.asarray(opened[: b_streams * stream_len + 1], dtype=np.int64)
        carry = _init_w125_carry_state(model, b_streams, p4_cfg)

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
            cos_4d, sin_4d = compute_half_rope_f64_torch(d_rot, int(xb.size(1)), rope_off, float(model.cfg.rope_base), (dev, x0.dtype))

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
                assert isinstance(blk, Wave125CudaBlock)
                x = _forward_block_w125_carry(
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
                    f"  [W125 P4 {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] chunk {c_idx+1}/{n_chunks} "
                    f"({total_toks/1e6:.2f}M tok) | running_CE={total_nll/max(1, total_toks):.6f} | {total_toks/dt_now:.0f} tok/s",
                    flush=True,
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_s = max(1.0e-6, time.perf_counter() - t0)

    ce = total_nll / float(max(1, total_toks))
    return {
        "eval_mode": str(p4_cfg.eval_mode), "rope_offset_mode": str(p4_cfg.rope_offset_mode),
        "batch_streams": int(b_streams), "ce": round(ce, 6),
        "ppl": round(pow(math.e, min(WAVE124_CUDA_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(total_top1) / float(max(1, total_toks)), 4),
        "tokens": int(total_toks), "wall_s": round(dt_s, 3),
        "tok_per_s": round(float(total_toks) / dt_s, 1), "training_shards_read": int(len(spy.violations)),
    }


__all__ = [
    "WAVE125_CUDA_B1POLY_VAC_SCALE",
    "WAVE125_CUDA_DEFAULT_WY_CHUNK",
    "Wave125CudaBlock",
    "Wave125CudaModelConfig",
    "Wave125CudaQuantumGPT",
    "evaluate_wave125_official_10m_p4_carry",
    "load_wave125_cuda_checkpoint",
    "real_contractive_compact_wy_chunked_torch",
]
