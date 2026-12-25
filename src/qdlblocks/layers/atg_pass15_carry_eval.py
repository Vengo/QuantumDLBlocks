r"""Speedrun Pass 15 Official `10.49M` `carry_kv` Certification & `2×128` vs `1×256` Exact Parity Verifier.

When to Use This Building Block:
- Post-training `8×H100`-ready Official `10.49M` `carry_kv` certification (`0` training cost) for
  `SR-12a`, `SR-15a`, and `SR-15b` (`AtgRealHilbertGPT` with `AtgEngramL2FourOrderSparseTable` or
  `AtgEngram3DepthFullProjSparseTable`, `Canon-ABCDE`, `G1`, `4H CPLM + Walsh-128 [m1..m4]`, and
  optional Bounded Rational Born Sharpness `γ(h)`).
- Carries ALL cross-position states cleanly across chunk boundaries with exact `<BOS>` document reset:
  1. Running `doc_id` & continuous `float64` Half-RoPE `pos_offset`.
  2. Read-in `smear_gate` 1-token raw activation carry.
  3. 4-order sparse Engram 3-token `(prev_tok3, prev_doc3)` carry.
  4. All `AtgCausalCanon4` 3-token activation carry buffers (`Canon-E0/E2/E7`, `L0..L7` `A/Bq/Bk/Bv/C/D`, `Cq/Ck`).
  5. Per-layer `L0..L7` KV caches (`W - 1 = 255` local, `512` global) + global `half_key_shift` 1-token carry.
  6. `4H CPLM + Walsh-128 [m1..m4]` 3-token key-shift carry + `512`-token sliding `(K_copy, tokens, doc_ids)` cache.
- Reports overall `carry_kv` `CE / PPL / Top-1` alongside exact `p0..255` and `p256..2047` boundary splits,
  and provides `verify_carry_kv_2x128_vs_1x256_parity` (`< 2e-5` parity gate in pre-flight).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from qdlblocks.benchmarks.qubit_ensemble_eval import _open_token_source
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.benchmarks.wave112_cuda_p4_carry import (
    W112_P4_GLOBAL_KV_CARRY_LEN,
    compute_half_rope_f64_torch,
)
from scripts.eval_wave110_cuda import W110_CUDA_EVAL_PPL_CAP, CudaEvalConfig
from qdlblocks.layers.atg_pass2_modules import SR2_COPY_VAC_EPS, SR2_COPY_VAC_SCALE
from qdlblocks.layers.atg_pass3_modules import (
    SR3_FLAT_EVAL_T_CHUNK,
    _causal_half_shift,
    _flat_vocab_probs_chunk,
)
from qdlblocks.layers.atg_pass6_walsh_cplm import (
    AtgWalsh4HCplmCopyHead,
    _safe_idx_bounds,
    compute_walsh_token_purity_torch,
)
from qdlblocks.layers.atg_pass7_modules import AtgRealGQAProj
from qdlblocks.layers.atg_pass9_modules import (
    SR9_ENGRAM_INJECT_AFTER_LAYER,
    AtgEngramL2FourOrderSparseTable,
    compute_engram4_bos_isolated_sign_hashes,
)
from qdlblocks.layers.atg_pass15_modules import (
    AtgEngram3DepthFullProjSparseTable,
    causal_canon4_with_carry,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    apply_su2_cayley_mirror_skip_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    psi0_highway_torch,
    rational_sigmoid_01_torch,
    resolve_w110_window_schedule,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR15_CARRY_ATTN_Q_TILE: int = 256
SR15_CARRY_BOUNDARY_SPLIT: int = 256
SR15_CARRY_GLOBAL_LEN: int = W112_P4_GLOBAL_KV_CARRY_LEN
SR15_CARRY_PROGRESS_EVERY: int = 256


@dataclass
class AtgCarryKVState:
    """Mutable cross-chunk carry state for exact `carry_kv` evaluation on `AtgRealHilbertGPT`."""

    batch_size: int
    global_carry_len: int = SR15_CARRY_GLOBAL_LEN
    rope_offset: int = 0
    last_doc_id: Tensor | None = None
    prev_tok3: Tensor | None = None
    prev_doc3: Tensor | None = None
    smear_prev1: tuple[Tensor, Tensor] | None = None
    canon_buf: dict[str, tuple[Tensor, Tensor]] = field(default_factory=dict)
    kv_cache: dict[int, tuple[Tensor, Tensor, Tensor]] = field(default_factory=dict)
    global_k_unshifted1: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict)
    copy_kn_prev3: tuple[Tensor, Tensor] | None = None
    copy_ctx_cache: tuple[Tensor, Tensor, Tensor] | None = None


def _update_tail3(prev: Tensor | None, cur: Tensor, pad_val: int) -> Tensor:
    cat = cur if prev is None else torch.cat((prev, cur), dim=1)
    if cat.size(1) >= 3:
        return cat[:, -3:].contiguous()
    pad = cat.new_full((cat.size(0), 3 - cat.size(1)), pad_val)
    return torch.cat((pad, cat), dim=1).contiguous()


def _readin_forward_carry(model: Any, idx: Tensor, doc_ids: Tensor, carry: AtgCarryKVState) -> Tensor:
    fr = model.read_in.fat_readin
    dt = fr.lift_proj.weight_re.dtype
    n_ph = fr.phase_table.phase_fp32.size(-1)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = fr.phase_table.phase_fp32[idx]
    cs = torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt)
    x_raw = fr.lift_proj(cs)
    smear_ch = min(16, 2 * int(model.cfg.d_c))
    if carry.smear_prev1 is not None:
        p_x, p_d = carry.smear_prev1
        x_ext = torch.cat((p_x.to(dtype=dt, device=idx.device), x_raw), dim=1)
        d_ext = torch.cat((p_d.to(dtype=doc_ids.dtype, device=idx.device), doc_ids), dim=1)
        g_raw = fr.smear_gate(x_ext[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
        g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
        g_rat = g_rat * (d_ext[:, 1:] == d_ext[:, :-1]).unsqueeze(-1).float()
        x_out = x_raw + g_rat.to(dt) * x_ext[:, :-1]
    elif idx.size(1) > 1:
        g_raw = fr.smear_gate(x_raw[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
        g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
        g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
        x_out = torch.cat((x_raw[:, :1], x_raw[:, 1:] + g_rat.to(dt) * x_raw[:, :-1]), dim=1)
    else:
        x_out = x_raw
    carry.smear_prev1 = (x_raw[:, -1:].contiguous(), doc_ids[:, -1:].contiguous())
    return complex_rms_norm_torch(x_out)


def _run_canon_opt(mod: Any, key: str, h: Tensor, doc_ids: Tensor, carry: AtgCarryKVState) -> Tensor:
    if mod is None:
        return h
    y, nxt = causal_canon4_with_carry(mod, h, doc_ids, carry.canon_buf.get(key))
    carry.canon_buf[key] = nxt
    return y


def _real_born_attn_cached(
    q_r: Tensor,
    k_all: Tensor,
    v_all: Tensor,
    doc_q: Tensor,
    doc_all: Tensor,
    params_t: tuple[int, Tensor, Tensor],
) -> Tensor:
    """Exact tiled `B1-poly` causal Born attention over carried `[K_cache, K_cur]` (`6` args <= 8)."""
    win_l, vac_floor, gamma_h = params_t
    _, _, seq_q, _ = q_r.shape
    l_all = int(k_all.size(2))
    l_prev = l_all - seq_q
    k_pos = torch.arange(l_all, device=q_r.device, dtype=torch.int32).view(1, 1, 1, l_all)
    outs: list[Tensor] = []
    vf = vac_floor.float().view(1, -1, 1, 1)
    gh = gamma_h.float().view(1, -1, 1, 1)

    for q0 in range(0, seq_q, SR15_CARRY_ATTN_Q_TILE):
        q1 = min(seq_q, q0 + SR15_CARRY_ATTN_Q_TILE)
        qt = q_r[:, :, q0:q1, :]
        q_pos = torch.arange(l_prev + q0, l_prev + q1, device=q_r.device, dtype=torch.int32).view(1, 1, q1 - q0, 1)
        valid = (k_pos <= q_pos) & (doc_q[:, None, q0:q1, None] == doc_all[:, None, None, :])
        if win_l > 0:
            valid = valid & ((q_pos - k_pos) < int(win_l))
        r = torch.matmul(qt, k_all.transpose(-1, -2)).float()
        u_aa = 0.5 * r * (1.0 + r)
        s = u_aa * u_aa
        s2 = s * s
        w = s2 + gh * (s2 * s2)
        w_m = torch.where(valid, w, w.new_zeros(()))
        z = torch.maximum(w_m.sum(dim=-1, keepdim=True) + vf, w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
        outs.append(torch.matmul((w_m / z).to(v_all.dtype), v_all))
    return torch.cat(outs, dim=2)


def _run_block_carry(
    blk: Any,
    l_idx: int,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
    meta: tuple[int, float],
    carry: AtgCarryKVState,
) -> Tensor:
    """Run one `AtgRealHilbertBlock` with exact `Canon-ABCDE`, `G1`, `global half-key shift`, & KV cache carry (`7` args <= 8)."""
    from qdlblocks.kernels.atg_real_born_triton import ATG_REAL_BORN_EPS
    from qdlblocks.models.atg_real_hilbert_gpt import _apply_real_half_key_shift_torch, _real_head_unit_norm_torch

    cos_4d, sin_4d, doc_ids, ve_r = aux
    win_l, resid_scale = meta
    bsz, seq_t, _ = x_ri.shape
    n_h, d_rh, d_ch, dt = blk.n_heads, blk.d_real_h, blk.d_c_h, x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _run_canon_opt(blk.canon_a, f"L{l_idx}_a", complex_rms_norm_torch(x), doc_ids, carry)

    if isinstance(blk.qkv_proj, AtgRealGQAProj):
        q_f, k_f, v_f = blk.qkv_proj.project_raw(h)
        q = _run_canon_opt(blk.canon_bq, f"L{l_idx}_bq", q_f, doc_ids, carry).reshape(bsz, seq_t, n_h, d_rh)
        k = _run_canon_opt(blk.canon_bk, f"L{l_idx}_bk", k_f, doc_ids, carry).reshape(bsz, seq_t, blk.qkv_proj.n_kv_heads, d_rh).repeat_interleave(blk.qkv_proj.g_rep, dim=2)
        v = _run_canon_opt(blk.canon_bv, f"L{l_idx}_bv", v_f, doc_ids, carry).reshape(bsz, seq_t, blk.qkv_proj.n_kv_heads, d_rh).repeat_interleave(blk.qkv_proj.g_rep, dim=2)
    else:
        q_f, k_f, v_f = blk.qkv_proj(h).split(blk.d_attn, dim=-1)
        q = _run_canon_opt(blk.canon_bq, f"L{l_idx}_bq", q_f, doc_ids, carry).reshape(bsz, seq_t, n_h, d_rh)
        k = _run_canon_opt(blk.canon_bk, f"L{l_idx}_bk", k_f, doc_ids, carry).reshape(bsz, seq_t, n_h, d_rh)
        v = _run_canon_opt(blk.canon_bv, f"L{l_idx}_bv", v_f, doc_ids, carry).reshape(bsz, seq_t, n_h, d_rh)

    if ve_r is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
        vg_w = (blk.ve_gate.weight.float() * blk._gate_scale(blk.ve_gate.weight)).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        v = blk.sa_lambdas[0].to(dt) * v + blk.sa_lambdas[1].to(dt) * (ve_r.reshape(bsz, seq_t, n_h, d_rh) * vg)

    q_h, k_h, v_r = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2).contiguous()
    q_re, q_im = complex_head_unit_norm_torch(q_h[..., :d_ch], q_h[..., d_ch:])
    k_re, k_im = complex_head_unit_norm_torch(k_h[..., :d_ch], k_h[..., d_ch:])
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    q_r = torch.cat((q_re, q_im), dim=-1).contiguous()
    k_unsh = torch.cat((k_re, k_im), dim=-1).contiguous()

    if win_l == 0:
        prev_ku = carry.global_k_unshifted1.get(l_idx)
        if prev_ku is not None:
            k_ext = torch.cat((prev_ku[0], k_unsh), dim=2)
            d_ext = torch.cat((prev_ku[1], doc_ids), dim=1)
            k_r = _apply_real_half_key_shift_torch(k_ext, d_ext)[:, :, 1:].contiguous()
        else:
            k_r = _apply_real_half_key_shift_torch(k_unsh, doc_ids) if seq_t > 1 else k_unsh
        carry.global_k_unshifted1[l_idx] = (k_unsh[:, :, -1:].contiguous(), doc_ids[:, -1:].contiguous())
    else:
        k_r = k_unsh

    prev_kv = carry.kv_cache.get(l_idx)
    if prev_kv is not None:
        k_all = torch.cat((prev_kv[0], k_r), dim=2)
        v_all = torch.cat((prev_kv[1], v_r), dim=2)
        d_all = torch.cat((prev_kv[2], doc_ids), dim=1)
    else:
        k_all, v_all, d_all = k_r, v_r, doc_ids
    keep_len = max(0, int(win_l) - 1) if win_l > 0 else int(carry.global_carry_len)
    if keep_len > 0:
        carry.kv_cache[l_idx] = (
            k_all[:, :, -keep_len:].contiguous(),
            v_all[:, :, -keep_len:].contiguous(),
            d_all[:, -keep_len:].contiguous(),
        )

    vr = blk.vac_raw.float()
    vac_floor = ATG_REAL_BORN_EPS + blk.vac_scale * (vr * vr / (1.0 + vr * vr))
    gamma_h = blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()
    o_r = _real_born_attn_cached(q_r, k_all, v_all, doc_ids, d_all, (win_l, vac_floor, gamma_h))
    vn_r = _real_head_unit_norm_torch(v_r)
    ov = (o_r.float() * vn_r.float()).sum(dim=-1, keepdim=True)
    xsa_r = blk.xsa_raw.float()
    xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
    o_h = (o_r.float() - xsa_a * (ov * vn_r.float())).to(dt)

    ag_w = (blk.attn_gate.weight.float() * blk._gate_scale(blk.attn_gate.weight)).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    o_flat = (o_h.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_attn)
    if blk.g1_attn_gate is not None:
        o_flat = blk.g1_attn_gate(o_flat, h)
    x = x + float(resid_scale) * blk.out_proj(o_flat.to(blk.out_proj.weight.dtype))

    h_mlp = _run_canon_opt(blk.canon_c, f"L{l_idx}_c", complex_rms_norm_torch(x), doc_ids, carry)
    h_up = torch.nn.functional.linear(h_mlp, blk.mlp.stiefel_up.to(dt)) * float(blk.mlp.frame_scale)
    h_up = _run_canon_opt(blk.mlp.canon_d, f"L{l_idx}_d", h_up, doc_ids, carry)
    from qdlblocks.layers.wave110_cuda_primitives import quad_kerr_torch

    h_act = quad_kerr_torch(h_up, blk.mlp.kerr_thresh, dt)
    return x + float(resid_scale) * torch.nn.functional.linear(h_act, blk.mlp.w_down.to(dt))


@torch.no_grad()
def forward_features_atg_carry_kv(
    model: Any,
    tokens: Tensor,
    carry: AtgCarryKVState,
) -> tuple[Tensor, Tensor]:
    """Run one chunk `(B, C)` through `AtgRealHilbertGPT` updating `carry` in-place with exact `<BOS>` reset."""
    cfg = model.cfg
    idx_l = (tokens.unsqueeze(0) if tokens.ndim == 1 else tokens).to(torch.long)
    bsz, seq_t = idx_l.shape
    base_doc = carry.last_doc_id if carry.last_doc_id is not None else idx_l.new_zeros((bsz, 1), dtype=torch.int32)
    doc_ids = base_doc + torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
    carry.last_doc_id = doc_ids[:, -1:].contiguous()

    x0 = _readin_forward_carry(model, idx_l, doc_ids, carry)
    sp = model.sparse_table
    raw_4: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
    if isinstance(sp, AtgEngram3DepthFullProjSparseTable):
        r_bi, r_tri, r_4g, r_sk = sp.gather_four_orders_with_prefix(idx_l, doc_ids, carry.prev_tok3, carry.prev_doc3)
        sp_x0, nxt_e0 = sp.build_x0_engram3d(r_bi, x0, doc_ids, carry_e0=carry.canon_buf.get("engram_e0"), return_carry=True)
        carry.canon_buf["engram_e0"] = nxt_e0
        x0 = complex_rms_norm_torch(x0 + sp_x0)
        raw_4 = (r_bi, r_tri, r_4g, r_sk)
    elif isinstance(sp, AtgEngramL2FourOrderSparseTable):
        tbls = sp._ensure_tables(idx_l.device)
        if carry.prev_tok3 is not None and carry.prev_doc3 is not None:
            p_len = int(carry.prev_tok3.size(1))
            ixs_s = compute_engram4_bos_isolated_sign_hashes(
                torch.cat((carry.prev_tok3, idx_l), dim=1), torch.cat((carry.prev_doc3, doc_ids), dim=1), sp.case_lut, sp.order_rows
            )
            ixs = (ixs_s[0][:, p_len:], ixs_s[2][:, p_len:], ixs_s[4][:, p_len:], ixs_s[6][:, p_len:])
            sgs = (ixs_s[1][:, p_len:], ixs_s[3][:, p_len:], ixs_s[5][:, p_len:], ixs_s[7][:, p_len:])
        else:
            ixs_s = compute_engram4_bos_isolated_sign_hashes(idx_l, doc_ids, sp.case_lut, sp.order_rows)
            ixs, sgs = (ixs_s[0], ixs_s[2], ixs_s[4], ixs_s[6]), (ixs_s[1], ixs_s[3], ixs_s[5], ixs_s[7])
        outs = [t.index_select(0, ix.reshape(-1)).view(bsz, seq_t, d_k) * sg.to(t.dtype).unsqueeze(-1) for t, ix, sg, d_k in zip(tbls, ixs, sgs, sp.dims)]
        r_bi, r_tri, r_4g, r_sk = outs[0], outs[1], outs[2], outs[3]
        sc_bi, sc_tri, _ = sp._compute_pair_scales(x0, sp.gate_proj_x0, sp.in_lambda_bi, sp.in_lambda_tri)
        lo = torch.cat((r_bi * sc_bi.to(r_bi.dtype), r_tri * sc_tri.to(r_tri.dtype)), dim=-1)
        lo = _run_canon_opt(sp.canon_e0, "engram_e0", lo, doc_ids, carry)
        x0 = complex_rms_norm_torch(x0 + torch.cat((lo, lo.new_zeros(lo.shape[:-1] + (sp.d_l2,))), dim=-1))
        raw_4 = (r_bi, r_tri, r_4g, r_sk)

    carry.prev_tok3 = _update_tail3(carry.prev_tok3, idx_l, 0)
    carry.prev_doc3 = _update_tail3(carry.prev_doc3, doc_ids, -999)

    ves = [model._ve_forward(model.ve_banks[str(i)], idx_l, use_ste=False) for i in range(len(model.ve_banks))]
    win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)
    d_ch = (int(cfg.d_attn) // int(cfg.n_heads)) // 2
    cos_4d, sin_4d = compute_half_rope_f64_torch(d_ch, seq_t, carry.rope_offset, float(cfg.rope_base), (idx_l.device, x0.dtype))
    carry.rope_offset += seq_t

    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
    inj_l = min(SR9_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2))

    for i in range(n_tot):
        if i >= n_half and enc_states:
            x = apply_su2_cayley_mirror_skip_torch(x, enc_states.pop(), model.su2_skip_t[i - n_half], model.su2_skip_p[i - n_half], cfg.n_heads)
        x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[i])
        ve_l = ves[i] if i < len(ves) else (ves[n_tot - 1 - i] if (n_tot - 1 - i) < len(ves) else None)
        x = _run_block_carry(model.blocks[str(i)], i, x, x0, (cos_4d, sin_4d, doc_ids, ve_l), (win_sched[i], float(cfg.resid_scale)), carry)
        if raw_4 is not None and i == inj_l:
            if isinstance(sp, AtgEngram3DepthFullProjSparseTable):
                x, nxt_e2 = sp.inject_l2_engram3d(x, raw_4[3], doc_ids, carry_e2=carry.canon_buf.get("engram_e2"), return_carry=True)
                carry.canon_buf["engram_e2"] = nxt_e2
            elif isinstance(sp, AtgEngramL2FourOrderSparseTable):
                h_ctx = complex_rms_norm_torch(x)
                sc_4g, sc_sk, _ = sp._compute_pair_scales(h_ctx, sp.gate_proj_l2, sp.in_lambda_4g, sp.in_lambda_skip)
                hi = torch.cat((raw_4[2] * sc_4g.to(raw_4[2].dtype), raw_4[3] * sc_sk.to(raw_4[3].dtype)), dim=-1)
                hi = _run_canon_opt(sp.canon_e, "engram_e2", hi, doc_ids, carry)
                sp_l2 = torch.cat((hi.new_zeros(hi.shape[:-1] + (sp.d_x0,)), hi), dim=-1)
                from qdlblocks.layers.atg_pass9_modules import apply_rms_invariant_l2_fusion

                x = apply_rms_invariant_l2_fusion(x, sp_l2) if sp.rms_invariant_l2 else (x + sp_l2)
        if i < n_half:
            enc_states.append(x)

    if raw_4 is not None and isinstance(sp, AtgEngram3DepthFullProjSparseTable):
        x, nxt_e7 = sp.inject_l7_engram3d(x, raw_4[1], raw_4[2], doc_ids, carry_e7=carry.canon_buf.get("engram_e7"), return_carry=True)
        carry.canon_buf["engram_e7"] = nxt_e7
    return complex_rms_norm_torch(x), doc_ids


def _compute_walsh_alpha_carry(
    tok_all: Tensor,
    doc_all: Tensor,
    seq_q: int,
    valid_mask: Tensor,
    copy_head: AtgWalsh4HCplmCopyHead,
) -> Tensor:
    """Exact carried `Walsh-128` (`m1..m3` or `m1..m4`) attention weights `(B, C, L_all)` across chunk boundaries."""
    bsz, l_all = tok_all.shape
    l_prev = l_all - seq_q
    wh_book = copy_head.walsh_codebook
    v_pad = int(wh_book.size(0))
    tok_l = _safe_idx_bounds(tok_all, v_pad)
    use_m4 = int(copy_head.walsh_a_raw.numel()) >= 4
    pad_n = 3 if use_m4 else 2

    q_ext = torch.cat((tok_l.new_zeros((bsz, pad_n)), tok_l), dim=1)
    qd_ext = torch.cat((doc_all.new_full((bsz, pad_n), -999), doc_all), dim=1)
    if l_all > 1:
        k_p1 = torch.cat((tok_l.new_zeros((bsz, 1)), tok_l[:, :-1]), dim=1)
        k_ok = torch.cat((doc_all.new_zeros((bsz, 1), dtype=torch.bool), (doc_all[:, 1:] == doc_all[:, :-1]) & (doc_all[:, 1:] >= 0)), dim=1)
    else:
        k_p1 = tok_l.new_zeros((bsz, l_all))
        k_ok = doc_all.new_zeros((bsz, l_all), dtype=torch.bool)
    kp1_ext = torch.cat((tok_l.new_zeros((bsz, pad_n)), k_p1), dim=1)
    kok_ext = torch.cat((doc_all.new_zeros((bsz, pad_n), dtype=torch.bool), k_ok), dim=1)

    q_slice = q_ext[:, l_prev:]  # length (seq_q + pad_n)
    qd_slice = qd_ext[:, l_prev:]
    q_wh = wh_book.index_select(0, q_slice.reshape(-1)).view(bsz, seq_q + pad_n, -1)
    k_wh = wh_book.index_select(0, kp1_ext.reshape(-1)).view(bsz, l_all + pad_n, -1)
    r_ext = torch.bmm(q_wh, k_wh.transpose(1, 2)).float()
    u_aa = 0.5 * r_ext * (1.0 + r_ext)
    s_ext = torch.where(kok_ext.unsqueeze(1), u_aa * u_aa, u_aa.new_zeros(()))

    s_wh = s_ext[:, pad_n:, pad_n:]
    q_same_1 = (qd_slice[:, pad_n:] == qd_slice[:, pad_n - 1 : -1]) & (qd_slice[:, pad_n:] >= 0)
    s_m2 = s_wh * torch.where(q_same_1.unsqueeze(-1), s_ext[:, pad_n - 1 : -1, pad_n - 1 : -1], s_wh.new_zeros(()))
    q_same_2 = q_same_1 & (qd_slice[:, pad_n:] == qd_slice[:, pad_n - 2 : -2])
    s_m3 = s_m2 * torch.where(q_same_2.unsqueeze(-1), s_ext[:, pad_n - 2 : -2, pad_n - 2 : -2], s_wh.new_zeros(()))
    a_sq = copy_head.walsh_a_raw.float() * copy_head.walsh_a_raw.float()
    w_wh = a_sq[0] * (s_wh * s_wh) + a_sq[1] * (s_m2 * s_m2) + a_sq[2] * (s_m3 * s_m3)
    if use_m4:
        q_same_3 = q_same_2 & (qd_slice[:, pad_n:] == qd_slice[:, :-3])
        s_m4 = s_m3 * torch.where(q_same_3.unsqueeze(-1), s_ext[:, :-3, :-3], s_wh.new_zeros(()))
        w_wh = w_wh + a_sq[3] * (s_m4 * s_m4)

    w_m = torch.where(valid_mask, w_wh, w_wh.new_zeros(()))
    vr = copy_head.walsh_vac_raw.float()
    eps_wh = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    denom = torch.maximum(w_m.sum(dim=-1, keepdim=True) + eps_wh, w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    return w_m / denom


@torch.no_grad()
def eval_chunk_blended_carry_kv(
    model: Any,
    xc_norm: Tensor,
    tokens: Tensor,
    targets: Tensor,
    doc_ids: Tensor,
    carry: AtgCarryKVState,
    precomputed_ro: dict[str, Tensor] | None = None,
) -> dict[str, Any]:
    """Exact `50,257`-way blended chunk eval with carried `4H CPLM + Walsh-128 [m1..m4]` + `p0..255` / `p256..2047` splits (`7` args <= 8)."""
    ro = model.readout
    ch = model.copy_head
    bsz, seq_t, d_ri = xc_norm.shape
    v_val = int(ro.valid_vocab)
    z_flat = xc_norm.reshape(-1, d_ri)
    s_row, d_row, gamma_c, povm_live = ro._compute_ctrl_and_scalars(z_flat)
    g_sh_all = ro.compute_gamma_sharp(z_flat) if getattr(ro, "sharpness_proj", None) is not None else None
    if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
        w_t, povm_w = precomputed_ro["w_cs_t"].to(dtype=z_flat.dtype), precomputed_ro["povm_w"]
    else:
        w_t, povm_w = ro._row_norm(ro.w_vocab[:v_val], z_flat.dtype).t().contiguous(), povm_live

    # 1. Carried 4H CPLM Q/K (with optional SR-15b Canon-Cq/Ck) & shifts (0,1,2,3)
    dt = xc_norm.dtype
    x_in = xc_norm.to(ch.q_copy_proj.dtype).reshape(bsz * seq_t, d_ri)
    q_proj = torch.mm(x_in, ch.q_copy_proj.reshape(4 * ch.d_copy, d_ri).t()).view(bsz, seq_t, 4 * ch.d_copy)
    k_proj = torch.mm(x_in, ch.k_copy_proj.reshape(4 * ch.d_copy, d_ri).t()).view(bsz, seq_t, 4 * ch.d_copy)
    q_proj = _run_canon_opt(getattr(ch, "canon_cq", None), "copy_cq", q_proj, doc_ids, carry)
    k_proj = _run_canon_opt(getattr(ch, "canon_ck", None), "copy_ck", k_proj, doc_ids, carry)
    q_raw = q_proj.float().view(bsz, seq_t, 4, ch.d_copy).permute(0, 2, 1, 3)
    k_raw = k_proj.float().view(bsz, seq_t, 4, ch.d_copy).permute(0, 2, 1, 3)
    q_c = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt).contiguous()
    k_n = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)

    if carry.copy_kn_prev3 is not None:
        kn_ext = torch.cat((carry.copy_kn_prev3[0], k_n), dim=2)
        d_ext = torch.cat((carry.copy_kn_prev3[1], doc_ids), dim=1)
        p_kn = int(carry.copy_kn_prev3[0].size(2))
        k_c = torch.stack([_causal_half_shift(kn_ext[:, hi], d_ext, shift=sh)[:, p_kn:] for hi, sh in enumerate(ch.head_shifts)], dim=1).contiguous()
    else:
        kn_ext, d_ext = k_n, doc_ids
        k_c = torch.stack([_causal_half_shift(k_n[:, hi], doc_ids, shift=sh) for hi, sh in enumerate(ch.head_shifts)], dim=1).contiguous()
    n_k3 = min(3, int(kn_ext.size(2)))
    if n_k3 < 3:
        pk = kn_ext.new_zeros((bsz, 4, 3 - n_k3, ch.d_copy))
        pd = d_ext.new_full((bsz, 3 - n_k3), -999)
        carry.copy_kn_prev3 = (torch.cat((pk, kn_ext[:, :, -n_k3:]), dim=2), torch.cat((pd, d_ext[:, -n_k3:]), dim=1))
    else:
        carry.copy_kn_prev3 = (kn_ext[:, :, -3:].contiguous(), d_ext[:, -3:].contiguous())

    # 2. Concatenate carried (K_copy, tok, doc) context
    if carry.copy_ctx_cache is not None:
        k_all = torch.cat((carry.copy_ctx_cache[0], k_c), dim=2)
        tok_all = torch.cat((carry.copy_ctx_cache[1], tokens), dim=1)
        doc_all = torch.cat((carry.copy_ctx_cache[2], doc_ids), dim=1)
    else:
        k_all, tok_all, doc_all = k_c, tokens, doc_ids
    keep_c = int(carry.global_carry_len)
    if keep_c > 0:
        carry.copy_ctx_cache = (k_all[:, :, -keep_c:].contiguous(), tok_all[:, -keep_c:].contiguous(), doc_all[:, -keep_c:].contiguous())

    l_all = int(tok_all.size(1))
    l_prev = l_all - seq_t
    q_pos = torch.arange(l_prev, l_all, device=q_c.device).unsqueeze(1)
    k_pos = torch.arange(l_all, device=q_c.device).unsqueeze(0)
    valid_cp = (k_pos < q_pos).unsqueeze(0) & (doc_ids[:, :, None] == doc_all[:, None, :])

    x_g = xc_norm.to(ch.copy_gate_proj.weight.dtype)
    g_tot = rational_sigmoid_01_torch(ch.copy_gate_proj(x_g).float().squeeze(-1) + ch.copy_gate_bias.float())
    from qdlblocks.layers.atg_pass6_walsh_cplm import SR6_SIMPLEX_EPS

    u_h = rational_sigmoid_01_torch(ch.copy_split_proj(x_g).float() + ch.copy_split_bias.float().view(1, 1, -1)) + SR6_SIMPLEX_EPS
    w_simplex = u_h / u_h.sum(dim=-1, keepdim=True)
    vr = ch.copy_vac_raw.float()
    eps_c = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    gam_c = ch.copy_gamma_raw.float() * ch.copy_gamma_raw.float()

    qf = q_c.reshape(bsz * 4, seq_t, ch.d_copy)
    kf = k_all.reshape(bsz * 4, l_all, ch.d_copy)
    r_cp = torch.bmm(qf, kf.transpose(1, 2)).float().view(bsz, 4, seq_t, l_all)
    u_aa = 0.5 * r_cp * (1.0 + r_cp)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_c.view(1, 4, 1, 1) * (s2 * s2)
    w_m = torch.where(valid_cp.unsqueeze(1), w, w.new_zeros(()))
    al_h = w_m / torch.maximum(w_m.sum(dim=-1, keepdim=True) + eps_c.view(1, 4, 1, 1), w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    al_wh = _compute_walsh_alpha_carry(tok_all, doc_all, seq_t, valid_cp, ch)
    alpha_all = torch.cat((al_h, al_wh.unsqueeze(1)), dim=1)
    alpha_bar = (w_simplex.permute(0, 2, 1).unsqueeze(-1) * alpha_all).sum(dim=1)  # (B, C, L_all)
    g_eff, _, _ = compute_walsh_token_purity_torch(alpha_bar, tok_all, ch.walsh_codebook, g_tot, ch.purity_c_raw)
    alpha_mix = g_eff.unsqueeze(-1) * alpha_bar

    s_3d, d_3d = s_row.view(bsz, seq_t), d_row.view(bsz, seq_t)
    gsh_3d = g_sh_all.view(bsz, seq_t) if g_sh_all is not None else None
    nll_per_tok = torch.empty((bsz, seq_t), device=xc_norm.device, dtype=torch.float32)
    hits_per_tok = torch.empty((bsz, seq_t), device=xc_norm.device, dtype=torch.bool)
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
        tok_ctx = tok_all.unsqueeze(1).expand(bsz, tc, l_all).reshape(bsz * tc, l_all)
        probs_mix.scatter_add_(1, tok_ctx, alpha_mix[:, t0:t1, :].reshape(bsz * tc, l_all))
        yc = targets[:, t0:t1].reshape(bsz * tc).to(torch.long)
        vc = (yc >= 0) & (yc < v_val)
        ys = torch.where(vc, yc, yc.new_zeros(()))
        row_i = torch.arange(bsz * tc, device=zc.device)
        pm_t = torch.maximum(probs_mix[row_i, ys], probs_mix.new_full((), fl))
        nll_per_tok[:, t0:t1] = torch.where(vc, -torch.log(pm_t), pm_t.new_zeros(())).view(bsz, tc)
        hits_per_tok[:, t0:t1] = ((probs_mix.argmax(dim=-1) == yc) & vc).view(bsz, tc)

    valid_2d = (targets >= 0) & (targets < v_val)
    split_k = min(seq_t, SR15_CARRY_BOUNDARY_SPLIT)
    return {
        "nll_per_tok": nll_per_tok,
        "nll_sum": float((nll_per_tok * valid_2d.float()).sum().item()),
        "hits": int(hits_per_tok.sum().item()),
        "n_valid": int(valid_2d.sum().item()),
        "nll_p0_255": float((nll_per_tok[:, :split_k] * valid_2d[:, :split_k].float()).sum().item()),
        "tok_p0_255": int(valid_2d[:, :split_k].sum().item()),
        "nll_p256_end": float((nll_per_tok[:, split_k:] * valid_2d[:, split_k:].float()).sum().item()),
        "tok_p256_end": int(valid_2d[:, split_k:].sum().item()),
    }


@torch.no_grad()
def evaluate_official_10m_atg_carry_kv(
    model: Any,
    precomputed_ro: dict[str, Tensor],
    eval_cfg: CudaEvalConfig,
    global_carry_len: int = SR15_CARRY_GLOBAL_LEN,
) -> dict[str, Any]:
    """Evaluate exact Official `10,485,760` FineWeb Shard-0 tokens with full `carry_kv` + `p0..255` / `p256..2047` splits."""
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    seq_len = int(eval_cfg.seq_len)
    b_streams = max(1, int(eval_cfg.batch_size))
    max_tok = int(eval_cfg.max_eval_tokens)
    was_train = model.training
    was_comp = bool(getattr(model, "_compiled_blocks", {}))
    model.eval()
    if was_comp:
        model.disable_compiled_blocks()

    try:
        with _TrainingShardReadSpy() as spy:
            opened = _open_token_source(eval_cfg.val_path)
            total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
            n_tok_avail = min(total_tokens - 1, max_tok)
            n_chunks = n_tok_avail // (b_streams * seq_len)
            stream_len = n_chunks * seq_len
            n_eval_tok = b_streams * stream_len
            tokens_1d = np.asarray(opened[: n_eval_tok + 1], dtype=np.int64)
            carry = AtgCarryKVState(batch_size=b_streams, global_carry_len=int(global_carry_len))

            t0 = time.perf_counter()
            tot_nll, tot_hits, tot_tok = 0.0, 0, 0
            nll_p0, tok_p0, nll_p256, tok_p256 = 0.0, 0, 0.0, 0
            for ch in range(n_chunks):
                off = ch * seq_len
                xs_np = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_streams)], axis=0)
                ys_np = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_streams)], axis=0)
                xb = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
                yb = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
                h_ri, doc_ids = forward_features_atg_carry_kv(model, xb, carry)
                hf = h_ri.float()
                xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
                res = eval_chunk_blended_carry_kv(model, xc_norm, xb, yb, doc_ids, carry, precomputed_ro=precomputed_ro)
                tot_nll += float(res["nll_sum"])
                tot_hits += int(res["hits"])
                tot_tok += int(res["n_valid"])
                nll_p0 += float(res["nll_p0_255"])
                tok_p0 += int(res["tok_p0_255"])
                nll_p256 += float(res["nll_p256_end"])
                tok_p256 += int(res["tok_p256_end"])
                if (ch + 1) % SR15_CARRY_PROGRESS_EVERY == 0 or (ch + 1) == n_chunks:
                    el = max(1.0e-6, time.perf_counter() - t0)
                    print(
                        f"  [SR15 carry_kv] chunk {ch + 1}/{n_chunks} ({tot_tok / 1e6:.2f}M tok) | "
                        f"CE={tot_nll / max(1, tot_tok):.6f} (p0..255={nll_p0 / max(1, tok_p0):.5f}, "
                        f"p256..2047={nll_p256 / max(1, tok_p256):.5f}) | {tot_tok / el:.0f} tok/s",
                        flush=True,
                    )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall_s = max(1.0e-6, time.perf_counter() - t0)
    finally:
        if was_comp:
            model.enable_compiled_blocks(dynamic=False)
        model.train(was_train)

    ce = tot_nll / float(max(1, tot_tok))
    return {
        "eval_mode": "carry_kv",
        "global_carry_len": int(global_carry_len),
        "batch_streams": int(b_streams),
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "ce_p0_255": round(nll_p0 / float(max(1, tok_p0)), 6),
        "ce_p256_2047": round(nll_p256 / float(max(1, tok_p256)), 6),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
        "training_shards_read": int(len(spy.violations)),
    }


@torch.no_grad()
def verify_carry_kv_2x128_vs_1x256_parity(model: Any, bos_token_id: int = 50256) -> dict[str, float]:
    """Prove `< 2e-5` exact equivalence between `2×128` `carry_kv` and `1×256` full-context forward (with nonzero probe weights & `<BOS>`)."""
    from qdlblocks.layers.atg_pass11_modules import AtgCausalCanon4

    dev = next(model.parameters()).device
    v_lim = min(1000, int(model.cfg.readout_cfg.vocab_size) - 2)
    gen = torch.Generator(device=dev).manual_seed(1501)
    xb = torch.randint(10, max(20, v_lim), (2, 256), device=dev, dtype=torch.long, generator=gen)
    yb = torch.randint(10, max(20, v_lim), (2, 256), device=dev, dtype=torch.long, generator=gen)
    # Place <BOS> in chunk 0 (pos 60) and chunk 1 (pos 170) to test both continuous carry AND mid-chunk doc reset!
    xb[:, 0] = int(bos_token_id)
    xb[:, 60] = int(bos_token_id)
    xb[:, 170] = int(bos_token_id)
    # Repeat a 5-token phrase across the chunk boundary (pos 110..114 -> pos 135..139) to exercise Walsh m1..m4 & CPLM!
    xb[:, 135:140] = xb[:, 110:115]
    yb[:, 134:139] = xb[:, 135:140]

    # Temporarily perturb zero-init Canon / smear / out_proj / sparse tables so NO component is trivially masked by 0!
    saved_canon: list[tuple[Any, Tensor]] = []
    saved_sp: list[tuple[Tensor, Tensor]] = []
    was_train = model.training
    was_comp = bool(getattr(model, "_compiled_blocks", {}))
    model.eval()
    if was_comp:
        model.disable_compiled_blocks()

    try:
        for _, m in model.named_modules():
            if isinstance(m, AtgCausalCanon4):
                saved_canon.append((m.weight, m.weight.detach().clone()))
                m.weight.copy_(torch.randn(m.weight.shape, device=dev, dtype=m.weight.dtype, generator=gen) * 0.15)
        for nm in ("read_in.fat_readin.smear_gate.weight", "blocks.0.out_proj.weight", "blocks.3.out_proj.weight", "blocks.7.out_proj.weight"):
            p = dict(model.named_parameters()).get(nm)
            if p is not None:
                saved_canon.append((p, p.detach().clone()))
                p.copy_(torch.randn(p.shape, device=dev, dtype=p.dtype, generator=gen) * 0.05)
        sp = getattr(model, "sparse_table", None)
        if sp is not None and hasattr(sp, "_ensure_tables"):
            tbls = sp._ensure_tables(dev)
            if all(float(t[:64].abs().max().item()) == 0.0 for t in tbls):
                for t in tbls:
                    saved_sp.append((t, t.new_empty((0,))))
                    t.normal_(0.0, 0.08, generator=gen)

        # Cast dense params & small buffers (< 2M elems) to fp32 (never expanding 9 GiB BF16 sparse tables!).
        orig_dtypes = {n: p.dtype for n, p in model.named_parameters()}
        orig_buf_dtypes = {n: b.dtype for n, b in model.named_buffers()}
        orig_triton = [bool(blk.use_triton_attn) for blk in model.blocks.values()]
        orig_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
        orig_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for p in model.parameters():
            if p.is_floating_point():
                p.data = p.data.float()
        for n, b in model.named_buffers():
            if b.is_floating_point() and b.numel() < 2_000_000 and ("table_" not in n):
                b.data = b.data.float()
        for blk in model.blocks.values():
            blk.use_triton_attn = False
        ro_f32 = model.prepare_eval_readout()

        # 1×256 reference via standard full-context path + standard copy_head evaluator
        h_ref, d_ref = model.forward_features(xb, eval_mode=True)
        hf_r = h_ref.float()
        xc_ref = hf_r * torch.rsqrt((hf_r * hf_r).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        c_full = AtgCarryKVState(batch_size=2, global_carry_len=512)
        nll_ref_res = eval_chunk_blended_carry_kv(model, xc_ref, xb, yb, d_ref, c_full, precomputed_ro=ro_f32)
        nll_ref = nll_ref_res["nll_per_tok"]
        std_res = model.copy_head.evaluate_flat_blended_batch(model.readout, xc_ref, xb, yb, d_ref, precomputed_ro=ro_f32, collect_ranks=False)
        std_vs_carry1x_diff = abs(float(std_res["nll_sum"]) - float(nll_ref_res["nll_sum"])) / float(max(1, int(std_res["n_valid"])))

        # 2×128 carried forward
        carry = AtgCarryKVState(batch_size=2, global_carry_len=512)
        xc_parts, nll_parts = [], []
        for s0 in (0, 128):
            x_c, y_c = xb[:, s0 : s0 + 128], yb[:, s0 : s0 + 128]
            h_c, d_c = forward_features_atg_carry_kv(model, x_c, carry)
            hf_c = h_c.float()
            xc_c = hf_c * torch.rsqrt((hf_c * hf_c).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
            r_c = eval_chunk_blended_carry_kv(model, xc_c, x_c, y_c, d_c, carry, precomputed_ro=ro_f32)
            xc_parts.append(xc_c)
            nll_parts.append(r_c["nll_per_tok"])

        xc_2x = torch.cat(xc_parts, dim=1)
        nll_2x = torch.cat(nll_parts, dim=1)
        max_xc_diff = float((xc_ref - xc_2x).abs().max().item())
        max_nll_diff = float((nll_ref - nll_2x).abs().max().item())
        mean_nll_diff = float((nll_ref - nll_2x).abs().mean().item())
        return {
            "carry_2x128_vs_1x256_xc_max_diff": max_xc_diff,
            "carry_2x128_vs_1x256_nll_max_diff": max_nll_diff,
            "carry_2x128_vs_1x256_nll_mean_diff": mean_nll_diff,
            "carry_1x256_vs_std_ce_diff": std_vs_carry1x_diff,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32_mm
        torch.backends.cudnn.allow_tf32 = orig_tf32_cudnn
        for blk, ut in zip(model.blocks.values(), orig_triton):
            blk.use_triton_attn = ut
        for n, p in model.named_parameters():
            if n in orig_dtypes and p.dtype != orig_dtypes[n]:
                p.data = p.data.to(orig_dtypes[n])
        for n, b in model.named_buffers():
            if n in orig_buf_dtypes and b.dtype != orig_buf_dtypes[n]:
                b.data = b.data.to(orig_buf_dtypes[n])
        for p, orig in saved_canon:
            p.copy_(orig.to(p.dtype))
        for t, _ in saved_sp:
            t.zero_()
        if was_comp:
            model.enable_compiled_blocks(dynamic=False)
        model.train(was_train)


__all__ = [
    "AtgCarryKVState",
    "SR15_CARRY_GLOBAL_LEN",
    "eval_chunk_blended_carry_kv",
    "evaluate_official_10m_atg_carry_kv",
    "forward_features_atg_carry_kv",
    "verify_carry_kv_2x128_vs_1x256_parity",
]
