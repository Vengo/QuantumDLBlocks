r"""Wave 139 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv` + Chunk-Position Split) & Full 6-Order Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier with Chunk-Position NLL Split (`make_wave139_tpu_eval_fns` +
  `evaluate_wave139_official_10m_tpu`)**:
  - Certifies RMS-invariant `Engram` fusion (`N1`), Gate-G4 Content-Context Bilinear Gating (`N2`), and
    3-Stage `6×128d` Engram (`N3`, `x0 + L1 + L4` using ONLY `prev_tok3` / `prev_doc3`) directly on TPU in BOTH
    `baseline` and `carry_kv`, reporting exact `ce_pos_0_255` vs `ce_pos_256_2047` alongside `ce`, `ppl`, `top1`.
- **5-Bucket Target-Rank CE + $R_{\text{PR}}$ + 6-Order Engram & Bilinear Similarity Autopsy (`run_wave139_full_autopsy`)**:
  - Reports 5-bucket Rank-CE, `Top5−Top1`, $R_{\text{PR}}$, `CPLM` hit savings, per-order `in_lambda`,
    `mean ± std(g)`, `mean ± std(sim)`, learned `sim_beta`, and `sp_rms` across all `4` or `6` orders.

Why It Was Built & Provenance (`Wave 139` / `EXPERIMENT_PLAN_158.md` / Rules 1–9):
- Composes frozen Wave 128–138 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from qdlblocks.benchmarks.qubit_ensemble_eval import _open_token_source
from qdlblocks.benchmarks.wave112_cuda_p4_carry import _TrainingShardReadSpy
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_HOMODYNE_FLOOR
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    _complex_rms_norm_jax,
    _jmm,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave125_b1poly_flagship import (
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
)
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_CARRY_KV_GLOBAL_CAP,
    Wave128JaxModelConfig,
    _b1poly_carry_attn_jax,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import WAVE130_TEMP_GRID, Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import WAVE131_COPY_PROB_FLOOR
from qdlblocks_jax.wave131_eval_and_autopsy import (
    WAVE131_5BUCKET_NAMES,
    _compute_flat_vocab_probs_chunk_jax,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
)
from qdlblocks_jax.wave134_eval_and_autopsy import (
    WAVE134_EVAL_CHUNK_TOKENS,
    _w134_autopsy_scan_chunk,
    _w134_carry_cplm_alpha_jax,
)
from qdlblocks_jax.wave139_engram_fusion_and_3stage import (
    Wave139EngramSpec,
    apply_wave139_stage_inject_jax,
    compute_wave139_order_sign_hashes_jax,
    compute_wave139_stage_gate_jax,
    forward_trunk_w139_jax,
    gather_wave139_sparse_features_jax,
    prepare_wave139_step_weights,
    probe_wave139_sparse_rms,
    resolve_wave139_engram_dims,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_158.md Section 2
# ==============================================================================
WAVE139_EVAL_CHUNK_TOKENS: int = WAVE134_EVAL_CHUNK_TOKENS
WAVE139_EARLY_CHUNK_POS_CUTOFF: int = 256
WAVE139_EVAL_PPL_CAP: float = 20.0
WAVE139_ORDER_NAMES_6: tuple[str, ...] = ("bi", "tri", "4g", "skip", "l4tri", "skip2")


def _blended_chunk_nll_top1_and_pos_jax(
    xc_3d: Any,
    yb_2d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    copy_bundle: tuple[Any, Any, Any] | None,
    meta: tuple[int, float, int],
) -> tuple[Any, Any, Any, Any]:
    """Compute exact blended `(nll_sum, top1_hits, early_nll_sum, early_toks)` (`pos < early_cutoff`, `6` args)."""
    v_valid, born_floor, early_cutoff = int(meta[0]), float(meta[1]), int(meta[2])
    bsz, seq_t, d_ri = xc_3d.shape
    v_pad = int(ro_h["w_eff"].shape[0])
    s_1d, d_1d = ctrl
    n_tok = bsz * seq_t
    ch = min(WAVE139_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE139_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch

    xc_c = xc_3d.reshape(n_ch, ch, d_ri)
    sc_c = s_1d.reshape(n_ch, ch)
    dc_c = d_1d.reshape(n_ch, ch)
    yc_c = yb_2d.reshape(n_ch, ch).astype(jnp.int32)
    pos_2d = jnp.broadcast_to(jnp.arange(seq_t, dtype=jnp.int32)[None, :], (bsz, seq_t))
    early_c = (pos_2d < early_cutoff).reshape(n_ch, ch)

    if copy_bundle is not None:
        g_2d, alpha_3d, tok_k_2d = copy_bundle
        seq_k = int(alpha_3d.shape[-1])
        gc_c = g_2d.reshape(n_ch, ch)
        al_c = alpha_3d.reshape(n_ch, ch, seq_k)
        tk_b = jnp.broadcast_to(tok_k_2d[:, None, :], (bsz, seq_t, seq_k)).reshape(n_ch, ch, seq_k)
    else:
        gc_c = jnp.zeros((n_ch, ch), dtype=jnp.float32)
        al_c = jnp.zeros((n_ch, ch, 1), dtype=jnp.float32)
        tk_b = jnp.zeros((n_ch, ch, 1), dtype=jnp.int32)

    rows_c = jnp.arange(ch, dtype=jnp.int32)

    def _body(acc: tuple[Any, Any, Any, Any], xs: tuple[Any, ...]) -> tuple[tuple[Any, Any, Any, Any], None]:
        zc, sc, dc, yc, ec, gc, alc, tkc = xs
        p_v = _compute_flat_vocab_probs_chunk_jax(zc, sc, dc, ro_h, v_valid, born_floor)
        if copy_bundle is not None:
            p_cp = jnp.zeros((ch, v_pad), dtype=jnp.float32).at[rows_c[:, None], jnp.clip(tkc, 0, v_valid - 1)].add(alc)
            p_mix = (1.0 - gc[:, None]) * p_v + gc[:, None] * p_cp
        else:
            p_mix = p_v
        valid = (yc >= 0) & (yc < v_valid)
        y_s = jnp.where(valid, yc, 0)
        py = jnp.maximum(p_mix[rows_c, y_s], WAVE131_COPY_PROB_FLOOR)
        tok_nll = jnp.where(valid, -jnp.log(py), 0.0)
        early_v = valid & ec
        nll_c = jnp.sum(tok_nll)
        early_nll_c = jnp.sum(jnp.where(early_v, tok_nll, 0.0))
        early_tok_c = jnp.sum(early_v.astype(jnp.int32))
        preds = jnp.argmax(jnp.where(jnp.arange(v_pad, dtype=jnp.int32)[None, :] < v_valid, p_mix, -1.0), axis=-1).astype(jnp.int32)
        hits_c = jnp.sum((valid & (preds == yc)).astype(jnp.int32))
        return (acc[0] + nll_c, acc[1] + hits_c, acc[2] + early_nll_c, acc[3] + early_tok_c), None

    init_a = (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32), jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32))
    (nll_s, hit_s, enll_s, etok_s), _ = jax.lax.scan(_body, init_a, (xc_c, sc_c, dc_c, yc_c, early_c, gc_c, al_c, tk_b))
    return nll_s, hit_s, enll_s, etok_s


def _w139_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: tuple[Any, ...],
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave139EngramSpec],
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Wave 139 continuous `carry_kv` step with `prev_tok3` `4`/`6`-order Engram, norm-invar, & bilinear gate (`8` args)."""
    cfg, calib_spec, engram_spec = cfg_specs
    v134 = engram_spec.to_w137_spec().to_w134_spec()
    case_lut, wh_book = aux_tables
    w125 = cfg.base.base
    w124 = w125.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real, d_rot = d_attn // n_h, d_attn // (2 * n_h)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(rc.vocab_size)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    ro_h = hoisted_w["readout"]
    sp_mode = str(engram_spec.sparse_mode)
    dims = resolve_wave139_engram_dims(d_ri, sp_mode)
    use_bi, norm_inv = bool(engram_spec.content_bilinear_gate), bool(engram_spec.norm_invar_fusion)

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    x_hash = case_lut[xb] if case_lut is not None else xb
    p_tok3_h = case_lut[carry["prev_tok3"]] if case_lut is not None else carry["prev_tok3"]
    hs_all = compute_wave139_order_sign_hashes_jax(x_hash, doc_ids, sp_rows, sp_mode, (p_tok3_h, carry["prev_doc3"]))
    sp_sum = gather_wave139_sparse_features_jax(sparse_table, hs_all)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0_base.dtype
    d0, d1, d2, d3 = int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3])
    s1_w, s2_w = d0 + d1, d2 + d3
    sc_x0, _, _, _ = compute_wave139_stage_gate_jax(x0_base, sp_sum[..., :s1_w], hoisted_w["sparse_gate"], (d0, d1), use_bi)
    sp_x0_lo = jnp.concatenate(
        (sc_x0[..., 0:1].astype(dt) * sp_sum[..., :d0].astype(dt),
         sc_x0[..., 1:2].astype(dt) * sp_sum[..., d0:s1_w].astype(dt)),
        axis=-1,
    )
    x0 = _complex_rms_norm_jax(x0_base + jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d_ri - s1_w,), dtype=dt)), axis=-1))

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], xb, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    pos = (rope_off + jnp.arange(seq_t, dtype=jnp.int32)).astype(jnp.float32)
    rot_dims = max(1, d_rot // 2)
    rot_f = 1.0 / (float(b109.rope_base) ** (jnp.arange(rot_dims, dtype=jnp.float32) / float(rot_dims)))
    inv_f = jnp.concatenate((rot_f, jnp.zeros((d_rot - rot_dims,), dtype=jnp.float32)), axis=0)
    ang = pos[:, None] * inv_f[None, :]
    cos_4d, sin_4d = jnp.cos(ang).astype(dt)[None, None, :, :], jnp.sin(ang).astype(dt)[None, None, :, :]

    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    inj_s2 = min(int(engram_spec.stage_layers[0]), max(0, n_tot - 2))
    inj_s3 = min(int(engram_spec.stage_layers[1]), max(0, n_tot - 2)) if int(engram_spec.stage_layers[1]) >= 0 else -1
    x, n_half, enc_states = x0, n_tot // 2, []
    new_kc, new_vc, new_dc = [], [], []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        blk_w = hoisted_w["blocks"][str(idx_l)]
        bl = blk_w["block_lambdas"].astype(dt)
        x = bl[0] * x + bl[1] * x0
        h = _complex_rms_norm_jax(x)
        gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

        if "q_proj_real" in blk_w and "kv_proj_real" in blk_w:
            n_kv = int(blk_w["kv_proj_real"].shape[1]) // d_real
            rep = n_h // n_kv
            q = _jmm(h, blk_w["q_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
            kv = _jmm(h, blk_w["kv_proj_real"].reshape(2 * n_kv * d_real, d_ri).T).astype(dt).reshape(bsz, seq_t, 2, n_kv, d_real)
            k_kv = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(kv[:, :, 0], 1, 2)), cos_4d, sin_4d)
            k = jnp.repeat(k_kv, rep, axis=1)
            v_t = jnp.repeat(kv[:, :, 1], rep, axis=2)
        else:
            qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
            q, k_raw, v_t = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k_raw, 1, 2)), cos_4d, sin_4d)

        if ve_l is not None and "ve_gate" in blk_w:
            vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
            v_t = blk_w["sa_lambdas"][0].astype(dt) * v_t + blk_w["sa_lambdas"][1].astype(dt) * (ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real) * vg)
        q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
        v = jnp.swapaxes(v_t, 1, 2)
        win_l = win_sched[idx_l]
        if win_l == 0 and seq_t > 1:
            k = _apply_real_half_key_shift_jax(k, doc_ids)
        k_all = jnp.concatenate((carry["k_cache"][idx_l], k), axis=2)
        v_all = jnp.concatenate((carry["v_cache"][idx_l], v), axis=2)
        d_all = jnp.concatenate((carry["d_cache"][idx_l], doc_ids), axis=1)
        vr_f = blk_w["vac_raw"].astype(jnp.float32)
        vac_f = WAVE103_NORM_EPS + float(w125.vac_scale) * (vr_f * vr_f / (1.0 + vr_f * vr_f))
        o = _b1poly_carry_attn_jax(q, k_all, v_all, doc_ids, d_all, (vac_f, blk_w["attn_gamma"], win_l, carry_lens[idx_l]))
        new_kc.append(k_all[:, :, -carry_lens[idx_l] :, :])
        new_vc.append(v_all[:, :, -carry_lens[idx_l] :, :])
        new_dc.append(d_all[:, -carry_lens[idx_l] :])
        vn = _real_unit_norm_jax(v)
        ov = jnp.sum(o.astype(jnp.float32) * vn.astype(jnp.float32), axis=-1, keepdims=True)
        xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
        xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
        o = (o.astype(jnp.float32) - xsa_a * ov * vn.astype(jnp.float32)).astype(dt)
        ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        x = x + float(b109.resid_scale) * _jmm((jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn), blk_w["out_proj_real"].T).astype(dt)

        mlp_w = blk_w["mlp"]
        z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mlp_w["stiefel_up_real"], "bf16")
        x = x + float(b109.resid_scale) * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt), mlp_w["w_down_real"], "bf16")
        if idx_l == inj_s2 and "engram_l2_gate" in hoisted_w:
            x, _, _, _ = apply_wave139_stage_inject_jax(
                x, sp_sum[..., s1_w : s1_w + s2_w], hoisted_w["engram_l2_gate"], (s1_w, d2, d3, d_ri), (norm_inv, use_bi)
            )
        if idx_l == inj_s3 and sp_mode == "engram6_x0_l1_l4" and "engram_l4_gate" in hoisted_w:
            d4, d5 = int(dims[4]), int(dims[5])
            x, _, _, _ = apply_wave139_stage_inject_jax(
                x, sp_sum[..., s1_w + s2_w :], hoisted_w["engram_l4_gate"], (s1_w + s2_w, d4, d5, d_ri), (norm_inv, use_bi)
            )
        if idx_l < n_half:
            enc_states.append(x)

    h_f = _complex_rms_norm_jax(x).astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)).astype(dt)
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), dt == jnp.float32)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, dt == jnp.float32))).reshape(-1)

    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    cp_bundle, (n_ck, n_ct, n_cd, n_chi), _ = _w134_carry_cplm_alpha_jax(
        xc_norm, xb, doc_ids, carry, hoisted_w["copy_head"], wh_book, v134
    )
    nll_c, hits_c, enll_c, etok_c = _blended_chunk_nll_top1_and_pos_jax(
        xc_norm, yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
    )
    next_carry = {
        "doc_offset": doc_ids[:, -1:], "prev_tok3": xb[:, -3:], "prev_doc3": doc_ids[:, -3:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd, "copy_prev_k_hi": n_chi,
    }
    return nll_c, hits_c, enll_c, etok_c, next_carry


def make_wave139_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    engram_spec: Wave139EngramSpec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` with `pos 0..255` vs `256..2047` split (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    v134 = engram_spec.to_w137_spec().to_w134_spec()
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    win_sched = resolve_wave109_window_schedule(int(b109.num_layers), b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    h_cp, d_cp = int(v134.cplm_num_heads), int(v134.d_copy)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if (bool(b109.bfloat16_weights) and HAS_JAX) else (jnp.float32 if HAS_JAX else None)
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    sp_mode = str(engram_spec.sparse_mode)

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any, Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_hash = lut_dev[xb] if lut_dev is not None else xb
        hs_all = compute_wave139_order_sign_hashes_jax(x_hash, doc_ids, sp_rows, sp_mode)
        sp_sum = gather_wave139_sparse_features_jax(sparse_table, hs_all)
        xc_norm, _, ctrl, _ = forward_trunk_w139_jax(hoisted_w, sp_sum, xb, cfg, engram_spec, True)
        q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_norm, doc_ids, hoisted_w["copy_head"], v134)
        _, g_eff, (al_bar, _, _, _) = compute_wave134_full_copy_probs_jax(
            (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
            (g_tot, w_simp, gam_h, eps_h), wh_dev, hoisted_w["copy_head"], v134,
        )
        return _blended_chunk_nll_top1_and_pos_jax(
            xc_norm, yb, hoisted_w["readout"], ctrl, (g_eff, al_bar, xb.astype(jnp.int32)), (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
        )

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w139_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, engram_spec))

    def _init_carry(bsz: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return {
            "doc_offset": jnp.zeros((bsz, 1), dtype=jnp.int32),
            "prev_tok3": jnp.zeros((bsz, 3), dtype=jnp.int32),
            "prev_doc3": jnp.full((bsz, 3), -1, dtype=jnp.int32),
            "k_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "v_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "d_cache": [jnp.full((bsz, cl), -1, dtype=jnp.int32) for cl in carry_lens],
            "copy_k_cache": jnp.zeros((bsz, h_cp, WAVE128_CARRY_KV_GLOBAL_CAP, d_cp), dtype=dt),
            "copy_tok_cache": jnp.zeros((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), dtype=jnp.int32),
            "copy_doc_cache": jnp.full((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), -1, dtype=jnp.int32),
            "copy_prev_k_hi": jnp.zeros((bsz, h_cp, 3, d_cp // 2), dtype=dt),
        }

    return _baseline_step, _carry_step, _init_carry


def evaluate_wave139_official_10m_tpu(
    eval_step_fn: Any,
    eval_state: tuple[dict[str, Any], Any, dict[str, Any] | None],
    val_path: Path,
    eval_dims: tuple[int, int, int],
    v_valid: int,
    carry_mode: str = "baseline",
    init_carry_fn: Any | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 on TPU with `pos 0..255` vs `256..2047` split (`7` args <= 8)."""
    hoisted_w, sparse_table, aux_state = eval_state
    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    b_cur, t_cur = max(1, int(batch_size)), max(1, int(seq_len))
    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_avail = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_chunks = min(total_avail - 1, max_eval_tokens) // (b_cur * t_cur)
        stream_len = n_chunks * t_cur
        tokens_1d = np.clip(np.asarray(opened[: b_cur * stream_len + 1], dtype=np.int32), 0, max(0, int(v_valid) - 1))

        carry = init_carry_fn(b_cur) if (carry_mode != "baseline" and init_carry_fn is not None) else None
        tot_nll, tot_hits, tot_tok, early_nll, early_tok = 0.0, 0, 0, 0.0, 0
        t0 = time.perf_counter()
        for c_i in range(n_chunks):
            off = c_i * t_cur
            if carry_mode == "baseline":
                base_off = c_i * b_cur * t_cur
                span = tokens_1d[base_off : base_off + b_cur * t_cur + 1]
                xb, yb = span[:-1].reshape(b_cur, t_cur), span[1:].reshape(b_cur, t_cur)
                nll_c, hits_c, enll_c, etok_c = eval_step_fn(
                    hoisted_w, sparse_table, aux_state, jnp.asarray(xb, dtype=jnp.int32), jnp.asarray(yb, dtype=jnp.int32)
                )
            else:
                xb = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + t_cur] for s_i in range(b_cur)], axis=0)
                yb = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + t_cur + 1] for s_i in range(b_cur)], axis=0)
                nll_c, hits_c, enll_c, etok_c, carry = eval_step_fn(
                    hoisted_w, sparse_table, aux_state,
                    jnp.asarray(xb, dtype=jnp.int32), jnp.asarray(yb, dtype=jnp.int32), carry, jnp.asarray(c_i * t_cur, dtype=jnp.int32),
                )
            tot_nll += float(nll_c)
            tot_hits += int(hits_c)
            early_nll += float(enll_c)
            early_tok += int(etok_c)
            tot_tok += b_cur * t_cur
            if (c_i + 1) % max(1, n_chunks // 5) == 0 or (c_i + 1) == n_chunks:
                dt_now = max(1.0e-6, time.perf_counter() - t0)
                print(
                    f"  [W139 TPU Off10M {carry_mode}] chunk {c_i+1}/{n_chunks} ({tot_tok/1e6:.2f}M tok) | "
                    f"CE={tot_nll/max(1, tot_tok):.6f} (p0..255={early_nll/max(1, early_tok):.4f}, "
                    f"p256..={((tot_nll-early_nll)/max(1, tot_tok-early_tok)):.4f}) | {tot_tok/dt_now:.0f} tok/s",
                    flush=True,
                )
        wall_s = max(1.0e-6, time.perf_counter() - t0)
        ce = tot_nll / float(max(1, tot_tok))
        late_tok = max(0, tot_tok - early_tok)
        ce_early = early_nll / float(max(1, early_tok))
        ce_late = (tot_nll - early_nll) / float(max(1, late_tok)) if late_tok > 0 else ce
        return {
            "eval_mode": str(carry_mode),
            "ce": round(ce, 6),
            "ppl": round(float(pow(math.e, min(WAVE139_EVAL_PPL_CAP, ce))), 4),
            "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
            "ce_pos_0_255": round(ce_early, 6),
            "ce_pos_256_2047": round(ce_late, 6),
            "early_tokens": int(early_tok),
            "late_tokens": int(late_tok),
            "tokens": int(tot_tok),
            "wall_s": round(wall_s, 2),
            "tok_per_s": round(float(tot_tok) / wall_s, 1),
            "training_shards_read": int(len(spy.violations)),
            "zero_data_peek_verified": bool(len(spy.violations) == 0),
        }


# ==============================================================================
# Wave 139 5-Bucket Rank CE + R_PR + 6-Order Engram & Bilinear Sim Autopsy
# ==============================================================================
def _w139_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: tuple[Any, ...],
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    engram_spec: Wave139EngramSpec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 139 batch autopsy kernel (`8` args <= 8)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    v134 = engram_spec.to_w137_spec().to_w134_spec()
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_h = lut_dev[xb] if lut_dev is not None else xb
    hs_all = compute_wave139_order_sign_hashes_jax(x_h, doc_ids, sp_rows, str(engram_spec.sparse_mode))
    sp_sum = gather_wave139_sparse_features_jax(sp_i, hs_all)
    xc_n, _, (s_1d, d_1d), ((g_x0, g_s2, g_s3), (sim_x0, sim_s2, sim_s3), _) = forward_trunk_w139_jax(
        hw_i, sp_sum, xb, model_cfg, engram_spec, True
    )

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum = jnp.sum(xc_f, axis=0)
    hh_sum = jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)
    g6 = jnp.concatenate((g_x0, g_s2, g_s3), axis=-1).reshape(-1, 6).astype(jnp.float32)
    s6 = jnp.concatenate((sim_x0, sim_s2, sim_s3), axis=-1).reshape(-1, 6).astype(jnp.float32)
    gate_sim_mom = jnp.concatenate((jnp.sum(g6, axis=0), jnp.sum(g6 * g6, axis=0), jnp.sum(s6, axis=0), jnp.sum(s6 * s6, axis=0)))

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_n, doc_ids, hw_i["copy_head"], v134)
    _, g_eff, (al_bar, al_wh, kappa_tok, in_ctx) = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_dev, hw_i["copy_head"], v134,
    )
    shifts = tuple(int(s) for s in v134.copy_shifts)
    h_cp = len(shifts)
    z0 = jnp.zeros_like(g_eff)
    g_by_sh = {sh: g_eff * w_simp[:, :, idx_s] for idx_s, sh in enumerate(shifts)}
    g5 = jnp.stack((g_by_sh.get(0, z0), g_by_sh.get(1, z0), g_by_sh.get(2, z0), g_by_sh.get(3, z0), g_eff * w_simp[:, :, h_cp]), axis=-1)

    n_tok = bsz * seq_t
    ch = min(WAVE139_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE139_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    tk_b = jnp.broadcast_to(xb[:, None, :].astype(jnp.int32), (bsz, seq_t, seq_t)).reshape(n_ch, ch, seq_t)
    ch_meta = (v_valid, v_pad, bf_val)

    def _scan(acc: tuple[Any, ...], xs: tuple[Any, ...]) -> tuple[tuple[Any, ...], None]:
        tn, bc, bn, st = _w134_autopsy_scan_chunk(xs, hw_i["readout"], inv_grid, ch_meta)
        ns = acc[3].at[:5].add(st[:5]).at[5].set(jnp.maximum(acc[3][5], st[5])).at[6:].add(st[6:])
        return (acc[0] + tn, acc[1] + bc, acc[2] + bn, ns), None

    init_acc = (jnp.zeros((int(inv_grid.shape[0]),), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((16,), dtype=jnp.float32))
    out, _ = jax.lax.scan(
        _scan, init_acc,
        (xc_n.reshape(n_ch, ch, d_ri), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), yb.reshape(n_ch, ch).astype(jnp.int32),
         g_eff.reshape(n_ch, ch), g5.reshape(n_ch, ch, 5), kappa_tok.reshape(n_ch, ch), in_ctx.reshape(n_ch, ch),
         al_bar.reshape(n_ch, ch, seq_t), al_wh.reshape(n_ch, ch, seq_t), tk_b),
    )
    return out[0], out[1], out[2], out[3], h_sum, hh_sum, gate_sim_mom


def run_wave139_full_autopsy(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave139EngramSpec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run Wave 139 5-bucket Rank CE, $R_{\\text{PR}}$, 6-order gate, & bilinear similarity autopsy (`6` args)."""
    calib_spec, engram_spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, bos_id, sp_rows, v_valid = 2 * int(b109.d_c), int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave139_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: tuple[Any, ...], xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w139_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, engram_spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot, gsm_tot = np.zeros((16,), dtype=np.float64), np.zeros((24,), dtype=np.float64)
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    n_h_tok = 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs, gsm = _autopsy_batch(hw, sparse_table, xb, yb)
        t_tot += np.asarray(tn, dtype=np.float64)
        bc_tot += np.asarray(bc, dtype=np.float64)
        bn_tot += np.asarray(bn, dtype=np.float64)
        cs_np = np.asarray(cs, dtype=np.float64)
        st_tot[:5] += cs_np[:5]
        st_tot[5] = max(st_tot[5], cs_np[5])
        st_tot[6:] += cs_np[6:]
        h_tot += np.asarray(hs, dtype=np.float64)
        hh_tot += np.asarray(hhs, dtype=np.float64)
        gsm_tot += np.asarray(gsm, dtype=np.float64)
        n_h_tok += int(xb.shape[0]) * int(xb.shape[1])

    tok_tot = max(1.0, float(st_tot[7]))
    grid_ces = [float(t_tot[i] / tok_tot) for i in range(len(WAVE130_TEMP_GRID))]
    val_ce_norm_t1 = grid_ces[WAVE130_TEMP_GRID.index(1.00)]
    val_ce_t1 = float(np.sum(bn_tot) / tok_tot)
    best_i = int(np.argmin(grid_ces))
    t_opt, val_ce_topt = float(WAVE130_TEMP_GRID[best_i]), float(grid_ces[best_i])
    mean_h = h_tot / float(max(1, n_h_tok))
    cov = (hh_tot / float(max(1, n_h_tok))) - np.outer(mean_h, mean_h)
    tr_c, tr_c2 = float(np.trace(cov)), float(np.sum(cov * cov))
    r_pr = (tr_c * tr_c) / max(tr_c2, 1.0e-12)

    g_stats: dict[str, float] = {}
    for i, nm in enumerate(WAVE139_ORDER_NAMES_6):
        mg = float(gsm_tot[i] / float(max(1, n_h_tok)))
        sg = math.sqrt(max(0.0, float(gsm_tot[6 + i] / float(max(1, n_h_tok))) - mg * mg))
        ms = float(gsm_tot[12 + i] / float(max(1, n_h_tok)))
        ss = math.sqrt(max(0.0, float(gsm_tot[18 + i] / float(max(1, n_h_tok))) - ms * ms))
        g_stats[f"mean_g_{nm}"] = round(mg, 5)
        g_stats[f"std_g_{nm}"] = round(sg, 5)
        g_stats[f"mean_sim_{nm}"] = round(ms, 5)
        g_stats[f"std_sim_{nm}"] = round(ss, 5)

    def _get_gate_pair(gk: str) -> tuple[float, float, float, float]:
        if gk not in params:
            return 0.0, 0.0, 0.0, 0.0
        sg = params[gk]
        b0 = float(sg["sim_beta"][0]) if "sim_beta" in sg else 0.0
        b1 = float(sg["sim_beta"][1]) if "sim_beta" in sg else 0.0
        return float(sg["in_lambda_bi"]), float(sg["in_lambda_tri"]), b0, b1

    l_bi, l_tri, b_bi, b_tri = _get_gate_pair("sparse_gate")
    l_4g, l_sk, b_4g, b_sk = _get_gate_pair("engram_l2_gate")
    l_l4t, l_sk2, b_l4t, b_sk2 = _get_gate_pair("engram_l4_gate")
    sp_rms_info = probe_wave139_sparse_rms(sparse_table, str(engram_spec.sparse_mode))

    rank_buckets = {
        nm: {"token_frac": round(float(bc_tot[i] / tok_tot), 5), "mean_nll": round(float(bn_tot[i] / max(1.0, bc_tot[i])), 5),
             "ce_contrib": round(float(bn_tot[i] / tok_tot), 5)}
        for i, nm in enumerate(WAVE131_5BUCKET_NAMES)
    }
    top1_pct = 100.0 * float(bc_tot[0] / tok_tot)
    top5_pct = 100.0 * float((bc_tot[0] + bc_tot[1]) / tok_tot)
    mean_p_max_pct = 100.0 * float(st_tot[6] / tok_tot)
    n_hits = max(1.0, float(st_tot[3]))
    vocab_only_ce = float(st_tot[0] / tok_tot)
    c_v = float(params["copy_head"]["purity_c_raw"]) if "purity_c_raw" in params["copy_head"] else 0.0
    rho_val = (c_v * c_v) / (1.0 + c_v * c_v)

    return {
        "val_ce_t1": round(val_ce_t1, 6), "vocab_only_ce": round(vocab_only_ce, 6),
        "cplm_ce_gain_mnats": round((vocab_only_ce - val_ce_t1) * 1000.0, 2),
        "sparse_mode": str(engram_spec.sparse_mode),
        "norm_invar_fusion": bool(engram_spec.norm_invar_fusion),
        "content_bilinear_gate": bool(engram_spec.content_bilinear_gate),
        "t_opt": round(t_opt, 5), "val_ce_topt": round(val_ce_topt, 6),
        "calib_bleed_mnats": round((val_ce_norm_t1 - val_ce_topt) * 1000.0, 2),
        "cplm_vac_mass_mnats": round((val_ce_t1 - val_ce_norm_t1) * 1000.0, 2),
        "top1_pct": round(top1_pct, 4), "top5_pct": round(top5_pct, 4),
        "top5_minus_top1_pct": round(top5_pct - top1_pct, 4),
        "mean_p_max_pct": round(mean_p_max_pct, 4), "ece_top1_pct": round(mean_p_max_pct - top1_pct, 4),
        "hidden_r_pr": round(r_pr, 3), "hidden_r_pr_norm": round(r_pr / float(d_ri), 5),
        "mean_g_tot": round(float(st_tot[4] / tok_tot), 5), "max_g_tot": round(float(st_tot[5]), 5),
        "mean_g_0": round(float(st_tot[8] / tok_tot), 5), "mean_g_1": round(float(st_tot[9] / tok_tot), 5),
        "mean_g_2": round(float(st_tot[10] / tok_tot), 5), "mean_g_3": round(float(st_tot[11] / tok_tot), 5),
        "mean_g_wh": round(float(st_tot[12] / tok_tot), 5), "mean_kappa_tok": round(float(st_tot[13] / tok_tot), 5),
        "learned_rho": round(rho_val, 5),
        "in_lambda_bi": round(l_bi, 5), "in_lambda_tri": round(l_tri, 5),
        "in_lambda_4g": round(l_4g, 5), "in_lambda_skip": round(l_sk, 5),
        "in_lambda_l4tri": round(l_l4t, 5), "in_lambda_skip2": round(l_sk2, 5),
        "sim_beta_bi": round(b_bi, 5), "sim_beta_tri": round(b_tri, 5),
        "sim_beta_4g": round(b_4g, 5), "sim_beta_skip": round(b_sk, 5),
        "sim_beta_l4tri": round(b_l4t, 5), "sim_beta_skip2": round(b_sk2, 5),
        **g_stats, **sp_rms_info,
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE139_EARLY_CHUNK_POS_CUTOFF",
    "WAVE139_EVAL_CHUNK_TOKENS",
    "WAVE139_EVAL_PPL_CAP",
    "WAVE139_ORDER_NAMES_6",
    "evaluate_wave139_official_10m_tpu",
    "make_wave139_tpu_eval_fns",
    "run_wave139_full_autopsy",
]
