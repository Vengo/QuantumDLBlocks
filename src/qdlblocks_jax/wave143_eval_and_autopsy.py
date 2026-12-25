r"""Wave 143 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv` w/ `K=2` Kraus & `G1-MLP`) & Full Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave143_tpu_eval_fns`)**:
  - Certifies `K = 1` (`R1`/`R3`) and Quantum-Native `K = 2` Mixed-State Kraus Born Readout (`R2`/`R3`, plus optional
    `G1-MLP` fallback) directly on TPU in BOTH `baseline` and `carry_kv` (`pos 0..255` vs `pos 256..2047` via
    `evaluate_wave139_official_10m_tpu`, zero new carry buffers!).
- **Full Wave 143 Autopsy (`run_wave143_full_autopsy`)**:
  - Reports 5-bucket Rank-CE, `Top5−Top1`, $R_{\text{PR}}$, `CPLM`, `Canon-ABCDE`, `G1`, `ParamRMS`
    (`trunk_anvil2_free`, `w_vocab`, `w_embed`, `ve_8x`, `stiefel_up`), and `K = 2` Kraus diagnostics
    (`mean_alpha_2`, `std_alpha_2`, `mean_psi_overlap`).

Why It Was Built & Provenance (`Wave 143` / `EXPERIMENT_PLAN_162.md` / Rules 1–9):
- Composes frozen Wave 128–142 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_HOMODYNE_FLOOR, WAVE103_SAFE_DIV_FLOOR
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
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_CARRY_KV_GLOBAL_CAP,
    Wave128JaxModelConfig,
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
    _w134_carry_cplm_alpha_jax,
)
from qdlblocks_jax.wave135_sssl_split_gqa import is_wave135_local_gqa_layer
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave139_eval_and_autopsy import (
    WAVE139_EARLY_CHUNK_POS_CUTOFF,
    _blended_chunk_nll_top1_and_pos_jax,
)
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    _apply_stage_scales_concat_jax,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
    probe_wave140_sparse_rms,
    resolve_wave140_sparse_dims,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import (
    compute_wave141_canon_abcde_weight_stats,
    compute_wave141_g1_gate_jax,
)
from qdlblocks_jax.wave141_eval_and_autopsy import (
    WAVE141_ORDER_NAMES_4,
    _w141_carry_attn_sublayer_jax,
)
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import compute_wave142_param_rms_breakdown
from qdlblocks_jax.wave143_kraus2_and_minlr0 import (
    Wave143Spec,
    compute_wave143_kraus2_probs_chunk_jax,
    compute_wave143_kraus_states_jax,
    forward_trunk_w143_jax,
    partition_wave143_jax_params,
    prepare_wave143_step_weights,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_162.md Section 2
# ==============================================================================
WAVE143_EVAL_CHUNK_TOKENS: int = WAVE134_EVAL_CHUNK_TOKENS


def _blended_chunk_nll_top1_and_pos_kraus2_jax(
    z_pack_3d: tuple[Any, Any, Any],
    yb_2d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    copy_bundle: tuple[Any, Any, Any] | None,
    meta: tuple[int, float, int],
) -> tuple[Any, Any, Any, Any]:
    """Exact `K = 2` Kraus blended `(nll_sum, top1_hits, early_nll, early_toks)` (`pos < early_cutoff`, `6` args)."""
    z1_3d, z2_3d, al_3d = z_pack_3d
    v_valid, born_floor, early_cutoff = int(meta[0]), float(meta[1]), int(meta[2])
    bsz, seq_t, d_ri = z1_3d.shape
    v_pad = int(ro_h["w_eff"].shape[0])
    s_1d, d_1d = ctrl
    n_tok = bsz * seq_t
    ch = min(WAVE143_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE143_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch

    z1_c, z2_c, al_c = z1_3d.reshape(n_ch, ch, d_ri), z2_3d.reshape(n_ch, ch, d_ri), al_3d.reshape(n_ch, ch, 2)
    sc_c, dc_c, yc_c = s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), yb_2d.reshape(n_ch, ch).astype(jnp.int32)
    pos_2d = jnp.broadcast_to(jnp.arange(seq_t, dtype=jnp.int32)[None, :], (bsz, seq_t))
    early_c = (pos_2d < early_cutoff).reshape(n_ch, ch)

    if copy_bundle is not None:
        g_2d, alpha_3d, tok_k_2d = copy_bundle
        seq_k = int(alpha_3d.shape[-1])
        gc_c, al_cp = g_2d.reshape(n_ch, ch), alpha_3d.reshape(n_ch, ch, seq_k)
        tk_b = jnp.broadcast_to(tok_k_2d[:, None, :], (bsz, seq_t, seq_k)).reshape(n_ch, ch, seq_k)
    else:
        gc_c = jnp.zeros((n_ch, ch), dtype=jnp.float32)
        al_cp = jnp.zeros((n_ch, ch, 1), dtype=jnp.float32)
        tk_b = jnp.zeros((n_ch, ch, 1), dtype=jnp.int32)

    rows_c = jnp.arange(ch, dtype=jnp.int32)

    def _body(acc: tuple[Any, Any, Any, Any], xs: tuple[Any, ...]) -> tuple[tuple[Any, Any, Any, Any], None]:
        z1i, z2i, ali, sc, dc, yc, ec, gc, alc, tkc = xs
        p_v = compute_wave143_kraus2_probs_chunk_jax((z1i, z2i, ali), (sc, dc), ro_h, v_valid, born_floor)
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
        preds = jnp.argmax(jnp.where(jnp.arange(v_pad, dtype=jnp.int32)[None, :] < v_valid, p_mix, -1.0), axis=-1).astype(jnp.int32)
        return (
            acc[0] + jnp.sum(tok_nll),
            acc[1] + jnp.sum((valid & (preds == yc)).astype(jnp.int32)),
            acc[2] + jnp.sum(jnp.where(early_v, tok_nll, 0.0)),
            acc[3] + jnp.sum(early_v.astype(jnp.int32)),
        ), None

    init_a = (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32), jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32))
    out, _ = jax.lax.scan(_body, init_a, (z1_c, z2_c, al_c, sc_c, dc_c, yc_c, early_c, gc_c, al_cp, tk_b))
    return out


def _w143_carry_mlp_sublayer_jax(
    x_in: Any,
    doc_ids: Any,
    blk_w: dict[str, Any],
    c_caches: tuple[Any, Any, Any],
    resid_scale: float,
) -> tuple[Any, Any, Any]:
    """Wave 143 carry-mode MLP sublayer with `Canon-C`, `Canon-D`, & optional `G1-MLP` (`5` args)."""
    cc_c, cd_c, p_doc3 = c_caches
    dt = x_in.dtype
    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x_in)
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"], (cc_c, p_doc3)) if "canon_c" in blk_w else h_mlp
    n_cc = h_mlp[:, -3:, :] if "canon_c" in blk_w else cc_c
    u = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], "bf16")
    n_cd = u[:, -3:, :] if "canon_d" in blk_w else cd_c
    if "canon_d" in blk_w:
        u = apply_wave140_causal_canon_k4_jax(u, doc_ids, blk_w["canon_d"], (cd_c, p_doc3))
    act = _quad_kerr_jax(u, mlp_w["kerr_thresh"], dt)
    if "g1_mlp" in blk_w:
        act = act * compute_wave141_g1_gate_jax(h_m, blk_w["g1_mlp"]).astype(dt)
    return resid_scale * linear_qt_dispatch_jax(act, mlp_w["w_down_real"], "bf16"), n_cc, n_cd


def _w143_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: tuple[Any, ...],
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave143Spec],
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Wave 143 continuous `carry_kv` step (`K=1` or `K=2` Kraus + optional `G1-MLP`, `8` args)."""
    cfg, calib_spec, spec = cfg_specs
    v134 = spec.to_w142_spec().to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    case_lut, wh_book = aux_tables
    w124 = cfg.base.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(rc.vocab_size)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    ro_h = hoisted_w["readout"]
    dims = resolve_wave140_sparse_dims(d_ri, "engram4_x0_l2")
    dims_x0, dims_l2 = dims[:2], dims[2:]
    w_x0 = int(sum(dims_x0))

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    p_tok3_raw, p_doc3 = carry["prev_tok3"], carry["prev_doc3"]
    x_can = case_lut[xb] if case_lut is not None else xb
    p_tok3_can = case_lut[p_tok3_raw] if case_lut is not None else p_tok3_raw
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2", (p_tok3_raw, p_tok3_can, p_doc3))
    sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0_base.dtype
    sc_x0, _, _ = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
    sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, dims_x0, dt)
    new_ce0 = sp_x0_lo[:, -3:, :]
    if "canon_e0" in hoisted_w:
        sp_x0_lo = apply_wave140_causal_canon_k4_jax(sp_x0_lo, doc_ids, hoisted_w["canon_e0"], (carry["canon_e0_cache"], p_doc3))
    x0 = _complex_rms_norm_jax(x0_base + jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d_ri - w_x0,), dtype=dt)), axis=-1))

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
    inj_l2 = min(WAVE137_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2))

    x_s, n_half, enc_states = x0, n_tot // 2, []
    new_kc, new_vc, new_dc = [], [], []
    new_ca, new_cbq, new_cbk, new_cbv, new_cc, new_cd = [], [], [], [], [], []
    new_ce = carry["canon_e_cache"]

    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x_s = apply_su2_cayley_mirror_skip_jax(x_s, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x_s + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x_s = _psi0_highway_jax(x_s, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        blk_w = hoisted_w["blocks"][str(idx_l)]
        c_b_in = (carry["canon_a_cache"][idx_l], carry["canon_bq_cache"][idx_l], carry["canon_bk_cache"][idx_l], carry["canon_bv_cache"][idx_l])
        x_base, attn_d, (n_k, n_v, n_d), (n_ca, n_bq, n_bk, n_bv) = _w141_carry_attn_sublayer_jax(
            x_s, x0, blk_w, (cos_4d, sin_4d, doc_ids, ve_l),
            (carry["k_cache"][idx_l], carry["v_cache"][idx_l], carry["d_cache"][idx_l], p_doc3, c_b_in),
            (cfg, win_sched[idx_l], carry_lens[idx_l]),
        )
        x_mid = x_base + attn_d
        mlp_d, n_cc, n_cd = _w143_carry_mlp_sublayer_jax(
            x_mid, doc_ids, blk_w, (carry["canon_c_cache"][idx_l], carry["canon_d_cache"][idx_l], p_doc3), float(b109.resid_scale)
        )
        x_s = x_mid + mlp_d
        new_kc.append(n_k)
        new_vc.append(n_v)
        new_dc.append(n_d)
        new_ca.append(n_ca)
        new_cc.append(n_cc)
        new_cbq.append(n_bq)
        new_cbk.append(n_bk)
        new_cbv.append(n_bv)
        new_cd.append(n_cd)

        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            x_s, _, _, sp_pre = apply_wave140_l2_engram_inject_jax(
                x_s, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), (dims_l2, w_x0, True), (carry["canon_e_cache"], p_doc3)
            )
            new_ce = sp_pre[:, -3:, :]
        if idx_l < n_half:
            enc_states.append(x_s)

    h_f = _complex_rms_norm_jax(x_s).astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)).astype(dt)
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), dt == jnp.float32)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, dt == jnp.float32))).reshape(-1)

    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    cp_bundle, (n_ck, n_ct, n_cd_cp, n_chi), _ = _w134_carry_cplm_alpha_jax(
        xc_norm, xb, doc_ids, carry, hoisted_w["copy_head"], wh_book, v134
    )
    if int(spec.kraus_k) == 2 and "kraus_head" in hoisted_w:
        psi_2, alpha_3d, _ = compute_wave143_kraus_states_jax(h_f, xc_norm, hoisted_w["kraus_head"])
        nll_c, hits_c, enll_c, etok_c = _blended_chunk_nll_top1_and_pos_kraus2_jax(
            (xc_norm, psi_2, alpha_3d), yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
        )
    else:
        nll_c, hits_c, enll_c, etok_c = _blended_chunk_nll_top1_and_pos_jax(
            xc_norm, yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
        )
    next_carry: dict[str, Any] = {
        "doc_offset": doc_ids[:, -1:], "prev_tok3": xb[:, -3:], "prev_doc3": doc_ids[:, -3:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd_cp, "copy_prev_k_hi": n_chi,
        "canon_a_cache": new_ca, "canon_c_cache": new_cc, "canon_e_cache": new_ce,
        "canon_bq_cache": new_cbq, "canon_bk_cache": new_cbk, "canon_bv_cache": new_cbv,
        "canon_d_cache": new_cd, "canon_e0_cache": new_ce0,
    }
    return nll_c, hits_c, enll_c, etok_c, next_carry


def make_wave143_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave143Spec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` for Wave 143 (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    v134 = spec.to_w142_spec().to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h, d_mlp = int(w124.attn_real_dim), int(w124.attn_complex_heads), int(w124.mlp_real_dim)
    d_real, n_tot = d_attn // n_h, int(b109.num_layers)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    h_cp, d_cp = int(v134.cplm_num_heads), int(v134.d_copy)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if (bool(b109.bfloat16_weights) and HAS_JAX) else (jnp.float32 if HAS_JAX else None)
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    dims = resolve_wave140_sparse_dims(d_ri, "engram4_x0_l2")
    d_x0, d_l2 = int(dims[0] + dims[1]), int(dims[2] + dims[3])

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any, Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_can = lut_dev[xb] if lut_dev is not None else xb
        hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2")
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)
        h_f, xc_norm, _, ctrl, _ = forward_trunk_w143_jax(hoisted_w, sp_sum, xb, cfg, spec, True)
        q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_norm, doc_ids, hoisted_w["copy_head"], v134)
        _, g_eff, (al_bar, _, _, _) = compute_wave134_full_copy_probs_jax(
            (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
            (g_tot, w_simp, gam_h, eps_h), wh_dev, hoisted_w["copy_head"], v134,
        )
        cp_b = (g_eff, al_bar, xb.astype(jnp.int32))
        if int(spec.kraus_k) == 2 and "kraus_head" in hoisted_w:
            psi_2, alpha_3d, _ = compute_wave143_kraus_states_jax(h_f, xc_norm, hoisted_w["kraus_head"])
            return _blended_chunk_nll_top1_and_pos_kraus2_jax(
                (xc_norm, psi_2, alpha_3d), yb, hoisted_w["readout"], ctrl, cp_b, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
            )
        return _blended_chunk_nll_top1_and_pos_jax(
            xc_norm, yb, hoisted_w["readout"], ctrl, cp_b, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
        )

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w143_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, spec))

    def _init_carry(bsz: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        kv_dims = [(2 * d_real) if is_wave135_local_gqa_layer(i, n_tot) else d_attn for i in range(n_tot)]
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
            "canon_a_cache": [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)],
            "canon_c_cache": [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)],
            "canon_e_cache": jnp.zeros((bsz, 3, d_l2), dtype=dt),
            "canon_bq_cache": [jnp.zeros((bsz, 3, d_attn), dtype=dt) for _ in range(n_tot)],
            "canon_bk_cache": [jnp.zeros((bsz, 3, dk), dtype=dt) for dk in kv_dims],
            "canon_bv_cache": [jnp.zeros((bsz, 3, dk), dtype=dt) for dk in kv_dims],
            "canon_d_cache": [jnp.zeros((bsz, 3, d_mlp), dtype=dt) for _ in range(n_tot)],
            "canon_e0_cache": jnp.zeros((bsz, 3, d_x0), dtype=dt),
        }

    return _baseline_step, _carry_step, _init_carry


# ==============================================================================
# Wave 143 Full Autopsy (`5-Bucket`, `R_PR`, `ParamRMS`, & `K=2` Kraus Stats)
# ==============================================================================
def _w143_autopsy_scan_chunk(
    chunk_inputs: tuple[Any, ...],
    ro_h: dict[str, Any],
    inv_grid: Any,
    meta: tuple[int, int, float, int],
) -> tuple[Any, Any, Any, Any]:
    """Chunk autopsy supporting both `K=1` and `K=2` Kraus Born probability matrices (`4` args)."""
    z1c, z2c, alc_k, sc, dc, yc, gc, g5c, kpc, hitc, al_bar_c, al_wh_c, tkc = chunk_inputs
    v_valid, v_pad, bf_val, kraus_k = int(meta[0]), int(meta[1]), float(meta[2]), int(meta[3])
    ch = int(z1c.shape[0])
    rows_c = jnp.arange(ch, dtype=jnp.int32)
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    p_v = compute_wave143_kraus2_probs_chunk_jax((z1c, z2c, alc_k), (sc, dc), ro_h, v_valid, bf_val) if kraus_k == 2 else _compute_flat_vocab_probs_chunk_jax(z1c, sc, dc, ro_h, v_valid, bf_val)
    tk_cl = jnp.clip(tkc, 0, v_valid - 1)
    p_cp = jnp.zeros((ch, v_pad), dtype=jnp.float32).at[rows_c[:, None], tk_cl].add(al_bar_c)
    p_mix = (1.0 - gc[:, None]) * p_v + gc[:, None] * p_cp
    g_wh_c = g5c[:, 4]
    p_wh = jnp.zeros((ch, v_pad), dtype=jnp.float32).at[rows_c[:, None], tk_cl].add(al_wh_c)
    p_wh_mix = (1.0 - g_wh_c[:, None]) * p_v + g_wh_c[:, None] * p_wh

    valid = (yc >= 0) & (yc < v_valid)
    ys = jnp.where(valid, yc, 0)
    pv_y = jnp.maximum(p_v[rows_c, ys], 1.0e-30)
    pm_y = jnp.maximum(p_mix[rows_c, ys], 1.0e-30)
    pwh_y = jnp.maximum(p_wh_mix[rows_c, ys], 1.0e-30)
    p_max = jnp.maximum(jnp.max(jnp.where(c_mask[None, :], p_mix, 0.0), axis=-1), 1.0e-30)
    nll_v, nll_m, nll_wh = jnp.where(valid, -jnp.log(pv_y), 0.0), jnp.where(valid, -jnp.log(pm_y), 0.0), jnp.where(valid, -jnp.log(pwh_y), 0.0)

    rank = 1 + jnp.sum(jnp.where(c_mask[None, :], (p_mix > pm_y[:, None]).astype(jnp.int32), 0), axis=-1)
    ms = (valid & (rank == 1), valid & (rank >= 2) & (rank <= 5), valid & (rank >= 6) & (rank <= 50), valid & (rank >= 51) & (rank <= 1000), valid & (rank > 1000))
    bc_v = jnp.stack([jnp.sum(m) for m in ms]).astype(jnp.float32)
    bn_v = jnp.stack([jnp.sum(jnp.where(m, nll_m, 0.0)) for m in ms])

    p_rel = jnp.where(c_mask[None, :], jnp.maximum(p_mix / p_max[:, None], 1.0e-30), 0.0)
    py_rel = jnp.maximum(pm_y / p_max, 1.0e-30)

    def _one_t(inv_t: Any) -> Any:
        qs = jnp.where(c_mask[None, :], p_rel ** inv_t, 0.0)
        zt = jnp.maximum(jnp.sum(qs, axis=-1), WAVE103_SAFE_DIV_FLOOR)
        return jnp.sum(jnp.where(valid, jnp.log(zt) - inv_t * jnp.log(py_rel), 0.0))

    tn = jax.lax.map(_one_t, inv_grid)
    hf, vf = (valid & hitc).astype(jnp.float32), valid.astype(jnp.float32)
    stats = jnp.stack([
        jnp.sum(nll_v * vf), jnp.sum(nll_m * hf), jnp.sum(nll_v * hf), jnp.sum(hf),
        jnp.sum(gc * vf), jnp.max(jnp.where(valid, gc, 0.0)), jnp.sum(p_max * vf), jnp.sum(vf),
        jnp.sum(g5c[:, 0] * vf), jnp.sum(g5c[:, 1] * vf), jnp.sum(g5c[:, 2] * vf), jnp.sum(g5c[:, 3] * vf),
        jnp.sum(g5c[:, 4] * vf), jnp.sum(kpc * vf), jnp.sum(nll_wh * hf), jnp.sum(nll_wh * vf),
    ])
    return tn, bc_v, bn_v, stats


def _w143_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: tuple[Any, ...],
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    spec: Wave143Spec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 143 batch autopsy kernel (`8` args <= 8)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    v134 = spec.to_w142_spec().to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_can = lut_dev[xb] if lut_dev is not None else xb
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2")
    sp_sum = gather_wave140_sparse_features_jax(sp_i, hs_all)
    h_f, xc_n, _, (s_1d, d_1d), (g4, _, g1_st) = forward_trunk_w143_jax(hw_i, sp_sum, xb, model_cfg, spec, True)

    is_k2 = int(spec.kraus_k) == 2 and "kraus_head" in hw_i
    if is_k2:
        psi_2, al_3d, ov_abs = compute_wave143_kraus_states_jax(h_f, xc_n, hw_i["kraus_head"])
        a2_f, ov_f = al_3d[..., 1].reshape(-1).astype(jnp.float32), ov_abs.reshape(-1).astype(jnp.float32)
        k_mom = jnp.stack((jnp.sum(a2_f), jnp.sum(a2_f * a2_f), jnp.sum(ov_f)))
    else:
        psi_2 = xc_n
        al_3d = jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (bsz, seq_t, 2))
        k_mom = jnp.zeros((3,), dtype=jnp.float32)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum, hh_sum = jnp.sum(xc_f, axis=0), jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)
    g4_f = g4.reshape(-1, 4).astype(jnp.float32)
    gate_mom = jnp.concatenate((jnp.sum(g4_f, axis=0), jnp.sum(g4_f * g4_f, axis=0)))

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
    ch = min(WAVE143_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE143_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    tk_b = jnp.broadcast_to(xb[:, None, :].astype(jnp.int32), (bsz, seq_t, seq_t)).reshape(n_ch, ch, seq_t)
    ch_meta = (v_valid, v_pad, bf_val, 2 if is_k2 else 1)

    def _scan(acc: tuple[Any, ...], xs: tuple[Any, ...]) -> tuple[tuple[Any, ...], None]:
        tn, bc, bn, st = _w143_autopsy_scan_chunk(xs, hw_i["readout"], inv_grid, ch_meta)
        ns = acc[3].at[:5].add(st[:5]).at[5].set(jnp.maximum(acc[3][5], st[5])).at[6:].add(st[6:])
        return (acc[0] + tn, acc[1] + bc, acc[2] + bn, ns), None

    init_acc = (jnp.zeros((int(inv_grid.shape[0]),), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((16,), dtype=jnp.float32))
    out, _ = jax.lax.scan(
        _scan, init_acc,
        (xc_n.reshape(n_ch, ch, d_ri), psi_2.reshape(n_ch, ch, d_ri), al_3d.reshape(n_ch, ch, 2),
         s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), yb.reshape(n_ch, ch).astype(jnp.int32),
         g_eff.reshape(n_ch, ch), g5.reshape(n_ch, ch, 5), kappa_tok.reshape(n_ch, ch), in_ctx.reshape(n_ch, ch),
         al_bar.reshape(n_ch, ch, seq_t), al_wh.reshape(n_ch, ch, seq_t), tk_b),
    )
    return out[0], out[1], out[2], out[3], h_sum, hh_sum, gate_mom, g1_st, k_mom


def run_wave143_full_autopsy(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave143Spec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run Wave 143 5-bucket Rank CE, $R_{\\text{PR}}$, `ParamRMS`, & `K=2` Kraus autopsy (`6` args)."""
    calib_spec, spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave143_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: tuple[Any, ...], xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w143_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot, gm_tot, km_tot = np.zeros((16,), dtype=np.float64), np.zeros((8,), dtype=np.float64), np.zeros((3,), dtype=np.float64)
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    g1_m, g1_s = np.zeros((n_l,), dtype=np.float64), np.zeros((n_l,), dtype=np.float64)
    g1_lo, g1_hi = np.full((n_l,), 99.0, dtype=np.float64), np.full((n_l,), -99.0, dtype=np.float64)
    n_h_tok, n_batches = 0, 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs, gmom, g1s, kmom = _autopsy_batch(hw, sparse_table, xb, yb)
        t_tot += np.asarray(tn, dtype=np.float64)
        bc_tot += np.asarray(bc, dtype=np.float64)
        bn_tot += np.asarray(bn, dtype=np.float64)
        cs_np = np.asarray(cs, dtype=np.float64)
        st_tot[:5] += cs_np[:5]
        st_tot[5] = max(st_tot[5], cs_np[5])
        st_tot[6:] += cs_np[6:]
        h_tot += np.asarray(hs, dtype=np.float64)
        hh_tot += np.asarray(hhs, dtype=np.float64)
        gm_tot += np.asarray(gmom, dtype=np.float64)
        km_tot += np.asarray(kmom, dtype=np.float64)
        g1_np = np.asarray(g1s, dtype=np.float64)
        g1_m += g1_np[:, 0]
        g1_s += g1_np[:, 1]
        g1_lo = np.minimum(g1_lo, g1_np[:, 2])
        g1_hi = np.maximum(g1_hi, g1_np[:, 3])
        n_h_tok += int(xb.shape[0]) * int(xb.shape[1])
        n_batches += 1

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

    lx0 = np.asarray(params["sparse_gate"]["in_lambda"], dtype=np.float64)
    ll2 = np.asarray(params["engram_l2_gate"]["in_lambda"], dtype=np.float64)
    lams4 = [float(lx0[0]), float(lx0[1]), float(ll2[0]), float(ll2[1])]
    order_stats: dict[str, float] = {}
    for i, nm in enumerate(WAVE141_ORDER_NAMES_4):
        mg = float(gm_tot[i] / float(max(1, n_h_tok)))
        sg = math.sqrt(max(0.0, float(gm_tot[4 + i] / float(max(1, n_h_tok))) - mg * mg))
        order_stats[f"in_lambda_{nm}"] = round(lams4[i], 5)
        order_stats[f"mean_g_{nm}"] = round(mg, 5)
        order_stats[f"std_g_{nm}"] = round(sg, 5)

    ma2 = float(km_tot[0] / float(max(1, n_h_tok)))
    sa2 = math.sqrt(max(0.0, float(km_tot[1] / float(max(1, n_h_tok))) - ma2 * ma2))
    mov = float(km_tot[2] / float(max(1, n_h_tok)))
    nb = float(max(1, n_batches))
    g1_per_layer = [
        {"layer": i, "mean": round(float(g1_m[i] / nb), 4), "std": round(float(g1_s[i] / nb), 4),
         "min": round(float(g1_lo[i]), 4), "max": round(float(g1_hi[i]), 4)}
        for i in range(n_l)
    ]
    sp_rms_info = probe_wave140_sparse_rms(sparse_table, "engram4_x0_l2")
    canon_stats = compute_wave141_canon_abcde_weight_stats(params)
    param_rms = compute_wave142_param_rms_breakdown(params, partition_wave143_jax_params(params, model_cfg))
    rank_buckets = {
        nm: {"token_frac": round(float(bc_tot[i] / tok_tot), 5), "mean_nll": round(float(bn_tot[i] / max(1.0, bc_tot[i])), 5),
             "ce_contrib": round(float(bn_tot[i] / tok_tot), 5)}
        for i, nm in enumerate(WAVE131_5BUCKET_NAMES)
    }
    top1_pct, top5_pct = 100.0 * float(bc_tot[0] / tok_tot), 100.0 * float((bc_tot[0] + bc_tot[1]) / tok_tot)
    mean_p_max_pct, n_hits = 100.0 * float(st_tot[6] / tok_tot), max(1.0, float(st_tot[3]))
    vocab_only_ce = float(st_tot[0] / tok_tot)
    c_v = float(params["copy_head"]["purity_c_raw"]) if "purity_c_raw" in params["copy_head"] else 0.0
    rho_val = (c_v * c_v) / (1.0 + c_v * c_v)

    return {
        "val_ce_t1": round(val_ce_t1, 6), "vocab_only_ce": round(vocab_only_ce, 6),
        "cplm_ce_gain_mnats": round((vocab_only_ce - val_ce_t1) * 1000.0, 2),
        "kraus_k": int(spec.kraus_k), "enable_g1_mlp": bool(spec.enable_g1_mlp),
        "min_lr_ratio": float(spec.min_lr_ratio), "anvil_wd_mult": float(spec.anvil_wd_mult),
        "vocab_wd": float(spec.vocab_wd), "phase_wd": float(spec.phase_wd),
        "kraus_stats": {"mean_alpha_2": round(ma2, 5), "std_alpha_2": round(sa2, 5), "mean_psi_overlap": round(mov, 5)},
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
        **order_stats, **sp_rms_info,
        "param_rms_breakdown": param_rms,
        "canon_weight_stats": canon_stats,
        "g1_gate_per_layer": g1_per_layer,
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE143_EVAL_CHUNK_TOKENS",
    "make_wave143_tpu_eval_fns",
    "run_wave143_full_autopsy",
]
