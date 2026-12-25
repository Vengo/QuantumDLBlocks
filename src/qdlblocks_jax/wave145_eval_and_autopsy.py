r"""Wave 145 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv` for `T1`, `T2`, `T3_A`, `T3_B`) & Full Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave145_tpu_eval_fns`)**:
  - Certifies `T1` (Full-`768d` 3-depth projected Engram `x0/L2/L7`), `T2` (`8H` phrase-convolved `Canon-CPLM` +
    `Walsh-128 m4` reusing `prev_q3` with `< 2e-5` carry parity), `T3_A` (Triple-Crown stack), and `T3_B` (`G1-MLP` +
    Bounded Rational Born Sharpness) directly on TPU in BOTH `baseline` and `carry_kv` (`p0..255` vs `p256..2047`).
- **Full Wave 145 Autopsy (`run_wave145_full_autopsy`)**:
  - Logs 5-bucket Rank-CE, `Top5-Top1`, $R_{\text{PR}}$, per-shift `mean_g_0..3` (summed across `8H` pairs!),
    `mean_g_wh`, Walsh `a^2 = [m1..m3/m4]`, `Canon-E0/E2/E7` & `Canon-Cq/Ck` lag RMS, `W_e0/W_e2/W_e7` `proj_rms`,
    Bounded Rational Born Sharpness `mean ± std(γ(h))`, `G1-MLP` per-layer stats, and `ParamRMS`.

Why It Was Built & Provenance (`Wave 145` / `EXPERIMENT_PLAN_164.md` / Rules 1–9):
- Composes frozen Wave 128–144 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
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
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_CARRY_KV_GLOBAL_CAP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import WAVE130_TEMP_GRID, Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import WAVE131_COPY_DIM, WAVE131_COPY_PROB_FLOOR
from qdlblocks_jax.wave131_eval_and_autopsy import WAVE131_5BUCKET_NAMES
from qdlblocks_jax.wave134_eval_and_autopsy import WAVE134_EVAL_CHUNK_TOKENS
from qdlblocks_jax.wave135_sssl_split_gqa import is_wave135_local_gqa_layer
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave139_eval_and_autopsy import WAVE139_EARLY_CHUNK_POS_CUTOFF
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    _apply_stage_scales_concat_jax,
    apply_wave140_causal_canon_k4_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
    probe_wave140_sparse_rms,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import compute_wave141_canon_abcde_weight_stats
from qdlblocks_jax.wave141_eval_and_autopsy import WAVE141_ORDER_NAMES_4, _w141_carry_attn_sublayer_jax
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import compute_wave142_param_rms_breakdown
from qdlblocks_jax.wave144_eval_and_autopsy import _format_layer_gate_stats, _w144_carry_mlp_sublayer_jax
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import (
    apply_wave144_l2_skip_only_inject_jax,
    apply_wave144_l7_engram_inject_jax,
    resolve_wave144_engram4_dims,
)
from qdlblocks_jax.wave145_cplm8_and_sharp_born import (
    compute_wave145_born_sharpness_gamma_jax,
    compute_wave145_carry_cplm_alpha_jax,
    compute_wave145_cplm_qk_and_gates_jax,
    compute_wave145_full_copy_probs_jax,
    compute_wave145_sharp_vocab_probs_chunk_jax,
)
from qdlblocks_jax.wave145_fullproj_engram_and_suite import (
    Wave145Spec,
    apply_wave145_l2_proj_inject_jax,
    apply_wave145_l7_tri4g_proj_inject_jax,
    apply_wave145_x0_proj_inject_jax,
    forward_trunk_w145_jax,
    partition_wave145_jax_params,
    prepare_wave145_step_weights,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_164.md Section 2
# ==============================================================================
WAVE145_EVAL_CHUNK_TOKENS: int = WAVE134_EVAL_CHUNK_TOKENS


def _w145_blended_chunk_nll_top1_and_pos_jax(
    xc_3d: Any,
    yb_2d: Any,
    ro_h: dict[str, Any],
    ctrl_3: tuple[Any, Any, Any | None],
    copy_bundle: tuple[Any, Any, Any] | None,
    meta: tuple[int, float, int],
) -> tuple[Any, Any, Any, Any]:
    """Compute blended `(nll_sum, top1_hits, early_nll_sum, early_toks)` w/ optional Born sharpness (`6` args)."""
    v_valid, born_floor, early_cutoff = int(meta[0]), float(meta[1]), int(meta[2])
    bsz, seq_t, d_ri = xc_3d.shape
    v_pad = int(ro_h["w_eff"].shape[0])
    s_1d, d_1d, g_sharp = ctrl_3
    use_sharp = g_sharp is not None
    n_tok = bsz * seq_t
    ch = min(WAVE145_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE145_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch

    xc_c = xc_3d.reshape(n_ch, ch, d_ri)
    sc_c = s_1d.reshape(n_ch, ch)
    dc_c = d_1d.reshape(n_ch, ch)
    gs_c = g_sharp.reshape(n_ch, ch) if use_sharp else jnp.zeros((n_ch, ch), dtype=jnp.float32)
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
        zc, sc, dc, gsc, yc, ec, gc, alc, tkc = xs
        p_v = compute_wave145_sharp_vocab_probs_chunk_jax(zc, sc, dc, gsc if use_sharp else None, ro_h, v_valid, born_floor)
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
    (nll_s, hit_s, enll_s, etok_s), _ = jax.lax.scan(_body, init_a, (xc_c, sc_c, dc_c, gs_c, yc_c, early_c, gc_c, al_c, tk_b))
    return nll_s, hit_s, enll_s, etok_s


def _w145_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: tuple[Any, ...],
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave145Spec],
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Wave 145 continuous `carry_kv` step (`T1` 3-depth Engram, `T2` `8H Canon-CPLM + Walsh-m4`, `T3`, `8` args)."""
    cfg, calib_spec, spec = cfg_specs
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
    w_bi, w_tri, w_4g, _ = resolve_wave144_engram4_dims(d_ri)
    w_x0 = w_bi + w_tri
    is_3d = str(spec.engram_mode) == "fullproj_3depth"

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    p_tok3_raw, p_doc3 = carry["prev_tok3"], carry["prev_doc3"]
    x_can = case_lut[xb] if case_lut is not None else xb
    p_tok3_can = case_lut[p_tok3_raw] if case_lut is not None else p_tok3_raw
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2", (p_tok3_raw, p_tok3_can, p_doc3))
    sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0_base.dtype
    if is_3d:
        x0_pack = {"gate": hoisted_w["sparse_gate"], "canon_e0": hoisted_w["canon_e0"], "proj_w": hoisted_w["engram_x0_proj"]}
        x0, _, _, sp_pre0 = apply_wave145_x0_proj_inject_jax(x0_base, sp_sum[..., :w_bi], doc_ids, x0_pack, (carry["canon_e0_cache"], p_doc3))
        new_ce0 = sp_pre0[:, -3:, :]
    else:
        sc_x0, _, _ = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
        sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, (w_bi, w_tri), dt)
        new_ce0 = sp_x0_lo[:, -3:, :]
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
        mlp_d, n_cc, n_cd = _w144_carry_mlp_sublayer_jax(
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

        if idx_l == inj_l2:
            if is_3d:
                l2_pack = {"gate": hoisted_w["engram_l2_gate"], "canon_e": hoisted_w["canon_e"], "proj_w": hoisted_w["engram_l2_proj"]}
                x_s, _, _, sp_pre2 = apply_wave145_l2_proj_inject_jax(x_s, sp_sum[..., w_x0 + w_4g :], doc_ids, l2_pack, (carry["canon_e_cache"], p_doc3))
            else:
                x_s, _, _, sp_pre2 = apply_wave144_l2_skip_only_inject_jax(
                    x_s, sp_sum[..., w_x0 + w_4g :], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), w_x0 + w_4g, (carry["canon_e_cache"], p_doc3)
                )
            new_ce = sp_pre2[:, -3:, :]
        if idx_l < n_half:
            enc_states.append(x_s)

    if is_3d:
        x_s, _, _, sp_pre7 = apply_wave145_l7_tri4g_proj_inject_jax(
            x_s, sp_sum[..., w_bi : w_x0 + w_4g], doc_ids, hoisted_w["engram_l7"], (w_tri, w_4g), (carry["canon_e7_cache"], p_doc3)
        )
    else:
        x_s, _, _, sp_pre7 = apply_wave144_l7_engram_inject_jax(
            x_s, sp_sum[..., w_x0 : w_x0 + w_4g], doc_ids, hoisted_w["engram_l7"], (carry["canon_e7_cache"], p_doc3)
        )
    new_ce7 = sp_pre7[:, -3:, :]

    h_f = _complex_rms_norm_jax(x_s).astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)).astype(dt)
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), dt == jnp.float32)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, dt == jnp.float32))).reshape(-1)
    g_sharp = compute_wave145_born_sharpness_gamma_jax(h_f, ro_h) if (bool(spec.enable_born_sharpness) and "sharp_proj_w" in ro_h) else None

    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    cp_bundle, (n_ck, n_ct, n_cd_cp, n_chi, n_ccq, n_cck), _ = compute_wave145_carry_cplm_alpha_jax(
        xc_norm, xb, doc_ids, carry, hoisted_w["copy_head"], wh_book, (spec.copy_shifts, int(spec.walsh_max_order))
    )
    nll_c, hits_c, enll_c, etok_c = _w145_blended_chunk_nll_top1_and_pos_jax(
        xc_norm, yb, ro_h, (row_scale, row_detune, g_sharp), cp_bundle, (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF)
    )
    next_carry: dict[str, Any] = {
        "doc_offset": doc_ids[:, -1:], "prev_tok3": xb[:, -3:], "prev_doc3": doc_ids[:, -3:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd_cp, "copy_prev_k_hi": n_chi,
        "canon_cq_cache": n_ccq, "canon_ck_cache": n_cck,
        "canon_a_cache": new_ca, "canon_c_cache": new_cc, "canon_e_cache": new_ce,
        "canon_bq_cache": new_cbq, "canon_bk_cache": new_cbk, "canon_bv_cache": new_cbv,
        "canon_d_cache": new_cd, "canon_e0_cache": new_ce0, "canon_e7_cache": new_ce7,
    }
    return nll_c, hits_c, enll_c, etok_c, next_carry


def make_wave145_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave145Spec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` for Wave 145 (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h, d_mlp = int(w124.attn_real_dim), int(w124.attn_complex_heads), int(w124.mlp_real_dim)
    d_real, n_tot = d_attn // n_h, int(b109.num_layers)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    h_cp, d_cp = int(spec.cplm_num_heads), WAVE131_COPY_DIM
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if (bool(b109.bfloat16_weights) and HAS_JAX) else (jnp.float32 if HAS_JAX else None)
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    w_bi, w_tri, w_4g, w_skip = resolve_wave144_engram4_dims(d_ri)
    is_3d = str(spec.engram_mode) == "fullproj_3depth"
    d_x0 = w_bi if is_3d else (w_bi + w_tri)
    d_l7 = (w_tri + w_4g) if is_3d else w_4g

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any, Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_can = lut_dev[xb] if lut_dev is not None else xb
        hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2")
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)
        _, xc_norm, _, ctrl_3, _ = forward_trunk_w145_jax(hoisted_w, sp_sum, xb, cfg, spec, True)
        q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave145_cplm_qk_and_gates_jax(
            xc_norm, doc_ids, hoisted_w["copy_head"], spec.copy_shifts
        )
        _, g_eff, (al_bar, _, _, _) = compute_wave145_full_copy_probs_jax(
            (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
            (g_tot, w_simp, gam_h, eps_h), wh_dev, hoisted_w["copy_head"], int(spec.walsh_max_order),
        )
        return _w145_blended_chunk_nll_top1_and_pos_jax(
            xc_norm, yb, hoisted_w["readout"], ctrl_3, (g_eff, al_bar, xb.astype(jnp.int32)),
            (v_valid, bf_val, WAVE139_EARLY_CHUNK_POS_CUTOFF),
        )

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w145_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, spec))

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
            "canon_cq_cache": jnp.zeros((bsz, 3, h_cp * d_cp), dtype=dt),
            "canon_ck_cache": jnp.zeros((bsz, 3, h_cp * d_cp), dtype=dt),
            "canon_a_cache": [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)],
            "canon_c_cache": [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)],
            "canon_e_cache": jnp.zeros((bsz, 3, w_skip), dtype=dt),
            "canon_bq_cache": [jnp.zeros((bsz, 3, d_attn), dtype=dt) for _ in range(n_tot)],
            "canon_bk_cache": [jnp.zeros((bsz, 3, dk), dtype=dt) for dk in kv_dims],
            "canon_bv_cache": [jnp.zeros((bsz, 3, dk), dtype=dt) for dk in kv_dims],
            "canon_d_cache": [jnp.zeros((bsz, 3, d_mlp), dtype=dt) for _ in range(n_tot)],
            "canon_e0_cache": jnp.zeros((bsz, 3, d_x0), dtype=dt),
            "canon_e7_cache": jnp.zeros((bsz, 3, d_l7), dtype=dt),
        }

    return _baseline_step, _carry_step, _init_carry


# ==============================================================================
# Wave 145 Full Autopsy (`5-Bucket`, `R_PR`, `8H` Shift Sums, `Walsh-m4`, & `γ(h)`)
# ==============================================================================
def _w145_autopsy_scan_chunk(
    chunk_inputs: tuple[Any, ...],
    ro_h: dict[str, Any],
    inv_grid: Any,
    meta: tuple[int, int, float, bool],
) -> tuple[Any, Any, Any, Any]:
    """Chunk autopsy for Wave 145 (`flat_homodyne` + optional Born sharpness + `4H/8H CPLM` + `Walsh`, `4` args)."""
    z1c, sc, dc, gsc, yc, gc, g5c, kpc, hitc, al_bar_c, al_wh_c, tkc = chunk_inputs
    v_valid, v_pad, bf_val, use_sharp = int(meta[0]), int(meta[1]), float(meta[2]), bool(meta[3])
    ch = int(z1c.shape[0])
    rows_c = jnp.arange(ch, dtype=jnp.int32)
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    p_v = compute_wave145_sharp_vocab_probs_chunk_jax(z1c, sc, dc, gsc if use_sharp else None, ro_h, v_valid, bf_val)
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
    nll_v = jnp.where(valid, -jnp.log(pv_y), 0.0)
    nll_m = jnp.where(valid, -jnp.log(pm_y), 0.0)
    nll_wh = jnp.where(valid, -jnp.log(pwh_y), 0.0)

    rank = 1 + jnp.sum(jnp.where(c_mask[None, :], (p_mix > pm_y[:, None]).astype(jnp.int32), 0), axis=-1)
    ms = (
        valid & (rank == 1),
        valid & (rank >= 2) & (rank <= 5),
        valid & (rank >= 6) & (rank <= 50),
        valid & (rank >= 51) & (rank <= 1000),
        valid & (rank > 1000),
    )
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


def _w145_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: tuple[Any, ...],
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    spec: Wave145Spec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 145 batch autopsy kernel summing duplicate `8H` shifts cleanly (`8` args)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_can = lut_dev[xb] if lut_dev is not None else xb
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, "engram4_x0_l2")
    sp_sum = gather_wave140_sparse_features_jax(sp_i, hs_all)
    _, xc_n, _, (s_1d, d_1d, g_sharp), (g4, _, g1_st, g1m_st) = forward_trunk_w145_jax(hw_i, sp_sum, xb, model_cfg, spec, True)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum, hh_sum = jnp.sum(xc_f, axis=0), jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)
    g4_f = g4.reshape(-1, 4).astype(jnp.float32)
    gate_mom = jnp.concatenate((jnp.sum(g4_f, axis=0), jnp.sum(g4_f * g4_f, axis=0)))
    use_sharp = g_sharp is not None
    gs_f = g_sharp.reshape(-1).astype(jnp.float32) if use_sharp else jnp.zeros((bsz * seq_t,), dtype=jnp.float32)
    sharp_mom = jnp.stack((jnp.sum(gs_f), jnp.sum(gs_f * gs_f), jnp.min(gs_f), jnp.max(gs_f)))

    shifts = spec.copy_shifts
    h_cp = len(shifts)
    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave145_cplm_qk_and_gates_jax(xc_n, doc_ids, hw_i["copy_head"], shifts)
    _, g_eff, (al_bar, al_wh, kappa_tok, in_ctx) = compute_wave145_full_copy_probs_jax(
        (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_dev, hw_i["copy_head"], int(spec.walsh_max_order),
    )
    # Sum across duplicate shifts (crucial for 8H (0,0,1,1,2,2,3,3)!) so g0+g1+g2+g3+g_wh == g_tot
    g_by_sh = {sh: jnp.zeros_like(g_eff) for sh in (0, 1, 2, 3)}
    for idx_s, sh in enumerate(shifts):
        g_by_sh[int(sh)] = g_by_sh[int(sh)] + g_eff * w_simp[:, :, idx_s]
    g5 = jnp.stack((g_by_sh[0], g_by_sh[1], g_by_sh[2], g_by_sh[3], g_eff * w_simp[:, :, h_cp]), axis=-1)

    n_tok = bsz * seq_t
    ch = min(WAVE145_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE145_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    tk_b = jnp.broadcast_to(xb[:, None, :].astype(jnp.int32), (bsz, seq_t, seq_t)).reshape(n_ch, ch, seq_t)
    ch_meta = (v_valid, v_pad, bf_val, use_sharp)

    def _scan(acc: tuple[Any, ...], xs: tuple[Any, ...]) -> tuple[tuple[Any, ...], None]:
        tn, bc, bn, st = _w145_autopsy_scan_chunk(xs, hw_i["readout"], inv_grid, ch_meta)
        ns = acc[3].at[:5].add(st[:5]).at[5].set(jnp.maximum(acc[3][5], st[5])).at[6:].add(st[6:])
        return (acc[0] + tn, acc[1] + bc, acc[2] + bn, ns), None

    init_acc = (jnp.zeros((int(inv_grid.shape[0]),), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((16,), dtype=jnp.float32))
    out, _ = jax.lax.scan(
        _scan, init_acc,
        (xc_n.reshape(n_ch, ch, d_ri), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), gs_f.reshape(n_ch, ch),
         yb.reshape(n_ch, ch).astype(jnp.int32), g_eff.reshape(n_ch, ch), g5.reshape(n_ch, ch, 5),
         kappa_tok.reshape(n_ch, ch), in_ctx.reshape(n_ch, ch), al_bar.reshape(n_ch, ch, seq_t), al_wh.reshape(n_ch, ch, seq_t), tk_b),
    )
    return out[0], out[1], out[2], out[3], h_sum, hh_sum, gate_mom, g1_st, g1m_st, sharp_mom


def _arr_rms(arr: Any) -> float:
    a = np.asarray(arr, dtype=np.float32)
    return round(float(np.sqrt(np.mean(a * a))), 6)


def run_wave145_full_autopsy(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave145Spec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run Wave 145 full autopsy (`5-Bucket`, `R_PR`, `W_e0/e2/e7`, `Canon-Cq/Ck`, `Walsh a^2`, & `γ(h)`, `6` args)."""
    calib_spec, spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave145_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: tuple[Any, ...], xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w145_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot, gm_tot = np.zeros((16,), dtype=np.float64), np.zeros((8,), dtype=np.float64)
    sh_sum, sh_sq, sh_lo, sh_hi = 0.0, 0.0, 99.0, -99.0
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    g1_m, g1_s = np.zeros((n_l,), dtype=np.float64), np.zeros((n_l,), dtype=np.float64)
    g1_lo, g1_hi = np.full((n_l,), 99.0, dtype=np.float64), np.full((n_l,), -99.0, dtype=np.float64)
    gm_m, gm_s = np.zeros((n_l,), dtype=np.float64), np.zeros((n_l,), dtype=np.float64)
    gm_lo, gm_hi = np.full((n_l,), 99.0, dtype=np.float64), np.full((n_l,), -99.0, dtype=np.float64)
    n_h_tok, n_batches = 0, 0

    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs, gmom, g1s, g1ms, smom = _autopsy_batch(hw, sparse_table, xb, yb)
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
        sm_np = np.asarray(smom, dtype=np.float64)
        sh_sum += float(sm_np[0])
        sh_sq += float(sm_np[1])
        sh_lo = min(sh_lo, float(sm_np[2]))
        sh_hi = max(sh_hi, float(sm_np[3]))
        g1_np, g1m_np = np.asarray(g1s, dtype=np.float64), np.asarray(g1ms, dtype=np.float64)
        g1_m += g1_np[:, 0]
        g1_s += g1_np[:, 1]
        g1_lo = np.minimum(g1_lo, g1_np[:, 2])
        g1_hi = np.maximum(g1_hi, g1_np[:, 3])
        gm_m += g1m_np[:, 0]
        gm_s += g1m_np[:, 1]
        gm_lo = np.minimum(gm_lo, g1m_np[:, 2])
        gm_hi = np.maximum(gm_hi, g1m_np[:, 3])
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
    r_pr = (float(np.trace(cov)) ** 2) / max(float(np.sum(cov * cov)), 1.0e-12)

    lx0 = np.asarray(params["sparse_gate"]["in_lambda"], dtype=np.float64)
    ll2 = np.asarray(params["engram_l2_gate"]["in_lambda"], dtype=np.float64)
    ll7 = np.asarray(params["engram_l7_gate"]["in_lambda"], dtype=np.float64)
    if str(spec.engram_mode) == "fullproj_3depth":
        lams4 = [float(lx0[0]), float(ll7[0]), float(ll7[1]), float(ll2[0])]
    else:
        lams4 = [float(lx0[0]), float(lx0[1]), float(ll7[0]), float(ll2[0])]

    order_stats: dict[str, float] = {}
    for i, nm in enumerate(WAVE141_ORDER_NAMES_4):
        mg = float(gm_tot[i] / float(max(1, n_h_tok)))
        sg = math.sqrt(max(0.0, float(gm_tot[4 + i] / float(max(1, n_h_tok))) - mg * mg))
        order_stats[f"in_lambda_{nm}"] = round(lams4[i], 5)
        order_stats[f"mean_g_{nm}"] = round(mg, 5)
        order_stats[f"std_g_{nm}"] = round(sg, 5)

    sh_mean = sh_sum / float(max(1, n_h_tok))
    sh_std = math.sqrt(max(0.0, sh_sq / float(max(1, n_h_tok)) - sh_mean * sh_mean))
    nb = float(max(1, n_batches))
    canon_stats = dict(compute_wave141_canon_abcde_weight_stats(params))
    for k_top in ("canon_e7",):
        if k_top in params:
            w_arr = np.asarray(params[k_top], dtype=np.float32)
            canon_stats[f"{k_top}_lag13_rms"] = round(float(np.sqrt(np.mean(w_arr[1:] * w_arr[1:]))), 6)
            canon_stats[f"{k_top}_w0_rms"] = round(float(np.sqrt(np.mean(w_arr[0] * w_arr[0]))), 6)
    cp_p = params["copy_head"]
    for ck in ("canon_cq", "canon_ck"):
        if ck in cp_p:
            wc = np.asarray(cp_p[ck], dtype=np.float32)
            canon_stats[f"{ck}_lag13_rms"] = round(float(np.sqrt(np.mean(wc[1:] * wc[1:]))), 6)
            canon_stats[f"{ck}_w0_rms"] = round(float(np.sqrt(np.mean(wc[0] * wc[0]))), 6)

    walsh_a_sq = [round(float(v * v), 4) for v in np.asarray(cp_p["walsh_a_raw"], dtype=np.float64)] if "walsh_a_raw" in cp_p else []
    param_rms = compute_wave142_param_rms_breakdown(params, partition_wave145_jax_params(params, model_cfg))
    rank_buckets = {
        nm: {"token_frac": round(float(bc_tot[i] / tok_tot), 5), "mean_nll": round(float(bn_tot[i] / max(1.0, bc_tot[i])), 5),
             "ce_contrib": round(float(bn_tot[i] / tok_tot), 5)}
        for i, nm in enumerate(WAVE131_5BUCKET_NAMES)
    }
    top1_pct, top5_pct = 100.0 * float(bc_tot[0] / tok_tot), 100.0 * float((bc_tot[0] + bc_tot[1]) / tok_tot)
    mean_p_max_pct, n_hits = 100.0 * float(st_tot[6] / tok_tot), max(1.0, float(st_tot[3]))
    vocab_only_ce = float(st_tot[0] / tok_tot)
    c_v = float(cp_p["purity_c_raw"]) if "purity_c_raw" in cp_p else 0.0
    rho_val = (c_v * c_v) / (1.0 + c_v * c_v)

    return {
        "val_ce_t1": round(val_ce_t1, 6), "vocab_only_ce": round(vocab_only_ce, 6),
        "cplm_ce_gain_mnats": round((vocab_only_ce - val_ce_t1) * 1000.0, 2),
        "engram_mode": str(spec.engram_mode), "cplm_num_heads": int(spec.cplm_num_heads),
        "enable_canon_cplm": bool(spec.enable_canon_cplm), "walsh_max_order": int(spec.walsh_max_order),
        "enable_g1_mlp": bool(spec.enable_g1_mlp), "enable_born_sharpness": bool(spec.enable_born_sharpness),
        "engram_x0_proj_rms": _arr_rms(params["engram_x0_proj"]) if "engram_x0_proj" in params else 0.0,
        "engram_l2_proj_rms": _arr_rms(params["engram_l2_proj"]) if "engram_l2_proj" in params else 0.0,
        "engram_l7_proj_rms": _arr_rms(params["engram_l7_proj"]) if "engram_l7_proj" in params else 0.0,
        "walsh_a_sq": walsh_a_sq,
        "born_sharp_gamma_mean": round(sh_mean, 5), "born_sharp_gamma_std": round(sh_std, 5),
        "born_sharp_gamma_min": round(sh_lo if bool(spec.enable_born_sharpness) else 0.0, 5),
        "born_sharp_gamma_max": round(sh_hi if bool(spec.enable_born_sharpness) else 0.0, 5),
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
        **order_stats, **probe_wave140_sparse_rms(sparse_table, "engram4_x0_l2"),
        "param_rms_breakdown": param_rms,
        "canon_weight_stats": canon_stats,
        "g1_gate_per_layer": _format_layer_gate_stats(g1_m, g1_s, g1_lo, g1_hi, nb),
        "g1_mlp_gate_per_layer": _format_layer_gate_stats(gm_m, gm_s, gm_lo, gm_hi, nb),
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE145_EVAL_CHUNK_TOKENS",
    "make_wave145_tpu_eval_fns",
    "run_wave145_full_autopsy",
]
