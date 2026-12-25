r"""Wave 140 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv` w/ `Canon-k4` & Dual-View Carry) & Full Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave140_tpu_eval_fns`)**:
  - Certifies `Canon-A/C/E` (`k=4` causal depthwise convs with `(B, 3, d)` boundary activation caches reusing
    `prev_doc3`, `< 1 MB` total), `Dual-View 6×128d` Multi-Hash Engram (`bi_raw + bi_canon + tri + 4g + skip_raw +
    skip_canon` reusing `prev_tok3`), and `N1` RMS-invariant fusion directly on TPU in BOTH `baseline` and
    `carry_kv` (reporting exact `pos 0..255` vs `pos 256..2047` via `evaluate_wave139_official_10m_tpu`).
- **5-Bucket Target-Rank CE + $R_{\text{PR}}$ + `Canon-A/C/E` RMS + Dual-View 6-Order Autopsy (`run_wave140_full_autopsy`)**:
  - Reports 5-bucket Rank-CE, `Top5−Top1`, $R_{\text{PR}}$, `CPLM`, all `6` per-order `in_lambda`, `mean ± std(g)`,
    `sp_rms`, and final `w[1..3]` RMS at `Canon-A`, `Canon-C`, and `Canon-E`.

Why It Was Built & Provenance (`Wave 140` / `EXPERIMENT_PLAN_159.md` / Rules 1–9):
- Composes frozen Wave 128–139 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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
from qdlblocks_jax.wave131_eval_and_autopsy import WAVE131_5BUCKET_NAMES
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
)
from qdlblocks_jax.wave134_eval_and_autopsy import (
    WAVE134_EVAL_CHUNK_TOKENS,
    _w134_autopsy_scan_chunk,
    _w134_carry_cplm_alpha_jax,
)
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave139_eval_and_autopsy import (
    WAVE139_EARLY_CHUNK_POS_CUTOFF,
    _blended_chunk_nll_top1_and_pos_jax,
)
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    Wave140Spec,
    _apply_stage_scales_concat_jax,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    compute_wave140_canon_weight_stats,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    forward_trunk_w140_jax,
    gather_wave140_sparse_features_jax,
    prepare_wave140_step_weights,
    probe_wave140_sparse_rms,
    resolve_wave140_sparse_dims,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_159.md Section 2
# ==============================================================================
WAVE140_EVAL_CHUNK_TOKENS: int = WAVE134_EVAL_CHUNK_TOKENS
WAVE140_ORDER_NAMES_6: tuple[str, ...] = ("bi_raw", "bi_canon", "tri", "4g", "skip_raw", "skip_canon")


def _w140_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: tuple[Any, ...],
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave140Spec],
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Wave 140 continuous `carry_kv` step with `Canon-A/C/E` `(B,3,d)` caches & `dual6` `prev_tok3` (`8` args)."""
    cfg, calib_spec, spec = cfg_specs
    v134 = spec.to_w137_spec().to_w134_spec()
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
    sp_mode = str(spec.sparse_mode)
    is_dual6 = sp_mode == "dual6_x0_l2"
    dims = resolve_wave140_sparse_dims(d_ri, sp_mode)
    k_st = 3 if is_dual6 else 2
    dims_x0, dims_l2 = dims[:k_st], dims[k_st:]
    w_x0 = int(sum(dims_x0))

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    p_tok3_raw, p_doc3 = carry["prev_tok3"], carry["prev_doc3"]
    x_can = case_lut[xb] if case_lut is not None else xb
    p_tok3_can = case_lut[p_tok3_raw] if case_lut is not None else p_tok3_raw
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, sp_mode, (p_tok3_raw, p_tok3_can, p_doc3))
    sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0_base.dtype
    sc_x0, _, _ = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
    sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, dims_x0, dt)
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
    has_canon = bool(spec.enable_canon)
    x, n_half, enc_states = x0, n_tot // 2, []
    new_kc, new_vc, new_dc = [], [], []
    new_ca, new_cc = [], []
    new_ce = carry.get("canon_e_cache")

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
        if has_canon and "canon_a" in blk_w:
            h_a = apply_wave140_causal_canon_k4_jax(h, doc_ids, blk_w["canon_a"], (carry["canon_a_cache"][idx_l], p_doc3))
            new_ca.append(h[:, -3:, :])
        else:
            h_a = h
        gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

        if "q_proj_real" in blk_w and "kv_proj_real" in blk_w:
            n_kv = int(blk_w["kv_proj_real"].shape[1]) // d_real
            rep = n_h // n_kv
            q = _jmm(h_a, blk_w["q_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
            kv = _jmm(h_a, blk_w["kv_proj_real"].reshape(2 * n_kv * d_real, d_ri).T).astype(dt).reshape(bsz, seq_t, 2, n_kv, d_real)
            k_kv = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(kv[:, :, 0], 1, 2)), cos_4d, sin_4d)
            k = jnp.repeat(k_kv, rep, axis=1)
            v_t = jnp.repeat(kv[:, :, 1], rep, axis=2)
        else:
            qkv = _jmm(h_a, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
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
        h_mlp = _complex_rms_norm_jax(x)
        if has_canon and "canon_c" in blk_w:
            h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"], (carry["canon_c_cache"][idx_l], p_doc3))
            new_cc.append(h_mlp[:, -3:, :])
        else:
            h_m = h_mlp
        z_r = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], "bf16")
        x = x + float(b109.resid_scale) * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt), mlp_w["w_down_real"], "bf16")

        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            prev_ce = (carry["canon_e_cache"], p_doc3) if (has_canon and "canon_e" in hoisted_w) else None
            x, _, _, sp_pre = apply_wave140_l2_engram_inject_jax(
                x, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")),
                (dims_l2, w_x0, bool(spec.norm_invar_fusion)), prev_ce,
            )
            if has_canon and "canon_e" in hoisted_w:
                new_ce = sp_pre[:, -3:, :]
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
    next_carry: dict[str, Any] = {
        "doc_offset": doc_ids[:, -1:], "prev_tok3": xb[:, -3:], "prev_doc3": doc_ids[:, -3:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd, "copy_prev_k_hi": n_chi,
    }
    if has_canon:
        next_carry["canon_a_cache"] = new_ca
        next_carry["canon_c_cache"] = new_cc
        next_carry["canon_e_cache"] = new_ce
    return nll_c, hits_c, enll_c, etok_c, next_carry


def make_wave140_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave140Spec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` with `pos 0..255` split & `Canon-k4` carry (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    v134 = spec.to_w137_spec().to_w134_spec()
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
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
    sp_mode = str(spec.sparse_mode)
    dims = resolve_wave140_sparse_dims(d_ri, sp_mode)
    d_l2 = int(sum(dims[3:] if sp_mode == "dual6_x0_l2" else dims[2:]))

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: tuple[Any, ...], aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any, Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_can = lut_dev[xb] if lut_dev is not None else xb
        hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, sp_mode)
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs_all)
        xc_norm, _, ctrl, _ = forward_trunk_w140_jax(hoisted_w, sp_sum, xb, cfg, spec, True)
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
        return _w140_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, spec))

    def _init_carry(bsz: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        c_dict: dict[str, Any] = {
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
        if bool(spec.enable_canon):
            c_dict["canon_a_cache"] = [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)]
            c_dict["canon_c_cache"] = [jnp.zeros((bsz, 3, d_ri), dtype=dt) for _ in range(n_tot)]
            c_dict["canon_e_cache"] = jnp.zeros((bsz, 3, d_l2), dtype=dt)
        return c_dict

    return _baseline_step, _carry_step, _init_carry


# ==============================================================================
# Wave 140 5-Bucket Rank CE + R_PR + Canon-k4 & Dual-View 6-Order Autopsy
# ==============================================================================
def _w140_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: tuple[Any, ...],
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    spec: Wave140Spec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 140 batch autopsy kernel (`8` args <= 8)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    v134 = spec.to_w137_spec().to_w134_spec()
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_can = lut_dev[xb] if lut_dev is not None else xb
    hs_all = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, sp_rows, str(spec.sparse_mode))
    sp_sum = gather_wave140_sparse_features_jax(sp_i, hs_all)
    xc_n, _, (s_1d, d_1d), (g6, _) = forward_trunk_w140_jax(hw_i, sp_sum, xb, model_cfg, spec, True)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum = jnp.sum(xc_f, axis=0)
    hh_sum = jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)
    g6_f = g6.reshape(-1, 6).astype(jnp.float32)
    gate_mom = jnp.concatenate((jnp.sum(g6_f, axis=0), jnp.sum(g6_f * g6_f, axis=0)))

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
    ch = min(WAVE140_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE140_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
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
    return out[0], out[1], out[2], out[3], h_sum, hh_sum, gate_mom


def run_wave140_full_autopsy(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave140Spec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run Wave 140 5-bucket Rank CE, $R_{\\text{PR}}$, `Canon-A/C/E` RMS, & 6-order gate autopsy (`6` args)."""
    calib_spec, spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, bos_id, sp_rows, v_valid = 2 * int(b109.d_c), int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave140_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: tuple[Any, ...], xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w140_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot, gm_tot = np.zeros((16,), dtype=np.float64), np.zeros((12,), dtype=np.float64)
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    n_h_tok = 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs, gmom = _autopsy_batch(hw, sparse_table, xb, yb)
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

    lx0 = np.asarray(params["sparse_gate"]["in_lambda"], dtype=np.float64)
    ll2 = np.asarray(params["engram_l2_gate"]["in_lambda"], dtype=np.float64)
    if str(spec.sparse_mode) == "dual6_x0_l2":
        lams6 = [float(lx0[0]), float(lx0[1]), float(lx0[2]), float(ll2[0]), float(ll2[1]), float(ll2[2])]
    else:
        lams6 = [0.0, float(lx0[0]), float(lx0[1]), float(ll2[0]), 0.0, float(ll2[1])]

    order_stats: dict[str, float] = {}
    for i, nm in enumerate(WAVE140_ORDER_NAMES_6):
        mg = float(gm_tot[i] / float(max(1, n_h_tok)))
        sg = math.sqrt(max(0.0, float(gm_tot[6 + i] / float(max(1, n_h_tok))) - mg * mg))
        order_stats[f"in_lambda_{nm}"] = round(lams6[i], 5)
        order_stats[f"mean_g_{nm}"] = round(mg, 5)
        order_stats[f"std_g_{nm}"] = round(sg, 5)

    sp_rms_info = probe_wave140_sparse_rms(sparse_table, str(spec.sparse_mode))
    canon_stats = compute_wave140_canon_weight_stats(params)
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
        "sparse_mode": str(spec.sparse_mode), "norm_invar_fusion": bool(spec.norm_invar_fusion),
        "enable_canon": bool(spec.enable_canon), "anvil_wd_mode": str(spec.anvil_wd_mode),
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
        **order_stats, **sp_rms_info, "canon_weight_stats": canon_stats,
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE140_EVAL_CHUNK_TOKENS",
    "WAVE140_ORDER_NAMES_6",
    "make_wave140_tpu_eval_fns",
    "run_wave140_full_autopsy",
]
