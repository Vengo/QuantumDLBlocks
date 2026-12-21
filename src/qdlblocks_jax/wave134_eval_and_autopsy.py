r"""Wave 134 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv`) & 5-Bucket / `4H (0,1,2,3) + Walsh` Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave134_tpu_eval_fns`)**:
  - Certifies `4H (0, 1, 2, 3)` (or `3H (0, 1, 2)` fallback) multi-offset `CPLM` + dedicated `128`-D Walsh Exact-ID Head
    + Walsh Token-Level Purity in BOTH `baseline` (`B=4, T=2048`) and `carry_kv` (`B=4, T=2048` continuous KV + `2`-tok
    sparse carry + `2048`-tok rolling `CPLM` + Walsh carry with `< 1e-5` `2×128` vs `1×256` chunk parity!).
- **5-Bucket Target-Rank CE + $R_{\text{PR}}$ + `mean_g_0..3` / `mean_g_wh` Autopsy (`run_wave134_5bucket_and_4h_autopsy`)**:
  - Reports 5-bucket Target-Rank CE (`Rank 1`, `Ranks 2–5`, `Ranks 6–50`, `Ranks 51–1000`, `>1000`), `Top-5 − Top-1`,
    final-layer hidden $R_{\text{PR}}$, per-shift gate means `mean_g_0`, `mean_g_1`, `mean_g_2`, `mean_g_3`, `mean_g_wh`,
    `mean_kappa_tok`, `learned_rho`, `copy_hit_nll_savings`, `wh_hit_nll_savings`, `T_opt`, and `calib_bleed_mnats`.

Why It Was Built & Provenance (`Wave 134` / `EXPERIMENT_PLAN_153.md` / Rules 1–9):
- Composes frozen Wave 128–133 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
"""

from __future__ import annotations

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
    _forward_trunk_w128_jax,
    compute_wave128_sign_hashes_jax,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import WAVE130_TEMP_GRID, Wave130CalibSpec
from qdlblocks_jax.wave131_eval_and_autopsy import (
    WAVE131_5BUCKET_NAMES,
    _blended_chunk_nll_and_top1_jax,
    _compute_flat_vocab_probs_chunk_jax,
)
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    compute_walsh_exact_id_alpha_jax,
    compute_walsh_token_purity_jax,
    prepare_wave133_step_weights,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    Wave134VariantSpec,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_153.md Section 3
# ==============================================================================
WAVE134_EVAL_CHUNK_TOKENS: int = 128


def _w134_carry_cplm_alpha_jax(
    xc_norm: Any,
    xb: Any,
    doc_ids: Any,
    carry: dict[str, Any],
    copy_w: dict[str, Any],
    wh_book: Any | None,
    var_spec: Wave134VariantSpec,
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any], Any]:
    """Rolling `2048`-tok `4H (0,1,2,3) + Walsh + Purity` carry (`<1e-5` `2×128` vs `1×256` chunk parity, `7` args)."""
    bsz, seq_t = xb.shape
    h_cp = int(var_spec.cplm_num_heads)
    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), last3_hi = compute_wave134_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, copy_w, var_spec, (carry["copy_prev_k_hi"], carry["copy_doc_cache"][:, -3:])
    )
    qh_b, kh_b = jnp.swapaxes(q_h, 1, 2), jnp.swapaxes(k_h, 1, 2)
    k_cp_all = jnp.concatenate((carry["copy_k_cache"], kh_b), axis=2)
    t_cp_all = jnp.concatenate((carry["copy_tok_cache"], xb.astype(jnp.int32)), axis=1)
    d_cp_all = jnp.concatenate((carry["copy_doc_cache"], doc_ids), axis=1)
    c_prev = int(carry["copy_k_cache"].shape[2])

    r_cp = jnp.matmul(qh_b, jnp.swapaxes(k_cp_all, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r_cp * (1.0 + r_cp)
    s_cp = u_aa * u_aa
    s2_cp = s_cp * s_cp
    q_pos = c_prev + jnp.arange(seq_t, dtype=jnp.int32)[:, None]
    k_pos = jnp.arange(c_prev + seq_t, dtype=jnp.int32)[None, :]
    v_cp = (k_pos < q_pos) & ((q_pos - k_pos) <= WAVE128_CARRY_KV_GLOBAL_CAP) & (doc_ids[:, :, None] == d_cp_all[:, None, :])
    w_cp = jnp.where(v_cp[:, None, :, :], s2_cp + gam_h.reshape(1, h_cp, 1, 1) * (s2_cp * s2_cp), 0.0)
    al_h = w_cp / jnp.maximum(jnp.sum(w_cp, axis=-1, keepdims=True) + eps_h.reshape(1, h_cp, 1, 1), WAVE103_SAFE_DIV_FLOOR)

    alpha_bar = jnp.zeros((bsz, seq_t, c_prev + seq_t), dtype=jnp.float32)
    for hi_i in range(h_cp):
        alpha_bar = alpha_bar + w_simp[:, :, hi_i, None] * al_h[:, hi_i]
    if bool(var_spec.enable_walsh_head) and wh_book is not None:
        al_wh = compute_walsh_exact_id_alpha_jax(
            (xb, doc_ids), (t_cp_all, d_cp_all), v_cp, wh_book, copy_w,
            (carry["copy_tok_cache"][:, -2:], carry["copy_doc_cache"][:, -2:]),
        )
        alpha_bar = alpha_bar + w_simp[:, :, h_cp, None] * al_wh

    if bool(var_spec.enable_walsh_purity) and wh_book is not None and "purity_c_raw" in copy_w:
        g_eff, kappa_tok, _ = compute_walsh_token_purity_jax(alpha_bar, t_cp_all, wh_book, g_tot, copy_w["purity_c_raw"])
    else:
        g_eff, kappa_tok = g_tot, jnp.ones((bsz, seq_t), dtype=jnp.float32)
    return (g_eff, alpha_bar, t_cp_all), (k_cp_all[:, :, -c_prev:, :], t_cp_all[:, -c_prev:], d_cp_all[:, -c_prev:], last3_hi), kappa_tok


def _w134_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: Any,
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave134VariantSpec],
) -> tuple[Any, Any, dict[str, Any]]:
    """Wave 134 continuous `carry_kv` + `4H (0,1,2,3) + Walsh + Purity` step (`8` args <= 8)."""
    cfg, calib_spec, var_spec = cfg_specs
    case_lut, wh_book = aux_tables
    w125 = cfg.base.base
    w124 = w125.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real, d_rot = d_attn // n_h, d_attn // (2 * n_h)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(rc.vocab_size)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    ro_h = hoisted_w["readout"]

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    x_hash = case_lut[xb] if case_lut is not None else xb
    p_tok2_h = case_lut[carry["prev_tok2"]] if case_lut is not None else carry["prev_tok2"]
    h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows, (p_tok2_h, carry["prev_doc2"]))
    sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    if sp_rows > 0:
        x0 = _complex_rms_norm_jax(x0 + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))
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
        qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, 2 * d_c).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])
        if ve_l is not None and "ve_gate" in blk_w:
            vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
            v = blk_w["sa_lambdas"][0].astype(dt) * v + blk_w["sa_lambdas"][1].astype(dt) * (ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real) * vg)
        q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
        k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k, 1, 2)), cos_4d, sin_4d)
        v = jnp.swapaxes(v, 1, 2)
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
        if idx_l < n_half:
            enc_states.append(x)
    if sp_rows > 0:
        x = x + sp_sc["out_lambda"].astype(dt) * sp_sum.astype(dt)

    h_f = _complex_rms_norm_jax(x).astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)).astype(dt)
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), dt == jnp.float32)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, dt == jnp.float32))).reshape(-1)

    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    cp_bundle, (n_ck, n_ct, n_cd, n_chi), _ = _w134_carry_cplm_alpha_jax(
        xc_norm, xb, doc_ids, carry, hoisted_w["copy_head"], wh_book, var_spec
    )
    nll_c, hits_c = _blended_chunk_nll_and_top1_jax(xc_norm, yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val))
    next_carry = {
        "doc_offset": doc_ids[:, -1:], "prev_tok2": xb[:, -2:], "prev_doc2": doc_ids[:, -2:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd, "copy_prev_k_hi": n_chi,
    }
    return nll_c, hits_c, next_carry


def make_wave134_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave134VariantSpec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` for Wave 134 `4H (0,1,2,3) + Walsh` (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    win_sched = resolve_wave109_window_schedule(int(b109.num_layers), b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    h_cp, d_cp = int(var_spec.cplm_num_heads), int(var_spec.d_copy)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if (bool(b109.bfloat16_weights) and HAS_JAX) else (jnp.float32 if HAS_JAX else None)
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_hash = lut_dev[xb] if lut_dev is not None else xb
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        xc_norm, _, ctrl = _forward_trunk_w128_jax(hoisted_w, sp_sum, xb, cfg, True)
        q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_norm, doc_ids, hoisted_w["copy_head"], var_spec)
        _, g_eff, (al_bar, _, _, _) = compute_wave134_full_copy_probs_jax(
            (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
            (g_tot, w_simp, gam_h, eps_h), wh_dev, hoisted_w["copy_head"], var_spec,
        )
        return _blended_chunk_nll_and_top1_jax(xc_norm, yb, hoisted_w["readout"], ctrl, (g_eff, al_bar, xb.astype(jnp.int32)), (v_valid, bf_val))

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w134_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, var_spec))

    def _init_carry(bsz: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return {
            "doc_offset": jnp.zeros((bsz, 1), dtype=jnp.int32),
            "prev_tok2": jnp.zeros((bsz, 2), dtype=jnp.int32),
            "prev_doc2": jnp.full((bsz, 2), -1, dtype=jnp.int32),
            "k_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "v_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "d_cache": [jnp.full((bsz, cl), -1, dtype=jnp.int32) for cl in carry_lens],
            "copy_k_cache": jnp.zeros((bsz, h_cp, WAVE128_CARRY_KV_GLOBAL_CAP, d_cp), dtype=dt),
            "copy_tok_cache": jnp.zeros((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), dtype=jnp.int32),
            "copy_doc_cache": jnp.full((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), -1, dtype=jnp.int32),
            "copy_prev_k_hi": jnp.zeros((bsz, h_cp, 3, d_cp // 2), dtype=dt),
        }

    return _baseline_step, _carry_step, _init_carry


# ==============================================================================
# Wave 134 5-Bucket Rank CE + $R_{\text{PR}}$ + `mean_g_0..3` / `mean_g_wh` Autopsy
# ==============================================================================
def _w134_autopsy_scan_chunk(
    chunk_inputs: tuple[Any, ...],
    ro_h: dict[str, Any],
    inv_grid: Any,
    meta: tuple[int, int, float],
) -> tuple[Any, Any, Any, Any]:
    """Top-level pure chunk kernel for 5-bucket Rank CE, `T`-grid NLL, & `g_0..3`/`g_wh` stats (`4` args)."""
    zc, sc, dc, yc, gc, g5c, kpc, hitc, al_bar_c, al_wh_c, tkc = chunk_inputs
    v_valid, v_pad, bf_val = int(meta[0]), int(meta[1]), float(meta[2])
    ch = int(zc.shape[0])
    rows_c = jnp.arange(ch, dtype=jnp.int32)
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    p_v = _compute_flat_vocab_probs_chunk_jax(zc, sc, dc, ro_h, v_valid, bf_val)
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
    m1 = valid & (rank == 1)
    m2 = valid & (rank >= 2) & (rank <= 5)
    m3 = valid & (rank >= 6) & (rank <= 50)
    m4 = valid & (rank >= 51) & (rank <= 1000)
    m5 = valid & (rank > 1000)
    bc_v = jnp.stack([jnp.sum(m1), jnp.sum(m2), jnp.sum(m3), jnp.sum(m4), jnp.sum(m5)]).astype(jnp.float32)
    bn_v = jnp.stack([jnp.sum(jnp.where(m, nll_m, 0.0)) for m in (m1, m2, m3, m4, m5)])

    p_rel = jnp.where(c_mask[None, :], jnp.maximum(p_mix / p_max[:, None], 1.0e-30), 0.0)
    py_rel = jnp.maximum(pm_y / p_max, 1.0e-30)

    def _one_t(inv_t: Any) -> Any:
        qs = jnp.where(c_mask[None, :], p_rel ** inv_t, 0.0)
        zt = jnp.maximum(jnp.sum(qs, axis=-1), WAVE103_SAFE_DIV_FLOOR)
        return jnp.sum(jnp.where(valid, jnp.log(zt) - inv_t * jnp.log(py_rel), 0.0))

    tn = jax.lax.map(_one_t, inv_grid)
    hf, vf = (valid & hitc).astype(jnp.float32), valid.astype(jnp.float32)
    # 16 scalar stats: [0:nll_v, 1:nll_m_hit, 2:nll_v_hit, 3:n_hit, 4:sum_g, 5:max_g,
    # 6:sum_pmax, 7:n_tok, 8:sum_g0, 9:sum_g1, 10:sum_g2, 11:sum_g3, 12:sum_g_wh, 13:sum_kappa, 14:nll_wh_hit, 15:nll_wh_all]
    stats = jnp.stack([
        jnp.sum(nll_v * vf), jnp.sum(nll_m * hf), jnp.sum(nll_v * hf), jnp.sum(hf),
        jnp.sum(gc * vf), jnp.max(jnp.where(valid, gc, 0.0)), jnp.sum(p_max * vf), jnp.sum(vf),
        jnp.sum(g5c[:, 0] * vf), jnp.sum(g5c[:, 1] * vf), jnp.sum(g5c[:, 2] * vf), jnp.sum(g5c[:, 3] * vf),
        jnp.sum(g5c[:, 4] * vf), jnp.sum(kpc * vf), jnp.sum(nll_wh * hf), jnp.sum(nll_wh * vf),
    ])
    return tn, bc_v, bn_v, stats


def _w134_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: Any,
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    var_spec: Wave134VariantSpec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 134 batch autopsy kernel (`8` args <= 8, Rule 5 compliant)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_h = lut_dev[xb] if lut_dev is not None else xb
    h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_h, doc_ids, sp_rows)
    sp_sum = sp_i[h_bi] * s_bi[..., None] + sp_i[h_tri] * s_tri[..., None]
    xc_n, _, (s_1d, d_1d) = _forward_trunk_w128_jax(hw_i, sp_sum, xb, model_cfg, True)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum = jnp.sum(xc_f, axis=0)
    hh_sum = jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_n, doc_ids, hw_i["copy_head"], var_spec)
    _, g_eff, (al_bar, al_wh, kappa_tok, in_ctx) = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_dev, hw_i["copy_head"], var_spec,
    )
    # Map each configured shift explicitly into slots [shift=0, shift=1, shift=2, shift=3, walsh]
    shifts = tuple(int(s) for s in var_spec.copy_shifts)
    h_cp = len(shifts)
    z0 = jnp.zeros_like(g_eff)
    g_by_sh = {sh: g_eff * w_simp[:, :, idx_s] for idx_s, sh in enumerate(shifts)}
    g_wh = (g_eff * w_simp[:, :, h_cp]) if bool(var_spec.enable_walsh_head) else z0
    g5 = jnp.stack((g_by_sh.get(0, z0), g_by_sh.get(1, z0), g_by_sh.get(2, z0), g_by_sh.get(3, z0), g_wh), axis=-1)

    n_tok = bsz * seq_t
    ch = min(WAVE134_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE134_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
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
    return out[0], out[1], out[2], out[3], h_sum, hh_sum


def run_wave134_5bucket_and_4h_autopsy(
    params: dict[str, Any],
    sparse_table: Any,
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave134VariantSpec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run exact Wave 134 5-bucket Rank CE, $R_{\\text{PR}}$, `mean_g_0..3`, `mean_g_wh`, `kappa_tok`, & `rho` autopsy."""
    calib_spec, var_spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, bos_id, sp_rows, v_valid = 2 * int(b109.d_c), int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave133_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: Any, xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w134_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, var_spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot = np.zeros((16,), dtype=np.float64)
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    n_h_tok = 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs = _autopsy_batch(hw, sparse_table, xb, yb)
        t_tot += np.asarray(tn, dtype=np.float64)
        bc_tot += np.asarray(bc, dtype=np.float64)
        bn_tot += np.asarray(bn, dtype=np.float64)
        cs_np = np.asarray(cs, dtype=np.float64)
        st_tot[:5] += cs_np[:5]
        st_tot[5] = max(st_tot[5], cs_np[5])
        st_tot[6:] += cs_np[6:]
        h_tot += np.asarray(hs, dtype=np.float64)
        hh_tot += np.asarray(hhs, dtype=np.float64)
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

    rank_buckets = {
        nm: {
            "token_frac": round(float(bc_tot[i] / tok_tot), 5),
            "mean_nll": round(float(bn_tot[i] / max(1.0, bc_tot[i])), 5),
            "ce_contrib": round(float(bn_tot[i] / tok_tot), 5),
        }
        for i, nm in enumerate(WAVE131_5BUCKET_NAMES)
    }
    top1_pct = 100.0 * float(bc_tot[0] / tok_tot)
    top5_pct = 100.0 * float((bc_tot[0] + bc_tot[1]) / tok_tot)
    mean_p_max_pct = 100.0 * float(st_tot[6] / tok_tot)
    n_hits = max(1.0, float(st_tot[3]))
    vocab_only_ce = float(st_tot[0] / tok_tot)
    rho_val = 0.0
    if bool(var_spec.enable_walsh_purity) and "purity_c_raw" in params["copy_head"]:
        c_v = float(params["copy_head"]["purity_c_raw"])
        rho_val = (c_v * c_v) / (1.0 + c_v * c_v)

    return {
        "val_ce_t1": round(val_ce_t1, 6),
        "vocab_only_ce": round(vocab_only_ce, 6),
        "cplm_ce_gain_mnats": round((vocab_only_ce - val_ce_t1) * 1000.0, 2),
        "copy_shifts": list(var_spec.copy_shifts),
        "cplm_num_heads": int(var_spec.cplm_num_heads),
        "enable_walsh_head": bool(var_spec.enable_walsh_head),
        "enable_walsh_purity": bool(var_spec.enable_walsh_purity),
        "t_opt": round(t_opt, 5),
        "val_ce_topt": round(val_ce_topt, 6),
        "calib_bleed_mnats": round((val_ce_norm_t1 - val_ce_topt) * 1000.0, 2),
        "cplm_vac_mass_mnats": round((val_ce_t1 - val_ce_norm_t1) * 1000.0, 2),
        "top1_pct": round(top1_pct, 4),
        "top5_pct": round(top5_pct, 4),
        "top5_minus_top1_pct": round(top5_pct - top1_pct, 4),
        "mean_p_max_pct": round(mean_p_max_pct, 4),
        "ece_top1_pct": round(mean_p_max_pct - top1_pct, 4),
        "hidden_r_pr": round(r_pr, 3),
        "hidden_r_pr_norm": round(r_pr / float(d_ri), 5),
        "mean_g_tot": round(float(st_tot[4] / tok_tot), 5),
        "max_g_tot": round(float(st_tot[5]), 5),
        "mean_g_0": round(float(st_tot[8] / tok_tot), 5),
        "mean_g_1": round(float(st_tot[9] / tok_tot), 5),
        "mean_g_2": round(float(st_tot[10] / tok_tot), 5),
        "mean_g_3": round(float(st_tot[11] / tok_tot), 5),
        "mean_g_wh": round(float(st_tot[12] / tok_tot), 5),
        "mean_kappa_tok": round(float(st_tot[13] / tok_tot), 5),
        "learned_rho": round(rho_val, 5),
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE134_EVAL_CHUNK_TOKENS",
    "make_wave134_tpu_eval_fns",
    "run_wave134_5bucket_and_4h_autopsy",
]
