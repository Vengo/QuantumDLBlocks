r"""Wave 131 Exact Blended `CPLM` Official `10.49M` TPU Certifiers (`baseline` + `carry_kv`) & 5-Bucket / $R_{\text{PR}}$ Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave131_tpu_eval_fns`)**:
  - Certifies `CPLM` + `flat_homodyne` + optional case-insensitive `10M x 1024` sparse table directly on TPU
    in BOTH `baseline` (`B=4, T=2048`) and `carry_kv` (`B=4, T=2048` continuous KV + 2-token sparse carry +
    2048-token `CPLM` copy pointer carry with cross-chunk upper-32 induction shift!) with `0` forbidden ops.
- **5-Bucket Target-Rank CE + `Top-5 - Top-1` + Participation Ratio $R_{\text{PR}}$ + `CPLM` Hit Autopsy (`run_wave131_5bucket_and_pr_autopsy`)**:
  - Computes exact blended `p_mix(v) = (1 - g_t) * p_vocab(v) + g_t * p_copy(v)` over all `50,257` vocab tokens
    in `128`-token chunks:
    - 5-bucket Target-Rank CE (`Rank 1`, `Ranks 2-5`, `Ranks 6-50`, `Ranks 51-1000`, `>1000`) + `Top-5 - Top-1` gap.
    - Final-layer hidden-state Participation Ratio $R_{\text{PR}} = (\operatorname{Tr} C)^2 / \operatorname{Tr}(C^2)$.
    - Exact `CPLM` diagnostics: `mean_g_t`, `max_g_t`, `in_ctx_pct`, `copy_hit_nll_savings`, `vocab_only_ce` vs `blended_ce`.
    - Gate-G4 pure power-scaling `T_opt` (`(p / p_max)^(1/T)`, `0` `exp`/`softmax`/`logsumexp`).

Why It Was Built & Provenance (`Wave 131` / `EXPERIMENT_PLAN_150.md` / Rules 1–9):
- Composes Wave 128–131 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
)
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
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    WAVE130_TEMP_GRID,
    Wave130CalibSpec,
    _golden_refine_temperature_np,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_PROB_FLOOR,
    Wave131VariantSpec,
    compute_cplm_copy_probs_jax,
    compute_cplm_qk_and_gate_jax,
    prepare_wave131_step_weights,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_150.md Section 3
# ==============================================================================
WAVE131_EVAL_CHUNK_TOKENS: int = 128
WAVE131_5BUCKET_NAMES: tuple[str, ...] = ("rank_1", "rank_2_5", "rank_6_50", "rank_51_1000", "rank_gt_1000")


def _compute_flat_vocab_probs_chunk_jax(
    zc: Any, sc: Any, dc: Any, ro_h: dict[str, Any], v_valid: int, born_floor: float
) -> Any:
    """Compute exact normalized `flat_homodyne` probability matrix `(C, V_pad)` (`0` exp, `6` args)."""
    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_valid)
    r_v = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32)
    r_e = r_v + gamma_c * (r_v * r_v * r_v)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_e - dc[:, None])
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * jax.lax.rsqrt(u2_e)), 0.0)
    up_max = jnp.maximum(jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1, keepdims=True), 1.0)
    us = up / up_max
    u2 = us * us
    u4 = u2 * u2
    fl_s = float(born_floor) * ((1.0 / up_max) ** 8)
    raw_p = jnp.where(c_mask[None, :], w_pos[None, :] * (u4 * u4) + fl_s, 0.0)
    return raw_p / jnp.maximum(jnp.sum(raw_p, axis=-1, keepdims=True), WAVE103_SAFE_DIV_FLOOR)


def _blended_chunk_nll_and_top1_jax(
    xc_3d: Any,
    yb_2d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    copy_bundle: tuple[Any, Any, Any] | None,
    meta: tuple[int, float],
) -> tuple[Any, Any]:
    """Compute exact blended `(nll_sum, top1_hits)` over full `V = 50,257` via `128`-tok chunks (`6` args)."""
    v_valid, born_floor = int(meta[0]), float(meta[1])
    bsz, seq_t, d_ri = xc_3d.shape
    v_pad = int(ro_h["w_eff"].shape[0])
    s_1d, d_1d = ctrl
    n_tok = bsz * seq_t
    ch = min(WAVE131_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE131_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch

    xc_c = xc_3d.reshape(n_ch, ch, d_ri)
    sc_c = s_1d.reshape(n_ch, ch)
    dc_c = d_1d.reshape(n_ch, ch)
    yc_c = yb_2d.reshape(n_ch, ch).astype(jnp.int32)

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

    def _body(acc: tuple[Any, Any], xs: tuple[Any, ...]) -> tuple[tuple[Any, Any], None]:
        zc, sc, dc, yc, gc, alc, tkc = xs
        p_v = _compute_flat_vocab_probs_chunk_jax(zc, sc, dc, ro_h, v_valid, born_floor)
        if copy_bundle is not None:
            p_cp = jnp.zeros((ch, v_pad), dtype=jnp.float32).at[rows_c[:, None], jnp.clip(tkc, 0, v_valid - 1)].add(alc)
            p_mix = (1.0 - gc[:, None]) * p_v + gc[:, None] * p_cp
        else:
            p_mix = p_v
        valid = (yc >= 0) & (yc < v_valid)
        y_s = jnp.where(valid, yc, 0)
        py = jnp.maximum(p_mix[rows_c, y_s], WAVE131_COPY_PROB_FLOOR)
        nll_c = jnp.sum(jnp.where(valid, -jnp.log(py), 0.0))
        preds = jnp.argmax(jnp.where(jnp.arange(v_pad, dtype=jnp.int32)[None, :] < v_valid, p_mix, -1.0), axis=-1).astype(jnp.int32)
        hits_c = jnp.sum((valid & (preds == yc)).astype(jnp.int32))
        return (acc[0] + nll_c, acc[1] + hits_c), None

    (nll_s, hit_s), _ = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32)), (xc_c, sc_c, dc_c, yc_c, gc_c, al_c, tk_b))
    return nll_s, hit_s


def _w131_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: Any,
    case_lut: Any | None,
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave131VariantSpec],
) -> tuple[Any, Any, dict[str, Any]]:
    """Wave 131 continuous `carry_kv` + `CPLM` 2048-tok rolling pointer carry + case-canon step (`8` args <= 8)."""
    cfg, calib_spec, var_spec = cfg_specs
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
    cp_bundle = None
    next_cp_k = carry["copy_k_cache"]
    next_cp_t = carry["copy_tok_cache"]
    next_cp_d = carry["copy_doc_cache"]
    next_cp_khi = carry["copy_prev_k_hi"]
    if bool(var_spec.enable_cplm) and "copy_head" in hoisted_w:
        q_c, k_c, g_t, gam_c, eps_c, last_khi = compute_cplm_qk_and_gate_jax(xc_norm, doc_ids, hoisted_w["copy_head"], (carry["copy_prev_k_hi"], carry["prev_doc2"][:, -1:]))
        k_cp_all = jnp.concatenate((carry["copy_k_cache"], k_c), axis=1)
        t_cp_all = jnp.concatenate((carry["copy_tok_cache"], xb.astype(jnp.int32)), axis=1)
        d_cp_all = jnp.concatenate((carry["copy_doc_cache"], doc_ids), axis=1)
        c_prev = int(carry["copy_k_cache"].shape[1])
        r_cp = jnp.matmul(q_c, jnp.swapaxes(k_cp_all, -1, -2), preferred_element_type=jnp.float32)
        u_aa = 0.5 * r_cp * (1.0 + r_cp)
        s_cp = u_aa * u_aa
        s2_cp = s_cp * s_cp
        q_pos = c_prev + jnp.arange(seq_t, dtype=jnp.int32)[:, None]
        k_pos = jnp.arange(c_prev + seq_t, dtype=jnp.int32)[None, :]
        v_cp = (k_pos < q_pos) & ((q_pos - k_pos) <= WAVE128_CARRY_KV_GLOBAL_CAP) & (doc_ids[:, :, None] == d_cp_all[:, None, :])
        w_cp = jnp.where(v_cp, s2_cp + gam_c * (s2_cp * s2_cp), 0.0)
        al_cp = w_cp / jnp.maximum(jnp.sum(w_cp, axis=-1, keepdims=True) + eps_c, WAVE103_SAFE_DIV_FLOOR)
        cp_bundle = (g_t, al_cp, t_cp_all)
        next_cp_k = k_cp_all[:, -c_prev:, :]
        next_cp_t = t_cp_all[:, -c_prev:]
        next_cp_d = d_cp_all[:, -c_prev:]
        next_cp_khi = last_khi

    nll_c, hits_c = _blended_chunk_nll_and_top1_jax(xc_norm, yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val))
    next_carry = {
        "doc_offset": doc_ids[:, -1:], "prev_tok2": xb[:, -2:], "prev_doc2": doc_ids[:, -2:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": next_cp_k, "copy_tok_cache": next_cp_t, "copy_doc_cache": next_cp_d, "copy_prev_k_hi": next_cp_khi,
    }
    return nll_c, hits_c, next_carry


def make_wave131_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave131VariantSpec,
    case_lut: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` for exact `CPLM` + `flat_homodyne` (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    win_sched = resolve_wave109_window_schedule(int(b109.num_layers), b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    d_cp = int(var_spec.d_copy)
    lut_dev = jnp.asarray(case_lut, dtype=jnp.int32) if (case_lut is not None and HAS_JAX) else None

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_hash = lut_dev[xb] if lut_dev is not None else xb
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        xc_norm, _, ctrl = _forward_trunk_w128_jax(hoisted_w, sp_sum, xb, cfg, True)
        cp_b = None
        if bool(var_spec.enable_cplm) and "copy_head" in hoisted_w:
            q_c, k_c, g_t, gam_c, eps_c, _ = compute_cplm_qk_and_gate_jax(xc_norm, doc_ids, hoisted_w["copy_head"])
            _, _, al_all = compute_cplm_copy_probs_jax(q_c, k_c, xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids, (gam_c, eps_c))
            cp_b = (g_t, al_all, xb.astype(jnp.int32))
        return _blended_chunk_nll_and_top1_jax(xc_norm, yb, hoisted_w["readout"], ctrl, cp_b, (v_valid, bf_val))

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w131_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, lut_dev, (cfg, calib_spec, var_spec))

    def _init_carry(bsz: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return {
            "doc_offset": jnp.zeros((bsz, 1), dtype=jnp.int32),
            "prev_tok2": jnp.zeros((bsz, 2), dtype=jnp.int32),
            "prev_doc2": jnp.full((bsz, 2), -1, dtype=jnp.int32),
            "k_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "v_cache": [jnp.zeros((bsz, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "d_cache": [jnp.full((bsz, cl), -1, dtype=jnp.int32) for cl in carry_lens],
            "copy_k_cache": jnp.zeros((bsz, WAVE128_CARRY_KV_GLOBAL_CAP, d_cp), dtype=dt),
            "copy_tok_cache": jnp.zeros((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), dtype=jnp.int32),
            "copy_doc_cache": jnp.full((bsz, WAVE128_CARRY_KV_GLOBAL_CAP), -1, dtype=jnp.int32),
            "copy_prev_k_hi": jnp.zeros((bsz, 1, d_cp // 2), dtype=dt),
        }

    return _baseline_step, _carry_step, _init_carry


# ==============================================================================
# Wave 131 5-Bucket Rank CE + `Top-5 - Top-1` + $R_{\text{PR}}$ + `CPLM` Autopsy
# ==============================================================================
def _w131_autopsy_scan_chunk(
    chunk_inputs: tuple[Any, ...],
    ro_h: dict[str, Any],
    inv_grid: Any,
    meta: tuple[int, int, float, bool],
) -> tuple[Any, Any, Any, Any]:
    """Top-level pure chunk kernel for 5-bucket Rank CE, `T`-grid NLL, & `CPLM` hit stats (`4` args <= 8)."""
    zc, sc, dc, yc, gc, hitc, alc, tkc = chunk_inputs
    v_valid, v_pad, bf_val, has_cp = int(meta[0]), int(meta[1]), float(meta[2]), bool(meta[3])
    ch = int(zc.shape[0])
    rows_c = jnp.arange(ch, dtype=jnp.int32)
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    p_v = _compute_flat_vocab_probs_chunk_jax(zc, sc, dc, ro_h, v_valid, bf_val)
    if has_cp:
        p_cp = jnp.zeros((ch, v_pad), dtype=jnp.float32).at[rows_c[:, None], jnp.clip(tkc, 0, v_valid - 1)].add(alc)
        p_mix = (1.0 - gc[:, None]) * p_v + gc[:, None] * p_cp
    else:
        p_mix = p_v
    valid = (yc >= 0) & (yc < v_valid)
    ys = jnp.where(valid, yc, 0)
    pv_y = jnp.maximum(p_v[rows_c, ys], 1.0e-30)
    pm_y = jnp.maximum(p_mix[rows_c, ys], 1.0e-30)
    p_max = jnp.maximum(jnp.max(jnp.where(c_mask[None, :], p_mix, 0.0), axis=-1), 1.0e-30)
    nll_v = jnp.where(valid, -jnp.log(pv_y), 0.0)
    nll_m = jnp.where(valid, -jnp.log(pm_y), 0.0)

    rank = 1 + jnp.sum(jnp.where(c_mask[None, :], (p_mix > pm_y[:, None]).astype(jnp.int32), 0), axis=-1)
    m1 = valid & (rank == 1)
    m2 = valid & (rank >= 2) & (rank <= 5)
    m3 = valid & (rank >= 6) & (rank <= 50)
    m4 = valid & (rank >= 51) & (rank <= 1000)
    m5 = valid & (rank > 1000)
    bc = jnp.stack([jnp.sum(m1), jnp.sum(m2), jnp.sum(m3), jnp.sum(m4), jnp.sum(m5)]).astype(jnp.float32)
    bn = jnp.stack([jnp.sum(jnp.where(m, nll_m, 0.0)) for m in (m1, m2, m3, m4, m5)])

    p_rel = jnp.where(c_mask[None, :], jnp.maximum(p_mix / p_max[:, None], 1.0e-30), 0.0)
    py_rel = jnp.maximum(pm_y / p_max, 1.0e-30)

    def _one_t(inv_t: Any) -> Any:
        qs = jnp.where(c_mask[None, :], p_rel ** inv_t, 0.0)
        zt = jnp.maximum(jnp.sum(qs, axis=-1), WAVE103_SAFE_DIV_FLOOR)
        return jnp.sum(jnp.where(valid, jnp.log(zt) - inv_t * jnp.log(py_rel), 0.0))

    tn = jax.lax.map(_one_t, inv_grid)
    hf = (valid & hitc).astype(jnp.float32)
    vf = valid.astype(jnp.float32)
    cp_stats = jnp.stack([
        jnp.sum(nll_v * vf), jnp.sum(nll_m * hf), jnp.sum(nll_v * hf),
        jnp.sum(hf), jnp.sum(gc * vf), jnp.max(jnp.where(valid, gc, 0.0)),
        jnp.sum(p_max * vf), jnp.sum(vf),
    ])
    return tn, bc, bn, cp_stats


def _w131_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: Any,
    batch_xy: tuple[Any, Any],
    lut_dev: Any | None,
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    meta: tuple[int, int, int, int, int, float, bool],
) -> tuple[Any, ...]:
    """Top-level pure batch autopsy kernel (`7` args <= 8, Rule 5 compliant)."""
    xb, yb = batch_xy
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val, has_cp = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_h = lut_dev[xb] if lut_dev is not None else xb
    h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_h, doc_ids, sp_rows)
    sp_sum = sp_i[h_bi] * s_bi[..., None] + sp_i[h_tri] * s_tri[..., None]
    xc_n, _, (s_1d, d_1d) = _forward_trunk_w128_jax(hw_i, sp_sum, xb, model_cfg, True)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum = jnp.sum(xc_f, axis=0)
    hh_sum = jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)

    if has_cp:
        q_c, k_c, g_t, gam_c, eps_c, _ = compute_cplm_qk_and_gate_jax(xc_n, doc_ids, hw_i["copy_head"])
        _, in_ctx, al_all = compute_cplm_copy_probs_jax(q_c, k_c, xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids, (gam_c, eps_c))
    else:
        g_t = jnp.zeros((bsz, seq_t), dtype=jnp.float32)
        in_ctx = jnp.zeros((bsz, seq_t), dtype=jnp.bool_)
        al_all = jnp.zeros((bsz, seq_t, 1), dtype=jnp.float32)

    n_tok = bsz * seq_t
    ch = min(WAVE131_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE131_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    tk_b = jnp.broadcast_to(xb[:, None, :].astype(jnp.int32), (bsz, seq_t, seq_t)).reshape(n_ch, ch, seq_t) if has_cp else jnp.zeros((n_ch, ch, 1), dtype=jnp.int32)
    ch_meta = (v_valid, v_pad, bf_val, has_cp)

    def _scan(acc: tuple[Any, ...], xs: tuple[Any, ...]) -> tuple[tuple[Any, ...], None]:
        tn, bc, bn, cp_s = _w131_autopsy_scan_chunk(xs, hw_i["readout"], inv_grid, ch_meta)
        new_cp = acc[3].at[:5].add(cp_s[:5]).at[5].set(jnp.maximum(acc[3][5], cp_s[5])).at[6:].add(cp_s[6:])
        return (acc[0] + tn, acc[1] + bc, acc[2] + bn, new_cp), None

    init_acc = (jnp.zeros((int(inv_grid.shape[0]),), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((5,), dtype=jnp.float32), jnp.zeros((8,), dtype=jnp.float32))
    out, _ = jax.lax.scan(
        _scan, init_acc,
        (xc_n.reshape(n_ch, ch, d_ri), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), yb.reshape(n_ch, ch).astype(jnp.int32), g_t.reshape(n_ch, ch), in_ctx.reshape(n_ch, ch), al_all.reshape(n_ch, ch, -1), tk_b),
    )
    return out[0], out[1], out[2], out[3], h_sum, hh_sum


def run_wave131_5bucket_and_pr_autopsy(
    params: dict[str, Any],
    sparse_table: Any,
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave131VariantSpec],
    val_pack: tuple[Any, Any],
    case_lut: Any | None = None,
) -> dict[str, Any]:
    """Run exact blended 5-bucket Rank CE, `Top-5 - Top-1`, $R_{\text{PR}}$, `T_opt`, & `CPLM` hit autopsy (`6` args)."""
    calib_spec, var_spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, bos_id, sp_rows, v_valid = 2 * int(b109.d_c), int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave131_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    lut_dev = jnp.asarray(case_lut, dtype=jnp.int32) if (case_lut is not None and HAS_JAX) else None
    has_cp = bool(var_spec.enable_cplm) and ("copy_head" in hw)
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val, has_cp)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: Any, xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w131_autopsy_batch_core(hw_i, sp_i, (xb, yb), lut_dev, inv_grid, model_cfg, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    cp_tot = np.zeros((8,), dtype=np.float64)
    h_tot = np.zeros((d_ri,), dtype=np.float64)
    hh_tot = np.zeros((d_ri, d_ri), dtype=np.float64)
    n_h_tok = 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs = _autopsy_batch(hw, sparse_table, xb, yb)
        t_tot += np.asarray(tn, dtype=np.float64)
        bc_tot += np.asarray(bc, dtype=np.float64)
        bn_tot += np.asarray(bn, dtype=np.float64)
        cs_np = np.asarray(cs, dtype=np.float64)
        cp_tot[:5] += cs_np[:5]
        cp_tot[5] = max(cp_tot[5], cs_np[5])
        cp_tot[6:] += cs_np[6:]
        h_tot += np.asarray(hs, dtype=np.float64)
        hh_tot += np.asarray(hhs, dtype=np.float64)
        n_h_tok += int(xb.shape[0]) * int(xb.shape[1])

    tok_tot = max(1.0, float(cp_tot[7]))
    grid_ces = [float(t_tot[i] / tok_tot) for i in range(len(WAVE130_TEMP_GRID))]
    idx_t1 = WAVE130_TEMP_GRID.index(1.00)
    val_ce_norm_t1 = grid_ces[idx_t1]
    val_ce_t1 = float(np.sum(bn_tot) / tok_tot)
    best_i = int(np.argmin(grid_ces))
    t_opt, val_ce_topt = float(WAVE130_TEMP_GRID[best_i]), float(grid_ces[best_i])
    if 0 < best_i < len(WAVE130_TEMP_GRID) - 1:
        # Local quadratic interpolation on grid neighbors for exact T_opt with zero extra JIT compiles
        t_m, t_0, t_p = WAVE130_TEMP_GRID[best_i - 1], WAVE130_TEMP_GRID[best_i], WAVE130_TEMP_GRID[best_i + 1]
        y_m, y_0, y_p = grid_ces[best_i - 1], grid_ces[best_i], grid_ces[best_i + 1]
        denom_q = 2.0 * ((t_0 - t_m) * (y_p - y_0) - (t_p - t_0) * (y_0 - y_m))
        if abs(denom_q) > 1.0e-12:
            t_cand = t_0 - (((t_0 - t_m) ** 2) * (y_p - y_0) - ((t_p - t_0) ** 2) * (y_0 - y_m)) / denom_q
            if t_m <= t_cand <= t_p:
                t_opt = float(t_cand)

    mean_h = h_tot / float(max(1, n_h_tok))
    cov = (hh_tot / float(max(1, n_h_tok))) - np.outer(mean_h, mean_h)
    tr_c = float(np.trace(cov))
    tr_c2 = float(np.sum(cov * cov))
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
    mean_p_max_pct = 100.0 * float(cp_tot[6] / tok_tot)
    n_hits = max(1.0, float(cp_tot[3]))
    vocab_only_ce = float(cp_tot[0] / tok_tot)
    hit_savings = float((cp_tot[2] - cp_tot[1]) / n_hits)

    _ = _golden_refine_temperature_np
    return {
        "val_ce_t1": round(val_ce_t1, 6),
        "vocab_only_ce": round(vocab_only_ce, 6),
        "cplm_ce_gain_mnats": round((vocab_only_ce - val_ce_t1) * 1000.0, 2),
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
        "mean_g_t": round(float(cp_tot[4] / tok_tot), 5),
        "max_g_t": round(float(cp_tot[5]), 5),
        "in_ctx_pct": round(100.0 * float(cp_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(hit_savings, 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE131_5BUCKET_NAMES",
    "WAVE131_EVAL_CHUNK_TOKENS",
    "make_wave131_tpu_eval_fns",
    "run_wave131_5bucket_and_pr_autopsy",
]
