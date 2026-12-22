r"""Wave 137 Official `10.49M` TPU Certifiers (`baseline` + `carry_kv` with `prev_tok3`) & Full 4-Order / `E=8` MoE Autopsy.

When to Use This Building Block:
- **Exact Blended Official `10.49M` Certifier (`make_wave137_tpu_eval_fns`)**:
  - Certifies `E=8 Top-2 (512r)` MoE (always using exact `0`-drop `ragged_dot` at eval!), `2:1` Local GQA `SSSL W=256`,
    and Engram-L2 4-order split sparse (`bigram`, `trigram` at `x0` + `4-gram`, `skip-bigram` at `L2`) with `prev_tok3` /
    `prev_doc3` (`(B, 3)`) cross-chunk carry (`< 2e-5` `2×128` vs `1×256` chunk parity!).
- **5-Bucket Target-Rank CE + $R_{\text{PR}}$ + Per-Order Sparse & `E=8` MoE Autopsy (`run_wave137_full_autopsy`)**:
  - Reports 5-bucket Rank-CE, `Top5−Top1`, $R_{\text{PR}}$, `g0..3/g_wh`, per-order `in_lambda_{bi,tri,4g,skip}`,
    `mean ± std(g_{bi,tri,4g,skip})`, `sp_rms_{bi,tri,4g,skip}`, and per-layer `E=8` MoE load balance (`min/max`).

Why It Was Built & Provenance (`Wave 137` / `EXPERIMENT_PLAN_156.md` / Rules 1–9):
- Composes frozen Wave 128–136 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
from qdlblocks_jax.wave131_eval_and_autopsy import (
    WAVE131_5BUCKET_NAMES,
    _blended_chunk_nll_and_top1_jax,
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
from qdlblocks_jax.wave136_moe_and_sparse import compute_wave136_uncapped_sparse_gate_jax
from qdlblocks_jax.wave137_moe8_and_engram import (
    Wave137VariantSpec,
    apply_wave137_engram_l2_inject_jax,
    compute_wave137_4order_sign_hashes_jax,
    forward_trunk_w137_jax,
    gather_wave137_sparse_features_jax,
    moe_mlp_w137_dispatch_jax,
    prepare_wave137_step_weights,
    probe_wave137_sparse_rms,
    resolve_wave137_engram4_dims,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_156.md Section 2
# ==============================================================================
WAVE137_EVAL_CHUNK_TOKENS: int = WAVE134_EVAL_CHUNK_TOKENS


def _w137_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: Any,
    aux_tables: tuple[Any | None, Any | None],
    cfg_specs: tuple[Wave128JaxModelConfig, Wave130CalibSpec, Wave137VariantSpec],
) -> tuple[Any, Any, dict[str, Any]]:
    """Wave 137 continuous `carry_kv` step with `prev_tok3` 4-order Engram-L2 & `E=8` MoE (`8` args)."""
    cfg, calib_spec, var_spec = cfg_specs
    v134 = var_spec.to_w134_spec()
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
    sp_mode = str(var_spec.sparse_mode)

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    x_hash = case_lut[xb] if case_lut is not None else xb
    p_tok3_h = case_lut[carry["prev_tok3"]] if case_lut is not None else carry["prev_tok3"]
    hs8 = compute_wave137_4order_sign_hashes_jax(x_hash, doc_ids, sp_rows, (p_tok3_h, carry["prev_doc3"]))
    sp_sum = gather_wave137_sparse_features_jax(sparse_table, hs8, sp_mode)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], xb, doc_ids, w124.base)
    dt = x0_base.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    if sp_rows > 0:
        if sp_mode == "split2_x0" and "sparse_gate" in hoisted_w:
            scale_x0, _, _ = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            half_d = int(sp_sum.shape[-1]) // 2
            sp_in = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :half_d].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., half_d:].astype(dt)),
                axis=-1,
            )
            x0 = _complex_rms_norm_jax(x0_base + sp_in)
        elif sp_mode == "engram4_x0_l2" and "sparse_gate" in hoisted_w:
            scale_x0, _, _ = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            d0, d1, d2, d3 = resolve_wave137_engram4_dims(int(sp_sum.shape[-1]))
            sp_x0_lo = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :d0].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., d0 : d0 + d1].astype(dt)),
                axis=-1,
            )
            x0 = _complex_rms_norm_jax(x0_base + jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d2 + d3,), dtype=dt)), axis=-1))
        else:
            x0 = _complex_rms_norm_jax(x0_base + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))
    else:
        x0 = x0_base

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
    inj_l = min(int(var_spec.engram_after_layer), max(0, n_tot - 2))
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
        h_mlp = _complex_rms_norm_jax(x)
        if "moe_up_t" in mlp_w:
            mlp_out, _, _, _ = moe_mlp_w137_dispatch_jax(h_mlp, mlp_w, var_spec, eval_mode=True)
            x = x + float(b109.resid_scale) * mlp_out
        else:
            z_r = linear_qt_dispatch_jax(h_mlp, mlp_w["stiefel_up_real"], "bf16")
            x = x + float(b109.resid_scale) * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt), mlp_w["w_down_real"], "bf16")
        if sp_mode == "engram4_x0_l2" and sp_rows > 0 and idx_l == inj_l and "engram_l2_gate" in hoisted_w:
            x, _, _ = apply_wave137_engram_l2_inject_jax(x, sp_sum, hoisted_w["engram_l2_gate"])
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
        xc_norm, xb, doc_ids, carry, hoisted_w["copy_head"], wh_book, v134
    )
    nll_c, hits_c = _blended_chunk_nll_and_top1_jax(xc_norm, yb, ro_h, (row_scale, row_detune), cp_bundle, (v_valid, bf_val))
    next_carry = {
        "doc_offset": doc_ids[:, -1:], "prev_tok3": xb[:, -3:], "prev_doc3": doc_ids[:, -3:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
        "copy_k_cache": n_ck, "copy_tok_cache": n_ct, "copy_doc_cache": n_cd, "copy_prev_k_hi": n_chi,
    }
    return nll_c, hits_c, next_carry


def make_wave137_tpu_eval_fns(
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave137VariantSpec,
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` for Wave 137 (`4` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    v134 = var_spec.to_w134_spec()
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
    sp_mode = str(var_spec.sparse_mode)

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any) -> tuple[Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        x_hash = lut_dev[xb] if lut_dev is not None else xb
        hs8 = compute_wave137_4order_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = gather_wave137_sparse_features_jax(sparse_table, hs8, sp_mode)
        xc_norm, _, ctrl, _ = forward_trunk_w137_jax(hoisted_w, sp_sum, xb, cfg, var_spec, True)
        q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_norm, doc_ids, hoisted_w["copy_head"], v134)
        _, g_eff, (al_bar, _, _, _) = compute_wave134_full_copy_probs_jax(
            (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
            (g_tot, w_simp, gam_h, eps_h), wh_dev, hoisted_w["copy_head"], v134,
        )
        return _blended_chunk_nll_and_top1_jax(xc_norm, yb, hoisted_w["readout"], ctrl, (g_eff, al_bar, xb.astype(jnp.int32)), (v_valid, bf_val))

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: Any, aux_state: Any, xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any
    ) -> tuple[Any, Any, dict[str, Any]]:
        _ = aux_state
        return _w137_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, (lut_dev, wh_dev), (cfg, calib_spec, var_spec))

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


# ==============================================================================
# Wave 137 5-Bucket Rank CE + R_PR + 4-Order Engram & E=8 MoE Autopsy
# ==============================================================================
def _w137_autopsy_batch_core(
    hw_i: dict[str, Any],
    sp_i: Any,
    batch_xy: tuple[Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    inv_grid: Any,
    model_cfg: Wave128JaxModelConfig,
    var_spec: Wave137VariantSpec,
    meta: tuple[int, int, int, int, int, float],
) -> tuple[Any, ...]:
    """Top-level pure Wave 137 batch autopsy kernel (`8` args <= 8)."""
    xb, yb = batch_xy
    lut_dev, wh_dev = aux_tables
    v134 = var_spec.to_w134_spec()
    d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val = meta
    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
    x_h = lut_dev[xb] if lut_dev is not None else xb
    hs8 = compute_wave137_4order_sign_hashes_jax(x_h, doc_ids, sp_rows)
    sp_sum = gather_wave137_sparse_features_jax(sp_i, hs8, str(var_spec.sparse_mode))
    xc_n, _, (s_1d, d_1d), (g_x0_bt, g_l2_bt, _, _, _, fe_stack) = forward_trunk_w137_jax(hw_i, sp_sum, xb, model_cfg, var_spec, True)

    xc_f = xc_n.reshape(-1, d_ri).astype(jnp.float32)
    h_sum = jnp.sum(xc_f, axis=0)
    hh_sum = jnp.matmul(xc_f.T, xc_f, preferred_element_type=jnp.float32)
    gx_f = g_x0_bt.reshape(-1, 2).astype(jnp.float32)
    gl_f = g_l2_bt.reshape(-1, 2).astype(jnp.float32)
    gate_mom = jnp.stack([
        jnp.sum(gx_f[:, 0]), jnp.sum(gx_f[:, 0] ** 2), jnp.sum(gx_f[:, 1]), jnp.sum(gx_f[:, 1] ** 2),
        jnp.sum(gl_f[:, 0]), jnp.sum(gl_f[:, 0] ** 2), jnp.sum(gl_f[:, 1]), jnp.sum(gl_f[:, 1] ** 2),
    ])

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_n, doc_ids, hw_i["copy_head"], v134)
    _, g_eff, (al_bar, al_wh, kappa_tok, in_ctx) = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (xb.astype(jnp.int32), yb.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_dev, hw_i["copy_head"], v134,
    )
    shifts = tuple(int(s) for s in var_spec.copy_shifts)
    h_cp = len(shifts)
    z0 = jnp.zeros_like(g_eff)
    g_by_sh = {sh: g_eff * w_simp[:, :, idx_s] for idx_s, sh in enumerate(shifts)}
    g5 = jnp.stack((g_by_sh.get(0, z0), g_by_sh.get(1, z0), g_by_sh.get(2, z0), g_by_sh.get(3, z0), g_eff * w_simp[:, :, h_cp]), axis=-1)

    n_tok = bsz * seq_t
    ch = min(WAVE137_EVAL_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE137_EVAL_CHUNK_TOKENS, n_tok) == 0) else n_tok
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
    return out[0], out[1], out[2], out[3], h_sum, hh_sum, gate_mom, fe_stack


def run_wave137_full_autopsy(
    params: dict[str, Any],
    sparse_table: Any,
    model_cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave137VariantSpec],
    val_pack: tuple[Any, Any],
    aux_tables_np: tuple[Any | None, Any | None] = (None, None),
) -> dict[str, Any]:
    """Run Wave 137 5-bucket Rank CE, $R_{\\text{PR}}$, 4-order gate, & `E=8` MoE balance autopsy (`6` args)."""
    calib_spec, var_spec = specs
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    d_ri, bos_id, sp_rows, v_valid = 2 * int(b109.d_c), int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    n_l, e_num = int(b109.num_layers), int(var_spec.moe_num_experts)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave137_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    v_pad = int(hw["readout"]["w_eff"].shape[0])
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)
    case_lut_np, wh_np = aux_tables_np
    dt_w = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None
    wh_dev = jnp.asarray(wh_np, dtype=dt_w) if (wh_np is not None and HAS_JAX) else None
    meta = (d_ri, bos_id, sp_rows, v_valid, v_pad, bf_val)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: Any, xb: Any, yb: Any) -> tuple[Any, ...]:
        return _w137_autopsy_batch_core(hw_i, sp_i, (xb, yb), (lut_dev, wh_dev), inv_grid, model_cfg, var_spec, meta)

    x_np, y_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)
    t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
    bc_tot, bn_tot = np.zeros((5,), dtype=np.float64), np.zeros((5,), dtype=np.float64)
    st_tot, gm_tot = np.zeros((16,), dtype=np.float64), np.zeros((8,), dtype=np.float64)
    h_tot, hh_tot = np.zeros((d_ri,), dtype=np.float64), np.zeros((d_ri, d_ri), dtype=np.float64)
    fe_tot = np.zeros((n_l, e_num), dtype=np.float64)
    n_h_tok, n_batches = 0, 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        tn, bc, bn, cs, hs, hhs, gmom, fest = _autopsy_batch(hw, sparse_table, xb, yb)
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
        fe_tot += np.asarray(fest, dtype=np.float64)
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

    def _ms(i_m: int) -> tuple[float, float]:
        m = float(gm_tot[i_m] / float(max(1, n_h_tok)))
        s = math.sqrt(max(0.0, float(gm_tot[i_m + 1] / float(max(1, n_h_tok))) - m * m))
        return round(m, 5), round(s, 5)

    m_bi, s_bi = _ms(0)
    m_tri, s_tri = _ms(2)
    m_4g, s_4g = _ms(4)
    m_sk, s_sk = _ms(6)
    sp_rms_info = probe_wave137_sparse_rms(sparse_table, str(var_spec.sparse_mode))

    in_lam_bi = float(params["sparse_gate"]["in_lambda_bi"]) if "sparse_gate" in params else float(params["sparse_scalars"]["in_lambda"])
    in_lam_tri = float(params["sparse_gate"]["in_lambda_tri"]) if "sparse_gate" in params else in_lam_bi
    in_lam_4g = float(params["engram_l2_gate"]["in_lambda_bi"]) if "engram_l2_gate" in params else 0.0
    in_lam_sk = float(params["engram_l2_gate"]["in_lambda_tri"]) if "engram_l2_gate" in params else 0.0

    fe_avg = fe_tot / float(max(1, n_batches))
    moe_layer_balance = [
        {"layer": idx_l, "min_share": round(float(np.min(fe_avg[idx_l])), 4), "max_share": round(float(np.max(fe_avg[idx_l])), 4),
         "shares": [round(float(v), 4) for v in fe_avg[idx_l]]}
        for idx_l in range(n_l)
    ]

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
        "sparse_mode": str(var_spec.sparse_mode), "enable_moe": bool(var_spec.enable_moe),
        "moe_num_experts": e_num, "moe_dispatch": str(var_spec.moe_dispatch),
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
        "in_lambda_bi": round(in_lam_bi, 5), "in_lambda_tri": round(in_lam_tri, 5),
        "in_lambda_4g": round(in_lam_4g, 5), "in_lambda_skip": round(in_lam_sk, 5),
        "mean_g_bi": m_bi, "std_g_bi": s_bi, "mean_g_tri": m_tri, "std_g_tri": s_tri,
        "mean_g_4g": m_4g, "std_g_4g": s_4g, "mean_g_skip": m_sk, "std_g_skip": s_sk,
        "sp_rms_bi": sp_rms_info["sp_rms_bi"], "sp_rms_tri": sp_rms_info["sp_rms_tri"],
        "sp_rms_4g": sp_rms_info["sp_rms_4g"], "sp_rms_skip": sp_rms_info["sp_rms_skip"],
        "moe_min_share_overall": round(float(np.min(fe_avg)), 4),
        "moe_max_share_overall": round(float(np.max(fe_avg)), 4),
        "moe_layer_balance": moe_layer_balance,
        "in_ctx_pct": round(100.0 * float(st_tot[3] / tok_tot), 3),
        "copy_hit_nll_savings": round(float((st_tot[2] - st_tot[1]) / n_hits), 5),
        "wh_hit_nll_savings": round(float((st_tot[2] - st_tot[14]) / n_hits), 5),
        "beta_eff": round(float(hw["readout"]["beta_eff"]), 4),
        "gamma_coinc": round(float(hw["readout"]["gamma_coinc"]), 4),
        "rank_buckets_5": rank_buckets,
    }


__all__ = [
    "WAVE137_EVAL_CHUNK_TOKENS",
    "make_wave137_tpu_eval_fns",
    "run_wave137_full_autopsy",
]
