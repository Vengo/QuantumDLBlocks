r"""Wave 125 Pure-Quantum JAX Model Composition: `B1-poly` Real Anti-Aliased Born + Configurable `c_sz` Real WY.

When to Use This Building Block:
- Locked Wave 125 `< 3.280` flagship trunk (`EXPERIMENT_PLAN_144.md`) stacking all verified pure-quantum wins:
  1. **`B1-poly` Real Anti-Aliased Born Attention** (`H = 8`, `d_real = 128`, `2048 -> 1024` real `QKV`,
     `1024 -> 2048` real `O`, unit-sphere real `Q/K` with `SO(128)` RoPE, `t = 0.5*r*(1+r)`, `s = t^2`,
     `w_h(s) = s^2 + gamma_h * s^4`, **`vac_scale = 0.005`** (`eps_init ~= 2.94e-4`)).
  2. **Real Contractive Compact-WY** (`d_wy_h = 64` LOCKED, `beta_t in [0, 1.9]`, strictly causal `b <= a <= t`)
     with configurable **`wy_chunk_size in {16, 32, 64}`** (exact same mathematical Householder product,
     reducing `associative_scan` depth `128 -> 64 -> 32`).
  3. **`6144r` Real-Quadrature `O(2 d_c)` Stiefel MLP** (`A2`, `-39.5` mnats).
  4. **Zero-FLOP Sparse `BigramPhaseLift 262K x 256 + 8x VE`** (`A3`, `-19.1` mnats additive).

Why It Was Built & Provenance (`Wave 125` / `EXPERIMENT_PLAN_144.md` / Rule 4 & Rule 6):
- Composes frozen Wave 103–124 primitives (`partition_wave124_jax_params`, `build_wave124_jax_train_state`,
  `prepare_wave124_step_weights`, `retract_wave124_real_stiefel_ema`) without mutating any legacy wave file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _complex_rms_norm_jax,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _ve_forward_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax
from qdlblocks_jax.wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
)
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave124_real_attn_b2 import (
    WAVE124_REAL_WY_BETA_MAX,
    WAVE124_REAL_WY_HEAD_DIM,
    Wave124JaxModelConfig,
    _inv_rec_tril_real_jax,
    build_wave124_jax_train_state,
    compute_wave124_analytical_flops_per_token,
    init_wave124_aux_state,
    init_wave124_jax_params,
    partition_wave124_jax_params,
    prepare_wave124_step_weights,
    retract_wave124_real_stiefel_ema,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    Wave125B1PolyAttnConfig,
    wave125_pallas_b1poly_flash_attention,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_144.md Section 3
# ==============================================================================
WAVE125_B1POLY_VAC_SCALE: float = 0.005  # 40x lower than B2 (0.200) -> eps_init ~= 2.94e-4
WAVE125_VALID_WY_CHUNK_SIZES: tuple[int, ...] = (16, 32, 64)
WAVE125_DEFAULT_WY_CHUNK_SIZE: int = 16
WAVE125_REAL_WY_HEAD_DIM_LOCKED: int = WAVE124_REAL_WY_HEAD_DIM  # 64, strictly locked


@dataclass(frozen=True)
class Wave125JaxModelConfig:
    """Wave 125 `B1-poly` flagship config composing `Wave124JaxModelConfig` (`4` fields <= 8)."""

    base: Wave124JaxModelConfig = Wave124JaxModelConfig()
    attn_score_kind: str = "b1_poly"
    vac_scale: float = WAVE125_B1POLY_VAC_SCALE
    wy_chunk_size: int = WAVE125_DEFAULT_WY_CHUNK_SIZE

    def __post_init__(self) -> None:
        if int(self.wy_chunk_size) not in WAVE125_VALID_WY_CHUNK_SIZES:
            raise ValueError(f"wy_chunk_size={self.wy_chunk_size} must be in {WAVE125_VALID_WY_CHUNK_SIZES}")
        if float(self.vac_scale) <= 0.0:
            raise ValueError(f"vac_scale must be > 0, got {self.vac_scale}")


def init_wave125_aux_state(cfg: Wave125JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 125 `A2+S2` `aux_state` via Wave 124."""
    return init_wave124_aux_state(cfg.base)


def init_wave125_jax_params(cfg: Wave125JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 125 `B1-poly` parameter pytree (exact `B2` real shapes, `1024x1024` short-side Gram)."""
    return init_wave124_jax_params(cfg.base, seed=int(seed))


def partition_wave125_jax_params(params: dict[str, Any], cfg: Wave125JaxModelConfig) -> dict[str, str]:
    """Partition Wave 125 leaves cleanly via Wave 124 (`real_unitary` & `real_muon`)."""
    return partition_wave124_jax_params(params, cfg.base)


def build_wave125_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave125JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 125 optimizer state via Wave 124 (verified short-side Gram & Riemannian transport)."""
    return build_wave124_jax_train_state(params, model_cfg.base, opt_cfg)


def prepare_wave125_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave125JaxModelConfig,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 125 `B1-poly` step weights via Wave 124."""
    return prepare_wave124_step_weights(params, aux_state, cfg.base, eval_mode=eval_mode)


def real_contractive_compact_wy_chunked_jax(
    psi_r: Any, v_r: Any, beta_r: Any, doc_ids: Any, chunk_size: int = WAVE125_DEFAULT_WY_CHUNK_SIZE
) -> Any:
    """Strictly causal real contractive Compact-WY `I - Y T Y^T` with configurable `c_sz in {16,32,64}` (`5` args)."""
    bsz, n_heads, seq_t, d_h = psi_r.shape
    if seq_t == 0:
        return psi_r
    work_dt, acc_dt, c_sz, n_bh = psi_r.dtype, jnp.float32, int(chunk_size), bsz * n_heads
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_r = jnp.pad(psi_r, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_r = jnp.pad(v_r, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        beta_r = jnp.pad(beta_r, ((0, 0), (0, 0), (0, pad_len)))
        doc_pad = jnp.concatenate((doc_ids, jnp.broadcast_to(doc_ids[:, -1:], (bsz, pad_len))), axis=1)
    else:
        doc_pad = doc_ids
    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_c = psi_r.reshape(n_bh, n_blk, c_sz, d_h)
    v_c = v_r.reshape(n_bh, n_blk, c_sz, d_h)
    b_c = beta_r.reshape(n_bh, n_blk, c_sz).astype(acc_dt)
    doc_c = jnp.broadcast_to(doc_pad[:, None, :], (bsz, n_heads, t_pad)).reshape(n_bh, n_blk, c_sz)

    gram = jnp.matmul(v_c, jnp.swapaxes(v_c, -1, -2), preferred_element_type=acc_dt)
    same_doc = doc_c[:, :, :, None] == doc_c[:, :, None, :]
    tril_s = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=-1)[None, None, :, :]
    tril_d = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    triu_d = jnp.triu(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    m_mat = jnp.where(same_doc & tril_s, b_c[:, :, :, None] * gram, 0.0)
    inv_m = _inv_rec_tril_real_jax(m_mat.reshape(n_bh * n_blk, c_sz, c_sz), c_sz).reshape(n_bh, n_blk, c_sz, c_sz)
    t_mat = jnp.where(same_doc & tril_d, inv_m * b_c[:, :, None, :], 0.0).astype(work_dt)

    end_m = (doc_c == doc_c[:, :, -1:]).astype(work_dt)[:, :, :, None]
    v_end = v_c * end_m
    tv_end = jnp.matmul(t_mat, v_end, preferred_element_type=acc_dt).astype(work_dt)
    eye_d = jnp.eye(d_h, dtype=acc_dt)[None, None, :, :]
    q_blk = (eye_d - jnp.matmul(jnp.swapaxes(v_end, -1, -2), tv_end, preferred_element_type=acc_dt)).astype(work_dt)

    link_b = doc_c[:, 1:, 0] == doc_c[:, :-1, -1]
    link_full = jnp.concatenate((jnp.zeros((n_bh, 1), dtype=jnp.bool_), link_b), axis=1)

    def _assoc_op(lhs: tuple[Any, Any], rhs: tuple[Any, Any]) -> tuple[Any, Any]:
        ql, ll = lhs
        qr, lr = rhs
        prod = jnp.matmul(qr, ql, preferred_element_type=acc_dt).astype(work_dt)
        return jnp.where(lr[:, :, None, None], prod, qr), ll & lr

    q_scan, _ = jax.lax.associative_scan(_assoc_op, (q_blk, link_full), axis=1)
    eye_init = jnp.broadcast_to(jnp.eye(d_h, dtype=work_dt)[None, None, :, :], (n_bh, 1, d_h, d_h))
    s_in = jnp.concatenate((eye_init, q_scan[:, :-1]), axis=1)
    s_in_eff = jnp.where(link_full[:, :, None, None], s_in, eye_init)

    start_m = (doc_c == doc_c[:, :, :1]).astype(work_dt)[:, :, :, None]
    p_rot = jnp.matmul(p_c, jnp.swapaxes(s_in_eff, -1, -2), preferred_element_type=acc_dt).astype(work_dt)
    p_eff = jnp.where(start_m > 0, p_rot, p_c)
    vp = jnp.matmul(v_c, jnp.swapaxes(p_eff, -1, -2), preferred_element_type=acc_dt)
    vp_causal = jnp.where(same_doc & triu_d, vp, 0.0).astype(work_dt)
    tvp = jnp.matmul(t_mat, vp_causal, preferred_element_type=acc_dt)
    tvp_causal = jnp.where(same_doc & triu_d, tvp, 0.0).astype(work_dt)
    y_c = (p_eff.astype(acc_dt) - jnp.matmul(jnp.swapaxes(tvp_causal, -1, -2), v_c, preferred_element_type=acc_dt)).astype(work_dt)
    return y_c.reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :]


def _real_unit_norm_jax(x: Any) -> Any:
    xf = x.astype(jnp.float32)
    return (xf * _rsqrt_jax(jnp.sum(xf * xf, axis=-1, keepdims=True) + WAVE103_NORM_EPS, x.dtype == jnp.float32)).astype(x.dtype)


def _apply_real_rope_jax(x: Any, cos_4d: Any, sin_4d: Any) -> Any:
    """Apply orthogonal `SO(d_real)` pair rotation `(x_a, x_b) -> (x_a cos - x_b sin, x_a sin + x_b cos)`."""
    half = int(x.shape[-1]) // 2
    xa, xb = x[..., :half], x[..., half:]
    return jnp.concatenate((xa * cos_4d - xb * sin_4d, xa * sin_4d + xb * cos_4d), axis=-1)


def _apply_real_half_key_shift_jax(k: Any, doc_ids: Any) -> Any:
    """Shift high-frequency half of each RoPE pair by 1 token within the same `<BOS>` document."""
    half = int(k.shape[-1]) // 2
    qtr = half // 2
    same_prev = (doc_ids[:, 1:] == doc_ids[:, :-1])[:, None, :, None]
    ka, kb = k[..., :half], k[..., half:]
    ka_hi = jnp.concatenate((ka[:, :, :1, qtr:], jnp.where(same_prev, ka[:, :, :-1, qtr:], ka[:, :, 1:, qtr:])), axis=2)
    kb_hi = jnp.concatenate((kb[:, :, :1, qtr:], jnp.where(same_prev, kb[:, :, :-1, qtr:], kb[:, :, 1:, qtr:])), axis=2)
    return jnp.concatenate((ka[..., :qtr], ka_hi, kb[..., :qtr], kb_hi), axis=-1)


def _block_forward_w125_b1poly(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave125JaxModelConfig,
    layer_cfg: tuple[int, float],
) -> Any:
    """Single Wave 125 `B1-poly` block: real `2048->1024->2048` attn (`H=8, d_real=128`) + real WY + real MLP (`6` args)."""
    w124 = cfg.base
    b109 = w124.base.base.base.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale = int(layer_cfg[0]), float(layer_cfg[1])
    bsz, seq_t, d_ri = x.shape
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    dt = x.dtype
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    if ve_l is not None and "ve_gate" in blk_w and "ve_proj_real" in blk_w:
        ve_b = _jmm(ve_l, blk_w["ve_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v = s0 * v + s1 * (ve_b * vg)

    # Unit-sphere real Q/K (qk_scale == 1.0 so r = q^T k in [-1, 1] and 1+r kills antiparallel aliasing!)
    q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k, 1, 2)), cos_4d, sin_4d)
    v = jnp.swapaxes(v, 1, 2)
    if win_l == 0 and seq_t > 1:
        k = _apply_real_half_key_shift_jax(k, doc_ids)

    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_f = WAVE103_NORM_EPS + float(cfg.vac_scale) * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    a_cfg = Wave125B1PolyAttnConfig(
        window_size=int(win_l),
        vac_eps=float(b109.attn_cfg.vac_eps),
        block_q=min(int(b109.attn_cfg.block_q), max(8, seq_t)),
        block_k=min(int(b109.attn_cfg.block_k), max(8, seq_t)),
        use_pallas=bool(b109.attn_cfg.use_pallas),
    )
    o = wave125_pallas_b1poly_flash_attention(q, k, v, a_cfg, (doc_ids, vac_f, blk_w["attn_gamma"]))

    # Real XSA (value-orthogonal projection)
    vn = _real_unit_norm_jax(v)
    ov = jnp.sum(o.astype(jnp.float32) * vn.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o = (o.astype(jnp.float32) - xsa_a * ov * vn.astype(jnp.float32)).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_flat = (jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn)
    x = x + resid_scale * _jmm(o_flat, blk_w["out_proj_real"].T).astype(dt)

    if "compact_wy_real" in blk_w:
        wy = blk_w["compact_wy_real"]
        d_wy_h = min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) if (d_ri % min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) == 0) else math.gcd(d_ri, WAVE125_REAL_WY_HEAD_DIM_LOCKED)
        h_wy = d_ri // d_wy_h
        x_in = _complex_rms_norm_jax(x)
        v_r = _real_unit_norm_jax(_jmm(x_in, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, h_wy, d_wy_h))
        g_raw = _jmm(x_in.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(float(d_ri)))
        th = wy["theta_wy"].astype(jnp.float32)
        th_eff = WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th))
        beta_wy = jnp.swapaxes(th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        y_wy = real_contractive_compact_wy_chunked_jax(
            jnp.swapaxes(x.reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(v_r, 1, 2), beta_wy, doc_ids, int(cfg.wy_chunk_size)
        )
        x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)

    mlp_w = blk_w["mlp"]
    z_r = _jmm(_complex_rms_norm_jax(x), mlp_w["stiefel_up_real"].T).astype(dt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * _jmm(y_r, mlp_w["w_down_real"].T).astype(dt)


def wave125_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave125JaxModelConfig
) -> tuple[Any, Any]:
    """Compute final normalized Wave 125 `B1-poly` trunk features `(B, T, 2*d_c)` and `doc_ids` (`3` args)."""
    w124 = cfg.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            if use_su2:
                x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip)
            else:
                x = x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w125_b1poly(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale)))

        if idx_l < remat_n:
            x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            x = _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x), doc_ids


def wave125_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave125JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
    mtp_weight_override: Any | None = None,
) -> Any:
    """Compute scalar Wave 125 `B1-poly` CE + optional `<BOS>`-isolated `t+2` MTP loss (`8` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 125 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave125_forward_features_from_hoisted(hoisted_w, idx, cfg)
    b110 = cfg.base.base.base.base.base
    rc = b110.base.readout_cfg
    d_ri, work_dt = int(rc.d_model_ri), h_ri.dtype
    exact_r = work_dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    loss_ar = wave108_fused_a2s2_loss_jax(
        xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32), ro_h, aux_state, (row_scale, row_detune), rc.to_w106_ro_cfg()
    )
    loss_tot = loss_ar
    if (not bool(eval_mode)) and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(
            xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110
        )
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_weight_override is None else jnp.asarray(mtp_weight_override, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def compute_wave125_analytical_flops_per_token(
    cfg: Wave125JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact Wave 125 `B1-poly` FLOPs/token (halves `QK^T` score matmul vs complex `B2`)."""
    base = compute_wave124_analytical_flops_per_token(cfg.base, int(seq_len), int(batch_tokens))
    b109 = cfg.base.base.base.base.base.base
    n_l, d_attn = int(b109.num_layers), int(cfg.base.attn_real_dim)
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    # Complex B2 did 2 real matmuls for (c_re, c_im) (4 * d_attn * eff_ctx); B1-poly does 1 real matmul (2 * d_attn * eff_ctx).
    delta_fwd = -eff_ctx * 2.0 * float(d_attn)
    return {
        **base,
        "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + 3.0 * delta_fwd),
        "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + 3.0 * delta_fwd),
    }


def _w125_train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave125JaxModelConfig,
    opt_meta: dict[str, Any],
    cap_k: int,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 125 `B1-poly` hoisted-VJP grad-accum + Riemannian Muon + AdamW step (`8` args)."""
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m = ss if ss.ndim == 0 else ss[0]
    mtp_w = None if ss.ndim == 0 else ss[1]
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave125_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave125_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True, mtp_weight_override=mtp_w)
        return wave125_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=False, mtp_weight_override=mtp_w), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (lm, xcm), gm = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), xcm

    (loss_sum, g_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP)))) * jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), float(opt_meta.get("grad_clip_norm", WAVE107_GLOBAL_GRAD_CLIP_NORM)))
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]
    new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_l, wd_l = lr_mult * ps * opt_meta["phase"], 0.0
        elif bkt == "head_root":
            lr_l, wd_l = lr_mult * hrs * opt_meta["head_root"], head_wd
        elif bkt == "head_fine":
            lr_l, wd_l = lr_mult * hfs * opt_meta["head_fine"], head_wd
        elif bkt == "beta":
            lr_l, wd_l = lr_mult * os_ * beta_m * opt_meta["beta"], 0.0
        else:
            lr_l, wd_l = lr_mult * os_ * opt_meta[bkt], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), step_f, lr_l, (wd_l, wd_mode))
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg = loss_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_o, loss_avg, (xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16))


def make_wave125_jax_train_step(
    model_cfg: Wave125JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0
) -> Any:
    """Compile a donated-buffer `jax.jit` Wave 125 `B1-poly` training step (`3` args <= 8)."""
    cap_k = int(k_capture)

    @partial(jax.jit, donate_argnums=(0, 1))
    def _step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        lr_scales_5d: Any,
        step_scalars: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _w125_train_step_core(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, step_scalars), model_cfg, opt_meta, cap_k
        )

    return _step


def save_wave125_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave125JaxModelConfig, path: Path | str, aux_state: dict[str, Any] | None = None
) -> Path:
    """Atomically save Wave 125 `B1-poly` checkpoint as `.pt` (all 3 `real_unitary` leaf types retracted)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    p_ret = retract_wave124_real_stiefel_ema(params)
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(p_ret).items()}
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    b109 = cfg.base.base.base.base.base.base
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(b109.d_c)
    cfg_dict["num_heads"] = int(cfg.base.attn_complex_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"arch": "wave125_b1poly_flagship_quantum_gpt", "cfg": cfg_dict, "state_dict": sd}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "WAVE125_B1POLY_VAC_SCALE",
    "WAVE125_DEFAULT_WY_CHUNK_SIZE",
    "WAVE125_REAL_WY_HEAD_DIM_LOCKED",
    "WAVE125_VALID_WY_CHUNK_SIZES",
    "Wave125JaxModelConfig",
    "build_wave125_jax_train_state",
    "compute_wave125_analytical_flops_per_token",
    "init_wave125_aux_state",
    "init_wave125_jax_params",
    "make_wave125_jax_train_step",
    "partition_wave125_jax_params",
    "prepare_wave125_step_weights",
    "real_contractive_compact_wy_chunked_jax",
    "save_wave125_checkpoint_as_torch_pt",
    "wave125_forward_features_from_hoisted",
    "wave125_forward_loss_from_hoisted",
]
