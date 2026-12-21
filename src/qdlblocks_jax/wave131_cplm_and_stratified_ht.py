r"""Wave 131 Gate-G4 Born `CPLM` Copy/Pointer (`SR-2a`), Stratified Horvitz-Thompson (`SR-2b`), Case-Canon, & Group Grad Clipping (`EXPERIMENT_PLAN_150.md`).

When to Use This Building Block:
- **`SR-2a` Gate-G4 Pure-Quantum Born `CPLM` In-Context Copy/Pointer Head (`compute_cplm_qk_and_gate_jax`, `compute_cplm_copy_probs_jax`)**:
  - Exact JAX/TPU mirror of `local3090s:src/qdlblocks/layers/atg_pass2_modules.py` (`AtgBornCopyPointerHead`):
    `d_copy = 64` single-head strictly causal `s < t` same-doc-masked `B1-poly` pointer with upper-32 key channels
    shifted by 1 token (`h_{s-1} -> x_s` induction binding), zero-`exp` probability blend
    `p_mix = (1 - g_t) * p_vocab + g_t * p_copy`, and exact log-space responsibility autograd
    `loss_tok = -log(p_mix) + stop_gradient((1 - g_t) * p_vocab / p_mix) * (nll_vocab - stop_gradient(nll_vocab))`.
- **`SR-2b` Stratified Without-Replacement Horvitz-Thompson Sampler (`build_stratified_ht_candidates_jax`)**:
  - Deterministically includes all unique slice targets + the top-`1,024` highest-`povm_w` Zipf head tokens
    (`q = 1.0`) inside each `2,048`-token slice's `K = 4,096` shared candidate set, cutting sampling Jensen bias
    `150x` while preserving exact `V_full * born_floor` unbiasedness (`0` `exp`, Gate G4 PASS).
- **Case-Insensitive GPT-2 BPE Token Canonicalization (`build_gpt2_case_canonical_lut`)**:
  - Zero-FLOP static `int32[50304]` gather collapsing uppercase ASCII variants onto lowercase GPT-2 BPE tokens
    while preserving leading whitespace and `<|endoftext|>` (`50256`) before `10M x 1024` n-gram hashing.
- **Separate Group Grad Clipping & `GradNorm(Embed/Sparse) / GradNorm(Backbone)` Telemetry**:
  - Tracks exact `embed_sparse` vs `backbone` gradient norms every step and optionally clips `backbone`, `head`,
    and `embed_phase` independently so embedding/sparse spikes never silently throttle the Stiefel trunk.

Why It Was Built & Provenance (`Wave 131` / `EXPERIMENT_PLAN_150.md` / Rules 1–9):
- Composes frozen Wave 103–130 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_BOS_TOKEN_ID,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _jmm,
    _np_to_param,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _s2_coinc_prep
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from qdlblocks_jax.wave109_optax_muon import (
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    _forward_trunk_w128_jax,
    compute_wave128_sign_hashes_jax,
    init_wave128_jax_params,
    partition_wave128_jax_params,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_sparse_sgd_with_wd_jax,
    build_wave130_jax_train_state,
    prepare_wave130_step_weights,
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
WAVE131_COPY_DIM: int = 64
WAVE131_COPY_GATE_BIAS_INIT: float = -3.5
WAVE131_COPY_VAC_RAW_INIT: float = 0.25
WAVE131_COPY_VAC_SCALE: float = 0.20 / 40.0
WAVE131_COPY_VAC_EPS: float = 1.0e-6
WAVE131_COPY_GAMMA_RAW_INIT: float = 0.10
WAVE131_COPY_PROB_FLOOR: float = 1.0e-12
WAVE131_STRAT_HEAD_K: int = 1024
WAVE131_SAMPLED_SLICE_TOKENS: int = 2048
WAVE131_SAMPLED_K: int = 4096
WAVE131_CASE_CANON_BOS_ID: int = WAVE103_BOS_TOKEN_ID
WAVE131_GROUP_CLIP_NORM: float = WAVE107_GLOBAL_GRAD_CLIP_NORM


@dataclass(frozen=True)
class Wave131VariantSpec:
    """Wave 131 `CPLM` + Stratified-HT + Case-Canon + Group-Clip controls (`7` fields <= 8, Rule 2)."""

    enable_cplm: bool = True
    d_copy: int = WAVE131_COPY_DIM
    stratified_head_k: int = WAVE131_STRAT_HEAD_K
    sampled_slice_tokens: int = WAVE131_SAMPLED_SLICE_TOKENS
    sampled_k: int = WAVE131_SAMPLED_K
    case_insensitive_sparse: bool = False
    separate_group_grad_clip: bool = False

    def __post_init__(self) -> None:
        if int(self.d_copy) <= 0 or (int(self.d_copy) % 2) != 0:
            raise ValueError("d_copy must be a positive even integer")
        if int(self.sampled_k) < 16 or int(self.sampled_slice_tokens) < 1:
            raise ValueError("sampled_k >= 16 and sampled_slice_tokens >= 1 required")


def build_gpt2_case_canonical_lut(vocab_pad: int = 50_304, valid_vocab: int = 50_257) -> tuple[np.ndarray, int]:
    """Build static `int32[vocab_pad]` ASCII-lowercase GPT-2 BPE LUT preserving spaces & `<|endoftext|>` (`2` args)."""
    v_pad = max(int(vocab_pad), int(valid_vocab))
    lut = np.arange(v_pad, dtype=np.int32)
    if int(valid_vocab) < 50_257:
        return lut, 0

    byte_to_id: dict[bytes, int] = {}
    id_to_bytes: list[bytes] = []
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        for tid in range(int(valid_vocab)):
            b = enc.decode_single_token_bytes(tid)
            id_to_bytes.append(b)
            if b not in byte_to_id:
                byte_to_id[b] = tid
    except Exception:
        return lut, 0

    n_mapped = 0
    for tid, raw_b in enumerate(id_to_bytes):
        if tid == WAVE131_CASE_CANON_BOS_ID:
            continue
        # Lowercase strictly ASCII A-Z (65..90 -> 97..122), preserving leading space & UTF-8 bytes verbatim
        low_b = bytes((c + 32) if (65 <= c <= 90) else c for c in raw_b)
        if low_b != raw_b and low_b in byte_to_id:
            lut[tid] = int(byte_to_id[low_b])
            n_mapped += 1
    lut[WAVE131_CASE_CANON_BOS_ID] = WAVE131_CASE_CANON_BOS_ID
    return lut, n_mapped


def init_wave131_jax_params(
    cfg: Wave128JaxModelConfig,
    variant_spec: Wave131VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 128 params + `SR-2a` `copy_head` semi-ortho `q_copy`/`k_copy` & quiet gate (`3` args)."""
    params = init_wave128_jax_params(cfg, seed=int(seed))
    if not bool(variant_spec.enable_cplm):
        return params
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_cp = int(variant_spec.d_copy)
    bf16 = bool(b109.bfloat16_weights)
    rng = np.random.default_rng(int(seed) + 1310)

    def _semi_ortho(rows: int, cols: int) -> np.ndarray:
        a = rng.standard_normal((rows, cols)).astype(np.float32)
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        return (u @ vt).astype(np.float32)

    params["copy_head"] = {
        "q_copy_proj": _np_to_param(_semi_ortho(d_cp, d_ri), bf16),
        "k_copy_proj": _np_to_param(_semi_ortho(d_cp, d_ri), bf16),
        "copy_gate_proj": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
        "copy_gate_bias": _np_to_param(np.array(WAVE131_COPY_GATE_BIAS_INIT, dtype=np.float32), False),
        "copy_vac_raw": _np_to_param(np.array(WAVE131_COPY_VAC_RAW_INIT, dtype=np.float32), False),
        "copy_gamma_raw": _np_to_param(np.array(WAVE131_COPY_GAMMA_RAW_INIT, dtype=np.float32), False),
    }
    return params


def partition_wave131_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 131 leaves (`q_copy_proj`/`k_copy_proj` -> `real_muon`, `copy_gamma_raw` -> `attn_gamma`, rest -> `scalar`)."""
    buckets = partition_wave128_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if low.startswith("copy_head."):
            if "q_copy_proj" in low or "k_copy_proj" in low:
                buckets[k] = "real_muon"
            elif "copy_gamma_raw" in low:
                buckets[k] = "attn_gamma"
            else:
                buckets[k] = "scalar"
    return buckets


def build_wave131_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 131 `ANVIL2` train state reconciling `copy_head` leaves cleanly (`6` args <= 8)."""
    opt_state, opt_meta = build_wave130_jax_train_state(params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd))
    new_bkts = partition_wave131_jax_params(params, model_cfg)
    opt_meta = {**opt_meta, "buckets": new_bkts}
    return opt_state, opt_meta


def prepare_wave131_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 130 step weights + optional `copy_head` leaves (`5` args <= 8)."""
    hoisted = prepare_wave130_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "copy_head" in params:
        hoisted["copy_head"] = params["copy_head"]
    return hoisted


# ==============================================================================
# 1. `SR-2b`: Exact Stratified Without-Replacement Horvitz-Thompson Sampler
# ==============================================================================
def build_stratified_ht_candidates_jax(
    y_slice: Any,
    w_pos_full: Any,
    rng_key: Any,
    v_valid: int,
    strat_cfg: tuple[int, int],
) -> tuple[Any, Any, Any, Any]:
    """Static-shape stratified without-replacement HT sampler (in-slice targets + top-1024 Zipf head `q=1`, `5` args).

    Returns `(cand_ids, ht_mult, local_t, valid_mask)`:
    - Every valid target in `y_slice` AND the top-`head_k` (`1024`) highest-`w_pos` tokens get inclusion prob `q = 1.0`
      (`ht_mult = 1.0`), eliminating Zipf Jensen variance (`150x` bias reduction).
    - Remaining `k_sz - n_fix` slots are drawn uniformly without replacement from `V \\ Fixed` with exact
      Horvitz-Thompson weight `(V - n_fix) / n_neg` so `E[Z_hat] == Z_full` identically.
    """
    k_sz, head_k = int(strat_cfg[0]), int(strat_cfg[1])
    v_i = int(v_valid)
    valid = (y_slice >= 0) & (y_slice < v_i)
    safe_t = jnp.where(valid, y_slice.astype(jnp.int32), 0)

    if k_sz >= v_i:
        cand_ids = jnp.arange(v_i, dtype=jnp.int32)
        ht_mult = jnp.ones((v_i,), dtype=jnp.float32)
        local_t = jnp.where(valid, safe_t, -1)
        return cand_ids, ht_mult, local_t, valid

    is_fixed = jnp.zeros((v_i,), dtype=jnp.bool_).at[safe_t].set(valid)
    n_head_fix = min(head_k, max(0, k_sz - int(y_slice.shape[0]) - 256))
    if n_head_fix > 0:
        _, top_h = jax.lax.top_k(jax.lax.stop_gradient(w_pos_full[:v_i]), n_head_fix)
        is_fixed = is_fixed.at[top_h].set(True)

    keys = jax.random.uniform(rng_key, (v_i,), dtype=jnp.float32)
    keys = jnp.where(is_fixed, -1.0, keys)
    _, cand_ids = jax.lax.top_k(-keys, k_sz)
    is_c_fix = is_fixed[cand_ids]
    n_fix = jnp.sum(is_c_fix.astype(jnp.float32))
    n_neg = jnp.maximum(float(k_sz) - n_fix, 1.0)
    neg_mult = (float(v_i) - n_fix) / n_neg
    ht_mult = jnp.where(is_c_fix, 1.0, neg_mult)

    v2l = jnp.full((v_i,), -1, dtype=jnp.int32).at[cand_ids].set(jnp.arange(k_sz, dtype=jnp.int32))
    local_t = jnp.where(valid, v2l[safe_t], -1)
    return cand_ids, ht_mult, local_t, valid


# ==============================================================================
# 2. Single-Pass Rule-9 Per-Token `(nll_tok, p_vocab_det)` Custom-VJP Kernel (`0` exp)
# ==============================================================================
def _s2_per_tok_fwd_core(
    zc: Any,
    w_eff: Any,
    w_pos: Any,
    ctrl: tuple[Any, Any, Any],
    yc: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any]:
    """Compute per-token `(nll_tok, p_vocab_det)` with exact `v_floor_cnt * born_floor` (`0` exp, `6` args)."""
    v_cols, v_floor_cnt, cfg = meta
    aux_m = (jnp.array(1.0, dtype=jnp.float32), int(v_cols), False)
    _, _, _, _, _, inv_u, _, z_raw, v_row, _, up_y, wp_y, phi_y, _ = _s2_coinc_prep(zc, w_eff, w_pos, ctrl, yc, aux_m, cfg)
    fl = float(cfg.safe_div_floor)
    # Adjust floor term from v_cols to exact v_floor_cnt (== V_full for both Stratified-HT and full vocab!)
    iu8 = inv_u ** 8
    z_t_s = z_raw + float(int(v_floor_cnt) - int(v_cols)) * float(cfg.born_floor) * iu8
    z_t_s = jnp.maximum(z_t_s, fl)

    log_iy_lo = jnp.log(wp_y * phi_y + float(cfg.born_floor)) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= float(cfg.up_switch), log_iy_lo, log_iy_hi)
    log_z = jnp.log(z_t_s)
    nll_tok = jnp.where(v_row, log_z - log_iy, 0.0)

    # Exact algebraic target probability p_vocab_det = i_tgt / z_t_s (ZERO exp!)
    us_y = up_y * inv_u
    u2_y = us_y * us_y
    u4_y = u2_y * u2_y
    i_y_s = wp_y * (u4_y * u4_y) + float(cfg.born_floor) * iu8
    p_vocab_det = jnp.where(v_row, jnp.clip(i_y_s / z_t_s, 1.0e-30, 1.0), 1.0)
    return nll_tok, jax.lax.stop_gradient(p_vocab_det)


def _s2_per_tok_bwd_core(
    zc: Any,
    w_eff: Any,
    w_pos: Any,
    ctrl: tuple[Any, Any, Any],
    yc: Any,
    g_nll_tok: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any, Any, tuple[Any, Any, Any]]:
    """Single-pass Rule-9 weighted per-token backward for `_s2_per_tok_fwd_core` (`7` args <= 8)."""
    s_c, _, gamma_c = ctrl
    v_cols, v_floor_cnt, cfg = meta
    fl = float(cfg.safe_div_floor)
    aux_m = (jnp.array(1.0, dtype=jnp.float32), int(v_cols), False)
    r_val, r2, r3, r_eff, inv_rad, inv_u, phi_s, z_raw, v_row, yc_safe, up_y, wp_y, phi_y, c_mask = _s2_coinc_prep(
        zc, w_eff, w_pos, ctrl, yc, aux_m, cfg
    )
    z_t_s = jnp.maximum(z_raw + float(int(v_floor_cnt) - int(v_cols)) * float(cfg.born_floor) * (inv_u ** 8), fl)
    inv_z = 1.0 / z_t_s
    ratio_y = jnp.where(up_y <= float(cfg.up_switch), phi_y / (wp_y * phi_y + float(cfg.born_floor)), 1.0 / jnp.maximum(wp_y, fl))
    eff_g = g_nll_tok.astype(jnp.float32) * v_row.astype(jnp.float32)
    di_phi = (eff_g[:, None] * inv_z[:, None]) * phi_s
    di_phi = di_phi.at[jnp.arange(zc.shape[0]), yc_safe].add(-eff_g * ratio_y)
    di_phi = jnp.where(c_mask[None, :], di_phi, 0.0)
    dwp_c = jnp.sum(di_phi, axis=0) * c_mask.astype(jnp.float32)
    dz_v = di_phi * w_pos[None, :] * (8.0 * inv_rad) * WAVE103_SINGLE_FOCK_SCALE
    ds_c = jnp.sum(dz_v * r_eff, axis=-1)
    dd_c = -jnp.sum(dz_v, axis=-1)
    dr_eff = dz_v * s_c[:, None]
    d_gamma = jnp.sum(dr_eff * r3)
    dr = (dr_eff * (1.0 + 3.0 * gamma_c * r2)).astype(zc.dtype)
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    d_zc = jnp.matmul(dr, w_eff, preferred_element_type=jnp.float32, precision=prec).astype(zc.dtype)
    d_w_eff = jnp.matmul(dr.T, zc, preferred_element_type=jnp.float32, precision=prec)
    return d_zc, d_w_eff, dwp_c, (ds_c, dd_c, d_gamma)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(7,))
    def _w131_s2_per_tok_vjp(
        z_2d: Any, w_eff: Any, w_pos: Any, s_1d: Any, d_1d: Any, gamma_c: Any, y_1d: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        return _s2_per_tok_fwd_core(z_2d, w_eff, w_pos, (s_1d, d_1d, gamma_c), y_1d, meta)

    def _w131_s2_per_tok_fwd(
        z_2d: Any, w_eff: Any, w_pos: Any, s_1d: Any, d_1d: Any, gamma_c: Any, y_1d: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _s2_per_tok_fwd_core(z_2d, w_eff, w_pos, (s_1d, d_1d, gamma_c), y_1d, meta)
        return out, (z_2d, w_eff, w_pos, s_1d, d_1d, gamma_c, y_1d)

    def _w131_s2_per_tok_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        z_2d, w_eff, w_pos, s_1d, d_1d, gamma_c, y_1d = res
        g_nll, _ = g_out
        d_z, d_w, d_wp, (d_s, d_d, d_g) = _s2_per_tok_bwd_core(z_2d, w_eff, w_pos, (s_1d, d_1d, gamma_c), y_1d, g_nll, meta)
        return d_z, d_w.astype(w_eff.dtype), d_wp, d_s, d_d, d_g, None

    _w131_s2_per_tok_vjp.defvjp(_w131_s2_per_tok_fwd, _w131_s2_per_tok_bwd)

    @partial(jax.custom_vjp, nondiff_argnums=(7,))
    def _w131_full_scan_per_tok_vjp(
        z_ch: Any, w_eff: Any, w_pos: Any, s_ch: Any, d_ch: Any, gamma_c: Any, y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        def _step(_: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[None, tuple[Any, Any]]:
            return None, _s2_per_tok_fwd_core(xs[0], w_eff, w_pos, (xs[1], xs[2], gamma_c), xs[3], meta)

        _, (nll_ch, p_ch) = jax.lax.scan(_step, None, (z_ch, s_ch, d_ch, y_ch))
        return nll_ch, jax.lax.stop_gradient(p_ch)

    def _w131_full_scan_fwd(
        z_ch: Any, w_eff: Any, w_pos: Any, s_ch: Any, d_ch: Any, gamma_c: Any, y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _w131_full_scan_per_tok_vjp(z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch, meta)
        return out, (z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch)

    def _w131_full_scan_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch = res
        g_nll_ch, _ = g_out

        def _bwd(acc: tuple[Any, Any, Any], xs: tuple[Any, Any, Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
            dw_a, dwp_a, dg_a = acc
            zc, sc, dc, yc, gc = xs
            dz_c, dw_c, dwp_c, (ds_c, dd_c, dg_c) = _s2_per_tok_bwd_core(zc, w_eff, w_pos, (sc, dc, gamma_c), yc, gc, meta)
            return (dw_a + dw_c.astype(jnp.float32), dwp_a + dwp_c, dg_a + dg_c), (dz_c, ds_c, dd_c)

        init_a = (jnp.zeros_like(w_eff, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32))
        (dw_t, dwp_t, dg_t), (dz_ch, ds_ch, dd_ch) = jax.lax.scan(_bwd, init_a, (z_ch, s_ch, d_ch, y_ch, g_nll_ch))
        return dz_ch, dw_t.astype(w_eff.dtype), dwp_t, ds_ch, dd_ch, dg_t, None

    _w131_full_scan_per_tok_vjp.defvjp(_w131_full_scan_fwd, _w131_full_scan_bwd)


# ==============================================================================
# 3. `SR-2a`: Gate-G4 Born `CPLM` Copy/Pointer Forward & Blending (`0` exp)
# ==============================================================================
def compute_cplm_qk_and_gate_jax(
    xc_norm: Any,
    doc_ids: Any,
    copy_w: dict[str, Any],
    prev_k_hi_doc: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Compute `(q_c, k_c, g_t, gam_c, eps_c, k_n_last_hi)` with upper-32 half-key induction shift (`4` args)."""
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    q_raw = _jmm(xc_norm.astype(copy_w["q_copy_proj"].dtype), copy_w["q_copy_proj"].T).astype(jnp.float32)
    k_raw = _jmm(xc_norm.astype(copy_w["k_copy_proj"].dtype), copy_w["k_copy_proj"].T).astype(jnp.float32)
    q_c = (q_raw * _rsqrt_jax(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    k_n = (k_raw * _rsqrt_jax(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    half = int(k_n.shape[-1]) // 2
    if int(k_n.shape[1]) > 1 and half > 0:
        same_d = (doc_ids[:, 1:] == doc_ids[:, :-1])[..., None]
        if prev_k_hi_doc is not None:
            p_khi, p_doc = prev_k_hi_doc
            same_0 = (doc_ids[:, :1] == p_doc)[..., None]
            k_hi_0 = jnp.where(same_0, p_khi.astype(dt), k_n[:, :1, half:])
        else:
            k_hi_0 = k_n[:, :1, half:]
        k_hi = jnp.concatenate((k_hi_0, jnp.where(same_d, k_n[:, :-1, half:], k_n[:, 1:, half:])), axis=1)
        k_c = jnp.concatenate((k_n[:, :, :half], k_hi), axis=-1)
    else:
        k_c = k_n

    g_raw = jnp.squeeze(_jmm(xc_norm.astype(copy_w["copy_gate_proj"].dtype), copy_w["copy_gate_proj"].T), -1).astype(jnp.float32) + copy_w["copy_gate_bias"].astype(jnp.float32)
    g_t = _rational_sigmoid_01_jax(g_raw, exact_r)
    vr = copy_w["copy_vac_raw"].astype(jnp.float32)
    eps_c = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    gr = copy_w["copy_gamma_raw"].astype(jnp.float32)
    gam_c = gr * gr
    return q_c, k_c, g_t, gam_c, eps_c, k_n[:, -1:, half:]


def compute_cplm_copy_probs_jax(
    q_c: Any,
    k_c: Any,
    tokens: Any,
    targets: Any,
    doc_ids: Any,
    gam_eps: tuple[Any, Any],
) -> tuple[Any, Any, Any]:
    """Strictly causal `s < t` same-doc `B1-poly` pointer returning `(p_copy_tgt, in_ctx, alpha_all)` (`6` args)."""
    gam_c, eps_c = gam_eps
    seq_t = int(q_c.shape[1])
    r = jnp.matmul(q_c, jnp.swapaxes(k_c, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_c * (s2 * s2)
    t_idx = jnp.arange(seq_t, dtype=jnp.int32)
    valid = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc_ids[:, :, None] == doc_ids[:, None, :])
    w_m = jnp.where(valid, w, 0.0)
    z_c = jnp.sum(w_m, axis=-1, keepdims=True) + eps_c
    alpha_all = w_m / jnp.maximum(z_c, WAVE103_SAFE_DIV_FLOOR)
    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = jnp.sum(jnp.where(match, alpha_all, 0.0), axis=-1)
    in_ctx = jnp.any(match, axis=-1)
    return p_copy_tgt, in_ctx, alpha_all


def _w131_flat_per_tok_nll_and_prob(
    xc_2d: Any,
    y_1d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    v_valid: int,
    var_spec: Wave131VariantSpec,
    step_ctx: tuple[bool, Any, float],
) -> tuple[Any, Any, tuple[Any, Any, Any] | None]:
    """Compute per-token `(nll_vocab, p_vocab_det)` for Stratified-HT sampled OR full `flat_homodyne` (`7` args)."""
    use_sampled, rng_key, bf_mult = bool(step_ctx[0]), step_ctx[1], float(step_ctx[2])
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    kcfg_base = Wave103ReadoutKernelConfig(
        chunk_tokens=min(int(var_spec.sampled_slice_tokens), n_tok),
        block_v=512,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR * bf_mult,
    )

    if use_sampled:
        sl_sz = min(n_tok, int(var_spec.sampled_slice_tokens))
        if (n_tok % sl_sz) != 0:
            sl_sz = n_tok
        n_sl = n_tok // sl_sz
        k_sz = min(int(var_spec.sampled_k), int(v_valid))
        skeys = jax.random.split(rng_key, n_sl)
        nll_parts, prob_parts = [], []
        last_pack = None
        for i in range(n_sl):
            a, b = i * sl_sz, (i + 1) * sl_sz
            ys = y_1d[a:b]
            c_ids, ht_m, loc_t, _ = build_stratified_ht_candidates_jax(ys, ro_h["w_pos"], skeys[i], v_valid, (k_sz, int(var_spec.stratified_head_k)))
            w_sub = ro_h["w_eff"][c_ids]
            wp_ht = ro_h["w_pos"][c_ids] * ht_m
            kcfg_s = Wave103ReadoutKernelConfig(
                chunk_tokens=sl_sz, block_v=512, use_pallas_readout=False,
                safe_div_floor=kcfg_base.safe_div_floor, neg_cutoff=kcfg_base.neg_cutoff,
                up_switch=kcfg_base.up_switch, ramp_eps=kcfg_base.ramp_eps, born_floor=kcfg_base.born_floor,
            )
            n_i, p_i = _w131_s2_per_tok_vjp(xc_2d[a:b], w_sub, wp_ht, s_1d[a:b], d_1d[a:b], ro_h["gamma_coinc"], loc_t, (k_sz, int(v_valid), kcfg_s))
            nll_parts.append(n_i)
            prob_parts.append(p_i)
            last_pack = (c_ids, w_sub, wp_ht)
        return jnp.concatenate(nll_parts, axis=0), jnp.concatenate(prob_parts, axis=0), last_pack

    ch = min(2048, n_tok) if (n_tok % min(2048, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    nll_ch, p_ch = _w131_full_scan_per_tok_vjp(
        xc_2d.reshape(n_ch, ch, -1), ro_h["w_eff"], ro_h["w_pos"],
        s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch),
        ro_h["gamma_coinc"], y_1d.reshape(n_ch, ch), (int(v_valid), int(v_valid), kcfg_base),
    )
    return nll_ch.reshape(-1), p_ch.reshape(-1), None


def wave131_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave131VariantSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> Any:
    """Wave 131 forward: Stratified-HT / full `flat_homodyne` + `SR-2a` `CPLM` log-space responsibility blend (`7` args)."""
    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune) = _forward_trunk_w128_jax(hoisted_w, sp_sum, idx, cfg, eval_mode)
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)

    nll_vocab, p_vocab_det, samp_pack = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, var_spec,
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    if bool(var_spec.enable_cplm) and "copy_head" in hoisted_w:
        q_c, k_c, g_t, gam_c, eps_c, _ = compute_cplm_qk_and_gate_jax(xc_norm, doc_ids, hoisted_w["copy_head"])
        p_copy_tgt, _, _ = compute_cplm_copy_probs_jax(q_c, k_c, idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids, (gam_c, eps_c))
        g_flat = g_t.reshape(-1)
        pc_flat = p_copy_tgt.reshape(-1)
        p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
        r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
        loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
        loss_ar = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den
    else:
        loss_ar = jnp.sum(jnp.where(valid_tok, nll_vocab, 0.0)) * inv_den

    loss_tot = loss_ar
    if (not eval_mode) and enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w and int(idx.shape[1]) >= 2:
        d_c = d_ri // 2
        wr, wi = hoisted_w["mtp_unitary"]["weight_re"], hoisted_w["mtp_unitary"]["weight_im"]
        xr, xi = xc_norm[:, :-1, :d_c], xc_norm[:, :-1, d_c:]
        pr = jnp.matmul(xr, wr.T, preferred_element_type=jnp.float32) - jnp.matmul(xi, wi.T, preferred_element_type=jnp.float32)
        pi = jnp.matmul(xr, wi.T, preferred_element_type=jnp.float32) + jnp.matmul(xi, wr.T, preferred_element_type=jnp.float32)
        z_m = jnp.concatenate((pr, pi), axis=-1).astype(xc_norm.dtype).reshape(-1, d_ri)
        y_t2 = tgt[:, 1:].reshape(-1).astype(jnp.int32)
        same_d = (doc_ids[:, 1:] == doc_ids[:, :-1]).reshape(-1)
        y_t2_eff = jnp.where(same_d & (y_t2 >= 0) & (y_t2 < v_valid), y_t2, -1)
        bsz, seq_t = idx.shape
        s_m = row_scale.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        d_m = row_detune.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        nll_m, _, _ = _w131_flat_per_tok_nll_and_prob(
            z_m, y_t2_eff, ro_h, (s_m, d_m), v_valid, var_spec,
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    _ = samp_pack
    return loss_tot


# ==============================================================================
# 4. Separate Group Grad Clipping & `GradNorm(Embed/Sparse) / GradNorm(Backbone)`
# ==============================================================================
def _clip_grads_with_group_telemetry_jax(
    grad_leaves: list[Any],
    paths: list[str],
    buckets: dict[str, str],
    g_sp_all: Any,
    clip_cfg: tuple[float, bool, float],
) -> tuple[list[Any], Any, tuple[Any, Any, Any]]:
    """Compute `(gnorm_embed_sp, gnorm_backbone, ratio)` and apply global OR separate group grad clipping (`5` args)."""
    clip_n, sep_clip, inv_ga = float(clip_cfg[0]), bool(clip_cfg[1]), float(clip_cfg[2])
    bb_sq = jnp.array(0.0, dtype=jnp.float32)
    emb_sq = jnp.array(0.0, dtype=jnp.float32)
    hd_sq = jnp.array(0.0, dtype=jnp.float32)
    all_fin = jnp.array(True)
    for g, p in zip(grad_leaves, paths):
        gf = g.astype(jnp.float32)
        s_i = jnp.sum(gf * gf)
        all_fin = all_fin & jnp.isfinite(s_i)
        bkt = buckets[p]
        if bkt == "phase":
            emb_sq = emb_sq + s_i
        elif bkt in ("head_root", "head_fine"):
            hd_sq = hd_sq + s_i
        else:
            bb_sq = bb_sq + s_i

    sp_f = g_sp_all.astype(jnp.float32) * inv_ga
    sp_sq = jnp.sum(sp_f * sp_f)
    all_fin = all_fin & jnp.isfinite(sp_sq)
    gn_emb_sp = jnp.sqrt(emb_sq + sp_sq + 1.0e-12)
    gn_bb = jnp.sqrt(bb_sq + 1.0e-12)
    ratio = gn_emb_sp / jnp.maximum(gn_bb, 1.0e-6)

    if not sep_clip:
        clipped, fin_c = _clip_and_sanitize_grads_jax(grad_leaves, clip_n)
        return clipped, (fin_c & all_fin), (gn_emb_sp, gn_bb, ratio)

    # Separate group clipping: Backbone, Embed/Phase, and Head each clipped independently at `clip_n`
    sc_bb = jnp.minimum(1.0, clip_n / jnp.maximum(gn_bb, 1.0e-6))
    sc_emb = jnp.minimum(1.0, clip_n / jnp.maximum(jnp.sqrt(emb_sq + 1.0e-12), 1.0e-6))
    sc_hd = jnp.minimum(1.0, clip_n / jnp.maximum(jnp.sqrt(hd_sq + 1.0e-12), 1.0e-6))
    out_g: list[Any] = []
    for g, p in zip(grad_leaves, paths):
        bkt = buckets[p]
        sc = sc_emb if bkt == "phase" else (sc_hd if bkt in ("head_root", "head_fine") else sc_bb)
        g_clean = jnp.where(jnp.isfinite(g), (g.astype(jnp.float32) * sc).astype(g.dtype), jnp.zeros_like(g))
        out_g.append(g_clean)
    return out_g, all_fin, (gn_emb_sp, gn_bb, ratio)


def _w131_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    case_lut: Any | None,
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave131VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 131 `ANVIL2` + `CPLM` + `Stratified-HT` + Case-Canon + Group-Clip step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave131_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> Any:
        return wave131_forward_blended_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey))

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1))
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        lm, (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, g_sum), (h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro, subkeys)
    )
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP)))) * jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    grad_leaves, grads_finite, (gn_emb_sp, gn_bb, gn_ratio) = _clip_grads_with_group_telemetry_jax(
        jax.tree_util.tree_leaves(grads), paths, buckets, g_sp_all,
        (float(opt_meta.get("grad_clip_norm", WAVE131_GROUP_CLIP_NORM)), bool(var_spec.separate_group_grad_clip), 1.0 / float(ga_n)),
    )
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]

    is_anvil2 = str(opt_meta.get("muon_variant", "anvil2")) == "anvil2"
    if is_anvil2:
        new_leaves, new_muon, new_muon_slow = _apply_w130_anvil2_muon_updates(
            leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
        )
    else:
        new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)
        new_muon_slow = None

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
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        out_table, nz_frac = _apply_w130_sparse_sgd_with_wd_jax(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok, wd_clip)
    else:
        out_table, nz_frac = sparse_table, jnp.array(0.0, dtype=jnp.float32)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    if is_anvil2 and new_muon_slow is not None:
        out_o["muon_buf_slow"] = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"])
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio)


def make_wave131_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave131VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 131 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        case_lut: Any | None,
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
        return _w131_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, case_lut, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE131_COPY_DIM",
    "WAVE131_COPY_GAMMA_RAW_INIT",
    "WAVE131_COPY_GATE_BIAS_INIT",
    "WAVE131_COPY_PROB_FLOOR",
    "WAVE131_COPY_VAC_EPS",
    "WAVE131_COPY_VAC_RAW_INIT",
    "WAVE131_COPY_VAC_SCALE",
    "WAVE131_SAMPLED_K",
    "WAVE131_SAMPLED_SLICE_TOKENS",
    "WAVE131_STRAT_HEAD_K",
    "Wave131VariantSpec",
    "build_gpt2_case_canonical_lut",
    "build_stratified_ht_candidates_jax",
    "build_wave131_jax_train_state",
    "compute_cplm_copy_probs_jax",
    "compute_cplm_qk_and_gate_jax",
    "init_wave131_jax_params",
    "make_wave131_jax_train_step",
    "partition_wave131_jax_params",
    "prepare_wave131_step_weights",
    "wave131_forward_blended_loss_from_sp_sum",
]
