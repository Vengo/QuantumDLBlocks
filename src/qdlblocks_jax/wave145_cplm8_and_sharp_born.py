r"""Wave 145 Primitives: `8H` Phrase-Convolved `Canon-CPLM` + `Walsh-128 m4` & Bounded Rational Born Sharpness.

When to Use This Building Block:
- **`8H` Phrase-Convolved `Canon-CPLM` + `Walsh-128 m4` (`Arm T2`)**:
  - Doubles `CPLM` from `4H (0,1,2,3)` to `8H (0,0,1,1,2,2,3,3)` (`512d` Q/K total, `8` independent `64×64` Grams in
    `ANVIL2`), applies zero-initialized `<BOS>`-isolated causal `k = 4` `Canon-Cq` & `Canon-Ck` (`(4, 512)`, `1×` LR,
    `0` WD, `(B, 3, 512)` carry buffers) directly on `q_copy` and `k_copy` for 4-token contextual phrase matching across
    the full `2048` window and across chunk boundaries, and extends `Walsh-128` to `[m1, m2, m3, m4]` (`a^2 = [1, 8,
    32, 128]`, reusing `prev_q3` from `copy_tok_cache` with zero new token carry arrays and zero `<BOS>` leakage).
- **100% Gate-G4 Per-Token Bounded Rational Born Sharpness (`Arm T3 Branch B`)**:
  - Transforms the unnormalized `flat_homodyne` Born score `s2 = up^8` into
    `score(i, v) = s2 * (1.0 + γ(h_i) * (s2 / (1.0 + s2)))` where `γ(h_i) = 4.0 * rational_sigmoid_01(W_γ @ rms_norm(h_i) + b_γ)`
    (`W_γ = 0.0`, `b_γ = -6.0`, `1×` `4.5e-4` LR, `0` WD, `0` extra GEMMs, `0` extra HBM, `0` `exp`/`sqrt`).
  - Because `s2 / (1 + s2)` is evaluated on unscaled `min(up, 1e3)^8` strictly independent of candidate-set `up_max`,
    `E[Z_hat] == Z_full` remains 100% unbiased under Stratified-HT, with exact single-pass Rule-9 `custom_vjp` backward.

Why It Was Built & Provenance (`Wave 145` / `EXPERIMENT_PLAN_164.md` / Rules 1–9):
- Composes frozen Wave 103–144 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any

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
    WAVE103_NORM_EPS,
    _jmm,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave128_speedrun_model import WAVE128_CARRY_KV_GLOBAL_CAP
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_VAC_EPS,
    WAVE131_COPY_VAC_SCALE,
    Wave131VariantSpec,
    _w131_flat_per_tok_nll_and_prob,
    build_stratified_ht_candidates_jax,
)
from qdlblocks_jax.wave132_768w_kraus_bath import _shift_upper_half_keys_jax
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    WAVE133_SIMPLEX_EPS,
    WAVE133_WALSH_A1_RAW_INIT,
    WAVE133_WALSH_A2_RAW_INIT,
    WAVE133_WALSH_A3_RAW_INIT,
    compute_walsh_exact_id_alpha_jax,
    compute_walsh_token_purity_jax,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import WAVE134_COPY_SHIFTS_4H
from qdlblocks_jax.wave140_canon_and_dual_engram import apply_wave140_causal_canon_k4_jax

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
WAVE145_COPY_SHIFTS_4H: tuple[int, ...] = WAVE134_COPY_SHIFTS_4H
WAVE145_COPY_SHIFTS_8H: tuple[int, ...] = (0, 0, 1, 1, 2, 2, 3, 3)
WAVE145_WALSH_A4_RAW_INIT: float = math.sqrt(128.0)
WAVE145_WALSH_A_RAW_INIT_M4: tuple[float, float, float, float] = (
    WAVE133_WALSH_A1_RAW_INIT,
    WAVE133_WALSH_A2_RAW_INIT,
    WAVE133_WALSH_A3_RAW_INIT,
    WAVE145_WALSH_A4_RAW_INIT,
)
WAVE145_SHARP_GAMMA_MAX: float = 4.0
WAVE145_SHARP_BIAS_INIT: float = -6.0
WAVE145_SHARP_UP_SAT_CAP: float = 1.0e3


def resolve_wave145_copy_shifts(cplm_num_heads: int) -> tuple[int, ...]:
    """Return `(0,1,2,3)` for `4H` or `(0,0,1,1,2,2,3,3)` for `8H` (`1` arg)."""
    if int(cplm_num_heads) == 4:
        return WAVE145_COPY_SHIFTS_4H
    if int(cplm_num_heads) == 8:
        return WAVE145_COPY_SHIFTS_8H
    raise ValueError(f"Unsupported Wave 145 cplm_num_heads={cplm_num_heads!r}; expected 4 or 8")


# ==============================================================================
# 1. `4H / 8H` Phrase-Convolved `Canon-CPLM` + `Walsh-128 m4` (`0` `<BOS>` Leak)
# ==============================================================================
def compute_wave145_cplm_qk_and_gates_jax(
    xc_norm: Any,
    doc_ids: Any,
    copy_w: dict[str, Any],
    shifts: tuple[int, ...],
    prev_carry: tuple[Any, Any, Any, Any] | None = None,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any], tuple[Any, Any, Any]]:
    """Compute `4H/8H` `(q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), (last3_hi, last3_cq, last3_ck))` (`5` args).

    When `canon_cq` & `canon_ck` exist in `copy_w`, applies zero-init `<BOS>`-isolated causal `k=4` depthwise conv on
    the `(B, T, H_cp * d_cp)` pre-norm projections before unit normalization and upper-half induction shifting.
    `prev_carry = (copy_prev_k_hi, prev_doc3, canon_cq_cache, canon_ck_cache)` gives exact `< 2e-5` carry parity.
    """
    bsz, seq_t, d_ri = xc_norm.shape
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    h_cp = len(shifts)
    q_w, k_w = copy_w["q_copy_proj"], copy_w["k_copy_proj"]
    d_cp = int(q_w.shape[-2])
    half = d_cp // 2
    d_tot = h_cp * d_cp

    q_flat = _jmm(xc_norm.astype(q_w.dtype), q_w.reshape(d_tot, d_ri).T).astype(dt)
    k_flat = _jmm(xc_norm.astype(k_w.dtype), k_w.reshape(d_tot, d_ri).T).astype(dt)
    if seq_t >= 3:
        last3_cq, last3_ck = q_flat[:, -3:, :], k_flat[:, -3:, :]
    else:
        pad_n = 3 - seq_t
        last3_cq = jnp.concatenate((jnp.zeros((bsz, pad_n, d_tot), dtype=dt), q_flat), axis=1)
        last3_ck = jnp.concatenate((jnp.zeros((bsz, pad_n, d_tot), dtype=dt), k_flat), axis=1)

    if "canon_cq" in copy_w and "canon_ck" in copy_w:
        pc_q = (prev_carry[2], prev_carry[1]) if (prev_carry is not None and prev_carry[2] is not None) else None
        pc_k = (prev_carry[3], prev_carry[1]) if (prev_carry is not None and prev_carry[3] is not None) else None
        q_flat = apply_wave140_causal_canon_k4_jax(q_flat, doc_ids, copy_w["canon_cq"], pc_q)
        k_flat = apply_wave140_causal_canon_k4_jax(k_flat, doc_ids, copy_w["canon_ck"], pc_k)

    q_raw = q_flat.astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    k_raw = k_flat.astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    q_h = (q_raw * _rsqrt_jax(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    k_n = (k_raw * _rsqrt_jax(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    k_shifted: list[Any] = []
    for hi_idx, sh in enumerate(shifts):
        if int(sh) <= 0:
            k_shifted.append(k_n[:, :, hi_idx, :])
        else:
            prev_hd = (prev_carry[0][:, hi_idx, :, :], prev_carry[1]) if prev_carry is not None else None
            k_shifted.append(_shift_upper_half_keys_jax(k_n[:, :, hi_idx, :], doc_ids, int(sh), prev_hd))
    k_h = jnp.stack(k_shifted, axis=2)

    k_hi_all = jnp.swapaxes(k_n[:, :, :, half:], 1, 2)
    if seq_t >= 3:
        last3_hi = k_hi_all[:, :, -3:, :]
    else:
        last3_hi = jnp.concatenate((jnp.zeros((bsz, h_cp, 3 - seq_t, half), dtype=dt), k_hi_all), axis=2)

    g_raw = jnp.squeeze(_jmm(xc_norm.astype(copy_w["copy_gate_proj"].dtype), copy_w["copy_gate_proj"].T), -1).astype(jnp.float32) + copy_w["copy_gate_bias"].astype(jnp.float32)
    g_tot = _rational_sigmoid_01_jax(g_raw, exact_r)

    m_proj = copy_w["copy_head_mix_proj"]
    m_raw = _jmm(xc_norm.astype(m_proj.dtype), m_proj.T).astype(jnp.float32) + copy_w["copy_head_mix_bias"].astype(jnp.float32)
    u_h = _rational_sigmoid_01_jax(m_raw, exact_r) + WAVE133_SIMPLEX_EPS
    w_simplex = u_h / jnp.sum(u_h, axis=-1, keepdims=True)

    vr = copy_w["copy_vac_raw"].astype(jnp.float32).reshape(-1)
    eps_h = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    gr = copy_w["copy_gamma_raw"].astype(jnp.float32).reshape(-1)
    gam_h = gr * gr
    return q_h, k_h, (g_tot, w_simplex), (gam_h, eps_h), (last3_hi, last3_cq, last3_ck)


def compute_walsh_exact_id_m4_alpha_jax(
    q_tok_doc: tuple[Any, Any],
    k_tok_doc: tuple[Any, Any],
    valid_mask: Any,
    wh_book: Any,
    copy_w: dict[str, Any],
    prev_q3: tuple[Any, Any] | None = None,
) -> Any:
    """Dedicated `128`-D `GF(2)` Walsh exact-ID head with `[m1, m2, m3, m4]` 4-token phrase lock-in (`6` args).

    - Reuses `prev_q3` (`copy_tok_cache[:, -3:]`, `copy_doc_cache[:, -3:]`) for exact cross-chunk `carry_kv` parity.
    - Zero `ReLU`, zero `exp`, strictly `<BOS>`-isolated (`doc[t] == doc[t - lag]` & `k_doc[s] == k_doc[s - 1]`).
    """
    q_tok, q_doc = q_tok_doc[0].astype(jnp.int32), q_tok_doc[1].astype(jnp.int32)
    k_tok, k_doc = k_tok_doc[0].astype(jnp.int32), k_tok_doc[1].astype(jnp.int32)
    bsz, v_pad = int(q_tok.shape[0]), int(wh_book.shape[0])

    if prev_q3 is not None:
        q_ext = jnp.concatenate((prev_q3[0].astype(jnp.int32)[:, -3:], q_tok), axis=1)
        qd_ext = jnp.concatenate((prev_q3[1].astype(jnp.int32)[:, -3:], q_doc), axis=1)
    else:
        q_ext = jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.int32), q_tok), axis=1)
        qd_ext = jnp.concatenate((jnp.full((bsz, 3), -999, dtype=jnp.int32), q_doc), axis=1)

    k_prev1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), k_tok[:, :-1]), axis=1)
    k_has_p1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), (k_doc[:, 1:] == k_doc[:, :-1]) & (k_doc[:, 1:] >= 0)), axis=1)
    k_prev1_ext = jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.int32), k_prev1), axis=1)
    kp1_mask_ext = jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.bool_), k_has_p1), axis=1)

    q_wh = wh_book[jnp.clip(q_ext, 0, v_pad - 1)]
    k_wh = wh_book[jnp.clip(k_prev1_ext, 0, v_pad - 1)]
    r_ext = jnp.matmul(q_wh, jnp.swapaxes(k_wh, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r_ext * (1.0 + r_ext)
    s_ext = jnp.where(kp1_mask_ext[:, None, :], u_aa * u_aa, 0.0)

    s_wh = s_ext[:, 3:, 3:]
    q_same_1 = (qd_ext[:, 3:] == qd_ext[:, 2:-1]) & (qd_ext[:, 3:] >= 0)
    s_m2 = s_wh * jnp.where(q_same_1[:, :, None], s_ext[:, 2:-1, 2:-1], 0.0)
    q_same_2 = q_same_1 & (qd_ext[:, 3:] == qd_ext[:, 1:-2])
    s_m3 = s_m2 * jnp.where(q_same_2[:, :, None], s_ext[:, 1:-2, 1:-2], 0.0)
    q_same_3 = q_same_2 & (qd_ext[:, 3:] == qd_ext[:, :-3])
    s_m4 = s_m3 * jnp.where(q_same_3[:, :, None], s_ext[:, :-3, :-3], 0.0)

    a_sq = copy_w["walsh_a_raw"].astype(jnp.float32) ** 2
    w_wh = a_sq[0] * (s_wh * s_wh) + a_sq[1] * (s_m2 * s_m2) + a_sq[2] * (s_m3 * s_m3) + a_sq[3] * (s_m4 * s_m4)
    w_m = jnp.where(valid_mask, w_wh, 0.0)
    vr = copy_w["walsh_vac_raw"].astype(jnp.float32)
    eps_wh = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    return w_m / jnp.maximum(jnp.sum(w_m, axis=-1, keepdims=True) + eps_wh, WAVE103_SAFE_DIV_FLOOR)


def compute_wave145_full_copy_probs_jax(
    qk_pair: tuple[Any, Any],
    tok_tgt_doc: tuple[Any, Any, Any],
    gates_and_params: tuple[Any, Any, Any, Any],
    wh_book: Any | None,
    copy_w: dict[str, Any],
    walsh_max_order: int = 3,
) -> tuple[Any, Any, tuple[Any, Any, Any, Any]]:
    """Compute `(p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx))` for `4H/8H` + `Walsh-m3/m4` (`6` args)."""
    q_h, k_h = qk_pair
    tokens, targets, doc_ids = tok_tgt_doc
    g_tot, w_simplex, gam_h, eps_h = gates_and_params
    bsz, seq_t, h_cp, _ = q_h.shape
    t_idx = jnp.arange(seq_t, dtype=jnp.int32)
    valid = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc_ids[:, :, None] == doc_ids[:, None, :])

    qh_b, kh_b = jnp.swapaxes(q_h, 1, 2), jnp.swapaxes(k_h, 1, 2)
    r = jnp.matmul(qh_b, jnp.swapaxes(kh_b, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_h.reshape(1, h_cp, 1, 1) * (s2 * s2)
    w_m = jnp.where(valid[:, None, :, :], w, 0.0)
    al_h = w_m / jnp.maximum(jnp.sum(w_m, axis=-1, keepdims=True) + eps_h.reshape(1, h_cp, 1, 1), WAVE103_SAFE_DIV_FLOOR)

    alpha_bar = jnp.einsum("bth,bhts->bts", w_simplex[:, :, :h_cp], al_h)
    if wh_book is not None and "walsh_a_raw" in copy_w:
        if int(walsh_max_order) >= 4:
            alpha_wh = compute_walsh_exact_id_m4_alpha_jax((tokens, doc_ids), (tokens, doc_ids), valid, wh_book, copy_w, None)
        else:
            alpha_wh = compute_walsh_exact_id_alpha_jax((tokens, doc_ids), (tokens, doc_ids), valid, wh_book, copy_w, None)
        alpha_bar = alpha_bar + w_simplex[:, :, h_cp, None] * alpha_wh
    else:
        alpha_wh = jnp.zeros((bsz, seq_t, seq_t), dtype=jnp.float32)

    if wh_book is not None and "purity_c_raw" in copy_w:
        g_eff, kappa_tok, _ = compute_walsh_token_purity_jax(alpha_bar, tokens, wh_book, g_tot, copy_w["purity_c_raw"])
    else:
        g_eff, kappa_tok = g_tot, jnp.ones((bsz, seq_t), dtype=jnp.float32)

    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = jnp.sum(jnp.where(match, alpha_bar, 0.0), axis=-1)
    in_ctx = jnp.any(match, axis=-1)
    return p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx)


def compute_wave145_carry_cplm_alpha_jax(
    xc_norm: Any,
    xb: Any,
    doc_ids: Any,
    carry: dict[str, Any],
    copy_w: dict[str, Any],
    wh_book: Any | None,
    cp_cfg: tuple[tuple[int, ...], int],
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any, Any, Any], Any]:
    """Rolling `2048`-tok `4H/8H` `Canon-CPLM` + `Walsh-m3/m4` carry (`< 2e-5` chunk parity, `7` args)."""
    shifts, walsh_max_order = cp_cfg[0], int(cp_cfg[1])
    bsz, seq_t = xb.shape
    h_cp = len(shifts)
    prev_in = (carry["copy_prev_k_hi"], carry["copy_doc_cache"][:, -3:], carry.get("canon_cq_cache"), carry.get("canon_ck_cache"))
    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), (last3_hi, last3_cq, last3_ck) = compute_wave145_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, copy_w, shifts, prev_in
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

    alpha_bar = jnp.einsum("bth,bhts->bts", w_simp[:, :, :h_cp], al_h)
    if wh_book is not None and "walsh_a_raw" in copy_w:
        if walsh_max_order >= 4:
            al_wh = compute_walsh_exact_id_m4_alpha_jax(
                (xb, doc_ids), (t_cp_all, d_cp_all), v_cp, wh_book, copy_w,
                (carry["copy_tok_cache"][:, -3:], carry["copy_doc_cache"][:, -3:]),
            )
        else:
            al_wh = compute_walsh_exact_id_alpha_jax(
                (xb, doc_ids), (t_cp_all, d_cp_all), v_cp, wh_book, copy_w,
                (carry["copy_tok_cache"][:, -2:], carry["copy_doc_cache"][:, -2:]),
            )
        alpha_bar = alpha_bar + w_simp[:, :, h_cp, None] * al_wh

    if wh_book is not None and "purity_c_raw" in copy_w:
        g_eff, kappa_tok, _ = compute_walsh_token_purity_jax(alpha_bar, t_cp_all, wh_book, g_tot, copy_w["purity_c_raw"])
    else:
        g_eff, kappa_tok = g_tot, jnp.ones((bsz, seq_t), dtype=jnp.float32)
    next_st = (k_cp_all[:, :, -c_prev:, :], t_cp_all[:, -c_prev:], d_cp_all[:, -c_prev:], last3_hi, last3_cq, last3_ck)
    return (g_eff, alpha_bar, t_cp_all), next_st, kappa_tok


# ==============================================================================
# 2. Gate-G4 Per-Token Bounded Rational Born Sharpness (`0` GEMMs, Unbiased Strat-HT)
# ==============================================================================
def compute_wave145_born_sharpness_gamma_jax(h_f: Any, ro_h: dict[str, Any]) -> Any:
    """Compute per-token `γ(h) = 4.0 * rational_sigmoid_01(W_γ @ rms_norm(h) + b_γ)` (`(B*T,)`, `2` args)."""
    w_g = ro_h["sharp_proj_w"]
    b_g = ro_h["sharp_bias"]
    exact_r = h_f.dtype == jnp.float32
    raw = jnp.squeeze(_jmm(h_f.astype(w_g.dtype), w_g.T), -1).astype(jnp.float32) + b_g.astype(jnp.float32)
    return (WAVE145_SHARP_GAMMA_MAX * _rational_sigmoid_01_jax(raw, exact_r)).reshape(-1)


def _w145_sharp_prep(
    zc: Any,
    w_eff: Any,
    w_pos: Any,
    ctrl_4: tuple[Any, Any, Any, Any],
    yc: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, ...]:
    """Shared Gate-G4 prep (`0` `exp`/`sqrt`) for bounded rational Born sharpness `s2 * (1 + γ * s2/(1+s2))` (`6` args)."""
    s_c, d_c, gamma_c, g_tok = ctrl_4
    v_cols, v_floor_cnt, cfg = meta
    fl = float(cfg.safe_div_floor)
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_val = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    r2 = r_val * r_val
    r3 = r2 * r_val
    r_eff = r_val + gamma_c * r3
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_eff - d_c[:, None])
    u2_e = u * u + float(cfg.ramp_eps)
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2_e * inv_rad), 0.0)
    c_mask = jnp.arange(w_pos.shape[0], dtype=jnp.int32) < int(v_cols)
    up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > float(cfg.up_switch), up_max, 1.0)
    u_s = up * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4

    # Unscaled s2 = min(up, 1e3)^8 is strictly independent of up_max -> 100% unbiased under Stratified-HT!
    up_cap = jnp.minimum(up, WAVE145_SHARP_UP_SAT_CAP)
    c2 = up_cap * up_cap
    c4 = c2 * c2
    s2 = c4 * c4
    inv_1ps2 = 1.0 / (1.0 + s2)
    sat = s2 * inv_1ps2
    m_mult = 1.0 + g_tok[:, None] * sat
    score_s = phi_s * m_mult
    iu8 = inv_u ** 8
    z_t_s = jnp.maximum(
        jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * score_s, 0.0), axis=-1)
        + float(v_floor_cnt) * float(cfg.born_floor) * iu8,
        fl,
    )

    v_row = (yc >= 0) & (yc < int(v_cols))
    yc_safe = jnp.where(v_row, yc, 0)
    ry = r_eff[jnp.arange(r_eff.shape[0]), yc_safe]
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * ry - d_c)
    u2_ey = u_y * u_y + float(cfg.ramp_eps)
    rad_y = u2_ey * jax.lax.rsqrt(u2_ey)
    up_y = jnp.maximum(
        jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * float(cfg.ramp_eps) / jnp.maximum(rad_y + jnp.abs(u_y), fl)),
        fl,
    )
    up_y_cap = jnp.minimum(up_y, WAVE145_SHARP_UP_SAT_CAP)
    cy2 = up_y_cap * up_y_cap
    cy4 = cy2 * cy2
    s2_y = cy4 * cy4
    m_y = 1.0 + g_tok * (s2_y / (1.0 + s2_y))
    up_y_safe = jnp.minimum(up_y, float(cfg.up_switch))
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    return (
        r2, r3, r_eff, inv_rad, inv_u, iu8, sat, inv_1ps2, m_mult, score_s, z_t_s,
        v_row, yc_safe, up_y, w_pos[yc_safe], p4_y * p4_y, m_y, c_mask,
    )


def _w145_sharp_per_tok_fwd_core(
    zc: Any,
    w_eff: Any,
    w_pos: Any,
    ctrl_4: tuple[Any, Any, Any, Any],
    yc: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any]:
    """Compute per-token `(nll_tok, p_vocab_det)` with bounded rational Born sharpness (`0` `exp`, `6` args)."""
    _, _, cfg = meta
    fl = float(cfg.safe_div_floor)
    _, _, _, _, inv_u, iu8, _, _, _, _, z_t_s, v_row, _, up_y, wp_y, phi_y, m_y, _ = _w145_sharp_prep(
        zc, w_eff, w_pos, ctrl_4, yc, meta
    )
    log_iy_lo = jnp.log(wp_y * phi_y * m_y + float(cfg.born_floor)) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y * m_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= float(cfg.up_switch), log_iy_lo, log_iy_hi)
    nll_tok = jnp.where(v_row, jnp.log(z_t_s) - log_iy, 0.0)
    us_y = up_y * inv_u
    u2_y = us_y * us_y
    u4_y = u2_y * u2_y
    i_y_s = wp_y * (u4_y * u4_y) * m_y + float(cfg.born_floor) * iu8
    p_vocab_det = jnp.where(v_row, jnp.clip(i_y_s / z_t_s, 1.0e-30, 1.0), 1.0)
    return nll_tok, jax.lax.stop_gradient(p_vocab_det)


def _w145_sharp_per_tok_bwd_core(
    zc: Any,
    w_eff: Any,
    w_pos: Any,
    ctrl_4: tuple[Any, Any, Any, Any],
    yc: Any,
    g_nll_tok: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any, Any, tuple[Any, Any, Any, Any]]:
    """Single-pass Rule-9 weighted backward for bounded rational Born sharpness (`7` args <= 8)."""
    s_c, _, gamma_c, g_tok = ctrl_4
    _, _, cfg = meta
    fl = float(cfg.safe_div_floor)
    (
        r2, r3, r_eff, inv_rad, _, _, sat, inv_1ps2, m_mult, score_s, z_t_s,
        v_row, yc_safe, up_y, wp_y, phi_y, m_y, c_mask,
    ) = _w145_sharp_prep(zc, w_eff, w_pos, ctrl_4, yc, meta)

    inv_z = 1.0 / z_t_s
    pm_y = phi_y * m_y
    ratio_y = jnp.where(up_y <= float(cfg.up_switch), pm_y / (wp_y * pm_y + float(cfg.born_floor)), 1.0 / jnp.maximum(wp_y, fl))
    eff_g = g_nll_tok.astype(jnp.float32) * v_row.astype(jnp.float32)
    di_score = (eff_g[:, None] * inv_z[:, None]) * score_s
    di_score = di_score.at[jnp.arange(zc.shape[0]), yc_safe].add(-eff_g * ratio_y)
    di_score = jnp.where(c_mask[None, :], di_score, 0.0)
    dwp_c = jnp.sum(di_score, axis=0) * c_mask.astype(jnp.float32)

    d_log_s = di_score * w_pos[None, :]
    d_gtok = jnp.sum(d_log_s * (sat / m_mult), axis=-1)
    extra_slope = 1.0 + (g_tok[:, None] * sat * inv_1ps2) / m_mult
    dz_v = d_log_s * (8.0 * inv_rad * extra_slope) * WAVE103_SINGLE_FOCK_SCALE
    ds_c = jnp.sum(dz_v * r_eff, axis=-1)
    dd_c = -jnp.sum(dz_v, axis=-1)
    dr_eff = dz_v * s_c[:, None]
    d_gamma = jnp.sum(dr_eff * r3)
    dr = (dr_eff * (1.0 + 3.0 * gamma_c * r2)).astype(zc.dtype)
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    d_zc = jnp.matmul(dr, w_eff, preferred_element_type=jnp.float32, precision=prec).astype(zc.dtype)
    d_w_eff = jnp.matmul(dr.T, zc, preferred_element_type=jnp.float32, precision=prec)
    return d_zc, d_w_eff, dwp_c, (ds_c, dd_c, d_gamma, d_gtok)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _w145_sharp_per_tok_vjp(
        z_2d: Any, w_eff: Any, w_pos: Any, ctrl_4: tuple[Any, Any, Any, Any], y_1d: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        return _w145_sharp_per_tok_fwd_core(z_2d, w_eff, w_pos, ctrl_4, y_1d, meta)

    def _w145_sharp_per_tok_fwd(
        z_2d: Any, w_eff: Any, w_pos: Any, ctrl_4: tuple[Any, Any, Any, Any], y_1d: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _w145_sharp_per_tok_fwd_core(z_2d, w_eff, w_pos, ctrl_4, y_1d, meta)
        return out, (z_2d, w_eff, w_pos, ctrl_4, y_1d)

    def _w145_sharp_per_tok_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, tuple[Any, Any, Any, Any], None]:
        z_2d, w_eff, w_pos, ctrl_4, y_1d = res
        d_z, d_w, d_wp, d_ctrl = _w145_sharp_per_tok_bwd_core(z_2d, w_eff, w_pos, ctrl_4, y_1d, g_out[0], meta)
        return d_z, d_w.astype(w_eff.dtype), d_wp, d_ctrl, None

    _w145_sharp_per_tok_vjp.defvjp(_w145_sharp_per_tok_fwd, _w145_sharp_per_tok_bwd)

    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _w145_sharp_full_scan_vjp(
        z_ch: Any, w_eff: Any, w_pos: Any, ctrl_ch: tuple[Any, Any, Any, Any], y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        s_ch, d_ch, gamma_c, g_ch = ctrl_ch

        def _step(_: Any, xs: tuple[Any, Any, Any, Any, Any]) -> tuple[None, tuple[Any, Any]]:
            return None, _w145_sharp_per_tok_fwd_core(xs[0], w_eff, w_pos, (xs[1], xs[2], gamma_c, xs[3]), xs[4], meta)

        _, (nll_ch, p_ch) = jax.lax.scan(_step, None, (z_ch, s_ch, d_ch, g_ch, y_ch))
        return nll_ch, jax.lax.stop_gradient(p_ch)

    def _w145_sharp_full_scan_fwd(
        z_ch: Any, w_eff: Any, w_pos: Any, ctrl_ch: tuple[Any, Any, Any, Any], y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _w145_sharp_full_scan_vjp(z_ch, w_eff, w_pos, ctrl_ch, y_ch, meta)
        return out, (z_ch, w_eff, w_pos, ctrl_ch, y_ch)

    def _w145_sharp_full_scan_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, tuple[Any, Any, Any, Any], None]:
        z_ch, w_eff, w_pos, (s_ch, d_ch, gamma_c, g_ch), y_ch = res
        g_nll_ch = g_out[0]

        def _bwd(acc: tuple[Any, Any, Any], xs: tuple[Any, ...]) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any]]:
            dw_a, dwp_a, dg_a = acc
            zc, sc, dc, gt_c, yc, gc = xs
            dz_c, dw_c, dwp_c, (ds_c, dd_c, dg_c, dgt_c) = _w145_sharp_per_tok_bwd_core(
                zc, w_eff, w_pos, (sc, dc, gamma_c, gt_c), yc, gc, meta
            )
            return (dw_a + dw_c.astype(jnp.float32), dwp_a + dwp_c, dg_a + dg_c), (dz_c, ds_c, dd_c, dgt_c)

        init_a = (jnp.zeros_like(w_eff, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32))
        (dw_t, dwp_t, dg_t), (dz_ch, ds_ch, dd_ch, dgt_ch) = jax.lax.scan(_bwd, init_a, (z_ch, s_ch, d_ch, g_ch, y_ch, g_nll_ch))
        return dz_ch, dw_t.astype(w_eff.dtype), dwp_t, (ds_ch, dd_ch, dg_t, dgt_ch), None

    _w145_sharp_full_scan_vjp.defvjp(_w145_sharp_full_scan_fwd, _w145_sharp_full_scan_bwd)
else:
    _w145_sharp_per_tok_vjp = None
    _w145_sharp_full_scan_vjp = None


def compute_wave145_flat_per_tok_nll_and_prob(
    xc_2d: Any,
    y_1d: Any,
    ro_h: dict[str, Any],
    ctrl_3: tuple[Any, Any, Any | None],
    v_valid: int,
    var_spec: Wave131VariantSpec,
    step_ctx: tuple[bool, Any, float],
) -> tuple[Any, Any, tuple[Any, Any, Any] | None]:
    """Stratified-HT or full `flat_homodyne` dispatching to exact bounded rational Born sharpness when `g_tok` set (`7` args)."""
    s_1d, d_1d, g_tok = ctrl_3
    if g_tok is None:
        return _w131_flat_per_tok_nll_and_prob(xc_2d, y_1d, ro_h, (s_1d, d_1d), v_valid, var_spec, step_ctx)

    use_sampled, rng_key, bf_mult = bool(step_ctx[0]), step_ctx[1], float(step_ctx[2])
    n_tok = int(xc_2d.shape[0])
    kcfg_base = Wave103ReadoutKernelConfig(
        chunk_tokens=min(int(var_spec.sampled_slice_tokens), n_tok),
        block_v=512, use_pallas_readout=False, safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF, up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=WAVE103_HOMODYNE_FLOOR * bf_mult,
    )
    if use_sampled:
        sl_sz = min(n_tok, int(var_spec.sampled_slice_tokens))
        if (n_tok % sl_sz) != 0:
            sl_sz = n_tok
        n_sl = n_tok // sl_sz
        k_sz = min(int(var_spec.sampled_k), int(v_valid))
        skeys = jax.random.split(rng_key, n_sl)
        nll_parts, prob_parts, last_pack = [], [], None
        for i in range(n_sl):
            a, b = i * sl_sz, (i + 1) * sl_sz
            c_ids, ht_m, loc_t, _ = build_stratified_ht_candidates_jax(
                y_1d[a:b], ro_h["w_pos"], skeys[i], v_valid, (k_sz, int(var_spec.stratified_head_k))
            )
            w_sub = ro_h["w_eff"][c_ids]
            wp_ht = ro_h["w_pos"][c_ids] * ht_m
            kcfg_s = Wave103ReadoutKernelConfig(
                chunk_tokens=sl_sz, block_v=512, use_pallas_readout=False,
                safe_div_floor=kcfg_base.safe_div_floor, neg_cutoff=kcfg_base.neg_cutoff,
                up_switch=kcfg_base.up_switch, ramp_eps=kcfg_base.ramp_eps, born_floor=kcfg_base.born_floor,
            )
            n_i, p_i = _w145_sharp_per_tok_vjp(
                xc_2d[a:b], w_sub, wp_ht, (s_1d[a:b], d_1d[a:b], ro_h["gamma_coinc"], g_tok[a:b]),
                loc_t, (k_sz, int(v_valid), kcfg_s),
            )
            nll_parts.append(n_i)
            prob_parts.append(p_i)
            last_pack = (c_ids, w_sub, wp_ht)
        return jnp.concatenate(nll_parts, axis=0), jnp.concatenate(prob_parts, axis=0), last_pack

    ch = min(2048, n_tok) if (n_tok % min(2048, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    nll_ch, p_ch = _w145_sharp_full_scan_vjp(
        xc_2d.reshape(n_ch, ch, -1), ro_h["w_eff"], ro_h["w_pos"],
        (s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), ro_h["gamma_coinc"], g_tok.reshape(n_ch, ch)),
        y_1d.reshape(n_ch, ch), (int(v_valid), int(v_valid), kcfg_base),
    )
    return nll_ch.reshape(-1), p_ch.reshape(-1), None


def compute_wave145_sharp_vocab_probs_chunk_jax(
    zc: Any,
    sc: Any,
    dc: Any,
    g_tok_c: Any | None,
    ro_h: dict[str, Any],
    v_valid: int,
    born_floor: float,
) -> Any:
    """Exact normalized `flat_homodyne` probability matrix `(C, V_pad)` w/ optional bounded rational sharpness (`7` args)."""
    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_valid)
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_v = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    r_e = r_v + gamma_c * (r_v * r_v * r_v)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_e - dc[:, None])
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * jax.lax.rsqrt(u2_e)), 0.0)
    up_max = jnp.maximum(jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1, keepdims=True), 1.0)
    us = up / up_max
    u2 = us * us
    u4 = u2 * u2
    phi_s = u4 * u4
    if g_tok_c is not None:
        up_cap = jnp.minimum(up, WAVE145_SHARP_UP_SAT_CAP)
        c2 = up_cap * up_cap
        c4 = c2 * c2
        s2 = c4 * c4
        phi_s = phi_s * (1.0 + g_tok_c[:, None] * (s2 / (1.0 + s2)))
    fl_s = float(born_floor) * ((1.0 / up_max) ** 8)
    raw_p = jnp.where(c_mask[None, :], w_pos[None, :] * phi_s + fl_s, 0.0)
    return raw_p / jnp.maximum(jnp.sum(raw_p, axis=-1, keepdims=True), WAVE103_SAFE_DIV_FLOOR)


__all__ = [
    "WAVE145_COPY_SHIFTS_4H",
    "WAVE145_COPY_SHIFTS_8H",
    "WAVE145_SHARP_BIAS_INIT",
    "WAVE145_SHARP_GAMMA_MAX",
    "WAVE145_SHARP_UP_SAT_CAP",
    "WAVE145_WALSH_A4_RAW_INIT",
    "WAVE145_WALSH_A_RAW_INIT_M4",
    "compute_walsh_exact_id_m4_alpha_jax",
    "compute_wave145_born_sharpness_gamma_jax",
    "compute_wave145_carry_cplm_alpha_jax",
    "compute_wave145_cplm_qk_and_gates_jax",
    "compute_wave145_flat_per_tok_nll_and_prob",
    "compute_wave145_full_copy_probs_jax",
    "compute_wave145_sharp_vocab_probs_chunk_jax",
    "resolve_wave145_copy_shifts",
]
