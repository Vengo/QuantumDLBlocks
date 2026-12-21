r"""Wave 134 Primitives: `4H (0,1,2,3) + Walsh-128 + Purity` CPLM, Per-Component FLOP Audit, & `8×H100` Sparse-Row Slope.

When to Use This Building Block:
- **Wave 134 `4H (0, 1, 2, 3)` Multi-Offset `CPLM` + Dedicated `128`-D Walsh Exact-ID Head + Walsh Token Purity**:
  - Upgrades Wave 133's `3H (1, 2, 3) + Walsh` to power-of-2 **`4H (0, 1, 2, 3) + Walsh`**, adding unshifted
    `H0 (shift = 0)` (pure entity/topic repeat, which captured `36.34%` of copy mass in 3090 `SR-4a`) while
    retaining `shift = 1, 2, 3` n-gram induction heads (`(4, 64, d_ri)` batched `Q/K` with independent `64×64`
    Grams in `ANVIL2`) and automatic fallback to `3H (0, 1, 2) + Walsh` if pre-flight HBM exceeds `29.0 GiB`.
- **Decoupled `sparse_min_mult = 0.30` Schedule (`compute_wave134_sparse_lr_mult`)**:
  - Holds sparse BF16 SGD LR at a `0.30` floor after warmup while dense weights decay linearly to `0.10`,
    lifting late-cooldown BF16 `nonzero_upd_frac` from `0.797` toward `> 0.90`.
- **Exact Per-Component FLOPs/tok Audit (`compute_wave134_per_component_flops_per_token`)**:
  - Decomposes exact fwd+bwd FLOPs/tok into `readin`, `ve`, `attn_qkv_o`, `attn_core`, `mlp`, `readout_samp/full/avg`,
    `mtp`, `cplm`, and `walsh` with exact `%` shares while preserving the Wave 133 `exact_strat_ht_flops_per_tok` ruler.
- **Exact Sparse-Row Scaling Slope & `8×H100` `85M` Projection (`compute_wave134_sparse_row_slope_and_projection`)**:
  - Computes `mnats_per_row_doubling = (CE_I3 - CE_I1) / log2(rows_hi / rows_lo)` and projects the zero-FLOP gain
    of scaling `13.3M -> 85M` sharded rows (`+2.676` doublings) on `8×H100`.

Why It Was Built & Provenance (`Wave 134` / `EXPERIMENT_PLAN_153.md` / Rules 1–9):
- Clean, flag-free composition over frozen Wave 103–133 primitives (`0` edits to legacy files, `100%` Gate G4 pure).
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
    WAVE103_TWO_PI,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_SAFE_DIV_FLOOR
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_NORM_EPS,
    _jmm,
    _np_to_param,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf, _apply_w109_riemannian_muon_updates
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    _forward_trunk_w128_jax,
    compute_wave128_analytical_flops_per_token,
    compute_wave128_sign_hashes_jax,
    init_wave128_jax_params,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_sparse_sgd_with_wd_jax,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_DIM,
    WAVE131_COPY_GAMMA_RAW_INIT,
    WAVE131_COPY_GATE_BIAS_INIT,
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_COPY_VAC_EPS,
    WAVE131_COPY_VAC_RAW_INIT,
    WAVE131_COPY_VAC_SCALE,
    WAVE131_GROUP_CLIP_NORM,
    WAVE131_SAMPLED_K,
    WAVE131_SAMPLED_SLICE_TOKENS,
    WAVE131_STRAT_HEAD_K,
    Wave131VariantSpec,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave132_768w_kraus_bath import _semi_ortho_np, _shift_upper_half_keys_jax
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    WAVE133_PURITY_C_RAW_INIT,
    WAVE133_SIMPLEX_EPS,
    WAVE133_WALSH_A1_RAW_INIT,
    WAVE133_WALSH_A2_RAW_INIT,
    WAVE133_WALSH_A3_RAW_INIT,
    WAVE133_WALSH_DIM,
    WAVE133_WALSH_VAC_RAW_INIT,
    build_gf2_walsh128_codebook_np,
    build_wave133_jax_train_state,
    compute_walsh_exact_id_alpha_jax,
    compute_walsh_token_purity_jax,
    partition_wave133_jax_params,
    prepare_wave133_step_weights,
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
WAVE134_COPY_SHIFTS_4H: tuple[int, ...] = (0, 1, 2, 3)
WAVE134_COPY_SHIFTS_3H_FALLBACK: tuple[int, ...] = (0, 1, 2)
WAVE134_VALID_SHIFTS_SETS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (0, 1, 2),
    (1, 2, 3),
    (1, 2),
)
WAVE134_DEFAULT_FULL_VOCAB_TAU: float = 0.92
WAVE134_DEFAULT_SPARSE_MIN_MULT: float = 0.30
WAVE134_DEFAULT_MTP_SKIP_TAU: float = 0.35
WAVE134_H100_8X_TARGET_SPARSE_ROWS: int = 85_000_000


@dataclass(frozen=True)
class Wave134VariantSpec:
    """Immutable Wave 134 architecture & schedule spec (`7` fields <= 8, Rule 2)."""

    copy_shifts: tuple[int, ...] = WAVE134_COPY_SHIFTS_4H
    enable_walsh_head: bool = True
    enable_walsh_purity: bool = True
    d_copy: int = WAVE131_COPY_DIM
    full_vocab_tau: float = WAVE134_DEFAULT_FULL_VOCAB_TAU
    sparse_min_mult: float = WAVE134_DEFAULT_SPARSE_MIN_MULT
    mtp_skip_tau: float = WAVE134_DEFAULT_MTP_SKIP_TAU

    def __post_init__(self) -> None:
        if tuple(self.copy_shifts) not in WAVE134_VALID_SHIFTS_SETS:
            raise ValueError(f"Unsupported copy_shifts={self.copy_shifts!r}; expected {WAVE134_VALID_SHIFTS_SETS}")
        if not (0.50 <= float(self.full_vocab_tau) <= 1.0):
            raise ValueError(f"full_vocab_tau={self.full_vocab_tau} out of [0.50, 1.0]")
        if not (0.0 <= float(self.sparse_min_mult) <= 1.0):
            raise ValueError(f"sparse_min_mult={self.sparse_min_mult} out of [0.0, 1.0]")

    @property
    def cplm_num_heads(self) -> int:
        return len(self.copy_shifts)


def _to_w131_spec_for_w134(var_spec: Wave134VariantSpec) -> Wave131VariantSpec:
    return Wave131VariantSpec(
        enable_cplm=True,
        d_copy=int(var_spec.d_copy),
        stratified_head_k=WAVE131_STRAT_HEAD_K,
        sampled_slice_tokens=WAVE131_SAMPLED_SLICE_TOKENS,
        sampled_k=WAVE131_SAMPLED_K,
        case_insensitive_sparse=True,
        separate_group_grad_clip=False,
    )


def compute_wave134_sparse_lr_mult(
    tokens_seen: int,
    target_tokens: int,
    lr_eff: float,
    warmup_frac: float,
    sparse_min_mult: float,
) -> float:
    """Apply `sparse_min_mult` floor strictly after warmup while dense LR decays to `0.10` (`5` args)."""
    prog = float(max(0, int(tokens_seen))) / float(max(1, int(target_tokens)))
    if prog < float(warmup_frac):
        return float(lr_eff)
    return max(float(sparse_min_mult), float(lr_eff))


def init_wave134_jax_params(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave134VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 134 params: Wave 128 base + `4H (0,1,2,3)` (or `3H`) `CPLM` + Walsh + Purity (`3` args)."""
    params = init_wave128_jax_params(cfg, seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    bf16 = bool(b109.bfloat16_weights)
    h_cp, d_cp = int(var_spec.cplm_num_heads), int(var_spec.d_copy)
    rng = np.random.default_rng(int(seed) + 1340)

    # 3D (H_cp, d_cp, d_ri) batched Q/K -> ANVIL2 forms H_cp independent 64x64 Grams cleanly!
    q_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    k_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    n_tot_heads = h_cp + (1 if bool(var_spec.enable_walsh_head) else 0)
    copy_head: dict[str, Any] = {
        "q_copy_proj": _np_to_param(q_blocks, bf16),
        "k_copy_proj": _np_to_param(k_blocks, bf16),
        "copy_gate_proj": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
        "copy_gate_bias": _np_to_param(np.array(WAVE131_COPY_GATE_BIAS_INIT, dtype=np.float32), False),
        "copy_vac_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_VAC_RAW_INIT, dtype=np.float32), False),
        "copy_gamma_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_GAMMA_RAW_INIT, dtype=np.float32), False),
        "copy_head_mix_proj": _np_to_param(np.zeros((n_tot_heads, d_ri), dtype=np.float32), bf16),
        "copy_head_mix_bias": _np_to_param(np.zeros((n_tot_heads,), dtype=np.float32), False),
    }
    if bool(var_spec.enable_walsh_head):
        copy_head["walsh_a_raw"] = _np_to_param(
            np.array([WAVE133_WALSH_A1_RAW_INIT, WAVE133_WALSH_A2_RAW_INIT, WAVE133_WALSH_A3_RAW_INIT], dtype=np.float32),
            False,
        )
        copy_head["walsh_vac_raw"] = _np_to_param(np.array(WAVE133_WALSH_VAC_RAW_INIT, dtype=np.float32), False)
    if bool(var_spec.enable_walsh_purity):
        copy_head["purity_c_raw"] = _np_to_param(np.array(WAVE133_PURITY_C_RAW_INIT, dtype=np.float32), False)
    params["copy_head"] = copy_head
    return params


def build_wave134_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 134 `ANVIL2` train state with guaranteed distinct donated buffers (`6` args)."""
    opt_state, opt_meta = build_wave133_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd)
    )
    # Defensive un-aliasing: ensure adam_m and adam_v never share a Python/device buffer object under donate_argnums
    if HAS_JAX:
        adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
        for k in list(adam_m.keys()):
            if adam_m[k] is adam_v[k]:
                adam_v[k] = jnp.zeros(adam_m[k].shape, dtype=adam_m[k].dtype)
        opt_state = {**opt_state, "adam_m": adam_m, "adam_v": adam_v}
    return opt_state, opt_meta


# ==============================================================================
# 1. `4H (shift=0,1,2,3)` Learned `CPLM` + Dedicated `128`-D Walsh Head + Purity
# ==============================================================================
def compute_wave134_cplm_qk_and_gates_jax(
    xc_norm: Any,
    doc_ids: Any,
    copy_w: dict[str, Any],
    var_spec: Wave134VariantSpec,
    prev_carry: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any], Any]:
    """Compute `(q_h, k_h, (g_tot, w_simplex), (gam_h, eps_h), last3_hi)` for `4H (0,1,2,3)` + Walsh (`5` args)."""
    bsz, seq_t, d_ri = xc_norm.shape
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    shifts = tuple(int(s) for s in var_spec.copy_shifts)
    h_cp = len(shifts)
    q_w, k_w = copy_w["q_copy_proj"], copy_w["k_copy_proj"]
    d_cp = int(q_w.shape[-2])
    half = d_cp // 2

    q_raw = _jmm(xc_norm.astype(q_w.dtype), q_w.reshape(h_cp * d_cp, d_ri).T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    k_raw = _jmm(xc_norm.astype(k_w.dtype), k_w.reshape(h_cp * d_cp, d_ri).T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    q_h = (q_raw * _rsqrt_jax(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    k_n = (k_raw * _rsqrt_jax(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    k_shifted: list[Any] = []
    for hi_idx, sh in enumerate(shifts):
        if sh <= 0:
            # H0 (shift=0): unshifted pure entity/topic repeat (strictly s < t causal + same-doc masked at scoring)
            k_shifted.append(k_n[:, :, hi_idx, :])
        else:
            prev_hd = (prev_carry[0][:, hi_idx, :, :], prev_carry[1]) if prev_carry is not None else None
            k_shifted.append(_shift_upper_half_keys_jax(k_n[:, :, hi_idx, :], doc_ids, sh, prev_hd))
    k_h = jnp.stack(k_shifted, axis=2)  # (B, T, H_cp, d_cp)

    # Save last 3 unshifted upper-half keys per head for exact shift=1,2,3 cross-chunk carry parity
    k_hi_all = jnp.swapaxes(k_n[:, :, :, half:], 1, 2)  # (B, H_cp, T, half)
    if seq_t >= 3:
        last3_hi = k_hi_all[:, :, -3:, :]
    else:
        pad_n = 3 - seq_t
        last3_hi = jnp.concatenate((jnp.zeros((bsz, h_cp, pad_n, half), dtype=dt), k_hi_all), axis=2)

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
    return q_h, k_h, (g_tot, w_simplex), (gam_h, eps_h), last3_hi


def compute_wave134_full_copy_probs_jax(
    qk_pair: tuple[Any, Any],
    tok_tgt_doc: tuple[Any, Any, Any],
    gates_and_params: tuple[Any, Any, Any, Any],
    wh_book: Any | None,
    copy_w: dict[str, Any],
    var_spec: Wave134VariantSpec,
) -> tuple[Any, Any, tuple[Any, Any, Any, Any]]:
    """Compute `(p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx))` for `4H (0,1,2,3) + Walsh` (`6` args)."""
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

    alpha_bar = jnp.zeros((bsz, seq_t, seq_t), dtype=jnp.float32)
    for hi_i in range(h_cp):
        alpha_bar = alpha_bar + w_simplex[:, :, hi_i, None] * al_h[:, hi_i]

    if bool(var_spec.enable_walsh_head) and wh_book is not None:
        alpha_wh = compute_walsh_exact_id_alpha_jax((tokens, doc_ids), (tokens, doc_ids), valid, wh_book, copy_w, None)
        alpha_bar = alpha_bar + w_simplex[:, :, h_cp, None] * alpha_wh
    else:
        alpha_wh = jnp.zeros((bsz, seq_t, seq_t), dtype=jnp.float32)

    if bool(var_spec.enable_walsh_purity) and wh_book is not None and "purity_c_raw" in copy_w:
        g_eff, kappa_tok, _ = compute_walsh_token_purity_jax(alpha_bar, tokens, wh_book, g_tot, copy_w["purity_c_raw"])
    else:
        g_eff, kappa_tok = g_tot, jnp.ones((bsz, seq_t), dtype=jnp.float32)

    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = jnp.sum(jnp.where(match, alpha_bar, 0.0), axis=-1)
    in_ctx = jnp.any(match, axis=-1)
    return p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx)


def wave134_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave134VariantSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> Any:
    """Wave 134 forward returning scalar `loss_tot` (`flags = (eval_mode, enable_mtp, use_sampled)`, `8` args)."""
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

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(var_spec),
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], var_spec
    )
    p_copy_tgt, g_eff, _ = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], var_spec,
    )
    g_flat, pc_flat = g_eff.reshape(-1), p_copy_tgt.reshape(-1)
    p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
    r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
    loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
    loss_tot = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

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
        s_m, d_m = row_scale.reshape(bsz, seq_t)[:, :-1].reshape(-1), row_detune.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        nll_m, _, _ = _w131_flat_per_tok_nll_and_prob(
            z_m, y_t2_eff, ro_h, (s_m, d_m), v_valid, _to_w131_spec_for_w134(var_spec),
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_tot + mtp_w * loss_t2
    return loss_tot


# ==============================================================================
# 2. Exact Per-Component FLOPs/tok Audit & Sparse-Row Slope / `8×H100` Projection
# ==============================================================================
def compute_wave134_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave134VariantSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Compute exact per-component fwd+bwd FLOPs/tok audit matching Wave 133 `exact_strat_ht_ef` ruler (`4` args)."""
    base = compute_wave128_analytical_flops_per_token(cfg, int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_c, d_ri, n_l = int(b109.d_c), 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, d_mlp = int(w124.attn_real_dim), int(w124.mlp_real_dim)
    n_ve = min(n_l, 2 * int(b109.num_ve_banks))

    readin_fb = 3.0 * (2.0 * float(b109.ve_num_phases) * float(d_ri))
    ve_fb = 3.0 * (float(n_ve) * 2.0 * float(b109.ve_num_phases) * float(d_attn))
    attn_qkv_o_fb = 3.0 * (float(n_l) * 4.0 * 2.0 * float(d_ri) * float(d_attn))
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    attn_core_fb = 3.0 * (eff_ctx * 4.0 * float(d_attn))
    mlp_fb = 3.0 * (float(n_l) * 4.0 * float(d_ri) * float(d_mlp))

    f_samp = max(0.0, min(1.0, float(var_spec.full_vocab_tau)))
    ro_samp_fb = 3.0 * (2.0 * float(WAVE131_SAMPLED_K) * float(d_ri))
    ro_full_fb = 3.0 * (2.0 * float(rc.vocab_pad) * float(d_ri))
    ro_avg_fb = f_samp * ro_samp_fb + (1.0 - f_samp) * ro_full_fb

    cplm_fb = float(var_spec.cplm_num_heads) * 3.0 * (4.0 * float(d_ri) * float(var_spec.d_copy) + 2.0 * float(seq_len) * float(var_spec.d_copy))
    walsh_fb = 3.0 * (2.0 * float(seq_len) * float(WAVE133_WALSH_DIM)) if (bool(var_spec.enable_walsh_head) or bool(var_spec.enable_walsh_purity)) else 0.0
    # Informational MTP fwd+bwd FLOPs (tau < mtp_skip_tau): complex unitary d_c x d_c + sampled Strat-HT readout
    mtp_active_fb = 3.0 * (8.0 * float(d_c) * float(d_c) + 2.0 * float(WAVE131_SAMPLED_K) * float(d_ri))
    mtp_avg_fb = (float(var_spec.mtp_skip_tau) * mtp_active_fb) if float(b110.mtp_weight) > 0.0 else 0.0

    # Preserve exact Wave 133 `exact_strat_ht_flops_per_tok` ruler = trunk_fb + ro_avg_fb + cplm_fb + walsh_fb
    exact_strat_ht_fb = readin_fb + ve_fb + attn_qkv_o_fb + attn_core_fb + mlp_fb + ro_avg_fb + cplm_fb + walsh_fb
    total_with_mtp_fb = exact_strat_ht_fb + mtp_avg_fb
    comps = {
        "readin_ve": readin_fb + ve_fb,
        "attn_qkv_o": attn_qkv_o_fb,
        "attn_core": attn_core_fb,
        "mlp": mlp_fb,
        "readout_avg": ro_avg_fb,
        "cplm": cplm_fb,
        "walsh": walsh_fb,
        "mtp_avg": mtp_avg_fb,
    }
    shares_pct = {k: round(100.0 * v / max(1.0, total_with_mtp_fb), 2) for k, v in comps.items()}
    return {
        **base,
        "readin_fb_flops_per_tok": round(readin_fb, 1),
        "ve_fb_flops_per_tok": round(ve_fb, 1),
        "attn_qkv_o_fb_flops_per_tok": round(attn_qkv_o_fb, 1),
        "attn_core_fb_flops_per_tok": round(attn_core_fb, 1),
        "mlp_fb_flops_per_tok": round(mlp_fb, 1),
        "readout_samp_fb_flops_per_tok": round(ro_samp_fb, 1),
        "readout_full_fb_flops_per_tok": round(ro_full_fb, 1),
        "readout_avg_fb_flops_per_tok": round(ro_avg_fb, 1),
        "cplm_fb_flops_per_tok": round(cplm_fb, 1),
        "walsh_fb_flops_per_tok": round(walsh_fb, 1),
        "mtp_avg_fb_flops_per_tok": round(mtp_avg_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht_fb, 1),
        "total_with_mtp_flops_per_tok": round(total_with_mtp_fb, 1),
        "component_shares_pct_with_mtp": shares_pct,
    }


def compute_wave134_sparse_row_slope_and_projection(
    i1_res: dict[str, Any],
    i3_res: dict[str, Any],
    rows_hi: int = 13_300_000,
    rows_lo: int = 3_325_000,
    rows_proj: int = WAVE134_H100_8X_TARGET_SPARSE_ROWS,
) -> dict[str, float]:
    """Compute exact `mnats_per_row_doubling` from `I3` vs `I1` & zero-FLOP `8×H100` `85M`-row projection (`5` args)."""
    doublings_meas = math.log2(float(rows_hi) / float(max(1, rows_lo)))
    doublings_proj = math.log2(float(rows_proj) / float(max(1, rows_hi)))
    b1 = float(i1_res["official_10m_baseline"]["ce"])
    b3 = float(i3_res["official_10m_baseline"]["ce"])
    c1 = float(i1_res["official_10m_carry_kv"]["ce"])
    c3 = float(i3_res["official_10m_carry_kv"]["ce"])
    slope_base = 1000.0 * (b3 - b1) / doublings_meas
    slope_carry = 1000.0 * (c3 - c1) / doublings_meas
    gain_base = slope_base * doublings_proj
    gain_carry = slope_carry * doublings_proj
    return {
        "rows_hi": float(rows_hi),
        "rows_lo": float(rows_lo),
        "rows_proj_8xh100": float(rows_proj),
        "doublings_measured": round(doublings_meas, 4),
        "doublings_projected": round(doublings_proj, 4),
        "i1_baseline_ce": round(b1, 6),
        "i3_baseline_ce": round(b3, 6),
        "delta_baseline_mnats": round(1000.0 * (b3 - b1), 2),
        "mnats_per_row_doubling_baseline": round(slope_base, 3),
        "proj_85m_gain_mnats_baseline": round(gain_base, 2),
        "proj_85m_ce_baseline": round(b1 - gain_base / 1000.0, 6),
        "i1_carry_kv_ce": round(c1, 6),
        "i3_carry_kv_ce": round(c3, 6),
        "delta_carry_kv_mnats": round(1000.0 * (c3 - c1), 2),
        "mnats_per_row_doubling_carry_kv": round(slope_carry, 3),
        "proj_85m_gain_mnats_carry_kv": round(gain_carry, 2),
        "proj_85m_ce_carry_kv": round(c1 - gain_carry / 1000.0, 6),
    }


# ==============================================================================
# 3. Donated-Buffer Wave 134 Training Step (`ANVIL2` + `4H (0,1,2,3) + Walsh`)
# ==============================================================================
def _w134_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave134VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 134 `ANVIL2` + `4H (0,1,2,3) + Walsh` step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave133_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> Any:
        return wave134_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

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
        (float(opt_meta.get("grad_clip_norm", WAVE131_GROUP_CLIP_NORM)), False, 1.0 / float(ga_n)),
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


def make_wave134_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave134VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 134 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
        return _w134_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE134_COPY_SHIFTS_3H_FALLBACK",
    "WAVE134_COPY_SHIFTS_4H",
    "WAVE134_DEFAULT_FULL_VOCAB_TAU",
    "WAVE134_DEFAULT_MTP_SKIP_TAU",
    "WAVE134_DEFAULT_SPARSE_MIN_MULT",
    "WAVE134_H100_8X_TARGET_SPARSE_ROWS",
    "WAVE134_VALID_SHIFTS_SETS",
    "Wave134VariantSpec",
    "build_gf2_walsh128_codebook_np",
    "build_wave134_jax_train_state",
    "compute_wave134_cplm_qk_and_gates_jax",
    "compute_wave134_full_copy_probs_jax",
    "compute_wave134_per_component_flops_per_token",
    "compute_wave134_sparse_lr_mult",
    "compute_wave134_sparse_row_slope_and_projection",
    "init_wave134_jax_params",
    "make_wave134_jax_train_step",
    "partition_wave133_jax_params",
    "prepare_wave133_step_weights",
    "wave134_forward_blended_loss_from_sp_sum",
]
