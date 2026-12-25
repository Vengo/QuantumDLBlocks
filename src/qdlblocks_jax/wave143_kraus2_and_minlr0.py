r"""Wave 143 Primitives: `min_lr=0.00`, Quantum-Native `K=2` Mixed-State Kraus Born Readout, `G1-MLP` Fallback, & `CWD 3.5×`.

When to Use This Building Block:
- **Quantum-Native `K = 2` Mixed-State Kraus Born Readout (`Arm R2`, 100% Gate-G4 Pure, Rule-9 Single-Pass VJP)**:
  - Upgrades Rank-1 `flat_homodyne` (`|⟨v|ψ_1⟩|²`) to a Rank-2 mixed density matrix `ρ = α_1 |ψ_1⟩⟨ψ_1| + α_2 |ψ_2⟩⟨ψ_2|`
    sharing the exact same `w_vocab` (`50,304 × 768`, `0` extra embedding HBM, `0` new carry buffers):
    - `ψ_1 = unit_norm(complex_rms_norm(x_fin))`, `ψ_2 = unit_norm(complex_rms_norm(U_2 @ x_fin))` with `U_2 ∈ U(384)`
      in `ANVIL2` complex Stiefel (`0.59M` params, random Haar complex unitary init).
    - `α = s / sum(s)` where `s = rational_sigmoid_01(W_mix @ rms_norm(x_fin) + b_mix)^2 + 1e-6`, `b_mix = [+1.5, -1.5]`.
    - Shared per-token `up_max = max(1, max_v up_1(v), max_v up_2(v))` yields exact unnormalized linear mixing
      `I_mix(v) = w_pos(v) * (α_1 phi_1(v) + α_2 phi_2(v)) + born_floor * inv_u^8`, keeping Stratified-HT `K = 4,096`
      `100%` unbiased (`E[Z_hat] == Z_full`) and streaming `w_vocab` once per batched GEMM (`ch = 1024` full-vocab scan).
- **Zero-Init `G1-MLP` Fallback (`r = 16`, `768 -> 16 -> 1536`, `+0.74%` EF)**:
  - Activates ONLY if `K = 2` Kraus preflight exceeds `29.0 GiB` HBM: gates full ungated `1536r` `QuadKerr` right before
    `W_down` with Step-0 `g_mlp == 1.0`.
- **Split `vocab_wd` / `phase_wd` Update-Cautious `AdamW` & `ANVIL2 3.5×` (`Arm R3`, `0` Extra FLOPs)**:
  - Allows raising `ANVIL2` cautious WD to `3.5×` (`0.035`) and `w_vocab` `AdamW` cautious WD to `0.04` while holding
    `w_embed` and `8×VE` at `0.02` (`0.0` WD on all scalars, biases, `Canon-ABCDE`, `G1`, `G1-MLP`, & `Kraus` `W_mix`).

Why It Was Built & Provenance (`Wave 143` / `EXPERIMENT_PLAN_162.md` / Rules 1–9):
- Composes frozen Wave 103–142 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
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
from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    _complex_rms_norm_jax,
    _flatten_params,
    _jmm,
    _np_to_param,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_GROUP_CLIP_NORM,
    Wave131VariantSpec,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
    build_stratified_ht_candidates_jax,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    _to_w131_spec_for_w134,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
)
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    _apply_stage_scales_concat_jax,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    apply_wave140_multiorder_sparse_sgd_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
    resolve_wave140_sparse_dims,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import (
    WAVE141_G1_BOTTLENECK_RANK,
    _attn_sublayer_w141_jax,
    compute_wave141_g1_gate_jax,
)
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (
    WAVE142_ADAMW_TABLE_WD,
    WAVE142_ANVIL_WD_MULT_2P5X,
    WAVE142_RSQRT_FLOOR,
    Wave142Spec,
    _apply_w142_anvil2_muon_updates,
    apply_wave142_adamw_cautious_wd_leaf_jax,
    build_wave142_jax_train_state,
    compute_wave142_per_component_flops_per_token,
    init_wave142_jax_params,
    partition_wave142_jax_params,
    prepare_wave142_step_weights,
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
WAVE143_DENSE_MIN_LR_ZERO: float = 0.0
WAVE143_ANVIL_WD_MULT_3P5X: float = 3.5
WAVE143_VOCAB_WD_0P04: float = 0.04
WAVE143_KRAUS_MIX_BIAS_INIT: tuple[float, float] = (1.5, -1.5)
WAVE143_KRAUS_SIMPLEX_EPS: float = 1.0e-6
WAVE143_KRAUS_FULL_SCAN_CH: int = 1024
WAVE143_G1_MLP_FALLBACK_RANK: int = 16


@dataclass(frozen=True)
class Wave143Spec:
    """Immutable Wave 143 spec (`K=2` Kraus Born readout, `G1-MLP` fallback, `min_lr=0`, split `CWD`, `7` fields)."""

    kraus_k: int = 1
    enable_g1_mlp: bool = False
    g1_mlp_rank: int = WAVE143_G1_MLP_FALLBACK_RANK
    min_lr_ratio: float = WAVE143_DENSE_MIN_LR_ZERO
    anvil_wd_mult: float = WAVE142_ANVIL_WD_MULT_2P5X
    vocab_wd: float = WAVE142_ADAMW_TABLE_WD
    phase_wd: float = WAVE142_ADAMW_TABLE_WD

    def __post_init__(self) -> None:
        if int(self.kraus_k) not in (1, 2):
            raise ValueError(f"Unsupported kraus_k={self.kraus_k}; expected 1 or 2")
        if int(self.g1_mlp_rank) <= 0:
            raise ValueError("g1_mlp_rank must be > 0")
        if not (0.0 <= float(self.min_lr_ratio) <= 1.0):
            raise ValueError("min_lr_ratio must lie in [0.0, 1.0]")
        if float(self.anvil_wd_mult) < 0.0 or float(self.vocab_wd) < 0.0 or float(self.phase_wd) < 0.0:
            raise ValueError("Weight decay values must be >= 0")

    def to_w142_spec(self) -> Wave142Spec:
        return Wave142Spec(
            canon_mode="abcde",
            enable_g1_gate=True,
            g1_rank=WAVE141_G1_BOTTLENECK_RANK,
            enable_mhc_n2=False,
            mlp_mode="quadkerr",
            anvil_wd_mult=float(self.anvil_wd_mult),
            adamw_table_wd=float(self.phase_wd),
        )


# ==============================================================================
# 1. Rank-2 Mixed-State Kraus Born Readout (100% Gate-G4 Pure, Rule-9 Custom VJP)
# ==============================================================================
def compute_wave143_kraus_states_jax(
    h_f: Any,
    xc_norm: Any,
    kraus_w: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Compute `(psi_2, alpha_2d, overlap_abs)` from `h_f = complex_rms_norm(x_fin)` (`3` args)."""
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    d_c = int(xc_norm.shape[-1]) // 2
    wr, wi = kraus_w["u2_re"], kraus_w["u2_im"]
    hr, hi = h_f[..., :d_c].astype(wr.dtype), h_f[..., d_c:].astype(wr.dtype)
    p2r = _jmm(hr, wr.T) - _jmm(hi, wi.T)
    p2i = _jmm(hr, wi.T) + _jmm(hi, wr.T)
    h2 = _complex_rms_norm_jax(jnp.concatenate((p2r, p2i), axis=-1).astype(dt)).astype(jnp.float32)
    psi_2 = (h2 * _rsqrt_jax(jnp.sum(h2 * h2, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    u_mix = _jmm(h_f.astype(kraus_w["mix_w"].dtype), kraus_w["mix_w"].T).astype(jnp.float32) + kraus_w["mix_b"].astype(jnp.float32)
    sm = _rational_sigmoid_01_jax(u_mix, exact_r)
    s2 = sm * sm + WAVE143_KRAUS_SIMPLEX_EPS
    alpha = s2 / jnp.sum(s2, axis=-1, keepdims=True)

    p1f, p2f = jax.lax.stop_gradient(xc_norm.astype(jnp.float32)), jax.lax.stop_gradient(psi_2.astype(jnp.float32))
    ov_r = jnp.sum(p1f[..., :d_c] * p2f[..., :d_c] + p1f[..., d_c:] * p2f[..., d_c:], axis=-1)
    ov_i = jnp.sum(p1f[..., :d_c] * p2f[..., d_c:] - p1f[..., d_c:] * p2f[..., :d_c], axis=-1)
    ov_sq = ov_r * ov_r + ov_i * ov_i
    ov_abs = ov_sq * _rsqrt_jax(jnp.maximum(ov_sq, WAVE142_RSQRT_FLOOR), True)
    return psi_2, alpha, ov_abs


def _kraus2_branch_ramp(r_v: Any, s_c: Any, d_c: Any, gamma_c: Any, cfg: Wave103ReadoutKernelConfig) -> tuple[Any, Any, Any, Any, Any]:
    r2 = r_v * r_v
    r3 = r2 * r_v
    r_eff = r_v + gamma_c * r3
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_eff - d_c[:, None])
    u2e = u * u + float(cfg.ramp_eps)
    inv_rad = jax.lax.rsqrt(u2e)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2e * inv_rad), 0.0)
    return r2, r3, r_eff, inv_rad, up


def _kraus2_per_tok_fwd_core(
    z_pair: tuple[Any, Any, Any],
    w_pair: tuple[Any, Any],
    ctrl: tuple[Any, Any, Any],
    yc: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any]:
    """Exact Gate-G4 `K = 2` mixed-state Kraus per-token `(nll_tok, p_vocab_det)` (`0` exp, `5` args)."""
    z1, z2, al = z_pair
    w_eff, w_pos = w_pair
    s_c, d_c, gamma_c = ctrl
    v_cols, v_floor_cnt, cfg = meta
    c_sz = int(z1.shape[0])
    fl = float(cfg.safe_div_floor)
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_cols)
    v_row = (yc >= 0) & (yc < int(v_cols))
    yc_safe = jnp.where(v_row, yc, 0)
    rows = jnp.arange(c_sz, dtype=jnp.int32)

    prec = jax.lax.Precision.HIGHEST if z1.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_both = jnp.matmul(jnp.concatenate((z1, z2), axis=0), w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    r1, r2 = r_both[:c_sz], r_both[c_sz:]
    _, _, _, _, up1 = _kraus2_branch_ramp(r1, s_c, d_c, gamma_c, cfg)
    _, _, _, _, up2 = _kraus2_branch_ramp(r2, s_c, d_c, gamma_c, cfg)

    m1 = jnp.max(jnp.where(c_mask[None, :], up1, 0.0), axis=-1)
    m2 = jnp.max(jnp.where(c_mask[None, :], up2, 0.0), axis=-1)
    inv_u = 1.0 / jnp.maximum(jnp.maximum(m1, m2), 1.0)
    iu8 = inv_u ** 8
    u1s, u2s = up1 * inv_u[:, None], up2 * inv_u[:, None]
    u1_4, u2_4 = (u1s * u1s) ** 2, (u2s * u2s) ** 2
    phi1, phi2 = u1_4 * u1_4, u2_4 * u2_4
    phi_mix = al[:, 0:1] * phi1 + al[:, 1:2] * phi2

    z_t_s = jnp.maximum(
        jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_mix, 0.0), axis=-1)
        + float(int(v_floor_cnt)) * float(cfg.born_floor) * iu8,
        fl,
    )
    i_y_s = jnp.maximum(w_pos[yc_safe] * phi_mix[rows, yc_safe] + float(cfg.born_floor) * iu8, fl)
    nll_tok = jnp.where(v_row, jnp.log(z_t_s) - jnp.log(i_y_s), 0.0)
    p_vocab_det = jnp.where(v_row, jnp.clip(i_y_s / z_t_s, 1.0e-30, 1.0), 1.0)
    return nll_tok, jax.lax.stop_gradient(p_vocab_det)


def _kraus2_per_tok_bwd_core(
    z_pair: tuple[Any, Any, Any],
    w_pair: tuple[Any, Any],
    ctrl: tuple[Any, Any, Any],
    yc: Any,
    g_nll_tok: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any], tuple[Any, Any, Any]]:
    """Rule-9 single-pass batched GEMM backward for `K = 2` Kraus Born readout (`6` args)."""
    z1, z2, al = z_pair
    w_eff, w_pos = w_pair
    s_c, d_c, gamma_c = ctrl
    v_cols, v_floor_cnt, cfg = meta
    c_sz = int(z1.shape[0])
    fl = float(cfg.safe_div_floor)
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_cols)
    v_row = (yc >= 0) & (yc < int(v_cols))
    yc_safe = jnp.where(v_row, yc, 0)
    rows = jnp.arange(c_sz, dtype=jnp.int32)

    prec = jax.lax.Precision.HIGHEST if z1.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    z_both = jnp.concatenate((z1, z2), axis=0)
    r_both = jnp.matmul(z_both, w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    r1, r2 = r_both[:c_sz], r_both[c_sz:]
    r1_2, r1_3, r1_eff, ir1, up1 = _kraus2_branch_ramp(r1, s_c, d_c, gamma_c, cfg)
    r2_2, r2_3, r2_eff, ir2, up2 = _kraus2_branch_ramp(r2, s_c, d_c, gamma_c, cfg)

    m1 = jnp.max(jnp.where(c_mask[None, :], up1, 0.0), axis=-1)
    m2 = jnp.max(jnp.where(c_mask[None, :], up2, 0.0), axis=-1)
    inv_u = 1.0 / jnp.maximum(jnp.maximum(m1, m2), 1.0)
    iu8 = inv_u ** 8
    u1s, u2s = up1 * inv_u[:, None], up2 * inv_u[:, None]
    u1_4, u2_4 = (u1s * u1s) ** 2, (u2s * u2s) ** 2
    phi1, phi2 = u1_4 * u1_4, u2_4 * u2_4
    phi_mix = al[:, 0:1] * phi1 + al[:, 1:2] * phi2

    z_t_s = jnp.maximum(
        jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_mix, 0.0), axis=-1)
        + float(int(v_floor_cnt)) * float(cfg.born_floor) * iu8,
        fl,
    )
    i_y_s = jnp.maximum(w_pos[yc_safe] * phi_mix[rows, yc_safe] + float(cfg.born_floor) * iu8, fl)
    eff_g = g_nll_tok.astype(jnp.float32) * v_row.astype(jnp.float32)

    d_imix = jnp.where(c_mask[None, :], (eff_g / z_t_s)[:, None], 0.0)
    d_imix = d_imix.at[rows, yc_safe].add(-eff_g / i_y_s)
    d_imix = jnp.where(c_mask[None, :], d_imix, 0.0)
    d_w_pos = jnp.sum(d_imix * phi_mix, axis=0) * c_mask.astype(jnp.float32)

    d_phi_mix = d_imix * w_pos[None, :]
    d_al = jnp.stack((jnp.sum(d_phi_mix * phi1, axis=-1), jnp.sum(d_phi_mix * phi2, axis=-1)), axis=-1)
    dz1 = (d_phi_mix * al[:, 0:1]) * (8.0 * phi1 * ir1) * WAVE103_SINGLE_FOCK_SCALE
    dz2 = (d_phi_mix * al[:, 1:2]) * (8.0 * phi2 * ir2) * WAVE103_SINGLE_FOCK_SCALE

    ds_c = jnp.sum(dz1 * r1_eff + dz2 * r2_eff, axis=-1)
    dd_c = -jnp.sum(dz1 + dz2, axis=-1)
    dr1_eff, dr2_eff = dz1 * s_c[:, None], dz2 * s_c[:, None]
    d_gamma = jnp.sum(dr1_eff * r1_3 + dr2_eff * r2_3)
    dr1 = (dr1_eff * (1.0 + 3.0 * gamma_c * r1_2)).astype(z1.dtype)
    dr2 = (dr2_eff * (1.0 + 3.0 * gamma_c * r2_2)).astype(z2.dtype)
    dr_both = jnp.concatenate((dr1, dr2), axis=0)

    dz_both = jnp.matmul(dr_both, w_eff, preferred_element_type=jnp.float32, precision=prec).astype(z1.dtype)
    d_w_eff = jnp.matmul(dr_both.T, z_both, preferred_element_type=jnp.float32, precision=prec)
    return (dz_both[:c_sz], dz_both[c_sz:], d_al), (d_w_eff, d_w_pos), (ds_c, dd_c, d_gamma)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(4,))
    def _w143_kraus2_per_tok_vjp(
        z_pair: tuple[Any, Any, Any], w_pair: tuple[Any, Any], ctrl: tuple[Any, Any, Any], yc: Any,
        meta: tuple[int, int, Wave103ReadoutKernelConfig],
    ) -> tuple[Any, Any]:
        return _kraus2_per_tok_fwd_core(z_pair, w_pair, ctrl, yc, meta)

    def _w143_kraus2_fwd(
        z_pair: tuple[Any, Any, Any], w_pair: tuple[Any, Any], ctrl: tuple[Any, Any, Any], yc: Any,
        meta: tuple[int, int, Wave103ReadoutKernelConfig],
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _kraus2_per_tok_fwd_core(z_pair, w_pair, ctrl, yc, meta)
        return out, (z_pair, w_pair, ctrl, yc)

    def _w143_kraus2_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any], tuple[Any, Any, Any], None]:
        z_pair, w_pair, ctrl, yc = res
        dz_p, (dw_e, dw_p), d_ct = _kraus2_per_tok_bwd_core(z_pair, w_pair, ctrl, yc, g_out[0], meta)
        return dz_p, (dw_e.astype(w_pair[0].dtype), dw_p), d_ct, None

    _w143_kraus2_per_tok_vjp.defvjp(_w143_kraus2_fwd, _w143_kraus2_bwd)

    @partial(jax.custom_vjp, nondiff_argnums=(4,))
    def _w143_kraus2_full_scan_vjp(
        z_ch: tuple[Any, Any, Any], w_pair: tuple[Any, Any], ctrl_ch: tuple[Any, Any, Any], y_ch: Any,
        meta: tuple[int, int, Wave103ReadoutKernelConfig],
    ) -> tuple[Any, Any]:
        z1_c, z2_c, al_c = z_ch
        s_c, d_c, gam = ctrl_ch

        def _step(_: Any, xs: tuple[Any, ...]) -> tuple[None, tuple[Any, Any]]:
            return None, _kraus2_per_tok_fwd_core((xs[0], xs[1], xs[2]), w_pair, (xs[3], xs[4], gam), xs[5], meta)

        _, (nll_c, p_c) = jax.lax.scan(_step, None, (z1_c, z2_c, al_c, s_c, d_c, y_ch))
        return nll_c, jax.lax.stop_gradient(p_c)

    def _w143_kraus2_scan_fwd(
        z_ch: tuple[Any, Any, Any], w_pair: tuple[Any, Any], ctrl_ch: tuple[Any, Any, Any], y_ch: Any,
        meta: tuple[int, int, Wave103ReadoutKernelConfig],
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _w143_kraus2_full_scan_vjp(z_ch, w_pair, ctrl_ch, y_ch, meta)
        return out, (z_ch, w_pair, ctrl_ch, y_ch)

    def _w143_kraus2_scan_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any], tuple[Any, Any, Any], None]:
        (z1_c, z2_c, al_c), w_pair, (s_c, d_c, gam), y_ch = res
        g_nll_c = g_out[0]

        def _bwd(acc: tuple[Any, Any, Any], xs: tuple[Any, ...]) -> tuple[tuple[Any, Any, Any], tuple[Any, ...]]:
            dw_a, dwp_a, dg_a = acc
            (dz1, dz2, dal), (dwe, dwp), (ds, dd, dg) = _kraus2_per_tok_bwd_core(
                (xs[0], xs[1], xs[2]), w_pair, (xs[3], xs[4], gam), xs[5], xs[6], meta
            )
            return (dw_a + dwe.astype(jnp.float32), dwp_a + dwp, dg_a + dg), (dz1, dz2, dal, ds, dd)

        init_a = (jnp.zeros_like(w_pair[0], dtype=jnp.float32), jnp.zeros_like(w_pair[1], dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32))
        (dw_t, dwp_t, dg_t), (dz1_c, dz2_c, dal_c, ds_c, dd_c) = jax.lax.scan(_bwd, init_a, (z1_c, z2_c, al_c, s_c, d_c, y_ch, g_nll_c))
        return (dz1_c, dz2_c, dal_c), (dw_t.astype(w_pair[0].dtype), dwp_t), (ds_c, dd_c, dg_t), None

    _w143_kraus2_full_scan_vjp.defvjp(_w143_kraus2_scan_fwd, _w143_kraus2_scan_bwd)
else:
    _w143_kraus2_per_tok_vjp = None  # type: ignore[assignment]
    _w143_kraus2_full_scan_vjp = None  # type: ignore[assignment]


def compute_wave143_kraus2_nll_and_prob_jax(
    z_pair_2d: tuple[Any, Any, Any],
    y_1d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    v_valid: int,
    var_spec: Wave131VariantSpec,
    samp_meta: tuple[bool, Any | None, float],
) -> tuple[Any, Any]:
    """Stratified-HT (`K=4096`) or full-vocab (`ch=1024`) `K=2` Kraus `(nll_tok, p_vocab_det)` (`7` args)."""
    z1_2d, z2_2d, al_2d = z_pair_2d
    s_1d, d_1d = ctrl
    use_sampled, rng_key, bf_mult = samp_meta
    bf_val = WAVE103_HOMODYNE_FLOOR * float(bf_mult)
    kcfg_base = Wave103ReadoutKernelConfig(
        chunk_tokens=WAVE143_KRAUS_FULL_SCAN_CH, block_v=512, use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR, neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=bf_val,
    )
    n_tok = int(z1_2d.shape[0])
    if use_sampled and rng_key is not None and int(var_spec.sampled_k) < int(v_valid):
        sl_sz = min(int(var_spec.sampled_slice_tokens), n_tok)
        if n_tok % sl_sz != 0:
            sl_sz = n_tok
        n_sl = n_tok // sl_sz
        k_sz = min(int(var_spec.sampled_k), int(v_valid))
        skeys = jax.random.split(rng_key, n_sl)
        nll_parts, prob_parts = [], []
        for i in range(n_sl):
            a, b = i * sl_sz, (i + 1) * sl_sz
            ys = y_1d[a:b]
            c_ids, ht_m, loc_t, _ = build_stratified_ht_candidates_jax(ys, ro_h["w_pos"], skeys[i], v_valid, (k_sz, int(var_spec.stratified_head_k)))
            w_sub = ro_h["w_eff"][c_ids]
            wp_ht = ro_h["w_pos"][c_ids] * ht_m
            n_i, p_i = _w143_kraus2_per_tok_vjp(
                (z1_2d[a:b], z2_2d[a:b], al_2d[a:b]), (w_sub, wp_ht),
                (s_1d[a:b], d_1d[a:b], ro_h["gamma_coinc"]), loc_t, (k_sz, int(v_valid), kcfg_base),
            )
            nll_parts.append(n_i)
            prob_parts.append(p_i)
        return jnp.concatenate(nll_parts, axis=0), jnp.concatenate(prob_parts, axis=0)

    ch = min(WAVE143_KRAUS_FULL_SCAN_CH, n_tok) if (n_tok % min(WAVE143_KRAUS_FULL_SCAN_CH, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    nll_ch, p_ch = _w143_kraus2_full_scan_vjp(
        (z1_2d.reshape(n_ch, ch, -1), z2_2d.reshape(n_ch, ch, -1), al_2d.reshape(n_ch, ch, 2)),
        (ro_h["w_eff"], ro_h["w_pos"]),
        (s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), ro_h["gamma_coinc"]),
        y_1d.reshape(n_ch, ch),
        (int(v_valid), int(v_valid), kcfg_base),
    )
    return nll_ch.reshape(-1), p_ch.reshape(-1)


def compute_wave143_kraus2_probs_chunk_jax(
    z_pair: tuple[Any, Any, Any],
    ctrl_c: tuple[Any, Any],
    ro_h: dict[str, Any],
    v_valid: int,
    born_floor: float,
) -> Any:
    """Exact normalized `K = 2` Kraus probability matrix `(C, V_pad)` for Official `10.49M` & autopsy (`5` args)."""
    z1, z2, al = z_pair
    sc, dc = ctrl_c
    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_sz = int(z1.shape[0])
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_valid)
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_sz, block_v=512, use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR, neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=float(born_floor),
    )
    prec = jax.lax.Precision.HIGHEST if z1.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_both = jnp.matmul(jnp.concatenate((z1, z2), axis=0), w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    _, _, _, _, up1 = _kraus2_branch_ramp(r_both[:c_sz], sc, dc, gamma_c, kcfg)
    _, _, _, _, up2 = _kraus2_branch_ramp(r_both[c_sz:], sc, dc, gamma_c, kcfg)
    up_max = jnp.maximum(jnp.maximum(jnp.max(jnp.where(c_mask[None, :], up1, 0.0), axis=-1, keepdims=True), jnp.max(jnp.where(c_mask[None, :], up2, 0.0), axis=-1, keepdims=True)), 1.0)
    inv_u = 1.0 / up_max
    u1s, u2s = up1 * inv_u, up2 * inv_u
    phi1, phi2 = ((u1s * u1s) ** 2) ** 2, ((u2s * u2s) ** 2) ** 2
    phi_mix = al[:, 0:1] * phi1 + al[:, 1:2] * phi2
    raw_p = jnp.where(c_mask[None, :], w_pos[None, :] * phi_mix + float(born_floor) * (inv_u ** 8), 0.0)
    return raw_p / jnp.maximum(jnp.sum(raw_p, axis=-1, keepdims=True), WAVE103_SAFE_DIV_FLOOR)


# ==============================================================================
# 2. Parameter Init, Routing, Split `vocab_wd`/`phase_wd`, Hoisting, & FLOPs
# ==============================================================================
def resolve_wave143_adamw_leaf_wd(path: str, opt_meta: dict[str, Any]) -> float:
    """Split Update-Cautious `AdamW` WD: `vocab_wd` on `w_vocab`, `phase_wd` on `w_embed`/`8×VE`, `0.0` elsewhere (`2` args)."""
    low = str(path).lower()
    if low == "readout.w_vocab" or low.endswith(".w_vocab"):
        return float(opt_meta.get("vocab_wd", WAVE142_ADAMW_TABLE_WD))
    if low.endswith("phase_table.phase_fp32"):
        return float(opt_meta.get("phase_wd", WAVE142_ADAMW_TABLE_WD))
    return 0.0


def init_wave143_jax_params(cfg: Wave128JaxModelConfig, spec: Wave143Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 143 params (`W142 Q1` base + optional `K=2` Kraus `U_2/W_mix` or `G1-MLP` fallback, `3` args)."""
    params = init_wave142_jax_params(cfg, spec.to_w142_spec(), seed=int(seed))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_c, n_tot, bf16 = int(b109.d_c), int(b109.num_layers), bool(b109.bfloat16_weights)
    d_ri, d_mlp = 2 * d_c, int(w124.mlp_real_dim)
    rng = np.random.default_rng(int(seed) + 1430)

    if int(spec.kraus_k) == 2:
        a_r = rng.standard_normal((d_c, d_c))
        b_i = rng.standard_normal((d_c, d_c))
        m_real = np.block([[a_r, -b_i], [b_i, a_r]])
        u_m, _, vt_m = np.linalg.svd(m_real, full_matrices=False)
        q_real = u_m @ vt_m
        params["kraus_head"] = {
            "u2_unitary": {
                "weight_re": _np_to_param(q_real[:d_c, :d_c].astype(np.float32), bf16),
                "weight_im": _np_to_param(q_real[d_c:, :d_c].astype(np.float32), bf16),
            },
            "mix_w": _np_to_param(np.zeros((2, d_ri), dtype=np.float32), bf16),
            "mix_b": _np_to_param(np.asarray(WAVE143_KRAUS_MIX_BIAS_INIT, dtype=np.float32), False),
        }

    if bool(spec.enable_g1_mlp):
        r_m = int(spec.g1_mlp_rank)
        std_1 = float(max(1, d_ri)) ** -0.5
        blocks = dict(params["blocks"])
        for idx_l in range(n_tot):
            blk = dict(blocks[str(idx_l)])
            blk["g1_mlp"] = {
                "w1": _np_to_param(rng.normal(0.0, std_1, size=(r_m, d_ri)).astype(np.float32), bf16),
                "w2": _np_to_param(np.zeros((d_mlp, r_m), dtype=np.float32), bf16),
                "bias": _np_to_param(np.zeros((d_mlp,), dtype=np.float32), False),
            }
            blocks[str(idx_l)] = blk
        params["blocks"] = blocks
    return params


def partition_wave143_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route `kraus_head.u2_unitary.*` -> `complex_unitary`, `kraus_head.mix_*` & `g1_mlp.*` -> `sparse_gate_proj` (`2` args)."""
    buckets = partition_wave142_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if low == "kraus_head.u2_unitary.weight_re":
            buckets[k] = "complex_unitary_re"
        elif low == "kraus_head.u2_unitary.weight_im":
            buckets[k] = "complex_unitary_im"
        elif low.startswith("kraus_head.mix_") or ".g1_mlp." in low:
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave143_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave143Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 143 `ANVIL2` train state reconciling `kraus_head`, `g1_mlp`, & split `vocab_wd`/`phase_wd` (`7` args)."""
    opt_state, opt_meta = build_wave142_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, spec.to_w142_spec(), muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave143_jax_params(params, model_cfg)
    flat = _flatten_params(params)
    muon_buf, muon_slow = dict(opt_state["muon_buf"]), dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        arr = flat[p]
        if b_new in ("complex_unitary_re", "complex_unitary_im") and p not in muon_buf:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
            muon_slow[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
        elif b_new == "sparse_gate_proj":
            muon_buf.pop(p, None)
            muon_slow.pop(p, None)
            if p not in adam_m or tuple(adam_m[p].shape) != tuple(arr.shape):
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=jnp.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=jnp.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "muon_buf_slow": muon_slow, "adam_m": adam_m, "adam_v": adam_v,
    }
    return out_state, {
        **opt_meta,
        "buckets": new_bkts,
        "anvil_wd_mult": float(spec.anvil_wd_mult),
        "vocab_wd": float(spec.vocab_wd),
        "phase_wd": float(spec.phase_wd),
    }


def prepare_wave143_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 143 step weights including optional `kraus_head` and `g1_mlp` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave142_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "kraus_head" in params:
        kh = params["kraus_head"]
        out["kraus_head"] = {
            "u2_re": kh["u2_unitary"]["weight_re"].astype(work_dt),
            "u2_im": kh["u2_unitary"]["weight_im"].astype(work_dt),
            "mix_w": kh["mix_w"].astype(work_dt),
            "mix_b": kh["mix_b"].astype(jnp.float32),
        }
    blocks_out = dict(out["blocks"])
    for k_b, blk_p in params["blocks"].items():
        if "g1_mlp" in blk_p:
            bh = dict(blocks_out[k_b])
            gm = blk_p["g1_mlp"]
            bh["g1_mlp"] = {"w1": gm["w1"].astype(work_dt), "w2": gm["w2"].astype(work_dt), "bias": gm["bias"].astype(jnp.float32)}
            blocks_out[k_b] = bh
    out["blocks"] = blocks_out
    return out


def compute_wave143_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave143Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 143 dual FLOPs audit (`exact_strat_ht` & `all_in`) including `K=2` Kraus & `G1-MLP` (`4` args)."""
    f_base = compute_wave142_per_component_flops_per_token(cfg, spec.to_w142_spec(), int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_c, n_l, d_mlp = int(b109.d_c), int(b109.num_layers), int(w124.mlp_real_dim)
    d_ri = 2 * d_c
    kraus_fb = 0.0
    if int(spec.kraus_k) == 2:
        u2_fb = 3.0 * 4.0 * 2.0 * float(d_c * d_c)
        mix_fb = 3.0 * 2.0 * float(2 * d_ri)
        ro2_fb = float(f_base["readout_avg_fb_flops_per_tok"])
        kraus_fb = u2_fb + mix_fb + ro2_fb
    g1_mlp_fb = (float(n_l) * 3.0 * 2.0 * float(d_ri * int(spec.g1_mlp_rank) + int(spec.g1_mlp_rank) * d_mlp)) if bool(spec.enable_g1_mlp) else 0.0
    extra = kraus_fb + g1_mlp_fb
    return {
        **f_base,
        "kraus_k2_fb_flops_per_tok": round(kraus_fb, 1),
        "g1_mlp_fb_flops_per_tok": round(g1_mlp_fb, 1),
        "exact_strat_ht_flops_per_tok": round(float(f_base["exact_strat_ht_flops_per_tok"]) + extra, 1),
        "total_with_mtp_flops_per_tok": round(float(f_base["total_with_mtp_flops_per_tok"]) + extra, 1),
        "all_in_flops_per_tok": round(float(f_base["all_in_flops_per_tok"]) + extra, 1),
    }


# ==============================================================================
# 3. Wave 143 Trunk (`G1-MLP` Optional), Loss (`K=2` Kraus), & Donated Step
# ==============================================================================
def _mlp_sublayer_w143_jax(x_in: Any, doc_ids: Any, blk_w: dict[str, Any], resid_scale: float, mlp_qt: str) -> Any:
    dt = x_in.dtype
    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x_in)
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"]) if "canon_c" in blk_w else h_mlp
    u = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], mlp_qt)
    if "canon_d" in blk_w:
        u = apply_wave140_causal_canon_k4_jax(u, doc_ids, blk_w["canon_d"])
    act = _quad_kerr_jax(u, mlp_w["kerr_thresh"], dt)
    if "g1_mlp" in blk_w:
        act = act * compute_wave141_g1_gate_jax(h_m, blk_w["g1_mlp"]).astype(dt)
    return resid_scale * linear_qt_dispatch_jax(act, mlp_w["w_down_real"], mlp_qt)


def forward_trunk_w143_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave143Spec,
    eval_mode: bool,
) -> tuple[Any, Any, Any, tuple[Any, Any], tuple[Any, Any, Any]]:
    """Run Wave 143 trunk returning `(h_f, xc_norm, doc_ids, ctrl, (g4, l4, g1_stats))` (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    dims = resolve_wave140_sparse_dims(d_ri, "engram4_x0_l2")
    dims_x0, dims_l2 = dims[:2], dims[2:]
    w_x0 = int(sum(dims_x0))

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    sc_x0, g_x0, lam_x0 = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
    sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, dims_x0, dt)
    if "canon_e0" in hoisted_w:
        sp_x0_lo = apply_wave140_causal_canon_k4_jax(sp_x0_lo, doc_ids, hoisted_w["canon_e0"])
    x0 = _complex_rms_norm_jax(x0_base + jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d_ri - w_x0,), dtype=dt)), axis=-1))

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)
    inj_l2 = min(WAVE137_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2))

    n_half, enc_states = n_tot // 2, []
    g_l2 = jnp.zeros((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    lam_l2 = jnp.zeros((2,), dtype=jnp.float32)
    g1_stats_l, x_s = [], x0

    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x_s = apply_su2_cayley_mirror_skip_jax(x_s, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x_s + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x_s = _psi0_highway_jax(x_s, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk(x_i: Any, x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any]:
            xb, ad, g1_v = _attn_sublayer_w141_jax(x_i, x0_i, bw, (c4, s4, d_id, v_l), cfg, win_l)
            xm = xb + ad
            return xm + _mlp_sublayer_w143_jax(xm, d_id, bw, float(b109.resid_scale), eff_mlp_qt), g1_v

        x_s, g1_v = jax.checkpoint(_blk)(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        g1_f = jax.lax.stop_gradient(g1_v.astype(jnp.float32))
        g1_stats_l.append(jnp.stack((jnp.mean(g1_f), jnp.std(g1_f), jnp.min(g1_f), jnp.max(g1_f))))

        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            x_s, g_l2, lam_l2, _ = apply_wave140_l2_engram_inject_jax(
                x_s, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), (dims_l2, w_x0, True)
            )
        if idx_l < n_half:
            enc_states.append(x_s)

    h_f = _complex_rms_norm_jax(x_s).astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    _ = spec
    return h_f, xc_norm, doc_ids, (row_scale, row_detune), (jnp.concatenate((g_x0, g_l2), axis=-1), jnp.concatenate((lam_x0, lam_l2), axis=0), jnp.stack(g1_stats_l, axis=0))


def wave143_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave143Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 143 forward returning `(loss_tot, diag_vec_16)` (`K=1` or `K=2` Kraus Born readout, `8` args)."""
    tokens, targets = batch_xy
    calib_spec, spec = specs
    v134 = spec.to_w142_spec().to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    h_f, xc_norm, doc_ids, (row_scale, row_detune), (g4, l4, g1_st) = forward_trunk_w143_jax(hoisted_w, sp_sum, idx, cfg, spec, eval_mode)
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    samp_meta = (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult))

    if int(spec.kraus_k) == 2 and "kraus_head" in hoisted_w:
        psi_2, alpha_3d, ov_abs = compute_wave143_kraus_states_jax(h_f, xc_norm, hoisted_w["kraus_head"])
        nll_vocab, p_vocab_det = compute_wave143_kraus2_nll_and_prob_jax(
            (xc_2d, psi_2.reshape(-1, d_ri), alpha_3d.reshape(-1, 2)), y_1d, ro_h,
            (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134), samp_meta,
        )
        a2_s = jax.lax.stop_gradient(alpha_3d[..., 1])
        k_diag = jnp.stack((jnp.mean(a2_s), jnp.std(a2_s), jnp.mean(ov_abs), jnp.array(0.0, dtype=jnp.float32)))
    else:
        nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
            xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134), samp_meta,
        )
        k_diag = jnp.zeros((4,), dtype=jnp.float32)

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(xc_norm, doc_ids, hoisted_w["copy_head"], v134)
    p_copy_tgt, g_eff, _ = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], v134,
    )
    g_flat, pc_flat = g_eff.reshape(-1), p_copy_tgt.reshape(-1)
    p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
    r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
    loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
    loss_tot = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

    # t+2 MTP stays single-branch (K=1) cleanly per EXPERIMENT_PLAN_162.md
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
            z_m, y_t2_eff, ro_h, (s_m, d_m), v_valid, _to_w131_spec_for_w134(v134),
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_tot + mtp_w * loss_t2

    g4_s, l4_s = jax.lax.stop_gradient(g4.astype(jnp.float32)), jax.lax.stop_gradient(l4.astype(jnp.float32))
    diag16 = jnp.concatenate((
        jnp.mean(g4_s, axis=(0, 1)), l4_s,
        jnp.stack([jnp.mean(g1_st[:, 0]), jnp.mean(g1_st[:, 1]), jnp.min(g1_st[:, 2]), jnp.max(g1_st[:, 3])]),
        k_diag,
    ))
    return loss_tot, diag16


def _w143_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave143Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 143 step (`min_lr=0`, `K=2` Kraus Born, split `vocab_wd`/`phase_wd`, `7` args)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows = int(b109.bos_token_id), int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave143_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave143_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, ...]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_can = case_lut[xm] if case_lut is not None else xm
        hs = compute_wave140_order_sign_hashes_jax(xm, x_can, doc_ids, sp_rows, "engram4_x0_l2")
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs)
        (lm, d_vec), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[2], gm),
        ), (*hs, g_sp.astype(jnp.bfloat16))

    init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros((16,), dtype=jnp.float32), init_g)
    (loss_sum, d_sum, g_sum), (*hs_all, g_sp_all) = jax.lax.scan(_scan_body, init_carry, (x_micro, y_micro, subkeys))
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

    new_leaves, new_muon, new_muon_slow = _apply_w142_anvil2_muon_updates(
        leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
    )

    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma", "sparse_gate_proj")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_l = lr_mult * ps * opt_meta["phase"]
        elif bkt == "head_root":
            lr_l = lr_mult * hrs * opt_meta["head_root"]
        elif bkt == "head_fine":
            lr_l = lr_mult * hfs * opt_meta["head_fine"]
        elif bkt == "beta":
            lr_l = lr_mult * os_ * beta_m * opt_meta["beta"]
        else:
            lr_l = lr_mult * os_ * opt_meta[bkt]
        wd_l = resolve_wave143_adamw_leaf_wd(p, opt_meta)
        pn, mn, vn = apply_wave142_adamw_cautious_wd_leaf_jax(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), step_f, lr_l, wd_l)
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg, diag_avg = loss_sum * inv_ga, d_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    out_table, nz_frac = apply_wave140_multiorder_sparse_sgd_jax(sparse_table, tuple(hs_all), g_sp_all, lr_sp, ok, wd_clip)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "muon_buf_slow": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, diag_avg)


def make_wave143_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave143Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 143 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: tuple[Any, ...],
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        return _w143_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE143_ANVIL_WD_MULT_3P5X",
    "WAVE143_DENSE_MIN_LR_ZERO",
    "WAVE143_G1_MLP_FALLBACK_RANK",
    "WAVE143_KRAUS_FULL_SCAN_CH",
    "WAVE143_KRAUS_MIX_BIAS_INIT",
    "WAVE143_KRAUS_SIMPLEX_EPS",
    "WAVE143_VOCAB_WD_0P04",
    "Wave143Spec",
    "build_wave143_jax_train_state",
    "compute_wave143_kraus2_nll_and_prob_jax",
    "compute_wave143_kraus2_probs_chunk_jax",
    "compute_wave143_kraus_states_jax",
    "compute_wave143_per_component_flops_per_token",
    "forward_trunk_w143_jax",
    "init_wave143_jax_params",
    "make_wave143_jax_train_step",
    "partition_wave143_jax_params",
    "prepare_wave143_step_weights",
    "resolve_wave143_adamw_leaf_wd",
    "wave143_forward_blended_loss_from_sp_sum",
]
