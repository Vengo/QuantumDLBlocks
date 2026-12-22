r"""Wave 138 Primitives: Leak-Free Quadrature `TST` (`s=2 -> s=1`), Decoupled `CPLM` Plateau, & `1×` Split-Gate LR.

When to Use This Building Block:
- **Leak-Free Real Quadrature `TST` (`s = 2 -> s = 1` @ `tau_tst`, ported from 3090 Pass 7 `SR-7b`)**:
  - Looks up token-level `read_in`, split/4-order sparse, and `8×VE` BEFORE pairing, then combines adjacent
    same-document tokens via exact skew-symmetric `90°` real quadrature `J(v) = (-v_1, v_0, ...)`
    (`<v, Jv> == 0`, `||Jv|| == ||v||`) into exact power-of-2 Pallas-aligned `T_sup = T // 2` super-tokens
    (`256 / 512 / 1024`) with traced random parity `offset in {0, 1}` and zero cross-`<BOS>` leakage.
  - Uses stride-`2` RoPE (`pos = 2*t`), halved local attention windows (`W // 2`), and strictly future causal
    targets (`y_p1 = x[i1 + 1]` via identity readout, `y_p2 = x[i1 + 2]` via `mtp_unitary`, `0` target leakage).
- **Decoupled `CPLM` Schedule (`copy_head.*` Freeze -> Plateau -> Linear Cooldown)**:
  - Holds `copy_head` weights, `ANVIL2` rails, and `AdamW` states bit-for-bit frozen (`copy_lr_mult = 0.0`,
    `copy_step = 0`) during `s = 2`, then wakes `copy_head` fresh at `tau >= tau_tst` with a dedicated plateau
    `copy_lr_mult = 1.0` over `[tau_tst, copy_cd_start]` before linear decay `1.0 -> 0.10` over `[copy_cd_start, 1.0]`.
- **`1×` Base `adam_lr` Routing for Split-Sparse Gate Projections (`sparse_gate_proj`)**:
  - Routes `sparse_gate.{weight,bias}` and `engram_l2_gate.{weight,bias}` to `1×` base `adam_lr = 4.5e-4`
    (instead of `60×` scalar `0.027`) so per-token gates modulate smoothly inside `(0.2, 1.8)` without pinning,
    while uncapped `in_lambda_*` scalars remain in `scalar` (`0.027`).

Why It Was Built & Provenance (`Wave 138` / `EXPERIMENT_PLAN_157.md` / Rules 1–9):
- Composes frozen Wave 103–137 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    _complex_rms_norm_jax,
    _flatten_params,
    _jmm,
    _psi0_highway_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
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
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import _to_w131_spec_for_w134
from qdlblocks_jax.wave135_sssl_split_gqa import (
    WAVE135_J1_FULL_VOCAB_TAU,
    apply_wave135_split_sparse_sgd_jax,
)
from qdlblocks_jax.wave136_moe_and_sparse import compute_wave136_uncapped_sparse_gate_jax
from qdlblocks_jax.wave137_moe8_and_engram import (
    WAVE137_ENGRAM_INJECT_AFTER_LAYER,
    Wave137VariantSpec,
    _block_forward_w137_jax,
    apply_wave137_4order_sparse_sgd_jax,
    build_wave137_jax_train_state,
    compute_wave137_4order_sign_hashes_jax,
    compute_wave137_per_component_flops_per_token,
    gather_wave137_sparse_features_jax,
    partition_wave137_jax_params,
    prepare_wave137_step_weights,
    resolve_wave137_engram4_dims,
    wave137_forward_blended_loss_from_sp_sum,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_157.md Section 2
# ==============================================================================
WAVE138_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
WAVE138_SPARSE_GATE_BASE_ADAM_LR: float = 4.5e-4  # 1x base adam_lr (= 0.027 / 60)
WAVE138_TST_SWITCH_TAU_DEFAULT: float = 0.35
WAVE138_COPY_CD_START_DEFAULT: float = 0.50
WAVE138_COPY_MIN_LR_RATIO: float = 0.10
WAVE138_BRANCH_B_TST_TAU: float = 0.45
WAVE138_BRANCH_B_COPY_CD_START: float = 0.58
WAVE138_BRANCH_C_TST_TAU: float = 0.25
WAVE138_BRANCH_C_COPY_CD_START: float = 0.40
WAVE138_DUMMY_DOC_OFFSET: int = 999_999


@dataclass(frozen=True)
class Wave138TstSpec:
    """Immutable Wave 138 Quadrature `TST` + Decoupled `CPLM` + `1×` Gate LR spec (`7` fields <= 8)."""

    tst_enabled: bool = False
    tau_tst: float = WAVE138_TST_SWITCH_TAU_DEFAULT
    copy_cd_start: float = WAVE138_COPY_CD_START_DEFAULT
    copy_min_lr_ratio: float = WAVE138_COPY_MIN_LR_RATIO
    sparse_gate_lr: float = WAVE138_SPARSE_GATE_BASE_ADAM_LR
    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU
    sparse_mode: str = "split2_x0"

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.tau_tst) < 1.0):
            raise ValueError(f"tau_tst={self.tau_tst} must lie in [0.0, 1.0)")
        if bool(self.tst_enabled) and not (float(self.tau_tst) <= float(self.copy_cd_start) < 1.0):
            raise ValueError(f"copy_cd_start={self.copy_cd_start} must lie in [tau_tst, 1.0)")
        if float(self.sparse_gate_lr) <= 0.0:
            raise ValueError("sparse_gate_lr must be > 0")

    def to_w137_spec(self) -> Wave137VariantSpec:
        return Wave137VariantSpec(
            full_vocab_tau=float(self.full_vocab_tau),
            sparse_mode=str(self.sparse_mode),
            local_gqa_kv_heads=2,
            enable_moe=False,
            engram_after_layer=WAVE137_ENGRAM_INJECT_AFTER_LAYER,
        )


# ==============================================================================
# 1. Leak-Free Real Quadrature `TST` (`s = 2`) Pairing, Targets, & RoPE
# ==============================================================================
def apply_real_quadrature_j_jax(v: Any) -> Any:
    """Exact real skew-symmetric `90°` quadrature operator `J(v) = (-v_1, v_0, ...)` (`<v, Jv> == 0`, `||Jv|| == ||v||`)."""
    return jnp.stack((-v[..., 1::2], v[..., 0::2]), axis=-1).reshape(v.shape)


def pair_tst_s2_tensor_jax(x_tok: Any, doc_ids: Any, offset_s2: Any) -> tuple[Any, Any]:
    """Pair `(B, T, D)` into power-of-2 Pallas-aligned `T_sup = T // 2` super-tokens with `0` cross-`<BOS>` mix (`3` args).

    Supports traced `offset_s2 in {0, 1}` via `dynamic_slice_in_dim` so both parities share ONE compiled XLA graph.
    """
    bsz, seq_t = int(x_tok.shape[0]), int(x_tok.shape[1])
    t_even = (seq_t // 2) * 2
    off = jnp.asarray(offset_s2, dtype=jnp.int32) & jnp.asarray(1, dtype=jnp.int32)
    x_ext = jnp.concatenate((x_tok, x_tok[:, -1:, :]), axis=1)
    doc_pad = doc_ids[:, -1:] + jnp.asarray(WAVE138_DUMMY_DOC_OFFSET, dtype=jnp.int32)
    doc_ext = jnp.concatenate((doc_ids.astype(jnp.int32), doc_pad), axis=1)
    x_win = jax.lax.dynamic_slice_in_dim(x_ext, off, t_even, axis=1)
    doc_win = jax.lax.dynamic_slice_in_dim(doc_ext, off, t_even, axis=1)
    x_a, x_b = x_win[:, 0::2, :], x_win[:, 1::2, :]
    doc_a, doc_b = doc_win[:, 0::2], doc_win[:, 1::2]
    same_pair = doc_a == doc_b
    x_pair = ((x_a.astype(jnp.float32) + apply_real_quadrature_j_jax(x_b.astype(jnp.float32))) * WAVE138_INV_SQRT2).astype(x_tok.dtype)
    x_sup = jnp.where(same_pair[..., None], x_pair, x_b)
    _ = bsz
    return x_sup, doc_b


def slice_tst_s2_causal_targets_jax(targets: Any, doc_ids: Any, offset_s2: Any) -> tuple[Any, Any]:
    """Extract strictly future causal targets `(y_p1 = x[i1+1], y_p2 = x[i1+2])` for static `T_sup = T // 2` (`3` args)."""
    bsz, seq_t = int(targets.shape[0]), int(targets.shape[1])
    t_even = (seq_t // 2) * 2
    off = jnp.asarray(offset_s2, dtype=jnp.int32) & jnp.asarray(1, dtype=jnp.int32)
    neg_pad = jnp.full((bsz, 2), -1, dtype=jnp.int32)
    yb_ext = jnp.concatenate((targets.astype(jnp.int32), neg_pad), axis=1)
    d_last = doc_ids[:, -1:].astype(jnp.int32)
    doc_ext = jnp.concatenate(
        (doc_ids.astype(jnp.int32), d_last + WAVE138_DUMMY_DOC_OFFSET, d_last + WAVE138_DUMMY_DOC_OFFSET + 1),
        axis=1,
    )
    y_p1 = jax.lax.dynamic_slice_in_dim(yb_ext, off + 1, t_even, axis=1)[:, 0::2]
    y_p2_raw = jax.lax.dynamic_slice_in_dim(yb_ext, off + 2, t_even, axis=1)[:, 0::2]
    doc_i1 = jax.lax.dynamic_slice_in_dim(doc_ext, off + 1, t_even, axis=1)[:, 0::2]
    doc_i2 = jax.lax.dynamic_slice_in_dim(doc_ext, off + 2, t_even, axis=1)[:, 0::2]
    y_p2 = jnp.where(doc_i2 == doc_i1, y_p2_raw, jnp.asarray(-1, dtype=jnp.int32))
    return y_p1, y_p2


def _rope_cos_sin_w138_strided_jax(
    d_rot: int,
    seq_t: int,
    dtype: Any,
    rope_base: float,
    pos_stride: int = 2,
) -> tuple[Any, Any]:
    """Build stride-`2` RoPE `(cos_4d, sin_4d)` matching `_rope_cos_sin_w109_jax` at positions `pos_stride * t` (`5` args)."""
    rot_dims = max(1, int(d_rot) // 2)
    rot_f = 1.0 / (float(rope_base) ** (jnp.arange(rot_dims, dtype=jnp.float32) / float(rot_dims)))
    inv_f = jnp.concatenate((rot_f, jnp.zeros((int(d_rot) - rot_dims,), dtype=jnp.float32)), axis=0)
    pos = (jnp.arange(int(seq_t), dtype=jnp.int32) * int(pos_stride)).astype(jnp.float32)
    ang = pos[:, None] * inv_f[None, :]
    return jnp.cos(ang).astype(dtype)[None, None, :, :], jnp.sin(ang).astype(dtype)[None, None, :, :]


# ==============================================================================
# 2. Decoupled `CPLM` LR Schedule & `1×` Split-Sparse Gate Optimizer Routing
# ==============================================================================
def compute_wave138_copy_lr_mult(
    tokens_seen: int,
    target_tokens: int,
    trunk_lr_mult: float,
    tst_spec: Wave138TstSpec,
) -> float:
    """Compute decoupled `copy_head` LR multiplier (`0.0` during `s=2`, `1.0` plateau -> linear `0.10`, `4` args)."""
    if not bool(tst_spec.tst_enabled):
        return float(trunk_lr_mult)
    prog = float(tokens_seen) / float(max(1, int(target_tokens)))
    tau_tst = float(tst_spec.tau_tst)
    if prog < tau_tst:
        return 0.0
    cd_start = float(tst_spec.copy_cd_start)
    if prog <= cd_start:
        return 1.0
    cd_span = max(1.0e-6, 1.0 - cd_start)
    frac = min(1.0, max(0.0, (prog - cd_start) / cd_span))
    min_r = float(tst_spec.copy_min_lr_ratio)
    return float(1.0 - frac * (1.0 - min_r))


def partition_wave138_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route `sparse_gate.{weight,bias}` & `engram_l2_gate.{weight,bias}` to `sparse_gate_proj` (`1×` `adam_lr`).

    Uncapped `in_lambda_bi` / `in_lambda_tri` scalars remain in `scalar` (`0.027`) so they grow smoothly to `~7–8`.
    """
    buckets = partition_wave137_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if (low.startswith("sparse_gate.") or low.startswith("engram_l2_gate.")) and ("in_lambda" not in low):
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave138_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    tst_spec: Wave138TstSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 138 `ANVIL2` train state with `sparse_gate_proj` `1×` LR & `copy_step` counter (`7` args <= 8)."""
    opt_state, opt_meta = build_wave137_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave138_jax_params(params, model_cfg)
    out_state = {**opt_state, "copy_step": jnp.array(0, dtype=jnp.int32) if HAS_JAX else np.array(0, dtype=np.int32)}
    out_meta = {
        **opt_meta,
        "buckets": new_bkts,
        "sparse_gate_proj": float(tst_spec.sparse_gate_lr),
    }
    return out_state, out_meta


# ==============================================================================
# 3. Wave 138 Quadrature `TST` (`s = 2`) Forward & Blended/Dual-Target Loss
# ==============================================================================
def _apply_w138_engram_l2_s2_jax(
    x: Any,
    sp_l2_sup: Any,
    l2_gate_w: dict[str, Any],
    d_dims: tuple[int, int, int, int],
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Inject quadrature-paired `4-gram` + `skip-bigram` into residual channels `[384..767]` at `L2` during `s=2` (`4` args)."""
    dt = x.dtype
    d0, d1, d2, _d3 = d_dims
    h_ctx = _complex_rms_norm_jax(x)
    scale_l2, g_l2_tok, (lam_4g, lam_sk) = compute_wave136_uncapped_sparse_gate_jax(h_ctx, l2_gate_w)
    sp_l2_hi = jnp.concatenate(
        (scale_l2[..., 0:1].astype(dt) * sp_l2_sup[..., :d2].astype(dt),
         scale_l2[..., 1:2].astype(dt) * sp_l2_sup[..., d2:].astype(dt)),
        axis=-1,
    )
    sp_l2 = jnp.concatenate((jnp.zeros(sp_l2_sup.shape[:-1] + (d0 + d1,), dtype=dt), sp_l2_hi), axis=-1)
    return x + sp_l2, g_l2_tok, (lam_4g, lam_sk)


def forward_trunk_w138_tst_s2_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    offset_s2: Any,
    cfg: Wave128JaxModelConfig,
    var_spec: Wave137VariantSpec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, ...]]:
    """Leak-free `s = 2` Quadrature `TST` trunk returning `(xc_norm_sup, doc_raw, (row_scale, row_detune), aux)` (`7` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_raw = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    sp_mode = str(var_spec.sparse_mode)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_raw, w124.base)
    dt = x0_base.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    lam_bi, lam_tri = sp_sc["in_lambda"].astype(jnp.float32), sp_sc["in_lambda"].astype(jnp.float32)
    lam_4g, lam_sk = jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)
    g_x0_bt = jnp.ones((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    g_l2_bt = jnp.zeros((idx.shape[0], idx.shape[1] // 2, 2), dtype=jnp.float32)
    d_dims = resolve_wave137_engram4_dims(int(sp_sum.shape[-1]))

    if int(cfg.sparse_rows) > 0:
        if sp_mode == "split2_x0" and "sparse_gate" in hoisted_w:
            scale_x0, g_x0_bt, (lam_bi, lam_tri) = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            half_d = int(sp_sum.shape[-1]) // 2
            sp_in = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :half_d].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., half_d:].astype(dt)),
                axis=-1,
            )
            x0_tok = _complex_rms_norm_jax(x0_base + sp_in)
        elif sp_mode == "engram4_x0_l2" and "sparse_gate" in hoisted_w:
            scale_x0, g_x0_bt, (lam_bi, lam_tri) = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            d0, d1, d2, d3 = d_dims
            sp_x0_lo = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :d0].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., d0 : d0 + d1].astype(dt)),
                axis=-1,
            )
            sp_in = jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d2 + d3,), dtype=dt)), axis=-1)
            x0_tok = _complex_rms_norm_jax(x0_base + sp_in)
        else:
            x0_tok = _complex_rms_norm_jax(x0_base + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))
    else:
        x0_tok = x0_base

    ves_tok = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]

    # Leak-free s=2 real quadrature pairing AFTER token-level sparse + 8xVE
    x0, doc_sup = pair_tst_s2_tensor_jax(x0_tok, doc_raw, offset_s2)
    ves = [pair_tst_s2_tensor_jax(v_i, doc_raw, offset_s2)[0] for v_i in ves_tok]
    sp_l2_sup = None
    if sp_mode == "engram4_x0_l2" and int(cfg.sparse_rows) > 0:
        sp_l2_sup, _ = pair_tst_s2_tensor_jax(sp_sum[..., d_dims[0] + d_dims[1] :], doc_raw, offset_s2)

    t_sup = int(x0.shape[1])
    cos_4d, sin_4d = _rope_cos_sin_w138_strided_jax(d_rot, t_sup, dt, float(b109.rope_base), pos_stride=2)
    win_s1 = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    win_s2 = [max(1, w // 2) if w > 0 else 0 for w in win_s1]

    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)
    inj_l = min(int(var_spec.engram_after_layer), max(0, n_tot - 2))

    x, n_half, enc_states = x0, n_tot // 2, []
    e_num = int(var_spec.moe_num_experts)
    fe_uniform = jnp.full((n_tot, e_num), 1.0 / float(e_num), dtype=jnp.float32)
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_s2[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any, Any]:
            return _block_forward_w137_jax(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt, var_spec, eval_mode))

        x, _, _, _ = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_sup, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_sup, ve_l)
        if sp_l2_sup is not None and idx_l == inj_l and "engram_l2_gate" in hoisted_w:
            x, g_l2_bt, (lam_4g, lam_sk) = _apply_w138_engram_l2_s2_jax(x, sp_l2_sup, hoisted_w["engram_l2_gate"], d_dims)
        if idx_l < n_half:
            enc_states.append(x)

    h_ri = _complex_rms_norm_jax(x)
    exact_r = dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    return xc_norm, doc_raw, (row_scale, row_detune), (g_x0_bt, g_l2_bt, (lam_bi, lam_tri, lam_4g, lam_sk), fe_uniform)


def wave138_forward_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave137VariantSpec],
    flags: tuple[bool, bool, bool, bool],
    step_extra: tuple[Any | None, Any | None, Any],
) -> tuple[Any, tuple[Any, Any]]:
    """Strategy-dispatched Wave 138 forward (`s=2` Quadrature `TST` dual-target vs `s=1` W137 `CPLM` loss, `8` args)."""
    eval_mode, enable_mtp, use_sampled_ro, tst_s2_active = (bool(flags[0]), bool(flags[1]), bool(flags[2]), bool(flags[3]))
    mtp_w_ovr, rng_key, offset_s2 = step_extra
    if (not tst_s2_active) or eval_mode:
        return wave137_forward_blended_loss_from_sp_sum(
            hoisted_w, sp_sum, batch_xy, wh_book, cfg, specs, (eval_mode, enable_mtp, use_sampled_ro), (mtp_w_ovr, rng_key)
        )

    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    v134 = var_spec.to_w134_spec()
    w131_spec = _to_w131_spec_for_w134(v134)
    b109 = unwrap_w128_to_w109_cfg(cfg)
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_raw, (row_scale, row_detune), (g_x0_bt, g_l2_bt, lams4, fe_stack) = forward_trunk_w138_tst_s2_jax(
        hoisted_w, sp_sum, idx, offset_s2, cfg, var_spec, eval_mode=False
    )
    y_p1, y_p2 = slice_tst_s2_causal_targets_jax(tgt, doc_raw, offset_s2)
    ro_h = hoisted_w["readout"]
    xc_2d = xc_norm.reshape(-1, d_ri)
    y1_1d, y2_1d = y_p1.reshape(-1).astype(jnp.int32), y_p2.reshape(-1).astype(jnp.int32)

    nll_1, _, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y1_1d, ro_h, (row_scale, row_detune), v_valid, w131_spec,
        (use_sampled_ro, rng_key, float(calib_spec.born_floor_mult)),
    )
    vm1 = ((y1_1d >= 0) & (y1_1d < v_valid)).astype(jnp.float32)
    loss_1 = jnp.sum(nll_1 * vm1) / jnp.maximum(jnp.sum(vm1), 1.0)

    d_c = d_ri // 2
    wr, wi = hoisted_w["mtp_unitary"]["weight_re"], hoisted_w["mtp_unitary"]["weight_im"]
    xr, xi = xc_norm[..., :d_c], xc_norm[..., d_c:]
    pr = jnp.matmul(xr, wr.T, preferred_element_type=jnp.float32) - jnp.matmul(xi, wi.T, preferred_element_type=jnp.float32)
    pi = jnp.matmul(xr, wi.T, preferred_element_type=jnp.float32) + jnp.matmul(xi, wr.T, preferred_element_type=jnp.float32)
    z_m = jnp.concatenate((pr, pi), axis=-1).astype(xc_norm.dtype).reshape(-1, d_ri)
    nll_2, _, _ = _w131_flat_per_tok_nll_and_prob(
        z_m, y2_1d, ro_h, (row_scale, row_detune), v_valid, w131_spec,
        (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
    )
    vm2 = ((y2_1d >= 0) & (y2_1d < v_valid)).astype(jnp.float32)
    loss_2 = jnp.sum(nll_2 * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
    loss_tot = 0.5 * (loss_1 + loss_2)

    gx = jax.lax.stop_gradient(g_x0_bt.astype(jnp.float32))
    gl = jax.lax.stop_gradient(g_l2_bt.astype(jnp.float32))
    l0, l1, l2, l3 = (jax.lax.stop_gradient(v) for v in lams4)
    z0 = jnp.array(0.0, dtype=jnp.float32)
    diag_vec = jnp.stack([
        jnp.mean(gx[..., 0]), jnp.std(gx[..., 0]), jnp.mean(gx[..., 1]), jnp.std(gx[..., 1]),
        jnp.mean(gl[..., 0]), jnp.std(gl[..., 0]), jnp.mean(gl[..., 1]), jnp.std(gl[..., 1]),
        l0, l1, l2, l3, z0, z0,
    ])
    return loss_tot, (diag_vec, fe_stack)


# ==============================================================================
# 4. Exact `TST`-Amortized Per-Component FLOPs/tok & Decoupled Train Step
# ==============================================================================
def compute_wave138_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    tst_spec: Wave138TstSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact `TST`-amortized `Strat-HT` FLOPs/tok audit (`1×` readout/tok, `0.5×` trunk, `0.25×` attn core in `s=2`, `4` args)."""
    var_spec = tst_spec.to_w137_spec()
    f_s1 = compute_wave137_per_component_flops_per_token(cfg, var_spec, int(seq_len), int(batch_tokens))
    if not bool(tst_spec.tst_enabled):
        return {**f_s1, "tst_enabled": False, "tst_tau": 0.0}

    p1 = float(tst_spec.tau_tst)
    p2 = 1.0 - p1
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_c = int(b109.d_c)

    readin_ve = float(f_s1["readin_fb_flops_per_tok"]) + float(f_s1["ve_fb_flops_per_tok"])
    attn_qkv_o = (0.5 * p1 + p2) * float(f_s1["attn_qkv_o_fb_flops_per_tok"])
    attn_core = (0.25 * p1 + p2) * float(f_s1["attn_core_fb_flops_per_tok"])
    mlp_fb = (0.5 * p1 + p2) * float(f_s1["mlp_fb_flops_per_tok"])
    ro_avg = float(f_s1["readout_avg_fb_flops_per_tok"])  # 1.0x per real token in both s=2 and s=1!
    cplm_fb = p2 * float(f_s1["cplm_fb_flops_per_tok"])
    walsh_fb = p2 * float(f_s1["walsh_fb_flops_per_tok"])
    # Extra mtp_unitary linear during s=2 (0.5 * 3 * 8 * d_c^2 per real token); s=1 MTP off after tau_tst
    tst_mtp_lin = p1 * 0.5 * 3.0 * (8.0 * float(d_c * d_c))

    exact_strat_ht = readin_ve + attn_qkv_o + attn_core + mlp_fb + ro_avg + cplm_fb + walsh_fb + tst_mtp_lin
    comps = {
        "readin_ve": readin_ve, "attn_qkv_o": attn_qkv_o, "attn_core": attn_core, "mlp": mlp_fb,
        "readout_avg": ro_avg, "cplm": cplm_fb, "walsh": walsh_fb, "tst_mtp_lin": tst_mtp_lin,
    }
    return {
        **f_s1,
        "tst_enabled": True,
        "tst_tau": round(p1, 4),
        "attn_qkv_o_fb_flops_per_tok": round(attn_qkv_o, 1),
        "attn_core_fb_flops_per_tok": round(attn_core, 1),
        "mlp_fb_flops_per_tok": round(mlp_fb, 1),
        "cplm_fb_flops_per_tok": round(cplm_fb, 1),
        "walsh_fb_flops_per_tok": round(walsh_fb, 1),
        "mtp_avg_fb_flops_per_tok": round(tst_mtp_lin, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht, 1),
        "total_with_mtp_flops_per_tok": round(exact_strat_ht, 1),
        "component_shares_pct_with_mtp": {k: round(100.0 * v / max(1.0, exact_strat_ht), 2) for k, v in comps.items()},
    }


def _apply_w138_decoupled_anvil2_jax(
    leaves: list[Any],
    grad_leaves: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    paths: list[str],
    opt_meta: dict[str, Any],
    lr_pair: tuple[Any, Any],
    step_sched: tuple[Any, Any, Any, Any, Any],
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Apply `ANVIL2` separately to trunk leaves vs `copy_head` leaves (freezing `copy_head` when `copy_active=False`, `7` args)."""
    lr_trunk, lr_copy = lr_pair
    mom_t, step_t, mom_c, step_c, copy_active = step_sched
    bkts = opt_meta["buckets"]
    trunk_bkts = {p: ("skip_copy" if p.startswith("copy_head.") else b) for p, b in bkts.items()}
    copy_bkts = {p: (b if p.startswith("copy_head.") else "skip_trunk") for p, b in bkts.items()}

    new_leaves, new_fast, new_slow = _apply_w130_anvil2_muon_updates(
        leaves, grad_leaves, buf_pair, paths, {**opt_meta, "buckets": trunk_bkts}, lr_trunk, (mom_t, step_t)
    )
    has_copy_muon = any(p.startswith("copy_head.") and b in ("real_muon", "real_unitary") for p, b in bkts.items())
    if has_copy_muon:
        cand_leaves, cand_fast, cand_slow = _apply_w130_anvil2_muon_updates(
            new_leaves, grad_leaves, (new_fast, new_slow), paths, {**opt_meta, "buckets": copy_bkts}, lr_copy, (mom_c, step_c)
        )
        for i, p in enumerate(paths):
            if p.startswith("copy_head.") and bkts[p] in ("real_muon", "real_unitary"):
                new_leaves[i] = jnp.where(copy_active, cand_leaves[i], leaves[i])
                new_fast[p] = jnp.where(copy_active, cand_fast[p], buf_pair[0][p])
                new_slow[p] = jnp.where(copy_active, cand_slow[p], buf_pair[1][p])
    return new_leaves, new_fast, new_slow


def _w138_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave137VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 138 step (`s=2` TST / `s=1` decoupled `CPLM` + `1×` `sparse_gate_proj`, `7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro, tst_s2_active = bool(step_flags[0]), bool(step_flags[1]), bool(step_flags[2])
    sp_mode = str(var_spec.sparse_mode)
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp, copy_lr_mult = ss[0], ss[1], ss[2], ss[3]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows, n_l = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.num_layers)
    e_num = int(var_spec.moe_num_experts)

    # Random parity jitter offset in {0, 1} per step (traced int32 -> single XLA executable)
    off_s2 = jax.random.randint(jax.random.fold_in(rng_key, 138), (), 0, 2, dtype=jnp.int32)
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave137_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, tuple[Any, Any]]:
        return wave138_forward_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, var_spec),
            (False, enable_mtp, use_sampled_ro, tst_s2_active), (mtp_w, rkey, off_s2),
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any, Any], tuple[Any, ...]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        hs8 = compute_wave137_4order_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = gather_wave137_sparse_features_jax(sparse_table, hs8, sp_mode)
        (lm, (d_vec, fe_st)), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec, carry[2] + fe_st,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[3], gm),
        ), (*hs8, g_sp.astype(jnp.bfloat16))

    init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros((14,), dtype=jnp.float32), jnp.zeros((n_l, e_num), dtype=jnp.float32), init_g)
    (loss_sum, d_sum, fe_sum, g_sum), (*hs8_all, g_sp_all) = jax.lax.scan(_scan_body, init_carry, (x_micro, y_micro, subkeys))
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    copy_active = copy_lr_mult > jnp.array(0.0, dtype=jnp.float32)
    copy_step_i = opt_state["copy_step"] + jnp.where(copy_active, jnp.array(1, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32))
    copy_step_f = jnp.maximum(copy_step_i.astype(jnp.float32), jnp.array(1.0, dtype=jnp.float32))
    m_span = jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    m_base = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    w_den = float(max(1, WAVE103_MUON_MOMENTUM_WARMUP))
    mom_t = m_base + jnp.minimum(1.0, jnp.maximum(0.0, step_f / w_den)) * m_span
    mom_c = m_base + jnp.minimum(1.0, jnp.maximum(0.0, copy_step_f / w_den)) * m_span

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    grad_leaves, grads_finite, (gn_emb_sp, gn_bb, gn_ratio) = _clip_grads_with_group_telemetry_jax(
        jax.tree_util.tree_leaves(grads), paths, buckets, g_sp_all,
        (float(opt_meta.get("grad_clip_norm", WAVE131_GROUP_CLIP_NORM)), False, 1.0 / float(ga_n)),
    )
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]

    new_leaves, new_muon, new_muon_slow = _apply_w138_decoupled_anvil2_jax(
        leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta,
        (lr_mult * ms * opt_meta["muon_lr"], copy_lr_mult * ms * opt_meta["muon_lr"]),
        (mom_t, step_i, mom_c, copy_step_i, copy_active),
    )

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma", "sparse_gate_proj")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        is_copy_leaf = p.startswith("copy_head.")
        lm_leaf = copy_lr_mult if is_copy_leaf else lr_mult
        st_leaf = copy_step_f if is_copy_leaf else step_f
        if bkt == "phase":
            lr_l, wd_l = lm_leaf * ps * opt_meta["phase"], 0.0
        elif bkt == "head_root":
            lr_l, wd_l = lm_leaf * hrs * opt_meta["head_root"], head_wd
        elif bkt == "head_fine":
            lr_l, wd_l = lm_leaf * hfs * opt_meta["head_fine"], head_wd
        elif bkt == "beta":
            lr_l, wd_l = lm_leaf * os_ * beta_m * opt_meta["beta"], 0.0
        else:
            lr_l, wd_l = lm_leaf * os_ * opt_meta[bkt], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), st_leaf, lr_l, (wd_l, wd_mode))
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        if is_copy_leaf:
            pn = jnp.where(copy_active, pn, new_leaves[idx_i])
            mn = jnp.where(copy_active, mn, new_m[p])
            vn = jnp.where(copy_active, vn, new_v[p])
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg, diag_avg, fe_avg = loss_sum * inv_ga, d_sum * inv_ga, fe_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        if sp_mode == "engram4_x0_l2":
            out_table, nz_frac = apply_wave137_4order_sparse_sgd_jax(sparse_table, tuple(hs8_all), g_sp_all, lr_sp, ok, wd_clip)
        elif sp_mode == "split2_x0":
            out_table, nz_frac = apply_wave135_split_sparse_sgd_jax(sparse_table, tuple(hs8_all[:4]), g_sp_all, lr_sp, ok, wd_clip)
        else:
            out_table, nz_frac = _apply_w130_sparse_sgd_with_wd_jax(sparse_table, tuple(hs8_all[:4]), g_sp_all, lr_sp, ok, wd_clip)
    else:
        out_table, nz_frac = sparse_table, jnp.array(0.0, dtype=jnp.float32)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "copy_step": jnp.where(ok, copy_step_i, opt_state["copy_step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "muon_buf_slow": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, diag_avg, fe_avg)


def make_wave138_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave137VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool, bool] = (True, True, False),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 138 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]:
        return _w138_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


# ==============================================================================
# 5. Exact Zero-Leakage & `J`-Orthogonality Verifier (Unit Test & Pre-Flight)
# ==============================================================================
def verify_wave138_tst_zero_leakage_jax(
    params: dict[str, Any],
    sparse_table: Any,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave137VariantSpec,
) -> dict[str, float]:
    """Verify exact `0.0` target leakage (`x[i1+1]`, `x[i1+2]`), `<BOS>` isolation, & `J` orthogonality (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    v_lim = min(200, int(b109.readout_cfg.vocab_size) - 2)
    bos_id = int(b109.bos_token_id)
    rng = np.random.default_rng(777)

    x_probe = jnp.asarray(rng.standard_normal((2, 16, d_ri)).astype(np.float32))
    jx = apply_real_quadrature_j_jax(x_probe)
    j_ortho_err = float(jnp.max(jnp.abs(jnp.sum(x_probe * jx, axis=-1))))
    j_norm_err = float(jnp.max(jnp.abs(jnp.linalg.norm(jx, axis=-1) - jnp.linalg.norm(x_probe, axis=-1))))

    hw = prepare_wave137_step_weights(params, None, cfg, calib_spec, eval_mode=True)
    sp_mode = str(var_spec.sparse_mode)
    sp_rows = int(cfg.sparse_rows)

    def _run_s2(seq_np: np.ndarray, off_val: int) -> np.ndarray:
        idx = jnp.asarray(seq_np, dtype=jnp.int32)
        doc_ids = jnp.cumsum((idx == bos_id).astype(jnp.int32), axis=1)
        hs8 = compute_wave137_4order_sign_hashes_jax(idx, doc_ids, sp_rows)
        sp_sum = gather_wave137_sparse_features_jax(sparse_table, hs8, sp_mode)
        xc_sup, _, _, _ = forward_trunk_w138_tst_s2_jax(hw, sp_sum, idx, jnp.asarray(off_val, dtype=jnp.int32), cfg, var_spec, eval_mode=True)
        return np.asarray(xc_sup, dtype=np.float32)

    max_tgt_leak = 0.0
    max_bos_leak = 0.0
    for off in (0, 1):
        seq = rng.integers(10, max(20, v_lim), size=(2, 64), dtype=np.int32)
        seq[:, 20] = bos_id
        seq[:, 41] = bos_id
        h_base = _run_s2(seq, off)
        for t_chk in (5, 12, 22):
            i1 = off + 2 * t_chk + 1
            if i1 + 2 >= seq.shape[1]:
                continue
            seq_p = seq.copy()
            seq_p[:, i1 + 1] = (seq_p[:, i1 + 1] + 7) % max(11, v_lim)
            seq_p[:, i1 + 2] = (seq_p[:, i1 + 2] + 13) % max(11, v_lim)
            h_p = _run_s2(seq_p, off)
            max_tgt_leak = max(max_tgt_leak, float(np.max(np.abs(h_base[:, : t_chk + 1] - h_p[:, : t_chk + 1]))))
        # Cross-<BOS> isolation for both even (pos 20) and odd (pos 41) <BOS> indices:
        seq_b = seq.copy()
        seq_b[:, :20] = (seq_b[:, :20] + 19) % max(11, v_lim)
        h_b = _run_s2(seq_b, off)
        t_after_20 = (20 - off) // 2
        max_bos_leak = max(max_bos_leak, float(np.max(np.abs(h_base[:, t_after_20:] - h_b[:, t_after_20:]))))
        seq_b2 = seq.copy()
        seq_b2[:, 21:41] = (seq_b2[:, 21:41] + 23) % max(11, v_lim)
        h_b2 = _run_s2(seq_b2, off)
        t_after_41 = (41 - off) // 2
        max_bos_leak = max(max_bos_leak, float(np.max(np.abs(h_base[:, t_after_41:] - h_b2[:, t_after_41:]))))

    return {
        "tst_target_leak_max": max_tgt_leak,
        "tst_bos_leak_max": max_bos_leak,
        "quadrature_j_ortho_err": round(j_ortho_err, 9),
        "quadrature_j_norm_err": round(j_norm_err, 9),
    }


__all__ = [
    "WAVE138_BRANCH_B_COPY_CD_START",
    "WAVE138_BRANCH_B_TST_TAU",
    "WAVE138_BRANCH_C_COPY_CD_START",
    "WAVE138_BRANCH_C_TST_TAU",
    "WAVE138_COPY_CD_START_DEFAULT",
    "WAVE138_COPY_MIN_LR_RATIO",
    "WAVE138_INV_SQRT2",
    "WAVE138_SPARSE_GATE_BASE_ADAM_LR",
    "WAVE138_TST_SWITCH_TAU_DEFAULT",
    "Wave138TstSpec",
    "apply_real_quadrature_j_jax",
    "build_wave138_jax_train_state",
    "compute_wave138_copy_lr_mult",
    "compute_wave138_per_component_flops_per_token",
    "forward_trunk_w138_tst_s2_jax",
    "make_wave138_jax_train_step",
    "pair_tst_s2_tensor_jax",
    "partition_wave138_jax_params",
    "slice_tst_s2_causal_targets_jax",
    "verify_wave138_tst_zero_leakage_jax",
    "wave138_forward_loss_from_sp_sum",
]
