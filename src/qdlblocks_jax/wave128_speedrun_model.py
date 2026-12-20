r"""Wave 128 Full-Width `10M x 1024` Sign-Trick Sparse + Sampled Flat Homodyne Speedrun Model (`EXPERIMENT_PLAN_147.md`).

When to Use This Building Block:
- **Arm D1 (`w128_d1_fullsparse_330m`, `~0.166 EF`)**: Exact 1-variable isolation over Wave 127 `Arm C2`
  (`8L x d_real=1024`, `No-WY`, `H=4x128r`, `3072r qt3_mlp`, `A2+S2` readout), replacing the rank-32 bottleneck
  (`8M x 32 x 2 -> 1024`) with a **unified full-width `10M x 1024` BF16 sign-trick hashed bigram+trigram table**
  (`20.48 GB` HBM, zero-init, zero per-row optimizer state, direct `x0` + scalar `x_final` skip).
- **Arm D2 (`w128_d2_sampled_10l_330m`, `~0.21–0.225 EF`)**: Stacks Arm D1's `10M x 1024` table + **`10L` depth**
  + **EOS-aligned best-fit doc packing** + **flat `2b_r1_homodyne_plus` Born readout with shared-candidate sampling**
  (`K = 4,096` shared negatives for `tau < 0.70`, exact full `50,304` vocab for `tau >= 0.70` and eval).

Why It Was Built & Provenance (`Wave 128` / `EXPERIMENT_PLAN_147.md` / Rule 4 & Rule 6):
- Composes frozen Wave 103–127 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
- Donates `sparse_table` in-place via `table.at[h].add(delta)` with `delta` gated by `ok` BEFORE scatter so XLA
  NEVER duplicates the `20.48 GB` table (`Peak HBM <= 27 GiB` on `31.25 GiB` `v6e-1`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math
from typing import Any

import numpy as np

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
    _np_to_param,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _symmetric_row_int8_ste_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave105_a2s2_and_capped_beta import WAVE105_S2_COINC_INIT_RAW, compute_capped_beta_eff_jax
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (
    _positive_povm_weights_w108,
    wave108_fused_a2s2_loss_jax,
)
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
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    WAVE123_BIGRAM_HASH_P1,
    WAVE123_BIGRAM_HASH_P2,
    _readin_w123_forward_jax,
)
from qdlblocks_jax.wave125_b1poly_flagship import (
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    Wave125B1PolyAttnConfig,
    wave125_pallas_b1poly_flash_attention,
)
from qdlblocks_jax.wave126_fast_sparse_model import (
    WAVE126_TRIGRAM_HASH_P1,
    WAVE126_TRIGRAM_HASH_P2,
    WAVE126_TRIGRAM_HASH_P3,
    Wave126JaxModelConfig,
    _ve_w126_forward_jax,
    build_wave126_jax_train_state,
    init_wave126_aux_state,
    init_wave126_jax_params,
    partition_wave126_jax_params,
    prepare_wave126_step_weights,
    retract_wave126_real_stiefel_ema,
)
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_sampled_readout_and_eval import (
    WAVE128_DEFAULT_FULL_VOCAB_TAU,
    WAVE128_DEFAULT_SAMPLED_NEG_K,
    _compute_a2s2_ce_and_top1_jax,
    _compute_flat_s2_ce_and_top1_jax,
    wave128_full_flat_homodyne_loss_jax,
    wave128_sampled_homodyne_loss_jax,
    wave128_sampled_t2_mtp_loss_jax,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_147.md Section 3
# ==============================================================================
WAVE128_DEFAULT_SPARSE_ROWS: int = 10_000_000
WAVE128_VALID_READOUT_KINDS: tuple[str, ...] = ("a2_s2", "flat_homodyne")
WAVE128_SIGN_BI_P1: int = 37199
WAVE128_SIGN_BI_P2: int = 29473
WAVE128_SIGN_TRI_P1: int = 16381
WAVE128_SIGN_TRI_P2: int = 27449
WAVE128_SIGN_TRI_P3: int = 41117
WAVE128_SPARSE_IN_LAMBDA_INIT: float = 1.0
WAVE128_SPARSE_OUT_LAMBDA_INIT: float = 0.05
WAVE128_SPARSE_LR_DEFAULT: float = 0.15
WAVE128_SPARSE_STEP_CLIP: float = 0.10
WAVE128_SPARSE_REF_BATCH_TOK: float = 16_384.0
WAVE128_CARRY_KV_GLOBAL_CAP: int = 2048


@dataclass(frozen=True)
class Wave128JaxModelConfig:
    """Wave 128 Full-Width `10M x 1024` Sparse + Sampled Flat Homodyne Config (`7` fields <= 8)."""

    base: Wave126JaxModelConfig = Wave126JaxModelConfig()
    sparse_rows: int = WAVE128_DEFAULT_SPARSE_ROWS
    sparse_lr: float = WAVE128_SPARSE_LR_DEFAULT
    readout_kind: str = "a2_s2"
    sampled_neg_k: int = WAVE128_DEFAULT_SAMPLED_NEG_K
    full_vocab_tau: float = WAVE128_DEFAULT_FULL_VOCAB_TAU
    sparse_out_lambda_init: float = WAVE128_SPARSE_OUT_LAMBDA_INIT

    def __post_init__(self) -> None:
        if str(self.readout_kind) not in WAVE128_VALID_READOUT_KINDS:
            raise ValueError(f"Unsupported readout_kind={self.readout_kind!r}; expected {WAVE128_VALID_READOUT_KINDS}")
        if int(self.sparse_rows) < 0:
            raise ValueError("sparse_rows must be >= 0")


def unwrap_w128_to_w109_cfg(cfg: Wave128JaxModelConfig) -> Any:
    """Unwrap `Wave128JaxModelConfig` cleanly to its inner `Wave109JaxModelConfig`."""
    return cfg.base.base.base.base.base.base.base.base


def init_wave128_aux_state(cfg: Wave128JaxModelConfig) -> dict[str, Any] | None:
    """Return `A2+S2` aux_state for `a2_s2`, or `None` for flat `flat_homodyne` (zero clusters!)."""
    if str(cfg.readout_kind) == "flat_homodyne":
        return None
    return init_wave126_aux_state(cfg.base)


def init_wave128_sparse_table(cfg: Wave128JaxModelConfig) -> Any:
    """Allocate zero-init `bf16[sparse_rows, 2*d_c]` directly in HBM (`20.48 GB`, ZERO FP32 scratch!)."""
    d_ri = 2 * int(unwrap_w128_to_w109_cfg(cfg).d_c)
    rows = max(1, int(cfg.sparse_rows))
    if HAS_JAX:
        return jnp.zeros((rows, d_ri), dtype=jnp.bfloat16)
    return np.zeros((rows, d_ri), dtype=np.float32)


def init_wave128_jax_params(cfg: Wave128JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 128 dense params (`a2_s2` OR flat `50,304 x d_ri` `flat_homodyne`) + sparse scalars."""
    params = init_wave126_jax_params(cfg.base, seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    rc = b109.readout_cfg
    d_ri, bf16 = 2 * int(b109.d_c), bool(b109.bfloat16_weights)
    params["sparse_scalars"] = {
        "in_lambda": _np_to_param(np.array(WAVE128_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
        "out_lambda": _np_to_param(np.array(float(cfg.sparse_out_lambda_init), dtype=np.float32), False),
    }
    if str(cfg.readout_kind) == "flat_homodyne":
        rng = np.random.default_rng(int(seed) + 1280)
        ro = dict(params["readout"])
        for k_old in ("w_root", "w_fine", "p_tail", "povm_theta_root", "povm_theta_fine", "coinc_fine_raw", "beta_fine_raw", "lo_bias_fine"):
            ro.pop(k_old, None)
        v_pad = int(rc.vocab_pad)
        w_raw = rng.standard_normal((v_pad, d_ri)).astype(np.float32)
        w_raw = w_raw / np.maximum(np.linalg.norm(w_raw, axis=-1, keepdims=True), 1.0e-6)
        ro["w_vocab"] = _np_to_param(w_raw, bf16)
        ro["povm_theta"] = _np_to_param(np.zeros((v_pad,), dtype=np.float32), False)
        ro["coinc_raw"] = _np_to_param(np.array(WAVE105_S2_COINC_INIT_RAW, dtype=np.float32), False)
        params["readout"] = ro
    return params


def partition_wave128_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 128 dense leaves (`w_vocab` -> `head_root`, `povm_theta` -> `povm`, `sparse_scalars` -> `scalar`)."""
    buckets = partition_wave126_jax_params(params, cfg.base)
    for k in list(buckets.keys()):
        low = k.lower()
        if low.startswith("sparse_scalars."):
            buckets[k] = "scalar"
        elif low == "readout.w_vocab":
            buckets[k] = "head_root"
        elif low == "readout.povm_theta":
            buckets[k] = "povm"
        elif low == "readout.coinc_raw":
            buckets[k] = "coinc"
    return buckets


def build_wave128_jax_train_state(
    params: dict[str, Any], model_cfg: Wave128JaxModelConfig, opt_cfg: Wave109JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 128 dense optimizer state reconciling `flat_homodyne` & `sparse_scalars` (ZERO sparse table state!)."""
    opt_state, opt_meta = build_wave126_jax_train_state(params, model_cfg.base, opt_cfg)
    new_buckets = partition_wave128_jax_params(params, model_cfg)
    old_buckets = opt_meta["buckets"]
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf, adam_m, adam_v = dict(opt_state["muon_buf"]), dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_buckets.items():
        if b_new == old_buckets.get(p) and (p in muon_buf or p in adam_m):
            continue
        arr = flat[p]
        if b_new in muon_bkts:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            if p not in muon_buf:
                muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if p not in adam_m:
                z = jnp.zeros_like(arr, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_m[p], adam_v[p] = z, z
    return {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v,
    }, {**opt_meta, "buckets": new_buckets}


def prepare_wave128_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave128JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 128 dense step weights cleanly for BOTH `a2_s2` and flat `flat_homodyne` readouts."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    rc = b109.readout_cfg
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))

    if str(cfg.readout_kind) == "a2_s2":
        hoisted = prepare_wave126_step_weights(params, aux_state, cfg.base, eval_mode=eval_mode)
    else:
        # Hoist trunk via Wave 126 with tiny dummy a2_s2 readout, then replace with exact flat `2b_r1_homodyne_plus`
        v_r = int(rc.head_vocab) + int(rc.num_clusters)
        ro_p = params["readout"]
        dummy_aux = {"slot_mask": jnp.ones((int(rc.num_clusters), 1), dtype=jnp.float32)}
        dummy_ro = {
            "w_root": ro_p["w_vocab"][:1], "w_fine": jnp.ones((int(rc.num_clusters), 1, int(rc.tail_dim)), dtype=work_dt),
            "p_tail": ro_p["w_vocab"][:1, :1], "povm_theta_root": jnp.zeros((v_r,), dtype=jnp.float32),
            "povm_theta_fine": jnp.zeros((int(rc.num_clusters), 1), dtype=jnp.float32),
            "coinc_raw": ro_p["coinc_raw"], "coinc_fine_raw": ro_p["coinc_raw"],
            "b_raw": ro_p["b_raw"], "beta_fine_raw": ro_p["b_raw"],
            "vac_proj": ro_p["vac_proj"], "lo_proj": ro_p["lo_proj"],
            "lo_bias": ro_p["lo_bias"], "lo_bias_fine": ro_p["lo_bias"],
        }
        hoisted = prepare_wave126_step_weights({**params, "readout": dummy_ro}, dummy_aux, cfg.base, eval_mode=eval_mode)
        w_v = ro_p["w_vocab"].astype(jnp.float32)
        w_eff = (w_v * _rsqrt_jax(jnp.sum(w_v * w_v, axis=-1, keepdims=True) + WAVE103_NORM_EPS, work_dt == jnp.float32)).astype(work_dt)
        if use_ste:
            w_eff = _symmetric_row_int8_ste_jax(w_eff)
        v_mask = (jnp.arange(int(rc.vocab_pad), dtype=jnp.int32) < int(rc.vocab_size)).astype(jnp.float32)
        w_pos = _positive_povm_weights_w108(ro_p["povm_theta"], v_mask)
        beta_eff = compute_capped_beta_eff_jax(
            ro_p["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
        )
        cr = ro_p["coinc_raw"].astype(jnp.float32)
        gamma_c = float(rc.coinc_max) * ((cr * cr) / (1.0 + cr * cr))
        hoisted["readout"] = {
            "w_eff": w_eff, "w_pos": w_pos, "beta_eff": beta_eff, "gamma_coinc": gamma_c,
            "vac_proj_w": ro_p["vac_proj"]["weight"].astype(work_dt),
            "lo_proj_w": ro_p["lo_proj"]["weight"].astype(work_dt),
            "lo_bias": ro_p["lo_bias"].astype(jnp.float32),
        }
    hoisted["sparse_scalars"] = params["sparse_scalars"]
    return hoisted


def compute_wave128_sign_hashes_jax(
    idx: Any, doc_ids: Any, sparse_rows: int, prev_carry2: tuple[Any, Any] | None = None
) -> tuple[Any, Any, Any, Any]:
    """Compute `<BOS>`-isolated unified `10M` bigram+trigram hashes & decorrelated `+-1` signs (`4` args)."""
    idx_i32 = idx.astype(jnp.int32)
    bsz, seq_t = idx_i32.shape
    if prev_carry2 is not None:
        p_tok2, p_doc2 = prev_carry2
        ext_tok = jnp.concatenate((p_tok2.astype(jnp.int32), idx_i32), axis=1)
        ext_doc = jnp.concatenate((p_doc2.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        t_m2, t_m1 = ext_tok[:, :-2], ext_tok[:, 1:-1]
        same_1 = ext_doc[:, 2:] == ext_doc[:, 1:-1]
        same_2 = same_1 & (ext_doc[:, 2:] == ext_doc[:, :-2])
    else:
        t_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
        same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
        if seq_t < 3:
            t_m2 = jnp.zeros_like(idx_i32)
            same_2 = jnp.zeros((bsz, seq_t), dtype=jnp.bool_)
        else:
            t_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1)
            same_2 = same_1 & jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1)

    mod_r = max(1, int(sparse_rows) - 1)
    raw_bi = jnp.bitwise_xor(t_m1 * WAVE123_BIGRAM_HASH_P1, idx_i32 * WAVE123_BIGRAM_HASH_P2)
    h_bi = jnp.where(same_1, jnp.remainder(jnp.abs(raw_bi), mod_r) + 1, 0)
    sb_raw = jnp.bitwise_xor(t_m1 * WAVE128_SIGN_BI_P1, idx_i32 * WAVE128_SIGN_BI_P2)
    sign_bi = jnp.where(same_1, jnp.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    raw_tri = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m2 * WAVE126_TRIGRAM_HASH_P1, t_m1 * WAVE126_TRIGRAM_HASH_P2),
        idx_i32 * WAVE126_TRIGRAM_HASH_P3,
    )
    h_tri = jnp.where(same_2, jnp.remainder(jnp.abs(raw_tri), mod_r) + 1, 0)
    st_raw = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m2 * WAVE128_SIGN_TRI_P1, t_m1 * WAVE128_SIGN_TRI_P2),
        idx_i32 * WAVE128_SIGN_TRI_P3,
    )
    sign_tri = jnp.where(same_2, jnp.where((st_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)
    return h_bi, sign_bi, h_tri, sign_tri


def _block_forward_w128_nowy(
    x: Any, x0: Any, blk_w: dict[str, Any], ctx: tuple[Any, Any, Any, Any], cfg: Wave128JaxModelConfig, layer_cfg: tuple[int, float, str]
) -> Any:
    """Compact `No-WY` `B1-poly` (`BQ=256, BK=512`) + direct real `8xVE` + `qt3_mlp` block (`6` args <= 8)."""
    w126 = cfg.base
    w125 = w126.base
    w124 = w125.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt = int(layer_cfg[0]), float(layer_cfg[1]), str(layer_cfg[2])
    bsz, seq_t, d_ri = x.shape
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real, dt = d_attn // n_h, x.dtype
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    if ve_l is not None and "ve_gate" in blk_w:
        ve_b = ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        v = blk_w["sa_lambdas"][0].astype(dt) * v + blk_w["sa_lambdas"][1].astype(dt) * (ve_b * vg)

    q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k, 1, 2)), cos_4d, sin_4d)
    v = jnp.swapaxes(v, 1, 2)
    if win_l == 0 and seq_t > 1:
        k = _apply_real_half_key_shift_jax(k, doc_ids)

    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_f = WAVE103_NORM_EPS + float(w125.vac_scale) * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    a_cfg = Wave125B1PolyAttnConfig(
        window_size=int(win_l), vac_eps=float(b109.attn_cfg.vac_eps),
        block_q=min(int(b109.attn_cfg.block_q), max(8, seq_t)),
        block_k=min(int(b109.attn_cfg.block_k), max(8, seq_t)),
        use_pallas=bool(b109.attn_cfg.use_pallas),
    )
    o = wave125_pallas_b1poly_flash_attention(q, k, v, a_cfg, (doc_ids, vac_f, blk_w["attn_gamma"]))

    vn = _real_unit_norm_jax(v)
    ov = jnp.sum(o.astype(jnp.float32) * vn.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o = (o.astype(jnp.float32) - xsa_a * ov * vn.astype(jnp.float32)).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    x = x + resid_scale * _jmm((jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn), blk_w["out_proj_real"].T).astype(dt)

    mlp_w = blk_w["mlp"]
    z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mlp_w["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * linear_qt_dispatch_jax(y_r, mlp_w["w_down_real"], mlp_qt)


def _forward_trunk_w128_jax(
    hoisted_w: dict[str, Any], sp_sum: Any, idx: Any, cfg: Wave128JaxModelConfig, eval_mode: bool
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Run Wave 128 trunk + readout control scalars (`xc_norm, doc_ids, (row_scale, row_detune)`)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)

    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    if int(cfg.sparse_rows) > 0:
        x0 = _complex_rms_norm_jax(x0 + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)

    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w128_nowy(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

        x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)

    if int(cfg.sparse_rows) > 0:
        x = x + sp_sc["out_lambda"].astype(dt) * sp_sum.astype(dt)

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
    return xc_norm, doc_ids, (row_scale, row_detune)


def wave128_forward_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    cfg: Wave128JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    flags: tuple[bool, bool, bool, bool] = (False, False, True, False),
    step_extra: tuple[Any | None, Any | None] = (None, None),
) -> Any:
    """Forward CE + optional MTP loss taking active `sp_sum = e_bi + e_tri` (`7` args <= 8).

    `flags = (eval_mode, return_aux, enable_mtp, use_sampled_ro)`.
    `step_extra = (mtp_weight_override, rng_key)`.
    """
    tokens, targets = batch_xy
    eval_mode, return_aux, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2]), bool(flags[3])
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

    if str(cfg.readout_kind) == "a2_s2":
        if aux_state is None:
            raise ValueError("Wave 128 a2_s2 requires aux_state.")
        loss_ar = wave108_fused_a2s2_loss_jax(xc_2d, y_1d, ro_h, aux_state, (row_scale, row_detune), rc.to_w106_ro_cfg())
        loss_tot = loss_ar
        if (not eval_mode) and enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
            loss_t2 = compute_train_only_t2_root_mtp_loss_jax(xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110)
            mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
            loss_tot = loss_ar + mtp_w * loss_t2
    elif use_sampled_ro and (not eval_mode):
        loss_ar, (c_ids, w_sub, wp_sub) = wave128_sampled_homodyne_loss_jax(
            xc_2d, y_1d, ro_h, (row_scale, row_detune), rng_key, v_valid, int(cfg.sampled_neg_k)
        )
        loss_tot = loss_ar
        if enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
            loss_t2 = wave128_sampled_t2_mtp_loss_jax(
                xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w["mtp_unitary"],
                (c_ids, w_sub, wp_sub, row_scale, row_detune, ro_h["gamma_coinc"]), v_valid,
            )
            mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
            loss_tot = loss_ar + mtp_w * loss_t2
    else:
        loss_tot = wave128_full_flat_homodyne_loss_jax(xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, int(rc.chunk_tokens))

    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def _apply_zero_state_indexed_sgd_jax(
    table: Any,
    hashes_and_signs: tuple[Any, Any, Any, Any],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
) -> Any:
    """In-place zero-state indexed SGD on donated `bf16[10M, 1024]` table (ZERO extra HBM state, `5` args)."""
    h_bi_all, s_bi_all, h_tri_all, s_tri_all = hashes_and_signs
    toks_per_micro = float(max(1, int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    # Scale per-token gradient & normalize step by sqrt(B_tok / 16K) so common & rare n-grams stay well-conditioned
    lr_eff = lr_sp * jnp.asarray(toks_per_micro / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
    g_flat = g_sp_all.reshape(-1, table.shape[-1]).astype(jnp.float32)

    hb = h_bi_all.reshape(-1)
    sb = s_bi_all.reshape(-1).astype(jnp.float32)
    db = jnp.clip((-lr_eff * g_flat) * sb[:, None], -WAVE128_SPARSE_STEP_CLIP, WAVE128_SPARSE_STEP_CLIP)
    db = jnp.where(ok & (hb > 0)[:, None], db, 0.0).astype(table.dtype)
    table = table.at[hb].add(db)

    ht = h_tri_all.reshape(-1)
    st = s_tri_all.reshape(-1).astype(jnp.float32)
    dt = jnp.clip((-lr_eff * g_flat) * st[:, None], -WAVE128_SPARSE_STEP_CLIP, WAVE128_SPARSE_STEP_CLIP)
    dt = jnp.where(ok & (ht > 0)[:, None], dt, 0.0).astype(table.dtype)
    return table.at[ht].add(dt)


def compute_wave128_analytical_flops_per_token(
    cfg: Wave128JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact first-principles Wave 128 FLOPs/tok (accounts for sampled vs full flat readout)."""
    w126 = cfg.base
    w124 = w126.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, d_mlp = int(w124.attn_real_dim), int(w124.mlp_real_dim)
    n_ve = min(n_l, 2 * int(b109.num_ve_banks))

    readin_fwd = 2.0 * float(b109.ve_num_phases) * float(d_ri)
    ve_fwd = float(n_ve) * 2.0 * float(b109.ve_num_phases) * float(d_attn)
    attn_proj_fwd = float(n_l) * 4.0 * 2.0 * float(d_ri) * float(d_attn)
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    attn_core_fwd = eff_ctx * 4.0 * float(d_attn)
    mlp_fwd = float(n_l) * 4.0 * float(d_ri) * float(d_mlp)

    rc = b109.readout_cfg
    if str(cfg.readout_kind) == "a2_s2":
        ro_fwd = 2.0 * float(rc.head_vocab + rc.cluster_cap) * float(d_ri)
        ro_fwd_sampled, ro_fwd_full = ro_fwd, ro_fwd
    else:
        # Microbatch N_tok = 4096 + neg_k = 4096 -> 8192 candidate rows for tau < full_vocab_tau
        m_samp = 4096 + int(cfg.sampled_neg_k)
        ro_fwd_sampled = 2.0 * float(m_samp) * float(d_ri)
        ro_fwd_full = 2.0 * float(rc.vocab_pad) * float(d_ri)
        f_samp = max(0.0, min(1.0, float(cfg.full_vocab_tau)))
        ro_fwd = f_samp * ro_fwd_sampled + (1.0 - f_samp) * ro_fwd_full

    trunk_fwd = readin_fwd + ve_fwd + attn_proj_fwd + attn_core_fwd + mlp_fwd
    tot_fb = 3.0 * (trunk_fwd + ro_fwd)
    return {
        "model_flops_per_tok": round(tot_fb, 1),
        "executed_flops_per_tok": round(tot_fb, 1),
        "trunk_fwd_flops_per_tok": round(trunk_fwd, 1),
        "readout_fwd_avg_flops_per_tok": round(ro_fwd, 1),
        "readout_fwd_sampled_flops_per_tok": round(ro_fwd_sampled, 1),
        "readout_fwd_full_flops_per_tok": round(ro_fwd_full, 1),
        "batch_tokens_ref": float(batch_tokens),
    }


def _w128_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    model_cfg: Wave128JaxModelConfig,
    opt_meta: dict[str, Any],
    step_flags: tuple[int, bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], Any, Any]:
    """Top-level pure Wave 128 hoisted-VJP + zero-state `10M x 1024` indexed SGD step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    cap_k, enable_mtp, use_sampled_ro = int(step_flags[0]), bool(step_flags[1]), bool(step_flags[2])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w = (ss, None) if ss.ndim == 0 else (ss[0], ss[1])
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave128_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave128_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, aux_state=aux_state, flags=(False, True, enable_mtp, use_sampled_ro), step_extra=(mtp_w, rkey))
        return wave128_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, aux_state=aux_state, flags=(False, False, enable_mtp, use_sampled_ro), step_extra=(mtp_w, rkey)), None

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xm, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        (lm, xcm), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (xcm, h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, g_sum), (xc_all, h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro, subkeys)
    )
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
    lr_sp = lr_mult * ps * jnp.asarray(float(model_cfg.sparse_lr), dtype=jnp.float32)
    out_table = _apply_zero_state_indexed_sgd_jax(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok) if sp_rows > 0 else sparse_table
    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_table, out_o, loss_avg, (xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16))


def make_wave128_jax_train_step(
    model_cfg: Wave128JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0, enable_mtp: bool = True, use_sampled_ro: bool = False
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 128 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    flags = (int(k_capture), bool(enable_mtp), bool(use_sampled_ro))

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], Any, Any]:
        return _w128_train_step_core((params, sparse_table, opt_state), aux_state, batch_xy, sched_args, model_cfg, opt_meta, flags)

    return _step


# ==============================================================================
# In-TPU Exact `baseline` and `carry_kv` Official 10.49M Step Builders
# ==============================================================================
def _b1poly_carry_attn_jax(
    q: Any, k_all: Any, v_all: Any, doc_q: Any, doc_k: Any, params_t: tuple[Any, Any, int, int]
) -> Any:
    """Exact `B1-poly` causal attention with KV carry `(B, H, T_q, D)` x `(B, H, T_prev+T_q, D)` (`6` args)."""
    vac_f, attn_gamma, win_l, t_prev = params_t
    dt = q.dtype
    seq_q, seq_k = int(q.shape[2]), int(k_all.shape[2])
    q_pos = t_prev + jnp.arange(seq_q, dtype=jnp.int32)[:, None]
    k_pos = jnp.arange(seq_k, dtype=jnp.int32)[None, :]
    valid = (k_pos <= q_pos) & (doc_q[:, None, :, None] == doc_k[:, None, None, :])
    if win_l > 0:
        valid = valid & ((q_pos - k_pos) < int(win_l))
    r = jnp.matmul(q, jnp.swapaxes(k_all, -1, -2), preferred_element_type=jnp.float32)
    t_v = 0.5 * r * (1.0 + r)
    s = t_v * t_v
    s2 = s * s
    w = jnp.where(valid, s2 + attn_gamma.astype(jnp.float32).reshape(1, -1, 1, 1) * (s2 * s2), 0.0)
    num = jnp.matmul(w.astype(dt), v_all, preferred_element_type=jnp.float32)
    den = jnp.maximum(jnp.sum(w, axis=-1, keepdims=True) + vac_f.reshape(1, -1, 1, 1), 1.0e-6)
    return (num / den).astype(dt)


def _w128_carry_step_core(
    xb: Any,
    yb: Any,
    carry: dict[str, Any],
    rope_off: Any,
    hoisted_w: dict[str, Any],
    sparse_table: Any,
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
) -> tuple[Any, Any, dict[str, Any]]:
    """Top-level pure Wave 128 `carry_kv` chunk forward + CE/Top-1 step (`8` args <= 8)."""
    w125 = cfg.base.base
    w124 = w125.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_c, d_ri, n_tot, n_h_skip = int(b109.d_c), 2 * int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real, d_rot = d_attn // n_h, d_attn // (2 * n_h)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(rc.vocab_size)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]
    ro_h = hoisted_w["readout"]

    bsz, seq_t = xb.shape
    doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1) + carry["doc_offset"]
    h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xb, doc_ids, sp_rows, (carry["prev_tok2"], carry["prev_doc2"]))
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
        qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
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
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), yb.reshape(-1)
    if str(cfg.readout_kind) == "a2_s2":
        nll_c, hits_c = _compute_a2s2_ce_and_top1_jax(xc_2d, y_1d, ro_h, aux_state, (row_scale, row_detune), rc)  # type: ignore[arg-type]
    else:
        nll_c, hits_c = _compute_flat_s2_ce_and_top1_jax(xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid)
    next_carry = {
        "doc_offset": doc_ids[:, -1:], "prev_tok2": xb[:, -2:], "prev_doc2": doc_ids[:, -2:],
        "k_cache": new_kc, "v_cache": new_vc, "d_cache": new_dc,
    }
    return nll_c, hits_c, next_carry


def make_wave128_tpu_eval_fns(cfg: Wave128JaxModelConfig) -> tuple[Any, Any, Any]:
    """Build compiled `(baseline_fn, carry_kv_fn, init_carry_fn)` with explicit array args (0 captured constants!)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    rc = b109.readout_cfg
    d_ri, n_tot = 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(rc.vocab_size)
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    carry_lens = [min(w, WAVE128_CARRY_KV_GLOBAL_CAP) if w > 0 else WAVE128_CARRY_KV_GLOBAL_CAP for w in win_sched]

    @jax.jit
    def _baseline_step(
        hoisted_w: dict[str, Any], sparse_table: Any, aux_state: dict[str, Any] | None, xb: Any, yb: Any
    ) -> tuple[Any, Any]:
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xb, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        xc_norm, _, ctrl = _forward_trunk_w128_jax(hoisted_w, sp_sum, xb, cfg, True)
        xc_2d, y_1d = xc_norm.reshape(-1, d_ri), yb.reshape(-1)
        ro_h = hoisted_w["readout"]
        if str(cfg.readout_kind) == "a2_s2":
            return _compute_a2s2_ce_and_top1_jax(xc_2d, y_1d, ro_h, aux_state, ctrl, rc)  # type: ignore[arg-type]
        return _compute_flat_s2_ce_and_top1_jax(xc_2d, y_1d, ro_h, ctrl, v_valid)

    def _init_carry(b_streams: int) -> dict[str, Any]:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return {
            "doc_offset": jnp.zeros((b_streams, 1), dtype=jnp.int32),
            "prev_tok2": jnp.zeros((b_streams, 2), dtype=jnp.int32),
            "prev_doc2": jnp.full((b_streams, 2), -1, dtype=jnp.int32),
            "k_cache": [jnp.zeros((b_streams, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "v_cache": [jnp.zeros((b_streams, n_h, cl, d_real), dtype=dt) for cl in carry_lens],
            "d_cache": [jnp.full((b_streams, cl), -1, dtype=jnp.int32) for cl in carry_lens],
        }

    @jax.jit
    def _carry_step(
        hoisted_w: dict[str, Any], sparse_table: Any, aux_state: dict[str, Any] | None,
        xb: Any, yb: Any, carry: dict[str, Any], rope_off: Any,
    ) -> tuple[Any, Any, dict[str, Any]]:
        return _w128_carry_step_core(xb, yb, carry, rope_off, hoisted_w, sparse_table, aux_state, cfg)

    return _baseline_step, _carry_step, _init_carry


__all__ = [
    "WAVE128_DEFAULT_SPARSE_ROWS",
    "WAVE128_SPARSE_LR_DEFAULT",
    "WAVE128_VALID_READOUT_KINDS",
    "Wave128JaxModelConfig",
    "_apply_zero_state_indexed_sgd_jax",
    "build_wave128_jax_train_state",
    "compute_wave128_analytical_flops_per_token",
    "compute_wave128_sign_hashes_jax",
    "init_wave128_aux_state",
    "init_wave128_jax_params",
    "init_wave128_sparse_table",
    "make_wave128_jax_train_step",
    "make_wave128_tpu_eval_fns",
    "partition_wave128_jax_params",
    "prepare_wave128_step_weights",
    "retract_wave126_real_stiefel_ema",
    "unwrap_w128_to_w109_cfg",
    "wave128_forward_loss_from_sp_sum",
]
