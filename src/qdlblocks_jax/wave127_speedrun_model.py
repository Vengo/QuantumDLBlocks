r"""Wave 127 Sub-`0.23 EF` Pure-Quantum Speedrun Model (`EXPERIMENT_PLAN_146.md`).

When to Use This Building Block:
- Attack the **`< 3.280` Official `10.49M` Val CE under `<= 0.23 EF`** (`< 39s` on `8xH100`) speedrun ceiling:
  1. **Compact `B1-poly` Dense Trunk (`~0.50–0.58 GFLOPs/tok`)**: `8L x d_real = 1024` (`d_c = 512`),
     `H = 4 x 128r` (`1024 -> 512 -> 1024` bottleneck, `BQ=256, BK=512`), `3072r` `qt3_mlp` INT8 MLP,
     direct real `8xVE` (`512 x 128`), static cooldown MTP skip (`tau >= 0.35`), `A2+S2` readout, and
     configurable real `Compact-WY` (`c_sz = 128`, `d_wy_h = 64` locked) vs `wy_kind = "none"`.
  2. **High-Row Narrow-Dim Indexed-Sparse N-Grams (`8M x 32` Bigram + `8M x 32` Trigram, `<BOS>`-isolated)**:
     - Stored in a dedicated `sparse_state` (`bf16[8_388_608, 32]` x 2 = `1.07 GB` total HBM) OUTSIDE dense
       `jax.value_and_grad` / AdamW so JAX NEVER allocates `536M`-element dense gradients or `m, v` moments.
     - Differentiates ONLY the active gathered `(mb, T, 32)` slices (`~256 KB`) and applies in-place indexed
       scatter updates (`table.at[h].add(...)` with smooth rational RMS-normalized step + active-row decay,
       keeping `5_opt < 10%` of step time).
     - Projects `64 -> 1024` both at `x0` (`sparse_in_proj`, real Stiefel) AND via a zero-init causal skip
       (`sparse_out_proj`, `real_muon`) straight into pre-readout `x_final` for 1-hop rare n-gram gradients.

Why It Was Built & Provenance (`Wave 127` / `EXPERIMENT_PLAN_146.md` / Rule 4 & Rule 6):
- Composes frozen Wave 103–126 primitives cleanly with zero edits to any legacy wave file (`0` forbidden ops,
  Gate G4 PASS).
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
    _np_to_param,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _np_polar_real, _resolve_layer_remat_count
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
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    WAVE123_BIGRAM_HASH_P1,
    WAVE123_BIGRAM_HASH_P2,
    _readin_w123_forward_jax,
)
from qdlblocks_jax.wave124_real_attn_b2 import WAVE124_REAL_WY_BETA_MAX
from qdlblocks_jax.wave125_b1poly_flagship import (
    WAVE125_REAL_WY_HEAD_DIM_LOCKED,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    real_contractive_compact_wy_chunked_jax,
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

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_146.md Section 3
# ==============================================================================
WAVE127_DEFAULT_SPARSE_BI_ROWS: int = 8_388_608
WAVE127_DEFAULT_SPARSE_TRI_ROWS: int = 8_388_608
WAVE127_DEFAULT_SPARSE_DIM: int = 32
WAVE127_DEFAULT_WY_CHUNK_SIZE: int = 128
WAVE127_VALID_WY_CHUNK_SIZES: tuple[int, ...] = (16, 32, 64, 128)
WAVE127_SPARSE_IN_LAMBDA_INIT: float = 0.15
WAVE127_SPARSE_OUT_LAMBDA_INIT: float = 1.0
WAVE127_SPARSE_TABLE_INIT_STD: float = 0.02
WAVE127_SPARSE_LR_DEFAULT: float = 0.05
WAVE127_SPARSE_WD_DEFAULT: float = 1.0e-4
WAVE127_SPARSE_STEP_CLIP: float = 0.25
WAVE127_SPARSE_RMS_EPS: float = 1.0e-8


@dataclass(frozen=True)
class Wave127JaxModelConfig:
    """Wave 127 Sub-`0.23 EF` speedrun config composing `Wave126JaxModelConfig` (`6` fields <= 8)."""

    base: Wave126JaxModelConfig = Wave126JaxModelConfig()
    sparse_bi_rows: int = WAVE127_DEFAULT_SPARSE_BI_ROWS
    sparse_tri_rows: int = WAVE127_DEFAULT_SPARSE_TRI_ROWS
    sparse_dim: int = WAVE127_DEFAULT_SPARSE_DIM
    wy_chunk_size_w127: int = WAVE127_DEFAULT_WY_CHUNK_SIZE
    sparse_lr: float = WAVE127_SPARSE_LR_DEFAULT

    def __post_init__(self) -> None:
        if int(self.wy_chunk_size_w127) not in WAVE127_VALID_WY_CHUNK_SIZES:
            raise ValueError(f"wy_chunk_size_w127={self.wy_chunk_size_w127} must be in {WAVE127_VALID_WY_CHUNK_SIZES}")
        if int(self.sparse_bi_rows) < 0 or int(self.sparse_tri_rows) < 0:
            raise ValueError("sparse_bi_rows and sparse_tri_rows must be >= 0")
        if (int(self.sparse_bi_rows) > 0 or int(self.sparse_tri_rows) > 0) and int(self.sparse_dim) <= 0:
            raise ValueError("sparse_dim must be > 0 when sparse tables are enabled")


def unwrap_w127_to_w109_cfg(cfg: Wave127JaxModelConfig) -> Any:
    """Unwrap `Wave127JaxModelConfig` cleanly to its inner `Wave109JaxModelConfig`."""
    return cfg.base.base.base.base.base.base.base.base


def init_wave127_aux_state(cfg: Wave127JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 127 `A2+S2` `aux_state` via Wave 126."""
    return init_wave126_aux_state(cfg.base)


def init_wave127_sparse_tables(cfg: Wave127JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize `bf16` indexed-sparse `8M x 32` tables + compact `fp32/i32` 1D per-row Adagrad state."""
    s_dim = int(cfg.sparse_dim)
    bi_r, tri_r = max(1, int(cfg.sparse_bi_rows)), max(1, int(cfg.sparse_tri_rows))
    if HAS_JAX:
        k1, k2 = jax.random.split(jax.random.PRNGKey(int(seed) + 1270))
        bi = (jax.random.normal(k1, (bi_r, s_dim), dtype=jnp.bfloat16) * jnp.bfloat16(WAVE127_SPARSE_TABLE_INIT_STD)).at[0].set(0.0)
        tri = (jax.random.normal(k2, (tri_r, s_dim), dtype=jnp.bfloat16) * jnp.bfloat16(WAVE127_SPARSE_TABLE_INIT_STD)).at[0].set(0.0)
        return {
            "bi_table": bi, "tri_table": tri,
            "bi_v": jnp.zeros((bi_r,), dtype=jnp.float32), "tri_v": jnp.zeros((tri_r,), dtype=jnp.float32),
            "bi_cnt": jnp.zeros((bi_r,), dtype=jnp.int32), "tri_cnt": jnp.zeros((tri_r,), dtype=jnp.int32),
        }
    rng = np.random.default_rng(int(seed) + 1270)
    bi_np = (rng.standard_normal((bi_r, s_dim)).astype(np.float32) * WAVE127_SPARSE_TABLE_INIT_STD)
    tri_np = (rng.standard_normal((tri_r, s_dim)).astype(np.float32) * WAVE127_SPARSE_TABLE_INIT_STD)
    bi_np[0], tri_np[0] = 0.0, 0.0
    return {
        "bi_table": _np_to_param(bi_np, True), "tri_table": _np_to_param(tri_np, True),
        "bi_v": np.zeros((bi_r,), dtype=np.float32), "tri_v": np.zeros((tri_r,), dtype=np.float32),
        "bi_cnt": np.zeros((bi_r,), dtype=np.int32), "tri_cnt": np.zeros((tri_r,), dtype=np.int32),
    }


def init_wave127_jax_params(cfg: Wave127JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 127 dense parameter pytree + `sparse_in_proj` (`x0`) & zero-init `sparse_out_proj` (`x_final`)."""
    params = init_wave126_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 127)
    b109 = unwrap_w127_to_w109_cfg(cfg)
    d_ri, bf16 = 2 * int(b109.d_c), bool(b109.bfloat16_weights)
    in_dim = (int(cfg.sparse_dim) if int(cfg.sparse_bi_rows) > 0 else 0) + (int(cfg.sparse_dim) if int(cfg.sparse_tri_rows) > 0 else 0)
    if in_dim > 0:
        u_in = _np_polar_real(d_ri, in_dim, rng)
        params["sparse_proj"] = {
            "in_proj_real": _np_to_param(u_in, bf16),
            "in_lambda": _np_to_param(np.array(WAVE127_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
            "out_proj_real": _np_to_param(np.zeros((d_ri, in_dim), dtype=np.float32), bf16),
            "out_lambda": _np_to_param(np.array(WAVE127_SPARSE_OUT_LAMBDA_INIT, dtype=np.float32), False),
        }
    return params


def partition_wave127_jax_params(params: dict[str, Any], cfg: Wave127JaxModelConfig) -> dict[str, str]:
    """Route `sparse_proj.in_proj_real` -> `real_unitary`, `out_proj_real` -> `real_muon`, lambdas -> `scalar`."""
    buckets = partition_wave126_jax_params(params, cfg.base)
    flat = _flatten_params(params)
    for p in flat:
        low = p.lower()
        if low.endswith("sparse_proj.in_proj_real"):
            buckets[p] = "real_unitary"
        elif low.endswith("sparse_proj.out_proj_real"):
            buckets[p] = "real_muon"
        elif low.endswith(("sparse_proj.in_lambda", "sparse_proj.out_lambda")):
            buckets[p] = "scalar"
    return buckets


def build_wave127_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave127JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 127 dense optimizer state (ZERO sparse-table AdamW state!)."""
    opt_state, opt_meta = build_wave126_jax_train_state(params, model_cfg.base, opt_cfg)
    new_buckets = partition_wave127_jax_params(params, model_cfg)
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


def prepare_wave127_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave127JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 127 dense step weights including `sparse_proj`."""
    hoisted = prepare_wave126_step_weights(params, aux_state, cfg.base, eval_mode=eval_mode)
    b109 = unwrap_w127_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    if "sparse_proj" in params:
        sp = params["sparse_proj"]
        hoisted["sparse_proj"] = {
            "in_proj_real": sp["in_proj_real"].astype(work_dt),
            "in_lambda": sp["in_lambda"],
            "out_proj_real": sp["out_proj_real"].astype(work_dt),
            "out_lambda": sp["out_lambda"],
        }
    return hoisted


def compute_wave127_ngram_hashes_jax(
    idx: Any, doc_ids: Any, bi_rows: int, tri_rows: int
) -> tuple[Any, Any, Any, Any]:
    """Compute `<BOS>`-isolated bigram & trigram hash indices + validity masks (`4` args <= 8)."""
    idx_i32 = idx.astype(jnp.int32)
    bsz, seq_t = idx_i32.shape
    t_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
    same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
    mod_bi = max(1, int(bi_rows) - 1)
    raw_bi = jnp.bitwise_xor(t_m1 * WAVE123_BIGRAM_HASH_P1, idx_i32 * WAVE123_BIGRAM_HASH_P2)
    h_bi = jnp.where(same_1, jnp.remainder(jnp.abs(raw_bi), mod_bi) + 1, 0)

    if seq_t < 3:
        same_2 = jnp.zeros((bsz, seq_t), dtype=jnp.bool_)
        h_tri = jnp.zeros((bsz, seq_t), dtype=jnp.int32)
    else:
        t_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1)
        same_2 = same_1 & jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1)
        mod_tri = max(1, int(tri_rows) - 1)
        raw_tri = jnp.bitwise_xor(
            jnp.bitwise_xor(t_m2 * WAVE126_TRIGRAM_HASH_P1, t_m1 * WAVE126_TRIGRAM_HASH_P2),
            idx_i32 * WAVE126_TRIGRAM_HASH_P3,
        )
        h_tri = jnp.where(same_2, jnp.remainder(jnp.abs(raw_tri), mod_tri) + 1, 0)
    return h_bi, same_1, h_tri, same_2


def _block_forward_w127(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave127JaxModelConfig,
    layer_cfg: tuple[int, float, str],
) -> Any:
    """Single Wave 127 block: `B1-poly` (`BQ=256, BK=512`) + direct real VE + optional real WY (`c_sz=128`) + `qt3_mlp` (`6` args)."""
    w126 = cfg.base
    w125 = w126.base
    w124 = w125.base
    b109 = w124.base.base.base.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt = int(layer_cfg[0]), float(layer_cfg[1]), str(layer_cfg[2])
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

    if ve_l is not None and "ve_gate" in blk_w:
        ve_b = ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real) if bool(w126.real_ve_direct) else _jmm(ve_l, blk_w["ve_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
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

    if "compact_wy_real" in blk_w:
        wy = blk_w["compact_wy_real"]
        d_wy_h = min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) if (d_ri % min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) == 0) else math.gcd(d_ri, WAVE125_REAL_WY_HEAD_DIM_LOCKED)
        h_wy = d_ri // d_wy_h
        x_in = _complex_rms_norm_jax(x)
        v_r = _real_unit_norm_jax(_jmm(x_in, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, h_wy, d_wy_h))
        g_raw = _jmm(x_in.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(float(d_ri)))
        th = wy["theta_wy"].astype(jnp.float32)
        beta_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        y_wy = real_contractive_compact_wy_chunked_jax(
            jnp.swapaxes(x.reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(v_r, 1, 2), beta_wy, doc_ids, int(cfg.wy_chunk_size_w127)
        )
        x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)

    mlp_w = blk_w["mlp"]
    z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mlp_w["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * linear_qt_dispatch_jax(y_r, mlp_w["w_down_real"], mlp_qt)


def wave127_forward_loss_from_gathered(
    hoisted_w: dict[str, Any],
    gathered_sparse: tuple[Any, Any],
    batch_xy: tuple[Any, Any],
    cfg: Wave127JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    flags: tuple[bool, bool, bool] = (False, False, True),
    mtp_weight_override: Any | None = None,
) -> Any:
    """Forward CE loss taking ONLY active gathered sparse slices `(e_bi, e_tri)` (`7` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 127 A2+S2 requires aux_state.")
    e_bi, e_tri = gathered_sparse
    tokens, targets = batch_xy
    eval_mode, return_aux, enable_mtp = bool(flags[0]), bool(flags[1]), bool(flags[2])
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)

    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0.dtype
    sp_cat = None
    if "sparse_proj" in hoisted_w:
        parts = []
        if int(cfg.sparse_bi_rows) > 0:
            parts.append(e_bi.astype(dt))
        if int(cfg.sparse_tri_rows) > 0:
            parts.append(e_tri.astype(dt))
        sp_cat = jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        sp_w = hoisted_w["sparse_proj"]
        x0 = _complex_rms_norm_jax(x0 + sp_w["in_lambda"].astype(dt) * _jmm(sp_cat, sp_w["in_proj_real"].T).astype(dt))

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, bool(w126.real_ve_direct)) for i in range(len(hoisted_w["ve_banks"]))]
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
            return _block_forward_w127(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

        x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)

    if sp_cat is not None:
        sp_w = hoisted_w["sparse_proj"]
        x = x + sp_w["out_lambda"].astype(dt) * _jmm(sp_cat, sp_w["out_proj_real"].T).astype(dt)

    h_ri = _complex_rms_norm_jax(x)
    rc = b109.readout_cfg
    d_ri = int(rc.d_model_ri)
    exact_r = dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    loss_ar = wave108_fused_a2s2_loss_jax(xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32), ro_h, aux_state, (row_scale, row_detune), rc.to_w106_ro_cfg())
    loss_tot = loss_ar
    if (not eval_mode) and enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_weight_override is None else jnp.asarray(mtp_weight_override, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def _apply_indexed_sparse_update_jax(
    table: Any, row_v: Any, row_cnt: Any, h_all: Any, g_all: Any, lr_eff: Any, ok: Any
) -> tuple[Any, Any, Any]:
    """In-place indexed per-row Adagrad touching ONLY active `<= B_tok` rows (`7` args <= 8, 0 forbidden ops).

    Uses persistent 1D `row_cnt` (`int32[R]`) to recover the exact in-batch occurrence count `c_batch` for every
    active hash without sorting or scanning `8M` rows, preventing duplicate-hash step blowup on common n-grams.
    """
    toks_per_micro = float(max(1, int(g_all.shape[1]) * int(g_all.shape[2])))
    h_flat = h_all.reshape(-1)
    g_tok = g_all.reshape(-1, table.shape[-1]).astype(jnp.float32) * toks_per_micro
    active_1d = (h_flat > 0).astype(jnp.float32)
    active_i32 = jnp.where(ok, (h_flat > 0).astype(jnp.int32), 0)

    c_old = row_cnt[h_flat]
    row_cnt_new = row_cnt.at[h_flat].add(active_i32)
    c_batch = jnp.maximum(1.0, (row_cnt_new[h_flat] - c_old).astype(jnp.float32))
    inv_c = 1.0 / c_batch

    g_sq = jnp.mean(g_tok * g_tok, axis=-1) * active_1d * inv_c
    row_v_new = row_v.at[h_flat].add(jnp.where(ok, g_sq, 0.0))
    inv_rms = _rsqrt_jax(row_v_new[h_flat] + WAVE127_SPARSE_RMS_EPS, False)

    cur_vals = table[h_flat].astype(jnp.float32)
    raw_step = -lr_eff * g_tok * (inv_c * inv_rms)[:, None] - (WAVE127_SPARSE_WD_DEFAULT * lr_eff * inv_c)[:, None] * cur_vals
    delta = jnp.clip(raw_step, -WAVE127_SPARSE_STEP_CLIP, WAVE127_SPARSE_STEP_CLIP) * active_1d[:, None]
    delta = jnp.where(ok, delta, 0.0)
    return table.at[h_flat].add(delta.astype(table.dtype)), row_v_new, row_cnt_new


def compute_wave127_analytical_flops_per_token(
    cfg: Wave127JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact first-principles Wave 127 FLOPs/token (separating WY `real_damped` vs `none` cleanly)."""
    w126 = cfg.base
    w124 = w126.base.base
    b109 = w124.base.base.base.base.base
    d_c, d_ri, n_l = int(b109.d_c), 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, d_mlp = int(w124.attn_real_dim), int(w124.mlp_real_dim)
    n_ve = min(n_l, 2 * int(b109.num_ve_banks))
    in_dim = (int(cfg.sparse_dim) if int(cfg.sparse_bi_rows) > 0 else 0) + (int(cfg.sparse_dim) if int(cfg.sparse_tri_rows) > 0 else 0)

    readin_fwd = 2.0 * float(b109.ve_num_phases) * float(d_ri) + 4.0 * float(d_ri) * float(in_dim)
    ve_fwd = float(n_ve) * 2.0 * float(b109.ve_num_phases) * float(d_attn if bool(w126.real_ve_direct) else d_ri)
    if not bool(w126.real_ve_direct):
        ve_fwd += float(n_ve) * 2.0 * float(d_ri) * float(d_attn)
    attn_proj_fwd = float(n_l) * 4.0 * 2.0 * float(d_ri) * float(d_attn)
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    # B1-poly single real Q@K^T + P@V: 4 * d_attn FLOPs per (q, k) pair
    attn_core_fwd = eff_ctx * 4.0 * float(d_attn)
    mlp_fwd = float(n_l) * 4.0 * float(d_ri) * float(d_mlp)
    wy_fwd = 0.0
    if str(w124.wy_kind) == "real_damped":
        c_sz = int(cfg.wy_chunk_size_w127)
        d_wy_h = min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri)
        wy_proj_fwd = float(n_l) * 2.0 * float(d_ri) * float(d_ri)
        # Intra-chunk Gram + T-mat + WY application + associative scan Q_blk matmuls
        wy_scan_fwd = float(n_l) * float(d_ri) * (8.0 * float(c_sz) + 6.0 * float(d_wy_h))
        wy_fwd = wy_proj_fwd + wy_scan_fwd
    rc = b109.readout_cfg
    readout_fwd = 2.0 * float(rc.head_vocab + rc.cluster_cap) * float(d_ri)
    tot_fwd = readin_fwd + ve_fwd + attn_proj_fwd + attn_core_fwd + mlp_fwd + wy_fwd + readout_fwd
    tot_fb = 3.0 * tot_fwd
    return {
        "model_flops_per_tok": round(tot_fb, 1),
        "executed_flops_per_tok": round(tot_fb, 1),
        "attn_proj_fwd_flops_per_tok": round(attn_proj_fwd, 1),
        "attn_core_fwd_flops_per_tok": round(attn_core_fwd, 1),
        "mlp_fwd_flops_per_tok": round(mlp_fwd, 1),
        "wy_fwd_flops_per_tok": round(wy_fwd, 1),
        "readout_fwd_flops_per_tok": round(readout_fwd, 1),
        "batch_tokens_ref": float(batch_tokens),
    }


def _w127_train_step_core(
    state_in: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave127JaxModelConfig,
    opt_meta: dict[str, Any],
    step_flags: tuple[int, bool],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 127 dense-hoisted + indexed-sparse training step (`7` args <= 8)."""
    params, sparse_state, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    cap_k, enable_mtp = int(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w = (ss, None) if ss.ndim == 0 else (ss[0], ss[1])
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)
    bos_id = int(unwrap_w127_to_w109_cfg(model_cfg).bos_token_id)
    bi_r, tri_r = int(model_cfg.sparse_bi_rows), int(model_cfg.sparse_tri_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave127_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], e_bi: Any, e_tri: Any, xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave127_forward_loss_from_gathered(hw, (e_bi, e_tri), (xm, ym), model_cfg, aux_state=aux_state, flags=(False, True, enable_mtp), mtp_weight_override=mtp_w)
        return wave127_forward_loss_from_gathered(hw, (e_bi, e_tri), (xm, ym), model_cfg, aux_state=aux_state, flags=(False, False, enable_mtp), mtp_weight_override=mtp_w), None

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1, 2), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        h_bi, m_bi, h_tri, m_tri = compute_wave127_ngram_hashes_jax(xm, doc_ids, bi_r, tri_r)
        e_bi = sparse_state["bi_table"][h_bi] * m_bi[..., None].astype(sparse_state["bi_table"].dtype)
        e_tri = sparse_state["tri_table"][h_tri] * m_tri[..., None].astype(sparse_state["tri_table"].dtype)
        (lm, xcm), (gm, g_bi, g_tri) = vg_fn(hoisted_w, e_bi, e_tri, xm, ym)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (xcm, h_bi, g_bi, h_tri, g_tri)

    (loss_sum, g_sum), (xc_all, h_bi_all, g_bi_all, h_tri_all, g_tri_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro)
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
    if bi_r > 0:
        bi_t, bi_v, bi_c = _apply_indexed_sparse_update_jax(
            sparse_state["bi_table"], sparse_state["bi_v"], sparse_state["bi_cnt"], h_bi_all, g_bi_all, lr_sp, ok
        )
    else:
        bi_t, bi_v, bi_c = sparse_state["bi_table"], sparse_state["bi_v"], sparse_state["bi_cnt"]
    if tri_r > 0:
        tri_t, tri_v, tri_c = _apply_indexed_sparse_update_jax(
            sparse_state["tri_table"], sparse_state["tri_v"], sparse_state["tri_cnt"], h_tri_all, g_tri_all, lr_sp, ok
        )
    else:
        tri_t, tri_v, tri_c = sparse_state["tri_table"], sparse_state["tri_v"], sparse_state["tri_cnt"]
    out_sparse = {"bi_table": bi_t, "tri_table": tri_t, "bi_v": bi_v, "tri_v": tri_v, "bi_cnt": bi_c, "tri_cnt": tri_c}
    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_sparse, out_o, loss_avg, (xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16))


def make_wave127_jax_train_step(
    model_cfg: Wave127JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0, enable_mtp: bool = True
) -> Any:
    """Compile a donated-buffer `jax.jit` Wave 127 training step donating `(params, sparse_state, opt_state)` (`4` args)."""
    cap_k, use_mtp = int(k_capture), bool(enable_mtp)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_state: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, Any]:
        return _w127_train_step_core(
            (params, sparse_state, opt_state), aux_state, batch_xy,
            sched_args, model_cfg, opt_meta, (cap_k, use_mtp),
        )

    return _step


def retract_wave127_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Retract Wave 126 real Stiefel leaves PLUS `sparse_proj.in_proj_real` onto exact Stiefel manifold."""
    out = retract_wave126_real_stiefel_ema(params)
    if "sparse_proj" in out and "in_proj_real" in out["sparse_proj"]:
        arr = np.asarray(jax.device_get(out["sparse_proj"]["in_proj_real"]) if HAS_JAX else out["sparse_proj"]["in_proj_real"], dtype=np.float32)
        u, _, vh = np.linalg.svd(arr, full_matrices=False)
        q = (u @ vh).astype(np.float32)
        dt_orig = out["sparse_proj"]["in_proj_real"].dtype
        sp_new = dict(out["sparse_proj"])
        sp_new["in_proj_real"] = jnp.asarray(q, dtype=dt_orig) if HAS_JAX else q.astype(dt_orig)
        out = {**out, "sparse_proj": sp_new}
    return out


def save_wave127_checkpoint_as_torch_pt(
    params: dict[str, Any],
    sparse_state: dict[str, Any],
    cfg: Wave127JaxModelConfig,
    path: Path | str,
    aux_state: dict[str, Any] | None = None,
) -> Path:
    """Atomically save Wave 127 checkpoint as `.pt` (dense Stiefel retracted + `bf16` sparse tables, `5` args)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    p_ret = retract_wave127_real_stiefel_ema({k: v for k, v in params.items() if k != "mtp_unitary"})
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(p_ret).items()}
    if int(cfg.sparse_bi_rows) > 0:
        sd["sparse_tables.bi_table"] = _leaf_to_torch_tensor(sparse_state["bi_table"]).to(torch.bfloat16)
    if int(cfg.sparse_tri_rows) > 0:
        sd["sparse_tables.tri_table"] = _leaf_to_torch_tensor(sparse_state["tri_table"]).to(torch.bfloat16)
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    b109 = unwrap_w127_to_w109_cfg(cfg)
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(b109.d_c)
    cfg_dict["num_heads"] = int(cfg.base.base.base.attn_complex_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"arch": "wave127_speedrun_quantum_gpt", "cfg": cfg_dict, "state_dict": sd}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "WAVE127_DEFAULT_SPARSE_BI_ROWS",
    "WAVE127_DEFAULT_SPARSE_DIM",
    "WAVE127_DEFAULT_SPARSE_TRI_ROWS",
    "WAVE127_DEFAULT_WY_CHUNK_SIZE",
    "WAVE127_SPARSE_LR_DEFAULT",
    "WAVE127_VALID_WY_CHUNK_SIZES",
    "Wave127JaxModelConfig",
    "build_wave127_jax_train_state",
    "compute_wave127_analytical_flops_per_token",
    "compute_wave127_ngram_hashes_jax",
    "init_wave127_aux_state",
    "init_wave127_jax_params",
    "init_wave127_sparse_tables",
    "make_wave127_jax_train_step",
    "partition_wave127_jax_params",
    "prepare_wave127_step_weights",
    "retract_wave127_real_stiefel_ema",
    "save_wave127_checkpoint_as_torch_pt",
    "unwrap_w127_to_w109_cfg",
    "wave127_forward_loss_from_gathered",
]
