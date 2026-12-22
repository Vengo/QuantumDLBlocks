r"""Wave 137 Primitives: Gate-G4 `E=8 Top-2 (512r)` MoE (`ragged_dot` & `static_einsum`) & Engram-L2 4-Order Split Sparse.

When to Use This Building Block:
- **Gate-G4 `E=8, Top-2 (512r)` Sparse MoE MLP (`Arm L1`)**:
  - Upgrades `W136 K1`'s dense `1536r` MLP to `E = 8` `QuadKerr` experts of `512r`, `Top-2` active (`1024r` active =
    `-37.45 MF/tok` net -> `~1,139M` tok @ `0.2250` EF, `2.67×` total MLP capacity `4096r` vs `1536r`).
  - Supports BOTH `jax.lax.ragged_dot` (zero token drops, exact eval/`carry_kv`) AND static capacity-buffered
    Token-Choice `einsum` (`C = 1.25 * 2 * N / 8 = 1280` at `N=4096`, zero `argsort`/`bincount`, `256`-aligned MXU tiles)
    so pre-flight benchmarks both and picks the faster kernel on `v6e-1`.
- **Engram-Style `L2` Context-Gated 4-Order Split Sparse (`Arm L3`)**:
  - Splits the exact same `20.43 GB` HBM (`0` extra dense FLOPs, `100%` TPU `128`-lane aligned -> `0%` `T(8,128)` padding!)
    into `4` disjoint `13.3M` tables (`bi=256, tri=128` at `x0` -> `[0..383]`; `4g=128, skip=256` at `L2` -> `[384..767]`),
    with `bigram` + `trigram` gated on `x0_base` and `4-gram` + `skip-bigram` gated on contextualized `h_L2` after layer `1`.

Why It Was Built & Provenance (`Wave 137` / `EXPERIMENT_PLAN_156.md` / Rules 1–9):
- Composes frozen Wave 103–136 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
    WAVE103_UNIFORM_SQRT3,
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
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf, _apply_w109_riemannian_muon_updates
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    WAVE123_BIGRAM_HASH_P1,
    WAVE123_BIGRAM_HASH_P2,
    _polar_retract_real_np,
    _readin_w123_forward_jax,
)
from qdlblocks_jax.wave125_b1poly_flagship import (
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import Wave125B1PolyAttnConfig, wave125_pallas_b1poly_flash_attention
from qdlblocks_jax.wave126_fast_sparse_model import (
    WAVE126_TRIGRAM_HASH_P1,
    WAVE126_TRIGRAM_HASH_P2,
    WAVE126_TRIGRAM_HASH_P3,
    _ve_w126_forward_jax,
)
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SIGN_BI_P1,
    WAVE128_SIGN_BI_P2,
    WAVE128_SIGN_TRI_P1,
    WAVE128_SIGN_TRI_P2,
    WAVE128_SIGN_TRI_P3,
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    init_wave128_sparse_table,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec, probe_wave129_sparse_table_rms
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_sparse_sgd_with_wd_jax,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_DIM,
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    build_gf2_walsh128_codebook_np,
    prepare_wave133_step_weights,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    WAVE134_COPY_SHIFTS_4H,
    WAVE134_DEFAULT_MTP_SKIP_TAU,
    WAVE134_DEFAULT_SPARSE_MIN_MULT,
    Wave134VariantSpec,
    _to_w131_spec_for_w134,
    build_wave134_jax_train_state,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
    compute_wave134_per_component_flops_per_token,
    init_wave134_jax_params,
)
from qdlblocks_jax.wave135_sssl_split_gqa import (
    WAVE135_J1_FULL_VOCAB_TAU,
    _apply_one_table_sgd_wd_jax,
    apply_wave135_split_sparse_sgd_jax,
    is_wave135_local_gqa_layer,
)
from qdlblocks_jax.wave136_moe_and_sparse import (
    WAVE136_MOE_ROUTER_EPS,
    WAVE136_MOE_STIEFEL_SCALE,
    WAVE136_SPARSE_GATE_LO,
    WAVE136_SPARSE_GATE_SPAN,
    WAVE136_SPARSE_IN_LAMBDA_INIT,
    WAVE136_VALID_GQA_KV_HEADS,
    compute_wave136_uncapped_sparse_gate_jax,
    partition_wave136_jax_params,
    retract_wave136_real_stiefel_ema,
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
WAVE137_MOE_NUM_EXPERTS: int = 8
WAVE137_MOE_TOP_K: int = 2
WAVE137_MOE_EXPERT_DIM: int = 512
WAVE137_MOE_CAP_FACTOR: float = 1.25
WAVE137_MOE_LB_COEFF: float = 0.01
WAVE137_VALID_MOE_DISPATCH: tuple[str, ...] = ("ragged_dot", "static_einsum")
WAVE137_VALID_SPARSE_MODES: tuple[str, ...] = ("unified", "split2_x0", "engram4_x0_l2")
WAVE137_ENGRAM_INJECT_AFTER_LAYER: int = 1  # post-2nd-layer (L0, L1) contextualized residual -> into L2
WAVE137_ENGRAM4_DIMS_768: tuple[int, int, int, int] = (256, 128, 128, 256)  # 128-lane TPU-aligned (0% padding, 20.43 GB iso-HBM)

# Overflow-free int32 hash & sign primes (50304 * 40507 = 2.038e9 < 2^31 - 1)
WAVE137_4G_HASH_P1: int = 34843
WAVE137_4G_HASH_P2: int = 22777
WAVE137_4G_HASH_P3: int = 39133
WAVE137_4G_HASH_P4: int = 17389
WAVE137_4G_SIGN_P1: int = 25409
WAVE137_4G_SIGN_P2: int = 31957
WAVE137_4G_SIGN_P3: int = 14741
WAVE137_4G_SIGN_P4: int = 40507
WAVE137_SKIP_HASH_P1: int = 38219
WAVE137_SKIP_HASH_P2: int = 24593
WAVE137_SKIP_SIGN_P1: int = 28901
WAVE137_SKIP_SIGN_P2: int = 18457


@dataclass(frozen=True)
class Wave137VariantSpec:
    """Immutable Wave 137 spec (`8` fields <= 8, Rule 2 & Rule 3)."""

    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU
    sparse_mode: str = "split2_x0"
    local_gqa_kv_heads: int = 2
    enable_moe: bool = False
    moe_num_experts: int = WAVE137_MOE_NUM_EXPERTS
    moe_dispatch: str = "ragged_dot"
    moe_lb_coeff: float = WAVE137_MOE_LB_COEFF
    engram_after_layer: int = WAVE137_ENGRAM_INJECT_AFTER_LAYER

    def __post_init__(self) -> None:
        if str(self.sparse_mode) not in WAVE137_VALID_SPARSE_MODES:
            raise ValueError(f"Unsupported sparse_mode={self.sparse_mode!r}; expected {WAVE137_VALID_SPARSE_MODES}")
        if int(self.local_gqa_kv_heads) not in WAVE136_VALID_GQA_KV_HEADS:
            raise ValueError(f"Unsupported local_gqa_kv_heads={self.local_gqa_kv_heads}")
        if str(self.moe_dispatch) not in WAVE137_VALID_MOE_DISPATCH:
            raise ValueError(f"Unsupported moe_dispatch={self.moe_dispatch!r}; expected {WAVE137_VALID_MOE_DISPATCH}")
        if int(self.moe_num_experts) < WAVE137_MOE_TOP_K:
            raise ValueError("moe_num_experts must be >= 2")

    def to_w134_spec(self) -> Wave134VariantSpec:
        return Wave134VariantSpec(
            copy_shifts=WAVE134_COPY_SHIFTS_4H,
            enable_walsh_head=True,
            enable_walsh_purity=True,
            d_copy=WAVE131_COPY_DIM,
            full_vocab_tau=float(self.full_vocab_tau),
            sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
            mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
        )

    @property
    def copy_shifts(self) -> tuple[int, ...]:
        return WAVE134_COPY_SHIFTS_4H

    @property
    def cplm_num_heads(self) -> int:
        return len(WAVE134_COPY_SHIFTS_4H)

    @property
    def d_copy(self) -> int:
        return WAVE131_COPY_DIM


# ==============================================================================
# 1. 4-Order Disjoint Sparse Tables (Bigram, Trigram, 4-Gram, Skip-Bigram)
# ==============================================================================
def resolve_wave137_engram4_dims(d_ri: int) -> tuple[int, int, int, int]:
    """Return TPU `128`-aligned 4-order widths `(256, 128, 128, 256)` at `d_ri=768` (equal quarters for small tests)."""
    if int(d_ri) == 768:
        return WAVE137_ENGRAM4_DIMS_768
    q = int(d_ri) // 4
    return (q, q, q, int(d_ri) - 3 * q)


def init_wave137_sparse_table(cfg: Wave128JaxModelConfig, var_spec: Wave137VariantSpec) -> Any:
    """Allocate `20.43 GB` iso-HBM sparse table: unified `(R, 768)`, split2 `2×(R, 384)`, or engram4 `128`-aligned."""
    mode = str(var_spec.sparse_mode)
    if mode == "unified":
        return init_wave128_sparse_table(cfg)
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    rows = max(1, int(cfg.sparse_rows))
    dims = resolve_wave137_engram4_dims(d_ri) if mode == "engram4_x0_l2" else (d_ri // 2, d_ri - d_ri // 2)
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return tuple(jnp.zeros((rows, int(w)), dtype=dt) for w in dims)
    return tuple(np.zeros((rows, int(w)), dtype=np.float32) for w in dims)


def compute_wave137_4order_sign_hashes_jax(
    idx: Any,
    doc_ids: Any,
    sparse_rows: int,
    prev_carry3: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Compute `<BOS>`-isolated `(bi, tri, 4g, skip-bi)` hashes & decorrelated `+-1` signs (`4` args)."""
    idx_i32 = idx.astype(jnp.int32)
    bsz, seq_t = idx_i32.shape
    if prev_carry3 is not None:
        p_tok3, p_doc3 = prev_carry3
        ext_tok = jnp.concatenate((p_tok3.astype(jnp.int32), idx_i32), axis=1)
        ext_doc = jnp.concatenate((p_doc3.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        t_m3, t_m2, t_m1 = ext_tok[:, :-3], ext_tok[:, 1:-2], ext_tok[:, 2:-1]
        same_1 = ext_doc[:, 3:] == ext_doc[:, 2:-1]
        same_2 = same_1 & (ext_doc[:, 3:] == ext_doc[:, 1:-2])
        same_3 = same_2 & (ext_doc[:, 3:] == ext_doc[:, :-3])
    else:
        t_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
        same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
        t_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros_like(idx_i32)
        same_2 = same_1 & (jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros((bsz, seq_t), dtype=jnp.bool_))
        t_m3 = jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.int32), idx_i32[:, :-3]), axis=1) if seq_t >= 3 else jnp.zeros_like(idx_i32)
        same_3 = same_2 & (jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.bool_), doc_ids[:, 3:] == doc_ids[:, :-3]), axis=1) if seq_t >= 3 else jnp.zeros((bsz, seq_t), dtype=jnp.bool_))

    mod_r = max(1, int(sparse_rows) - 1)
    # 1. Bigram (t-1, t)
    raw_bi = jnp.bitwise_xor(t_m1 * WAVE123_BIGRAM_HASH_P1, idx_i32 * WAVE123_BIGRAM_HASH_P2)
    h_bi = jnp.where(same_1, jnp.remainder(jnp.abs(raw_bi), mod_r) + 1, 0)
    sb_raw = jnp.bitwise_xor(t_m1 * WAVE128_SIGN_BI_P1, idx_i32 * WAVE128_SIGN_BI_P2)
    s_bi = jnp.where(same_1, jnp.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    # 2. Trigram (t-2, t-1, t)
    raw_tri = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE126_TRIGRAM_HASH_P1, t_m1 * WAVE126_TRIGRAM_HASH_P2), idx_i32 * WAVE126_TRIGRAM_HASH_P3)
    h_tri = jnp.where(same_2, jnp.remainder(jnp.abs(raw_tri), mod_r) + 1, 0)
    st_raw = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE128_SIGN_TRI_P1, t_m1 * WAVE128_SIGN_TRI_P2), idx_i32 * WAVE128_SIGN_TRI_P3)
    s_tri = jnp.where(same_2, jnp.where((st_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    # 3. 4-Gram (t-3, t-2, t-1, t)
    raw_4g = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m3 * WAVE137_4G_HASH_P1, t_m2 * WAVE137_4G_HASH_P2),
        jnp.bitwise_xor(t_m1 * WAVE137_4G_HASH_P3, idx_i32 * WAVE137_4G_HASH_P4),
    )
    h_4g = jnp.where(same_3, jnp.remainder(jnp.abs(raw_4g), mod_r) + 1, 0)
    s4_raw = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m3 * WAVE137_4G_SIGN_P1, t_m2 * WAVE137_4G_SIGN_P2),
        jnp.bitwise_xor(t_m1 * WAVE137_4G_SIGN_P3, idx_i32 * WAVE137_4G_SIGN_P4),
    )
    s_4g = jnp.where(same_3, jnp.where((s4_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    # 4. Skip-Bigram (t-2, t)
    raw_sk = jnp.bitwise_xor(t_m2 * WAVE137_SKIP_HASH_P1, idx_i32 * WAVE137_SKIP_HASH_P2)
    h_sk = jnp.where(same_2, jnp.remainder(jnp.abs(raw_sk), mod_r) + 1, 0)
    ss_raw = jnp.bitwise_xor(t_m2 * WAVE137_SKIP_SIGN_P1, idx_i32 * WAVE137_SKIP_SIGN_P2)
    s_sk = jnp.where(same_2, jnp.where((ss_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)
    return h_bi, s_bi, h_tri, s_tri, h_4g, s_4g, h_sk, s_sk


def gather_wave137_sparse_features_jax(
    sparse_table: Any,
    hs8: tuple[Any, ...],
    sparse_mode: str,
) -> Any:
    """Gather `(B, T, 768)` for `"unified"`, `"split2_x0"`, or `"engram4_x0_l2"` (`3` args)."""
    h_bi, s_bi, h_tri, s_tri, h_4g, s_4g, h_sk, s_sk = hs8
    if sparse_mode == "engram4_x0_l2":
        t_bi, t_tri, t_4g, t_sk = sparse_table
        return jnp.concatenate(
            (t_bi[h_bi] * s_bi[..., None], t_tri[h_tri] * s_tri[..., None],
             t_4g[h_4g] * s_4g[..., None], t_sk[h_sk] * s_sk[..., None]),
            axis=-1,
        )
    if sparse_mode == "split2_x0":
        t_bi, t_tri = sparse_table
        return jnp.concatenate((t_bi[h_bi] * s_bi[..., None], t_tri[h_tri] * s_tri[..., None]), axis=-1)
    return sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]


def probe_wave137_sparse_rms(sparse_table: Any, sparse_mode: str) -> dict[str, float]:
    """Return per-order RMS dictionary for `unified`, `split2_x0`, or `engram4_x0_l2` (`2` args)."""
    if sparse_mode == "engram4_x0_l2":
        vals = [float(probe_wave129_sparse_table_rms(t)) for t in sparse_table]
        ws = [float(t.shape[-1]) for t in sparse_table]
        r_tot = math.sqrt(sum(w * v * v for w, v in zip(ws, vals)) / max(1.0, sum(ws)))
        return {
            "table_rms": round(r_tot, 6), "sp_rms_bi": round(vals[0], 6), "sp_rms_tri": round(vals[1], 6),
            "sp_rms_4g": round(vals[2], 6), "sp_rms_skip": round(vals[3], 6),
        }
    if sparse_mode == "split2_x0":
        r_bi = float(probe_wave129_sparse_table_rms(sparse_table[0]))
        r_tri = float(probe_wave129_sparse_table_rms(sparse_table[1]))
        return {
            "table_rms": round(math.sqrt(0.5 * (r_bi * r_bi + r_tri * r_tri)), 6),
            "sp_rms_bi": round(r_bi, 6), "sp_rms_tri": round(r_tri, 6), "sp_rms_4g": 0.0, "sp_rms_skip": 0.0,
        }
    r_u = float(probe_wave129_sparse_table_rms(sparse_table))
    return {"table_rms": round(r_u, 6), "sp_rms_bi": round(r_u, 6), "sp_rms_tri": round(r_u, 6), "sp_rms_4g": 0.0, "sp_rms_skip": 0.0}


def apply_wave137_4order_sparse_sgd_jax(
    sparse_table: tuple[Any, Any, Any, Any],
    hs8_all: tuple[Any, ...],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
    wd_clip: tuple[float, float],
) -> tuple[tuple[Any, Any, Any, Any], Any]:
    """In-place zero-state indexed SGD on `4` disjoint `(13.3M, 192)` tables (`0` cross-order bleed, `6` args)."""
    t_bi, t_tri, t_4g, t_sk = sparse_table
    h_bi, s_bi, h_tri, s_tri, h_4g, s_4g, h_sk, s_sk = hs8_all
    toks_per_micro = float(max(1, int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    lr_eff = lr_sp * jnp.asarray(toks_per_micro / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
    d0, d1, d2, _d3 = resolve_wave137_engram4_dims(int(g_sp_all.shape[-1]))
    o_bi, nz_bi = _apply_one_table_sgd_wd_jax(t_bi, h_bi, s_bi, g_sp_all[..., :d0], lr_eff, ok, wd_clip)
    o_tri, nz_tri = _apply_one_table_sgd_wd_jax(t_tri, h_tri, s_tri, g_sp_all[..., d0 : d0 + d1], lr_eff, ok, wd_clip)
    o_4g, nz_4g = _apply_one_table_sgd_wd_jax(t_4g, h_4g, s_4g, g_sp_all[..., d0 + d1 : d0 + d1 + d2], lr_eff, ok, wd_clip)
    o_sk, nz_sk = _apply_one_table_sgd_wd_jax(t_sk, h_sk, s_sk, g_sp_all[..., d0 + d1 + d2 :], lr_eff, ok, wd_clip)
    return (o_bi, o_tri, o_4g, o_sk), 0.25 * (nz_bi + nz_tri + nz_4g + nz_sk)


# ==============================================================================
# 2. Parameter Init, Partitioning, Train State, & Hoisting (`E=8` MoE + Engram)
# ==============================================================================
def init_wave137_jax_params(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave137VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 137 params: `W136 K1` base + `E=8` MoE OR `Engram-L2` 4-order gates (`3` args)."""
    params = init_wave134_jax_params(cfg, var_spec.to_w134_spec(), seed=int(seed))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    n_tot = int(b109.num_layers)
    bf16 = bool(b109.bfloat16_weights)
    rng = np.random.default_rng(int(seed) + 1370)

    if str(var_spec.sparse_mode) in ("split2_x0", "engram4_x0_l2"):
        params["sparse_gate"] = {
            "weight": _np_to_param(np.zeros((2, d_ri), dtype=np.float32), bf16),
            "bias": _np_to_param(np.zeros((2,), dtype=np.float32), False),
            "in_lambda_bi": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
            "in_lambda_tri": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
        }
    if str(var_spec.sparse_mode) == "engram4_x0_l2":
        params["engram_l2_gate"] = {
            "weight": _np_to_param(np.zeros((2, d_ri), dtype=np.float32), bf16),
            "bias": _np_to_param(np.zeros((2,), dtype=np.float32), False),
            "in_lambda_bi": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),  # 4-gram scalar
            "in_lambda_tri": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),  # skip-bi scalar
        }

    n_kv = int(var_spec.local_gqa_kv_heads)
    bound_qkv = WAVE103_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, d_ri))))
    blocks = dict(params["blocks"])
    for idx_l in range(n_tot):
        blk = dict(blocks[str(idx_l)])
        if n_kv < n_h and is_wave135_local_gqa_layer(idx_l, n_tot):
            qkv_old = np.asarray(blk.pop("qkv_proj_real"), dtype=np.float32)
            blk["q_proj_real"] = _np_to_param(qkv_old[0], bf16)
            blk["kv_proj_real"] = _np_to_param(
                rng.uniform(-bound_qkv, bound_qkv, (2, n_kv * d_real, d_ri)).astype(np.float32), bf16
            )

        if bool(var_spec.enable_moe):
            mlp_old = dict(blk["mlp"])
            kt_old = np.asarray(mlp_old["kerr_thresh"], dtype=np.float32)
            kt_init = float(np.mean(kt_old)) if kt_old.size > 0 else 0.0
            e_num = int(var_spec.moe_num_experts)
            h_exp = WAVE137_MOE_EXPERT_DIM if d_ri >= 256 else max(16, (d_ri // 3) * 2)
            up_slices = []
            for _e in range(e_num):
                w_raw = rng.standard_normal((h_exp, d_ri)).astype(np.float32)
                q_e = _polar_retract_real_np(w_raw) if h_exp >= d_ri else _polar_retract_real_np(w_raw.T).T
                up_slices.append(q_e.astype(np.float32))
            up_arr = np.stack(up_slices, axis=0)
            down_arr = np.zeros((e_num, d_ri, h_exp), dtype=np.float32)
            r_bound = WAVE103_UNIFORM_SQRT3 * (0.1 / math.sqrt(float(max(1, d_ri))))
            router_arr = rng.uniform(-r_bound, r_bound, (e_num, d_ri)).astype(np.float32)
            blk["mlp"] = {
                "moe_up_real": _np_to_param(up_arr, bf16),
                "moe_down_real": _np_to_param(down_arr, bf16),
                "moe_router_w": _np_to_param(router_arr, bf16),
                "kerr_thresh": _np_to_param(np.full((e_num, h_exp), kt_init, dtype=np.float32), False),
            }
        blocks[str(idx_l)] = blk
    params["blocks"] = blocks
    return params


def partition_wave137_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 137 leaves (`engram_l2_gate.*` -> `scalar`, `moe_up_real` -> `real_unitary`, `moe_down_real` -> `real_muon`)."""
    buckets = partition_wave136_jax_params(params, cfg)
    for k in list(buckets.keys()):
        if k.lower().startswith("engram_l2_gate."):
            buckets[k] = "scalar"
    return buckets


def build_wave137_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 137 `ANVIL2` train state with distinct zero buffers (`6` args)."""
    opt_state, opt_meta = build_wave134_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave137_jax_params(params, model_cfg)
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    muon_slow = dict(opt_state["muon_buf_slow"]) if "muon_buf_slow" in opt_state else None
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        arr = flat[p]
        if b_new in muon_bkts:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            if p not in muon_buf or tuple(muon_buf[p].shape) != tuple(arr.shape):
                muon_buf[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros_like(arr)
                if muon_slow is not None:
                    muon_slow[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if muon_slow is not None:
                muon_slow.pop(p, None)
            if p not in adam_m or tuple(adam_m[p].shape) != tuple(arr.shape):
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v,
    }
    if muon_slow is not None:
        out_state["muon_buf_slow"] = muon_slow
    return out_state, {**opt_meta, "buckets": new_bkts}


def prepare_wave137_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 137 step weights (`E=8` MoE, GQA, uncapped `sparse_gate`, & `engram_l2_gate`, `5` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_mlp = int(w124.mlp_real_dim)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    f_scale_mlp = math.sqrt(float(d_mlp) / float(max(1, d_ri)))
    g_scale = 1.0 / math.sqrt(float(min(16, d_ri)))

    hoisted = prepare_wave133_step_weights({**params, "blocks": {}}, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    blocks_out: dict[str, Any] = {}
    for b_k, blk_p in params["blocks"].items():
        g_raw = blk_p["attn_gamma_raw"].astype(jnp.float32)
        mlp_p = blk_p["mlp"]
        if "moe_up_real" in mlp_p:
            h_exp = int(mlp_p["moe_up_real"].shape[1])
            f_moe = math.sqrt(float(h_exp) / float(max(1, d_ri))) if h_exp > d_ri else WAVE136_MOE_STIEFEL_SCALE
            mlp_w = {
                "moe_up_t": jnp.swapaxes(mlp_p["moe_up_real"].astype(jnp.float32) * f_moe, -1, -2).astype(work_dt),
                "moe_down_t": jnp.swapaxes(mlp_p["moe_down_real"], -1, -2).astype(work_dt),
                "moe_router_w": mlp_p["moe_router_w"].astype(work_dt),
                "kerr_thresh": mlp_p["kerr_thresh"],
            }
        else:
            mlp_w = {
                "stiefel_up_real": (mlp_p["stiefel_up_real"].astype(jnp.float32) * f_scale_mlp).astype(work_dt),
                "w_down_real": mlp_p["w_down_real"].astype(work_dt),
                "kerr_thresh": mlp_p["kerr_thresh"],
            }
        bw: dict[str, Any] = {
            "block_lambdas": blk_p["block_lambdas"],
            "out_proj_real": blk_p["out_proj_real"].astype(work_dt),
            "attn_gate": {"weight": (blk_p["attn_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)},
            "vac_raw": blk_p["vac_raw"],
            "xsa_raw": blk_p["xsa_raw"],
            "attn_gamma": g_raw * g_raw,
            "mlp": mlp_w,
        }
        if "q_proj_real" in blk_p and "kv_proj_real" in blk_p:
            bw["q_proj_real"] = blk_p["q_proj_real"].astype(work_dt)
            bw["kv_proj_real"] = blk_p["kv_proj_real"].astype(work_dt)
        else:
            bw["qkv_proj_real"] = blk_p["qkv_proj_real"].astype(work_dt)
        if "ve_gate" in blk_p:
            bw["sa_lambdas"] = blk_p["sa_lambdas"]
            bw["ve_gate"] = {"weight": (blk_p["ve_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)}
        blocks_out[b_k] = bw

    out: dict[str, Any] = {**hoisted, "blocks": blocks_out}
    for g_key in ("sparse_gate", "engram_l2_gate"):
        if g_key in params:
            sg = params[g_key]
            out[g_key] = {
                "weight": sg["weight"].astype(work_dt),
                "bias": sg["bias"].astype(jnp.float32),
                "in_lambda_bi": sg["in_lambda_bi"].astype(jnp.float32),
                "in_lambda_tri": sg["in_lambda_tri"].astype(jnp.float32),
            }
    return out


# ==============================================================================
# 3. Dual-Kernel Gate-G4 `E=8 Top-2` MoE (`ragged_dot` vs `static_einsum`)
# ==============================================================================
def moe_mlp_w137_dispatch_jax(
    h_in: Any,
    mlp_w: dict[str, Any],
    var_spec: Wave137VariantSpec,
    eval_mode: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """Gate-G4 `E=8, Top-2 (512r)` MoE returning `(out, lb_loss, f_e, drop_frac)` (`4` args).

    Uses exact `ragged_dot` at eval time (`0` token drops, `< 2e-5` carry parity) OR when `moe_dispatch=='ragged_dot'`;
    uses static capacity-buffered Token-Choice `einsum` (`C = 1.25 * 2N / E`) during training when `static_einsum` wins.
    """
    bsz, seq_t, d_ri = h_in.shape
    n_tok = bsz * seq_t
    e_num = int(var_spec.moe_num_experts)
    dt = h_in.dtype
    exact_r = dt == jnp.float32
    x_flat = h_in.reshape(n_tok, d_ri)

    r_log = _jmm(x_flat.astype(mlp_w["moe_router_w"].dtype), mlp_w["moe_router_w"].T).astype(jnp.float32)
    u = _rational_sigmoid_01_jax(r_log, exact_r)
    s = u * u + WAVE136_MOE_ROUTER_EPS
    p_all = s / jnp.sum(s, axis=-1, keepdims=True)
    top_vals, top_idx = jax.lax.top_k(s, WAVE137_MOE_TOP_K)
    w_top = top_vals / jnp.maximum(jnp.sum(top_vals, axis=-1, keepdims=True), 1.0e-8)

    oh = jax.nn.one_hot(top_idx, e_num, dtype=jnp.float32)
    f_e = jnp.mean(oh, axis=(0, 1))
    p_e = jnp.mean(p_all, axis=0)
    lb_loss = float(e_num) * jnp.sum(f_e * p_e)
    r_prec = jax.lax.Precision.HIGHEST if exact_r else None

    if (not eval_mode) and str(var_spec.moe_dispatch) == "static_einsum":
        raw_cap = int(math.ceil(WAVE137_MOE_CAP_FACTOR * float(WAVE137_MOE_TOP_K * n_tok) / float(e_num)))
        cap = ((raw_cap + 63) // 64) * 64 if n_tok >= 512 else max(4, raw_cap)
        oh_i = jax.nn.one_hot(top_idx.reshape(n_tok * WAVE137_MOE_TOP_K), e_num, dtype=jnp.int32)
        slot = jnp.sum((jnp.cumsum(oh_i, axis=0) - 1) * oh_i, axis=-1)
        exp_id = top_idx.reshape(n_tok * WAVE137_MOE_TOP_K)
        flat_w = w_top.reshape(n_tok * WAVE137_MOE_TOP_K)
        tok_ids = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), WAVE137_MOE_TOP_K)
        in_cap = slot < cap
        safe_slot = jnp.where(in_cap, slot, cap)

        buf_tok = jnp.zeros((e_num, cap + 1), dtype=jnp.int32).at[exp_id, safe_slot].set(tok_ids)[:, :cap]
        buf_w = jnp.zeros((e_num, cap + 1), dtype=jnp.float32).at[exp_id, safe_slot].set(jnp.where(in_cap, flat_w, 0.0))[:, :cap]
        x_buf = x_flat[buf_tok].astype(mlp_w["moe_up_t"].dtype)
        z_buf = jnp.einsum("ecd,edh->ech", x_buf, mlp_w["moe_up_t"], precision=r_prec, preferred_element_type=jnp.float32).astype(dt)
        y_buf = _quad_kerr_jax(z_buf, mlp_w["kerr_thresh"][:, None, :], dt).astype(mlp_w["moe_down_t"].dtype)
        o_buf = jnp.einsum("ech,ehd->ecd", y_buf, mlp_w["moe_down_t"], precision=r_prec, preferred_element_type=jnp.float32)
        o_buf = (o_buf * buf_w[:, :, None]).astype(dt)
        o_pad = jnp.concatenate((o_buf, jnp.zeros((e_num, 1, d_ri), dtype=dt)), axis=1)
        o_pair = o_pad[exp_id, safe_slot].reshape(n_tok, WAVE137_MOE_TOP_K, d_ri)
        out = (o_pair[:, 0, :].astype(jnp.float32) + o_pair[:, 1, :].astype(jnp.float32)).astype(dt).reshape(bsz, seq_t, d_ri)
        drop_frac = jnp.mean((~in_cap).astype(jnp.float32))
        return out, lb_loss, jax.lax.stop_gradient(f_e), jax.lax.stop_gradient(drop_frac)

    # Exact token-sorted ragged_dot (0 dropped tokens!)
    flat_exp = top_idx.reshape(n_tok * WAVE137_MOE_TOP_K)
    flat_w = w_top.reshape(n_tok * WAVE137_MOE_TOP_K)
    tok_ids = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), WAVE137_MOE_TOP_K)
    order = jnp.argsort(flat_exp)
    sorted_exp = flat_exp[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    group_sizes = jnp.bincount(sorted_exp, length=e_num).astype(jnp.int32)

    x_sorted = x_flat[sorted_tok].astype(mlp_w["moe_up_t"].dtype)
    z_sorted = jax.lax.ragged_dot(x_sorted, mlp_w["moe_up_t"], group_sizes, precision=r_prec, preferred_element_type=jnp.float32).astype(dt)
    kt_sorted = mlp_w["kerr_thresh"][sorted_exp]
    y_sorted = _quad_kerr_jax(z_sorted, kt_sorted, dt).astype(mlp_w["moe_down_t"].dtype)
    o_sorted = jax.lax.ragged_dot(y_sorted, mlp_w["moe_down_t"], group_sizes, precision=r_prec, preferred_element_type=jnp.float32)
    o_weighted = (o_sorted * sorted_w[:, None]).astype(dt)
    inv_order = jnp.argsort(order)
    o_pair = o_weighted[inv_order].reshape(n_tok, WAVE137_MOE_TOP_K, d_ri)
    out = (o_pair[:, 0, :].astype(jnp.float32) + o_pair[:, 1, :].astype(jnp.float32)).astype(dt).reshape(bsz, seq_t, d_ri)
    return out, lb_loss, jax.lax.stop_gradient(f_e), jnp.array(0.0, dtype=jnp.float32)


def _block_forward_w137_jax(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    layer_meta: tuple[int, float, str, Wave137VariantSpec, bool],
) -> tuple[Any, Any, Any, Any]:
    """Wave 137 `B1-poly` No-WY block with `2:1` GQA + dense OR `E=8` MoE (`6` args)."""
    w125 = cfg.base.base
    w124 = w125.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, d_attn, n_h = 2 * int(b109.d_c), int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt, var_spec, eval_mode = int(layer_meta[0]), float(layer_meta[1]), str(layer_meta[2]), layer_meta[3], bool(layer_meta[4])
    bsz, seq_t = x.shape[0], x.shape[1]
    dt = x.dtype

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
        ve_b = ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        v_t = blk_w["sa_lambdas"][0].astype(dt) * v_t + blk_w["sa_lambdas"][1].astype(dt) * (ve_b * vg)

    q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
    v = jnp.swapaxes(v_t, 1, 2)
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
    h_mlp = _complex_rms_norm_jax(x)
    if "moe_up_t" in mlp_w:
        mlp_out, lb_l, fe_l, dr_l = moe_mlp_w137_dispatch_jax(h_mlp, mlp_w, var_spec, eval_mode)
        return x + resid_scale * mlp_out, lb_l, fe_l, dr_l
    z_r = linear_qt_dispatch_jax(h_mlp, mlp_w["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    e_num = int(var_spec.moe_num_experts)
    return (
        x + resid_scale * linear_qt_dispatch_jax(y_r, mlp_w["w_down_real"], mlp_qt),
        jnp.array(0.0, dtype=jnp.float32),
        jnp.full((e_num,), 1.0 / float(e_num), dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
    )


def apply_wave137_engram_l2_inject_jax(
    x: Any,
    sp_sum: Any,
    l2_gate_w: dict[str, Any],
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Inject contextualized `4-gram` + `skip-bigram` into residual channels `[384..767]` at `L2` (`3` args)."""
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    scale_l2, g_l2_tok, (lam_4g, lam_sk) = compute_wave136_uncapped_sparse_gate_jax(h_ctx, l2_gate_w)
    d0, d1, d2, _d3 = resolve_wave137_engram4_dims(int(sp_sum.shape[-1]))
    sp_l2_hi = jnp.concatenate(
        (scale_l2[..., 0:1].astype(dt) * sp_sum[..., d0 + d1 : d0 + d1 + d2].astype(dt),
         scale_l2[..., 1:2].astype(dt) * sp_sum[..., d0 + d1 + d2 :].astype(dt)),
        axis=-1,
    )
    sp_l2 = jnp.concatenate((jnp.zeros(sp_sum.shape[:-1] + (d0 + d1,), dtype=dt), sp_l2_hi), axis=-1)
    return x + sp_l2, g_l2_tok, (lam_4g, lam_sk)


def forward_trunk_w137_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    var_spec: Wave137VariantSpec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, ...]]:
    """Run Wave 137 trunk returning `(xc_norm, doc_ids, (row_scale, row_detune), aux_diag)` (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    sp_mode = str(var_spec.sparse_mode)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    lam_bi, lam_tri = sp_sc["in_lambda"].astype(jnp.float32), sp_sc["in_lambda"].astype(jnp.float32)
    lam_4g, lam_sk = jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)
    g_x0_bt = jnp.ones((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    g_l2_bt = jnp.zeros((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)

    if int(cfg.sparse_rows) > 0:
        if sp_mode == "split2_x0" and "sparse_gate" in hoisted_w:
            scale_x0, g_x0_bt, (lam_bi, lam_tri) = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            half_d = int(sp_sum.shape[-1]) // 2
            sp_in = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :half_d].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., half_d:].astype(dt)),
                axis=-1,
            )
            x0 = _complex_rms_norm_jax(x0_base + sp_in)
        elif sp_mode == "engram4_x0_l2" and "sparse_gate" in hoisted_w:
            scale_x0, g_x0_bt, (lam_bi, lam_tri) = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            d0, d1, d2, d3 = resolve_wave137_engram4_dims(int(sp_sum.shape[-1]))
            sp_x0_lo = jnp.concatenate(
                (scale_x0[..., 0:1].astype(dt) * sp_sum[..., :d0].astype(dt),
                 scale_x0[..., 1:2].astype(dt) * sp_sum[..., d0 : d0 + d1].astype(dt)),
                axis=-1,
            )
            sp_in = jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d2 + d3,), dtype=dt)), axis=-1)
            x0 = _complex_rms_norm_jax(x0_base + sp_in)
        else:
            x0 = _complex_rms_norm_jax(x0_base + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))
    else:
        x0 = x0_base

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)
    inj_l = min(int(var_spec.engram_after_layer), max(0, n_tot - 2))

    x, n_half, enc_states = x0, n_tot // 2, []
    lb_sum = jnp.array(0.0, dtype=jnp.float32)
    dr_sum = jnp.array(0.0, dtype=jnp.float32)
    fe_list = []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any, Any]:
            return _block_forward_w137_jax(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt, var_spec, eval_mode))

        x, lb_l, fe_l, dr_l = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        lb_sum = lb_sum + lb_l
        dr_sum = dr_sum + dr_l
        fe_list.append(fe_l)
        if sp_mode == "engram4_x0_l2" and int(cfg.sparse_rows) > 0 and idx_l == inj_l and "engram_l2_gate" in hoisted_w:
            x, g_l2_bt, (lam_4g, lam_sk) = apply_wave137_engram_l2_inject_jax(x, sp_sum, hoisted_w["engram_l2_gate"])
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
    n_f = float(max(1, n_tot))
    return xc_norm, doc_ids, (row_scale, row_detune), (g_x0_bt, g_l2_bt, (lam_bi, lam_tri, lam_4g, lam_sk), lb_sum / n_f, dr_sum / n_f, jnp.stack(fe_list, axis=0))


def wave137_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave137VariantSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, tuple[Any, Any]]:
    """Wave 137 forward returning `(loss_tot, (diag_vec_14, fe_stack))` (`8` args)."""
    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    v134 = var_spec.to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), (g_x0_bt, g_l2_bt, lams4, lb_mean, dr_mean, fe_stack) = forward_trunk_w137_jax(
        hoisted_w, sp_sum, idx, cfg, var_spec, eval_mode
    )
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134),
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], v134
    )
    p_copy_tgt, g_eff, _ = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], v134,
    )
    g_flat, pc_flat = g_eff.reshape(-1), p_copy_tgt.reshape(-1)
    p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
    r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
    loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
    loss_tot = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

    if (not eval_mode) and bool(var_spec.enable_moe) and float(var_spec.moe_lb_coeff) > 0.0:
        loss_tot = loss_tot + jnp.asarray(float(var_spec.moe_lb_coeff), dtype=jnp.float32) * lb_mean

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

    gx = jax.lax.stop_gradient(g_x0_bt.astype(jnp.float32))
    gl = jax.lax.stop_gradient(g_l2_bt.astype(jnp.float32))
    l0, l1, l2, l3 = (jax.lax.stop_gradient(v) for v in lams4)
    diag_vec = jnp.stack([
        jnp.mean(gx[..., 0]), jnp.std(gx[..., 0]), jnp.mean(gx[..., 1]), jnp.std(gx[..., 1]),
        jnp.mean(gl[..., 0]), jnp.std(gl[..., 0]), jnp.mean(gl[..., 1]), jnp.std(gl[..., 1]),
        l0, l1, l2, l3, jax.lax.stop_gradient(lb_mean), jax.lax.stop_gradient(dr_mean),
    ])
    return loss_tot, (diag_vec, fe_stack)


# ==============================================================================
# 4. Exact Per-Component FLOPs/tok Audit & Donated-Buffer Train Step
# ==============================================================================
def compute_wave137_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave137VariantSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 137 FLOPs/tok audit accounting for `2:1` GQA & `E=8 Top-2 (512r)` MoE (`4` args)."""
    f_base = compute_wave134_per_component_flops_per_token(cfg, var_spec.to_w134_spec(), int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    n_kv = int(var_spec.local_gqa_kv_heads)

    gqa_saved_fb = 0.0
    if n_kv < n_h:
        n_loc = sum(1 for i in range(n_l) if is_wave135_local_gqa_layer(i, n_l))
        gqa_saved_fb = 3.0 * float(n_loc) * 2.0 * (1.0 - float(n_kv) / float(n_h)) * 2.0 * float(d_ri) * float(d_attn)
    attn_qkv_o_fb = float(f_base["attn_qkv_o_fb_flops_per_tok"]) - gqa_saved_fb

    mlp_fb = float(f_base["mlp_fb_flops_per_tok"])
    moe_saved_fb = 0.0
    if bool(var_spec.enable_moe):
        h_exp = WAVE137_MOE_EXPERT_DIM if d_ri >= 256 else max(16, (d_ri // 3) * 2)
        d_act = WAVE137_MOE_TOP_K * h_exp
        moe_mlp_fb = 3.0 * float(n_l) * 4.0 * float(d_ri) * float(d_act)
        router_fb = 3.0 * float(n_l) * 2.0 * float(d_ri) * float(var_spec.moe_num_experts)
        moe_saved_fb = mlp_fb - (moe_mlp_fb + router_fb)
        mlp_fb = moe_mlp_fb + router_fb

    net_delta = (-gqa_saved_fb) - moe_saved_fb
    exact_strat_ht_fb = float(f_base["exact_strat_ht_flops_per_tok"]) + net_delta
    total_with_mtp_fb = float(f_base["total_with_mtp_flops_per_tok"]) + net_delta
    comps = {
        "readin_ve": float(f_base["readin_fb_flops_per_tok"]) + float(f_base["ve_fb_flops_per_tok"]),
        "attn_qkv_o": attn_qkv_o_fb, "attn_core": float(f_base["attn_core_fb_flops_per_tok"]),
        "mlp": mlp_fb, "readout_avg": float(f_base["readout_avg_fb_flops_per_tok"]),
        "cplm": float(f_base["cplm_fb_flops_per_tok"]), "walsh": float(f_base["walsh_fb_flops_per_tok"]),
        "mtp_avg": float(f_base["mtp_avg_fb_flops_per_tok"]),
    }
    return {
        **f_base,
        "gqa_saved_fb_flops_per_tok": round(gqa_saved_fb, 1),
        "moe_saved_fb_flops_per_tok": round(moe_saved_fb, 1),
        "attn_qkv_o_fb_flops_per_tok": round(attn_qkv_o_fb, 1),
        "mlp_fb_flops_per_tok": round(mlp_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht_fb, 1),
        "total_with_mtp_flops_per_tok": round(total_with_mtp_fb, 1),
        "component_shares_pct_with_mtp": {k: round(100.0 * v / max(1.0, total_with_mtp_fb), 2) for k, v in comps.items()},
    }


def _w137_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave137VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 137 `ANVIL2` + `E=8` MoE + `4-order Engram` step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    sp_mode = str(var_spec.sparse_mode)
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows, n_l = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.num_layers)
    e_num = int(var_spec.moe_num_experts)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave137_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, tuple[Any, Any]]:
        return wave137_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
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
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    if is_anvil2 and new_muon_slow is not None:
        out_o["muon_buf_slow"] = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"])
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, diag_avg, fe_avg)


def make_wave137_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave137VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 137 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w137_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE137_ENGRAM4_DIMS_768",
    "WAVE137_ENGRAM_INJECT_AFTER_LAYER",
    "WAVE137_MOE_CAP_FACTOR",
    "WAVE137_MOE_EXPERT_DIM",
    "WAVE137_MOE_LB_COEFF",
    "WAVE137_MOE_NUM_EXPERTS",
    "WAVE137_MOE_TOP_K",
    "WAVE137_VALID_MOE_DISPATCH",
    "WAVE137_VALID_SPARSE_MODES",
    "Wave137VariantSpec",
    "apply_wave137_4order_sparse_sgd_jax",
    "apply_wave137_engram_l2_inject_jax",
    "build_gf2_walsh128_codebook_np",
    "build_wave137_jax_train_state",
    "compute_wave137_4order_sign_hashes_jax",
    "compute_wave137_per_component_flops_per_token",
    "forward_trunk_w137_jax",
    "gather_wave137_sparse_features_jax",
    "init_wave137_jax_params",
    "init_wave137_sparse_table",
    "make_wave137_jax_train_step",
    "moe_mlp_w137_dispatch_jax",
    "partition_wave137_jax_params",
    "prepare_wave137_step_weights",
    "probe_wave137_sparse_rms",
    "resolve_wave137_engram4_dims",
    "retract_wave136_real_stiefel_ema",
    "wave137_forward_blended_loss_from_sp_sum",
]
