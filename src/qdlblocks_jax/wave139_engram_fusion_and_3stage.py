r"""Wave 139 Primitives: RMS-Invariant `Engram` Fusion, Gate-G4 Content-Context Bilinear Gating, & 3-Stage `6×128d` Engram.

When to Use This Building Block:
- **RMS-Invariant Contextual `Engram` Fusion (`Arm N1`)**:
  - Replaces raw `x = x + sp_delta` with `rms_norm(x + sp_delta) * stop_gradient(rms(x))` (`rms(x) = ms * rsqrt(ms)`,
    zero `sqrt`, `100%` Gate G4 pure). Preserves exact identity `x` on zero/unseen rows while preventing large
    `in_lambda` (`~39`) spikes from distorting global `L3` (`T=2048`) KV norms in `carry_kv`.
- **Gate-G4 Content-Context Bilinear Gating (`Arm N2`)**:
  - Upgrades context-only sparse gates to DeepSeek-Engram-style bilinear alignment `sim_o = <rms_norm(q_o),
    rms_norm(e_sp_o)> / sqrt(d_o)` (`0.0` identically on zero sparse vectors; `1×` base `adam_lr = 4.5e-4` on
    `W_q`, `W_g`, `b_g`, `sim_beta`) so each token actively rejects hash collisions and polysemous mismatches.
- **3-Stage Multi-Depth Contextual `Engram` (`Arm N3`, `6 × 128d` = `20.43 GB` iso-HBM, `0%` TPU padding)**:
  - Re-partitions `768d` into `6` strictly `128`-lane-aligned `13.3M × 128` tables with ZERO new carry arrays beyond
    `prev_tok3` / `prev_doc3`: Stage 1 (`x0`: `bi + tri`), Stage 2 (`L1` post-`L0`: `4g + skip-1`), and Stage 3
    (`L4` post-global `L3`: independent-seed `L4-tri + skip-2`).

Why It Was Built & Provenance (`Wave 139` / `EXPERIMENT_PLAN_158.md` / Rules 1–9):
- Composes frozen Wave 103–138 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
    _np_to_param,
    _psi0_highway_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec, probe_wave129_sparse_table_rms
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    _to_w131_spec_for_w134,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
)
from qdlblocks_jax.wave135_sssl_split_gqa import (
    WAVE135_J1_FULL_VOCAB_TAU,
    _apply_one_table_sgd_wd_jax,
)
from qdlblocks_jax.wave136_moe_and_sparse import (
    WAVE136_SPARSE_GATE_LO,
    WAVE136_SPARSE_GATE_SPAN,
    WAVE136_SPARSE_IN_LAMBDA_INIT,
    compute_wave136_uncapped_sparse_gate_jax,
)
from qdlblocks_jax.wave137_moe8_and_engram import (
    WAVE137_ENGRAM4_DIMS_768,
    WAVE137_ENGRAM_INJECT_AFTER_LAYER,
    Wave137VariantSpec,
    _block_forward_w137_jax,
    apply_wave137_4order_sparse_sgd_jax,
    build_wave137_jax_train_state,
    compute_wave137_4order_sign_hashes_jax,
    compute_wave137_per_component_flops_per_token,
    init_wave137_jax_params,
    partition_wave137_jax_params,
    prepare_wave137_step_weights,
    resolve_wave137_engram4_dims,
)
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import WAVE138_SPARSE_GATE_BASE_ADAM_LR

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_158.md Section 2
# ==============================================================================
WAVE139_VALID_SPARSE_MODES: tuple[str, ...] = ("engram4_x0_l2", "engram6_x0_l1_l4")
WAVE139_ENGRAM6_DIMS_768: tuple[int, int, int, int, int, int] = (128, 128, 128, 128, 128, 128)
WAVE139_STAGE2_AFTER_LAYER_6: int = 0  # post-L0 local attention -> into L1
WAVE139_STAGE3_AFTER_LAYER_6: int = 3  # post-L3 global T=2048 attention -> into L4
WAVE139_BILINEAR_EPS: float = 1.0e-6
WAVE139_BILINEAR_BETA_INIT: float = 1.0

# Overflow-free int32 hash/sign primes (<= 42,500) for Stage 3: independent L4-trigram & skip-2 (t-3, t)
WAVE139_L4TRI_HASH_P1: int = 29173
WAVE139_L4TRI_HASH_P2: int = 36821
WAVE139_L4TRI_HASH_P3: int = 19457
WAVE139_L4TRI_SIGN_P1: int = 33199
WAVE139_L4TRI_SIGN_P2: int = 21491
WAVE139_L4TRI_SIGN_P3: int = 41203
WAVE139_SKIP2_HASH_P1: int = 37561
WAVE139_SKIP2_HASH_P2: int = 26177
WAVE139_SKIP2_SIGN_P1: int = 23893
WAVE139_SKIP2_SIGN_P2: int = 39827


@dataclass(frozen=True)
class Wave139EngramSpec:
    """Immutable Wave 139 Engram fusion, bilinear content-gate, & 3-stage `6×128d` spec (`6` fields <= 8)."""

    sparse_mode: str = "engram4_x0_l2"
    norm_invar_fusion: bool = False
    content_bilinear_gate: bool = False
    sparse_gate_lr: float = WAVE138_SPARSE_GATE_BASE_ADAM_LR
    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU
    stage_layers: tuple[int, int] = (WAVE137_ENGRAM_INJECT_AFTER_LAYER, -1)

    def __post_init__(self) -> None:
        if str(self.sparse_mode) not in WAVE139_VALID_SPARSE_MODES:
            raise ValueError(f"Unsupported sparse_mode={self.sparse_mode!r}; expected {WAVE139_VALID_SPARSE_MODES}")
        if float(self.sparse_gate_lr) <= 0.0:
            raise ValueError("sparse_gate_lr must be > 0")

    def to_w137_spec(self) -> Wave137VariantSpec:
        return Wave137VariantSpec(
            full_vocab_tau=float(self.full_vocab_tau),
            sparse_mode="engram4_x0_l2",
            local_gqa_kv_heads=2,
            enable_moe=False,
            engram_after_layer=int(self.stage_layers[0]),
        )


# ==============================================================================
# 1. `128`-Lane-Aligned 4-Order & 6-Order Sparse Tables & `<BOS>`-Isolated Hashes
# ==============================================================================
def resolve_wave139_engram_dims(d_ri: int, sparse_mode: str) -> tuple[int, ...]:
    """Return TPU `128`-lane-aligned widths: `(256,128,128,256)` (`4`-order) or `6×128` (`6`-order) at `d_ri=768`."""
    if str(sparse_mode) == "engram6_x0_l1_l4":
        if int(d_ri) == 768:
            return WAVE139_ENGRAM6_DIMS_768
        q = int(d_ri) // 6
        return (q, q, q, q, q, int(d_ri) - 5 * q)
    return resolve_wave137_engram4_dims(int(d_ri))


def init_wave139_sparse_table(cfg: Wave128JaxModelConfig, engram_spec: Wave139EngramSpec) -> tuple[Any, ...]:
    """Allocate `20.43 GB` iso-HBM `128`-lane-aligned sparse tables (`4` or `6` disjoint tables, `0%` TPU padding)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    rows = max(1, int(cfg.sparse_rows))
    dims = resolve_wave139_engram_dims(d_ri, str(engram_spec.sparse_mode))
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return tuple(jnp.zeros((rows, int(w)), dtype=dt) for w in dims)
    return tuple(np.zeros((rows, int(w)), dtype=np.float32) for w in dims)


def compute_wave139_order_sign_hashes_jax(
    idx: Any,
    doc_ids: Any,
    sparse_rows: int,
    sparse_mode: str,
    prev_carry3: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    """Compute `<BOS>`-isolated `4`-order (`8` arrays) or `6`-order (`12` arrays) hashes using ONLY `prev_tok3` (`5` args)."""
    hs8 = compute_wave137_4order_sign_hashes_jax(idx, doc_ids, sparse_rows, prev_carry3)
    if str(sparse_mode) != "engram6_x0_l1_l4":
        return hs8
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
    # 5. Independent-seed L4-Trigram (t-2, t-1, t)
    r_l4t = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE139_L4TRI_HASH_P1, t_m1 * WAVE139_L4TRI_HASH_P2), idx_i32 * WAVE139_L4TRI_HASH_P3)
    h_l4t = jnp.where(same_2, jnp.remainder(jnp.abs(r_l4t), mod_r) + 1, 0)
    s_l4r = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE139_L4TRI_SIGN_P1, t_m1 * WAVE139_L4TRI_SIGN_P2), idx_i32 * WAVE139_L4TRI_SIGN_P3)
    s_l4t = jnp.where(same_2, jnp.where((s_l4r & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    # 6. Skip-2 Bigram (t-3, t)
    r_sk2 = jnp.bitwise_xor(t_m3 * WAVE139_SKIP2_HASH_P1, idx_i32 * WAVE139_SKIP2_HASH_P2)
    h_sk2 = jnp.where(same_3, jnp.remainder(jnp.abs(r_sk2), mod_r) + 1, 0)
    s_s2r = jnp.bitwise_xor(t_m3 * WAVE139_SKIP2_SIGN_P1, idx_i32 * WAVE139_SKIP2_SIGN_P2)
    s_sk2 = jnp.where(same_3, jnp.where((s_s2r & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)
    return (*hs8, h_l4t, s_l4t, h_sk2, s_sk2)


def gather_wave139_sparse_features_jax(sparse_table: tuple[Any, ...], hs_all: tuple[Any, ...]) -> Any:
    """Gather `(B, T, 768)` across `4` or `6` disjoint sign-trick tables (`2` args)."""
    parts = [sparse_table[i][hs_all[2 * i]] * hs_all[2 * i + 1][..., None] for i in range(len(sparse_table))]
    return jnp.concatenate(parts, axis=-1)


def probe_wave139_sparse_rms(sparse_table: tuple[Any, ...], sparse_mode: str) -> dict[str, float]:
    """Return per-order RMS dictionary for `4`-order or `6`-order disjoint Engram tables (`2` args)."""
    vals = [float(probe_wave129_sparse_table_rms(t)) for t in sparse_table]
    ws = [float(t.shape[-1]) for t in sparse_table]
    r_tot = math.sqrt(sum(w * v * v for w, v in zip(ws, vals)) / max(1.0, sum(ws)))
    out = {
        "table_rms": round(r_tot, 6),
        "sp_rms_bi": round(vals[0], 6), "sp_rms_tri": round(vals[1], 6),
        "sp_rms_4g": round(vals[2], 6), "sp_rms_skip": round(vals[3], 6),
        "sp_rms_l4tri": round(vals[4], 6) if len(vals) >= 6 else 0.0,
        "sp_rms_skip2": round(vals[5], 6) if len(vals) >= 6 else 0.0,
    }
    _ = sparse_mode
    return out


def apply_wave139_multiorder_sparse_sgd_jax(
    sparse_table: tuple[Any, ...],
    hs_all: tuple[Any, ...],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
    wd_clip: tuple[float, float],
) -> tuple[tuple[Any, ...], Any]:
    """In-place zero-state indexed SGD across `4` or `6` disjoint `128`-lane-aligned tables (`6` args)."""
    if len(sparse_table) == 4:
        return apply_wave137_4order_sparse_sgd_jax(sparse_table, hs_all, g_sp_all, lr_sp, ok, wd_clip)
    toks_per_micro = float(max(1, int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    lr_eff = lr_sp * jnp.asarray(toks_per_micro / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
    out_tables, nz_list = [], []
    c0 = 0
    for i, tbl in enumerate(sparse_table):
        di = int(tbl.shape[-1])
        o_i, nz_i = _apply_one_table_sgd_wd_jax(tbl, hs_all[2 * i], hs_all[2 * i + 1], g_sp_all[..., c0 : c0 + di], lr_eff, ok, wd_clip)
        out_tables.append(o_i)
        nz_list.append(nz_i)
        c0 += di
    return tuple(out_tables), sum(nz_list) / float(len(nz_list))


# ==============================================================================
# 2. Gate-G4 RMS-Invariant Fusion & Content-Context Bilinear Gating
# ==============================================================================
def fuse_wave139_engram_residual_jax(x: Any, sp_delta: Any, norm_invar: bool) -> Any:
    """Fuse `sp_delta` into `x` with optional `0`-`sqrt` RMS-invariant normalization (`3` args).

    When `norm_invar=True`, returns `rms_norm(x + sp_delta) * stop_gradient(rms(x))` where
    `rms(x) = ms * rsqrt(ms)`, guaranteeing exact `x` on zero rows and invariant residual norm into global `L3`.
    """
    if not bool(norm_invar):
        return x + sp_delta
    dt = x.dtype
    exact_r = dt == jnp.float32
    xf = x.astype(jnp.float32)
    yf = xf + sp_delta.astype(jnp.float32)
    ms_x = jnp.mean(xf * xf, axis=-1, keepdims=True) + WAVE103_NORM_EPS
    ms_y = jnp.mean(yf * yf, axis=-1, keepdims=True) + WAVE103_NORM_EPS
    rms_x = jax.lax.stop_gradient(ms_x * _rsqrt_jax(ms_x, exact_r))
    return (yf * _rsqrt_jax(ms_y, exact_r) * rms_x).astype(dt)


def _bilinear_cos_sim_jax(q_o: Any, e_o: Any, inv_sqrt_d: float, exact_r: bool) -> Any:
    """Gate-G4 normalized content-context dot `<rms_norm(q_o), rms_norm(e_o)> / sqrt(d_o)` (`0.0` when `e_o==0`)."""
    qf, ef = q_o.astype(jnp.float32), e_o.astype(jnp.float32)
    qn = qf * _rsqrt_jax(jnp.mean(qf * qf, axis=-1, keepdims=True) + WAVE139_BILINEAR_EPS, exact_r)
    en = ef * _rsqrt_jax(jnp.mean(ef * ef, axis=-1, keepdims=True) + WAVE139_BILINEAR_EPS, exact_r)
    return jnp.sum(qn * en, axis=-1) * float(inv_sqrt_d)


def compute_wave139_stage_gate_jax(
    h_ctx: Any,
    sp_stage: Any,
    gate_w: dict[str, Any],
    pair_dims: tuple[int, int],
    use_bilinear: bool,
) -> tuple[Any, Any, tuple[Any, Any], Any]:
    """Compute `(scale_2, g_2, (lam0, lam1), sim_2)` for one 2-order Engram stage (`5` args <= 8)."""
    if (not bool(use_bilinear)) or ("q_proj" not in gate_w):
        sc_2, g_2, lams = compute_wave136_uncapped_sparse_gate_jax(h_ctx, gate_w)
        return sc_2, g_2, lams, jnp.zeros_like(g_2)

    d0, d1 = int(pair_dims[0]), int(pair_dims[1])
    exact_r = h_ctx.dtype == jnp.float32
    h_n = _complex_rms_norm_jax(h_ctx)
    q_cat = _jmm(h_n.astype(gate_w["q_proj"].dtype), gate_w["q_proj"].T)
    sim0 = _bilinear_cos_sim_jax(q_cat[..., :d0], sp_stage[..., :d0], 1.0 / math.sqrt(float(max(1, d0))), exact_r)
    sim1 = _bilinear_cos_sim_jax(q_cat[..., d0:], sp_stage[..., d0:], 1.0 / math.sqrt(float(max(1, d1))), exact_r)
    sim_2 = jnp.stack((sim0, sim1), axis=-1)

    g_lin = _jmm(h_ctx.astype(gate_w["weight"].dtype), gate_w["weight"].T).astype(jnp.float32) + gate_w["bias"].astype(jnp.float32)
    g_raw = gate_w["sim_beta"].astype(jnp.float32) * sim_2 + g_lin
    g_2 = WAVE136_SPARSE_GATE_LO + WAVE136_SPARSE_GATE_SPAN * _rational_sigmoid_01_jax(g_raw, exact_r)
    lam0, lam1 = gate_w["in_lambda_bi"].astype(jnp.float32), gate_w["in_lambda_tri"].astype(jnp.float32)
    sc_2 = jnp.stack((lam0 * g_2[..., 0], lam1 * g_2[..., 1]), axis=-1)
    return sc_2, g_2, (lam0, lam1), sim_2


def apply_wave139_stage_inject_jax(
    x: Any,
    sp_stage: Any,
    gate_w: dict[str, Any],
    stage_layout: tuple[int, int, int, int],
    flags: tuple[bool, bool],
) -> tuple[Any, Any, tuple[Any, Any], Any]:
    """Inject a 2-order contextual Engram stage into channels `[c_start .. c_start + d0 + d1]` (`5` args)."""
    c_start, d0, d1, d_tot = (int(stage_layout[0]), int(stage_layout[1]), int(stage_layout[2]), int(stage_layout[3]))
    norm_invar, use_bilinear = bool(flags[0]), bool(flags[1])
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_2, g_2, lams, sim_2 = compute_wave139_stage_gate_jax(h_ctx, sp_stage, gate_w, (d0, d1), use_bilinear)
    sp_mid = jnp.concatenate(
        (sc_2[..., 0:1].astype(dt) * sp_stage[..., :d0].astype(dt),
         sc_2[..., 1:2].astype(dt) * sp_stage[..., d0:].astype(dt)),
        axis=-1,
    )
    pad_l = jnp.zeros(sp_stage.shape[:-1] + (c_start,), dtype=dt)
    pad_r = jnp.zeros(sp_stage.shape[:-1] + (d_tot - c_start - d0 - d1,), dtype=dt)
    sp_full = jnp.concatenate((pad_l, sp_mid, pad_r), axis=-1)
    return fuse_wave139_engram_residual_jax(x, sp_full, norm_invar), g_2, lams, sim_2


# ==============================================================================
# 3. Parameter Init, `1×` Gate-LR Partitioning, Hoisting, & Exact FLOPs Audit
# ==============================================================================
def _make_stage_gate_params(
    d_ri: int,
    d_stage: int,
    use_bilinear: bool,
    bf16: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    g: dict[str, Any] = {
        "weight": _np_to_param(np.zeros((2, d_ri), dtype=np.float32), bf16),
        "bias": _np_to_param(np.zeros((2,), dtype=np.float32), False),
        "in_lambda_bi": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
        "in_lambda_tri": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
    }
    if bool(use_bilinear):
        std_q = 1.0 / math.sqrt(float(max(1, d_ri)))
        g["q_proj"] = _np_to_param(rng.normal(0.0, std_q, size=(d_stage, d_ri)).astype(np.float32), bf16)
        g["sim_beta"] = _np_to_param(np.full((2,), WAVE139_BILINEAR_BETA_INIT, dtype=np.float32), False)
    return g


def init_wave139_jax_params(
    cfg: Wave128JaxModelConfig,
    engram_spec: Wave139EngramSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 139 params (`M1` base + optional bilinear `q_proj`/`sim_beta` & `engram_l4_gate`, `3` args)."""
    params = init_wave137_jax_params(cfg, engram_spec.to_w137_spec(), seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    bf16 = bool(b109.bfloat16_weights)
    dims = resolve_wave139_engram_dims(d_ri, str(engram_spec.sparse_mode))
    rng = np.random.default_rng(int(seed) + 1390)
    use_bi = bool(engram_spec.content_bilinear_gate)

    params["sparse_gate"] = _make_stage_gate_params(d_ri, dims[0] + dims[1], use_bi, bf16, rng)
    params["engram_l2_gate"] = _make_stage_gate_params(d_ri, dims[2] + dims[3], use_bi, bf16, rng)
    if str(engram_spec.sparse_mode) == "engram6_x0_l1_l4":
        params["engram_l4_gate"] = _make_stage_gate_params(d_ri, dims[4] + dims[5], use_bi, bf16, rng)
    return params


def partition_wave139_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route all Engram gate projections/biases/`q_proj`/`sim_beta` to `sparse_gate_proj` (`1×` `4.5e-4`), `in_lambda_*` to `scalar`."""
    buckets = partition_wave137_jax_params(params, cfg)
    prefixes = ("sparse_gate.", "engram_l2_gate.", "engram_l4_gate.")
    for k in list(buckets.keys()):
        low = k.lower()
        if any(low.startswith(pf) for pf in prefixes):
            buckets[k] = "scalar" if ("in_lambda" in low) else "sparse_gate_proj"
    return buckets


def build_wave139_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    engram_spec: Wave139EngramSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 139 `ANVIL2` train state reconciling `engram_l4_gate` & bilinear leaves (`7` args <= 8)."""
    opt_state, opt_meta = build_wave137_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave139_jax_params(params, model_cfg)
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    muon_slow = dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        if b_new in ("sparse_gate_proj", "scalar"):
            arr = flat[p]
            muon_buf.pop(p, None)
            muon_slow.pop(p, None)
            if p not in adam_m or tuple(adam_m[p].shape) != tuple(arr.shape):
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "muon_buf_slow": muon_slow, "adam_m": adam_m, "adam_v": adam_v,
    }
    return out_state, {**opt_meta, "buckets": new_bkts, "sparse_gate_proj": float(engram_spec.sparse_gate_lr)}


def prepare_wave139_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 139 step weights including bilinear `q_proj`/`sim_beta` & `engram_l4_gate` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave137_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    for g_key in ("sparse_gate", "engram_l2_gate", "engram_l4_gate"):
        if g_key in params:
            sg = params[g_key]
            g_h: dict[str, Any] = {
                "weight": sg["weight"].astype(work_dt),
                "bias": sg["bias"].astype(jnp.float32),
                "in_lambda_bi": sg["in_lambda_bi"].astype(jnp.float32),
                "in_lambda_tri": sg["in_lambda_tri"].astype(jnp.float32),
            }
            if "q_proj" in sg:
                g_h["q_proj"] = sg["q_proj"].astype(work_dt)
                g_h["sim_beta"] = sg["sim_beta"].astype(jnp.float32)
            out[g_key] = g_h
    return out


def compute_wave139_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    engram_spec: Wave139EngramSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 139 Strat-HT FLOPs/tok audit accounting for bilinear `q_proj` (`3 * 2 * d_ri^2`, `4` args)."""
    f_base = compute_wave137_per_component_flops_per_token(cfg, engram_spec.to_w137_spec(), int(seq_len), int(batch_tokens))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    bi_fb = (3.0 * 2.0 * float(d_ri * d_ri)) if bool(engram_spec.content_bilinear_gate) else 0.0
    exact_strat_ht = float(f_base["exact_strat_ht_flops_per_tok"]) + bi_fb
    tot_with_mtp = float(f_base["total_with_mtp_flops_per_tok"]) + bi_fb
    return {
        **f_base,
        "engram_bilinear_fb_flops_per_tok": round(bi_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht, 1),
        "total_with_mtp_flops_per_tok": round(tot_with_mtp, 1),
    }


# ==============================================================================
# 4. Wave 139 Forward Trunk, Blended Loss, & Donated-Buffer Train Step
# ==============================================================================
def forward_trunk_w139_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    engram_spec: Wave139EngramSpec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, ...]]:
    """Run Wave 139 trunk with RMS-invariant fusion, bilinear content-gating, & 2- or 3-stage Engram (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    sp_mode = str(engram_spec.sparse_mode)
    dims = resolve_wave139_engram_dims(d_ri, sp_mode)
    use_bi = bool(engram_spec.content_bilinear_gate)
    norm_inv = bool(engram_spec.norm_invar_fusion)
    var137 = engram_spec.to_w137_spec()

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    z_bt2 = jnp.zeros((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    z0 = jnp.array(0.0, dtype=jnp.float32)

    d0, d1, d2, d3 = int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3])
    s1_w = d0 + d1
    s2_w = d2 + d3
    sc_x0, g_x0, (lam0, lam1), sim_x0 = compute_wave139_stage_gate_jax(
        x0_base, sp_sum[..., :s1_w], hoisted_w["sparse_gate"], (d0, d1), use_bi
    )
    sp_x0_lo = jnp.concatenate(
        (sc_x0[..., 0:1].astype(dt) * sp_sum[..., :d0].astype(dt),
         sc_x0[..., 1:2].astype(dt) * sp_sum[..., d0:s1_w].astype(dt)),
        axis=-1,
    )
    sp_x0_full = jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d_ri - s1_w,), dtype=dt)), axis=-1)
    x0 = _complex_rms_norm_jax(x0_base + sp_x0_full)

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)
    inj_s2 = min(int(engram_spec.stage_layers[0]), max(0, n_tot - 2))
    inj_s3 = min(int(engram_spec.stage_layers[1]), max(0, n_tot - 2)) if int(engram_spec.stage_layers[1]) >= 0 else -1

    x, n_half, enc_states = x0, n_tot // 2, []
    g_s2, g_s3, sim_s2, sim_s3 = z_bt2, z_bt2, z_bt2, z_bt2
    lam2, lam3, lam4, lam5 = z0, z0, z0, z0
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any, Any]:
            return _block_forward_w137_jax(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt, var137, eval_mode))

        x, _, _, _ = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l == inj_s2 and "engram_l2_gate" in hoisted_w:
            x, g_s2, (lam2, lam3), sim_s2 = apply_wave139_stage_inject_jax(
                x, sp_sum[..., s1_w : s1_w + s2_w], hoisted_w["engram_l2_gate"], (s1_w, d2, d3, d_ri), (norm_inv, use_bi)
            )
        if idx_l == inj_s3 and sp_mode == "engram6_x0_l1_l4" and "engram_l4_gate" in hoisted_w:
            d4, d5 = int(dims[4]), int(dims[5])
            x, g_s3, (lam4, lam5), sim_s3 = apply_wave139_stage_inject_jax(
                x, sp_sum[..., s1_w + s2_w :], hoisted_w["engram_l4_gate"], (s1_w + s2_w, d4, d5, d_ri), (norm_inv, use_bi)
            )
        if idx_l < n_half:
            enc_states.append(x)

    h_f = _complex_rms_norm_jax(x).astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    return xc_norm, doc_ids, (row_scale, row_detune), ((g_x0, g_s2, g_s3), (sim_x0, sim_s2, sim_s3), (lam0, lam1, lam2, lam3, lam4, lam5))


def wave139_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave139EngramSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 139 forward returning `(loss_tot, diag_vec_24)` (`8` args <= 8)."""
    tokens, targets = batch_xy
    calib_spec, engram_spec = specs
    v134 = engram_spec.to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), ((g_x0, g_s2, g_s3), (sim_x0, sim_s2, sim_s3), lams6) = forward_trunk_w139_jax(
        hoisted_w, sp_sum, idx, cfg, engram_spec, eval_mode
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

    g_all = [jax.lax.stop_gradient(t.astype(jnp.float32)) for t in (g_x0, g_s2, g_s3)]
    s_all = [jax.lax.stop_gradient(t.astype(jnp.float32)) for t in (sim_x0, sim_s2, sim_s3)]
    diag24 = jnp.stack([
        jnp.mean(g_all[0][..., 0]), jnp.std(g_all[0][..., 0]), jnp.mean(g_all[0][..., 1]), jnp.std(g_all[0][..., 1]),
        jnp.mean(g_all[1][..., 0]), jnp.std(g_all[1][..., 0]), jnp.mean(g_all[1][..., 1]), jnp.std(g_all[1][..., 1]),
        jnp.mean(g_all[2][..., 0]), jnp.std(g_all[2][..., 0]), jnp.mean(g_all[2][..., 1]), jnp.std(g_all[2][..., 1]),
        *(jax.lax.stop_gradient(v) for v in lams6),
        jnp.mean(s_all[0][..., 0]), jnp.mean(s_all[0][..., 1]),
        jnp.mean(s_all[1][..., 0]), jnp.mean(s_all[1][..., 1]),
        jnp.mean(s_all[2][..., 0]), jnp.mean(s_all[2][..., 1]),
    ])
    return loss_tot, diag24


def _w139_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave139EngramSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 139 step (`ANVIL2` + `1×` `sparse_gate_proj` + `4`/`6`-order sparse SGD, `7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, engram_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    sp_mode = str(engram_spec.sparse_mode)
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows = int(b109.bos_token_id), int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave139_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave139_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, engram_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, ...]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        hs = compute_wave139_order_sign_hashes_jax(x_hash, doc_ids, sp_rows, sp_mode)
        sp_sum = gather_wave139_sparse_features_jax(sparse_table, hs)
        (lm, d_vec), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[2], gm),
        ), (*hs, g_sp.astype(jnp.bfloat16))

    init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros((24,), dtype=jnp.float32), init_g)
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

    new_leaves, new_muon, new_muon_slow = _apply_w130_anvil2_muon_updates(
        leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
    )

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma", "sparse_gate_proj")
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

    loss_avg, diag_avg = loss_sum * inv_ga, d_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    out_table, nz_frac = apply_wave139_multiorder_sparse_sgd_jax(sparse_table, tuple(hs_all), g_sp_all, lr_sp, ok, wd_clip)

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


def make_wave139_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    engram_spec: Wave139EngramSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 139 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, engram_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: tuple[Any, ...],
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        return _w139_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE139_BILINEAR_BETA_INIT",
    "WAVE139_BILINEAR_EPS",
    "WAVE139_ENGRAM6_DIMS_768",
    "WAVE139_STAGE2_AFTER_LAYER_6",
    "WAVE139_STAGE3_AFTER_LAYER_6",
    "WAVE139_VALID_SPARSE_MODES",
    "Wave139EngramSpec",
    "apply_wave139_multiorder_sparse_sgd_jax",
    "apply_wave139_stage_inject_jax",
    "build_wave139_jax_train_state",
    "compute_wave139_order_sign_hashes_jax",
    "compute_wave139_per_component_flops_per_token",
    "compute_wave139_stage_gate_jax",
    "forward_trunk_w139_jax",
    "fuse_wave139_engram_residual_jax",
    "gather_wave139_sparse_features_jax",
    "init_wave139_jax_params",
    "init_wave139_sparse_table",
    "make_wave139_jax_train_step",
    "partition_wave139_jax_params",
    "prepare_wave139_step_weights",
    "probe_wave139_sparse_rms",
    "resolve_wave139_engram_dims",
    "wave139_forward_blended_loss_from_sp_sum",
]
