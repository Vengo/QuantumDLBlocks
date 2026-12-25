r"""Wave 140 Primitives: `<BOS>`-Isolated Causal `k=4` `Canon` Convolutions, Dual-View `6×128d` Multi-Hash `Engram`, & Update-Cautious WD.

When to Use This Building Block:
- **Gate-G4 Causal `k=4` Depthwise `Canon` Convolutions (`Arm O1`, `+0.13%` EF)**:
  - Zero-initialized residual `h_out = h + sum_{j=0}^{3} w[j] * shift_j(h)` (`w` init `0.0` so Step-0 is bit-identical
    to `W139 N1`, `100%` linear Gate-G4 pure, strictly `<BOS>`-masked via `doc_id[t-j] == doc_id[t]`) at three sites:
    `Canon-A` (pre-Attn `Q/K/V`, `8 × 768d`), `Canon-C` (pre-MLP `W_up`, `8 × 768d`), and `Canon-E` (gated `L2` Engram
    output `384d` right before `N1`'s RMS-invariant fusion). All `canon` kernels route to `1×` `adam_lr = 4.5e-4` (`0` WD).
- **Dual-View Case-Sensitive + Case-Canon Multi-Hash `Engram` (`Arm O2`, `0` Extra FLOPs, `20.43 GB` Iso-HBM)**:
  - Keeps `W139 N1`'s winning 2-stage `x0 + L2` sites (`norm_invar_fusion = True`, full `256d` total width on `bi` & `skip`)
    while splitting `bi` and `skip` into `2 × 128d` complementary views (`6 × 13.3M × 128 = 20.43 GB`, `0%` TPU padding):
    - `x0 [0..383]`: `bi_raw (128d)` + `bi_canon (128d)` + `tri_canon (128d)`
    - `L2 [384..767]`: `4g_canon (128d)` + `skip_raw (128d)` + `skip_canon (128d)`
  - Distinct overflow-free primes for `bi_raw` / `skip_raw` give `K = 2` independent hashes on ALL tokens plus proper-noun
    case fidelity (`"Apple"` vs `"apple"`), with `6` independent uncapped `in_lambda` and per-token gates (`1×` `adam_lr`).
- **Update-Aligned Cautious Weight Decay (`Arm O3 Branch B`, `0` Extra FLOPs)**:
  - Replaces slow-rail WD gating with `jnp.where(u_b * p > 0, 1.5 * wd * p, 0.0)` on `ANVIL2` `real_muon` leaves.

Why It Was Built & Provenance (`Wave 140` / `EXPERIMENT_PLAN_159.md` / Rules 1–9):
- Composes frozen Wave 103–139 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave107_riemannian_stiefel_muon import _polar_express_real_jax
from qdlblocks_jax.wave109_optax_muon import WAVE109_DEFAULT_CAUTIOUS_WD, _adamw_w109_update_leaf
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave125_b1poly_flagship import (
    Wave125B1PolyAttnConfig,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    wave125_pallas_b1poly_flash_attention,
)
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec, probe_wave129_sparse_table_rms
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    WAVE130_ANVIL2_BETA_FAST,
    WAVE130_ANVIL2_BETA_SLOW,
    WAVE130_ANVIL2_ENGAGE_STEP,
    WAVE130_ANVIL2_W_RAIL,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_complex_unitary_jax,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_anvil2_real_group_jax,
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
)
from qdlblocks_jax.wave137_moe8_and_engram import (
    WAVE137_ENGRAM_INJECT_AFTER_LAYER,
    Wave137VariantSpec,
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
from qdlblocks_jax.wave139_engram_fusion_and_3stage import fuse_wave139_engram_residual_jax

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_159.md Section 2
# ==============================================================================
WAVE140_VALID_SPARSE_MODES: tuple[str, ...] = ("engram4_x0_l2", "dual6_x0_l2")
WAVE140_VALID_WD_MODES: tuple[str, ...] = ("slow_rail", "update_cautious_1p5x")
WAVE140_CANON_K: int = 4
WAVE140_DUAL6_DIMS_768: tuple[int, int, int, int, int, int] = (128, 128, 128, 128, 128, 128)
WAVE140_CAUTIOUS_WD_MULT: float = 1.5

# Overflow-free int32 hash/sign primes (<= 42,500) for case-sensitive bi_raw & skip_raw (distinct from canon primes)
WAVE140_BIRAW_HASH_P1: int = 31259
WAVE140_BIRAW_HASH_P2: int = 40577
WAVE140_BIRAW_SIGN_P1: int = 27481
WAVE140_BIRAW_SIGN_P2: int = 35993
WAVE140_SKIPRAW_HASH_P1: int = 34613
WAVE140_SKIPRAW_HASH_P2: int = 22871
WAVE140_SKIPRAW_SIGN_P1: int = 28909
WAVE140_SKIPRAW_SIGN_P2: int = 41777


@dataclass(frozen=True)
class Wave140Spec:
    """Immutable Wave 140 Canon-k4, Dual-View `6×128d` Multi-Hash Engram, & Cautious-WD spec (`7` fields <= 8)."""

    sparse_mode: str = "engram4_x0_l2"
    norm_invar_fusion: bool = True
    enable_canon: bool = False
    canon_k: int = WAVE140_CANON_K
    anvil_wd_mode: str = "slow_rail"
    sparse_gate_lr: float = WAVE138_SPARSE_GATE_BASE_ADAM_LR
    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU

    def __post_init__(self) -> None:
        if str(self.sparse_mode) not in WAVE140_VALID_SPARSE_MODES:
            raise ValueError(f"Unsupported sparse_mode={self.sparse_mode!r}; expected {WAVE140_VALID_SPARSE_MODES}")
        if str(self.anvil_wd_mode) not in WAVE140_VALID_WD_MODES:
            raise ValueError(f"Unsupported anvil_wd_mode={self.anvil_wd_mode!r}; expected {WAVE140_VALID_WD_MODES}")
        if int(self.canon_k) != WAVE140_CANON_K:
            raise ValueError(f"Wave 140 locks canon_k={WAVE140_CANON_K}, got {self.canon_k}")
        if float(self.sparse_gate_lr) <= 0.0:
            raise ValueError("sparse_gate_lr must be > 0")

    def to_w137_spec(self) -> Wave137VariantSpec:
        return Wave137VariantSpec(
            full_vocab_tau=float(self.full_vocab_tau),
            sparse_mode="engram4_x0_l2",
            local_gqa_kv_heads=2,
            enable_moe=False,
            engram_after_layer=WAVE137_ENGRAM_INJECT_AFTER_LAYER,
        )


# ==============================================================================
# 1. Gate-G4 `<BOS>`-Isolated Causal `k=4` Depthwise `Canon` Convolution
# ==============================================================================
def apply_wave140_causal_canon_k4_jax(
    h: Any,
    doc_ids: Any,
    w_k4: Any,
    prev_carry: tuple[Any, Any] | None = None,
) -> Any:
    """Zero-init residual `<BOS>`-isolated causal `k=4` depthwise conv: `h + sum_{j=0}^3 w[j] * shift_j(h)` (`4` args).

    When `prev_carry = (prev_h3, prev_doc3)` is provided (`carry_kv` eval), prepends exact `(B, 3, D)` boundary
    activations and `(B, 3)` doc IDs for `< 1e-5` chunk-boundary parity with zero cross-`<BOS>` leakage.
    """
    bsz, seq_t, d_ch = h.shape
    dt = h.dtype
    hf = h.astype(jnp.float32)
    wf = w_k4.astype(jnp.float32)
    if prev_carry is not None:
        p_h3, p_d3 = prev_carry
        h_ext = jnp.concatenate((p_h3.astype(jnp.float32), hf), axis=1)
        d_ext = jnp.concatenate((p_d3.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
    else:
        h_ext = jnp.concatenate((jnp.zeros((bsz, 3, d_ch), dtype=jnp.float32), hf), axis=1)
        d_ext = jnp.concatenate((jnp.full((bsz, 3), -1, dtype=jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
    d_cur = doc_ids.astype(jnp.int32)
    acc = hf + hf * wf[0][None, None, :]
    for lag in (1, 2, 3):
        st = 3 - lag
        h_lag = h_ext[:, st : st + seq_t, :]
        m_lag = (d_ext[:, st : st + seq_t] == d_cur)[..., None]
        acc = acc + jnp.where(m_lag, h_lag * wf[lag][None, None, :], 0.0)
    return acc.astype(dt)


def compute_wave140_canon_weight_stats(params: dict[str, Any]) -> dict[str, Any]:
    """Return final RMS of non-zero lags `w[1..3]` and `w[0]` for `Canon-A`, `Canon-C`, and `Canon-E` (`1` arg)."""
    a_lags, c_lags, a_w0, c_w0 = [], [], [], []
    blocks = params.get("blocks", {})
    for idx_l in sorted((int(k) for k in blocks.keys())):
        blk = blocks[str(idx_l)]
        if "canon_a" in blk:
            wa = np.asarray(blk["canon_a"], dtype=np.float32)
            a_lags.append(float(np.sqrt(np.mean(wa[1:] * wa[1:]))))
            a_w0.append(float(np.sqrt(np.mean(wa[0] * wa[0]))))
        if "canon_c" in blk:
            wc = np.asarray(blk["canon_c"], dtype=np.float32)
            c_lags.append(float(np.sqrt(np.mean(wc[1:] * wc[1:]))))
            c_w0.append(float(np.sqrt(np.mean(wc[0] * wc[0]))))
    e_lag, e_w0 = 0.0, 0.0
    if "canon_e" in params:
        we = np.asarray(params["canon_e"], dtype=np.float32)
        e_lag = float(np.sqrt(np.mean(we[1:] * we[1:])))
        e_w0 = float(np.sqrt(np.mean(we[0] * we[0])))
    return {
        "canon_a_lag13_rms_mean": round(float(np.mean(a_lags)), 6) if a_lags else 0.0,
        "canon_c_lag13_rms_mean": round(float(np.mean(c_lags)), 6) if c_lags else 0.0,
        "canon_e_lag13_rms": round(e_lag, 6),
        "canon_a_w0_rms_mean": round(float(np.mean(a_w0)), 6) if a_w0 else 0.0,
        "canon_c_w0_rms_mean": round(float(np.mean(c_w0)), 6) if c_w0 else 0.0,
        "canon_e_w0_rms": round(e_w0, 6),
        "canon_a_lag13_per_layer": [round(v, 5) for v in a_lags],
        "canon_c_lag13_per_layer": [round(v, 5) for v in c_lags],
    }


# ==============================================================================
# 2. `128`-Lane-Aligned `4`-Order & Dual-View `6`-Order Multi-Hash Sparse Tables
# ==============================================================================
def resolve_wave140_sparse_dims(d_ri: int, sparse_mode: str) -> tuple[int, ...]:
    """Return TPU `128`-lane-aligned widths: `(256,128,128,256)` or `6×128` (`dual6_x0_l2`) at `d_ri=768` (`2` args)."""
    if str(sparse_mode) == "dual6_x0_l2":
        if int(d_ri) == 768:
            return WAVE140_DUAL6_DIMS_768
        q = int(d_ri) // 6
        return (q, q, q, q, q, int(d_ri) - 5 * q)
    return resolve_wave137_engram4_dims(int(d_ri))


def init_wave140_sparse_table(cfg: Wave128JaxModelConfig, spec: Wave140Spec) -> tuple[Any, ...]:
    """Allocate `20.43 GB` iso-HBM `128`-lane-aligned sparse tables (`4` or `6` disjoint tables, `0%` padding)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    rows = max(1, int(cfg.sparse_rows))
    dims = resolve_wave140_sparse_dims(d_ri, str(spec.sparse_mode))
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return tuple(jnp.zeros((rows, int(w)), dtype=dt) for w in dims)
    return tuple(np.zeros((rows, int(w)), dtype=np.float32) for w in dims)


def compute_wave140_order_sign_hashes_jax(
    idx_raw: Any,
    idx_canon: Any,
    doc_ids: Any,
    sparse_rows: int,
    sparse_mode: str,
    prev_carry3: tuple[Any, Any, Any] | None = None,
) -> tuple[Any, ...]:
    """Compute `<BOS>`-isolated `4`-order (`8` arrs) or dual-view `6`-order (`12` arrs) hashes (`6` args <= 8).

    `dual6_x0_l2` order: `(bi_raw, bi_canon, tri_canon, 4g_canon, skip_raw, skip_canon)` with distinct overflow-free
    primes for `bi_raw`/`skip_raw` giving `K=2` independent hashes on ALL tokens plus proper-noun case fidelity.
    """
    p_can = (prev_carry3[1], prev_carry3[2]) if prev_carry3 is not None else None
    hs8 = compute_wave137_4order_sign_hashes_jax(idx_canon, doc_ids, sparse_rows, p_can)
    if str(sparse_mode) != "dual6_x0_l2":
        return hs8
    h_bi_c, s_bi_c, h_tri_c, s_tri_c, h_4g_c, s_4g_c, h_sk_c, s_sk_c = hs8
    r_i32 = idx_raw.astype(jnp.int32)
    bsz, seq_t = r_i32.shape
    if prev_carry3 is not None:
        p_raw3, _, p_doc3 = prev_carry3
        ext_raw = jnp.concatenate((p_raw3.astype(jnp.int32), r_i32), axis=1)
        ext_doc = jnp.concatenate((p_doc3.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        r_m2, r_m1 = ext_raw[:, 1:-2], ext_raw[:, 2:-1]
        same_1 = ext_doc[:, 3:] == ext_doc[:, 2:-1]
        same_2 = same_1 & (ext_doc[:, 3:] == ext_doc[:, 1:-2])
    else:
        r_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), r_i32[:, :-1]), axis=1)
        same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
        r_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), r_i32[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros_like(r_i32)
        same_2 = same_1 & (jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros((bsz, seq_t), dtype=jnp.bool_))

    mod_r = max(1, int(sparse_rows) - 1)
    raw_bi = jnp.bitwise_xor(r_m1 * WAVE140_BIRAW_HASH_P1, r_i32 * WAVE140_BIRAW_HASH_P2)
    h_bi_r = jnp.where(same_1, jnp.remainder(jnp.abs(raw_bi), mod_r) + 1, 0)
    sb_raw = jnp.bitwise_xor(r_m1 * WAVE140_BIRAW_SIGN_P1, r_i32 * WAVE140_BIRAW_SIGN_P2)
    s_bi_r = jnp.where(same_1, jnp.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    raw_sk = jnp.bitwise_xor(r_m2 * WAVE140_SKIPRAW_HASH_P1, r_i32 * WAVE140_SKIPRAW_HASH_P2)
    h_sk_r = jnp.where(same_2, jnp.remainder(jnp.abs(raw_sk), mod_r) + 1, 0)
    ss_raw = jnp.bitwise_xor(r_m2 * WAVE140_SKIPRAW_SIGN_P1, r_i32 * WAVE140_SKIPRAW_SIGN_P2)
    s_sk_r = jnp.where(same_2, jnp.where((ss_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)
    return (h_bi_r, s_bi_r, h_bi_c, s_bi_c, h_tri_c, s_tri_c, h_4g_c, s_4g_c, h_sk_r, s_sk_r, h_sk_c, s_sk_c)


def gather_wave140_sparse_features_jax(sparse_table: tuple[Any, ...], hs_all: tuple[Any, ...]) -> Any:
    """Gather `(B, T, 768)` across `4` or `6` disjoint sign-trick tables (`2` args)."""
    return jnp.concatenate([sparse_table[i][hs_all[2 * i]] * hs_all[2 * i + 1][..., None] for i in range(len(sparse_table))], axis=-1)


def probe_wave140_sparse_rms(sparse_table: tuple[Any, ...], sparse_mode: str) -> dict[str, float]:
    """Return per-order RMS dictionary for `engram4_x0_l2` or `dual6_x0_l2` (`2` args)."""
    vals = [float(probe_wave129_sparse_table_rms(t)) for t in sparse_table]
    ws = [float(t.shape[-1]) for t in sparse_table]
    r_tot = math.sqrt(sum(w * v * v for w, v in zip(ws, vals)) / max(1.0, sum(ws)))
    if str(sparse_mode) == "dual6_x0_l2" and len(vals) >= 6:
        return {
            "table_rms": round(r_tot, 6),
            "sp_rms_bi_raw": round(vals[0], 6), "sp_rms_bi_canon": round(vals[1], 6), "sp_rms_tri": round(vals[2], 6),
            "sp_rms_4g": round(vals[3], 6), "sp_rms_skip_raw": round(vals[4], 6), "sp_rms_skip_canon": round(vals[5], 6),
        }
    return {
        "table_rms": round(r_tot, 6),
        "sp_rms_bi_raw": 0.0, "sp_rms_bi_canon": round(vals[0], 6), "sp_rms_tri": round(vals[1], 6),
        "sp_rms_4g": round(vals[2], 6), "sp_rms_skip_raw": 0.0, "sp_rms_skip_canon": round(vals[3], 6),
    }


def apply_wave140_multiorder_sparse_sgd_jax(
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
    out_tables, nz_list, c0 = [], [], 0
    for i, tbl in enumerate(sparse_table):
        di = int(tbl.shape[-1])
        o_i, nz_i = _apply_one_table_sgd_wd_jax(tbl, hs_all[2 * i], hs_all[2 * i + 1], g_sp_all[..., c0 : c0 + di], lr_eff, ok, wd_clip)
        out_tables.append(o_i)
        nz_list.append(nz_i)
        c0 += di
    return tuple(out_tables), sum(nz_list) / float(len(nz_list))


# ==============================================================================
# 3. Unified `K`-Order Stage Gate (`K=2` for `engram4`, `K=3` for `dual6`)
# ==============================================================================
def compute_wave140_stage_gate_jax(h_ctx: Any, gate_w: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Compute `(scale_k, g_k, in_lam_k)` for `K ∈ {2, 3}` independent orders in one stage (`2` args)."""
    exact_r = h_ctx.dtype == jnp.float32
    g_raw = _jmm(h_ctx.astype(gate_w["weight"].dtype), gate_w["weight"].T).astype(jnp.float32) + gate_w["bias"].astype(jnp.float32)
    g_k = WAVE136_SPARSE_GATE_LO + WAVE136_SPARSE_GATE_SPAN * _rational_sigmoid_01_jax(g_raw, exact_r)
    lam_k = gate_w["in_lambda"].astype(jnp.float32)
    return lam_k[None, None, :] * g_k, g_k, lam_k


def _apply_stage_scales_concat_jax(sp_slice: Any, sc_k: Any, seg_dims: tuple[int, ...], dt: Any) -> Any:
    parts, off = [], 0
    for i, di in enumerate(seg_dims):
        parts.append(sc_k[..., i : i + 1].astype(dt) * sp_slice[..., off : off + di].astype(dt))
        off += di
    return jnp.concatenate(parts, axis=-1)


def apply_wave140_l2_engram_inject_jax(
    x: Any,
    sp_l2_raw: Any,
    doc_ids: Any,
    l2_weights: tuple[dict[str, Any], Any | None],
    layout_flags: tuple[tuple[int, ...], int, bool],
    prev_canon_e: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Inject gated `L2` Engram (`2` or `3` orders) + optional `Canon-E` + `N1` RMS-invariant fusion (`6` args)."""
    gate_w, canon_e_w = l2_weights
    seg_dims, c_start, norm_invar = layout_flags
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_k, g_k, lam_k = compute_wave140_stage_gate_jax(h_ctx, gate_w)
    sp_mid = _apply_stage_scales_concat_jax(sp_l2_raw, sc_k, seg_dims, dt)
    sp_mid_pre_conv = sp_mid
    if canon_e_w is not None:
        sp_mid = apply_wave140_causal_canon_k4_jax(sp_mid, doc_ids, canon_e_w, prev_canon_e)
    sp_full = jnp.concatenate((jnp.zeros(sp_mid.shape[:-1] + (c_start,), dtype=dt), sp_mid), axis=-1)
    return fuse_wave139_engram_residual_jax(x, sp_full, norm_invar), g_k, lam_k, sp_mid_pre_conv


# ==============================================================================
# 4. Update-Aligned Cautious WD (`ANVIL2` Branch B) & Parameter Management
# ==============================================================================
def apply_wave140_update_cautious_wd_jax(p: Any, upd: Any, lr_step: Any, wd_base: float, wd_mult: float = WAVE140_CAUTIOUS_WD_MULT) -> Any:
    """Gate-G4 update-aligned cautious WD: decay ONLY where `upd * p > 0`, scaled by `wd_mult` (`5` args)."""
    p_f, u_f = p.astype(jnp.float32), upd.astype(jnp.float32)
    wd_eff = float(wd_base) * float(wd_mult)
    if wd_eff <= 0.0:
        return (p_f - lr_step * u_f).astype(p.dtype)
    dec = jnp.where((u_f * p_f) > 0.0, wd_eff * p_f, 0.0)
    return (p_f - lr_step * (u_f + dec)).astype(p.dtype)


def _apply_w140_anvil2_real_free_update_cautious_jax(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    group_spec: tuple[tuple[int, ...], list[tuple[int, str, int]]],
    lr_muon: Any,
    rail_wd_cfg: tuple[Any, Any, float, float, float],
) -> None:
    """Twin-rail `ANVIL2` real-free (`real_muon`) update using `u_b * p > 0` cautious WD at `1.5×` (`6` args)."""
    new_fast, new_slow = buf_pair
    shp, items = group_spec
    mom, w_rail, b_fast, b_slow, wd_val = rail_wd_cfg
    bf_a, bs_a = 1.0 - float(b_fast), 1.0 - float(b_slow)
    p_l, g_l, f_l, s_l, splits = [], [], [], [], []
    for idx, p_name, n_sl in items:
        p_a, f_a, s_a, g_a = leaves[idx], new_fast[p_name], new_slow[p_name], grads[idx]
        if n_sl == 0:
            p_a, f_a, s_a, g_a = p_a[None], f_a[None], s_a[None], g_a[None]
        p_l.append(p_a)
        f_l.append(f_a)
        s_l.append(s_a)
        g_l.append(g_a)
        splits.append(max(1, n_sl))

    p_s, g_s = jnp.concatenate(p_l, 0), jnp.concatenate(g_l, 0)
    f_s, s_s = jnp.concatenate(f_l, 0), jnp.concatenate(s_l, 0)
    dt = f_s.dtype
    ft = (float(b_fast) * f_s.astype(jnp.float32) + bf_a * g_s.astype(jnp.float32)).astype(dt)
    st = (float(b_slow) * s_s.astype(jnp.float32) + bs_a * g_s.astype(jnp.float32)).astype(dt)
    blend = w_rail * ft.astype(jnp.float32) + (1.0 - w_rail) * st.astype(jnp.float32)
    g_in = ((1.0 - mom) * g_s.astype(jnp.float32) + mom * blend).astype(g_s.dtype)
    u_b = _polar_express_real_jax(g_in)
    scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
    pn = apply_wave140_update_cautious_wd_jax(p_s, u_b, jnp.asarray(lr_muon * scale, dtype=jnp.float32), wd_val, WAVE140_CAUTIOUS_WD_MULT)
    off = 0
    for (idx, p_name, n_sl), k_sz in zip(items, splits):
        leaves[idx] = pn[off] if n_sl == 0 else pn[off : off + k_sz]
        new_fast[p_name] = ft[off] if n_sl == 0 else ft[off : off + k_sz]
        new_slow[p_name] = st[off] if n_sl == 0 else st[off : off + k_sz]
        off += k_sz


def _apply_w140_anvil2_muon_updates(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    paths: list[str],
    opt_meta: dict[str, Any],
    lr_muon: Any,
    sched_pair: tuple[Any, Any],
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Dispatch `ANVIL2` with either frozen `slow_rail` WD or Wave 140 `update_cautious_1p5x` WD (`7` args)."""
    if str(opt_meta.get("anvil_wd_mode", "slow_rail")) != "update_cautious_1p5x":
        return _apply_w130_anvil2_muon_updates(leaves, grads, buf_pair, paths, opt_meta, lr_muon, sched_pair)

    mom, step_i = sched_pair
    buckets = opt_meta["buckets"]
    wd_val = float(opt_meta.get("muon_wd", WAVE109_DEFAULT_CAUTIOUS_WD))
    anchor_decay = float(opt_meta.get("unitary_anchor_decay", 0.0))
    b_fast = float(opt_meta.get("anvil_beta_fast", WAVE130_ANVIL2_BETA_FAST))
    b_slow = float(opt_meta.get("anvil_beta_slow", WAVE130_ANVIL2_BETA_SLOW))
    w_rail_val = float(opt_meta.get("anvil_w_rail", WAVE130_ANVIL2_W_RAIL))
    engage_step = int(opt_meta.get("anvil_engage_step", WAVE130_ANVIL2_ENGAGE_STEP))
    w_rail = jnp.where(step_i < engage_step, jnp.array(1.0, dtype=jnp.float32), jnp.array(w_rail_val, dtype=jnp.float32))

    new_leaves = list(leaves)
    new_fast, new_slow = dict(buf_pair[0]), dict(buf_pair[1])
    path_to_idx = {p: i for i, p in enumerate(paths)}
    cu_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int]]] = {}
    ru_groups: dict[tuple[int, ...], list[tuple[int, str, int]]] = {}
    rf_groups: dict[tuple[int, ...], list[tuple[int, str, int]]] = {}
    for idx, p in enumerate(paths):
        bkt, arr = buckets[p], leaves[idx]
        if bkt == "complex_unitary_re":
            p_im = p[:-3] + "_im"
            cu_groups.setdefault((int(arr.shape[-2]), int(arr.shape[-1])), []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0))
        elif bkt == "real_unitary":
            ru_groups.setdefault(tuple(arr.shape[-2:]), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))
        elif bkt == "real_muon":
            rf_groups.setdefault(tuple(arr.shape[-2:]), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))

    for items in cu_groups.values():
        _apply_w130_anvil2_complex_unitary_jax(new_leaves, grads, (new_fast, new_slow), items, lr_muon, (mom, w_rail, b_fast, b_slow, anchor_decay))
    for shp, items in ru_groups.items():
        _apply_w130_anvil2_real_group_jax(new_leaves, grads, (new_fast, new_slow), ("unitary", shp, items), lr_muon, (mom, w_rail, b_fast, b_slow, wd_val, "cautious"))
    for shp, items in rf_groups.items():
        _apply_w140_anvil2_real_free_update_cautious_jax(new_leaves, grads, (new_fast, new_slow), (shp, items), lr_muon, (mom, w_rail, b_fast, b_slow, wd_val))
    return new_leaves, new_fast, new_slow


def _make_w140_stage_gate(d_ri: int, n_orders: int, bf16: bool) -> dict[str, Any]:
    return {
        "weight": _np_to_param(np.zeros((int(n_orders), int(d_ri)), dtype=np.float32), bf16),
        "bias": _np_to_param(np.zeros((int(n_orders),), dtype=np.float32), False),
        "in_lambda": _np_to_param(np.full((int(n_orders),), WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
    }


def init_wave140_jax_params(cfg: Wave128JaxModelConfig, spec: Wave140Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 140 params (`N1` base + `K`-order unified gates + optional zero-init `Canon-A/C/E`, `3` args)."""
    params = init_wave137_jax_params(cfg, spec.to_w137_spec(), seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_tot, bf16 = 2 * int(b109.d_c), int(b109.num_layers), bool(b109.bfloat16_weights)
    dims = resolve_wave140_sparse_dims(d_ri, str(spec.sparse_mode))
    k_per_stage = 3 if str(spec.sparse_mode) == "dual6_x0_l2" else 2
    params["sparse_gate"] = _make_w140_stage_gate(d_ri, k_per_stage, bf16)
    params["engram_l2_gate"] = _make_w140_stage_gate(d_ri, k_per_stage, bf16)

    if bool(spec.enable_canon):
        blocks = dict(params["blocks"])
        for idx_l in range(n_tot):
            blk = dict(blocks[str(idx_l)])
            blk["canon_a"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_ri), dtype=np.float32), False)
            blk["canon_c"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_ri), dtype=np.float32), False)
            blocks[str(idx_l)] = blk
        params["blocks"] = blocks
        d_l2 = int(sum(dims[k_per_stage:]))
        params["canon_e"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_l2), dtype=np.float32), False)
    return params


def partition_wave140_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route ALL `canon_a`/`canon_c`/`canon_e` & gate `weight`/`bias` to `sparse_gate_proj` (`1×` `4.5e-4`), `in_lambda` to `scalar`."""
    buckets = partition_wave137_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if low.startswith("sparse_gate.") or low.startswith("engram_l2_gate."):
            buckets[k] = "scalar" if ("in_lambda" in low) else "sparse_gate_proj"
        elif low.endswith(".canon_a") or low.endswith(".canon_c") or low == "canon_e":
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave140_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave140Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 140 `ANVIL2` train state reconciling `canon_*`, `dual6` gates, & `anvil_wd_mode` (`7` args)."""
    opt_state, opt_meta = build_wave137_jax_train_state(params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd))
    new_bkts = partition_wave140_jax_params(params, model_cfg)
    flat = _flatten_params(params)
    muon_buf, muon_slow = dict(opt_state["muon_buf"]), dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        if b_new in ("sparse_gate_proj", "scalar"):
            arr = flat[p]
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
        "sparse_gate_proj": float(spec.sparse_gate_lr),
        "anvil_wd_mode": str(spec.anvil_wd_mode),
    }


def prepare_wave140_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 140 step weights including `K`-order `in_lambda` gates and `canon_a`/`canon_c`/`canon_e` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    p_base = {k: v for k, v in params.items() if k not in ("sparse_gate", "engram_l2_gate")}
    out = prepare_wave137_step_weights(p_base, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    for g_key in ("sparse_gate", "engram_l2_gate"):
        if g_key in params:
            sg = params[g_key]
            out[g_key] = {
                "weight": sg["weight"].astype(work_dt),
                "bias": sg["bias"].astype(jnp.float32),
                "in_lambda": sg["in_lambda"].astype(jnp.float32),
            }
    if "canon_e" in params:
        out["canon_e"] = params["canon_e"].astype(jnp.float32)
    blocks_out = dict(out["blocks"])
    for k_b, blk_p in params["blocks"].items():
        if "canon_a" in blk_p or "canon_c" in blk_p:
            bh = dict(blocks_out[k_b])
            if "canon_a" in blk_p:
                bh["canon_a"] = blk_p["canon_a"].astype(jnp.float32)
            if "canon_c" in blk_p:
                bh["canon_c"] = blk_p["canon_c"].astype(jnp.float32)
            blocks_out[k_b] = bh
    out["blocks"] = blocks_out
    return out


def compute_wave140_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave140Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 140 Strat-HT FLOPs/tok audit accounting for `Canon-A/C/E` depthwise `k=4` convs (`4` args)."""
    f_base = compute_wave137_per_component_flops_per_token(cfg, spec.to_w137_spec(), int(seq_len), int(batch_tokens))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    d_l2 = d_ri // 2
    canon_fb = (3.0 * 2.0 * float(WAVE140_CANON_K) * float(2 * n_l * d_ri + d_l2)) if bool(spec.enable_canon) else 0.0
    exact_strat_ht = float(f_base["exact_strat_ht_flops_per_tok"]) + canon_fb
    tot_with_mtp = float(f_base["total_with_mtp_flops_per_tok"]) + canon_fb
    return {
        **f_base,
        "canon_k4_fb_flops_per_tok": round(canon_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht, 1),
        "total_with_mtp_flops_per_tok": round(tot_with_mtp, 1),
    }


# ==============================================================================
# 5. Wave 140 Block, Forward Trunk, Blended Loss, & Donated-Buffer Train Step
# ==============================================================================
def _block_forward_w140_jax(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    blk_meta: tuple[int, float, str],
) -> Any:
    """Single Wave 140 block (`2:1` Local GQA + optional `Canon-A` pre-Attn & `Canon-C` pre-MLP, `6` args)."""
    cos_4d, sin_4d, doc_ids, ve_l = ctx_4
    win_l, resid_scale, mlp_qt = blk_meta
    w125 = cfg.base.base
    w124 = w125.base
    b109 = w124.base.base.base.base.base
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bsz, seq_t = x.shape[0], x.shape[1]
    dt = x.dtype

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    h_a = apply_wave140_causal_canon_k4_jax(h, doc_ids, blk_w["canon_a"]) if "canon_a" in blk_w else h
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    if "q_proj_real" in blk_w and "kv_proj_real" in blk_w:
        n_kv = int(blk_w["kv_proj_real"].shape[1]) // d_real
        rep = n_h // n_kv
        q = _jmm(h_a, blk_w["q_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
        kv = _jmm(h_a, blk_w["kv_proj_real"].reshape(2 * n_kv * d_real, d_ri).T).astype(dt).reshape(bsz, seq_t, 2, n_kv, d_real)
        k_kv = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(kv[:, :, 0], 1, 2)), cos_4d, sin_4d)
        k = jnp.repeat(k_kv, rep, axis=1)
        v_t = jnp.repeat(kv[:, :, 1], rep, axis=2)
    else:
        qkv = _jmm(h_a, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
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
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"]) if "canon_c" in blk_w else h_mlp
    z_r = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], mlp_qt)
    return x + resid_scale * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt), mlp_w["w_down_real"], mlp_qt)


def _pad_orders_to_6_jax(g_x0: Any, g_l2: Any, lam_x0: Any, lam_l2: Any, is_dual6: bool) -> tuple[Any, Any]:
    """Normalize `(g, lam)` into fixed 6-slot order `(bi_raw, bi_canon, tri, 4g, skip_raw, skip_canon)`."""
    if is_dual6:
        return jnp.concatenate((g_x0, g_l2), axis=-1), jnp.concatenate((lam_x0, lam_l2), axis=0)
    z_bt1 = jnp.zeros(g_x0.shape[:-1] + (1,), dtype=jnp.float32)
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    g6 = jnp.concatenate((z_bt1, g_x0[..., 0:1], g_x0[..., 1:2], g_l2[..., 0:1], z_bt1, g_l2[..., 1:2]), axis=-1)
    l6 = jnp.concatenate((z1, lam_x0[0:1], lam_x0[1:2], lam_l2[0:1], z1, lam_l2[1:2]), axis=0)
    return g6, l6


def forward_trunk_w140_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave140Spec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any]]:
    """Run Wave 140 trunk (`Canon-A/C/E`, `dual6_x0_l2` or `engram4_x0_l2`, & `N1` RMS-invariant fusion, `6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    is_dual6 = str(spec.sparse_mode) == "dual6_x0_l2"
    dims = resolve_wave140_sparse_dims(d_ri, str(spec.sparse_mode))
    k_st = 3 if is_dual6 else 2
    dims_x0, dims_l2 = dims[:k_st], dims[k_st:]
    w_x0 = int(sum(dims_x0))

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    sc_x0, g_x0, lam_x0 = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
    sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, dims_x0, dt)
    sp_x0_full = jnp.concatenate((sp_x0_lo, jnp.zeros(sp_sum.shape[:-1] + (d_ri - w_x0,), dtype=dt)), axis=-1)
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
    inj_l2 = min(WAVE137_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2))

    x, n_half, enc_states = x0, n_tot // 2, []
    g_l2 = jnp.zeros((idx.shape[0], idx.shape[1], k_st), dtype=jnp.float32)
    lam_l2 = jnp.zeros((k_st,), dtype=jnp.float32)
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w140_jax(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

        x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            x, g_l2, lam_l2, _ = apply_wave140_l2_engram_inject_jax(
                x, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")),
                (dims_l2, w_x0, bool(spec.norm_invar_fusion)),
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
    g6, l6 = _pad_orders_to_6_jax(g_x0, g_l2, lam_x0, lam_l2, is_dual6)
    return xc_norm, doc_ids, (row_scale, row_detune), (g6, l6)


def wave140_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave140Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 140 forward returning `(loss_tot, diag_vec_18)` (`8` args <= 8)."""
    tokens, targets = batch_xy
    calib_spec, spec = specs
    v134 = spec.to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), (g6, l6) = forward_trunk_w140_jax(hoisted_w, sp_sum, idx, cfg, spec, eval_mode)
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134),
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )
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

    g6_s = jax.lax.stop_gradient(g6.astype(jnp.float32))
    l6_s = jax.lax.stop_gradient(l6.astype(jnp.float32))
    diag18 = jnp.concatenate((jnp.mean(g6_s, axis=(0, 1)), jnp.std(g6_s, axis=(0, 1)), l6_s), axis=0)
    return loss_tot, diag18


def _w140_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave140Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 140 step (`ANVIL2` + optional `update_cautious_1p5x` + `Canon-k4` + `dual6`, `7` args)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    sp_mode = str(spec.sparse_mode)
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows = int(b109.bos_token_id), int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave140_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave140_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, ...]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_can = case_lut[xm] if case_lut is not None else xm
        hs = compute_wave140_order_sign_hashes_jax(xm, x_can, doc_ids, sp_rows, sp_mode)
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs)
        (lm, d_vec), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[2], gm),
        ), (*hs, g_sp.astype(jnp.bfloat16))

    init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros((18,), dtype=jnp.float32), init_g)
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

    new_leaves, new_muon, new_muon_slow = _apply_w140_anvil2_muon_updates(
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


def make_wave140_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave140Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 140 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w140_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE140_CANON_K",
    "WAVE140_CAUTIOUS_WD_MULT",
    "WAVE140_DUAL6_DIMS_768",
    "WAVE140_VALID_SPARSE_MODES",
    "WAVE140_VALID_WD_MODES",
    "Wave140Spec",
    "apply_wave140_causal_canon_k4_jax",
    "apply_wave140_l2_engram_inject_jax",
    "apply_wave140_multiorder_sparse_sgd_jax",
    "apply_wave140_update_cautious_wd_jax",
    "build_wave140_jax_train_state",
    "compute_wave140_canon_weight_stats",
    "compute_wave140_order_sign_hashes_jax",
    "compute_wave140_per_component_flops_per_token",
    "compute_wave140_stage_gate_jax",
    "forward_trunk_w140_jax",
    "gather_wave140_sparse_features_jax",
    "init_wave140_jax_params",
    "init_wave140_sparse_table",
    "make_wave140_jax_train_step",
    "partition_wave140_jax_params",
    "prepare_wave140_step_weights",
    "probe_wave140_sparse_rms",
    "resolve_wave140_sparse_dims",
    "wave140_forward_blended_loss_from_sp_sum",
]
