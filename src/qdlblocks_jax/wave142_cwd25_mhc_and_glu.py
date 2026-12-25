r"""Wave 142 Primitives: `ANVIL2` `2.5×` + Dense `AdamW` Cautious WD, `n=2` Birkhoff `mHC`, & Iso-FLOP `1024r` `GLU-QuadKerr`.

When to Use This Building Block:
- **Zero-FLOP Update-Cautious WD Stack (`Arm Q1`, `SR-11b` port, `0` Extra FLOPs)**:
  - Upgrades `ANVIL2` Update-Cautious WD (`(u_b * p) > 0`) from `1.5×` (`0.015`) -> `2.5×` (`0.025`) on `real_muon` leaves
    AND applies Update-Cautious `AdamW` WD (`(u_adam * p) > 0`, `wd = 0.02`) strictly to dense vocabulary/embedding tables
    (`readout.w_vocab`, `read_in.fat_readin.phase_table.phase_fp32`, and `ve_banks.{0..7}.phase_table.phase_fp32`), keeping
    `0.0` WD on all scalars, biases, `psi0_highway.theta_x0`, sparse gates, `Canon-ABCDE`, `G1`, and `mHC`.
- **DeepSeek `n = 2` Exact Birkhoff `mHC` (`Arm Q2`, `+0.16%` EF)**:
  - Reuses Wave 141's pre-verified `n = 2` Birkhoff `mHC` with expanded per-layer `alpha`, `w_pre`, and `w_post` telemetry
    to quantify dual-stream specialization cleanly.
- **Iso-FLOP Gate-G4 `1024r` `GLU-QuadKerr` MLP (`Arm Q3`, `0.00` Extra Dense FLOPs)**:
  - Replaces 2-matrix ungated `1536r` `QuadKerr` (`2 × 768 × 1536 = 2,359,296` params/layer) with 3-matrix algebraic gated
    `GLU-QuadKerr` at `d_ff = 1024r` (`3 × 768 × 1024 = 2,359,296` params/layer, exact `0` extra FLOPs, exact `4 × 256`
    `v6e` MXU multiple): `y = W_down @ (_quad_kerr_jax(CanonD(W_up @ h_m)) * (2 * rational_sigmoid_01(W_gate @ h_m)))`.
    Explicitly routes `w_gate_real` `(1024, 768)` into `real_muon` (`ANVIL2`, `768×768` short-side Gram, `qt3_all_int8`).

Why It Was Built & Provenance (`Wave 142` / `EXPERIMENT_PLAN_161.md` / Rules 1–9):
- Composes frozen Wave 103–141 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_ADAM_BETA1,
    WAVE103_ADAM_BETA2,
    WAVE103_ADAM_EPS,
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
from qdlblocks_jax.wave109_optax_muon import WAVE109_DEFAULT_CAUTIOUS_WD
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
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    WAVE130_ANVIL2_BETA_FAST,
    WAVE130_ANVIL2_BETA_SLOW,
    WAVE130_ANVIL2_ENGAGE_STEP,
    WAVE130_ANVIL2_W_RAIL,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_complex_unitary_jax,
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
from qdlblocks_jax.wave135_sssl_split_gqa import WAVE135_J1_FULL_VOCAB_TAU
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import WAVE138_SPARSE_GATE_BASE_ADAM_LR
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    _apply_stage_scales_concat_jax,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    apply_wave140_multiorder_sparse_sgd_jax,
    apply_wave140_update_cautious_wd_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
    resolve_wave140_sparse_dims,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import (
    WAVE141_G1_BOTTLENECK_RANK,
    WAVE141_MHC_NORM_EPS,
    Wave141Spec,
    _attn_sublayer_w141_jax,
    apply_wave141_mhc_update_jax,
    build_wave141_jax_train_state,
    compute_wave141_mhc_read_and_mix_jax,
    compute_wave141_per_component_flops_per_token,
    init_wave141_jax_params,
    partition_wave141_jax_params,
    prepare_wave141_step_weights,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_161.md Section 2
# ==============================================================================
WAVE142_VALID_MLP_MODES: tuple[str, ...] = ("quadkerr", "glu_quadkerr")
WAVE142_ANVIL_WD_MULT_1P5X: float = 1.5
WAVE142_ANVIL_WD_MULT_2P5X: float = 2.5
WAVE142_ADAMW_TABLE_WD: float = 0.02
WAVE142_UNGATED_MLP_REAL_DIM: int = 1536
WAVE142_GLU_MLP_REAL_DIM: int = 1024
WAVE142_RSQRT_FLOOR: float = 1.0e-30


@dataclass(frozen=True)
class Wave142Spec:
    """Immutable Wave 142 spec (`ANVIL2` cautious WD mult, dense `AdamW` table WD, `mHC`, & `GLU-QuadKerr`, `7` fields)."""

    canon_mode: str = "abcde"
    enable_g1_gate: bool = True
    g1_rank: int = WAVE141_G1_BOTTLENECK_RANK
    enable_mhc_n2: bool = False
    mlp_mode: str = "quadkerr"
    anvil_wd_mult: float = WAVE142_ANVIL_WD_MULT_2P5X
    adamw_table_wd: float = WAVE142_ADAMW_TABLE_WD

    def __post_init__(self) -> None:
        if str(self.mlp_mode) not in WAVE142_VALID_MLP_MODES:
            raise ValueError(f"Unsupported mlp_mode={self.mlp_mode!r}; expected {WAVE142_VALID_MLP_MODES}")
        if float(self.anvil_wd_mult) < 0.0 or float(self.adamw_table_wd) < 0.0:
            raise ValueError("Weight decay multipliers and strengths must be >= 0")

    def to_w141_spec(self) -> Wave141Spec:
        return Wave141Spec(
            canon_mode=str(self.canon_mode),
            enable_g1_gate=bool(self.enable_g1_gate),
            g1_rank=int(self.g1_rank),
            enable_mhc_n2=bool(self.enable_mhc_n2),
            anvil_wd_mode="update_cautious_1p5x",
            sparse_gate_lr=WAVE138_SPARSE_GATE_BASE_ADAM_LR,
            full_vocab_tau=WAVE135_J1_FULL_VOCAB_TAU,
        )


# ==============================================================================
# 1. Update-Cautious `AdamW` (Dense Tables Only) & Configurable `ANVIL2` WD
# ==============================================================================
def is_wave142_adamw_cautious_wd_leaf(path: str) -> bool:
    """Return True strictly for dense vocab/embed/`8×VE` tables (`0.0` WD on scalars, `theta_x0`, `Canon`, `G1`, `mHC`)."""
    low = str(path).lower()
    if low == "readout.w_vocab" or low.endswith(".w_vocab"):
        return True
    if low.endswith("phase_table.phase_fp32"):
        return True
    return False


def apply_wave142_adamw_cautious_wd_leaf_jax(
    p: Any,
    g: Any,
    mv: tuple[Any, Any],
    step_f: Any,
    lr_f: Any,
    wd_val: float,
) -> tuple[Any, Any, Any]:
    """Gate-G4 pure decoupled Update-Cautious `AdamW` (`(u_adam * p) > 0`, zero `sqrt` op, `6` args <= 8)."""
    m, v = mv
    b1, b2, eps = WAVE103_ADAM_BETA1, WAVE103_ADAM_BETA2, WAVE103_ADAM_EPS
    g_f = g.astype(m.dtype)
    m_new = jnp.asarray(b1, dtype=m.dtype) * m + jnp.asarray(1.0 - b1, dtype=m.dtype) * g_f
    v_new = jnp.asarray(b2, dtype=v.dtype) * v + jnp.asarray(1.0 - b2, dtype=v.dtype) * (g_f * g_f)
    bc1 = jnp.maximum(1.0 - (b1 ** step_f), 1.0e-12)
    bc2 = jnp.maximum(1.0 - (b2 ** step_f), 1.0e-12)
    m_hat = m_new.astype(jnp.float32) / bc1
    v_hat = jnp.maximum(v_new.astype(jnp.float32) / bc2, 0.0)
    # Exact algebraic `sqrt(v_hat) == v_hat * rsqrt(max(v_hat, 1e-30))` with zero `sqrt` op (Gate G4 pure).
    v_rms = v_hat * _rsqrt_jax(jnp.maximum(v_hat, WAVE142_RSQRT_FLOOR), True)
    u_adam = m_hat / (v_rms + eps)
    p_f = p.astype(jnp.float32)
    if float(wd_val) > 0.0:
        dec = jnp.where((u_adam * p_f) > 0.0, float(wd_val) * p_f, 0.0)
        p_new = (p_f - lr_f * (u_adam + dec)).astype(p.dtype)
    else:
        p_new = (p_f - lr_f * u_adam).astype(p.dtype)
    return p_new, m_new, v_new


def _apply_w142_anvil2_real_free_update_cautious_jax(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    group_spec: tuple[tuple[int, ...], list[tuple[int, str, int]]],
    lr_muon: Any,
    rail_wd_cfg: tuple[Any, Any, float, float, float, float],
) -> None:
    """Twin-rail `ANVIL2` `real_muon` update with configurable `wd_mult` (`1.5×` or `2.5×`) on `(u_b * p) > 0` (`6` args)."""
    new_fast, new_slow = buf_pair
    shp, items = group_spec
    mom, w_rail, b_fast, b_slow, wd_val, wd_mult = rail_wd_cfg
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
    pn = apply_wave140_update_cautious_wd_jax(p_s, u_b, jnp.asarray(lr_muon * scale, dtype=jnp.float32), wd_val, wd_mult)
    off = 0
    for (idx, p_name, n_sl), k_sz in zip(items, splits):
        leaves[idx] = pn[off] if n_sl == 0 else pn[off : off + k_sz]
        new_fast[p_name] = ft[off] if n_sl == 0 else ft[off : off + k_sz]
        new_slow[p_name] = st[off] if n_sl == 0 else st[off : off + k_sz]
        off += k_sz


def _apply_w142_anvil2_muon_updates(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    paths: list[str],
    opt_meta: dict[str, Any],
    lr_muon: Any,
    sched_pair: tuple[Any, Any],
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Dispatch `ANVIL2` with configurable Update-Cautious WD multiplier (`1.5×` or `2.5×`, `7` args)."""
    mom, step_i = sched_pair
    buckets = opt_meta["buckets"]
    wd_val = float(opt_meta.get("muon_wd", WAVE109_DEFAULT_CAUTIOUS_WD))
    wd_mult = float(opt_meta.get("anvil_wd_mult", WAVE142_ANVIL_WD_MULT_2P5X))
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
        _apply_w142_anvil2_real_free_update_cautious_jax(new_leaves, grads, (new_fast, new_slow), (shp, items), lr_muon, (mom, w_rail, b_fast, b_slow, wd_val, wd_mult))
    return new_leaves, new_fast, new_slow


def compute_wave142_param_rms_breakdown(params: dict[str, Any], buckets: dict[str, str]) -> dict[str, float]:
    """Compute final element-weighted RMS for `trunk_anvil2_free`, `w_vocab`, `w_embed`, `8×VE`, & `stiefel_up` (`2` args)."""
    flat = _flatten_params(params)
    sums = {"trunk_anvil2_free": [0.0, 0], "w_vocab": [0.0, 0], "w_embed": [0.0, 0], "ve_8x": [0.0, 0], "stiefel_up": [0.0, 0]}
    for k, arr in flat.items():
        low = k.lower()
        a_np = np.asarray(arr, dtype=np.float64)
        sq, cnt = float(np.sum(a_np * a_np)), int(a_np.size)
        if buckets.get(k) == "real_muon":
            sums["trunk_anvil2_free"][0] += sq
            sums["trunk_anvil2_free"][1] += cnt
        if low == "readout.w_vocab" or low.endswith(".w_vocab"):
            sums["w_vocab"][0] += sq
            sums["w_vocab"][1] += cnt
        elif low == "read_in.fat_readin.phase_table.phase_fp32":
            sums["w_embed"][0] += sq
            sums["w_embed"][1] += cnt
        elif low.startswith("ve_banks.") and low.endswith("phase_table.phase_fp32"):
            sums["ve_8x"][0] += sq
            sums["ve_8x"][1] += cnt
        elif low.endswith(".mlp.stiefel_up_real"):
            sums["stiefel_up"][0] += sq
            sums["stiefel_up"][1] += cnt
    return {f"{nm}_rms": round(math.sqrt(sq / float(max(1, cnt))), 6) for nm, (sq, cnt) in sums.items()}


# ==============================================================================
# 2. Parameter Init, Bucket Routing (`w_gate_real -> real_muon`), Hoisting, & FLOPs
# ==============================================================================
def init_wave142_jax_params(cfg: Wave128JaxModelConfig, spec: Wave142Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 142 params (`P3_A` base + optional `mHC` + optional `GLU-QuadKerr` `w_gate_real`, `3` args)."""
    params = init_wave141_jax_params(cfg, spec.to_w141_spec(), seed=int(seed))
    if str(spec.mlp_mode) != "glu_quadkerr":
        return params
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_tot, bf16 = 2 * int(b109.d_c), int(b109.num_layers), bool(b109.bfloat16_weights)
    d_mlp = int(w124.mlp_real_dim)
    rng = np.random.default_rng(int(seed) + 1420)
    std_g = float(max(1, d_ri)) ** -0.5

    blocks = dict(params["blocks"])
    for idx_l in range(n_tot):
        blk = dict(blocks[str(idx_l)])
        mlp = dict(blk["mlp"])
        mlp["w_gate_real"] = _np_to_param(rng.normal(0.0, std_g, size=(d_mlp, d_ri)).astype(np.float32), bf16)
        blk["mlp"] = mlp
        blocks[str(idx_l)] = blk
    params["blocks"] = blocks
    return params


def partition_wave142_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Wave 142 routing: explicitly force `blocks.*.mlp.w_gate_real` into `real_muon` (`ANVIL2`, `2` args)."""
    buckets = partition_wave141_jax_params(params, cfg)
    for k in list(buckets.keys()):
        if k.lower().endswith(".mlp.w_gate_real"):
            buckets[k] = "real_muon"
    return buckets


def build_wave142_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave142Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 142 `ANVIL2` train state reconciling `w_gate_real -> real_muon` & cautious WD meta (`7` args)."""
    opt_state, opt_meta = build_wave141_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, spec.to_w141_spec(), muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave142_jax_params(params, model_cfg)
    flat = _flatten_params(params)
    muon_buf, muon_slow = dict(opt_state["muon_buf"]), dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        if b_new == "real_muon" and p not in muon_buf:
            arr = flat[p]
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            z = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
            muon_buf[p] = z
            muon_slow[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "muon_buf_slow": muon_slow, "adam_m": adam_m, "adam_v": adam_v,
    }
    return out_state, {
        **opt_meta,
        "buckets": new_bkts,
        "anvil_wd_mult": float(spec.anvil_wd_mult),
        "adamw_table_wd": float(spec.adamw_table_wd),
    }


def prepare_wave142_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 142 step weights including optional `GLU-QuadKerr` `w_gate_real` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave141_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    blocks_out = dict(out["blocks"])
    for k_b, blk_p in params["blocks"].items():
        if "w_gate_real" in blk_p["mlp"]:
            bh = dict(blocks_out[k_b])
            mlp_h = dict(bh["mlp"])
            mlp_h["w_gate_real"] = blk_p["mlp"]["w_gate_real"].astype(work_dt)
            bh["mlp"] = mlp_h
            blocks_out[k_b] = bh
    out["blocks"] = blocks_out
    return out


def compute_wave142_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave142Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 142 dual FLOPs audit (`exact_strat_ht` & `all_in`) with exact 3-matrix `GLU-QuadKerr` accounting (`4` args)."""
    f_base = compute_wave141_per_component_flops_per_token(cfg, spec.to_w141_spec(), int(seq_len), int(batch_tokens))
    if str(spec.mlp_mode) != "glu_quadkerr":
        return {**f_base, "glu_gate_fb_flops_per_tok": 0.0}
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l, d_mlp = 2 * int(b109.d_c), int(b109.num_layers), int(w124.mlp_real_dim)
    glu_fwd = float(n_l) * 2.0 * float(d_ri * d_mlp)
    glu_fb = 3.0 * glu_fwd
    return {
        **f_base,
        "model_flops_per_tok": round(float(f_base["model_flops_per_tok"]) + glu_fb, 1),
        "executed_flops_per_tok": round(float(f_base["executed_flops_per_tok"]) + glu_fb, 1),
        "trunk_fwd_flops_per_tok": round(float(f_base["trunk_fwd_flops_per_tok"]) + glu_fwd, 1),
        "mlp_fb_flops_per_tok": round(float(f_base["mlp_fb_flops_per_tok"]) + glu_fb, 1),
        "glu_gate_fb_flops_per_tok": round(glu_fb, 1),
        "exact_strat_ht_flops_per_tok": round(float(f_base["exact_strat_ht_flops_per_tok"]) + glu_fb, 1),
        "total_with_mtp_flops_per_tok": round(float(f_base["total_with_mtp_flops_per_tok"]) + glu_fb, 1),
        "all_in_flops_per_tok": round(float(f_base["all_in_flops_per_tok"]) + glu_fb, 1),
    }


# ==============================================================================
# 3. Wave 142 Sublayers (`GLU-QuadKerr`, Expanded `mHC` Telemetry), Trunk, & Step
# ==============================================================================
def _mlp_sublayer_w142_jax(
    x_in: Any,
    doc_ids: Any,
    blk_w: dict[str, Any],
    resid_scale: float,
    mlp_qt: str,
) -> tuple[Any, Any]:
    """Compute `(mlp_delta, g_mlp_mean_std_2d)` supporting ungated `QuadKerr` & `1024r` `GLU-QuadKerr` (`5` args)."""
    dt = x_in.dtype
    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x_in)
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"]) if "canon_c" in blk_w else h_mlp
    u = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], mlp_qt)
    if "canon_d" in blk_w:
        u = apply_wave140_causal_canon_k4_jax(u, doc_ids, blk_w["canon_d"])
    act = _quad_kerr_jax(u, mlp_w["kerr_thresh"], dt)
    if "w_gate_real" in mlp_w:
        g_raw = linear_qt_dispatch_jax(h_m, mlp_w["w_gate_real"], mlp_qt)
        g_mlp = 2.0 * _rational_sigmoid_01_jax(g_raw.astype(jnp.float32), dt == jnp.float32)
        act = (act.astype(jnp.float32) * g_mlp).astype(dt)
        g_s = jax.lax.stop_gradient(g_mlp)
        g_st = jnp.stack((jnp.mean(g_s), jnp.std(g_s)))
    else:
        g_st = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    return resid_scale * linear_qt_dispatch_jax(act, mlp_w["w_down_real"], mlp_qt), g_st


def _block_forward_w142_single_jax(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    blk_meta: tuple[int, float, str],
) -> tuple[Any, Any, Any]:
    win_l, resid_scale, mlp_qt = blk_meta
    x_base, attn_d, g1_v = _attn_sublayer_w141_jax(x, x0, blk_w, ctx_4, cfg, win_l)
    x_mid = x_base + attn_d
    mlp_d, g_mlp_st = _mlp_sublayer_w142_jax(x_mid, ctx_4[2], blk_w, resid_scale, mlp_qt)
    l_st = jnp.concatenate((jnp.asarray([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32), g_mlp_st))
    return x_mid + mlp_d, g1_v, l_st


def _block_forward_w142_mhc_jax(
    x_pair: tuple[Any, Any],
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    blk_meta: tuple[int, float, str],
) -> tuple[tuple[Any, Any], Any, Any]:
    """Wave 142 block wrapped in `n=2` Birkhoff `mHC` returning `(x_out, g1_v, layer_stats_10d)` (`6` args)."""
    win_l, resid_scale, mlp_qt = blk_meta
    h_in_a, al_a, wpre_a, wpost_a = compute_wave141_mhc_read_and_mix_jax(x_pair, blk_w["mhc_attn"])
    _, attn_d, g1_v = _attn_sublayer_w141_jax(h_in_a, x0, blk_w, ctx_4, cfg, win_l)
    x_mid = apply_wave141_mhc_update_jax(x_pair, attn_d, al_a, wpost_a)

    h_in_m, al_m, wpre_m, wpost_m = compute_wave141_mhc_read_and_mix_jax(x_mid, blk_w["mhc_mlp"])
    mlp_d, g_mlp_st = _mlp_sublayer_w142_jax(h_in_m, ctx_4[2], blk_w, resid_scale, mlp_qt)
    x_out = apply_wave141_mhc_update_jax(x_mid, mlp_d, al_m, wpost_m)
    mhc_8 = jax.lax.stop_gradient(jnp.stack((
        jnp.mean(al_a), jnp.mean(al_m),
        jnp.mean(wpre_a[..., 0]), jnp.mean(wpre_m[..., 0]),
        jnp.mean(wpost_a[..., 0]), jnp.mean(wpost_a[..., 1]),
        jnp.mean(wpost_m[..., 0]), jnp.mean(wpost_m[..., 1]),
    )))
    return x_out, g1_v, jnp.concatenate((mhc_8, g_mlp_st))


def forward_trunk_w142_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave142Spec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any, Any, Any]]:
    """Run Wave 142 trunk returning `(xc_norm, doc_ids, ctrl, (g4, l4, g1_stats, layer_stats_10d))` (`6` args)."""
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
    use_mhc = bool(spec.enable_mhc_n2)

    n_half, enc_states = n_tot // 2, []
    g_l2 = jnp.zeros((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    lam_l2 = jnp.zeros((2,), dtype=jnp.float32)
    g1_stats_l, layer_stats_l = [], []
    x_s: Any = (x0, x0) if use_mhc else x0

    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            if use_mhc:
                x_s = tuple(
                    apply_su2_cayley_mirror_skip_jax(xs_i, ex_i, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip)
                    if use_su2 else (xs_i + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * ex_i)
                    for xs_i, ex_i in zip(x_s, enc_x)
                )
            else:
                x_s = apply_su2_cayley_mirror_skip_jax(x_s, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x_s + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x_s = tuple(_psi0_highway_jax(xs_i, x0_unit, theta_x0[idx_l]) for xs_i in x_s) if use_mhc else _psi0_highway_jax(x_s, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        if use_mhc:
            def _blk_mhc(xp: tuple[Any, Any], x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[tuple[Any, Any], Any, Any]:
                return _block_forward_w142_mhc_jax(xp, x0_i, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

            x_s, g1_v, l_st = jax.checkpoint(_blk_mhc)(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_mhc(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            def _blk_s(x_i: Any, x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any]:
                return _block_forward_w142_single_jax(x_i, x0_i, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

            x_s, g1_v, l_st = jax.checkpoint(_blk_s)(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_s(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)

        g1_f = jax.lax.stop_gradient(g1_v.astype(jnp.float32))
        g1_stats_l.append(jnp.stack((jnp.mean(g1_f), jnp.std(g1_f), jnp.min(g1_f), jnp.max(g1_f))))
        layer_stats_l.append(l_st)

        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            if use_mhc:
                x0_upd, g_l2, lam_l2, _ = apply_wave140_l2_engram_inject_jax(
                    x_s[0], sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), (dims_l2, w_x0, True)
                )
                x_s = (x0_upd, x_s[1])
            else:
                x_s, g_l2, lam_l2, _ = apply_wave140_l2_engram_inject_jax(
                    x_s, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), (dims_l2, w_x0, True)
                )
        if idx_l < n_half:
            enc_states.append(x_s)

    if use_mhc:
        wf_r = _rational_sigmoid_01_jax(hoisted_w["mhc_out_w"].astype(jnp.float32), dt == jnp.float32)
        wf = wf_r / jnp.maximum(wf_r[0] + wf_r[1], WAVE141_MHC_NORM_EPS)
        x_fin = wf[0].astype(dt) * x_s[0] + wf[1].astype(dt) * x_s[1]
    else:
        x_fin = x_s

    h_f = _complex_rms_norm_jax(x_fin).astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    return xc_norm, doc_ids, (row_scale, row_detune), (jnp.concatenate((g_x0, g_l2), axis=-1), jnp.concatenate((lam_x0, lam_l2), axis=0), jnp.stack(g1_stats_l, axis=0), jnp.stack(layer_stats_l, axis=0))


def wave142_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave142Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 142 forward returning `(loss_tot, diag_vec_16)` (`8` args <= 8)."""
    tokens, targets = batch_xy
    calib_spec, spec = specs
    v134 = spec.to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), (g4, l4, g1_st, l_st10) = forward_trunk_w142_jax(hoisted_w, sp_sum, idx, cfg, spec, eval_mode)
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

    g4_s, l4_s = jax.lax.stop_gradient(g4.astype(jnp.float32)), jax.lax.stop_gradient(l4.astype(jnp.float32))
    diag16 = jnp.concatenate((
        jnp.mean(g4_s, axis=(0, 1)),
        l4_s,
        jnp.stack([
            jnp.mean(g1_st[:, 0]), jnp.mean(g1_st[:, 1]), jnp.min(g1_st[:, 2]), jnp.max(g1_st[:, 3]),
            jnp.mean(l_st10[:, 0]), jnp.mean(l_st10[:, 1]),
            jnp.mean(l_st10[:, 8]), jnp.mean(l_st10[:, 9]),
        ]),
    ))
    return loss_tot, diag16


def _w142_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave142Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 142 step (`ANVIL2 2.5×` + dense `AdamW` cautious WD + `mHC` + `GLU-QuadKerr`, `7` args)."""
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

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave142_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave142_forward_blended_loss_from_sp_sum(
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

    table_wd = float(opt_meta.get("adamw_table_wd", WAVE142_ADAMW_TABLE_WD))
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
        wd_l = table_wd if is_wave142_adamw_cautious_wd_leaf(p) else 0.0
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


def make_wave142_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave142Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 142 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w142_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE142_ADAMW_TABLE_WD",
    "WAVE142_ANVIL_WD_MULT_1P5X",
    "WAVE142_ANVIL_WD_MULT_2P5X",
    "WAVE142_GLU_MLP_REAL_DIM",
    "WAVE142_UNGATED_MLP_REAL_DIM",
    "WAVE142_VALID_MLP_MODES",
    "Wave142Spec",
    "apply_wave142_adamw_cautious_wd_leaf_jax",
    "build_wave142_jax_train_state",
    "compute_wave142_param_rms_breakdown",
    "compute_wave142_per_component_flops_per_token",
    "forward_trunk_w142_jax",
    "init_wave142_jax_params",
    "is_wave142_adamw_cautious_wd_leaf",
    "make_wave142_jax_train_step",
    "partition_wave142_jax_params",
    "prepare_wave142_step_weights",
    "wave142_forward_blended_loss_from_sp_sum",
]
