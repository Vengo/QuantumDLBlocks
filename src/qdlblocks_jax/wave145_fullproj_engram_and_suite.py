r"""Wave 145 Suite Primitives: Full-`768d` 3-Depth Engram (`T1`), `8H Canon-CPLM + Walsh-m4` (`T2`), & `T3` Stacking.

When to Use This Building Block:
- **Full-`768d` Projected 3-Depth Engram (`engram_mode="fullproj_3depth"`, `Arm T1`, `+1.24%` EF, Exact `20.43 GB` Iso-HBM)**:
  - Preserves the exact `13.3M × (256, 128, 128, 256)` (`20.43 GB`, `0%` TPU padding) 4-order table and scales `W144 S2`'s
    full-`768d` projection + `Canon-E` + `N1` RMS-invariant fusion across all 3 depths:
    - `x0`: `bi (256d)` -> `Canon-E0 (256d)` -> `W_e0 (256 -> 768)` -> add to `x0_base` before `rms_norm`.
    - `L2`: `skip-bi (256d)` -> `Canon-E2 (256d)` -> `W_e2 (256 -> 768)` -> `N1` RMS-invariant fusion.
    - `L7` (pre-readout, `0` KV-cache perturbation): `tri (128d) + 4g (128d)` (independent `in_lam` & per-token gates
      conditioned on `rms_norm(h_L7)`) -> `Canon-E7 (256d)` -> `W_e7 (256 -> 768)` -> `N1` RMS-invariant fusion.
- **Unified Wave 145 Spec & Donated Step (`Wave145Spec`, `make_wave145_jax_train_step`)**:
  - Composes `engram_mode ∈ {"s2_l7_4g", "fullproj_3depth"}`, `cplm_num_heads ∈ {4, 8}`, `enable_canon_cplm`,
    `walsh_max_order ∈ {3, 4}`, `enable_g1_mlp` (`W144 S1`), and `enable_born_sharpness` (`Arm T3 Branch B`) with
    locked `W142 Q1` CWD (`2.5×` `ANVIL2` + `0.02` dense `AdamW` tables) and `1×` `4.5e-4` (`0` WD) on all new leaves.

Why It Was Built & Provenance (`Wave 145` / `EXPERIMENT_PLAN_164.md` / Rules 1–9):
- Composes frozen Wave 103–144 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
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
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_DIM,
    WAVE131_COPY_GAMMA_RAW_INIT,
    WAVE131_COPY_GATE_BIAS_INIT,
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_COPY_VAC_RAW_INIT,
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
)
from qdlblocks_jax.wave132_768w_kraus_bath import _semi_ortho_np
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    WAVE133_PURITY_C_RAW_INIT,
    WAVE133_WALSH_A1_RAW_INIT,
    WAVE133_WALSH_A2_RAW_INIT,
    WAVE133_WALSH_A3_RAW_INIT,
    WAVE133_WALSH_VAC_RAW_INIT,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import _to_w131_spec_for_w134
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave139_engram_fusion_and_3stage import fuse_wave139_engram_residual_jax
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    WAVE140_CANON_K,
    _apply_stage_scales_concat_jax,
    _make_w140_stage_gate,
    apply_wave140_causal_canon_k4_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import _attn_sublayer_w141_jax
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (
    WAVE142_ADAMW_TABLE_WD,
    WAVE142_ANVIL_WD_MULT_2P5X,
    _apply_w142_anvil2_muon_updates,
    apply_wave142_adamw_cautious_wd_leaf_jax,
)
from qdlblocks_jax.wave143_kraus2_and_minlr0 import resolve_wave143_adamw_leaf_wd
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import (
    WAVE144_G1_MLP_RANK,
    Wave144Spec,
    _mlp_sublayer_w144_jax,
    apply_wave144_4order_sparse_sgd_jax,
    apply_wave144_l2_skip_only_inject_jax,
    apply_wave144_l7_engram_inject_jax,
    build_wave144_jax_train_state,
    compute_wave144_per_component_flops_per_token,
    init_wave144_jax_params,
    partition_wave144_jax_params,
    prepare_wave144_step_weights,
    resolve_wave144_engram4_dims,
)
from qdlblocks_jax.wave145_cplm8_and_sharp_born import (
    WAVE145_SHARP_BIAS_INIT,
    WAVE145_WALSH_A_RAW_INIT_M4,
    compute_wave145_born_sharpness_gamma_jax,
    compute_wave145_cplm_qk_and_gates_jax,
    compute_wave145_flat_per_tok_nll_and_prob,
    compute_wave145_full_copy_probs_jax,
    resolve_wave145_copy_shifts,
)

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
WAVE145_VALID_ENGRAM_MODES: tuple[str, ...] = ("s2_l7_4g", "fullproj_3depth")
WAVE145_VALID_CPLM_HEADS: tuple[int, ...] = (4, 8)
WAVE145_VALID_WALSH_ORDERS: tuple[int, ...] = (3, 4)


@dataclass(frozen=True)
class Wave145Spec:
    """Immutable Wave 145 architecture spec (`T1` 3-depth Engram, `T2` 8H Canon-CPLM + Walsh-m4, `T3`, `7` fields <= 8)."""

    engram_mode: str = "s2_l7_4g"
    cplm_num_heads: int = 4
    enable_canon_cplm: bool = False
    walsh_max_order: int = 3
    enable_g1_mlp: bool = False
    g1_mlp_rank: int = WAVE144_G1_MLP_RANK
    enable_born_sharpness: bool = False

    def __post_init__(self) -> None:
        if str(self.engram_mode) not in WAVE145_VALID_ENGRAM_MODES:
            raise ValueError(f"Unsupported engram_mode={self.engram_mode!r}; expected {WAVE145_VALID_ENGRAM_MODES}")
        if int(self.cplm_num_heads) not in WAVE145_VALID_CPLM_HEADS:
            raise ValueError(f"Unsupported cplm_num_heads={self.cplm_num_heads!r}; expected {WAVE145_VALID_CPLM_HEADS}")
        if int(self.walsh_max_order) not in WAVE145_VALID_WALSH_ORDERS:
            raise ValueError(f"Unsupported walsh_max_order={self.walsh_max_order!r}; expected {WAVE145_VALID_WALSH_ORDERS}")
        if int(self.g1_mlp_rank) <= 0:
            raise ValueError("g1_mlp_rank must be > 0")

    def to_w144_spec(self) -> Wave144Spec:
        return Wave144Spec(
            enable_g1_mlp=bool(self.enable_g1_mlp),
            g1_mlp_rank=int(self.g1_mlp_rank),
            enable_engram_l7=True,
            anvil_wd_mult=WAVE142_ANVIL_WD_MULT_2P5X,
            vocab_wd=WAVE142_ADAMW_TABLE_WD,
            phase_wd=WAVE142_ADAMW_TABLE_WD,
        )

    @property
    def copy_shifts(self) -> tuple[int, ...]:
        return resolve_wave145_copy_shifts(int(self.cplm_num_heads))


# ==============================================================================
# 1. Full-`768d` Projected 3-Depth Engram Primitives (`x0`, `L2`, `L7`)
# ==============================================================================
def apply_wave145_x0_proj_inject_jax(
    x0_base: Any,
    sp_bi_raw: Any,
    doc_ids: Any,
    x0_w: dict[str, Any],
    prev_canon_e0: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """`x0` full-width projected bigram injection: `bi(256)->Canon-E0->W_e0(256->768)->rms_norm` (`5` args)."""
    dt = x0_base.dtype
    sc_bi, g_bi, lam_bi = compute_wave140_stage_gate_jax(x0_base, x0_w["gate"])
    sp_pre = sc_bi.astype(dt) * sp_bi_raw.astype(dt)
    sp_conv = apply_wave140_causal_canon_k4_jax(sp_pre, doc_ids, x0_w["canon_e0"], prev_canon_e0)
    sp_full = _jmm(sp_conv.astype(x0_w["proj_w"].dtype), x0_w["proj_w"].T).astype(dt)
    return _complex_rms_norm_jax(x0_base + sp_full), g_bi, lam_bi, sp_pre


def apply_wave145_l2_proj_inject_jax(
    x: Any,
    sp_skip_raw: Any,
    doc_ids: Any,
    l2_w: dict[str, Any],
    prev_canon_e2: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """`L2` full-width projected skip-bi injection: `skip(256)->Canon-E2->W_e2(256->768)->N1 fusion` (`5` args)."""
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_sk, g_sk, lam_sk = compute_wave140_stage_gate_jax(h_ctx, l2_w["gate"])
    sp_pre = sc_sk.astype(dt) * sp_skip_raw.astype(dt)
    sp_conv = apply_wave140_causal_canon_k4_jax(sp_pre, doc_ids, l2_w["canon_e"], prev_canon_e2)
    sp_full = _jmm(sp_conv.astype(l2_w["proj_w"].dtype), l2_w["proj_w"].T).astype(dt)
    return fuse_wave139_engram_residual_jax(x, sp_full, True), g_sk, lam_sk, sp_pre


def apply_wave145_l7_tri4g_proj_inject_jax(
    x: Any,
    sp_tri4g_raw: Any,
    doc_ids: Any,
    l7_w: dict[str, Any],
    dims_tri4g: tuple[int, int],
    prev_canon_e7: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """`L7` full-width projected `tri+4g` injection: `(128+128)->Canon-E7(256)->W_e7(256->768)->N1 fusion` (`6` args)."""
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_l7, g_l7, lam_l7 = compute_wave140_stage_gate_jax(h_ctx, l7_w["gate"])
    sp_pre = _apply_stage_scales_concat_jax(sp_tri4g_raw, sc_l7, dims_tri4g, dt)
    sp_conv = apply_wave140_causal_canon_k4_jax(sp_pre, doc_ids, l7_w["canon_e7"], prev_canon_e7)
    sp_full = _jmm(sp_conv.astype(l7_w["proj_w"].dtype), l7_w["proj_w"].T).astype(dt)
    return fuse_wave139_engram_residual_jax(x, sp_full, True), g_l7, lam_l7, sp_pre


# ==============================================================================
# 2. Parameter Init, `1×` LR Routing, Train State, Hoisting, & Exact Dual EF Audit
# ==============================================================================
def init_wave145_jax_params(cfg: Wave128JaxModelConfig, spec: Wave145Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 145 params (`S2` anchor + `T1` 3-depth projections, `T2` `8H Canon-CPLM + m4`, `T3` sharpness)."""
    params = init_wave144_jax_params(cfg, spec.to_w144_spec(), seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, bf16 = 2 * int(b109.d_c), bool(b109.bfloat16_weights)
    w_bi, w_tri, w_4g, w_skip = resolve_wave144_engram4_dims(d_ri)
    rng = np.random.default_rng(int(seed) + 1450)

    if str(spec.engram_mode) == "fullproj_3depth":
        params["sparse_gate"] = _make_w140_stage_gate(d_ri, 1, bf16)
        params["canon_e0"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_bi), dtype=np.float32), False)
        params["engram_x0_proj"] = _np_to_param(rng.normal(0.0, 1.0 / math.sqrt(float(max(1, w_bi))), size=(d_ri, w_bi)).astype(np.float32), bf16)
        params["engram_l2_gate"] = _make_w140_stage_gate(d_ri, 1, bf16)
        params["canon_e"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_skip), dtype=np.float32), False)
        params["engram_l2_proj"] = _np_to_param(rng.normal(0.0, 1.0 / math.sqrt(float(max(1, w_skip))), size=(d_ri, w_skip)).astype(np.float32), bf16)
        w_l7 = w_tri + w_4g
        params["engram_l7_gate"] = _make_w140_stage_gate(d_ri, 2, bf16)
        params["canon_e7"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_l7), dtype=np.float32), False)
        params["engram_l7_proj"] = _np_to_param(rng.normal(0.0, 1.0 / math.sqrt(float(max(1, w_l7))), size=(d_ri, w_l7)).astype(np.float32), bf16)

    h_cp = int(spec.cplm_num_heads)
    d_cp = WAVE131_COPY_DIM
    cp = dict(params["copy_head"])
    if h_cp != 4:
        q_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
        k_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
        cp["q_copy_proj"] = _np_to_param(q_blocks, bf16)
        cp["k_copy_proj"] = _np_to_param(k_blocks, bf16)
        cp["copy_gate_proj"] = _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)
        cp["copy_gate_bias"] = _np_to_param(np.array(WAVE131_COPY_GATE_BIAS_INIT, dtype=np.float32), False)
        cp["copy_vac_raw"] = _np_to_param(np.full((h_cp,), WAVE131_COPY_VAC_RAW_INIT, dtype=np.float32), False)
        cp["copy_gamma_raw"] = _np_to_param(np.full((h_cp,), WAVE131_COPY_GAMMA_RAW_INIT, dtype=np.float32), False)
        cp["copy_head_mix_proj"] = _np_to_param(np.zeros((h_cp + 1, d_ri), dtype=np.float32), bf16)
        cp["copy_head_mix_bias"] = _np_to_param(np.zeros((h_cp + 1,), dtype=np.float32), False)
        cp["walsh_vac_raw"] = _np_to_param(np.array(WAVE133_WALSH_VAC_RAW_INIT, dtype=np.float32), False)
        cp["purity_c_raw"] = _np_to_param(np.array(WAVE133_PURITY_C_RAW_INIT, dtype=np.float32), False)
    if bool(spec.enable_canon_cplm):
        cp["canon_cq"] = _np_to_param(np.zeros((WAVE140_CANON_K, h_cp * d_cp), dtype=np.float32), False)
        cp["canon_ck"] = _np_to_param(np.zeros((WAVE140_CANON_K, h_cp * d_cp), dtype=np.float32), False)
    if int(spec.walsh_max_order) == 4:
        cp["walsh_a_raw"] = _np_to_param(np.array(WAVE145_WALSH_A_RAW_INIT_M4, dtype=np.float32), False)
    else:
        cp["walsh_a_raw"] = _np_to_param(
            np.array([WAVE133_WALSH_A1_RAW_INIT, WAVE133_WALSH_A2_RAW_INIT, WAVE133_WALSH_A3_RAW_INIT], dtype=np.float32), False
        )
    params["copy_head"] = cp

    if bool(spec.enable_born_sharpness):
        ro = dict(params["readout"])
        ro["sharp_proj"] = {"weight": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)}
        ro["sharp_bias"] = _np_to_param(np.array(WAVE145_SHARP_BIAS_INIT, dtype=np.float32), False)
        params["readout"] = ro
    return params


def partition_wave145_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route `W_e0/e2/e7`, `Canon-Cq/Ck`, & `readout.sharp_*` -> `sparse_gate_proj` (`1×` LR, `0` WD) (`2` args)."""
    buckets = partition_wave144_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if (
            low in ("engram_x0_proj", "engram_l2_proj", "engram_l7_proj", "canon_e0", "canon_e", "canon_e7")
            or low in ("copy_head.canon_cq", "copy_head.canon_ck")
            or low in ("readout.sharp_proj.weight", "readout.sharp_bias")
        ):
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave145_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave145Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 145 `ANVIL2` train state reconciling all `T1/T2/T3` shapes & un-aliased donated buffers (`7` args)."""
    opt_state, opt_meta = build_wave144_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, spec.to_w144_spec(), muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave145_jax_params(params, model_cfg)
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf, muon_slow = dict(opt_state["muon_buf"]), dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        arr = flat[p]
        if b_new in muon_bkts:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            if p not in muon_buf or tuple(muon_buf[p].shape) != tuple(arr.shape):
                muon_buf[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros(arr.shape, dtype=arr.dtype)
                muon_slow[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros(arr.shape, dtype=arr.dtype)
        else:
            muon_buf.pop(p, None)
            muon_slow.pop(p, None)
            if p not in adam_m or tuple(adam_m[p].shape) != tuple(arr.shape):
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=jnp.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=jnp.float32)
            elif HAS_JAX and adam_m[p] is adam_v[p]:
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "muon_buf_slow": muon_slow, "adam_m": adam_m, "adam_v": adam_v,
    }
    return out_state, {**opt_meta, "buckets": new_bkts}


def prepare_wave145_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 145 step weights including optional `W_e0/W_e2`, `Canon-Cq/Ck`, & `sharp_proj/bias` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave144_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "engram_x0_proj" in params:
        out["engram_x0_proj"] = params["engram_x0_proj"].astype(work_dt)
    if "engram_l2_proj" in params:
        out["engram_l2_proj"] = params["engram_l2_proj"].astype(work_dt)
    if "sharp_proj" in params["readout"]:
        ro_out = dict(out["readout"])
        ro_out["sharp_proj_w"] = params["readout"]["sharp_proj"]["weight"].astype(work_dt)
        ro_out["sharp_bias"] = params["readout"]["sharp_bias"].astype(jnp.float32)
        out["readout"] = ro_out
    return out


def compute_wave145_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave145Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 145 dual FLOPs audit (`exact_strat_ht` & `all_in`) including `T1` 3-depth proj & `T2` `8H Canon-CPLM` (`4` args)."""
    f_base = compute_wave144_per_component_flops_per_token(cfg, spec.to_w144_spec(), int(seq_len), int(batch_tokens))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    w_bi, w_tri, w_4g, w_skip = resolve_wave144_engram4_dims(d_ri)

    # W144 S2 base already counts W_e7 (w_4g -> d_ri); fullproj_3depth adds W_e0 (w_bi) + W_e2 (w_skip) + tri into W_e7 (w_tri)
    engram_3d_delta_fb = (3.0 * 2.0 * float((w_bi + w_skip + w_tri) * d_ri)) if str(spec.engram_mode) == "fullproj_3depth" else 0.0
    h_cp = int(spec.cplm_num_heads)
    d_cp = WAVE131_COPY_DIM
    # Exact Wave 134 CPLM FLOP ruler applied to incremental heads (h_cp - 4) + Canon-Cq/Ck convs
    cplm_extra_fb = float(max(0, h_cp - 4)) * 3.0 * (4.0 * float(d_ri) * float(d_cp) + 2.0 * float(seq_len) * float(d_cp))
    canon_cplm_fb = (3.0 * 2.0 * float(WAVE140_CANON_K) * float(2 * h_cp * d_cp)) if bool(spec.enable_canon_cplm) else 0.0
    extra = engram_3d_delta_fb + cplm_extra_fb + canon_cplm_fb
    return {
        **f_base,
        "engram_3depth_delta_fb_flops_per_tok": round(engram_3d_delta_fb, 1),
        "cplm_8h_delta_fb_flops_per_tok": round(cplm_extra_fb, 1),
        "canon_cplm_fb_flops_per_tok": round(canon_cplm_fb, 1),
        "exact_strat_ht_flops_per_tok": round(float(f_base["exact_strat_ht_flops_per_tok"]) + extra, 1),
        "total_with_mtp_flops_per_tok": round(float(f_base["total_with_mtp_flops_per_tok"]) + extra, 1),
        "all_in_flops_per_tok": round(float(f_base["all_in_flops_per_tok"]) + extra, 1),
    }


# ==============================================================================
# 3. Wave 145 Trunk, Blended Loss, & Donated Training Step
# ==============================================================================
def forward_trunk_w145_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave145Spec,
    eval_mode: bool,
) -> tuple[Any, Any, Any, tuple[Any, Any, Any | None], tuple[Any, Any, Any, Any]]:
    """Run Wave 145 trunk returning `(h_f, xc_norm, doc_ids, (s, d, g_sharp), (g4, l4, g1_st, g1m_st))` (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    w_bi, w_tri, w_4g, w_skip = resolve_wave144_engram4_dims(d_ri)
    w_x0 = w_bi + w_tri
    is_3d = str(spec.engram_mode) == "fullproj_3depth"

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    if is_3d:
        x0_pack = {"gate": hoisted_w["sparse_gate"], "canon_e0": hoisted_w["canon_e0"], "proj_w": hoisted_w["engram_x0_proj"]}
        x0, g_bi, lam_bi, _ = apply_wave145_x0_proj_inject_jax(x0_base, sp_sum[..., :w_bi], doc_ids, x0_pack)
    else:
        sc_x0, g_x0, lam_x0 = compute_wave140_stage_gate_jax(x0_base, hoisted_w["sparse_gate"])
        sp_x0_lo = _apply_stage_scales_concat_jax(sp_sum[..., :w_x0], sc_x0, (w_bi, w_tri), dt)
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
    g_sk_only = jnp.zeros((idx.shape[0], idx.shape[1], 1), dtype=jnp.float32)
    lam_sk_only = jnp.zeros((1,), dtype=jnp.float32)
    g1_stats_l, g1m_stats_l, x_s = [], [], x0

    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x_s = apply_su2_cayley_mirror_skip_jax(x_s, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x_s + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x_s = _psi0_highway_jax(x_s, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk(x_i: Any, x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any]:
            xb, ad, g1_v = _attn_sublayer_w141_jax(x_i, x0_i, bw, (c4, s4, d_id, v_l), cfg, win_l)
            xm = xb + ad
            md, gm_v = _mlp_sublayer_w144_jax(xm, d_id, bw, float(b109.resid_scale), eff_mlp_qt)
            return xm + md, g1_v, gm_v

        blk_w = hoisted_w["blocks"][str(idx_l)]
        x_s, g1_v, gm_v = jax.checkpoint(_blk)(x_s, x0, blk_w, cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk(x_s, x0, blk_w, cos_4d, sin_4d, doc_ids, ve_l)
        g1_f = jax.lax.stop_gradient(g1_v.astype(jnp.float32))
        gm_f = jax.lax.stop_gradient(gm_v.astype(jnp.float32))
        g1_stats_l.append(jnp.stack((jnp.mean(g1_f), jnp.std(g1_f), jnp.min(g1_f), jnp.max(g1_f))))
        g1m_stats_l.append(jnp.stack((jnp.mean(gm_f), jnp.std(gm_f), jnp.min(gm_f), jnp.max(gm_f))))

        if idx_l == inj_l2:
            if is_3d:
                l2_pack = {"gate": hoisted_w["engram_l2_gate"], "canon_e": hoisted_w["canon_e"], "proj_w": hoisted_w["engram_l2_proj"]}
                x_s, g_sk_only, lam_sk_only, _ = apply_wave145_l2_proj_inject_jax(x_s, sp_sum[..., w_x0 + w_4g :], doc_ids, l2_pack)
            else:
                x_s, g_sk_only, lam_sk_only, _ = apply_wave144_l2_skip_only_inject_jax(
                    x_s, sp_sum[..., w_x0 + w_4g :], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), w_x0 + w_4g
                )
        if idx_l < n_half:
            enc_states.append(x_s)

    if is_3d:
        x_s, g_l7_2, lam_l7_2, _ = apply_wave145_l7_tri4g_proj_inject_jax(
            x_s, sp_sum[..., w_bi : w_x0 + w_4g], doc_ids, hoisted_w["engram_l7"], (w_tri, w_4g)
        )
        g4 = jnp.concatenate((g_bi, g_l7_2, g_sk_only), axis=-1)
        l4 = jnp.concatenate((lam_bi, lam_l7_2, lam_sk_only), axis=0)
    else:
        x_s, g_4g_l7, lam_4g_l7, _ = apply_wave144_l7_engram_inject_jax(
            x_s, sp_sum[..., w_x0 : w_x0 + w_4g], doc_ids, hoisted_w["engram_l7"]
        )
        g4 = jnp.concatenate((g_x0, g_4g_l7, g_sk_only), axis=-1)
        l4 = jnp.concatenate((lam_x0, lam_4g_l7, lam_sk_only), axis=0)

    h_f = _complex_rms_norm_jax(x_s).astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    g_sharp = compute_wave145_born_sharpness_gamma_jax(h_f, ro_h) if (bool(spec.enable_born_sharpness) and "sharp_proj_w" in ro_h) else None
    return h_f, xc_norm, doc_ids, (row_scale, row_detune, g_sharp), (g4, l4, jnp.stack(g1_stats_l, axis=0), jnp.stack(g1m_stats_l, axis=0))


def wave145_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave145Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 145 forward returning `(loss_tot, diag_vec_18)` (`8` args)."""
    tokens, targets = batch_xy
    calib_spec, spec = specs
    v134 = spec.to_w144_spec().to_w142_spec().to_w141_spec().to_w140_spec().to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    _, xc_norm, doc_ids, (row_scale, row_detune, g_sharp), (g4, l4, g1_st, g1m_st) = forward_trunk_w145_jax(
        hoisted_w, sp_sum, idx, cfg, spec, eval_mode
    )
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    samp_meta = (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult))

    nll_vocab, p_vocab_det, _ = compute_wave145_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune, g_sharp), v_valid, _to_w131_spec_for_w134(v134), samp_meta,
    )
    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave145_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], spec.copy_shifts
    )
    p_copy_tgt, g_eff, _ = compute_wave145_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], int(spec.walsh_max_order),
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
        s_m = row_scale.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        d_m = row_detune.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        gs_m = g_sharp.reshape(bsz, seq_t)[:, :-1].reshape(-1) if g_sharp is not None else None
        nll_m, _, _ = compute_wave145_flat_per_tok_nll_and_prob(
            z_m, y_t2_eff, ro_h, (s_m, d_m, gs_m), v_valid, _to_w131_spec_for_w134(v134),
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_tot + mtp_w * loss_t2

    g4_s, l4_s = jax.lax.stop_gradient(g4.astype(jnp.float32)), jax.lax.stop_gradient(l4.astype(jnp.float32))
    gs_s = jax.lax.stop_gradient(g_sharp.astype(jnp.float32)) if g_sharp is not None else jnp.zeros((1,), dtype=jnp.float32)
    diag18 = jnp.concatenate((
        jnp.mean(g4_s, axis=(0, 1)), l4_s,
        jnp.stack([jnp.mean(g1_st[:, 0]), jnp.mean(g1_st[:, 1]), jnp.min(g1_st[:, 2]), jnp.max(g1_st[:, 3])]),
        jnp.stack([jnp.mean(g1m_st[:, 0]), jnp.mean(g1m_st[:, 1]), jnp.min(g1m_st[:, 2]), jnp.max(g1m_st[:, 3])]),
        jnp.stack([jnp.mean(gs_s), jnp.std(gs_s)]),
    ))
    return loss_tot, diag18


def _w145_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave145Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 145 donated step (`T1` 3-depth Engram, `T2` 8H Canon-CPLM, & `T3`, `7` args)."""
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

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave145_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave145_forward_blended_loss_from_sp_sum(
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
    out_table, nz_frac = apply_wave144_4order_sparse_sgd_jax(sparse_table, tuple(hs_all), g_sp_all, lr_sp, ok, wd_clip)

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


def make_wave145_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave145Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 145 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w145_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE145_VALID_CPLM_HEADS",
    "WAVE145_VALID_ENGRAM_MODES",
    "WAVE145_VALID_WALSH_ORDERS",
    "Wave145Spec",
    "apply_wave145_l2_proj_inject_jax",
    "apply_wave145_l7_tri4g_proj_inject_jax",
    "apply_wave145_x0_proj_inject_jax",
    "build_wave145_jax_train_state",
    "compute_wave145_per_component_flops_per_token",
    "forward_trunk_w145_jax",
    "init_wave145_jax_params",
    "make_wave145_jax_train_step",
    "partition_wave145_jax_params",
    "prepare_wave145_step_weights",
    "wave145_forward_blended_loss_from_sp_sum",
]
