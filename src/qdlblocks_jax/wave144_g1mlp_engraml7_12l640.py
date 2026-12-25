r"""Wave 144 Primitives: Zero-Init `G1-MLP` (`r=16`), Contextualized `Engram-L7` Pre-Readout Injection, & `12L × 640`.

When to Use This Building Block:
- **Zero-Init `G1-MLP` (`r = 16`, `Arm S1`, `+0.74%` EF)**:
  - Keeps 100% of full ungated `1536r` (or `1024r` at `12L × 640`) `QuadKerr` MLP width (avoiding `W142 Q3`'s `1024r`
    shrink and `L0–L4` collapse) and applies a zero-initialized low-rank Gate-G4 multiplicative gate right before
    `W_down` in every layer: `g_mlp = 2.0 * rational_sigmoid_01(W_gm2 @ (W_gm1 @ h_m) + b_gm)` (`W_gm2=0, b_gm=0` so
    Step-0 `g_mlp == 1.0`, routed to `1×` `adam_lr = 4.5e-4`, `0` WD), with full per-layer `[mean, std, min, max]` logs.
- **Contextualized `Engram-L7` `4-gram -> d_ri` Pre-Readout Injection (`Arm S2`, `+0.25%` EF, Exact Iso-HBM)**:
  - Keeps all 4 disjoint `128`-lane-aligned sparse tables (`(256, 128, 128, 256)` at `768w` = `20.43 GB`, or
    `(256, 128, 128, 128)` at `640w` = `20.48 GB`), re-routing ONLY the `4-gram (128d)` table from `L2` to post-final
    layer (`L7` at `8L` / `L11` at `12L`, immediately before `flat_homodyne`):
    - `x0`: `bi + tri` (`Canon-E0`).
    - `L2`: `skip-bi` ONLY (`Canon-E2` + `N1` RMS-invariant fusion).
    - `L_last`: `4-gram (128d)` gated on final globally-contextualized `rms_norm(h_last)`, passed through `<BOS>`-masked
      zero-init `Canon-E7` (`128d`), projected across the full Born readout width via `W_e7` (`128 -> d_ri`, variance-
      preserving `N(0, 1/sqrt(128))` init so Step-0 is bit-identical `0` via zero sparse table while Step-1 gets immediate
      non-zero `4-gram` gradients, routed to `1×` `adam_lr = 4.5e-4`, `0` WD), and fused via `N1` `0`-`sqrt` RMS-invariant
      fusion right before `flat_homodyne` (`0` KV-cache perturbation).
- **`12L × 640` Deeper-Narrower Architecture (`Arm S3 Branch B`, `16.0M` Sparse Rows, `20.48 GB` Iso-HBM)**:
  - Explicit `128`-lane-aligned `640d` sparse layout `(256, 128, 128, 128)` (`0%` TPU padding) supporting `12L`,
    `d_c = 320`, `mlp = 1024r`, `12×VE`, `9:3` `SSSL W=256` (`L3, L7, L11` global), and `6` `su2_cayley` U-Net skips.

Why It Was Built & Provenance (`Wave 144` / `EXPERIMENT_PLAN_163.md` / Rules 1–9):
- Composes frozen Wave 103–143 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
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
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec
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
from qdlblocks_jax.wave135_sssl_split_gqa import _apply_one_table_sgd_wd_jax
from qdlblocks_jax.wave137_moe8_and_engram import WAVE137_ENGRAM_INJECT_AFTER_LAYER
from qdlblocks_jax.wave139_engram_fusion_and_3stage import fuse_wave139_engram_residual_jax
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    WAVE140_CANON_K,
    _apply_stage_scales_concat_jax,
    _make_w140_stage_gate,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
)
from qdlblocks_jax.wave141_canon_g1_and_mhc import (
    WAVE141_G1_BOTTLENECK_RANK,
    _attn_sublayer_w141_jax,
    compute_wave141_g1_gate_jax,
)
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (
    WAVE142_ADAMW_TABLE_WD,
    WAVE142_ANVIL_WD_MULT_2P5X,
    Wave142Spec,
    _apply_w142_anvil2_muon_updates,
    apply_wave142_adamw_cautious_wd_leaf_jax,
    build_wave142_jax_train_state,
    compute_wave142_per_component_flops_per_token,
    init_wave142_jax_params,
    partition_wave142_jax_params,
    prepare_wave142_step_weights,
)
from qdlblocks_jax.wave143_kraus2_and_minlr0 import resolve_wave143_adamw_leaf_wd

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_163.md Section 2
# ==============================================================================
WAVE144_G1_MLP_RANK: int = 16
WAVE144_ENGRAM4_DIMS_768: tuple[int, int, int, int] = (256, 128, 128, 256)
WAVE144_ENGRAM4_DIMS_640: tuple[int, int, int, int] = (256, 128, 128, 128)


@dataclass(frozen=True)
class Wave144Spec:
    """Immutable Wave 144 architecture spec (`G1-MLP r=16`, `Engram-L7`, & locked `Q1` CWD, `6` fields <= 8)."""

    enable_g1_mlp: bool = False
    g1_mlp_rank: int = WAVE144_G1_MLP_RANK
    enable_engram_l7: bool = False
    anvil_wd_mult: float = WAVE142_ANVIL_WD_MULT_2P5X
    vocab_wd: float = WAVE142_ADAMW_TABLE_WD
    phase_wd: float = WAVE142_ADAMW_TABLE_WD

    def __post_init__(self) -> None:
        if int(self.g1_mlp_rank) <= 0:
            raise ValueError("g1_mlp_rank must be > 0")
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
# 1. `128`-Lane-Aligned Sparse Layout (`768d` & `640d`) & `Engram-L2/L7` Primitives
# ==============================================================================
def resolve_wave144_engram4_dims(d_ri: int) -> tuple[int, int, int, int]:
    """Return TPU `128`-lane-aligned `(bi, tri, 4g, skip)` widths at `768d` & `640d` (equal quarters for tiny tests)."""
    if int(d_ri) == 768:
        return WAVE144_ENGRAM4_DIMS_768
    if int(d_ri) == 640:
        return WAVE144_ENGRAM4_DIMS_640
    q = int(d_ri) // 4
    return (q, q, q, int(d_ri) - 3 * q)


def apply_wave144_4order_sparse_sgd_jax(
    sparse_table: tuple[Any, ...],
    hs_all: tuple[Any, ...],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
    wd_clip: tuple[float, float],
) -> tuple[tuple[Any, ...], Any]:
    """Shape-driven zero-state indexed SGD supporting BOTH `768d (256,128,128,256)` & `640d (256,128,128,128)` (`6` args)."""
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


def init_wave144_sparse_table(cfg: Wave128JaxModelConfig) -> tuple[Any, ...]:
    """Allocate `128`-lane-aligned 4-order BF16 sparse tables (`20.43 GB` @ `768w`, `20.48 GB` @ `640w`, `1` arg)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    rows = max(1, int(cfg.sparse_rows))
    dims = resolve_wave144_engram4_dims(d_ri)
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return tuple(jnp.zeros((rows, int(w)), dtype=dt) for w in dims)
    return tuple(np.zeros((rows, int(w)), dtype=np.float32) for w in dims)


def apply_wave144_l2_skip_only_inject_jax(
    x: Any,
    sp_skip_raw: Any,
    doc_ids: Any,
    l2_w: tuple[dict[str, Any], Any | None],
    c_start: int,
    prev_canon_e: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Inject `skip-bi` ONLY at `L2` (`Canon-E2` + `N1` RMS-invariant fusion) when `4g` moves to `L_last` (`6` args)."""
    gate_w, canon_e_w = l2_w
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_sk, g_sk, lam_sk = compute_wave140_stage_gate_jax(h_ctx, gate_w)
    sp_pre = sc_sk.astype(dt) * sp_skip_raw.astype(dt)
    sp_mid = apply_wave140_causal_canon_k4_jax(sp_pre, doc_ids, canon_e_w, prev_canon_e) if canon_e_w is not None else sp_pre
    sp_full = jnp.concatenate((jnp.zeros(sp_mid.shape[:-1] + (int(c_start),), dtype=dt), sp_mid), axis=-1)
    return fuse_wave139_engram_residual_jax(x, sp_full, True), g_sk, lam_sk, sp_pre


def apply_wave144_l7_engram_inject_jax(
    x: Any,
    sp_4g_raw: Any,
    doc_ids: Any,
    l7_w: dict[str, Any],
    prev_canon_e7: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Contextualized post-final-layer `4g (128d) -> d_ri` pre-readout injection (`N1` `0`-`sqrt` fusion, `5` args).

    Step-0 identity: `sp_4g_raw == 0` -> `sp_l7_full == 0` -> `rms_norm(x + 0) * sg(rms(x)) == x`.
    Step-1 gradient: `proj_w` is `N(0, 1/sqrt(w_4g))` so `4-gram` rows receive non-zero gradient immediately.
    """
    dt = x.dtype
    h_ctx = _complex_rms_norm_jax(x)
    sc_4g, g_4g, lam_4g = compute_wave140_stage_gate_jax(h_ctx, l7_w["gate"])
    sp_pre = sc_4g.astype(dt) * sp_4g_raw.astype(dt)
    sp_conv = apply_wave140_causal_canon_k4_jax(sp_pre, doc_ids, l7_w["canon_e7"], prev_canon_e7)
    sp_full = _jmm(sp_conv.astype(l7_w["proj_w"].dtype), l7_w["proj_w"].T).astype(dt)
    return fuse_wave139_engram_residual_jax(x, sp_full, True), g_4g, lam_4g, sp_pre


# ==============================================================================
# 2. Parameter Init, `1×` LR Routing, Hoisting, & Exact Dual EF FLOP Audit
# ==============================================================================
def init_wave144_jax_params(cfg: Wave128JaxModelConfig, spec: Wave144Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 144 params (`W142 Q1` base + `640d`/`768d` dims + optional `G1-MLP` & `Engram-L7`, `3` args)."""
    params = init_wave142_jax_params(cfg, spec.to_w142_spec(), seed=int(seed))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_c, n_tot, bf16 = int(b109.d_c), int(b109.num_layers), bool(b109.bfloat16_weights)
    d_ri, d_mlp = 2 * d_c, int(w124.mlp_real_dim)
    dims = resolve_wave144_engram4_dims(d_ri)
    w_x0, w_4g, w_skip = int(dims[0] + dims[1]), int(dims[2]), int(dims[3])
    rng = np.random.default_rng(int(seed) + 1440)

    # Ensure Canon-E0 / Canon-E match `resolve_wave144_engram4_dims(d_ri)` (critical at d_ri=640!)
    params["canon_e0"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_x0), dtype=np.float32), False)
    if bool(spec.enable_engram_l7):
        params["engram_l2_gate"] = _make_w140_stage_gate(d_ri, 1, bf16)
        params["canon_e"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_skip), dtype=np.float32), False)
        params["engram_l7_gate"] = _make_w140_stage_gate(d_ri, 1, bf16)
        params["canon_e7"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_4g), dtype=np.float32), False)
        std_e7 = 1.0 / math.sqrt(float(max(1, w_4g)))
        params["engram_l7_proj"] = _np_to_param(rng.normal(0.0, std_e7, size=(d_ri, w_4g)).astype(np.float32), bf16)
    else:
        params["canon_e"] = _np_to_param(np.zeros((WAVE140_CANON_K, w_4g + w_skip), dtype=np.float32), False)

    if bool(spec.enable_g1_mlp):
        r_m = int(spec.g1_mlp_rank)
        std_1 = 1.0 / math.sqrt(float(max(1, d_ri)))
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


def partition_wave144_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route `g1_mlp.*`, `engram_l7_gate.*`, `canon_e7`, & `engram_l7_proj` -> `sparse_gate_proj` (`1×` LR, `0` WD)."""
    buckets = partition_wave142_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if ".g1_mlp." in low or low.startswith("engram_l7_gate.") or low in ("canon_e7", "engram_l7_proj"):
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave144_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave144Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 144 `ANVIL2` train state reconciling `g1_mlp`, `engram_l7`, & `640d` shapes (`7` args)."""
    opt_state, opt_meta = build_wave142_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, spec.to_w142_spec(), muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave144_jax_params(params, model_cfg)
    flat = _flatten_params(params)
    muon_buf, muon_slow = dict(opt_state["muon_buf"]), dict(opt_state["muon_buf_slow"])
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        if b_new == "sparse_gate_proj":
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
    return out_state, {
        **opt_meta,
        "buckets": new_bkts,
        "anvil_wd_mult": float(spec.anvil_wd_mult),
        "vocab_wd": float(spec.vocab_wd),
        "phase_wd": float(spec.phase_wd),
    }


def prepare_wave144_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 144 step weights including optional `g1_mlp` and `engram_l7` (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave142_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "engram_l7_gate" in params and "engram_l7_proj" in params:
        g7 = params["engram_l7_gate"]
        out["engram_l7"] = {
            "gate": {
                "weight": g7["weight"].astype(work_dt),
                "bias": g7["bias"].astype(jnp.float32),
                "in_lambda": g7["in_lambda"].astype(jnp.float32),
            },
            "canon_e7": params["canon_e7"].astype(jnp.float32),
            "proj_w": params["engram_l7_proj"].astype(work_dt),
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


def compute_wave144_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave144Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 144 dual FLOPs audit (`exact_strat_ht` & `all_in`) including `G1-MLP` & `Engram-L7` (`4` args)."""
    f_base = compute_wave142_per_component_flops_per_token(cfg, spec.to_w142_spec(), int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_c, n_l, d_mlp = int(b109.d_c), int(b109.num_layers), int(w124.mlp_real_dim)
    d_ri = 2 * d_c
    dims = resolve_wave144_engram4_dims(d_ri)
    w_4g = int(dims[2])
    g1_mlp_fb = (float(n_l) * 3.0 * 2.0 * float(d_ri * int(spec.g1_mlp_rank) + int(spec.g1_mlp_rank) * d_mlp)) if bool(spec.enable_g1_mlp) else 0.0
    engram_l7_fb = (3.0 * 2.0 * float(w_4g * d_ri)) if bool(spec.enable_engram_l7) else 0.0
    extra = g1_mlp_fb + engram_l7_fb
    return {
        **f_base,
        "g1_mlp_fb_flops_per_tok": round(g1_mlp_fb, 1),
        "engram_l7_fb_flops_per_tok": round(engram_l7_fb, 1),
        "exact_strat_ht_flops_per_tok": round(float(f_base["exact_strat_ht_flops_per_tok"]) + extra, 1),
        "total_with_mtp_flops_per_tok": round(float(f_base["total_with_mtp_flops_per_tok"]) + extra, 1),
        "all_in_flops_per_tok": round(float(f_base["all_in_flops_per_tok"]) + extra, 1),
    }


# ==============================================================================
# 3. Wave 144 Trunk (`G1-MLP` + `Engram-L7` + `12L × 640`), Loss, & Donated Step
# ==============================================================================
def _mlp_sublayer_w144_jax(
    x_in: Any,
    doc_ids: Any,
    blk_w: dict[str, Any],
    resid_scale: float,
    mlp_qt: str,
) -> tuple[Any, Any]:
    dt = x_in.dtype
    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x_in)
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"]) if "canon_c" in blk_w else h_mlp
    u = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], mlp_qt)
    if "canon_d" in blk_w:
        u = apply_wave140_causal_canon_k4_jax(u, doc_ids, blk_w["canon_d"])
    act = _quad_kerr_jax(u, mlp_w["kerr_thresh"], dt)
    if "g1_mlp" in blk_w:
        g_m = compute_wave141_g1_gate_jax(h_m, blk_w["g1_mlp"])
        act = act * g_m.astype(dt)
    else:
        g_m = jnp.ones((1,), dtype=jnp.float32)
    return resid_scale * linear_qt_dispatch_jax(act, mlp_w["w_down_real"], mlp_qt), g_m


def forward_trunk_w144_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave144Spec,
    eval_mode: bool,
) -> tuple[Any, Any, Any, tuple[Any, Any], tuple[Any, Any, Any, Any]]:
    """Run Wave 144 trunk returning `(h_f, xc_norm, doc_ids, ctrl, (g4, l4, g1_st, g1m_st))` (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_ri = 2 * d_c
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    dims = resolve_wave144_engram4_dims(d_ri)
    dims_x0, dims_l2 = dims[:2], dims[2:]
    w_x0, w_4g = int(sum(dims_x0)), int(dims[2])
    use_l7 = bool(spec.enable_engram_l7) and ("engram_l7" in hoisted_w)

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

        if idx_l == inj_l2 and "engram_l2_gate" in hoisted_w:
            if use_l7:
                x_s, g_sk_only, lam_sk_only, _ = apply_wave144_l2_skip_only_inject_jax(
                    x_s, sp_sum[..., w_x0 + w_4g :], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), w_x0 + w_4g
                )
            else:
                x_s, g_l2, lam_l2, _ = apply_wave140_l2_engram_inject_jax(
                    x_s, sp_sum[..., w_x0:], doc_ids, (hoisted_w["engram_l2_gate"], hoisted_w.get("canon_e")), (dims_l2, w_x0, True)
                )
        if idx_l < n_half:
            enc_states.append(x_s)

    if use_l7:
        x_s, g_4g_l7, lam_4g_l7, _ = apply_wave144_l7_engram_inject_jax(
            x_s, sp_sum[..., w_x0 : w_x0 + w_4g], doc_ids, hoisted_w["engram_l7"]
        )
        g_l2 = jnp.concatenate((g_4g_l7, g_sk_only), axis=-1)
        lam_l2 = jnp.concatenate((lam_4g_l7, lam_sk_only), axis=0)

    h_f = _complex_rms_norm_jax(x_s).astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    return h_f, xc_norm, doc_ids, (row_scale, row_detune), (
        jnp.concatenate((g_x0, g_l2), axis=-1),
        jnp.concatenate((lam_x0, lam_l2), axis=0),
        jnp.stack(g1_stats_l, axis=0),
        jnp.stack(g1m_stats_l, axis=0),
    )


def wave144_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave144Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 144 forward returning `(loss_tot, diag_vec_16)` (`flat_homodyne` + `4H CPLM` + `Walsh-128`, `8` args)."""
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

    _, xc_norm, doc_ids, (row_scale, row_detune), (g4, l4, g1_st, g1m_st) = forward_trunk_w144_jax(
        hoisted_w, sp_sum, idx, cfg, spec, eval_mode
    )
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    samp_meta = (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult))

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134), samp_meta,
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
        jnp.mean(g4_s, axis=(0, 1)), l4_s,
        jnp.stack([jnp.mean(g1_st[:, 0]), jnp.mean(g1_st[:, 1]), jnp.min(g1_st[:, 2]), jnp.max(g1_st[:, 3])]),
        jnp.stack([jnp.mean(g1m_st[:, 0]), jnp.mean(g1m_st[:, 1]), jnp.min(g1m_st[:, 2]), jnp.max(g1m_st[:, 3])]),
    ))
    return loss_tot, diag16


def _w144_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave144Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 144 donated step (`G1-MLP`, `Engram-L7`, `12L × 640`, & locked `Q1` CWD, `7` args)."""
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

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave144_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave144_forward_blended_loss_from_sp_sum(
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


def make_wave144_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave144Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 144 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w144_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step
