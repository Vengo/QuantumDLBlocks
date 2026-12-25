r"""Wave 141 Primitives: Full `Canon-ABCDE`, `G1` Low-Rank Elementwise Gated Attention, & `n=2` Exact Birkhoff `mHC`.

When to Use This Building Block:
- **Full Allen-Zhu `Canon-ABCDE` (`Arm P1`, `+0.22%` EF)**:
  - Extends `W140 O3_B_O1`'s winning `Canon-A/C/E2` (`-4.36m`) to **`Canon-B`** (`Q`, `K`, `V` post-linear, pre-RoPE/GQA),
    **`Canon-D`** (`1536r` post-`W_up`, pre-`QuadKerr`), and **`Canon-E0`** (`384d` gated `x0` Engram). All zero-init
    (`fp32`), `100%` Gate-G4 linear, strictly `<BOS>`-masked via `doc_ids`, routed to `1×` `adam_lr = 4.5e-4` (`0` WD).
- **NeurIPS 2025 Best Paper `G1` Low-Rank Elementwise Gated Attention (`Arm P2`, `+0.84%` EF)**:
  - `g_attn = 2.0 * rational_sigmoid_01(W_g2 @ (W_g1 @ h_a) + b_g)` with rank `r = 32` (`768 -> 32 -> 512`, `1.97 MF/tok`
    across 8 layers, `W_g2 = 0, b_g = 0` so Step-0 `g_attn == 1.0`, routed to `1×` `adam_lr = 4.5e-4`, `0` WD) applied right
    before `W_o` to suppress attention sinks with `0` new carry buffers.
- **DeepSeek `n = 2` Exact Birkhoff `mHC` Hyper-Connections (`Arm P3 Branch B`, `+0.16%` EF)**:
  - Maintains `X = (X0, X1)` (`2 × 768d`), exact `2×2` doubly-stochastic mixing `[[1-alpha, alpha], [alpha, 1-alpha]]`
    (`0` Sinkhorn iters, `0` `exp`, spectral norm `<= 1`, `b_res = -3.0` near-identity init), normalized convex read
    `w_pre`, write `w_post`, and learned convex readout combine (`0` new carry buffers, `1×` `adam_lr = 4.5e-4`).

Why It Was Built & Provenance (`Wave 141` / `EXPERIMENT_PLAN_160.md` / Rules 1–9):
- Composes frozen Wave 103–140 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf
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
from qdlblocks_jax.wave135_sssl_split_gqa import WAVE135_J1_FULL_VOCAB_TAU, is_wave135_local_gqa_layer
from qdlblocks_jax.wave137_moe8_and_engram import (
    WAVE137_ENGRAM_INJECT_AFTER_LAYER,
    compute_wave137_per_component_flops_per_token,
)
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import WAVE138_SPARSE_GATE_BASE_ADAM_LR
from qdlblocks_jax.wave140_canon_and_dual_engram import (
    WAVE140_CANON_K,
    Wave140Spec,
    _apply_stage_scales_concat_jax,
    _apply_w140_anvil2_muon_updates,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_l2_engram_inject_jax,
    apply_wave140_multiorder_sparse_sgd_jax,
    build_wave140_jax_train_state,
    compute_wave140_canon_weight_stats,
    compute_wave140_order_sign_hashes_jax,
    compute_wave140_stage_gate_jax,
    gather_wave140_sparse_features_jax,
    init_wave140_jax_params,
    partition_wave140_jax_params,
    prepare_wave140_step_weights,
    resolve_wave140_sparse_dims,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_160.md Section 2
# ==============================================================================
WAVE141_VALID_CANON_MODES: tuple[str, ...] = ("ace", "abcde")
WAVE141_G1_BOTTLENECK_RANK: int = 32
WAVE141_MHC_STREAMS: int = 2
WAVE141_MHC_RES_BIAS_INIT: float = -3.0
WAVE141_MHC_NORM_EPS: float = 1.0e-6


@dataclass(frozen=True)
class Wave141Spec:
    """Immutable Wave 141 `Canon-ABCDE`, `G1` Gated Attention, & `n=2` Birkhoff `mHC` spec (`7` fields <= 8)."""

    canon_mode: str = "ace"
    enable_g1_gate: bool = False
    g1_rank: int = WAVE141_G1_BOTTLENECK_RANK
    enable_mhc_n2: bool = False
    anvil_wd_mode: str = "update_cautious_1p5x"
    sparse_gate_lr: float = WAVE138_SPARSE_GATE_BASE_ADAM_LR
    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU

    def __post_init__(self) -> None:
        if str(self.canon_mode) not in WAVE141_VALID_CANON_MODES:
            raise ValueError(f"Unsupported canon_mode={self.canon_mode!r}; expected {WAVE141_VALID_CANON_MODES}")
        if int(self.g1_rank) <= 0:
            raise ValueError("g1_rank must be > 0")
        if float(self.sparse_gate_lr) <= 0.0:
            raise ValueError("sparse_gate_lr must be > 0")

    def to_w140_spec(self) -> Wave140Spec:
        return Wave140Spec(
            sparse_mode="engram4_x0_l2",
            norm_invar_fusion=True,
            enable_canon=True,
            canon_k=WAVE140_CANON_K,
            anvil_wd_mode=str(self.anvil_wd_mode),
            sparse_gate_lr=float(self.sparse_gate_lr),
            full_vocab_tau=float(self.full_vocab_tau),
        )


# ==============================================================================
# 1. `G1` Low-Rank Elementwise Gate & `n=2` Exact Birkhoff `mHC` Primitives
# ==============================================================================
def compute_wave141_g1_gate_jax(h_a: Any, g1_w: dict[str, Any]) -> Any:
    """NeurIPS 2025 `G1` Gate-G4 low-rank multiplicative attention gate (`2*rat_sig(W2(W1 h_a) + b)`, `2` args)."""
    exact_r = h_a.dtype == jnp.float32
    z = _jmm(h_a.astype(g1_w["w1"].dtype), g1_w["w1"].T)
    u = _jmm(z, g1_w["w2"].T).astype(jnp.float32) + g1_w["bias"].astype(jnp.float32)
    return 2.0 * _rational_sigmoid_01_jax(u, exact_r)


def compute_wave141_mhc_read_and_mix_jax(
    x_pair: tuple[Any, Any],
    mhc_w: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Compute `(h_in, alpha, w_pre, w_post)` for one `n=2` exact Birkhoff `mHC` sublayer site (`2` args).

    `alpha ∈ (0, 1)` defines exact `2×2` doubly-stochastic mixing `[[1-alpha, alpha], [alpha, 1-alpha]]`
    with `0` Sinkhorn iterations, `0` `exp`, and spectral norm `<= 1` identically.
    """
    x0_s, x1_s = x_pair
    dt = x0_s.dtype
    exact_r = dt == jnp.float32
    h_m = _complex_rms_norm_jax(0.5 * (x0_s + x1_s))
    r_raw = _rational_sigmoid_01_jax(
        _jmm(h_m.astype(mhc_w["w_pre"].dtype), mhc_w["w_pre"].T).astype(jnp.float32) + mhc_w["b_pre"], exact_r
    )
    w_pre = r_raw / jnp.maximum(r_raw[..., 0:1] + r_raw[..., 1:2], WAVE141_MHC_NORM_EPS)
    h_in = (w_pre[..., 0:1].astype(dt) * x0_s) + (w_pre[..., 1:2].astype(dt) * x1_s)
    alpha = _rational_sigmoid_01_jax(
        _jmm(h_m.astype(mhc_w["w_res"].dtype), mhc_w["w_res"].T).astype(jnp.float32) + mhc_w["b_res"], exact_r
    )
    w_post = 2.0 * _rational_sigmoid_01_jax(
        _jmm(h_m.astype(mhc_w["w_post"].dtype), mhc_w["w_post"].T).astype(jnp.float32) + mhc_w["b_post"], exact_r
    )
    return h_in, alpha, w_pre, w_post


def apply_wave141_mhc_update_jax(
    x_pair: tuple[Any, Any],
    y_sub: Any,
    alpha: Any,
    w_post: Any,
) -> tuple[Any, Any]:
    """Apply exact `2×2` Birkhoff mixing + gated residual write to `(X0, X1)` (`4` args)."""
    x0_s, x1_s = x_pair
    dt = x0_s.dtype
    a_dt = alpha.astype(dt)
    one_a = (1.0 - alpha).astype(dt)
    x0_n = one_a * x0_s + a_dt * x1_s + w_post[..., 0:1].astype(dt) * y_sub.astype(dt)
    x1_n = a_dt * x0_s + one_a * x1_s + w_post[..., 1:2].astype(dt) * y_sub.astype(dt)
    return x0_n, x1_n


def compute_wave141_canon_abcde_weight_stats(params: dict[str, Any]) -> dict[str, Any]:
    """Return final RMS of non-zero lags `w[1..3]` for all `Canon-ABCDE` sites (`A, B(Q/K/V), C, D, E0, E2`, `1` arg)."""
    base = compute_wave140_canon_weight_stats(params)
    bq_l, bk_l, bv_l, d_l = [], [], [], []
    blocks = params.get("blocks", {})
    for idx_l in sorted((int(k) for k in blocks.keys())):
        blk = blocks[str(idx_l)]
        for nm, acc in (("canon_bq", bq_l), ("canon_bk", bk_l), ("canon_bv", bv_l), ("canon_d", d_l)):
            if nm in blk:
                w = np.asarray(blk[nm], dtype=np.float32)
                acc.append(float(np.sqrt(np.mean(w[1:] * w[1:]))))
    e0_lag, e0_w0 = 0.0, 0.0
    if "canon_e0" in params:
        w0 = np.asarray(params["canon_e0"], dtype=np.float32)
        e0_lag = float(np.sqrt(np.mean(w0[1:] * w0[1:])))
        e0_w0 = float(np.sqrt(np.mean(w0[0] * w0[0])))
    return {
        **base,
        "canon_bq_lag13_rms_mean": round(float(np.mean(bq_l)), 6) if bq_l else 0.0,
        "canon_bk_lag13_rms_mean": round(float(np.mean(bk_l)), 6) if bk_l else 0.0,
        "canon_bv_lag13_rms_mean": round(float(np.mean(bv_l)), 6) if bv_l else 0.0,
        "canon_d_lag13_rms_mean": round(float(np.mean(d_l)), 6) if d_l else 0.0,
        "canon_e0_lag13_rms": round(e0_lag, 6),
        "canon_e0_w0_rms": round(e0_w0, 6),
    }


# ==============================================================================
# 2. Parameter Init, `1×` LR Partitioning, Hoisting, & Dual EF FLOPs Audit
# ==============================================================================
def _make_mhc_site_params(d_ri: int, bf16: bool) -> dict[str, Any]:
    return {
        "w_pre": _np_to_param(np.zeros((WAVE141_MHC_STREAMS, d_ri), dtype=np.float32), bf16),
        "b_pre": _np_to_param(np.zeros((WAVE141_MHC_STREAMS,), dtype=np.float32), False),
        "w_res": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
        "b_res": _np_to_param(np.full((1,), WAVE141_MHC_RES_BIAS_INIT, dtype=np.float32), False),
        "w_post": _np_to_param(np.zeros((WAVE141_MHC_STREAMS, d_ri), dtype=np.float32), bf16),
        "b_post": _np_to_param(np.zeros((WAVE141_MHC_STREAMS,), dtype=np.float32), False),
    }


def init_wave141_jax_params(cfg: Wave128JaxModelConfig, spec: Wave141Spec, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 141 params (`O3_B_O1` base + optional `Canon-B/D/E0`, `G1`, & `n=2` `mHC`, `3` args)."""
    params = init_wave140_jax_params(cfg, spec.to_w140_spec(), seed=int(seed))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_tot, bf16 = 2 * int(b109.d_c), int(b109.num_layers), bool(b109.bfloat16_weights)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real, d_mlp = d_attn // n_h, int(w124.mlp_real_dim)
    dims = resolve_wave140_sparse_dims(d_ri, "engram4_x0_l2")
    rng = np.random.default_rng(int(seed) + 1410)

    blocks = dict(params["blocks"])
    for idx_l in range(n_tot):
        blk = dict(blocks[str(idx_l)])
        if str(spec.canon_mode) == "abcde":
            d_kv = (2 * d_real) if is_wave135_local_gqa_layer(idx_l, n_tot) else d_attn
            blk["canon_bq"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_attn), dtype=np.float32), False)
            blk["canon_bk"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_kv), dtype=np.float32), False)
            blk["canon_bv"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_kv), dtype=np.float32), False)
            blk["canon_d"] = _np_to_param(np.zeros((WAVE140_CANON_K, d_mlp), dtype=np.float32), False)
        if bool(spec.enable_g1_gate):
            r_g1 = int(spec.g1_rank)
            std_1 = 1.0 / math.sqrt(float(max(1, d_ri)))
            blk["g1_gate"] = {
                "w1": _np_to_param(rng.normal(0.0, std_1, size=(r_g1, d_ri)).astype(np.float32), bf16),
                "w2": _np_to_param(np.zeros((d_attn, r_g1), dtype=np.float32), bf16),
                "bias": _np_to_param(np.zeros((d_attn,), dtype=np.float32), False),
            }
        if bool(spec.enable_mhc_n2):
            blk["mhc_attn"] = _make_mhc_site_params(d_ri, bf16)
            blk["mhc_mlp"] = _make_mhc_site_params(d_ri, bf16)
        blocks[str(idx_l)] = blk
    params["blocks"] = blocks
    if str(spec.canon_mode) == "abcde":
        params["canon_e0"] = _np_to_param(np.zeros((WAVE140_CANON_K, int(dims[0] + dims[1])), dtype=np.float32), False)
    if bool(spec.enable_mhc_n2):
        params["mhc_out_w"] = _np_to_param(np.zeros((WAVE141_MHC_STREAMS,), dtype=np.float32), False)
    return params


def partition_wave141_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route ALL `canon_*`, `g1_gate.*`, `mhc_*`, & gate projections to `sparse_gate_proj` (`1×` `4.5e-4`, `0` WD)."""
    buckets = partition_wave140_jax_params(params, cfg)
    markers = (".canon_bq", ".canon_bk", ".canon_bv", ".canon_d", ".g1_gate.", ".mhc_attn.", ".mhc_mlp.")
    for k in list(buckets.keys()):
        low = k.lower()
        if low in ("canon_e0", "mhc_out_w") or any(m in low for m in markers):
            buckets[k] = "sparse_gate_proj"
    return buckets


def build_wave141_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    spec: Wave141Spec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 141 `ANVIL2` train state reconciling `Canon-B/D/E0`, `G1`, & `mHC` leaves (`7` args)."""
    opt_state, opt_meta = build_wave140_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, spec.to_w140_spec(), muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave141_jax_params(params, model_cfg)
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
    return out_state, {**opt_meta, "buckets": new_bkts, "sparse_gate_proj": float(spec.sparse_gate_lr)}


def prepare_wave141_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 141 step weights including `Canon-B/D/E0`, `G1` gates, & `n=2` `mHC` sites (`5` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    out = prepare_wave140_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "canon_e0" in params:
        out["canon_e0"] = params["canon_e0"].astype(jnp.float32)
    if "mhc_out_w" in params:
        out["mhc_out_w"] = params["mhc_out_w"].astype(jnp.float32)
    blocks_out = dict(out["blocks"])
    for k_b, blk_p in params["blocks"].items():
        bh = dict(blocks_out[k_b])
        for c_k in ("canon_bq", "canon_bk", "canon_bv", "canon_d"):
            if c_k in blk_p:
                bh[c_k] = blk_p[c_k].astype(jnp.float32)
        if "g1_gate" in blk_p:
            g1 = blk_p["g1_gate"]
            bh["g1_gate"] = {"w1": g1["w1"].astype(work_dt), "w2": g1["w2"].astype(work_dt), "bias": g1["bias"].astype(jnp.float32)}
        for mk in ("mhc_attn", "mhc_mlp"):
            if mk in blk_p:
                mp = blk_p[mk]
                bh[mk] = {
                    "w_pre": mp["w_pre"].astype(work_dt), "b_pre": mp["b_pre"].astype(jnp.float32),
                    "w_res": mp["w_res"].astype(work_dt), "b_res": mp["b_res"].astype(jnp.float32),
                    "w_post": mp["w_post"].astype(work_dt), "b_post": mp["b_post"].astype(jnp.float32),
                }
        blocks_out[k_b] = bh
    out["blocks"] = blocks_out
    return out


def compute_wave141_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    spec: Wave141Spec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 141 dual FLOPs audit: BOTH `exact_strat_ht_flops_per_tok` AND `all_in_flops_per_tok` (with MTP, `4` args)."""
    f_base = compute_wave137_per_component_flops_per_token(cfg, spec.to_w140_spec().to_w137_spec(), int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, n_h, d_mlp = int(w124.attn_real_dim), int(w124.attn_complex_heads), int(w124.mlp_real_dim)
    d_real = d_attn // n_h
    d_l2 = d_ri // 2
    # Canon-A/C/E2 base + optional Canon-B/D/E0
    canon_ch = 2 * n_l * d_ri + d_l2
    if str(spec.canon_mode) == "abcde":
        n_loc = sum(1 for i in range(n_l) if is_wave135_local_gqa_layer(i, n_l))
        n_glb = n_l - n_loc
        canon_ch += n_l * d_attn + n_loc * (4 * d_real) + n_glb * (2 * d_attn) + n_l * d_mlp + d_l2
    canon_fb = 3.0 * 2.0 * float(WAVE140_CANON_K) * float(canon_ch)
    g1_fb = (float(n_l) * 3.0 * 2.0 * float(d_ri * int(spec.g1_rank) + int(spec.g1_rank) * d_attn)) if bool(spec.enable_g1_gate) else 0.0
    mhc_fb = (float(2 * n_l) * 3.0 * 2.0 * float(5 * d_ri)) if bool(spec.enable_mhc_n2) else 0.0
    extra_fb = canon_fb + g1_fb + mhc_fb
    exact_strat_ht = float(f_base["exact_strat_ht_flops_per_tok"]) + extra_fb
    all_in_fb = float(f_base["total_with_mtp_flops_per_tok"]) + extra_fb
    return {
        **f_base,
        "canon_k4_fb_flops_per_tok": round(canon_fb, 1),
        "g1_gate_fb_flops_per_tok": round(g1_fb, 1),
        "mhc_n2_fb_flops_per_tok": round(mhc_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht, 1),
        "total_with_mtp_flops_per_tok": round(all_in_fb, 1),
        "all_in_flops_per_tok": round(all_in_fb, 1),
    }


# ==============================================================================
# 3. Wave 141 Sublayers (`Attn` w/ `Canon-B` + `G1`, `MLP` w/ `Canon-D`), Trunk, & Step
# ==============================================================================
def _attn_sublayer_w141_jax(
    x_in: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    win_l: int,
) -> tuple[Any, Any, Any]:
    """Compute `(x_scaled_base, attn_delta, g1_vals)` with `Canon-A`, `Canon-B(Q/K/V)`, & `G1` gate (`6` args)."""
    cos_4d, sin_4d, doc_ids, ve_l = ctx_4
    w125 = cfg.base.base
    w124 = w125.base
    b109 = w124.base.base.base.base.base
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    bsz, seq_t = x_in.shape[0], x_in.shape[1]
    dt = x_in.dtype

    bl = blk_w["block_lambdas"].astype(dt)
    x_base = bl[0] * x_in + bl[1] * x0
    h = _complex_rms_norm_jax(x_base)
    h_a = apply_wave140_causal_canon_k4_jax(h, doc_ids, blk_w["canon_a"]) if "canon_a" in blk_w else h
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    if "q_proj_real" in blk_w and "kv_proj_real" in blk_w:
        n_kv = int(blk_w["kv_proj_real"].shape[1]) // d_real
        d_kv = n_kv * d_real
        rep = n_h // n_kv
        q_f = _jmm(h_a, blk_w["q_proj_real"].T).astype(dt)
        kv_f = _jmm(h_a, blk_w["kv_proj_real"].reshape(2 * d_kv, d_ri).T).astype(dt)
        k_f, v_f = kv_f[..., :d_kv], kv_f[..., d_kv:]
        if "canon_bq" in blk_w:
            q_f = apply_wave140_causal_canon_k4_jax(q_f, doc_ids, blk_w["canon_bq"])
            k_f = apply_wave140_causal_canon_k4_jax(k_f, doc_ids, blk_w["canon_bk"])
            v_f = apply_wave140_causal_canon_k4_jax(v_f, doc_ids, blk_w["canon_bv"])
        q = q_f.reshape(bsz, seq_t, n_h, d_real)
        k_kv = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k_f.reshape(bsz, seq_t, n_kv, d_real), 1, 2)), cos_4d, sin_4d)
        k = jnp.repeat(k_kv, rep, axis=1)
        v_t = jnp.repeat(v_f.reshape(bsz, seq_t, n_kv, d_real), rep, axis=2)
    else:
        qkv_f = _jmm(h_a, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt)
        q_f, k_f, v_f = qkv_f[..., :d_attn], qkv_f[..., d_attn : 2 * d_attn], qkv_f[..., 2 * d_attn :]
        if "canon_bq" in blk_w:
            q_f = apply_wave140_causal_canon_k4_jax(q_f, doc_ids, blk_w["canon_bq"])
            k_f = apply_wave140_causal_canon_k4_jax(k_f, doc_ids, blk_w["canon_bk"])
            v_f = apply_wave140_causal_canon_k4_jax(v_f, doc_ids, blk_w["canon_bv"])
        q, v_t = q_f.reshape(bsz, seq_t, n_h, d_real), v_f.reshape(bsz, seq_t, n_h, d_real)
        k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k_f.reshape(bsz, seq_t, n_h, d_real), 1, 2)), cos_4d, sin_4d)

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
    o_flat = (jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn)
    if "g1_gate" in blk_w:
        g1_v = compute_wave141_g1_gate_jax(h_a, blk_w["g1_gate"])
        o_flat = o_flat * g1_v.astype(dt)
    else:
        g1_v = jnp.ones((1,), dtype=jnp.float32)
    attn_delta = float(b109.resid_scale) * _jmm(o_flat, blk_w["out_proj_real"].T).astype(dt)
    return x_base, attn_delta, g1_v


def _mlp_sublayer_w141_jax(
    x_in: Any,
    doc_ids: Any,
    blk_w: dict[str, Any],
    resid_scale: float,
    mlp_qt: str,
) -> Any:
    """Compute `MLP` residual delta with `Canon-C` (pre-`W_up`) & optional `Canon-D` (pre-`QuadKerr`, `5` args)."""
    dt = x_in.dtype
    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x_in)
    h_m = apply_wave140_causal_canon_k4_jax(h_mlp, doc_ids, blk_w["canon_c"]) if "canon_c" in blk_w else h_mlp
    z_r = linear_qt_dispatch_jax(h_m, mlp_w["stiefel_up_real"], mlp_qt)
    if "canon_d" in blk_w:
        z_r = apply_wave140_causal_canon_k4_jax(z_r, doc_ids, blk_w["canon_d"])
    return resid_scale * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt), mlp_w["w_down_real"], mlp_qt)


def _block_forward_w141_single_jax(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    blk_meta: tuple[int, float, str],
) -> tuple[Any, Any]:
    win_l, resid_scale, mlp_qt = blk_meta
    x_base, attn_d, g1_v = _attn_sublayer_w141_jax(x, x0, blk_w, ctx_4, cfg, win_l)
    x_mid = x_base + attn_d
    return x_mid + _mlp_sublayer_w141_jax(x_mid, ctx_4[2], blk_w, resid_scale, mlp_qt), g1_v


def _block_forward_w141_mhc_jax(
    x_pair: tuple[Any, Any],
    x0: Any,
    blk_w: dict[str, Any],
    ctx_4: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    blk_meta: tuple[int, float, str],
) -> tuple[tuple[Any, Any], Any, tuple[Any, Any]]:
    """Single Wave 141 block wrapped in `n=2` exact Birkhoff `mHC` on Attn & MLP (`6` args)."""
    win_l, resid_scale, mlp_qt = blk_meta
    h_in_a, al_a, _, wp_a = compute_wave141_mhc_read_and_mix_jax(x_pair, blk_w["mhc_attn"])
    _, attn_d, g1_v = _attn_sublayer_w141_jax(h_in_a, x0, blk_w, ctx_4, cfg, win_l)
    x_mid = apply_wave141_mhc_update_jax(x_pair, attn_d, al_a, wp_a)

    h_in_m, al_m, _, wp_m = compute_wave141_mhc_read_and_mix_jax(x_mid, blk_w["mhc_mlp"])
    mlp_d = _mlp_sublayer_w141_jax(h_in_m, ctx_4[2], blk_w, resid_scale, mlp_qt)
    x_out = apply_wave141_mhc_update_jax(x_mid, mlp_d, al_m, wp_m)
    return x_out, g1_v, (al_a, al_m)


def forward_trunk_w141_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    spec: Wave141Spec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any, Any, Any]]:
    """Run Wave 141 trunk (`Canon-ABCDE`, `G1`, & optional `n=2` Birkhoff `mHC`, `6` args)."""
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
    g1_stats_l, mhc_alphas_l = [], []
    x_s = (x0, x0) if use_mhc else x0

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
            def _blk_mhc(xp: tuple[Any, Any], x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[tuple[Any, Any], Any, tuple[Any, Any]]:
                return _block_forward_w141_mhc_jax(xp, x0_i, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

            x_s, g1_v, (al_a, al_m) = jax.checkpoint(_blk_mhc)(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_mhc(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
            mhc_alphas_l.append(jnp.stack((jnp.mean(al_a), jnp.mean(al_m))))
        else:
            def _blk_s(x_i: Any, x0_i: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any]:
                return _block_forward_w141_single_jax(x_i, x0_i, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

            x_s, g1_v = jax.checkpoint(_blk_s)(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_s(x_s, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
            mhc_alphas_l.append(jnp.zeros((2,), dtype=jnp.float32))

        g1_f = jax.lax.stop_gradient(g1_v.astype(jnp.float32))
        g1_stats_l.append(jnp.stack((jnp.mean(g1_f), jnp.std(g1_f), jnp.min(g1_f), jnp.max(g1_f))))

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
    return xc_norm, doc_ids, (row_scale, row_detune), (jnp.concatenate((g_x0, g_l2), axis=-1), jnp.concatenate((lam_x0, lam_l2), axis=0), jnp.stack(g1_stats_l, axis=0), jnp.stack(mhc_alphas_l, axis=0))


def wave141_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave141Spec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 141 forward returning `(loss_tot, diag_vec_16)` (`8` args <= 8)."""
    tokens, targets = batch_xy
    calib_spec, spec = specs
    v134 = spec.to_w140_spec().to_w137_spec().to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), (g4, l4, g1_st, mhc_al) = forward_trunk_w141_jax(hoisted_w, sp_sum, idx, cfg, spec, eval_mode)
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
            jnp.mean(mhc_al[:, 0]), jnp.mean(mhc_al[:, 1]),
        ]),
        jnp.zeros((2,), dtype=jnp.float32),
    ))
    return loss_tot, diag16


def _w141_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave141Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 141 step (`O3_B_O1` + `Canon-ABCDE` / `G1` / `n=2` Birkhoff `mHC`, `7` args)."""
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

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave141_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave141_forward_blended_loss_from_sp_sum(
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


def make_wave141_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec: Wave141Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 141 step donating `(params, sparse_table, opt_state)` (`5` args)."""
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
        return _w141_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE141_G1_BOTTLENECK_RANK",
    "WAVE141_MHC_RES_BIAS_INIT",
    "WAVE141_MHC_STREAMS",
    "WAVE141_VALID_CANON_MODES",
    "Wave141Spec",
    "apply_wave141_mhc_update_jax",
    "build_wave141_jax_train_state",
    "compute_wave141_canon_abcde_weight_stats",
    "compute_wave141_g1_gate_jax",
    "compute_wave141_mhc_read_and_mix_jax",
    "compute_wave141_per_component_flops_per_token",
    "forward_trunk_w141_jax",
    "init_wave141_jax_params",
    "make_wave141_jax_train_step",
    "partition_wave141_jax_params",
    "prepare_wave141_step_weights",
    "wave141_forward_blended_loss_from_sp_sum",
]
