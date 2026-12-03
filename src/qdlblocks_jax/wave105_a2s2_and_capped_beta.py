r"""Wave 105 JAX/Pallas Model: Algebraic $\beta_{\max}=100$ Cap, Uncapped `S2` ($\gamma_{\max}=12$), & Upgraded `A2+S2`.

When to Use This Building Block:
- Use `Wave105JaxModelConfig`, `Wave105JaxReadoutConfig`, `compute_capped_beta_eff_jax`,
  `init_wave105_jax_params`, `prepare_wave105_step_weights`, `wave105_forward_loss_from_hoisted`,
  and `save_wave105_checkpoint_as_torch_pt` / `load_torch_pt_into_wave105_jax` for all Wave 105
  experiments (`EXPERIMENT_PLAN_125.md`) without modifying Waves 95-104 or frozen legacy files:
  - `s2_coinc`: Full-rank `2048` (`8L` or `12L` `1/sqrt(12)`) + uncapped cubic $k$-boson coincidence
    ($\gamma_{\max} = 12.0$, $r_{\text{eff}} = r + \gamma r^3$) + rational $\beta_{\max} = 100.0$ cap.
  - `a2_s2`: Upgraded `e-means` 2-Stage Quantum Adaptive Cluster POVM (`V_head=8192, K=32, C_max=1344,
    d_tail=1024`, `-38.9%` readout params) with root & fine cubic $k$-boson coincidence + $\beta_{\max} = 100.0$.

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Rule 6):
- Composes Wave 103/104 verified Pallas Flash-Born, Compact-WY, Bipartite, and single-pass `S2`
  `custom_vjp` kernels into a clean flag-free Wave 105 module (`0` forbidden ops, `0` `complex64`,
  exact `INT8_DELTA == 0.0`, exact $\sum_v P(v) = 1.0$).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_BIPARTITE_MAT_DIM,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103BornAttnConfig,
    Wave103ReadoutKernelConfig,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_BETA_FLOOR_FRAC,
    WAVE103_BETA_SLOPE_SCALE,
    WAVE103_BOS_TOKEN_ID,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_MLP_DENSE_EXPANSION,
    WAVE103_NORM_EPS,
    WAVE103_NUM_VE_BANKS,
    WAVE103_PARSEVAL_C_STAR,
    WAVE103_VALID_VOCAB_SIZE,
    WAVE103_VE_PHASES,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _np_polar_real,
    _np_to_param,
    _np_zipf_povm_theta,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _symmetric_row_int8_ste_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    compute_wave103_jax_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    init_wave103_jax_params,
    prepare_wave103_step_weights,
)
from .wave104_emeans_adaptive_povm import (
    WAVE104_A2_NORM_EPS,
    Wave104AdaptivePOVMConfig,
    init_wave104_a2_aux_state,
)
from .wave104_sharpening_and_model import (
    WAVE104_12L_RESID_SCALE,
    WAVE104_A2_BETA_FINE_SCALE_MAX,
    WAVE104_A2_BETA_FINE_SCALE_MIN,
    Wave104JaxModelConfig,
    Wave104JaxReadoutConfig,
    _positive_povm_weights,
    _to_w103_trunk_cfg,
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
    wave104_forward_features_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from .wave104_sharpening_and_model import _w104_ro_scan_fn
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    _w104_ro_scan_fn = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_BETA_MAX: float = 100.0
WAVE105_S2_COINC_MAX: float = 12.0
WAVE105_S2_COINC_INIT_RAW: float = 0.25
WAVE105_A2_HEAD_VOCAB: int = 8192
WAVE105_A2_NUM_CLUSTERS: int = 32
WAVE105_A2_CLUSTER_CAP: int = 1344
WAVE105_A2_TAIL_DIM: int = 1024
WAVE105_A2_BUCKET_TOK_CAP: int = 256
WAVE105_READOUT_CHUNK_TOKENS: int = 2048
WAVE105_12L_RESID_SCALE: float = WAVE104_12L_RESID_SCALE
WAVE105_VALID_READOUT_MODES: tuple[str, ...] = ("s2_coinc", "a2_s2")


@dataclass(frozen=True)
class Wave105JaxReadoutConfig:
    """Wave 105 readout config for `s2_coinc` and `a2_s2` with rational `beta_max` ceiling."""

    readout_mode: str = "s2_coinc"
    d_model_ri: int = 2048
    vocab_size: int = WAVE103_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE103_ALT_VOCAB_PAD
    chunk_tokens: int = WAVE105_READOUT_CHUNK_TOKENS
    head_vocab: int = WAVE105_A2_HEAD_VOCAB
    num_clusters: int = WAVE105_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE105_A2_CLUSTER_CAP
    tail_dim: int = WAVE105_A2_TAIL_DIM
    bucket_tok_cap: int = WAVE105_A2_BUCKET_TOK_CAP
    coinc_max: float = WAVE105_S2_COINC_MAX
    beta_max: float = WAVE105_BETA_MAX
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False
    w_eff_transposed_layout: bool = True

    def __post_init__(self) -> None:
        if self.readout_mode not in WAVE105_VALID_READOUT_MODES:
            raise ValueError(f"Unsupported Wave 105 readout_mode={self.readout_mode!r}")


@dataclass(frozen=True)
class Wave105JaxModelConfig:
    """Wave 105 `8L/12L x d_c=1024` JAX/Pallas model configuration."""

    d_c: int = 1024
    n_heads: int = 16
    num_layers: int = 12
    mlp_expansion: float = WAVE103_MLP_DENSE_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = WAVE103_BIPARTITE_MAT_DIM
    ve_num_phases: int = WAVE103_VE_PHASES
    num_ve_banks: int = WAVE103_NUM_VE_BANKS
    bos_token_id: int = WAVE103_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "dots_attn_all"
    gemm_layout: str = "split_4gemm"
    resid_scale: float = WAVE105_12L_RESID_SCALE
    attn_cfg: Wave103BornAttnConfig = field(default_factory=Wave103BornAttnConfig)
    readout_cfg: Wave105JaxReadoutConfig = field(default_factory=Wave105JaxReadoutConfig)


def compute_capped_beta_eff_jax(
    b_raw: Any,
    d_model_ri: int,
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC,
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE,
    beta_max: float = WAVE105_BETA_MAX,
) -> Any:
    """Pure-algebraic rational $\\beta_{\\text{eff}} \\in [\\beta_{\\text{floor}}, \\beta_{\\max}]$ with exact $\\beta_{\\text{eff}}(0)=\\beta_0$."""
    beta_0 = WAVE103_PARSEVAL_C_STAR * math.sqrt(float(d_model_ri))
    beta_fl = float(beta_floor_ratio) * beta_0
    z = float(beta_slope) * b_raw.astype(jnp.float32)
    rad = jnp.sqrt(z * z + 1.0)
    pos_f = jnp.where(z >= 0.0, rad + z, 1.0 / (rad + jnp.abs(z)))
    beta_unb = beta_fl + (beta_0 - beta_fl) * pos_f
    if float(beta_max) <= beta_0:
        return beta_unb
    x = beta_unb - beta_fl
    kappa = float(beta_max) - beta_0
    return beta_fl + (float(beta_max) - beta_fl) * (x / (x + kappa))


def compute_capped_beta_eff_np(
    b_raw_val: float,
    d_model_ri: int,
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC,
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE,
    beta_max: float = WAVE105_BETA_MAX,
) -> float:
    """Scalar float reference matching `compute_capped_beta_eff_jax`."""
    beta_0 = WAVE103_PARSEVAL_C_STAR * math.sqrt(float(d_model_ri))
    beta_fl = float(beta_floor_ratio) * beta_0
    z = float(beta_slope) * float(b_raw_val)
    rad = math.sqrt(z * z + 1.0)
    pos_f = (rad + z) if z >= 0.0 else (1.0 / (rad + abs(z)))
    beta_unb = beta_fl + (beta_0 - beta_fl) * pos_f
    if float(beta_max) <= beta_0:
        return beta_unb
    x = beta_unb - beta_fl
    return beta_fl + (float(beta_max) - beta_fl) * (x / (x + (float(beta_max) - beta_0)))


def _to_w104_trunk_cfg(cfg: Wave105JaxModelConfig) -> Wave104JaxModelConfig:
    rc = cfg.readout_cfg
    return Wave104JaxModelConfig(
        d_c=int(cfg.d_c),
        n_heads=int(cfg.n_heads),
        num_layers=int(cfg.num_layers),
        mlp_expansion=float(cfg.mlp_expansion),
        max_seq_len=int(cfg.max_seq_len),
        bipartite_mat_dim=int(cfg.bipartite_mat_dim),
        ve_num_phases=int(cfg.ve_num_phases),
        num_ve_banks=int(cfg.num_ve_banks),
        bos_token_id=int(cfg.bos_token_id),
        bfloat16_weights=bool(cfg.bfloat16_weights),
        remat_policy=str(cfg.remat_policy),
        gemm_layout=str(cfg.gemm_layout),
        resid_scale=float(cfg.resid_scale),
        attn_cfg=cfg.attn_cfg,
        readout_cfg=Wave104JaxReadoutConfig(
            readout_mode="s2_coinc" if rc.readout_mode == "s2_coinc" else "adaptive_povm",
            d_model_ri=int(rc.d_model_ri),
            vocab_size=int(rc.vocab_size),
            vocab_pad=int(rc.vocab_pad),
            chunk_tokens=int(rc.chunk_tokens),
            head_vocab=int(rc.head_vocab),
            num_clusters=int(rc.num_clusters),
            cluster_cap=int(rc.cluster_cap),
            tail_dim=int(rc.tail_dim),
            bucket_tok_cap=int(rc.bucket_tok_cap),
            coinc_max=float(rc.coinc_max),
            beta_floor_ratio=float(rc.beta_floor_ratio),
            beta_slope=float(rc.beta_slope),
            enable_int8_ste=bool(rc.enable_int8_ste),
            w_eff_transposed_layout=bool(rc.w_eff_transposed_layout),
        ),
    )


def _to_a2_cfg(rc: Wave105JaxReadoutConfig) -> Wave104AdaptivePOVMConfig:
    return Wave104AdaptivePOVMConfig(
        vocab_size=int(rc.vocab_size),
        head_vocab=int(rc.head_vocab),
        num_clusters=int(rc.num_clusters),
        cluster_cap=int(rc.cluster_cap),
        tail_dim=int(rc.tail_dim),
        d_model_ri=int(rc.d_model_ri),
        bucket_tok_cap=int(rc.bucket_tok_cap),
        chunk_tokens=int(rc.chunk_tokens),
    )


def init_wave105_aux_state(cfg: Wave105JaxModelConfig) -> dict[str, Any] | None:
    """Initialize non-trainable `aux_state` (`None` for `s2_coinc`, balanced tables for `a2_s2`)."""
    if cfg.readout_cfg.readout_mode != "a2_s2":
        return None
    return init_wave104_a2_aux_state(_to_a2_cfg(cfg.readout_cfg))


def init_wave105_jax_params(cfg: Wave105JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 105 JAX parameter pytree for `s2_coinc` or `a2_s2`."""
    w104_cfg = _to_w104_trunk_cfg(cfg)
    params = init_wave103_jax_params(_to_w103_trunk_cfg(w104_cfg), seed=int(seed))
    rng = np.random.default_rng(int(seed) + 105)
    rc, bf16 = cfg.readout_cfg, bool(cfg.bfloat16_weights)
    d_ri = int(rc.d_model_ri)
    ro = dict(params["readout"])

    if rc.readout_mode == "s2_coinc":
        ro["coinc_raw"] = _np_to_param(np.array(WAVE105_S2_COINC_INIT_RAW, dtype=np.float32), False)
    else:
        ro.pop("w_vocab", None)
        ro.pop("povm_theta", None)
        v_head, k_cl, c_cap, d_tail = int(rc.head_vocab), int(rc.num_clusters), int(rc.cluster_cap), int(rc.tail_dim)
        v_root = v_head + k_cl
        w_root = rng.standard_normal((v_root, d_ri)).astype(np.float32)
        w_root /= np.sqrt(np.sum(w_root * w_root, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
        w_fine = rng.standard_normal((k_cl, c_cap, d_tail)).astype(np.float32)
        w_fine /= np.sqrt(np.sum(w_fine * w_fine, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
        full_theta = _np_zipf_povm_theta(int(rc.vocab_size), int(rc.vocab_size))
        theta_root = np.zeros((v_root,), dtype=np.float32)
        theta_root[:v_head] = full_theta[:v_head]
        theta_root[v_head:] = float(np.mean(full_theta[v_head:]))
        theta_fine = np.full((k_cl, c_cap), float(np.mean(full_theta[v_head:])), dtype=np.float32)
        ro["w_root"] = _np_to_param(w_root, bf16)
        ro["povm_theta_root"] = _np_to_param(theta_root, False)
        ro["p_tail"] = _np_to_param(_np_polar_real(d_ri, d_tail, rng), bf16)
        ro["w_fine"] = _np_to_param(w_fine, bf16)
        ro["povm_theta_fine"] = _np_to_param(theta_fine, False)
        ro["beta_fine_raw"] = _np_to_param(np.array(0.0, dtype=np.float32), False)
        ro["lo_bias_fine"] = _np_to_param(np.array(0.0, dtype=np.float32), False)
        ro["coinc_raw"] = _np_to_param(np.array(WAVE105_S2_COINC_INIT_RAW, dtype=np.float32), False)
        ro["coinc_fine_raw"] = _np_to_param(np.array(WAVE105_S2_COINC_INIT_RAW, dtype=np.float32), False)

    params["readout"] = ro
    return params


def prepare_wave105_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave105JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist per-step trunk and Wave 105 readout weights (`beta_max` cap + `gamma_coinc`)."""
    rc = cfg.readout_cfg
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))
    w103_cfg = _to_w103_trunk_cfg(_to_w104_trunk_cfg(cfg))

    if rc.readout_mode == "a2_s2":
        dummy_ro = {
            "b_raw": params["readout"]["b_raw"],
            "povm_theta": jnp.zeros((int(rc.vocab_pad),), dtype=jnp.float32),
            "lo_bias": params["readout"]["lo_bias"],
            "vac_proj": params["readout"]["vac_proj"],
            "lo_proj": params["readout"]["lo_proj"],
            "w_vocab": jnp.zeros((int(rc.vocab_pad), int(rc.d_model_ri)), dtype=work_dt),
        }
        hoisted = prepare_wave103_step_weights({**params, "readout": dummy_ro}, None, w103_cfg, eval_mode=eval_mode)
    else:
        hoisted = prepare_wave103_step_weights(params, None, w103_cfg, eval_mode=eval_mode)

    ro_p = params["readout"]
    beta_eff = compute_capped_beta_eff_jax(
        ro_p["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
    )
    g_r = ro_p["coinc_raw"].astype(jnp.float32)
    gamma_root = float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r))

    if rc.readout_mode == "s2_coinc":
        hoisted["readout"]["beta_eff"] = beta_eff
        hoisted["readout"]["gamma_coinc"] = gamma_root
        return hoisted

    if aux_state is None or "slot_mask" not in aux_state:
        raise ValueError("a2_s2 requires aux_state['slot_mask'].")
    v_root = int(rc.head_vocab) + int(rc.num_clusters)
    wr_f = ro_p["w_root"].astype(jnp.float32)
    wf_f = ro_p["w_fine"].astype(jnp.float32)
    if use_ste:
        wr_f = _symmetric_row_int8_ste_jax(wr_f)
        wf_f = _symmetric_row_int8_ste_jax(wf_f.reshape(-1, int(rc.tail_dim))).reshape(wf_f.shape)
    w_root_eff = (wr_f * _rsqrt_jax(jnp.sum(wr_f * wr_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])
    w_fine_eff = (
        wf_f * _rsqrt_jax(jnp.sum(wf_f * wf_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r) * slot_mask[:, :, None]
    ).astype(work_dt)
    w_root_pos = _positive_povm_weights(ro_p["povm_theta_root"], jnp.ones((v_root,), dtype=jnp.float32))
    w_fine_pos = _positive_povm_weights(ro_p["povm_theta_fine"], slot_mask)
    bf_raw = ro_p["beta_fine_raw"].astype(jnp.float32)
    bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN) * _rational_sigmoid_01_jax(
        bf_raw, exact_r
    )
    g_f = ro_p["coinc_fine_raw"].astype(jnp.float32)
    gamma_fine = float(rc.coinc_max) * ((g_f * g_f) / (1.0 + g_f * g_f))
    hoisted["readout"] = {
        "w_root_eff": w_root_eff,
        "w_root_pos": w_root_pos,
        "p_tail": ro_p["p_tail"].astype(work_dt),
        "w_fine_eff": w_fine_eff,
        "w_fine_pos": w_fine_pos,
        "beta_eff": beta_eff,
        "beta_fine_ratio": bf_rat,
        "lo_bias": ro_p["lo_bias"].astype(jnp.float32),
        "lo_bias_fine": ro_p["lo_bias_fine"].astype(jnp.float32),
        "vac_proj_w": ro_p["vac_proj"]["weight"].astype(work_dt),
        "lo_proj_w": ro_p["lo_proj"]["weight"].astype(work_dt),
        "gamma_coinc": gamma_root,
        "gamma_fine": gamma_fine,
    }
    return hoisted


def _homodyne_cluster_s2_ce_jax(
    z_bkt: Any,
    w_c: Any,
    wp_c: Any,
    mask_c: Any,
    ctrl_c: tuple[Any, Any, Any],
    y_slot: Any,
    tok_valid: Any,
) -> Any:
    """Single-cluster Stage-2 homodyne CE with cubic $k$-boson coincidence (`7` args <= 8)."""
    s_c, d_c, gamma_f = ctrl_c
    fl = WAVE103_SAFE_DIV_FLOOR
    prec = jax.lax.Precision.HIGHEST if z_bkt.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_raw = jnp.matmul(z_bkt, w_c.T, preferred_element_type=jnp.float32, precision=prec)
    r_val = r_raw + gamma_f * (r_raw * r_raw * r_raw)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_val - d_c[:, None])
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), 0.0)
    c_bool = mask_c > 0.0
    up_max = jnp.max(jnp.where(c_bool[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
    u_s = up * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    n_valid_c = jnp.maximum(jnp.sum(mask_c), 1.0)
    z_t_s = jnp.sum(jnp.where(c_bool[None, :], wp_c[None, :] * phi_s, 0.0), axis=-1) + n_valid_c * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)

    y_safe = jnp.where(tok_valid, y_slot, 0)
    r_y = r_val[jnp.arange(z_bkt.shape[0]), y_safe]
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * r_y - d_c)
    rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
    up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), fl)), fl)
    up_y_safe = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH)
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    wp_y = wp_c[y_safe]
    log_iy_lo = jnp.log(wp_y * (p4_y * p4_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= WAVE103_HOMODYNE_UP_SWITCH, log_iy_lo, log_iy_hi)
    log_z_fl = jnp.log(n_valid_c * WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_z = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_z_fl), log_z_fl)
    return jnp.sum((log_z - log_iy) * tok_valid.astype(jnp.float32))


def wave105_a2s2_loss_jax(
    z_flat: Any,
    y_flat: Any,
    ro_h: dict[str, Any],
    aux_state: dict[str, Any],
    ctrl_flat: tuple[Any, Any],
    rc: Wave105JaxReadoutConfig,
) -> Any:
    """Exact 2-Stage Quantum Adaptive Cluster POVM + Root & Fine `S2` Cubic Coincidence (`6` args)."""
    v_valid, v_head = int(rc.vocab_size), int(rc.head_vocab)
    k_cl, b_cap = int(rc.num_clusters), min(int(rc.bucket_tok_cap), int(z_flat.shape[0]))
    s_root, d_root = ctrl_flat
    tok_cluster = jax.lax.stop_gradient(aux_state["tok_cluster"])
    tok_slot = jax.lax.stop_gradient(aux_state["tok_slot"])
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])

    valid_tok = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = jnp.where(valid_tok, y_flat, 0)
    is_tail = valid_tok & (y_flat >= v_head)
    cl_y = jnp.where(is_tail, tok_cluster[y_safe], -1)
    sl_y = jnp.where(is_tail, tok_slot[y_safe], 0)
    y_root = jnp.where(valid_tok, jnp.where(is_tail, v_head + cl_y, y_safe), -1)

    n_valid = jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    inv_denom = 1.0 / n_valid

    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=int(z_flat.shape[0]),
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    loss_root = _w104_ro_scan_fn(
        z_flat[None, :, :],
        ro_h["w_root_eff"],
        ro_h["w_root_pos"],
        s_root[None, :],
        d_root[None, :],
        ro_h["gamma_coinc"],
        y_root[None, :].astype(jnp.int32),
        (v_head + k_cl, False, True, kcfg),
    )

    prec = jax.lax.Precision.HIGHEST if z_flat.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    z_proj = jnp.matmul(z_flat, ro_h["p_tail"].astype(z_flat.dtype), preferred_element_type=jnp.float32, precision=prec)
    z_fine = (z_proj * jax.lax.rsqrt(jnp.sum(z_proj * z_proj, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)).astype(z_flat.dtype)
    s_fine = s_root * ro_h["beta_fine_ratio"]
    d_fine = d_root + ro_h["lo_bias_fine"]
    gamma_fine = ro_h["gamma_fine"]

    n_tok = int(z_flat.shape[0])
    tok_arange = jnp.arange(n_tok, dtype=jnp.int32)
    bkt_arange = jnp.arange(b_cap, dtype=jnp.int32)

    def _cluster_body(acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
        c_idx, w_c, wp_c, m_c = xs
        hit = cl_y == c_idx
        sort_key = jnp.where(hit, tok_arange, n_tok + tok_arange)
        order = jnp.argsort(sort_key)[:b_cap]
        n_hit = jnp.sum(hit.astype(jnp.int32))
        bkt_valid = bkt_arange < n_hit
        loss_c = _homodyne_cluster_s2_ce_jax(
            z_fine[order], w_c, wp_c, m_c, (s_fine[order], d_fine[order], gamma_fine), sl_y[order], bkt_valid
        )
        return acc + loss_c, None

    loss_tail_sum, _ = jax.lax.scan(
        jax.checkpoint(_cluster_body),
        jnp.array(0.0, dtype=jnp.float32),
        (jnp.arange(k_cl, dtype=jnp.int32), ro_h["w_fine_eff"], ro_h["w_fine_pos"], slot_mask),
    )
    return loss_root + loss_tail_sum * inv_denom


def wave105_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave105JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    return_aux: bool = False,
) -> Any:
    """Compute scalar Wave 105 CE loss for `s2_coinc` or `a2_s2` (`6` args <= 8)."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri = wave104_forward_features_from_hoisted(hoisted_w, idx, _to_w104_trunk_cfg(cfg))

    rc = cfg.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    work_dt = h_ri.dtype
    exact_r = work_dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)

    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    z_flat = xc_norm.reshape(-1, d_ri)
    y_flat = tgt.reshape(-1).astype(jnp.int32)

    if rc.readout_mode == "a2_s2":
        if aux_state is None:
            raise ValueError("a2_s2 requires aux_state.")
        loss = wave105_a2s2_loss_jax(z_flat, y_flat, ro_h, aux_state, (row_scale, row_detune), rc)
        return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss

    n_tok = int(z_flat.shape[0])
    c_sz = max(1, min(int(rc.chunk_tokens), n_tok))
    if n_tok % c_sz != 0:
        c_sz = n_tok
    n_ch = n_tok // c_sz
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_sz,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    loss = _w104_ro_scan_fn(
        z_flat.reshape(n_ch, c_sz, d_ri),
        ro_h["w_eff"],
        ro_h["w_pos"],
        row_scale.reshape(n_ch, c_sz),
        row_detune.reshape(n_ch, c_sz),
        ro_h["gamma_coinc"],
        y_flat.reshape(n_ch, c_sz),
        (v_valid, bool(rc.w_eff_transposed_layout), True, kcfg),
    )
    return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss


def wave105_jax_forward_loss(
    params: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave105JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
) -> Any:
    """Convenience single-call Wave 105 forward loss (hoists weights then computes CE, `6` args <= 8)."""
    hoisted_w = prepare_wave105_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave105_forward_loss_from_hoisted(hoisted_w, tokens, targets, cfg, aux_state=aux_state, return_aux=False)


def _homodyne_s2_probs_np(r_raw: np.ndarray, gamma: float, w_pos: np.ndarray, mask: np.ndarray, ctrl: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    s_c, d_c = ctrl
    r_eff = r_raw + float(gamma) * (r_raw * r_raw * r_raw)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_eff - d_c[:, None])
    rad = np.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)
    up = np.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + rad), 0.0)
    up_max = np.max(np.where(mask[None, :] > 0.0, up, 1.0), axis=-1)
    inv_u = 1.0 / np.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
    phi_s = (up * inv_u[:, None]) ** 8
    num = np.where(mask[None, :] > 0.0, w_pos[None, :] * phi_s + WAVE103_HOMODYNE_FLOOR * (inv_u[:, None] ** 8), 0.0)
    return num / np.maximum(np.sum(num, axis=-1, keepdims=True), 1.0e-37)


def compute_a2s2_full_vocab_probs_np(
    z_np: np.ndarray,
    ro_np: dict[str, np.ndarray],
    aux_np: dict[str, np.ndarray],
    ctrl_np: tuple[np.ndarray, np.ndarray],
    rc: Wave105JaxReadoutConfig,
) -> np.ndarray:
    """Exact full-vocabulary `(N, V_valid)` probabilities for `a2_s2` normalization & parity tests."""
    v_valid, v_head, k_cl = int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters)
    s_root, d_root = np.asarray(ctrl_np[0], dtype=np.float64), np.asarray(ctrl_np[1], dtype=np.float64)
    z_f = np.asarray(z_np, dtype=np.float64)
    n_tok = z_f.shape[0]
    r_root = z_f @ np.asarray(ro_np["w_root_eff"], dtype=np.float64).T
    p_root = _homodyne_s2_probs_np(
        r_root, float(ro_np["gamma_coinc"]), np.asarray(ro_np["w_root_pos"], dtype=np.float64), np.ones((v_head + k_cl,), dtype=np.float64), (s_root, d_root)
    )
    zf = z_f @ np.asarray(ro_np["p_tail"], dtype=np.float64)
    zf = zf / np.sqrt(np.sum(zf * zf, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)
    s_fine = s_root * float(ro_np["beta_fine_ratio"])
    d_fine = d_root + float(ro_np["lo_bias_fine"])
    gamma_fine = float(ro_np["gamma_fine"])

    probs = np.zeros((n_tok, v_valid), dtype=np.float64)
    probs[:, :v_head] = p_root[:, :v_head]
    w_fine = np.asarray(ro_np["w_fine_eff"], dtype=np.float64)
    wp_fine = np.asarray(ro_np["w_fine_pos"], dtype=np.float64)
    slot_mask = np.asarray(aux_np["slot_mask"], dtype=np.float64)
    slot_to_tok = np.asarray(aux_np["slot_to_tok"], dtype=np.int32)
    for c_i in range(k_cl):
        r_f = zf @ w_fine[c_i].T
        p_f = _homodyne_s2_probs_np(r_f, gamma_fine, wp_fine[c_i], slot_mask[c_i], (s_fine, d_fine))
        valid_slots = np.where(slot_mask[c_i] > 0.0)[0]
        tok_ids = slot_to_tok[c_i, valid_slots]
        probs[:, tok_ids] = p_root[:, v_head + c_i : v_head + c_i + 1] * p_f[:, valid_slots]
    return probs


def save_wave105_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave105JaxModelConfig, path: Path | str, aux_state: dict[str, Any] | None = None
) -> Path:
    """Atomically save Wave 105 checkpoint as `.pt`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(cfg.d_c)
    cfg_dict["num_heads"] = int(cfg.n_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"model": sd, "cfg": cfg_dict}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


def load_torch_pt_into_wave105_jax(ckpt_path: Path | str) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Load Wave 105 `.pt` checkpoint into `(params, aux_state, cfg_dict, meta)`."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    cfg_dict = dict(blob.get("cfg", {}))
    aux_state: dict[str, Any] = {}
    for k in list(sd.keys()):
        if k.startswith("readout.aux_"):
            aux_state[k[len("readout.aux_") :]] = _torch_tensor_to_leaf(sd.pop(k))
    params = _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in sd.items()})
    return params, (aux_state if aux_state else None), cfg_dict, dict(blob.get("meta", {}))


def compute_wave105_analytical_flops_per_token(cfg: Wave105JaxModelConfig, seq_len: int, batch_tokens_per_step: int = 65_536) -> dict[str, float]:
    """Compute analytical `model_flops_per_tok` and `executed_flops_per_tok` for Wave 105 modes."""
    base = compute_wave103_jax_analytical_flops_per_token(_to_w103_trunk_cfg(_to_w104_trunk_cfg(cfg)), int(seq_len), int(batch_tokens_per_step))
    rc = cfg.readout_cfg
    if rc.readout_mode == "a2_s2":
        d_ri = float(rc.d_model_ri)
        old_ro_fwd = 2.0 * d_ri * float(rc.vocab_pad) + 2.0 * d_ri * 5.0
        a2_ro_fwd = 2.0 * d_ri * float(rc.head_vocab + rc.num_clusters) + 2.0 * d_ri * float(rc.tail_dim) + 2.0 * 0.15 * float(rc.tail_dim) * float(rc.cluster_cap)
        delta_model = 3.0 * (a2_ro_fwd - old_ro_fwd)
        delta_exec = 4.0 * (a2_ro_fwd - old_ro_fwd)
        return {
            **base,
            "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + delta_model),
            "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + delta_exec),
        }
    return base


__all__ = [
    "WAVE105_12L_RESID_SCALE",
    "WAVE105_A2_BUCKET_TOK_CAP",
    "WAVE105_A2_CLUSTER_CAP",
    "WAVE105_A2_HEAD_VOCAB",
    "WAVE105_A2_NUM_CLUSTERS",
    "WAVE105_A2_TAIL_DIM",
    "WAVE105_BETA_MAX",
    "WAVE105_READOUT_CHUNK_TOKENS",
    "WAVE105_S2_COINC_INIT_RAW",
    "WAVE105_S2_COINC_MAX",
    "WAVE105_VALID_READOUT_MODES",
    "Wave105JaxModelConfig",
    "Wave105JaxReadoutConfig",
    "compute_a2s2_full_vocab_probs_np",
    "compute_capped_beta_eff_jax",
    "compute_capped_beta_eff_np",
    "compute_wave105_analytical_flops_per_token",
    "count_wave103_parameter_breakdown",
    "export_wave104_int8_tables",
    "init_wave105_aux_state",
    "init_wave105_jax_params",
    "load_torch_pt_into_wave105_jax",
    "load_wave104_int8_tables_",
    "prepare_wave105_step_weights",
    "quantize_wave104_readout_int8_",
    "save_wave105_checkpoint_as_torch_pt",
    "wave105_a2s2_loss_jax",
    "wave105_forward_loss_from_hoisted",
]
