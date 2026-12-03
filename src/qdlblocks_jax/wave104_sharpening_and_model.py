r"""Wave 104 JAX/Pallas Model: `12L` Selective Remat, `A2` Adaptive Cluster POVM, & `S1`/`S2` Sharpening.

When to Use This Building Block:
- Use `Wave104JaxModelConfig`, `Wave104JaxReadoutConfig`, `init_wave104_jax_params`,
  `prepare_wave104_step_weights`, `wave104_forward_loss_from_hoisted`, and
  `save_wave104_checkpoint_as_torch_pt` / `load_torch_pt_into_wave104_jax` for all Wave 104
  experiments (`EXPERIMENT_PLAN_124.md`) without modifying Wave 103 or frozen legacy files:
  - `b0` (`8L` / `12L` `resid_scale = 1/sqrt(12)` with selective partial-layer remat
    `dots_attn_all`, `dots_attn_8`, `dots_attn_6`, `dots_attn_4`).
  - `a2` (`e-means` + 2-Stage Quantum Adaptive Cluster POVM: `V_head=4096, K=32, C_max=1536, d_tail=512`).
  - `s1` (State-Conditioned Bidirectional Algebraic Squeezing $\beta(\psi)$: $g_{\text{sq}} \in [0.5, 1.5]$).
  - `s2` (Multi-Order $k$-Boson Cubic Homodyne Coincidence: $r_{\text{eff}} = r + \gamma_{\text{coinc}} r^3$
    inside a single-pass `one_hot`-free `custom_vjp` kernel).

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Rule 6):
- Composes Wave 103's verified Pallas Flash-Born, Compact-WY, and Bipartite trunk primitives
  into a clean flag-free Wave 104 module while enforcing `0` forbidden ops, `0` `complex64`,
  and exact `INT8_DELTA == 0.0`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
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
    _jax_one_hot_free_ce_bwd,
    _jax_one_hot_free_ce_fwd,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_BETA_FLOOR_FRAC,
    WAVE103_BETA_SLOPE_SCALE,
    WAVE103_BOS_TOKEN_ID,
    WAVE103_INT8_QMAX,
    WAVE103_INT8_SCALE_FLOOR,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_MLP_DENSE_EXPANSION,
    WAVE103_NORM_EPS,
    WAVE103_NUM_VE_BANKS,
    WAVE103_PARSEVAL_C_STAR,
    WAVE103_POVM_WEIGHT_FLOOR,
    WAVE103_VALID_VOCAB_SIZE,
    WAVE103_VE_PHASES,
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    _block_forward_from_hoisted,
    _complex_rms_norm_jax,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _np_polar_real,
    _np_quantize_phase_int8,
    _np_quantize_w_vocab_int8,
    _np_to_param,
    _np_zipf_povm_theta,
    _psi0_highway_jax,
    _rational_sigmoid_01_jax,
    _readin_forward_jax,
    _rope_cos_sin_jax,
    _rsqrt_jax,
    _symmetric_row_int8_ste_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    _ve_forward_jax,
    compute_wave103_jax_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave103_int8_tables,
    init_wave103_jax_params,
    load_wave103_int8_tables_,
    prepare_wave103_step_weights,
    resolve_wave103_window_schedule,
)
from .wave104_emeans_adaptive_povm import (
    WAVE104_A2_BUCKET_TOK_CAP,
    WAVE104_A2_CLUSTER_CAP,
    WAVE104_A2_HEAD_VOCAB,
    WAVE104_A2_NUM_CLUSTERS,
    WAVE104_A2_TAIL_DIM,
    Wave104AdaptivePOVMConfig,
    init_wave104_a2_aux_state,
    wave104_adaptive_povm_loss_jax,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_12L_RESID_SCALE: float = 1.0 / math.sqrt(12.0)
WAVE104_S1_SQUEEZE_ALPHA: float = 0.50
WAVE104_S2_COINC_MAX: float = 4.0
WAVE104_S2_COINC_INIT_RAW: float = 0.25
WAVE104_READOUT_CHUNK_TOKENS: int = 4096
WAVE104_A2_BETA_FINE_SCALE_MIN: float = 0.25
WAVE104_A2_BETA_FINE_SCALE_MAX: float = 2.50
WAVE104_VALID_READOUT_MODES: tuple[str, ...] = ("full_rank", "adaptive_povm", "s1_squeeze", "s2_coinc")


@dataclass(frozen=True)
class Wave104JaxReadoutConfig:
    """Wave 104 readout config supporting `full_rank`, `adaptive_povm` (`A2`), `s1_squeeze`, `s2_coinc`."""

    readout_mode: str = "full_rank"
    d_model_ri: int = 2048
    vocab_size: int = WAVE103_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE103_ALT_VOCAB_PAD
    chunk_tokens: int = WAVE104_READOUT_CHUNK_TOKENS
    head_vocab: int = WAVE104_A2_HEAD_VOCAB
    num_clusters: int = WAVE104_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE104_A2_CLUSTER_CAP
    tail_dim: int = WAVE104_A2_TAIL_DIM
    bucket_tok_cap: int = WAVE104_A2_BUCKET_TOK_CAP
    squeeze_alpha: float = WAVE104_S1_SQUEEZE_ALPHA
    coinc_max: float = WAVE104_S2_COINC_MAX
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False
    w_eff_transposed_layout: bool = True

    def __post_init__(self) -> None:
        if self.readout_mode not in WAVE104_VALID_READOUT_MODES:
            raise ValueError(f"Unsupported readout_mode={self.readout_mode!r}")


@dataclass(frozen=True)
class Wave104JaxModelConfig:
    """Wave 104 `8L/12L x d_c=1024` JAX/Pallas model configuration (`<= 14` fields)."""

    d_c: int = 1024
    n_heads: int = 16
    num_layers: int = 8
    mlp_expansion: float = WAVE103_MLP_DENSE_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = WAVE103_BIPARTITE_MAT_DIM
    ve_num_phases: int = WAVE103_VE_PHASES
    num_ve_banks: int = WAVE103_NUM_VE_BANKS
    bos_token_id: int = WAVE103_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "none"
    gemm_layout: str = "split_4gemm"
    resid_scale: float = 1.0
    attn_cfg: Wave103BornAttnConfig = field(default_factory=Wave103BornAttnConfig)
    readout_cfg: Wave104JaxReadoutConfig = field(default_factory=Wave104JaxReadoutConfig)


def _to_w103_trunk_cfg(cfg: Wave104JaxModelConfig) -> Wave103JaxModelConfig:
    """Build compatible `Wave103JaxModelConfig` view for reusing Wave 103 trunk primitives."""
    rc = cfg.readout_cfg
    pol = str(cfg.remat_policy).strip().lower()
    w103_pol = "checkpoint_name_dots_attn" if pol.startswith("dots_attn") else pol
    return Wave103JaxModelConfig(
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
        remat_policy=w103_pol,
        gemm_layout=str(cfg.gemm_layout),
        resid_scale=float(cfg.resid_scale),
        attn_cfg=cfg.attn_cfg,
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode="full_rank",
            d_model_ri=int(rc.d_model_ri),
            vocab_size=int(rc.vocab_size),
            vocab_pad=int(rc.vocab_pad),
            chunk_tokens=int(rc.chunk_tokens),
            beta_floor_ratio=float(rc.beta_floor_ratio),
            beta_slope=float(rc.beta_slope),
            enable_int8_ste=bool(rc.enable_int8_ste),
            use_pallas_readout=False,
            w_eff_transposed_layout=bool(rc.w_eff_transposed_layout),
        ),
    )


def _to_a2_cfg(rc: Wave104JaxReadoutConfig) -> Wave104AdaptivePOVMConfig:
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


def init_wave104_aux_state(cfg: Wave104JaxModelConfig) -> dict[str, Any] | None:
    """Initialize non-trainable `aux_state` (`None` for `full_rank`/`s1`/`s2`, balanced tables for `A2`)."""
    if cfg.readout_cfg.readout_mode != "adaptive_povm":
        return None
    return init_wave104_a2_aux_state(_to_a2_cfg(cfg.readout_cfg))


def init_wave104_jax_params(cfg: Wave104JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 104 JAX parameter pytree across `full_rank`, `adaptive_povm`, `s1_squeeze`, `s2_coinc`."""
    params = init_wave103_jax_params(_to_w103_trunk_cfg(cfg), seed=int(seed))
    rng = np.random.default_rng(int(seed) + 104)
    rc, bf16 = cfg.readout_cfg, bool(cfg.bfloat16_weights)
    d_ri = int(rc.d_model_ri)
    ro = dict(params["readout"])

    if rc.readout_mode == "s1_squeeze":
        ro["sq_proj"] = {"weight": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)}
    elif rc.readout_mode == "s2_coinc":
        ro["coinc_raw"] = _np_to_param(np.array(WAVE104_S2_COINC_INIT_RAW, dtype=np.float32), False)
    elif rc.readout_mode == "adaptive_povm":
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

    params["readout"] = ro
    return params


def _positive_povm_weights(theta: Any, mask: Any) -> Any:
    th = theta.astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    return (hp * hp + WAVE103_POVM_WEIGHT_FLOOR) * mask


def prepare_wave104_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave104JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist per-step trunk and readout weights once per optimizer step outside `lax.scan`."""
    rc = cfg.readout_cfg
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))

    # Reuse Wave 103 trunk hoisting cleanly
    if rc.readout_mode == "adaptive_povm":
        dummy_ro = {
            "b_raw": params["readout"]["b_raw"],
            "povm_theta": jnp.zeros((int(rc.vocab_pad),), dtype=jnp.float32),
            "lo_bias": params["readout"]["lo_bias"],
            "vac_proj": params["readout"]["vac_proj"],
            "lo_proj": params["readout"]["lo_proj"],
            "w_vocab": jnp.zeros((int(rc.vocab_pad), int(rc.d_model_ri)), dtype=work_dt),
        }
        hoisted = prepare_wave103_step_weights({**params, "readout": dummy_ro}, None, _to_w103_trunk_cfg(cfg), eval_mode=eval_mode)
    else:
        hoisted = prepare_wave103_step_weights(params, None, _to_w103_trunk_cfg(cfg), eval_mode=eval_mode)

    ro_p = params["readout"]
    if rc.readout_mode == "s1_squeeze":
        hoisted["readout"]["sq_proj_w"] = ro_p["sq_proj"]["weight"].astype(work_dt)
    elif rc.readout_mode == "s2_coinc":
        g_c = ro_p["coinc_raw"].astype(jnp.float32)
        hoisted["readout"]["gamma_coinc"] = float(rc.coinc_max) * ((g_c * g_c) / (1.0 + g_c * g_c))
    elif rc.readout_mode == "adaptive_povm":
        if aux_state is None or "slot_mask" not in aux_state:
            raise ValueError("adaptive_povm requires aux_state['slot_mask'].")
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
        hoisted["readout"] = {
            "w_root_eff": w_root_eff,
            "w_root_pos": w_root_pos,
            "p_tail": ro_p["p_tail"].astype(work_dt),
            "w_fine_eff": w_fine_eff,
            "w_fine_pos": w_fine_pos,
            "beta_eff": hoisted["readout"]["beta_eff"],
            "beta_fine_ratio": bf_rat,
            "lo_bias": ro_p["lo_bias"].astype(jnp.float32),
            "lo_bias_fine": ro_p["lo_bias_fine"].astype(jnp.float32),
            "vac_proj_w": ro_p["vac_proj"]["weight"].astype(work_dt),
            "lo_proj_w": ro_p["lo_proj"]["weight"].astype(work_dt),
        }
    return hoisted


def _resolve_layer_remat_count(policy: str, num_layers: int) -> int:
    pol = str(policy).strip().lower()
    if pol == "none":
        return 0
    if pol in ("dots_attn_all", "checkpoint_name_dots_attn"):
        return int(num_layers)
    if pol.startswith("dots_attn_"):
        return min(int(num_layers), max(0, int(pol.split("_")[-1])))
    if pol == "half_6":
        return min(int(num_layers), 6)
    if pol == "half_2":
        return min(int(num_layers), 2)
    return int(num_layers)


def wave104_forward_features_from_hoisted(hoisted_w: dict[str, Any], tokens: Any, cfg: Wave104JaxModelConfig) -> Any:
    """Compute final trunk features `(B, T, 2*d_c)` with selective partial-layer `dots_attn` remat."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(cfg.d_c), int(cfg.n_heads), int(cfg.num_layers)
    w103_cfg = _to_w103_trunk_cfg(cfg)
    doc_ids = jnp.cumsum((idx == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, cfg.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_jax(d_c // n_h, idx.shape[1], dt)
    win_sched = resolve_wave103_window_schedule(n_tot, cfg.attn_cfg.window_size)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(cfg.remat_policy, n_tot)
    pol = str(cfg.remat_policy).strip().lower()
    use_dots_pol = pol.startswith("dots_attn") or pol == "checkpoint_name_dots_attn"

    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            sk = _rational_sigmoid_01_jax(hoisted_w["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
            x = x + sk * enc_states.pop()
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_from_hoisted(x_in, x0_in, bw, (c4, s4, d_id, v_l), w103_cfg, (win_l, float(cfg.resid_scale)))

        if idx_l < remat_n:
            ck_pol = (
                jax.checkpoint_policies.save_only_these_names("dots_attn")
                if use_dots_pol
                else jax.checkpoint_policies.dots_with_no_batch_dims_saveable
            )
            x = jax.checkpoint(_blk_fn, policy=ck_pol)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            x = _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x)


# ==============================================================================
# Single-Pass `one_hot`-Free Cubic $k$-Boson Coincidence Homodyne CE (`S2`)
# ==============================================================================
def _s2_coinc_prep(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> tuple[Any, ...]:
    s_c, d_c, gamma_c = ctrl
    _, v_valid, w_transposed = aux_meta
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_val = jnp.matmul(zc, w_eff if w_transposed else w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    r2 = r_val * r_val
    r3 = r2 * r_val
    r_eff = r_val + gamma_c * r3
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_eff - d_c[:, None])
    u2_e = u * u + float(cfg.ramp_eps)
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2_e * inv_rad), 0.0)
    c_mask = jnp.arange(w_pos.shape[0], dtype=jnp.int32) < int(v_valid)
    up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > float(cfg.up_switch), up_max, 1.0)
    u_s = up * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    z_t_s = jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1) + float(v_valid) * float(cfg.born_floor) * (inv_u ** 8)

    v_row = (yc >= 0) & (yc < int(v_valid))
    yc_safe = jnp.where(v_row, yc, 0)
    ry = r_eff[jnp.arange(r_eff.shape[0]), yc_safe]
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * ry - d_c)
    rad_y = jnp.sqrt(u_y * u_y + float(cfg.ramp_eps))
    fl = float(cfg.safe_div_floor)
    up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * float(cfg.ramp_eps) / jnp.maximum(rad_y + jnp.abs(u_y), fl)), fl)
    up_y_safe = jnp.minimum(up_y, float(cfg.up_switch))
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    return r_val, r2, r3, r_eff, inv_rad, inv_u, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos[yc_safe], p4_y * p4_y, c_mask


def _s2_coinc_fwd(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> Any:
    inv_denom, v_valid, _ = aux_meta
    _, _, _, _, _, inv_u, _, z_t_s, v_row, _, up_y, wp_y, phi_y, _ = _s2_coinc_prep(zc, w_eff, w_pos, ctrl, yc, aux_meta, cfg)
    fl = float(cfg.safe_div_floor)
    log_iy_lo = jnp.log(wp_y * phi_y + float(cfg.born_floor)) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= float(cfg.up_switch), log_iy_lo, log_iy_hi)
    log_z_fl = math.log(float(max(1, int(v_valid))) * float(cfg.born_floor)) + 8.0 * jnp.log(inv_u)
    log_z = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_z_fl), log_z_fl)
    return jnp.sum((log_z - log_iy) * v_row.astype(jnp.float32) * inv_denom)


def _s2_coinc_bwd(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig, g_out: Any
) -> tuple[Any, Any, Any, tuple[Any, Any, Any]]:
    s_c, _, gamma_c = ctrl
    inv_denom, _, w_transposed = aux_meta
    fl = float(cfg.safe_div_floor)
    r_val, r2, r3, r_eff, inv_rad, _, phi_s, z_t_s, v_row, yc_safe, up_y, wp_y, phi_y, c_mask = _s2_coinc_prep(
        zc, w_eff, w_pos, ctrl, yc, aux_meta, cfg
    )
    inv_z = jnp.where(z_t_s > 0.0, 1.0 / jnp.maximum(z_t_s, fl), 0.0)
    ratio_y = jnp.where(up_y <= float(cfg.up_switch), phi_y / (wp_y * phi_y + float(cfg.born_floor)), 1.0 / jnp.maximum(wp_y, fl))
    eff_g = g_out * inv_denom * v_row.astype(jnp.float32)
    di_phi = (eff_g[:, None] * inv_z[:, None]) * phi_s
    di_phi = di_phi.at[jnp.arange(zc.shape[0]), yc_safe].add(-eff_g * ratio_y)
    di_phi = jnp.where(c_mask[None, :], di_phi, 0.0)
    dwp_c = jnp.sum(di_phi, axis=0) * c_mask.astype(jnp.float32)
    dz_v = di_phi * w_pos[None, :] * (8.0 * inv_rad) * WAVE103_SINGLE_FOCK_SCALE
    ds_c = jnp.sum(dz_v * r_eff, axis=-1)
    dd_c = -jnp.sum(dz_v, axis=-1)
    dr_eff = dz_v * s_c[:, None]
    d_gamma = jnp.sum(dr_eff * r3)
    dr = (dr_eff * (1.0 + 3.0 * gamma_c * r2)).astype(zc.dtype)
    prec = jax.lax.Precision.HIGHEST if zc.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    d_zc = jnp.matmul(dr, w_eff.T if w_transposed else w_eff, preferred_element_type=jnp.float32, precision=prec).astype(zc.dtype)
    d_w_eff = jnp.matmul(zc.T if w_transposed else dr.T, dr if w_transposed else zc, preferred_element_type=jnp.float32, precision=prec)
    return d_zc, d_w_eff, dwp_c, (ds_c, dd_c, d_gamma)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(7,))
    def _w104_ro_scan_fn(
        z_ch: Any, w_eff: Any, w_pos: Any, s_ch: Any, d_ch: Any, gamma_c: Any, y_ch: Any, meta: tuple[int, bool, bool, Wave103ReadoutKernelConfig]
    ) -> Any:
        v_valid, w_trans, use_coinc, kcfg = meta
        inv_d = 1.0 / jnp.maximum(jnp.sum(((y_ch >= 0) & (y_ch < int(v_valid))).astype(jnp.float32)), 1.0)
        aux_m = (inv_d, int(v_valid), bool(w_trans))

        def _step(acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
            zc, sc, dc, yc = xs
            val = _s2_coinc_fwd(zc, w_eff, w_pos, (sc, dc, gamma_c), yc, aux_m, kcfg) if use_coinc else _jax_one_hot_free_ce_fwd(zc, w_eff, w_pos, (sc, dc), yc, aux_m, kcfg)
            return acc + val, None

        tot, _ = jax.lax.scan(_step, jnp.array(0.0, dtype=jnp.float32), (z_ch, s_ch, d_ch, y_ch))
        return tot

    def _w104_ro_fwd_vjp(
        z_ch: Any, w_eff: Any, w_pos: Any, s_ch: Any, d_ch: Any, gamma_c: Any, y_ch: Any, meta: tuple[int, bool, bool, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, tuple[Any, ...]]:
        return _w104_ro_scan_fn(z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch, meta), (z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch)

    def _w104_ro_bwd_vjp(
        meta: tuple[int, bool, bool, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: Any
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        v_valid, w_trans, use_coinc, kcfg = meta
        z_ch, w_eff, w_pos, s_ch, d_ch, gamma_c, y_ch = res
        inv_d = 1.0 / jnp.maximum(jnp.sum(((y_ch >= 0) & (y_ch < int(v_valid))).astype(jnp.float32)), 1.0)
        aux_m = (inv_d, int(v_valid), bool(w_trans))

        def _bwd(acc: tuple[Any, Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
            dw_a, dwp_a, dg_a = acc
            zc, sc, dc, yc = xs
            if use_coinc:
                dz_c, dw_c, dwp_c, (ds_c, dd_c, dg_c) = _s2_coinc_bwd(zc, w_eff, w_pos, (sc, dc, gamma_c), yc, aux_m, kcfg, g_out)
            else:
                dz_c, dw_c, dwp_c, (ds_c, dd_c), _ = _jax_one_hot_free_ce_bwd(zc, w_eff, w_pos, (sc, dc), yc, aux_m, kcfg, g_out)
                dg_c = jnp.array(0.0, dtype=jnp.float32)
            return (dw_a + dw_c.astype(jnp.float32), dwp_a + dwp_c, dg_a + dg_c), (dz_c, ds_c, dd_c)

        init_a = (jnp.zeros_like(w_eff, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32))
        (dw_tot, dwp_tot, dg_tot), (dz_ch, ds_ch, dd_ch) = jax.lax.scan(_bwd, init_a, (z_ch, s_ch, d_ch, y_ch))
        return dz_ch, dw_tot.astype(w_eff.dtype), dwp_tot, ds_ch, dd_ch, dg_tot, None

    _w104_ro_scan_fn.defvjp(_w104_ro_fwd_vjp, _w104_ro_bwd_vjp)


def wave104_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave104JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    return_aux: bool = False,
) -> Any:
    """Compute scalar CE loss across `full_rank`, `adaptive_povm`, `s1_squeeze`, and `s2_coinc` (`6` args <= 8)."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri = wave104_forward_features_from_hoisted(hoisted_w, idx, cfg)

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
    if rc.readout_mode == "s1_squeeze":
        sq_u = jnp.squeeze(_jmm(xc_proj, ro_h["sq_proj_w"].T), -1).reshape(-1)
        g_sq = 1.0 + float(rc.squeeze_alpha) * (sq_u * _rsqrt_jax(1.0 + sq_u * sq_u, exact_r))
        row_scale = row_scale * g_sq
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    z_flat = xc_norm.reshape(-1, d_ri)
    y_flat = tgt.reshape(-1).astype(jnp.int32)

    if rc.readout_mode == "adaptive_povm":
        if aux_state is None:
            raise ValueError("adaptive_povm requires aux_state.")
        loss = wave104_adaptive_povm_loss_jax(z_flat, y_flat, ro_h, aux_state, (row_scale, row_detune), _to_a2_cfg(rc))
        return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss

    n_tok = z_flat.shape[0]
    c_sz = max(1, min(int(rc.chunk_tokens), n_tok))
    pad_tok = (c_sz - (n_tok % c_sz)) % c_sz
    if pad_tok > 0:
        z_flat = jnp.pad(z_flat, ((0, pad_tok), (0, 0)))
        row_scale = jnp.pad(row_scale, (0, pad_tok))
        row_detune = jnp.pad(row_detune, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)

    n_chunks = z_flat.shape[0] // c_sz
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_sz,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    gamma_c = ro_h["gamma_coinc"] if rc.readout_mode == "s2_coinc" else jnp.array(0.0, dtype=jnp.float32)
    loss = _w104_ro_scan_fn(
        z_flat.reshape(n_chunks, c_sz, d_ri),
        ro_h["w_eff"],
        ro_h["w_pos"],
        row_scale.reshape(n_chunks, c_sz),
        row_detune.reshape(n_chunks, c_sz),
        gamma_c,
        y_flat.reshape(n_chunks, c_sz),
        (v_valid, bool(rc.w_eff_transposed_layout), rc.readout_mode == "s2_coinc", kcfg),
    )
    return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss


def wave104_jax_forward_loss(
    params: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave104JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
) -> Any:
    """End-to-end Wave 104 forward loss (`7` args <= 8)."""
    hoisted_w = prepare_wave104_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave104_forward_loss_from_hoisted(hoisted_w, tokens, targets, cfg, aux_state=aux_state, return_aux=return_aux)


def wave104_jax_forward_features(
    params: dict[str, Any], tokens: Any, cfg: Wave104JaxModelConfig, aux_state: dict[str, Any] | None = None, eval_mode: bool = False
) -> Any:
    """Compute final normalized trunk features `(B, T, 2*d_c)` (`5` args <= 8)."""
    hoisted_w = prepare_wave104_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave104_forward_features_from_hoisted(hoisted_w, tokens, cfg)


def save_wave104_checkpoint_as_torch_pt(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave104JaxModelConfig, path: Path | str
) -> Path:
    """Atomically save Wave 104 checkpoint as `.pt` (compatible with Wave 103 & Wave 104 evaluators)."""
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


def load_torch_pt_into_wave104_jax(ckpt_path: Path | str) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Load Wave 104 `.pt` checkpoint into `(params, aux_state, cfg_dict, meta)`."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    cfg_dict = dict(blob.get("cfg", {}))
    aux_state: dict[str, Any] = {}
    for k in list(sd.keys()):
        if k.startswith("readout.aux_"):
            aux_state[k[len("readout.aux_") :]] = _torch_tensor_to_leaf(sd.pop(k))
    params = _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in sd.items()})
    return params, (aux_state if aux_state else None), cfg_dict, dict(blob.get("meta", {}))


def quantize_wave104_readout_int8_(params: dict[str, Any]) -> dict[str, Any]:
    """Quantize readout weight tables (`w_vocab` or `w_root`/`w_fine`) to exact `int8` grid (`INT8_DELTA == 0.0`)."""
    new_ro = dict(params["readout"])
    for key in ("w_vocab", "w_root", "w_fine"):
        if key not in new_ro:
            continue
        orig_t = _leaf_to_torch_tensor(new_ro[key])
        want_bf16 = orig_t.dtype == torch.bfloat16
        arr_2d = orig_t.float().numpy().reshape(-1, orig_t.shape[-1])
        q_w, sc_w = _np_quantize_w_vocab_int8(arr_2d)
        deq = (q_w.astype(np.float32) * sc_w).reshape(orig_t.shape)
        new_ro[key] = _np_to_param(deq, want_bf16)
    return {**params, "readout": new_ro}


def export_wave104_int8_tables(params: dict[str, Any]) -> dict[str, Any]:
    """Export `int8` phase tables and readout weight tables (`w_vocab` or `w_root`/`w_fine`)."""
    out = export_wave103_int8_tables(params, include_w_vocab=True)
    for key in ("w_root", "w_fine"):
        if key in params["readout"]:
            t = _leaf_to_torch_tensor(params["readout"][key])
            q_w, sc_w = _np_quantize_w_vocab_int8(t.float().numpy().reshape(-1, t.shape[-1]))
            out[f"{key}_q"] = q_w.reshape(t.shape)
            out[f"{key}_scale"] = sc_w.reshape(*t.shape[:-1], 1)
    return out


def load_wave104_int8_tables_(params: dict[str, Any], exported: dict[str, Any]) -> dict[str, Any]:
    """Reload exported `int8` phases & readout tables into `params` (`INT8_DELTA == 0.0`)."""
    out = load_wave103_int8_tables_(params, exported)
    new_ro = dict(out["readout"])
    for key in ("w_root", "w_fine"):
        if f"{key}_q" in exported and key in new_ro:
            want_bf16 = _leaf_to_torch_tensor(new_ro[key]).dtype == torch.bfloat16
            deq = exported[f"{key}_q"].astype(np.float32) * exported[f"{key}_scale"].astype(np.float32)
            new_ro[key] = _np_to_param(deq, want_bf16)
    return {**out, "readout": new_ro}


def compute_wave104_analytical_flops_per_token(cfg: Wave104JaxModelConfig, seq_len: int, batch_tokens_per_step: int = 65_536) -> dict[str, float]:
    """Compute exact `model_flops_per_tok` and `executed_flops_per_tok` for Wave 104 modes."""
    base = compute_wave103_jax_analytical_flops_per_token(_to_w103_trunk_cfg(cfg), int(seq_len), int(batch_tokens_per_step))
    rc = cfg.readout_cfg
    if rc.readout_mode == "adaptive_povm":
        d_ri = float(rc.d_model_ri)
        old_ro_fwd = 2.0 * d_ri * float(rc.vocab_pad) + 2.0 * d_ri * 5.0
        # Root (V_head + K) + shared St(2048, d_tail) proj + tail cluster (0.20 avg tail freq * C_max * d_tail)
        a2_ro_fwd = 2.0 * d_ri * float(rc.head_vocab + rc.num_clusters) + 2.0 * d_ri * float(rc.tail_dim) + 2.0 * 0.25 * float(rc.tail_dim) * float(rc.cluster_cap)
        delta_model = 3.0 * (a2_ro_fwd - old_ro_fwd)
        delta_exec = 4.0 * (a2_ro_fwd - old_ro_fwd)
        return {
            **base,
            "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + delta_model),
            "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + delta_exec),
        }
    return base


__all__ = [
    "WAVE104_12L_RESID_SCALE",
    "WAVE104_A2_BETA_FINE_SCALE_MAX",
    "WAVE104_A2_BETA_FINE_SCALE_MIN",
    "WAVE104_READOUT_CHUNK_TOKENS",
    "WAVE104_S1_SQUEEZE_ALPHA",
    "WAVE104_S2_COINC_INIT_RAW",
    "WAVE104_S2_COINC_MAX",
    "WAVE104_VALID_READOUT_MODES",
    "Wave104JaxModelConfig",
    "Wave104JaxReadoutConfig",
    "compute_wave104_analytical_flops_per_token",
    "count_wave103_parameter_breakdown",
    "export_wave104_int8_tables",
    "init_wave104_aux_state",
    "init_wave104_jax_params",
    "load_torch_pt_into_wave104_jax",
    "load_wave104_int8_tables_",
    "prepare_wave104_step_weights",
    "quantize_wave104_readout_int8_",
    "save_wave104_checkpoint_as_torch_pt",
    "wave104_forward_features_from_hoisted",
    "wave104_forward_loss_from_hoisted",
    "wave104_jax_forward_features",
    "wave104_jax_forward_loss",
]
