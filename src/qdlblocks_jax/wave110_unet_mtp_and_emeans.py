r"""Wave 110 Pure-Quantum JAX/Pallas Building Blocks: `SU(2)` U-Net Mirror Skips & Train-Only `t+2` MTP (`P11`).

When to Use This Building Block:
- Use `Wave110JaxModelConfig`, `apply_su2_cayley_mirror_skip_jax`, `compute_train_only_t2_root_mtp_loss_jax`,
  `init_wave110_jax_params`, `prepare_wave110_step_weights`, `wave110_forward_features_from_hoisted`,
  `wave110_forward_loss_from_hoisted`, and `make_wave110_jax_train_step` for Wave 110 (`EXPERIMENT_PLAN_130.md`)
  architectural ablations on `v6e-1` without mutating frozen Waves 95–109.

Why It Was Built & Provenance (`Wave 110` / `EXPERIMENT_PLAN_130.md` / Rule 6):
- Composes Wave 109's `8L×768` (`p2_p4` quartic Born + progressive window + `rope_base=4096.0`) and
  Wave 108's single-sort batched MXU `A2+S2` readout with two zero-`exp`/zero-`softmax`/zero-`relu` upgrades:
  1. **Per-Head Norm-Preserving `SU(2)` Cayley U-Net Mirror Skips (`U1`)**: Replaces the single-scalar additive
     skip `x + sk * enc` with exact rational-Cayley `SU(2)` complex beamsplitters
     $|\psi'_h\rangle = c_h |x_h\rangle + s_h e^{i\phi_h} |\tilde{e}_h\rangle$ ($c_h^2 + s_h^2 \equiv 1$,
     $|e^{i\phi_h}| \equiv 1$, `0` trig/exp/sigmoid, `96` scalar params, `0` extra GEMMs).
  2. **Train-Only `t+2` Root-Cluster MTP (`M1` / `P11`)**: Applies a train-only complex unitary shift
     $W_{\text{mtp}} \in U(d_c)$ (`complex_unitary` + `NS-2`, stripped at inference for `0` extra inference FLOPs)
     to predict strictly `<BOS>`-document-isolated `t+2` targets through Stage-1 `8,224`-way `A2+S2` root+cluster
     POVM readout (`< 4%` extra train FLOPs).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    Wave103ReadoutKernelConfig,
)
from .wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _complex_rms_norm_jax,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _np_polar_complex,
    _np_to_param,
    _packed_complex_linear_jax,
    _psi0_highway_jax,
    _rational_sigmoid_01_jax,
    _readin_forward_jax,
    _rsqrt_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    _ve_forward_jax,
)
from .wave104_sharpening_and_model import _resolve_layer_remat_count
from .wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from .wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax
from .wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
    build_wave109_jax_train_state,
    partition_wave109_jax_params,
    resolve_wave109_effective_lrs,
)
from .wave109_pallas_kernels import resolve_wave109_window_schedule
from .wave109_pallas_model import (
    Wave109JaxModelConfig,
    _block_forward_w109_from_hoisted,
    _rope_cos_sin_w109_jax,
    init_wave109_aux_state,
    init_wave109_jax_params,
    prepare_wave109_step_weights,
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
# Synchronized with EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
WAVE110_SU2_SKIP_T_INIT: float = 0.15
WAVE110_SU2_SKIP_PHASE_INIT: float = 0.0
WAVE110_MTP_DEFAULT_WEIGHT: float = 0.20
WAVE110_EMEANS_REFRESH_TAU: float = 0.25
WAVE110_VALID_SKIP_MODES: tuple[str, ...] = ("additive", "su2_cayley")


@dataclass(frozen=True)
class Wave110JaxModelConfig:
    """Wave 110 flag-free model config composing `Wave109JaxModelConfig` (`4` fields <= 8)."""

    base: Wave109JaxModelConfig = field(default_factory=Wave109JaxModelConfig)
    skip_mode: str = "additive"  # "additive" | "su2_cayley"
    mtp_weight: float = 0.0
    emeans_refresh_tau: float = 0.0

    def __post_init__(self) -> None:
        if str(self.skip_mode) not in WAVE110_VALID_SKIP_MODES:
            raise ValueError(f"Unsupported skip_mode={self.skip_mode!r}")
        if float(self.mtp_weight) < 0.0:
            raise ValueError(f"mtp_weight must be >= 0.0, got {self.mtp_weight}")


def apply_su2_cayley_mirror_skip_np(
    x_dec: np.ndarray,
    x_enc: np.ndarray,
    skip_t: np.ndarray,
    skip_p: np.ndarray,
    n_heads: int,
) -> np.ndarray:
    """Exact NumPy reference for per-head norm-preserving `SU(2)` Cayley complex mirror skip (`5` args <= 8)."""
    bsz, seq_t, two_dc = x_dec.shape
    d_c = two_dc // 2
    d_h = d_c // int(n_heads)
    dr = x_dec[..., :d_c].astype(np.float32).reshape(bsz, seq_t, n_heads, d_h)
    di = x_dec[..., d_c:].astype(np.float32).reshape(bsz, seq_t, n_heads, d_h)
    er = x_enc[..., :d_c].astype(np.float32).reshape(bsz, seq_t, n_heads, d_h)
    ei = x_enc[..., d_c:].astype(np.float32).reshape(bsz, seq_t, n_heads, d_h)

    dec_norm = np.sqrt(np.sum(dr * dr + di * di, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    enc_inv = 1.0 / np.sqrt(np.sum(er * er + ei * ei, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    scale = dec_norm * enc_inv
    er_m, ei_m = er * scale, ei * scale

    t = np.asarray(skip_t, dtype=np.float32).reshape(1, 1, n_heads, 1)
    p = np.asarray(skip_p, dtype=np.float32).reshape(1, 1, n_heads, 1)
    t2, p2 = t * t, p * p
    c_h, s_h = (1.0 - t2) / (1.0 + t2), (2.0 * t) / (1.0 + t2)
    pr_h, pi_h = (1.0 - p2) / (1.0 + p2), (2.0 * p) / (1.0 + p2)

    er_rot = pr_h * er_m - pi_h * ei_m
    ei_rot = pi_h * er_m + pr_h * ei_m
    out_r = (c_h * dr + s_h * er_rot).reshape(bsz, seq_t, d_c)
    out_i = (c_h * di + s_h * ei_rot).reshape(bsz, seq_t, d_c)
    return np.concatenate([out_r, out_i], axis=-1).astype(x_dec.dtype)


def apply_su2_cayley_mirror_skip_jax(
    x_dec: Any,
    x_enc: Any,
    skip_t: Any,
    skip_p: Any,
    n_heads: int,
) -> Any:
    """Per-head norm-preserving `SU(2)` rational-Cayley complex mirror skip (`0` exp/sigmoid/trig, `5` args <= 8)."""
    bsz, seq_t, two_dc = x_dec.shape
    d_c = two_dc // 2
    d_h = d_c // int(n_heads)
    dt = x_dec.dtype
    exact_r = dt == jnp.float32

    dr = x_dec[..., :d_c].astype(jnp.float32).reshape(bsz, seq_t, n_heads, d_h)
    di = x_dec[..., d_c:].astype(jnp.float32).reshape(bsz, seq_t, n_heads, d_h)
    er = x_enc[..., :d_c].astype(jnp.float32).reshape(bsz, seq_t, n_heads, d_h)
    ei = x_enc[..., d_c:].astype(jnp.float32).reshape(bsz, seq_t, n_heads, d_h)

    dec_norm = jnp.sqrt(jnp.sum(dr * dr + di * di, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    enc_inv = _rsqrt_jax(jnp.sum(er * er + ei * ei, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)
    scale = dec_norm * enc_inv
    er_m, ei_m = er * scale, ei * scale

    t = skip_t.astype(jnp.float32).reshape(1, 1, n_heads, 1)
    p = skip_p.astype(jnp.float32).reshape(1, 1, n_heads, 1)
    t2, p2 = t * t, p * p
    c_h, s_h = (1.0 - t2) / (1.0 + t2), (2.0 * t) / (1.0 + t2)
    pr_h, pi_h = (1.0 - p2) / (1.0 + p2), (2.0 * p) / (1.0 + p2)

    er_rot = pr_h * er_m - pi_h * ei_m
    ei_rot = pi_h * er_m + pr_h * ei_m
    out_r = (c_h * dr + s_h * er_rot).reshape(bsz, seq_t, d_c).astype(dt)
    out_i = (c_h * di + s_h * ei_rot).reshape(bsz, seq_t, d_c).astype(dt)
    return jnp.concatenate((out_r, out_i), axis=-1)


def init_wave110_aux_state(cfg: Wave110JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 110 `A2+S2` `aux_state` via Wave 109."""
    return init_wave109_aux_state(cfg.base)


def init_wave110_jax_params(cfg: Wave110JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 110 parameter pytree with optional `SU(2)` skips & train-only `mtp_unitary`."""
    params = init_wave109_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 110)
    n_half = int(cfg.base.num_layers) // 2
    n_h = int(cfg.base.n_heads)
    if str(cfg.skip_mode) == "su2_cayley":
        params["su2_skip_t"] = _np_to_param(
            np.full((n_half, n_h), WAVE110_SU2_SKIP_T_INIT, dtype=np.float32), False
        )
        params["su2_skip_p"] = _np_to_param(
            np.full((n_half, n_h), WAVE110_SU2_SKIP_PHASE_INIT, dtype=np.float32), False
        )
    if float(cfg.mtp_weight) > 0.0:
        d_c = int(cfg.base.d_c)
        bf16 = bool(cfg.base.bfloat16_weights)
        u_re, u_im = _np_polar_complex(d_c, d_c, rng)
        params["mtp_unitary"] = {
            "weight_re": _np_to_param(u_re, bf16),
            "weight_im": _np_to_param(u_im, bf16),
        }
    return params


def strip_wave110_mtp_for_inference(params: dict[str, Any]) -> dict[str, Any]:
    """Return shallow copy of `params` without train-only `mtp_unitary` (`0` inference overhead)."""
    return {k: v for k, v in params.items() if k != "mtp_unitary"}


def prepare_wave110_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave110JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 110 trunk + optional `SU(2)` skips + optional train-only `mtp_unitary`."""
    hoisted = prepare_wave109_step_weights(params, aux_state, cfg.base, eval_mode=bool(eval_mode))
    work_dt = jnp.bfloat16 if bool(cfg.base.bfloat16_weights) else jnp.float32
    if str(cfg.skip_mode) == "su2_cayley" and "su2_skip_t" in params:
        hoisted["su2_skip_t"] = params["su2_skip_t"]
        hoisted["su2_skip_p"] = params["su2_skip_p"]
    if (not bool(eval_mode)) and float(cfg.mtp_weight) > 0.0 and "mtp_unitary" in params:
        mp = params["mtp_unitary"]
        hoisted["mtp_unitary"] = {
            "weight_re": mp["weight_re"].astype(work_dt),
            "weight_im": mp["weight_im"].astype(work_dt),
        }
    return hoisted


def wave110_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave110JaxModelConfig
) -> tuple[Any, Any]:
    """Compute final normalized Wave 110 trunk features `(B, T, 2*d_c)` and `doc_ids` (`3` args <= 8)."""
    bcfg = cfg.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(bcfg.d_c), int(bcfg.n_heads), int(bcfg.num_layers)
    doc_ids = jnp.cumsum((idx == int(bcfg.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, bcfg.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_c // n_h, idx.shape[1], dt, float(bcfg.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, bcfg.attn_cfg.window_size, bcfg.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(bcfg.remat_policy, n_tot)
    pol = str(bcfg.remat_policy).strip().lower()
    use_dots_pol = pol.startswith("dots_attn") or pol == "checkpoint_name_dots_attn"
    use_su2 = str(cfg.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w

    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            if use_su2:
                dec_i = idx_l - n_half
                x = apply_su2_cayley_mirror_skip_jax(
                    x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h
                )
            else:
                sk = _rational_sigmoid_01_jax(hoisted_w["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
                x = x + sk * enc_x
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w109_from_hoisted(x_in, x0_in, bw, (c4, s4, d_id, v_l), bcfg, (win_l, float(bcfg.resid_scale)))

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
    return _complex_rms_norm_jax(x), doc_ids


def build_doc_isolated_t2_targets_np(targets: np.ndarray, doc_ids: np.ndarray, vocab_size: int) -> np.ndarray:
    """Build strictly `<BOS>`-document-isolated `t+2` target array (`-1` across doc boundary or final pos)."""
    tgt = np.asarray(targets, dtype=np.int32)
    dids = np.asarray(doc_ids, dtype=np.int32)
    bsz, seq_t = tgt.shape
    if seq_t <= 1:
        return np.full((bsz, seq_t), -1, dtype=np.int32)
    same_doc = dids[:, :-1] == dids[:, 1:]
    valid_next = (tgt[:, 1:] >= 0) & (tgt[:, 1:] < int(vocab_size))
    t2_prefix = np.where(same_doc & valid_next, tgt[:, 1:], -1).astype(np.int32)
    return np.concatenate([t2_prefix, np.full((bsz, 1), -1, dtype=np.int32)], axis=1)


def compute_train_only_t2_root_mtp_loss_jax(
    xc_norm: Any,
    tgt: Any,
    doc_ids: Any,
    hoisted_w: dict[str, Any],
    aux_state: dict[str, Any],
    ctrl_flat: tuple[Any, Any],
    cfg: Wave110JaxModelConfig,
) -> Any:
    """Compute `<BOS>`-isolated train-only `t+2` Stage-1 `8,224`-way root+cluster Born CE loss (`7` args <= 8)."""
    bsz, seq_t, d_ri = xc_norm.shape
    if seq_t <= 1 or "mtp_unitary" not in hoisted_w:
        return jnp.array(0.0, dtype=jnp.float32)
    rc = cfg.base.readout_cfg
    v_valid, v_head, k_cl = int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters)
    work_dt = xc_norm.dtype
    exact_r = work_dt == jnp.float32

    same_doc = doc_ids[:, :-1] == doc_ids[:, 1:]
    valid_next = (tgt[:, 1:] >= 0) & (tgt[:, 1:] < v_valid)
    t2_prefix = jnp.where(same_doc & valid_next, tgt[:, 1:], -1)
    y_t2 = jnp.concatenate((t2_prefix, jnp.full((bsz, 1), -1, dtype=jnp.int32)), axis=1).reshape(-1)

    tok_cluster = jax.lax.stop_gradient(aux_state["tok_cluster"])
    valid_t2 = (y_t2 >= 0) & (y_t2 < v_valid)
    y_safe = jnp.where(valid_t2, y_t2, 0)
    is_tail = valid_t2 & (y_t2 >= v_head)
    y_root_t2 = jnp.where(valid_t2, jnp.where(is_tail, v_head + tok_cluster[y_safe], y_safe), -1)

    h_shift = _packed_complex_linear_jax(xc_norm, hoisted_w["mtp_unitary"])
    h_f = h_shift.astype(jnp.float32)
    z_t2 = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    z_flat = z_t2.reshape(-1, d_ri)

    n_tok = bsz * seq_t
    c_root = min(int(rc.chunk_tokens), n_tok)
    if n_tok % c_root != 0:
        c_root = n_tok
    n_ch_root = n_tok // c_root
    s_root, d_root = ctrl_flat
    ro_h = hoisted_w["readout"]
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_root,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    loss_t2_raw = _w104_ro_scan_fn(
        z_flat.reshape(n_ch_root, c_root, d_ri),
        ro_h["w_root_eff"],
        ro_h["w_root_pos"],
        s_root.reshape(n_ch_root, c_root),
        d_root.reshape(n_ch_root, c_root),
        ro_h["gamma_coinc"],
        y_root_t2.reshape(n_ch_root, c_root).astype(jnp.int32),
        (v_head + k_cl, False, True, kcfg),
    )
    # Note: `_w104_ro_scan_fn` divides by `n_valid` internally (returns mean CE over valid `y >= 0`)
    has_any = jnp.any(valid_t2)
    return jnp.where(has_any, loss_t2_raw.astype(jnp.float32), 0.0)


def wave110_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave110JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
) -> Any:
    """Compute scalar Wave 110 CE loss (`t+1` A2+S2 + optional train-only `t+2` root MTP, `7` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 110 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave110_forward_features_from_hoisted(hoisted_w, idx, cfg)

    rc = cfg.base.readout_cfg
    d_ri = int(rc.d_model_ri)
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

    loss_ar = wave108_fused_a2s2_loss_jax(
        xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32), ro_h, aux_state, (row_scale, row_detune), rc.to_w106_ro_cfg()
    )
    loss_tot = loss_ar
    if (not bool(eval_mode)) and float(cfg.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(
            xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), cfg
        )
        loss_tot = loss_ar + float(cfg.mtp_weight) * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def _wave110_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any, Any],
    static_bundle: tuple[Wave110JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Wave 110 hoisted `jax.vjp` Riemannian step body (`6` args <= 8)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, lr_scales_5d, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave110_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave110_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True)
        return wave110_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=False), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (loss_m, xc_m), g_m = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + loss_m, jax.tree_util.tree_map(lambda ga, gm: ga + gm.astype(jnp.float32), carry[1], g_m)), xc_m

    (loss_sum, g_hoist_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    g_hoist_avg = jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_hoist_sum, hoisted_w)
    (grads,) = hoist_vjp(g_hoist_avg)

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    m_frac = jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP))))
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + m_frac * jnp.asarray(
        WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32
    )

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    clip_n = float(opt_meta.get("grad_clip_norm", WAVE107_GLOBAL_GRAD_CLIP_NORM))
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), clip_n)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    muon_s, phase_s, hroot_s, hfine_s, other_s = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]
    new_leaves, new_muon = _apply_w109_riemannian_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * muon_s * opt_meta["muon_lr"], mom
    )

    wd_mode = str(opt_meta.get("wd_mode", "cautious"))
    head_wd = float(opt_meta.get("head_wd", 0.0))
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_leaf, wd_leaf = lr_mult * phase_s * opt_meta["phase"], 0.0
        elif bkt == "head_root":
            lr_leaf, wd_leaf = lr_mult * hroot_s * opt_meta["head_root"], head_wd
        elif bkt == "head_fine":
            lr_leaf, wd_leaf = lr_mult * hfine_s * opt_meta["head_fine"], head_wd
        elif bkt == "beta":
            lr_leaf, wd_leaf = lr_mult * other_s * beta_mult * opt_meta["beta"], 0.0
        else:
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta[bkt], 0.0

        pn, mn, vn = _adamw_w109_update_leaf(
            new_leaves[idx_i], grad_leaves[idx_i], (new_adam_m[p], new_adam_v[p]), step_f, lr_leaf, (wd_leaf, wd_mode)
        )
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    all_new_finite = jnp.array(True)
    for lf in new_leaves:
        all_new_finite = all_new_finite & jnp.all(jnp.isfinite(lf))
    all_ok = jnp.isfinite(loss_sum) & grads_finite & all_new_finite

    safe_leaves = [jnp.where(all_ok, n_lf, o_lf) for n_lf, o_lf in zip(new_leaves, leaves)]
    safe_muon = {k: jnp.where(all_ok, new_muon[k], opt_state["muon_buf"][k]) for k in new_muon}
    safe_adam_m = {k: jnp.where(all_ok, new_adam_m[k], opt_state["adam_m"][k]) for k in new_adam_m}
    safe_adam_v = {k: jnp.where(all_ok, new_adam_v[k], opt_state["adam_v"][k]) for k in new_adam_v}
    step_out = jnp.where(all_ok, step_i, opt_state["step"])
    skip_out = opt_state["skipped_steps"] + jnp.where(all_ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32))

    new_params = jax.tree_util.tree_unflatten(treedef, safe_leaves)
    new_opt = {"step": step_out, "skipped_steps": skip_out, "muon_buf": safe_muon, "adam_m": safe_adam_m, "adam_v": safe_adam_v}
    xc_raw = xc_all[:cap_k] if (cap_k > 0 and xc_all is not None) else jnp.zeros((1,), dtype=jnp.float32)
    xc_cap = jnp.where(all_ok, xc_raw, jnp.zeros_like(xc_raw))
    loss_out = jnp.where(all_ok, loss_sum * inv_ga, jnp.array(0.0, dtype=jnp.float32))
    return new_params, new_opt, loss_out, xc_cap


def make_wave110_jax_train_step(model_cfg: Wave110JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 110 step with `donate_argnums=(0, 1)` (`3` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("make_wave110_jax_train_step requires JAX.")
    cap_k = max(0, int(k_capture))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        lr_scales_5d: Any,
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave110_grad_accum_and_update(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, beta_mult), (model_cfg, opt_meta, cap_k)
        )

    return _train_step


def save_wave110_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave110JaxModelConfig, path: Path, aux_state: dict[str, Any] | None = None
) -> Path:
    """Save Wave 110 checkpoint into PyTorch `.pt` (stripping train-only `mtp_unitary` for inference)."""
    clean_p = strip_wave110_mtp_for_inference(params)
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(clean_p).items()}
    if aux_state is not None:
        for ak, av in aux_state.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": f"wave110_{cfg.skip_mode}", "cfg": asdict(cfg), "state_dict": flat_sd}, str(path))
    return path


def load_torch_pt_into_wave110_jax(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], str]:
    """Load Wave 110 `.pt` checkpoint into host JAX/NumPy pytree + `aux_state` + config dict."""
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    flat_p: dict[str, Any] = {}
    aux_s: dict[str, Any] = {}
    for k, v in sd.items():
        if k.startswith("readout.aux_"):
            aux_s[k[len("readout.aux_") :]] = np.asarray(v.cpu().numpy())
        else:
            flat_p[k] = _torch_tensor_to_leaf(v)
    return _unflatten_params(flat_p), (aux_s if aux_s else None), dict(blob.get("cfg", {})), str(blob.get("arch", ""))
