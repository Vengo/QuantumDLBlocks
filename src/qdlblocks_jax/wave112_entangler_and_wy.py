r"""Wave 112 Pure-Quantum JAX/Pallas Building Blocks: Entangler Resurrection & Compact-WY Curvature Damping.

When to Use This Building Block:
- Use `Wave112JaxModelConfig`, `init_wave112_jax_params`, `init_wave112_aux_state`,
  `partition_wave112_jax_params`, `build_wave112_jax_train_state`, `prepare_wave112_step_weights`,
  `wave112_forward_features_from_hoisted`, `wave112_forward_loss_from_hoisted`,
  `make_wave112_jax_train_step`, and `save_wave112_checkpoint_as_torch_pt` for Wave 112
  (`EXPERIMENT_PLAN_132.md`) entangler & Compact-WY ablations and flagship runs without mutating
  frozen Waves 95–110.

Why It Was Built & Provenance (`Wave 112` / `EXPERIMENT_PLAN_132.md` / Rule 3, Rule 6, Rule 7):
- Addresses two root causes discovered by Wave 111's FP32 Central FD-HVP loss-surface audit
  (`w111_loss_surface.json`, `w111_6l768_loss_surface.json`, `w111_cuda_trajectory_loss_surface.json`):
  1. **Bipartite Entangler Resurrection (`entangler_mode`)**:
     - `"none"`: Removes the dead entangler cleanly for free MFU (`0` params, baseline control).
     - `"inline_unitary"`: Removes the `22.6x`–`45.3x` `inv_n` Frobenius norm collapse, initializes
       `u_a, u_b` near identity via exact polar retraction `polar(I + eps * skew)`, sets
       `pswap_theta = 0`, `ctrl_phi = 0`, and applies `x = U_bip(x)` directly (exact linear
       norm-preserving unitary, exact Step-0 identity, `O(1)` Step-0 gradient flow, zero gate).
     - `"su2_cayley"`: Restores exact unit RMS per bipartite block (`rsqrt(mean(re^2+im^2)+eps)`),
       initializes `u_a, u_b` near identity, and mixes `x` with `U_bip(h_ent)` via per-head
       norm-preserving `SU(2)` rational-Cayley beamsplitter (slope `2.0` at `t=0`, zero dead zone).
  2. **Compact-WY Curvature Damping (`wy_mode = "damped"`)**:
     - Adds `_complex_rms_norm_jax(x)` pre-norm before `proj_k` & `alpha_gate_proj`, scales
       `g_raw` by `1 / sqrt(2 * d_c)`, caps per-token Householder phase with rational Cayley
       bound `alpha_max = 1 / sqrt(32) ~= 0.1768`, and routes `compact_wy.alpha_gate_proj.weight`
       into `real_muon` (Polar Express + cautious WD) instead of `60x` zero-WD `scalar`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_REAL_MUON_MIN_DIM,
)
from .wave103_pallas_kernels import (
    HAS_JAX,
    _mm_prec,
    wave103_pallas_bipartite_32x32,
    wave103_pallas_compact_wy_householder,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_COMPACT_WY_HEAD_DIM,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    WAVE103_VAC_SCALE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_linear_split_jax,
    _complex_rms_norm_jax,
    _flatten_params,
    _int8_phase_ste_table_jax,
    _jmm,
    _leaf_to_torch_tensor,
    _make_2x2_complex_block,
    _np_to_param,
    _packed_complex_linear_jax,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _readin_forward_jax,
    _rsqrt_jax,
    _symmetric_row_int8_ste_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    _ve_forward_jax,
)
from .wave104_sharpening_and_model import (
    WAVE104_A2_BETA_FINE_SCALE_MAX,
    WAVE104_A2_BETA_FINE_SCALE_MIN,
    _resolve_layer_remat_count,
)
from .wave105_a2s2_and_capped_beta import compute_capped_beta_eff_jax
from .wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
    _polar_retract_complex_np,
)
from .wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax
from .wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
    build_wave109_jax_train_state,
    partition_wave109_jax_params,
)
from .wave109_pallas_kernels import (
    Wave109BornAttnConfig,
    resolve_wave109_window_schedule,
    wave109_pallas_flash_born_attention,
)
from .wave109_pallas_model import (
    _positive_povm_weights_w109,
    _rope_cos_sin_w109_jax,
    resolve_wave109_bipartite_layout,
)
from .wave110_unet_mtp_and_emeans import (
    Wave110JaxModelConfig,
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
    init_wave110_aux_state,
    init_wave110_jax_params,
    strip_wave110_mtp_for_inference,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_132.md Section 3
# ==============================================================================
WAVE112_VALID_ENTANGLER_MODES: tuple[str, ...] = ("none", "inline_unitary", "su2_cayley", "legacy")
WAVE112_VALID_WY_MODES: tuple[str, ...] = ("legacy", "damped")
WAVE112_ENT_NEAR_ID_EPS: float = 0.02
WAVE112_ENT_CAYLEY_NEAR_ID_EPS: float = 0.05
WAVE112_ENT_SU2_T_INIT: float = 0.05
WAVE112_ENT_SU2_P_INIT: float = 0.0
WAVE112_ENT_PSWAP_ZERO_INIT: float = 0.0
WAVE112_WY_CHUNK_SIZE: int = 32
WAVE112_WY_ALPHA_MAX: float = 1.0 / math.sqrt(float(WAVE112_WY_CHUNK_SIZE))
WAVE112_WY_DAMPED_THETA_INIT: float = 0.25


@dataclass(frozen=True)
class Wave112JaxModelConfig:
    """Wave 112 flag-free model config composing `Wave110JaxModelConfig` (`3` fields <= 8)."""

    base: Wave110JaxModelConfig = field(default_factory=Wave110JaxModelConfig)
    entangler_mode: str = "inline_unitary"  # "none" | "inline_unitary" | "su2_cayley" | "legacy"
    wy_mode: str = "damped"  # "legacy" | "damped"

    def __post_init__(self) -> None:
        if str(self.entangler_mode) not in WAVE112_VALID_ENTANGLER_MODES:
            raise ValueError(f"Unsupported entangler_mode={self.entangler_mode!r}")
        if str(self.wy_mode) not in WAVE112_VALID_WY_MODES:
            raise ValueError(f"Unsupported wy_mode={self.wy_mode!r}")


def _np_near_identity_unitary(dim: int, eps: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact complex unitary `U = polar(I + eps * skew)` with `||U - I||_F ~ eps * sqrt(dim)`."""
    inv_s = 1.0 / math.sqrt(float(max(1, int(dim))))
    r_mat = rng.standard_normal((dim, dim)).astype(np.float32) * inv_s
    i_mat = rng.standard_normal((dim, dim)).astype(np.float32) * inv_s
    skew_re = 0.5 * (r_mat - r_mat.T)
    skew_im = 0.5 * (i_mat + i_mat.T)
    eye = np.eye(dim, dtype=np.float32)
    u_re, u_im = _polar_retract_complex_np(eye + float(eps) * skew_re, float(eps) * skew_im)
    return u_re.astype(np.float32), u_im.astype(np.float32)


def init_wave112_aux_state(cfg: Wave112JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 112 `A2+S2` `aux_state` via Wave 110."""
    return init_wave110_aux_state(cfg.base)


def init_wave112_jax_params(cfg: Wave112JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 112 parameter pytree with strategy-matched entangler & Compact-WY init."""
    params = init_wave110_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 112)
    b109 = cfg.base.base
    d_c, n_h, bf16 = int(b109.d_c), int(b109.n_heads), bool(b109.bfloat16_weights)
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, int(b109.bipartite_mat_dim))
    ent_mode, wy_mode = str(cfg.entangler_mode), str(cfg.wy_mode)

    for idx_l, blk in params["blocks"].items():
        if ent_mode == "none":
            blk.pop("entangler", None)
        elif ent_mode in ("inline_unitary", "su2_cayley"):
            eps = WAVE112_ENT_NEAR_ID_EPS if ent_mode == "inline_unitary" else WAVE112_ENT_CAYLEY_NEAR_ID_EPS
            ab_p = [(_np_near_identity_unitary(mat_dim, eps, rng), _np_near_identity_unitary(mat_dim, eps, rng)) for _ in range(num_mat_h)]
            old_ent = blk.get("entangler", {})
            ent_new: dict[str, Any] = {
                "u_a_re": _np_to_param(np.stack([p[0][0] for p in ab_p], 0), bf16),
                "u_a_im": _np_to_param(np.stack([p[0][1] for p in ab_p], 0), bf16),
                "u_b_re": _np_to_param(np.stack([p[1][0] for p in ab_p], 0), bf16),
                "u_b_im": _np_to_param(np.stack([p[1][1] for p in ab_p], 0), bf16),
                "pswap_theta": _np_to_param(np.full((num_mat_h,), WAVE112_ENT_PSWAP_ZERO_INIT, dtype=np.float32), False),
                "ctrl_phi": _np_to_param(np.zeros((num_mat_h, mat_dim, mat_dim), dtype=np.float32), False),
            }
            for proj_k in ("in_proj", "out_proj"):
                if proj_k in old_ent:
                    ent_new[proj_k] = old_ent[proj_k]
            if ent_mode == "su2_cayley":
                ent_new["ent_mix_t"] = _np_to_param(np.full((n_h,), WAVE112_ENT_SU2_T_INIT, dtype=np.float32), False)
                ent_new["ent_mix_p"] = _np_to_param(np.full((n_h,), WAVE112_ENT_SU2_P_INIT, dtype=np.float32), False)
            blk["entangler"] = ent_new

        if wy_mode == "damped" and "compact_wy" in blk:
            wy = blk["compact_wy"]
            h_wy = int(np.asarray(wy["theta_wy"]).shape[0])
            wy["theta_wy"] = _np_to_param(np.full((h_wy,), WAVE112_WY_DAMPED_THETA_INIT, dtype=np.float32), False)
        params["blocks"][idx_l] = blk
    return params


def partition_wave112_jax_params(
    params: dict[str, Any], wy_mode: str = "damped"
) -> dict[str, str]:
    """Partition Wave 112 leaves; under `wy_mode='damped'`, promote `alpha_gate_proj.weight` to `real_muon`."""
    buckets = partition_wave109_jax_params(params)
    if str(wy_mode) == "damped":
        flat = _flatten_params(params)
        for p, arr in flat.items():
            low = p.lower()
            shp = tuple(int(s) for s in arr.shape)
            if "compact_wy.alpha_gate_proj.weight" in low and len(shp) == 2 and min(shp) >= WAVE103_REAL_MUON_MIN_DIM:
                buckets[p] = "real_muon"
    return buckets


def build_wave112_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave112JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 112 optimizer state & metadata (`real_muon` routing for damped `alpha_gate_proj`)."""
    opt_state, opt_meta = build_wave109_jax_train_state(params, model_cfg.base.base, opt_cfg)
    wy_mode = str(model_cfg.wy_mode)
    if wy_mode != "damped":
        return opt_state, opt_meta
    new_buckets = partition_wave112_jax_params(params, wy_mode=wy_mode)
    old_buckets = opt_meta["buckets"]
    promoted = [p for p, b in new_buckets.items() if b == "real_muon" and old_buckets.get(p) != "real_muon"]
    if not promoted:
        return opt_state, opt_meta
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    adam_m = dict(opt_state["adam_m"])
    adam_v = dict(opt_state["adam_v"])
    for p in promoted:
        adam_m.pop(p, None)
        adam_v.pop(p, None)
        arr = flat[p]
        muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
    new_opt_state = {
        "step": opt_state["step"],
        "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf,
        "adam_m": adam_m,
        "adam_v": adam_v,
    }
    new_opt_meta = dict(opt_meta)
    new_opt_meta["buckets"] = new_buckets
    return new_opt_state, new_opt_meta


def wave112_bipartite_unitary_jax(
    psi_re: Any,
    psi_im: Any,
    u_a_re: Any,
    u_a_im: Any,
    u_b_re: Any,
    u_b_im: Any,
    params_tuple: tuple[Any, Any, bool, float],
) -> tuple[Any, Any]:
    """Norm-preserving bipartite unitary `CtrlPhase * pSWAP * (U_A x U_B)` (`7` args <= 8).

    When `rms_normalize=False` (`inline_unitary`), applies the exact linear unitary directly so
    `||out||_F == ||in||_F` without any `inv_n` collapse. When `rms_normalize=True` (`su2_cayley`),
    normalizes each `mat_dim x mat_dim` complex block to exact unit RMS (`mean(re^2 + im^2) = 1.0`,
    fixing Wave 103's `22.6x`–`45.3x` `sum`-instead-of-`mean` norm collapse).
    """
    pswap_theta, ctrl_phi, rms_normalize, eps = params_tuple
    work_dt = psi_re.dtype
    if rms_normalize:
        pr_f, pi_f = psi_re.astype(jnp.float32), psi_im.astype(jnp.float32)
        inv_rms = _rsqrt_jax(jnp.mean(pr_f * pr_f + pi_f * pi_f, axis=(-2, -1), keepdims=True) + float(eps), work_dt == jnp.float32)
        pr0, pi0 = (pr_f * inv_rms).astype(work_dt), (pi_f * inv_rms).astype(work_dt)
    else:
        pr0, pi0 = psi_re, psi_im

    uar, uai = u_a_re.astype(work_dt), u_a_im.astype(work_dt)
    ubr_t = jnp.swapaxes(u_b_re.astype(work_dt), -1, -2)
    ubi_t = jnp.swapaxes(u_b_im.astype(work_dt), -1, -2)
    prec = _mm_prec(work_dt)
    tr = jnp.matmul(uar[:, None], pr0, preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(
        uai[:, None], pi0, preferred_element_type=jnp.float32, precision=prec
    )
    ti = jnp.matmul(uar[:, None], pi0, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(
        uai[:, None], pr0, preferred_element_type=jnp.float32, precision=prec
    )
    tr_w, ti_w = tr.astype(work_dt), ti.astype(work_dt)
    r1 = jnp.matmul(tr_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(
        ti_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec
    )
    i1 = jnp.matmul(tr_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(
        ti_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec
    )
    ps = pswap_theta.astype(jnp.float32).reshape(-1, 1, 1, 1)
    c_ps, s_ps = jnp.cos(ps), jnp.sin(ps)
    r2 = c_ps * r1 - s_ps * jnp.swapaxes(i1, -1, -2)
    i2 = c_ps * i1 + s_ps * jnp.swapaxes(r1, -1, -2)
    cp = ctrl_phi.astype(jnp.float32)[:, None, :, :]
    c_cp, s_cp = jnp.cos(cp), jnp.sin(cp)
    return (c_cp * r2 - s_cp * i2).astype(work_dt), (c_cp * i2 + s_cp * r2).astype(work_dt)


def _hoist_w112_block(blk_p: dict[str, Any], d_c: int, n_h: int, attn_mode: str, use_2x2: bool, work_dt: Any) -> dict[str, Any]:
    """Hoist a single Wave 112 block cleanly regardless of `entangler_mode` (`6` args <= 8)."""
    wr_q = blk_p["qkv_proj"]["weight_re"].reshape(3 * d_c, d_c).astype(work_dt)
    wi_q = blk_p["qkv_proj"]["weight_im"].reshape(3 * d_c, d_c).astype(work_dt)
    wr_out = blk_p["out_proj"]["weight_re"].astype(work_dt)
    wi_out = blk_p["out_proj"]["weight_im"].astype(work_dt)
    wr_up = blk_p["mlp"]["stiefel_up_re"].astype(jnp.float32)
    wi_up = blk_p["mlp"]["stiefel_up_im"].astype(jnp.float32)
    frame_scale = math.sqrt(float(int(wr_up.shape[0])) / float(d_c))
    wr_dn = blk_p["mlp"]["w_down_re"].astype(work_dt)
    wi_dn = blk_p["mlp"]["w_down_im"].astype(work_dt)

    h_blk: dict[str, Any] = {
        "block_lambdas": blk_p["block_lambdas"],
        "attn_gate": {"weight": blk_p["attn_gate"]["weight"].astype(work_dt)},
        "vac_raw": blk_p["vac_raw"],
        "xsa_raw": blk_p["xsa_raw"],
    }
    if attn_mode == "p2_p4" and "attn_gamma_raw" in blk_p:
        g_raw = blk_p["attn_gamma_raw"].astype(jnp.float32)
        h_blk["attn_gamma"] = g_raw * g_raw
    else:
        h_blk["attn_gamma"] = jnp.zeros((n_h,), dtype=jnp.float32)

    if "entangler" in blk_p:
        es = blk_p["entangler"]
        h_ent: dict[str, Any] = {
            "u_a_re": es["u_a_re"].astype(work_dt),
            "u_a_im": es["u_a_im"].astype(work_dt),
            "u_b_re": es["u_b_re"].astype(work_dt),
            "u_b_im": es["u_b_im"].astype(work_dt),
            "pswap_theta": es["pswap_theta"],
            "ctrl_phi": es["ctrl_phi"],
        }
        for k_opt in ("gate_raw", "ent_mix_t", "ent_mix_p"):
            if k_opt in es:
                h_ent[k_opt] = es[k_opt]
        for pk_name in ("in_proj", "out_proj"):
            if pk_name in es:
                h_ent[pk_name] = {
                    "weight_re": es[pk_name]["weight_re"].astype(work_dt),
                    "weight_im": es[pk_name]["weight_im"].astype(work_dt),
                }
        h_blk["entangler"] = h_ent

    if use_2x2:
        h_blk["qkv_blk"] = _make_2x2_complex_block(wr_q, wi_q)
        h_blk["out_blk"] = _make_2x2_complex_block(wr_out, wi_out)
        h_blk["mlp_up_blk"] = _make_2x2_complex_block((wr_up * frame_scale).astype(work_dt), (wi_up * frame_scale).astype(work_dt))
        h_blk["mlp_dn_blk"] = _make_2x2_complex_block(wr_dn, wi_dn)
        h_blk["mlp"] = {"kerr_thresh": blk_p["mlp"]["kerr_thresh"]}
    else:
        h_blk["qkv_proj"] = {"weight_re": wr_q, "weight_im": wi_q}
        h_blk["out_proj"] = {"weight_re": wr_out, "weight_im": wi_out}
        h_blk["mlp"] = {
            "stiefel_up_re": (wr_up * frame_scale).astype(work_dt),
            "stiefel_up_im": (wi_up * frame_scale).astype(work_dt),
            "w_down_re": wr_dn,
            "w_down_im": wi_dn,
            "kerr_thresh": blk_p["mlp"]["kerr_thresh"],
        }
    if "sa_lambdas" in blk_p:
        h_blk["sa_lambdas"] = blk_p["sa_lambdas"]
    if "ve_gate" in blk_p:
        h_blk["ve_gate"] = {"weight": blk_p["ve_gate"]["weight"].astype(work_dt)}
    if "compact_wy" in blk_p:
        wy_s = blk_p["compact_wy"]
        pk = wy_s["proj_k"]
        wy_d: dict[str, Any] = {
            "alpha_gate_proj": {"weight": wy_s["alpha_gate_proj"]["weight"].astype(work_dt)},
            "theta_wy": wy_s["theta_wy"],
        }
        if use_2x2:
            h_blk["wy_k_blk"] = _make_2x2_complex_block(pk["weight_re"].astype(work_dt), pk["weight_im"].astype(work_dt))
        else:
            wy_d["proj_k"] = {"weight_re": pk["weight_re"].astype(work_dt), "weight_im": pk["weight_im"].astype(work_dt)}
        h_blk["compact_wy"] = wy_d
    return h_blk


def prepare_wave112_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave112JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 112 trunk + `SU(2)` skips + optional `mtp_unitary` + `A2+S2` readout (`4` args <= 8)."""
    b110 = cfg.base
    b109 = b110.base
    rc = b109.readout_cfg
    if aux_state is None or "slot_mask" not in aux_state:
        raise ValueError("Wave 112 A2+S2 requires aux_state['slot_mask'].")
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))
    d_c, n_h = int(b109.d_c), int(b109.n_heads)
    use_2x2 = str(b109.gemm_layout).strip().lower() == "2x2_block"

    fr = params["read_in"]["fat_readin"]
    ri_phase = _int8_phase_ste_table_jax(fr["phase_table"]["phase_fp32"]) if use_ste else fr["phase_table"]["phase_fp32"]
    hoisted: dict[str, Any] = {
        "read_in": {
            "fat_readin": {
                "phase_table": {"phase_fp32": ri_phase},
                "lift_proj": {"weight_re": fr["lift_proj"]["weight_re"].astype(work_dt), "weight_im": fr["lift_proj"]["weight_im"].astype(work_dt)},
                "smear_gate": {"weight": fr["smear_gate"]["weight"].astype(work_dt)},
                "smear_lambda": fr["smear_lambda"],
            }
        },
        "ve_banks": {
            k: {
                "phase_table": {"phase_fp32": _int8_phase_ste_table_jax(b["phase_table"]["phase_fp32"]) if use_ste else b["phase_table"]["phase_fp32"]},
                "lift_proj": {"weight_re": b["lift_proj"]["weight_re"].astype(work_dt), "weight_im": b["lift_proj"]["weight_im"].astype(work_dt)},
            }
            for k, b in params["ve_banks"].items()
        },
        "psi0_highway": params["psi0_highway"],
        "skip_weights": params["skip_weights"],
        "blocks": {
            b_k: _hoist_w112_block(blk_p, d_c, n_h, str(b109.attn_cfg.attn_mode), use_2x2, work_dt)
            for b_k, blk_p in params["blocks"].items()
        },
    }
    if str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in params:
        hoisted["su2_skip_t"] = params["su2_skip_t"]
        hoisted["su2_skip_p"] = params["su2_skip_p"]
    if (not bool(eval_mode)) and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in params:
        mp = params["mtp_unitary"]
        hoisted["mtp_unitary"] = {"weight_re": mp["weight_re"].astype(work_dt), "weight_im": mp["weight_im"].astype(work_dt)}

    ro_p = params["readout"]
    v_root = int(rc.head_vocab) + int(rc.num_clusters)
    wr_f, wf_f = ro_p["w_root"].astype(jnp.float32), ro_p["w_fine"].astype(jnp.float32)
    if use_ste:
        wr_f = _symmetric_row_int8_ste_jax(wr_f)
        wf_f = _symmetric_row_int8_ste_jax(wf_f.reshape(-1, int(rc.tail_dim))).reshape(wf_f.shape)
    w_root_eff = (wr_f * _rsqrt_jax(jnp.sum(wr_f * wr_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])
    w_fine_eff = (wf_f * _rsqrt_jax(jnp.sum(wf_f * wf_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r) * slot_mask[:, :, None]).astype(work_dt)
    bf_raw = ro_p["beta_fine_raw"].astype(jnp.float32)
    bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN) * _rational_sigmoid_01_jax(
        bf_raw, exact_r
    )
    g_r, g_f = ro_p["coinc_raw"].astype(jnp.float32), ro_p["coinc_fine_raw"].astype(jnp.float32)
    hoisted["readout"] = {
        "w_root_eff": w_root_eff,
        "w_root_pos": _positive_povm_weights_w109(ro_p["povm_theta_root"], jnp.ones((v_root,), dtype=jnp.float32)),
        "p_tail": ro_p["p_tail"].astype(work_dt),
        "w_fine_eff": w_fine_eff,
        "w_fine_pos": _positive_povm_weights_w109(ro_p["povm_theta_fine"], slot_mask),
        "beta_eff": compute_capped_beta_eff_jax(
            ro_p["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
        ),
        "beta_fine_ratio": bf_rat,
        "lo_bias": ro_p["lo_bias"].astype(jnp.float32),
        "lo_bias_fine": ro_p["lo_bias_fine"].astype(jnp.float32),
        "vac_proj_w": ro_p["vac_proj"]["weight"].astype(work_dt),
        "lo_proj_w": ro_p["lo_proj"]["weight"].astype(work_dt),
        "gamma_coinc": float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r)),
        "gamma_fine": float(rc.coinc_fine_max) * ((g_f * g_f) / (1.0 + g_f * g_f)),
    }
    return hoisted


def _apply_w112_compact_wy(
    x: Any, blk_w: dict[str, Any], doc_ids: Any, cfg: Wave112JaxModelConfig, use_2x2: bool
) -> Any:
    """Apply either legacy or curvature-damped Compact-WY block Householder (`5` args <= 8)."""
    b109 = cfg.base.base
    bsz, seq_t, two_dc = x.shape
    d_c, dt = two_dc // 2, x.dtype
    wy_p = blk_w["compact_wy"]
    d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
    h_wy = d_c // d_wy_h
    damped = str(cfg.wy_mode) == "damped"
    x_wy_in = _complex_rms_norm_jax(x) if damped else x
    k_ri = _jmm(x_wy_in, blk_w["wy_k_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(x_wy_in, wy_p["proj_k"])
    v_r_wy, v_i_wy = _complex_head_unit_norm_jax(
        jnp.swapaxes(k_ri[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        jnp.swapaxes(k_ri[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
    )
    g_raw = _jmm(x_wy_in.astype(wy_p["alpha_gate_proj"]["weight"].dtype), wy_p["alpha_gate_proj"]["weight"].T).astype(jnp.float32)
    if damped:
        g_raw = g_raw * (1.0 / math.sqrt(float(two_dc)))
        th = wy_p["theta_wy"].astype(jnp.float32)
        th_eff = WAVE112_WY_ALPHA_MAX * (th * _rsqrt_jax(1.0 + th * th, dt == jnp.float32))
    else:
        th_eff = wy_p["theta_wy"].astype(jnp.float32)
    alpha = jnp.swapaxes(th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
    den_wy = 1.0 + alpha * alpha
    tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).astype(dt), ((-2.0 * alpha) / den_wy).astype(dt)
    y_re_wy, y_im_wy = wave103_pallas_compact_wy_householder(
        jnp.swapaxes(x[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        jnp.swapaxes(x[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        v_r_wy, v_i_wy, tau_re, tau_im, doc_ids, use_pallas=b109.attn_cfg.use_pallas,
    )
    return jnp.concatenate((jnp.swapaxes(y_re_wy, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(y_im_wy, 1, 2).reshape(bsz, seq_t, d_c)), axis=-1)


def _apply_w112_entangler(
    x: Any, blk_w: dict[str, Any], cfg: Wave112JaxModelConfig, resid_scale: float
) -> Any:
    """Strategy-dispatched bipartite entangler (`none` | `inline_unitary` | `su2_cayley` | `legacy`, `4` args <= 8)."""
    ent_mode = str(cfg.entangler_mode)
    if ent_mode == "none" or "entangler" not in blk_w:
        return x
    b109 = cfg.base.base
    bsz, seq_t, two_dc = x.shape
    d_c, n_h, dt = two_dc // 2, int(b109.n_heads), x.dtype
    ent_p = blk_w["entangler"]
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, int(b109.bipartite_mat_dim))
    flat_mat, n_tok = num_mat_h * mat_dim * mat_dim, bsz * seq_t

    if ent_mode == "inline_unitary":
        h_in = _packed_complex_linear_jax(x, ent_p["in_proj"]) if "in_proj" in ent_p else x
        r3, i3 = wave112_bipartite_unitary_jax(
            jnp.swapaxes(h_in[..., :flat_mat].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
            jnp.swapaxes(h_in[..., flat_mat:].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
            ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
            (ent_p["pswap_theta"], ent_p["ctrl_phi"], False, WAVE103_NORM_EPS),
        )
        or_b, oi_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat), jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
        return _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)

    h_ent = _complex_rms_norm_jax(x)
    if "in_proj" in ent_p:
        h_ent = _packed_complex_linear_jax(h_ent, ent_p["in_proj"])
    pr_in = jnp.swapaxes(h_ent[..., :flat_mat].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1)
    pi_in = jnp.swapaxes(h_ent[..., flat_mat:].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1)
    if ent_mode == "su2_cayley":
        r3, i3 = wave112_bipartite_unitary_jax(
            pr_in, pi_in, ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
            (ent_p["pswap_theta"], ent_p["ctrl_phi"], True, WAVE103_NORM_EPS),
        )
        or_b, oi_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat), jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
        psi_out = _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
        return apply_su2_cayley_mirror_skip_jax(x, psi_out, ent_p["ent_mix_t"], ent_p["ent_mix_p"], n_h)

    r3, i3 = wave103_pallas_bipartite_32x32(
        pr_in, pi_in, ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
        (ent_p["pswap_theta"], ent_p["ctrl_phi"], WAVE103_NORM_EPS), use_pallas=False,
    )
    or_b, oi_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat), jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
    psi_out = _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
    g_e = ent_p["gate_raw"].astype(jnp.float32)
    return x + float(resid_scale) * ((g_e * g_e / (1.0 + g_e * g_e)).astype(dt) * psi_out.astype(dt))


def _block_forward_w112_from_hoisted(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave112JaxModelConfig,
    layer_cfg: tuple[int, float],
) -> Any:
    """Single Wave 112 block forward (`p2_p4` attn + strategy Compact-WY + strategy entangler + MLP, `6` args <= 8)."""
    b109 = cfg.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale = int(layer_cfg[0]), float(layer_cfg[1])
    bsz, seq_t, two_dc = x.shape
    d_c, n_h, d_h = two_dc // 2, int(b109.n_heads), (two_dc // 2) // int(b109.n_heads)
    dt = x.dtype
    use_2x2 = str(b109.gemm_layout).strip().lower() == "2x2_block"
    use_dots = str(b109.remat_policy).strip().lower() in ("dots_attn", "checkpoint_name_dots_attn")
    _tag = (lambda t: jax.ad_checkpoint.checkpoint_name(t, "dots_attn")) if use_dots else (lambda t: t)

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv = _tag(_jmm(h, blk_w["qkv_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h, blk_w["qkv_proj"]))
    qr, qi = qkv[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h), qkv[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qr[:, :, 0], qr[:, :, 1], qr[:, :, 2]
    q_im, k_im, v_im = qi[:, :, 0], qi[:, :, 1], qi[:, :, 2]
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])
    if ve_l is not None and "ve_gate" in blk_w and "sa_lambdas" in blk_w:
        vg = (
            2.0
            * _rational_sigmoid_01_jax(
                _jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T),
                dt == jnp.float32,
            )
        )[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v_re = s0 * v_re + s1 * (ve_l[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
        v_im = s0 * v_im + s1 * (ve_l[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

    q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(q_re, 1, 2), jnp.swapaxes(q_im, 1, 2))
    k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(k_re, 1, 2), jnp.swapaxes(k_im, 1, 2))
    v_re, v_im = jnp.swapaxes(v_re, 1, 2), jnp.swapaxes(v_im, 1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    if win_l == 0 and seq_t > 1:
        k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)

    qk_scale = float(d_h) ** 0.25
    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_floor = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    a_cfg = Wave109BornAttnConfig(
        window_size=int(win_l),
        vac_eps=float(b109.attn_cfg.vac_eps),
        block_q=min(int(b109.attn_cfg.block_q), max(8, seq_t)),
        block_k=min(int(b109.attn_cfg.block_k), max(8, seq_t)),
        use_pallas=bool(b109.attn_cfg.use_pallas),
        attn_mode=str(b109.attn_cfg.attn_mode),
    )
    o_re, o_im = wave109_pallas_flash_born_attention(
        q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, a_cfg, (doc_ids, vac_floor, blk_w["attn_gamma"])
    )
    o_re, o_im = _tag(o_re), _tag(o_im)
    vn_re, vn_im = _complex_head_unit_norm_jax(v_re, v_im)
    ov_re = jnp.sum(o_re.astype(jnp.float32) * vn_re.astype(jnp.float32) + o_im.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    ov_im = jnp.sum(o_im.astype(jnp.float32) * vn_re.astype(jnp.float32) - o_re.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o_re = (o_re.astype(jnp.float32) - xsa_a * (ov_re * vn_re.astype(jnp.float32) - ov_im * vn_im.astype(jnp.float32))).astype(dt)
    o_im = (o_im.astype(jnp.float32) - xsa_a * (ov_re * vn_im.astype(jnp.float32) + ov_im * vn_re.astype(jnp.float32))).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_ri_f = jnp.concatenate(((jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c), (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c)), axis=-1)
    x = x + resid_scale * _tag(_jmm(o_ri_f, blk_w["out_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(o_ri_f, blk_w["out_proj"]))

    if "compact_wy" in blk_w:
        x = _apply_w112_compact_wy(x, blk_w, doc_ids, cfg, use_2x2)
    x = _apply_w112_entangler(x, blk_w, cfg, resid_scale)

    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    z_ri = _tag(_jmm(h_mlp, blk_w["mlp_up_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]}))
    d_hid, kt = z_ri.shape[-1] // 2, mlp_w["kerr_thresh"]
    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
    mlp_out = _tag(_jmm(y_ri, blk_w["mlp_dn_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]}))
    return x + resid_scale * mlp_out


def wave112_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave112JaxModelConfig
) -> tuple[Any, Any]:
    """Compute final normalized Wave 112 trunk features `(B, T, 2*d_c)` and `doc_ids` (`3` args <= 8)."""
    b110 = cfg.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(b109.d_c), int(b109.n_heads), int(b109.num_layers)
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_c // n_h, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    pol = str(b109.remat_policy).strip().lower()
    use_dots_pol = pol.startswith("dots_attn") or pol == "checkpoint_name_dots_attn"
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w

    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            if use_su2:
                dec_i = idx_l - n_half
                x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h)
            else:
                sk = _rational_sigmoid_01_jax(hoisted_w["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
                x = x + sk * enc_x
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w112_from_hoisted(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale)))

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


def wave112_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave112JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
    mtp_weight_override: Any = None,
) -> Any:
    """Compute scalar Wave 112 CE loss (`t+1` A2+S2 + optional dynamic train-only `t+2` MTP, `8` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 112 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave112_forward_features_from_hoisted(hoisted_w, idx, cfg)

    b110 = cfg.base
    rc = b110.base.readout_cfg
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
    if (not bool(eval_mode)) and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(
            xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110
        )
        mtp_w_eff = (
            jnp.asarray(b110.mtp_weight, dtype=jnp.float32)
            if mtp_weight_override is None
            else jnp.asarray(mtp_weight_override, dtype=jnp.float32)
        )
        loss_tot = loss_ar + mtp_w_eff * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def _wave112_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any, Any, Any],
    static_bundle: tuple[Wave112JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Wave 112 hoisted `jax.vjp` Riemannian step body (`6` args <= 8)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, lr_scales_5d, beta_mult, mtp_w_eff = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave112_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave112_forward_loss_from_hoisted(
                hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True, mtp_weight_override=mtp_w_eff
            )
        return (
            wave112_forward_loss_from_hoisted(
                hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=False, mtp_weight_override=mtp_w_eff
            ),
            None,
        )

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


def make_wave112_jax_train_step(model_cfg: Wave112JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 112 step with `donate_argnums=(0, 1)` (`3` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("make_wave112_jax_train_step requires JAX.")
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
        step_scalars: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        if jnp.ndim(step_scalars) == 0:
            beta_m = step_scalars
            mtp_w = jnp.asarray(model_cfg.base.mtp_weight, dtype=jnp.float32)
        else:
            beta_m = step_scalars[0]
            mtp_w = step_scalars[1]
        return _wave112_grad_accum_and_update(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, beta_m, mtp_w), (model_cfg, opt_meta, cap_k)
        )

    return _train_step


def save_wave112_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave112JaxModelConfig, path: Path, aux_state: dict[str, Any] | None = None
) -> Path:
    """Save Wave 112 checkpoint into PyTorch `.pt` (stripping train-only `mtp_unitary` for inference)."""
    clean_p = strip_wave110_mtp_for_inference(params)
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(clean_p).items()}
    if aux_state is not None:
        for ak, av in aux_state.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    path.parent.mkdir(parents=True, exist_ok=True)
    arch_tag = f"wave112_{cfg.base.skip_mode}_{cfg.entangler_mode}_{cfg.wy_mode}"
    torch.save({"arch": arch_tag, "cfg": asdict(cfg), "state_dict": flat_sd}, str(path))
    return path


def load_torch_pt_into_wave112_jax(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], str]:
    """Load Wave 112 `.pt` checkpoint into host JAX/NumPy pytree + `aux_state` + config dict."""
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
