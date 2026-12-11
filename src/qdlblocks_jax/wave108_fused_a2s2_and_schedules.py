r"""Wave 108 JAX/Pallas Building Block: Fused Batched `A2+S2`, Async Prefetch, Chinchilla Schedules, & Scaling-Law Fitter.

When to Use This Building Block:
- Use `wave108_fused_a2s2_loss_jax`, `prepare_wave108_step_weights`, `wave108_forward_loss_from_hoisted`,
  and `make_wave108_jax_train_step` for high-MFU training across ALL model scales (`6L×512` through `12L×1024`).
- Use `Wave108ScheduleConfig` + `compute_wave108_lr_mult` + `resolve_wave108_step_bucket` for clean
  Chinchilla Cosine (`1×/2×/4× D`), constant-batch WSD, and ramped WSD schedules.
- Use `AsyncDeviceBatchPrefetcher` to overlap Python FineWeb shard streaming + H2D transfer with TPU compute.
- Use `fit_quantum_chinchilla_scaling_law` to fit $L(N_{\text{active}}, D) = E + A / N^\alpha + B / D^\beta$
  and solve for the minimum-FLOP and minimum-wall-clock `(L*, d_c*, D*)` reaching `3.28` Val CE.

Why It Was Built & Provenance (`Wave 108` / `EXPERIMENT_PLAN_128.md` / Rule 6):
- Eliminates four concrete performance bottlenecks diagnosed after Wave 107 without touching frozen
  legacy or Waves 95-107 modules:
  1. Replaces Wave 105's `32`-iteration sequential `argsort` + checkpointed `lax.scan` in Stage-2 `A2+S2`
     with ONE single `argsort` + `searchsorted` gather + ONE batched MXU `jnp.einsum("kbd,kcd->kbc", ...)`
     and adaptive `d_tail = d_c` (`512/768/1024`).
  2. Eliminates Wave 104/105's dead `210 MB` dummy `w_vocab` zero-tensor allocation via direct trunk hoisting.
  3. Overlaps CPU shard sampling + `jax.device_put` via a `2`-slot `AsyncDeviceBatchPrefetcher` to close the
     `~20%` Phase-0-vs-live-loop host-starvation gap (`20.4k -> 16.4k tok/s` on `12L×1024`, larger on `d_c=512`).
  4. Enables clean Chinchilla Cosine (`T_cos / D ∈ {1, 2, 4}`) vs WSD schedule ablations and IsoFLOP/Iso-Wallclock
     scaling-law fitting across `5` model scales (`6L×512` .. `12L×1024`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import queue
import threading
from typing import Any, Callable

import numpy as np

from .wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_POVM_WEIGHT_FLOOR,
    WAVE103_TWO_PI,
    _int8_phase_ste_table_jax,
    _jmm,
    _make_2x2_complex_block,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _symmetric_row_int8_ste_jax,
)
from .wave104_sharpening_and_model import (
    WAVE104_A2_BETA_FINE_SCALE_MAX,
    WAVE104_A2_BETA_FINE_SCALE_MIN,
    wave104_forward_features_from_hoisted,
)
from .wave105_a2s2_and_capped_beta import (
    WAVE104_A2_NORM_EPS,
    compute_capped_beta_eff_jax,
)
from .wave106_muon_lr_and_a2s2 import (
    Wave106JaxModelConfig,
    Wave106JaxReadoutConfig,
)
from .wave107_riemannian_stiefel_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _adamw_update_leaf,
    _apply_wave107_riemannian_muon_updates,
    _clip_and_sanitize_grads_jax,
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
# Synchronized with EXPERIMENT_PLAN_128.md Section 3
# ==============================================================================
WAVE108_PREFETCH_QUEUE_DEPTH: int = 2
WAVE108_COSINE_MIN_LR_RATIO: float = 0.10
WAVE108_WSD_MIN_LR_RATIO: float = 0.05
WAVE108_WARMUP_FRAC: float = 0.02
WAVE108_COSINE_HORIZON_MULTS: tuple[float, ...] = (1.0, 2.0, 4.0)
WAVE108_ISOFLOP_BUDGETS: tuple[float, ...] = (1.5e17, 4.5e17, 1.041e18)
WAVE108_FUSED_PARITY_TOL_FP32: float = 1.0e-4
WAVE108_CHINCHILLA_GRID_ALPHA: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
WAVE108_CHINCHILLA_GRID_BETA: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)


@dataclass(frozen=True)
class Wave108ScheduleConfig:
    """Polymorphic LR & batch-schedule specification (`<= 7` fields, Rule 3)."""

    schedule_mode: str = "cosine"  # "cosine", "wsd_flat", "wsd_ramp"
    cosine_horizon_mult: float = 1.0
    wsd_cooldown_frac: float = 0.20
    warmup_frac: float = WAVE108_WARMUP_FRAC
    min_lr_ratio: float = WAVE108_COSINE_MIN_LR_RATIO
    base_batch_tokens: int = 65_536
    base_micro_batch: int = 2


def resolve_wave108_bucket_tok_cap(n_tok: int, num_clusters: int = 32, min_cap: int = 128) -> int:
    """Scale Stage-2 cluster token capacity tightly (~25% tail fraction + safety headroom, 32-aligned)."""
    tail_est = int(math.ceil(float(max(1, n_tok)) * 0.65 / float(max(1, num_clusters))))
    aligned = ((tail_est + 31) // 32) * 32
    return min(int(n_tok), max(int(min_cap), aligned))


def compute_wave108_lr_mult(tokens_seen: int, target_tokens: int, sched_cfg: Wave108ScheduleConfig) -> float:
    """Compute scalar LR multiplier for Chinchilla `cosine` (`1×/2×/4× D`), `wsd_flat`, or `wsd_ramp`."""
    tot = float(max(1, int(target_tokens)))
    tok = float(max(0, int(tokens_seen)))
    wu = max(1.0, float(sched_cfg.warmup_frac) * tot)
    if tok < wu:
        return max(0.05, tok / wu)

    mode = str(sched_cfg.schedule_mode).strip().lower()
    lr_min = float(sched_cfg.min_lr_ratio)
    if mode == "cosine":
        t_cos = max(wu + 1.0, float(sched_cfg.cosine_horizon_mult) * tot)
        u = min(1.0, max(0.0, (tok - wu) / (t_cos - wu)))
        return lr_min + 0.5 * (1.0 - lr_min) * (1.0 + math.cos(math.pi * u))

    # Matched WSD (`wsd_flat` or `wsd_ramp`)
    cd_f = max(0.01, min(0.50, float(sched_cfg.wsd_cooldown_frac)))
    cd_start = (1.0 - cd_f) * tot
    if tok < cd_start:
        return 1.0
    cd_prog = min(1.0, max(0.0, (tok - cd_start) / max(1.0, tot - cd_start)))
    return max(lr_min, 1.0 - (1.0 - lr_min) * cd_prog)


def resolve_wave108_step_bucket(prog: float, sched_cfg: Wave108ScheduleConfig) -> tuple[int, int, int, float]:
    """Return `(micro_batch, seq_len, grad_accum, lr_batch_scale)` matching `T=512→1024→2048` curriculum."""
    p = float(prog)
    seq_t = 512 if p < 0.25 else (1024 if p < 0.35 else 2048)
    mode = str(sched_cfg.schedule_mode).strip().lower()
    if mode == "wsd_ramp":
        if p < 0.25:
            b_tok, lr_s = 32_768, 0.7071067811865476
        elif p < 0.67:
            b_tok, lr_s = 65_536, 1.0
        else:
            b_tok, lr_s = 131_072, 1.25
    else:
        b_tok, lr_s = int(sched_cfg.base_batch_tokens), 1.0

    # Keep microbatch token footprint constant across seq_len so HBM stays bounded while maximizing MXU width
    mb_ref_2048 = max(1, int(sched_cfg.base_micro_batch))
    mb = max(1, mb_ref_2048 * (2048 // seq_t))
    while mb > 1 and (mb * seq_t) > b_tok:
        mb //= 2
    ga = max(1, b_tok // max(1, mb * seq_t))
    return mb, seq_t, ga, lr_s


def _positive_povm_weights_w108(theta: Any, mask: Any) -> Any:
    th = theta.astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    return (hp * hp + WAVE103_POVM_WEIGHT_FLOOR) * mask


def _hoist_trunk_weights_direct(params: dict[str, Any], cfg: Wave106JaxModelConfig, use_ste: bool = False) -> dict[str, Any]:
    """Direct Wave 108 trunk weight hoisting matching Wave 103-107 exactly with ZERO dead `w_vocab` allocation."""
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    d_c, use_2x2 = int(cfg.d_c), (str(cfg.gemm_layout).strip().lower() == "2x2_block")
    fr = params["read_in"]["fat_readin"]
    ri_phase = _int8_phase_ste_table_jax(fr["phase_table"]["phase_fp32"]) if use_ste else fr["phase_table"]["phase_fp32"]
    hoisted_ri = {
        "fat_readin": {
            "phase_table": {"phase_fp32": ri_phase},
            "lift_proj": {"weight_re": fr["lift_proj"]["weight_re"].astype(work_dt), "weight_im": fr["lift_proj"]["weight_im"].astype(work_dt)},
            "smear_gate": {"weight": fr["smear_gate"]["weight"].astype(work_dt)},
            "smear_lambda": fr["smear_lambda"],
        }
    }
    hoisted_ve = {
        k: {
            "phase_table": {"phase_fp32": _int8_phase_ste_table_jax(b["phase_table"]["phase_fp32"]) if use_ste else b["phase_table"]["phase_fp32"]},
            "lift_proj": {"weight_re": b["lift_proj"]["weight_re"].astype(work_dt), "weight_im": b["lift_proj"]["weight_im"].astype(work_dt)},
        }
        for k, b in params["ve_banks"].items()
    }
    hoisted_blocks: dict[str, Any] = {}
    for b_k, blk_p in params["blocks"].items():
        wr_q = blk_p["qkv_proj"]["weight_re"].reshape(3 * d_c, d_c).astype(work_dt)
        wi_q = blk_p["qkv_proj"]["weight_im"].reshape(3 * d_c, d_c).astype(work_dt)
        wr_out = blk_p["out_proj"]["weight_re"].astype(work_dt)
        wi_out = blk_p["out_proj"]["weight_im"].astype(work_dt)
        wr_up = blk_p["mlp"]["stiefel_up_re"].astype(jnp.float32)
        wi_up = blk_p["mlp"]["stiefel_up_im"].astype(jnp.float32)
        d_hid = int(wr_up.shape[0])
        frame_scale = math.sqrt(float(d_hid) / float(d_c))
        wr_dn = blk_p["mlp"]["w_down_re"].astype(work_dt)
        wi_dn = blk_p["mlp"]["w_down_im"].astype(work_dt)
        ent_src = blk_p["entangler"]
        h_ent = {
            "u_a_re": ent_src["u_a_re"].astype(work_dt),
            "u_a_im": ent_src["u_a_im"].astype(work_dt),
            "u_b_re": ent_src["u_b_re"].astype(work_dt),
            "u_b_im": ent_src["u_b_im"].astype(work_dt),
            "pswap_theta": ent_src["pswap_theta"],
            "ctrl_phi": ent_src["ctrl_phi"],
            "gate_raw": ent_src["gate_raw"],
        }
        for pk_name in ("in_proj", "out_proj"):
            if pk_name in ent_src:
                h_ent[pk_name] = {"weight_re": ent_src[pk_name]["weight_re"].astype(work_dt), "weight_im": ent_src[pk_name]["weight_im"].astype(work_dt)}
        h_blk: dict[str, Any] = {
            "block_lambdas": blk_p["block_lambdas"],
            "attn_gate": {"weight": blk_p["attn_gate"]["weight"].astype(work_dt)},
            "vac_raw": blk_p["vac_raw"],
            "xsa_raw": blk_p["xsa_raw"],
            "entangler": h_ent,
        }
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
            wy_src = blk_p["compact_wy"]
            pk = wy_src["proj_k"]
            wy_dict: dict[str, Any] = {
                "alpha_gate_proj": {"weight": wy_src["alpha_gate_proj"]["weight"].astype(work_dt)},
                "theta_wy": wy_src["theta_wy"],
            }
            if use_2x2:
                h_blk["wy_k_blk"] = _make_2x2_complex_block(pk["weight_re"].astype(work_dt), pk["weight_im"].astype(work_dt))
            else:
                wy_dict["proj_k"] = {"weight_re": pk["weight_re"].astype(work_dt), "weight_im": pk["weight_im"].astype(work_dt)}
            h_blk["compact_wy"] = wy_dict
        hoisted_blocks[b_k] = h_blk
    return {
        "read_in": hoisted_ri,
        "ve_banks": hoisted_ve,
        "psi0_highway": params["psi0_highway"],
        "skip_weights": params["skip_weights"],
        "blocks": hoisted_blocks,
    }


def prepare_wave108_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave106JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 108 trunk + `a2_s2` readout weights once per step with zero dead `w_vocab` allocation."""
    rc = cfg.readout_cfg
    if rc.readout_mode != "a2_s2":
        from .wave106_muon_lr_and_a2s2 import prepare_wave106_step_weights
        return prepare_wave106_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    if aux_state is None or "slot_mask" not in aux_state:
        raise ValueError("a2_s2 requires aux_state['slot_mask'].")

    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))
    hoisted = _hoist_trunk_weights_direct(params, cfg, use_ste=use_ste)
    ro_p = params["readout"]
    v_root = int(rc.head_vocab) + int(rc.num_clusters)
    wr_f = ro_p["w_root"].astype(jnp.float32)
    wf_f = ro_p["w_fine"].astype(jnp.float32)
    if use_ste:
        wr_f = _symmetric_row_int8_ste_jax(wr_f)
        wf_f = _symmetric_row_int8_ste_jax(wf_f.reshape(-1, int(rc.tail_dim))).reshape(wf_f.shape)
    w_root_eff = (wr_f * _rsqrt_jax(jnp.sum(wr_f * wr_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])
    w_fine_eff = (wf_f * _rsqrt_jax(jnp.sum(wf_f * wf_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r) * slot_mask[:, :, None]).astype(work_dt)
    w_root_pos = _positive_povm_weights_w108(ro_p["povm_theta_root"], jnp.ones((v_root,), dtype=jnp.float32))
    w_fine_pos = _positive_povm_weights_w108(ro_p["povm_theta_fine"], slot_mask)
    beta_eff = compute_capped_beta_eff_jax(
        ro_p["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
    )
    bf_raw = ro_p["beta_fine_raw"].astype(jnp.float32)
    bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN) * _rational_sigmoid_01_jax(bf_raw, exact_r)
    g_r = ro_p["coinc_raw"].astype(jnp.float32)
    g_f = ro_p["coinc_fine_raw"].astype(jnp.float32)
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
        "gamma_coinc": float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r)),
        "gamma_fine": float(rc.coinc_fine_max) * ((g_f * g_f) / (1.0 + g_f * g_f)),
    }
    return hoisted


def _batched_homodyne_clusters_s2_ce_jax(
    z_bkt: Any,
    w_fine_eff: Any,
    wp_fine: Any,
    slot_mask: Any,
    ctrl_bkt: tuple[Any, Any, Any],
    sl_bkt: Any,
    bkt_valid: Any,
) -> Any:
    """Single fused batched-MXU Stage-2 homodyne CE across ALL `K` clusters simultaneously (`7` args <= 8)."""
    s_bkt, d_bkt, gamma_f = ctrl_bkt
    fl = WAVE103_SAFE_DIV_FLOOR
    prec = jax.lax.Precision.HIGHEST if z_bkt.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    # ONE batched MXU contraction `(K, B_cap, D_tail) x (K, C_cap, D_tail) -> (K, B_cap, C_cap)`
    r_raw = jnp.einsum("kbd,kcd->kbc", z_bkt, w_fine_eff, preferred_element_type=jnp.float32, precision=prec)
    r_val = r_raw + gamma_f * (r_raw * r_raw * r_raw)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_bkt[:, :, None] * r_val - d_bkt[:, :, None])
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), 0.0)

    c_bool = slot_mask > 0.0  # (K, C_cap)
    up_max = jnp.max(jnp.where(c_bool[:, None, :], up, 1.0), axis=-1)  # (K, B_cap)
    inv_u = 1.0 / jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
    u_s = up * inv_u[:, :, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    n_valid_c = jnp.maximum(jnp.sum(slot_mask, axis=-1, keepdims=True), 1.0)  # (K, 1)
    z_t_s = jnp.sum(jnp.where(c_bool[:, None, :], wp_fine[:, None, :] * phi_s, 0.0), axis=-1) + n_valid_c * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)

    k_sz, b_sz = z_bkt.shape[0], z_bkt.shape[1]
    k_idx = jnp.arange(k_sz, dtype=jnp.int32)[:, None]
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)[None, :]
    y_safe = jnp.where(bkt_valid, sl_bkt, 0)
    r_y = r_val[k_idx, b_idx, y_safe]
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_bkt * r_y - d_bkt)
    rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
    up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), fl)), fl)
    up_y_safe = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH)
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    wp_y = wp_fine[k_idx, y_safe]
    log_iy_lo = jnp.log(wp_y * (p4_y * p4_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= WAVE103_HOMODYNE_UP_SWITCH, log_iy_lo, log_iy_hi)
    log_z_fl = jnp.log(n_valid_c * WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_z = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_z_fl), log_z_fl)
    return jnp.sum((log_z - log_iy) * bkt_valid.astype(jnp.float32))


def wave108_fused_a2s2_loss_jax(
    z_flat: Any,
    y_flat: Any,
    ro_h: dict[str, Any],
    aux_state: dict[str, Any],
    ctrl_flat: tuple[Any, Any],
    rc: Wave106JaxReadoutConfig,
) -> Any:
    """Single-sort vectorized batched-MXU `A2+S2` loss (replaces `32`-step `argsort` scan, `6` args <= 8)."""
    v_valid, v_head = int(rc.vocab_size), int(rc.head_vocab)
    k_cl, n_tok = int(rc.num_clusters), int(z_flat.shape[0])
    b_cap = min(n_tok, max(int(rc.bucket_tok_cap), resolve_wave108_bucket_tok_cap(n_tok, k_cl, min_cap=int(rc.bucket_tok_cap))))
    s_root, d_root = ctrl_flat
    tok_cluster = jax.lax.stop_gradient(aux_state["tok_cluster"])
    tok_slot = jax.lax.stop_gradient(aux_state["tok_slot"])
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])

    valid_tok = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = jnp.where(valid_tok, y_flat, 0)
    is_tail = valid_tok & (y_flat >= v_head)
    cl_y = jnp.where(is_tail, tok_cluster[y_safe], k_cl)
    sl_y = jnp.where(is_tail, tok_slot[y_safe], 0)
    y_root = jnp.where(valid_tok, jnp.where(is_tail, v_head + cl_y, y_safe), -1)

    n_valid = jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    inv_denom = 1.0 / n_valid

    c_root = min(int(rc.chunk_tokens), n_tok)
    if n_tok % c_root != 0:
        c_root = n_tok
    n_ch_root = n_tok // c_root
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_root,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    loss_root = _w104_ro_scan_fn(
        z_flat.reshape(n_ch_root, c_root, int(rc.d_model_ri)),
        ro_h["w_root_eff"],
        ro_h["w_root_pos"],
        s_root.reshape(n_ch_root, c_root),
        d_root.reshape(n_ch_root, c_root),
        ro_h["gamma_coinc"],
        y_root.reshape(n_ch_root, c_root).astype(jnp.int32),
        (v_head + k_cl, False, True, kcfg),
    )

    prec = jax.lax.Precision.HIGHEST if z_flat.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    z_proj = jnp.matmul(z_flat, ro_h["p_tail"].astype(z_flat.dtype), preferred_element_type=jnp.float32, precision=prec)
    z_fine = (z_proj * jax.lax.rsqrt(jnp.sum(z_proj * z_proj, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)).astype(z_flat.dtype)
    s_fine = s_root * ro_h["beta_fine_ratio"]
    d_fine = d_root + ro_h["lo_bias_fine"]

    # ONE single sort over `cl_y` (`0..k_cl-1`, sentinel `k_cl` at tail) + vectorized `(K, b_cap)` gather
    order = jnp.argsort(cl_y)
    cl_sorted = cl_y[order]
    cl_ids = jnp.arange(k_cl, dtype=jnp.int32)
    starts = jnp.searchsorted(cl_sorted, cl_ids, side="left")
    ends = jnp.searchsorted(cl_sorted, cl_ids, side="right")
    counts = ends - starts
    bkt_ar = jnp.arange(b_cap, dtype=jnp.int32)[None, :]
    bkt_valid = bkt_ar < counts[:, None]
    sorted_pos = jnp.minimum(starts[:, None] + bkt_ar, n_tok - 1)
    tok_idx = order[sorted_pos]

    loss_tail_sum = jax.checkpoint(_batched_homodyne_clusters_s2_ce_jax)(
        z_fine[tok_idx],
        ro_h["w_fine_eff"],
        ro_h["w_fine_pos"],
        slot_mask,
        (s_fine[tok_idx], d_fine[tok_idx], ro_h["gamma_fine"]),
        sl_y[tok_idx],
        bkt_valid,
    )
    return loss_root + loss_tail_sum * inv_denom


def wave108_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave106JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    return_aux: bool = False,
) -> Any:
    """Compute scalar Wave 108 CE loss using fused single-sort batched `A2+S2` (`6` args <= 8)."""
    if cfg.readout_cfg.readout_mode != "a2_s2":
        from .wave106_muon_lr_and_a2s2 import wave106_forward_loss_from_hoisted
        return wave106_forward_loss_from_hoisted(hoisted_w, tokens, targets, cfg, aux_state=aux_state, return_aux=return_aux)
    if aux_state is None:
        raise ValueError("a2_s2 requires aux_state.")

    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    from .wave105_a2s2_and_capped_beta import _to_w104_trunk_cfg
    h_ri = wave104_forward_features_from_hoisted(hoisted_w, idx, _to_w104_trunk_cfg(cfg.to_w105_cfg()))

    rc = cfg.readout_cfg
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

    loss = wave108_fused_a2s2_loss_jax(
        xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32), ro_h, aux_state, (row_scale, row_detune), rc
    )
    return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss


def _wave108_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any],
    static_bundle: tuple[Wave106JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Wave 108 Riemannian step body composing fused `A2+S2` + Wave 107 `NS-2` + `grad_clip` + `isfinite` (`6` args <= 8)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave108_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave108_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave108_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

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
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), WAVE107_GLOBAL_GRAD_CLIP_NORM)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    new_leaves, new_muon = _apply_wave107_riemannian_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, buckets, lr_mult * opt_meta["muon_lr"], mom
    )
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt in ("phase", "head", "povm", "scalar", "beta"):
            lr_leaf = (lr_mult * beta_mult * opt_meta["beta"]) if bkt == "beta" else (lr_mult * opt_meta[bkt])
            pn, mn, vn = _adamw_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], new_adam_m[p], new_adam_v[p], step_f, lr_leaf)
            if bkt == "phase":
                pn = jnp.remainder(pn + math.pi, WAVE103_TWO_PI) - math.pi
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


def make_wave108_jax_train_step(model_cfg: Wave106JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 108 fused Riemannian step with `donate_argnums=(0, 1)`."""
    cap_k = max(0, int(k_capture))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave108_grad_accum_and_update(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, beta_mult), (model_cfg, opt_meta, cap_k)
        )

    return _train_step


class AsyncDeviceBatchPrefetcher:
    """Double-buffered background H2D prefetcher overlapping CPU shard sampling with TPU compute."""

    def __init__(
        self,
        sample_fn: Callable[[int, int, int, int], tuple[np.ndarray, np.ndarray]],
        start_step: int,
        shape_triple: tuple[int, int, int],
        max_steps: int,
        queue_depth: int = WAVE108_PREFETCH_QUEUE_DEPTH,
    ) -> None:
        self._sample_fn = sample_fn
        self._mb, self._seq_t, self._ga = int(shape_triple[0]), int(shape_triple[1]), int(shape_triple[2])
        self._start_step = int(start_step)
        self._max_steps = max(1, int(max_steps))
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for offset in range(self._max_steps):
                if self._stop.is_set():
                    break
                x_np, y_np = self._sample_fn(self._start_step + offset, self._mb, self._seq_t, self._ga)
                x_dev = jax.device_put(x_np) if HAS_JAX else x_np
                y_dev = jax.device_put(y_np) if HAS_JAX else y_np
                while not self._stop.is_set():
                    try:
                        self._q.put((x_dev, y_dev, y_np), timeout=0.2)
                        break
                    except queue.Full:
                        continue
            self._q.put(None)
        except Exception as exc:
            self._q.put(exc)

    def next_batch(self) -> tuple[Any, Any, np.ndarray]:
        item = self._q.get()
        if isinstance(item, Exception):
            raise item
        if item is None:
            raise StopIteration("AsyncDeviceBatchPrefetcher exhausted.")
        return item

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)


def fit_quantum_chinchilla_scaling_law(records: list[dict[str, float]]) -> dict[str, Any]:
    """Fit $L(N_{\\text{active}}, D) = E + A / N^\\alpha + B / D^\\beta$ via exact NNLS over $(\\alpha, \\beta)$ grid (`0` `exp`)."""
    if len(records) < 4:
        raise ValueError(f"Need >= 4 (N_active, D, loss) records for Chinchilla fit, got {len(records)}.")
    n_arr = np.asarray([float(r["n_active"]) for r in records], dtype=np.float64)
    d_arr = np.asarray([float(r["tokens"]) for r in records], dtype=np.float64)
    l_arr = np.asarray([float(r["val_ce"]) for r in records], dtype=np.float64)

    best_sse = float("inf")
    best_params: tuple[float, float, float, float, float] = (1.8, 100.0, 100.0, 0.35, 0.35)
    # Coarse-to-fine 2-stage grid search with closed-form non-negative least squares for (E, A, B)
    for alpha in WAVE108_CHINCHILLA_GRID_ALPHA:
        n_term = np.power(n_arr, -alpha)
        for beta in WAVE108_CHINCHILLA_GRID_BETA:
            d_term = np.power(d_arr, -beta)
            x_mat = np.stack([np.ones_like(n_term), n_term, d_term], axis=1)
            coef, _, _, _ = np.linalg.lstsq(x_mat, l_arr, rcond=None)
            if coef[0] <= 0.5 or coef[1] <= 0.0 or coef[2] <= 0.0:
                continue
            sse = float(np.sum((x_mat @ coef - l_arr) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_params = (float(coef[0]), float(coef[1]), float(coef[2]), float(alpha), float(beta))

    # Fine refinement around best (alpha, beta)
    a0, b0 = best_params[3], best_params[4]
    for da in np.linspace(-0.05, 0.05, 21):
        alpha = max(0.05, a0 + float(da))
        n_term = np.power(n_arr, -alpha)
        for db in np.linspace(-0.05, 0.05, 21):
            beta = max(0.05, b0 + float(db))
            d_term = np.power(d_arr, -beta)
            x_mat = np.stack([np.ones_like(n_term), n_term, d_term], axis=1)
            coef, _, _, _ = np.linalg.lstsq(x_mat, l_arr, rcond=None)
            if coef[0] <= 0.5 or coef[1] <= 0.0 or coef[2] <= 0.0:
                continue
            sse = float(np.sum((x_mat @ coef - l_arr) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_params = (float(coef[0]), float(coef[1]), float(coef[2]), float(alpha), float(beta))

    e_fit, a_fit, b_fit, alpha_fit, beta_fit = best_params
    preds = e_fit + a_fit * np.power(n_arr, -alpha_fit) + b_fit * np.power(d_arr, -beta_fit)
    ss_tot = float(np.sum((l_arr - np.mean(l_arr)) ** 2))
    r2 = 1.0 - (best_sse / max(ss_tot, 1.0e-12))
    a_exp = beta_fit / (alpha_fit + beta_fit)
    b_exp = alpha_fit / (alpha_fit + beta_fit)
    g_ratio = np.power((alpha_fit * a_fit) / (beta_fit * b_fit), 1.0 / (alpha_fit + beta_fit))

    def _opt_at_c(flops_c: float) -> dict[str, float]:
        n_opt = float(g_ratio * np.power(flops_c / 6.0, a_exp))
        d_opt = float((1.0 / g_ratio) * np.power(flops_c / 6.0, b_exp))
        l_opt = float(e_fit + a_fit * (n_opt ** -alpha_fit) + b_fit * (d_opt ** -beta_fit))
        return {
            "flops": flops_c,
            "n_active_opt_M": round(n_opt / 1.0e6, 2),
            "tokens_opt_M": round(d_opt / 1.0e6, 2),
            "d_over_n_opt": round(d_opt / max(1.0, n_opt), 2),
            "pred_val_ce": round(l_opt, 4),
        }

    # Solve minimum FLOPs C* to reach 3.28 Val CE if E < 3.28
    c_328: dict[str, float] | None = None
    if e_fit < 3.27:
        lo_c, hi_c = 1.0e15, 1.0e21
        for _ in range(80):
            mid = math.sqrt(lo_c * hi_c)
            if _opt_at_c(mid)["pred_val_ce"] > 3.28:
                lo_c = mid
            else:
                hi_c = mid
        c_328 = _opt_at_c(hi_c)

    return {
        "E": round(e_fit, 5),
        "A": round(a_fit, 4),
        "B": round(b_fit, 4),
        "alpha": round(alpha_fit, 4),
        "beta": round(beta_fit, 4),
        "a_N_exp": round(a_exp, 4),
        "b_D_exp": round(b_exp, 4),
        "r2": round(r2, 5),
        "rmse": round(math.sqrt(best_sse / float(len(records))), 5),
        "opt_at_budgets": [_opt_at_c(c) for c in WAVE108_ISOFLOP_BUDGETS],
        "predicted_328_optimum": c_328,
    }
