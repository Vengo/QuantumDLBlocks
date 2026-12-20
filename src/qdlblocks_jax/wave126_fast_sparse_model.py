r"""Wave 126 Pure-Quantum JAX Model Composition: `qt3_mlp` INT8 + Cooldown-Skip MTP + Direct Real `8xVE` + `<BOS>` Trigram.

When to Use This Building Block:
- Wave 126 Phase-2 paired `500M`-token speed + quality validation (`EXPERIMENT_PLAN_145.md`):
  1. **`qt3_mlp` INT8 MLP (`wave126_int8_qt.py`)**: Native `jax.lax.dot_general(..., int32)` on `2_mlp_6144r`
     (`stiefel_up_real` & `w_down_real`), keeping `QKV/O`, `B1-poly`, `4a_real_wy`, and `A2+S2` in BF16/FP32.
  2. **Exact Cooldown MTP Skip (`mtp_skip_tau = 0.35`)**: Because `compute_train_only_t2_root_mtp_loss_jax`
     applies a separate complex unitary `mtp_unitary(xc)` before its `8,224`-way root scan (`1.60 us/tok`),
     we statically disable MTP (`enable_mtp = False`) at `tau >= 0.35` (coinciding with the `T=1024 -> T=2048`
     curriculum & `0.65` linear cooldown boundary -> `0` extra XLA compiles and full `-1.60 us/tok` savings).
  3. **Direct Real `O(d_attn, 2*ve_ph)` `8xVE` Lift (`real_ve_direct = True`)**: Collapses the redundant
     rank-`128` chain `complex(64c -> 1024c)` + `ve_proj_real(2048 -> 1024)` into a single unconstrained real
     Stiefel lift `(1024, 128)`, eliminating `40` GEMMs/microbatch and `16.8M` redundant dense params.
  4. **`<BOS>`-Isolated `TrigramPhaseLift` (`trigram_buckets = 262,144`, `trigram_phases = 128`)**: Hashes
     `(t-2, t-1, t)` strictly within the same document into an INT8-STE equatorial phase table + real Stiefel
     `O(2048, 256)` lift + learnable `trigram_lambda` (init `0.08`).

Why It Was Built & Provenance (`Wave 126` / `EXPERIMENT_PLAN_145.md` / Rule 4 & Rule 6):
- Composes frozen Wave 103–125 primitives cleanly with zero mutations to any legacy wave file (`0` forbidden ops,
  Gate G4 PASS).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _complex_rms_norm_jax,
    _flatten_params,
    _int8_phase_ste_table_jax,
    _jmm,
    _leaf_to_torch_tensor,
    _np_to_param,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    _ve_forward_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _np_polar_real, _resolve_layer_remat_count
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
    _polar_retract_real_np,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax
from qdlblocks_jax.wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
)
from qdlblocks_jax.wave123_quadrature_and_sparse import _readin_w123_forward_jax, prepare_wave123_step_weights
from qdlblocks_jax.wave124_real_attn_b2 import WAVE124_REAL_WY_BETA_MAX, retract_wave124_real_stiefel_ema
from qdlblocks_jax.wave125_b1poly_flagship import (
    WAVE125_REAL_WY_HEAD_DIM_LOCKED,
    Wave125JaxModelConfig,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    build_wave125_jax_train_state,
    compute_wave125_analytical_flops_per_token,
    init_wave125_aux_state,
    init_wave125_jax_params,
    partition_wave125_jax_params,
    real_contractive_compact_wy_chunked_jax,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    Wave125B1PolyAttnConfig,
    wave125_pallas_b1poly_flash_attention,
)
from qdlblocks_jax.wave126_int8_qt import WAVE126_VALID_QT_MODES, linear_qt_dispatch_jax

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_145.md Section 3
# ==============================================================================
WAVE126_DEFAULT_MLP_QT_MODE: str = "qt3_all_int8"
WAVE126_DEFAULT_MTP_SKIP_TAU: float = 0.35
WAVE126_TRIGRAM_HASH_P1: int = 26544357
WAVE126_TRIGRAM_HASH_P2: int = 31337
WAVE126_TRIGRAM_HASH_P3: int = 19391
WAVE126_TRIGRAM_LAMBDA_INIT: float = 0.08
WAVE126_DEFAULT_TRIGRAM_PHASES: int = 128


@dataclass(frozen=True)
class Wave126JaxModelConfig:
    """Wave 126 fast + sparse `B1-poly` config composing `Wave125JaxModelConfig` (`6` fields <= 8)."""

    base: Wave125JaxModelConfig = Wave125JaxModelConfig()
    mlp_qt_mode: str = WAVE126_DEFAULT_MLP_QT_MODE
    mtp_skip_tau: float = WAVE126_DEFAULT_MTP_SKIP_TAU
    real_ve_direct: bool = True
    trigram_buckets: int = 0
    trigram_phases: int = WAVE126_DEFAULT_TRIGRAM_PHASES

    def __post_init__(self) -> None:
        if str(self.mlp_qt_mode) not in WAVE126_VALID_QT_MODES:
            raise ValueError(f"Unsupported mlp_qt_mode={self.mlp_qt_mode!r}")
        if int(self.trigram_buckets) < 0:
            raise ValueError(f"trigram_buckets must be >= 0, got {self.trigram_buckets}")
        if int(self.trigram_buckets) > 0 and int(self.trigram_phases) <= 0:
            raise ValueError(f"trigram_phases must be > 0 when trigram_buckets > 0, got {self.trigram_phases}")


def init_wave126_aux_state(cfg: Wave126JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 126 `A2+S2` `aux_state` via Wave 125."""
    return init_wave125_aux_state(cfg.base)


def init_wave126_jax_params(cfg: Wave126JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 126 parameter pytree with direct real `8xVE` lift & optional `<BOS>` TrigramPhaseLift."""
    params = init_wave125_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 126)
    w124 = cfg.base.base
    b109 = w124.base.base.base.base.base
    d_c, d_attn, bf16 = int(b109.d_c), int(w124.attn_real_dim), bool(b109.bfloat16_weights)
    d_ri = 2 * d_c

    if bool(cfg.real_ve_direct):
        ve_ph = min(int(b109.ve_num_phases), d_c)
        for k in sorted(params["ve_banks"].keys()):
            bank = params["ve_banks"][k]
            bank.pop("lift_proj", None)
            u_ve = _np_polar_real(d_attn, 2 * ve_ph, rng)
            bank["lift_proj_real"] = _np_to_param(u_ve, bf16)
        for k in sorted(params["blocks"].keys()):
            params["blocks"][k].pop("ve_proj_real", None)

    if int(cfg.trigram_buckets) > 0:
        tri_b, tri_p = int(cfg.trigram_buckets), int(cfg.trigram_phases)
        u_tri = _np_polar_real(d_ri, 2 * tri_p, rng)
        params["read_in"]["trigram_readin"] = {
            "phase_table": {"phase_fp32": _np_to_param(rng.uniform(-math.pi, math.pi, (tri_b, tri_p)).astype(np.float32), False)},
            "lift_proj_real": _np_to_param(u_tri, bf16),
            "trigram_lambda": _np_to_param(np.array(WAVE126_TRIGRAM_LAMBDA_INIT, dtype=np.float32), False),
        }
    return params


def partition_wave126_jax_params(params: dict[str, Any], cfg: Wave126JaxModelConfig) -> dict[str, str]:
    """Route Wave 126 `lift_proj_real` -> `real_unitary`, `trigram phase` -> `phase`, `trigram_lambda` -> `scalar`."""
    buckets = partition_wave125_jax_params(params, cfg.base)
    flat = _flatten_params(params)
    for p, arr in flat.items():
        low = p.lower()
        if low.endswith(".lift_proj_real") and len(arr.shape) == 2:
            buckets[p] = "real_unitary"
        elif low.endswith("trigram_readin.phase_table.phase_fp32"):
            buckets[p] = "phase"
        elif low.endswith("trigram_readin.trigram_lambda"):
            buckets[p] = "scalar"
    return buckets


def build_wave126_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave126JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 126 optimizer state & metadata matching exact Wave 126 bucket routing."""
    opt_state, opt_meta = build_wave125_jax_train_state(params, model_cfg.base, opt_cfg)
    new_buckets = partition_wave126_jax_params(params, model_cfg)
    old_buckets = opt_meta["buckets"]
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf, adam_m, adam_v = dict(opt_state["muon_buf"]), dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_buckets.items():
        if b_new == old_buckets.get(p) and (p in muon_buf or p in adam_m):
            continue
        arr = flat[p]
        if b_new in muon_bkts:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            if p not in muon_buf:
                muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if p not in adam_m:
                z = jnp.zeros_like(arr, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_m[p], adam_v[p] = z, z
    new_opt_state = {
        "step": opt_state["step"],
        "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf,
        "adam_m": adam_m,
        "adam_v": adam_v,
    }
    return new_opt_state, {**opt_meta, "buckets": new_buckets}


def prepare_wave126_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave126JaxModelConfig,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 126 step weights directly (handles `real_ve_direct` & INT8-STE `trigram_readin` cleanly)."""
    w124 = cfg.base.base
    b109 = w124.base.base.base.base.base
    d_c, d_ri = int(b109.d_c), 2 * int(b109.d_c)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    use_ste = bool(b109.readout_cfg.enable_int8_ste) and (not bool(eval_mode))

    hoisted = prepare_wave123_step_weights({**params, "blocks": {}, "ve_banks": {}}, aux_state, w124.base, eval_mode=eval_mode)
    ve_out: dict[str, Any] = {}
    for k, bank in params["ve_banks"].items():
        ph = _int8_phase_ste_table_jax(bank["phase_table"]["phase_fp32"]) if use_ste else bank["phase_table"]["phase_fp32"]
        if bool(cfg.real_ve_direct):
            ve_out[k] = {"phase_table": {"phase_fp32": ph}, "lift_proj_real": bank["lift_proj_real"].astype(work_dt)}
        else:
            lp = bank["lift_proj"]
            ve_out[k] = {
                "phase_table": {"phase_fp32": ph},
                "lift_proj": {"weight_re": lp["weight_re"].astype(work_dt), "weight_im": lp["weight_im"].astype(work_dt)},
            }

    d_mlp = int(w124.mlp_real_dim)
    f_scale_mlp = math.sqrt(float(d_mlp) / float(max(1, d_ri)))
    g_scale = 1.0 / math.sqrt(float(min(16, d_ri)))
    blocks_out: dict[str, Any] = {}
    for b_k, blk_p in params["blocks"].items():
        g_raw = blk_p["attn_gamma_raw"].astype(jnp.float32)
        bw: dict[str, Any] = {
            "block_lambdas": blk_p["block_lambdas"],
            "qkv_proj_real": blk_p["qkv_proj_real"].astype(work_dt),
            "out_proj_real": blk_p["out_proj_real"].astype(work_dt),
            "attn_gate": {"weight": (blk_p["attn_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)},
            "vac_raw": blk_p["vac_raw"],
            "xsa_raw": blk_p["xsa_raw"],
            "attn_gamma": g_raw * g_raw,
            "mlp": {
                "stiefel_up_real": (blk_p["mlp"]["stiefel_up_real"].astype(jnp.float32) * f_scale_mlp).astype(work_dt),
                "w_down_real": blk_p["mlp"]["w_down_real"].astype(work_dt),
                "kerr_thresh": blk_p["mlp"]["kerr_thresh"],
            },
        }
        if "ve_gate" in blk_p:
            bw["sa_lambdas"] = blk_p["sa_lambdas"]
            bw["ve_gate"] = {"weight": (blk_p["ve_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)}
            if "ve_proj_real" in blk_p:
                bw["ve_proj_real"] = blk_p["ve_proj_real"].astype(work_dt)
        if "compact_wy_real" in blk_p:
            wy = blk_p["compact_wy_real"]
            bw["compact_wy_real"] = {
                "proj_k_real": wy["proj_k_real"].astype(work_dt),
                "alpha_gate_proj": {"weight": wy["alpha_gate_proj"]["weight"].astype(work_dt)},
                "theta_wy": wy["theta_wy"],
            }
        blocks_out[b_k] = bw

    ri_out = dict(hoisted["read_in"])
    if int(cfg.trigram_buckets) > 0 and "trigram_readin" in params["read_in"]:
        tr = params["read_in"]["trigram_readin"]
        tr_ph = _int8_phase_ste_table_jax(tr["phase_table"]["phase_fp32"]) if use_ste else tr["phase_table"]["phase_fp32"]
        ri_out["trigram_readin"] = {
            "phase_table": {"phase_fp32": tr_ph},
            "lift_proj_real": tr["lift_proj_real"].astype(work_dt),
            "trigram_lambda": tr["trigram_lambda"],
        }
    return {**hoisted, "read_in": ri_out, "ve_banks": ve_out, "blocks": blocks_out}


def _trigram_readin_w126_forward_jax(
    tri_w: dict[str, Any], idx: Any, doc_ids: Any, tri_buckets: int, tri_phases: int, dt: Any
) -> Any:
    """`<BOS>`-isolated TrigramPhaseLift hashing `(t-2, t-1, t)` strictly within the same document (`6` args)."""
    idx_i32 = idx.astype(jnp.int32)
    bsz, seq_t = idx_i32.shape
    if seq_t < 3:
        return jnp.zeros((bsz, seq_t, int(tri_w["lift_proj_real"].shape[0])), dtype=dt)
    t_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1)
    t_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
    same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
    same_2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1)
    same_d = same_1 & same_2
    mod_n = max(1, int(tri_buckets) - 1)
    raw_h = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m2 * WAVE126_TRIGRAM_HASH_P1, t_m1 * WAVE126_TRIGRAM_HASH_P2),
        idx_i32 * WAVE126_TRIGRAM_HASH_P3,
    )
    h_tri = jnp.where(same_d, jnp.remainder(jnp.abs(raw_h), mod_n) + 1, 0)
    phi = tri_w["phase_table"]["phase_fp32"][h_tri]
    sc = 1.0 / math.sqrt(float(max(1, int(tri_phases))))
    cs = jnp.concatenate((jnp.cos(phi) * sc, jnp.sin(phi) * sc), axis=-1).astype(dt)
    vec = _jmm(cs, tri_w["lift_proj_real"].T).astype(dt)
    return (tri_w["trigram_lambda"].astype(jnp.float32) * same_d[..., None].astype(jnp.float32)).astype(dt) * vec


def _ve_w126_forward_jax(bank_p: dict[str, Any], idx: Any, d_c: int, ve_ph: int, real_direct: bool) -> Any:
    """Compute VE representation: direct real `(B, T, d_attn)` when `real_direct=True`, else Wave 125 complex `(B, T, 2*d_c)`."""
    if not bool(real_direct):
        return _ve_forward_jax(bank_p, idx, d_c, ve_ph)
    dt = bank_p["lift_proj_real"].dtype
    p_scale = 1.0 / math.sqrt(float(max(1, min(ve_ph, d_c))))
    phi = bank_p["phase_table"]["phase_fp32"][idx]
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    return _jmm(cs, bank_p["lift_proj_real"].T).astype(dt)


def _block_forward_w126(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave126JaxModelConfig,
    layer_cfg: tuple[int, float, str],
) -> Any:
    """Single Wave 126 block: BF16 `B1-poly` attn + direct real VE + real WY (`c_sz=64`) + INT8 `QT` MLP (`6` args)."""
    w125 = cfg.base
    w124 = w125.base
    b109 = w124.base.base.base.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt = int(layer_cfg[0]), float(layer_cfg[1]), str(layer_cfg[2])
    bsz, seq_t, d_ri = x.shape
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    dt = x.dtype
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    if ve_l is not None and "ve_gate" in blk_w:
        if bool(cfg.real_ve_direct):
            ve_b = ve_l.astype(dt).reshape(bsz, seq_t, n_h, d_real)
        else:
            ve_b = _jmm(ve_l, blk_w["ve_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
        vg = (
            2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32)
        )[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v = s0 * v + s1 * (ve_b * vg)

    q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k, 1, 2)), cos_4d, sin_4d)
    v = jnp.swapaxes(v, 1, 2)
    if win_l == 0 and seq_t > 1:
        k = _apply_real_half_key_shift_jax(k, doc_ids)

    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_f = WAVE103_NORM_EPS + float(w125.vac_scale) * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    a_cfg = Wave125B1PolyAttnConfig(
        window_size=int(win_l),
        vac_eps=float(b109.attn_cfg.vac_eps),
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

    ag = (
        2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32)
    )[..., None].astype(dt)
    o_flat = (jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn)
    x = x + resid_scale * _jmm(o_flat, blk_w["out_proj_real"].T).astype(dt)

    if "compact_wy_real" in blk_w:
        wy = blk_w["compact_wy_real"]
        d_wy_h = min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) if (d_ri % min(WAVE125_REAL_WY_HEAD_DIM_LOCKED, d_ri) == 0) else math.gcd(d_ri, WAVE125_REAL_WY_HEAD_DIM_LOCKED)
        h_wy = d_ri // d_wy_h
        x_in = _complex_rms_norm_jax(x)
        v_r = _real_unit_norm_jax(_jmm(x_in, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, h_wy, d_wy_h))
        g_raw = _jmm(x_in.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(float(d_ri)))
        th = wy["theta_wy"].astype(jnp.float32)
        th_eff = WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th))
        beta_wy = jnp.swapaxes(th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        y_wy = real_contractive_compact_wy_chunked_jax(
            jnp.swapaxes(x.reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(v_r, 1, 2), beta_wy, doc_ids, int(w125.wy_chunk_size)
        )
        x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)

    mlp_w = blk_w["mlp"]
    z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mlp_w["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * linear_qt_dispatch_jax(y_r, mlp_w["w_down_real"], mlp_qt)


def wave126_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave126JaxModelConfig, eval_mode: bool = False
) -> tuple[Any, Any]:
    """Compute final normalized Wave 126 trunk features `(B, T, 2*d_c)` and `doc_ids` (`4` args <= 8)."""
    w125 = cfg.base
    w124 = w125.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)

    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    if int(cfg.trigram_buckets) > 0 and "trigram_readin" in hoisted_w["read_in"]:
        x0 = _complex_rms_norm_jax(
            x0 + _trigram_readin_w126_forward_jax(
                hoisted_w["read_in"]["trigram_readin"], idx, doc_ids, int(cfg.trigram_buckets), int(cfg.trigram_phases), x0.dtype
            )
        )
    dt = x0.dtype
    real_ve = bool(cfg.real_ve_direct)
    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, real_ve) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if bool(eval_mode) else str(cfg.mlp_qt_mode)
    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            if use_su2:
                x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip)
            else:
                x = x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> Any:
            return _block_forward_w126(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

        if idx_l < remat_n:
            x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            x = _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x), doc_ids


def wave126_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave126JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    flags: tuple[bool, bool, bool] = (False, False, True),
    mtp_weight_override: Any | None = None,
) -> Any:
    """Compute scalar Wave 126 CE + static-gated `<BOS>`-isolated `t+2` MTP loss (`7` args <= 8).

    `flags = (eval_mode, return_aux, enable_mtp)` keeps XLA dead-code elimination exact when `enable_mtp=False`.
    """
    if aux_state is None:
        raise ValueError("Wave 126 A2+S2 requires aux_state.")
    eval_mode, return_aux, enable_mtp = bool(flags[0]), bool(flags[1]), bool(flags[2])
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave126_forward_features_from_hoisted(hoisted_w, idx, cfg, eval_mode=eval_mode)
    b110 = cfg.base.base.base.base.base.base
    rc = b110.base.readout_cfg
    d_ri, work_dt = int(rc.d_model_ri), h_ri.dtype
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
    if (not eval_mode) and enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(
            xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110
        )
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_weight_override is None else jnp.asarray(mtp_weight_override, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def compute_wave126_analytical_flops_per_token(
    cfg: Wave126JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact Wave 126 FLOPs/token (accounts for direct real `8xVE` lift reduction)."""
    base = compute_wave125_analytical_flops_per_token(cfg.base, int(seq_len), int(batch_tokens))
    if not bool(cfg.real_ve_direct):
        return base
    b109 = cfg.base.base.base.base.base.base.base
    d_c, d_attn = int(b109.d_c), int(cfg.base.base.attn_real_dim)
    n_ve = int(b109.num_ve_banks)
    # Direct real VE removes 8x ve_proj_real (2048->1024) GEMMs: -2 * 2*d_c * d_attn fwd per VE layer
    delta_fwd = -float(n_ve) * 2.0 * float(2 * d_c) * float(d_attn)
    return {
        **base,
        "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + 3.0 * delta_fwd),
        "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + 3.0 * delta_fwd),
    }


def _w126_train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave126JaxModelConfig,
    opt_meta: dict[str, Any],
    step_flags: tuple[int, bool],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 126 hoisted-VJP grad-accum + Riemannian Muon + AdamW step (`8` args)."""
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    cap_k, enable_mtp = int(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m = ss if ss.ndim == 0 else ss[0]
    mtp_w = None if ss.ndim == 0 else ss[1]
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave126_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave126_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, flags=(False, True, enable_mtp), mtp_weight_override=mtp_w)
        return wave126_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, flags=(False, False, enable_mtp), mtp_weight_override=mtp_w), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (lm, xcm), gm = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), xcm

    (loss_sum, g_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP)))) * jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), float(opt_meta.get("grad_clip_norm", WAVE107_GLOBAL_GRAD_CLIP_NORM)))
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]
    new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma")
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

    loss_avg = loss_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_o, loss_avg, (xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16))


def make_wave126_jax_train_step(
    model_cfg: Wave126JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0, enable_mtp: bool = True
) -> Any:
    """Compile a donated-buffer `jax.jit` Wave 126 training step (`4` args <= 8)."""
    cap_k, use_mtp = int(k_capture), bool(enable_mtp)

    @partial(jax.jit, donate_argnums=(0, 1))
    def _step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        lr_scales_5d: Any,
        step_scalars: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _w126_train_step_core(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, step_scalars), model_cfg, opt_meta, (cap_k, use_mtp)
        )

    return _step


def retract_wave126_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Retract all Wave 124/125/126 `real_unitary` leaves (including `lift_proj_real`) onto the real Stiefel manifold."""
    p_ret = retract_wave124_real_stiefel_ema(params)
    flat = _flatten_params(p_ret)
    changed = False
    for k, v in list(flat.items()):
        if k.lower().endswith(".lift_proj_real"):
            t_in = _leaf_to_torch_tensor(v)
            want_bf16 = t_in.dtype == torch.bfloat16
            arr = t_in.float().numpy()
            if arr.ndim == 2:
                q = _polar_retract_real_np(arr) if arr.shape[0] >= arr.shape[1] else _polar_retract_real_np(arr.T).T
                t_out = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
                flat[k] = _torch_tensor_to_leaf(t_out.to(torch.bfloat16) if want_bf16 else t_out)
                changed = True
    return _unflatten_params(flat) if changed else p_ret


def save_wave126_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave126JaxModelConfig, path: Path | str, aux_state: dict[str, Any] | None = None
) -> Path:
    """Atomically save Wave 126 checkpoint as `.pt` (all `real_unitary` leaves retracted, train-only MTP stripped)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    p_ret = retract_wave126_real_stiefel_ema({k: v for k, v in params.items() if k != "mtp_unitary"})
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(p_ret).items()}
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    b109 = cfg.base.base.base.base.base.base.base
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(b109.d_c)
    cfg_dict["num_heads"] = int(cfg.base.base.attn_complex_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"arch": "wave126_fast_sparse_b1poly_quantum_gpt", "cfg": cfg_dict, "state_dict": sd}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "WAVE126_DEFAULT_MLP_QT_MODE",
    "WAVE126_DEFAULT_MTP_SKIP_TAU",
    "WAVE126_DEFAULT_TRIGRAM_PHASES",
    "WAVE126_TRIGRAM_HASH_P1",
    "WAVE126_TRIGRAM_HASH_P2",
    "WAVE126_TRIGRAM_HASH_P3",
    "WAVE126_TRIGRAM_LAMBDA_INIT",
    "Wave126JaxModelConfig",
    "build_wave126_jax_train_state",
    "compute_wave126_analytical_flops_per_token",
    "init_wave126_aux_state",
    "init_wave126_jax_params",
    "make_wave126_jax_train_step",
    "partition_wave126_jax_params",
    "prepare_wave126_step_weights",
    "retract_wave126_real_stiefel_ema",
    "save_wave126_checkpoint_as_torch_pt",
    "wave126_forward_features_from_hoisted",
    "wave126_forward_loss_from_hoisted",
]
