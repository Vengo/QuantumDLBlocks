r"""Wave 124 Pure-Quantum JAX Model Composition: `B2` Real-Bottleneck Attention + Real Contractive Compact-WY.

When to Use This Building Block:
- Pre-staged for Wave 124 (`EXPERIMENT_PLAN_143.md` pending Wave 123 `A3`/`A2` results) to capture the
  `~15–20%` attention wall-clock speedup on top of Wave 123's real-quadrature `O(2 d_c)` Stiefel MLP while
  preserving `100%` of the $U(1)$-invariant complex RoPE envelope (`r^2 + m^2`) and `128`-lane TPU Mosaic
  alignment:
  1. **Real-Bottleneck Attention (`2048 -> 1024` `QKV`, `1024 -> 2048` `O`, `H = 8` complex heads @ `d_c_h = 64`)**:
     - Cuts attention projection FLOPs `2.0x` and `QK^T` FLOPs `2.0x–4.0x` at exact iso-parameters vs complex
       `1024c -> 1024c` (`16` heads @ `64c`), AND cuts Muon Polar Express Gram FLOPs `2.4x` (`1024 x 1024`
       short-side Gram = `10.74 GFLOPs/step/matrix` vs `25.77` complex!).
     - Reshapes the `1024` real `Q, K, V` stream into `H = 8` complex heads of `(re=64, im=64)` (`d2 = 128`
       packed minor axis), calling frozen `wave109_pallas_flash_born_attention` directly with **zero** new
       Pallas kernel code and **zero** `64 -> 128` lane padding!
  2. **Real Contractive Compact-WY (`wy_kind = "real_damped"`, `I - Y T Y^T`, `||H_t||_2 <= 1`)**:
     - Replaces complex Householder (`4` real matmuls + complex phase factors that drifted in `16L`/`24L`) with
       a strictly non-expansive real rank-1 block Householder (`beta_t in [0, 1.9]`, `1` real matmul), cutting
       WY FLOPs `~4x` while keeping `<BOS>` document isolation and exact associative parallel scan.
  3. **Configurable Real-Quadrature `O(2 d_c)` Stiefel MLP (`mlp_real_dim` = `3072 | 4096 | 6144`)** and
     optional zero-FLOP **`BigramPhaseLift`** (`bigram_buckets`, `bigram_phases`, `num_ve_banks`).

Why It Was Built & Provenance (`Wave 124` / Rule 4 & Rule 6):
- Composes frozen Wave 103–123 primitives without mutating any legacy wave file (`0` forbidden ops, `0` `complex64`).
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
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_COMPACT_WY_CHUNK
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    WAVE103_UNIFORM_SQRT3,
    WAVE103_VAC_SCALE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_rms_norm_jax,
    _flatten_params,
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
from qdlblocks_jax.wave109_pallas_kernels import (
    Wave109BornAttnConfig,
    resolve_wave109_window_schedule,
    wave109_pallas_flash_born_attention,
)
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
)
from qdlblocks_jax.wave112_entangler_and_wy import WAVE112_WY_DAMPED_THETA_INIT
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    Wave123JaxModelConfig,
    _readin_w123_forward_jax,
    build_wave123_jax_train_state,
    compute_wave123_analytical_flops_per_token,
    init_wave123_aux_state,
    init_wave123_jax_params,
    partition_wave123_jax_params,
    prepare_wave123_step_weights,
    retract_wave123_real_stiefel_ema,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Wave 124 `B2` Pre-Stage Specification
# ==============================================================================
WAVE124_VALID_ATTN_KINDS: tuple[str, ...] = ("b2_real_bottleneck",)
WAVE124_VALID_WY_KINDS: tuple[str, ...] = ("real_damped", "none")
WAVE124_DEFAULT_ATTN_REAL_DIM: int = 1024
WAVE124_DEFAULT_ATTN_COMPLEX_HEADS: int = 8
WAVE124_DEFAULT_MLP_REAL_DIM: int = 3072
WAVE124_REAL_WY_HEAD_DIM: int = 64
WAVE124_REAL_WY_BETA_MAX: float = 1.90
WAVE124_REAL_WY_CHUNK: int = WAVE103_COMPACT_WY_CHUNK


@dataclass(frozen=True)
class Wave124JaxModelConfig:
    """Wave 124 `B2` real-bottleneck attention + real Compact-WY + real-quadrature MLP config (`6` fields <= 8)."""

    base: Wave123JaxModelConfig = Wave123JaxModelConfig()
    attn_kind: str = "b2_real_bottleneck"
    attn_real_dim: int = WAVE124_DEFAULT_ATTN_REAL_DIM
    attn_complex_heads: int = WAVE124_DEFAULT_ATTN_COMPLEX_HEADS
    mlp_real_dim: int = WAVE124_DEFAULT_MLP_REAL_DIM
    wy_kind: str = "real_damped"

    def __post_init__(self) -> None:
        if str(self.attn_kind) not in WAVE124_VALID_ATTN_KINDS:
            raise ValueError(f"Unsupported attn_kind={self.attn_kind!r}")
        if str(self.wy_kind) not in WAVE124_VALID_WY_KINDS:
            raise ValueError(f"Unsupported wy_kind={self.wy_kind!r}")
        if int(self.attn_real_dim) % (2 * int(self.attn_complex_heads)) != 0:
            raise ValueError(
                f"attn_real_dim={self.attn_real_dim} must be divisible by 2*attn_complex_heads={2*self.attn_complex_heads}"
            )
        if int(self.mlp_real_dim) <= 0:
            raise ValueError(f"mlp_real_dim must be > 0, got {self.mlp_real_dim}")


def init_wave124_aux_state(cfg: Wave124JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 124 `A2+S2` `aux_state` via Wave 123."""
    return init_wave123_aux_state(cfg.base)


def init_wave124_jax_params(cfg: Wave124JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 124 `B2` parameter pytree with real bottleneck `QKV/O`, real WY, & configurable real MLP."""
    params = init_wave123_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 124)
    b109 = cfg.base.base.base.base.base
    d_c, bf16 = int(b109.d_c), bool(b109.bfloat16_weights)
    d_ri = 2 * d_c
    d_attn = int(cfg.attn_real_dim)
    n_h_c = int(cfg.attn_complex_heads)
    gate_ch = min(16, d_ri)
    d_mlp = int(cfg.mlp_real_dim)

    bound_qkv = WAVE103_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, d_ri))))
    for idx_l, blk in params["blocks"].items():
        blk = dict(blk)
        # B2 Real-Bottleneck Attention projections: (3, d_attn, 2*d_c) and (2*d_c, d_attn)
        blk.pop("qkv_proj", None)
        blk.pop("out_proj", None)
        blk["qkv_proj_real"] = _np_to_param(
            rng.uniform(-bound_qkv, bound_qkv, (3, d_attn, d_ri)).astype(np.float32), bf16
        )
        blk["out_proj_real"] = _np_to_param(np.zeros((d_ri, d_attn), dtype=np.float32), bf16)
        blk["attn_gate"] = {"weight": _np_to_param(np.zeros((n_h_c, gate_ch), dtype=np.float32), bf16)}
        blk["vac_raw"] = _np_to_param(np.full((n_h_c,), float(np.asarray(blk["vac_raw"])[0]), dtype=np.float32), False)
        blk["xsa_raw"] = _np_to_param(np.full((n_h_c,), float(np.asarray(blk["xsa_raw"])[0]), dtype=np.float32), False)
        if "attn_gamma_raw" in blk:
            blk["attn_gamma_raw"] = _np_to_param(
                np.full((n_h_c,), float(np.asarray(blk["attn_gamma_raw"])[0]), dtype=np.float32), False
            )
        if "ve_gate" in blk:
            blk["ve_gate"] = {"weight": _np_to_param(np.zeros((n_h_c, gate_ch), dtype=np.float32), bf16)}
            # Project VE from 2*d_c into d_attn cleanly via fixed-shape real linear
            blk["ve_proj_real"] = _np_to_param(_np_polar_real(d_attn, d_ri, rng), bf16)

        # Real Contractive Compact-WY (replaces complex WY on anchor layers)
        if "compact_wy" in blk:
            blk.pop("compact_wy")
            if str(cfg.wy_kind) == "real_damped":
                d_wy_h = min(WAVE124_REAL_WY_HEAD_DIM, d_ri) if (d_ri % min(WAVE124_REAL_WY_HEAD_DIM, d_ri) == 0) else math.gcd(d_ri, WAVE124_REAL_WY_HEAD_DIM)
                h_wy = d_ri // d_wy_h
                b_ag = WAVE103_UNIFORM_SQRT3 / math.sqrt(float(max(1, d_ri)))
                blk["compact_wy_real"] = {
                    "proj_k_real": _np_to_param(_np_polar_real(d_ri, d_ri, rng), bf16),
                    "alpha_gate_proj": {"weight": _np_to_param(rng.uniform(-b_ag, b_ag, (h_wy, d_ri)).astype(np.float32), bf16)},
                    "theta_wy": _np_to_param(np.full((h_wy,), WAVE112_WY_DAMPED_THETA_INIT, dtype=np.float32), False),
                }

        # Configurable Real-Quadrature O(2 d_c) Stiefel MLP
        blk["mlp"] = {
            "stiefel_up_real": _np_to_param(_np_polar_real(d_mlp, d_ri, rng), bf16),
            "w_down_real": _np_to_param(np.zeros((d_ri, d_mlp), dtype=np.float32), bf16),
            "kerr_thresh": _np_to_param(np.zeros((d_mlp,), dtype=np.float32), False),
        }
        params["blocks"][idx_l] = blk
    return params


def partition_wave124_jax_params(params: dict[str, Any], cfg: Wave124JaxModelConfig) -> dict[str, str]:
    """Partition Wave 124 leaves (`real_unitary` for `stiefel_up_real`/`proj_k_real`/`ve_proj_real`, `real_muon` for `qkv/out/w_down`)."""
    buckets = partition_wave123_jax_params(params, cfg.base)
    flat = _flatten_params(params)
    for p, arr in flat.items():
        low = p.lower()
        shp = tuple(int(s) for s in arr.shape)
        if low.endswith((".mlp.stiefel_up_real", ".compact_wy_real.proj_k_real", ".ve_proj_real")) and len(shp) == 2:
            buckets[p] = "real_unitary"
        elif low.endswith((".qkv_proj_real", ".out_proj_real", ".mlp.w_down_real", ".compact_wy_real.alpha_gate_proj.weight")):
            buckets[p] = "real_muon"
    return buckets


def build_wave124_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave124JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 124 optimizer state & metadata matching exact Wave 124 bucket routing."""
    opt_state, opt_meta = build_wave123_jax_train_state(params, model_cfg.base, opt_cfg)
    new_buckets = partition_wave124_jax_params(params, model_cfg)
    old_buckets = opt_meta["buckets"]
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf, adam_m, adam_v = dict(opt_state["muon_buf"]), dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_buckets.items():
        if b_new == old_buckets.get(p):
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


def _inv_rec_tril_real_jax(m_mat: Any, c_sz: int) -> Any:
    """Exact recursive divide-and-conquer inversion of unit lower-triangular `(N, c, c)` real matrices `(I + M)^{-1}`."""
    if c_sz == 1:
        return jnp.ones_like(m_mat)
    if c_sz == 2:
        out = jnp.zeros_like(m_mat)
        out = out.at[:, 0, 0].set(1.0).at[:, 1, 1].set(1.0).at[:, 1, 0].set(-m_mat[:, 1, 0])
        return out
    half = c_sz // 2
    inv_tl = _inv_rec_tril_real_jax(m_mat[:, :half, :half], half)
    inv_br = _inv_rec_tril_real_jax(m_mat[:, half:, half:], c_sz - half)
    bl = -jnp.matmul(jnp.matmul(inv_br, m_mat[:, half:, :half]), inv_tl)
    top = jnp.concatenate((inv_tl, jnp.zeros((m_mat.shape[0], half, c_sz - half), dtype=m_mat.dtype)), axis=-1)
    bot = jnp.concatenate((bl, inv_br), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def real_contractive_compact_wy_jax(
    psi_r: Any, v_r: Any, beta_r: Any, doc_ids: Any
) -> Any:
    """Chunkwise real contractive Compact-WY `I - Y T Y^T` (`||H_t||_2 <= 1`, `<BOS>`-isolated, `4` args <= 8)."""
    bsz, n_heads, seq_t, d_h = psi_r.shape
    if seq_t == 0:
        return psi_r
    work_dt, acc_dt, c_sz, n_bh = psi_r.dtype, jnp.float32, WAVE124_REAL_WY_CHUNK, bsz * n_heads
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_r = jnp.pad(psi_r, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_r = jnp.pad(v_r, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        beta_r = jnp.pad(beta_r, ((0, 0), (0, 0), (0, pad_len)))
        doc_pad = jnp.concatenate((doc_ids, jnp.broadcast_to(doc_ids[:, -1:], (bsz, pad_len))), axis=1)
    else:
        doc_pad = doc_ids
    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_c = psi_r.reshape(n_bh, n_blk, c_sz, d_h)
    v_c = v_r.reshape(n_bh, n_blk, c_sz, d_h)
    b_c = beta_r.reshape(n_bh, n_blk, c_sz).astype(acc_dt)
    doc_c = jnp.broadcast_to(doc_pad[:, None, :], (bsz, n_heads, t_pad)).reshape(n_bh, n_blk, c_sz)

    gram = jnp.matmul(v_c, jnp.swapaxes(v_c, -1, -2), preferred_element_type=acc_dt)
    same_doc = doc_c[:, :, :, None] == doc_c[:, :, None, :]
    tril_s = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=-1)[None, None, :, :]
    tril_d = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    m_mat = jnp.where(same_doc & tril_s, b_c[:, :, :, None] * gram, 0.0)
    inv_m = _inv_rec_tril_real_jax(m_mat.reshape(n_bh * n_blk, c_sz, c_sz), c_sz).reshape(n_bh, n_blk, c_sz, c_sz)
    t_mat = jnp.where(same_doc & tril_d, inv_m * b_c[:, :, None, :], 0.0).astype(work_dt)

    # Chunk-level composite operator Q_b = I - Y_end^T T_b Y_end (acts on incoming state across chunks)
    end_m = (doc_c == doc_c[:, :, -1:]).astype(work_dt)[:, :, :, None]
    v_end = v_c * end_m
    tv_end = jnp.matmul(t_mat, v_end, preferred_element_type=acc_dt).astype(work_dt)
    eye_d = jnp.eye(d_h, dtype=acc_dt)[None, None, :, :]
    q_blk = (eye_d - jnp.matmul(jnp.swapaxes(v_end, -1, -2), tv_end, preferred_element_type=acc_dt)).astype(work_dt)

    # Associative prefix scan over chunk operators with <BOS> document reset
    link_b = (doc_c[:, 1:, 0] == doc_c[:, :-1, -1])
    link_full = jnp.concatenate((jnp.zeros((n_bh, 1), dtype=jnp.bool_), link_b), axis=1)

    def _assoc_op(lhs: tuple[Any, Any], rhs: tuple[Any, Any]) -> tuple[Any, Any]:
        ql, ll = lhs
        qr, lr = rhs
        prod = jnp.matmul(qr, ql, preferred_element_type=acc_dt).astype(work_dt)
        return jnp.where(lr[:, :, None, None], prod, qr), ll & lr

    q_scan, _ = jax.lax.associative_scan(_assoc_op, (q_blk, link_full), axis=1)
    eye_init = jnp.broadcast_to(jnp.eye(d_h, dtype=work_dt)[None, None, :, :], (n_bh, 1, d_h, d_h))
    s_in = jnp.concatenate((eye_init, q_scan[:, :-1]), axis=1)
    s_in_eff = jnp.where(link_full[:, :, None, None], s_in, eye_init)

    # Apply incoming state to tokens still in chunk's first document, then apply intra-chunk Householder WY
    start_m = (doc_c == doc_c[:, :, :1]).astype(work_dt)[:, :, :, None]
    p_rot = jnp.matmul(p_c, jnp.swapaxes(s_in_eff, -1, -2), preferred_element_type=acc_dt).astype(work_dt)
    p_eff = jnp.where(start_m > 0, p_rot, p_c)
    triu_d = jnp.triu(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    vp = jnp.matmul(v_c, jnp.swapaxes(p_eff, -1, -2), preferred_element_type=acc_dt)
    vp_causal = jnp.where(same_doc & triu_d, vp, 0.0).astype(work_dt)
    tvp = jnp.matmul(t_mat, vp_causal, preferred_element_type=acc_dt)
    tvp_causal = jnp.where(same_doc & triu_d, tvp, 0.0).astype(work_dt)
    y_c = (p_eff.astype(acc_dt) - jnp.matmul(jnp.swapaxes(tvp_causal, -1, -2), v_c, preferred_element_type=acc_dt)).astype(work_dt)
    y_out = y_c.reshape(bsz, n_heads, t_pad, d_h)
    return y_out[:, :, :seq_t, :]


def prepare_wave124_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave124JaxModelConfig,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 124 `B2` step weights (readin + VE + real bottleneck blocks + `A2+S2` readout)."""
    b109 = cfg.base.base.base.base.base
    d_c, d_ri = int(b109.d_c), 2 * int(b109.d_c)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    # Reuse Wave 123 hoisting for read_in (incl. bigram_readin), ve_banks, psi0_highway, skips, mtp, and readout.
    hoisted = prepare_wave123_step_weights({**params, "blocks": {}}, aux_state, cfg.base, eval_mode=eval_mode)

    d_mlp = int(cfg.mlp_real_dim)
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
            bw["ve_proj_real"] = blk_p["ve_proj_real"].astype(work_dt)
        if "compact_wy_real" in blk_p:
            wy = blk_p["compact_wy_real"]
            bw["compact_wy_real"] = {
                "proj_k_real": wy["proj_k_real"].astype(work_dt),
                "alpha_gate_proj": {"weight": wy["alpha_gate_proj"]["weight"].astype(work_dt)},
                "theta_wy": wy["theta_wy"],
            }
        blocks_out[b_k] = bw
    return {**hoisted, "blocks": blocks_out}


def _block_forward_w124_b2(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave124JaxModelConfig,
    layer_cfg: tuple[int, float],
) -> Any:
    """Single Wave 124 `B2` block forward: real `2048->1024->2048` attn + `wave109` Pallas + real WY + real MLP (`6` args)."""
    b109 = cfg.base.base.base.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale = int(layer_cfg[0]), float(layer_cfg[1])
    bsz, seq_t, d_ri = x.shape
    d_attn = int(cfg.attn_real_dim)
    n_h = int(cfg.attn_complex_heads)
    d_c_h = d_attn // (2 * n_h)
    d_c_attn = n_h * d_c_h
    dt = x.dtype
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv_w = blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri)
    qkv = _jmm(h, qkv_w.T).astype(dt).reshape(bsz, seq_t, 3, 2, n_h, d_c_h)
    q_re, q_im = qkv[:, :, 0, 0], qkv[:, :, 0, 1]
    k_re, k_im = qkv[:, :, 1, 0], qkv[:, :, 1, 1]
    v_re, v_im = qkv[:, :, 2, 0], qkv[:, :, 2, 1]

    if ve_l is not None and "ve_gate" in blk_w and "ve_proj_real" in blk_w:
        ve_b = _jmm(ve_l, blk_w["ve_proj_real"].T).astype(dt)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v_re = s0 * v_re + s1 * (ve_b[..., :d_c_attn].reshape(bsz, seq_t, n_h, d_c_h) * vg)
        v_im = s0 * v_im + s1 * (ve_b[..., d_c_attn:].reshape(bsz, seq_t, n_h, d_c_h) * vg)

    q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(q_re, 1, 2), jnp.swapaxes(q_im, 1, 2))
    k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(k_re, 1, 2), jnp.swapaxes(k_im, 1, 2))
    v_re, v_im = jnp.swapaxes(v_re, 1, 2), jnp.swapaxes(v_im, 1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    if win_l == 0 and seq_t > 1:
        k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)

    qk_scale = float(d_c_h) ** 0.25
    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_f = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    a_cfg = Wave109BornAttnConfig(
        window_size=int(win_l),
        vac_eps=float(b109.attn_cfg.vac_eps),
        block_q=min(int(b109.attn_cfg.block_q), max(8, seq_t)),
        block_k=min(int(b109.attn_cfg.block_k), max(8, seq_t)),
        use_pallas=bool(b109.attn_cfg.use_pallas),
        attn_mode=str(b109.attn_cfg.attn_mode),
    )
    o_re, o_im = wave109_pallas_flash_born_attention(
        q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, a_cfg, (doc_ids, vac_f, blk_w["attn_gamma"])
    )
    vn_re, vn_im = _complex_head_unit_norm_jax(v_re, v_im)
    ov_re = jnp.sum(o_re.astype(jnp.float32) * vn_re.astype(jnp.float32) + o_im.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    ov_im = jnp.sum(o_im.astype(jnp.float32) * vn_re.astype(jnp.float32) - o_re.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o_re = (o_re.astype(jnp.float32) - xsa_a * (ov_re * vn_re.astype(jnp.float32) - ov_im * vn_im.astype(jnp.float32))).astype(dt)
    o_im = (o_im.astype(jnp.float32) - xsa_a * (ov_re * vn_im.astype(jnp.float32) + ov_im * vn_re.astype(jnp.float32))).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_flat = jnp.concatenate(((jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c_attn), (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c_attn)), axis=-1)
    x = x + resid_scale * _jmm(o_flat, blk_w["out_proj_real"].T).astype(dt)

    if "compact_wy_real" in blk_w:
        wy = blk_w["compact_wy_real"]
        d_wy_h = min(WAVE124_REAL_WY_HEAD_DIM, d_ri) if (d_ri % min(WAVE124_REAL_WY_HEAD_DIM, d_ri) == 0) else math.gcd(d_ri, WAVE124_REAL_WY_HEAD_DIM)
        h_wy = d_ri // d_wy_h
        x_in = _complex_rms_norm_jax(x)
        k_r = _jmm(x_in, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, h_wy, d_wy_h)
        k_f = k_r.astype(jnp.float32)
        v_r = (k_f * _rsqrt_jax(jnp.sum(k_f * k_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)).astype(dt)
        g_raw = _jmm(x_in.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(float(d_ri)))
        th = wy["theta_wy"].astype(jnp.float32)
        th_eff = WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th))
        beta_wy = jnp.swapaxes(th_eff[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        y_wy = real_contractive_compact_wy_jax(jnp.swapaxes(x.reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(v_r, 1, 2), beta_wy, doc_ids)
        x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)

    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    z_r = _jmm(h_mlp, mlp_w["stiefel_up_real"].T).astype(dt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * _jmm(y_r, mlp_w["w_down_real"].T).astype(dt)


def wave124_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave124JaxModelConfig
) -> tuple[Any, Any]:
    """Compute final normalized Wave 124 `B2` trunk features `(B, T, 2*d_c)` and `doc_ids` (`3` args <= 8)."""
    b110 = cfg.base.base.base.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_tot = int(b109.d_c), int(b109.num_layers)
    n_h_skip = int(b109.n_heads)
    d_c_h = int(cfg.attn_real_dim) // (2 * int(cfg.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, cfg.base)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_c_h, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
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
            return _block_forward_w124_b2(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale)))

        if idx_l < remat_n:
            x = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            x = _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x), doc_ids


def wave124_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave124JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
    mtp_weight_override: Any | None = None,
) -> Any:
    """Compute scalar Wave 124 `B2` CE + optional `<BOS>`-isolated `t+2` MTP loss (`8` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 124 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave124_forward_features_from_hoisted(hoisted_w, idx, cfg)
    b110 = cfg.base.base.base.base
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
    if (not bool(eval_mode)) and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w:
        loss_t2 = compute_train_only_t2_root_mtp_loss_jax(
            xc_norm, tgt.astype(jnp.int32), doc_ids, hoisted_w, aux_state, (row_scale, row_detune), b110
        )
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_weight_override is None else jnp.asarray(mtp_weight_override, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    return (loss_tot, jax.lax.stop_gradient(xc_norm)) if return_aux else loss_tot


def compute_wave124_analytical_flops_per_token(
    cfg: Wave124JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact Wave 124 `B2` analytical FLOPs/token (real bottleneck attn + real WY + configurable real MLP)."""
    base = compute_wave123_analytical_flops_per_token(cfg.base, int(seq_len), int(batch_tokens))
    b109 = cfg.base.base.base.base.base
    d_c, d_ri, n_l = int(b109.d_c), 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, d_mlp = int(cfg.attn_real_dim), int(cfg.mlp_real_dim)
    old_attn_proj_fwd = float(n_l) * 4.0 * 8.0 * float(d_c * d_c)
    new_attn_proj_fwd = float(n_l) * 4.0 * 2.0 * float(d_ri * d_attn)
    n_ve_layers = min(n_l, 2 * int(b109.num_ve_banks))
    ve_proj_fwd = float(n_ve_layers) * 2.0 * float(d_ri * d_attn)
    old_mlp_fwd = float(base["mlp_fwd_flops_per_tok"])
    new_mlp_fwd = float(n_l) * 8.0 * float(d_c * d_mlp)
    # Attention score+value contraction scales linearly with complex head width (d_c_attn = d_attn/2 vs d_c)
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    old_qk_pv_fwd = eff_ctx * 8.0 * float(d_c)
    new_qk_pv_fwd = eff_ctx * 8.0 * float(d_attn // 2)
    delta_fwd = (new_attn_proj_fwd - old_attn_proj_fwd) + ve_proj_fwd + (new_mlp_fwd - old_mlp_fwd) + (new_qk_pv_fwd - old_qk_pv_fwd)
    return {
        **base,
        "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + 3.0 * delta_fwd),
        "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + 3.0 * delta_fwd),
        "attn_proj_fwd_flops_per_tok": new_attn_proj_fwd,
        "ve_proj_fwd_flops_per_tok": ve_proj_fwd,
        "mlp_fwd_flops_per_tok": new_mlp_fwd,
    }


def _w124_train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave124JaxModelConfig,
    opt_meta: dict[str, Any],
    cap_k: int,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 124 `B2` hoisted-VJP grad-accum + Riemannian Muon + AdamW step (`8` args <= 8)."""
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m = ss if ss.ndim == 0 else ss[0]
    mtp_w = None if ss.ndim == 0 else ss[1]
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave124_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave124_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True, mtp_weight_override=mtp_w)
        return wave124_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=False, mtp_weight_override=mtp_w), None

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


def make_wave124_jax_train_step(
    model_cfg: Wave124JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0
) -> Any:
    """Compile a donated-buffer `jax.jit` Wave 124 `B2` training step (`3` args <= 8)."""
    cap_k = int(k_capture)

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
        return _w124_train_step_core(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, step_scalars), model_cfg, opt_meta, cap_k
        )

    return _step


def retract_wave124_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Project all Wave 124 `real_unitary` EMA leaves (`stiefel_up_real`, `proj_k_real`, `ve_proj_real`) onto Stiefel."""
    flat = _flatten_params(params)
    changed = False
    suffixes = (".mlp.stiefel_up_real", ".compact_wy_real.proj_k_real", ".ve_proj_real")
    for k, v in list(flat.items()):
        if k.lower().endswith(suffixes):
            t_in = _leaf_to_torch_tensor(v)
            want_bf16 = t_in.dtype == torch.bfloat16
            arr = t_in.float().numpy()
            if arr.ndim == 2:
                q = _polar_retract_real_np(arr) if arr.shape[0] >= arr.shape[1] else _polar_retract_real_np(arr.T).T
                t_out = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
                flat[k] = _torch_tensor_to_leaf(t_out.to(torch.bfloat16) if want_bf16 else t_out)
                changed = True
    return _unflatten_params(flat) if changed else params


def save_wave124_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave124JaxModelConfig, path: Path | str, aux_state: dict[str, Any] | None = None
) -> Path:
    """Atomically save Wave 124 `B2` checkpoint as `.pt`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    p_ret = retract_wave124_real_stiefel_ema(params)
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(p_ret).items()}
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    b109 = cfg.base.base.base.base.base
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(b109.d_c)
    cfg_dict["num_heads"] = int(cfg.attn_complex_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"arch": "wave124_real_attn_b2_quantum_gpt", "cfg": cfg_dict, "state_dict": sd}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "WAVE124_DEFAULT_ATTN_COMPLEX_HEADS",
    "WAVE124_DEFAULT_ATTN_REAL_DIM",
    "WAVE124_DEFAULT_MLP_REAL_DIM",
    "WAVE124_REAL_WY_BETA_MAX",
    "WAVE124_REAL_WY_HEAD_DIM",
    "WAVE124_VALID_ATTN_KINDS",
    "WAVE124_VALID_WY_KINDS",
    "Wave124JaxModelConfig",
    "build_wave124_jax_train_state",
    "compute_wave124_analytical_flops_per_token",
    "init_wave124_aux_state",
    "init_wave124_jax_params",
    "make_wave124_jax_train_step",
    "partition_wave124_jax_params",
    "prepare_wave124_step_weights",
    "real_contractive_compact_wy_jax",
    "retract_wave124_real_stiefel_ema",
    "save_wave124_checkpoint_as_torch_pt",
    "wave124_forward_features_from_hoisted",
    "wave124_forward_loss_from_hoisted",
]
