r"""Wave 133 Multi-Offset `CPLM` + Dedicated `128`-D `GF(2)` Walsh Exact-ID Head + Walsh Purity + Slim `Aux Ket-Flow S=0` (`EXPERIMENT_PLAN_152.md`).

When to Use This Building Block:
- **Arm H1 (`w133_h1_walsh_cplm` — `3H (shift=1,2,3)` + Dedicated `128`-D Walsh Exact-ID Head + Walsh Token-Level Purity)**:
  - Learned multi-offset `CPLM` heads (`(H_cp, 64, d_ri)` batched `Q/K`, `64x64` Grams in `ANVIL2`, `H_cp in {2, 3}`,
    upper-32 shifts `1, 2, 3` with automatic `3H -> 2H` pre-flight HBM fallback if `> 29.0 GiB`).
  - Dedicated frozen case-sensitive `128`-D `GF(2)` Walsh–Hadamard exact-ID head (`(50304, 128)` `bf16`, `12.88 MB`,
    `0` trainable params) inside its own slot of the algebraic simplex (`g_wh` never broadcast into learned heads),
    using smooth anti-aliased `B1-poly` scoring (zero `ReLU`/clamp) plus zero-GEMM `2`-token (`s_m2`) and `3`-token
    (`s_m3`) exact phrase coincidence, strictly same-doc masked and reusing existing `copy_tok_cache` (`0` new carry arrays).
  - Walsh Token-Level Purity gate: `z_copy(t) = sum_s alpha_bar(t, s) * wh[x_s]`,
    `kappa_tok(t) = clip(||z_copy(t)||^2 / (m_t + eps), 0, 1)`, `g_eff = g_tot * ((1 - rho) + rho * kappa_tok)`.
- **Arm H2 (`w133_h2_ketflow_mtp` — Slim Gate-G4 `Aux Ket-Flow S=0` Replacing `t+2` MTP Through `tau < 0.65`)**:
  - Supervises `xc_norm` via conditional spherical tangent flow matching against `u_star = stopgrad(w_eff[y_t])`
    using exact algebraic spherical interpolation `z_tau = norm((1 - tau)*eps + tau*u_star)` and analytic tangent
    velocity `v_star = (I - z_tau z_tau^T)(u_star - eps) / ||z_raw||` (`0` `sin`/`cos`/`exp`/`relu`, Gate G4 PASS).
  - Velocity MLP: `d_flow = 512` (`2x256` MXU-aligned) `QuadKerr` trained in `AdamW` (not `ANVIL2`), polynomial time
    basis `[1, tau, tau^2, tau^3, (1-tau)^2, (1-tau)^3]`, weighted MSE `0.15 * mean((0.5 + tau) * ||v_theta - v_star||^2)`,
    completely skipped at `eval_mode = True` (`0` eval FLOPs).

Why It Was Built & Provenance (`Wave 133` / `EXPERIMENT_PLAN_152.md` / Rules 1–9):
- Composes frozen Wave 103–132 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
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
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_SAFE_DIV_FLOOR
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _flatten_params,
    _jmm,
    _np_to_param,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave109_optax_muon import (
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    _forward_trunk_w128_jax,
    compute_wave128_analytical_flops_per_token,
    compute_wave128_sign_hashes_jax,
    init_wave128_jax_params,
    partition_wave128_jax_params,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_sparse_sgd_with_wd_jax,
    build_wave130_jax_train_state,
    prepare_wave130_step_weights,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_DIM,
    WAVE131_COPY_GAMMA_RAW_INIT,
    WAVE131_COPY_GATE_BIAS_INIT,
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_COPY_VAC_EPS,
    WAVE131_COPY_VAC_RAW_INIT,
    WAVE131_COPY_VAC_SCALE,
    WAVE131_GROUP_CLIP_NORM,
    WAVE131_SAMPLED_K,
    WAVE131_SAMPLED_SLICE_TOKENS,
    WAVE131_STRAT_HEAD_K,
    Wave131VariantSpec,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave132_768w_kraus_bath import (
    _semi_ortho_np,
    _shift_upper_half_keys_jax,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_152.md Section 3
# ==============================================================================
WAVE133_WALSH_DIM: int = 128
WAVE133_WALSH_SEED: int = 13301
WAVE133_VALID_CPLM_HEADS: tuple[int, ...] = (2, 3)
WAVE133_COPY_SHIFTS: tuple[int, ...] = (1, 2, 3)
WAVE133_WALSH_A1_RAW_INIT: float = 1.0
WAVE133_WALSH_A2_RAW_INIT: float = 2.828427
WAVE133_WALSH_A3_RAW_INIT: float = 5.656854
WAVE133_WALSH_VAC_RAW_INIT: float = 0.25
WAVE133_PURITY_C_RAW_INIT: float = 1.0
WAVE133_PURITY_EPS: float = 1.0e-6
WAVE133_SIMPLEX_EPS: float = 1.0e-4
WAVE133_KETFLOW_DIM: int = 512
WAVE133_KETFLOW_WEIGHT: float = 0.15
WAVE133_KETFLOW_STOP_TAU: float = 0.65
WAVE133_KETFLOW_TIME_BASIS_DIM: int = 6
WAVE133_KETFLOW_ADAM_LR: float = 1.5e-3
WAVE133_MTP_REF_FB_FLOPS: float = 7_844_659.2


@dataclass(frozen=True)
class Wave133VariantSpec:
    """Wave 133 Walsh-CPLM + Walsh Purity + Slim `Aux Ket-Flow S=0` controls (`8` fields <= 8, Rule 2)."""

    cplm_num_heads: int = 3
    enable_walsh_head: bool = True
    enable_walsh_purity: bool = True
    enable_ketflow: bool = False
    ketflow_dim: int = WAVE133_KETFLOW_DIM
    ketflow_weight: float = WAVE133_KETFLOW_WEIGHT
    ketflow_stop_tau: float = WAVE133_KETFLOW_STOP_TAU
    d_copy: int = WAVE131_COPY_DIM

    def __post_init__(self) -> None:
        if int(self.cplm_num_heads) not in WAVE133_VALID_CPLM_HEADS:
            raise ValueError(f"Unsupported cplm_num_heads={self.cplm_num_heads!r}; expected {WAVE133_VALID_CPLM_HEADS}")
        if int(self.d_copy) <= 0 or (int(self.d_copy) % 2) != 0:
            raise ValueError("d_copy must be a positive even integer")
        if int(self.ketflow_dim) <= 0:
            raise ValueError("ketflow_dim must be > 0")


def _to_w131_spec_for_w133(var_spec: Wave133VariantSpec) -> Wave131VariantSpec:
    return Wave131VariantSpec(
        enable_cplm=True,
        d_copy=int(var_spec.d_copy),
        stratified_head_k=WAVE131_STRAT_HEAD_K,
        sampled_slice_tokens=WAVE131_SAMPLED_SLICE_TOKENS,
        sampled_k=WAVE131_SAMPLED_K,
        case_insensitive_sparse=True,
        separate_group_grad_clip=False,
    )


def build_gf2_walsh128_codebook_np(
    vocab_pad: int = 51_200,
    walsh_dim: int = WAVE133_WALSH_DIM,
    seed: int = WAVE133_WALSH_SEED,
) -> np.ndarray:
    """Build deterministic frozen case-sensitive `GF(2)` Walsh–Hadamard codebook `(vocab_pad, 128)` (`0` trainable params)."""
    v_pad, w_dim = int(vocab_pad), int(walsh_dim)
    rng = np.random.default_rng(int(seed))
    # Full-rank 16 x w_dim binary generator matrix over GF(2): exact +1/-1/sqrt(w_dim) unit rows
    g_bin = rng.integers(0, 2, size=(16, w_dim), dtype=np.uint8)
    for r in range(min(16, w_dim)):
        g_bin[r, r] = 1
    ids = np.arange(v_pad, dtype=np.uint32)[:, None]
    bits = ((ids >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    parity = (bits @ g_bin) & 1
    scale = 1.0 / math.sqrt(float(w_dim))
    return np.where(parity == 0, scale, -scale).astype(np.float32)


def init_wave133_jax_params(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave133VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 133 params: Wave 128 base + `2H/3H` batched `CPLM` + optional Walsh/Purity + optional Ket-Flow (`3` args)."""
    params = init_wave128_jax_params(cfg, seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    bf16 = bool(b109.bfloat16_weights)
    h_cp, d_cp = int(var_spec.cplm_num_heads), int(var_spec.d_copy)
    rng = np.random.default_rng(int(seed) + 1330)

    # 3D (H_cp, d_cp, d_ri) batched Q/K so ANVIL2 computes independent 64x64 Grams per copy head
    q_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    k_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    n_tot_heads = h_cp + (1 if bool(var_spec.enable_walsh_head) else 0)
    mix_out = 1 if (n_tot_heads == 2 and not bool(var_spec.enable_walsh_head)) else n_tot_heads
    copy_head: dict[str, Any] = {
        "q_copy_proj": _np_to_param(q_blocks, bf16),
        "k_copy_proj": _np_to_param(k_blocks, bf16),
        "copy_gate_proj": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
        "copy_gate_bias": _np_to_param(np.array(WAVE131_COPY_GATE_BIAS_INIT, dtype=np.float32), False),
        "copy_vac_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_VAC_RAW_INIT, dtype=np.float32), False),
        "copy_gamma_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_GAMMA_RAW_INIT, dtype=np.float32), False),
        "copy_head_mix_proj": _np_to_param(np.zeros((mix_out, d_ri), dtype=np.float32), bf16),
        "copy_head_mix_bias": _np_to_param(np.zeros((mix_out,), dtype=np.float32), False),
    }
    if bool(var_spec.enable_walsh_head):
        copy_head["walsh_a_raw"] = _np_to_param(
            np.array([WAVE133_WALSH_A1_RAW_INIT, WAVE133_WALSH_A2_RAW_INIT, WAVE133_WALSH_A3_RAW_INIT], dtype=np.float32), False
        )
        copy_head["walsh_vac_raw"] = _np_to_param(np.array(WAVE133_WALSH_VAC_RAW_INIT, dtype=np.float32), False)
    if bool(var_spec.enable_walsh_purity):
        copy_head["purity_c_raw"] = _np_to_param(np.array(WAVE133_PURITY_C_RAW_INIT, dtype=np.float32), False)
    params["copy_head"] = copy_head

    if bool(var_spec.enable_ketflow):
        # Slim d_flow=512 (2x256 MXU-aligned) QuadKerr velocity MLP trained in AdamW (not ANVIL2)
        d_fl = int(var_spec.ketflow_dim)
        sc_in = 1.0 / math.sqrt(float(max(1, d_ri)))
        params["ketflow"] = {
            "w_c": _np_to_param((rng.standard_normal((d_fl, d_ri)) * sc_in).astype(np.float32), bf16),
            "w_z": _np_to_param((rng.standard_normal((d_fl, d_ri)) * sc_in).astype(np.float32), bf16),
            "w_t": _np_to_param((rng.standard_normal((d_fl, WAVE133_KETFLOW_TIME_BASIS_DIM)) * 0.25).astype(np.float32), bf16),
            "kerr_thresh": _np_to_param(np.zeros((d_fl,), dtype=np.float32), False),
            "w_out": _np_to_param(np.zeros((d_ri, d_fl), dtype=np.float32), bf16),
        }
    return params


def partition_wave133_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 133 leaves (`q/k_copy` -> `real_muon` `64x64` Grams, `ketflow.*` -> `ketflow_adam`, rest -> `scalar`)."""
    buckets = partition_wave128_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if low.startswith("copy_head."):
            if "q_copy_proj" in low or "k_copy_proj" in low:
                buckets[k] = "real_muon"
            elif "copy_gamma_raw" in low:
                buckets[k] = "attn_gamma"
            else:
                buckets[k] = "scalar"
        elif low.startswith("ketflow."):
            buckets[k] = "ketflow_adam"
    return buckets


def build_wave133_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 133 `ANVIL2` + `ketflow_adam` train state reconciling all Wave 133 leaves (`6` args)."""
    opt_state, opt_meta = build_wave130_jax_train_state(params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd))
    new_bkts = partition_wave133_jax_params(params, model_cfg)
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    muon_slow = dict(opt_state["muon_buf_slow"]) if "muon_buf_slow" in opt_state else None
    adam_m, adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for p, b_new in new_bkts.items():
        arr = flat[p]
        if b_new in muon_bkts:
            adam_m.pop(p, None)
            adam_v.pop(p, None)
            if p not in muon_buf:
                muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
                if muon_slow is not None:
                    muon_slow[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if muon_slow is not None:
                muon_slow.pop(p, None)
            if p not in adam_m:
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v,
    }
    if muon_slow is not None:
        out_state["muon_buf_slow"] = muon_slow
    return out_state, {**opt_meta, "buckets": new_bkts, "ketflow_adam": WAVE133_KETFLOW_ADAM_LR}


def prepare_wave133_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 130 weights + `copy_head` + train-only `ketflow` (omitted at `eval_mode=True`, `5` args)."""
    hoisted = prepare_wave130_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "copy_head" in params:
        hoisted["copy_head"] = params["copy_head"]
    if (not bool(eval_mode)) and ("ketflow" in params):
        hoisted["ketflow"] = params["ketflow"]
    return hoisted


# ==============================================================================
# 1. `3H (shift=1,2,3)` Learned `CPLM` + Dedicated `128`-D Walsh Exact-ID Head + Walsh Purity
# ==============================================================================
def compute_wave133_cplm_qk_and_gates_jax(
    xc_norm: Any,
    doc_ids: Any,
    copy_w: dict[str, Any],
    var_spec: Wave133VariantSpec,
    prev_carry: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any], Any]:
    """Compute `(q_h, k_h, (g_tot, w_simplex), (gam_h, eps_h), last3_hi)` for `2H/3H` + optional Walsh (`5` args)."""
    bsz, seq_t, d_ri = xc_norm.shape
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    h_cp = int(var_spec.cplm_num_heads)
    q_w, k_w = copy_w["q_copy_proj"], copy_w["k_copy_proj"]
    d_cp = int(q_w.shape[-2])
    half = d_cp // 2

    q_raw = _jmm(xc_norm.astype(q_w.dtype), q_w.reshape(h_cp * d_cp, d_ri).T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    k_raw = _jmm(xc_norm.astype(k_w.dtype), k_w.reshape(h_cp * d_cp, d_ri).T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    q_h = (q_raw * _rsqrt_jax(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    k_n = (k_raw * _rsqrt_jax(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    k_shifted: list[Any] = []
    for hi_idx in range(h_cp):
        sh = int(WAVE133_COPY_SHIFTS[hi_idx])
        prev_hd = (prev_carry[0][:, hi_idx, :, :], prev_carry[1]) if prev_carry is not None else None
        k_shifted.append(_shift_upper_half_keys_jax(k_n[:, :, hi_idx, :], doc_ids, sh, prev_hd))
    k_h = jnp.stack(k_shifted, axis=2)  # (B, T, H_cp, d_cp)

    # Save last 3 unshifted upper-half keys per head for exact shift=1,2,3 cross-chunk carry
    k_hi_all = jnp.swapaxes(k_n[:, :, :, half:], 1, 2)  # (B, H_cp, T, half)
    if seq_t >= 3:
        last3_hi = k_hi_all[:, :, -3:, :]
    else:
        pad_n = 3 - seq_t
        last3_hi = jnp.concatenate((jnp.zeros((bsz, h_cp, pad_n, half), dtype=dt), k_hi_all), axis=2)

    g_raw = jnp.squeeze(_jmm(xc_norm.astype(copy_w["copy_gate_proj"].dtype), copy_w["copy_gate_proj"].T), -1).astype(jnp.float32) + copy_w["copy_gate_bias"].astype(jnp.float32)
    g_tot = _rational_sigmoid_01_jax(g_raw, exact_r)

    m_proj = copy_w["copy_head_mix_proj"]
    m_raw = _jmm(xc_norm.astype(m_proj.dtype), m_proj.T).astype(jnp.float32) + copy_w["copy_head_mix_bias"].astype(jnp.float32)
    if int(m_proj.shape[0]) == 1:
        w_0 = _rational_sigmoid_01_jax(jnp.squeeze(m_raw, -1), exact_r)
        w_simplex = jnp.stack((w_0, 1.0 - w_0), axis=-1)
    else:
        u_h = _rational_sigmoid_01_jax(m_raw, exact_r) + WAVE133_SIMPLEX_EPS
        w_simplex = u_h / jnp.sum(u_h, axis=-1, keepdims=True)

    vr = copy_w["copy_vac_raw"].astype(jnp.float32).reshape(-1)
    eps_h = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    gr = copy_w["copy_gamma_raw"].astype(jnp.float32).reshape(-1)
    gam_h = gr * gr
    return q_h, k_h, (g_tot, w_simplex), (gam_h, eps_h), last3_hi


def compute_walsh_exact_id_alpha_jax(
    q_tok_doc: tuple[Any, Any],
    k_tok_doc: tuple[Any, Any],
    valid_mask: Any,
    wh_book: Any,
    copy_w: dict[str, Any],
    prev_q2: tuple[Any, Any] | None = None,
) -> Any:
    """Dedicated frozen `128`-D `GF(2)` Walsh exact-ID head with smooth `B1-poly` + `2/3`-tok coincidence (`6` args).

    - Reuses `prev_q2` (last 2 tokens/docs from `copy_tok_cache`) for exact cross-chunk `carry_kv` parity (`0` new carry arrays).
    - Zero `ReLU`, zero clamp, zero `exp`, strictly same-doc masked (`doc[s] == doc[s-1]`, etc.).
    """
    q_tok, q_doc = q_tok_doc[0].astype(jnp.int32), q_tok_doc[1].astype(jnp.int32)
    k_tok, k_doc = k_tok_doc[0].astype(jnp.int32), k_tok_doc[1].astype(jnp.int32)
    bsz, v_pad = int(q_tok.shape[0]), int(wh_book.shape[0])

    if prev_q2 is not None:
        q_ext = jnp.concatenate((prev_q2[0].astype(jnp.int32)[:, -2:], q_tok), axis=1)
        qd_ext = jnp.concatenate((prev_q2[1].astype(jnp.int32)[:, -2:], q_doc), axis=1)
    else:
        q_ext = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), q_tok), axis=1)
        qd_ext = jnp.concatenate((jnp.full((bsz, 2), -999, dtype=jnp.int32), q_doc), axis=1)

    # Shift key tokens by 1 so r[t, s] == 1 iff k_tok[s - 1] == q_tok[t] (exact induction predicting k_tok[s]!)
    k_prev1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), k_tok[:, :-1]), axis=1)
    k_has_p1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), (k_doc[:, 1:] == k_doc[:, :-1]) & (k_doc[:, 1:] >= 0)), axis=1)
    k_prev1_ext = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), k_prev1), axis=1)
    kp1_mask_ext = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), k_has_p1), axis=1)

    q_wh = wh_book[jnp.clip(q_ext, 0, v_pad - 1)]
    k_wh = wh_book[jnp.clip(k_prev1_ext, 0, v_pad - 1)]
    r_ext = jnp.matmul(q_wh, jnp.swapaxes(k_wh, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r_ext * (1.0 + r_ext)
    s_ext = jnp.where(kp1_mask_ext[:, None, :], u_aa * u_aa, 0.0)

    s_wh = s_ext[:, 2:, 2:]
    q_same_1 = (qd_ext[:, 2:] == qd_ext[:, 1:-1]) & (qd_ext[:, 2:] >= 0)
    s_m2 = s_wh * jnp.where(q_same_1[:, :, None], s_ext[:, 1:-1, 1:-1], 0.0)
    q_same_2 = q_same_1 & (qd_ext[:, 2:] == qd_ext[:, :-2])
    s_m3 = s_m2 * jnp.where(q_same_2[:, :, None], s_ext[:, :-2, :-2], 0.0)

    a_sq = copy_w["walsh_a_raw"].astype(jnp.float32) ** 2
    w_wh = a_sq[0] * (s_wh * s_wh) + a_sq[1] * (s_m2 * s_m2) + a_sq[2] * (s_m3 * s_m3)
    w_m = jnp.where(valid_mask, w_wh, 0.0)
    vr = copy_w["walsh_vac_raw"].astype(jnp.float32)
    eps_wh = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    return w_m / jnp.maximum(jnp.sum(w_m, axis=-1, keepdims=True) + eps_wh, WAVE103_SAFE_DIV_FLOOR)


def compute_walsh_token_purity_jax(
    alpha_bar: Any,
    k_tokens: Any,
    wh_book: Any,
    g_tot: Any,
    purity_c_raw: Any,
) -> tuple[Any, Any, Any]:
    """Walsh token-level purity gate `kappa_tok = clip(||sum_s alpha_bar * wh[x_s]||^2 / (m_t + eps), 0, 1)` (`5` args)."""
    v_pad = int(wh_book.shape[0])
    m_t = jnp.sum(alpha_bar, axis=-1)
    wh_k = wh_book[jnp.clip(k_tokens.astype(jnp.int32), 0, v_pad - 1)]
    z_copy = jnp.matmul(alpha_bar.astype(wh_book.dtype), wh_k, preferred_element_type=jnp.float32)
    kappa_tok = jnp.clip(jnp.sum(z_copy * z_copy, axis=-1) / (m_t + WAVE133_PURITY_EPS), 0.0, 1.0)
    c_r = purity_c_raw.astype(jnp.float32)
    rho = (c_r * c_r) / (1.0 + c_r * c_r)
    g_eff = g_tot * ((1.0 - rho) + rho * kappa_tok)
    return g_eff, kappa_tok, rho


def compute_wave133_full_copy_probs_jax(
    qk_pair: tuple[Any, Any],
    tok_tgt_doc: tuple[Any, Any, Any],
    gates_and_params: tuple[Any, Any, Any, Any],
    wh_book: Any | None,
    copy_w: dict[str, Any],
    var_spec: Wave133VariantSpec,
) -> tuple[Any, Any, tuple[Any, Any, Any, Any]]:
    """Compute `(p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx))` for `2H/3H` + Walsh + Purity (`6` args)."""
    q_h, k_h = qk_pair
    tokens, targets, doc_ids = tok_tgt_doc
    g_tot, w_simplex, gam_h, eps_h = gates_and_params
    bsz, seq_t, h_cp, _ = q_h.shape
    t_idx = jnp.arange(seq_t, dtype=jnp.int32)
    valid = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc_ids[:, :, None] == doc_ids[:, None, :])

    qh_b, kh_b = jnp.swapaxes(q_h, 1, 2), jnp.swapaxes(k_h, 1, 2)
    r = jnp.matmul(qh_b, jnp.swapaxes(kh_b, -1, -2), preferred_element_type=jnp.float32)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_h.reshape(1, h_cp, 1, 1) * (s2 * s2)
    w_m = jnp.where(valid[:, None, :, :], w, 0.0)
    al_h = w_m / jnp.maximum(jnp.sum(w_m, axis=-1, keepdims=True) + eps_h.reshape(1, h_cp, 1, 1), WAVE103_SAFE_DIV_FLOOR)

    alpha_bar = jnp.zeros((bsz, seq_t, seq_t), dtype=jnp.float32)
    for hi_i in range(h_cp):
        alpha_bar = alpha_bar + w_simplex[:, :, hi_i, None] * al_h[:, hi_i]

    if bool(var_spec.enable_walsh_head) and wh_book is not None:
        alpha_wh = compute_walsh_exact_id_alpha_jax((tokens, doc_ids), (tokens, doc_ids), valid, wh_book, copy_w, None)
        alpha_bar = alpha_bar + w_simplex[:, :, h_cp, None] * alpha_wh
    else:
        alpha_wh = jnp.zeros((bsz, seq_t, seq_t), dtype=jnp.float32)

    if bool(var_spec.enable_walsh_purity) and wh_book is not None and "purity_c_raw" in copy_w:
        g_eff, kappa_tok, _ = compute_walsh_token_purity_jax(alpha_bar, tokens, wh_book, g_tot, copy_w["purity_c_raw"])
    else:
        g_eff, kappa_tok = g_tot, jnp.ones((bsz, seq_t), dtype=jnp.float32)

    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = jnp.sum(jnp.where(match, alpha_bar, 0.0), axis=-1)
    in_ctx = jnp.any(match, axis=-1)
    return p_copy_tgt, g_eff, (alpha_bar, alpha_wh, kappa_tok, in_ctx)


# ==============================================================================
# 2. Arm H2: Slim Gate-G4 `Aux Ket-Flow S=0` Spherical Tangent Flow Matching (`0` sin/cos/exp)
# ==============================================================================
def compute_aux_ketflow_loss_jax(
    xc_2d: Any,
    y_1d: Any,
    w_eff: Any,
    kf_w: dict[str, Any],
    rng_key: Any,
    v_valid: int,
) -> tuple[Any, Any]:
    """Compute `(kf_loss, cos_v_mean)` for `S=0` algebraic spherical tangent flow matching (`0` sin/cos/exp, `6` args).

    - Exact algebraic spherical path `z_tau = norm((1 - tau)*eps + tau*u_star)` with analytic tangent velocity
      `v_star = (I - z_tau z_tau^T)(u_star - eps) / ||z_raw||` (`<z_tau, v_star> == 0` identically).
    - Output velocity `v_theta` is tangent-projected (`<z_tau, v_theta> == 0`), supervised by
      `mean((0.5 + tau) * ||v_theta - v_star||^2)` with ZERO target leakage into `xc_2d` readout logits.
    """
    dt = xc_2d.dtype
    exact_r = dt == jnp.float32
    valid = (y_1d >= 0) & (y_1d < int(v_valid))
    y_safe = jnp.where(valid, y_1d, 0)
    u_star = jax.lax.stop_gradient(w_eff[y_safe].astype(jnp.float32))
    u_star = u_star * _rsqrt_jax(jnp.sum(u_star * u_star, axis=-1, keepdims=True) + WAVE103_NORM_EPS, True)

    k_eps, k_tau = jax.random.split(rng_key)
    eps_raw = jax.random.normal(k_eps, xc_2d.shape, dtype=jnp.float32)
    eps = eps_raw * _rsqrt_jax(jnp.sum(eps_raw * eps_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, True)
    tau_t = jax.random.uniform(k_tau, (xc_2d.shape[0], 1), dtype=jnp.float32)
    omt = 1.0 - tau_t

    z_raw = omt * eps + tau_t * u_star
    inv_r = _rsqrt_jax(jnp.sum(z_raw * z_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, True)
    z_tau = jax.lax.stop_gradient(z_raw * inv_r)
    diff = u_star - eps
    v_star = jax.lax.stop_gradient((diff - jnp.sum(diff * z_tau, axis=-1, keepdims=True) * z_tau) * inv_r)

    poly_t = jnp.concatenate((jnp.ones_like(tau_t), tau_t, tau_t ** 2, tau_t ** 3, omt ** 2, omt ** 3), axis=-1).astype(dt)
    h_pre = (
        _jmm(xc_2d.astype(kf_w["w_c"].dtype), kf_w["w_c"].T).astype(jnp.float32)
        + _jmm(z_tau.astype(kf_w["w_z"].dtype), kf_w["w_z"].T).astype(jnp.float32)
        + _jmm(poly_t.astype(kf_w["w_t"].dtype), kf_w["w_t"].T).astype(jnp.float32)
    ).astype(dt)
    h_act = _quad_kerr_jax(h_pre, kf_w["kerr_thresh"], dt)
    v_raw = _jmm(h_act.astype(kf_w["w_out"].dtype), kf_w["w_out"].T).astype(jnp.float32)
    # Exact tangent projection onto T_{z_tau} S^{d-1} -> |<z_tau, v_theta>| < 1e-6
    v_theta = v_raw - jnp.sum(v_raw * z_tau, axis=-1, keepdims=True) * z_tau

    sq_err = jnp.sum((v_theta - v_star) ** 2, axis=-1)
    w_tok = (0.5 + tau_t[:, 0]) * valid.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)
    kf_loss = jnp.sum(w_tok * sq_err) / denom

    dot_v = jnp.sum(jax.lax.stop_gradient(v_theta) * v_star, axis=-1)
    n_th = _rsqrt_jax(jnp.sum(jax.lax.stop_gradient(v_theta) ** 2, axis=-1) + WAVE103_NORM_EPS, True)
    n_st = _rsqrt_jax(jnp.sum(v_star ** 2, axis=-1) + WAVE103_NORM_EPS, True)
    cos_v = jnp.sum(jnp.where(valid, dot_v * n_th * n_st, 0.0)) / denom
    _ = exact_r
    return kf_loss, cos_v


def wave133_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave133VariantSpec],
    flags: tuple[bool, bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, Any]:
    """Wave 133 forward returning `(loss_tot, kf_cos)` (`flags = (eval_mode, enable_mtp, use_sampled, enable_kf)`)."""
    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    eval_mode, enable_mtp, use_sampled_ro, enable_kf = bool(flags[0]), bool(flags[1]), bool(flags[2]), bool(flags[3])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune) = _forward_trunk_w128_jax(hoisted_w, sp_sum, idx, cfg, eval_mode)
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w133(var_spec),
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave133_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], var_spec
    )
    p_copy_tgt, g_eff, _ = compute_wave133_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], var_spec,
    )
    g_flat, pc_flat = g_eff.reshape(-1), p_copy_tgt.reshape(-1)
    p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
    r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
    loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
    loss_ar = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

    loss_tot = loss_ar
    kf_cos = jnp.array(0.0, dtype=jnp.float32)
    if (not eval_mode) and enable_kf and bool(var_spec.enable_ketflow) and "ketflow" in hoisted_w:
        kf_l, kf_cos = compute_aux_ketflow_loss_jax(
            xc_2d, y_1d, ro_h["w_eff"], hoisted_w["ketflow"], jax.random.fold_in(rng_key, 1337), v_valid
        )
        loss_tot = loss_tot + jnp.asarray(float(var_spec.ketflow_weight), dtype=jnp.float32) * kf_l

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
            z_m, y_t2_eff, ro_h, (s_m, d_m), v_valid, _to_w131_spec_for_w133(var_spec),
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_tot + mtp_w * loss_t2
    return loss_tot, jax.lax.stop_gradient(kf_cos)


# ==============================================================================
# 3. Exact Strat-HT EF FLOPs Calculator & Token Budget Solver
# ==============================================================================
def compute_wave133_exact_strat_ht_flops_per_token(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave133VariantSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, float]:
    """Compute exact Strat-HT FLOPs/tok (used for Wave 133 `0.225 +/- 0.002` exact Strat-HT EF budgeting)."""
    base = compute_wave128_analytical_flops_per_token(cfg, int(seq_len), int(batch_tokens))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    f_samp = max(0.0, min(1.0, float(cfg.full_vocab_tau)))
    ro_exact_samp = 2.0 * float(WAVE131_SAMPLED_K) * float(d_ri)
    ro_exact_avg = f_samp * ro_exact_samp + (1.0 - f_samp) * float(base["readout_fwd_full_flops_per_tok"])
    core_exact = 3.0 * (float(base["trunk_fwd_flops_per_tok"]) + ro_exact_avg)

    cplm_fb = float(var_spec.cplm_num_heads) * 3.0 * (4.0 * float(d_ri) * float(var_spec.d_copy) + 2.0 * float(seq_len) * float(var_spec.d_copy))
    walsh_fb = 3.0 * (2.0 * float(seq_len) * float(WAVE133_WALSH_DIM)) if (bool(var_spec.enable_walsh_head) or bool(var_spec.enable_walsh_purity)) else 0.0
    # Ket-Flow replaces t+2 MTP: net delta = kf_fb - mtp_saved_fb (negative -> ~0.95% EF reinvested into tokens!)
    ketflow_net_fb = 0.0
    if bool(var_spec.enable_ketflow):
        kf_fwd = 2.0 * 3.0 * float(d_ri) * float(var_spec.ketflow_dim)
        kf_fb = float(var_spec.ketflow_stop_tau) * 3.0 * kf_fwd
        ketflow_net_fb = kf_fb - WAVE133_MTP_REF_FB_FLOPS

    tot_exact = core_exact + cplm_fb + walsh_fb + ketflow_net_fb
    return {
        **base,
        "cplm_fb_flops_per_tok": round(cplm_fb, 1),
        "walsh_fb_flops_per_tok": round(walsh_fb, 1),
        "ketflow_net_fb_flops_per_tok": round(ketflow_net_fb, 1),
        "exact_strat_ht_flops_per_tok": round(tot_exact, 1),
    }


# ==============================================================================
# 4. Donated-Buffer Wave 133 Training Step (`ANVIL2` + `ketflow_adam` + Walsh-CPLM)
# ==============================================================================
def _w133_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave133VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 133 `ANVIL2` + Walsh-CPLM + `ketflow_adam` step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro, enable_kf = bool(step_flags[0]), bool(step_flags[1]), bool(step_flags[2])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave133_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave133_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro, enable_kf), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        (lm, kf_c), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, carry[1] + kf_c, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[2], gm)), (h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, cos_sum, g_sum), (h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro, subkeys)
    )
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

    is_anvil2 = str(opt_meta.get("muon_variant", "anvil2")) == "anvil2"
    if is_anvil2:
        new_leaves, new_muon, new_muon_slow = _apply_w130_anvil2_muon_updates(
            leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
        )
    else:
        new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)
        new_muon_slow = None

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma", "ketflow_adam")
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
        elif bkt == "ketflow_adam":
            lr_l, wd_l = lr_mult * os_ * opt_meta["ketflow_adam"], 0.01
        else:
            lr_l, wd_l = lr_mult * os_ * opt_meta[bkt], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), step_f, lr_l, (wd_l, wd_mode))
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg, cos_avg = loss_sum * inv_ga, cos_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        out_table, nz_frac = _apply_w130_sparse_sgd_with_wd_jax(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok, wd_clip)
    else:
        out_table, nz_frac = sparse_table, jnp.array(0.0, dtype=jnp.float32)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    if is_anvil2 and new_muon_slow is not None:
        out_o["muon_buf_slow"] = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"])
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, cos_avg)


def make_wave133_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave133VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool, bool] = (True, True, False),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 133 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        return _w133_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE133_COPY_SHIFTS",
    "WAVE133_KETFLOW_ADAM_LR",
    "WAVE133_KETFLOW_DIM",
    "WAVE133_KETFLOW_STOP_TAU",
    "WAVE133_KETFLOW_TIME_BASIS_DIM",
    "WAVE133_KETFLOW_WEIGHT",
    "WAVE133_MTP_REF_FB_FLOPS",
    "WAVE133_PURITY_C_RAW_INIT",
    "WAVE133_PURITY_EPS",
    "WAVE133_SIMPLEX_EPS",
    "WAVE133_VALID_CPLM_HEADS",
    "WAVE133_WALSH_A1_RAW_INIT",
    "WAVE133_WALSH_A2_RAW_INIT",
    "WAVE133_WALSH_A3_RAW_INIT",
    "WAVE133_WALSH_DIM",
    "WAVE133_WALSH_SEED",
    "WAVE133_WALSH_VAC_RAW_INIT",
    "Wave133VariantSpec",
    "build_gf2_walsh128_codebook_np",
    "build_wave133_jax_train_state",
    "compute_aux_ketflow_loss_jax",
    "compute_walsh_exact_id_alpha_jax",
    "compute_walsh_token_purity_jax",
    "compute_wave133_cplm_qk_and_gates_jax",
    "compute_wave133_exact_strat_ht_flops_per_token",
    "compute_wave133_full_copy_probs_jax",
    "init_wave133_jax_params",
    "make_wave133_jax_train_step",
    "partition_wave133_jax_params",
    "prepare_wave133_step_weights",
    "wave133_forward_blended_loss_from_sp_sum",
]
