r"""Wave 132 Iso-`0.225 EF` `10L x 768` Trunk, `1/2`-Head Multi-Offset `CPLM`, & Two-Beam Stiefel Kraus Diffuse Readout Bath (`EXPERIMENT_PLAN_151.md`).

When to Use This Building Block:
- **Arm G1 (`w132_g1_768w_iso_ef` — Iso-`0.225 EF` Width→Tokens + `+33%` Sparse Rows + `tau_full = 0.85`)**:
  - Composes a `10L x d_real = 768` (`d_c = 384`, `n_heads = 6`, `768 = 3x256` exact `v6e` MXU multiple) `No-WY`
    `B1-poly` (`H = 4 x 128r`, `BQ=256, BK=512`) + `2304r` (`9x256`) `qt3_all_int8` real Stiefel MLP + `ANVIL2` +
    case-canonicalized (`10,795` GPT-2 BPE tokens) **`13.3M x 768` (`20.43 GB` BF16)** sign-trick sparse table,
    holding Stratified-HT (`K = 4,096`, `top-1,024` Zipf head) until `tau = 0.85` to reinvest `-37.8%` compute/tok
    into `524M` tokens (`+58.8%` tokens, `+33%` sparse rows) at identical `0.224-0.225 EF`.
- **Single-Flag `cplm_num_heads in {1, 2}` (`SR-3b` Multi-Offset Copy Pointer)**:
  - `cplm_num_heads = 1`: Bit-for-bit Wave 131 `SR-2a` (`1`-token shifted upper-half induction key `h_{s-1} -> x_s`).
  - `cplm_num_heads = 2`: Adds Head 1 with a `2`-token shifted upper-half key (`h_{s-2} -> x_s`, strictly `<BOS>`
    same-doc isolated), blended via a zero-`exp` algebraic simplex `(g_tot, w_mix)` with exact log-space
    responsibility autograd and zero extra eval scatter cost.
- **Arm G2 (`w132_g2_kraus_bath` — Two-Beam Stiefel Kraus Diffuse Readout Bath)**:
  - Low-rank (`r in {64, 128}`) non-normalized Stiefel Kraus operators `U_diff, V_diff in St(768, r)` (`real_unitary`
    Riemannian `ANVIL2` + `NS-2` polar retraction; **no L2 normalization inside `R^r`** to avoid `1/r` collision
    floors; per-side variance scale `(768 / r)^(1/4)` so `E[c_diff^2] == 1/768` identically).
  - Evaluates a gentler `p = 4` algebraic Born intensity (`u_2+^4`) via a single-pass Rule-9 custom VJP (`0` `exp`),
    combined with the sharp `p = 8` beam in trace-normalized Gate-G4 Born probability space via a purity-routed
    mixing weight `lambda_diff(t) in [0.05, 0.40]` driven by `||vac_amp||^2 / (1 + ||vac_amp||^2)` so AdamW cannot
    collapse `lambda_diff -> 0` under denominator expectation drift.

Why It Was Built & Provenance (`Wave 132` / `EXPERIMENT_PLAN_151.md` / Rules 1–9):
- Composes frozen Wave 103–131 primitives cleanly (`0` edits to legacy files, `0` forbidden ops, Gate G4 PASS).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np
import torch

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_SAFE_DIV_FLOOR,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_TWO_PI,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _np_to_param,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import _polar_retract_real_np
from qdlblocks_jax.wave109_optax_muon import (
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave126_fast_sparse_model import retract_wave126_real_stiefel_ema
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
    build_stratified_ht_candidates_jax,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from qdlblocks_jax.wave131_cplm_and_stratified_ht import _w131_full_scan_per_tok_vjp, _w131_s2_per_tok_vjp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    _w131_full_scan_per_tok_vjp = None  # type: ignore[assignment]
    _w131_s2_per_tok_vjp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_151.md Section 3
# ==============================================================================
WAVE132_DEFAULT_D_C: int = 384
WAVE132_DEFAULT_N_HEADS: int = 6
WAVE132_DEFAULT_MLP_REAL_DIM: int = 2304
WAVE132_DEFAULT_SPARSE_ROWS: int = 13_300_000
WAVE132_DEFAULT_FULL_VOCAB_TAU: float = 0.85
WAVE132_VALID_CPLM_HEADS: tuple[int, ...] = (1, 2)
WAVE132_COPY_HEAD2_SHIFT: int = 2
WAVE132_COPY_HEAD_MIX_BIAS_INIT: float = 0.0
WAVE132_DEFAULT_KRAUS_RANK: int = 64
WAVE132_VALID_KRAUS_RANKS: tuple[int, ...] = (32, 64, 128)
WAVE132_KRAUS_LAMBDA_MIN: float = 0.05
WAVE132_KRAUS_LAMBDA_MAX: float = 0.40
WAVE132_KRAUS_GATE_BIAS_INIT: float = -1.0
WAVE132_KRAUS_PURITY_ALPHA_INIT: float = 0.50
WAVE132_KRAUS_BETA_MIN: float = 2.0
WAVE132_KRAUS_BETA_MAX: float = 32.0
WAVE132_KRAUS_BETA_RAW_INIT: float = 0.0
WAVE132_KRAUS_QUARTIC_SCALE: float = 0.25
WAVE132_KRAUS_UP_SWITCH: float = 1.0e3


@dataclass(frozen=True)
class Wave132VariantSpec:
    """Wave 132 `2`-head multi-offset `CPLM` (`shift=1,2`) + optional Kraus bath + Stratified-HT controls (`8` fields)."""

    cplm_num_heads: int = 2
    d_copy: int = WAVE131_COPY_DIM
    enable_kraus_bath: bool = False
    kraus_rank: int = WAVE132_DEFAULT_KRAUS_RANK
    kraus_lambda_min: float = WAVE132_KRAUS_LAMBDA_MIN
    kraus_lambda_max: float = WAVE132_KRAUS_LAMBDA_MAX
    case_insensitive_sparse: bool = True
    separate_group_grad_clip: bool = False

    def __post_init__(self) -> None:
        if int(self.cplm_num_heads) not in WAVE132_VALID_CPLM_HEADS:
            raise ValueError(f"Unsupported cplm_num_heads={self.cplm_num_heads!r}; expected {WAVE132_VALID_CPLM_HEADS}")
        if int(self.d_copy) <= 0 or (int(self.d_copy) % 2) != 0:
            raise ValueError("d_copy must be a positive even integer")
        if int(self.kraus_rank) not in WAVE132_VALID_KRAUS_RANKS:
            raise ValueError(f"Unsupported kraus_rank={self.kraus_rank!r}; expected {WAVE132_VALID_KRAUS_RANKS}")
        if not (0.0 < float(self.kraus_lambda_min) < float(self.kraus_lambda_max) < 1.0):
            raise ValueError("Require 0 < kraus_lambda_min < kraus_lambda_max < 1")


def _to_w131_variant_spec(v: Wave132VariantSpec) -> Wave131VariantSpec:
    """Project `Wave132VariantSpec` onto a compatible `Wave131VariantSpec` for shared Stratified-HT helpers."""
    return Wave131VariantSpec(
        enable_cplm=True,
        d_copy=int(v.d_copy),
        stratified_head_k=WAVE131_STRAT_HEAD_K,
        sampled_slice_tokens=WAVE131_SAMPLED_SLICE_TOKENS,
        sampled_k=WAVE131_SAMPLED_K,
        case_insensitive_sparse=bool(v.case_insensitive_sparse),
        separate_group_grad_clip=bool(v.separate_group_grad_clip),
    )


def _semi_ortho_np(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a semi-orthogonal real matrix via SVD (`Q^T Q = I` when `rows >= cols`, `Q Q^T = I` otherwise)."""
    a = rng.standard_normal((int(rows), int(cols))).astype(np.float32)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    return (u @ vt).astype(np.float32)


def init_wave132_jax_params(
    cfg: Wave128JaxModelConfig,
    variant_spec: Wave132VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 132 params: Wave 128 base + `1/2`-head `CPLM` + optional Stiefel Kraus diffuse bath (`3` args)."""
    params = init_wave128_jax_params(cfg, seed=int(seed))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    bf16 = bool(b109.bfloat16_weights)
    h_cp = int(variant_spec.cplm_num_heads)
    d_cp = int(variant_spec.d_copy)
    rng = np.random.default_rng(int(seed) + 1320)

    # Multi-offset CPLM: 3D (H_cp, d_cp, d_ri) so ANVIL2 forms independent 64x64 Grams per copy head!
    q_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    k_blocks = np.stack([_semi_ortho_np(d_cp, d_ri, rng) for _ in range(h_cp)], axis=0)
    copy_head: dict[str, Any] = {
        "q_copy_proj": _np_to_param(q_blocks, bf16),
        "k_copy_proj": _np_to_param(k_blocks, bf16),
        "copy_gate_proj": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
        "copy_gate_bias": _np_to_param(np.array(WAVE131_COPY_GATE_BIAS_INIT, dtype=np.float32), False),
        "copy_vac_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_VAC_RAW_INIT, dtype=np.float32), False),
        "copy_gamma_raw": _np_to_param(np.full((h_cp,), WAVE131_COPY_GAMMA_RAW_INIT, dtype=np.float32), False),
    }
    if h_cp == 2:
        copy_head["copy_head_mix_proj"] = _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)
        copy_head["copy_head_mix_bias"] = _np_to_param(np.array(WAVE132_COPY_HEAD_MIX_BIAS_INIT, dtype=np.float32), False)
    params["copy_head"] = copy_head

    if bool(variant_spec.enable_kraus_bath):
        r_k = int(variant_spec.kraus_rank)
        if r_k > d_ri:
            raise ValueError(f"kraus_rank={r_k} must be <= d_ri={d_ri}")
        # Warm-start U_diff = V_diff = Q0 in St(d_ri, r_k) as two independent trainable Stiefel leaves
        # so E[c_diff^2] == 1/d_ri identically AND step-1 gradients are semantically correlated.
        q0 = _semi_ortho_np(d_ri, r_k, rng)
        ro = dict(params["readout"])
        ro["u_diff"] = _np_to_param(q0.copy(), bf16)
        ro["v_diff"] = _np_to_param(q0.copy(), bf16)
        ro["diff_gate_proj"] = _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)
        ro["diff_gate_bias"] = _np_to_param(np.array(WAVE132_KRAUS_GATE_BIAS_INIT, dtype=np.float32), False)
        ro["diff_purity_alpha"] = _np_to_param(np.array(WAVE132_KRAUS_PURITY_ALPHA_INIT, dtype=np.float32), False)
        ro["diff_beta_raw"] = _np_to_param(np.array(WAVE132_KRAUS_BETA_RAW_INIT, dtype=np.float32), False)
        ro["diff_lo_bias"] = _np_to_param(np.array(0.0, dtype=np.float32), False)
        params["readout"] = ro
    return params


def partition_wave132_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 132 leaves (`u_diff`/`v_diff` -> `real_unitary` Stiefel, `q/k_copy` -> `real_muon`, gates -> `scalar`)."""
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
        elif low in ("readout.u_diff", "readout.v_diff"):
            buckets[k] = "real_unitary"
        elif low.startswith("readout.diff_"):
            buckets[k] = "scalar"
    return buckets


def build_wave132_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 132 `ANVIL2` train state reconciling `copy_head` + `u_diff`/`v_diff` Stiefel buffers (`6` args)."""
    opt_state, opt_meta = build_wave130_jax_train_state(params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd))
    new_bkts = partition_wave132_jax_params(params, model_cfg)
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
                z = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
                muon_buf[p] = z
                if muon_slow is not None:
                    muon_slow[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if muon_slow is not None:
                muon_slow.pop(p, None)
            if p not in adam_m:
                z = jnp.zeros_like(arr, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_m[p], adam_v[p] = z, z
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v,
    }
    if muon_slow is not None:
        out_state["muon_buf_slow"] = muon_slow
    return out_state, {**opt_meta, "buckets": new_bkts}


def retract_wave132_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Retract all Wave 126 `real_unitary` leaves plus Wave 132 `readout.u_diff` and `readout.v_diff` onto `St(d, r)`."""
    p_ret = retract_wave126_real_stiefel_ema(params)
    flat = _flatten_params(p_ret)
    changed = False
    for k in ("readout.u_diff", "readout.v_diff"):
        if k in flat:
            t_in = _leaf_to_torch_tensor(flat[k])
            want_bf16 = t_in.dtype == torch.bfloat16
            arr = t_in.float().numpy()
            if arr.ndim == 2:
                q = _polar_retract_real_np(arr) if arr.shape[0] >= arr.shape[1] else _polar_retract_real_np(arr.T).T
                t_out = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
                flat[k] = _torch_tensor_to_leaf(t_out.to(torch.bfloat16) if want_bf16 else t_out)
                changed = True
    return _unflatten_params(flat) if changed else p_ret


def prepare_wave132_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 130 weights + `copy_head` + Kraus diffuse bath (`u_diff`, `v_diff`, `beta_diff`, `a_full`) (`5` args)."""
    hoisted = prepare_wave130_step_weights(params, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    if "copy_head" in params:
        hoisted["copy_head"] = params["copy_head"]
    ro_p = params["readout"]
    if "u_diff" in ro_p and "v_diff" in ro_p:
        ro_h = dict(hoisted["readout"])
        w_eff = ro_h["w_eff"]
        dt = w_eff.dtype
        exact_r = dt == jnp.float32
        u_d = ro_p["u_diff"].astype(dt)
        v_d = ro_p["v_diff"].astype(dt)
        d_ri, r_k = int(u_d.shape[0]), int(u_d.shape[1])
        # Exact per-side variance scale (d / r)^(1/4) so E[c_diff^2] == 1 / d with ZERO L2-norm inside R^r!
        side_sc = float(d_ri / max(1, r_k)) ** 0.25
        u_scaled = (u_d.astype(jnp.float32) * side_sc).astype(dt)
        v_scaled = (v_d.astype(jnp.float32) * side_sc).astype(dt)
        b_raw = ro_p["diff_beta_raw"].astype(jnp.float32)
        beta_diff = WAVE132_KRAUS_BETA_MIN + (WAVE132_KRAUS_BETA_MAX - WAVE132_KRAUS_BETA_MIN) * _rational_sigmoid_01_jax(b_raw, exact_r)
        lo_raw = ro_p["diff_lo_bias"].astype(jnp.float32)
        lo_diff = WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))
        ro_h["kraus_bath"] = {
            "u_scaled": u_scaled,
            "v_scaled": v_scaled,
            "a_full": _jmm(w_eff, u_scaled).astype(dt),
            "diff_gate_proj": ro_p["diff_gate_proj"].astype(dt),
            "diff_gate_bias": ro_p["diff_gate_bias"].astype(jnp.float32),
            "diff_purity_alpha": ro_p["diff_purity_alpha"].astype(jnp.float32),
            "beta_diff": beta_diff,
            "lo_diff": lo_diff,
            "side_scale": side_sc,
        }
        hoisted["readout"] = ro_h
    return hoisted


# ==============================================================================
# 1. `SR-3b` Multi-Offset `1/2`-Head Gate-G4 Born `CPLM` (`0` exp)
# ==============================================================================
def _shift_upper_half_keys_jax(
    k_n: Any, doc_ids: Any, shift: int, prev_hi_doc: tuple[Any, Any] | None
) -> Any:
    """Shift upper half of `k_n` `(B, T, D)` by `shift in {1, 2}` tokens strictly within the same document (`4` args)."""
    seq_t, half = int(k_n.shape[1]), int(k_n.shape[-1]) // 2
    dt = k_n.dtype
    if half <= 0 or shift <= 0 or seq_t <= 0:
        return k_n
    if prev_hi_doc is not None:
        p_hi, p_doc = prev_hi_doc  # shape (B, S_prev, half) and (B, S_prev), where S_prev >= shift
        ext_hi = jnp.concatenate((p_hi[:, -shift:, :].astype(dt), k_n[:, :, half:]), axis=1)
        ext_doc = jnp.concatenate((p_doc[:, -shift:].astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        same_s = (ext_doc[:, shift:] == ext_doc[:, :-shift])[..., None]
        k_hi = jnp.where(same_s, ext_hi[:, :-shift, :], k_n[:, :, half:])
    else:
        if seq_t <= shift:
            return k_n
        same_s = (doc_ids[:, shift:] == doc_ids[:, :-shift])[..., None]
        k_hi = jnp.concatenate(
            (k_n[:, :shift, half:], jnp.where(same_s, k_n[:, :-shift, half:], k_n[:, shift:, half:])),
            axis=1,
        )
    return jnp.concatenate((k_n[:, :, :half], k_hi), axis=-1)


def compute_wave132_cplm_qk_and_gates_jax(
    xc_norm: Any,
    doc_ids: Any,
    copy_w: dict[str, Any],
    h_cp: int,
    prev_carry: tuple[Any, Any, Any] | None = None,
) -> tuple[Any, Any, tuple[Any, Any | None], tuple[Any, Any], Any]:
    """Compute `(q_h, k_h, (g_tot, w_mix), (gam_h, eps_h), k_n_last2_hi)` for `1/2`-head multi-offset `CPLM` (`5` args).

    - Head 0 uses `shift = 1` (`h_{s-1} -> x_s`, exact Wave 131 `SR-2a`).
    - Head 1 (when `h_cp == 2`) uses `shift = 2` (`h_{s-2} -> x_s`, `SR-3b`), blended via zero-`exp` algebraic
      simplex `p_copy = w_mix * p_copy_0 + (1 - w_mix) * p_copy_1`.
    """
    bsz, seq_t, d_ri = xc_norm.shape
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    q_w, k_w = copy_w["q_copy_proj"], copy_w["k_copy_proj"]
    d_cp = int(q_w.shape[-2]) if q_w.ndim == 3 else (int(q_w.shape[0]) // int(h_cp))
    half = d_cp // 2

    q_w2 = q_w.reshape(int(h_cp) * d_cp, d_ri)
    k_w2 = k_w.reshape(int(h_cp) * d_cp, d_ri)
    q_raw = _jmm(xc_norm.astype(q_w2.dtype), q_w2.T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    k_raw = _jmm(xc_norm.astype(k_w2.dtype), k_w2.T).astype(jnp.float32).reshape(bsz, seq_t, h_cp, d_cp)
    q_h = (q_raw * _rsqrt_jax(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    k_n = (k_raw * _rsqrt_jax(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)

    # Shift upper-half induction channels: Head 0 by 1 token, Head 1 by 2 tokens
    k_shifted: list[Any] = []
    for hi_idx in range(int(h_cp)):
        sh = 1 if hi_idx == 0 else WAVE132_COPY_HEAD2_SHIFT
        prev_hd = (prev_carry[0][:, hi_idx, :, :], prev_carry[1]) if prev_carry is not None else None
        k_shifted.append(_shift_upper_half_keys_jax(k_n[:, :, hi_idx, :], doc_ids, sh, prev_hd))
    k_h = jnp.stack(k_shifted, axis=2)  # (B, T, H_cp, d_cp)

    # Save last 2 tokens' unshifted upper-half keys per head for exact cross-chunk carry
    k_hi_all = jnp.swapaxes(k_n[:, :, :, half:], 1, 2)  # (B, H_cp, T, half)
    if seq_t >= 2:
        last2_hi = k_hi_all[:, :, -2:, :]
    else:
        last2_hi = jnp.concatenate((k_hi_all, k_hi_all), axis=2)

    g_raw = jnp.squeeze(_jmm(xc_norm.astype(copy_w["copy_gate_proj"].dtype), copy_w["copy_gate_proj"].T), -1).astype(jnp.float32) + copy_w["copy_gate_bias"].astype(jnp.float32)
    g_tot = _rational_sigmoid_01_jax(g_raw, exact_r)
    if int(h_cp) == 2 and "copy_head_mix_proj" in copy_w:
        m_raw = jnp.squeeze(_jmm(xc_norm.astype(copy_w["copy_head_mix_proj"].dtype), copy_w["copy_head_mix_proj"].T), -1).astype(jnp.float32) + copy_w["copy_head_mix_bias"].astype(jnp.float32)
        w_mix: Any | None = _rational_sigmoid_01_jax(m_raw, exact_r)
    else:
        w_mix = None

    vr = copy_w["copy_vac_raw"].astype(jnp.float32).reshape(-1)
    eps_h = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * ((vr * vr) / (1.0 + vr * vr))
    gr = copy_w["copy_gamma_raw"].astype(jnp.float32).reshape(-1)
    gam_h = gr * gr
    return q_h, k_h, (g_tot, w_mix), (gam_h, eps_h), last2_hi


def compute_wave132_cplm_copy_probs_jax(
    q_h: Any,
    k_h: Any,
    tokens: Any,
    targets: Any,
    doc_ids: Any,
    mix_gam_eps: tuple[Any | None, Any, Any],
) -> tuple[Any, Any, Any, Any]:
    """Strictly causal `s < t` same-doc `1/2`-head `B1-poly` copy pointer returning `(p_copy_tgt, in_ctx, alpha_eff, h1_share)`."""
    w_mix, gam_h, eps_h = mix_gam_eps
    bsz, seq_t, h_cp, _ = q_h.shape
    t_idx = jnp.arange(seq_t, dtype=jnp.int32)
    valid = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc_ids[:, :, None] == doc_ids[:, None, :])

    # Transpose to (B, H_cp, T, d_cp) for batched multi-head matmul
    qh_b = jnp.swapaxes(q_h, 1, 2)
    kh_b = jnp.swapaxes(k_h, 1, 2)
    r = jnp.matmul(qh_b, jnp.swapaxes(kh_b, -1, -2), preferred_element_type=jnp.float32)  # (B, H_cp, T, T)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_h.reshape(1, h_cp, 1, 1) * (s2 * s2)
    w_m = jnp.where(valid[:, None, :, :], w, 0.0)
    z_c = jnp.sum(w_m, axis=-1, keepdims=True) + eps_h.reshape(1, h_cp, 1, 1)
    al_h = w_m / jnp.maximum(z_c, WAVE103_SAFE_DIV_FLOOR)  # (B, H_cp, T, T)

    if int(h_cp) == 2 and w_mix is not None:
        wm = w_mix[..., None]
        alpha_eff = wm * al_h[:, 0] + (1.0 - wm) * al_h[:, 1]
        h1_share = 1.0 - w_mix
    else:
        alpha_eff = al_h[:, 0]
        h1_share = jnp.zeros((bsz, seq_t), dtype=jnp.float32)

    match = (tokens[:, None, :] == targets[:, :, None]) & valid
    p_copy_tgt = jnp.sum(jnp.where(match, alpha_eff, 0.0), axis=-1)
    in_ctx = jnp.any(match, axis=-1)
    return p_copy_tgt, in_ctx, alpha_eff, h1_share


# ==============================================================================
# 2. Arm G2: Single-Pass Rule-9 `p = 4` Stiefel Kraus Diffuse Readout Bath (`0` exp)
# ==============================================================================
def compute_kraus_bath_lambda_jax(
    xc_norm: Any,
    row_scale: Any,
    ro_h: dict[str, Any],
    lam_bounds: tuple[float, float],
) -> Any:
    """Purity-gated diffuse bath mixing weight `lambda_diff(t) in [lam_min, lam_max]` (`0` exp, `4` args).

    Uses the exact identity `||vac_amp||^2 / (1 + ||vac_amp||^2) == 1 - (row_scale / beta_eff)^2`
    so uncertain/impure states route more mass to the diffuse bath without recomputing `vac_amp`.
    """
    lam_min, lam_max = float(lam_bounds[0]), float(lam_bounds[1])
    kb = ro_h["kraus_bath"]
    dt = xc_norm.dtype
    exact_r = dt == jnp.float32
    beta_eff = jnp.maximum(ro_h["beta_eff"].astype(jnp.float32), 1.0e-6)
    ratio_sq = jnp.square(row_scale.astype(jnp.float32) / beta_eff)
    vac_sq_frac = jnp.clip(1.0 - ratio_sq, 0.0, 1.0)
    xc_2d = xc_norm.reshape(-1, int(xc_norm.shape[-1]))
    g_lin = jnp.squeeze(_jmm(xc_2d.astype(kb["diff_gate_proj"].dtype), kb["diff_gate_proj"].T), -1).astype(jnp.float32)
    gate_raw = g_lin + kb["diff_gate_bias"] + kb["diff_purity_alpha"] * vac_sq_frac
    return lam_min + (lam_max - lam_min) * _rational_sigmoid_01_jax(gate_raw, exact_r)


def _diffuse_p4_per_tok_fwd_core(
    b_2d: Any,
    a_v: Any,
    w_pos: Any,
    beta_lo: tuple[Any, Any],
    yc: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any]:
    """Exact `p = 4` algebraic Born diffuse bath `(nll_diff, p_diff_det)` with `v_floor_cnt * born_floor` (`0` exp)."""
    beta_d, lo_d = beta_lo
    v_cols, v_floor_cnt, cfg = meta
    fl = float(cfg.safe_div_floor)
    prec = jax.lax.Precision.HIGHEST if b_2d.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    c_val = jnp.matmul(b_2d, a_v.T, preferred_element_type=jnp.float32, precision=prec)
    u = 1.0 + WAVE132_KRAUS_QUARTIC_SCALE * (beta_d * c_val - lo_d)
    u2_e = u * u + float(cfg.ramp_eps)
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2_e * inv_rad), 0.0)
    c_mask = jnp.arange(w_pos.shape[0], dtype=jnp.int32) < int(v_cols)
    up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > WAVE132_KRAUS_UP_SWITCH, up_max, 1.0)
    u_s = up * inv_u[:, None]
    u2 = u_s * u_s
    phi_s = u2 * u2
    iu4 = inv_u ** 4
    z_t_s = jnp.maximum(
        jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1)
        + float(v_floor_cnt) * float(cfg.born_floor) * iu4,
        fl,
    )

    v_row = (yc >= 0) & (yc < int(v_cols))
    yc_safe = jnp.where(v_row, yc, 0)
    rows = jnp.arange(b_2d.shape[0], dtype=jnp.int32)
    up_y = up[rows, yc_safe]
    wp_y = w_pos[yc_safe]
    phi_y = (up_y * up_y) * (up_y * up_y)
    log_iy_lo = jnp.log(wp_y * phi_y + float(cfg.born_floor)) + 4.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 4.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= WAVE132_KRAUS_UP_SWITCH, log_iy_lo, log_iy_hi)
    nll_d = jnp.where(v_row, jnp.log(z_t_s) - log_iy, 0.0)

    us_y = up_y * inv_u
    i_y_s = wp_y * ((us_y * us_y) * (us_y * us_y)) + float(cfg.born_floor) * iu4
    p_diff_det = jnp.where(v_row, jnp.clip(i_y_s / z_t_s, 1.0e-30, 1.0), 1.0)
    return nll_d, jax.lax.stop_gradient(p_diff_det)


def _diffuse_p4_per_tok_bwd_core(
    b_2d: Any,
    a_v: Any,
    w_pos: Any,
    beta_lo: tuple[Any, Any],
    yc: Any,
    g_nll: Any,
    meta: tuple[int, int, Wave103ReadoutKernelConfig],
) -> tuple[Any, Any, Any, tuple[Any, Any]]:
    """Single-pass Rule-9 weighted per-token backward for `_diffuse_p4_per_tok_fwd_core` (`7` args <= 8)."""
    beta_d, lo_d = beta_lo
    v_cols, v_floor_cnt, cfg = meta
    fl = float(cfg.safe_div_floor)
    prec = jax.lax.Precision.HIGHEST if b_2d.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    c_val = jnp.matmul(b_2d, a_v.T, preferred_element_type=jnp.float32, precision=prec)
    u = 1.0 + WAVE132_KRAUS_QUARTIC_SCALE * (beta_d * c_val - lo_d)
    u2_e = u * u + float(cfg.ramp_eps)
    inv_rad = jax.lax.rsqrt(u2_e)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2_e * inv_rad), 0.0)
    c_mask = jnp.arange(w_pos.shape[0], dtype=jnp.int32) < int(v_cols)
    up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > WAVE132_KRAUS_UP_SWITCH, up_max, 1.0)
    u_s = up * inv_u[:, None]
    phi_s = (u_s * u_s) * (u_s * u_s)
    z_t_s = jnp.maximum(
        jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1)
        + float(v_floor_cnt) * float(cfg.born_floor) * (inv_u ** 4),
        fl,
    )
    inv_z = 1.0 / z_t_s

    v_row = (yc >= 0) & (yc < int(v_cols))
    yc_safe = jnp.where(v_row, yc, 0)
    rows = jnp.arange(b_2d.shape[0], dtype=jnp.int32)
    up_y = up[rows, yc_safe]
    wp_y = w_pos[yc_safe]
    phi_y = (up_y * up_y) * (up_y * up_y)
    ratio_y = jnp.where(up_y <= WAVE132_KRAUS_UP_SWITCH, phi_y / (wp_y * phi_y + float(cfg.born_floor)), 1.0 / jnp.maximum(wp_y, fl))

    eff_g = g_nll.astype(jnp.float32) * v_row.astype(jnp.float32)
    di_phi = (eff_g[:, None] * inv_z[:, None]) * phi_s
    di_phi = di_phi.at[rows, yc_safe].add(-eff_g * ratio_y)
    di_phi = jnp.where(c_mask[None, :], di_phi, 0.0)

    dwp_c = jnp.sum(di_phi, axis=0) * c_mask.astype(jnp.float32)
    # 4 * 0.25 == 1.0 exact chain rule for d(u_+^4)/d(beta*c - lo)
    d_arg = di_phi * w_pos[None, :] * (4.0 * inv_rad) * WAVE132_KRAUS_QUARTIC_SCALE
    d_beta = jnp.sum(d_arg * c_val)
    d_lo = -jnp.sum(d_arg)
    d_c = (d_arg * beta_d).astype(b_2d.dtype)
    d_b = jnp.matmul(d_c, a_v, preferred_element_type=jnp.float32, precision=prec).astype(b_2d.dtype)
    d_a = jnp.matmul(d_c.T, b_2d, preferred_element_type=jnp.float32, precision=prec)
    return d_b, d_a, dwp_c, (d_beta, d_lo)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _w132_diff_per_tok_vjp(
        b_2d: Any, a_v: Any, w_pos: Any, beta_d: Any, lo_d: Any, yc: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        return _diffuse_p4_per_tok_fwd_core(b_2d, a_v, w_pos, (beta_d, lo_d), yc, meta)

    def _w132_diff_per_tok_fwd(
        b_2d: Any, a_v: Any, w_pos: Any, beta_d: Any, lo_d: Any, yc: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _diffuse_p4_per_tok_fwd_core(b_2d, a_v, w_pos, (beta_d, lo_d), yc, meta)
        return out, (b_2d, a_v, w_pos, beta_d, lo_d, yc)

    def _w132_diff_per_tok_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, Any, Any, None]:
        b_2d, a_v, w_pos, beta_d, lo_d, yc = res
        g_nll, _ = g_out
        d_b, d_a, d_wp, (d_beta, d_lo) = _diffuse_p4_per_tok_bwd_core(b_2d, a_v, w_pos, (beta_d, lo_d), yc, g_nll, meta)
        return d_b, d_a.astype(a_v.dtype), d_wp, d_beta, d_lo, None

    _w132_diff_per_tok_vjp.defvjp(_w132_diff_per_tok_fwd, _w132_diff_per_tok_bwd)

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _w132_diff_full_scan_vjp(
        b_ch: Any, a_full: Any, w_pos: Any, beta_d: Any, lo_d: Any, y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, Any]:
        def _step(_: Any, xs: tuple[Any, Any]) -> tuple[None, tuple[Any, Any]]:
            return None, _diffuse_p4_per_tok_fwd_core(xs[0], a_full, w_pos, (beta_d, lo_d), xs[1], meta)

        _, (nll_ch, p_ch) = jax.lax.scan(_step, None, (b_ch, y_ch))
        return nll_ch, jax.lax.stop_gradient(p_ch)

    def _w132_diff_full_scan_fwd(
        b_ch: Any, a_full: Any, w_pos: Any, beta_d: Any, lo_d: Any, y_ch: Any, meta: tuple[int, int, Wave103ReadoutKernelConfig]
    ) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        out = _w132_diff_full_scan_vjp(b_ch, a_full, w_pos, beta_d, lo_d, y_ch, meta)
        return out, (b_ch, a_full, w_pos, beta_d, lo_d, y_ch)

    def _w132_diff_full_scan_bwd(
        meta: tuple[int, int, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: tuple[Any, Any]
    ) -> tuple[Any, Any, Any, Any, Any, None]:
        b_ch, a_full, w_pos, beta_d, lo_d, y_ch = res
        g_nll_ch, _ = g_out

        def _bwd(acc: tuple[Any, Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any, Any], Any]:
            da_a, dwp_a, db_a, dl_a = acc
            bc, yc, gc = xs
            db_c, da_c, dwp_c, (dbeta_c, dlo_c) = _diffuse_p4_per_tok_bwd_core(bc, a_full, w_pos, (beta_d, lo_d), yc, gc, meta)
            return (da_a + da_c.astype(jnp.float32), dwp_a + dwp_c, db_a + dbeta_c, dl_a + dlo_c), db_c

        init_a = (
            jnp.zeros_like(a_full, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32),
        )
        (da_t, dwp_t, db_t, dl_t), db_ch = jax.lax.scan(_bwd, init_a, (b_ch, y_ch, g_nll_ch))
        return db_ch, da_t.astype(a_full.dtype), dwp_t, db_t, dl_t, None

    _w132_diff_full_scan_vjp.defvjp(_w132_diff_full_scan_fwd, _w132_diff_full_scan_bwd)


def _w132_two_beam_per_tok_nll_and_prob(
    xc_2d: Any,
    y_1d: Any,
    ro_h: dict[str, Any],
    ctrl: tuple[Any, Any],
    v_valid: int,
    var_spec: Wave132VariantSpec,
    step_ctx: tuple[bool, Any, float],
) -> tuple[tuple[Any, Any], tuple[Any, Any] | None]:
    """Compute sharp `(nll_1, p1_det)` and optional Kraus diffuse bath `(nll_2, p2_det)` sharing Stratified-HT candidates."""
    use_sampled, rng_key, bf_mult = bool(step_ctx[0]), step_ctx[1], float(step_ctx[2])
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    has_bath = bool(var_spec.enable_kraus_bath) and ("kraus_bath" in ro_h)
    kcfg_base = Wave103ReadoutKernelConfig(
        chunk_tokens=min(WAVE131_SAMPLED_SLICE_TOKENS, n_tok), block_v=512, use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR, neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE132_KRAUS_UP_SWITCH, ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=WAVE103_HOMODYNE_FLOOR * bf_mult,
    )

    if not has_bath:
        n1, p1, _ = _w131_flat_per_tok_nll_and_prob(xc_2d, y_1d, ro_h, ctrl, v_valid, _to_w131_variant_spec(var_spec), step_ctx)
        return (n1, p1), None

    kb = ro_h["kraus_bath"]
    b_2d = _jmm(xc_2d.astype(kb["v_scaled"].dtype), kb["v_scaled"]).astype(xc_2d.dtype)
    if use_sampled:
        sl_sz = min(n_tok, WAVE131_SAMPLED_SLICE_TOKENS)
        if (n_tok % sl_sz) != 0:
            sl_sz = n_tok
        n_sl = n_tok // sl_sz
        k_sz = min(WAVE131_SAMPLED_K, int(v_valid))
        skeys = jax.random.split(rng_key, n_sl)
        n1_l, p1_l, n2_l, p2_l = [], [], [], []
        for i in range(n_sl):
            a, b = i * sl_sz, (i + 1) * sl_sz
            ys = y_1d[a:b]
            c_ids, ht_m, loc_t, _ = build_stratified_ht_candidates_jax(ys, ro_h["w_pos"], skeys[i], v_valid, (k_sz, WAVE131_STRAT_HEAD_K))
            w_sub = ro_h["w_eff"][c_ids]
            wp_ht = ro_h["w_pos"][c_ids] * ht_m
            kcfg_s = Wave103ReadoutKernelConfig(
                chunk_tokens=sl_sz, block_v=512, use_pallas_readout=False,
                safe_div_floor=kcfg_base.safe_div_floor, neg_cutoff=kcfg_base.neg_cutoff,
                up_switch=kcfg_base.up_switch, ramp_eps=kcfg_base.ramp_eps, born_floor=kcfg_base.born_floor,
            )
            n1_i, p1_i = _w131_s2_per_tok_vjp(xc_2d[a:b], w_sub, wp_ht, s_1d[a:b], d_1d[a:b], ro_h["gamma_coinc"], loc_t, (k_sz, int(v_valid), kcfg_s))
            a_sub = _jmm(w_sub, kb["u_scaled"]).astype(w_sub.dtype)
            n2_i, p2_i = _w132_diff_per_tok_vjp(b_2d[a:b], a_sub, wp_ht, kb["beta_diff"], kb["lo_diff"], loc_t, (k_sz, int(v_valid), kcfg_s))
            n1_l.append(n1_i)
            p1_l.append(p1_i)
            n2_l.append(n2_i)
            p2_l.append(p2_i)
        return (jnp.concatenate(n1_l, 0), jnp.concatenate(p1_l, 0)), (jnp.concatenate(n2_l, 0), jnp.concatenate(p2_l, 0))

    ch = min(2048, n_tok) if (n_tok % min(2048, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    n1_ch, p1_ch = _w131_full_scan_per_tok_vjp(
        xc_2d.reshape(n_ch, ch, -1), ro_h["w_eff"], ro_h["w_pos"],
        s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch),
        ro_h["gamma_coinc"], y_1d.reshape(n_ch, ch), (int(v_valid), int(v_valid), kcfg_base),
    )
    n2_ch, p2_ch = _w132_diff_full_scan_vjp(
        b_2d.reshape(n_ch, ch, -1), kb["a_full"], ro_h["w_pos"],
        kb["beta_diff"], kb["lo_diff"], y_1d.reshape(n_ch, ch), (int(v_valid), int(v_valid), kcfg_base),
    )
    return (n1_ch.reshape(-1), p1_ch.reshape(-1)), (n2_ch.reshape(-1), p2_ch.reshape(-1))


def wave132_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave132VariantSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> Any:
    """Wave 132 exact 3-way log-space responsibility autograd (`Sharp + Kraus Diffuse Bath + 1/2-head CPLM`, `7` args)."""
    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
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

    (nll_1, p1_det), bath_pair = _w132_two_beam_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, var_spec,
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    # Compute 1/2-head CPLM copy probability and total copy gate
    q_h, k_h, (g_tot, w_mix), (gam_h, eps_h), _ = compute_wave132_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], int(var_spec.cplm_num_heads)
    )
    p_copy_tgt, _, _, _ = compute_wave132_cplm_copy_probs_jax(
        q_h, k_h, idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids, (w_mix, gam_h, eps_h)
    )
    g_flat, pc_flat = g_tot.reshape(-1), p_copy_tgt.reshape(-1)

    if bath_pair is not None:
        nll_2, p2_det = bath_pair
        lam_d = compute_kraus_bath_lambda_jax(xc_norm, row_scale, ro_h, (var_spec.kraus_lambda_min, var_spec.kraus_lambda_max))
        p_vocab = (1.0 - lam_d) * p1_det + lam_d * p2_det
        p_mix = jnp.maximum((1.0 - g_flat) * p_vocab + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
        r1 = jax.lax.stop_gradient((1.0 - g_flat) * (1.0 - lam_d) * p1_det / p_mix)
        r2 = jax.lax.stop_gradient((1.0 - g_flat) * lam_d * p2_det / p_mix)
        loss_tok = (-jnp.log(p_mix)) + r1 * (nll_1 - jax.lax.stop_gradient(nll_1)) + r2 * (nll_2 - jax.lax.stop_gradient(nll_2))
    else:
        p_mix = jnp.maximum((1.0 - g_flat) * p1_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
        r1 = jax.lax.stop_gradient((1.0 - g_flat) * p1_det / p_mix)
        loss_tok = (-jnp.log(p_mix)) + r1 * (nll_1 - jax.lax.stop_gradient(nll_1))
    loss_ar = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

    loss_tot = loss_ar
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
        s_m = row_scale.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        d_m = row_detune.reshape(bsz, seq_t)[:, :-1].reshape(-1)
        nll_m, _, _ = _w131_flat_per_tok_nll_and_prob(
            z_m, y_t2_eff, ro_h, (s_m, d_m), v_valid, _to_w131_variant_spec(var_spec),
            (use_sampled_ro, jax.random.fold_in(rng_key, 991), float(calib_spec.born_floor_mult)),
        )
        vm2 = (y_t2_eff >= 0).astype(jnp.float32)
        loss_t2 = jnp.sum(nll_m * vm2) / jnp.maximum(jnp.sum(vm2), 1.0)
        mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
        loss_tot = loss_ar + mtp_w * loss_t2
    return loss_tot


# ==============================================================================
# 3. Exact Analytical FLOPs & Iso-EF Calculator (`Wave 128-131` Compatible + Exact Strat-HT)
# ==============================================================================
def compute_wave132_analytical_flops_per_token(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave132VariantSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, float]:
    """Compute exact Wave 132 FLOPs/tok (W128-compatible + exact Strat-HT + `1/2`-head CPLM + Kraus bath)."""
    base = compute_wave128_analytical_flops_per_token(cfg, int(seq_len), int(batch_tokens))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    v_pad = int(b109.readout_cfg.vocab_pad)
    f_samp = max(0.0, min(1.0, float(cfg.full_vocab_tau)))
    k_sz = int(WAVE131_SAMPLED_K)
    sl_tok = int(WAVE131_SAMPLED_SLICE_TOKENS)

    # 1/2-head CPLM FLOPs/tok: H_cp * 3 * (4*d_ri*d_copy + 2*T*d_copy)
    cplm_fb = float(var_spec.cplm_num_heads) * 3.0 * (4.0 * float(d_ri) * float(var_spec.d_copy) + 2.0 * float(seq_len) * float(var_spec.d_copy))

    # Kraus diffuse bath FLOPs/tok (when enabled): state proj + amortized vocab proj + inner product
    kraus_fb = 0.0
    if bool(var_spec.enable_kraus_bath):
        r_k = float(var_spec.kraus_rank)
        psi_fwd = 2.0 * float(d_ri) * r_k
        w_amort_fwd = f_samp * (2.0 * float(k_sz) * float(d_ri) * r_k / float(sl_tok)) + (1.0 - f_samp) * (2.0 * float(v_pad) * float(d_ri) * r_k / float(batch_tokens))
        dot_fwd = f_samp * (2.0 * float(k_sz) * r_k) + (1.0 - f_samp) * (2.0 * float(v_pad) * r_k)
        kraus_fb = 3.0 * (psi_fwd + w_amort_fwd + dot_fwd)

    tot_w128_compat = float(base["model_flops_per_tok"]) + cplm_fb + kraus_fb
    # Exact Stratified-HT executed readout FLOPs (K=4096 candidates vs W128's conservative 8192)
    ro_exact_samp = 2.0 * float(k_sz) * float(d_ri)
    ro_exact_avg = f_samp * ro_exact_samp + (1.0 - f_samp) * float(base["readout_fwd_full_flops_per_tok"])
    tot_strat_exact = 3.0 * (float(base["trunk_fwd_flops_per_tok"]) + ro_exact_avg) + cplm_fb + kraus_fb
    return {
        **base,
        "cplm_fb_flops_per_tok": round(cplm_fb, 1),
        "kraus_bath_fb_flops_per_tok": round(kraus_fb, 1),
        "total_flops_per_tok": round(tot_w128_compat, 1),
        "exact_strat_ht_flops_per_tok": round(tot_strat_exact, 1),
    }


# ==============================================================================
# 4. Donated-Buffer Wave 132 Training Step (`ANVIL2` + Stiefel Kraus + `1/2`-head CPLM)
# ==============================================================================
def _w132_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    case_lut: Any | None,
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave132VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 132 `ANVIL2` + `1/2`-head `CPLM` + Kraus Bath + Case-Canon step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave132_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> Any:
        return wave132_forward_blended_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey))

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1))
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        lm, (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, g_sum), (h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro, subkeys)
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
        (float(opt_meta.get("grad_clip_norm", WAVE131_GROUP_CLIP_NORM)), bool(var_spec.separate_group_grad_clip), 1.0 / float(ga_n)),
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
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio)


def make_wave132_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave132VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 132 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        case_lut: Any | None,
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any]]:
        return _w132_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, case_lut, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE132_COPY_HEAD2_SHIFT",
    "WAVE132_COPY_HEAD_MIX_BIAS_INIT",
    "WAVE132_DEFAULT_D_C",
    "WAVE132_DEFAULT_FULL_VOCAB_TAU",
    "WAVE132_DEFAULT_KRAUS_RANK",
    "WAVE132_DEFAULT_MLP_REAL_DIM",
    "WAVE132_DEFAULT_N_HEADS",
    "WAVE132_DEFAULT_SPARSE_ROWS",
    "WAVE132_KRAUS_BETA_MAX",
    "WAVE132_KRAUS_BETA_MIN",
    "WAVE132_KRAUS_BETA_RAW_INIT",
    "WAVE132_KRAUS_GATE_BIAS_INIT",
    "WAVE132_KRAUS_LAMBDA_MAX",
    "WAVE132_KRAUS_LAMBDA_MIN",
    "WAVE132_KRAUS_PURITY_ALPHA_INIT",
    "WAVE132_KRAUS_QUARTIC_SCALE",
    "WAVE132_KRAUS_UP_SWITCH",
    "WAVE132_VALID_CPLM_HEADS",
    "WAVE132_VALID_KRAUS_RANKS",
    "Wave132VariantSpec",
    "build_wave132_jax_train_state",
    "compute_kraus_bath_lambda_jax",
    "compute_wave132_analytical_flops_per_token",
    "compute_wave132_cplm_copy_probs_jax",
    "compute_wave132_cplm_qk_and_gates_jax",
    "init_wave132_jax_params",
    "make_wave132_jax_train_step",
    "partition_wave132_jax_params",
    "prepare_wave132_step_weights",
    "retract_wave132_real_stiefel_ema",
    "wave132_forward_blended_loss_from_sp_sum",
]
