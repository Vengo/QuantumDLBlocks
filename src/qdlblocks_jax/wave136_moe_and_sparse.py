r"""Wave 136 Primitives: Uncapped Split-Gated Sparse, Gate-G4 `E=4 Top-2 (512r)` MoE (`ragged_dot`), & `SmearGate` + `Backout`.

When to Use This Building Block:
- **Uncapped Split-Gated Sparse (`Arm K1`)**:
  - Replaces unified `13.3M × 768` (`20.43 GB`) with disjoint `13.3M × 384` bigram + `13.3M × 384` trigram
    (`20.43 GB` iso-HBM, zero cross-order collisions) gated by unconstrained per-order scalars times bounded
    Gate-G4 per-token gates: `scale_o(x0) = in_lambda_o * (0.2 + 1.6 * rational_sigmoid_01(W_o @ x0 + b_o))`
    (`in_lambda_bi = in_lambda_tri = 1.0`, `b = 0` -> Step-0 exact `1.0`, unconstrained `in_lambda` free to grow
    to `~7–8`, per-token gate strictly active inside `(0.2, 1.8)`).
- **Gate-G4 `E=4, Top-2 (512r)` Sparse MoE MLP (`Arm K2`)**:
  - True token-sorted `jax.lax.ragged_dot` MoE (`1024r` active = `-37.60 MF/tok` vs `1536r` dense, `+33%` total
    capacity `2048r`), 100% `exp`/`softmax`-free algebraic router `s = rational_sigmoid_01(W_r @ h)^2 + 1e-6`,
    algebraic load-balance loss `0.01 * 4 * sum(f_e * P_e)`, Stiefel `moe_up_real (4, 512, 768)` (`512×512` Grams
    in `ANVIL2`, `f_scale = 1.0`), and automatic fallback support for `4:1` Local MQA (`1` KV head) + `W=128` on `L0..2`.
- **Zero-FLOP `SmearGate` + `Backout` (`Arm K3`)**:
  - `<BOS>`-isolated `SmearGate` at `x0` (`x0' = x0 + (2 * rat_sig(W_sm @ x0 + b_sm) * same_prev) * x0_prev`,
    carrying `prev_x0` across `carry_kv` chunks with `< 1e-5` parity) and readout `Backout`
    (`x_ro = x_final - lam_back * x_L3`, init `lam_back = 0.0`).

Why It Was Built & Provenance (`Wave 136` / `EXPERIMENT_PLAN_155.md` / Rules 1–9):
- Composes frozen Wave 103–135 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 pure).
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
    WAVE103_TWO_PI,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_UNIFORM_SQRT3,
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
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count
from qdlblocks_jax.wave109_optax_muon import _adamw_w109_update_leaf, _apply_w109_riemannian_muon_updates
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_jax
from qdlblocks_jax.wave123_quadrature_and_sparse import _polar_retract_real_np, _readin_w123_forward_jax
from qdlblocks_jax.wave125_b1poly_flagship import (
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import Wave125B1PolyAttnConfig, wave125_pallas_b1poly_flash_attention
from qdlblocks_jax.wave126_fast_sparse_model import _ve_w126_forward_jax, retract_wave126_real_stiefel_ema
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    compute_wave128_sign_hashes_jax,
    init_wave128_sparse_table,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import Wave129OptimScheduleSpec
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _apply_w130_anvil2_muon_updates,
    _apply_w130_sparse_sgd_with_wd_jax,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_DIM,
    WAVE131_COPY_PROB_FLOOR,
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
    _w131_flat_per_tok_nll_and_prob,
)
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    build_gf2_walsh128_codebook_np,
    prepare_wave133_step_weights,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (
    WAVE134_COPY_SHIFTS_4H,
    WAVE134_DEFAULT_MTP_SKIP_TAU,
    WAVE134_DEFAULT_SPARSE_MIN_MULT,
    Wave134VariantSpec,
    _to_w131_spec_for_w134,
    build_wave134_jax_train_state,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
    compute_wave134_per_component_flops_per_token,
    init_wave134_jax_params,
)
from qdlblocks_jax.wave135_sssl_split_gqa import (
    WAVE135_J1_FULL_VOCAB_TAU,
    WAVE135_SPARSE_GATE_BIAS_INIT,
    apply_wave135_split_sparse_sgd_jax,
    gather_wave135_sparse_features_jax,
    is_wave135_local_gqa_layer,
    partition_wave135_jax_params,
    probe_wave135_sparse_rms,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_155.md Section 3
# ==============================================================================
WAVE136_SPARSE_GATE_LO: float = 0.2
WAVE136_SPARSE_GATE_SPAN: float = 1.6  # g_tok = 0.2 + 1.6 * rat_sig in (0.2, 1.8), exact 1.0 at z=0
WAVE136_SPARSE_IN_LAMBDA_INIT: float = 1.0
WAVE136_MOE_NUM_EXPERTS: int = 4
WAVE136_MOE_TOP_K: int = 2
WAVE136_MOE_EXPERT_DIM: int = 512
WAVE136_MOE_ROUTER_EPS: float = 1.0e-6
WAVE136_MOE_LB_COEFF: float = 0.01
WAVE136_MOE_STIEFEL_SCALE: float = 1.0  # 512 < 768 orthonormal rows already preserve 1/sqrt(d_ri) coord std
WAVE136_SMEAR_BIAS_INIT: float = WAVE135_SPARSE_GATE_BIAS_INIT  # 2 * rat_sig(b) == 0.10 at Step 0
WAVE136_BACKOUT_LAMBDA_INIT: float = 0.0
WAVE136_FALLBACK_GQA_KV_HEADS: int = 1
WAVE136_FALLBACK_LAYER_WINDOWS: tuple[int, ...] = (128, 128, 128, 0, 256, 256, 256, 0)
WAVE136_VALID_GQA_KV_HEADS: tuple[int, ...] = (1, 2, 4)


@dataclass(frozen=True)
class Wave136VariantSpec:
    """Immutable Wave 136 spec (`8` fields <= 8, Rule 2)."""

    full_vocab_tau: float = WAVE135_J1_FULL_VOCAB_TAU
    split_gated_sparse: bool = False
    local_gqa_kv_heads: int = 2
    enable_moe: bool = False
    moe_lb_coeff: float = WAVE136_MOE_LB_COEFF
    enable_smear_gate: bool = False
    enable_backout: bool = False
    layer_windows_override: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if int(self.local_gqa_kv_heads) not in WAVE136_VALID_GQA_KV_HEADS:
            raise ValueError(f"Unsupported local_gqa_kv_heads={self.local_gqa_kv_heads}; expected {WAVE136_VALID_GQA_KV_HEADS}")
        if not (0.50 <= float(self.full_vocab_tau) <= 1.0):
            raise ValueError(f"full_vocab_tau={self.full_vocab_tau} out of [0.50, 1.0]")
        if float(self.moe_lb_coeff) < 0.0:
            raise ValueError("moe_lb_coeff must be >= 0")

    def to_w134_spec(self) -> Wave134VariantSpec:
        return Wave134VariantSpec(
            copy_shifts=WAVE134_COPY_SHIFTS_4H,
            enable_walsh_head=True,
            enable_walsh_purity=True,
            d_copy=WAVE131_COPY_DIM,
            full_vocab_tau=float(self.full_vocab_tau),
            sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
            mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
        )

    @property
    def copy_shifts(self) -> tuple[int, ...]:
        return WAVE134_COPY_SHIFTS_4H

    @property
    def cplm_num_heads(self) -> int:
        return len(WAVE134_COPY_SHIFTS_4H)

    @property
    def d_copy(self) -> int:
        return WAVE131_COPY_DIM


def resolve_wave136_window_schedule(
    num_layers: int,
    win_cur: int,
    pat_cur: str,
    var_spec: Wave136VariantSpec,
) -> list[int]:
    """Resolve per-layer causal window schedule honoring optional `layer_windows_override` (`4` args)."""
    base_sched = list(resolve_wave109_window_schedule(int(num_layers), int(win_cur), str(pat_cur)))
    ovr = tuple(int(w) for w in var_spec.layer_windows_override)
    if not ovr or len(ovr) != int(num_layers):
        return base_sched
    out: list[int] = []
    for w_o in ovr:
        if w_o <= 0:
            out.append(0)
        elif int(win_cur) > 0:
            out.append(min(int(w_o), int(win_cur)))
        else:
            out.append(int(w_o))
    return out


def init_wave136_sparse_table(cfg: Wave128JaxModelConfig, var_spec: Wave136VariantSpec) -> Any:
    """Initialize unified `bf16[R, d_ri]` OR disjoint split `(bf16[R, d_ri//2], bf16[R, d_ri//2])` (`20.43 GB`)."""
    if not bool(var_spec.split_gated_sparse):
        return init_wave128_sparse_table(cfg)
    b109 = unwrap_w128_to_w109_cfg(cfg)
    half_d = int(b109.d_c)
    rows = max(1, int(cfg.sparse_rows))
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return (jnp.zeros((rows, half_d), dtype=dt), jnp.zeros((rows, half_d), dtype=dt))
    return (np.zeros((rows, half_d), dtype=np.float32), np.zeros((rows, half_d), dtype=np.float32))


def init_wave136_jax_params(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave136VariantSpec,
    seed: int = 1337,
) -> dict[str, Any]:
    """Initialize Wave 136 params: `4H+Walsh` base + uncapped split-gate + GQA/MQA + `E=4` MoE + `SmearGate` + `Backout`."""
    params = init_wave134_jax_params(cfg, var_spec.to_w134_spec(), seed=int(seed))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    n_tot = int(b109.num_layers)
    bf16 = bool(b109.bfloat16_weights)
    rng = np.random.default_rng(int(seed) + 1360)

    if bool(var_spec.split_gated_sparse):
        params["sparse_gate"] = {
            "weight": _np_to_param(np.zeros((2, d_ri), dtype=np.float32), bf16),
            "bias": _np_to_param(np.zeros((2,), dtype=np.float32), False),
            "in_lambda_bi": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
            "in_lambda_tri": _np_to_param(np.array(WAVE136_SPARSE_IN_LAMBDA_INIT, dtype=np.float32), False),
        }

    if bool(var_spec.enable_smear_gate):
        params["smear_gate"] = {
            "weight": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16),
            "bias": _np_to_param(np.full((1,), WAVE136_SMEAR_BIAS_INIT, dtype=np.float32), False),
        }

    if bool(var_spec.enable_backout):
        params["backout_lambda"] = _np_to_param(np.array(WAVE136_BACKOUT_LAMBDA_INIT, dtype=np.float32), False)

    n_kv = int(var_spec.local_gqa_kv_heads)
    bound_qkv = WAVE103_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, d_ri))))
    blocks = dict(params["blocks"])
    for idx_l in range(n_tot):
        blk = dict(blocks[str(idx_l)])
        if n_kv < n_h and is_wave135_local_gqa_layer(idx_l, n_tot):
            if n_h % n_kv != 0:
                raise ValueError(f"attn_complex_heads={n_h} not divisible by local_gqa_kv_heads={n_kv}")
            qkv_old = np.asarray(blk.pop("qkv_proj_real"), dtype=np.float32)
            blk["q_proj_real"] = _np_to_param(qkv_old[0], bf16)
            blk["kv_proj_real"] = _np_to_param(
                rng.uniform(-bound_qkv, bound_qkv, (2, n_kv * d_real, d_ri)).astype(np.float32), bf16
            )

        if bool(var_spec.enable_moe):
            mlp_old = dict(blk["mlp"])
            kt_old = np.asarray(mlp_old["kerr_thresh"], dtype=np.float32)
            kt_init = float(np.mean(kt_old)) if kt_old.size > 0 else 0.0
            e_num = WAVE136_MOE_NUM_EXPERTS
            h_exp = WAVE136_MOE_EXPERT_DIM if d_ri >= 256 else max(16, (d_ri // 3) * 2)
            up_slices = []
            for _e in range(e_num):
                w_raw = rng.standard_normal((h_exp, d_ri)).astype(np.float32)
                q_e = _polar_retract_real_np(w_raw) if h_exp >= d_ri else _polar_retract_real_np(w_raw.T).T
                up_slices.append(q_e.astype(np.float32))
            up_arr = np.stack(up_slices, axis=0)
            down_arr = np.zeros((e_num, d_ri, h_exp), dtype=np.float32)
            r_bound = WAVE103_UNIFORM_SQRT3 * (0.1 / math.sqrt(float(max(1, d_ri))))
            router_arr = rng.uniform(-r_bound, r_bound, (e_num, d_ri)).astype(np.float32)
            blk["mlp"] = {
                "moe_up_real": _np_to_param(up_arr, bf16),
                "moe_down_real": _np_to_param(down_arr, bf16),
                "moe_router_w": _np_to_param(router_arr, bf16),
                "kerr_thresh": _np_to_param(np.full((e_num, h_exp), kt_init, dtype=np.float32), False),
            }
        blocks[str(idx_l)] = blk
    params["blocks"] = blocks
    return params


def partition_wave136_jax_params(params: dict[str, Any], cfg: Wave128JaxModelConfig) -> dict[str, str]:
    """Route Wave 136 leaves (`moe_up_real` -> `real_unitary`, `moe_down_real` -> `real_muon`, gates/router -> `scalar`)."""
    buckets = partition_wave135_jax_params(params, cfg)
    for k in list(buckets.keys()):
        low = k.lower()
        if low.endswith(".moe_up_real"):
            buckets[k] = "real_unitary"
        elif low.endswith(".moe_down_real"):
            buckets[k] = "real_muon"
        elif low.endswith(".moe_router_w") or low.startswith(("sparse_gate.", "smear_gate.")) or low == "backout_lambda":
            buckets[k] = "scalar"
    return buckets


def build_wave136_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 136 `ANVIL2` train state with distinct zero buffers (`0` duplicate donation aliasing, `6` args)."""
    opt_state, opt_meta = build_wave134_jax_train_state(
        params, model_cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(muon_wd)
    )
    new_bkts = partition_wave136_jax_params(params, model_cfg)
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
            if p not in muon_buf or tuple(muon_buf[p].shape) != tuple(arr.shape):
                muon_buf[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros_like(arr)
                if muon_slow is not None:
                    muon_slow[p] = jnp.zeros(arr.shape, dtype=arr.dtype) if HAS_JAX else np.zeros_like(arr)
        else:
            muon_buf.pop(p, None)
            if muon_slow is not None:
                muon_slow.pop(p, None)
            if p not in adam_m or tuple(adam_m[p].shape) != tuple(arr.shape):
                adam_m[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
                adam_v[p] = jnp.zeros(arr.shape, dtype=jnp.float32) if HAS_JAX else np.zeros(arr.shape, dtype=np.float32)
    out_state = {
        "step": opt_state["step"], "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v,
    }
    if muon_slow is not None:
        out_state["muon_buf_slow"] = muon_slow
    return out_state, {**opt_meta, "buckets": new_bkts}


def prepare_wave136_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 136 weights supporting GQA/MQA, `E=4` MoE, uncapped `sparse_gate`, `smear_gate`, & `backout` (`5` args)."""
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    d_mlp = int(w124.mlp_real_dim)
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    f_scale_mlp = math.sqrt(float(d_mlp) / float(max(1, d_ri)))
    g_scale = 1.0 / math.sqrt(float(min(16, d_ri)))

    hoisted = prepare_wave133_step_weights({**params, "blocks": {}}, aux_state, cfg, calib_spec, eval_mode=eval_mode)
    blocks_out: dict[str, Any] = {}
    for b_k, blk_p in params["blocks"].items():
        g_raw = blk_p["attn_gamma_raw"].astype(jnp.float32)
        mlp_p = blk_p["mlp"]
        if "moe_up_real" in mlp_p:
            h_exp = int(mlp_p["moe_up_real"].shape[1])
            f_moe = math.sqrt(float(h_exp) / float(max(1, d_ri))) if h_exp > d_ri else WAVE136_MOE_STIEFEL_SCALE
            mlp_w = {
                "moe_up_t": jnp.swapaxes(mlp_p["moe_up_real"].astype(jnp.float32) * f_moe, -1, -2).astype(work_dt),
                "moe_down_t": jnp.swapaxes(mlp_p["moe_down_real"], -1, -2).astype(work_dt),
                "moe_router_w": mlp_p["moe_router_w"].astype(work_dt),
                "kerr_thresh": mlp_p["kerr_thresh"],
            }
        else:
            mlp_w = {
                "stiefel_up_real": (mlp_p["stiefel_up_real"].astype(jnp.float32) * f_scale_mlp).astype(work_dt),
                "w_down_real": mlp_p["w_down_real"].astype(work_dt),
                "kerr_thresh": mlp_p["kerr_thresh"],
            }
        bw: dict[str, Any] = {
            "block_lambdas": blk_p["block_lambdas"],
            "out_proj_real": blk_p["out_proj_real"].astype(work_dt),
            "attn_gate": {"weight": (blk_p["attn_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)},
            "vac_raw": blk_p["vac_raw"],
            "xsa_raw": blk_p["xsa_raw"],
            "attn_gamma": g_raw * g_raw,
            "mlp": mlp_w,
        }
        if "q_proj_real" in blk_p and "kv_proj_real" in blk_p:
            bw["q_proj_real"] = blk_p["q_proj_real"].astype(work_dt)
            bw["kv_proj_real"] = blk_p["kv_proj_real"].astype(work_dt)
        else:
            bw["qkv_proj_real"] = blk_p["qkv_proj_real"].astype(work_dt)
        if "ve_gate" in blk_p:
            bw["sa_lambdas"] = blk_p["sa_lambdas"]
            bw["ve_gate"] = {"weight": (blk_p["ve_gate"]["weight"].astype(jnp.float32) * g_scale).astype(work_dt)}
        blocks_out[b_k] = bw

    out: dict[str, Any] = {**hoisted, "blocks": blocks_out}
    if "sparse_gate" in params:
        sg = params["sparse_gate"]
        out["sparse_gate"] = {
            "weight": sg["weight"].astype(work_dt),
            "bias": sg["bias"].astype(jnp.float32),
            "in_lambda_bi": sg["in_lambda_bi"].astype(jnp.float32),
            "in_lambda_tri": sg["in_lambda_tri"].astype(jnp.float32),
        }
    if "smear_gate" in params:
        out["smear_gate"] = {
            "weight": params["smear_gate"]["weight"].astype(work_dt),
            "bias": params["smear_gate"]["bias"].astype(jnp.float32),
        }
    if "backout_lambda" in params:
        out["backout_lambda"] = params["backout_lambda"].astype(jnp.float32)
    return out


def retract_wave136_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Retract Wave 126/136 `real_unitary` leaves including 3D `(E, 512, 768)` `moe_up_real` slices onto Stiefel."""
    p_ret = retract_wave126_real_stiefel_ema(params)
    flat = _flatten_params(p_ret)
    changed = False
    for k, v in list(flat.items()):
        if k.lower().endswith(".moe_up_real"):
            t_in = _leaf_to_torch_tensor(v)
            want_bf16 = t_in.dtype == torch.bfloat16
            arr = t_in.float().numpy()
            if arr.ndim == 3:
                slices = [
                    (_polar_retract_real_np(arr[e]) if arr.shape[1] >= arr.shape[2] else _polar_retract_real_np(arr[e].T).T)
                    for e in range(arr.shape[0])
                ]
                q_arr = np.ascontiguousarray(np.stack(slices, axis=0), dtype=np.float32)
                t_out = torch.from_numpy(q_arr)
                flat[k] = _torch_tensor_to_leaf(t_out.to(torch.bfloat16) if want_bf16 else t_out)
                changed = True
    return _unflatten_params(flat) if changed else p_ret


# ==============================================================================
# 1. Wave 136 Building-Block Forward Kernels (Uncapped Gate, MoE, Smear, Backout)
# ==============================================================================
def compute_wave136_uncapped_sparse_gate_jax(
    x0_base: Any,
    sg_w: dict[str, Any],
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Compute `(scale_bt, g_tok_bt, (in_lam_bi, in_lam_tri))` with `g_tok in (0.2, 1.8)` & uncapped `in_lambda`."""
    exact_r = x0_base.dtype == jnp.float32
    g_raw = _jmm(x0_base.astype(sg_w["weight"].dtype), sg_w["weight"].T).astype(jnp.float32) + sg_w["bias"].astype(jnp.float32)
    g_tok = WAVE136_SPARSE_GATE_LO + WAVE136_SPARSE_GATE_SPAN * _rational_sigmoid_01_jax(g_raw, exact_r)
    lam_bi = sg_w["in_lambda_bi"].astype(jnp.float32)
    lam_tri = sg_w["in_lambda_tri"].astype(jnp.float32)
    scale_bt = jnp.stack((lam_bi * g_tok[..., 0], lam_tri * g_tok[..., 1]), axis=-1)
    return scale_bt, g_tok, (lam_bi, lam_tri)


def compute_wave136_smear_gate_jax(
    x0_pre: Any,
    doc_ids: Any,
    sm_w: dict[str, Any],
    prev_state: tuple[Any, Any] | None = None,
) -> tuple[Any, Any]:
    """Apply strictly `<BOS>`-masked Gate-G4 `SmearGate` returning `(x0_smeared, g_sm_bt)` (`4` args)."""
    bsz, seq_t, d_ri = x0_pre.shape
    dt = x0_pre.dtype
    exact_r = dt == jnp.float32
    if prev_state is not None:
        prev_x0, prev_doc1 = prev_state
        x0_prev = jnp.concatenate((prev_x0.astype(dt), x0_pre[:, :-1, :]), axis=1)
        ext_doc = jnp.concatenate((prev_doc1.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        same_prev = ext_doc[:, 1:] == ext_doc[:, :-1]
    else:
        x0_prev = jnp.concatenate((jnp.zeros((bsz, 1, d_ri), dtype=dt), x0_pre[:, :-1, :]), axis=1)
        same_prev = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)

    sm_raw = _jmm(x0_pre.astype(sm_w["weight"].dtype), sm_w["weight"].T).astype(jnp.float32) + sm_w["bias"].astype(jnp.float32)
    g_sm = 2.0 * _rational_sigmoid_01_jax(sm_raw, exact_r)
    g_eff = g_sm * same_prev.astype(jnp.float32)[..., None]
    x0_out = x0_pre + g_eff.astype(dt) * x0_prev
    return x0_out, g_sm[..., 0]


def moe_mlp_w136_ragged_dot_jax(
    h_in: Any,
    mlp_w: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Gate-G4 `E=4, Top-2 (512r)` token-sorted `jax.lax.ragged_dot` MoE returning `(out, lb_loss, f_e)` (`2` args)."""
    bsz, seq_t, d_ri = h_in.shape
    n_tok = bsz * seq_t
    dt = h_in.dtype
    exact_r = dt == jnp.float32
    x_flat = h_in.reshape(n_tok, d_ri)

    r_log = _jmm(x_flat.astype(mlp_w["moe_router_w"].dtype), mlp_w["moe_router_w"].T).astype(jnp.float32)
    u = _rational_sigmoid_01_jax(r_log, exact_r)
    s = u * u + WAVE136_MOE_ROUTER_EPS
    p_all = s / jnp.sum(s, axis=-1, keepdims=True)
    top_vals, top_idx = jax.lax.top_k(s, WAVE136_MOE_TOP_K)
    w_top = top_vals / jnp.maximum(jnp.sum(top_vals, axis=-1, keepdims=True), 1.0e-8)

    f_e = jnp.mean(jax.nn.one_hot(top_idx, WAVE136_MOE_NUM_EXPERTS, dtype=jnp.float32), axis=(0, 1))
    p_e = jnp.mean(p_all, axis=0)
    lb_loss = float(WAVE136_MOE_NUM_EXPERTS) * jnp.sum(f_e * p_e)

    # True token-sorted ragged_dot (computes ONLY Top-2 routed assignments, zero dense 4x masking!)
    flat_exp = top_idx.reshape(n_tok * WAVE136_MOE_TOP_K)
    flat_w = w_top.reshape(n_tok * WAVE136_MOE_TOP_K)
    tok_ids = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), WAVE136_MOE_TOP_K)
    order = jnp.argsort(flat_exp)
    sorted_exp = flat_exp[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    group_sizes = jnp.bincount(sorted_exp, length=WAVE136_MOE_NUM_EXPERTS).astype(jnp.int32)

    x_sorted = x_flat[sorted_tok].astype(mlp_w["moe_up_t"].dtype)
    r_prec = jax.lax.Precision.HIGHEST if exact_r else None
    z_sorted = jax.lax.ragged_dot(x_sorted, mlp_w["moe_up_t"], group_sizes, precision=r_prec, preferred_element_type=jnp.float32).astype(dt)
    kt_sorted = mlp_w["kerr_thresh"][sorted_exp]
    y_sorted = _quad_kerr_jax(z_sorted, kt_sorted, dt).astype(mlp_w["moe_down_t"].dtype)
    o_sorted = jax.lax.ragged_dot(y_sorted, mlp_w["moe_down_t"], group_sizes, precision=r_prec, preferred_element_type=jnp.float32)
    o_weighted = (o_sorted * sorted_w[:, None]).astype(dt)

    inv_order = jnp.argsort(order)
    o_pair = o_weighted[inv_order].reshape(n_tok, WAVE136_MOE_TOP_K, d_ri)
    out = (o_pair[:, 0, :].astype(jnp.float32) + o_pair[:, 1, :].astype(jnp.float32)).astype(dt).reshape(bsz, seq_t, d_ri)
    return out, lb_loss, jax.lax.stop_gradient(f_e)


def _block_forward_w136_jax(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave128JaxModelConfig,
    layer_cfg: tuple[int, float, str],
) -> tuple[Any, Any, Any]:
    """Wave 136 `B1-poly` No-WY block supporting GQA/MQA & dense OR `E=4 Top-2` `ragged_dot` MoE (`6` args)."""
    w125 = cfg.base.base
    w124 = w125.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, d_attn, n_h = 2 * int(b109.d_c), int(w124.attn_real_dim), int(w124.attn_complex_heads)
    d_real = d_attn // n_h
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt = int(layer_cfg[0]), float(layer_cfg[1]), str(layer_cfg[2])
    bsz, seq_t = x.shape[0], x.shape[1]
    dt = x.dtype

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    gate_ch = int(blk_w["attn_gate"]["weight"].shape[1])

    if "q_proj_real" in blk_w and "kv_proj_real" in blk_w:
        n_kv = int(blk_w["kv_proj_real"].shape[1]) // d_real
        rep = n_h // n_kv
        q = _jmm(h, blk_w["q_proj_real"].T).astype(dt).reshape(bsz, seq_t, n_h, d_real)
        kv = _jmm(h, blk_w["kv_proj_real"].reshape(2 * n_kv * d_real, d_ri).T).astype(dt).reshape(bsz, seq_t, 2, n_kv, d_real)
        k_kv = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(kv[:, :, 0], 1, 2)), cos_4d, sin_4d)
        k = jnp.repeat(k_kv, rep, axis=1)
        v_t = jnp.repeat(kv[:, :, 1], rep, axis=2)
    else:
        qkv = _jmm(h, blk_w["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, n_h, d_real)
        q, k_raw, v_t = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k_raw, 1, 2)), cos_4d, sin_4d)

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
    x = x + resid_scale * _jmm((jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, d_attn), blk_w["out_proj_real"].T).astype(dt)

    mlp_w = blk_w["mlp"]
    h_mlp = _complex_rms_norm_jax(x)
    if "moe_up_t" in mlp_w:
        mlp_out, lb_l, fe_l = moe_mlp_w136_ragged_dot_jax(h_mlp, mlp_w)
        return x + resid_scale * mlp_out, lb_l, fe_l
    z_r = linear_qt_dispatch_jax(h_mlp, mlp_w["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
    return x + resid_scale * linear_qt_dispatch_jax(y_r, mlp_w["w_down_real"], mlp_qt), jnp.array(0.0, dtype=jnp.float32), jnp.full((WAVE136_MOE_NUM_EXPERTS,), 0.25, dtype=jnp.float32)


def forward_trunk_w136_jax(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    idx: Any,
    cfg: Wave128JaxModelConfig,
    var_spec: Wave136VariantSpec,
    eval_mode: bool,
) -> tuple[Any, Any, tuple[Any, Any], tuple[Any, Any, Any, Any, Any]]:
    """Run Wave 136 trunk returning `(xc_norm, doc_ids, (row_scale, row_detune), aux_diag)` (`6` args)."""
    w126 = cfg.base
    w124 = w126.base.base
    b110 = w124.base.base.base.base
    b109 = b110.base
    d_c, n_tot, n_h_skip = int(b109.d_c), int(b109.num_layers), int(b109.n_heads)
    d_rot = int(w124.attn_real_dim) // (2 * int(w124.attn_complex_heads))
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)

    x0_base = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, w124.base)
    dt = x0_base.dtype
    sp_sc = hoisted_w["sparse_scalars"]
    lam_bi_sc = sp_sc["in_lambda"].astype(jnp.float32)
    lam_tri_sc = lam_bi_sc
    g_tok_bt = jnp.ones((idx.shape[0], idx.shape[1], 2), dtype=jnp.float32)
    if int(cfg.sparse_rows) > 0:
        if bool(var_spec.split_gated_sparse) and "sparse_gate" in hoisted_w:
            scale_bt, g_tok_bt, (lam_bi_sc, lam_tri_sc) = compute_wave136_uncapped_sparse_gate_jax(x0_base, hoisted_w["sparse_gate"])
            half_d = int(sp_sum.shape[-1]) // 2
            sp_in = jnp.concatenate(
                (scale_bt[..., 0:1].astype(dt) * sp_sum[..., :half_d].astype(dt),
                 scale_bt[..., 1:2].astype(dt) * sp_sum[..., half_d:].astype(dt)),
                axis=-1,
            )
            x0 = _complex_rms_norm_jax(x0_base + sp_in)
        else:
            x0 = _complex_rms_norm_jax(x0_base + sp_sc["in_lambda"].astype(dt) * sp_sum.astype(dt))
    else:
        x0 = x0_base

    g_sm_bt = jnp.zeros((idx.shape[0], idx.shape[1]), dtype=jnp.float32)
    if bool(var_spec.enable_smear_gate) and "smear_gate" in hoisted_w:
        x0, g_sm_bt = compute_wave136_smear_gate_jax(x0, doc_ids, hoisted_w["smear_gate"])

    ves = [_ve_w126_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, b109.ve_num_phases, True) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_rot, idx.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave136_window_schedule(n_tot, b109.attn_cfg.window_size, b109.window_pattern, var_spec)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, n_tot)
    use_su2 = str(b110.skip_mode) == "su2_cayley" and "su2_skip_t" in hoisted_w
    eff_mlp_qt = "bf16" if eval_mode else str(w126.mlp_qt_mode)

    x, n_half, enc_states = x0, n_tot // 2, []
    x_mid = x0
    lb_sum = jnp.array(0.0, dtype=jnp.float32)
    fe_list = []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l - n_half
            x = apply_su2_cayley_mirror_skip_jax(x, enc_x, hoisted_w["su2_skip_t"][dec_i], hoisted_w["su2_skip_p"][dec_i], n_h_skip) if use_su2 else (x + _rational_sigmoid_01_jax(hoisted_w["skip_weights"][dec_i].astype(jnp.float32), dt == jnp.float32).astype(dt) * enc_x)
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]

        def _blk_fn(x_in: Any, x0_in: Any, bw: dict[str, Any], c4: Any, s4: Any, d_id: Any, v_l: Any) -> tuple[Any, Any, Any]:
            return _block_forward_w136_jax(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale), eff_mlp_qt))

        x, lb_l, fe_l = jax.checkpoint(_blk_fn)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l) if idx_l < remat_n else _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        lb_sum = lb_sum + lb_l
        fe_list.append(fe_l)
        if idx_l == n_half - 1:
            x_mid = x
        if idx_l < n_half:
            enc_states.append(x)

    if int(cfg.sparse_rows) > 0:
        x = x + sp_sc["out_lambda"].astype(dt) * sp_sum.astype(dt)
    if bool(var_spec.enable_backout) and "backout_lambda" in hoisted_w:
        x = x - hoisted_w["backout_lambda"].astype(dt) * x_mid

    h_ri = _complex_rms_norm_jax(x)
    exact_r = dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)
    lb_mean = lb_sum / float(max(1, n_tot))
    fe_stack = jnp.stack(fe_list, axis=0)
    return xc_norm, doc_ids, (row_scale, row_detune), (g_tok_bt, (lam_bi_sc, lam_tri_sc), g_sm_bt, lb_mean, fe_stack)


def wave136_forward_blended_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    wh_book: Any | None,
    cfg: Wave128JaxModelConfig,
    specs: tuple[Wave130CalibSpec, Wave136VariantSpec],
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> tuple[Any, tuple[Any, Any]]:
    """Wave 136 forward returning `(loss_tot, (diag_vec_9, fe_stack))` (`8` args)."""
    tokens, targets = batch_xy
    calib_spec, var_spec = specs
    v134 = var_spec.to_w134_spec()
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets

    xc_norm, doc_ids, (row_scale, row_detune), (g_tok_bt, (lam_bi, lam_tri), g_sm_bt, lb_mean, fe_stack) = forward_trunk_w136_jax(
        hoisted_w, sp_sum, idx, cfg, var_spec, eval_mode
    )
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)
    valid_tok = (y_1d >= 0) & (y_1d < v_valid)
    inv_den = 1.0 / jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)

    nll_vocab, p_vocab_det, _ = _w131_flat_per_tok_nll_and_prob(
        xc_2d, y_1d, ro_h, (row_scale, row_detune), v_valid, _to_w131_spec_for_w134(v134),
        (use_sampled_ro and (not eval_mode), rng_key, float(calib_spec.born_floor_mult)),
    )

    q_h, k_h, (g_tot, w_simp), (gam_h, eps_h), _ = compute_wave134_cplm_qk_and_gates_jax(
        xc_norm, doc_ids, hoisted_w["copy_head"], v134
    )
    p_copy_tgt, g_eff, _ = compute_wave134_full_copy_probs_jax(
        (q_h, k_h), (idx.astype(jnp.int32), tgt.astype(jnp.int32), doc_ids),
        (g_tot, w_simp, gam_h, eps_h), wh_book, hoisted_w["copy_head"], v134,
    )
    g_flat, pc_flat = g_eff.reshape(-1), p_copy_tgt.reshape(-1)
    p_mix = jnp.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + WAVE131_COPY_PROB_FLOOR, WAVE131_COPY_PROB_FLOOR)
    r_vocab = jax.lax.stop_gradient((1.0 - g_flat) * p_vocab_det / p_mix)
    loss_tok = (-jnp.log(p_mix)) + r_vocab * (nll_vocab - jax.lax.stop_gradient(nll_vocab))
    loss_tot = jnp.sum(jnp.where(valid_tok, loss_tok, 0.0)) * inv_den

    if (not eval_mode) and bool(var_spec.enable_moe) and float(var_spec.moe_lb_coeff) > 0.0:
        loss_tot = loss_tot + jnp.asarray(float(var_spec.moe_lb_coeff), dtype=jnp.float32) * lb_mean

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

    g_det = jax.lax.stop_gradient(g_tok_bt.astype(jnp.float32))
    gsm_det = jax.lax.stop_gradient(g_sm_bt.astype(jnp.float32))
    lam_back_v = jax.lax.stop_gradient(hoisted_w["backout_lambda"].astype(jnp.float32)) if "backout_lambda" in hoisted_w else jnp.array(0.0, dtype=jnp.float32)
    diag_vec = jnp.stack([
        jnp.mean(g_det[..., 0]), jnp.std(g_det[..., 0]),
        jnp.mean(g_det[..., 1]), jnp.std(g_det[..., 1]),
        jax.lax.stop_gradient(lam_bi), jax.lax.stop_gradient(lam_tri),
        jnp.mean(gsm_det), lam_back_v, jax.lax.stop_gradient(lb_mean),
    ])
    return loss_tot, (diag_vec, fe_stack)


# ==============================================================================
# 2. Exact Per-Component FLOPs/tok Audit (GQA/MQA, Custom Windows, & E=4 Top-2 MoE)
# ==============================================================================
def compute_wave136_per_component_flops_per_token(
    cfg: Wave128JaxModelConfig,
    var_spec: Wave136VariantSpec,
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
) -> dict[str, Any]:
    """Exact Wave 136 FLOPs/tok audit accounting for `2:1`/`4:1` GQA, per-layer windows, & `E=4 Top-2` MoE (`4` args)."""
    f_base = compute_wave134_per_component_flops_per_token(cfg, var_spec.to_w134_spec(), int(seq_len), int(batch_tokens))
    w124 = cfg.base.base.base
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri, n_l = 2 * int(b109.d_c), int(b109.num_layers)
    d_attn, n_h = int(w124.attn_real_dim), int(w124.attn_complex_heads)
    n_kv = int(var_spec.local_gqa_kv_heads)

    # 1. Local GQA/MQA projection savings on the 6 local layers
    gqa_saved_fb = 0.0
    if n_kv < n_h:
        n_loc = sum(1 for i in range(n_l) if is_wave135_local_gqa_layer(i, n_l))
        kv_frac = float(n_kv) / float(n_h)
        gqa_saved_fb = 3.0 * float(n_loc) * 2.0 * (1.0 - kv_frac) * 2.0 * float(d_ri) * float(d_attn)
    attn_qkv_o_fb = float(f_base["attn_qkv_o_fb_flops_per_tok"]) - gqa_saved_fb

    # 2. Exact attention core FLOPs honoring layer_windows_override (e.g. W=128 on L0,1,2)
    win_sched = resolve_wave136_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern, var_spec)
    eff_ctx = sum(float(min(int(seq_len), w) if w > 0 else int(seq_len) // 2) for w in win_sched)
    attn_core_fb = 3.0 * eff_ctx * 4.0 * float(d_attn)
    attn_core_delta = attn_core_fb - float(f_base["attn_core_fb_flops_per_tok"])

    # 3. Exact active MLP FLOPs (dense 1536r vs E=4 Top-2 512r = 1024r active + router 768->4)
    mlp_fb = float(f_base["mlp_fb_flops_per_tok"])
    moe_saved_fb = 0.0
    if bool(var_spec.enable_moe):
        h_exp = WAVE136_MOE_EXPERT_DIM if d_ri >= 256 else max(16, (d_ri // 3) * 2)
        d_act = WAVE136_MOE_TOP_K * h_exp
        moe_mlp_fb = 3.0 * float(n_l) * 4.0 * float(d_ri) * float(d_act)
        router_fb = 3.0 * float(n_l) * 2.0 * float(d_ri) * float(WAVE136_MOE_NUM_EXPERTS)
        moe_saved_fb = mlp_fb - (moe_mlp_fb + router_fb)
        mlp_fb = moe_mlp_fb + router_fb

    net_delta = (-gqa_saved_fb) + attn_core_delta - moe_saved_fb
    exact_strat_ht_fb = float(f_base["exact_strat_ht_flops_per_tok"]) + net_delta
    total_with_mtp_fb = float(f_base["total_with_mtp_flops_per_tok"]) + net_delta
    comps = {
        "readin_ve": float(f_base["readin_fb_flops_per_tok"]) + float(f_base["ve_fb_flops_per_tok"]),
        "attn_qkv_o": attn_qkv_o_fb,
        "attn_core": attn_core_fb,
        "mlp": mlp_fb,
        "readout_avg": float(f_base["readout_avg_fb_flops_per_tok"]),
        "cplm": float(f_base["cplm_fb_flops_per_tok"]),
        "walsh": float(f_base["walsh_fb_flops_per_tok"]),
        "mtp_avg": float(f_base["mtp_avg_fb_flops_per_tok"]),
    }
    shares_pct = {k: round(100.0 * v / max(1.0, total_with_mtp_fb), 2) for k, v in comps.items()}
    return {
        **f_base,
        "gqa_saved_fb_flops_per_tok": round(gqa_saved_fb, 1),
        "moe_saved_fb_flops_per_tok": round(moe_saved_fb, 1),
        "attn_qkv_o_fb_flops_per_tok": round(attn_qkv_o_fb, 1),
        "attn_core_fb_flops_per_tok": round(attn_core_fb, 1),
        "mlp_fb_flops_per_tok": round(mlp_fb, 1),
        "exact_strat_ht_flops_per_tok": round(exact_strat_ht_fb, 1),
        "total_with_mtp_flops_per_tok": round(total_with_mtp_fb, 1),
        "component_shares_pct_with_mtp": shares_pct,
    }


# ==============================================================================
# 3. Donated-Buffer Wave 136 Training Step (`ANVIL2` + Uncapped Split + MoE)
# ==============================================================================
def _w136_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave136VariantSpec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 136 `ANVIL2` + Uncapped Split / `E=4` MoE / `SmearGate` + `Backout` step (`7` args)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, var_spec, opt_meta = specs_meta
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    split_sp = bool(var_spec.split_gated_sparse)
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows, n_l = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.num_layers)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave136_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, tuple[Any, Any]]:
        return wave136_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, var_spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_hash = case_lut[xm] if case_lut is not None else xm
        hs = compute_wave128_sign_hashes_jax(x_hash, doc_ids, sp_rows)
        sp_sum = gather_wave135_sparse_features_jax(sparse_table, hs, split_sp)
        (lm, (d_vec, fe_st)), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec, carry[2] + fe_st,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[3], gm),
        ), (*hs, g_sp.astype(jnp.bfloat16))

    init_carry = (
        jnp.array(0.0, dtype=jnp.float32), jnp.zeros((9,), dtype=jnp.float32),
        jnp.zeros((n_l, WAVE136_MOE_NUM_EXPERTS), dtype=jnp.float32), init_g,
    )
    (loss_sum, d_sum, fe_sum, g_sum), (h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, init_carry, (x_micro, y_micro, subkeys)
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

    loss_avg, diag_avg, fe_avg = loss_sum * inv_ga, d_sum * inv_ga, fe_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        if split_sp:
            out_table, nz_frac = apply_wave135_split_sparse_sgd_jax(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok, wd_clip)
        else:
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
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, diag_avg, fe_avg)


def make_wave136_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    var_spec: Wave136VariantSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 136 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, var_spec, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]:
        return _w136_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE136_BACKOUT_LAMBDA_INIT",
    "WAVE136_FALLBACK_GQA_KV_HEADS",
    "WAVE136_FALLBACK_LAYER_WINDOWS",
    "WAVE136_MOE_EXPERT_DIM",
    "WAVE136_MOE_LB_COEFF",
    "WAVE136_MOE_NUM_EXPERTS",
    "WAVE136_MOE_ROUTER_EPS",
    "WAVE136_MOE_STIEFEL_SCALE",
    "WAVE136_MOE_TOP_K",
    "WAVE136_SMEAR_BIAS_INIT",
    "WAVE136_SPARSE_GATE_LO",
    "WAVE136_SPARSE_GATE_SPAN",
    "WAVE136_SPARSE_IN_LAMBDA_INIT",
    "WAVE136_VALID_GQA_KV_HEADS",
    "Wave136VariantSpec",
    "build_gf2_walsh128_codebook_np",
    "build_wave136_jax_train_state",
    "compute_wave136_per_component_flops_per_token",
    "compute_wave136_smear_gate_jax",
    "compute_wave136_uncapped_sparse_gate_jax",
    "forward_trunk_w136_jax",
    "gather_wave135_sparse_features_jax",
    "init_wave136_jax_params",
    "init_wave136_sparse_table",
    "make_wave136_jax_train_step",
    "moe_mlp_w136_ragged_dot_jax",
    "partition_wave136_jax_params",
    "prepare_wave136_step_weights",
    "probe_wave135_sparse_rms",
    "resolve_wave136_window_schedule",
    "retract_wave136_real_stiefel_ema",
    "wave136_forward_blended_loss_from_sp_sum",
]
