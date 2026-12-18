r"""Wave 123 Pure-Quantum JAX Model Composition: Real-Quadrature `O(2 d_c)` Stiefel MLP & Zero-FLOP `BigramPhaseLift`.

When to Use This Building Block:
- Test two orthogonal compute-efficiency hypotheses on top of our `8L x 1024 (mlp=3.0)` speedrun champion
  (`EXPERIMENT_PLAN_142.md`, `Wave 123`):
  1. **Real-Quadrature `O(2 d_c)` Stiefel MLP (`mlp_mode` in `complex | real_iso_param | real_iso_flop`)**:
     Eliminates the `12 FLOPs/param` (`2x2` complex block-symmetry) tax inside `QuadKerr` MLPs—where the
     nonlinearity already acts elementwise on real quadratures `(Re psi, Im psi) in R^{2 d_c}`—by replacing
     complex `(stiefel_up_re, stiefel_up_im)` + `(w_down_re, w_down_im)` with a single real Stiefel matrix
     `stiefel_up_real` `(d_hid_real, 2 d_c)` (`W^T W = I_{2 d_c}`, optimized in `real_unitary` with exact
     tangent projection + `NS-2` polar retraction) and `w_down_real` `(2 d_c, d_hid_real)` (`real_muon` with
     cautious WD):
     - `real_iso_param`: `d_hid_real = d_hid_complex` -> identical parameter count, **`2.0x` fewer MLP FLOPs**
       (`~32%` fewer total model FLOPs/token on `8L x 1024`).
     - `real_iso_flop`: `d_hid_real = 2 * d_hid_complex` -> identical FLOPs/token, **`2.0x` MLP parameters**.
  2. **Zero-FLOP Sparse `BigramPhaseLift` (`bigram_buckets > 0`)**:
     Computes a `<BOS>`-document-isolated, overflow-free `int32` modular hash of `(tok_{t-1}, tok_t)` into an
     equatorial phase table `(bigram_buckets, bigram_phases)` (`phase` Adam bucket, `wd=0.0`, wrapped to
     `[-pi, pi]`, `INT8_DELTA == 0.0`), lifted via a small complex Stiefel unitary `lift_proj` (`complex_unitary`)
     and gated by `bigram_lambda` (`head_root`) into the Layer-0 state before `complex_rms_norm`. Combined with
     dedicated per-layer `VE` banks (`num_ve_banks = 8` on `8L`), adds `+93M` sparse parameters at `< 2%` FLOPs.

Why It Was Built & Provenance (`Wave 123` / `EXPERIMENT_PLAN_142.md` / Rule 4 & Rule 6):
- Composes frozen `src/qdlblocks_jax/wave114_speed_model.py` and `src/qdlblocks_jax/wave112_entangler_and_wy.py`
  without mutating any Wave 95–114 file (`0` forbidden ops, `0` `complex64`, exact JAX <-> CUDA parity).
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
    WAVE103_READIN_PHASES,
    WAVE103_TWO_PI,
    WAVE103_VAC_SCALE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_rms_norm_jax,
    _flatten_params,
    _int8_phase_ste_table_jax,
    _jmm,
    _leaf_to_torch_tensor,
    _np_polar_complex,
    _np_to_param,
    _packed_complex_linear_jax,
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
from qdlblocks_jax.wave109_pallas_model import (
    _rope_cos_sin_w109_jax,
    compute_wave109_analytical_flops_per_token,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
)
from qdlblocks_jax.wave112_entangler_and_wy import (
    _apply_w112_compact_wy,
    _apply_w112_entangler,
)
from qdlblocks_jax.wave114_speed_model import (
    Wave114JaxModelConfig,
    build_wave114_jax_train_state,
    init_wave114_aux_state,
    init_wave114_jax_params,
    partition_wave114_jax_params,
    prepare_wave114_step_weights,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_142.md Section 3
# ==============================================================================
WAVE123_VALID_MLP_MODES: tuple[str, ...] = ("complex", "real_iso_param", "real_iso_flop")
WAVE123_DEFAULT_MLP_MODE: str = "complex"
WAVE123_DEFAULT_BIGRAM_BUCKETS: int = 0
WAVE123_DEFAULT_BIGRAM_PHASES: int = 256
# Overflow-free int32 primes (50304 * 31337 = 1.576e9 < 2^31 - 1), coprime to 262143 = 2^18 - 1.
WAVE123_BIGRAM_HASH_P1: int = 31337
WAVE123_BIGRAM_HASH_P2: int = 19391
WAVE123_BIGRAM_LAMBDA_INIT: float = 0.10


@dataclass(frozen=True)
class Wave123JaxModelConfig:
    """Wave 123 JAX model config composing `Wave114JaxModelConfig` (`4` fields <= 8)."""

    base: Wave114JaxModelConfig = Wave114JaxModelConfig()
    mlp_mode: str = WAVE123_DEFAULT_MLP_MODE
    bigram_buckets: int = WAVE123_DEFAULT_BIGRAM_BUCKETS
    bigram_phases: int = WAVE123_DEFAULT_BIGRAM_PHASES

    def __post_init__(self) -> None:
        if str(self.mlp_mode) not in WAVE123_VALID_MLP_MODES:
            raise ValueError(f"Unsupported mlp_mode={self.mlp_mode!r}; expected {WAVE123_VALID_MLP_MODES}")
        if int(self.bigram_buckets) < 0 or int(self.bigram_buckets) == 1:
            raise ValueError(f"bigram_buckets must be 0 or >= 2, got {self.bigram_buckets}")
        if int(self.bigram_phases) <= 0:
            raise ValueError(f"bigram_phases must be > 0, got {self.bigram_phases}")


def resolve_wave123_mlp_dims(d_c: int, mlp_expansion: float, mlp_mode: str) -> tuple[int, int]:
    """Return `(d_hid_complex, d_hid_real)` with TPU 128-lane alignment."""
    raw_hid = max(16, int(round(float(d_c) * float(mlp_expansion))))
    d_hid_c = ((raw_hid + 127) // 128) * 128 if int(d_c) >= 128 else raw_hid
    if str(mlp_mode) == "real_iso_param":
        d_hid_r = d_hid_c
    elif str(mlp_mode) == "real_iso_flop":
        d_hid_r = 2 * d_hid_c
    else:
        d_hid_r = 2 * d_hid_c
    return int(d_hid_c), int(d_hid_r)


def init_wave123_aux_state(cfg: Wave123JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 123 `A2+S2` `aux_state` via Wave 114."""
    return init_wave114_aux_state(cfg.base)


def init_wave123_jax_params(cfg: Wave123JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 123 parameter pytree with optional real-quadrature MLP & `BigramPhaseLift`."""
    params = init_wave114_jax_params(cfg.base, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 123)
    b109 = cfg.base.base.base.base
    d_c, bf16 = int(b109.d_c), bool(b109.bfloat16_weights)
    mlp_mode = str(cfg.mlp_mode)

    if mlp_mode != "complex":
        _, d_hid_r = resolve_wave123_mlp_dims(d_c, float(b109.mlp_expansion), mlp_mode)
        for idx_l, blk in params["blocks"].items():
            # Ensure rows >= cols for tall real-Stiefel O(2 d_c) Parseval preservation when d_hid_r >= 2 d_c,
            # or exact orthonormal rows when d_hid_r < 2 d_c (handled symmetrically by _np_polar_real).
            w_up = _np_polar_real(d_hid_r, 2 * d_c, rng)
            blk["mlp"] = {
                "stiefel_up_real": _np_to_param(w_up, bf16),
                "w_down_real": _np_to_param(np.zeros((2 * d_c, d_hid_r), dtype=np.float32), bf16),
                "kerr_thresh": _np_to_param(np.zeros((d_hid_r,), dtype=np.float32), False),
            }
            params["blocks"][idx_l] = blk

    if int(cfg.bigram_buckets) > 0:
        b_cnt = int(cfg.bigram_buckets)
        n_ph_bi = min(int(cfg.bigram_phases), d_c)
        ur_bi, ui_bi = _np_polar_complex(d_c, n_ph_bi, rng)
        bi_phase = rng.uniform(-math.pi, math.pi, (b_cnt, n_ph_bi)).astype(np.float32)
        bi_phase[0] = 0.0
        params["read_in"] = {
            **params["read_in"],
            "bigram_readin": {
                "phase_table": {"phase_fp32": _np_to_param(bi_phase, False)},
                "lift_proj": {"weight_re": _np_to_param(ur_bi, bf16), "weight_im": _np_to_param(ui_bi, bf16)},
                "bigram_lambda": _np_to_param(np.array(WAVE123_BIGRAM_LAMBDA_INIT, dtype=np.float32), False),
            },
        }
    return params


def partition_wave123_jax_params(params: dict[str, Any], cfg: Wave123JaxModelConfig) -> dict[str, str]:
    """Partition Wave 123 leaves (`stiefel_up_real` -> `real_unitary`, `w_down_real` -> `real_muon`, `bigram_lambda` -> `head_root`)."""
    buckets = partition_wave114_jax_params(params, wy_mode=cfg.base.base.wy_mode, gate_mode=cfg.base.gate_mode)
    flat = _flatten_params(params)
    for p, arr in flat.items():
        low = p.lower()
        shp = tuple(int(s) for s in arr.shape)
        if low.endswith(".mlp.stiefel_up_real") and len(shp) == 2:
            buckets[p] = "real_unitary"
        elif low.endswith(".mlp.w_down_real") and len(shp) == 2:
            buckets[p] = "real_muon"
        elif low.endswith(".bigram_lambda"):
            buckets[p] = "head_root"
    return buckets


def build_wave123_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave123JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 123 optimizer state & metadata matching exact Wave 123 bucket routing."""
    opt_state, opt_meta = build_wave114_jax_train_state(params, model_cfg.base, opt_cfg)
    new_buckets = partition_wave123_jax_params(params, model_cfg)
    old_buckets = opt_meta["buckets"]
    muon_bkts = {"complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"}
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    adam_m = dict(opt_state["adam_m"])
    adam_v = dict(opt_state["adam_v"])
    for p, b_new in new_buckets.items():
        b_old = old_buckets.get(p)
        if b_new == b_old:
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
                adam_m[p] = z
                adam_v[p] = z
    new_opt_state = {
        "step": opt_state["step"],
        "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf,
        "adam_m": adam_m,
        "adam_v": adam_v,
    }
    new_opt_meta = {**opt_meta, "buckets": new_buckets}
    return new_opt_state, new_opt_meta


def prepare_wave123_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave123JaxModelConfig,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 123 step weights (Wave 114 base + real-quadrature MLP + `BigramPhaseLift`)."""
    b109 = cfg.base.base.base.base
    work_dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
    use_ste = bool(b109.readout_cfg.enable_int8_ste) and (not bool(eval_mode))

    if str(cfg.mlp_mode) == "complex":
        hoisted = prepare_wave114_step_weights(params, aux_state, cfg.base, eval_mode=eval_mode)
    else:
        # Temporarily present dummy complex MLP leaves to reuse frozen Wave 114 hoisting cleanly.
        d_c = int(b109.d_c)
        dummy_mlp = {
            "stiefel_up_re": jnp.zeros((1, 1), dtype=work_dt),
            "stiefel_up_im": jnp.zeros((1, 1), dtype=work_dt),
            "w_down_re": jnp.zeros((1, 1), dtype=work_dt),
            "w_down_im": jnp.zeros((1, 1), dtype=work_dt),
            "kerr_thresh": jnp.zeros((2,), dtype=jnp.float32),
        }
        proxy_blocks = {k: {**blk, "mlp": dummy_mlp} for k, blk in params["blocks"].items()}
        hoisted = prepare_wave114_step_weights({**params, "blocks": proxy_blocks}, aux_state, cfg.base, eval_mode=eval_mode)
        new_blocks: dict[str, Any] = {}
        for b_k, blk_w in hoisted["blocks"].items():
            raw_mlp = params["blocks"][b_k]["mlp"]
            b_copy = dict(blk_w)
            b_copy.pop("mlp_up_blk", None)
            b_copy.pop("mlp_dn_blk", None)
            d_hid_r = int(raw_mlp["stiefel_up_real"].shape[0])
            f_scale = math.sqrt(float(d_hid_r) / float(max(1, 2 * d_c)))
            b_copy["mlp"] = {
                "stiefel_up_real": (raw_mlp["stiefel_up_real"].astype(jnp.float32) * f_scale).astype(work_dt),
                "w_down_real": raw_mlp["w_down_real"].astype(work_dt),
                "kerr_thresh": raw_mlp["kerr_thresh"],
            }
            new_blocks[b_k] = b_copy
        hoisted = {**hoisted, "blocks": new_blocks}
        _ = d_c

    if int(cfg.bigram_buckets) > 0 and "bigram_readin" in params["read_in"]:
        br = params["read_in"]["bigram_readin"]
        bi_ph = _int8_phase_ste_table_jax(br["phase_table"]["phase_fp32"]) if use_ste else br["phase_table"]["phase_fp32"]
        hoisted["read_in"] = {
            **hoisted["read_in"],
            "bigram_readin": {
                "phase_table": {"phase_fp32": bi_ph},
                "lift_proj": {
                    "weight_re": br["lift_proj"]["weight_re"].astype(work_dt),
                    "weight_im": br["lift_proj"]["weight_im"].astype(work_dt),
                },
                "bigram_lambda": br["bigram_lambda"],
            },
        }
    return hoisted


def _compute_bigram_hash_idx_jax(idx: Any, doc_ids: Any, bigram_buckets: int) -> tuple[Any, Any]:
    """Compute `<BOS>`-isolated, overflow-free `int32` bigram bucket index `(h_bi, valid_mask)`."""
    idx_i32 = idx.astype(jnp.int32)
    prev_tok = jnp.concatenate((jnp.zeros_like(idx_i32[:, :1]), idx_i32[:, :-1]), axis=1)
    same_doc = jnp.concatenate(
        (jnp.zeros((idx_i32.shape[0], 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]),
        axis=1,
    )
    mod_n = int(bigram_buckets) - 1
    raw_h = jnp.bitwise_xor(prev_tok * WAVE123_BIGRAM_HASH_P1, idx_i32 * WAVE123_BIGRAM_HASH_P2)
    h_bi = jnp.where(same_doc, jnp.remainder(raw_h, mod_n) + 1, jnp.zeros_like(idx_i32))
    return h_bi, same_doc


def _readin_w123_forward_jax(ri_p: dict[str, Any], idx: Any, doc_ids: Any, cfg: Wave123JaxModelConfig) -> Any:
    """Wave 123 Layer-0 read-in: `fat_readin` + optional `<BOS>`-isolated `BigramPhaseLift` + `smear`."""
    d_c = int(cfg.base.base.base.base.d_c)
    fr = ri_p["fat_readin"]
    dt = fr["lift_proj"]["weight_re"].dtype
    n_ph = min(WAVE103_READIN_PHASES, d_c)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = fr["phase_table"]["phase_fp32"][idx]
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    x_ri = _packed_complex_linear_jax(cs, fr["lift_proj"])

    if int(cfg.bigram_buckets) > 0 and "bigram_readin" in ri_p:
        br = ri_p["bigram_readin"]
        h_bi, same_doc = _compute_bigram_hash_idx_jax(idx, doc_ids, int(cfg.bigram_buckets))
        phi_bi = br["phase_table"]["phase_fp32"][h_bi]
        n_ph_bi = int(phi_bi.shape[-1])
        bi_scale = 1.0 / math.sqrt(float(max(1, n_ph_bi)))
        cs_bi = jnp.concatenate((jnp.cos(phi_bi) * bi_scale, jnp.sin(phi_bi) * bi_scale), axis=-1).astype(dt)
        bi_vec = _packed_complex_linear_jax(cs_bi, br["lift_proj"])
        bi_gate = (br["bigram_lambda"].astype(jnp.float32) * same_doc[:, :, None].astype(jnp.float32)).astype(dt)
        x_ri = x_ri + bi_gate * bi_vec

    if idx.shape[1] > 1:
        smear_ch = min(16, 2 * d_c)
        g_raw = _jmm(x_ri[:, 1:, :smear_ch].astype(fr["smear_gate"]["weight"].dtype), fr["smear_gate"]["weight"].T)
        g_rat = fr["smear_lambda"].astype(jnp.float32) * _rational_sigmoid_01_jax(g_raw, dt == jnp.float32)
        g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1])[:, :, None].astype(jnp.float32)
        x_ri = jnp.concatenate((x_ri[:, :1], x_ri[:, 1:] + g_rat.astype(dt) * x_ri[:, :-1]), axis=1)
    return _complex_rms_norm_jax(x_ri)


def _block_forward_w123_from_hoisted(
    x: Any,
    x0: Any,
    blk_w: dict[str, Any],
    ctx: tuple[Any, Any, Any, Any],
    cfg: Wave123JaxModelConfig,
    layer_cfg: tuple[int, float],
) -> Any:
    """Single Wave 123 block forward (`p2_p4` attn + Compact-WY + entangler + complex or `O(2 d_c)` MLP, `6` args <= 8)."""
    w112_cfg = cfg.base.base
    b109 = w112_cfg.base.base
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
        x = _apply_w112_compact_wy(x, blk_w, doc_ids, w112_cfg, use_2x2)
    x = _apply_w112_entangler(x, blk_w, w112_cfg, resid_scale)

    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    if str(cfg.mlp_mode) == "complex":
        z_ri = _tag(_jmm(h_mlp, blk_w["mlp_up_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]}))
        d_hid, kt = z_ri.shape[-1] // 2, mlp_w["kerr_thresh"]
        y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
        mlp_out = _tag(_jmm(y_ri, blk_w["mlp_dn_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]}))
    else:
        z_r = _tag(_jmm(h_mlp, mlp_w["stiefel_up_real"].T).astype(dt))
        y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
        mlp_out = _tag(_jmm(y_r, mlp_w["w_down_real"].T).astype(dt))
    return x + resid_scale * mlp_out


def wave123_forward_features_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, cfg: Wave123JaxModelConfig
) -> tuple[Any, Any]:
    """Compute final normalized Wave 123 trunk features `(B, T, 2*d_c)` and `doc_ids` (`3` args <= 8)."""
    b110 = cfg.base.base.base
    b109 = b110.base
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(b109.d_c), int(b109.n_heads), int(b109.num_layers)
    doc_ids = jnp.cumsum((idx == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_w123_forward_jax(hoisted_w["read_in"], idx, doc_ids, cfg)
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
            return _block_forward_w123_from_hoisted(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(b109.resid_scale)))

        if idx_l < remat_n:
            ck_pol = (
                jax.checkpoint_policies.save_only_these_names("dots_attn")
                if use_dots_pol
                else jax.checkpoint_policies.nothing_saveable
            )
            x = jax.checkpoint(_blk_fn, policy=ck_pol)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        else:
            x = _blk_fn(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x), doc_ids


def wave123_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave123JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
    mtp_weight_override: Any | None = None,
) -> Any:
    """Compute scalar Wave 123 CE + optional `<BOS>`-isolated `t+2` MTP loss (`8` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 123 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri, doc_ids = wave123_forward_features_from_hoisted(hoisted_w, idx, cfg)

    b110 = cfg.base.base.base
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


def _w123_train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave123JaxModelConfig,
    opt_meta: dict[str, Any],
    cap_k: int,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 123 hoisted-VJP grad-accum + Riemannian Stiefel Muon + AdamW step (`8` args <= 8)."""
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_mult = ss if ss.ndim == 0 else ss[0]
    mtp_w_eff = None if ss.ndim == 0 else ss[1]
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave123_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave123_forward_loss_from_hoisted(
                hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True, mtp_weight_override=mtp_w_eff
            )
        return (
            wave123_forward_loss_from_hoisted(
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
        elif bkt == "povm":
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta["povm"], 0.0
        elif bkt == "scalar":
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta["scalar"], 0.0
        elif bkt == "coinc":
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta["coinc"], 0.0
        elif bkt == "attn_gamma":
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta["attn_gamma"], 0.0
        else:
            lr_leaf, wd_leaf = lr_mult * other_s * beta_mult * opt_meta["beta"], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(
            new_leaves[idx_i], grad_leaves[idx_i], (new_adam_m[p], new_adam_v[p]), step_f, lr_leaf, (wd_leaf, wd_mode)
        )
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    cand_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    cand_opt = {"step": step_i, "skipped_steps": opt_state["skipped_steps"], "muon_buf": new_muon, "adam_m": new_adam_m, "adam_v": new_adam_v}
    loss_avg = loss_sum * inv_ga
    step_ok = grads_finite & jnp.isfinite(loss_avg)
    out_params = jax.tree_util.tree_map(lambda nw, old: jnp.where(step_ok, nw, old), cand_params, params)
    out_opt = {
        "step": jnp.where(step_ok, cand_opt["step"], opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(step_ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda nw, old: jnp.where(step_ok, nw, old), cand_opt["muon_buf"], opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda nw, old: jnp.where(step_ok, nw, old), cand_opt["adam_m"], opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda nw, old: jnp.where(step_ok, nw, old), cand_opt["adam_v"], opt_state["adam_v"]),
    }
    xc_cap = xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16)
    return out_params, out_opt, loss_avg, xc_cap


def make_wave123_jax_train_step(
    model_cfg: Wave123JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0
) -> Any:
    """Compile a single donated-buffer `jax.jit` Wave 123 training step (`3` args <= 8)."""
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
        return _w123_train_step_core(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, step_scalars), model_cfg, opt_meta, cap_k
        )

    return _step


def compute_wave123_analytical_flops_per_token(
    cfg: Wave123JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact Wave 123 analytical active & model FLOPs/token (accounting for real MLP & `BigramPhaseLift`)."""
    b109 = cfg.base.base.base.base
    base = compute_wave109_analytical_flops_per_token(b109, int(seq_len), int(batch_tokens))
    d_c, n_l = int(b109.d_c), int(b109.num_layers)
    d_hid_c, d_hid_r = resolve_wave123_mlp_dims(d_c, float(b109.mlp_expansion), str(cfg.mlp_mode))

    # Complex MLP fwd FLOPs/layer = 2 * (8 * d_c * d_hid_c) = 16 * d_c * d_hid_c (up + down, 4 real GEMMs each).
    # Real-quadrature MLP fwd FLOPs/layer = 2 * (2 * (2 d_c) * d_hid_r) = 8 * d_c * d_hid_r.
    old_mlp_fwd = float(n_l) * 16.0 * float(d_c * d_hid_c)
    new_mlp_fwd = old_mlp_fwd if str(cfg.mlp_mode) == "complex" else (float(n_l) * 8.0 * float(d_c * d_hid_r))

    bi_fwd = 0.0
    if int(cfg.bigram_buckets) > 0:
        n_ph_bi = min(int(cfg.bigram_phases), d_c)
        bi_fwd = 8.0 * float(n_ph_bi * d_c)

    delta_fwd = (new_mlp_fwd - old_mlp_fwd) + bi_fwd
    return {
        **base,
        "model_flops_per_tok": max(1.0, float(base["model_flops_per_tok"]) + 3.0 * delta_fwd),
        "executed_flops_per_tok": max(1.0, float(base["executed_flops_per_tok"]) + 3.0 * delta_fwd),
        "mlp_fwd_flops_per_tok": new_mlp_fwd,
        "bigram_fwd_flops_per_tok": bi_fwd,
    }


def retract_wave123_real_stiefel_ema(params: dict[str, Any]) -> dict[str, Any]:
    """Project exported `blocks.*.mlp.stiefel_up_real` EMA leaves cleanly onto the real Stiefel manifold."""
    flat = _flatten_params(params)
    changed = False
    for k, v in list(flat.items()):
        if k.lower().endswith(".mlp.stiefel_up_real"):
            t_in = _leaf_to_torch_tensor(v)
            want_bf16 = t_in.dtype == torch.bfloat16
            arr = t_in.float().numpy()
            if arr.ndim == 2:
                q = _polar_retract_real_np(arr) if arr.shape[0] >= arr.shape[1] else _polar_retract_real_np(arr.T).T
                t_out = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
                flat[k] = _torch_tensor_to_leaf(t_out.to(torch.bfloat16) if want_bf16 else t_out)
                changed = True
    return _unflatten_params(flat) if changed else params


def save_wave123_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave123JaxModelConfig, path: Path | str, aux_state: dict[str, Any] | None = None
) -> Path:
    """Atomically save Wave 123 checkpoint as `.pt` embedding `mlp_mode`, `bigram_buckets`, & `bigram_phases`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux_state is not None:
        for k, v in aux_state.items():
            sd[f"readout.aux_{k}"] = _leaf_to_torch_tensor(v)
    b109 = cfg.base.base.base.base
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(b109.d_c)
    cfg_dict["num_heads"] = int(b109.n_heads)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"arch": "wave123_quadrature_sparse_quantum_gpt", "cfg": cfg_dict, "state_dict": sd}, tmp_p)
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "WAVE123_BIGRAM_HASH_P1",
    "WAVE123_BIGRAM_HASH_P2",
    "WAVE123_BIGRAM_LAMBDA_INIT",
    "WAVE123_DEFAULT_BIGRAM_BUCKETS",
    "WAVE123_DEFAULT_BIGRAM_PHASES",
    "WAVE123_DEFAULT_MLP_MODE",
    "WAVE123_VALID_MLP_MODES",
    "Wave123JaxModelConfig",
    "build_wave123_jax_train_state",
    "compute_wave123_analytical_flops_per_token",
    "init_wave123_aux_state",
    "init_wave123_jax_params",
    "make_wave123_jax_train_step",
    "partition_wave123_jax_params",
    "prepare_wave123_step_weights",
    "resolve_wave123_mlp_dims",
    "retract_wave123_real_stiefel_ema",
    "save_wave123_checkpoint_as_torch_pt",
    "wave123_forward_features_from_hoisted",
    "wave123_forward_loss_from_hoisted",
]
