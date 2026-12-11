r"""Wave 109 Pure-Quantum JAX/Pallas Model: Flag-Free `8L×768` + `p2_p4` + Configurable `rope_base` & Bipartite.

When to Use This Building Block:
- Use `Wave109JaxModelConfig`, `Wave109JaxReadoutConfig`, `init_wave109_jax_params`,
  `prepare_wave109_step_weights`, `wave109_forward_features_from_hoisted`, and
  `wave109_forward_loss_from_hoisted` for Wave 109 (`EXPERIMENT_PLAN_129.md`) Track B Tier-1
  (`250M`-token ablations + `8L×768` MQAR-32 diagnostics) and Track A (`8L×768`, `2.86B–3.21B`).

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Composes Wave 108's single-sort batched MXU `A2+S2` readout (`wave108_fused_a2s2_loss_jax`),
  Wave 103's bipartite / Compact-WY primitives, and Wave 109's `w = s^2 + gamma_h * s^4` Pallas/JAX
  attention into a clean, flag-free module without mutating frozen Waves 95–108:
  1. Hoists per-head `gamma_h = g_raw^2 >= 0` (`g_raw = 0.1` init -> `gamma_h = 0.01`) and passes
     configurable `rope_base` (`1024.0` baseline vs `4096.0–10000.0` Arm b) to RoPE.
  2. Supports both `3×(16×16)` (`bipartite_mat_dim=0/16`) and `1×(32×32)` (`bipartite_mat_dim=32`
     with `in_proj`/`out_proj`) at `d_c = 768`, explicit `resid_scale` (`0.354` vs `0.289`), and
     `n_heads ∈ {8, 12, 16}` for `8L×768` `31.93% MQAR-32` root-cause diagnosis.
  3. Supports progressive sliding-window patterns (`3:1` vs `1:1`) without changing the parameter
     PyTree across stages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_COMPACT_WY_HEAD_DIM,
    wave103_pallas_bipartite_32x32,
    wave103_pallas_compact_wy_householder,
)
from .wave103_pallas_quantum_gpt import (
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_BETA_FLOOR_FRAC,
    WAVE103_BETA_SLOPE_SCALE,
    WAVE103_BIPARTITE_CTRL_PHI_STD,
    WAVE103_BIPARTITE_GATE_INIT,
    WAVE103_BIPARTITE_PSWAP_INIT,
    WAVE103_BOS_TOKEN_ID,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_MLP_DENSE_EXPANSION,
    WAVE103_NORM_EPS,
    WAVE103_NUM_VE_BANKS,
    WAVE103_POVM_WEIGHT_FLOOR,
    WAVE103_ROPE_BASE,
    WAVE103_VAC_SCALE,
    WAVE103_VALID_VOCAB_SIZE,
    WAVE103_VE_PHASES,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_linear_split_jax,
    _complex_rms_norm_jax,
    _flatten_params,
    _init_packed_linear,
    _int8_phase_ste_table_jax,
    _jmm,
    _leaf_to_torch_tensor,
    _np_polar_complex,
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
    count_wave103_parameter_breakdown,
)
from .wave104_sharpening_and_model import (
    _resolve_layer_remat_count,
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
)
from .wave105_a2s2_and_capped_beta import (
    WAVE104_A2_BETA_FINE_SCALE_MAX,
    WAVE104_A2_BETA_FINE_SCALE_MIN,
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_READOUT_CHUNK_TOKENS,
    compute_capped_beta_eff_jax,
)
from .wave106_muon_lr_and_a2s2 import (
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxReadoutConfig,
    compute_wave106_analytical_flops_per_token,
    init_wave106_aux_state,
    init_wave106_jax_params,
)
from .wave108_fused_a2s2_and_schedules import (
    _hoist_trunk_weights_direct,
    wave108_fused_a2s2_loss_jax,
)
from .wave109_pallas_kernels import (
    WAVE109_BORN_EPS,
    WAVE109_GAMMA_RAW_INIT,
    Wave109BornAttnConfig,
    resolve_wave109_window_schedule,
    wave109_pallas_flash_born_attention,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_SELECTED_LAYERS: int = 8
WAVE109_SELECTED_D_C: int = 768
WAVE109_SELECTED_N_HEADS: int = 12
WAVE109_8L_RESID_SCALE: float = 1.0 / math.sqrt(8.0)
WAVE109_12L_RESID_SCALE: float = 1.0 / math.sqrt(12.0)
WAVE109_DEFAULT_ROPE_BASE: float = WAVE103_ROPE_BASE
WAVE109_DEFAULT_WINDOW_SIZE: int = 256
WAVE109_DEFAULT_WINDOW_PATTERN: str = "3:1"
WAVE109_DEFAULT_GAMMA_RAW_INIT: float = WAVE109_GAMMA_RAW_INIT


@dataclass(frozen=True)
class Wave109JaxReadoutConfig:
    """Wave 109 flag-free `A2+S2` readout config (`d_tail = d_c` default)."""

    readout_mode: str = "a2_s2"
    d_model_ri: int = 2 * WAVE109_SELECTED_D_C
    vocab_size: int = WAVE103_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE103_ALT_VOCAB_PAD
    chunk_tokens: int = WAVE105_READOUT_CHUNK_TOKENS
    head_vocab: int = WAVE105_A2_HEAD_VOCAB
    num_clusters: int = WAVE105_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE105_A2_CLUSTER_CAP
    tail_dim: int = WAVE109_SELECTED_D_C
    bucket_tok_cap: int = 512
    coinc_max: float = WAVE106_S2_COINC_ROOT_MAX
    coinc_fine_max: float = WAVE106_A2_COINC_FINE_MAX
    beta_max: float = WAVE106_BETA_MAX
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False
    w_eff_transposed_layout: bool = True

    def to_w106_ro_cfg(self) -> Wave106JaxReadoutConfig:
        """Convert to compatible `Wave106JaxReadoutConfig` for shared `A2+S2` loss."""
        return Wave106JaxReadoutConfig(
            readout_mode=str(self.readout_mode),
            d_model_ri=int(self.d_model_ri),
            vocab_size=int(self.vocab_size),
            vocab_pad=int(self.vocab_pad),
            chunk_tokens=int(self.chunk_tokens),
            head_vocab=int(self.head_vocab),
            num_clusters=int(self.num_clusters),
            cluster_cap=int(self.cluster_cap),
            tail_dim=int(self.tail_dim),
            bucket_tok_cap=int(self.bucket_tok_cap),
            coinc_max=float(self.coinc_max),
            coinc_fine_max=float(self.coinc_fine_max),
            beta_max=float(self.beta_max),
            beta_floor_ratio=float(self.beta_floor_ratio),
            beta_slope=float(self.beta_slope),
            enable_int8_ste=bool(self.enable_int8_ste),
            w_eff_transposed_layout=bool(self.w_eff_transposed_layout),
        )


@dataclass(frozen=True)
class Wave109JaxModelConfig:
    """Wave 109 flag-free model config supporting `8L×768`, `p2_p4`, `rope_base`, & MQAR variants."""

    d_c: int = WAVE109_SELECTED_D_C
    n_heads: int = WAVE109_SELECTED_N_HEADS
    num_layers: int = WAVE109_SELECTED_LAYERS
    mlp_expansion: float = WAVE103_MLP_DENSE_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = 0
    ve_num_phases: int = WAVE103_VE_PHASES
    num_ve_banks: int = WAVE103_NUM_VE_BANKS
    bos_token_id: int = WAVE103_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "none"
    gemm_layout: str = "split_4gemm"
    resid_scale: float = WAVE109_8L_RESID_SCALE
    rope_base: float = WAVE109_DEFAULT_ROPE_BASE
    window_pattern: str = WAVE109_DEFAULT_WINDOW_PATTERN
    gamma_raw_init: float = WAVE109_DEFAULT_GAMMA_RAW_INIT
    attn_cfg: Wave109BornAttnConfig = field(
        default_factory=lambda: Wave109BornAttnConfig(window_size=WAVE109_DEFAULT_WINDOW_SIZE)
    )
    readout_cfg: Wave109JaxReadoutConfig = field(default_factory=Wave109JaxReadoutConfig)

    def to_w106_cfg(self) -> Wave106JaxModelConfig:
        """Convert to compatible `Wave106JaxModelConfig` for shared FLOPs/aux-state builders."""
        from .wave103_pallas_kernels import Wave103BornAttnConfig

        b_dim = int(self.bipartite_mat_dim)
        if int(self.d_c) != 1024 and b_dim == 32:
            b_dim = 0
        return Wave106JaxModelConfig(
            d_c=int(self.d_c),
            n_heads=int(self.n_heads),
            num_layers=int(self.num_layers),
            mlp_expansion=float(self.mlp_expansion),
            max_seq_len=int(self.max_seq_len),
            bipartite_mat_dim=b_dim,
            ve_num_phases=int(self.ve_num_phases),
            num_ve_banks=int(self.num_ve_banks),
            bos_token_id=int(self.bos_token_id),
            bfloat16_weights=bool(self.bfloat16_weights),
            remat_policy=str(self.remat_policy),
            gemm_layout=str(self.gemm_layout),
            resid_scale=float(self.resid_scale),
            attn_cfg=Wave103BornAttnConfig(
                window_size=int(self.attn_cfg.window_size),
                vac_eps=float(self.attn_cfg.vac_eps),
                block_q=int(self.attn_cfg.block_q),
                block_k=int(self.attn_cfg.block_k),
                use_pallas=bool(self.attn_cfg.use_pallas),
            ),
            readout_cfg=self.readout_cfg.to_w106_ro_cfg(),
        )


def resolve_wave109_bipartite_layout(d_c: int, mat_dim_req: int = 0) -> tuple[int, int]:
    """Resolve `(mat_dim, num_mat_heads)` allowing `3×(16×16)` or `1×(32×32)` at `d_c=768`."""
    d_int, req = int(d_c), int(mat_dim_req)
    if req in (16, 32, 8, 4, 2):
        n_mat = max(1, d_int // (req * req))
        return req, n_mat
    cands = (32,) if d_int == 1024 else (16, 8, 4, 2)
    canon = next(((c, d_int // (c * c)) for c in cands if d_int % (c * c) == 0), None)
    if canon is None:
        return (16, max(1, d_int // 256))
    return canon


def init_wave109_aux_state(cfg: Wave109JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 109 `A2+S2` `aux_state` cleanly via `init_wave106_aux_state`."""
    return init_wave106_aux_state(cfg.to_w106_cfg())


def init_wave109_jax_params(cfg: Wave109JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 109 parameter pytree with `attn_gamma_raw` & flexible bipartite layout."""
    params = init_wave106_jax_params(cfg.to_w106_cfg(), seed=int(seed))
    rng = np.random.default_rng(int(seed) + 109)
    d_c, n_h, bf16 = int(cfg.d_c), int(cfg.n_heads), bool(cfg.bfloat16_weights)
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim

    for idx_l, blk in params["blocks"].items():
        if str(cfg.attn_cfg.attn_mode) == "p2_p4":
            blk["attn_gamma_raw"] = _np_to_param(
                np.full((n_h,), float(cfg.gamma_raw_init), dtype=np.float32), False
            )
        cur_mat_dim = int(np.asarray(blk["entangler"]["u_a_re"]).shape[-1])
        cur_num_mat = int(np.asarray(blk["entangler"]["u_a_re"]).shape[0])
        if cur_mat_dim != mat_dim or cur_num_mat != num_mat_h:
            ab_p = [(_np_polar_complex(mat_dim, mat_dim, rng), _np_polar_complex(mat_dim, mat_dim, rng)) for _ in range(num_mat_h)]
            ent: dict[str, Any] = {
                "u_a_re": _np_to_param(np.stack([p[0][0] for p in ab_p], 0), bf16),
                "u_a_im": _np_to_param(np.stack([p[0][1] for p in ab_p], 0), bf16),
                "u_b_re": _np_to_param(np.stack([p[1][0] for p in ab_p], 0), bf16),
                "u_b_im": _np_to_param(np.stack([p[1][1] for p in ab_p], 0), bf16),
                "pswap_theta": _np_to_param(np.full((num_mat_h,), WAVE103_BIPARTITE_PSWAP_INIT, dtype=np.float32), False),
                "ctrl_phi": _np_to_param(
                    rng.uniform(-WAVE103_BIPARTITE_CTRL_PHI_STD, WAVE103_BIPARTITE_CTRL_PHI_STD, (num_mat_h, mat_dim, mat_dim)).astype(np.float32),
                    False,
                ),
                "gate_raw": _np_to_param(np.array(WAVE103_BIPARTITE_GATE_INIT, dtype=np.float32), False),
            }
            if flat_mat != d_c:
                ent["in_proj"] = _init_packed_linear(d_c, flat_mat, rng, zero_init=False, bf16=bf16)
                ent["out_proj"] = _init_packed_linear(flat_mat, d_c, rng, zero_init=False, bf16=bf16)
            blk["entangler"] = ent
            params["blocks"][idx_l] = blk
    return params


def count_wave109_parameter_breakdown(params: dict[str, Any], aux_state: dict[str, Any] | None = None) -> dict[str, int]:
    """Count total, trunk, readout, and phase-table parameters (`0` JAX required)."""
    return count_wave103_parameter_breakdown(params, aux_state)


def compute_wave109_analytical_flops_per_token(
    cfg: Wave109JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    """Compute exact Wave 109 analytical active & total FLOPs/token."""
    return compute_wave106_analytical_flops_per_token(cfg.to_w106_cfg(), int(seq_len), int(batch_tokens))


def _positive_povm_weights_w109(theta: Any, mask: Any) -> Any:
    th = theta.astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    return (hp * hp + WAVE103_POVM_WEIGHT_FLOOR) * mask


def prepare_wave109_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave109JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist Wave 109 trunk + `gamma_h = g_raw^2` + `A2+S2` readout weights once per step."""
    rc = cfg.readout_cfg
    if aux_state is None or "slot_mask" not in aux_state:
        raise ValueError("Wave 109 A2+S2 requires aux_state['slot_mask'].")
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not bool(eval_mode))
    w106_cfg = cfg.to_w106_cfg()
    hoisted = _hoist_trunk_weights_direct(params, w106_cfg, use_ste=use_ste)

    for b_k, blk_p in params["blocks"].items():
        if str(cfg.attn_cfg.attn_mode) == "p2_p4" and "attn_gamma_raw" in blk_p:
            g_raw = blk_p["attn_gamma_raw"].astype(jnp.float32)
            hoisted["blocks"][b_k]["attn_gamma"] = g_raw * g_raw
        else:
            hoisted["blocks"][b_k]["attn_gamma"] = jnp.zeros((int(cfg.n_heads),), dtype=jnp.float32)

    ro_p = params["readout"]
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
    w_root_pos = _positive_povm_weights_w109(ro_p["povm_theta_root"], jnp.ones((v_root,), dtype=jnp.float32))
    w_fine_pos = _positive_povm_weights_w109(ro_p["povm_theta_fine"], slot_mask)
    beta_eff = compute_capped_beta_eff_jax(
        ro_p["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
    )
    bf_raw = ro_p["beta_fine_raw"].astype(jnp.float32)
    bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (
        WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN
    ) * _rational_sigmoid_01_jax(bf_raw, exact_r)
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


def _rope_cos_sin_w109_jax(head_dim: int, seq_len: int, dt: Any, rope_base: float) -> tuple[Any, Any]:
    rot_dims = max(1, head_dim // 2)
    rot_freq = 1.0 / (float(rope_base) ** (jnp.arange(rot_dims, dtype=jnp.float32) / float(rot_dims)))
    inv_freq = jnp.concatenate((rot_freq, jnp.zeros((head_dim - rot_dims,), dtype=jnp.float32)), axis=0)
    ang = jnp.arange(seq_len, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    return jnp.cos(ang).astype(dt)[None, None, :, :], jnp.sin(ang).astype(dt)[None, None, :, :]


def _block_forward_w109_from_hoisted(
    x_ri: Any,
    x0_ri: Any,
    blk_w: dict[str, Any],
    attn_aux: tuple[Any, Any, Any, Any],
    cfg: Wave109JaxModelConfig,
    meta: tuple[int, float],
) -> Any:
    """Execute one Wave 109 block with `w = s^2 + gamma_h * s^4` Born attention (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
    window_size, resid_scale = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, dt = int(cfg.d_c), int(cfg.n_heads), x_ri.dtype
    d_h, gate_ch = d_c // n_h, min(16, 2 * d_c)
    pol = str(cfg.remat_policy).strip().lower()
    use_2x2 = "qkv_blk" in blk_w

    def _tag(t: Any) -> Any:
        if HAS_JAX and pol.startswith("dots_attn"):
            return jax.ad_checkpoint.checkpoint_name(t, "dots_attn")
        return t

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _complex_rms_norm_jax(x)
    qkv_ri = _tag(_jmm(h, blk_w["qkv_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h, blk_w["qkv_proj"]))
    qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
    qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
    q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

    if ve_ri is not None and "ve_gate" in blk_w and "sa_lambdas" in blk_w:
        vg = (
            2.0
            * _rational_sigmoid_01_jax(
                _jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T),
                dt == jnp.float32,
            )
        )[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v_re = s0 * v_re + s1 * (ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
        v_im = s0 * v_im + s1 * (ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

    q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(q_re, 1, 2), jnp.swapaxes(q_im, 1, 2))
    k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(k_re, 1, 2), jnp.swapaxes(k_im, 1, 2))
    v_re, v_im = jnp.swapaxes(v_re, 1, 2), jnp.swapaxes(v_im, 1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    if window_size == 0 and seq_t > 1:
        k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)

    qk_scale = float(d_h) ** 0.25
    vr = blk_w["vac_raw"].astype(jnp.float32)
    vac_floor = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    a_cfg = Wave109BornAttnConfig(
        window_size=int(window_size),
        vac_eps=float(cfg.attn_cfg.vac_eps),
        block_q=min(int(cfg.attn_cfg.block_q), max(8, seq_t)),
        block_k=min(int(cfg.attn_cfg.block_k), max(8, seq_t)),
        use_pallas=bool(cfg.attn_cfg.use_pallas),
        attn_mode=str(cfg.attn_cfg.attn_mode),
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

    ag = (
        2.0
        * _rational_sigmoid_01_jax(
            _jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T),
            dt == jnp.float32,
        )
    )[..., None].astype(dt)
    o_ri_f = jnp.concatenate(
        ((jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c), (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c)),
        axis=-1,
    )
    out_attn = _tag(_jmm(o_ri_f, blk_w["out_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(o_ri_f, blk_w["out_proj"]))
    x = x + resid_scale * out_attn

    if "compact_wy" in blk_w:
        wy_p = blk_w["compact_wy"]
        d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        k_ri = _tag(_jmm(x, blk_w["wy_k_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(x, wy_p["proj_k"]))
        v_r_wy, v_i_wy = _complex_head_unit_norm_jax(
            jnp.swapaxes(k_ri[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
            jnp.swapaxes(k_ri[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        )
        g_raw = _jmm(x.astype(wy_p["alpha_gate_proj"]["weight"].dtype), wy_p["alpha_gate_proj"]["weight"].T)
        alpha = jnp.swapaxes(wy_p["theta_wy"].astype(jnp.float32)[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).astype(dt), ((-2.0 * alpha) / den_wy).astype(dt)
        y_re_wy, y_im_wy = wave103_pallas_compact_wy_householder(
            jnp.swapaxes(x[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
            jnp.swapaxes(x[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
            v_r_wy, v_i_wy, tau_re, tau_im, doc_ids, use_pallas=cfg.attn_cfg.use_pallas,
        )
        x = jnp.concatenate((jnp.swapaxes(y_re_wy, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(y_im_wy, 1, 2).reshape(bsz, seq_t, d_c)), axis=-1)

    ent_p = blk_w["entangler"]
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat, n_tok = num_mat_h * mat_dim * mat_dim, bsz * seq_t
    h_ent = _complex_rms_norm_jax(x)
    if "in_proj" in ent_p:
        h_ent = _packed_complex_linear_jax(h_ent, ent_p["in_proj"])
    r3, i3 = wave103_pallas_bipartite_32x32(
        jnp.swapaxes(h_ent[..., :flat_mat].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
        jnp.swapaxes(h_ent[..., flat_mat:].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
        ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
        (ent_p["pswap_theta"], ent_p["ctrl_phi"], WAVE103_NORM_EPS), use_pallas=False,
    )
    or_b, oi_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat), jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
    psi_out = _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
    g_e = ent_p["gate_raw"].astype(jnp.float32)
    x = x + resid_scale * ((g_e * g_e / (1.0 + g_e * g_e)).astype(dt) * psi_out.astype(dt))

    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    if use_2x2:
        z_ri = _tag(_jmm(h_mlp, blk_w["mlp_up_blk"]).astype(dt))
    else:
        z_ri = _tag(_packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]}))
    d_hid = z_ri.shape[-1] // 2
    kt = mlp_w["kerr_thresh"]
    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
    if use_2x2:
        mlp_out = _tag(_jmm(y_ri, blk_w["mlp_dn_blk"]).astype(dt))
    else:
        mlp_out = _tag(_packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]}))
    return x + resid_scale * mlp_out


def wave109_forward_features_from_hoisted(hoisted_w: dict[str, Any], tokens: Any, cfg: Wave109JaxModelConfig) -> Any:
    """Compute final normalized Wave 109 trunk features `(B, T, 2*d_c)` (`3` args <= 8)."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(cfg.d_c), int(cfg.n_heads), int(cfg.num_layers)
    doc_ids = jnp.cumsum((idx == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, cfg.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_c // n_h, idx.shape[1], dt, float(cfg.rope_base))
    win_sched = resolve_wave109_window_schedule(n_tot, cfg.attn_cfg.window_size, cfg.window_pattern)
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
            return _block_forward_w109_from_hoisted(x_in, x0_in, bw, (c4, s4, d_id, v_l), cfg, (win_l, float(cfg.resid_scale)))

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


def wave109_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave109JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    return_aux: bool = False,
) -> Any:
    """Compute scalar Wave 109 CE loss using fused batched `A2+S2` (`6` args <= 8)."""
    if aux_state is None:
        raise ValueError("Wave 109 A2+S2 requires aux_state.")
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri = wave109_forward_features_from_hoisted(hoisted_w, idx, cfg)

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
        xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32), ro_h, aux_state, (row_scale, row_detune), rc.to_w106_ro_cfg()
    )
    return (loss, jax.lax.stop_gradient(xc_norm)) if return_aux else loss


def save_wave109_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave109JaxModelConfig, path: Path, aux_state: dict[str, Any] | None = None
) -> Path:
    """Save Wave 109 JAX/NumPy pytree + `aux_state` + config into PyTorch `.pt`."""
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux_state is not None:
        for ak, av in aux_state.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": f"wave109_{cfg.readout_cfg.readout_mode}", "cfg": asdict(cfg), "state_dict": flat_sd}, str(path))
    return path


def load_torch_pt_into_wave109_jax(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], str]:
    """Load Wave 106–109 `.pt` checkpoint into host JAX/NumPy pytree + `aux_state` + config dict."""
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


def _zero_wave109_int8_leaves(params: dict[str, Any]) -> dict[str, Any]:
    """Shallow-copy `params` and zero all `int8`-exported phase & readout weight leaves (`1` arg <= 8)."""
    ri_t = _leaf_to_torch_tensor(params["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])
    new_ri = {
        "fat_readin": {
            **params["read_in"]["fat_readin"],
            "phase_table": {
                "phase_fp32": _np_to_param(np.zeros(ri_t.shape, dtype=np.float32), ri_t.dtype == torch.bfloat16)
            },
        }
    }
    new_ve: dict[str, Any] = {}
    for k, bank in params["ve_banks"].items():
        vt = _leaf_to_torch_tensor(bank["phase_table"]["phase_fp32"])
        new_ve[k] = {
            **bank,
            "phase_table": {
                "phase_fp32": _np_to_param(np.zeros(vt.shape, dtype=np.float32), vt.dtype == torch.bfloat16)
            },
        }
    new_ro = dict(params["readout"])
    for key in ("w_vocab", "w_root", "w_fine"):
        if key in new_ro:
            wt = _leaf_to_torch_tensor(new_ro[key])
            new_ro[key] = _np_to_param(np.zeros(wt.shape, dtype=np.float32), wt.dtype == torch.bfloat16)
    return {**params, "read_in": new_ri, "ve_banks": new_ve, "readout": new_ro}


def measure_wave109_jax_int8_reload_delta(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave109JaxModelConfig,
    eval_tokens: Any,
    eval_targets: Any,
) -> dict[str, Any]:
    """Measure genuine `int8` export/reload delta (`INT8_DELTA == 0.0`) after zeroing live tables (`5` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("measure_wave109_jax_int8_reload_delta requires JAX.")
    p_q1 = quantize_wave104_readout_int8_(params)
    exported_t = export_wave104_int8_tables(p_q1)
    p_q1 = load_wave104_int8_tables_(p_q1, exported_t)
    p_q2 = load_wave104_int8_tables_(_zero_wave109_int8_leaves(p_q1), exported_t)
    reexported_t = export_wave104_int8_tables(p_q2)
    code_mismatches = sum(
        int(np.sum(np.asarray(exported_t[k]) != np.asarray(reexported_t[k])))
        for k in exported_t
        if k == "read_in" or k.startswith("ve_") or k.endswith("_q")
    )

    hw1 = prepare_wave109_step_weights(p_q1, aux_state, cfg, eval_mode=True)
    hw2 = prepare_wave109_step_weights(p_q2, aux_state, cfg, eval_mode=True)
    eval_fn = jax.jit(
        lambda h_w, xm, ym: wave109_forward_loss_from_hoisted(
            h_w, xm, ym, cfg, aux_state=aux_state, return_aux=False
        )
    )
    x_np = np.asarray(eval_tokens.detach().cpu().numpy() if isinstance(eval_tokens, torch.Tensor) else eval_tokens, dtype=np.int32)
    y_np = np.asarray(eval_targets.detach().cpu().numpy() if isinstance(eval_targets, torch.Tensor) else eval_targets, dtype=np.int32)
    losses_1: list[float] = []
    losses_2: list[float] = []
    if x_np.ndim == 2 and x_np.shape[0] > 2:
        for i in range(0, int(x_np.shape[0]), 2):
            xm = jnp.asarray(x_np[i : i + 2], dtype=jnp.int32)
            ym = jnp.asarray(y_np[i : i + 2], dtype=jnp.int32)
            losses_1.append(float(eval_fn(hw1, xm, ym)))
            losses_2.append(float(eval_fn(hw2, xm, ym)))
    else:
        xm = jnp.asarray(x_np, dtype=jnp.int32)
        ym = jnp.asarray(y_np, dtype=jnp.int32)
        losses_1.append(float(eval_fn(hw1, xm, ym)))
        losses_2.append(float(eval_fn(hw2, xm, ym)))
    val_ce_q1 = float(np.mean(losses_1))
    val_ce_q2 = float(np.mean(losses_2))
    max_batch_delta = max(abs(a - b) for a, b in zip(losses_1, losses_2))
    return {
        "val_ce_q1": val_ce_q1,
        "val_ce_q2": val_ce_q2,
        "int8_reload_max_delta": max(abs(val_ce_q1 - val_ce_q2), max_batch_delta),
        "int8_code_mismatches": int(code_mismatches),
    }
