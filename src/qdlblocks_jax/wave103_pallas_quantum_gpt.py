r"""Pure-JAX Pytree Wave 103 Full-Rank `2048` & `B2` Subspace Quantum GPT (`EXPERIMENT_PLAN_123.md`).

When to Use This Building Block:
- Use `Wave103JaxModelConfig`, `Wave103JaxReadoutConfig`, `init_wave103_jax_params`,
  `init_wave103_aux_state`, `prepare_wave103_step_weights`, `wave103_forward_loss_from_hoisted`,
  `wave103_jax_forward_loss`, and `save_wave103_checkpoint_as_torch_pt` /
  `load_torch_pt_into_wave103_jax` to train and evaluate the Wave 103 `8L x d_c=1024`
  pure-quantum LM on Cloud TPU (`v5e-1`) and CPU/XLA.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M1` / Rule 6):
- Combines Wave 101's Full-Rank `2048` readout (and Wave 103 Track B's `B2` `M=4 x 512`,
  `C=256` + `St(2048, 128)` Method-2 dense MXU readout) with Wave 102's `JAX/Pallas` `P10`
  stack plus four MFU/HBM optimizations:
  1. Hoisted `2x2` real-block complex GEMMs (`qkv_blk`, `out_blk`, `mlp_up_blk`, `mlp_dn_blk`,
     `wy_k_blk`) assembled once per optimizer step outside `lax.scan(_micro_body)`.
  2. Hoisted `w_eff` readout normalization once per step + `one_hot`-free `c_sz = 1024`
     single-pass `custom_vjp` readout (with `w_eff_transposed_layout` & contingent Pallas VMEM).
  3. Selective `jax.ad_checkpoint.checkpoint_name("dots_attn")` + `save_only_these_names` remat.
  4. Exact `INT8` STE (`phase_fp32` + `w_vocab` `quantize_w_vocab_int8_`) and bidirectional `.pt`
     bridge (`readout.w_vocab` pre-materialized for `B2` too).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_pallas_kernels import (
    HAS_JAX,
    HAS_PALLAS_TPU,
    WAVE103_BIPARTITE_MAT_DIM,
    WAVE103_BORN_EPS,
    WAVE103_COMPACT_WY_HEAD_DIM,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_READOUT_CHUNK_TOKENS,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103BornAttnConfig,
    Wave103ReadoutKernelConfig,
    _jax_one_hot_free_ce_bwd,
    _jax_one_hot_free_ce_fwd,
    wave103_jax_one_hot_free_ce_chunk,
    wave103_pallas_bipartite_32x32,
    wave103_pallas_compact_wy_householder,
    wave103_pallas_flash_born_attention,
    wave103_pallas_homodyne_ce_chunk,
)

if HAS_JAX:
    import jax
    import jax.ad_checkpoint
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_VALID_VOCAB_SIZE: int = 50_257
WAVE103_POW2_VOCAB_PAD: int = 65_536
WAVE103_ALT_VOCAB_PAD: int = 50_304
WAVE103_BOS_TOKEN_ID: int = 50_256
WAVE103_NORM_EPS: float = 1.0e-6
WAVE103_ROPE_BASE: float = 1024.0
WAVE103_WINDOW_SIZE: int = 256
WAVE103_READIN_PHASES: int = 512
WAVE103_VE_PHASES: int = 128
WAVE103_NUM_VE_BANKS: int = 3
WAVE103_COMPACT_WY_THETA_INIT: float = 0.50
WAVE103_VAC_RAW_INIT: float = 0.25
WAVE103_VAC_SCALE: float = 0.20
WAVE103_XSA_RAW_INIT: float = 0.0
WAVE103_SKIP_RAW_INIT: float = -1.5
WAVE103_PSI0_THETA_INIT: float = 0.08
WAVE103_PSI0_MAX_THETA: float = 0.25
WAVE103_BIPARTITE_PSWAP_INIT: float = 0.35
WAVE103_BIPARTITE_CTRL_PHI_STD: float = 0.20
WAVE103_BIPARTITE_GATE_INIT: float = 0.25
WAVE103_MLP_DENSE_EXPANSION: float = 4.0
WAVE103_UNIFORM_SQRT3: float = math.sqrt(3.0)
WAVE103_KERR_RAMP_EPS: float = 1.0e-3
WAVE103_PARSEVAL_C_STAR: float = 0.50
WAVE103_BETA_FLOOR_FRAC: float = 0.125
WAVE103_BETA_SLOPE_SCALE: float = 0.50
WAVE103_VACUUM_DIM: int = 4
WAVE103_LO_DETUNE_MAX: float = 12.0
WAVE103_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE103_VAC_PROJ_INIT_STD: float = 0.02
WAVE103_ZIPF_ALPHA: float = 1.02
WAVE103_ZIPF_ASCII_RANK: float = 16.0
WAVE103_ZIPF_HIGH_BYTE_RANK: float = 4096.0
WAVE103_ZIPF_EOT_RANK: float = 512.0
WAVE103_ZIPF_BPE_OFFSET: float = 224.0
WAVE103_ZIPF_MIN_RANK: float = 32.0
WAVE103_INT8_QMAX: float = 127.0
WAVE103_INT8_SCALE_FLOOR: float = 1.0e-12
WAVE103_POLAR_INIT_STEPS: int = 16
WAVE103_POLAR_FROB_MARGIN: float = 1.01
WAVE103_TWO_PI: float = 2.0 * math.pi
WAVE103_B2_SUBSPACE_M: int = 4
WAVE103_B2_CODEBOOK_C: int = 256
WAVE103_B2_RES_DIM: int = 128
WAVE103_B2_RES_ALPHA: float = 0.25
WAVE103_B2_HASH_PRIMES: tuple[int, ...] = (1, 17, 73, 131, 193, 257, 313, 389)
WAVE103_POLAR_QUINTIC_MAPS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (1.828185, -1.149170, 0.321586),
)


@dataclass(frozen=True)
class Wave103JaxReadoutConfig:
    """Readout configuration supporting `"full_rank"` (`B0`/`B1`/Track A) and `"cbow_subspace"` (`B2`)."""

    readout_mode: str = "full_rank"
    d_model_ri: int = 2048
    vocab_size: int = WAVE103_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE103_ALT_VOCAB_PAD
    chunk_tokens: int = WAVE103_READOUT_CHUNK_TOKENS
    subspace_m: int = WAVE103_B2_SUBSPACE_M
    codebook_c: int = WAVE103_B2_CODEBOOK_C
    res_dim: int = WAVE103_B2_RES_DIM
    res_alpha: float = WAVE103_B2_RES_ALPHA
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False
    use_pallas_readout: bool = False
    w_eff_transposed_layout: bool = False

    def __post_init__(self) -> None:
        if self.readout_mode not in ("full_rank", "cbow_subspace"):
            raise ValueError(f"Unsupported readout_mode={self.readout_mode!r}")
        if self.readout_mode == "cbow_subspace" and int(self.d_model_ri) % int(self.subspace_m) != 0:
            raise ValueError(f"d_model_ri={self.d_model_ri} must be divisible by subspace_m={self.subspace_m}.")


@dataclass(frozen=True)
class Wave103JaxModelConfig:
    """Wave 103 `8L/12L x d_c=1024` JAX/Pallas model configuration (`<= 15` fields)."""

    d_c: int = 1024
    n_heads: int = 16
    num_layers: int = 8
    mlp_expansion: float = WAVE103_MLP_DENSE_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = WAVE103_BIPARTITE_MAT_DIM
    ve_num_phases: int = WAVE103_VE_PHASES
    num_ve_banks: int = WAVE103_NUM_VE_BANKS
    bos_token_id: int = WAVE103_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "checkpoint_name_dots_attn"
    gemm_layout: str = "split_4gemm"
    resid_scale: float = 1.0
    attn_cfg: Wave103BornAttnConfig = field(default_factory=lambda: Wave103BornAttnConfig(window_size=WAVE103_WINDOW_SIZE))
    readout_cfg: Wave103JaxReadoutConfig = field(default_factory=Wave103JaxReadoutConfig)


def resolve_wave103_bipartite_layout(d_c: int, mat_dim_req: int) -> tuple[int, int]:
    """Enforce zero-projection `1x(32x32)` bipartite layout at `d_c=1024` (`P12` guard)."""
    d_int, req = int(d_c), int(mat_dim_req)
    cands = (WAVE103_BIPARTITE_MAT_DIM,) if d_int == 1024 else (16, 8, 4, 2)
    canon = next(((c, d_int // (c * c)) for c in cands if d_int % (c * c) == 0), None)
    if canon is None:
        raise ValueError(f"Zero-projection bipartite requires d_c divisible by mat_dim^2 (d_c={d_int}).")
    if req not in (0, canon[0]):
        raise ValueError(f"P12 bipartite guard: d_c={d_int} requires bipartite_mat_dim={canon[0]} (or 0), got {req}.")
    return canon


def resolve_wave103_window_schedule(num_layers: int, window_size: int) -> tuple[int, ...]:
    """Hybrid 3:1 window schedule `(256, 256, 256, 0, 256, 256, 256, 0)` for `8L`."""
    return tuple(0 if (i % 4 == 3 or i == num_layers - 1) else int(window_size) for i in range(num_layers))


def resolve_wave103_compact_wy_layers(num_layers: int) -> tuple[int, ...]:
    """Global layers `(3, 7)` carry Chunkwise Compact-WY Householder."""
    return tuple(i for i in range(num_layers) if (i % 4 == 3 or i == num_layers - 1))


# ==============================================================================
# Pure-NumPy Initialization, `aux_state`, & Bidirectional `.pt` Bridge
# ==============================================================================
def _np_polar_complex(rows: int, cols: int, rng: np.random.Generator, steps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    gr, gi = rng.standard_normal((rows, cols)).astype(np.float32), rng.standard_normal((rows, cols)).astype(np.float32)
    denom = 1.05 * float(np.sqrt(np.sum(gr * gr + gi * gi))) + WAVE103_NORM_EPS
    xr, xi = gr / denom, gi / denom
    transposed = rows > cols
    if transposed:
        xr, xi = xr.T.copy(), (-xi.T).copy()
    for a, b, c in WAVE103_POLAR_QUINTIC_MAPS[:steps]:
        ar, ai = xr @ xr.T + xi @ xi.T, xi @ xr.T - xr @ xi.T
        a2r, a2i = ar @ ar - ai @ ai, ar @ ai + ai @ ar
        pr, pi = b * ar + c * a2r, b * ai + c * a2i
        xr, xi = a * xr + pr @ xr - pi @ xi, a * xi + pr @ xi + pi @ xr
    if transposed:
        xr, xi = xr.T.copy(), (-xi.T).copy()
    return xr.astype(np.float32), xi.astype(np.float32)


def _np_polar_real(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((rows, cols)).astype(np.float32)
    frob = float(np.sqrt(np.sum(g * g))) * WAVE103_POLAR_FROB_MARGIN + WAVE103_NORM_EPS
    x = (g / frob).T.copy()
    for _ in range(WAVE103_POLAR_INIT_STEPS):
        x = 1.5 * x - 0.5 * ((x @ x.T) @ x)
    return x.T.copy().astype(np.float32)


def _np_zipf_povm_theta(vocab_pad: int, valid_vocab: int) -> np.ndarray:
    ranks = np.empty((valid_vocab,), dtype=np.float32)
    ascii_end, byte_end = min(95, valid_vocab), min(256, valid_vocab)
    ranks[:ascii_end] = WAVE103_ZIPF_ASCII_RANK
    if byte_end > ascii_end:
        ranks[ascii_end:byte_end] = WAVE103_ZIPF_HIGH_BYTE_RANK
    if valid_vocab > 256:
        bpe_end = valid_vocab - 1 if valid_vocab >= WAVE103_VALID_VOCAB_SIZE else valid_vocab
        ranks[256:bpe_end] = np.maximum(np.arange(256, bpe_end, dtype=np.float32) - WAVE103_ZIPF_BPE_OFFSET, WAVE103_ZIPF_MIN_RANK)
        if valid_vocab >= WAVE103_VALID_VOCAB_SIZE:
            ranks[valid_vocab - 1] = WAVE103_ZIPF_EOT_RANK
    p_zipf = np.power(ranks, -WAVE103_ZIPF_ALPHA)
    p_rel = p_zipf / max(float(np.mean(p_zipf)), WAVE103_INT8_SCALE_FLOOR)
    s_rel = np.sqrt(np.maximum(p_rel, WAVE103_NORM_EPS))
    out = np.zeros((vocab_pad,), dtype=np.float32)
    out[:valid_vocab] = s_rel - (1.0 / s_rel)
    return out


def _np_to_param(arr: np.ndarray, want_bf16: bool) -> Any:
    if HAS_JAX:
        ja = jnp.asarray(arr, dtype=jnp.float32)
        return ja.astype(jnp.bfloat16) if want_bf16 else ja
    arr_copy = np.array(arr, dtype=np.float32, copy=True)
    if want_bf16:
        return torch.from_numpy(arr_copy).to(torch.bfloat16).view(torch.uint16).numpy().copy()
    return arr_copy


def _init_packed_linear(in_c: int, out_c: int, rng: np.random.Generator, zero_init: bool, bf16: bool) -> dict[str, Any]:
    if zero_init:
        wr, wi = np.zeros((out_c, in_c), dtype=np.float32), np.zeros((out_c, in_c), dtype=np.float32)
    else:
        bound = WAVE103_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, in_c))))
        wr = rng.uniform(-bound, bound, size=(out_c, in_c)).astype(np.float32)
        wi = rng.uniform(-bound, bound, size=(out_c, in_c)).astype(np.float32)
    return {"weight_re": _np_to_param(wr, bf16), "weight_im": _np_to_param(wi, bf16)}


def _init_block_params(cfg: Wave103JaxModelConfig, use_wy: bool, has_ve: bool, rng: np.random.Generator) -> dict[str, Any]:
    d_c, n_h, bf16 = int(cfg.d_c), int(cfg.n_heads), bool(cfg.bfloat16_weights)
    gate_ch = min(16, 2 * d_c)
    bound_qkv = WAVE103_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, d_c))))
    blk: dict[str, Any] = {
        "block_lambdas": _np_to_param(np.array([1.0, 0.0], dtype=np.float32), False),
        "qkv_proj": {
            "weight_re": _np_to_param(rng.uniform(-bound_qkv, bound_qkv, (3, d_c, d_c)).astype(np.float32), bf16),
            "weight_im": _np_to_param(rng.uniform(-bound_qkv, bound_qkv, (3, d_c, d_c)).astype(np.float32), bf16),
        },
        "out_proj": _init_packed_linear(d_c, d_c, rng, zero_init=True, bf16=bf16),
        "attn_gate": {"weight": _np_to_param(np.zeros((n_h, gate_ch), dtype=np.float32), bf16)},
        "vac_raw": _np_to_param(np.full((n_h,), WAVE103_VAC_RAW_INIT, dtype=np.float32), False),
        "xsa_raw": _np_to_param(np.full((n_h,), WAVE103_XSA_RAW_INIT, dtype=np.float32), False),
    }
    if has_ve:
        blk["sa_lambdas"] = _np_to_param(np.array([0.5, 0.5], dtype=np.float32), False)
        blk["ve_gate"] = {"weight": _np_to_param(np.zeros((n_h, gate_ch), dtype=np.float32), bf16)}
    if use_wy:
        d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        b_ag = WAVE103_UNIFORM_SQRT3 / math.sqrt(float(max(1, 2 * d_c)))
        blk["compact_wy"] = {
            "proj_k": _init_packed_linear(d_c, d_c, rng, zero_init=False, bf16=bf16),
            "alpha_gate_proj": {"weight": _np_to_param(rng.uniform(-b_ag, b_ag, (h_wy, 2 * d_c)).astype(np.float32), bf16)},
            "theta_wy": _np_to_param(np.full((h_wy,), WAVE103_COMPACT_WY_THETA_INIT, dtype=np.float32), False),
        }
    mat_dim, num_mat_h = resolve_wave103_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    ab_p = [(_np_polar_complex(mat_dim, mat_dim, rng), _np_polar_complex(mat_dim, mat_dim, rng)) for _ in range(num_mat_h)]
    ent: dict[str, Any] = {
        "u_a_re": _np_to_param(np.stack([p[0][0] for p in ab_p], 0), bf16),
        "u_a_im": _np_to_param(np.stack([p[0][1] for p in ab_p], 0), bf16),
        "u_b_re": _np_to_param(np.stack([p[1][0] for p in ab_p], 0), bf16),
        "u_b_im": _np_to_param(np.stack([p[1][1] for p in ab_p], 0), bf16),
        "pswap_theta": _np_to_param(np.full((num_mat_h,), WAVE103_BIPARTITE_PSWAP_INIT, dtype=np.float32), False),
        "ctrl_phi": _np_to_param(rng.uniform(-WAVE103_BIPARTITE_CTRL_PHI_STD, WAVE103_BIPARTITE_CTRL_PHI_STD, (num_mat_h, mat_dim, mat_dim)).astype(np.float32), False),
        "gate_raw": _np_to_param(np.array(WAVE103_BIPARTITE_GATE_INIT, dtype=np.float32), False),
    }
    if flat_mat != d_c:
        ent["in_proj"] = _init_packed_linear(d_c, flat_mat, rng, zero_init=False, bf16=bf16)
        ent["out_proj"] = _init_packed_linear(flat_mat, d_c, rng, zero_init=False, bf16=bf16)
    blk["entangler"] = ent
    raw_hid = max(16, int(round(float(d_c) * float(cfg.mlp_expansion))))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid
    ur, ui = _np_polar_complex(d_hid, d_c, rng)
    blk["mlp"] = {
        "stiefel_up_re": _np_to_param(ur, bf16),
        "stiefel_up_im": _np_to_param(ui, bf16),
        "w_down_re": _np_to_param(np.zeros((d_c, d_hid), dtype=np.float32), bf16),
        "w_down_im": _np_to_param(np.zeros((d_c, d_hid), dtype=np.float32), bf16),
        "kerr_thresh": _np_to_param(np.zeros((2 * d_hid,), dtype=np.float32), False),
    }
    return blk


def init_wave103_aux_state(cfg: Wave103JaxModelConfig) -> dict[str, Any] | None:
    """Initialize non-trainable `aux_state` (`None` for `full_rank`, deterministic `code_idx` for `B2`)."""
    rc = cfg.readout_cfg
    if rc.readout_mode != "cbow_subspace":
        return None
    v_pad, v_valid, m_sub, c_sz = int(rc.vocab_pad), int(rc.vocab_size), int(rc.subspace_m), int(rc.codebook_c)
    code_np = np.zeros((v_pad, m_sub), dtype=np.int32)
    v_arr = np.arange(v_valid, dtype=np.int32)
    for m_i in range(m_sub):
        prime = WAVE103_B2_HASH_PRIMES[m_i] if m_i < len(WAVE103_B2_HASH_PRIMES) else (m_i * 61 + 1)
        code_np[:v_valid, m_i] = (v_arr * prime + m_i * 37) % c_sz
    return {"code_idx": jnp.asarray(code_np, dtype=jnp.int32) if HAS_JAX else code_np}


def init_wave103_jax_params(cfg: Wave103JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize a complete Wave 103 pure-JAX nested parameter dict pytree."""
    rng = np.random.default_rng(int(seed))
    d_c, bf16 = int(cfg.d_c), bool(cfg.bfloat16_weights)
    rc = cfg.readout_cfg
    v_pad, v_valid, d_ri = int(rc.vocab_pad), int(rc.vocab_size), int(rc.d_model_ri)

    n_ph_in = min(WAVE103_READIN_PHASES, d_c)
    ur_in, ui_in = _np_polar_complex(d_c, n_ph_in, rng)
    smear_ch = min(16, 2 * d_c)
    read_in = {
        "fat_readin": {
            "phase_table": {"phase_fp32": _np_to_param(rng.uniform(-math.pi, math.pi, (v_pad, n_ph_in)).astype(np.float32), False)},
            "lift_proj": {"weight_re": _np_to_param(ur_in, bf16), "weight_im": _np_to_param(ui_in, bf16)},
            "smear_gate": {"weight": _np_to_param(np.zeros((1, smear_ch), dtype=np.float32), bf16)},
            "smear_lambda": _np_to_param(np.array(0.0, dtype=np.float32), False),
        }
    }
    n_ve, n_ph_ve = int(cfg.num_ve_banks), min(int(cfg.ve_num_phases), d_c)
    ve_banks = {
        str(i): {
            "phase_table": {"phase_fp32": _np_to_param(rng.uniform(-math.pi, math.pi, (v_pad, n_ph_ve)).astype(np.float32), False)},
            "lift_proj": _init_packed_linear(n_ph_ve, d_c, rng, zero_init=False, bf16=bf16),
        }
        for i in range(n_ve)
    }
    n_layers = int(cfg.num_layers)
    wy_set = set(resolve_wave103_compact_wy_layers(n_layers))
    params: dict[str, Any] = {
        "read_in": read_in,
        "ve_banks": ve_banks,
        "psi0_highway": {"theta_x0": _np_to_param(np.full((n_layers,), WAVE103_PSI0_THETA_INIT, dtype=np.float32), False)},
        "skip_weights": _np_to_param(np.full((n_layers // 2,), WAVE103_SKIP_RAW_INIT, dtype=np.float32), False),
        "blocks": {str(i): _init_block_params(cfg, (i in wy_set), (i < n_ve or (n_layers - 1 - i) < n_ve), rng) for i in range(n_layers)},
    }

    readout: dict[str, Any] = {
        "b_raw": _np_to_param(np.array(0.0, dtype=np.float32), False),
        "povm_theta": _np_to_param(_np_zipf_povm_theta(v_pad, v_valid), False),
        "lo_bias": _np_to_param(np.array(0.0, dtype=np.float32), False),
        "vac_proj": {"weight": _np_to_param(rng.normal(0.0, WAVE103_VAC_PROJ_INIT_STD, (WAVE103_VACUUM_DIM, d_ri)).astype(np.float32), bf16)},
        "lo_proj": {"weight": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)},
    }
    if rc.readout_mode == "cbow_subspace":
        m_sub, c_sz, res_dim = int(rc.subspace_m), int(rc.codebook_c), int(rc.res_dim)
        d_sub = d_ri // m_sub
        d_raw = rng.standard_normal((m_sub, c_sz, d_sub)).astype(np.float32)
        d_raw = d_raw / np.sqrt(np.sum(d_raw * d_raw, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
        readout["dict_m"] = _np_to_param(d_raw, bf16)
        readout["p_res"] = _np_to_param(_np_polar_real(d_ri, res_dim, rng), bf16)
        readout["r_vocab"] = _np_to_param(np.zeros((v_pad, res_dim), dtype=np.float32), bf16)
    else:
        w_init = rng.standard_normal((v_pad, d_ri)).astype(np.float32)
        w_init = w_init / np.sqrt(np.sum(w_init * w_init, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
        w_init[v_valid:] = 0.0
        readout["w_vocab"] = _np_to_param(w_init, bf16)

    params["readout"] = readout
    return params


def _flatten_params(tree: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten_params(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = tree
    return out


def _unflatten_params(flat: dict[str, Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for dotted, val in flat.items():
        cur = root
        parts = dotted.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
    return root


def _leaf_to_torch_tensor(val: Any) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().clone()
    if HAS_JAX and isinstance(val, jax.Array):
        if val.dtype == jnp.bfloat16:
            return torch.from_numpy(np.array(np.asarray(jax.lax.bitcast_convert_type(val, jnp.uint16)), copy=True)).view(torch.bfloat16)
        return torch.from_numpy(np.array(np.asarray(val), copy=True))
    arr = np.asarray(val)
    if arr.dtype == np.uint16:
        return torch.from_numpy(np.array(arr, copy=True)).view(torch.bfloat16)
    return torch.from_numpy(np.array(arr, copy=True))


def _torch_tensor_to_leaf(ten: torch.Tensor) -> Any:
    t_cpu = ten.detach().cpu().contiguous()
    if t_cpu.dtype == torch.bfloat16:
        u16 = t_cpu.view(torch.uint16).numpy().copy()
        return jax.lax.bitcast_convert_type(jnp.asarray(u16, dtype=jnp.uint16), jnp.bfloat16) if HAS_JAX else u16
    arr = t_cpu.numpy().copy()
    return jnp.asarray(arr) if HAS_JAX else arr


def materialize_b2_w_vocab_np(ro_p: dict[str, Any], code_idx: Any, rcfg: Wave103JaxReadoutConfig) -> np.ndarray:
    """Materialize Method-2 `w_eff (V_pad, d_ri)` in NumPy `float32` for `.pt` export (`0` JAX required)."""
    dm_t = _leaf_to_torch_tensor(ro_p["dict_m"]).float().numpy()
    p_res_t = _leaf_to_torch_tensor(ro_p["p_res"]).float().numpy()
    r_vocab_t = _leaf_to_torch_tensor(ro_p["r_vocab"]).float().numpy()
    c_idx = np.asarray(code_idx, dtype=np.int64)
    v_pad, m_sub = c_idx.shape
    dm_unit = dm_t / np.sqrt(np.sum(dm_t * dm_t, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    gathered = dm_unit[np.arange(m_sub)[None, :], c_idx].reshape(v_pad, int(rcfg.d_model_ri))
    w_tilde = gathered * (1.0 / math.sqrt(float(m_sub))) + float(rcfg.res_alpha) * (r_vocab_t @ p_res_t.T)
    w_eff = w_tilde / np.sqrt(np.sum(w_tilde * w_tilde, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    w_eff[int(rcfg.vocab_size) :] = 0.0
    return w_eff.astype(np.float32)


def wave103_jax_params_to_torch_state_dict(
    params: dict[str, Any], aux_state: dict[str, Any] | None = None, cfg: Wave103JaxModelConfig | None = None
) -> dict[str, torch.Tensor]:
    """Convert Wave 103 pytree (+ optional `aux_state` for `B2`) into PyTorch `state_dict`."""
    sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if cfg is not None and cfg.readout_cfg.readout_mode == "cbow_subspace":
        if aux_state is None or "code_idx" not in aux_state:
            raise ValueError("cbow_subspace export requires aux_state['code_idx'].")
        sd["readout.code_idx"] = _leaf_to_torch_tensor(aux_state["code_idx"]).to(torch.int32)
        w_mat = materialize_b2_w_vocab_np(params["readout"], sd["readout.code_idx"].numpy(), cfg.readout_cfg)
        t_w = torch.from_numpy(w_mat)
        sd["readout.w_vocab"] = t_w.to(torch.bfloat16) if bool(cfg.bfloat16_weights) else t_w
    return sd


def save_wave103_checkpoint_as_torch_pt(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave103JaxModelConfig, path: Path | str
) -> Path:
    """Save Wave 103 checkpoint as `.pt` (`4` args: `(params, aux_state, cfg, path)`)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(cfg.d_c)
    cfg_dict["num_heads"] = int(cfg.n_heads)
    payload = {"model": wave103_jax_params_to_torch_state_dict(params, aux_state, cfg), "cfg": cfg_dict}
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_p)
    return out_p


def load_torch_pt_into_wave103_jax(ckpt_path: Path | str) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Load Wave 103 `.pt` checkpoint into `(params, aux_state, cfg_dict, meta)`."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    cfg_dict = dict(blob.get("cfg", {}))
    ro_mode = str(cfg_dict.get("readout_cfg", {}).get("readout_mode", "full_rank"))
    aux_state: dict[str, Any] | None = None
    if ro_mode == "cbow_subspace" or "readout.code_idx" in sd:
        aux_state = {"code_idx": _torch_tensor_to_leaf(sd.pop("readout.code_idx"))}
        sd.pop("readout.w_vocab", None)
    params = _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in sd.items()})
    return params, aux_state, cfg_dict, dict(blob.get("meta", {}))


# ==============================================================================
# INT8 Export / Reload Helpers (`INT8_DELTA == 0.0`)
# ==============================================================================
def _np_quantize_phase_int8(phase_arr: Any) -> np.ndarray:
    ph = _leaf_to_torch_tensor(phase_arr).float().numpy()
    q = ((np.round(ph * (128.0 / math.pi)).astype(np.int32) + 128) & 255) - 128
    return q.astype(np.int8)


def _np_quantize_w_vocab_int8(w_arr: Any) -> tuple[np.ndarray, np.ndarray]:
    wf = _leaf_to_torch_tensor(w_arr).float().numpy()
    scale = np.maximum(np.max(np.abs(wf), axis=-1, keepdims=True) / WAVE103_INT8_QMAX, WAVE103_INT8_SCALE_FLOOR)
    q_int = np.clip(np.round(wf / scale), -127.0, 127.0).astype(np.int8)
    return q_int, scale.astype(np.float32)


def export_wave103_int8_tables(params: dict[str, Any], include_w_vocab: bool = True) -> dict[str, Any]:
    """Losslessly export `int8` phase codes (and `w_vocab` scales in `full_rank` mode)."""
    out: dict[str, Any] = {"read_in": _np_quantize_phase_int8(params["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])}
    for k, bank in params["ve_banks"].items():
        out[f"ve_{k}"] = _np_quantize_phase_int8(bank["phase_table"]["phase_fp32"])
    if include_w_vocab and "w_vocab" in params["readout"]:
        q_w, sc_w = _np_quantize_w_vocab_int8(params["readout"]["w_vocab"])
        out["w_vocab_q"] = q_w
        out["w_vocab_scale"] = sc_w
    return out


def quantize_w_vocab_int8_(params: dict[str, Any]) -> dict[str, Any]:
    """Overwrite `params['readout']['w_vocab']` with dequantized `int8` `bf16` weights (`INT8_DELTA == 0.0`)."""
    if "w_vocab" not in params["readout"]:
        return params
    q_w, sc_w = _np_quantize_w_vocab_int8(params["readout"]["w_vocab"])
    w_deq = (q_w.astype(np.float32) * sc_w).astype(np.float32)
    want_bf16 = (_leaf_to_torch_tensor(params["readout"]["w_vocab"]).dtype == torch.bfloat16)
    new_ro = {**params["readout"], "w_vocab": _np_to_param(w_deq, want_bf16)}
    return {**params, "readout": new_ro}


def load_wave103_int8_tables_(params: dict[str, Any], exported: dict[str, Any]) -> dict[str, Any]:
    """Reload exported `int8` phases (and `w_vocab` if present) into `params` (`INT8_DELTA == 0.0`)."""
    p_ri = exported["read_in"].astype(np.float32) * (math.pi / 128.0)
    new_ri = {
        "fat_readin": {
            **params["read_in"]["fat_readin"],
            "phase_table": {"phase_fp32": _np_to_param(p_ri, False)},
        }
    }
    new_ve = {
        k: {**bank, "phase_table": {"phase_fp32": _np_to_param(exported[f"ve_{k}"].astype(np.float32) * (math.pi / 128.0), False)}}
        for k, bank in params["ve_banks"].items()
    }
    new_ro = dict(params["readout"])
    if "w_vocab_q" in exported and "w_vocab" in new_ro:
        w_deq = exported["w_vocab_q"].astype(np.float32) * exported["w_vocab_scale"].astype(np.float32)
        want_bf16 = (_leaf_to_torch_tensor(new_ro["w_vocab"]).dtype == torch.bfloat16)
        new_ro["w_vocab"] = _np_to_param(w_deq, want_bf16)
    return {**params, "read_in": new_ri, "ve_banks": new_ve, "readout": new_ro}


# ==============================================================================
# Analytical FLOPs & Parameter Breakdown (`EXPERIMENT_PLAN_123.md` Section 1)
# ==============================================================================
def count_wave103_parameter_breakdown(params: dict[str, Any], aux_state: dict[str, Any] | None = None) -> dict[str, int]:
    """Count parameter totals across `read_in`, `ve_banks`, `trunk`, `readout` (+ `aux_state`)."""
    flat = _flatten_params(params)
    tot = sum(int(np.asarray(v).size) for v in flat.values())
    ri = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("read_in."))
    ve = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("ve_banks."))
    ro = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("readout."))
    trunk = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith(("blocks.", "psi0_highway.", "skip_weights")))
    aux_n = sum(int(np.asarray(v).size) for v in aux_state.values()) if aux_state else 0
    return {"total_params": tot, "trunk_params": trunk, "ve_params": ve, "readin_params": ri, "readout_params": ro, "aux_elements": aux_n}


def _tiled_attn_k_per_tok(seq_len: int, win: int, block_q: int = 128) -> float:
    q_c = max(1, min(int(seq_len), int(block_q)))
    area = 0
    for q0 in range(0, int(seq_len), q_c):
        q1 = min(int(seq_len), q0 + q_c)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)
        area += (q1 - q0) * (q1 - k_lo)
    return float(area) / float(max(1, int(seq_len)))


def _compact_wy_fwd_flops_per_tok(d_c: int, seq_len: int, num_wy_layers: int) -> float:
    if num_wy_layers <= 0:
        return 0.0
    d_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
    h_wy, c_sz = d_c // d_h, 32
    t_pad = ((seq_len + c_sz - 1) // c_sz) * c_sz
    n_blk = max(1, t_pad // c_sz)
    blk_pt = float(h_wy * n_blk) / float(max(1, seq_len))
    proj_fwd = 8.0 * float(d_c * d_c) + 4.0 * float(d_c * h_wy)
    gram_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h))

    def _rec_inv(c: int) -> float:
        if c <= 4 or (c % 2) != 0:
            n_sq = max(0, int(math.ceil(math.log2(max(2, c)))) - 1)
            return float(n_sq) * 4.0 * float(2 * c) ** 3
        mid = c // 2
        return 2.0 * _rec_inv(mid) + 16.0 * float(mid) ** 3

    inv_fwd = blk_pt * _rec_inv(c_sz)
    q_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h) + 8.0 * float(d_h * d_h * c_sz))
    scan_pairs = sum(n_blk - (1 << s) for s in range(int(math.ceil(math.log2(max(1, n_blk))))) if (1 << s) < n_blk)
    scan_fwd = (float(h_wy * scan_pairs) / float(max(1, seq_len))) * (8.0 * float(d_h) ** 3)
    apply_fwd = blk_pt * (8.0 * float(c_sz * d_h * d_h) + 16.0 * float(c_sz * c_sz * d_h) + 8.0 * float(c_sz) ** 3)
    return float(num_wy_layers) * (proj_fwd + gram_fwd + inv_fwd + q_fwd + scan_fwd + apply_fwd)


def compute_wave103_jax_analytical_flops_per_token(
    cfg: Wave103JaxModelConfig, seq_len: int, batch_tokens_per_step: int = 65_536
) -> dict[str, float]:
    """Compute exact `model_flops_per_tok` & `executed_flops_per_tok` (`4.0*readout_fwd` + remat)."""
    d_c, n_h, t_len, n_layers = int(cfg.d_c), int(cfg.n_heads), int(seq_len), int(cfg.num_layers)
    n_ve = int(cfg.num_ve_banks)
    used_ve = min(2 * n_ve, n_layers)

    n_ph_in, n_ph_ve = min(WAVE103_READIN_PHASES, d_c), min(int(cfg.ve_num_phases), d_c)
    gate_ch = min(16, 2 * d_c)
    readin_fwd = 8.0 * float(n_ph_in * d_c) + 2.0 * float(gate_ch) * (float(max(0, t_len - 1)) / float(max(1, t_len)))
    ve_bank_fwd = 8.0 * float(n_ph_ve * d_c)
    ve_fwd = float(n_ve) * ve_bank_fwd

    mat_dim, num_mat_h = resolve_wave103_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    ent_proj_fwd = (16.0 * float(d_c * flat_mat)) if flat_mat != d_c else 0.0
    ent_bmm_fwd = float(num_mat_h) * (16.0 * float(mat_dim) ** 3)
    raw_hid = max(16, int(round(float(d_c) * float(cfg.mlp_expansion))))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid
    mlp_fwd = 16.0 * float(d_c * d_hid)
    layer_non_attn = 32.0 * float(d_c * d_c) + 4.0 * float(gate_ch * n_h) + ent_proj_fwd + ent_bmm_fwd + mlp_fwd

    win_sched = resolve_wave103_window_schedule(n_layers, cfg.attn_cfg.window_size)
    attn_fwd_sum, attn_exec_sum = 0.0, 0.0
    for win in win_sched:
        k_eff_alg = _tiled_attn_k_per_tok(t_len, win, 128)
        k_eff_exec = _tiled_attn_k_per_tok(t_len, win, cfg.attn_cfg.block_q)
        attn_fwd_sum += 12.0 * float(d_c) * k_eff_alg
        attn_exec_sum += 44.0 * float(d_c) * k_eff_exec

    wy_fwd = _compact_wy_fwd_flops_per_tok(d_c, t_len, len(resolve_wave103_compact_wy_layers(n_layers)))
    d_ri = int(cfg.readout_cfg.d_model_ri)
    v_pad = int(cfg.readout_cfg.vocab_pad)
    readout_fwd = 2.0 * float(d_ri * v_pad) + 2.0 * float(d_ri * 5)

    total_fwd = readin_fwd + ve_fwd + float(n_layers) * layer_non_attn + attn_fwd_sum + wy_fwd + readout_fwd
    model_fwd_bwd = 3.0 * total_fwd

    pol = str(cfg.remat_policy).strip().lower()
    if pol in ("none", "checkpoint_name_dots_attn"):
        recompute_extra = 0.0
    elif pol in ("half_2", "half_6"):
        remat_layers = 2 if pol == "half_2" else min(6, n_layers)
        recompute_extra = (float(remat_layers) / float(max(1, n_layers))) * (float(n_layers) * layer_non_attn + attn_fwd_sum + wy_fwd)
    else:
        recompute_extra = float(n_layers) * layer_non_attn + attn_fwd_sum + wy_fwd

    b2_setup = 0.0
    if cfg.readout_cfg.readout_mode == "cbow_subspace":
        b2_setup = (6.0 * float(v_pad * int(cfg.readout_cfg.res_dim) * d_ri)) / float(max(1, int(batch_tokens_per_step)))

    executed_fwd_bwd = (
        3.0 * readin_fwd
        + (float(n_ve) + 2.0 * float(used_ve)) * ve_bank_fwd
        + 3.0 * (float(n_layers) * layer_non_attn + wy_fwd)
        + attn_exec_sum
        + 4.0 * readout_fwd
        + recompute_extra
        + b2_setup
    )
    return {"fwd_flops_per_tok": float(total_fwd), "model_flops_per_tok": float(model_fwd_bwd), "executed_flops_per_tok": float(executed_fwd_bwd)}


# ==============================================================================
# Hoisted Step Precomputation (`2x2` Real-Block GEMMs & `w_eff`) + Forward
# ==============================================================================
def _rsqrt_jax(x: Any, exact: bool) -> Any:
    return (1.0 / jnp.sqrt(x)) if exact else jax.lax.rsqrt(x)


def _complex_rms_norm_jax(x_ri: Any, eps: float = WAVE103_NORM_EPS) -> Any:
    x_f = x_ri.astype(jnp.float32)
    inv_rms = _rsqrt_jax(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + float(eps), x_ri.dtype == jnp.float32)
    return (x_f * inv_rms).astype(x_ri.dtype)


def _rational_sigmoid_01_jax(u: Any, exact: bool = False) -> Any:
    return 0.5 + 0.5 * u * _rsqrt_jax(1.0 + u * u, exact)


def _complex_head_unit_norm_jax(z_re: Any, z_im: Any, eps: float = WAVE103_NORM_EPS) -> tuple[Any, Any]:
    r_f, i_f = z_re.astype(jnp.float32), z_im.astype(jnp.float32)
    inv = _rsqrt_jax(jnp.sum(r_f * r_f + i_f * i_f, axis=-1, keepdims=True) + float(eps), z_re.dtype == jnp.float32)
    return (r_f * inv).astype(z_re.dtype), (i_f * inv).astype(z_im.dtype)


def _jmm(a: Any, b: Any) -> Any:
    prec = jax.lax.Precision.HIGHEST if a.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    return jnp.matmul(a, b, preferred_element_type=jnp.float32, precision=prec)


def _make_2x2_complex_block(wr: Any, wi: Any, scale: float = 1.0) -> Any:
    """Assemble `[[W_re^T, W_im^T], [-W_im^T, W_re^T]]` (`(2*in_c, 2*out_c)`)."""
    wr_t = (wr * scale).T if scale != 1.0 else wr.T
    wi_t = (wi * scale).T if scale != 1.0 else wi.T
    top = jnp.concatenate((wr_t, wi_t), axis=-1)
    bot = jnp.concatenate((-wi_t, wr_t), axis=-1)
    return jnp.concatenate((top, bot), axis=0)


def _int8_phase_ste_table_jax(phase_fp32: Any) -> Any:
    q = ((jnp.round(phase_fp32 * (128.0 / math.pi)).astype(jnp.int32) + 128) & 255) - 128
    phi_q = q.astype(jnp.float32) * (math.pi / 128.0)
    return jax.lax.stop_gradient(phi_q - phase_fp32) + phase_fp32


def _symmetric_row_int8_ste_jax(w_f: Any) -> Any:
    s_row = jnp.maximum(jnp.max(jnp.abs(w_f), axis=-1, keepdims=True) / WAVE103_INT8_QMAX, WAVE103_INT8_SCALE_FLOOR)
    q_int = jnp.clip(jnp.round(w_f / s_row), -WAVE103_INT8_QMAX, WAVE103_INT8_QMAX)
    return jax.lax.stop_gradient(q_int * s_row - w_f) + w_f


def _complex_linear_split_jax(xr: Any, xi: Any, lp: dict[str, Any]) -> Any:
    dt = xr.dtype
    wr, wi = lp["weight_re"].astype(dt), lp["weight_im"].astype(dt)
    return jnp.concatenate(((_jmm(xr, wr.T) - _jmm(xi, wi.T)).astype(dt), (_jmm(xr, wi.T) + _jmm(xi, wr.T)).astype(dt)), axis=-1)


def _packed_complex_linear_jax(x_ri: Any, lp: dict[str, Any]) -> Any:
    half = x_ri.shape[-1] // 2
    return _complex_linear_split_jax(x_ri[..., :half], x_ri[..., half:], lp)


def prepare_wave103_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave103JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist `2x2` real-block GEMMs and `w_eff` normalization once per step outside `lax.scan`."""
    d_c = int(cfg.d_c)
    rc = cfg.readout_cfg
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    exact_r = work_dt == jnp.float32
    use_ste = bool(rc.enable_int8_ste) and (not eval_mode)

    ri_fr = params["read_in"]["fat_readin"]
    ri_phase = _int8_phase_ste_table_jax(ri_fr["phase_table"]["phase_fp32"]) if use_ste else ri_fr["phase_table"]["phase_fp32"]
    hoisted_ri = {
        "fat_readin": {
            **ri_fr,
            "phase_table": {"phase_fp32": ri_phase},
            "smear_gate": {"weight": ri_fr["smear_gate"]["weight"].astype(work_dt)},
        }
    }
    hoisted_ve = {
        k: {**bank, "phase_table": {"phase_fp32": _int8_phase_ste_table_jax(bank["phase_table"]["phase_fp32"]) if use_ste else bank["phase_table"]["phase_fp32"]}}
        for k, bank in params["ve_banks"].items()
    }

    use_2x2 = str(cfg.gemm_layout).strip().lower() == "2x2_block"
    hoisted_blocks: dict[str, Any] = {}
    for b_k, blk_p in params["blocks"].items():
        wr_qkv = blk_p["qkv_proj"]["weight_re"].astype(work_dt).reshape(3 * d_c, d_c)
        wi_qkv = blk_p["qkv_proj"]["weight_im"].astype(work_dt).reshape(3 * d_c, d_c)
        wr_up, wi_up = blk_p["mlp"]["stiefel_up_re"].astype(work_dt), blk_p["mlp"]["stiefel_up_im"].astype(work_dt)
        wr_out, wi_out = blk_p["out_proj"]["weight_re"].astype(work_dt), blk_p["out_proj"]["weight_im"].astype(work_dt)
        wr_dn, wi_dn = blk_p["mlp"]["w_down_re"].astype(work_dt), blk_p["mlp"]["w_down_im"].astype(work_dt)
        d_hid = wr_up.shape[0]
        frame_scale = math.sqrt(float(d_hid) / float(d_c))
        h_blk: dict[str, Any] = {
            "block_lambdas": blk_p["block_lambdas"],
            "attn_gate": {"weight": blk_p["attn_gate"]["weight"].astype(work_dt)},
            "vac_raw": blk_p["vac_raw"],
            "xsa_raw": blk_p["xsa_raw"],
            "entangler": blk_p["entangler"],
        }
        if use_2x2:
            h_blk["mlp"] = {"kerr_thresh": blk_p["mlp"]["kerr_thresh"]}
            h_blk["qkv_blk"] = _make_2x2_complex_block(wr_qkv, wi_qkv)
            h_blk["out_blk"] = _make_2x2_complex_block(wr_out, wi_out)
            h_blk["mlp_up_blk"] = _make_2x2_complex_block(wr_up, wi_up, scale=frame_scale)
            h_blk["mlp_dn_blk"] = _make_2x2_complex_block(wr_dn, wi_dn)
        else:
            h_blk["qkv_proj"] = {"weight_re": wr_qkv, "weight_im": wi_qkv}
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

    ro_p = params["readout"]
    v_valid, v_pad, d_ri = int(rc.vocab_size), int(rc.vocab_pad), int(rc.d_model_ri)
    v_mask = (jnp.arange(v_pad, dtype=jnp.int32) < v_valid).astype(jnp.float32)

    if rc.readout_mode == "cbow_subspace":
        if aux_state is None or "code_idx" not in aux_state:
            raise ValueError("cbow_subspace mode requires aux_state['code_idx'].")
        m_sub = int(rc.subspace_m)
        c_idx = jax.lax.stop_gradient(aux_state["code_idx"])
        d_m = ro_p["dict_m"].astype(jnp.float32)
        d_unit = d_m * _rsqrt_jax(jnp.sum(d_m * d_m, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)
        gathered = d_unit[jnp.arange(m_sub, dtype=jnp.int32)[None, :], c_idx].reshape(v_pad, d_ri)
        res_term = float(rc.res_alpha) * _jmm(ro_p["r_vocab"].astype(work_dt), ro_p["p_res"].astype(work_dt).T).astype(jnp.float32)
        w_f = gathered * (1.0 / math.sqrt(float(m_sub))) + res_term
    else:
        w_f = ro_p["w_vocab"].astype(jnp.float32)
        if use_ste:
            w_f = _symmetric_row_int8_ste_jax(w_f)

    w_eff_2d = (w_f * _rsqrt_jax(jnp.sum(w_f * w_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r) * v_mask[:, None]).astype(work_dt)
    use_trans = bool(rc.w_eff_transposed_layout) and (not bool(rc.use_pallas_readout))
    w_eff = w_eff_2d.T if use_trans else w_eff_2d

    th = ro_p["povm_theta"].astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    w_pos = (hp * hp + WAVE103_POVM_WEIGHT_FLOOR) * v_mask

    beta_0 = WAVE103_PARSEVAL_C_STAR * math.sqrt(float(d_ri))
    beta_floor = float(rc.beta_floor_ratio) * beta_0
    z_b = float(rc.beta_slope) * ro_p["b_raw"].astype(jnp.float32)
    rad_b = jnp.sqrt(z_b * z_b + 1.0)
    beta_eff = beta_floor + (beta_0 - beta_floor) * jnp.where(z_b >= 0.0, rad_b + z_b, 1.0 / (rad_b + jnp.abs(z_b)))

    return {
        "read_in": hoisted_ri,
        "ve_banks": hoisted_ve,
        "psi0_highway": params["psi0_highway"],
        "skip_weights": params["skip_weights"],
        "blocks": hoisted_blocks,
        "readout": {
            "w_eff": w_eff,
            "w_pos": w_pos,
            "beta_eff": beta_eff,
            "vac_proj_w": ro_p["vac_proj"]["weight"].astype(work_dt),
            "lo_proj_w": ro_p["lo_proj"]["weight"].astype(work_dt),
            "lo_bias": ro_p["lo_bias"].astype(jnp.float32),
        },
    }


def _rope_cos_sin_jax(head_dim: int, seq_len: int, dt: Any) -> tuple[Any, Any]:
    rot_dims = max(1, head_dim // 2)
    rot_freq = 1.0 / (WAVE103_ROPE_BASE ** (jnp.arange(rot_dims, dtype=jnp.float32) / float(rot_dims)))
    inv_freq = jnp.concatenate((rot_freq, jnp.zeros((head_dim - rot_dims,), dtype=jnp.float32)), axis=0)
    ang = jnp.arange(seq_len, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    return jnp.cos(ang).astype(dt)[None, None, :, :], jnp.sin(ang).astype(dt)[None, None, :, :]


def _apply_half_key_shift_jax(k_re: Any, k_im: Any, doc_ids: Any) -> tuple[Any, Any]:
    split = k_re.shape[-1] // 2
    if split == 0 or k_re.shape[2] <= 1:
        return k_re, k_im
    same_doc = doc_ids[:, None, 1:, None] == doc_ids[:, None, :-1, None]
    kr_hi = jnp.concatenate((k_re[:, :, :1, split:], jnp.where(same_doc, k_re[:, :, :-1, split:], k_re[:, :, 1:, split:])), axis=2)
    ki_hi = jnp.concatenate((k_im[:, :, :1, split:], jnp.where(same_doc, k_im[:, :, :-1, split:], k_im[:, :, 1:, split:])), axis=2)
    return jnp.concatenate((k_re[:, :, :, :split], kr_hi), axis=-1), jnp.concatenate((k_im[:, :, :, :split], ki_hi), axis=-1)


def _readin_forward_jax(ri_p: dict[str, Any], idx: Any, doc_ids: Any, d_c: int) -> Any:
    fr = ri_p["fat_readin"]
    dt = fr["lift_proj"]["weight_re"].dtype
    n_ph = min(WAVE103_READIN_PHASES, d_c)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = fr["phase_table"]["phase_fp32"][idx]
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    x_ri = _packed_complex_linear_jax(cs, fr["lift_proj"])
    if idx.shape[1] > 1:
        smear_ch = min(16, 2 * d_c)
        g_raw = _jmm(x_ri[:, 1:, :smear_ch].astype(fr["smear_gate"]["weight"].dtype), fr["smear_gate"]["weight"].T)
        g_rat = fr["smear_lambda"].astype(jnp.float32) * _rational_sigmoid_01_jax(g_raw, dt == jnp.float32)
        g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1])[:, :, None].astype(jnp.float32)
        x_ri = jnp.concatenate((x_ri[:, :1], x_ri[:, 1:] + g_rat.astype(dt) * x_ri[:, :-1]), axis=1)
    return _complex_rms_norm_jax(x_ri)


def _ve_forward_jax(bank_p: dict[str, Any], idx: Any, d_c: int, ve_ph: int) -> Any:
    dt = bank_p["lift_proj"]["weight_re"].dtype
    p_scale = 1.0 / math.sqrt(float(max(1, min(ve_ph, d_c))))
    phi = bank_p["phase_table"]["phase_fp32"][idx]
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    return _packed_complex_linear_jax(cs, bank_p["lift_proj"])


def _psi0_highway_jax(x_ri: Any, x0_unit: Any, theta_scalar: Any) -> Any:
    exact = x_ri.dtype == jnp.float32
    xf, th = x_ri.astype(jnp.float32), theta_scalar.astype(jnp.float32)
    th_eff = th * _rsqrt_jax(1.0 + (th / WAVE103_PSI0_MAX_THETA) ** 2, exact)
    nx = jnp.sqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) + WAVE103_NORM_EPS)
    m = jnp.cos(th_eff) * xf + jnp.sin(th_eff) * (x0_unit * nx)
    return (m * (nx * _rsqrt_jax(jnp.sum(m * m, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact))).astype(x_ri.dtype)


def _quad_kerr_jax(z_ri: Any, thresh: Any, dt: Any) -> Any:
    sh = z_ri.astype(jnp.float32) - thresh.astype(jnp.float32)
    up = 0.5 * (sh + jnp.sqrt(sh * sh + WAVE103_KERR_RAMP_EPS))
    return (up * up).astype(dt)


def _ckpt_tag(x: Any, policy: str) -> Any:
    if HAS_JAX and policy == "checkpoint_name_dots_attn":
        return jax.ad_checkpoint.checkpoint_name(x, "dots_attn")
    return x


def _block_forward_from_hoisted(
    x_ri: Any, x0_ri: Any, blk_w: dict[str, Any], attn_aux: tuple[Any, Any, Any, Any], cfg: Wave103JaxModelConfig, meta: tuple[int, float]
) -> Any:
    """Execute one Wave 103 block using hoisted `2x2` real-block GEMMs (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
    window_size, resid_scale = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, dt = int(cfg.d_c), int(cfg.n_heads), x_ri.dtype
    d_h, gate_ch = d_c // n_h, min(16, 2 * d_c)
    pol = str(cfg.remat_policy).strip().lower()

    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _complex_rms_norm_jax(x)

    use_2x2 = "qkv_blk" in blk_w

    # Complex QKV GEMM (`split_4gemm` default is 2.6x faster on TPU MXU than `2x2_block`)
    qkv_ri = _ckpt_tag(_jmm(h, blk_w["qkv_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h, blk_w["qkv_proj"]), pol)
    qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
    qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
    q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

    if ve_ri is not None and "ve_gate" in blk_w and "sa_lambdas" in blk_w:
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["ve_gate"]["weight"].dtype), blk_w["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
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
    a_cfg = Wave103BornAttnConfig(
        window_size=int(window_size),
        vac_eps=cfg.attn_cfg.vac_eps,
        block_q=min(cfg.attn_cfg.block_q, max(8, seq_t)),
        block_k=min(cfg.attn_cfg.block_k, max(8, seq_t)),
        use_pallas=cfg.attn_cfg.use_pallas,
    )
    o_re, o_im = wave103_pallas_flash_born_attention(q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, a_cfg, (doc_ids, vac_floor))
    o_re, o_im = _ckpt_tag(o_re, pol), _ckpt_tag(o_im, pol)

    vn_re, vn_im = _complex_head_unit_norm_jax(v_re, v_im)
    ov_re = jnp.sum(o_re.astype(jnp.float32) * vn_re.astype(jnp.float32) + o_im.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    ov_im = jnp.sum(o_im.astype(jnp.float32) * vn_re.astype(jnp.float32) - o_re.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o_re = (o_re.astype(jnp.float32) - xsa_a * (ov_re * vn_re.astype(jnp.float32) - ov_im * vn_im.astype(jnp.float32))).astype(dt)
    o_im = (o_im.astype(jnp.float32) - xsa_a * (ov_re * vn_im.astype(jnp.float32) + ov_im * vn_re.astype(jnp.float32))).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_ri_f = jnp.concatenate(((jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c), (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c)), axis=-1)
    out_attn = _ckpt_tag(_jmm(o_ri_f, blk_w["out_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(o_ri_f, blk_w["out_proj"]), pol)
    x = x + resid_scale * out_attn

    if "compact_wy" in blk_w:
        wy_p = blk_w["compact_wy"]
        d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        k_ri = _ckpt_tag(_jmm(x, blk_w["wy_k_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(x, wy_p["proj_k"]), pol)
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
    mat_dim, num_mat_h = resolve_wave103_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat, n_tok = num_mat_h * mat_dim * mat_dim, bsz * seq_t
    h_ent = _complex_rms_norm_jax(x)
    if "in_proj" in ent_p:
        h_ent = _packed_complex_linear_jax(h_ent, ent_p["in_proj"])
    # XLA `1x32x32` batched matmul saves ~107 ms/step vs Pallas custom-call barrier (`task-252`/`task-362`).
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

    # Dense Kerr MLP (`split_4gemm` default or hoisted `2x2_block`)
    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    if use_2x2:
        z_ri = _ckpt_tag(_jmm(h_mlp, blk_w["mlp_up_blk"]).astype(dt), pol)
    else:
        z_ri = _ckpt_tag(_packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]}), pol)
    d_hid = z_ri.shape[-1] // 2
    kt = mlp_w["kerr_thresh"]
    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
    if use_2x2:
        mlp_out = _ckpt_tag(_jmm(y_ri, blk_w["mlp_dn_blk"]).astype(dt), pol)
    else:
        mlp_out = _ckpt_tag(_packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]}), pol)
    return x + resid_scale * mlp_out


def _remat_block_fn(cfg: Wave103JaxModelConfig, window_size: int, resid_scale: float, layer_idx: int) -> Any:
    def _fn(x: Any, x0: Any, blk_w: dict[str, Any], cos_4d: Any, sin_4d: Any, doc_ids: Any, ve_ri: Any) -> Any:
        return _block_forward_from_hoisted(x, x0, blk_w, (cos_4d, sin_4d, doc_ids, ve_ri), cfg, (window_size, resid_scale))

    pol = str(cfg.remat_policy).strip().lower()
    if pol == "none" or (pol == "half_2" and layer_idx >= 2) or (pol == "half_6" and layer_idx >= 6):
        return _fn
    if pol == "checkpoint_name_dots_attn":
        return jax.checkpoint(_fn, policy=jax.checkpoint_policies.save_only_these_names("dots_attn"))
    return jax.checkpoint(_fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)


def wave103_forward_features_from_hoisted(hoisted_w: dict[str, Any], tokens: Any, cfg: Wave103JaxModelConfig) -> Any:
    """Compute final normalized trunk features `(B, T, 2*d_c)` from hoisted step weights (promotes 1D `(T,)`)."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    d_c, n_h, n_tot = int(cfg.d_c), int(cfg.n_heads), int(cfg.num_layers)
    doc_ids = jnp.cumsum((idx == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, cfg.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_jax(d_c // n_h, idx.shape[1], dt)
    win_sched = resolve_wave103_window_schedule(n_tot, cfg.attn_cfg.window_size)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    x, n_half, enc_states = x0, n_tot // 2, []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            sk = _rational_sigmoid_01_jax(hoisted_w["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
            x = x + sk * enc_states.pop()
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        x = _remat_block_fn(cfg, win_sched[idx_l], float(cfg.resid_scale), idx_l)(x, x0, hoisted_w["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x)


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _ro_chunked_scan_fn(
        z_chunks: Any, w_eff: Any, w_pos: Any, s_chunks: Any, d_chunks: Any, y_chunks: Any, meta: tuple[int, bool, Wave103ReadoutKernelConfig]
    ) -> Any:
        v_valid, w_transposed, kcfg = meta
        inv_denom = 1.0 / jnp.maximum(jnp.sum(((y_chunks >= 0) & (y_chunks < int(v_valid))).astype(jnp.float32)), 1.0)
        aux_m = (inv_denom, int(v_valid), bool(w_transposed))
        use_pal = bool(kcfg.use_pallas_readout and HAS_PALLAS_TPU)

        def _fwd_s(acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
            zc, sc, dc, yc = xs
            val = wave103_pallas_homodyne_ce_chunk(zc, w_eff, w_pos, (sc, dc), yc, aux_m, kcfg) if use_pal else _jax_one_hot_free_ce_fwd(zc, w_eff, w_pos, (sc, dc), yc, aux_m, kcfg)
            return acc + val, None

        tot, _ = jax.lax.scan(_fwd_s, jnp.array(0.0, dtype=jnp.float32), (z_chunks, s_chunks, d_chunks, y_chunks))
        return tot

    def _ro_chunked_fwd_vjp(
        z_chunks: Any, w_eff: Any, w_pos: Any, s_chunks: Any, d_chunks: Any, y_chunks: Any, meta: tuple[int, bool, Wave103ReadoutKernelConfig]
    ) -> tuple[Any, tuple[Any, ...]]:
        tot = _ro_chunked_scan_fn(z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks, meta)
        return tot, (z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks)

    def _ro_chunked_bwd_vjp(meta: tuple[int, bool, Wave103ReadoutKernelConfig], res: tuple[Any, ...], g_out: Any) -> tuple[Any, Any, Any, Any, Any, None]:
        v_valid, w_transposed, kcfg = meta
        z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks = res
        inv_denom = 1.0 / jnp.maximum(jnp.sum(((y_chunks >= 0) & (y_chunks < int(v_valid))).astype(jnp.float32)), 1.0)
        aux_m = (inv_denom, int(v_valid), bool(w_transposed))
        use_pal = bool(kcfg.use_pallas_readout and HAS_PALLAS_TPU)

        def _bwd_s(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any]]:
            dw_a, dwp_a = acc
            zc, sc, dc, yc = xs
            if use_pal:
                _, vjp_fn = jax.vjp(lambda z, w, wp, s, d: wave103_pallas_homodyne_ce_chunk(z, w, wp, (s, d), yc, aux_m, kcfg), zc, w_eff, w_pos, sc, dc)
                dz_c, dw_c, dwp_c, ds_c, dd_c = vjp_fn(g_out)
            else:
                dz_c, dw_c, dwp_c, (ds_c, dd_c), _ = _jax_one_hot_free_ce_bwd(zc, w_eff, w_pos, (sc, dc), yc, aux_m, kcfg, g_out)
            return (dw_a + dw_c.astype(jnp.float32), dwp_a + dwp_c), (dz_c, ds_c, dd_c)

        init_acc = (jnp.zeros_like(w_eff, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32))
        (dw_tot, dwp_tot), (dz_ch, ds_ch, dd_ch) = jax.lax.scan(_bwd_s, init_acc, (z_chunks, s_chunks, d_chunks, y_chunks))
        return dz_ch, dw_tot.astype(w_eff.dtype), dwp_tot, ds_ch, dd_ch, None

    _ro_chunked_scan_fn.defvjp(_ro_chunked_fwd_vjp, _ro_chunked_bwd_vjp)


def _ro_chunked_scan_loss(
    z_chunks: Any, w_eff: Any, w_pos: Any, s_chunks: Any, d_chunks: Any, y_chunks: Any, meta: tuple[int, bool, Wave103ReadoutKernelConfig]
) -> Any:
    return _ro_chunked_scan_fn(z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks, meta)


def wave103_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any], tokens: Any, targets: Any, cfg: Wave103JaxModelConfig, return_aux: bool = False
) -> Any:
    """Compute scalar CE loss (and optional `stop_gradient(xc_norm)` `(B, T, 2048)` `bf16`) from hoisted weights."""
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    h_ri = wave103_forward_features_from_hoisted(hoisted_w, idx, cfg)

    rc = cfg.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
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

    z_flat = xc_norm.reshape(-1, d_ri)
    y_flat = tgt.reshape(-1).astype(jnp.int32)
    n_tok = z_flat.shape[0]
    c_sz = max(1, min(int(rc.chunk_tokens), n_tok))
    pad_tok = (c_sz - (n_tok % c_sz)) % c_sz
    if pad_tok > 0:
        z_flat = jnp.pad(z_flat, ((0, pad_tok), (0, 0)))
        row_scale = jnp.pad(row_scale, (0, pad_tok))
        row_detune = jnp.pad(row_detune, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)

    n_chunks = z_flat.shape[0] // c_sz
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_sz,
        use_pallas_readout=bool(rc.use_pallas_readout),
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    use_trans = bool(rc.w_eff_transposed_layout) and (not bool(rc.use_pallas_readout))
    loss = _ro_chunked_scan_loss(
        z_flat.reshape(n_chunks, c_sz, d_ri),
        ro_h["w_eff"],
        ro_h["w_pos"],
        row_scale.reshape(n_chunks, c_sz),
        row_detune.reshape(n_chunks, c_sz),
        y_flat.reshape(n_chunks, c_sz),
        (v_valid, use_trans, kcfg),
    )
    if return_aux:
        return loss, jax.lax.stop_gradient(xc_norm)
    return loss


def wave103_jax_forward_features(
    params: dict[str, Any], tokens: Any, cfg: Wave103JaxModelConfig, aux_state: dict[str, Any] | None = None, eval_mode: bool = False
) -> Any:
    """Compute final normalized Wave 103 trunk features `(B, T, 2*d_c)` (`5` args <= 8)."""
    hoisted_w = prepare_wave103_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave103_forward_features_from_hoisted(hoisted_w, tokens, cfg)


def wave103_jax_forward_loss(
    params: dict[str, Any], tokens: Any, targets: Any, cfg: Wave103JaxModelConfig,
    aux_state: dict[str, Any] | None = None, eval_mode: bool = False, return_aux: bool = False,
) -> Any:
    """End-to-end Wave 103 JAX forward loss (`7` args <= 8, promotes 1D `(T,)`)."""
    hoisted_w = prepare_wave103_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave103_forward_loss_from_hoisted(hoisted_w, tokens, targets, cfg, return_aux=return_aux)


__all__ = [
    "WAVE103_ALT_VOCAB_PAD", "WAVE103_B2_CODEBOOK_C", "WAVE103_B2_HASH_PRIMES", "WAVE103_B2_RES_ALPHA",
    "WAVE103_B2_RES_DIM", "WAVE103_B2_SUBSPACE_M", "WAVE103_BOS_TOKEN_ID", "WAVE103_INT8_QMAX",
    "WAVE103_INT8_SCALE_FLOOR", "WAVE103_NORM_EPS", "WAVE103_POLAR_QUINTIC_MAPS", "WAVE103_POW2_VOCAB_PAD",
    "WAVE103_TWO_PI", "WAVE103_VALID_VOCAB_SIZE", "Wave103JaxModelConfig", "Wave103JaxReadoutConfig",
    "compute_wave103_jax_analytical_flops_per_token", "count_wave103_parameter_breakdown",
    "export_wave103_int8_tables", "init_wave103_aux_state", "init_wave103_jax_params",
    "load_torch_pt_into_wave103_jax", "load_wave103_int8_tables_", "materialize_b2_w_vocab_np",
    "prepare_wave103_step_weights", "quantize_w_vocab_int8_", "resolve_wave103_bipartite_layout",
    "resolve_wave103_compact_wy_layers", "resolve_wave103_window_schedule",
    "save_wave103_checkpoint_as_torch_pt", "wave103_forward_features_from_hoisted",
    "wave103_forward_loss_from_hoisted", "wave103_jax_forward_features", "wave103_jax_forward_loss",
    "wave103_jax_params_to_torch_state_dict",
]
