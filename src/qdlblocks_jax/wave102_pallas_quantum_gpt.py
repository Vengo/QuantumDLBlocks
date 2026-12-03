r"""Pure-JAX Pytree Wave 102 Quantum GPT (`P10`): Topologies, Factored Readout, & Bidirectional `.pt` Bridge.

When to Use This Building Block:
- Use `Wave102JaxModelConfig`, `init_wave102_jax_params`, `wave102_jax_forward_loss`, and
  `save_jax_checkpoint_as_torch_pt` / `load_torch_pt_into_jax` to run Wave 102 training & evaluation
  natively in JAX + Pallas (`v5e-1`) while preserving exact mathematical and `.pt` state_dict
  parity with PyTorch Wave 102 (`M1`/`M2`/`M3`/`M4`).

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `P10`):
- Flax-free, Equinox-free plain nested dict pytree enabling single-`jax.jit` `lax.scan` gradient
  accumulation + `jax.checkpoint` per-block remat + Pallas `Flash-Born` / `Compact-WY` / `Bipartite`.
- Supports `{unlooped_8l, looped_k3, looped_k5, unlooped_12l} x {dense_4x, tebd_8x}`,
  `Int8EquatorialPhaseTable` (`INT8_DELTA == 0.0`), and `Wave102UnboundedFactoredReadout`
  ($\mathcal{A}_+$ + `St(2048, 512)` -> `V_pad` + hoisted `w_eff` + `lax.scan` chunked CE).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave102_pallas_kernels import (
    HAS_JAX,
    JaxBornAttnConfig,
    pallas_bipartite_32x32,
    pallas_compact_wy_householder,
    pallas_flash_born_attention,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
WAVE102_VALID_VOCAB_SIZE: int = 50_257
WAVE102_POW2_VOCAB_PAD: int = 65_536
WAVE102_ALT_VOCAB_PAD: int = 50_304
WAVE102_BOS_TOKEN_ID: int = 50_256
WAVE102_NORM_EPS: float = 1.0e-6
WAVE102_ROPE_BASE: float = 1024.0
WAVE102_WINDOW_SIZE: int = 256
WAVE102_READIN_PHASES: int = 512
WAVE102_VE_PHASES: int = 128
WAVE102_NUM_VE_BANKS: int = 3
WAVE102_BIPARTITE_MAT_DIM: int = 32
WAVE102_COMPACT_WY_HEAD_DIM: int = 64
WAVE102_COMPACT_WY_THETA_INIT: float = 0.50
WAVE102_VAC_RAW_INIT: float = 0.25
WAVE102_VAC_SCALE: float = 0.20
WAVE102_XSA_RAW_INIT: float = 0.0
WAVE102_SKIP_RAW_INIT: float = -1.5
WAVE102_PSI0_THETA_INIT: float = 0.08
WAVE102_PSI0_MAX_THETA: float = 0.25
WAVE102_BIPARTITE_PSWAP_INIT: float = 0.35
WAVE102_BIPARTITE_CTRL_PHI_STD: float = 0.20
WAVE102_BIPARTITE_GATE_INIT: float = 0.25
WAVE102_INJECT_RAW_INIT: float = 0.55
WAVE102_INJECT_MAX_ANGLE: float = 0.35 * (math.pi / 2.0)
WAVE102_STEP_PHASE_INIT_STD: float = 0.12
WAVE102_MLP_DENSE_EXPANSION: float = 4.0
WAVE102_TEBD_NUM_BLOCKS: int = 4
WAVE102_TEBD_PAIR_EXPANSION: int = 4
WAVE102_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
WAVE102_UNIFORM_SQRT3: float = math.sqrt(3.0)
WAVE102_KERR_RAMP_EPS: float = 1.0e-3
WAVE102_FACTORED_PROJ_DIM: int = 512
WAVE102_READOUT_CHUNK_TOKENS: int = 512
WAVE102_PARSEVAL_C_STAR: float = 0.50
WAVE102_BETA_FLOOR_FRAC: float = 0.125
WAVE102_BETA_SLOPE_SCALE: float = 0.50
WAVE102_VACUUM_DIM: int = 4
WAVE102_LO_DETUNE_MAX: float = 12.0
WAVE102_HOMODYNE_RAMP_EPS: float = 1.0e-3
WAVE102_HOMODYNE_FLOOR: float = 1.0e-12
WAVE102_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE102_VAC_PROJ_INIT_STD: float = 0.02
WAVE102_SINGLE_FOCK_SCALE: float = 0.125
WAVE102_ZIPF_ALPHA: float = 1.02
WAVE102_ZIPF_ASCII_RANK: float = 16.0
WAVE102_ZIPF_HIGH_BYTE_RANK: float = 4096.0
WAVE102_ZIPF_EOT_RANK: float = 512.0
WAVE102_ZIPF_BPE_OFFSET: float = 224.0
WAVE102_ZIPF_MIN_RANK: float = 32.0
WAVE102_INT8_QMAX: float = 127.0
WAVE102_INT8_SCALE_FLOOR: float = 1.0e-12
WAVE102_POLAR_INIT_STEPS: int = 16
WAVE102_POLAR_FROB_MARGIN: float = 1.01
WAVE102_POLAR_QUINTIC_MAPS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (1.828185, -1.149170, 0.321586),
)
WAVE102_TWO_PI: float = 2.0 * math.pi
WAVE102_MIN_LOOP_SLOTS: int = 5
WAVE102_HOMODYNE_UP_SWITCH: float = 1000.0
WAVE102_HOMODYNE_NEG_CUTOFF: float = -16.0
WAVE102_SAFE_DIV_FLOOR: float = 1.0e-37
WAVE102_SD_BLOCK_SUFFIXES: frozenset[str] = frozenset((
    "block_lambdas qkv_proj.weight_re qkv_proj.weight_im out_proj.weight_re out_proj.weight_im attn_gate.weight vac_raw xsa_raw "
    "sa_lambdas ve_gate.weight compact_wy.proj_k.weight_re compact_wy.proj_k.weight_im compact_wy.alpha_gate_proj.weight compact_wy.theta_wy "
    "entangler.u_a_re entangler.u_a_im entangler.u_b_re entangler.u_b_im entangler.pswap_theta entangler.ctrl_phi entangler.gate_raw "
    "entangler.in_proj.weight_re entangler.in_proj.weight_im entangler.out_proj.weight_re entangler.out_proj.weight_im "
    "mlp.stiefel_up_re mlp.stiefel_up_im mlp.w_down_re mlp.w_down_im mlp.kerr_thresh mlp.stiefel_up_tebd_re mlp.stiefel_up_tebd_im mlp.w_down_tebd_re mlp.w_down_tebd_im"
).split())
WAVE102_SD_REQUIRED_KEYS: frozenset[str] = frozenset((
    "read_in.fat_readin.phase_table.phase_fp32 read_in.fat_readin.lift_proj.weight_re read_in.fat_readin.lift_proj.weight_im "
    "read_in.fat_readin.smear_gate.weight read_in.fat_readin.smear_lambda psi0_highway.theta_x0 "
    "readout.w_sub readout.b_raw readout.povm_theta readout.lo_bias readout.vac_proj.weight readout.lo_proj.weight"
).split())
WAVE102_SD_EXACT_KEYS: frozenset[str] = WAVE102_SD_REQUIRED_KEYS | frozenset(
    "skip_weights loop_injector.proj.weight_re loop_injector.proj.weight_im loop_injector.gamma_raw loop_phase.phase_fp32 readout.u_out".split()
)


@dataclass(frozen=True)
class Wave102JaxReadoutConfig:
    """Factored Vacuum-Homodyne readout config matching PyTorch `FactoredReadoutConfig`."""

    d_model_ri: int = 2048
    proj_dim: int = WAVE102_FACTORED_PROJ_DIM
    vocab_size: int = WAVE102_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE102_POW2_VOCAB_PAD
    chunk_tokens: int = WAVE102_READOUT_CHUNK_TOKENS
    beta_floor_ratio: float = WAVE102_BETA_FLOOR_FRAC
    beta_slope: float = WAVE102_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False


@dataclass(frozen=True)
class Wave102JaxModelConfig:
    """Wave 102 JAX model config supporting unlooped & looped topologies (`<= 12` fields)."""

    d_c: int = 1024
    n_heads: int = 16
    topology_mode: str = "unlooped_8l"
    mlp_mode: str = "dense_4x"
    max_seq_len: int = 2048
    bipartite_mat_dim: int = 0
    ve_num_phases: int = WAVE102_VE_PHASES
    num_ve_banks: int = WAVE102_NUM_VE_BANKS
    bos_token_id: int = WAVE102_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "dots_with_no_batch_dims_saveable"
    attn_cfg: JaxBornAttnConfig = field(default_factory=lambda: JaxBornAttnConfig(window_size=WAVE102_WINDOW_SIZE))
    readout_cfg: Wave102JaxReadoutConfig = field(default_factory=Wave102JaxReadoutConfig)

    def __post_init__(self) -> None:
        canon_dim, _ = resolve_bipartite_layout(int(self.d_c), int(self.bipartite_mat_dim))
        if int(self.bipartite_mat_dim) == 0:
            object.__setattr__(self, "bipartite_mat_dim", canon_dim)


def resolve_topology_spec(topology_mode: str) -> dict[str, Any]:
    """Resolve `(is_looped, num_layers, num_loops, effective_depth, compact_wy_layers)`."""
    mode = str(topology_mode).strip().lower()
    if mode == "unlooped_8l":
        return {"is_looped": False, "num_layers": 8, "num_loops": 1, "effective_depth": 8, "compact_wy": (3, 7)}
    if mode == "unlooped_12l":
        return {"is_looped": False, "num_layers": 12, "num_loops": 1, "effective_depth": 12, "compact_wy": (3, 7, 11)}
    if mode == "looped_k3":
        return {"is_looped": True, "num_layers": 4, "num_loops": 3, "effective_depth": 8, "compact_wy": (2, 3)}
    if mode == "looped_k5":
        return {"is_looped": True, "num_layers": 4, "num_loops": 5, "effective_depth": 12, "compact_wy": (2, 3)}
    raise ValueError(f"Unsupported topology_mode={topology_mode!r}")


def resolve_window_schedule(effective_depth: int, window_size: int, is_looped: bool = False) -> tuple[int, ...]:
    """Hybrid 3:1 unlooped or `Prelude + (W, 0)^K + 0` looped window schedule matching M4."""
    base_win = int(window_size)
    if is_looped:
        k_loops = max(1, (int(effective_depth) - 2) // 2)
        return (base_win,) + (base_win, 0) * k_loops + (0,)
    return tuple(0 if (i % 4 == 3 or i == effective_depth - 1) else base_win for i in range(effective_depth))


def resolve_bipartite_layout(d_c: int, mat_dim_req: int) -> tuple[int, int]:
    """Enforce zero-projection canonical bipartite layout (`1x(32x32)` at `d_c=1024`, `P12` guard)."""
    d_int, req = int(d_c), int(mat_dim_req)
    cands = (WAVE102_BIPARTITE_MAT_DIM,) if d_int == 1024 else (16, 8, 4, 2)
    canon = next(((c, d_int // (c * c)) for c in cands if d_int % (c * c) == 0), None)
    if canon is None:
        raise ValueError(f"Zero-projection bipartite requires d_c divisible by mat_dim^2 (d_c={d_int}).")
    if req not in (0, canon[0]):
        raise ValueError(f"P12 bipartite guard: d_c={d_int} requires bipartite_mat_dim={canon[0]} (or 0), got {req}.")
    return canon


# ==============================================================================
# Pure-NumPy / PyTorch Initialization & Bidirectional `.pt` Bridge
# ==============================================================================
def _np_polar_complex(rows: int, cols: int, rng: np.random.Generator, steps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    gr = rng.standard_normal((rows, cols)).astype(np.float32)
    gi = rng.standard_normal((rows, cols)).astype(np.float32)
    frob = float(np.sqrt(np.sum(gr * gr + gi * gi)))
    denom = 1.05 * frob + WAVE102_NORM_EPS
    xr, xi = gr / denom, gi / denom
    transposed = rows > cols
    if transposed:
        xr, xi = xr.T.copy(), (-xi.T).copy()
    for a, b, c in WAVE102_POLAR_QUINTIC_MAPS[:steps]:
        ar = xr @ xr.T + xi @ xi.T
        ai = xi @ xr.T - xr @ xi.T
        a2r = ar @ ar - ai @ ai
        a2i = ar @ ai + ai @ ar
        pr, pi = b * ar + c * a2r, b * ai + c * a2i
        xr, xi = a * xr + pr @ xr - pi @ xi, a * xi + pr @ xi + pi @ xr
    if transposed:
        xr, xi = xr.T.copy(), (-xi.T).copy()
    return xr.astype(np.float32), xi.astype(np.float32)


def _np_polar_real(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((rows, cols)).astype(np.float32)
    frob = float(np.sqrt(np.sum(g * g))) * WAVE102_POLAR_FROB_MARGIN + WAVE102_NORM_EPS
    x = (g / frob).T.copy()
    for _ in range(WAVE102_POLAR_INIT_STEPS):
        x = 1.5 * x - 0.5 * ((x @ x.T) @ x)
    return x.T.copy().astype(np.float32)


def _np_zipf_povm_theta(vocab_pad: int, valid_vocab: int) -> np.ndarray:
    ranks = np.empty((valid_vocab,), dtype=np.float32)
    ascii_end = min(95, valid_vocab)
    byte_end = min(256, valid_vocab)
    ranks[:ascii_end] = WAVE102_ZIPF_ASCII_RANK
    if byte_end > ascii_end:
        ranks[ascii_end:byte_end] = WAVE102_ZIPF_HIGH_BYTE_RANK
    if valid_vocab > 256:
        bpe_end = valid_vocab - 1 if valid_vocab >= WAVE102_VALID_VOCAB_SIZE else valid_vocab
        ranks[256:bpe_end] = np.maximum(np.arange(256, bpe_end, dtype=np.float32) - WAVE102_ZIPF_BPE_OFFSET, WAVE102_ZIPF_MIN_RANK)
        if valid_vocab >= WAVE102_VALID_VOCAB_SIZE:
            ranks[valid_vocab - 1] = WAVE102_ZIPF_EOT_RANK
    p_zipf = np.power(ranks, -WAVE102_ZIPF_ALPHA)
    p_rel = p_zipf / max(float(np.mean(p_zipf)), WAVE102_INT8_SCALE_FLOOR)
    s_rel = np.sqrt(np.maximum(p_rel, WAVE102_NORM_EPS))
    out = np.zeros((vocab_pad,), dtype=np.float32)
    out[:valid_vocab] = s_rel - (1.0 / s_rel)
    return out


def _np_to_param(arr: np.ndarray, want_bf16: bool) -> Any:
    """Convert NumPy `float32` array into JAX array (if `HAS_JAX`) or bit-exact `uint16`/`float32`."""
    if HAS_JAX:
        ja = jnp.asarray(arr, dtype=jnp.float32)
        return ja.astype(jnp.bfloat16) if want_bf16 else ja
    arr_copy = np.array(arr, dtype=np.float32, copy=True)
    if want_bf16:
        return torch.from_numpy(arr_copy).to(torch.bfloat16).view(torch.uint16).numpy().copy()
    return arr_copy


def _init_packed_linear_dict(in_c: int, out_c: int, rng: np.random.Generator, zero_init: bool, bf16: bool) -> dict[str, Any]:
    if zero_init:
        wr = np.zeros((out_c, in_c), dtype=np.float32)
        wi = np.zeros((out_c, in_c), dtype=np.float32)
    else:
        bound = WAVE102_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, in_c))))
        wr = rng.uniform(-bound, bound, size=(out_c, in_c)).astype(np.float32)
        wi = rng.uniform(-bound, bound, size=(out_c, in_c)).astype(np.float32)
    return {"weight_re": _np_to_param(wr, bf16), "weight_im": _np_to_param(wi, bf16)}


def _init_block_params(
    cfg: Wave102JaxModelConfig,
    use_wy: bool,
    has_ve: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    d_c, n_h = int(cfg.d_c), int(cfg.n_heads)
    bf16 = bool(cfg.bfloat16_weights)
    gate_ch = min(16, 2 * d_c)
    bound_qkv = WAVE102_UNIFORM_SQRT3 * (0.5 / math.sqrt(float(max(1, d_c))))

    blk: dict[str, Any] = {
        "block_lambdas": _np_to_param(np.array([1.0, 0.0], dtype=np.float32), False),
        "qkv_proj": {
            "weight_re": _np_to_param(rng.uniform(-bound_qkv, bound_qkv, (3, d_c, d_c)).astype(np.float32), bf16),
            "weight_im": _np_to_param(rng.uniform(-bound_qkv, bound_qkv, (3, d_c, d_c)).astype(np.float32), bf16),
        },
        "out_proj": _init_packed_linear_dict(d_c, d_c, rng, zero_init=True, bf16=bf16),
        "attn_gate": {"weight": _np_to_param(np.zeros((n_h, gate_ch), dtype=np.float32), bf16)},
        "vac_raw": _np_to_param(np.full((n_h,), WAVE102_VAC_RAW_INIT, dtype=np.float32), False),
        "xsa_raw": _np_to_param(np.full((n_h,), WAVE102_XSA_RAW_INIT, dtype=np.float32), False),
    }
    if has_ve:
        blk["sa_lambdas"] = _np_to_param(np.array([0.5, 0.5], dtype=np.float32), False)
        blk["ve_gate"] = {"weight": _np_to_param(np.zeros((n_h, gate_ch), dtype=np.float32), bf16)}

    if use_wy:
        d_wy_h = min(WAVE102_COMPACT_WY_HEAD_DIM, d_c)
        if d_c % d_wy_h != 0:
            d_wy_h = math.gcd(d_c, WAVE102_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        b_ag = WAVE102_UNIFORM_SQRT3 / math.sqrt(float(max(1, 2 * d_c)))
        blk["compact_wy"] = {
            "proj_k": _init_packed_linear_dict(d_c, d_c, rng, zero_init=False, bf16=bf16),
            "alpha_gate_proj": {"weight": _np_to_param(rng.uniform(-b_ag, b_ag, (h_wy, 2 * d_c)).astype(np.float32), bf16)},
            "theta_wy": _np_to_param(np.full((h_wy,), WAVE102_COMPACT_WY_THETA_INIT, dtype=np.float32), False),
        }

    mat_dim, num_mat_h = resolve_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    ab_p = [(_np_polar_complex(mat_dim, mat_dim, rng), _np_polar_complex(mat_dim, mat_dim, rng)) for _ in range(num_mat_h)]
    ent: dict[str, Any] = {
        "u_a_re": _np_to_param(np.stack([p[0][0] for p in ab_p], 0), bf16),
        "u_a_im": _np_to_param(np.stack([p[0][1] for p in ab_p], 0), bf16),
        "u_b_re": _np_to_param(np.stack([p[1][0] for p in ab_p], 0), bf16),
        "u_b_im": _np_to_param(np.stack([p[1][1] for p in ab_p], 0), bf16),
        "pswap_theta": _np_to_param(np.full((num_mat_h,), WAVE102_BIPARTITE_PSWAP_INIT, dtype=np.float32), False),
        "ctrl_phi": _np_to_param(rng.uniform(-WAVE102_BIPARTITE_CTRL_PHI_STD, WAVE102_BIPARTITE_CTRL_PHI_STD, (num_mat_h, mat_dim, mat_dim)).astype(np.float32), False),
        "gate_raw": _np_to_param(np.array(WAVE102_BIPARTITE_GATE_INIT, dtype=np.float32), False),
    }
    if flat_mat != d_c:
        ent["in_proj"] = _init_packed_linear_dict(d_c, flat_mat, rng, zero_init=False, bf16=bf16)
        ent["out_proj"] = _init_packed_linear_dict(flat_mat, d_c, rng, zero_init=False, bf16=bf16)
    blk["entangler"] = ent

    if cfg.mlp_mode == "tebd_8x":
        k_blk = WAVE102_TEBD_NUM_BLOCKS
        d_pair = 2 * (d_c // k_blk)
        d_reg_hid = WAVE102_TEBD_PAIR_EXPANSION * d_pair
        uv_p = [_np_polar_complex(d_reg_hid, d_pair, rng) for _ in range(k_blk)]
        blk["mlp"] = {
            "stiefel_up_tebd_re": _np_to_param(np.stack([p[0] for p in uv_p], 0), bf16),
            "stiefel_up_tebd_im": _np_to_param(np.stack([p[1] for p in uv_p], 0), bf16),
            "kerr_thresh": _np_to_param(np.zeros((k_blk, 1, 2 * d_reg_hid), dtype=np.float32), False),
            "w_down_tebd_re": _np_to_param(np.zeros((k_blk, d_pair, d_reg_hid), dtype=np.float32), bf16),
            "w_down_tebd_im": _np_to_param(np.zeros((k_blk, d_pair, d_reg_hid), dtype=np.float32), bf16),
        }
    else:
        raw_hid = max(16, int(round(float(d_c) * WAVE102_MLP_DENSE_EXPANSION)))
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


def init_wave102_jax_params(cfg: Wave102JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize a complete Wave 102 pure-JAX nested parameter dict pytree."""
    rng = np.random.default_rng(int(seed))
    d_c = int(cfg.d_c)
    v_pad = int(cfg.readout_cfg.vocab_pad)
    v_valid = int(cfg.readout_cfg.vocab_size)
    bf16 = bool(cfg.bfloat16_weights)
    topo = resolve_topology_spec(cfg.topology_mode)

    n_ph_in = min(WAVE102_READIN_PHASES, d_c)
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

    n_ve = int(cfg.num_ve_banks)
    n_ph_ve = min(int(cfg.ve_num_phases), d_c)
    ve_banks = {}
    for i in range(n_ve):
        ve_banks[str(i)] = {
            "phase_table": {"phase_fp32": _np_to_param(rng.uniform(-math.pi, math.pi, (v_pad, n_ph_ve)).astype(np.float32), False)},
            "lift_proj": _init_packed_linear_dict(n_ph_ve, d_c, rng, zero_init=False, bf16=bf16),
        }

    params: dict[str, Any] = {
        "read_in": read_in,
        "ve_banks": ve_banks,
        "psi0_highway": {"theta_x0": _np_to_param(np.full((topo["effective_depth"],), WAVE102_PSI0_THETA_INIT, dtype=np.float32), False)},
    }

    if topo["is_looped"]:
        max_loops = max(WAVE102_MIN_LOOP_SLOTS, int(topo["num_loops"]))
        ur_inj, ui_inj = _np_polar_complex(d_c, d_c, rng)
        lp_ph = rng.normal(0.0, WAVE102_STEP_PHASE_INIT_STD, (max_loops, d_c)).astype(np.float32)
        lp_ph = np.mod(lp_ph + math.pi, WAVE102_TWO_PI) - math.pi
        params["prelude_blocks"] = {"0": _init_block_params(cfg, False, (n_ve >= 1), rng)}
        params["core_blocks"] = {
            "0": _init_block_params(cfg, False, (n_ve >= 3), rng),
            "1": _init_block_params(cfg, True, False, rng),
        }
        params["coda_blocks"] = {"0": _init_block_params(cfg, True, (n_ve >= 1), rng)}
        params["loop_injector"] = {
            "proj": {"weight_re": _np_to_param(ur_inj, bf16), "weight_im": _np_to_param(ui_inj, bf16)},
            "gamma_raw": _np_to_param(np.full((max_loops,), WAVE102_INJECT_RAW_INIT, dtype=np.float32), False),
        }
        params["loop_phase"] = {"phase_fp32": _np_to_param(lp_ph, False)}
    else:
        n_layers = int(topo["num_layers"])
        wy_set = set(topo["compact_wy"])
        params["skip_weights"] = _np_to_param(np.full((n_layers // 2,), WAVE102_SKIP_RAW_INIT, dtype=np.float32), False)
        params["blocks"] = {
            str(i): _init_block_params(cfg, (i in wy_set), (i < n_ve or (n_layers - 1 - i) < n_ve), rng)
            for i in range(n_layers)
        }

    d_ri = 2 * d_c
    proj_dim = int(cfg.readout_cfg.proj_dim)
    d_eff = proj_dim if proj_dim > 0 else d_ri
    w_init = rng.standard_normal((v_pad, d_eff)).astype(np.float32)
    w_init = w_init / np.sqrt(np.sum(w_init * w_init, axis=-1, keepdims=True) + WAVE102_NORM_EPS)
    w_init[v_valid:] = 0.0
    readout: dict[str, Any] = {
        "w_sub": _np_to_param(w_init, bf16),
        "b_raw": _np_to_param(np.array(0.0, dtype=np.float32), False),
        "povm_theta": _np_to_param(_np_zipf_povm_theta(v_pad, v_valid), False),
        "lo_bias": _np_to_param(np.array(0.0, dtype=np.float32), False),
        "vac_proj": {"weight": _np_to_param(rng.normal(0.0, WAVE102_VAC_PROJ_INIT_STD, (WAVE102_VACUUM_DIM, d_ri)).astype(np.float32), bf16)},
        "lo_proj": {"weight": _np_to_param(np.zeros((1, d_ri), dtype=np.float32), bf16)},
    }
    if proj_dim > 0:
        readout["u_out"] = _np_to_param(_np_polar_real(d_ri, proj_dim, rng), bf16)
    params["readout"] = readout
    return params


def _flatten_params(tree: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            sub_k = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_params(v, sub_k))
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


def _jax_leaf_to_torch_tensor(val: Any) -> torch.Tensor:
    if HAS_JAX and isinstance(val, jax.Array):
        if val.dtype == jnp.bfloat16:
            u16 = np.asarray(jax.lax.bitcast_convert_type(val, jnp.uint16))
            return torch.from_numpy(np.array(u16, copy=True)).view(torch.bfloat16)
        return torch.from_numpy(np.array(np.asarray(val), copy=True))
    arr = np.asarray(val)
    if arr.dtype == np.uint16:
        return torch.from_numpy(np.array(arr, copy=True)).view(torch.bfloat16)
    return torch.from_numpy(np.array(arr, copy=True))


def _torch_tensor_to_jax_leaf(ten: torch.Tensor) -> Any:
    t_cpu = ten.detach().cpu().contiguous()
    if t_cpu.dtype == torch.bfloat16:
        u16 = t_cpu.view(torch.uint16).numpy().copy()
        if HAS_JAX:
            return jax.lax.bitcast_convert_type(jnp.asarray(u16, dtype=jnp.uint16), jnp.bfloat16)
        return u16
    arr = t_cpu.numpy().copy()
    return jnp.asarray(arr) if HAS_JAX else arr


def jax_params_to_torch_state_dict(params: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Convert nested JAX Wave 102 pytree into a PyTorch `state_dict` (bit-exact `bfloat16`)."""
    flat = _flatten_params(params)
    return {k: _jax_leaf_to_torch_tensor(v) for k, v in flat.items()}


def _is_valid_wave102_sd_key(k: str) -> bool:
    if k in WAVE102_SD_EXACT_KEYS:
        return True
    parts = k.split(".")
    if len(parts) < 3 or not parts[1].isdigit():
        return False
    suffix = ".".join(parts[2:])
    if parts[0] == "ve_banks":
        return suffix in ("phase_table.phase_fp32", "lift_proj.weight_re", "lift_proj.weight_im")
    return parts[0] in ("blocks", "prelude_blocks", "core_blocks", "coda_blocks") and suffix in WAVE102_SD_BLOCK_SUFFIXES


def torch_state_dict_to_jax_params(state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Convert a PyTorch Wave 102 `state_dict` into a nested JAX parameter dict pytree."""
    for k in state_dict:
        if not _is_valid_wave102_sd_key(k):
            raise KeyError(f"Unknown Wave 102 state_dict key: {k!r}")
    missing = WAVE102_SD_REQUIRED_KEYS - state_dict.keys()
    loop_pfx = ("prelude_blocks.", "core_blocks.", "coda_blocks.", "loop_")
    has_unlooped = "skip_weights" in state_dict and "blocks.0.block_lambdas" in state_dict and not any(k.startswith(loop_pfx) for k in state_dict)
    has_looped = all(p in state_dict for p in ("prelude_blocks.0.block_lambdas", "core_blocks.0.block_lambdas", "coda_blocks.0.block_lambdas", "loop_injector.gamma_raw", "loop_phase.phase_fp32")) and not any(k == "skip_weights" or k.startswith("blocks.") for k in state_dict)
    if missing or not (has_unlooped ^ has_looped):
        raise KeyError(f"Incomplete Wave 102 state_dict (missing={sorted(missing)})")
    return _unflatten_params({k: _torch_tensor_to_jax_leaf(v) for k, v in state_dict.items()})


def save_jax_checkpoint_as_torch_pt(
    ckpt_path: Path | str,
    params: dict[str, Any],
    cfg: Wave102JaxModelConfig,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save JAX Wave 102 checkpoint as M3-compatible `.pt` (`{"model", "cfg", "meta"}`)."""
    out_p = Path(ckpt_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(cfg)
    cfg_dict["complex_dim"] = int(cfg.d_c)
    cfg_dict["num_heads"] = int(cfg.n_heads)
    payload = {"model": jax_params_to_torch_state_dict(params), "cfg": cfg_dict, "meta": dict(meta or {})}
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_p)
    return out_p


def load_torch_pt_into_jax(ckpt_path: Path | str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load `.pt` checkpoint into `(jax_params, cfg_dict, meta)` cleanly."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"]
    return torch_state_dict_to_jax_params(sd), dict(blob.get("cfg", {})), dict(blob.get("meta", {}))


# ==============================================================================
# Analytical FLOPs & Parameter Breakdown (`Wave 102` / `M2` / `P10`)
# ==============================================================================
def count_jax_parameter_breakdown(params: dict[str, Any]) -> dict[str, int]:
    """Count parameter totals matching PyTorch `count_parameter_breakdown`."""
    flat = _flatten_params(params)
    tot = sum(int(np.asarray(v).size) for v in flat.values())
    ri = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("read_in."))
    ve = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("ve_banks."))
    ro = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith("readout."))
    trunk = sum(int(np.asarray(v).size) for k, v in flat.items() if k.startswith(("blocks.", "prelude_blocks.", "core_blocks.", "coda_blocks.", "loop_injector.", "loop_phase.")))
    return {"total_params": tot, "trunk_params": trunk, "ve_params": ve, "readin_params": ri, "readout_params": ro}


def _tiled_attn_k_per_tok(seq_len: int, win: int, block_q: int) -> float:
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
    d_h = min(WAVE102_COMPACT_WY_HEAD_DIM, d_c)
    if d_c % d_h != 0:
        d_h = math.gcd(d_c, WAVE102_COMPACT_WY_HEAD_DIM)
    h_wy = d_c // d_h
    c_sz = 32
    t_pad = ((seq_len + c_sz - 1) // c_sz) * c_sz
    n_blk = max(1, t_pad // c_sz)
    blk_pt = float(h_wy * n_blk) / float(max(1, seq_len))
    proj_fwd = 8.0 * float(d_c * d_c) + 2.0 * float(2 * d_c * h_wy)
    gram_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h))

    def _rec_inv(c: int) -> float:
        if c <= 4 or (c % 2) != 0:
            n_sq = max(0, int(math.ceil(math.log2(max(2, c)))) - 1)
            return float(n_sq) * 2.0 * (2.0 * float(2 * c) ** 3)
        mid = c // 2
        return 2.0 * _rec_inv(mid) + 2.0 * (8.0 * float(mid) ** 3)

    inv_fwd = blk_pt * _rec_inv(c_sz)
    q_fwd = blk_pt * (8.0 * float(c_sz * c_sz * d_h) + 8.0 * float(d_h * c_sz * d_h))
    scan_pairs = sum(n_blk - (1 << s) for s in range(int(math.ceil(math.log2(max(1, n_blk))))) if (1 << s) < n_blk)
    scan_fwd = (float(h_wy * scan_pairs) / float(max(1, seq_len))) * (8.0 * float(d_h) ** 3)
    apply_fwd = blk_pt * (8.0 * float(c_sz * d_h * d_h) + 8.0 * float(c_sz * d_h * c_sz) + 8.0 * float(c_sz) ** 3 + 8.0 * float(c_sz * c_sz * d_h))
    return float(num_wy_layers) * (proj_fwd + gram_fwd + inv_fwd + q_fwd + scan_fwd + apply_fwd)


def compute_wave102_jax_analytical_flops_per_token(cfg: Wave102JaxModelConfig, seq_len: int) -> dict[str, float]:
    """Compute exact algorithmic (`model_flops_per_tok`) & executed (`executed_flops_per_tok`) FLOPs/tok."""
    d_c, n_h, t_len = int(cfg.d_c), int(cfg.n_heads), int(seq_len)
    topo = resolve_topology_spec(cfg.topology_mode)
    eff_depth = int(topo["effective_depth"])
    n_ve = int(cfg.num_ve_banks)
    used_ve = min(n_ve, eff_depth)

    n_ph_in = min(WAVE102_READIN_PHASES, d_c)
    n_ph_ve = min(int(cfg.ve_num_phases), d_c)
    readin_fwd = 8.0 * float(n_ph_in * d_c) + 2.0 * float(min(16, 2 * d_c)) * (float(max(0, t_len - 1)) / float(max(1, t_len)))
    ve_bank_fwd = 8.0 * float(n_ph_ve * d_c)
    ve_fwd = float(n_ve) * ve_bank_fwd

    mat_dim, num_mat_h = resolve_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    ent_proj_fwd = (16.0 * float(d_c * flat_mat)) if flat_mat != d_c else 0.0
    ent_bmm_fwd = float(num_mat_h) * (16.0 * float(mat_dim) ** 3)
    raw_hid = max(16, int(round(float(d_c) * WAVE102_MLP_DENSE_EXPANSION)))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid
    mlp_fwd = 16.0 * float(d_c * d_hid)  # dense_4x and tebd_8x are exact Iso-FLOP (64 * d_c^2)
    gate_ch = min(16, 2 * d_c)
    layer_non_attn = 8.0 * 3.0 * float(d_c * d_c) + 8.0 * float(d_c * d_c) + 4.0 * float(gate_ch * n_h) + ent_proj_fwd + ent_bmm_fwd + mlp_fwd

    win_sched = resolve_window_schedule(eff_depth, cfg.attn_cfg.window_size, is_looped=bool(topo["is_looped"]))
    attn_fwd_sum, attn_exec_sum = 0.0, 0.0
    for win in win_sched:
        k_eff = _tiled_attn_k_per_tok(t_len, win, cfg.attn_cfg.block_q)
        attn_fwd_sum += 12.0 * float(d_c) * k_eff
        attn_exec_sum += 44.0 * float(d_c) * k_eff

    num_wy_eff = (int(topo["num_loops"]) + 1) if topo["is_looped"] else len(topo["compact_wy"])
    wy_fwd = _compact_wy_fwd_flops_per_tok(d_c, t_len, num_wy_eff)
    inj_fwd = (max(0, int(topo["num_loops"]) - 1) * 8.0 * float(d_c * d_c)) if topo["is_looped"] else 0.0

    d_ri = 2 * d_c
    d_eff = int(cfg.readout_cfg.proj_dim) if int(cfg.readout_cfg.proj_dim) > 0 else d_ri
    proj_fwd = (2.0 * float(d_ri * d_eff)) if int(cfg.readout_cfg.proj_dim) > 0 else 0.0
    vocab_fwd = 2.0 * float(d_eff * int(cfg.readout_cfg.vocab_pad))
    readout_fwd = proj_fwd + vocab_fwd + 2.0 * float(d_ri * 5)

    total_fwd = readin_fwd + ve_fwd + float(eff_depth) * layer_non_attn + attn_fwd_sum + wy_fwd + inj_fwd + readout_fwd
    model_fwd_bwd = 3.0 * total_fwd
    recompute_extra = (float(eff_depth) * layer_non_attn + attn_fwd_sum + wy_fwd + inj_fwd) if cfg.remat_policy != "none" else 0.0
    executed_fwd_bwd = (
        3.0 * readin_fwd
        + (float(n_ve) + 2.0 * float(used_ve)) * ve_bank_fwd
        + 3.0 * (float(eff_depth) * layer_non_attn + wy_fwd + inj_fwd + readout_fwd)
        + attn_exec_sum
        + recompute_extra
    )
    return {
        "fwd_flops_per_tok": float(total_fwd),
        "model_flops_per_tok": float(model_fwd_bwd),
        "executed_flops_per_tok": float(executed_fwd_bwd),
    }


# ==============================================================================
# Pure-JAX Forward Primitives (`0` `exp`/`sigmoid`/`tanh`/`relu`/`complex64`)
# ==============================================================================
def _rsqrt_acc(x: Any, exact: bool) -> Any:
    return (1.0 / jnp.sqrt(x)) if exact else jax.lax.rsqrt(x)


def _complex_rms_norm_jax(x_ri: Any, eps: float = WAVE102_NORM_EPS) -> Any:
    x_f = x_ri.astype(jnp.float32)
    inv_rms = _rsqrt_acc(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + float(eps), x_ri.dtype == jnp.float32)
    return (x_f * inv_rms).astype(x_ri.dtype)


def _rational_sigmoid_01_jax(u: Any, exact: bool = False) -> Any:
    return 0.5 + 0.5 * u * _rsqrt_acc(1.0 + u * u, exact)


def _complex_head_unit_norm_jax(z_re: Any, z_im: Any, eps: float = WAVE102_NORM_EPS) -> tuple[Any, Any]:
    r_f, i_f = z_re.astype(jnp.float32), z_im.astype(jnp.float32)
    inv = _rsqrt_acc(jnp.sum(r_f * r_f + i_f * i_f, axis=-1, keepdims=True) + float(eps), z_re.dtype == jnp.float32)
    return (r_f * inv).astype(z_re.dtype), (i_f * inv).astype(z_im.dtype)


def _int8_phase_ste_jax(phase_fp32: Any, idx: Any) -> Any:
    phi = phase_fp32[idx]
    q = ((jnp.round(phi * (128.0 / math.pi)).astype(jnp.int32) + 128) & 255) - 128
    phi_q = q.astype(jnp.float32) * (math.pi / 128.0)
    return jax.lax.stop_gradient(phi_q) + (phi - jax.lax.stop_gradient(phi))


def _jmm(a: Any, b: Any) -> Any:
    """TPU-accurate matmul: `HIGHEST` (full FP32) when `a.dtype == float32`, else fast BF16 MXU."""
    prec = jax.lax.Precision.HIGHEST if a.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    return jnp.matmul(a, b, preferred_element_type=jnp.float32, precision=prec)


def _complex_linear_split_jax(xr: Any, xi: Any, lp: dict[str, Any]) -> Any:
    dt = xr.dtype
    wr, wi = lp["weight_re"].astype(dt), lp["weight_im"].astype(dt)
    orr = _jmm(xr, wr.T) - _jmm(xi, wi.T)
    oii = _jmm(xr, wi.T) + _jmm(xi, wr.T)
    return jnp.concatenate((orr.astype(dt), oii.astype(dt)), axis=-1)


def _packed_complex_linear_jax(x_ri: Any, lp: dict[str, Any]) -> Any:
    """Split 4-GEMM complex linear `(x_re, x_im) @ (W_re, W_im)^T` without HBM weight concatenation."""
    half = x_ri.shape[-1] // 2
    return _complex_linear_split_jax(x_ri[..., :half], x_ri[..., half:], lp)


def _rope_cos_sin_jax(head_dim: int, seq_len: int, dt: Any) -> tuple[Any, Any]:
    rot_dims = max(1, head_dim // 2)
    rot_freq = 1.0 / (WAVE102_ROPE_BASE ** (jnp.arange(rot_dims, dtype=jnp.float32) / float(rot_dims)))
    inv_freq = jnp.concatenate((rot_freq, jnp.zeros((head_dim - rot_dims,), dtype=jnp.float32)), axis=0)
    ang = jnp.arange(seq_len, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    return jnp.cos(ang).astype(dt)[None, None, :, :], jnp.sin(ang).astype(dt)[None, None, :, :]


def _apply_half_key_shift_jax(k_re: Any, k_im: Any, doc_ids: Any) -> tuple[Any, Any]:
    d_h = k_re.shape[-1]
    split = d_h // 2
    if split == 0 or k_re.shape[2] <= 1:
        return k_re, k_im
    same_doc = doc_ids[:, None, 1:, None] == doc_ids[:, None, :-1, None]
    kr_hi = jnp.concatenate((k_re[:, :, :1, split:], jnp.where(same_doc, k_re[:, :, :-1, split:], k_re[:, :, 1:, split:])), axis=2)
    ki_hi = jnp.concatenate((k_im[:, :, :1, split:], jnp.where(same_doc, k_im[:, :, :-1, split:], k_im[:, :, 1:, split:])), axis=2)
    return jnp.concatenate((k_re[:, :, :, :split], kr_hi), axis=-1), jnp.concatenate((k_im[:, :, :, :split], ki_hi), axis=-1)


def _readin_forward_jax(ri_p: dict[str, Any], idx: Any, doc_ids: Any, d_c: int) -> Any:
    fr = ri_p["fat_readin"]
    dt = fr["lift_proj"]["weight_re"].dtype
    n_ph = min(WAVE102_READIN_PHASES, d_c)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = _int8_phase_ste_jax(fr["phase_table"]["phase_fp32"], idx)
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    x_ri = _packed_complex_linear_jax(cs, fr["lift_proj"])
    if idx.shape[1] > 1:
        smear_ch = min(16, 2 * d_c)
        g_in = x_ri[:, 1:, :smear_ch].astype(fr["smear_gate"]["weight"].dtype)
        g_raw = _jmm(g_in, fr["smear_gate"]["weight"].T)
        g_rat = fr["smear_lambda"].astype(jnp.float32) * _rational_sigmoid_01_jax(g_raw, dt == jnp.float32)
        g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1])[:, :, None].astype(jnp.float32)
        x_ri = jnp.concatenate((x_ri[:, :1], x_ri[:, 1:] + g_rat.astype(dt) * x_ri[:, :-1]), axis=1)
    return _complex_rms_norm_jax(x_ri)


def _ve_forward_jax(bank_p: dict[str, Any], idx: Any, d_c: int, ve_ph: int) -> Any:
    dt = bank_p["lift_proj"]["weight_re"].dtype
    p_scale = 1.0 / math.sqrt(float(max(1, min(ve_ph, d_c))))
    phi = _int8_phase_ste_jax(bank_p["phase_table"]["phase_fp32"], idx)
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    return _packed_complex_linear_jax(cs, bank_p["lift_proj"])


def _psi0_highway_jax(x_ri: Any, x0_unit: Any, theta_scalar: Any) -> Any:
    exact = x_ri.dtype == jnp.float32
    xf = x_ri.astype(jnp.float32)
    th = theta_scalar.astype(jnp.float32)
    th_eff = th * _rsqrt_acc(1.0 + (th / WAVE102_PSI0_MAX_THETA) ** 2, exact)
    nx = jnp.sqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) + WAVE102_NORM_EPS)
    m = jnp.cos(th_eff) * xf + jnp.sin(th_eff) * (x0_unit * nx)
    return (m * (nx * _rsqrt_acc(jnp.sum(m * m, axis=-1, keepdims=True) + WAVE102_NORM_EPS, exact))).astype(x_ri.dtype)


def _quad_kerr_jax(z_ri: Any, thresh: Any, dt: Any) -> Any:
    sh = z_ri.astype(jnp.float32) - thresh.astype(jnp.float32)
    up = 0.5 * (sh + jnp.sqrt(sh * sh + WAVE102_KERR_RAMP_EPS))
    return (up * up).astype(dt)


def _mlp_forward_jax(x_ri: Any, mlp_p: dict[str, Any], cfg: Wave102JaxModelConfig) -> Any:
    dt = x_ri.dtype
    d_c = int(cfg.d_c)
    h = _complex_rms_norm_jax(x_ri)
    if cfg.mlp_mode == "tebd_8x":
        k_blk = WAVE102_TEBD_NUM_BLOCKS
        d_reg = d_c // k_blk
        d_pair = 2 * d_reg
        d_reg_hid = WAVE102_TEBD_PAIR_EXPANSION * d_pair
        frame_scale = math.sqrt(float(d_reg_hid) / float(d_pair))
        n_tok = h.shape[0] * h.shape[1]
        h_flat = h.reshape(n_tok, 2 * d_c)
        h_re, h_im = h_flat[:, :d_c], h_flat[:, d_c:]
        b_re = jnp.swapaxes(h_re.reshape(n_tok, k_blk, d_reg), 0, 1)
        b_im = jnp.swapaxes(h_im.reshape(n_tok, k_blk, d_reg), 0, 1)
        p_re = jnp.concatenate((b_re, jnp.roll(b_re, -1, axis=0)), axis=-1)
        p_im = jnp.concatenate((b_im, jnp.roll(b_im, -1, axis=0)), axis=-1)
        p_ri = jnp.concatenate((p_re, p_im), axis=-1)

        ur, ui = mlp_p["stiefel_up_tebd_re"].astype(dt), mlp_p["stiefel_up_tebd_im"].astype(dt)
        pr_in, pi_in = p_ri[..., :d_pair], p_ri[..., d_pair:]
        zr = (_jmm(pr_in, jnp.swapaxes(ur, -1, -2)) - _jmm(pi_in, jnp.swapaxes(ui, -1, -2))) * frame_scale
        zi = (_jmm(pr_in, jnp.swapaxes(ui, -1, -2)) + _jmm(pi_in, jnp.swapaxes(ur, -1, -2))) * frame_scale
        kt = mlp_p["kerr_thresh"]
        yr = _quad_kerr_jax(zr, kt[:, :, :d_reg_hid], dt)
        yi = _quad_kerr_jax(zi, kt[:, :, d_reg_hid:], dt)

        dr, di = mlp_p["w_down_tebd_re"].astype(dt), mlp_p["w_down_tebd_im"].astype(dt)
        or_tebd = _jmm(yr, jnp.swapaxes(dr, -1, -2)) - _jmm(yi, jnp.swapaxes(di, -1, -2))
        oi_tebd = _jmm(yr, jnp.swapaxes(di, -1, -2)) + _jmm(yi, jnp.swapaxes(dr, -1, -2))
        l_re, r_re = or_tebd[:, :, :d_reg], or_tebd[:, :, d_reg:d_pair]
        l_im, r_im = oi_tebd[:, :, :d_reg], oi_tebd[:, :, d_reg:d_pair]
        fold_re = (l_re + jnp.roll(r_re, 1, axis=0)) * WAVE102_INV_SQRT2
        fold_im = (l_im + jnp.roll(r_im, 1, axis=0)) * WAVE102_INV_SQRT2
        out_re = jnp.swapaxes(fold_re, 0, 1).reshape(n_tok, d_c)
        out_im = jnp.swapaxes(fold_im, 0, 1).reshape(n_tok, d_c)
        return jnp.concatenate((out_re, out_im), axis=-1).reshape(*x_ri.shape[:-1], 2 * d_c).astype(dt)

    hr, hi = h[..., :d_c], h[..., d_c:]
    ur, ui = mlp_p["stiefel_up_re"].astype(dt), mlp_p["stiefel_up_im"].astype(dt)
    d_hid = ur.shape[0]
    frame_scale = math.sqrt(float(d_hid) / float(d_c))
    zr = (_jmm(hr, ur.T) - _jmm(hi, ui.T)) * frame_scale
    zi = (_jmm(hr, ui.T) + _jmm(hi, ur.T)) * frame_scale
    kt = mlp_p["kerr_thresh"]
    yr = _quad_kerr_jax(zr, kt[:d_hid], dt)
    yi = _quad_kerr_jax(zi, kt[d_hid:], dt)
    dr, di = mlp_p["w_down_re"].astype(dt), mlp_p["w_down_im"].astype(dt)
    orr = _jmm(yr, dr.T) - _jmm(yi, di.T)
    oii = _jmm(yr, di.T) + _jmm(yi, dr.T)
    return jnp.concatenate((orr.astype(dt), oii.astype(dt)), axis=-1)


def _block_forward_jax(
    x_ri: Any,
    x0_ri: Any,
    blk_p: dict[str, Any],
    attn_aux: tuple[Any, Any, Any, Any],
    cfg: Wave102JaxModelConfig,
    meta: tuple[int, float],
) -> Any:
    """Execute one Wave 102 quantum block (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
    window_size, resid_scale = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h = int(cfg.d_c), int(cfg.n_heads)
    d_h = d_c // n_h
    dt = x_ri.dtype
    gate_ch = min(16, 2 * d_c)

    bl = blk_p["block_lambdas"].astype(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _complex_rms_norm_jax(x)

    hr, hi = h[..., :d_c], h[..., d_c:]
    wr_qkv = blk_p["qkv_proj"]["weight_re"].astype(dt).reshape(3 * d_c, d_c)
    wi_qkv = blk_p["qkv_proj"]["weight_im"].astype(dt).reshape(3 * d_c, d_c)
    qkv_re = (_jmm(hr, wr_qkv.T) - _jmm(hi, wi_qkv.T)).astype(dt).reshape(bsz, seq_t, 3, n_h, d_h)
    qkv_im = (_jmm(hr, wi_qkv.T) + _jmm(hi, wr_qkv.T)).astype(dt).reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
    q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

    if ve_ri is not None and "ve_gate" in blk_p and "sa_lambdas" in blk_p:
        ve_re = ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h)
        ve_im = ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_p["ve_gate"]["weight"].dtype), blk_p["ve_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
        s0, s1 = blk_p["sa_lambdas"][0].astype(dt), blk_p["sa_lambdas"][1].astype(dt)
        v_re, v_im = s0 * v_re + s1 * (ve_re * vg), s0 * v_im + s1 * (ve_im * vg)

    q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(q_re, 1, 2), jnp.swapaxes(q_im, 1, 2))
    k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(k_re, 1, 2), jnp.swapaxes(k_im, 1, 2))
    v_re, v_im = jnp.swapaxes(v_re, 1, 2), jnp.swapaxes(v_im, 1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
    if window_size == 0 and seq_t > 1:
        k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)

    qk_scale = float(d_h) ** 0.25
    vr = blk_p["vac_raw"].astype(jnp.float32)
    vac_floor = WAVE102_NORM_EPS + WAVE102_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    a_cfg = JaxBornAttnConfig(
        window_size=int(window_size),
        vac_eps=cfg.attn_cfg.vac_eps,
        block_q=min(cfg.attn_cfg.block_q, max(8, seq_t)),
        block_k=min(cfg.attn_cfg.block_k, max(8, seq_t)),
        use_pallas=cfg.attn_cfg.use_pallas,
    )
    o_re, o_im = pallas_flash_born_attention(
        q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, a_cfg, (doc_ids, vac_floor)
    )

    vn_re, vn_im = _complex_head_unit_norm_jax(v_re, v_im)
    ov_re = jnp.sum(o_re.astype(jnp.float32) * vn_re.astype(jnp.float32) + o_im.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    ov_im = jnp.sum(o_im.astype(jnp.float32) * vn_re.astype(jnp.float32) - o_re.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_p["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_acc(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o_re = (o_re.astype(jnp.float32) - xsa_a * (ov_re * vn_re.astype(jnp.float32) - ov_im * vn_im.astype(jnp.float32))).astype(dt)
    o_im = (o_im.astype(jnp.float32) - xsa_a * (ov_re * vn_im.astype(jnp.float32) + ov_im * vn_re.astype(jnp.float32))).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_p["attn_gate"]["weight"].dtype), blk_p["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_re_f = (jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c)
    o_im_f = (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c)
    x = x + resid_scale * _complex_linear_split_jax(o_re_f, o_im_f, blk_p["out_proj"])

    if "compact_wy" in blk_p:
        wy_p = blk_p["compact_wy"]
        d_wy_h = min(WAVE102_COMPACT_WY_HEAD_DIM, d_c)
        if d_c % d_wy_h != 0:
            d_wy_h = math.gcd(d_c, WAVE102_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        k_ri = _packed_complex_linear_jax(x, wy_p["proj_k"])
        v_r_wy, v_i_wy = _complex_head_unit_norm_jax(
            jnp.swapaxes(k_ri[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
            jnp.swapaxes(k_ri[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        )
        g_raw = _jmm(x.astype(wy_p["alpha_gate_proj"]["weight"].dtype), wy_p["alpha_gate_proj"]["weight"].T)
        alpha = jnp.swapaxes(wy_p["theta_wy"].astype(jnp.float32)[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).astype(dt), ((-2.0 * alpha) / den_wy).astype(dt)
        p_re_wy = jnp.swapaxes(x[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2)
        p_im_wy = jnp.swapaxes(x[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2)
        y_re_wy, y_im_wy = pallas_compact_wy_householder(
            p_re_wy, p_im_wy, v_r_wy, v_i_wy, tau_re, tau_im, doc_ids, use_pallas=cfg.attn_cfg.use_pallas
        )
        x = jnp.concatenate(
            (jnp.swapaxes(y_re_wy, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(y_im_wy, 1, 2).reshape(bsz, seq_t, d_c)),
            axis=-1,
        )

    ent_p = blk_p["entangler"]
    mat_dim, num_mat_h = resolve_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    h_ent = _complex_rms_norm_jax(x)
    if "in_proj" in ent_p:
        h_ent = _packed_complex_linear_jax(h_ent, ent_p["in_proj"])
    n_tok = bsz * seq_t
    psi_re = jnp.swapaxes(h_ent[..., :flat_mat].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1)
    psi_im = jnp.swapaxes(h_ent[..., flat_mat:].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1)
    r3, i3 = pallas_bipartite_32x32(
        psi_re, psi_im, ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
        (ent_p["pswap_theta"], ent_p["ctrl_phi"], WAVE102_NORM_EPS), use_pallas=cfg.attn_cfg.use_pallas,
    )
    or_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat)
    oi_b = jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
    psi_out = _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
    g_e = ent_p["gate_raw"].astype(jnp.float32)
    x = x + resid_scale * ((g_e * g_e / (1.0 + g_e * g_e)).astype(dt) * psi_out.astype(dt))
    return x + resid_scale * _mlp_forward_jax(x, blk_p["mlp"], cfg)


def _remat_block_fn(cfg: Wave102JaxModelConfig, window_size: int, resid_scale: float, layer_idx: int = 0) -> Any:
    def _fn(x: Any, x0: Any, blk_p: dict[str, Any], cos_4d: Any, sin_4d: Any, doc_ids: Any, ve_ri: Any) -> Any:
        return _block_forward_jax(x, x0, blk_p, (cos_4d, sin_4d, doc_ids, ve_ri), cfg, (window_size, resid_scale))

    pol_name = str(cfg.remat_policy).strip().lower()
    if pol_name == "none":
        return _fn
    if pol_name == "half_2" and layer_idx >= 2:
        return _fn
    if pol_name == "half_4" and layer_idx >= 4:
        return _fn
    pol = jax.checkpoint_policies.nothing_saveable if pol_name == "nothing_saveable" else jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    return jax.checkpoint(_fn, policy=pol)


def wave102_jax_forward_features(params: dict[str, Any], idx: Any, cfg: Wave102JaxModelConfig) -> Any:
    """Compute final normalized complex trunk features `(B, T, 2*d_c)`."""
    d_c, n_h = int(cfg.d_c), int(cfg.n_heads)
    doc_ids = jnp.cumsum((idx == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_forward_jax(params["read_in"], idx, doc_ids, d_c)
    dt = x0.dtype
    ves = [_ve_forward_jax(params["ve_banks"][str(i)], idx, d_c, cfg.ve_num_phases) for i in range(len(params["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_jax(d_c // n_h, idx.shape[1], dt)
    topo = resolve_topology_spec(cfg.topology_mode)
    win_sched = resolve_window_schedule(topo["effective_depth"], cfg.attn_cfg.window_size, is_looped=bool(topo["is_looped"]))
    theta_x0 = params["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_acc(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE102_NORM_EPS, dt == jnp.float32)
    x = x0

    if topo["is_looped"]:
        v_idx = 0
        x = _psi0_highway_jax(x, x0_unit, theta_x0[v_idx])
        ve_p = ves[0] if len(ves) >= 1 else None
        x = _remat_block_fn(cfg, win_sched[v_idx], 1.0)(x, x0, params["prelude_blocks"]["0"], cos_4d, sin_4d, doc_ids, ve_p)
        v_idx += 1
        x_pre = x
        k_loops = int(topo["num_loops"])
        dl_scale = 1.0 / math.sqrt(float(k_loops))
        inj_p, lph_p = params["loop_injector"], params["loop_phase"]
        ve_core0 = ves[1] if len(ves) >= 3 else None
        for k_i in range(k_loops):
            if k_i > 0:
                g_f = inj_p["gamma_raw"][k_i].astype(jnp.float32)
                ang = WAVE102_INJECT_MAX_ANGLE * (g_f * g_f / (1.0 + g_f * g_f))
                u_pre = _complex_rms_norm_jax(_packed_complex_linear_jax(_complex_rms_norm_jax(x_pre), inj_p["proj"]))
                x = _complex_rms_norm_jax((jnp.cos(ang).astype(dt) * _complex_rms_norm_jax(x) + jnp.sin(ang).astype(dt) * u_pre))
            phi_k = _int8_phase_ste_jax(lph_p["phase_fp32"], jnp.array([k_i], dtype=jnp.int32)).reshape(1, 1, d_c)
            ck, sk = jnp.cos(phi_k).astype(dt), jnp.sin(phi_k).astype(dt)
            xr, xi = x[..., :d_c], x[..., d_c:]
            x = jnp.concatenate((xr * ck - xi * sk, xr * sk + xi * ck), axis=-1)
            for c_i in range(2):
                x = _psi0_highway_jax(x, x0_unit, theta_x0[v_idx])
                ve_c_in = ve_core0 if c_i == 0 else None
                x = _remat_block_fn(cfg, win_sched[v_idx], dl_scale)(x, x0, params["core_blocks"][str(c_i)], cos_4d, sin_4d, doc_ids, ve_c_in)
                v_idx += 1
        x = _psi0_highway_jax(x, x0_unit, theta_x0[v_idx])
        ve_c = ves[-1] if len(ves) >= 2 else (ves[0] if len(ves) == 1 else None)
        x = _remat_block_fn(cfg, win_sched[v_idx], 1.0)(x, x0, params["coda_blocks"]["0"], cos_4d, sin_4d, doc_ids, ve_c)
        return _complex_rms_norm_jax(x)

    n_tot = int(topo["num_layers"])
    n_half = n_tot // 2
    enc_states: list[Any] = []
    for idx_l in range(n_tot):
        if idx_l >= n_half and enc_states:
            sk = _rational_sigmoid_01_jax(params["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
            x = x + sk * enc_states.pop()
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
        x = _remat_block_fn(cfg, win_sched[idx_l], 1.0, idx_l)(x, x0, params["blocks"][str(idx_l)], cos_4d, sin_4d, doc_ids, ve_l)
        if idx_l < n_half:
            enc_states.append(x)
    return _complex_rms_norm_jax(x)


def _homodyne_up_1d(r_y: Any, ctrl: tuple[Any, Any], exact: bool) -> Any:
    s_c, d_c = ctrl
    u_y = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_c * r_y - d_c)
    u2_y = u_y * u_y + WAVE102_HOMODYNE_RAMP_EPS
    rad_y = u2_y * _rsqrt_acc(u2_y, exact)
    raw = jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE102_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), WAVE102_SAFE_DIV_FLOOR))
    return jnp.maximum(raw, WAVE102_SAFE_DIV_FLOOR)


def _ro_chunk_prep(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, c_mask: Any, v_valid: int
) -> tuple[Any, ...]:
    s_c, d_c = ctrl
    r_val = _jmm(zc, w_eff.T)
    u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_c[:, None] * r_val - d_c[:, None])
    u2_e = u * u + WAVE102_HOMODYNE_RAMP_EPS
    inv_rad = _rsqrt_acc(u2_e, zc.dtype == jnp.float32)
    up = jnp.where(u >= WAVE102_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), 0.0)
    up_max_1d = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u_max_1d = jax.lax.stop_gradient(jnp.where(up_max_1d > WAVE102_HOMODYNE_UP_SWITCH, 1.0 / up_max_1d, 1.0))
    u_s = up * inv_u_max_1d[:, None]
    u2_s = u_s * u_s
    u4_s = u2_s * u2_s
    phi_s = u4_s * u4_s
    z_t_s = jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1) + float(v_valid) * WAVE102_HOMODYNE_FLOOR * (inv_u_max_1d ** 8)
    v_row = (yc >= 0) & (yc < v_valid)
    yc_safe = jnp.where(v_row, yc, 0)
    up_y = _homodyne_up_1d(r_val[jnp.arange(r_val.shape[0]), yc_safe], ctrl, zc.dtype == jnp.float32)
    w_pos_y = w_pos[yc_safe]
    up_safe = jnp.minimum(up_y, WAVE102_HOMODYNE_UP_SWITCH)
    p2_y = up_safe * up_safe
    p4_y = p2_y * p2_y
    return r_val, inv_rad, inv_u_max_1d, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos_y, p4_y * p4_y


def _ro_eval_chunk(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, c_mask: Any, meta: tuple[int, float]
) -> Any:
    v_valid, inv_denom = meta
    _, _, inv_u_max_1d, _, z_t_s, v_row, _, up_y, w_pos_y, phi_y = _ro_chunk_prep(zc, w_eff, w_pos, ctrl, yc, c_mask, v_valid)
    log_i_y_lo = jnp.log(w_pos_y * phi_y + WAVE102_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u_max_1d)
    log_i_y_hi = jnp.log(jnp.maximum(w_pos_y, WAVE102_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u_max_1d, WAVE102_SAFE_DIV_FLOOR))
    log_i_y_s = jnp.where(up_y <= WAVE102_HOMODYNE_UP_SWITCH, log_i_y_lo, log_i_y_hi)
    log_z_floor = math.log(float(max(1, v_valid)) * WAVE102_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u_max_1d)
    log_z_s = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, WAVE102_SAFE_DIV_FLOOR)), log_z_floor), log_z_floor)
    return jnp.sum((log_z_s - log_i_y_s) * v_row.astype(jnp.float32) * inv_denom)


def _ro_bwd_chunk(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, c_mask: Any, meta: tuple[int, Any]
) -> tuple[Any, Any, Any, Any, Any]:
    s_c, _ = ctrl
    v_valid, row_g = meta
    v_pad = w_eff.shape[0]
    r_val, inv_rad, _, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos_y, phi_y = _ro_chunk_prep(zc, w_eff, w_pos, ctrl, yc, c_mask, v_valid)
    inv_z = jnp.where(z_t_s > 0.0, 1.0 / jnp.maximum(z_t_s, WAVE102_SAFE_DIV_FLOOR), 0.0)
    ratio_y = jnp.where(up_y <= WAVE102_HOMODYNE_UP_SWITCH, phi_y / (w_pos_y * phi_y + WAVE102_HOMODYNE_FLOOR), 1.0 / jnp.maximum(w_pos_y, WAVE102_SAFE_DIV_FLOOR))
    eff_g = row_g * v_row.astype(jnp.float32)
    oh = jax.nn.one_hot(yc_safe, v_pad, dtype=jnp.float32)
    di_phi = eff_g[:, None] * (phi_s * inv_z[:, None] - oh * ratio_y[:, None])
    dwp_c = jnp.where(c_mask, jnp.sum(di_phi, axis=0), 0.0)
    du = jnp.where(c_mask[None, :], di_phi * w_pos[None, :], 0.0) * (8.0 * inv_rad)
    dz_v = du * WAVE102_SINGLE_FOCK_SCALE
    ds_c = jnp.sum(dz_v * r_val, axis=-1)
    dd_c = -jnp.sum(dz_v, axis=-1)
    dr = (dz_v * s_c[:, None]).astype(zc.dtype)
    return _jmm(dr, w_eff).astype(zc.dtype), _jmm(dr.T, zc), dwp_c, ds_c, dd_c


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _ro_chunked_scan_fn(
        z_chunks: Any, w_eff: Any, w_pos: Any, s_chunks: Any, d_chunks: Any, y_chunks: Any, meta: tuple[int, int]
    ) -> Any:
        v_valid, v_pad = meta
        c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid
        inv_denom = 1.0 / jnp.maximum(jnp.sum(((y_chunks >= 0) & (y_chunks < v_valid)).astype(jnp.float32)), 1.0)

        def _fwd_s(acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
            zc, sc, dc, yc = xs
            return acc + _ro_eval_chunk(zc, w_eff, w_pos, (sc, dc), yc, c_mask, (v_valid, inv_denom)), None

        tot, _ = jax.lax.scan(_fwd_s, jnp.array(0.0, dtype=jnp.float32), (z_chunks, s_chunks, d_chunks, y_chunks))
        return tot

    def _ro_chunked_fwd_vjp(
        z_chunks: Any, w_eff: Any, w_pos: Any, s_chunks: Any, d_chunks: Any, y_chunks: Any, meta: tuple[int, int]
    ) -> tuple[Any, tuple[Any, ...]]:
        tot = _ro_chunked_scan_fn(z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks, meta)
        return tot, (z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks)

    def _ro_chunked_bwd_vjp(meta: tuple[int, int], res: tuple[Any, ...], g_out: Any) -> tuple[Any, Any, Any, Any, Any, None]:
        v_valid, v_pad = meta
        z_chunks, w_eff, w_pos, s_chunks, d_chunks, y_chunks = res
        c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid
        inv_denom = 1.0 / jnp.maximum(jnp.sum(((y_chunks >= 0) & (y_chunks < v_valid)).astype(jnp.float32)), 1.0)
        row_g = g_out * inv_denom

        def _bwd_s(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any]]:
            dw_a, dwp_a = acc
            zc, sc, dc, yc = xs
            dz_c, dw_c, dwp_c, ds_c, dd_c = _ro_bwd_chunk(zc, w_eff, w_pos, (sc, dc), yc, c_mask, (v_valid, row_g))
            return (dw_a + dw_c, dwp_a + dwp_c), (dz_c, ds_c, dd_c)

        init_acc = (jnp.zeros_like(w_eff, dtype=jnp.float32), jnp.zeros_like(w_pos, dtype=jnp.float32))
        (dw_tot, dwp_tot), (dz_ch, ds_ch, dd_ch) = jax.lax.scan(_bwd_s, init_acc, (z_chunks, s_chunks, d_chunks, y_chunks))
        return dz_ch, dw_tot.astype(w_eff.dtype), dwp_tot, ds_ch, dd_ch, None

    _ro_chunked_scan_fn.defvjp(_ro_chunked_fwd_vjp, _ro_chunked_bwd_vjp)


def wave102_jax_readout_loss(ro_p: dict[str, Any], h_ri: Any, targets: Any, rcfg: Wave102JaxReadoutConfig) -> Any:
    """Compute `Wave102UnboundedFactoredReadout` single-pass `custom_vjp` CE scalar loss (`0` `exp`)."""
    d_ri = int(rcfg.d_model_ri)
    v_valid, v_pad = int(rcfg.vocab_size), int(rcfg.vocab_pad)
    work_dt = h_ri.dtype

    exact_r = work_dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_acc(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE102_NORM_EPS, exact_r)).astype(work_dt)
    z_sub = _jmm(xc_norm, ro_p["u_out"].astype(work_dt)).astype(work_dt) if "u_out" in ro_p else xc_norm
    d_eff = z_sub.shape[-1]

    v_mask = (jnp.arange(v_pad, dtype=jnp.int32) < v_valid).astype(jnp.float32)
    w_f = ro_p["w_sub"].astype(jnp.float32)
    if bool(rcfg.enable_int8_ste):
        s_row = jnp.maximum(jnp.max(jnp.abs(w_f), axis=-1, keepdims=True) / WAVE102_INT8_QMAX, WAVE102_INT8_SCALE_FLOOR)
        w_f = jax.lax.stop_gradient(jnp.round(w_f / s_row) * s_row) + (w_f - jax.lax.stop_gradient(w_f))
    w_eff = (w_f * _rsqrt_acc(jnp.sum(w_f * w_f, axis=-1, keepdims=True) + WAVE102_NORM_EPS, exact_r) * v_mask[:, None]).astype(work_dt)

    th = ro_p["povm_theta"].astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    w_pos = (hp * hp + WAVE102_POVM_WEIGHT_FLOOR) * v_mask

    beta_0 = WAVE102_PARSEVAL_C_STAR * math.sqrt(float(d_ri))
    beta_floor = float(rcfg.beta_floor_ratio) * beta_0
    z_b = float(rcfg.beta_slope) * ro_p["b_raw"].astype(jnp.float32)
    rad_b = jnp.sqrt(z_b * z_b + 1.0)
    pos_b = jnp.where(z_b >= 0.0, rad_b + z_b, 1.0 / (rad_b + jnp.abs(z_b)))
    beta_eff = beta_floor + (beta_0 - beta_floor) * pos_b

    xc_proj = xc_norm.astype(ro_p["vac_proj"]["weight"].dtype)
    vac_amp = _jmm(xc_proj, ro_p["vac_proj"]["weight"].T)
    row_scale = (beta_eff * _rsqrt_acc(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_p["lo_proj"]["weight"].T), -1) + ro_p["lo_bias"].astype(jnp.float32)
    row_detune = (WAVE102_LO_DETUNE_MAX * (lo_raw * _rsqrt_acc(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    z_flat = z_sub.reshape(-1, d_eff)
    y_flat = targets.reshape(-1).astype(jnp.int32)
    n_tok = z_flat.shape[0]
    c_sz = max(1, min(int(rcfg.chunk_tokens), n_tok))
    pad_tok = (c_sz - (n_tok % c_sz)) % c_sz
    if pad_tok > 0:
        z_flat = jnp.pad(z_flat, ((0, pad_tok), (0, 0)))
        row_scale = jnp.pad(row_scale, (0, pad_tok))
        row_detune = jnp.pad(row_detune, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)

    n_chunks = z_flat.shape[0] // c_sz
    return _ro_chunked_scan_fn(
        z_flat.reshape(n_chunks, c_sz, d_eff),
        w_eff,
        w_pos,
        row_scale.reshape(n_chunks, c_sz),
        row_detune.reshape(n_chunks, c_sz),
        y_flat.reshape(n_chunks, c_sz),
        (v_valid, v_pad),
    )


def wave102_jax_forward_loss(params: dict[str, Any], idx: Any, targets: Any, cfg: Wave102JaxModelConfig) -> Any:
    """End-to-end Wave 102 pure-JAX forward loss."""
    h_ri = wave102_jax_forward_features(params, idx, cfg)
    return wave102_jax_readout_loss(params["readout"], h_ri, targets, cfg.readout_cfg)


__all__ = [
    "Wave102JaxModelConfig",
    "Wave102JaxReadoutConfig",
    "compute_wave102_jax_analytical_flops_per_token",
    "count_jax_parameter_breakdown",
    "init_wave102_jax_params",
    "jax_params_to_torch_state_dict",
    "load_torch_pt_into_jax",
    "resolve_bipartite_layout",
    "resolve_topology_spec",
    "resolve_window_schedule",
    "save_jax_checkpoint_as_torch_pt",
    "torch_state_dict_to_jax_params",
    "wave102_jax_forward_features",
    "wave102_jax_forward_loss",
    "wave102_jax_readout_loss",
]
