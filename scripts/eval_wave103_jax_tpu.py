#!/usr/bin/env python3
"""JAX/TPU `V5E1` Official `10.49M` FineWeb Shard-0 + `P4` Carry+Cal Evaluator (`Wave 103`).

When to Use This Script:
- Evaluate Wave 103 `.pt` checkpoints (`8L`/`12L`, `B0`/`B1`/`B2`, raw/EMA/soup) directly on Cloud
  TPU `v5e-1` (or JAX CPU) at Official `10,485,760` Shard-0 tokens and/or `Rep64K` with:
  1. Exact zero-backward `<BOS>`-reset `CarryState` across chunks (`prev_readin_last`,
     `k_unshifted_last`, pure-JAX query-tiled `kv_cached_ar` Born attention supporting
     `T_k = T_q + {255, 512}`, and `float32` Compact-WY Householder carry).
  2. Host-CPU `np.float64` RoPE `(cos_4d, sin_4d)` per chunk for exact precision up to
     `rope_offset = 2.62M` tokens.
  3. Hoisted `w_valid_t = w_eff[:50257].T` single-GEMM `7x7 -> 5x5` `(beta_mult, lo_bias_delta)`
     calibration on strictly disjoint `[14485760:14502144]` dev tokens.
  4. Strict `_TrainingShardReadSpy` legality (`0` training-shard reads, `zero_backward_verified=True`).

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M4` / Rule 6):
- Cuts Official `10.49M` + `P4` eval time by `~3x-5x` vs local `RTX 5060 Ti` eager fallback while
  maintaining `<= 1e-3` nats parity and preserving all frozen legacy and Wave 95-102 files untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _open_token_source,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_BORN_EPS,
    WAVE103_COMPACT_WY_CHUNK,
    WAVE103_COMPACT_WY_HEAD_DIM,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103BornAttnConfig,
    _complex_matmul_jax,
    wave103_pallas_bipartite_32x32,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_ROPE_BASE,
    WAVE103_VAC_SCALE,
    WAVE103_VALID_VOCAB_SIZE,
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_rms_norm_jax,
    _jmm,
    _packed_complex_linear_jax,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _readin_forward_jax,
    _rsqrt_jax,
    _ve_forward_jax,
    load_torch_pt_into_wave103_jax,
    prepare_wave103_step_weights,
    resolve_wave103_bipartite_layout,
    resolve_wave103_compact_wy_layers,
    resolve_wave103_window_schedule,
)
from scripts.eval_wave103_downstream_and_ttt import (  # noqa: E402
    _build_multi_soup_checkpoint,
    _build_soup_checkpoint,
    resolve_soup_ckpt_paths,
    validate_wave103_disjoint_dev_split,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_JAX_EVAL_DEV_START: int = 14_485_760
WAVE103_JAX_EVAL_DEV_TOKENS: int = 16_384
WAVE103_JAX_EVAL_BATCH_STREAMS: int = 4
WAVE103_JAX_EVAL_VOCAB_CHUNK: int = 1024
WAVE103_JAX_EVAL_QUERY_CHUNK: int = 256
WAVE103_JAX_EVAL_LOCAL_CARRY: int = 255
WAVE103_JAX_EVAL_GLOBAL_CARRY: int = 512
WAVE103_JAX_EVAL_BETA_GRID: tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25)
WAVE103_JAX_EVAL_LO_GRID: tuple[float, ...] = (-0.60, -0.40, -0.20, 0.00, 0.20, 0.40, 0.60)
WAVE103_JAX_EVAL_FINE_STEPS: int = 5
WAVE103_JAX_EVAL_PPL_CLAMP: float = 20.0
WAVE103_JAX_EVAL_VALID_MODES: frozenset[str] = frozenset(("baseline", "carry_only", "cal_only", "carry_plus_cal"))


@dataclass(frozen=True)
class JaxCarryEvalConfig:
    """Zero-backward causal `<BOS>`-reset carry configuration (`<= 8` fields)."""

    seq_len: int = 2048
    batch_size: int = WAVE103_JAX_EVAL_BATCH_STREAMS
    eval_vocab_chunk: int = WAVE103_JAX_EVAL_VOCAB_CHUNK
    query_chunk_size: int = WAVE103_JAX_EVAL_QUERY_CHUNK
    local_kv_carry: int = WAVE103_JAX_EVAL_LOCAL_CARRY
    global_kv_carry: int = WAVE103_JAX_EVAL_GLOBAL_CARRY
    use_carry: bool = True


@dataclass(frozen=True)
class JaxScalarCalConfig:
    """Strictly disjoint dev-split 2D `(beta_mult, lo_bias_delta)` calibration config."""

    dev_start_idx: int = WAVE103_JAX_EVAL_DEV_START
    dev_tokens: int = WAVE103_JAX_EVAL_DEV_TOKENS
    official_test_end_idx: int = WAVE103_JAX_EVAL_DEV_START
    beta_mult_grid: tuple[float, ...] = WAVE103_JAX_EVAL_BETA_GRID
    lo_bias_delta_grid: tuple[float, ...] = WAVE103_JAX_EVAL_LO_GRID
    refine_steps: int = WAVE103_JAX_EVAL_FINE_STEPS


def compute_rope_cos_sin_f64_np(
    head_dim: int,
    seq_t: int,
    rope_offset: int,
    want_bf16: bool,
    base: float = WAVE103_ROPE_BASE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(cos_4d, sin_4d)` on host CPU in `np.float64` for exact `rope_offset <= 2.62M`."""
    rot_dims = max(1, int(head_dim) // 2)
    rot_freq = 1.0 / (float(base) ** (np.arange(0, rot_dims, dtype=np.float64) / float(rot_dims)))
    inv_freq = np.concatenate((rot_freq, np.zeros((int(head_dim) - rot_dims,), dtype=np.float64)), axis=0)
    pos = np.arange(int(rope_offset), int(rope_offset) + int(seq_t), dtype=np.float64)
    ang = np.outer(pos, inv_freq)
    c_64, s_64 = np.cos(ang)[None, None, :, :], np.sin(ang)[None, None, :, :]
    if want_bf16:
        c_u16 = torch.from_numpy(np.ascontiguousarray(c_64)).to(torch.bfloat16).view(torch.uint16).numpy().copy()
        s_u16 = torch.from_numpy(np.ascontiguousarray(s_64)).to(torch.bfloat16).view(torch.uint16).numpy().copy()
        return c_u16, s_u16
    return c_64.astype(np.float32), s_64.astype(np.float32)


def build_refined_cal_grid(best_b: float, best_d: float, cal_cfg: JaxScalarCalConfig) -> list[tuple[float, float]]:
    """Build `5x5` local refinement grid around coarse `(best_b, best_d)`."""
    b_vals = sorted(float(x) for x in cal_cfg.beta_mult_grid)
    d_vals = sorted(float(x) for x in cal_cfg.lo_bias_delta_grid)
    b_step = (b_vals[-1] - b_vals[0]) / max(1, len(b_vals) - 1) if len(b_vals) > 1 else 0.05
    d_step = (d_vals[-1] - d_vals[0]) / max(1, len(d_vals) - 1) if len(d_vals) > 1 else 0.20
    k = max(3, int(cal_cfg.refine_steps))
    b_grid = [max(0.25, best_b + b_step * (2.0 * i / float(k - 1) - 1.0)) for i in range(k)]
    d_grid = [best_d + d_step * (2.0 * i / float(k - 1) - 1.0) for i in range(k)]
    return [(b, d) for b in b_grid for d in d_grid]


def build_stream_chunk_indices(total_avail: int, max_tokens: int, seq_len: int, batch_size: int) -> tuple[int, int, int, int]:
    """Compute `(t_len, b_streams, n_chunks_per_stream, n_target)` matching PyTorch `P4` stream layout."""
    n_avail = int(total_avail) - 1
    if n_avail <= 0 or int(max_tokens) <= 0:
        return int(seq_len), int(batch_size), 0, 0
    t_len = min(max(1, int(seq_len)), n_avail)
    b_streams = max(1, int(batch_size))
    n_target = min(int(max_tokens), (n_avail // t_len) * t_len)
    if n_target < t_len:
        n_target = min(n_avail, int(max_tokens))
    n_chunks_per_stream = n_target // (b_streams * t_len)
    return t_len, b_streams, n_chunks_per_stream, n_target


def format_eval_metrics(nll_sum: float, hit_sum: float, tok_cnt: int, wall_s: float) -> dict[str, Any]:
    """Format `official_10m` / `rep64k` metrics dict identically to PyTorch `P4`."""
    val_ce = float(nll_sum) / float(max(1, int(tok_cnt)))
    return {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(WAVE103_JAX_EVAL_PPL_CLAMP, val_ce)), 4),
        "top1_acc": round(100.0 * float(hit_sum) / float(max(1, int(tok_cnt))), 4),
        "eval_tokens": int(tok_cnt),
        "eval_wall_s": round(float(wall_s), 3),
        "eval_tok_per_s": round(float(tok_cnt) / max(1.0e-6, float(wall_s)), 1),
    }


def build_model_cfg_from_dict(cfg_dict: dict[str, Any], force_fp32: bool = False) -> Wave103JaxModelConfig:
    """Reconstruct `Wave103JaxModelConfig` from saved `.pt` `cfg` dict."""
    ro_raw = dict(cfg_dict.get("readout_cfg", {}))
    attn_raw = dict(cfg_dict.get("attn_cfg", {}))
    d_c = int(cfg_dict.get("d_c", 1024))
    use_bf16 = False if force_fp32 else bool(cfg_dict.get("bfloat16_weights", True))
    return Wave103JaxModelConfig(
        d_c=d_c,
        n_heads=int(cfg_dict.get("n_heads", 16)),
        num_layers=int(cfg_dict.get("num_layers", 8)),
        mlp_expansion=float(cfg_dict.get("mlp_expansion", 4.0)),
        max_seq_len=max(2048, int(cfg_dict.get("max_seq_len", 2048))),
        bipartite_mat_dim=int(cfg_dict.get("bipartite_mat_dim", 32)),
        ve_num_phases=int(cfg_dict.get("ve_num_phases", 128)),
        num_ve_banks=int(cfg_dict.get("num_ve_banks", 3)),
        bos_token_id=int(cfg_dict.get("bos_token_id", 50_256)),
        bfloat16_weights=use_bf16,
        remat_policy="none",
        gemm_layout=str(cfg_dict.get("gemm_layout", "split_4gemm")),
        resid_scale=float(cfg_dict.get("resid_scale", 1.0)),
        attn_cfg=Wave103BornAttnConfig(
            window_size=int(attn_raw.get("window_size", 256)),
            vac_eps=float(attn_raw.get("vac_eps", WAVE103_BORN_EPS)),
            use_pallas=False,
        ),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode=str(ro_raw.get("readout_mode", "full_rank")),
            d_model_ri=int(ro_raw.get("d_model_ri", 2 * d_c)),
            vocab_size=int(ro_raw.get("vocab_size", WAVE103_VALID_VOCAB_SIZE)),
            vocab_pad=int(ro_raw.get("vocab_pad", 50_304)),
            chunk_tokens=int(ro_raw.get("chunk_tokens", 1024)),
            subspace_m=int(ro_raw.get("subspace_m", 4)),
            codebook_c=int(ro_raw.get("codebook_c", 256)),
            res_dim=int(ro_raw.get("res_dim", 128)),
            res_alpha=float(ro_raw.get("res_alpha", 0.25)),
            beta_floor_ratio=float(ro_raw.get("beta_floor_ratio", 0.125)),
            beta_slope=float(ro_raw.get("beta_slope", 0.50)),
            enable_int8_ste=bool(ro_raw.get("enable_int8_ste", False)),
            use_pallas_readout=False,
            w_eff_transposed_layout=bool(ro_raw.get("w_eff_transposed_layout", False)),
        ),
    )


def _host_arr_to_jax_dt(arr: np.ndarray, want_bf16: bool) -> Any:
    if want_bf16 and arr.dtype == np.uint16:
        return jax.lax.bitcast_convert_type(jax.device_put(arr), jnp.bfloat16)
    ja = jax.device_put(arr)
    return ja.astype(jnp.bfloat16) if want_bf16 else ja.astype(jnp.float32)


def _cast_params_fp32_if_needed(tree: Any) -> Any:
    if isinstance(tree, dict):
        return {k: _cast_params_fp32_if_needed(v) for k, v in tree.items()}
    if hasattr(tree, "dtype") and tree.dtype == jnp.bfloat16:
        return tree.astype(jnp.float32)
    return tree


def _init_jax_carry_state(cfg: Wave103JaxModelConfig, bsz: int, carry_cfg: JaxCarryEvalConfig) -> dict[str, Any]:
    work_dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    d_c, n_h, n_layers = int(cfg.d_c), int(cfg.n_heads), int(cfg.num_layers)
    d_h = d_c // n_h
    win_sched = resolve_wave103_window_schedule(n_layers, cfg.attn_cfg.window_size)
    wy_set = set(resolve_wave103_compact_wy_layers(n_layers))

    d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
    h_wy = d_c // d_wy_h

    kv_k_re, kv_k_im, kv_v_re, kv_v_im, kv_docs = [], [], [], [], []
    for l_idx in range(n_layers):
        keep = (int(carry_cfg.local_kv_carry) if win_sched[l_idx] > 0 else int(carry_cfg.global_kv_carry)) if carry_cfg.use_carry else 0
        kv_k_re.append(jnp.zeros((bsz, n_h, keep, d_h), dtype=work_dt))
        kv_k_im.append(jnp.zeros((bsz, n_h, keep, d_h), dtype=work_dt))
        kv_v_re.append(jnp.zeros((bsz, n_h, keep, d_h), dtype=work_dt))
        kv_v_im.append(jnp.zeros((bsz, n_h, keep, d_h), dtype=work_dt))
        kv_docs.append(jnp.full((bsz, keep), -1, dtype=jnp.int32))

    wy_s_re, wy_s_im = {}, {}
    eye_wy = jnp.broadcast_to(jnp.eye(d_wy_h, dtype=jnp.float32)[None, :, :], (bsz * h_wy, d_wy_h, d_wy_h)).copy()
    for l_idx in sorted(wy_set):
        wy_s_re[str(l_idx)] = eye_wy
        wy_s_im[str(l_idx)] = jnp.zeros_like(eye_wy)

    return {
        "has_prev": jnp.array(False, dtype=jnp.bool_),
        "prev_doc_last": jnp.zeros((bsz, 1), dtype=jnp.int32),
        "prev_readin_last": jnp.zeros((bsz, 1, 2 * d_c), dtype=work_dt),
        "k_unshift_re": jnp.zeros((n_layers, bsz, n_h, 1, d_h), dtype=work_dt),
        "k_unshift_im": jnp.zeros((n_layers, bsz, n_h, 1, d_h), dtype=work_dt),
        "kv_k_re": tuple(kv_k_re),
        "kv_k_im": tuple(kv_k_im),
        "kv_v_re": tuple(kv_v_re),
        "kv_v_im": tuple(kv_v_im),
        "kv_docs": tuple(kv_docs),
        "wy_s_re": wy_s_re,
        "wy_s_im": wy_s_im,
        "wy_doc_end": jnp.full((bsz,), -1, dtype=jnp.int32),
    }


def _readin_with_carry_jax(
    ri_p: dict[str, Any], idx: Any, doc_ids: Any, prev_ri: Any, prev_doc_eff: Any, d_c: int
) -> tuple[Any, Any]:
    fr = ri_p["fat_readin"]
    dt = fr["lift_proj"]["weight_re"].dtype
    n_ph = min(512, d_c)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = fr["phase_table"]["phase_fp32"][idx]
    cs = jnp.concatenate((jnp.cos(phi) * p_scale, jnp.sin(phi) * p_scale), axis=-1).astype(dt)
    x_ri = _packed_complex_linear_jax(cs, fr["lift_proj"])
    next_last = x_ri[:, -1:, :]
    smear_ch = min(16, 2 * d_c)
    x_prev = jnp.concatenate((prev_ri.astype(dt), x_ri[:, :-1, :]), axis=1)
    doc_prev = jnp.concatenate((prev_doc_eff, doc_ids[:, :-1]), axis=1)
    same_doc = (doc_ids == doc_prev)[:, :, None].astype(jnp.float32)
    g_raw = _jmm(x_ri[:, :, :smear_ch].astype(fr["smear_gate"]["weight"].dtype), fr["smear_gate"]["weight"].T)
    g_rat = fr["smear_lambda"].astype(jnp.float32) * _rational_sigmoid_01_jax(g_raw, dt == jnp.float32) * same_doc
    x_ri = x_ri + g_rat.astype(dt) * x_prev
    return _complex_rms_norm_jax(x_ri), next_last


def _jax_kv_cached_born_attention(
    q_pair: tuple[Any, Any],
    k_pair: tuple[Any, Any],
    v_pair: tuple[Any, Any],
    doc_tuple: tuple[Any, Any, Any],
    meta: tuple[int, float, int],
) -> tuple[Any, Any]:
    """Pure-JAX query-tiled causal `<BOS>`-isolated $p=2$ Born attention supporting `T_k >= T_q` (`5` args)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_q_all, doc_k_all, vac_floor = doc_tuple
    win, eps, q_chunk_cfg = meta
    _, n_heads, seq_q, _ = q_re.shape
    seq_k = k_re.shape[2]
    prefix_len = seq_k - seq_q
    work_dt, acc_dt = q_re.dtype, jnp.float32
    prec = jax.lax.Precision.HIGHEST if work_dt == jnp.float32 else jax.lax.Precision.DEFAULT

    vf = jnp.asarray(vac_floor, dtype=acc_dt)
    vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)
    q_chunk = max(1, min(seq_q, int(q_chunk_cfg)))
    t_q = jnp.arange(seq_q, dtype=jnp.int32)
    t_k = jnp.arange(seq_k, dtype=jnp.int32)
    out_re_list, out_im_list = [], []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, prefix_len + q0 - win + 1)
        k_hi = prefix_len + q1
        qr_c, qi_c = q_re[:, :, q0:q1, :], q_im[:, :, q0:q1, :]
        kr_t = jnp.swapaxes(k_re[:, :, k_lo:k_hi, :], -1, -2)
        ki_t = jnp.swapaxes(k_im[:, :, k_lo:k_hi, :], -1, -2)
        vr_c, vi_c = v_re[:, :, k_lo:k_hi, :], v_im[:, :, k_lo:k_hi, :]

        c_re = jnp.matmul(qr_c, kr_t, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(qi_c, ki_t, preferred_element_type=acc_dt, precision=prec)
        c_im = jnp.matmul(qi_c, kr_t, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(qr_c, ki_t, preferred_element_type=acc_dt, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im

        q_pos = (prefix_len + t_q[q0:q1]).reshape(1, 1, q1 - q0, 1)
        k_pos = t_k[k_lo:k_hi].reshape(1, 1, 1, k_hi - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        valid = valid & (doc_q_all[:, None, q0:q1, None] == doc_k_all[:, None, None, k_lo:k_hi])

        u = jnp.where(valid, mag_sq * mag_sq, 0.0)
        denom = jnp.maximum(jnp.sum(u, axis=-1, keepdims=True) + vac_term, eps)
        w = (u / denom).astype(work_dt)
        out_re_list.append(jnp.matmul(w, vr_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))
        out_im_list.append(jnp.matmul(w, vi_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))

    if len(out_re_list) == 1:
        return out_re_list[0], out_im_list[0]
    return jnp.concatenate(out_re_list, axis=2), jnp.concatenate(out_im_list, axis=2)


def _compact_wy_carry_jax(
    psi_pair: tuple[Any, Any],
    v_pair: tuple[Any, Any],
    tau_pair: tuple[Any, Any],
    doc_ids: Any,
    seed_state: tuple[Any, Any, Any],
) -> tuple[Any, Any, Any, Any]:
    """Pure-JAX `float32` Chunkwise Compact-WY Householder with cross-chunk `seed_state` carry (`5` args)."""
    psi_re, psi_im = psi_pair
    v_re, v_im = v_pair
    tau_re, tau_im = tau_pair
    seed_r, seed_i, doc_end_prev = seed_state
    bsz, n_heads, seq_t, d_h = psi_re.shape
    out_dt, acc_dt, c_sz, n_bh = psi_re.dtype, jnp.float32, WAVE103_COMPACT_WY_CHUNK, bsz * n_heads

    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_re, psi_im = jnp.pad(psi_re, ((0, 0), (0, 0), (0, pad_len), (0, 0))), jnp.pad(psi_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_re, v_im = jnp.pad(v_re, ((0, 0), (0, 0), (0, pad_len), (0, 0))), jnp.pad(v_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        tau_re, tau_im = jnp.pad(tau_re, ((0, 0), (0, 0), (0, pad_len))), jnp.pad(tau_im, ((0, 0), (0, 0), (0, pad_len)))
        doc_pad = jnp.concatenate((doc_ids, jnp.broadcast_to(doc_ids[:, -1:], (bsz, pad_len))), axis=1)
    else:
        doc_pad = doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_r, p_i = psi_re.reshape(n_bh, n_blk, c_sz, d_h).astype(acc_dt), psi_im.reshape(n_bh, n_blk, c_sz, d_h).astype(acc_dt)
    v_r, v_i = v_re.reshape(n_bh, n_blk, c_sz, d_h).astype(acc_dt), v_im.reshape(n_bh, n_blk, c_sz, d_h).astype(acc_dt)
    tr_c, ti_c = tau_re.reshape(n_bh, n_blk, c_sz).astype(acc_dt), tau_im.reshape(n_bh, n_blk, c_sz).astype(acc_dt)
    doc_c = jnp.broadcast_to(doc_pad[:, None, :], (bsz, n_heads, t_pad)).reshape(n_bh, n_blk, c_sz)

    gram_re, gram_im = _complex_matmul_jax(v_r, -v_i, jnp.swapaxes(v_r, -1, -2), jnp.swapaxes(v_i, -1, -2), acc_dt)
    same_doc = doc_c[:, :, :, None] == doc_c[:, :, None, :]
    tril_s = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=-1)[None, None, :, :]
    tril_d = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    triu_d = jnp.triu(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]

    lr, li = jnp.where(same_doc & tril_s, gram_re, 0.0), jnp.where(same_doc & tril_s, gram_im, 0.0)
    m_re, m_im = tr_c[:, :, :, None] * lr - ti_c[:, :, :, None] * li, tr_c[:, :, :, None] * li + ti_c[:, :, :, None] * lr

    eye_c = jnp.eye(c_sz, dtype=acc_dt)[None, None, :, :]
    inv_r, inv_i, pr_m, pi_m = eye_c + m_re, m_im, m_re, m_im
    for _ in range(max(0, int(math.ceil(math.log2(max(2, c_sz)))) - 1)):
        p2_r, p2_i = _complex_matmul_jax(pr_m, pi_m, pr_m, pi_m, acc_dt)
        upd_r, upd_i = _complex_matmul_jax(inv_r, inv_i, p2_r, p2_i, acc_dt)
        inv_r, inv_i, pr_m, pi_m = inv_r + upd_r, inv_i + upd_i, p2_r, p2_i

    t_re = jnp.where(same_doc & tril_d, inv_r * tr_c[:, :, None, :] - inv_i * ti_c[:, :, None, :], 0.0)
    t_im = jnp.where(same_doc & tril_d, inv_r * ti_c[:, :, None, :] + inv_i * tr_c[:, :, None, :], 0.0)

    end_m = (doc_c == doc_c[:, :, -1:]).astype(acc_dt)[:, :, :, None]
    ve_r, ve_i = v_r * end_m, v_i * end_m
    tvh_r, tvh_i = _complex_matmul_jax(t_re, t_im, ve_r, -ve_i, acc_dt)
    q_ru, q_iu = _complex_matmul_jax(jnp.swapaxes(ve_r, -1, -2), jnp.swapaxes(ve_i, -1, -2), tvh_r, tvh_i, acc_dt)
    q_r, q_i = jnp.eye(d_h, dtype=acc_dt)[None, None, :, :] + q_ru, q_iu

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    single = jnp.all(doc_c == s_doc[:, :, None], axis=-1)
    init_doc = jnp.broadcast_to(doc_end_prev[:, None], (bsz, n_heads)).reshape(n_bh)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
        sr_a, si_a, prev_e = carry
        qr_b, qi_b, sd_b, ed_b, sgl_b = xs
        lnk = sgl_b & (prev_e == sd_b)
        qs_r, qs_i = _complex_matmul_jax(qr_b, qi_b, sr_a, si_a, acc_dt)
        return (jnp.where(lnk[:, None, None], qs_r, qr_b), jnp.where(lnk[:, None, None], qs_i, qi_b), ed_b), (sr_a, si_a, prev_e)

    (s_end_r, s_end_i, _), (s_in_r, s_in_i, prev_end) = jax.lax.scan(
        _scan_body,
        (seed_r.astype(acc_dt), seed_i.astype(acc_dt), init_doc),
        (jnp.swapaxes(q_r, 0, 1), jnp.swapaxes(q_i, 0, 1), jnp.swapaxes(s_doc, 0, 1), jnp.swapaxes(e_doc, 0, 1), jnp.swapaxes(single, 0, 1)),
    )
    s_in_r, s_in_i, prev_end = jnp.swapaxes(s_in_r, 0, 1), jnp.swapaxes(s_in_i, 0, 1), jnp.swapaxes(prev_end, 0, 1)

    carry_m = ((doc_c == prev_end[:, :, None]) & (doc_c == s_doc[:, :, None]))[:, :, :, None]
    car_r, car_i = _complex_matmul_jax(p_r, p_i, jnp.swapaxes(s_in_r, -1, -2), jnp.swapaxes(s_in_i, -1, -2), acc_dt)
    pe_r, pe_i = jnp.where(carry_m, car_r, p_r), jnp.where(carry_m, car_i, p_i)

    a_r, a_i = _complex_matmul_jax(v_r, -v_i, jnp.swapaxes(pe_r, -1, -2), jnp.swapaxes(pe_i, -1, -2), acc_dt)
    a_r, a_i = jnp.where(same_doc, a_r, 0.0), jnp.where(same_doc, a_i, 0.0)
    wr_t, wi_t = _complex_matmul_jax(t_re, t_im, a_r, a_i, acc_dt)
    wr_w, wi_w = jnp.where(triu_d, wr_t, 0.0), jnp.where(triu_d, wi_t, 0.0)
    upd_r, upd_i = _complex_matmul_jax(jnp.swapaxes(wr_w, -1, -2), jnp.swapaxes(wi_w, -1, -2), v_r, v_i, acc_dt)
    return (
        (pe_r + upd_r).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].astype(out_dt),
        (pe_i + upd_i).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].astype(out_dt),
        s_end_r, s_end_i,
    )


def _forward_block_carry_jax(
    x_ri: Any,
    blk_w: dict[str, Any],
    aux_in: tuple[Any, Any, Any, Any, Any, Any],
    carry_state: dict[str, Any],
    cfg: Wave103JaxModelConfig,
    meta: tuple[int, int, int, int],
) -> tuple[Any, dict[str, Any]]:
    """Execute one Wave 103 block with `<BOS>`-reset carry (`6` args <= 8)."""
    x0_ri, cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, window_size, keep_len, q_chunk_sz = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, dt = int(cfg.d_c), int(cfg.n_heads), x_ri.dtype
    d_h, gate_ch, r_sc = d_c // n_h, min(16, 2 * d_c), float(cfg.resid_scale)
    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _complex_rms_norm_jax(x)
    use_2x2 = "qkv_blk" in blk_w
    qkv_ri = _jmm(h, blk_w["qkv_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h, blk_w["qkv_proj"])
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

    ku_r, ku_i = carry_state["k_unshift_re"], carry_state["k_unshift_im"]
    if window_size == 0:
        next_ku_r, next_ku_i = k_re[:, :, -1:, :], k_im[:, :, -1:, :]
        if keep_len > 0:
            kr_ext, ki_ext = _apply_half_key_shift_jax(
                jnp.concatenate((ku_r[l_idx], k_re), axis=2),
                jnp.concatenate((ku_i[l_idx], k_im), axis=2),
                jnp.concatenate((prev_doc_eff, doc_ids), axis=1),
            )
            k_re, k_im = kr_ext[:, :, 1:, :], ki_ext[:, :, 1:, :]
        elif seq_t > 1:
            k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)
        ku_r = ku_r.at[l_idx].set(next_ku_r)
        ku_i = ku_i.at[l_idx].set(next_ku_i)

    qk_scale = float(d_h) ** 0.25
    q_re, q_im = q_re * qk_scale, q_im * qk_scale
    k_re, k_im = k_re * qk_scale, k_im * qk_scale
    vr = blk_w["vac_raw"].astype(jnp.float32)
    vac_floor = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    kv_kr = list(carry_state["kv_k_re"])
    kv_ki = list(carry_state["kv_k_im"])
    kv_vr = list(carry_state["kv_v_re"])
    kv_vi = list(carry_state["kv_v_im"])
    kv_dc = list(carry_state["kv_docs"])
    if keep_len > 0:
        k_re_f = jnp.concatenate((kv_kr[l_idx], k_re), axis=2)
        k_im_f = jnp.concatenate((kv_ki[l_idx], k_im), axis=2)
        v_re_f = jnp.concatenate((kv_vr[l_idx], v_re), axis=2)
        v_im_f = jnp.concatenate((kv_vi[l_idx], v_im), axis=2)
        doc_f = jnp.concatenate((kv_dc[l_idx], doc_ids), axis=1)
        o_re, o_im = _jax_kv_cached_born_attention(
            (q_re, q_im), (k_re_f, k_im_f), (v_re_f, v_im_f), (doc_ids, doc_f, vac_floor), (int(window_size), float(cfg.attn_cfg.vac_eps), int(q_chunk_sz))
        )
        kv_kr[l_idx], kv_ki[l_idx] = k_re_f[:, :, -keep_len:, :], k_im_f[:, :, -keep_len:, :]
        kv_vr[l_idx], kv_vi[l_idx] = v_re_f[:, :, -keep_len:, :], v_im_f[:, :, -keep_len:, :]
        kv_dc[l_idx] = doc_f[:, -keep_len:]
    else:
        o_re, o_im = _jax_kv_cached_born_attention(
            (q_re, q_im), (k_re, k_im), (v_re, v_im), (doc_ids, doc_ids, vac_floor), (int(window_size), float(cfg.attn_cfg.vac_eps), int(q_chunk_sz))
        )

    vn_re, vn_im = _complex_head_unit_norm_jax(v_re, v_im)
    ov_re = jnp.sum(o_re.astype(jnp.float32) * vn_re.astype(jnp.float32) + o_im.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    ov_im = jnp.sum(o_im.astype(jnp.float32) * vn_re.astype(jnp.float32) - o_re.astype(jnp.float32) * vn_im.astype(jnp.float32), axis=-1, keepdims=True)
    xsa_r = blk_w["xsa_raw"].astype(jnp.float32)
    xsa_a = (xsa_r * _rsqrt_jax(1.0 + xsa_r * xsa_r, dt == jnp.float32)).reshape(1, n_h, 1, 1)
    o_re = (o_re.astype(jnp.float32) - xsa_a * (ov_re * vn_re.astype(jnp.float32) - ov_im * vn_im.astype(jnp.float32))).astype(dt)
    o_im = (o_im.astype(jnp.float32) - xsa_a * (ov_re * vn_im.astype(jnp.float32) + ov_im * vn_re.astype(jnp.float32))).astype(dt)

    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :gate_ch].astype(blk_w["attn_gate"]["weight"].dtype), blk_w["attn_gate"]["weight"].T), dt == jnp.float32))[..., None].astype(dt)
    o_ri_f = jnp.concatenate(((jnp.swapaxes(o_re, 1, 2) * ag).reshape(bsz, seq_t, d_c), (jnp.swapaxes(o_im, 1, 2) * ag).reshape(bsz, seq_t, d_c)), axis=-1)
    out_attn = _jmm(o_ri_f, blk_w["out_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(o_ri_f, blk_w["out_proj"])
    x = x + r_sc * out_attn

    wy_sr, wy_si = dict(carry_state["wy_s_re"]), dict(carry_state["wy_s_im"])
    if "compact_wy" in blk_w:
        wy_p = blk_w["compact_wy"]
        d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        k_ri = _jmm(x, blk_w["wy_k_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(x, wy_p["proj_k"])
        v_r_wy, v_i_wy = _complex_head_unit_norm_jax(
            jnp.swapaxes(k_ri[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
            jnp.swapaxes(k_ri[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2),
        )
        g_raw = _jmm(x.astype(wy_p["alpha_gate_proj"]["weight"].dtype), wy_p["alpha_gate_proj"]["weight"].T)
        alpha = jnp.swapaxes(wy_p["theta_wy"].astype(jnp.float32)[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).astype(dt), ((-2.0 * alpha) / den_wy).astype(dt)
        psi_wy_r = jnp.swapaxes(x[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2)
        psi_wy_i = jnp.swapaxes(x[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2)
        y_re_wy, y_im_wy, se_r, se_i = _compact_wy_carry_jax(
            (psi_wy_r, psi_wy_i), (v_r_wy, v_i_wy), (tau_re, tau_im), doc_ids, (wy_sr[str(l_idx)], wy_si[str(l_idx)], carry_state["wy_doc_end"])
        )
        wy_sr[str(l_idx)], wy_si[str(l_idx)] = se_r, se_i
        x = jnp.concatenate((jnp.swapaxes(y_re_wy, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(y_im_wy, 1, 2).reshape(bsz, seq_t, d_c)), axis=-1)

    ent_p = blk_w["entangler"]
    mat_dim, num_mat_h = resolve_wave103_bipartite_layout(d_c, cfg.bipartite_mat_dim)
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
    psi_out = _packed_complex_linear_jax(jnp.concatenate((or_b, oi_b), axis=-1), ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
    g_e = ent_p["gate_raw"].astype(jnp.float32)
    x = x + r_sc * ((g_e * g_e / (1.0 + g_e * g_e)).astype(dt) * psi_out.astype(dt))

    h_mlp, mlp_w = _complex_rms_norm_jax(x), blk_w["mlp"]
    z_ri = _jmm(h_mlp, blk_w["mlp_up_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]})
    d_hid = z_ri.shape[-1] // 2
    kt = mlp_w["kerr_thresh"]
    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
    mlp_out = _jmm(y_ri, blk_w["mlp_dn_blk"]).astype(dt) if use_2x2 else _packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]})

    next_carry = {
        **carry_state,
        "k_unshift_re": ku_r,
        "k_unshift_im": ku_i,
        "kv_k_re": tuple(kv_kr),
        "kv_k_im": tuple(kv_ki),
        "kv_v_re": tuple(kv_vr),
        "kv_v_im": tuple(kv_vi),
        "kv_docs": tuple(kv_dc),
        "wy_s_re": wy_sr,
        "wy_s_im": wy_si,
    }
    return x + r_sc * mlp_out, next_carry


def _forward_trunk_and_readout_controls_jax(
    hoisted_w: dict[str, Any],
    idx: Any,
    cos_4d: Any,
    sin_4d: Any,
    carry_state: dict[str, Any],
    cfg: Wave103JaxModelConfig,
    carry_cfg: JaxCarryEvalConfig,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Run trunk forward (`baseline` or `<BOS>`-reset carry) and extract `(xc_flat, sc_flat, lo_flat, next_carry)` (`7` args)."""
    d_c, n_tot = int(cfg.d_c), int(cfg.num_layers)
    has_prev = carry_state["has_prev"]
    local_docs = jnp.cumsum((idx == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    if carry_cfg.use_carry:
        doc_ids = jnp.where(has_prev, local_docs + carry_state["prev_doc_last"], local_docs)
        prev_doc_eff = jnp.where(has_prev, carry_state["prev_doc_last"], -jnp.ones_like(carry_state["prev_doc_last"]))
        x0, next_ri_last = _readin_with_carry_jax(
            hoisted_w["read_in"], idx, doc_ids, carry_state["prev_readin_last"], prev_doc_eff, d_c
        )
    else:
        doc_ids = local_docs
        prev_doc_eff = -jnp.ones_like(carry_state["prev_doc_last"])
        x0 = _readin_forward_jax(hoisted_w["read_in"], idx, doc_ids, d_c)
        next_ri_last = carry_state["prev_readin_last"]

    dt = x0.dtype
    ves = [_ve_forward_jax(hoisted_w["ve_banks"][str(i)], idx, d_c, cfg.ve_num_phases) for i in range(len(hoisted_w["ve_banks"]))]
    win_sched = resolve_wave103_window_schedule(n_tot, cfg.attn_cfg.window_size)
    theta_x0 = hoisted_w["psi0_highway"]["theta_x0"]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)

    x, n_half, enc_states, cur_carry = x0, n_tot // 2, [], carry_state
    for l_idx in range(n_tot):
        if l_idx >= n_half and enc_states:
            sk = _rational_sigmoid_01_jax(hoisted_w["skip_weights"][l_idx - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
            x = x + sk * enc_states.pop()
        x = _psi0_highway_jax(x, x0_unit, theta_x0[l_idx])
        ve_l = ves[l_idx] if l_idx < len(ves) else (ves[n_tot - 1 - l_idx] if (n_tot - 1 - l_idx) < len(ves) else None)
        win_l = win_sched[l_idx]
        keep_l = (int(carry_cfg.local_kv_carry) if win_l > 0 else int(carry_cfg.global_kv_carry)) if carry_cfg.use_carry else 0
        x, cur_carry = _forward_block_carry_jax(
            x, hoisted_w["blocks"][str(l_idx)], (x0, cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_l), cur_carry, cfg, (l_idx, win_l, keep_l, int(carry_cfg.query_chunk_size))
        )
        if l_idx < n_half:
            enc_states.append(x)

    h_ri = _complex_rms_norm_jax(x)
    next_carry = (
        {**cur_carry, "has_prev": jnp.array(True, dtype=jnp.bool_), "prev_doc_last": doc_ids[:, -1:], "prev_readin_last": next_ri_last, "wy_doc_end": doc_ids[:, -1]}
        if carry_cfg.use_carry
        else cur_carry
    )

    h_f = h_ri.astype(jnp.float32)
    exact_r = dt == jnp.float32
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hoisted_w["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    sc_flat = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_flat = (jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]).reshape(-1)
    return xc_norm.reshape(-1, int(cfg.readout_cfg.d_model_ri)), sc_flat, lo_flat, next_carry


def _eval_shifts_from_rval_jax(
    r_val: Any, w_pos_v: Any, sc_c: Any, lo_c_base: Any, yc: Any, shifts_b: Any, shifts_d: Any
) -> tuple[Any, Any, Any]:
    """Evaluate `K` `(beta_mult, lo_bias_delta)` pairs over a single hoisted `r_val` GEMM (`7` args <= 8)."""
    v_valid = int(w_pos_v.shape[0])
    v_row = (yc >= 0) & (yc < v_valid)
    yc_safe = jnp.where(v_row, yc, 0)
    wp_y = w_pos_v[yc_safe]
    r_y = r_val[jnp.arange(r_val.shape[0]), yc_safe]
    log_z_base = math.log(float(max(1, v_valid)) * WAVE103_HOMODYNE_FLOOR)

    def _one_shift(_: None, sd: tuple[Any, Any]) -> tuple[None, tuple[Any, Any]]:
        bm, ld = sd
        sc = sc_c * bm
        lo = lo_c_base + ld
        dc = WAVE103_LO_DETUNE_MAX * (lo * jax.lax.rsqrt(1.0 + lo * lo))
        u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_val - dc[:, None])
        rad = jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)
        up = jnp.where(u >= 0.0, 0.5 * (u + rad), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad + jnp.abs(u), WAVE103_SAFE_DIV_FLOOR))
        up_max = jnp.max(up, axis=-1)
        inv_u = jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, 1.0 / up_max, 1.0)
        u_s = up * inv_u[:, None]
        u2_s = u_s * u_s
        u4_s = u2_s * u2_s
        phi_s = u4_s * u4_s
        z_s = jnp.sum(w_pos_v[None, :] * phi_s, axis=-1) + float(v_valid) * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)

        u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc * r_y - dc)
        rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
        up_y = jnp.maximum(
            jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), WAVE103_SAFE_DIV_FLOOR)),
            WAVE103_SAFE_DIV_FLOOR,
        )
        up_sf = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH)
        p2_y = up_sf * up_sf
        p4_y = p2_y * p2_y
        log_iy = jnp.where(
            up_y <= WAVE103_HOMODYNE_UP_SWITCH,
            jnp.log(wp_y * (p4_y * p4_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u),
            jnp.log(jnp.maximum(wp_y, WAVE103_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, WAVE103_SAFE_DIV_FLOOR)),
        )
        log_z_fl = log_z_base + 8.0 * jnp.log(inv_u)
        log_z = jnp.where(z_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_s, WAVE103_SAFE_DIV_FLOOR)), log_z_fl), log_z_fl)
        nll_s = jnp.sum(jnp.where(v_row, log_z - log_iy, 0.0))
        hit_s = jnp.sum(((jnp.argmax(w_pos_v[None, :] * phi_s, axis=-1) == yc_safe) & v_row).astype(jnp.float32))
        return None, (nll_s, hit_s)

    _, (nll_k, hit_k) = jax.lax.scan(_one_shift, None, (shifts_b, shifts_d))
    return nll_k, hit_k, jnp.sum(v_row.astype(jnp.int32))


def _eval_chunk_tokens_multi_shifts_jax(
    ro_valid: tuple[Any, Any],
    feats: tuple[Any, Any, Any, Any],
    shifts: tuple[Any, Any],
    c_sz: int,
) -> tuple[Any, Any, Any]:
    w_valid_t, w_pos_v = ro_valid
    xc_flat, sc_flat, lo_flat, y_flat = feats
    shifts_b, shifts_d = shifts
    n_tok = int(xc_flat.shape[0])
    c_eff = max(1, min(int(c_sz), n_tok))
    pad_tok = (c_eff - (n_tok % c_eff)) % c_eff
    if pad_tok > 0:
        xc_flat = jnp.pad(xc_flat, ((0, pad_tok), (0, 0)))
        sc_flat = jnp.pad(sc_flat, (0, pad_tok))
        lo_flat = jnp.pad(lo_flat, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)
    n_chunks = xc_flat.shape[0] // c_eff
    d_ri = xc_flat.shape[1]

    def _chunk_fn(acc: tuple[Any, Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any, Any], None]:
        nll_a, hit_a, cnt_a = acc
        xc_c, sc_c, lo_c, yc_c = xs
        r_val = _jmm(xc_c, w_valid_t)
        nll_k, hit_k, cnt_c = _eval_shifts_from_rval_jax(r_val, w_pos_v, sc_c, lo_c, yc_c, shifts_b, shifts_d)
        return (nll_a + nll_k, hit_a + hit_k, cnt_a + cnt_c), None

    n_sh = int(shifts_b.shape[0])
    init_acc = (jnp.zeros((n_sh,), dtype=jnp.float32), jnp.zeros((n_sh,), dtype=jnp.float32), jnp.array(0, dtype=jnp.int32))
    (nll_tot, hit_tot, cnt_tot), _ = jax.lax.scan(
        _chunk_fn,
        init_acc,
        (xc_flat.reshape(n_chunks, c_eff, d_ri), sc_flat.reshape(n_chunks, c_eff), lo_flat.reshape(n_chunks, c_eff), y_flat.reshape(n_chunks, c_eff)),
    )
    return nll_tot, hit_tot, cnt_tot


def _slice_valid_vocab(hoisted_w: dict[str, Any], cfg: Wave103JaxModelConfig) -> tuple[Any, Any]:
    v_valid = min(int(cfg.readout_cfg.vocab_size), WAVE103_VALID_VOCAB_SIZE)
    ro_h = hoisted_w["readout"]
    w_eff = ro_h["w_eff"]
    w_valid_t = w_eff[:, :v_valid] if (bool(cfg.readout_cfg.w_eff_transposed_layout) and not bool(cfg.readout_cfg.use_pallas_readout)) else w_eff[:v_valid].T
    w_pos_v = ro_h["w_pos"][:v_valid]
    return w_valid_t, w_pos_v


def _load_slice_np(opened: Any, start: int, end: int, v_eff: int) -> np.ndarray:
    arr = np.asarray(opened[int(start) : int(end)], dtype=np.int32)
    return np.clip(arr, 0, max(0, int(v_eff) - 1))


def _sweep_grid_on_cached_batches_jax(
    sweep_fn: Any,
    ro_valid: tuple[Any, Any],
    cached_batches: list[tuple[Any, Any, Any, Any]],
    grid: list[tuple[float, float]],
) -> tuple[tuple[float, float], float, dict[tuple[float, float], float]]:
    b_arr = jax.device_put(np.asarray([float(p[0]) for p in grid], dtype=np.float32))
    d_arr = jax.device_put(np.asarray([float(p[1]) for p in grid], dtype=np.float32))
    nll_tot = np.zeros((len(grid),), dtype=np.float64)
    cnt_tot = 0
    for xc_f, sc_f, lo_f, y_f in cached_batches:
        nll_b, _, cnt_b = jax.device_get(sweep_fn(ro_valid, (xc_f, sc_f, lo_f, y_f), (b_arr, d_arr)))
        nll_tot += np.asarray(nll_b, dtype=np.float64)
        cnt_tot += int(cnt_b)
    ce_vals = [float(v / float(max(1, cnt_tot))) for v in nll_tot]
    score_map = {grid[i]: ce_vals[i] for i in range(len(grid))}
    best_idx = min(range(len(grid)), key=lambda i: ce_vals[i])
    return grid[best_idx], ce_vals[best_idx], score_map


def _calibrate_disjoint_dev_jax(
    hoisted_w: dict[str, Any],
    opened: Any,
    model_cfg: Wave103JaxModelConfig,
    carry_cfg: JaxCarryEvalConfig,
    cal_cfg: JaxScalarCalConfig,
    jit_cache: dict[tuple[Any, ...], Any],
) -> dict[str, Any]:
    if int(cal_cfg.dev_start_idx) < int(cal_cfg.official_test_end_idx):
        raise ValueError(f"Disjoint dev split violation: dev_start_idx={cal_cfg.dev_start_idx} < {cal_cfg.official_test_end_idx}")
    v_eff = min(int(model_cfg.readout_cfg.vocab_size), WAVE103_VALID_VOCAB_SIZE)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    dev_start = int(cal_cfg.dev_start_idx)
    usable = n_avail - dev_start
    t_len = min(max(1, int(carry_cfg.seq_len)), usable)
    b_streams = min(max(1, int(carry_cfg.batch_size)), usable // t_len)
    n_chunks = max(1, min(int(cal_cfg.dev_tokens), usable) // (b_streams * t_len))
    dev_end = dev_start + n_chunks * b_streams * t_len

    ext_key = ("extract", b_streams, t_len, bool(carry_cfg.use_carry))
    if ext_key not in jit_cache:
        jit_cache[ext_key] = jax.jit(
            lambda hw, idx, c4, s4, st: _forward_trunk_and_readout_controls_jax(hw, idx, c4, s4, st, model_cfg, carry_cfg)
        )
    ext_fn = jit_cache[ext_key]

    sw_key = ("sweep", int(carry_cfg.eval_vocab_chunk), b_streams * t_len)
    if sw_key not in jit_cache:
        jit_cache[sw_key] = jax.jit(
            lambda rv, ft, sh: _eval_chunk_tokens_multi_shifts_jax(rv, ft, sh, int(carry_cfg.eval_vocab_chunk))
        )
    sweep_fn = jit_cache[sw_key]

    t0 = time.perf_counter()
    d_h = int(model_cfg.d_c) // int(model_cfg.n_heads)
    want_bf16 = bool(model_cfg.bfloat16_weights)
    state = _init_jax_carry_state(model_cfg, b_streams, carry_cfg)
    cached_batches: list[tuple[Any, Any, Any, Any]] = []
    rope_off = 0
    for c_idx in range(n_chunks):
        seqs = [_load_slice_np(opened, dev_start + (s_i * n_chunks + c_idx) * t_len, dev_start + (s_i * n_chunks + c_idx) * t_len + t_len + 1, v_eff) for s_i in range(b_streams)]
        x_np = np.stack([s[:-1] for s in seqs], axis=0).astype(np.int32)
        y_np = np.stack([s[1:] for s in seqs], axis=0).astype(np.int32).reshape(-1)
        c_np, s_np = compute_rope_cos_sin_f64_np(d_h, t_len, rope_off, want_bf16)
        xc_f, sc_f, lo_f, state = ext_fn(
            hoisted_w, jax.device_put(x_np), _host_arr_to_jax_dt(c_np, want_bf16), _host_arr_to_jax_dt(s_np, want_bf16), state
        )
        cached_batches.append((xc_f, sc_f, lo_f, jax.device_put(y_np)))
        if carry_cfg.use_carry:
            rope_off += t_len

    ro_valid = _slice_valid_vocab(hoisted_w, model_cfg)
    coarse_grid = [(float(b), float(d)) for b in cal_cfg.beta_mult_grid for d in cal_cfg.lo_bias_delta_grid]
    if (1.0, 0.0) not in coarse_grid:
        coarse_grid.append((1.0, 0.0))
    (b_c, d_c), _, coarse_scores = _sweep_grid_on_cached_batches_jax(sweep_fn, ro_valid, cached_batches, coarse_grid)
    dev_base_ce = float(coarse_scores[(1.0, 0.0)])
    (b_f, d_f), fine_ce, _ = _sweep_grid_on_cached_batches_jax(sweep_fn, ro_valid, cached_batches, build_refined_cal_grid(b_c, d_c, cal_cfg))
    best_b, best_d, best_ce = (b_f, d_f, fine_ce) if fine_ce <= coarse_scores[(b_c, d_c)] else (b_c, d_c, coarse_scores[(b_c, d_c)])
    if dev_base_ce < best_ce:
        best_b, best_d, best_ce = 1.0, 0.0, dev_base_ce

    return {
        "best_beta_mult": round(float(best_b), 6),
        "best_lo_bias_delta": round(float(best_d), 6),
        "dev_baseline_ce": round(dev_base_ce, 6),
        "dev_calibrated_ce": round(best_ce, 6),
        "dev_gain_nats": round(best_ce - dev_base_ce, 6),
        "dev_start_idx": int(dev_start),
        "dev_end_idx": int(dev_end),
        "dev_tokens": int(dev_end - dev_start),
        "cal_wall_s": round(max(1.0e-6, time.perf_counter() - t0), 3),
    }


def _get_compiled_eval_step_fn(
    jit_cache: dict[tuple[Any, ...], Any], model_cfg: Wave103JaxModelConfig, carry_cfg: JaxCarryEvalConfig, cur_b: int, cur_t: int
) -> Any:
    key = ("step", cur_b, cur_t, bool(carry_cfg.use_carry), int(carry_cfg.eval_vocab_chunk))
    if key not in jit_cache:
        def _fn(hw: Any, rv: Any, idx: Any, y_f: Any, c4: Any, s4: Any, st: Any, sh: Any) -> Any:
            xc_f, sc_f, lo_f, nxt = _forward_trunk_and_readout_controls_jax(hw, idx, c4, s4, st, model_cfg, carry_cfg)
            nll_k, hit_k, cnt_c = _eval_chunk_tokens_multi_shifts_jax(rv, (xc_f, sc_f, lo_f, y_f), sh, int(carry_cfg.eval_vocab_chunk))
            return nll_k, hit_k, cnt_c, nxt

        jit_cache[key] = jax.jit(_fn)
    return jit_cache[key]


def _eval_stream_group_jax(
    hoisted_w: dict[str, Any], opened: Any, model_cfg: Wave103JaxModelConfig, carry_cfg: JaxCarryEvalConfig,
    shift_items: list[tuple[str, tuple[float, float]]], max_tokens: int, jit_cache: dict[tuple[Any, ...], Any],
) -> dict[str, dict[str, Any]]:
    v_eff = min(int(model_cfg.readout_cfg.vocab_size), WAVE103_VALID_VOCAB_SIZE)
    n_avail_tot = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
    t_len, b_streams, n_chunks, n_target = build_stream_chunk_indices(n_avail_tot, max_tokens, carry_cfg.seq_len, carry_cfg.batch_size)
    if n_target <= 0:
        return {name: format_eval_metrics(0.0, 0.0, 0, 1.0e-6) for name, _ in shift_items}

    d_h, want_bf16 = int(model_cfg.d_c) // int(model_cfg.n_heads), bool(model_cfg.bfloat16_weights)
    ro_valid = _slice_valid_vocab(hoisted_w, model_cfg)
    b_arr = jax.device_put(np.asarray([float(sh[0]) for _, sh in shift_items], dtype=np.float32))
    d_arr = jax.device_put(np.asarray([float(sh[1]) for _, sh in shift_items], dtype=np.float32))
    step_fn = _get_compiled_eval_step_fn(jit_cache, model_cfg, carry_cfg, b_streams, t_len)
    state = _init_jax_carry_state(model_cfg, b_streams, carry_cfg)
    nll_acc, hit_acc, cnt_acc, t0, rope_off = np.zeros((len(shift_items),), dtype=np.float64), np.zeros((len(shift_items),), dtype=np.float64), 0, time.perf_counter(), 0

    for c_idx in range(n_chunks):
        seqs = [_load_slice_np(opened, (s_i * n_chunks + c_idx) * t_len, (s_i * n_chunks + c_idx) * t_len + t_len + 1, v_eff) for s_i in range(b_streams)]
        x_np, y_np = np.stack([s[:-1] for s in seqs], axis=0).astype(np.int32), np.stack([s[1:] for s in seqs], axis=0).astype(np.int32).reshape(-1)
        c_np, s_np = compute_rope_cos_sin_f64_np(d_h, t_len, rope_off, want_bf16)
        nll_b, hit_b, cnt_b, state = step_fn(hoisted_w, ro_valid, jax.device_put(x_np), jax.device_put(y_np), _host_arr_to_jax_dt(c_np, want_bf16), _host_arr_to_jax_dt(s_np, want_bf16), state, (b_arr, d_arr))
        n_v, h_v, c_v = jax.device_get((nll_b, hit_b, cnt_b))
        nll_acc += np.asarray(n_v, dtype=np.float64)
        hit_acc += np.asarray(h_v, dtype=np.float64)
        cnt_acc += int(c_v)
        if carry_cfg.use_carry:
            rope_off += t_len

    covered = n_chunks * b_streams * t_len
    if covered < n_target:
        rem_state, rem_off = _init_jax_carry_state(model_cfg, 1, carry_cfg), 0
        for pos0 in range(covered, n_target, t_len):
            span = min(t_len, n_target - pos0)
            seq = _load_slice_np(opened, pos0, pos0 + span + 1, v_eff)
            rem_fn = _get_compiled_eval_step_fn(jit_cache, model_cfg, carry_cfg, 1, span)
            c_np, s_np = compute_rope_cos_sin_f64_np(d_h, span, rem_off, want_bf16)
            nll_b, hit_b, cnt_b, rem_state = rem_fn(hoisted_w, ro_valid, jax.device_put(seq[:-1][None, :]), jax.device_put(seq[1:]), _host_arr_to_jax_dt(c_np, want_bf16), _host_arr_to_jax_dt(s_np, want_bf16), rem_state, (b_arr, d_arr))
            n_v, h_v, c_v = jax.device_get((nll_b, hit_b, cnt_b))
            nll_acc += np.asarray(n_v, dtype=np.float64)
            hit_acc += np.asarray(h_v, dtype=np.float64)
            cnt_acc += int(c_v)
            if carry_cfg.use_carry:
                rem_off += span

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    return {name: format_eval_metrics(float(nll_acc[i]), float(hit_acc[i]), cnt_acc, wall_s) for i, (name, _) in enumerate(shift_items)}


def _eval_rep64k_jax_p4(
    hoisted_w: dict[str, Any], model_cfg: Wave103JaxModelConfig, carry_cfg: JaxCarryEvalConfig,
    shift_items: list[tuple[str, tuple[float, float]]], jit_cache: dict[tuple[Any, ...], Any],
) -> dict[str, dict[str, Any]]:
    x_all_t, y_all_t = load_representative_shard0_64k_eval_pack(seq_len=SHARD0_OFFICIAL_BLOCK_LEN_2048)
    v_eff = min(int(model_cfg.readout_cfg.vocab_size), WAVE103_VALID_VOCAB_SIZE)
    x_all, y_all = np.clip(x_all_t.numpy().astype(np.int32), 0, max(0, v_eff - 1)), np.clip(y_all_t.numpy().astype(np.int32), 0, max(0, v_eff - 1))
    t_chunk, b_step = min(int(carry_cfg.seq_len), int(x_all.shape[1])), max(1, int(carry_cfg.batch_size))
    d_h, want_bf16 = int(model_cfg.d_c) // int(model_cfg.n_heads), bool(model_cfg.bfloat16_weights)
    ro_valid = _slice_valid_vocab(hoisted_w, model_cfg)
    b_arr = jax.device_put(np.asarray([float(sh[0]) for _, sh in shift_items], dtype=np.float32))
    d_arr = jax.device_put(np.asarray([float(sh[1]) for _, sh in shift_items], dtype=np.float32))

    nll_acc, hit_acc, cnt_acc, t0 = np.zeros((len(shift_items),), dtype=np.float64), np.zeros((len(shift_items),), dtype=np.float64), 0, time.perf_counter()
    for b0 in range(0, x_all.shape[0], b_step):
        b1 = min(x_all.shape[0], b0 + b_step)
        cur_b = b1 - b0
        state = _init_jax_carry_state(model_cfg, cur_b, carry_cfg)
        for t0_i in range(0, x_all.shape[1], t_chunk):
            t1_i = min(x_all.shape[1], t0_i + t_chunk)
            cur_t = t1_i - t0_i
            step_fn = _get_compiled_eval_step_fn(jit_cache, model_cfg, carry_cfg, cur_b, cur_t)
            c_np, s_np = compute_rope_cos_sin_f64_np(d_h, cur_t, t0_i if carry_cfg.use_carry else 0, want_bf16)
            nll_b, hit_b, cnt_b, state = step_fn(hoisted_w, ro_valid, jax.device_put(x_all[b0:b1, t0_i:t1_i]), jax.device_put(y_all[b0:b1, t0_i:t1_i].reshape(-1)), _host_arr_to_jax_dt(c_np, want_bf16), _host_arr_to_jax_dt(s_np, want_bf16), state, (b_arr, d_arr))
            n_v, h_v, c_v = jax.device_get((nll_b, hit_b, cnt_b))
            nll_acc += np.asarray(n_v, dtype=np.float64)
            hit_acc += np.asarray(h_v, dtype=np.float64)
            cnt_acc += int(c_v)

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    return {name: format_eval_metrics(float(nll_acc[i]), float(hit_acc[i]), cnt_acc, wall_s) for i, (name, _) in enumerate(shift_items)}


def evaluate_jax_p4_suite_for_seq_len(
    hoisted_w: dict[str, Any],
    model_cfg: Wave103JaxModelConfig,
    val_source: Path | str | np.ndarray,
    modes: tuple[str, ...],
    carry_cfg: JaxCarryEvalConfig,
    cal_cfg: JaxScalarCalConfig,
    eval_bounds: tuple[int, bool],
) -> dict[str, Any]:
    """Run full `P4` suite (`baseline`, `cal_only`, `carry_only`, `carry_plus_cal`) in JAX (`7` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute evaluate_jax_p4_suite_for_seq_len.")
    max_tokens, eval_rep64k = eval_bounds
    opened = _open_token_source(val_source) if isinstance(val_source, (Path, str)) else val_source
    jit_cache: dict[tuple[Any, ...], Any] = {}
    req = set(modes)
    need_cal = ("cal_only" in req) or ("carry_plus_cal" in req)
    need_carry = ("carry_only" in req) or ("carry_plus_cal" in req)
    need_base = ("baseline" in req) or ("cal_only" in req)

    cal_info: dict[str, Any] | None = None
    cal_shift = (1.0, 0.0)
    if need_cal:
        cal_info = _calibrate_disjoint_dev_jax(
            hoisted_w, opened, model_cfg, replace(carry_cfg, use_carry=need_carry), cal_cfg, jit_cache
        )
        cal_shift = (float(cal_info["best_beta_mult"]), float(cal_info["best_lo_bias_delta"]))

    official_res: dict[str, dict[str, Any]] = {}
    rep64k_res: dict[str, dict[str, Any]] = {}
    if need_base:
        base_items = [(k, (1.0, 0.0) if k == "baseline" else cal_shift) for k in ("baseline", "cal_only") if k in req]
        nc_cfg = replace(carry_cfg, use_carry=False)
        if int(max_tokens) > 0:
            official_res.update(_eval_stream_group_jax(hoisted_w, opened, model_cfg, nc_cfg, base_items, int(max_tokens), jit_cache))
        if eval_rep64k:
            rep64k_res.update(_eval_rep64k_jax_p4(hoisted_w, model_cfg, nc_cfg, base_items, jit_cache))

    if need_carry:
        carry_items = [(k, (1.0, 0.0) if k == "carry_only" else cal_shift) for k in ("carry_only", "carry_plus_cal") if k in req]
        c_cfg = replace(carry_cfg, use_carry=True)
        if int(max_tokens) > 0:
            official_res.update(_eval_stream_group_jax(hoisted_w, opened, model_cfg, c_cfg, carry_items, int(max_tokens), jit_cache))
        if eval_rep64k:
            rep64k_res.update(_eval_rep64k_jax_p4(hoisted_w, model_cfg, c_cfg, carry_items, jit_cache))

    base_ce = official_res.get("baseline", {}).get("val_ce")
    deltas = {k: round(float(r["val_ce"]) - float(base_ce), 6) for k, r in official_res.items()} if base_ce is not None else {}
    return {
        "seq_len": int(carry_cfg.seq_len),
        "carry_config": asdict(carry_cfg),
        "calibration": cal_info,
        "official_10m": official_res,
        "deltas_vs_baseline": deltas,
        "rep64k": rep64k_res,
    }


def run_jax_tpu_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Official `10.49M` + `P4` evaluation on JAX (`TPU v5e-1` or CPU) (`<= 8` args)."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute run_jax_tpu_eval.")
    validate_wave103_disjoint_dev_split(int(args.dev_start_idx))
    modes = tuple(m.strip() for m in str(args.modes).split(",") if m.strip())
    if not modes or any(m not in WAVE103_JAX_EVAL_VALID_MODES for m in modes):
        raise ValueError(f"Invalid --modes {modes}; expected subset of {sorted(WAVE103_JAX_EVAL_VALID_MODES)}")
    seq_lens = tuple(int(s.strip()) for s in str(args.seq_lens).split(",") if s.strip())
    if not seq_lens or any(s <= 0 for s in seq_lens):
        raise ValueError(f"Invalid --seq-lens {args.seq_lens!r}")

    soup_list = resolve_soup_ckpt_paths(getattr(args, "soup_ckpts", None))
    soup_info: dict[str, Any] | None = None
    if soup_list:
        if len(soup_list) < 2:
            raise ValueError(f"--soup-ckpts requires >= 2 checkpoints, got {len(soup_list)}.")
        soup_out = Path(args.soup_out) if args.soup_out is not None else soup_list[0].with_name(f"{soup_list[0].stem}_multi_soup.pt")
        eval_ckpt, soup_metrics = _build_multi_soup_checkpoint(soup_list, soup_out, torch.device("cpu"))
        soup_info = {"soup_ckpt": str(soup_out), "soup_sources": [str(p) for p in soup_list], "soup_metrics": soup_metrics}
    elif args.checkpoint is not None:
        eval_ckpt = Path(args.checkpoint)
        if args.ema_checkpoint is not None:
            soup_out = Path(args.soup_out) if args.soup_out is not None else eval_ckpt.with_name(f"{eval_ckpt.stem}_soup.pt")
            eval_ckpt, soup_metrics = _build_soup_checkpoint(eval_ckpt, Path(args.ema_checkpoint), soup_out, torch.device("cpu"))
            soup_info = {"soup_ckpt": str(soup_out), "soup_sources": [str(args.checkpoint), str(args.ema_checkpoint)], "soup_metrics": soup_metrics}
    else:
        raise ValueError("Either --checkpoint or --soup-ckpts must be provided.")

    params, aux_state, cfg_dict, _ = load_torch_pt_into_wave103_jax(eval_ckpt)
    model_cfg = build_model_cfg_from_dict(cfg_dict, force_fp32=bool(args.fp32))
    if bool(args.fp32):
        params = _cast_params_fp32_if_needed(params)
    hoisted_w = prepare_wave103_step_weights(params, aux_state, model_cfg, eval_mode=True)

    eff_max_tok = 0 if bool(args.rep64k_only) else int(args.max_tokens)
    eff_rep64k = bool(args.rep64k or args.rep64k_only)
    cal_cfg = JaxScalarCalConfig(dev_start_idx=int(args.dev_start_idx), dev_tokens=int(args.dev_tokens))

    by_seq_len: dict[str, Any] = {}
    with _TrainingShardReadSpy() as spy:
        for t_len in seq_lens:
            c_cfg = JaxCarryEvalConfig(
                seq_len=int(t_len),
                batch_size=int(args.batch_size),
                eval_vocab_chunk=int(args.eval_vocab_chunk),
                query_chunk_size=int(args.query_chunk_size),
                local_kv_carry=int(args.local_kv_carry),
                global_kv_carry=int(args.global_kv_carry),
                use_carry=True,
            )
            by_seq_len[str(t_len)] = evaluate_jax_p4_suite_for_seq_len(
                hoisted_w, model_cfg, Path(args.val_path), modes, c_cfg, cal_cfg, (eff_max_tok, eff_rep64k)
            )
    if spy.violations:
        raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")

    first_res = by_seq_len[str(seq_lens[0])]
    report: dict[str, Any] = {
        "checkpoint": str(eval_ckpt),
        "backend": str(jax.devices()[0].platform),
        "bfloat16_weights": bool(model_cfg.bfloat16_weights),
        "num_layers": int(model_cfg.num_layers),
        "resid_scale": float(model_cfg.resid_scale),
        "soup": soup_info,
        "seq_lens": list(seq_lens),
        "by_seq_len": by_seq_len,
        "p4": first_res if len(seq_lens) == 1 else None,
        "training_shard_read_violations": spy.violations,
        "zero_backward_verified": True,
    }
    if args.json_out is not None:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 103 JAX/TPU Official 10.49M + P4 Evaluator")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--ema-checkpoint", type=Path, default=None)
    p.add_argument("--soup-ckpts", type=str, nargs="+", default=None)
    p.add_argument("--soup-out", type=Path, default=None)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--modes", type=str, default="baseline,carry_plus_cal")
    p.add_argument("--seq-lens", "--seq-len", dest="seq_lens", type=str, default="2048,1024")
    p.add_argument("--batch-size", type=int, default=WAVE103_JAX_EVAL_BATCH_STREAMS)
    p.add_argument("--eval-vocab-chunk", type=int, default=WAVE103_JAX_EVAL_VOCAB_CHUNK)
    p.add_argument("--query-chunk-size", type=int, default=WAVE103_JAX_EVAL_QUERY_CHUNK)
    p.add_argument("--local-kv-carry", type=int, default=WAVE103_JAX_EVAL_LOCAL_CARRY)
    p.add_argument("--global-kv-carry", type=int, default=WAVE103_JAX_EVAL_GLOBAL_CARRY)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--dev-start-idx", type=int, default=WAVE103_JAX_EVAL_DEV_START)
    p.add_argument("--dev-tokens", type=int, default=WAVE103_JAX_EVAL_DEV_TOKENS)
    p.add_argument("--rep64k", action="store_true")
    p.add_argument("--rep64k-only", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    rep = run_jax_tpu_eval(parse_args(argv))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
