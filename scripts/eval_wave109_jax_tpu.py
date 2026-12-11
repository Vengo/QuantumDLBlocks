#!/usr/bin/env python3
"""Wave 109 Pure-JAX TPU Official `10.49M` + `T=2048 P4` Carry/Cal Fix Evaluator.

When to Use This Script:
- Resolve and audit the `+0.0263`-nat `T=2048 P4` carry/cal regression observed on
  `w107_12l_a2s2_riem_900m_cd96.pt`, and certify all Wave 109 Track B / Track A checkpoints
  on Official `10,485,760` FineWeb Shard-0 tokens and `Rep64K`.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Fixes four exact limitations of `eval_wave105_jax_tpu.py` / `eval_wave106_jax_tpu.py` without
  modifying frozen predecessor scripts:
  1. Isolates `baseline`, `cal_only`, `carry_kv_only` (KV + readin + half-key carry ON,
     Compact-WY `wy_s` carry RESET per chunk), `carry_wy_only`, and `carry_plus_cal`.
  2. Supports selectable `--rope-offset-mode {chunk_reset, continuous, window_capped}` and
     model-matched `rope_base`.
  3. Decouples `(beta_root_mult, beta_fine_mult, lo_delta)` calibration on the disjoint
     `64K` dev split `[14_485_760 : 14_551_296]` (`WAVE109_VAL_DEV64K_START:END`).
  4. Computes actual `a2_s2` `top1_acc_pct` (replacing `eval_wave105_jax_tpu.py:154`'s hardcoded `0.0`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp

    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _open_token_source,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_COMPACT_WY_HEAD_DIM,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_VAC_SCALE,
    WAVE103_VALID_VOCAB_SIZE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_linear_split_jax,
    _complex_rms_norm_jax,
    _jmm,
    _packed_complex_linear_jax,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _readin_forward_jax,
    _rsqrt_jax,
    _ve_forward_jax,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import WAVE104_A2_NORM_EPS  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import (  # noqa: E402
    Wave109BornAttnConfig,
    _resolve_head_gamma_jax,
    resolve_wave109_compact_wy_layers,
    resolve_wave109_window_schedule,
)
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    WAVE109_DEFAULT_ROPE_BASE,
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    load_torch_pt_into_wave109_jax,
    prepare_wave109_step_weights,
    resolve_wave109_bipartite_layout,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_VAL_DEV64K_END,
    WAVE109_VAL_DEV64K_START,
    WAVE109_VAL_DEV64K_TOKENS,
)
from scripts.eval_wave103_jax_tpu import (  # noqa: E402
    WAVE103_JAX_EVAL_LO_GRID,
    JaxCarryEvalConfig,
    _compact_wy_carry_jax,
    _host_arr_to_jax_dt,
    _readin_with_carry_jax,
    compute_rope_cos_sin_f64_np,
)
from scripts.eval_wave105_jax_tpu import WAVE105_EVAL_BATCH_STREAMS, WAVE105_EVAL_VOCAB_CHUNK  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_EVAL_BATCH_STREAMS: int = WAVE105_EVAL_BATCH_STREAMS
WAVE109_EVAL_DEV_START: int = WAVE109_VAL_DEV64K_START
WAVE109_EVAL_DEV_END: int = WAVE109_VAL_DEV64K_END
WAVE109_EVAL_DEV_TOKENS: int = WAVE109_VAL_DEV64K_TOKENS
WAVE109_BETA_ROOT_GRID: tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
WAVE109_BETA_FINE_GRID: tuple[float, ...] = (0.85, 0.95, 1.00, 1.05, 1.15)
WAVE109_VALID_EVAL_MODES: frozenset[str] = frozenset(
    ("baseline", "cal_only", "carry_kv_only", "carry_wy_only", "carry_plus_cal")
)
WAVE109_VALID_ROPE_MODES: frozenset[str] = frozenset(("chunk_reset", "continuous", "window_capped"))


@dataclass(frozen=True)
class Wave109EvalConfig:
    """Configuration for Wave 109 `T=2048 P4` carry/cal diagnostics & `10.49M` eval."""

    seq_len: int = 2048
    batch_streams: int = WAVE109_EVAL_BATCH_STREAMS
    use_kv_carry: bool = False
    use_wy_carry: bool = False
    rope_offset_mode: str = "chunk_reset"
    max_seq_len: int = 2048

    def __post_init__(self) -> None:
        if str(self.rope_offset_mode) not in WAVE109_VALID_ROPE_MODES:
            raise ValueError(f"Unsupported rope_offset_mode={self.rope_offset_mode!r}")


def resolve_rope_offset(chunk_idx: int, seq_len: int, eval_cfg: Wave109EvalConfig) -> int:
    """Compute RoPE chunk position offset for `chunk_reset`, `continuous`, or `window_capped`."""
    mode = str(eval_cfg.rope_offset_mode)
    if mode == "chunk_reset" or not eval_cfg.use_kv_carry:
        return 0
    raw_off = int(chunk_idx) * int(seq_len)
    if mode == "window_capped":
        return raw_off % max(1, int(eval_cfg.max_seq_len))
    return raw_off


def build_decoupled_cal_grid(
    root_grid: tuple[float, ...] = WAVE109_BETA_ROOT_GRID,
    fine_grid: tuple[float, ...] = WAVE109_BETA_FINE_GRID,
    lo_grid: tuple[float, ...] = WAVE103_JAX_EVAL_LO_GRID,
) -> list[tuple[float, float, float]]:
    """Build decoupled `(beta_root_mult, beta_fine_mult, lo_delta)` calibration search grid."""
    return [(float(br), float(bf), float(ld)) for br in root_grid for bf in fine_grid for ld in lo_grid]


def build_cluster_slot_to_vocab(aux_host: dict[str, Any] | None, head_vocab: int, num_clusters: int, cluster_cap: int) -> np.ndarray:
    """Invert `(tok_cluster, tok_slot)` into `(K, C_cap)` vocabulary lookup for exact `a2_s2` Top-1."""
    table = np.zeros((int(num_clusters), int(cluster_cap)), dtype=np.int32)
    if aux_host is None or "tok_cluster" not in aux_host or "tok_slot" not in aux_host:
        return table
    tc = np.asarray(aux_host["tok_cluster"], dtype=np.int32)
    ts = np.asarray(aux_host["tok_slot"], dtype=np.int32)
    for v_id in range(int(head_vocab), int(tc.shape[0])):
        c_i, s_i = int(tc[v_id]), int(ts[v_id])
        if 0 <= c_i < int(num_clusters) and 0 <= s_i < int(cluster_cap):
            table[c_i, s_i] = v_id
    return table


def cfg_from_ckpt_dict(d: dict[str, Any]) -> Wave109JaxModelConfig:
    """Reconstruct `Wave109JaxModelConfig` from Wave 106–109 `.pt` checkpoint metadata."""
    ro_d = dict(d.get("readout_cfg", {}))
    ac_d = dict(d.get("attn_cfg", {}))
    d_c = int(d.get("d_c", 768))
    rc = Wave109JaxReadoutConfig(
        readout_mode=str(ro_d.get("readout_mode", "a2_s2")),
        d_model_ri=int(ro_d.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_d.get("vocab_size", WAVE103_VALID_VOCAB_SIZE)),
        vocab_pad=int(ro_d.get("vocab_pad", 51_200)),
        chunk_tokens=int(ro_d.get("chunk_tokens", 1024)),
        head_vocab=int(ro_d.get("head_vocab", 8192)),
        num_clusters=int(ro_d.get("num_clusters", 32)),
        cluster_cap=int(ro_d.get("cluster_cap", 1536)),
        tail_dim=int(ro_d.get("tail_dim", d_c)),
        bucket_tok_cap=int(ro_d.get("bucket_tok_cap", 512)),
        coinc_max=float(ro_d.get("coinc_max", 12.0)),
        coinc_fine_max=float(ro_d.get("coinc_fine_max", 24.0)),
        beta_max=float(ro_d.get("beta_max", 100.0)),
        beta_floor_ratio=float(ro_d.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_d.get("beta_slope", 0.50)),
        enable_int8_ste=bool(ro_d.get("enable_int8_ste", False)),
    )
    return Wave109JaxModelConfig(
        d_c=d_c,
        n_heads=int(d.get("n_heads", 12)),
        num_layers=int(d.get("num_layers", 8)),
        mlp_expansion=float(d.get("mlp_expansion", 4.0)),
        max_seq_len=int(d.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(d.get("bipartite_mat_dim", 0)),
        ve_num_phases=int(d.get("ve_num_phases", 128)),
        num_ve_banks=int(d.get("num_ve_banks", 3)),
        bos_token_id=int(d.get("bos_token_id", 50_256)),
        bfloat16_weights=bool(d.get("bfloat16_weights", True)),
        remat_policy="none",
        gemm_layout="split_4gemm",
        resid_scale=float(d.get("resid_scale", 1.0 / math.sqrt(float(max(1, int(d.get("num_layers", 8))))))),
        rope_base=float(d.get("rope_base", WAVE109_DEFAULT_ROPE_BASE)),
        window_pattern=str(d.get("window_pattern", "3:1")),
        attn_cfg=Wave109BornAttnConfig(
            window_size=int(ac_d.get("window_size", 256)),
            use_pallas=False,
            attn_mode=str(ac_d.get("attn_mode", "p2_p4" if "attn_mode" in ac_d else "p2")),
        ),
        readout_cfg=rc,
    )


def resolve_w109_kv_carry_len(win_l: int, use_kv_carry: bool) -> int:
    """Resolve KV carry buffer length (`max(0, wl - 1)` for sliding window, `512` for global)."""
    if not bool(use_kv_carry):
        return 0
    return max(0, int(win_l) - 1) if int(win_l) > 0 else 512


def _jax_kv_cached_w109_born_attention(
    q_pair: tuple[Any, Any],
    k_pair: tuple[Any, Any],
    v_pair: tuple[Any, Any],
    doc_tuple: tuple[Any, Any, Any, Any],
    meta: tuple[int, float, int, str],
) -> tuple[Any, Any]:
    """Pure-JAX query-tiled causal `<BOS>`-isolated `w(s) = s^2 + gamma_h * s^4` Born attention (`5` args)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_q_all, doc_k_all, vac_floor, gamma_h = doc_tuple
    win, eps, q_chunk_cfg, attn_mode = meta
    _, n_heads, seq_q, _ = q_re.shape
    seq_k = k_re.shape[2]
    prefix_len = seq_k - seq_q
    work_dt, acc_dt = q_re.dtype, jnp.float32
    prec = jax.lax.Precision.HIGHEST if work_dt == jnp.float32 else jax.lax.Precision.DEFAULT

    vf = jnp.asarray(vac_floor, dtype=acc_dt)
    vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)
    gam_4d = _resolve_head_gamma_jax(gamma_h, n_heads, attn_mode).reshape(1, n_heads, 1, 1)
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

        c_re = jnp.matmul(qr_c, kr_t, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(
            qi_c, ki_t, preferred_element_type=acc_dt, precision=prec
        )
        c_im = jnp.matmul(qi_c, kr_t, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(
            qr_c, ki_t, preferred_element_type=acc_dt, precision=prec
        )
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
        poly_w = s2 + gam_4d * (s2 * s2)

        q_pos = (prefix_len + t_q[q0:q1]).reshape(1, 1, q1 - q0, 1)
        k_pos = t_k[k_lo:k_hi].reshape(1, 1, 1, k_hi - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        valid = valid & (doc_q_all[:, None, q0:q1, None] == doc_k_all[:, None, None, k_lo:k_hi])

        u = jnp.where(valid, poly_w, 0.0)
        denom = jnp.maximum(jnp.sum(u, axis=-1, keepdims=True) + vac_term, eps)
        w = (u / denom).astype(work_dt)
        out_re_list.append(jnp.matmul(w, vr_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))
        out_im_list.append(jnp.matmul(w, vi_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))

    if len(out_re_list) == 1:
        return out_re_list[0], out_im_list[0]
    return jnp.concatenate(out_re_list, axis=2), jnp.concatenate(out_im_list, axis=2)


def _init_w109_carry_state(cfg: Wave109JaxModelConfig, eval_cfg: Wave109EvalConfig) -> dict[str, Any]:
    bsz, n_l, d_c, n_h = int(eval_cfg.batch_streams), int(cfg.num_layers), int(cfg.d_c), int(cfg.n_heads)
    d_h = d_c // n_h
    dt = jnp.bfloat16 if bool(cfg.bfloat16_weights) else jnp.float32
    d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
    h_wy = d_c // d_wy_h
    eye_wy = jnp.broadcast_to(jnp.eye(d_wy_h, dtype=jnp.float32)[None, :, :], (bsz * h_wy, d_wy_h, d_wy_h))
    wy_layers = resolve_wave109_compact_wy_layers(n_l, cfg.window_pattern)
    win_sched = resolve_wave109_window_schedule(n_l, cfg.attn_cfg.window_size, cfg.window_pattern)
    kv_len = lambda wl: resolve_w109_kv_carry_len(wl, eval_cfg.use_kv_carry)
    return {
        "prev_readin_last": jnp.zeros((bsz, 1, 2 * d_c), dtype=dt),
        "prev_doc_last": jnp.full((bsz, 1), -1, dtype=jnp.int32),
        "doc_offset": jnp.zeros((bsz, 1), dtype=jnp.int32),
        "k_unshift_re": jnp.zeros((n_l, bsz, n_h, 1, d_h), dtype=dt),
        "k_unshift_im": jnp.zeros((n_l, bsz, n_h, 1, d_h), dtype=dt),
        "kv_k_re": [jnp.zeros((bsz, n_h, kv_len(win_sched[i]), d_h), dtype=dt) for i in range(n_l)],
        "kv_k_im": [jnp.zeros((bsz, n_h, kv_len(win_sched[i]), d_h), dtype=dt) for i in range(n_l)],
        "kv_v_re": [jnp.zeros((bsz, n_h, kv_len(win_sched[i]), d_h), dtype=dt) for i in range(n_l)],
        "kv_v_im": [jnp.zeros((bsz, n_h, kv_len(win_sched[i]), d_h), dtype=dt) for i in range(n_l)],
        "kv_docs": [jnp.full((bsz, kv_len(win_sched[i])), -1, dtype=jnp.int32) for i in range(n_l)],
        "wy_s_re": {str(i): eye_wy for i in wy_layers},
        "wy_s_im": {str(i): jnp.zeros_like(eye_wy) for i in wy_layers},
        "wy_doc_end": jnp.full((bsz,), -1, dtype=jnp.int32),
    }


def _forward_block_w109_carry(
    x_ri: Any, blk_w: dict[str, Any], aux_in: tuple[Any, Any, Any, Any, Any, Any], carry_state: dict[str, Any],
    cfg: Wave109JaxModelConfig, meta: tuple[int, int, int, bool],
) -> tuple[Any, dict[str, Any]]:
    """Forward one Wave 109 block with isolated KV vs Compact-WY carry (`6` args <= 8)."""
    x0_ri, cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, window_size, keep_len, use_wy_carry = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, dt = int(cfg.d_c), int(cfg.n_heads), x_ri.dtype
    d_h, gate_ch, r_sc = d_c // n_h, min(16, 2 * d_c), float(cfg.resid_scale)
    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = _complex_rms_norm_jax(x)
    qkv_ri = _packed_complex_linear_jax(h, blk_w["qkv_proj"])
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
                jnp.concatenate((ku_r[l_idx], k_re), axis=2), jnp.concatenate((ku_i[l_idx], k_im), axis=2),
                jnp.concatenate((prev_doc_eff, doc_ids), axis=1),
            )
            k_re, k_im = kr_ext[:, :, 1:, :], ki_ext[:, :, 1:, :]
        elif seq_t > 1:
            k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)
        ku_r, ku_i = ku_r.at[l_idx].set(next_ku_r), ku_i.at[l_idx].set(next_ku_i)

    qk_scale = float(d_h) ** 0.25
    q_re, q_im, k_re, k_im = q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale
    vr = blk_w["vac_raw"].astype(jnp.float32)
    vac_floor = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    kv_kr, kv_ki = list(carry_state["kv_k_re"]), list(carry_state["kv_k_im"])
    kv_vr, kv_vi, kv_dc = list(carry_state["kv_v_re"]), list(carry_state["kv_v_im"]), list(carry_state["kv_docs"])
    attn_gamma = blk_w.get("attn_gamma")
    attn_mode = str(cfg.attn_cfg.attn_mode)
    if keep_len > 0:
        k_re_f, k_im_f = jnp.concatenate((kv_kr[l_idx], k_re), axis=2), jnp.concatenate((kv_ki[l_idx], k_im), axis=2)
        v_re_f, v_im_f = jnp.concatenate((kv_vr[l_idx], v_re), axis=2), jnp.concatenate((kv_vi[l_idx], v_im), axis=2)
        doc_f = jnp.concatenate((kv_dc[l_idx], doc_ids), axis=1)
        o_re, o_im = _jax_kv_cached_w109_born_attention(
            (q_re, q_im), (k_re_f, k_im_f), (v_re_f, v_im_f), (doc_ids, doc_f, vac_floor, attn_gamma),
            (int(window_size), float(cfg.attn_cfg.vac_eps), 256, attn_mode),
        )
        kv_kr[l_idx], kv_ki[l_idx] = k_re_f[:, :, -keep_len:, :], k_im_f[:, :, -keep_len:, :]
        kv_vr[l_idx], kv_vi[l_idx] = v_re_f[:, :, -keep_len:, :], v_im_f[:, :, -keep_len:, :]
        kv_dc[l_idx] = doc_f[:, -keep_len:]
    else:
        o_re, o_im = _jax_kv_cached_w109_born_attention(
            (q_re, q_im), (k_re, k_im), (v_re, v_im), (doc_ids, doc_ids, vac_floor, attn_gamma),
            (int(window_size), float(cfg.attn_cfg.vac_eps), 256, attn_mode),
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
    x = x + r_sc * _packed_complex_linear_jax(o_ri_f, blk_w["out_proj"])

    wy_sr, wy_si = dict(carry_state["wy_s_re"]), dict(carry_state["wy_s_im"])
    if "compact_wy" in blk_w:
        wy_p = blk_w["compact_wy"]
        d_wy_h = min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(WAVE103_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, WAVE103_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        k_ri = _packed_complex_linear_jax(x, wy_p["proj_k"])
        v_r_wy, v_i_wy = _complex_head_unit_norm_jax(jnp.swapaxes(k_ri[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(k_ri[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2))
        g_raw = _jmm(x.astype(wy_p["alpha_gate_proj"]["weight"].dtype), wy_p["alpha_gate_proj"]["weight"].T)
        alpha = jnp.swapaxes(wy_p["theta_wy"].astype(jnp.float32)[None, None, :] * ((g_raw * g_raw) / (1.0 + g_raw * g_raw)), 1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).astype(dt), ((-2.0 * alpha) / den_wy).astype(dt)
        eye_wy = jnp.broadcast_to(jnp.eye(d_wy_h, dtype=jnp.float32)[None, :, :], (bsz * h_wy, d_wy_h, d_wy_h))
        seed_r = wy_sr[str(l_idx)] if use_wy_carry else eye_wy
        seed_i = wy_si[str(l_idx)] if use_wy_carry else jnp.zeros_like(eye_wy)
        seed_doc = carry_state["wy_doc_end"] if use_wy_carry else jnp.full((bsz,), -1, dtype=jnp.int32)
        y_re_wy, y_im_wy, se_r, se_i = _compact_wy_carry_jax(
            (jnp.swapaxes(x[..., :d_c].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(x[..., d_c:].reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2)),
            (v_r_wy, v_i_wy), (tau_re, tau_im), doc_ids, (seed_r, seed_i, seed_doc),
        )
        if use_wy_carry:
            wy_sr[str(l_idx)], wy_si[str(l_idx)] = se_r, se_i
        x = jnp.concatenate((jnp.swapaxes(y_re_wy, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(y_im_wy, 1, 2).reshape(bsz, seq_t, d_c)), axis=-1)

    ent_p = blk_w["entangler"]
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat, n_tok = num_mat_h * mat_dim * mat_dim, bsz * seq_t
    h_ent = _complex_rms_norm_jax(x)
    if "in_proj" in ent_p:
        h_ent = _packed_complex_linear_jax(h_ent, ent_p["in_proj"])
    from qdlblocks_jax.wave103_pallas_kernels import wave103_pallas_bipartite_32x32

    r3, i3 = wave103_pallas_bipartite_32x32(
        jnp.swapaxes(h_ent[..., :flat_mat].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
        jnp.swapaxes(h_ent[..., flat_mat:].reshape(n_tok, num_mat_h, mat_dim, mat_dim), 0, 1),
        ent_p["u_a_re"], ent_p["u_a_im"], ent_p["u_b_re"], ent_p["u_b_im"],
        (ent_p["pswap_theta"], ent_p["ctrl_phi"], WAVE103_NORM_EPS), use_pallas=False,
    )
    or_b, oi_b = jnp.swapaxes(r3, 0, 1).reshape(bsz, seq_t, flat_mat), jnp.swapaxes(i3, 0, 1).reshape(bsz, seq_t, flat_mat)
    psi_out = _complex_linear_split_jax(or_b, oi_b, ent_p["out_proj"]) if "out_proj" in ent_p else jnp.concatenate((or_b, oi_b), axis=-1)
    g_e = ent_p["gate_raw"].astype(jnp.float32)
    x = x + r_sc * ((g_e * g_e / (1.0 + g_e * g_e)).astype(dt) * psi_out.astype(dt))

    h_mlp = _complex_rms_norm_jax(x)
    mlp_w = blk_w["mlp"]
    z_ri = _packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]})
    d_hid = z_ri.shape[-1] // 2
    kt = mlp_w["kerr_thresh"]
    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
    x = x + r_sc * _packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]})
    return x, {**carry_state, "k_unshift_re": ku_r, "k_unshift_im": ku_i, "kv_k_re": kv_kr, "kv_k_im": kv_ki, "kv_v_re": kv_vr, "kv_v_im": kv_vi, "kv_docs": kv_dc, "wy_s_re": wy_sr, "wy_s_im": wy_si}


def _top1_chunk_hits(
    xc_c: Any,
    sc_c: Any,
    dc_c: Any,
    y_c: Any,
    v_c: Any,
    ro_h: dict[str, Any],
    aux_t: tuple[Any, Any],
    v_head: int,
) -> Any:
    """Compute exact `a2_s2` Top-1 hits on a small token slice `(C, d)` to avoid HBM OOM (`8` args <= 8)."""
    tok_cluster, tok_slot = aux_t
    w_r, wp_r, gam_r = ro_h["w_root_eff"], ro_h["w_root_pos"], ro_h["gamma_coinc"]
    r_raw = jnp.matmul(xc_c, w_r.T, preferred_element_type=jnp.float32)
    r_eff = r_raw + gam_r * (r_raw * r_raw * r_raw)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc_c[:, None] * r_eff - dc_c[:, None])
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)), 0.0)
    up_s = jnp.minimum(up, WAVE103_HOMODYNE_UP_SWITCH)
    intens_r = wp_r[None, :] * ((up_s * up_s) ** 4)
    pred_root = jnp.argmax(intens_r, axis=-1)

    y_safe = jnp.where(v_c, y_c, 0)
    y_is_tail = v_c & (y_c >= v_head)
    y_root = jnp.where(y_is_tail, v_head + tok_cluster[y_safe], y_safe)
    head_hit = (pred_root < v_head) & (pred_root == y_root)
    tail_cl_hit = (pred_root >= v_head) & y_is_tail & ((pred_root - v_head) == tok_cluster[y_safe])

    z_proj = jnp.matmul(xc_c, ro_h["p_tail"].astype(xc_c.dtype), preferred_element_type=jnp.float32)
    z_fine = (z_proj * jax.lax.rsqrt(jnp.sum(z_proj * z_proj, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)).astype(xc_c.dtype)
    pred_cl = jnp.maximum(pred_root - v_head, 0)
    w_f_sel = ro_h["w_fine_eff"][pred_cl]
    wp_f_sel = ro_h["w_fine_pos"][pred_cl]
    s_fine = sc_c * ro_h["beta_fine_ratio"]
    d_fine = dc_c + ro_h["lo_bias_fine"]
    rf_raw = jnp.matmul(w_f_sel.astype(z_fine.dtype), z_fine[..., None], preferred_element_type=jnp.float32)[..., 0]
    rf_eff = rf_raw + ro_h["gamma_fine"] * (rf_raw * rf_raw * rf_raw)
    uf = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_fine[:, None] * rf_eff - d_fine[:, None])
    upf = jnp.where(uf >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (uf + jnp.sqrt(uf * uf + WAVE103_HOMODYNE_RAMP_EPS)), 0.0)
    intens_f = wp_f_sel * ((jnp.minimum(upf, WAVE103_HOMODYNE_UP_SWITCH) ** 2) ** 4)
    pred_slot = jnp.argmax(intens_f, axis=-1)
    tail_hit = tail_cl_hit & (pred_slot == tok_slot[y_safe])
    return jnp.sum(((head_hit | tail_hit) & v_c).astype(jnp.float32))


def _score_chunk_w109_jax(
    xc_flat: Any, sc_flat: Any, lo_flat: Any, y_flat: Any, ro_h: dict[str, Any], aux_state: dict[str, Any], cfg: Wave109JaxModelConfig, cal_triple: tuple[Any, Any, Any]
) -> tuple[Any, Any]:
    """Compute exact `a2_s2` NLL sum AND real Top-1 hit count with decoupled `(beta_root, beta_fine, lo_delta)` (`8` args)."""
    bm_root, bm_fine, ld = cal_triple
    rc = cfg.readout_cfg
    exact_r = xc_flat.dtype == jnp.float32
    sc_root = sc_flat * bm_root
    lo_cal = lo_flat + ld
    dc_cal = WAVE103_LO_DETUNE_MAX * (lo_cal * _rsqrt_jax(1.0 + lo_cal * lo_cal, exact_r))

    ro_decoupled = {
        **ro_h,
        "beta_fine_ratio": ro_h["beta_fine_ratio"] * (bm_fine / jnp.maximum(bm_root, 1.0e-6)),
    }
    v_valid, v_head = int(rc.vocab_size), int(rc.head_vocab)
    v_row = (y_flat >= 0) & (y_flat < v_valid)
    n_v = jnp.sum(v_row.astype(jnp.float32))
    mean_nll = wave108_fused_a2s2_loss_jax(xc_flat, y_flat, ro_decoupled, aux_state, (sc_root, dc_cal), rc.to_w106_ro_cfg())

    # Exact Top-1 hit count over root head + best cluster leaf in bounded 256-token chunks (prevents TPU HBM OOM)
    n_tok = int(xc_flat.shape[0])
    tok_ch = math.gcd(n_tok, 256)
    n_ch = max(1, n_tok // tok_ch)
    xc_ch = xc_flat.reshape(n_ch, tok_ch, int(rc.d_model_ri))
    sc_ch = sc_root.reshape(n_ch, tok_ch)
    dc_ch = dc_cal.reshape(n_ch, tok_ch)
    y_ch = y_flat.reshape(n_ch, tok_ch)
    v_ch = v_row.reshape(n_ch, tok_ch)
    aux_t = (jax.lax.stop_gradient(aux_state["tok_cluster"]), jax.lax.stop_gradient(aux_state["tok_slot"]))

    def _top1_body(idx_c: Any, acc: Any) -> Any:
        return acc + _top1_chunk_hits(xc_ch[idx_c], sc_ch[idx_c], dc_ch[idx_c], y_ch[idx_c], v_ch[idx_c], ro_decoupled, aux_t, v_head)

    hit_sum = jax.lax.fori_loop(0, n_ch, _top1_body, jnp.array(0.0, dtype=jnp.float32))
    return mean_nll * n_v, hit_sum


def _forward_w109_eval_trunk_features(
    hw: dict[str, Any],
    x_b: Any,
    rope_pair: tuple[Any, Any],
    carry_in: Any,
    cfg: Wave109JaxModelConfig,
    eval_cfg: Wave109EvalConfig,
) -> tuple[Any, Any, Any, Any]:
    """Top-level pure eval chunk trunk returning `(xc_flat, sc, lo, carry_out)` (`6` args <= 8)."""
    c4, s4 = rope_pair
    rc, d_c = cfg.readout_cfg, int(cfg.d_c)
    doc_local = jnp.cumsum((x_b == int(cfg.bos_token_id)).astype(jnp.int32), axis=1)
    doc_ids = doc_local + carry_in["doc_offset"]
    prev_doc_eff = carry_in["prev_doc_last"] if eval_cfg.use_kv_carry else (doc_ids[:, :1] - 1)
    if eval_cfg.use_kv_carry:
        x0, next_readin_last = _readin_with_carry_jax(
            hw["read_in"], x_b, doc_ids, carry_in["prev_readin_last"], prev_doc_eff, d_c
        )
    else:
        x0 = _readin_forward_jax(hw["read_in"], x_b, doc_ids, d_c)
        next_readin_last = x0[:, -1:, :]
    dt = x0.dtype
    ves = [_ve_forward_jax(hw["ve_banks"][str(i)], x_b, d_c, cfg.ve_num_phases) for i in range(len(hw["ve_banks"]))]
    x0_f = x0.astype(jnp.float32)
    x0_unit = x0_f * _rsqrt_jax(jnp.sum(x0_f * x0_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, dt == jnp.float32)
    win_sched = resolve_wave109_window_schedule(int(cfg.num_layers), cfg.attn_cfg.window_size, cfg.window_pattern)
    theta_x0 = hw["psi0_highway"]["theta_x0"]

    x, n_half, enc_states, carry_cur = x0, int(cfg.num_layers) // 2, [], carry_in
    for idx_l in range(int(cfg.num_layers)):
        if idx_l >= n_half and enc_states:
            sk = _rational_sigmoid_01_jax(hw["skip_weights"][idx_l - n_half].astype(jnp.float32), dt == jnp.float32).astype(dt)
            x = x + sk * enc_states.pop()
        x = _psi0_highway_jax(x, x0_unit, theta_x0[idx_l])
        ve_l = ves[idx_l] if idx_l < len(ves) else (ves[int(cfg.num_layers) - 1 - idx_l] if (int(cfg.num_layers) - 1 - idx_l) < len(ves) else None)
        win_l = win_sched[idx_l]
        keep_l = resolve_w109_kv_carry_len(win_l, eval_cfg.use_kv_carry)
        x, carry_cur = _forward_block_w109_carry(
            x, hw["blocks"][str(idx_l)], (x0, c4, s4, doc_ids, prev_doc_eff, ve_l), carry_cur, cfg, (idx_l, win_l, keep_l, eval_cfg.use_wy_carry)
        )
        if idx_l < n_half:
            enc_states.append(x)

    h_ri = _complex_rms_norm_jax(x)
    exact_r = dt == jnp.float32
    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(dt)
    ro_h = hw["readout"]
    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    sc = (ro_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo = (jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]).reshape(-1)
    carry_out = {**carry_cur, "prev_readin_last": next_readin_last, "prev_doc_last": doc_ids[:, -1:], "doc_offset": doc_ids[:, -1:], "wy_doc_end": doc_ids[:, -1]}
    return xc_norm.reshape(-1, int(rc.d_model_ri)), sc, lo, carry_out


def _forward_w109_eval_trunk_and_score(
    hw: dict[str, Any],
    aux_s: Any,
    x_b: Any,
    y_b: Any,
    rope_pair: tuple[Any, Any],
    carry_in: Any,
    cfg: Wave109JaxModelConfig,
    ctx: tuple[Wave109EvalConfig, tuple[Any, Any, Any]],
) -> tuple[Any, Any, Any]:
    """Top-level pure eval chunk forward + carry update + chunk scoring (`8` args <= 8)."""
    eval_cfg, cal_t = ctx
    xc_flat, sc, lo, carry_out = _forward_w109_eval_trunk_features(hw, x_b, rope_pair, carry_in, cfg, eval_cfg)
    nll_s, hit_s = _score_chunk_w109_jax(xc_flat, sc, lo, y_b.reshape(-1), hw["readout"], aux_s, cfg, cal_t)
    return nll_s, hit_s, carry_out


def _make_w109_dev_extract_fn(cfg: Wave109JaxModelConfig, eval_cfg: Wave109EvalConfig) -> Any:

    @jax.jit
    def _extract_step(hw: dict[str, Any], x_b: Any, c4: Any, s4: Any, carry_in: Any) -> tuple[Any, Any, Any, Any]:
        return _forward_w109_eval_trunk_features(hw, x_b, (c4, s4), carry_in, cfg, eval_cfg)

    return _extract_step


def _make_w109_dev_nll_fn(cfg: Wave109JaxModelConfig) -> Any:

    @jax.jit
    def _nll_step(
        ro_h: dict[str, Any], aux_s: Any, xc_flat: Any, sc_flat: Any, lo_flat: Any, y_flat: Any, cal_t: tuple[Any, Any, Any]
    ) -> Any:
        bm_root, bm_fine, ld = cal_t
        rc = cfg.readout_cfg
        exact_r = xc_flat.dtype == jnp.float32
        sc_root = sc_flat * bm_root
        lo_cal = lo_flat + ld
        dc_cal = WAVE103_LO_DETUNE_MAX * (lo_cal * _rsqrt_jax(1.0 + lo_cal * lo_cal, exact_r))
        ro_dec = {**ro_h, "beta_fine_ratio": ro_h["beta_fine_ratio"] * (bm_fine / jnp.maximum(bm_root, 1.0e-6))}
        v_row = (y_flat >= 0) & (y_flat < int(rc.vocab_size))
        n_v = jnp.sum(v_row.astype(jnp.float32))
        mean_nll = wave108_fused_a2s2_loss_jax(xc_flat, y_flat, ro_dec, aux_s, (sc_root, dc_cal), rc.to_w106_ro_cfg())
        return mean_nll * n_v, n_v

    return _nll_step


def _calibrate_dev64k_cached(
    hoisted_w: dict[str, Any],
    aux_state: Any,
    cfg: Wave109JaxModelConfig,
    eval_cfg: Wave109EvalConfig,
    tokens_1d: np.ndarray,
    cal_grid: tuple[tuple[float, float, float], ...],
    nll_fn: Any,
) -> tuple[tuple[float, float, float], float]:
    """Extract `Dev64K` trunk features ONCE then sweep `cal_grid` over readout-only NLL (`7` args <= 8)."""
    seq_len, b_str = int(eval_cfg.seq_len), int(eval_cfg.batch_streams)
    n_tok = int(tokens_1d.size) - 1
    n_chunks = n_tok // (b_str * seq_len)
    stream_len = n_chunks * seq_len
    carry = _init_w109_carry_state(cfg, eval_cfg)
    want_bf16, d_h = bool(cfg.bfloat16_weights), int(cfg.d_c) // int(cfg.n_heads)
    extract_fn = _make_w109_dev_extract_fn(cfg, eval_cfg)
    cached_chunks: list[tuple[Any, Any, Any, Any]] = []
    for ch in range(n_chunks):
        off = ch * seq_len
        xs = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_str)], axis=0).astype(np.int32)
        ys = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_str)], axis=0).astype(np.int32)
        rope_off = resolve_rope_offset(ch, seq_len, eval_cfg)
        cos_np, sin_np = compute_rope_cos_sin_f64_np(d_h, seq_len, rope_off, want_bf16, base=float(cfg.rope_base))
        xc_f, sc_f, lo_f, carry = extract_fn(
            hoisted_w, jnp.asarray(xs), _host_arr_to_jax_dt(cos_np, want_bf16), _host_arr_to_jax_dt(sin_np, want_bf16), carry
        )
        cached_chunks.append((xc_f, sc_f, lo_f, jnp.asarray(ys.reshape(-1))))
    best_cal, best_ce = (1.0, 1.0, 0.0), float("inf")
    ro_h = hoisted_w["readout"]
    for br, bf, ld in cal_grid:
        cal_j = (jnp.array(float(br), dtype=jnp.float32), jnp.array(float(bf), dtype=jnp.float32), jnp.array(float(ld), dtype=jnp.float32))
        tot_nll, tot_v = 0.0, 0.0
        for xc_f, sc_f, lo_f, y_f in cached_chunks:
            nll_s, nv_s = nll_fn(ro_h, aux_state, xc_f, sc_f, lo_f, y_f, cal_j)
            tot_nll += float(nll_s)
            tot_v += float(nv_s)
        ce = tot_nll / max(1.0, tot_v)
        if ce < best_ce:
            best_ce, best_cal = ce, (float(br), float(bf), float(ld))
    return best_cal, round(best_ce, 6)


def _make_w109_eval_step_fn(cfg: Wave109JaxModelConfig, eval_cfg: Wave109EvalConfig) -> Any:

    @jax.jit
    def _eval_step(
        hw: dict[str, Any], aux_s: Any, x_b: Any, y_b: Any, c4: Any, s4: Any, carry_in: Any, cal_t: tuple[Any, Any, Any]
    ) -> tuple[Any, Any, Any]:
        return _forward_w109_eval_trunk_and_score(hw, aux_s, x_b, y_b, (c4, s4), carry_in, cfg, (eval_cfg, cal_t))

    return _eval_step


def _run_w109_stream_eval(
    hoisted_w: dict[str, Any], aux_state: Any, cfg: Wave109JaxModelConfig, eval_cfg: Wave109EvalConfig,
    eval_step_fn: Any, tokens_1d: np.ndarray, cal_triple: tuple[float, float, float],
) -> dict[str, float]:
    seq_len, b_str = int(eval_cfg.seq_len), int(eval_cfg.batch_streams)
    n_tok = int(tokens_1d.size) - 1
    n_chunks = n_tok // (b_str * seq_len)
    stream_len = n_chunks * seq_len
    carry = _init_w109_carry_state(cfg, eval_cfg)
    cal_j = tuple(jnp.array(float(v), dtype=jnp.float32) for v in cal_triple)
    want_bf16, d_h = bool(cfg.bfloat16_weights), int(cfg.d_c) // int(cfg.n_heads)

    tot_nll, tot_hit, tot_tok = 0.0, 0.0, 0
    t0 = time.perf_counter()
    for ch in range(n_chunks):
        off = ch * seq_len
        xs = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_str)], axis=0).astype(np.int32)
        ys = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_str)], axis=0).astype(np.int32)
        rope_off = resolve_rope_offset(ch, seq_len, eval_cfg)
        cos_np, sin_np = compute_rope_cos_sin_f64_np(d_h, seq_len, rope_off, want_bf16, base=float(cfg.rope_base))
        nll_s, hit_s, carry = eval_step_fn(
            hoisted_w, aux_state, jnp.asarray(xs), jnp.asarray(ys),
            _host_arr_to_jax_dt(cos_np, want_bf16), _host_arr_to_jax_dt(sin_np, want_bf16), carry, cal_j,
        )
        tot_nll += float(nll_s)
        tot_hit += float(hit_s)
        tot_tok += b_str * seq_len
    dt = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "val_ce": round(ce, 6), "val_ppl": round(pow(math.e, min(20.0, ce)), 4),
        "top1_acc_pct": round(100.0 * tot_hit / float(max(1, tot_tok)), 4),
        "eval_tokens": float(tot_tok), "tok_per_s": round(float(tot_tok) / dt, 1), "wall_s": round(dt, 3),
    }


def _eval_mode_flags(mode_name: str) -> tuple[bool, bool, bool]:
    if mode_name == "baseline":
        return False, False, False
    if mode_name == "cal_only":
        return False, False, True
    if mode_name == "carry_kv_only":
        return True, False, False
    if mode_name == "carry_wy_only":
        return True, True, False
    if mode_name == "carry_plus_cal":
        return True, True, True
    raise ValueError(f"Unknown eval mode {mode_name!r}")


def main() -> None:
    """Run Wave 109 Official `10.49M` + `T=2048 P4` carry/cal fix evaluation (`0` training-shard reads)."""
    p = argparse.ArgumentParser(description="Wave 109 Pure-JAX TPU Official 10.49M + T=2048 P4 Carry/Cal Fix Evaluator")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-lens", type=str, default="2048")
    p.add_argument("--modes", type=str, default="baseline,cal_only,carry_kv_only,carry_wy_only,carry_plus_cal")
    p.add_argument("--rope-offset-mode", type=str, default="chunk_reset", choices=("chunk_reset", "continuous", "window_capped"))
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--batch-streams", type=int, default=WAVE109_EVAL_BATCH_STREAMS)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    params_host, aux_host, cfg_dict, _ = load_torch_pt_into_wave109_jax(args.checkpoint)
    cfg = cfg_from_ckpt_dict(cfg_dict)
    params_dev = jax.tree_util.tree_map(lambda v: _host_arr_to_jax_dt(v, bool(cfg.bfloat16_weights)), params_host)
    aux_dev = jax.tree_util.tree_map(lambda v: jnp.asarray(v), aux_host) if aux_host is not None else None
    hoisted_w = prepare_wave109_step_weights(params_dev, aux_dev, cfg, eval_mode=True)

    seq_lens = [int(s.strip()) for s in args.seq_lens.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    cal_grid = build_decoupled_cal_grid()
    dev_nll_fn = _make_w109_dev_nll_fn(cfg)
    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint), "num_layers": int(cfg.num_layers), "d_c": int(cfg.d_c),
        "rope_base": float(cfg.rope_base), "rope_offset_mode": str(args.rope_offset_mode),
        "dev_slice": [WAVE109_EVAL_DEV_START, WAVE109_EVAL_DEV_END], "modes": {},
    }

    with _TrainingShardReadSpy() as spy:
        src = _open_token_source(args.val_path)
        off_tok = np.asarray(src[: int(args.max_tokens) + 1], dtype=np.int32)
        dev_tok = np.asarray(src[WAVE109_EVAL_DEV_START : WAVE109_EVAL_DEV_END + 1], dtype=np.int32)
        for seq_t in seq_lens:
            t_key = f"T{seq_t}"
            out["modes"][t_key] = {}
            for m_name in modes:
                use_kv, use_wy, do_cal = _eval_mode_flags(m_name)
                ev_cfg = Wave109EvalConfig(
                    seq_len=seq_t, batch_streams=int(args.batch_streams),
                    use_kv_carry=use_kv, use_wy_carry=use_wy, rope_offset_mode=str(args.rope_offset_mode), max_seq_len=int(cfg.max_seq_len),
                )
                step_fn = _make_w109_eval_step_fn(cfg, ev_cfg)
                best_cal, best_dev_ce = (1.0, 1.0, 0.0), None
                if do_cal:
                    best_cal, best_dev_ce = _calibrate_dev64k_cached(hoisted_w, aux_dev, cfg, ev_cfg, dev_tok, cal_grid, dev_nll_fn)
                res = _run_w109_stream_eval(hoisted_w, aux_dev, cfg, ev_cfg, step_fn, off_tok, best_cal)
                res.update({"cal_beta_root": best_cal[0], "cal_beta_fine": best_cal[1], "cal_lo_delta": best_cal[2], "dev64k_ce": best_dev_ce})
                out["modes"][t_key][m_name] = res
                print(f"[W109 Eval {t_key} {m_name}] CE={res['val_ce']:.4f} Top1={res['top1_acc_pct']:.2f}% cal={best_cal}", flush=True)
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
        out["training_shard_read_violations"] = spy.violations

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W109 EVAL DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
