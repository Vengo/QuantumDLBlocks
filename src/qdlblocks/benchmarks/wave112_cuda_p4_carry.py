r"""Wave 112/113 PyTorch CUDA `P4` Continuous-Carry Official `10.49M` Evaluator.

When to Use This Building Block:
- Evaluate any `Wave112CudaQuantumGPT` checkpoint (`entangler_mode` in `none|inline_unitary|su2_cayley|legacy`,
  `wy_mode` in `legacy|damped`, `skip_mode` in `additive|su2_cayley`) on Official `10,485,760` (`10 * 2^20`)
  sequential FineWeb Shard-0 tokens using Wave 109's exact `P4` continuous-carry protocol:
  1. Continuous `<BOS>` `doc_ids` across chunk boundaries (`B` parallel contiguous streams).
  2. Read-in bigram smear carry across chunk boundaries (`same_doc`-masked).
  3. Continuous `float64` Half-RoPE position offsets (`continuous` | `chunk_reset` | `window_capped`).
  4. Global-layer half-key-shift boundary carry (`window_size == 0`).
  5. Per-layer KV-cache carry (`keep_len = win - 1` for sliding-window layers, `512` for global layers)
     with exact query-tiled causal `<BOS>`-isolated quartic Born attention `w(s) = s^2 + gamma_h * s^4`.
  6. Chunkwise Compact-WY Householder matrix-state carry (`use_wy_carry=True`), preserving `wy_mode="damped"`.

Why It Was Built & Provenance (`Wave 113` / `EXPERIMENT_PLAN_132.md` / Rule 4 & Rule 6):
- Ports the exact `P4` continuous-carry protocol from `scripts/eval_wave109_jax_tpu.py` natively onto PyTorch
  CUDA (`0` forbidden ops, `0` `complex64`, `0` mutations to frozen Wave 103–110 files) so Wave 112/113
  `su2_cayley + wy_damped` checkpoints can be certified directly on local `RTX 5060 Ti` (`0 CU`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from qdlblocks.benchmarks.qubit_ensemble_eval import _open_token_source
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.kernels.wave110_triton_quartic_born_attn import W110_TRITON_BORN_EPS
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_COMPACT_WY_CHUNK,
    W110_CUDA_NORM_EPS,
    _complex_mm_torch,
    _inv_rec_tril_complex_torch,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    packed_complex_linear_torch,
    psi0_highway_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import W110_CUDA_VAC_SCALE
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    WAVE112_CUDA_WY_ALPHA_MAX,
    Wave112CudaBlock,
    Wave112CudaQuantumGPT,
)
from scripts.eval_wave110_cuda import (
    W110_CUDA_EVAL_PPL_CAP,
    CudaEvalConfig,
    _compute_a2s2_top1_hits_chunked,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with scripts/eval_wave109_jax_tpu.py P4 Continuous-Carry Protocol
# ==============================================================================
W112_P4_VALID_EVAL_MODES: tuple[str, ...] = ("baseline", "carry_kv_only", "carry_kv_wy")
W112_P4_VALID_ROPE_MODES: tuple[str, ...] = ("continuous", "chunk_reset", "window_capped")
W112_P4_GLOBAL_KV_CARRY_LEN: int = 512
W112_P4_ATTN_Q_CHUNK: int = 512
W112_P4_SMEAR_CH: int = 16
W112_P4_PROGRESS_EVERY_CHUNKS: int = 256


@dataclass(frozen=True)
class Wave112P4CarryConfig:
    """Configuration for Wave 112/113 CUDA `P4` continuous-carry evaluation (`<= 8` fields)."""

    eval_mode: str = "carry_kv_wy"
    rope_offset_mode: str = "continuous"
    q_chunk: int = W112_P4_ATTN_Q_CHUNK
    global_kv_carry_len: int = W112_P4_GLOBAL_KV_CARRY_LEN

    def __post_init__(self) -> None:
        if str(self.eval_mode) not in W112_P4_VALID_EVAL_MODES:
            raise ValueError(f"Unsupported eval_mode={self.eval_mode!r}")
        if str(self.rope_offset_mode) not in W112_P4_VALID_ROPE_MODES:
            raise ValueError(f"Unsupported rope_offset_mode={self.rope_offset_mode!r}")

    @property
    def use_kv_carry(self) -> bool:
        return self.eval_mode in ("carry_kv_only", "carry_kv_wy")

    @property
    def use_wy_carry(self) -> bool:
        return self.eval_mode == "carry_kv_wy"


def resolve_w112_p4_kv_carry_len(win_l: int, p4_cfg: Wave112P4CarryConfig) -> int:
    """Resolve KV carry buffer length (`max(0, wl - 1)` for sliding window, `512` for global)."""
    if not p4_cfg.use_kv_carry:
        return 0
    return max(0, int(win_l) - 1) if int(win_l) > 0 else int(p4_cfg.global_kv_carry_len)


def resolve_w112_p4_rope_offset(chunk_idx: int, seq_len: int, max_seq_len: int, p4_cfg: Wave112P4CarryConfig) -> int:
    """Compute exact RoPE chunk position offset for `continuous`, `chunk_reset`, or `window_capped`."""
    if (not p4_cfg.use_kv_carry) or p4_cfg.rope_offset_mode == "chunk_reset":
        return 0
    raw_off = int(chunk_idx) * int(seq_len)
    if p4_cfg.rope_offset_mode == "window_capped":
        return raw_off % max(1, int(max_seq_len))
    return raw_off


def compute_half_rope_f64_torch(
    d_h: int,
    seq_t: int,
    rope_offset: int,
    rope_base: float,
    device_and_dtype: tuple[torch.device, torch.dtype],
) -> tuple[Tensor, Tensor]:
    """Compute exact `float64` Half-RoPE `(cos_4d, sin_4d)` matching `Wave110` & `Wave109` (`5` args <= 8)."""
    device, dtype = device_and_dtype
    rot_dims = max(1, int(d_h) // 2)
    rot_freq = 1.0 / (float(rope_base) ** (np.arange(0, rot_dims, dtype=np.float64) / float(rot_dims)))
    inv_freq = np.concatenate((rot_freq, np.zeros((int(d_h) - rot_dims,), dtype=np.float64)), axis=0)
    pos = np.arange(int(rope_offset), int(rope_offset) + int(seq_t), dtype=np.float64)
    ang = np.outer(pos, inv_freq)
    cos_t = torch.from_numpy(np.ascontiguousarray(np.cos(ang))).to(device=device, dtype=dtype).view(1, 1, seq_t, d_h)
    sin_t = torch.from_numpy(np.ascontiguousarray(np.sin(ang))).to(device=device, dtype=dtype).view(1, 1, seq_t, d_h)
    return cos_t, sin_t


def _parallel_reset_matrix_prefix_with_seed_torch(
    q_r: Tensor,
    q_i: Tensor,
    link_b: Tensor,
    seed_r: Tensor,
    seed_i: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Vectorized parallel matrix prefix scan with incoming `(seed_r, seed_i)` returning `(s_in_r, s_in_i, s_end_r, s_end_i)`."""
    n_bh, n_blk, d_h, _ = q_r.shape
    dt = q_r.dtype
    pr = torch.cat((seed_r.to(dt).unsqueeze(1), q_r), dim=1)
    pi = torch.cat((seed_i.to(dt).unsqueeze(1), q_i), dim=1)
    lk = torch.cat((torch.zeros((n_bh, 1), device=q_r.device, dtype=torch.bool), link_b), dim=1)
    total_len = n_blk + 1
    step = 1
    while step < total_len:
        prod_r, prod_i = _complex_mm_torch(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        m_hi = lk[:, step:].unsqueeze(-1).unsqueeze(-1)
        new_r = torch.where(m_hi, prod_r.to(dt), pr[:, step:])
        new_i = torch.where(m_hi, prod_i.to(dt), pi[:, step:])
        new_l = lk[:, step:] & lk[:, :-step]
        pr = torch.cat((pr[:, :step], new_r), dim=1)
        pi = torch.cat((pi[:, :step], new_i), dim=1)
        lk = torch.cat((lk[:, :step], new_l), dim=1)
        step *= 2
    return pr[:, :-1], pi[:, :-1], pr[:, -1], pi[:, -1]


def compact_wy_householder_carry_torch(
    psi_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    tau_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor,
    seed_state: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Chunkwise Compact-WY Householder with cross-chunk `(seed_r, seed_i, doc_end_prev)` carry (`5` args <= 8)."""
    psi_re, psi_im = psi_pair
    v_re, v_im = v_pair
    tau_re, tau_im = tau_pair
    seed_r, seed_i, doc_end_prev = seed_state
    bsz, n_heads, seq_t, d_h = psi_re.shape
    if seq_t == 0:
        return psi_re, psi_im, seed_r, seed_i
    dt, c_sz, n_bh = psi_re.dtype, W110_CUDA_COMPACT_WY_CHUNK, bsz * n_heads
    use_bf16 = bool(psi_re.is_cuda and dt == torch.bfloat16)
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        z_v = psi_re.new_zeros((bsz, n_heads, pad_len, d_h))
        z_t = tau_re.new_zeros((bsz, n_heads, pad_len))
        psi_re, psi_im = torch.cat((psi_re, z_v), dim=2), torch.cat((psi_im, z_v), dim=2)
        v_re, v_im = torch.cat((v_re, z_v), dim=2), torch.cat((v_im, z_v), dim=2)
        tau_re, tau_im = torch.cat((tau_re, z_t), dim=2), torch.cat((tau_im, z_t), dim=2)
        doc_pad = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
    else:
        doc_pad = doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_r, p_i = psi_re.reshape(n_bh, n_blk, c_sz, d_h), psi_im.reshape(n_bh, n_blk, c_sz, d_h)
    v_r, v_i = v_re.reshape(n_bh, n_blk, c_sz, d_h), v_im.reshape(n_bh, n_blk, c_sz, d_h)
    tr_c, ti_c = tau_re.reshape(n_bh, n_blk, c_sz).float(), tau_im.reshape(n_bh, n_blk, c_sz).float()
    doc_c = doc_pad[:, None, :].expand(bsz, n_heads, t_pad).reshape(n_bh, n_blk, c_sz)

    gram_re = (torch.matmul(v_r, v_r.transpose(-1, -2)) + torch.matmul(v_i, v_i.transpose(-1, -2))).float()
    gram_im = (torch.matmul(v_r, v_i.transpose(-1, -2)) - torch.matmul(v_i, v_r.transpose(-1, -2))).float()
    same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
    ones_c = torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool)
    tril_s = torch.tril(ones_c, diagonal=-1).view(1, 1, c_sz, c_sz)
    tril_d = torch.tril(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    triu_d = torch.triu(ones_c, diagonal=0).view(1, 1, c_sz, c_sz)
    z0 = gram_re.new_zeros(())
    lr = torch.where(same_doc & tril_s, gram_re, z0)
    li = torch.where(same_doc & tril_s, gram_im, z0)
    m_re = tr_c.unsqueeze(-1) * lr - ti_c.unsqueeze(-1) * li
    m_im = tr_c.unsqueeze(-1) * li + ti_c.unsqueeze(-1) * lr

    ir_f, ii_f = _inv_rec_tril_complex_torch(m_re.reshape(n_bh * n_blk, c_sz, c_sz), m_im.reshape(n_bh * n_blk, c_sz, c_sz), c_sz, use_bf16)
    inv_re, inv_im = ir_f.reshape(n_bh, n_blk, c_sz, c_sz), ii_f.reshape(n_bh, n_blk, c_sz, c_sz)
    t_re = torch.where(same_doc & tril_d, inv_re * tr_c.unsqueeze(-2) - inv_im * ti_c.unsqueeze(-2), z0).to(dt)
    t_im = torch.where(same_doc & tril_d, inv_re * ti_c.unsqueeze(-2) + inv_im * tr_c.unsqueeze(-2), z0).to(dt)

    end_m = (doc_c == doc_c[:, :, -1:]).to(dt).unsqueeze(-1)
    ve_r, ve_i = v_r * end_m, v_i * end_m
    tvh_r, tvh_i = _complex_mm_torch(t_re, t_im, ve_r, -ve_i)
    q_ru, q_iu = _complex_mm_torch(ve_r.transpose(-1, -2), ve_i.transpose(-1, -2), tvh_r.to(dt), tvh_i.to(dt))
    eye_d = torch.eye(d_h, device=psi_re.device, dtype=dt).view(1, 1, d_h, d_h)
    q_r, q_i = eye_d + q_ru.to(dt), q_iu.to(dt)

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    init_doc = doc_end_prev[:, None].expand(bsz, n_heads).reshape(n_bh, 1)
    prev_end = torch.cat((init_doc, e_doc[:, :-1]), dim=1) if n_blk > 1 else init_doc
    link_b = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1) & (prev_end == s_doc)
    s_in_r, s_in_i, s_end_r, s_end_i = _parallel_reset_matrix_prefix_with_seed_torch(q_r, q_i, link_b, seed_r, seed_i)

    carry_m = ((doc_c == prev_end.unsqueeze(-1)) & (doc_c == s_doc.unsqueeze(-1))).unsqueeze(-1)
    car_r, car_i = _complex_mm_torch(p_r, p_i, s_in_r.transpose(-1, -2), s_in_i.transpose(-1, -2))
    pe_r, pe_i = torch.where(carry_m, car_r.to(dt), p_r), torch.where(carry_m, car_i.to(dt), p_i)
    a_r, a_i = _complex_mm_torch(v_r, -v_i, pe_r.transpose(-1, -2), pe_i.transpose(-1, -2))
    a_r, a_i = torch.where(same_doc, a_r, a_r.new_zeros(())).to(dt), torch.where(same_doc, a_i, a_i.new_zeros(())).to(dt)
    wr_w, wi_w = _complex_mm_torch(t_re, t_im, a_r, a_i)
    w_r, w_i = torch.where(triu_d, wr_w, wr_w.new_zeros(())).to(dt), torch.where(triu_d, wi_w, wi_w.new_zeros(())).to(dt)
    upd_r, upd_i = _complex_mm_torch(w_r.transpose(-1, -2), w_i.transpose(-1, -2), v_r, v_i)
    return (
        (pe_r.float() + upd_r.float()).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].to(dt),
        (pe_i.float() + upd_i.float()).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].to(dt),
        s_end_r.float(),
        s_end_i.float(),
    )


def kv_cached_quartic_born_attn_torch(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_and_ctrl: tuple[Tensor, Tensor, Tensor, Tensor | None],
    meta: tuple[int, float, int],
) -> tuple[Tensor, Tensor]:
    """Query-tiled causal `<BOS>`-isolated `w(s) = s^2 + gamma_h * s^4` Born attention supporting `T_k >= T_q` (`5` args)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_q_all, doc_k_all, vac_floor, gamma_h = doc_and_ctrl
    win, eps, q_chunk_cfg = meta
    _, n_heads, seq_q, _ = q_re.shape
    seq_k = int(k_re.size(2))
    prefix_len = seq_k - seq_q
    work_dt, dev = q_re.dtype, q_re.device

    vf = vac_floor.float()
    vac_term = vf.view(1, n_heads, 1, 1) if vf.numel() == n_heads else vf.view(1, 1, 1, 1)
    gam_4d = gamma_h.float().view(1, n_heads, 1, 1) if gamma_h is not None else None
    q_chunk = max(1, min(seq_q, int(q_chunk_cfg)))
    t_q = torch.arange(seq_q, device=dev, dtype=torch.int32)
    t_k = torch.arange(seq_k, device=dev, dtype=torch.int32)
    out_re_list: list[Tensor] = []
    out_im_list: list[Tensor] = []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, prefix_len + q0 - win + 1)
        k_hi = prefix_len + q1
        qr_c, qi_c = q_re[:, :, q0:q1, :], q_im[:, :, q0:q1, :]
        kr_t = k_re[:, :, k_lo:k_hi, :].transpose(-1, -2)
        ki_t = k_im[:, :, k_lo:k_hi, :].transpose(-1, -2)
        vr_c, vi_c = v_re[:, :, k_lo:k_hi, :], v_im[:, :, k_lo:k_hi, :]

        c_re = torch.matmul(qr_c, kr_t).float() + torch.matmul(qi_c, ki_t).float()
        c_im = torch.matmul(qi_c, kr_t).float() - torch.matmul(qr_c, ki_t).float()
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
        poly_w = (s2 + gam_4d * (s2 * s2)) if gam_4d is not None else s2

        q_pos = (prefix_len + t_q[q0:q1]).view(1, 1, q1 - q0, 1)
        k_pos = t_k[k_lo:k_hi].view(1, 1, 1, k_hi - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        valid = valid & (doc_q_all[:, None, q0:q1, None] == doc_k_all[:, None, None, k_lo:k_hi])

        u = torch.where(valid, poly_w, poly_w.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, u.new_full((), float(eps)))
        w = (u / denom).to(work_dt)
        out_re_list.append(torch.matmul(w, vr_c).to(work_dt))
        out_im_list.append(torch.matmul(w, vi_c).to(work_dt))

    if len(out_re_list) == 1:
        return out_re_list[0], out_im_list[0]
    return torch.cat(out_re_list, dim=2), torch.cat(out_im_list, dim=2)


def init_wave112_p4_carry_state(
    model: Wave112CudaQuantumGPT,
    batch_streams: int,
    p4_cfg: Wave112P4CarryConfig,
) -> dict[str, Any]:
    """Allocate per-stream KV, read-in smear, half-key-shift, and Compact-WY carry buffers (`3` args <= 8)."""
    cfg = model.cfg
    dev = next(model.parameters()).device
    dt = model.read_in.fat_readin.lift_proj.weight_re.dtype
    bsz, n_l, d_c, n_h = int(batch_streams), int(cfg.num_layers), int(cfg.d_c), int(cfg.n_heads)
    d_h = d_c // n_h
    win_sched = resolve_w110_window_schedule(n_l, cfg.window_size, cfg.window_pattern)
    wy_layers = resolve_w110_compact_wy_layers(n_l)

    wy_s_re: dict[int, Tensor] = {}
    wy_s_im: dict[int, Tensor] = {}
    for l_idx in wy_layers:
        blk = model.blocks[str(l_idx)]
        if blk.compact_wy is not None:
            h_wy, d_wy_h = int(blk.compact_wy.h_wy), int(blk.compact_wy.d_wy_h)
            eye = torch.eye(d_wy_h, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz * h_wy, d_wy_h, d_wy_h).clone()
            wy_s_re[l_idx] = eye
            wy_s_im[l_idx] = torch.zeros_like(eye)

    kv_lens = [resolve_w112_p4_kv_carry_len(win_sched[i], p4_cfg) for i in range(n_l)]
    return {
        "prev_readin_last": torch.zeros((bsz, 1, 2 * d_c), device=dev, dtype=dt),
        "prev_doc_last": torch.full((bsz, 1), -1, device=dev, dtype=torch.int32),
        "doc_offset": torch.zeros((bsz, 1), device=dev, dtype=torch.int32),
        "k_unshift_re": [torch.zeros((bsz, n_h, 1, d_h), device=dev, dtype=dt) for _ in range(n_l)],
        "k_unshift_im": [torch.zeros((bsz, n_h, 1, d_h), device=dev, dtype=dt) for _ in range(n_l)],
        "kv_k_re": [torch.zeros((bsz, n_h, kv_lens[i], d_h), device=dev, dtype=dt) for i in range(n_l)],
        "kv_k_im": [torch.zeros((bsz, n_h, kv_lens[i], d_h), device=dev, dtype=dt) for i in range(n_l)],
        "kv_v_re": [torch.zeros((bsz, n_h, kv_lens[i], d_h), device=dev, dtype=dt) for i in range(n_l)],
        "kv_v_im": [torch.zeros((bsz, n_h, kv_lens[i], d_h), device=dev, dtype=dt) for i in range(n_l)],
        "kv_docs": [torch.full((bsz, kv_lens[i]), -1, device=dev, dtype=torch.int32) for i in range(n_l)],
        "wy_s_re": wy_s_re,
        "wy_s_im": wy_s_im,
        "wy_doc_end": torch.full((bsz,), -1, device=dev, dtype=torch.int32),
    }


def _readin_with_carry_torch(
    model: Wave112CudaQuantumGPT,
    idx_l: Tensor,
    doc_ids: Tensor,
    carry: dict[str, Any],
    use_kv_carry: bool,
) -> tuple[Tensor, Tensor]:
    """Forward Wave 110/112 read-in with optional cross-chunk bigram smear carry (`5` args <= 8)."""
    fr = model.read_in.fat_readin
    dt = fr.lift_proj.weight_re.dtype
    n_ph = fr.phase_table.phase_fp32.size(-1)
    p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
    phi = fr.phase_table.phase_fp32[idx_l]
    cs = torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt)
    x_ri = fr.lift_proj(cs)
    next_last = x_ri[:, -1:, :].detach()
    smear_ch = min(W112_P4_SMEAR_CH, 2 * int(model.cfg.d_c))
    if use_kv_carry:
        x_prev = torch.cat((carry["prev_readin_last"].to(dt), x_ri[:, :-1, :]), dim=1)
        doc_prev = torch.cat((carry["prev_doc_last"], doc_ids[:, :-1]), dim=1)
        same_doc = (doc_ids == doc_prev).unsqueeze(-1).float()
        g_raw = fr.smear_gate(x_ri[:, :, :smear_ch].to(fr.smear_gate.weight.dtype))
        g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw) * same_doc
        x_ri = x_ri + g_rat.to(dt) * x_prev
    elif idx_l.size(1) > 1:
        g_raw = fr.smear_gate(x_ri[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
        g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
        g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
        x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_rat.to(dt) * x_ri[:, :-1]), dim=1)
    return complex_rms_norm_torch(x_ri), next_last


def _apply_compact_wy_w112_carry(
    blk: Wave112CudaBlock,
    x: Tensor,
    doc_ids: Tensor,
    carry: dict[str, Any],
    meta: tuple[int, bool],
) -> Tensor:
    """Apply Wave 112 Compact-WY (`damped` | `legacy`) with cross-chunk matrix carry (`5` args <= 8)."""
    wy = blk.compact_wy
    if wy is None:
        return x
    l_idx, use_wy_carry = meta
    bsz, seq_t, two_dc = x.shape
    d_c, dt = two_dc // 2, x.dtype
    damped = blk.wy_mode == "damped"
    x_wy_in = complex_rms_norm_torch(x) if damped else x
    k_ri = wy.proj_k(x_wy_in)
    v_r_wy, v_i_wy = complex_head_unit_norm_torch(
        k_ri[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
        k_ri[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
    )
    g_raw = wy.alpha_gate_proj(x_wy_in.to(wy.alpha_gate_proj.weight.dtype)).float()
    if damped:
        g_raw = g_raw * (1.0 / math.sqrt(float(two_dc)))
        th = wy.theta_wy.float()
        th_eff = WAVE112_CUDA_WY_ALPHA_MAX * (th * torch.rsqrt(1.0 + th * th))
    else:
        th_eff = wy.theta_wy.float()
    alpha = (th_eff.view(1, 1, -1) * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
    den_wy = 1.0 + alpha * alpha
    tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).to(dt), ((-2.0 * alpha) / den_wy).to(dt)
    if use_wy_carry:
        seed_r, seed_i, seed_doc = carry["wy_s_re"][l_idx], carry["wy_s_im"][l_idx], carry["wy_doc_end"]
    else:
        eye = torch.eye(wy.d_wy_h, device=x.device, dtype=torch.float32).unsqueeze(0).expand(bsz * wy.h_wy, wy.d_wy_h, wy.d_wy_h)
        seed_r, seed_i = eye, torch.zeros_like(eye)
        seed_doc = torch.full((bsz,), -1, device=x.device, dtype=torch.int32)
    y_re_wy, y_im_wy, se_r, se_i = compact_wy_householder_carry_torch(
        (
            x[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
            x[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
        ),
        (v_r_wy, v_i_wy),
        (tau_re, tau_im),
        doc_ids,
        (seed_r, seed_i, seed_doc),
    )
    if use_wy_carry:
        carry["wy_s_re"][l_idx] = se_r.detach()
        carry["wy_s_im"][l_idx] = se_i.detach()
    return torch.cat((y_re_wy.transpose(1, 2).reshape(bsz, seq_t, d_c), y_im_wy.transpose(1, 2).reshape(bsz, seq_t, d_c)), dim=-1)


def _forward_block_w112_carry(
    blk: Wave112CudaBlock,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux_in: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    carry: dict[str, Any],
    meta: tuple[int, int, int, float, int, bool],
) -> Tensor:
    """Forward one `Wave112CudaBlock` with KV, half-key-shift, and Compact-WY carry (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, window_size, keep_len, resid_scale, q_chunk, use_wy_carry = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, d_h, dt = blk.d_c, blk.n_heads, blk.d_h, x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = complex_rms_norm_torch(x)
    qkv_ri = blk.qkv_proj(h)
    qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
    qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
    q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

    if ve_ri is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
        vg_scale = (1.0 / math.sqrt(float(max(1, int(blk.ve_gate.weight.size(1)))))) if getattr(blk, "gate_mode", "legacy") == "damped" else 1.0
        vg_w = (blk.ve_gate.weight.float() * vg_scale).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        s0, s1 = blk.sa_lambdas[0].to(dt), blk.sa_lambdas[1].to(dt)
        v_re = s0 * v_re + s1 * (ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
        v_im = s0 * v_im + s1 * (ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

    q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
    k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
    v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d

    if window_size == 0:
        next_ku_r, next_ku_i = k_re[:, :, -1:, :].detach(), k_im[:, :, -1:, :].detach()
        if keep_len > 0:
            kr_ext, ki_ext = apply_half_key_shift_torch(
                torch.cat((carry["k_unshift_re"][l_idx], k_re), dim=2),
                torch.cat((carry["k_unshift_im"][l_idx], k_im), dim=2),
                torch.cat((prev_doc_eff, doc_ids), dim=1),
            )
            k_re, k_im = kr_ext[:, :, 1:, :], ki_ext[:, :, 1:, :]
        elif seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)
        carry["k_unshift_re"][l_idx] = next_ku_r
        carry["k_unshift_im"][l_idx] = next_ku_i

    qk_scale = float(d_h) ** 0.25
    q_re, q_im = q_re * qk_scale, q_im * qk_scale
    k_re, k_im = k_re * qk_scale, k_im * qk_scale
    vr = blk.vac_raw.float()
    vac_floor = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    gamma_h = (blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()) if blk.attn_gamma_raw is not None else None

    if keep_len > 0:
        k_re_f = torch.cat((carry["kv_k_re"][l_idx], k_re), dim=2)
        k_im_f = torch.cat((carry["kv_k_im"][l_idx], k_im), dim=2)
        v_re_f = torch.cat((carry["kv_v_re"][l_idx], v_re), dim=2)
        v_im_f = torch.cat((carry["kv_v_im"][l_idx], v_im), dim=2)
        doc_f = torch.cat((carry["kv_docs"][l_idx], doc_ids), dim=1)
        o_re, o_im = kv_cached_quartic_born_attn_torch(
            (q_re, q_im),
            (k_re_f, k_im_f),
            (v_re_f, v_im_f),
            (doc_ids, doc_f, vac_floor, gamma_h),
            (int(window_size), W110_TRITON_BORN_EPS, int(q_chunk)),
        )
        carry["kv_k_re"][l_idx] = k_re_f[:, :, -keep_len:, :].detach()
        carry["kv_k_im"][l_idx] = k_im_f[:, :, -keep_len:, :].detach()
        carry["kv_v_re"][l_idx] = v_re_f[:, :, -keep_len:, :].detach()
        carry["kv_v_im"][l_idx] = v_im_f[:, :, -keep_len:, :].detach()
        carry["kv_docs"][l_idx] = doc_f[:, -keep_len:].detach()
    else:
        o_re, o_im = kv_cached_quartic_born_attn_torch(
            (q_re, q_im),
            (k_re, k_im),
            (v_re, v_im),
            (doc_ids, doc_ids, vac_floor, gamma_h),
            (int(window_size), W110_TRITON_BORN_EPS, int(q_chunk)),
        )

    vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
    ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    xsa_r = blk.xsa_raw.float()
    xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
    o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
    o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

    ag_scale = (1.0 / math.sqrt(float(max(1, int(blk.attn_gate.weight.size(1)))))) if getattr(blk, "gate_mode", "legacy") == "damped" else 1.0
    ag_w = (blk.attn_gate.weight.float() * ag_scale).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)), dim=-1)
    x = x + float(resid_scale) * blk.out_proj(o_ri)

    x = _apply_compact_wy_w112_carry(blk, x, doc_ids, carry, (l_idx, use_wy_carry))
    x = blk._apply_entangler_w112(x, resid_scale)

    h_mlp = complex_rms_norm_torch(x)
    mlp = blk.mlp
    z_ri = packed_complex_linear_torch(h_mlp, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
    y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, dt)
    return x + float(resid_scale) * packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)


@torch.no_grad()
def forward_features_w112_p4_carry(
    model: Wave112CudaQuantumGPT,
    tokens: Tensor,
    carry: dict[str, Any],
    rope_offset: int,
    p4_cfg: Wave112P4CarryConfig,
) -> Tensor:
    """Compute final normalized trunk features `(B, T, 2*d_c)` and mutate `carry` in-place (`5` args <= 8)."""
    cfg = model.cfg
    idx_l = (tokens.unsqueeze(0) if tokens.ndim == 1 else tokens).to(torch.long)
    doc_local = torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
    doc_ids = doc_local + carry["doc_offset"]
    prev_doc_eff = carry["prev_doc_last"] if p4_cfg.use_kv_carry else (doc_ids[:, :1] - 1)

    x0, next_readin_last = _readin_with_carry_torch(model, idx_l, doc_ids, carry, p4_cfg.use_kv_carry)
    dt = x0.dtype
    ves = [model._ve_forward(model.ve_banks[str(i)], idx_l, use_ste=False) for i in range(len(model.ve_banks))]
    d_h = int(cfg.d_c) // int(cfg.n_heads)
    cos_4d, sin_4d = compute_half_rope_f64_torch(d_h, int(idx_l.size(1)), rope_offset, float(cfg.rope_base), (x0.device, dt))
    win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)

    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
    use_su2 = str(cfg.skip_mode) == "su2_cayley" and model.su2_skip_t is not None and model.su2_skip_p is not None

    for idx_l_i in range(n_tot):
        if idx_l_i >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l_i - n_half
            if use_su2:
                assert model.su2_skip_t is not None and model.su2_skip_p is not None
                x = apply_su2_cayley_mirror_skip_torch(x, enc_x, model.su2_skip_t[dec_i], model.su2_skip_p[dec_i], cfg.n_heads)
            else:
                sk = rational_sigmoid_01_torch(model.skip_weights[dec_i]).to(dt)
                x = x + sk * enc_x
        x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[idx_l_i])
        ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
        blk = model.blocks[str(idx_l_i)]
        assert isinstance(blk, Wave112CudaBlock)
        win_l = win_sched[idx_l_i]
        keep_l = resolve_w112_p4_kv_carry_len(win_l, p4_cfg)
        x = _forward_block_w112_carry(
            blk,
            x,
            x0,
            (cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_l),
            carry,
            (idx_l_i, win_l, keep_l, float(cfg.resid_scale), int(p4_cfg.q_chunk), p4_cfg.use_wy_carry),
        )
        if idx_l_i < n_half:
            enc_states.append(x)

    carry["prev_readin_last"] = next_readin_last
    carry["prev_doc_last"] = doc_ids[:, -1:].detach()
    carry["doc_offset"] = doc_ids[:, -1:].detach()
    carry["wy_doc_end"] = doc_ids[:, -1].detach()
    return complex_rms_norm_torch(x)


@torch.no_grad()
def evaluate_official_10m_cuda_p4_carry(
    model: Wave112CudaQuantumGPT,
    precomputed_ro: dict[str, Tensor],
    eval_cfg: CudaEvalConfig,
    p4_cfg: Wave112P4CarryConfig,
) -> dict[str, Any]:
    """Evaluate exact Official `10,485,760` FineWeb Shard-0 tokens with Wave 109 `P4` continuous carry (`4` args <= 8)."""
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    seq_len = int(eval_cfg.seq_len)
    b_streams = max(1, int(eval_cfg.batch_size))
    max_tok = int(eval_cfg.max_eval_tokens)

    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(eval_cfg.val_path)
        total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_tok_avail = min(total_tokens - 1, max_tok)
        n_chunks = n_tok_avail // (b_streams * seq_len)
        stream_len = n_chunks * seq_len
        n_eval_tok = b_streams * stream_len
        tokens_1d = np.asarray(opened[: n_eval_tok + 1], dtype=np.int64)
        carry = init_wave112_p4_carry_state(model, b_streams, p4_cfg)

        t0 = time.perf_counter()
        tot_nll, tot_hits, tot_tok = 0.0, 0, 0
        for ch in range(n_chunks):
            off = ch * seq_len
            xs_np = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_streams)], axis=0)
            ys_np = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_streams)], axis=0)
            xb = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            yb = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            rope_off = resolve_w112_p4_rope_offset(ch, seq_len, int(model.cfg.max_seq_len), p4_cfg)
            h_ri = forward_features_w112_p4_carry(model, xb, carry, rope_off, p4_cfg)
            hf = h_ri.float()
            xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
            loss_ar, ro_h, ctrl_pair = model.readout.forward_loss(
                xc_norm, yb, eval_mode=True, precomputed_ro=precomputed_ro
            )
            n_valid = int(((yb >= 0) & (yb < v_eff)).sum().item())
            tot_nll += float(loss_ar.item()) * float(max(1, n_valid))
            tot_hits += _compute_a2s2_top1_hits_chunked(model, xc_norm, ctrl_pair, yb, ro_h)
            tot_tok += n_valid
            if (ch + 1) % W112_P4_PROGRESS_EVERY_CHUNKS == 0 or (ch + 1) == n_chunks:
                elapsed = max(1.0e-6, time.perf_counter() - t0)
                print(
                    f"  [P4 Carry {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] "
                    f"chunk {ch + 1}/{n_chunks} ({tot_tok / 1e6:.2f}M tok) | "
                    f"running_CE={tot_nll / max(1, tot_tok):.6f} | {tot_tok / elapsed:.0f} tok/s",
                    flush=True,
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_s = max(1.0e-6, time.perf_counter() - t0)

    ce = tot_nll / float(max(1, tot_tok))
    return {
        "eval_mode": str(p4_cfg.eval_mode),
        "rope_offset_mode": str(p4_cfg.rope_offset_mode),
        "batch_streams": int(b_streams),
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
        "training_shards_read": int(len(spy.violations)),
    }
