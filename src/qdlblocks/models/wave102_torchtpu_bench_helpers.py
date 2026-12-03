r"""TorchTPU (`v5e-1`) XLA-Clean Wave 101 Benchmark Model & Helpers (`Wave 102` / `Plan 121`).

When to Use This Building Block:
- Use `Wave102TorchTPUWave101Model`, `Wave102TorchTPUConfig`, and `compute_wave101_analytical_flops_per_token`
  to benchmark or run Wave 101's `8L × d_c = 1024` pure-quantum architecture (`Wave101ColabQuantumGPT`)
  natively on PyTorch `TorchTPU` (`torch.compile(..., backend="tpu")`, `torch.amp.autocast("tpu", bfloat16)`),
  CUDA, or CPU without touching any frozen legacy file or Waves 95–101.
- Bypasses all six CUDA/Triton/XLA bottlenecks identified in the Wave 101 TorchTPU survey while
  maintaining exact parameter-for-parameter (`load_state_dict(..., strict=True)`) and gradient parity:
  1. Portable `_resolve_work_dtype` replaces `.is_cuda` / un-scoped `torch.is_autocast_enabled()` traps
     so `ReadIn`, `VE`, trunk, and `StiefelMuon` stay in `bfloat16` inside `autocast("tpu", bfloat16)`.
  2. `tpu_pure_born_attn` keeps `Q, K, V` matmuls in native `bfloat16` (TPU MXU) while upcasting
     only quartic Born scores (`mag_sq^2 / denom`) to `float32`, then casting normalized weights back
     to `bfloat16` before `weights @ V` (`0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`).
  3. Compact-WY invokes pure-PyTorch recursive `_inv_rec_tril_complex` directly (`0` `custom_op`).
  4. Multi-Fock `p = 4` Vacuum-Homodyne readout uses pure-PyTorch chunked `F.linear` + optional
     `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (`0` `autograd.Function`, `0` `addmm_`,
     `0` `out=` buffers, `100%` `FlopCounterMode` visibility, end-to-end `torch.compile` compatibility).
  5. Zero `torch.bincount` or `.item()` host-device syncs inside `forward_loss`.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_121.md` / Rule 6):
- Clean, flag-free per-experiment module preserving Waves 95–101 and all `33` frozen files untouched.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ..layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    FatInt8PhaseReadIn,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from ..layers.wave96_quantum_blocks import (
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_VAC_RAW_INIT,
    WAVE96_VAC_SCALE,
    WAVE96_XSA_RAW_INIT,
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96Psi0Highway,
    _apply_causal_half_key_shift,
    _complex_bmm_packed,
    _complex_head_unit_norm,
)
from ..layers.wave98_multi_fock_readout import (
    WAVE98_FOCK_WEIGHT_FLOOR,
    WAVE98_HOMODYNE_FLOOR,
    WAVE98_HOMODYNE_RAMP_EPS,
    WAVE98_LO_DETUNE_MAX,
    WAVE98_PADDED_VOCAB_SIZE,
    WAVE98_PARSEVAL_C_STAR,
    WAVE98_POVM_WEIGHT_FLOOR,
    WAVE98_VACUUM_DIM,
    WAVE98_VALID_VOCAB_SIZE,
    Wave98MultiFockConfig,
    Wave98MultiFockReadout,
    Wave98ReadoutMode,
    _algebraic_positive_weights,
)
from ..layers.wave98_quantum_trunk_blocks import Wave98MLPMode, Wave98StiefelKerrComplexMLP
from ..layers.wave99_structured_quantum_blocks import (
    WAVE99_MLP_DENSE_4X_MULT,
    Wave99ReadInMode,
    Wave99UnitaryInt8ReadIn,
)
from ..models.wave96_quantum_speedrun_gpt import (
    WAVE96_SKIP_RAW_INIT,
    WAVE96_V75_VE_BANKS,
    WAVE96_V75_WINDOW_SIZE,
    _inv_rec_tril_complex,
    _v75_window_schedule,
    compute_wave96_doc_ids,
)
from ..models.wave100_wide_quantum_gpt import (
    WAVE100_BASE_WIDTH_REF,
    WAVE100_BIPARTITE_MAT_32,
    WAVE100_DEFAULT_MAX_SEQ_LEN,
    WAVE100_HEAD_DIM_FIXED,
    partition_wave100_parameters,
    resolve_wave100_bipartite_layout,
    resolve_wave100_compact_wy_layers,
)
from ..optim.compiled_batched_polar_express import (
    COMPILED_ADAM_BETA1,
    COMPILED_ADAM_BETA2,
    COMPILED_ADAM_EPS,
    COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS,
    COMPLEX_POLAR_NORM_EPS,
    DEFAULT_POLAR_FROBENIUS_MARGIN,
    _complex_stiefel_retract_batched_eager,
)
from ..optim.wave96_optimizers import Wave96CompiledBatchedStiefelMuon, Wave96OptConfig

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_121.md & TorchTPU v5e-1 Hardware Specs
# ==============================================================================
TPU_V5E1_BF16_PEAK_TFLOPS: float = 197.0
TPU_V5E1_HBM_GB: float = 16.91
TPU_V5E1_HBM_BYTES: int = 16_909_336_064
WAVE102_VALID_VOCAB_SIZE: int = WAVE98_VALID_VOCAB_SIZE
WAVE102_DEFAULT_VOCAB_PAD: int = WAVE98_PADDED_VOCAB_SIZE
WAVE102_POW2_VOCAB_PAD: int = 65_536
WAVE102_DEFAULT_BETA_SPAN: float = 128.0
WAVE102_DEFAULT_READOUT_CHUNK: int = 1024
WAVE102_DEFAULT_SEQ_LEN: int = 1024
WAVE102_DEFAULT_MICRO_BATCH: int = 4
WAVE102_VE_PHASES_128: int = 128


@dataclass(frozen=True)
class Wave102TorchTPUConfig:
    """Configuration for `Wave102TorchTPUWave101Model` matching Wave 101 (`Plan 121`)."""

    complex_dim: int = 1024
    num_layers: int = 8
    num_heads: int = 1024 // WAVE100_HEAD_DIM_FIXED
    ve_num_phases: int = WAVE102_VE_PHASES_128
    bipartite_mat_dim: int = WAVE100_BIPARTITE_MAT_32
    beta_span: float = WAVE102_DEFAULT_BETA_SPAN
    num_ve_banks: int = WAVE96_V75_VE_BANKS
    window_size: int = WAVE96_V75_WINDOW_SIZE
    max_seq_len: int = WAVE100_DEFAULT_MAX_SEQ_LEN
    vocab_size: int = WAVE102_DEFAULT_VOCAB_PAD
    valid_vocab_size: int = WAVE102_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    readout_chunk_tokens: int = WAVE102_DEFAULT_READOUT_CHUNK
    attn_q_chunk_size: int = 0
    bfloat16_weights: bool = True
    checkpoint_readout: bool = True
    checkpoint_blocks: bool = False
    eps: float = FAT_QUANTUM_NORM_EPS


def _is_bf16_autocast_active(device: torch.device) -> bool:
    """Safely detect `bfloat16` autocast for `tpu`, `cuda`, or `cpu` without `.is_cuda` traps."""
    dev_type = device.type
    try:
        if not torch.is_autocast_enabled(dev_type):
            return False
        return torch.get_autocast_dtype(dev_type) == torch.bfloat16
    except RuntimeError:
        return False


def _resolve_work_dtype(ref_tensor: Tensor, device: torch.device) -> torch.dtype:
    """Resolve portable working dtype (`bfloat16` when weights/inputs or autocast are BF16)."""
    if ref_tensor.dtype == torch.float64:
        return torch.float64
    if ref_tensor.dtype == torch.bfloat16 or _is_bf16_autocast_active(device):
        return torch.bfloat16
    return ref_tensor.dtype


def _portable_fat_readin_forward(
    fat_readin: FatInt8PhaseReadIn,
    idx: Tensor,
    doc_ids: Tensor | None,
) -> Tensor:
    """Run `FatInt8PhaseReadIn` with device-agnostic BF16 autocast detection (`0` `.is_cuda`)."""
    out_dt = _resolve_work_dtype(fat_readin.lift_proj.weight_re, idx.device)
    phi_ste = fat_readin.phase_table(idx)
    c_ph = torch.cos(phi_ste) * fat_readin.phase_scale
    s_ph = torch.sin(phi_ste) * fat_readin.phase_scale
    cs = torch.cat((c_ph, s_ph), dim=-1).to(dtype=out_dt)
    x_ri = fat_readin.lift_proj(cs)
    if idx.size(1) > 1:
        gate_in = x_ri[:, 1:, : fat_readin.smear_ch]
        g_raw = fat_readin.smear_gate(gate_in.to(fat_readin.smear_gate.weight.dtype)).float()
        g_rat = fat_readin.smear_lambda.float() * rational_sigmoid_01(g_raw)
        if doc_ids is not None:
            same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
            g_rat = g_rat * same_doc
        else:
            not_bos = (idx[:, 1:] != fat_readin.bos_token_id).unsqueeze(-1).float()
            g_rat = g_rat * not_bos
        g_cast = g_rat.to(dtype=x_ri.dtype)
        x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_cast * x_ri[:, :-1]), dim=1)
    return complex_rms_norm(x_ri)


def _portable_ve_bank_forward(bank: Wave96Int8PhaseVEBank, idx: Tensor) -> Tensor:
    """Run `Wave96Int8PhaseVEBank` with device-agnostic BF16 autocast detection (`0` `.is_cuda`)."""
    out_dt = _resolve_work_dtype(bank.lift_proj.weight_re, idx.device)
    phi = bank.phase_table(idx)
    cs = torch.cat((torch.cos(phi) * bank.phase_scale, torch.sin(phi) * bank.phase_scale), dim=-1).to(dtype=out_dt)
    return bank.lift_proj(cs)


def tpu_pure_born_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    vac_floor: Tensor | None = None,
    attn_params: tuple[int, int, float] = (0, 0, FAT_QUANTUM_NORM_EPS),
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch MXU-BF16 causal/windowed `p=2` Born attention (`<= 8` args, `0` forbidden ops).

    Keeps `Q @ K^T` and `W @ V` GEMMs in `q_re.dtype` (`bfloat16` on TPU/CUDA MXU), upcasting only
    `(mag_sq, u = mag_sq^2, denom, weights = u / denom)` to `float32` so quartic scores never
    overflow BF16 while PV contractions execute on BF16 Tensor/MXU units.
    """
    window_size, q_chunk_size, eps = attn_params
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    _, h_num, seq_q, _ = q_re.shape
    seq_k = k_re.size(2)

    work_dt = q_re.dtype
    acc_dt = torch.float64 if work_dt == torch.float64 else torch.float32
    kr_t = k_re.transpose(-1, -2)
    ki_t = k_im.transpose(-1, -2)

    if vac_floor is not None:
        vf = vac_floor.to(dtype=acc_dt)
        vac_term = vf.view(1, h_num, 1, 1) if vf.numel() == h_num else vf.view(1, 1, 1, 1)
    else:
        vac_term = torch.full((1, 1, 1, 1), float(eps), device=q_re.device, dtype=acc_dt)

    q_chunk = seq_q if q_chunk_size <= 0 else max(1, min(seq_q, int(q_chunk_size)))
    q_all = torch.arange(seq_q, device=q_re.device, dtype=torch.long)
    k_all = torch.arange(seq_k, device=q_re.device, dtype=torch.long)
    k_row = k_all.view(1, 1, 1, -1)
    eps_t = torch.tensor(float(eps), device=q_re.device, dtype=acc_dt)
    out_re_chunks: list[Tensor] = []
    out_im_chunks: list[Tensor] = []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        qr_c = q_re[:, :, q0:q1, :]
        qi_c = q_im[:, :, q0:q1, :]
        c_re = (torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)).to(dtype=acc_dt)
        c_im = (torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)).to(dtype=acc_dt)
        mag_sq = c_re * c_re + c_im * c_im

        q_idx = q_all[q0:q1]
        q_col = q_idx.view(1, 1, -1, 1)
        valid = k_row <= q_col
        if window_size > 0:
            valid = valid & ((q_col - k_row) < int(window_size))
        if doc_ids is not None:
            doc_q = doc_ids[:, q_idx].unsqueeze(1).unsqueeze(-1)
            doc_k = doc_ids[:, k_all].unsqueeze(1).unsqueeze(2)
            valid = valid & (doc_q == doc_k)

        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, eps_t)
        w_norm = (u / denom).to(dtype=work_dt)
        out_re_chunks.append(torch.matmul(w_norm, v_re))
        out_im_chunks.append(torch.matmul(w_norm, v_im))

    if len(out_re_chunks) == 1:
        return out_re_chunks[0], out_im_chunks[0]
    return torch.cat(out_re_chunks, dim=2), torch.cat(out_im_chunks, dim=2)


def _run_compact_wy_xla(
    wy_mod: Wave96ChunkwiseCompactWYHouseholder,
    x_ri: Tensor,
    doc_ids: Tensor,
) -> Tensor:
    """XLA-safe chunkwise Compact-WY Householder using pure-PyTorch `_inv_rec_tril_complex` (`0` `custom_op`)."""
    bsz, seq_t, _ = x_ri.shape
    if seq_t == 0:
        return x_ri
    work_dt = x_ri.dtype
    acc_dt = torch.float64 if work_dt == torch.float64 else torch.float32
    h_h, d_h, c_sz = wy_mod.num_heads, wy_mod.head_dim, wy_mod.chunk_size
    n_bh = bsz * h_h

    xr_in, xi_in = x_ri.chunk(2, dim=-1)
    psi_re = xr_in.view(bsz, seq_t, h_h, d_h).transpose(1, 2)
    psi_im = xi_in.view(bsz, seq_t, h_h, d_h).transpose(1, 2)
    v_re, v_im, tau_re, tau_im = wy_mod._compute_reflectors_and_tau(x_ri, work_dt)

    rem = seq_t % c_sz
    pad_len = (c_sz - rem) if rem != 0 else 0
    if pad_len > 0:
        psi_re = F.pad(psi_re, (0, 0, 0, pad_len))
        psi_im = F.pad(psi_im, (0, 0, 0, pad_len))
        v_re = F.pad(v_re, (0, 0, 0, pad_len))
        v_im = F.pad(v_im, (0, 0, 0, pad_len))
        tau_re = F.pad(tau_re, (0, pad_len))
        tau_im = F.pad(tau_im, (0, pad_len))
        doc_pad = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
    else:
        doc_pad = doc_ids

    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_r = psi_re.reshape(n_bh, n_blk, c_sz, d_h)
    p_i = psi_im.reshape(n_bh, n_blk, c_sz, d_h)
    v_r = v_re.reshape(n_bh, n_blk, c_sz, d_h)
    v_i = v_im.reshape(n_bh, n_blk, c_sz, d_h)
    tr_c = tau_re.reshape(n_bh, n_blk, c_sz).to(acc_dt)
    ti_c = tau_im.reshape(n_bh, n_blk, c_sz).to(acc_dt)
    doc_c = doc_pad.unsqueeze(1).expand(bsz, h_h, t_pad).reshape(n_bh, n_blk, c_sz)

    gram_re = (torch.matmul(v_r, v_r.transpose(-1, -2)) + torch.matmul(v_i, v_i.transpose(-1, -2))).to(acc_dt)
    gram_im = (torch.matmul(v_r, v_i.transpose(-1, -2)) - torch.matmul(v_i, v_r.transpose(-1, -2))).to(acc_dt)
    same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
    tril_strict = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=-1)
    tril_diag = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)
    triu_diag = torch.triu(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)

    l_mask = same_doc & tril_strict.unsqueeze(0).unsqueeze(0)
    l_re = torch.where(l_mask, gram_re, gram_re.new_zeros(()))
    l_im = torch.where(l_mask, gram_im, gram_im.new_zeros(()))
    m_re = (tr_c.unsqueeze(-1) * l_re - ti_c.unsqueeze(-1) * l_im).reshape(n_bh * n_blk, c_sz, c_sz)
    m_im = (tr_c.unsqueeze(-1) * l_im + ti_c.unsqueeze(-1) * l_re).reshape(n_bh * n_blk, c_sz, c_sz)

    inv_re, inv_im = _inv_rec_tril_complex(m_re, m_im, c_sz)
    inv_re = inv_re.view(n_bh, n_blk, c_sz, c_sz)
    inv_im = inv_im.view(n_bh, n_blk, c_sz, c_sz)

    t_mask = same_doc & tril_diag.unsqueeze(0).unsqueeze(0)
    t_re = torch.where(t_mask, inv_re * tr_c.unsqueeze(-2) - inv_im * ti_c.unsqueeze(-2), inv_re.new_zeros(())).to(work_dt)
    t_im = torch.where(t_mask, inv_re * ti_c.unsqueeze(-2) + inv_im * tr_c.unsqueeze(-2), inv_im.new_zeros(())).to(work_dt)

    eye_d = torch.eye(d_h, device=psi_re.device, dtype=work_dt).view(1, 1, d_h, d_h).expand(n_bh, n_blk, -1, -1)
    end_m = (doc_c == doc_c[:, :, -1:]).to(work_dt).unsqueeze(-1)
    ve_r = (v_r * end_m).reshape(n_bh * n_blk, c_sz, d_h)
    ve_i = (v_i * end_m).reshape(n_bh * n_blk, c_sz, d_h)
    tc_r_f, tc_i_f = t_re.reshape(n_bh * n_blk, c_sz, c_sz), t_im.reshape(n_bh * n_blk, c_sz, c_sz)
    tvh_r, tvh_i = _complex_bmm_packed(tc_r_f, tc_i_f, ve_r, -ve_i)
    q_r_upd, q_i_upd = _complex_bmm_packed(ve_r.transpose(-1, -2), ve_i.transpose(-1, -2), tvh_r, tvh_i)
    q_r = eye_d + q_r_upd.view(n_bh, n_blk, d_h, d_h)
    q_i = q_i_upd.view(n_bh, n_blk, d_h, d_h)

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    single = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1)
    sr_scan, si_scan, sd_scan, sg_scan = q_r, q_i, s_doc, single
    stride = 1
    while stride < n_blk:
        n_pair = n_blk - stride
        link = sg_scan[:, stride:] & (e_doc[:, :-stride] == sd_scan[:, stride:])
        pr_r, pr_i = _complex_bmm_packed(
            sr_scan[:, stride:].reshape(n_bh * n_pair, d_h, d_h),
            si_scan[:, stride:].reshape(n_bh * n_pair, d_h, d_h),
            sr_scan[:, :-stride].reshape(n_bh * n_pair, d_h, d_h),
            si_scan[:, :-stride].reshape(n_bh * n_pair, d_h, d_h),
        )
        link_4d = link.unsqueeze(-1).unsqueeze(-1)
        sr_scan = torch.cat((sr_scan[:, :stride], torch.where(link_4d, pr_r.view(n_bh, n_pair, d_h, d_h), sr_scan[:, stride:])), dim=1)
        si_scan = torch.cat((si_scan[:, :stride], torch.where(link_4d, pr_i.view(n_bh, n_pair, d_h, d_h), si_scan[:, stride:])), dim=1)
        sd_scan = torch.cat((sd_scan[:, :stride], sd_scan[:, :-stride]), dim=1)
        sg_scan = torch.cat((sg_scan[:, :stride], sg_scan[:, :-stride] & link), dim=1)
        stride *= 2

    seed_r = eye_d[:, :1]
    seed_i = torch.zeros_like(seed_r)
    doc_prev0 = doc_c[:, 0, 0] - 1
    if n_blk > 1:
        s_in_r = torch.cat((seed_r[:, :1], sr_scan[:, :-1]), dim=1).reshape(n_bh * n_blk, d_h, d_h)
        s_in_i = torch.cat((seed_i[:, :1], si_scan[:, :-1]), dim=1).reshape(n_bh * n_blk, d_h, d_h)
        prev_end = torch.cat((doc_prev0.unsqueeze(1), e_doc[:, :-1]), dim=1)
    else:
        s_in_r = seed_r[:, :1].reshape(n_bh * n_blk, d_h, d_h)
        s_in_i = seed_i[:, :1].reshape(n_bh * n_blk, d_h, d_h)
        prev_end = doc_prev0.unsqueeze(1)

    p_rf, p_if = p_r.reshape(n_bh * n_blk, c_sz, d_h), p_i.reshape(n_bh * n_blk, c_sz, d_h)
    v_rf, v_if = v_r.reshape(n_bh * n_blk, c_sz, d_h), v_i.reshape(n_bh * n_blk, c_sz, d_h)
    dc_f = doc_c.reshape(n_bh * n_blk, c_sz)
    carry_m = ((dc_f == prev_end.reshape(n_bh * n_blk, 1)) & (dc_f == s_doc.reshape(n_bh * n_blk, 1))).unsqueeze(-1)
    car_r, car_i = _complex_bmm_packed(p_rf, p_if, s_in_r.transpose(-1, -2), s_in_i.transpose(-1, -2))
    p_eff_r, p_eff_i = torch.where(carry_m, car_r, p_rf), torch.where(carry_m, car_i, p_if)

    a_r, a_i = _complex_bmm_packed(v_rf, -v_if, p_eff_r.transpose(-1, -2), p_eff_i.transpose(-1, -2))
    sd_f = same_doc.reshape(n_bh * n_blk, c_sz, c_sz)
    a_r, a_i = torch.where(sd_f, a_r, a_r.new_zeros(())), torch.where(sd_f, a_i, a_i.new_zeros(()))
    w_r_raw, w_i_raw = _complex_bmm_packed(tc_r_f, tc_i_f, a_r, a_i)
    w_r = torch.where(triu_diag.unsqueeze(0), w_r_raw, a_r.new_zeros(()))
    w_i = torch.where(triu_diag.unsqueeze(0), w_i_raw, a_i.new_zeros(()))
    upd_r, upd_i = _complex_bmm_packed(w_r.transpose(-1, -2), w_i.transpose(-1, -2), v_rf, v_if)

    y_re = (p_eff_r + upd_r).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
    y_im = (p_eff_i + upd_i).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
    out_re = y_re.transpose(1, 2).reshape(bsz, seq_t, wy_mod.complex_dim)
    out_im = y_im.transpose(1, 2).reshape(bsz, seq_t, wy_mod.complex_dim)
    return torch.cat((out_re, out_im), dim=-1).to(dtype=work_dt)


def _multi_fock_chunk_loss_core(
    xc: Tensor,
    w_eff: Tensor,
    w_pos: Tensor,
    row_ctrl_c: Tensor,
    yc: Tensor,
    inv_denom: Tensor,
    col_valid: Tensor,
    meta: tuple[int, float, float],
) -> Tensor:
    """Pure-PyTorch XLA-compilable Multi-Fock chunk CE loss (`<= 8` args, `0` forbidden ops)."""
    valid_vocab, ramp_eps, born_floor = meta
    acc_dt = torch.float64 if xc.dtype == torch.float64 else torch.float32
    r_val = F.linear(xc, w_eff).to(acc_dt)
    ctrl_f = row_ctrl_c.to(acc_dt)
    s_f = ctrl_f[:, 0:1]
    d_f = ctrl_f[:, 1:2]
    p0, p1, p2 = ctrl_f[:, 2:3], ctrl_f[:, 3:4], ctrl_f[:, 4:5]

    z_val = s_f * r_val - d_f
    u = 1.0 + 0.125 * z_val
    rad = torch.sqrt(u.square() + float(ramp_eps))
    up = 0.5 * (u + rad)
    u2 = up.square()
    u4 = u2.square()
    u8 = u4.square()
    phi = p0 * u2 + p1 * u4 + p2 * u8

    wp = torch.where(col_valid, w_pos.to(acc_dt), w_pos.new_zeros((), dtype=acc_dt))
    intens = torch.where(col_valid.unsqueeze(0), wp.unsqueeze(0) * phi + float(born_floor), phi.new_zeros(()))
    z_t = intens.sum(dim=-1, keepdim=True)

    valid_row = (yc >= 0) & (yc < int(valid_vocab))
    eff_scale = valid_row.to(acc_dt) * inv_denom.to(acc_dt)
    yc_safe = torch.where(valid_row, yc, yc.new_zeros(()))
    i_y = intens.gather(1, yc_safe.unsqueeze(1))
    return ((torch.log(z_t) - torch.log(i_y)).squeeze(1) * eff_scale).sum()


def _portable_prepare_readout_inputs(
    readout: Wave98MultiFockReadout,
    h_3d: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Prepare `(xc_norm, w_eff, w_pos, row_ctrl)` with device-agnostic BF16 support (`0` `.is_cuda`)."""
    acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
    work_dt = _resolve_work_dtype(h_3d, h_3d.device)
    h_f = h_3d.to(acc_dt)
    xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)).to(dtype=work_dt)

    w_f = readout.w_vocab.to(acc_dt)
    w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
    w_eff = (w_f * w_inv * readout.valid_vocab_mask.to(acc_dt).unsqueeze(-1)).to(dtype=work_dt)

    w_pos = _algebraic_positive_weights(readout.povm_theta.to(acc_dt), WAVE98_POVM_WEIGHT_FLOOR) * readout.valid_vocab_mask.to(acc_dt)
    b_raw = readout.beta_raw.to(acc_dt)
    b_pos = b_raw * torch.rsqrt(1.0 + b_raw.square())
    beta_eff = torch.where(
        b_raw >= 0.0,
        readout.beta_0 + readout.beta_span * b_pos,
        readout.beta_0 * (1.0 + 0.875 * b_pos),
    )

    xc_proj = xc_norm if xc_norm.dtype == readout.vac_proj.weight.dtype else xc_norm.to(readout.vac_proj.weight.dtype)
    vac_amp = readout.vac_proj(xc_proj).to(acc_dt)
    cos_vac = torch.rsqrt(1.0 + vac_amp.square().sum(dim=-1))
    row_scale = beta_eff * cos_vac

    lo_raw = readout.lo_proj(xc_proj).to(acc_dt).squeeze(-1) + readout.lo_bias.to(acc_dt)
    row_detune = WAVE98_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))

    if readout.fock_proj is not None and readout.fock_bias is not None:
        f_raw = readout.fock_proj(xc_proj).to(acc_dt) + readout.fock_bias.to(acc_dt)
        f_w = _algebraic_positive_weights(f_raw, WAVE98_FOCK_WEIGHT_FLOOR)
        row_pi = f_w / f_w.sum(dim=-1, keepdim=True)
    else:
        row_pi = torch.zeros((*h_3d.shape[:-1], 3), device=h_3d.device, dtype=acc_dt)
        row_pi[..., 2] = 1.0
    row_ctrl = torch.cat((row_scale.unsqueeze(-1), row_detune.unsqueeze(-1), row_pi), dim=-1)
    return xc_norm, w_eff, w_pos, row_ctrl


def _portable_multi_fock_readout_loss(
    readout: Wave98MultiFockReadout,
    h_3d: Tensor,
    targets: Tensor,
    checkpoint_chunks: bool = True,
) -> Tensor:
    """Compute XLA-compilable chunked Multi-Fock CE loss (`0` `autograd.Function`, `0` `addmm_`)."""
    xc_norm, w_eff, w_pos, row_ctrl = _portable_prepare_readout_inputs(readout, h_3d)
    acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
    x_flat = xc_norm.reshape(-1, readout.real_dim)
    ctrl_flat = row_ctrl.reshape(-1, 5)
    y_flat = targets.reshape(-1).long()
    n_tok = x_flat.size(0)
    chunk_sz = max(1, min(int(readout.chunk_tokens), n_tok))

    valid_mask = (y_flat >= 0) & (y_flat < int(readout.valid_vocab_size))
    denom_t = valid_mask.to(acc_dt).sum()
    inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))
    col_valid = torch.arange(readout.vocab_size, device=h_3d.device) < int(readout.valid_vocab_size)
    meta = (int(readout.valid_vocab_size), float(readout.ramp_eps), float(readout.born_floor))

    total_loss = torch.zeros((), device=h_3d.device, dtype=acc_dt)
    for start in range(0, n_tok, chunk_sz):
        end = min(start + chunk_sz, n_tok)
        xc = x_flat[start:end]
        cc = ctrl_flat[start:end]
        yc = y_flat[start:end]
        if checkpoint_chunks and torch.is_grad_enabled() and any(
            t.requires_grad for t in (xc, w_eff, w_pos, cc)
        ):
            c_loss = torch_checkpoint(
                _multi_fock_chunk_loss_core,
                xc,
                w_eff,
                w_pos,
                cc,
                yc,
                inv_denom,
                col_valid,
                meta,
                use_reentrant=False,
            )
        else:
            c_loss = _multi_fock_chunk_loss_core(xc, w_eff, w_pos, cc, yc, inv_denom, col_valid, meta)
        total_loss = total_loss + c_loss
    return total_loss


class Wave102TorchTPUBlock(nn.Module):
    """XLA-clean Wave 101 quantum block preserving exact `Wave100QuantumBlock` state_dict & math."""

    def __init__(self, cfg: Wave102TorchTPUConfig, layer_idx: int, window_size: int, use_compact_wy: bool) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(window_size)
        self.attn_q_chunk_size = int(cfg.attn_q_chunk_size)
        self.eps = float(cfg.eps)
        self.qk_scale = float(self.head_dim) ** 0.25
        bf16_w = bool(cfg.bfloat16_weights)

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.sa_lambdas = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=bf16_w)
        self.out_proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=bf16_w)
        self.gate_ch = min(16, self.real_dim)
        self.attn_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        self.ve_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
            self.ve_gate.weight.zero_()
        if bf16_w:
            self.attn_gate.to(dtype=torch.bfloat16)
            self.ve_gate.to(dtype=torch.bfloat16)
        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_XSA_RAW_INIT, dtype=torch.float32))

        if use_compact_wy:
            self.compact_wy: Wave96ChunkwiseCompactWYHouseholder | None = Wave96ChunkwiseCompactWYHouseholder(
                d_c=self.complex_dim,
                head_dim=min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim),
                bfloat16_weights=bf16_w,
            )
        else:
            self.compact_wy = None

        mat_dim, num_mat_heads = resolve_wave100_bipartite_layout(self.complex_dim, cfg.bipartite_mat_dim)
        self.entangler = Wave96BipartiteMatrixEntangler(
            Wave96BipartiteConfig(
                d_c=self.complex_dim,
                mat_dim=mat_dim,
                num_mat_heads=num_mat_heads,
                use_mcweeny=False,
                bfloat16_weights=bf16_w,
                eps=self.eps,
            )
        )
        self.mlp = Wave98StiefelKerrComplexMLP(
            self.complex_dim,
            mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
            mlp_expansion=WAVE99_MLP_DENSE_4X_MULT,
            eps=self.eps,
            bfloat16_weights=bf16_w,
        )

    def _effective_vac_floor(self) -> Tensor:
        vr = self.vac_raw.float()
        return self.eps + WAVE96_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor | None = None,
        ve_ri: Tensor | None = None,
    ) -> Tensor:
        """Execute one TorchTPU-clean Wave 101 block (`0` forbidden ops, `0` `custom_op`, `0` `.is_cuda`)."""
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg = (
                2.0
                * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())
            ).unsqueeze(-1).to(v_re.dtype)
            s0, s1 = self.sa_lambdas[0].to(v_re.dtype), self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re * vg)
            v_im = s0 * v_im + s1 * (ve_im * vg)

        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        if self.window_size == 0 and seq_t > 1:
            k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, doc_ids)

        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale
        o_re, o_im = tpu_pure_born_attn(
            (q_re, q_im),
            (k_re, k_im),
            (v_re, v_im),
            doc_ids=doc_ids,
            vac_floor=self._effective_vac_floor(),
            attn_params=(self.window_size, self.attn_q_chunk_size, self.eps),
        )

        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

        ag = (
            2.0
            * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())
        ).unsqueeze(-1).to(x_ri.dtype)
        o_re_f = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        o_im_f = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        x = x + self.out_proj(torch.cat((o_re_f, o_im_f), dim=-1))

        if self.compact_wy is not None:
            wy_docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_t), device=x.device, dtype=torch.int64)
            x = _run_compact_wy_xla(self.compact_wy, x, wy_docs)
        x = self.entangler(x)
        return x + self.mlp(x)


class Wave102TorchTPUWave101Model(nn.Module):
    """Flag-free TorchTPU-compatible Wave 101 `8L x d_c = 1024` pure-quantum LM (`Rule 6`)."""

    def __init__(self, cfg: Wave102TorchTPUConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.window_schedule = _v75_window_schedule(cfg.num_layers, cfg.window_size, "hybrid_3_1")
        self.compact_wy_layers = resolve_wave100_compact_wy_layers(cfg.num_layers)

        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=cfg.complex_dim,
            mode=Wave99ReadInMode.LIFTED_512_STIEFEL,
            vocab_size=cfg.vocab_size,
            valid_vocab_size=cfg.valid_vocab_size,
            bfloat16_weights=cfg.bfloat16_weights,
        )
        eff_ve_ph = min(int(cfg.ve_num_phases), int(cfg.complex_dim))
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    cfg.complex_dim,
                    num_phases=eff_ve_ph,
                    vocab_size=cfg.vocab_size,
                    bfloat16_weights=cfg.bfloat16_weights,
                )
                for _ in range(cfg.num_ve_banks)
            ]
        )
        head_dim = int(cfg.complex_dim) // int(cfg.num_heads)
        self.rope = Wave96ComplexRoPE(head_dim, max_seq_len=cfg.max_seq_len, base=FAT_QUANTUM_ROPE_BASE)
        self.psi0_highway = Wave96Psi0Highway(cfg.complex_dim, cfg.num_layers, eps=cfg.eps)
        self.skip_weights = nn.Parameter(torch.full((cfg.num_layers // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32))

        wy_set = set(self.compact_wy_layers)
        self.blocks = nn.ModuleList(
            [
                Wave102TorchTPUBlock(
                    cfg=cfg,
                    layer_idx=idx_l,
                    window_size=self.window_schedule[idx_l],
                    use_compact_wy=(idx_l in wy_set),
                )
                for idx_l in range(cfg.num_layers)
            ]
        )
        self.readout = Wave98MultiFockReadout(
            Wave98MultiFockConfig(
                d_c=cfg.complex_dim,
                mode=Wave98ReadoutMode.SINGLE_FOCK_P4,
                vocab_size=cfg.vocab_size,
                valid_vocab_size=cfg.valid_vocab_size,
                vacuum_dim=WAVE98_VACUUM_DIM,
                chunk_tokens=cfg.readout_chunk_tokens,
                bfloat16_weights=cfg.bfloat16_weights,
            )
        )
        self.readout.beta_span = float(cfg.beta_span)

    def _ve_for_layer(self, idx_l: int, n_tot: int, ves: list[Tensor]) -> Tensor | None:
        n_ve = len(ves)
        if n_ve == 0:
            return None
        if idx_l < n_ve:
            return ves[idx_l]
        rev = n_tot - 1 - idx_l
        return ves[rev] if rev < n_ve else None

    def forward_features(self, idx: Tensor) -> Tensor:
        """Compute final normalized complex trunk features `(B, T, 2*d_c)` (`0` graph breaks)."""
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        assert self.read_in.fat_readin is not None
        x_0 = _portable_fat_readin_forward(self.read_in.fat_readin, idx, doc_ids)
        ves = [_portable_ve_bank_forward(bank, idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        x = x_0
        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.psi0_highway(x, x_0, idx_l)
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            if self.cfg.checkpoint_blocks and torch.is_grad_enabled() and x.requires_grad:
                x = torch_checkpoint(blk, x, x_0, cos_4d, sin_4d, doc_ids, ve_l, use_reentrant=False)
            else:
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, ve_ri=ve_l)
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Compute end-to-end XLA-compilable Multi-Fock Born CE scalar loss (`0` `.item()` syncs)."""
        h = self.forward_features(idx)
        return _portable_multi_fock_readout_loss(
            self.readout,
            h,
            targets,
            checkpoint_chunks=bool(self.cfg.checkpoint_readout),
        )

    @torch.no_grad()
    def count_parameter_breakdown(self) -> dict[str, int]:
        """Return parameter breakdown matching `Wave100WideQuantumGPT.count_parameter_breakdown`."""
        total = sum(p.numel() for p in self.parameters())
        trunk = sum(p.numel() for p in self.blocks.parameters())
        ve_params = sum(p.numel() for p in self.ve_banks.parameters())
        readin = sum(p.numel() for p in self.read_in.parameters())
        readout = sum(p.numel() for p in self.readout.parameters())
        return {
            "total_params": int(total),
            "trunk_params": int(trunk),
            "ve_params": int(ve_params),
            "readin_params": int(readin),
            "readout_params": int(readout),
        }

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Losslessly export `int8` phase codes for `read_in` and all `ve_banks`."""
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        """Losslessly reload `int8` phase codes (`INT8_DELTA == 0.0`)."""
        self.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])


def _polar_express_real_portable(g_stack: Tensor) -> Tensor:
    """Device-agnostic 5-step Remez PolarExpress in `bfloat16` on `cuda`/`tpu` (`float32` on CPU)."""
    work_dt = torch.bfloat16 if g_stack.device.type in ("cuda", "tpu") else torch.float32
    x = g_stack.to(dtype=work_dt)
    norms = torch.sqrt(x.float().square().sum(dim=(-2, -1), keepdim=True)) * DEFAULT_POLAR_FROBENIUS_MARGIN + COMPLEX_POLAR_NORM_EPS
    x = (x.float() / norms).to(dtype=work_dt)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    for a, b, c in COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS:
        gram = torch.bmm(x, x.transpose(-2, -1))
        poly = b * gram + c * torch.bmm(gram, gram)
        x = a * x + torch.bmm(poly, x)
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(dtype=g_stack.dtype)


def _polar_express_complex_portable(g_re: Tensor, g_im: Tensor) -> tuple[Tensor, Tensor]:
    """Device-agnostic 5-step Joint-Complex PolarExpress in `bfloat16` on `cuda`/`tpu`."""
    work_dt = torch.bfloat16 if g_re.device.type in ("cuda", "tpu") else torch.float32
    frob_c = torch.sqrt(
        g_re.float().square().sum(dim=(-2, -1), keepdim=True)
        + g_im.float().square().sum(dim=(-2, -1), keepdim=True)
    )
    denom = DEFAULT_POLAR_FROBENIUS_MARGIN * frob_c + COMPLEX_POLAR_NORM_EPS
    xr = (g_re.float() / denom).to(dtype=work_dt)
    xi = (g_im.float() / denom).to(dtype=work_dt)

    transposed = xr.size(-2) > xr.size(-1)
    if transposed:
        xr = xr.transpose(-2, -1).contiguous()
        xi = (-xi.transpose(-2, -1)).contiguous()

    for a, b, c in COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS:
        xr_t, xi_t = xr.transpose(-2, -1), xi.transpose(-2, -1)
        a_re = torch.bmm(xr, xr_t) + torch.bmm(xi, xi_t)
        a_im = torch.bmm(xi, xr_t) - torch.bmm(xr, xi_t)
        a2_re = torch.bmm(a_re, a_re) - torch.bmm(a_im, a_im)
        a2_im = torch.bmm(a_re, a_im) + torch.bmm(a_im, a_re)
        p_re = b * a_re + c * a2_re
        p_im = b * a_im + c * a2_im
        nx_re = a * xr + torch.bmm(p_re, xr) - torch.bmm(p_im, xi)
        nx_im = a * xi + torch.bmm(p_re, xi) + torch.bmm(p_im, xr)
        xr, xi = nx_re, nx_im

    if transposed:
        xr = xr.transpose(-2, -1)
        xi = -xi.transpose(-2, -1)
    return xr.to(dtype=g_re.dtype), xi.to(dtype=g_im.dtype)


class Wave102TorchTPUStiefelMuon(Wave96CompiledBatchedStiefelMuon):
    """Portable `Wave96CompiledBatchedStiefelMuon` compiling PolarExpress on `tpu` or `cuda` in `bfloat16`."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float,
        use_compile: bool = True,
        compile_backend: str = "tpu",
    ) -> None:
        super().__init__(params, lr=lr, use_compile=use_compile)
        self.compile_backend = str(compile_backend)
        self._compiled_real_fn: Any = None
        self._compiled_complex_fn: Any = None
        self._compiled_retract_fn: Any = None

    def _run_real_polar(self, g_stack: Tensor, use_compile: bool) -> Tensor:
        can_compile = use_compile and g_stack.device.type in ("cuda", "tpu") and torch._C._len_torch_dispatch_stack() == 0
        if can_compile and self.compile_backend != "eager":
            if self._compiled_real_fn is None:
                self._compiled_real_fn = torch.compile(
                    _polar_express_real_portable, backend=self.compile_backend, dynamic=False
                )
            return self._compiled_real_fn(g_stack)
        return _polar_express_real_portable(g_stack)

    def _run_complex_polar(self, g_re: Tensor, g_im: Tensor, use_compile: bool) -> tuple[Tensor, Tensor]:
        can_compile = use_compile and g_re.device.type in ("cuda", "tpu") and torch._C._len_torch_dispatch_stack() == 0
        if can_compile and self.compile_backend != "eager":
            if self._compiled_complex_fn is None:
                self._compiled_complex_fn = torch.compile(
                    _polar_express_complex_portable, backend=self.compile_backend, dynamic=False
                )
            return self._compiled_complex_fn(g_re, g_im)
        return _polar_express_complex_portable(g_re, g_im)

    def _run_complex_retract(self, w_re: Tensor, w_im: Tensor, alpha: float, use_compile: bool) -> tuple[Tensor, Tensor]:
        can_compile = use_compile and w_re.device.type in ("cuda", "tpu") and torch._C._len_torch_dispatch_stack() == 0
        if can_compile and self.compile_backend != "eager":
            if self._compiled_retract_fn is None:
                self._compiled_retract_fn = torch.compile(
                    _complex_stiefel_retract_batched_eager, backend=self.compile_backend, dynamic=False
                )
            return self._compiled_retract_fn(w_re, w_im, alpha)
        return _complex_stiefel_retract_batched_eager(w_re, w_im, alpha)

    def _step_real_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        mom = self._eff_momentum(group)
        use_compile = bool(group.get("use_compile", True))
        aspect_scale = bool(group.get("aspect_scale", True))
        buckets: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor]]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            st = self.state[p]
            if "buf" not in st:
                st["buf"] = torch.zeros_like(p.grad)
            buf: Tensor = st["buf"]
            buf.lerp_(p.grad, 1.0 - mom)
            g_in = p.grad.lerp(buf, mom)
            if p.ndim == 3:
                for s in range(p.size(0)):
                    buckets.setdefault((tuple(p[s].shape), p.device, p.dtype), []).append((p[s], g_in[s]))
            else:
                buckets.setdefault((tuple(p.shape), p.device, p.dtype), []).append((p, g_in))
        for (shp, _, _), items in buckets.items():
            ps = [it[0] for it in items]
            u_stack = self._run_real_polar(torch.stack([it[1] for it in items], dim=0), use_compile=use_compile)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, list(u_stack.unbind(dim=0)), alpha=-lr * scale)

    def _step_complex_pair_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        mom = self._eff_momentum(group)
        use_compile = bool(group.get("use_compile", True))
        aspect_scale = bool(group.get("aspect_scale", True))
        stiefel_pen = float(group.get("stiefel_penalty", 0.0))
        params = group["params"]
        buckets: dict[tuple[tuple[int, ...], torch.device, torch.dtype], list[tuple[Tensor, Tensor, Tensor, Tensor]]] = {}
        for idx in range(0, len(params), 2):
            p_re, p_im = params[idx], params[idx + 1]
            if p_re.grad is None or p_im.grad is None:
                continue
            st_r, st_i = self.state[p_re], self.state[p_im]
            if "buf" not in st_r:
                st_r["buf"] = torch.zeros_like(p_re.grad)
                st_i["buf"] = torch.zeros_like(p_im.grad)
            st_r["buf"].lerp_(p_re.grad, 1.0 - mom)
            st_i["buf"].lerp_(p_im.grad, 1.0 - mom)
            gr, gi = p_re.grad.lerp(st_r["buf"], mom), p_im.grad.lerp(st_i["buf"], mom)
            if p_re.ndim == 3:
                for s in range(p_re.size(0)):
                    buckets.setdefault((tuple(p_re[s].shape), p_re.device, p_re.dtype), []).append((p_re[s], p_im[s], gr[s], gi[s]))
            else:
                buckets.setdefault((tuple(p_re.shape), p_re.device, p_re.dtype), []).append((p_re, p_im, gr, gi))
        for (shp, _, _), items in buckets.items():
            prs, pis = [it[0] for it in items], [it[1] for it in items]
            gr_b = torch.stack([it[2] for it in items], dim=0)
            gi_b = torch.stack([it[3] for it in items], dim=0)
            ur_b, ui_b = self._run_complex_polar(gr_b, gi_b, use_compile=use_compile)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if aspect_scale else 1.0
            if wd > 0.0:
                torch._foreach_mul_(prs, 1.0 - lr * wd)
                torch._foreach_mul_(pis, 1.0 - lr * wd)
            torch._foreach_add_(prs, list(ur_b.unbind(dim=0)), alpha=-lr * scale)
            torch._foreach_add_(pis, list(ui_b.unbind(dim=0)), alpha=-lr * scale)
            if stiefel_pen > 0.0:
                nr_b, ni_b = self._run_complex_retract(torch.stack(prs, dim=0), torch.stack(pis, dim=0), stiefel_pen, use_compile=use_compile)
                for k_i in range(len(prs)):
                    prs[k_i].copy_(nr_b[k_i])
                    pis[k_i].copy_(ni_b[k_i])


def build_wave102_torchtpu_optimizers(
    model: Wave102TorchTPUWave101Model,
    opt_cfg: Wave96OptConfig | None = None,
    compile_backend: str = "tpu",
) -> tuple[Wave102TorchTPUStiefelMuon, torch.optim.AdamW]:
    """Build portable `(Wave102TorchTPUStiefelMuon, AdamW)` for `Wave102TorchTPUWave101Model`."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    width_scale = math.sqrt(float(WAVE100_BASE_WIDTH_REF) / float(max(WAVE100_BASE_WIDTH_REF, model.cfg.complex_dim)))
    eff_muon_lr = float(cfg.muon_lr) * width_scale
    eff_head_lr = float(cfg.head_lr) * width_scale
    part = partition_wave100_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    for key, wd_v, sp_v, c_flag in (
        ("complex_free_pairs", cfg.weight_decay, 0.0, True),
        ("complex_unitary_pairs", 0.0, cfg.stiefel_penalty, True),
        ("real_muon_matrices", cfg.weight_decay, 0.0, False),
    ):
        if part[key]:
            muon_groups.append(
                {
                    "params": list(part[key]),
                    "lr": eff_muon_lr,
                    "weight_decay": wd_v,
                    "stiefel_penalty": sp_v,
                    "is_complex_pair_group": c_flag,
                    "use_compile": cfg.use_compile,
                }
            )

    adam_groups: list[dict[str, Any]] = []
    for key, lr_val in (
        ("phase_params", cfg.phase_lr),
        ("head_params", eff_head_lr),
        ("povm_params", cfg.povm_lr),
        ("scalar_params", cfg.scalar_lr),
    ):
        if part[key]:
            adam_groups.append({"params": list(part[key]), "lr": lr_val, "weight_decay": 0.0})

    muon_opt = Wave102TorchTPUStiefelMuon(
        muon_groups,
        lr=eff_muon_lr,
        use_compile=cfg.use_compile,
        compile_backend=compile_backend,
    )
    use_fused = any(p.is_cuda for g in adam_groups for p in g["params"])
    adam_opt = torch.optim.AdamW(
        adam_groups,
        lr=eff_head_lr,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=use_fused,
    )
    return muon_opt, adam_opt


def _compact_wy_gemm_flops_per_tok(
    d_c: int,
    wy_head_dim: int,
    c_sz: int,
    seq_len: int,
    num_wy_layers: int,
) -> float:
    """Compute exact forward GEMM/BMM FLOPs/token for `num_wy_layers` Compact-WY layers."""
    if num_wy_layers <= 0:
        return 0.0
    d_h = min(int(wy_head_dim), int(d_c))
    if int(d_c) % d_h != 0:
        d_h = math.gcd(int(d_c), int(wy_head_dim))
    h_wy = int(d_c) // d_h
    pad_len = (c_sz - (seq_len % c_sz)) % c_sz
    t_pad = seq_len + pad_len
    n_blk = max(1, t_pad // c_sz)
    blk_per_tok = float(h_wy * n_blk) / float(max(1, seq_len))

    # proj_k (complex d_c -> d_c) + alpha_gate_proj (2*d_c -> h_wy)
    proj_fwd = 8.0 * float(d_c) * float(d_c) + 2.0 * float(2 * d_c) * float(h_wy)
    # gram (4 matmuls of (c_sz, d_h)@(d_h, c_sz))
    gram_fwd = blk_per_tok * (4.0 * 2.0 * float(c_sz) * float(c_sz) * float(d_h))

    # _inv_rec_tril_complex: recursive 2x2 split down to c<=4, then _nilpotent_tril_inverse_bmm
    def _rec_inv_flops(c: int) -> float:
        if c <= 4 or (c % 2) != 0:
            n_sq = max(0, int(math.ceil(math.log2(max(2, c)))) - 1)
            # 2 bmm per iteration on (2c x 2c)
            return float(n_sq) * 2.0 * (2.0 * float(2 * c) ** 3)
        mid = c // 2
        # 2 recursive calls + 2 _complex_bmm_packed on (mid x mid)
        return 2.0 * _rec_inv_flops(mid) + 2.0 * (8.0 * float(mid) ** 3)

    inv_fwd = blk_per_tok * _rec_inv_flops(c_sz)
    # tvh (c_sz, c_sz)@(c_sz, d_h) + q_upd (d_h, c_sz)@(c_sz, d_h) via _complex_bmm_packed (8*R*K*C)
    q_fwd = blk_per_tok * (8.0 * float(c_sz) * float(c_sz) * float(d_h) + 8.0 * float(d_h) * float(c_sz) * float(d_h))

    # Hillis-Steele prefix scan across n_blk
    scan_pairs = 0
    stride = 1
    while stride < n_blk:
        scan_pairs += n_blk - stride
        stride *= 2
    scan_fwd = (float(h_wy * scan_pairs) / float(max(1, seq_len))) * (8.0 * float(d_h) ** 3)

    # carry (c_sz, d_h)@(d_h, d_h) + a (c_sz, d_h)@(d_h, c_sz) + w (c_sz, c_sz)@(c_sz, c_sz) + upd (c_sz, c_sz)@(c_sz, d_h)
    apply_fwd = blk_per_tok * (
        8.0 * float(c_sz) * float(d_h) * float(d_h)
        + 8.0 * float(c_sz) * float(d_h) * float(c_sz)
        + 8.0 * float(c_sz) ** 3
        + 8.0 * float(c_sz) * float(c_sz) * float(d_h)
    )
    per_wy_fwd = proj_fwd + gram_fwd + inv_fwd + q_fwd + scan_fwd + apply_fwd
    return float(num_wy_layers) * per_wy_fwd


def compute_wave101_analytical_flops_per_token(
    cfg: Wave102TorchTPUConfig,
    seq_len: int,
) -> dict[str, float]:
    """Compute exact dense GEMM/BMM FLOPs/token matching `FlopCounterMode` (`model` 3x vs `executed`)."""
    d_c = int(cfg.complex_dim)
    n_l = int(cfg.num_layers)
    n_h = int(cfg.num_heads)
    d_h = d_c // n_h
    t_len = int(seq_len)
    v_pad = int(cfg.vocab_size)
    n_ph_in = min(512, d_c)
    n_ph_ve = min(int(cfg.ve_num_phases), d_c)
    mat_dim, num_mat_h = resolve_wave100_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    if int(cfg.bipartite_mat_dim) > 0 and mat_dim != int(cfg.bipartite_mat_dim):
        raise ValueError(f"Unsupported bipartite_mat_dim={cfg.bipartite_mat_dim} for complex_dim={d_c}")
    flat_mat = num_mat_h * mat_dim * mat_dim
    raw_hid = max(16, int(round(float(d_c) * float(WAVE99_MLP_DENSE_4X_MULT))))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid

    # ReadIn (lifted complex linear + smear_gate) + VE banks
    smear_ch = min(16, 2 * d_c)
    readin_fwd = 8.0 * float(n_ph_in) * float(d_c) + 2.0 * float(smear_ch) * 1.0
    ve_fwd = float(cfg.num_ve_banks) * (8.0 * float(n_ph_ve) * float(d_c))

    # Per standard layer forward FLOPs/tok
    qkv_fwd = 8.0 * 3.0 * float(d_c) * float(d_c)
    out_fwd = 8.0 * float(d_c) * float(d_c)
    gate_ch = min(16, 2 * d_c)
    gates_fwd = 2.0 * 2.0 * float(gate_ch) * float(n_h)
    attn_fwd = 12.0 * float(d_c) * float(t_len)
    ent_proj_fwd = (16.0 * float(d_c) * float(flat_mat)) if flat_mat != d_c else 0.0
    ent_bmm_fwd = float(num_mat_h) * (16.0 * float(mat_dim) ** 3)
    mlp_fwd = 16.0 * float(d_c) * float(d_hid)
    layer_fwd = qkv_fwd + out_fwd + gates_fwd + attn_fwd + ent_proj_fwd + ent_bmm_fwd + mlp_fwd

    wy_layers = resolve_wave100_compact_wy_layers(n_l)
    wy_fwd = _compact_wy_gemm_flops_per_tok(
        d_c=d_c,
        wy_head_dim=WAVE96_COMPACT_WY_HEAD_DIM,
        c_sz=32,
        seq_len=t_len,
        num_wy_layers=len(wy_layers),
    )

    # Readout forward GEMMs: w_vocab (2*d_c -> V_pad) + vac_proj (2*d_c -> 4) + lo_proj (2*d_c -> 1)
    readout_vocab_fwd = 2.0 * float(2 * d_c) * float(v_pad)
    readout_aux_fwd = 2.0 * float(2 * d_c) * float(WAVE98_VACUUM_DIM + 1)
    readout_fwd = readout_vocab_fwd + readout_aux_fwd

    total_fwd = readin_fwd + ve_fwd + float(n_l) * layer_fwd + wy_fwd + readout_fwd
    # Standard useful algorithmic fwd+bwd FLOPs = 3x forward GEMMs
    model_fwd_bwd = 3.0 * total_fwd
    # Activation checkpointing adds 1x forward recompute of checkpointed regions during backward.
    # PyTorch `torch.utils.checkpoint(..., use_reentrant=False)` EarlyStop aborts block recomputation
    # before the terminal `mlp.w_down` projection (`0.5 * mlp_fwd = 8 * d_c * d_hid` per layer).
    recompute_extra = (readout_fwd if cfg.checkpoint_readout else 0.0) + (
        (float(n_l) * (layer_fwd - 0.5 * mlp_fwd) + wy_fwd) if cfg.checkpoint_blocks else 0.0
    )
    executed_fwd_bwd = model_fwd_bwd + recompute_extra
    return {
        "fwd_flops_per_tok": float(total_fwd),
        "model_flops_per_tok": float(model_fwd_bwd),
        "executed_flops_per_tok": float(executed_fwd_bwd),
        "readin_ve_fwd_bwd": float(3.0 * (readin_fwd + ve_fwd)),
        "trunk_layers_fwd_bwd": float(3.0 * float(n_l) * layer_fwd),
        "compact_wy_fwd_bwd": float(3.0 * wy_fwd),
        "readout_fwd_bwd": float(3.0 * readout_fwd),
    }


__all__ = [
    "TPU_V5E1_BF16_PEAK_TFLOPS",
    "TPU_V5E1_HBM_BYTES",
    "TPU_V5E1_HBM_GB",
    "WAVE102_DEFAULT_BETA_SPAN",
    "WAVE102_DEFAULT_MICRO_BATCH",
    "WAVE102_DEFAULT_READOUT_CHUNK",
    "WAVE102_DEFAULT_SEQ_LEN",
    "WAVE102_DEFAULT_VOCAB_PAD",
    "WAVE102_POW2_VOCAB_PAD",
    "WAVE102_VALID_VOCAB_SIZE",
    "WAVE102_VE_PHASES_128",
    "Wave102TorchTPUBlock",
    "Wave102TorchTPUConfig",
    "Wave102TorchTPUStiefelMuon",
    "Wave102TorchTPUWave101Model",
    "build_wave102_torchtpu_optimizers",
    "compute_wave101_analytical_flops_per_token",
    "tpu_pure_born_attn",
]
