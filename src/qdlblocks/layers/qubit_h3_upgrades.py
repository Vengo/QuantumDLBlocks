r"""Wave 91 `H3` Gap-Closure Primitives: Zero-Peek Clean Zipf EMA, Unitary Cayley ChannelMLP, & U(1) Ray Quench (`EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Imported by `zero_ppmi_byte_pair_cholesky_lab.py`, `qubit_channel_and_copy.py`,
  `qubit_phase_lift.py`, `qubit_conditioning_block.py`, `qubit_ensemble_entangled_gpt.py`,
  `qubit_v8_opt_helpers.py`, and `qubit_ensemble_runner.py` to deliver Wave 91 `H3` upgrades
  while keeping every repository module strictly `<= 1,000` SLOC (Rule 1 & Rule 4).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91 H3`):
1. **Clean Zero-Peek Zipf EMA & Centered Prior (`Upgrade A`)**:
   Eliminates `400.0` Step-0 Zipf pseudocount carry-over and `0.45 * p_tok_hier` skew via
   `decay = min(0.995, (n - 1) / n)` and `p_smooth = 1e-6` once `batches_seen >= 1`, while
   returning `build_zero_data_bpe_rank_zipf_prior` identically when `batches_seen == 0`,
   and zero-mean centering `0.85 * (log_p - log_p.mean())` to prevent negative `-20` softcap
   saturation.
2. **Bond-Preserving Diagonal Unitary Cayley `ChannelMLP` (`Upgrade B`)**:
   Replaces rank-1 real-scaling `(1 + sc * r) + add_r` (which collapsed `L09`/`L11` MPS purity
   to `0.9996`) with a pure algebraic diagonal unitary `z = ((1 - u^2) + 2 i u) / (1 + u^2)`
   (`|z|^2 == 1` identically, `0` forbidden ops) that preserves exact per-site Frobenius norm
   and Schmidt entanglement spectra.
3. **Algebraic Vacuum Propagation `(1 - p_vac)` (`Upgrade D`)**:
   Propagates `p_noclick = vac_floor / denom` across Conditioning blocks via
   `p_vac = 1 - (1 - p_vac) * (1 - p_noclick)` (`0` `sigmoid`/`softplus`) and damps
   readout observables by `(1 - p_vac)`.
4. **Cosine WSD, Phase LR Decay, & `U(1)` Ray-Phase-Aligned Quench EMA (`Upgrade E`)**:
   Matches `quantum_dl_modular`'s `ray_quench` EMA (`h_scale: 1.0 -> 0.25`) with exact
   `U(1)` projective alignment `<hot, ema> / |<hot, ema>|` on complex POVM rays.
5. **Bounded Conditioning Injection (`Wave 91 H3 V7` / `cond_inject_purity_ceil`)**:
   Computes exact rank-1/bond Gram purity `||A^dagger A||_F^2` (`compute_mps_site_gram_purity`)
   in $O(B T M d_{\text{sub}} \chi^2)$ with zero MPS transfer scans and smoothly damps
   MPS site injection (`blend_purity_bounded_site_group`) using a pure algebraic ramp
   (`0` `relu`, `exp`, `softmax`, or `clamp_min`) whenever candidate purity exceeds `p_ceil`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor
import torch.nn.functional as F

from .qubit_tebd_brickwork import (
    _complex_bmm,
    mgs2_truncated_schmidt_split,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md (Wave 91 H3 Gap Closure)
# ==============================================================================
H3_ZIPF_EMA_MAX_DECAY: float = 0.995
H3_ZIPF_EMA_P_SMOOTH: float = 1.0e-6
H3_ZIPF_EMA_PRIOR_K: float = 2.0
H3_ZIPF_TAIL_PAD_LOG: float = -18.0
H3_ZIPF_NUM_HI_BUCKETS: int = 197
H3_UNIGRAM_EMA_CENTER_SCALE: float = 0.85
H3_ZIPF_HANDOFF_CENTER_SCALE: float = 0.88
H3_ZIPF_HANDOFF_CENTER_MIN_BATCHES: int = 40
H3_ZIPF_UNIGRAM_WARMUP_SCALE: float = 0.62
H3_ZIPF_UNIGRAM_WARMUP_MAX_ALPHA: float = 1.0
H3_CAYLEY_MAX_AMP: float = 1.5
H3_CAYLEY_ADD_SCALE: float = 0.0
H3_CAYLEY_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
H3_PROTO_LOG_TAU_MAX: float = 2.7
H3_QUENCH_MIN_H_SCALE: float = 0.25
H3_QUENCH_STABLE_FRAC: float = 0.65
H3_NORM_EPS: float = 1.0e-7
H3_EMA_PHASE_EPS: float = 1.0e-8

DEFAULT_COND_INJECT_PURITY_CEIL: float = 0.74
COND_INJECT_PURITY_PENALTY_GAIN: float = 4.0
COND_INJECT_PURITY_RAMP_EPS: float = 1.0e-3
COND_INJECT_PURITY_DENOM_EPS: float = 1.0e-6
COND_INJECT_GRAM_NORM_EPS: float = 1.0e-12

DEFAULT_MPS_RDM_PURITY_CEIL: float = 0.90
MPS_RDM_HEADROOM_MARGIN: float = 0.015
MPS_RDM_SCAN_NORM_EPS: float = 1.0e-12
MPS_RDM_BOUND_PENALTY_GAIN: float = 4.0
MPS_RDM_BOUND_RAMP_EPS: float = 1.0e-4
MPS_RDM_BOUND_DENOM_EPS: float = 1.0e-6

DEFAULT_PSWAP_RDM_PURITY_CEIL: float = 0.945
PSWAP_RDM_ENTANGLE_MARGIN: float = 0.015
PSWAP_RDM_ENTANGLE_GAIN: float = 18.0
PSWAP_RDM_ENTANGLE_MAX_THETA: float = 0.65
PSWAP_RDM_RAMP_EPS: float = 1.0e-4
PSWAP_ACTIVE_THETA_MIN: float = 1.0e-4
DEFAULT_PSWAP_PAIR_CHUNK_SIZE: int = 4
PSWAP_MGS_ITERS: int = 2
PSWAP_CKPT_SUBSPACE_THRESHOLD: int = 8

LRScheduleMode = Literal["linear_wsd", "cosine_wsd"]
EMAMode = Literal["legacy", "ray_quench"]
CondWindowPattern = Literal["last_global", "hybrid_3_1_w256", "hybrid_3_1"]
CondSchurMode = Literal["full", "light", "off"]
ChannelMLPPlacement = Literal["all", "conditioning_only"]
PhaseLRScheduleMode = Literal["wsd", "cosine"]


@torch.no_grad()
def clean_zipf_update_batch_(
    online_probs: Tensor,
    ema_bhi_counts: Tensor,
    batches_seen: Tensor,
    idx_in: Tensor,
    valid_vocab_size: int,
) -> None:
    """Update zero-pseudocount step-synced EMA token probabilities (`<= 8` args)."""
    flat = idx_in.reshape(-1).to(torch.long)
    v_act = min(int(valid_vocab_size), int(online_probs.size(0)))
    valid = (flat >= 0) & (flat < v_act)
    if not bool(valid.any().item()):
        return
    valid_flat = flat[valid]
    batches_seen.add_(1)
    n_step = max(1, int(batches_seen.item()))
    decay = min(H3_ZIPF_EMA_MAX_DECAY, float(n_step - 1) / float(n_step))

    tok_bc = torch.bincount(valid_flat, minlength=v_act).to(dtype=torch.float32)
    p_tok = tok_bc / tok_bc.sum().clamp_min(1.0)
    online_probs[:v_act].mul_(decay).add_(p_tok * (1.0 - decay))

    b_hi = (valid_flat >> 8).clamp(0, H3_ZIPF_NUM_HI_BUCKETS - 1)
    bhi_bc = torch.bincount(b_hi, minlength=H3_ZIPF_NUM_HI_BUCKETS).to(dtype=torch.float32)
    p_hi = bhi_bc / bhi_bc.sum().clamp_min(1.0)
    ema_bhi_counts.mul_(decay).add_(p_hi * (1.0 - decay))


def clean_zipf_current_log_priors(
    online_probs: Tensor,
    ema_bhi_counts: Tensor,
    log_p_zipf: Tensor,
    log_p_hi_zipf: Tensor,
    batches_seen: Tensor,
    valid_vocab_size: int,
    prior_k: float = H3_ZIPF_EMA_PRIOR_K,
) -> tuple[Tensor, Tensor]:
    """Return Step-0 analytical Zipf prior when `batches_seen == 0`, else `K/(n+K)` Zipf-to-EMA blend (`<= 8` args)."""
    n_seen = int(batches_seen.item())
    if n_seen == 0:
        return log_p_zipf, log_p_hi_zipf

    v_tot = int(online_probs.size(0))
    v_act = min(int(valid_vocab_size), v_tot)
    k_val = max(0.0, float(prior_k))
    w_zipf = k_val / (float(n_seen) + k_val) if (float(n_seen) + k_val) > 0.0 else 0.0

    p_cur = online_probs[:v_act].float()
    p_emp = p_cur / p_cur.sum().clamp_min(1.0e-8)
    p_zipf_act = torch.exp(log_p_zipf[:v_act].to(device=p_cur.device, dtype=torch.float32))
    p_zipf_act = p_zipf_act / p_zipf_act.sum().clamp_min(1.0e-8)
    p_mix = (1.0 - w_zipf) * p_emp + w_zipf * p_zipf_act
    p_s = (p_mix + H3_ZIPF_EMA_P_SMOOTH) / (1.0 + H3_ZIPF_EMA_P_SMOOTH * float(v_act))
    log_valid = torch.log(p_s.clamp_min(1.0e-9))
    if v_tot > v_act:
        pad_tail = torch.full((v_tot - v_act,), H3_ZIPF_TAIL_PAD_LOG, device=p_cur.device, dtype=torch.float32)
        log_full = F.log_softmax(torch.cat([log_valid, pad_tail], dim=0), dim=0)
    else:
        log_full = log_valid

    p_hi = ema_bhi_counts.float()
    p_hi_emp = p_hi / p_hi.sum().clamp_min(1.0e-8)
    p_hi_z = torch.exp(log_p_hi_zipf.to(device=p_hi.device, dtype=torch.float32))
    p_hi_z = p_hi_z / p_hi_z.sum().clamp_min(1.0e-8)
    p_hi_mix = (1.0 - w_zipf) * p_hi_emp + w_zipf * p_hi_z
    p_hi_s = (p_hi_mix + H3_ZIPF_EMA_P_SMOOTH) / (1.0 + H3_ZIPF_EMA_P_SMOOTH * float(p_hi.numel()))
    log_p_hi = torch.log(p_hi_s.clamp_min(1.0e-9))
    return log_full, log_p_hi


def legacy_zipf_current_log_priors(
    ema_tok_counts: Tensor,
    ema_bhi_counts: Tensor,
    b_hi_vocab: Tensor,
    vocab_size: int,
    raw_gpt2_vocab_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute legacy blended direct+hierarchical log priors for `OnlineCausalZipfTracker` (`<= 8` args)."""
    n_valid = min(int(raw_gpt2_vocab_size), int(vocab_size))
    p_hi_cur = ema_bhi_counts / ema_bhi_counts.sum().clamp_min(1.0e-6)
    log_p_hi = torch.log(p_hi_cur.clamp_min(1.0e-8))
    tok_c = ema_tok_counts[:n_valid]
    p_tok_direct = tok_c / tok_c.sum().clamp_min(1.0e-6)
    bhi_idx = b_hi_vocab[:n_valid]
    bhi_sum_tok = torch.zeros((H3_ZIPF_NUM_HI_BUCKETS,), device=tok_c.device, dtype=torch.float32)
    bhi_sum_tok.scatter_add_(0, bhi_idx, tok_c)
    p_tok_hier = p_hi_cur[bhi_idx] * (tok_c / bhi_sum_tok[bhi_idx].clamp_min(1.0e-6))
    log_valid = torch.log((0.55 * p_tok_direct + 0.45 * p_tok_hier).clamp_min(1.0e-9))
    if vocab_size > n_valid:
        pad_tail = torch.full((vocab_size - n_valid,), H3_ZIPF_TAIL_PAD_LOG, device=tok_c.device, dtype=torch.float32)
        log_full = torch.cat([log_valid, pad_tail], dim=0)
    else:
        log_full = log_valid
    return F.log_softmax(log_full, dim=0), log_p_hi


@torch.no_grad()
def legacy_zipf_update_batch_(
    ema_tok_counts: Tensor,
    ema_bhi_counts: Tensor,
    batches_seen: Tensor,
    idx_in: Tensor,
    vocab_size: int,
    decay: float,
) -> None:
    """Legacy online Zipf batch update extracted for `zero_ppmi_byte_pair_cholesky_lab.py` SLOC budget."""
    flat = idx_in.reshape(-1).to(torch.long)
    tok_bc = torch.bincount(flat.clamp(0, vocab_size - 1), minlength=vocab_size).to(torch.float32)
    bhi_bc = torch.bincount((flat >> 8).clamp(0, H3_ZIPF_NUM_HI_BUCKETS - 1), minlength=H3_ZIPF_NUM_HI_BUCKETS).to(torch.float32)
    ema_tok_counts.mul_(decay).add_(tok_bc * (1.0 - decay))
    ema_bhi_counts.mul_(decay).add_(bhi_bc * (1.0 - decay))
    batches_seen.add_(1)


def parseval_proto_chunk_logits(
    h_c: Tensor,
    w_cent_t: Tensor,
    prior_act: Tensor | None,
    beta_0: float,
    gamma: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Parseval traceless-convex logits `(c_len, V_act)`, `c_pos`, and unscaled observable `o_raw`."""
    acc_dt = torch.float64 if h_c.dtype == torch.float64 else torch.float32
    c_hat = torch.bmm(h_c.unsqueeze(0), w_cent_t.unsqueeze(0)).squeeze(0).to(acc_dt)
    if gamma != 0.0:
        c_pos = torch.clamp_min(c_hat, 0.0)
        o_raw = c_hat + gamma * (c_pos * c_pos)
    else:
        c_pos = c_hat.new_empty(0)
        o_raw = c_hat
    logits = beta_0 * o_raw
    if prior_act is not None:
        logits = logits + prior_act
    return logits, c_pos, o_raw


def build_centered_unigram_prior(
    log_p_zipf: Tensor,
    unigram_bias: Tensor,
    unigram_scale: Tensor,
    valid_vocab_size: int,
    center_scale: float = H3_UNIGRAM_EMA_CENTER_SCALE,
) -> Tensor:
    """Center `log_p_zipf` over `valid_vocab_size` to eliminate negative `-20` softcap shift (`<= 8` args)."""
    v_tot = int(unigram_bias.size(0))
    v_act = min(int(valid_vocab_size), v_tot, int(log_p_zipf.size(0)))
    lp = log_p_zipf[:v_act].to(device=unigram_bias.device, dtype=torch.float32)
    lp_centered = float(center_scale) * (lp - lp.mean())
    if v_tot > v_act:
        lp_full = torch.cat([lp_centered, lp_centered.new_zeros((v_tot - v_act,))], dim=0)
    else:
        lp_full = lp_centered
    return unigram_bias + unigram_scale * lp_full


def resolve_h3_readout_log_prior(
    log_p_zipf: Tensor,
    unigram_bias: Tensor,
    unigram_scale: Tensor,
    batches_seen: Tensor,
    valid_vocab_size: int,
    center_unigram_prior: bool = False,
    clean_ema_zero_peek: bool = False,
    zipf_handoff_pseudocount: float = 0.0,
) -> Tensor:
    """Resolve readout log-prior with optional `A5` `0.88`-centered handoff once `n >= 40` (`8 <= 8` args)."""
    if float(zipf_handoff_pseudocount) > 0.0:
        if int(batches_seen.item()) >= H3_ZIPF_HANDOFF_CENTER_MIN_BATCHES:
            return build_centered_unigram_prior(
                log_p_zipf,
                unigram_bias,
                unigram_scale,
                valid_vocab_size,
                center_scale=H3_ZIPF_HANDOFF_CENTER_SCALE,
            )
        return unigram_bias + unigram_scale * log_p_zipf.to(unigram_bias.device)
    if center_unigram_prior or clean_ema_zero_peek:
        return build_centered_unigram_prior(log_p_zipf, unigram_bias, unigram_scale, valid_vocab_size)
    return unigram_bias + unigram_scale * log_p_zipf.to(unigram_bias.device)


def modulate_site_tensor_cayley_unitary(
    s_re: Tensor,
    s_im: Tensor,
    d_re: Tensor,
    d_im: Tensor,
    schur_scale: Tensor,
    eps: float = H3_NORM_EPS,
    add_scale_factor: float | Tensor = H3_CAYLEY_ADD_SCALE,
) -> tuple[Tensor, Tensor]:
    """Apply bond-preserving diagonal unitary Cayley phase modulation (`0` forbidden ops, `<= 8` args)."""
    out_dt = torch.get_autocast_dtype("cuda") if (s_re.is_cuda and torch.is_autocast_enabled()) else s_re.dtype
    acc_dt = torch.float64 if s_re.dtype == torch.float64 else torch.float32
    sr, si = s_re.to(dtype=acc_dt), s_im.to(dtype=acc_dt)
    dr, di = d_re.to(dtype=acc_dt), d_im.to(dtype=acc_dt)

    is_tensor_add = isinstance(add_scale_factor, Tensor)
    has_add = is_tensor_add or (abs(float(add_scale_factor)) > 1.0e-12)
    sc = schur_scale.to(dtype=acc_dt)
    c_amp = H3_CAYLEY_MAX_AMP * sc * torch.rsqrt(1.0 + sc * sc)
    d_drive = dr if has_add else (dr + di) * H3_CAYLEY_INV_SQRT2
    u = c_amp * d_drive * torch.rsqrt(1.0 + d_drive * d_drive)
    u_sq = u * u
    inv = 1.0 / (1.0 + u_sq)
    phase_re = ((1.0 - u_sq) * inv).unsqueeze(-2).unsqueeze(-1)
    phase_im = ((2.0 * u) * inv).unsqueeze(-2).unsqueeze(-1)

    new_r = sr * phase_re - si * phase_im
    new_i = sr * phase_im + si * phase_re

    if has_add:
        chi_l, chi_r = int(sr.size(-3)), int(sr.size(-1))
        inv_sqrt_r = 1.0 / math.sqrt(float(max(1, chi_l * chi_r)))
        norm_in = torch.sqrt((sr * sr + si * si).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        r_im = di * torch.rsqrt(1.0 + di * di)
        r_ball = torch.rsqrt(1.0 + (r_im * r_im).sum(dim=-1, keepdim=True))
        if isinstance(add_scale_factor, Tensor):
            asf: float | Tensor = add_scale_factor.to(dtype=acc_dt)
            while isinstance(asf, Tensor) and asf.ndim < sr.ndim:
                asf = asf.unsqueeze(-1)
        else:
            asf = float(add_scale_factor)
        add_scale = asf * norm_in * inv_sqrt_r
        new_r = new_r + add_scale * (r_im * r_ball).unsqueeze(-2).unsqueeze(-1)
        norm_out = torch.sqrt((new_r * new_r + new_i * new_i).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
        scale = norm_in / norm_out
        new_r, new_i = new_r * scale, new_i * scale

    return new_r.to(dtype=out_dt), new_i.to(dtype=out_dt)


def accumulate_algebraic_p_vac(
    p_vac: Tensor | None,
    p_noclick_bht: Tensor,
    num_registers: int,
) -> Tensor:
    """Propagate per-head `p_noclick` `(B, H, T)` into `(B, T, M)` via `1 - (1 - p_vac)(1 - p_nc)`."""
    b_sz, h_num, seq_t = p_noclick_bht.shape
    m_per_h = max(1, int(num_registers) // int(h_num))
    p_nc_reg = (
        p_noclick_bht.float()
        .transpose(1, 2)
        .unsqueeze(-1)
        .expand(b_sz, seq_t, h_num, m_per_h)
        .reshape(b_sz, seq_t, int(num_registers))
    )
    if p_vac is None:
        return p_nc_reg
    return 1.0 - (1.0 - p_vac.float()) * (1.0 - p_nc_reg)


def apply_p_vac_readout_damping(
    o_flat: Tensor,
    p_vac: Tensor | None,
    num_registers: int,
) -> Tensor:
    """Scale readout observable `o_flat` `(B, T, M*C)` by `(1 - p_vac)` (`0` forbidden ops)."""
    if p_vac is None:
        return o_flat
    b_sz, seq_t, d_read = o_flat.shape
    m_num = int(num_registers)
    c_rays = d_read // m_num
    damp = torch.maximum(1.0 - p_vac.float(), p_vac.new_zeros((), dtype=torch.float32)).view(b_sz, seq_t, m_num, 1)
    damped = o_flat.float().view(b_sz, seq_t, m_num, c_rays) * damp
    return damped.reshape(b_sz, seq_t, d_read).to(dtype=o_flat.dtype)


def compute_h3_lr_mult(
    step: int,
    total_steps: int,
    warmup_steps: int,
    cooldown_fraction: float,
    min_lr_ratio: float,
    lr_schedule: LRScheduleMode = "linear_wsd",
) -> float:
    """Compute Warmup-Stable-Decay multiplier with linear or cosine cooldown (`<= 8` args)."""
    s, tot, wu = max(1, int(step)), max(1, int(total_steps)), max(0, int(warmup_steps))
    if wu > 0 and s <= wu:
        return float(s) / float(wu)
    cd = min(0.95, float(cooldown_fraction))
    if cd <= 0.0:
        return 1.0
    tau = min(1.0, float(s) / float(tot))
    if tau <= (1.0 - cd):
        return 1.0
    floor = float(max(0.0, min(1.0, min_lr_ratio)))
    prog = min(1.0, max(0.0, (tau - (1.0 - cd)) / max(1.0e-6, cd)))
    if lr_schedule == "cosine_wsd":
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        return max(floor, floor + (1.0 - floor) * cos_f)
    return max(floor, 1.0 - (1.0 - floor) * prog)


def compute_h3_quench_h_scale(
    step: int,
    total_steps: int,
    cooldown_fraction: float,
    min_h_scale: float = H3_QUENCH_MIN_H_SCALE,
) -> float:
    """Anneal EMA horizon scale `h_scale` from `1.0` down to `min_h_scale` during cooldown (`<= 8` args)."""
    cd = max(0.0, min(0.95, float(cooldown_fraction)))
    tot = max(1, int(total_steps))
    stable_end = int(tot * max(0.0, 1.0 - cd)) if cd > 0.0 else int(tot * H3_QUENCH_STABLE_FRAC)
    if step <= stable_end or tot <= stable_end:
        return 1.0
    prog = min(1.0, max(0.0, float(step - stable_end) / float(tot - stable_end)))
    return float(1.0 - (1.0 - float(min_h_scale)) * prog)


def compute_quenched_ema_rate(base_rate: float, h_scale: float) -> float:
    """Convert base EMA rate and cooldown horizon scale `h_scale` into effective step rate."""
    r = max(1.0e-6, min(0.999999, float(base_rate)))
    hs = max(0.05, float(h_scale))
    return float(max(1.0e-5, min(1.0, 1.0 - ((1.0 - r) ** (1.0 / hs)))))


@torch.no_grad()
def lerp_u1_aligned_complex_rays_(
    s_re: Tensor,
    s_im: Tensor,
    hot_re: Tensor,
    hot_im: Tensor,
    alpha: float,
) -> None:
    """Align relative `U(1)` ray phase `<hot, s> / |<hot, s>|` along `dim=-1`, LERP, and unit-normalize."""
    dot_re = (hot_re * s_re + hot_im * s_im).sum(dim=-1, keepdim=True)
    dot_im = (hot_re * s_im - hot_im * s_re).sum(dim=-1, keepdim=True)
    mag = torch.sqrt(dot_re.square() + dot_im.square())

    valid = mag > H3_EMA_PHASE_EPS
    safe_mag = mag.clamp_min(H3_EMA_PHASE_EPS)
    ph_re = torch.where(valid, dot_re / safe_mag, torch.ones_like(dot_re))
    ph_im = torch.where(valid, dot_im / safe_mag, torch.zeros_like(dot_im))

    aligned_re = ph_re * hot_re - ph_im * hot_im
    aligned_im = ph_re * hot_im + ph_im * hot_re

    s_re.lerp_(aligned_re, float(alpha))
    s_im.lerp_(aligned_im, float(alpha))

    ray_norm = torch.sqrt((s_re.square() + s_im.square()).sum(dim=-1, keepdim=True).clamp_min(1.0e-12))
    s_re.div_(ray_norm)
    s_im.div_(ray_norm)


def compute_mps_site_gram_purity(
    sr: Tensor,
    si: Tensor,
    eps: float = COND_INJECT_GRAM_NORM_EPS,
) -> Tensor:
    """Exact rank-1/bond Gram purity `||A^dagger A||_F^2` per site without transfer scans (`Wave 91 H3 V7`)."""
    lead = sr.shape[:-3]
    cl, d_sub, cr = sr.shape[-3:]
    n_lead = len(lead)
    perm = list(range(n_lead)) + [n_lead + 1, n_lead, n_lead + 2]
    ar = sr.float().permute(*perm).reshape(*lead, d_sub, cl * cr)
    ai = si.float().permute(*perm).reshape(*lead, d_sub, cl * cr)
    inv_n = torch.rsqrt((ar * ar + ai * ai).sum(dim=(-2, -1), keepdim=True) + float(eps))
    ar, ai = ar * inv_n, ai * inv_n
    gr = torch.matmul(ar.transpose(-1, -2), ar) + torch.matmul(ai.transpose(-1, -2), ai)
    gi = torch.matmul(ar.transpose(-1, -2), ai) - torch.matmul(ai.transpose(-1, -2), ar)
    return (gr * gr + gi * gi).sum(dim=(-2, -1))


def blend_purity_bounded_site_group(
    sr: Tensor,
    si: Tensor,
    cand_r: Tensor,
    cand_i: Tensor,
    p_ceil: float = DEFAULT_COND_INJECT_PURITY_CEIL,
    eps: float = H3_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Algebraically damp site injection when candidate Gram purity exceeds `p_ceil` (`0` forbidden ops, `6` args)."""
    out_dt = cand_r.dtype
    p_in = compute_mps_site_gram_purity(sr, si)
    p_cand = compute_mps_site_gram_purity(cand_r, cand_i)
    z_hr = float(p_ceil) - p_in
    z_ex = p_cand - float(p_ceil)
    ramp_eps_sq = COND_INJECT_PURITY_RAMP_EPS * COND_INJECT_PURITY_RAMP_EPS
    hr = 0.5 * (z_hr + torch.sqrt(z_hr * z_hr + ramp_eps_sq))
    ex = 0.5 * (z_ex + torch.sqrt(z_ex * z_ex + ramp_eps_sq))
    alpha = (hr * hr) / (hr * hr + COND_INJECT_PURITY_PENALTY_GAIN * ex * ex + COND_INJECT_PURITY_DENOM_EPS)
    am = alpha.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    sr_f, si_f = sr.float(), si.float()
    nr = (1.0 - am) * sr_f + am * cand_r.float()
    ni = (1.0 - am) * si_f + am * cand_i.float()
    eps_sq = float(eps) * float(eps)
    na = torch.sqrt((sr_f * sr_f + si_f * si_f).sum(dim=(-3, -2, -1), keepdim=True) + eps_sq)
    nb = torch.sqrt((nr * nr + ni * ni).sum(dim=(-3, -2, -1), keepdim=True) + eps_sq)
    sc = na / nb
    return (nr * sc).to(dtype=out_dt), (ni * sc).to(dtype=out_dt)


def _trace_k_purity_from_k(k_r: Tensor, k_i: Tensor, eps: float) -> Tensor:
    """Compute `Re(Tr(K^2)) / (Re(Tr(K))^2 + eps)` for `(..., r, r)` complex matrices."""
    tr_k = k_r.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    tr_k2 = (k_r * k_r.transpose(-1, -2) - k_i * k_i.transpose(-1, -2)).sum(dim=(-2, -1))
    return tr_k2 / (tr_k * tr_k + float(eps))


def _compute_mps_rdm_purities_general(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    eps: float = COND_INJECT_GRAM_NORM_EPS,
) -> Tensor:
    """General open-boundary MPS 1-site RDM purity `(B, T, M)` for arbitrary `(chi_l, chi_r)` (`3` args)."""
    num_m = len(sites_re)
    bsz, seq_t = sites_re[0].shape[:2]
    n_bt = bsz * seq_t
    dev = sites_re[0].device
    scan_eps = MPS_RDM_SCAN_NORM_EPS

    w_list: list[tuple[Tensor, Tensor, int, int]] = []
    for m in range(num_m):
        cl, d_sub, cr = sites_re[m].shape[2:]
        xr = sites_re[m].float().permute(0, 1, 3, 2, 4).reshape(n_bt, d_sub, cl * cr)
        xi = sites_im[m].float().permute(0, 1, 3, 2, 4).reshape(n_bt, d_sub, cl * cr)
        wr = torch.matmul(xr.transpose(-1, -2), xr) + torch.matmul(xi.transpose(-1, -2), xi)
        wi = torch.matmul(xr.transpose(-1, -2), xi) - torch.matmul(xi.transpose(-1, -2), xr)
        w_list.append((wr, wi, cl, cr))

    l_envs: list[tuple[Tensor, Tensor]] = [
        (torch.ones((n_bt, 1, 1), device=dev, dtype=torch.float32), torch.zeros((n_bt, 1, 1), device=dev, dtype=torch.float32))
    ]
    for m in range(num_m - 1):
        wr, wi, cl, cr = w_list[m]
        lr, li = l_envs[-1]
        tl_r = wr.reshape(n_bt, cl, cr, cl, cr).permute(0, 1, 3, 2, 4).reshape(n_bt, cl * cl, cr * cr)
        tl_i = wi.reshape(n_bt, cl, cr, cl, cr).permute(0, 1, 3, 2, 4).reshape(n_bt, cl * cl, cr * cr)
        lv_r, lv_i = lr.reshape(n_bt, 1, cl * cl), li.reshape(n_bt, 1, cl * cl)
        nr = torch.matmul(lv_r, tl_r) - torch.matmul(lv_i, tl_i)
        ni = torch.matmul(lv_r, tl_i) + torch.matmul(lv_i, tl_r)
        inv = torch.rsqrt((nr * nr + ni * ni).sum(dim=-1, keepdim=True) + scan_eps)
        l_envs.append(((nr * inv).reshape(n_bt, cr, cr), (ni * inv).reshape(n_bt, cr, cr)))

    r_envs: list[tuple[Tensor, Tensor]] = [l_envs[0] for _ in range(num_m)]
    r_envs[-1] = (
        torch.ones((n_bt, 1, 1), device=dev, dtype=torch.float32),
        torch.zeros((n_bt, 1, 1), device=dev, dtype=torch.float32),
    )
    for m in range(num_m - 1, 0, -1):
        wr, wi, cl, cr = w_list[m]
        rr, ri = r_envs[m]
        tl_r = wr.reshape(n_bt, cl, cr, cl, cr).permute(0, 1, 3, 2, 4).reshape(n_bt, cl * cl, cr * cr)
        tl_i = wi.reshape(n_bt, cl, cr, cl, cr).permute(0, 1, 3, 2, 4).reshape(n_bt, cl * cl, cr * cr)
        rv_r, rv_i = rr.reshape(n_bt, cr * cr, 1), ri.reshape(n_bt, cr * cr, 1)
        pr = torch.matmul(tl_r, rv_r) + torch.matmul(tl_i, rv_i)
        pi = torch.matmul(tl_r, rv_i) - torch.matmul(tl_i, rv_r)
        inv = torch.rsqrt((pr * pr + pi * pi).sum(dim=-2, keepdim=True) + scan_eps)
        r_envs[m - 1] = ((pr * inv).reshape(n_bt, cl, cl), (pi * inv).reshape(n_bt, cl, cl))

    purs: list[Tensor] = []
    for m in range(num_m):
        wr, wi, cl, cr = w_list[m]
        lr, li = l_envs[m]
        rr, ri = r_envs[m]
        lt_r, lt_i = lr.transpose(-1, -2), li.transpose(-1, -2)
        mt_r = lt_r[:, :, None, :, None] * rr[:, None, :, None, :] - lt_i[:, :, None, :, None] * ri[:, None, :, None, :]
        mt_i = lt_r[:, :, None, :, None] * ri[:, None, :, None, :] + lt_i[:, :, None, :, None] * rr[:, None, :, None, :]
        mt_r, mt_i = mt_r.reshape(n_bt, cl * cr, cl * cr), mt_i.reshape(n_bt, cl * cr, cl * cr)
        kr = torch.matmul(wr, mt_r) - torch.matmul(wi, mt_i)
        ki = torch.matmul(wr, mt_i) + torch.matmul(wi, mt_r)
        purs.append(_trace_k_purity_from_k(kr, ki, eps))
    return torch.stack(purs, dim=-1).reshape(bsz, seq_t, num_m)


_MPS_RDM_COMPILED_KERNELS: dict[tuple[int, int], object] = {}


def _mps_rdm_purities_uniform_kernel(
    a0_r: Tensor,
    a0_i: Tensor,
    ai_r: Tensor,
    ai_i: Tensor,
    am_r: Tensor,
    am_i: Tensor,
    eps: float = COND_INJECT_GRAM_NORM_EPS,
) -> Tensor:
    """Fused uniform-interior 1-site MPS RDM purity kernel `(B, T, M)` (`7 <= 8` args)."""
    m_int, bsz, seq_t, chi, d_sub, _ = ai_r.shape
    n_bt = bsz * seq_t
    chi2 = chi * chi
    scan_eps = MPS_RDM_SCAN_NORM_EPS

    a0rf = a0_r.float().reshape(n_bt, d_sub, chi)
    a0if = a0_i.float().reshape(n_bt, d_sub, chi)
    w0r = (a0rf.unsqueeze(-1) * a0rf.unsqueeze(-2) + a0if.unsqueeze(-1) * a0if.unsqueeze(-2)).sum(dim=-3)
    w0i = (a0rf.unsqueeze(-1) * a0if.unsqueeze(-2) - a0if.unsqueeze(-1) * a0rf.unsqueeze(-2)).sum(dim=-3)

    amrf = am_r.float().permute(0, 1, 3, 2, 4).reshape(n_bt, d_sub, chi)
    amif = am_i.float().permute(0, 1, 3, 2, 4).reshape(n_bt, d_sub, chi)
    wmr = (amrf.unsqueeze(-1) * amrf.unsqueeze(-2) + amif.unsqueeze(-1) * amif.unsqueeze(-2)).sum(dim=-3)
    wmi = (amrf.unsqueeze(-1) * amif.unsqueeze(-2) - amif.unsqueeze(-1) * amrf.unsqueeze(-2)).sum(dim=-3)

    xr = ai_r.float().permute(0, 1, 2, 4, 3, 5).reshape(m_int, n_bt, d_sub, chi2)
    xi = ai_i.float().permute(0, 1, 2, 4, 3, 5).reshape(m_int, n_bt, d_sub, chi2)
    wr = (xr.unsqueeze(-1) * xr.unsqueeze(-2) + xi.unsqueeze(-1) * xi.unsqueeze(-2)).sum(dim=-3)
    wi = (xr.unsqueeze(-1) * xi.unsqueeze(-2) - xi.unsqueeze(-1) * xr.unsqueeze(-2)).sum(dim=-3)

    tlr = wr.reshape(m_int, n_bt, chi, chi, chi, chi).permute(0, 1, 2, 4, 3, 5).reshape(m_int, n_bt, chi2, chi2)
    tli = wi.reshape(m_int, n_bt, chi, chi, chi, chi).permute(0, 1, 2, 4, 3, 5).reshape(m_int, n_bt, chi2, chi2)

    lvr, lvi = w0r.reshape(n_bt, chi2), w0i.reshape(n_bt, chi2)
    l_inv = torch.rsqrt((lvr * lvr + lvi * lvi).sum(dim=-1, keepdim=True) + scan_eps)
    lvr, lvi = lvr * l_inv, lvi * l_inv

    rvr, rvi = wmr.reshape(n_bt, chi2), -wmi.reshape(n_bt, chi2)
    r_inv = torch.rsqrt((rvr * rvr + rvi * rvi).sum(dim=-1, keepdim=True) + scan_eps)
    rvr, rvi = rvr * r_inv, rvi * r_inv

    l_list_r: list[Tensor] = []
    l_list_i: list[Tensor] = []
    r_rev_r: list[Tensor] = []
    r_rev_i: list[Tensor] = []
    for k in range(m_int):
        l_list_r.append(lvr.reshape(n_bt, chi, chi))
        l_list_i.append(lvi.reshape(n_bt, chi, chi))
        tr, ti = tlr[k], tli[k]
        lnr = (lvr.unsqueeze(-1) * tr - lvi.unsqueeze(-1) * ti).sum(dim=-2)
        lni = (lvr.unsqueeze(-1) * ti + lvi.unsqueeze(-1) * tr).sum(dim=-2)
        li_s = torch.rsqrt((lnr * lnr + lni * lni).sum(dim=-1, keepdim=True) + scan_eps)
        lvr, lvi = lnr * li_s, lni * li_s

        rk = m_int - 1 - k
        r_rev_r.append(rvr.reshape(n_bt, chi, chi))
        r_rev_i.append(rvi.reshape(n_bt, chi, chi))
        tr2, ti2 = tlr[rk], tli[rk]
        rpr = (tr2 * rvr.unsqueeze(-2) + ti2 * rvi.unsqueeze(-2)).sum(dim=-1)
        rpi = (tr2 * rvi.unsqueeze(-2) - ti2 * rvr.unsqueeze(-2)).sum(dim=-1)
        ri_s = torch.rsqrt((rpr * rpr + rpi * rpi).sum(dim=-1, keepdim=True) + scan_eps)
        rvr, rvi = rpr * ri_s, rpi * ri_s

    l_last_r, l_last_i = lvr.reshape(n_bt, chi, chi), lvi.reshape(n_bt, chi, chi)
    r0_r, r0_i = rvr.reshape(n_bt, chi, chi), rvi.reshape(n_bt, chi, chi)
    r_rev_r.reverse()
    r_rev_i.reverse()

    lt_int_r = torch.stack(l_list_r, dim=0).transpose(-1, -2)
    lt_int_i = torch.stack(l_list_i, dim=0).transpose(-1, -2)
    r_int_r = torch.stack(r_rev_r, dim=0)
    r_int_i = torch.stack(r_rev_i, dim=0)
    mt_r = (
        lt_int_r[:, :, :, None, :, None] * r_int_r[:, :, None, :, None, :]
        - lt_int_i[:, :, :, None, :, None] * r_int_i[:, :, None, :, None, :]
    ).reshape(m_int, n_bt, chi2, chi2)
    mt_i = (
        lt_int_r[:, :, :, None, :, None] * r_int_i[:, :, None, :, None, :]
        + lt_int_i[:, :, :, None, :, None] * r_int_r[:, :, None, :, None, :]
    ).reshape(m_int, n_bt, chi2, chi2)
    k_int_r = (wr.unsqueeze(-1) * mt_r.unsqueeze(-3) - wi.unsqueeze(-1) * mt_i.unsqueeze(-3)).sum(dim=-2)
    k_int_i = (wr.unsqueeze(-1) * mt_i.unsqueeze(-3) + wi.unsqueeze(-1) * mt_r.unsqueeze(-3)).sum(dim=-2)
    pur_int = _trace_k_purity_from_k(k_int_r, k_int_i, eps)

    k0_r = (w0r.unsqueeze(-1) * r0_r.unsqueeze(-3) - w0i.unsqueeze(-1) * r0_i.unsqueeze(-3)).sum(dim=-2)
    k0_i = (w0r.unsqueeze(-1) * r0_i.unsqueeze(-3) + w0i.unsqueeze(-1) * r0_r.unsqueeze(-3)).sum(dim=-2)
    pur_0 = _trace_k_purity_from_k(k0_r, k0_i, eps)

    lm_t_r, lm_t_i = l_last_r.transpose(-1, -2), l_last_i.transpose(-1, -2)
    km_r = (wmr.unsqueeze(-1) * lm_t_r.unsqueeze(-3) - wmi.unsqueeze(-1) * lm_t_i.unsqueeze(-3)).sum(dim=-2)
    km_i = (wmr.unsqueeze(-1) * lm_t_i.unsqueeze(-3) + wmi.unsqueeze(-1) * lm_t_r.unsqueeze(-3)).sum(dim=-2)
    pur_m = _trace_k_purity_from_k(km_r, km_i, eps)

    pur_all = torch.cat([pur_0.unsqueeze(0), pur_int, pur_m.unsqueeze(0)], dim=0)
    return pur_all.transpose(0, 1).reshape(bsz, seq_t, m_int + 2)


def compute_mps_rdm_purities_fast(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    eps: float = COND_INJECT_GRAM_NORM_EPS,
) -> Tensor:
    """Fast vectorized 1-site MPS RDM purities `Tr(rho_m^2)` of shape `(B, T, M)` (`Wave 91 H3 V8`)."""
    num_m = len(sites_re)
    bsz, seq_t = sites_re[0].shape[:2]
    dev = sites_re[0].device
    if num_m == 1 or all(s.size(2) == 1 and s.size(4) == 1 for s in sites_re):
        return torch.ones((bsz, seq_t, num_m), device=dev, dtype=torch.float32)

    chi = sites_re[1].size(2) if num_m >= 3 else 0
    d_sub = sites_re[1].size(3) if num_m >= 3 else 0
    uniform_interior = (
        num_m >= 3
        and chi >= 2
        and sites_re[0].shape == (bsz, seq_t, 1, d_sub, chi)
        and sites_re[-1].shape == (bsz, seq_t, chi, d_sub, 1)
        and all(s.shape == (bsz, seq_t, chi, d_sub, chi) for s in sites_re[1:-1])
    )
    if not uniform_interior:
        return _compute_mps_rdm_purities_general(sites_re, sites_im, eps=eps)

    m_int = num_m - 2
    ai_r = torch.stack(sites_re[1:-1], dim=0)
    ai_i = torch.stack(sites_im[1:-1], dim=0)
    if (
        dev.type == "cuda"
        and not torch.is_grad_enabled()
        and sites_re[0].dtype != torch.float64
        and torch._C._len_torch_dispatch_stack() == 0
        and not torch.compiler.is_compiling()
    ):
        ckey = (m_int, chi)
        comp_fn = _MPS_RDM_COMPILED_KERNELS.get(ckey)
        if comp_fn is None:
            comp_fn = torch.compile(_mps_rdm_purities_uniform_kernel, fullgraph=True, dynamic=True)
            _MPS_RDM_COMPILED_KERNELS[ckey] = comp_fn
        return comp_fn(sites_re[0], sites_im[0], ai_r, ai_i, sites_re[-1], sites_im[-1], float(eps))  # type: ignore[operator]

    return _mps_rdm_purities_uniform_kernel(
        sites_re[0], sites_im[0], ai_r, ai_i, sites_re[-1], sites_im[-1], float(eps)
    )


def compute_purity_headroom_gate(
    purities: Tensor,
    p_ceil: float = DEFAULT_MPS_RDM_PURITY_CEIL,
    margin: float = MPS_RDM_HEADROOM_MARGIN,
    ramp_eps: float = MPS_RDM_BOUND_RAMP_EPS,
) -> Tensor:
    """Smooth C1 headroom gate in `[0, 1]` (`1.0` when `p <= p_ceil - margin`, `0` when `p >= p_ceil`, `<= 8` args)."""
    z = float(p_ceil) - purities.float()
    ramp = 0.5 * (z + torch.sqrt(z * z + float(ramp_eps) * float(ramp_eps)))
    t = torch.minimum(ramp / max(1.0e-4, float(margin)), ramp.new_ones(()))
    return t * t * (3.0 - 2.0 * t)


def _blend_site_group_with_alpha(
    sr: Tensor,
    si: Tensor,
    cr: Tensor,
    ci: Tensor,
    alpha: Tensor,
    eps_sq: float,
) -> tuple[Tensor, Tensor]:
    """Blend `(sr, si)` and `(cr, ci)` with `alpha` while preserving exact per-site Frobenius norm (`6` args)."""
    out_dt = cr.dtype
    am = alpha.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    sr_f, si_f = sr.float(), si.float()
    cr_f, ci_f = cr.float(), ci.float()
    na = torch.sqrt((sr_f * sr_f + si_f * si_f).sum(dim=(-3, -2, -1), keepdim=True) + eps_sq)
    nc = torch.sqrt((cr_f * cr_f + ci_f * ci_f).sum(dim=(-3, -2, -1), keepdim=True) + eps_sq)
    sc_c = na / nc
    nr = (1.0 - am) * sr_f + am * (cr_f * sc_c)
    ni = (1.0 - am) * si_f + am * (ci_f * sc_c)
    nb = torch.sqrt((nr * nr + ni * ni).sum(dim=(-3, -2, -1), keepdim=True) + eps_sq)
    sc = na / nb
    return (nr * sc).to(dtype=out_dt), (ni * sc).to(dtype=out_dt)


def blend_mps_sites_with_alpha(
    sites_pair: tuple[list[Tensor], list[Tensor]],
    cand_pair: tuple[list[Tensor], list[Tensor]],
    alpha: Tensor,
    eps: float = H3_NORM_EPS,
) -> tuple[list[Tensor], list[Tensor]]:
    """Blend MPS site lists using `(B, T, M)` weights `alpha`, preserving per-site Frobenius norms (`4` args)."""
    sites_re, sites_im = sites_pair
    cand_re, cand_im = cand_pair
    num_m = len(sites_re)
    eps_sq = float(eps) * float(eps)
    if all(s.shape == sites_re[0].shape for s in sites_re):
        or_, oi_ = _blend_site_group_with_alpha(
            torch.stack(sites_re, dim=2),
            torch.stack(sites_im, dim=2),
            torch.stack(cand_re, dim=2),
            torch.stack(cand_im, dim=2),
            alpha,
            eps_sq,
        )
        return [or_[:, :, m] for m in range(num_m)], [oi_[:, :, m] for m in range(num_m)]
    if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        r0, i0 = _blend_site_group_with_alpha(sites_re[0], sites_im[0], cand_re[0], cand_im[0], alpha[:, :, 0], eps_sq)
        rm, im = _blend_site_group_with_alpha(
            torch.stack(sites_re[1:-1], dim=2),
            torch.stack(sites_im[1:-1], dim=2),
            torch.stack(cand_re[1:-1], dim=2),
            torch.stack(cand_im[1:-1], dim=2),
            alpha[:, :, 1:-1],
            eps_sq,
        )
        rl, il = _blend_site_group_with_alpha(sites_re[-1], sites_im[-1], cand_re[-1], cand_im[-1], alpha[:, :, -1], eps_sq)
        return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [im[:, :, k] for k in range(num_m - 2)] + [il]

    out_re, out_im = [], []
    for m in range(num_m):
        rm, im = _blend_site_group_with_alpha(sites_re[m], sites_im[m], cand_re[m], cand_im[m], alpha[:, :, m], eps_sq)
        out_re.append(rm)
        out_im.append(im)
    return out_re, out_im


def blend_purity_bounded_mps_sites(
    sites_pair: tuple[list[Tensor], list[Tensor]],
    cand_pair: tuple[list[Tensor], list[Tensor]],
    p_ceil: float = DEFAULT_MPS_RDM_PURITY_CEIL,
    eps: float = H3_NORM_EPS,
    p_in_precomputed: Tensor | None = None,
) -> tuple[list[Tensor], list[Tensor]]:
    """Algebraically bound candidate MPS update to 1-site RDM purity `<= p_ceil` (`0` forbidden ops, `5` args)."""
    sites_re, sites_im = sites_pair
    cand_re, cand_im = cand_pair
    with torch.no_grad():
        p_in = p_in_precomputed.detach() if p_in_precomputed is not None else compute_mps_rdm_purities_fast(sites_re, sites_im)
        p_cand = compute_mps_rdm_purities_fast(cand_re, cand_im)
        p_in_tok = p_in.mean(dim=-1, keepdim=True)
        p_cand_tok = p_cand.mean(dim=-1, keepdim=True)
        r_eps_sq = MPS_RDM_BOUND_RAMP_EPS * MPS_RDM_BOUND_RAMP_EPS
        z_hr = float(p_ceil) - p_in_tok
        z_ex_ceil = p_cand_tok - float(p_ceil)
        z_ex_inc = p_cand_tok - p_in_tok
        hr = 0.5 * (z_hr + torch.sqrt(z_hr * z_hr + r_eps_sq))
        ex_ceil = 0.5 * (z_ex_ceil + torch.sqrt(z_ex_ceil * z_ex_ceil + r_eps_sq))
        ex_inc = 0.5 * (z_ex_inc + torch.sqrt(z_ex_inc * z_ex_inc + r_eps_sq))
        ex = torch.minimum(ex_ceil, ex_inc)
        alpha = (hr + MPS_RDM_BOUND_DENOM_EPS) / (hr + MPS_RDM_BOUND_PENALTY_GAIN * ex + MPS_RDM_BOUND_DENOM_EPS)
        if bool((alpha >= 0.9995).all().item()):
            return cand_re, cand_im
        alpha = alpha.expand_as(p_in)
    return blend_mps_sites_with_alpha(sites_pair, cand_pair, alpha, eps=eps)


_DIAG_ZZ_SIGN_CACHE: dict[tuple[int, str], Tensor] = {}


def _get_diag_zz_sign(d_sub: int, device: torch.device) -> Tensor:
    """Return cached alternating `(-1)^a * (-1)^b` `(d_sub, d_sub)` sign matrix for basis-diagonal `U_diag(theta)`."""
    key = (int(d_sub), str(device))
    cached = _DIAG_ZZ_SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(int(d_sub), device=device, dtype=torch.float32)
    sign_1d = 1.0 - 2.0 * (idx % 2)
    zz_sign = sign_1d.unsqueeze(1) * sign_1d.unsqueeze(0)
    _DIAG_ZZ_SIGN_CACHE[key] = zz_sign
    return zz_sign


def _run_pswap_pair_chunk(
    a_pair: tuple[Tensor, Tensor],
    b_pair: tuple[Tensor, Tensor],
    zz_sign: Tensor,
    pswap_theta: Tensor,
    chi: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply non-swapping `U_diag(theta)` + MGS2 split and exact token mask on disjoint pairs (`5 <= 8` args)."""
    a_re, a_im = a_pair
    b_re, b_im = b_pair
    bsz, seq_t, chunk_len, chi_l, d_sub, chi_mid = a_re.shape
    chi_r = b_re.size(-1)
    a_m_re = a_re.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, chi_mid)
    a_m_im = a_im.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, chi_mid)
    b_m_re = b_re.reshape(bsz, seq_t, chunk_len, chi_mid, d_sub * chi_r)
    b_m_im = b_im.reshape(bsz, seq_t, chunk_len, chi_mid, d_sub * chi_r)
    th_re, th_im = _complex_bmm(a_m_re, a_m_im, b_m_re, b_m_im)
    th_re = th_re.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, d_sub, chi_r)
    th_im = th_im.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, d_sub, chi_r)
    phi = pswap_theta.float()[:, :, None, None, None, None, None] * zz_sign[None, None, None, None, :, :, None]
    p_re = torch.cos(phi).to(dtype=th_re.dtype)
    p_im = torch.sin(phi).to(dtype=th_re.dtype)
    u_re = p_re * th_re - p_im * th_im
    u_im = p_re * th_im + p_im * th_re
    v_seed_re = b_m_re.transpose(-1, -2)
    v_seed_im = b_m_im.transpose(-1, -2)
    mat_re = u_re.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, d_sub * chi_r)
    mat_im = u_im.reshape(bsz, seq_t, chunk_len, chi_l * d_sub, d_sub * chi_r)
    q_re, q_im, bond_re, bond_im = mgs2_truncated_schmidt_split(
        mat_re, mat_im, int(chi), v_init_re=v_seed_re, v_init_im=v_seed_im, iters=PSWAP_MGS_ITERS
    )
    eff_chi = bond_re.size(-2)
    q_out_re = q_re.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, eff_chi)
    q_out_im = q_im.reshape(bsz, seq_t, chunk_len, chi_l, d_sub, eff_chi)
    b_out_re = bond_re.reshape(bsz, seq_t, chunk_len, eff_chi, d_sub, chi_r)
    b_out_im = bond_im.reshape(bsz, seq_t, chunk_len, eff_chi, d_sub, chi_r)
    active_mask = (pswap_theta > PSWAP_ACTIVE_THETA_MIN).view(bsz, seq_t, 1, 1, 1, 1)
    return (
        torch.where(active_mask, q_out_re, a_re),
        torch.where(active_mask, q_out_im, a_im),
        torch.where(active_mask, b_out_re, b_re),
        torch.where(active_mask, b_out_im, b_im),
    )


def entangle_purity_bounded_mps_sites(
    sites_pair: tuple[list[Tensor], list[Tensor]],
    p_ceil: float = DEFAULT_PSWAP_RDM_PURITY_CEIL,
    margin: float = PSWAP_RDM_ENTANGLE_MARGIN,
    gain: float = PSWAP_RDM_ENTANGLE_GAIN,
    max_theta: float = PSWAP_RDM_ENTANGLE_MAX_THETA,
    pair_chunk_size: int = DEFAULT_PSWAP_PAIR_CHUNK_SIZE,
) -> tuple[list[Tensor], list[Tensor]]:
    """Non-freezing unitary `U_diag(theta)` purity regulator with exact token masking (`6 <= 8` args)."""
    sites_re, sites_im = sites_pair
    num_m = len(sites_re)
    if float(p_ceil) <= 0.0 or num_m < 2:
        return sites_re, sites_im
    chi = int(sites_re[1].size(2)) if num_m >= 3 else int(sites_re[0].size(4))
    if chi < 2:
        return sites_re, sites_im

    with torch.no_grad():
        p_cur = compute_mps_rdm_purities_fast(sites_re, sites_im)
        p_tok = p_cur.mean(dim=-1)
        thresh = float(p_ceil) - float(margin)
        if float(p_tok.max().item()) <= thresh:
            return sites_re, sites_im
        z = p_tok - thresh
        excess = 0.5 * (z + torch.sqrt(z * z + PSWAP_RDM_RAMP_EPS * PSWAP_RDM_RAMP_EPS))
        theta = torch.minimum(excess * float(gain), excess.new_tensor(float(max_theta)))
        if not bool((theta > PSWAP_ACTIVE_THETA_MIN).any().item()):
            return sites_re, sites_im

    out_re = list(sites_re)
    out_im = list(sites_im)
    d_sub = int(out_re[0].size(3))
    zz_sign = _get_diag_zz_sign(d_sub, out_re[0].device)
    pairs = [(2 * k, 2 * k + 1) for k in range(num_m // 2)]
    chunk_cap = max(1, int(pair_chunk_size))
    use_ckpt = torch.is_grad_enabled() and d_sub >= PSWAP_CKPT_SUBSPACE_THRESHOLD and torch._C._len_torch_dispatch_stack() == 0

    idx = 0
    while idx < len(pairs):
        m0, m1 = pairs[idx]
        chi_l = int(out_re[m0].size(2))
        chi_r = int(out_re[m1].size(4))
        end = idx + 1
        while end < len(pairs) and (end - idx) < chunk_cap:
            pm0, pm1 = pairs[end]
            if int(out_re[pm0].size(2)) != chi_l or int(out_re[pm1].size(4)) != chi_r:
                break
            end += 1

        chunk_len = end - idx
        a_re = torch.stack([out_re[pairs[k][0]] for k in range(idx, end)], dim=2)
        a_im = torch.stack([out_im[pairs[k][0]] for k in range(idx, end)], dim=2)
        b_re = torch.stack([out_re[pairs[k][1]] for k in range(idx, end)], dim=2)
        b_im = torch.stack([out_im[pairs[k][1]] for k in range(idx, end)], dim=2)
        if use_ckpt:
            q_sr, q_si, b_sr, b_si = torch.utils.checkpoint.checkpoint(
                _run_pswap_pair_chunk, (a_re, a_im), (b_re, b_im), zz_sign, theta, chi, use_reentrant=False
            )
        else:
            q_sr, q_si, b_sr, b_si = _run_pswap_pair_chunk((a_re, a_im), (b_re, b_im), zz_sign, theta, chi)

        for k_local in range(chunk_len):
            pm0, pm1 = pairs[idx + k_local]
            out_re[pm0] = q_sr[:, :, k_local]
            out_im[pm0] = q_si[:, :, k_local]
            out_re[pm1] = b_sr[:, :, k_local]
            out_im[pm1] = b_si[:, :, k_local]
        idx = end

    return out_re, out_im


@torch.no_grad()
def nudge_unigram_bias_from_zipf_warmup_(
    model: torch.nn.Module,
    step: int,
    warmup_steps: int,
    target_scale: float = H3_ZIPF_UNIGRAM_WARMUP_SCALE,
) -> bool:
    """Strictly after Step 0 (`step >= 1`), nudge `unigram_bias` toward `target_scale * centered(zipf_tracker.log_p_zipf)` (`4 <= 8` args)."""
    if int(step) < 1 or int(warmup_steps) <= 0 or int(step) > int(warmup_steps):
        return False
    base = getattr(model, "_orig_mod", model)
    readout = base if (hasattr(base, "zipf_tracker") and hasattr(base, "unigram_bias")) else getattr(base, "readout", None)
    if readout is None or not hasattr(readout, "zipf_tracker") or not hasattr(readout, "unigram_bias"):
        return False
    tracker = readout.zipf_tracker
    if int(tracker.batches_seen.item()) <= 0:
        return False
    log_p_zipf, _ = tracker.current_log_priors()
    ub = readout.unigram_bias
    v_tot = int(ub.size(0))
    v_cfg = int(getattr(getattr(readout, "cfg", None), "valid_vocab_size", v_tot))
    v_act = min(v_cfg, v_tot, int(log_p_zipf.size(0)))
    lp = log_p_zipf[:v_act].to(device=ub.device, dtype=torch.float32)
    target_act = float(target_scale) * (lp - lp.mean())
    alpha = min(H3_ZIPF_UNIGRAM_WARMUP_MAX_ALPHA, 2.0 / float(max(2, int(warmup_steps))))
    ub.data[:v_act].lerp_(target_act.to(dtype=ub.dtype), alpha)
    if v_tot > v_act:
        ub.data[v_act:].zero_()
    strat = getattr(readout, "strategy", None)
    if strat is not None and hasattr(strat, "_eval_cache_valid"):
        strat._eval_cache_valid = False
    return True


__all__ = [
    "COND_INJECT_GRAM_NORM_EPS",
    "COND_INJECT_PURITY_DENOM_EPS",
    "COND_INJECT_PURITY_PENALTY_GAIN",
    "COND_INJECT_PURITY_RAMP_EPS",
    "ChannelMLPPlacement",
    "CondSchurMode",
    "CondWindowPattern",
    "DEFAULT_COND_INJECT_PURITY_CEIL",
    "DEFAULT_MPS_RDM_PURITY_CEIL",
    "DEFAULT_PSWAP_PAIR_CHUNK_SIZE",
    "DEFAULT_PSWAP_RDM_PURITY_CEIL",
    "EMAMode",
    "H3_CAYLEY_ADD_SCALE",
    "H3_CAYLEY_MAX_AMP",
    "H3_PROTO_LOG_TAU_MAX",
    "H3_QUENCH_MIN_H_SCALE",
    "H3_UNIGRAM_EMA_CENTER_SCALE",
    "H3_ZIPF_EMA_MAX_DECAY",
    "H3_ZIPF_EMA_P_SMOOTH",
    "H3_ZIPF_HANDOFF_CENTER_MIN_BATCHES",
    "H3_ZIPF_HANDOFF_CENTER_SCALE",
    "H3_ZIPF_UNIGRAM_WARMUP_MAX_ALPHA",
    "H3_ZIPF_UNIGRAM_WARMUP_SCALE",
    "LRScheduleMode",
    "MPS_RDM_BOUND_DENOM_EPS",
    "MPS_RDM_BOUND_PENALTY_GAIN",
    "MPS_RDM_BOUND_RAMP_EPS",
    "MPS_RDM_HEADROOM_MARGIN",
    "MPS_RDM_SCAN_NORM_EPS",
    "PSWAP_ACTIVE_THETA_MIN",
    "PSWAP_CKPT_SUBSPACE_THRESHOLD",
    "PSWAP_MGS_ITERS",
    "PSWAP_RDM_ENTANGLE_GAIN",
    "PSWAP_RDM_ENTANGLE_MARGIN",
    "PSWAP_RDM_ENTANGLE_MAX_THETA",
    "PSWAP_RDM_RAMP_EPS",
    "PhaseLRScheduleMode",
    "accumulate_algebraic_p_vac",
    "apply_p_vac_readout_damping",
    "blend_mps_sites_with_alpha",
    "blend_purity_bounded_mps_sites",
    "blend_purity_bounded_site_group",
    "build_centered_unigram_prior",
    "clean_zipf_current_log_priors",
    "clean_zipf_update_batch_",
    "compute_h3_lr_mult",
    "compute_h3_quench_h_scale",
    "compute_mps_rdm_purities_fast",
    "compute_mps_site_gram_purity",
    "compute_purity_headroom_gate",
    "compute_quenched_ema_rate",
    "entangle_purity_bounded_mps_sites",
    "lerp_u1_aligned_complex_rays_",
    "modulate_site_tensor_cayley_unitary",
    "nudge_unigram_bias_from_zipf_warmup_",
    "resolve_h3_readout_log_prior",
]
