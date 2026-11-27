r"""Smart Sparse Hard-Block Block-Diffusion Helpers (`Wave 96` / `EXPERIMENT_PLAN_116.md` M3).

When to Use This Building Block:
- Compose these pure, top-level, `0`-forbidden-op (`0` `exp`/`softmax`/`tanh`/`relu`/`clamp_min`),
  `0`-`.item()`, `<= 8`-arg helpers with `Wave96QuantumSpeedrunGPT` and
  `wave96_sparse_bd_attn` for Milestone M3 Smart Block-Diffusion training, `t = 0.90`
  denoising NLL evaluation, and `s = 8` KV-cached parallel decoding benchmarks:
  1. `sample_middle_band_timesteps`: Algebraic logit-normal sampler concentrating `t` in
     `[0.35, 0.75]` (`0` `exp`/`sigmoid`, block-constant per `block_size`).
  2. `compute_reducible_ar_surprise`: Detached clean-`x_0` AR surprise with 1-token causal
     shift, post-`<BOS>` reset, online `ema_tok_counts` unigram baseline subtraction, cap `6.0`,
     and uniform floor `0.15` (`0` `.item()`, `0` `exp`).
  3. `build_sparse_bd_canvas`: Selects top `k_hard = round(canvas_ratio * n_blk)` hardest
     blocks (`1.25xL–1.50xL`), constructs non-leaking `pos_offsets`, clean-gathered
     `base_doc_ids`, and slot-isolated `wy_doc_ids` for `Compact-WY`.
  4. `run_sparse_joint_step`: Executes clean `x_0` + packed `z_t` sparse joint trunk and
     masked-only NELBO Born-POVM readout loss.
  5. `eval_bd_denoising_nll_t090` & `benchmark_wave96_kv_cached_decode`: Fair `t = 0.90`
     full-sequence denoising NLL and `s = 8` vs `s = 1` KV-cached decoding benchmark.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from typing import Any

import torch
from torch import Tensor

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_BD_SURPRISE_CAP: float = 6.0
WAVE96_BD_SURPRISE_FLOOR: float = 0.15
WAVE96_BD_HARD_BLOCK_RATIO: float = 0.375
WAVE96_BD_T_BAND_MIN: float = 0.35
WAVE96_BD_T_BAND_MAX: float = 0.75
WAVE96_BD_T_LOGIT_STD: float = 0.80
WAVE96_BD_T_MIDDLE_MIX: float = 0.80
WAVE96_BD_NELBO_FLOOR: float = 0.10
WAVE96_BD_MASK_PROB_MIN: float = 0.05
WAVE96_BD_MASK_PROB_MAX: float = 0.95
WAVE96_BD_UNIFORM_T_MIN: float = 0.05
WAVE96_BD_UNIFORM_T_MAX: float = 0.95
WAVE96_BD_EVAL_T_DEFAULT: float = 0.90
WAVE96_BD_DECODE_STEPS_DEFAULT: int = 8
WAVE96_BD_DECODE_PROMPT_TOKENS: int = 64
WAVE96_BD_DECODE_NEW_TOKENS: int = 64


@dataclass(frozen=True)
class Wave96SparseBDSpec:
    """Configuration bundle for `run_sparse_joint_step` (`<= 8` fields, Rule 2)."""

    block_size: int = 16
    canvas_ratio: float = WAVE96_BD_HARD_BLOCK_RATIO
    arm: str = "absorbing_mask"
    use_nelbo_weight: bool = True
    surprise_mode: str = "reducible"
    t_sampler_mode: str = "middle_band"
    ar_loss_weight: float = 1.0
    bd_loss_weight: float = 0.5


@dataclass(frozen=True)
class Wave96SparseBDCanvas:
    """Packed sparse `[x_0 || z_t]` inputs, masks, positions, and targets for 1 step."""

    x0_ids: Tensor
    zt_ids: Tensor
    t_noisy: Tensor
    pos_offsets: Tensor
    z_block_orig_idx: Tensor
    base_doc_ids: Tensor
    wy_doc_ids: Tensor
    bd_targets: Tensor
    bd_weights: Tensor
    canvas_len: int
    k_hard: int
    corrupt_frac: Tensor
    mean_t: Tensor


def sample_middle_band_timesteps(
    batch_size: int,
    seq_len: int,
    block_size: int = 16,
    device: torch.device | str | None = None,
    band_min: float = WAVE96_BD_T_BAND_MIN,
    band_max: float = WAVE96_BD_T_BAND_MAX,
    logit_std: float = WAVE96_BD_T_LOGIT_STD,
) -> Tensor:
    """Sample block-constant `t` concentrated `~89%` in `[0.35, 0.75]` with `[0.05, 0.95]` tail support."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    blk = max(1, int(block_size))
    n_blk = max(1, math.ceil(float(seq_len) / float(blk)))
    u = torch.randn((int(batch_size), n_blk), device=dev, dtype=torch.float32) * float(logit_std)
    sig_alg = 0.5 * (1.0 + u * torch.rsqrt(1.0 + u * u))
    t_mid = float(band_min) + (float(band_max) - float(band_min)) * sig_alg
    t_tail = WAVE96_BD_UNIFORM_T_MIN + (WAVE96_BD_UNIFORM_T_MAX - WAVE96_BD_UNIFORM_T_MIN) * torch.rand(
        (int(batch_size), n_blk), device=dev, dtype=torch.float32
    )
    use_mid = torch.rand((int(batch_size), n_blk), device=dev, dtype=torch.float32) < WAVE96_BD_T_MIDDLE_MIX
    t_b = torch.where(use_mid, t_mid, t_tail)
    return t_b.repeat_interleave(blk, dim=1)[:, : int(seq_len)]


def sample_uniform_bd_timesteps(
    batch_size: int,
    seq_len: int,
    block_size: int = 16,
    device: torch.device | str | None = None,
    t_min: float = WAVE96_BD_UNIFORM_T_MIN,
    t_max: float = WAVE96_BD_UNIFORM_T_MAX,
) -> Tensor:
    """Sample block-constant uniform `t ~ U(t_min, t_max)` for baseline ablation comparison."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    blk = max(1, int(block_size))
    n_blk = max(1, math.ceil(float(seq_len) / float(blk)))
    t_b = float(t_min) + (float(t_max) - float(t_min)) * torch.rand((int(batch_size), n_blk), device=dev, dtype=torch.float32)
    return t_b.repeat_interleave(blk, dim=1)[:, : int(seq_len)]


@torch.no_grad()
def compute_reducible_ar_surprise(
    model: Any,
    x0_ids: Tensor,
    y_ar: Tensor,
    surprise_scores: Tensor | None = None,
    cap: float = WAVE96_BD_SURPRISE_CAP,
    floor: float = WAVE96_BD_SURPRISE_FLOOR,
    surprise_mode: str = "reducible",
) -> Tensor:
    """Compute detached capped/reducible AR surprise `(B, L)` (`0` `exp`, `0` `.item()`)."""
    zero = x0_ids.new_zeros((), dtype=torch.float32)
    if surprise_scores is not None:
        s_det = surprise_scores.detach().float()
        return torch.minimum(torch.maximum(s_det, zero + float(floor)), zero + float(cap) + float(floor))
    if surprise_mode == "uniform":
        return torch.ones(x0_ids.shape, device=x0_ids.device, dtype=torch.float32)

    dev = x0_ids.device
    was_train = bool(model.training)
    model.eval()
    try:
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_clean = model.forward_features(x0_ids)
            loss_tok = model.readout.per_token_nll_detached(h_clean, y_ar, read_in=model.read_in)
    finally:
        if was_train:
            model.train()

    s_tok = torch.zeros_like(loss_tok)
    if x0_ids.size(1) > 1:
        s_tok[:, 1:] = torch.where(
            x0_ids[:, :-1] == int(model.bos_token_id),
            zero,
            loss_tok[:, :-1],
        )

    if surprise_mode == "capped":
        s_raw = torch.maximum(s_tok, zero)
    else:
        v_valid = int(model.cfg.valid_vocab_size)
        counts = model.readout.zipf_tracker.ema_tok_counts.to(device=dev, dtype=torch.float32)[:v_valid]
        eps_t = counts.new_full((), 1.0e-12)
        p_uni = counts / torch.maximum(counts.sum(), eps_t)
        x_safe = torch.minimum(
            torch.maximum(x0_ids.long(), x0_ids.new_zeros(())),
            x0_ids.new_full((), v_valid - 1),
        )
        uni_nll = -torch.log(torch.maximum(p_uni[x_safe], eps_t))
        s_raw = torch.maximum(s_tok - uni_nll, zero)

    s_cap = torch.minimum(s_raw, zero + float(cap))
    mean_s = torch.maximum(s_cap.mean(dim=-1, keepdim=True), zero + 1.0e-6)
    s_norm = s_cap / mean_s
    return (1.0 - float(floor)) * s_norm + float(floor)


def build_sparse_bd_canvas(
    x0_ids: Tensor,
    surprise_tilde: Tensor,
    cfg_meta: tuple[int, float, int, int, int],
    t_sampler: Callable[[tuple[int, ...]], Tensor] | None = None,
    arm: str = "absorbing_mask",
    use_nelbo_weight: bool = True,
    t_sampler_mode: str = "middle_band",
) -> Wave96SparseBDCanvas:
    """Select top hardest blocks and build isolated `[x_0 || z_t]` sparse canvas (`<= 8` args)."""
    block_size, canvas_ratio, bos_id, mask_id, valid_vocab = cfg_meta
    bsz, seq_len = x0_ids.shape
    blk = int(block_size)
    if seq_len < blk or seq_len % blk != 0:
        raise ValueError(f"seq_len ({seq_len}) must be a positive multiple of block_size ({blk})")

    dev = x0_ids.device
    n_blk = seq_len // blk
    k_hard = max(1, min(n_blk, round(float(canvas_ratio) * float(n_blk))))

    blk_scores = surprise_tilde.reshape(bsz, n_blk, blk).mean(dim=-1)
    _, top_idx = torch.topk(blk_scores, k=k_hard, dim=-1, largest=True, sorted=True)
    z_block_orig_idx, _ = torch.sort(top_idx, dim=-1)

    blk_off = torch.arange(blk, device=dev, dtype=torch.long).view(1, 1, blk)
    z_pos_flat = (z_block_orig_idx.unsqueeze(-1) * blk + blk_off).reshape(bsz, k_hard * blk)
    x0_z_3d = x0_ids.gather(1, z_pos_flat).view(bsz, k_hard, blk)
    s_z_3d = surprise_tilde.gather(1, z_pos_flat).view(bsz, k_hard, blk)

    if t_sampler is not None:
        t_raw = t_sampler((bsz, k_hard)).to(device=dev, dtype=torch.float32)
        if t_raw.ndim == 2 and t_raw.size(1) == k_hard * blk:
            t_blk = t_raw.view(bsz, k_hard, blk).mean(dim=-1)
        else:
            t_blk = t_raw.reshape(bsz, k_hard)
    elif t_sampler_mode == "uniform":
        t_blk = sample_uniform_bd_timesteps(bsz, k_hard * blk, block_size=blk, device=dev)[:, ::blk]
    else:
        t_blk = sample_middle_band_timesteps(bsz, k_hard * blk, block_size=blk, device=dev)[:, ::blk]

    t_tok_z = t_blk.unsqueeze(-1).expand(bsz, k_hard, blk).reshape(bsz, k_hard * blk)
    s_blk_mean = torch.maximum(s_z_3d.mean(dim=-1, keepdim=True), s_z_3d.new_full((), 1.0e-6))
    p_raw = t_blk.unsqueeze(-1) * (s_z_3d / s_blk_mean)
    p_mask = torch.minimum(
        torch.maximum(p_raw, p_raw.new_full((), WAVE96_BD_MASK_PROB_MIN)),
        p_raw.new_full((), WAVE96_BD_MASK_PROB_MAX),
    )
    is_corrupt = torch.rand_like(p_mask) < p_mask

    if arm == "absorbing_mask":
        zt_3d = torch.where(is_corrupt, x0_z_3d.new_full((), int(mask_id)), x0_z_3d)
    else:
        r_tok = torch.randint(0, int(valid_vocab), x0_z_3d.shape, device=dev, dtype=x0_z_3d.dtype)
        zt_3d = torch.where(is_corrupt, r_tok, x0_z_3d)

    zt_ids = zt_3d.reshape(bsz, k_hard * blk)
    x0_z_flat = x0_z_3d.reshape(bsz, k_hard * blk)
    corrupt_flat = is_corrupt.reshape(bsz, k_hard * blk)
    bd_targets = torch.where(corrupt_flat, x0_z_flat, x0_z_flat.new_full((), -100))

    if use_nelbo_weight:
        bd_weights = 1.0 / torch.maximum(t_tok_z, t_tok_z.new_full((), WAVE96_BD_NELBO_FLOOR))
    else:
        bd_weights = torch.ones_like(t_tok_z)

    base_doc_0 = (x0_ids == int(bos_id)).to(torch.int64).cumsum(dim=1)
    z_base_doc = base_doc_0.gather(1, z_pos_flat)
    base_doc_ids = torch.cat((base_doc_0, z_base_doc), dim=1)

    slot_ids = (
        torch.arange(k_hard, device=dev, dtype=torch.int64)
        .view(1, k_hard, 1)
        .expand(bsz, k_hard, blk)
        .reshape(bsz, k_hard * blk)
    )
    wy_doc_ids = torch.cat((base_doc_0 * (k_hard + 1), z_base_doc * (k_hard + 1) + 1 + slot_ids), dim=1)
    pos_x0 = torch.arange(seq_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, seq_len)
    pos_offsets = torch.cat((pos_x0, z_pos_flat), dim=1)

    return Wave96SparseBDCanvas(
        x0_ids=x0_ids,
        zt_ids=zt_ids,
        t_noisy=t_tok_z,
        pos_offsets=pos_offsets,
        z_block_orig_idx=z_block_orig_idx,
        base_doc_ids=base_doc_ids,
        wy_doc_ids=wy_doc_ids,
        bd_targets=bd_targets,
        bd_weights=bd_weights,
        canvas_len=seq_len + k_hard * blk,
        k_hard=k_hard,
        corrupt_frac=corrupt_flat.float().mean().detach(),
        mean_t=t_blk.mean().detach(),
    )


def run_sparse_joint_step(
    model: Any,
    x0_ids: Tensor,
    surprise_scores: Tensor | None = None,
    y_ar: Tensor | None = None,
    spec: Wave96SparseBDSpec | None = None,
    t_sampler: Callable[[tuple[int, ...]], Tensor] | None = None,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Run detached AR-surprise scoring, sparse canvas packing, and Joint AR+BD loss (`<= 8` args)."""
    s_cfg = spec if spec is not None else Wave96SparseBDSpec()
    bsz, seq_len = x0_ids.shape
    eff_y_ar = (
        y_ar
        if y_ar is not None
        else torch.cat((x0_ids[:, 1:], x0_ids.new_full((bsz, 1), -100)), dim=1)
    )
    surprise_tilde = compute_reducible_ar_surprise(
        model,
        x0_ids,
        eff_y_ar,
        surprise_scores=surprise_scores,
        surprise_mode=s_cfg.surprise_mode,
    )
    cfg_meta = (
        int(s_cfg.block_size),
        float(s_cfg.canvas_ratio),
        int(model.bos_token_id),
        int(model.cfg.mask_token_id),
        int(model.cfg.valid_vocab_size),
    )
    canvas = build_sparse_bd_canvas(
        x0_ids,
        surprise_tilde,
        cfg_meta,
        t_sampler=t_sampler,
        arm=s_cfg.arm,
        use_nelbo_weight=s_cfg.use_nelbo_weight,
        t_sampler_mode=s_cfg.t_sampler_mode,
    )
    h_joint = model._run_sparse_joint_trunk(
        canvas.x0_ids,
        canvas.zt_ids,
        canvas.t_noisy,
        canvas.pos_offsets,
        canvas.z_block_orig_idx,
        canvas.base_doc_ids,
        canvas.wy_doc_ids,
        int(s_cfg.block_size),
    )
    h_ar = h_joint[:, :seq_len]
    h_bd = h_joint[:, seq_len:]
    loss_ar = model.readout.forward_loss(
        h_ar, eff_y_ar, read_in=model.read_in, use_triton_ce=model.cfg.use_triton_ce
    )
    loss_bd = model.readout.forward_loss(
        h_bd,
        canvas.bd_targets,
        read_in=model.read_in,
        ignore_index=-100,
        token_weights=canvas.bd_weights,
        use_triton_ce=model.cfg.use_triton_ce,
    )
    diag = {
        "canvas_len": int(canvas.canvas_len),
        "total_len": int(canvas.canvas_len),
        "base_seq_len": int(seq_len),
        "k_hard": int(canvas.k_hard),
        "block_size": int(s_cfg.block_size),
        "canvas_ratio": float(s_cfg.canvas_ratio),
        "corrupt_frac": canvas.corrupt_frac,
        "mean_t": canvas.mean_t,
        "ar_loss": loss_ar.detach(),
        "bd_loss": loss_bd.detach(),
    }
    return loss_ar, loss_bd, diag


@torch.no_grad()
def eval_bd_denoising_nll_t090(
    model: Any,
    eval_pack: tuple[Tensor, Tensor],
    arm: str = "absorbing_mask",
    block_size: int = 16,
    eval_seqs: int = 16,
    t_eval: float = WAVE96_BD_EVAL_T_DEFAULT,
) -> dict[str, float]:
    """Evaluate fair uniform `t = 0.90` denoising NLL & top-1 over valid `50,257` vocab (`<= 8` args)."""
    was_train = bool(model.training)
    model.eval()
    model.prepare_eval_cache()
    dev = next(model.parameters()).device
    x_all, _ = eval_pack
    n_seq = min(int(eval_seqs), int(x_all.size(0)))
    gen = torch.Generator(device=dev).manual_seed(2026)

    tot_nll = 0.0
    tot_ok = 0.0
    tot_tok = 0
    blk = int(block_size)
    v_valid = int(model.cfg.valid_vocab_size)
    mask_id = int(model.cfg.mask_token_id)
    bos_id = int(model.bos_token_id)

    try:
        for i in range(0, n_seq, 4):
            xb = x_all[i : min(n_seq, i + 4)].to(dev, dtype=torch.long)
            bsz, seq_l = xb.shape
            n_blk = seq_l // blk
            eff_l = n_blk * blk
            xb = xb[:, :eff_l]
            u = torch.rand((bsz, eff_l), generator=gen, device=dev, dtype=torch.float32)
            is_c = u < float(t_eval)
            if arm == "absorbing_mask":
                zt = torch.where(is_c, xb.new_full((), mask_id), xb)
            else:
                r_tok = torch.randint(0, v_valid, xb.shape, generator=gen, device=dev, dtype=xb.dtype)
                zt = torch.where(is_c, r_tok, xb)
            tgt = torch.where(is_c, xb, xb.new_full((), -100))

            t_tok = torch.full((bsz, eff_l), float(t_eval), device=dev, dtype=torch.float32)
            pos_x0 = torch.arange(eff_l, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, eff_l)
            pos_offsets = torch.cat((pos_x0, pos_x0), dim=1)
            z_idx = torch.arange(n_blk, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, n_blk)
            base_doc_0 = (xb == bos_id).to(torch.int64).cumsum(dim=1)
            base_doc_ids = torch.cat((base_doc_0, base_doc_0), dim=1)
            slot_ids = (
                torch.arange(n_blk, device=dev, dtype=torch.int64)
                .view(1, n_blk, 1)
                .expand(bsz, n_blk, blk)
                .reshape(bsz, eff_l)
            )
            wy_doc_ids = torch.cat((base_doc_0 * (n_blk + 1), base_doc_0 * (n_blk + 1) + 1 + slot_ids), dim=1)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                h_2l = model._run_sparse_joint_trunk_eager(
                    xb, zt, t_tok, pos_offsets, z_idx, base_doc_ids, wy_doc_ids, blk
                )
                h_bd = h_2l[:, eff_l:]
            nll_c, ok_c, cnt_c = model.eval_chunked_logits_loss_top1(h_bd, tgt)
            tot_nll += nll_c
            tot_ok += ok_c
            tot_tok += cnt_c
    finally:
        if was_train:
            model.train()

    nll = tot_nll / float(max(1, tot_tok))
    return {
        "t_eval": float(t_eval),
        "block_size": blk,
        "denoising_nll": round(nll, 6),
        "denoising_ppl": round(math.exp(min(20.0, nll)), 4),
        "denoising_top1_acc": round(100.0 * tot_ok / float(max(1, tot_tok)), 4),
        "scored_corrupt_tokens": float(tot_tok),
    }


@torch.no_grad()
def benchmark_wave96_kv_cached_decode(
    model: Any,
    prompt_tokens: Tensor,
    arm: str = "absorbing_mask",
    block_size: int = 16,
    decode_steps: int = WAVE96_BD_DECODE_STEPS_DEFAULT,
    new_tokens: int = WAVE96_BD_DECODE_NEW_TOKENS,
    prompt_len: int = WAVE96_BD_DECODE_PROMPT_TOKENS,
) -> dict[str, Any]:
    """Measure KV-cached `s = 8` parallel block decoding vs sequential AR (`<= 8` args)."""
    was_train = bool(model.training)
    model.eval()
    dev = next(model.parameters()).device
    p_len = min(int(prompt_len), int(prompt_tokens.size(1)))
    prompt = prompt_tokens[:1, :p_len].to(dev, dtype=torch.long)
    blk = max(1, int(block_size))
    n_blks = max(1, int(new_tokens) // blk)
    eff_new = n_blks * blk

    try:
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            _ = model.generate_ar_kv_cached(prompt, max_new_tokens=min(8, eff_new))
            _ = model.generate_parallel_blocks_kv_cached(
                prompt, num_blocks=1, block_size=blk, decode_steps=int(decode_steps), arm=arm
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            t0 = time.perf_counter()
            ar_seq = model.generate_ar_kv_cached(prompt, max_new_tokens=eff_new)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_ar = max(1.0e-6, time.perf_counter() - t0)

            t1 = time.perf_counter()
            bd_seq = model.generate_parallel_blocks_kv_cached(
                prompt, num_blocks=n_blks, block_size=blk, decode_steps=int(decode_steps), arm=arm
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_bd = max(1.0e-6, time.perf_counter() - t1)
    finally:
        if was_train:
            model.train()

    ar_tps = float(eff_new) / dt_ar
    bd_tps = float(eff_new) / dt_bd
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        s_prompt = enc.decode(prompt[0].tolist())
        s_ar = enc.decode(ar_seq[0, p_len:].tolist())
        s_bd = enc.decode(bd_seq[0, p_len:].tolist())
    except Exception:
        s_prompt = str(prompt[0, :16].tolist())
        s_ar = str(ar_seq[0, p_len : p_len + 24].tolist())
        s_bd = str(bd_seq[0, p_len : p_len + 24].tolist())

    return {
        "prompt_len": int(p_len),
        "new_tokens": int(eff_new),
        "block_size": blk,
        "decode_steps": int(decode_steps),
        "ar_wall_s": round(dt_ar, 4),
        "ar_tok_per_s": round(ar_tps, 2),
        "parallel_bd_wall_s": round(dt_bd, 4),
        "parallel_bd_tok_per_s": round(bd_tps, 2),
        "speedup_vs_ar": round(bd_tps / max(1.0e-6, ar_tps), 3),
        "sample_prompt": s_prompt,
        "sample_ar": s_ar,
        "sample_parallel_bd": s_bd,
    }


__all__ = [
    "WAVE96_BD_DECODE_NEW_TOKENS",
    "WAVE96_BD_DECODE_PROMPT_TOKENS",
    "WAVE96_BD_DECODE_STEPS_DEFAULT",
    "WAVE96_BD_EVAL_T_DEFAULT",
    "WAVE96_BD_HARD_BLOCK_RATIO",
    "WAVE96_BD_MASK_PROB_MAX",
    "WAVE96_BD_MASK_PROB_MIN",
    "WAVE96_BD_NELBO_FLOOR",
    "WAVE96_BD_SURPRISE_CAP",
    "WAVE96_BD_SURPRISE_FLOOR",
    "WAVE96_BD_T_BAND_MAX",
    "WAVE96_BD_T_BAND_MIN",
    "WAVE96_BD_T_LOGIT_STD",
    "WAVE96_BD_T_MIDDLE_MIX",
    "WAVE96_BD_UNIFORM_T_MAX",
    "WAVE96_BD_UNIFORM_T_MIN",
    "Wave96SparseBDCanvas",
    "Wave96SparseBDSpec",
    "benchmark_wave96_kv_cached_decode",
    "build_sparse_bd_canvas",
    "compute_reducible_ar_surprise",
    "eval_bd_denoising_nll_t090",
    "run_sparse_joint_step",
    "sample_middle_band_timesteps",
    "sample_uniform_bd_timesteps",
]
