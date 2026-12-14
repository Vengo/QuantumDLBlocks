#!/usr/bin/env python3
"""Gate 1 (`R2`): Fast `T = 2048` Noisy-MQAR Diagnostic — Softmax Control vs. Option 2.6 (`pure_quantum`).

When to Use This Script:
- Validate associative recall at `T = 2048` (`16` needle `(key, value)` pairs, `V = 512`, `1,000` steps)
  on two matched `6L x 512, H = 8` arms in the exact same script:
  - `--arm softmax`: Standard Pre-RMSNorm RoPE SwiGLU Softmax Transformer control (harness gate `>= 95%` Top-1).
  - `--arm option26`: Option 2.6 `[K, K, K, A, K, A]` (`r = 2`, `pure_quantum`, `p = 3` algebraic ramp,
    `conv4`, `GDN-2`, `tau_h = -0.05`, `beta_h = 4.0`, `10x` `tau_h`/`beta_h` LR, flat `S2` readout at `V = 512`).
- Logs Top-1 accuracy, validation CE on query positions, exact needle SNR margin & needle attention
  weight on `L3`/`L5` attention layers, learned `tau_h`/`beta_h`, and per-layer `EffRank`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.option26_calibration import query_gpu_power_limit_w  # noqa: E402
from qdlblocks.layers.option25_purified_highway import alg_ramp  # noqa: E402
from qdlblocks.layers.option26_highway import (  # noqa: E402
    Option26AsymmetricBlock,
    Option26TracelessBornAttentionLayer,
)
from qdlblocks.layers.option26_homodyne_plus import Option26R1HomodynePlusReadout  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    Option26HighwayGPT,
    Option26OptimizerConfig,
    build_option26_optimizer,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
MQAR_VOCAB_SIZE: int = 512
MQAR_BOS_ID: int = 0
MQAR_KEY_START: int = 1
MQAR_KEY_END: int = 129
MQAR_VAL_START: int = 129
MQAR_VAL_END: int = 257
MQAR_DIST_START: int = 257
MQAR_SEQ_LEN: int = 2048
MQAR_NUM_NEEDLES: int = 16
MQAR_IGNORE_INDEX: int = -100
MQAR_NUM_LAYERS: int = 6
MQAR_D_MODEL: int = 512
MQAR_NUM_HEADS: int = 8
MQAR_DEFAULT_STEPS: int = 1000
MQAR_DEFAULT_BATCH: int = 8
MQAR_EVAL_SEQS: int = 64
MQAR_SEED: int = 1337


def generate_noisy_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_needles: int,
    rng: torch.Generator,
    device: torch.device,
    kv_placement: str = "random",
    single_distractor: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate `T=2048` Noisy-MQAR `(x, y, needle_pos, query_pos)` with `16` needles and `V=512`."""
    half = seq_len // 2
    if single_distractor:
        x = torch.full((batch_size, seq_len), MQAR_DIST_START, dtype=torch.long)
    else:
        x = torch.randint(MQAR_DIST_START, MQAR_VOCAB_SIZE, (batch_size, seq_len), generator=rng, dtype=torch.long)
    x[:, 0] = MQAR_BOS_ID
    y = torch.full((batch_size, seq_len), MQAR_IGNORE_INDEX, dtype=torch.long)
    needle_pos = torch.empty((batch_size, num_needles), dtype=torch.long)
    query_pos = torch.empty((batch_size, num_needles), dtype=torch.long)

    n_key_pool = MQAR_KEY_END - MQAR_KEY_START
    n_val_pool = MQAR_VAL_END - MQAR_VAL_START
    n_slots_first = (half - 4) // 2
    n_slots_second = (seq_len - half - 2) // 2

    for b in range(batch_size):
        keys = torch.randperm(n_key_pool, generator=rng)[:num_needles] + MQAR_KEY_START
        vals = torch.randperm(n_val_pool, generator=rng)[:num_needles] + MQAR_VAL_START
        if kv_placement == "prefix":
            p_slots = torch.arange(num_needles, dtype=torch.long) * 2 + 1
            q_slots = torch.randperm((seq_len - 2 * num_needles - 4) // 2, generator=rng)[:num_needles] * 2 + (2 * num_needles + 2)
        else:
            p_slots = torch.randperm(n_slots_first, generator=rng)[:num_needles] * 2 + 2
            q_slots = torch.randperm(n_slots_second, generator=rng)[:num_needles] * 2 + half
        q_order = torch.randperm(num_needles, generator=rng)
        for i in range(num_needles):
            p = int(p_slots[i].item())
            x[b, p] = keys[i]
            x[b, p + 1] = vals[i]
            needle_pos[b, i] = p
        for j in range(num_needles):
            idx_n = int(q_order[j].item())
            q = int(q_slots[j].item())
            x[b, q] = keys[idx_n]
            y[b, q] = vals[idx_n]
            query_pos[b, idx_n] = q

    return x.to(device), y.to(device), needle_pos.to(device), query_pos.to(device)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def _apply_real_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class _SoftmaxTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_mult: float = 2.667) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model) // int(num_heads)
        self.n1 = _RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = _RMSNorm(d_model)
        d_hid = ((int(round(d_model * mlp_mult)) + 63) // 64) * 64
        self.w_gate_up = nn.Linear(d_model, 2 * d_hid, bias=False)
        self.w_down = nn.Linear(d_hid, d_model, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seq_t, d_m = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(bsz, seq_t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = _apply_real_rope(q.float(), cos, sin).to(h.dtype)
        k = _apply_real_rope(k.float(), cos, sin).to(h.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn_out.transpose(1, 2).contiguous().view(bsz, seq_t, d_m))
        g, u = self.w_gate_up(self.n2(x)).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)


class SoftmaxControlGPT(nn.Module):
    """Standard `6L x 512, H = 8` Pre-RMSNorm RoPE SwiGLU Softmax Transformer control."""

    def __init__(
        self,
        vocab_size: int = MQAR_VOCAB_SIZE,
        num_layers: int = MQAR_NUM_LAYERS,
        d_model: int = MQAR_D_MODEL,
        num_heads: int = MQAR_NUM_HEADS,
        max_seq_len: int = MQAR_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head_dim = int(d_model) // int(num_heads)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_SoftmaxTransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.norm_f = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim)))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", torch.cos(ang).view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang).view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)

    def forward_logits(self, idx: Tensor) -> Tensor:
        seq_t = int(idx.size(1))
        x = self.embed(idx)
        cos = self.rope_cos[:, :, :seq_t]
        sin = self.rope_sin[:, :, :seq_t]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.lm_head(self.norm_f(x))


@torch.no_grad()
def inspect_opt26_needle_snr(
    model: Option26HighwayGPT,
    x_eval: Tensor,
    needle_pos: Tensor,
    query_pos: Tensor,
) -> dict[str, dict[str, float]]:
    """Measure exact centered score `S_tilde` needle SNR margin and needle attention weight on `L3`/`L5`."""
    was_train = bool(model.training)
    model.eval()
    doc_ids = model._compute_doc_ids(x_eval)
    x = model.embed(x_eval)
    bsz, seq_t = x_eval.shape
    out: dict[str, dict[str, float]] = {}
    try:
        for i, blk in enumerate(model.blocks):
            assert isinstance(blk, Option26AsymmetricBlock)
            if isinstance(blk.mixer, Option26TracelessBornAttentionLayer):
                ket_m, _ = blk.mixer_highway.pre_sublayer(x)
                attn = blk.mixer
                n_h, d_h = attn.num_heads, attn.head_dim
                qr_rot, qi_rot, kr_rot, ki_rot, _, _ = attn._project_qkv_rotated(ket_m, doc_ids)
                qr_f, qi_f = qr_rot.float(), qi_rot.float()
                kr_f, ki_f = kr_rot.float(), ki_rot.float()
                tau_h = attn.get_tau_h().float()
                beta_h = attn.get_beta_h().float()
                pwr = int(getattr(attn.strategy, "attn_ramp_power", 3))
                snr_margins, needle_wts = [], []
                for b in range(bsz):
                    qs = query_pos[b]  # (16,)
                    ns = needle_pos[b]  # (16,)
                    q_br = qr_f[b, :, qs, :]  # (H, 16, d_h)
                    q_bi = qi_f[b, :, qs, :]
                    k_br = kr_f[b]  # (H, T, d_h)
                    k_bi = ki_f[b]
                    ov_re = torch.matmul(q_br, k_br.transpose(-1, -2)) + torch.matmul(q_bi, k_bi.transpose(-1, -2))
                    ov_im = torch.matmul(q_bi, k_br.transpose(-1, -2)) - torch.matmul(q_br, k_bi.transpose(-1, -2))
                    s_tilde = ov_re.square() + ov_im.square() - (1.0 / float(d_h))
                    t_ar = torch.arange(seq_t, device=x_eval.device).view(1, 1, seq_t)
                    causal = t_ar <= qs.view(1, -1, 1)
                    raw_u = beta_h.view(n_h, 1, 1) * (s_tilde - tau_h.view(n_h, 1, 1))
                    r = alg_ramp(raw_u, 1.0e-4)
                    w_un = (r * r * r) if pwr == 3 else (r * r)
                    w_un = torch.where(causal, w_un, w_un.new_zeros(()))
                    w_norm = w_un / (w_un.sum(dim=-1, keepdim=True) + 1.0e-6)
                    for m_i in range(int(qs.numel())):
                        p_k = int(ns[m_i].item())
                        p_v = p_k + 1
                        s_ndl = torch.maximum(s_tilde[:, m_i, p_k], s_tilde[:, m_i, p_v])
                        s_dist = s_tilde[:, m_i, : int(qs[m_i].item()) + 1].mean(dim=-1)
                        w_ndl = w_norm[:, m_i, p_k] + w_norm[:, m_i, p_v]
                        snr_margins.append(float((s_ndl - s_dist).max().item()))
                        needle_wts.append(float(w_ndl.max().item()))
                out[f"layer_{i}_attn"] = {
                    "needle_snr_margin_best_head": round(sum(snr_margins) / max(1, len(snr_margins)), 5),
                    "needle_attn_weight_best_head": round(sum(needle_wts) / max(1, len(needle_wts)), 5),
                    "tau_min": round(float(tau_h.min().item()), 4),
                    "tau_max": round(float(tau_h.max().item()), 4),
                    "beta_min": round(float(beta_h.min().item()), 3),
                    "beta_max": round(float(beta_h.max().item()), 3),
                }
            x = blk(x, doc_ids)
    finally:
        if was_train:
            model.train()
    return out


def _lr_mult_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return 0.05 + 0.95 * (float(step) / float(max(1, warmup_steps)))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_mqar_arm(
    arm: str,
    steps: int = MQAR_DEFAULT_STEPS,
    batch_size: int = MQAR_DEFAULT_BATCH,
    seed: int = MQAR_SEED,
    json_out: Path | None = None,
    sm_lr: float = 1.5e-3,
    schedule: str = "flat",
    kv_placement: str = "prefix",
    single_distractor: bool = False,
) -> dict[str, Any]:
    """Train and evaluate either `softmax` control or `option26` on `T=2048` Noisy-MQAR."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(dev)

    eval_rng = torch.Generator().manual_seed(seed + 99991)
    train_rng = torch.Generator().manual_seed(seed + 17)
    x_eval, y_eval, npos_eval, qpos_eval = generate_noisy_mqar_batch(
        MQAR_EVAL_SEQS,
        MQAR_SEQ_LEN,
        MQAR_NUM_NEEDLES,
        eval_rng,
        dev,
        kv_placement=kv_placement,
        single_distractor=single_distractor,
    )

    warmup_steps = max(20, int(round(0.05 * steps)))
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    def _get_lr_m(step_i: int) -> float:
        if schedule == "flat":
            if step_i <= warmup_steps:
                return 0.05 + 0.95 * (float(step_i) / float(max(1, warmup_steps)))
            return 1.0
        return _lr_mult_cosine(step_i, steps, warmup_steps)

    if arm == "softmax":
        model_sm = SoftmaxControlGPT().to(dev)
        fwd_fn = torch.compile(model_sm.forward_logits, dynamic=False)
        opt_sm = torch.optim.AdamW(model_sm.parameters(), lr=float(sm_lr), betas=(0.9, 0.95), weight_decay=0.0)

        def _eval_sm() -> tuple[float, float]:
            model_sm.eval()
            tot_nll, tot_hit, tot_cnt = 0.0, 0, 0
            with torch.no_grad():
                for i0 in range(0, MQAR_EVAL_SEQS, min(batch_size, MQAR_EVAL_SEQS)):
                    xb, yb = x_eval[i0 : i0 + batch_size], y_eval[i0 : i0 + batch_size]
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        logits = fwd_fn(xb)
                    loss = F.cross_entropy(logits.reshape(-1, MQAR_VOCAB_SIZE).float(), yb.reshape(-1), ignore_index=MQAR_IGNORE_INDEX, reduction="sum")
                    valid = yb != MQAR_IGNORE_INDEX
                    tot_nll += float(loss.item())
                    tot_hit += int(((logits.argmax(dim=-1) == yb) & valid).sum().item())
                    tot_cnt += int(valid.sum().item())
            model_sm.train()
            return tot_nll / max(1, tot_cnt), 100.0 * float(tot_hit) / float(max(1, tot_cnt))

        for step in range(1, steps + 1):
            lr_m = _get_lr_m(step)
            for pg in opt_sm.param_groups:
                pg["lr"] = float(sm_lr) * lr_m
            xb, yb, _, _ = generate_noisy_mqar_batch(
                batch_size, MQAR_SEQ_LEN, MQAR_NUM_NEEDLES, train_rng, dev,
                kv_placement=kv_placement, single_distractor=single_distractor,
            )
            opt_sm.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                logits = fwd_fn(xb)
                loss = F.cross_entropy(logits.reshape(-1, MQAR_VOCAB_SIZE).float(), yb.reshape(-1), ignore_index=MQAR_IGNORE_INDEX)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_sm.parameters(), 1.0)
            opt_sm.step()
            if step in (1, 100, 250, 500, 750, steps):
                v_ce, v_top1 = _eval_sm()
                rec = {"step": step, "train_ce": round(float(loss.item()), 4), "eval_ce": round(v_ce, 4), "eval_top1_pct": round(v_top1, 2), "wall_s": round(time.perf_counter() - t0, 1)}
                history.append(rec)
                print(f"[MQAR softmax] step={step}/{steps} train_ce={rec['train_ce']:.4f} eval_ce={rec['eval_ce']:.4f} top1={rec['eval_top1_pct']:.2f}% wall={rec['wall_s']:.1f}s", flush=True)
        final_ce, final_top1 = _eval_sm()
        extra: dict[str, Any] = {}
    elif arm == "option26":
        cfg = Option26HighwayConfig(
            vocab_size=MQAR_VOCAB_SIZE,
            valid_vocab_size=MQAR_VOCAB_SIZE,
            bos_token_id=MQAR_BOS_ID,
            num_layers=MQAR_NUM_LAYERS,
            d_model=MQAR_D_MODEL,
            num_heads=MQAR_NUM_HEADS,
            rank=2,
            max_seq_len=MQAR_SEQ_LEN,
            mode="pure_quantum",
            attn_ramp_power=3,
            use_conv=True,
            readout_type="chunked_flat_born",
            use_grad_checkpoint=False,
        )
        model_q = Option26HighwayGPT(cfg)
        model_q.readout = Option26R1HomodynePlusReadout(
            d_model=MQAR_D_MODEL,
            num_heads=MQAR_NUM_HEADS,
            rank=2,
            valid_vocab_size=MQAR_VOCAB_SIZE,
            slice_tokens=2048,
            save_scores_bf16=True,
            quadrature_init=True,
        )
        model_q = model_q.to(dev)
        model_q.enable_compiled_blocks(dynamic=False)
        opt_q = build_option26_optimizer(model_q, Option26OptimizerConfig())

        def _eval_q() -> tuple[float, float]:
            model_q.eval()
            model_q.prepare_eval_cache()
            tot_nll, tot_hit, tot_cnt = 0.0, 0.0, 0
            with torch.no_grad():
                for i0 in range(0, MQAR_EVAL_SEQS, batch_size):
                    nll_s, h_s, c_s = model_q.evaluate_chunked_nll_and_top1(x_eval[i0 : i0 + batch_size], y_eval[i0 : i0 + batch_size])
                    tot_nll += nll_s
                    tot_hit += h_s
                    tot_cnt += c_s
            model_q.train()
            return tot_nll / max(1, tot_cnt), 100.0 * float(tot_hit) / float(max(1, tot_cnt))

        for step in range(1, steps + 1):
            lr_m = _get_lr_m(step)
            xb, yb, _, _ = generate_noisy_mqar_batch(
                batch_size, MQAR_SEQ_LEN, MQAR_NUM_NEEDLES, train_rng, dev,
                kv_placement=kv_placement, single_distractor=single_distractor,
            )
            model_q.train()
            model_q.invalidate_eval_cache()
            opt_q.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss, _ = model_q.forward_loss(xb, yb)
            loss.backward()
            opt_q.step(lr_mult=lr_m)
            if step in (1, 100, 250, 500, 750, steps):
                v_ce, v_top1 = _eval_q()
                tb = model_q.get_attention_tau_and_beta_range()
                rec = {
                    "step": step,
                    "train_ce": round(float(loss.item()), 4),
                    "eval_ce": round(v_ce, 4),
                    "eval_top1_pct": round(v_top1, 2),
                    "tau_beta": tb,
                    "wall_s": round(time.perf_counter() - t0, 1),
                }
                history.append(rec)
                print(
                    f"[MQAR option26] step={step}/{steps} train_ce={rec['train_ce']:.4f} eval_ce={rec['eval_ce']:.4f} "
                    f"top1={rec['eval_top1_pct']:.2f}% tau=[{tb['min_tau']:.3f},{tb['max_tau']:.3f}] "
                    f"beta=[{tb['min_beta']:.2f},{tb['max_beta']:.2f}] wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
        final_ce, final_top1 = _eval_q()
        snr_diag = inspect_opt26_needle_snr(model_q, x_eval[:16], npos_eval[:16], qpos_eval[:16])
        eff_rows = model_q.get_layer_purity_and_eff_rank(x_eval[:4])
        extra = {
            "needle_snr": snr_diag,
            "tau_beta_range": model_q.get_attention_tau_and_beta_range(),
            "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in eff_rows},
        }
    else:
        raise ValueError(f"Unknown arm={arm!r}")

    summary: dict[str, Any] = {
        "arm": arm,
        "seq_len": MQAR_SEQ_LEN,
        "num_needles": MQAR_NUM_NEEDLES,
        "vocab_size": MQAR_VOCAB_SIZE,
        "num_steps": int(steps),
        "batch_size": int(batch_size),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "gpu_power_limit_w": query_gpu_power_limit_w(dev),
        "final_eval_ce": round(final_ce, 6),
        "final_top1_pct": round(final_top1, 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "history": history,
        **extra,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 1 (R2): T=2048 Noisy-MQAR Diagnostic")
    p.add_argument("--arm", choices=["softmax", "option26"], required=True)
    p.add_argument("--steps", type=int, default=MQAR_DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=MQAR_DEFAULT_BATCH)
    p.add_argument("--seed", type=int, default=MQAR_SEED)
    p.add_argument("--sm-lr", type=float, default=1.5e-3)
    p.add_argument("--schedule", choices=["flat", "cosine"], default="flat")
    p.add_argument("--kv-placement", choices=["prefix", "random"], default="prefix")
    p.add_argument("--single-distractor", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()
    run_mqar_arm(
        arm=args.arm,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        json_out=Path(args.json_out) if args.json_out else None,
        sm_lr=float(args.sm_lr),
        schedule=args.schedule,
        kv_placement=args.kv_placement,
        single_distractor=bool(args.single_distractor),
    )


if __name__ == "__main__":
    main()
