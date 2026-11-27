"""Wave 80 Iso-Token Width/Context Sprints, Masked Probes, & `100M` WSD Runner (`EXPERIMENT_PLAN_100.md`).

Provenance & Mathematical Rationale
-----------------------------------
Orchestrates the `Wave 80` (`EXPERIMENT_PLAN_100.md`) empirical verification suite obeying Rules 1–9
of `docs/SCRIPT_BEST_PRACTICES.md`:

1. **`run_wave80_iso_token_scaling_sprint`**:
   - Trains `S0..S3` (`(d=256, T=512)`, `(d=256, T=1024)`, `(d=384, T=1024)`, `(d=512, T=1024)`) at an
     exact iso-token step budget (`W80_ISO_STEP_TOKENS = 16,384` tokens/step: `32 x 512` or `16 x 1024`
     with automatic `micro_batch=8, grad_accum=2` at $d=512$), evaluating each model both on its native
     context window and cross-evaluating `T=512` vs `T=1024` on the identical `16,384` Shard-0 tokens.
2. **`run_wave80_masked_induction_and_mqar_probes`**:
   - Evaluates context-invariant `raw_emb` copy kets on `50,257`-vocab Fuzzy Induction ($T \\in \\{64,
     128, 256\\}$) and `MQAR` ($K \\in \\{4, 8\\}$) using `train_masked_query_step` (`q_mask`) so
     `99.6%` uniform white-noise filler positions cannot suppress associative copy gating.
3. **`evaluate_wave80_chunked_official_shard0_validation` & `run_wave80_multishard_wsd_speedrun`**:
   - Streams `100,000,000` (`100M`, or arbitrary multi-shard budget) sequential `FineWeb` tokens under
     `WSD` `20%` linear cooldown, frees EMA shadow buffers prior to Official `10,485,760`-token Shard-0
     evaluation, and evaluates in `<= 4,096`-token vocabulary chunks with zero allocator retry spikes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_mechanistic_probes import (
    DualHorizonShadowEMATracker,
    evaluate_quick_ce_and_top1,
    fit_early_powerlaw_asymptote,
    generate_fuzzy_induction_batch,
    generate_mqar_batch,
)
from .architecture_xray_diagnostics import (
    FINEWEB_HEADER_INT32_COUNT,
    REPO_ROOT,
    SYNTHETIC_INDUCTION_SEQ_LENS,
    SYNTHETIC_MQAR_PAIR_COUNTS,
    SyntheticProbeConfig,
    TeacherReferenceProfile,
    compute_stratified_nat_gap_xray,
    load_fineweb_token_slice,
)
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .fused_bf16_four_compartment_baton_lab import (
    FINEWEB_TRAIN_SHARDS_300M,
    MultiShardFineWebStreamer,
)
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_flex_and_mtp_diagnostics import (
    audit_wave79_copy_and_schur_diagnostics,
    inspect_mtp_horizon_weights_and_rollout_cosines,
)
from .wave80_wide_longctx_schur_baton import (
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    Wave80ScaleVariantKind,
    Wave80WideAdapter,
    build_wave80_variant_adapter,
    get_wave80_scale_spec,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_100.md Section 3)
# ==============================================================================
W80_ISO_STEP_TOKENS: int = 16384
W80_CONFIRM_100M_TOKENS: int = 100_000_000
DEFAULT_W80_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave80"


@dataclass(frozen=True)
class Wave80SprintConfig:
    """Frozen configuration for iso-token (`16,384` tok/step) `S0..S3` sprints (`<= 8` fields, Rule 2)."""

    steps: int = 400
    eval_interval: int = 100
    seed: int = 1337
    wave_id: str = "W80"
    plan_id: str = "EXPERIMENT_PLAN_100"


@dataclass(frozen=True)
class Wave80SpeedrunConfig:
    """Frozen configuration for the `100M+` wide `T=1024` `WSD` speedrun (`<= 8` fields, Rule 2)."""

    target_tokens: int = W80_CONFIRM_100M_TOKENS
    eval_interval: int = 500
    seed: int = 1337
    wave_id: str = "W80"
    plan_id: str = "EXPERIMENT_PLAN_100"


def build_shard0_validation_packs(
    num_tokens: int = W80_ISO_STEP_TOKENS,
) -> dict[int, tuple[Tensor, Tensor]]:
    """Build matched `T=512` `(32, 512)` and `T=1024` `(16, 1024)` packs from the same Shard-0 slice."""
    raw = load_fineweb_token_slice("fineweb_val_000000.bin", num_tokens=int(num_tokens) + 1)
    packs: dict[int, tuple[Tensor, Tensor]] = {}
    for seq_t in (W80_BASE_SEQ_LEN, W80_LONG_SEQ_LEN):
        n_seq = max(1, int(num_tokens) // seq_t)
        span = n_seq * seq_t
        packs[seq_t] = (raw[:span].view(n_seq, seq_t), raw[1 : span + 1].view(n_seq, seq_t))
    return packs


def run_wave80_iso_token_scaling_sprint(
    variant: Wave80ScaleVariantKind,
    sprint_cfg: Wave80SprintConfig,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
) -> dict[str, Any]:
    """Run an iso-token (`16,384` tok/step) FineWeb Shard-1 sprint on `variant` (`<= 8` args)."""
    import gc

    spec = get_wave80_scale_spec(variant)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    adapter = build_wave80_variant_adapter(variant, device=device, seed=sprint_cfg.seed)
    p_info = adapter.parameter_breakdown()
    bsz = spec.effective_batch_size
    seq_len = spec.seq_len
    tokens_per_step = bsz * seq_len
    total_tokens = sprint_cfg.steps * tokens_per_step

    x_val, y_val = val_packs[seq_len]
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8
    train_tokens = load_fineweb_token_slice(
        "fineweb_train_000001.bin", num_tokens=total_tokens + seq_len + 8
    )

    run_key = f"{sprint_cfg.wave_id.lower()}_{variant.value}_{sprint_cfg.steps}s"
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id=sprint_cfg.wave_id,
        plan_id=sprint_cfg.plan_id,
        task_domain="fineweb_speedrun",
        hypothesis_intent=(
            f"Wave 80 iso-token ({total_tokens / 1e6:.2f}M tok @ {tokens_per_step} tok/step) "
            f"width x context scaling sprint for {adapter.label}."
        ),
        architecture_summary=(
            f"{adapter.label} ({p_info['total_params'] / 1e6:.2f}M total, "
            f"{p_info['trunk_params'] / 1e6:.2f}M trunk, mb={spec.micro_batch_size})"
        ),
        hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
        arch_family="wave80_wide_longctx_schur_baton",
        batch_size=bsz,
        seq_len=seq_len,
        total_steps=sprint_cfg.steps,
        target_tokens_M=round(total_tokens / 1e6, 4),
        params_M=round(float(p_info["total_params"]) / 1e6, 4),
        embed_dim=adapter.embed_dim,
        num_layers=adapter.num_layers,
        schedule="cosine_warmup_iso_token_sprint",
    )
    logger = StandardizedExperimentLogger(intent)
    ema_tracker = DualHorizonShadowEMATracker(adapter.model, shadow_device=device)

    step0_ce, step0_top1 = evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=eval_mb)
    checkpoints: list[dict[str, float]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_fast": 0.0,
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    if is_cuda:
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    compile_warmup_sec = 0.0

    for step in range(1, sprint_cfg.steps + 1):
        offset = (step - 1) * tokens_per_step
        span_slice = train_tokens[offset : offset + tokens_per_step + 1]
        xb = span_slice[:-1].view(bsz, seq_len).to(device)
        yb = span_slice[1:].view(bsz, seq_len).to(device)

        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss = adapter.train_step(xb, yb, step=step, total_steps=sprint_cfg.steps)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step <= 2 and adapter.wide_model._compiled_trunk_fn is not None:
            compile_warmup_sec += dt
        else:
            steady_sec += dt
            steady_toks += tokens_per_step
        ema_tracker.update(adapter.model)

        if step == 50 or step % sprint_cfg.eval_interval == 0 or step == sprint_cfg.steps:
            tok_m = (step * tokens_per_step) / 1.0e6
            cur_tok_s = (
                float(steady_toks) / steady_sec
                if steady_sec > 0.0
                else float(tokens_per_step) / max(1.0e-6, dt)
            )
            ema_stats = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_val, y_val, micro_batch=eval_mb
            )
            ema_stats["step"] = float(step)
            ema_stats["tokens_M"] = round(tok_m, 4)
            ema_stats["train_loss"] = round(tr_loss, 5)
            checkpoints.append(ema_stats)

            tflops = (6.0 * float(p_info["total_params"]) * float(step * tokens_per_step)) / 1.0e12
            lr_m = adapter._compute_lr_multiplier(step, sprint_cfg.steps)
            logger.log_step(step=step, train_ce=tr_loss, tok_per_s=cur_tok_s, lr_mult=lr_m)
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": tok_m,
                    "compute_tflops": tflops,
                    "tau_progress": float(step) / float(max(1, sprint_cfg.steps)),
                    "val_ce": min(ema_stats["hot_val_ce"], ema_stats["slow_ema_val_ce"]),
                    "top1_acc": ema_stats["hot_top1_acc"] * 100.0,
                    "tok_per_s": cur_tok_s,
                    "hot_val_ce": ema_stats["hot_val_ce"],
                    "fast_ema_val_ce": ema_stats["fast_ema_val_ce"],
                    "slow_ema_val_ce": ema_stats["slow_ema_val_ce"],
                    "thermal_gap_slow": ema_stats["thermal_gap_slow"],
                },
            )
            print(
                f"  [{variant.value} step {step:3d}/{sprint_cfg.steps}] {tok_m:5.2f}M tok | "
                f"{cur_tok_s:8,.1f} tok/s | Hot={ema_stats['hot_val_ce']:.4f} | "
                f"SlowEMA={ema_stats['slow_ema_val_ce']:.4f}",
                flush=True,
            )

    wall_sec = time.perf_counter() - t_start
    tok_per_s = (
        float(steady_toks) / steady_sec
        if steady_sec > 0.0
        else float(total_tokens) / max(1.0e-6, wall_sec)
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )

    final_ckpt = checkpoints[-1]
    if final_ckpt["slow_ema_val_ce"] < final_ckpt["hot_val_ce"]:
        with torch.no_grad():
            for name, p in adapter.model.named_parameters():
                if name in ema_tracker.slow_shadow:
                    p.copy_(ema_tracker.slow_shadow[name].to(device=p.device, dtype=p.dtype))

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        torch.cuda.empty_cache()

    x_t512, y_t512 = val_packs[W80_BASE_SEQ_LEN]
    x_t1024, y_t1024 = val_packs[W80_LONG_SEQ_LEN]
    eval_ce_t512, eval_top1_t512 = evaluate_quick_ce_and_top1(
        adapter, x_t512, y_t512, micro_batch=8
    )
    eval_ce_t1024, eval_top1_t1024 = evaluate_quick_ce_and_top1(
        adapter, x_t1024, y_t1024, micro_batch=4
    )

    xray = compute_stratified_nat_gap_xray(
        adapter,
        x_val,
        y_val,
        decile_map=decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    diag_b = 4 if seq_len >= W80_LONG_SEQ_LEN else 8
    copy_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_val[:diag_b], y_val[:diag_b], decile_map
    )
    routing_telem = adapter.wide_model.inspect_routing_telemetry_on_sample(x_val[:4].to(device))
    asymptote = fit_early_powerlaw_asymptote(
        [c["tokens_M"] for c in checkpoints if c["tokens_M"] > 0.0],
        [c["slow_ema_val_ce"] for c in checkpoints if c["tokens_M"] > 0.0],
    )
    best_ce = min(
        min(c["hot_val_ce"] for c in checkpoints),
        min(c["slow_ema_val_ce"] for c in checkpoints),
    )

    summary = {
        "run_key": run_key,
        "variant": variant.value,
        "label": adapter.label,
        "complex_dim": spec.complex_dim,
        "real_dim": 2 * spec.complex_dim,
        "num_layers": spec.num_layers,
        "seq_len": seq_len,
        "effective_batch_size": bsz,
        "micro_batch_size": spec.micro_batch_size,
        "total_params": p_info["total_params"],
        "trunk_params": p_info["trunk_params"],
        "steps": sprint_cfg.steps,
        "tokens_M": round(total_tokens / 1.0e6, 4),
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "compile_warmup_sec": round(compile_warmup_sec, 2),
        "steady_train_sec": round(steady_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "step0_val_ce": round(step0_ce, 5),
        "final_hot_val_ce": final_ckpt["hot_val_ce"],
        "final_fast_ema_val_ce": final_ckpt["fast_ema_val_ce"],
        "final_slow_ema_val_ce": final_ckpt["slow_ema_val_ce"],
        "best_any_val_ce": round(best_ce, 5),
        "cross_eval_t512_ce": round(eval_ce_t512, 5),
        "cross_eval_t512_top1_acc": round(eval_top1_t512, 5),
        "cross_eval_t1024_ce": round(eval_ce_t1024, 5),
        "cross_eval_t1024_top1_acc": round(eval_top1_t1024, 5),
        "asymptote_fit": asymptote,
        "routing_telemetry": routing_telem,
        "copy_and_schur_diagnostics": copy_diag,
        "xray_vs_550m": xray,
        "checkpoints": checkpoints,
    }
    logger.finalize(extra_summary=summary)

    del adapter
    if is_cuda:
        torch.cuda.empty_cache()
    return summary


def _eval_masked_induction(
    adapter: Wave80WideAdapter,
    cfg: SyntheticProbeConfig,
    seq_t: int,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[float, float, float]:
    """Return `(query_ce, query_top1_acc, pre_bos_trap_rate)` on `50k`-vocab Fuzzy Induction."""
    adapter.wide_model.eval()
    amp_on = device.type == "cuda"
    q_nll = 0.0
    q_top1 = 0
    q_trap = 0
    q_cnt = 0
    eff_v = max(256, int(cfg.vocab_size) - 1)
    for _ in range(cfg.eval_batches):
        xb, yb, q_mask = generate_fuzzy_induction_batch(
            cfg.batch_size, int(seq_t), cfg.vocab_size, gen, device
        )
        b_idx, t_idx = q_mask.nonzero(as_tuple=True)
        q_targets = yb[b_idx, t_idx]
        false_t = (q_targets + 17) % eff_v
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on),
        ):
            q_logits = adapter.wide_model.compute_masked_query_logits(xb, q_mask)
            q_nll += float(F.cross_entropy(q_logits, q_targets, reduction="sum").item())
            preds = q_logits.argmax(dim=-1)
            q_top1 += int((preds == q_targets).sum().item())
            q_trap += int((preds == false_t).sum().item())
            q_cnt += int(q_targets.numel())
    denom = float(max(1, q_cnt))
    return q_nll / denom, float(q_top1) / denom, float(q_trap) / denom


def run_wave80_masked_induction_and_mqar_probes(
    variants: list[Wave80ScaleVariantKind],
    cfg: SyntheticProbeConfig,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run query-masked `50,257`-vocab Fuzzy Induction ($T \\in \\{64, 128, 256\\}$) & `MQAR` probes."""
    import gc

    if device.type == "cuda":
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    amp_on = device.type == "cuda"
    ind_results: list[dict[str, Any]] = []
    mqar_results: list[dict[str, Any]] = []

    for variant in variants:
        for seq_t in SYNTHETIC_INDUCTION_SEQ_LENS:
            adapter = build_wave80_variant_adapter(
                variant, device=device, seed=cfg.seed, enable_compile=False
            )
            gen0 = torch.Generator().manual_seed(cfg.seed + 777 + int(seq_t))
            _, step0_acc, _ = _eval_masked_induction(adapter, cfg, int(seq_t), gen0, device)

            gen = torch.Generator().manual_seed(cfg.seed + int(seq_t))
            t0 = time.perf_counter()
            for step in range(1, cfg.induction_steps + 1):
                xb, yb, q_mask = generate_fuzzy_induction_batch(
                    cfg.batch_size, int(seq_t), cfg.vocab_size, gen, device
                )
                adapter.train_masked_query_step(
                    xb, yb, q_mask, step=step, total_steps=cfg.induction_steps
                )

            q_ce, q_acc, trap_r = _eval_masked_induction(adapter, cfg, int(seq_t), gen, device)
            ind_results.append(
                {
                    "variant": variant.value,
                    "label": adapter.label,
                    "seq_len": int(seq_t),
                    "step0_zero_shot_top1_acc": round(step0_acc, 5),
                    "induction_query_ce": round(q_ce, 5),
                    "induction_query_top1_acc": round(q_acc, 5),
                    "pre_bos_false_trap_rate": round(trap_r, 5),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
            )
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_pairs in SYNTHETIC_MQAR_PAIR_COUNTS:
            adapter = build_wave80_variant_adapter(
                variant, device=device, seed=cfg.seed + int(k_pairs), enable_compile=False
            )
            gen = torch.Generator().manual_seed(cfg.seed + 100 * int(k_pairs))
            t0 = time.perf_counter()
            for step in range(1, cfg.mqar_steps + 1):
                xb, yb, q_mask = generate_mqar_batch(
                    cfg.batch_size, 128, int(k_pairs), cfg.vocab_size, gen, device
                )
                adapter.train_masked_query_step(
                    xb, yb, q_mask, step=step, total_steps=cfg.mqar_steps
                )

            adapter.wide_model.eval()
            nll_s = 0.0
            ok_s = 0
            tot_q = 0
            for _ in range(cfg.eval_batches):
                xb, yb, q_mask = generate_mqar_batch(
                    cfg.batch_size, 128, int(k_pairs), cfg.vocab_size, gen, device
                )
                b_idx, t_idx = q_mask.nonzero(as_tuple=True)
                q_targets = yb[b_idx, t_idx]
                with (
                    torch.no_grad(),
                    torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=amp_on
                    ),
                ):
                    q_logits = adapter.wide_model.compute_masked_query_logits(xb, q_mask)
                    nll_s += float(F.cross_entropy(q_logits, q_targets, reduction="sum").item())
                    preds = q_logits.argmax(dim=-1)
                    ok_s += int((preds == q_targets).sum().item())
                    tot_q += int(q_targets.numel())
            denom = float(max(1, tot_q))
            mqar_results.append(
                {
                    "variant": variant.value,
                    "label": adapter.label,
                    "num_pairs": int(k_pairs),
                    "mqar_ce": round(nll_s / denom, 5),
                    "mqar_top1_acc": round(float(ok_s) / denom, 5),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
            )
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return ind_results, mqar_results


@torch.no_grad()
def evaluate_wave80_chunked_official_shard0_validation(
    adapter: Wave80WideAdapter,
    shard0_path: Path,
    val_tokens_budget: int = OFFICIAL_SHARD0_VAL_TOKENS,
    batch_size: int = 16,
    seq_len: int = W80_LONG_SEQ_LEN,
) -> dict[str, float]:
    """Evaluate `adapter` on Official `10,485,760` Shard-0 tokens in `<= 4,096`-tok vocab chunks."""
    if adapter.device.type == "cuda":
        torch.cuda.empty_cache()
    t0 = time.perf_counter()

    mm = np.memmap(shard0_path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
    n_avail = min(len(mm) - 1, int(val_tokens_budget))
    n_seqs = max(1, n_avail // int(seq_len))
    total_eval_tok = n_seqs * int(seq_len)
    arr = np.asarray(mm[: total_eval_tok + 1], dtype=np.int64)
    flat_cpu = torch.from_numpy(arr)

    x_all = flat_cpu[:total_eval_tok].view(n_seqs, int(seq_len))
    y_all = flat_cpu[1 : total_eval_tok + 1].view(n_seqs, int(seq_len))

    total_nll = 0.0
    total_top1 = 0
    for b0 in range(0, n_seqs, int(batch_size)):
        b1 = min(n_seqs, b0 + int(batch_size))
        xb = x_all[b0:b1].to(adapter.device, non_blocking=True)
        yb = y_all[b0:b1].to(adapter.device, non_blocking=True)
        c_nll, c_ok, _ = adapter.wide_model.evaluate_chunked_nll_and_top1(xb, yb)
        total_nll += c_nll
        total_top1 += c_ok

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    val_ce = total_nll / float(max(1, total_eval_tok))
    return {
        "official_shard0_val_ce": round(val_ce, 5),
        "official_shard0_val_ppl": round(math.exp(min(20.0, val_ce)), 4),
        "official_shard0_top1_pct": round(
            100.0 * float(total_top1) / float(max(1, total_eval_tok)), 4
        ),
        "eval_tokens": int(total_eval_tok),
        "eval_seq_len": int(seq_len),
        "eval_tok_per_s": round(float(total_eval_tok) / wall_s, 1),
        "eval_wall_s": round(wall_s, 2),
    }


def run_wave80_multishard_wsd_speedrun(
    variant: Wave80ScaleVariantKind,
    spin_cfg: Wave80SpeedrunConfig,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
) -> dict[str, Any]:
    """Run a `100M+` multi-shard `WSD` speedrun & chunked Official `10.49M` Shard-0 evaluation."""
    import gc

    spec = get_wave80_scale_spec(variant)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    adapter = build_wave80_variant_adapter(
        variant, device=device, seed=spin_cfg.seed, use_wsd_schedule=True
    )
    p_info = adapter.parameter_breakdown()
    bsz = spec.effective_batch_size
    seq_len = spec.seq_len
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8
    tokens_per_step = bsz * seq_len
    total_steps = max(1, (spin_cfg.target_tokens + tokens_per_step - 1) // tokens_per_step)
    total_tokens = total_steps * tokens_per_step
    tok_m_tag = int(round(total_tokens / 1.0e6))

    x_xray, y_xray = val_packs[seq_len]
    streamer = MultiShardFineWebStreamer(FINEWEB_TRAIN_SHARDS_300M)
    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    run_key = f"{spin_cfg.wave_id.lower()}_{variant.value}_{tok_m_tag}m_wsd_spin"

    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id=spin_cfg.wave_id,
        plan_id=spin_cfg.plan_id,
        task_domain="fineweb_speedrun",
        hypothesis_intent=(
            f"Wave 80 {tok_m_tag}M-token WSD speedrun on {adapter.label} testing width + T={seq_len} "
            f"<BOS> FlexAttention scaling against Wave 77 100M (4.3087) and Wave 79 100M (4.3183)."
        ),
        architecture_summary=(
            f"{adapter.label} ({p_info['total_params'] / 1e6:.2f}M total, "
            f"{p_info['trunk_params'] / 1e6:.2f}M trunk, mb={spec.micro_batch_size})"
        ),
        hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
        arch_family="wave80_wide_longctx_wsd_speedrun",
        batch_size=bsz,
        seq_len=seq_len,
        total_steps=total_steps,
        target_tokens_M=round(total_tokens / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
        embed_dim=adapter.embed_dim,
        num_layers=adapter.num_layers,
        schedule="wsd_linear_quench",
    )
    logger = StandardizedExperimentLogger(intent)
    ema_tracker = DualHorizonShadowEMATracker(adapter.model, shadow_device=device)

    step0_ce, step0_top1 = evaluate_quick_ce_and_top1(adapter, x_xray, y_xray, micro_batch=eval_mb)
    checkpoints: list[dict[str, float]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0

    for step in range(1, total_steps + 1):
        xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss = adapter.train_step(xb, yb, step=step, total_steps=total_steps)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += tokens_per_step
        ema_tracker.update(adapter.model)

        if step == 100 or step % spin_cfg.eval_interval == 0 or step == total_steps:
            tok_m = (step * tokens_per_step) / 1.0e6
            cur_tok_s = float(max(tokens_per_step, steady_toks)) / max(1.0e-6, steady_sec)
            ema_stats = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_xray, y_xray, micro_batch=eval_mb
            )
            ema_stats["step"] = float(step)
            ema_stats["tokens_M"] = round(tok_m, 3)
            ema_stats["train_loss"] = round(tr_loss, 5)
            checkpoints.append(ema_stats)

            tflops = (6.0 * float(p_info["total_params"]) * float(step * tokens_per_step)) / 1.0e12
            lr_m = adapter._compute_lr_multiplier(step, total_steps)
            logger.log_step(step=step, train_ce=tr_loss, tok_per_s=cur_tok_s, lr_mult=lr_m)
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": tok_m,
                    "compute_tflops": tflops,
                    "tau_progress": float(step) / float(total_steps),
                    "val_ce": min(ema_stats["hot_val_ce"], ema_stats["slow_ema_val_ce"]),
                    "top1_acc": ema_stats["hot_top1_acc"] * 100.0,
                    "tok_per_s": cur_tok_s,
                    "hot_val_ce": ema_stats["hot_val_ce"],
                    "fast_ema_val_ce": ema_stats["fast_ema_val_ce"],
                    "slow_ema_val_ce": ema_stats["slow_ema_val_ce"],
                    "thermal_gap_slow": ema_stats["thermal_gap_slow"],
                },
            )
            print(
                f"  [W80 Spin {step:5d}/{total_steps}] {tok_m:6.2f}M tok | "
                f"lr_m={lr_m:.3f} | {cur_tok_s:8,.1f} tok/s | "
                f"Hot={ema_stats['hot_val_ce']:.4f} | FastEMA={ema_stats['fast_ema_val_ce']:.4f} | "
                f"SlowEMA={ema_stats['slow_ema_val_ce']:.4f}",
                flush=True,
            )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_ckpt = checkpoints[-1]
    used_ema_weights = False
    if final_ckpt["slow_ema_val_ce"] < final_ckpt["hot_val_ce"]:
        with torch.no_grad():
            for name, p in adapter.model.named_parameters():
                if name in ema_tracker.slow_shadow:
                    p.copy_(ema_tracker.slow_shadow[name].to(device=p.device, dtype=p.dtype))
        used_ema_weights = True

    # Release shadow EMA + optimizer GPU buffers before Official 10.49M Shard-0 eval (zero spikes!)
    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        torch.cuda.empty_cache()

    val_budget = (
        OFFICIAL_SHARD0_VAL_TOKENS if is_cuda else min(W80_ISO_STEP_TOKENS, OFFICIAL_SHARD0_VAL_TOKENS)
    )
    official_eval = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=val_budget,
        batch_size=spec.micro_batch_size,
        seq_len=seq_len,
    )
    official_eval_t512 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=val_budget,
        batch_size=16,
        seq_len=W80_BASE_SEQ_LEN,
    )

    xray = compute_stratified_nat_gap_xray(
        adapter,
        x_xray,
        y_xray,
        decile_map=decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    diag_b = 4 if seq_len >= W80_LONG_SEQ_LEN else 8
    copy_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[:diag_b], y_xray[:diag_b], decile_map
    )
    mtp_diag = inspect_mtp_horizon_weights_and_rollout_cosines(
        adapter.wide_model, x_xray[:diag_b], y_xray[:diag_b]
    )
    routing_telem = adapter.wide_model.inspect_routing_telemetry_on_sample(x_xray[:4].to(device))
    asymptote = fit_early_powerlaw_asymptote(
        [c["tokens_M"] for c in checkpoints if c["tokens_M"] > 0.0],
        [c["slow_ema_val_ce"] for c in checkpoints if c["tokens_M"] > 0.0],
    )

    DEFAULT_W80_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_final = DEFAULT_W80_CKPT_DIR / f"{run_key}_final.pt"
    cpu_state = {k: copy.deepcopy(v.detach().cpu()) for k, v in adapter.model.state_dict().items()}
    torch.save(
        {
            "variant": variant.value,
            "run_key": run_key,
            "total_steps": total_steps,
            "total_tokens": total_tokens,
            "official_shard0_eval": official_eval,
            "official_shard0_eval_t512": official_eval_t512,
            "model_state_dict": cpu_state,
        },
        ckpt_final,
    )

    total_wall_s = time.perf_counter() - t_wall0
    tok_per_s = float(max(tokens_per_step, steady_toks)) / max(1.0e-6, steady_sec)
    logger.log_eval(
        step=total_steps,
        metrics={
            "tokens_M": total_tokens / 1.0e6,
            "compute_tflops": (6.0 * float(p_info["total_params"]) * float(total_tokens)) / 1.0e12,
            "tau_progress": 1.0,
            "val_ce": official_eval["official_shard0_val_ce"],
            "val_ppl": official_eval["official_shard0_val_ppl"],
            "top1_acc": official_eval["official_shard0_top1_pct"],
            "tok_per_s": tok_per_s,
        },
    )

    summary = {
        "run_key": run_key,
        "variant": variant.value,
        "label": adapter.label,
        "complex_dim": spec.complex_dim,
        "real_dim": 2 * spec.complex_dim,
        "num_layers": spec.num_layers,
        "seq_len": seq_len,
        "total_params": p_info["total_params"],
        "trunk_params": p_info["trunk_params"],
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "steady_train_sec": round(steady_sec, 2),
        "total_wall_sec": round(total_wall_s, 2),
        "used_slow_ema_for_final_eval": used_ema_weights,
        "final_hot_val_ce": final_ckpt["hot_val_ce"],
        "final_fast_ema_val_ce": final_ckpt["fast_ema_val_ce"],
        "final_slow_ema_val_ce": final_ckpt["slow_ema_val_ce"],
        "asymptote_fit": asymptote,
        "official_shard0_eval": official_eval,
        "official_shard0_eval_t512": official_eval_t512,
        "routing_telemetry": routing_telem,
        "copy_and_schur_diagnostics": copy_diag,
        "mtp_horizon_diagnostics": mtp_diag,
        "xray_vs_550m": xray,
        "checkpoint_path": str(ckpt_final),
        "checkpoints": checkpoints,
    }
    logger.finalize(extra_summary=summary)
    return summary


__all__ = [
    "DEFAULT_W80_CKPT_DIR",
    "W80_CONFIRM_100M_TOKENS",
    "W80_ISO_STEP_TOKENS",
    "Wave80SpeedrunConfig",
    "Wave80SprintConfig",
    "build_shard0_validation_packs",
    "evaluate_wave80_chunked_official_shard0_validation",
    "run_wave80_iso_token_scaling_sprint",
    "run_wave80_masked_induction_and_mqar_probes",
    "run_wave80_multishard_wsd_speedrun",
]
