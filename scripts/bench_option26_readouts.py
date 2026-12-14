#!/usr/bin/env python3
"""Parity, Gate-G4 Compliance, & Full-Model `6L x 512` Readout Benchmark for Option 2.6.

When to Use This Script:
- `--mode parity`: Verify Gate-G4 (`StrictQuantumDispatchMode`), exact forward/backward parity
  of systems-optimized readouts (`1a`, `1b`) vs. Option 2.6 baselines (`0a`, `0b`), Triton vs.
  eager parity on (`2a`, `2b`), and `forward_loss` vs. `evaluate_chunked_nll_and_top1` parity
  on (`3a`, `3b`, `3c`).
- `--mode bench`: Measure full `6L x 512` (`B=8, T=2048`, `r=2, p=3`, `compile_blocks=True`,
  `use_grad_checkpoint=False`) readout fwd/bwd ms, total step ms, `tok/s`, `readout_pct`, and
  peak VRAM (`GiB`) across all 9 readout variants on a single RTX 3090.
- `--mode screen`: Run a fast `FineWeb` `5M` or `10M`-token training + `Rep64K` + `L5 EffRank`
  screen for a chosen `--variant` with strict Step-0 zero-data-peek legality.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    evaluate_qubit_ensemble_rep64k,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.layers.option25_purified_highway import Option25Layer0PurifiedEmbedding  # noqa: E402
from qdlblocks.layers.option25_readout import Option25ChunkedFlatBornReadout  # noqa: E402
from qdlblocks.layers.option26_fast_readouts import (  # noqa: E402
    Option26A2S2Readout,
    Option26FastBachHermitianReadout,
    Option26FastChunkedFlatBornReadout,
    Option26R1TiedComplexBornReadout,
    Option26R1TiedHomodyneBornReadout,
)
from qdlblocks.layers.option26_homodyne_plus import Option26R1HomodynePlusReadout  # noqa: E402
from qdlblocks.layers.option26_readout import Option26BachHermitianReadout  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    Option26HighwayGPT,
    Option26OptimizerConfig,
    build_option26_optimizer,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
BENCH_D_MODEL: int = 512
BENCH_NUM_HEADS: int = 8
BENCH_NUM_LAYERS: int = 6
BENCH_RANK: int = 2
BENCH_SEQ_LEN: int = 2048
BENCH_MICRO_BATCH: int = 8
BENCH_VALID_VOCAB: int = 50_257
BENCH_PADDED_VOCAB: int = 50_304
BENCH_BOS_TOKEN_ID: int = 50_256
BENCH_WARMUP_STEPS: int = 4
BENCH_MEASURE_STEPS: int = 20
BENCH_SEED: int = 1337
BENCH_GIB_DIVISOR: float = float(1024 ** 3)
BENCH_FINEWEB_DIR: Path = REPO_ROOT / ".cache" / "fineweb_100M"
BENCH_VAL_SHARD: Path = BENCH_FINEWEB_DIR / "fineweb_val_000000.bin"

ALL_VARIANTS: tuple[str, ...] = (
    "0a_orig_born",
    "0b_orig_bach",
    "1a_fast_born",
    "1b_fast_bach",
    "2a_r1_complex",
    "2b_r1_homodyne",
    "2b_r1_homodyne_plus",
    "3a_a2s2_r1_ket",
    "3b_a2s2_bach",
    "3c_a2s2_r1_tied",
)


def build_readout_variant(
    variant: str,
    strategy: Any,
    slice_tokens: int = 2048,
    rank: int = BENCH_RANK,
    quadrature_init: bool = False,
) -> nn.Module:
    """Instantiate one of the Option 2.6 readout variants cleanly for any `rank in (1, 2, 4)`."""
    r_int = int(rank)
    if variant == "0a_orig_born":
        return Option25ChunkedFlatBornReadout(strategy=strategy, valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=1024)
    if variant == "0b_orig_bach":
        return Option26BachHermitianReadout(strategy=strategy, d_model=BENCH_D_MODEL, valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=1024)
    if variant == "1a_fast_born":
        return Option26FastChunkedFlatBornReadout(strategy=strategy, valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=slice_tokens)
    if variant == "1b_fast_bach":
        return Option26FastBachHermitianReadout(strategy=strategy, d_model=BENCH_D_MODEL, valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=slice_tokens)
    if variant == "2a_r1_complex":
        return Option26R1TiedComplexBornReadout(
            strategy=strategy, d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int,
            valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=slice_tokens, save_ov_bf16=True,
        )
    if variant == "2b_r1_homodyne":
        ro = Option26R1TiedHomodyneBornReadout(
            strategy=strategy, d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int,
            valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=slice_tokens, use_cubic_coinc=True, save_scores_bf16=True,
        )
        if quadrature_init:
            ro.compressor.h_ro_im.data.copy_(ro.compressor.h_ro_re.data)
            ro.compressor.h_ro_re.data.zero_()
        return ro
    if variant == "2b_r1_homodyne_plus":
        return Option26R1HomodynePlusReadout(
            d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int,
            valid_vocab_size=BENCH_VALID_VOCAB, slice_tokens=slice_tokens, save_scores_bf16=True,
            quadrature_init=bool(quadrature_init),
        )
    if variant == "3a_a2s2_r1_ket":
        return Option26A2S2Readout(
            frontend="r1_ket", d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int, valid_vocab_size=BENCH_VALID_VOCAB
        )
    if variant == "3b_a2s2_bach":
        return Option26A2S2Readout(
            frontend="bach_hermitian", d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int, valid_vocab_size=BENCH_VALID_VOCAB
        )
    if variant == "3c_a2s2_r1_tied":
        ro_3c = Option26A2S2Readout(
            frontend="r1_tied", d_model=BENCH_D_MODEL, num_heads=BENCH_NUM_HEADS, rank=r_int, valid_vocab_size=BENCH_VALID_VOCAB
        )
        if quadrature_init:
            ro_3c.apply_quadrature_init()
        return ro_3c
    raise ValueError(f"Unknown readout variant: {variant!r}")


def build_model_with_variant(
    variant: str,
    device: torch.device,
    slice_tokens: int = 2048,
    rank: int = BENCH_RANK,
    quadrature_init: bool = False,
) -> Option26HighwayGPT:
    """Build `Option26HighwayGPT` (`6L x 512, r in (1,2,4), p=3, pure_quantum`) and attach `variant`."""
    r_int = int(rank)
    cfg = Option26HighwayConfig(
        vocab_size=BENCH_PADDED_VOCAB,
        valid_vocab_size=BENCH_VALID_VOCAB,
        bos_token_id=BENCH_BOS_TOKEN_ID,
        num_layers=BENCH_NUM_LAYERS,
        d_model=BENCH_D_MODEL,
        num_heads=BENCH_NUM_HEADS,
        rank=r_int,
        max_seq_len=BENCH_SEQ_LEN,
        mode="pure_quantum",
        attn_ramp_power=3,
        use_conv=True,
        readout_type="chunked_flat_born",
        use_grad_checkpoint=False,
    )
    model = Option26HighwayGPT(cfg)
    model.readout = build_readout_variant(
        variant, model.strategy, slice_tokens=slice_tokens, rank=r_int, quadrature_init=bool(quadrature_init)
    )
    return model.to(device)


def run_parity_and_g4(device: torch.device) -> dict[str, Any]:
    """Verify Gate G4 compliance and forward/backward numerical parity across all variants."""
    torch.manual_seed(BENCH_SEED)
    results: dict[str, Any] = {}
    bsz, seq_t = 2, 128
    idx = torch.randint(0, BENCH_VALID_VOCAB, (bsz, seq_t), device=device)
    tgt = torch.randint(0, BENCH_VALID_VOCAB, (bsz, seq_t), device=device)

    from qdlblocks.layers.option26_highway import Option26PureQuantumNonlinearityStrategy

    strat = Option26PureQuantumNonlinearityStrategy(attn_ramp_power=3)
    embed = Option25Layer0PurifiedEmbedding(BENCH_PADDED_VOCAB, strat, BENCH_D_MODEL, BENCH_RANK).to(device)
    x_base = embed(idx).detach()

    # 1. Parity: 1a_fast_born vs 0a_orig_born (fp32 accum + bf16 accum)
    ro_0a = Option25ChunkedFlatBornReadout(strat, BENCH_VALID_VOCAB, slice_tokens=128).to(device)
    for bf16_acc in (False, True):
        ro_1a = Option26FastChunkedFlatBornReadout(
            strat, BENCH_VALID_VOCAB, slice_tokens=128, save_ov_bf16=False, bf16_grad_w_accum=bf16_acc
        ).to(device)
        with torch.no_grad():
            ro_1a.alpha_raw.copy_(ro_0a.alpha_raw)
            ro_1a.povm_theta.copy_(ro_0a.povm_theta)
        embed.zero_grad(set_to_none=True)
        ro_0a.zero_grad(set_to_none=True)
        x0 = x_base.clone().requires_grad_(True)
        l0, _ = ro_0a.forward_loss(x0, tgt, embed)
        l0.backward()
        gx0, gp0 = x0.grad.float().clone(), embed.psi_re.grad.float().clone()
        ga0, gth0 = ro_0a.alpha_raw.grad.float().clone(), ro_0a.povm_theta.grad.float().clone()

        embed.zero_grad(set_to_none=True)
        ro_1a.zero_grad(set_to_none=True)
        x1 = x_base.clone().requires_grad_(True)
        l1, _ = ro_1a.forward_loss(x1, tgt, embed)
        l1.backward()
        key = f"parity_1a_vs_0a_bf16acc_{int(bf16_acc)}"
        results[key] = {
            "loss_diff": abs(float(l0.item()) - float(l1.item())),
            "gx_rel_err": float((x1.grad.float() - gx0).norm() / (gx0.norm() + 1e-12)),
            "gpsi_rel_err": float((embed.psi_re.grad.float() - gp0).norm() / (gp0.norm() + 1e-12)),
            "galpha_diff": abs(float(ro_1a.alpha_raw.grad.item()) - float(ga0.item())),
            "gpovm_rel_err": float((ro_1a.povm_theta.grad.float() - gth0).norm() / (gth0.norm() + 1e-12)),
        }

    # 2. Parity: 1b_fast_bach vs 0b_orig_bach
    ro_0b = Option26BachHermitianReadout(strat, BENCH_D_MODEL, BENCH_VALID_VOCAB, slice_tokens=128).to(device)
    ro_1b = Option26FastBachHermitianReadout(
        strat, BENCH_D_MODEL, BENCH_VALID_VOCAB, slice_tokens=128, save_scores_bf16=True, bf16_grad_w_accum=True
    ).to(device)
    with torch.no_grad():
        assert ro_0b.w_proj is not None and ro_1b.w_proj is not None
        ro_1b.w_proj.copy_(ro_0b.w_proj)
        ro_1b.w_vocab.zero_()
        ro_1b.w_vocab[:BENCH_VALID_VOCAB].copy_(ro_0b.w_vocab)
        ro_1b.alpha_raw.copy_(ro_0b.alpha_raw)
        ro_1b.povm_theta.copy_(ro_0b.povm_theta)
    ro_0b.zero_grad(set_to_none=True)
    x0 = x_base.clone().requires_grad_(True)
    l0, _ = ro_0b.forward_loss(x0, tgt, embed)
    l0.backward()
    gx0, gw0 = x0.grad.float().clone(), ro_0b.w_vocab.grad.float().clone()
    ro_1b.zero_grad(set_to_none=True)
    x1 = x_base.clone().requires_grad_(True)
    l1, _ = ro_1b.forward_loss(x1, tgt, embed)
    l1.backward()
    results["parity_1b_vs_0b"] = {
        "loss_diff": abs(float(l0.item()) - float(l1.item())),
        "gx_rel_err": float((x1.grad.float() - gx0).norm() / (gx0.norm() + 1e-12)),
        "gw_rel_err": float((ro_1b.w_vocab.grad[:BENCH_VALID_VOCAB].float() - gw0).norm() / (gw0.norm() + 1e-12)),
    }

    # 3. Gate G4 (StrictQuantumDispatchMode) + train-vs-eval NLL parity for all 7 new variants
    g4_summary: dict[str, Any] = {}
    for variant in ALL_VARIANTS[2:]:
        ro = build_readout_variant(variant, strat, slice_tokens=128).to(device)
        with StrictQuantumDispatchMode() as spy:
            x_in = x_base.clone().requires_grad_(True)
            loss_g4, _ = ro.forward_loss(x_in, tgt, embed)
            loss_g4.backward()
        ro.prepare_eval_cache(embed)
        nll_ev, hits_ev, tok_ev = ro.evaluate_chunked_nll_and_top1(x_base, tgt, embed)
        ro.invalidate_eval_cache()
        eval_ce = nll_ev / max(1, tok_ev)
        # Also run Triton/compiled path outside spy to verify parity with fallback
        x_t = x_base.clone().requires_grad_(True)
        loss_tr, _ = ro.forward_loss(x_t, tgt, embed)
        loss_tr.backward()
        g4_summary[variant] = {
            "g4_forbidden": spy.forbidden_hits(),
            "g4_complex_allocs": len(spy.complex_alloc_ops),
            "train_ce": round(float(loss_tr.item()), 6),
            "eval_ce": round(float(eval_ce), 6),
            "train_eval_diff": round(abs(float(loss_tr.item()) - float(eval_ce)), 6),
            "triton_fallback_diff": round(abs(float(loss_tr.item()) - float(loss_g4.item())), 6),
            "finite_grad_x": bool(torch.isfinite(x_t.grad).all().item()),
        }
    results["g4_and_train_eval"] = g4_summary
    return results


def bench_single_variant(
    variant: str, device: torch.device, warmup_steps: int, measure_steps: int, slice_tokens: int
) -> dict[str, Any]:
    """Benchmark full `6L x 512` `B=8, T=2048` step & isolated readout fwd/bwd timing on RTX 3090."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(BENCH_SEED)
    torch.set_float32_matmul_precision("high")

    model = build_model_with_variant(variant, device, slice_tokens=slice_tokens)
    model.enable_compiled_blocks(dynamic=False)
    opt = build_option26_optimizer(model, Option26OptimizerConfig())
    counts = model.count_params_breakdown()

    x_b = torch.randint(0, BENCH_VALID_VOCAB, (BENCH_MICRO_BATCH, BENCH_SEQ_LEN), device=device)
    y_b = torch.randint(0, BENCH_VALID_VOCAB, (BENCH_MICRO_BATCH, BENCH_SEQ_LEN), device=device)
    step_tokens = BENCH_MICRO_BATCH * BENCH_SEQ_LEN

    # Warmup (compile blocks + Triton kernels + cuBLAS workspaces)
    for _ in range(warmup_steps):
        opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(x_b, y_b)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    step_ms_list: list[float] = []
    ro_fwd_ms_list: list[float] = []
    ro_bwd_ms_list: list[float] = []
    trunk_fwd_ms_list: list[float] = []
    trunk_bwd_ms_list: list[float] = []
    opt_ms_list: list[float] = []

    for _ in range(measure_steps):
        ev_s0 = torch.cuda.Event(enable_timing=True)
        ev_tf = torch.cuda.Event(enable_timing=True)
        ev_rf = torch.cuda.Event(enable_timing=True)
        ev_rb = torch.cuda.Event(enable_timing=True)
        ev_tb = torch.cuda.Event(enable_timing=True)
        ev_op = torch.cuda.Event(enable_timing=True)

        ev_s0.record()
        opt.zero_grad(set_to_none=True)
        x_out = model.forward_backbone(x_b)
        ev_tf.record()
        x_out_leaf = x_out.detach().requires_grad_(True)
        loss, _ = model.readout.forward_loss(x_out_leaf, y_b, model.embed)
        ev_rf.record()
        loss.backward()
        ev_rb.record()
        assert x_out_leaf.grad is not None
        x_out.backward(x_out_leaf.grad)
        ev_tb.record()
        opt.step()
        ev_op.record()
        torch.cuda.synchronize(device)

        step_ms_list.append(ev_s0.elapsed_time(ev_op))
        trunk_fwd_ms_list.append(ev_s0.elapsed_time(ev_tf))
        ro_fwd_ms_list.append(ev_tf.elapsed_time(ev_rf))
        ro_bwd_ms_list.append(ev_rf.elapsed_time(ev_rb))
        trunk_bwd_ms_list.append(ev_rb.elapsed_time(ev_tb))
        opt_ms_list.append(ev_tb.elapsed_time(ev_op))

    peak_gib = float(torch.cuda.max_memory_allocated(device)) / BENCH_GIB_DIVISOR
    step_med = float(statistics.median(step_ms_list))
    ro_fwd_med = float(statistics.median(ro_fwd_ms_list))
    ro_bwd_med = float(statistics.median(ro_bwd_ms_list))
    ro_tot_med = ro_fwd_med + ro_bwd_med
    tok_per_s = (float(step_tokens) * 1000.0) / max(1e-6, step_med)

    del opt, model, x_b, y_b
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "variant": variant,
        "readout_params_M": round(float(counts["readout_params"]) / 1.0e6, 3),
        "total_params_M": round(float(counts["total_params"]) / 1.0e6, 3),
        "ro_fwd_ms": round(ro_fwd_med, 2),
        "ro_bwd_ms": round(ro_bwd_med, 2),
        "ro_total_ms": round(ro_tot_med, 2),
        "trunk_total_ms": round(float(statistics.median(trunk_fwd_ms_list)) + float(statistics.median(trunk_bwd_ms_list)), 2),
        "opt_ms": round(float(statistics.median(opt_ms_list)), 2),
        "step_ms": round(step_med, 2),
        "readout_pct": round(100.0 * ro_tot_med / max(1e-6, step_med), 2),
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_gib": round(peak_gib, 3),
    }


def _load_fineweb_tokens(bin_path: Path, n_tokens: int) -> Tensor:
    import numpy as np

    header_bytes = 256 * 4
    arr = np.memmap(str(bin_path), dtype=np.uint16, mode="r", offset=header_bytes)
    return torch.from_numpy(np.array(arr[:n_tokens], dtype=np.int64))


def run_fineweb_screen(
    variant: str, device: torch.device, target_tokens: int, slice_tokens: int, json_out: Path | None
) -> dict[str, Any]:
    """Run a fast FineWeb screening run (`5M` or `10M` tokens) with Step-0 zero-peek & `L5 EffRank`."""
    torch.manual_seed(BENCH_SEED)
    torch.set_float32_matmul_precision("high")
    model = build_model_with_variant(variant, device, slice_tokens=slice_tokens)
    model.enable_compiled_blocks(dynamic=False)
    opt = build_option26_optimizer(model, Option26OptimizerConfig())
    counts = model.count_params_breakdown()

    eval_pack = load_representative_shard0_64k_eval_pack(seq_len=BENCH_SEQ_LEN, cache_dir=BENCH_FINEWEB_DIR)
    model.eval()
    model.prepare_eval_cache()
    step0_eval = evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=BENCH_SEQ_LEN, batch_size=BENCH_MICRO_BATCH)
    model.invalidate_eval_cache()
    model.train()

    step_tokens = BENCH_MICRO_BATCH * BENCH_SEQ_LEN
    total_steps = max(1, int(math.ceil(float(target_tokens) / float(step_tokens))))
    warmup_steps = max(1, int(round(0.02 * float(total_steps))))

    train_shard = BENCH_FINEWEB_DIR / "fineweb_train_000001.bin"
    tok_buf = _load_fineweb_tokens(train_shard, total_steps * step_tokens + 1)

    eval_curve: list[dict[str, Any]] = [
        {"step": 0, "tokens_M": 0.0, "rep64k_ce": round(float(step0_eval["val_ce"]), 4), "top1": round(float(step0_eval["top1_acc"]), 4)}
    ]
    print(f"[{variant}] Step 0 Rep64K CE={step0_eval['val_ce']:.4f} (total_steps={total_steps})", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_train = 0.0
    for step in range(1, total_steps + 1):
        lr_mult = max(0.05, float(step) / float(warmup_steps)) if step <= warmup_steps else 1.0
        base = (step - 1) * step_tokens
        x_b = tok_buf[base : base + step_tokens].view(BENCH_MICRO_BATCH, BENCH_SEQ_LEN).to(device, non_blocking=True)
        y_b = tok_buf[base + 1 : base + step_tokens + 1].view(BENCH_MICRO_BATCH, BENCH_SEQ_LEN).to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(x_b, y_b)
        loss.backward()
        opt.step(lr_mult=lr_mult)
        torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        if step > 3:
            t_train += dt_s

        if step % 153 == 0 or step == total_steps:
            tok_m = (step * step_tokens) / 1.0e6
            model.eval()
            model.prepare_eval_cache()
            ev = evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=BENCH_SEQ_LEN, batch_size=BENCH_MICRO_BATCH)
            model.invalidate_eval_cache()
            model.train()
            steady_tok_s = ((max(1, step - 3)) * step_tokens) / max(1e-6, t_train)
            rec = {
                "step": step,
                "tokens_M": round(tok_m, 3),
                "rep64k_ce": round(float(ev["val_ce"]), 4),
                "top1": round(float(ev["top1_acc"]), 4),
                "tok_per_s": round(steady_tok_s, 1),
            }
            eval_curve.append(rec)
            print(
                f"[{variant}] Step {step}/{total_steps} ({tok_m:.2f}M) Rep64K CE={ev['val_ce']:.4f} "
                f"Top1={ev['top1_acc']:.2f}% Speed={steady_tok_s:.0f} tok/s",
                flush=True,
            )

    model.eval()
    audit_x = eval_pack[0][:2].to(device)
    eff_layers = model.get_layer_purity_and_eff_rank(audit_x)
    l5 = eff_layers[-1]
    steady_tok_s = (max(1, total_steps - 3) * step_tokens) / max(1e-6, t_train)
    out = {
        "variant": variant,
        "target_tokens_M": round((total_steps * step_tokens) / 1.0e6, 3),
        "readout_params_M": round(float(counts["readout_params"]) / 1.0e6, 3),
        "steady_tok_per_s": round(steady_tok_s, 1),
        "peak_vram_gib": round(float(torch.cuda.max_memory_allocated(device)) / BENCH_GIB_DIVISOR, 3),
        "final_rep64k_ce": eval_curve[-1]["rep64k_ce"],
        "final_top1": eval_curve[-1]["top1"],
        "l5_eff_rank_inv_purity": round(float(l5["eff_rank_inv_purity"]), 4),
        "l5_eff_rank_vn": round(float(l5["eff_rank_vn"]), 4),
        "eval_curve": eval_curve,
        "layer_eff_ranks": eff_layers,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(out, indent=2) + "\n")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option 2.6 Readout Systems Parity, Benchmark, & FineWeb Screen")
    p.add_argument("--mode", choices=("parity", "bench", "screen"), default="bench")
    p.add_argument("--variants", type=str, default=",".join(ALL_VARIANTS))
    p.add_argument("--variant", type=str, default="2b_r1_homodyne")
    p.add_argument("--slice-tokens", type=int, default=2048)
    p.add_argument("--warmup-steps", type=int, default=BENCH_WARMUP_STEPS)
    p.add_argument("--measure-steps", type=int, default=BENCH_MEASURE_STEPS)
    p.add_argument("--target-tokens", type=int, default=10_000_000)
    p.add_argument("--json-out", type=str, default=".cache/option26_readout_bench.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.json_out)
    if args.mode == "parity":
        res = run_parity_and_g4(device)
        print(json.dumps(res, indent=2))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        return
    if args.mode == "screen":
        res = run_fineweb_screen(args.variant, device, int(args.target_tokens), int(args.slice_tokens), out_path)
        print(json.dumps(res, indent=2))
        return

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows: list[dict[str, Any]] = []
    for v in variants:
        print(f"\n>>> Benchmarking {v} ...", flush=True)
        row = bench_single_variant(v, device, int(args.warmup_steps), int(args.measure_steps), int(args.slice_tokens))
        rows.append(row)
        print(
            f"  {v:18s} | RO: {row['ro_fwd_ms']:6.1f}+{row['ro_bwd_ms']:6.1f}={row['ro_total_ms']:6.1f} ms "
            f"({row['readout_pct']:5.1f}%) | Step: {row['step_ms']:6.1f} ms | "
            f"Speed: {row['tok_per_s']:8.1f} tok/s | VRAM: {row['peak_vram_gib']:5.2f} GiB | "
            f"RO params: {row['readout_params_M']:5.2f}M",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
