#!/usr/bin/env python3
"""Cross-Window `<BOS>`-Aligned `900M` Shard Packer & RMS-Matched Schur Inspector (`Wave 81`).

Promoted from `Wave 80` (`EXPERIMENT_PLAN_100.md` -> `EXPERIMENT_PLAN_101.md`):
1. Scans `fineweb_train_000001..000009.bin` (`900M` tokens) + `fineweb_val_000000.bin` to measure
   document-length quantiles and mid-document prefix truncation rates across `T in {512, 1024, 2048}`.
2. Evaluates the saved `Wave 80` `100M` checkpoint (`4.14961` CE) on canonical strided Shard-0
   windows vs `<BOS>`-snapped Shard-0 windows vs `512`-stride overlapping evaluation (`[512:1024]`).
3. Runs a controlled training ablation comparing `(strided_legacy, bos_aligned_100pct, hybrid_50pct_bos)`
   and Born-amplitude `RMSMatchedInAttentionSchurRouter` vs linear-p Schur on canonical Shard-0.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.architecture_mechanistic_probes import evaluate_quick_ce_and_top1
from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
)
from qdlblocks.benchmarks.wave80_scaling_runner import build_shard0_validation_packs
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import (
    Wave80ScaleVariantKind,
    build_wave80_variant_adapter,
    get_wave80_scale_spec,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    PackingStrategyMode,
    Wave81AcceleratedConfig,
    audit_fineweb_shard_bos_truncation_stats,
    build_wave81_accelerated_adapter,
    discover_available_fineweb_shards,
)

DEFAULT_W80_100M_CKPT = (
    REPO_ROOT
    / ".cache"
    / "checkpoints"
    / "wave80"
    / "w80_w80_s2_d384_6l_t1024_100m_wsd_spin_final.pt"
)


@torch.no_grad()
def evaluate_checkpoint_window_boundary_effects(
    ckpt_path: Path,
    shard0_path: Path,
    eval_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compare strided vs `<BOS>`-aligned vs `512`-sliding Shard-0 CE on `Wave 80` `100M` ckpt (`<= 8` args)."""
    if not ckpt_path.exists():
        return {"skipped": True, "reason": f"Checkpoint not found: {ckpt_path}"}

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    variant = Wave80ScaleVariantKind(blob["variant"])
    adapter = build_wave80_variant_adapter(variant, device=device, enable_compile=False)
    state_dict = blob.get("model_state_dict") or blob["model_state"]
    adapter.model.load_state_dict(state_dict, strict=True)
    adapter.wide_model.eval()

    seq_len = 1024
    mm = np.memmap(shard0_path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
    n_seqs = max(1, int(eval_tokens) // seq_len)
    span = n_seqs * seq_len
    arr = np.asarray(mm[: span + seq_len + 4096], dtype=np.int64)

    # 1. Canonical non-overlapping strided windows (pos 0..63 vs pos 64..1023 breakdown)
    x_strided = torch.from_numpy(arr[:span]).view(n_seqs, seq_len)
    y_strided = torch.from_numpy(arr[1 : span + 1]).view(n_seqs, seq_len)
    strided_nll = 0.0
    pos_early_nll = 0.0
    pos_early_cnt = 0
    pos_late_nll = 0.0
    pos_late_cnt = 0
    cap = float(adapter.wide_model.cfg.logit_softcap)
    amp_on = device.type == "cuda"

    for b0 in range(0, n_seqs, 4):
        b1 = min(n_seqs, b0 + 4)
        xb = x_strided[b0:b1].to(device)
        yb = y_strided[b0:b1].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            logits = adapter.wide_model.compute_logits(
                xb, *adapter.wide_model.encode_trunk_features(xb)[:2]
            )
        tok_nll = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
        ).view(b1 - b0, seq_len)
        strided_nll += float(tok_nll.sum().item())
        pos_early_nll += float(tok_nll[:, :64].sum().item())
        pos_early_cnt += int(tok_nll[:, :64].numel())
        pos_late_nll += float(tok_nll[:, 64:].sum().item())
        pos_late_cnt += int(tok_nll[:, 64:].numel())
    del cap

    # 2. Sliding 512-stride overlapping evaluation (every scored token in [512:1024] has >=512 context)
    slide_nll = float(pos_early_nll + pos_late_nll)
    # Score first window [0:1024], then slide by 512 scoring [512:1024] so exact `span` tokens are scored!
    first_w_x = x_strided[:1].to(device)
    first_w_y = y_strided[:1].to(device)
    s_nll, _, _ = adapter.wide_model.evaluate_chunked_nll_and_top1(first_w_x, first_w_y)
    slide_total_nll = s_nll
    slide_scored = seq_len
    half = seq_len // 2
    n_slides = (span - seq_len) // half
    slide_xs = []
    slide_ys = []
    for k in range(1, n_slides + 1):
        st = k * half
        slide_xs.append(torch.from_numpy(arr[st : st + seq_len]))
        slide_ys.append(torch.from_numpy(arr[st + 1 : st + seq_len + 1]))
    if slide_xs:
        sx_all = torch.stack(slide_xs, dim=0)
        sy_all = torch.stack(slide_ys, dim=0)
        for b0 in range(0, sx_all.size(0), 4):
            b1 = min(sx_all.size(0), b0 + 4)
            xb = sx_all[b0:b1].to(device)
            yb = sy_all[b0:b1].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                logits = adapter.wide_model.compute_logits(
                    xb, *adapter.wide_model.encode_trunk_features(xb)[:2]
                )
            tail_nll = F.cross_entropy(
                logits[:, half:, :].float().reshape(-1, logits.size(-1)),
                yb[:, half:].reshape(-1),
                reduction="sum",
            )
            slide_total_nll += float(tail_nll.item())
            slide_scored += int(yb[:, half:].numel())
    del slide_nll

    # 3. <BOS>-aligned validation windows
    bos_streamer = BOSAlignedMultiShardStreamer(
        shard_paths=(shard0_path,), packing_mode="bos_aligned_100pct", max_streams=n_seqs
    )
    bos_nll = 0.0
    bos_cnt = 0
    for step_i in range(max(1, n_seqs // 4)):
        xb, yb, _ = bos_streamer.sample_sequential_batch(step_i, 4, seq_len, device)
        c_nll, _, c_tok = adapter.wide_model.evaluate_chunked_nll_and_top1(xb, yb)
        bos_nll += c_nll
        bos_cnt += c_tok

    del adapter
    if device.type == "cuda":
        torch.cuda.empty_cache()

    strided_ce = strided_nll / float(span)
    sliding_ce = slide_total_nll / float(max(1, slide_scored))
    return {
        "checkpoint": str(ckpt_path),
        "tokens_evaluated": span,
        "canonical_strided_t1024_ce": round(strided_ce, 5),
        "strided_pos_0_63_orphan_zone_ce": round(pos_early_nll / max(1, pos_early_cnt), 5),
        "strided_pos_64_1023_interior_ce": round(pos_late_nll / max(1, pos_late_cnt), 5),
        "sliding_512_overlap_t1024_ce": round(sliding_ce, 5),
        "sliding_overlap_ce_gain_nats": round(sliding_ce - strided_ce, 5),
        "bos_aligned_windows_ce": round(bos_nll / max(1, bos_cnt), 5),
    }


def run_packing_and_rms_schur_ablation(
    steps: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Compare `(packing_mode, rms_matched_schur)` arms on canonical sequential Shard-0 (`<= 8` args)."""
    variant = Wave80ScaleVariantKind.S0_D256_6L_T512
    spec = get_wave80_scale_spec(variant)
    bsz, seq_len = spec.effective_batch_size, spec.seq_len
    val_packs = build_shard0_validation_packs()
    x_val, y_val = val_packs[seq_len]
    shards = discover_available_fineweb_shards(max_shards=3)

    arms: list[tuple[str, PackingStrategyMode, bool]] = [
        ("A0_strided_linear_schur", "strided_legacy", False),
        ("A1_strided_rms_schur", "strided_legacy", True),
        ("A2_bos100_rms_schur", "bos_aligned_100pct", True),
        ("A3_hybrid50_bos_rms_schur", "hybrid_50pct_bos", True),
    ]
    out: list[dict[str, Any]] = []

    for arm_name, p_mode, rms_schur in arms:
        if device.type == "cuda":
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

        w81_cfg = Wave81AcceleratedConfig(
            base_variant=variant,
            precision_mode="bf16_padded",
            rms_matched_schur=rms_schur,
            compile_backbone=True,
        )
        adapter = build_wave81_accelerated_adapter(
            w81_cfg, device=device, seed=1337, warmup_steps_override=20
        )
        streamer = BOSAlignedMultiShardStreamer(
            shard_paths=shards, packing_mode=p_mode, max_streams=64
        )
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
            adapter.train_step(xb, yb, step=step, total_steps=steps)

        ce_norm, top1_norm = evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=8)
        adapter.accel_model.set_schur_eval_channel_mode("drop_even")
        ce_drop_even, _ = evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=8)
        adapter.accel_model.set_schur_eval_channel_mode("drop_odd")
        ce_drop_odd, _ = evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=8)
        adapter.accel_model.set_schur_eval_channel_mode("normal")

        bos_pct = 100.0 * float(streamer.bos_snapped_rows) / float(max(1, streamer.total_sampled_rows))
        wall_s = time.perf_counter() - t0
        rec = {
            "arm_id": arm_name,
            "packing_mode": p_mode,
            "rms_matched_schur": rms_schur,
            "pct_train_rows_starting_at_bos": round(bos_pct, 2),
            "steps": steps,
            "tokens_M": round((steps * bsz * seq_len) / 1.0e6, 4),
            "canonical_shard0_val_ce": round(ce_norm, 5),
            "canonical_shard0_top1_acc": round(top1_norm, 5),
            "delta_ce_drop_even_consensus": round(ce_drop_even - ce_norm, 5),
            "delta_ce_drop_odd_disagreement": round(ce_drop_odd - ce_norm, 5),
            "wall_sec": round(wall_s, 2),
        }
        out.append(rec)
        print(
            f"  [{arm_name:26s}] BOS_starts={bos_pct:5.1f}% | ValCE={ce_norm:.4f} | "
            f"dCE_even={rec['delta_ce_drop_even_consensus']:+.4f} | "
            f"dCE_odd={rec['delta_ce_drop_odd_disagreement']:+.4f}",
            flush=True,
        )
        del adapter
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation-steps", type=int, default=200)
    p.add_argument("--ckpt-eval-tokens", type=int, default=131_072)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_W80_100M_CKPT)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave81_bos_shard_packer_audit.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    shards = discover_available_fineweb_shards(max_shards=9)
    shard0 = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    print(f"[cross_window_bos_aligned_shard_packer_inspector] Auditing {len(shards)} shards...")

    trunc_stats = audit_fineweb_shard_bos_truncation_stats(shards + (shard0,))
    print(
        f"  Doc lengths: median={trunc_stats['doc_length_tokens']['p50_median']} tok, "
        f"mean={trunc_stats['doc_length_tokens']['mean']} tok, "
        f"T=1024 mid-doc starts={trunc_stats['strided_window_orphan_rates']['T=1024']['pct_windows_starting_mid_doc']}%"
    )

    ckpt_boundary = evaluate_checkpoint_window_boundary_effects(
        args.checkpoint, shard0, args.ckpt_eval_tokens, device
    )
    ablation = (
        run_packing_and_rms_schur_ablation(args.ablation_steps, device)
        if args.ablation_steps > 0
        else []
    )

    payload = {
        "script": "cross_window_bos_aligned_shard_packer_inspector.py",
        "wave_id": "W81",
        "plan_id": "EXPERIMENT_PLAN_101",
        "corpus_bos_and_truncation_audit": trunc_stats,
        "wave80_100m_checkpoint_boundary_audit": ckpt_boundary,
        "packing_and_rms_schur_ablation": ablation,
        "status": "ok",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[cross_window_bos_aligned_shard_packer_inspector] Saved -> {args.json_out}")


if __name__ == "__main__":
    main()
