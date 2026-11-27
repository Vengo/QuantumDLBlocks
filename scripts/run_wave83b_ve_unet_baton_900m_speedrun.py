#!/usr/bin/env python3
"""Master `Wave 83B` `8L, d=512, T=1024` `900M` Speedrun + Trajectory Soup CLI (`EXPERIMENT_PLAN_104.md`).

Executes the full `900,000,000`-token 9-shard `FineWeb` speedrun (`fineweb_train_000001..000009.bin`)
on `Wave83BValueEmbedGatedUNetBatonLM` featuring:
  1. Strictly monotone non-dying `monotone_leaky_boson` (`0` dead Boson-MLP layers),
  2. Mirror-symmetric head-normalized `value_embeds` (`K_ve` banks shared across `(l, L-1-l)`),
  3. RMS-matched per-head input-gated U-Net skip connections (`RMSMatchedHeadGatedUNetSkip`), and
  4. Closed-loop `DynamicThermalGapBatchController`, `1%` WSD linear quench floor, certified
     `100M / 300M / 600M / 900M` Official `10,485,760`-token `FineWeb` Shard-0 checkpoints, and
     automatic zero-cost pre-quench `SlowEMA <-> 900M_Final` trajectory soup certification.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from qdlblocks.benchmarks import (
    BosonActivationKind,
    KnownArchitectureKind,
    REPO_ROOT,
    TeacherReferenceProfile,
    UNetSkipRoutingKind,
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    W82_DEFAULT_900M_TOKENS,
    W83B_WSD_MIN_LR_FLOOR,
    Wave82ScaleVariantKind,
    Wave83BArchSpec,
    Wave83BSpeedrunConfig,
    build_empirical_zipf_decile_map,
    build_known_architecture_adapter,
    build_shard0_validation_packs,
    build_teacher_reference_profile,
    get_wave82_scale_spec,
    run_wave83b_closed_loop_900m_speedrun,
)
from qdlblocks.benchmarks.architecture_xray_diagnostics import TEACHER_550M_CKPT_PATH
from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS


def parse_args() -> argparse.Namespace:
    """Parse CLI options (`<= 8` arguments)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        type=str,
        default=Wave82ScaleVariantKind.S4_D512_8L_T1024.value,
        choices=[v.value for v in Wave82ScaleVariantKind],
    )
    parser.add_argument("--num-ve-banks", type=int, default=3)
    parser.add_argument("--target-tokens", type=int, default=W82_DEFAULT_900M_TOKENS)
    parser.add_argument("--max-batch-tokens", type=int, default=131_072)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave83b_8l_d512_900m_summary.json",
    )
    return parser.parse_args()


def main() -> None:
    """Launch the `Wave 83B` `8L, d=512, T=1024` `900M` closed-loop speedrun."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    variant = Wave82ScaleVariantKind(args.variant)
    scale_spec = get_wave82_scale_spec(variant)

    val_packs = build_shard0_validation_packs(num_tokens=16_384)
    if scale_spec.seq_len not in val_packs:
        xv0, yv0 = val_packs[W80_LONG_SEQ_LEN]
        n_s = max(1, xv0.numel() // scale_spec.seq_len)
        val_packs[scale_spec.seq_len] = (
            xv0.reshape(-1)[: n_s * scale_spec.seq_len].view(n_s, scale_spec.seq_len),
            yv0.reshape(-1)[: n_s * scale_spec.seq_len].view(n_s, scale_spec.seq_len),
        )
    decile_map = build_empirical_zipf_decile_map(device=device)

    ref_profiles: dict[int, TeacherReferenceProfile] = {}
    if TEACHER_550M_CKPT_PATH.exists():
        teacher = build_known_architecture_adapter(
            KnownArchitectureKind.TEACHER_550M, device=device
        )
        xv512, yv512 = val_packs[W80_BASE_SEQ_LEN]
        prof512 = build_teacher_reference_profile(teacher, xv512, yv512, micro_batch=4)
        ref_profiles[W80_BASE_SEQ_LEN] = prof512
        for s_len, (xvs, _) in val_packs.items():
            if s_len != W80_BASE_SEQ_LEN and prof512.token_nll.numel() == xvs.numel():
                ref_profiles[s_len] = TeacherReferenceProfile(
                    anchor_name=prof512.anchor_name,
                    anchor_val_ce=prof512.anchor_val_ce,
                    token_nll=prof512.token_nll.reshape_as(xvs),
                    token_entropy=prof512.token_entropy.reshape_as(xvs),
                )
        del teacher
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    arch_spec = Wave83BArchSpec(
        scale_variant=variant,
        boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
        unet_skip_mode=UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED,
        num_ve_banks=int(args.num_ve_banks),
        precision_mode="bf16_padded",
        compile_backbone=True,
        compile_epilogue=True,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    cfg = Wave83BSpeedrunConfig(
        arch_spec=arch_spec,
        target_tokens=int(args.target_tokens),
        packing_mode="bos_aligned_100pct",
        max_batch_tokens=int(args.max_batch_tokens),
        str_threshold=0.16,
        eval_interval_tokens=int(args.eval_interval_tokens),
        enable_trajectory_soup=True,
    )
    summary = run_wave83b_closed_loop_900m_speedrun(
        cfg=cfg,
        val_packs=val_packs,
        decile_map=decile_map,
        ref_profiles=ref_profiles,
        device=device,
        summary_json_path=args.json_out,
        shard0_val_tokens=int(args.shard0_val_tokens),
    )
    print(
        f"\n[COMPLETED Wave 83B] {summary['run_key']} | "
        f"Best Official 10.49M Shard-0 (T=1024) = {summary['official_10m_shard0_t1024']['official_shard0_val_ce']:.5f} "
        f"(Single Final = {summary['official_10m_shard0_t1024_single_final']['official_shard0_val_ce']:.5f}) | "
        f"DeadNeurons = {summary['boson_ve_and_skip_telemetry']['total_pos_cone_dead_neurons']} | "
        f"Speed = {summary['tok_per_s']:,.1f} tok/s | Saved -> {args.json_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
