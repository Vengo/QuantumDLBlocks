#!/usr/bin/env python3
"""Master `Wave 81` (`300M–900M` Token) Accelerated Wide `T=1024` Speedrun CLI (`EXPERIMENT_PLAN_101.md`).

Launches `Wave81AcceleratedBatonLM` across up to 9 cached `FineWeb` shards (`900M` tokens) with:
- Blackwell `SM120` `float8_e4m3fn` (`fp8_head_and_mlp` / `fp8_lm_head`) or `bf16_padded` (`50,304`) GEMMs,
- Selectable `strided_legacy`, `bos_aligned_100pct`, or `hybrid_50pct_bos` shard packing,
- Born-amplitude coordinate-RMS-matched Complementary Schur routing (`RMSMatchedInAttentionSchurRouter`),
- Tuned `lr_scale` and optional dynamic batch-size ramp (`--batch-ramp`), and
- Full `10,485,760`-token Official `FineWeb` Shard-0 validation + Stratified Nat-Gap X-Ray.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    KnownArchitectureKind,
    TEACHER_550M_CKPT_PATH,
    TeacherReferenceProfile,
    build_empirical_zipf_decile_map,
    build_known_architecture_adapter,
    build_teacher_reference_profile,
)
from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave80_scaling_runner import build_shard0_validation_packs
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import (
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    Wave80ScaleVariantKind,
)
from qdlblocks.benchmarks.wave81_speedrun_runner import (
    W81_DEFAULT_SPEEDRUN_TOKENS,
    Wave81SpeedrunSpec,
    evaluate_saved_wave81_speedrun_checkpoint,
    run_wave81_accelerated_wsd_speedrun,
)


def _parse_batch_ramp(raw: str) -> tuple[tuple[float, int, float], ...] | None:
    """Parse `'0.0:16384:1.35,0.45:32768:1.75,0.75:65536:2.10'` into stage tuples (`<= 8` args)."""
    txt = raw.strip()
    if not txt or txt.lower() == "none":
        return None
    stages: list[tuple[float, int, float]] = []
    for item in txt.split(","):
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3:
            raise ValueError(f"Invalid --batch-ramp entry '{item}'; expected tau:batch_tokens:lr_scale")
        stages.append((float(parts[0]), int(parts[1]), float(parts[2])))
    return tuple(stages)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variant",
        type=str,
        default=Wave80ScaleVariantKind.S2_D384_6L_T1024.value,
        choices=[v.value for v in Wave80ScaleVariantKind],
    )
    p.add_argument("--target-tokens", type=int, default=W81_DEFAULT_SPEEDRUN_TOKENS)
    p.add_argument(
        "--precision-mode",
        type=str,
        default="bf16_padded",
        choices=["bf16_unpadded", "bf16_padded", "fp8_lm_head", "fp8_head_and_mlp"],
    )
    p.add_argument(
        "--packing-mode",
        type=str,
        default="bos_aligned_100pct",
        choices=["strided_legacy", "bos_aligned_100pct", "hybrid_50pct_bos"],
    )
    p.add_argument("--disable-rms-schur", action="store_true")
    p.add_argument("--lr-scale", type=float, default=1.00)
    p.add_argument(
        "--batch-ramp",
        type=str,
        default="none",
        help="Optional 'tau:batch_tok:lr_scale,...' dynamic batch schedule",
    )
    p.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    p.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    p.add_argument("--eval-only-checkpoint", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave81_wide_speedrun_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    val_packs = build_shard0_validation_packs()
    decile_map = build_empirical_zipf_decile_map(device=device)
    ref_profiles: dict[int, TeacherReferenceProfile] = {}
    if TEACHER_550M_CKPT_PATH.exists():
        teacher = build_known_architecture_adapter(KnownArchitectureKind.TEACHER_550M, device=device)
        xv512, yv512 = val_packs[W80_BASE_SEQ_LEN]
        prof512 = build_teacher_reference_profile(teacher, xv512, yv512, micro_batch=4)
        ref_profiles[W80_BASE_SEQ_LEN] = prof512
        xv1024, _ = val_packs[W80_LONG_SEQ_LEN]
        if prof512.token_nll.numel() == xv1024.numel():
            ref_profiles[W80_LONG_SEQ_LEN] = TeacherReferenceProfile(
                anchor_name=prof512.anchor_name,
                anchor_val_ce=prof512.anchor_val_ce,
                token_nll=prof512.token_nll.reshape_as(xv1024),
                token_entropy=prof512.token_entropy.reshape_as(xv1024),
            )
        del teacher
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    if args.eval_only_checkpoint is not None:
        print(
            f"[run_wave81_wide_accelerated_speedrun] Evaluating saved checkpoint {args.eval_only_checkpoint}..."
        )
        summary = evaluate_saved_wave81_speedrun_checkpoint(
            checkpoint_path=args.eval_only_checkpoint,
            val_packs=val_packs,
            decile_map=decile_map,
            ref_profiles=ref_profiles,
            device=device,
            shard0_val_tokens=args.shard0_val_tokens,
        )
    else:
        spec = Wave81SpeedrunSpec(
            variant=Wave80ScaleVariantKind(args.variant),
            target_tokens=args.target_tokens,
            precision_mode=args.precision_mode,  # type: ignore[arg-type]
            packing_mode=args.packing_mode,  # type: ignore[arg-type]
            rms_matched_schur=not args.disable_rms_schur,
            lr_scale=args.lr_scale,
            batch_ramp_stages=_parse_batch_ramp(args.batch_ramp),
            eval_interval_tokens=args.eval_interval_tokens,
        )
        print(
            f"[run_wave81_wide_accelerated_speedrun] Launching {args.target_tokens/1e6:.1f}M-tok "
            f"speedrun ({spec.variant.value}, {spec.precision_mode}, {spec.packing_mode}, lr={spec.lr_scale:.2f}x)..."
        )
        summary = run_wave81_accelerated_wsd_speedrun(
            spec=spec,
            val_packs=val_packs,
            decile_map=decile_map,
            ref_profiles=ref_profiles,
            device=device,
            seed=args.seed,
            shard0_val_tokens=args.shard0_val_tokens,
        )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[run_wave81_wide_accelerated_speedrun] DONE! Official 10.49M Shard-0 Val CE (T=1024) = "
        f"{summary['official_10m_shard0_t1024']['official_shard0_val_ce']:.5f} -> {args.json_out}"
    )


if __name__ == "__main__":
    main()
