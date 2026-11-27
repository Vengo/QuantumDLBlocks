#!/usr/bin/env python3
"""Large-Batch ($16\\text{K} \\to 524\\text{K}$), Step-Size (`LR`), & `8xH100` Scaling Profiler (`Wave 81`).

Directly answers the four `Wave 81` (`EXPERIMENT_PLAN_101.md`) scaling questions:
1. Measures empirical McCandlish critical batch size $B_{\\text{simple}}(L)$ and 5-step `PolarExpress`
   update directional cosine $\\cos(\\operatorname{Polar}(G_B), \\operatorname{Polar}(G_{262\\text{K}}))$ across
   $B \\in \\{8\\text{K}, 16\\text{K}, 32\\text{K}, 65\\text{K}, 131\\text{K}, 262\\text{K}\\}$ at both early training
   and the mature `100M`-token (`4.15` Val CE) `Wave 80` checkpoint.
2. Sweeps step-size multipliers (`lr_scale` $\\in \\{1.00, 1.35, 1.70, 2.10\\}$) at `B = 16,384` vs
   `4x` batch `B = 65,536` (`lr_scale` $\\in \\{1.00, 1.85, 2.35\\}$) and dynamic batch ramp
   `16K -> 32K -> 65K` on matched `6.55M`-token `FineWeb` `WSD` sprints.
3. Projects `8xH100 SXM5 80GB` zero-grad-accum batch sizes (`262K`–`524K` tok/step), peak step sizes,
   wall-clock minutes, and Official Shard-0 Val CE trajectories across `300M / 900M / 1.8B` tokens.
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

from qdlblocks.benchmarks.architecture_xray_diagnostics import load_fineweb_token_slice
from qdlblocks.benchmarks.wave80_scaling_runner import build_shard0_validation_packs
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import (
    Wave80ScaleVariantKind,
    build_wave80_variant_adapter,
    get_wave80_scale_spec,
)
from qdlblocks.benchmarks.wave81_batch_lr_and_h100_scaling_lab import (
    BatchSweepArmSpec,
    profile_gradient_noise_and_polar_cosine,
    project_8xh100_speedrun_configurations,
    run_batch_and_lr_iso_token_sweep,
)

DEFAULT_W80_100M_CKPT = (
    REPO_ROOT
    / ".cache"
    / "checkpoints"
    / "wave80"
    / "w80_w80_s2_d384_6l_t1024_100m_wsd_spin_final.pt"
)


def build_default_sweep_arms() -> list[BatchSweepArmSpec]:
    """Return the 8-arm `(batch_size, lr_scale, batch_ramp)` experimental matrix (`<= 8` args)."""
    return [
        BatchSweepArmSpec(
            arm_id="b16k_lr1p00_base",
            label="B=16K, lr_scale=1.00x (Muon=0.0350, Wave 80 baseline)",
            batch_tokens=16384,
            lr_scale=1.00,
        ),
        BatchSweepArmSpec(
            arm_id="b16k_lr1p35",
            label="B=16K, lr_scale=1.35x (Muon=0.0473)",
            batch_tokens=16384,
            lr_scale=1.35,
        ),
        BatchSweepArmSpec(
            arm_id="b16k_lr1p70",
            label="B=16K, lr_scale=1.70x (Muon=0.0595)",
            batch_tokens=16384,
            lr_scale=1.70,
        ),
        BatchSweepArmSpec(
            arm_id="b16k_lr2p10",
            label="B=16K, lr_scale=2.10x (Muon=0.0735, small-batch ceiling probe)",
            batch_tokens=16384,
            lr_scale=2.10,
        ),
        BatchSweepArmSpec(
            arm_id="b65k_lr1p00_unscaled",
            label="B=65K (4x), lr_scale=1.00x (Unscaled LR control)",
            batch_tokens=65536,
            lr_scale=1.00,
        ),
        BatchSweepArmSpec(
            arm_id="b65k_lr1p85_sqrt",
            label="B=65K (4x), lr_scale=1.85x (McCandlish sqrt(B) LR, Muon=0.0648)",
            batch_tokens=65536,
            lr_scale=1.85,
        ),
        BatchSweepArmSpec(
            arm_id="b65k_lr2p35_high",
            label="B=65K (4x), lr_scale=2.35x (Large-batch high LR, Muon=0.0823)",
            batch_tokens=65536,
            lr_scale=2.35,
        ),
        BatchSweepArmSpec(
            arm_id="b16k_to_65k_ramp",
            label="Scheduled Ramp B=16K(1.35x) -> 32K(1.75x) -> 65K(2.15x)",
            batch_tokens=16384,
            lr_scale=1.35,
            batch_ramp_stages=((0.0, 16384, 1.35), (0.45, 32768, 1.75), (0.75, 65536, 2.15)),
        ),
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-micro-batches", type=int, default=32)
    p.add_argument("--sweep-tokens", type=int, default=6_553_600)
    p.add_argument(
        "--sweep-variant",
        type=str,
        default=Wave80ScaleVariantKind.S0_D256_6L_T512.value,
        choices=[v.value for v in Wave80ScaleVariantKind],
    )
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_W80_100M_CKPT)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave81_batch_lr_and_8xh100_profile.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    shard1 = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_train_000001.bin"
    shard2 = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_train_000002.bin"

    # 1. Early-training regime (30 warmup steps ~ 0.49M tokens on S2 d=384, T=1024)
    print("[large_batch_and_lr_scaling_law_profiler] Profiling EARLY regime (S2 6L d=384 T=1024)...")
    early_adapter = build_wave80_variant_adapter(
        Wave80ScaleVariantKind.S2_D384_6L_T1024, device=device, enable_compile=True
    )
    warm_tok = load_fineweb_token_slice("fineweb_train_000001.bin", num_tokens=30 * 16384 + 2048)
    for s in range(1, 31):
        off = (s - 1) * 16384
        sl = warm_tok[off : off + 16385]
        early_adapter.train_step(sl[:-1].view(16, 1024).to(device), sl[1:].view(16, 1024).to(device), s, 200)
    n_mb_4k = int(args.num_micro_batches) * 2
    early_noise = profile_gradient_noise_and_polar_cosine(
        early_adapter.model,
        shard_path=shard1,
        seq_len=1024,
        micro_batch_seqs=4,
        num_micro_batches=n_mb_4k,
        token_offset=1_000_000,
        regime_label="early_0p5m_tokens_s2_d384",
    )
    print(
        f"  Early B_simple (Muon trunk) = {early_noise['b_simple_muon_trunk_tokens']:,.0f} tok "
        f"(loss={early_noise['mean_loss_nll']:.4f})"
    )
    del early_adapter
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Mature 100M-token checkpoint regime (4.15 Val CE on S2 d=384, T=1024)
    mature_noise = None
    b_crit_for_h100 = 220_000.0
    if args.checkpoint.exists():
        print("[large_batch_and_lr_scaling_law_profiler] Profiling MATURE 100M checkpoint regime...")
        blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        mat_adapter = build_wave80_variant_adapter(
            Wave80ScaleVariantKind(blob["variant"]), device=device, enable_compile=True
        )
        state_dict = blob.get("model_state_dict") or blob["model_state"]
        mat_adapter.model.load_state_dict(state_dict, strict=True)
        mature_noise = profile_gradient_noise_and_polar_cosine(
            mat_adapter.model,
            shard_path=shard2 if shard2.exists() else shard1,
            seq_len=1024,
            micro_batch_seqs=4,
            num_micro_batches=n_mb_4k,
            token_offset=2_000_000,
            regime_label="mature_100m_ckpt_4p15ce_s2_d384",
        )
        b_crit_for_h100 = max(
            131_072.0, float(mature_noise["b_simple_muon_trunk_tokens"])
        )
        print(
            f"  Mature 100M B_simple (Muon trunk) = {mature_noise['b_simple_muon_trunk_tokens']:,.0f} tok "
            f"(loss={mature_noise['mean_loss_nll']:.4f})"
        )
        del mat_adapter
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Controlled Iso-Token (batch_size x lr_scale x batch_ramp) sweep
    sweep_results = []
    if args.sweep_tokens > 0:
        s_var = Wave80ScaleVariantKind(args.sweep_variant)
        s_spec = get_wave80_scale_spec(s_var)
        val_packs = build_shard0_validation_packs()
        print(
            f"[large_batch_and_lr_scaling_law_profiler] Running {args.sweep_tokens/1e6:.2f}M-tok "
            f"8-arm batch x LR sweep on {s_var.value}..."
        )
        sweep_results = run_batch_and_lr_iso_token_sweep(
            arms=build_default_sweep_arms(),
            variant=s_var,
            total_tokens_budget=args.sweep_tokens,
            val_pack=val_packs[s_spec.seq_len],
            device=device,
        )

    # 4. 8xH100 SXM5 80GB batch envelope & Shard-0 Val CE trajectory table
    h100_projections = project_8xh100_speedrun_configurations(b_crit_mature_tokens=b_crit_for_h100)

    payload = {
        "script": "large_batch_and_lr_scaling_law_profiler.py",
        "wave_id": "W81",
        "plan_id": "EXPERIMENT_PLAN_101",
        "early_regime_gradient_noise": early_noise,
        "mature_100m_regime_gradient_noise": mature_noise,
        "iso_token_batch_and_lr_sweep": sweep_results,
        "eight_x_h100_80gb_projections": h100_projections,
        "status": "ok",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[large_batch_and_lr_scaling_law_profiler] Saved -> {args.json_out}")


if __name__ == "__main__":
    main()
