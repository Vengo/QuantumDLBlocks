#!/usr/bin/env python3
"""Master `Wave 80` Width (`d=384, 512`) & `T=1024` `<BOS>` `FlexAttention` Scaling Runner (`EXPERIMENT_PLAN_100.md`).

Executes:
1. Iso-token (`16,384` tok/step x `400` steps = `6.55M` tokens) `S0..S3` width x context sprints:
   - `S0`: `6L, d=256 (D=512), B=32, T=512`
   - `S1`: `6L, d=256 (D=512), B=16, T=1024`
   - `S2`: `6L, d=384 (D=768), B=16, T=1024` (`2.25x` trunk capacity)
   - `S3`: `6L, d=512 (D=1024), B=16 (mb=8, ga=2), T=1024` (`4.00x` trunk capacity)
2. Query-masked (`q_mask`) `50,257`-vocab Fuzzy Induction ($T \\in \\{64, 128, 256\\}$) & `MQAR` ($K \\in \\{4, 8\\}$)
   probes verifying context-invariant `raw_emb` copy persistence (`>= 98%–100%` Step 0 & post-train).
3. `100,000,000`-token (`100M`) `WSD` speedrun + chunked Official `10,485,760`-token Shard-0 evaluation
   on the winning wide `T=1024` model (`S2` / `S3` / `auto`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    REPO_ROOT,
    W80_BASE_SEQ_LEN,
    W80_CONFIRM_100M_TOKENS,
    W80_LONG_SEQ_LEN,
    KnownArchitectureKind,
    SyntheticProbeConfig,
    TeacherReferenceProfile,
    Wave80ScaleVariantKind,
    Wave80SpeedrunConfig,
    Wave80SprintConfig,
    build_empirical_zipf_decile_map,
    build_known_architecture_adapter,
    build_shard0_validation_packs,
    build_teacher_reference_profile,
    run_wave80_iso_token_scaling_sprint,
    run_wave80_masked_induction_and_mqar_probes,
    run_wave80_multishard_wsd_speedrun,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=str, default="all")
    parser.add_argument("--sprint-steps", type=int, default=400)
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--confirm-tokens", type=int, default=W80_CONFIRM_100M_TOKENS)
    parser.add_argument("--confirm-variant", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave80_width_context_scaling_summary.json",
    )
    return parser.parse_args()


def _resolve_variants(spec_str: str) -> list[Wave80ScaleVariantKind]:
    """Parse `--variants` (`all` or comma-separated enum values)."""
    if spec_str.strip().lower() == "all":
        return [
            Wave80ScaleVariantKind.S0_D256_6L_T512,
            Wave80ScaleVariantKind.S1_D256_6L_T1024,
            Wave80ScaleVariantKind.S2_D384_6L_T1024,
            Wave80ScaleVariantKind.S3_D512_6L_T1024,
        ]
    by_val = {v.value: v for v in Wave80ScaleVariantKind}
    return [by_val[tok.strip()] for tok in spec_str.split(",") if tok.strip()]


def _select_confirm_variant(
    arg_val: str,
    sprint_rows: list[dict[str, Any]],
) -> Wave80ScaleVariantKind:
    """Select `100M` speedrun variant (`auto` picks Pareto-optimal wide `T=1024` between `S2` & `S3`)."""
    if arg_val.strip().lower() != "auto":
        return Wave80ScaleVariantKind(arg_val.strip())
    by_v = {r["variant"]: r for r in sprint_rows}
    s2 = by_v.get(Wave80ScaleVariantKind.S2_D384_6L_T1024.value)
    s3 = by_v.get(Wave80ScaleVariantKind.S3_D512_6L_T1024.value)
    if s2 is not None and s3 is not None:
        ce_gain = float(s2["final_slow_ema_val_ce"]) - float(s3["final_slow_ema_val_ce"])
        if float(s3["tok_per_s"]) >= 14000.0 and ce_gain >= 0.035:
            return Wave80ScaleVariantKind.S3_D512_6L_T1024
    return Wave80ScaleVariantKind.S2_D384_6L_T1024


def _build_550m_ref_profiles(
    val_packs: dict[int, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[int, TeacherReferenceProfile]:
    """Compute `550M` teacher reference profiles on both `T=512` and `T=1024` `16k`-tok packs."""
    teacher = build_known_architecture_adapter(KnownArchitectureKind.TEACHER_550M, device=device)
    profiles: dict[int, TeacherReferenceProfile] = {}
    for seq_t, (xv, yv) in val_packs.items():
        mb = 4 if seq_t >= W80_LONG_SEQ_LEN else 8
        profiles[seq_t] = build_teacher_reference_profile(teacher, xv, yv, micro_batch=mb)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return profiles


def _save_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Write `payload` atomically to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    """Execute `Wave 80` iso-token sprints, query-masked probes, and `100M` `WSD` speedrun."""
    args = parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    print(f"=== Wave 80 Width & Context Scaling Suite on {dev} ===", flush=True)
    val_packs = build_shard0_validation_packs()
    decile_map = build_empirical_zipf_decile_map(device=torch.device("cpu"))
    ref_profiles = _build_550m_ref_profiles(val_packs, device=dev)
    print(
        f"  [550M Teacher Anchor] T=512 CE={ref_profiles[W80_BASE_SEQ_LEN].anchor_val_ce:.4f} | "
        f"T=1024 CE={ref_profiles[W80_LONG_SEQ_LEN].anchor_val_ce:.4f}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "wave_id": "W80",
        "plan_id": "EXPERIMENT_PLAN_100",
        "teacher_550m_t512_ce": round(ref_profiles[W80_BASE_SEQ_LEN].anchor_val_ce, 5),
        "teacher_550m_t1024_ce": round(ref_profiles[W80_LONG_SEQ_LEN].anchor_val_ce, 5),
        "iso_token_sprints": [],
        "masked_induction_probes": [],
        "masked_mqar_probes": [],
        "speedrun_100m": None,
    }

    existing_sprints: dict[str, dict[str, Any]] = {}
    if args.json_out.exists():
        try:
            prev = json.loads(args.json_out.read_text(encoding="utf-8"))
            for r in prev.get("iso_token_sprints", []):
                if int(r.get("steps", -1)) == int(args.sprint_steps):
                    existing_sprints[str(r["variant"])] = r
        except Exception:
            existing_sprints = {}

    variants = _resolve_variants(args.variants)
    sprint_cfg = Wave80SprintConfig(
        steps=int(args.sprint_steps),
        eval_interval=max(1, min(100, int(args.sprint_steps) // 4)),
    )
    for v in variants:
        if int(args.sprint_steps) <= 0:
            break
        if v.value in existing_sprints:
            cached_r = existing_sprints[v.value]
            print(
                f"\n>>> Reusing Completed Sprint: {v.value} "
                f"(Hot={cached_r['final_hot_val_ce']:.4f}, {cached_r['tok_per_s']:,.1f} tok/s) <<<",
                flush=True,
            )
            payload["iso_token_sprints"].append(cached_r)
            continue
        print(f"\n>>> Running Iso-Token Sprint: {v.value} ({sprint_cfg.steps} steps @ 16,384 tok) <<<", flush=True)
        row = run_wave80_iso_token_scaling_sprint(
            v,
            sprint_cfg=sprint_cfg,
            val_packs=val_packs,
            decile_map=decile_map,
            ref_profiles=ref_profiles,
            device=dev,
        )
        payload["iso_token_sprints"].append(row)
        _save_atomic_json(args.json_out, payload)

    if not args.skip_probes:
        probe_variants = [
            Wave80ScaleVariantKind.S0_D256_6L_T512,
            Wave80ScaleVariantKind.S2_D384_6L_T1024,
        ]
        print("\n>>> Running Query-Masked 50,257-Vocab Fuzzy Induction & MQAR Probes <<<", flush=True)
        ind_res, mqar_res = run_wave80_masked_induction_and_mqar_probes(
            probe_variants, cfg=SyntheticProbeConfig(), device=dev
        )
        payload["masked_induction_probes"] = ind_res
        payload["masked_mqar_probes"] = mqar_res
        for r in ind_res:
            print(
                f"  [Induction] {r['variant']} T={r['seq_len']:3d}: Step0={100*r['step0_zero_shot_top1_acc']:.1f}% -> "
                f"PostTrain={100*r['induction_query_top1_acc']:.1f}% (CE={r['induction_query_ce']:.4f}, "
                f"Trap={100*r['pre_bos_false_trap_rate']:.2f}%)",
                flush=True,
            )
        for r in mqar_res:
            print(
                f"  [MQAR]      {r['variant']} K={r['num_pairs']:2d}: Top1={100*r['mqar_top1_acc']:.1f}% "
                f"(CE={r['mqar_ce']:.4f})",
                flush=True,
            )
        _save_atomic_json(args.json_out, payload)

    if int(args.confirm_tokens) > 0:
        chosen = _select_confirm_variant(args.confirm_variant, payload["iso_token_sprints"])
        print(
            f"\n>>> Launching {int(args.confirm_tokens):,}-Token WSD Speedrun on {chosen.value} <<<",
            flush=True,
        )
        spin_cfg = Wave80SpeedrunConfig(target_tokens=int(args.confirm_tokens), eval_interval=500)
        spin_res = run_wave80_multishard_wsd_speedrun(
            chosen,
            spin_cfg=spin_cfg,
            val_packs=val_packs,
            decile_map=decile_map,
            ref_profiles=ref_profiles,
            device=dev,
        )
        payload["speedrun_100m"] = spin_res
        ev = spin_res["official_shard0_eval"]
        ev512 = spin_res["official_shard0_eval_t512"]
        print(
            f"\n=== Wave 80 Official 10,485,760-Token Shard-0 Result ({chosen.value}) ===\n"
            f"  Native T={spin_res['seq_len']}: Val CE = {ev['official_shard0_val_ce']:.5f} "
            f"(PPL={ev['official_shard0_val_ppl']:.2f}, Top-1={ev['official_shard0_top1_pct']:.2f}%)\n"
            f"  Eval   T=512 : Val CE = {ev512['official_shard0_val_ce']:.5f} "
            f"(Top-1={ev512['official_shard0_top1_pct']:.2f}%)",
            flush=True,
        )

    payload["status"] = "ok"
    payload["total_suite_wall_sec"] = round(time.perf_counter() - t0, 2)
    _save_atomic_json(args.json_out, payload)
    print(f"\n[Wave 80 Suite Complete -> {args.json_out} ({payload['total_suite_wall_sec']}s)]", flush=True)


if __name__ == "__main__":
    main()
