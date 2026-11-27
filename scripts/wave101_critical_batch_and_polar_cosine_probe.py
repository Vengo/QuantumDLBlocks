#!/usr/bin/env python3
"""Critical Batch Size (`B_simple`) & PolarExpress Directional Cosine Probe (`Wave 101` / `Plan 121`).

Directly measures on `Wave100WideQuantumGPT` (`8L x d_c = 1024`, `VE-128`) at Step 0 and any
saved checkpoint (e.g., `.cache/w100_arm5_8l_d1024_ve128_ckpt.pt` @ `65.54M` tokens):
1. Unbiased McCandlish Gradient Noise Scale `B_simple = Tr(Sigma) / ||G||^2` (overall + per
   parameter group: `trunk_muon`, `readout_head`, `phase_tables`) using `K` independent
   micro-batches (`B_small = 4,096` -> `B_big = 262,144` tokens).
2. `StiefelMuon` Joint-Complex 5-step `PolarExpress` update directional cosine
   `cos(Polar(G_B), Polar(G_262K))` across `B in {4K, 8K, 16K, 32K, 65K, 131K}` on representative
   early/mid/late complex trunk matrices.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    discover_available_fineweb_shards,
)
from qdlblocks.functional import complex_polar_express_orth  # noqa: E402
from qdlblocks.models.wave100_wide_quantum_gpt import (  # noqa: E402
    WAVE100_BIPARTITE_MAT_32,
    WAVE100_HEAD_DIM_FIXED,
    Wave100WideQuantumConfig,
    Wave100WideQuantumGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_121.md Section 3
# ==============================================================================
W101_PROBE_SEQ_LEN: int = 1024
W101_PROBE_MICRO_BATCH: int = 2
W101_PROBE_NUM_MICROBATCHES: int = 128
W101_PROBE_PREFIX_STEPS: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)
W101_PROBE_POLAR_STEPS: int = 5
W101_PROBE_DEFAULT_SEED: int = 1337
W101_PROBE_DEFAULT_CKPT: Path = REPO_ROOT / ".cache" / "w100_arm5_8l_d1024_ve128_ckpt.pt"


def _classify_param_group(name: str) -> str:
    low = name.lower()
    if "phase_fp32" in low:
        return "phase_tables"
    if "readout" in low:
        return "readout_head"
    if "blocks." in low:
        return "trunk_muon"
    return "other"


def _select_polar_probe_pairs(model: Wave100WideQuantumGPT) -> list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]]:
    """Pick 3 representative complex Stiefel/trunk weight pairs (L0, mid, last) for PolarExpress cosine."""
    n_l = len(model.blocks)
    idxs = sorted({0, n_l // 2, n_l - 1})
    pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]] = []
    for li in idxs:
        mlp = model.blocks[li].mlp
        pairs.append((f"L{li}.mlp.stiefel_up", mlp.stiefel_up_re, mlp.stiefel_up_im))
        out_p = model.blocks[li].out_proj
        pairs.append((f"L{li}.attn.out_proj", out_p.weight_re, out_p.weight_im))
    return pairs


def _compute_b_simple(
    sum_small_norm2: float,
    big_norm2: float,
    k_batches: int,
    b_small: int,
) -> dict[str, float]:
    """Compute exact unbiased McCandlish signal S, noise N, and B_simple = N / S."""
    mean_small = sum_small_norm2 / float(k_batches)
    b_big = float(k_batches * b_small)
    bs = float(b_small)
    denom_s = b_big - bs
    sig_s = (b_big * big_norm2 - bs * mean_small) / max(denom_s, 1.0)
    noise_n = (mean_small - big_norm2) / max((1.0 / bs) - (1.0 / b_big), 1.0e-12)
    b_simple = noise_n / max(sig_s, 1.0e-18) if sig_s > 0.0 else float("inf")
    return {
        "signal_g2": sig_s,
        "noise_tr_sigma": noise_n,
        "b_simple_tokens": round(b_simple, 1) if sig_s > 0.0 else -1.0,
    }


def _polar_cosine(
    g_re: torch.Tensor,
    g_im: torch.Tensor,
    ref_u_re: torch.Tensor,
    ref_u_im: torch.Tensor,
) -> float:
    u_re, u_im = complex_polar_express_orth(
        g_re.float(), g_im.float(), steps=W101_PROBE_POLAR_STEPS, compute_dtype=torch.float32
    )
    dot = float((u_re * ref_u_re + u_im * ref_u_im).sum().item())
    n1 = float(torch.sqrt((u_re.square() + u_im.square()).sum()).item())
    n2 = float(torch.sqrt((ref_u_re.square() + ref_u_im.square()).sum()).item())
    return dot / max(n1 * n2, 1.0e-12)


def probe_checkpoint(
    label: str,
    ckpt_path: Path | None,
    num_microbatches: int,
    micro_batch: int,
    seq_len: int,
    shard_step_offset: int,
) -> dict[str, Any]:
    """Measure `B_simple` and PolarExpress update cosine on one model state (`<= 8` args)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(W101_PROBE_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(W101_PROBE_DEFAULT_SEED)

    if ckpt_path is not None:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_dict = dict(blob["cfg"])
        cfg_dict["bfloat16_weights"] = device.type == "cuda"
        cfg_dict["use_triton_attn"] = device.type == "cuda"
        cfg_dict["use_triton_ce"] = device.type == "cuda"
        cfg = Wave100WideQuantumConfig(**cfg_dict)
        model = Wave100WideQuantumGPT(cfg)
        model.load_state_dict(blob["model"], strict=True)
        tokens_seen = int(blob.get("tokens_seen", 0))
        del blob
    else:
        cfg = Wave100WideQuantumConfig(
            complex_dim=1024,
            num_layers=8,
            num_heads=1024 // WAVE100_HEAD_DIM_FIXED,
            ve_num_phases=128,
            bipartite_mat_dim=WAVE100_BIPARTITE_MAT_32,
            readout_chunk_tokens=2048,
            bfloat16_weights=(device.type == "cuda"),
            use_triton_attn=(device.type == "cuda"),
            use_triton_ce=(device.type == "cuda"),
        )
        model = Wave100WideQuantumGPT(cfg)
        tokens_seen = 0

    model = model.to(device)
    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    param_groups = {n: _classify_param_group(n) for n, _ in named_params}
    polar_pairs = _select_polar_probe_pairs(model)

    # Running sum of gradients on CPU fp32 (avoids GPU OOM on 16GB) + per-group ||g_k||^2 accumulators
    grad_sum_cpu: dict[str, torch.Tensor] = {n: torch.zeros_like(p, device="cpu", dtype=torch.float32) for n, p in named_params}
    small_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}
    polar_snaps: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    prefix_set = {k for k in W101_PROBE_PREFIX_STEPS if k <= num_microbatches}
    prefix_set.add(num_microbatches)

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=discover_available_fineweb_shards(max_shards=2),
        max_streams=max(64, micro_batch * num_microbatches),
    )

    b_small = micro_batch * seq_len
    losses: list[float] = []
    for k in range(1, num_microbatches + 1):
        xb, yb, _ = streamer.sample_sequential_batch(
            step_idx=shard_step_offset + k - 1,
            batch_size=micro_batch,
            seq_len=seq_len,
            device=torch.device("cpu"),
        )
        x_dev = xb.to(device, non_blocking=True)
        y_dev = yb.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = model.forward_loss(x_dev, y_dev)
        loss.backward()
        losses.append(float(loss.detach().item()))

        with torch.no_grad():
            for n, p in named_params:
                if p.grad is None:
                    continue
                g_f = p.grad.detach().float()
                n2 = float(g_f.square().sum().item())
                small_norm2["all"] += n2
                grp = param_groups[n]
                if grp in small_norm2:
                    small_norm2[grp] += n2
                grad_sum_cpu[n].add_(g_f.cpu())

        if k in prefix_set:
            snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for pname, p_re, p_im in polar_pairs:
                n_re = next(n for n, p in named_params if p is p_re)
                n_im = next(n for n, p in named_params if p is p_im)
                snap[pname] = ((grad_sum_cpu[n_re] / float(k)).clone(), (grad_sum_cpu[n_im] / float(k)).clone())
            polar_snaps[k] = snap

    # Compute exact unbiased B_simple per group
    big_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}
    inv_k = 1.0 / float(num_microbatches)
    for n, g_sum in grad_sum_cpu.items():
        n2 = float((g_sum * inv_k).square().sum().item())
        big_norm2["all"] += n2
        grp = param_groups[n]
        if grp in big_norm2:
            big_norm2[grp] += n2

    b_simple_by_group = {
        grp: _compute_b_simple(small_norm2[grp], big_norm2[grp], num_microbatches, b_small)
        for grp in ("all", "trunk_muon", "readout_head", "phase_tables")
    }

    # Compute PolarExpress directional cosine vs full B_big reference
    ref_snap = polar_snaps[num_microbatches]
    ref_polar: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for pname, (gr, gi) in ref_snap.items():
        ur, ui = complex_polar_express_orth(
            gr.to(device), gi.to(device), steps=W101_PROBE_POLAR_STEPS, compute_dtype=torch.float32
        )
        ref_polar[pname] = (ur, ui)

    polar_cos_curve: list[dict[str, Any]] = []
    for k in sorted(prefix_set):
        per_layer = {}
        for pname, (gr, gi) in polar_snaps[k].items():
            ref_ur, ref_ui = ref_polar[pname]
            per_layer[pname] = round(_polar_cosine(gr.to(device), gi.to(device), ref_ur, ref_ui), 4)
        mean_cos = sum(per_layer.values()) / float(max(1, len(per_layer)))
        polar_cos_curve.append(
            {
                "batch_tokens": k * b_small,
                "mean_polar_cosine": round(mean_cos, 4),
                "per_layer": per_layer,
            }
        )

    wall_s = time.perf_counter() - t0
    del model, grad_sum_cpu, polar_snaps, ref_polar
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": label,
        "tokens_seen": tokens_seen,
        "b_small_tokens": b_small,
        "b_big_tokens": num_microbatches * b_small,
        "mean_microbatch_loss": round(sum(losses) / float(max(1, len(losses))), 4),
        "b_simple_by_group": b_simple_by_group,
        "polar_express_cosine_vs_262k": polar_cos_curve,
        "wall_s": round(wall_s, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 101 Critical Batch Size & PolarExpress Cosine Probe")
    parser.add_argument("--checkpoint", type=Path, default=W101_PROBE_DEFAULT_CKPT)
    parser.add_argument("--num-microbatches", type=int, default=W101_PROBE_NUM_MICROBATCHES)
    parser.add_argument("--micro-batch", type=int, default=W101_PROBE_MICRO_BATCH)
    parser.add_argument("--seq-len", type=int, default=W101_PROBE_SEQ_LEN)
    parser.add_argument("--json-out", type=Path, default=REPO_ROOT / ".cache" / "w101_critical_batch_probe.json")
    args = parser.parse_args()

    res_step0 = probe_checkpoint(
        label="step0_init",
        ckpt_path=None,
        num_microbatches=args.num_microbatches,
        micro_batch=args.micro_batch,
        seq_len=args.seq_len,
        shard_step_offset=0,
    )
    print(
        f"[step0_init] B_simple(all)={res_step0['b_simple_by_group']['all']['b_simple_tokens']:,.0f} | "
        f"trunk={res_step0['b_simple_by_group']['trunk_muon']['b_simple_tokens']:,.0f} | "
        f"readout={res_step0['b_simple_by_group']['readout_head']['b_simple_tokens']:,.0f} ({res_step0['wall_s']}s)",
        flush=True,
    )

    res_65m = probe_checkpoint(
        label="ckpt_65m",
        ckpt_path=args.checkpoint,
        num_microbatches=args.num_microbatches,
        micro_batch=args.micro_batch,
        seq_len=args.seq_len,
        shard_step_offset=1024,
    )
    print(
        f"[ckpt_65m]   B_simple(all)={res_65m['b_simple_by_group']['all']['b_simple_tokens']:,.0f} | "
        f"trunk={res_65m['b_simple_by_group']['trunk_muon']['b_simple_tokens']:,.0f} | "
        f"readout={res_65m['b_simple_by_group']['readout_head']['b_simple_tokens']:,.0f} ({res_65m['wall_s']}s)",
        flush=True,
    )

    payload = {"checkpoints": [res_step0, res_65m]}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[wave101_probe] wrote {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
