#!/usr/bin/env python3
"""Wave 103 Critical Batch Size (`B_simple`) & Joint-Complex `PolarExpress` Cosine Probe.

When to Use This Script:
- Measure unbiased McCandlish gradient noise scale `B_simple = Tr(Sigma) / ||G||^2` (`all`,
  `phase_tables`, `trunk_muon`, `readout_head` including `D_m/P_res/r_vocab` for `B2`) and
  Joint-Complex `PolarExpress` directional cosine (`4K..262K`) on Wave 103 `.pt` checkpoints
  (`B0`, `B1`, `B2`, Track A) on local `RTX 5060 Ti` (`SM120` Triton-safe) or CPU.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M2` / Rule 6):
- Quantifies whether `B1`/`B2` reduces Wave 101's `95.7x` `phase_tables / readout_head` critical
  batch disparity (`H2` diagnostic `B_simple(B2) >= 1.5x B_simple(B0)` and `H5` target).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    _load_source_slice,
    _open_token_source,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    discover_available_fineweb_shards,
)
from qdlblocks.functional import complex_polar_express_orth  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import FactoredReadoutConfig  # noqa: E402
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from scripts.eval_wave103_downstream_and_ttt import (  # noqa: E402
    Wave103EvalReadoutSpec,
    Wave103TorchModel,
    Wave103TorchReadout,
    load_wave103_torch_checkpoint,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
W103_PROBE_SEQ_LEN: int = 1024
W103_PROBE_MICRO_BATCH: int = 2
W103_PROBE_NUM_MICROBATCHES: int = 128
W103_PROBE_PREFIX_STEPS: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)
W103_PROBE_POLAR_STEPS: int = 5
W103_PROBE_DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class CriticalBatchProbeConfig:
    """Bundled configuration for `probe_wave103_checkpoint` (`<= 8` fields, Rule 2)."""

    label: str
    ckpt_path: Path | None = None
    arm_step0: str = "b0"
    num_microbatches: int = W103_PROBE_NUM_MICROBATCHES
    micro_batch: int = W103_PROBE_MICRO_BATCH
    seq_len: int = W103_PROBE_SEQ_LEN
    shard_step_offset: int = 0
    batch_source: str = "train"


def classify_wave103_param_group(name: str) -> str:
    """Classify Wave 103 PyTorch parameter path into `phase_tables`, `readout_head`, `trunk_muon`, or `other`."""
    low = name.lower()
    if "phase_fp32" in low:
        return "phase_tables"
    if "readout." in low or low.startswith("readout"):
        return "readout_head"
    if "blocks." in low:
        return "trunk_muon"
    return "other"


def _select_polar_probe_pairs(model: Wave103TorchModel) -> list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]]:
    blocks = model.inner.blocks
    n_l = len(blocks)
    idxs = sorted({0, n_l // 2, n_l - 1})
    pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]] = []
    for li in idxs:
        mlp = blocks[li].mlp
        pairs.append((f"L{li}.mlp.stiefel_up", mlp.stiefel_up_re, mlp.stiefel_up_im))
        out_p = blocks[li].out_proj
        pairs.append((f"L{li}.attn.out_proj", out_p.weight_re, out_p.weight_im))
    return pairs


def _compute_b_simple(sum_small_norm2: float, big_norm2: float, k_batches: int, b_small: int) -> dict[str, float]:
    mean_small = sum_small_norm2 / float(k_batches)
    b_big = float(k_batches * b_small)
    bs = float(b_small)
    sig_s = (b_big * big_norm2 - bs * mean_small) / max(b_big - bs, 1.0)
    noise_n = (mean_small - big_norm2) / max((1.0 / bs) - (1.0 / b_big), 1.0e-12)
    b_simple = noise_n / max(sig_s, 1.0e-18) if sig_s > 0.0 else float("inf")
    return {
        "signal_g2": sig_s,
        "noise_tr_sigma": noise_n,
        "b_simple_tokens": round(b_simple, 1) if sig_s > 0.0 else -1.0,
    }


def _polar_cosine(g_re: Tensor, g_im: Tensor, ref_u_re: Tensor, ref_u_im: Tensor) -> float:
    u_re, u_im = complex_polar_express_orth(g_re.float(), g_im.float(), steps=W103_PROBE_POLAR_STEPS, compute_dtype=torch.float32)
    dot = float((u_re * ref_u_re + u_im * ref_u_im).sum().item())
    n1 = float(torch.sqrt((u_re.square() + u_im.square()).sum()).item())
    n2 = float(torch.sqrt((ref_u_re.square() + ref_u_im.square()).sum()).item())
    return dot / max(n1 * n2, 1.0e-12)


def _build_step0_model(arm: str, device: torch.device, tiny: bool) -> Wave103TorchModel:
    bf16 = device.type == "cuda"
    d_c, n_h = (64, 4) if tiny else (1024, 16)
    v_eff, v_pad, seq_max = (240, 256, 128) if tiny else (50_257, 50_304, 2048)
    ro_mode = "cbow_subspace" if arm == "b2" else "full_rank"
    ro_spec = Wave103EvalReadoutSpec(
        readout_mode=ro_mode, d_model_ri=2 * d_c, vocab_size=v_eff, vocab_pad=v_pad,
        chunk_tokens=64 if tiny else 2048, res_dim=16 if tiny else 128,
    )
    w102_cfg = Wave102ModelConfig(
        d_c=d_c, n_heads=n_h, topology_mode="unlooped_8l", mlp_mode="dense_4x",
        attn_cfg=TpuBornAttnConfig(window_size=16 if tiny else 256, use_pallas=False),
        readout_cfg=FactoredReadoutConfig(d_model_ri=2 * d_c, proj_dim=0, vocab_size=v_eff, vocab_pad=v_pad, chunk_tokens=ro_spec.chunk_tokens),
        ve_num_phases=16 if tiny else 128, num_ve_banks=3, max_seq_len=seq_max, bos_token_id=v_eff - 1, bfloat16_weights=bf16,
    )
    inner = Wave102XLAAndLoopedQuantumGPT(w102_cfg)
    delattr(inner, "readout")
    ro = Wave103TorchReadout(ro_spec, bf16=bf16, subspace_grad=True)
    with torch.no_grad():
        if ro_mode == "cbow_subspace":
            ro.dict_m.normal_()
            ro.p_res.normal_(0.0, 1.0 / math.sqrt(float(2 * d_c)))
        else:
            ro.w_vocab.normal_()
    return Wave103TorchModel(inner, ro, {"arm": arm}).to(device)


def _sample_probe_batch(
    src_obj: Any, batch_source: str, step_idx: int, mb_seq: tuple[int, int], v_eff: int
) -> tuple[Tensor, Tensor]:
    mb, seq_t = mb_seq
    if batch_source == "synthetic":
        g = torch.Generator().manual_seed(W103_PROBE_DEFAULT_SEED + step_idx)
        x = torch.randint(0, max(2, v_eff - 1), (mb, seq_t), generator=g, dtype=torch.long)
        y = torch.randint(0, max(2, v_eff - 1), (mb, seq_t), generator=g, dtype=torch.long)
        x[:, 0] = v_eff - 1
        return x, y
    if batch_source == "val":
        n_avail = (int(src_obj.size) if hasattr(src_obj, "size") else int(src_obj.numel())) - 1
        span = mb * seq_t
        pos = (step_idx * span) % max(1, n_avail - span)
        seq = _load_source_slice(src_obj, pos, pos + span + 1, v_eff, torch.device("cpu"))
        return seq[:-1].view(mb, seq_t).contiguous(), seq[1:].view(mb, seq_t).contiguous()
    xb, yb, _ = src_obj.sample_sequential_batch(step_idx=step_idx, batch_size=mb, seq_len=seq_t, device=torch.device("cpu"))
    return xb, yb


def probe_wave103_checkpoint(
    cfg: CriticalBatchProbeConfig,
    device: torch.device | None = None,
    val_path: Path = DEFAULT_FINEWEB_VAL_PATH,
    tiny_step0: bool = False,
) -> dict[str, Any]:
    """Measure unbiased `B_simple` & `PolarExpress` cosine on a Wave 103 `.pt` or Step-0 model (`<= 8` args)."""
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(W103_PROBE_DEFAULT_SEED)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(W103_PROBE_DEFAULT_SEED)

    if cfg.ckpt_path is not None:
        model, arch, _ = load_wave103_torch_checkpoint(cfg.ckpt_path, dev, no_triton=True, subspace_grad=True)
    else:
        model = _build_step0_model(cfg.arm_step0, dev, tiny=tiny_step0)
        arch = f"wave103_{cfg.arm_step0}_step0"
    model.train()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    param_groups = {n: classify_wave103_param_group(n) for n, _ in named_params}
    polar_pairs = _select_polar_probe_pairs(model)
    grad_sum_cpu = {n: torch.zeros_like(p, device="cpu", dtype=torch.float32) for n, p in named_params}
    small_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}
    polar_snaps: dict[int, dict[str, tuple[Tensor, Tensor]]] = {}
    prefix_set = {k for k in W103_PROBE_PREFIX_STEPS if k <= cfg.num_microbatches}
    prefix_set.add(cfg.num_microbatches)

    src_obj: Any = None
    if cfg.batch_source == "train":
        src_obj = BOSAlignedMultiShardStreamer(shard_paths=discover_available_fineweb_shards(max_shards=2), max_streams=max(64, cfg.micro_batch * cfg.num_microbatches))
    elif cfg.batch_source == "val":
        src_obj = _open_token_source(val_path)

    b_small = int(cfg.micro_batch) * int(cfg.seq_len)
    v_eff = model.valid_vocab_size
    losses: list[float] = []
    for k in range(1, int(cfg.num_microbatches) + 1):
        xb, yb = _sample_probe_batch(src_obj, cfg.batch_source, int(cfg.shard_step_offset) + k - 1, (cfg.micro_batch, cfg.seq_len), v_eff)
        x_dev, y_dev = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss = model.forward_loss(x_dev, y_dev, eval_mode=False)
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
            snap: dict[str, tuple[Tensor, Tensor]] = {}
            for pname, p_re, p_im in polar_pairs:
                n_re = next(n for n, p in named_params if p is p_re)
                n_im = next(n for n, p in named_params if p is p_im)
                snap[pname] = ((grad_sum_cpu[n_re] / float(k)).clone(), (grad_sum_cpu[n_im] / float(k)).clone())
            polar_snaps[k] = snap

    big_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}
    inv_k = 1.0 / float(max(1, cfg.num_microbatches))
    for n, g_sum in grad_sum_cpu.items():
        n2 = float((g_sum * inv_k).square().sum().item())
        big_norm2["all"] += n2
        grp = param_groups[n]
        if grp in big_norm2:
            big_norm2[grp] += n2

    b_simple = {grp: _compute_b_simple(small_norm2[grp], big_norm2[grp], cfg.num_microbatches, b_small) for grp in ("all", "trunk_muon", "readout_head", "phase_tables")}
    ph_b = b_simple["phase_tables"]["b_simple_tokens"]
    ro_b = b_simple["readout_head"]["b_simple_tokens"]
    disparity = round(ph_b / max(ro_b, 1.0e-6), 2) if (ph_b > 0 and ro_b > 0) else -1.0

    ref_polar = {pname: complex_polar_express_orth(gr.to(dev), gi.to(dev), steps=W103_PROBE_POLAR_STEPS, compute_dtype=torch.float32) for pname, (gr, gi) in polar_snaps[cfg.num_microbatches].items()}
    polar_curve: list[dict[str, Any]] = []
    for k in sorted(prefix_set):
        per_l = {pname: round(_polar_cosine(gr.to(dev), gi.to(dev), ref_polar[pname][0], ref_polar[pname][1]), 4) for pname, (gr, gi) in polar_snaps[k].items()}
        polar_curve.append({"batch_tokens": k * b_small, "mean_polar_cosine": round(sum(per_l.values()) / max(1, len(per_l)), 4), "per_layer": per_l})

    del model, grad_sum_cpu, polar_snaps, ref_polar
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": cfg.label,
        "arch": arch,
        "batch_source": cfg.batch_source,
        "b_small_tokens": b_small,
        "b_big_tokens": int(cfg.num_microbatches) * b_small,
        "mean_microbatch_loss": round(sum(losses) / max(1, len(losses)), 4),
        "b_simple_by_group": b_simple,
        "phase_to_readout_disparity_x": disparity,
        "polar_express_cosine_vs_max": polar_curve,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 103 Critical Batch Size & PolarExpress Cosine Probe")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--arm", type=str, default="auto", choices=("auto", "b0", "b1", "b2"))
    p.add_argument("--num-microbatches", type=int, default=W103_PROBE_NUM_MICROBATCHES)
    p.add_argument("--micro-batch", type=int, default=W103_PROBE_MICRO_BATCH)
    p.add_argument("--seq-len", type=int, default=W103_PROBE_SEQ_LEN)
    p.add_argument("--shard-step-offset", type=int, default=1024)
    p.add_argument("--batch-source", type=str, default="train", choices=("train", "val", "synthetic"))
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--skip-step0", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    b_src = "synthetic" if args.synthetic_smoke else str(args.batch_source)

    def _run_all() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not args.skip_step0:
            s0_arm = "b0" if args.arm == "auto" else str(args.arm)
            results.append(
                probe_wave103_checkpoint(
                    CriticalBatchProbeConfig(
                        label="step0_init", arm_step0=s0_arm, num_microbatches=int(args.num_microbatches),
                        micro_batch=int(args.micro_batch), seq_len=int(args.seq_len), shard_step_offset=0, batch_source=b_src,
                    ),
                    device=dev, val_path=args.val_path, tiny_step0=bool(args.synthetic_smoke),
                )
            )
        results.append(
            probe_wave103_checkpoint(
                CriticalBatchProbeConfig(
                    label="checkpoint", ckpt_path=args.checkpoint, num_microbatches=int(args.num_microbatches),
                    micro_batch=int(args.micro_batch), seq_len=int(args.seq_len), shard_step_offset=int(args.shard_step_offset), batch_source=b_src,
                ),
                device=dev, val_path=args.val_path,
            )
        )
        return results

    if b_src in ("val", "synthetic"):
        with _TrainingShardReadSpy() as spy:
            ckpts = _run_all()
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
        payload = {"checkpoints": ckpts, "training_shard_read_violations": spy.violations}
    else:
        payload = {"checkpoints": _run_all()}

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
