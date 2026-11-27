"""Roofline & NVLink 4.0 Overlap `1×GPU → 8×H100` Speedrun Projector (`qdlblocks.benchmarks.roofline_h100_projector`).

When to Use This Building Block:
- Use `profile_model_on_reference_gpu` + `project_single_gpu_to_8xh100` whenever evaluating
  whether a single-GPU throughput speedup or architectural change (`CompiledLeaderboardClassicalGPT`,
  `QubitEnsembleEntangledGPT`, `LoopedQubitEnsembleGPT`, `BlockDiffusionQuantumGPT`) translates
  into wall-clock speedups on an `8×H100 SXM5` cluster.
- Use `model_profile_from_json` to project saved `.cache/w91_*_profile_*.json` or `SpeedrunReport`
  artifacts without re-running live CUDA profiling.

Why It Was Built & Mathematical Provenance (`Milestone M2` / `F5`–`F6`):
- Empirical `benchmarks.db` and `.cache/w91_b4_local_profile_24x16_chi2_t1024.json` measurements
  expose a `~100×` MFU gap between dense compute-bound `CompiledLeaderboardClassicalGPT` (`43.5k tok/s`,
  `58.5%` BF16 MFU on `RTX 5060 Ti`; `157.6k tok/s` on `G4`) and launch-bound `QubitEnsembleEntangledGPT`
  (`0.341 TFLOP/s`, `0.59%` MFU). Naive peak-TFLOP ratio scaling would over-predict `8×H100` quantum
  throughput by `~100×`.
- This module separates three physical regimes (`compute_bound`, `hbm_bandwidth_bound`, `launch_bound`),
  anchors dense compute to an empirical `Modded-NanoGPT` reference on the same GPU (`0.665 min` on
  `8×H100`), partitions `100%` of trainable parameters into Muon/Stiefel, AdamW, and sparse embedding
  bytes, simulates NVLink 4.0 (`blocking`, `bucketed`, `layer_pipelined`) overlap across `(450, 700, 900) GB/s`,
  and strictly separates `"measured"` telemetry from `"projected_8xh100"` analytical bands.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from .active_compute_and_eval_normalizer import (
    FLOPS_PER_PARAM_TOKEN_FWD_BWD,
    count_active_dense_and_sparse_params,
)
from .fleet_specs import (
    A100_BF16_PEAK_TFLOPS,
    BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
    L4_BF16_PEAK_TFLOPS,
    NANOGPT_SPEEDRUN_MINUTES,
)
from .wave81_batch_lr_and_h100_scaling_lab import (
    H100_CLUSTER_NUM_GPUS,
    H100_NVLINK4_BW_GBPS,
    H100_REALIZED_MFU_FP8,
    H100_SXM_FP8_PEAK_TFLOPS,
    H100_SXM_VRAM_MIB,
)
from .wave82_thermal_batch_controller_and_dist_muon import _estimate_polar_express_flops

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
H100_SXM_BF16_PEAK_TFLOPS: float = 0.5 * H100_SXM_FP8_PEAK_TFLOPS
H100_SXM_HBM3_BW_GBPS: float = 3350.0
H100_REALIZED_MFU_BF16: float = 0.48
H100_REALIZED_HBM_BW_EFF: float = 0.72
H100_SXM_VRAM_GIB: float = H100_SXM_VRAM_MIB / 1024.0

RTX_5060_TI_BF16_PEAK_TFLOPS: float = 58.0
RTX_5060_TI_FP8_PEAK_TFLOPS: float = 116.0
RTX_5060_TI_HBM_BW_GBPS: float = 448.0
RTX_5060_TI_VRAM_GIB: float = 16.0

G4_RTX6000_FP8_PEAK_TFLOPS: float = 2.0 * BLACKWELL_RTX6000_BF16_PEAK_TFLOPS
G4_RTX6000_HBM_BW_GBPS: float = 1792.0
G4_RTX6000_VRAM_GIB: float = 96.0

A100_40GB_HBM_BW_GBPS: float = 1555.0
A100_80GB_HBM_BW_GBPS: float = 2039.0
L4_FP8_PEAK_TFLOPS: float = 2.0 * L4_BF16_PEAK_TFLOPS
L4_HBM_BW_GBPS: float = 300.0
CPU_FALLBACK_BF16_TFLOPS: float = 2.0
CPU_FALLBACK_HBM_BW_GBPS: float = 80.0

MODDED_NANOGPT_REF_FLOPS_PER_TOK: float = 780_000_000.0
MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M: float = 475.0
MODDED_NANOGPT_REF_SEQ_LEN: int = 1024
MODDED_NANOGPT_REF_BATCH_TOKENS: int = 262_144
MODDED_NANOGPT_REF_NUM_LAYERS: int = 12
MODDED_NANOGPT_REF_HBM_BYTES: float = 51_152_405_711.0
MODDED_NANOGPT_REF_MUON_BYTES: float = 165_150_720.0
MODDED_NANOGPT_REF_ADAM_BYTES: float = 77_269_654.0
MODDED_NANOGPT_REF_EMBED_BYTES: float = 309_067_776.0
MODDED_NANOGPT_REF_POLAR_FLOPS: float = 1_476_730_552_320.0
DEFAULT_ANCHOR_CALIB_REF_MFU: float = 0.50
MIN_ANCHOR_CALIB_RATIO: float = 0.80
MAX_ANCHOR_CALIB_RATIO: float = 1.25

COMPUTE_BOUND_MIN_MFU: float = 0.15
LAUNCH_BOUND_MAX_ROOFLINE_EFF: float = 0.25

DEFAULT_HBM_BW_EFF_BAND: tuple[float, float, float] = (0.55, 0.72, 0.85)
DEFAULT_BF16_MFU_BAND: tuple[float, float, float] = (0.38, 0.48, 0.58)
DEFAULT_FP8_MFU_BAND: tuple[float, float, float] = (0.36, 0.48, 0.58)
DEFAULT_NVLINK_BW_SWEEP_GBPS: tuple[float, float, float] = (450.0, 700.0, H100_NVLINK4_BW_GBPS)

DEFAULT_POLAR_NS_STEPS: int = 5
DEFAULT_POLAR_NS_REALIZED_TFLOPS: float = 520.0
DEFAULT_ADAM_ZERO1_MS: float = 0.28
DEFAULT_DDP_BUCKET_MB: float = 25.0
DEFAULT_BWD_OVERLAP_FRAC: float = 0.82
DEFAULT_FWD_FRAC_OF_STEP: float = 0.34
DEFAULT_BWD_FRAC_OF_STEP: float = 0.66
DEFAULT_BWD_HEAD_FRAC: float = 0.14
DEFAULT_PROJECTION_HORIZONS_M: tuple[float, ...] = (300.0, 475.0, 900.0)

HBM_WEIGHT_GRAD_PASSES: float = 2.5
HBM_MUON_OPT_PASSES: float = 3.0
HBM_ADAM_OPT_PASSES: float = 4.0
HBM_ACTIVATION_IO_PASSES: float = 10.0
BYTES_PER_BF16: int = 2
DEFAULT_MIN_MUON_DIM: int = 8
DEFAULT_FALLBACK_HIDDEN_DIM: int = 384

RooflineRegime = Literal["compute_bound", "hbm_bandwidth_bound", "launch_bound"]
OverlapMode = Literal["blocking", "bucketed", "layer_pipelined"]
SensitivityLevel = Literal["pessimistic", "nominal", "optimistic"]

LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:blocks|core_blocks|prelude_blocks|coda_blocks|layers)\.(\d+)\.")
SPARSE_PARAM_NAME_TOKENS: tuple[str, ...] = (
    "phase_fp32", "wte_ket", "wte_purif", "ve_banks",
    "value_embeds", "hash_ket_bank.tables", "embed_re", "embed_im",
)
NON_MUON_2D_NAME_TOKENS: tuple[str, ...] = (
    "lm_head", "w_vocab", "prototypes", "povm_theta", "vocab_proj", "unigram",
    "smear_gate", "attn_gate", "ve_gate", "ctx_gate_proj", "rays_re", "rays_im",
    "router_", "copy_gate", "vac_proj", "skip_gate_proj", "hash_gate_proj", "proj_time",
)


@dataclass(frozen=True)
class GpuHardwareSpec:
    """Reference GPU peak compute, HBM bandwidth, VRAM, and dispatch speedup vs. `H100`."""

    gpu_name: str
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    hbm_bw_gbps: float
    vram_gib: float
    launch_dispatch_speedup_to_h100_band: tuple[float, float, float]


@dataclass(frozen=True)
class HardwareAnchorSpec:
    """Empirical `Modded-NanoGPT` anchor measured on the same reference GPU (`PROJECT.md` contract)."""

    gpu_name: str
    classical_anchor_tok_per_s: float
    classical_anchor_step_ms: float
    classical_8xh100_speedrun_min: float = NANOGPT_SPEEDRUN_MINUTES
    classical_8xh100_anchor_tokens_m: float = MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M
    classical_anchor_flops_per_tok: float = MODDED_NANOGPT_REF_FLOPS_PER_TOK


@dataclass(frozen=True)
class ModelProfileTelemetry:
    """Measured `1×GPU` FLOP, HBM, parameter-partition, and regime telemetry (`PROJECT.md` contract)."""

    name: str
    seq_len: int
    batch_tokens: int
    step_time_ms: float
    steady_tok_per_s: float
    fwd_bwd_flops: float
    hbm_bytes_est: float
    muon_param_bytes: float
    adam_param_bytes: float
    embed_param_bytes: float
    num_layers: int
    is_compute_bound: bool
    regime: RooflineRegime = "compute_bound"
    gpu_name: str = "unknown"
    active_dense_params: int = 0
    total_params: int = 0
    achieved_tflops_per_s: float = 0.0
    mfu_ref: float = 0.0
    arithmetic_intensity: float = 0.0
    ridge_intensity: float = 0.0
    roofline_ideal_ms: float = 0.0
    launch_floor_ms: float = 0.0
    polar_express_flops: float = 0.0
    micro_batch_size: int = 1
    grad_accum: int = 1
    peak_vram_mib: float = 0.0
    uses_fp8: bool = False
    flop_source: str = "flop_counter_mode"
    layer_muon_shapes: tuple[tuple[int | None, tuple[int, ...]], ...] = ()
    hidden_dim: int = DEFAULT_FALLBACK_HIDDEN_DIM
    fwd_flops: float = 0.0
    bwd_flops: float = 0.0


@dataclass(frozen=True)
class ProfileRunConfig:
    """Configuration for live `FlopCounterMode` + steady-state step profiling (`<= 8` fields)."""

    model_name: str = "model"
    seq_len: int = 1024
    micro_batch_size: int = 4
    batch_tokens: int = 16_384
    warmup_steps: int = 3
    measure_steps: int = 8
    vocab_size: int = 50_257
    uses_fp8: bool = False


@dataclass(frozen=True)
class ParameterPartitionBytes:
    """100%-coverage BF16 byte breakdown and `PolarExpress` FLOPs across optimizer roles."""

    muon_param_bytes: int
    adam_param_bytes: int
    embed_param_bytes: int
    muon_numel: int
    adam_numel: int
    embed_numel: int
    total_trainable_numel: int
    polar_express_flops: float
    layer_muon_shapes: tuple[tuple[int | None, tuple[int, ...]], ...]


def resolve_gpu_hardware_spec(gpu_name: str) -> GpuHardwareSpec:
    """Resolve `GpuHardwareSpec` from an arbitrary `torch.cuda.get_device_name` or short SKU tag."""
    low = str(gpu_name or "").strip().lower()
    if "5060" in low:
        return GpuHardwareSpec(
            "RTX 5060 Ti", RTX_5060_TI_BF16_PEAK_TFLOPS, RTX_5060_TI_FP8_PEAK_TFLOPS,
            RTX_5060_TI_HBM_BW_GBPS, RTX_5060_TI_VRAM_GIB, (1.05, 1.40, 1.85),
        )
    if "pro 6000" in low or "rtx 6000" in low or low == "g4" or "blackwell" in low:
        return GpuHardwareSpec(
            "G4 (RTX PRO 6000 Blackwell)", BLACKWELL_RTX6000_BF16_PEAK_TFLOPS,
            G4_RTX6000_FP8_PEAK_TFLOPS, G4_RTX6000_HBM_BW_GBPS, G4_RTX6000_VRAM_GIB, (0.90, 1.05, 1.30),
        )
    if "h100" in low:
        return GpuHardwareSpec(
            "H100-SXM5-80GB", H100_SXM_BF16_PEAK_TFLOPS, H100_SXM_FP8_PEAK_TFLOPS,
            H100_SXM_HBM3_BW_GBPS, H100_SXM_VRAM_GIB, (1.00, 1.00, 1.00),
        )
    if "a100" in low and "80" in low:
        return GpuHardwareSpec(
            "A100-SXM4-80GB", A100_BF16_PEAK_TFLOPS, A100_BF16_PEAK_TFLOPS,
            A100_80GB_HBM_BW_GBPS, 80.0, (0.95, 1.15, 1.40),
        )
    if "a100" in low:
        return GpuHardwareSpec(
            "A100-SXM4-40GB", A100_BF16_PEAK_TFLOPS, A100_BF16_PEAK_TFLOPS,
            A100_40GB_HBM_BW_GBPS, 40.0, (0.95, 1.15, 1.40),
        )
    if "l4" in low:
        return GpuHardwareSpec(
            "NVIDIA L4", L4_BF16_PEAK_TFLOPS, L4_FP8_PEAK_TFLOPS,
            L4_HBM_BW_GBPS, 24.0, (1.00, 1.25, 1.60),
        )
    return GpuHardwareSpec(
        gpu_name or "CPU", CPU_FALLBACK_BF16_TFLOPS, CPU_FALLBACK_BF16_TFLOPS,
        CPU_FALLBACK_HBM_BW_GBPS, 64.0, (1.00, 1.00, 1.00),
    )


def _infer_num_layers(model: nn.Module) -> int:
    """Infer transformer/quantum block count from common attribute names."""
    for attr in ("num_layers",):
        val = getattr(model, attr, None)
        if isinstance(val, int) and val > 0:
            return int(val)
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        if hasattr(cfg, "num_layers"):
            return int(cfg.num_layers)
        if hasattr(cfg, "core_layers"):
            return int(getattr(cfg, "prelude_layers", 0) + getattr(cfg, "core_layers", 0) + getattr(cfg, "coda_layers", 0))
    for blk_attr in ("blocks", "core_blocks", "layers"):
        blks = getattr(model, blk_attr, None)
        if isinstance(blks, (nn.ModuleList, list, tuple)) and len(blks) > 0:
            return len(blks)
    return 1


def _infer_hidden_dim(model: nn.Module) -> int:
    """Infer real hidden width of `model` for analytical FLOP and HBM estimation."""
    for attr in ("real_dim", "embed_dim", "hidden_dim"):
        val = getattr(model, attr, None)
        if isinstance(val, int) and val > 0:
            return int(val)
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        for attr in ("real_dim", "embed_dim", "hidden_dim"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return int(val)
        if hasattr(cfg, "num_registers") and hasattr(cfg, "subspace_dim"):
            return 2 * int(cfg.num_registers) * int(cfg.subspace_dim)
        if hasattr(cfg, "complex_dim"):
            return 2 * int(cfg.complex_dim)
    return DEFAULT_FALLBACK_HIDDEN_DIM


def _extract_layer_idx(param_name: str, num_layers: int) -> int | None:
    """Parse layer index from `blocks.<l>.`, `core_blocks.<l>.`, or `layers.<l>.`."""
    m = LAYER_INDEX_RE.search(param_name)
    if m is None:
        return None
    idx = int(m.group(1))
    return idx if (num_layers <= 0 or 0 <= idx < num_layers) else None


def partition_model_parameter_bytes(
    model: nn.Module,
    num_layers: int | None = None,
    ns_steps: int = DEFAULT_POLAR_NS_STEPS,
) -> ParameterPartitionBytes:
    """Partition `100%` of trainable parameters into Muon/Stiefel, AdamW, and sparse embedding bytes."""
    n_lay = int(num_layers) if num_layers is not None else _infer_num_layers(model)
    muon_items: list[tuple[str, nn.Parameter]] = []
    adam_items: list[tuple[str, nn.Parameter]] = []
    embed_items: list[tuple[str, nn.Parameter]] = []

    if hasattr(model, "read_in") and hasattr(model, "readout"):
        try:
            from .qubit_v8_opt_helpers import partition_qubit_ensemble_parameters

            part = partition_qubit_ensemble_parameters(model)
            name_by_id = {id(p): n for n, p in model.named_parameters()}
            for p in (*part.trunk_complex_pairs, *part.io_complex_pairs, *part.muon_real_stiefel, *part.muon_real_euclidean):
                muon_items.append((name_by_id.get(id(p), ""), p))
            for p in (*part.adamw_s1_phases, *part.adamw_ve_embeds):
                embed_items.append((name_by_id.get(id(p), ""), p))
            for p in (
                *part.adamw_vocab_and_proto, *part.adamw_unigram,
                *part.adamw_rays, *part.adamw_cayley_and_angles, *part.adamw_scalar_gates,
            ):
                adam_items.append((name_by_id.get(id(p), ""), p))
        except Exception:
            muon_items, adam_items, embed_items = [], [], []

    if not (muon_items or adam_items or embed_items):
        emb_ids: set[int] = set()
        dense_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)):
                for p in mod.parameters(recurse=False):
                    emb_ids.add(id(p))
            else:
                for p in mod.parameters(recurse=False):
                    dense_ids.add(id(p))

        seen: set[int] = set()
        for name, p in model.named_parameters():
            pid = id(p)
            if not p.requires_grad or pid in seen:
                continue
            seen.add(pid)
            low = name.lower()
            is_sparse_emb = (pid in emb_ids and pid not in dense_ids) or any(
                tok in low for tok in SPARSE_PARAM_NAME_TOKENS
            )
            if is_sparse_emb:
                embed_items.append((name, p))
            elif (
                p.ndim >= 2
                and min(p.shape[-2], p.shape[-1]) >= DEFAULT_MIN_MUON_DIM
                and not any(tok in low for tok in NON_MUON_2D_NAME_TOKENS)
            ):
                muon_items.append((name, p))
            else:
                adam_items.append((name, p))

    muon_numel = sum(int(p.numel()) for _, p in muon_items)
    adam_numel = sum(int(p.numel()) for _, p in adam_items)
    embed_numel = sum(int(p.numel()) for _, p in embed_items)
    total_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    if muon_numel + adam_numel + embed_numel != total_trainable:
        raise RuntimeError(
            f"Parameter partition coverage mismatch: {muon_numel + adam_numel + embed_numel} != {total_trainable}"
        )

    polar_flops = 0.0
    layer_shapes: list[tuple[int | None, tuple[int, ...]]] = []
    muon_name_map = {n: p for n, p in muon_items}
    paired_im_names: set[str] = set()
    for name, p in muon_items:
        if name in paired_im_names:
            continue
        shape_t = tuple(int(d) for d in p.shape)
        if name.endswith("_re") and (name[:-3] + "_im") in muon_name_map:
            paired_im_names.add(name[:-3] + "_im")
            shape_t = (*shape_t[:-1], 2 * shape_t[-1]) if len(shape_t) >= 2 else shape_t
        lay = _extract_layer_idx(name, n_lay)
        layer_shapes.append((lay, shape_t))
        polar_flops += _estimate_polar_express_flops(shape_t, ns_steps=ns_steps)

    return ParameterPartitionBytes(
        muon_param_bytes=muon_numel * BYTES_PER_BF16,
        adam_param_bytes=adam_numel * BYTES_PER_BF16,
        embed_param_bytes=embed_numel * BYTES_PER_BF16,
        muon_numel=muon_numel,
        adam_numel=adam_numel,
        embed_numel=embed_numel,
        total_trainable_numel=total_trainable,
        polar_express_flops=float(polar_flops),
        layer_muon_shapes=tuple(layer_shapes),
    )


@contextmanager
def _eager_flop_counting_context(model: nn.Module) -> Iterator[None]:
    """Unwrap compile/Triton/FlexBlockMask paths on `model` without mutating frozen `cfg`."""
    saved_attrs: list[tuple[Any, str, Any]] = []
    added_shadows: list[tuple[Any, str]] = []

    for comp_attr in ("_compiled_backbone_fn", "_compiled_ve_trunk_fn", "_compiled_trunk_fn", "_compiled_ce_chunk_fn"):
        if getattr(model, comp_attr, None) is not None:
            saved_attrs.append((model, comp_attr, getattr(model, comp_attr)))
            setattr(model, comp_attr, None)

    if hasattr(model, "_build_flex_block_masks") and " _build_flex_block_masks".strip() not in model.__dict__:
        model._build_flex_block_masks = lambda idx: (None, None)  # type: ignore[method-assign]
        added_shadows.append((model, "_build_flex_block_masks"))

    for mod in model.modules():
        for attr in ("use_triton_attn", "use_triton", "compile_tebd", "use_compiled_mgs"):
            if hasattr(mod, attr):
                saved_attrs.append((mod, attr, getattr(mod, attr)))
                setattr(mod, attr, False)
        if (
            type(mod).__name__ == "TEBDBrickworkLayer"
            and int(getattr(mod, "subspace_dim", 0)) >= 8
            and int(getattr(mod, "pair_chunk_size", 1)) > 1
        ):
            saved_attrs.append((mod, "pair_chunk_size", mod.pair_chunk_size))
            mod.pair_chunk_size = 1

    saved_mod_flags: list[tuple[Any, str, Any]] = []
    for mod_name, flag_name in (
        ("qdlblocks.kernels.qubit_born_doc_attn_triton", "HAS_TRITON"),
        ("qdlblocks.layers.qubit_tp_born_attn", "HAS_TRITON"),
        ("qdlblocks.kernels.flash_complex_krylov_triton", "HAS_COMPLEX_TRITON"),
        ("qdlblocks.kernels.block_diffusion_born_attn_triton", "HAS_TRITON"),
    ):
        mod_obj = sys.modules.get(mod_name)
        saved_flag = getattr(mod_obj, flag_name, None) if mod_obj is not None else None
        if mod_obj is not None and saved_flag is not None:
            saved_mod_flags.append((mod_obj, flag_name, saved_flag))
            setattr(mod_obj, flag_name, False)

    try:
        yield
    finally:
        for obj, attr in added_shadows:
            if attr in obj.__dict__:
                delattr(obj, attr)
        for obj, attr, val in saved_attrs:
            setattr(obj, attr, val)
        for mod_obj, flag_name, val in saved_mod_flags:
            setattr(mod_obj, flag_name, val)


def _compute_model_step_loss(
    model: nn.Module,
    x_mb: torch.Tensor,
    y_mb: torch.Tensor,
    custom_loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Polymorphically extract a scalar training loss across all `QuantumDLBlocks` model families."""
    if custom_loss_fn is not None:
        return custom_loss_fn(model, x_mb, y_mb)
    if hasattr(model, "forward_loss"):
        out = model.forward_loss(x_mb, y_mb)
        return out[0] if isinstance(out, tuple) else out
    if hasattr(model, "forward_joint_2l"):
        out = model.forward_joint_2l(x_mb)
        return out[0] if isinstance(out, tuple) else out
    try:
        out = model(x_mb, targets=y_mb, return_logits=False)
    except TypeError:
        out = model(x_mb, y_mb)
    if isinstance(out, tuple):
        if len(out) >= 2 and isinstance(out[1], torch.Tensor):
            return out[1]
        if isinstance(out[0], torch.Tensor):
            first = out[0]
            return first if first.ndim == 0 else F.cross_entropy(first.reshape(-1, first.size(-1)).float(), y_mb.reshape(-1).long())
    if isinstance(out, torch.Tensor):
        return out if out.ndim == 0 else F.cross_entropy(out.reshape(-1, out.size(-1)).float(), y_mb.reshape(-1).long())
    raise TypeError(f"Unsupported model forward return type: {type(out).__name__}")


def estimate_step_hbm_bytes(
    active_dense_params: int,
    part: ParameterPartitionBytes,
    batch_tokens: int,
    num_layers: int,
    hidden_dim: int,
    grad_accum: int = 1,
) -> float:
    """Estimate total HBM bytes moved per optimizer step (weights, grads, optimizer, activations)."""
    active_bytes = float(active_dense_params * BYTES_PER_BF16)
    weight_grad_bytes = HBM_WEIGHT_GRAD_PASSES * float(max(1, grad_accum)) * active_bytes
    embed_active = min(float(part.embed_param_bytes), float(batch_tokens) * float(BYTES_PER_BF16) * float(hidden_dim))
    opt_bytes = (
        HBM_MUON_OPT_PASSES * float(part.muon_param_bytes)
        + HBM_ADAM_OPT_PASSES * float(part.adam_param_bytes)
        + 2.0 * embed_active
    )
    act_bytes = float(batch_tokens) * float(max(1, num_layers)) * float(hidden_dim) * float(BYTES_PER_BF16) * HBM_ACTIVATION_IO_PASSES
    ce_bytes = 2.0 * float(batch_tokens) * float(hidden_dim) * float(BYTES_PER_BF16)
    return max(1.0, weight_grad_bytes + opt_bytes + act_bytes + ce_bytes)


def classify_roofline_regime(
    fwd_bwd_flops: float,
    hbm_bytes_est: float,
    step_time_ms: float,
    hw_spec: GpuHardwareSpec,
    uses_fp8: bool = False,
) -> dict[str, Any]:
    """Classify a single-GPU step into `compute_bound`, `hbm_bandwidth_bound`, or `launch_bound`."""
    peak_tflops = hw_spec.peak_fp8_tflops if uses_fp8 else hw_spec.peak_bf16_tflops
    ridge_intensity = (peak_tflops * 1.0e12) / max(1.0, hw_spec.hbm_bw_gbps * 1.0e9)
    arith_intensity = float(fwd_bwd_flops) / max(1.0, float(hbm_bytes_est))

    t_comp_ideal_ms = (float(fwd_bwd_flops) / max(1.0, peak_tflops * 1.0e12)) * 1000.0
    t_hbm_ideal_ms = (float(hbm_bytes_est) / max(1.0, hw_spec.hbm_bw_gbps * 1.0e9)) * 1000.0
    roofline_ideal_ms = max(t_comp_ideal_ms, t_hbm_ideal_ms)
    dt_ms = max(1.0e-6, float(step_time_ms))
    achieved_tflops = (float(fwd_bwd_flops) / (dt_ms * 1.0e-3)) / 1.0e12
    mfu_ref = achieved_tflops / max(1.0e-6, peak_tflops)
    roofline_eff = roofline_ideal_ms / dt_ms
    launch_floor_ms = max(0.0, dt_ms - roofline_ideal_ms)

    if arith_intensity >= ridge_intensity and mfu_ref >= COMPUTE_BOUND_MIN_MFU:
        regime: RooflineRegime = "compute_bound"
        is_compute_bound = True
    elif arith_intensity < ridge_intensity and roofline_eff >= LAUNCH_BOUND_MAX_ROOFLINE_EFF:
        regime = "hbm_bandwidth_bound"
        is_compute_bound = False
    else:
        regime = "launch_bound"
        is_compute_bound = False

    return {
        "regime": regime,
        "is_compute_bound": is_compute_bound,
        "achieved_tflops_per_s": round(achieved_tflops, 4),
        "mfu_ref": round(mfu_ref, 5),
        "arithmetic_intensity": round(arith_intensity, 3),
        "ridge_intensity": round(ridge_intensity, 3),
        "roofline_ideal_ms": round(roofline_ideal_ms, 4),
        "roofline_eff": round(roofline_eff, 5),
        "launch_floor_ms": round(launch_floor_ms, 4),
    }


def measure_model_step_flops(
    model: nn.Module,
    active_dense_params: int,
    seq_len: int,
    batch_tokens: int,
    vocab_size: int = 50_257,
    custom_loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, float, float, str]:
    """Measure eager `FlopCounterMode` 1-seq FLOPs scaled to `batch_tokens`, with analytical fallback."""
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    seq_t = max(8, int(seq_len))
    n_layers = _infer_num_layers(model)
    hidden_dim = _infer_hidden_dim(model)
    batch_seqs = max(1, int(batch_tokens) // seq_t)
    x_1 = torch.randint(0, max(2, int(vocab_size)), (1, seq_t), device=dev, dtype=torch.long)
    y_1 = torch.randint(0, max(2, int(vocab_size)), (1, seq_t), device=dev, dtype=torch.long)
    amp_on = dev.type == "cuda"
    fwd_1, bwd_1, flop_source = 0.0, 0.0, "flop_counter_mode"
    model.zero_grad(set_to_none=True)
    try:
        with _eager_flop_counting_context(model):
            with FlopCounterMode(display=False) as fc_fwd:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                    loss = _compute_model_step_loss(model, x_1, y_1, custom_loss_fn)
            fwd_1 = float(fc_fwd.get_total_flops())
            with FlopCounterMode(display=False) as fc_bwd:
                loss.backward()
            bwd_1 = float(fc_bwd.get_total_flops())
            del loss
    except Exception:
        fwd_1, bwd_1 = 0.0, 0.0
    model.zero_grad(set_to_none=True)
    total_flops = (fwd_1 + bwd_1) * float(batch_seqs)
    if total_flops <= 0.0:
        flop_source = "analytical_fallback"
        attn_flops = 12.0 * float(n_layers) * float(hidden_dim) * float(min(seq_t, 1024)) * float(batch_tokens)
        total_flops = FLOPS_PER_PARAM_TOKEN_FWD_BWD * float(active_dense_params) * float(batch_tokens) + attn_flops
        fwd_1 = (total_flops * DEFAULT_FWD_FRAC_OF_STEP) / float(batch_seqs)
        bwd_1 = (total_flops * DEFAULT_BWD_FRAC_OF_STEP) / float(batch_seqs)
    return float(total_flops), float(fwd_1), float(bwd_1), flop_source


def profile_model_on_reference_gpu(
    model: nn.Module,
    cfg: ProfileRunConfig | None = None,
    gpu_name: str | None = None,
    custom_loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    include_optimizer_step: bool = True,
) -> ModelProfileTelemetry:
    """Measure eager `FlopCounterMode` FLOPs (with analytical fallback) & step time (`<= 8` args)."""
    pcfg = cfg if cfg is not None else ProfileRunConfig()
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    resolved_gpu = gpu_name or (torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU")
    hw_spec = resolve_gpu_hardware_spec(resolved_gpu)

    model.train()
    breakdown = count_active_dense_and_sparse_params(model)
    n_layers = _infer_num_layers(model)
    hidden_dim = _infer_hidden_dim(model)
    part = partition_model_parameter_bytes(model, num_layers=n_layers)

    mb = max(1, int(pcfg.micro_batch_size))
    seq_t = max(8, int(pcfg.seq_len))
    grad_accum = max(1, int(pcfg.batch_tokens) // max(1, mb * seq_t))
    eff_batch_tokens = mb * seq_t * grad_accum
    total_fwd_bwd_flops, fwd_1, bwd_1, flop_source = measure_model_step_flops(
        model, breakdown.active_dense_params, seq_t, eff_batch_tokens, pcfg.vocab_size, custom_loss_fn
    )
    fwd_flops, bwd_flops = fwd_1 * float(mb), bwd_1 * float(mb)
    x_mb = torch.randint(0, max(2, int(pcfg.vocab_size)), (mb, seq_t), device=dev, dtype=torch.long)
    y_mb = torch.randint(0, max(2, int(pcfg.vocab_size)), (mb, seq_t), device=dev, dtype=torch.long)
    amp_on = dev.type == "cuda"

    opt = (
        torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0e-4)
        if include_optimizer_step
        else None
    )
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    for _ in range(max(1, int(pcfg.warmup_steps))):
        model.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                loss = _compute_model_step_loss(model, x_mb, y_mb, custom_loss_fn)
                (loss / float(grad_accum)).backward()
        if opt is not None:
            opt.step()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    n_meas = max(1, int(pcfg.measure_steps))
    for _ in range(n_meas):
        model.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                loss = _compute_model_step_loss(model, x_mb, y_mb, custom_loss_fn)
                (loss / float(grad_accum)).backward()
        if opt is not None:
            opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_s = max(1.0e-6, time.perf_counter() - t0)
    model.zero_grad(set_to_none=True)

    step_time_ms = (dt_s / float(n_meas)) * 1000.0
    steady_tok_s = float(n_meas * eff_batch_tokens) / dt_s
    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    hbm_bytes = estimate_step_hbm_bytes(
        breakdown.active_dense_params, part, eff_batch_tokens, n_layers, hidden_dim, grad_accum
    )
    cls_res = classify_roofline_regime(total_fwd_bwd_flops, hbm_bytes, step_time_ms, hw_spec, uses_fp8=pcfg.uses_fp8)

    return ModelProfileTelemetry(
        name=pcfg.model_name,
        seq_len=seq_t,
        batch_tokens=eff_batch_tokens,
        step_time_ms=round(step_time_ms, 3),
        steady_tok_per_s=round(steady_tok_s, 1),
        fwd_bwd_flops=float(total_fwd_bwd_flops),
        hbm_bytes_est=float(hbm_bytes),
        muon_param_bytes=float(part.muon_param_bytes),
        adam_param_bytes=float(part.adam_param_bytes),
        embed_param_bytes=float(part.embed_param_bytes),
        num_layers=n_layers,
        is_compute_bound=bool(cls_res["is_compute_bound"]),
        regime=cls_res["regime"],
        gpu_name=hw_spec.gpu_name,
        active_dense_params=breakdown.active_dense_params,
        total_params=breakdown.total_params,
        achieved_tflops_per_s=float(cls_res["achieved_tflops_per_s"]),
        mfu_ref=float(cls_res["mfu_ref"]),
        arithmetic_intensity=float(cls_res["arithmetic_intensity"]),
        ridge_intensity=float(cls_res["ridge_intensity"]),
        roofline_ideal_ms=float(cls_res["roofline_ideal_ms"]),
        launch_floor_ms=float(cls_res["launch_floor_ms"]),
        polar_express_flops=float(part.polar_express_flops),
        micro_batch_size=mb,
        grad_accum=grad_accum,
        peak_vram_mib=round(peak_mib, 2),
        uses_fp8=bool(pcfg.uses_fp8),
        flop_source=flop_source,
        layer_muon_shapes=part.layer_muon_shapes,
        hidden_dim=hidden_dim,
        fwd_flops=float(fwd_flops),
        bwd_flops=float(bwd_flops),
    )


def model_profile_from_json(
    source: Path | str | dict[str, Any],
    model_name: str | None = None,
    gpu_name: str | None = None,
) -> ModelProfileTelemetry:
    """Load `ModelProfileTelemetry` from a Wave 91 profile JSON, `SpeedrunReport`, or telemetry dict."""
    raw_in = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    top_model_name = raw_in.get("model_name") or raw_in.get("name")
    top_gpu_name = raw_in.get("gpu_name")
    raw = dict(raw_in["measured"]) if isinstance(raw_in.get("measured"), dict) else raw_in

    if "profiles" in raw and isinstance(raw["profiles"], list) and raw["profiles"]:
        prof = dict(raw["profiles"][0])
        mcfg = dict(raw.get("model_cfg") or {})
        n_layers = int(mcfg.get("num_layers", 8))
        n_regs = int(mcfg.get("num_registers", 24))
        d_sub = int(mcfg.get("subspace_dim", 16))
        hidden_dim = 2 * n_regs * d_sub
        seq_len = int(prof.get("seq_len", 1024))
        mb = int(prof.get("micro_batch_size", 1))
        batch_tokens = int(prof.get("batch_tokens", 16_384))
        grad_accum = max(1, batch_tokens // max(1, mb * seq_len))
        active_dense = int(prof.get("active_dense_params", 0))
        total_params = int(prof.get("total_params", active_dense))
        sparse_params = int(prof.get("sparse_lookup_params", max(0, total_params - active_dense)))
        fwd_bwd_flops = float(prof.get("total_flops_per_step") or 0.0)
        if fwd_bwd_flops <= 0.0:
            fwd_bwd_flops = (float(prof.get("fwd_flops", 0.0)) + float(prof.get("bwd_flops", 0.0))) * float(grad_accum)
        raw_step_ms = next((prof[k] for k in ("ms_per_step", "step_ms", "step_time_ms") if prof.get(k) is not None), 1000.0)
        step_ms = float(raw_step_ms)
        raw_tps = prof.get("steady_tok_per_s")
        steady_tps = float(raw_tps) if raw_tps is not None else (batch_tokens / max(1e-6, step_ms * 1e-3))
        muon_bytes = float(int(active_dense * 0.70) * BYTES_PER_BF16)
        adam_bytes = float(int(active_dense - int(active_dense * 0.70)) * BYTES_PER_BF16)
        embed_bytes = float(sparse_params * BYTES_PER_BF16)
        name_val = model_name or str(raw.get("variant") or "w91_profile")
        gpu_val = gpu_name or str(raw.get("gpu_name") or "RTX 5060 Ti")
    else:
        n_layers = int(raw.get("num_layers", 12))
        hidden_dim = int(raw.get("hidden_dim", DEFAULT_FALLBACK_HIDDEN_DIM))
        seq_len = int(raw.get("seq_len", 1024))
        mb = int(raw.get("micro_batch_size", 4))
        batch_tokens = int(raw.get("batch_tokens", 16_384))
        grad_accum = int(raw.get("grad_accum", max(1, batch_tokens // max(1, mb * seq_len))))
        active_dense = int(raw.get("active_dense_params", raw.get("total_params", 50_000_000)))
        total_params = int(raw.get("total_params", active_dense))
        fwd_bwd_flops = float(raw.get("fwd_bwd_flops") or (FLOPS_PER_PARAM_TOKEN_FWD_BWD * active_dense * batch_tokens))
        step_ms = float(raw.get("step_time_ms") or (batch_tokens / max(1.0, float(raw.get("steady_tok_per_s", 1000.0))) * 1000.0))
        steady_tps = float(raw.get("steady_tok_per_s") or (batch_tokens / max(1e-6, step_ms * 1e-3)))
        muon_bytes = float(raw.get("muon_param_bytes", active_dense * 0.7 * BYTES_PER_BF16))
        adam_bytes = float(raw.get("adam_param_bytes", active_dense * 0.3 * BYTES_PER_BF16))
        embed_bytes = float(raw.get("embed_param_bytes", max(0, total_params - active_dense) * BYTES_PER_BF16))
        name_val = model_name or str(raw.get("name") or raw.get("model_name") or top_model_name or "profiled_model")
        gpu_val = gpu_name or str(raw.get("gpu_name") or top_gpu_name or "RTX 5060 Ti")

    layer_shapes = tuple(
        (None if lay is None else int(lay), tuple(int(d) for d in shp))
        for lay, shp in (raw.get("layer_muon_shapes") or ())
    )
    part_dummy = ParameterPartitionBytes(
        muon_param_bytes=int(muon_bytes),
        adam_param_bytes=int(adam_bytes),
        embed_param_bytes=int(embed_bytes),
        muon_numel=int(muon_bytes // BYTES_PER_BF16),
        adam_numel=int(adam_bytes // BYTES_PER_BF16),
        embed_numel=int(embed_bytes // BYTES_PER_BF16),
        total_trainable_numel=int((muon_bytes + adam_bytes + embed_bytes) // BYTES_PER_BF16),
        polar_express_flops=float(raw.get("polar_express_flops", 0.0)),
        layer_muon_shapes=layer_shapes,
    )
    hbm_bytes = float(
        raw.get("hbm_bytes_est")
        or estimate_step_hbm_bytes(active_dense, part_dummy, batch_tokens, n_layers, hidden_dim, grad_accum)
    )
    hw_spec = resolve_gpu_hardware_spec(gpu_val)
    uses_fp8 = bool(raw.get("uses_fp8", False))
    cls_res = classify_roofline_regime(fwd_bwd_flops, hbm_bytes, step_ms, hw_spec, uses_fp8=uses_fp8)

    return ModelProfileTelemetry(
        name=name_val,
        seq_len=seq_len,
        batch_tokens=batch_tokens,
        step_time_ms=round(step_ms, 3),
        steady_tok_per_s=round(steady_tps, 1),
        fwd_bwd_flops=fwd_bwd_flops,
        hbm_bytes_est=hbm_bytes,
        muon_param_bytes=muon_bytes,
        adam_param_bytes=adam_bytes,
        embed_param_bytes=embed_bytes,
        num_layers=n_layers,
        is_compute_bound=bool(raw.get("is_compute_bound", cls_res["is_compute_bound"])),
        regime=raw.get("regime", cls_res["regime"]),
        gpu_name=hw_spec.gpu_name,
        active_dense_params=active_dense,
        total_params=total_params,
        achieved_tflops_per_s=float(cls_res["achieved_tflops_per_s"]),
        mfu_ref=float(cls_res["mfu_ref"]),
        arithmetic_intensity=float(cls_res["arithmetic_intensity"]),
        ridge_intensity=float(cls_res["ridge_intensity"]),
        roofline_ideal_ms=float(cls_res["roofline_ideal_ms"]),
        launch_floor_ms=float(cls_res["launch_floor_ms"]),
        polar_express_flops=float(raw.get("polar_express_flops", 0.0)),
        micro_batch_size=mb,
        grad_accum=grad_accum,
        peak_vram_mib=float(raw.get("peak_vram_mib", 0.0)),
        uses_fp8=uses_fp8,
        flop_source=str(raw.get("flop_source", "profile_json")),
        layer_muon_shapes=layer_shapes,
        hidden_dim=hidden_dim,
        fwd_flops=float(raw.get("fwd_flops", 0.0)),
        bwd_flops=float(raw.get("bwd_flops", 0.0)),
    )


def _simulate_layer_pipelined_ms(
    fwd_ms: float,
    bwd_ms: float,
    profile: ModelProfileTelemetry,
    nvlink_bw_gbps: float,
    world_size: int = H100_CLUSTER_NUM_GPUS,
) -> float:
    """Discrete-event 2-stream reverse-topological `layer_pipelined` `DistStiefelMuon` timeline."""
    n_lay = max(1, int(profile.num_layers))
    ring_factor = float(world_size - 1) / float(world_size)
    bw_bytes_ms = max(1.0, float(nvlink_bw_gbps) * 1.0e6)

    layer_muon_bytes_map: dict[int, int] = {}
    layer_polar_flops_map: dict[int, float] = {}
    extra_muon_bytes = 0
    extra_polar_flops = 0.0
    if profile.layer_muon_shapes:
        for lay, shape in profile.layer_muon_shapes:
            n_bytes = int(math.prod(shape)) * BYTES_PER_BF16
            fl = _estimate_polar_express_flops(shape, ns_steps=DEFAULT_POLAR_NS_STEPS)
            if lay is not None and 0 <= lay < n_lay:
                layer_muon_bytes_map[lay] = layer_muon_bytes_map.get(lay, 0) + n_bytes
                layer_polar_flops_map[lay] = layer_polar_flops_map.get(lay, 0.0) + fl
            else:
                extra_muon_bytes += n_bytes
                extra_polar_flops += fl
    else:
        per_lay_bytes = int(profile.muon_param_bytes // float(n_lay))
        per_lay_flops = float(profile.polar_express_flops) / float(n_lay)
        for lay in range(n_lay):
            layer_muon_bytes_map[lay] = per_lay_bytes
            layer_polar_flops_map[lay] = per_lay_flops

    vocab_bytes = float(profile.adam_param_bytes + profile.embed_param_bytes)
    vocab_rs_ag_ms = (2.0 * ring_factor * vocab_bytes) / bw_bytes_ms
    adam_opt_ms = DEFAULT_ADAM_ZERO1_MS + (4.0 * vocab_bytes) / (H100_SXM_HBM3_BW_GBPS * 1.0e6 * 0.5)
    extra_polar_ms = ((extra_polar_flops / float(world_size)) / (DEFAULT_POLAR_NS_REALIZED_TFLOPS * 1.0e12)) * 1000.0
    extra_comm_ms = (2.0 * ring_factor * float(extra_muon_bytes)) / bw_bytes_ms

    bwd_head_ms = DEFAULT_BWD_HEAD_FRAC * bwd_ms
    bwd_per_lay_ms = ((1.0 - DEFAULT_BWD_HEAD_FRAC) * bwd_ms) / float(n_lay)
    comm_free_t = fwd_ms + 0.5 * bwd_head_ms + 0.5 * vocab_rs_ag_ms
    rank_opt_free_t = [0.0 for _ in range(world_size)]
    bcast_done_times: list[float] = []

    for step_idx, lay in enumerate(range(n_lay - 1, -1, -1)):
        t_lay_done = fwd_ms + bwd_head_ms + float(step_idx + 1) * bwd_per_lay_ms
        lay_comm_ms = (ring_factor * float(layer_muon_bytes_map.get(lay, 0))) / bw_bytes_ms
        lay_polar_ms = (layer_polar_flops_map.get(lay, 0.0) / (DEFAULT_POLAR_NS_REALIZED_TFLOPS * 1.0e12)) * 1000.0

        t_red_done = max(t_lay_done, comm_free_t) + lay_comm_ms
        comm_free_t = t_red_done
        owner = lay % world_size
        t_polar_done = max(t_red_done, rank_opt_free_t[owner]) + lay_polar_ms
        rank_opt_free_t[owner] = t_polar_done
        t_bcast_done = max(t_polar_done, comm_free_t) + lay_comm_ms
        comm_free_t = t_bcast_done
        bcast_done_times.append(t_bcast_done)

    t_bwd_end = fwd_ms + bwd_ms
    return max(max(bcast_done_times), t_bwd_end) + extra_comm_ms + extra_polar_ms + 0.5 * vocab_rs_ag_ms + adam_opt_ms


def simulate_overlap_from_param_partition(
    fwd_bwd_ms: float,
    profile: ModelProfileTelemetry,
    nvlink_bw_gbps: float = 700.0,
    overlap_modes: tuple[OverlapMode, ...] = ("blocking", "bucketed", "layer_pipelined"),
    world_size: int = H100_CLUSTER_NUM_GPUS,
) -> dict[str, dict[str, float]]:
    """Simulate `8×H100` NVLink 4.0 comm & `DistStiefelMuon` overlap across requested modes (`<= 8` args)."""
    ring_factor = float(world_size - 1) / float(world_size)
    bw_bytes_ms = max(1.0, float(nvlink_bw_gbps) * 1.0e6)
    total_comm_bytes = float(profile.muon_param_bytes + profile.adam_param_bytes + profile.embed_param_bytes)
    adam_embed_bytes = float(profile.adam_param_bytes + profile.embed_param_bytes)

    allreduce_full_ms = (2.0 * ring_factor * total_comm_bytes) / bw_bytes_ms
    replicated_polar_ms = (float(profile.polar_express_flops) / (DEFAULT_POLAR_NS_REALIZED_TFLOPS * 1.0e12)) * 1000.0
    adam_opt_ms = DEFAULT_ADAM_ZERO1_MS + (4.0 * adam_embed_bytes) / (H100_SXM_HBM3_BW_GBPS * 1.0e6 * 0.5)

    fwd_ms = DEFAULT_FWD_FRAC_OF_STEP * float(fwd_bwd_ms)
    bwd_ms = DEFAULT_BWD_FRAC_OF_STEP * float(fwd_bwd_ms)
    bucket_frac = min(0.35, (DEFAULT_DDP_BUCKET_MB * 1.0e6) / max(1.0, total_comm_bytes))
    exposed_bucket_ms = max(bucket_frac * allreduce_full_ms, allreduce_full_ms - DEFAULT_BWD_OVERLAP_FRAC * bwd_ms)

    m_blocking = float(fwd_bwd_ms) + allreduce_full_ms + replicated_polar_ms + adam_opt_ms
    m_bucketed = min(m_blocking, float(fwd_bwd_ms) + exposed_bucket_ms + replicated_polar_ms + adam_opt_ms)
    m_pipelined = min(m_bucketed, _simulate_layer_pipelined_ms(fwd_ms, bwd_ms, profile, nvlink_bw_gbps, world_size))

    mode_totals = {
        "blocking": m_blocking,
        "bucketed": m_bucketed,
        "layer_pipelined": m_pipelined,
    }
    out: dict[str, dict[str, float]] = {}
    for mode in overlap_modes:
        tot_ms = mode_totals[mode]
        out[mode] = {
            "step_total_ms": round(tot_ms, 4),
            "fwd_bwd_compute_ms": round(float(fwd_bwd_ms), 4),
            "exposed_comm_and_opt_ms": round(max(0.0, tot_ms - float(fwd_bwd_ms)), 4),
            "allreduce_full_ms": round(allreduce_full_ms, 4),
            "replicated_polar_ms": round(replicated_polar_ms, 4),
        }
    return out


def _project_single_level(
    profile: ModelProfileTelemetry,
    hw_ref: GpuHardwareSpec,
    anchor: HardwareAnchorSpec,
    level_idx: int,
    overlap_mode: OverlapMode,
    h100_global_batch: int,
    horizons_m: tuple[float, ...],
) -> dict[str, Any]:
    """Compute one sensitivity band (`pessimistic` / `nominal` / `optimistic`) on `8×H100` (`<= 8` args)."""
    batch_scale = float(h100_global_batch) / float(max(1, profile.batch_tokens))
    scaled_flops = (
        float(profile.fwd_bwd_flops)
        if profile.fwd_bwd_flops > 0.0
        else float(profile.batch_tokens) * anchor.classical_anchor_flops_per_tok
    ) * batch_scale
    scaled_hbm = float(profile.hbm_bytes_est) * batch_scale

    classical_8xh100_tok_s = (anchor.classical_8xh100_anchor_tokens_m * 1.0e6) / (
        max(1.0e-6, anchor.classical_8xh100_speedrun_min) * 60.0
    )
    anchor_mfu_ref = (anchor.classical_anchor_tok_per_s * anchor.classical_anchor_flops_per_tok / 1.0e12) / max(
        1.0e-6, hw_ref.peak_bf16_tflops
    )
    anchor_mfu_8xh100_fp8 = (classical_8xh100_tok_s * anchor.classical_anchor_flops_per_tok / 1.0e12) / (
        float(H100_CLUSTER_NUM_GPUS) * H100_SXM_FP8_PEAK_TFLOPS
    )
    calib_ratio = max(MIN_ANCHOR_CALIB_RATIO, min(MAX_ANCHOR_CALIB_RATIO, anchor_mfu_ref / DEFAULT_ANCHOR_CALIB_REF_MFU))

    if profile.uses_fp8:
        fp8_band = (
            max(0.20, anchor_mfu_8xh100_fp8 * 0.78),
            anchor_mfu_8xh100_fp8,
            min(0.75, anchor_mfu_8xh100_fp8 * 1.15),
        )
        mfu_h100 = fp8_band[level_idx]
        h100_peak_tflops = H100_SXM_FP8_PEAK_TFLOPS
    else:
        mfu_h100 = DEFAULT_BF16_MFU_BAND[level_idx] * calib_ratio
        h100_peak_tflops = H100_SXM_BF16_PEAK_TFLOPS

    hbm_eff = DEFAULT_HBM_BW_EFF_BAND[level_idx]
    t_comp_ms = (scaled_flops / (float(H100_CLUSTER_NUM_GPUS) * h100_peak_tflops * mfu_h100 * 1.0e12)) * 1000.0
    t_hbm_ms = (scaled_hbm / (float(H100_CLUSTER_NUM_GPUS) * H100_SXM_HBM3_BW_GBPS * hbm_eff * 1.0e9)) * 1000.0

    dispatch_speedup = hw_ref.launch_dispatch_speedup_to_h100_band[level_idx]
    launch_scale = max(1.0 / float(max(1, profile.grad_accum)), batch_scale / float(H100_CLUSTER_NUM_GPUS))
    if profile.regime == "compute_bound":
        t_launch_ms = 0.0 if profile.uses_fp8 else (profile.launch_floor_ms * launch_scale) / dispatch_speedup
    else:
        t_launch_ms = (profile.launch_floor_ms * launch_scale) / dispatch_speedup

    fwd_bwd_h100_ms = max(t_comp_ms, t_hbm_ms) + t_launch_ms
    nvlink_bw = DEFAULT_NVLINK_BW_SWEEP_GBPS[level_idx]
    ov = simulate_overlap_from_param_partition(fwd_bwd_h100_ms, profile, nvlink_bw_gbps=nvlink_bw, overlap_modes=(overlap_mode,))[
        overlap_mode
    ]
    step_total_ms = ov["step_total_ms"]
    cluster_tok_s = float(h100_global_batch) / (max(1.0e-6, step_total_ms) * 1.0e-3)
    if cluster_tok_s <= 0.0:
        raise ValueError(f"cluster_tok_s must be > 0, got {cluster_tok_s} (h100_global_batch={h100_global_batch})")
    wall_by_horizon = {f"{h:g}M": round(((h * 1.0e6) / cluster_tok_s) / 60.0, 4) for h in horizons_m}
    anchor_h_key = f"{anchor.classical_8xh100_anchor_tokens_m:g}M"

    return {
        "sensitivity": ("pessimistic", "nominal", "optimistic")[level_idx],
        "overlap_mode": overlap_mode,
        "nvlink_bw_gbps": nvlink_bw,
        "mfu_assumed": round(mfu_h100, 4),
        "hbm_eff_assumed": hbm_eff,
        "t_comp_h100_ms": round(t_comp_ms, 4),
        "t_hbm_h100_ms": round(t_hbm_ms, 4),
        "t_launch_h100_ms": round(t_launch_ms, 4),
        "fwd_bwd_compute_ms": ov["fwd_bwd_compute_ms"],
        "exposed_comm_and_opt_ms": ov["exposed_comm_and_opt_ms"],
        "step_total_ms": step_total_ms,
        "cluster_tok_per_s": round(cluster_tok_s, 1),
        "speedup_vs_measured_1xgpu": round(cluster_tok_s / max(1.0, profile.steady_tok_per_s), 2),
        "wall_minutes_by_horizon": wall_by_horizon,
        "wall_minutes_475m": wall_by_horizon.get(anchor_h_key, round(((475.0e6) / cluster_tok_s) / 60.0, 4)),
    }


def project_single_gpu_to_8xh100(
    profile: ModelProfileTelemetry,
    anchor: HardwareAnchorSpec,
    overlap_sweep: tuple[OverlapMode, ...] = ("blocking", "bucketed", "layer_pipelined"),
    h100_global_batch_tokens: int | None = None,
    target_tokens_m_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Project `1×GPU` telemetry onto `8×H100 SXM5` with anchor calibration & NVLink overlap (`<= 8` args)."""
    if not overlap_sweep:
        raise ValueError("overlap_sweep must contain at least one OverlapMode.")
    if int(profile.batch_tokens) <= 0:
        raise ValueError(f"profile.batch_tokens must be > 0, got {profile.batch_tokens}")
    if h100_global_batch_tokens is not None and int(h100_global_batch_tokens) <= 0:
        raise ValueError(f"h100_global_batch_tokens must be > 0, got {h100_global_batch_tokens}")
    hw_ref = resolve_gpu_hardware_spec(profile.gpu_name if profile.gpu_name != "unknown" else anchor.gpu_name)
    h100_batch = int(h100_global_batch_tokens) if h100_global_batch_tokens is not None else (H100_CLUSTER_NUM_GPUS * int(profile.batch_tokens))
    extra_h = tuple(float(v) for v in (target_tokens_m_map or {}).values() if v is not None and float(v) > 0.0)
    horizons = tuple(dict.fromkeys((*DEFAULT_PROJECTION_HORIZONS_M, anchor.classical_8xh100_anchor_tokens_m, *extra_h)))

    anchor_h100_batch = H100_CLUSTER_NUM_GPUS * MODDED_NANOGPT_REF_BATCH_TOKENS
    anchor_ref_profile = ModelProfileTelemetry(
        name="classical_anchor_ref",
        seq_len=MODDED_NANOGPT_REF_SEQ_LEN,
        batch_tokens=MODDED_NANOGPT_REF_BATCH_TOKENS,
        step_time_ms=anchor.classical_anchor_step_ms,
        steady_tok_per_s=anchor.classical_anchor_tok_per_s,
        fwd_bwd_flops=anchor.classical_anchor_flops_per_tok * float(MODDED_NANOGPT_REF_BATCH_TOKENS),
        hbm_bytes_est=MODDED_NANOGPT_REF_HBM_BYTES,
        muon_param_bytes=MODDED_NANOGPT_REF_MUON_BYTES,
        adam_param_bytes=MODDED_NANOGPT_REF_ADAM_BYTES,
        embed_param_bytes=MODDED_NANOGPT_REF_EMBED_BYTES,
        num_layers=MODDED_NANOGPT_REF_NUM_LAYERS,
        is_compute_bound=True,
        regime="compute_bound",
        gpu_name=hw_ref.gpu_name,
        polar_express_flops=MODDED_NANOGPT_REF_POLAR_FLOPS,
        uses_fp8=True,
    )
    anchor_nom_mode: OverlapMode = "bucketed" if "bucketed" in overlap_sweep else overlap_sweep[0]
    anchor_nom = _project_single_level(anchor_ref_profile, hw_ref, anchor, 1, anchor_nom_mode, anchor_h100_batch, horizons)
    calib_factor = anchor.classical_8xh100_speedrun_min / max(1.0e-6, float(anchor_nom["wall_minutes_475m"]))

    sorted_modes = tuple(m for m in ("blocking", "bucketed", "layer_pipelined") if m in overlap_sweep) or overlap_sweep
    pess_mode = sorted_modes[0]
    nom_mode = "bucketed" if "bucketed" in sorted_modes else sorted_modes[len(sorted_modes) // 2]
    opt_mode = sorted_modes[-1]

    bands: dict[str, dict[str, Any]] = {}
    for b_idx, (b_name, b_mode) in enumerate((("pessimistic", pess_mode), ("nominal", nom_mode), ("optimistic", opt_mode))):
        res = _project_single_level(profile, hw_ref, anchor, b_idx, b_mode, h100_batch, horizons)
        res["anchor_calibrated_speedrun_min"] = round(float(res["wall_minutes_475m"]) * calib_factor, 4)
        bands[b_name] = res

    nominal_fwd_bwd = float(bands["nominal"]["fwd_bwd_compute_ms"])
    overlap_sensitivity: dict[str, dict[str, Any]] = {}
    for m in sorted_modes:
        ov_m = simulate_overlap_from_param_partition(
            nominal_fwd_bwd, profile, nvlink_bw_gbps=DEFAULT_NVLINK_BW_SWEEP_GBPS[1], overlap_modes=(m,)
        )[m]
        tps_m = float(h100_batch) / (max(1.0e-6, ov_m["step_total_ms"]) * 1.0e-3)
        overlap_sensitivity[m] = {
            **ov_m,
            "cluster_tok_per_s": round(tps_m, 1),
            "wall_minutes_475m": round(((475.0e6) / tps_m) / 60.0, 4),
            "anchor_calibrated_speedrun_min": round((((475.0e6) / tps_m) / 60.0) * calib_factor, 4),
        }

    classical_8xh100_tok_s = (anchor.classical_8xh100_anchor_tokens_m * 1.0e6) / (anchor.classical_8xh100_speedrun_min * 60.0)
    target_wall_proj = {
        k: {
            "tokens_m": round(float(v), 4),
            "pessimistic_min": round(((float(v) * 1.0e6) / float(bands["pessimistic"]["cluster_tok_per_s"])) / 60.0, 4),
            "nominal_min": round(((float(v) * 1.0e6) / float(bands["nominal"]["cluster_tok_per_s"])) / 60.0, 4),
            "optimistic_min": round(((float(v) * 1.0e6) / float(bands["optimistic"]["cluster_tok_per_s"])) / 60.0, 4),
        }
        for k, v in (target_tokens_m_map or {}).items()
        if v is not None and float(v) > 0.0
    }

    measured_block = {
        **asdict(profile),
        "anchor_gpu_name": anchor.gpu_name,
        "anchor_tok_per_s": anchor.classical_anchor_tok_per_s,
        "anchor_step_ms": anchor.classical_anchor_step_ms,
    }
    projected_block = {
        "cluster_spec": "8xH100-SXM5-80GB (NVLink 4.0)",
        "h100_global_batch_tokens": h100_batch,
        "anchor_calibration": {
            "classical_8xh100_speedrun_min": anchor.classical_8xh100_speedrun_min,
            "classical_8xh100_anchor_tokens_m": anchor.classical_8xh100_anchor_tokens_m,
            "classical_8xh100_tok_per_s": round(classical_8xh100_tok_s, 1),
            "empirical_anchor_ratio": round(classical_8xh100_tok_s / max(1.0, anchor.classical_anchor_tok_per_s), 2),
            "calibration_factor": round(calib_factor, 5),
        },
        "overlap_sweep_modes": list(sorted_modes),
        "pessimistic": bands["pessimistic"],
        "nominal": bands["nominal"],
        "optimistic": bands["optimistic"],
        "overlap_sensitivity": overlap_sensitivity,
        "target_threshold_projections": target_wall_proj,
    }
    return {
        "schema_version": "1.0",
        "measured": measured_block,
        "projected_8xh100": projected_block,
    }


__all__ = [
    "GpuHardwareSpec", "HardwareAnchorSpec", "ModelProfileTelemetry", "OverlapMode",
    "ParameterPartitionBytes", "ProfileRunConfig", "RooflineRegime",
    "classify_roofline_regime", "estimate_step_hbm_bytes", "measure_model_step_flops",
    "model_profile_from_json", "partition_model_parameter_bytes",
    "profile_model_on_reference_gpu", "project_single_gpu_to_8xh100",
    "resolve_gpu_hardware_spec", "simulate_overlap_from_param_partition",
]
