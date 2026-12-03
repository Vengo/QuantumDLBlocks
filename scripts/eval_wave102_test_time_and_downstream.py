#!/usr/bin/env python3
"""Zero-Backward Test-Time Eval Upgrades (`P4`): Causal `<BOS>`-Reset Carry & Disjoint-Dev Calibration.

When to Use This Building Block:
- Use `scripts/eval_wave102_test_time_and_downstream.py` to evaluate `Wave101ColabQuantumGPT`,
  `Wave102TorchTPUWave101Model`, and future `Wave102` looped/factored quantum checkpoints on
  Official `FineWeb` Shard-0 (`10,485,760` sequential tokens of `fineweb_val_000000.bin`) and
  stratified `Rep64K` with:
  1. Exact zero-backward causal `<BOS>`-reset state carry (`CarryEvalState`) across `1024`-token
     chunks (`doc_ids`, `FatInt8PhaseReadIn` bigram smear, unbounded `float64` `RoPE`, `W=256`
     local KV tail, global half-key shift + bounded KV carry, and `float32` `Compact-WY` state).
  2. GEMM-hoisted 2D scalar `(beta_mult, lo_bias_delta)` calibration on a strictly disjoint dev
     split (`fineweb_val_000000.bin[dev_start_idx : ...]` with `dev_start_idx >= 10_485_761`).
  3. Automatic SM120 (`RTX 5060 Ti`, `Triton 3.8.0` `LLVMDIScope` safety) eager-Born fallback and
     `_TrainingShardReadSpy` legality verification (`0` training-shard reads, `0` backward passes).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_122.md` / `Wave 102` / `Milestone M3` / `Rule 6`):
- `Wave101ColabQuantumGPT` lacks `forward_kv_cached`, and `evaluate_qubit_ensemble_shard0_validation`
  resets context every `1024` tokens. This Rule-6 standalone harness preserves all frozen Wave 95–101
  modules untouched while delivering causal cross-window carry and disjoint scalar calibration.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, get_args, get_type_hints

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qdlblocks.benchmarks.qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _infer_model_device,
    _load_source_slice,
    _open_token_source,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.kernels.fat_born_attn_custom_op import FatBornAttnConfig, fat_born_attn
from qdlblocks.layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    FatInt8PhaseReadIn,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from qdlblocks.layers.wave96_quantum_blocks import (
    WAVE96_BOS_TOKEN_ID,
    _apply_causal_half_key_shift,
    _complex_head_unit_norm,
)
from qdlblocks.layers.wave98_multi_fock_readout import (
    WAVE98_FOCK_WEIGHT_FLOOR,
    WAVE98_HOMODYNE_FLOOR,
    WAVE98_HOMODYNE_RAMP_EPS,
    WAVE98_LO_DETUNE_MAX,
    WAVE98_POVM_WEIGHT_FLOOR,
    _algebraic_positive_weights,
)
from qdlblocks.layers.wave102_unbounded_factored_readout import homodyne_rescaled_intens_and_nll
from qdlblocks.models.wave96_quantum_speedrun_gpt import compute_wave96_doc_ids
from qdlblocks.models.wave100_wide_quantum_gpt import Wave100WideQuantumConfig, Wave100WideQuantumGPT
from qdlblocks.models.wave101_colab_quantum_gpt import Wave101ColabQuantumConfig, Wave101ColabQuantumGPT
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    tpu_pure_born_attn,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md Section 3 & P4 Blueprint
# ==============================================================================
DEFAULT_VAL_PATH: Path = DEFAULT_FINEWEB_VAL_PATH
DEFAULT_OFFICIAL_TEST_TOKENS: int = DEFAULT_SHARD0_VAL_TOKENS
DEFAULT_DEV_START_TOKEN: int = DEFAULT_SHARD0_VAL_TOKENS + 1024
DEFAULT_DEV_MAX_END_TOKEN: int = 11_000_000
DEFAULT_DEV_CALIBRATION_TOKENS: int = 16_384
DEFAULT_EVAL_SEQ_LEN: int = 1024
DEFAULT_EVAL_BATCH_SIZE: int = 8
DEFAULT_EVAL_VOCAB_CHUNK: int = 4096
DEFAULT_LOCAL_KV_CARRY: int = 255
DEFAULT_GLOBAL_KV_CARRY: int = 512
DEFAULT_BETA_MULT_GRID: tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25)
DEFAULT_LO_BIAS_DELTA_GRID: tuple[float, ...] = (-0.60, -0.40, -0.20, 0.00, 0.20, 0.40, 0.60)
DEFAULT_FINE_GRID_STEPS: int = 5
DEFAULT_GLOBAL_CARRY_ABLATION: tuple[int, ...] = (0, 256, 512, 1023)
DEFAULT_SM120_MAJOR: int = 12
DEFAULT_ROPE_BASE: float = FAT_QUANTUM_ROPE_BASE
DEFAULT_PPL_CLAMP_MAX: float = 20.0
DEFAULT_MODES: tuple[str, ...] = ("baseline", "carry_only", "cal_only", "carry_plus_cal")
ALL_VALID_MODES: frozenset[str] = frozenset(DEFAULT_MODES)


@dataclass(frozen=True)
class CarryEvalConfig:
    """Configuration for zero-backward causal `<BOS>`-reset carry evaluation (`<= 8` fields, Rule 2)."""

    seq_len: int = DEFAULT_EVAL_SEQ_LEN
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE
    eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK
    local_kv_carry: int = DEFAULT_LOCAL_KV_CARRY
    global_kv_carry: int = DEFAULT_GLOBAL_KV_CARRY
    compact_wy_fp32_carry: bool = True
    use_carry: bool = True
    no_triton: bool = False


@dataclass(frozen=True)
class ScalarCalConfig:
    """Configuration for strictly disjoint dev-split 2D `(beta_mult, lo_bias_delta)` calibration."""

    dev_start_idx: int = DEFAULT_DEV_START_TOKEN
    dev_tokens: int = DEFAULT_DEV_CALIBRATION_TOKENS
    official_test_end_idx: int = DEFAULT_OFFICIAL_TEST_TOKENS + 1
    beta_mult_grid: tuple[float, ...] = DEFAULT_BETA_MULT_GRID
    lo_bias_delta_grid: tuple[float, ...] = DEFAULT_LO_BIAS_DELTA_GRID
    refine_steps: int = DEFAULT_FINE_GRID_STEPS


@dataclass(frozen=True)
class Shard0EvalRunSpec:
    """Execution parameters for Official Shard-0 evaluation (`<= 8` fields, Rule 2)."""

    max_tokens: int = DEFAULT_OFFICIAL_TEST_TOKENS
    evaluate_rep64k: bool = False
    verify_zero_peek: bool = True


@dataclass(frozen=True)
class P4EvalCLIConfig:
    """Top-level CLI configuration for `eval_wave102_test_time_and_downstream.py` (`<= 8` fields)."""

    checkpoint: Path
    val_path: Path = DEFAULT_VAL_PATH
    modes: tuple[str, ...] = DEFAULT_MODES
    carry_cfg: CarryEvalConfig = field(default_factory=CarryEvalConfig)
    cal_cfg: ScalarCalConfig = field(default_factory=ScalarCalConfig)
    run_spec: Shard0EvalRunSpec = field(default_factory=Shard0EvalRunSpec)
    ablate_global_carry: bool = False
    json_out: Path | None = None


@dataclass
class CarryEvalState:
    """Mutable cross-chunk causal `<BOS>`-reset state carried across sequential eval windows."""

    k_re: dict[int, Tensor] = field(default_factory=dict)
    k_im: dict[int, Tensor] = field(default_factory=dict)
    v_re: dict[int, Tensor] = field(default_factory=dict)
    v_im: dict[int, Tensor] = field(default_factory=dict)
    kv_docs: dict[int, Tensor] = field(default_factory=dict)
    k_unshifted_last: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict)
    wy_s_re: dict[int, Tensor] = field(default_factory=dict)
    wy_s_im: dict[int, Tensor] = field(default_factory=dict)
    prev_readin_last: Tensor | None = None
    prev_doc_last: Tensor | None = None
    wy_doc_end: Tensor | None = None
    rope_offset: int = 0


@dataclass(frozen=True)
class _BlockCarryContext:
    """Bundled per-block step inputs keeping `_forward_block_with_carry` under `<= 8` args."""

    exec_l: int
    x_0: Tensor
    cos_4d: Tensor
    sin_4d: Tensor
    doc_ids: Tensor
    ve_ri: Tensor | None
    resid_scale: float = 1.0


@dataclass
class _ReadoutBaseState:
    """Hoisted readout tensors independent of `(beta_mult, lo_bias_delta)`."""

    xc_proj: Tensor
    w_valid_t: Tensor
    w_pos_valid: Tensor
    row_scale_base: Tensor
    lo_raw_base: Tensor
    row_pi: Tensor
    valid_vocab_size: int
    detune_max: float
    ramp_eps: float
    born_floor: float
    is_single_fock_p4: bool


def should_disable_triton(device: torch.device, no_triton: bool = False) -> bool:
    """Return True on CPU or SM >= 12.0 (`RTX 5060 Ti` `Triton 3.8.0` `LLVMDIScope` guard)."""
    if no_triton or device.type != "cuda":
        return True
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return int(major) >= DEFAULT_SM120_MAJOR
    except Exception:
        return True


def _infer_valid_vocab_size(model: nn.Module) -> int:
    """Infer active vocabulary size across Wave96-102 and Classical configs (`0` fallback bugs)."""
    v_attr = getattr(model, "valid_vocab_size", None)
    if isinstance(v_attr, int) and v_attr > 0:
        return int(v_attr)
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        if hasattr(cfg, "valid_vocab_size") and int(cfg.valid_vocab_size) > 0:
            return int(cfg.valid_vocab_size)
        r_sub = getattr(cfg, "readout_cfg", None)
        if r_sub is not None:
            for k in ("valid_vocab_size", "vocab_size"):
                if hasattr(r_sub, k) and int(getattr(r_sub, k)) > 0:
                    return int(getattr(r_sub, k))
        if hasattr(cfg, "vocab_size") and int(cfg.vocab_size) > 0:
            return min(50257, int(cfg.vocab_size))
    ro = getattr(model, "readout", None)
    if ro is not None:
        if hasattr(ro, "valid_vocab_size") and int(ro.valid_vocab_size) > 0:
            return int(ro.valid_vocab_size)
        r_cfg = getattr(ro, "cfg", None)
        for k in ("valid_vocab_size", "vocab_size"):
            if r_cfg is not None and hasattr(r_cfg, k) and int(getattr(r_cfg, k)) > 0:
                return min(50257, int(getattr(r_cfg, k)))
        if hasattr(ro, "vocab_size") and int(getattr(ro, "vocab_size")) > 0:
            return min(50257, int(getattr(ro, "vocab_size")))
    for attr in ("wte", "lm_head"):
        mod = getattr(model, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            return min(50257, int(mod.weight.shape[0]))
    return 50257


def _resolve_dataclass_type(ftype: Any) -> type[Any] | None:
    if isinstance(ftype, type) and is_dataclass(ftype):
        return ftype
    for arg in get_args(ftype):
        if isinstance(arg, type) and is_dataclass(arg):
            return arg
    return None


def _filter_dataclass_cfg(cfg_cls: type[Any], raw_cfg: dict[str, Any], dev: torch.device, disable_triton: bool) -> Any:
    valid_names = {f.name for f in fields(cfg_cls)}
    try:
        hints = get_type_hints(cfg_cls)
    except Exception:
        hints = {}
    filtered: dict[str, Any] = {}
    for k, v in raw_cfg.items():
        if k not in valid_names:
            continue
        sub_dc = _resolve_dataclass_type(hints.get(k))
        filtered[k] = _filter_dataclass_cfg(sub_dc, v, dev, disable_triton) if (sub_dc is not None and isinstance(v, dict)) else v
    if dev.type != "cuda" and "bfloat16_weights" in valid_names:
        filtered["bfloat16_weights"] = False
    if disable_triton:
        for t_key in ("use_triton_attn", "use_triton_ce"):
            if t_key in valid_names:
                filtered[t_key] = False
    return cfg_cls(**filtered)


def _apply_block_triton_flag_(model: nn.Module, disable_triton: bool) -> None:
    if not disable_triton:
        return
    trunk = getattr(model, "inner", model)
    for attr in ("blocks", "prelude_blocks", "core_blocks", "coda_blocks"):
        for blk in getattr(trunk, attr, ()):
            if hasattr(blk, "use_triton_attn"):
                blk.use_triton_attn = False


def load_wave101_or_wave102_checkpoint(
    ckpt_path: Path | str, device: torch.device, no_triton: bool = False
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Polymorphically load a `Wave101`, `Wave100`, `Wave102TorchTPU`, or `Wave102` checkpoint."""
    path = Path(ckpt_path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(blob.get("cfg", {}))
    sd = blob["model"] if ("model" in blob and blob["model"] is not None) else blob.get("state_dict")
    if sd is None:
        raise KeyError(f"Checkpoint {path} missing 'model'/'state_dict'")

    disable_triton = should_disable_triton(device, no_triton=no_triton)
    has_inner = any(k.startswith("inner.") for k in sd)

    if "topology_mode" in cfg_dict or "readout_cfg" in cfg_dict:
        w102_mod = importlib.import_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt")
        cfg_obj = _filter_dataclass_cfg(getattr(w102_mod, "Wave102ModelConfig"), cfg_dict, device, disable_triton)
        mdl_cls = getattr(w102_mod, "Wave102LoopedQuantumGPT", getattr(w102_mod, "Wave102XLAAndLoopedQuantumGPT", None))
        model: nn.Module = mdl_cls(cfg_obj)
        arch = "wave102_looped"
    elif "checkpoint_readout" in cfg_dict or ("attn_q_chunk_size" in cfg_dict and not has_inner):
        model = Wave102TorchTPUWave101Model(_filter_dataclass_cfg(Wave102TorchTPUConfig, cfg_dict, device, disable_triton))
        arch = "wave102_torchtpu_w101"
    elif has_inner or "beta_span" in cfg_dict:
        model = Wave101ColabQuantumGPT(_filter_dataclass_cfg(Wave101ColabQuantumConfig, cfg_dict, device, disable_triton))
        arch = "wave101"
    elif "bipartite_mat_dim" in cfg_dict:
        model = Wave100WideQuantumGPT(_filter_dataclass_cfg(Wave100WideQuantumConfig, cfg_dict, device, disable_triton))
        arch = "wave100"
    else:
        raise ValueError(f"Unrecognized checkpoint architecture in {path}: keys={sorted(cfg_dict.keys())}")

    model.load_state_dict(sd, strict=True)
    _apply_block_triton_flag_(model, disable_triton)
    model.to(device).eval()
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()
    return model, arch, {"cfg": cfg_dict, "meta": blob.get("meta", {}), "disable_triton": disable_triton}


def _resolve_work_dtype(ref_tensor: Tensor, device: torch.device) -> torch.dtype:
    if ref_tensor.dtype in (torch.float64, torch.bfloat16):
        return ref_tensor.dtype
    try:
        if torch.is_autocast_enabled(device.type) and torch.get_autocast_dtype(device.type) == torch.bfloat16:
            return torch.bfloat16
    except RuntimeError:
        pass
    return ref_tensor.dtype


def _read_in_with_carry(read_in: nn.Module, idx_chunk: Tensor, doc_ids: Tensor, state: CarryEvalState, bos_id: int) -> Tensor:
    """Run `Wave99UnitaryInt8ReadIn` or `FatInt8PhaseReadIn` with `<BOS>`-gated cross-chunk smear carry."""
    fat_ri = getattr(read_in, "fat_readin", None)
    if fat_ri is None and isinstance(read_in, FatInt8PhaseReadIn):
        fat_ri = read_in

    if fat_ri is not None:
        out_dt = _resolve_work_dtype(fat_ri.lift_proj.weight_re, idx_chunk.device)
        phi_ste = fat_ri.phase_table(idx_chunk)
        cs = torch.cat((torch.cos(phi_ste) * fat_ri.phase_scale, torch.sin(phi_ste) * fat_ri.phase_scale), dim=-1).to(dtype=out_dt)
        x_ri = fat_ri.lift_proj(cs)
        next_last = x_ri[:, -1:].detach()
        if state.prev_readin_last is not None and state.prev_doc_last is not None:
            x_prev = torch.cat((state.prev_readin_last.to(x_ri.dtype), x_ri[:, :-1]), dim=1)
            doc_prev = torch.cat((state.prev_doc_last, doc_ids[:, :-1]), dim=1)
            same_doc = (doc_ids == doc_prev).unsqueeze(-1).float()
            g_raw = fat_ri.smear_gate(x_ri[:, :, : fat_ri.smear_ch].to(fat_ri.smear_gate.weight.dtype)).float()
            x_ri = x_ri + (fat_ri.smear_lambda.float() * rational_sigmoid_01(g_raw) * same_doc).to(x_ri.dtype) * x_prev
        elif idx_chunk.size(1) > 1:
            g_raw = fat_ri.smear_gate(x_ri[:, 1:, : fat_ri.smear_ch].to(fat_ri.smear_gate.weight.dtype)).float()
            same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
            g_cast = (fat_ri.smear_lambda.float() * rational_sigmoid_01(g_raw) * same_doc).to(x_ri.dtype)
            x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_cast * x_ri[:, :-1]), dim=1)
        state.prev_readin_last = next_last
        return complex_rms_norm(x_ri)

    direct_pt = getattr(read_in, "direct_phase_table", None)
    if direct_pt is not None:
        smear_raw, phase_scale = getattr(read_in, "smear_raw"), float(getattr(read_in, "phase_scale"))
        dt = _resolve_work_dtype(smear_raw, idx_chunk.device)
        if dt == torch.float32 and idx_chunk.is_cuda:
            dt = torch.bfloat16
        phi_ste = direct_pt(idx_chunk)
        x_ri = torch.cat((torch.cos(phi_ste) * phase_scale, torch.sin(phi_ste) * phase_scale), dim=-1).to(dtype=dt)
        next_last = x_ri[:, -1:].detach()
        g = rational_sigmoid_01(smear_raw.float()).to(dtype=x_ri.dtype)
        if state.prev_readin_last is not None and state.prev_doc_last is not None:
            prev = torch.cat((state.prev_readin_last.to(x_ri.dtype), x_ri[:, :-1]), dim=1)
            doc_prev = torch.cat((state.prev_doc_last, doc_ids[:, :-1]), dim=1)
            mask = ((doc_ids == doc_prev) & (idx_chunk != bos_id)).to(dtype=x_ri.dtype).unsqueeze(-1)
            x_ri = x_ri + g * (prev * mask)
        elif idx_chunk.size(1) > 1:
            prev = torch.cat((torch.zeros_like(x_ri[:, :1]), x_ri[:, :-1]), dim=1)
            same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).to(dtype=x_ri.dtype)
            mask = torch.cat((torch.zeros_like(same_doc[:, :1]), same_doc), dim=1).unsqueeze(-1)
            x_ri = x_ri + g * (prev * mask)
        state.prev_readin_last = next_last
        return complex_rms_norm(x_ri)

    return read_in(idx_chunk, apply_smear=True, doc_ids=doc_ids)


def _get_rope_cos_sin_unbounded(
    rope: Any, seq_t: int, rope_offset: int, dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Compute `(cos_4d, sin_4d)` using cached tables up to `max_seq_len`, else `float64` RoPE."""
    max_seq = int(getattr(rope, "max_seq_len", 2048))
    if rope_offset >= 0 and (rope_offset + seq_t) <= max_seq and hasattr(rope, "get_cos_sin"):
        return rope.get_cos_sin(seq_t, dtype=dtype, offset=rope_offset)

    head_dim = int(getattr(rope, "head_dim", 64))
    base = float(getattr(rope, "base", DEFAULT_ROPE_BASE))
    rot_dims = max(1, head_dim // 2)
    rot_freq = 1.0 / (base ** (torch.arange(0, rot_dims, device=device, dtype=torch.float64) / float(rot_dims)))
    inv_freq = torch.cat((rot_freq, torch.zeros(head_dim - rot_dims, device=device, dtype=torch.float64)), dim=0)
    ang = torch.outer(torch.arange(rope_offset, rope_offset + seq_t, device=device, dtype=torch.float64), inv_freq)
    return torch.cos(ang).to(dtype=dtype).unsqueeze(0).unsqueeze(0), torch.sin(ang).to(dtype=dtype).unsqueeze(0).unsqueeze(0)


def _apply_compact_wy_with_carry(
    wy: Any, x: Tensor, doc_ids: Tensor, exec_l: int, state: CarryEvalState, compact_wy_fp32: bool
) -> Tensor:
    """Run `Wave96StableCompactWYHouseholder` with cross-chunk `seed_state` carry in `float32`/`64`."""
    bsz, seq_t, _ = x.shape
    work_dt = _resolve_work_dtype(x, x.device)
    xr_in, xi_in = x.to(work_dt).chunk(2, dim=-1)
    psi_re = xr_in.view(bsz, seq_t, wy.num_heads, wy.head_dim).transpose(1, 2)
    psi_im = xi_in.view(bsz, seq_t, wy.num_heads, wy.head_dim).transpose(1, 2)
    v_re, v_im, tau_re, tau_im = wy._compute_reflectors_and_tau(x, work_dt)
    if compact_wy_fp32 and x.dtype != torch.float64:
        psi_re, psi_im = psi_re.float(), psi_im.float()
        v_re, v_im = v_re.float(), v_im.float()
        tau_re, tau_im = tau_re.float(), tau_im.float()

    has_seed = exec_l in state.wy_s_re and state.wy_doc_end is not None
    seed = (state.wy_s_re[exec_l], state.wy_s_im[exec_l], state.wy_doc_end) if has_seed else None
    y_re, y_im, s_end_r, s_end_i, _ = wy._run_chunked_wy(psi_re, psi_im, v_re, v_im, tau_re, tau_im, doc_ids, seed_state=seed)
    state.wy_s_re[exec_l], state.wy_s_im[exec_l] = s_end_r.detach(), s_end_i.detach()
    out_re = y_re.transpose(1, 2).reshape(bsz, seq_t, wy.complex_dim)
    out_im = y_im.transpose(1, 2).reshape(bsz, seq_t, wy.complex_dim)
    return torch.cat((out_re, out_im), dim=-1).to(dtype=x.dtype)


def _run_attn_with_carry(
    blk: Any,
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    ctx: _BlockCarryContext,
    state: CarryEvalState,
    carry_cfg: CarryEvalConfig,
) -> tuple[Tensor, Tensor]:
    """Run causal `<BOS>`-isolated `p=2` Born attention with bounded per-layer KV tail carry."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    win = int(getattr(blk, "window_size", 0))
    eps = float(getattr(blk, "eps", FAT_QUANTUM_NORM_EPS))
    use_triton_now = bool(getattr(blk, "use_triton_attn", False)) and (not carry_cfg.no_triton)
    vac_floor = blk._effective_vac_floor() if hasattr(blk, "_effective_vac_floor") else None
    keep_len = int(carry_cfg.local_kv_carry if win > 0 else carry_cfg.global_kv_carry)
    exec_l = ctx.exec_l

    if keep_len > 0 and exec_l in state.k_re:
        k_re_f = torch.cat((state.k_re[exec_l], k_re), dim=2)
        k_im_f = torch.cat((state.k_im[exec_l], k_im), dim=2)
        v_re_f = torch.cat((state.v_re[exec_l], v_re), dim=2)
        v_im_f = torch.cat((state.v_im[exec_l], v_im), dim=2)
        doc_f = torch.cat((state.kv_docs[exec_l], ctx.doc_ids), dim=1)
        eff_cfg = FatBornAttnConfig(mode="kv_cached_ar", window_size=win, eps=eps, use_triton=use_triton_now, query_chunk_size=1024)
        o_re, o_im = fat_born_attn((q_re, q_im), (k_re_f, k_im_f), (v_re_f, v_im_f), doc_ids=doc_f, vac_floor=vac_floor, cfg=eff_cfg)
        k_src_r, k_src_i, v_src_r, v_src_i, d_src = k_re_f, k_im_f, v_re_f, v_im_f, doc_f
    else:
        if hasattr(blk, "use_triton_attn"):
            eff_cfg = FatBornAttnConfig(mode="pure_ar", window_size=win, eps=eps, use_triton=use_triton_now, query_chunk_size=1024)
            o_re, o_im = fat_born_attn((q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids=ctx.doc_ids, vac_floor=vac_floor, cfg=eff_cfg)
        else:
            o_re, o_im = tpu_pure_born_attn((q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids=ctx.doc_ids, vac_floor=vac_floor, attn_params=(win, 0, eps))
        k_src_r, k_src_i, v_src_r, v_src_i, d_src = k_re, k_im, v_re, v_im, ctx.doc_ids

    if keep_len > 0:
        state.k_re[exec_l] = k_src_r[:, :, -keep_len:].detach()
        state.k_im[exec_l] = k_src_i[:, :, -keep_len:].detach()
        state.v_re[exec_l] = v_src_r[:, :, -keep_len:].detach()
        state.v_im[exec_l] = v_src_i[:, :, -keep_len:].detach()
        state.kv_docs[exec_l] = d_src[:, -keep_len:].detach()
    return o_re, o_im


def _forward_block_with_carry(
    blk: Any, x_ri: Tensor, ctx: _BlockCarryContext, state: CarryEvalState, carry_cfg: CarryEvalConfig
) -> Tensor:
    """Execute one `Wave100`/`Wave101`/`Wave102` block with causal half-key, KV, and Compact-WY carry."""
    bsz, seq_t, _ = x_ri.shape
    x = blk.block_lambdas[0].to(x_ri.dtype) * x_ri + blk.block_lambdas[1].to(x_ri.dtype) * ctx.x_0
    h = complex_rms_norm(x, eps=blk.eps)

    q_re, q_im, k_re, k_im, v_re, v_im = blk.qkv_proj(h)
    if ctx.ve_ri is not None and getattr(blk, "ve_gate", None) is not None and getattr(blk, "sa_lambdas", None) is not None:
        ve_re, ve_im = ctx.ve_ri.chunk(2, dim=-1)
        vg = (2.0 * rational_sigmoid_01(blk.ve_gate(h[..., : blk.gate_ch].to(blk.ve_gate.weight.dtype)).float())).unsqueeze(-1).to(v_re.dtype)
        s0, s1 = blk.sa_lambdas[0].to(v_re.dtype), blk.sa_lambdas[1].to(v_re.dtype)
        v_re = s0 * v_re + s1 * (ve_re.view(bsz, seq_t, blk.num_heads, blk.head_dim) * vg)
        v_im = s0 * v_im + s1 * (ve_im.view(bsz, seq_t, blk.num_heads, blk.head_dim) * vg)

    q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=blk.eps)
    k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=blk.eps)
    v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
    q_re, q_im = apply_fat_complex_rope(q_re, q_im, ctx.cos_4d, ctx.sin_4d)
    k_re, k_im = apply_fat_complex_rope(k_re, k_im, ctx.cos_4d, ctx.sin_4d)

    if int(blk.window_size) == 0:
        next_k_last = (k_re[:, :, -1:].detach(), k_im[:, :, -1:].detach())
        if ctx.exec_l in state.k_unshifted_last and state.prev_doc_last is not None:
            k_prev_r, k_prev_i = state.k_unshifted_last[ctx.exec_l]
            k_re_ext, k_im_ext = _apply_causal_half_key_shift(
                torch.cat((k_prev_r, k_re), dim=2),
                torch.cat((k_prev_i, k_im), dim=2),
                torch.cat((state.prev_doc_last, ctx.doc_ids), dim=1),
            )
            k_re, k_im = k_re_ext[:, :, 1:], k_im_ext[:, :, 1:]
        elif seq_t > 1:
            k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, ctx.doc_ids)
        state.k_unshifted_last[ctx.exec_l] = next_k_last

    q_re, q_im = q_re * blk.qk_scale, q_im * blk.qk_scale
    k_re, k_im = k_re * blk.qk_scale, k_im * blk.qk_scale
    o_re, o_im = _run_attn_with_carry(blk, (q_re, q_im), (k_re, k_im), (v_re, v_im), ctx, state, carry_cfg)

    vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=blk.eps)
    ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    xsa_a = (blk.xsa_raw.float() * torch.rsqrt(1.0 + blk.xsa_raw.float().square())).view(1, blk.num_heads, 1, 1)
    o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
    o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

    ag = (2.0 * rational_sigmoid_01(blk.attn_gate(h[..., : blk.gate_ch].to(blk.attn_gate.weight.dtype)).float())).unsqueeze(-1).to(x_ri.dtype)
    o_re_f = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.complex_dim)
    o_im_f = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.complex_dim)
    r_sc = float(ctx.resid_scale)
    attn_upd = blk.out_proj(torch.cat((o_re_f, o_im_f), dim=-1))
    x = x + (attn_upd if r_sc == 1.0 else attn_upd * r_sc)

    wy_mod = getattr(blk, "compact_wy", None)
    if wy_mod is not None:
        if hasattr(wy_mod, "_run_chunked_wy"):
            x = _apply_compact_wy_with_carry(wy_mod, x, ctx.doc_ids, ctx.exec_l, state, carry_cfg.compact_wy_fp32_carry)
        else:
            x = wy_mod(x, doc_ids=ctx.doc_ids)
    ent_out = blk.entangler(x)
    x = ent_out if r_sc == 1.0 else (x + (ent_out - x) * r_sc)
    mlp_upd = blk.mlp(x)
    return x + (mlp_upd if r_sc == 1.0 else mlp_upd * r_sc)


def _resolve_execution_schedule(trunk: Any) -> list[tuple[int, Any, bool]]:
    if hasattr(trunk, "core_blocks") and hasattr(trunk, "prelude_blocks") and hasattr(trunk, "coda_blocks"):
        sched: list[tuple[int, Any, bool]] = []
        exec_l = 0
        for blk in trunk.prelude_blocks:
            sched.append((exec_l, blk, False))
            exec_l += 1
        for _ in range(int(getattr(trunk, "num_loops", 1))):
            for blk in trunk.core_blocks:
                sched.append((exec_l, blk, True))
                exec_l += 1
        for blk in trunk.coda_blocks:
            sched.append((exec_l, blk, False))
            exec_l += 1
        return sched
    return [(idx_l, blk, False) for idx_l, blk in enumerate(trunk.blocks)]


@torch.no_grad()
def forward_trunk_with_carry(model: nn.Module, idx_chunk: Tensor, state: CarryEvalState, carry_cfg: CarryEvalConfig) -> Tensor:
    """Zero-backward causal `<BOS>`-reset trunk forward carrying state across sequential chunks."""
    trunk = getattr(model, "inner", model)
    bos_id = int(getattr(trunk, "bos_token_id", WAVE96_BOS_TOKEN_ID))
    local_docs = compute_wave96_doc_ids(idx_chunk, bos_id)
    doc_ids = (local_docs + state.prev_doc_last) if state.prev_doc_last is not None else local_docs
    x_0 = _read_in_with_carry(trunk.read_in, idx_chunk, doc_ids, state, bos_id)
    ves = [bank(idx_chunk) for bank in getattr(trunk, "ve_banks", ())]
    seq_t = int(idx_chunk.size(1))
    cos_4d, sin_4d = _get_rope_cos_sin_unbounded(trunk.rope, seq_t, state.rope_offset, x_0.dtype, x_0.device)

    x, sched = x_0, _resolve_execution_schedule(trunk)
    n_tot, n_half = len(sched), len(sched) // 2
    enc_states: list[Tensor] = []
    skip_weights, psi0_hw, ve_fn = getattr(trunk, "skip_weights", None), getattr(trunk, "psi0_highway", None), getattr(trunk, "_ve_for_layer", None)
    loop_inj, loop_ph = getattr(trunk, "loop_injector", None), getattr(trunk, "loop_phase", None)
    core_blocks = getattr(trunk, "core_blocks", ())
    is_looped_trunk = bool(getattr(trunk, "is_looped", False) and core_blocks)
    n_core = max(1, len(core_blocks)) if is_looped_trunk else 1
    k_loops = max(1, int(getattr(trunk, "num_loops", 1)))
    deeploop_scale = (1.0 / math.sqrt(float(k_loops))) if is_looped_trunk else 1.0
    x_pre: Tensor | None = None
    core_step = 0

    for exec_l, blk, is_core in sched:
        if skip_weights is not None and exec_l >= n_half and enc_states:
            x = x + rational_sigmoid_01(skip_weights[exec_l - n_half].float()).to(x.dtype) * enc_states.pop()
        if is_core:
            if x_pre is None:
                x_pre = x
            if (core_step % n_core) == 0:
                k_idx = core_step // n_core
                if k_idx > 0 and loop_inj is not None:
                    x = loop_inj(x, x_pre, k_idx)
                if loop_ph is not None:
                    x = loop_ph(x, k_idx)
            core_step += 1
            r_scale = deeploop_scale
        else:
            r_scale = 1.0
        if psi0_hw is not None:
            x = psi0_hw(x, x_0, min(exec_l, int(psi0_hw.num_layers) - 1))
        ve_ri = ve_fn(exec_l, n_tot, ves) if callable(ve_fn) else None
        ctx = _BlockCarryContext(exec_l=exec_l, x_0=x_0, cos_4d=cos_4d, sin_4d=sin_4d, doc_ids=doc_ids, ve_ri=ve_ri, resid_scale=r_scale)
        x = _forward_block_with_carry(blk, x, ctx, state, carry_cfg)
        if skip_weights is not None and exec_l < n_half:
            enc_states.append(x)

    state.prev_doc_last = doc_ids[:, -1:].detach()
    state.wy_doc_end = doc_ids[:, -1].detach()
    state.rope_offset += seq_t
    return complex_rms_norm(x, eps=float(getattr(getattr(trunk, "cfg", None), "eps", FAT_QUANTUM_NORM_EPS)))


def _extract_readout_base_state(readout: Any, h_read: Tensor) -> _ReadoutBaseState:
    """Extract readout tensors independent of `(beta_mult, lo_bias_delta)` for single-GEMM sweeps."""
    acc_dt = torch.float64 if h_read.dtype == torch.float64 else torch.float32
    v_eff = int(getattr(readout, "valid_vocab_size", None) or getattr(readout, "vocab_size", 50257))
    eps = float(getattr(getattr(readout, "cfg", None), "eps", FAT_QUANTUM_NORM_EPS))

    if hasattr(readout, "_prepare_inputs"):
        xc_norm, w_eff, w_pos, row_scale_base, _, row_pi = readout._prepare_inputs(h_read, use_eval_cache=True)
        xc_lo = xc_norm if xc_norm.dtype == readout.lo_proj.weight.dtype else xc_norm.to(readout.lo_proj.weight.dtype)
        lo_raw_base = readout.lo_proj(xc_lo).to(acc_dt).squeeze(-1) + readout.lo_bias.to(acc_dt)
        return _ReadoutBaseState(
            xc_proj=xc_norm.reshape(-1, xc_norm.size(-1)),
            w_valid_t=w_eff[:v_eff].t().contiguous(),
            w_pos_valid=w_pos[:v_eff].float(),
            row_scale_base=row_scale_base.reshape(-1).float(),
            lo_raw_base=lo_raw_base.reshape(-1).float(),
            row_pi=row_pi.reshape(-1, 3).float(),
            valid_vocab_size=v_eff,
            detune_max=float(WAVE98_LO_DETUNE_MAX),
            ramp_eps=float(getattr(readout, "ramp_eps", WAVE98_HOMODYNE_RAMP_EPS)),
            born_floor=float(getattr(readout, "born_floor", WAVE98_HOMODYNE_FLOOR)),
            is_single_fock_p4=(getattr(readout, "fock_proj", None) is None),
        )

    work_dt = _resolve_work_dtype(h_read, h_read.device)
    h_f = h_read.to(acc_dt)
    xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + eps)).to(dtype=work_dt)
    u_out = getattr(readout, "u_out", None)
    if u_out is not None:
        u_w = u_out if u_out.dtype == work_dt else u_out.to(dtype=work_dt)
        xc_sub = F.linear(xc_norm, u_w.t())
    else:
        xc_sub = xc_norm
    if hasattr(readout, "normalized_vocab_weights"):
        w_eff = readout.normalized_vocab_weights(work_dt=work_dt)[:v_eff]
    else:
        w_raw = (readout.w_sub if hasattr(readout, "w_sub") else readout.w_vocab)[:v_eff].to(acc_dt)
        w_eff = (w_raw * torch.rsqrt(w_raw.square().sum(dim=-1, keepdim=True) + eps)).to(dtype=work_dt)
    w_pos = _algebraic_positive_weights(readout.povm_theta[:v_eff].to(acc_dt), WAVE98_POVM_WEIGHT_FLOOR).float()
    beta_eff = readout.compute_beta_eff().to(acc_dt)
    xc_v = xc_norm if xc_norm.dtype == readout.vac_proj.weight.dtype else xc_norm.to(readout.vac_proj.weight.dtype)
    cos_vac = torch.rsqrt(1.0 + readout.vac_proj(xc_v).to(acc_dt).square().sum(dim=-1))
    row_scale_base = (beta_eff * cos_vac).reshape(-1).float()
    xc_lo = xc_norm if xc_norm.dtype == readout.lo_proj.weight.dtype else xc_norm.to(readout.lo_proj.weight.dtype)
    lo_raw_base = (readout.lo_proj(xc_lo).to(acc_dt).squeeze(-1) + readout.lo_bias.to(acc_dt)).reshape(-1).float()
    if getattr(readout, "fock_proj", None) is not None and getattr(readout, "fock_bias", None) is not None:
        f_w = _algebraic_positive_weights(readout.fock_proj(xc_v).to(acc_dt) + readout.fock_bias.to(acc_dt), WAVE98_FOCK_WEIGHT_FLOOR)
        row_pi = (f_w / f_w.sum(dim=-1, keepdim=True)).reshape(-1, 3).float()
        is_p4 = False
    else:
        row_pi = torch.zeros((row_scale_base.numel(), 3), device=h_read.device, dtype=torch.float32)
        row_pi[:, 2] = 1.0
        is_p4 = True
    return _ReadoutBaseState(
        xc_proj=xc_sub.reshape(-1, xc_sub.size(-1)),
        w_valid_t=w_eff.t().contiguous(),
        w_pos_valid=w_pos,
        row_scale_base=row_scale_base,
        lo_raw_base=lo_raw_base,
        row_pi=row_pi,
        valid_vocab_size=v_eff,
        detune_max=float(WAVE98_LO_DETUNE_MAX),
        ramp_eps=float(getattr(readout, "ramp_eps", WAVE98_HOMODYNE_RAMP_EPS)),
        born_floor=float(getattr(readout, "born_floor", WAVE98_HOMODYNE_FLOOR)),
        is_single_fock_p4=is_p4,
    )


def _compute_rval_intens_and_nll(
    r_val: Tensor, base: _ReadoutBaseState, s0_s1: tuple[int, int], yc_safe: Tensor, valid: Tensor, shift: tuple[float, float]
) -> tuple[Tensor, Tensor]:
    s0, s1 = s0_s1
    s_c = base.row_scale_base[s0:s1] * float(shift[0])
    lo_c = base.lo_raw_base[s0:s1] + float(shift[1])
    d_c = base.detune_max * (lo_c * torch.rsqrt(1.0 + lo_c.square()))
    u = 1.0 + 0.125 * (s_c.unsqueeze(1) * r_val - d_c.unsqueeze(1))
    up = 0.5 * (u + torch.sqrt(u.square() + base.ramp_eps))
    fock_pi = None if base.is_single_fock_p4 else base.row_pi[s0:s1]
    intens, nll_raw = homodyne_rescaled_intens_and_nll(
        up, base.w_pos_valid, yc_safe, base.born_floor, fock_pi=fock_pi
    )
    nll_c = torch.where(valid, nll_raw, nll_raw.new_zeros(()))
    return intens, nll_c


@torch.no_grad()
def eval_readout_multi_shifts(
    readout: Any, h_read: Tensor, targets: Tensor, shift_list: tuple[tuple[float, float], ...], eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK
) -> list[tuple[float, float, int]]:
    """Evaluate multiple `(beta_mult, lo_bias_delta)` tuples on one hoisted vocab GEMM pass."""
    base = _extract_readout_base_state(readout, h_read)
    y_flat = targets.reshape(-1).long()
    n_tok = base.xc_proj.size(0)
    c_sz = max(1, min(int(eval_vocab_chunk_size), n_tok))
    n_shifts = len(shift_list)
    nll_acc = torch.zeros((n_shifts,), device=h_read.device, dtype=torch.float64)
    hit_acc = torch.zeros((n_shifts,), device=h_read.device, dtype=torch.float64)
    tot_cnt = 0

    for s0 in range(0, n_tok, c_sz):
        s1 = min(n_tok, s0 + c_sz)
        yc = y_flat[s0:s1]
        valid = (yc >= 0) & (yc < base.valid_vocab_size)
        cnt_c = int(valid.sum())
        if cnt_c == 0:
            continue
        yc_safe = torch.where(valid, yc, yc.new_zeros(()))
        r_val = torch.mm(base.xc_proj[s0:s1], base.w_valid_t).float()
        for idx_s, sh in enumerate(shift_list):
            intens, nll_c = _compute_rval_intens_and_nll(r_val, base, (s0, s1), yc_safe, valid, sh)
            nll_acc[idx_s] += nll_c.sum().to(torch.float64)
            hit_acc[idx_s] += ((intens.argmax(dim=-1) == yc_safe) & valid).sum().to(torch.float64)
        tot_cnt += cnt_c

    nll_list, hit_list = nll_acc.cpu().tolist(), hit_acc.cpu().tolist()
    return [(float(nll_list[i]), float(hit_list[i]), tot_cnt) for i in range(n_shifts)]


@torch.no_grad()
def eval_readout_with_scalars(
    readout: Any, h_read: Tensor, targets: Tensor, cal_shifts: tuple[float, float] = (1.0, 0.0), eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK
) -> tuple[float, float, int]:
    """Evaluate exact `(nll_sum, top1_hits, valid_count)` with `(beta_mult, lo_bias_delta)`."""
    return eval_readout_multi_shifts(readout, h_read, targets, (cal_shifts,), eval_vocab_chunk_size=eval_vocab_chunk_size)[0]


def _build_refined_grid(best_b: float, best_d: float, cal_cfg: ScalarCalConfig) -> list[tuple[float, float]]:
    b_vals = sorted(float(x) for x in cal_cfg.beta_mult_grid)
    d_vals = sorted(float(x) for x in cal_cfg.lo_bias_delta_grid)
    b_step = (b_vals[-1] - b_vals[0]) / max(1, len(b_vals) - 1) if len(b_vals) > 1 else 0.05
    d_step = (d_vals[-1] - d_vals[0]) / max(1, len(d_vals) - 1) if len(d_vals) > 1 else 0.20
    k = max(3, int(cal_cfg.refine_steps))
    b_grid = [max(0.25, best_b + b_step * (2.0 * i / float(k - 1) - 1.0)) for i in range(k)]
    d_grid = [best_d + d_step * (2.0 * i / float(k - 1) - 1.0) for i in range(k)]
    return [(b, d) for b in b_grid for d in d_grid]


def _extract_features_no_carry(model: nn.Module, x_b: Tensor) -> Tensor:
    fn = getattr(model, "extract_readout_features", None) or getattr(model, "forward_features", None)
    if fn is None:
        raise AttributeError(f"Model {type(model).__name__} lacks extract_readout_features and forward_features")
    out = fn(x_b)
    return out[0] if isinstance(out, tuple) else out


def _extract_dev_features_and_targets(
    model: nn.Module, val_path: Path | str | np.ndarray | Tensor, cal_cfg: ScalarCalConfig, carry_cfg: CarryEvalConfig
) -> tuple[list[tuple[Tensor, Tensor]], int, int]:
    dev = _infer_model_device(model)
    v_eff = _infer_valid_vocab_size(model)
    opened = _open_token_source(val_path)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    dev_start = int(cal_cfg.dev_start_idx)
    usable = n_avail - dev_start
    if usable < 2:
        raise ValueError(f"Insufficient tokens at dev_start_idx={dev_start} (avail={n_avail})")

    t_len = min(max(1, int(carry_cfg.seq_len)), usable)
    b_streams = min(max(1, int(carry_cfg.batch_size)), usable // t_len)
    if usable < t_len or b_streams < 1:
        raise ValueError(f"Insufficient dev tokens ({usable}) for seq_len={t_len} at dev_start_idx={dev_start}")
    n_chunks = max(1, min(int(cal_cfg.dev_tokens), usable) // (b_streams * t_len))
    dev_end = dev_start + n_chunks * b_streams * t_len

    cached_batches: list[tuple[Tensor, Tensor]] = []
    state = CarryEvalState()
    with torch.inference_mode(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for c_idx in range(n_chunks):
            seqs = [_load_source_slice(opened, dev_start + (s_i * n_chunks + c_idx) * t_len, dev_start + (s_i * n_chunks + c_idx) * t_len + t_len + 1, v_eff, dev) for s_i in range(b_streams)]
            x_b = torch.stack([s[:-1] for s in seqs], dim=0).contiguous()
            y_b = torch.stack([s[1:] for s in seqs], dim=0).contiguous()
            h_read = forward_trunk_with_carry(model, x_b, state, carry_cfg) if carry_cfg.use_carry else _extract_features_no_carry(model, x_b)
            cached_batches.append((h_read.detach(), y_b.detach()))
    return cached_batches, dev_start, dev_end


def _sweep_hoisted_grid_on_batches(
    readout: Any, batches: list[tuple[Tensor, Tensor]], grid: list[tuple[float, float]], eval_vocab_chunk: int
) -> tuple[tuple[float, float], float, dict[tuple[float, float], float]]:
    dev = batches[0][0].device
    n_pts = len(grid)
    nll_totals = torch.zeros((n_pts,), device=dev, dtype=torch.float64)
    tot_cnt = 0
    sub_chunk = min(1024, max(256, int(eval_vocab_chunk) // 4))
    g_batch_sz = 2
    b_all = torch.tensor([float(p[0]) for p in grid], device=dev, dtype=torch.float32)
    d_all = torch.tensor([float(p[1]) for p in grid], device=dev, dtype=torch.float32)

    with torch.inference_mode():
        for h_b, y_b in batches:
            base = _extract_readout_base_state(readout, h_b)
            y_flat, n_tok = y_b.reshape(-1).long(), base.xc_proj.size(0)
            for s0 in range(0, n_tok, sub_chunk):
                s1 = min(n_tok, s0 + sub_chunk)
                yc = y_flat[s0:s1]
                valid = (yc >= 0) & (yc < base.valid_vocab_size)
                cnt_c = int(valid.sum())
                if cnt_c == 0:
                    continue
                yc_safe = torch.where(valid, yc, yc.new_zeros(()))
                r_val = torch.mm(base.xc_proj[s0:s1], base.w_valid_t).float()
                sc_b = base.row_scale_base[s0:s1]
                lo_b = base.lo_raw_base[s0:s1]
                pi_3d = None if base.is_single_fock_p4 else base.row_pi[s0:s1].unsqueeze(0)
                for g0 in range(0, n_pts, g_batch_sz):
                    g1 = min(n_pts, g0 + g_batch_sz)
                    g_k = g1 - g0
                    s_g = b_all[g0:g1].view(g_k, 1, 1) * sc_b.view(1, -1, 1)
                    lo_g = d_all[g0:g1].view(g_k, 1, 1) + lo_b.view(1, -1, 1)
                    det_g = base.detune_max * (lo_g * torch.rsqrt(1.0 + lo_g.square()))
                    u = 1.0 + 0.125 * (s_g * r_val.unsqueeze(0) - det_g)
                    up = 0.5 * (u + torch.sqrt(u.square() + base.ramp_eps))
                    _, nll_raw = homodyne_rescaled_intens_and_nll(
                        up, base.w_pos_valid, yc_safe.unsqueeze(0).expand(g_k, -1), base.born_floor, fock_pi=pi_3d
                    )
                    nll_g = nll_raw * valid.view(1, -1)
                    nll_totals[g0:g1] += nll_g.sum(dim=-1).to(torch.float64)
                tot_cnt += cnt_c

    ce_vals = (nll_totals / float(max(1, tot_cnt))).cpu().tolist()
    score_map = {grid[i]: float(ce_vals[i]) for i in range(n_pts)}
    best_idx = min(range(n_pts), key=lambda idx: ce_vals[idx])
    return grid[best_idx], float(ce_vals[best_idx]), score_map


@torch.no_grad()
def calibrate_scalars_disjoint_dev(
    model: nn.Module, val_path: Path | str | np.ndarray | Tensor, cal_cfg: ScalarCalConfig, carry_cfg: CarryEvalConfig
) -> dict[str, Any]:
    """Calibrate `(beta_mult, lo_bias_delta)` strictly outside Official Shard-0 (`>= 10_485_761`)."""
    if int(cal_cfg.dev_start_idx) < int(cal_cfg.official_test_end_idx):
        raise ValueError(f"Disjoint dev split violation: dev_start_idx={cal_cfg.dev_start_idx} < {cal_cfg.official_test_end_idx}.")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()

    t0 = time.perf_counter()
    batches, dev_start, dev_end = _extract_dev_features_and_targets(model, val_path, cal_cfg, carry_cfg)
    coarse_grid = [(float(b), float(d)) for b in cal_cfg.beta_mult_grid for d in cal_cfg.lo_bias_delta_grid]
    if (1.0, 0.0) not in coarse_grid:
        coarse_grid.append((1.0, 0.0))

    readout = getattr(model, "readout")
    (b_c, d_c), _, coarse_scores = _sweep_hoisted_grid_on_batches(readout, batches, coarse_grid, carry_cfg.eval_vocab_chunk_size)
    dev_base_ce = float(coarse_scores[(1.0, 0.0)])
    (b_f, d_f), fine_ce, _ = _sweep_hoisted_grid_on_batches(readout, batches, _build_refined_grid(b_c, d_c, cal_cfg), carry_cfg.eval_vocab_chunk_size)

    best_b, best_d, best_ce = (b_f, d_f, fine_ce) if fine_ce <= coarse_scores[(b_c, d_c)] else (b_c, d_c, coarse_scores[(b_c, d_c)])
    if dev_base_ce < best_ce:
        best_b, best_d, best_ce = 1.0, 0.0, dev_base_ce

    cal_wall_s = max(1.0e-6, time.perf_counter() - t0)
    del batches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if was_training:
        model.train()
    return {
        "best_beta_mult": round(float(best_b), 6),
        "best_lo_bias_delta": round(float(best_d), 6),
        "dev_baseline_ce": round(dev_base_ce, 6),
        "dev_calibrated_ce": round(best_ce, 6),
        "dev_gain_nats": round(best_ce - dev_base_ce, 6),
        "dev_start_idx": int(dev_start),
        "dev_end_idx": int(dev_end),
        "dev_tokens": int(dev_end - dev_start),
        "cal_wall_s": round(cal_wall_s, 3),
    }


@torch.no_grad()
def ablate_global_kv_carry_on_dev(
    model: nn.Module, val_path: Path | str | np.ndarray | Tensor, cal_cfg: ScalarCalConfig, carry_cfg: CarryEvalConfig, candidates: tuple[int, ...] = DEFAULT_GLOBAL_CARRY_ABLATION
) -> dict[str, Any]:
    """Ablate `global_kv_carry` on the disjoint dev split to pick best bounded horizon."""
    if int(cal_cfg.dev_start_idx) < int(cal_cfg.official_test_end_idx):
        raise ValueError("Disjoint dev split violation in ablate_global_kv_carry_on_dev.")
    readout = getattr(model, "readout")
    rows: list[dict[str, Any]] = []
    for g_len in candidates:
        cand_cfg = replace(carry_cfg, global_kv_carry=int(g_len), use_carry=True)
        t0 = time.perf_counter()
        batches, _, _ = _extract_dev_features_and_targets(model, val_path, cal_cfg, cand_cfg)
        _, ce_val, _ = _sweep_hoisted_grid_on_batches(readout, batches, [(1.0, 0.0)], cand_cfg.eval_vocab_chunk_size)
        rows.append({"global_kv_carry": int(g_len), "dev_ce": round(ce_val, 6), "wall_s": round(time.perf_counter() - t0, 3)})
    best = min(rows, key=lambda r: float(r["dev_ce"]))
    return {"best_global_kv_carry": int(best["global_kv_carry"]), "ablation": rows}


def _format_eval_metrics(nll_sum: float, hit_sum: float, tok_cnt: int, wall_s: float) -> dict[str, Any]:
    val_ce = nll_sum / float(max(1, tok_cnt))
    return {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(DEFAULT_PPL_CLAMP_MAX, val_ce)), 4),
        "top1_acc": round(100.0 * hit_sum / float(max(1, tok_cnt)), 4),
        "eval_tokens": int(tok_cnt),
        "eval_wall_s": round(wall_s, 3),
        "eval_tok_per_s": round(float(tok_cnt) / max(1.0e-6, wall_s), 1),
    }


def _eval_chunk_into_accumulators(
    model: nn.Module, x_b: Tensor, y_b: Tensor, state: CarryEvalState, carry_cfg: CarryEvalConfig, shift_tuples: tuple[tuple[float, float], ...], acc: list[Any]
) -> None:
    h_read = forward_trunk_with_carry(model, x_b, state, carry_cfg) if carry_cfg.use_carry else _extract_features_no_carry(model, x_b)
    res_list = eval_readout_multi_shifts(getattr(model, "readout"), h_read, y_b, shift_tuples, eval_vocab_chunk_size=carry_cfg.eval_vocab_chunk_size)
    nll_tot, hit_tot = acc[0], acc[1]
    for idx_s, (nll_c, ok_c, _) in enumerate(res_list):
        nll_tot[idx_s] += nll_c
        hit_tot[idx_s] += ok_c
    acc[2] += res_list[0][2]


def _run_stream_group(
    model: nn.Module, opened: np.ndarray | Tensor, eval_cfg: Shard0EvalRunSpec, carry_cfg: CarryEvalConfig, shift_items: list[tuple[str, tuple[float, float]]]
) -> dict[str, dict[str, Any]]:
    dev = _infer_model_device(model)
    v_eff = _infer_valid_vocab_size(model)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    if n_avail <= 0 or int(eval_cfg.max_tokens) <= 0:
        return {name: _format_eval_metrics(0.0, 0.0, 0, 1.0e-6) for name, _ in shift_items}
    t_len = min(max(1, int(carry_cfg.seq_len)), n_avail)
    b_streams = max(1, int(carry_cfg.batch_size))
    n_target = min(int(eval_cfg.max_tokens), (n_avail // t_len) * t_len)
    if n_target < t_len:
        n_target = min(n_avail, int(eval_cfg.max_tokens))

    shift_tuples = tuple(sh for _, sh in shift_items)
    acc: list[Any] = [[0.0] * len(shift_items), [0.0] * len(shift_items), 0]
    n_chunks_per_stream = n_target // (b_streams * t_len)
    covered = n_chunks_per_stream * b_streams * t_len
    state = CarryEvalState()
    t0 = time.perf_counter()

    with torch.inference_mode(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for c_idx in range(n_chunks_per_stream):
            seqs = [_load_source_slice(opened, (s_i * n_chunks_per_stream + c_idx) * t_len, (s_i * n_chunks_per_stream + c_idx) * t_len + t_len + 1, v_eff, dev) for s_i in range(b_streams)]
            _eval_chunk_into_accumulators(model, torch.stack([s[:-1] for s in seqs], dim=0).contiguous(), torch.stack([s[1:] for s in seqs], dim=0).contiguous(), state, carry_cfg, shift_tuples, acc)
        if covered < n_target:
            rem_state = CarryEvalState()
            for pos0 in range(covered, n_target, t_len):
                span = min(t_len, n_target - pos0)
                seq = _load_source_slice(opened, pos0, pos0 + span + 1, v_eff, dev)
                _eval_chunk_into_accumulators(model, seq[:-1].unsqueeze(0).contiguous(), seq[1:].unsqueeze(0).contiguous(), rem_state, carry_cfg, shift_tuples, acc)

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    return {name: _format_eval_metrics(acc[0][i], acc[1][i], acc[2], wall_s) for i, (name, _) in enumerate(shift_items)}


@torch.no_grad()
def evaluate_shard0_with_carry(
    model: nn.Module, val_path: Path | str | np.ndarray | Tensor, eval_cfg: Shard0EvalRunSpec, carry_cfg: CarryEvalConfig, shift_map: dict[str, tuple[float, float]]
) -> dict[str, dict[str, Any]]:
    """Evaluate requested `shift_map` modes on Official Shard-0 using a single shared trunk pass."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()
    out = _run_stream_group(model, _open_token_source(val_path), eval_cfg, carry_cfg, list(shift_map.items()))
    if was_training:
        model.train()
    return out


@torch.no_grad()
def evaluate_rep64k_with_carry(
    model: nn.Module, carry_cfg: CarryEvalConfig, shift_map: dict[str, tuple[float, float]], eval_pack: tuple[Tensor, Tensor] | None = None
) -> dict[str, dict[str, Any]]:
    """Evaluate `Rep64K` (`32 x 2048` blocks) carrying state inside each `2048`-token block."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    dev, v_eff = _infer_model_device(model), _infer_valid_vocab_size(model)
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()
    x_all, y_all = load_representative_shard0_64k_eval_pack(seq_len=SHARD0_OFFICIAL_BLOCK_LEN_2048) if eval_pack is None else eval_pack

    t_chunk, b_step = min(int(carry_cfg.seq_len), int(x_all.size(1))), max(1, int(carry_cfg.batch_size))
    shift_items = list(shift_map.items())
    shift_tuples = tuple(sh for _, sh in shift_items)
    acc: list[Any] = [[0.0] * len(shift_items), [0.0] * len(shift_items), 0]
    t0 = time.perf_counter()

    with torch.inference_mode(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for b0 in range(0, x_all.size(0), b_step):
            b1 = min(x_all.size(0), b0 + b_step)
            xb_full = x_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            yb_full = y_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            state = CarryEvalState()
            for t0_i in range(0, xb_full.size(1), t_chunk):
                t1_i = min(xb_full.size(1), t0_i + t_chunk)
                _eval_chunk_into_accumulators(model, xb_full[:, t0_i:t1_i], yb_full[:, t0_i:t1_i], state, carry_cfg, shift_tuples, acc)

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    if was_training:
        model.train()
    return {name: _format_eval_metrics(acc[0][i], acc[1][i], acc[2], wall_s) for i, (name, _) in enumerate(shift_items)}


def _execute_p4_suite(model: nn.Module, arch: str, meta: dict[str, Any], cli_cfg: P4EvalCLIConfig) -> dict[str, Any]:
    req_modes = set(cli_cfg.modes)
    need_cal = ("cal_only" in req_modes) or ("carry_plus_cal" in req_modes)
    need_carry = ("carry_only" in req_modes) or ("carry_plus_cal" in req_modes)
    need_base = ("baseline" in req_modes) or ("cal_only" in req_modes)

    eff_carry_cfg = cli_cfg.carry_cfg
    ablation_info: dict[str, Any] | None = None
    if cli_cfg.ablate_global_carry and need_carry:
        ablation_info = ablate_global_kv_carry_on_dev(model, cli_cfg.val_path, cli_cfg.cal_cfg, eff_carry_cfg)
        eff_carry_cfg = replace(eff_carry_cfg, global_kv_carry=int(ablation_info["best_global_kv_carry"]), use_carry=True)

    cal_info: dict[str, Any] | None = None
    cal_shift = (1.0, 0.0)
    if need_cal:
        cal_info = calibrate_scalars_disjoint_dev(model, cli_cfg.val_path, cli_cfg.cal_cfg, replace(eff_carry_cfg, use_carry=need_carry))
        cal_shift = (float(cal_info["best_beta_mult"]), float(cal_info["best_lo_bias_delta"]))

    official_results: dict[str, dict[str, Any]] = {}
    rep64k_results: dict[str, dict[str, Any]] = {}

    if need_base:
        base_shifts = {k: ((1.0, 0.0) if k == "baseline" else cal_shift) for k in ("baseline", "cal_only") if k in req_modes}
        non_carry_cfg = replace(eff_carry_cfg, use_carry=False)
        if cli_cfg.run_spec.max_tokens > 0:
            official_results.update(evaluate_shard0_with_carry(model, cli_cfg.val_path, cli_cfg.run_spec, non_carry_cfg, base_shifts))
        if cli_cfg.run_spec.evaluate_rep64k:
            rep64k_results.update(evaluate_rep64k_with_carry(model, non_carry_cfg, base_shifts))

    if need_carry:
        carry_shifts = {k: ((1.0, 0.0) if k == "carry_only" else cal_shift) for k in ("carry_only", "carry_plus_cal") if k in req_modes}
        if cli_cfg.run_spec.max_tokens > 0:
            official_results.update(evaluate_shard0_with_carry(model, cli_cfg.val_path, cli_cfg.run_spec, eff_carry_cfg, carry_shifts))
        if cli_cfg.run_spec.evaluate_rep64k:
            rep64k_results.update(evaluate_rep64k_with_carry(model, eff_carry_cfg, carry_shifts))

    base_ce = official_results.get("baseline", {}).get("val_ce")
    base_wall = official_results.get("baseline", {}).get("eval_wall_s")
    deltas = {k: round(float(r["val_ce"]) - float(base_ce), 6) for k, r in official_results.items()} if base_ce is not None else {}
    cal_overhead_pct = round(100.0 * float(cal_info["cal_wall_s"]) / float(base_wall), 3) if (cal_info and base_wall and float(base_wall) > 0.0) else None

    return {
        "checkpoint": str(cli_cfg.checkpoint),
        "arch": arch,
        "disable_triton": bool(meta.get("disable_triton", False)),
        "carry_config": asdict(eff_carry_cfg),
        "calibration": cal_info,
        "cal_overhead_pct_of_baseline": cal_overhead_pct,
        "global_kv_carry_ablation": ablation_info,
        "official_10m": official_results,
        "deltas_vs_baseline": deltas,
        "rep64k": rep64k_results,
    }


def run_p4_evaluation(cli_cfg: P4EvalCLIConfig) -> dict[str, Any]:
    """Run full `P4` suite under `_TrainingShardReadSpy` verifying zero training peeks & zero backward."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch, meta = load_wave101_or_wave102_checkpoint(cli_cfg.checkpoint, dev, no_triton=cli_cfg.carry_cfg.no_triton)
    if cli_cfg.run_spec.verify_zero_peek:
        spy = _TrainingShardReadSpy()
        with spy:
            report = _execute_p4_suite(model, arch, meta, cli_cfg)
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
        report["training_shard_read_violations"] = spy.violations
    else:
        report = _execute_p4_suite(model, arch, meta, cli_cfg)

    report["zero_backward_verified"] = all(p.grad is None for p in model.parameters())
    if cli_cfg.json_out is not None:
        cli_cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cli_cfg.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_cli_args(argv: list[str] | None = None) -> P4EvalCLIConfig:
    """Parse CLI arguments into a frozen `P4EvalCLIConfig`."""
    p = argparse.ArgumentParser(description="Wave 102 P4 Zero-Backward TTT Eval (Causal Carry + Disjoint Cal)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    p.add_argument("--modes", type=str, default=",".join(DEFAULT_MODES))
    p.add_argument("--max-tokens", type=int, default=DEFAULT_OFFICIAL_TEST_TOKENS)
    p.add_argument("--seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    p.add_argument("--eval-vocab-chunk", type=int, default=DEFAULT_EVAL_VOCAB_CHUNK)
    p.add_argument("--local-kv-carry", type=int, default=DEFAULT_LOCAL_KV_CARRY)
    p.add_argument("--global-kv-carry", type=int, default=DEFAULT_GLOBAL_KV_CARRY)
    p.add_argument("--dev-start-idx", type=int, default=DEFAULT_DEV_START_TOKEN)
    p.add_argument("--dev-tokens", type=int, default=DEFAULT_DEV_CALIBRATION_TOKENS)
    p.add_argument("--ablate-global-carry", action="store_true")
    p.add_argument("--rep64k", action="store_true")
    p.add_argument("--rep64k-only", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    args = p.parse_args(argv)

    modes = tuple(m.strip() for m in str(args.modes).split(",") if m.strip())
    if not modes or any(m not in ALL_VALID_MODES for m in modes):
        raise ValueError(f"Invalid --modes {modes}; expected subset of {sorted(ALL_VALID_MODES)}")

    rep64k_only = bool(args.rep64k_only)
    eff_max_tokens = 0 if rep64k_only else int(args.max_tokens)
    eff_rep64k = bool(args.rep64k or rep64k_only)
    return P4EvalCLIConfig(
        checkpoint=Path(args.checkpoint),
        val_path=Path(args.val_path),
        modes=modes,
        carry_cfg=CarryEvalConfig(
            seq_len=int(args.seq_len), batch_size=int(args.batch_size),
            eval_vocab_chunk_size=int(args.eval_vocab_chunk), local_kv_carry=int(args.local_kv_carry),
            global_kv_carry=int(args.global_kv_carry), no_triton=bool(args.no_triton),
        ),
        cal_cfg=ScalarCalConfig(dev_start_idx=int(args.dev_start_idx), dev_tokens=int(args.dev_tokens)),
        run_spec=Shard0EvalRunSpec(max_tokens=eff_max_tokens, evaluate_rep64k=eff_rep64k, verify_zero_peek=True),
        ablate_global_carry=bool(args.ablate_global_carry),
        json_out=Path(args.json_out) if args.json_out is not None else None,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `P4` zero-backward Shard-0 test-time evaluation."""
    report = run_p4_evaluation(parse_cli_args(argv))
    keys = ("checkpoint", "calibration", "cal_overhead_pct_of_baseline", "official_10m", "deltas_vs_baseline", "rep64k", "zero_backward_verified")
    print(json.dumps({k: report[k] for k in keys}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
