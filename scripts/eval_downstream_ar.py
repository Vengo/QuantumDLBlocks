#!/usr/bin/env python3
"""Zero-Backward 6-Metric Downstream AR Evaluation Suite & Iso-FLOP Classical Anchor (`P7`).

When to Use This Building Block:
- Use `scripts/eval_downstream_ar.py` to benchmark `Wave101ColabQuantumGPT`, `Wave102TorchTPUWave101Model`,
  future `Wave102` looped/factored models, `Wave96`/`FatQuantum`, and Iso-FLOP `CompiledLeaderboardClassicalGPT`
  anchors (`op-purity exempt`) across six zero-backward downstream AR capabilities:
  1. `LAMBADA` (last-word NLL, perplexity, teacher-forced exact-match accuracy)
  2. `HellaSwag` (4-way `acc` and length-normalized `acc_norm`)
  3. `PIQA` (2-way `acc` and `acc_norm`)
  4. `ARC-Easy` (4-way `acc` and `acc_norm`)
  5. `50,257`-vocab `Fuzzy Induction` (`<BOS>` isolation) & `MQAR` (`K in {8, 16, 32}`)
  6. `FineWeb` `Rare-Repetition` (`<BOS>`-scoped first-vs-repeat NLL) + 10-decile `Zipf` NLL

Why It Was Built & Provenance (`EXPERIMENT_PLAN_122.md` / `Wave 102` / `Milestone M3` / `Rule 6`):
- `Wave101ColabQuantumGPT` lacks `per_token_nll_detached` / `compute_valid_logits`, and `Triton 3.8.0`
  fails on SM120 (`RTX 5060 Ti`). This Rule-6 harness enforces SM120 Triton safety, zero training-shard
  peeks (`_TrainingShardReadSpy`), zero backward passes, and `<= 3%` Iso-FLOP classical anchor matching.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, get_args, get_type_hints

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qdlblocks.benchmarks.architecture_mechanistic_probes import (
    FINEWEB_BOS_TOKEN_ID,
    generate_fuzzy_induction_batch,
    generate_mqar_batch,
)
from qdlblocks.benchmarks.kronecker_diagnostic_utils import compute_fineweb_10_frequency_deciles
from qdlblocks.benchmarks.qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    _infer_model_device,
    _load_source_slice,
    _open_token_source,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.benchmarks.wave96_repetition_diagnostic import (
    WAVE96_RARE_BPE_ID_MIN,
    _gpt2_bytes_to_unicode,
    build_gpt2_entity_acronym_table,
)
from qdlblocks.benchmarks.zero_ppmi_byte_pair_cholesky_lab import build_zero_data_bpe_rank_zipf_prior
from qdlblocks.layers.fat_quantum_blocks import FAT_QUANTUM_NORM_EPS
from qdlblocks.layers.wave98_multi_fock_readout import (
    WAVE98_HOMODYNE_FLOOR,
    WAVE98_HOMODYNE_RAMP_EPS,
    WAVE98_LO_DETUNE_MAX,
    WAVE98_POVM_WEIGHT_FLOOR,
    _algebraic_positive_weights,
)
from qdlblocks.layers.wave102_unbounded_factored_readout import homodyne_rescaled_intens_and_nll
from qdlblocks.models.compiled_leaderboard_classical_gpt import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import FatQuantumConfig, FatQuantumSpeedrunGPT
from qdlblocks.models.wave96_quantum_speedrun_gpt import Wave96QuantumConfig, Wave96QuantumSpeedrunGPT
from qdlblocks.models.wave100_wide_quantum_gpt import Wave100WideQuantumConfig, Wave100WideQuantumGPT
from qdlblocks.models.wave101_colab_quantum_gpt import Wave101ColabQuantumConfig, Wave101ColabQuantumGPT
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    _portable_prepare_readout_inputs,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md & P7 Blueprint
# ==============================================================================
DEFAULT_VALID_VOCAB_SIZE: int = 50_257
DEFAULT_PADDED_VOCAB_SIZE: int = 50_304
DEFAULT_BOS_TOKEN_ID: int = 50_256
DEFAULT_EVAL_SEQ_LEN: int = 1024
DEFAULT_EVAL_BATCH_SIZE: int = 8
DEFAULT_EVAL_VOCAB_CHUNK: int = 2048
DEFAULT_DOWNSTREAM_MAX_EXAMPLES: int = 500
DEFAULT_MQAR_SEQ_LEN: int = 1024
DEFAULT_MQAR_PAIR_COUNTS: tuple[int, ...] = (8, 16, 32)
DEFAULT_INDUCTION_SEQ_LENS: tuple[int, ...] = (128, 256, 1024)
DEFAULT_INDUCTION_EVAL_BATCHES: int = 8
DEFAULT_ZIPF_REF_START: int = 10_485_760
DEFAULT_ZIPF_REF_TOKENS: int = 4_000_000
DEFAULT_NUM_ZIPF_DECILES: int = 10
DEFAULT_ISOFLOP_TOL_PCT: float = 3.0
WAVE101_REF_GFLOPS_PER_TOK: float = 3.4605
WAVE102_FACTORED_REF_GFLOPS_PER_TOK: float = 2.9980
DEFAULT_SM120_MAJOR: int = 12
DEFAULT_PPL_CLAMP_MAX: float = 20.0
DEFAULT_RARE_TOKENS_BUDGET: int = 524_288
CLASSICAL_OP_PURITY_EXEMPT_REASON: str = (
    "Classical control anchor (CompiledLeaderboardClassicalGPT uses softmax, tanh softcap, ReLU^2, sigmoid gates)"
)
GPT2_BPE_SPLIT_RE: re.Pattern[str] = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


@dataclass(frozen=True)
class DownstreamEvalConfig:
    """Configuration for text downstream task evaluation (`<= 8` fields, Rule 2)."""

    max_examples: int = DEFAULT_DOWNSTREAM_MAX_EXAMPLES
    seq_len: int = DEFAULT_EVAL_SEQ_LEN
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE
    eval_vocab_chunk: int = DEFAULT_EVAL_VOCAB_CHUNK
    dataset_dir: Path | None = None
    allow_download: bool = False
    offline_fallback: bool = True
    seed: int = 1337


@dataclass(frozen=True)
class TokenBatchEvalSpec:
    """Configuration for synthetic induction/MQAR and FineWeb rare-repetition/Zipf (`<= 8` fields)."""

    val_path: Path = DEFAULT_FINEWEB_VAL_PATH
    max_rare_tokens: int = DEFAULT_RARE_TOKENS_BUDGET
    zipf_source: str = "shard0_disjoint"
    mqar_seq_len: int = DEFAULT_MQAR_SEQ_LEN
    mqar_pairs: tuple[int, ...] = DEFAULT_MQAR_PAIR_COUNTS
    induction_seq_lens: tuple[int, ...] = DEFAULT_INDUCTION_SEQ_LENS
    eval_batches: int = DEFAULT_INDUCTION_EVAL_BATCHES
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID


@dataclass(frozen=True)
class IsoFlopAnchorSpec:
    """Specification for Iso-FLOP `CompiledLeaderboardClassicalGPT` matching (`<= 8` fields)."""

    target_gflops_per_tok: float = WAVE101_REF_GFLOPS_PER_TOK
    seq_len: int = DEFAULT_EVAL_SEQ_LEN
    vocab_size: int = DEFAULT_PADDED_VOCAB_SIZE
    num_value_embeddings: int = 3
    prefer_even_layers: bool = True
    max_delta_pct: float = DEFAULT_ISOFLOP_TOL_PCT


@dataclass(frozen=True)
class P7EvalCLIConfig:
    """Top-level CLI configuration for `eval_downstream_ar.py` (`<= 8` fields)."""

    checkpoint: Path | None = None
    classical_isoflop: str = "none"
    classical_checkpoint: Path | None = None
    classical_ve_banks: int = 3
    downstream_cfg: DownstreamEvalConfig = field(default_factory=DownstreamEvalConfig)
    token_spec: TokenBatchEvalSpec = field(default_factory=TokenBatchEvalSpec)
    runtime_flags: tuple[bool, bool, bool] = (False, False, False)
    json_out: Path | None = None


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
            return min(DEFAULT_VALID_VOCAB_SIZE, int(cfg.vocab_size))
    ro = getattr(model, "readout", None)
    if ro is not None:
        if hasattr(ro, "valid_vocab_size") and int(ro.valid_vocab_size) > 0:
            return int(ro.valid_vocab_size)
        r_cfg = getattr(ro, "cfg", None)
        for k in ("valid_vocab_size", "vocab_size"):
            if r_cfg is not None and hasattr(r_cfg, k) and int(getattr(r_cfg, k)) > 0:
                return min(DEFAULT_VALID_VOCAB_SIZE, int(getattr(r_cfg, k)))
        if hasattr(ro, "vocab_size") and int(getattr(ro, "vocab_size")) > 0:
            return min(DEFAULT_VALID_VOCAB_SIZE, int(getattr(ro, "vocab_size")))
    for attr in ("wte", "lm_head"):
        mod = getattr(model, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            return min(DEFAULT_VALID_VOCAB_SIZE, int(mod.weight.shape[0]))
    return DEFAULT_VALID_VOCAB_SIZE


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
    if "use_flex_doc_swc" in valid_names:
        filtered["use_flex_doc_swc"] = False
    return cfg_cls(**filtered)


def _apply_block_triton_flag_(model: nn.Module, disable_triton: bool) -> None:
    if not disable_triton:
        return
    trunk = getattr(model, "inner", model)
    for attr in ("blocks", "prelude_blocks", "core_blocks", "coda_blocks"):
        for blk in getattr(trunk, attr, ()):
            if hasattr(blk, "use_triton_attn"):
                blk.use_triton_attn = False


def load_ar_eval_model(
    ckpt_path: Path | str, device: torch.device, klass_cfg: CompiledLeaderboardClassicalConfig | None = None, no_triton: bool = False
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Polymorphically load Quantum (`Wave96..102`) or Classical anchor models onto `device`."""
    disable_triton = should_disable_triton(device, no_triton=no_triton)
    if klass_cfg is not None and not str(ckpt_path):
        eff_cfg = _filter_dataclass_cfg(CompiledLeaderboardClassicalConfig, asdict(klass_cfg), device, True)
        model: nn.Module = CompiledLeaderboardClassicalGPT(eff_cfg).to(device).eval()
        return model, "classical_leaderboard", {
            "op_purity_exempt": True,
            "op_purity_exempt_reason": CLASSICAL_OP_PURITY_EXEMPT_REASON,
            "disable_triton": disable_triton,
        }

    path = Path(ckpt_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(payload.get("cfg", {}))
    sd = payload["model"] if ("model" in payload and payload["model"] is not None) else payload.get("state_dict")
    if sd is None:
        raise KeyError(f"Checkpoint {path} missing 'model'/'state_dict'")

    has_inner = any(k.startswith("inner.") for k in sd)
    op_exempt = False
    if "logit_softcap" in cfg_dict:
        arch, model, op_exempt = "classical_leaderboard", CompiledLeaderboardClassicalGPT(_filter_dataclass_cfg(CompiledLeaderboardClassicalConfig, cfg_dict, device, True)), True
    elif "topology_mode" in cfg_dict or "readout_cfg" in cfg_dict:
        w102_mod = importlib.import_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt")
        arch = "wave102_looped"
        mdl_cls = getattr(w102_mod, "Wave102LoopedQuantumGPT", getattr(w102_mod, "Wave102XLAAndLoopedQuantumGPT", None))
        model = mdl_cls(_filter_dataclass_cfg(getattr(w102_mod, "Wave102ModelConfig"), cfg_dict, device, disable_triton))
    elif "checkpoint_readout" in cfg_dict or ("attn_q_chunk_size" in cfg_dict and not has_inner):
        arch, model = "wave102_torchtpu_w101", Wave102TorchTPUWave101Model(_filter_dataclass_cfg(Wave102TorchTPUConfig, cfg_dict, device, disable_triton))
    elif has_inner or "beta_span" in cfg_dict:
        arch, model = "wave101", Wave101ColabQuantumGPT(_filter_dataclass_cfg(Wave101ColabQuantumConfig, cfg_dict, device, disable_triton))
    elif "bipartite_dim" in cfg_dict or "use_compact_wy" in cfg_dict:
        arch, model = "wave96", Wave96QuantumSpeedrunGPT(_filter_dataclass_cfg(Wave96QuantumConfig, cfg_dict, device, disable_triton))
    elif "bipartite_mat_dim" in cfg_dict and "num_ve_banks" in cfg_dict:
        arch, model = "wave100", Wave100WideQuantumGPT(_filter_dataclass_cfg(Wave100WideQuantumConfig, cfg_dict, device, disable_triton))
    elif "entangler_registers" in cfg_dict or "readout_softcap" in cfg_dict:
        arch, model = "wave95", FatQuantumSpeedrunGPT(_filter_dataclass_cfg(FatQuantumConfig, cfg_dict, device, disable_triton))
    else:
        raise ValueError(f"Unrecognized checkpoint keys in {path}: {sorted(cfg_dict.keys())}")

    model.load_state_dict(sd, strict=True)
    _apply_block_triton_flag_(model, disable_triton)
    model.to(device).eval()
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()
    meta: dict[str, Any] = {"op_purity_exempt": op_exempt, "disable_triton": disable_triton}
    if op_exempt:
        meta["op_purity_exempt_reason"] = CLASSICAL_OP_PURITY_EXEMPT_REASON
    return model, arch, meta


def _eval_homodyne_prep_chunked(ro: Any, prep: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], y_b: Tensor, v_eff: int, c_sz: int) -> tuple[Tensor, Tensor]:
    xc_norm, w_eff, w_pos, row_scale, row_detune, row_pi = prep
    x_flat = xc_norm.reshape(-1, ro.real_dim)
    s_flat, d_flat, pi_flat = row_scale.reshape(-1), row_detune.reshape(-1), row_pi.reshape(-1, 3)
    y_flat = y_b.reshape(-1).long()
    n_tok = x_flat.size(0)
    w_t, step_sz = w_eff.t(), max(1, min(c_sz, n_tok))
    nll_out = torch.zeros((n_tok,), device=y_b.device, dtype=torch.float32)
    hit_out = torch.zeros((n_tok,), device=y_b.device, dtype=torch.bool)
    for s0 in range(0, n_tok, step_sz):
        s1 = min(n_tok, s0 + step_sz)
        yc = y_flat[s0:s1]
        valid = (yc >= 0) & (yc < v_eff)
        yc_safe = torch.where(valid, yc, yc.new_zeros(()))
        intens = ro._chunk_intensities(x_flat[s0:s1], w_t, w_pos, s_flat[s0:s1], d_flat[s0:s1], pi_flat[s0:s1])
        z_t = intens.sum(dim=-1, keepdim=True)
        nll_c = torch.where(valid, (torch.log(z_t) - torch.log(intens.gather(1, yc_safe.unsqueeze(1)))).squeeze(1), z_t.new_zeros(()).squeeze(-1))
        nll_out[s0:s1] = nll_c.float()
        hit_out[s0:s1] = (intens[:, :v_eff].argmax(dim=-1) == yc_safe) & valid
    return nll_out.view(y_b.shape), hit_out.view(y_b.shape)


def _resolve_work_dtype(ref_tensor: Tensor, device: torch.device) -> torch.dtype:
    if ref_tensor.dtype in (torch.float64, torch.bfloat16):
        return ref_tensor.dtype
    try:
        if torch.is_autocast_enabled(device.type) and torch.get_autocast_dtype(device.type) == torch.bfloat16:
            return torch.bfloat16
    except RuntimeError:
        pass
    return ref_tensor.dtype


def _extract_wave102_factored_nll_top1(ro: Any, h_3d: Tensor, y_b: Tensor, v_eff: int, eval_vocab_chunk: int) -> tuple[Tensor, Tensor]:
    acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
    work_dt = _resolve_work_dtype(h_3d, h_3d.device)
    eps = float(getattr(getattr(ro, "cfg", None), "eps", FAT_QUANTUM_NORM_EPS))
    h_f = h_3d.to(acc_dt)
    xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + eps)).to(dtype=work_dt)
    u_out = getattr(ro, "u_out", None)
    if u_out is not None:
        u_w = u_out if u_out.dtype == work_dt else u_out.to(dtype=work_dt)
        xc_sub = F.linear(xc_norm, u_w.t())
    else:
        xc_sub = xc_norm
    if hasattr(ro, "normalized_vocab_weights"):
        w_t = ro.normalized_vocab_weights(work_dt=work_dt)[:v_eff].t().contiguous()
    else:
        w_raw = (ro.w_sub if hasattr(ro, "w_sub") else ro.w_vocab)[:v_eff].to(acc_dt)
        w_t = (w_raw * torch.rsqrt(w_raw.square().sum(dim=-1, keepdim=True) + eps)).to(dtype=work_dt).t().contiguous()
    w_pos = _algebraic_positive_weights(ro.povm_theta[:v_eff].to(acc_dt), WAVE98_POVM_WEIGHT_FLOOR).float()
    beta_eff = ro.compute_beta_eff().to(acc_dt)
    xc_v = xc_norm if xc_norm.dtype == ro.vac_proj.weight.dtype else xc_norm.to(ro.vac_proj.weight.dtype)
    s_flat = (beta_eff * torch.rsqrt(1.0 + ro.vac_proj(xc_v).to(acc_dt).square().sum(dim=-1))).reshape(-1).float()
    xc_lo = xc_norm if xc_norm.dtype == ro.lo_proj.weight.dtype else xc_norm.to(ro.lo_proj.weight.dtype)
    lo_raw = ro.lo_proj(xc_lo).to(acc_dt).squeeze(-1) + ro.lo_bias.to(acc_dt)
    d_flat = (WAVE98_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))).reshape(-1).float()
    ramp_eps = float(getattr(ro, "ramp_eps", WAVE98_HOMODYNE_RAMP_EPS))
    born_floor = float(getattr(ro, "born_floor", WAVE98_HOMODYNE_FLOOR))

    x_flat, y_flat = xc_sub.reshape(-1, xc_sub.size(-1)), y_b.reshape(-1).long()
    n_tok = x_flat.size(0)
    c_sz = max(1, min(int(eval_vocab_chunk), n_tok))
    nll_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.float32)
    hit_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.bool)
    for s0 in range(0, n_tok, c_sz):
        s1 = min(n_tok, s0 + c_sz)
        yc = y_flat[s0:s1]
        valid = (yc >= 0) & (yc < v_eff)
        yc_safe = torch.where(valid, yc, yc.new_zeros(()))
        u = 1.0 + 0.125 * (s_flat[s0:s1].unsqueeze(1) * torch.mm(x_flat[s0:s1], w_t).float() - d_flat[s0:s1].unsqueeze(1))
        up = 0.5 * (u + torch.sqrt(u.square() + ramp_eps))
        intens, nll_raw = homodyne_rescaled_intens_and_nll(up, w_pos, yc_safe, born_floor)
        nll_out[s0:s1] = torch.where(valid, nll_raw, nll_raw.new_zeros(())).float()
        hit_out[s0:s1] = (intens.argmax(dim=-1) == yc_safe) & valid
    return nll_out.view(y_b.shape), hit_out.view(y_b.shape)


@torch.no_grad()
def compute_batch_per_token_nll_and_top1(
    model: nn.Module, x_b: Tensor, y_b: Tensor, eval_vocab_chunk: int = DEFAULT_EVAL_VOCAB_CHUNK
) -> tuple[Tensor, Tensor]:
    """Unified zero-backward `(nll_bt, hit_bt)` extractor across Quantum & Classical models."""
    dev, v_eff = _infer_model_device(model), _infer_valid_vocab_size(model)
    bsz, seq_t = y_b.shape
    c_sz = max(1, int(eval_vocab_chunk))

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        feat_fn = getattr(model, "extract_readout_features", None) or getattr(model, "forward_features", None)
        if feat_fn is not None and hasattr(model, "readout"):
            feat_out = feat_fn(x_b)
            h_3d = feat_out[0] if isinstance(feat_out, tuple) else feat_out
            ro, read_in = getattr(model, "readout"), getattr(model, "read_in", None)
            if hasattr(ro, "eval_per_token_nll_and_top1"):
                return ro.eval_per_token_nll_and_top1(h_3d, y_b, eval_vocab_chunk=c_sz)
            if hasattr(ro, "_prepare_inputs") and hasattr(ro, "_chunk_intensities"):
                return _eval_homodyne_prep_chunked(ro, ro._prepare_inputs(h_3d, use_eval_cache=True), y_b, v_eff, c_sz)
            if hasattr(ro, "w_sub") or hasattr(ro, "compute_beta_eff"):
                return _extract_wave102_factored_nll_top1(ro, h_3d, y_b, v_eff, c_sz)
            if isinstance(model, Wave102TorchTPUWave101Model) or hasattr(ro, "vac_proj"):
                xc_n, w_e, w_p, rc = _portable_prepare_readout_inputs(ro, h_3d)
                return _eval_homodyne_prep_chunked(ro, (xc_n, w_e, w_p, rc[..., 0], rc[..., 1], rc[..., 2:5]), y_b, v_eff, c_sz)
            if hasattr(ro, "compute_valid_logits"):
                h_flat, y_flat, n_tok = h_3d.reshape(-1, h_3d.size(-1)), y_b.reshape(-1).long(), h_3d.numel() // h_3d.size(-1)
                nll_c, hit_c = [], []
                for s0 in range(0, n_tok, c_sz):
                    s1 = min(n_tok, s0 + c_sz)
                    lg = ro.compute_valid_logits(h_flat[s0:s1].unsqueeze(0), read_in=read_in).squeeze(0).float()
                    yc = y_flat[s0:s1]
                    nll_c.append(F.cross_entropy(lg, yc, reduction="none", ignore_index=-100))
                    hit_c.append((lg[:, :v_eff].argmax(dim=-1) == yc) & (yc >= 0) & (yc < v_eff))
                return torch.cat(nll_c, dim=0).view(bsz, seq_t), torch.cat(hit_c, dim=0).view(bsz, seq_t)
            if hasattr(ro, "per_token_nll_detached"):
                nll_bt = ro.per_token_nll_detached(h_3d, y_b, read_in=read_in, ignore_index=-100).float()
                return nll_bt, torch.zeros_like(nll_bt, dtype=torch.bool)

        if hasattr(model, "forward_features") and hasattr(model, "compute_logits"):
            feat_out = model.forward_features(x_b)  # type: ignore[operator]
            h_3d = feat_out[0] if isinstance(feat_out, tuple) else feat_out
            h_flat, y_flat = h_3d.reshape(-1, h_3d.size(-1)), y_b.reshape(-1).long()
            n_tok = h_flat.size(0)
            nll_c, hit_c = [], []
            for s0 in range(0, n_tok, c_sz):
                s1 = min(n_tok, s0 + c_sz)
                lg = model.compute_logits(h_flat[s0:s1])[:, :v_eff].float()  # type: ignore[operator]
                yc = y_flat[s0:s1]
                nll_c.append(F.cross_entropy(lg, yc, reduction="none", ignore_index=-100))
                hit_c.append((lg.argmax(dim=-1) == yc) & (yc >= 0) & (yc < v_eff))
            return torch.cat(nll_c, dim=0).view(bsz, seq_t), torch.cat(hit_c, dim=0).view(bsz, seq_t)

        logits, _ = model(x_b, return_logits=True)
        lg_v, y_flat = logits.reshape(-1, logits.size(-1))[:, :v_eff].float(), y_b.reshape(-1).long()
        return (
            F.cross_entropy(lg_v, y_flat, reduction="none", ignore_index=-100).view(bsz, seq_t),
            ((lg_v.argmax(dim=-1) == y_flat) & (y_flat >= 0) & (y_flat < v_eff)).view(bsz, seq_t),
        )


class _PurePythonGPT2BPE:
    """Pure-Python GPT-2 byte-level BPE encoder backed by `vocab.json` + optional `merges.txt`."""

    def __init__(self, vocab_path: Path, merges_path: Path | None) -> None:
        self.encoder: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.byte_encoder = _gpt2_bytes_to_unicode()
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self.cache: dict[str, str] = {}
        if merges_path is not None and merges_path.is_file():
            lines = merges_path.read_text(encoding="utf-8").splitlines()
            merges = [tuple(ln.split()) for ln in lines[1:] if ln.strip() and not ln.startswith("#")]
            self.bpe_ranks = {(m[0], m[1]): idx for idx, m in enumerate(merges) if len(m) == 2}
            self.mode = "hf_gpt2_bpe"
        else:
            self.mode = "offline_vocab_greedy"
            self._max_tok_len = max((len(k) for k in self.encoder), default=1)

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        if not self.bpe_ranks:
            pieces, pos, n = [], 0, len(token)
            while pos < n:
                end = min(n, pos + self._max_tok_len)
                matched = token[pos]
                while end > pos:
                    if token[pos:end] in self.encoder:
                        matched = token[pos:end]
                        break
                    end -= 1
                pieces.append(matched)
                pos += len(matched)
            self.cache[token] = " ".join(pieces)
            return self.cache[token]

        word = tuple(token)
        if len(word) <= 1:
            return token
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self.cache[token] = " ".join(word)
        return self.cache[token]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in GPT2_BPE_SPLIT_RE.findall(text):
            enc_tok = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for bpe_tok in self._bpe(enc_tok).split(" "):
                tid = self.encoder.get(bpe_tok)
                if tid is not None:
                    ids.append(int(tid))
        return ids


class _ByteFallbackTokenizer:
    mode: str = "byte_fallback"

    def encode(self, text: str) -> list[int]:
        return [int(b) for b in text.encode("utf-8")]


def _find_cached_gpt2_file(filename: str, allow_download: bool) -> Path | None:
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots"
    if snap_root.is_dir():
        for cand in sorted(snap_root.glob(f"*/{filename}")):
            if cand.is_file():
                return cand
    try:
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download(repo_id="gpt2", filename=filename, local_files_only=not allow_download))
        if p.is_file():
            return p
    except Exception:
        pass
    return None


def resolve_gpt2_text_encoder(allow_download: bool = False) -> tuple[Any, str]:
    """Resolve 4-tier GPT-2 BPE encoder returning `(encoder, tokenizer_mode)`."""
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2"), "tiktoken"
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("gpt2", local_files_only=not allow_download), "transformers"
    except Exception:
        pass
    vocab_p = _find_cached_gpt2_file("vocab.json", allow_download=allow_download)
    if vocab_p is not None:
        bpe = _PurePythonGPT2BPE(vocab_p, _find_cached_gpt2_file("merges.txt", allow_download=allow_download))
        return bpe, bpe.mode
    return _ByteFallbackTokenizer(), "byte_fallback"


def _offline_task_fixtures(task: str) -> list[dict[str, Any]]:
    fixtures: dict[str, list[dict[str, Any]]] = {
        "lambada": [
            {"text": "She opened the old wooden door and stepped inside the dark room"},
            {"text": "After hours of steady rain the dark clouds finally began to clear"},
            {"text": "The mathematician wrote the final proof on the clean white board"},
            {"text": "He checked his pocket watch because the evening train was always on time"},
            {"text": "The librarian placed the heavy history book back on the top shelf"},
            {"text": "Every morning the baker pulled fresh loaves of bread from the hot oven"},
            {"text": "When winter arrived the frozen river became a natural skating rink"},
            {"text": "The captain adjusted the brass compass and steered the ship toward the harbor"},
        ],
        "hellaswag": [
            {"ctx": "A chef chops fresh onions on a cutting board, heats oil, and", "endings": ["adds the onions to sauté until translucent.", "paints the ceiling purple.", "throws the pan out a window.", "freezes ice in a toaster."], "label": 0},
            {"ctx": "A student opens a notebook in the quiet library, picks up a pencil, and", "endings": ["drives a tractor underwater.", "begins taking careful notes from the textbook.", "juggles torches on the table.", "freezes a bike in a microwave."], "label": 1},
            {"ctx": "A runner laces up her running shoes on the track, stretches, and", "endings": ["starts sprinting steadily around the oval lane.", "builds a chimney on a mug.", "sleeps in a fridge.", "writes code with sand."], "label": 0},
            {"ctx": "A gardener fills a watering can at the faucet, walks to the flowerbed, and", "endings": ["launches a submarine.", "plays piano underwater.", "waters the dry soil around the blooming roses.", "irons the lawn grass."], "label": 2},
        ],
        "piqa": [
            {"goal": "How do you keep cut apples from turning brown quickly?", "sol1": "Toss the apple slices in a small amount of lemon juice.", "sol2": "Wrap the apple slices in dry sawdust.", "label": 0},
            {"goal": "How can you remove a stripped screw with a rubber band?", "sol1": "Place a flat rubber band over the screw head and press firmly.", "sol2": "Freeze the screwdriver in liquid helium.", "label": 0},
            {"goal": "What is a simple way to cool a hot cup of tea faster?", "sol1": "Seal the cup inside a thick wool blanket.", "sol2": "Stir the tea gently with a cool metal spoon.", "label": 1},
            {"goal": "How do you clean foggy eyeglasses safely without scratching?", "sol1": "Scrub the lenses with coarse sandpaper.", "sol2": "Rinse with soapy water and dry with a microfiber cloth.", "label": 1},
        ],
        "arc_easy": [
            {"question": "Which gas do green plants absorb during photosynthesis?", "choices": {"text": ["Carbon dioxide", "Helium", "Neon", "Argon"], "label": ["A", "B", "C", "D"]}, "answerKey": "A"},
            {"question": "What tool is commonly used to measure temperature?", "choices": {"text": ["Barometer", "Thermometer", "Compass", "Ruler"], "label": ["A", "B", "C", "D"]}, "answerKey": "B"},
            {"question": "Which planet in our solar system is closest to the Sun?", "choices": {"text": ["Venus", "Mars", "Mercury", "Saturn"], "label": ["A", "B", "C", "D"]}, "answerKey": "C"},
            {"question": "What state of matter takes the shape of its container?", "choices": {"text": ["Solid", "Liquid", "Crystal", "Ice"], "label": ["A", "B", "C", "D"]}, "answerKey": "B"},
        ],
    }
    return fixtures[task]


def _load_hf_cached_or_download(repo: str, sub: str | None, split: str, limit: int, allow_download: bool) -> list[dict[str, Any]] | None:
    ds_cache_root = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache" / "huggingface" / "datasets"))
    if not allow_download:
        slug = repo.replace("/", "___")
        if not ds_cache_root.is_dir() or not any(slug in p.name for p in ds_cache_root.iterdir()):
            return None
    prev_hub, prev_ds = os.environ.get("HF_HUB_OFFLINE"), os.environ.get("HF_DATASETS_OFFLINE")
    try:
        if not allow_download:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
        from datasets import DownloadConfig, load_dataset

        dl_cfg = DownloadConfig(local_files_only=not bool(allow_download))
        ds = load_dataset(repo, sub, split=split, download_config=dl_cfg)
        return [dict(ds[i]) for i in range(min(limit, len(ds)))]
    except Exception:
        return None
    finally:
        if not allow_download:
            if prev_hub is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hub
            if prev_ds is None:
                os.environ.pop("HF_DATASETS_OFFLINE", None)
            else:
                os.environ["HF_DATASETS_OFFLINE"] = prev_ds


def load_benchmark_examples(task: str, eval_cfg: DownstreamEvalConfig) -> tuple[list[dict[str, Any]], str]:
    """3-tier benchmark loader (`local_jsonl` -> `hf_cache`/`hf_download` -> `offline_fallback`)."""
    limit = max(1, int(eval_cfg.max_examples))
    if eval_cfg.dataset_dir is not None:
        jpath = Path(eval_cfg.dataset_dir) / f"{task}.jsonl"
        if jpath.is_file():
            return [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit], "local_jsonl"

    hf_specs = {
        "lambada": [("cimec/lambada", None, "test"), ("EleutherAI/lambada_openai", None, "test")],
        "hellaswag": [("Rowan/hellaswag", None, "validation")],
        "piqa": [("ybisk/piqa", None, "validation"), ("baber/piqa", None, "validation")],
        "arc_easy": [("allenai/ai2_arc", "ARC-Easy", "test")],
    }
    for repo, sub, split in hf_specs.get(task, []):
        rows = _load_hf_cached_or_download(repo, sub, split, limit, eval_cfg.allow_download)
        if rows is not None:
            return rows, ("hf_download" if eval_cfg.allow_download else "hf_cache")

    if not eval_cfg.offline_fallback:
        raise RuntimeError(f"Could not load dataset '{task}' locally or from HF, and offline_fallback=False.")
    return _offline_task_fixtures(task)[:limit], "offline_fallback"


def _encode_ids(encoder: Any, text: str, v_eff: int) -> list[int]:
    ids = [int(t) for t in encoder.encode(text)]
    return [t % max(1, v_eff - 1) for t in ids] if v_eff < DEFAULT_VALID_VOCAB_SIZE else ids


@torch.no_grad()
def score_sequence_continuations(model: nn.Module, pairs: list[tuple[list[int], list[int]]], eval_cfg: DownstreamEvalConfig) -> list[tuple[float, int, bool]]:
    """Score `(prompt_ids, cont_ids)` pairs returning `(cont_nll_sum, cont_toks, all_top1_exact)`."""
    if not pairs:
        return []
    dev, v_eff = _infer_model_device(model), _infer_valid_vocab_size(model)
    max_seq = max(4, min(int(eval_cfg.seq_len), int(getattr(getattr(model, "cfg", None), "max_seq_len", eval_cfg.seq_len))))
    bos_id = min(DEFAULT_BOS_TOKEN_ID, max(0, v_eff - 1))

    prepared: list[tuple[list[int], list[int], int, int]] = []
    for p_ids, c_ids in pairs:
        c_eff = c_ids[: max(1, max_seq - 1)]
        keep_p = max(0, max_seq - len(c_eff) - 1)
        p_eff = p_ids[-keep_p:] if keep_p > 0 else []
        full = [bos_id] + p_eff + c_eff
        prepared.append((full[:-1], full[1:], len(p_eff), len(p_eff) + len(c_eff)))

    results: list[tuple[float, int, bool]] = []
    b_sz = max(1, int(eval_cfg.batch_size))
    for b0 in range(0, len(prepared), b_sz):
        batch = prepared[b0 : b0 + b_sz]
        max_len = max(len(item[0]) for item in batch)
        if max_len == 0 or all(ce <= cs for _, _, cs, ce in batch):
            results.extend((0.0, 0, False) for _ in batch)
            continue
        x_t = torch.zeros((len(batch), max_len), device=dev, dtype=torch.long)
        y_t = torch.full((len(batch), max_len), -100, device=dev, dtype=torch.long)
        for row_i, (xs, ys, _, _) in enumerate(batch):
            if xs:
                x_t[row_i, : len(xs)] = torch.tensor(xs, device=dev, dtype=torch.long)
                y_t[row_i, : len(xs)] = torch.tensor(ys, device=dev, dtype=torch.long)
        nll_bt, hit_bt = compute_batch_per_token_nll_and_top1(model, x_t, y_t, eval_vocab_chunk=eval_cfg.eval_vocab_chunk)
        for row_i, (_, _, cs, ce) in enumerate(batch):
            if ce <= cs:
                results.append((0.0, 0, False))
            else:
                results.append((float(nll_bt[row_i, cs:ce].sum().item()), int(ce - cs), bool(hit_bt[row_i, cs:ce].all().item())))
    return results


def evaluate_lambada(model: nn.Module, encoder: Any, eval_cfg: DownstreamEvalConfig) -> dict[str, Any]:
    """Evaluate `LAMBADA` last-word NLL, perplexity, and teacher-forced exact-match accuracy."""
    rows, src = load_benchmark_examples("lambada", eval_cfg)
    v_eff = _infer_valid_vocab_size(model)
    pairs = []
    for row in rows:
        text = str(row["text"]).strip()
        if " " not in text:
            continue
        ctx, last_w = text.rsplit(" ", 1)
        c_ids = _encode_ids(encoder, " " + last_w, v_eff)
        if c_ids:
            pairs.append((_encode_ids(encoder, ctx, v_eff), c_ids))

    scored = score_sequence_continuations(model, pairs, eval_cfg)
    tot_nll, tot_tok, tot_ok = sum(s[0] for s in scored), sum(s[1] for s in scored), sum(1 for s in scored if s[2])
    n_ex = max(1, len(scored))
    mean_tok_nll = tot_nll / float(max(1, tot_tok))
    return {
        "num_examples": len(scored),
        "dataset_source": src,
        "last_word_nll": round(tot_nll / float(n_ex), 6),
        "token_nll": round(mean_tok_nll, 6),
        "perplexity": round(math.exp(min(DEFAULT_PPL_CLAMP_MAX, mean_tok_nll)), 4),
        "exact_match_acc": round(float(tot_ok) / float(n_ex), 6),
    }


def _evaluate_mc_task(model: nn.Module, encoder: Any, eval_cfg: DownstreamEvalConfig, task: str) -> dict[str, Any]:
    rows, src = load_benchmark_examples(task, eval_cfg)
    v_eff = _infer_valid_vocab_size(model)
    pairs: list[tuple[list[int], list[int]]] = []
    groups: list[tuple[int, int, int]] = []

    for row in rows:
        if task == "hellaswag":
            ctx, choices, gold = str(row.get("ctx") or f"{row.get('ctx_a', '')} {row.get('ctx_b', '')}").strip(), [str(e) for e in row["endings"]], int(row["label"])
        elif task == "piqa":
            ctx, choices, gold = str(row["goal"]).strip(), [str(row["sol1"]), str(row["sol2"])], int(row["label"])
        else:
            ctx = f"Question: {str(row['question']).strip()}\nAnswer:"
            c_obj = row["choices"]
            choices, labels, ans_k = [str(t) for t in c_obj["text"]], [str(lb) for lb in c_obj["label"]], str(row["answerKey"])
            gold = labels.index(ans_k) if ans_k in labels else (max(0, min(len(choices) - 1, int(ans_k) - 1)) if ans_k.isdigit() else 0)

        p_ids, start_i = _encode_ids(encoder, ctx, v_eff), len(pairs)
        for ch in choices:
            pairs.append((p_ids, _encode_ids(encoder, " " + ch.strip(), v_eff) or [0]))
        groups.append((start_i, len(pairs), gold))

    scored = score_sequence_continuations(model, pairs, eval_cfg)
    raw_ok = sum(int(min(range(e_i - s_i), key=lambda k: scored[s_i + k][0]) == gold) for s_i, e_i, gold in groups)
    norm_ok = sum(int(min(range(e_i - s_i), key=lambda k: scored[s_i + k][0] / float(max(1, scored[s_i + k][1]))) == gold) for s_i, e_i, gold in groups)
    n_ex = max(1, len(groups))
    return {"num_examples": len(groups), "dataset_source": src, "acc": round(float(raw_ok) / float(n_ex), 6), "acc_norm": round(float(norm_ok) / float(n_ex), 6)}


def _run_synth_probe_batches(
    model: nn.Module, batch_fn: Any, eval_batches: int, eval_vocab_chunk: int, v_eff: int, bos_id: int
) -> tuple[float, float, int]:
    q_nll, q_ok, q_cnt = 0.0, 0, 0
    mod_v = max(1, v_eff - 1)
    for _ in range(eval_batches):
        xb, yb, q_mask = batch_fn()
        if v_eff <= FINEWEB_BOS_TOKEN_ID:
            xb = torch.where(xb == FINEWEB_BOS_TOKEN_ID, xb.new_full((), bos_id), xb % mod_v)
            yb = torch.where(yb == FINEWEB_BOS_TOKEN_ID, yb.new_full((), bos_id), yb % mod_v)
        nll_bt, hit_bt = compute_batch_per_token_nll_and_top1(model, xb, yb, eval_vocab_chunk)
        q_nll += float(nll_bt[q_mask].sum().item())
        q_ok += int(hit_bt[q_mask].sum().item())
        q_cnt += int(q_mask.sum().item())
    denom = float(max(1, q_cnt))
    return round(q_nll / denom, 6), round(float(q_ok) / denom, 6), q_cnt


@torch.no_grad()
def evaluate_induction_and_mqar(model: nn.Module, tok_spec: TokenBatchEvalSpec, eval_cfg: DownstreamEvalConfig) -> dict[str, Any]:
    """Evaluate zero-shot `Fuzzy Induction` (`<BOS>` isolation) & `MQAR` (`K in {8,16,32}`)."""
    dev, v_eff = _infer_model_device(model), _infer_valid_vocab_size(model)
    bos_id = min(int(tok_spec.bos_token_id), max(0, v_eff - 1))
    max_seq = int(getattr(getattr(model, "cfg", None), "max_seq_len", DEFAULT_EVAL_SEQ_LEN))

    ind_results = []
    for seq_t in tok_spec.induction_seq_lens:
        eff_t = min(int(seq_t), max_seq)
        gen = torch.Generator().manual_seed(int(eval_cfg.seed) + eff_t)
        ce, acc, cnt = _run_synth_probe_batches(model, lambda: generate_fuzzy_induction_batch(eval_cfg.batch_size, eff_t, v_eff, gen, dev), int(tok_spec.eval_batches), eval_cfg.eval_vocab_chunk, v_eff, bos_id)
        ind_results.append({"seq_len": eff_t, "query_ce": ce, "query_top1_acc": acc, "query_count": cnt})

    mqar_t = min(int(tok_spec.mqar_seq_len), max_seq)
    mqar_results = []
    for k_pairs in tok_spec.mqar_pairs:
        eff_k = min(int(k_pairs), max(1, (mqar_t - 4) // 4))
        gen = torch.Generator().manual_seed(int(eval_cfg.seed) + 100 * eff_k)
        ce, acc, cnt = _run_synth_probe_batches(model, lambda: generate_mqar_batch(eval_cfg.batch_size, mqar_t, eff_k, v_eff, gen, dev), int(tok_spec.eval_batches), eval_cfg.eval_vocab_chunk, v_eff, bos_id)
        mqar_results.append({"seq_len": mqar_t, "num_pairs": eff_k, "query_ce": ce, "query_top1_acc": acc, "query_count": cnt})
    return {"induction": ind_results, "mqar": mqar_results}


def _build_zipf_deciles(opened: np.ndarray | Tensor, v_eff: int, zipf_source: str, dev: torch.device) -> tuple[Tensor, str]:
    n_tot = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
    if zipf_source == "shard0_disjoint" and n_tot >= DEFAULT_ZIPF_REF_START + 1024:
        end_ref = min(n_tot, DEFAULT_ZIPF_REF_START + DEFAULT_ZIPF_REF_TOKENS)
        counts = torch.bincount(_load_source_slice(opened, DEFAULT_ZIPF_REF_START, end_ref, v_eff, torch.device("cpu")), minlength=v_eff).float() + 1.0
        probs, method = (counts / counts.sum()).to(dev), f"shard0_disjoint[{DEFAULT_ZIPF_REF_START}:{end_ref}]"
    else:
        log_p, _, _ = build_zero_data_bpe_rank_zipf_prior(v_eff, device=torch.device("cpu"))
        probs, method = torch.from_numpy(np.exp(log_p.numpy())).to(dev), "bpe_rank_zipf"
    return compute_fineweb_10_frequency_deciles(probs, active_vocab_size=v_eff, num_deciles=DEFAULT_NUM_ZIPF_DECILES), method


@torch.no_grad()
def evaluate_rare_rep_and_zipf_deciles(
    model: nn.Module, tok_spec: TokenBatchEvalSpec, eval_cfg: DownstreamEvalConfig, val_override: Path | str | np.ndarray | Tensor | None = None
) -> dict[str, Any]:
    """Evaluate `<BOS>`-scoped `FineWeb` Rare-Repetition & 10-decile Zipf NLL (`0` train peeks)."""
    dev, v_eff = _infer_model_device(model), _infer_valid_vocab_size(model)
    opened = _open_token_source(val_override if val_override is not None else tok_spec.val_path)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    if n_avail <= 0 or int(tok_spec.max_rare_tokens) <= 0:
        t_fixed, b_max, n_target = 1, 1, 0
    else:
        t_fixed = min(max(1, int(eval_cfg.seq_len)), n_avail)
        b_max = max(1, int(eval_cfg.batch_size))
        n_target = min(int(tok_spec.max_rare_tokens), (n_avail // t_fixed) * t_fixed)
        if n_target < t_fixed:
            n_target = min(n_avail, int(tok_spec.max_rare_tokens))

    decile_of_tok, zipf_method = _build_zipf_deciles(opened, v_eff, tok_spec.zipf_source, dev)
    dec_nll = torch.zeros((DEFAULT_NUM_ZIPF_DECILES,), device=dev, dtype=torch.float64)
    dec_hit = torch.zeros((DEFAULT_NUM_ZIPF_DECILES,), device=dev, dtype=torch.float64)
    dec_cnt = torch.zeros((DEFAULT_NUM_ZIPF_DECILES,), device=dev, dtype=torch.int64)

    bos_val = min(int(tok_spec.bos_token_id), max(0, v_eff - 1)) if v_eff <= int(tok_spec.bos_token_id) else int(tok_spec.bos_token_id)
    ent_table = build_gpt2_entity_acronym_table(v_eff, bos_val) if v_eff >= DEFAULT_VALID_VOCAB_SIZE else (False,) * v_eff
    accum, counts, tot_tok = [0.0] * 6, [0] * 6, 0

    for offset in range(0, n_target, b_max * t_fixed):
        take = min(b_max * t_fixed, n_target - offset)
        b_cur, t_cur = (max(1, take // t_fixed), t_fixed) if take >= t_fixed else (1, take)
        span = b_cur * t_cur
        if span < 1:
            break
        seq = _load_source_slice(opened, offset, offset + span + 1, v_eff, dev)
        x_b, y_b = seq[:-1].view(b_cur, t_cur).contiguous(), seq[1:].view(b_cur, t_cur).contiguous()
        nll_bt, hit_bt = compute_batch_per_token_nll_and_top1(model, x_b, y_b, eval_cfg.eval_vocab_chunk)
        tot_tok += span

        y_flat = y_b.reshape(-1)
        valid_d = (y_flat >= 0) & (y_flat < v_eff)
        d_ids = decile_of_tok[torch.where(valid_d, y_flat, y_flat.new_zeros(()))]
        valid_b = valid_d & (d_ids >= 0)
        if bool(valid_b.any()):
            dv = d_ids[valid_b]
            dec_nll.index_add_(0, dv, nll_bt.reshape(-1)[valid_b].to(torch.float64))
            dec_hit.index_add_(0, dv, hit_bt.reshape(-1)[valid_b].to(torch.float64))
            dec_cnt += torch.bincount(dv, minlength=DEFAULT_NUM_ZIPF_DECILES)

        for xr, yr, nr in zip(x_b.cpu().tolist(), y_b.cpu().tolist(), nll_bt.float().cpu().tolist(), strict=True):
            seen: set[int] = set()
            for xi, yi, nll_v in zip(xr, yr, nr, strict=True):
                seen.clear() if int(xi) == bos_val else seen.add(int(xi))
                yi_i = int(yi)
                if yi_i == bos_val or yi_i < 0 or yi_i >= v_eff:
                    continue
                t_hit, e_hit = yi_i >= WAVE96_RARE_BPE_ID_MIN, ent_table[yi_i]
                if not (t_hit or e_hit):
                    continue
                is_rep, val = yi_i in seen, float(nll_v)
                for flag, base_idx in ((t_hit, 0), (e_hit, 2), (True, 4)):
                    if flag:
                        accum[base_idx + int(is_rep)] += val
                        counts[base_idx + int(is_rep)] += 1

    tf, tr, ef, er, cf, cr = [round(accum[i] / float(max(1, counts[i])), 6) if counts[i] > 0 else 0.0 for i in range(6)]
    dec_rows = [
        {
            "decile": d,
            "token_count": int(dec_cnt[d].item()),
            "val_ce": round(float(dec_nll[d].item()) / float(max(1, int(dec_cnt[d].item()))), 6) if int(dec_cnt[d].item()) > 0 else 0.0,
            "top1_acc": round(100.0 * float(dec_hit[d].item()) / float(max(1, int(dec_cnt[d].item()))), 4) if int(dec_cnt[d].item()) > 0 else 0.0,
        }
        for d in range(DEFAULT_NUM_ZIPF_DECILES)
    ]
    common_ce = sum(float(dec_nll[d].item()) for d in (0, 1, 2)) / float(max(1, sum(dec_rows[d]["token_count"] for d in (0, 1, 2))))
    rare_ce = sum(float(dec_nll[d].item()) for d in (7, 8, 9)) / float(max(1, sum(dec_rows[d]["token_count"] for d in (7, 8, 9))))
    return {
        "eval_tokens": tot_tok,
        "rare_repetition": {
            "tail_first_nll": tf, "tail_repeat_nll": tr, "tail_gain_nats": round(tf - tr, 6),
            "entity_first_nll": ef, "entity_repeat_nll": er, "entity_gain_nats": round(ef - er, 6),
            "combined_first_nll": cf, "combined_repeat_nll": cr, "combined_gain_nats": round(cf - cr, 6),
            "counts": {"tail_first": counts[0], "tail_repeat": counts[1], "entity_first": counts[2], "entity_repeat": counts[3], "combined_first": counts[4], "combined_repeat": counts[5]},
        },
        "zipf_deciles": {"zipf_source_method": zipf_method, "common_d0_d2_ce": round(common_ce, 6), "rare_d7_d9_ce": round(rare_ce, 6), "deciles": dec_rows},
    }


def compute_classical_analytical_flops_per_tok(cfg: CompiledLeaderboardClassicalConfig, seq_len: int = DEFAULT_EVAL_SEQ_LEN) -> float:
    """Analytical fwd+bwd FLOPs/tok for `CompiledLeaderboardClassicalGPT` (`3x` GEMMs + `14 d T` SDPA)."""
    n_layers, n_attn = int(cfg.num_layers), int(cfg.num_layers) - len(cfg.skip_attn_layers)
    d, h, v, t = float(cfg.embed_dim), float(cfg.hidden_dim), float(cfg.vocab_size), float(seq_len)
    return 3.0 * (float(n_attn) * 8.0 * d * d + float(n_layers) * 4.0 * d * h + 2.0 * d * v) + float(n_attn) * (14.0 * d * t)


def measure_classical_flops_per_tok(cfg: CompiledLeaderboardClassicalConfig, seq_len: int, device: torch.device | None = None) -> float:
    """Measure fwd+bwd FLOPs/tok via `FlopCounterMode` on `meta` plus uncounted `dw_work.addmm_`."""
    _ = device
    meta_dev = torch.device("meta")
    eff_cfg = _filter_dataclass_cfg(CompiledLeaderboardClassicalConfig, asdict(cfg), meta_dev, True)
    with meta_dev:
        model = CompiledLeaderboardClassicalGPT(eff_cfg).train()
    x = torch.empty((1, int(seq_len)), dtype=torch.long, device=meta_dev)
    y = torch.empty((1, int(seq_len)), dtype=torch.long, device=meta_dev)
    with FlopCounterMode(display=False) as fc:
        _, loss = model(x, y)
        loss.backward()
    addmm_flops = 2.0 * float(eff_cfg.embed_dim) * float(eff_cfg.vocab_size) * float(seq_len)
    return (float(fc.get_total_flops()) + addmm_flops) / float(seq_len)


def select_isoflop_classical_config(spec_or_preset: IsoFlopAnchorSpec | str, ve_banks: int = 3) -> tuple[CompiledLeaderboardClassicalConfig, dict[str, Any]]:
    """Select an Iso-FLOP `CompiledLeaderboardClassicalGPT` matching target GFLOPs/tok within `<= 3%`."""
    if isinstance(spec_or_preset, str):
        preset = spec_or_preset.strip().lower()
        if preset == "iso_w101":
            cfg = CompiledLeaderboardClassicalConfig(num_layers=16, embed_dim=1536, num_heads=12, hidden_dim=6144, skip_attn_layers=(8,), long_window_layers=(0, 4, 8, 12, 15), num_value_embeddings=int(ve_banks), use_flex_doc_swc=False)
            target, seq_t, max_tol = WAVE101_REF_GFLOPS_PER_TOK, DEFAULT_EVAL_SEQ_LEN, DEFAULT_ISOFLOP_TOL_PCT
        elif preset == "iso_w102_factored":
            cfg = CompiledLeaderboardClassicalConfig(num_layers=24, embed_dim=1152, num_heads=9, hidden_dim=4608, skip_attn_layers=(12,), long_window_layers=(0, 4, 8, 12, 16, 20, 23), num_value_embeddings=int(ve_banks), use_flex_doc_swc=False)
            target, seq_t, max_tol = WAVE102_FACTORED_REF_GFLOPS_PER_TOK, DEFAULT_EVAL_SEQ_LEN, DEFAULT_ISOFLOP_TOL_PCT
        else:
            spec_or_preset = IsoFlopAnchorSpec()
    if isinstance(spec_or_preset, IsoFlopAnchorSpec):
        target, seq_t, max_tol = float(spec_or_preset.target_gflops_per_tok), int(spec_or_preset.seq_len), float(spec_or_preset.max_delta_pct)
        best_pair: tuple[float, CompiledLeaderboardClassicalConfig] | None = None
        for n_l in (12, 16, 18, 20, 22, 24, 28):
            if spec_or_preset.prefer_even_layers and (n_l % 2 != 0):
                continue
            for n_h in (8, 9, 10, 11, 12, 14, 16):
                d = n_h * 128
                for skip in ((), (n_l // 2,), (n_l // 3, (2 * n_l) // 3)):
                    long_w = tuple(sorted({0, n_l // 4, n_l // 2, (3 * n_l) // 4, n_l - 1}))
                    cand = CompiledLeaderboardClassicalConfig(num_layers=n_l, embed_dim=d, num_heads=n_h, hidden_dim=4 * d, vocab_size=int(spec_or_preset.vocab_size), skip_attn_layers=skip, long_window_layers=long_w, num_value_embeddings=int(spec_or_preset.num_value_embeddings), use_flex_doc_swc=False)
                    pct = abs((compute_classical_analytical_flops_per_tok(cand, seq_t) / 1.0e9) - target) / max(1.0e-9, target) * 100.0
                    if best_pair is None or pct < best_pair[0]:
                        best_pair = (pct, cand)
        assert best_pair is not None
        cfg = best_pair[1]

    gf_ana = compute_classical_analytical_flops_per_tok(cfg, seq_t) / 1.0e9
    delta_pct = (gf_ana - target) / max(1.0e-9, target) * 100.0
    if abs(delta_pct) > max_tol:
        raise ValueError(f"Iso-FLOP delta {delta_pct:.2f}% exceeds tolerance {max_tol:.2f}%")
    info = {
        "target_gflops_per_tok": round(target, 4),
        "analytical_gflops_per_tok": round(gf_ana, 4),
        "delta_pct": round(delta_pct, 3),
        "num_layers": cfg.num_layers,
        "embed_dim": cfg.embed_dim,
        "num_heads": cfg.num_heads,
        "skip_attn_layers": list(cfg.skip_attn_layers),
        "num_value_embeddings": cfg.num_value_embeddings,
        "op_purity_exempt": True,
        "op_purity_exempt_reason": CLASSICAL_OP_PURITY_EXEMPT_REASON,
    }
    return cfg, info


@torch.no_grad()
def run_downstream_suite(model: nn.Module, meta: dict[str, Any], eval_cfg: DownstreamEvalConfig, tok_spec: TokenBatchEvalSpec) -> dict[str, Any]:
    """Execute the full 6-metric zero-backward suite restoring `model.training` on exit."""
    was_training = bool(getattr(model, "training", False))
    model.eval()
    if hasattr(model, "prepare_eval_cache"):
        model.prepare_eval_cache()
    t0 = time.perf_counter()
    try:
        enc, tok_mode = resolve_gpt2_text_encoder(allow_download=eval_cfg.allow_download)
        return {
            "tokenizer_mode": tok_mode,
            "op_purity_exempt": bool(meta.get("op_purity_exempt", False)),
            "op_purity_exempt_reason": meta.get("op_purity_exempt_reason"),
            "disable_triton": bool(meta.get("disable_triton", False)),
            "lambada": evaluate_lambada(model, enc, eval_cfg),
            "hellaswag": _evaluate_mc_task(model, enc, eval_cfg, "hellaswag"),
            "piqa": _evaluate_mc_task(model, enc, eval_cfg, "piqa"),
            "arc_easy": _evaluate_mc_task(model, enc, eval_cfg, "arc_easy"),
            "induction_mqar": evaluate_induction_and_mqar(model, tok_spec, eval_cfg),
            "rare_rep_and_zipf": evaluate_rare_rep_and_zipf_deciles(model, tok_spec, eval_cfg),
            "zero_backward_verified": all(p.grad is None for p in model.parameters()),
            "eval_wall_s": round(time.perf_counter() - t0, 3),
        }
    finally:
        if was_training:
            model.train()


def _build_synthetic_smoke_model(device: torch.device) -> tuple[nn.Module, str, dict[str, Any]]:
    cfg = Wave101ColabQuantumConfig(
        complex_dim=64, num_layers=4, num_heads=2, ve_num_phases=32, bipartite_mat_dim=8, window_size=16, max_seq_len=128,
        vocab_size=256, valid_vocab_size=250, bos_token_id=249, readout_chunk_tokens=64, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    model = Wave101ColabQuantumGPT(cfg).to(device).eval()
    model.prepare_eval_cache()
    return model, "wave101_synthetic_smoke", {"op_purity_exempt": False, "disable_triton": True}


def run_p7_cli(cli_cfg: P7EvalCLIConfig) -> dict[str, Any]:
    """Execute `P7` downstream suite and/or Iso-FLOP classical anchor evaluation under shard spy."""
    synthetic_smoke, force_cpu, no_triton = cli_cfg.runtime_flags
    dev = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    output: dict[str, Any] = {"device": str(dev)}

    spy = _TrainingShardReadSpy()
    with spy:
        if synthetic_smoke:
            model, arch, meta = _build_synthetic_smoke_model(dev)
            tok_spec = TokenBatchEvalSpec(val_path=cli_cfg.token_spec.val_path, max_rare_tokens=512, zipf_source="bpe_rank_zipf", mqar_seq_len=64, mqar_pairs=(4,), induction_seq_lens=(32, 64), eval_batches=2, bos_token_id=249)
            ev_c = DownstreamEvalConfig(max_examples=4, seq_len=64, batch_size=2, eval_vocab_chunk=128, allow_download=False, offline_fallback=True, seed=cli_cfg.downstream_cfg.seed)
            enc, tok_mode = resolve_gpt2_text_encoder(allow_download=False)
            output["quantum_eval"] = {
                "arch": arch, "tokenizer_mode": tok_mode, "op_purity_exempt": False,
                "lambada": evaluate_lambada(model, enc, ev_c),
                "hellaswag": _evaluate_mc_task(model, enc, ev_c, "hellaswag"),
                "piqa": _evaluate_mc_task(model, enc, ev_c, "piqa"),
                "arc_easy": _evaluate_mc_task(model, enc, ev_c, "arc_easy"),
                "induction_mqar": evaluate_induction_and_mqar(model, tok_spec, ev_c),
                "rare_rep_and_zipf": evaluate_rare_rep_and_zipf_deciles(model, tok_spec, ev_c, val_override=torch.randint(0, 249, (513,), dtype=torch.long)),
            }
        elif cli_cfg.checkpoint is not None:
            model, arch, meta = load_ar_eval_model(cli_cfg.checkpoint, dev, no_triton=no_triton)
            suite = run_downstream_suite(model, meta, cli_cfg.downstream_cfg, cli_cfg.token_spec)
            suite.update({"arch": arch, "checkpoint": str(cli_cfg.checkpoint)})
            output["quantum_eval"] = suite

        if cli_cfg.classical_isoflop != "none" or cli_cfg.classical_checkpoint is not None:
            if cli_cfg.classical_checkpoint is not None:
                c_model, c_arch, c_meta = load_ar_eval_model(cli_cfg.classical_checkpoint, dev, no_triton=True)
                c_suite = run_downstream_suite(c_model, c_meta, cli_cfg.downstream_cfg, cli_cfg.token_spec)
                c_suite.update({"arch": c_arch, "checkpoint": str(cli_cfg.classical_checkpoint)})
            else:
                c_cfg, c_info = select_isoflop_classical_config(cli_cfg.classical_isoflop, ve_banks=cli_cfg.classical_ve_banks)
                c_model, c_arch, c_meta = load_ar_eval_model("", dev, klass_cfg=c_cfg, no_triton=True)
                ev_a = DownstreamEvalConfig(max_examples=min(16, cli_cfg.downstream_cfg.max_examples), seq_len=min(256, cli_cfg.downstream_cfg.seq_len) if synthetic_smoke else cli_cfg.downstream_cfg.seq_len, batch_size=min(4, cli_cfg.downstream_cfg.batch_size), eval_vocab_chunk=cli_cfg.downstream_cfg.eval_vocab_chunk, dataset_dir=cli_cfg.downstream_cfg.dataset_dir, allow_download=False, offline_fallback=True, seed=cli_cfg.downstream_cfg.seed)
                t_a = TokenBatchEvalSpec(val_path=cli_cfg.token_spec.val_path, max_rare_tokens=min(8192, cli_cfg.token_spec.max_rare_tokens), zipf_source=cli_cfg.token_spec.zipf_source, mqar_seq_len=min(256, cli_cfg.token_spec.mqar_seq_len), mqar_pairs=(8,), induction_seq_lens=(128,), eval_batches=2)
                c_suite = run_downstream_suite(c_model, c_meta, ev_a, t_a)
                c_suite.update({"arch": c_arch, "isoflop_match": c_info})
            output["classical_anchor"] = c_suite

    if spy.violations:
        raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
    output["training_shard_read_violations"] = spy.violations
    if cli_cfg.json_out is not None:
        cli_cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cli_cfg.json_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def parse_cli_args(argv: list[str] | None = None) -> P7EvalCLIConfig:
    """Parse CLI arguments into a frozen `P7EvalCLIConfig`."""
    p = argparse.ArgumentParser(description="Wave 102 P7 Zero-Backward 6-Metric Downstream AR & Iso-FLOP Suite")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--classical-isoflop", type=str, default="none", choices=["none", "iso_w101", "iso_w102_factored", "auto"])
    p.add_argument("--classical-checkpoint", type=Path, default=None)
    p.add_argument("--classical-ve-banks", type=int, default=3)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--offline-fallback", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-examples", type=int, default=DEFAULT_DOWNSTREAM_MAX_EXAMPLES)
    p.add_argument("--max-rare-tokens", type=int, default=DEFAULT_RARE_TOKENS_BUDGET)
    p.add_argument("--seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    p.add_argument("--eval-vocab-chunk", type=int, default=DEFAULT_EVAL_VOCAB_CHUNK)
    p.add_argument("--zipf-source", type=str, default="shard0_disjoint", choices=["shard0_disjoint", "bpe_rank_zipf"])
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    args = p.parse_args(argv)
    return P7EvalCLIConfig(
        checkpoint=args.checkpoint, classical_isoflop=str(args.classical_isoflop),
        classical_checkpoint=args.classical_checkpoint, classical_ve_banks=int(args.classical_ve_banks),
        downstream_cfg=DownstreamEvalConfig(
            max_examples=int(args.max_examples), seq_len=int(args.seq_len), batch_size=int(args.batch_size),
            eval_vocab_chunk=int(args.eval_vocab_chunk), dataset_dir=args.dataset_dir,
            allow_download=bool(args.allow_download), offline_fallback=bool(args.offline_fallback),
        ),
        token_spec=TokenBatchEvalSpec(val_path=Path(args.val_path), max_rare_tokens=int(args.max_rare_tokens), zipf_source=str(args.zipf_source)),
        runtime_flags=(bool(args.synthetic_smoke), bool(args.cpu), bool(args.no_triton)),
        json_out=args.json_out,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `P7` zero-backward downstream AR suite."""
    print(json.dumps(run_p7_cli(parse_cli_args(argv)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
