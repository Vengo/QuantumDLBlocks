#!/usr/bin/env python3
"""Stage 3 FineWeb (`50M`-Token & Matched Wall-Clock, `T = 2048`) Comparison Runner (M4 / R4).

When to Use This Script:
- Run the matched-budget `50M`-token Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`)
  comparison on local `2x RTX 3090` (`71.0 TF` BF16 peak) between:
  1. `option25`: `Option25PurifiedHighwayGPT` (`L=6, D=512, H=8, r=2|4`, `pure_quantum` | `hybrid`,
     `use_conv=True`, `grad_checkpoint_every=2`, `readout_slice_tokens=1024`,
     `Option25RiemannianOptimizer`), and
  2. `wave114_pure_ket` / `wave110_pure_ket`: `Wave114CudaQuantumGPT` (`gate_mode="damped"`,
     `entangler_mode="none"`, `wy_mode="damped"`, `mtp_weight=0.20`, 15-parameter Wave 114
     optimizer-bucket parity, `Wave110CudaAsyncManifoldEma`, `emeans_refresh_tau=0.0`) or
     `Wave110CudaQuantumGPT` baseline.
- Enforces fixed `T = 2048` (`mb=8, ga=1`, `3,052` steps = `50,003,968` tokens), dedicated
  `2%` linear warmup + strictly `1.0` no-decay LR (`compute_warmup_stable_lr_mult`), strict
  Step-0 `_TrainingShardReadSpy` zero-data-peek legality on `Rep64K` and Official `10.49M`,
  wall-clock checkpointing (`--wall-clock-checkpoints`, `--continue-to-wall-s`), and post-run
  Official `10.49M` checkpoint evaluation (`--eval-ckpt`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Protocol

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer, FINEWEB_CACHE_DIR_900M  # noqa: E402
from qdlblocks.layers.option25_hybrid_nonlinearities import NonlinearityMode  # noqa: E402
from qdlblocks.models.option25_purified_highway_gpt import (  # noqa: E402
    OPTION25_DEFAULT_BOS_TOKEN_ID,
    OPTION25_DEFAULT_VALID_VOCAB_SIZE,
    OPTION25_DEFAULT_VOCAB_SIZE,
    Option25OptimizerConfig,
    Option25PurifiedHighwayConfig,
    Option25PurifiedHighwayGPT,
    Option25RiemannianOptimizer,
    build_option25_optimizer,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    W110_CUDA_A2_CLUSTER_CAP,
    W110_CUDA_A2_HEAD_VOCAB,
    W110_CUDA_A2_NUM_CLUSTERS,
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_MLP_EXPANSION,
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
    init_wave110_cuda_model,
    measure_wave110_cuda_int8_reload_delta,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import Wave112CudaModelConfig  # noqa: E402
from qdlblocks.models.wave114_cuda_quantum_gpt import (  # noqa: E402
    Wave114CudaModelConfig,
    Wave114CudaQuantumGPT,
    load_wave114_cuda_checkpoint,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    W110_OPT_REAL_MUON_MIN_DIM,
    Wave110CudaAsyncManifoldEma,
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import WAVE108_WARMUP_FRAC  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import compute_wave109_analytical_flops_per_token  # noqa: E402
from qdlblocks_jax.wave109_schedules import Wave109ScheduleConfig, parse_window_stages, resolve_wave109_window_stage  # noqa: E402
from scripts.bench_m1_rtx3090_baseline import build_w109_jax_cfg, init_wave114_cuda_model  # noqa: E402
from scripts.eval_wave110_cuda import (  # noqa: E402
    CudaEvalConfig,
    compute_wave110_param_counts,
    evaluate_official_10m_cuda,
    evaluate_rep64k_cuda,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with teamwork_explorer_iter2_2/handoff.md & iter2_3/handoff.md
# ==============================================================================
S3_WAVE_ID: str = "M4"
S3_PLAN_ID: str = "R4_STAGE3_FINEWEB"
S3_TASK_DOMAIN: str = "fineweb_speedrun"
S3_RTX3090_PEAK_BF16_TF: float = 71.0
S3_TARGET_TOKENS: int = 50_000_000
S3_SEQ_LEN: int = 2048
S3_MICRO_BATCH: int = 8
S3_GRAD_ACCUM: int = 1
S3_EVAL_BATCH_SIZE: int = 8
S3_NUM_LAYERS: int = 6
S3_D_MODEL: int = 512
S3_NUM_HEADS: int = 8
S3_VALID_VOCAB_SIZE: int = OPTION25_DEFAULT_VALID_VOCAB_SIZE
S3_PADDED_VOCAB_SIZE: int = OPTION25_DEFAULT_VOCAB_SIZE
S3_BOS_TOKEN_ID: int = OPTION25_DEFAULT_BOS_TOKEN_ID
S3_WARMUP_FRAC: float = WAVE108_WARMUP_FRAC
S3_MIN_LR_RATIO: float = 0.05
S3_GRAD_CLIP: float = 1.0
S3_EVAL_EVERY_TOKENS: int = 5_000_000
S3_LOG_EVERY_STEPS: int = 50
S3_STEADY_WARMUP_SKIP_STEPS: int = 2
S3_SEED: int = 1337
S3_NUM_SHARDS_DEFAULT: int = 9
S3_OPT25_DEFAULT_RANK: int = 2
S3_OPT25_GRAD_CKPT_EVERY: int = 2
S3_OPT25_READOUT_SLICE_TOKENS: int = 1024
S3_OPT25_MUON_LR: float = 0.015
S3_PUREKET_ROPE_BASE: float = 4096.0
S3_PUREKET_ATTN_MODE: str = "p2_p4"
S3_PUREKET_SKIP_MODE: str = "su2_cayley"
S3_PUREKET_MTP_WEIGHT: float = 0.20
S3_PUREKET_MUON_LR_W114: float = 0.01
S3_PUREKET_MUON_LR_W110: float = 0.02
S3_PUREKET_ADAM_LR: float = 3.0e-4
S3_PUREKET_BETA_LR: float = 0.01
S3_PUREKET_WINDOW_STAGES: str = "0.0:128:3:1,0.35:256:3:1,0.70:512:1:1"
S3_PUREKET_EMEANS_ASSIGN_TOKENS: int = 13_107_200
S3_PUREKET_EMEANS_REFRESH_TAU: float = 0.0
S3_PUREKET_BETA_RAMP_START: int = 6_553_600
S3_PUREKET_BETA_RAMP_END: int = 13_107_200
S3_PUREKET_EMA_HORIZON_TOKENS: int = 16_777_216
S3_PUREKET_EMA_UPDATE_TOKENS: int = 2_097_152
S3_INT8_SLICE_SEQ: int = 512
S3_GB_DIVISOR: float = 1.0e9
S3_GIB_DIVISOR: float = float(1024 ** 3)
S3_VALID_ARCHES: tuple[str, ...] = ("option25", "wave114_pure_ket", "wave110_pure_ket")
S3_VALID_MODES: tuple[str, ...] = ("pure_quantum", "hybrid")
S3_CKPT_DIR_DEFAULT: Path = REPO_ROOT / ".cache" / "checkpoints" / "option25_stage3"
S3_WAVE114_REAL_MUON_SUFFIXES: tuple[str, ...] = (".attn_gate.weight", ".ve_gate.weight", ".alpha_gate_proj.weight")


@dataclass(frozen=True)
class Stage3RunConfig:
    """Validated execution hyperparameters for Stage 3 FineWeb comparison."""

    arch: str = "option25"
    mode: NonlinearityMode = "pure_quantum"
    rank: int = S3_OPT25_DEFAULT_RANK
    use_conv: bool = True
    use_grad_checkpoint: bool = True
    grad_checkpoint_every: int = S3_OPT25_GRAD_CKPT_EVERY
    readout_slice_tokens: int = S3_OPT25_READOUT_SLICE_TOKENS
    target_tokens: int = S3_TARGET_TOKENS
    micro_batch_size: int = S3_MICRO_BATCH
    grad_accum: int = S3_GRAD_ACCUM
    eval_batch_size: int = S3_EVAL_BATCH_SIZE
    seq_len: int = S3_SEQ_LEN
    eval_every_tokens: int = S3_EVAL_EVERY_TOKENS
    log_every: int = S3_LOG_EVERY_STEPS
    num_shards: int = S3_NUM_SHARDS_DEFAULT
    compile_blocks: bool = True
    step0_official_10m: bool = True
    skip_official_10m: bool = False
    wall_clock_checkpoints: tuple[float, ...] = ()
    continue_to_wall_s: float = 0.0
    max_steps: int = 0
    muon_lr: float | None = None
    emeans_refresh_tau: float = S3_PUREKET_EMEANS_REFRESH_TAU
    window_stages: str = S3_PUREKET_WINDOW_STAGES
    seed: int = S3_SEED
    run_key: str = ""
    ckpt_dir: Path = S3_CKPT_DIR_DEFAULT
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        if str(self.arch) not in S3_VALID_ARCHES:
            raise ValueError(f"Unsupported arch={self.arch!r}; expected one of {S3_VALID_ARCHES}")
        if str(self.mode) not in S3_VALID_MODES:
            raise ValueError(f"Unsupported mode={self.mode!r}; expected one of {S3_VALID_MODES}")
        if int(self.rank) not in (2, 4):
            raise ValueError(f"rank must be 2 or 4, got {self.rank}")
        if int(self.micro_batch_size) < 1 or int(self.grad_accum) < 1 or int(self.eval_batch_size) < 1:
            raise ValueError("micro_batch_size, grad_accum, and eval_batch_size must be >= 1")
        if int(self.seq_len) < 16 or int(self.target_tokens) < 1:
            raise ValueError("seq_len must be >= 16 and target_tokens >= 1")
        if int(self.grad_checkpoint_every) < 1 or int(self.readout_slice_tokens) < 1:
            raise ValueError("grad_checkpoint_every and readout_slice_tokens must be >= 1")
        if int(self.eval_every_tokens) < 0 or float(self.continue_to_wall_s) < 0.0 or float(self.emeans_refresh_tau) < 0.0:
            raise ValueError("eval_every_tokens, continue_to_wall_s, and emeans_refresh_tau must be >= 0")

    def eff_batch_seqs(self) -> int:
        return int(self.micro_batch_size) * int(self.grad_accum)

    def eff_batch_tokens(self) -> int:
        return self.eff_batch_seqs() * int(self.seq_len)

    def total_steps(self) -> int:
        return max(1, int(math.ceil(float(self.target_tokens) / float(self.eff_batch_tokens()))))

    def warmup_steps(self) -> int:
        return max(1, int(round(S3_WARMUP_FRAC * float(self.total_steps()))))

    def resolved_run_key(self) -> str:
        if str(self.run_key).strip():
            return str(self.run_key).strip()
        if self.arch == "option25":
            return f"op25_s3_r{self.rank}_{'pureq' if self.mode == 'pure_quantum' else 'hybrid'}_50m"
        return f"{self.arch}_s3_50m"

    def resolved_muon_lr(self) -> float:
        if self.muon_lr is not None:
            return float(self.muon_lr)
        if self.arch == "option25":
            return S3_OPT25_MUON_LR
        return S3_PUREKET_MUON_LR_W114 if self.arch == "wave114_pure_ket" else S3_PUREKET_MUON_LR_W110


def compute_warmup_stable_lr_mult(step: int, total_steps: int, warmup_steps: int | None = None) -> float:
    """Compute `2%` linear warmup (`0.05 -> 1.0`) followed by strictly `1.0` no-decay plateau."""
    if int(step) <= 0:
        return S3_MIN_LR_RATIO
    wu = max(1, int(warmup_steps)) if warmup_steps is not None else max(1, int(round(S3_WARMUP_FRAC * float(max(1, int(total_steps))))))
    return max(S3_MIN_LR_RATIO, float(step) / float(wu)) if int(step) <= wu else 1.0


def compute_pureket_beta_mult(tokens_seen: int) -> float:
    """Compute Wave 110/114 `beta_mult` (`0.0` < `6.55M`, linear ramp `6.55M..13.11M`, `1.0` >= `13.11M`)."""
    tok = int(tokens_seen)
    if tok < S3_PUREKET_BETA_RAMP_START:
        return 0.0
    if tok < S3_PUREKET_BETA_RAMP_END:
        return float(tok - S3_PUREKET_BETA_RAMP_START) / float(S3_PUREKET_BETA_RAMP_END - S3_PUREKET_BETA_RAMP_START)
    return 1.0


def parse_wall_clock_checkpoints(spec: str) -> tuple[float, ...]:
    """Parse comma-separated wall-clock seconds (`'1200,1500,1800'`) into sorted positive floats."""
    vals = {float(raw.strip().lower().rstrip("s")) for raw in str(spec).split(",") if raw.strip().lower().rstrip("s")}
    return tuple(sorted(v for v in vals if v > 0.0))


def compute_option25_analytical_gf_per_tok(cfg: Option25PurifiedHighwayConfig, seq_len: int) -> float:
    """Compute updated analytical dense GEMM model FLOPs/token (`3 * fwd`, GFLOPs/tok)."""
    d_m, n_h, r_f, c_sz = float(cfg.d_model), float(cfg.num_heads), float(cfg.rank), float(cfg.chunk_size)
    d_h = d_m / n_h
    n_attn = sum(1 for k in range(cfg.num_layers) if (k % 4 == 3 or (cfg.last_layer_attn and k == cfg.num_layers - 1)))
    n_kraus = cfg.num_layers - n_attn
    qkv_o_flops = 4.0 * 8.0 * d_m * d_m
    kraus_flops = qkv_o_flops + 8.0 * d_m * d_m + (64.0 * n_h * c_sz * d_h)
    attn_flops = qkv_o_flops + 6.0 * float(seq_len) * d_m
    d_hid = float(((max(32, int(round(2.0 * d_m * float(cfg.mlp_expansion)))) + 127) // 128) * 128)
    mlp_flops = float(cfg.num_layers) * (3.0 * 2.0 * (2.0 * d_m) * d_hid)
    trunk_fwd = r_f * (float(n_kraus) * kraus_flops + float(n_attn) * attn_flops + mlp_flops)
    readout_fwd = r_f * 2.0 * 2.0 * (2.0 * d_m) * float(cfg.valid_vocab_size)
    return 3.0 * (trunk_fwd + readout_fwd) / 1.0e9


def discover_fineweb_train_shards(max_shards: int = S3_NUM_SHARDS_DEFAULT, cache_dir: Path = FINEWEB_CACHE_DIR_900M) -> tuple[Path, ...]:
    """Discover up to `max_shards` `fineweb_train_*.bin` files without opening them at Step 0."""
    shards = tuple(sorted(Path(cache_dir).glob("fineweb_train_*.bin")))
    if not shards:
        raise FileNotFoundError(f"No fineweb_train_*.bin shards found in {cache_dir}")
    return shards[: max(1, int(max_shards))]


def apply_wave114_optimizer_bucket_parity(opt: Wave110CudaRiemannianOptimizer, gate_mode: str = "damped") -> dict[str, list[str]]:
    """Re-route the 15 Wave 114 damped-gate/highway tensors cleanly without mutating frozen files."""
    promoted_muon: list[str] = []
    promoted_head: list[str] = []
    if str(gate_mode) != "damped":
        return {"real_muon": promoted_muon, "head_root": promoted_head}
    for name in sorted(opt.named_params.keys()):
        p = opt.named_params[name]
        low, shp = name.lower(), tuple(int(s) for s in p.shape)
        is_gate_muon = low.endswith(S3_WAVE114_REAL_MUON_SUFFIXES) and len(shp) >= 2 and min(shp[-2], shp[-1]) >= W110_OPT_REAL_MUON_MIN_DIM
        if is_gate_muon and opt.buckets.get(name) != "real_muon":
            old_bkt = opt.buckets[name]
            if old_bkt in opt._adam_by_bkt and name in opt._adam_by_bkt[old_bkt]:
                opt._adam_by_bkt[old_bkt].remove(name)
                if not opt._adam_by_bkt[old_bkt]:
                    opt._adam_by_bkt.pop(old_bkt, None)
            opt.adam_m.pop(name, None)
            opt.adam_v.pop(name, None)
            opt.muon_buf[name] = torch.zeros_like(p.data)
            opt.buckets[name] = "real_muon"
            if name not in opt._real_muon:
                opt._real_muon.append(name)
            promoted_muon.append(name)
        elif low == "psi0_highway.theta_x0" and opt.buckets.get(name) != "head_root":
            old_bkt = opt.buckets[name]
            if old_bkt in opt._adam_by_bkt and name in opt._adam_by_bkt[old_bkt]:
                opt._adam_by_bkt[old_bkt].remove(name)
                if not opt._adam_by_bkt[old_bkt]:
                    opt._adam_by_bkt.pop(old_bkt, None)
            opt._adam_by_bkt.setdefault("head_root", []).append(name)
            opt.buckets[name] = "head_root"
            promoted_head.append(name)
    opt._real_muon.sort()
    if "head_root" in opt._adam_by_bkt:
        opt._adam_by_bkt["head_root"].sort()
    return {"real_muon": promoted_muon, "head_root": promoted_head}


def build_wave114_cuda_optimizer(
    model: nn.Module, d_c: int, opt_cfg: Wave110CudaOptimConfig, gate_mode: str = "damped"
) -> Wave110CudaRiemannianOptimizer:
    """Construct `Wave110CudaRiemannianOptimizer` and enforce 15-param Wave 114 bucket parity."""
    opt = Wave110CudaRiemannianOptimizer(model, d_c=int(d_c), cfg=opt_cfg)
    apply_wave114_optimizer_bucket_parity(opt, gate_mode=gate_mode)
    return opt


def _build_w110_cuda_cfg(cfg: Stage3RunConfig, device: torch.device, win_sz: int, win_pat: str) -> Wave110CudaModelConfig:
    is_cuda = device.type == "cuda"
    return Wave110CudaModelConfig(
        d_c=S3_D_MODEL, n_heads=S3_NUM_HEADS, num_layers=S3_NUM_LAYERS, mlp_expansion=W110_CUDA_MLP_EXPANSION,
        max_seq_len=int(cfg.seq_len), bos_token_id=S3_BOS_TOKEN_ID, bfloat16_weights=is_cuda,
        resid_scale=1.0 / math.sqrt(float(S3_NUM_LAYERS)), rope_base=S3_PUREKET_ROPE_BASE,
        window_size=int(win_sz), window_pattern=str(win_pat), attn_mode=S3_PUREKET_ATTN_MODE,
        gamma_raw_init=float(W110_CUDA_GAMMA_RAW_INIT), skip_mode=S3_PUREKET_SKIP_MODE,
        mtp_weight=S3_PUREKET_MTP_WEIGHT, use_triton_attn=is_cuda, grad_checkpoint_blocks=False,
        readout_cfg=Wave110CudaReadoutConfig(
            d_model_ri=2 * S3_D_MODEL, vocab_size=S3_VALID_VOCAB_SIZE, vocab_pad=S3_PADDED_VOCAB_SIZE,
            tail_dim=S3_D_MODEL, head_vocab=W110_CUDA_A2_HEAD_VOCAB, num_clusters=W110_CUDA_A2_NUM_CLUSTERS,
            cluster_cap=W110_CUDA_A2_CLUSTER_CAP, enable_int8_ste=False,
        ),
    )


def _permute_fine_tensor(t: Tensor, old_c: Tensor, old_s: Tensor, new_c: Tensor, new_s: Tensor) -> Tensor:
    out = torch.zeros_like(t)
    out[new_c, new_s] = t[old_c, old_s]
    return out


def _apply_emeans_refresh_cuda(
    model: Wave110CudaQuantumGPT, tracker: Wave104SphericalEMeansTracker, opt: Wave110CudaRiemannianOptimizer, ema: Wave110CudaAsyncManifoldEma | None = None
) -> dict[str, Any]:
    new_cl, new_sl, new_mask, _s2t, metrics = tracker.compute_balanced_assignment()
    dev, v_head, v_valid, k_cl = model.readout.w_root.device, int(model.cfg.readout_cfg.head_vocab), int(model.cfg.readout_cfg.vocab_size), int(tracker.k_cl)
    with torch.no_grad():
        old_c, old_s = model.readout.aux_tok_cluster[v_head:v_valid].to(torch.long), model.readout.aux_tok_slot[v_head:v_valid].to(torch.long)
        new_c, new_s = torch.from_numpy(new_cl[v_head:v_valid]).to(device=dev, dtype=torch.long), torch.from_numpy(new_sl[v_head:v_valid]).to(device=dev, dtype=torch.long)
        model.readout.w_fine.data.copy_(_permute_fine_tensor(model.readout.w_fine.data, old_c, old_s, new_c, new_s))
        model.readout.povm_theta_fine.data.copy_(_permute_fine_tensor(model.readout.povm_theta_fine.data, old_c, old_s, new_c, new_s))
        model.readout.w_root.data[v_head : v_head + k_cl].copy_(torch.from_numpy(tracker.centroids.astype(np.float32)).to(device=dev, dtype=model.readout.w_root.dtype))
        model.readout.aux_tok_cluster.copy_(torch.from_numpy(new_cl).to(device=dev, dtype=torch.int32))
        model.readout.aux_tok_slot.copy_(torch.from_numpy(new_sl).to(device=dev, dtype=torch.int32))
        model.readout.aux_slot_mask.copy_(torch.from_numpy(new_mask).to(device=dev, dtype=torch.float32))
        for key in ("readout.w_fine", "readout.povm_theta_fine"):
            if key in opt.adam_m:
                opt.adam_m[key].copy_(_permute_fine_tensor(opt.adam_m[key], old_c, old_s, new_c, new_s))
                opt.adam_v[key].copy_(_permute_fine_tensor(opt.adam_v[key], old_c, old_s, new_c, new_s))
        if "readout.w_root" in opt.adam_m:
            opt.adam_m["readout.w_root"][v_head : v_head + k_cl].zero_()
            opt.adam_v["readout.w_root"][v_head : v_head + k_cl].zero_()
        if ema is not None:
            ema.flush()
            if ema.initialized:
                for key, t_val in (("readout.w_fine", model.readout.w_fine.data), ("readout.povm_theta_fine", model.readout.povm_theta_fine.data), ("readout.w_root", model.readout.w_root.data)):
                    if key in ema._lin:
                        ema._lin[key] = t_val.detach().float().cpu().numpy().copy()
    return {"max_cluster_fill": int(np.max(np.sum(new_mask > 0.0, axis=-1))), "tail_coverage": float(metrics.get("tail_coverage", 0.0))}


def _atomic_torch_save(blob: dict[str, Any], out_path: Path) -> Path:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(blob, str(tmp_p))
    tmp_p.replace(out_p)
    return out_p


def _run_with_ema_weights(model: Wave110CudaQuantumGPT, ema: Wave110CudaAsyncManifoldEma, fn: Callable[[], Any]) -> Any:
    if (not ema.initialized) or ema.pending_tokens > 0:
        ema.maybe_update(model, 0, force=True)
    ema_sd = ema.export_state_dict()
    param_map = dict(model.named_parameters())
    live_cpu: dict[str, Tensor] = {}
    try:
        with torch.no_grad():
            for k, v_ema in ema_sd.items():
                if k in param_map:
                    p = param_map[k]
                    live_cpu[k] = p.data.detach().cpu().clone()
                    p.data.copy_(v_ema.to(device=p.device, dtype=p.dtype))
        return fn()
    finally:
        with torch.no_grad():
            for k, v_live in live_cpu.items():
                p = param_map[k]
                p.data.copy_(v_live.to(device=p.device, dtype=p.dtype))


class Stage3ArmAdapter(Protocol):
    """Polymorphic Stage 3 arm adapter isolating Option 2.5 vs. Pure-Ket execution (Rule 3)."""

    arch_family: str

    def build_model_and_optimizer(self, cfg: Stage3RunConfig, device: torch.device) -> tuple[nn.Module, Any, dict[str, Any]]: ...
    def enable_compile(self, model: nn.Module) -> None: ...
    def train_step(self, model: nn.Module, opt: Any, batch_xy: tuple[Tensor, Tensor], lr_mult: float, step_ctx: dict[str, Any]) -> dict[str, Any]: ...
    def eval_rep64k(self, model: nn.Module, eval_pack: tuple[Tensor, Tensor], cfg: Stage3RunConfig) -> dict[str, Any]: ...
    def eval_official_10m(self, model: nn.Module, val_path: Path, cfg: Stage3RunConfig) -> dict[str, Any]: ...
    def collect_diagnostics(self, model: nn.Module, audit_xy: tuple[Tensor, Tensor]) -> dict[str, Any]: ...
    def save_checkpoint(self, model: nn.Module, path: Path, arm_state: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]: ...


class Option25ArmAdapter:
    """Adapter for `Option25PurifiedHighwayGPT` (`L=6, D=512, H=8, r=2|4`)."""

    arch_family: str = "option25_purified_highway"

    def build_model_and_optimizer(
        self, cfg: Stage3RunConfig, device: torch.device
    ) -> tuple[Option25PurifiedHighwayGPT, Option25RiemannianOptimizer, dict[str, Any]]:
        valid_fields = {f.name for f in dataclass_fields(Option25PurifiedHighwayConfig)}
        cfg_kw: dict[str, Any] = {
            "vocab_size": S3_PADDED_VOCAB_SIZE, "valid_vocab_size": S3_VALID_VOCAB_SIZE, "bos_token_id": S3_BOS_TOKEN_ID,
            "num_layers": S3_NUM_LAYERS, "d_model": S3_D_MODEL, "num_heads": S3_NUM_HEADS, "rank": int(cfg.rank),
            "max_seq_len": int(cfg.seq_len), "nonlinearity_mode": cfg.mode, "use_conv": bool(cfg.use_conv),
            "readout_slice_tokens": int(cfg.readout_slice_tokens), "use_grad_checkpoint": bool(cfg.use_grad_checkpoint),
        }
        if "grad_checkpoint_every" in valid_fields:
            cfg_kw["grad_checkpoint_every"] = int(cfg.grad_checkpoint_every)
        m_cfg = Option25PurifiedHighwayConfig(**cfg_kw)
        model = Option25PurifiedHighwayGPT(m_cfg).to(device)
        opt = build_option25_optimizer(model, Option25OptimizerConfig(muon_lr=cfg.resolved_muon_lr(), grad_clip_norm=S3_GRAD_CLIP))
        counts = model.count_params_breakdown()
        arm_state: dict[str, Any] = {
            "analytical_gf_per_tok": compute_option25_analytical_gf_per_tok(m_cfg, int(cfg.seq_len)),
            "param_counts": counts,
            "total_params_M": round(float(counts["total_params"]) / 1.0e6, 4),
            "active_params_M": round(float(counts["active_trunk_params"]) / 1.0e6, 4),
        }
        return model, opt, arm_state

    def enable_compile(self, model: nn.Module) -> None:
        assert isinstance(model, Option25PurifiedHighwayGPT)
        model.enable_compiled_blocks(dynamic=False)

    def train_step(
        self, model: nn.Module, opt: Any, batch_xy: tuple[Tensor, Tensor], lr_mult: float, step_ctx: dict[str, Any]
    ) -> dict[str, Any]:
        assert isinstance(model, Option25PurifiedHighwayGPT) and isinstance(opt, Option25RiemannianOptimizer)
        cfg, dev = step_ctx["cfg"], step_ctx["device"]
        xb_dev = batch_xy[0].to(device=dev, dtype=torch.long, non_blocking=True)
        yb_dev = batch_xy[1].to(device=dev, dtype=torch.long, non_blocking=True)
        model.train()
        model.invalidate_eval_cache()
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        mb, ga_n = int(cfg.micro_batch_size), int(cfg.grad_accum)
        w_ga = 1.0 / float(ga_n)
        for ga in range(ga_n):
            s0, s1 = ga * mb, (ga + 1) * mb
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                mb_loss, _ = model.forward_loss(xb_dev[s0:s1], yb_dev[s0:s1])
            (mb_loss * w_ga).backward()
            loss_acc = loss_acc + mb_loss.detach().float() * w_ga
        step_res = opt.step(lr_mult=float(lr_mult))
        return {"train_ce": float(loss_acc.item()), "skipped": bool(step_res.get("skipped", False))}

    def eval_rep64k(self, model: nn.Module, eval_pack: tuple[Tensor, Tensor], cfg: Stage3RunConfig) -> dict[str, Any]:
        assert isinstance(model, Option25PurifiedHighwayGPT)
        model.eval()
        model.prepare_eval_cache()
        return evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=cfg.seq_len, batch_size=cfg.eval_batch_size)

    def eval_official_10m(self, model: nn.Module, val_path: Path, cfg: Stage3RunConfig) -> dict[str, Any]:
        assert isinstance(model, Option25PurifiedHighwayGPT)
        model.eval()
        model.prepare_eval_cache()
        return evaluate_qubit_ensemble_shard0_validation(model, val_tokens=val_path, batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len)

    @torch.no_grad()
    def collect_diagnostics(self, model: nn.Module, audit_xy: tuple[Tensor, Tensor]) -> dict[str, Any]:
        assert isinstance(model, Option25PurifiedHighwayGPT)
        was_train = bool(model.training)
        model.eval()
        try:
            rows = model.get_layer_purity_and_eff_rank(audit_xy[0])
            tau_stats = model.get_attention_tau_range()
        finally:
            if was_train:
                model.train()
        fin = rows[-1]
        return {
            "layer_rows": rows,
            "layer_purities": {r["layer_name"]: round(float(r["mean_purity"]), 6) for r in rows},
            "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in rows},
            "layer_eff_ranks_vn": {r["layer_name"]: round(float(r["eff_rank_vn"]), 4) for r in rows},
            "final_mean_purity": round(float(fin["mean_purity"]), 6),
            "sharp_eff_rank": round(float(fin["eff_rank_vn"]), 4),
            "diffuse_eff_rank": round(float(fin["eff_rank_inv_purity"]), 4),
            "iso_err": round(max(float(r["max_frob_err"]) for r in rows), 8),
            "tau_range": tau_stats,
        }

    def save_checkpoint(self, model: nn.Module, path: Path, arm_state: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]:
        del arm_state
        assert isinstance(model, Option25PurifiedHighwayGPT)
        blob = {"arch": self.arch_family, "cfg": asdict(model.cfg), "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "meta": meta}
        return {"raw_ckpt": str(_atomic_torch_save(blob, path))}


class PureKetArmAdapter:
    """Adapter for `Wave114CudaQuantumGPT` (or `Wave110CudaQuantumGPT`) `6L x 512` baseline."""

    def __init__(self, arch: str) -> None:
        self.arch = str(arch)
        self.arch_family = f"{arch}_6l512"

    def build_model_and_optimizer(
        self, cfg: Stage3RunConfig, device: torch.device
    ) -> tuple[Wave110CudaQuantumGPT, Wave110CudaRiemannianOptimizer, dict[str, Any]]:
        sched_cfg = Wave109ScheduleConfig(schedule_mode="wsd_flat", batch_schedule_mode="wsd_flat", window_stages=parse_window_stages(cfg.window_stages))
        win_init, pat_init = resolve_wave109_window_stage(0.0, sched_cfg, 128, "3:1")
        w110_cfg = _build_w110_cuda_cfg(cfg, device, win_init, pat_init)
        fl_d = compute_wave109_analytical_flops_per_token(build_w109_jax_cfg(w110_cfg), int(cfg.seq_len), cfg.eff_batch_tokens())
        gf_per_tok = float(fl_d.get("model_flops_per_tok", fl_d.get("active_total_flops_per_tok", 0.62e9))) / 1.0e9

        if self.arch == "wave114_pure_ket":
            w114_cfg = Wave114CudaModelConfig(base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode="none", wy_mode="damped"), gate_mode="damped")
            model: Wave110CudaQuantumGPT = init_wave114_cuda_model(w114_cfg, seed=int(cfg.seed), device=device)
            gate_mode = "damped"
        else:
            model = init_wave110_cuda_model(w110_cfg, seed=int(cfg.seed), device=device)
            gate_mode = "legacy"

        opt_cfg = Wave110CudaOptimConfig(
            muon_lr=cfg.resolved_muon_lr(), adam_lr=S3_PUREKET_ADAM_LR, beta_lr=S3_PUREKET_BETA_LR, wd_mode="cautious",
            muon_wd=0.01, grad_clip_norm=S3_GRAD_CLIP, ema_horizon_tokens=S3_PUREKET_EMA_HORIZON_TOKENS, ema_update_every_tokens=S3_PUREKET_EMA_UPDATE_TOKENS,
        )
        opt = build_wave114_cuda_optimizer(model, S3_D_MODEL, opt_cfg, gate_mode=gate_mode)
        ema = Wave110CudaAsyncManifoldEma(horizon_tokens=S3_PUREKET_EMA_HORIZON_TOKENS, update_every_tokens=S3_PUREKET_EMA_UPDATE_TOKENS)
        tracker = Wave104SphericalEMeansTracker(Wave104EMeansConfig(
            vocab_size=S3_VALID_VOCAB_SIZE, head_vocab=w110_cfg.readout_cfg.head_vocab, num_clusters=w110_cfg.readout_cfg.num_clusters,
            cluster_cap=w110_cfg.readout_cfg.cluster_cap, d_model_ri=w110_cfg.readout_cfg.d_model_ri, assign_step=400, seed=int(cfg.seed),
        ))
        p_counts = compute_wave110_param_counts(model)
        arm_state: dict[str, Any] = {
            "sched_cfg": sched_cfg, "ema": ema, "tracker": tracker, "emeans_done": False,
            "refresh_done": float(cfg.emeans_refresh_tau) <= 0.0, "analytical_gf_per_tok": gf_per_tok,
            "param_counts": p_counts, "total_params_M": round(float(p_counts["total_params"]) / 1.0e6, 4),
            "active_params_M": round(float(p_counts["active_non_phase_params"]) / 1.0e6, 4),
        }
        return model, opt, arm_state

    def enable_compile(self, model: nn.Module) -> None:
        assert isinstance(model, Wave110CudaQuantumGPT)
        for blk_k in model.blocks:
            model.blocks[blk_k].compile(dynamic=False)

    def train_step(
        self, model: nn.Module, opt: Any, batch_xy: tuple[Tensor, Tensor], lr_mult: float, step_ctx: dict[str, Any]
    ) -> dict[str, Any]:
        assert isinstance(model, Wave110CudaQuantumGPT) and isinstance(opt, Wave110CudaRiemannianOptimizer)
        cfg, dev, st = step_ctx["cfg"], step_ctx["device"], step_ctx["arm_state"]
        tokens_seen, step_idx = int(step_ctx["tokens_seen"]), int(step_ctx["step_idx"])
        prog = min(1.0, float(tokens_seen) / float(max(1, int(cfg.target_tokens))))
        win_now, pat_now = resolve_wave109_window_stage(prog, st["sched_cfg"], 128, "3:1")
        if win_now != model.cfg.window_size or pat_now != model.cfg.window_pattern:
            model.cfg = replace(model.cfg, window_size=win_now, window_pattern=pat_now)

        beta_m = compute_pureket_beta_mult(tokens_seen)
        need_ref = (not st["refresh_done"]) and (prog >= max(0.05, float(cfg.emeans_refresh_tau) - 0.05))
        need_track = ((not st["emeans_done"]) or need_ref) and ((step_idx - 1) % 4 == 0)

        model.train()
        opt.zero_grad()
        ro_orig = model.readout.prepare_step_weights(torch.bfloat16 if dev.type == "cuda" else torch.float32, use_ste=False)
        ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
        xb_cpu, yb_cpu = batch_xy
        mb, ga_n, loss_sum = int(cfg.micro_batch_size), int(cfg.grad_accum), 0.0
        for ga in range(ga_n):
            s0, s1 = ga * mb, (ga + 1) * mb
            xm = xb_cpu[s0:s1].to(device=dev, dtype=torch.long, non_blocking=True)
            ym = yb_cpu[s0:s1].to(device=dev, dtype=torch.long, non_blocking=True)
            want_aux = need_track and (ga == 0)
            res = model.forward_loss(xm, ym, False, want_aux, ro_leaf)
            if want_aux:
                loss_m, xc_m = res
                st["tracker"].update_from_batch(xc_m.float().cpu().numpy(), yb_cpu[s0:s1].numpy(), step_idx - 1)
            else:
                loss_m = res
            (loss_m / float(ga_n)).backward()
            loss_sum += float(loss_m.detach().item()) / float(ga_n)
        ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
        ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
        if ro_vals:
            torch.autograd.backward(ro_vals, ro_grads)
        step_res = opt.step(lr_mult=float(lr_mult), beta_mult=beta_m)

        new_tokens = tokens_seen + cfg.eff_batch_tokens()
        st["ema"].maybe_update(model, cfg.eff_batch_tokens())
        if (not st["emeans_done"]) and new_tokens >= S3_PUREKET_EMEANS_ASSIGN_TOKENS:
            _apply_emeans_refresh_cuda(model, st["tracker"], opt, st["ema"])
            st["emeans_done"] = True
        if st["emeans_done"] and (not st["refresh_done"]) and prog >= float(cfg.emeans_refresh_tau):
            _apply_emeans_refresh_cuda(model, st["tracker"], opt, st["ema"])
            st["refresh_done"] = True
        return {"train_ce": loss_sum, "skipped": bool(step_res.get("skipped", False))}

    def eval_rep64k(self, model: nn.Module, eval_pack: tuple[Tensor, Tensor], cfg: Stage3RunConfig) -> dict[str, Any]:
        del eval_pack
        assert isinstance(model, Wave110CudaQuantumGPT)
        was_train = bool(model.training)
        model.eval()
        try:
            pre_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
            raw = evaluate_rep64k_cuda(model, pre_ro, cfg.seq_len, cfg.eval_batch_size)
        finally:
            if was_train:
                model.train()
        return {"val_ce": float(raw["ce"]), "val_ppl": float(raw["ppl"]), "top1_acc": float(raw["top1"]), "eval_tokens": float(raw["tokens"]), "eval_wall_s": float(raw["wall_s"]), "eval_tok_per_s": float(raw["tok_per_s"])}

    def eval_official_10m(self, model: nn.Module, val_path: Path, cfg: Stage3RunConfig) -> dict[str, Any]:
        assert isinstance(model, Wave110CudaQuantumGPT)
        was_train = bool(model.training)
        model.eval()
        try:
            if next(model.parameters()).is_cuda:
                torch.cuda.empty_cache()
            pre_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
            raw = evaluate_official_10m_cuda(model, pre_ro, CudaEvalConfig(val_path=val_path, batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len))
        finally:
            if was_train:
                model.train()
        return {"val_ce": float(raw["ce"]), "val_ppl": float(raw["ppl"]), "top1_acc": float(raw["top1"]), "eval_tokens": float(raw["tokens"]), "eval_wall_s": float(raw["wall_s"]), "eval_tok_per_s": float(raw["tok_per_s"])}

    @torch.no_grad()
    def collect_diagnostics(self, model: nn.Module, audit_xy: tuple[Tensor, Tensor]) -> dict[str, Any]:
        del model, audit_xy
        return {"layer_rows": [], "layer_purities": {}, "layer_eff_ranks_inv": {}, "layer_eff_ranks_vn": {}, "final_mean_purity": 0.0, "sharp_eff_rank": 0.0, "diffuse_eff_rank": 0.0, "iso_err": 0.0, "tau_range": {"min_tau": 0.0, "max_tau": 0.0, "mean_tau": 0.0}}

    def _export_blob(self, model: Wave110CudaQuantumGPT, meta: dict[str, Any]) -> dict[str, Any]:
        cfg_dict = asdict(model.cfg)
        if isinstance(model, Wave114CudaQuantumGPT):
            cfg_dict.update({"entangler_mode": model.w114_cfg.base.entangler_mode, "wy_mode": model.w114_cfg.base.wy_mode, "gate_mode": model.w114_cfg.gate_mode})
            arch_str = f"wave114_cuda_{model.cfg.readout_cfg.readout_mode}"
        else:
            arch_str = f"wave110_cuda_{model.cfg.readout_cfg.readout_mode}"
        return {"arch": arch_str, "cfg": cfg_dict, "state_dict": model.export_compatible_state_dict(strip_mtp=True), "meta": meta}

    def save_checkpoint(self, model: nn.Module, path: Path, arm_state: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]:
        assert isinstance(model, Wave110CudaQuantumGPT)
        out = {"raw_ckpt": str(_atomic_torch_save(self._export_blob(model, meta), path))}
        ema: Wave110CudaAsyncManifoldEma | None = arm_state.get("ema")
        if ema is not None:
            ema_path = path.with_name(f"{path.stem}_ema{path.suffix}")
            out["ema_ckpt"] = str(_run_with_ema_weights(model, ema, lambda: _atomic_torch_save(self._export_blob(model, {**meta, "ema": True}), ema_path)))
        return out


def resolve_stage3_adapter(arch: str) -> Stage3ArmAdapter:
    """Resolve polymorphic `Stage3ArmAdapter` from `--arch` (`Rule 3`)."""
    if str(arch) == "option25":
        return Option25ArmAdapter()
    if str(arch) in ("wave114_pure_ket", "wave110_pure_ket"):
        return PureKetArmAdapter(str(arch))
    raise ValueError(f"Unsupported Stage 3 arch={arch!r}")


def _build_eval_payload(rep: dict[str, Any], diag: dict[str, Any], tokens_m: float, tok_per_s: float) -> dict[str, Any]:
    return {
        **rep, "tokens_M": round(float(tokens_m), 4), "tok_per_s": round(float(tok_per_s), 1),
        "sharp_eff_rank": diag["sharp_eff_rank"], "diffuse_eff_rank": diag["diffuse_eff_rank"], "iso_err": diag["iso_err"],
        "mean_purity_final": diag["final_mean_purity"], "layer_purities": diag["layer_purities"],
        "layer_eff_ranks_inv": diag["layer_eff_ranks_inv"], "layer_eff_ranks_vn": diag["layer_eff_ranks_vn"],
        "tau_range": diag["tau_range"], "eval_scope": "screening_65k",
    }


def _run_checkpoint_bundle(
    adapter: Stage3ArmAdapter, model: nn.Module, arm_state: dict[str, Any], cfg: Stage3RunConfig, ctx: dict[str, Any]
) -> dict[str, Any]:
    tag, step, tokens_seen, steady_avg = ctx["tag"], int(ctx["step"]), int(ctx["tokens_seen"]), float(ctx["steady_avg"])
    tokens_m, val_path, eval_pack, audit_xy, logger = float(tokens_seen) / 1.0e6, ctx["val_path"], ctx["eval_pack"], ctx["audit_xy"], ctx["logger"]
    ckpts = adapter.save_checkpoint(model, cfg.ckpt_dir / f"{cfg.resolved_run_key()}_{tag}.pt", arm_state, {"step": step, "tokens_seen": tokens_seen, "tag": tag})
    rep = adapter.eval_rep64k(model, eval_pack, cfg)
    diag = adapter.collect_diagnostics(model, audit_xy)
    logger.log_eval(step, _build_eval_payload(rep, diag, tokens_m, steady_avg))

    off = None
    if bool(ctx["run_official"]) and (not cfg.skip_official_10m):
        off = adapter.eval_official_10m(model, val_path, cfg)
        logger.log_official_shard0(step, {**off, "tokens_M": round(tokens_m, 4), "tag": tag})

    ema_res: dict[str, Any] | None = None
    if bool(ctx["run_official"]) and isinstance(adapter, PureKetArmAdapter) and arm_state.get("ema") is not None:
        assert isinstance(model, Wave110CudaQuantumGPT)
        ema_res = _run_with_ema_weights(model, arm_state["ema"], lambda: {
            "rep64k": adapter.eval_rep64k(model, eval_pack, cfg),
            "official_10m": None if cfg.skip_official_10m else adapter.eval_official_10m(model, val_path, cfg),
        })
        logger.log_eval(step, {**ema_res["rep64k"], "tokens_M": round(tokens_m, 4), "tok_per_s": round(steady_avg, 1), "eval_scope": f"screening_65k_ema_{tag}"})
        if ema_res["official_10m"] is not None:
            logger.log_official_shard0(step, {**ema_res["official_10m"], "tokens_M": round(tokens_m, 4), "tag": f"{tag}_ema"})
    return {"tag": tag, "step": step, "tokens_seen": tokens_seen, "train_wall_s": round(float(ctx["train_wall_s"]), 2), "ckpts": ckpts, "rep64k": rep, "official_10m": off, "ema": ema_res, "diagnostics": diag}


def _create_stage3_logger(cfg: Stage3RunConfig, adapter: Stage3ArmAdapter, arm_state: dict[str, Any], dev: torch.device) -> StandardizedExperimentLogger:
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    arch_sum = f"{cfg.arch}(6Lx512, r={cfg.rank}, mode={cfg.mode}, conv={cfg.use_conv})" if cfg.arch == "option25" else f"{cfg.arch}(6Lx512, su2_cayley, damped_wy_gate, mtp=0.20)"
    intent = ExperimentIntentSpec(
        run_key=cfg.resolved_run_key(), wave_id=S3_WAVE_ID, plan_id=S3_PLAN_ID, task_domain=S3_TASK_DOMAIN,
        hypothesis_intent=f"M4 matched 50M-token FineWeb T={cfg.seq_len} warmup+stable no-decay run: arch={cfg.arch}, mode={cfg.mode}, rank={cfg.rank}.",
        architecture_summary=arch_sum, hardware_budget=f"{hw_name} (RTX 3090 {S3_RTX3090_PEAK_BF16_TF:.1f} TF)",
        arch_family=adapter.arch_family, batch_size=cfg.eff_batch_seqs(), seq_len=int(cfg.seq_len), total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 4), params_M=float(arm_state["total_params_M"]),
        active_dense_params_M=float(arm_state["active_params_M"]), embed_dim=S3_D_MODEL, num_layers=S3_NUM_LAYERS, schedule="warmup_stable_nodecay",
    )
    return StandardizedExperimentLogger(intent)


def run_stage3_training(cfg: Stage3RunConfig, val_path: Path = DEFAULT_FINEWEB_VAL_PATH) -> dict[str, Any]:
    """Execute one M4 Stage 3 FineWeb run with strict Step-0 zero-data-peek legality."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    adapter = resolve_stage3_adapter(cfg.arch)
    model, opt, arm_state = adapter.build_model_and_optimizer(cfg, dev)
    logger = _create_stage3_logger(cfg, adapter, arm_state, dev)
    run_key = cfg.resolved_run_key()

    try:
        with _TrainingShardReadSpy() as spy:
            eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
            audit_n = min(2, int(eval_pack[0].size(0)))
            audit_xy = (eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long), eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long))
            step0_rep = adapter.eval_rep64k(model, eval_pack, cfg)
            step0_diag = adapter.collect_diagnostics(model, audit_xy)
            logger.log_eval(0, _build_eval_payload(step0_rep, step0_diag, tokens_m=0.0, tok_per_s=0.0))
            if cfg.compile_blocks and dev.type == "cuda":
                adapter.enable_compile(model)
            step0_off = None
            if cfg.step0_official_10m and (not cfg.skip_official_10m):
                step0_off = adapter.eval_official_10m(model, val_path, cfg)
                logger.log_official_shard0(0, {**step0_off, "tokens_M": 0.0, "tag": "step0"})
        if spy.violations:
            raise RuntimeError(f"Step-0 training-shard read violations detected: {spy.violations}")
        print(f"[{run_key}] Step 0 Rep64K CE={step0_rep['val_ce']:.4f} " + (f"Off10M={step0_off['val_ce']:.4f} " if step0_off else "") + "spy_violations=0", flush=True)

        train_shards = discover_fineweb_train_shards(max_shards=cfg.num_shards)
        streamer = BOSAlignedMultiShardStreamer(shard_paths=train_shards, packing_mode="bos_aligned_100pct", max_streams=max(64, cfg.eff_batch_seqs()))

        total_steps, warmup_steps = cfg.total_steps(), cfg.warmup_steps()
        eff_batch_seqs, eff_batch_tokens = cfg.eff_batch_seqs(), cfg.eff_batch_tokens()
        wall_targets, wall_idx = cfg.wall_clock_checkpoints, 0
        next_eval_tokens = cfg.eval_every_tokens if cfg.eval_every_tokens > 0 else 0
        tokens_seen, step_idx, train_wall_s, steady_tokens, steady_wall_s, skipped_steps = 0, 0, 0.0, 0, 0.0, 0
        token50m_bundle: dict[str, Any] | None = None
        wall_bundles: list[dict[str, Any]] = []
        last_rep, last_diag = step0_rep, step0_diag

        while True:
            done_tokens = tokens_seen >= int(cfg.target_tokens)
            done_wall = (float(cfg.continue_to_wall_s) <= 0.0) or (train_wall_s >= float(cfg.continue_to_wall_s))
            if (done_tokens and done_wall) or (int(cfg.max_steps) > 0 and step_idx >= int(cfg.max_steps)):
                break
            step_idx += 1
            lr_mult = compute_warmup_stable_lr_mult(step_idx, total_steps, warmup_steps)
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(step_idx=step_idx - 1, batch_size=eff_batch_seqs, seq_len=cfg.seq_len, device=torch.device("cpu"))
            t0 = time.perf_counter()
            step_res = adapter.train_step(model, opt, (xb_cpu, yb_cpu), lr_mult, {"cfg": cfg, "device": dev, "tokens_seen": tokens_seen, "step_idx": step_idx, "arm_state": arm_state})
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_step = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_step
            tokens_seen += eff_batch_tokens
            if step_res["skipped"]:
                skipped_steps += 1
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS or int(cfg.max_steps) in (1, 2):
                steady_tokens += eff_batch_tokens
                steady_wall_s += dt_step

            step_tps = float(eff_batch_tokens) / dt_step
            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else step_tps
            tokens_m = float(tokens_seen) / 1.0e6
            if step_idx == 1 or (step_idx % max(1, int(cfg.log_every)) == 0):
                logger.log_step(step=step_idx, train_ce=float(step_res["train_ce"]), tok_per_s=step_tps, lr_mult=lr_mult, tokens_M=tokens_m)

            if next_eval_tokens > 0 and tokens_seen >= next_eval_tokens:
                last_rep = adapter.eval_rep64k(model, eval_pack, cfg)
                last_diag = adapter.collect_diagnostics(model, audit_xy)
                logger.log_eval(step_idx, _build_eval_payload(last_rep, last_diag, tokens_m, steady_avg))
                print(f"[{run_key}] step={step_idx} tok={tokens_m:.2f}M Rep64K={last_rep['val_ce']:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s", flush=True)
                while next_eval_tokens <= tokens_seen:
                    next_eval_tokens += int(cfg.eval_every_tokens)

            base_ctx = {"step": step_idx, "tokens_seen": tokens_seen, "train_wall_s": train_wall_s, "steady_avg": steady_avg, "val_path": val_path, "eval_pack": eval_pack, "audit_xy": audit_xy, "logger": logger}
            while wall_idx < len(wall_targets) and train_wall_s >= wall_targets[wall_idx]:
                wb = _run_checkpoint_bundle(adapter, model, arm_state, cfg, {**base_ctx, "tag": f"wall{int(round(wall_targets[wall_idx]))}s", "run_official": False})
                last_rep, last_diag = wb["rep64k"], wb["diagnostics"]
                wall_bundles.append(wb)
                wall_idx += 1

            if token50m_bundle is None and tokens_seen >= int(cfg.target_tokens):
                token50m_bundle = _run_checkpoint_bundle(adapter, model, arm_state, cfg, {**base_ctx, "tag": f"tok{int(round(tokens_m))}M", "run_official": True})
                last_rep, last_diag = token50m_bundle["rep64k"], token50m_bundle["diagnostics"]

        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
        final_bundle = token50m_bundle
        if final_bundle is None or tokens_seen > int(final_bundle["tokens_seen"]):
            final_bundle = _run_checkpoint_bundle(adapter, model, arm_state, cfg, {"tag": "final", "step": step_idx, "tokens_seen": tokens_seen, "train_wall_s": train_wall_s, "steady_avg": steady_tok_s, "val_path": val_path, "eval_pack": eval_pack, "audit_xy": audit_xy, "logger": logger, "run_official": True})
            last_rep, last_diag = final_bundle["rep64k"], final_bundle["diagnostics"]

        int8_delta: float | None = None
        if isinstance(model, Wave110CudaQuantumGPT):
            sl_t = min(int(cfg.seq_len), S3_INT8_SLICE_SEQ)
            int8_delta = float(measure_wave110_cuda_int8_reload_delta(model, eval_pack[0][:1, :sl_t].to(device=dev, dtype=torch.long), eval_pack[1][:1, :sl_t].to(device=dev, dtype=torch.long))["int8_reload_max_delta"])

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        gf_per_tok = float(arm_state["analytical_gf_per_tok"])
        achieved_tf = steady_tok_s * gf_per_tok / 1000.0
        summary = {
            "run_key": run_key, "arch": cfg.arch, "mode": cfg.mode, "rank": int(cfg.rank), "steps": step_idx,
            "tokens_seen": tokens_seen, "train_wall_s": round(train_wall_s, 2), "steady_tok_per_s": round(steady_tok_s, 2),
            "analytical_gf_per_tok": round(gf_per_tok, 6), "achieved_tflops": round(achieved_tf, 3),
            "mfu_71_0_3xfwd_pct": round(100.0 * achieved_tf / S3_RTX3090_PEAK_BF16_TF, 3),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3), "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": arm_state["param_counts"], "skipped_steps": skipped_steps,
            "step0_rep64k_ce": step0_rep["val_ce"], "step0_official_10m_ce": step0_off["val_ce"] if step0_off else None,
            "final_rep64k_ce": last_rep["val_ce"], "final_official_10m": final_bundle["official_10m"],
            "token50m_checkpoint": token50m_bundle, "wall_checkpoints": wall_bundles, "diagnostics": last_diag,
            "int8_reload_max_delta": int8_delta, "zero_data_peek_verified": True,
        }
        logger.finalize(extra_summary=summary)
        return summary
    finally:
        if arm_state.get("ema") is not None:
            arm_state["ema"].close()


def evaluate_saved_checkpoints(ckpt_paths: list[Path], cfg: Stage3RunConfig, val_path: Path = DEFAULT_FINEWEB_VAL_PATH) -> list[dict[str, Any]]:
    """Post-run Official `10.49M` + `Rep64K` evaluation of saved Stage 3 `.pt` checkpoints."""
    dev = torch.device(cfg.device)
    rows: list[dict[str, Any]] = []
    with _TrainingShardReadSpy() as spy:
        eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
        audit_n = min(2, int(eval_pack[0].size(0)))
        audit_xy = (eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long), eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long))
        for ckpt_p in ckpt_paths:
            blob = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            arch_tag = str(blob.get("arch", ""))
            if arch_tag == "option25_purified_highway":
                adapter: Stage3ArmAdapter = Option25ArmAdapter()
                valid_f = {f.name for f in dataclass_fields(Option25PurifiedHighwayConfig)}
                raw_cfg = {k: v for k, v in dict(blob["cfg"]).items() if k in valid_f}
                model: nn.Module = Option25PurifiedHighwayGPT(Option25PurifiedHighwayConfig(**raw_cfg)).to(dev)
                model.load_state_dict(blob["state_dict"], strict=True)
                if cfg.compile_blocks and dev.type == "cuda":
                    adapter.enable_compile(model)
                int8_d = None
            else:
                adapter = PureKetArmAdapter("wave114_pure_ket")
                model, _ = load_wave114_cuda_checkpoint(ckpt_p, device=dev, fp32=(dev.type == "cpu"), use_triton=(dev.type == "cuda"), grad_checkpoint=False)
                sl_t = min(int(cfg.seq_len), S3_INT8_SLICE_SEQ)
                int8_d = float(measure_wave110_cuda_int8_reload_delta(model, eval_pack[0][:1, :sl_t].to(device=dev, dtype=torch.long), eval_pack[1][:1, :sl_t].to(device=dev, dtype=torch.long))["int8_reload_max_delta"])
            rep = adapter.eval_rep64k(model, eval_pack, cfg)
            diag = adapter.collect_diagnostics(model, audit_xy)
            off = None if cfg.skip_official_10m else adapter.eval_official_10m(model, val_path, cfg)
            rows.append({"ckpt_path": str(ckpt_p), "arch": arch_tag, "meta": blob.get("meta", {}), "rep64k": rep, "official_10m": off, "diagnostics": diag, "int8_reload_max_delta": int8_d})
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    if spy.violations:
        raise RuntimeError(f"Eval-ckpt training-shard read violations: {spy.violations}")
    return rows


def render_stage3_summary_md(summary: dict[str, Any]) -> str:
    """Render compact Markdown report for M4 Stage 3 run."""
    off, diag = summary.get("final_official_10m") or {}, summary.get("diagnostics") or {}
    tau = diag.get("tau_range") or {}
    return "\n".join([
        f"# M4 Stage 3 FineWeb Summary — `{summary['run_key']}`",
        "",
        f"- **Arch**: `{summary['arch']}` | **Mode**: `{summary['mode']}` | **Rank**: `{summary['rank']}`",
        f"- **Tokens**: `{summary['tokens_seen']:,}` (`{summary['steps']}` steps) | **Train Wall**: `{summary['train_wall_s']}s`",
        f"- **Speed**: `{summary['steady_tok_per_s']:,.1f} tok/s` | **MFU (71.0 TF, 3xfwd)**: `{summary['mfu_71_0_3xfwd_pct']:.2f}%` | **Peak VRAM**: `{summary['peak_vram_gb']:.3f} GB` (`{summary['peak_vram_gib']:.3f} GiB`)",
        f"- **Step-0 Rep64K CE**: `{summary['step0_rep64k_ce']:.4f}` | **Final Rep64K CE**: `{summary['final_rep64k_ce']:.4f}`",
        f"- **Official 10.49M Val CE**: `{off.get('val_ce', 'n/a')}` | **PPL**: `{off.get('val_ppl', 'n/a')}` | **Top-1**: `{off.get('top1_acc', 'n/a')}%`",
        f"- **EffRank (`1/Tr(rho^2)` / `exp(S)`)**: `{diag.get('diffuse_eff_rank', 0.0):.2f} / {diag.get('sharp_eff_rank', 0.0):.2f}` | **tau_h**: `[{tau.get('min_tau', 0.0):.4f}, {tau.get('max_tau', 0.0):.4f}]` (mean `{tau.get('mean_tau', 0.0):.4f}`)",
        "",
    ])


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Stage 3 CLI parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=str, default="option25", choices=S3_VALID_ARCHES)
    p.add_argument("--mode", type=str, default="pure_quantum", choices=S3_VALID_MODES)
    p.add_argument("--rank", type=int, default=S3_OPT25_DEFAULT_RANK, choices=(2, 4))
    p.add_argument("--no-conv", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--grad-checkpoint-every", type=int, default=S3_OPT25_GRAD_CKPT_EVERY)
    p.add_argument("--readout-slice-tokens", type=int, default=S3_OPT25_READOUT_SLICE_TOKENS)
    p.add_argument("--target-tokens", type=int, default=S3_TARGET_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=S3_MICRO_BATCH)
    p.add_argument("--grad-accum", type=int, default=S3_GRAD_ACCUM)
    p.add_argument("--eval-batch-size", type=int, default=S3_EVAL_BATCH_SIZE)
    p.add_argument("--seq-len", type=int, default=S3_SEQ_LEN)
    p.add_argument("--eval-every-tokens", type=int, default=S3_EVAL_EVERY_TOKENS)
    p.add_argument("--log-every", type=int, default=S3_LOG_EVERY_STEPS)
    p.add_argument("--num-shards", type=int, default=S3_NUM_SHARDS_DEFAULT)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--step0-official-10m", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-official-10m", action="store_true")
    p.add_argument("--wall-clock-checkpoints", type=str, default="")
    p.add_argument("--continue-to-wall-s", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--emeans-refresh-tau", type=float, default=S3_PUREKET_EMEANS_REFRESH_TAU)
    p.add_argument("--window-stages", type=str, default=S3_PUREKET_WINDOW_STAGES)
    p.add_argument("--seed", type=int, default=S3_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--ckpt-dir", type=Path, default=S3_CKPT_DIR_DEFAULT)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval-ckpt", nargs="*", type=Path, default=[])
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--summary-md", type=Path, default=None)
    return p


def build_config_from_args(args: argparse.Namespace) -> Stage3RunConfig:
    """Construct validated `Stage3RunConfig` from parsed CLI arguments."""
    return Stage3RunConfig(
        arch=str(args.arch), mode=args.mode, rank=int(args.rank), use_conv=not bool(args.no_conv),
        use_grad_checkpoint=not bool(args.no_grad_checkpoint), grad_checkpoint_every=int(args.grad_checkpoint_every),
        readout_slice_tokens=int(args.readout_slice_tokens), target_tokens=int(args.target_tokens),
        micro_batch_size=int(args.micro_batch_size), grad_accum=int(args.grad_accum),
        eval_batch_size=int(args.eval_batch_size), seq_len=int(args.seq_len),
        eval_every_tokens=int(args.eval_every_tokens), log_every=int(args.log_every),
        num_shards=int(args.num_shards), compile_blocks=not bool(args.no_compile),
        step0_official_10m=bool(args.step0_official_10m), skip_official_10m=bool(args.skip_official_10m),
        wall_clock_checkpoints=parse_wall_clock_checkpoints(str(args.wall_clock_checkpoints)),
        continue_to_wall_s=float(args.continue_to_wall_s), max_steps=int(args.max_steps),
        muon_lr=float(args.muon_lr) if args.muon_lr is not None else None,
        emeans_refresh_tau=float(args.emeans_refresh_tau), window_stages=str(args.window_stages),
        seed=int(args.seed), run_key=str(args.run_key), ckpt_dir=Path(args.ckpt_dir), device=str(args.device),
    )


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for M4 Stage 3 FineWeb comparison and checkpoint evaluation."""
    args = build_arg_parser().parse_args(argv)
    cfg = build_config_from_args(args)
    run_key = cfg.resolved_run_key()
    json_out = Path(args.summary_json) if args.summary_json else (REPO_ROOT / ".cache" / f"option25_stage3_{run_key}.json")
    md_out = Path(args.summary_md) if args.summary_md else (REPO_ROOT / ".cache" / f"option25_stage3_{run_key}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_ckpt:
        eval_rows = evaluate_saved_checkpoints([Path(p) for p in args.eval_ckpt], cfg)
        payload = {"mode": "eval_ckpt", "checkpoints": eval_rows}
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    summary = run_stage3_training(cfg)
    md_text = render_stage3_summary_md(summary)
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
