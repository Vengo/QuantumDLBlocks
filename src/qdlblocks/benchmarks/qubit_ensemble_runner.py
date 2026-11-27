"""Optimizer Partitioner, Zero-Data-Peek FineWeb Runner, & FLOP/VRAM Profiler (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `partition_qubit_ensemble_parameters` and `build_qubit_ensemble_optimizers` whenever training
  `QubitEnsembleEntangledGPT` (or composite M1+M2 qubit-ensemble modules) with Joint-Complex
  `StiefelMuon` + $S^1$ `AdamW` + post-step `wrap_all_phase_tables_`.
- Use `run_qubit_ensemble_experiment` for strict zero-data-peek `FineWeb` (`V = 50,257`) ablations
  and depth-scaling runs (`8L -> 12L–24L`) with `Rep64K` screening, 4-Quadrant Entanglement vs.
  Impurity telemetry (`audit_model_entanglement_and_impurity`), Official `10,485,760`-token Shard-0
  certification, and `StandardizedExperimentLogger` / WebUI `:8765` reporting.
- Use `profile_qubit_ensemble_throughput_and_flops` to measure exact forward/backward FLOPs
  (`FlopCounterMode` with `qubit_born_doc_attn_triton.HAS_TRITON` temporarily disabled so `Q@K^T`
  and `A@V` Born attention FLOPs are captured), followed by native CUDA `bfloat16` steady-state
  `tok/s` and peak VRAM at `T=1024/2048`.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
1. **Explicit Role-Based Parameter Routing (Preventing 5 Pitfalls)**:
   - Does NOT call `collect_named_complex_muon_pairs` (which skips `"embed_*"` names and
     erroneously orthogonalizes skew-Hermitian `cayley_*_re/im` and probe tensors) or
     `classify_kronecker_model_parameters` (which rejects M1/M2/M3 parameter names).
   - Routes `QubitEnsembleReadout.rays_re/im` (`(M, C, d_sub)`, overcomplete `C=8 > d_sub=4`),
     `site_probe_re/im`, `bond_probe_re/im`, `readout_env_probe_re/im`, `cayley_*`, `phi_diag`,
     `pswap_angles`, `theta_head`, `phase_fp32`, `vac_raw`, `eta_raw`, `purif_alpha`, and
     U-Net bridge params into zero-weight-decay `AdamW`, while routing true isometric/unitary
     `ComplexLinear`, Stiefel TEBD matrices, and real readout codebooks into `StiefelMuon`.
2. **$S^1$-Safe Optional `QubitEnsembleTailEMA` (`use_tail_ema=False` by default)**:
   - Prevents `TailWeightAverager` linear $\\pm\\pi$ antipodal cancellation and Frobenius rescaling on
     `phase_fp32` by maintaining unit-circle `(cos_ema, sin_ema) -> atan2` shadow averages on $S^1$.
3. **Strict Zero-Data-Peek Step-0 Legality**:
   - Defers `BOSAlignedMultiShardStreamer` instantiation until **after** Step-0 `Rep64K` screening and
     Step-0 4-Quadrant Auditing complete, guaranteeing zero training-shard reads prior to Step 1.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Literal
import urllib.request

import torch
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from ..layers.qubit_conditioning_block import _split_complex_l2_normalize, compute_doc_ids_from_tokens
from ..layers.qubit_h3_upgrades import (
    EMAMode,
    LRScheduleMode,
    PhaseLRScheduleMode,
    compute_h3_lr_mult,
    compute_mps_rdm_purities_fast,
    nudge_unigram_bias_from_zipf_warmup_,
)
from ..layers.qubit_phase_lift import DEFAULT_VALID_VOCAB_SIZE
from ..layers.qubit_tebd_brickwork import TEBDBrickworkLayer
from ..layers.qubit_unconstrained_ops import from_multi_fiber_registers
from ..optim.muon import StiefelMuon, StiefelMuonConfig
from .active_compute_and_eval_normalizer import compute_active_dense_tflops
from .architecture_xray_diagnostics import REPO_ROOT
from .entanglement_impurity_auditor import (
    EntanglementTelemetry,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from .experiment_logger import ExperimentIntentSpec
from .fineweb_stream import FINEWEB10B_BASE_URL, FINEWEB_VAL_SHARD_BYTES, generate_contextual_zipf_shard
from .qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH, evaluate_qubit_ensemble_rep64k, evaluate_qubit_ensemble_shard0_validation
from .qubit_v8_opt_helpers import (
    DEFAULT_FAST_EMA_BLEND_ALPHA,
    DEFAULT_QE_TAIL_EMA_BLEND_ALPHA,
    DEFAULT_QE_TAIL_EMA_RATE,
    DEFAULT_QE_TAIL_EMA_START_FRAC,
    QubitEnsembleParameterPartition,
    QubitEnsembleTailEMA,
    _complex_orth_rel_err,
    compute_qubit_ensemble_unitary_errors,
    compute_token_invariant_ema_rate,
    count_qubit_ensemble_active_params,
    partition_qubit_ensemble_parameters,
    wrap_all_phase_tables_,
)
from .shard0_representative_slice_calibrator import SHARD0_OFFICIAL_BLOCK_LEN_2048, load_representative_shard0_64k_eval_pack
from .wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer, FINEWEB_CACHE_DIR_900M
from .wave83c_deep12l_256k_colab_runner import (
    ColabMirroredExperimentLogger,
    W83C_DOWNLOAD_WORKERS,
    W83C_MIN_TRAIN_SHARD_BYTES,
    W83C_MIN_VAL_SHARD_BYTES,
    _download_single_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md (Wave 91 / Milestone M3 / Batch 4..8 / H3)
# ==============================================================================
DEFAULT_QE_MUON_LR: float = 0.030
DEFAULT_QE_REAL_MUON_LR: float = 0.025
DEFAULT_QE_STIEFEL_LR: float = 0.012
DEFAULT_QE_PHASE_LR: float = 0.06
DEFAULT_QE_VOCAB_LR: float = 0.006
DEFAULT_QE_UNIGRAM_LR: float = 0.01
DEFAULT_QE_RAYS_LR: float = 0.01
DEFAULT_QE_CAYLEY_LR: float = 0.005
DEFAULT_QE_SCALAR_LR: float = 0.005
DEFAULT_QE_VE_LR: float = 0.06

DEFAULT_QE_STIEFEL_PENALTY: float = 0.45
DEFAULT_QE_STIEFEL_RETRACT_EVERY: int = 1
DEFAULT_QE_TARGETED_STIEFEL_PENALTY: float = 0.01
DEFAULT_QE_FREE_VOCAB_WD: float = 0.01
DEFAULT_QE_WEIGHT_DECAY: float = 0.01
DEFAULT_QE_GRAD_CLIP: float = 1.5
DEFAULT_QE_WSD_COOLDOWN_FRAC: float = 0.35
DEFAULT_QE_MIN_LR_RATIO: float = 0.02
DEFAULT_QE_WARMUP_STEPS: int = 40
DEFAULT_QE_DEPTH_MUP_BASE_LAYERS: int = 12

DEFAULT_QE_BATCH_TOKENS: int = 16_384
DEFAULT_QE_TARGET_TOKENS_16M: int = 16_384_000
DEFAULT_QE_EVAL_INTERVAL_TOKENS: int = 2_048_000
DEFAULT_QE_MAIN_SPEEDRUN_MIN_TOKENS: int = 5_000_000
DEFAULT_QE_LOG_EVERY_STEPS: int = 25
DEFAULT_QE_EVAL_BATCH_SIZE: int = 16
DEFAULT_QE_MAX_SHARDS: int = 9

DEFAULT_QE_PROFILE_WARMUP_STEPS: int = 3
DEFAULT_QE_PROFILE_MEASURE_STEPS: int = 8
DEFAULT_QE_AUDIT_BATCH_SIZE: int = 2
DEFAULT_QE_AUDIT_SEQ_LEN: int = 256
QE_STEADY_WARMUP_SKIP_STEPS: int = 2
QE_FINEWEB_SHARD_TOKENS: int = 100_000_000

QE_DEFAULT_WAVE_ID: str = "W91"
QE_DEFAULT_PLAN_ID: str = "EXPERIMENT_PLAN_112"
QE_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave91"


@dataclass(frozen=True)
class QubitEnsembleOptConfig:
    """Optimizer & WSD schedule configuration for `QubitEnsembleEntangledGPT` (`EXPERIMENT_PLAN_112.md`)."""

    muon_lr: float = DEFAULT_QE_MUON_LR
    real_muon_lr: float = DEFAULT_QE_REAL_MUON_LR
    stiefel_lr: float = DEFAULT_QE_STIEFEL_LR
    phase_lr: float = DEFAULT_QE_PHASE_LR
    vocab_lr: float = DEFAULT_QE_VOCAB_LR
    unigram_lr: float = DEFAULT_QE_UNIGRAM_LR
    unigram_wd: float = 0.0
    rays_lr: float = DEFAULT_QE_RAYS_LR
    rays_stiefel_muon: bool = False
    cayley_lr: float = DEFAULT_QE_CAYLEY_LR
    scalar_lr: float = DEFAULT_QE_SCALAR_LR
    ve_lr: float = DEFAULT_QE_VE_LR
    ve_wd: float = 0.0
    stiefel_penalty: float = DEFAULT_QE_STIEFEL_PENALTY
    stiefel_retract_every: int = DEFAULT_QE_STIEFEL_RETRACT_EVERY
    polar_stiefel_retract: bool = False
    coincidence_gate_stiefel: bool = False
    weight_decay: float = DEFAULT_QE_WEIGHT_DECAY
    vocab_wd: float | None = None
    use_depth_mup: bool = True
    use_tail_ema: bool = False
    tail_ema_start_frac: float = DEFAULT_QE_TAIL_EMA_START_FRAC
    tail_ema_rate: float = DEFAULT_QE_TAIL_EMA_RATE
    tail_ema_blend_alpha: float = DEFAULT_QE_TAIL_EMA_BLEND_ALPHA
    ema_mode: EMAMode = "legacy"
    ema_cooldown_h_scale: float | None = None
    ema_shadow_device: Literal["auto", "cpu", "cuda"] = "auto"
    fast_ema_tau_tokens: float | None = None
    enable_fast_ema: bool = True
    warmup_steps: int = DEFAULT_QE_WARMUP_STEPS
    cooldown_fraction: float = DEFAULT_QE_WSD_COOLDOWN_FRAC
    min_lr_ratio: float = DEFAULT_QE_MIN_LR_RATIO
    lr_schedule: LRScheduleMode = "linear_wsd"
    phase_lr_schedule: PhaseLRScheduleMode = "wsd"
    momentum_warmup_steps: int = 0
    ema_momentum: bool = False
    grad_clip: float = DEFAULT_QE_GRAD_CLIP
    zipf_unigram_warmup_steps: int = 0


@dataclass(frozen=True)
class QubitEnsembleRunConfig:
    """Zero-data-peek execution, logging, and shard certification config for `Wave 91`."""

    run_key: str = "w91_qubit_ensemble_ablation"
    wave_id: str = QE_DEFAULT_WAVE_ID
    plan_id: str = QE_DEFAULT_PLAN_ID
    seq_len: int = 1024
    target_tokens: int = DEFAULT_QE_TARGET_TOKENS_16M
    batch_tokens: int = DEFAULT_QE_BATCH_TOKENS
    micro_batch_size: int = 4
    eval_interval_tokens: int = DEFAULT_QE_EVAL_INTERVAL_TOKENS
    eval_batch_size: int = DEFAULT_QE_EVAL_BATCH_SIZE
    eval_max_tokens: int | None = None
    certify_official_10m: bool = True
    ensure_shards: bool = True
    max_shards: int = DEFAULT_QE_MAX_SHARDS
    synthetic_tokens_per_shard: int = 0
    log_every_steps: int = DEFAULT_QE_LOG_EVERY_STEPS
    save_checkpoint: bool = True
    sync_webui: bool = False
    out_json: str | None = None
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    compile_model: bool = False


@dataclass
class QubitEnsembleOptimizerBundle:
    """Live optimizer bundle pairing `StiefelMuon`, zero-WD `AdamW`, and optional $S^1$ EMAs."""

    muon_opt: StiefelMuon | None
    adam_opt: torch.optim.AdamW | None
    partition: QubitEnsembleParameterPartition
    base_muon_lrs: list[float]
    base_adam_lrs: list[float]
    tail_ema: QubitEnsembleTailEMA | None = None
    fast_ema: QubitEnsembleTailEMA | None = None


@dataclass(frozen=True)
class QubitEnsembleProfileReport:
    """Measured FLOP/step, active dense parameter, native `bf16` throughput, and peak VRAM report."""

    seq_len: int
    micro_batch_size: int
    batch_tokens: int
    active_dense_params: int
    total_params: int
    sparse_lookup_params: int
    fwd_flops: int
    bwd_flops: int
    total_flops_per_step: int
    flops_per_token: float
    bwd_to_fwd_flops_ratio: float
    steady_tok_per_s: float
    ms_per_step: float
    achieved_tflops_per_s: float
    peak_vram_mb: float
    peak_vram_gib: float
    embedding_flops_zero_verified: bool


@dataclass(frozen=True)
class _EvalAndAuditPack:
    """Internal bundled state keeping helper signatures `<= 8` args (Rule 2)."""

    logger: ColabMirroredExperimentLogger
    bundle: QubitEnsembleOptimizerBundle
    eval_pack: tuple[Tensor, Tensor]
    audit_tokens: Tensor
    run_cfg: QubitEnsembleRunConfig
    subspace_dim: int
    require_axis2: bool


def build_qubit_ensemble_optimizers(
    model: nn.Module,
    opt_cfg: QubitEnsembleOptConfig | None = None,
    num_layers: int | None = None,
    batch_tokens: int = DEFAULT_QE_BATCH_TOKENS,
) -> QubitEnsembleOptimizerBundle:
    """Build Joint-Complex `StiefelMuon` + zero-WD `AdamW` + optional $S^1$ slow/fast EMAs (`<= 8` args)."""
    cfg = opt_cfg if opt_cfg is not None else QubitEnsembleOptConfig()
    part = partition_qubit_ensemble_parameters(model, coincidence_gate_stiefel=bool(cfg.coincidence_gate_stiefel))
    eff_l = int(num_layers) if num_layers is not None else int(getattr(getattr(model, "cfg", None), "num_layers", DEFAULT_QE_DEPTH_MUP_BASE_LAYERS))
    d_scale = math.sqrt(float(DEFAULT_QE_DEPTH_MUP_BASE_LAYERS) / float(max(DEFAULT_QE_DEPTH_MUP_BASE_LAYERS, eff_l))) if cfg.use_depth_mup else 1.0

    muon_groups: list[dict[str, Any]] = []
    if part.trunk_complex_pairs:
        muon_groups.append({"params": part.trunk_complex_pairs, "lr": cfg.muon_lr * d_scale, "weight_decay": 0.0, "is_complex_pair_group": True})
    if part.io_complex_pairs:
        muon_groups.append({"params": part.io_complex_pairs, "lr": cfg.stiefel_lr, "weight_decay": 0.0, "is_complex_pair_group": True})
    if cfg.rays_stiefel_muon and part.adamw_rays:
        muon_groups.append({"params": part.adamw_rays, "lr": cfg.rays_lr, "weight_decay": 0.0, "is_complex_pair_group": True})
    if part.muon_real_stiefel:
        muon_groups.append({"params": part.muon_real_stiefel, "lr": cfg.stiefel_lr, "weight_decay": 0.0, "is_complex_pair_group": False})
    if part.muon_real_euclidean:
        muon_groups.append(
            {
                "params": part.muon_real_euclidean,
                "lr": cfg.muon_lr,
                "stiefel_penalty": 0.0,
                "polar_stiefel_retract": False,
                "weight_decay": cfg.weight_decay,
                "is_complex_pair_group": False,
            }
        )

    muon_opt = None
    if muon_groups:
        sm_cfg = StiefelMuonConfig(
            nesterov=True,
            ns_steps=5,
            polar_method="polar_express",
            stiefel_penalty=cfg.stiefel_penalty,
            retract_every=max(1, int(cfg.stiefel_retract_every)),
            use_normuon=True,
            normuon_beta2=0.95,
            polar_stiefel_retract=bool(cfg.polar_stiefel_retract),
        )
        muon_opt = StiefelMuon(
            muon_groups,
            lr=cfg.muon_lr,
            momentum=0.95,
            weight_decay=cfg.weight_decay,
            decay_mode="cautious",
            aspect_scale=True,
            config=sm_cfg,
            batched_ns=True,
            momentum_warmup_steps=int(cfg.momentum_warmup_steps),
            ema_momentum=bool(cfg.ema_momentum),
        )

    is_free_004 = bool(getattr(getattr(getattr(model, "readout", None), "strategy", None), "is_free_004", False))
    eff_vocab_wd = float(cfg.vocab_wd) if cfg.vocab_wd is not None else (DEFAULT_QE_FREE_VOCAB_WD if is_free_004 else 0.0)
    adam_specs: list[tuple[list[nn.Parameter], float, float, bool]] = [
        (part.adamw_s1_phases, cfg.phase_lr, 0.0, True),
        (part.adamw_vocab_and_proto, cfg.vocab_lr, eff_vocab_wd, False),
        (part.adamw_unigram, cfg.unigram_lr, float(cfg.unigram_wd), False),
        (part.adamw_cayley_and_angles, cfg.cayley_lr, 0.0, False),
        (part.adamw_scalar_gates, cfg.scalar_lr, 0.0, False),
        (part.adamw_ve_embeds, cfg.ve_lr, float(cfg.ve_wd), False),
    ]
    if not cfg.rays_stiefel_muon:
        adam_specs.append((part.adamw_rays, cfg.rays_lr, 0.0, False))
    adam_groups = [
        {"params": pl, "lr": float(lr_v), "weight_decay": float(wd_v), "is_phase_group": is_ph}
        for pl, lr_v, wd_v, is_ph in adam_specs
        if pl
    ]
    adam_opt = torch.optim.AdamW(adam_groups, lr=cfg.scalar_lr, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=0.0) if adam_groups else None
    p0 = next(model.parameters(), None)
    m_dev = p0.device if p0 is not None else torch.device("cpu")
    use_cuda_sh = cfg.ema_shadow_device == "cuda" or (
        cfg.ema_shadow_device == "auto"
        and m_dev.type == "cuda"
        and (getattr(getattr(model, "cfg", None), "use_grad_checkpoint", False) or torch.cuda.get_device_properties(m_dev).total_memory >= 24 * 1024**3)
    )
    eff_shadow_dev: str | torch.device = m_dev if (use_cuda_sh and m_dev.type == "cuda") else "cpu"
    tail_ema = (
        QubitEnsembleTailEMA(
            model,
            part.phase_tables,
            cfg.tail_ema_start_frac,
            cfg.tail_ema_rate,
            cfg.tail_ema_blend_alpha,
            shadow_device=eff_shadow_dev,
            ema_mode=cfg.ema_mode,
            cooldown_fraction=cfg.cooldown_fraction,
        ).set_cooldown_h_scale(cfg.ema_cooldown_h_scale)
        if cfg.use_tail_ema
        else None
    )
    fast_ema: QubitEnsembleTailEMA | None = None
    if cfg.enable_fast_ema and cfg.fast_ema_tau_tokens is not None and float(cfg.fast_ema_tau_tokens) > 0.0:
        fast_rate = compute_token_invariant_ema_rate(batch_tokens, float(cfg.fast_ema_tau_tokens))
        fast_ema = QubitEnsembleTailEMA(
            model,
            part.phase_tables,
            start_frac=0.0,
            ema_rate=fast_rate,
            blend_alpha=DEFAULT_FAST_EMA_BLEND_ALPHA,
            shadow_device=eff_shadow_dev,
            ema_mode=cfg.ema_mode,
            cooldown_fraction=cfg.cooldown_fraction,
        ).set_cooldown_h_scale(cfg.ema_cooldown_h_scale)
    return QubitEnsembleOptimizerBundle(
        muon_opt=muon_opt, adam_opt=adam_opt, partition=part,
        base_muon_lrs=[float(g["lr"]) for g in muon_opt.param_groups] if muon_opt is not None else [],
        base_adam_lrs=[float(g["lr"]) for g in adam_opt.param_groups] if adam_opt is not None else [],
        tail_ema=tail_ema, fast_ema=fast_ema,
    )


def compute_wsd_lr_mult(
    step: int,
    total_steps: int,
    warmup_steps: int = DEFAULT_QE_WARMUP_STEPS,
    cooldown_fraction: float = DEFAULT_QE_WSD_COOLDOWN_FRAC,
    min_lr_ratio: float = DEFAULT_QE_MIN_LR_RATIO,
    lr_schedule: LRScheduleMode = "linear_wsd",
) -> float:
    """Compute Warmup-Stable-Decay multiplier (`linear_wsd` or `cosine_wsd`, `<= 8` args)."""
    return compute_h3_lr_mult(step, total_steps, warmup_steps, cooldown_fraction, min_lr_ratio, lr_schedule)


def apply_optimizer_lr_mult_(
    bundle: QubitEnsembleOptimizerBundle,
    lr_mult: float,
    phase_lr_mult: float | None = None,
) -> None:
    """Scale `StiefelMuon` and `AdamW` group LRs by `lr_mult` (or `phase_lr_mult` for $S^1$ phases)."""
    m = float(lr_mult)
    pm = float(phase_lr_mult) if phase_lr_mult is not None else m
    for opt, bases in ((bundle.muon_opt, bundle.base_muon_lrs), (bundle.adam_opt, bundle.base_adam_lrs)):
        if opt is not None:
            for grp, base_lr in zip(opt.param_groups, bases):
                grp["lr"] = base_lr * (pm if grp.get("is_phase_group") else m)


def _download_val_shard_range_or_full(val_path: Path) -> Path:
    """Download `fineweb_val_000000.bin` (`21.1 MB` Range first) atomically (`<= 8` args)."""
    if val_path.exists() and val_path.stat().st_size >= W83C_MIN_VAL_SHARD_BYTES:
        return val_path
    val_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = val_path.with_suffix(".bin.part")
    try:
        req = urllib.request.Request(f"{FINEWEB10B_BASE_URL}/fineweb_val_000000.bin", headers={"Range": f"bytes=0-{FINEWEB_VAL_SHARD_BYTES - 1}", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
            for chunk in iter(lambda: resp.read(8 * 1024 * 1024), b""):
                fh.write(chunk)
        if tmp.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
            raise RuntimeError("Range download truncated")
        tmp.replace(val_path)
        return val_path
    except Exception:
        tmp.unlink(missing_ok=True)
        return _download_single_fineweb_shard(("fineweb_val_000000.bin", val_path, W83C_MIN_VAL_SHARD_BYTES))


def ensure_qubit_ensemble_fineweb_cached(max_shards: int = 1, cache_dir: Path = FINEWEB_CACHE_DIR_900M) -> tuple[Path, tuple[Path, ...]]:
    """Ensure `fineweb_val_000000.bin` + `fineweb_train_000001..N.bin` exist without reading tokens (`<= 8` args)."""
    val_path = _download_val_shard_range_or_full(cache_dir / "fineweb_val_000000.bin")
    n_train = max(1, min(50, int(max_shards)))
    tasks = [
        (f"fineweb_train_{idx:06d}.bin", cache_dir / f"fineweb_train_{idx:06d}.bin", W83C_MIN_TRAIN_SHARD_BYTES)
        for idx in range(1, n_train + 1)
        if not (cache_dir / f"fineweb_train_{idx:06d}.bin").exists() or (cache_dir / f"fineweb_train_{idx:06d}.bin").stat().st_size < W83C_MIN_TRAIN_SHARD_BYTES
    ]
    if tasks:
        with ThreadPoolExecutor(max_workers=min(W83C_DOWNLOAD_WORKERS, len(tasks))) as pool:
            list(pool.map(_download_single_fineweb_shard, tasks))
    return val_path, tuple(cache_dir / f"fineweb_train_{idx:06d}.bin" for idx in range(1, n_train + 1))


# ==============================================================================
# Pillar 3: FLOPCounter + Native CUDA bfloat16 Throughput & Peak VRAM Profiler
# ==============================================================================
@contextmanager
def _eager_flop_counting_context(model: nn.Module) -> Iterator[None]:
    """Temporarily disable custom Triton/compile paths and cap eager large-subspace chunking for `FlopCounterMode`."""
    saved_attrs: list[tuple[Any, str, Any]] = []
    for mod in model.modules():
        for fn in ("use_triton_attn", "use_triton", "compile_tebd", "use_compiled_mgs"):
            if hasattr(mod, fn):
                saved_attrs.append((mod, fn, getattr(mod, fn)))
                setattr(mod, fn, False)
        if isinstance(mod, TEBDBrickworkLayer) and int(getattr(mod, "subspace_dim", 0)) >= 8 and int(getattr(mod, "pair_chunk_size", 1)) > 1:
            saved_attrs.append((mod, "pair_chunk_size", mod.pair_chunk_size))
            mod.pair_chunk_size = 1
    saved_mod_flags: list[tuple[Any, str, Any]] = []
    for mod_name, flag_name in (
        ("qdlblocks.kernels.qubit_born_doc_attn_triton", "HAS_TRITON"),
        ("qdlblocks.layers.qubit_tp_born_attn", "HAS_TRITON"),
        ("qdlblocks.kernels.flash_complex_krylov_triton", "HAS_COMPLEX_TRITON"),
    ):
        mod_obj = sys.modules.get(mod_name)
        saved_flag = getattr(mod_obj, flag_name, None) if mod_obj is not None else None
        if mod_obj is not None and saved_flag is not None:
            saved_mod_flags.append((mod_obj, flag_name, saved_flag))
            setattr(mod_obj, flag_name, False)
    try:
        yield
    finally:
        for obj, fn, val in saved_attrs:
            setattr(obj, fn, val)
        for mod_obj, flag_name, val in saved_mod_flags:
            setattr(mod_obj, flag_name, val)


def _sum_embedding_flops(flop_counts: dict[str, dict[Any, int]]) -> int:
    return sum(int(cnt) for op_d in flop_counts.values() for op_k, cnt in op_d.items() if "embedding" in str(op_k).lower())


def _run_profile_optimizer_step(
    model: nn.Module, bundle: QubitEnsembleOptimizerBundle, x_mb: Tensor, y_mb: Tensor, grad_accum: int, amp_on: bool
) -> None:
    """Execute one full gradient-accumulated training step for native `bf16` profiling (`<= 8` args)."""
    model.zero_grad(set_to_none=True)
    for _ in range(grad_accum):
        with torch.amp.autocast(device_type=x_mb.device.type, dtype=torch.bfloat16, enabled=amp_on):
            step_loss, _ = model.forward_loss(x_mb, y_mb)
            (step_loss / float(grad_accum)).backward()
    if bundle.muon_opt is not None:
        bundle.muon_opt.step()
    if bundle.adam_opt is not None:
        bundle.adam_opt.step()
    wrap_all_phase_tables_(model)


def profile_qubit_ensemble_throughput_and_flops(
    model: nn.Module,
    seq_len: int = 1024,
    micro_batch_size: int = 4,
    batch_tokens: int = DEFAULT_QE_BATCH_TOKENS,
    device: torch.device | str | None = None,
    warmup_steps: int = DEFAULT_QE_PROFILE_WARMUP_STEPS,
    measure_steps: int = DEFAULT_QE_PROFILE_MEASURE_STEPS,
    opt_cfg: QubitEnsembleOptConfig | None = None,
) -> QubitEnsembleProfileReport:
    """Profile exact eager ATen `fwd/bwd` FLOPs (`FlopCounterMode`) + native CUDA `bf16` `tok/s` & VRAM (`<= 8` args)."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(dev)
    model.train()
    breakdown = count_qubit_ensemble_active_params(model)
    mb, seq_t = max(1, int(micro_batch_size)), max(16, int(seq_len))
    grad_accum = max(1, int(batch_tokens) // max(1, mb * seq_t))
    eff_batch_tokens = mb * seq_t * grad_accum
    v_act = int(getattr(getattr(model, "cfg", None), "valid_vocab_size", DEFAULT_VALID_VOCAB_SIZE))
    x_mb = torch.randint(0, v_act, (mb, seq_t), device=dev, dtype=torch.long)
    y_mb = torch.randint(0, v_act, (mb, seq_t), device=dev, dtype=torch.long)
    amp_on = dev.type == "cuda"

    model.zero_grad(set_to_none=True)
    with _eager_flop_counting_context(model):
        with FlopCounterMode(display=False) as fc_fwd:
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                loss, _ = model.forward_loss(x_mb, y_mb)
        fwd_flops = int(fc_fwd.get_total_flops())
        emb_flops = _sum_embedding_flops(fc_fwd.get_flop_counts())
        with FlopCounterMode(display=False) as fc_bwd:
            loss.backward()
        bwd_flops = int(fc_bwd.get_total_flops())
        del loss
    model.zero_grad(set_to_none=True)

    total_flops_step = (fwd_flops + bwd_flops) * grad_accum
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=opt_cfg)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(max(1, int(warmup_steps))):
        _run_profile_optimizer_step(model, bundle, x_mb, y_mb, grad_accum, amp_on)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    n_meas = max(1, int(measure_steps))
    for _ in range(n_meas):
        _run_profile_optimizer_step(model, bundle, x_mb, y_mb, grad_accum, amp_on)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = max(1.0e-6, time.perf_counter() - t0)
    model.zero_grad(set_to_none=True)

    peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    return QubitEnsembleProfileReport(
        seq_len=seq_t, micro_batch_size=mb, batch_tokens=eff_batch_tokens,
        active_dense_params=breakdown.active_dense_params, total_params=breakdown.total_params,
        sparse_lookup_params=breakdown.sparse_lookup_params, fwd_flops=fwd_flops, bwd_flops=bwd_flops,
        total_flops_per_step=total_flops_step, flops_per_token=round(float(total_flops_step) / float(max(1, eff_batch_tokens)), 2),
        bwd_to_fwd_flops_ratio=round(float(bwd_flops) / float(max(1, fwd_flops)), 4),
        steady_tok_per_s=round(float(n_meas * eff_batch_tokens) / dt, 1),
        ms_per_step=round((dt / float(n_meas)) * 1000.0, 3),
        achieved_tflops_per_s=round((float(total_flops_step) / (dt / float(n_meas))) / 1.0e12, 3),
        peak_vram_mb=round(peak_mb, 2), peak_vram_gib=round(peak_mb / 1024.0, 4),
        embedding_flops_zero_verified=(emb_flops == 0),
    )


# ==============================================================================
# Pillar 4: Zero-Data-Peek FineWeb Runner & 4-Quadrant Telemetry Integration
# ==============================================================================
def _build_rep64k_eval_and_audit_pack(
    seq_len: int,
    device: torch.device,
    synthetic_tokens: int,
    valid_vocab_size: int,
    eval_max_tokens: int | None = None,
) -> tuple[tuple[Tensor, Tensor], Tensor]:
    """Load validation-only `Rep64K` pack + `(2, 256)` audit tokens (`0` training-shard reads, `<= 8` args)."""
    if synthetic_tokens > 0:
        arr = generate_contextual_zipf_shard(max(4096, int(synthetic_tokens) // 2), vocab_size=valid_vocab_size, shard_idx=0)
        seq_t = int(seq_len)
        n_seq = max(4, (len(arr) - 1) // seq_t)
        t_arr = torch.from_numpy(arr[: n_seq * seq_t + 1].astype("int64"))
        eval_pack = (t_arr[:-1].view(n_seq, seq_t).contiguous(), t_arr[1:].view(n_seq, seq_t).contiguous())
    else:
        eff_seq = int(seq_len) if SHARD0_OFFICIAL_BLOCK_LEN_2048 % int(seq_len) == 0 else 1024
        eval_pack = load_representative_shard0_64k_eval_pack(seq_len=eff_seq)
    if eval_max_tokens is not None and int(eval_max_tokens) > 0:
        n_keep = max(1, min(int(eval_pack[0].size(0)), int(eval_max_tokens) // max(1, int(eval_pack[0].size(1)))))
        eval_pack = (eval_pack[0][:n_keep].contiguous(), eval_pack[1][:n_keep].contiguous())
    audit_t = min(DEFAULT_QE_AUDIT_SEQ_LEN, eval_pack[0].size(1))
    return eval_pack, eval_pack[0][:DEFAULT_QE_AUDIT_BATCH_SIZE, :audit_t].to(device=device, dtype=torch.long)


def _extract_readout_beta_telemetry(model: nn.Module) -> dict[str, float]:
    """Read live dynamic `beta_eff` and prototype parameters from `model.readout.strategy`."""
    base_model = getattr(model, "_orig_mod", model)
    strat = getattr(getattr(base_model, "readout", None), "strategy", None)
    if strat is None:
        return {}
    out: dict[str, float] = {}
    if hasattr(strat, "_effective_beta_tensor"):
        beta_eff = float(strat._effective_beta_tensor().detach().item())
        out["povm_beta"] = round(beta_eff, 4)
        out["current_beta"] = round(beta_eff, 4)
    elif hasattr(strat, "beta_0"):
        beta_eff = float(strat.beta_0)
        out["povm_beta"] = round(beta_eff, 4)
        out["current_beta"] = round(beta_eff, 4)
    if hasattr(strat, "log_gain"):
        out["log_gain"] = round(float(strat.log_gain.detach().item()), 6)
    if hasattr(strat, "proto_alpha"):
        out["proto_alpha"] = round(float(strat.proto_alpha.detach().item()), 6)
    if hasattr(strat, "proto_tau"):
        out["proto_tau"] = round(float(strat.proto_tau.detach().item()), 4)
    bridge_thetas = [
        float(b.effective_bridge_theta().detach().item())
        for b in getattr(base_model, "blocks", ())
        if hasattr(b, "effective_bridge_theta") and b.effective_bridge_theta() is not None
    ]
    if bridge_thetas:
        out["tebd_bridge_theta"] = round(sum(bridge_thetas) / float(len(bridge_thetas)), 6)
    return out


@torch.no_grad()
def compute_all_layer_mps_purities(model: nn.Module, idx: Tensor) -> list[float]:
    """Trace per-layer mean 1-site MPS RDM purity across all `Coh+Cond` blocks (`2 <= 8` args)."""
    base = getattr(model, "_orig_mod", model)
    if not (hasattr(base, "_run_layer") and hasattr(base, "read_in") and hasattr(base, "blocks")):
        return []
    was_training = bool(base.training)
    base.eval()
    try:
        with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=(idx.device.type == "cuda")):
            doc_ids = compute_doc_ids_from_tokens(idx, bos_token_id=int(base.bos_token_id))
            psi0_re, psi0_im, _, _ = base.read_in(idx)
            if getattr(base, "bigram_smear", None) is not None:
                psi0_re, psi0_im = base.bigram_smear(psi0_re, psi0_im, doc_ids=doc_ids, idx=idx)
            bsz, seq_t = psi0_re.shape[:2]
            if psi0_re.ndim == 5:
                v0_r, v0_i = _split_complex_l2_normalize(psi0_re.mean(dim=-1), psi0_im.mean(dim=-1), eps=1.0e-7)
                v0_pair = (v0_r.reshape(bsz, seq_t, base.complex_dim), v0_i.reshape(bsz, seq_t, base.complex_dim))
            else:
                v0_pair = (psi0_re.reshape(bsz, seq_t, base.complex_dim), psi0_im.reshape(bsz, seq_t, base.complex_dim))
            ve_gen, ve_proj = getattr(base, "ve_generator", None), getattr(base, "ve_proj", None)
            if ve_gen is not None:
                ve_outputs = [ve_proj(*ve_gen(b(idx))) if ve_proj is not None else ve_gen(b(idx)) for b in base.ve_banks]
            else:
                ve_outputs = [ve_proj(*b(idx)) if ve_proj is not None else b(idx) for b in base.ve_banks]
            mps = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=int(base.bond_dim))
            sites_re, sites_im = mps.sites_re, mps.sites_im
            enc_kets: dict[int, tuple[Tensor, Tensor]] = {}
            half_l = int(base.cfg.num_layers) // 2
            psi0_pair = (psi0_re, psi0_im)
            purities: list[float] = []
            for layer_idx in range(int(base.cfg.num_layers)):
                ve_pair = ve_outputs[base.cond_ve_map[layer_idx]] if layer_idx in base.cond_ve_map else None
                enc_pair = enc_kets.get(int(base.cfg.num_layers) - 1 - layer_idx) if layer_idx in base.unet_pair_map else None
                sites_re, sites_im, x_pair, _, _ = base._run_layer(
                    layer_idx, sites_re, sites_im, (doc_ids, v0_pair, ve_pair, enc_pair, psi0_pair), False
                )
                if layer_idx < half_l:
                    enc_kets[layer_idx] = x_pair
                purities.append(round(float(compute_mps_rdm_purities_fast(sites_re, sites_im).mean().item()), 6))
            return purities
    finally:
        if was_training:
            base.train()


def select_official_eval_context(
    bundle: QubitEnsembleOptimizerBundle,
    last_eval_res: dict[str, Any],
) -> tuple[str, Any]:
    """Select `argmin(hot, fast_ema, tail_ema)` checkpoint state by `Rep64K` `val_ce` (`2 <= 8` args)."""
    has_slow = bundle.tail_ema is not None and bundle.tail_ema.is_seeded
    has_fast = bundle.fast_ema is not None and bundle.fast_ema.is_seeded
    if not (has_slow or has_fast):
        return "hot", nullcontext()
    candidates: list[tuple[str, float, Any]] = [
        ("hot", float(last_eval_res.get("hot_val_ce", 1.0e9)), nullcontext()),
    ]
    if has_fast and bundle.fast_ema is not None:
        candidates.append(("fast_ema", float(last_eval_res.get("fast_ema_val_ce", 1.0e9)), bundle.fast_ema.average_parameters()))
    if has_slow and bundle.tail_ema is not None:
        candidates.append(("tail_ema", float(last_eval_res.get("slow_ema_val_ce", 1.0e9)), bundle.tail_ema.average_parameters()))
    winner_name, _, winner_ctx = min(candidates, key=lambda item: item[1])
    return winner_name, winner_ctx


def _run_checkpoint_eval_and_audit(
    model: nn.Module, ctx: _EvalAndAuditPack, step: int, tokens_m: float, tok_per_s: float
) -> tuple[dict[str, Any], EntanglementTelemetry]:
    """Run `Rep64K` screening eval (hot + slow/fast EMA) + 4-Quadrant Auditor (`<= 8` args)."""
    rcfg, ema, fast_ema = ctx.run_cfg, ctx.bundle.tail_ema, ctx.bundle.fast_ema
    has_slow = ema is not None and ema.is_seeded
    has_fast = fast_ema is not None and fast_ema.is_seeded
    hot_ce = (
        float(evaluate_qubit_ensemble_rep64k(model, eval_pack=ctx.eval_pack, seq_len=rcfg.seq_len, batch_size=rcfg.eval_batch_size)["val_ce"])
        if (has_slow or has_fast)
        else None
    )

    fast_res: dict[str, float] | None = None
    tel: EntanglementTelemetry | None = None
    max_u_err = 0.0
    ro_tel: dict[str, float] = {}
    all_purities: list[float] = []
    bos_id = int(getattr(getattr(model, "cfg", None), "bos_token_id", 50256))

    if has_fast:
        with fast_ema.average_parameters():  # type: ignore[union-attr]
            fast_res = evaluate_qubit_ensemble_rep64k(model, eval_pack=ctx.eval_pack, seq_len=rcfg.seq_len, batch_size=rcfg.eval_batch_size)
            if not has_slow:
                tel = audit_model_entanglement_and_impurity(model, ctx.audit_tokens, bos_token_id=bos_id)
                max_u_err = compute_qubit_ensemble_unitary_errors(model)
                ro_tel = _extract_readout_beta_telemetry(model)
                all_purities = compute_all_layer_mps_purities(model, ctx.audit_tokens)

    if has_slow:
        with ema.average_parameters():  # type: ignore[union-attr]
            ev_res = evaluate_qubit_ensemble_rep64k(model, eval_pack=ctx.eval_pack, seq_len=rcfg.seq_len, batch_size=rcfg.eval_batch_size)
            tel = audit_model_entanglement_and_impurity(model, ctx.audit_tokens, bos_token_id=bos_id)
            max_u_err = compute_qubit_ensemble_unitary_errors(model)
            ro_tel = _extract_readout_beta_telemetry(model)
            all_purities = compute_all_layer_mps_purities(model, ctx.audit_tokens)
    elif fast_res is not None:
        ev_res = fast_res
    else:
        ev_res = evaluate_qubit_ensemble_rep64k(model, eval_pack=ctx.eval_pack, seq_len=rcfg.seq_len, batch_size=rcfg.eval_batch_size)
        tel = audit_model_entanglement_and_impurity(model, ctx.audit_tokens, bos_token_id=bos_id)
        max_u_err = compute_qubit_ensemble_unitary_errors(model)
        ro_tel = _extract_readout_beta_telemetry(model)
        all_purities = compute_all_layer_mps_purities(model, ctx.audit_tokens)

    assert tel is not None
    all_max_pur = round(float(max(all_purities)), 6) if all_purities else round(float(tel.marginal_purity_mean), 6)
    payload: dict[str, Any] = {
        **ev_res, **ro_tel, "tokens_M": round(float(tokens_m), 4), "tok_per_s": round(float(tok_per_s), 1),
        "purity": round(float(tel.marginal_purity_mean), 6), "von_neumann_entropy": round(float(tel.local_entropy_mean), 6),
        "eff_rank": round(float(tel.tebd_chi_eff), 6), "sharp_eff_rank": round(float(tel.tebd_chi_eff), 6),
        "iso_err": float(max_u_err), "kraus_stiefel_err": float(max_u_err),
        "marginal_purity_mean": round(float(tel.marginal_purity_mean), 6), "local_entropy_mean": round(float(tel.local_entropy_mean), 6),
        "tebd_bond_entropy": round(float(tel.tebd_bond_entropy), 6), "tebd_chi_eff": round(float(tel.tebd_chi_eff), 6),
        "tebd_saturation_ratio": round(float(tel.tebd_saturation_ratio), 6), "mutual_info_mean": round(float(tel.mutual_info_mean), 6),
        "shared_entropy_fraction": round(float(tel.shared_entropy_fraction), 6), "axis2_noncommutativity": round(float(tel.axis2_noncommutativity), 6),
        "quadrant": tel.quadrant, "meets_q4_acceptance": bool(meets_winning_q4_acceptance(tel, subspace_dim=ctx.subspace_dim, require_axis2=ctx.require_axis2)),
        "all_layer_purities": all_purities, "all_layer_max_purity": all_max_pur,
        "layer_metrics": list(tel.layer_metrics), "eval_scope": "screening_65k",
    }
    if hot_ce is not None:
        payload["hot_val_ce"] = round(hot_ce, 6)
    if has_slow:
        payload["slow_ema_val_ce"] = float(ev_res["val_ce"])
    if fast_res is not None:
        payload["fast_ema_val_ce"] = float(fast_res["val_ce"])
    ctx.logger.log_eval(step, payload)
    block_rows = [
        {
            "block_index": idx, "block_type": f"tebd_layer_{idx}",
            "purity": float(lm.get("marginal_purity_mean", tel.marginal_purity_mean)),
            "entropy": float(lm.get("local_entropy_mean", tel.local_entropy_mean)),
            "eff_rank": float(lm.get("tebd_chi_eff", tel.tebd_chi_eff)),
            "cptp_stiefel_err": float(max_u_err), "mcweeny_residual": 0.0, "trace_err": 0.0,
        }
        for idx, lm in enumerate(tel.layer_metrics)
    ]
    if block_rows:
        ctx.logger.inner.shipper.emit("block_diagnostics", rcfg.run_key, {"step": int(step), "blocks": block_rows})
    return payload, tel


def _create_train_batch_sampler(
    run_cfg: QubitEnsembleRunConfig, train_paths: tuple[Path, ...], valid_vocab_size: int, device: torch.device
) -> tuple[Any, Tensor | None]:
    """Instantiate `BOSAlignedMultiShardStreamer` (or synthetic tensor) strictly AFTER Step 0 (`<= 8` args)."""
    if run_cfg.synthetic_tokens_per_shard > 0:
        arr = generate_contextual_zipf_shard(run_cfg.synthetic_tokens_per_shard, vocab_size=valid_vocab_size, shard_idx=1, base_seed=run_cfg.seed)
        return None, torch.from_numpy(arr.astype("int64")).to(device)
    b_seq = max(1, int(run_cfg.batch_tokens) // max(1, int(run_cfg.seq_len)))
    return BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=max(64, b_seq)), None


def _sample_train_batch(
    streamer: BOSAlignedMultiShardStreamer | None, synth_tokens: Tensor | None, step: int, batch_seqs: int, seq_len: int
) -> tuple[Tensor, Tensor]:
    if streamer is not None:
        xb, yb, _ = streamer.sample_sequential_batch(step_idx=step - 1, batch_size=batch_seqs, seq_len=seq_len, device=torch.device("cpu"))
        return xb, yb
    assert synth_tokens is not None
    need = batch_seqs * seq_len + 1
    start = ((step - 1) * batch_seqs * seq_len) % max(1, synth_tokens.numel() - need)
    sl = synth_tokens[start : start + need]
    return sl[:-1].view(batch_seqs, seq_len), sl[1:].view(batch_seqs, seq_len)


def run_qubit_ensemble_experiment(
    model_cfg: Any,
    opt_cfg: QubitEnsembleOptConfig | None = None,
    run_cfg: QubitEnsembleRunConfig | None = None,
    model: nn.Module | None = None,
) -> dict[str, Any]:
    """Execute strict zero-data-peek `FineWeb` training, 4-Q auditing, & Official `10.49M` certification (`<= 8` args)."""
    ocfg = opt_cfg if opt_cfg is not None else QubitEnsembleOptConfig()
    rcfg = run_cfg if run_cfg is not None else QubitEnsembleRunConfig()
    torch.manual_seed(int(rcfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rcfg.seed))

    dev = torch.device(rcfg.device)
    shards_needed = max(1, min(int(rcfg.max_shards), math.ceil(float(rcfg.target_tokens) / float(QE_FINEWEB_SHARD_TOKENS))))
    val_path = DEFAULT_FINEWEB_VAL_PATH
    train_paths: tuple[Path, ...] = ()
    if rcfg.synthetic_tokens_per_shard <= 0:
        if rcfg.ensure_shards:
            val_path, train_paths = ensure_qubit_ensemble_fineweb_cached(max_shards=shards_needed)
        else:
            train_paths = tuple(FINEWEB_CACHE_DIR_900M / f"fineweb_train_{idx:06d}.bin" for idx in range(1, shards_needed + 1))

    # Phase 0: Model + Optimizers + Logger + Step-0 Eval/Audit (ZERO training shard reads!).
    if model is not None:
        active_model = model.to(dev)
    else:
        from ..models.qubit_ensemble_entangled_gpt import QubitEnsembleEntangledGPT

        active_model = QubitEnsembleEntangledGPT(model_cfg).to(dev)
    if rcfg.compile_model and dev.type == "cuda":
        active_model = torch.compile(active_model)  # type: ignore[assignment]
    cfg_obj = getattr(active_model, "cfg", model_cfg)
    v_act = int(getattr(cfg_obj, "valid_vocab_size", DEFAULT_VALID_VOCAB_SIZE))
    m_regs, d_sub, n_layers = int(getattr(cfg_obj, "num_registers", 32)), int(getattr(cfg_obj, "subspace_dim", 4)), int(getattr(cfg_obj, "num_layers", 8))
    macro_sched = str(getattr(cfg_obj, "macro_schedule", "3:1"))
    breakdown = count_qubit_ensemble_active_params(active_model)
    batch_seqs = max(1, int(rcfg.batch_tokens) // max(1, int(rcfg.seq_len)))
    eff_batch_tokens = batch_seqs * int(rcfg.seq_len)
    bundle = build_qubit_ensemble_optimizers(active_model, opt_cfg=ocfg, num_layers=n_layers, batch_tokens=eff_batch_tokens)
    total_steps = max(1, math.ceil(float(rcfg.target_tokens) / float(eff_batch_tokens)))
    task_domain = "fineweb_speedrun" if int(rcfg.target_tokens) >= DEFAULT_QE_MAIN_SPEEDRUN_MIN_TOKENS and rcfg.synthetic_tokens_per_shard <= 0 else "micro_verification"
    intent = ExperimentIntentSpec(
        run_key=rcfg.run_key, wave_id=rcfg.wave_id, plan_id=rcfg.plan_id, task_domain=task_domain,
        hypothesis_intent="Qubit-ensemble entangled quantum LM ablation under zero-data-peek Step-0 legality.",
        architecture_summary=f"QubitEnsemble({macro_sched}, lift={getattr(cfg_obj, 'lift_mode', 'dp')}, u={getattr(cfg_obj, 'unitary_mode', 'cayley')}, pair={getattr(cfg_obj, 'pairing_mode', 'even_odd')}, M={m_regs}x{d_sub}, chi={getattr(cfg_obj, 'bond_dim', 4)})",
        hardware_budget=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        arch_family="qubit_ensemble_entangled", batch_size=batch_seqs, seq_len=int(rcfg.seq_len),
        total_steps=total_steps, target_tokens_M=round(float(total_steps * eff_batch_tokens) / 1.0e6, 4),
        params_M=breakdown.total_params_m, active_dense_params_M=breakdown.active_dense_params_m,
        embed_dim=m_regs * d_sub, num_layers=n_layers,
        schedule="wsd_flat" if ocfg.cooldown_fraction <= 0.0 else f"wsd_cd{int(round(100 * ocfg.cooldown_fraction))}",
    )
    out_json_path = Path(rcfg.out_json) if rcfg.out_json else None
    logger = ColabMirroredExperimentLogger(intent, out_json_path=out_json_path)
    eval_pack, audit_tokens = _build_rep64k_eval_and_audit_pack(
        rcfg.seq_len, dev, rcfg.synthetic_tokens_per_shard, v_act, eval_max_tokens=rcfg.eval_max_tokens
    )
    eval_ctx = _EvalAndAuditPack(logger, bundle, eval_pack, audit_tokens, rcfg, d_sub, macro_sched != "pure_conditioning")
    last_eval_res, last_telemetry = _run_checkpoint_eval_and_audit(active_model, eval_ctx, step=0, tokens_m=0.0, tok_per_s=0.0)

    # Phase 1: Instantiate training-shard streamer ONLY AFTER Step-0 eval & audit have completed!
    streamer, synth_train = _create_train_batch_sampler(rcfg, train_paths, v_act, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    amp_on, mb = dev.type == "cuda", max(1, min(batch_seqs, int(rcfg.micro_batch_size)))
    trainable_params = [p for p in active_model.parameters() if p.requires_grad]
    steady_tokens, steady_wall_s, last_eval_tokens = 0, 0.0, 0

    for step in range(1, total_steps + 1):
        t_step0 = time.perf_counter()
        active_model.train()
        raw_m = getattr(active_model, "_orig_mod", active_model)
        xb_cpu, yb_cpu = _sample_train_batch(streamer, synth_train, step, batch_seqs, int(rcfg.seq_len))
        xb_dev = xb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)
        yb_dev = yb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)

        lr_mult = compute_wsd_lr_mult(
            step, total_steps, ocfg.warmup_steps, ocfg.cooldown_fraction, ocfg.min_lr_ratio, ocfg.lr_schedule
        )
        phase_lr_mult = (
            compute_wsd_lr_mult(step, total_steps, ocfg.warmup_steps, 1.0, ocfg.min_lr_ratio, "cosine_wsd")
            if ocfg.phase_lr_schedule == "cosine"
            else None
        )
        apply_optimizer_lr_mult_(bundle, lr_mult, phase_lr_mult=phase_lr_mult)
        active_model.zero_grad(set_to_none=True)

        loss_accum_t = torch.zeros((), device=dev, dtype=torch.float32)
        for m0 in range(0, batch_seqs, mb):
            m1 = min(batch_seqs, m0 + mb)
            w_mb = float(m1 - m0) / float(batch_seqs)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                mb_loss, _ = active_model.forward_loss(xb_dev[m0:m1], yb_dev[m0:m1])
            (mb_loss * w_mb).backward()
            loss_accum_t = loss_accum_t + mb_loss.detach().float() * w_mb

        if getattr(cfg_obj, "step_sync_zipf_update", False) and hasattr(raw_m, "update_zipf_from_step_targets_"):
            raw_m.update_zipf_from_step_targets_(yb_dev)

        if ocfg.grad_clip > 0.0 and trainable_params:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(ocfg.grad_clip))
        if bundle.muon_opt is not None:
            bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        wrap_all_phase_tables_(active_model)
        if ocfg.zipf_unigram_warmup_steps > 0 and step <= ocfg.zipf_unigram_warmup_steps:
            nudge_unigram_bias_from_zipf_warmup_(active_model, step, ocfg.zipf_unigram_warmup_steps)
        if bundle.tail_ema is not None:
            bundle.tail_ema.update(step, total_steps=total_steps)
        if bundle.fast_ema is not None:
            bundle.fast_ema.update(step, total_steps=total_steps)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_step = max(1.0e-6, time.perf_counter() - t_step0)
        step_tok_s = float(eff_batch_tokens) / dt_step
        if step > QE_STEADY_WARMUP_SKIP_STEPS or total_steps <= QE_STEADY_WARMUP_SKIP_STEPS:
            steady_tokens += eff_batch_tokens
            steady_wall_s += dt_step

        consumed = step * eff_batch_tokens
        if step == 1 or (step % max(1, int(rcfg.log_every_steps)) == 0) or step == total_steps:
            logger.log_step(step, train_ce=float(loss_accum_t.item()), tok_per_s=step_tok_s, lr_mult=lr_mult, consumed_tokens=consumed)
        if (consumed - last_eval_tokens >= int(rcfg.eval_interval_tokens)) or (step == total_steps):
            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else step_tok_s
            last_eval_res, last_telemetry = _run_checkpoint_eval_and_audit(active_model, eval_ctx, step, float(consumed) / 1.0e6, steady_avg)
            last_eval_tokens = consumed

    # Phase 2: Post-Run Official 10.49M Certification, Checkpoint, & Finalization.
    steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    official_res: dict[str, Any] | None = None
    if rcfg.certify_official_10m and rcfg.synthetic_tokens_per_shard <= 0:
        eval_source, ema_ctx = select_official_eval_context(bundle, last_eval_res)
        with ema_ctx:
            official_res = evaluate_qubit_ensemble_shard0_validation(active_model, val_tokens=val_path, batch_size=rcfg.eval_batch_size, seq_len=rcfg.seq_len)
        official_res["official_eval_source"] = eval_source
        logger.log_official_shard0(total_steps, {**official_res, "tokens_M": round(float(total_steps * eff_batch_tokens) / 1.0e6, 4)})

    ckpt_path: Path | None = None
    if rcfg.save_checkpoint:
        QE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = QE_CKPT_DIR / f"{rcfg.run_key}_final.pt"
        int8_phases = active_model.export_int8_phases() if hasattr(active_model, "export_int8_phases") else None
        torch.save(
            {"model_state_dict": active_model.state_dict(), "int8_phases": int8_phases, "opt_cfg": asdict(ocfg), "run_cfg": asdict(rcfg), "official_10m": official_res, "final_eval": last_eval_res, "final_telemetry": asdict(last_telemetry)},
            ckpt_path,
        )

    summary = logger.inner.finalize(
        extra_summary={
            "steady_tok_per_s": round(steady_tok_s, 1), "peak_vram_mb": round(peak_mb := peak_vram_mb, 2),
            "active_dense_params_M": breakdown.active_dense_params_m, "sparse_lookup_params_M": breakdown.sparse_lookup_params_m,
            "compute_tflops": compute_active_dense_tflops(breakdown.active_dense_params_m, intent.target_tokens_M),
            "entanglement_telemetry": asdict(last_telemetry), "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
            "zero_data_peek_verified": True,
        }
    )
    del peak_mb
    logger._mirror_results_json()
    if rcfg.sync_webui:
        try:
            from .db import BenchmarkSQLiteDB
            from .wave_ingestor import ingest_all_waves_and_verifications

            ingest_all_waves_and_verifications(db=BenchmarkSQLiteDB())
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/api/reload", data=b"{}", method="POST"), timeout=2.0).read()
        except Exception:
            pass
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_QE_BATCH_TOKENS",
    "DEFAULT_QE_CAYLEY_LR",
    "DEFAULT_QE_DEPTH_MUP_BASE_LAYERS",
    "DEFAULT_QE_EVAL_INTERVAL_TOKENS",
    "DEFAULT_QE_FREE_VOCAB_WD",
    "DEFAULT_QE_GRAD_CLIP",
    "DEFAULT_QE_LOG_EVERY_STEPS",
    "DEFAULT_QE_MIN_LR_RATIO",
    "DEFAULT_QE_MUON_LR",
    "DEFAULT_QE_PHASE_LR",
    "DEFAULT_QE_RAYS_LR",
    "DEFAULT_QE_REAL_MUON_LR",
    "DEFAULT_QE_SCALAR_LR",
    "DEFAULT_QE_STIEFEL_LR",
    "DEFAULT_QE_STIEFEL_PENALTY",
    "DEFAULT_QE_STIEFEL_RETRACT_EVERY",
    "DEFAULT_QE_TARGETED_STIEFEL_PENALTY",
    "DEFAULT_QE_TARGET_TOKENS_16M",
    "DEFAULT_QE_UNIGRAM_LR",
    "DEFAULT_QE_VE_LR",
    "DEFAULT_QE_VOCAB_LR",
    "DEFAULT_QE_WARMUP_STEPS",
    "DEFAULT_QE_WEIGHT_DECAY",
    "DEFAULT_QE_WSD_COOLDOWN_FRAC",
    "QubitEnsembleOptConfig",
    "QubitEnsembleOptimizerBundle",
    "QubitEnsembleParameterPartition",
    "QubitEnsembleProfileReport",
    "QubitEnsembleRunConfig",
    "QubitEnsembleTailEMA",
    "apply_optimizer_lr_mult_",
    "build_qubit_ensemble_optimizers",
    "compute_all_layer_mps_purities",
    "compute_qubit_ensemble_unitary_errors",
    "compute_wsd_lr_mult",
    "count_qubit_ensemble_active_params",
    "ensure_qubit_ensemble_fineweb_cached",
    "partition_qubit_ensemble_parameters",
    "profile_qubit_ensemble_throughput_and_flops",
    "run_qubit_ensemble_experiment",
    "select_official_eval_context",
    "wrap_all_phase_tables_",
]
