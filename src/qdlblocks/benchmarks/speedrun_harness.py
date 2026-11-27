"""Standardized Zero-Data-Peek FineWeb Wall-Clock Speedrun Harness (`Milestone M2` / `F4`–`F7`).

When to Use This Building Block:
- Use `run_speedrun_benchmark(adapter, config)` to benchmark any `QuantumDLBlocks` architecture
  (`CompiledLeaderboardClassicalGPT`, `QubitEnsembleEntangledGPT`, `Wave88`, `Wave90`,
  cold-start `ParsevalMuPNGramSpeedrunGPT`, `LoopedQubitEnsembleGPT`, `BlockDiffusionQuantumGPT`)
  on Official `FineWeb` under identical zero-data-peek Step-0 legality, `Rep64K` screening, and
  threshold-triggered Official `10,485,760`-token Shard-0 certification (`4.5, 4.0, 3.5, 3.28`).

Why It Was Built & Provenance (`Milestone M2` / `PROJECT.md § Interface Contracts`):
- Replaces inconsistent per-wave timing loops (some of which created `BOSAlignedMultiShardStreamer`
  before Step-0 eval or included `Rep64K` eval time inside `train_wall_s`) with one audited harness:
  1. Active `_TrainingShardReadSpy` + two-shard-path Step-0 determinism verification (`Model B`
     audited and freed prior to `Model A` to prevent double-VRAM peaks).
  2. `BOSAlignedMultiShardStreamer` instantiated strictly *after* Step-0 eval and `StandardizedExperimentLogger`
     initialization.
  3. Exact `train_wall_s` vs. `total_wall_with_eval_s` separation.
  4. Hysteresis-gated `Rep64K` -> Official `10.49M` crossing records (`"reached"` vs.
     `"unreached_within_budget"` with `best_achieved_val_ce` and `ceiling_tokens_m`).
"""

from __future__ import annotations

import builtins
from dataclasses import asdict, dataclass, field, replace
import gc
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Literal, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor, nn

from .active_compute_and_eval_normalizer import compute_active_dense_tflops
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .model_card import DEFAULT_LIVE_LOGS_DIR, DEFAULT_MODEL_CARDS_DIR
from .qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH, DEFAULT_SHARD0_VAL_TOKENS, DEFAULT_VALID_VOCAB_SIZE
from .roofline_h100_projector import (
    _infer_hidden_dim,
    _infer_num_layers,
    estimate_step_hbm_bytes,
    measure_model_step_flops,
    partition_model_parameter_bytes,
)
from .speedrun_adapters import (
    BlockDiffusionSpeedrunAdapter,
    ClassicalSpeedrunAdapter,
    LoopedQubitEnsembleSpeedrunAdapter,
    ParsevalMuPSpeedrunAdapter,
    QubitEnsembleSpeedrunAdapter,
    Wave88KetFlowSpeedrunAdapter,
    Wave90DeepQuantumSpeedrunAdapter,
    load_rep64k_or_synthetic_pack,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    PackingStrategyMode,
    discover_available_fineweb_shards,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_SPEEDRUN_TARGETS: tuple[float, ...] = (4.5, 4.0, 3.5, 3.28)
DEFAULT_SPEEDRUN_SEQ_LEN: int = 1024
DEFAULT_SPEEDRUN_BATCH_TOKENS: int = 16_384
DEFAULT_SPEEDRUN_EVAL_INTERVAL_TOKENS: int = 2_048_000
DEFAULT_SPEEDRUN_LOG_EVERY_STEPS: int = 25
DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE: int = 16
DEFAULT_SPEEDRUN_REP64K_HYSTERESIS_NATS: float = 0.03
DEFAULT_SPEEDRUN_REP64K_RECHECK_DELTA_NATS: float = 0.015
DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS: int = 2
DEFAULT_SPEEDRUN_STEP0_DETERMINISM_ATOL: float = 1.0e-5
DEFAULT_SPEEDRUN_OFFICIAL_VAL_TOKENS: int = DEFAULT_SHARD0_VAL_TOKENS
DEFAULT_SPEEDRUN_VALID_VOCAB_SIZE: int = DEFAULT_VALID_VOCAB_SIZE
DEFAULT_SPEEDRUN_MAX_SHARDS: int = 9
FINEWEB_SHARD_TOKENS_APPROX: int = 100_000_000
BYTES_PER_MIB: float = 1024.0 * 1024.0

FinalCertifyPolicy = Literal["always", "if_none_or_eligible", "never"]


class ZeroDataPeekViolationError(RuntimeError):
    """Raised when an adapter touches training shards or `BOSAlignedMultiShardStreamer` before Step 0."""


@dataclass(frozen=True)
class SpeedrunConfig:
    """Master configuration for `run_speedrun_benchmark` (`<= 8` args per harness fn)."""

    run_key: str
    wave_id: str = "W92"
    plan_id: str = "EXPERIMENT_PLAN_113"
    hypothesis_intent: str = ""
    targets: tuple[float, ...] = DEFAULT_SPEEDRUN_TARGETS
    max_tokens: int = 16_384_000
    max_wall_s: float = 0.0
    stop_when_all_targets_reached: bool = True
    seq_len: int = DEFAULT_SPEEDRUN_SEQ_LEN
    batch_tokens: int = DEFAULT_SPEEDRUN_BATCH_TOKENS
    micro_batch_size: int = 4
    eval_interval_tokens: int = DEFAULT_SPEEDRUN_EVAL_INTERVAL_TOKENS
    eval_batch_size: int = DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE
    log_every_steps: int = DEFAULT_SPEEDRUN_LOG_EVERY_STEPS
    rep64k_hysteresis_nats: float = DEFAULT_SPEEDRUN_REP64K_HYSTERESIS_NATS
    rep64k_recheck_delta_nats: float = DEFAULT_SPEEDRUN_REP64K_RECHECK_DELTA_NATS
    certify_official_10m: bool = True
    certify_final_policy: FinalCertifyPolicy = "if_none_or_eligible"
    max_eval_10m_tokens: int = DEFAULT_SPEEDRUN_OFFICIAL_VAL_TOKENS
    packing_mode: PackingStrategyMode = "bos_aligned_100pct"
    train_shard_paths: tuple[Path, ...] | None = None
    val_shard_path: Path = DEFAULT_FINEWEB_VAL_PATH
    max_shards: int = DEFAULT_SPEEDRUN_MAX_SHARDS
    synthetic_tokens: int = 0
    require_zero_data_peek: bool = True
    allow_non_speedrun_legal: bool = False
    verify_step0_determinism: bool = True
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    compile_model: bool = True
    live_logs_dir: Path | None = None
    model_cards_dir: Path | None = None
    out_json: Path | None = None
    sync_webui: bool = False
    post_measure_hook: Callable[[Any], None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class SpeedrunThresholdRecord:
    """Single target-CE crossing record (`reached` vs. `unreached_within_budget`)."""

    target_val_ce: float
    status: Literal["reached", "unreached_within_budget"]
    reached: bool
    step: int | None
    tokens_m: float | None
    train_wall_s: float | None
    train_wall_min: float | None
    total_wall_with_eval_s: float | None
    official_10m_val_ce: float | None
    official_top1_acc: float | None
    rep64k_val_ce: float | None
    steady_tok_per_s: float | None
    best_achieved_val_ce: float
    ceiling_tokens_m: float
    gpu_name: str


@dataclass
class SpeedrunReport:
    """Full `SpeedrunHarness` report strictly separating `"measured"` from `"projected_8xh100"`."""

    run_key: str
    model_name: str
    arch_family: str
    gpu_name: str
    zero_data_peek_legal: bool
    zero_data_peek_verified: bool
    speedrun_legal: bool
    step0_val_ce_65k: float
    status: str
    thresholds: list[SpeedrunThresholdRecord] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)
    projected_8xh100: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize report while preserving top-level `"measured"` vs. `"projected_8xh100"` separation."""
        return {
            "schema_version": "1.0",
            "run_key": self.run_key,
            "model_name": self.model_name,
            "arch_family": self.arch_family,
            "gpu_name": self.gpu_name,
            "zero_data_peek_legal": self.zero_data_peek_legal,
            "zero_data_peek_verified": self.zero_data_peek_verified,
            "speedrun_legal": self.speedrun_legal,
            "step0_val_ce_65k": self.step0_val_ce_65k,
            "status": self.status,
            "thresholds": [asdict(t) for t in self.thresholds],
            "measured": dict(self.measured),
            "projected_8xh100": dict(self.projected_8xh100) if self.projected_8xh100 is not None else None,
        }


@runtime_checkable
class SpeedrunModelAdapter(Protocol):
    """Minimal polymorphic adapter contract (`PROJECT.md § Interface Contracts`)."""

    name: str
    total_params: int
    active_dense_params: int
    zero_data_peek_legal: bool

    def build_fresh_model(self, device: torch.device) -> nn.Module: ...
    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor: ...
    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float: ...
    def eval_official_10m(self) -> dict[str, Any]: ...


class _TrainingShardReadSpy:
    """Context manager intercepting file/memmap/streamer training-shard reads prior to Step 0."""

    def __init__(self, forbidden_paths: tuple[Path | str, ...] = ()) -> None:
        self.forbidden_paths = {str(Path(p).resolve()) for p in forbidden_paths}
        self.forbidden_names = {Path(p).name for p in forbidden_paths}
        self.violations: list[str] = []
        self._orig: dict[str, Any] = {}

    def _is_forbidden_path(self, candidate: Any) -> str | None:
        if isinstance(candidate, bytes):
            candidate = candidate.decode("utf-8", errors="ignore")
        elif isinstance(candidate, os.PathLike):
            candidate = os.fspath(candidate)
            if isinstance(candidate, bytes):
                candidate = candidate.decode("utf-8", errors="ignore")
        if not isinstance(candidate, (str, Path)):
            return None
        p = Path(candidate)
        name = p.name
        if name in self.forbidden_names or name.startswith("fineweb_train_") or (
            name.startswith("train_") and name.endswith(".bin")
        ):
            return str(candidate)
        try:
            res = str(p.resolve())
            if res in self.forbidden_paths:
                return res
        except Exception:
            pass
        return None

    def _record_if_forbidden(self, op_name: str, target: Any) -> None:
        hit = self._is_forbidden_path(target)
        if hit is not None:
            self.violations.append(f"{op_name}:{hit}")

    def __enter__(self) -> _TrainingShardReadSpy:
        spy = self
        orig_open = builtins.open
        orig_io_open = io.open
        orig_os_open = os.open
        orig_path_open = Path.open
        orig_path_rb = Path.read_bytes
        orig_path_rt = Path.read_text
        orig_memmap = np.memmap
        orig_fromfile = np.fromfile
        orig_npload = np.load
        orig_tload = torch.load
        orig_tfromfile = torch.from_file
        orig_streamer_init = BOSAlignedMultiShardStreamer.__init__

        def wrapped_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("builtins.open", file)
            return orig_open(file, *args, **kwargs)

        def wrapped_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("io.open", file)
            return orig_io_open(file, *args, **kwargs)

        def wrapped_os_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
            spy._record_if_forbidden("os.open", path)
            return orig_os_open(path, flags, mode, *args, **kwargs)

        def wrapped_path_open(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("Path.open", path_self)
            return orig_path_open(path_self, *args, **kwargs)

        def wrapped_path_rb(path_self: Path) -> bytes:
            spy._record_if_forbidden("Path.read_bytes", path_self)
            return orig_path_rb(path_self)

        def wrapped_path_rt(path_self: Path, *args: Any, **kwargs: Any) -> str:
            spy._record_if_forbidden("Path.read_text", path_self)
            return orig_path_rt(path_self, *args, **kwargs)

        def wrapped_memmap(filename: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("np.memmap", filename)
            return orig_memmap(filename, *args, **kwargs)

        def wrapped_fromfile(file: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("np.fromfile", file)
            return orig_fromfile(file, *args, **kwargs)

        def wrapped_npload(file: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("np.load", file)
            return orig_npload(file, *args, **kwargs)

        def wrapped_tload(f: Any, *args: Any, **kwargs: Any) -> Any:
            spy._record_if_forbidden("torch.load", f)
            return orig_tload(f, *args, **kwargs)

        def wrapped_tfromfile(*args: Any, **kwargs: Any) -> Any:
            target = args[0] if args else kwargs.get("filename", "")
            spy._record_if_forbidden("torch.from_file", target)
            return orig_tfromfile(*args, **kwargs)

        def wrapped_streamer_init(st_self: Any, *args: Any, **kwargs: Any) -> Any:
            spy.violations.append("BOSAlignedMultiShardStreamer.__init__")
            sp = kwargs.get("shard_paths", args[0] if args else None)
            if sp is not None and len(sp) == 0:
                return None
            return orig_streamer_init(st_self, *args, **kwargs)

        self._orig = {
            "open": orig_open,
            "io_open": orig_io_open,
            "os_open": orig_os_open,
            "path_open": orig_path_open,
            "path_rb": orig_path_rb,
            "path_rt": orig_path_rt,
            "memmap": orig_memmap,
            "fromfile": orig_fromfile,
            "npload": orig_npload,
            "tload": orig_tload,
            "tfromfile": orig_tfromfile,
            "streamer_init": orig_streamer_init,
        }
        builtins.open = wrapped_open  # type: ignore[assignment]
        io.open = wrapped_io_open  # type: ignore[assignment]
        os.open = wrapped_os_open  # type: ignore[assignment]
        Path.open = wrapped_path_open  # type: ignore[method-assign]
        Path.read_bytes = wrapped_path_rb  # type: ignore[method-assign]
        Path.read_text = wrapped_path_rt  # type: ignore[method-assign]
        np.memmap = wrapped_memmap  # type: ignore[misc]
        np.fromfile = wrapped_fromfile  # type: ignore[assignment]
        np.load = wrapped_npload  # type: ignore[assignment]
        torch.load = wrapped_tload
        torch.from_file = wrapped_tfromfile
        BOSAlignedMultiShardStreamer.__init__ = wrapped_streamer_init  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        builtins.open = self._orig["open"]
        io.open = self._orig["io_open"]
        os.open = self._orig["os_open"]
        Path.open = self._orig["path_open"]  # type: ignore[method-assign]
        Path.read_bytes = self._orig["path_rb"]  # type: ignore[method-assign]
        Path.read_text = self._orig["path_rt"]  # type: ignore[method-assign]
        np.memmap = self._orig["memmap"]  # type: ignore[misc]
        np.fromfile = self._orig["fromfile"]
        np.load = self._orig["npload"]
        torch.load = self._orig["tload"]
        torch.from_file = self._orig["tfromfile"]
        BOSAlignedMultiShardStreamer.__init__ = self._orig["streamer_init"]  # type: ignore[method-assign]


def _seed_everything(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _coerce_eval_ce(val: Any) -> float:
    if isinstance(val, dict):
        return float(val["val_ce"])
    return float(val)


def verify_zero_data_peek_step0(
    adapter: SpeedrunModelAdapter,
    val_pack: tuple[Tensor, Tensor],
    config: SpeedrunConfig,
    train_shard_paths: tuple[Path, ...] = (),
) -> tuple[nn.Module, float, dict[str, Any]]:
    """Verify Step-0 model init + `Rep64K` eval touch zero training shards (`<= 8` args)."""
    if not bool(adapter.zero_data_peek_legal):
        msg = f"Adapter {adapter.name!r} has zero_data_peek_legal=False (cannot run legal speedrun)."
        if config.require_zero_data_peek and not config.allow_non_speedrun_legal:
            raise ZeroDataPeekViolationError(msg)

    dev = torch.device(config.device)
    adv_paths = tuple(train_shard_paths) + (Path("/__adversarial_unreadable_train_shard_999999.bin"),)
    violations: list[str] = []
    ce_b: float | None = None

    if config.verify_step0_determinism:
        _seed_everything(config.seed)
        with _TrainingShardReadSpy(adv_paths) as spy_b:
            model_b = adapter.build_fresh_model(dev)
            ce_b = _coerce_eval_ce(adapter.eval_rep64k(val_pack))
        violations.extend(spy_b.violations)
        del model_b
        if hasattr(adapter, "model"):
            adapter.model = None  # type: ignore[attr-defined]
        if hasattr(adapter, "optimizers"):
            adapter.optimizers = []  # type: ignore[attr-defined]
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    _seed_everything(config.seed)
    with _TrainingShardReadSpy(tuple(train_shard_paths)) as spy_a:
        model_a = adapter.build_fresh_model(dev)
        ce_a = _coerce_eval_ce(adapter.eval_rep64k(val_pack))
    violations.extend(spy_a.violations)

    ce_diff = abs(ce_a - ce_b) if ce_b is not None else 0.0
    det_ok = (ce_b is None) or (ce_diff <= DEFAULT_SPEEDRUN_STEP0_DETERMINISM_ATOL)
    spy_clean = len(violations) == 0
    verified = bool(adapter.zero_data_peek_legal) and spy_clean and det_ok

    if not spy_clean and config.require_zero_data_peek:
        raise ZeroDataPeekViolationError(f"Pre-Step-0 training shard read violation(s): {violations}")
    if not det_ok and config.require_zero_data_peek and not config.allow_non_speedrun_legal:
        raise ZeroDataPeekViolationError(
            f"Step-0 determinism failed across shard paths: ce_a={ce_a:.6f}, ce_b={ce_b:.6f}"
        )

    audit = {
        "zero_data_peek_legal": bool(adapter.zero_data_peek_legal),
        "verified": verified,
        "spy_clean": spy_clean,
        "determinism_ok": det_ok,
        "step0_ce_a": round(ce_a, 6),
        "step0_ce_b": round(ce_b, 6) if ce_b is not None else None,
        "ce_diff": round(ce_diff, 8),
        "violations": violations,
    }
    return model_a, ce_a, audit


def _resolve_train_shards(config: SpeedrunConfig) -> tuple[Path, ...]:
    if config.synthetic_tokens > 0:
        return ()
    if config.train_shard_paths is not None:
        return tuple(Path(p) for p in config.train_shard_paths)
    shards_needed = max(
        1,
        min(int(config.max_shards), math.ceil(float(config.max_tokens) / float(FINEWEB_SHARD_TOKENS_APPROX))),
    )
    try:
        return discover_available_fineweb_shards(max_shards=shards_needed)
    except FileNotFoundError:
        from .qubit_ensemble_runner import ensure_qubit_ensemble_fineweb_cached

        _, train_paths = ensure_qubit_ensemble_fineweb_cached(max_shards=shards_needed)
        return train_paths


def _create_training_source(
    config: SpeedrunConfig,
    train_paths: tuple[Path, ...],
    batch_seqs: int,
) -> tuple[BOSAlignedMultiShardStreamer | None, Tensor | None]:
    if config.synthetic_tokens > 0:
        from .fineweb_stream import generate_contextual_zipf_shard

        arr = generate_contextual_zipf_shard(
            max(4096, int(config.synthetic_tokens)),
            vocab_size=DEFAULT_SPEEDRUN_VALID_VOCAB_SIZE,
            shard_idx=1,
        )
        return None, torch.from_numpy(arr.astype("int64"))
    return (
        BOSAlignedMultiShardStreamer(
            shard_paths=train_paths,
            packing_mode=config.packing_mode,
            max_streams=max(64, int(batch_seqs)),
        ),
        None,
    )


def _next_train_batch(
    streamer: BOSAlignedMultiShardStreamer | None,
    synth_tokens: Tensor | None,
    step: int,
    batch_seqs: int,
    seq_len: int,
) -> tuple[Tensor, Tensor]:
    if streamer is not None:
        xb, yb, _ = streamer.sample_sequential_batch(
            step_idx=step - 1, batch_size=batch_seqs, seq_len=seq_len, device=torch.device("cpu")
        )
        return xb, yb
    assert synth_tokens is not None
    need = batch_seqs * seq_len + 1
    avail = max(1, int(synth_tokens.numel()) - need)
    start = ((step - 1) * batch_seqs * seq_len) % avail
    sl = synth_tokens[start : start + need]
    return sl[:-1].view(batch_seqs, seq_len), sl[1:].view(batch_seqs, seq_len)


def _build_threshold_records(
    sorted_targets: list[float],
    certified: dict[float, SpeedrunThresholdRecord],
    best_overall_ce: float,
    actual_tokens_m: float,
    steady_tok_per_s: float,
    gpu_name: str,
) -> list[SpeedrunThresholdRecord]:
    records: list[SpeedrunThresholdRecord] = []
    for tgt in sorted_targets:
        if tgt in certified:
            records.append(certified[tgt])
        else:
            records.append(
                SpeedrunThresholdRecord(
                    target_val_ce=float(tgt),
                    status="unreached_within_budget",
                    reached=False,
                    step=None,
                    tokens_m=None,
                    train_wall_s=None,
                    train_wall_min=None,
                    total_wall_with_eval_s=None,
                    official_10m_val_ce=None,
                    official_top1_acc=None,
                    rep64k_val_ce=round(best_overall_ce, 6),
                    steady_tok_per_s=round(steady_tok_per_s, 1),
                    best_achieved_val_ce=round(best_overall_ce, 6),
                    ceiling_tokens_m=round(actual_tokens_m, 6),
                    gpu_name=gpu_name,
                )
            )
    return records


def _collect_model_roofline_telemetry(
    model: nn.Module,
    adapter: SpeedrunModelAdapter,
    config: SpeedrunConfig,
    active_p: int,
    eff_batch_tokens: int,
    steady_tok_per_s: float,
    avg_tok_per_s: float,
) -> dict[str, Any]:
    """Collect real model layer/width/FP8/parameter-partition/FLOP/HBM telemetry (`<= 8` args)."""
    n_layers = int(getattr(adapter, "num_layers", 0) or _infer_num_layers(model))
    hidden_dim = int(getattr(adapter, "embed_dim", 0) or _infer_hidden_dim(model))
    uses_fp8 = bool(
        getattr(adapter, "uses_fp8", False)
        or getattr(model, "use_fp8_head", False)
        or getattr(getattr(model, "cfg", None), "use_fp8", False)
    )
    mb = max(1, int(config.micro_batch_size))
    seq_t = max(8, int(config.seq_len))
    grad_accum = max(1, eff_batch_tokens // max(1, mb * seq_t))
    part = partition_model_parameter_bytes(model, num_layers=n_layers)
    fwd_bwd_flops, fwd_1, bwd_1, flop_source = measure_model_step_flops(
        model, active_p, seq_t, eff_batch_tokens
    )
    hbm_bytes = estimate_step_hbm_bytes(active_p, part, eff_batch_tokens, n_layers, hidden_dim, grad_accum)
    eff_tps = steady_tok_per_s if steady_tok_per_s > 0.0 else avg_tok_per_s
    step_ms = (float(eff_batch_tokens) / max(1.0, eff_tps)) * 1000.0
    return {
        "num_layers": n_layers,
        "hidden_dim": hidden_dim,
        "uses_fp8": uses_fp8,
        "micro_batch_size": mb,
        "grad_accum": grad_accum,
        "step_time_ms": round(step_ms, 3),
        "muon_param_bytes": float(part.muon_param_bytes),
        "adam_param_bytes": float(part.adam_param_bytes),
        "embed_param_bytes": float(part.embed_param_bytes),
        "polar_express_flops": float(part.polar_express_flops),
        "layer_muon_shapes": [[lay, list(shp)] for lay, shp in part.layer_muon_shapes],
        "fwd_bwd_flops": float(fwd_bwd_flops),
        "fwd_flops": float(fwd_1 * float(mb)),
        "bwd_flops": float(bwd_1 * float(mb)),
        "flop_source": flop_source,
        "hbm_bytes_est": float(hbm_bytes),
    }


def run_speedrun_benchmark(
    adapter: SpeedrunModelAdapter,
    config: SpeedrunConfig,
) -> SpeedrunReport:
    """Execute zero-data-peek FineWeb speedrun benchmark & threshold certification (`<= 8` args)."""
    dev = torch.device(config.device)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    batch_seqs = max(1, int(config.batch_tokens) // max(1, int(config.seq_len)))
    eff_batch_tokens = batch_seqs * int(config.seq_len)
    total_steps = max(1, math.ceil(float(config.max_tokens) / float(eff_batch_tokens)))

    if hasattr(adapter, "configure_run"):
        adapter.configure_run(replace(config, train_shard_paths=None), total_steps)  # type: ignore[attr-defined]

    train_paths = _resolve_train_shards(config)
    val_pack = load_rep64k_or_synthetic_pack(
        config.seq_len, config.synthetic_tokens, val_shard_path=config.val_shard_path
    )

    # Phase 0: Strict Zero-Data-Peek Step-0 Init + Rep64K Verification
    t_eval0 = time.perf_counter()
    model, step0_ce, peek_audit = verify_zero_data_peek_step0(adapter, val_pack, config, train_paths)
    if hasattr(adapter, "activate_post_step0_compile"):
        adapter.activate_post_step0_compile()  # type: ignore[attr-defined]

    total_p = int(getattr(adapter, "total_params", 0)) or sum(p.numel() for p in model.parameters())
    active_p = int(getattr(adapter, "active_dense_params", 0)) or total_p
    model_embed_dim = int(getattr(adapter, "embed_dim", 0) or _infer_hidden_dim(model))
    model_num_layers = int(getattr(adapter, "num_layers", 0) or _infer_num_layers(model))
    task_domain = "fineweb_speedrun" if config.synthetic_tokens <= 0 else "micro_verification"
    intent = ExperimentIntentSpec(
        run_key=config.run_key,
        wave_id=config.wave_id,
        plan_id=config.plan_id,
        task_domain=task_domain,
        hypothesis_intent=config.hypothesis_intent or f"Standardized FineWeb speedrun for {adapter.name}.",
        architecture_summary=str(getattr(adapter, "model_summary", "") or adapter.name),
        hardware_budget=gpu_name,
        arch_family=str(getattr(adapter, "arch_family", "quantum")),
        batch_size=batch_seqs,
        seq_len=int(config.seq_len),
        total_steps=total_steps,
        target_tokens_M=round(float(total_steps * eff_batch_tokens) / 1.0e6, 4),
        params_M=round(float(total_p) / 1.0e6, 4),
        active_dense_params_M=round(float(active_p) / 1.0e6, 4),
        embed_dim=model_embed_dim,
        num_layers=model_num_layers,
        schedule=str(getattr(adapter, "schedule_label", "wsd")),
    )
    logger = StandardizedExperimentLogger(
        intent,
        live_logs_dir=config.live_logs_dir or DEFAULT_LIVE_LOGS_DIR,
        model_cards_dir=config.model_cards_dir or DEFAULT_MODEL_CARDS_DIR,
    )
    logger.log_eval(0, {"tokens_M": 0.0, "val_ce": step0_ce, "val_ppl": math.exp(min(20.0, step0_ce)), "tok_per_s": 0.0})
    print(f"[{config.run_key}] Step 0 | Rep64K CE: {step0_ce:.4f} | zero_peek={peek_audit['verified']}", flush=True)
    eval_wall_total_s = max(0.0, time.perf_counter() - t_eval0)

    # Phase 1: Instantiate Training Shard Streamer STRICTLY AFTER Step-0 Verification!
    streamer, synth_train = _create_training_source(config, train_paths, batch_seqs)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    sorted_targets = sorted((float(t) for t in config.targets), reverse=True)
    certified: dict[float, SpeedrunThresholdRecord] = {}
    last_failed_rep64k: dict[float, float] = {}
    eval_history: list[dict[str, Any]] = [{"step": 0, "tokens_M": 0.0, "rep64k_val_ce": round(step0_ce, 6)}]

    train_wall_s = 0.0
    steady_wall_s = 0.0
    steady_tokens = 0
    best_rep64k_ce = float(step0_ce)
    best_official_ce: float | None = None
    final_official_res: dict[str, Any] | None = None
    last_eval_tokens = 0
    official_eval_count = 0
    last_step_checked_official = -1
    last_step = 0
    status = "completed"

    for step in range(1, total_steps + 1):
        last_step = step
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_step0 = time.perf_counter()
        batch = _next_train_batch(streamer, synth_train, step, batch_seqs, int(config.seq_len))
        lr_mult = float(adapter.prepare_for_step(step, total_steps)) if hasattr(adapter, "prepare_for_step") else 1.0  # type: ignore[attr-defined]
        loss_t = adapter.step_batch(batch)
        if hasattr(adapter, "finalize_step"):
            adapter.finalize_step(step, total_steps)  # type: ignore[attr-defined]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_step = max(1.0e-6, time.perf_counter() - t_step0)

        train_wall_s += dt_step
        if step > DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS or total_steps <= DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS:
            steady_wall_s += dt_step
            steady_tokens += eff_batch_tokens

        consumed = step * eff_batch_tokens
        tokens_m = float(consumed) / 1.0e6
        steady_tps = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(eff_batch_tokens) / dt_step

        t_post0 = time.perf_counter()
        if step == 1 or (step % max(1, int(config.log_every_steps)) == 0) or step == total_steps:
            train_ce = float(loss_t.detach().item()) if isinstance(loss_t, Tensor) else float(loss_t)
            step_tps = float(eff_batch_tokens) / dt_step
            logger.log_step(
                step, train_ce=train_ce, tok_per_s=step_tps,
                lr_mult=lr_mult, elapsed_min=train_wall_s / 60.0, tokens_M=tokens_m,
            )
            print(
                f"[{config.run_key}] Step {step}/{total_steps} ({tokens_m:.3f}M tok) | "
                f"Train CE: {train_ce:.4f} | {step_tps:,.1f} tok/s | wall={train_wall_s/60.0:.2f}m",
                flush=True,
            )

        wall_hit = config.max_wall_s > 0.0 and train_wall_s >= float(config.max_wall_s)
        need_eval = (consumed - last_eval_tokens >= int(config.eval_interval_tokens)) or (step == total_steps) or wall_hit
        if need_eval:
            eval_ctx = adapter.eval_context() if hasattr(adapter, "eval_context") else None  # type: ignore[attr-defined]
            if eval_ctx is not None:
                with eval_ctx:
                    rep_ce = _coerce_eval_ce(adapter.eval_rep64k(val_pack))
            else:
                rep_ce = _coerce_eval_ce(adapter.eval_rep64k(val_pack))
            best_rep64k_ce = min(best_rep64k_ce, rep_ce)
            last_eval_tokens = consumed
            logger.log_eval(
                step,
                {
                    "tokens_M": tokens_m,
                    "val_ce": rep_ce,
                    "val_ppl": math.exp(min(20.0, rep_ce)),
                    "tok_per_s": steady_tps,
                    "elapsed_min": train_wall_s / 60.0,
                },
            )
            print(f"[{config.run_key}] Eval Step {step} ({tokens_m:.3f}M tok) | Rep64K CE: {rep_ce:.4f}", flush=True)
            eval_history.append({"step": step, "tokens_M": round(tokens_m, 4), "rep64k_val_ce": round(rep_ce, 6)})

            eligible = [
                tgt for tgt in sorted_targets
                if tgt not in certified
                and rep_ce <= tgt + float(config.rep64k_hysteresis_nats)
                and (
                    tgt not in last_failed_rep64k
                    or rep_ce <= tgt
                    or rep_ce <= last_failed_rep64k[tgt] - float(config.rep64k_recheck_delta_nats)
                )
            ]
            if eligible and config.certify_official_10m:
                if eval_ctx is not None:
                    with eval_ctx:
                        off_res = adapter.eval_official_10m()
                else:
                    off_res = adapter.eval_official_10m()
                official_eval_count += 1
                last_step_checked_official = step
                final_official_res = dict(off_res)
                off_ce = float(off_res["val_ce"])
                off_top1 = float(off_res.get("top1_acc", 0.0))
                best_official_ce = off_ce if best_official_ce is None else min(best_official_ce, off_ce)
                logger.log_official_shard0(
                    step, {**off_res, "tokens_M": tokens_m, "train_wall_s": round(train_wall_s, 3)}
                )
                print(
                    f"[{config.run_key}] Official 10.49M @ Step {step} ({tokens_m:.3f}M tok): "
                    f"Val CE={off_ce:.4f} | Top-1={off_top1:.2f}%",
                    flush=True,
                )
                for tgt in sorted_targets:
                    if tgt in certified:
                        continue
                    if off_ce <= tgt:
                        cur_total_wall = train_wall_s + eval_wall_total_s + (time.perf_counter() - t_post0)
                        certified[tgt] = SpeedrunThresholdRecord(
                            target_val_ce=float(tgt),
                            status="reached",
                            reached=True,
                            step=step,
                            tokens_m=round(tokens_m, 4),
                            train_wall_s=round(train_wall_s, 4),
                            train_wall_min=round(train_wall_s / 60.0, 5),
                            total_wall_with_eval_s=round(cur_total_wall, 4),
                            official_10m_val_ce=round(off_ce, 6),
                            official_top1_acc=round(off_top1, 4),
                            rep64k_val_ce=round(rep_ce, 6),
                            steady_tok_per_s=round(steady_tps, 1),
                            best_achieved_val_ce=round(best_official_ce, 6),
                            ceiling_tokens_m=round(tokens_m, 4),
                            gpu_name=gpu_name,
                        )
                    elif tgt in eligible:
                        last_failed_rep64k[tgt] = rep_ce

            eval_wall_total_s += max(0.0, time.perf_counter() - t_post0)
            if config.stop_when_all_targets_reached and sorted_targets and len(certified) == len(sorted_targets):
                status = "early_stopped_all_targets"
                break
            if wall_hit:
                status = "wall_limit_reached"
                break
        else:
            eval_wall_total_s += max(0.0, time.perf_counter() - t_post0)

    actual_tokens_m = float(last_step * eff_batch_tokens) / 1.0e6
    steady_tok_per_s = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else 0.0
    need_final_cert = (
        config.certify_official_10m
        and last_step_checked_official != last_step
        and (
            config.certify_final_policy == "always"
            or (config.certify_final_policy == "if_none_or_eligible" and official_eval_count == 0)
        )
    )
    if need_final_cert:
        t_fin0 = time.perf_counter()
        eval_ctx = adapter.eval_context() if hasattr(adapter, "eval_context") else None  # type: ignore[attr-defined]
        off_res = (lambda: adapter.eval_official_10m())() if eval_ctx is None else None
        if eval_ctx is not None:
            with eval_ctx:
                off_res = adapter.eval_official_10m()
        assert off_res is not None
        final_official_res = dict(off_res)
        off_ce = float(off_res["val_ce"])
        off_top1 = float(off_res.get("top1_acc", 0.0))
        best_official_ce = off_ce if best_official_ce is None else min(best_official_ce, off_ce)
        logger.log_official_shard0(last_step, {**off_res, "tokens_M": actual_tokens_m, "train_wall_s": round(train_wall_s, 3)})
        eval_wall_total_s += max(0.0, time.perf_counter() - t_fin0)
        for tgt in sorted_targets:
            if tgt not in certified and off_ce <= tgt:
                certified[tgt] = SpeedrunThresholdRecord(
                    target_val_ce=float(tgt),
                    status="reached",
                    reached=True,
                    step=last_step,
                    tokens_m=round(actual_tokens_m, 4),
                    train_wall_s=round(train_wall_s, 4),
                    train_wall_min=round(train_wall_s / 60.0, 5),
                    total_wall_with_eval_s=round(train_wall_s + eval_wall_total_s, 4),
                    official_10m_val_ce=round(off_ce, 6),
                    official_top1_acc=round(off_top1, 4),
                    rep64k_val_ce=round(best_rep64k_ce, 6),
                    steady_tok_per_s=round(steady_tok_per_s, 1),
                    best_achieved_val_ce=round(best_official_ce, 6),
                    ceiling_tokens_m=round(actual_tokens_m, 4),
                    gpu_name=gpu_name,
                )

    best_overall = best_official_ce if best_official_ce is not None else best_rep64k_ce
    threshold_records = _build_threshold_records(
        sorted_targets, certified, best_overall, actual_tokens_m, steady_tok_per_s, gpu_name
    )
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / BYTES_PER_MIB) if dev.type == "cuda" else 0.0
    total_wall_with_eval_s = train_wall_s + eval_wall_total_s
    avg_tok_per_s = float(last_step * eff_batch_tokens) / max(1.0e-6, train_wall_s)
    roofline_tel = _collect_model_roofline_telemetry(
        model, adapter, config, active_p, eff_batch_tokens, steady_tok_per_s, avg_tok_per_s
    )

    measured = {
        "gpu_name": gpu_name,
        "total_params": total_p,
        "active_dense_params": active_p,
        "total_params_m": round(float(total_p) / 1.0e6, 4),
        "active_dense_params_m": round(float(active_p) / 1.0e6, 4),
        "seq_len": int(config.seq_len),
        "batch_tokens": eff_batch_tokens,
        "total_steps": last_step,
        "total_tokens_m": round(actual_tokens_m, 4),
        "compute_tflops": compute_active_dense_tflops(float(active_p) / 1.0e6, actual_tokens_m),
        "train_wall_s": round(train_wall_s, 4),
        "train_wall_min": round(train_wall_s / 60.0, 5),
        "eval_wall_total_s": round(eval_wall_total_s, 4),
        "total_wall_with_eval_s": round(total_wall_with_eval_s, 4),
        "avg_tok_per_s": round(avg_tok_per_s, 1),
        "steady_tok_per_s": round(steady_tok_per_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_vram_gib": round(peak_vram_mb / 1024.0, 4),
        **roofline_tel,
        "best_rep64k_val_ce": round(best_rep64k_ce, 6),
        "best_official_10m_val_ce": round(best_official_ce, 6) if best_official_ce is not None else None,
        "final_official_10m_val_ce": round(float(final_official_res["val_ce"]), 6) if final_official_res else None,
        "final_official_top1_acc": round(float(final_official_res.get("top1_acc", 0.0)), 4) if final_official_res else None,
        "official_eval_calls": official_eval_count + (1 if need_final_cert else 0),
        "thresholds": [asdict(t) for t in threshold_records],
        "eval_history": eval_history,
        "official_10m_milestones": list(logger.official_10m_milestones),
        "zero_data_peek_audit": peek_audit,
        "zero_data_peek_verified": bool(peek_audit["verified"]),
    }
    report = SpeedrunReport(
        run_key=config.run_key,
        model_name=adapter.name,
        arch_family=str(getattr(adapter, "arch_family", "quantum")),
        gpu_name=gpu_name,
        zero_data_peek_legal=bool(adapter.zero_data_peek_legal),
        zero_data_peek_verified=bool(peek_audit["verified"]),
        speedrun_legal=bool(peek_audit["verified"]),
        step0_val_ce_65k=round(step0_ce, 6),
        status=status,
        thresholds=threshold_records,
        measured=measured,
        projected_8xh100=None,
    )
    if config.post_measure_hook is not None:
        config.post_measure_hook(report)
    logger.finalize(extra_summary=report.to_dict())
    if config.out_json is not None:
        out_p = Path(config.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


__all__ = [
    "BlockDiffusionSpeedrunAdapter",
    "ClassicalSpeedrunAdapter",
    "DEFAULT_SPEEDRUN_BATCH_TOKENS",
    "DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE",
    "DEFAULT_SPEEDRUN_EVAL_INTERVAL_TOKENS",
    "DEFAULT_SPEEDRUN_LOG_EVERY_STEPS",
    "DEFAULT_SPEEDRUN_MAX_SHARDS",
    "DEFAULT_SPEEDRUN_OFFICIAL_VAL_TOKENS",
    "DEFAULT_SPEEDRUN_REP64K_HYSTERESIS_NATS",
    "DEFAULT_SPEEDRUN_REP64K_RECHECK_DELTA_NATS",
    "DEFAULT_SPEEDRUN_SEQ_LEN",
    "DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS",
    "DEFAULT_SPEEDRUN_STEP0_DETERMINISM_ATOL",
    "DEFAULT_SPEEDRUN_TARGETS",
    "DEFAULT_SPEEDRUN_VALID_VOCAB_SIZE",
    "LoopedQubitEnsembleSpeedrunAdapter",
    "ParsevalMuPSpeedrunAdapter",
    "QubitEnsembleSpeedrunAdapter",
    "SpeedrunConfig",
    "SpeedrunModelAdapter",
    "SpeedrunReport",
    "SpeedrunThresholdRecord",
    "Wave88KetFlowSpeedrunAdapter",
    "Wave90DeepQuantumSpeedrunAdapter",
    "ZeroDataPeekViolationError",
    "run_speedrun_benchmark",
    "verify_zero_data_peek_step0",
]
