#!/usr/bin/env python3
"""Option 2.6 `Ranks > 50` Tail Ablation & Conditional `4,000s` Race Runner (M4).

When to Use This Script:
- **Stage 1 50-Step Gate (`--stage1-check`)**: Enforces `--require-250w` (optional), runs
  `StrictQuantumDispatchMode` (Gate G4), `torch._dynamo.explain` (`0` graph breaks),
  Arm A Triton vs. fallback diffuse `S2` parity (`<= 1e-6`), Step-0 `_TrainingShardReadSpy`
  on `Rep64K` & Official `10.49M` Shard-0, and `50` compiled steps at `B=8, T=2048` reporting
  `steady_tok_per_s`, `peak_vram_gib`, `iso_err`, `nan_grad_steps`, and 3-group grad norms.
- **Phase 1 `50M`-Token Parallel Ablations (`--arm arm_a` on `cuda:0`, `--arm arm_b` on `cuda:1`)**:
  Shared `K = 64` Layer-0 frame, independent 3-group clipping (`--separate-group-clip`),
  100-step `grad_balance_history` (`GradNorm(Embed+Readout)/BB` & `GradNorm(Ngram)/BB`),
  `Option26TailManifoldEma`, and 4 exact 5-bucket calibrations (`raw`/`EMA` `Rep64K` & `Shard0-1M`).
- **Phase 2 Conditional `4,000s` Race (`--arm combined --continue-to-wall-s 4000 --schedule cosine_50pct`)**:
  Combines winning Arm A / Arm B upgrades with wall-clock-synchronized `Cosine 50%` cooldown.
"""

from __future__ import annotations

import os

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger  # noqa: E402
from qdlblocks.benchmarks.option26_calibration import (  # noqa: E402
    evaluate_option26_calibration_rep64k, evaluate_option26_calibration_shard0, query_gpu_power_limit_w,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.kernels.option26_readout_triton import align_vocab_size  # noqa: E402
from qdlblocks.kernels.option26_s2_diffuse_triton import (  # noqa: E402
    Op26S2DiffuseParams, can_use_s2_diffuse_triton, fallback_s2_diffuse_u8_ce_fwd, triton_s2_diffuse_u8_ce_fwd,
)
from qdlblocks.layers.option26_diffuse_homodyne import Option26DiffuseHomodynePlusReadout  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    OPTION26_DEFAULT_BOS_TOKEN_ID, OPTION26_DEFAULT_MAX_SEQ_LEN, OPTION26_DEFAULT_NUM_LAYERS,
    OPTION26_DEFAULT_VALID_VOCAB_SIZE, OPTION26_DEFAULT_VOCAB_SIZE, Option26HighwayConfig, Option26HighwayGPT,
)
from qdlblocks.models.option26_tail_optimizer import (  # noqa: E402
    OP26_TAIL_ADAM_NGRAM_LR, OP26_TAIL_ADAM_NGRAM_WD, Option26TailManifoldEma,
    Option26TailOptimizerConfig, Option26TailRiemannianOptimizer, build_option26_tail_optimizer,
)
from scripts.bench_option26_readouts import build_readout_variant  # noqa: E402
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GB_DIVISOR, S3_GIB_DIVISOR, S3_STEADY_WARMUP_SKIP_STEPS, discover_fineweb_train_shards,
)
from scripts.run_option26_ablations_and_race import (  # noqa: E402
    ABL_CALIB_SHARD0_TOKENS, ABL_RACE_MILESTONES_M, ABL_SLICE_TOKENS, ABL_STAGE1_STEPS, compute_schedule_lr_mult,
)
from scripts.run_option26_stage3_fineweb import (  # noqa: E402
    O26_S3_EMA_HORIZON, O26_S3_EMA_UPDATE, O26_S3_TARGET_TOKENS, Stage3Opt26Config,
    _format_telem_line, _run_milestone_bundle, _run_step0_under_spy, _run_with_ema_weights, collect_opt26_diagnostics,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TAIL_WAVE_ID: str = "Opt26_Tail"
TAIL_PLAN_ID: str = "OPTION26_TAIL_ABLATIONS_4000S"
TAIL_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "option26_tail"
TAIL_VALID_ARMS: tuple[str, ...] = ("arm_a", "arm_b", "combined")
TAIL_VALID_SCHEDULES: tuple[str, ...] = ("flat", "linear_50pct", "cosine_50pct")
TAIL_VALID_RETRACT_MODES: tuple[str, ...] = ("qr", "ns3")
TAIL_DEFAULT_FRAME_K: int = 64
TAIL_DEFAULT_R_DIFF: int = 32
TAIL_DEFAULT_LAM_MIN: float = 0.05
TAIL_DEFAULT_LAM_MAX: float = 0.35
TAIL_DEFAULT_VAC_FLOOR: float = 0.05
TAIL_DEFAULT_NGRAM_RANK: int = 128
TAIL_DEFAULT_NGRAM_LAYERS: tuple[int, ...] = (0, 1, 2)
TAIL_DEFAULT_NGRAM_LR: float = OP26_TAIL_ADAM_NGRAM_LR
TAIL_DEFAULT_ARM_B_READOUT: str = "2b_r1_homodyne_plus"
TAIL_GRAD_LOG_EVERY: int = 100
TAIL_REQUIRED_POWER_W: float = 250.0
TAIL_POWER_TOL_W: float = 1.0
TAIL_STAGE1_BATCH_SIZE: int = 8
TAIL_STAGE1_WARMUP_STEPS: int = 10
TAIL_TELEM_STEPS: tuple[int, ...] = (0, 100, 500, 1000)


def parse_ngram_layers(spec: str) -> tuple[int, ...]:
    """Parse comma-separated non-negative layer indices for `TN-gram` injection."""
    vals = [int(s.strip()) for s in str(spec).split(",") if s.strip()]
    if not vals:
        raise ValueError("ngram_layers must contain at least one layer index")
    return tuple(sorted(set(vals)))


@dataclass(frozen=True)
class TailRunConfig:
    """Validated CLI/execution configuration for Option 2.6 tail ablations & race."""

    arm: str
    rank: int = 2
    frame_k: int = TAIL_DEFAULT_FRAME_K
    r_diff: int = TAIL_DEFAULT_R_DIFF
    lambda_diff_min: float = TAIL_DEFAULT_LAM_MIN
    lambda_diff_max: float = TAIL_DEFAULT_LAM_MAX
    vac_proj_floor: float = TAIL_DEFAULT_VAC_FLOOR
    ngram_rank: int = TAIL_DEFAULT_NGRAM_RANK
    ngram_layers: tuple[int, ...] = TAIL_DEFAULT_NGRAM_LAYERS
    ngram_lr: float = TAIL_DEFAULT_NGRAM_LR
    separate_group_clip: bool = True
    real_stiefel_retract: str = "qr"
    grad_log_every: int = TAIL_GRAD_LOG_EVERY
    stage1_check: bool = False
    target_tokens: int = O26_S3_TARGET_TOKENS
    continue_to_wall_s: float = 0.0
    schedule: str = "flat"
    slice_tokens: int = ABL_SLICE_TOKENS
    run_key: str = ""
    json_out: Path | None = None
    skip_step0_official: bool = False
    calib_shard0_tokens: int = ABL_CALIB_SHARD0_TOKENS
    require_250w: bool = False
    arm_b_readout: str = TAIL_DEFAULT_ARM_B_READOUT

    def __post_init__(self) -> None:
        if self.arm not in TAIL_VALID_ARMS or int(self.rank) not in (1, 2, 4):
            raise ValueError(f"Invalid arm={self.arm!r} or rank={self.rank}")
        if min(int(self.frame_k), int(self.r_diff), int(self.ngram_rank), int(self.grad_log_every), int(self.slice_tokens), int(self.target_tokens), int(self.calib_shard0_tokens)) < 1:
            raise ValueError("frame_k, r_diff, ngram_rank, grad_log_every, slice_tokens, target_tokens, calib_shard0_tokens must be >= 1")
        if not (0.0 <= float(self.lambda_diff_min) <= float(self.lambda_diff_max) <= 1.0) or float(self.vac_proj_floor) < 0.0:
            raise ValueError("Invalid lambda_diff bounds or vac_proj_floor < 0")
        if self.real_stiefel_retract not in TAIL_VALID_RETRACT_MODES or self.schedule not in TAIL_VALID_SCHEDULES:
            raise ValueError(f"Invalid retract={self.real_stiefel_retract!r} or schedule={self.schedule!r}")

    def uses_diffuse(self) -> bool:
        return self.arm in ("arm_a", "combined")

    def uses_tngram(self) -> bool:
        return self.arm in ("arm_b", "combined")

    def resolved_readout_type(self) -> str:
        return "diffuse_homodyne_plus" if self.uses_diffuse() else self.arm_b_readout

    def resolved_variant(self) -> str:
        if self.arm == "arm_a":
            return f"k{int(self.frame_k)}_diffuse_homodyne_plus"
        if self.arm == "arm_b":
            return f"k{int(self.frame_k)}_tngram_{self.arm_b_readout}"
        return f"k{int(self.frame_k)}_combined_diffuse_tngram"

    def resolved_run_key(self) -> str:
        if self.run_key.strip():
            return self.run_key.strip()
        is_race = float(self.continue_to_wall_s) > 0.0
        sfx = f"{self.schedule}_{int(round(self.continue_to_wall_s))}s" if is_race else f"{int(round(self.target_tokens / 1.0e6))}m"
        return f"op26_tail_{self.arm}_r{self.rank}_k{self.frame_k}_{sfx}"


def _safe_round(val: Any, ndigits: int = 6) -> float | None:
    fval = float(val)
    return round(fval, ndigits) if math.isfinite(fval) else None


def _enforce_power_cap(dev: torch.device, require_250w: bool) -> float | None:
    """Query `nvidia-smi` power limit and fail loudly if `--require-250w` is violated."""
    power_w = query_gpu_power_limit_w(dev)
    if require_250w and dev.type == "cuda":
        if power_w is None or abs(float(power_w) - TAIL_REQUIRED_POWER_W) > TAIL_POWER_TOL_W:
            raise RuntimeError(
                f"--require-250w check failed on {dev}: expected {TAIL_REQUIRED_POWER_W:.1f}±{TAIL_POWER_TOL_W:.1f} W, got {power_w!r} W."
            )
    return power_w


def build_tail_model_cfg(rcfg: TailRunConfig) -> Option26HighwayConfig:
    """Construct `Option26HighwayConfig` with `K=64` shared frame and Arm A / B / Combined wiring."""
    return Option26HighwayConfig(
        vocab_size=OPTION26_DEFAULT_VOCAB_SIZE, valid_vocab_size=OPTION26_DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=OPTION26_DEFAULT_BOS_TOKEN_ID, num_layers=OPTION26_DEFAULT_NUM_LAYERS,
        d_model=512, num_heads=8, rank=int(rcfg.rank), frame_k=int(rcfg.frame_k),
        max_seq_len=OPTION26_DEFAULT_MAX_SEQ_LEN, mode="pure_quantum", attn_ramp_power=3,
        use_conv=True, use_grad_checkpoint=False, readout_slice_tokens=int(rcfg.slice_tokens),
        readout_type="diffuse_homodyne_plus" if rcfg.uses_diffuse() else "chunked_flat_born",
        r_diff=int(rcfg.r_diff), lambda_diff_min=float(rcfg.lambda_diff_min),
        lambda_diff_max=float(rcfg.lambda_diff_max), vac_proj_floor=float(rcfg.vac_proj_floor),
        use_tngram=bool(rcfg.uses_tngram()), ngram_rank=int(rcfg.ngram_rank),
        ngram_layers=tuple(int(i) for i in rcfg.ngram_layers),
    )


def build_tail_model(rcfg: TailRunConfig, dev: torch.device) -> Option26HighwayGPT:
    """Build `Option26HighwayGPT` for Arm A, Arm B (`2b_r1_homodyne_plus`), or Combined."""
    model = Option26HighwayGPT(build_tail_model_cfg(rcfg))
    if not rcfg.uses_diffuse():
        if rcfg.arm_b_readout != "chunked_flat_born":
            model.readout = build_readout_variant(
                rcfg.arm_b_readout, model.strategy, slice_tokens=int(rcfg.slice_tokens), rank=int(rcfg.rank), quadrature_init=True
            )
    else:
        ro = model.readout
        if not isinstance(ro, Option26DiffuseHomodynePlusReadout):
            raise TypeError(f"Expected Option26DiffuseHomodynePlusReadout, got {type(ro).__name__}")
        checks = (
            int(ro.r_diff) == int(rcfg.r_diff),
            abs(float(ro.lambda_min) - float(rcfg.lambda_diff_min)) <= 1.0e-6,
            abs(float(ro.lambda_max) - float(rcfg.lambda_diff_max)) <= 1.0e-6,
            abs(float(ro.vac_proj_floor) - float(rcfg.vac_proj_floor)) <= 1.0e-6,
            bool(ro._w_vocab_ref_box) and ro._w_vocab_ref_box[0] is model.embed,
        )
        if not all(checks):
            raise AssertionError("Diffuse readout config/w_vocab_ref propagation mismatch")
    return model.to(dev)


def build_tail_optimizer_cfg(rcfg: TailRunConfig) -> Option26TailOptimizerConfig:
    """Build `Option26TailOptimizerConfig` with 3-group clipping, zero-WD `adam_ngram`, & retraction."""
    return Option26TailOptimizerConfig(
        adam_ngram_lr=float(rcfg.ngram_lr), adam_ngram_wd=OP26_TAIL_ADAM_NGRAM_WD,
        separate_group_clip=bool(rcfg.separate_group_clip), real_stiefel_retract=str(rcfg.real_stiefel_retract),
    )


def build_stage3_proxy_cfg(rcfg: TailRunConfig, resolved_key: str, milestones: tuple[float, ...]) -> Stage3Opt26Config:
    """Create `Stage3Opt26Config` proxy for reusing `_run_step0_under_spy` & `_run_milestone_bundle`."""
    return Stage3Opt26Config(
        readout_type="chunked_flat_born", mode="pure_quantum", attn_ramp_power=3, rank=int(rcfg.rank),
        use_conv=True, use_grad_checkpoint=False, readout_slice_tokens=int(rcfg.slice_tokens),
        target_tokens=int(rcfg.target_tokens), eval_milestones_m=milestones,
        continue_to_wall_s=float(rcfg.continue_to_wall_s), step0_official_10m=not bool(rcfg.skip_step0_official),
        log_every=int(rcfg.grad_log_every), run_key=resolved_key, ckpt_dir=TAIL_CKPT_DIR, run_flop_counter=False,
    )


@torch.no_grad()
def _collect_tail_extra_telemetry(
    model: Option26HighwayGPT, audit_x: Tensor, audit_y: Tensor, refresh_diffuse: bool = True
) -> dict[str, Any]:
    """Collect `diffuse_telemetry` (live weights) and `ngram_telemetry` (`gate_mean`/`token_var`/`channel_std`)."""
    extra: dict[str, Any] = {}
    was_train = bool(model.training)
    model.eval()
    try:
        if isinstance(model.readout, Option26DiffuseHomodynePlusReadout):
            if refresh_diffuse or model.readout._last_lam_t is None:
                model.readout.evaluate_chunked_nll_and_top1(model.forward_backbone(audit_x), audit_y, model.embed)
            extra["diffuse_telemetry"] = {k: round(float(v), 6) for k, v in model.readout.get_diffuse_telemetry().items()}
        if model.tngram is not None:
            extra["ngram_telemetry"] = {
                lk: {sk: round(float(sv), 6) for sk, sv in stats.items()}
                for lk, stats in model.collect_tngram_telemetry(audit_x).items()
            }
    finally:
        if was_train:
            model.train()
    return extra


def _format_tail_extra_line(run_key: str, extra: dict[str, Any]) -> str:
    parts: list[str] = []
    if "diffuse_telemetry" in extra:
        dt = extra["diffuse_telemetry"]
        parts.append(
            f"lam=[{dt['lambda_diff_min']:.3f},{dt['lambda_diff_mean']:.3f},{dt['lambda_diff_max']:.3f}] "
            f"vac_min={dt['vac_proj_min']:.4f} stiefel_err=({dt['u_diff_orth_err']:.1e},{dt['v_diff_orth_err']:.1e})"
        )
    if "ngram_telemetry" in extra:
        ng_str = " ".join(f"{lk}:g={st['gate_mean']:.3f}/tvar={st['gate_token_var']:.5f}" for lk, st in extra["ngram_telemetry"].items())
        parts.append(f"tngram=[{ng_str}]")
    return f"[{run_key}][TAIL] " + " | ".join(parts) if parts else ""


def _check_triton_diffuse_parity(dev: torch.device) -> float:
    """Verify Triton vs. PyTorch fallback parity (`max_err <= 1e-6`) for Arm A diffuse `S2`."""
    n_rows, v_val = 4 * 64, OPTION26_DEFAULT_VALID_VOCAB_SIZE
    v_pad = align_vocab_size(v_val)
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(2690)
    sc_s = torch.randn((n_rows, v_pad), device=dev, dtype=dt) * 0.5
    sc_d = torch.randn((n_rows, v_pad), device=dev, dtype=dt) * 0.5
    povm_w = torch.rand((v_val,), device=dev, dtype=torch.float32) + 0.5
    ctrl = (
        torch.full((n_rows,), 1.0, device=dev, dtype=torch.float32),
        torch.zeros((n_rows,), device=dev, dtype=torch.float32),
        torch.linspace(0.05, 0.35, n_rows, device=dev, dtype=torch.float32),
        torch.tensor(0.05, device=dev, dtype=torch.float32),
        torch.tensor(0.50, device=dev, dtype=torch.float32),
    )
    tg = torch.randint(0, v_val, (n_rows,), device=dev, dtype=torch.long)
    params = Op26S2DiffuseParams(valid_vocab=v_val)
    nll_f, _, z_f, i_f, _ = fallback_s2_diffuse_u8_ce_fwd(sc_s, sc_d, povm_w, ctrl, tg, params)
    if not can_use_s2_diffuse_triton(sc_s):
        return 0.0
    nll_t, _, z_t, i_t, _ = triton_s2_diffuse_u8_ce_fwd(sc_s, sc_d, povm_w, ctrl, tg, params)
    return max(
        float((nll_t - nll_f).abs().item()) / max(1.0, float(nll_f.abs().item())),
        float((z_t - z_f).abs().max().item()) / max(1.0, float(z_f.abs().max().item())),
        float((i_t - i_f).abs().max().item()) / max(1.0, float(i_f.abs().max().item())),
    )


def _check_stage1_dynamo_and_g4(model: Option26HighwayGPT, dev: torch.device, rcfg: TailRunConfig) -> tuple[int, list[str]]:
    """Run eager `StrictQuantumDispatchMode` (Gate G4) & `torch._dynamo.explain` BEFORE compile."""
    m_cfg = model.cfg
    idx_s = torch.randint(0, m_cfg.valid_vocab_size, (1, 64), device=dev, dtype=torch.long)
    idx_s[:, 0] = int(m_cfg.bos_token_id)
    doc_blk = model._compute_doc_ids(idx_s)
    model.train()
    with StrictQuantumDispatchMode() as q_mode:
        loss, _ = model.forward_loss(idx_s, idx_s)
        loss.backward()
    model.zero_grad(set_to_none=True)

    g4_violations: list[str] = []
    if q_mode.complex_alloc_ops:
        g4_violations.append(f"complex_alloc_ops={q_mode.complex_alloc_ops[:5]}")
    g4_violations.extend(f"forbidden_op={op_name}:{cnt}" for op_name, cnt in q_mode.forbidden_hits().items())

    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    x_blk = torch.randn((1, 64, int(rcfg.rank), 2 * m_cfg.d_model), device=dev, dtype=dt)
    x_blk = (x_blk / x_blk.float().norm(dim=(-2, -1), keepdim=True)).to(dt)
    ng_feat = model.tngram.compute_ngram_features(idx_s, doc_blk) if model.tngram is not None else None
    total_breaks = 0
    for b_idx in (0, 3):
        inj = model.tngram.get_layer_injector(b_idx) if model.tngram is not None else None
        exp_out = (
            torch._dynamo.explain(model.blocks[b_idx])(x_blk, doc_blk, inj, ng_feat)
            if (inj is not None and ng_feat is not None)
            else torch._dynamo.explain(model.blocks[b_idx])(x_blk, doc_blk)
        )
        total_breaks += int(getattr(exp_out, "graph_break_count", 0))
    return total_breaks, g4_violations


def _extract_grad_balance(step_res: dict[str, Any]) -> dict[str, Any]:
    return {
        "grad_norm_backbone": _safe_round(step_res.get("grad_norm_backbone", 0.0)),
        "grad_norm_embed_readout": _safe_round(step_res.get("grad_norm_embed_readout", 0.0)),
        "grad_norm_ngram": _safe_round(step_res.get("grad_norm_ngram", 0.0)),
        "grad_norm_ratio_er_over_bb": _safe_round(step_res.get("grad_norm_ratio_er_over_bb", 0.0)),
        "grad_norm_ratio_ng_over_bb": _safe_round(step_res.get("grad_norm_ratio_ng_over_bb", 0.0)),
        "grad_norm_ratio_alert": bool(step_res.get("grad_norm_ratio_alert", False)),
    }


def _train_tail_step(
    model: Option26HighwayGPT,
    opt: Option26TailRiemannianOptimizer,
    ema: Option26TailManifoldEma,
    batch_xy: tuple[Tensor, Tensor],
    lr_mult: float,
    cfg: Stage3Opt26Config,
    want_grad_bal: bool,
) -> dict[str, Any]:
    dev = torch.device(cfg.device)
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
    ema.maybe_update(model, cfg.eff_batch_tokens())
    return {
        "train_ce": float(loss_acc.item()),
        "skipped": bool(step_res.get("skipped", False)),
        "grad_balance": _extract_grad_balance(step_res) if want_grad_bal else None,
    }


def _run_stage1_step0(
    model: Option26HighwayGPT, s3_cfg: Stage3Opt26Config, rcfg: TailRunConfig, dev: torch.device
) -> tuple[float | None, float | None, tuple[Tensor, Tensor] | None]:
    if rcfg.skip_step0_official:
        if dev.type == "cuda" and not model._compiled_blocks:
            model.enable_compiled_blocks(dynamic=False)
        return None, None, None
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        intent = ExperimentIntentSpec(
            run_key=s3_cfg.resolved_run_key(), wave_id=TAIL_WAVE_ID, plan_id=TAIL_PLAN_ID,
            task_domain="fineweb_speedrun", hypothesis_intent="Stage 1 zero-data-peek Step-0 gate.",
            architecture_summary=rcfg.resolved_variant(), hardware_budget="local RTX 3090",
            arch_family="option26_tail_ablations", batch_size=TAIL_STAGE1_BATCH_SIZE,
            seq_len=OPTION26_DEFAULT_MAX_SEQ_LEN, total_steps=ABL_STAGE1_STEPS, target_tokens_M=0.8192,
            params_M=100.0, active_dense_params_M=66.2, embed_dim=512, num_layers=OPTION26_DEFAULT_NUM_LAYERS,
        )
        tmp_logger = StandardizedExperimentLogger(
            intent, live_logs_dir=tmp_p / "logs", model_cards_dir=tmp_p / "cards", auto_write_header=False
        )
        s0 = _run_step0_under_spy(model, s3_cfg, DEFAULT_FINEWEB_VAL_PATH, dev, tmp_logger)
        return s0["step0_rep"]["val_ce"], (s0["step0_off"]["val_ce"] if s0["step0_off"] else None), s0["audit_xy"]


def run_stage1_check(rcfg: TailRunConfig) -> dict[str, Any]:
    """Run Stage 1 50-step gate (`0` graph breaks, G4, Triton parity, `250W`, `IsoErr`, `tok/s`)."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1337)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    power_w = _enforce_power_cap(dev, rcfg.require_250w)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(1337)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_tail_model(rcfg, dev)
    total_breaks, g4_violations = _check_stage1_dynamo_and_g4(model, dev, rcfg)
    parity_err = _check_triton_diffuse_parity(dev) if rcfg.uses_diffuse() else 0.0
    s3_cfg = build_stage3_proxy_cfg(rcfg, f"{rcfg.resolved_run_key()}_stage1", (50.0,))
    step0_rep_ce, step0_off_ce, audit_xy = _run_stage1_step0(model, s3_cfg, rcfg, dev)

    opt = build_option26_tail_optimizer(model, build_tail_optimizer_cfg(rcfg))
    seq_t = OPTION26_DEFAULT_MAX_SEQ_LEN
    xb = torch.randint(0, OPTION26_DEFAULT_VALID_VOCAB_SIZE, (TAIL_STAGE1_BATCH_SIZE, seq_t), device=dev, dtype=torch.long)
    xb[:, 0] = OPTION26_DEFAULT_BOS_TOKEN_ID
    yb = torch.randint(0, OPTION26_DEFAULT_VALID_VOCAB_SIZE, (TAIL_STAGE1_BATCH_SIZE, seq_t), device=dev, dtype=torch.long)
    steady_s, steady_tok, nan_grads = 0.0, 0, 0
    for step in range(1, ABL_STAGE1_STEPS + 1):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, _ = model.forward_loss(xb, yb)
        loss.backward()
        if any((p.grad is not None) and (not torch.isfinite(p.grad).all().item()) for p in model.parameters()):
            nan_grads += 1
        opt.step(lr_mult=1.0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        if step > TAIL_STAGE1_WARMUP_STEPS:
            steady_s += dt
            steady_tok += TAIL_STAGE1_BATCH_SIZE * seq_t

    ax, ay = audit_xy if audit_xy is not None else (xb[:2], yb[:2])
    rows = model.get_layer_purity_and_eff_rank(ax)
    extra = _collect_tail_extra_telemetry(model, ax, ay, refresh_diffuse=True)
    peak_gib = float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR if dev.type == "cuda" else 0.0
    res: dict[str, Any] = {
        "stage1_check": True, "arm": rcfg.arm, "variant": rcfg.resolved_variant(),
        "rank": int(rcfg.rank), "frame_k": int(rcfg.frame_k),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "gpu_power_limit_w": power_w, "total_graph_breaks": int(total_breaks),
        "g4_violations": g4_violations, "triton_diffuse_parity_err": round(float(parity_err), 10),
        "step0_rep64k_ce": step0_rep_ce, "step0_official_10m_ce": step0_off_ce,
        "steady_tok_per_s": round(float(steady_tok) / max(1.0e-6, steady_s), 1),
        "peak_vram_gib": round(peak_gib, 3), "iso_err": round(max(float(r["max_frob_err"]) for r in rows), 8),
        "nan_grad_steps": int(nan_grads), "param_counts": model.count_params_breakdown(),
        "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in rows},
        "last_grad_telemetry": dict(opt.last_grad_telemetry), **extra,
    }
    if rcfg.json_out is not None:
        rcfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        rcfg.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    if g4_violations:
        raise RuntimeError(f"Gate G4 violations detected in Stage 1: {g4_violations}")
    return res


def _build_tail_logger(
    rcfg: TailRunConfig, cfg: Stage3Opt26Config, model: Option26HighwayGPT, dev: torch.device, power_w: float | None
) -> tuple[StandardizedExperimentLogger, str]:
    counts = model.count_params_breakdown()
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    variant = rcfg.resolved_variant()
    intent = ExperimentIntentSpec(
        run_key=cfg.resolved_run_key(), wave_id=TAIL_WAVE_ID, plan_id=TAIL_PLAN_ID,
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Option 2.6 Tail {rcfg.arm} ({variant}, r={rcfg.rank}, K={rcfg.frame_k}, sched={rcfg.schedule}) at {power_w}W.",
        architecture_summary=f"Option2.6 6Lx512 r={rcfg.rank} K={rcfg.frame_k} pure_quantum p=3 + {variant}",
        hardware_budget=f"{hw_name} ({power_w}W local RTX 3090)", arch_family="option26_tail_ablations",
        batch_size=cfg.eff_batch_seqs(), seq_len=cfg.seq_len, total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 3),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 3),
        embed_dim=model.cfg.d_model, num_layers=model.cfg.num_layers, schedule=rcfg.schedule,
    )
    return StandardizedExperimentLogger(intent), hw_name


def _run_and_enrich_milestone(
    model: Option26HighwayGPT, ema: Option26TailManifoldEma, cfg: Stage3Opt26Config, ctx: dict[str, Any]
) -> dict[str, Any]:
    mb = _run_milestone_bundle(model, ema, cfg, ctx)
    ax, ay = ctx["audit_xy"]
    extra = _collect_tail_extra_telemetry(model, ax, ay, refresh_diffuse=True)
    mb["diagnostics"].update(extra)
    line = _format_tail_extra_line(cfg.resolved_run_key(), extra)
    if line:
        print(line, flush=True)
    return mb


def _run_final_calibrations(
    model: Option26HighwayGPT, ema: Option26TailManifoldEma, eval_pack: tuple[Tensor, Tensor],
    val_path: Path, rcfg: TailRunConfig, cfg: Stage3Opt26Config,
) -> dict[str, Any]:
    cal_tok = int(rcfg.calib_shard0_tokens)
    return {
        "calibration_raw_rep64k": evaluate_option26_calibration_rep64k(model, eval_pack=eval_pack, batch_size=cfg.eval_batch_size),
        "calibration_raw_shard0_1m": evaluate_option26_calibration_shard0(
            model, val_path, max_eval_tokens=cal_tok, batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len
        ),
        "calibration_ema_rep64k": _run_with_ema_weights(
            model, ema, lambda: evaluate_option26_calibration_rep64k(model, eval_pack=eval_pack, batch_size=cfg.eval_batch_size)
        ),
        "calibration_ema_shard0_1m": _run_with_ema_weights(
            model, ema, lambda: evaluate_option26_calibration_shard0(
                model, val_path, max_eval_tokens=cal_tok, batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len
            ),
        ),
    }


def run_tail_ablation_or_race(rcfg: TailRunConfig) -> dict[str, Any]:
    """Execute one `50M`-token tail ablation (`arm_a`/`arm_b`) or `4,000s` `Cosine 50%` race."""
    is_race = float(rcfg.continue_to_wall_s) > 0.0
    resolved_key = rcfg.resolved_run_key()
    cfg = build_stage3_proxy_cfg(rcfg, resolved_key, ABL_RACE_MILESTONES_M if is_race else (5.0, 10.0, 20.0, 30.0, 40.0, 50.0))

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    power_w = _enforce_power_cap(dev, rcfg.require_250w)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_tail_model(rcfg, dev)
    opt = build_option26_tail_optimizer(model, build_tail_optimizer_cfg(rcfg))
    ema = Option26TailManifoldEma(horizon_tokens=O26_S3_EMA_HORIZON, update_every_tokens=O26_S3_EMA_UPDATE)
    counts = model.count_params_breakdown()
    logger, hw_name = _build_tail_logger(rcfg, cfg, model, dev, power_w)
    val_path = DEFAULT_FINEWEB_VAL_PATH

    try:
        s0 = _run_step0_under_spy(model, cfg, val_path, dev, logger)
        eval_pack, audit_xy = s0["eval_pack"], s0["audit_xy"]
        s0_extra = _collect_tail_extra_telemetry(model, audit_xy[0], audit_xy[1], refresh_diffuse=False)
        s0["step0_diag"].update(s0_extra)
        if s0_line := _format_tail_extra_line(resolved_key, s0_extra):
            print(s0_line, flush=True)

        telemetry_history: list[dict[str, Any]] = [s0["step0_diag"]]
        grad_balance_history: list[dict[str, Any]] = []
        last_diag = s0["step0_diag"]

        streamer = BOSAlignedMultiShardStreamer(
            shard_paths=discover_fineweb_train_shards(max_shards=cfg.num_shards),
            packing_mode="bos_aligned_100pct", max_streams=max(64, cfg.eff_batch_seqs()),
        )
        total_steps, warmup_steps = cfg.total_steps(), cfg.warmup_steps()
        eff_batch_seqs, eff_batch_tokens = cfg.eff_batch_seqs(), cfg.eff_batch_tokens()
        telem_set, milestones_tok = set(TAIL_TELEM_STEPS), [int(round(m * 1.0e6)) for m in cfg.eval_milestones_m]
        ms_idx, tokens_seen, step_idx, train_wall_s = 0, 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        milestone_bundles: list[dict[str, Any]] = []
        last_bundle: dict[str, Any] | None = None

        def _should_continue() -> bool:
            return (train_wall_s < float(rcfg.continue_to_wall_s)) if is_race else (tokens_seen < int(cfg.target_tokens))

        while _should_continue():
            step_idx += 1
            lr_mult = compute_schedule_lr_mult(
                step_idx, total_steps, warmup_steps, train_wall_s, float(rcfg.continue_to_wall_s), rcfg.schedule
            )
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(
                step_idx=step_idx - 1, batch_size=eff_batch_seqs, seq_len=cfg.seq_len, device=torch.device("cpu")
            )
            next_tokens = tokens_seen + eff_batch_tokens
            want_grad_bal = (step_idx == 1) or (step_idx % int(rcfg.grad_log_every) == 0) or ((not is_race) and next_tokens >= int(cfg.target_tokens))
            t0 = time.perf_counter()
            step_res = _train_tail_step(model, opt, ema, (xb_cpu, yb_cpu), lr_mult, cfg, want_grad_bal)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_step = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_step
            tokens_seen = next_tokens
            skipped_steps += int(bool(step_res["skipped"]))
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS or total_steps <= S3_STEADY_WARMUP_SKIP_STEPS:
                steady_tokens += eff_batch_tokens
                steady_wall_s += dt_step

            tokens_m = float(tokens_seen) / 1.0e6
            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
            if step_res["grad_balance"] is not None:
                gb = {"step": step_idx, "tokens_M": round(tokens_m, 4), **step_res["grad_balance"]}
                grad_balance_history.append(gb)
                logger.log_step(step_idx, round(step_res["train_ce"], 6), round(steady_avg, 1), lr_mult=round(lr_mult, 5), tokens_M=round(tokens_m, 4))
                alert_s = " [ALERT grad_ratio>10]" if gb["grad_norm_ratio_alert"] else ""
                print(
                    f"[{resolved_key}] step={step_idx} tok={tokens_m:.2f}M lr={lr_mult:.4f} train_ce={step_res['train_ce']:.4f} "
                    f"tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s grad_er/bb={gb['grad_norm_ratio_er_over_bb']} "
                    f"grad_ng/bb={gb['grad_norm_ratio_ng_over_bb']}{alert_s}", flush=True,
                )

            if step_idx in telem_set and step_idx > 0:
                diag_s = collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
                diag_s.update(_collect_tail_extra_telemetry(model, audit_xy[0], audit_xy[1], refresh_diffuse=True))
                telemetry_history.append(diag_s)
                last_diag = diag_s
                print(_format_telem_line(resolved_key, diag_s), flush=True)

            base_ctx = {
                "step": step_idx, "tokens_seen": tokens_seen, "train_wall_s": train_wall_s, "steady_avg": steady_avg,
                "val_path": val_path, "eval_pack": eval_pack, "audit_xy": audit_xy, "logger": logger,
            }
            while ms_idx < len(milestones_tok) and tokens_seen >= milestones_tok[ms_idx]:
                m_int = int(round(cfg.eval_milestones_m[ms_idx]))
                run_off = (m_int in (50, 100)) or ((not is_race) and tokens_seen >= int(cfg.target_tokens))
                mb = _run_and_enrich_milestone(model, ema, cfg, {**base_ctx, "tag": f"tok{m_int}M", "run_official": run_off})
                milestone_bundles.append(mb)
                last_bundle, last_diag = mb, mb["diagnostics"]
                telemetry_history.append(last_diag)
                ms_idx += 1

            if is_race and not _should_continue():
                mb_fin = _run_and_enrich_milestone(model, ema, cfg, {**base_ctx, "tag": f"wall{int(round(rcfg.continue_to_wall_s))}s", "run_official": True})
                milestone_bundles.append(mb_fin)
                last_bundle, last_diag = mb_fin, mb_fin["diagnostics"]
                telemetry_history.append(last_diag)

        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
        if last_bundle is None or int(last_bundle["tokens_seen"]) != tokens_seen or last_bundle["raw_official_10m"] is None:
            last_bundle = _run_and_enrich_milestone(
                model, ema, cfg,
                {
                    "tag": "final", "step": step_idx, "tokens_seen": tokens_seen, "train_wall_s": train_wall_s,
                    "steady_avg": steady_tok_s, "val_path": val_path, "eval_pack": eval_pack, "audit_xy": audit_xy,
                    "logger": logger, "run_official": True,
                },
            )
            milestone_bundles.append(last_bundle)
            last_diag = last_bundle["diagnostics"]
            telemetry_history.append(last_diag)

        cals = _run_final_calibrations(model, ema, eval_pack, val_path, rcfg, cfg)
        extra_final = _collect_tail_extra_telemetry(model, audit_xy[0], audit_xy[1], refresh_diffuse=True)
        last_diag.update(extra_final)
        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        raw_off, ema_off = last_bundle["raw_official_10m"], last_bundle["ema_official_10m"]
        summary: dict[str, Any] = {
            "run_key": resolved_key, "arm": rcfg.arm, "variant": rcfg.resolved_variant(), "rank": int(rcfg.rank),
            "frame_k": int(rcfg.frame_k), "use_tngram": bool(rcfg.uses_tngram()), "r_diff": int(rcfg.r_diff),
            "ngram_rank": int(rcfg.ngram_rank), "ngram_layers": list(rcfg.ngram_layers), "ngram_lr": float(rcfg.ngram_lr),
            "separate_group_clip": bool(rcfg.separate_group_clip), "real_stiefel_retract": rcfg.real_stiefel_retract,
            "schedule": rcfg.schedule, "gpu_name": hw_name, "gpu_power_limit_w": power_w, "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen), "train_wall_s": round(train_wall_s, 2), "steady_tok_per_s": round(steady_tok_s, 2),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3), "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": counts, "skipped_steps": int(skipped_steps), "step0_rep64k_ce": s0["step0_rep"]["val_ce"],
            "step0_official_10m_ce": s0["step0_off"]["val_ce"] if s0["step0_off"] else None,
            "final_raw_rep64k": last_bundle["raw_rep64k"], "final_ema_rep64k": last_bundle["ema_rep64k"],
            "official_10m_raw_val_ce": raw_off["val_ce"] if raw_off is not None else None,
            "official_10m_ema_val_ce": ema_off["val_ce"] if ema_off is not None else None,
            "final_official_10m": raw_off, "official_10m_ema": ema_off, **cals,
            "grad_balance_history": grad_balance_history, "milestones": milestone_bundles,
            "final_diagnostics": last_diag, "telemetry_history": telemetry_history, **extra_final,
            "zero_data_peek_verified": True,
        }
        final_payload = logger.finalize(extra_summary=summary)
        if rcfg.json_out is not None:
            rcfg.json_out.parent.mkdir(parents=True, exist_ok=True)
            rcfg.json_out.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
        ema_s0 = cals["calibration_ema_shard0_1m"]
        print(
            f"[DONE {resolved_key}] tok={tokens_seen / 1.0e6:.2f}M wall={train_wall_s:.1f}s tok/s={steady_tok_s:,.1f} "
            f"raw_off10M={summary['official_10m_raw_val_ce']} ema_off10M={summary['official_10m_ema_val_ce']} "
            f"Top5={ema_s0['top5_recall_pct']:.2f}% Top50={ema_s0['top50_recall_pct']:.2f}%", flush=True,
        )
        return final_payload
    finally:
        ema.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Option 2.6 tail ablations & `4,000s` race."""
    p = argparse.ArgumentParser(description="Option 2.6 Ranks > 50 Tail Ablations & 4,000s Race")
    p.add_argument("--arm", choices=TAIL_VALID_ARMS, required=True)
    p.add_argument("--rank", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--frame-k", type=int, default=TAIL_DEFAULT_FRAME_K)
    p.add_argument("--r-diff", type=int, default=TAIL_DEFAULT_R_DIFF)
    p.add_argument("--lambda-diff-min", type=float, default=TAIL_DEFAULT_LAM_MIN)
    p.add_argument("--lambda-diff-max", type=float, default=TAIL_DEFAULT_LAM_MAX)
    p.add_argument("--vac-proj-floor", type=float, default=TAIL_DEFAULT_VAC_FLOOR)
    p.add_argument("--ngram-rank", type=int, default=TAIL_DEFAULT_NGRAM_RANK)
    p.add_argument("--ngram-layers", type=str, default="0,1,2")
    p.add_argument("--ngram-lr", type=float, default=TAIL_DEFAULT_NGRAM_LR)
    p.add_argument("--separate-group-clip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--real-stiefel-retract", choices=TAIL_VALID_RETRACT_MODES, default="qr")
    p.add_argument("--grad-log-every", type=int, default=TAIL_GRAD_LOG_EVERY)
    p.add_argument("--stage1-check", action="store_true")
    p.add_argument("--target-tokens", type=int, default=O26_S3_TARGET_TOKENS)
    p.add_argument("--continue-to-wall-s", type=float, default=0.0)
    p.add_argument("--schedule", choices=TAIL_VALID_SCHEDULES, default="flat")
    p.add_argument("--slice-tokens", type=int, default=ABL_SLICE_TOKENS)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default="")
    p.add_argument("--skip-step0-official", action="store_true")
    p.add_argument("--calib-shard0-tokens", type=int, default=ABL_CALIB_SHARD0_TOKENS)
    p.add_argument("--require-250w", action="store_true")
    p.add_argument("--arm-b-readout", type=str, default=TAIL_DEFAULT_ARM_B_READOUT)
    return p.parse_args(argv)


def build_tail_run_config(args: argparse.Namespace) -> TailRunConfig:
    """Build validated `TailRunConfig` from parsed CLI arguments."""
    return TailRunConfig(
        arm=str(args.arm), rank=int(args.rank), frame_k=int(args.frame_k), r_diff=int(args.r_diff),
        lambda_diff_min=float(args.lambda_diff_min), lambda_diff_max=float(args.lambda_diff_max),
        vac_proj_floor=float(args.vac_proj_floor), ngram_rank=int(args.ngram_rank),
        ngram_layers=parse_ngram_layers(str(args.ngram_layers)), ngram_lr=float(args.ngram_lr),
        separate_group_clip=bool(args.separate_group_clip), real_stiefel_retract=str(args.real_stiefel_retract),
        grad_log_every=int(args.grad_log_every), stage1_check=bool(args.stage1_check),
        target_tokens=int(args.target_tokens), continue_to_wall_s=float(args.continue_to_wall_s),
        schedule=str(args.schedule), slice_tokens=int(args.slice_tokens), run_key=str(args.run_key),
        json_out=Path(args.json_out) if str(args.json_out).strip() else None,
        skip_step0_official=bool(args.skip_step0_official), calib_shard0_tokens=int(args.calib_shard0_tokens),
        require_250w=bool(args.require_250w), arm_b_readout=str(args.arm_b_readout),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Option 2.6 tail ablations and conditional `4,000s` race."""
    rcfg = build_tail_run_config(parse_args(argv))
    if rcfg.stage1_check:
        run_stage1_check(rcfg)
    else:
        run_tail_ablation_or_race(rcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
