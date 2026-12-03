#!/usr/bin/env python3
"""Unified Wave 102 Progressive-Context TPU (`v5e-1`) & GPU (`RTX 5060 Ti`) Scaling Runner (`M4`).

When to Use This Script:
- Trains and evaluates `Wave102XLAAndLoopedQuantumGPT` across all 4 topologies (`unlooped_8l`,
  `looped_k3`, `looped_k5`, `unlooped_12l`) and both MLP modes (`dense_4x`, `tebd_8x`) with:
  1. `P6` `<= 3` static `(micro_batch, seq_len)` XLA buckets (`(8, 512) -> (4, 1024) -> (2, 2048)`).
  2. Strict zero-data-peek Step-0 legality (`_TrainingShardReadSpy` before `BOSAlignedMultiShardStreamer`).
  3. `P3` CPU-offloaded `bfloat16` Fast/Slow + $S^1$ circular EMA (`Wave102CPUEmaOffloader`) and
     `wave83` `riemannian_spectral` cooldown soup (`blend_wave102_spectral_soup`).
  4. `StandardizedExperimentLogger` (`$QDL_DATA_DIR/live_logs/`) + `--out-json` fleet mirroring.
  5. M3-compatible checkpoint saving (`{"model": ..., "cfg": ..., "model_family": "quantum"}`).
  6. Strictly gated `P11` (`K=4` MTP) algebraic Born detector (disabled unless AR Val CE <= `3.50`).

Provenance: `Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `M4` (Rules 1-9 compliant).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.speedrun_adapters import load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    PackingStrategyMode,
)
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (  # noqa: E402
    FINEWEB_CACHE_DIR_900M,
    ensure_official_fineweb_shards_cached,
)
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_DEFAULT_CHUNK_TOKENS,
    WAVE102_FACTORED_SUBSPACE_DIM,
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_VALID_VOCAB_SIZE,
    FactoredReadoutConfig,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    VALID_MLP_MODES,
    VALID_TOPOLOGY_MODES,
    WAVE102_DEFAULT_DC,
    WAVE102_DEFAULT_EVAL_CHUNK,
    WAVE102_DEFAULT_HEADS,
    WAVE102_DEFAULT_MAX_SEQ_LEN,
    WAVE102_DEFAULT_WINDOW,
    WAVE102_VE_PHASES_128,
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.optim.wave102_xla_optimizers import (  # noqa: E402
    WAVE102_ADAM_BETA1,
    WAVE102_ADAM_BETA2,
    WAVE102_ADAM_DEFAULT_LR,
    WAVE102_ADAM_EPS,
    WAVE102_BETA_DEFAULT_LR,
    WAVE102_BETA_FREEZE_STEPS,
    WAVE102_BETA_RAMP_END_STEP,
    WAVE102_EMA_UPDATE_EVERY,
    WAVE102_MUON_CHUNK_MIN_ELEMS,
    WAVE102_MUON_DEFAULT_LR,
    WAVE102_MUON_MAX_CHUNK_K,
    Wave102OptimConfig,
    Wave102XLAStiefelMuon,
    _complex_stiefel_retract_xla,
    _polar_express_complex_xla,
    _polar_express_real_xla,
    _real_stiefel_retract_xla,
    blend_wave102_spectral_soup,
    build_wave102_xla_optimizers,
    compute_beta_lr_multiplier,
    preallocate_optimizer_buffers_,
    wrap_wave102_phases_,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md & M4 Scope
# ==============================================================================
DEFAULT_PROGRESSIVE_BUCKETS: tuple[tuple[int, int], ...] = ((8, 512), (4, 1024), (2, 2048))
STATIC_BUCKET_COUNT_MAX: int = 3
BUCKET_TWO_SPLIT_FRAC: float = 0.50
BUCKET_STAGE1_END_FRAC: float = 0.25
BUCKET_STAGE2_END_FRAC: float = 0.75

WAVE102_WSD_COOLDOWN_FRAC: float = 0.20
WAVE102_WSD_MIN_LR_RATIO: float = 0.02
WAVE102_WARMUP_STEPS: int = 100
WAVE102_DEFAULT_TOTAL_STEPS: int = 100
WAVE102_DEFAULT_SYNC_INTERVAL: int = 4
WAVE102_DEFAULT_EVAL_EVERY: int = 250
WAVE102_OFFICIAL_MAX_TOKENS: int = 10_485_760
WAVE102_DEFAULT_SEED: int = 1337
WAVE102_FINEWEB_MAGIC: int = 20240520
WAVE102_FINEWEB_HEADER_INTS: int = 256
WAVE102_SYNTH_SHARD_TOKENS: int = 4096

P11_MIN_AR_CE_GATE: float = 3.50
P11_BORN_DETECTOR_ALPHA: float = 1.5
P11_LOSS_EPS: float = 1.0e-6
WAVE102_TINY_VE_PHASES: int = 16
WAVE102_TINY_EVAL_CHUNK: int = 64
WAVE102_DEFAULT_ATTN_BLOCK: int = 128


@dataclass(frozen=True)
class ScalingRunConfig:
    """Bundled Wave 102 training & evaluation configuration (`<= 14` fields, Rule 2)."""

    run_key: str
    device_req: str
    compile_backend: str
    total_steps: int
    sync_interval: int
    eval_every_steps: int
    eval_vocab_chunk: int
    official_max_tokens: int
    skip_official_10m: bool
    eval_soup: bool
    packing_mode: PackingStrategyMode
    warmup_steps: int
    cooldown_fraction: float
    enable_p11_mtp: bool
    tiny: bool
    synthetic_smoke: bool
    seed: int
    out_dir: str
    out_json: str
    buckets: tuple[tuple[int, int], ...]


def validate_progressive_buckets(
    buckets: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Validate `<= 3` static `(micro_batch, seq_len)` buckets with strictly increasing `seq_len`."""
    norm = tuple((int(mb), int(seq_t)) for mb, seq_t in buckets)
    if not (1 <= len(norm) <= STATIC_BUCKET_COUNT_MAX):
        raise ValueError(
            f"Progressive buckets must have 1..{STATIC_BUCKET_COUNT_MAX} entries, got {len(norm)}."
        )
    prev_seq = 0
    for idx_b, (mb, seq_t) in enumerate(norm):
        if mb <= 0 or seq_t <= 0:
            raise ValueError(f"Bucket {idx_b} must have positive (mb, seq_len), got {(mb, seq_t)}.")
        if seq_t <= prev_seq:
            raise ValueError(
                f"Progressive bucket seq_len must strictly increase: bucket {idx_b} got {seq_t} <= {prev_seq}."
            )
        prev_seq = seq_t
    return norm


def resolve_progressive_bucket(
    step: int,
    total_steps: int,
    buckets: tuple[tuple[int, int], ...] = DEFAULT_PROGRESSIVE_BUCKETS,
) -> tuple[int, int]:
    """Map 1-based `step` in `[1..total_steps]` to static `(mb, seq_len)` bucket (`0` off-by-one)."""
    valid_buckets = validate_progressive_buckets(buckets)
    if len(valid_buckets) == 1:
        return valid_buckets[0]
    frac = float(max(0, int(step) - 1)) / float(max(1, int(total_steps)))
    if len(valid_buckets) == 2:
        return valid_buckets[0] if frac < BUCKET_TWO_SPLIT_FRAC else valid_buckets[1]
    if frac < BUCKET_STAGE1_END_FRAC:
        return valid_buckets[0]
    if frac < BUCKET_STAGE2_END_FRAC:
        return valid_buckets[1]
    return valid_buckets[2]


def parse_progressive_buckets(raw: str) -> tuple[tuple[int, int], ...]:
    """Parse `'8x512,4x1024,2x2048'` into validated `(mb, seq_len)` tuples."""
    entries: list[tuple[int, int]] = []
    for part in str(raw).split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        sep = "x" if "x" in tok else ":"
        if sep not in tok:
            raise ValueError(f"Invalid bucket token {part!r}; expected '<mb>x<seq_len>'.")
        mb_s, seq_s = tok.split(sep, 1)
        entries.append((int(mb_s), int(seq_s)))
    return validate_progressive_buckets(entries)


def compute_wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    cooldown_frac: float,
) -> float:
    """Compute Warmup-Stable-Decay LR multiplier in `[WAVE102_WSD_MIN_LR_RATIO, 1.0]`."""
    tot = max(1, int(total_steps))
    s = max(1, min(tot, int(step)))
    warm = min(max(0, int(warmup_steps)), max(0, tot // 4))
    if warm > 0 and s <= warm:
        return float(s) / float(warm)
    cd_steps = int(round(float(max(0.0, min(0.5, cooldown_frac))) * float(tot)))
    if cd_steps <= 0 or s <= (tot - cd_steps):
        return 1.0
    prog = float(s - (tot - cd_steps)) / float(max(1, cd_steps))
    return max(WAVE102_WSD_MIN_LR_RATIO, 1.0 - (1.0 - WAVE102_WSD_MIN_LR_RATIO) * prog)


def compute_algebraic_born_p11_loss(u_proj: Tensor, targets_multi: Tensor) -> Tensor:
    """Pure algebraic Born `P11` auxiliary detector `(alpha*u^2)/(1+alpha*u^2)` (`0` BCE/sigmoid)."""
    u_sq = u_proj.float().square()
    q_v = (P11_BORN_DETECTOR_ALPHA * u_sq) / (1.0 + P11_BORN_DETECTOR_ALPHA * u_sq)
    tgt = targets_multi.float()
    return -(tgt * torch.log(q_v + P11_LOSS_EPS) + (1.0 - tgt) * torch.log(1.0 - q_v + P11_LOSS_EPS)).mean()


def _resolve_device(device_req: str) -> torch.device:
    req = str(device_req).lower().strip()
    if req == "tpu":
        if not hasattr(torch, "tpu"):
            try:
                import torch_tpu  # type: ignore[import-not-found] # noqa: F401
            except ImportError:
                pass
        return torch.device("tpu")
    if req == "cuda":
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        if hasattr(torch, "tpu"):
            return torch.device("tpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_req!r}; expected auto|tpu|cuda|cpu.")


def _autocast_ctx(device: torch.device, enabled: bool) -> Any:
    if not enabled:
        return nullcontext()
    if device.type in ("tpu", "cuda", "cpu"):
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    return nullcontext()


def _sync_accelerator(device: torch.device) -> None:
    if device.type in ("tpu", "cuda"):
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and hasattr(acc_mod, "synchronize"):
            acc_mod.synchronize()
            return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _scalar_to_float(t: Tensor) -> float:
    return float(t.detach().to(device="cpu"))


def _write_synthetic_bin_shard(path: Path, num_tokens: int, vocab_size: int, bos_id: int, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros(WAVE102_FINEWEB_HEADER_INTS, dtype=np.int32)
    header[0] = WAVE102_FINEWEB_MAGIC
    header[1] = 1
    header[2] = int(num_tokens)
    rng = np.random.default_rng(int(seed))
    toks = rng.integers(0, max(2, int(vocab_size) - 1), size=int(num_tokens), dtype=np.uint16)
    toks[::32] = np.uint16(bos_id)
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(toks.tobytes())
    return path


def _resolve_train_and_val_paths(
    args: argparse.Namespace,
    bos_id: int,
) -> tuple[tuple[Path, ...], Path | None]:
    if args.train_shards.strip():
        train_paths = tuple(Path(p.strip()) for p in args.train_shards.split(",") if p.strip())
        val_p = Path(args.val_path.strip()) if args.val_path.strip() else None
        return train_paths, val_p

    if args.synthetic_smoke or args.tiny:
        base_dir = Path(args.out_dir) if args.out_dir.strip() else (REPO_ROOT / ".cache" / "w102_synth")
        synth_dir = base_dir / "synth_shards"
        t_p = _write_synthetic_bin_shard(
            synth_dir / "fineweb_train_000001.bin",
            WAVE102_SYNTH_SHARD_TOKENS,
            args.vocab_size,
            bos_id,
            args.seed + 1,
        )
        if args.val_path.strip():
            val_p = Path(args.val_path.strip())
        else:
            val_p = _write_synthetic_bin_shard(
                synth_dir / "fineweb_val_000000.bin",
                WAVE102_SYNTH_SHARD_TOKENS,
                args.vocab_size,
                bos_id,
                args.seed + 2,
            )
        return (t_p,), val_p

    val_p, train_list = ensure_official_fineweb_shards_cached(
        max_shards=max(1, int(args.num_shards)),
        cache_dir=FINEWEB_CACHE_DIR_900M,
    )
    if args.val_path.strip():
        val_p = Path(args.val_path.strip())
    return tuple(train_list), val_p


def _build_configs_from_args(args: argparse.Namespace) -> tuple[Wave102ModelConfig, Wave102OptimConfig, ScalingRunConfig]:
    if args.progressive_buckets.strip():
        buckets = parse_progressive_buckets(args.progressive_buckets)
    else:
        buckets = validate_progressive_buckets(((int(args.micro_batch), int(args.seq_len)),))

    max_seq = max(int(args.seq_len), max(s for _, s in buckets))
    min_seq = min(s for _, s in buckets)
    bos_id = int(args.bos_token_id) if args.bos_token_id is not None else max(0, int(args.vocab_size) - 1)

    proj_dim = int(args.readout_proj_dim)
    chunk_tok = int(args.readout_chunk_tokens)
    ve_phases = int(args.ve_num_phases)
    eval_chunk = int(args.eval_vocab_chunk)
    attn_block = min(WAVE102_DEFAULT_ATTN_BLOCK, max(16, min_seq))
    if args.tiny:
        if proj_dim >= 2 * int(args.d_c):
            proj_dim = max(16, int(args.d_c) // 2)
        chunk_tok = min(chunk_tok, max(16, min_seq))
        ve_phases = min(ve_phases, WAVE102_TINY_VE_PHASES, int(args.d_c))
        eval_chunk = min(eval_chunk, WAVE102_TINY_EVAL_CHUNK)

    dev = _resolve_device(args.device)
    bf16_w = bool(args.bfloat16_weights) if args.bfloat16_weights is not None else (dev.type != "cpu")

    attn_cfg = TpuBornAttnConfig(
        window_size=int(args.window_size),
        block_q=attn_block,
        block_k=attn_block,
        use_pallas=bool(args.use_pallas),
    )
    ro_cfg = FactoredReadoutConfig(
        d_model_ri=2 * int(args.d_c),
        proj_dim=proj_dim,
        vocab_size=int(args.vocab_size),
        vocab_pad=int(args.vocab_pad),
        chunk_tokens=chunk_tok,
        enable_cuda_fp8=bool(args.enable_cuda_fp8),
        enable_int8_ste=bool(args.enable_int8_ste),
    )
    model_cfg = Wave102ModelConfig(
        d_c=int(args.d_c),
        n_heads=int(args.n_heads),
        topology_mode=str(args.topology_mode),
        mlp_mode=str(args.mlp_mode),
        attn_cfg=attn_cfg,
        readout_cfg=ro_cfg,
        ve_num_phases=ve_phases,
        max_seq_len=max_seq,
        bos_token_id=bos_id,
        bfloat16_weights=bf16_w,
        checkpoint_blocks=bool(args.checkpoint_blocks),
        checkpoint_readout=bool(args.checkpoint_readout),
    )

    total_steps = int(args.total_steps)
    if total_steps <= 0:
        if int(args.target_tokens) > 0:
            avg_tok_step = sum(mb * sq for mb, sq in buckets) / float(len(buckets))
            total_steps = max(1, int(math.ceil(float(args.target_tokens) / max(1.0, avg_tok_step))))
        else:
            total_steps = WAVE102_DEFAULT_TOTAL_STEPS

    comp_be = str(args.compile_backend).strip().lower()
    if comp_be == "auto":
        comp_be = "tpu" if dev.type == "tpu" else ("inductor" if dev.type == "cuda" else "eager")

    opt_cfg = Wave102OptimConfig(
        muon_lr=float(args.muon_lr),
        adam_lr=float(args.adam_lr),
        beta_lr=float(args.beta_lr),
        beta_freeze_steps=int(args.beta_freeze_steps),
        beta_ramp_steps=int(args.beta_ramp_steps),
        compile_tpu=(dev.type == "tpu" and comp_be != "eager"),
        ema_update_every=max(1, int(args.ema_update_every)),
    )
    run_cfg = ScalingRunConfig(
        run_key=str(args.run_key),
        device_req=str(args.device),
        compile_backend=comp_be,
        total_steps=total_steps,
        sync_interval=max(1, int(args.sync_interval)),
        eval_every_steps=max(1, int(args.eval_every_steps)),
        eval_vocab_chunk=eval_chunk,
        official_max_tokens=int(args.official_max_tokens),
        skip_official_10m=bool(args.skip_official_10m),
        eval_soup=bool(args.eval_soup),
        packing_mode=args.packing_mode,
        warmup_steps=int(args.warmup_steps),
        cooldown_fraction=float(args.cooldown_fraction),
        enable_p11_mtp=bool(args.enable_p11_mtp),
        tiny=bool(args.tiny),
        synthetic_smoke=bool(args.synthetic_smoke),
        seed=int(args.seed),
        out_dir=str(args.out_dir),
        out_json=str(args.out_json),
        buckets=buckets,
    )
    return model_cfg, opt_cfg, run_cfg


@torch.no_grad()
def _muon_tensors_in_graph_with_lr_mult_(
    muon_opt: Wave102XLAStiefelMuon,
    step_t: Tensor,
    lr_mult_t: Tensor,
) -> None:
    """Execute pre-bucketed `Wave102XLAStiefelMuon` step scaled by `0D` `lr_mult_t` (`0` `.item()`)."""
    buckets = muon_opt._static_buckets if muon_opt._static_buckets is not None else muon_opt._build_static_buckets()
    lr_m = lr_mult_t.float()
    for bkt in buckets:
        grp = bkt["group"]
        shp = bkt["shape"]
        eff_lr = lr_m * float(grp.get("base_lr", grp["lr"]))
        wd = float(grp["weight_decay"])
        sp_pen = float(grp.get("stiefel_penalty", 0.0))
        scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1])))) if bool(grp.get("aspect_scale", True)) else 1.0
        mom = muon_opt._eff_momentum_tensor(grp, step_t)
        one_m = 1.0 - mom
        items = bkt["items"]
        step_k = WAVE102_MUON_MAX_CHUNK_K if (shp[0] * shp[1] >= WAVE102_MUON_CHUNK_MIN_ELEMS) else len(items)
        for off in range(0, len(items), max(1, step_k)):
            sub = items[off : off + max(1, step_k)]
            if bkt["is_complex"]:
                prs, pis, gr_in, gi_in = [], [], [], []
                for pr_root, pi_root, br_root, bi_root, s_idx in sub:
                    pr = pr_root if s_idx is None else pr_root[s_idx]
                    pi = pi_root if s_idx is None else pi_root[s_idx]
                    br = br_root if s_idx is None else br_root[s_idx]
                    bi = bi_root if s_idx is None else bi_root[s_idx]
                    assert pr_root.grad is not None and pi_root.grad is not None
                    g_r = pr_root.grad if s_idx is None else pr_root.grad[s_idx]
                    g_i = pi_root.grad if s_idx is None else pi_root.grad[s_idx]
                    m_r, om_r = mom.to(br.dtype), one_m.to(br.dtype)
                    br.mul_(m_r).add_(g_r * om_r)
                    bi.mul_(m_r).add_(g_i * om_r)
                    prs.append(pr)
                    pis.append(pi)
                    gr_in.append(g_r.mul(om_r).add_(br * m_r))
                    gi_in.append(g_i.mul(om_r).add_(bi * m_r))
                ur_b, ui_b = _polar_express_complex_xla(torch.stack(gr_in, dim=0), torch.stack(gi_in, dim=0))
                p_r_b, p_i_b = torch.stack(prs, dim=0), torch.stack(pis, dim=0)
                lr_dt = eff_lr.to(p_r_b.dtype)
                if wd > 0.0:
                    decay = 1.0 - lr_dt * wd
                    p_r_b, p_i_b = p_r_b * decay, p_i_b * decay
                p_r_b = p_r_b - (lr_dt * scale) * ur_b
                p_i_b = p_i_b - (lr_dt * scale) * ui_b
                if sp_pen > 0.0:
                    r_pr, r_pi = _complex_stiefel_retract_xla(p_r_b, p_i_b, sp_pen)
                    m_dt = lr_m.to(p_r_b.dtype)
                    p_r_b = p_r_b + m_dt * (r_pr - p_r_b)
                    p_i_b = p_i_b + m_dt * (r_pi - p_i_b)
                for k_i, (pr, pi) in enumerate(zip(prs, pis)):
                    pr.copy_(p_r_b[k_i])
                    pi.copy_(p_i_b[k_i])
            else:
                ps, g_in = [], []
                for p_root, b_root, s_idx in sub:
                    p = p_root if s_idx is None else p_root[s_idx]
                    buf = b_root if s_idx is None else b_root[s_idx]
                    assert p_root.grad is not None
                    g_t = p_root.grad if s_idx is None else p_root.grad[s_idx]
                    m_t, om_t = mom.to(buf.dtype), one_m.to(buf.dtype)
                    buf.mul_(m_t).add_(g_t * om_t)
                    ps.append(p)
                    g_in.append(g_t.mul(om_t).add_(buf * m_t))
                u_b = _polar_express_real_xla(torch.stack(g_in, dim=0))
                p_b = torch.stack(ps, dim=0)
                lr_dt = eff_lr.to(p_b.dtype)
                if wd > 0.0:
                    p_b = p_b * (1.0 - lr_dt * wd)
                p_b = p_b - (lr_dt * scale) * u_b
                if sp_pen > 0.0:
                    r_b = _real_stiefel_retract_xla(p_b, sp_pen)
                    p_b = p_b + lr_m.to(p_b.dtype) * (r_b - p_b)
                for k_i, p in enumerate(ps):
                    p.copy_(p_b[k_i])


@torch.no_grad()
def _adamw_tensors_in_graph_with_lr_mult_(
    adamw_opt: torch.optim.AdamW,
    step_t: Tensor,
    beta_mult_t: Tensor,
    lr_mult_t: Tensor,
) -> None:
    """Execute pure-tensor `AdamW` step applying `lr_mult_t` and `beta_mult_t` (`0` `.item()`)."""
    b1, b2, eps = WAVE102_ADAM_BETA1, WAVE102_ADAM_BETA2, WAVE102_ADAM_EPS
    s_f = step_t.float()
    b1_t = step_t.new_full((), b1, dtype=torch.float32)
    b2_t = step_t.new_full((), b2, dtype=torch.float32)
    min_bc = step_t.new_full((), 1.0e-12, dtype=torch.float32)
    bc1 = 1.0 - torch.pow(b1_t, s_f)
    bc2 = 1.0 - torch.pow(b2_t, s_f)
    inv_sqrt_bc2 = torch.rsqrt(torch.maximum(bc2, min_bc))
    denom_bc1 = torch.maximum(bc1, min_bc)
    lr_m = lr_mult_t.float()
    bm_f = beta_mult_t.float()
    beta_active = bm_f > 0.0
    for grp in adamw_opt.param_groups:
        base_lr = float(grp.get("base_lr", grp["lr"]))
        is_beta = bool(grp.get("is_beta_group", False))
        eff_lr = (lr_m * bm_f * base_lr) if is_beta else (lr_m * base_lr)
        for p in grp["params"]:
            if p.grad is None:
                continue
            st = adamw_opt.state[p]
            exp_avg, exp_avg_sq = st["exp_avg"], st["exp_avg_sq"]
            g = p.grad.to(dtype=exp_avg.dtype)
            if is_beta:
                new_m = exp_avg * b1 + g * (1.0 - b1)
                new_v = exp_avg_sq * b2 + (g * g) * (1.0 - b2)
                next_s = torch.where(beta_active, st["step"] + 1.0, st["step"])
                bc1_p = torch.maximum(1.0 - torch.pow(b1_t, next_s), min_bc)
                bc2_p = torch.maximum(1.0 - torch.pow(b2_t, next_s), min_bc)
                denom_p = torch.sqrt(new_v.float()) * torch.rsqrt(bc2_p) + eps
                new_p = p - (eff_lr / bc1_p).to(p.dtype) * (new_m.float() / denom_p).to(p.dtype)
                st["step"].copy_(next_s)
                exp_avg.copy_(torch.where(beta_active, new_m, exp_avg))
                exp_avg_sq.copy_(torch.where(beta_active, new_v, exp_avg_sq))
                p.copy_(torch.where(beta_active, new_p, p))
            else:
                st["step"].copy_(s_f)
                exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                exp_avg_sq.mul_(b2).add_(g * g, alpha=1.0 - b2)
                denom = torch.sqrt(exp_avg_sq.float()) * inv_sqrt_bc2 + eps
                p.sub_((eff_lr / denom_bc1).to(p.dtype) * (exp_avg.float() / denom).to(p.dtype))


@torch.no_grad()
def _step_optimizers_in_graph_with_lr_mult_(
    model: nn.Module,
    muon_opt: Wave102XLAStiefelMuon,
    adamw_opt: torch.optim.AdamW,
    step_t: Tensor,
    beta_mult_t: Tensor,
    lr_mult_t: Tensor,
) -> None:
    """Single-graph XLA optimizer step applying `lr_mult_t` + `beta_mult_t` + phase wrap."""
    _muon_tensors_in_graph_with_lr_mult_(muon_opt, step_t, lr_mult_t)
    _adamw_tensors_in_graph_with_lr_mult_(adamw_opt, step_t, beta_mult_t, lr_mult_t)
    wrap_wave102_phases_(model)


def _make_bucket_step_fn(
    model: Wave102XLAAndLoopedQuantumGPT,
    opt_bundle: dict[str, Any],
    device: torch.device,
    compile_backend: str,
) -> Callable[[Tensor, Tensor, int, float, float], Tensor]:
    """Create a step callable unifying TPU compiled split graphs and CPU/CUDA eager steps."""
    muon_opt = opt_bundle["muon"]
    adamw_opt = opt_bundle["adamw"]
    use_tpu_compile = (device.type == "tpu" and compile_backend != "eager") or compile_backend == "aot_eager"

    preallocate_optimizer_buffers_(model, muon_opt, adamw_opt)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if grads:
        torch._foreach_zero_(grads)
    step_t = torch.ones((), device=device, dtype=torch.float32)
    beta_t = torch.zeros((), device=device, dtype=torch.float32)
    lr_mult_t = torch.ones((), device=device, dtype=torch.float32)

    def _fwd_bwd(x_in: Tensor, y_tgt: Tensor) -> Tensor:
        with _autocast_ctx(device, model.cfg.bfloat16_weights):
            loss_t = model.forward_loss(x_in, y_tgt)
        loss_t.backward()
        return loss_t.detach()

    @torch.no_grad()
    def _opt_zero(s_t: Tensor, b_t: Tensor, lr_t: Tensor) -> None:
        _step_optimizers_in_graph_with_lr_mult_(model, muon_opt, adamw_opt, s_t, b_t, lr_t)
        if grads:
            torch._foreach_zero_(grads)

    if not use_tpu_compile:

        def _eager_step(x_in: Tensor, y_tgt: Tensor, step: int, beta_mult: float, lr_mult: float) -> Tensor:
            step_t.fill_(float(max(1, int(step))))
            beta_t.fill_(float(beta_mult))
            lr_mult_t.fill_(float(lr_mult))
            loss_out = _fwd_bwd(x_in, y_tgt)
            _opt_zero(step_t, beta_t, lr_mult_t)
            return loss_out

        return _eager_step

    cf = torch.compile(_fwd_bwd, backend=compile_backend, dynamic=False)
    co = torch.compile(_opt_zero, backend=compile_backend, dynamic=False)

    def _compiled_step(x_in: Tensor, y_tgt: Tensor, step: int, beta_mult: float, lr_mult: float) -> Tensor:
        step_t.fill_(float(max(1, int(step))))
        beta_t.fill_(float(beta_mult))
        lr_mult_t.fill_(float(lr_mult))
        loss_out = cf(x_in, y_tgt)
        co(step_t, beta_t, lr_mult_t)
        return loss_out

    return _compiled_step


def _audit_int8_reload_delta(model: Wave102XLAAndLoopedQuantumGPT, sample_x: Tensor) -> float:
    was_train = model.training
    model.eval()
    with torch.no_grad():
        x_dev = sample_x[:1, : min(16, sample_x.size(1))].to(next(model.parameters()).device)
        before = model.forward_features(x_dev)
        exported = model.export_int8_phases()
        model.load_int8_phases_(exported)
        after = model.forward_features(x_dev)
        delta = _scalar_to_float((before - after).abs().max())
    if was_train:
        model.train()
    return delta


def _resolve_data_dirs() -> tuple[Path, Path]:
    qdl_dir = os.environ.get("QDL_DATA_DIR", "").strip()
    base = Path(qdl_dir) if qdl_dir else (REPO_ROOT / ".cache")
    return base / "live_logs", base / "model_cards"


def _save_checkpoint_atomic(
    path: Path,
    model: Wave102XLAAndLoopedQuantumGPT,
    model_cfg: Wave102ModelConfig,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().to(device="cpu") for k, v in model.state_dict().items()}
    tmp = path.parent / f".{path.name}.tmp"
    torch.save({"model": cpu_sd, "cfg": asdict(model_cfg), "model_family": "quantum", "meta": meta}, tmp)
    tmp.replace(path)


def _mirror_out_json(results_path: Path, out_json: str) -> None:
    if not out_json.strip() or not results_path.is_file():
        return
    dst = Path(out_json)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    tmp.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp.replace(dst)


def run_training(
    model_cfg: Wave102ModelConfig,
    opt_cfg: Wave102OptimConfig,
    run_cfg: ScalingRunConfig,
    train_paths: tuple[Path, ...],
    val_path: Path | None,
) -> dict[str, Any]:
    """Execute zero-peek Step-0 eval, progressive-bucket training, CPU EMA/soup, and Shard-0 eval."""
    torch.manual_seed(run_cfg.seed)
    np.random.seed(run_cfg.seed)
    device = _resolve_device(run_cfg.device_req)
    live_logs_dir, model_cards_dir = _resolve_data_dirs()

    with _TrainingShardReadSpy(forbidden_paths=train_paths) as spy:
        model = Wave102XLAAndLoopedQuantumGPT(model_cfg).to(device)
        opt_bundle = build_wave102_xla_optimizers(model, opt_cfg)
        ema_offloader = opt_bundle["ema_offloader"]
        breakdown = model.count_parameter_breakdown()
        mb0, seq0 = run_cfg.buckets[0]
        eval_mb, eval_seq_raw = run_cfg.buckets[-1]
        ema_offloader.tokens_per_step = float(max(1, mb0 * seq0))
        target_tok_m = round(float(run_cfg.total_steps * mb0 * seq0) / 1.0e6, 4)

        spec = ExperimentIntentSpec(
            run_key=run_cfg.run_key,
            wave_id="W102",
            plan_id="EXPERIMENT_PLAN_122",
            task_domain="micro_verification" if (run_cfg.tiny or run_cfg.synthetic_smoke) else "fineweb_speedrun",
            hypothesis_intent=f"Wave 102 {model_cfg.topology_mode} ({model_cfg.mlp_mode}) Flash-Born scaling",
            architecture_summary=f"{model_cfg.topology_mode}_{model_cfg.mlp_mode}_d{model_cfg.d_c}",
            hardware_budget=f"{device.type.upper()} Wave102",
            arch_family="quantum_born",
            batch_size=mb0,
            seq_len=seq0,
            total_steps=run_cfg.total_steps,
            target_tokens_M=target_tok_m,
            params_M=round(breakdown["total_params"] / 1.0e6, 4),
            active_dense_params_M=round(breakdown["total_params"] / 1.0e6, 4),
            embed_dim=2 * model_cfg.d_c,
            num_layers=len(model.window_schedule),
            schedule="wsd_progressive_buckets",
        )
        print(format_intent_header_block(spec), end="")
        logger = StandardizedExperimentLogger(spec, live_logs_dir=live_logs_dir, model_cards_dir=model_cards_dir)

        rep_seq = min(int(model_cfg.max_seq_len), int(eval_seq_raw), 2048)
        if val_path is not None and val_path.is_file() and val_path.stat().st_size < 20_972_544:
            val_avail = max(1, (int(val_path.stat().st_size) - 1024) // 2 - 1)
            rep_seq = min(rep_seq, val_avail)
        rep_pack = load_rep64k_or_synthetic_pack(
            seq_len=rep_seq,
            synthetic_tokens=0 if val_path is not None else 4096,
            valid_vocab_size=model_cfg.readout_cfg.vocab_size,
            val_shard_path=val_path,
        )
        rep_seq = min(rep_seq, int(rep_pack[0].size(1)))
        step0_ev = evaluate_qubit_ensemble_rep64k(
            model,
            eval_pack=rep_pack,
            seq_len=rep_seq,
            batch_size=max(1, eval_mb),
            eval_vocab_chunk_size=run_cfg.eval_vocab_chunk,
        )
        int8_delta = _audit_int8_reload_delta(model, rep_pack[0])
        beta_0 = _scalar_to_float(model.readout.compute_beta_eff())
        logger.log_eval(0, {**step0_ev, "current_beta": beta_0, "zero_data_peek": True, "tokens_M": 0.0})

    if spy.violations:
        raise RuntimeError(f"Zero-data-peek Step-0 violation detected: {spy.violations}")
    zero_data_peek_verified = True

    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode=run_cfg.packing_mode)
    step_callables: dict[tuple[int, int], Callable[[Tensor, Tensor, int, float, float], Tensor]] = {}
    cum_tokens = 0
    tokens_since_sync = 0
    best_ar_val_ce = float(step0_ev["val_ce"])
    last_loss_t: Tensor | None = None
    last_step_t0 = time.perf_counter()

    model.train()
    for step in range(1, run_cfg.total_steps + 1):
        mb, seq_t = resolve_progressive_bucket(step, run_cfg.total_steps, run_cfg.buckets)
        bucket_key = (mb, seq_t)
        if bucket_key not in step_callables:
            if len(step_callables) >= STATIC_BUCKET_COUNT_MAX:
                raise RuntimeError(f"Exceeded max {STATIC_BUCKET_COUNT_MAX} compiled buckets.")
            step_callables[bucket_key] = _make_bucket_step_fn(model, opt_bundle, device, run_cfg.compile_backend)

        xb, yb, _ = streamer.sample_sequential_batch(step - 1, mb, seq_t, device)
        beta_mult = compute_beta_lr_multiplier(step, opt_cfg)
        lr_mult = compute_wsd_lr_multiplier(step, run_cfg.total_steps, run_cfg.warmup_steps, run_cfg.cooldown_fraction)
        last_loss_t = step_callables[bucket_key](xb, yb, step, beta_mult, lr_mult)
        step_tokens = mb * seq_t
        cum_tokens += step_tokens
        tokens_since_sync += step_tokens
        ema_offloader.tokens_per_step = float(max(1, step_tokens))
        ema_offloader.update(step=step, total_steps=run_cfg.total_steps)

        if step % run_cfg.sync_interval == 0 or step == run_cfg.total_steps:
            _sync_accelerator(device)
            dt = max(1.0e-6, time.perf_counter() - last_step_t0)
            tok_s = float(tokens_since_sync) / dt
            tokens_since_sync = 0
            loss_val = _scalar_to_float(last_loss_t)
            logger.log_step(step, loss_val, tok_s, lr_mult=lr_mult, tokens_M=float(cum_tokens) / 1.0e6)
            last_step_t0 = time.perf_counter()

        if step % run_cfg.eval_every_steps == 0 and step < run_cfg.total_steps:
            ev = evaluate_qubit_ensemble_rep64k(
                model,
                eval_pack=rep_pack,
                seq_len=rep_seq,
                batch_size=max(1, mb),
                eval_vocab_chunk_size=run_cfg.eval_vocab_chunk,
            )
            best_ar_val_ce = min(best_ar_val_ce, float(ev["val_ce"]))
            logger.log_eval(
                step,
                {**ev, "current_beta": _scalar_to_float(model.readout.compute_beta_eff()), "tokens_M": cum_tokens / 1.0e6},
            )
            model.train()

    p11_active = bool(run_cfg.enable_p11_mtp and best_ar_val_ce <= P11_MIN_AR_CE_GATE)
    if run_cfg.enable_p11_mtp and not p11_active:
        print(f"[P11 Gate] Keeping P11 disabled: best_ar_val_ce={best_ar_val_ce:.4f} > {P11_MIN_AR_CE_GATE:.2f}")

    final_ev = evaluate_qubit_ensemble_rep64k(
        model,
        eval_pack=rep_pack,
        seq_len=rep_seq,
        batch_size=max(1, eval_mb),
        eval_vocab_chunk_size=run_cfg.eval_vocab_chunk,
    )
    logger.log_eval(
        run_cfg.total_steps,
        {**final_ev, "current_beta": _scalar_to_float(model.readout.compute_beta_eff()), "tokens_M": cum_tokens / 1.0e6},
    )

    soup_metrics: dict[str, float] = {}
    if run_cfg.eval_soup and ema_offloader._initialized:
        sd_live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with ema_offloader.average_parameters(slot="blend"):
            sd_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        soup_sd, soup_metrics = blend_wave102_spectral_soup(sd_live, sd_ema, alpha=0.5, mode="riemannian_spectral")
        model.load_state_dict(soup_sd, strict=True)

    official_metrics: dict[str, float] = {}
    if not run_cfg.skip_official_10m and val_path is not None and val_path.is_file():
        official_metrics = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=val_path,
            max_eval_tokens=run_cfg.official_max_tokens,
            batch_size=max(1, eval_mb),
            seq_len=rep_seq,
            eval_vocab_chunk_size=run_cfg.eval_vocab_chunk,
        )
        logger.log_official_shard0(run_cfg.total_steps, {**official_metrics, "tokens_M": cum_tokens / 1.0e6})

    ckpt_dir = Path(run_cfg.out_dir) if run_cfg.out_dir.strip() else (REPO_ROOT / ".cache" / "checkpoints" / "wave102")
    ckpt_path = ckpt_dir / f"{run_cfg.run_key}_final.pt"
    _save_checkpoint_atomic(
        ckpt_path,
        model,
        model_cfg,
        {"zero_data_peek_verified": zero_data_peek_verified, "int8_reload_max_delta": int8_delta},
    )

    extra_summary = {
        "zero_data_peek_verified": zero_data_peek_verified,
        "int8_reload_max_delta": float(int8_delta),
        "topology_mode": model_cfg.topology_mode,
        "mlp_mode": model_cfg.mlp_mode,
        "p11_mtp_enabled": p11_active,
        "progressive_buckets": [list(b) for b in run_cfg.buckets],
        "ema_tokens_per_step": float(ema_offloader.tokens_per_step),
        "checkpoint_path": str(ckpt_path),
        "soup_metrics": soup_metrics,
        "official_shard0": official_metrics,
    }
    res_payload = logger.finalize(extra_summary=extra_summary)
    _mirror_out_json(logger.results_path, run_cfg.out_json)
    print(f"COMPLETED {run_cfg.run_key} | checkpoint={ckpt_path}")
    return res_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct Wave 102 scaling CLI parser covering TPU/CUDA/CPU, `P5`, `P6`, `P8`, `P9`."""
    p = argparse.ArgumentParser(description="Wave 102 XLA & Looped Quantum GPT Scaling Runner")
    p.add_argument("--run-key", type=str, default="w102_scaling_run")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "tpu", "cuda", "cpu"))
    p.add_argument("--compile-backend", type=str, default="auto")
    p.add_argument("--topology-mode", type=str, default="unlooped_8l", choices=VALID_TOPOLOGY_MODES)
    p.add_argument("--mlp-mode", type=str, default="dense_4x", choices=VALID_MLP_MODES)
    p.add_argument("--d-c", type=int, default=WAVE102_DEFAULT_DC)
    p.add_argument("--n-heads", type=int, default=WAVE102_DEFAULT_HEADS)
    p.add_argument("--vocab-size", type=int, default=WAVE102_VALID_VOCAB_SIZE)
    p.add_argument("--vocab-pad", type=int, default=WAVE102_POW2_VOCAB_PAD)
    p.add_argument("--bos-token-id", type=int, default=None)
    p.add_argument("--ve-num-phases", type=int, default=WAVE102_VE_PHASES_128)
    p.add_argument("--window-size", type=int, default=WAVE102_DEFAULT_WINDOW)
    p.add_argument("--readout-proj-dim", type=int, default=WAVE102_FACTORED_SUBSPACE_DIM)
    p.add_argument("--readout-chunk-tokens", type=int, default=WAVE102_DEFAULT_CHUNK_TOKENS)
    p.add_argument("--use-pallas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bfloat16-weights", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-cuda-fp8", action="store_true")
    p.add_argument("--enable-int8-ste", action="store_true")
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--checkpoint-readout", action="store_true")
    p.add_argument("--train-shards", type=str, default="")
    p.add_argument("--val-path", type=str, default="")
    p.add_argument("--num-shards", type=int, default=9)
    p.add_argument("--total-steps", type=int, default=0)
    p.add_argument("--target-tokens", type=int, default=0)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--progressive-buckets", type=str, default="")
    p.add_argument(
        "--packing-mode",
        type=str,
        default="bos_aligned_100pct",
        choices=("strided_legacy", "bos_aligned_100pct", "hybrid_50pct_bos"),
    )
    p.add_argument("--sync-interval", type=int, default=WAVE102_DEFAULT_SYNC_INTERVAL)
    p.add_argument("--muon-lr", type=float, default=WAVE102_MUON_DEFAULT_LR)
    p.add_argument("--adam-lr", type=float, default=WAVE102_ADAM_DEFAULT_LR)
    p.add_argument("--beta-lr", type=float, default=WAVE102_BETA_DEFAULT_LR)
    p.add_argument("--beta-freeze-steps", type=int, default=WAVE102_BETA_FREEZE_STEPS)
    p.add_argument("--beta-ramp-steps", type=int, default=WAVE102_BETA_RAMP_END_STEP)
    p.add_argument("--warmup-steps", type=int, default=WAVE102_WARMUP_STEPS)
    p.add_argument("--cooldown-fraction", type=float, default=WAVE102_WSD_COOLDOWN_FRAC)
    p.add_argument("--ema-update-every", type=int, default=WAVE102_EMA_UPDATE_EVERY)
    p.add_argument("--eval-every-steps", type=int, default=WAVE102_DEFAULT_EVAL_EVERY)
    p.add_argument("--eval-vocab-chunk", type=int, default=WAVE102_DEFAULT_EVAL_CHUNK)
    p.add_argument("--official-max-tokens", type=int, default=WAVE102_OFFICIAL_MAX_TOKENS)
    p.add_argument("--skip-official-10m", action="store_true")
    p.add_argument("--eval-soup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-p11-mtp", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=WAVE102_DEFAULT_SEED)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--out-json", "--json-out", dest="out_json", type=str, default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    model_cfg, opt_cfg, run_cfg = _build_configs_from_args(args)
    train_paths, val_path = _resolve_train_and_val_paths(args, model_cfg.effective_bos_token_id)
    run_training(model_cfg, opt_cfg, run_cfg, train_paths, val_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
