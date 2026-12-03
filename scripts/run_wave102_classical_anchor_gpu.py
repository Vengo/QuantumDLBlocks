#!/usr/bin/env python3
"""Iso-FLOP Classical Anchor (`CompiledLeaderboardClassicalGPT`) FineWeb GPU Trainer (`Wave 102` / `P7` / `M5`).

When to Use This Script:
- Trains the Iso-FLOP classical baseline (`iso_w102_factored`: `24L, d=1152, H=9, hidden=4608,
  skip=(12,), long_window_layers=(0,4,8,12,16,20,23), num_value_embeddings=3, 666.65M params`,
  `2.9889` analytical / `2.9347` meta GFLOPs/tok) on Official `FineWeb` (`BOSAlignedMultiShardStreamer`,
  `packing_mode="bos_aligned_100pct"`) for `RTX 5060 Ti (16 GB)` or CPU smoke tests.
- Enforces strict zero-data-peek Step-0 legality (`_TrainingShardReadSpy`), tags
  `"op_purity_exempt": True`, supports `--micro-batch`, `--grad-accum`, `--activation-checkpointing`,
  WSD warmup/cooldown, optional `--compile`, and writes M3-compatible checkpoints (`{"model", "cfg",
  "model_family", "arch", "meta"}`) loadable by `scripts/eval_downstream_ar.py`.

Provenance: `Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `M5` (Rules 1-9 compliant).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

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
from qdlblocks.models import compiled_leaderboard_classical_gpt as compiled_classical_mod  # noqa: E402
from qdlblocks.models.compiled_leaderboard_classical_gpt import (  # noqa: E402
    DEFAULT_BOS_TOKEN_ID,
    DEFAULT_LEADERBOARD_ADAM_BETA1,
    DEFAULT_LEADERBOARD_ADAM_BETA2,
    DEFAULT_LEADERBOARD_ADAM_EPS,
    DEFAULT_LEADERBOARD_HEAD_LR,
    DEFAULT_LEADERBOARD_MUON_LR,
    DEFAULT_LEADERBOARD_MUON_WARMUP_STEPS,
    DEFAULT_LEADERBOARD_SCALAR_LR,
    DEFAULT_LEADERBOARD_WTE_LR,
    DEFAULT_MODDED_VAL_TOKENS,
    DEFAULT_VALID_FINEWEB_VOCAB_SIZE,
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    CompiledLeaderboardOptimizerConfig,
    build_compiled_leaderboard_optimizers,
    evaluate_compiled_leaderboard_validation,
)
from scripts.eval_downstream_ar import (  # noqa: E402
    measure_classical_flops_per_tok,
    select_isoflop_classical_config,
)
from scripts.run_wave102_tpu_and_gpu_scaling import compute_wsd_lr_multiplier  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md & Milestone M5 Classical Anchor Scope
# ==============================================================================
WAVE102_CLASSICAL_DEFAULT_PRESET: str = "iso_w102_factored"
WAVE102_CLASSICAL_DEFAULT_SEQ_LEN: int = 1024
WAVE102_CLASSICAL_DEFAULT_MB: int = 4
WAVE102_CLASSICAL_DEFAULT_GRAD_ACCUM: int = 16
WAVE102_CLASSICAL_DEFAULT_CE_CHUNK: int = 4096
WAVE102_CLASSICAL_DEFAULT_EVAL_CHUNK: int = 2048
WAVE102_CLASSICAL_DEFAULT_WARMUP_STEPS: int = 100
WAVE102_CLASSICAL_DEFAULT_COOLDOWN_FRAC: float = 0.20
WAVE102_CLASSICAL_DEFAULT_SYNC_INTERVAL: int = 1
WAVE102_CLASSICAL_DEFAULT_EVAL_EVERY: int = 50
WAVE102_CLASSICAL_TARGET_TOKENS_DEFAULT: int = 200_000_000
WAVE102_CLASSICAL_OFFICIAL_MAX_TOKENS: int = DEFAULT_MODDED_VAL_TOKENS
WAVE102_CLASSICAL_FINEWEB_MAGIC: int = 20240520
WAVE102_CLASSICAL_FINEWEB_HEADER_INTS: int = 256
WAVE102_CLASSICAL_SYNTH_SHARD_TOKENS: int = 4096
WAVE102_CLASSICAL_TINY_LAYERS: int = 2
WAVE102_CLASSICAL_TINY_DIM: int = 64
WAVE102_CLASSICAL_TINY_HEADS: int = 2
WAVE102_CLASSICAL_TINY_HIDDEN: int = 256
WAVE102_CLASSICAL_TINY_VOCAB: int = 256
WAVE102_CLASSICAL_TINY_SEQ_LEN: int = 64
WAVE102_CLASSICAL_BYTES_PER_GIB: float = float(1024 ** 3)
WAVE102_CLASSICAL_DEFAULT_SEED: int = 1337
WAVE102_CLASSICAL_MAX_PPL_EXP: float = 20.0
WAVE102_CLASSICAL_SM120_MAJOR: int = 12
WAVE102_CLASSICAL_MODEL_FAMILY: str = "compiled_classical"
WAVE102_CLASSICAL_ARCH_NAME: str = "compiled_leaderboard_classical"
WAVE102_CLASSICAL_OP_PURITY_EXEMPT_REASON: str = "Iso-FLOP Classical Anchor (CompiledLeaderboardClassicalGPT, P7)"


@dataclass(frozen=True)
class ClassicalAnchorRunConfig:
    """Bundled Wave 102 Iso-FLOP classical anchor training configuration (`Rule 2`)."""

    run_key: str
    preset: str
    device_req: str
    micro_batch: int
    grad_accum: int
    seq_len: int
    total_steps: int
    sync_interval: int
    eval_every_steps: int
    eval_vocab_chunk: int
    official_max_tokens: int
    skip_official_10m: bool
    save_every: int
    packing_mode: PackingStrategyMode
    warmup_steps: int
    cooldown_fraction: float
    grad_clip: float
    activation_checkpointing: bool
    compile_backbone: bool
    tiny: bool
    synthetic_smoke: bool
    seed: int
    ckpt_dir: str
    out_json: str


def _resolve_device(device_req: str) -> torch.device:
    req = str(device_req).lower().strip()
    if req == "cuda":
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_req!r}; expected auto|cuda|cpu.")


def _write_synthetic_bin_shard(path: Path, num_tokens: int, vocab_size: int, bos_id: int, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros(WAVE102_CLASSICAL_FINEWEB_HEADER_INTS, dtype=np.int32)
    header[0] = WAVE102_CLASSICAL_FINEWEB_MAGIC
    header[1] = 1
    header[2] = int(num_tokens)
    rng = np.random.default_rng(int(seed))
    toks = rng.integers(0, max(2, int(vocab_size) - 1), size=int(num_tokens), dtype=np.uint16)
    toks[::32] = np.uint16(min(bos_id, max(0, int(vocab_size) - 1)))
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(toks.tobytes())
    return path


def _resolve_train_and_val_paths(args: argparse.Namespace, vocab_size: int) -> tuple[tuple[Path, ...], Path | None]:
    if args.train_shards.strip():
        train_paths = tuple(Path(p.strip()) for p in args.train_shards.split(",") if p.strip())
        val_p = Path(args.val_path.strip()) if args.val_path.strip() else None
        return train_paths, val_p

    if args.synthetic_smoke or args.tiny:
        base_dir = Path(args.ckpt_dir) if args.ckpt_dir.strip() else (REPO_ROOT / ".cache" / "w102_classical_synth")
        synth_dir = base_dir / "synth_shards"
        bos_id = min(DEFAULT_BOS_TOKEN_ID, max(0, int(vocab_size) - 1))
        t_p = _write_synthetic_bin_shard(
            synth_dir / "fineweb_train_000001.bin",
            WAVE102_CLASSICAL_SYNTH_SHARD_TOKENS,
            vocab_size,
            bos_id,
            args.seed + 1,
        )
        if args.val_path.strip():
            val_p = Path(args.val_path.strip())
        else:
            val_p = _write_synthetic_bin_shard(
                synth_dir / "fineweb_val_000000.bin",
                WAVE102_CLASSICAL_SYNTH_SHARD_TOKENS,
                vocab_size,
                bos_id,
                args.seed + 2,
            )
        return (t_p,), val_p

    train_list = ensure_official_fineweb_shards_cached(
        max_shards=max(1, int(args.num_shards)),
        cache_dir=FINEWEB_CACHE_DIR_900M,
    )
    val_p = (
        Path(args.val_path.strip())
        if args.val_path.strip()
        else (FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin")
    )
    return tuple(train_list), val_p


def _build_configs_from_args(
    args: argparse.Namespace,
) -> tuple[CompiledLeaderboardClassicalConfig, CompiledLeaderboardOptimizerConfig, ClassicalAnchorRunConfig, dict[str, Any]]:
    device = _resolve_device(args.device)
    seq_len = int(args.seq_len)
    if args.tiny and seq_len == WAVE102_CLASSICAL_DEFAULT_SEQ_LEN:
        seq_len = WAVE102_CLASSICAL_TINY_SEQ_LEN

    if args.tiny:
        base_cfg = CompiledLeaderboardClassicalConfig(
            vocab_size=WAVE102_CLASSICAL_TINY_VOCAB,
            embed_dim=WAVE102_CLASSICAL_TINY_DIM,
            num_heads=WAVE102_CLASSICAL_TINY_HEADS,
            num_layers=WAVE102_CLASSICAL_TINY_LAYERS,
            hidden_dim=WAVE102_CLASSICAL_TINY_HIDDEN,
            max_seq_len=max(64, seq_len),
            num_value_embeddings=1,
            skip_attn_layers=(),
            long_window_layers=(0, 1),
            ce_chunk_tokens=min(int(args.ce_chunk_tokens), 256),
            use_flex_doc_swc=False,
            bfloat16_weights=(device.type == "cuda"),
        )
        iso_info: dict[str, Any] = {
            "preset": "tiny_smoke",
            "op_purity_exempt": True,
            "op_purity_exempt_reason": WAVE102_CLASSICAL_OP_PURITY_EXEMPT_REASON,
        }
    else:
        base_cfg, iso_info = select_isoflop_classical_config(args.preset)
        overrides: dict[str, Any] = {
            "max_seq_len": max(seq_len, int(base_cfg.max_seq_len)),
            "ce_chunk_tokens": int(args.ce_chunk_tokens),
            "use_flex_doc_swc": False,
            "bfloat16_weights": (device.type == "cuda"),
        }
        if args.num_layers is not None:
            overrides["num_layers"] = int(args.num_layers)
        if args.embed_dim is not None:
            overrides["embed_dim"] = int(args.embed_dim)
        if args.num_heads is not None:
            overrides["num_heads"] = int(args.num_heads)
        if args.hidden_dim is not None:
            overrides["hidden_dim"] = int(args.hidden_dim)
        if args.vocab_size is not None:
            overrides["vocab_size"] = int(args.vocab_size)
        base_cfg = replace(base_cfg, **overrides)

    mb = max(1, int(args.micro_batch))
    grad_accum = max(1, int(args.grad_accum))
    tok_per_step = mb * grad_accum * seq_len
    if int(args.max_steps) > 0:
        total_steps = int(args.max_steps)
    elif int(args.target_tokens) > 0:
        total_steps = max(1, int(math.ceil(float(args.target_tokens) / float(max(1, tok_per_step)))))
    else:
        total_steps = 100

    opt_cfg = CompiledLeaderboardOptimizerConfig(
        muon_lr=float(args.muon_lr),
        muon_warmup_steps=int(args.muon_warmup_steps),
        wte_lr=float(args.wte_lr),
        head_lr=float(args.head_lr),
        scalar_lr=float(args.scalar_lr),
        weight_decay=float(args.weight_decay),
    )
    run_cfg = ClassicalAnchorRunConfig(
        run_key=str(args.run_key),
        preset=str(args.preset),
        device_req=str(args.device),
        micro_batch=mb,
        grad_accum=grad_accum,
        seq_len=seq_len,
        total_steps=total_steps,
        sync_interval=max(1, int(args.sync_interval)),
        eval_every_steps=max(1, int(args.eval_every_steps)),
        eval_vocab_chunk=max(64, int(args.eval_vocab_chunk)),
        official_max_tokens=int(args.official_max_tokens),
        skip_official_10m=bool(args.skip_official_10m or args.synthetic_smoke or args.tiny),
        save_every=max(0, int(args.save_every)),
        packing_mode=args.packing_mode,
        warmup_steps=int(args.warmup_steps),
        cooldown_fraction=float(args.cooldown_fraction),
        grad_clip=float(args.grad_clip),
        activation_checkpointing=bool(args.activation_checkpointing),
        compile_backbone=bool(args.compile),
        tiny=bool(args.tiny),
        synthetic_smoke=bool(args.synthetic_smoke),
        seed=int(args.seed),
        ckpt_dir=str(args.ckpt_dir),
        out_json=str(args.out_json),
    )
    return base_cfg, opt_cfg, run_cfg, iso_info


def _wrap_blocks_with_checkpointing_(model: CompiledLeaderboardClassicalGPT) -> None:
    """Wrap block forwards with `use_reentrant=False` activation checkpointing without altering `state_dict`."""
    for blk in model.blocks:
        orig_fwd = blk.forward

        def _make_ckpt_fwd(fn: Any) -> Any:
            def _ckpt_call(
                x: Tensor,
                x_0: Tensor,
                cos_4d: Tensor,
                sin_4d: Tensor,
                v_0: Tensor | None = None,
                ve_l: Tensor | None = None,
                block_mask: Any = None,
                q_scale: Tensor | None = None,
            ) -> tuple[Tensor, Tensor | None]:
                if torch.is_grad_enabled() and x.requires_grad:
                    return torch_checkpoint(
                        fn, x, x_0, cos_4d, sin_4d, v_0, ve_l, block_mask, q_scale, use_reentrant=False
                    )
                return fn(x, x_0, cos_4d, sin_4d, v_0=v_0, ve_l=ve_l, block_mask=block_mask, q_scale=q_scale)

            return _ckpt_call

        blk.forward = _make_ckpt_fwd(orig_fwd)  # type: ignore[method-assign]


@torch.no_grad()
def _evaluate_classical_rep64k(
    model: CompiledLeaderboardClassicalGPT,
    rep_pack: tuple[Tensor, Tensor],
    batch_size: int,
    valid_vocab_size: int,
    chunk_tokens: int,
) -> dict[str, float]:
    """Evaluate `CompiledLeaderboardClassicalGPT` on `Rep64K` pack without materializing full logits."""
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    x_all, y_all = rep_pack
    n_seqs = int(x_all.size(0))
    total_tok = 0
    total_nll = 0.0
    total_top1 = 0
    amp_on = dev.type == "cuda"
    v_eff = min(int(valid_vocab_size), int(model.vocab_size))

    for b0 in range(0, n_seqs, max(1, int(batch_size))):
        b1 = min(n_seqs, b0 + max(1, int(batch_size)))
        xb = x_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        yb = y_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
            x_final = model.forward_features(xb)
        x_flat = x_final.reshape(-1, x_final.size(-1))
        y_flat = yb.reshape(-1)
        n_b = int(x_flat.size(0))
        c_step = max(64, min(int(chunk_tokens), n_b))
        for c0 in range(0, n_b, c_step):
            c1 = min(n_b, c0 + c_step)
            logits_c = model.compute_logits(x_flat[c0:c1])[:, :v_eff].float()
            yc = y_flat[c0:c1]
            total_nll += float(F.cross_entropy(logits_c, yc, reduction="sum").item())
            total_top1 += int((logits_c.argmax(dim=-1) == yc).sum().item())
            total_tok += int(yc.numel())

    if was_training:
        model.train()
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    val_ce = total_nll / float(max(1, total_tok))
    return {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(WAVE102_CLASSICAL_MAX_PPL_EXP, val_ce)), 4),
        "top1_acc": round(100.0 * float(total_top1) / float(max(1, total_tok)), 4),
        "eval_tokens": float(total_tok),
        "eval_wall_s": round(wall_s, 3),
        "eval_tok_per_s": round(float(total_tok) / wall_s, 1),
    }


def _resolve_data_dirs() -> tuple[Path, Path]:
    qdl_dir = os.environ.get("QDL_DATA_DIR", "").strip()
    base = Path(qdl_dir) if qdl_dir else (REPO_ROOT / ".cache")
    return base / "live_logs", base / "model_cards"


def _save_classical_checkpoint_atomic(
    path: Path,
    model: CompiledLeaderboardClassicalGPT,
    meta: dict[str, Any],
) -> Path:
    """Save M3/P7-loadable checkpoint (`model`, `cfg`, `model_family`, `arch`, `meta`) atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_sd = {k.replace("_orig_mod.", ""): v.detach().to(device="cpu") for k, v in model.state_dict().items()}
    payload = {
        "model": clean_sd,
        "cfg": asdict(model.cfg),
        "model_family": WAVE102_CLASSICAL_MODEL_FAMILY,
        "arch": WAVE102_CLASSICAL_ARCH_NAME,
        "meta": meta,
    }
    tmp = path.parent / f".{path.name}.tmp"
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _mirror_out_json(results_path: Path, out_json: str) -> None:
    if not out_json.strip() or not results_path.is_file():
        return
    dst = Path(out_json)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    tmp.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp.replace(dst)


def _apply_lr_multiplier_(
    optimizers: tuple[Any, ...],
    base_lrs: tuple[list[float], ...],
    lr_mult: float,
) -> None:
    for opt, lrs in zip(optimizers, base_lrs, strict=True):
        for pg, b_lr in zip(opt.param_groups, lrs, strict=True):
            pg["lr"] = float(b_lr) * float(lr_mult)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _disable_sm120_triton_softcap_ce_if_needed(device: torch.device) -> bool:
    """Disable `compiled_leaderboard_classical_gpt.HAS_TRITON` on SM >= 12.0 to avoid 16x/step LLVMDIScope stalls."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if int(major) < WAVE102_CLASSICAL_SM120_MAJOR:
        return False
    compiled_classical_mod.HAS_TRITON = False
    print("[SM120 Safety] Disabled Triton softcap CE fallback loop (HAS_TRITON=False)", flush=True)
    return True


def run_classical_anchor_training(
    model_cfg: CompiledLeaderboardClassicalConfig,
    opt_cfg: CompiledLeaderboardOptimizerConfig,
    run_cfg: ClassicalAnchorRunConfig,
    train_paths: tuple[Path, ...],
    val_path: Path | None,
    iso_info: dict[str, Any],
) -> dict[str, Any]:
    """Execute zero-peek Step-0 eval, FineWeb training, periodic saving, and Shard-0 validation."""
    torch.manual_seed(run_cfg.seed)
    np.random.seed(run_cfg.seed)
    device = _resolve_device(run_cfg.device_req)
    _disable_sm120_triton_softcap_ce_if_needed(device)
    live_logs_dir, model_cards_dir = _resolve_data_dirs()
    v_eval = min(DEFAULT_VALID_FINEWEB_VOCAB_SIZE, int(model_cfg.vocab_size))

    meta_gflops: float | None = None
    try:
        meta_gflops = round(measure_classical_flops_per_tok(model_cfg, run_cfg.seq_len) / 1.0e9, 4)
    except Exception:
        meta_gflops = None

    compile_active = False
    with _TrainingShardReadSpy(forbidden_paths=train_paths) as spy:
        model = CompiledLeaderboardClassicalGPT(model_cfg).to(device)
        if run_cfg.activation_checkpointing:
            _wrap_blocks_with_checkpointing_(model)
        if run_cfg.compile_backbone and device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            if int(major) >= WAVE102_CLASSICAL_SM120_MAJOR:
                print(
                    f"[SM120 Safety] Skipping torch.compile Inductor on SM {major}.x "
                    "(Triton LLVMDIScope guard); running eager BF16.",
                    flush=True,
                )
            else:
                model.enable_compiled_backbone(dynamic=False)
                compile_active = True

        muon_opt, adam_opt = build_compiled_leaderboard_optimizers(model, opt_cfg)
        base_muon_lrs = [float(g["lr"]) for g in muon_opt.param_groups]
        base_adam_lrs = [float(g["lr"]) for g in adam_opt.param_groups]

        total_params = sum(p.numel() for p in model.parameters())
        eff_batch = run_cfg.micro_batch * run_cfg.grad_accum
        target_tok_m = round(float(run_cfg.total_steps * eff_batch * run_cfg.seq_len) / 1.0e6, 4)

        spec = ExperimentIntentSpec(
            run_key=run_cfg.run_key,
            wave_id="W102",
            plan_id="EXPERIMENT_PLAN_122",
            task_domain="micro_verification" if (run_cfg.tiny or run_cfg.synthetic_smoke) else "fineweb_speedrun",
            hypothesis_intent=f"Iso-FLOP Classical Anchor ({run_cfg.preset}, {model_cfg.num_layers}L d={model_cfg.embed_dim})",
            architecture_summary=f"CompiledLeaderboardClassicalGPT_L{model_cfg.num_layers}_d{model_cfg.embed_dim}",
            hardware_budget=f"{device.type.upper()} Wave102 Classical Anchor",
            arch_family="classical_modded",
            batch_size=eff_batch,
            seq_len=run_cfg.seq_len,
            total_steps=run_cfg.total_steps,
            target_tokens_M=target_tok_m,
            params_M=round(total_params / 1.0e6, 4),
            active_dense_params_M=round(total_params / 1.0e6, 4),
            embed_dim=model_cfg.embed_dim,
            num_layers=model_cfg.num_layers,
            schedule="wsd",
        )
        print(format_intent_header_block(spec), end="")
        logger = StandardizedExperimentLogger(spec, live_logs_dir=live_logs_dir, model_cards_dir=model_cards_dir)

        rep_seq = min(int(model_cfg.max_seq_len), int(run_cfg.seq_len), 1024)
        if val_path is not None and val_path.is_file() and val_path.stat().st_size < 20_972_544:
            val_avail = max(1, (int(val_path.stat().st_size) - 1024) // 2 - 1)
            rep_seq = min(rep_seq, val_avail)
        rep_pack = load_rep64k_or_synthetic_pack(
            seq_len=rep_seq,
            synthetic_tokens=0 if val_path is not None else 4096,
            valid_vocab_size=v_eval,
            val_shard_path=val_path,
        )
        step0_ev = _evaluate_classical_rep64k(model, rep_pack, run_cfg.micro_batch, v_eval, run_cfg.eval_vocab_chunk)
        logger.log_eval(0, {**step0_ev, "zero_data_peek": True, "tokens_M": 0.0})

    if spy.violations:
        raise RuntimeError(f"Zero-data-peek Step-0 violation detected: {spy.violations}")
    zero_data_peek_verified = True

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode=run_cfg.packing_mode)
    ckpt_dir = Path(run_cfg.ckpt_dir) if run_cfg.ckpt_dir.strip() else (REPO_ROOT / ".cache" / "checkpoints" / "wave102")
    saved_ckpts: list[str] = []
    cum_tokens = 0
    tokens_since_sync = 0
    steady_tok_total = 0
    steady_dt_total = 0.0
    sample_idx = 0
    amp_on = device.type == "cuda"
    last_sync_t0 = time.perf_counter()
    last_loss_val = float(step0_ev["val_ce"])

    model.train()
    for step in range(1, run_cfg.total_steps + 1):
        step_t0 = time.perf_counter()
        lr_mult = compute_wsd_lr_multiplier(step, run_cfg.total_steps, run_cfg.warmup_steps, run_cfg.cooldown_fraction)
        _apply_lr_multiplier_((muon_opt, adam_opt), (base_muon_lrs, base_adam_lrs), lr_mult)
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)

        loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        inv_ga = 1.0 / float(run_cfg.grad_accum)
        for _ in range(run_cfg.grad_accum):
            xb, yb, _ = streamer.sample_sequential_batch(sample_idx, run_cfg.micro_batch, run_cfg.seq_len, device)
            sample_idx += 1
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                _, mb_loss = model(xb, yb)
            assert mb_loss is not None
            (mb_loss * inv_ga).backward()
            loss_acc = loss_acc + mb_loss.detach().float() * inv_ga

        if run_cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=run_cfg.grad_clip)
        muon_opt.step()
        adam_opt.step()

        step_tok = eff_batch * run_cfg.seq_len
        cum_tokens += step_tok
        tokens_since_sync += step_tok
        if step > 1 or run_cfg.total_steps == 1:
            _sync_device(device)
            steady_tok_total += step_tok
            steady_dt_total += max(1.0e-6, time.perf_counter() - step_t0)

        if step % run_cfg.sync_interval == 0 or step == run_cfg.total_steps:
            _sync_device(device)
            dt = max(1.0e-6, time.perf_counter() - last_sync_t0)
            tok_s = float(tokens_since_sync) / dt
            tokens_since_sync = 0
            last_loss_val = float(loss_acc.item())
            logger.log_step(step, last_loss_val, tok_s, lr_mult=lr_mult, tokens_M=float(cum_tokens) / 1.0e6)
            last_sync_t0 = time.perf_counter()

        if step % run_cfg.eval_every_steps == 0 and step < run_cfg.total_steps:
            ev = _evaluate_classical_rep64k(model, rep_pack, run_cfg.micro_batch, v_eval, run_cfg.eval_vocab_chunk)
            logger.log_eval(step, {**ev, "tokens_M": cum_tokens / 1.0e6})
            model.train()

        if run_cfg.save_every > 0 and step % run_cfg.save_every == 0 and step < run_cfg.total_steps:
            p_ckpt = _save_classical_checkpoint_atomic(
                ckpt_dir / f"{run_cfg.run_key}_step{step}.pt",
                model,
                {
                    "step": step,
                    "tokens_M": cum_tokens / 1.0e6,
                    "op_purity_exempt": True,
                    "op_purity_exempt_reason": WAVE102_CLASSICAL_OP_PURITY_EXEMPT_REASON,
                    "zero_data_peek_verified": zero_data_peek_verified,
                },
            )
            saved_ckpts.append(str(p_ckpt))

    final_ev = _evaluate_classical_rep64k(model, rep_pack, run_cfg.micro_batch, v_eval, run_cfg.eval_vocab_chunk)
    logger.log_eval(run_cfg.total_steps, {**final_ev, "tokens_M": cum_tokens / 1.0e6})

    official_metrics: dict[str, float] = {}
    if not run_cfg.skip_official_10m and val_path is not None and val_path.is_file():
        official_metrics = evaluate_compiled_leaderboard_validation(
            model,
            val_tokens=val_path,
            val_tokens_budget=run_cfg.official_max_tokens,
            batch_size=max(1, run_cfg.micro_batch),
            seq_len=rep_seq,
            valid_vocab_size=v_eval,
            chunk_tokens=run_cfg.eval_vocab_chunk,
        )
        logger.log_official_shard0(run_cfg.total_steps, {**official_metrics, "tokens_M": cum_tokens / 1.0e6})

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / WAVE102_CLASSICAL_BYTES_PER_GIB
        if device.type == "cuda"
        else 0.0
    )
    steady_tok_s = float(steady_tok_total) / max(1.0e-6, steady_dt_total) if steady_tok_total > 0 else 0.0

    final_ckpt_path = _save_classical_checkpoint_atomic(
        ckpt_dir / f"{run_cfg.run_key}_final.pt",
        model,
        {
            "step": run_cfg.total_steps,
            "tokens_M": cum_tokens / 1.0e6,
            "op_purity_exempt": True,
            "op_purity_exempt_reason": WAVE102_CLASSICAL_OP_PURITY_EXEMPT_REASON,
            "zero_data_peek_verified": zero_data_peek_verified,
            "peak_vram_gb": round(peak_vram_gb, 4),
            "steady_tok_per_s": round(steady_tok_s, 1),
        },
    )
    saved_ckpts.append(str(final_ckpt_path))

    extra_summary = {
        "op_purity_exempt": True,
        "op_purity_exempt_reason": WAVE102_CLASSICAL_OP_PURITY_EXEMPT_REASON,
        "zero_data_peek_verified": zero_data_peek_verified,
        "preset": run_cfg.preset,
        "isoflop_info": iso_info,
        "meta_gflops_per_tok": meta_gflops,
        "micro_batch": run_cfg.micro_batch,
        "grad_accum": run_cfg.grad_accum,
        "effective_batch_tokens": eff_batch * run_cfg.seq_len,
        "activation_checkpointing": run_cfg.activation_checkpointing,
        "compiled_backbone": compile_active,
        "peak_vram_gb": round(peak_vram_gb, 4),
        "steady_tok_per_s": round(steady_tok_s, 1),
        "last_train_loss": round(last_loss_val, 6),
        "checkpoint_path": str(final_ckpt_path),
        "saved_checkpoints": saved_ckpts,
        "official_shard0": official_metrics,
    }
    res_payload = logger.finalize(extra_summary=extra_summary)
    _mirror_out_json(logger.results_path, run_cfg.out_json)
    print(
        f"COMPLETED {run_cfg.run_key} | checkpoint={final_ckpt_path} | "
        f"peak_vram_gb={peak_vram_gb:.3f} | steady_tok_s={steady_tok_s:.1f}"
    )
    return res_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct Wave 102 Classical Anchor CLI parser."""
    p = argparse.ArgumentParser(description="Wave 102 Iso-FLOP Classical Anchor FineWeb Trainer (P7 / M5)")
    p.add_argument("--run-key", type=str, default="w102_classical_iso_200m")
    p.add_argument("--preset", type=str, default=WAVE102_CLASSICAL_DEFAULT_PRESET)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=WAVE102_CLASSICAL_DEFAULT_MB)
    p.add_argument("--grad-accum", type=int, default=WAVE102_CLASSICAL_DEFAULT_GRAD_ACCUM)
    p.add_argument("--seq-len", type=int, default=WAVE102_CLASSICAL_DEFAULT_SEQ_LEN)
    p.add_argument("--ce-chunk-tokens", type=int, default=WAVE102_CLASSICAL_DEFAULT_CE_CHUNK)
    p.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-steps", "--total-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--target-tokens", type=int, default=WAVE102_CLASSICAL_TARGET_TOKENS_DEFAULT)
    p.add_argument("--train-shards", type=str, default="")
    p.add_argument("--val-path", type=str, default="")
    p.add_argument("--num-shards", type=int, default=9)
    p.add_argument(
        "--packing-mode",
        type=str,
        default="bos_aligned_100pct",
        choices=("strided_legacy", "bos_aligned_100pct", "hybrid_50pct_bos"),
    )
    p.add_argument("--muon-lr", type=float, default=DEFAULT_LEADERBOARD_MUON_LR)
    p.add_argument("--muon-warmup-steps", type=int, default=DEFAULT_LEADERBOARD_MUON_WARMUP_STEPS)
    p.add_argument("--wte-lr", type=float, default=DEFAULT_LEADERBOARD_WTE_LR)
    p.add_argument("--head-lr", type=float, default=DEFAULT_LEADERBOARD_HEAD_LR)
    p.add_argument("--scalar-lr", type=float, default=DEFAULT_LEADERBOARD_SCALAR_LR)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=WAVE102_CLASSICAL_DEFAULT_WARMUP_STEPS)
    p.add_argument("--cooldown-fraction", type=float, default=WAVE102_CLASSICAL_DEFAULT_COOLDOWN_FRAC)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--sync-interval", type=int, default=WAVE102_CLASSICAL_DEFAULT_SYNC_INTERVAL)
    p.add_argument("--eval-every-steps", type=int, default=WAVE102_CLASSICAL_DEFAULT_EVAL_EVERY)
    p.add_argument("--eval-vocab-chunk", type=int, default=WAVE102_CLASSICAL_DEFAULT_EVAL_CHUNK)
    p.add_argument("--official-max-tokens", type=int, default=WAVE102_CLASSICAL_OFFICIAL_MAX_TOKENS)
    p.add_argument("--skip-official-10m", action="store_true")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--ckpt-dir", "--out-dir", dest="ckpt_dir", type=str, default="")
    p.add_argument("--json-out", "--out-json", dest="out_json", type=str, default="")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=WAVE102_CLASSICAL_DEFAULT_SEED)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    model_cfg, opt_cfg, run_cfg, iso_info = _build_configs_from_args(args)
    train_paths, val_path = _resolve_train_and_val_paths(args, model_cfg.vocab_size)
    run_classical_anchor_training(model_cfg, opt_cfg, run_cfg, train_paths, val_path, iso_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
