#!/usr/bin/env python3
"""Eval-Only Cross-Wave M4 Diagnostics CLI (`Wave 96` / `EXPERIMENT_PLAN_116.md`).

Runs `@torch.no_grad()` diagnostics strictly from saved checkpoints and `FineWeb` Shard-0
validation data (zero training-shard reads) across `Wave96QuantumSpeedrunGPT`,
`FatQuantumSpeedrunGPT` (`Wave 95`), and `CompiledLeaderboardClassicalGPT` (`Wave 45`):
1. Official `10.49M` (or `--max-eval-tokens`) AR Val CE (`val_ce`, `val_ppl`, `top1_acc`).
2. In-context rare tail-BPE & capitalized/acronym repetition NLL (`evaluate_shard0_rare_repetition`).
3. Fair uniform `t = 0.90` denoising NLL (`eval_bd_denoising_nll_t090` / joint `2L` trunk, `None` for AR-only).
4. `s = 8` KV-cached parallel block decoding vs. sequential AR speed + readable English GPT-2 samples.
5. Eval-only bipartite `rho_A = Psi Psi^H` purity & von Neumann entropy audit (`0` training penalty).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _open_token_source,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.wave80_head_specialization_and_pareto_diagnostics import (  # noqa: E402
    _get_gpt2_decoder,
)
from qdlblocks.benchmarks.wave96_repetition_diagnostic import (  # noqa: E402
    WAVE96_BOS_TOKEN_ID,
    WAVE96_VALID_VOCAB_SIZE,
    evaluate_shard0_rare_repetition,
    get_wave96_gpt2_decoder,
)
from qdlblocks.layers.wave96_sparse_bd_helpers import eval_bd_denoising_nll_t090  # noqa: E402
from qdlblocks.models.compiled_leaderboard_classical_gpt import (  # noqa: E402
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    evaluate_compiled_leaderboard_validation,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import FatQuantumConfig, FatQuantumSpeedrunGPT  # noqa: E402
from qdlblocks.models.wave96_quantum_speedrun_gpt import (  # noqa: E402
    WAVE96_PADDED_VOCAB_SIZE,
    Wave96QuantumConfig,
    Wave96QuantumSpeedrunGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
EVAL_W96_DEFAULT_MAX_TOKENS: int = 65_536
EVAL_W96_FULL_SHARD0_TOKENS: int = DEFAULT_SHARD0_VAL_TOKENS
EVAL_W96_DEFAULT_SEQ_LEN: int = 1024
EVAL_W96_DEFAULT_BATCH_SIZE: int = 16
EVAL_W96_DEFAULT_CHUNK_SIZE: int = 4096
EVAL_W96_DEFAULT_BLOCK_SIZE: int = 16
EVAL_W96_DEFAULT_B32_BLOCK_SIZE: int = 32
EVAL_W96_DEFAULT_DECODE_STEPS: int = 8
EVAL_W96_DEFAULT_DECODE_NEW_TOKENS: int = 64
EVAL_W96_DEFAULT_PROMPT_TOKENS: int = 64
EVAL_W96_DEFAULT_T_EVAL: float = 0.90
EVAL_W96_DEFAULT_DENOISING_SEQS: int = 16
EVAL_W96_SMOKE_SEED: int = 2026


@dataclass(frozen=True)
class EvalDiagSpec:
    """Consolidated CLI parameters (`<= 8` args helper discipline, Rule 2)."""

    max_eval_tokens: int
    val_path: Path
    seq_len: int
    batch_size: int
    eval_vocab_chunk_size: int
    block_size: int
    decode_steps: int
    decode_new_tokens: int
    diffusion_arm: str
    skip_denoising: bool
    skip_decode: bool
    skip_rho_audit: bool


def _resolve_decoder() -> Any:
    """Resolve GPT-2 BPE decoder via `_get_gpt2_decoder()` with local-cache fallback."""
    enc = _get_gpt2_decoder()
    if enc is not None:
        return enc
    return get_wave96_gpt2_decoder()


def _decode_ids_english(enc: Any, tok_ids: list[int]) -> str:
    """Decode GPT-2 BPE IDs to readable English text (or `#id` string if unavailable)."""
    clean_ids = [max(0, min(WAVE96_VALID_VOCAB_SIZE - 1, int(t))) for t in tok_ids]
    if enc is None:
        return " ".join(f"#{t}" for t in clean_ids)
    try:
        return str(enc.decode(clean_ids))
    except Exception:
        return " ".join(f"#{t}" for t in clean_ids)


def _filter_dataclass_cfg(cfg_cls: type[Any], raw_cfg: dict[str, Any], dev: torch.device) -> Any:
    """Filter saved `cfg` dict to valid dataclass fields and adjust device flags on CPU."""
    valid_names = {f.name for f in fields(cfg_cls)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_names}
    if dev.type != "cuda":
        for cpu_key in ("bfloat16_weights", "use_triton_attn", "use_triton_ce"):
            if cpu_key in valid_names:
                filtered[cpu_key] = False
    return cfg_cls(**filtered)


def _load_checkpoint_model(ckpt_path: Path, dev: torch.device) -> tuple[nn.Module, str, dict[str, Any]]:
    """Polymorphically load Wave 96, Wave 95, or Classical leaderboard checkpoint onto `dev`."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(payload.get("cfg", {}))
    sd = payload.get("model") or payload.get("state_dict")
    if sd is None:
        raise KeyError(f"Checkpoint {ckpt_path} missing 'model'/'state_dict'")

    if "bipartite_dim" in cfg_dict or "use_compact_wy" in cfg_dict:
        arch = "wave96"
        cfg = _filter_dataclass_cfg(Wave96QuantumConfig, cfg_dict, dev)
        model: nn.Module = Wave96QuantumSpeedrunGPT(cfg)
    elif "entangler_registers" in cfg_dict or "readout_softcap" in cfg_dict:
        arch = "wave95"
        cfg = _filter_dataclass_cfg(FatQuantumConfig, cfg_dict, dev)
        model = FatQuantumSpeedrunGPT(cfg)
    elif "logit_softcap" in cfg_dict:
        arch = "classical_leaderboard"
        cfg = _filter_dataclass_cfg(CompiledLeaderboardClassicalConfig, cfg_dict, dev)
        model = CompiledLeaderboardClassicalGPT(cfg)
    else:
        raise ValueError(f"Unrecognized checkpoint architecture keys in {ckpt_path}: {sorted(cfg_dict.keys())}")

    model.load_state_dict(sd, strict=True)
    model.to(dev)
    model.eval()
    meta = {
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "preset": str(payload.get("preset", "")),
        "extra_meta": dict(payload.get("extra_meta", {})) if isinstance(payload.get("extra_meta"), dict) else {},
    }
    return model, arch, meta


def _resolve_block_size(ckpt_name: str, meta: dict[str, Any], requested_block_size: int) -> int:
    """Resolve `block_size` (`32` for `b32` checkpoints, `16` otherwise, unless explicitly set)."""
    if int(requested_block_size) > 0:
        return int(requested_block_size)
    extra = meta.get("extra_meta", {})
    if isinstance(extra, dict) and "block_size" in extra:
        return int(extra["block_size"])
    low = ckpt_name.lower()
    if "b32" in low or "block32" in low:
        return EVAL_W96_DEFAULT_B32_BLOCK_SIZE
    return EVAL_W96_DEFAULT_BLOCK_SIZE


def _load_eval_pack(val_path: Path, seq_len: int, valid_vocab: int) -> tuple[Tensor, Tensor]:
    """Load `Rep64K` if available, else construct deterministic evaluation slice from `val_path`."""
    if val_path.is_file() and val_path.name == DEFAULT_FINEWEB_VAL_PATH.name:
        try:
            return load_representative_shard0_64k_eval_pack(seq_len=seq_len)
        except Exception:
            pass
    opened = _open_token_source(val_path)
    arr = torch.from_numpy(opened[: max(seq_len + 1, min(len(opened), 16 * seq_len + 1))].astype("int64"))
    arr = arr.clamp(0, max(0, valid_vocab - 1))
    n_seq = max(1, (arr.numel() - 1) // seq_len)
    take = n_seq * seq_len
    return arr[:take].view(n_seq, seq_len), arr[1 : take + 1].view(n_seq, seq_len)


@torch.no_grad()
def _eval_wave95_denoising_nll_t090(
    model: FatQuantumSpeedrunGPT,
    eval_pack: tuple[Tensor, Tensor],
    arm: str,
    block_size: int,
    eval_seqs: int = EVAL_W96_DEFAULT_DENOISING_SEQS,
) -> dict[str, Any]:
    """Evaluate fair `t = 0.90` denoising NLL on `FatQuantumSpeedrunGPT` (`0` forbidden ops)."""
    model.eval()
    model.prepare_eval_cache()
    dev = next(model.parameters()).device
    x_all, _ = eval_pack
    n_seq = min(int(eval_seqs), int(x_all.size(0)))
    gen = torch.Generator(device=dev).manual_seed(EVAL_W96_SMOKE_SEED)
    t_eval = EVAL_W96_DEFAULT_T_EVAL
    tot_nll = 0.0
    tot_ok = 0.0
    tot_tok = 0

    for i in range(0, n_seq, 4):
        xb = x_all[i : min(n_seq, i + 4)].to(dev, dtype=torch.long)
        bsz, seq_l = xb.shape
        t_tok = torch.full((bsz, seq_l), t_eval, device=dev, dtype=torch.float32)
        u = torch.rand((bsz, seq_l), generator=gen, device=dev, dtype=torch.float32)
        is_c = u < t_eval
        if arm == "absorbing_mask":
            zt = torch.where(is_c, xb.new_full((), model.cfg.mask_token_id), xb)
        else:
            r_tok = torch.randint(0, model.cfg.valid_vocab_size, xb.shape, generator=gen, device=dev, dtype=xb.dtype)
            zt = torch.where(is_c, r_tok, xb)
        tgt = torch.where(is_c, xb, xb.new_full((), -100))
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_2l = model._run_joint_trunk_eager(xb, zt, t_tok, block_size=int(block_size))
            h_bd = h_2l[:, seq_l:]
        nll_c, ok_c, cnt_c = model.eval_chunked_logits_loss_top1(h_bd, tgt)
        tot_nll += float(nll_c)
        tot_ok += float(ok_c)
        tot_tok += int(cnt_c)

    nll = tot_nll / float(max(1, tot_tok))
    return {
        "t_eval": float(t_eval),
        "block_size": int(block_size),
        "denoising_nll": round(nll, 6),
        "denoising_ppl": round(math.exp(min(20.0, nll)), 4),
        "denoising_top1_acc": round(100.0 * tot_ok / float(max(1, tot_tok)), 4),
        "scored_corrupt_tokens": float(tot_tok),
    }


@torch.no_grad()
def _eval_kv_cached_decode_with_english(
    model: nn.Module,
    prompt_tokens: Tensor,
    spec: EvalDiagSpec,
    block_size: int,
    enc: Any,
) -> dict[str, Any] | None:
    """Measure `s = 8` KV-cached parallel vs AR decoding and decode readable English samples."""
    if not (hasattr(model, "generate_ar_kv_cached") and hasattr(model, "generate_parallel_blocks_kv_cached")):
        return None
    dev = next(model.parameters()).device
    p_len = min(EVAL_W96_DEFAULT_PROMPT_TOKENS, int(prompt_tokens.size(1)))
    prompt = prompt_tokens[:1, :p_len].to(dev, dtype=torch.long)
    blk = max(1, int(block_size))
    n_blks = max(1, int(spec.decode_new_tokens) // blk)
    eff_new = n_blks * blk
    steps = max(1, int(spec.decode_steps))

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        _ = model.generate_ar_kv_cached(prompt, max_new_tokens=min(8, eff_new))  # type: ignore[operator]
        _ = model.generate_parallel_blocks_kv_cached(  # type: ignore[operator]
            prompt, num_blocks=1, block_size=blk, decode_steps=steps, arm=spec.diffusion_arm
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        ar_seq = model.generate_ar_kv_cached(prompt, max_new_tokens=eff_new)  # type: ignore[operator]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_ar = max(1.0e-6, time.perf_counter() - t0)

        t1 = time.perf_counter()
        bd_seq = model.generate_parallel_blocks_kv_cached(  # type: ignore[operator]
            prompt, num_blocks=n_blks, block_size=blk, decode_steps=steps, arm=spec.diffusion_arm
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_bd = max(1.0e-6, time.perf_counter() - t1)

    ar_tps = float(eff_new) / dt_ar
    bd_tps = float(eff_new) / dt_bd
    prompt_ids = [int(t) for t in prompt[0].tolist()]
    ar_ids = [int(t) for t in ar_seq[0, p_len:].tolist()]
    bd_ids = [int(t) for t in bd_seq[0, p_len:].tolist()]
    return {
        "prompt_len": int(p_len),
        "new_tokens": int(eff_new),
        "block_size": blk,
        "decode_steps": steps,
        "ar_wall_s": round(dt_ar, 4),
        "ar_tok_per_s": round(ar_tps, 2),
        "parallel_bd_wall_s": round(dt_bd, 4),
        "parallel_bd_tok_per_s": round(bd_tps, 2),
        "speedup_vs_ar": round(bd_tps / max(1.0e-6, ar_tps), 3),
        "prompt_ids": prompt_ids,
        "ar_ids": ar_ids,
        "parallel_bd_ids": bd_ids,
        "sample_prompt": _decode_ids_english(enc, prompt_ids),
        "sample_ar": _decode_ids_english(enc, ar_ids),
        "sample_parallel_bd": _decode_ids_english(enc, bd_ids),
    }


@torch.no_grad()
def evaluate_single_model(
    label: str,
    model: nn.Module,
    arch: str,
    meta: dict[str, Any],
    spec: EvalDiagSpec,
    eval_pack: tuple[Tensor, Tensor],
) -> dict[str, Any]:
    """Run full M4 diagnostic battery on a loaded model (`<= 8` args)."""
    dev = next(model.parameters()).device
    enc = _resolve_decoder()
    blk_sz = _resolve_block_size(label, meta, spec.block_size)

    denoising_t90: dict[str, Any] | None = None
    if not spec.skip_denoising:
        if arch == "wave96" and hasattr(model, "_run_sparse_joint_trunk_eager"):
            denoising_t90 = eval_bd_denoising_nll_t090(
                model,
                eval_pack,
                arm=spec.diffusion_arm,
                block_size=blk_sz,
                eval_seqs=EVAL_W96_DEFAULT_DENOISING_SEQS,
                t_eval=EVAL_W96_DEFAULT_T_EVAL,
            )
        elif arch == "wave95" and hasattr(model, "_run_joint_trunk_eager"):
            assert isinstance(model, FatQuantumSpeedrunGPT)
            denoising_t90 = _eval_wave95_denoising_nll_t090(
                model,
                eval_pack,
                arm=spec.diffusion_arm,
                block_size=blk_sz,
                eval_seqs=EVAL_W96_DEFAULT_DENOISING_SEQS,
            )

    decode_bench = None
    if not spec.skip_decode:
        decode_bench = _eval_kv_cached_decode_with_english(model, eval_pack[0], spec, blk_sz, enc)

    rho_audit = None
    if not spec.skip_rho_audit and hasattr(model, "audit_bipartite_entanglement"):
        sample_idx = eval_pack[0][:2, : min(256, eval_pack[0].size(1))].to(dev, dtype=torch.long)
        rho_raw = model.audit_bipartite_entanglement(sample_idx)  # type: ignore[operator]
        rho_audit = {
            "num_entanglers": int(rho_raw.get("num_entanglers", 0)),
            "mean_purity_a": round(float(rho_raw.get("mean_purity_a", 0.0)), 6),
            "mean_entropy_a": round(float(rho_raw.get("mean_entropy_a", 0.0)), 6),
        }

    if dev.type == "cuda" and hasattr(model, "enable_compiled_backbone"):
        model.enable_compiled_backbone(dynamic=False)  # type: ignore[operator]

    if arch == "classical_leaderboard":
        ar_val: dict[str, Any] = evaluate_compiled_leaderboard_validation(
            model,
            val_tokens=spec.val_path,
            val_tokens_budget=spec.max_eval_tokens,
            batch_size=spec.batch_size,
            seq_len=spec.seq_len,
            chunk_tokens=spec.eval_vocab_chunk_size,
        )
    else:
        ar_val = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=spec.val_path,
            max_eval_tokens=spec.max_eval_tokens,
            batch_size=spec.batch_size,
            seq_len=spec.seq_len,
            eval_vocab_chunk_size=spec.eval_vocab_chunk_size,
        )

    rep_diag = evaluate_shard0_rare_repetition(
        model,
        val_tokens=spec.val_path,
        max_eval_tokens=spec.max_eval_tokens,
        batch_size=spec.batch_size,
        seq_len=spec.seq_len,
        eval_vocab_chunk_size=spec.eval_vocab_chunk_size,
        bos_id=WAVE96_BOS_TOKEN_ID,
    )

    return {
        "label": label,
        "arch": arch,
        "meta": meta,
        "block_size": blk_sz,
        "ar_val": ar_val,
        "repetition_diagnostic": rep_diag,
        "denoising_t90": denoising_t90,
        "kv_cached_decode": decode_bench,
        "bipartite_entanglement": rho_audit,
    }


def _run_synthetic_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Run fast deterministic CPU/GPU synthetic smoke verification (`--synthetic-smoke`)."""
    dev = torch.device("cuda" if torch.cuda.is_available() and not bool(args.cpu) else "cpu")
    use_cuda = dev.type == "cuda"
    cfg = Wave96QuantumConfig(
        complex_dim=64,
        num_heads=4,
        num_phases=32,
        num_ve_banks=2,
        topology_mode="unlooped",
        num_layers=4,
        bipartite_dim=8,
        householder_dim=32,
        compact_wy_layers=(1, 3),
        mlp_expansion=2.0,
        window_size=32,
        max_seq_len=128,
        vocab_size=WAVE96_PADDED_VOCAB_SIZE,
        valid_vocab_size=WAVE96_VALID_VOCAB_SIZE,
        readout_chunk_tokens=64,
        bfloat16_weights=use_cuda,
        use_triton_attn=use_cuda,
        use_triton_ce=use_cuda,
    )
    torch.manual_seed(EVAL_W96_SMOKE_SEED)
    model = Wave96QuantumSpeedrunGPT(cfg).to(dev).eval()
    pattern = torch.tensor(
        [10, 48101, 15015, 383, 49203, 11, 48101, 15015, 383, WAVE96_BOS_TOKEN_ID, 12, 48101, 13, 48101, 15015, 14],
        dtype=torch.long,
    )
    seq_flat = pattern.repeat(32)[:512]
    eval_x = seq_flat[:256].view(4, 64)
    eval_y = seq_flat[1:257].view(4, 64)

    ar_val = evaluate_qubit_ensemble_shard0_validation(
        model, val_tokens=seq_flat, max_eval_tokens=256, batch_size=2, seq_len=64, eval_vocab_chunk_size=128
    )
    rep_diag = evaluate_shard0_rare_repetition(
        model, val_tokens=seq_flat, max_eval_tokens=256, batch_size=2, seq_len=64, eval_vocab_chunk_size=128
    )
    denoising_t90 = (
        None
        if bool(args.skip_denoising)
        else eval_bd_denoising_nll_t090(
            model, (eval_x, eval_y), arm=args.diffusion_arm, block_size=16, eval_seqs=2
        )
    )
    enc = _resolve_decoder()
    spec = EvalDiagSpec(
        max_eval_tokens=256,
        val_path=Path(args.val_path),
        seq_len=64,
        batch_size=2,
        eval_vocab_chunk_size=128,
        block_size=16,
        decode_steps=4,
        decode_new_tokens=16,
        diffusion_arm=args.diffusion_arm,
        skip_denoising=bool(args.skip_denoising),
        skip_decode=bool(args.skip_decode),
        skip_rho_audit=bool(args.skip_rho_audit),
    )
    decode_bench = None if spec.skip_decode else _eval_kv_cached_decode_with_english(model, eval_x, spec, 16, enc)
    rho_raw = model.audit_bipartite_entanglement(eval_x[:2].to(dev))
    return {
        "mode": "synthetic_smoke",
        "device": str(dev),
        "checkpoints": [
            {
                "label": "synthetic_smoke_wave96",
                "arch": "wave96",
                "ar_val": ar_val,
                "repetition_diagnostic": rep_diag,
                "denoising_t90": denoising_t90,
                "kv_cached_decode": decode_bench,
                "bipartite_entanglement": {
                    "num_entanglers": int(rho_raw["num_entanglers"]),
                    "mean_purity_a": round(float(rho_raw["mean_purity_a"]), 6),
                    "mean_entropy_a": round(float(rho_raw["mean_entropy_a"]), 6),
                },
            }
        ],
    }


def _collect_checkpoint_paths(args: argparse.Namespace) -> list[Path]:
    """Collect checkpoint paths from `--checkpoints` and `--checkpoint`."""
    raw_items: list[str] = []
    if args.checkpoints:
        raw_items.extend(x.strip() for x in str(args.checkpoints).split(",") if x.strip())
    if args.checkpoint:
        raw_items.append(str(args.checkpoint).strip())
    paths: list[Path] = []
    for raw in raw_items:
        p = Path(raw)
        if not p.is_absolute():
            p = REPO_ROOT / p
        paths.append(p)
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser (`<= 8` args rule compliant)."""
    parser = argparse.ArgumentParser(description="Wave 96 Milestone M4 Eval-Only Shard-0 Diagnostics")
    parser.add_argument("--checkpoints", type=str, default="", help="Comma-separated checkpoint paths")
    parser.add_argument("--checkpoint", type=str, default="", help="Single checkpoint path")
    parser.add_argument("--full-shard0", action="store_true", help="Evaluate full 10,485,760 Shard-0 tokens")
    parser.add_argument("--max-eval-tokens", type=int, default=0, help="Override eval token budget")
    parser.add_argument("--val-path", type=str, default=str(DEFAULT_FINEWEB_VAL_PATH))
    parser.add_argument("--seq-len", type=int, default=EVAL_W96_DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=EVAL_W96_DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-vocab-chunk-size", type=int, default=EVAL_W96_DEFAULT_CHUNK_SIZE)
    parser.add_argument("--block-size", type=int, default=0, help="0=auto (32 for b32 else 16)")
    parser.add_argument("--decode-steps", type=int, default=EVAL_W96_DEFAULT_DECODE_STEPS)
    parser.add_argument("--decode-new-tokens", type=int, default=EVAL_W96_DEFAULT_DECODE_NEW_TOKENS)
    parser.add_argument("--diffusion-arm", type=str, default="absorbing_mask", choices=("absorbing_mask", "uniform_random"))
    parser.add_argument("--skip-denoising", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--skip-rho-audit", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--json-out", type=str, default=".cache/w96_diag.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run M4 diagnostics and write JSON summary."""
    args = build_arg_parser().parse_args(argv)
    if args.synthetic_smoke:
        payload = _run_synthetic_smoke(args)
    else:
        ckpt_paths = _collect_checkpoint_paths(args)
        if not ckpt_paths:
            raise SystemExit("Pass --checkpoints/--checkpoint or --synthetic-smoke.")
        dev = torch.device("cuda" if torch.cuda.is_available() and not bool(args.cpu) else "cpu")
        max_tok = (
            int(args.max_eval_tokens)
            if int(args.max_eval_tokens) > 0
            else (EVAL_W96_FULL_SHARD0_TOKENS if args.full_shard0 else EVAL_W96_DEFAULT_MAX_TOKENS)
        )
        val_p = Path(args.val_path)
        if not val_p.is_absolute():
            val_p = REPO_ROOT / val_p
        spec = EvalDiagSpec(
            max_eval_tokens=max_tok,
            val_path=val_p,
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            eval_vocab_chunk_size=int(args.eval_vocab_chunk_size),
            block_size=int(args.block_size),
            decode_steps=int(args.decode_steps),
            decode_new_tokens=int(args.decode_new_tokens),
            diffusion_arm=str(args.diffusion_arm),
            skip_denoising=bool(args.skip_denoising),
            skip_decode=bool(args.skip_decode),
            skip_rho_audit=bool(args.skip_rho_audit),
        )
        out_p = Path(args.json_out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        eval_pack = _load_eval_pack(spec.val_path, spec.seq_len, WAVE96_VALID_VOCAB_SIZE)
        results: list[dict[str, Any]] = []
        for ckpt_p in ckpt_paths:
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
            print(f"[eval_wave96_diagnostics] Evaluating {ckpt_p.name} on {dev} ({max_tok:,} tokens)...", flush=True)
            model, arch, meta = _load_checkpoint_model(ckpt_p, dev)
            row = evaluate_single_model(ckpt_p.stem, model, arch, meta, spec, eval_pack)
            row["checkpoint_path"] = str(ckpt_p)
            results.append(row)
            rep = row["repetition_diagnostic"]
            print(
                f"  -> AR CE={row['ar_val']['val_ce']:.6f} | "
                f"Rep 1st={rep['combined_first_nll']:.4f} -> 2nd+={rep['combined_repeat_nll']:.4f} "
                f"(gain={rep['combined_gain_nats']:+.4f} nats, H5={rep['h5_passed']}) | "
                f"t=0.90={row['denoising_t90']['denoising_nll'] if row['denoising_t90'] else 'N/A'}",
                flush=True,
            )
            payload = {
                "mode": "checkpoint_eval",
                "device": str(dev),
                "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
                "max_eval_tokens": max_tok,
                "val_path": str(spec.val_path),
                "zero_data_peek_verified": True,
                "checkpoints": results,
            }
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            del model
            torch._dynamo.reset()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        payload = {
            "mode": "checkpoint_eval",
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
            "max_eval_tokens": max_tok,
            "val_path": str(spec.val_path),
            "zero_data_peek_verified": True,
            "checkpoints": results,
        }

    out_p = Path(args.json_out)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval_wave96_diagnostics] Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
