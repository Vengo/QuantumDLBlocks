#!/usr/bin/env python3
"""Wave 102 `P8` GPU FP8 Readout Parity/Speedup, `INT8_DELTA == 0.0`, & Spectral Soup Tool (`M5`).

When to Use This Script:
- **`soup` subcommand**: Blends two M3-compatible `.pt` checkpoints (`--ckpt-a`, `--ckpt-b`) via
  `blend_wave102_spectral_soup(..., mode="riemannian_spectral")`, preserving `"cfg"`, `"model_family"`,
  `"arch"`, and merged `"meta"` into `--out-ckpt`, and emits structured JSON metrics.
- **`p8-verify` subcommand**: Verifies `P8` on CUDA (`RTX 5060 Ti`) or CPU:
  1. `Wave102UnboundedFactoredReadout(d_model_ri=2048, proj_dim=512, vocab_size=50257, vocab_pad=65536)`
     BF16 vs `float8_e4m3fn` (`enable_cuda_fp8=True`) loss/logit drift (`<= 0.005` nats).
  2. Readout chunk throughput & speedup (`fp8_tok_s / bf16_tok_s` and pure GEMM speedup).
  3. `INT8_DELTA == 0.0` cross-hardware phase-table reload parity on `Wave102XLAAndLoopedQuantumGPT`
     (or a harvested `.pt` `--checkpoint`).

Provenance: `Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `M5` (Rules 1-9 compliant).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_DEFAULT_CHUNK_TOKENS,
    WAVE102_FACTORED_SUBSPACE_DIM,
    WAVE102_FP8_ALIGN,
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_VALID_VOCAB_SIZE,
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
    _CudaFp8LinearFn,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.optim.wave102_xla_optimizers import blend_wave102_spectral_soup  # noqa: E402
from scripts.eval_wave102_test_time_and_downstream import load_wave101_or_wave102_checkpoint  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with docs/WAVE101_PLUS_TECHNICAL_ROADMAP.md & EXPERIMENT_PLAN_122.md
# ==============================================================================
P8_DEFAULT_D_MODEL_RI: int = 2048
P8_DEFAULT_PROJ_DIM: int = WAVE102_FACTORED_SUBSPACE_DIM
P8_DEFAULT_VOCAB_SIZE: int = WAVE102_VALID_VOCAB_SIZE
P8_DEFAULT_VOCAB_PAD: int = WAVE102_POW2_VOCAB_PAD
P8_DEFAULT_CHUNK_TOKENS: int = WAVE102_DEFAULT_CHUNK_TOKENS
P8_DEFAULT_BATCH_SIZE: int = 4
P8_DEFAULT_SEQ_LEN: int = 1024
P8_TINY_D_MODEL_RI: int = 128
P8_TINY_PROJ_DIM: int = 32
P8_TINY_VOCAB_SIZE: int = 240
P8_TINY_VOCAB_PAD: int = 256
P8_TINY_CHUNK_TOKENS: int = 32
P8_TINY_BATCH_SIZE: int = 2
P8_TINY_SEQ_LEN: int = 32
P8_MAX_DRIFT_NATS: float = 0.005
P8_INT8_NORM_ATOL: float = 1.0e-3
P8_DEFAULT_WARMUP_ITERS: int = 3
P8_DEFAULT_BENCH_ITERS: int = 10
P8_DEFAULT_SEED: int = 1337
P8_INT8_PROBE_DC: int = 64
P8_INT8_PROBE_HEADS: int = 4
P8_INT8_PROBE_SEQ: int = 32
SOUP_DEFAULT_ALPHA: float = 0.5
SOUP_VALID_MODES: tuple[str, ...] = ("riemannian_spectral", "linear")


@dataclass(frozen=True)
class SoupRunConfig:
    """Configuration for spectral checkpoint soup blending (`Rule 2`)."""

    ckpt_a: Path
    ckpt_b: Path
    out_ckpt: Path
    alpha: float = SOUP_DEFAULT_ALPHA
    mode: str = "riemannian_spectral"
    device_req: str = "auto"
    json_out: Path | None = None


@dataclass(frozen=True)
class P8VerifyConfig:
    """Configuration for `P8` FP8 readout parity/throughput & `INT8_DELTA` probe (`Rule 2`)."""

    device_req: str = "auto"
    d_model_ri: int = P8_DEFAULT_D_MODEL_RI
    proj_dim: int = P8_DEFAULT_PROJ_DIM
    vocab_size: int = P8_DEFAULT_VOCAB_SIZE
    vocab_pad: int = P8_DEFAULT_VOCAB_PAD
    chunk_tokens: int = P8_DEFAULT_CHUNK_TOKENS
    batch_size: int = P8_DEFAULT_BATCH_SIZE
    seq_len: int = P8_DEFAULT_SEQ_LEN
    warmup_iters: int = P8_DEFAULT_WARMUP_ITERS
    bench_iters: int = P8_DEFAULT_BENCH_ITERS
    include_backward: bool = True
    checkpoint: Path | None = None
    seed: int = P8_DEFAULT_SEED
    json_out: Path | None = None


def _resolve_device(device_req: str) -> torch.device:
    req = str(device_req).lower().strip()
    if req == "cuda":
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_req!r}; expected auto|cuda|cpu.")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _write_json_atomic(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _extract_state_dict(payload: dict[str, Any], path: Path) -> dict[str, Tensor]:
    sd = payload["model"] if ("model" in payload and payload["model"] is not None) else payload.get("state_dict")
    if sd is None or not isinstance(sd, dict):
        raise KeyError(f"Checkpoint {path} missing 'model'/'state_dict' state dict")
    return sd


def run_spectral_soup(cfg: SoupRunConfig) -> dict[str, Any]:
    """Blend two M3-compatible `.pt` checkpoints via `blend_wave102_spectral_soup`."""
    dev = _resolve_device(cfg.device_req)
    payload_a = torch.load(cfg.ckpt_a, map_location="cpu", weights_only=False)
    payload_b = torch.load(cfg.ckpt_b, map_location="cpu", weights_only=False)
    sd_a = _extract_state_dict(payload_a, cfg.ckpt_a)
    sd_b = _extract_state_dict(payload_b, cfg.ckpt_b)

    t0 = time.perf_counter()
    blended_sd, soup_metrics = blend_wave102_spectral_soup(
        sd_a,
        sd_b,
        alpha=float(cfg.alpha),
        mode=cfg.mode,  # type: ignore[arg-type]
        compute_device=dev,
    )
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    cpu_sd = {k: v.detach().to(device="cpu") for k, v in blended_sd.items()}

    out_meta = dict(payload_a.get("meta", {}))
    out_meta.update(
        {
            "soup_alpha": float(cfg.alpha),
            "soup_mode": str(cfg.mode),
            "soup_sources": [str(cfg.ckpt_a), str(cfg.ckpt_b)],
            "soup_metrics": {k: float(v) for k, v in soup_metrics.items()},
        }
    )
    out_payload: dict[str, Any] = {
        "model": cpu_sd,
        "cfg": payload_a.get("cfg", {}),
        "meta": out_meta,
    }
    if "model_family" in payload_a:
        out_payload["model_family"] = payload_a["model_family"]
    if "arch" in payload_a:
        out_payload["arch"] = payload_a["arch"]

    cfg.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = cfg.out_ckpt.parent / f".{cfg.out_ckpt.name}.tmp"
    torch.save(out_payload, tmp_ckpt)
    tmp_ckpt.replace(cfg.out_ckpt)

    report = {
        "command": "soup",
        "ckpt_a": str(cfg.ckpt_a),
        "ckpt_b": str(cfg.ckpt_b),
        "out_ckpt": str(cfg.out_ckpt),
        "alpha": float(cfg.alpha),
        "mode": str(cfg.mode),
        "num_tensors": len(cpu_sd),
        "model_family": out_payload.get("model_family"),
        "arch": out_payload.get("arch"),
        "wall_s": round(wall_s, 4),
        "soup_metrics": {k: float(v) for k, v in soup_metrics.items()},
    }
    _write_json_atomic(cfg.json_out, report)
    return report


def _cast_readout_for_device_(ro: Wave102UnboundedFactoredReadout, device: torch.device) -> None:
    if device.type != "cuda":
        return
    with torch.no_grad():
        if ro.u_out is not None:
            ro.u_out.data = ro.u_out.data.to(torch.bfloat16)
        ro.w_sub.data = ro.w_sub.data.to(torch.bfloat16)
        ro.vac_proj.to(dtype=torch.bfloat16)
        ro.lo_proj.to(dtype=torch.bfloat16)


def _zero_readout_grads_(ro: Wave102UnboundedFactoredReadout, h_ri: Tensor) -> None:
    for p in ro.parameters():
        p.grad = None
    if h_ri.grad is not None:
        h_ri.grad = None


def _benchmark_readout_loss(
    ro: Wave102UnboundedFactoredReadout,
    h_ri: Tensor,
    tgt: Tensor,
    cfg: P8VerifyConfig,
    device: torch.device,
) -> tuple[float, float]:
    n_tokens = int(tgt.numel())
    h_in = h_ri.detach().clone().requires_grad_(cfg.include_backward)
    for _ in range(max(1, cfg.warmup_iters)):
        if cfg.include_backward:
            _zero_readout_grads_(ro, h_in)
            loss = ro.forward_loss(h_in, tgt, eval_mode=False, checkpoint_chunks=False)
            loss.backward()
        else:
            with torch.no_grad():
                _ = ro.forward_loss(h_in, tgt, eval_mode=True, checkpoint_chunks=False)
    _sync_device(device)

    t0 = time.perf_counter()
    for _ in range(max(1, cfg.bench_iters)):
        if cfg.include_backward:
            _zero_readout_grads_(ro, h_in)
            loss = ro.forward_loss(h_in, tgt, eval_mode=False, checkpoint_chunks=False)
            loss.backward()
        else:
            with torch.no_grad():
                _ = ro.forward_loss(h_in, tgt, eval_mode=True, checkpoint_chunks=False)
    _sync_device(device)
    dt = max(1.0e-6, time.perf_counter() - t0)
    return float(cfg.bench_iters * n_tokens) / dt, dt


def _benchmark_chunk_gemm(
    zc: Tensor,
    w_eff: Tensor,
    use_fp8: bool,
    cfg: P8VerifyConfig,
    device: torch.device,
) -> tuple[float, Tensor]:
    can_fp8 = bool(
        use_fp8
        and device.type == "cuda"
        and zc.dtype == torch.bfloat16
        and (zc.size(0) % WAVE102_FP8_ALIGN == 0)
        and (zc.size(1) % WAVE102_FP8_ALIGN == 0)
        and (w_eff.size(0) % WAVE102_FP8_ALIGN == 0)
    )
    with torch.no_grad():
        for _ in range(max(1, cfg.warmup_iters)):
            _ = _CudaFp8LinearFn.apply(zc, w_eff) if can_fp8 else torch.nn.functional.linear(zc, w_eff)
        _sync_device(device)
        t0 = time.perf_counter()
        out = zc
        for _ in range(max(1, cfg.bench_iters)):
            out = _CudaFp8LinearFn.apply(zc, w_eff) if can_fp8 else torch.nn.functional.linear(zc, w_eff)
        _sync_device(device)
    dt = max(1.0e-6, time.perf_counter() - t0)
    return float(cfg.bench_iters * zc.size(0)) / dt, out.float()


def _verify_int8_reload_delta(cfg: P8VerifyConfig, device: torch.device) -> dict[str, Any]:
    if cfg.checkpoint is not None:
        model, arch, _ = load_wave101_or_wave102_checkpoint(cfg.checkpoint, device, no_triton=True)
        v_eff = min(int(cfg.vocab_size), int(getattr(model, "valid_vocab_size", cfg.vocab_size)))
    else:
        arch = "wave102_looped_synthetic_probe"
        v_eff = min(int(cfg.vocab_size), P8_TINY_VOCAB_SIZE)
        v_pad = max(v_eff + 1, P8_TINY_VOCAB_PAD)
        m_cfg = Wave102ModelConfig(
            d_c=P8_INT8_PROBE_DC,
            n_heads=P8_INT8_PROBE_HEADS,
            topology_mode="looped_k3",
            mlp_mode="dense_4x",
            attn_cfg=TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=FactoredReadoutConfig(
                d_model_ri=2 * P8_INT8_PROBE_DC,
                proj_dim=min(32, P8_INT8_PROBE_DC),
                vocab_size=v_eff,
                vocab_pad=v_pad,
                chunk_tokens=16,
                enable_cuda_fp8=(device.type == "cuda"),
                enable_int8_ste=True,
            ),
            ve_num_phases=16,
            max_seq_len=max(32, P8_INT8_PROBE_SEQ),
            bfloat16_weights=(device.type == "cuda"),
        )
        model = Wave102XLAAndLoopedQuantumGPT(m_cfg).to(device)

    model.eval()
    sample_x = torch.randint(0, max(2, v_eff - 1), (2, min(P8_INT8_PROBE_SEQ, int(cfg.seq_len))), device=device)
    with torch.no_grad():
        feat_fn = getattr(model, "extract_readout_features", None) or getattr(model, "forward_features")
        before = feat_fn(sample_x)
        if hasattr(model, "export_int8_phases"):
            exported = model.export_int8_phases()
            cpu_exported = {
                k: ({sk: sv.cpu() for sk, sv in v.items()} if isinstance(v, dict) else v.cpu())
                for k, v in exported.items()
            }
            model.load_int8_phases_(cpu_exported)
        else:
            exported_i8 = model.export_int8()  # type: ignore[operator]
            model.load_int8_(exported_i8)  # type: ignore[operator]
        after = feat_fn(sample_x)
        delta = float((before.float() - after.float()).abs().max().item())
    return {
        "arch": arch,
        "checkpoint": str(cfg.checkpoint) if cfg.checkpoint is not None else None,
        "int8_delta": delta,
        "int8_delta_exact_zero": bool(delta == 0.0),
    }


def run_p8_verify(cfg: P8VerifyConfig) -> dict[str, Any]:
    """Verify `P8` FP8 vs BF16 readout parity, chunk throughput speedup, INT8 STE, & `INT8_DELTA == 0.0`."""
    torch.manual_seed(cfg.seed)
    device = _resolve_device(cfg.device_req)
    work_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    ro_cfg_bf = FactoredReadoutConfig(
        d_model_ri=cfg.d_model_ri,
        proj_dim=cfg.proj_dim,
        vocab_size=cfg.vocab_size,
        vocab_pad=cfg.vocab_pad,
        chunk_tokens=cfg.chunk_tokens,
        enable_cuda_fp8=False,
        enable_int8_ste=False,
    )
    ro_cfg_fp8 = FactoredReadoutConfig(
        d_model_ri=cfg.d_model_ri,
        proj_dim=cfg.proj_dim,
        vocab_size=cfg.vocab_size,
        vocab_pad=cfg.vocab_pad,
        chunk_tokens=cfg.chunk_tokens,
        enable_cuda_fp8=True,
        enable_int8_ste=False,
    )
    ro_cfg_int8 = FactoredReadoutConfig(
        d_model_ri=cfg.d_model_ri,
        proj_dim=cfg.proj_dim,
        vocab_size=cfg.vocab_size,
        vocab_pad=cfg.vocab_pad,
        chunk_tokens=cfg.chunk_tokens,
        enable_cuda_fp8=True,
        enable_int8_ste=True,
    )

    ro_bf = Wave102UnboundedFactoredReadout(ro_cfg_bf).to(device)
    _cast_readout_for_device_(ro_bf, device)
    ro_fp8 = Wave102UnboundedFactoredReadout(ro_cfg_fp8).to(device)
    _cast_readout_for_device_(ro_fp8, device)
    ro_fp8.load_state_dict(ro_bf.state_dict(), strict=True)

    ro_int8 = Wave102UnboundedFactoredReadout(ro_cfg_int8).to(device)
    _cast_readout_for_device_(ro_int8, device)
    ro_int8.load_state_dict(ro_bf.state_dict(), strict=True)

    h_raw = torch.randn((cfg.batch_size, cfg.seq_len, cfg.d_model_ri), device=device, dtype=torch.float32)
    h_ri = (h_raw * torch.rsqrt(h_raw.square().mean(dim=-1, keepdim=True) + 1.0e-6)).to(work_dt)
    tgt = torch.randint(0, cfg.vocab_size - 1, (cfg.batch_size, cfg.seq_len), device=device, dtype=torch.long)

    with torch.no_grad():
        loss_bf16 = float(ro_bf.forward_loss(h_ri, tgt, eval_mode=True, checkpoint_chunks=False).item())
        loss_fp8 = float(ro_fp8.forward_loss(h_ri, tgt, eval_mode=True, checkpoint_chunks=False).item())
        loss_int8 = float(ro_int8.forward_loss(h_ri, tgt, eval_mode=True, checkpoint_chunks=False).item())
        w_int8_eff = ro_int8.normalized_vocab_weights(work_dt=torch.float32)[: cfg.vocab_size]
        int8_norm_err = float((w_int8_eff.square().sum(dim=-1).sqrt() - 1.0).abs().max().item())

        z_probe = h_ri.reshape(-1, cfg.d_model_ri)[: min(cfg.chunk_tokens, cfg.batch_size * cfg.seq_len)]
        if ro_bf.u_out is not None:
            z_probe = torch.nn.functional.linear(z_probe, ro_bf.u_out.t())
        w_eff = ro_bf.normalized_vocab_weights(work_dt=work_dt)

    gemm_bf16_tok_s, r_bf = _benchmark_chunk_gemm(z_probe, w_eff, False, cfg, device)
    gemm_fp8_tok_s, r_fp8 = _benchmark_chunk_gemm(z_probe, w_eff, True, cfg, device)
    gemm_max_abs = float((r_bf - r_fp8).abs().max().item())
    gemm_mean_abs = float((r_bf - r_fp8).abs().mean().item())

    bf16_tok_s, bf16_dt = _benchmark_readout_loss(ro_bf, h_ri, tgt, cfg, device)
    fp8_tok_s, fp8_dt = _benchmark_readout_loss(ro_fp8, h_ri, tgt, cfg, device)

    loss_drift = abs(loss_fp8 - loss_bf16)
    int8_ste_drift = abs(loss_int8 - loss_bf16)
    cuda_fp8_active = bool(
        device.type == "cuda"
        and work_dt == torch.bfloat16
        and (z_probe.size(0) % WAVE102_FP8_ALIGN == 0)
        and (z_probe.size(1) % WAVE102_FP8_ALIGN == 0)
        and (cfg.vocab_pad % WAVE102_FP8_ALIGN == 0)
    )
    int8_probe = _verify_int8_reload_delta(cfg, device)

    report = {
        "command": "p8-verify",
        "device": str(device),
        "work_dtype": str(work_dt),
        "cuda_fp8_active": cuda_fp8_active,
        "include_backward": cfg.include_backward,
        "dims": {
            "d_model_ri": cfg.d_model_ri,
            "proj_dim": cfg.proj_dim,
            "vocab_size": cfg.vocab_size,
            "vocab_pad": cfg.vocab_pad,
            "chunk_tokens": cfg.chunk_tokens,
            "batch_size": cfg.batch_size,
            "seq_len": cfg.seq_len,
        },
        "loss_bf16": round(loss_bf16, 6),
        "loss_fp8": round(loss_fp8, 6),
        "loss_drift_nats": round(loss_drift, 6),
        "drift_within_0p005": bool(loss_drift <= P8_MAX_DRIFT_NATS),
        "loss_int8_ste": round(loss_int8, 6),
        "int8_ste_drift_nats": round(int8_ste_drift, 6),
        "int8_ste_row_norm_err": round(int8_norm_err, 6),
        "int8_ste_norm_ok": bool(int8_norm_err < P8_INT8_NORM_ATOL),
        "gemm_rval_max_abs_diff": round(gemm_max_abs, 6),
        "gemm_rval_mean_abs_diff": round(gemm_mean_abs, 6),
        "bf16_tok_s": round(bf16_tok_s, 1),
        "fp8_tok_s": round(fp8_tok_s, 1),
        "speedup": round(fp8_tok_s / max(1.0e-6, bf16_tok_s), 4),
        "bf16_wall_s": round(bf16_dt, 4),
        "fp8_wall_s": round(fp8_dt, 4),
        "gemm_bf16_tok_s": round(gemm_bf16_tok_s, 1),
        "gemm_fp8_tok_s": round(gemm_fp8_tok_s, 1),
        "gemm_speedup": round(gemm_fp8_tok_s / max(1.0e-6, gemm_bf16_tok_s), 4),
        **int8_probe,
    }
    _write_json_atomic(cfg.json_out, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser with `soup` and `p8-verify` subcommands."""
    p = argparse.ArgumentParser(description="Wave 102 P8 FP8 Parity/Throughput & Spectral Soup CLI")
    sub = p.add_subparsers(dest="subcommand", required=True)

    sp_soup = sub.add_parser("soup", help="Blend two M3 checkpoints via wave83 Riemannian spectral soup")
    sp_soup.add_argument("--ckpt-a", type=Path, required=True)
    sp_soup.add_argument("--ckpt-b", type=Path, required=True)
    sp_soup.add_argument("--out-ckpt", type=Path, required=True)
    sp_soup.add_argument("--alpha", type=float, default=SOUP_DEFAULT_ALPHA)
    sp_soup.add_argument("--mode", type=str, default="riemannian_spectral", choices=SOUP_VALID_MODES)
    sp_soup.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    sp_soup.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)

    sp_p8 = sub.add_parser("p8-verify", help="Benchmark P8 FP8 vs BF16 drift, speedup, and INT8_DELTA == 0.0")
    sp_p8.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    sp_p8.add_argument("--d-model-ri", type=int, default=P8_DEFAULT_D_MODEL_RI)
    sp_p8.add_argument("--proj-dim", type=int, default=P8_DEFAULT_PROJ_DIM)
    sp_p8.add_argument("--vocab-size", type=int, default=P8_DEFAULT_VOCAB_SIZE)
    sp_p8.add_argument("--vocab-pad", type=int, default=P8_DEFAULT_VOCAB_PAD)
    sp_p8.add_argument("--chunk-tokens", type=int, default=P8_DEFAULT_CHUNK_TOKENS)
    sp_p8.add_argument("--batch-size", type=int, default=P8_DEFAULT_BATCH_SIZE)
    sp_p8.add_argument("--seq-len", type=int, default=P8_DEFAULT_SEQ_LEN)
    sp_p8.add_argument("--warmup-iters", type=int, default=P8_DEFAULT_WARMUP_ITERS)
    sp_p8.add_argument("--bench-iters", type=int, default=P8_DEFAULT_BENCH_ITERS)
    sp_p8.add_argument("--include-backward", action=argparse.BooleanOptionalAction, default=True)
    sp_p8.add_argument("--checkpoint", type=Path, default=None)
    sp_p8.add_argument("--tiny", action="store_true")
    sp_p8.add_argument("--seed", type=int, default=P8_DEFAULT_SEED)
    sp_p8.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.subcommand == "soup":
        rep = run_spectral_soup(
            SoupRunConfig(
                ckpt_a=args.ckpt_a,
                ckpt_b=args.ckpt_b,
                out_ckpt=args.out_ckpt,
                alpha=float(args.alpha),
                mode=str(args.mode),
                device_req=str(args.device),
                json_out=args.json_out,
            )
        )
        print(json.dumps(rep, indent=2))
        return 0

    d_ri = P8_TINY_D_MODEL_RI if args.tiny else int(args.d_model_ri)
    p_dim = P8_TINY_PROJ_DIM if args.tiny else int(args.proj_dim)
    v_sz = P8_TINY_VOCAB_SIZE if args.tiny else int(args.vocab_size)
    v_pad = P8_TINY_VOCAB_PAD if args.tiny else int(args.vocab_pad)
    c_tok = P8_TINY_CHUNK_TOKENS if args.tiny else int(args.chunk_tokens)
    b_sz = P8_TINY_BATCH_SIZE if args.tiny else int(args.batch_size)
    s_len = P8_TINY_SEQ_LEN if args.tiny else int(args.seq_len)
    rep = run_p8_verify(
        P8VerifyConfig(
            device_req=str(args.device),
            d_model_ri=d_ri,
            proj_dim=p_dim,
            vocab_size=v_sz,
            vocab_pad=v_pad,
            chunk_tokens=c_tok,
            batch_size=b_sz,
            seq_len=s_len,
            warmup_iters=int(args.warmup_iters),
            bench_iters=int(args.bench_iters),
            include_backward=bool(args.include_backward),
            checkpoint=args.checkpoint,
            seed=int(args.seed),
            json_out=args.json_out,
        )
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
