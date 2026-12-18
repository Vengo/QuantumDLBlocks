#!/usr/bin/env python3
"""T4 (`sm_75`, `15 GiB`) FP16/FP32-Safe Research Lab for Option 2.6 Micro-Ablations & Novel Ideas.

When to Use This Script:
- Run on an NVIDIA T4 (`sm_75`, Turing: `65 TFLOP/s` FP16 Tensor Cores, zero native BF16 Tensor Cores)
  without disturbing live Ampere (`sm_86`) 3090 runs. Automatically disables BF16 Triton kernels and
  uses `fp16` AMP + `GradScaler` (FineWeb tasks) or `fp32` (synthetic tasks).
- Supported `--task` modes:
  1. `mqar`: `T = 2048` Zoology Noisy-MQAR (`Option 2.6 r=2` vs. Softmax control, `--use-conv` toggle).
  2. `state_tracking`: Exact non-abelian `S_5` (`|S_5|=120`) permutation composition (`Option 2.6 r=2`
     vs. `r=1` vs. Softmax control; tests in-dist `T=64` & OOD `T=128`).
  3. `conv4_ablation`: FineWeb `4L x 256` (`use_conv=True` vs. `False`).
  4. `attn_ratio`: FineWeb `8L x 256` (`3:1` vs. `7:1` `GDN-2 : Traceless Attn`).
  5. `next16_presence`: FineWeb `6L x 256` — pure-quantum Beam-1 Next-`N=16` bag presence aux loss
     (no MTP) vs. pure `t+1` baseline.
  6. `deep_loop_sup`: FineWeb `4L`-unique (`Prelude + Middle(2L)x3 + Postlude`) — per-loop readout
     supervision (logging `Loop 1 / Loop 2 / Loop 3` anytime CE) vs. final-loop-only control.
  7. `quantum_tst`: Nous Research Token Superposition Training (`s=2`, first `35%` -> `s=1` AR recovery)
     comparing `s=1` AR baseline vs. Classical averaged TST vs. **Native Quantum Rank-2 TST**.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.t4_sm75_lab_tasks import (  # noqa: E402
    S5StateTrackingGenerator,
    SoftmaxControlLM,
    T4ModelSpec,
    T4_NEXT_N_DEFAULT,
    build_option26_t4_model,
    compute_next_n_presence_aux_loss,
    forward_deep_loop_supervised,
    forward_tst_s2_loss,
    generate_mqar_batch,
    retract_model_unitaries_fp32,
)
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayGPT,
    Option26OptimizerConfig,
    build_option26_optimizer,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
T4_VALID_TASKS: tuple[str, ...] = (
    "mqar",
    "state_tracking",
    "conv4_ablation",
    "attn_ratio",
    "next16_presence",
    "deep_loop_sup",
    "quantum_tst",
)
T4_FINEWEB_URL_BASE: str = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main"
T4_FINEWEB_HEADER_BYTES: int = 256 * 4
T4_FINEWEB_VOCAB: int = 50_257
T4_DEFAULT_LR: float = 1.5e-3
T4_GRAD_CLIP: float = 1.0


@dataclass(frozen=True)
class T4LabConfig:
    """Bundled configuration for T4 (`sm_75`) micro-lab runs (`<= 8` fn args)."""

    task: str
    steps: int
    batch_size: int
    seq_len: int
    d_model: int
    num_heads: int
    use_fp16: bool
    use_bf16: bool = False
    seed: int = 1337
    data_dir: Path = REPO_ROOT / ".cache" / "fineweb_100M"
    aux_weight: float = 0.20
    tst_phase1_frac: float = 0.35
    smoke: bool = False
    json_out: Path | None = None


def ensure_fineweb_shard1(data_dir: Path, download: bool) -> tuple[Path | None, Path | None]:
    """Return `(train_bin, val_bin)` in `data_dir`, optionally downloading FineWeb shard 0 & 1."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tr = data_dir / "fineweb_train_000001.bin"
    va = data_dir / "fineweb_val_000000.bin"
    if download:
        for fn in ("fineweb_val_000000.bin", "fineweb_train_000001.bin"):
            dst = data_dir / fn
            if not dst.exists():
                url = f"{T4_FINEWEB_URL_BASE}/{fn}"
                print(f"[T4 Lab] Downloading {url} -> {dst}", flush=True)
                urllib.request.urlretrieve(url, dst.with_suffix(".tmp"))
                dst.with_suffix(".tmp").rename(dst)
    return (tr if tr.exists() else None), (va if va.exists() else None)


class SimpleMemmapTokenLoader:
    """Zero-dependency uint16 FineWeb memmap loader with synthetic fallback for `--smoke`."""

    def __init__(self, bin_path: Path | None, vocab_size: int = T4_FINEWEB_VOCAB, seed: int = 1337) -> None:
        self.vocab_size = int(vocab_size)
        self.rng = np.random.default_rng(int(seed))
        self.mm: np.ndarray | None = None
        if bin_path is not None and bin_path.exists():
            hdr = np.memmap(bin_path, dtype=np.int32, mode="r", shape=(256,))
            n_tok = int(hdr[2])
            self.mm = np.memmap(bin_path, dtype=np.uint16, mode="r", offset=T4_FINEWEB_HEADER_BYTES, shape=(n_tok,))

    def sample_batch(self, batch_size: int, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.mm is None:
            raw = self.rng.integers(0, self.vocab_size, size=(batch_size, seq_len + 1), dtype=np.int64)
        else:
            hi = max(1, len(self.mm) - seq_len - 2)
            starts = self.rng.integers(0, hi, size=(batch_size,))
            raw = np.stack([np.asarray(self.mm[s : s + seq_len + 1], dtype=np.int64) for s in starts], axis=0)
        t = torch.from_numpy(raw).to(device=device, dtype=torch.long)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def _lr_mult_linear_50(step: int, total: int) -> float:
    wu = max(1, int(round(0.05 * total)))
    if step <= wu:
        return 0.1 + 0.9 * (float(step) / float(wu))
    frac = float(step) / float(max(1, total))
    if frac <= 0.50:
        return 1.0
    return max(0.05, 1.0 - (frac - 0.50) / 0.50)


def _step_adamw_scaled(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss: Tensor,
    lr_mult: float,
    base_lr: float,
) -> float:
    for pg in opt.param_groups:
        pg["lr"] = base_lr * float(lr_mult)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), T4_GRAD_CLIP)
    scaler.step(opt)
    scaler.update()
    if isinstance(model, Option26HighwayGPT):
        retract_model_unitaries_fp32(model)
    return float(loss.detach().item())


def _resolve_amp_mode(cfg: T4LabConfig, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return `(use_amp, amp_dtype, use_grad_scaler)` for `bf16` (sm_80+), `fp16` (T4), or `fp32`."""
    if device.type != "cuda":
        return False, torch.float32, False
    if cfg.use_bf16:
        return True, torch.bfloat16, False
    if cfg.use_fp16:
        return True, torch.float16, True
    return False, torch.float32, False


@torch.no_grad()
def _eval_fineweb_ar(
    model: Option26HighwayGPT,
    val_loader: SimpleMemmapTokenLoader,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    amp_cfg: tuple[bool, torch.dtype],
    n_batches: int = 8,
) -> float:
    use_amp, amp_dt = amp_cfg
    model.eval()
    model.prepare_eval_cache()
    tot = 0.0
    for _ in range(max(1, n_batches)):
        xb, yb = val_loader.sample_batch(batch_size, seq_len, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            loss, _ = model.forward_loss(xb, yb)
        tot += float(loss.item())
    model.invalidate_eval_cache()
    model.train()
    return tot / float(max(1, n_batches))


@torch.no_grad()
def _eval_synthetic_batches(
    model: nn.Module,
    sample_fn: Any,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    amp_cfg: tuple[bool, torch.dtype],
    device: torch.device,
) -> tuple[float, float]:
    use_amp, amp_dt = amp_cfg
    model.eval()
    eval_loss, eval_hits, eval_cnt = 0.0, 0, 0
    for _ in range(max(1, n_batches)):
        xb, yb = sample_fn(batch_size, seq_len)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            if isinstance(model, Option26HighwayGPT):
                model.prepare_eval_cache()
                nll_s, h_s, c_s = model.evaluate_chunked_nll_and_top1(xb, yb)
                eval_loss += nll_s
                eval_hits += int(h_s)
                eval_cnt += int(c_s)
            else:
                l_v, aux = model.forward_loss(xb, yb)
                valid = int((yb != -100).sum().item())
                eval_loss += float(l_v.item()) * valid
                eval_hits += int(round(float(aux["top1"].item()) * valid))
                eval_cnt += valid
    if isinstance(model, Option26HighwayGPT):
        model.invalidate_eval_cache()
    return round(eval_loss / float(max(1, eval_cnt)), 4), round(100.0 * float(eval_hits) / float(max(1, eval_cnt)), 2)


def _train_synthetic_arm(
    arm_name: str,
    model: nn.Module,
    sample_fn: Any,
    cfg: T4LabConfig,
    device: torch.device,
    ood_seq_len: int = 0,
) -> dict[str, Any]:
    use_amp, amp_dt, _ = _resolve_amp_mode(cfg, device)
    is_op26 = isinstance(model, Option26HighwayGPT)
    opt: Any = (
        build_option26_optimizer(model, Option26OptimizerConfig())
        if is_op26
        else torch.optim.AdamW(model.parameters(), lr=T4_DEFAULT_LR, betas=(0.9, 0.95), weight_decay=0.01)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(1, cfg.steps + 1):
        xb, yb = sample_fn(cfg.batch_size, cfg.seq_len)
        model.train()
        if is_op26:
            model.invalidate_eval_cache()
        lr_m = _lr_mult_linear_50(step, cfg.steps)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            loss, _ = model.forward_loss(xb, yb)
        if is_op26:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T4_GRAD_CLIP)
            opt.step(lr_mult=lr_m)
            last_loss = float(loss.detach().item())
        else:
            last_loss = _step_adamw_scaled(model, opt, scaler, loss, lr_m, T4_DEFAULT_LR)
        if step == 1 or step % max(1, cfg.steps // 5) == 0:
            print(f"[{cfg.task}][{arm_name}] step={step}/{cfg.steps} loss={last_loss:.4f}", flush=True)
    n_ev = 2 if cfg.smoke else 8
    ev_ce, ev_top1 = _eval_synthetic_batches(model, sample_fn, cfg.batch_size, cfg.seq_len, n_ev, (use_amp, amp_dt), device)
    out: dict[str, Any] = {
        "arm": arm_name,
        "seq_len": int(cfg.seq_len),
        "eval_ce": ev_ce,
        "eval_top1_pct": ev_top1,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if ood_seq_len > 0:
        ood_ce, ood_top1 = _eval_synthetic_batches(model, sample_fn, cfg.batch_size, ood_seq_len, n_ev, (use_amp, amp_dt), device)
        out["ood_seq_len"] = int(ood_seq_len)
        out["eval_ood_ce"] = ood_ce
        out["eval_ood_top1_pct"] = ood_top1
    return out


def run_task_mqar(cfg: T4LabConfig, device: torch.device) -> dict[str, Any]:
    """Task 1: Zoology Noisy-MQAR (`Option 2.6 r=2` conv vs no-conv vs Softmax control)."""
    vocab_sz = 128 if cfg.smoke else 512
    n_kv = 4 if cfg.smoke else 16
    w_dt = torch.bfloat16 if (cfg.use_bf16 and device.type == "cuda") else torch.float32
    s_fn = lambda b, t: generate_mqar_batch(b, t, vocab_size=vocab_sz, num_kv_pairs=n_kv, device=device)
    arms = [
        ("softmax_ctrl", SoftmaxControlLM(vocab_sz, 2, cfg.d_model, cfg.num_heads, cfg.seq_len).to(device)),
        ("op26_r2_conv4", build_option26_t4_model(T4ModelSpec(vocab_sz, 2, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, True), w_dt).to(device)),
        ("op26_r2_noconv", build_option26_t4_model(T4ModelSpec(vocab_sz, 2, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, False), w_dt).to(device)),
    ]
    return {"task": "mqar", "results": [_train_synthetic_arm(n, m, s_fn, cfg, device) for n, m in arms]}


def run_task_state_tracking(cfg: T4LabConfig, device: torch.device) -> dict[str, Any]:
    """Task 2: Non-abelian `S_5` (`|S_5|=120`) permutation composition (`r=2` vs `r=1` vs Softmax, in-dist + OOD `2*T`)."""
    gen = S5StateTrackingGenerator()
    w_dt = torch.bfloat16 if (cfg.use_bf16 and device.type == "cuda") else torch.float32
    ood_t = 2 * int(cfg.seq_len)
    s_fn = lambda b, t: gen.sample_batch(b, t, device=device)
    arms = [
        ("softmax_ctrl", SoftmaxControlLM(gen.vocab_size, 2, cfg.d_model, cfg.num_heads, ood_t).to(device)),
        ("op26_r1", build_option26_t4_model(T4ModelSpec(gen.vocab_size, 2, cfg.d_model, cfg.num_heads, 1, ood_t, True), w_dt).to(device)),
        ("op26_r2_unitary", build_option26_t4_model(T4ModelSpec(gen.vocab_size, 2, cfg.d_model, cfg.num_heads, 2, ood_t, True), w_dt).to(device)),
    ]
    return {"task": "state_tracking", "group": "S_5 (order 120)", "results": [_train_synthetic_arm(n, m, s_fn, cfg, device, ood_seq_len=ood_t) for n, m in arms]}


def _run_fineweb_arm(
    arm_name: str,
    model: Option26HighwayGPT,
    tr_bin: Path | None,
    va_bin: Path | None,
    cfg: T4LabConfig,
    device: torch.device,
    step_loss_fn: Any,
) -> dict[str, Any]:
    use_amp, amp_dt, use_scaler = _resolve_amp_mode(cfg, device)
    vocab_sz = 512 if cfg.smoke else T4_FINEWEB_VOCAB
    # Re-seed train & val loaders identically per arm so Arm 1 vs Arm 2 share exact batches (zero slice bias).
    tr_loader = SimpleMemmapTokenLoader(None if cfg.smoke else tr_bin, vocab_size=vocab_sz, seed=cfg.seed)
    va_loader = SimpleMemmapTokenLoader(None if cfg.smoke else va_bin, vocab_size=vocab_sz, seed=cfg.seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=T4_DEFAULT_LR, betas=(0.8, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=256.0)
    t0 = time.perf_counter()
    extra_last: dict[str, Any] = {}
    for step in range(1, cfg.steps + 1):
        model.train()
        model.invalidate_eval_cache()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            loss, extra_last = step_loss_fn(model, tr_loader, step)
        lv = _step_adamw_scaled(model, opt, scaler, loss, _lr_mult_linear_50(step, cfg.steps), T4_DEFAULT_LR)
        if step == 1 or step % max(1, cfg.steps // 5) == 0:
            print(f"[{cfg.task}][{arm_name}] step={step}/{cfg.steps} loss={lv:.4f} extra={extra_last}", flush=True)
    wall_s = time.perf_counter() - t0
    val_ce = _eval_fineweb_ar(model, va_loader, cfg.batch_size, cfg.seq_len, device, (use_amp, amp_dt), n_batches=2 if cfg.smoke else 32)
    return {"arm": arm_name, "val_ce": round(val_ce, 4), "wall_s": round(wall_s, 2), "last_extra": extra_last}


def run_fineweb_task(cfg: T4LabConfig, device: torch.device, tr_bin: Path | None, va_bin: Path | None) -> dict[str, Any]:
    """Run FineWeb tasks 3-7 (`conv4_ablation`, `attn_ratio`, `next16_presence`, `deep_loop_sup`, `quantum_tst`)."""
    vocab_sz = 512 if cfg.smoke else T4_FINEWEB_VOCAB
    use_amp, amp_dt, _ = _resolve_amp_mode(cfg, device)
    w_dt = amp_dt if use_amp else torch.float32
    results: list[dict[str, Any]] = []

    def _std_ar_fn(m: Option26HighwayGPT, ld: SimpleMemmapTokenLoader, _s: int) -> tuple[Tensor, dict[str, Any]]:
        xb, yb = ld.sample_batch(cfg.batch_size, cfg.seq_len, device)
        l_v, _ = m.forward_loss(xb, yb)
        return l_v, {}

    if cfg.task == "conv4_ablation":
        for flag in (True, False):
            m = build_option26_t4_model(T4ModelSpec(vocab_sz, 4, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, flag), w_dt).to(device)
            results.append(_run_fineweb_arm(f"conv4_{flag}", m, tr_bin, va_bin, cfg, device, _std_ar_fn))
    elif cfg.task == "attn_ratio":
        n_l = 4 if cfg.smoke else 8
        for ratio in ("3:1", "7:1"):
            m = build_option26_t4_model(T4ModelSpec(vocab_sz, n_l, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, True, ratio), w_dt).to(device)
            results.append(_run_fineweb_arm(f"ratio_{ratio}", m, tr_bin, va_bin, cfg, device, _std_ar_fn))
    elif cfg.task == "next16_presence":
        n_l = 4 if cfg.smoke else 6
        h_n = 4 if cfg.smoke else T4_NEXT_N_DEFAULT
        for use_aux in (False, True):
            m = build_option26_t4_model(T4ModelSpec(vocab_sz, n_l, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, True), w_dt).to(device)

            def _aux_fn(mod: Option26HighwayGPT, ld: SimpleMemmapTokenLoader, _s: int, _en: bool = use_aux) -> tuple[Tensor, dict[str, Any]]:
                xb, yb = ld.sample_batch(cfg.batch_size, cfg.seq_len, device)
                x_beam = mod.forward_backbone(xb)
                l_ar, _ = mod.readout.forward_loss(x_beam, yb, mod.embed)
                if not _en:
                    return l_ar, {}
                l_aux = compute_next_n_presence_aux_loss(mod, x_beam, yb, horizon_n=h_n, slice_tokens=128)
                return l_ar + float(cfg.aux_weight) * l_aux, {"ar": round(float(l_ar.item()), 4), "aux16": round(float(l_aux.item()), 4)}

            results.append(_run_fineweb_arm(f"next{h_n}_aux_{use_aux}", m, tr_bin, va_bin, cfg, device, _aux_fn))
    elif cfg.task == "deep_loop_sup":
        for deep_sup in (False, True):
            m = build_option26_t4_model(T4ModelSpec(vocab_sz, 4, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, True), w_dt).to(device)

            def _loop_fn(mod: Option26HighwayGPT, ld: SimpleMemmapTokenLoader, _s: int, _ds: bool = deep_sup) -> tuple[Tensor, dict[str, Any]]:
                xb, yb = ld.sample_batch(cfg.batch_size, cfg.seq_len, device)
                return forward_deep_loop_supervised(mod, xb, yb, num_loops=3, deep_supervision=_ds)

            res = _run_fineweb_arm(f"deep_sup_{deep_sup}", m, tr_bin, va_bin, cfg, device, _loop_fn)
            # Anytime evaluation across Loop 1, Loop 2, Loop 3 on identical fixed validation draw
            va_any = SimpleMemmapTokenLoader(None if cfg.smoke else va_bin, vocab_size=vocab_sz, seed=cfg.seed + 1)
            m.eval()
            with torch.no_grad():
                xb, yb = va_any.sample_batch(cfg.batch_size, cfg.seq_len, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                    _, lp_info = forward_deep_loop_supervised(m, xb, yb, num_loops=3, deep_supervision=True)
            res["anytime_val_ce"] = lp_info
            results.append(res)
    elif cfg.task == "quantum_tst":
        n_l = 4 if cfg.smoke else 6
        p1_steps = max(1, int(round(float(cfg.tst_phase1_frac) * float(cfg.steps))))
        for mode in ("ar_s1_baseline", "classical_avg_tst", "quantum_rank2_tst"):
            m = build_option26_t4_model(T4ModelSpec(vocab_sz, n_l, cfg.d_model, cfg.num_heads, 2, cfg.seq_len, True), w_dt).to(device)

            def _tst_fn(mod: Option26HighwayGPT, ld: SimpleMemmapTokenLoader, step_i: int, _md: str = mode) -> tuple[Tensor, dict[str, Any]]:
                if _md != "ar_s1_baseline" and step_i <= p1_steps:
                    # 2x tokens per forward pass at exact same trunk sequence length T!
                    xb2, yb2 = ld.sample_batch(cfg.batch_size, 2 * cfg.seq_len, device)
                    t_m = "quantum_rank2" if _md == "quantum_rank2_tst" else "classical_avg"
                    return forward_tst_s2_loss(mod, xb2, yb2, tst_mode=t_m), {"phase": "tst_s2"}
                xb, yb = ld.sample_batch(cfg.batch_size, cfg.seq_len, device)
                l_ar, _ = mod.forward_loss(xb, yb)
                return l_ar, {"phase": "ar_s1"}

            results.append(_run_fineweb_arm(mode, m, tr_bin, va_bin, cfg, device, _tst_fn))
    return {"task": cfg.task, "results": results}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T4 (sm_75, 15 GiB) FP16/FP32-Safe Option 2.6 Research Lab")
    p.add_argument("--task", choices=list(T4_VALID_TASKS) + ["all_smoke"], required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--fp16", action="store_true", help="Enable Turing FP16 AMP + GradScaler on CUDA")
    p.add_argument("--bf16", action="store_true", help="Enable native BF16 AMP + fused Triton kernels on sm_80+ GPUs")
    p.add_argument("--download-shard1", action="store_true", help="Auto-download FineWeb val+shard1 if missing")
    p.add_argument("--data-dir", type=str, default=str(REPO_ROOT / ".cache" / "fineweb_100M"))
    p.add_argument("--aux-weight", type=float, default=0.20)
    p.add_argument("--tst-phase1-frac", type=float, default=0.35)
    p.add_argument("--smoke", action="store_true", help="Fast 2-step CPU/GPU sanity verification")
    p.add_argument("--json-out", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    tasks_to_run = list(T4_VALID_TASKS) if args.task == "all_smoke" else [args.task]
    is_smoke = bool(args.smoke or args.task == "all_smoke")
    tr_bin, va_bin = ensure_fineweb_shard1(Path(args.data_dir), download=bool(args.download_shard1))
    all_out: list[dict[str, Any]] = []
    for t_name in tasks_to_run:
        torch.manual_seed(1337)
        np.random.seed(1337)
        cfg = T4LabConfig(
            task=t_name,
            steps=2 if is_smoke else int(args.steps),
            batch_size=2 if is_smoke else int(args.batch_size),
            seq_len=64 if is_smoke else int(args.seq_len),
            d_model=64 if is_smoke else int(args.d_model),
            num_heads=2 if is_smoke else int(args.num_heads),
            use_fp16=bool(args.fp16 and not args.bf16 and not is_smoke),
            use_bf16=bool(args.bf16 and not is_smoke),
            data_dir=Path(args.data_dir),
            aux_weight=float(args.aux_weight),
            tst_phase1_frac=float(args.tst_phase1_frac),
            smoke=is_smoke,
            json_out=Path(args.json_out) if args.json_out else None,
        )
        if t_name == "mqar":
            out = run_task_mqar(cfg, dev)
        elif t_name == "state_tracking":
            out = run_task_state_tracking(cfg, dev)
        else:
            out = run_fineweb_task(cfg, dev, tr_bin, va_bin)
        all_out.append(out)
        print(json.dumps(out, indent=2), flush=True)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(all_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
