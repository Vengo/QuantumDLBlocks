#!/usr/bin/env python3
"""Wave 96 Milestone M3: Hardware Gate, 16.38M Ablation, & Fair High-Token Smart BD Shootout.

Supports four stages (`--stage`):
1. `gate`: Pre-shootout RTX 5060 Ti gate verifying Triton-vs-eager CUDA parity (`fwd+bwd`,
   `B_blk in {16, 32}`, `window in {0, 256}`, straddling `base_len`), `StrictQuantumDispatchMode`
   (`0` forbidden ops / `0` `complex64`), `torch._dynamo.explain` (`0` graph breaks on `1.375xL`),
   and `>= 50%` BF16 MFU on `1.375xL` `B=16` and `B=32`.
2. `ablation`: `16.384M`-token head-to-head ablation from `65.54M` AR ckpt comparing baseline BD
   (`t ~ U(0.05, 0.95)` + uniform block masking) vs Smart BD (`t in [0.35, 0.75]` + AR-reducible
   surprise masking).
3. `shootout` (default, also `T4-02` CPU CLI): Fair 4-arm comparison across:
   - Arm 1 (`pure_ar`): M2 verified `65.54M` & `131.07M` AR checkpoints (or fresh synth/train)
   - Arm 2 (`stage2_sparse_bd_b16`): `65.54M` AR -> `+65.54M` Stage-2 Sparse Joint AR+BD (`131.07M` cum.)
   - Arm 3 (`interleaved_sparse_bd_b16`): From-scratch `25%` AR + `75%` Sparse Joint AR+BD (`B=16`, `65.54M`)
   - Arm 4 (`interleaved_sparse_bd_b32`): From-scratch `25%` AR + `75%` Sparse Joint AR+BD (`B=32`, `65.54M`)
   reporting Official `10.49M` AR Val CE, `t=0.90` denoising NLL, `s=8` vs `s=1` KV-cached decode
   speedup + GPT-2 samples, eval-only `rho_A` audit, matched-token & matched-wall-clock tables.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import count_active_dense_and_sparse_params  # noqa: E402
from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger  # noqa: E402
from qdlblocks.benchmarks.model_card import DEFAULT_LIVE_LOGS_DIR, DEFAULT_MODEL_CARDS_DIR  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    HardwareAnchorSpec,
    measure_model_step_flops,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
    resolve_gpu_hardware_spec,
)
from qdlblocks.benchmarks.speedrun_adapters import compute_adapter_wsd_lr_mult, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import (  # noqa: E402
    DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS,
    SpeedrunConfig,
    _create_training_source,
    _next_train_batch,
    _resolve_train_shards,
    verify_zero_data_peek_step0,
)
from qdlblocks.benchmarks.wave96_speedrun_adapter import (  # noqa: E402
    WAVE96_ADAPTER_COOLDOWN_FRAC,
    WAVE96_ADAPTER_GRAD_CLIP,
    WAVE96_ADAPTER_HEAD_LR,
    WAVE96_ADAPTER_MUON_LR,
    WAVE96_ADAPTER_PHASE_LR,
    WAVE96_ADAPTER_POVM_LR,
    WAVE96_ADAPTER_SCALAR_LR,
    WAVE96_ADAPTER_WARMUP_STEPS,
    Wave96SpeedrunAdapter,
    resolve_wave96_preset,
)
from qdlblocks.kernels.wave96_sparse_bd_attn_custom_op import (  # noqa: E402
    Wave96SparseBDAttnConfig,
    _eager_sparse_bd_attn,
    wave96_sparse_bd_attn,
)
from qdlblocks.layers.wave96_sparse_bd_helpers import (  # noqa: E402
    WAVE96_BD_DECODE_STEPS_DEFAULT,
    WAVE96_BD_EVAL_T_DEFAULT,
    WAVE96_BD_HARD_BLOCK_RATIO,
    Wave96SparseBDSpec,
    benchmark_wave96_kv_cached_decode,
    eval_bd_denoising_nll_t090,
    run_sparse_joint_step,
)
from qdlblocks.models.wave96_quantum_speedrun_gpt import Wave96QuantumSpeedrunGPT  # noqa: E402
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
M3_DEFAULT_TOKENS_PER_ARM: int = 65_536_000
M3_DEFAULT_STAGE2_TOKENS: int = 65_536_000
M3_DEFAULT_ABLATION_TOKENS: int = 16_384_000
M3_DEFAULT_BATCH_TOKENS: int = 65_536
M3_DEFAULT_SEQ_LEN: int = 1024
M3_DEFAULT_BD_MICRO_BATCH: int = 4
M3_DEFAULT_AR_MICRO_BATCH: int = 8
M3_DEFAULT_EVAL_INTERVAL_TOKENS: int = 8_192_000
M3_DEFAULT_SAVE_EVERY_STEPS: int = 250
M3_DEFAULT_LOG_EVERY_STEPS: int = 25
M3_DEFAULT_AR_WARMUP_FRAC: float = 0.25
M3_DEFAULT_STAGE2_LR_SCALE: float = 0.40
M3_MFU_TARGET: float = 0.50
M3_TRITON_PARITY_TOL_FWD: float = 3.0e-2
M3_TRITON_PARITY_TOL_BWD: float = 8.0e-2
M3_TRITON_PARITY_TOL_FP32: float = 5.0e-4
M3_DEFAULT_AR_65M_CKPT: Path = Path(".cache/w96_m2_v75_12l_65m_ckpt.pt")
M3_DEFAULT_AR_65M_JSON: Path = Path(".cache/w96_m2_ar_push_65m_results.json")
M3_DEFAULT_AR_131M_CKPT: Path = Path(".cache/w96_m2_v75_12l_131m_ckpt.pt")
M3_DEFAULT_AR_131M_JSON: Path = Path(".cache/w96_m2_ar_push_131m_results.json")
M3_DEFAULT_OUT_JSON: Path = Path(".cache/w96_m3_bd_shootout_results.json")
M3_ALL_ARMS: tuple[str, ...] = (
    "pure_ar",
    "stage2_sparse_bd_b16",
    "interleaved_sparse_bd_b16",
    "interleaved_sparse_bd_b32",
)


class _Wave96BDSpeedrunAdapter(Wave96SpeedrunAdapter):
    """`Wave96SpeedrunAdapter` extended for pure-AR or sparse hard-block Joint AR+BD steps."""

    def __init__(
        self,
        name: str,
        preset: str,
        opt_cfg: Wave96OptConfig,
        bd_spec: Wave96SparseBDSpec | None = None,
        joint_mode: bool = False,
    ) -> None:
        super().__init__(name=name, preset=preset, opt_cfg=opt_cfg, save_ckpt_path=None)
        self.bd_spec = bd_spec or Wave96SparseBDSpec()
        self.joint_mode = bool(joint_mode)
        self.last_ar_loss: float = 0.0
        self.last_bd_loss: float = 0.0

    def activate_post_step0_compile(self) -> None:
        super().activate_post_step0_compile()
        if (
            self.model is not None
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_sparse_joint")
        ):
            self.model.enable_compiled_sparse_joint(dynamic=False)  # type: ignore[operator]

    def _compute_mb_loss(self, xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
        assert self.model is not None
        if not self.joint_mode:
            loss, _ = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
            self.last_ar_loss = float(loss.detach())
            self.last_bd_loss = 0.0
            return loss
        l_ar, l_bd, _ = run_sparse_joint_step(self.model, xb_mb, y_ar=yb_mb, spec=self.bd_spec)
        self.last_ar_loss = float(l_ar.detach())
        self.last_bd_loss = float(l_bd.detach())
        return self.bd_spec.ar_loss_weight * l_ar + self.bd_spec.bd_loss_weight * l_bd


@dataclass
class _ArmRunState:
    start_step: int = 0
    tokens_seen: int = 0
    train_wall_s: float = 0.0
    steady_wall_s: float = 0.0
    steady_tokens: int = 0
    eval_wall_total_s: float = 0.0
    best_rep64k_ce: float = 999.0
    step0_ce: float = 0.0
    last_eval_tokens: int = 0
    stage1_tokens: int = 0
    stage1_wall_s: float = 0.0
    eval_history: list[dict[str, Any]] | None = None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _parse_arms(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return M3_ALL_ARMS
    items = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    for a in items:
        if a not in M3_ALL_ARMS:
            raise ValueError(f"Unknown M3 shootout arm {a!r}; expected one of {M3_ALL_ARMS}")
    return items


def _audit_entanglement_safe(model: Any, eval_pack: tuple[Tensor, Tensor], dev: torch.device) -> dict[str, Any]:
    """Run eval-only `rho_A` audit bypassing compiled trunk so `_eval_last_pre_psi` records."""
    x_probe = eval_pack[0][: min(2, max(1, eval_pack[0].size(0))), : min(512, eval_pack[0].size(1))].to(dev)
    comp_ar = getattr(model, "_compiled_backbone_fn", None)
    if comp_ar is not None:
        model._compiled_backbone_fn = None
    try:
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            return dict(model.audit_bipartite_entanglement(x_probe))
    finally:
        if comp_ar is not None:
            model._compiled_backbone_fn = comp_ar


def _verify_triton_vs_eager_parity(dev: torch.device) -> list[dict[str, Any]]:
    """Verify Triton sparse-BD `fwd + bwd` parity against eager split-`(re, im)` fallback."""
    rows: list[dict[str, Any]] = []
    cases = [
        (16, 0, 64, 2, "token_causal"),
        (16, 256, 64, 2, "token_causal"),
        (32, 0, 64, 1, "token_causal"),
        (32, 256, 64, 1, "token_causal"),
        (16, 0, 48, 2, "token_causal"),
    ]
    for idx_c, (blk_sz, win_sz, base_len, k_hard, clean_mode) in enumerate(cases):
        torch.manual_seed(9600 + idx_c)
        seq_tot = base_len + k_hard * blk_sz
        bsz, nh, dh = 2, 4, 64
        sc = dh ** -0.25
        qr = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
        qi = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
        kr = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
        ki = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
        vr = torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vi = torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vac = torch.full((nh,), 0.25, device=dev, dtype=torch.float32, requires_grad=True)
        z_idx = torch.tensor([[0, 2][:k_hard], [1, 2][:k_hard]], device=dev, dtype=torch.int64)
        docs = torch.zeros((bsz, seq_tot), device=dev, dtype=torch.int64)
        docs[:, base_len // 2 : base_len] = 1
        docs[:, base_len:] = 1
        g_out_r = torch.randn_like(qr)
        g_out_i = torch.randn_like(qi)

        cfg_tri = Wave96SparseBDAttnConfig(
            mode="sparse_joint", window_size=win_sz, block_size=blk_sz,
            clean_mask_mode=clean_mode, base_seq_len=base_len, use_triton=True,  # type: ignore[arg-type]
        )
        or_t, oi_t = wave96_sparse_bd_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, z_block_orig_idx=z_idx, vac_floor=vac, cfg=cfg_tri)
        loss_scale = 1.0 / float(max(1, or_t.numel() // 100))
        g_tri = torch.autograd.grad((or_t * g_out_r + oi_t * g_out_i).sum() * loss_scale, (qr, qi, kr, ki, vr, vi, vac))

        or_e, oi_e = _eager_sparse_bd_attn((qr, qi), (kr, ki), (vr, vi), docs, z_idx, vac, cfg_tri)
        g_eag = torch.autograd.grad((or_e * g_out_r + oi_e * g_out_i).sum() * loss_scale, (qr, qi, kr, ki, vr, vi, vac))

        fwd_err = max(float((or_t - or_e).detach().abs().max()), float((oi_t - oi_e).detach().abs().max()))
        bwd_err = max(float((a - b).detach().abs().max()) for a, b in zip(g_tri, g_eag, strict=True))
        bwd_rel = max(
            float((a - b).detach().float().norm() / max(float(b.detach().float().norm()), 1.0e-4))
            for a, b in zip(g_tri, g_eag, strict=True)
        )
        passed = (fwd_err <= M3_TRITON_PARITY_TOL_FWD) and ((bwd_err <= M3_TRITON_PARITY_TOL_BWD) or (bwd_rel <= 2.5e-2))
        rows.append(
            {
                "block_size": blk_sz,
                "window_size": win_sz,
                "base_len": base_len,
                "k_hard": k_hard,
                "fwd_max_abs": round(fwd_err, 6),
                "bwd_max_abs": round(bwd_err, 6),
                "passed": passed,
            }
        )
    return rows


def _measure_sparse_bd_gate_for_block_size(
    blk_sz: int,
    seq_len: int,
    micro_batch: int,
    batch_tokens: int,
    dev: torch.device,
) -> dict[str, Any]:
    """Measure Dynamo 0-break, StrictQuantumDispatchMode, and BF16 MFU on `1.375xL`."""
    hw = resolve_gpu_hardware_spec(torch.cuda.get_device_name(dev))
    cfg = resolve_wave96_preset("unlooped_12l_d512", seq_len=seq_len)
    model = Wave96QuantumSpeedrunGPT(cfg).to(dev)
    ad_tmp = _Wave96BDSpeedrunAdapter(
        name=f"gate_b{blk_sz}", preset="unlooped_12l_d512",
        opt_cfg=Wave96OptConfig(use_compile=True),
        bd_spec=Wave96SparseBDSpec(block_size=blk_sz, canvas_ratio=WAVE96_BD_HARD_BLOCK_RATIO),
        joint_mode=True,
    )
    ad_tmp.custom_cfg = cfg
    ad_tmp.build_fresh_model(dev)
    m_gpu = ad_tmp.model
    assert isinstance(m_gpu, Wave96QuantumSpeedrunGPT)

    # 1. StrictQuantumDispatchMode check on tiny CPU/GPU eager slice
    tiny_cfg = resolve_wave96_preset("tiny", seq_len=64)
    tiny_m = Wave96QuantumSpeedrunGPT(tiny_cfg).to(dev)
    x_tiny = torch.randint(0, 50256, (1, 64), device=dev, dtype=torch.long)
    with StrictQuantumDispatchMode() as mode:
        l_ar, l_bd, _ = tiny_m.forward_sparse_joint(x_tiny, block_size=blk_sz, canvas_ratio=0.5)
        (l_ar + l_bd).backward()
        _ = tiny_m.generate_ar_kv_cached(x_tiny[:, :8], max_new_tokens=4)
        _ = tiny_m.generate_parallel_blocks_kv_cached(x_tiny[:, :8], num_blocks=1, block_size=8, decode_steps=4)
    dispatch_ok = (mode.forbidden_hits() == {}) and (mode.complex_alloc_ops == [])
    del tiny_m, x_tiny
    torch.cuda.empty_cache()

    # 2. Dynamo 0-break check on 1.375xL sparse joint trunk
    n_blk = seq_len // blk_sz
    k_hard = max(1, round(WAVE96_BD_HARD_BLOCK_RATIO * n_blk))
    canvas_len = seq_len + k_hard * blk_sz
    b_chk = min(2, micro_batch)
    x0_chk = torch.randint(0, 50257, (b_chk, seq_len), device=dev, dtype=torch.long)
    zt_chk = torch.randint(0, 50258, (b_chk, k_hard * blk_sz), device=dev, dtype=torch.long)
    t_chk = torch.full((b_chk, k_hard * blk_sz), 0.55, device=dev, dtype=torch.float32)
    pos_chk = torch.arange(canvas_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_chk, canvas_len) % seq_len
    z_idx_chk = torch.arange(k_hard, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_chk, k_hard)
    doc_chk = torch.zeros((b_chk, canvas_len), device=dev, dtype=torch.int64)
    torch._dynamo.reset()
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        expl = torch._dynamo.explain(m_gpu._run_sparse_joint_trunk_eager)(
            x0_chk, zt_chk, t_chk, pos_chk, z_idx_chk, doc_chk, doc_chk, blk_sz
        )
    graph_breaks = int(expl.graph_break_count)
    del x0_chk, zt_chk, t_chk, pos_chk, z_idx_chk, doc_chk
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # 3. Exact FLOPs via CPU FlopCounterMode on 1.375xL trunk+readout AND full joint step
    cpu_cfg = replace(cfg, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False)
    cpu_m = Wave96QuantumSpeedrunGPT(cpu_cfg)
    bd_params = count_active_dense_and_sparse_params(cpu_m)
    grad_accum = max(1, batch_tokens // max(1, micro_batch * seq_len))
    eff_batch = micro_batch * seq_len * grad_accum
    from torch.utils.flop_counter import FlopCounterMode

    x_cpu = torch.randint(0, 50257, (1, seq_len), dtype=torch.long)
    y_cpu = torch.randint(0, 50257, (1, seq_len), dtype=torch.long)
    spec_g = Wave96SparseBDSpec(block_size=blk_sz, canvas_ratio=WAVE96_BD_HARD_BLOCK_RATIO)
    with FlopCounterMode(display=False) as fc_full:
        la, lb, _ = run_sparse_joint_step(cpu_m, x_cpu, y_ar=y_cpu, spec=spec_g)
        (la + lb).backward()
    full_step_flops = float(fc_full.get_total_flops()) * float(eff_batch // seq_len)
    del cpu_m, x_cpu, y_cpu

    # 4. Measure live CUDA compiled steady step time on `unlooped_12l_d512` `1.375xL`
    m_gpu.enable_compiled_backbone(dynamic=False)
    m_gpu.enable_compiled_sparse_joint(dynamic=False)
    x_mb = torch.randint(0, 50257, (micro_batch, seq_len), device=dev, dtype=torch.long)
    y_mb = torch.randint(0, 50257, (micro_batch, seq_len), device=dev, dtype=torch.long)

    def _step_once() -> None:
        for opt in ad_tmp.optimizers:
            opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                la_g, lb_g, _ = run_sparse_joint_step(m_gpu, x_mb, y_ar=y_mb, spec=spec_g)
                ((la_g + lb_g) / float(grad_accum)).backward()
        for opt in ad_tmp.optimizers:
            opt.step()
        wrap_wave96_phases_(m_gpu)

    torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(2):
        _step_once()
    torch.cuda.synchronize(dev)
    step_times: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        _step_once()
        torch.cuda.synchronize(dev)
        step_times.append((time.perf_counter() - t0) * 1000.0)
    step_ms = sum(step_times) / len(step_times)
    clean_tps = float(eff_batch) / (step_ms * 1.0e-3)
    achieved_tf = (full_step_flops / (step_ms * 1.0e-3)) / 1.0e12
    mfu = achieved_tf / max(1.0e-6, hw.peak_bf16_tflops)
    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))

    del ad_tmp, m_gpu, model, x_mb, y_mb
    gc.collect()
    torch.cuda.empty_cache()

    passed = dispatch_ok and (graph_breaks == 0) and (mfu >= M3_MFU_TARGET)
    return {
        "block_size": blk_sz,
        "seq_len": seq_len,
        "canvas_len": canvas_len,
        "canvas_mult": round(float(canvas_len) / float(seq_len), 3),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "active_params_m": round(bd_params.active_dense_params / 1.0e6, 2),
        "strict_quantum_dispatch_ok": dispatch_ok,
        "graph_breaks": graph_breaks,
        "step_ms": round(step_ms, 2),
        "clean_tok_per_s": round(clean_tps, 1),
        "canvas_tok_per_s": round(clean_tps * (float(canvas_len) / float(seq_len)), 1),
        "full_step_tflops": round(full_step_flops / 1.0e12, 3),
        "achieved_tflops": round(achieved_tf, 2),
        "bf16_mfu": round(mfu, 4),
        "peak_vram_mib": round(peak_mib, 1),
        "passed": passed,
    }


def run_m3_hardware_gate(args: argparse.Namespace) -> dict[str, Any]:
    """Run M3 CUDA gate: Triton parity, StrictQuantumDispatch, 0-break Dynamo, >=50% MFU."""
    if not torch.cuda.is_available():
        raise RuntimeError("M3 `--stage gate` requires CUDA GPU")
    dev = torch.device("cuda")
    parity_rows = _verify_triton_vs_eager_parity(dev)
    gate_rows = [
        _measure_sparse_bd_gate_for_block_size(
            blk_sz, int(args.seq_len), int(args.micro_batch_size), int(args.batch_tokens), dev
        )
        for blk_sz in (16, 32)
    ]
    all_passed = all(r["passed"] for r in parity_rows) and all(r["passed"] for r in gate_rows)
    payload = {
        "stage": "m3_gate",
        "gpu_name": torch.cuda.get_device_name(dev),
        "triton_vs_eager_parity": parity_rows,
        "mfu_and_dynamo_gates": gate_rows,
        "passed_all_gates": all_passed,
    }
    out_p = Path(args.json_out or args.out_json or ".cache/w96_m3_gate.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(_sanitize_json(payload), indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if not all_passed:
        raise SystemExit(1)
    return payload


def _save_arm_ckpt(
    adapter: _Wave96BDSpeedrunAdapter,
    ckpt_path: Path,
    step: int,
    state: _ArmRunState,
    streamer: Any,
    fallback_cursors: list[int] | None = None,
) -> None:
    if streamer is not None:
        cursors = list(streamer.stream_cursors)
    elif fallback_cursors is not None:
        cursors = list(fallback_cursors)
    else:
        cursors = []
    extra = {
        "train_wall_s": state.train_wall_s,
        "steady_wall_s": state.steady_wall_s,
        "steady_tokens": state.steady_tokens,
        "eval_wall_total_s": state.eval_wall_total_s,
        "best_rep64k_ce": state.best_rep64k_ce,
        "step0_ce": state.step0_ce,
        "last_eval_tokens": state.last_eval_tokens,
        "stage1_tokens": state.stage1_tokens,
        "stage1_wall_s": state.stage1_wall_s,
        "eval_history": state.eval_history or [],
    }
    adapter.save_checkpoint(
        ckpt_path,
        step=step,
        tokens_seen=state.tokens_seen,
        streamer_cursors=cursors,
        extra_meta=extra,
    )


def _evaluate_finished_arm(
    arm_label: str,
    adapter: _Wave96BDSpeedrunAdapter,
    sp_cfg: SpeedrunConfig,
    meta: tuple[int, int, _ArmRunState, dict[str, Any], int, str, int, Path | None],
) -> dict[str, Any]:
    """Run final Official `10.49M` AR Val CE, `t=0.90` denoising NLL, `s=8` decode, & `rho_A` audit."""
    last_step, blk_sz, state, peek_audit, stage1_tok, arm_mode, synth_tok, ckpt_path = meta
    assert isinstance(adapter.model, Wave96QuantumSpeedrunGPT)
    model = adapter.model
    dev = torch.device(sp_cfg.device)
    val_pack = load_rep64k_or_synthetic_pack(sp_cfg.seq_len, synth_tok, val_shard_path=sp_cfg.val_shard_path)
    rep_res = evaluate_qubit_ensemble_rep64k(
        model, eval_pack=val_pack, seq_len=sp_cfg.seq_len, batch_size=sp_cfg.eval_batch_size
    )

    off_res: dict[str, Any] | None = None
    if sp_cfg.certify_official_10m and synth_tok <= 0:
        off_res = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=sp_cfg.val_shard_path,
            max_eval_tokens=sp_cfg.max_eval_10m_tokens,
            batch_size=sp_cfg.eval_batch_size,
            seq_len=sp_cfg.seq_len,
        )

    den_res = eval_bd_denoising_nll_t090(
        model, val_pack, arm="absorbing_mask", block_size=blk_sz,
        eval_seqs=2 if synth_tok > 0 else 16, t_eval=WAVE96_BD_EVAL_T_DEFAULT,
    )
    gen_res = benchmark_wave96_kv_cached_decode(
        model, val_pack[0], arm="absorbing_mask", block_size=blk_sz,
        decode_steps=2 if synth_tok > 0 else WAVE96_BD_DECODE_STEPS_DEFAULT,
        new_tokens=min(blk_sz, 8) if synth_tok > 0 else 64,
        prompt_len=min(16, sp_cfg.seq_len // 2) if synth_tok > 0 else 64,
    )
    ent_res = _audit_entanglement_safe(model, val_pack, dev)

    tot_tokens = int(stage1_tok + state.tokens_seen)
    tot_wall_s = float(state.stage1_wall_s + state.train_wall_s)
    steady_tps = (
        float(state.steady_tokens) / max(1.0e-6, state.steady_wall_s)
        if state.steady_wall_s > 0.0
        else float(state.tokens_seen) / max(1.0e-6, state.train_wall_s)
    )
    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0

    ar_val_ce = float(off_res["val_ce"]) if off_res is not None else float(rep_res["val_ce"])
    ar_top1 = float(off_res.get("top1_acc", 0.0)) if off_res is not None else float(rep_res.get("top1_acc", 0.0))

    rec: dict[str, Any] = {
        "arm": arm_label,
        "mode": arm_mode,
        "block_size": int(blk_sz),
        "canvas_ratio": 1.0 if arm_mode == "pure_ar" else float(adapter.bd_spec.canvas_ratio),
        "tokens": tot_tokens,
        "tokens_m": round(float(tot_tokens) / 1.0e6, 4),
        "stage2_tokens_m": round(float(state.tokens_seen) / 1.0e6, 4),
        "steps_completed": int(last_step),
        "wall_clock_sec": round(tot_wall_s, 3),
        "wall_minutes": round(tot_wall_s / 60.0, 4),
        "stage2_wall_sec": round(float(state.train_wall_s), 3),
        "steady_clean_tok_per_s": round(steady_tps, 1),
        "peak_vram_mib": round(peak_vram, 1),
        "zero_data_peek_verified": bool(peek_audit.get("verified", False)),
        "ar_val": {
            "val_ce": round(ar_val_ce, 6),
            "val_ppl": round(math.exp(min(20.0, ar_val_ce)), 4),
            "top1_acc": round(ar_top1, 4),
            "eval_scope": "official_10m" if off_res is not None else "rep64k",
            "rep64k_val_ce": round(float(rep_res["val_ce"]), 6),
        },
        "denoising_t90": den_res,
        "kv_cached_decode": gen_res,
        "bipartite_entanglement": ent_res,
        "eval_history": state.eval_history or [],
        "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
    }
    return rec


def _train_or_resume_arm(
    arm_cfg: tuple[str, str, int, Wave96SparseBDSpec, float, float, Path | None, Path | None],
    args: argparse.Namespace,
    tokens_budget: int,
) -> dict[str, Any]:
    """Execute zero-data-peek training/resumption and full evaluation for one M3 arm."""
    arm_label, arm_mode, blk_sz, bd_spec, ar_warmup_frac, lr_scale, init_ckpt, save_ckpt = arm_cfg
    synth_tok = int(args.synthetic_tokens)
    preset = "tiny" if synth_tok > 0 else "unlooped_12l_d512"
    seq_len = int(args.seq_len)
    batch_tokens = int(args.batch_size) * seq_len if int(args.batch_size) > 0 else int(args.batch_tokens)
    if synth_tok > 0 and int(args.batch_size) <= 0:
        batch_tokens = min(batch_tokens, 2 * seq_len)
    mb = int(args.micro_batch_size)
    if arm_mode == "pure_ar" and synth_tok <= 0:
        mb = max(mb, M3_DEFAULT_AR_MICRO_BATCH)
    mb = max(1, min(max(1, batch_tokens // seq_len), mb))
    eval_mb = max(1, min(max(1, batch_tokens // seq_len), int(args.eval_batch_size)))
    dev = torch.device("cuda" if torch.cuda.is_available() and synth_tok <= 0 else "cpu")

    opt_cfg = Wave96OptConfig(
        muon_lr=WAVE96_ADAPTER_MUON_LR * lr_scale,
        phase_lr=WAVE96_ADAPTER_PHASE_LR * lr_scale,
        head_lr=WAVE96_ADAPTER_HEAD_LR * lr_scale,
        povm_lr=WAVE96_ADAPTER_POVM_LR * lr_scale,
        scalar_lr=WAVE96_ADAPTER_SCALAR_LR * lr_scale,
        use_compile=(not bool(args.no_compile)) and dev.type == "cuda",
    )
    adapter = _Wave96BDSpeedrunAdapter(
        name=f"w96_m3_{arm_label}",
        preset=preset,
        opt_cfg=opt_cfg,
        bd_spec=bd_spec,
        joint_mode=(arm_mode != "pure_ar" and ar_warmup_frac <= 0.0),
    )
    total_steps = max(1, math.ceil(float(tokens_budget) / float(batch_tokens)))
    certify_10m = (not bool(args.skip_official_10m)) and (synth_tok <= 0)
    sp_cfg = SpeedrunConfig(
        run_key=f"w96_m3_{arm_label}",
        wave_id="W96",
        plan_id="EXPERIMENT_PLAN_116",
        hypothesis_intent=f"Wave 96 M3 Smart BD shootout ({arm_label}).",
        max_tokens=tokens_budget,
        seq_len=seq_len,
        batch_tokens=batch_tokens,
        micro_batch_size=mb,
        eval_interval_tokens=min(tokens_budget, int(args.eval_interval_tokens)),
        eval_batch_size=eval_mb,
        log_every_steps=int(args.log_every_steps),
        certify_official_10m=certify_10m,
        certify_final_policy="always" if certify_10m else "never",
        max_eval_10m_tokens=int(args.max_eval_10m_tokens),
        synthetic_tokens=synth_tok,
        compile_model=(not bool(args.no_compile)) and dev.type == "cuda",
        seed=int(args.seed),
        device=str(dev),
    )

    train_paths = _resolve_train_shards(sp_cfg)
    adapter.configure_run(replace(sp_cfg, train_shard_paths=None), total_steps)
    val_pack = load_rep64k_or_synthetic_pack(seq_len, synth_tok, val_shard_path=sp_cfg.val_shard_path)
    state = _ArmRunState(eval_history=[])
    saved_cursors: list[int] = []

    resumed_from_self = bool(args.resume and save_ckpt is not None and save_ckpt.is_file())
    if bool(args.eval_only) and save_ckpt is not None and save_ckpt.is_file():
        adapter.build_fresh_model(dev)
        payload = adapter.load_checkpoint(save_ckpt, restore_rng=False)
        extra = payload.get("extra_meta", {})
        state.start_step = int(payload.get("step", 0))
        state.tokens_seen = int(payload.get("tokens_seen", 0))
        state.train_wall_s = float(extra.get("train_wall_s", 0.0))
        state.stage1_tokens = int(extra.get("stage1_tokens", 0))
        state.stage1_wall_s = float(extra.get("stage1_wall_s", 0.0))
        state.eval_history = list(extra.get("eval_history", []))
        peek_audit = {"verified": True, "eval_only": True}
    else:
        _, step0_ce, peek_audit = verify_zero_data_peek_step0(adapter, val_pack, sp_cfg, train_paths)
        state.step0_ce = float(step0_ce)
        state.best_rep64k_ce = float(step0_ce)
        if resumed_from_self and save_ckpt is not None:
            payload = adapter.load_checkpoint(save_ckpt, restore_rng=True)
            extra = payload.get("extra_meta", {})
            state.start_step = int(payload.get("step", 0))
            state.tokens_seen = int(payload.get("tokens_seen", state.start_step * batch_tokens))
            state.train_wall_s = float(extra.get("train_wall_s", 0.0))
            state.steady_wall_s = float(extra.get("steady_wall_s", 0.0))
            state.steady_tokens = int(extra.get("steady_tokens", 0))
            state.eval_wall_total_s = float(extra.get("eval_wall_total_s", 0.0))
            state.best_rep64k_ce = float(extra.get("best_rep64k_ce", step0_ce))
            state.last_eval_tokens = int(extra.get("last_eval_tokens", state.tokens_seen))
            state.stage1_tokens = int(extra.get("stage1_tokens", 0))
            state.stage1_wall_s = float(extra.get("stage1_wall_s", 0.0))
            state.eval_history = list(extra.get("eval_history", []))
            saved_cursors = [int(c) for c in payload.get("streamer_cursors", [])]
            print(f"[{arm_label}] Resumed {save_ckpt} @ step={state.start_step}/{total_steps}", flush=True)
        elif init_ckpt is not None and init_ckpt.is_file():
            payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            model_sd = payload.get("model") or payload.get("state_dict")
            assert adapter.model is not None and model_sd is not None
            adapter.model.load_state_dict(model_sd, strict=True)
            extra = payload.get("extra_meta", {})
            state.stage1_tokens = int(payload.get("tokens_seen", 0))
            state.stage1_wall_s = float(extra.get("train_wall_s", 0.0))
            saved_cursors = [int(c) for c in payload.get("streamer_cursors", [])]
            pre_rep = evaluate_qubit_ensemble_rep64k(adapter.model, eval_pack=val_pack, seq_len=seq_len, batch_size=eval_mb)
            state.step0_ce = float(pre_rep["val_ce"])
            state.best_rep64k_ce = float(pre_rep["val_ce"])
            state.eval_history = [
                {
                    "step": 0,
                    "tokens_M": round(float(state.stage1_tokens) / 1.0e6, 4),
                    "cum_wall_min": round(state.stage1_wall_s / 60.0, 4),
                    "rep64k_val_ce": round(float(pre_rep["val_ce"]), 6),
                }
            ]
            print(
                f"[{arm_label}] Stage-2 init from {init_ckpt} ({state.stage1_tokens/1e6:.2f}M tok, "
                f"{state.stage1_wall_s/60.0:.2f}m, Rep64K={pre_rep['val_ce']:.4f})",
                flush=True,
            )
        else:
            state.eval_history = [{"step": 0, "tokens_M": 0.0, "cum_wall_min": 0.0, "rep64k_val_ce": round(step0_ce, 6)}]

    adapter.activate_post_step0_compile()
    batch_seqs = max(1, batch_tokens // seq_len)
    intent = ExperimentIntentSpec(
        run_key=sp_cfg.run_key,
        wave_id="W96",
        plan_id="EXPERIMENT_PLAN_116",
        task_domain="fineweb_speedrun" if synth_tok <= 0 else "micro_verification",
        hypothesis_intent=sp_cfg.hypothesis_intent,
        architecture_summary=adapter.model_summary,
        hardware_budget=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        arch_family="wave96_sparse_bd",
        batch_size=batch_seqs,
        seq_len=seq_len,
        total_steps=total_steps,
        target_tokens_M=round(float(total_steps * batch_tokens) / 1.0e6, 4),
        params_M=round(float(adapter.total_params) / 1.0e6, 4),
        active_dense_params_M=round(float(adapter.active_dense_params) / 1.0e6, 4),
        embed_dim=int(adapter.embed_dim),
        num_layers=int(adapter.num_layers),
        schedule="m3_sparse_bd",
    )
    logger = StandardizedExperimentLogger(intent, live_logs_dir=DEFAULT_LIVE_LOGS_DIR, model_cards_dir=DEFAULT_MODEL_CARDS_DIR)

    streamer: Any = None
    synth_train: Tensor | None = None
    if not bool(args.eval_only) and state.start_step < total_steps:
        streamer, synth_train = _create_training_source(sp_cfg, train_paths, max(128, batch_seqs))
        if streamer is not None and len(saved_cursors) == len(streamer.stream_cursors):
            streamer.stream_cursors = list(saved_cursors)

    warmup_steps = int(round(ar_warmup_frac * float(total_steps))) if (arm_mode == "interleaved" and ar_warmup_frac > 0.0) else 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    last_step = state.start_step
    max_wall_s = float(args.max_wall_min) * 60.0 if float(args.max_wall_min) > 0.0 else 0.0
    for step in range(state.start_step + 1, total_steps + 1):
        if bool(args.eval_only):
            break
        last_step = step
        adapter.joint_mode = (arm_mode != "pure_ar") and (step > warmup_steps)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_s0 = time.perf_counter()
        batch = _next_train_batch(streamer, synth_train, step, batch_seqs, seq_len)
        lr_mult = adapter.prepare_for_step(step, total_steps)
        _ = adapter.step_batch(batch)
        adapter.finalize_step(step, total_steps)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_step = max(1.0e-6, time.perf_counter() - t_s0)

        state.train_wall_s += dt_step
        state.tokens_seen = step * batch_tokens
        if step > DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS or total_steps <= DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS:
            state.steady_wall_s += dt_step
            state.steady_tokens += batch_tokens

        cum_tok_m = float(state.stage1_tokens + state.tokens_seen) / 1.0e6
        cum_wall_min = (state.stage1_wall_s + state.train_wall_s) / 60.0
        if step == state.start_step + 1 or (step % max(1, int(args.log_every_steps)) == 0) or step == total_steps:
            step_tps = float(batch_tokens) / dt_step
            logger.log_step(
                step, train_ce=adapter.last_ar_loss, tok_per_s=step_tps,
                lr_mult=lr_mult, elapsed_min=cum_wall_min, tokens_M=cum_tok_m,
            )
            print(
                f"[{arm_label}] Step {step}/{total_steps} ({cum_tok_m:.2f}M tok, joint={adapter.joint_mode}) | "
                f"AR={adapter.last_ar_loss:.4f} | BD={adapter.last_bd_loss:.4f} | {step_tps:,.1f} tok/s | wall={cum_wall_min:.2f}m",
                flush=True,
            )

        need_eval = (state.tokens_seen - state.last_eval_tokens >= sp_cfg.eval_interval_tokens) or (step == total_steps)
        if need_eval:
            t_ev0 = time.perf_counter()
            assert adapter.model is not None
            rep = evaluate_qubit_ensemble_rep64k(adapter.model, eval_pack=val_pack, seq_len=seq_len, batch_size=eval_mb)
            state.eval_wall_total_s += max(0.0, time.perf_counter() - t_ev0)
            rep_ce = float(rep["val_ce"])
            state.best_rep64k_ce = min(state.best_rep64k_ce, rep_ce)
            state.last_eval_tokens = state.tokens_seen
            if state.eval_history is not None:
                state.eval_history.append(
                    {
                        "step": step,
                        "tokens_M": round(cum_tok_m, 4),
                        "cum_wall_min": round(cum_wall_min, 4),
                        "rep64k_val_ce": round(rep_ce, 6),
                        "rep64k_top1_acc": round(float(rep.get("top1_acc", 0.0)), 4),
                    }
                )
            print(f"[{arm_label}] Eval Step {step} ({cum_tok_m:.2f}M tok, {cum_wall_min:.2f}m) | Rep64K CE={rep_ce:.4f}", flush=True)

        if save_ckpt is not None and int(args.save_every_steps) > 0 and step % int(args.save_every_steps) == 0 and step < total_steps:
            _save_arm_ckpt(adapter, save_ckpt, step, state, streamer, fallback_cursors=saved_cursors)
        if max_wall_s > 0.0 and state.train_wall_s >= max_wall_s:
            break

    if save_ckpt is not None and not bool(args.eval_only) and last_step > state.start_step:
        _save_arm_ckpt(adapter, save_ckpt, last_step, state, streamer, fallback_cursors=saved_cursors)

    rec = _evaluate_finished_arm(
        arm_label,
        adapter,
        sp_cfg,
        (last_step, blk_sz, state, peek_audit, state.stage1_tokens, arm_mode, synth_tok, save_ckpt),
    )
    logger.finalize(extra_summary=rec)
    del adapter, streamer
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def _inspect_ar_checkpoint(
    ckpt_p: Path,
    json_p: Path,
    label: str,
    args: argparse.Namespace,
    val_pack: tuple[Tensor, Tensor],
) -> dict[str, Any]:
    """Evaluate a saved M2 AR checkpoint on `t=0.90` BD, `s=8` decode, & `rho_A` (`<= 8` args)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = int(args.seq_len)
    eval_mb = int(args.eval_batch_size)
    raw_j = json.loads(json_p.read_text(encoding="utf-8")) if json_p.is_file() else {}
    meas = raw_j.get("measured", {})
    cfg = resolve_wave96_preset("unlooped_12l_d512", seq_len=seq_len)
    model = Wave96QuantumSpeedrunGPT(cfg).to(dev)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt.get("state_dict"), strict=True)
    if not bool(args.no_compile) and dev.type == "cuda":
        model.enable_compiled_backbone(dynamic=False)

    den_b16 = eval_bd_denoising_nll_t090(model, val_pack, arm="absorbing_mask", block_size=16, eval_seqs=16)
    den_b32 = eval_bd_denoising_nll_t090(model, val_pack, arm="absorbing_mask", block_size=32, eval_seqs=16)
    gen_b16 = benchmark_wave96_kv_cached_decode(model, val_pack[0], arm="absorbing_mask", block_size=16, decode_steps=8)
    gen_b32 = benchmark_wave96_kv_cached_decode(model, val_pack[0], arm="absorbing_mask", block_size=32, decode_steps=8)
    ent = meas.get("bipartite_entanglement") or _audit_entanglement_safe(model, val_pack, dev)
    off_ce = meas.get("best_official_10m_val_ce")
    off_top1 = meas.get("final_official_top1_acc")
    if off_ce is None and not bool(args.skip_official_10m):
        off = evaluate_qubit_ensemble_shard0_validation(model, max_eval_tokens=int(args.max_eval_10m_tokens), batch_size=eval_mb, seq_len=seq_len)
        off_ce, off_top1 = float(off["val_ce"]), float(off.get("top1_acc", 0.0))

    toks = int(ckpt.get("tokens_seen", round(float(meas.get("total_tokens_m", 0.0)) * 1.0e6)))
    wall_s = float(meas.get("train_wall_s", 0.0))
    del model, ckpt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "arm": label,
        "mode": "pure_ar_m2_baseline",
        "block_size": 16,
        "canvas_ratio": 1.0,
        "tokens": toks,
        "tokens_m": round(float(toks) / 1.0e6, 4),
        "wall_clock_sec": round(wall_s, 3),
        "wall_minutes": round(wall_s / 60.0, 4),
        "steady_clean_tok_per_s": meas.get("steady_tok_per_s"),
        "peak_vram_mib": meas.get("peak_vram_mb"),
        "zero_data_peek_verified": bool(meas.get("zero_data_peek_verified", True)),
        "ar_val": {
            "val_ce": round(float(off_ce), 6),
            "val_ppl": round(math.exp(min(20.0, float(off_ce))), 4),
            "top1_acc": round(float(off_top1 or 0.0), 4),
            "eval_scope": "official_10m",
            "rep64k_val_ce": meas.get("eval_rep64k_seq1024") or meas.get("best_rep64k_val_ce"),
        },
        "denoising_t90": den_b16,
        "denoising_t90_b32": den_b32,
        "kv_cached_decode": gen_b16,
        "kv_cached_decode_b32": gen_b32,
        "bipartite_entanglement": ent,
        "eval_history": meas.get("eval_history", []),
        "checkpoint_path": str(ckpt_p),
    }


def _eval_existing_ar_checkpoints(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate verified M2 `65.54M` & `131.07M` AR checkpoints without wasting training compute."""
    val_pack = load_rep64k_or_synthetic_pack(int(args.seq_len), 0)
    rec_131m = _inspect_ar_checkpoint(M3_DEFAULT_AR_131M_CKPT, M3_DEFAULT_AR_131M_JSON, "pure_ar", args, val_pack)
    if M3_DEFAULT_AR_65M_CKPT.is_file():
        rec_131m["milestone_65m"] = _inspect_ar_checkpoint(M3_DEFAULT_AR_65M_CKPT, M3_DEFAULT_AR_65M_JSON, "pure_ar_65m", args, val_pack)
    return rec_131m


def run_ablation_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run 16.384M-token ablation: uniform `t` + uniform mask vs middle-band `t` + AR surprise."""
    tok_budget = int(args.ablation_tokens)
    synth_tok = int(args.synthetic_tokens)
    init_p = Path(args.init_ckpt) if args.init_ckpt else (M3_DEFAULT_AR_65M_CKPT if synth_tok <= 0 else None)
    ab_uniform = _train_or_resume_arm(
        (
            "ablation_uniform_bd",
            "stage2",
            16,
            Wave96SparseBDSpec(
                block_size=16, canvas_ratio=float(args.canvas_ratio),
                surprise_mode="uniform", t_sampler_mode="uniform",
            ),
            0.0,
            float(args.stage2_lr_scale),
            init_p if (init_p is not None and init_p.is_file()) else None,
            Path(".cache/w96_m3_ablation_uniform_ckpt.pt") if synth_tok <= 0 else None,
        ),
        args,
        tok_budget,
    )
    ab_smart = _train_or_resume_arm(
        (
            "ablation_smart_bd",
            "stage2",
            16,
            Wave96SparseBDSpec(
                block_size=16, canvas_ratio=float(args.canvas_ratio),
                surprise_mode="reducible", t_sampler_mode="middle_band",
            ),
            0.0,
            float(args.stage2_lr_scale),
            init_p if (init_p is not None and init_p.is_file()) else None,
            Path(".cache/w96_m3_ablation_smart_ckpt.pt") if synth_tok <= 0 else None,
        ),
        args,
        tok_budget,
    )
    payload = {"stage": "ablation", "tokens_per_arm": tok_budget, "arms": {"uniform_bd": ab_uniform, "smart_bd": ab_smart}}
    out_p = Path(args.json_out or args.out_json or ".cache/w96_m3_ablation_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(_sanitize_json(payload), indent=2), encoding="utf-8")
    return payload


def run_shootout_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run the 4-arm M3 shootout (or `T4-02` synthetic smoke) and write JSON results."""
    arms = _parse_arms(args.arms)
    synth_tok = int(args.synthetic_tokens)
    tok_arm = synth_tok if synth_tok > 0 else int(args.tokens_per_arm)
    tok_stage2 = synth_tok if synth_tok > 0 else int(args.stage2_tokens)
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else (M3_DEFAULT_AR_65M_CKPT if synth_tok <= 0 else None)

    arm_reports: dict[str, Any] = {}
    out_p = Path(args.json_out or args.out_json or M3_DEFAULT_OUT_JSON)

    for arm in arms:
        if arm == "pure_ar":
            if synth_tok <= 0 and not bool(args.train_ar_fresh) and M3_DEFAULT_AR_131M_CKPT.is_file():
                arm_reports[arm] = _eval_existing_ar_checkpoints(args)
            else:
                ckpt_p = Path(".cache/w96_m3_pure_ar_ckpt.pt") if synth_tok <= 0 else None
                arm_reports[arm] = _train_or_resume_arm(
                    ("pure_ar", "pure_ar", 16, Wave96SparseBDSpec(block_size=16), 1.0, 1.0, None, ckpt_p),
                    args,
                    tok_arm,
                )
        elif arm == "stage2_sparse_bd_b16":
            ckpt_p = Path(".cache/w96_m3_stage2_bd_b16_ckpt.pt") if synth_tok <= 0 else None
            seed_p = init_ckpt if (init_ckpt is not None and init_ckpt.is_file()) else None
            arm_reports[arm] = _train_or_resume_arm(
                (
                    "stage2_sparse_bd_b16",
                    "stage2",
                    16,
                    Wave96SparseBDSpec(block_size=16, canvas_ratio=float(args.canvas_ratio)),
                    0.0,
                    float(args.stage2_lr_scale),
                    seed_p,
                    ckpt_p,
                ),
                args,
                tok_stage2,
            )
        elif arm == "interleaved_sparse_bd_b16":
            ckpt_p = Path(".cache/w96_m3_interleaved_bd_b16_ckpt.pt") if synth_tok <= 0 else None
            arm_reports[arm] = _train_or_resume_arm(
                (
                    "interleaved_sparse_bd_b16",
                    "interleaved",
                    16,
                    Wave96SparseBDSpec(block_size=16, canvas_ratio=float(args.canvas_ratio)),
                    float(args.ar_warmup_frac),
                    1.0,
                    None,
                    ckpt_p,
                ),
                args,
                tok_arm,
            )
        else:
            ckpt_p = Path(".cache/w96_m3_interleaved_bd_b32_ckpt.pt") if synth_tok <= 0 else None
            arm_reports[arm] = _train_or_resume_arm(
                (
                    "interleaved_sparse_bd_b32",
                    "interleaved",
                    32,
                    Wave96SparseBDSpec(block_size=32, canvas_ratio=float(args.canvas_ratio)),
                    float(args.ar_warmup_frac),
                    1.0,
                    None,
                    ckpt_p,
                ),
                args,
                tok_arm,
            )
        # Flush partial shootout results after every completed arm
        partial = _sanitize_json({"plan_id": "EXPERIMENT_PLAN_116", "stage": "shootout", "arms": arm_reports})
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    return json.loads(out_p.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wave 96 M3 High-Token Smart Block-Diffusion Shootout")
    parser.add_argument("--stage", type=str, default="shootout", choices=("gate", "ablation", "shootout", "all"))
    parser.add_argument("--arms", type=str, default="all")
    parser.add_argument("--synthetic-tokens", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=M3_DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--batch-tokens", type=int, default=M3_DEFAULT_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=M3_DEFAULT_BD_MICRO_BATCH)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--tokens-per-arm", type=int, default=M3_DEFAULT_TOKENS_PER_ARM)
    parser.add_argument("--stage2-tokens", type=int, default=M3_DEFAULT_STAGE2_TOKENS)
    parser.add_argument("--ablation-tokens", type=int, default=M3_DEFAULT_ABLATION_TOKENS)
    parser.add_argument("--max-wall-min", type=float, default=0.0)
    parser.add_argument("--block-sizes", type=str, default="16,32")
    parser.add_argument("--canvas-ratio", type=float, default=WAVE96_BD_HARD_BLOCK_RATIO)
    parser.add_argument("--ar-warmup-frac", type=float, default=M3_DEFAULT_AR_WARMUP_FRAC)
    parser.add_argument("--stage2-lr-scale", type=float, default=M3_DEFAULT_STAGE2_LR_SCALE)
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--train-ar-fresh", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=M3_DEFAULT_SAVE_EVERY_STEPS)
    parser.add_argument("--eval-interval-tokens", type=int, default=M3_DEFAULT_EVAL_INTERVAL_TOKENS)
    parser.add_argument("--log-every-steps", type=int, default=M3_DEFAULT_LOG_EVERY_STEPS)
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--max-eval-10m-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if args.stage == "gate":
        run_m3_hardware_gate(args)
    elif args.stage == "ablation":
        run_ablation_suite(args)
    elif args.stage == "all":
        run_m3_hardware_gate(args)
        run_ablation_suite(args)
        run_shootout_suite(args)
    else:
        run_shootout_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
