#!/usr/bin/env python3
"""Controlled 4-Arm DiffusionGemma-Style Joint AR + Block-Diffusion Quantum Shootout (`EXPERIMENT_PLAN_114.md`).

Compares Arm 0 (`PURE_AR`), Arm 1 (`UNIFORM_RANDOM`), Arm 2 (`ABSORBING_MASK`), and Arm 3
(`QUANTUM_PHASE_CPTP`) on an identical shared `BlockDiffusionQuantumGPT` backbone via M2's
`SpeedrunHarness` & `Roofline8xH100Projector` under matched clean-token or wall-clock budgets, reporting:
1. Official `10,485,760`-token FineWeb Shard-0 AR Val CE & Top-1 (`forward_ar`).
2. Multi-`t` validation denoising NLL, ELBO, & Top-1 (`eval_denoising_nll`).
3. KV-cached parallel block decoding `tok/s` vs. sequential AR `tok/s`.
4. GPT-2 decoded qualitative AR & parallel-block continuations + eval-only `Q4` entanglement telemetry.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any
import urllib.request

import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdlblocks.benchmarks.entanglement_impurity_auditor import audit_model_entanglement_and_impurity  # noqa: E402
from qdlblocks.benchmarks.fineweb_stream import generate_contextual_zipf_shard  # noqa: E402
from qdlblocks.benchmarks.fleet_specs import NANOGPT_SPEEDRUN_MINUTES  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    evaluate_qubit_ensemble_rep64k,
)
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
    MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    HardwareAnchorSpec,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.speedrun_adapters import BlockDiffusionSpeedrunAdapter  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import (  # noqa: E402
    DEFAULT_SPEEDRUN_TARGETS,
    SpeedrunConfig,
    SpeedrunReport,
    run_speedrun_benchmark,
)
from qdlblocks.benchmarks.wave80_head_specialization_and_pareto_diagnostics import (  # noqa: E402
    _decode_token_span,
    _get_gpt2_decoder,
)
from qdlblocks.models.block_diffusion_quantum_gpt import (  # noqa: E402
    BlockDiffusionCorruptionArm,
    BlockDiffusionQuantumConfig,
    BlockDiffusionQuantumGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_114.md §3
# ==============================================================================
DEFAULT_SHOOTOUT_WAVE_ID: str = "W94"
DEFAULT_SHOOTOUT_PLAN_ID: str = "EXPERIMENT_PLAN_114"
DEFAULT_SHOOTOUT_SEQ_LEN: int = 1024
DEFAULT_SHOOTOUT_BLOCK_SIZE: int = 32
DEFAULT_SHOOTOUT_CLEAN_BATCH_TOKENS: int = 16_384
DEFAULT_SHOOTOUT_TARGET_CLEAN_TOKENS_M: float = 16.384
DEFAULT_SHOOTOUT_EVAL_INTERVAL_TOKENS: int = 2_048_000
DEFAULT_SHOOTOUT_T_MIN: float = 0.05
DEFAULT_SHOOTOUT_T_MAX: float = 0.95
DEFAULT_SHOOTOUT_DENOISE_NOISE_GRID: tuple[float, ...] = (0.15, 0.35, 0.55, 0.75, 0.90)
DEFAULT_SHOOTOUT_DENOISE_EVAL_SEQS: int = 16
DEFAULT_SHOOTOUT_GEN_PROMPT_LEN: int = 128
DEFAULT_SHOOTOUT_GEN_NEW_TOKENS: int = 128
DEFAULT_RELOAD_TIMEOUT_SEC: float = 30.0
DEFAULT_SHOOTOUT_GEN_STEP_SWEEP: tuple[int, ...] = (4, 8, 16)
DEFAULT_SHOOTOUT_QUAL_SAMPLE_COUNT: int = 3
DEFAULT_SHOOTOUT_QUAL_PROMPT_LEN: int = 48
DEFAULT_SHOOTOUT_QUAL_NEW_TOKENS: int = 64
DEFAULT_SHOOTOUT_RTX5060TI_ANCHOR_TPS: float = 43_480.0
DEFAULT_SHOOTOUT_G4_ANCHOR_TPS: float = 157_600.0
DEFAULT_SHOOTOUT_ANCHOR_BATCH_TOKENS: int = 262_144
DEFAULT_SHOOTOUT_LOG_EVERY_STEPS: int = 10
DEFAULT_SHOOTOUT_AUDIT_MAX_SEQ: int = 128
DEFAULT_SHOOTOUT_AUDIT_BATCH: int = 2
DEFAULT_SHOOTOUT_SMOKE_DENOISE_GRID: tuple[float, ...] = (0.25, 0.75)
DEFAULT_SHOOTOUT_SMOKE_GEN_STEP_SWEEP: tuple[int, ...] = (4, 8)
DEFAULT_SHOOTOUT_OUT_JSON: Path = Path(".cache/block_diffusion_shootout_report.json")
DEFAULT_SHOOTOUT_RELOAD_URL: str = "http://127.0.0.1:8765/api/reload"
DEFAULT_PROVE_IT_3_STAGE1_FRAC: float = 0.60
DEFAULT_PROVE_IT_3_ANNEAL_END_FRAC: float = 0.70
DEFAULT_PROVE_IT_3_AR_CAPTURE_FRAC: float = 0.80
DEFAULT_PROVE_IT_3_T_RANGE: tuple[float, float] = (0.35, 0.85)
ALL_SHOOTOUT_ARMS: tuple[str, ...] = (
    "pure_ar",
    "uniform_random",
    "absorbing_mask",
    "quantum_phase_cptp",
)


@dataclass(frozen=True)
class ShootoutRunOptions:
    """Bundled CLI options keeping every helper `<= 8` args (Rule 2)."""

    arms: tuple[str, ...]
    budget_mode: str
    max_tokens_m: float
    max_wall_min: float
    seq_len: int
    block_size: int
    clean_mask_mode: str
    num_layers: int
    num_registers: int
    subspace_dim: int
    bond_dim: int
    num_attn_heads: int
    macro_schedule: str
    lift_mode: str
    ar_loss_weight: float
    bd_loss_weight: float
    use_nelbo_weight: bool
    batch_tokens: int
    micro_batch_size: int
    synthetic_tokens: int
    certify_10m: bool
    project_8xh100: bool
    sync_webui: bool
    out_json: Path
    run_prefix: str
    seed: int
    device: str
    compile_model: bool = True
    eval_batch_size: int = 0
    reload_url: str = DEFAULT_SHOOTOUT_RELOAD_URL
    prove_it_3: bool = False
    live_logs_dir: Path | None = None
    model_cards_dir: Path | None = None


def _parse_arms(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_SHOOTOUT_ARMS
    items = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    for a in items:
        BlockDiffusionCorruptionArm(a)
    return items


def _sanitize_json_value(val: Any) -> Any:
    """Recursively convert non-finite floats (`NaN`, `Inf`) to `None` for strict RFC-8259 JSON."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _build_arm_model_cfg(arm: str, opts: ShootoutRunOptions) -> BlockDiffusionQuantumConfig:
    is_smoke = opts.synthetic_tokens > 0 or opts.seq_len <= 256
    return BlockDiffusionQuantumConfig(
        num_layers=opts.num_layers,
        num_registers=opts.num_registers,
        qubits_per_register=max(1, int(round(math.log2(max(2, opts.subspace_dim))))),
        subspace_dim=opts.subspace_dim,
        num_phases=opts.num_registers * max(1, int(round(math.log2(max(2, opts.subspace_dim))))),
        bond_dim=opts.bond_dim,
        num_attn_heads=opts.num_attn_heads,
        macro_schedule=opts.macro_schedule,  # type: ignore[arg-type]
        lift_mode=opts.lift_mode,  # type: ignore[arg-type]
        block_size=opts.block_size,
        corruption_arm=BlockDiffusionCorruptionArm(arm),
        clean_mask_mode=opts.clean_mask_mode,  # type: ignore[arg-type]
        t_min=DEFAULT_SHOOTOUT_T_MIN,
        t_max=DEFAULT_SHOOTOUT_T_MAX,
        ar_loss_weight=opts.ar_loss_weight,
        bd_loss_weight=opts.bd_loss_weight,
        use_nelbo_weight=opts.use_nelbo_weight,
        max_seq_len=max(2048, opts.seq_len + DEFAULT_SHOOTOUT_GEN_NEW_TOKENS),
        eval_vocab_chunk_size=4096,
        train_chunk_size=256 if is_smoke else 1024,
        use_online_zipf_ema=True,
        step_sync_zipf_update=True,
    )


def _prepare_val_pack(opts: ShootoutRunOptions, dev: torch.device) -> tuple[Tensor, Tensor]:
    if opts.synthetic_tokens > 0 or not DEFAULT_FINEWEB_VAL_PATH.exists():
        n_tok = max(opts.seq_len * 8 + 16, min(32_768, max(8_192, opts.synthetic_tokens)))
        shard_np = generate_contextual_zipf_shard(num_tokens=n_tok, base_seed=opts.seed + 999)
        t_all = torch.from_numpy(shard_np.astype("int64"))
        n_seqs = max(2, (t_all.numel() - 1) // opts.seq_len)
        span = n_seqs * opts.seq_len
        return t_all[:span].view(n_seqs, opts.seq_len).to(dev), t_all[1 : span + 1].view(n_seqs, opts.seq_len).to(dev)
    from qdlblocks.benchmarks.shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack

    eff_seq = opts.seq_len if 2048 % opts.seq_len == 0 else DEFAULT_SHOOTOUT_SEQ_LEN
    x_rep, y_rep = load_representative_shard0_64k_eval_pack(seq_len=eff_seq)
    return x_rep.to(dev), y_rep.to(dev)


def _resolve_anchor_spec(gpu_name: str) -> HardwareAnchorSpec:
    tps = 0.0
    anchor_cache = _REPO_ROOT / ".cache" / "m2_classical_anchor.json"
    if anchor_cache.exists():
        try:
            raw = json.loads(anchor_cache.read_text(encoding="utf-8"))
            tps = float(raw.get("measured", {}).get("steady_tok_per_s", 0.0))
        except Exception:
            tps = 0.0
    if tps <= 0.0:
        is_g4 = "pro 6000" in gpu_name.lower() or "rtx 6000" in gpu_name.lower()
        tps = DEFAULT_SHOOTOUT_G4_ANCHOR_TPS if is_g4 else DEFAULT_SHOOTOUT_RTX5060TI_ANCHOR_TPS
    return HardwareAnchorSpec(
        gpu_name=gpu_name,
        classical_anchor_tok_per_s=tps,
        classical_anchor_step_ms=round((float(DEFAULT_SHOOTOUT_ANCHOR_BATCH_TOKENS) / max(1.0, tps)) * 1000.0, 2),
        classical_8xh100_speedrun_min=NANOGPT_SPEEDRUN_MINUTES,
        classical_8xh100_anchor_tokens_m=MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
        classical_anchor_flops_per_tok=MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    )


def _attach_8xh100_projection(report: SpeedrunReport) -> None:
    measured = report.measured
    gpu_name = report.gpu_name
    anchor = _resolve_anchor_spec(gpu_name)
    prof_dict = {
        **measured,
        "name": report.model_name,
        "gpu_name": gpu_name,
        "steady_tok_per_s": max(1.0, float(measured.get("steady_tok_per_s") or measured.get("avg_tok_per_s") or 1.0)),
        "uses_fp8": bool(measured.get("uses_fp8", False)),
    }
    profile = model_profile_from_json(prof_dict, model_name=report.model_name, gpu_name=gpu_name)
    tgt_map = {f"ce_{t.target_val_ce:g}": float(t.tokens_m) for t in report.thresholds if t.reached and t.tokens_m}
    report.projected_8xh100 = project_single_gpu_to_8xh100(profile, anchor, target_tokens_m_map=tgt_map)[
        "projected_8xh100"
    ]


def _evaluate_arm_denoising(
    model: BlockDiffusionQuantumGPT,
    val_pack: tuple[Tensor, Tensor],
    opts: ShootoutRunOptions,
) -> dict[str, Any]:
    is_smoke = opts.synthetic_tokens > 0
    n_seqs = 2 if is_smoke else DEFAULT_SHOOTOUT_DENOISE_EVAL_SEQS
    grid = DEFAULT_SHOOTOUT_SMOKE_DENOISE_GRID if is_smoke else DEFAULT_SHOOTOUT_DENOISE_NOISE_GRID
    x_val = val_pack[0][: min(n_seqs, val_pack[0].size(0))]
    return model.eval_denoising_nll(x_val, noise_grid=grid)


def _benchmark_arm_generation(
    model: BlockDiffusionQuantumGPT,
    val_pack: tuple[Tensor, Tensor],
    opts: ShootoutRunOptions,
) -> dict[str, Any]:
    is_smoke = opts.synthetic_tokens > 0
    p_len = min(16 if is_smoke else DEFAULT_SHOOTOUT_GEN_PROMPT_LEN, max(8, val_pack[0].size(1) // 2))
    g_len = min(opts.block_size, 8) if is_smoke else min(DEFAULT_SHOOTOUT_GEN_NEW_TOKENS, max(opts.block_size, 32))
    sweep = DEFAULT_SHOOTOUT_SMOKE_GEN_STEP_SWEEP if is_smoke else DEFAULT_SHOOTOUT_GEN_STEP_SWEEP
    prompt = val_pack[0][:1, :p_len].contiguous()

    if not is_smoke:
        model.generate_ar(prompt, max_new_tokens=min(16, g_len), temperature=0.0)
    _, ar_stats = model.generate_ar(prompt, max_new_tokens=g_len, temperature=0.0)

    par_stats_map: dict[str, Any] = {}
    for s_steps in sweep:
        if not is_smoke:
            model.generate_parallel_blocks(prompt, max_new_tokens=min(opts.block_size, g_len), steps_per_block=s_steps, temperature=0.0)
        _, p_stats = model.generate_parallel_blocks(prompt, max_new_tokens=g_len, steps_per_block=s_steps, temperature=0.0)
        par_stats_map[f"s{s_steps}"] = {
            "tok_per_s": round(p_stats["tok_per_s"], 1),
            "wall_s": round(p_stats["wall_s"], 4),
            "speedup_vs_ar": round(p_stats["tok_per_s"] / max(1.0e-6, ar_stats["tok_per_s"]), 3),
        }
    return {
        "prompt_len": p_len,
        "gen_tokens": g_len,
        "ar_gen_tok_per_s": round(ar_stats["tok_per_s"], 1),
        "ar_gen_wall_s": round(ar_stats["wall_s"], 4),
        "parallel_steps": par_stats_map,
    }


def _sample_qualitative_generations(
    model: BlockDiffusionQuantumGPT,
    val_pack: tuple[Tensor, Tensor],
    opts: ShootoutRunOptions,
) -> list[dict[str, Any]]:
    enc = _get_gpt2_decoder()
    is_smoke = opts.synthetic_tokens > 0
    p_len = min(16 if is_smoke else DEFAULT_SHOOTOUT_QUAL_PROMPT_LEN, max(8, val_pack[0].size(1) // 2))
    g_len = min(opts.block_size, 8) if is_smoke else min(DEFAULT_SHOOTOUT_QUAL_NEW_TOKENS, max(opts.block_size, 16))
    n_samples = min(1 if is_smoke else DEFAULT_SHOOTOUT_QUAL_SAMPLE_COUNT, val_pack[0].size(0))
    samples: list[dict[str, Any]] = []
    for i in range(n_samples):
        prompt = val_pack[0][i : i + 1, :p_len].contiguous()
        ar_ids, _ = model.generate_ar(prompt, max_new_tokens=g_len, temperature=0.8, top_k=40)
        par_ids, _ = model.generate_parallel_blocks(prompt, max_new_tokens=g_len, steps_per_block=8, temperature=0.8)
        ar_cont = ar_ids[0, p_len:].tolist()
        par_cont = par_ids[0, p_len:].tolist()
        samples.append(
            {
                "sample_idx": i,
                "prompt_text": _decode_token_span(enc, prompt[0].tolist())[:240],
                "ar_continuation": _decode_token_span(enc, ar_cont)[:240],
                "parallel_continuation": _decode_token_span(enc, par_cont)[:240],
                "ar_unique_ratio": round(len(set(ar_cont)) / float(max(1, len(ar_cont))), 3),
                "parallel_unique_ratio": round(len(set(par_cont)) / float(max(1, len(par_cont))), 3),
            }
        )
    return samples


def _resolve_eval_batch(opts: ShootoutRunOptions, dev: torch.device) -> int:
    if int(opts.eval_batch_size) > 0:
        return int(opts.eval_batch_size)
    return max(16, int(opts.micro_batch_size)) if dev.type == "cuda" else max(1, int(opts.micro_batch_size))


@torch.no_grad()
def _eval_1l_denoising_t90(model: BlockDiffusionQuantumGPT, val_pack: tuple[Tensor, Tensor], opts: ShootoutRunOptions) -> float:
    from qdlblocks.layers.block_diffusion_blocks import eval_chunked_per_token_nll

    was_train = model.training
    model.eval()
    model.prepare_eval_cache()
    n_seqs = 2 if opts.synthetic_tokens > 0 else DEFAULT_SHOOTOUT_DENOISE_EVAL_SEQS
    x_val = val_pack[0][: min(n_seqs, val_pack[0].size(0))]
    t_tok = torch.full_like(x_val, 0.90, dtype=torch.float32)
    h_1l, _ = model.forward_1l_annealed(x_val, y_ar=None, future_alpha=1.0, fixed_noise_t={"t_tok": t_tok})
    nll_bt, _, valid_bt = eval_chunked_per_token_nll(model.readout, h_1l, x_val)
    res = float(nll_bt[valid_bt].sum().item()) / float(max(1, int(valid_bt.sum().item())))
    if was_train:
        model.train()
    return round(res, 5)


def run_single_arm_shootout(
    arm: str,
    opts: ShootoutRunOptions,
    dev: torch.device,
    arm_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute `SpeedrunHarness` training, denoising eval, throughput benchmark, samples, and `Q4` audit."""
    spec = arm_spec or {}
    eff_arm = str(spec.get("corruption_arm", arm))
    arm_label = str(spec.get("arm_label", arm))
    cfg = _build_arm_model_cfg(eff_arm, opts)
    if "use_nelbo_weight" in spec or "loss_on_all_block_tokens" in spec:
        cfg = BlockDiffusionQuantumConfig(**(
            asdict(cfg)
            | {
                "use_nelbo_weight": bool(spec.get("use_nelbo_weight", cfg.use_nelbo_weight)),
                "loss_on_all_block_tokens": bool(spec.get("loss_on_all_block_tokens", cfg.loss_on_all_block_tokens)),
            }
        ))
    run_key = f"{opts.run_prefix}_{arm_label}"
    eff_compile = bool(opts.compile_model and dev.type == "cuda")
    adapter = BlockDiffusionSpeedrunAdapter(
        name=run_key,
        model_cfg=cfg,
        compile_model=eff_compile,
        prove_it_mode=spec.get("prove_it_mode"),
        init_state_dict=spec.get("init_state_dict"),
        schedule_cfg=spec.get("schedule_cfg"),
    )

    batch_seqs = max(1, int(opts.batch_tokens) // max(1, int(opts.seq_len)))
    eff_batch_tokens = batch_seqs * int(opts.seq_len)
    target_tok = int(round(float(spec.get("max_tokens_m", opts.max_tokens_m)) * 1_000_000.0))
    if opts.budget_mode == "matched_wall_clock" and opts.max_tokens_m <= 0.0:
        target_tok = int(round(DEFAULT_SHOOTOUT_TARGET_CLEAN_TOKENS_M * 1_000_000.0))
    max_tokens = max(eff_batch_tokens, target_tok)
    wall_min = float(spec.get("max_wall_min", opts.max_wall_min))
    max_wall_s = wall_min * 60.0 if (opts.budget_mode == "matched_wall_clock" and wall_min > 0.0) else 0.0
    eval_interval = max(eff_batch_tokens, min(DEFAULT_SHOOTOUT_EVAL_INTERVAL_TOKENS, max_tokens)) if opts.synthetic_tokens > 0 else max(eff_batch_tokens, DEFAULT_SHOOTOUT_EVAL_INTERVAL_TOKENS)
    certify_10m = bool(opts.certify_10m and opts.synthetic_tokens <= 0 and DEFAULT_FINEWEB_VAL_PATH.exists())
    eval_bs = _resolve_eval_batch(opts, dev)

    sp_cfg = SpeedrunConfig(
        run_key=run_key,
        wave_id=DEFAULT_SHOOTOUT_WAVE_ID,
        plan_id=DEFAULT_SHOOTOUT_PLAN_ID,
        hypothesis_intent=f"Track B {arm_label} joint AR+Block-Diffusion vs Pure-AR under {opts.budget_mode}.",
        targets=DEFAULT_SPEEDRUN_TARGETS,
        max_tokens=max_tokens,
        max_wall_s=max_wall_s,
        stop_when_all_targets_reached=False,
        seq_len=int(opts.seq_len),
        batch_tokens=eff_batch_tokens,
        micro_batch_size=max(1, min(batch_seqs, int(opts.micro_batch_size))),
        eval_interval_tokens=eval_interval,
        eval_batch_size=eval_bs,
        log_every_steps=DEFAULT_SHOOTOUT_LOG_EVERY_STEPS,
        certify_official_10m=certify_10m,
        certify_final_policy="always" if certify_10m else "never",
        synthetic_tokens=int(opts.synthetic_tokens),
        seed=int(opts.seed),
        device=str(dev),
        compile_model=eff_compile,
        live_logs_dir=opts.live_logs_dir,
        model_cards_dir=opts.model_cards_dir,
        post_measure_hook=(_attach_8xh100_projection if opts.project_8xh100 else None),
    )
    report = run_speedrun_benchmark(adapter, sp_cfg)
    assert isinstance(adapter.model, BlockDiffusionQuantumGPT)
    model = adapter.model
    val_pack = _prepare_val_pack(opts, dev)

    if report.measured.get("final_official_10m_val_ce") is not None:
        ar_val = {
            "val_ce": float(report.measured["final_official_10m_val_ce"]),
            "top1_acc": float(report.measured.get("final_official_top1_acc") or 0.0),
            "eval_scope": "official_10m",
        }
    elif opts.synthetic_tokens > 0 and report.measured.get("eval_history"):
        last_ev = report.measured["eval_history"][-1]
        ar_val = {
            "val_ce": float(last_ev["rep64k_val_ce"]),
            "top1_acc": 0.0,
            "eval_scope": "rep64k_harness",
        }
    else:
        ar_val = evaluate_qubit_ensemble_rep64k(
            model,
            eval_pack=val_pack,
            seq_len=opts.seq_len,
            batch_size=eval_bs,
            eval_vocab_chunk_size=cfg.eval_vocab_chunk_size,
        )

    denoise_res = _evaluate_arm_denoising(model, val_pack, opts)
    if spec.get("prove_it_mode") == "arm_b_diff_to_ar":
        denoise_res["denoising_1l_t90_nll"] = _eval_1l_denoising_t90(model, val_pack, opts)
    gen_bench = _benchmark_arm_generation(model, val_pack, opts)
    samples = _sample_qualitative_generations(model, val_pack, opts)
    audit_tokens = val_pack[0][: min(DEFAULT_SHOOTOUT_AUDIT_BATCH, val_pack[0].size(0)), : min(DEFAULT_SHOOTOUT_AUDIT_MAX_SEQ, opts.seq_len)]
    ent_tel = audit_model_entanglement_and_impurity(model, audit_tokens, bos_token_id=cfg.bos_token_id)
    zipf_batches = int(model.readout.zipf_tracker.batches_seen.item()) if hasattr(model.readout, "zipf_tracker") else 0

    if isinstance(spec.get("out_capture"), dict):
        sd_cap = adapter.captured_state_dict
        if sd_cap is None:
            raw_m = getattr(model, "_orig_mod", model)
            sd_cap = {k: v.detach().cpu().clone() for k, v in raw_m.state_dict().items()}
            cap_wall_s = float(report.measured["train_wall_s"])
        else:
            cap_wall_s = float(
                adapter.captured_wall_s if adapter.captured_wall_s > 0.0 else 0.80 * float(report.measured["train_wall_s"])
            )
        spec["out_capture"]["state_dict"] = sd_cap
        spec["out_capture"]["captured_wall_s"] = cap_wall_s

    seq_mult = 1 if (eff_arm == "pure_ar" or spec.get("prove_it_mode") == "arm_b_diff_to_ar") else 2
    steady_tps = float(report.measured.get("steady_tok_per_s") or report.measured.get("avg_tok_per_s") or 0.0)
    clean_tok_m = float(report.measured["total_tokens_m"])

    return {
        "arm": arm_label,
        "corruption_arm": eff_arm,
        "run_key": run_key,
        "speedrun_harness_used": True,
        "compile_enabled": eff_compile,
        "compile_summary": adapter.compile_summary,
        "zero_data_peek_verified": bool(report.zero_data_peek_verified),
        "step0_rep64k_ce": float(report.step0_val_ce_65k),
        "steps_done": int(report.measured["total_steps"]),
        "clean_tokens_m": clean_tok_m,
        "effective_seq_tokens_m": round(clean_tok_m * seq_mult, 5),
        "train_wall_s": float(report.measured["train_wall_s"]),
        "steady_clean_tok_per_s": round(steady_tps, 1),
        "steady_effective_tok_per_s": round(steady_tps * seq_mult, 1),
        "peak_vram_mb": float(report.measured["peak_vram_mb"]),
        "zipf_tracker": {"batches_seen": zipf_batches},
        "config": {"num_layers": cfg.num_layers, "num_registers": cfg.num_registers, "subspace_dim": cfg.subspace_dim, "bond_dim": cfg.bond_dim, "block_size": cfg.block_size},
        "ar_val": ar_val,
        "denoising": denoise_res,
        "generation_throughput": gen_bench,
        "entanglement_audit": {
            "quadrant": ent_tel.quadrant,
            "marginal_purity_mean": round(ent_tel.marginal_purity_mean, 4),
            "tebd_chi_eff": round(ent_tel.tebd_chi_eff, 4),
            "axis2_noncommutativity": round(ent_tel.axis2_noncommutativity, 4),
        },
        "qualitative_samples": samples,
        "measured": report.measured,
        "projected_8xh100": report.projected_8xh100,
    }


def _sync_shootout_webui(opts: ShootoutRunOptions) -> None:
    if not opts.sync_webui:
        return
    db = None
    try:
        from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
        from qdlblocks.benchmarks.wave_ingestor import ingest_all_waves_and_verifications

        db = BenchmarkSQLiteDB()
        ingest_all_waves_and_verifications(db=db)
        req = urllib.request.Request(
            str(opts.reload_url),
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=DEFAULT_RELOAD_TIMEOUT_SEC) as resp:
            resp.read()
    except Exception as exc:
        print(f"[warn] WebUI sync skipped: {exc}")
    finally:
        if db is not None:
            db.close()


def run_prove_it_3_suite(opts: ShootoutRunOptions) -> dict[str, Any]:
    """Run Track B Prove It #3 (`Pure AR+Warmup` vs `1xL Diff->AR Anneal` vs `AR->Stage2 Joint`) (`<= 8` args)."""
    dev = torch.device(opts.device)
    arm_a_cap: dict[str, Any] = {}
    arm_a = run_single_arm_shootout(
        "pure_ar",
        opts,
        dev,
        arm_spec={
            "arm_label": "arm_a_ar_warmup",
            "corruption_arm": "pure_ar",
            "prove_it_mode": "arm_a_ar_warmup",
            "schedule_cfg": {"capture_frac": DEFAULT_PROVE_IT_3_AR_CAPTURE_FRAC},
            "out_capture": arm_a_cap,
        },
    )
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    arm_b = run_single_arm_shootout(
        "uniform_random",
        opts,
        dev,
        arm_spec={
            "arm_label": "arm_b_diff_to_ar",
            "corruption_arm": "uniform_random",
            "prove_it_mode": "arm_b_diff_to_ar",
            "schedule_cfg": {
                "stage1_frac": DEFAULT_PROVE_IT_3_STAGE1_FRAC,
                "anneal_end_frac": DEFAULT_PROVE_IT_3_ANNEAL_END_FRAC,
                "t_range": DEFAULT_PROVE_IT_3_T_RANGE,
            },
        },
    )
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    cap_wall_s = float(arm_a_cap.get("captured_wall_s", float(arm_a["train_wall_s"])))
    rem_wall_min = (
        max(1.0e-4, min(float(opts.max_wall_min), float(opts.max_wall_min) - cap_wall_s / 60.0))
        if (opts.budget_mode == "matched_wall_clock" and opts.max_wall_min > 0.0)
        else 0.0
    )
    rem_tok_m = max(1.0e-6, (1.0 - DEFAULT_PROVE_IT_3_AR_CAPTURE_FRAC) * float(opts.max_tokens_m))
    arm_c = run_single_arm_shootout(
        "absorbing_mask",
        opts,
        dev,
        arm_spec={
            "arm_label": "arm_c_ar_to_joint",
            "corruption_arm": "absorbing_mask",
            "prove_it_mode": "arm_c_ar_to_joint",
            "init_state_dict": arm_a_cap["state_dict"],
            "use_nelbo_weight": True,
            "loss_on_all_block_tokens": False,
            "max_wall_min": rem_wall_min,
            "max_tokens_m": rem_tok_m,
        },
    )
    arm_c["stage1_ar_wall_s"] = round(cap_wall_s, 3)
    arm_c["stage2_joint_wall_s"] = float(arm_c["train_wall_s"])
    arm_c["total_wall_s"] = round(cap_wall_s + float(arm_c["train_wall_s"]), 3)
    arm_reports = {"arm_a_ar_warmup": arm_a, "arm_b_diff_to_ar": arm_b, "arm_c_ar_to_joint": arm_c}
    opts_dict = asdict(opts) | {
        "out_json": str(opts.out_json),
        "live_logs_dir": str(opts.live_logs_dir) if opts.live_logs_dir is not None else None,
        "model_cards_dir": str(opts.model_cards_dir) if opts.model_cards_dir is not None else None,
    }
    report = _sanitize_json_value({"plan_id": DEFAULT_SHOOTOUT_PLAN_ID, "mode": "prove_it_3", "options": opts_dict, "arms": arm_reports})
    opts.out_json.parent.mkdir(parents=True, exist_ok=True)
    opts.out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _sync_shootout_webui(opts)
    return report


def run_shootout_suite(opts: ShootoutRunOptions) -> dict[str, Any]:
    """Run all requested Track B arms, write sanitized JSON report, and print Markdown summary table."""
    if opts.prove_it_3:
        return run_prove_it_3_suite(opts)
    dev = torch.device(opts.device)
    arm_reports: dict[str, Any] = {}
    for arm in opts.arms:
        arm_reports[arm] = run_single_arm_shootout(arm, opts, dev)
        gc.collect()
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    proj_map = {arm: rep["projected_8xh100"] for arm, rep in arm_reports.items() if rep.get("projected_8xh100") is not None}
    opts_dict = asdict(opts) | {
        "out_json": str(opts.out_json),
        "live_logs_dir": str(opts.live_logs_dir) if opts.live_logs_dir is not None else None,
        "model_cards_dir": str(opts.model_cards_dir) if opts.model_cards_dir is not None else None,
    }
    raw_report = {
        "plan_id": DEFAULT_SHOOTOUT_PLAN_ID,
        "options": opts_dict,
        "projected_8xh100": proj_map if proj_map else None,
        "arms": arm_reports,
    }
    report = _sanitize_json_value(raw_report)
    opts.out_json.parent.mkdir(parents=True, exist_ok=True)
    opts.out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print("\n### Track B 4-Arm Block-Diffusion Quantum Shootout Summary")
    print("| Arm | Clean Tok (M) | Eff Seq Tok (M) | AR Val CE | Denoising NLL | Denoising NELBO | AR Decode tok/s | Parallel s=8 tok/s (Speedup) | Q4 Quadrant |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm, r in report["arms"].items():
        s8 = r["generation_throughput"]["parallel_steps"].get("s8", {})
        print(
            f"| `{arm}` | `{r['clean_tokens_m']}` | `{r['effective_seq_tokens_m']}` | "
            f"`{r['ar_val']['val_ce']:.4f}` | `{r['denoising']['denoising_nll']}` | `{r['denoising']['denoising_nelbo']}` | "
            f"`{r['generation_throughput']['ar_gen_tok_per_s']}` | `{s8.get('tok_per_s', 0.0)} ({s8.get('speedup_vs_ar', 0.0)}x)` | "
            f"`{r['entanglement_audit']['quadrant']}` |"
        )

    _sync_shootout_webui(opts)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track B 4-Arm DiffusionGemma Block-Diffusion Quantum Shootout.")
    parser.add_argument("--arms", type=str, default="all", help="Comma-separated arms or 'all'.")
    parser.add_argument("--prove-it-3", action="store_true", help="Run 3-arm Diffusion->AR vs AR->Joint vs Pure-AR shootout.")
    parser.add_argument("--budget-mode", type=str, choices=("matched_clean_tokens", "matched_wall_clock"), default="matched_clean_tokens")
    parser.add_argument("--max-tokens-m", type=float, default=DEFAULT_SHOOTOUT_TARGET_CLEAN_TOKENS_M)
    parser.add_argument("--max-wall-min", type=float, default=0.0)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SHOOTOUT_SEQ_LEN)
    parser.add_argument("--block-size", type=int, default=DEFAULT_SHOOTOUT_BLOCK_SIZE)
    parser.add_argument("--clean-mask-mode", type=str, choices=("token_causal", "block_causal"), default="token_causal")
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-registers", type=int, default=16)
    parser.add_argument("--subspace-dim", type=int, default=4)
    parser.add_argument("--bond-dim", type=int, default=2)
    parser.add_argument("--num-attn-heads", type=int, default=8)
    parser.add_argument("--macro-schedule", type=str, default="1:1")
    parser.add_argument("--lift-mode", type=str, choices=("kronecker", "double_phase_stiefel"), default="double_phase_stiefel")
    parser.add_argument("--ar-loss-weight", type=float, default=1.0)
    parser.add_argument("--bd-loss-weight", type=float, default=1.0)
    parser.add_argument("--use-nelbo-weight", action="store_true")
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_SHOOTOUT_CLEAN_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--synthetic-tokens", type=int, default=0)
    parser.add_argument("--no-certify-10m", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--project-8xh100", action="store_true")
    parser.add_argument("--sync-webui", action="store_true")
    parser.add_argument("--reload-url", type=str, default=DEFAULT_SHOOTOUT_RELOAD_URL)
    parser.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=DEFAULT_SHOOTOUT_OUT_JSON)
    parser.add_argument("--run-prefix", type=str, default="w94_bd_shootout")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    opts = ShootoutRunOptions(
        arms=_parse_arms(args.arms),
        budget_mode=str(args.budget_mode),
        max_tokens_m=float(args.max_tokens_m),
        max_wall_min=float(args.max_wall_min),
        seq_len=int(args.seq_len),
        block_size=int(args.block_size),
        clean_mask_mode=str(args.clean_mask_mode),
        num_layers=int(args.num_layers),
        num_registers=int(args.num_registers),
        subspace_dim=int(args.subspace_dim),
        bond_dim=int(args.bond_dim),
        num_attn_heads=int(args.num_attn_heads),
        macro_schedule=str(args.macro_schedule),
        lift_mode=str(args.lift_mode),
        ar_loss_weight=float(args.ar_loss_weight),
        bd_loss_weight=float(args.bd_loss_weight),
        use_nelbo_weight=bool(args.use_nelbo_weight),
        batch_tokens=int(args.batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        synthetic_tokens=int(args.synthetic_tokens),
        certify_10m=not bool(args.no_certify_10m),
        project_8xh100=bool(args.project_8xh100),
        sync_webui=bool(args.sync_webui),
        out_json=Path(args.json_out),
        run_prefix=str(args.run_prefix),
        seed=int(args.seed),
        device=str(args.device),
        compile_model=not bool(args.no_compile),
        eval_batch_size=int(args.eval_batch_size),
        reload_url=str(args.reload_url),
        prove_it_3=bool(args.prove_it_3),
    )
    run_shootout_suite(opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
