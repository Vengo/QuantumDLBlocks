#!/usr/bin/env python3
"""Track A Looped Quantum Transformer Speedrun & Controlled Ablation Runner (`Wave 92` / `Plan 113`).

Executes Stage 1 (Controlled Iso-Param & Iso-Wall-Clock Shootout) and Stage 2 (Long-Horizon
Official FineWeb Speedrun Pursuit) across unlooped baselines (`arm0`, `arm1`) and `LoopedQubitEnsembleGPT`
fixed/adaptive arms (`arm2`..`arm6`) using M2's `SpeedrunHarness` & `Roofline8xH100Projector`.

Accepts both `--json-out` and `--out-json` (required by `scripts/colab_fleet.py`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import sys
import urllib.request
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.entanglement_impurity_auditor import audit_model_entanglement_and_impurity  # noqa: E402
from qdlblocks.benchmarks.fleet_specs import NANOGPT_SPEEDRUN_MINUTES  # noqa: E402
from qdlblocks.benchmarks.model_card import resolve_data_dir  # noqa: E402
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
    MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    HardwareAnchorSpec,
    ProfileRunConfig,
    model_profile_from_json,
    profile_model_on_reference_gpu,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.speedrun_adapters import (  # noqa: E402
    LoopedQubitEnsembleSpeedrunAdapter,
    QubitEnsembleSpeedrunAdapter,
    load_rep64k_or_synthetic_pack,
)
from qdlblocks.benchmarks.speedrun_harness import (  # noqa: E402
    DEFAULT_SPEEDRUN_BATCH_TOKENS,
    DEFAULT_SPEEDRUN_SEQ_LEN,
    DEFAULT_SPEEDRUN_TARGETS,
    SpeedrunConfig,
    SpeedrunReport,
    run_speedrun_benchmark,
)
from qdlblocks.models.looped_qubit_ensemble_gpt import LoopedQubitEnsembleConfig  # noqa: E402
from qdlblocks.models.qubit_ensemble_entangled_gpt import QubitEnsembleModelConfig  # noqa: E402
from qdlblocks.layers.looped_curriculum import build_prove_it_2_curriculum  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_113.md §2.2 & §3
# ==============================================================================
DEFAULT_LOOPED_MAX_TOKENS_M: float = 16.384
DEFAULT_STAGE2_MAX_TOKENS_M: float = 120.0
DEFAULT_LOOPED_EVAL_INTERVAL_M: float = 2.048
DEFAULT_LOOPED_MICRO_BATCH: int = 0
DEFAULT_LOOPED_EVAL_BATCH: int = 0
AUTO_MICRO_BATCH_G4_80GIB: int = 8
AUTO_MICRO_BATCH_44GIB: int = 4
AUTO_MICRO_BATCH_22GIB: int = 2
AUTO_MICRO_BATCH_12GIB: int = 1
AUTO_MICRO_BATCH_2048_44GIB: int = 2
AUTO_MICRO_BATCH_2048_22GIB: int = 1
AUTO_MICRO_BATCH_2048_12GIB: int = 1
AUTO_EVAL_BATCH_G4_80GIB: int = 16
AUTO_EVAL_BATCH_44GIB: int = 8
AUTO_EVAL_BATCH_22GIB: int = 4
AUTO_EVAL_BATCH_12GIB: int = 2
AUTO_EVAL_BATCH_ADAPTIVE_12GIB: int = 1
DEFAULT_RTX5060TI_ANCHOR_TPS: float = 43_480.0
DEFAULT_G4_ANCHOR_TPS: float = 157_600.0
DEFAULT_ANCHOR_BATCH_TOKENS: int = 262_144
CPU_TINY_SMOKE_SEQ_LEN_MAX: int = 128
AUDIT_DIAG_MAX_SEQ_LEN: int = 256
AUDIT_DIAG_BATCH_SIZE: int = 2
DEFAULT_RELOAD_TIMEOUT_SEC: float = 30.0

STAGE1_ARM_KEYS: tuple[str, ...] = (
    "arm0_unlooped_11l",
    "arm1_unlooped_5l_isoparam",
    "arm2_fixed_k2",
    "arm3_fixed_k3",
    "arm3b_fixed_k3_1_1",
    "arm3c_fixed_k3_concat",
    "arm4_fixed_k4",
    "arm4b_fixed_k3_shared_kv",
    "arm5_adaptive_ouro_k4",
    "arm6_adaptive_mor_k4",
    "arm7_curriculum_k124_w64_512_full",
)
STAGE2_ARM_KEYS: tuple[str, ...] = (
    "arm0_unlooped_11l",
    "arm3_fixed_k3",
    "arm5_adaptive_ouro_k4",
    "arm6_adaptive_mor_k4",
    "arm7_curriculum_k124_w64_512_full",
)


@dataclass(frozen=True)
class LoopedCliConfig:
    """Frozen CLI configuration for `scripts/run_looped_quantum_speedrun.py` (`<= 8` args/fn)."""

    arms: str = "auto"
    stage: str = "stage1_iso_shootout"
    seq_len: int = DEFAULT_SPEEDRUN_SEQ_LEN
    batch_tokens: int = DEFAULT_SPEEDRUN_BATCH_TOKENS
    micro_batch_size: int = DEFAULT_LOOPED_MICRO_BATCH
    eval_batch_size: int = DEFAULT_LOOPED_EVAL_BATCH
    max_tokens_m: float = 0.0
    max_wall_min: float = 0.0
    eval_interval_m: float = DEFAULT_LOOPED_EVAL_INTERVAL_M
    targets: str = ",".join(str(t) for t in DEFAULT_SPEEDRUN_TARGETS)
    anchor_tok_per_s: float = 0.0
    project_8xh100: bool = False
    profile_only: bool = False
    loop_diag_only: bool = False
    synthetic_tokens: int = 0
    certify_10m: bool = True
    compile_model: bool = True
    tiny: bool = False
    run_key_prefix: str = "w92_m3"
    device: str = "auto"
    sync_webui: bool = False
    reload_url: str = "http://127.0.0.1:8765/api/reload"
    out_json: str = ".cache/w92_m3_looped_speedrun_report.json"


class _TrackALoopedAdapter(LoopedQubitEnsembleSpeedrunAdapter):
    """`LoopedQubitEnsembleSpeedrunAdapter` alias (phase wrapping + Zipf updates handled in base)."""



def _resolve_device(device_str: str) -> str:
    if device_str == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_str


def _parse_targets(csv_str: str) -> tuple[float, ...]:
    vals = [float(x.strip()) for x in csv_str.split(",") if x.strip()]
    return tuple(vals) if vals else DEFAULT_SPEEDRUN_TARGETS


def _resolve_arm_keys(cfg: LoopedCliConfig) -> tuple[str, ...]:
    raw = cfg.arms.strip()
    if raw in ("", "auto"):
        return STAGE2_ARM_KEYS if cfg.stage == "stage2_long_horizon" else STAGE1_ARM_KEYS
    if raw in ("all", "stage1"):
        return STAGE1_ARM_KEYS
    if raw == "stage2":
        return STAGE2_ARM_KEYS
    return tuple(k.strip() for k in raw.split(",") if k.strip())


def _shared_unlooped_kw(seq_len: int, tiny: bool) -> dict[str, Any]:
    if tiny:
        return {
            "vocab_size": 50304, "valid_vocab_size": 50257, "bos_token_id": 50256, "num_phases": 16,
            "num_registers": 8, "qubits_per_register": 2, "subspace_dim": 4, "bond_dim": 2,
            "num_attn_heads": 2, "window_size": min(32, seq_len), "num_prototypes": 32,
            "rays_per_register": 4, "eval_vocab_chunk_size": 4096, "train_chunk_size": 128,
            "max_seq_len": max(128, seq_len), "macro_schedule": "1:2", "lift_mode": "kronecker",
            "pairing_mode": "born_butterfly", "readout_mode": "coupled_proto", "readout_norm_mode": "free_004",
            "qkv_proj_mode": "unconstrained_split", "use_channel_mlp": True, "channel_mlp_mode": "v8_active",
            "use_xsa": True, "use_copy_gate": True, "use_psi0_highway": True, "use_bigram_smear": True,
            "ve_mode": "continuous_bottleneck", "num_ve_banks": 1, "cond_inject_purity_ceil": 0.0,
        }
    return {
        "macro_schedule": "1:2", "lift_mode": "kronecker", "pairing_mode": "born_butterfly",
        "readout_mode": "coupled_proto", "readout_norm_mode": "free_004", "multi_fiber_readout": True,
        "use_coincidence_gate": True, "log_gain_min": -1.0, "step_sync_zipf_update": True,
        "center_unigram_prior": True, "num_prototypes": 256, "proto_log_tau_max": 5.0,
        "qkv_proj_mode": "unconstrained_split", "num_registers": 24, "qubits_per_register": 4,
        "subspace_dim": 16, "num_phases": 96, "rays_per_register": 16, "bond_dim": 2,
        "num_attn_heads": 12, "window_size": 512, "cond_window_pattern": "hybrid_3_1",
        "cond_schur_mode": "light", "use_channel_mlp": True, "mlp_expansion": 2.0,
        "channel_mlp_mode": "v8_active", "channel_mlp_placement": "conditioning_only",
        "tebd_bridge_theta": 1.05, "tebd_bridge_theta_min": 0.85, "freeze_tebd_bridge": True,
        "use_xsa": True, "cond_vac_init": 0.10, "cond_inject_eta_max": 0.72, "cond_inject_purity_ceil": 0.0,
        "use_bigram_smear": True, "ve_mode": "continuous_bottleneck", "ve_bottleneck_dim": 128,
        "shared_ve_banks": True, "num_ve_banks": 2, "use_ve_proj": True, "use_copy_gate": True,
        "use_psi0_highway": True, "max_seq_len": max(1024, seq_len),
    }


def _shared_looped_kw(seq_len: int, tiny: bool) -> dict[str, Any]:
    if tiny:
        return {
            "vocab_size": 50304, "valid_vocab_size": 50257, "bos_token_id": 50256, "num_phases": 16,
            "num_registers": 8, "qubits_per_register": 2, "subspace_dim": 4, "bond_dim": 2,
            "num_attn_heads": 2, "window_size": min(32, seq_len), "num_prototypes": 32,
            "rays_per_register": 4, "eval_vocab_chunk_size": 4096, "train_chunk_size": 128,
            "max_seq_len": max(128, seq_len), "macro_schedule": "1:2", "num_ve_banks": 1,
        }
    return {"max_seq_len": max(1024, seq_len)}


def build_arm_adapter(arm_id: str, cfg: LoopedCliConfig, dev_str: str) -> Any:
    """Resolve arm specification into a `SpeedrunModelAdapter` (`<= 8` args)."""
    use_tiny = bool(cfg.tiny) or (dev_str == "cpu" and cfg.synthetic_tokens > 0 and cfg.seq_len <= CPU_TINY_SMOKE_SEQ_LEN_MAX)
    u_kw = _shared_unlooped_kw(cfg.seq_len, use_tiny)
    l_kw = _shared_looped_kw(cfg.seq_len, use_tiny)

    if arm_id == "arm0_unlooped_11l":
        return QubitEnsembleSpeedrunAdapter(name=arm_id, model_cfg=QubitEnsembleModelConfig(num_layers=11, **u_kw))
    if arm_id == "arm1_unlooped_5l_isoparam":
        return QubitEnsembleSpeedrunAdapter(name=arm_id, model_cfg=QubitEnsembleModelConfig(num_layers=5, **u_kw))

    loop_specs: dict[str, dict[str, Any]] = {
        "arm2_fixed_k2": {"num_loops": 2, "loop_mode": "fixed"},
        "arm3_fixed_k3": {"num_loops": 3, "loop_mode": "fixed"},
        "arm3b_fixed_k3_1_1": {"num_loops": 3, "loop_mode": "fixed", "macro_schedule": "1:1", "core_layers": 2},
        "arm3c_fixed_k3_concat": {"num_loops": 3, "loop_mode": "fixed", "injection_mode": "isometric_concat"},
        "arm4_fixed_k4": {"num_loops": 4, "loop_mode": "fixed"},
        "arm4b_fixed_k3_shared_kv": {"num_loops": 3, "loop_mode": "fixed", "kv_mode": "shared_prefix"},
        "arm5_adaptive_ouro_k4": {"num_loops": 4, "loop_mode": "adaptive_ouro", "ouro_kl_beta": 0.05},
        "arm6_adaptive_mor_k4": {"num_loops": 4, "loop_mode": "adaptive_mor"},
        "arm7_curriculum_k124_w64_512_full": {"num_loops": 4, "loop_mode": "fixed"},
        "arm7b_curriculum_shared_kv": {"num_loops": 4, "loop_mode": "fixed", "kv_mode": "shared_prefix"},
    }
    if arm_id not in loop_specs:
        raise ValueError(f"Unknown Track A arm_id: {arm_id!r}")
    spec = dict(loop_specs[arm_id])
    if (not use_tiny) and spec.get("loop_mode") in ("adaptive_ouro", "adaptive_mor"):
        spec["enable_eval_compaction"] = False
    curriculum = build_prove_it_2_curriculum() if arm_id.startswith("arm7") else None
    m_cfg = LoopedQubitEnsembleConfig(**l_kw, **spec)
    return _TrackALoopedAdapter(
        name=arm_id, model_cfg=m_cfg, compile_model=bool(cfg.compile_model), curriculum_schedule=curriculum
    )


def _resolve_effective_micro_batch_size(cfg: LoopedCliConfig, dev: torch.device) -> int:
    """Size `micro_batch_size` cleanly to available GPU VRAM when `--micro-batch-size 0` (`auto`)."""
    batch_seqs = max(1, int(cfg.batch_tokens) // max(1, int(cfg.seq_len)))
    if int(cfg.micro_batch_size) > 0:
        mb = min(batch_seqs, int(cfg.micro_batch_size))
        if dev.type == "cuda" and cfg.seq_len >= 2048 and torch.cuda.get_device_properties(dev).total_memory < 24 * 1024**3:
            return min(mb, AUTO_MICRO_BATCH_2048_12GIB)
        return max(1, mb)
    if dev.type != "cuda":
        return min(batch_seqs, AUTO_MICRO_BATCH_12GIB)
    vram_gib = float(torch.cuda.get_device_properties(dev).total_memory) / float(1024**3)
    if int(cfg.seq_len) >= 2048:
        if vram_gib >= 80.0:
            cap = AUTO_MICRO_BATCH_44GIB
        elif vram_gib >= 44.0:
            cap = AUTO_MICRO_BATCH_2048_44GIB
        elif vram_gib >= 22.0:
            cap = AUTO_MICRO_BATCH_2048_22GIB
        else:
            cap = AUTO_MICRO_BATCH_2048_12GIB
    else:
        if vram_gib >= 80.0:
            cap = AUTO_MICRO_BATCH_G4_80GIB
        elif vram_gib >= 44.0:
            cap = AUTO_MICRO_BATCH_44GIB
        elif vram_gib >= 22.0:
            cap = AUTO_MICRO_BATCH_22GIB
        else:
            cap = AUTO_MICRO_BATCH_12GIB
    return max(1, min(batch_seqs, cap))


def _resolve_effective_eval_batch_size(
    cfg: LoopedCliConfig,
    dev: torch.device,
    loop_mode: str = "fixed",
    arm_id: str = "",
) -> int:
    """Size `eval_batch_size` cleanly to available GPU VRAM when `--eval-batch-size 0` (`auto`)."""
    if int(cfg.eval_batch_size) > 0:
        return max(1, int(cfg.eval_batch_size))
    if dev.type != "cuda":
        return AUTO_EVAL_BATCH_G4_80GIB
    vram_gib = float(torch.cuda.get_device_properties(dev).total_memory) / float(1024**3)
    is_adaptive = (loop_mode in ("adaptive_ouro", "adaptive_mor")) or ("adaptive_" in arm_id)
    if vram_gib >= 80.0:
        cap = AUTO_EVAL_BATCH_G4_80GIB
    elif vram_gib >= 44.0:
        cap = AUTO_EVAL_BATCH_44GIB
    elif vram_gib >= 22.0:
        cap = AUTO_EVAL_BATCH_22GIB
    elif vram_gib >= 20.0:
        cap = AUTO_EVAL_BATCH_12GIB
    else:
        cap = AUTO_EVAL_BATCH_ADAPTIVE_12GIB if is_adaptive else AUTO_EVAL_BATCH_12GIB
    return max(1, cap // (2 if int(cfg.seq_len) >= 2048 else 1))


def _resolve_anchor_spec(anchor_tps: float, gpu_name: str) -> HardwareAnchorSpec:
    tps = float(anchor_tps)
    if tps <= 0.0:
        anchor_cache = REPO_ROOT / ".cache" / "m2_classical_anchor.json"
        if anchor_cache.exists():
            try:
                raw = json.loads(anchor_cache.read_text(encoding="utf-8"))
                tps = float(raw.get("measured", {}).get("steady_tok_per_s", 0.0))
            except Exception:
                tps = 0.0
    if tps <= 0.0:
        is_g4 = "pro 6000" in gpu_name.lower() or "rtx 6000" in gpu_name.lower()
        tps = DEFAULT_G4_ANCHOR_TPS if is_g4 else DEFAULT_RTX5060TI_ANCHOR_TPS
    return HardwareAnchorSpec(
        gpu_name=gpu_name,
        classical_anchor_tok_per_s=tps,
        classical_anchor_step_ms=round((float(DEFAULT_ANCHOR_BATCH_TOKENS) / max(1.0, tps)) * 1000.0, 2),
        classical_8xh100_speedrun_min=NANOGPT_SPEEDRUN_MINUTES,
        classical_8xh100_anchor_tokens_m=MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
        classical_anchor_flops_per_tok=MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    )


def _attach_projection(report: SpeedrunReport, anchor_tps: float, num_eff_layers: int) -> None:
    measured = report.measured
    gpu_name = report.gpu_name
    anchor = _resolve_anchor_spec(anchor_tps, gpu_name)
    prof_dict = {
        **measured,
        "name": report.model_name,
        "gpu_name": gpu_name,
        "steady_tok_per_s": max(1.0, float(measured["steady_tok_per_s"] or measured["avg_tok_per_s"])),
        "num_layers": max(1, int(num_eff_layers)),
        "uses_fp8": bool(measured.get("uses_fp8", False)),
    }
    profile = model_profile_from_json(prof_dict, model_name=report.model_name, gpu_name=gpu_name)
    tgt_map = {f"ce_{t.target_val_ce:g}": float(t.tokens_m) for t in report.thresholds if t.reached and t.tokens_m}
    report.projected_8xh100 = project_single_gpu_to_8xh100(profile, anchor, target_tokens_m_map=tgt_map)["projected_8xh100"]


@torch.no_grad()
def _run_post_eval_audits(adapter: Any, val_pack: tuple[torch.Tensor, torch.Tensor], seq_len: int) -> tuple[dict[str, Any], float]:
    """Run eval-only loop/Q4 diagnostics and lossless `int8` reload parity check (`<= 8` args)."""
    model = getattr(adapter, "model", None)
    if model is None:
        return {}, 0.0
    raw_m = getattr(model, "_orig_mod", model)
    dev = adapter.device
    t_diag = min(AUDIT_DIAG_MAX_SEQ_LEN, int(seq_len), int(val_pack[0].size(1)))
    b_diag = min(AUDIT_DIAG_BATCH_SIZE, int(val_pack[0].size(0)))
    v_eff = int(getattr(getattr(raw_m, "cfg", None), "valid_vocab_size", 50257))
    audit_idx = val_pack[0][:b_diag, :t_diag].to(device=dev, dtype=torch.long).clamp(0, v_eff - 1)

    if hasattr(raw_m, "compute_loop_diagnostics"):
        diag = raw_m.compute_loop_diagnostics(audit_idx)
    else:
        tel = audit_model_entanglement_and_impurity(raw_m, audit_idx, bos_token_id=int(getattr(raw_m, "bos_token_id", 50256)))
        diag = {
            "per_loop": [{
                "loop_idx": 1, "marginal_purity_mean": tel.marginal_purity_mean, "tebd_chi_eff": tel.tebd_chi_eff,
                "shared_entropy_fraction": tel.shared_entropy_fraction, "axis2_noncommutativity": tel.axis2_noncommutativity,
                "quadrant": tel.quadrant,
            }],
            "expected_loops": float(getattr(getattr(raw_m, "cfg", None), "num_layers", 1)),
        }

    int8_delta = 0.0
    if hasattr(raw_m, "export_int8_phases") and hasattr(raw_m, "prepare_eval_cache"):
        raw_m.prepare_eval_cache()
        ce_before = float(adapter.eval_rep64k(val_pack))
        exported = raw_m.export_int8_phases()
        if hasattr(raw_m, "load_int8_phases_"):
            raw_m.load_int8_phases_(exported)
        else:
            raw_m.read_in.phase_table.load_int8_(exported["read_in"])
        raw_m.prepare_eval_cache()
        ce_after = float(adapter.eval_rep64k(val_pack))
        int8_delta = round(abs(ce_before - ce_after), 8)
    return diag, int8_delta


def run_single_arm(arm_id: str, cfg: LoopedCliConfig, dev_str: str) -> dict[str, Any]:
    """Execute profile/diag/speedrun for one Track A arm (`<= 8` args)."""
    adapter = build_arm_adapter(arm_id, cfg, dev_str)
    dev = torch.device(dev_str)
    loop_mode = str(getattr(getattr(adapter, "model_cfg", None), "loop_mode", "fixed"))
    eff_mb = _resolve_effective_micro_batch_size(cfg, dev)
    eff_eb = _resolve_effective_eval_batch_size(cfg, dev, loop_mode=loop_mode, arm_id=arm_id)
    max_tok_m = float(cfg.max_tokens_m) if cfg.max_tokens_m > 0.0 else (DEFAULT_STAGE2_MAX_TOKENS_M if cfg.stage == "stage2_long_horizon" else DEFAULT_LOOPED_MAX_TOKENS_M)
    val_pack = load_rep64k_or_synthetic_pack(cfg.seq_len, cfg.synthetic_tokens)

    if cfg.profile_only or cfg.loop_diag_only:
        model = adapter.build_fresh_model(dev)
        compile_summary: dict[str, Any] | None = None
        if cfg.profile_only and cfg.compile_model and dev.type == "cuda" and hasattr(model, "enable_compiled_blocks"):
            compile_summary = model.enable_compiled_blocks(dynamic=False)  # type: ignore[operator]
        out: dict[str, Any] = {
            "arm_id": arm_id,
            "model_summary": adapter.model_summary,
            "compile_enabled": bool(compile_summary is not None),
            "compile_summary": compile_summary,
        }
        if cfg.profile_only:
            prof = profile_model_on_reference_gpu(
                model,
                ProfileRunConfig(model_name=arm_id, seq_len=cfg.seq_len, micro_batch_size=eff_mb, batch_tokens=cfg.batch_tokens, warmup_steps=3, measure_steps=8),
            )
            anchor = _resolve_anchor_spec(cfg.anchor_tok_per_s, prof.gpu_name)
            out["measured"] = {
                "gpu_name": prof.gpu_name,
                "steady_tok_per_s": prof.steady_tok_per_s,
                "step_time_ms": prof.step_time_ms,
                "peak_vram_mib": prof.peak_vram_mib,
                "achieved_tflops_per_s": prof.achieved_tflops_per_s,
                "mfu_ref": prof.mfu_ref,
                "micro_batch_size": prof.micro_batch_size,
                "grad_accum": prof.grad_accum,
                "fwd_bwd_flops": prof.fwd_bwd_flops,
                "regime": prof.regime,
            }
            if cfg.project_8xh100:
                out["projected_8xh100"] = project_single_gpu_to_8xh100(prof, anchor)["projected_8xh100"]
        if cfg.loop_diag_only:
            diag, i8_d = _run_post_eval_audits(adapter, val_pack, cfg.seq_len)
            out["loop_diagnostics"] = diag
            out["int8_reload_delta"] = i8_d
        return out

    run_key = f"{cfg.run_key_prefix}_{arm_id}"

    def _post_measure(report: SpeedrunReport) -> None:
        diag, int8_delta = _run_post_eval_audits(adapter, val_pack, cfg.seq_len)
        report.measured["loop_diagnostics"] = diag
        report.measured["int8_reload_delta"] = int8_delta
        report.measured["compile_enabled"] = bool(cfg.compile_model and dev_str == "cuda")
        if getattr(adapter, "compile_summary", None) is not None:
            report.measured["compile_summary"] = adapter.compile_summary
        if getattr(adapter, "curriculum_transitions", None):
            report.measured["curriculum_transitions"] = list(adapter.curriculum_transitions)
        if cfg.project_8xh100:
            raw_m = getattr(adapter.model, "_orig_mod", adapter.model)
            m_cfg = getattr(raw_m, "cfg", None)
            eff_l = getattr(m_cfg, "physical_depth", None) or getattr(m_cfg, "num_layers", 10)
            _attach_projection(report, cfg.anchor_tok_per_s, int(eff_l))

    data_dir = resolve_data_dir()
    sp_cfg = SpeedrunConfig(
        run_key=run_key, wave_id="W92", plan_id="EXPERIMENT_PLAN_113",
        hypothesis_intent=f"Track A Looped QLM speedrun arm {arm_id} ({cfg.stage}).",
        targets=_parse_targets(cfg.targets), max_tokens=max(int(cfg.batch_tokens), int(round(max_tok_m * 1.0e6))),
        max_wall_s=float(cfg.max_wall_min) * 60.0, seq_len=int(cfg.seq_len), batch_tokens=int(cfg.batch_tokens),
        micro_batch_size=max(1, eff_mb), eval_interval_tokens=max(int(cfg.batch_tokens), int(round(float(cfg.eval_interval_m) * 1.0e6))),
        eval_batch_size=max(1, eff_eb), certify_official_10m=bool(cfg.certify_10m and cfg.synthetic_tokens <= 0),
        synthetic_tokens=int(cfg.synthetic_tokens), device=dev_str, compile_model=bool(cfg.compile_model and dev_str == "cuda"),
        live_logs_dir=data_dir / "live_logs", model_cards_dir=data_dir / "model_cards", post_measure_hook=_post_measure,
    )
    report = run_speedrun_benchmark(adapter, sp_cfg)
    return report.to_dict()


def format_arm_summary_table(results: list[dict[str, Any]]) -> str:
    """Render Track A Markdown comparison table."""
    lines = [
        "\n### Track A Looped Quantum Transformer Speedrun Summary",
        "| Arm | GPU | Steady tok/s | K_eff | <4.5 (min / M) | <4.0 (min / M) | <3.5 (min / M) | Best Val CE | IsoErr | Max Pair Fid | int8 Delta |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if "thresholds" not in r:
            continue
        m = r["measured"]
        ld = m.get("loop_diagnostics") or {}
        by_t = {round(float(t["target_val_ce"]), 2): t for t in r.get("thresholds", [])}
        fmt = lambda tgt: (
            f"{by_t[round(tgt,2)]['train_wall_min']:.2f}m/{by_t[round(tgt,2)]['tokens_m']:.1f}M"
            if round(tgt, 2) in by_t and by_t[round(tgt, 2)]["reached"]
            else f"unreached({by_t[round(tgt,2)]['best_achieved_val_ce']:.3f})" if round(tgt, 2) in by_t else "-"
        )
        best_ce = m.get("best_official_10m_val_ce") or m.get("best_rep64k_val_ce", 0.0)
        lines.append(
            f"| `{r['model_name']}` | `{r['gpu_name']}` | `{m['steady_tok_per_s']:,.1f}` | `{ld.get('expected_loops', '-')}` | "
            f"{fmt(4.5)} | {fmt(4.0)} | {fmt(3.5)} | `{best_ce:.4f}` | `{ld.get('iso_err', '-')}` | "
            f"`{ld.get('max_pairwise_token_fidelity', '-')}` | `{m.get('int8_reload_delta', 0.0)}` |"
        )
    return "\n".join(lines)


def _sync_webui(reload_url: str = "http://127.0.0.1:8765/api/reload") -> None:
    db = None
    try:
        from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
        from qdlblocks.benchmarks.wave_ingestor import ingest_all_waves_and_verifications

        db = BenchmarkSQLiteDB()
        ingest_all_waves_and_verifications(db=db)
        req = urllib.request.Request(
            str(reload_url), data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=DEFAULT_RELOAD_TIMEOUT_SEC) as resp:
            resp.read()
    except Exception:
        pass
    finally:
        if db is not None:
            db.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Track A Looped Quantum Transformer Speedruns (Plan 113).")
    p.add_argument("--arms", type=str, default="auto")
    p.add_argument("--stage", choices=("profile", "stage1_iso_shootout", "stage2_long_horizon", "single"), default="stage1_iso_shootout")
    p.add_argument("--seq-len", type=int, default=DEFAULT_SPEEDRUN_SEQ_LEN)
    p.add_argument("--batch-tokens", type=int, default=DEFAULT_SPEEDRUN_BATCH_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=DEFAULT_LOOPED_MICRO_BATCH)
    p.add_argument("--eval-batch-size", type=int, default=DEFAULT_LOOPED_EVAL_BATCH)
    p.add_argument("--max-tokens-m", type=float, default=0.0)
    p.add_argument("--max-wall-min", type=float, default=0.0)
    p.add_argument("--eval-interval-m", type=float, default=DEFAULT_LOOPED_EVAL_INTERVAL_M)
    p.add_argument("--targets", type=str, default="4.5,4.0,3.5,3.28")
    p.add_argument("--anchor-tok-per-s", type=float, default=0.0)
    p.add_argument("--project-8xh100", action="store_true")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--loop-diag-only", action="store_true")
    p.add_argument("--synthetic-tokens", type=int, default=0)
    p.add_argument("--no-certify-10m", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--run-key-prefix", type=str, default="w92_m3")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--sync-webui", action="store_true")
    p.add_argument("--reload-url", type=str, default="http://127.0.0.1:8765/api/reload")
    p.add_argument("--json-out", "--out-json", dest="out_json", type=str, default=".cache/w92_m3_looped_speedrun_report.json")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_arg_parser().parse_args(argv)
    cfg = LoopedCliConfig(
        arms=ns.arms, stage=ns.stage, seq_len=ns.seq_len, batch_tokens=ns.batch_tokens,
        micro_batch_size=ns.micro_batch_size, eval_batch_size=ns.eval_batch_size, max_tokens_m=ns.max_tokens_m,
        max_wall_min=ns.max_wall_min, eval_interval_m=ns.eval_interval_m, targets=ns.targets,
        anchor_tok_per_s=ns.anchor_tok_per_s, project_8xh100=bool(ns.project_8xh100),
        profile_only=bool(ns.profile_only), loop_diag_only=bool(ns.loop_diag_only),
        synthetic_tokens=ns.synthetic_tokens, certify_10m=not bool(ns.no_certify_10m),
        compile_model=not bool(ns.no_compile), tiny=bool(ns.tiny), run_key_prefix=ns.run_key_prefix,
        device=ns.device, sync_webui=bool(ns.sync_webui), reload_url=str(ns.reload_url), out_json=ns.out_json,
    )
    dev_str = _resolve_device(cfg.device)
    arm_keys = _resolve_arm_keys(cfg)
    results: list[dict[str, Any]] = []
    for arm_id in arm_keys:
        results.append(run_single_arm(arm_id, cfg, dev_str))
        gc.collect()
        if dev_str == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary_md = format_arm_summary_table(results)
    print(summary_md)

    out_p = Path(cfg.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "wave_id": "W92",
        "plan_id": "EXPERIMENT_PLAN_113",
        "stage": cfg.stage,
        "completed": True,
        "runs": results,
        "summary_markdown": summary_md,
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if cfg.sync_webui:
        _sync_webui(cfg.reload_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
