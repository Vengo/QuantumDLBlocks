#!/usr/bin/env python3
"""Standardized FineWeb Wall-Clock Speedrun Suite Runner (`Milestone M2` / `F4`–`F7`).

Executes zero-data-peek FineWeb speedrun benchmarks across classical and quantum model families:
- `--suite classical_anchor`: `CompiledLeaderboardClassicalGPT` (`12L d=768`)
- `--suite baselines`: `classical_modded_anchor`, `w91_qubit_ensemble_10l`,
  `w88_w85_ketflow_quantum`, `w90a_q1_unitary_born`, and optional `parseval_mup_coldstart`
- `--suite looped`: M3 `LoopedQubitEnsembleGPT` (lazy-imported; cleanly skipped if absent)
- `--suite diffusion`: M4 `BlockDiffusionQuantumGPT` (lazy-imported; cleanly skipped if absent)

Accepts both `--json-out` and `--out-json` (required by `scripts/colab_fleet.py`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import urllib.request
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.fleet_specs import NANOGPT_SPEEDRUN_MINUTES  # noqa: E402
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
    MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    HardwareAnchorSpec,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.speedrun_adapters import (  # noqa: E402
    BlockDiffusionSpeedrunAdapter,
    ClassicalSpeedrunAdapter,
    LoopedQubitEnsembleSpeedrunAdapter,
    ParsevalMuPSpeedrunAdapter,
    QubitEnsembleSpeedrunAdapter,
    Wave88KetFlowSpeedrunAdapter,
    Wave90DeepQuantumSpeedrunAdapter,
)
from qdlblocks.benchmarks.speedrun_harness import (  # noqa: E402
    DEFAULT_SPEEDRUN_BATCH_TOKENS,
    DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE,
    DEFAULT_SPEEDRUN_SEQ_LEN,
    DEFAULT_SPEEDRUN_TARGETS,
    SpeedrunConfig,
    SpeedrunReport,
    run_speedrun_benchmark,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_SUITE_MAX_TOKENS_M: float = 16.384
DEFAULT_SUITE_EVAL_INTERVAL_M: float = 2.048
DEFAULT_SUITE_MICRO_BATCH: int = 4
DEFAULT_RTX5060TI_ANCHOR_TPS: float = 43_480.0
DEFAULT_G4_ANCHOR_TPS: float = 157_600.0
DEFAULT_ANCHOR_BATCH_TOKENS: int = 262_144
CPU_TINY_SMOKE_SEQ_LEN_MAX: int = 128

SUITE_MODEL_MAP: dict[str, tuple[str, ...]] = {
    "classical_anchor": ("classical_modded_anchor",),
    "baselines": (
        "classical_modded_anchor",
        "w91_qubit_ensemble_10l",
        "w88_w85_ketflow_quantum",
        "w90a_q1_unitary_born",
    ),
    "looped": ("looped_qubit_ensemble",),
    "diffusion": ("block_diffusion_quantum",),
    "all": (
        "classical_modded_anchor",
        "w91_qubit_ensemble_10l",
        "w88_w85_ketflow_quantum",
        "w90a_q1_unitary_born",
        "parseval_mup_coldstart",
        "looped_qubit_ensemble",
        "block_diffusion_quantum",
    ),
}


@dataclass(frozen=True)
class SuiteCliConfig:
    """Frozen CLI configuration for `scripts/run_speedrun_suite.py` (`<= 8` args per fn)."""

    suite: str = "baselines"
    models: str = ""
    max_tokens_m: float = DEFAULT_SUITE_MAX_TOKENS_M
    max_wall_min: float = 0.0
    seq_len: int = DEFAULT_SPEEDRUN_SEQ_LEN
    batch_tokens: int = DEFAULT_SPEEDRUN_BATCH_TOKENS
    micro_batch_size: int = DEFAULT_SUITE_MICRO_BATCH
    eval_interval_m: float = DEFAULT_SUITE_EVAL_INTERVAL_M
    eval_batch_size: int = DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE
    targets: str = ",".join(str(t) for t in DEFAULT_SPEEDRUN_TARGETS)
    synthetic_tokens: int = 0
    certify_10m: bool = True
    compile_model: bool = True
    tiny: bool = False
    project_8xh100: bool = False
    anchor_tok_per_s: float = 0.0
    run_key: str = ""
    wave_id: str = "W92"
    plan_id: str = "EXPERIMENT_PLAN_113"
    device: str = "auto"
    sync_webui: bool = False
    reload_url: str = "http://127.0.0.1:8765/api/reload"
    json_out: str = ".cache/speedrun_suite_report.json"


def _resolve_device(device_str: str) -> str:
    if device_str == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_str


def _parse_targets(targets_csv: str) -> tuple[float, ...]:
    vals = [float(x.strip()) for x in targets_csv.split(",") if x.strip()]
    return tuple(vals) if vals else DEFAULT_SPEEDRUN_TARGETS


def _resolve_model_keys(cfg: SuiteCliConfig) -> tuple[str, ...]:
    if cfg.models.strip():
        return tuple(k.strip() for k in cfg.models.split(",") if k.strip())
    return SUITE_MODEL_MAP[cfg.suite]


def _build_adapter_for_key(model_key: str, cfg: SuiteCliConfig, dev_str: str) -> Any:
    use_tiny = bool(cfg.tiny) or (dev_str == "cpu" and cfg.synthetic_tokens > 0 and cfg.seq_len <= CPU_TINY_SMOKE_SEQ_LEN_MAX)
    gpu_label = torch.cuda.get_device_name(0) if dev_str == "cuda" and torch.cuda.is_available() else "CPU"
    is_g4 = "pro 6000" in gpu_label.lower() or "rtx 6000" in gpu_label.lower()

    if model_key == "classical_modded_anchor":
        return ClassicalSpeedrunAdapter(name=model_key, preset="tiny" if use_tiny else "leaderboard_12l")
    if model_key == "w91_qubit_ensemble_10l":
        return QubitEnsembleSpeedrunAdapter(name=model_key, preset="tiny" if use_tiny else "w91_10l_1_4")
    if model_key == "w88_w85_ketflow_quantum":
        return Wave88KetFlowSpeedrunAdapter(name=model_key, preset="g4_12l_d512" if is_g4 else "local_6l_d256")
    if model_key == "w90a_q1_unitary_born":
        return Wave90DeepQuantumSpeedrunAdapter(name=model_key, arm_id="w90a")
    if model_key == "parseval_mup_coldstart":
        return ParsevalMuPSpeedrunAdapter(name=model_key, init_mode="cold_start", embed_dim=128 if use_tiny else 256, num_layers=2 if use_tiny else 6)
    if model_key == "looped_qubit_ensemble":
        return LoopedQubitEnsembleSpeedrunAdapter(name=model_key)
    if model_key == "block_diffusion_quantum":
        return BlockDiffusionSpeedrunAdapter(name=model_key)
    raise ValueError(f"Unknown speedrun model key: {model_key!r}")


def _attach_8xh100_projection(
    report: SpeedrunReport,
    anchor_tok_per_s: float,
    gpu_name: str,
) -> None:
    measured = report.measured
    is_g4 = "pro 6000" in gpu_name.lower() or "rtx 6000" in gpu_name.lower()
    anc_tps = float(anchor_tok_per_s) if anchor_tok_per_s > 0.0 else (DEFAULT_G4_ANCHOR_TPS if is_g4 else DEFAULT_RTX5060TI_ANCHOR_TPS)
    anc_step_ms = (float(DEFAULT_ANCHOR_BATCH_TOKENS) / max(1.0, anc_tps)) * 1000.0
    anchor = HardwareAnchorSpec(
        gpu_name=gpu_name,
        classical_anchor_tok_per_s=anc_tps,
        classical_anchor_step_ms=round(anc_step_ms, 2),
        classical_8xh100_speedrun_min=NANOGPT_SPEEDRUN_MINUTES,
        classical_8xh100_anchor_tokens_m=MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
        classical_anchor_flops_per_tok=MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    )
    prof_dict = {
        **measured,
        "name": report.model_name,
        "gpu_name": gpu_name,
        "steady_tok_per_s": max(1.0, float(measured.get("steady_tok_per_s") or measured.get("avg_tok_per_s") or 1.0)),
        "uses_fp8": bool(measured.get("uses_fp8", False)),
    }
    profile = model_profile_from_json(prof_dict, model_name=report.model_name, gpu_name=gpu_name)
    tgt_map = {f"ce_{t.target_val_ce:g}": float(t.tokens_m) for t in report.thresholds if t.reached and t.tokens_m}
    proj = project_single_gpu_to_8xh100(profile, anchor, target_tokens_m_map=tgt_map)
    report.projected_8xh100 = proj["projected_8xh100"]


def format_suite_markdown_table(runs: list[dict[str, Any]]) -> str:
    """Render a clean cross-model speedrun comparison table."""
    lines = [
        "\n### Standardized FineWeb Speedrun Suite Summary",
        "| Model | GPU | Zero-Peek | tok/s | <4.5 (min / M) | <4.0 (min / M) | <3.5 (min / M) | <3.28 (min / M) | Best 10.49M CE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        if r.get("status") == "skipped_unimplemented_track":
            lines.append(f"| `{r['model_name']}` | `-` | `-` | `-` | `skipped` | `skipped` | `skipped` | `skipped` | `-` |")
            continue
        m = r["measured"]
        by_t = {round(float(t["target_val_ce"]), 2): t for t in r.get("thresholds", [])}

        def _fmt_t(tgt: float) -> str:
            rec = by_t.get(round(tgt, 2))
            if rec is None:
                return "-"
            if rec["reached"]:
                return f"{rec['train_wall_min']:.2f}m / {rec['tokens_m']:.1f}M"
            return f"unreached (best {rec['best_achieved_val_ce']:.3f} @ {rec['ceiling_tokens_m']:.1f}M)"

        best_10m = m.get("best_official_10m_val_ce")
        best_s = f"{best_10m:.4f}" if best_10m is not None else f"{m.get('best_rep64k_val_ce', 0.0):.4f} (64K)"
        lines.append(
            f"| `{r['model_name']}` | `{r['gpu_name']}` | `{r['zero_data_peek_verified']}` | "
            f"`{m['steady_tok_per_s']:,.1f}` | {_fmt_t(4.5)} | {_fmt_t(4.0)} | {_fmt_t(3.5)} | {_fmt_t(3.28)} | `{best_s}` |"
        )
    return "\n".join(lines)


DEFAULT_RELOAD_TIMEOUT_SEC: float = 30.0


def _sync_webui_if_requested(reload_url: str = "http://127.0.0.1:8765/api/reload") -> None:
    db = None
    try:
        from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
        from qdlblocks.benchmarks.wave_ingestor import ingest_all_waves_and_verifications

        db = BenchmarkSQLiteDB()
        ingest_all_waves_and_verifications(db=db)
        req = urllib.request.Request(
            str(reload_url),
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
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
    p = argparse.ArgumentParser(description="Run Standardized Zero-Data-Peek FineWeb Speedrun Suite.")
    p.add_argument("--suite", choices=tuple(SUITE_MODEL_MAP.keys()), default="baselines")
    p.add_argument("--models", type=str, default="")
    p.add_argument("--max-tokens-m", type=float, default=DEFAULT_SUITE_MAX_TOKENS_M)
    p.add_argument("--max-wall-min", type=float, default=0.0)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SPEEDRUN_SEQ_LEN)
    p.add_argument("--batch-tokens", type=int, default=DEFAULT_SPEEDRUN_BATCH_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=DEFAULT_SUITE_MICRO_BATCH)
    p.add_argument("--eval-interval-m", type=float, default=DEFAULT_SUITE_EVAL_INTERVAL_M)
    p.add_argument("--eval-batch-size", type=int, default=DEFAULT_SPEEDRUN_EVAL_BATCH_SIZE)
    p.add_argument("--targets", type=str, default="4.5,4.0,3.5,3.28")
    p.add_argument("--synthetic-tokens", type=int, default=0)
    p.add_argument("--no-certify-10m", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--project-8xh100", action="store_true")
    p.add_argument("--anchor-tok-per-s", type=float, default=0.0)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--wave-id", type=str, default="W92")
    p.add_argument("--plan-id", type=str, default="EXPERIMENT_PLAN_113")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--sync-webui", action="store_true")
    p.add_argument("--reload-url", type=str, default="http://127.0.0.1:8765/api/reload")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default=".cache/speedrun_suite_report.json")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_arg_parser().parse_args(argv)
    cfg = SuiteCliConfig(
        suite=ns.suite,
        models=ns.models,
        max_tokens_m=ns.max_tokens_m,
        max_wall_min=ns.max_wall_min,
        seq_len=ns.seq_len,
        batch_tokens=ns.batch_tokens,
        micro_batch_size=ns.micro_batch_size,
        eval_interval_m=ns.eval_interval_m,
        eval_batch_size=ns.eval_batch_size,
        targets=ns.targets,
        synthetic_tokens=ns.synthetic_tokens,
        certify_10m=not bool(ns.no_certify_10m),
        compile_model=not bool(ns.no_compile),
        tiny=bool(ns.tiny),
        project_8xh100=bool(ns.project_8xh100),
        anchor_tok_per_s=ns.anchor_tok_per_s,
        run_key=ns.run_key,
        wave_id=ns.wave_id,
        plan_id=ns.plan_id,
        device=ns.device,
        sync_webui=bool(ns.sync_webui),
        reload_url=str(ns.reload_url),
        json_out=ns.json_out,
    )
    dev_str = _resolve_device(cfg.device)
    model_keys = _resolve_model_keys(cfg)
    targets = _parse_targets(cfg.targets)
    max_tokens = max(cfg.batch_tokens, int(round(float(cfg.max_tokens_m) * 1.0e6)))
    eval_interval_tokens = max(cfg.batch_tokens, int(round(float(cfg.eval_interval_m) * 1.0e6)))

    suite_runs: list[dict[str, Any]] = []
    anchor_state = [float(cfg.anchor_tok_per_s)]
    for idx, m_key in enumerate(model_keys):
        adapter = _build_adapter_for_key(m_key, cfg, dev_str)
        r_key = cfg.run_key if (cfg.run_key and len(model_keys) == 1) else f"{cfg.wave_id.lower()}_{m_key}_{idx}"

        def _post_hook(rep: SpeedrunReport, _m_key: str = m_key) -> None:
            if _m_key == "classical_modded_anchor" and anchor_state[0] <= 0.0:
                anchor_state[0] = float(rep.measured.get("steady_tok_per_s") or 0.0)
            if cfg.project_8xh100:
                _attach_8xh100_projection(rep, anchor_state[0], rep.gpu_name)

        sr_cfg = SpeedrunConfig(
            run_key=r_key,
            wave_id=cfg.wave_id,
            plan_id=cfg.plan_id,
            targets=targets,
            max_tokens=max_tokens,
            max_wall_s=float(cfg.max_wall_min) * 60.0 if cfg.max_wall_min > 0.0 else 0.0,
            seq_len=cfg.seq_len,
            batch_tokens=cfg.batch_tokens,
            micro_batch_size=cfg.micro_batch_size,
            eval_interval_tokens=eval_interval_tokens,
            eval_batch_size=cfg.eval_batch_size,
            certify_official_10m=cfg.certify_10m,
            synthetic_tokens=cfg.synthetic_tokens,
            compile_model=cfg.compile_model,
            device=dev_str,
            sync_webui=cfg.sync_webui,
            post_measure_hook=_post_hook if cfg.project_8xh100 else None,
        )
        print(
            f"[run_speedrun_suite] ({idx + 1}/{len(model_keys)}) Starting {m_key} "
            f"(run_key={r_key}, max_tokens_m={cfg.max_tokens_m}, device={dev_str})",
            flush=True,
        )
        try:
            report = run_speedrun_benchmark(adapter, sr_cfg)
        except ModuleNotFoundError as exc:
            if m_key in ("looped_qubit_ensemble", "block_diffusion_quantum"):
                print(f"[run_speedrun_suite] Skipping {m_key}: {exc}", flush=True)
                suite_runs.append({"model_name": m_key, "status": "skipped_unimplemented_track", "detail": str(exc)})
                continue
            raise
        if m_key == "classical_modded_anchor" and anchor_state[0] <= 0.0:
            anchor_state[0] = float(report.measured.get("steady_tok_per_s") or 0.0)
        print(
            f"[run_speedrun_suite] Finished {m_key} ({report.status}): "
            f"steady={report.measured.get('steady_tok_per_s')} tok/s, "
            f"best_64k={report.measured.get('best_rep64k_val_ce')}",
            flush=True,
        )
        suite_runs.append(report.to_dict())

    if cfg.sync_webui:
        _sync_webui_if_requested(cfg.reload_url)

    print(format_suite_markdown_table(suite_runs))
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "suite": cfg.suite,
        "device": dev_str,
        "runs": suite_runs,
    }
    if len(suite_runs) == 1 and "measured" in suite_runs[0]:
        payload["measured"] = suite_runs[0]["measured"]
        payload["projected_8xh100"] = suite_runs[0].get("projected_8xh100")

    if cfg.json_out:
        out_p = Path(cfg.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
