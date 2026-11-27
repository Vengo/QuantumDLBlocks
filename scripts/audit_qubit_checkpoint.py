#!/usr/bin/env python3
"""Standalone Checkpoint Auditor for Wave 91 `QubitEnsembleEntangledGPT` Checkpoints (`M5` / `TOOLING_BACKLOG`).

Audits any saved `_final.pt` checkpoint (or a deterministic synthetic micro-model via `--synthetic-smoke`):
1. Strict checkpoint state-dict loading (`strict=True`).
2. Lossless `int8` phase export, corruption, and `load_int8_()` reload parity (`INT8_DELTA == 0.0`).
3. `StrictQuantumDispatchMode` precision/op-purity check (`0` `torch.complex64` hot-path allocations).
4. Eval-time `audit_model_entanglement_and_impurity` (`Q4` quadrant) & `compute_all_layer_mps_purities`.
5. Optional `Rep64K` and Official `10,485,760`-token FineWeb Shard-0 validation parity.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.entanglement_impurity_auditor import audit_model_entanglement_and_impurity  # noqa: E402
from qdlblocks.benchmarks.kronecker_diagnostic_utils import write_standardized_probe_json  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import compute_all_layer_mps_purities  # noqa: E402
from qdlblocks.models.qubit_ensemble_entangled_gpt import (  # noqa: E402
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SCRIPT_NAME: str = "audit_qubit_checkpoint.py"
DEFAULT_AUDIT_SEQ_LEN: int = 128
DEFAULT_AUDIT_BATCH_SIZE: int = 2
DEFAULT_INT8_PARITY_TOL: float = 0.0
SYNTHETIC_VOCAB_SIZE: int = 256
SYNTHETIC_VALID_VOCAB: int = 240
SYNTHETIC_BOS_ID: int = 239


@dataclass(frozen=True)
class AuditCheckpointConfig:
    """Bundled CLI configuration (`<= 8` args per helper, Rule 2)."""

    checkpoint: Path | None
    device: str
    seq_len: int
    eval_batch_size: int
    eval_rep64k: bool
    eval_10m: bool
    synthetic_smoke: bool
    json_out: str | None


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _load_model_from_checkpoint(ckpt_path: Path, dev: torch.device) -> QubitEnsembleEntangledGPT:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("cfg"), QubitEnsembleModelConfig):
        cfg = payload["cfg"]
    elif isinstance(payload, dict) and isinstance(payload.get("config"), QubitEnsembleModelConfig):
        cfg = payload["config"]
    elif isinstance(payload, dict) and isinstance(payload.get("cfg_dict"), dict):
        cfg = QubitEnsembleModelConfig(**payload["cfg_dict"])
    elif isinstance(payload, dict) and isinstance(payload.get("config"), dict):
        cfg = QubitEnsembleModelConfig(**payload["config"])
    else:
        cfg = QubitEnsembleModelConfig()

    if isinstance(payload, dict):
        state = payload.get("model_state_dict") or payload.get("model") or payload
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")

    model = QubitEnsembleEntangledGPT(cfg).to(dev)
    model.load_state_dict(state, strict=True)
    return model


def _build_synthetic_model(dev: torch.device) -> QubitEnsembleEntangledGPT:
    cfg = QubitEnsembleModelConfig(
        vocab_size=SYNTHETIC_VOCAB_SIZE,
        valid_vocab_size=SYNTHETIC_VALID_VOCAB,
        bos_token_id=SYNTHETIC_BOS_ID,
        num_layers=2,
        macro_schedule="1:1",
        num_registers=4,
        qubits_per_register=2,
        subspace_dim=4,
        num_phases=8,
        bond_dim=2,
        num_attn_heads=2,
        lift_mode="kronecker",
        pairing_mode="born_butterfly",
        readout_mode="coupled_proto",
        num_ve_banks=1,
        num_prototypes=16,
        rays_per_register=4,
        max_seq_len=256,
        cond_inject_purity_ceil=0.0,
    )
    return QubitEnsembleEntangledGPT(cfg).to(dev)


def _check_int8_reload_parity(model: QubitEnsembleEntangledGPT, idx: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        h_ref = model.extract_readout_features(idx)
        q_read = model.read_in.phase_table.export_int8()
        q_ve = [b.phase_table.export_int8() for b in model.ve_banks if hasattr(b, "phase_table")]
        model.read_in.phase_table.phase_fp32.add_(0.75)
        for b in model.ve_banks:
            if hasattr(b, "phase_table"):
                b.phase_table.phase_fp32.add_(0.75)
        model.read_in.phase_table.load_int8_(q_read)
        ve_idx = 0
        for b in model.ve_banks:
            if hasattr(b, "phase_table"):
                b.phase_table.load_int8_(q_ve[ve_idx])
                ve_idx += 1
        h_rel = model.extract_readout_features(idx)
    return float((h_ref - h_rel).abs().max().item())


def run_checkpoint_audit(cfg: AuditCheckpointConfig) -> dict[str, Any]:
    """Execute strict checkpoint load, `int8` reload parity, dispatch check, and entanglement audit."""
    dev = _resolve_device(cfg.device)
    if cfg.checkpoint is not None:
        if not cfg.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint}")
        model = _load_model_from_checkpoint(cfg.checkpoint, dev)
        v_lim = int(model.cfg.valid_vocab_size)
        ckpt_label = str(cfg.checkpoint)
    elif cfg.synthetic_smoke:
        model = _build_synthetic_model(dev)
        v_lim = SYNTHETIC_VALID_VOCAB
        ckpt_label = "synthetic_smoke"
    else:
        raise ValueError("Provide --checkpoint <path> or --synthetic-smoke.")

    torch.manual_seed(42)
    idx = torch.randint(0, v_lim, (DEFAULT_AUDIT_BATCH_SIZE, max(16, int(cfg.seq_len))), device=dev, dtype=torch.long)

    int8_delta = _check_int8_reload_parity(model, idx)
    with StrictQuantumDispatchMode() as disp:
        h_bb, _ = model.forward_backbone(idx)
        h_bb.float().square().sum().backward()
    model.zero_grad(set_to_none=True)

    with torch.no_grad():
        ent = audit_model_entanglement_and_impurity(model, idx, bos_token_id=int(model.cfg.bos_token_id))
        layer_purities = compute_all_layer_mps_purities(model, idx)

    if (cfg.eval_rep64k or cfg.eval_10m) and not DEFAULT_FINEWEB_VAL_PATH.exists():
        raise FileNotFoundError(f"Validation shard not found for --eval-rep64k/--eval-10m: {DEFAULT_FINEWEB_VAL_PATH}")

    rep64k_res: dict[str, Any] | None = None
    if cfg.eval_rep64k:
        rep64k_res = evaluate_qubit_ensemble_rep64k(
            model, seq_len=int(cfg.seq_len), batch_size=max(1, int(cfg.eval_batch_size))
        )
    off10m_res: dict[str, Any] | None = None
    if cfg.eval_10m:
        off10m_res = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=DEFAULT_FINEWEB_VAL_PATH,
            max_eval_tokens=DEFAULT_SHARD0_VAL_TOKENS,
            batch_size=max(1, int(cfg.eval_batch_size)),
            seq_len=int(cfg.seq_len),
        )

    metrics: dict[str, Any] = {
        "checkpoint": ckpt_label,
        "device": str(dev),
        "strict_load_ok": True,
        "int8_reload_delta": int8_delta,
        "complex64_alloc_count": len(disp.complex_alloc_ops),
        "forbidden_ops_count": sum(int(v) for v in disp.forbidden_hits().values()),
        "entanglement": {
            "quadrant": ent.quadrant,
            "marginal_purity_mean": round(float(ent.marginal_purity_mean), 6),
            "tebd_chi_eff": round(float(ent.tebd_chi_eff), 6),
            "axis2_noncommutativity": round(float(ent.axis2_noncommutativity), 6),
            "layer_mps_purities": [round(float(p), 6) for p in layer_purities],
        },
        "rep64k": rep64k_res,
        "official_10m": off10m_res,
        "passed": bool(
            int8_delta <= DEFAULT_INT8_PARITY_TOL
            and len(disp.complex_alloc_ops) == 0
            and sum(int(v) for v in disp.forbidden_hits().values()) == 0
            and math.isfinite(float(ent.marginal_purity_mean))
        ),
    }
    return write_standardized_probe_json(
        json_out=cfg.json_out,
        script_name=SCRIPT_NAME,
        metrics=metrics,
        extra_payload={"config": {**asdict(cfg), "checkpoint": ckpt_label}},
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser (`<= 8` args)."""
    p = argparse.ArgumentParser(description="Audit Wave 91 QubitEnsemble checkpoints (strict load, int8, Q4, dispatch).")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to saved _final.pt checkpoint.")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--seq-len", type=int, default=DEFAULT_AUDIT_SEQ_LEN)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--eval-rep64k", action="store_true")
    p.add_argument("--eval-10m", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--json-out", type=str, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    ns = build_arg_parser().parse_args(argv)
    cfg = AuditCheckpointConfig(
        checkpoint=ns.checkpoint,
        device=str(ns.device),
        seq_len=int(ns.seq_len),
        eval_batch_size=int(ns.eval_batch_size),
        eval_rep64k=bool(ns.eval_rep64k),
        eval_10m=bool(ns.eval_10m),
        synthetic_smoke=bool(ns.synthetic_smoke),
        json_out=ns.json_out,
    )
    res = run_checkpoint_audit(cfg)
    m = res["metrics"]
    print(
        f"[{SCRIPT_NAME}] passed={m['passed']} int8_delta={m['int8_reload_delta']} "
        f"complex64={m['complex64_alloc_count']} quadrant={m['entanglement']['quadrant']}"
    )
    return 0 if m["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
