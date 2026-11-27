r"""Wave 96 Parameter Partitioning & Compiled StiefelMuon Optimizer Router (`Wave 96` / `Plan 116`).

When to Use This Building Block:
- Use `partition_wave96_parameters`, `build_wave96_optimizers`, and `wrap_wave96_phases_` for
  `Wave96QuantumSpeedrunGPT` (and any Wave 96 quantum module) to guarantee 100% trainable parameter
  coverage, Joint-Complex PolarExpress + Stiefel retraction on unitary pairs (`u_a`, `u_b`,
  `compact_wy`, `loop_injector`), compiled shape-batched Muon on free projections, fused `AdamW`
  on phases/POVM/scalars, and `<= 5%` optimizer step overhead.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96` / Rule 4):
- Composes `CompiledBatchedStiefelMuon` and `wrap_fat_quantum_phases_` without duplicating
  PolarExpress kernels or modifying Wave 95's optimizer module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .compiled_batched_polar_express import (
    COMPILED_ADAM_BETA1,
    COMPILED_ADAM_BETA2,
    COMPILED_ADAM_EPS,
    COMPILED_ADAM_HEAD_LR,
    COMPILED_ADAM_PHASE_LR,
    COMPILED_MUON_DEFAULT_LR,
    COMPILED_MUON_DEFAULT_WD,
    COMPILED_MUON_UNITARY_STIEFEL_PENALTY,
    CompiledBatchedStiefelMuon,
    wrap_fat_quantum_phases_,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_ADAM_POVM_LR: float = 0.02
WAVE96_ADAM_SCALAR_LR: float = 0.02
WAVE96_REAL_MUON_MIN_DIM: int = 8


class Wave96CompiledBatchedStiefelMuon(CompiledBatchedStiefelMuon):
    """`CompiledBatchedStiefelMuon` preserving `_step_count` across `state_dict` save/resume."""

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        out = super().step(closure=closure)
        if self.param_groups:
            self.param_groups[0]["_muon_step_count"] = int(self._step_count)
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if self.param_groups:
            self._step_count = int(self.param_groups[0].get("_muon_step_count", self._step_count))


@dataclass(frozen=True)
class Wave96OptConfig:
    """Hyperparameters for `build_wave96_optimizers` (`<= 8` fields, Rule 2)."""

    muon_lr: float = COMPILED_MUON_DEFAULT_LR
    phase_lr: float = COMPILED_ADAM_PHASE_LR
    head_lr: float = COMPILED_ADAM_HEAD_LR
    povm_lr: float = WAVE96_ADAM_POVM_LR
    scalar_lr: float = WAVE96_ADAM_SCALAR_LR
    weight_decay: float = COMPILED_MUON_DEFAULT_WD
    stiefel_penalty: float = COMPILED_MUON_UNITARY_STIEFEL_PENALTY
    use_compile: bool = True


def partition_wave96_parameters(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    """Deterministically partition 100% of trainable parameters in `Wave96QuantumSpeedrunGPT`."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assigned: set[int] = set()
    c_free: list[nn.Parameter] = []
    c_unit: list[nn.Parameter] = []
    r_muon: list[nn.Parameter] = []
    phases: list[nn.Parameter] = []
    heads: list[nn.Parameter] = []
    povms: list[nn.Parameter] = []
    scalars: list[nn.Parameter] = []

    for name, p in named.items():
        if id(p) in assigned:
            continue
        low = name.lower()
        if "phase_fp32" in low:
            phases.append(p)
            assigned.add(id(p))
        elif "w_vocab" in low:
            heads.append(p)
            assigned.add(id(p))
        elif "povm_theta" in low or "alpha_raw" in low:
            povms.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in named and p.ndim in (2, 3):
            p_im = named[name[:-3] + "_im"]
            is_unitary = (
                "u_a" in low
                or "u_b" in low
                or "compact_wy" in low
                or "loop_injector" in low
            )
            if is_unitary:
                c_unit.extend((p, p_im))
            else:
                c_free.extend((p, p_im))
            assigned.add(id(p))
            assigned.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in named and p.ndim in (2, 3):
            continue
        elif (
            p.ndim >= 2
            and min(p.shape[-2], p.shape[-1]) >= WAVE96_REAL_MUON_MIN_DIM
            and "gate" not in low
        ):
            r_muon.append(p)
            assigned.add(id(p))
        else:
            scalars.append(p)
            assigned.add(id(p))

    all_ids = {id(p) for p in named.values()}
    if assigned != all_ids:
        raise RuntimeError(f"Wave96 parameter partition missed {len(all_ids - assigned)} parameters.")

    return {
        "complex_unitary_pairs": tuple(c_unit),
        "complex_free_pairs": tuple(c_free),
        "real_muon_matrices": tuple(r_muon),
        "phase_params": tuple(phases),
        "head_params": tuple(heads),
        "povm_params": tuple(povms),
        "scalar_params": tuple(scalars),
    }


def build_wave96_optimizers(
    model: nn.Module,
    opt_cfg: Wave96OptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(CompiledBatchedStiefelMuon, fused AdamW)` with 100% parameter coverage."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    part = partition_wave96_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    if part["complex_free_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_free_pairs"]),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["complex_unitary_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_unitary_pairs"]),
                "lr": cfg.muon_lr,
                "weight_decay": 0.0,
                "stiefel_penalty": cfg.stiefel_penalty,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["real_muon_matrices"]:
        muon_groups.append(
            {
                "params": list(part["real_muon_matrices"]),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": False,
                "use_compile": cfg.use_compile,
            }
        )
    muon_opt = Wave96CompiledBatchedStiefelMuon(muon_groups, lr=cfg.muon_lr, use_compile=cfg.use_compile)

    adam_groups: list[dict[str, Any]] = []
    if part["phase_params"]:
        adam_groups.append({"params": list(part["phase_params"]), "lr": cfg.phase_lr, "weight_decay": 0.0})
    if part["head_params"]:
        adam_groups.append({"params": list(part["head_params"]), "lr": cfg.head_lr, "weight_decay": 0.0})
    if part["povm_params"]:
        adam_groups.append({"params": list(part["povm_params"]), "lr": cfg.povm_lr, "weight_decay": 0.0})
    if part["scalar_params"]:
        adam_groups.append({"params": list(part["scalar_params"]), "lr": cfg.scalar_lr, "weight_decay": 0.0})

    is_cuda = any(p.is_cuda for p in model.parameters())
    adam_opt = torch.optim.AdamW(
        adam_groups,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=is_cuda,
    )
    return muon_opt, adam_opt


@torch.no_grad()
def wrap_wave96_phases_(model: nn.Module) -> int:
    """Wrap all `Int8EquatorialPhaseTable.phase_fp32` parameters onto `[-pi, pi)` post-step."""
    return wrap_fat_quantum_phases_(model)


__all__ = [
    "WAVE96_ADAM_POVM_LR",
    "WAVE96_ADAM_SCALAR_LR",
    "WAVE96_REAL_MUON_MIN_DIM",
    "Wave96OptConfig",
    "build_wave96_optimizers",
    "partition_wave96_parameters",
    "wrap_wave96_phases_",
]
