"""Warmup Curriculum Helpers (`K = 1 -> 2 -> 4` & `W = 64 -> 512 -> full`) for `LoopedQubitEnsembleGPT`.

When to Use This Building Block:
- Use `LoopedCurriculumSchedule`, `build_prove_it_2_curriculum`, `capture_conditioning_window_map`,
  and `apply_looped_curriculum_stage_` when training `LoopedQubitEnsembleGPT` with progressive
  loop-depth warmup (`K = 1 -> 2 -> 4`) and short-window causal attention warmup
  (`W = 64 -> 512 -> full`) under `Prove It #2` (`EXPERIMENT_PLAN_113.md`).
- Keeps `looped_quantum_blocks.py` (`979` SLOC) and `looped_qubit_ensemble_gpt.py` (`946` SLOC)
  cleanly below the `1,000` SLOC `--strict` limit (`docs/SCRIPT_BEST_PRACTICES.md` Rule 1 & Rule 6).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_113.md` / `Prove It #2`):
- Early training stages primarily learn token embeddings, local bigrams, and short-range syntax.
  Running full `K = 4` unrolls and full `T = 1024` global attention from Step 1 spends ~2.5x–4x
  wall-clock compute per token before embeddings stabilize.
- Starting at `(K=1, W=64)`, expanding to `(K=2, W=512)`, and finishing at `(K=4, W=full)` uses
  only 3 discrete configurations so `torch.compile(dynamic=False)` compiles at most once per
  stage boundary (zero per-step recompilation thrashing), while preserving `0` `torch.complex64`,
  `0` forbidden ops, and strict `<BOS>` / causal window isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from torch import nn

from .qubit_conditioning_block import QuantumConditioningBlock

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_113.md §3
# ==============================================================================
CURRICULUM_DEFAULT_K_STAGES: tuple[int, ...] = (1, 2, 4)
CURRICULUM_DEFAULT_W_STAGES: tuple[int, ...] = (64, 512, 0)
CURRICULUM_DEFAULT_END_FRACS: tuple[float, ...] = (0.25, 0.60, 1.0)
CURRICULUM_FINAL_WINDOW_GLOBAL: str = "global"
CURRICULUM_FINAL_WINDOW_TARGET_PATTERN: str = "target_pattern"

FinalWindowMode = Literal["global", "target_pattern"]


@dataclass(frozen=True)
class LoopedCurriculumStage:
    """Single discrete curriculum stage specifying active loop depth `K` and causal window `W`."""

    stage_idx: int
    end_fraction: float
    num_loops: int
    window_size: int

    def __post_init__(self) -> None:
        if self.stage_idx < 0:
            raise ValueError(f"stage_idx must be >= 0, got {self.stage_idx}")
        if not (0.0 < float(self.end_fraction) <= 1.0):
            raise ValueError(f"end_fraction must lie in (0, 1], got {self.end_fraction}")
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}")
        if self.window_size < 0:
            raise ValueError(f"window_size must be >= 0 (0=full), got {self.window_size}")


@dataclass(frozen=True)
class LoopedCurriculumSchedule:
    """Discrete multi-stage `(K, W)` curriculum schedule (`<= 8` fields)."""

    stages: tuple[LoopedCurriculumStage, ...]
    final_window_mode: FinalWindowMode = "global"

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("LoopedCurriculumSchedule requires at least one stage.")
        if self.final_window_mode not in (CURRICULUM_FINAL_WINDOW_GLOBAL, CURRICULUM_FINAL_WINDOW_TARGET_PATTERN):
            raise ValueError(f"Unknown final_window_mode: {self.final_window_mode!r}")
        prev = 0.0
        for s in self.stages:
            if float(s.end_fraction) <= prev:
                raise ValueError("Stage end_fraction values must be strictly increasing.")
            prev = float(s.end_fraction)
        if abs(prev - 1.0) > 1.0e-6:
            raise ValueError(f"Final stage end_fraction must be 1.0, got {prev}")

    def resolve_progress(
        self,
        step: int,
        total_steps: int,
        elapsed_wall_s: float = 0.0,
        max_wall_s: float = 0.0,
    ) -> float:
        """Compute normalized curriculum progress in `[0.0, 1.0]` honoring both step and wall budgets."""
        tot = max(1, int(total_steps))
        s_clamped = max(1, min(tot, int(step)))
        step_frac = 0.0 if tot == 1 else float(s_clamped - 1) / float(tot - 1)
        if float(max_wall_s) > 0.0 and s_clamped > 1:
            wall_frac = min(1.0, max(0.0, float(elapsed_wall_s) / float(max_wall_s)))
            return max(step_frac, wall_frac)
        return step_frac

    def resolve_stage(self, progress: float) -> LoopedCurriculumStage:
        """Return the active discrete `LoopedCurriculumStage` for normalized `progress` in `[0, 1]`."""
        p = min(1.0, max(0.0, float(progress)))
        for st in self.stages[:-1]:
            if p < float(st.end_fraction):
                return st
        return self.stages[-1]

    def resolve_stage_for_step(
        self,
        step: int,
        total_steps: int,
        elapsed_wall_s: float = 0.0,
        max_wall_s: float = 0.0,
    ) -> LoopedCurriculumStage:
        """Resolve active curriculum stage directly from `(step, total_steps, elapsed_wall_s, max_wall_s)`."""
        return self.resolve_stage(
            self.resolve_progress(step, total_steps, elapsed_wall_s=elapsed_wall_s, max_wall_s=max_wall_s)
        )


def build_prove_it_2_curriculum(
    k_stages: tuple[int, ...] = CURRICULUM_DEFAULT_K_STAGES,
    w_stages: tuple[int, ...] = CURRICULUM_DEFAULT_W_STAGES,
    end_fractions: tuple[float, ...] = CURRICULUM_DEFAULT_END_FRACS,
    final_window_mode: FinalWindowMode = "global",
) -> LoopedCurriculumSchedule:
    """Build the canonical `Prove It #2` curriculum (`K = 1 -> 2 -> 4`, `W = 64 -> 512 -> full`)."""
    if not (len(k_stages) == len(w_stages) == len(end_fractions)) or len(k_stages) == 0:
        raise ValueError("k_stages, w_stages, and end_fractions must have identical non-zero length.")
    stages = tuple(
        LoopedCurriculumStage(
            stage_idx=idx,
            end_fraction=float(end_f),
            num_loops=int(k_val),
            window_size=int(w_val),
        )
        for idx, (end_f, k_val, w_val) in enumerate(zip(end_fractions, k_stages, w_stages))
    )
    return LoopedCurriculumSchedule(stages=stages, final_window_mode=final_window_mode)


def capture_conditioning_window_map(model: nn.Module) -> dict[int, int]:
    """Capture original `QuantumConditioningBlock.attn_cfg.window_size` values keyed by `id(blk)`."""
    raw_m = getattr(model, "_orig_mod", model)
    return {
        id(mod): int(mod.attn_cfg.window_size)
        for mod in raw_m.modules()
        if isinstance(mod, QuantumConditioningBlock)
    }


def apply_looped_curriculum_stage_(
    model: nn.Module,
    stage: LoopedCurriculumStage,
    base_windows: dict[int, int] | None = None,
    final_window_mode: FinalWindowMode = "global",
) -> dict[str, Any]:
    """Apply discrete `(K, W)` curriculum state in-place without unnecessary attribute churn (`<= 8` args)."""
    raw_m = getattr(model, "_orig_mod", model)
    prev_k = int(getattr(raw_m, "_active_num_loops", getattr(getattr(raw_m, "cfg", None), "num_loops", stage.num_loops)))
    if hasattr(raw_m, "set_active_num_loops"):
        eff_k = int(raw_m.set_active_num_loops(int(stage.num_loops)))
    else:
        max_k = int(getattr(getattr(raw_m, "cfg", None), "num_loops", stage.num_loops))
        eff_k = max(1, min(max_k, int(stage.num_loops)))
        raw_m._active_num_loops = eff_k  # type: ignore[attr-defined]

    updated_blocks = 0
    applied_windows: list[int] = []
    for mod in raw_m.modules():
        if not isinstance(mod, QuantumConditioningBlock):
            continue
        if int(stage.window_size) > 0:
            target_w = int(stage.window_size)
        elif final_window_mode == CURRICULUM_FINAL_WINDOW_TARGET_PATTERN and base_windows is not None:
            target_w = int(base_windows.get(id(mod), 0))
        else:
            target_w = 0
        if int(mod.attn_cfg.window_size) != target_w:
            mod.attn_cfg = replace(mod.attn_cfg, window_size=target_w)
            if mod.tp_attn_cfg is not None:
                mod.tp_attn_cfg = replace(mod.tp_attn_cfg, window_size=target_w)
            updated_blocks += 1
        applied_windows.append(int(mod.attn_cfg.window_size))

    changed = (eff_k != prev_k) or (updated_blocks > 0)
    return {
        "stage_idx": int(stage.stage_idx),
        "num_loops": eff_k,
        "window_size": int(stage.window_size),
        "updated_blocks": updated_blocks,
        "applied_windows_sample": applied_windows[:4],
        "changed": changed,
    }


__all__ = [
    "CURRICULUM_DEFAULT_END_FRACS",
    "CURRICULUM_DEFAULT_K_STAGES",
    "CURRICULUM_DEFAULT_W_STAGES",
    "CURRICULUM_FINAL_WINDOW_GLOBAL",
    "CURRICULUM_FINAL_WINDOW_TARGET_PATTERN",
    "FinalWindowMode",
    "LoopedCurriculumSchedule",
    "LoopedCurriculumStage",
    "apply_looped_curriculum_stage_",
    "build_prove_it_2_curriculum",
    "capture_conditioning_window_map",
]
