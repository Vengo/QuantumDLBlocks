r"""Wave 116 Schedule Strategies: Decay Shapes (`linear`, `inv_sqrt`, `cosine`) & Early-Small Batch Ramps.

When to Use This Building Block:
- Use `Wave116ScheduleConfig`, `parse_wave116_batch_stages`, `compute_wave116_lr_mult`, and
  `resolve_wave116_step_bucket` for Wave 116 (`EXPERIMENT_PLAN_135.md`) schedule ablations:
  longer WSD cooldown fractions (`0.20` -> `0.35` -> `0.50`), `1 - sqrt(u)` vs `linear` vs
  `cosine` decay shapes, smaller early batch sizes (`16K -> 32K -> 64K -> 128K`) for more
  early optimizer steps, and `constant` vs `coupled` batch-LR scaling.
- Default values (`decay_shape="linear"`, `batch_stages=()`, `lr_scale_mode="coupled"`)
  reproduce Wave 109 / Wave 114 / Wave 115 schedules bit-for-bit without modifying frozen
  `wave109_schedules.py`.

Why It Was Built & Provenance (`Wave 116` / `EXPERIMENT_PLAN_135.md` / Rule 3 & Rule 6):
- Isolates schedule-shape exploration from frozen Wave 109–114 modules via explicit strategy
  dispatch (Rule 3) and top-of-file named constants (Rule 7).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from .wave109_schedules import (
    Wave109ScheduleConfig,
    compute_wave109_lr_mult,
    compute_wave109_module_lr_scales,
    resolve_wave109_step_bucket,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_135.md Section 3
# ==============================================================================
WAVE116_VALID_DECAY_SHAPES: tuple[str, ...] = ("linear", "inv_sqrt", "cosine")
WAVE116_VALID_LR_SCALE_MODES: tuple[str, ...] = ("coupled", "constant", "mcandlish_decoupled")
WAVE116_DEFAULT_DECAY_SHAPE: str = "linear"
WAVE116_DEFAULT_LR_SCALE_MODE: str = "coupled"
WAVE116_MIN_COOLDOWN_FRAC: float = 0.01
WAVE116_MAX_COOLDOWN_FRAC: float = 0.85
WAVE116_MIN_BATCH_TOKENS: int = 4_096
WAVE116_WARMUP_FLOOR_MULT: float = 0.05
WAVE116_SEQ_STAGE1_PROG: float = 0.25
WAVE116_SEQ_STAGE2_PROG: float = 0.35
WAVE116_EARLY_SMALL_BATCH_STAGES: str = "0.0:16384,0.20:32768,0.50:65536,0.75:131072"


def _decay_linear(u: float, lr_min: float) -> float:
    """Linear cooldown from `1.0` to `lr_min` over normalized cooldown progress `u in [0, 1]`."""
    return max(lr_min, 1.0 - (1.0 - lr_min) * u)


def _decay_inv_sqrt(u: float, lr_min: float) -> float:
    """Hagele et al. `1 - sqrt(u)` WSD cooldown from `1.0` to `lr_min` over `u in [0, 1]`."""
    return max(lr_min, lr_min + (1.0 - lr_min) * (1.0 - math.sqrt(max(0.0, u))))


def _decay_cosine(u: float, lr_min: float) -> float:
    """Half-cosine cooldown from `1.0` to `lr_min` over `u in [0, 1]`."""
    return max(lr_min, lr_min + 0.5 * (1.0 - lr_min) * (1.0 + math.cos(math.pi * u)))


DECAY_SHAPE_DISPATCH: dict[str, Callable[[float, float], float]] = {
    "linear": _decay_linear,
    "inv_sqrt": _decay_inv_sqrt,
    "cosine": _decay_cosine,
}


@dataclass(frozen=True)
class Wave116ScheduleConfig:
    """Composable Wave 116 LR decay & batch-ramp strategy wrapping frozen `Wave109ScheduleConfig`."""

    base: Wave109ScheduleConfig
    decay_shape: str = WAVE116_DEFAULT_DECAY_SHAPE
    lr_scale_mode: str = WAVE116_DEFAULT_LR_SCALE_MODE
    batch_stages: tuple[tuple[float, int], ...] = ()

    def __post_init__(self) -> None:
        if str(self.decay_shape) not in WAVE116_VALID_DECAY_SHAPES:
            raise ValueError(f"Unsupported decay_shape={self.decay_shape!r}; expected {WAVE116_VALID_DECAY_SHAPES}")
        if str(self.lr_scale_mode) not in WAVE116_VALID_LR_SCALE_MODES:
            raise ValueError(
                f"Unsupported lr_scale_mode={self.lr_scale_mode!r}; expected {WAVE116_VALID_LR_SCALE_MODES}"
            )


def parse_wave116_batch_stages(spec: str) -> tuple[tuple[float, int], ...]:
    """Parse `'0.0:16384,0.20:32768,0.50:65536,0.75:131072'` into sorted `(prog, batch_tokens)` pairs."""
    if not str(spec).strip():
        return ()
    stages: list[tuple[float, int]] = []
    for item in str(spec).split(","):
        part = item.strip()
        if not part:
            continue
        prog_s, b_s = part.split(":", 1)
        stages.append((max(0.0, float(prog_s.strip())), max(WAVE116_MIN_BATCH_TOKENS, int(b_s.strip()))))
    stages.sort(key=lambda pair: pair[0])
    return tuple(stages)


def compute_wave116_lr_mult(tokens_seen: int, target_tokens: int, cfg: Wave116ScheduleConfig) -> float:
    """Compute scalar WSD LR multiplier with selectable cooldown fraction and decay shape."""
    shape = str(cfg.decay_shape).strip().lower()
    if shape == "linear" and float(cfg.base.wsd_cooldown_frac) <= 0.50:
        return compute_wave109_lr_mult(tokens_seen, target_tokens, cfg.base)

    tot = float(max(1, int(target_tokens)))
    tok = float(max(0, int(tokens_seen)))
    wu = max(1.0, float(cfg.base.warmup_frac) * tot)
    if tok < wu:
        return max(WAVE116_WARMUP_FLOOR_MULT, tok / wu)

    lr_min = float(cfg.base.min_lr_ratio)
    cd_f = max(WAVE116_MIN_COOLDOWN_FRAC, min(WAVE116_MAX_COOLDOWN_FRAC, float(cfg.base.wsd_cooldown_frac)))
    cd_start = max(wu, (1.0 - cd_f) * tot)
    if tok < cd_start:
        return 1.0
    u = min(1.0, max(0.0, (tok - cd_start) / max(1.0, tot - cd_start)))
    return DECAY_SHAPE_DISPATCH[shape](u, lr_min)


def resolve_wave116_step_bucket(
    tokens_seen: int, target_tokens: int, cfg: Wave116ScheduleConfig
) -> tuple[int, int, int, tuple[float, float, float, float, float]]:
    """Resolve `(micro_batch, seq_len, grad_accum, lr_scales_5d)` for custom batch stages & LR scaling."""
    mode = str(cfg.lr_scale_mode).strip().lower()
    if (not cfg.batch_stages) and mode != "constant":
        return resolve_wave109_step_bucket(tokens_seen, target_tokens, cfg.base)

    p = float(tokens_seen) / float(max(1, int(target_tokens)))
    seq_t = 512 if p < WAVE116_SEQ_STAGE1_PROG else (1024 if p < WAVE116_SEQ_STAGE2_PROG else 2048)

    if cfg.batch_stages:
        b_tok = int(cfg.batch_stages[0][1])
        for th_prog, b_val in cfg.batch_stages:
            if p >= float(th_prog):
                b_tok = int(b_val)
    else:
        mb0, seq0, ga0, _ = resolve_wave109_step_bucket(tokens_seen, target_tokens, cfg.base)
        b_tok = int(mb0 * seq0 * ga0)

    mb_ref_2048 = max(1, int(cfg.base.base_micro_batch))
    mb = max(1, mb_ref_2048 * (2048 // seq_t))
    while mb > 1 and (mb * seq_t) > b_tok:
        mb //= 2
    ga = max(1, b_tok // max(1, mb * seq_t))

    if mode == "constant":
        lr_scales = (1.0, 1.0, 1.0, 1.0, 1.0)
    else:
        lr_scales = compute_wave109_module_lr_scales(
            mb * seq_t * ga, int(cfg.base.base_batch_tokens), mode, 0.0
        )
    return mb, seq_t, ga, lr_scales
