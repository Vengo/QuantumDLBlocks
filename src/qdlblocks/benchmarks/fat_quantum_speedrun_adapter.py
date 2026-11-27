r"""`SpeedrunHarness` Adapter for Wave 95 `FatQuantumSpeedrunGPT` (`EXPERIMENT_PLAN_115.md`).

When to Use This Building Block:
- Pass `FatQuantumSpeedrunAdapter(preset=...)` to `run_speedrun_benchmark(adapter, config)`
  (`qdlblocks.benchmarks.speedrun_harness`) to run zero-data-peek FineWeb wall-clock speedruns
  across `12L` unlooped (`d_c=512` / `d_c=384`), `K=3` looped (`Prelude(1)+Core(3)^3+Coda(1)`),
  untied vs `int8`-tied fat readout, and optional FP8 readout head.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_115.md` / `Wave 95` / `Rule 1` & `Rule 6`):
- Lives in its own clean module so `speedrun_adapters.py` remains untouched and comfortably
  modular, while exposing rolling checkpoint saving for direct Stage-2 DiffusionGemma `AR -> BD`
  transfer with zero architecture surgery.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..models.fat_quantum_speedrun_gpt import FatQuantumConfig, FatQuantumSpeedrunGPT
from ..optim.compiled_batched_polar_express import (
    FatQuantumOptConfig,
    build_fat_quantum_optimizers,
    wrap_fat_quantum_phases_,
)
from .speedrun_adapters import _BaseSpeedrunAdapter

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_ADAPTER_DEFAULT_MUON_LR: float = 0.045
FAT_ADAPTER_DEFAULT_PHASE_LR: float = 0.15
FAT_ADAPTER_DEFAULT_HEAD_LR: float = 0.015
FAT_ADAPTER_DEFAULT_BIAS_LR: float = 0.05
FAT_ADAPTER_DEFAULT_SCALAR_LR: float = 0.04
FAT_ADAPTER_DEFAULT_WARMUP_STEPS: int = 25
FAT_ADAPTER_DEFAULT_COOLDOWN_FRAC: float = 0.35
FAT_ADAPTER_DEFAULT_GRAD_CLIP: float = 1.0


def resolve_fat_quantum_preset(preset: str, seq_len: int = 1024) -> FatQuantumConfig:
    """Resolve named Wave 95 presets (`unlooped_12l_d512`, `looped_k3_d512`, `d384`, `int8tied`, `tiny`)."""
    p = preset.strip().lower()
    max_t = max(1024, int(seq_len))
    if p == "tiny":
        return FatQuantumConfig(
            complex_dim=64, num_heads=4, num_phases=32, topology_mode="unlooped",
            num_layers=2, entangler_registers=2, mlp_expansion=2.0, window_size=64,
            max_seq_len=max(128, int(seq_len)), readout_chunk_tokens=128,
            bfloat16_weights=torch.cuda.is_available(),
            use_triton_attn=torch.cuda.is_available(),
            use_triton_ce=torch.cuda.is_available(),
        )
    if p == "unlooped_12l_d512":
        return FatQuantumConfig(
            complex_dim=512, num_heads=8, num_phases=256, num_ve_banks=2, topology_mode="unlooped",
            num_layers=12, entangler_registers=4, mlp_expansion=4.0, window_size=512, max_seq_len=max_t,
        )
    if p == "looped_k3_d512":
        return FatQuantumConfig(
            complex_dim=512, num_heads=8, num_phases=256, num_ve_banks=2, topology_mode="looped",
            prelude_layers=1, core_layers=3, coda_layers=1, num_loops=3,
            entangler_registers=4, mlp_expansion=4.0, window_size=512, max_seq_len=max_t,
        )
    if p == "unlooped_12l_d512_int8tied":
        return FatQuantumConfig(
            complex_dim=512, num_heads=8, num_phases=256, num_ve_banks=2, topology_mode="unlooped",
            num_layers=12, entangler_registers=4, mlp_expansion=4.0, window_size=512,
            max_seq_len=max_t, readout_mode="int8_tied",
        )
    if p == "looped_k3_d512_int8tied":
        return FatQuantumConfig(
            complex_dim=512, num_heads=8, num_phases=256, num_ve_banks=2, topology_mode="looped",
            prelude_layers=1, core_layers=3, coda_layers=1, num_loops=3,
            entangler_registers=4, mlp_expansion=4.0, window_size=512,
            max_seq_len=max_t, readout_mode="int8_tied",
        )
    if p == "unlooped_12l_d384":
        return FatQuantumConfig(
            complex_dim=384, num_heads=6, num_phases=256, num_ve_banks=2, topology_mode="unlooped",
            num_layers=12, entangler_registers=3, mlp_expansion=4.0, window_size=512, max_seq_len=max_t,
        )
    if p == "looped_k3_d384":
        return FatQuantumConfig(
            complex_dim=384, num_heads=6, num_phases=256, num_ve_banks=2, topology_mode="looped",
            prelude_layers=1, core_layers=3, coda_layers=1, num_loops=3,
            entangler_registers=3, mlp_expansion=4.0, window_size=512, max_seq_len=max_t,
        )
    raise ValueError(f"Unknown FatQuantumSpeedrunGPT preset: {preset!r}")


class FatQuantumSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Zero-data-peek `SpeedrunHarness` adapter for `FatQuantumSpeedrunGPT` (`Wave 95`)."""

    arch_family = "fat_quantum_speedrun"

    def __init__(
        self,
        name: str = "w95_fat_quantum_12l_d512",
        preset: str = "unlooped_12l_d512",
        model_cfg: FatQuantumConfig | None = None,
        opt_cfg: FatQuantumOptConfig | None = None,
        save_ckpt_path: Path | str | None = None,
        use_fp8_readout: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.preset = preset
        self.custom_cfg = model_cfg
        self.opt_cfg = opt_cfg or FatQuantumOptConfig(
            muon_lr=FAT_ADAPTER_DEFAULT_MUON_LR,
            phase_lr=FAT_ADAPTER_DEFAULT_PHASE_LR,
            head_lr=FAT_ADAPTER_DEFAULT_HEAD_LR,
            bias_lr=FAT_ADAPTER_DEFAULT_BIAS_LR,
            scalar_lr=FAT_ADAPTER_DEFAULT_SCALAR_LR,
            use_compile=True,
        )
        self.save_ckpt_path = Path(save_ckpt_path) if save_ckpt_path else None
        self.use_fp8_readout = bool(use_fp8_readout)
        self.zero_data_peek_legal = True
        self.warmup_steps = FAT_ADAPTER_DEFAULT_WARMUP_STEPS
        self.cooldown_fraction = FAT_ADAPTER_DEFAULT_COOLDOWN_FRAC
        self.grad_clip = FAT_ADAPTER_DEFAULT_GRAD_CLIP

    def _resolve_cfg(self, device: torch.device) -> FatQuantumConfig:
        cfg = self.custom_cfg if self.custom_cfg is not None else resolve_fat_quantum_preset(self.preset, self.runtime.seq_len)
        if self.use_fp8_readout and not cfg.use_fp8_readout:
            cfg = replace(cfg, use_fp8_readout=True)
        if device.type != "cuda":
            cfg = replace(cfg, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False, use_fp8_readout=False)
        return cfg

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        cfg = self._resolve_cfg(device)
        model = FatQuantumSpeedrunGPT(cfg).to(device)
        muon_opt, adam_opt = build_fat_quantum_optimizers(
            model,
            replace(self.opt_cfg, use_compile=bool(self.opt_cfg.use_compile and device.type == "cuda")),
        )
        self.num_layers = int(cfg.effective_depth)
        self.embed_dim = int(cfg.real_dim)
        self.uses_fp8 = bool(cfg.use_fp8_readout)
        topo = f"K={cfg.num_loops} looped({cfg.prelude_layers}+{cfg.core_layers}x{cfg.num_loops}+{cfg.coda_layers})" if cfg.topology_mode == "looped" else f"{cfg.num_layers}L unlooped"
        self.model_summary = f"FatQuantumSpeedrunGPT({topo}, d_c={cfg.complex_dim}, H={cfg.num_heads}, ro={cfg.readout_mode})"
        return self._register_built_model(model, [muon_opt, adam_opt], device)

    def activate_post_step0_compile(self) -> None:
        if (
            self.model is not None
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_backbone")
        ):
            self.model.enable_compiled_backbone(dynamic=False)  # type: ignore[operator]

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            loss, _ = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
            return loss

        loss = self._run_backward_and_step(batch, _loss_fn)
        if hasattr(self.model, "update_zipf_from_step_targets_"):
            self.model.update_zipf_from_step_targets_(batch[1].to(self.device, non_blocking=True))  # type: ignore[operator]
        return loss

    def finalize_step(self, step: int, total_steps: int) -> None:
        if self.model is not None:
            wrap_fat_quantum_phases_(self.model)
            if self.save_ckpt_path is not None and step > 0 and step < total_steps and (step % 500 == 0):
                self.save_checkpoint(self.save_ckpt_path, step=step)

    @torch.no_grad()
    def save_checkpoint(self, path: Path | str, step: int = 0) -> Path:
        """Persist clean `state_dict` + `FatQuantumConfig` for Stage-2 DiffusionGemma transfer."""
        assert self.model is not None
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict

        payload: dict[str, Any] = {
            "step": int(step),
            "preset": self.preset,
            "cfg": asdict(self.model.cfg),  # type: ignore[arg-type]
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(payload, out)
        return out


__all__ = [
    "FatQuantumSpeedrunAdapter",
    "resolve_fat_quantum_preset",
]
