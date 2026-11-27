r"""`SpeedrunHarness` Adapter & Progressive Context Curriculum for Wave 96 (`EXPERIMENT_PLAN_116.md`).

When to Use This Building Block:
- Pass `Wave96SpeedrunAdapter(preset=...)` to `run_speedrun_benchmark(adapter, config)`
  (`qdlblocks.benchmarks.speedrun_harness`) or `scripts/run_wave96_speedrun.py` to execute
  zero-data-peek FineWeb wall-clock speedruns across `12L d_c=512` (`v75` & `no_v75` baseline),
  `K=3` looped (`Prelude(1)+Core(3)^3+Coda(1)`), `int8`-tied readout, and `tiny` synthetic
  verification presets.
- Use `Wave96ProgressiveSequenceCurriculum` for discrete 3-stage `T = 512 -> 1024 -> 2048`
  progressive-context schedules holding `tokens_per_step = 65,536` constant with deterministic
  atomic checkpoint save/resume (`model`, `muon`, `adam`, `step`, `tokens_seen`,
  `streamer_cursors`, `rng_cpu`, `rng_cuda`).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96` / `Milestone M2` / `Rule 6`):
- Mirrors Wave 95's `fat_quantum_speedrun_adapter.py` in a clean dedicated module so
  `wave96_quantum_blocks.py`, `speedrun_adapters.py`, and all Wave 95 files stay untouched.
- Encapsulates `v75` progressive-context transitions and full optimizer/streamer/RNG state
  checkpoints for overnight resumable runs on `RTX 5060 Ti 16 GB`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..models.wave96_quantum_speedrun_gpt import (
    WAVE96_V75_VE_BANKS,
    WAVE96_V75_WINDOW_SIZE,
    Wave96QuantumConfig,
    Wave96QuantumSpeedrunGPT,
)
from ..optim.wave96_optimizers import (
    WAVE96_ADAM_POVM_LR,
    WAVE96_ADAM_SCALAR_LR,
    Wave96OptConfig,
    build_wave96_optimizers,
    wrap_wave96_phases_,
)
from .speedrun_adapters import _BaseSpeedrunAdapter

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_PROG_SEQ_LENS: tuple[int, ...] = (512, 1024, 2048)
WAVE96_PROG_TOKEN_FRACS: tuple[float, ...] = (0.20, 0.65, 1.00)
WAVE96_PROG_MICRO_BATCHES: dict[int, int] = {512: 16, 1024: 8, 2048: 2}
WAVE96_PROG_DEFAULT_BATCH_TOKENS: int = 65_536
WAVE96_ADAPTER_MUON_LR: float = 0.03
WAVE96_ADAPTER_PHASE_LR: float = 0.08
WAVE96_ADAPTER_HEAD_LR: float = 0.008
WAVE96_ADAPTER_POVM_LR: float = WAVE96_ADAM_POVM_LR
WAVE96_ADAPTER_SCALAR_LR: float = WAVE96_ADAM_SCALAR_LR
WAVE96_ADAPTER_WARMUP_STEPS: int = 25
WAVE96_ADAPTER_COOLDOWN_FRAC: float = 0.35
WAVE96_ADAPTER_GRAD_CLIP: float = 1.0


@dataclass(frozen=True)
class Wave96ProgressiveStage:
    """Single discrete context stage in `Wave96ProgressiveSequenceCurriculum`."""

    seq_len: int
    end_token_frac: float
    micro_batch: int
    grad_accum: int
    batch_seqs: int


class Wave96ProgressiveSequenceCurriculum:
    """Discrete 3-stage `T = 512 -> 1024 -> 2048` curriculum at constant `batch_tokens`."""

    def __init__(
        self,
        seq_lens: tuple[int, ...] = WAVE96_PROG_SEQ_LENS,
        token_fracs: tuple[float, ...] = WAVE96_PROG_TOKEN_FRACS,
        micro_batches: dict[int, int] | None = None,
        batch_tokens: int = WAVE96_PROG_DEFAULT_BATCH_TOKENS,
    ) -> None:
        if len(seq_lens) == 0 or len(seq_lens) != len(token_fracs):
            raise ValueError(f"seq_lens {seq_lens} and token_fracs {token_fracs} must be non-empty and equal length")
        mb_map = dict(WAVE96_PROG_MICRO_BATCHES if micro_batches is None else micro_batches)
        stages: list[Wave96ProgressiveStage] = []
        prev_frac = 0.0
        for raw_seq, raw_frac in zip(seq_lens, token_fracs, strict=True):
            seq_l = int(raw_seq)
            frac = float(raw_frac)
            if seq_l <= 0:
                raise ValueError(f"Invalid progressive seq_len: {seq_l}")
            if frac < prev_frac or frac <= 0.0 or frac > 1.0 + 1.0e-6:
                raise ValueError(f"Invalid progressive token_fracs order/range: {token_fracs}")
            prev_frac = frac
            batch_seqs = max(1, int(batch_tokens) // seq_l)
            default_mb = max(1, 8192 // seq_l)
            mb = max(1, min(batch_seqs, int(mb_map.get(seq_l, default_mb))))
            grad_accum = max(1, math.ceil(float(batch_seqs) / float(mb)))
            stages.append(
                Wave96ProgressiveStage(
                    seq_len=seq_l,
                    end_token_frac=min(1.0, frac),
                    micro_batch=mb,
                    grad_accum=grad_accum,
                    batch_seqs=batch_seqs,
                )
            )
        if abs(stages[-1].end_token_frac - 1.0) > 1.0e-6:
            raise ValueError(f"Last progressive token fraction must equal 1.0, got {stages[-1].end_token_frac}")
        self.batch_tokens = int(batch_tokens)
        self.stages: tuple[Wave96ProgressiveStage, ...] = tuple(stages)

    def stage_for_step(self, step: int, total_steps: int) -> tuple[int, Wave96ProgressiveStage]:
        """Map 1-indexed `step / total_steps` to `(stage_idx, Wave96ProgressiveStage)`."""
        tot = max(1, int(total_steps))
        s = max(1, min(tot, int(step)))
        frac = float(s) / float(tot)
        for idx, st in enumerate(self.stages):
            if frac <= st.end_token_frac + 1.0e-12:
                return idx, st
        return len(self.stages) - 1, self.stages[-1]


def resolve_wave96_preset(preset: str, seq_len: int = 1024) -> Wave96QuantumConfig:
    """Resolve named Wave 96 presets (`tiny`, `unlooped_12l_d512`, `no_v75`, `looped_k3_d512`, `int8tied`)."""
    p = preset.strip().lower()
    max_t = max(2048, int(seq_len))
    cuda_on = torch.cuda.is_available()
    if p == "tiny":
        return Wave96QuantumConfig(
            complex_dim=64,
            num_heads=4,
            num_phases=32,
            num_ve_banks=2,
            topology_mode="unlooped",
            num_layers=4,
            bipartite_dim=8,
            householder_dim=32,
            compact_wy_layers=(1, 3),
            mlp_expansion=2.0,
            window_size=32,
            window_mode="hybrid_3_1",
            max_seq_len=max(128, int(seq_len)),
            readout_chunk_tokens=32,
            bfloat16_weights=cuda_on,
            use_triton_attn=cuda_on,
            use_triton_ce=cuda_on,
        )
    if p == "unlooped_12l_d512":
        return Wave96QuantumConfig(
            complex_dim=512,
            num_heads=8,
            num_phases=128,
            num_ve_banks=WAVE96_V75_VE_BANKS,
            topology_mode="unlooped",
            num_layers=12,
            bipartite_dim=16,
            householder_dim=64,
            compact_wy_layers=(3, 9),
            mlp_expansion=4.0,
            window_size=WAVE96_V75_WINDOW_SIZE,
            window_mode="hybrid_3_1",
            max_seq_len=max_t,
            use_v75_upgrades=True,
            use_unet_skips=True,
        )
    if p == "unlooped_12l_d512_no_v75":
        return Wave96QuantumConfig(
            complex_dim=512,
            num_heads=8,
            num_phases=128,
            num_ve_banks=2,
            topology_mode="unlooped",
            num_layers=12,
            bipartite_dim=16,
            householder_dim=64,
            compact_wy_layers=(3, 9),
            mlp_expansion=4.0,
            window_size=512,
            window_mode="uniform",
            max_seq_len=max_t,
            use_v75_upgrades=False,
            use_unet_skips=False,
        )
    if p == "looped_k3_d512":
        return Wave96QuantumConfig(
            complex_dim=512,
            num_heads=8,
            num_phases=128,
            num_ve_banks=2,
            topology_mode="looped",
            prelude_layers=1,
            core_layers=3,
            coda_layers=1,
            num_loops=3,
            bipartite_dim=16,
            householder_dim=64,
            mlp_expansion=4.0,
            window_size=WAVE96_V75_WINDOW_SIZE,
            window_mode="hybrid_3_1",
            max_seq_len=max_t,
            use_v75_upgrades=True,
            use_unet_skips=False,
        )
    if p == "unlooped_12l_d512_int8tied":
        return replace(resolve_wave96_preset("unlooped_12l_d512", seq_len=seq_len), readout_mode="int8_tied")
    raise ValueError(f"Unknown Wave96QuantumSpeedrunGPT preset: {preset!r}")


class Wave96SpeedrunAdapter(_BaseSpeedrunAdapter):
    """Zero-data-peek `SpeedrunHarness` adapter & atomic checkpoint manager (`Wave 96`)."""

    arch_family = "wave96_quantum_speedrun"

    def __init__(
        self,
        name: str = "w96_quantum_12l_d512",
        preset: str = "unlooped_12l_d512",
        model_cfg: Wave96QuantumConfig | None = None,
        opt_cfg: Wave96OptConfig | None = None,
        save_ckpt_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.preset = preset
        self.custom_cfg = model_cfg
        self.opt_cfg = opt_cfg or Wave96OptConfig(
            muon_lr=WAVE96_ADAPTER_MUON_LR,
            phase_lr=WAVE96_ADAPTER_PHASE_LR,
            head_lr=WAVE96_ADAPTER_HEAD_LR,
            povm_lr=WAVE96_ADAPTER_POVM_LR,
            scalar_lr=WAVE96_ADAPTER_SCALAR_LR,
            use_compile=True,
        )
        self.save_ckpt_path = Path(save_ckpt_path) if save_ckpt_path else None
        self.zero_data_peek_legal = True
        self.warmup_steps = WAVE96_ADAPTER_WARMUP_STEPS
        self.cooldown_fraction = WAVE96_ADAPTER_COOLDOWN_FRAC
        self.grad_clip = WAVE96_ADAPTER_GRAD_CLIP

    def _resolve_cfg(self, device: torch.device) -> Wave96QuantumConfig:
        cfg = self.custom_cfg if self.custom_cfg is not None else resolve_wave96_preset(self.preset, self.runtime.seq_len)
        if device.type != "cuda":
            cfg = replace(cfg, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False)
        return cfg

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        """Instantiate `Wave96QuantumSpeedrunGPT` and its `(Muon, AdamW)` optimizers."""
        cfg = self._resolve_cfg(device)
        model = Wave96QuantumSpeedrunGPT(cfg).to(device)
        muon_opt, adam_opt = build_wave96_optimizers(
            model,
            replace(self.opt_cfg, use_compile=bool(self.opt_cfg.use_compile and device.type == "cuda")),
        )
        self.num_layers = int(cfg.effective_depth)
        self.embed_dim = int(cfg.real_dim)
        self.uses_fp8 = False
        topo = (
            f"K={cfg.num_loops} looped({cfg.prelude_layers}+{cfg.core_layers}x{cfg.num_loops}+{cfg.coda_layers})"
            if cfg.topology_mode == "looped"
            else f"{cfg.num_layers}L unlooped"
        )
        v75_lbl = "v75" if (cfg.use_v75_upgrades and cfg.window_mode == "hybrid_3_1") else "no_v75"
        self.model_summary = (
            f"Wave96QuantumSpeedrunGPT({topo}, {v75_lbl}, d_c={cfg.complex_dim}, H={cfg.num_heads}, ro={cfg.readout_mode})"
        )
        return self._register_built_model(model, [muon_opt, adam_opt], device)

    def activate_post_step0_compile(self) -> None:
        if (
            self.model is not None
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_backbone")
        ):
            self.model.enable_compiled_backbone(dynamic=False)  # type: ignore[operator]

    def _compute_mb_loss(self, xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
        assert self.model is not None
        loss, _ = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
        return loss

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None
        loss = self._run_backward_and_step(batch, self._compute_mb_loss)
        if hasattr(self.model, "update_zipf_from_step_targets_"):
            self.model.update_zipf_from_step_targets_(batch[1].to(self.device, non_blocking=True))  # type: ignore[operator]
        return loss

    def finalize_step(self, step: int, total_steps: int) -> None:
        if self.model is not None:
            wrap_wave96_phases_(self.model)
            if self.save_ckpt_path is not None and step > 0 and step < total_steps and (step % 500 == 0):
                self.save_checkpoint(self.save_ckpt_path, step=step)

    @torch.no_grad()
    def save_checkpoint(
        self,
        path: Path | str,
        step: int = 0,
        tokens_seen: int = 0,
        streamer_cursors: list[int] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist `model`, `muon`, `adam`, `step`, `tokens_seen`, `streamer_cursors`, & RNG."""
        assert self.model is not None and len(self.optimizers) == 2
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.tmp")
        payload: dict[str, Any] = {
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "preset": self.preset,
            "cfg": asdict(self.model.cfg),  # type: ignore[arg-type]
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "muon": self.optimizers[0].state_dict(),
            "adam": self.optimizers[1].state_dict(),
            "streamer_cursors": list(streamer_cursors) if streamer_cursors is not None else [],
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "extra_meta": dict(extra_meta) if extra_meta is not None else {},
        }
        torch.save(payload, tmp)
        os.replace(tmp, out)
        return out

    @torch.no_grad()
    def load_checkpoint(self, path: Path | str, restore_rng: bool = True) -> dict[str, Any]:
        """Load checkpoint into active `(model, muon, adam)` and restore CPU/CUDA RNG state."""
        assert self.model is not None and len(self.optimizers) == 2
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model_sd = payload.get("model") or payload.get("state_dict")
        if model_sd is None:
            raise KeyError(f"Checkpoint {path} missing 'model'/'state_dict'")
        self.model.load_state_dict(model_sd, strict=True)
        if hasattr(self.model, "readout") and hasattr(self.model.readout, "_eval_w_cache"):
            self.model.readout._eval_w_cache = None  # type: ignore[attr-defined]
        if "muon" in payload:
            self.optimizers[0].load_state_dict(payload["muon"])
        if "adam" in payload:
            self.optimizers[1].load_state_dict(payload["adam"])
        if restore_rng:
            rng_cpu = payload.get("rng_cpu")
            if isinstance(rng_cpu, Tensor):
                torch.set_rng_state(rng_cpu.cpu().to(torch.uint8))
            rng_cuda = payload.get("rng_cuda")
            if self.device.type == "cuda" and isinstance(rng_cuda, Tensor):
                torch.cuda.set_rng_state(rng_cuda.cpu().to(torch.uint8), self.device)
        return payload


__all__ = [
    "WAVE96_ADAPTER_COOLDOWN_FRAC",
    "WAVE96_ADAPTER_GRAD_CLIP",
    "WAVE96_ADAPTER_HEAD_LR",
    "WAVE96_ADAPTER_MUON_LR",
    "WAVE96_ADAPTER_PHASE_LR",
    "WAVE96_ADAPTER_POVM_LR",
    "WAVE96_ADAPTER_SCALAR_LR",
    "WAVE96_ADAPTER_WARMUP_STEPS",
    "WAVE96_PROG_DEFAULT_BATCH_TOKENS",
    "WAVE96_PROG_MICRO_BATCHES",
    "WAVE96_PROG_SEQ_LENS",
    "WAVE96_PROG_TOKEN_FRACS",
    "Wave96ProgressiveSequenceCurriculum",
    "Wave96ProgressiveStage",
    "Wave96SpeedrunAdapter",
    "resolve_wave96_preset",
]
