"""Concrete `SpeedrunModelAdapter` Implementations for Canonical `QuantumDLBlocks` Families (`M2` / `F4`–`F7`).

When to Use This Building Block:
- Imported and re-exported by `qdlblocks.benchmarks.speedrun_harness` to benchmark classical,
  Wave 91 `QubitEnsembleEntangledGPT`, Wave 88/85C `Wave84QuantumDenoiserBatonLM`, Wave 90 `Q1`,
  cold-start `ParsevalMuPNGramSpeedrunGPT`, and M3/M4 (`LoopedQubitEnsembleGPT`,
  `BlockDiffusionQuantumGPT`) architectures under identical zero-data-peek Step-0 legality.

Why It Was Built & Provenance (`Milestone M2` / `Rule 6` / `Rule 3`):
- Isolates per-family model construction, optimizer routing, micro-batch gradient accumulation,
  and chunked evaluation (`Rep64K` and Official `10,485,760`-token Shard-0) without touching any
  frozen model file in `src/qdlblocks/models/`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .active_compute_and_eval_normalizer import count_active_dense_and_sparse_params
from .qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    DEFAULT_VALID_VOCAB_SIZE,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from .shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_ADAPTER_WARMUP_STEPS: int = 40
DEFAULT_ADAPTER_COOLDOWN_FRAC: float = 0.40
DEFAULT_ADAPTER_MIN_LR_RATIO: float = 0.01
DEFAULT_ADAPTER_GRAD_CLIP: float = 1.0
DEFAULT_CLASSICAL_VOCAB_SIZE: int = 50_304
DEFAULT_CLASSICAL_CE_CHUNK_TOKENS: int = 8192
DEFAULT_PARSEVAL_EVAL_MICRO_BATCH: int = 2
DEFAULT_W91_BRIDGE_THETA: float = 1.05
DEFAULT_W91_BRIDGE_THETA_MIN: float = 0.85
DEFAULT_W91_ETA_MAX: float = 0.72
DEFAULT_W91_COND_VAC_INIT: float = 0.10


def compute_adapter_wsd_lr_mult(
    step: int,
    total_steps: int,
    warmup_steps: int = DEFAULT_ADAPTER_WARMUP_STEPS,
    cooldown_fraction: float = DEFAULT_ADAPTER_COOLDOWN_FRAC,
    min_lr_ratio: float = DEFAULT_ADAPTER_MIN_LR_RATIO,
) -> float:
    """Compute Warmup-Stable-Decay LR multiplier in `[min_lr_ratio, 1.0]` (`<= 8` args)."""
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w = max(1, min(int(warmup_steps), max(1, tot // 4)))
    if s <= w:
        return float(s) / float(w)
    cd = max(0.0, min(0.95, float(cooldown_fraction)))
    if cd <= 0.0:
        return 1.0
    tau = float(s) / float(tot)
    q_start = 1.0 - cd
    if tau <= q_start:
        return 1.0
    q_prog = min(1.0, (tau - q_start) / max(1.0e-6, cd))
    flr = max(0.0, min(1.0, float(min_lr_ratio)))
    return max(flr, 1.0 - (1.0 - flr) * q_prog)


@dataclass(frozen=True)
class AdapterRuntimeSettings:
    """Runtime settings propagated to adapters by `SpeedrunHarness` (never includes train shards)."""

    seq_len: int = 1024
    micro_batch_size: int = 4
    batch_tokens: int = 16_384
    eval_batch_size: int = 16
    val_shard_path: Path = DEFAULT_FINEWEB_VAL_PATH
    max_eval_10m_tokens: int = DEFAULT_SHARD0_VAL_TOKENS
    compile_model: bool = True
    total_steps: int = 1000
    synthetic_tokens: int = 0


def _wrap_dispatch_safe_compile(eager_fn: Any) -> Any:
    """Compile `eager_fn(dynamic=False)` while falling back to eager inside `TorchDispatchMode` stacks."""
    comp_fn = torch.compile(eager_fn, dynamic=False)
    return lambda *a, _c=comp_fn, _e=eager_fn, **k: _c(*a, **k) if torch._C._len_torch_dispatch_stack() == 0 else _e(*a, **k)


class _BaseSpeedrunAdapter:
    """Shared base providing LR scheduling, parameter accounting, and lifecycle defaults."""

    name: str = "base_adapter"
    arch_family: str = "quantum"
    model_summary: str = ""
    schedule_label: str = "wsd"
    zero_data_peek_legal: bool = True

    def __init__(self) -> None:
        self.model: nn.Module | None = None
        self.device: torch.device = torch.device("cpu")
        self.optimizers: list[torch.optim.Optimizer] = []
        self.base_lrs: list[list[float]] = []
        self.total_params: int = 0
        self.active_dense_params: int = 0
        self.embed_dim: int = 0
        self.num_layers: int = 0
        self.uses_fp8: bool = False
        self.runtime: AdapterRuntimeSettings = AdapterRuntimeSettings()
        self.grad_clip: float = DEFAULT_ADAPTER_GRAD_CLIP
        self.warmup_steps: int = DEFAULT_ADAPTER_WARMUP_STEPS
        self.cooldown_fraction: float = DEFAULT_ADAPTER_COOLDOWN_FRAC
        self.min_lr_ratio: float = DEFAULT_ADAPTER_MIN_LR_RATIO

    def configure_run(self, config: Any, total_steps: int) -> None:
        """Bind validation and batch shape settings (strictly excluding `train_shard_paths`)."""
        seq_l = int(config.seq_len)
        mb = int(config.micro_batch_size)
        bt = int(getattr(config, "batch_tokens", seq_l * max(1, mb)))
        self.runtime = AdapterRuntimeSettings(
            seq_len=seq_l, micro_batch_size=mb, batch_tokens=max(seq_l * max(1, mb), bt),
            eval_batch_size=int(config.eval_batch_size), val_shard_path=Path(config.val_shard_path),
            max_eval_10m_tokens=int(config.max_eval_10m_tokens), compile_model=bool(config.compile_model),
            total_steps=max(1, int(total_steps)), synthetic_tokens=int(getattr(config, "synthetic_tokens", 0)),
        )

    def _register_built_model(
        self,
        model: nn.Module,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
    ) -> nn.Module:
        self.model = model
        self.device = device
        self.optimizers = list(optimizers)
        self.base_lrs = [[float(pg["lr"]) for pg in opt.param_groups] for opt in self.optimizers]
        bd = count_active_dense_and_sparse_params(model)
        self.total_params = bd.total_params
        self.active_dense_params = bd.active_dense_params
        if self.num_layers <= 0 or self.embed_dim <= 0:
            from .roofline_h100_projector import _infer_hidden_dim, _infer_num_layers

            if self.num_layers <= 0:
                self.num_layers = _infer_num_layers(model)
            if self.embed_dim <= 0:
                self.embed_dim = _infer_hidden_dim(model)
        self.uses_fp8 = bool(
            self.uses_fp8
            or getattr(model, "use_fp8_head", False)
            or getattr(getattr(model, "cfg", None), "use_fp8", False)
        )
        return model

    def prepare_for_step(self, step: int, total_steps: int) -> float:
        """Update WSD LR multiplier across all optimizers before `step_batch`."""
        mult = compute_adapter_wsd_lr_mult(
            step, total_steps, self.warmup_steps, self.cooldown_fraction, self.min_lr_ratio
        )
        for opt, b_lrs in zip(self.optimizers, self.base_lrs):
            for pg, base_lr in zip(opt.param_groups, b_lrs):
                pg["lr"] = base_lr * mult
        return mult

    def finalize_step(self, step: int, total_steps: int) -> None:
        """Optional post-step hook (e.g., phase wrapping or Kraus retraction)."""
        _ = (step, total_steps)

    def activate_post_step0_compile(self) -> None:
        """Optional post-Step-0 `torch.compile` hook invoked after determinism check."""

    def eval_context(self) -> Any:
        """Optional evaluation context manager (e.g., EMA shadow swap)."""
        return nullcontext()

    def _run_backward_and_step(self, batch: tuple[Tensor, Tensor], loss_fn: Any) -> Tensor:
        """Micro-batched gradient accumulation + clipping + optimizer step (`<= 8` args)."""
        assert self.model is not None
        self.model.train()
        xb_cpu, yb_cpu = batch
        xb = xb_cpu.to(device=self.device, dtype=torch.long, non_blocking=True)
        yb = yb_cpu.to(device=self.device, dtype=torch.long, non_blocking=True)
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

        bsz = int(xb.size(0))
        mb = max(1, min(bsz, int(self.runtime.micro_batch_size)))
        amp_on = self.device.type == "cuda"
        loss_acc = torch.zeros((), device=self.device, dtype=torch.float32)

        for m0 in range(0, bsz, mb):
            m1 = min(bsz, m0 + mb)
            w_mb = float(m1 - m0) / float(bsz)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_on):
                mb_loss = loss_fn(xb[m0:m1], yb[m0:m1])
            (mb_loss * w_mb).backward()
            loss_acc = loss_acc + mb_loss.detach().float() * w_mb

        if self.grad_clip > 0.0:
            params = [p for p in self.model.parameters() if p.requires_grad]
            if params:
                torch.nn.utils.clip_grad_norm_(params, max_norm=float(self.grad_clip))
        for opt in self.optimizers:
            opt.step()
        return loss_acc.detach()

    @torch.no_grad()
    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        assert self.model is not None
        res = evaluate_qubit_ensemble_rep64k(
            self.model, eval_pack=val_tokens, seq_len=self.runtime.seq_len, batch_size=self.runtime.eval_batch_size
        )
        return float(res["val_ce"])

    @torch.no_grad()
    def eval_official_10m(self) -> dict[str, Any]:
        assert self.model is not None
        return evaluate_qubit_ensemble_shard0_validation(
            self.model,
            val_tokens=self.runtime.val_shard_path,
            max_eval_tokens=self.runtime.max_eval_10m_tokens,
            batch_size=self.runtime.eval_batch_size,
            seq_len=self.runtime.seq_len,
        )


class ClassicalSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Zero-data-peek `CompiledLeaderboardClassicalGPT` empirical speedrun anchor (`F5`)."""

    arch_family = "classical_modded_nanogpt"

    def __init__(
        self,
        name: str = "classical_modded_anchor",
        preset: str = "leaderboard_12l",
        model_cfg: Any | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.preset = preset
        self.custom_cfg = model_cfg
        self.zero_data_peek_legal = True
        self.grad_clip = 0.0

    def _resolve_cfg(self) -> Any:
        from ..models.compiled_leaderboard_classical_gpt import CompiledLeaderboardClassicalConfig

        if self.custom_cfg is not None:
            return self.custom_cfg
        seq_t = max(128, int(self.runtime.seq_len))
        if self.preset == "tiny":
            return CompiledLeaderboardClassicalConfig(
                vocab_size=DEFAULT_CLASSICAL_VOCAB_SIZE,
                embed_dim=128,
                num_heads=4,
                num_layers=2,
                hidden_dim=256,
                max_seq_len=max(128, seq_t),
                num_value_embeddings=1,
                skip_attn_layers=(),
                long_window_layers=(0, 1),
                use_flex_doc_swc=False,
                bfloat16_weights=False,
            )
        return CompiledLeaderboardClassicalConfig(max_seq_len=max(1024, seq_t))

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from ..models.compiled_leaderboard_classical_gpt import (
            CompiledLeaderboardClassicalGPT,
            build_compiled_leaderboard_optimizers,
        )

        cfg = self._resolve_cfg()
        if device.type != "cuda" and getattr(cfg, "bfloat16_weights", False):
            from dataclasses import replace

            cfg = replace(cfg, bfloat16_weights=False, use_flex_doc_swc=False)
        model = CompiledLeaderboardClassicalGPT(cfg).to(device)
        muon_opt, adam_opt = build_compiled_leaderboard_optimizers(model)
        self.num_layers = int(cfg.num_layers)
        self.embed_dim = int(cfg.embed_dim)
        self.uses_fp8 = bool(getattr(cfg, "use_fp8", False))
        self.model_summary = f"CompiledLeaderboardClassicalGPT({cfg.num_layers}L, d={cfg.embed_dim}, H={cfg.num_heads})"
        return self._register_built_model(model, [muon_opt, adam_opt], device)

    def activate_post_step0_compile(self) -> None:
        if (
            self.model is not None
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_backbone")
        ):
            self.model.enable_compiled_backbone(dynamic=False)

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            _, loss = self.model(xb_mb, targets=yb_mb, return_logits=False)  # type: ignore[misc]
            assert loss is not None
            return loss

        return self._run_backward_and_step(batch, _loss_fn)

    @torch.no_grad()
    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        """Evaluate exact `(x_all, y_all)` `Rep64K` pack using softcap chunked CE."""
        assert self.model is not None
        was_tr = self.model.training
        self.model.eval()
        x_all, y_all = val_tokens
        n_seqs = int(x_all.size(0))
        b_step = max(1, int(self.runtime.eval_batch_size))
        w_lm = self.model.lm_head.weight  # type: ignore[union-attr]
        v_eff = min(DEFAULT_VALID_VOCAB_SIZE, int(w_lm.size(0)))
        work_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        w_work = w_lm[:v_eff].to(dtype=work_dtype)
        softcap = float(getattr(getattr(self.model, "cfg", None), "logit_softcap", 15.0))
        inv_sc = (1.0 / softcap) if softcap > 0.0 else 0.0

        tot_nll = 0.0
        tot_tok = 0
        for b0 in range(0, n_seqs, b_step):
            b1 = min(n_seqs, b0 + b_step)
            xb = x_all[b0:b1].to(device=self.device, dtype=torch.long).clamp(0, v_eff - 1)
            yb = y_all[b0:b1].to(device=self.device, dtype=torch.long).clamp(0, v_eff - 1)
            with torch.amp.autocast(device_type=self.device.type, dtype=work_dtype, enabled=(self.device.type == "cuda")):
                x_fin = self.model.forward_features(xb)  # type: ignore[operator]
            x_flat = x_fin.reshape(-1, x_fin.size(-1)).to(dtype=work_dtype)
            y_flat = yb.reshape(-1)
            for c0 in range(0, x_flat.size(0), DEFAULT_CLASSICAL_CE_CHUNK_TOKENS):
                c1 = min(x_flat.size(0), c0 + DEFAULT_CLASSICAL_CE_CHUNK_TOKENS)
                logits_c = F.linear(x_flat[c0:c1], w_work).float()
                if softcap > 0.0:
                    logits_c = softcap * torch.tanh(logits_c * inv_sc)
                tot_nll += float(F.cross_entropy(logits_c, y_flat[c0:c1], reduction="sum").item())
                tot_tok += int(c1 - c0)
        if was_tr:
            self.model.train()
        return tot_nll / float(max(1, tot_tok))

    @torch.no_grad()
    def eval_official_10m(self) -> dict[str, Any]:
        from ..models.compiled_leaderboard_classical_gpt import evaluate_compiled_leaderboard_validation

        assert self.model is not None
        return evaluate_compiled_leaderboard_validation(
            self.model,
            val_tokens=self.runtime.val_shard_path,
            val_tokens_budget=self.runtime.max_eval_10m_tokens,
            batch_size=self.runtime.eval_batch_size,
            seq_len=min(self.runtime.seq_len, 1024),
        )


class QubitEnsembleSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Wave 91 Post-Pivot Penalty-Free `QubitEnsembleEntangledGPT` Speedrun Adapter (`F7`)."""

    arch_family = "qubit_ensemble_entangled"

    def __init__(
        self,
        name: str = "w91_qubit_ensemble_10l",
        preset: str = "w91_10l_1_4",
        model_cfg: Any | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.preset = preset
        self.custom_cfg = model_cfg
        self.compile_summary: dict[str, Any] | None = None
        self.zero_data_peek_legal = True

    def _resolve_cfg(self) -> Any:
        from ..models.qubit_ensemble_entangled_gpt import QubitEnsembleModelConfig

        if self.custom_cfg is not None:
            return self.custom_cfg
        seq_t = max(64, int(self.runtime.seq_len))
        if self.preset == "tiny":
            return QubitEnsembleModelConfig(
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
                readout_norm_mode="free_004",
                qkv_proj_mode="unconstrained_split",
                num_ve_banks=1,
                max_seq_len=max(128, seq_t),
                window_size=min(128, seq_t),
                cond_inject_purity_ceil=0.0,
            )
        return QubitEnsembleModelConfig(
            num_layers=10,
            macro_schedule="1:4",
            lift_mode="kronecker",
            pairing_mode="born_butterfly",
            readout_mode="coupled_proto",
            readout_norm_mode="free_004",
            multi_fiber_readout=True,
            use_coincidence_gate=True,
            log_gain_min=-1.0,
            step_sync_zipf_update=True,
            center_unigram_prior=True,
            num_prototypes=256,
            proto_log_tau_max=5.0,
            qkv_proj_mode="unconstrained_split",
            num_registers=24,
            qubits_per_register=4,
            subspace_dim=16,
            num_phases=96,
            rays_per_register=16,
            bond_dim=2,
            num_attn_heads=12,
            window_size=512,
            cond_window_pattern="hybrid_3_1",
            cond_schur_mode="light",
            use_channel_mlp=True,
            mlp_expansion=2.0,
            channel_mlp_mode="v8_active",
            channel_mlp_placement="conditioning_only",
            tebd_bridge_theta=DEFAULT_W91_BRIDGE_THETA,
            tebd_bridge_theta_min=DEFAULT_W91_BRIDGE_THETA_MIN,
            freeze_tebd_bridge=True,
            use_xsa=True,
            cond_vac_init=DEFAULT_W91_COND_VAC_INIT,
            cond_inject_eta_max=DEFAULT_W91_ETA_MAX,
            cond_inject_purity_ceil=0.0,
            use_bigram_smear=True,
            ve_mode="continuous_bottleneck",
            ve_bottleneck_dim=128,
            shared_ve_banks=True,
            num_ve_banks=4,
            use_ve_proj=True,
            use_copy_gate=True,
            use_psi0_highway=True,
            max_seq_len=max(1024, seq_t),
        )

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from ..models.qubit_ensemble_entangled_gpt import QubitEnsembleEntangledGPT
        from .qubit_ensemble_runner import QubitEnsembleOptConfig, build_qubit_ensemble_optimizers

        cfg = self._resolve_cfg()
        model = QubitEnsembleEntangledGPT(cfg).to(device)
        opt_cfg = QubitEnsembleOptConfig(
            use_tail_ema=False,
            enable_fast_ema=False,
            cooldown_fraction=self.cooldown_fraction,
        )
        bundle = build_qubit_ensemble_optimizers(
            model, opt_cfg=opt_cfg, num_layers=cfg.num_layers, batch_tokens=max(256, self.runtime.seq_len * 4)
        )
        opts = [o for o in (bundle.muon_opt, bundle.adam_opt) if o is not None]
        self.model_summary = (
            f"QubitEnsemble({cfg.num_layers}L {cfg.macro_schedule}, {cfg.num_registers}x{cfg.subspace_dim}, "
            f"chi={cfg.bond_dim}, penalty_free)"
        )
        return self._register_built_model(model, opts, device)

    def activate_post_step0_compile(self) -> dict[str, Any] | None:
        """Compile pure-tensor W91 conditioning/MLP/readout regions post-Step-0 without touching frozen code."""
        if self.compile_summary is not None:
            return dict(self.compile_summary)
        if self.model is None or not self.runtime.compile_model or self.device.type != "cuda":
            return None
        from ..layers.qubit_conditioning_block import QuantumConditioningBlock

        m = self.model
        compiled_regions: list[str] = []
        for attr in ("read_in", "ve_generator", "ve_proj"):
            sub = getattr(m, attr, None)
            if sub is not None and hasattr(sub, "compile"):
                sub.compile(dynamic=False)
                compiled_regions.append(attr)
        for blk in getattr(m, "blocks", ()):
            if isinstance(blk, QuantumConditioningBlock):
                blk.forward_with_vac = _wrap_dispatch_safe_compile(blk.forward_with_vac)  # type: ignore[method-assign]
                compiled_regions.append("cond_forward_with_vac")
        for mlp in getattr(m, "channel_mlps", ()):
            mlp.compile(dynamic=False)
            compiled_regions.append("channel_mlp")
        for br in getattr(m, "unet_bridges", ()):
            if br is not None:
                br.compile(dynamic=False)
                compiled_regions.append("unet_bridge")
        ro = getattr(m, "readout", None)
        if ro is not None and hasattr(ro, "extract_readout_features"):
            ro.extract_readout_features = _wrap_dispatch_safe_compile(ro.extract_readout_features)  # type: ignore[method-assign]
            compiled_regions.append("readout_features")
        self.compile_summary = {
            "compiled_regions": compiled_regions,
            "skipped_eager": ["QuantumCoherentBlock (46 dispatch-stack breaks in frozen TEBD + Axis2)"],
            "dynamic": False,
        }
        return dict(self.compile_summary)

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            loss, _ = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
            return loss

        loss = self._run_backward_and_step(batch, _loss_fn)
        raw_m = getattr(self.model, "_orig_mod", self.model)
        if getattr(getattr(raw_m, "cfg", None), "step_sync_zipf_update", False) and hasattr(
            raw_m, "update_zipf_from_step_targets_"
        ):
            raw_m.update_zipf_from_step_targets_(batch[1].to(self.device))
        return loss

    def finalize_step(self, step: int, total_steps: int) -> None:
        from .qubit_v8_opt_helpers import wrap_all_phase_tables_

        _ = (step, total_steps)
        if self.model is not None:
            wrap_all_phase_tables_(self.model)


class Wave88KetFlowSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Wave 88/85C `Wave84QuantumDenoiserBatonLM` + `Wave88BoundedResidualSchurBlock` (`F7`)."""

    arch_family = "wave88_ketflow_quantum"

    def __init__(self, name: str = "w88_w85_ketflow_quantum", preset: str = "local_6l_d256") -> None:
        super().__init__()
        self.name = name
        self.preset = preset
        self.zero_data_peek_legal = True

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from .wave84_lindblad_denoiser_and_riemannian_flow import (
            LexicalHashPriorKind,
            LindbladCorruptionKind,
            RiemannianRefinementKind,
            Wave84DiffusionSpec,
        )
        from .wave88_bounded_residual_deep_narrow_lab import (
            Wave88ResidualEnvelopeMode,
            build_wave88_bounded_ketflow_adapter,
        )

        if self.preset == "g4_12l_d512":
            n_lay, d_c, n_ve, seq_t = 12, 512, 3, max(1024, self.runtime.seq_len)
        elif self.preset == "local_20l_d256":
            n_lay, d_c, n_ve, seq_t = 20, 256, 4, max(1024, self.runtime.seq_len)
        else:
            n_lay, d_c, n_ve, seq_t = 6, 256, 2, max(1024, self.runtime.seq_len)

        spec = Wave84DiffusionSpec(
            num_layers=n_lay,
            complex_dim=d_c,
            seq_len=seq_t,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.NONE,
            lindblad_mode=LindbladCorruptionKind.NONE,
            refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
            lindblad_tau_max=0.0,
        )
        legacy_adapter, _ = build_wave88_bounded_ketflow_adapter(
            diff_spec=spec,
            envelope_mode=Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY,
            device=device,
            run_key=self.name,
            micro_batch_size=self.runtime.micro_batch_size,
            warmup_steps=self.warmup_steps,
        )
        self.model_summary = f"Wave88KetFlow({n_lay}L, d_c={d_c}, ve={n_ve}, zero_peek)"
        return self._register_built_model(legacy_adapter.w84_model, list(legacy_adapter.optimizers), device)

    def activate_post_step0_compile(self) -> None:
        if self.model is not None and self.runtime.compile_model and self.device.type == "cuda":
            from .wave87_depth_aspect_and_jacobian_lab import _PerBlockCompiledTrunkRunner

            self.model._compiled_ve_trunk_fn = _PerBlockCompiledTrunkRunner(self.model)  # type: ignore[attr-defined]
            if hasattr(self.model, "enable_compilation"):
                self.model.enable_compilation()  # type: ignore[operator]

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            _, loss = self.model(xb_mb, targets=yb_mb, ingest_online=False, return_logits=False)
            assert loss is not None
            return loss

        loss = self._run_backward_and_step(batch, _loss_fn)
        if hasattr(self.model, "ingest_online_unigram_batch"):
            self.model.ingest_online_unigram_batch(batch[0].to(self.device))  # type: ignore[operator]
        return loss


class Wave90DeepQuantumSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Wave 90 Pure-Quantum `Wave90DeepQuantumLM` (`Q1` zero-peek vs `Q2` shard-peek check)."""

    arch_family = "wave90_pure_quantum"

    def __init__(self, name: str = "w90a_q1_unitary_born", arm_id: str = "w90a") -> None:
        super().__init__()
        self.name = name
        self.arm_id = arm_id
        self.compile_summary: dict[str, Any] | None = None
        self.zero_data_peek_legal = arm_id.lower() != "w90c"

    def activate_post_step0_compile(self) -> dict[str, Any] | None:
        """Compile W90 blocks and UNet bridges post-Step-0 without mutating frozen `state_dict` keys."""
        if self.compile_summary is not None:
            return dict(self.compile_summary)
        if self.model is None or not self.runtime.compile_model or self.device.type != "cuda":
            return None
        compiled = 0
        for blk in getattr(self.model, "blocks", ()):
            blk.compile(dynamic=False)
            compiled += 1
        for br in getattr(self.model, "unet_bridges", ()):
            if br is not None:
                br.compile(dynamic=False)
                compiled += 1
        self.compile_summary = {"compiled_submodules": compiled, "dynamic": False}
        return dict(self.compile_summary)

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from .wave90_deep_pure_quantum_lab import build_wave90_quantum_optimizers
        from .wave90_deep_pure_quantum_models import (
            Wave90ArmVariant,
            Wave90DeepQuantumLM,
            get_wave90_arm_spec,
        )

        arm_map = {
            "w90a": Wave90ArmVariant.W90A_6L_Q1_UNITARY_BORN,
            "w90b": Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN,
            "w90c": Wave90ArmVariant.W90C_6L_Q2_E2E_POLY_BORN,
            "w90d": Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN,
            "w90e": Wave90ArmVariant.W90E_6L_Q3_PURE_DENSITY,
            "w90f": Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY,
        }
        arm_key = self.arm_id.lower()
        if arm_key not in arm_map:
            raise ValueError(f"Unknown Wave90 arm_id: {self.arm_id!r}")
        spec = get_wave90_arm_spec(arm_map[arm_key])
        model = Wave90DeepQuantumLM(spec).to(device)
        opts, _ = build_wave90_quantum_optimizers(model)
        self.model_summary = f"Wave90({spec.num_layers}L, d_c={spec.complex_dim}, {spec.paradigm.value})"
        return self._register_built_model(model, opts, device)

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None
        return self._run_backward_and_step(batch, lambda xb_mb, yb_mb: self.model.forward_loss(xb_mb, yb_mb))  # type: ignore[operator]


class ParsevalMuPSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Wave 28/29 `ParsevalMuPNGramSpeedrunGPT` (`cold_start` legal vs `ppmi_svd` illegal)."""

    arch_family = "parseval_mup_dyadic"

    def __init__(
        self,
        name: str = "parseval_mup_coldstart",
        init_mode: str = "cold_start",
        embed_dim: int = 256,
        num_layers: int = 6,
    ) -> None:
        super().__init__()
        self.name = name
        self.init_mode = init_mode
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.zero_data_peek_legal = init_mode == "cold_start"

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from ..models.parseval_mup_ngram_speedrun_gpt import (
            ParsevalMuPNGramSpeedrunConfig,
            ParsevalMuPNGramSpeedrunGPT,
            build_parseval_mup_ngram_optimizers,
        )

        cfg = ParsevalMuPNGramSpeedrunConfig(
            embed_dim=self.embed_dim,
            num_layers=self.num_layers,
            num_heads=max(2, self.embed_dim // 64),
            block_size=max(512, int(self.runtime.seq_len)),
            mid_detail_dim=max(32, self.embed_dim // 2),
            fine_detail_dim=max(16, self.embed_dim // 4),
        )
        model = ParsevalMuPNGramSpeedrunGPT(cfg).to(device)
        if self.init_mode == "cold_start":
            model.ngram_proj.disable_projector()
        muon_opt, adam_opt = build_parseval_mup_ngram_optimizers(model)
        self.model_summary = f"ParsevalMuP({cfg.num_layers}L, d={cfg.embed_dim}, init={self.init_mode})"
        return self._register_built_model(model, [muon_opt, adam_opt], device)

    def prepare_for_step(self, step: int, total_steps: int) -> float:
        mult = super().prepare_for_step(step, total_steps)
        if self.model is not None and hasattr(self.model, "set_training_progress"):
            self.model.set_training_progress(float(step) / float(max(1, total_steps)))  # type: ignore[operator]
        return mult

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            _, loss = self.model(xb_mb, targets=yb_mb, return_logits=False)
            assert loss is not None
            return loss

        return self._run_backward_and_step(batch, _loss_fn)

    def finalize_step(self, step: int, total_steps: int) -> None:
        _ = total_steps
        if self.model is not None and step % 4 == 0 and hasattr(self.model, "retract_kraus_generators"):
            self.model.retract_kraus_generators()  # type: ignore[operator]

    @torch.no_grad()
    def _eval_packed(self, x_all: Tensor, y_all: Tensor) -> dict[str, float]:
        assert self.model is not None
        was_tr = self.model.training
        self.model.eval()
        tot_nll = 0.0
        tot_ok = 0
        tot_tok = 0
        mb = min(DEFAULT_PARSEVAL_EVAL_MICRO_BATCH, max(1, int(self.runtime.eval_batch_size)))
        v_eff = DEFAULT_VALID_VOCAB_SIZE
        for b0 in range(0, x_all.size(0), mb):
            b1 = min(x_all.size(0), b0 + mb)
            xb = x_all[b0:b1].to(self.device, dtype=torch.long).clamp(0, v_eff - 1)
            yb = y_all[b0:b1].to(self.device, dtype=torch.long).clamp(0, v_eff - 1)
            logits, _ = self.model(xb, targets=None, return_logits=True)
            assert logits is not None
            lg_v = logits[..., :v_eff].float().reshape(-1, v_eff)
            yv = yb.reshape(-1)
            tot_nll += float(F.cross_entropy(lg_v, yv, reduction="sum").item())
            tot_ok += int((lg_v.argmax(dim=-1) == yv).sum().item())
            tot_tok += int(yv.numel())
        if was_tr:
            self.model.train()
        ce = tot_nll / float(max(1, tot_tok))
        return {
            "val_ce": round(ce, 6),
            "val_ppl": round(math.exp(min(20.0, ce)), 4),
            "top1_acc": round(100.0 * float(tot_ok) / float(max(1, tot_tok)), 4),
            "eval_tokens": float(tot_tok),
        }

    @torch.no_grad()
    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        return float(self._eval_packed(val_tokens[0], val_tokens[1])["val_ce"])

    @torch.no_grad()
    def eval_official_10m(self) -> dict[str, Any]:
        mm = np.memmap(self.runtime.val_shard_path, dtype=np.uint16, mode="r", offset=1024)
        seq_t = int(self.runtime.seq_len)
        n_avail = min(len(mm) - 1, int(self.runtime.max_eval_10m_tokens))
        n_seq = max(1, n_avail // seq_t)
        arr = np.asarray(mm[: n_seq * seq_t + 1], dtype=np.int64)
        x_all = torch.from_numpy(arr[:-1]).view(n_seq, seq_t)
        y_all = torch.from_numpy(arr[1:]).view(n_seq, seq_t)
        return self._eval_packed(x_all, y_all)


class LoopedQubitEnsembleSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Duck-typed M3 `LoopedQubitEnsembleGPT` adapter (`PROJECT.md` Interface Contract)."""

    arch_family = "looped_qubit_ensemble"

    def __init__(
        self,
        name: str = "looped_qubit_ensemble",
        model_cfg: Any | None = None,
        compile_model: bool = True,
        curriculum_schedule: Any | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.custom_cfg = model_cfg
        self.compile_model = bool(compile_model)
        self.curriculum_schedule = curriculum_schedule
        self.compile_summary: dict[str, Any] | None = None
        self.curriculum_transitions: list[dict[str, Any]] = []
        self._base_windows: dict[int, int] = {}
        self._max_wall_s: float = 0.0
        self._accum_train_wall_s: float = 0.0
        self.zero_data_peek_legal = True

    def configure_run(self, config: Any, total_steps: int) -> None:
        """Bind runtime settings and reset curriculum wall-clock tracking."""
        super().configure_run(config, total_steps)
        self._max_wall_s = float(getattr(config, "max_wall_s", 0.0))
        self._accum_train_wall_s = 0.0
        self.curriculum_transitions = []

    def activate_post_step0_compile(self) -> None:
        """Compile safe regional/per-block submodules AFTER Step-0 determinism and audit checks."""
        if (
            self.model is not None
            and self.compile_model
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_blocks")
        ):
            self.compile_summary = self.model.enable_compiled_blocks(dynamic=False)  # type: ignore[operator]

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from ..layers.looped_curriculum import (
            apply_looped_curriculum_stage_,
            capture_conditioning_window_map,
        )
        from ..models.looped_qubit_ensemble_gpt import (  # type: ignore[import-not-found]
            LoopedQubitEnsembleConfig,
            LoopedQubitEnsembleGPT,
        )

        cfg = self.custom_cfg if self.custom_cfg is not None else LoopedQubitEnsembleConfig()
        model = LoopedQubitEnsembleGPT(cfg).to(device)
        self._base_windows = capture_conditioning_window_map(model)
        if self.curriculum_schedule is not None:
            st0 = self.curriculum_schedule.resolve_stage(0.0)
            apply_looped_curriculum_stage_(
                model, st0, base_windows=self._base_windows, final_window_mode=self.curriculum_schedule.final_window_mode
            )
        if hasattr(model, "build_optimizers"):
            opts = list(model.build_optimizers())
        else:
            from .qubit_ensemble_runner import QubitEnsembleOptConfig, build_qubit_ensemble_optimizers

            b = build_qubit_ensemble_optimizers(
                model, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=False, enable_fast_ema=False)
            )
            opts = [o for o in (b.muon_opt, b.adam_opt) if o is not None]
        self.model_summary = f"LoopedQubitEnsembleGPT(loops={getattr(cfg, 'num_loops', '?')})"
        return self._register_built_model(model, opts, device)

    def prepare_for_step(self, step: int, total_steps: int) -> float:
        mult = super().prepare_for_step(step, total_steps)
        if self.curriculum_schedule is not None and self.model is not None:
            from ..layers.looped_curriculum import apply_looped_curriculum_stage_

            st = self.curriculum_schedule.resolve_stage_for_step(
                step, total_steps, elapsed_wall_s=self._accum_train_wall_s, max_wall_s=self._max_wall_s
            )
            info = apply_looped_curriculum_stage_(
                self.model, st, base_windows=self._base_windows, final_window_mode=self.curriculum_schedule.final_window_mode
            )
            if info["changed"] or step == 1:
                rec = {**info, "step": int(step), "elapsed_train_wall_s": round(self._accum_train_wall_s, 3)}
                self.curriculum_transitions.append(rec)
                print(
                    f"[{self.name}] Curriculum Stage {info['stage_idx']} @ step {step} "
                    f"(wall={self._accum_train_wall_s:.1f}s): K={info['num_loops']}, W={info['window_size']}",
                    flush=True,
                )
        return mult

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        import time as _time

        assert self.model is not None
        track_wall = self.curriculum_schedule is not None and self._max_wall_s > 0.0
        if track_wall and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = _time.perf_counter() if track_wall else 0.0

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            if hasattr(self.model, "forward_loss"):
                out = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
                return out[0] if isinstance(out, tuple) else out
            out = self.model(xb_mb, targets=yb_mb)
            return out[1] if isinstance(out, tuple) and len(out) >= 2 else out  # type: ignore[return-value]

        loss = self._run_backward_and_step(batch, _loss_fn)
        raw_m = getattr(self.model, "_orig_mod", self.model)
        if getattr(getattr(raw_m, "cfg", None), "step_sync_zipf_update", False) and hasattr(
            raw_m, "update_zipf_from_step_targets_"
        ):
            raw_m.update_zipf_from_step_targets_(batch[1].to(self.device))
        if track_wall:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self._accum_train_wall_s += max(0.0, _time.perf_counter() - t0)
        return loss

    def finalize_step(self, step: int, total_steps: int) -> None:
        from .qubit_v8_opt_helpers import wrap_all_phase_tables_

        _ = (step, total_steps)
        if self.model is not None:
            wrap_all_phase_tables_(self.model)


class BlockDiffusionSpeedrunAdapter(_BaseSpeedrunAdapter):
    """Duck-typed M4 `BlockDiffusionQuantumGPT` adapter (`PROJECT.md` Interface Contract)."""

    arch_family = "block_diffusion_quantum"

    def __init__(
        self,
        name: str = "block_diffusion_quantum",
        model_cfg: Any | None = None,
        compile_model: bool = True,
        prove_it_mode: str | None = None,
        init_state_dict: dict[str, Tensor] | None = None,
        schedule_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.custom_cfg = model_cfg
        self.compile_model = bool(compile_model)
        self.prove_it_mode = prove_it_mode
        self.init_state_dict = init_state_dict
        self.schedule_cfg = dict(schedule_cfg or {})
        self.compile_summary: dict[str, Any] | None = None
        self._max_wall_s, self._accum_train_wall_s, self._active_future_alpha, self._active_window = 0.0, 0.0, 1.0, -1
        self.captured_state_dict: dict[str, Tensor] | None = None
        self.captured_wall_s: float = 0.0
        self.zero_data_peek_legal = True
        if self.init_state_dict is not None:
            self.warmup_steps, self.cooldown_fraction = 5, 0.50

    def configure_run(self, config: Any, total_steps: int) -> None:
        """Bind runtime settings and reset Prove-It-#3 wall-clock progress trackers."""
        super().configure_run(config, total_steps)
        self._max_wall_s = float(getattr(config, "max_wall_s", 0.0))
        self._accum_train_wall_s, self._active_future_alpha, self._active_window = 0.0, 1.0, -1
        self.captured_state_dict, self.captured_wall_s = None, 0.0

    def activate_post_step0_compile(self) -> None:
        """Compile pure-tensor Track B submodules post-Step-0 without mutating `state_dict` keys."""
        if (
            self.model is not None
            and self.compile_model
            and self.runtime.compile_model
            and self.device.type == "cuda"
            and hasattr(self.model, "enable_compiled_blocks")
        ):
            self.compile_summary = self.model.enable_compiled_blocks(dynamic=False)  # type: ignore[operator]

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        from ..models.block_diffusion_quantum_gpt import (  # type: ignore[import-not-found]
            BlockDiffusionQuantumConfig,
            BlockDiffusionQuantumGPT,
        )

        cfg = self.custom_cfg if self.custom_cfg is not None else BlockDiffusionQuantumConfig()
        model = BlockDiffusionQuantumGPT(cfg).to(device)
        if self.init_state_dict is not None:
            model.load_state_dict(self.init_state_dict, strict=True)
        if hasattr(model, "build_optimizers"):
            opts = list(model.build_optimizers())
        else:
            from .qubit_ensemble_runner import QubitEnsembleOptConfig, build_qubit_ensemble_optimizers

            b = build_qubit_ensemble_optimizers(
                model,
                opt_cfg=QubitEnsembleOptConfig(
                    warmup_steps=min(self.warmup_steps, max(2, int(self.runtime.total_steps) // 10)),
                    use_tail_ema=False,
                    enable_fast_ema=False,
                    cooldown_fraction=self.cooldown_fraction,
                ),
                num_layers=int(cfg.num_layers),
                batch_tokens=max(
                    256,
                    max(int(self.runtime.batch_tokens), int(self.runtime.seq_len) * max(1, int(self.runtime.micro_batch_size))),
                ),
            )
            opts = [o for o in (b.muon_opt, b.adam_opt) if o is not None]
        self.num_layers = int(cfg.num_layers)
        self.embed_dim = int(2 * cfg.complex_dim)
        arm_str = getattr(getattr(cfg, "corruption_arm", None), "value", getattr(cfg, "corruption_arm", "?"))
        self.model_summary = (
            f"BlockDiffusionQuantumGPT({cfg.num_layers}L, {cfg.num_registers}x{cfg.subspace_dim}, "
            f"arm={arm_str}, blk={cfg.block_size})"
        )
        return self._register_built_model(model, opts, device)

    def prepare_for_step(self, step: int, total_steps: int) -> float:
        mult = super().prepare_for_step(step, total_steps)
        if self.model is not None and self.prove_it_mode is not None:
            frac = (self._accum_train_wall_s / self._max_wall_s) if self._max_wall_s > 0.0 else (float(step - 1) / float(max(1, total_steps)))
            frac = max(0.0, min(1.0, float(frac)))
            if self.prove_it_mode == "arm_a_ar_warmup":
                w = 64 if frac < 0.15 else (512 if frac < 0.35 else None)
                if w != self._active_window and hasattr(self.model, "set_conditioning_windows_"):
                    self.model.set_conditioning_windows_(w)  # type: ignore[operator]
                    self._active_window = w
            elif self.prove_it_mode == "arm_b_diff_to_ar":
                s1 = float(self.schedule_cfg.get("stage1_frac", 0.60))
                s2 = float(self.schedule_cfg.get("anneal_end_frac", 0.70))
                if frac < s1:
                    self._active_future_alpha = 1.0
                elif frac < s2:
                    self._active_future_alpha = max(0.0, 1.0 - (frac - s1) / max(1.0e-6, s2 - s1))
                else:
                    self._active_future_alpha = 0.0
        return mult

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None
        t_start = time.perf_counter()

        def _loss_fn(xb_mb: Tensor, yb_mb: Tensor) -> Tensor:
            if self.prove_it_mode == "arm_b_diff_to_ar" and hasattr(self.model, "forward_1l_annealed"):
                t_rng = tuple(self.schedule_cfg.get("t_range", (0.35, 0.85)))
                loss, _ = self.model.forward_1l_annealed(  # type: ignore[operator]
                    xb_mb, yb_mb, t_range=(float(t_rng[0]), float(t_rng[1])), future_alpha=self._active_future_alpha
                )
                return loss
            loss, _ = self.model.forward_loss(xb_mb, yb_mb)  # type: ignore[operator]
            return loss

        loss = self._run_backward_and_step(batch, _loss_fn)
        self._accum_train_wall_s += max(0.0, time.perf_counter() - t_start)
        raw_m = getattr(self.model, "_orig_mod", self.model)
        if getattr(getattr(raw_m, "cfg", None), "step_sync_zipf_update", False) and hasattr(
            raw_m, "update_zipf_from_step_targets_"
        ):
            raw_m.update_zipf_from_step_targets_(batch[1].to(self.device))
        return loss

    def finalize_step(self, step: int, total_steps: int) -> None:
        from .qubit_v8_opt_helpers import wrap_all_phase_tables_

        _ = (step, total_steps)
        if self.model is not None:
            raw_m = getattr(self.model, "_orig_mod", self.model)
            if hasattr(raw_m, "wrap_phases_"):
                raw_m.wrap_phases_()  # type: ignore[operator]
            else:
                wrap_all_phase_tables_(self.model)
            cap_frac = float(self.schedule_cfg.get("capture_frac", 0.0))
            if cap_frac > 0.0 and self.captured_state_dict is None:
                frac = (self._accum_train_wall_s / self._max_wall_s) if self._max_wall_s > 0.0 else (float(step) / float(max(1, total_steps)))
                if frac >= cap_frac:
                    self.captured_state_dict = {k: v.detach().cpu().clone() for k, v in raw_m.state_dict().items()}
                    self.captured_wall_s = float(self._accum_train_wall_s)

    @torch.no_grad()
    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        assert self.model is not None
        eval_chunk = int(getattr(getattr(self.model, "cfg", None), "eval_vocab_chunk_size", 4096))
        if hasattr(self.model, "extract_readout_features") or hasattr(self.model, "evaluate_chunked_nll_and_top1"):
            return float(
                evaluate_qubit_ensemble_rep64k(
                    self.model,
                    eval_pack=val_tokens,
                    seq_len=self.runtime.seq_len,
                    batch_size=self.runtime.eval_batch_size,
                    eval_vocab_chunk_size=eval_chunk,
                )["val_ce"]
            )
        x_all, y_all = val_tokens
        out = self.model.forward_ar(x_all.to(self.device))  # type: ignore[operator]
        logits = out[0] if isinstance(out, tuple) else out
        return float(F.cross_entropy(logits[..., :DEFAULT_VALID_VOCAB_SIZE].reshape(-1, DEFAULT_VALID_VOCAB_SIZE).float(), y_all.to(self.device).reshape(-1)).item())

    @torch.no_grad()
    def eval_official_10m(self) -> dict[str, Any]:
        assert self.model is not None
        eval_chunk = int(getattr(getattr(self.model, "cfg", None), "eval_vocab_chunk_size", 4096))
        return evaluate_qubit_ensemble_shard0_validation(
            self.model,
            val_tokens=self.runtime.val_shard_path,
            max_eval_tokens=self.runtime.max_eval_10m_tokens,
            batch_size=self.runtime.eval_batch_size,
            seq_len=self.runtime.seq_len,
            eval_vocab_chunk_size=eval_chunk,
        )


def load_rep64k_or_synthetic_pack(
    seq_len: int,
    synthetic_tokens: int,
    valid_vocab_size: int = DEFAULT_VALID_VOCAB_SIZE,
    val_shard_path: Path | None = None,
) -> tuple[Tensor, Tensor]:
    """Load `Rep64K` validation slice or deterministic synthetic pack (zero training reads)."""
    if synthetic_tokens > 0:
        from .fineweb_stream import generate_contextual_zipf_shard

        arr = generate_contextual_zipf_shard(max(4096, int(synthetic_tokens) // 2), vocab_size=valid_vocab_size, shard_idx=0)
        n_seq = max(2, (len(arr) - 1) // int(seq_len))
        t_arr = torch.from_numpy(arr[: n_seq * int(seq_len) + 1].astype("int64"))
        return t_arr[:-1].view(n_seq, int(seq_len)).contiguous(), t_arr[1:].view(n_seq, int(seq_len)).contiguous()
    if val_shard_path is not None and Path(val_shard_path) != DEFAULT_FINEWEB_VAL_PATH:
        vp = Path(val_shard_path)
        if vp.exists() and vp.stat().st_size < 20_972_544:
            mm = np.memmap(vp, dtype=np.uint16, mode="r", offset=1024)
            n_seq = max(1, (len(mm) - 1) // int(seq_len))
            arr = np.asarray(mm[: n_seq * int(seq_len) + 1], dtype=np.int64)
            return torch.from_numpy(arr[:-1]).view(n_seq, int(seq_len)).contiguous(), torch.from_numpy(arr[1:]).view(n_seq, int(seq_len)).contiguous()
        eff_seq = int(seq_len) if 2048 % int(seq_len) == 0 else 1024
        return load_representative_shard0_64k_eval_pack(seq_len=eff_seq, cache_dir=vp.parent)
    eff_seq = int(seq_len) if 2048 % int(seq_len) == 0 else 1024
    return load_representative_shard0_64k_eval_pack(seq_len=eff_seq)


__all__ = [
    "AdapterRuntimeSettings",
    "BlockDiffusionSpeedrunAdapter",
    "ClassicalSpeedrunAdapter",
    "LoopedQubitEnsembleSpeedrunAdapter",
    "ParsevalMuPSpeedrunAdapter",
    "QubitEnsembleSpeedrunAdapter",
    "Wave88KetFlowSpeedrunAdapter",
    "Wave90DeepQuantumSpeedrunAdapter",
    "compute_adapter_wsd_lr_mult",
    "load_rep64k_or_synthetic_pack",
]
