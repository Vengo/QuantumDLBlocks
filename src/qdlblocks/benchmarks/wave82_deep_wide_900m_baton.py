"""Wave 82 Compiled-Epilogue `8L, d=512` Baton & Closed-Loop `900M` Speedrun Engine (`EXPERIMENT_PLAN_102.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 82` (`EXPERIMENT_PLAN_102.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Wave 79`, `Wave 80`, and `Wave 81` 100% frozen (Rule 6) and composing their verified
building blocks directly without copy-paste (Rule 4):

1. **Compiled Post-Trunk MTP+Copy Epilogue (`Wave82CompiledEpilogueBatonLM`)**:
   - In `Waves 79–81`, `_run_unet_blocks_pure` and `_softcap_padded_scatter_ce_chunk` were compiled,
     but `HorizonPooledCausalMTPMPSSweep` (`8` sequential MPS site steps) and
     `SurprisalConditionedWalshBiTriggerCopyGate` (`20+` `(B, 1024, 1024)` `fp32` elementwise ops)
     executed eagerly on every micro-batch. Compiling `_run_mtp_and_copy_epilogue_train` and
     `_run_mtp_and_copy_epilogue_eval` fuses those post-trunk operations into SRAM.
2. **Zero-Sync Micro-Batch Accumulation & Exact Token-`tau` WSD Schedule (`Wave82ZeroSyncDeepAdapter`)**:
   - Accumulates micro-batch losses into a scalar GPU tensor (`0` inter-micro-batch `.item()` stalls
     across `4..32` `grad_accum` steps) and drives the `WSD` linear quench directly from exact token
     progress $\\tau = D_{\\text{consumed}} / D_{\\text{target}}$ so online closed-loop batch changes
     never distort the `80%` cruise / `20%` quench boundary.
3. **Closed-Loop `900M` 9-Shard Speedrun with Milestone Shard-0 Audits (`run_wave82_closed_loop_wsd_speedrun`)**:
   - Integrates `DynamicThermalGapBatchController` + `TokenInvariantForeachEMATracker` and records
     certified Official `10,485,760`-token `FineWeb` Shard-0 evaluations + saved `.pt` checkpoints
     at `100M`, `300M`, `600M`, and `900M` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from ..optim.muon import StiefelMuon
from .architecture_mechanistic_probes import (
    evaluate_quick_ce_and_top1,
    fit_early_powerlaw_asymptote,
)
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    VALID_FINEWEB_VOCAB_SIZE,
    TeacherReferenceProfile,
    compute_stratified_nat_gap_xray,
)
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks
from .wave78_unified_mup_carbon_baton import WSD_COOLDOWN_FRACTION
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave79_fused_schur_and_induction_baton import (
    FusedUnifiedBatonConfig,
    build_bos_doc_flex_block_mask,
    build_wave79_mup_optimizers,
)
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import (
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    W80_WIDTH_D384,
    W80_WIDTH_D512,
    Wave80ScaleVariantKind,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    LinearPrecisionMode,
    PackingStrategyMode,
    Wave81AcceleratedBatonLM,
    Wave81AcceleratedConfig,
    Wave81ScheduledBatchAdapter,
    discover_available_fineweb_shards,
)
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController,
    ThermalBatchControllerConfig,
    TokenInvariantForeachEMATracker,
    W82_MAX_LOCAL_BATCH_TOKENS,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_102.md Section 3)
# ==============================================================================
W82_DEEP_NUM_LAYERS_8L: int = 8
W82_DEEP_NUM_LAYERS_12L: int = 12
W82_ULTRA_SEQ_LEN: int = 2048
W82_D512_8L_MICRO_BATCH_T1024: int = 4
W82_DEFAULT_900M_TOKENS: int = 900_000_000
W82_MILESTONE_EVAL_TOKENS: tuple[int, ...] = (
    100_000_000,
    300_000_000,
    600_000_000,
    900_000_000,
)
DEFAULT_W82_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave82"


class Wave82ScaleVariantKind(str, Enum):
    """Explicit `Wave 82` depth $\\times$ width $\\times$ context scale matrix (Rule 3)."""

    S2_D384_6L_T1024 = "w82_s2_d384_6l_t1024"
    S3_D512_6L_T1024 = "w82_s3_d512_6l_t1024"
    S4_D512_8L_T1024 = "w82_s4_d512_8l_t1024"
    S5_D512_12L_T2048 = "w82_s5_d512_12l_t2048"


@dataclass(frozen=True)
class Wave82ScaleSpec:
    """Frozen architectural scale specification for `Wave 82` (`<= 8` fields, Rule 2)."""

    variant: Wave82ScaleVariantKind
    label: str
    complex_dim: int
    num_layers: int
    seq_len: int
    initial_batch_seqs: int
    micro_batch_size: int
    base_w80_proxy: Wave80ScaleVariantKind


def get_wave82_scale_spec(variant: Wave82ScaleVariantKind) -> Wave82ScaleSpec:
    """Return the canonical `Wave82ScaleSpec` for `variant` (`<= 8` args)."""
    table: dict[Wave82ScaleVariantKind, Wave82ScaleSpec] = {
        Wave82ScaleVariantKind.S2_D384_6L_T1024: Wave82ScaleSpec(
            variant=Wave82ScaleVariantKind.S2_D384_6L_T1024,
            label="W82 S2: Wide MuP Schur Baton (6L, d=384 / D=768, T=1024)",
            complex_dim=W80_WIDTH_D384,
            num_layers=6,
            seq_len=W80_LONG_SEQ_LEN,
            initial_batch_seqs=16,
            micro_batch_size=8,
            base_w80_proxy=Wave80ScaleVariantKind.S2_D384_6L_T1024,
        ),
        Wave82ScaleVariantKind.S3_D512_6L_T1024: Wave82ScaleSpec(
            variant=Wave82ScaleVariantKind.S3_D512_6L_T1024,
            label="W82 S3: Wide MuP Schur Baton (6L, d=512 / D=1024, T=1024)",
            complex_dim=W80_WIDTH_D512,
            num_layers=6,
            seq_len=W80_LONG_SEQ_LEN,
            initial_batch_seqs=16,
            micro_batch_size=4,
            base_w80_proxy=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        ),
        Wave82ScaleVariantKind.S4_D512_8L_T1024: Wave82ScaleSpec(
            variant=Wave82ScaleVariantKind.S4_D512_8L_T1024,
            label="W82 S4: Deep-Wide MuP Schur Baton (8L, d=512 / D=1024, T=1024)",
            complex_dim=W80_WIDTH_D512,
            num_layers=W82_DEEP_NUM_LAYERS_8L,
            seq_len=W80_LONG_SEQ_LEN,
            initial_batch_seqs=16,
            micro_batch_size=W82_D512_8L_MICRO_BATCH_T1024,
            base_w80_proxy=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        ),
        Wave82ScaleVariantKind.S5_D512_12L_T2048: Wave82ScaleSpec(
            variant=Wave82ScaleVariantKind.S5_D512_12L_T2048,
            label="W82 S5: Leaderboard Deep-Wide Schur Baton (12L, d=512 / D=1024, T=2048)",
            complex_dim=W80_WIDTH_D512,
            num_layers=W82_DEEP_NUM_LAYERS_12L,
            seq_len=W82_ULTRA_SEQ_LEN,
            initial_batch_seqs=8,
            micro_batch_size=2,
            base_w80_proxy=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        ),
    }
    return table[variant]


# ==============================================================================
# Pillar 1: `Wave82CompiledEpilogueBatonLM` (Compiled MTP + Copy-Gate Epilogue)
# ==============================================================================
class Wave82CompiledEpilogueBatonLM(Wave81AcceleratedBatonLM):
    """`Wave 82` Baton LM fusing `HorizonPooledCausalMTPMPSSweep` + `CopyGate` via `torch.compile`."""

    def __init__(
        self,
        cfg: FusedUnifiedBatonConfig,
        w81_cfg: Wave81AcceleratedConfig,
        compile_epilogue: bool = True,
    ) -> None:
        super().__init__(cfg, w81_cfg)
        self.compile_epilogue = bool(compile_epilogue)
        self._compiled_epilogue_train_fn: Any = None
        self._compiled_epilogue_eval_fn: Any = None

    def _run_mtp_and_copy_epilogue_train(
        self,
        x: Tensor,
        idx: Tensor,
        ket0_re: Tensor,
        ket0_im: Tensor,
        doc_same: Tensor,
        online_uni_probs: Tensor,
        targets_for_mtp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Pure training epilogue fusing `MTP` sweep, `RMSNorm`, and `CopyGate` (`<= 8` args)."""
        mtp_aux_loss: Tensor | None = None
        if self.causal_mtp_sweep is not None:
            fut_emb = self.wte_ket(targets_for_mtp).detach()
            delta_mtp, mtp_aux_loss = self.causal_mtp_sweep(x, fut_emb, targets_for_mtp)
            x = x + delta_mtp
        x_final = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)
        copy_log_odds, copy_conf = self.copy_gate(
            idx, ket0_re, ket0_im, x_final, doc_same, online_uni_probs
        )
        return x_final, copy_log_odds, copy_conf, mtp_aux_loss

    def _run_mtp_and_copy_epilogue_eval(
        self,
        x: Tensor,
        idx: Tensor,
        ket0_re: Tensor,
        ket0_im: Tensor,
        doc_same: Tensor,
        online_uni_probs: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pure inference epilogue fusing `MTP` sweep, `RMSNorm`, and `CopyGate` (`<= 8` args)."""
        if self.causal_mtp_sweep is not None:
            # Keep pure tensor flow inside compiled eval graph without mutating Python attributes
            bsz, seq_len, _ = x.shape
            sweep = self.causal_mtp_sweep
            g = sweep.num_groups
            d_h = 16
            site_real = 32
            virt_raw = sweep.virtual_rollout_proj(x).view(bsz, seq_len, sweep.horizon_k, g, site_real)
            virt_f = F.normalize(virt_raw.float(), dim=-1, eps=1.0e-6)
            r_bwd = torch.full(
                (bsz, seq_len, g, sweep.bond_chi),
                1.0 / (float(sweep.bond_chi) ** 0.5),
                device=x.device,
                dtype=torch.float32,
            )
            rho_bwd_diags: list[Tensor] = [torch.empty(0, device=x.device)] * sweep.horizon_k
            for k in range(sweep.horizon_k - 1, -1, -1):
                site_drive = torch.matmul(virt_f[:, :, k], sweep.bwd_site_to_bond[k].float())
                bond_prop = torch.matmul(r_bwd, sweep.bwd_bond_transfer[k].float())
                r_bwd = F.normalize(bond_prop + site_drive, dim=-1, eps=1.0e-6)
                diag_raw = torch.matmul(r_bwd, sweep.bwd_bond_to_diag[k].float()).square() + (0.10 / 16.0)
                rho_bwd_diags[k] = diag_raw / diag_raw.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

            l_fwd = F.normalize(sweep.fwd_bond_init(x.view(bsz, seq_len, g, site_real)).float(), dim=-1, eps=1.0e-6)
            smoothed_sites: list[Tensor] = []
            for k in range(sweep.horizon_k):
                phi_raw = virt_f[:, :, k] + torch.matmul(l_fwd, sweep.fwd_bond_to_site[k].float())
                phi_norm = F.normalize(phi_raw.float(), dim=-1, eps=1.0e-6)
                phi_re, phi_im = phi_norm[..., :d_h], phi_norm[..., d_h:]
                rho_fwd_diag = phi_re.square() + phi_im.square()
                bwd_diag_k = rho_bwd_diags[k]
                p_mps = (rho_fwd_diag * bwd_diag_k).sum(dim=-1, keepdim=True).clamp_min(1.0e-5)
                bwd_amp = torch.sqrt(bwd_diag_k.clamp_min(1.0e-6))
                inv_norm = torch.rsqrt(p_mps)
                smooth_site = torch.cat([phi_re * bwd_amp * inv_norm, phi_im * bwd_amp * inv_norm], dim=-1)
                smoothed_sites.append(smooth_site)
                if k + 1 < sweep.horizon_k:
                    l_fwd = F.normalize(
                        l_fwd + torch.matmul(smooth_site, sweep.fwd_site_to_bond[k].float()),
                        dim=-1,
                        eps=1.0e-6,
                    )
            stacked_smooth = torch.stack(smoothed_sites, dim=2)
            h_weights = F.softmax(sweep.horizon_pool_logits.float(), dim=0).view(1, 1, sweep.horizon_k, 1, 1)
            pooled = (stacked_smooth * h_weights).sum(dim=2).reshape(bsz, seq_len, self.real_dim)
            x = x + sweep.mtp_out_proj(pooled.to(x.dtype))

        x_final = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)
        copy_log_odds, copy_conf = self.copy_gate(
            idx, ket0_re, ket0_im, x_final, doc_same, online_uni_probs
        )
        return x_final, copy_log_odds, copy_conf

    def enable_compilation(self) -> None:
        """Compile U-Net trunk, post-trunk MTP+Copy epilogue, and `50,304` chunked softcap CE."""
        super().enable_compilation()
        if self.compile_epilogue and self._compiled_epilogue_train_fn is None:
            self._compiled_epilogue_train_fn = torch.compile(
                self._run_mtp_and_copy_epilogue_train, dynamic=False
            )
            self._compiled_epilogue_eval_fn = torch.compile(
                self._run_mtp_and_copy_epilogue_eval, dynamic=False
            )

    def encode_trunk_features(
        self,
        idx: Tensor,
        targets_for_mtp: Tensor | None = None,
        force_eager: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Encode `idx` `(B, T)` using compiled trunk + compiled MTP/Copy epilogue (`<= 8` args)."""
        _, seq_len = idx.shape
        x_0, ket0_re, ket0_im, same_prev = self._embed_and_smear(idx)
        mask_pack = build_bos_anchor_sink_doc_masks(idx)
        cos_4d, sin_4d = self._get_rope_cos_sin(seq_len, idx.device)

        flex_bm = None
        if self.cfg.attn_backend == "auto_flex" and not force_eager:
            flex_bm = build_bos_doc_flex_block_mask(idx)
        dense_doc_mask: Tensor | None = None
        if flex_bm is None:
            t_idx = torch.arange(seq_len, device=idx.device).unsqueeze(1)
            s_idx = torch.arange(seq_len, device=idx.device).unsqueeze(0)
            dense_doc_mask = ((s_idx <= t_idx).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)

        can_compile = (
            self._compiled_trunk_fn is not None
            and idx.is_cuda
            and not force_eager
            and all(
                blk.in_attn_schur is None or blk.in_attn_schur.eval_channel_mode == "normal"
                for blk in self.blocks
            )
        )
        if can_compile:
            x = self._compiled_trunk_fn(x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev)
        else:
            x = self._run_unet_blocks_pure(x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev)

        if can_compile and self.compile_epilogue and self._compiled_epilogue_train_fn is not None:
            if self.training and targets_for_mtp is not None:
                return self._compiled_epilogue_train_fn(
                    x,
                    idx,
                    ket0_re,
                    ket0_im,
                    mask_pack.doc_same,
                    self.online_uni_token_probs,
                    targets_for_mtp,
                )
            if (not self.training) and targets_for_mtp is None and self._compiled_epilogue_eval_fn is not None:
                x_f, c_lo, c_cf = self._compiled_epilogue_eval_fn(
                    x,
                    idx,
                    ket0_re,
                    ket0_im,
                    mask_pack.doc_same,
                    self.online_uni_token_probs,
                )
                return x_f, c_lo, c_cf, None

        mtp_aux_loss: Tensor | None = None
        if self.causal_mtp_sweep is not None:
            fut_emb = self.wte_ket(targets_for_mtp).detach() if targets_for_mtp is not None else None
            delta_mtp, mtp_aux_loss = self.causal_mtp_sweep(x, fut_emb, targets_for_mtp)
            x = x + delta_mtp
        x_final = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)
        copy_log_odds, copy_conf = self.copy_gate(
            idx, ket0_re, ket0_im, x_final, mask_pack.doc_same, self.online_uni_token_probs
        )
        return x_final, copy_log_odds, copy_conf, mtp_aux_loss


# ==============================================================================
# Pillar 2: `Wave82ZeroSyncDeepAdapter` & Builder
# ==============================================================================
class Wave82ZeroSyncDeepAdapter(Wave81ScheduledBatchAdapter):
    """`Wave 82` adapter eliminating per-micro-batch `.item()` stalls & supporting token-`tau` WSD."""

    def __init__(
        self,
        key: str,
        label: str,
        model: Wave82CompiledEpilogueBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 4,
        use_wsd_schedule: bool = True,
        lr_scale: float = 1.0,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            micro_batch_size=micro_batch_size,
            use_wsd_schedule=use_wsd_schedule,
            lr_scale=lr_scale,
        )
        self.w82_model = model
        self.warmup_steps: int = 200

    def set_dynamic_batch_hyperparams(self, lr_mult: float, muon_momentum: float) -> None:
        """Update dynamic batch LR multiplier and `StiefelMuon` momentum in-place (`<= 8` args)."""
        self.dynamic_batch_lr_scale = float(lr_mult)
        for opt in self.optimizers:
            if isinstance(opt, StiefelMuon):
                for pg in opt.param_groups:
                    pg["momentum"] = float(muon_momentum)

    def compute_tau_wsd_multiplier(self, step: int, tau_progress: float) -> float:
        """Compute exact warmup + token-progress `WSD` schedule multiplier (`<= 8` args)."""
        if step <= self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        quench_tau = 1.0 - WSD_COOLDOWN_FRACTION
        if tau_progress <= quench_tau:
            return 1.0
        q_prog = min(1.0, (float(tau_progress) - quench_tau) / max(1.0e-6, WSD_COOLDOWN_FRACTION))
        return max(0.05, 1.0 - 0.95 * q_prog)

    def train_step_at_tau(
        self,
        x_batch: Tensor,
        y_batch: Tensor,
        step: int,
        tau_progress: float,
    ) -> tuple[float, float]:
        """Execute zero-sync micro-batch accumulation at token progress `tau_progress` (`<= 8` args)."""
        self.w82_model.train()
        sched_mult = self.compute_tau_wsd_multiplier(step, tau_progress)
        eff_mult = sched_mult * self.lr_scale * self.dynamic_batch_lr_scale
        for opt, base_group_lrs in zip(self.optimizers, self.base_lrs):
            for pg, base_lr in zip(opt.param_groups, base_group_lrs):
                pg["lr"] = base_lr * eff_mult
            opt.zero_grad(set_to_none=True)

        bsz = x_batch.size(0)
        mb = min(bsz, self.micro_batch_size)
        amp_on = x_batch.is_cuda
        loss_acc = torch.zeros((), device=x_batch.device, dtype=torch.float32)

        for b0 in range(0, bsz, mb):
            b1 = min(bsz, b0 + mb)
            weight = float(b1 - b0) / float(bsz)
            with torch.amp.autocast(
                device_type=x_batch.device.type, dtype=torch.bfloat16, enabled=amp_on
            ):
                _, mb_loss = self.w82_model(
                    x_batch[b0:b1],
                    targets=y_batch[b0:b1],
                    ingest_online=False,
                    return_logits=False,
                )
            assert mb_loss is not None
            (mb_loss * weight).backward()
            loss_acc = loss_acc + mb_loss.detach().float() * weight

        self.w82_model.ingest_online_unigram_batch(x_batch)
        for opt in self.optimizers:
            opt.step()
        return float(loss_acc.item()), eff_mult

    def train_step(self, x_batch: Tensor, y_batch: Tensor, step: int, total_steps: int) -> float:
        """Fallback step-indexed `train_step` also using zero-sync loss accumulation (`<= 8` args)."""
        tau = float(step) / float(max(1, total_steps))
        loss_val, _ = self.train_step_at_tau(x_batch, y_batch, step=step, tau_progress=tau)
        return loss_val


def build_wave82_deep_wide_adapter(
    variant: Wave82ScaleVariantKind,
    device: torch.device,
    precision_mode: LinearPrecisionMode = "bf16_padded",
    compile_backbone: bool = True,
    compile_epilogue: bool = True,
    lr_scale: float = 1.0,
    micro_batch_override: int | None = None,
    seed: int = 1337,
) -> Wave82ZeroSyncDeepAdapter:
    """Instantiate `Wave82CompiledEpilogueBatonLM` + `StiefelMuon`/`Adam` cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    spec = get_wave82_scale_spec(variant)
    mb = int(micro_batch_override) if micro_batch_override is not None else spec.micro_batch_size
    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=spec.complex_dim,
        num_layers=spec.num_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=compile_backbone,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=spec.base_w80_proxy,
        precision_mode=precision_mode,
        rms_matched_schur=True,
        compile_backbone=compile_backbone,
        num_layers_override=spec.num_layers,
    )
    model = Wave82CompiledEpilogueBatonLM(
        fused_cfg, w81_cfg, compile_epilogue=compile_epilogue
    ).to(device)
    if compile_backbone and device.type == "cuda":
        model.enable_compilation()

    warmup = 200
    opts = build_wave79_mup_optimizers(model, warmup_steps=warmup)
    ep_tag = "comp_ep" if compile_epilogue else "eager_ep"
    key = f"w82_{spec.variant.value}_{precision_mode}_{ep_tag}"
    label = f"{spec.label} ({precision_mode}, {ep_tag}, mb={mb})"
    adapter = Wave82ZeroSyncDeepAdapter(
        key=key,
        label=label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=mb,
        use_wsd_schedule=True,
        lr_scale=lr_scale,
    )
    adapter.warmup_steps = warmup
    return adapter


# ==============================================================================
# Pillar 3: Pre-Launch Compiled-Epilogue Benchmark & Closed-Loop `900M` Runner
# ==============================================================================
def benchmark_wave82_epilogue_and_microbatch(
    variant: Wave82ScaleVariantKind,
    device: torch.device,
    micro_batches: tuple[int, ...] = (4,),
    bench_steps: int = 5,
) -> list[dict[str, Any]]:
    """Benchmark eager vs compiled post-trunk epilogue (`tok/s` & peak VRAM) on `variant` (`<= 8` args)."""
    spec = get_wave82_scale_spec(variant)
    seq_len = spec.seq_len
    bsz = max(8, spec.initial_batch_seqs)
    is_cuda = device.type == "cuda"
    records: list[dict[str, Any]] = []

    for comp_ep in (False, True):
        for mb in micro_batches:
            if is_cuda:
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            try:
                adapter = build_wave82_deep_wide_adapter(
                    variant=variant,
                    device=device,
                    precision_mode="bf16_padded",
                    compile_backbone=is_cuda,
                    compile_epilogue=comp_ep,
                    micro_batch_override=mb,
                )
                xb = torch.randint(1, 32000, (bsz, seq_len), device=device, dtype=torch.long)
                yb = torch.randint(1, 32000, (bsz, seq_len), device=device, dtype=torch.long)
                for w_step in range(1, 3):
                    adapter.train_step_at_tau(xb, yb, step=w_step, tau_progress=0.05)
                if is_cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                last_loss = 0.0
                for s_idx in range(bench_steps):
                    last_loss, _ = adapter.train_step_at_tau(xb, yb, step=10 + s_idx, tau_progress=0.10)
                if is_cuda:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                tps = float(bench_steps * bsz * seq_len) / max(1.0e-6, dt)
                peak_mb = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                    if is_cuda
                    else 0.0
                )
                p_info = adapter.parameter_breakdown()
                records.append(
                    {
                        "variant": variant.value,
                        "compile_epilogue": comp_ep,
                        "micro_batch_size": mb,
                        "batch_tokens": bsz * seq_len,
                        "tok_per_s": round(tps, 1),
                        "peak_vram_mb": round(peak_mb, 1),
                        "last_loss": round(last_loss, 5),
                        "total_params": int(p_info["total_params"]),
                        "trunk_params": int(p_info["trunk_params"]),
                        "status": "ok",
                    }
                )
                del adapter, xb, yb
            except RuntimeError as exc:
                records.append(
                    {
                        "variant": variant.value,
                        "compile_epilogue": comp_ep,
                        "micro_batch_size": mb,
                        "status": f"oom_or_error: {str(exc)[:120]}",
                    }
                )
            if is_cuda:
                gc.collect()
                torch.cuda.empty_cache()
    return records


@dataclass(frozen=True)
class Wave82SpeedrunConfig:
    """Frozen specification for the `Wave 82` closed-loop `900M` speedrun (`<= 8` fields, Rule 2)."""

    variant: Wave82ScaleVariantKind = Wave82ScaleVariantKind.S4_D512_8L_T1024
    target_tokens: int = W82_DEFAULT_900M_TOKENS
    precision_mode: LinearPrecisionMode = "bf16_padded"
    packing_mode: PackingStrategyMode = "bos_aligned_100pct"
    max_batch_tokens: int = W82_MAX_LOCAL_BATCH_TOKENS
    str_threshold: float = 0.16
    eval_interval_tokens: int = 10_000_000
    milestone_tokens: tuple[int, ...] = W82_MILESTONE_EVAL_TOKENS


def _save_wave82_checkpoint_file(
    ckpt_path: Path,
    run_key: str,
    spec: Wave82ScaleSpec,
    cfg: Wave82SpeedrunConfig,
    state_dict_cpu: dict[str, Tensor],
    tokens_consumed: int,
    official_shard0: dict[str, Any] | None,
) -> None:
    """Persist a `Wave 82` checkpoint compatible with `in_attention_even_odd_head_specialization_visualizer.py`."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_key": run_key,
            "variant": spec.variant.value,
            "precision_mode": cfg.precision_mode,
            "packing_mode": cfg.packing_mode,
            "rms_matched_schur": True,
            "complex_dim": spec.complex_dim,
            "num_layers": spec.num_layers,
            "seq_len": spec.seq_len,
            "tokens_consumed": int(tokens_consumed),
            "official_10m_shard0_t1024": official_shard0,
            "model_state_dict": state_dict_cpu,
        },
        ckpt_path,
    )


def run_wave82_closed_loop_wsd_speedrun(
    cfg: Wave82SpeedrunConfig,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
    summary_json_path: Path | None = None,
    seed: int = 1337,
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS,
) -> dict[str, Any]:
    """Execute the `Wave 82` closed-loop `WSD` speedrun (`100M..900M` Shard-0 milestones, `<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    spec = get_wave82_scale_spec(cfg.variant)
    seq_len = spec.seq_len
    init_b_tok = spec.initial_batch_seqs * seq_len
    adapter = build_wave82_deep_wide_adapter(
        variant=cfg.variant,
        device=device,
        precision_mode=cfg.precision_mode,
        compile_backbone=is_cuda,
        compile_epilogue=is_cuda,
        lr_scale=1.0,
        seed=seed,
    )
    p_info = adapter.parameter_breakdown()
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8

    num_shards = min(9, max(3, (int(cfg.target_tokens) + 99_999_999) // 100_000_000))
    shard_paths = discover_available_fineweb_shards(max_shards=num_shards)
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=cfg.packing_mode,
        max_streams=128,
    )

    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=cfg.max_batch_tokens,
            str_threshold=cfg.str_threshold,
            min_dwell_fraction=0.05 if cfg.target_tokens >= 600_000_000 else 0.08,
            patience_evals=1,
        )
    )
    ema_tracker = TokenInvariantForeachEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = int(round(cfg.target_tokens / 1.0e6))
    run_key = f"w82_{spec.variant.value}_{cfg.precision_mode}_closedloop_{tok_m_tag}m_wsd"
    est_steps = max(100, int(cfg.target_tokens) // max(seq_len, init_b_tok * 3))
    logger = StandardizedExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W82",
            plan_id="EXPERIMENT_PLAN_102",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 82 {tok_m_tag}M-token {spec.num_layers}L d={spec.complex_dim} T={seq_len} "
                f"closed-loop thermal-gap WSD speedrun targeting < 3.60 Official 10.49M Shard-0 Val CE."
            ),
            architecture_summary=(
                f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
                f"{p_info['trunk_params']/1e6:.2f}M trunk)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave82_deep_wide_closedloop_schur_baton",
            batch_size=spec.initial_batch_seqs,
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_closed_loop_thermal_str_wave82",
        )
    )

    x_xray, y_xray = val_packs[seq_len]
    step0_ce, step0_top1 = evaluate_quick_ce_and_top1(adapter, x_xray, y_xray, micro_batch=eval_mb)
    ctrl.observe_checkpoint(0, cfg.target_tokens, step0_ce, step0_ce)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
            "batch_tokens": init_b_tok,
            "lr_mult": 1.0,
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    pending_milestones = sorted(m for m in cfg.milestone_tokens if m < int(cfg.target_tokens))
    milestone_reports: list[dict[str, Any]] = []
    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, cfg.eval_interval_tokens // 5))

    while consumed_tokens < int(cfg.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, cfg.target_tokens)))
        in_quench = tau_after >= (1.0 - WSD_COOLDOWN_FRACTION)

        xb, yb, cur_shard = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, eff_lr_mult = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
        comp_tflops = (6.0 * float(p_info["total_params"]) * float(consumed_tokens)) / 1.0e12

        if step % 50 == 0 or consumed_tokens >= int(cfg.target_tokens):
            logger.log_step(
                step=step,
                train_ce=tr_loss,
                tok_per_s=cur_tps,
                lr_mult=eff_lr_mult,
            )

        is_done = consumed_tokens >= int(cfg.target_tokens)
        hit_eval = is_done or consumed_tokens >= next_eval_tok or (
            consumed_tokens // cfg.eval_interval_tokens
            > (consumed_tokens - step_tok) // cfg.eval_interval_tokens
        )
        if hit_eval:
            if consumed_tokens < cfg.eval_interval_tokens:
                next_eval_tok = cfg.eval_interval_tokens
            else:
                next_eval_tok = (
                    (consumed_tokens // cfg.eval_interval_tokens) + 1
                ) * cfg.eval_interval_tokens

            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_xray, y_xray, micro_batch=eval_mb)
            dec = ctrl.observe_checkpoint(
                consumed_tokens=consumed_tokens,
                target_tokens=cfg.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up:
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
                )
                print(
                    f"  >>> [ThermalController @ {consumed_tokens/1e6:.1f}M] STEP UP "
                    f"B: {dec.prev_batch_tokens:,} -> {dec.new_batch_tokens:,} | "
                    f"lr_mult={dec.new_lr_multiplier:.3f}x | mom={dec.new_muon_momentum:.3f} | "
                    f"reason={dec.reason}",
                    flush=True,
                )

            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["shard_idx"] = float(cur_shard + 1)
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            snap_rec["lr_mult"] = round(eff_lr_mult, 4)
            snap_rec["str_val"] = dec.signal_to_thermal_ratio
            snap_rec["pred_b_simple"] = dec.predicted_b_simple_tokens
            checkpoints.append(snap_rec)

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": snap_rec["tokens_M"],
                    "compute_tflops": comp_tflops,
                    "tau_progress": tau_after,
                    "val_ce": best_cur,
                    "top1_acc": top1_cur * 100.0,
                    "tok_per_s": cur_tps,
                    "hot_val_ce": snap["hot_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                },
            )
            print(
                f"  [{run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1} | B={ctrl.current_batch_tokens//1024}K] "
                f"Hot={snap['hot_val_ce']:.4f} | SlowEMA={snap['slow_ema_val_ce']:.4f} | "
                f"Gap={snap['thermal_gap_slow']:+.4f} | STR={dec.signal_to_thermal_ratio:.3f} | "
                f"Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
                flush=True,
            )

        # Certified mid-run Official 10.49M Shard-0 milestone checkpoints (e.g., 100M, 300M, 600M)
        shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
        while pending_milestones and consumed_tokens >= pending_milestones[0]:
            m_tok = pending_milestones.pop(0)
            m_tag = f"{int(round(m_tok / 1.0e6))}m"
            bk_slow = ema_tracker.copy_shadow_into_model("slow")
            try:
                m_off = evaluate_wave80_chunked_official_shard0_validation(
                    adapter,
                    shard0_path=shard0_path,
                    val_tokens_budget=shard0_val_tokens,
                    batch_size=eval_mb,
                    seq_len=seq_len,
                )
                sd_m = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

            m_ckpt = DEFAULT_W82_CKPT_DIR / f"{run_key}_milestone_{m_tag}_slowema.pt"
            _save_wave82_checkpoint_file(
                m_ckpt, run_key, spec, cfg, sd_m, consumed_tokens, m_off
            )
            m_rec = {
                "milestone_tokens_M": round(m_tok / 1.0e6, 1),
                "actual_tokens_M": round(consumed_tokens / 1.0e6, 3),
                "weights_evaluated": "slow_ema",
                "official_10m_shard0_t1024": m_off,
                "checkpoint_path": str(m_ckpt.relative_to(REPO_ROOT)),
            }
            milestone_reports.append(m_rec)
            print(
                f"  *** [MILESTONE {m_tag.upper()} OFFICIAL 10.49M SHARD-0 (SlowEMA)] "
                f"Val CE = {m_off['official_shard0_val_ce']:.5f} | "
                f"PPL = {m_off['official_shard0_val_ppl']:.2f} | "
                f"Top-1 = {m_off['official_shard0_top1_pct']:.2f}% | saved -> {m_ckpt.name} ***",
                flush=True,
            )
            if summary_json_path is not None:
                summary_json_path.parent.mkdir(parents=True, exist_ok=True)
                summary_json_path.write_text(
                    json.dumps(
                        {
                            "status": "in_progress",
                            "run_key": run_key,
                            "tokens_M": round(consumed_tokens / 1.0e6, 3),
                            "tok_per_s": round(cur_tps, 1),
                            "controller_transitions": ctrl.transitions,
                            "milestone_official_shard0_evals": milestone_reports,
                            "latest_checkpoint_eval": checkpoints[-1],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    train_wall_s = time.perf_counter() - t_wall0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_snap = checkpoints[-1]
    used_slow_final = False
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")
        used_slow_final = True

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    # Save final checkpoint BEFORE diagnostics so zero progress can ever be lost
    sd_final = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    final_ckpt_path = DEFAULT_W82_CKPT_DIR / f"{run_key}_final.pt"
    _save_wave82_checkpoint_file(
        final_ckpt_path, run_key, spec, cfg, sd_final, consumed_tokens, None
    )

    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    off_t1024 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_t512 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=8,
        seq_len=W80_BASE_SEQ_LEN,
    )
    _save_wave82_checkpoint_file(
        final_ckpt_path, run_key, spec, cfg, sd_final, consumed_tokens, off_t1024
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter,
        x_xray,
        y_xray,
        decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    routing = adapter.accel_model.inspect_routing_telemetry_on_sample(x_xray[:eval_mb].to(device))
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter,
        x_xray[:eval_mb],
        y_xray[:eval_mb],
        decile_map,
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )
    avg_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else consumed_tokens / train_wall_s
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )

    logger.log_eval(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3),
            "compute_tflops": (6.0 * float(p_info["total_params"]) * float(consumed_tokens)) / 1.0e12,
            "tau_progress": 1.0,
            "val_ce": off_t1024["official_shard0_val_ce"],
            "top1_acc": off_t1024["official_shard0_top1_pct"],
            "tok_per_s": avg_tps,
        },
    )
    summary = {
        "status": "ok",
        "run_key": run_key,
        "variant": spec.variant.value,
        "precision_mode": cfg.precision_mode,
        "packing_mode": cfg.packing_mode,
        "used_slow_ema_final_weights": used_slow_final,
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "train_wall_sec": round(train_wall_s, 2),
        "official_10m_shard0_t1024": off_t1024,
        "official_10m_shard0_t512": off_t512,
        "context_gain_t1024_minus_t512_nats": round(
            off_t1024["official_shard0_val_ce"] - off_t512["official_shard0_val_ce"], 5
        ),
        "milestone_official_shard0_evals": milestone_reports,
        "controller_transitions": ctrl.transitions,
        "checkpoint_path": str(final_ckpt_path.relative_to(REPO_ROOT)),
        "asymptote_fit": asymptote,
        "routing_telemetry": routing,
        "copy_and_schur_diagnostics": copy_schur_diag,
        "xray_vs_550m": xray_report,
    }
    logger.finalize(extra_summary=summary)
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_W82_CKPT_DIR",
    "W82_D512_8L_MICRO_BATCH_T1024",
    "W82_DEEP_NUM_LAYERS_12L",
    "W82_DEEP_NUM_LAYERS_8L",
    "W82_DEFAULT_900M_TOKENS",
    "W82_MILESTONE_EVAL_TOKENS",
    "W82_ULTRA_SEQ_LEN",
    "Wave82CompiledEpilogueBatonLM",
    "Wave82ScaleSpec",
    "Wave82ScaleVariantKind",
    "Wave82SpeedrunConfig",
    "Wave82ZeroSyncDeepAdapter",
    "benchmark_wave82_epilogue_and_microbatch",
    "build_wave82_deep_wide_adapter",
    "get_wave82_scale_spec",
    "run_wave82_closed_loop_wsd_speedrun",
]
