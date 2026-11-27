"""Wave 80 MuP Width (`d=384, 512`) & `T=1024` `<BOS>` `FlexAttention` Scaling Baton (`EXPERIMENT_PLAN_100.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 80` (`EXPERIMENT_PLAN_100.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Wave 79` (`wave79_fused_schur_and_induction_baton.py`) 100% frozen (Rule 6) and
composing its verified primitives directly without copy-paste (Rule 4):

1. **Context-Invariant Raw Token Ket $|\\psi_{\\text{raw}}(x_t)\\rangle$ (`WideLongCtxSchurBatonLM`)**:
   - In `Wave 79`, `ket0` fed to `SurprisalConditionedWalshBiTriggerCopyGate` was extracted *after*
     `smear_emb`, mixing $x_{t-1}$ into the semantic copy key (`" Ernest Rutherford"` vs
     `" Professor Rutherford"`). Here `_embed_and_smear` extracts `(ket0_re, ket0_im)` directly from
     `raw_emb = wte_ket(idx)` (`|<U_sem psi_raw(A) | U_sem psi_raw(A)>|^2 == 1.0` exact regardless of
     preceding context) while still feeding `smear_emb` into the U-Net highway `x_0`.
2. **Zero-Spike Chunked Shard-0 Evaluator (`evaluate_chunked_nll_and_top1`)**:
   - Evaluates exact softcapped cross-entropy sum and Top-1 token count in `<= 4,096`-token slices
     (`<= 823 MB` `fp32` buffer) instead of materializing `(B, T, 50257)` (`3.29 GB` at `16,384`
     tokens), eliminating CUDA caching-allocator retry spikes across $d \\in \\{256, 384, 512\\}$ and
     $T = 1024$.
3. **Iso-Token Micro-Batch Gradient Accumulation & Query-Masked Probe Support (`Wave80WideAdapter`)**:
   - Splits `x_batch` `(B_eff, T)` into `micro_batch_size` slices (`grad_accum_steps >= 1`) with
     exact `(b1 - b0) / B_eff` loss weighting and single-pass online unigram ingestion so $d = 512,
     T = 1024$ (`199.4M` params, `96.5M` trunk) trains cleanly at `16,384` tokens/step inside `16 GB`
     VRAM, and provides `train_masked_query_step` for synthetic `Induction` / `MQAR` verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    VALID_FINEWEB_VOCAB_SIZE,
)
from .fused_bf16_four_compartment_baton_lab import normalize_complex_ket
from .wave79_fused_schur_and_induction_baton import (
    FusedUnifiedBatonConfig,
    FusedUnifiedSchurBatonLM,
    Wave79FusedAdapter,
    build_wave79_mup_optimizers,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_100.md Section 3)
# ==============================================================================
W80_WIDTH_D256: int = 256
W80_WIDTH_D384: int = 384
W80_WIDTH_D512: int = 512
W80_DEFAULT_NUM_LAYERS: int = 6
W80_BASE_SEQ_LEN: int = 512
W80_LONG_SEQ_LEN: int = 1024
W80_EVAL_VOCAB_CHUNK_TOKENS: int = 4096
W80_D512_MICRO_BATCH_T1024: int = 8


class Wave80ScaleVariantKind(str, Enum):
    """Explicit `Wave 80` width $\\times$ context scaling matrix (`S0..S3`, Rule 3)."""

    S0_D256_6L_T512 = "w80_s0_d256_6l_t512"
    S1_D256_6L_T1024 = "w80_s1_d256_6l_t1024"
    S2_D384_6L_T1024 = "w80_s2_d384_6l_t1024"
    S3_D512_6L_T1024 = "w80_s3_d512_6l_t1024"


@dataclass(frozen=True)
class WideLongCtxScaleSpec:
    """Frozen specification for a `Wave 80` width $\\times$ context variant (`<= 8` fields, Rule 2)."""

    variant: Wave80ScaleVariantKind
    label: str
    complex_dim: int
    num_layers: int
    seq_len: int
    effective_batch_size: int
    micro_batch_size: int
    compile_backbone: bool = True


def get_wave80_scale_spec(variant: Wave80ScaleVariantKind) -> WideLongCtxScaleSpec:
    """Return the canonical `16,384`-tokens/step `WideLongCtxScaleSpec` for `variant` (`<= 8` args)."""
    table: dict[Wave80ScaleVariantKind, WideLongCtxScaleSpec] = {
        Wave80ScaleVariantKind.S0_D256_6L_T512: WideLongCtxScaleSpec(
            variant=Wave80ScaleVariantKind.S0_D256_6L_T512,
            label="S0: Unified Schur Baton (6L, d=256 / D=512, T=512, RawKet)",
            complex_dim=W80_WIDTH_D256,
            num_layers=W80_DEFAULT_NUM_LAYERS,
            seq_len=W80_BASE_SEQ_LEN,
            effective_batch_size=32,
            micro_batch_size=32,
        ),
        Wave80ScaleVariantKind.S1_D256_6L_T1024: WideLongCtxScaleSpec(
            variant=Wave80ScaleVariantKind.S1_D256_6L_T1024,
            label="S1: Long-Context FlexAttention Schur Baton (6L, d=256 / D=512, T=1024)",
            complex_dim=W80_WIDTH_D256,
            num_layers=W80_DEFAULT_NUM_LAYERS,
            seq_len=W80_LONG_SEQ_LEN,
            effective_batch_size=16,
            micro_batch_size=16,
        ),
        Wave80ScaleVariantKind.S2_D384_6L_T1024: WideLongCtxScaleSpec(
            variant=Wave80ScaleVariantKind.S2_D384_6L_T1024,
            label="S2: Wide MuP d=384 Long-Context Schur Baton (6L, d=384 / D=768, T=1024)",
            complex_dim=W80_WIDTH_D384,
            num_layers=W80_DEFAULT_NUM_LAYERS,
            seq_len=W80_LONG_SEQ_LEN,
            effective_batch_size=16,
            micro_batch_size=W80_D512_MICRO_BATCH_T1024,
        ),
        Wave80ScaleVariantKind.S3_D512_6L_T1024: WideLongCtxScaleSpec(
            variant=Wave80ScaleVariantKind.S3_D512_6L_T1024,
            label="S3: Wide MuP d=512 Long-Context Schur Baton (6L, d=512 / D=1024, T=1024)",
            complex_dim=W80_WIDTH_D512,
            num_layers=W80_DEFAULT_NUM_LAYERS,
            seq_len=W80_LONG_SEQ_LEN,
            effective_batch_size=16,
            micro_batch_size=W80_D512_MICRO_BATCH_T1024,
        ),
    }
    return table[variant]


class WideLongCtxSchurBatonLM(FusedUnifiedSchurBatonLM):
    """`Wave 80` Unified Schur Baton LM with context-invariant raw copy kets & chunked Shard-0 eval."""

    def _embed_and_smear(self, idx: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract `ket0` from context-invariant `raw_emb` while feeding `smear_emb` to `x_0` (`<= 8` args)."""
        _, seq_len = idx.shape
        raw_emb = self.wte_ket(idx)
        ket0_re, ket0_im = normalize_complex_ket(
            raw_emb[..., : self.complex_dim], raw_emb[..., self.complex_dim :]
        )
        same_prev = (idx[:, 1:] != FINEWEB_BOS_TOKEN_ID).unsqueeze(-1)
        if seq_len > 1:
            gate = (
                self.smear_lambda.to(raw_emb.dtype)
                * torch.sigmoid(self.smear_gate(raw_emb[:, 1:, : self.smear_in_dim]))
                * same_prev.to(raw_emb.dtype)
            )
            smear_emb = torch.cat([raw_emb[:, :1], raw_emb[:, 1:] + gate * raw_emb[:, :-1]], dim=1)
        else:
            smear_emb = raw_emb
        x_0 = F.rms_norm(smear_emb, (self.real_dim,), eps=1.0e-6)
        return x_0, ket0_re, ket0_im, same_prev

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        idx: Tensor,
        targets: Tensor,
        max_chunk_tokens: int = W80_EVAL_VOCAB_CHUNK_TOKENS,
    ) -> tuple[float, int, int]:
        """Return `(sum_nll, top1_correct, num_tokens)` in `<= 4,096`-tok vocabulary chunks (`<= 8` args)."""
        was_train = self.training
        self.eval()
        bsz, seq_len = idx.shape
        amp_on = idx.is_cuda
        with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on):
            x_final, copy_log_odds, _, _ = self.encode_trunk_features(idx, targets_for_mtp=None)
            uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_final.dtype)
            uni_bias = uni_scale * (
                torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9))
                .to(x_final.dtype)
                .view(1, 1, -1)
            )

        copy_index = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        chunk_b = max(1, int(max_chunk_tokens) // max(1, seq_len))
        cap = float(self.cfg.logit_softcap)

        sum_nll = 0.0
        top1_ok = 0
        for b0 in range(0, bsz, chunk_b):
            b1 = min(bsz, b0 + chunk_b)
            with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on):
                lg = F.linear(x_final[b0:b1], self.lm_head.weight) + uni_bias
                lg = lg.scatter_add(
                    dim=-1,
                    index=copy_index[b0:b1],
                    src=copy_log_odds[b0:b1].to(lg.dtype),
                )
            eff_v = min(VALID_FINEWEB_VOCAB_SIZE, lg.size(-1))
            capped = cap * torch.tanh(lg[..., :eff_v].float() * (1.0 / cap))
            tgt_c = targets[b0:b1]
            sum_nll += float(
                F.cross_entropy(
                    capped.reshape(-1, eff_v),
                    tgt_c.reshape(-1),
                    reduction="sum",
                ).item()
            )
            top1_ok += int((capped.argmax(dim=-1) == tgt_c).sum().item())

        if was_train:
            self.train()
        return sum_nll, top1_ok, int(targets.numel())

    def compute_masked_query_logits(
        self,
        idx: Tensor,
        query_mask: Tensor,
    ) -> Tensor:
        """Compute exact `(N_query, V_valid)` softcapped `fp32` logits only at `query_mask` (`<= 8` args)."""
        x_final, copy_log_odds, _, _ = self.encode_trunk_features(idx, targets_for_mtp=None)
        b_idx, t_idx = query_mask.nonzero(as_tuple=True)
        x_q = x_final[b_idx, t_idx]
        copy_lo_q = copy_log_odds[b_idx, t_idx]
        src_idx_q = idx[b_idx]

        uni_scale = F.softplus(self.uni_prior_logit.float()).to(x_q.dtype)
        uni_log_p = (
            torch.log(self.online_uni_token_probs.detach().clamp_min(1.0e-9))
            .to(x_q.dtype)
            .unsqueeze(0)
        )
        base_q = F.linear(x_q, self.lm_head.weight) + uni_scale * uni_log_p
        combined_q = base_q.scatter_add(
            dim=-1, index=src_idx_q, src=copy_lo_q.to(base_q.dtype)
        )
        eff_v = min(VALID_FINEWEB_VOCAB_SIZE, combined_q.size(-1))
        cap = float(self.cfg.logit_softcap)
        return cap * torch.tanh(combined_q[:, :eff_v].float() * (1.0 / cap))


class Wave80WideAdapter(Wave79FusedAdapter):
    """`Wave 80` adapter adding iso-token micro-batch `grad_accum` & query-masked probe training."""

    def __init__(
        self,
        key: str,
        label: str,
        model: WideLongCtxSchurBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 16,
        use_wsd_schedule: bool = False,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            use_wsd_schedule=use_wsd_schedule,
        )
        self.wide_model = model
        self.micro_batch_size = max(1, int(micro_batch_size))

    def _prepare_step_optimizers(self, step: int, total_steps: int) -> float:
        """Apply LR multiplier for `(step, total_steps)` and zero gradients (`<= 8` args)."""
        lr_mult = self._compute_lr_multiplier(step, total_steps)
        for opt, base_group_lrs in zip(self.optimizers, self.base_lrs):
            for pg, base_lr in zip(opt.param_groups, base_group_lrs):
                pg["lr"] = base_lr * lr_mult
            opt.zero_grad(set_to_none=True)
        return lr_mult

    def train_step(self, x_batch: Tensor, y_batch: Tensor, step: int, total_steps: int) -> float:
        """Execute one `bfloat16` step with automatic micro-batch gradient accumulation (`<= 8` args)."""
        self.wide_model.train()
        self._prepare_step_optimizers(step, total_steps)

        bsz = x_batch.size(0)
        mb = min(bsz, self.micro_batch_size)
        amp_on = x_batch.is_cuda
        weighted_loss = 0.0

        for b0 in range(0, bsz, mb):
            b1 = min(bsz, b0 + mb)
            weight = float(b1 - b0) / float(bsz)
            with torch.amp.autocast(
                device_type=x_batch.device.type, dtype=torch.bfloat16, enabled=amp_on
            ):
                _, mb_loss = self.wide_model(
                    x_batch[b0:b1],
                    targets=y_batch[b0:b1],
                    ingest_online=False,
                    return_logits=False,
                )
            assert mb_loss is not None
            (mb_loss * weight).backward()
            weighted_loss += float(mb_loss.detach().item()) * weight

        self.wide_model.ingest_online_unigram_batch(x_batch)
        for opt in self.optimizers:
            opt.step()
        return weighted_loss

    def train_masked_query_step(
        self,
        x_batch: Tensor,
        y_batch: Tensor,
        query_mask: Tensor,
        step: int,
        total_steps: int,
    ) -> float:
        """Train solely on `query_mask` positions (`Induction`/`MQAR`) without `(B, T, V)` allocation (`<= 8` args)."""
        self.wide_model.train()
        self._prepare_step_optimizers(step, total_steps)
        amp_on = x_batch.is_cuda
        b_idx, t_idx = query_mask.nonzero(as_tuple=True)
        with torch.amp.autocast(
            device_type=x_batch.device.type, dtype=torch.bfloat16, enabled=amp_on
        ):
            q_logits = self.wide_model.compute_masked_query_logits(x_batch, query_mask)
            loss = F.cross_entropy(q_logits, y_batch[b_idx, t_idx])
        loss.backward()
        self.wide_model.ingest_online_unigram_batch(x_batch)
        for opt in self.optimizers:
            opt.step()
        return float(loss.detach().item())


def build_wave80_variant_adapter(
    variant: Wave80ScaleVariantKind,
    device: torch.device,
    seed: int = 1337,
    use_wsd_schedule: bool = False,
    enable_compile: bool | None = None,
    num_layers_override: int | None = None,
    micro_batch_override: int | None = None,
) -> Wave80WideAdapter:
    """Instantiate any `Wave80ScaleVariantKind` (`d=256/384/512`, `T=512/1024`) cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    spec = get_wave80_scale_spec(variant)
    n_layers = int(num_layers_override) if num_layers_override is not None else spec.num_layers
    mb = int(micro_batch_override) if micro_batch_override is not None else spec.micro_batch_size

    cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=spec.complex_dim,
        num_layers=n_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=spec.compile_backbone,
    )
    model = WideLongCtxSchurBatonLM(cfg).to(device)
    should_compile = spec.compile_backbone if enable_compile is None else bool(enable_compile)
    if should_compile and device.type == "cuda":
        model.enable_compilation()

    warmup = 200 if use_wsd_schedule else 40
    opts = build_wave79_mup_optimizers(model, warmup_steps=warmup)
    return Wave80WideAdapter(
        key=variant.value,
        label=spec.label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=mb,
        use_wsd_schedule=use_wsd_schedule,
    )


__all__ = [
    "W80_BASE_SEQ_LEN",
    "W80_D512_MICRO_BATCH_T1024",
    "W80_DEFAULT_NUM_LAYERS",
    "W80_EVAL_VOCAB_CHUNK_TOKENS",
    "W80_LONG_SEQ_LEN",
    "W80_WIDTH_D256",
    "W80_WIDTH_D384",
    "W80_WIDTH_D512",
    "Wave80ScaleVariantKind",
    "Wave80WideAdapter",
    "WideLongCtxScaleSpec",
    "WideLongCtxSchurBatonLM",
    "build_wave80_variant_adapter",
    "get_wave80_scale_spec",
]
