"""Wave 83B Non-Dying Leaky Boson, Mirror Value-Embedding (`value_embeds`), & Gated U-Net Baton (`EXPERIMENT_PLAN_104.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 83B` (`EXPERIMENT_PLAN_104.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Waves 79–82` 100% frozen (Rule 6) and composing their verified building blocks directly
without copy-paste (Rule 4). Directly resolves the three mechanistic bottlenecks uncovered by
`Wave 83A` (`EXPERIMENT_PLAN_103.md` / `out_of_doc_recall_mlp_spectrum_and_fact_probe.py`):

1. **Strictly Monotone Non-Dying Leaky Squared Boson (`BosonActivationKind.MONOTONE_LEAKY_BOSON`)**:
   - In `Wave 82`, `27.5%` (`6,764 / 24,576`) of `ReLU(u)^2` neurons died permanently (`100.0%` of `L5`
     and `85.4%` of `L0`) because $\\frac{d}{du}\\operatorname{ReLU}(u)^2 \\equiv 0$ on $u \\le 0$.
   - `apply_boson_mlp_envelope` evaluates $b_{\\text{leaky}}(u) = u_+^2 - \\varepsilon_{\\text{quad}} u_-^2 - \\varepsilon_{\\text{lin}} u_-$,
     preserving exact $u^2$ Boson selectivity on $u > 0$ while guaranteeing strictly positive derivative
     $b'_{\\text{leaky}}(u) = 2\\varepsilon_{\\text{quad}}|u| + \\varepsilon_{\\text{lin}} \\ge 0.01 > 0$ everywhere on $u < 0$.
2. **Mirror-Symmetric Head-Normalized Token Value-Embedding Baton (`value_embeds` + `ve_gate`)**:
   - Allocates $K_{\\text{ve}} \\le L // 2$ `50,304`-aligned token tables `self.value_embeds[0..K_ve-1]`
     shared across U-Net mirror pairs $(\\ell, L - 1 - \\ell)$ (e.g., `(L0<->L7), (L1<->L6), (L2<->L5)`).
   - Normalizes each `32`-D head ket via `F.rms_norm` (`0.0%` `D0` vs `D9` norm starvation in Attention `V`)
     and modulates via input-conditioned `2 * sigmoid(ve_gate(h_norm[..., :32])) * ve_head_scale`,
     relieving `block_lambdas` (`lam_x0 = +23.24` in `Wave 82`) from hijacking the residual highway.
3. **RMS-Matched Per-Head Input-Gated U-Net Skip Baton (`RMSMatchedHeadGatedUNetSkip`)**:
   - Normalizes popped encoder states to match detached decoder stream RMS `rms_x * F.rms_norm(x_enc)`
     and gates each of the $H = D // 32$ complex $\\mathbb{C}^{16}$ head subspaces via `sigmoid(b_skip + W_skip h_norm[:32])`
     (`b_skip = -1.50`), preventing encoder bursts from overwhelming decoder `L5`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from ..optim.muon import StiefelMuon, StiefelMuonConfig
from .architecture_xray_diagnostics import VALID_FINEWEB_VOCAB_SIZE
from .wave77_baton_ladder_models import (
    DEFAULT_W77_ATTN_SCALE,
    MUP_BASE_REAL_DIM,
    W77_HEAD_BASE_LR_AT_D256,
    W77_MUON_BASE_LR,
    W77_MUON_MOMENTUM,
    W77_MUON_MOMENTUM_INIT,
    W77_SCALAR_BASE_LR,
    W77_WTE_BASE_LR,
    WSD_COOLDOWN_FRACTION,
)
from .wave77_quantum_routing_primitives import (
    COMPLEX_HEAD_DIM,
    build_bos_anchor_sink_doc_masks,
)
from .wave78_unified_mup_carbon_baton import DEFAULT_W78_MLP_EXPANSION
from .wave79_fused_schur_and_induction_baton import (
    W79_COPY_SCALAR_LR,
    FusedUnifiedBatonConfig,
    FusedUnifiedSchurBatonBlock,
    _apply_complex_rope_bhtd,
    _get_compiled_flex_attn,
    build_bos_doc_flex_block_mask,
)
from .wave81_fp8_and_bos_packed_baton import (
    FP8CapableLinear,
    LinearPrecisionMode,
    RMSMatchedInAttentionSchurRouter,
    W81_PADDED_VOCAB_SIZE,
    Wave81AcceleratedConfig,
    _softcap_padded_scatter_ce_chunk,
)
from .wave82_deep_wide_900m_baton import (
    Wave82CompiledEpilogueBatonLM,
    Wave82ScaleVariantKind,
    Wave82ZeroSyncDeepAdapter,
    get_wave82_scale_spec,
)
from .wave82_thermal_batch_controller_and_dist_muon import TokenInvariantForeachEMATracker

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_104.md Section 3)
# ==============================================================================
W83B_BOSON_NEG_QUAD_LEAK: float = 0.02
W83B_BOSON_NEG_LIN_LEAK: float = 0.01
W83B_GATE_SLICE_DIM: int = 32
W83B_VE_INIT_STD: float = 0.50
W83B_VE_HEAD_INIT_SCALE: float = 0.50
W83B_VE_BASE_LR: float = 0.08
W83B_GATE_PROJ_LR: float = 0.015
W83B_UNET_SKIP_INIT_LOGIT: float = -1.50
W83B_WSD_MIN_LR_FLOOR: float = 0.01
W83B_EVAL_MAX_CHUNK_TOKENS: int = 1024


# ==============================================================================
# Pillar 1: Strategy Enums & Frozen Architecture Spec (Rules 2 & 3)
# ==============================================================================
class BosonActivationKind(str, Enum):
    """Boson-MLP pointwise number-operator envelope strategy (Rule 3)."""

    RELU_SQUARED = "relu_squared"
    MONOTONE_LEAKY_BOSON = "monotone_leaky_boson"


class UNetSkipRoutingKind(str, Enum):
    """U-Net encoder-to-decoder highway skip routing strategy (Rule 3)."""

    SCALAR_LEGACY = "scalar_legacy"
    RMS_MATCHED_HEAD_GATED = "rms_matched_head_gated"


@dataclass(frozen=True)
class Wave83BArchSpec:
    """Frozen architectural specification for `Wave 83B` (`<= 8` fields, Rule 2)."""

    scale_variant: Wave82ScaleVariantKind = Wave82ScaleVariantKind.S4_D512_8L_T1024
    boson_activation: BosonActivationKind = BosonActivationKind.MONOTONE_LEAKY_BOSON
    unet_skip_mode: UNetSkipRoutingKind = UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED
    num_ve_banks: int = 3
    precision_mode: LinearPrecisionMode = "bf16_padded"
    compile_backbone: bool = True
    compile_epilogue: bool = True
    wsd_min_lr_floor: float = W83B_WSD_MIN_LR_FLOOR


def resolve_mirror_symmetric_ve_bank_map(
    num_layers: int,
    num_ve_banks: int,
) -> tuple[int | None, ...]:
    """Map layer `0..L-1` to mirror-symmetric `value_embeds` bank index `0..K_eff-1` or `None` (`<= 8` args)."""
    k_eff = min(max(0, int(num_ve_banks)), max(0, int(num_layers) // 2))
    mapping: list[int | None] = []
    for l_idx in range(int(num_layers)):
        if l_idx < k_eff:
            mapping.append(l_idx)
        elif l_idx >= int(num_layers) - k_eff:
            mapping.append((int(num_layers) - 1) - l_idx)
        else:
            mapping.append(None)
    return tuple(mapping)


def apply_boson_mlp_envelope(u: Tensor, mode: BosonActivationKind) -> Tensor:
    """Evaluate `relu_squared` or strictly monotone non-dying `monotone_leaky_boson` (`<= 8` args)."""
    if mode == BosonActivationKind.RELU_SQUARED:
        return F.relu(u).square()
    u_pos = F.relu(u)
    u_neg = F.relu(-u)
    return (
        u_pos * u_pos
        - W83B_BOSON_NEG_QUAD_LEAK * (u_neg * u_neg)
        - W83B_BOSON_NEG_LIN_LEAK * u_neg
    )


# ==============================================================================
# Pillar 2: RMS-Matched Per-Head Input-Gated U-Net Skip & `ve` Schur Block
# ==============================================================================
class RMSMatchedHeadGatedUNetSkip(nn.Module):
    """Scale-invariant per-head input-conditioned U-Net skip connection (`0` graph breaks)."""

    def __init__(self, real_dim: int) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        self.head_real_dim = 2 * COMPLEX_HEAD_DIM
        self.num_heads = self.real_dim // self.head_real_dim
        self.slice_dim = min(W83B_GATE_SLICE_DIM, self.real_dim)

        self.skip_gate_proj = nn.Linear(self.slice_dim, self.num_heads, bias=False)
        nn.init.zeros_(self.skip_gate_proj.weight)
        self.skip_bias = nn.Parameter(
            torch.full((self.num_heads,), W83B_UNET_SKIP_INIT_LOGIT, dtype=torch.float32)
        )

    def compute_head_gates(self, x_dec: Tensor) -> Tensor:
        """Return `(B, T, H, 1)` input-conditioned U-Net skip gates in `(0, 1)` (`<= 8` args)."""
        x_norm = F.rms_norm(x_dec, (self.real_dim,), eps=1.0e-6)
        raw_logits = self.skip_gate_proj(x_norm[..., : self.slice_dim]).float() + self.skip_bias
        return torch.sigmoid(raw_logits).unsqueeze(-1).to(x_dec.dtype)

    def forward(self, x_dec: Tensor, x_enc: Tensor) -> Tensor:
        """Blend RMS-matched `x_enc` into `x_dec` across $H$ complex $\\mathbb{C}^{16}$ head subspaces."""
        bsz, seq_len, d_real = x_dec.shape
        rms_dec = (
            x_dec.float()
            .square()
            .mean(dim=-1, keepdim=True)
            .add(1.0e-6)
            .sqrt()
            .detach()
            .to(x_dec.dtype)
        )
        enc_matched = rms_dec * F.rms_norm(x_enc, (d_real,), eps=1.0e-6)
        gates = self.compute_head_gates(x_dec)
        gated_enc = (
            gates * enc_matched.view(bsz, seq_len, self.num_heads, self.head_real_dim)
        ).reshape(bsz, seq_len, d_real)
        return x_dec + gated_enc


class Wave83BValueEmbedSchurBlock(FusedUnifiedSchurBatonBlock):
    """`Wave 83B` U-Net Schur block with head-normalized `value_embeds` & non-dying Leaky Boson MLP."""

    def __init__(
        self,
        cfg: FusedUnifiedBatonConfig,
        layer_idx: int,
        boson_activation: BosonActivationKind = BosonActivationKind.MONOTONE_LEAKY_BOSON,
        has_ve_bank: bool = False,
        rms_matched_schur: bool = True,
        use_fp8_mlp: bool = False,
    ) -> None:
        super().__init__(cfg, layer_idx=layer_idx)
        self.boson_activation = boson_activation
        self.has_ve_bank = bool(has_ve_bank)
        self.gate_slice_dim = min(W83B_GATE_SLICE_DIM, self.real_dim)

        if rms_matched_schur and self.in_attn_schur is not None:
            self.in_attn_schur = RMSMatchedInAttentionSchurRouter(real_dim=self.real_dim)

        if use_fp8_mlp:
            init_std = 0.5 / math.sqrt(float(self.real_dim))
            hidden = DEFAULT_W78_MLP_EXPANSION * self.real_dim
            self.mlp_up = FP8CapableLinear(self.real_dim, hidden, use_fp8=True)
            self.mlp_phase_gate = FP8CapableLinear(self.real_dim, hidden, use_fp8=True)
            self.mlp_down = FP8CapableLinear(hidden, self.real_dim, use_fp8=True)
            nn.init.normal_(self.mlp_up.weight, std=init_std)
            nn.init.normal_(self.mlp_phase_gate.weight, std=init_std)
            nn.init.zeros_(self.mlp_down.weight)

        if self.has_ve_bank:
            self.ve_gate = nn.Linear(self.gate_slice_dim, self.num_heads, bias=False)
            nn.init.zeros_(self.ve_gate.weight)
            self.ve_head_scale = nn.Parameter(
                torch.full((1, self.num_heads, 1, 1), W83B_VE_HEAD_INIT_SCALE, dtype=torch.float32)
            )
        else:
            self.ve_gate = None
            self.ve_head_scale = None

    def _encode_ve_attn_and_norm(
        self,
        x_in: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: BlockMask | None,
        dense_doc_mask: Tensor | None,
        same_prev_tok: Tensor,
        v_0: Tensor | None,
        ve_tok: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(attn_clean_flat, h_norm, v_next_0)` with head-normalized `ve_tok` (`<= 8` args)."""
        bsz, seq_len, d_real = x_in.shape
        h_norm = F.rms_norm(x_in, (d_real,), eps=1.0e-6)
        q_raw, k_raw, v_raw = self.qkv_proj(h_norm).chunk(3, dim=-1)
        q = q_raw.view(bsz, seq_len, self.num_heads, self.head_real_dim).permute(0, 2, 1, 3)
        k = k_raw.view(bsz, seq_len, self.num_heads, self.head_real_dim).permute(0, 2, 1, 3)
        v = v_raw.view(bsz, seq_len, self.num_heads, self.head_real_dim).permute(0, 2, 1, 3)

        q = _apply_complex_rope_bhtd(F.rms_norm(q, (self.head_real_dim,), eps=1.0e-6), cos_4d, sin_4d)
        k = _apply_complex_rope_bhtd(F.rms_norm(k, (self.head_real_dim,), eps=1.0e-6), cos_4d, sin_4d)

        if seq_len > 1:
            sp = same_prev_tok.unsqueeze(1)
            k_shifted = torch.where(sp, k[:, :, :-1, 24:], k[:, :, 1:, 24:])
            k = torch.cat([k[..., :24], torch.cat([k[:, :, :1, 24:], k_shifted], dim=2)], dim=-1)

        if v_0 is None:
            v_next_0 = v
        else:
            v_next_0 = v_0
            assert self.v0_mix_logit is not None
            v = torch.lerp(v, v_0, torch.sigmoid(self.v0_mix_logit).to(v.dtype))

        if ve_tok is not None and self.ve_gate is not None and self.ve_head_scale is not None:
            ve_bhtd = ve_tok.view(bsz, seq_len, self.num_heads, self.head_real_dim).permute(0, 2, 1, 3)
            ve_norm = F.rms_norm(ve_bhtd, (self.head_real_dim,), eps=1.0e-6)
            gate_bht1 = (
                2.0
                * torch.sigmoid(self.ve_gate(h_norm[..., : self.gate_slice_dim]).float())
                .permute(0, 2, 1)
                .unsqueeze(-1)
            )
            scale = (gate_bht1 * self.ve_head_scale).to(v.dtype)
            v = v + scale * ve_norm.to(v.dtype)

        if flex_bm is not None:
            flex_fn = (
                flex_attention
                if torch.compiler.is_compiling() or not q.is_cuda
                else _get_compiled_flex_attn()
            )
            attn_out = flex_fn(q, k, v, block_mask=flex_bm, scale=DEFAULT_W77_ATTN_SCALE)
        elif dense_doc_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=dense_doc_mask, scale=DEFAULT_W77_ATTN_SCALE
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=DEFAULT_W77_ATTN_SCALE
            )

        v_unit = F.normalize(v.float(), dim=-1, eps=1.0e-6).to(attn_out.dtype)
        echo_proj = (attn_out * v_unit).sum(dim=-1, keepdim=True) * v_unit
        attn_clean = (
            attn_out - torch.sigmoid(self.xsa_alpha).to(attn_out.dtype) * echo_proj
        ).permute(0, 2, 1, 3).reshape(bsz, seq_len, d_real)
        return attn_clean, h_norm, v_next_0

    def forward_with_ve(
        self,
        x: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: BlockMask | None,
        dense_doc_mask: Tensor | None,
        same_prev_tok: Tensor,
        v_0_and_ve: tuple[Tensor | None, Tensor | None],
    ) -> tuple[Tensor, Tensor]:
        """Execute one `<BOS>`-masked U-Net block with optional `ve_tok` & Leaky Boson (`<= 8` args)."""
        v_0, ve_tok = v_0_and_ve
        d_real = x.size(-1)
        lam = self.block_lambdas.to(x.dtype)
        x_in = lam[0] * x + lam[1] * x_0

        attn_clean, h_norm, v_next_0 = self._encode_ve_attn_and_norm(
            x_in, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev_tok, v_0, ve_tok
        )
        attn_routed = (
            self.in_attn_schur(attn_clean, h_norm)
            if self.in_attn_schur is not None
            else attn_clean
        )
        ds = self.depth_scale
        x_mid = x_in + ds * self.out_proj(attn_routed)

        m_in = F.rms_norm(x_mid, (d_real,), eps=1.0e-6)
        boson_amp = apply_boson_mlp_envelope(self.mlp_up(m_in), self.boson_activation)
        phase_mod = 1.0 + 0.25 * torch.tanh(self.mlp_phase_gate(m_in))
        x_out = x_mid + ds * self.mlp_down(boson_amp * phase_mod)
        return x_out, v_next_0

    def forward(
        self,
        x: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: BlockMask | None,
        dense_doc_mask: Tensor | None,
        same_prev_tok: Tensor,
        v_0: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Backward-compatible 8-arg `forward` delegating to `forward_with_ve(..., (v_0, None))`."""
        return self.forward_with_ve(
            x, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev_tok, (v_0, None)
        )


# ==============================================================================
# Pillar 3: `Wave83BValueEmbedGatedUNetBatonLM` (Compiled Trunk + Epilogue + CE)
# ==============================================================================
class Wave83BValueEmbedGatedUNetBatonLM(Wave82CompiledEpilogueBatonLM):
    """`Wave 83B` Quantum Schur Baton LM with `value_embeds`, Head-Gated U-Net Skips, & Leaky Boson."""

    def __init__(
        self,
        cfg: FusedUnifiedBatonConfig,
        w81_cfg: Wave81AcceleratedConfig,
        arch_spec: Wave83BArchSpec,
    ) -> None:
        super().__init__(cfg, w81_cfg, compile_epilogue=arch_spec.compile_epilogue)
        self.arch_spec = arch_spec
        self.layer_to_ve_bank = resolve_mirror_symmetric_ve_bank_map(
            self.num_layers, arch_spec.num_ve_banks
        )
        self.effective_ve_banks = sum(1 for k in range(self.num_layers // 2) if self.layer_to_ve_bank[k] is not None)

        self.blocks = nn.ModuleList(
            [
                Wave83BValueEmbedSchurBlock(
                    cfg=cfg,
                    layer_idx=i,
                    boson_activation=arch_spec.boson_activation,
                    has_ve_bank=(self.layer_to_ve_bank[i] is not None),
                    rms_matched_schur=w81_cfg.rms_matched_schur,
                    use_fp8_mlp=self.use_fp8_mlp,
                )
                for i in range(self.num_layers)
            ]
        )

        head_vocab = (
            VALID_FINEWEB_VOCAB_SIZE
            if w81_cfg.precision_mode == "bf16_unpadded"
            else W81_PADDED_VOCAB_SIZE
        )
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(head_vocab, self.real_dim) for _ in range(self.effective_ve_banks)]
        )
        for ve_emb in self.value_embeds:
            nn.init.normal_(ve_emb.weight, std=W83B_VE_INIT_STD)
            if head_vocab > VALID_FINEWEB_VOCAB_SIZE:
                with torch.no_grad():
                    ve_emb.weight[VALID_FINEWEB_VOCAB_SIZE:].zero_()

        n_dec = max(1, self.num_layers // 2)
        if arch_spec.unet_skip_mode == UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED:
            self.register_parameter("skip_weights", None)
            self.gated_unet_skips: nn.ModuleList | None = nn.ModuleList(
                [RMSMatchedHeadGatedUNetSkip(self.real_dim) for _ in range(n_dec)]
            )
        else:
            self.gated_unet_skips = None

        self._compiled_ve_trunk_fn: Any = None

    def enable_compilation(self) -> None:
        """Compile `_run_ve_unet_blocks_pure`, `MTP+Copy` epilogue, and `50,304` chunked softcap CE."""
        if self._compiled_ve_trunk_fn is None:
            self._compiled_ve_trunk_fn = torch.compile(self._run_ve_unet_blocks_pure, dynamic=False)
        if not self.use_fp8_head and self._compiled_ce_chunk_fn is None:
            self._compiled_ce_chunk_fn = torch.compile(
                _softcap_padded_scatter_ce_chunk, dynamic=False
            )
        if self.compile_epilogue and self._compiled_epilogue_train_fn is None:
            self._compiled_epilogue_train_fn = torch.compile(
                self._run_mtp_and_copy_epilogue_train, dynamic=False
            )
            self._compiled_epilogue_eval_fn = torch.compile(
                self._run_mtp_and_copy_epilogue_eval, dynamic=False
            )

    def _run_ve_unet_blocks_pure(
        self,
        idx: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: BlockMask | None,
        dense_doc_mask: Tensor | None,
        same_prev: Tensor,
    ) -> Tensor:
        """Pure tensor-in/tensor-out `ve` + head-gated U-Net stack for `torch.compile` (`<= 8` args)."""
        ve_tensors: list[Tensor] = [ve_emb(idx) for ve_emb in self.value_embeds]
        x = x_0
        v_0: Tensor | None = None
        n_half = self.num_layers // 2
        enc_stack: list[Tensor] = []

        for l_idx, blk in enumerate(self.blocks):
            assert isinstance(blk, Wave83BValueEmbedSchurBlock)
            if self.num_layers >= 4 and l_idx >= n_half and enc_stack:
                x_enc = enc_stack.pop()
                dec_slot = l_idx - n_half
                if self.gated_unet_skips is not None:
                    x = self.gated_unet_skips[dec_slot](x, x_enc)
                else:
                    assert self.skip_weights is not None
                    skip_g = torch.sigmoid(self.skip_weights[dec_slot]).to(x.dtype)
                    x = x + skip_g * x_enc

            b_idx = self.layer_to_ve_bank[l_idx]
            ve_tok = ve_tensors[b_idx] if b_idx is not None else None
            x, v_0 = blk.forward_with_ve(
                x, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev, (v_0, ve_tok)
            )
            if self.num_layers >= 4 and l_idx < n_half:
                enc_stack.append(x)
        return x

    def encode_trunk_features(
        self,
        idx: Tensor,
        targets_for_mtp: Tensor | None = None,
        force_eager: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Encode `idx` `(B, T)` via compiled `ve` U-Net trunk + compiled MTP/Copy epilogue (`<= 8` args)."""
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
            self._compiled_ve_trunk_fn is not None
            and idx.is_cuda
            and not force_eager
            and all(
                blk.in_attn_schur is None or blk.in_attn_schur.eval_channel_mode == "normal"
                for blk in self.blocks
            )
        )
        if can_compile:
            x = self._compiled_ve_trunk_fn(
                idx, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev
            )
        else:
            x = self._run_ve_unet_blocks_pure(
                idx, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev
            )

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
            if (
                (not self.training)
                and targets_for_mtp is None
                and self._compiled_epilogue_eval_fn is not None
            ):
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

    @torch.no_grad()
    def inspect_wave83b_boson_ve_and_skip_telemetry(
        self,
        x_eval: Tensor,
        micro_batch: int = 4,
    ) -> dict[str, Any]:
        """Audit per-layer positive-cone dead neurons, `lam_x`/`lam_x0`, `ve_gate`, & `unet_skip` (`<= 8` args)."""
        was_tr = self.training
        self.eval()
        dev = next(self.parameters()).device
        bsz, seq_len = x_eval.shape
        mb = max(1, min(int(micro_batch), bsz))
        n_lay = self.num_layers
        n_half = n_lay // 2
        hidden = int(self.blocks[0].mlp_up.weight.size(0))

        pos_fire_counts = [torch.zeros(hidden, dtype=torch.float64) for _ in range(n_lay)]
        pos_active_sum = [0.0] * n_lay
        ve_gate_sums = [0.0] * n_lay
        skip_gate_sums = [0.0] * max(1, n_half)
        n_batches = 0
        total_toks = float(bsz * seq_len)

        amp_on = dev.type == "cuda"
        for b0 in range(0, bsz, mb):
            b1 = min(bsz, b0 + mb)
            idx = x_eval[b0:b1].to(dev)
            n_batches += 1
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                x_0, _, _, same_prev = self._embed_and_smear(idx)
                mask_pack = build_bos_anchor_sink_doc_masks(idx)
                cos_4d, sin_4d = self._get_rope_cos_sin(seq_len, dev)
                t_i = torch.arange(seq_len, device=dev).unsqueeze(1)
                s_i = torch.arange(seq_len, device=dev).unsqueeze(0)
                dense_mask = ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)
                ve_tensors = [ve_emb(idx) for ve_emb in self.value_embeds]

                x = x_0
                v_0: Tensor | None = None
                enc_stack: list[Tensor] = []
                for l_idx, blk in enumerate(self.blocks):
                    assert isinstance(blk, Wave83BValueEmbedSchurBlock)
                    if n_lay >= 4 and l_idx >= n_half and enc_stack:
                        x_enc = enc_stack.pop()
                        d_slot = l_idx - n_half
                        if self.gated_unet_skips is not None:
                            g_sk = self.gated_unet_skips[d_slot].compute_head_gates(x)
                            skip_gate_sums[d_slot] += float(g_sk.float().mean().item())
                            x = self.gated_unet_skips[d_slot](x, x_enc)
                        else:
                            assert self.skip_weights is not None
                            sg = torch.sigmoid(self.skip_weights[d_slot])
                            skip_gate_sums[d_slot] += float(sg.item())
                            x = x + sg.to(x.dtype) * x_enc

                    b_idx = self.layer_to_ve_bank[l_idx]
                    ve_tok = ve_tensors[b_idx] if b_idx is not None else None
                    lam = blk.block_lambdas.to(x.dtype)
                    x_in = lam[0] * x + lam[1] * x_0
                    attn_clean, h_norm, v_0 = blk._encode_ve_attn_and_norm(
                        x_in, cos_4d, sin_4d, None, dense_mask, same_prev, v_0, ve_tok
                    )
                    if blk.ve_gate is not None and blk.ve_head_scale is not None:
                        gv = 2.0 * torch.sigmoid(
                            blk.ve_gate(h_norm[..., : blk.gate_slice_dim]).float()
                        )
                        eff_ve = gv.mean().item() * float(blk.ve_head_scale.float().mean().item())
                        ve_gate_sums[l_idx] += eff_ve

                    attn_r = (
                        blk.in_attn_schur(attn_clean, h_norm)
                        if blk.in_attn_schur is not None
                        else attn_clean
                    )
                    x_mid = x_in + blk.depth_scale * blk.out_proj(attn_r)
                    m_in = F.rms_norm(x_mid, (self.real_dim,), eps=1.0e-6)
                    u_pre = blk.mlp_up(m_in).float()
                    is_pos = u_pre > 0.0
                    pos_fire_counts[l_idx] += is_pos.sum(dim=(0, 1)).double().cpu()
                    pos_active_sum[l_idx] += float(is_pos.sum().item())

                    boson_amp = apply_boson_mlp_envelope(u_pre.to(m_in.dtype), blk.boson_activation)
                    phase_mod = 1.0 + 0.25 * torch.tanh(blk.mlp_phase_gate(m_in))
                    x = x_mid + blk.depth_scale * blk.mlp_down(boson_amp * phase_mod)
                    if n_lay >= 4 and l_idx < n_half:
                        enc_stack.append(x)

        if was_tr:
            self.train()

        per_layer: list[dict[str, Any]] = []
        total_pos_dead = 0
        max_abs_lam_x0 = 0.0
        denom_b = float(max(1, n_batches))
        for l_idx, blk in enumerate(self.blocks):
            p_dead = int((pos_fire_counts[l_idx] == 0).sum().item())
            total_pos_dead += p_dead
            lam = blk.block_lambdas.detach().float().cpu().tolist()
            max_abs_lam_x0 = max(max_abs_lam_x0, abs(float(lam[1])))
            sk_mean = (
                round(skip_gate_sums[l_idx - n_half] / denom_b, 4)
                if (n_lay >= 4 and l_idx >= n_half)
                else None
            )
            ve_mean = (
                round(ve_gate_sums[l_idx] / denom_b, 4)
                if self.layer_to_ve_bank[l_idx] is not None
                else None
            )
            per_layer.append(
                {
                    "layer": l_idx,
                    "ve_bank_idx": self.layer_to_ve_bank[l_idx],
                    "pos_cone_active_frac": round(pos_active_sum[l_idx] / max(1.0, total_toks * hidden), 5),
                    "pos_cone_dead_neurons": p_dead,
                    "lambda_x": round(float(lam[0]), 4),
                    "lambda_x0": round(float(lam[1]), 4),
                    "effective_ve_scale_mean": ve_mean,
                    "unet_decoder_skip_gate_mean": sk_mean,
                }
            )
        return {
            "boson_activation": self.arch_spec.boson_activation.value,
            "unet_skip_mode": self.arch_spec.unet_skip_mode.value,
            "num_ve_banks": self.effective_ve_banks,
            "total_pos_cone_dead_neurons": total_pos_dead,
            "max_abs_lambda_x0": round(max_abs_lam_x0, 4),
            "per_layer": per_layer,
        }

    @torch.no_grad()
    def inspect_routing_telemetry_on_sample(self, x_sample: Tensor) -> dict[str, Any]:
        """Inspect layerwise `mean_p_and`, `even/odd_purity`, `mtp` weights, & `copy` gate on `Wave 83B`."""
        was_tr = self.training
        self.eval()
        xb = x_sample[:2]
        _, seq_len = xb.shape
        x_0, ket0_re, ket0_im, same_prev = self._embed_and_smear(xb)
        mask_pack = build_bos_anchor_sink_doc_masks(xb)
        t_idx = torch.arange(seq_len, device=xb.device).unsqueeze(1)
        s_idx = torch.arange(seq_len, device=xb.device).unsqueeze(0)
        dense_doc_mask = ((s_idx <= t_idx).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)
        cos_4d, sin_4d = self._get_rope_cos_sin(seq_len, xb.device)
        ve_tensors = [ve_emb(xb) for ve_emb in self.value_embeds]

        x = x_0
        v_0: Tensor | None = None
        n_half = self.num_layers // 2
        enc_stack: list[Tensor] = []
        per_layer: list[dict[str, float]] = []

        for l_idx, blk in enumerate(self.blocks):
            assert isinstance(blk, Wave83BValueEmbedSchurBlock)
            if self.num_layers >= 4 and l_idx >= n_half and enc_stack:
                x_enc = enc_stack.pop()
                d_slot = l_idx - n_half
                if self.gated_unet_skips is not None:
                    x = self.gated_unet_skips[d_slot](x, x_enc)
                else:
                    assert self.skip_weights is not None
                    x = x + torch.sigmoid(self.skip_weights[d_slot]).to(x.dtype) * x_enc

            b_idx = self.layer_to_ve_bank[l_idx]
            ve_tok = ve_tensors[b_idx] if b_idx is not None else None
            lam = blk.block_lambdas.to(x.dtype)
            x_in = lam[0] * x + lam[1] * x_0
            attn_clean, h_norm, _ = blk._encode_ve_attn_and_norm(
                x_in, cos_4d, sin_4d, None, dense_doc_mask, same_prev, v_0, ve_tok
            )
            if blk.in_attn_schur is not None:
                snap = blk.in_attn_schur.inspect_pair_purity_on_sample(attn_clean, h_norm)
                snap["layer"] = float(l_idx)
                per_layer.append(snap)
            x, v_0 = blk.forward_with_ve(
                x, x_0, cos_4d, sin_4d, None, dense_doc_mask, same_prev, (v_0, ve_tok)
            )
            if self.num_layers >= 4 and l_idx < n_half:
                enc_stack.append(x)

        mps_p = 0.0
        h_w: list[float] = []
        if self.causal_mtp_sweep is not None:
            delta_mtp, _ = self.causal_mtp_sweep(x)
            x = x + delta_mtp
            if self.causal_mtp_sweep._last_mps_pand is not None:
                mps_p = round(float(self.causal_mtp_sweep._last_mps_pand.item()), 5)
            h_w = [
                round(float(v), 4)
                for v in F.softmax(
                    self.causal_mtp_sweep.horizon_pool_logits.detach().float(), dim=0
                ).tolist()
            ]
        x_final = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)
        _, copy_conf = self.copy_gate(
            xb, ket0_re, ket0_im, x_final, mask_pack.doc_same, self.online_uni_token_probs
        )
        if was_tr:
            self.train()
        return {
            "schur_mode": self.cfg.schur_mode,
            "boson_activation": self.arch_spec.boson_activation.value,
            "unet_skip_mode": self.arch_spec.unet_skip_mode.value,
            "num_ve_banks": self.effective_ve_banks,
            "per_layer_schur": per_layer,
            "mtp_mps_mean_p_and": mps_p,
            "mtp_horizon_pool_weights": h_w,
            "mean_copy_confidence": round(float(copy_conf.mean().item()), 5),
        }


# ==============================================================================
# Pillar 4: MuP + `StiefelMuon` Optimizer Partition & `Wave83BZeroSyncDeepAdapter`
# ==============================================================================
def build_wave83b_mup_optimizers(
    model: Wave83BValueEmbedGatedUNetBatonLM,
    warmup_steps: int = 200,
) -> list[torch.optim.Optimizer]:
    """Partition `2D` trunk operators into `StiefelMuon` and `value_embeds`/gates into `Adam` (`<= 8` args)."""
    muon_params: list[nn.Parameter] = []
    wte_params: list[nn.Parameter] = [model.wte_ket.weight]
    head_params: list[nn.Parameter] = [model.lm_head.weight]
    ve_params: list[nn.Parameter] = [ve.weight for ve in model.value_embeds]
    gate_proj_params: list[nn.Parameter] = []
    copy_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []

    excluded_ids = {id(model.wte_ket.weight), id(model.lm_head.weight)} | {
        id(p) for p in ve_params
    }
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in excluded_ids:
            continue
        if "ve_gate." in name or "skip_gate_proj." in name:
            gate_proj_params.append(p)
        elif (
            p.ndim >= 2
            and min(p.shape[-2], p.shape[-1]) >= 8
            and "ctx_gate_proj" not in name
            and "smear_gate" not in name
        ):
            muon_params.append(p)
        elif name.startswith("copy_gate."):
            copy_params.append(p)
        else:
            scalar_params.append(p)

    muon_opt = StiefelMuon(
        muon_params,
        lr=W77_MUON_BASE_LR,
        momentum=W77_MUON_MOMENTUM,
        weight_decay=0.01,
        decay_mode="cautious",
        aspect_scale=True,
        config=StiefelMuonConfig(
            nesterov=True,
            ns_steps=5,
            polar_method="polar_express",
            stiefel_penalty=0.0,
            use_normuon=True,
            use_twin_rail=False,
        ),
        momentum_warmup_steps=max(10, int(warmup_steps)),
        momentum_init=W77_MUON_MOMENTUM_INIT,
        ema_momentum=True,
        batched_ns=True,
    )

    head_lr = W77_HEAD_BASE_LR_AT_D256 * (float(MUP_BASE_REAL_DIM) / float(model.real_dim))
    is_cuda = next(model.parameters()).is_cuda
    adam_groups: list[dict[str, Any]] = [
        {"params": head_params, "lr": head_lr, "group_name": "lm_head"},
        {"params": wte_params, "lr": W77_WTE_BASE_LR, "group_name": "wte_ket"},
    ]
    if ve_params:
        adam_groups.append({"params": ve_params, "lr": W83B_VE_BASE_LR, "group_name": "value_embeds"})
    if gate_proj_params:
        adam_groups.append(
            {"params": gate_proj_params, "lr": W83B_GATE_PROJ_LR, "group_name": "ve_and_skip_gates"}
        )
    adam_groups.extend(
        [
            {"params": copy_params, "lr": W79_COPY_SCALAR_LR, "group_name": "copy_gate_scalars"},
            {"params": scalar_params, "lr": W77_SCALAR_BASE_LR, "group_name": "scalars"},
        ]
    )
    adam_opt = torch.optim.Adam(
        adam_groups,
        betas=(0.80, 0.95),
        eps=1.0e-8,
        fused=is_cuda,
    )
    return [muon_opt, adam_opt]


class Wave83BZeroSyncDeepAdapter(Wave82ZeroSyncDeepAdapter):
    """`Wave 83B` zero-sync adapter with configurable `wsd_min_lr_floor` (`0.01` default)."""

    def __init__(
        self,
        key: str,
        label: str,
        model: Wave83BValueEmbedGatedUNetBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 4,
        lr_scale: float = 1.0,
        wsd_min_lr_floor: float = W83B_WSD_MIN_LR_FLOOR,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            micro_batch_size=micro_batch_size,
            use_wsd_schedule=True,
            lr_scale=lr_scale,
        )
        self.w83b_model = model
        self.wsd_min_lr_floor = max(0.0, min(0.20, float(wsd_min_lr_floor)))

    def compute_tau_wsd_multiplier(self, step: int, tau_progress: float) -> float:
        """Compute exact warmup + token-progress `WSD` multiplier decaying to `wsd_min_lr_floor`."""
        if step <= self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        quench_tau = 1.0 - WSD_COOLDOWN_FRACTION
        if tau_progress <= quench_tau:
            return 1.0
        q_prog = min(1.0, (float(tau_progress) - quench_tau) / max(1.0e-6, WSD_COOLDOWN_FRACTION))
        flr = self.wsd_min_lr_floor
        return max(flr, 1.0 - (1.0 - flr) * q_prog)


def build_wave83b_baton_adapter(
    arch_spec: Wave83BArchSpec,
    device: torch.device,
    lr_scale: float = 1.0,
    warmup_steps: int = 200,
    micro_batch_override: int | None = None,
    seed: int = 1337,
) -> Wave83BZeroSyncDeepAdapter:
    """Instantiate `Wave83BValueEmbedGatedUNetBatonLM` + `StiefelMuon`/`Adam` cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    scale_spec = get_wave82_scale_spec(arch_spec.scale_variant)
    mb = (
        int(micro_batch_override)
        if micro_batch_override is not None
        else scale_spec.micro_batch_size
    )
    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=scale_spec.complex_dim,
        num_layers=scale_spec.num_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=arch_spec.compile_backbone,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=scale_spec.base_w80_proxy,
        precision_mode=arch_spec.precision_mode,
        rms_matched_schur=True,
        compile_backbone=arch_spec.compile_backbone,
        num_layers_override=scale_spec.num_layers,
    )
    model = Wave83BValueEmbedGatedUNetBatonLM(
        cfg=fused_cfg, w81_cfg=w81_cfg, arch_spec=arch_spec
    ).to(device)
    if arch_spec.compile_backbone and device.type == "cuda":
        model.enable_compilation()

    opts = build_wave83b_mup_optimizers(model, warmup_steps=warmup_steps)
    key = (
        f"w83b_{scale_spec.variant.value}_{arch_spec.boson_activation.value}"
        f"_{arch_spec.unet_skip_mode.value}_ve{arch_spec.num_ve_banks}"
    )
    label = (
        f"W83B ({scale_spec.num_layers}L, d={scale_spec.complex_dim}, T={scale_spec.seq_len}, "
        f"{arch_spec.boson_activation.value}, {arch_spec.unet_skip_mode.value}, ve={arch_spec.num_ve_banks})"
    )
    adapter = Wave83BZeroSyncDeepAdapter(
        key=key,
        label=label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=mb,
        lr_scale=lr_scale,
        wsd_min_lr_floor=arch_spec.wsd_min_lr_floor,
    )
    adapter.warmup_steps = int(warmup_steps)
    return adapter


@torch.no_grad()
def eval_wave83b_chunked_ce_and_top1(
    adapter: Wave83BZeroSyncDeepAdapter,
    x_val: Tensor,
    y_val: Tensor,
    micro_batch: int = 4,
    max_chunk_tokens: int = W83B_EVAL_MAX_CHUNK_TOKENS,
) -> tuple[float, float]:
    """Evaluate exact `50,257`-vocab `(val_ce, top1_acc)` in `1,024`-token slices (`0` full-logit spike)."""
    bsz = int(x_val.size(0))
    mb = max(1, min(int(micro_batch), bsz))
    total_nll = 0.0
    total_ok = 0
    total_tok = 0
    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        xb = x_val[b0:b1].to(adapter.device, non_blocking=True)
        yb = y_val[b0:b1].to(adapter.device, non_blocking=True)
        c_nll, c_ok, c_cnt = adapter.w83b_model.evaluate_chunked_nll_and_top1(
            xb, yb, max_chunk_tokens=max_chunk_tokens
        )
        total_nll += c_nll
        total_ok += c_ok
        total_tok += c_cnt
    denom = float(max(1, total_tok))
    return total_nll / denom, float(total_ok) / denom


class Wave83BZeroAllocEMATracker(TokenInvariantForeachEMATracker):
    """`Wave 83B` EMA tracker backing up hot weights onto host CPU RAM and using chunked CE (`-2.97 GB` VRAM)."""

    @torch.no_grad()
    def copy_shadow_into_model(self, shadow_kind: Literal["fast", "slow"]) -> list[Tensor]:
        """Swap `fast` or `slow` shadow into `live_params` while staging hot backups in host CPU RAM."""
        src_list = self.fast_tensors if shadow_kind == "fast" else self.slow_tensors
        backups = [p.detach().to(device="cpu").clone() for p in self.live_params]
        for p, sh in zip(self.live_params, src_list):
            p.data.copy_(sh.to(device=p.device, dtype=p.dtype))
        return backups

    @torch.no_grad()
    def restore_hot_weights(self, backups: list[Tensor]) -> None:
        """Restore live GPU parameters from CPU backup tensors (`<= 8` args)."""
        for p, bk in zip(self.live_params, backups):
            p.data.copy_(bk.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def evaluate_hot_fast_slow(
        self,
        adapter: Any,
        x_val: Tensor,
        y_val: Tensor,
        micro_batch: int = 4,
    ) -> dict[str, float]:
        """Evaluate `Hot`, `FastEMA`, and `SlowEMA` via `eval_wave83b_chunked_ce_and_top1` (`<= 8` args)."""
        hot_ce, hot_top1 = eval_wave83b_chunked_ce_and_top1(
            adapter, x_val, y_val, micro_batch=micro_batch
        )
        bk_fast = self.copy_shadow_into_model("fast")
        try:
            fast_ce, fast_top1 = eval_wave83b_chunked_ce_and_top1(
                adapter, x_val, y_val, micro_batch=micro_batch
            )
        finally:
            self.restore_hot_weights(bk_fast)

        bk_slow = self.copy_shadow_into_model("slow")
        try:
            slow_ce, slow_top1 = eval_wave83b_chunked_ce_and_top1(
                adapter, x_val, y_val, micro_batch=micro_batch
            )
        finally:
            self.restore_hot_weights(bk_slow)

        return {
            "hot_val_ce": round(hot_ce, 5),
            "fast_ema_val_ce": round(fast_ce, 5),
            "slow_ema_val_ce": round(slow_ce, 5),
            "thermal_gap_fast": round(hot_ce - fast_ce, 5),
            "thermal_gap_slow": round(hot_ce - slow_ce, 5),
            "hot_top1_acc": round(hot_top1, 5),
            "fast_ema_top1_acc": round(fast_top1, 5),
            "slow_ema_top1_acc": round(slow_top1, 5),
        }


__all__ = [
    "BosonActivationKind",
    "RMSMatchedHeadGatedUNetSkip",
    "UNetSkipRoutingKind",
    "W83B_BOSON_NEG_LIN_LEAK",
    "W83B_BOSON_NEG_QUAD_LEAK",
    "W83B_EVAL_MAX_CHUNK_TOKENS",
    "W83B_GATE_PROJ_LR",
    "W83B_GATE_SLICE_DIM",
    "W83B_UNET_SKIP_INIT_LOGIT",
    "W83B_VE_BASE_LR",
    "W83B_VE_HEAD_INIT_SCALE",
    "W83B_VE_INIT_STD",
    "W83B_WSD_MIN_LR_FLOOR",
    "Wave83BArchSpec",
    "Wave83BValueEmbedGatedUNetBatonLM",
    "Wave83BValueEmbedSchurBlock",
    "Wave83BZeroAllocEMATracker",
    "Wave83BZeroSyncDeepAdapter",
    "apply_boson_mlp_envelope",
    "build_wave83b_baton_adapter",
    "build_wave83b_mup_optimizers",
    "eval_wave83b_chunked_ce_and_top1",
    "resolve_mirror_symmetric_ve_bank_map",
]
