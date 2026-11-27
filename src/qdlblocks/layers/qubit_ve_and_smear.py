"""Causal Bigram Ket Smear & Continuous Bottlenecked Value Embeddings (`Wave 91` / `Batch 8` / `PLAN_112`).

When to Use This Building Block:
- Use `CausalBigramKetSmear` (`--use-bigram-smear`) immediately after `QubitEnsembleReadIn` to mix
  each token's lifted multi-register state with its causal predecessor inside the same `<BOS>`
  document (`cos(alpha) * psi_t + sin(alpha) * psi_{t-1}`, masked at `t=0` and `<BOS>` boundaries),
  preserving exact per-register unit norm and `0.000` `Int8EquatorialPhaseTable` round-trip delta.
- Use `ContinuousBottleneckVEBank` + `ContinuousBottleneckVEGenerator` (`--ve-mode continuous_bottleneck`)
  to replace `77.27M` phase-quantized VE tables (`g_rms ~ 4.3e-7`) with `3 x (V x 128)` continuous
  bottlenecked embeddings (`19.3M–25.8M` params) lifted through a shared real Stiefel frame (`ve_generator`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91 Batch 8`):
- Extracted into its own clean module (Rule 1 & Rule 6 of `docs/SCRIPT_BEST_PRACTICES.md`) to keep
  `qubit_phase_lift.py <= 990` SLOC while resolving Batch 7's Rank #2 ReadIn/VE gradient starvation
  (`explorer_m4_b7_v6d_gap/handoff.md` §2.2 & §4.2).
- `100%` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free and zero `torch.complex64`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .qubit_conditioning_block import _resolve_compute_dtype

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md §3.5 (Wave 91 Batch 8)
# ==============================================================================
BIGRAM_SMEAR_DEFAULT_ALPHA: float = 0.25
BIGRAM_SMEAR_MAX_ALPHA: float = math.pi / 2.0
BIGRAM_SMEAR_DEFAULT_BOS_ID: int = 50256
BIGRAM_SMEAR_NORM_EPS: float = 1.0e-7

VE_BOTTLENECK_DEFAULT_DIM: int = 128
VE_BOTTLENECK_EMBED_INIT_STD: float = 0.02
VE_BOTTLENECK_NORM_EPS: float = 1.0e-7


class CausalBigramKetSmear(nn.Module):
    """`<BOS>`-isolated causal geodesic bigram smear on lifted register states (`0` forbidden ops)."""

    def __init__(
        self,
        num_registers: int,
        alpha_init: float = BIGRAM_SMEAR_DEFAULT_ALPHA,
        bos_token_id: int = BIGRAM_SMEAR_DEFAULT_BOS_ID,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.bos_token_id = int(bos_token_id)
        clamped = max(0.0, min(BIGRAM_SMEAR_MAX_ALPHA - 1.0e-4, float(alpha_init)))
        frac = clamped / BIGRAM_SMEAR_MAX_ALPHA
        raw_init = math.sqrt(frac / max(1.0e-6, 1.0 - frac))
        self.alpha_raw = nn.Parameter(torch.full((self.num_registers,), raw_init, dtype=torch.float32))

    def effective_alpha(self) -> Tensor:
        """Return bounded mixing angle `alpha in [0, pi/2)` via rational squashing."""
        r_sq = self.alpha_raw.float().square()
        return BIGRAM_SMEAR_MAX_ALPHA * (r_sq / (1.0 + r_sq))

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        doc_ids: Tensor | None = None,
        idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Mix `psi_t` with `psi_{t-1}` causally within `<BOS>` documents preserving unit norm (`<= 8` args)."""
        if psi_re.size(1) <= 1:
            return psi_re, psi_im

        out_dt = _resolve_compute_dtype(psi_re)
        acc_dt = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
        pr = psi_re.to(dtype=acc_dt)
        pi = psi_im.to(dtype=acc_dt)

        alpha = self.effective_alpha().to(dtype=acc_dt)
        if pr.ndim == 5:
            b_shape = (1, 1, self.num_registers, 1, 1)
            norm_dim = -2
        else:
            b_shape = (1, 1, self.num_registers, 1)
            norm_dim = -1
        c_a = torch.cos(alpha).view(*b_shape)
        s_a = torch.sin(alpha).view(*b_shape)

        bsz, seq_t = pr.shape[:2]
        mask_bool: Tensor | None = None
        if doc_ids is not None:
            mask_bool = doc_ids[:, 1:] == doc_ids[:, :-1]
        elif idx is not None:
            mask_bool = idx[:, 1:] != self.bos_token_id

        if mask_bool is not None:
            m_view = mask_bool.view(bsz, seq_t - 1, *([1] * (pr.ndim - 2)))
            s_eff = s_a * m_view.to(dtype=acc_dt)
        else:
            m_view = None
            s_eff = s_a

        mix_re = c_a * pr[:, 1:] + s_eff * pr[:, :-1]
        mix_im = c_a * pi[:, 1:] + s_eff * pi[:, :-1]
        inv_n = torch.rsqrt((mix_re * mix_re + mix_im * mix_im).sum(dim=norm_dim, keepdim=True) + BIGRAM_SMEAR_NORM_EPS)
        norm_re = mix_re * inv_n
        norm_im = mix_im * inv_n

        if m_view is not None:
            norm_re = torch.where(m_view, norm_re, pr[:, 1:])
            norm_im = torch.where(m_view, norm_im, pi[:, 1:])

        out_re = torch.cat([pr[:, :1], norm_re], dim=1).to(dtype=out_dt).contiguous()
        out_im = torch.cat([pi[:, :1], norm_im], dim=1).to(dtype=out_dt).contiguous()
        return out_re, out_im


class ContinuousBottleneckVEBank(nn.Module):
    """Continuous `V x d_bot` Value Embedding bank (`std=0.02`, `0` `int8` phase quantization)."""

    def __init__(
        self,
        vocab_size: int,
        bottleneck_dim: int = VE_BOTTLENECK_DEFAULT_DIM,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.embed = nn.Embedding(self.vocab_size, self.bottleneck_dim)
        nn.init.normal_(self.embed.weight, mean=0.0, std=VE_BOTTLENECK_EMBED_INIT_STD)

    def forward(self, idx: Tensor) -> Tensor:
        """Look up token embeddings `(B, T, bottleneck_dim)`."""
        return self.embed(idx.to(torch.long))


class ContinuousBottleneckVEGenerator(nn.Module):
    """Shared real Stiefel/isometric generator lifting `d_bot -> (ve_re, ve_im)` normalized per register."""

    def __init__(
        self,
        num_registers: int,
        subspace_dim: int,
        bottleneck_dim: int = VE_BOTTLENECK_DEFAULT_DIM,
    ) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        self.complex_dim = self.num_registers * self.subspace_dim
        self.bottleneck_dim = int(bottleneck_dim)
        self.out_dim = 2 * self.complex_dim
        self.weight = nn.Parameter(torch.empty((self.out_dim, self.bottleneck_dim), dtype=torch.float32))
        with torch.no_grad():
            if self.out_dim >= self.bottleneck_dim:
                nn.init.orthogonal_(self.weight)
            else:
                nn.init.orthogonal_(self.weight.t())

    def forward(self, emb_bt: Tensor) -> tuple[Tensor, Tensor]:
        """Project `(B, T, d_bot)` via `ve_generator` into per-register unit-norm `(ve_re, ve_im)`."""
        bsz, seq_t, _ = emb_bt.shape
        if emb_bt.is_cuda and torch.is_autocast_enabled():
            out_dt = torch.get_autocast_dtype("cuda")
        else:
            out_dt = torch.bfloat16 if emb_bt.dtype == torch.bfloat16 else emb_bt.dtype
        w_dt = out_dt if (emb_bt.is_cuda and torch.is_autocast_enabled()) else self.weight.dtype
        raw = F.linear(emb_bt.to(dtype=w_dt), self.weight.to(dtype=w_dt)).float()
        raw_re, raw_im = raw.chunk(2, dim=-1)
        rr = raw_re.view(bsz, seq_t, self.num_registers, self.subspace_dim)
        ri = raw_im.view(bsz, seq_t, self.num_registers, self.subspace_dim)
        inv_n = torch.rsqrt((rr * rr + ri * ri).sum(dim=-1, keepdim=True) + VE_BOTTLENECK_NORM_EPS)
        ve_re = (rr * inv_n).reshape(bsz, seq_t, self.complex_dim).to(dtype=out_dt).contiguous()
        ve_im = (ri * inv_n).reshape(bsz, seq_t, self.complex_dim).to(dtype=out_dt).contiguous()
        return ve_re, ve_im


__all__ = [
    "BIGRAM_SMEAR_DEFAULT_ALPHA",
    "BIGRAM_SMEAR_MAX_ALPHA",
    "CausalBigramKetSmear",
    "ContinuousBottleneckVEBank",
    "ContinuousBottleneckVEGenerator",
    "VE_BOTTLENECK_DEFAULT_DIM",
    "VE_BOTTLENECK_EMBED_INIT_STD",
]
