"""Isolated Hybrid-Mode Nonlinearity Strategy for Option 2 Density-Matrix Highway (`EXPERIMENT_PLAN_134.md`).

When to Use This Building Block:
- Use `HybridNonlinearityStrategy` and `resolve_option2_nonlinearity_strategy(mode)` when running
  `Option2DensityHighwayGPT` with `nonlinearity_mode="hybrid"` (`sigmoid`, `exp(-softplus(u))`,
  `ReLU^2`, `softmax` / `log_softmax`) alongside the 100% `exp`/`softmax`/`relu`/`sigmoid`-free
  `PureQuantumNonlinearityStrategy` (`nonlinearity_mode="pure_quantum"`).

Why It Was Built & Compliance Isolation Provenance (`EXPERIMENT_PLAN_134.md` / `SPEC.md §3.1`):
- Isolates all standard classical/hybrid AST nonlinearities (`sigmoid`, `exp`, `softplus`, `relu`,
  `softmax`, `log_softmax`) inside this dedicated strategy module so `option2_density_highway.py`,
  `option2_density_readout.py`, and `option2_density_highway_gpt.py` remain 100% free of
  `STATIC_FORBIDDEN_QUANTUM_NONLIN_CALLS` and pass `verify_agent_compliance.py` Gate G4 cleanly.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor
import torch.nn.functional as F

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md & SPEC.md §3.3
# ==============================================================================
OPTION2_HYBRID_CENTER_OFFSET: float = 1.0 / 16.0
OPTION2_HYBRID_NEG_INF: float = -1.0e9
OPTION2_HYBRID_PROB_EPS: float = 1.0e-12
OPTION2_HYBRID_IGNORE_INDEX: int = -100
OPTION2_HYBRID_BETA_INIT: float = 20.0
OPTION2_HYBRID_W_MIX_RAW_INIT: float = 0.50
OPTION2_HYBRID_LAMBDA_RAW_INIT: float = -1.50
OPTION2_HYBRID_BETA_GATE_RAW_INIT: float = -0.50
OPTION2_HYBRID_GAMMA_GATE_RAW_INIT: float = -0.50
OPTION2_HYBRID_ETA_RAW_INIT: float = -1.10
OPTION2_HYBRID_CHANNEL_GATE_RAW_INIT: float = -1.10
OPTION2_HYBRID_TAU_RAW_INIT: float = -2.50

NonlinearityMode = Literal["pure_quantum", "hybrid"]


class HybridNonlinearityStrategy:
    """Hybrid nonlinearity strategy (`sigmoid`, `exp(-softplus)`, `ReLU^2`, `softmax`, `log_softmax`)."""

    mode: NonlinearityMode = "hybrid"
    w_mix_init: float = OPTION2_HYBRID_W_MIX_RAW_INIT
    lambda_init_bias: float = OPTION2_HYBRID_LAMBDA_RAW_INIT
    beta_init_bias: float = OPTION2_HYBRID_BETA_GATE_RAW_INIT
    gamma_init_bias: float = OPTION2_HYBRID_GAMMA_GATE_RAW_INIT
    eta_init_bias: float = OPTION2_HYBRID_ETA_RAW_INIT
    channel_init_bias: float = OPTION2_HYBRID_CHANNEL_GATE_RAW_INIT
    tau_init_bias: float = OPTION2_HYBRID_TAU_RAW_INIT

    def gate_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to `(0, 1)` via `torch.sigmoid`."""
        return torch.sigmoid(u)

    def decay_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to retention decay `lambda_t = exp(-softplus(u))` in `(0, 1)`."""
        return torch.exp(-F.softplus(u))

    def attn_score_weight(self, excess: Tensor) -> Tensor:
        """Weight positive attention threshold excess `s - tau_h` via sparse `ReLU^2`."""
        return F.relu(excess).square()

    def ramp_positive(self, x: Tensor, eps: float = 1.0e-8) -> Tensor:
        """Clamp non-negative projection weights via `F.relu(x) + eps`."""
        return F.relu(x) + float(eps)

    def povm_weights_from_theta(self, theta: Tensor) -> Tensor:
        """Return unit weights in hybrid mode (standard softmax uses scalar `beta_read`)."""
        return torch.ones_like(theta)

    def effective_readout_scale(self, scale_param: Tensor) -> Tensor:
        """Return scalar logit multiplier `beta_read` in hybrid mode."""
        return scale_param.float()

    def chunked_readout_slice_loss(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Compute summed NLL (`fp32`) and valid mask for a `(N_s, V)` chunk slice."""
        del povm_theta
        logits = scale_param.float() * (score_fp32 - OPTION2_HYBRID_CENTER_OFFSET)
        log_probs = F.log_softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION2_HYBRID_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        nll_per_tok = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_sum = torch.where(valid_mask, nll_per_tok, 0.0).sum()
        return nll_sum, valid_mask

    def chunked_readout_slice_grad(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_w: Tensor | None,
        grad_per_token: Tensor,
        need_scale_grad: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Compute analytical `(d_score, d_scale, d_povm_w)` for a `(N_s, V)` chunk slice."""
        del povm_w
        centered = score_fp32 - OPTION2_HYBRID_CENTER_OFFSET
        beta = scale_param.float()
        logits = beta * centered
        probs = F.softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION2_HYBRID_IGNORE_INDEX
        tok_weight = torch.where(valid_mask, grad_per_token, 0.0)
        grad_logits = probs * tok_weight.unsqueeze(-1)

        valid_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_rows.numel() > 0:
            valid_tgt = targets_s.index_select(0, valid_rows)
            grad_logits[valid_rows, valid_tgt] = grad_logits[valid_rows, valid_tgt] - tok_weight.index_select(
                0, valid_rows
            )

        grad_score = grad_logits * beta
        grad_scale = (grad_logits * centered).sum() if need_scale_grad else None
        return grad_score, grad_scale, None

    @torch.no_grad()
    def chunked_readout_slice_eval(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_w: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(nll_sum, top1_hits, valid_count)` on a `(N_s, V)` chunk slice."""
        del povm_w
        logits = scale_param.float() * (score_fp32 - OPTION2_HYBRID_CENTER_OFFSET)
        log_probs = F.log_softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION2_HYBRID_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        nll_tok = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_sum = torch.where(valid_mask, nll_tok, 0.0).sum()
        preds = logits.argmax(dim=-1)
        hits = ((preds == safe_targets) & valid_mask).sum()
        return nll_sum, hits, valid_mask.sum()

    def bucket_probs(
        self,
        score_fp32: Tensor,
        valid_mask: Tensor,
        scale_param: Tensor,
        povm_theta_cand: Tensor | None,
    ) -> Tensor:
        """Compute masked within-bucket probabilities `P(v | c, rho)` via `softmax`."""
        del povm_theta_cand
        logits = scale_param.float() * (score_fp32 - OPTION2_HYBRID_CENTER_OFFSET)
        masked_logits = torch.where(valid_mask, logits, float("-inf"))
        return F.softmax(masked_logits, dim=-1)

    def bucket_nll(
        self,
        score_fp32: Tensor,
        targets_local: Tensor,
        valid_mask: Tensor,
        scale_param: Tensor,
        povm_theta_cand: Tensor | None,
    ) -> Tensor:
        """Compute within-bucket `-log P(y | c(y), rho)` via masked `log_softmax`."""
        del povm_theta_cand
        logits = scale_param.float() * (score_fp32 - OPTION2_HYBRID_CENTER_OFFSET)
        masked_logits = torch.where(valid_mask, logits, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        return -log_probs.gather(dim=-1, index=targets_local.unsqueeze(-1)).squeeze(-1)


def resolve_option2_nonlinearity_strategy(mode: str) -> Any:
    """Resolve `nonlinearity_mode` (`"pure_quantum"` | `"hybrid"`) into a concrete strategy (Rule 3)."""
    if mode == "hybrid":
        return HybridNonlinearityStrategy()
    if mode == "pure_quantum":
        from .option2_density_highway import PureQuantumNonlinearityStrategy

        return PureQuantumNonlinearityStrategy()
    raise ValueError(f"Unknown Option 2 nonlinearity_mode={mode!r}; expected 'pure_quantum' or 'hybrid'.")


__all__ = [
    "HybridNonlinearityStrategy",
    "NonlinearityMode",
    "OPTION2_HYBRID_BETA_INIT",
    "resolve_option2_nonlinearity_strategy",
]
