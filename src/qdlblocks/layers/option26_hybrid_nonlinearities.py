"""Isolated Hybrid-Mode Nonlinearity Strategy for Option 2.6 Asymmetric Multi-Beam Highway.

When to Use This Building Block:
- Use `Option26HybridNonlinearityStrategy` and `resolve_option26_nonlinearity_strategy(mode)` when
  running `Option26HighwayGPT` with `mode="hybrid"` (`sigmoid`, `exp(-softplus(u))`,
  `ReLU^p`, `softmax` / `log_softmax`) alongside the 100% `exp`/`softmax`/`relu`/`sigmoid`/
  `clamp_min`-free `Option26PureQuantumNonlinearityStrategy` (`mode="pure_quantum"`).

Why It Was Built & Compliance Isolation Provenance (Option 2.6 / Rule 3 & Rule 6):
- Isolates all standard classical/hybrid AST nonlinearities (`sigmoid`, `exp`, `softplus`, `relu`,
  `softmax`, `log_softmax`) inside this dedicated strategy module so `option26_highway.py`,
  `option26_readout.py`, `option26_triton_kernels.py`, and `option26_highway_gpt.py` remain
  100% free of `STATIC_FORBIDDEN_QUANTUM_NONLIN_CALLS` and pass `verify_agent_compliance.py` Gate G4.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Option 2.6 Asymmetric Multi-Beam Highway Design Spec
# ==============================================================================
OPTION26_HYBRID_CENTER_OFFSET: float = 1.0 / 512.0
OPTION26_HYBRID_IGNORE_INDEX: int = -100
OPTION26_HYBRID_BETA_INIT: float = 20.0
OPTION26_HYBRID_ATTN_BETA_INIT: float = 8.0
OPTION26_HYBRID_ATTN_CHUNK: int = 256
OPTION26_HYBRID_DEFAULT_RAMP_POWER: int = 2
OPTION26_HYBRID_W_MIX_RAW_INIT: float = 1.265666
OPTION26_HYBRID_LAMBDA_RAW_INIT: float = -1.50
OPTION26_HYBRID_BETA_GATE_RAW_INIT: float = -0.50
OPTION26_HYBRID_GAMMA_GATE_RAW_INIT: float = -0.50
OPTION26_HYBRID_BEAM_GATE_RAW_INIT: float = 0.0
OPTION26_HYBRID_O_GATE_RAW_INIT: float = 0.0
OPTION26_HYBRID_TAU_RAW_INIT: float = -2.140066

NonlinearityMode = Literal["pure_quantum", "hybrid"]
HybridAttnMode = Literal["relu_sq", "boltzmann_softmax"]


def _boltzmann_chunk(
    qr_c: Tensor,
    qi_c: Tensor,
    kr_t: Tensor,
    ki_t: Tensor,
    vr_k: Tensor,
    vi_k: Tensor,
    beta_4d: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute one causal `<BOS>`-masked `fp32` Boltzmann/softmax attention query chunk (`8` args)."""
    inv_dk = 1.0 / float(qr_c.size(-1))
    qr_f, qi_f = qr_c.float(), qi_c.float()
    kr_f, ki_f = kr_t.float(), ki_t.float()
    c_re = torch.matmul(qr_f, kr_f) + torch.matmul(qi_f, ki_f)
    c_im = torch.matmul(qi_f, kr_f) - torch.matmul(qr_f, ki_f)
    s_tilde = c_re * c_re + c_im * c_im - inv_dk
    logits = torch.where(valid, beta_4d * s_tilde, -1.0e9)
    w = F.softmax(logits, dim=-1)
    return torch.matmul(w, vr_k.float()), torch.matmul(w, vi_k.float())


class Option26HybridNonlinearityStrategy:
    """Hybrid nonlinearity strategy (`sigmoid`, `exp(-softplus)`, `ReLU^p` | `boltzmann_softmax`, `log_softmax`)."""

    mode: NonlinearityMode = "hybrid"
    w_mix_init: float = OPTION26_HYBRID_W_MIX_RAW_INIT
    lambda_init_bias: float = OPTION26_HYBRID_LAMBDA_RAW_INIT
    beta_init_bias: float = OPTION26_HYBRID_BETA_GATE_RAW_INIT
    gamma_init_bias: float = OPTION26_HYBRID_GAMMA_GATE_RAW_INIT
    beam_gate_init_bias: float = OPTION26_HYBRID_BEAM_GATE_RAW_INIT
    o_gate_init_bias: float = OPTION26_HYBRID_O_GATE_RAW_INIT
    tau_init_bias: float = OPTION26_HYBRID_TAU_RAW_INIT

    def __init__(
        self,
        hybrid_attn_mode: HybridAttnMode = "relu_sq",
        attn_ramp_power: int = OPTION26_HYBRID_DEFAULT_RAMP_POWER,
    ) -> None:
        if hybrid_attn_mode not in ("relu_sq", "boltzmann_softmax"):
            raise ValueError(f"Unknown hybrid_attn_mode={hybrid_attn_mode!r}")
        if int(attn_ramp_power) not in (2, 3):
            raise ValueError(f"Unsupported attn_ramp_power={attn_ramp_power}")
        self.hybrid_attn_mode: HybridAttnMode = hybrid_attn_mode
        self.attn_ramp_power: int = int(attn_ramp_power)
        self.uses_tau: bool = hybrid_attn_mode == "relu_sq"
        self.uses_attn_beta: bool = hybrid_attn_mode == "boltzmann_softmax"
        self.attn_beta_init_bias: float = (
            math.log(OPTION26_HYBRID_ATTN_BETA_INIT) if hybrid_attn_mode == "boltzmann_softmax" else 0.0
        )

    def gate_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to `(0, 1)` via `torch.sigmoid`."""
        return torch.sigmoid(u)

    def decay_01(self, u: Tensor) -> Tensor:
        """Map unconstrained `u` to retention decay `lambda_t = exp(-softplus(u))` in `(0, 1)`."""
        return torch.exp(-F.softplus(u))

    def attn_score_weight(self, excess: Tensor) -> Tensor:
        """Weight positive attention threshold excess `s - tau_h` via sparse `ReLU^p`."""
        r = F.relu(excess)
        return r * r.square() if self.attn_ramp_power == 3 else r.square()

    def attn_beta_from_raw(self, raw: Tensor) -> Tensor:
        """Compute positive per-head inverse temperature `exp(raw)` in `boltzmann_softmax` mode."""
        return torch.exp(raw.float()) if self.hybrid_attn_mode == "boltzmann_softmax" else torch.ones_like(raw.float())

    def boltzmann_softmax_attn(
        self,
        q_pair: tuple[Tensor, Tensor],
        k_pair: tuple[Tensor, Tensor],
        v_pair: tuple[Tensor, Tensor],
        doc_ids: Tensor | None,
        attn_beta_raw: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Execute chunked causal `<BOS>`-masked `fp32` Boltzmann/softmax attention on `[3, 5]`."""
        q_re, q_im = q_pair
        k_re, k_im = k_pair
        v_re, v_im = v_pair
        _, h_num, seq_t, _ = q_re.shape
        beta_4d = torch.exp(attn_beta_raw.float()).view(1, h_num, 1, 1)
        kr_t, ki_t = k_re.transpose(-1, -2), k_im.transpose(-1, -2)
        q_chunk = max(1, min(seq_t, OPTION26_HYBRID_ATTN_CHUNK))
        t_idx = torch.arange(seq_t, device=q_re.device)
        use_ckpt = bool(torch.is_grad_enabled() and q_re.requires_grad)
        out_r_l, out_i_l = [], []
        for q0 in range(0, seq_t, q_chunk):
            q1 = min(seq_t, q0 + q_chunk)
            qp, kp = t_idx[q0:q1].view(1, 1, -1, 1), t_idx[:q1].view(1, 1, 1, -1)
            valid = kp <= qp
            if doc_ids is not None:
                valid = valid & (doc_ids[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_ids[:, :q1].view(-1, 1, 1, q1))
            if use_ckpt:
                or_c, oi_c = checkpoint(
                    _boltzmann_chunk,
                    q_re[:, :, q0:q1], q_im[:, :, q0:q1], kr_t[:, :, :, :q1], ki_t[:, :, :, :q1],
                    v_re[:, :, :q1], v_im[:, :, :q1], beta_4d, valid, use_reentrant=False,
                )
            else:
                or_c, oi_c = _boltzmann_chunk(
                    q_re[:, :, q0:q1], q_im[:, :, q0:q1], kr_t[:, :, :, :q1], ki_t[:, :, :, :q1],
                    v_re[:, :, :q1], v_im[:, :, :q1], beta_4d, valid,
                )
            out_r_l.append(or_c)
            out_i_l.append(oi_c)
        return (out_r_l[0], out_i_l[0]) if len(out_r_l) == 1 else (torch.cat(out_r_l, dim=2), torch.cat(out_i_l, dim=2))

    @torch.no_grad()
    def eval_attn_weights(
        self,
        s_tilde: Tensor,
        tau_4d: Tensor,
        beta_4d: Tensor,
        valid: Tensor,
        is_self: Tensor,
        eps_self: float,
        eps_norm: float,
    ) -> Tensor:
        """Compute eval-only attention weights (`fp32`) for sparsity telemetry."""
        if self.hybrid_attn_mode == "boltzmann_softmax":
            logits = torch.where(valid, beta_4d * s_tilde, -1.0e9)
            return F.softmax(logits, dim=-1)
        w_unnorm = self.attn_score_weight(beta_4d * (s_tilde - tau_4d))
        u = torch.where(valid, w_unnorm, w_unnorm.new_zeros(())) + float(eps_self) * is_self.to(s_tilde.dtype)
        raw_d = u.sum(dim=-1, keepdim=True)
        return u / torch.where(raw_d > float(eps_norm), raw_d, raw_d.new_full((), float(eps_norm)))

    def mlp_gate_activation(self, g_norm_sq: Tensor, theta: Tensor) -> Tensor:
        """Gate Born intensity excess `|g|^2 - theta` via sparse `ReLU^2`."""
        return F.relu(g_norm_sq - theta).square()

    def ramp_positive(self, x: Tensor, eps: float = 1.0e-8) -> Tensor:
        """Ensure strictly positive weights via `F.relu(x) + eps`."""
        return F.relu(x) + float(eps)

    def povm_weights_and_grad(self, theta: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return unit weights in hybrid mode (standard softmax uses scalar `readout_beta`)."""
        return torch.ones_like(theta), None

    def povm_weights_from_theta(self, theta: Tensor) -> Tensor:
        """Return unit weights in hybrid mode."""
        return torch.ones_like(theta)

    def effective_readout_scale(self, scale_param: Tensor) -> Tensor:
        """Return scalar logit multiplier `readout_beta` in hybrid mode."""
        return scale_param.float()

    def chunked_readout_slice_loss(
        self,
        score_fp32: Tensor,
        targets_s: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor | None,
        center_offset: float = OPTION26_HYBRID_CENTER_OFFSET,
    ) -> tuple[Tensor, Tensor]:
        """Compute summed NLL (`fp32`) and valid mask for a `(N_s, V)` chunk slice."""
        del povm_theta
        logits = scale_param.float() * (score_fp32 - float(center_offset))
        log_probs = F.log_softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION26_HYBRID_IGNORE_INDEX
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
        center_offset: float = OPTION26_HYBRID_CENTER_OFFSET,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Compute analytical `(d_score, d_scale, d_povm_w)` for a `(N_s, V)` chunk slice."""
        del povm_w
        centered = score_fp32 - float(center_offset)
        beta = scale_param.float()
        logits = beta * centered
        probs = F.softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION26_HYBRID_IGNORE_INDEX
        tok_weight = torch.where(valid_mask, grad_per_token, 0.0)
        grad_logits = probs * tok_weight.unsqueeze(-1)

        safe_targets = torch.where(valid_mask, targets_s, 0)
        tgt_sub = torch.zeros_like(grad_logits)
        tgt_sub.scatter_(-1, safe_targets.unsqueeze(-1), tok_weight.unsqueeze(-1))
        grad_logits = grad_logits - tgt_sub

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
        center_offset: float = OPTION26_HYBRID_CENTER_OFFSET,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(nll_sum, top1_hits, valid_count)` on a `(N_s, V)` chunk slice."""
        del povm_w
        logits = scale_param.float() * (score_fp32 - float(center_offset))
        log_probs = F.log_softmax(logits, dim=-1)
        valid_mask = targets_s != OPTION26_HYBRID_IGNORE_INDEX
        safe_targets = torch.where(valid_mask, targets_s, 0)
        nll_tok = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll_sum = torch.where(valid_mask, nll_tok, 0.0).sum()
        preds = logits.argmax(dim=-1)
        hits = ((preds == safe_targets) & valid_mask).sum()
        return nll_sum, hits, valid_mask.sum()


def resolve_option26_nonlinearity_strategy(
    mode: str,
    hybrid_attn_mode: HybridAttnMode = "relu_sq",
    attn_ramp_power: int = OPTION26_HYBRID_DEFAULT_RAMP_POWER,
) -> Any:
    """Resolve `mode` (`"pure_quantum"` | `"hybrid"`) into a concrete strategy (Rule 3)."""
    if mode == "hybrid":
        return Option26HybridNonlinearityStrategy(hybrid_attn_mode=hybrid_attn_mode, attn_ramp_power=attn_ramp_power)
    if mode == "pure_quantum":
        from .option26_highway import Option26PureQuantumNonlinearityStrategy

        return Option26PureQuantumNonlinearityStrategy(attn_ramp_power=attn_ramp_power)
    raise ValueError(f"Unknown Option 2.6 mode={mode!r}; expected 'pure_quantum' or 'hybrid'.")


__all__ = [
    "HybridAttnMode",
    "NonlinearityMode",
    "OPTION26_HYBRID_ATTN_BETA_INIT",
    "OPTION26_HYBRID_ATTN_CHUNK",
    "OPTION26_HYBRID_BETA_INIT",
    "OPTION26_HYBRID_CENTER_OFFSET",
    "OPTION26_HYBRID_DEFAULT_RAMP_POWER",
    "OPTION26_HYBRID_IGNORE_INDEX",
    "Option26HybridNonlinearityStrategy",
    "resolve_option26_nonlinearity_strategy",
]
