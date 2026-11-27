"""Rational Gated Channel MLP & Causal Welch Copy Gate (`Wave 91` / `Batch 3` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `RationalGatedChannelMLP` inside `QubitEnsembleEntangledGPT` blocks (`use_channel_mlp=True`) to
  add token-wise cross-register channel mixing (`2*D -> hidden_dim -> 2*D`) onto MPS site tensors
  while preserving per-site Frobenius norms, native `bfloat16` split `(re, im)` execution, and
  Step-0 `Q4_HEALTHY_ENTANGLED` entanglement.
- Use `WelchCopyGate` inside `QubitEnsembleReadout` (`use_copy_gate=True`) to add causal,
  `<BOS>`-document-isolated same-context token copying driven by unit-norm `read_in` bottleneck
  states `z0` and `OnlineCausalZipfTracker.current_log_priors()` without materializing `(B, T, V)`.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91 Batch 3`):
1. **Zero Forbidden Nonlinearities (`0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`)**:
   - `RationalGatedChannelMLP` replaces `SwiGLU`/`tanh` with algebraic rational gating
     `gate = g^2 / (1 + g^2)` and rational squashing `act = z * rsqrt(1 + z^2)`.
   - `WelchCopyGate` replaces `sigmoid` IDF gating, `sigmoid` copy gating, and `clamp_min` Welch
     rectification with `0.5 * (1 + u * rsqrt(1 + u^2))`, `COPY_GATE_MAX_SCALE * (u^2 / (1 + u^2))`,
     and smooth algebraic ramping `0.5 * (u + sqrt(u^2 + eps^2))`.
2. **100% Zero-Data-Peek & Euclidean Muon Compatibility**:
   - `w_val`, `w_gate`, `w_up` are bias-free 2D matrices (`2*D <-> hidden_dim`) routed explicitly
     to Euclidean `StiefelMuon` (`stiefel_penalty=0.0`, `wd=0.01`, `muon_lr`), with `w_up` small-init
     (`0.15 / sqrt(hidden_dim)`) so Step 0 begins smoothly near identity.
   - `WelchCopyGate` reads only `OnlineCausalZipfTracker.current_log_priors()` (`0` shard reads).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .qubit_conditioning_block import _resolve_compute_dtype, extract_mps_site_summary
from .qubit_h3_upgrades import H3_CAYLEY_ADD_SCALE, modulate_site_tensor_cayley_unitary

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md (Wave 91 Batch 3 / Batch 4 P4 / Batch 8 / H3)
# ==============================================================================
CHANNEL_MLP_UP_INIT_SCALE: float = 0.15
CHANNEL_MLP_SCHUR_SCALE_INIT: float = 0.50
CHANNEL_MLP_ADD_SCALE: float = 0.25
CHANNEL_MLP_V8_UP_INIT_SCALE: float = 1.0
CHANNEL_MLP_V8_SCHUR_SCALE_INIT: float = 1.0
CHANNEL_MLP_V8_ADD_SCALE: float = 0.50
CHANNEL_MLP_NORM_EPS: float = 1.0e-7

ChannelMLPMode = Literal["b7_legacy", "v8_active", "cayley_unitary"]

COPY_WELCH_OVERLAP_FLOOR: float = 0.15
COPY_WELCH_OVERLAP_SPAN: float = 0.85
COPY_BIGRAM_WEIGHT: float = 3.0
COPY_DENOM_EPS: float = 0.15
COPY_GATE_MAX_SCALE: float = 10.0
COPY_GATE_INIT_BIAS: float = 0.0
COPY_GATE_WEIGHT_INIT_STD: float = 0.02
COPY_IDF_SURPRISAL_SLOPE: float = 0.75
COPY_IDF_SURPRISAL_MIDPOINT: float = 6.0
COPY_RAMP_EPS_SQ: float = 1.0e-8
COPY_NORM_EPS: float = 1.0e-7
COPY_DEFAULT_BOS_TOKEN_ID: int = 50256


def _modulate_site_tensor_schur(
    s_re: Tensor,
    s_im: Tensor,
    d_re: Tensor,
    d_im: Tensor,
    schur_scale: Tensor,
    eps: float,
    add_scale_factor: float = CHANNEL_MLP_ADD_SCALE,
) -> tuple[Tensor, Tensor]:
    """Apply Frobenius-norm-preserving rational Schur + bounded residual update to `(..., chi_l, d_sub, chi_r)` (`<= 8` args)."""
    out_dt = _resolve_compute_dtype(s_re)
    acc_dt = torch.float64 if s_re.dtype == torch.float64 else torch.float32
    sr = s_re.to(dtype=acc_dt)
    si = s_im.to(dtype=acc_dt)
    dr = d_re.to(dtype=acc_dt)
    di = d_im.to(dtype=acc_dt)

    chi_l, chi_r = int(sr.size(-3)), int(sr.size(-1))
    inv_sqrt_r = 1.0 / math.sqrt(float(max(1, chi_l * chi_r)))
    sc = schur_scale.to(dtype=acc_dt)

    norm_in = torch.sqrt((sr * sr + si * si).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    r_re = dr * torch.rsqrt(1.0 + dr * dr)
    r_im = di * torch.rsqrt(1.0 + di * di)
    r_ball = torch.rsqrt(1.0 + (r_re * r_re + r_im * r_im).sum(dim=-1, keepdim=True))
    gr = (1.0 + sc * r_re).unsqueeze(-2).unsqueeze(-1)
    gi = (sc * r_im).unsqueeze(-2).unsqueeze(-1)
    add_scale = float(add_scale_factor) * norm_in * inv_sqrt_r
    add_r = add_scale * (r_re * r_ball).unsqueeze(-2).unsqueeze(-1)
    add_i = add_scale * (r_im * r_ball).unsqueeze(-2).unsqueeze(-1)

    new_r = (sr * gr - si * gi) + add_r
    new_i = (sr * gi + si * gr) + add_i
    norm_out = torch.sqrt((new_r * new_r + new_i * new_i).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale = norm_in / norm_out
    return (new_r * scale).to(dtype=out_dt), (new_i * scale).to(dtype=out_dt)


class RationalGatedChannelMLP(nn.Module):
    """Algebraic rational-gated cross-register channel MLP (`2*D -> hidden_dim -> 2*D`) on MPS sites."""

    def __init__(
        self,
        complex_dim: int,
        hidden_dim: int | None = None,
        eps: float = CHANNEL_MLP_NORM_EPS,
        mode: ChannelMLPMode = "b7_legacy",
        add_scale: float | None = None,
        schur_max: float | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("b7_legacy", "v8_active", "cayley_unitary"):
            raise ValueError(f"Unknown channel_mlp_mode: {mode!r}")
        self.complex_dim = int(complex_dim)
        self.hidden_dim = int(hidden_dim) if (hidden_dim is not None and int(hidden_dim) > 0) else self.complex_dim
        self.in_dim = 2 * self.complex_dim
        self.eps = float(eps)
        self.mode: ChannelMLPMode = mode
        self.schur_max: float | None = None if schur_max is None else float(schur_max)
        if self.schur_max is not None and self.schur_max <= 0.0:
            raise ValueError(f"RationalGatedChannelMLP schur_max must be > 0 when set, got {self.schur_max}")

        self.w_val = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.w_gate = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.w_up = nn.Linear(self.hidden_dim, self.in_dim, bias=False)

        is_v8 = self.mode in ("v8_active", "cayley_unitary")
        up_init_scale = CHANNEL_MLP_V8_UP_INIT_SCALE if is_v8 else CHANNEL_MLP_UP_INIT_SCALE
        schur_init = CHANNEL_MLP_V8_SCHUR_SCALE_INIT if is_v8 else CHANNEL_MLP_SCHUR_SCALE_INIT
        if add_scale is not None:
            self.add_scale = float(add_scale)
        elif self.mode == "cayley_unitary":
            self.add_scale = H3_CAYLEY_ADD_SCALE
        elif self.mode == "v8_active":
            self.add_scale = CHANNEL_MLP_V8_ADD_SCALE
        else:
            self.add_scale = CHANNEL_MLP_ADD_SCALE

        in_std = 1.0 / math.sqrt(float(max(1, self.in_dim)))
        up_std = up_init_scale / math.sqrt(float(max(1, self.hidden_dim)))
        nn.init.normal_(self.w_val.weight, mean=0.0, std=in_std)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=in_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=up_std)

        self.schur_scale = nn.Parameter(torch.tensor(schur_init, dtype=torch.float32))

    def effective_schur_scale(self) -> Tensor:
        """Return raw `schur_scale` when `schur_max is None`, else algebraically capped in `(-schur_max, schur_max)`."""
        schur_max = getattr(self, "schur_max", None)
        if schur_max is None:
            return self.schur_scale
        sc = self.schur_scale.float()
        smax = float(schur_max)
        return smax * sc * torch.rsqrt(smax * smax + sc * sc)

    def compute_delta(self, x_re: Tensor, x_im: Tensor) -> tuple[Tensor, Tensor]:
        """Compute `(d_re, d_im)` of shape `(B, T, complex_dim)` without `exp`/`tanh`/`sigmoid`/`relu`."""
        out_dt = _resolve_compute_dtype(x_re)
        x_cat = torch.cat([x_re, x_im], dim=-1)
        w_dt = x_cat.dtype if torch.is_autocast_enabled() else self.w_val.weight.dtype
        x_w = x_cat.to(dtype=w_dt)

        z = F.linear(x_w, self.w_val.weight).float()
        g = F.linear(x_w, self.w_gate.weight).float()
        act = z * torch.rsqrt(1.0 + z * z)
        if self.mode in ("v8_active", "cayley_unitary"):
            gate = 0.5 + 0.5 * g * torch.rsqrt(1.0 + g * g)
        else:
            g_sq = g * g
            gate = g_sq / (1.0 + g_sq)
        hid = (act * gate).to(dtype=w_dt if torch.is_autocast_enabled() else self.w_up.weight.dtype)
        delta = F.linear(hid, self.w_up.weight).to(dtype=out_dt)
        return delta.chunk(2, dim=-1)

    def forward(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        probe_re: Tensor | None = None,
        probe_im: Tensor | None = None,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Modulate MPS site list `(sites_re, sites_im)` preserving per-site Frobenius norms (`<= 8` args)."""
        num_m = len(sites_re)
        bsz, seq_t, _, d_sub, _ = sites_re[0].shape
        x_re, x_im = extract_mps_site_summary(sites_re, sites_im, probe_re, probe_im, eps=self.eps)
        d_re_flat, d_im_flat = self.compute_delta(x_re, x_im)
        d_re = d_re_flat.view(bsz, seq_t, num_m, d_sub)
        d_im = d_im_flat.view(bsz, seq_t, num_m, d_sub)
        mod_fn = modulate_site_tensor_cayley_unitary if self.mode == "cayley_unitary" else _modulate_site_tensor_schur
        eff_sc = self.effective_schur_scale()

        if all(s.shape == sites_re[0].shape for s in sites_re):
            mr, mi = mod_fn(
                torch.stack(sites_re, dim=2),
                torch.stack(sites_im, dim=2),
                d_re,
                d_im,
                eff_sc,
                self.eps,
                self.add_scale,
            )
            return [mr[:, :, m] for m in range(num_m)], [mi[:, :, m] for m in range(num_m)]

        if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
            r0, i0 = mod_fn(
                sites_re[0], sites_im[0], d_re[:, :, 0], d_im[:, :, 0], eff_sc, self.eps, self.add_scale
            )
            rm, im = mod_fn(
                torch.stack(sites_re[1:-1], dim=2),
                torch.stack(sites_im[1:-1], dim=2),
                d_re[:, :, 1:-1],
                d_im[:, :, 1:-1],
                eff_sc,
                self.eps,
                self.add_scale,
            )
            rl, il = mod_fn(
                sites_re[-1], sites_im[-1], d_re[:, :, -1], d_im[:, :, -1], eff_sc, self.eps, self.add_scale
            )
            return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [
                im[:, :, k] for k in range(num_m - 2)
            ] + [il]

        out_re: list[Tensor] = []
        out_im: list[Tensor] = []
        for m in range(num_m):
            rm, im = mod_fn(
                sites_re[m], sites_im[m], d_re[:, :, m], d_im[:, :, m], eff_sc, self.eps, self.add_scale
            )
            out_re.append(rm)
            out_im.append(im)
        return out_re, out_im


class WelchCopyGate(nn.Module):
    """Zero-data-peek causal same-document Welch Copy Gate (`0` `exp`/`sigmoid`/`clamp_min`)."""

    def __init__(
        self,
        d_read: int,
        valid_vocab_size: int,
        bos_token_id: int = COPY_DEFAULT_BOS_TOKEN_ID,
        init_bias: float = COPY_GATE_INIT_BIAS,
    ) -> None:
        super().__init__()
        self.d_read = int(d_read)
        self.valid_vocab_size = int(valid_vocab_size)
        self.bos_token_id = int(bos_token_id)

        self.copy_gate_proj = nn.Linear(self.d_read, 1, bias=True)
        nn.init.normal_(
            self.copy_gate_proj.weight,
            mean=0.0,
            std=COPY_GATE_WEIGHT_INIT_STD / math.sqrt(float(max(1, self.d_read))),
        )
        nn.init.constant_(self.copy_gate_proj.bias, float(init_bias))

    def forward(
        self,
        h_read: Tensor,
        idx: Tensor,
        z0_pair: tuple[Tensor, Tensor],
        log_p_zipf: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return sparse per-token `(copy_token_ids, copy_weights)` of shape `(B * T, T)` (`<= 8` args)."""
        b_sz, t_seq = idx.shape
        n_tok = b_sz * t_seq
        v_cap = min(self.valid_vocab_size, int(log_p_zipf.size(0)))
        safe_ids = idx.clamp(0, max(0, v_cap - 1))
        copy_ids = safe_ids.unsqueeze(1).expand(b_sz, t_seq, t_seq).reshape(n_tok, t_seq)

        if t_seq <= 1:
            return copy_ids, h_read.new_zeros((n_tok, t_seq), dtype=torch.float32)

        z0_re, z0_im = z0_pair
        work_dt = _resolve_compute_dtype(z0_re)
        zr_f, zi_f = z0_re.float(), z0_im.float()
        inv_n = torch.rsqrt(zr_f.square().sum(dim=-1, keepdim=True) + zi_f.square().sum(dim=-1, keepdim=True) + COPY_NORM_EPS)
        zur = (zr_f * inv_n).to(dtype=work_dt)
        zui = (zi_f * inv_n).to(dtype=work_dt)

        prev_r = torch.cat([torch.zeros_like(zur[:, :1, :]), zur[:, :-1, :]], dim=1)
        prev_i = torch.cat([torch.zeros_like(zui[:, :1, :]), zui[:, :-1, :]], dim=1)
        ip_re = torch.matmul(zur, prev_r.transpose(1, 2)) + torch.matmul(zui, prev_i.transpose(1, 2))
        ip_im = torch.matmul(zui, prev_r.transpose(1, 2)) - torch.matmul(zur, prev_i.transpose(1, 2))
        ov_sq = ip_re.float().square() + ip_im.float().square()

        u_ov = (ov_sq - COPY_WELCH_OVERLAP_FLOOR) / COPY_WELCH_OVERLAP_SPAN
        u_pos = 0.5 * (u_ov + torch.sqrt(u_ov * u_ov + COPY_RAMP_EPS_SQ))
        m1 = torch.minimum(u_pos, u_pos.new_ones(())).square()
        m2 = m1 * F.pad(m1[:, :-1, :-1], (1, 0, 1, 0))

        t_idx = torch.arange(t_seq, device=idx.device).unsqueeze(1)
        s_idx = torch.arange(t_seq, device=idx.device).unsqueeze(0)
        doc_id = (idx == self.bos_token_id).to(torch.long).cumsum(dim=1)
        prev_doc_id = F.pad(doc_id[:, :-1], (1, 0), value=-1)
        same_doc = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)) & (doc_id.unsqueeze(2) == prev_doc_id.unsqueeze(1))
        in_valid_vocab = (idx >= 0) & (idx < self.valid_vocab_size)
        valid = (
            (s_idx < t_idx).unsqueeze(0)
            & (s_idx >= 1).unsqueeze(0)
            & same_doc
            & (idx != self.bos_token_id).unsqueeze(1)
            & in_valid_vocab.unsqueeze(1)
        )

        surprisal = -log_p_zipf.to(device=idx.device, dtype=torch.float32)[safe_ids]
        s_arg = 0.5 * COPY_IDF_SURPRISAL_SLOPE * (surprisal - COPY_IDF_SURPRISAL_MIDPOINT)
        idf_gate = (0.5 * (1.0 + s_arg * torch.rsqrt(1.0 + s_arg * s_arg))).unsqueeze(-1)

        raw_scores = (idf_gate * m1 + COPY_BIGRAM_WEIGHT * m2) * valid.float()
        w_copy = raw_scores / (raw_scores.sum(dim=-1, keepdim=True) + COPY_DENOM_EPS)

        h_bt = h_read.reshape(b_sz, t_seq, self.d_read)
        p_dt = h_bt.dtype if torch.is_autocast_enabled() else self.copy_gate_proj.weight.dtype
        u_gate = F.linear(h_bt.to(dtype=p_dt), self.copy_gate_proj.weight, self.copy_gate_proj.bias).float()
        sig_u = 0.5 * (1.0 + u_gate * torch.rsqrt(1.0 + u_gate * u_gate))
        copy_gate = COPY_GATE_MAX_SCALE * (sig_u * sig_u)
        copy_weights = (copy_gate * w_copy).reshape(n_tok, t_seq)
        return copy_ids, copy_weights


__all__ = [
    "RationalGatedChannelMLP",
    "WelchCopyGate",
]
