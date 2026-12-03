r"""Unbounded Algebraic Sharpness ($\mathcal{A}_+$) + `St(2048, 512)` Factored Vacuum-Homodyne Readout (`Wave 102` / `M2`).

When to Use This Building Block:
- Use `Wave102UnboundedFactoredReadout` with `FactoredReadoutConfig` as the drop-in `0`-`exp` /
  `0`-`softmax` / `0`-`softplus` / `0`-`clamp_min` pure-quantum vocabulary readout for Wave 102
  models on TorchTPU (`v5e-1`) and CUDA (`RTX 5060 Ti`):
  1. **Unbounded Algebraic Sharpness (`P1`)**: Replaces Wave 98/101's bounded `[beta_0 - 0.875*beta_0,
     beta_0 + beta_span]` saturation with the rationalized unbounded hyperbolic map
     $\mathcal{A}_+(b_{\text{raw}}) = \beta_{\text{floor}} + (\beta_0 - \beta_{\text{floor}})(s b_{\text{raw}} + \sqrt{(s b_{\text{raw}})^2 + 1})$,
     preserving exact Step-0 Parseval identity $\mathcal{A}_+(0) = \beta_0 = 0.50\sqrt{d_{\text{model\_ri}}}$
     and non-vanishing asymptotic gradient $2 s (\beta_0 - \beta_{\text{floor}})$ while remaining
     numerically stable down to $b_{\text{raw}} = -10^4$ and up to $+10^4$ in `bfloat16`.
  2. **Factored Stiefel Homodyne Subspace (`P2`)**: Contracts unit-sphere hidden states `xc_norm`
     against `u_out` (`St(d_model_ri, proj_dim)`) WITHOUT re-normalizing `z_sub = xc_norm @ u_out`,
     preserving Parseval variance `1 / d_model_ri` identically for any `proj_dim > 0` or `0` while
     cutting readout parameters by `~73%` (`26.86M` vs `103.08M` at `V_pad=50,304`) and hosting
     `w_eff = normalized_vocab_weights()` once per forward call outside the token chunk loop.
  3. **Cross-Hardware FP8 & Symmetric INT8 STE (`P8`)**: Optional symmetric per-row INT8 STE on
     `w_sub` applied strictly BEFORE unit-L2 row normalization (`abs(||w_eff[v]||_2 - 1) < 1e-3`,
     zero-row safe, padding mask invariant), plus CUDA-gated `float8_e4m3fn` `torch._scaled_mm`
     with automatic `bfloat16`/`float32` `F.linear` fallback on CPU/TPU/non-16 tail chunks.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / `M2` / Rule 6):
- Eliminates Wave 101's `beta_eff` saturation ceiling (`150.6` vs `beta_0 = 22.63`), removes `73%`
  of readout memory/optimizer state for `v5e-1` uncheckpointed HBM recovery (`<= 14.5 GB`), and
  executes pure-PyTorch XLA-compilable chunked `F.linear` CE (`0` `.item()`, `0` `.cpu()`,
  `0` `.bincount()`, `0` in-place GEMM mutations, `0` `complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md Section 3
# ==============================================================================
WAVE102_VALID_VOCAB_SIZE: int = 50_257
WAVE102_POW2_VOCAB_PAD: int = 65_536
WAVE102_ALT_VOCAB_PAD: int = 50_304
WAVE102_FACTORED_SUBSPACE_DIM: int = 512
WAVE102_DEFAULT_CHUNK_TOKENS: int = 1024
WAVE102_PARSEVAL_C_STAR: float = 0.50
WAVE102_BETA_FLOOR_FRAC: float = 0.125
WAVE102_BETA_SLOPE_SCALE: float = 0.50
WAVE102_VACUUM_DIM: int = 4
WAVE102_LO_DETUNE_MAX: float = 12.0
WAVE102_HOMODYNE_RAMP_EPS: float = 1.0e-3
WAVE102_HOMODYNE_FLOOR: float = 1.0e-12
WAVE102_HOMODYNE_UP_SWITCH: float = 1000.0
WAVE102_SAFE_DIV_FLOOR: float = 1.0e-37
WAVE102_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE102_VAC_PROJ_INIT_STD: float = 0.02
WAVE102_NORM_EPS: float = 1.0e-6
WAVE102_SINGLE_FOCK_SCALE: float = 0.125
WAVE102_ZIPF_ALPHA: float = 1.02
WAVE102_ZIPF_ASCII_RANK: float = 16.0
WAVE102_ZIPF_HIGH_BYTE_RANK: float = 4096.0
WAVE102_ZIPF_EOT_RANK: float = 512.0
WAVE102_ZIPF_BPE_OFFSET: float = 224.0
WAVE102_ZIPF_MIN_RANK: float = 32.0
WAVE102_INT8_QMAX: float = 127.0
WAVE102_INT8_SCALE_FLOOR: float = 1.0e-12
WAVE102_FP8_MAX_VAL: float = 448.0
WAVE102_FP8_SCALE_FLOOR: float = 1.0e-12
WAVE102_FP8_ALIGN: int = 16
WAVE102_POLAR_INIT_STEPS: int = 16
WAVE102_POLAR_FROB_MARGIN: float = 1.01
WAVE102_NS_ALPHA: float = 1.5
WAVE102_NS_BETA: float = 0.5
WAVE102_COMPLIANCE_PROBE_D_RI: int = 128
WAVE102_COMPLIANCE_PROBE_PROJ: int = 32
WAVE102_COMPLIANCE_PROBE_VOCAB: int = 240
WAVE102_COMPLIANCE_PROBE_PAD: int = 256


@dataclass(frozen=True)
class FactoredReadoutConfig:
    """Configuration for `Wave102UnboundedFactoredReadout` (`PROJECT.md`, `<= 9` fields)."""

    d_model_ri: int = 2048
    proj_dim: int = WAVE102_FACTORED_SUBSPACE_DIM
    vocab_size: int = WAVE102_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE102_POW2_VOCAB_PAD
    chunk_tokens: int = WAVE102_DEFAULT_CHUNK_TOKENS
    beta_floor_ratio: float = WAVE102_BETA_FLOOR_FRAC
    beta_slope: float = WAVE102_BETA_SLOPE_SCALE
    enable_cuda_fp8: bool = False
    enable_int8_ste: bool = False

    def __post_init__(self) -> None:
        if int(self.d_model_ri) <= 0:
            raise ValueError(f"d_model_ri must be > 0, got {self.d_model_ri}.")
        if int(self.proj_dim) < 0 or int(self.proj_dim) > int(self.d_model_ri):
            raise ValueError(f"proj_dim must be in [0, d_model_ri={self.d_model_ri}], got {self.proj_dim}.")
        if int(self.vocab_size) <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}.")
        if int(self.vocab_pad) < int(self.vocab_size):
            raise ValueError(f"vocab_pad ({self.vocab_pad}) must be >= vocab_size ({self.vocab_size}).")
        if int(self.chunk_tokens) <= 0:
            raise ValueError(f"chunk_tokens must be > 0, got {self.chunk_tokens}.")
        if not (0.0 < float(self.beta_floor_ratio) < 1.0):
            raise ValueError(f"beta_floor_ratio must be in (0, 1), got {self.beta_floor_ratio}.")
        if float(self.beta_slope) <= 0.0:
            raise ValueError(f"beta_slope must be > 0, got {self.beta_slope}.")


def _is_bf16_autocast_active(device: torch.device) -> bool:
    """Safely detect `bfloat16` autocast across `tpu`, `cuda`, and `cpu` (`0` `.is_cuda` traps)."""
    try:
        dev_type = device.type
        if not torch.is_autocast_enabled(dev_type):
            return False
        return torch.get_autocast_dtype(dev_type) == torch.bfloat16
    except RuntimeError:
        return False


def _resolve_work_dtype(ref_tensor: Tensor, device: torch.device) -> torch.dtype:
    """Resolve working tensor-core dtype (`float64`, `bfloat16`, or `float32`)."""
    if ref_tensor.dtype == torch.float64:
        return torch.float64
    if ref_tensor.dtype == torch.bfloat16 or _is_bf16_autocast_active(device):
        return torch.bfloat16
    return ref_tensor.dtype


def _init_orthonormal_subspace(rows: int, cols: int) -> Tensor:
    """Initialize `(rows, cols)` semi-orthogonal matrix `U^T U = I_cols` via Newton-Schulz (`0` `qr`/`svd`)."""
    g = torch.randn((rows, cols), dtype=torch.float32)
    frob = torch.sqrt(g.square().sum()) * WAVE102_POLAR_FROB_MARGIN + WAVE102_NORM_EPS
    x = (g / frob).t().contiguous()
    for _ in range(WAVE102_POLAR_INIT_STEPS):
        gram = x @ x.t()
        x = WAVE102_NS_ALPHA * x - WAVE102_NS_BETA * (gram @ x)
    return x.t().contiguous()


def _build_algebraic_zipf_povm_theta(vocab_pad: int, valid_vocab: int) -> Tensor:
    """Construct zero-data BPE-rank Zipf POVM `theta` init with `0` `exp`/`log_softmax`/`clamp_min`/`bincount`."""
    v_idx = torch.arange(valid_vocab, dtype=torch.float32)
    ranks = torch.empty((valid_vocab,), dtype=torch.float32)
    ascii_end = min(95, valid_vocab)
    byte_end = min(256, valid_vocab)
    ranks[:ascii_end] = WAVE102_ZIPF_ASCII_RANK
    if byte_end > ascii_end:
        ranks[ascii_end:byte_end] = WAVE102_ZIPF_HIGH_BYTE_RANK
    if valid_vocab > 256:
        bpe_end = valid_vocab - 1 if valid_vocab >= WAVE102_VALID_VOCAB_SIZE else valid_vocab
        min_rank_t = ranks.new_full((), WAVE102_ZIPF_MIN_RANK)
        ranks[256:bpe_end] = torch.maximum(v_idx[256:bpe_end] - WAVE102_ZIPF_BPE_OFFSET, min_rank_t)
        if valid_vocab >= WAVE102_VALID_VOCAB_SIZE:
            ranks[valid_vocab - 1] = WAVE102_ZIPF_EOT_RANK

    p_zipf = torch.pow(ranks, -WAVE102_ZIPF_ALPHA)
    p_rel = p_zipf / torch.maximum(p_zipf.mean(), p_zipf.new_full((), WAVE102_INT8_SCALE_FLOOR))
    s_rel = torch.sqrt(torch.maximum(p_rel, p_rel.new_full((), WAVE102_NORM_EPS)))
    full_theta = torch.zeros((vocab_pad,), dtype=torch.float32)
    full_theta[:valid_vocab] = s_rel - (1.0 / s_rel)
    return full_theta


def _algebraic_positive_weights(theta: Tensor, floor: float) -> Tensor:
    """Strictly positive `0`-`exp` algebraic map `((theta + sqrt(theta^2 + 1)) / 2)^2 + floor`."""
    hp = 0.5 * (theta + torch.sqrt(theta.square() + 1.0))
    return hp.square() + float(floor)


def _symmetric_row_int8_ste(w_f: Tensor) -> Tensor:
    """Apply symmetric per-row INT8 straight-through quantization prior to unit-L2 row normalization."""
    s_row = torch.maximum(
        w_f.abs().amax(dim=-1, keepdim=True) / WAVE102_INT8_QMAX,
        w_f.new_full((), WAVE102_INT8_SCALE_FLOOR),
    )
    q_int = torch.round(w_f / s_row)
    return (q_int * s_row).detach() + (w_f - w_f.detach())


class _CudaFp8LinearFn(torch.autograd.Function):
    """Rule-9 CUDA-gated `float8_e4m3fn` `torch._scaled_mm` projection (`2` saved tensors, `0` chunk loops)."""

    @staticmethod
    def forward(ctx: Any, xc: Tensor, w_eff: Tensor) -> Tensor:  # type: ignore[override]
        with torch.no_grad():
            ctx.save_for_backward(xc, w_eff)
            floor_t = xc.new_full((), WAVE102_FP8_SCALE_FLOOR, dtype=torch.float32)
            sc_x = torch.maximum(xc.abs().amax().float() / WAVE102_FP8_MAX_VAL, floor_t)
            sc_w = torch.maximum(w_eff.abs().amax().float() / WAVE102_FP8_MAX_VAL, floor_t)
            x_q = (xc / sc_x).to(torch.float8_e4m3fn).contiguous()
            w_q = (w_eff / sc_w).to(torch.float8_e4m3fn).contiguous()
            return torch._scaled_mm(x_q, w_q.t(), scale_a=sc_x, scale_b=sc_w, out_dtype=xc.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:  # type: ignore[override]
        xc, w_eff = ctx.saved_tensors
        go = grad_out if grad_out.dtype == xc.dtype else grad_out.to(xc.dtype)
        dx = torch.matmul(go, w_eff) if ctx.needs_input_grad[0] else None
        dw = torch.matmul(go.t(), xc) if ctx.needs_input_grad[1] else None
        return dx, dw


def homodyne_rescaled_intens_and_nll(
    up: Tensor,
    w_pos: Tensor,
    yc_safe: Tensor,
    born_floor: float,
    col_valid: Tensor | None = None,
    fock_pi: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute overflow-safe `(intens_scaled, nll)` via log-space `u_max_1d` rescaling (`0` `clamp_min`/`exp`)."""
    up_masked = torch.where(col_valid, up, up.new_ones(())) if col_valid is not None else up
    up_max = torch.amax(up_masked, dim=-1, keepdim=True)
    safe_max = torch.where(up_max > WAVE102_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(())).detach()
    inv_u = (1.0 / safe_max).detach()

    u_s = up_masked * inv_u
    u2_s = u_s.square()
    u4_s = u2_s.square()
    u8_s = u4_s.square()
    if fock_pi is None:
        phi_s = u8_s
    else:
        inv2 = inv_u.square()
        inv4 = inv2.square()
        phi_s = (
            fock_pi[..., 0:1] * ((inv4 * inv2) * u2_s)
            + fock_pi[..., 1:2] * (inv4 * u4_s)
            + fock_pi[..., 2:3] * u8_s
        )
    inv_u8 = inv_u.square().square().square()
    intens_s = w_pos * phi_s + float(born_floor) * inv_u8
    if col_valid is not None:
        intens_s = torch.where(col_valid, intens_s, intens_s.new_zeros(()))

    z_s = torch.maximum(intens_s.sum(dim=-1, keepdim=True), up.new_full((), WAVE102_SAFE_DIV_FLOOR))
    log_z = torch.log(z_s) + 8.0 * torch.log(safe_max)

    up_y = up.gather(up.dim() - 1, yc_safe.unsqueeze(-1))
    wp_y = w_pos[yc_safe].unsqueeze(-1)
    sw_t = up_y.new_full((), WAVE102_HOMODYNE_UP_SWITCH)
    fl_t = up_y.new_full((), WAVE102_SAFE_DIV_FLOOR)
    is_lo = up_y <= sw_t
    up_y_lo = torch.where(is_lo, up_y, sw_t)
    up_y_hi = torch.where(is_lo, sw_t, up_y)
    if fock_pi is None:
        log_iy_lo = torch.log(wp_y * up_y_lo.square().square().square() + float(born_floor))
        log_iy_hi = torch.log(torch.maximum(wp_y, fl_t)) + 8.0 * torch.log(up_y_hi)
    else:
        u2_l = up_y_lo.square()
        u4_l = u2_l.square()
        phi_y_lo = fock_pi[..., 0:1] * u2_l + fock_pi[..., 1:2] * u4_l + fock_pi[..., 2:3] * u4_l.square()
        log_iy_lo = torch.log(wp_y * phi_y_lo + float(born_floor))
        iy_inv = 1.0 / up_y_hi
        iy_i2 = iy_inv.square()
        iy_i4 = iy_i2.square()
        phi_y_hi = fock_pi[..., 0:1] * (iy_i4 * iy_i2) + fock_pi[..., 1:2] * iy_i4 + fock_pi[..., 2:3]
        log_iy_hi = torch.log(torch.maximum(wp_y * phi_y_hi + float(born_floor) * iy_i4.square(), fl_t)) + 8.0 * torch.log(up_y_hi)

    log_i_y = torch.where(is_lo, log_iy_lo, log_iy_hi)
    return intens_s, (log_z - log_i_y).squeeze(-1)


def _factored_homodyne_chunk_loss(
    zc: Tensor,
    w_eff: Tensor,
    w_pos: Tensor,
    ctrl_c: tuple[Tensor, Tensor],
    yc: Tensor,
    inv_denom: Tensor,
    col_valid: Tensor,
    meta: tuple[int, float, float, bool],
) -> Tensor:
    """Compute pure-PyTorch XLA-compilable single-Fock `p=4` chunk CE loss (`<= 8` args, `0` forbidden ops)."""
    valid_vocab, ramp_eps, born_floor, enable_cuda_fp8 = meta
    s_f, d_f = ctrl_c
    acc_dt = torch.float64 if zc.dtype == torch.float64 else torch.float32
    c_len, d_eff = zc.shape
    v_pad = w_eff.size(0)
    can_fp8 = bool(
        enable_cuda_fp8
        and zc.device.type == "cuda"
        and zc.dtype == torch.bfloat16
        and (c_len % WAVE102_FP8_ALIGN == 0)
        and (d_eff % WAVE102_FP8_ALIGN == 0)
        and (v_pad % WAVE102_FP8_ALIGN == 0)
        and torch._C._len_torch_dispatch_stack() == 0
    )
    if can_fp8:
        r_val = _CudaFp8LinearFn.apply(zc, w_eff).to(acc_dt)
    else:
        r_val = F.linear(zc, w_eff).to(acc_dt)

    z_val = s_f.to(acc_dt).unsqueeze(1) * r_val - d_f.to(acc_dt).unsqueeze(1)
    u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * z_val
    rad = torch.sqrt(u.square() + float(ramp_eps))
    up = 0.5 * (u + rad)

    valid_row = (yc >= 0) & (yc < int(valid_vocab))
    eff_scale = valid_row.to(acc_dt) * inv_denom.to(acc_dt)
    yc_safe = torch.where(valid_row, yc, yc.new_zeros(()))
    wp = torch.where(col_valid, w_pos.to(acc_dt), w_pos.new_zeros((), dtype=acc_dt))
    _, nll = homodyne_rescaled_intens_and_nll(up, wp, yc_safe, float(born_floor), col_valid=col_valid)
    return (nll * eff_scale).sum()


class Wave102UnboundedFactoredReadout(nn.Module):
    r"""Unbounded $\mathcal{A}_+$ + `St(2048, 512)` Factored Vacuum-Homodyne Readout (`Wave 102` / `M2`)."""

    def __init__(self, cfg: FactoredReadoutConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model_ri = int(cfg.d_model_ri)
        self.proj_dim = int(cfg.proj_dim)
        self.d_eff = self.proj_dim if self.proj_dim > 0 else self.d_model_ri
        self.vocab_size = int(cfg.vocab_size)
        self.vocab_pad = int(cfg.vocab_pad)
        self.chunk_tokens = int(cfg.chunk_tokens)
        self.beta_0 = WAVE102_PARSEVAL_C_STAR * math.sqrt(float(self.d_model_ri))
        self.beta_floor = float(cfg.beta_floor_ratio) * self.beta_0
        self.beta_slope = float(cfg.beta_slope)
        self.ramp_eps = WAVE102_HOMODYNE_RAMP_EPS
        self.born_floor = WAVE102_HOMODYNE_FLOOR

        if self.proj_dim > 0:
            self.u_out: nn.Parameter | None = nn.Parameter(_init_orthonormal_subspace(self.d_model_ri, self.proj_dim))
        else:
            self.register_parameter("u_out", None)

        w_init = torch.randn((self.vocab_pad, self.d_eff), dtype=torch.float32)
        w_init = w_init * torch.rsqrt(w_init.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)
        w_init[self.vocab_size :] = 0.0
        self.w_sub = nn.Parameter(w_init)

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.povm_theta = nn.Parameter(_build_algebraic_zipf_povm_theta(self.vocab_pad, self.vocab_size))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_model_ri, WAVE102_VACUUM_DIM, bias=False)
        self.lo_proj = nn.Linear(self.d_model_ri, 1, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.vac_proj.weight, mean=0.0, std=WAVE102_VAC_PROJ_INIT_STD)
            self.lo_proj.weight.zero_()

        v_mask = (torch.arange(self.vocab_pad, dtype=torch.long) < self.vocab_size).to(torch.float32)
        c_mask = torch.arange(self.vocab_pad, dtype=torch.long) < self.vocab_size
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)
        self.register_buffer("col_valid_mask", c_mask, persistent=False)

    def compute_beta_eff(self) -> Tensor:
        r"""Compute unbounded rationalized sharpness $\mathcal{A}_+(b_{\text{raw}})$ (`0` `exp`/`softplus`)."""
        acc_dt = torch.float64 if self.b_raw.dtype == torch.float64 else torch.float32
        z = self.beta_slope * self.b_raw.to(acc_dt)
        rad = torch.sqrt(z * z + 1.0)
        # Keep `rad + z` on `z >= 0` so `b_raw == 0` retains unit subgradient, while `rad + |z|`
        # keeps the unused negative-branch denominator `>= 1.0` so `torch.where` never seeds `0 * inf`.
        denom = rad + torch.abs(z)
        pos_factor = torch.where(z >= 0.0, rad + z, 1.0 / denom)
        return self.beta_floor + (self.beta_0 - self.beta_floor) * pos_factor

    def normalized_vocab_weights(self, work_dt: torch.dtype | None = None) -> Tensor:
        """Return hoisted unit-L2 vocabulary weights `(vocab_pad, d_eff)` with optional INT8 STE before norm."""
        acc_dt = torch.float64 if self.w_sub.dtype == torch.float64 else torch.float32
        w_f = self.w_sub.to(acc_dt)
        if self.cfg.enable_int8_ste:
            w_f = _symmetric_row_int8_ste(w_f)
        w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)
        w_eff = w_f * w_inv * self.valid_vocab_mask.to(acc_dt).unsqueeze(-1)
        if work_dt is not None and w_eff.dtype != work_dt:
            return w_eff.to(dtype=work_dt)
        return w_eff

    def forward_loss(
        self,
        h_ri: Tensor,
        targets: Tensor,
        eval_mode: bool = False,
        checkpoint_chunks: bool = True,
    ) -> Tensor:
        """Compute chunked Parseval-preserving factored Born CE scalar loss (`0` `.item()`/`exp`)."""
        if h_ri.ndim < 2 or h_ri.shape[-1] != self.d_model_ri:
            raise ValueError(f"Expected h_ri last dim {self.d_model_ri}, got shape {tuple(h_ri.shape)}.")
        acc_dt = torch.float64 if h_ri.dtype == torch.float64 else torch.float32
        work_dt = _resolve_work_dtype(h_ri, h_ri.device)

        h_f = h_ri.to(acc_dt)
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(dtype=work_dt)
        if self.u_out is not None:
            u_w = self.u_out if self.u_out.dtype == work_dt else self.u_out.to(dtype=work_dt)
            z_sub = F.linear(xc_norm, u_w.t())
        else:
            z_sub = xc_norm

        w_eff = self.normalized_vocab_weights(work_dt=work_dt)
        w_pos = _algebraic_positive_weights(self.povm_theta.to(acc_dt), WAVE102_POVM_WEIGHT_FLOOR) * self.valid_vocab_mask.to(acc_dt)
        beta_eff = self.compute_beta_eff().to(acc_dt)

        xc_proj = xc_norm if xc_norm.dtype == self.vac_proj.weight.dtype else xc_norm.to(dtype=self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(xc_proj).to(acc_dt)
        cos_vac = torch.rsqrt(1.0 + vac_amp.square().sum(dim=-1))
        row_scale = (beta_eff * cos_vac).reshape(-1)

        lo_raw = self.lo_proj(xc_proj).to(acc_dt).squeeze(-1) + self.lo_bias.to(acc_dt)
        row_detune = (WAVE102_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))).reshape(-1)

        z_flat = z_sub.reshape(-1, self.d_eff)
        y_flat = targets.reshape(-1).long()
        n_tok = z_flat.size(0)
        chunk_sz = max(1, min(self.chunk_tokens, n_tok))

        valid_mask = (y_flat >= 0) & (y_flat < self.vocab_size)
        denom_t = valid_mask.to(acc_dt).sum()
        inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))
        col_valid = self.col_valid_mask
        meta = (self.vocab_size, float(self.ramp_eps), float(self.born_floor), bool(self.cfg.enable_cuda_fp8))

        use_ckpt = bool((not eval_mode) and checkpoint_chunks and torch.is_grad_enabled())
        total_loss = torch.zeros((), device=h_ri.device, dtype=acc_dt)
        for start in range(0, n_tok, chunk_sz):
            end = min(start + chunk_sz, n_tok)
            zc = z_flat[start:end]
            sc = row_scale[start:end]
            dc = row_detune[start:end]
            yc = y_flat[start:end]
            if use_ckpt and any(t.requires_grad for t in (zc, w_eff, w_pos, sc, dc)):
                c_loss = torch_checkpoint(
                    _factored_homodyne_chunk_loss,
                    zc,
                    w_eff,
                    w_pos,
                    (sc, dc),
                    yc,
                    inv_denom,
                    col_valid,
                    meta,
                    use_reentrant=False,
                )
            else:
                c_loss = _factored_homodyne_chunk_loss(zc, w_eff, w_pos, (sc, dc), yc, inv_denom, col_valid, meta)
            total_loss = total_loss + c_loss
        return total_loss


def compliance_g4_probe() -> Tensor:
    """Differentiable `bfloat16` G4 op-purity runtime probe for `scripts/verify_agent_compliance.py`."""
    torch.manual_seed(0)
    cfg = FactoredReadoutConfig(
        d_model_ri=WAVE102_COMPLIANCE_PROBE_D_RI,
        proj_dim=WAVE102_COMPLIANCE_PROBE_PROJ,
        vocab_size=WAVE102_COMPLIANCE_PROBE_VOCAB,
        vocab_pad=WAVE102_COMPLIANCE_PROBE_PAD,
        chunk_tokens=16,
        enable_int8_ste=True,
    )
    ro = Wave102UnboundedFactoredReadout(cfg)
    h_ri = torch.randn((2, 16, WAVE102_COMPLIANCE_PROBE_D_RI), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, WAVE102_COMPLIANCE_PROBE_VOCAB - 1, (2, 16), dtype=torch.long)
    return ro.forward_loss(h_ri, tgt) + ro.compute_beta_eff() * 0.01


__all__ = [
    "FactoredReadoutConfig",
    "WAVE102_ALT_VOCAB_PAD",
    "WAVE102_BETA_FLOOR_FRAC",
    "WAVE102_BETA_SLOPE_SCALE",
    "WAVE102_DEFAULT_CHUNK_TOKENS",
    "WAVE102_FACTORED_SUBSPACE_DIM",
    "WAVE102_FP8_ALIGN",
    "WAVE102_FP8_MAX_VAL",
    "WAVE102_FP8_SCALE_FLOOR",
    "WAVE102_HOMODYNE_FLOOR",
    "WAVE102_HOMODYNE_RAMP_EPS",
    "WAVE102_HOMODYNE_UP_SWITCH",
    "WAVE102_INT8_QMAX",
    "WAVE102_INT8_SCALE_FLOOR",
    "WAVE102_LO_DETUNE_MAX",
    "WAVE102_NORM_EPS",
    "WAVE102_PARSEVAL_C_STAR",
    "WAVE102_POVM_WEIGHT_FLOOR",
    "WAVE102_POW2_VOCAB_PAD",
    "WAVE102_SAFE_DIV_FLOOR",
    "WAVE102_VACUUM_DIM",
    "WAVE102_VAC_PROJ_INIT_STD",
    "WAVE102_VALID_VOCAB_SIZE",
    "Wave102UnboundedFactoredReadout",
    "compliance_g4_probe",
    "homodyne_rescaled_intens_and_nll",
]
