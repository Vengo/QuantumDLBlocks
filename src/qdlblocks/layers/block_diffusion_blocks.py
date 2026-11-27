r"""Track B Block-Diffusion Quantum Backbone Blocks & KV Cache (`EXPERIMENT_PLAN_114.md` / `F11`–`F12`).

When to Use This Building Block:
- Imported by `src/qdlblocks/models/block_diffusion_quantum_gpt.py` to keep every module
  comfortably under `--strict` `1,000` SLOC (Rule 1) while isolating:
  1. `TimestepPhaseConditioner`: Diagonal unitary phase rotation $e^{i t \cdot \omega}$ (`identity` at $t=0$).
  2. `BlockDiffusionCoherentBlock`: `TEBDBrickworkLayer` + `BlockMaskedAxis2Entangler` + `SU(2)` geodesic skip.
  3. `BlockDiffusionConditioningBlock`: Split-`(re, im)` `bfloat16` `flash_block_diffusion_pboson_attn_triton` +
     `XSA` + Cross-Head Gram + Schur coincidence + `ControlledMcWeenyPurifier` + MPS injection.
  4. `BlockDiffusionKVCache`: Pre-allocated prefix cache for both sequential AR (`generate_ar`) and
     parallel block decoding (`generate_parallel_blocks`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_114.md` / `M4`):
- Preserves Wave 91 `qubit_conditioning_block.py` and `qubit_ensemble_entangled_gpt.py` frozen (Rule 6),
  while replacing strictly causal attention/Axis-2/RoPE with Track B's block-diffusion masked
  primitives (`0` `torch.complex64`, `0` forbidden ops, `0` training-time purity penalty).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.block_diffusion_born_attn_triton import (
    BlockDiffMaskConfig,
    flash_block_diffusion_pboson_attn_triton,
)
from .axis2_householder_entangler import Axis2GateMode, Axis2HouseholderConfig
from .block_masked_axis2_entangler import (
    BlockMaskedAxis2Entangler,
    build_block_diff_rope_cos_sin,
)
from .packed_complex_register_density_attn import ComplexRoPE
from .block_diffusion_readout import (
    _WeightedParsevalProtoChunkedCEFn,
    born_power_probs,
    compute_cached_readout_logits,
    eval_chunked_per_token_nll,
)
from .qubit_conditioning_block import (
    COND_GRAM_MAX_ETA,
    COND_GRAM_RAW_INIT,
    COND_INJECT_MAX_ETA,
    COND_INJECT_RAW_INIT,
    COND_RESIDUAL_GATE_RAW_INIT,
    COND_SCHUR_GAMMA_INIT,
    COND_SITE_PROBE_DIAG_SCALE,
    COND_SITE_PROBE_NOISE_STD,
    COND_VAC_ACTIVE_SCALE,
    COND_VAC_RAW_INIT,
    COND_VAC_SCALE,
    COND_VE_MAX_GATE,
    COND_V0_MAX_GATE,
    COND_XSA_ALPHA_INIT,
    COND_BOND_PROBE_NOISE_STD,
    ConditioningBlockConfig,
    ControlledMcWeenyPurifier,
    _resolve_compute_dtype,
    _split_complex_l2_normalize,
    extract_mps_site_summary,
    inject_purified_to_mps_sites,
)
from .qubit_h3_upgrades import CondSchurMode
from .qubit_tebd_brickwork import (
    DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD,
    MPSRegisterState,
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    from_product_registers,
)
from .qubit_unconstrained_ops import QKVProjMode, make_complex_or_split_linear

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_114.md §3
# ==============================================================================
BD_TIME_FREQ_MIN_CYCLES: float = 0.5
BD_TIME_FREQ_MAX_CYCLES: float = 16.0
BD_TIME_SCALE_INIT: float = 0.1
BD_MODEL_NORM_EPS: float = 1.0e-7
BD_TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE: int = 12
BD_TEBD_EARLY_PSWAP_ANGLE: float = math.pi / 11.0
BD_TEBD_LATE_8L_PSWAP_ANGLE: float = math.pi / 9.5
BD_TEBD_LATE_DEEP_PSWAP_ANGLE: float = math.pi / 22.0
BD_TEBD_EARLY_CUTOFF: int = 2
BD_TEBD_SHALLOW_DEPTH: int = 8
BD_COHERENT_SKIP_ETA_NUMERATOR: float = 2.8
BD_COHERENT_SKIP_ETA_FLOOR: float = 0.15
BD_COHERENT_SKIP_ETA_MIN: float = 0.25
BD_COHERENT_SKIP_ETA_MAX: float = 0.95
BD_COHERENT_SKIP_ETA_RAW_INIT: float = 0.65
BD_AXIS2_QUERY_CHUNK_SIZE: int = 256


@dataclass
class BlockDiffusionKVCache:
    """Mutable KV/Axis-2/smear prefix cache for sequential AR and parallel block decoding."""

    max_seq_len: int
    doc_ids_buf: Tensor
    attn_k_re: dict[int, Tensor] = field(default_factory=dict)
    attn_k_im: dict[int, Tensor] = field(default_factory=dict)
    attn_v_re: dict[int, Tensor] = field(default_factory=dict)
    attn_v_im: dict[int, Tensor] = field(default_factory=dict)
    axis2_k_re: dict[int, Tensor] = field(default_factory=dict)
    axis2_k_im: dict[int, Tensor] = field(default_factory=dict)
    last_clean_psi0_re: Tensor | None = None
    last_clean_psi0_im: Tensor | None = None
    last_clean_doc: Tensor | None = None
    cached_len: int = 0


@dataclass(frozen=True)
class BlockForwardContext:
    """Per-forward masking and KV-cache context passed to Track B blocks (Rule 2)."""

    mask_cfg: BlockDiffMaskConfig
    doc_ids: Tensor | None = None
    prefix_len: int = 0
    kv_cache: BlockDiffusionKVCache | None = None
    commit_cache: bool = False
    capture_audit: bool = False


@dataclass(frozen=True)
class CoherentBlockParams:
    """Frozen geometry config for `BlockDiffusionCoherentBlock` (Rule 2)."""

    num_registers: int
    subspace_dim: int
    bond_dim: int
    num_layers: int
    layer_idx: int
    coh_idx: int
    unitary_mode: str = "cayley"
    pairing_mode: str = "born_butterfly"
    qkv_proj_mode: QKVProjMode = "unconstrained_split"
    axis2_top_k: int = 4
    axis2_gate_mode: Axis2GateMode = "trig"
    use_axis2: bool = True
    rope_base: float = 10000.0
    bos_token_id: int = 50256


def _init_bd_site_probe(num_registers: int, r_env_max: int) -> tuple[nn.Parameter, nn.Parameter]:
    sp_re = COND_SITE_PROBE_NOISE_STD * torch.randn(num_registers, r_env_max, dtype=torch.float32)
    sp_im = COND_SITE_PROBE_NOISE_STD * torch.randn(num_registers, r_env_max, dtype=torch.float32)
    sp_re[:, 0] = 1.0
    chi = int(round(math.sqrt(float(r_env_max))))
    for alpha in range(1, chi):
        diag_idx = alpha * (chi + 1)
        if diag_idx < r_env_max:
            sp_re[:, diag_idx] = COND_SITE_PROBE_DIAG_SCALE
    return nn.Parameter(sp_re), nn.Parameter(sp_im)


def _pack_mps_for_axis2(sites_re: list[Tensor], sites_im: list[Tensor], chi_sq: int) -> tuple[Tensor, Tensor]:
    num_m = len(sites_re)
    bsz, seq_t, _, d_sub, _ = sites_re[0].shape

    def _pad(x: Tensor) -> Tensor:
        cur = x.size(-1)
        return x if cur == chi_sq else torch.cat([x, x.new_zeros((*x.shape[:-1], chi_sq - cur))], dim=-1)

    if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        r0 = _pad(sites_re[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1))
        i0 = _pad(sites_im[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1))
        ri = _pad(torch.stack(sites_re[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, -1))
        ii = _pad(torch.stack(sites_im[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, -1))
        rl = _pad(sites_re[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1))
        il = _pad(sites_im[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1))
        return (
            torch.cat([r0.unsqueeze(2), ri, rl.unsqueeze(2)], dim=2).permute(0, 2, 1, 3, 4).contiguous(),
            torch.cat([i0.unsqueeze(2), ii, il.unsqueeze(2)], dim=2).permute(0, 2, 1, 3, 4).contiguous(),
        )
    cols_r = [_pad(sites_re[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)) for m in range(num_m)]
    cols_i = [_pad(sites_im[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1)) for m in range(num_m)]
    return torch.stack(cols_r, dim=1).contiguous(), torch.stack(cols_i, dim=1).contiguous()


def _unpack_mps_from_axis2(packed_re: Tensor, packed_im: Tensor, sites_ref: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
    num_m = len(sites_ref)
    bsz, _, seq_t, d_sub, _ = packed_re.shape
    pr, pi = packed_re.permute(0, 2, 1, 3, 4), packed_im.permute(0, 2, 1, 3, 4)
    if num_m >= 3 and all(s.shape == sites_ref[1].shape for s in sites_ref[1:-1]):
        chi = sites_ref[1].size(2)
        r0 = pr[:, :, 0, :, :chi].reshape(bsz, seq_t, 1, d_sub, chi)
        i0 = pi[:, :, 0, :, :chi].reshape(bsz, seq_t, 1, d_sub, chi)
        ri = pr[:, :, 1:-1, :, : chi * chi].reshape(bsz, seq_t, num_m - 2, d_sub, chi, chi).permute(0, 1, 2, 4, 3, 5)
        ii = pi[:, :, 1:-1, :, : chi * chi].reshape(bsz, seq_t, num_m - 2, d_sub, chi, chi).permute(0, 1, 2, 4, 3, 5)
        rl = pr[:, :, -1, :, :chi].reshape(bsz, seq_t, d_sub, chi, 1).permute(0, 1, 3, 2, 4)
        il = pi[:, :, -1, :, :chi].reshape(bsz, seq_t, d_sub, chi, 1).permute(0, 1, 3, 2, 4)
        return [r0] + [ri[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [ii[:, :, k] for k in range(num_m - 2)] + [il]

    out_re, out_im = [], []
    for m in range(num_m):
        chi_l, _, chi_r = sites_ref[m].shape[2:]
        out_re.append(pr[:, :, m, :, : chi_l * chi_r].reshape(bsz, seq_t, d_sub, chi_l, chi_r).permute(0, 1, 3, 2, 4))
        out_im.append(pi[:, :, m, :, : chi_l * chi_r].reshape(bsz, seq_t, d_sub, chi_l, chi_r).permute(0, 1, 3, 2, 4))
    return out_re, out_im


def _geodesic_blend_batch(
    a_re: Tensor, a_im: Tensor, b_re: Tensor, b_im: Tensor, c_eta: Tensor, s_eta: Tensor, eps: float = BD_MODEL_NORM_EPS
) -> tuple[Tensor, Tensor]:
    out_dt = _resolve_compute_dtype(b_re)
    acc_dt = torch.float64 if b_re.dtype == torch.float64 else torch.float32
    ar, ai = a_re.to(dtype=acc_dt), a_im.to(dtype=acc_dt)
    br, bi = b_re.to(dtype=acc_dt), b_im.to(dtype=acc_dt)
    norm_a = torch.sqrt((ar * ar + ai * ai).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    norm_b = torch.sqrt((br * br + bi * bi).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale_a = norm_b / norm_a
    mr = c_eta.to(dtype=acc_dt) * (ar * scale_a) + s_eta.to(dtype=acc_dt) * br
    mi = c_eta.to(dtype=acc_dt) * (ai * scale_a) + s_eta.to(dtype=acc_dt) * bi
    norm_m = torch.sqrt((mr * mr + mi * mi).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale = norm_b / norm_m
    return (mr * scale).to(dtype=out_dt), (mi * scale).to(dtype=out_dt)


class TimestepPhaseConditioner(nn.Module):
    """Exact diagonal unitary phase conditioning `e^{i t * scale * omega}` (exact identity at `t = 0`)."""

    def __init__(self, num_registers: int, subspace_dim: int) -> None:
        super().__init__()
        self.num_registers = int(num_registers)
        self.subspace_dim = int(subspace_dim)
        total_dims = self.num_registers * self.subspace_dim
        log_min = math.log(BD_TIME_FREQ_MIN_CYCLES)
        log_span = math.log(BD_TIME_FREQ_MAX_CYCLES) - log_min
        denom = max(1, total_dims - 1)
        freqs = torch.tensor(
            [2.0 * math.pi * math.exp(log_min + (log_span * float(i)) / float(denom)) for i in range(total_dims)],
            dtype=torch.float32,
        )
        self.time_omega = nn.Parameter(freqs.view(self.num_registers, self.subspace_dim))
        self.time_scale = nn.Parameter(torch.full((self.num_registers,), BD_TIME_SCALE_INIT, dtype=torch.float32))

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        t_steps: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Rotate `(B, T, M, d_sub[, r])` by `t_steps: (B, T)` (`0` on clean tokens -> exact identity)."""
        out_dt = _resolve_compute_dtype(psi_re)
        acc_dt = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
        t_f = t_steps.to(dtype=acc_dt).unsqueeze(-1).unsqueeze(-1)
        omega = (self.time_scale.to(dtype=acc_dt).unsqueeze(-1) * self.time_omega.to(dtype=acc_dt)).unsqueeze(0).unsqueeze(0)
        theta = t_f * omega
        if psi_re.ndim == 5:
            theta = theta.unsqueeze(-1)
        c_th = torch.cos(theta)
        s_th = torch.sin(theta)
        pr = psi_re.to(dtype=acc_dt)
        pi = psi_im.to(dtype=acc_dt)
        rot_re = pr * c_th - pi * s_th
        rot_im = pr * s_th + pi * c_th
        return rot_re.to(dtype=out_dt).contiguous(), rot_im.to(dtype=out_dt).contiguous()

    def rotate_mps_sites(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        t_tok: Tensor,
        start_col: int = 0,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Rotate MPS site slices `[start_col : start_col + t_tok.size(1)]` in-place out-of-place."""
        bsz, seq_l = t_tok.shape
        out_re = list(sites_re)
        out_im = list(sites_im)
        t_f = t_tok.to(dtype=torch.float32).view(bsz, seq_l, 1, 1, 1)
        for m_i in range(len(sites_re)):
            om = (self.time_scale.float()[m_i] * self.time_omega.float()[m_i]).view(1, 1, 1, self.subspace_dim, 1)
            th = t_f * om
            cth, sth = torch.cos(th), torch.sin(th)
            sr = sites_re[m_i][:, start_col : start_col + seq_l]
            si = sites_im[m_i][:, start_col : start_col + seq_l]
            nr = (sr.float() * cth - si.float() * sth).to(sr.dtype)
            ni = (sr.float() * sth + si.float() * cth).to(si.dtype)
            if start_col > 0:
                out_re[m_i] = torch.cat([sites_re[m_i][:, :start_col], nr], dim=1)
                out_im[m_i] = torch.cat([sites_im[m_i][:, :start_col], ni], dim=1)
            else:
                out_re[m_i], out_im[m_i] = nr, ni
        return out_re, out_im


class BlockDiffusionCoherentBlock(nn.Module):
    """Track B Coherent block: token-local `TEBDBrickworkLayer` + `BlockMaskedAxis2Entangler` + `SU(2)` skip."""

    def __init__(self, cfg: CoherentBlockParams) -> None:
        super().__init__()
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bond_dim = int(cfg.bond_dim)
        self.complex_dim = self.num_registers * self.subspace_dim
        self.chi_sq = self.bond_dim * self.bond_dim
        self.layer_idx = int(cfg.layer_idx)
        self.use_axis2 = bool(cfg.use_axis2)

        if cfg.coh_idx < BD_TEBD_EARLY_CUTOFF:
            init_pswap = BD_TEBD_EARLY_PSWAP_ANGLE
        elif cfg.num_layers <= BD_TEBD_SHALLOW_DEPTH:
            init_pswap = BD_TEBD_LATE_8L_PSWAP_ANGLE
        else:
            init_pswap = BD_TEBD_LATE_DEEP_PSWAP_ANGLE

        pair_chunk_size = (
            BD_TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE
            if self.subspace_dim >= DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD
            else None
        )
        self.tebd = TEBDBrickworkLayer(
            TEBDBrickworkConfig(
                num_registers=self.num_registers, subspace_dim=self.subspace_dim, bond_dim=self.bond_dim,
                unitary_mode=cfg.unitary_mode, pairing_mode=cfg.pairing_mode, init_pswap_angle=init_pswap,  # type: ignore[arg-type]
                pair_chunk_size=pair_chunk_size, pair_checkpoint=False,
            )
        )
        self.axis2 = BlockMaskedAxis2Entangler(
            Axis2HouseholderConfig(
                num_heads=self.num_registers, head_dim=self.subspace_dim, top_k=int(cfg.axis2_top_k),
                query_chunk_size=BD_AXIS2_QUERY_CHUNK_SIZE, gate_mode=cfg.axis2_gate_mode,
                bos_token_id=int(cfg.bos_token_id),
            )
        )
        self.q_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.k_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.rope = ComplexRoPE(d_register=self.subspace_dim, base=float(cfg.rope_base))
        self.site_probe_re, self.site_probe_im = _init_bd_site_probe(self.num_registers, self.chi_sq)
        self.eta_max = min(
            BD_COHERENT_SKIP_ETA_MAX,
            max(BD_COHERENT_SKIP_ETA_MIN, BD_COHERENT_SKIP_ETA_NUMERATOR / math.sqrt(float(max(1, cfg.num_layers)))),
        )
        self.eta_raw = nn.Parameter(torch.tensor(BD_COHERENT_SKIP_ETA_RAW_INIT, dtype=torch.float32))

    def effective_skip_eta(self) -> Tensor:
        """Compute bounded `SU(2)` skip angle in `[BD_COHERENT_SKIP_ETA_FLOOR, eta_max)`."""
        eta_f = self.eta_raw.float()
        return BD_COHERENT_SKIP_ETA_FLOOR + (self.eta_max - BD_COHERENT_SKIP_ETA_FLOOR) * (
            eta_f * eta_f / (1.0 + eta_f * eta_f)
        )

    def _apply_geodesic_blend_lists(
        self, in_re: list[Tensor], in_im: list[Tensor], tgt_re: list[Tensor], tgt_im: list[Tensor], angle: Tensor
    ) -> tuple[list[Tensor], list[Tensor]]:
        num_m = len(in_re)
        c_ang, s_ang = torch.cos(angle), torch.sin(angle)
        if num_m >= 3 and all(s.shape == in_re[1].shape for s in in_re[1:-1]):
            r0, i0 = _geodesic_blend_batch(in_re[0], in_im[0], tgt_re[0], tgt_im[0], c_ang, s_ang)
            rm, im = _geodesic_blend_batch(
                torch.stack(in_re[1:-1], dim=2), torch.stack(in_im[1:-1], dim=2),
                torch.stack(tgt_re[1:-1], dim=2), torch.stack(tgt_im[1:-1], dim=2), c_ang, s_ang,
            )
            rl, il = _geodesic_blend_batch(in_re[-1], in_im[-1], tgt_re[-1], tgt_im[-1], c_ang, s_ang)
            return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [im[:, :, k] for k in range(num_m - 2)] + [il]
        pairs = [_geodesic_blend_batch(in_re[m], in_im[m], tgt_re[m], tgt_im[m], c_ang, s_ang) for m in range(num_m)]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def _resolve_axis2_keys(
        self,
        kr_h: Tensor,
        ki_h: Tensor,
        ctx: BlockForwardContext,
    ) -> tuple[Tensor, Tensor]:
        cache = ctx.kv_cache
        if cache is None:
            return kr_h, ki_h
        p_len = int(ctx.prefix_len)
        seq_q = kr_h.size(2)
        if ctx.commit_cache:
            if self.layer_idx not in cache.axis2_k_re:
                bsz = kr_h.size(0)
                cache.axis2_k_re[self.layer_idx] = kr_h.new_zeros((bsz, self.num_registers, cache.max_seq_len, self.subspace_dim))
                cache.axis2_k_im[self.layer_idx] = ki_h.new_zeros((bsz, self.num_registers, cache.max_seq_len, self.subspace_dim))
            cache.axis2_k_re[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(kr_h)
            cache.axis2_k_im[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(ki_h)
            return (
                cache.axis2_k_re[self.layer_idx][:, :, : p_len + seq_q],
                cache.axis2_k_im[self.layer_idx][:, :, : p_len + seq_q],
            )
        if p_len == 0 or self.layer_idx not in cache.axis2_k_re:
            return kr_h, ki_h
        return (
            torch.cat([cache.axis2_k_re[self.layer_idx][:, :, :p_len], kr_h], dim=2),
            torch.cat([cache.axis2_k_im[self.layer_idx][:, :, :p_len], ki_h], dim=2),
        )

    def forward(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        ctx: BlockForwardContext,
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], dict[str, Any] | None]:
        """Evolve MPS sites through TEBD, masked Axis-2 Householder, and `SU(2)` geodesic skip (`<= 8` args)."""
        t_re, t_im, tebd_diag = self.tebd(sites_re, sites_im, compute_diagnostics=ctx.capture_audit)
        bsz, seq_t = t_re[0].shape[:2]
        x_re, x_im = extract_mps_site_summary(t_re, t_im, self.site_probe_re, self.site_probe_im, eps=BD_MODEL_NORM_EPS)
        qr, qi = self.q_proj(x_re, x_im)
        kr, ki = self.k_proj(x_re, x_im)
        cos_2d, sin_2d = build_block_diff_rope_cos_sin(self.rope, seq_t, ctx.mask_cfg, qr.device, prefix_len=ctx.prefix_len)

        qr_h, qi_h = _split_complex_l2_normalize(
            qr.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            qi.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            cos_t=cos_2d, sin_t=sin_2d, eps=BD_MODEL_NORM_EPS,
        )
        kr_h, ki_h = _split_complex_l2_normalize(
            kr.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            ki.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            cos_t=cos_2d, sin_t=sin_2d, eps=BD_MODEL_NORM_EPS,
        )
        kr_all, ki_all = self._resolve_axis2_keys(kr_h, ki_h, ctx)

        if not self.use_axis2:
            out_re, out_im = t_re, t_im
            packed_re, packed_im = _pack_mps_for_axis2(t_re, t_im, self.chi_sq)
        else:
            packed_re, packed_im = _pack_mps_for_axis2(t_re, t_im, self.chi_sq)
            ax_packed_re, ax_packed_im = self.axis2(
                (packed_re, packed_im), (qr_h, qi_h), (kr_all, ki_all), doc_ids=ctx.doc_ids, mask_cfg=ctx.mask_cfg
            )
            ax_re, ax_im = _unpack_mps_from_axis2(ax_packed_re, ax_packed_im, t_re)
            out_re, out_im = self._apply_geodesic_blend_lists(t_re, t_im, ax_re, ax_im, self.effective_skip_eta())

        audit_info: dict[str, Any] | None = None
        if ctx.capture_audit:
            audit_info = {
                "tebd": {
                    "sites_re": [s.detach() for s in out_re], "sites_im": [s.detach() for s in out_im],
                    "bond_re": list(tebd_diag.last_bond_factors_re), "bond_im": list(tebd_diag.last_bond_factors_im),
                    "subspace_dim": self.subspace_dim,
                },
                "axis2": {
                    "module": self.axis2.as_positional_audit_module(),
                    "psi_re": packed_re.detach(), "psi_im": packed_im.detach(),
                    "q_re": qr_h.detach(), "q_im": qi_h.detach(), "k_re": kr_h.detach(), "k_im": ki_h.detach(),
                    "doc_ids": ctx.doc_ids,
                },
            }
        return out_re, out_im, (x_re, x_im), audit_info


class BlockDiffusionConditioningBlock(nn.Module):
    """Track B Conditioning block: block-masked `p=2` Born attn + Gram + Schur + McWeeny + MPS injection."""

    def __init__(self, cfg: ConditioningBlockConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bond_dim = int(cfg.bond_dim)
        self.num_heads = int(cfg.num_attn_heads)
        self.complex_dim = cfg.complex_dim
        self.head_dim = cfg.head_dim
        self.eps = float(cfg.eps)

        self.q_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.k_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.v_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.out_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)

        self.cond_schur_mode: CondSchurMode = cfg.cond_schur_mode
        if self.cond_schur_mode == "full":
            self.beam1_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.beam2_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.schur_out_proj: nn.Module | None = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.schur_gamma: nn.Parameter | None = nn.Parameter(torch.tensor(COND_SCHUR_GAMMA_INIT, dtype=torch.float32))
        elif self.cond_schur_mode == "light":
            self.register_module("beam1_proj", None)
            self.beam2_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
            self.register_module("schur_out_proj", None)
            self.schur_gamma = nn.Parameter(torch.tensor(COND_SCHUR_GAMMA_INIT, dtype=torch.float32))
        else:
            self.register_module("beam1_proj", None)
            self.register_module("beam2_proj", None)
            self.register_module("schur_out_proj", None)
            self.register_parameter("schur_gamma", None)

        self.rope_per_register = bool(cfg.rope_per_register) and (self.head_dim % self.subspace_dim == 0)
        rope_dim = self.subspace_dim if self.rope_per_register else self.head_dim
        self.rope = ComplexRoPE(d_register=rope_dim, base=float(cfg.rope_base))

        self.vac_scale: float = COND_VAC_ACTIVE_SCALE if cfg.cond_vac_init is not None else COND_VAC_SCALE
        vac_raw_init = (
            math.sqrt(max(0.0, float(cfg.cond_vac_init)) / self.vac_scale)
            if cfg.cond_vac_init is not None
            else COND_VAC_RAW_INIT
        )
        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), vac_raw_init, dtype=torch.float32))
        self.gram_raw = nn.Parameter(torch.tensor(COND_GRAM_RAW_INIT, dtype=torch.float32))
        self.xsa_alpha: nn.Parameter | None = (
            nn.Parameter(torch.full((self.num_heads,), COND_XSA_ALPHA_INIT, dtype=torch.float32))
            if cfg.use_xsa
            else None
        )
        self.v0_raw: nn.Parameter | None = (
            nn.Parameter(torch.full((self.num_heads,), COND_RESIDUAL_GATE_RAW_INIT, dtype=torch.float32))
            if cfg.has_v0
            else None
        )
        self.ve_raw: nn.Parameter | None = (
            nn.Parameter(torch.full((self.num_heads,), COND_RESIDUAL_GATE_RAW_INIT, dtype=torch.float32))
            if cfg.has_ve
            else None
        )
        if self.bond_dim > 1:
            self.site_probe_re: nn.Parameter | None
            self.site_probe_im: nn.Parameter | None
            self.site_probe_re, self.site_probe_im = _init_bd_site_probe(self.num_registers, self.bond_dim * self.bond_dim)
        else:
            self.register_parameter("site_probe_re", None)
            self.register_parameter("site_probe_im", None)

        bp_re = COND_BOND_PROBE_NOISE_STD * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_im = COND_BOND_PROBE_NOISE_STD * torch.randn(2, self.num_registers, self.subspace_dim, dtype=torch.float32)
        bp_re[0, :, 0] = 1.0
        bp_re[1, :, min(1, self.subspace_dim - 1)] = 1.0
        self.bond_probe_re = nn.Parameter(bp_re)
        self.bond_probe_im = nn.Parameter(bp_im)
        self.inject_eta_max = float(cfg.cond_inject_eta_max)
        self.cond_bond_ortho = bool(cfg.cond_bond_ortho)
        self.inject_eta_raw = nn.Parameter(torch.full((self.num_registers,), COND_INJECT_RAW_INIT, dtype=torch.float32))
        self.purifier = ControlledMcWeenyPurifier(self.subspace_dim, self.num_registers, purity_ceil=float(cfg.purity_ceil), eps=self.eps)
        self.active_window_size: int = int(cfg.window_size)
        self._compiled_pre: Any | None = None
        self._compiled_post: Any | None = None

    def enable_compiled_subregions(self, *, dynamic: bool = False, mode: str | None = None) -> None:
        """Compile pure-tensor pre-QKV and post-attention subregions while keeping Triton attn eager."""
        kw: dict[str, Any] = {"dynamic": bool(dynamic)}
        if mode is not None:
            kw["mode"] = mode
        self._compiled_pre = torch.compile(self._cond_pre_qkv, **kw)
        self._compiled_post = torch.compile(self._cond_post_attn, **kw)

    def _resolve_kv_cache(
        self,
        k_pair: tuple[Tensor, Tensor],
        v_pair: tuple[Tensor, Tensor],
        ctx: BlockForwardContext,
    ) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
        kr_h, ki_h = k_pair
        vr_h, vi_h = v_pair
        cache = ctx.kv_cache
        if cache is None:
            return k_pair, v_pair
        p_len = int(ctx.prefix_len)
        seq_q = kr_h.size(2)
        if ctx.commit_cache:
            if self.layer_idx not in cache.attn_k_re:
                bsz = kr_h.size(0)
                shape = (bsz, self.num_heads, cache.max_seq_len, self.head_dim)
                cache.attn_k_re[self.layer_idx] = kr_h.new_zeros(shape)
                cache.attn_k_im[self.layer_idx] = ki_h.new_zeros(shape)
                cache.attn_v_re[self.layer_idx] = vr_h.new_zeros(shape)
                cache.attn_v_im[self.layer_idx] = vi_h.new_zeros(shape)
            cache.attn_k_re[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(kr_h)
            cache.attn_k_im[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(ki_h)
            cache.attn_v_re[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(vr_h)
            cache.attn_v_im[self.layer_idx][:, :, p_len : p_len + seq_q].copy_(vi_h)
            return (
                (cache.attn_k_re[self.layer_idx][:, :, : p_len + seq_q], cache.attn_k_im[self.layer_idx][:, :, : p_len + seq_q]),
                (cache.attn_v_re[self.layer_idx][:, :, : p_len + seq_q], cache.attn_v_im[self.layer_idx][:, :, : p_len + seq_q]),
            )
        if p_len == 0 or self.layer_idx not in cache.attn_k_re:
            return k_pair, v_pair
        return (
            (torch.cat([cache.attn_k_re[self.layer_idx][:, :, :p_len], kr_h], dim=2), torch.cat([cache.attn_k_im[self.layer_idx][:, :, :p_len], ki_h], dim=2)),
            (torch.cat([cache.attn_v_re[self.layer_idx][:, :, :p_len], vr_h], dim=2), torch.cat([cache.attn_v_im[self.layer_idx][:, :, :p_len], vi_h], dim=2)),
        )

    def _compute_schur_branch(
        self,
        y_attn_re: Tensor,
        y_attn_im: Tensor,
        x_re: Tensor,
        x_im: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz, seq_t, _ = x_re.shape
        m_num, d_sub, d_c = self.num_registers, self.subspace_dim, self.complex_dim
        if self.cond_schur_mode == "full":
            assert self.beam1_proj is not None and self.beam2_proj is not None and self.schur_out_proj is not None and self.schur_gamma is not None
            ya_r, ya_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
            b1_r, b1_i = self.beam1_proj(ya_r, ya_i)
            b2_r, b2_i = self.beam2_proj(ya_r, ya_i)
            coinc_r, coinc_i = b1_r * b2_r + b1_i * b2_i, b1_i * b2_r - b1_r * b2_i
            gam = (self.schur_gamma.float() * math.sqrt(float(self.head_dim))).to(dtype=b1_r.dtype)
            sr, si = self.schur_out_proj(b1_r + gam * coinc_r, b1_i + gam * coinc_i)
            return _split_complex_l2_normalize(sr.view(bsz, seq_t, m_num, d_sub), si.view(bsz, seq_t, m_num, d_sub), eps=self.eps)
        if self.cond_schur_mode == "light":
            assert self.beam2_proj is not None and self.schur_gamma is not None
            ya_r, ya_i = y_attn_re.reshape(bsz, seq_t, d_c), y_attn_im.reshape(bsz, seq_t, d_c)
            b2_r, b2_i = self.beam2_proj(ya_r, ya_i)
            coinc_r, coinc_i = ya_r * b2_r + ya_i * b2_i, ya_i * b2_r - ya_r * b2_i
            gam = (self.schur_gamma.float() * math.sqrt(float(self.head_dim))).to(dtype=ya_r.dtype)
            return _split_complex_l2_normalize(
                (ya_r + gam * coinc_r).view(bsz, seq_t, m_num, d_sub),
                (ya_i + gam * coinc_i).view(bsz, seq_t, m_num, d_sub),
                eps=self.eps,
            )
        return _split_complex_l2_normalize(x_re.view(bsz, seq_t, m_num, d_sub), x_im.view(bsz, seq_t, m_num, d_sub), eps=self.eps)

    def _cond_pre_qkv(
        self,
        x_re: Tensor,
        x_im: Tensor,
        cos_2d: Tensor,
        sin_2d: Tensor,
        v0_pair: tuple[Tensor, Tensor] | None = None,
        ve_pair: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure-tensor QKV projection + v0/VE injection + RoPE + L2 normalization (`6 <= 8` args)."""
        bsz, seq_t, _ = x_re.shape
        m_num, h_num, d_h = self.num_registers, self.num_heads, self.head_dim
        qr, qi = self.q_proj(x_re, x_im)
        kr, ki = self.k_proj(x_re, x_im)
        vr, vi = self.v_proj(x_re, x_im)

        qr_h = qr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        qi_h = qi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        kr_h = kr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        ki_h = ki.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vr_h = vr.view(bsz, seq_t, h_num, d_h).transpose(1, 2)
        vi_h = vi.view(bsz, seq_t, h_num, d_h).transpose(1, 2)

        if v0_pair is not None and self.v0_raw is not None:
            v0_sq = self.v0_raw.float().square()
            g_v0 = (COND_V0_MAX_GATE * (v0_sq / (1.0 + v0_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
            vr_h = (1.0 - g_v0) * vr_h + g_v0 * v0_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vr_h.dtype)
            vi_h = (1.0 - g_v0) * vi_h + g_v0 * v0_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2).to(dtype=vi_h.dtype)

        if ve_pair is not None and self.ve_raw is not None:
            ver_h = ve_pair[0].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
            vei_h = ve_pair[1].view(bsz, seq_t, h_num, d_h).transpose(1, 2)
            if self.cfg.shared_ve_banks:
                sqrt_mh = math.sqrt(max(1.0, float(m_num) / float(h_num)))
                ver_f, vei_f = ver_h.float(), vei_h.float()
                ve_inv_n = torch.rsqrt((ver_f * ver_f + vei_f * vei_f).sum(dim=-1, keepdim=True) + self.eps)
                ve_f = self.ve_raw.float()
                g_ve = (0.5 * (1.0 + ve_f * torch.rsqrt(1.0 + ve_f * ve_f))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
                vr_h = vr_h + g_ve * (ver_f * (sqrt_mh * ve_inv_n)).to(dtype=vr_h.dtype)
                vi_h = vi_h + g_ve * (vei_f * (sqrt_mh * ve_inv_n)).to(dtype=vi_h.dtype)
            else:
                ve_sq = self.ve_raw.float().square()
                g_ve = (COND_VE_MAX_GATE * (ve_sq / (1.0 + ve_sq))).view(1, h_num, 1, 1).to(dtype=vr_h.dtype)
                vr_h = vr_h + g_ve * ver_h.to(dtype=vr_h.dtype)
                vi_h = vi_h + g_ve * vei_h.to(dtype=vi_h.dtype)

        vr_h, vi_h = _split_complex_l2_normalize(vr_h, vi_h, eps=self.eps)
        qr_h, qi_h = _split_complex_l2_normalize(qr_h, qi_h, cos_t=cos_2d, sin_t=sin_2d, eps=self.eps)
        kr_h, ki_h = _split_complex_l2_normalize(kr_h, ki_h, cos_t=cos_2d, sin_t=sin_2d, eps=self.eps)
        return qr_h, qi_h, kr_h, ki_h, vr_h, vi_h

    def _cond_post_attn(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        attn_pair: tuple[Tensor, Tensor],
        v_pair: tuple[Tensor, Tensor],
        x_pair: tuple[Tensor, Tensor],
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor]]:
        """Pure-tensor XSA + Cross-Head Gram + Schur + McWeeny + MPS injection (`5 <= 8` args)."""
        ar_h, ai_h = attn_pair
        vr_h, vi_h = v_pair
        x_re, x_im = x_pair
        bsz, seq_t, _ = x_re.shape
        m_num, d_sub, h_num, d_c = self.num_registers, self.subspace_dim, self.num_heads, self.complex_dim

        if self.xsa_alpha is not None:
            ar_f, ai_f, vr_f, vi_f = ar_h.float(), ai_h.float(), vr_h.float(), vi_h.float()
            dot_re = (ar_f * vr_f + ai_f * vi_f).sum(dim=-1, keepdim=True)
            dot_im = (ai_f * vr_f - ar_f * vi_f).sum(dim=-1, keepdim=True)
            xa = self.xsa_alpha.float()
            xsa_gate = (0.5 + 0.5 * xa * torch.rsqrt(1.0 + xa * xa)).view(1, h_num, 1, 1)
            ar_h = (ar_f - xsa_gate * (dot_re * vr_f - dot_im * vi_f)).to(dtype=ar_h.dtype)
            ai_h = (ai_f - xsa_gate * (dot_re * vi_f + dot_im * vr_f)).to(dtype=ai_h.dtype)

        ar_t, ai_t = ar_h.transpose(1, 2), ai_h.transpose(1, 2)
        inv_h = 1.0 / float(h_num)
        g_re = (torch.matmul(ar_t, ar_t.transpose(-1, -2)) + torch.matmul(ai_t, ai_t.transpose(-1, -2))) * inv_h
        g_im = (torch.matmul(ai_t, ar_t.transpose(-1, -2)) - torch.matmul(ar_t, ai_t.transpose(-1, -2))) * inv_h
        g_raw = self.gram_raw.float()
        eta_g = (COND_GRAM_MAX_ETA * (g_raw / (1.0 + g_raw.abs()))).to(dtype=ar_t.dtype)
        a_mix_r = (ar_t + eta_g * (torch.matmul(g_re, ar_t) - torch.matmul(g_im, ai_t))).reshape(bsz, seq_t, d_c)
        a_mix_i = (ai_t + eta_g * (torch.matmul(g_re, ai_t) + torch.matmul(g_im, ar_t))).reshape(bsz, seq_t, d_c)

        yr, yi = self.out_proj(a_mix_r, a_mix_i)
        y_attn_re, y_attn_im = _split_complex_l2_normalize(
            yr.view(bsz, seq_t, m_num, d_sub), yi.view(bsz, seq_t, m_num, d_sub), eps=self.eps
        )
        y_schur_re, y_schur_im = self._compute_schur_branch(y_attn_re, y_attn_im, x_re, x_im)
        pur_re, pur_im = self.purifier(y_attn_re, y_attn_im, y_schur_re, y_schur_im)
        new_re, new_im = inject_purified_to_mps_sites(
            (sites_re, sites_im), (pur_re, pur_im), (self.bond_probe_re, self.bond_probe_im),
            self.inject_eta_raw, max_eta=self.inject_eta_max, eps=self.eps,
            bond_ortho=self.cond_bond_ortho, inject_purity_ceil=0.0,
        )
        xc_r, xc_i = _split_complex_l2_normalize(pur_re[..., 0] + pur_re[..., 1], pur_im[..., 0] + pur_im[..., 1], eps=self.eps)
        return new_re, new_im, (xc_r.reshape(bsz, seq_t, d_c), xc_i.reshape(bsz, seq_t, d_c))

    def forward_with_vac(
        self,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        ctx: BlockForwardContext,
        v0_pair: tuple[Tensor, Tensor] | None = None,
        ve_pair: tuple[Tensor, Tensor] | None = None,
        unet_mix_pair: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], Tensor | None]:
        """Run block-masked Born attention + Gram + Schur + McWeeny + MPS injection (`<= 8` args)."""
        seq_t = sites_re[0].size(1)
        x_re, x_im = (
            unet_mix_pair
            if unet_mix_pair is not None
            else extract_mps_site_summary(sites_re, sites_im, self.site_probe_re, self.site_probe_im, eps=self.eps)
        )
        cos_2d, sin_2d = build_block_diff_rope_cos_sin(self.rope, seq_t, ctx.mask_cfg, x_re.device, prefix_len=ctx.prefix_len)
        if self.rope_per_register and self.head_dim > self.subspace_dim:
            m_per_h = self.head_dim // self.subspace_dim
            cos_2d = cos_2d.repeat(1, m_per_h)
            sin_2d = sin_2d.repeat(1, m_per_h)

        use_compiled = (
            self._compiled_pre is not None
            and self._compiled_post is not None
            and ctx.kv_cache is None
            and not ctx.capture_audit
            and torch._C._len_torch_dispatch_stack() == 0
            and not torch.compiler.is_compiling()
        )
        pre_fn = self._compiled_pre if use_compiled else self._cond_pre_qkv
        qr_h, qi_h, kr_h, ki_h, vr_h, vi_h = pre_fn(x_re, x_im, cos_2d, sin_2d, v0_pair, ve_pair)
        k_all_pair, v_all_pair = self._resolve_kv_cache((kr_h, ki_h), (vr_h, vi_h), ctx)

        vac_floor = self.eps + self.vac_scale * self.vac_raw.float().square()
        attn_cfg = BlockDiffMaskConfig(
            mode=ctx.mask_cfg.mode, block_size=ctx.mask_cfg.block_size, clean_mask_mode=ctx.mask_cfg.clean_mask_mode,
            window_size=int(self.active_window_size), base_seq_len=ctx.mask_cfg.base_seq_len, eps=self.eps,
            normalize_out=False, return_p_noclick=bool(self.cfg.use_algebraic_p_vac),
            future_alpha=float(ctx.mask_cfg.future_alpha),
        )
        attn_out = flash_block_diffusion_pboson_attn_triton(
            (qr_h, qi_h), k_all_pair, v_all_pair, doc_ids=ctx.doc_ids, mask_cfg=attn_cfg, vac_floor=vac_floor
        )
        if attn_cfg.return_p_noclick:
            ar_h, ai_h, p_noclick = attn_out
        else:
            ar_h, ai_h = attn_out
            p_noclick = None

        post_fn = self._compiled_post if use_compiled else self._cond_post_attn
        new_re, new_im, xc_pair = post_fn(sites_re, sites_im, (ar_h, ai_h), (vr_h, vi_h), (x_re, x_im))
        return new_re, new_im, xc_pair, p_noclick


def build_latin_square_cptp_mps(
    orth_re: Tensor,
    orth_im: Tensor,
    t_tok: Tensor,
    bond_dim: int,
    out_dtype: torch.dtype | None = None,
) -> MPSRegisterState:
    """Build exact trace-1 Latin-square MPS from orthonormal `(B, T, M, d_sub, r_eff)` fibers (`<= 8` args)."""
    bsz, seq_t, num_m, d_sub, eff_r = orth_re.shape
    chi = max(1, int(bond_dim))
    dt = out_dtype if out_dtype is not None else _resolve_compute_dtype(orth_re)
    if chi == 1 or eff_r == 1:
        return from_product_registers(orth_re[..., 0].to(dtype=dt), orth_im[..., 0].to(dtype=dt), bond_dim=chi)

    pr, pi = orth_re.to(dtype=dt), orth_im.to(dtype=dt)
    t_f = t_tok.float()
    p_other = t_f / float(eff_r)
    p_main = torch.maximum(1.0 - t_f, t_f.new_zeros(())) + p_other
    w_0 = torch.sqrt(p_main).to(dtype=dt).unsqueeze(-1)
    w_k = torch.sqrt(p_other).to(dtype=dt).unsqueeze(-1).expand(-1, -1, eff_r - 1)
    weights = torch.cat([w_0, w_k], dim=-1)

    sites_re: list[Tensor] = []
    sites_im: list[Tensor] = []
    for m in range(num_m):
        chi_l = 1 if m == 0 else chi
        chi_r = 1 if m == num_m - 1 else chi
        s_re = pr.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        s_im = pi.new_zeros((bsz, seq_t, chi_l, d_sub, chi_r))
        if m == 0:
            for f in range(eff_r):
                wf = weights[:, :, f].unsqueeze(-1)
                s_re[:, :, 0, :, f] = pr[:, :, 0, :, f] * wf
                s_im[:, :, 0, :, f] = pi[:, :, 0, :, f] * wf
        elif m == num_m - 1:
            s_re[:, :, :eff_r, :, 0] = pr[:, :, m, :, :].transpose(-1, -2)
            s_im[:, :, :eff_r, :, 0] = pi[:, :, m, :, :].transpose(-1, -2)
        else:
            for bl in range(eff_r):
                for br in range(eff_r):
                    f_idx = (bl + br) % eff_r
                    wbr = weights[:, :, br].unsqueeze(-1)
                    s_re[:, :, bl, :, br] = pr[:, :, m, :, f_idx] * wbr
                    s_im[:, :, bl, :, br] = pi[:, :, m, :, f_idx] * wbr
        sites_re.append(s_re)
        sites_im.append(s_im)
    return MPSRegisterState(sites_re=sites_re, sites_im=sites_im)


def sample_next_token(logits_bv: Tensor, temperature: float, top_k: int) -> Tensor:
    """Sample or argmax next token IDs `(B,)` from `(B, V_act)` logits without `exp`/`softmax`."""
    x = torch.nan_to_num(logits_bv.float(), nan=0.0, posinf=1.0e6, neginf=-1.0e6).clamp(-1.0e6, 1.0e6)
    if float(temperature) <= 0.0:
        return x.argmax(dim=-1)
    x_rel = x - x.amax(dim=-1, keepdim=True)
    scaled = (x_rel / max(float(temperature), 1.0e-6)).clamp(-1.0e6, 0.0)
    if int(top_k) > 0 and int(top_k) < scaled.size(-1):
        vals, idx = torch.topk(scaled, k=int(top_k), dim=-1)
        probs = born_power_probs(vals)
        pick = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
    probs = born_power_probs(scaled)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


__all__ = [
    "BlockDiffusionCoherentBlock",
    "BlockDiffusionConditioningBlock",
    "BlockDiffusionKVCache",
    "BlockForwardContext",
    "CoherentBlockParams",
    "TimestepPhaseConditioner",
    "_WeightedParsevalProtoChunkedCEFn",
    "born_power_probs",
    "build_latin_square_cptp_mps",
    "compute_cached_readout_logits",
    "eval_chunked_per_token_nll",
    "sample_next_token",
]
