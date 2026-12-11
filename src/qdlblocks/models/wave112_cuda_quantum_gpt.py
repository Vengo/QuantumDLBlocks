r"""Wave 112 Pure-Quantum PyTorch CUDA Mirror: Entangler Resurrection & Compact-WY Curvature Damping.

When to Use This Building Block:
- Use `Wave112CudaModelConfig`, `Wave112CudaQuantumGPT`, and `load_wave112_cuda_checkpoint` to
  load any Wave 112 JAX/TPU `.pt` checkpoint (`entangler_mode` in `none|inline_unitary|su2_cayley|legacy`,
  `wy_mode` in `legacy|damped`) onto local CUDA for:
  1. Bit-exact JAX <-> PyTorch parity verification (`max_abs_diff < 1e-4` FP32).
  2. Official `10,485,760`-token FineWeb Shard-0 CUDA certification (`INT8_DELTA == 0.0`).
  3. FP32 Central FD-HVP loss-surface & saliency diagnostics (`diagnose_wave110_loss_surface.py`).

Why It Was Built & Provenance (`Wave 112` / `EXPERIMENT_PLAN_132.md` / Rule 4 & Rule 6):
- Composes `Wave110CudaQuantumGPT` and `Wave110CudaBlock` without mutating any frozen Wave 109/110
  model file (`0` forbidden ops, `0` `complex64`, exact `bfloat16`/`float32` parity).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from qdlblocks.kernels.wave110_triton_quartic_born_attn import (
    W110_TRITON_BORN_EPS,
    TritonQuarticBornConfig,
    triton_quartic_born_attn,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_VAC_SCALE,
    Wave110CudaBlock,
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
    _ComplexParamLinear,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    bipartite_entangle_torch,
    compact_wy_householder_torch,
    complex_head_unit_norm_torch,
    complex_linear_split_torch,
    complex_rms_norm_torch,
    packed_complex_linear_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_bipartite_layout,
    resolve_w110_compact_wy_layers,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_132.md Section 3 & wave112_entangler_and_wy.py
# ==============================================================================
WAVE112_CUDA_VALID_ENTANGLER_MODES: tuple[str, ...] = ("none", "inline_unitary", "su2_cayley", "legacy")
WAVE112_CUDA_VALID_WY_MODES: tuple[str, ...] = ("legacy", "damped")
WAVE112_CUDA_ENT_SU2_T_INIT: float = 0.05
WAVE112_CUDA_ENT_SU2_P_INIT: float = 0.0
WAVE112_CUDA_WY_CHUNK_SIZE: int = 32
WAVE112_CUDA_WY_ALPHA_MAX: float = 1.0 / math.sqrt(float(WAVE112_CUDA_WY_CHUNK_SIZE))
WAVE112_CUDA_WY_DAMPED_THETA_INIT: float = 0.25


@dataclass(frozen=True)
class Wave112CudaModelConfig:
    """Wave 112 PyTorch CUDA model config composing `Wave110CudaModelConfig` (`3` fields <= 8)."""

    base: Wave110CudaModelConfig = Wave110CudaModelConfig()
    entangler_mode: str = "inline_unitary"
    wy_mode: str = "damped"

    def __post_init__(self) -> None:
        if str(self.entangler_mode) not in WAVE112_CUDA_VALID_ENTANGLER_MODES:
            raise ValueError(f"Unsupported entangler_mode={self.entangler_mode!r}")
        if str(self.wy_mode) not in WAVE112_CUDA_VALID_WY_MODES:
            raise ValueError(f"Unsupported wy_mode={self.wy_mode!r}")


def wave112_bipartite_unitary_torch(
    psi_ri: tuple[Tensor, Tensor],
    u_a: tuple[Tensor, Tensor],
    u_b: tuple[Tensor, Tensor],
    ang_and_flags: tuple[Tensor, Tensor, bool, float],
) -> tuple[Tensor, Tensor]:
    """Norm-preserving PyTorch bipartite unitary mirroring `wave112_bipartite_unitary_jax` (`4` args <= 8)."""
    psi_re, psi_im = psi_ri
    u_a_re, u_a_im = u_a
    u_b_re, u_b_im = u_b
    pswap_theta, ctrl_phi, rms_normalize, eps = ang_and_flags
    dt = psi_re.dtype
    if rms_normalize:
        pr_f, pi_f = psi_re.float(), psi_im.float()
        inv_rms = torch.rsqrt((pr_f * pr_f + pi_f * pi_f).mean(dim=(-2, -1), keepdim=True) + float(eps))
        pr0, pi0 = (pr_f * inv_rms).to(dt), (pi_f * inv_rms).to(dt)
    else:
        pr0, pi0 = psi_re, psi_im

    uar, uai = u_a_re.to(dt).unsqueeze(1), u_a_im.to(dt).unsqueeze(1)
    ubr_t, ubi_t = u_b_re.to(dt).transpose(-1, -2).unsqueeze(1), u_b_im.to(dt).transpose(-1, -2).unsqueeze(1)
    tr = (torch.matmul(uar, pr0).float() - torch.matmul(uai, pi0).float()).to(dt)
    ti = (torch.matmul(uar, pi0).float() + torch.matmul(uai, pr0).float()).to(dt)
    r1 = torch.matmul(tr, ubr_t).float() - torch.matmul(ti, ubi_t).float()
    i1 = torch.matmul(tr, ubi_t).float() + torch.matmul(ti, ubr_t).float()

    ps = pswap_theta.float().view(-1, 1, 1, 1)
    c_ps, s_ps = torch.cos(ps), torch.sin(ps)
    r2 = c_ps * r1 - s_ps * i1.transpose(-1, -2)
    i2 = c_ps * i1 + s_ps * r1.transpose(-1, -2)
    cp = ctrl_phi.float().unsqueeze(1)
    c_cp, s_cp = torch.cos(cp), torch.sin(cp)
    return (c_cp * r2 - s_cp * i2).to(dt), (c_cp * i2 + s_cp * r2).to(dt)


class _Wave112BipartiteEntangler(nn.Module):
    """Strategy-matched Wave 112 bipartite entangler (`inline_unitary` | `su2_cayley` | `legacy`)."""

    def __init__(self, d_c: int, n_heads: int, mat_dim_cfg: int, entangler_mode: str, dtype: torch.dtype) -> None:
        super().__init__()
        mat_dim, num_mat = resolve_w110_bipartite_layout(d_c, mat_dim_cfg)
        flat_mat = num_mat * mat_dim * mat_dim
        self.mat_dim, self.num_mat, self.flat_mat = mat_dim, num_mat, flat_mat
        self.entangler_mode = str(entangler_mode)
        self.n_heads = int(n_heads)

        self.u_a_re = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_a_im = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_b_re = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_b_im = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.pswap_theta = nn.Parameter(torch.zeros((num_mat,), dtype=torch.float32))
        self.ctrl_phi = nn.Parameter(torch.zeros((num_mat, mat_dim, mat_dim), dtype=torch.float32))
        if self.entangler_mode == "legacy":
            self.gate_raw: nn.Parameter | None = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.register_parameter("gate_raw", None)
        if self.entangler_mode == "su2_cayley":
            self.ent_mix_t: nn.Parameter | None = nn.Parameter(torch.full((n_heads,), WAVE112_CUDA_ENT_SU2_T_INIT, dtype=torch.float32))
            self.ent_mix_p: nn.Parameter | None = nn.Parameter(torch.full((n_heads,), WAVE112_CUDA_ENT_SU2_P_INIT, dtype=torch.float32))
        else:
            self.register_parameter("ent_mix_t", None)
            self.register_parameter("ent_mix_p", None)
        if flat_mat != d_c:
            self.in_proj: _ComplexParamLinear | None = _ComplexParamLinear(d_c, flat_mat, dtype)
            self.out_proj: _ComplexParamLinear | None = _ComplexParamLinear(flat_mat, d_c, dtype)
        else:
            self.in_proj = None
            self.out_proj = None


class Wave112CudaBlock(Wave110CudaBlock):
    """Wave 112 block overriding Compact-WY damping and bipartite entangler strategy."""

    def __init__(self, w112_cfg: Wave112CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__(w112_cfg.base, has_wy=has_wy, has_ve=has_ve)
        self.entangler_mode = str(w112_cfg.entangler_mode)
        self.wy_mode = str(w112_cfg.wy_mode)
        dt = torch.bfloat16 if bool(w112_cfg.base.bfloat16_weights) else torch.float32
        if self.entangler_mode == "none":
            self.entangler = None  # type: ignore[assignment]
        else:
            self.entangler = _Wave112BipartiteEntangler(  # type: ignore[assignment]
                int(w112_cfg.base.d_c),
                int(w112_cfg.base.n_heads),
                int(w112_cfg.base.bipartite_mat_dim),
                self.entangler_mode,
                dt,
            )

    def _apply_compact_wy_w112(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        wy = self.compact_wy
        if wy is None:
            return x
        bsz, seq_t, two_dc = x.shape
        d_c, dt = two_dc // 2, x.dtype
        damped = self.wy_mode == "damped"
        x_wy_in = complex_rms_norm_torch(x) if damped else x
        k_ri = wy.proj_k(x_wy_in)
        v_r_wy, v_i_wy = complex_head_unit_norm_torch(
            k_ri[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
            k_ri[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
        )
        g_raw = wy.alpha_gate_proj(x_wy_in.to(wy.alpha_gate_proj.weight.dtype)).float()
        if damped:
            g_raw = g_raw * (1.0 / math.sqrt(float(two_dc)))
            th = wy.theta_wy.float()
            th_eff = WAVE112_CUDA_WY_ALPHA_MAX * (th * torch.rsqrt(1.0 + th * th))
        else:
            th_eff = wy.theta_wy.float()
        alpha = (th_eff.view(1, 1, -1) * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).to(dt), ((-2.0 * alpha) / den_wy).to(dt)
        y_re_wy, y_im_wy = compact_wy_householder_torch(
            (x[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2), x[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2)),
            (v_r_wy, v_i_wy),
            (tau_re, tau_im),
            doc_ids,
        )
        return torch.cat((y_re_wy.transpose(1, 2).reshape(bsz, seq_t, d_c), y_im_wy.transpose(1, 2).reshape(bsz, seq_t, d_c)), dim=-1)

    def _apply_entangler_w112(self, x: Tensor, resid_scale: float) -> Tensor:
        ent = self.entangler
        if self.entangler_mode == "none" or ent is None:
            return x
        bsz, seq_t, _ = x.shape
        n_tok, dt = bsz * seq_t, x.dtype
        if self.entangler_mode == "inline_unitary":
            h_in = ent.in_proj(x) if ent.in_proj is not None else x
            r3, i3 = wave112_bipartite_unitary_torch(
                (
                    h_in[..., : ent.flat_mat].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1),
                    h_in[..., ent.flat_mat :].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1),
                ),
                (ent.u_a_re, ent.u_a_im),
                (ent.u_b_re, ent.u_b_im),
                (ent.pswap_theta, ent.ctrl_phi, False, W110_CUDA_NORM_EPS),
            )
            or_b, oi_b = r3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat), i3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat)
            return (
                complex_linear_split_torch(or_b, oi_b, ent.out_proj.weight_re, ent.out_proj.weight_im)
                if ent.out_proj is not None
                else torch.cat((or_b, oi_b), dim=-1)
            )

        h_ent = complex_rms_norm_torch(x)
        if ent.in_proj is not None:
            h_ent = ent.in_proj(h_ent)
        pr_in = h_ent[..., : ent.flat_mat].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1)
        pi_in = h_ent[..., ent.flat_mat :].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1)
        if self.entangler_mode == "su2_cayley":
            r3, i3 = wave112_bipartite_unitary_torch(
                (pr_in, pi_in),
                (ent.u_a_re, ent.u_a_im),
                (ent.u_b_re, ent.u_b_im),
                (ent.pswap_theta, ent.ctrl_phi, True, W110_CUDA_NORM_EPS),
            )
            or_b, oi_b = r3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat), i3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat)
            psi_out = (
                complex_linear_split_torch(or_b, oi_b, ent.out_proj.weight_re, ent.out_proj.weight_im)
                if ent.out_proj is not None
                else torch.cat((or_b, oi_b), dim=-1)
            )
            assert ent.ent_mix_t is not None and ent.ent_mix_p is not None
            return apply_su2_cayley_mirror_skip_torch(x, psi_out, ent.ent_mix_t, ent.ent_mix_p, self.n_heads)

        r3, i3 = bipartite_entangle_torch(
            (pr_in, pi_in), (ent.u_a_re, ent.u_a_im), (ent.u_b_re, ent.u_b_im), (ent.pswap_theta, ent.ctrl_phi)
        )
        or_b, oi_b = r3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat), i3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat)
        psi_out = (
            complex_linear_split_torch(or_b, oi_b, ent.out_proj.weight_re, ent.out_proj.weight_im)
            if ent.out_proj is not None
            else torch.cat((or_b, oi_b), dim=-1)
        )
        assert ent.gate_raw is not None
        g_e = ent.gate_raw.float()
        return x + float(resid_scale) * ((g_e * g_e / (1.0 + g_e * g_e)).to(dt) * psi_out.to(dt))

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
        window_size, resid_scale = meta
        bsz, seq_t, _ = x_ri.shape
        d_c, n_h, d_h, dt = self.d_c, self.n_heads, self.d_h, x_ri.dtype

        bl = self.block_lambdas.to(dt)
        x = bl[0] * x_ri + bl[1] * x0_ri
        h = complex_rms_norm_torch(x)
        qkv_ri = self.qkv_proj(h)
        qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
        qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
        q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
        q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

        if ve_ri is not None and self.ve_gate is not None and self.sa_lambdas is not None:
            vg = (2.0 * rational_sigmoid_01_torch(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)))).unsqueeze(-1).to(dt)
            s0, s1 = self.sa_lambdas[0].to(dt), self.sa_lambdas[1].to(dt)
            v_re = s0 * v_re + s1 * (ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
            v_im = s0 * v_im + s1 * (ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

        q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
        k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
        k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
        if window_size == 0 and seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)

        qk_scale = float(d_h) ** 0.25
        vr = self.vac_raw.float()
        vac_floor = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
        gamma_h = (self.attn_gamma_raw.float() * self.attn_gamma_raw.float()) if self.attn_gamma_raw is not None else None
        o_re, o_im = triton_quartic_born_attn(
            (q_re * qk_scale, q_im * qk_scale),
            (k_re * qk_scale, k_im * qk_scale),
            (v_re, v_im),
            (doc_ids, vac_floor, gamma_h),
            TritonQuarticBornConfig(window_size=int(window_size), eps=W110_TRITON_BORN_EPS, use_triton=self.use_triton_attn),
        )
        vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_r = self.xsa_raw.float()
        xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

        ag = (2.0 * rational_sigmoid_01_torch(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)))).unsqueeze(-1).to(dt)
        o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)), dim=-1)
        x = x + float(resid_scale) * self.out_proj(o_ri)

        x = self._apply_compact_wy_w112(x, doc_ids)
        x = self._apply_entangler_w112(x, resid_scale)

        h_mlp = complex_rms_norm_torch(x)
        mlp = self.mlp
        z_ri = packed_complex_linear_torch(h_mlp, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
        y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, dt)
        return x + float(resid_scale) * packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)


class Wave112CudaQuantumGPT(Wave110CudaQuantumGPT):
    """Complete Wave 112 PyTorch CUDA LM supporting all `entangler_mode` & `wy_mode` strategies."""

    def __init__(self, w112_cfg: Wave112CudaModelConfig) -> None:
        super().__init__(w112_cfg.base)
        self.w112_cfg = w112_cfg
        n_l, n_ve = int(w112_cfg.base.num_layers), int(w112_cfg.base.num_ve_banks)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))
        self.blocks = nn.ModuleDict(
            {str(i): Wave112CudaBlock(w112_cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )


def _extract_w112_base_cfg_dicts(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    """Unpack nested `Wave112 -> Wave110 -> Wave109` config dicts cleanly."""
    ent_mode = str(raw_cfg.get("entangler_mode", "legacy"))
    wy_mode = str(raw_cfg.get("wy_mode", "legacy"))
    b110 = raw_cfg.get("base", raw_cfg)
    skip_mode = str(b110.get("skip_mode", "additive"))
    b109 = b110.get("base", b110)
    return dict(b109), skip_mode, ent_mode, wy_mode


def load_wave112_cuda_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cuda",
    fp32: bool = False,
    use_triton: bool = True,
    grad_checkpoint: bool = False,
) -> tuple[Wave112CudaQuantumGPT, dict[str, Any]]:
    """Load any Wave 110–112 JAX or CUDA `.pt` checkpoint into `Wave112CudaQuantumGPT` (`strict=True`, `5` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    raw_cfg = dict(blob.get("cfg", {}))
    b109, skip_mode, ent_mode, wy_mode = _extract_w112_base_cfg_dicts(raw_cfg)
    rc_raw = dict(b109.get("readout_cfg", {}))
    d_c = int(b109["d_c"])
    ro_cfg = Wave110CudaReadoutConfig(
        readout_mode=str(rc_raw.get("readout_mode", "a2_s2")),
        d_model_ri=int(rc_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(rc_raw.get("vocab_size", 50_257)),
        vocab_pad=int(rc_raw.get("vocab_pad", 50_304)),
        chunk_tokens=int(rc_raw.get("chunk_tokens", 2048)),
        head_vocab=int(rc_raw.get("head_vocab", 8192)),
        num_clusters=int(rc_raw.get("num_clusters", 32)),
        cluster_cap=int(rc_raw.get("cluster_cap", 1344)),
        tail_dim=int(rc_raw.get("tail_dim", d_c)),
        bucket_tok_cap=int(rc_raw.get("bucket_tok_cap", 512)),
        coinc_max=float(rc_raw.get("coinc_max", 12.0)),
        coinc_fine_max=float(rc_raw.get("coinc_fine_max", 24.0)),
        beta_max=float(rc_raw.get("beta_max", 100.0)),
        beta_floor_ratio=float(rc_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(rc_raw.get("beta_slope", 0.5)),
        enable_int8_ste=False,
    )
    ac_raw = dict(b109.get("attn_cfg", {}))
    w110_cfg = Wave110CudaModelConfig(
        d_c=d_c,
        n_heads=int(b109["n_heads"]),
        num_layers=int(b109["num_layers"]),
        mlp_expansion=float(b109.get("mlp_expansion", 4.0)),
        max_seq_len=int(b109.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(b109.get("bipartite_mat_dim", 0)),
        ve_num_phases=int(b109.get("ve_num_phases", 128)),
        num_ve_banks=int(b109.get("num_ve_banks", 3)),
        bos_token_id=int(b109.get("bos_token_id", 50_256)),
        bfloat16_weights=(not bool(fp32)) and bool(b109.get("bfloat16_weights", True)),
        resid_scale=float(b109.get("resid_scale", 1.0 / math.sqrt(float(2 * int(b109["num_layers"]))))),
        rope_base=float(b109.get("rope_base", 4096.0)),
        window_size=int(ac_raw.get("window_size", b109.get("window_size", 512))),
        window_pattern=str(b109.get("window_pattern", "1:1")),
        attn_mode=str(ac_raw.get("attn_mode", b109.get("attn_mode", "p2_p4"))),
        gamma_raw_init=float(b109.get("gamma_raw_init", 0.1)),
        skip_mode=skip_mode,
        mtp_weight=0.0,
        use_triton_attn=bool(use_triton) and (not bool(fp32)),
        grad_checkpoint_blocks=bool(grad_checkpoint),
        readout_cfg=ro_cfg,
    )
    w112_cfg = Wave112CudaModelConfig(base=w110_cfg, entangler_mode=ent_mode, wy_mode=wy_mode)
    dev = torch.device(device)
    model = Wave112CudaQuantumGPT(w112_cfg).to(dev)
    load_sd = {
        k: v
        for k, v in sd.items()
        if (not k.startswith("mtp_unitary.")) and k != "readout.aux_slot_to_tok"
    }
    if fp32:
        load_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in load_sd.items()}
    model.load_state_dict(load_sd, strict=True)
    meta = {
        "ckpt_path": str(ckpt_path),
        "arch": str(blob.get("arch", "")),
        "d_c": d_c,
        "n_heads": int(w110_cfg.n_heads),
        "num_layers": int(w110_cfg.num_layers),
        "skip_mode": skip_mode,
        "entangler_mode": ent_mode,
        "wy_mode": wy_mode,
    }
    return model, meta
