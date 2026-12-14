"""Wave 114 `12L` + Option 2.6 `r = 2` Fermi-Dirac `mHC` Highway Transplant (`Experiment 2`).

When to Use This Building Block:
- Use `Wave114FermiDiracHighwayGPT` to test transplanting Option 2.6's `1x`-FLOP `r = 2`
  Fermi-Dirac multi-beam highway (`r -> 1 -> r`, `||Psi_t||_F == 1.0` in `fp32`) directly
  onto frozen `Wave114CudaQuantumGPT` (`12L x 512`, damped `attn_gate`/`ve_gate`, damped
  Compact-WY Householder, `triton_quartic_born_attn`, `QuadKerr` `4x` Stiefel MLP, and
  `Wave110CudaA2S2Readout`) with zero mutations to frozen Wave 110-114 modules.

Why It Was Built & Compliance Provenance (`Option 2.6 Exp 2` / Rules 1-9 / Gate G4):
- Isolates whether Option 2.6's `-0.065`-nat multi-beam Fermi-Dirac highway gain transfers
  directly to the main-workflow Wave 114 `12L` trunk (`0` `exp`/`softmax`/`relu`/`sigmoid`/
  `tanh`/`softplus`/`clamp_min`/`complex64`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.wave110_triton_quartic_born_attn import (
    W110_TRITON_BORN_EPS,
    TritonQuarticBornConfig,
    triton_quartic_born_attn,
)
from ..layers.option25_purified_highway import frobenius_normalize_beam_fp32
from ..layers.option26_fast_readouts import BeamToKetReadoutCompressor
from ..layers.option26_highway import (
    OPTION26_RESID_SCALE_INIT,
    Option26FermiDiracMHCHighway,
    Option26PureQuantumNonlinearityStrategy,
)
from ..layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    apply_half_key_shift_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    packed_complex_linear_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_window_schedule,
)
from .option26_highway_gpt import _compute_gram_eigs_real_block
from .wave110_cuda_quantum_gpt import W110_CUDA_VAC_SCALE
from .wave114_cuda_quantum_gpt import (
    Wave114CudaBlock,
    Wave114CudaModelConfig,
    Wave114CudaQuantumGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W114_FD_DEFAULT_RANK: int = 2
W114_FD_FRAME_SIZE: int = 32
W114_FD_BEAM0_WEIGHT: float = 0.80
W114_FD_BEAM1_WEIGHT: float = 0.60
W114_FD_RESID_SCALE_INIT: float = OPTION26_RESID_SCALE_INIT
W114_FD_FRAME_LOGIT_STD: float = 0.05


class Wave114FermiDiracBlock(nn.Module):
    """Wraps a frozen `Wave114CudaBlock` inside two `1x`-FLOP `r = 2` Fermi-Dirac `mHC` highways."""

    def __init__(
        self,
        w114_blk: Wave114CudaBlock,
        strategy: Option26PureQuantumNonlinearityStrategy,
        rank: int = W114_FD_DEFAULT_RANK,
    ) -> None:
        super().__init__()
        self.w114_blk = w114_blk
        d_c = int(w114_blk.d_c)
        n_h = int(w114_blk.n_heads)
        self.rank = int(rank)
        self.attn_highway = Option26FermiDiracMHCHighway(strategy, d_model=d_c, num_heads=n_h, rank=self.rank)
        self.mlp_highway = Option26FermiDiracMHCHighway(strategy, d_model=d_c, num_heads=n_h, rank=self.rank)
        self.attn_resid_scale = nn.Parameter(torch.tensor(W114_FD_RESID_SCALE_INIT, dtype=torch.float32))
        self.mlp_resid_scale = nn.Parameter(torch.tensor(W114_FD_RESID_SCALE_INIT, dtype=torch.float32))

    def _run_w114_attn_and_wy(
        self,
        ket_a: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        window_size: int,
    ) -> Tensor:
        blk = self.w114_blk
        cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
        bsz, seq_t, _ = ket_a.shape
        d_c, n_h, d_h, dt = blk.d_c, blk.n_heads, blk.d_h, ket_a.dtype

        bl = blk.block_lambdas.to(dt)
        h = complex_rms_norm_torch(bl[0] * ket_a + bl[1] * x0_ri)
        qkv_ri = blk.qkv_proj(h)
        qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
        qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
        q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
        q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

        if ve_ri is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
            vg_w = (blk.ve_gate.weight.float() * blk._gate_scale(blk.ve_gate.weight)).to(blk.ve_gate.weight.dtype)
            vg_raw = torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2))
            vg = (2.0 * rational_sigmoid_01_torch(vg_raw)).unsqueeze(-1).to(dt)
            s0, s1 = blk.sa_lambdas[0].to(dt), blk.sa_lambdas[1].to(dt)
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
        vr = blk.vac_raw.float()
        vac_floor = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
        gamma_h = (blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()) if blk.attn_gamma_raw is not None else None
        o_re, o_im = triton_quartic_born_attn(
            (q_re * qk_scale, q_im * qk_scale),
            (k_re * qk_scale, k_im * qk_scale),
            (v_re, v_im),
            (doc_ids, vac_floor, gamma_h),
            TritonQuarticBornConfig(window_size=int(window_size), eps=W110_TRITON_BORN_EPS, use_triton=blk.use_triton_attn),
        )
        vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_r = blk.xsa_raw.float()
        xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

        ag_w = (blk.attn_gate.weight.float() * blk._gate_scale(blk.attn_gate.weight)).to(blk.attn_gate.weight.dtype)
        ag_raw = torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2))
        ag = (2.0 * rational_sigmoid_01_torch(ag_raw)).unsqueeze(-1).to(dt)
        o_ri = torch.cat(
            ((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)),
            dim=-1,
        )
        y_attn = blk.out_proj(o_ri)
        if blk.compact_wy is not None:
            y_attn = blk._apply_compact_wy_w112(y_attn, doc_ids)
        return y_attn

    def forward(
        self,
        x_beam: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        window_size: int,
    ) -> Tensor:
        """Transform `(B, T, r, 2*d_c)` through `1x` Wave-114 Attention+WY and `1x` QuadKerr MLP."""
        ket_a, byp_a = self.attn_highway.pre_sublayer(x_beam)
        y_attn = self._run_w114_attn_and_wy(ket_a, x0_ri, attn_aux, window_size)
        x_mid = self.attn_highway.post_sublayer(byp_a, y_attn, self.attn_resid_scale)

        ket_m, byp_m = self.mlp_highway.pre_sublayer(x_mid)
        mlp = self.w114_blk.mlp
        z_ri = packed_complex_linear_torch(ket_m, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
        y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, ket_m.dtype)
        y_mlp = packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)
        return self.mlp_highway.post_sublayer(byp_m, y_mlp, self.mlp_resid_scale)


class Wave114FermiDiracHighwayGPT(Wave114CudaQuantumGPT):
    """Wave 114 `12L x 512` trunk wrapped in Option 2.6's `r = 2` Fermi-Dirac `mHC` Highway."""

    def __init__(
        self,
        w114_cfg: Wave114CudaModelConfig,
        rank: int = W114_FD_DEFAULT_RANK,
        frame_size: int = W114_FD_FRAME_SIZE,
    ) -> None:
        super().__init__(w114_cfg)
        self.rank = int(rank)
        self.frame_size = int(frame_size)
        self.fd_strategy = Option26PureQuantumNonlinearityStrategy(attn_ramp_power=3)
        d_c = int(w114_cfg.base.base.d_c)
        n_h = int(w114_cfg.base.base.n_heads)
        vocab_pad = int(w114_cfg.base.base.readout_cfg.vocab_pad)
        dt = torch.bfloat16 if bool(w114_cfg.base.base.bfloat16_weights) else torch.float32

        # Lightweight shared overcomplete frame for Layer-0 beam 1 (beam 0 = exact Wave 114 read-in x0).
        fr_r = torch.randn(self.frame_size, d_c, dtype=torch.float32)
        fr_i = torch.randn(self.frame_size, d_c, dtype=torch.float32)
        inv_f = torch.rsqrt((fr_r.square() + fr_i.square()).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        self.fd_frame_re = nn.Parameter((fr_r * inv_f).to(dt))
        self.fd_frame_im = nn.Parameter((fr_i * inv_f).to(dt))
        self.fd_frame_logits = nn.Parameter(torch.randn(vocab_pad, self.frame_size, dtype=dt) * W114_FD_FRAME_LOGIT_STD)
        self.fd_compressor = BeamToKetReadoutCompressor(d_model=d_c, num_heads=n_h, rank=self.rank)

        # Wrap every Wave114CudaBlock in place (preserving exact parameter initialization after load).
        self.fd_blocks = nn.ModuleDict(
            {k: Wave114FermiDiracBlock(blk, self.fd_strategy, rank=self.rank) for k, blk in self.blocks.items()}
        )
        # Keep `self.blocks` pointing to the same underlying Wave114CudaBlock instances via `fd_blocks` only
        # (avoid duplicate parameter registration!).
        self.blocks = nn.ModuleDict()
        # Disable unused pure-ket single-stream skip parameters so zero dead params receive unused grads.
        if hasattr(self, "psi0_highway"):
            for p in self.psi0_highway.parameters():
                p.requires_grad_(False)
        if getattr(self, "su2_skip_t", None) is not None:
            self.su2_skip_t.requires_grad_(False)
        if getattr(self, "su2_skip_p", None) is not None:
            self.su2_skip_p.requires_grad_(False)
        if getattr(self, "skip_weights", None) is not None:
            self.skip_weights.requires_grad_(False)

    def _lift_layer0_beams(self, x0: Tensor, idx_l: Tensor) -> Tensor:
        """Build `fp32`-Frobenius-normalized `(B, T, 2, 2*d_c)` initial density-matrix bundle."""
        x0_f = x0.float()
        x0_u = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        lg = self.fd_frame_logits[idx_l].float()
        w_raw = 0.5 * (lg + torch.sqrt(lg * lg + 1.0)) + 1.0e-4
        w_sq = w_raw * w_raw
        w_p = w_sq / (w_sq.sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        b1_r = torch.matmul(w_p, self.fd_frame_re.float())
        b1_i = torch.matmul(w_p, self.fd_frame_im.float())
        b1 = torch.cat((b1_r, b1_i), dim=-1)
        b1_u = b1 * torch.rsqrt((b1 * b1).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        beams = torch.stack((W114_FD_BEAM0_WEIGHT * x0_u, W114_FD_BEAM1_WEIGHT * b1_u), dim=2)
        return frobenius_normalize_beam_fp32(beams).to(dtype=x0.dtype)

    def forward_features(self, tokens: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor]:
        """Run `r = 2` Fermi-Dirac Wave-114 stack and compress `r -> 1` into `(B, T, 2*d_c)`."""
        cfg = self.cfg
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        idx_l = idx.to(torch.long)
        doc_ids = torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
        use_ste = bool(cfg.readout_cfg.enable_int8_ste) and (not bool(eval_mode))
        x0 = self._readin_forward(idx_l, doc_ids, use_ste)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx_l, use_ste) for i in range(len(self.ve_banks))]
        cos_4d, sin_4d = self._rope_cos_sin(idx_l.size(1), x0.device, dt)
        win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)

        x_beam = self._lift_layer0_beams(x0, idx_l)
        n_tot = int(cfg.num_layers)
        for idx_l_i in range(n_tot):
            ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
            blk = self.fd_blocks[str(idx_l_i)]
            x_beam = blk(x_beam, x0, (cos_4d, sin_4d, doc_ids, ve_l), int(win_sched[idx_l_i]))

        bsz, seq_t = idx_l.shape
        ket_out = self.fd_compressor(x_beam).view(bsz, seq_t, -1)
        return ket_out, doc_ids

    @torch.no_grad()
    def get_layer_purity_and_eff_rank(self, tokens: Tensor) -> list[dict[str, Any]]:
        """Inspect per-layer `||Psi||_F == 1.0`, purity, and effective rank (`L0..L{N-1}`)."""
        cfg = self.cfg
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        idx_l = idx.to(torch.long)
        doc_ids = torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
        x0 = self._readin_forward(idx_l, doc_ids, False)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx_l, False) for i in range(len(self.ve_banks))]
        cos_4d, sin_4d = self._rope_cos_sin(idx_l.size(1), x0.device, dt)
        win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)

        x_beam = self._lift_layer0_beams(x0, idx_l)
        _, st0 = _compute_gram_eigs_real_block(x_beam)
        out: list[dict[str, Any]] = [{"layer_name": "embed_0", **st0}]
        n_tot = int(cfg.num_layers)
        for i in range(n_tot):
            ve_l = ves[i] if i < len(ves) else (ves[n_tot - 1 - i] if (n_tot - 1 - i) < len(ves) else None)
            x_beam = self.fd_blocks[str(i)](x_beam, x0, (cos_4d, sin_4d, doc_ids, ve_l), int(win_sched[i]))
            _, st = _compute_gram_eigs_real_block(x_beam)
            out.append({"layer_name": f"layer_{i}", **st})
        return out


def init_wave114_fermi_dirac_model(
    w114_cfg: Wave114CudaModelConfig,
    seed: int = 1337,
    device: torch.device | str = "cuda",
) -> Wave114FermiDiracHighwayGPT:
    """Initialize `Wave114FermiDiracHighwayGPT` with exact Wave 114 trunk weights + `r = 2` FD highway."""
    from scripts.bench_m1_rtx3090_baseline import init_wave114_cuda_model

    base_m = init_wave114_cuda_model(w114_cfg, seed=int(seed), device=device)
    base_sd = base_m.state_dict()
    del base_m

    torch.manual_seed(int(seed))
    fd_m = Wave114FermiDiracHighwayGPT(w114_cfg).to(device)
    target_sd = fd_m.state_dict()
    mapped: dict[str, Tensor] = {}
    for k, v in base_sd.items():
        if k.startswith("blocks."):
            parts = k.split(".", 2)
            nk = f"fd_blocks.{parts[1]}.w114_blk.{parts[2]}"
            if nk in target_sd:
                mapped[nk] = v.to(device=target_sd[nk].device, dtype=target_sd[nk].dtype)
        elif k in target_sd:
            mapped[k] = v.to(device=target_sd[k].device, dtype=target_sd[k].dtype)
    fd_m.load_state_dict(mapped, strict=False)
    return fd_m


__all__ = [
    "Wave114FermiDiracBlock",
    "Wave114FermiDiracHighwayGPT",
    "init_wave114_fermi_dirac_model",
]
