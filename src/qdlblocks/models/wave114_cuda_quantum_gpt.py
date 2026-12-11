r"""Wave 114 Pure-Quantum PyTorch CUDA Mirror: Gate & Highway Damping.

When to Use This Building Block:
- Load ANY Wave 110–114 `.pt` checkpoint (`entangler_mode`, `wy_mode`, and `gate_mode` in `legacy|damped`)
  onto local CUDA for:
  1. Bit-exact JAX <-> PyTorch parity verification (`< 1e-4` FP32).
  2. Official `10,485,760`-token FineWeb Shard-0 baseline & `P4` continuous-carry certification (`INT8_DELTA == 0.0`).
  3. FP32 Central FD-HVP loss-surface & saliency audits (`eval_wave112_cuda.py --loss-surface`).

Why It Was Built & Provenance (`Wave 114` / `EXPERIMENT_PLAN_133.md` / Rule 4 & Rule 6):
- Composes frozen `Wave112CudaBlock` and `Wave112CudaQuantumGPT` cleanly without mutating Waves 95–112.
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
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    apply_half_key_shift_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    packed_complex_linear_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    Wave112CudaBlock,
    Wave112CudaModelConfig,
    Wave112CudaQuantumGPT,
    _extract_w112_base_cfg_dicts,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_133.md Section 3 & wave114_speed_model.py
# ==============================================================================
WAVE114_CUDA_VALID_GATE_MODES: tuple[str, ...] = ("legacy", "damped")


@dataclass(frozen=True)
class Wave114CudaModelConfig:
    """Wave 114 PyTorch CUDA model config composing `Wave112CudaModelConfig` (`2` fields <= 8)."""

    base: Wave112CudaModelConfig = Wave112CudaModelConfig()
    gate_mode: str = "damped"

    def __post_init__(self) -> None:
        if str(self.gate_mode) not in WAVE114_CUDA_VALID_GATE_MODES:
            raise ValueError(f"Unsupported gate_mode={self.gate_mode!r}")


class Wave114CudaBlock(Wave112CudaBlock):
    """Wave 114 block applying `1/sqrt(gate_ch)` scaling to `attn_gate` & `ve_gate` under `gate_mode='damped'`."""

    def __init__(self, w114_cfg: Wave114CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__(w114_cfg.base, has_wy=has_wy, has_ve=has_ve)
        self.gate_mode = str(w114_cfg.gate_mode)

    def _gate_scale(self, w: Tensor) -> float:
        return (1.0 / math.sqrt(float(max(1, int(w.size(1)))))) if self.gate_mode == "damped" else 1.0

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        if self.gate_mode != "damped":
            return super().forward(x_ri, x0_ri, attn_aux, meta)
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
            vg_w = (self.ve_gate.weight.float() * self._gate_scale(self.ve_gate.weight)).to(self.ve_gate.weight.dtype)
            vg_raw = torch.matmul(h[..., : self.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2))
            vg = (2.0 * rational_sigmoid_01_torch(vg_raw)).unsqueeze(-1).to(dt)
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

        ag_w = (self.attn_gate.weight.float() * self._gate_scale(self.attn_gate.weight)).to(self.attn_gate.weight.dtype)
        ag_raw = torch.matmul(h[..., : self.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2))
        ag = (2.0 * rational_sigmoid_01_torch(ag_raw)).unsqueeze(-1).to(dt)
        o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)), dim=-1)
        x = x + float(resid_scale) * self.out_proj(o_ri)

        x = self._apply_compact_wy_w112(x, doc_ids)
        x = self._apply_entangler_w112(x, resid_scale)

        h_mlp = complex_rms_norm_torch(x)
        mlp = self.mlp
        z_ri = packed_complex_linear_torch(h_mlp, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
        y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, dt)
        return x + float(resid_scale) * packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)


class Wave114CudaQuantumGPT(Wave112CudaQuantumGPT):
    """Complete Wave 114 PyTorch CUDA LM supporting all Wave 110–114 modes including `gate_mode`."""

    def __init__(self, w114_cfg: Wave114CudaModelConfig) -> None:
        super().__init__(w114_cfg.base)
        self.w114_cfg = w114_cfg
        n_l, n_ve = int(w114_cfg.base.base.num_layers), int(w114_cfg.base.base.num_ve_banks)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))
        self.blocks = nn.ModuleDict(
            {str(i): Wave114CudaBlock(w114_cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )


def load_wave114_cuda_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cuda",
    fp32: bool = False,
    use_triton: bool = True,
    grad_checkpoint: bool = False,
) -> tuple[Wave114CudaQuantumGPT, dict[str, Any]]:
    """Load any Wave 110–114 `.pt` checkpoint into `Wave114CudaQuantumGPT` (`strict=True`, `5` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    raw_cfg = dict(blob.get("cfg", {}))
    gate_mode = str(raw_cfg.get("gate_mode", "legacy"))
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
    w114_cfg = Wave114CudaModelConfig(
        base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode=ent_mode, wy_mode=wy_mode),
        gate_mode=gate_mode,
    )
    dev = torch.device(device)
    model = Wave114CudaQuantumGPT(w114_cfg).to(dev)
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
        "gate_mode": gate_mode,
    }
    return model, meta
