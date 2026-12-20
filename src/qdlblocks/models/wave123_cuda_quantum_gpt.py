r"""Wave 123 Pure-Quantum PyTorch CUDA Mirror: Real-Quadrature `O(2 d_c)` Stiefel MLP & `BigramPhaseLift`.

When to Use This Building Block:
- Load ANY Wave 110–123 `.pt` checkpoint (`mlp_mode` in `complex|real_iso_param|real_iso_flop`,
  `bigram_buckets >= 0`) onto local CUDA for:
  1. Bit-exact JAX <-> PyTorch numerical parity verification (`< 1e-4` FP32).
  2. Official `10,485,760`-token FineWeb Shard-0 baseline & `P4` continuous-carry certification (`INT8_DELTA == 0.0`),
     including seamless cross-chunk `prev_tok` carry for `BigramPhaseLift`.

Why It Was Built & Provenance (`Wave 123` / `EXPERIMENT_PLAN_142.md` / Rule 4 & Rule 6):
- Composes frozen `Wave114CudaBlock`, `Wave114CudaQuantumGPT`, and `wave112_cuda_p4_carry` primitives
  without mutating any Wave 95–114 file (`0` forbidden ops, `0` `complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from qdlblocks.benchmarks.wave112_cuda_p4_carry import (
    W112_P4_PROGRESS_EVERY_CHUNKS,
    Wave112P4CarryConfig,
    _apply_compact_wy_w112_carry,
    _open_token_source,
    _TrainingShardReadSpy,
    kv_cached_quartic_born_attn_torch,
    compute_half_rope_f64_torch,
    init_wave112_p4_carry_state,
    resolve_w112_p4_kv_carry_len,
    resolve_w112_p4_rope_offset,
)
from qdlblocks.kernels.wave110_triton_quartic_born_attn import W110_TRITON_BORN_EPS
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_VAC_SCALE,
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    _ComplexParamLinear,
    _PhaseTable,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    int8_phase_ste_torch,
    packed_complex_linear_torch,
    psi0_highway_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    Wave112CudaModelConfig,
    _extract_w112_base_cfg_dicts,
)
from qdlblocks.models.wave114_cuda_quantum_gpt import (
    Wave114CudaBlock,
    Wave114CudaModelConfig,
    Wave114CudaQuantumGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_142.md Section 3 & wave123_quadrature_and_sparse.py
# ==============================================================================
WAVE123_CUDA_VALID_MLP_MODES: tuple[str, ...] = ("complex", "real_iso_param", "real_iso_flop")
WAVE123_CUDA_BIGRAM_HASH_P1: int = 31337
WAVE123_CUDA_BIGRAM_HASH_P2: int = 19391
WAVE123_CUDA_BIGRAM_LAMBDA_INIT: float = 0.10


@dataclass(frozen=True)
class Wave123CudaModelConfig:
    """Wave 123 PyTorch CUDA model config composing `Wave114CudaModelConfig` (`4` fields <= 8)."""

    base: Wave114CudaModelConfig = Wave114CudaModelConfig()
    mlp_mode: str = "complex"
    bigram_buckets: int = 0
    bigram_phases: int = 256

    def __post_init__(self) -> None:
        if str(self.mlp_mode) not in WAVE123_CUDA_VALID_MLP_MODES:
            raise ValueError(f"Unsupported mlp_mode={self.mlp_mode!r}")


def _resolve_w123_cuda_mlp_real_dim(d_c: int, mlp_expansion: float, mlp_mode: str) -> int:
    raw_hid = max(16, int(round(float(d_c) * float(mlp_expansion))))
    d_hid_c = ((raw_hid + 127) // 128) * 128 if int(d_c) >= 128 else raw_hid
    return d_hid_c if str(mlp_mode) == "real_iso_param" else (2 * d_hid_c)


class _RealQuadKerrMLP(nn.Module):
    """Real-quadrature `O(2 d_c)` Stiefel MLP mirroring `blocks.*.mlp.{stiefel_up_real,w_down_real,kerr_thresh}`."""

    def __init__(self, d_c: int, d_hid_r: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.frame_scale = math.sqrt(float(d_hid_r) / float(max(1, 2 * int(d_c))))
        self.stiefel_up_real = nn.Parameter(torch.empty((int(d_hid_r), 2 * int(d_c)), dtype=dtype))
        self.w_down_real = nn.Parameter(torch.zeros((2 * int(d_c), int(d_hid_r)), dtype=dtype))
        self.kerr_thresh = nn.Parameter(torch.zeros((int(d_hid_r),), dtype=torch.float32))

    def forward(self, h_mlp: Tensor) -> Tensor:
        dt = h_mlp.dtype
        w_up = (self.stiefel_up_real.float() * self.frame_scale).to(dt)
        z_r = torch.matmul(h_mlp, w_up.transpose(-1, -2))
        y_r = quad_kerr_torch(z_r, self.kerr_thresh, dt)
        return torch.matmul(y_r, self.w_down_real.to(dt).transpose(-1, -2))


class _BigramReadIn(nn.Module):
    """Zero-FLOP `<BOS>`-isolated `BigramPhaseLift` module matching `read_in.bigram_readin.*`."""

    def __init__(self, bigram_buckets: int, bigram_phases: int, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        n_ph_bi = min(int(bigram_phases), int(d_c))
        self.bigram_buckets = int(bigram_buckets)
        self.n_ph_bi = int(n_ph_bi)
        self.phase_table = _PhaseTable(int(bigram_buckets), int(n_ph_bi))
        self.lift_proj = _ComplexParamLinear(int(n_ph_bi), int(d_c), dtype)
        self.bigram_lambda = nn.Parameter(torch.tensor(WAVE123_CUDA_BIGRAM_LAMBDA_INIT, dtype=torch.float32))


class Wave123CudaBlock(Wave114CudaBlock):
    """Wave 123 CUDA block supporting complex or real-quadrature `O(2 d_c)` Stiefel MLP."""

    def __init__(self, w123_cfg: Wave123CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__(w123_cfg.base, has_wy=has_wy, has_ve=has_ve)
        self.mlp_mode = str(w123_cfg.mlp_mode)
        if self.mlp_mode != "complex":
            w110 = w123_cfg.base.base.base
            dt = torch.bfloat16 if bool(w110.bfloat16_weights) else torch.float32
            d_hid_r = _resolve_w123_cuda_mlp_real_dim(int(w110.d_c), float(w110.mlp_expansion), self.mlp_mode)
            self.mlp = _RealQuadKerrMLP(int(w110.d_c), d_hid_r, dt)

    def apply_mlp(self, x: Tensor, resid_scale: float) -> Tensor:
        """Apply either complex `QuadKerr` or real-quadrature `O(2 d_c)` MLP residual."""
        h_mlp = complex_rms_norm_torch(x)
        if self.mlp_mode != "complex":
            return x + float(resid_scale) * self.mlp(h_mlp)
        mlp = self.mlp
        z_ri = packed_complex_linear_torch(h_mlp, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
        y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, x.dtype)
        return x + float(resid_scale) * packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        if self.mlp_mode == "complex":
            return super().forward(x_ri, x0_ri, attn_aux, meta)
        # Reuse Wave114 attention/WY/entangler by swapping only the final MLP step cleanly.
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
        from qdlblocks.kernels.wave110_triton_quartic_born_attn import TritonQuarticBornConfig, triton_quartic_born_attn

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
        return self.apply_mlp(x, resid_scale)


def _compute_bigram_hash_idx_torch(
    idx_l: Tensor, doc_ids: Tensor, bigram_buckets: int, prev_tok_carry: tuple[Tensor, Tensor] | None = None
) -> tuple[Tensor, Tensor]:
    """Overflow-free `int32` bigram hash bit-exact with JAX `_compute_bigram_hash_idx_jax`."""
    idx_i32 = idx_l.to(torch.int32)
    if prev_tok_carry is not None:
        prev_tok0, prev_doc0 = prev_tok_carry
        prev_tok = torch.cat((prev_tok0.to(torch.int32), idx_i32[:, :-1]), dim=1)
        same_doc = torch.cat((doc_ids[:, :1] == prev_doc0, doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
    else:
        prev_tok = torch.cat((torch.zeros_like(idx_i32[:, :1]), idx_i32[:, :-1]), dim=1)
        same_doc = torch.cat(
            (torch.zeros((idx_i32.size(0), 1), device=idx_i32.device, dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]),
            dim=1,
        )
    mod_n = int(bigram_buckets) - 1
    raw_h = torch.bitwise_xor(prev_tok * WAVE123_CUDA_BIGRAM_HASH_P1, idx_i32 * WAVE123_CUDA_BIGRAM_HASH_P2)
    h_bi = torch.where(same_doc, torch.remainder(raw_h, mod_n) + 1, torch.zeros_like(idx_i32))
    return h_bi.to(torch.long), same_doc


class Wave123CudaQuantumGPT(Wave114CudaQuantumGPT):
    """Complete Wave 123 PyTorch CUDA LM supporting `mlp_mode` & `BigramPhaseLift`."""

    def __init__(self, w123_cfg: Wave123CudaModelConfig) -> None:
        super().__init__(w123_cfg.base)
        self.w123_cfg = w123_cfg
        w110 = w123_cfg.base.base.base
        n_l, n_ve = int(w110.num_layers), int(w110.num_ve_banks)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))
        self.blocks = nn.ModuleDict(
            {str(i): Wave123CudaBlock(w123_cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )
        if int(w123_cfg.bigram_buckets) > 0:
            dt = torch.bfloat16 if bool(w110.bfloat16_weights) else torch.float32
            self.read_in.add_module(
                "bigram_readin",
                _BigramReadIn(int(w123_cfg.bigram_buckets), int(w123_cfg.bigram_phases), int(w110.d_c), dt),
            )

    def _readin_forward(self, idx: Tensor, doc_ids: Tensor, use_ste: bool) -> Tensor:
        x_ri = self._readin_pre_norm(idx, doc_ids, use_ste, prev_carry=None)
        return complex_rms_norm_torch(x_ri)

    def _readin_pre_norm(
        self, idx: Tensor, doc_ids: Tensor, use_ste: bool, prev_carry: tuple[Tensor, Tensor, Tensor] | None = None
    ) -> Tensor:
        fr = self.read_in.fat_readin
        dt = fr.lift_proj.weight_re.dtype
        n_ph = fr.phase_table.phase_fp32.size(-1)
        p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
        ph_tbl = int8_phase_ste_torch(fr.phase_table.phase_fp32) if use_ste else fr.phase_table.phase_fp32
        phi = ph_tbl[idx]
        cs = torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt)
        x_ri = fr.lift_proj(cs)

        if hasattr(self.read_in, "bigram_readin"):
            br = self.read_in.bigram_readin
            bi_prev = (prev_carry[1], prev_carry[2]) if prev_carry is not None else None
            h_bi, same_doc = _compute_bigram_hash_idx_torch(idx, doc_ids, int(br.bigram_buckets), prev_tok_carry=bi_prev)
            bi_tbl = int8_phase_ste_torch(br.phase_table.phase_fp32) if use_ste else br.phase_table.phase_fp32
            phi_bi = bi_tbl[h_bi]
            bi_scale = 1.0 / math.sqrt(float(max(1, int(br.n_ph_bi))))
            cs_bi = torch.cat((torch.cos(phi_bi) * bi_scale, torch.sin(phi_bi) * bi_scale), dim=-1).to(dt)
            bi_vec = br.lift_proj(cs_bi)
            bi_gate = (br.bigram_lambda.float() * same_doc.unsqueeze(-1).float()).to(dt)
            x_ri = x_ri + bi_gate * bi_vec

        smear_ch = min(16, 2 * int(self.cfg.d_c))
        if prev_carry is not None:
            prev_ri, _, prev_doc = prev_carry
            x_prev = torch.cat((prev_ri.to(dt), x_ri[:, :-1]), dim=1)
            same_d = torch.cat((doc_ids[:, :1] == prev_doc, doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
            g_raw = fr.smear_gate(x_ri[:, :, :smear_ch].to(fr.smear_gate.weight.dtype))
            g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw) * same_d.unsqueeze(-1).float()
            x_ri = x_ri + g_rat.to(dt) * x_prev
        elif idx.size(1) > 1:
            g_raw = fr.smear_gate(x_ri[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
            g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
            g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
            x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_rat.to(dt) * x_ri[:, :-1]), dim=1)
        return x_ri


def _extract_w123_cfg_dicts(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], str, str, int, int]:
    mlp_mode = str(raw_cfg.get("mlp_mode", "complex"))
    bi_buckets = int(raw_cfg.get("bigram_buckets", 0))
    bi_phases = int(raw_cfg.get("bigram_phases", 256))
    cur = dict(raw_cfg["base"]) if ("mlp_mode" in raw_cfg and isinstance(raw_cfg.get("base"), dict)) else dict(raw_cfg)
    gate_mode = str(cur.get("gate_mode", "legacy"))
    w112_raw = dict(cur["base"]) if ("gate_mode" in cur and isinstance(cur.get("base"), dict)) else cur
    return w112_raw, gate_mode, mlp_mode, bi_buckets, bi_phases


def load_wave123_cuda_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cuda",
    fp32: bool = False,
    use_triton: bool = True,
    grad_checkpoint: bool = False,
) -> tuple[Wave123CudaQuantumGPT, dict[str, Any]]:
    """Load any Wave 110–123 `.pt` checkpoint into `Wave123CudaQuantumGPT` (`strict=True`, `5` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    raw_cfg = dict(blob.get("cfg", {}))
    w112_raw, gate_mode, mlp_mode, bi_buckets, bi_phases = _extract_w123_cfg_dicts(raw_cfg)
    b109, skip_mode, ent_mode, wy_mode = _extract_w112_base_cfg_dicts(w112_raw)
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
    w123_cfg = Wave123CudaModelConfig(
        base=Wave114CudaModelConfig(
            base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode=ent_mode, wy_mode=wy_mode),
            gate_mode=gate_mode,
        ),
        mlp_mode=mlp_mode,
        bigram_buckets=bi_buckets,
        bigram_phases=bi_phases,
    )
    dev = torch.device(device)
    model = Wave123CudaQuantumGPT(w123_cfg).to(dev)
    load_sd = {k: v for k, v in sd.items() if (not k.startswith("mtp_unitary.")) and k != "readout.aux_slot_to_tok"}
    if fp32:
        load_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in load_sd.items()}
    model.load_state_dict(load_sd, strict=True)
    meta = {
        "ckpt_path": str(ckpt_path),
        "arch": str(blob.get("arch", "")),
        "d_c": d_c,
        "n_heads": int(w110_cfg.n_heads),
        "num_layers": int(w110_cfg.num_layers),
        "num_ve_banks": int(w110_cfg.num_ve_banks),
        "skip_mode": skip_mode,
        "entangler_mode": ent_mode,
        "wy_mode": wy_mode,
        "gate_mode": gate_mode,
        "mlp_mode": mlp_mode,
        "bigram_buckets": bi_buckets,
        "bigram_phases": bi_phases,
    }
    return model, meta


@torch.no_grad()
def _forward_block_w123_carry(
    blk: Wave123CudaBlock,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux_in: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    carry: dict[str, Any],
    meta: tuple[int, int, int, float, int, bool],
) -> Tensor:
    """Forward one `Wave123CudaBlock` with KV, half-key-shift, Compact-WY carry & real/complex MLP (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, window_size, keep_len, resid_scale, q_chunk, use_wy_carry = meta
    bsz, seq_t, _ = x_ri.shape
    d_c, n_h, d_h, dt = blk.d_c, blk.n_heads, blk.d_h, x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = complex_rms_norm_torch(x)
    qkv_ri = blk.qkv_proj(h)
    qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
    qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
    q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
    q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

    if ve_ri is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
        vg_w = (blk.ve_gate.weight.float() * blk._gate_scale(blk.ve_gate.weight)).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        s0, s1 = blk.sa_lambdas[0].to(dt), blk.sa_lambdas[1].to(dt)
        v_re = s0 * v_re + s1 * (ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
        v_im = s0 * v_im + s1 * (ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

    q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
    k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
    v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
    q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
    k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d

    if window_size == 0:
        next_ku_r, next_ku_i = k_re[:, :, -1:, :].detach(), k_im[:, :, -1:, :].detach()
        if keep_len > 0:
            kr_ext, ki_ext = apply_half_key_shift_torch(
                torch.cat((carry["k_unshift_re"][l_idx], k_re), dim=2),
                torch.cat((carry["k_unshift_im"][l_idx], k_im), dim=2),
                torch.cat((prev_doc_eff, doc_ids), dim=1),
            )
            k_re, k_im = kr_ext[:, :, 1:, :], ki_ext[:, :, 1:, :]
        elif seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)
        carry["k_unshift_re"][l_idx] = next_ku_r
        carry["k_unshift_im"][l_idx] = next_ku_i

    qk_scale = float(d_h) ** 0.25
    q_re, q_im = q_re * qk_scale, q_im * qk_scale
    k_re, k_im = k_re * qk_scale, k_im * qk_scale
    vr = blk.vac_raw.float()
    vac_floor = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    gamma_h = (blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()) if blk.attn_gamma_raw is not None else None

    if keep_len > 0:
        k_re_f = torch.cat((carry["kv_k_re"][l_idx], k_re), dim=2)
        k_im_f = torch.cat((carry["kv_k_im"][l_idx], k_im), dim=2)
        v_re_f = torch.cat((carry["kv_v_re"][l_idx], v_re), dim=2)
        v_im_f = torch.cat((carry["kv_v_im"][l_idx], v_im), dim=2)
        doc_f = torch.cat((carry["kv_docs"][l_idx], doc_ids), dim=1)
        o_re, o_im = kv_cached_quartic_born_attn_torch(
            (q_re, q_im), (k_re_f, k_im_f), (v_re_f, v_im_f), (doc_ids, doc_f, vac_floor, gamma_h),
            (int(window_size), W110_TRITON_BORN_EPS, int(q_chunk)),
        )
        carry["kv_k_re"][l_idx] = k_re_f[:, :, -keep_len:, :].detach()
        carry["kv_k_im"][l_idx] = k_im_f[:, :, -keep_len:, :].detach()
        carry["kv_v_re"][l_idx] = v_re_f[:, :, -keep_len:, :].detach()
        carry["kv_v_im"][l_idx] = v_im_f[:, :, -keep_len:, :].detach()
        carry["kv_docs"][l_idx] = doc_f[:, -keep_len:].detach()
    else:
        o_re, o_im = kv_cached_quartic_born_attn_torch(
            (q_re, q_im), (k_re, k_im), (v_re, v_im), (doc_ids, doc_ids, vac_floor, gamma_h),
            (int(window_size), W110_TRITON_BORN_EPS, int(q_chunk)),
        )

    vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
    ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
    xsa_r = blk.xsa_raw.float()
    xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
    o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
    o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

    ag_w = (blk.attn_gate.weight.float() * blk._gate_scale(blk.attn_gate.weight)).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)), dim=-1)
    x = x + float(resid_scale) * blk.out_proj(o_ri)
    x = _apply_compact_wy_w112_carry(blk, x, doc_ids, carry, (l_idx, use_wy_carry))
    x = blk._apply_entangler_w112(x, resid_scale)
    return blk.apply_mlp(x, resid_scale)


@torch.no_grad()
def evaluate_wave123_official_10m_p4_carry(
    model: Wave123CudaQuantumGPT,
    val_path: Path,
    eval_dims: tuple[int, int, int],
    p4_cfg: Wave112P4CarryConfig,
    precomputed_ro: dict[str, Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate Wave 123 Official `10,485,760` FineWeb Shard-0 under `P4` continuous carry (`5` args <= 8)."""
    from scripts.eval_wave110_cuda import W110_CUDA_EVAL_PPL_CAP, _compute_a2s2_top1_hits_chunked

    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    b_streams = max(1, int(batch_size))
    dt = model.readout.w_root.dtype
    ro_pre = precomputed_ro if precomputed_ro is not None else model.readout.prepare_step_weights(dt, use_ste=False)
    win_sched = resolve_w110_window_schedule(model.cfg.num_layers, model.cfg.window_size, model.cfg.window_pattern)
    d_h = int(model.cfg.d_c) // int(model.cfg.n_heads)

    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_tok_avail = min(total_tokens - 1, max_eval_tokens)
        n_chunks = n_tok_avail // (b_streams * seq_len)
        stream_len = n_chunks * seq_len
        n_eval_tok = b_streams * stream_len
        tokens_1d = np.asarray(opened[: n_eval_tok + 1], dtype=np.int64)
        carry = init_wave112_p4_carry_state(model, b_streams, p4_cfg)
        carry["prev_tok_last"] = torch.zeros((b_streams, 1), device=dev, dtype=torch.int32)

        total_nll, total_top1, total_toks = 0.0, 0, 0
        t0 = time.perf_counter()
        for c_idx in range(n_chunks):
            off = c_idx * seq_len
            xs_np = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_streams)], axis=0)
            ys_np = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_streams)], axis=0)
            xb = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            yb = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            rope_off = resolve_w112_p4_rope_offset(c_idx, seq_len, int(model.cfg.max_seq_len), p4_cfg)
            doc_local = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1)
            doc_ids = doc_local + carry["doc_offset"]
            prev_doc_eff = carry["prev_doc_last"] if p4_cfg.use_kv_carry else (doc_ids[:, :1] - 1)
            prev_c = (carry["prev_readin_last"], carry["prev_tok_last"], carry["prev_doc_last"]) if p4_cfg.use_kv_carry else None
            x_pre = model._readin_pre_norm(xb, doc_ids, False, prev_carry=prev_c)
            x0 = complex_rms_norm_torch(x_pre)
            ves = [model._ve_forward(model.ve_banks[str(i)], xb, use_ste=False) for i in range(len(model.ve_banks))]
            cos_4d, sin_4d = compute_half_rope_f64_torch(d_h, int(xb.size(1)), rope_off, float(model.cfg.rope_base), (dev, x0.dtype))

            x0_f = x0.float()
            x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
            x, n_tot, n_half, enc_states = x0, int(model.cfg.num_layers), int(model.cfg.num_layers) // 2, []
            use_su2 = str(model.cfg.skip_mode) == "su2_cayley" and model.su2_skip_t is not None and model.su2_skip_p is not None
            for l_i in range(n_tot):
                if l_i >= n_half and enc_states:
                    enc_x = enc_states.pop()
                    dec_i = l_i - n_half
                    if use_su2:
                        assert model.su2_skip_t is not None and model.su2_skip_p is not None
                        x = apply_su2_cayley_mirror_skip_torch(x, enc_x, model.su2_skip_t[dec_i], model.su2_skip_p[dec_i], model.cfg.n_heads)
                    else:
                        x = x + rational_sigmoid_01_torch(model.skip_weights[dec_i]).to(x0.dtype) * enc_x
                x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[l_i])
                ve_l = ves[l_i] if l_i < len(ves) else (ves[n_tot - 1 - l_i] if (n_tot - 1 - l_i) < len(ves) else None)
                win_l = win_sched[l_i]
                keep_len = resolve_w112_p4_kv_carry_len(win_l, p4_cfg)
                blk = model.blocks[str(l_i)]
                x = _forward_block_w123_carry(
                    blk, x, x0, (cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_l), carry,
                    (l_i, win_l, keep_len, float(model.cfg.resid_scale), int(p4_cfg.q_chunk), bool(p4_cfg.use_wy_carry)),
                )
                if l_i < n_half:
                    enc_states.append(x)

            carry["prev_readin_last"] = x_pre[:, -1:, :].detach()
            carry["prev_tok_last"] = xb[:, -1:].to(torch.int32).detach()
            carry["prev_doc_last"] = doc_ids[:, -1:].detach()
            carry["doc_offset"] = doc_ids[:, -1:].detach()

            h_ri = complex_rms_norm_torch(x)
            hf = h_ri.float()
            xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
            loss_ar, ro_h, ctrl_pair = model.readout.forward_loss(xc_norm, yb, eval_mode=True, precomputed_ro=ro_pre)
            n_valid = int(((yb >= 0) & (yb < v_eff)).sum().item())
            total_nll += float(loss_ar.item()) * float(max(1, n_valid))
            total_top1 += _compute_a2s2_top1_hits_chunked(model, xc_norm, ctrl_pair, yb, ro_h)
            total_toks += n_valid
            if (c_idx + 1) % W112_P4_PROGRESS_EVERY_CHUNKS == 0 or (c_idx + 1) == n_chunks:
                dt_now = max(1.0e-6, time.perf_counter() - t0)
                print(
                    f"  [W123 P4 {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] chunk {c_idx+1}/{n_chunks} "
                    f"({total_toks/1e6:.2f}M tok) | running_CE={total_nll/max(1, total_toks):.6f} | {total_toks/dt_now:.0f} tok/s",
                    flush=True,
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_s = max(1.0e-6, time.perf_counter() - t0)

    ce = total_nll / float(max(1, total_toks))
    return {
        "eval_mode": str(p4_cfg.eval_mode),
        "rope_offset_mode": str(p4_cfg.rope_offset_mode),
        "batch_streams": int(b_streams),
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(total_top1) / float(max(1, total_toks)), 4),
        "tokens": int(total_toks),
        "wall_s": round(dt_s, 3),
        "tok_per_s": round(float(total_toks) / dt_s, 1),
        "training_shards_read": int(len(spy.violations)),
    }


__all__ = [
    "WAVE123_CUDA_BIGRAM_HASH_P1",
    "WAVE123_CUDA_BIGRAM_HASH_P2",
    "WAVE123_CUDA_BIGRAM_LAMBDA_INIT",
    "WAVE123_CUDA_VALID_MLP_MODES",
    "Wave123CudaBlock",
    "Wave123CudaModelConfig",
    "Wave123CudaQuantumGPT",
    "evaluate_wave123_official_10m_p4_carry",
    "load_wave123_cuda_checkpoint",
]
