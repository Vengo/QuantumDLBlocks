r"""Wave 126 Pure-Quantum PyTorch CUDA Mirror: `B1-poly` + Direct Real `8xVE` + `<BOS>` `TrigramPhaseLift`.

When to Use This Building Block:
- Certify Wave 126 Phase-2 `.pt` checkpoints (`W126-QT3-Fast` and `W126-QT3-Sparse`) locally on RTX 5060 Ti
  across Official `10,485,760`-token FineWeb Shard-0 (`carry_kv_wy / continuous` + `baseline`), `Rep64K`,
  and exact `INT8_DELTA == 0.0` (covering `fat_readin`, `bigram_readin`, `trigram_readin`, and all `8` `ve_banks`).

Why It Was Built & Provenance (`Wave 126` / `EXPERIMENT_PLAN_145.md` / Rule 4 & Rule 6):
- Composes frozen Wave 110–125 CUDA primitives (`Wave125CudaBlock`, `_Wave125RealCompactWY`,
  `wave125_torch_b1poly_kv_cached_attention`) cleanly without mutating any legacy wave file.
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
    _open_token_source,
    _TrainingShardReadSpy,
    compute_half_rope_f64_torch,
    resolve_w112_p4_kv_carry_len,
    resolve_w112_p4_rope_offset,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_NORM_EPS,
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    apply_su2_cayley_mirror_skip_torch,
    complex_rms_norm_torch,
    psi0_highway_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    Wave112CudaModelConfig,
    _extract_w112_base_cfg_dicts,
)
from qdlblocks.models.wave114_cuda_quantum_gpt import Wave114CudaModelConfig
from qdlblocks.models.wave123_cuda_quantum_gpt import (
    Wave123CudaModelConfig,
    Wave123CudaQuantumGPT,
    _extract_w123_cfg_dicts,
)
from qdlblocks.models.wave124_cuda_quantum_gpt import (
    WAVE124_CUDA_PPL_CAP,
    Wave124CudaModelConfig,
)
from qdlblocks.models.wave125_cuda_quantum_gpt import (
    WAVE125_CUDA_B1POLY_VAC_SCALE,
    WAVE125_CUDA_DEFAULT_WY_CHUNK,
    Wave125CudaBlock,
    Wave125CudaModelConfig,
    _apply_real_half_key_shift_torch,
    _apply_real_rope_torch,
    _real_unit_norm_torch,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    WAVE125_B1POLY_EPS,
    wave125_torch_b1poly_kv_cached_attention,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_145.md Section 3 & wave126_fast_sparse_model.py
# ==============================================================================
WAVE126_CUDA_TRIGRAM_HASH_P1: int = 26544357
WAVE126_CUDA_TRIGRAM_HASH_P2: int = 31337
WAVE126_CUDA_TRIGRAM_HASH_P3: int = 19391
WAVE126_CUDA_TRIGRAM_LAMBDA_INIT: float = 0.08


@dataclass(frozen=True)
class Wave126CudaModelConfig:
    """Wave 126 PyTorch CUDA model config composing `Wave125CudaModelConfig` (`4` fields <= 8)."""

    base: Wave125CudaModelConfig = Wave125CudaModelConfig()
    real_ve_direct: bool = True
    trigram_buckets: int = 0
    trigram_phases: int = 128


class _Wave126PhaseTable(nn.Module):
    """Minimal equatorial phase table container matching `*.phase_table.phase_fp32`."""

    def __init__(self, num_rows: int, num_phases: int) -> None:
        super().__init__()
        self.phase_fp32 = nn.Parameter(torch.zeros((int(num_rows), int(num_phases)), dtype=torch.float32))


class _Wave126RealVEBank(nn.Module):
    """Direct real `O(d_attn, 2*ve_ph)` VE bank mirroring `ve_banks.{i}.{phase_table,lift_proj_real}`."""

    def __init__(self, vocab_size: int, ve_phases: int, d_attn: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.ve_phases = int(ve_phases)
        self.phase_table = _Wave126PhaseTable(int(vocab_size), int(ve_phases))
        self.lift_proj_real = nn.Parameter(torch.empty((int(d_attn), 2 * int(ve_phases)), dtype=dtype))

    def forward(self, idx: Tensor) -> Tensor:
        dt = self.lift_proj_real.dtype
        sc = 1.0 / math.sqrt(float(max(1, self.ve_phases)))
        phi = self.phase_table.phase_fp32[idx]
        cs = torch.cat((torch.cos(phi) * sc, torch.sin(phi) * sc), dim=-1).to(dt)
        return torch.matmul(cs, self.lift_proj_real.to(dt).transpose(-1, -2))


class _Wave126TrigramPhaseLift(nn.Module):
    """`<BOS>`-isolated TrigramPhaseLift mirroring `read_in.trigram_readin.*`."""

    def __init__(self, num_buckets: int, num_phases: int, d_ri: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.num_phases = int(num_phases)
        self.phase_table = _Wave126PhaseTable(self.num_buckets, self.num_phases)
        self.lift_proj_real = nn.Parameter(torch.empty((int(d_ri), 2 * self.num_phases), dtype=dtype))
        self.trigram_lambda = nn.Parameter(torch.tensor(WAVE126_CUDA_TRIGRAM_LAMBDA_INIT, dtype=torch.float32))

    def forward(
        self, idx: Tensor, doc_ids: Tensor, prev_carry2: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        bsz, seq_t = idx.shape
        dt = self.lift_proj_real.dtype
        idx_i64 = idx.to(torch.int64)
        if prev_carry2 is not None:
            p_tok2, p_doc2 = prev_carry2
            ext_tok = torch.cat((p_tok2.to(torch.int64), idx_i64), dim=1)
            ext_doc = torch.cat((p_doc2.to(torch.int32), doc_ids.to(torch.int32)), dim=1)
            t_m2, t_m1 = ext_tok[:, :-2], ext_tok[:, 1:-1]
            same_1 = ext_doc[:, 2:] == ext_doc[:, 1:-1]
            same_2 = ext_doc[:, 2:] == ext_doc[:, :-2]
            same_d = same_1 & same_2
        else:
            if seq_t < 3:
                return torch.zeros((bsz, seq_t, int(self.lift_proj_real.size(0))), device=idx.device, dtype=dt)
            z2 = torch.zeros((bsz, 2), device=idx.device, dtype=torch.int64)
            z1 = torch.zeros((bsz, 1), device=idx.device, dtype=torch.int64)
            t_m2 = torch.cat((z2, idx_i64[:, :-2]), dim=1)
            t_m1 = torch.cat((z1, idx_i64[:, :-1]), dim=1)
            f1 = torch.zeros((bsz, 1), device=idx.device, dtype=torch.bool)
            f2 = torch.zeros((bsz, 2), device=idx.device, dtype=torch.bool)
            same_1 = torch.cat((f1, doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
            same_2 = torch.cat((f2, doc_ids[:, 2:] == doc_ids[:, :-2]), dim=1)
            same_d = same_1 & same_2
        mod_n = max(1, self.num_buckets - 1)
        # Match JAX int32 wraparound arithmetic identically via int32 cast!
        raw_h = (
            (t_m2.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P1)
            ^ (t_m1.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P2)
            ^ (idx_i64.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P3)
        )
        h_tri = torch.where(same_d, torch.remainder(torch.abs(raw_h.to(torch.int64)), mod_n) + 1, torch.zeros_like(idx_i64))
        phi = self.phase_table.phase_fp32[h_tri]
        sc = 1.0 / math.sqrt(float(max(1, self.num_phases)))
        cs = torch.cat((torch.cos(phi) * sc, torch.sin(phi) * sc), dim=-1).to(dt)
        vec = torch.matmul(cs, self.lift_proj_real.to(dt).transpose(-1, -2))
        return (self.trigram_lambda.float() * same_d.unsqueeze(-1).float()).to(dt) * vec


class Wave126CudaQuantumGPT(Wave123CudaQuantumGPT):
    """PyTorch CUDA mirror of `Wave126JaxModelConfig` (`B1-poly` + direct real `8xVE` + optional Trigram)."""

    def __init__(self, w126_cfg: Wave126CudaModelConfig) -> None:
        super().__init__(w126_cfg.base.base.base)
        self.w126_cfg = w126_cfg
        self.w125_cfg = w126_cfg.base
        w124 = self.w125_cfg.base
        w110 = self.cfg
        dt = torch.bfloat16 if bool(w110.bfloat16_weights) else torch.float32

        if bool(w126_cfg.real_ve_direct):
            ve_ph = min(int(w110.ve_num_phases), int(w110.d_c))
            self.ve_banks = nn.ModuleDict(
                {str(i): _Wave126RealVEBank(int(w110.readout_cfg.vocab_pad), ve_ph, int(w124.attn_real_dim), dt) for i in range(int(w110.num_ve_banks))}
            )

        if int(w126_cfg.trigram_buckets) > 0:
            self.read_in.trigram_readin = _Wave126TrigramPhaseLift(
                int(w126_cfg.trigram_buckets), int(w126_cfg.trigram_phases), 2 * int(w110.d_c), dt
            )

        wy_set = set(resolve_w110_compact_wy_layers(w110.num_layers))
        n_ve = int(w110.num_ve_banks)
        blocks_d: dict[str, nn.Module] = {}
        for l_i in range(w110.num_layers):
            has_ve = (l_i < n_ve) or ((w110.num_layers - 1 - l_i) < n_ve)
            blk = Wave125CudaBlock(self.w125_cfg, has_wy=(l_i in wy_set), has_ve=has_ve)
            if bool(w126_cfg.real_ve_direct):
                blk.register_parameter("ve_proj_real", None)
            blocks_d[str(l_i)] = blk
        self.blocks = nn.ModuleDict(blocks_d)

    def _ve_w126_forward(self, bank: nn.Module, idx: Tensor) -> Tensor:
        if isinstance(bank, _Wave126RealVEBank):
            return bank(idx)
        return self._ve_forward(bank, idx, use_ste=False)

    def _readin_w126_full(
        self, idx: Tensor, doc_ids: Tensor, prev_carry: tuple[Tensor, Tensor, Tensor] | None = None, prev_carry2: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        x_pre = self._readin_pre_norm(idx, doc_ids, False, prev_carry=prev_carry)
        x0 = complex_rms_norm_torch(x_pre)
        if hasattr(self.read_in, "trigram_readin"):
            x0 = complex_rms_norm_torch(x0 + self.read_in.trigram_readin(idx, doc_ids, prev_carry2=prev_carry2))
        return x0, x_pre

    def _forward_block_w126_baseline(
        self, blk: Wave125CudaBlock, x: Tensor, x0: Tensor, aux: tuple[Tensor, Tensor, Tensor, Tensor | None], win_l: int, resid_scale: float
    ) -> Tensor:
        cos_4d, sin_4d, doc_ids, ve_l = aux
        if not bool(self.w126_cfg.real_ve_direct):
            return blk(x, x0, cos_4d, sin_4d, doc_ids, ve_l, win_l, resid_scale)
        bsz, seq_t, _ = x.shape
        dt = x.dtype
        bl = blk.block_lambdas.to(dt)
        x_m = bl[0] * x + bl[1] * x0
        h = complex_rms_norm_torch(x_m)
        qkv = torch.matmul(h, blk.qkv_proj_real.to(dt).reshape(3 * blk.d_attn, blk.d_ri).transpose(-1, -2)).reshape(bsz, seq_t, 3, blk.n_h, blk.d_real)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if ve_l is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
            ve_b = ve_l.to(dt).reshape(bsz, seq_t, blk.n_h, blk.d_real)
            vg_w = (blk.ve_gate.weight.float() * blk.g_scale).to(blk.ve_gate.weight.dtype)
            vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
            v = blk.sa_lambdas[0].to(dt) * v + blk.sa_lambdas[1].to(dt) * (ve_b * vg)
        q = _apply_real_rope_torch(_real_unit_norm_torch(q.transpose(1, 2)), cos_4d, sin_4d)
        k = _apply_real_rope_torch(_real_unit_norm_torch(k.transpose(1, 2)), cos_4d, sin_4d)
        v = v.transpose(1, 2)
        if win_l == 0 and seq_t > 1:
            k = _apply_real_half_key_shift_torch(k, doc_ids)
        vr = blk.vac_raw.float()
        vac_f = W110_CUDA_NORM_EPS + blk.vac_scale * (vr * vr / (1.0 + vr * vr))
        gam = blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()
        o = wave125_torch_b1poly_kv_cached_attention(q, k, v, (doc_ids, doc_ids, vac_f, gam), (int(win_l), WAVE125_B1POLY_EPS, 256))
        vn = _real_unit_norm_torch(v)
        ov = (o.float() * vn.float()).sum(dim=-1, keepdim=True)
        xr = blk.xsa_raw.float()
        xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, blk.n_h, 1, 1)
        o = (o.float() - xa * ov * vn.float()).to(dt)
        ag_w = (blk.attn_gate.weight.float() * blk.g_scale).to(blk.attn_gate.weight.dtype)
        ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        x_m = x_m + resid_scale * torch.matmul((o.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_attn), blk.out_proj_real.to(dt).transpose(-1, -2))
        if blk.compact_wy_real is not None:
            x_m, _ = blk.compact_wy_real(x_m, doc_ids, seed_carry=None)
        return x_m + resid_scale * blk.mlp(complex_rms_norm_torch(x_m))

    def forward_features(self, tokens: Tensor, eval_mode: bool = True) -> tuple[Tensor, Tensor]:
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        doc_ids = torch.cumsum((idx == int(self.cfg.bos_token_id)).to(torch.int32), dim=1)
        x0, _ = self._readin_w126_full(idx, doc_ids)
        dt = x0.dtype
        ves = [self._ve_w126_forward(self.ve_banks[str(i)], idx) for i in range(len(self.ve_banks))]
        d_rot = int(self.w125_cfg.base.attn_real_dim) // (2 * int(self.w125_cfg.base.attn_complex_heads))
        cos_4d, sin_4d = compute_half_rope_f64_torch(d_rot, int(idx.size(1)), 0, float(self.cfg.rope_base), (idx.device, dt))
        win_sched = resolve_w110_window_schedule(self.cfg.num_layers, self.cfg.window_size, self.cfg.window_pattern)
        x0_f = x0.float()
        x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        x, n_tot, n_half, enc_states = x0, self.cfg.num_layers, self.cfg.num_layers // 2, []
        use_su2 = str(self.cfg.skip_mode) == "su2_cayley" and self.su2_skip_t is not None and self.su2_skip_p is not None
        for l_i in range(n_tot):
            if l_i >= n_half and enc_states:
                enc_x = enc_states.pop()
                dec_i = l_i - n_half
                if use_su2:
                    assert self.su2_skip_t is not None and self.su2_skip_p is not None
                    x = apply_su2_cayley_mirror_skip_torch(x, enc_x, self.su2_skip_t[dec_i], self.su2_skip_p[dec_i], self.cfg.n_heads)
                else:
                    x = x + rational_sigmoid_01_torch(self.skip_weights[dec_i]).to(dt) * enc_x
            x = psi0_highway_torch(x, x0_unit, self.psi0_highway.theta_x0[l_i])
            ve_l = ves[l_i] if l_i < len(ves) else (ves[n_tot - 1 - l_i] if (n_tot - 1 - l_i) < len(ves) else None)
            blk = self.blocks[str(l_i)]
            assert isinstance(blk, Wave125CudaBlock)
            x = self._forward_block_w126_baseline(blk, x, x0, (cos_4d, sin_4d, doc_ids, ve_l), win_sched[l_i], float(self.cfg.resid_scale))
            if l_i < n_half:
                enc_states.append(x)
        return complex_rms_norm_torch(x), doc_ids


def load_wave126_cuda_checkpoint(
    ckpt_path: Path | str, device: str = "cuda", fp32: bool = False
) -> tuple[Wave126CudaQuantumGPT, dict[str, Any]]:
    """Load Wave 126 `.pt` checkpoint cleanly into `Wave126CudaQuantumGPT` (`strict=True`, `3` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_raw = dict(blob.get("cfg", {}))
    sd_raw = dict(blob.get("state_dict", blob))
    w125_raw = dict(cfg_raw.get("base", cfg_raw))
    w124_raw = dict(w125_raw.get("base", w125_raw))
    w123_raw = dict(w124_raw.get("base", w124_raw))
    w112_raw, gate_mode, mlp_m, bi_b, bi_p = _extract_w123_cfg_dicts(w123_raw)
    b109, skip_mode, ent_m, wy_m = _extract_w112_base_cfg_dicts(w112_raw)
    rc_raw = dict(b109.get("readout_cfg", {}))
    ac_raw = dict(b109.get("attn_cfg", {}))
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
    w110_c = Wave110CudaModelConfig(
        d_c=d_c, n_heads=int(b109["n_heads"]), num_layers=int(b109["num_layers"]),
        mlp_expansion=float(b109.get("mlp_expansion", 3.0)), max_seq_len=int(b109.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(b109.get("bipartite_mat_dim", 0)), ve_num_phases=int(b109.get("ve_num_phases", 128)),
        num_ve_banks=int(b109.get("num_ve_banks", 8)), bos_token_id=int(b109.get("bos_token_id", 50_256)),
        rope_base=float(b109.get("rope_base", 4096.0)),
        resid_scale=float(b109.get("resid_scale", 1.0 / math.sqrt(2.0 * max(1, int(b109["num_layers"]))))),
        window_size=int(ac_raw.get("window_size", 512)), window_pattern=str(b109.get("window_pattern", "1:1")),
        attn_mode=str(ac_raw.get("attn_mode", "p2_p4")), bfloat16_weights=(not bool(fp32)),
        skip_mode=skip_mode, mtp_weight=0.0, use_triton_attn=False, readout_cfg=ro_cfg,
    )
    w125_c = Wave125CudaModelConfig(
        base=Wave124CudaModelConfig(
            base=Wave123CudaModelConfig(
                base=Wave114CudaModelConfig(base=Wave112CudaModelConfig(base=w110_c, entangler_mode=ent_m, wy_mode=wy_m), gate_mode=gate_mode),
                mlp_mode=mlp_m, bigram_buckets=bi_b, bigram_phases=bi_p,
            ),
            attn_kind=str(w124_raw.get("attn_kind", "b2_real_bottleneck")),
            attn_real_dim=int(w124_raw.get("attn_real_dim", 1024)),
            attn_complex_heads=int(w124_raw.get("attn_complex_heads", 8)),
            mlp_real_dim=int(w124_raw.get("mlp_real_dim", 6144)),
            wy_kind=str(w124_raw.get("wy_kind", "real_damped")),
        ),
        attn_score_kind=str(w125_raw.get("attn_score_kind", "b1_poly")),
        vac_scale=float(w125_raw.get("vac_scale", WAVE125_CUDA_B1POLY_VAC_SCALE)),
        wy_chunk_size=int(w125_raw.get("wy_chunk_size", WAVE125_CUDA_DEFAULT_WY_CHUNK)),
    )
    w126_c = Wave126CudaModelConfig(
        base=w125_c,
        real_ve_direct=bool(cfg_raw.get("real_ve_direct", True)),
        trigram_buckets=int(cfg_raw.get("trigram_buckets", 0)),
        trigram_phases=int(cfg_raw.get("trigram_phases", 128)),
    )
    model = Wave126CudaQuantumGPT(w126_c)
    model_sd = model.state_dict()
    sd_clean = {k: v for k, v in sd_raw.items() if k in model_sd}
    if fp32:
        sd_clean = {k: (v.float() if v.is_floating_point() else v) for k, v in sd_clean.items()}
    model.load_state_dict(sd_clean, strict=True)
    model = model.to(torch.device(device)).eval()
    meta = {
        "ckpt_path": str(ckpt_path), "arch": str(blob.get("arch", "wave126")),
        "num_layers": w110_c.num_layers, "d_c": w110_c.d_c, "attn_complex_heads": w125_c.base.attn_complex_heads,
        "mlp_real_dim": w125_c.base.mlp_real_dim, "vac_scale": w125_c.vac_scale, "wy_chunk_size": w125_c.wy_chunk_size,
        "bigram_buckets": bi_b, "bigram_phases": bi_p, "trigram_buckets": w126_c.trigram_buckets,
        "trigram_phases": w126_c.trigram_phases, "real_ve_direct": w126_c.real_ve_direct, "num_ve_banks": w110_c.num_ve_banks,
    }
    return model, meta


def _init_w126_carry_state(model: Wave126CudaQuantumGPT, b_streams: int, p4_cfg: Wave112P4CarryConfig) -> dict[str, Any]:
    dev = next(model.parameters()).device
    dt = model.readout.w_root.dtype
    n_l = int(model.cfg.num_layers)
    n_h = int(model.w125_cfg.base.attn_complex_heads)
    d_real = int(model.w125_cfg.base.attn_real_dim) // n_h
    d_ri = 2 * int(model.cfg.d_c)
    win_sched = resolve_w110_window_schedule(n_l, model.cfg.window_size, model.cfg.window_pattern)
    carry: dict[str, Any] = {
        "doc_offset": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_doc_last": torch.full((b_streams, 1), -1, device=dev, dtype=torch.int32),
        "prev_tok_last": torch.zeros((b_streams, 1), device=dev, dtype=torch.int32),
        "prev_doc_last2": torch.full((b_streams, 2), -1, device=dev, dtype=torch.int32),
        "prev_tok_last2": torch.zeros((b_streams, 2), device=dev, dtype=torch.int32),
        "prev_readin_last": torch.zeros((b_streams, 1, d_ri), device=dev, dtype=dt),
        "kv_k": {}, "kv_v": {}, "kv_docs": {}, "k_unshift": {}, "wy_s_real": {},
    }
    for l_i in range(n_l):
        keep_l = resolve_w112_p4_kv_carry_len(win_sched[l_i], p4_cfg)
        if keep_l > 0:
            carry["kv_k"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_real), device=dev, dtype=dt)
            carry["kv_v"][l_i] = torch.zeros((b_streams, n_h, keep_l, d_real), device=dev, dtype=dt)
            carry["kv_docs"][l_i] = torch.full((b_streams, keep_l), -1, device=dev, dtype=torch.int32)
        if win_sched[l_i] == 0:
            carry["k_unshift"][l_i] = torch.zeros((b_streams, n_h, 1, d_real), device=dev, dtype=dt)
        blk = model.blocks[str(l_i)]
        assert isinstance(blk, Wave125CudaBlock)
        if blk.compact_wy_real is not None:
            wy = blk.compact_wy_real
            carry["wy_s_real"][l_i] = (
                torch.eye(wy.d_wy_h, device=dev, dtype=dt).view(1, 1, wy.d_wy_h, wy.d_wy_h).expand(b_streams, wy.h_wy, wy.d_wy_h, wy.d_wy_h).clone()
            )
    return carry


def _forward_block_w126_carry(
    blk: Wave125CudaBlock,
    x_ri: Tensor,
    x0_ri: Tensor,
    aux_in: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    carry: dict[str, Any],
    meta: tuple[int, int, int, float, int, bool, bool],
) -> Tensor:
    """Forward one Wave 126 block with KV, half-key-shift, real WY carry, & direct real VE (`6` args <= 8)."""
    cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_ri = aux_in
    l_idx, win_l, keep_l, resid_scale, q_chunk, use_wy_carry, real_ve_direct = meta
    bsz, seq_t, _ = x_ri.shape
    dt = x_ri.dtype

    bl = blk.block_lambdas.to(dt)
    x = bl[0] * x_ri + bl[1] * x0_ri
    h = complex_rms_norm_torch(x)
    qkv = torch.matmul(h, blk.qkv_proj_real.to(dt).reshape(3 * blk.d_attn, blk.d_ri).transpose(-1, -2)).reshape(bsz, seq_t, 3, blk.n_h, blk.d_real)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    if ve_ri is not None and blk.ve_gate is not None and blk.sa_lambdas is not None:
        if real_ve_direct:
            ve_b = ve_ri.to(dt).reshape(bsz, seq_t, blk.n_h, blk.d_real)
        else:
            assert blk.ve_proj_real is not None
            ve_b = torch.matmul(ve_ri.to(dt), blk.ve_proj_real.to(dt).transpose(-1, -2)).reshape(bsz, seq_t, blk.n_h, blk.d_real)
        vg_w = (blk.ve_gate.weight.float() * blk.g_scale).to(blk.ve_gate.weight.dtype)
        vg = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
        v = blk.sa_lambdas[0].to(dt) * v + blk.sa_lambdas[1].to(dt) * (ve_b * vg)

    q = _apply_real_rope_torch(_real_unit_norm_torch(q.transpose(1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_torch(_real_unit_norm_torch(k.transpose(1, 2)), cos_4d, sin_4d)
    v = v.transpose(1, 2)
    if win_l == 0:
        next_ku = k[:, :, -1:, :].detach()
        if keep_l > 0:
            k_ext = _apply_real_half_key_shift_torch(torch.cat((carry["k_unshift"][l_idx], k), dim=2), torch.cat((prev_doc_eff, doc_ids), dim=1))
            k = k_ext[:, :, 1:, :]
        elif seq_t > 1:
            k = _apply_real_half_key_shift_torch(k, doc_ids)
        carry["k_unshift"][l_idx] = next_ku

    vr = blk.vac_raw.float()
    vac_f = W110_CUDA_NORM_EPS + blk.vac_scale * (vr * vr / (1.0 + vr * vr))
    gam = blk.attn_gamma_raw.float() * blk.attn_gamma_raw.float()
    if keep_l > 0:
        k_f = torch.cat((carry["kv_k"][l_idx], k), dim=2)
        v_f = torch.cat((carry["kv_v"][l_idx], v), dim=2)
        doc_f = torch.cat((carry["kv_docs"][l_idx], doc_ids), dim=1)
        carry["kv_k"][l_idx], carry["kv_v"][l_idx], carry["kv_docs"][l_idx] = k_f[:, :, -keep_l:, :].detach(), v_f[:, :, -keep_l:, :].detach(), doc_f[:, -keep_l:].detach()
    else:
        k_f, v_f, doc_f = k, v, doc_ids

    o = wave125_torch_b1poly_kv_cached_attention(q, k_f, v_f, (doc_ids, doc_f, vac_f, gam), (int(win_l), WAVE125_B1POLY_EPS, int(q_chunk)))
    vn = _real_unit_norm_torch(v)
    ov = (o.float() * vn.float()).sum(dim=-1, keepdim=True)
    xr = blk.xsa_raw.float()
    xa = (xr * torch.rsqrt(1.0 + xr * xr)).view(1, blk.n_h, 1, 1)
    o = (o.float() - xa * ov * vn.float()).to(dt)

    ag_w = (blk.attn_gate.weight.float() * blk.g_scale).to(blk.attn_gate.weight.dtype)
    ag = (2.0 * rational_sigmoid_01_torch(torch.matmul(h[..., : blk.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2)))).unsqueeze(-1).to(dt)
    x = x + resid_scale * torch.matmul((o.transpose(1, 2) * ag).reshape(bsz, seq_t, blk.d_attn), blk.out_proj_real.to(dt).transpose(-1, -2))
    if blk.compact_wy_real is not None:
        seed_c = (carry["wy_s_real"][l_idx], prev_doc_eff[:, 0]) if use_wy_carry else None
        x, s_end = blk.compact_wy_real(x, doc_ids, seed_carry=seed_c)
        if use_wy_carry:
            carry["wy_s_real"][l_idx] = s_end.detach()
    return x + resid_scale * blk.mlp(complex_rms_norm_torch(x))


@torch.no_grad()
def evaluate_wave126_official_10m_p4_carry(
    model: Wave126CudaQuantumGPT,
    val_path: Path,
    eval_dims: tuple[int, int, int],
    p4_cfg: Wave112P4CarryConfig,
    precomputed_ro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 with `P4` KV + real WY + Bigram + Trigram carry (`5` args)."""
    from scripts.eval_wave110_cuda import _compute_a2s2_top1_hits_chunked

    max_eval_tokens, batch_size, seq_len = int(eval_dims[0]), int(eval_dims[1]), int(eval_dims[2])
    dev = next(model.parameters()).device
    v_eff, b_streams = int(model.cfg.readout_cfg.vocab_size), max(1, int(batch_size))
    dt = model.readout.w_root.dtype
    ro_pre = precomputed_ro if precomputed_ro is not None else model.readout.prepare_step_weights(dt, use_ste=False)
    win_sched = resolve_w110_window_schedule(model.cfg.num_layers, model.cfg.window_size, model.cfg.window_pattern)
    d_rot = int(model.w125_cfg.base.attn_real_dim) // (2 * int(model.w125_cfg.base.attn_complex_heads))
    real_ve_direct = bool(model.w126_cfg.real_ve_direct)

    with _TrainingShardReadSpy() as spy:
        opened = _open_token_source(val_path)
        total_tokens = int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())
        n_chunks = min(total_tokens - 1, max_eval_tokens) // (b_streams * seq_len)
        stream_len = n_chunks * seq_len
        tokens_1d = np.asarray(opened[: b_streams * stream_len + 1], dtype=np.int64)
        carry = _init_w126_carry_state(model, b_streams, p4_cfg)

        total_nll, total_top1, total_toks = 0.0, 0, 0
        t0 = time.perf_counter()
        for c_idx in range(n_chunks):
            off = c_idx * seq_len
            xs_np = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(b_streams)], axis=0)
            ys_np = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(b_streams)], axis=0)
            xb = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            yb = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
            rope_off = resolve_w112_p4_rope_offset(c_idx, seq_len, int(model.cfg.max_seq_len), p4_cfg)
            doc_ids = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1) + carry["doc_offset"]
            prev_doc_eff = carry["prev_doc_last"] if p4_cfg.use_kv_carry else (doc_ids[:, :1] - 1)
            prev_c = (carry["prev_readin_last"], carry["prev_tok_last"], carry["prev_doc_last"]) if p4_cfg.use_kv_carry else None
            prev_c2 = (carry["prev_tok_last2"], carry["prev_doc_last2"]) if p4_cfg.use_kv_carry else None
            x0, x_pre = model._readin_w126_full(xb, doc_ids, prev_carry=prev_c, prev_carry2=prev_c2)
            ves = [model._ve_w126_forward(model.ve_banks[str(i)], xb) for i in range(len(model.ve_banks))]
            cos_4d, sin_4d = compute_half_rope_f64_torch(d_rot, int(xb.size(1)), rope_off, float(model.cfg.rope_base), (dev, x0.dtype))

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
                keep_l = resolve_w112_p4_kv_carry_len(win_l, p4_cfg)
                blk = model.blocks[str(l_i)]
                assert isinstance(blk, Wave125CudaBlock)
                x = _forward_block_w126_carry(
                    blk, x, x0, (cos_4d, sin_4d, doc_ids, prev_doc_eff, ve_l), carry,
                    (l_i, win_l, keep_l, float(model.cfg.resid_scale), int(p4_cfg.q_chunk), bool(p4_cfg.use_wy_carry), real_ve_direct),
                )
                if l_i < n_half:
                    enc_states.append(x)

            carry["prev_readin_last"] = x_pre[:, -1:, :].detach()
            carry["prev_tok_last"] = xb[:, -1:].to(torch.int32).detach()
            carry["prev_doc_last"] = doc_ids[:, -1:].detach()
            carry["prev_tok_last2"] = xb[:, -2:].to(torch.int32).detach()
            carry["prev_doc_last2"] = doc_ids[:, -2:].detach()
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
                    f"  [W126 P4 {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] chunk {c_idx+1}/{n_chunks} "
                    f"({total_toks/1e6:.2f}M tok) | running_CE={total_nll/max(1, total_toks):.6f} | {total_toks/dt_now:.0f} tok/s",
                    flush=True,
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_s = max(1.0e-6, time.perf_counter() - t0)

    ce = total_nll / float(max(1, total_toks))
    return {
        "eval_mode": str(p4_cfg.eval_mode), "rope_offset_mode": str(p4_cfg.rope_offset_mode),
        "batch_streams": int(b_streams), "ce": round(ce, 6),
        "ppl": round(pow(math.e, min(WAVE124_CUDA_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(total_top1) / float(max(1, total_toks)), 4),
        "tokens": int(total_toks), "wall_s": round(dt_s, 3),
        "tok_per_s": round(float(total_toks) / dt_s, 1), "training_shards_read": int(len(spy.violations)),
    }


__all__ = [
    "WAVE126_CUDA_TRIGRAM_HASH_P1",
    "WAVE126_CUDA_TRIGRAM_HASH_P2",
    "WAVE126_CUDA_TRIGRAM_HASH_P3",
    "WAVE126_CUDA_TRIGRAM_LAMBDA_INIT",
    "Wave126CudaModelConfig",
    "Wave126CudaQuantumGPT",
    "evaluate_wave126_official_10m_p4_carry",
    "load_wave126_cuda_checkpoint",
]
