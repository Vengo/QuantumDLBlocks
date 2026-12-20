r"""Wave 127 Sub-`0.23 EF` Speedrun PyTorch CUDA Mirror (`EXPERIMENT_PLAN_146.md`).

When to Use This Building Block:
- Certify Wave 127 `Arm C1 (with real WY, c_sz=128)` and `Arm C2 (no WY)` `.pt` checkpoints locally on
  RTX 5060 Ti across Official `10,485,760` FineWeb Shard-0 in BOTH **`baseline`** (strict Modded-NanoGPT
  speedrun metric) and **`carry_kv_wy / continuous`** modes, plus `Rep64K` and `INT8_DELTA == 0.0`.

Why It Was Built & Provenance (`Wave 127` / `EXPERIMENT_PLAN_146.md` / Rule 4 & Rule 6):
- Composes frozen Wave 110–126 CUDA primitives cleanly, adding `_Wave127IndexedSparseTables` (`8M x 32` Bigram +
  `8M x 32` Trigram) and `_Wave127SparseDualProj` (`x0` + zero-init causal pre-readout `x_final` skip).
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
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    Wave112CudaModelConfig,
    _extract_w112_base_cfg_dicts,
)
from qdlblocks.models.wave114_cuda_quantum_gpt import Wave114CudaModelConfig
from qdlblocks.models.wave123_cuda_quantum_gpt import (
    WAVE123_CUDA_BIGRAM_HASH_P1,
    WAVE123_CUDA_BIGRAM_HASH_P2,
    Wave123CudaModelConfig,
    _extract_w123_cfg_dicts,
)
from qdlblocks.models.wave124_cuda_quantum_gpt import (
    WAVE124_CUDA_PPL_CAP,
    Wave124CudaModelConfig,
)
from qdlblocks.models.wave125_cuda_quantum_gpt import (
    WAVE125_CUDA_B1POLY_VAC_SCALE,
    Wave125CudaBlock,
    Wave125CudaModelConfig,
)
from qdlblocks.models.wave126_cuda_quantum_gpt import (
    WAVE126_CUDA_TRIGRAM_HASH_P1,
    WAVE126_CUDA_TRIGRAM_HASH_P2,
    WAVE126_CUDA_TRIGRAM_HASH_P3,
    Wave126CudaModelConfig,
    Wave126CudaQuantumGPT,
    _forward_block_w126_carry,
    _init_w126_carry_state,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_146.md Section 3 & wave127_speedrun_model.py
# ==============================================================================
WAVE127_CUDA_DEFAULT_WY_CHUNK: int = 128


@dataclass(frozen=True)
class Wave127CudaModelConfig:
    """Wave 127 PyTorch CUDA model config composing `Wave126CudaModelConfig` (`5` fields <= 8)."""

    base: Wave126CudaModelConfig = Wave126CudaModelConfig()
    sparse_bi_rows: int = 8_388_608
    sparse_tri_rows: int = 8_388_608
    sparse_dim: int = 32
    wy_chunk_size_w127: int = WAVE127_CUDA_DEFAULT_WY_CHUNK


class _Wave127IndexedSparseTables(nn.Module):
    """High-row narrow-dim `bf16` Bigram + Trigram tables mirroring `sparse_tables.{bi_table,tri_table}`."""

    def __init__(self, bi_rows: int, tri_rows: int, s_dim: int) -> None:
        super().__init__()
        self.bi_rows, self.tri_rows, self.s_dim = int(bi_rows), int(tri_rows), int(s_dim)
        if self.bi_rows > 0:
            self.bi_table = nn.Parameter(torch.zeros((self.bi_rows, self.s_dim), dtype=torch.bfloat16))
        else:
            self.register_parameter("bi_table", None)
        if self.tri_rows > 0:
            self.tri_table = nn.Parameter(torch.zeros((self.tri_rows, self.s_dim), dtype=torch.bfloat16))
        else:
            self.register_parameter("tri_table", None)

    def gather(
        self, idx: Tensor, doc_ids: Tensor, prev_carry2: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        bsz, seq_t = idx.shape
        dev = idx.device
        idx_i64 = idx.to(torch.int64)
        if prev_carry2 is not None:
            p_tok2, p_doc2 = prev_carry2
            ext_tok = torch.cat((p_tok2.to(torch.int64), idx_i64), dim=1)
            ext_doc = torch.cat((p_doc2.to(torch.int32), doc_ids.to(torch.int32)), dim=1)
            t_m2, t_m1 = ext_tok[:, :-2], ext_tok[:, 1:-1]
            same_1 = ext_doc[:, 2:] == ext_doc[:, 1:-1]
            same_2 = same_1 & (ext_doc[:, 2:] == ext_doc[:, :-2])
        else:
            z1 = torch.zeros((bsz, 1), device=dev, dtype=torch.int64)
            z2 = torch.zeros((bsz, 2), device=dev, dtype=torch.int64)
            t_m1 = torch.cat((z1, idx_i64[:, :-1]), dim=1)
            same_1 = torch.cat((torch.zeros((bsz, 1), device=dev, dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
            if seq_t < 3:
                t_m2 = torch.zeros_like(idx_i64)
                same_2 = torch.zeros((bsz, seq_t), device=dev, dtype=torch.bool)
            else:
                t_m2 = torch.cat((z2, idx_i64[:, :-2]), dim=1)
                same_2 = same_1 & torch.cat((torch.zeros((bsz, 2), device=dev, dtype=torch.bool), doc_ids[:, 2:] == doc_ids[:, :-2]), dim=1)

        parts: list[Tensor] = []
        if self.bi_table is not None:
            mod_bi = max(1, self.bi_rows - 1)
            raw_bi = (t_m1.to(torch.int32) * WAVE123_CUDA_BIGRAM_HASH_P1) ^ (idx_i64.to(torch.int32) * WAVE123_CUDA_BIGRAM_HASH_P2)
            h_bi = torch.where(same_1, torch.remainder(torch.abs(raw_bi.to(torch.int64)), mod_bi) + 1, torch.zeros_like(idx_i64))
            parts.append(self.bi_table[h_bi] * same_1.unsqueeze(-1).to(self.bi_table.dtype))
        if self.tri_table is not None:
            mod_tri = max(1, self.tri_rows - 1)
            raw_tri = (
                (t_m2.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P1)
                ^ (t_m1.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P2)
                ^ (idx_i64.to(torch.int32) * WAVE126_CUDA_TRIGRAM_HASH_P3)
            )
            h_tri = torch.where(same_2, torch.remainder(torch.abs(raw_tri.to(torch.int64)), mod_tri) + 1, torch.zeros_like(idx_i64))
            parts.append(self.tri_table[h_tri] * same_2.unsqueeze(-1).to(self.tri_table.dtype))
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]


class _Wave127SparseDualProj(nn.Module):
    """Dual `x0` + zero-init causal pre-readout `x_final` projection mirroring `sparse_proj.*`."""

    def __init__(self, d_ri: int, in_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.in_proj_real = nn.Parameter(torch.empty((int(d_ri), int(in_dim)), dtype=dtype))
        self.in_lambda = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.out_proj_real = nn.Parameter(torch.zeros((int(d_ri), int(in_dim)), dtype=dtype))
        self.out_lambda = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))


class Wave127CudaQuantumGPT(Wave126CudaQuantumGPT):
    """PyTorch CUDA mirror of `Wave127JaxModelConfig` (`c_sz=128` WY toggle + indexed sparse `x0`/`x_final`)."""

    def __init__(self, w127_cfg: Wave127CudaModelConfig) -> None:
        super().__init__(w127_cfg.base)
        self.w127_cfg = w127_cfg
        dt = torch.bfloat16 if bool(self.cfg.bfloat16_weights) else torch.float32
        # Update chunk_size on real Compact-WY blocks to w127_cfg.wy_chunk_size_w127 (e.g. 128)
        for blk in self.blocks.values():
            if isinstance(blk, Wave125CudaBlock) and blk.compact_wy_real is not None:
                blk.compact_wy_real.chunk_size = int(w127_cfg.wy_chunk_size_w127)
        in_dim = (int(w127_cfg.sparse_dim) if int(w127_cfg.sparse_bi_rows) > 0 else 0) + (
            int(w127_cfg.sparse_dim) if int(w127_cfg.sparse_tri_rows) > 0 else 0
        )
        if in_dim > 0:
            self.sparse_tables: _Wave127IndexedSparseTables | None = _Wave127IndexedSparseTables(
                int(w127_cfg.sparse_bi_rows), int(w127_cfg.sparse_tri_rows), int(w127_cfg.sparse_dim)
            )
            self.sparse_proj: _Wave127SparseDualProj | None = _Wave127SparseDualProj(2 * int(self.cfg.d_c), in_dim, dt)
        else:
            self.sparse_tables = None
            self.sparse_proj = None

    def forward_features(self, tokens: Tensor, eval_mode: bool = True) -> tuple[Tensor, Tensor]:
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        doc_ids = torch.cumsum((idx == int(self.cfg.bos_token_id)).to(torch.int32), dim=1)
        x0, _ = self._readin_w126_full(idx, doc_ids)
        dt = x0.dtype
        sp_cat = None
        if self.sparse_tables is not None and self.sparse_proj is not None:
            sp_cat = self.sparse_tables.gather(idx, doc_ids).to(dt)
            x0 = complex_rms_norm_torch(
                x0 + self.sparse_proj.in_lambda.to(dt) * torch.matmul(sp_cat, self.sparse_proj.in_proj_real.to(dt).transpose(-1, -2))
            )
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
        if sp_cat is not None and self.sparse_proj is not None:
            x = x + self.sparse_proj.out_lambda.to(dt) * torch.matmul(sp_cat, self.sparse_proj.out_proj_real.to(dt).transpose(-1, -2))
        return complex_rms_norm_torch(x), doc_ids


def load_wave127_cuda_checkpoint(
    ckpt_path: Path | str, device: str = "cuda", fp32: bool = False
) -> tuple[Wave127CudaQuantumGPT, dict[str, Any]]:
    """Load Wave 127 `.pt` checkpoint cleanly into `Wave127CudaQuantumGPT` (`strict=True`, `3` args <= 8)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_raw = dict(blob.get("cfg", {}))
    sd_raw = dict(blob.get("state_dict", blob))
    w126_raw = dict(cfg_raw.get("base", cfg_raw))
    w125_raw = dict(w126_raw.get("base", w126_raw))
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
    w126_c = Wave126CudaModelConfig(
        base=Wave125CudaModelConfig(
            base=Wave124CudaModelConfig(
                base=Wave123CudaModelConfig(
                    base=Wave114CudaModelConfig(base=Wave112CudaModelConfig(base=w110_c, entangler_mode=ent_m, wy_mode=wy_m), gate_mode=gate_mode),
                    mlp_mode=mlp_m, bigram_buckets=bi_b, bigram_phases=bi_p,
                ),
                attn_kind=str(w124_raw.get("attn_kind", "b2_real_bottleneck")),
                attn_real_dim=int(w124_raw.get("attn_real_dim", 512)),
                attn_complex_heads=int(w124_raw.get("attn_complex_heads", 4)),
                mlp_real_dim=int(w124_raw.get("mlp_real_dim", 3072)),
                wy_kind=str(w124_raw.get("wy_kind", "real_damped")),
            ),
            attn_score_kind=str(w125_raw.get("attn_score_kind", "b1_poly")),
            vac_scale=float(w125_raw.get("vac_scale", WAVE125_CUDA_B1POLY_VAC_SCALE)),
            wy_chunk_size=int(w125_raw.get("wy_chunk_size", 64)),
        ),
        real_ve_direct=bool(w126_raw.get("real_ve_direct", True)),
        trigram_buckets=int(w126_raw.get("trigram_buckets", 0)),
        trigram_phases=int(w126_raw.get("trigram_phases", 128)),
    )
    w127_c = Wave127CudaModelConfig(
        base=w126_c,
        sparse_bi_rows=int(cfg_raw.get("sparse_bi_rows", 8_388_608)),
        sparse_tri_rows=int(cfg_raw.get("sparse_tri_rows", 8_388_608)),
        sparse_dim=int(cfg_raw.get("sparse_dim", 32)),
        wy_chunk_size_w127=int(cfg_raw.get("wy_chunk_size_w127", WAVE127_CUDA_DEFAULT_WY_CHUNK)),
    )
    model = Wave127CudaQuantumGPT(w127_c)
    model_sd = model.state_dict()
    sd_clean = {k: v for k, v in sd_raw.items() if k in model_sd}
    if fp32:
        sd_clean = {k: (v.float() if v.is_floating_point() else v) for k, v in sd_clean.items()}
    model.load_state_dict(sd_clean, strict=True)
    model = model.to(torch.device(device)).eval()
    meta = {
        "ckpt_path": str(ckpt_path), "arch": str(blob.get("arch", "wave127")),
        "num_layers": w110_c.num_layers, "d_c": w110_c.d_c, "attn_real_dim": w126_c.base.base.attn_real_dim,
        "attn_complex_heads": w126_c.base.base.attn_complex_heads, "mlp_real_dim": w126_c.base.base.mlp_real_dim,
        "wy_kind": w126_c.base.base.wy_kind, "wy_chunk_size": w127_c.wy_chunk_size_w127,
        "sparse_bi_rows": w127_c.sparse_bi_rows, "sparse_tri_rows": w127_c.sparse_tri_rows, "sparse_dim": w127_c.sparse_dim,
    }
    return model, meta


@torch.no_grad()
def evaluate_wave127_official_10m_p4_carry(
    model: Wave127CudaQuantumGPT,
    val_path: Path,
    eval_dims: tuple[int, int, int],
    p4_cfg: Wave112P4CarryConfig,
    precomputed_ro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Certify Official `10,485,760` FineWeb Shard-0 with `P4` KV + real WY + Indexed-Sparse carry (`5` args)."""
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
            sp_cat = None
            if model.sparse_tables is not None and model.sparse_proj is not None:
                sp_cat = model.sparse_tables.gather(xb, doc_ids, prev_carry2=prev_c2).to(x0.dtype)
                x0 = complex_rms_norm_torch(
                    x0 + model.sparse_proj.in_lambda.to(x0.dtype) * torch.matmul(sp_cat, model.sparse_proj.in_proj_real.to(x0.dtype).transpose(-1, -2))
                )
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

            if sp_cat is not None and model.sparse_proj is not None:
                x = x + model.sparse_proj.out_lambda.to(x0.dtype) * torch.matmul(sp_cat, model.sparse_proj.out_proj_real.to(x0.dtype).transpose(-1, -2))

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
                    f"  [W127 P4 {p4_cfg.eval_mode}/{p4_cfg.rope_offset_mode}] chunk {c_idx+1}/{n_chunks} "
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
    "WAVE127_CUDA_DEFAULT_WY_CHUNK",
    "Wave127CudaModelConfig",
    "Wave127CudaQuantumGPT",
    "evaluate_wave127_official_10m_p4_carry",
    "load_wave127_cuda_checkpoint",
]
