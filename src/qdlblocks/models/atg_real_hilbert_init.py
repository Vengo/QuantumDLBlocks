r"""Deterministic Initialization Helpers for `AtgRealHilbertGPT` (Wave 110–139 Stiefel & Readout Invariants).

When to Use This Building Block:
- Imported and re-exported by `qdlblocks.models.atg_real_hilbert_gpt` as `init_atg_real_hilbert_model`
  to keep `atg_real_hilbert_gpt.py` compact (`< 900` SLOC) while preserving 100% bit-for-bit identical
  RNG draw order across all ATG Step 1–2 & Speedrun Pass 1–10 arms.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from qdlblocks.layers.atg_pass2_modules import AtgSampledFlatHomodyneReadout
from qdlblocks.layers.atg_pass7_modules import AtgRealGQAProj
from qdlblocks.layers.atg_real_compact_wy import AtgRealCompactWYModule
from qdlblocks.layers.atg_speedrun_blocks import AtgTiedHomodynePlusReadout
from qdlblocks.layers.option25_purified_highway import (
    OPTION25_PURE_BETA_GATE_RAW_INIT,
    OPTION25_PURE_GAMMA_GATE_RAW_INIT,
    OPTION25_PURE_LAMBDA_RAW_INIT,
)
from qdlblocks.layers.option26_highway import OPTION26_PROJ_INIT_STD
from qdlblocks.layers.wave110_cuda_primitives import W110_CUDA_NORM_EPS
from qdlblocks.models.wave110_cuda_quantum_gpt import W110_CUDA_VALID_VOCAB
from qdlblocks.models.wave112_cuda_quantum_gpt import WAVE112_CUDA_WY_DAMPED_THETA_INIT


def _init_real_ortho_np(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample semi-orthogonal real `(m, n)` matrix via SVD polar factor (`0` JAX required)."""
    a = rng.standard_normal((m, n)).astype(np.float32)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    return (u @ vt).astype(np.float32)


def _init_complex_ortho_np(m: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample semi-unitary complex `(m, n)` pair via SVD polar factor."""
    z = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))).astype(np.complex64)
    u, _, vh = np.linalg.svd(z, full_matrices=False)
    q = u @ vh
    return q.real.astype(np.float32), q.imag.astype(np.float32)


@torch.no_grad()
def init_atg_real_hilbert_model(
    cfg: Any,
    seed: int = 1337,
    device: torch.device | str = "cuda",
) -> Any:
    """Initialize `AtgRealHilbertGPT` deterministically matching Wave 110–139 Stiefel & readout invariants."""
    from qdlblocks.models.atg_real_hilbert_gpt import AtgRealHilbertBlock, AtgRealHilbertGPT

    rng = np.random.default_rng(int(seed))
    model = AtgRealHilbertGPT(cfg)
    rc = cfg.readout_cfg

    # 1. Read-in + VE phase tables & orthogonal complex lifts
    fr = model.read_in.fat_readin
    fr.phase_table.phase_fp32.copy_(torch.from_numpy(rng.uniform(-math.pi, math.pi, fr.phase_table.phase_fp32.shape).astype(np.float32)))
    lr_r, lr_i = _init_complex_ortho_np(fr.lift_proj.weight_re.size(0), fr.lift_proj.weight_re.size(1), rng)
    fr.lift_proj.weight_re.copy_(torch.from_numpy(lr_r).to(fr.lift_proj.weight_re.dtype))
    fr.lift_proj.weight_im.copy_(torch.from_numpy(lr_i).to(fr.lift_proj.weight_im.dtype))
    fr.smear_gate.weight.zero_()

    for i in range(len(model.ve_banks)):
        vb = model.ve_banks[str(i)]
        vb.phase_table.phase_fp32.copy_(torch.from_numpy(rng.uniform(-math.pi, math.pi, vb.phase_table.phase_fp32.shape).astype(np.float32)))
        vr, vi = _init_complex_ortho_np(vb.lift_proj.weight_re.size(0), vb.lift_proj.weight_re.size(1), rng)
        vb.lift_proj.weight_re.copy_(torch.from_numpy(vr).to(vb.lift_proj.weight_re.dtype))
        vb.lift_proj.weight_im.copy_(torch.from_numpy(vi).to(vb.lift_proj.weight_im.dtype))

    # 2. Blocks: Real 3D QKV semi-ortho, zero-init O & w_down, Real Stiefel MLP up, damped Compact-WY
    for i in range(int(cfg.num_layers)):
        blk: AtgRealHilbertBlock = model.blocks[str(i)]  # type: ignore[assignment]
        if isinstance(blk.qkv_proj, AtgRealGQAProj):
            blk.qkv_proj.q_proj.copy_(torch.from_numpy(_init_real_ortho_np(blk.d_attn, blk.d_real, rng)).to(blk.qkv_proj.q_proj.dtype))
            kv_sl = [_init_real_ortho_np(blk.qkv_proj.d_kv, blk.d_real, rng) for _ in range(2)]
            blk.qkv_proj.kv_proj.copy_(torch.from_numpy(np.stack(kv_sl, axis=0)).to(blk.qkv_proj.kv_proj.dtype))
        else:
            qkv_slices = [_init_real_ortho_np(blk.d_attn, blk.d_real, rng) for _ in range(3)]
            if blk.use_qv_gate:
                qkv_slices.append(np.zeros((blk.d_attn, blk.d_real), dtype=np.float32))
            blk.qkv_proj.weight.copy_(torch.from_numpy(np.stack(qkv_slices, axis=0)).to(blk.qkv_proj.weight.dtype))
        blk.out_proj.weight.zero_()
        blk.attn_gate.weight.zero_()
        if blk.ve_gate is not None:
            blk.ve_gate.weight.zero_()
        if blk.gdn_lambda_gate is not None and blk.gdn_bw_proj is not None:
            blk.gdn_lambda_gate.weight.copy_(
                torch.from_numpy((rng.standard_normal(blk.gdn_lambda_gate.weight.shape) * OPTION26_PROJ_INIT_STD).astype(np.float32)).to(blk.gdn_lambda_gate.weight.dtype)
            )
            blk.gdn_lambda_gate.bias.fill_(OPTION25_PURE_LAMBDA_RAW_INIT)
            blk.gdn_bw_proj.weight.copy_(
                torch.from_numpy((rng.standard_normal(blk.gdn_bw_proj.weight.shape) * OPTION26_PROJ_INIT_STD).astype(np.float32)).to(blk.gdn_bw_proj.weight.dtype)
            )
            half_bw = blk.d_attn // 2
            blk.gdn_bw_proj.bias[:half_bw].fill_(OPTION25_PURE_BETA_GATE_RAW_INIT)
            blk.gdn_bw_proj.bias[half_bw:].fill_(OPTION25_PURE_GAMMA_GATE_RAW_INIT)
        if blk.vac_vec is not None:
            vv = rng.standard_normal(blk.vac_vec.shape).astype(np.float32)
            vv /= np.sqrt(np.mean(vv * vv, axis=-1, keepdims=True) + 1.0e-8)
            blk.vac_vec.copy_(torch.from_numpy(vv))
        if blk.compact_wy is not None:
            wy = blk.compact_wy
            b_ag = math.sqrt(3.0) / math.sqrt(float(max(1, 2 * cfg.d_c)))
            if isinstance(wy, AtgRealCompactWYModule):
                wy.proj_k_real_unitary.copy_(torch.from_numpy(_init_real_ortho_np(blk.d_real, blk.d_real, rng)).to(wy.proj_k_real_unitary.dtype))
            else:
                kr, ki = _init_complex_ortho_np(wy.proj_k.weight_re.size(0), wy.proj_k.weight_re.size(1), rng)
                wy.proj_k.weight_re.copy_(torch.from_numpy(kr).to(wy.proj_k.weight_re.dtype))
                wy.proj_k.weight_im.copy_(torch.from_numpy(ki).to(wy.proj_k.weight_im.dtype))
            wy.alpha_gate_proj.weight.copy_(
                torch.from_numpy(rng.uniform(-b_ag, b_ag, wy.alpha_gate_proj.weight.shape).astype(np.float32)).to(wy.alpha_gate_proj.weight.dtype)
            )
            wy.theta_wy.fill_(WAVE112_CUDA_WY_DAMPED_THETA_INIT)
        blk.mlp.stiefel_up.copy_(torch.from_numpy(_init_real_ortho_np(blk.mlp.d_hid, blk.mlp.d_real, rng)).to(blk.mlp.stiefel_up.dtype))
        blk.mlp.w_down.zero_()

    # 3. Readout weights: flat tied `2b+`, sampled->full flat `SR-2b`, OR `A2+S2` with zero-data-peek Zipf POVM prior
    ro = model.readout
    ro.vac_proj.weight.zero_()
    ro.lo_proj.weight.zero_()
    if isinstance(ro, AtgTiedHomodynePlusReadout):
        ro.povm_theta.zero_()
        return model.to(device)
    v_valid, v_head, k_cl, c_cap = int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters), int(rc.cluster_cap)
    ranks = np.empty((v_valid,), dtype=np.float32)
    ascii_e, byte_e = min(95, v_valid), min(256, v_valid)
    ranks[:ascii_e] = 40.0
    if byte_e > ascii_e:
        ranks[ascii_e:byte_e] = 8000.0
    if v_valid > 256:
        bpe_e = v_valid - 1 if v_valid >= W110_CUDA_VALID_VOCAB else v_valid
        ranks[256:bpe_e] = np.maximum(np.arange(256, bpe_e, dtype=np.float32) - 255.0, 1.0)
        if v_valid >= W110_CUDA_VALID_VOCAB:
            ranks[v_valid - 1] = 200.0
    p_z = np.power(ranks, -1.07)
    p_rel = p_z / max(float(np.mean(p_z)), 1.0e-12)
    s_rel = np.sqrt(np.maximum(p_rel, W110_CUDA_NORM_EPS))
    full_th = (s_rel - (1.0 / s_rel)).astype(np.float32)
    if isinstance(ro, AtgSampledFlatHomodyneReadout):
        w_v = rng.standard_normal(ro.w_vocab.shape).astype(np.float32)
        w_v /= np.linalg.norm(w_v, axis=-1, keepdims=True) + 1.0e-8
        ro.w_vocab.copy_(torch.from_numpy(w_v).to(ro.w_vocab.dtype))
        ro.povm_theta.copy_(torch.from_numpy(full_th))
        if model.copy_head is not None:
            model.copy_head.reset_copy_parameters(rng)
        if model.mtp_unitary is not None:
            mr, mi = _init_complex_ortho_np(cfg.d_c, cfg.d_c, rng)
            model.mtp_unitary.weight_re.copy_(torch.from_numpy(mr).to(model.mtp_unitary.weight_re.dtype))
            model.mtp_unitary.weight_im.copy_(torch.from_numpy(mi).to(model.mtp_unitary.weight_im.dtype))
        rng_g1 = np.random.default_rng(int(seed) + 141)
        for i in range(int(cfg.num_layers)):
            g1_m = getattr(model.blocks[str(i)], "g1_attn_gate", None)
            if g1_m is not None:
                g1_m.reset_g1_parameters(rng_g1)
        if getattr(model, "sparse_table", None) is not None and hasattr(model.sparse_table, "reset_engram3d_projections"):
            model.sparse_table.reset_engram3d_projections(np.random.default_rng(int(seed) + 145))
        return model.to(device)
    w_r = rng.standard_normal(ro.w_root.shape).astype(np.float32)
    w_r /= np.linalg.norm(w_r, axis=-1, keepdims=True) + 1.0e-8
    ro.w_root.copy_(torch.from_numpy(w_r).to(ro.w_root.dtype))
    ro.p_tail.copy_(torch.from_numpy(_init_real_ortho_np(ro.p_tail.size(0), ro.p_tail.size(1), rng)).to(ro.p_tail.dtype))
    w_f = rng.standard_normal(ro.w_fine.shape).astype(np.float32)
    w_f /= np.linalg.norm(w_f, axis=-1, keepdims=True) + 1.0e-8
    ro.w_fine.copy_(torch.from_numpy(w_f).to(ro.w_fine.dtype))
    th_root = np.zeros((v_head + k_cl,), dtype=np.float32)
    th_root[:v_head] = full_th[:v_head]
    th_root[v_head:] = float(np.mean(full_th[v_head:]))
    ro.povm_theta_root.copy_(torch.from_numpy(th_root))
    ro.povm_theta_fine.fill_(float(np.mean(full_th[v_head:])))

    tok_cl = np.zeros((v_valid,), dtype=np.int32)
    tok_sl = np.zeros((v_valid,), dtype=np.int32)
    sl_mask = np.zeros((k_cl, c_cap), dtype=np.float32)
    counts = np.zeros((k_cl,), dtype=np.int32)
    for tok_id in range(v_head, v_valid):
        cid = (tok_id - v_head) % k_cl
        sid = int(counts[cid])
        if sid < c_cap:
            tok_cl[tok_id] = cid
            tok_sl[tok_id] = sid
            sl_mask[cid, sid] = 1.0
            counts[cid] += 1
    ro.aux_tok_cluster.copy_(torch.from_numpy(tok_cl))
    ro.aux_tok_slot.copy_(torch.from_numpy(tok_sl))
    ro.aux_slot_mask.copy_(torch.from_numpy(sl_mask))

    if model.mudd_skips is not None:
        for ms in model.mudd_skips.values():
            ms.reset_mudd_parameters(rng)
    if model.copy_head is not None:
        model.copy_head.reset_copy_parameters(rng)

    return model.to(device)


__all__ = [
    "_init_complex_ortho_np",
    "_init_real_ortho_np",
    "init_atg_real_hilbert_model",
]
