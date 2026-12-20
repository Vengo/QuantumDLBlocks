"""Unit tests for Wave 125 `B1-poly` anti-aliased real Born attention, `c_sz` WY invariance, & CUDA parity."""

from __future__ import annotations

import numpy as np
import torch

from qdlblocks.models.wave125_cuda_quantum_gpt import (
    load_wave125_cuda_checkpoint,
    real_contractive_compact_wy_chunked_torch,
)
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig
from qdlblocks_jax.wave124_real_attn_b2 import Wave124JaxModelConfig
from qdlblocks_jax.wave125_b1poly_flagship import (
    WAVE125_B1POLY_VAC_SCALE,
    Wave125JaxModelConfig,
    compute_wave125_analytical_flops_per_token,
    init_wave125_aux_state,
    init_wave125_jax_params,
    save_wave125_checkpoint_as_torch_pt,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (
    WAVE125_B1POLY_DR_COEFF,
    WAVE125_B1POLY_HALF_COEFF,
    WAVE125_B1POLY_P4_DERIV_COEFF,
    wave125_torch_b1poly_kv_cached_attention,
)
from scripts.eval_wave123_cuda import measure_wave123_cuda_int8_reload_delta


def test_wave125_b1poly_antialiasing_and_exact_derivative() -> None:
    """Verify `t = 0.5*r*(1+r)` annihilates `r = -1`, preserves `r = +1`, and matches analytical `dw/dr`."""
    r = torch.linspace(-1.0, 1.0, 41, dtype=torch.float64, requires_grad=True)
    gam = 3.5
    t = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
    s = t * t
    s2 = s * s
    w = s2 + gam * (s2 * s2)
    assert abs(float(w[0].item())) == 0.0  # r = -1 antiparallel annihilated
    assert abs(float(w[20].item())) < 1e-60  # r = 0 orthogonal annihilated
    assert abs(float(w[-1].item()) - (1.0 + gam)) < 1e-12  # r = +1 exact match
    (grad_auto,) = torch.autograd.grad(w.sum(), r)
    grad_analytic = WAVE125_B1POLY_DR_COEFF * t * s * (1.0 + 2.0 * r) * (1.0 + WAVE125_B1POLY_P4_DERIV_COEFF * gam * s2)
    assert float((grad_auto - grad_analytic).abs().max().item()) < 1e-12


def test_wave125_real_wy_csz_invariance_and_strict_causality() -> None:
    """Verify `c_sz in {16, 32, 64}` (`d_wy_h = 64`) produce the exact same causal Householder product."""
    torch.manual_seed(125)
    bsz, n_h, seq_t, d_h = 2, 2, 128, 64
    psi = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float32)
    v_raw = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float32)
    v_u = v_raw / (v_raw.norm(dim=-1, keepdim=True) + 1e-8)
    beta = torch.rand((bsz, n_h, seq_t), dtype=torch.float32) * 1.90
    doc_ids = torch.zeros((bsz, seq_t), dtype=torch.int32)
    doc_ids[0, 50:] = 1
    doc_ids[1, 64:] = 1

    y16, s16 = real_contractive_compact_wy_chunked_torch(psi, v_u, beta, doc_ids, chunk_size=16)
    y32, s32 = real_contractive_compact_wy_chunked_torch(psi, v_u, beta, doc_ids, chunk_size=32)
    y64, s64 = real_contractive_compact_wy_chunked_torch(psi, v_u, beta, doc_ids, chunk_size=64)
    assert float((y16 - y32).abs().max().item()) < 1e-5
    assert float((y16 - y64).abs().max().item()) < 1e-5
    assert float((s16 - s64).abs().max().item()) < 1e-5

    # Strict causality for c_sz = 64 inside chunk boundary
    psi_p, v_p, beta_p = psi.clone(), v_u.clone(), beta.clone()
    psi_p[:, :, 29:] = torch.randn_like(psi_p[:, :, 29:]) * 4.0
    v_p[:, :, 29:] = torch.randn_like(v_p[:, :, 29:])
    v_p[:, :, 29:] /= v_p[:, :, 29:].norm(dim=-1, keepdim=True) + 1e-8
    beta_p[:, :, 29:] = torch.rand_like(beta_p[:, :, 29:]) * 1.90
    y64_p, _ = real_contractive_compact_wy_chunked_torch(psi_p, v_p, beta_p, doc_ids, chunk_size=64)
    assert float((y64_p[:, :, :29] - y64[:, :, :29]).abs().max().item()) == 0.0


def test_wave125_b1poly_kv_carry_and_ckpt_roundtrip(tmp_path) -> None:
    """Verify `B1-poly` KV-carry equivalence, `.pt` round-trip (`strict=True`), & `INT8_DELTA == 0.0`."""
    torch.manual_seed(7)
    q = torch.randn((1, 4, 32, 32), dtype=torch.float32)
    k = torch.randn((1, 4, 32, 32), dtype=torch.float32)
    v = torch.randn((1, 4, 32, 32), dtype=torch.float32)
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    k = k / (k.norm(dim=-1, keepdim=True) + 1e-8)
    doc = torch.zeros((1, 32), dtype=torch.int32)
    vac = torch.full((4,), 2.94e-4)
    gam = torch.full((4,), 0.5)
    o_full = wave125_torch_b1poly_kv_cached_attention(q, k, v, (doc, doc, vac, gam), (0, 1e-6, 16))
    o_part2 = wave125_torch_b1poly_kv_cached_attention(q[:, :, 16:], k, v, (doc[:, 16:], doc, vac, gam), (0, 1e-6, 16))
    assert float((o_full[:, :, 16:] - o_part2).abs().max().item()) < 1e-6

    ro = Wave109JaxReadoutConfig(
        d_model_ri=64, vocab_size=128, vocab_pad=128, chunk_tokens=32, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=32
    )
    w109 = Wave109JaxModelConfig(
        d_c=32, n_heads=4, num_layers=4, mlp_expansion=3.0, num_ve_banks=4, bfloat16_weights=False,
        attn_cfg=Wave109BornAttnConfig(window_size=16, use_pallas=False), readout_cfg=ro,
    )
    w124 = Wave124JaxModelConfig(
        base=Wave123JaxModelConfig(
            base=Wave114JaxModelConfig(
                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley"), entangler_mode="none", wy_mode="damped"),
                gate_mode="damped",
            ),
            mlp_mode="real_iso_param", bigram_buckets=256, bigram_phases=16,
        ),
        attn_real_dim=32, attn_complex_heads=2, mlp_real_dim=192, wy_kind="real_damped",
    )
    cfg = Wave125JaxModelConfig(base=w124, vac_scale=WAVE125_B1POLY_VAC_SCALE, wy_chunk_size=32)
    fl = compute_wave125_analytical_flops_per_token(cfg, 64)
    assert fl["model_flops_per_tok"] > 0.0
    params = init_wave125_jax_params(cfg, seed=125)
    aux = init_wave125_aux_state(cfg)
    ckpt = save_wave125_checkpoint_as_torch_pt(params, cfg, tmp_path / "w125_tiny.pt", aux_state=aux)

    model, meta = load_wave125_cuda_checkpoint(ckpt, device="cpu", fp32=True)
    model.eval()
    assert meta["wy_chunk_size"] == 32 and abs(meta["vac_scale"] - WAVE125_B1POLY_VAC_SCALE) < 1e-9
    x = torch.randint(0, 128, (2, 32), dtype=torch.long)
    y = torch.randint(0, 128, (2, 32), dtype=torch.long)
    loss = float(model.forward_loss(x, y, eval_mode=True).item())
    assert np.isfinite(loss) and loss > 0.0
    assert measure_wave123_cuda_int8_reload_delta(model, x[:1], y[:1]) == 0.0
