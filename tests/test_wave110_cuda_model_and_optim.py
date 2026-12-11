"""End-to-end parity, purity, `INT8_DELTA == 0.0`, and Riemannian optimizer tests for Wave 110 CUDA."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
    apply_su2_cayley_mirror_skip_torch,
    compute_capped_beta_eff_torch,
    init_wave110_cuda_model,
    measure_wave110_cuda_int8_reload_delta,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (
    Wave110CudaAsyncManifoldEma,
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
    partition_wave110_cuda_params,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import compute_capped_beta_eff_np
from qdlblocks_jax.wave110_unet_mtp_and_emeans import apply_su2_cayley_mirror_skip_np

W110_PARITY_ATOL: float = 2.0e-4


def _tiny_cuda_cfg(
    *, skip_mode: str = "su2_cayley", mtp_weight: float = 0.20, bf16: bool = False, use_triton: bool = True
) -> Wave110CudaModelConfig:
    return Wave110CudaModelConfig(
        d_c=64,
        n_heads=4,
        num_layers=4,
        mlp_expansion=2.0,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=2,
        bfloat16_weights=bf16,
        resid_scale=0.5,
        rope_base=4096.0,
        window_size=16,
        window_pattern="3:1",
        attn_mode="p2_p4",
        gamma_raw_init=0.10,
        skip_mode=skip_mode,
        mtp_weight=mtp_weight,
        use_triton_attn=(use_triton and torch.cuda.is_available()),
        readout_cfg=Wave110CudaReadoutConfig(
            d_model_ri=128,
            vocab_size=256,
            vocab_pad=256,
            chunk_tokens=32,
            head_vocab=128,
            num_clusters=8,
            cluster_cap=32,
            tail_dim=64,
            bucket_tok_cap=32,
        ),
    )


@pytest.mark.parametrize("skip_mode,mtp_weight", [("additive", 0.0), ("su2_cayley", 0.20)])
def test_wave110_cuda_triton_vs_eager_and_numpy_parity_fp32(skip_mode: str, mtp_weight: float) -> None:
    """Verify exact FP32 forward & backward parity between Triton CUDA, Eager PyTorch, and NumPy references."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_tr = _tiny_cuda_cfg(skip_mode=skip_mode, mtp_weight=mtp_weight, bf16=False, use_triton=True)
    cfg_eg = _tiny_cuda_cfg(skip_mode=skip_mode, mtp_weight=mtp_weight, bf16=False, use_triton=False)
    m_tr = init_wave110_cuda_model(cfg_tr, seed=1101, device=device)
    m_eg = init_wave110_cuda_model(cfg_eg, seed=1101, device=device)

    rng = np.random.default_rng(77)
    toks_np = rng.integers(0, cfg_tr.readout_cfg.vocab_size, size=(2, 32), dtype=np.int64)
    tgts_np = rng.integers(0, cfg_tr.readout_cfg.vocab_size, size=(2, 32), dtype=np.int64)
    toks_np[:, 0] = cfg_tr.bos_token_id % cfg_tr.readout_cfg.vocab_size
    x_t = torch.from_numpy(toks_np).to(device)
    y_t = torch.from_numpy(tgts_np).to(device)

    loss_tr = m_tr.forward_loss(x_t, y_t, eval_mode=False)
    loss_eg = m_eg.forward_loss(x_t, y_t, eval_mode=False)
    assert abs(float(loss_tr.item()) - float(loss_eg.item())) <= W110_PARITY_ATOL

    # Perturb zero-init out_proj identically so Step-0 attn_gamma_raw receives live gradient signal
    with torch.no_grad():
        for blk_k in m_tr.blocks:
            w_r = torch.randn_like(m_tr.blocks[blk_k].out_proj.weight_re) * 0.05
            w_i = torch.randn_like(m_tr.blocks[blk_k].out_proj.weight_im) * 0.05
            m_tr.blocks[blk_k].out_proj.weight_re.copy_(w_r)
            m_tr.blocks[blk_k].out_proj.weight_im.copy_(w_i)
            m_eg.blocks[blk_k].out_proj.weight_re.copy_(w_r)
            m_eg.blocks[blk_k].out_proj.weight_im.copy_(w_i)

    loss_tr2 = m_tr.forward_loss(x_t, y_t, eval_mode=False)
    loss_eg2 = m_eg.forward_loss(x_t, y_t, eval_mode=False)
    assert abs(float(loss_tr2.item()) - float(loss_eg2.item())) <= W110_PARITY_ATOL

    loss_tr2.backward()
    loss_eg2.backward()
    g_tr = m_tr.blocks["0"].attn_gamma_raw.grad
    g_eg = m_eg.blocks["0"].attn_gamma_raw.grad
    assert g_tr is not None and g_eg is not None
    assert float(g_tr.abs().min().item()) > 0.0
    assert float((g_tr - g_eg).abs().max().item()) <= W110_PARITY_ATOL
    assert abs(float(m_tr.readout.b_raw.grad.item()) - float(m_eg.readout.b_raw.grad.item())) <= W110_PARITY_ATOL

    # Cross-check exact NumPy Wave 110 SU(2) skip & capped beta_eff references (0 JAX needed)
    xd = rng.standard_normal((2, 16, 128)).astype(np.float32)
    xe = rng.standard_normal((2, 16, 128)).astype(np.float32)
    st = rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32)
    sp = rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32)
    out_np = apply_su2_cayley_mirror_skip_np(xd, xe, st, sp, 4)
    out_pt = apply_su2_cayley_mirror_skip_torch(
        torch.from_numpy(xd).to(device), torch.from_numpy(xe).to(device),
        torch.from_numpy(st).to(device), torch.from_numpy(sp).to(device), 4,
    ).cpu().numpy()
    assert float(np.max(np.abs(out_np - out_pt))) <= 1.0e-5
    for bv in (-2.0, 0.0, 1.5, 6.0):
        b_np = compute_capped_beta_eff_np(bv, 1536)
        b_pt = float(compute_capped_beta_eff_torch(torch.tensor(bv, device=device), 1536).item())
        assert abs(b_np - b_pt) <= 1.0e-5


def test_wave110_cuda_purity_int8_and_riemannian_optim() -> None:
    """Verify `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, `NS-2` orthogonality, & step-skip guard."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _tiny_cuda_cfg(skip_mode="su2_cayley", mtp_weight=0.20, bf16=(device.type == "cuda"))
    model = init_wave110_cuda_model(cfg, seed=1102, device=device)

    buckets = partition_wave110_cuda_params(model)
    assert buckets["blocks.3.compact_wy.proj_k.weight_re"] == "complex_unitary_re"
    assert buckets["mtp_unitary.weight_re"] == "complex_unitary_re"
    assert buckets["readout.p_tail"] == "real_unitary"
    assert buckets["blocks.0.attn_gamma_raw"] == "attn_gamma"

    x = torch.randint(0, cfg.readout_cfg.vocab_size, (2, 32), device=device, dtype=torch.long)
    y = torch.randint(0, cfg.readout_cfg.vocab_size, (2, 32), device=device, dtype=torch.long)

    with StrictQuantumDispatchMode():
        loss = model.forward_loss(x, y, eval_mode=False)
        loss.backward()

    def _iso_err(wr_t: torch.Tensor, wi_t: torch.Tensor) -> float:
        wr, wi = wr_t.float(), wi_t.float()
        gr = wr.T @ wr + wi.T @ wi
        gi = wr.T @ wi - wi.T @ wr
        eye = torch.eye(gr.size(0), device=device)
        return float(torch.sqrt(((gr - eye) ** 2 + gi ** 2).mean()).item())

    wy_k = model.blocks["3"].compact_wy.proj_k
    wy_init_err = _iso_err(wy_k.weight_re, wy_k.weight_im)

    opt = Wave110CudaRiemannianOptimizer(model, cfg.d_c, Wave110CudaOptimConfig())
    ema = Wave110CudaAsyncManifoldEma(update_every_tokens=1)
    for step_i in range(5):
        if step_i > 0:
            opt.zero_grad()
            model.forward_loss(x, y, eval_mode=False).backward()
        res = opt.step()
        assert not res["skipped"]
    ema.maybe_update(model, 64, force=True)

    # Polar-initialized mtp_unitary & stiefel_up stay strictly on manifold (< 5e-3); Xavier compact_wy.proj_k contracts rapidly
    assert model.mtp_unitary is not None
    assert _iso_err(model.mtp_unitary.weight_re, model.mtp_unitary.weight_im) < 5.0e-3
    assert _iso_err(model.blocks["0"].mlp.stiefel_up_re, model.blocks["0"].mlp.stiefel_up_im) < 5.0e-3
    assert _iso_err(wy_k.weight_re, wy_k.weight_im) < wy_init_err * 0.20

    # Check isfinite step-skip protection
    model.blocks["0"].attn_gamma_raw.grad = torch.full_like(model.blocks["0"].attn_gamma_raw, float("nan"))
    res_skip = opt.step()
    assert res_skip["skipped"] is True and opt.skipped_steps == 1

    # Check INT8_DELTA == 0.0 and EMA export
    int8_res = measure_wave110_cuda_int8_reload_delta(model, x, y)
    assert int8_res["int8_reload_max_delta"] == 0.0
    ema_sd = ema.export_state_dict()
    ema.close()
    assert "mtp_unitary.weight_re" in ema_sd
