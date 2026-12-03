"""Tier-5 white-box adversarial unit & boundary tests for Wave 102 (`CUDA_VISIBLE_DEVICES=""`)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig, tpu_flash_born_attention
from qdlblocks.layers.wave102_unbounded_factored_readout import (
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
    homodyne_rescaled_intens_and_nll,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.optim.wave102_xla_optimizers import (
    Wave102CPUEmaOffloader,
    Wave102OptimConfig,
    Wave102XLAStiefelMuon,
    blend_wave102_spectral_soup,
    build_wave102_xla_optimizers,
    compute_beta_lr_multiplier,
    partition_wave102_parameters,
    preallocate_optimizer_buffers_,
    step_optimizers_in_graph_,
)
from qdlblocks_jax.wave102_optax_muon import Wave102JaxCPUEmaOffloader, Wave102JaxOptimConfig
from qdlblocks_jax.wave102_pallas_quantum_gpt import (
    Wave102JaxModelConfig,
    Wave102JaxReadoutConfig,
    init_wave102_jax_params,
    jax_params_to_torch_state_dict,
    torch_state_dict_to_jax_params,
)
from scripts import eval_downstream_ar as eda
from scripts import eval_wave102_test_time_and_downstream as ettt

T5_ATTN_TOL: float = 1.0e-12
T5_CARRY_TOL: float = 1.0e-4
T5_EXTREME_B_RAW: float = 500_000.0
T5_FREEZE_STEPS: int = 100
T5_RAMP_STEPS: int = 400
T5_SMALL_DC: int = 16
T5_MED_DC: int = 32
T5_VOCAB: int = 32
T5_PAD_VOCAB: int = 48
T5_PHASE_TOL_RAD: float = 1.0e-4


def _brute_force_born_f64(
    q_ri: tuple[torch.Tensor, torch.Tensor],
    k_ri: tuple[torch.Tensor, torch.Tensor],
    v_ri: tuple[torch.Tensor, torch.Tensor],
    doc_ids: torch.Tensor,
    meta: tuple[int, torch.Tensor | None, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    win, vac_floor, vac_eps = meta
    qr, qi = q_ri[0].double(), q_ri[1].double()
    kr, ki = k_ri[0].double(), k_ri[1].double()
    vr, vi = v_ri[0].double(), v_ri[1].double()
    s_re = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
    s_im = torch.matmul(qi, kr.transpose(-1, -2)) - torch.matmul(qr, ki.transpose(-1, -2))
    mag_sq = s_re * s_re + s_im * s_im
    u_raw = mag_sq * mag_sq
    seq_t = qr.size(2)
    pos = torch.arange(seq_t, dtype=torch.int64)
    causal = pos[:, None] >= pos[None, :]
    if win > 0:
        causal = causal & ((pos[:, None] - pos[None, :]) < int(win))
    mask = causal[None, None, :, :] & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
    w = torch.where(mask, u_raw, torch.zeros_like(u_raw))
    s_sum = w.sum(dim=-1, keepdim=True)
    if vac_floor is None:
        vac = torch.zeros_like(s_sum)
    elif vac_floor.ndim == 0:
        vac = vac_floor.double().view(1, 1, 1, 1)
    elif vac_floor.numel() == qr.size(1):
        vac = vac_floor.double().view(1, qr.size(1), 1, 1)
    else:
        vac = vac_floor.double()
    denom = (s_sum + vac).clamp_min(float(vac_eps))
    return torch.matmul(w, vr) / denom, torch.matmul(w, vi) / denom


def _make_small_wave102(
    topo: str = "unlooped_8l",
    mlp: str = "dense_4x",
    d_c: int = T5_SMALL_DC,
) -> Wave102XLAAndLoopedQuantumGPT:
    cfg = Wave102ModelConfig(
        d_c=d_c,
        n_heads=2,
        num_ve_banks=1,
        topology_mode=topo,
        mlp_mode=mlp,
        attn_cfg=TpuBornAttnConfig(window_size=8, block_q=8, block_k=8),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=2 * d_c,
            vocab_size=T5_VOCAB,
            vocab_pad=T5_VOCAB,
            proj_dim=8,
            chunk_tokens=8,
        ),
        bos_token_id=0,
        bfloat16_weights=False,
    )
    return Wave102XLAAndLoopedQuantumGPT(cfg)


@pytest.mark.parametrize(
    ("seq_t", "bq", "bk", "win", "docs"),
    [
        (19, 7, 13, 5, [[-1, -1, 5, 5, -1, 5, 5, 0, 0, 9, 9, 9, -3, -3, 2, 2, 2, 2, 1]]),
        (17, 4, 8, 1, [[0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 5, 6, 7]]),
        (15, 4, 6, 64, [list(range(15))]),
        (13, 5, 3, 0, [[7] * 13]),
    ],
)
def test_t5_01_born_attn_nondivisible_tiles_and_extreme_docs(
    seq_t: int,
    bq: int,
    bk: int,
    win: int,
    docs: list[list[int]],
) -> None:
    torch.manual_seed(42)
    shape = (1, 2, seq_t, 8)
    qr = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    qi = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    kr = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    ki = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    vr = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    vi = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    vf = torch.tensor([0.1, 0.25], dtype=torch.float64, requires_grad=True)
    doc_t = torch.tensor(docs, dtype=torch.int64)
    cfg = TpuBornAttnConfig(window_size=win, block_q=bq, block_k=bk, vac_eps=1.0e-6)

    or_k, oi_k = tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, aux_tensors=(doc_t, vf))
    or_r, oi_r = _brute_force_born_f64((qr, qi), (kr, ki), (vr, vi), doc_t, (win, vf, 1.0e-6))
    assert (or_k - or_r).abs().max().item() < T5_ATTN_TOL
    assert (oi_k - oi_r).abs().max().item() < T5_ATTN_TOL

    go_r = torch.randn_like(or_r)
    go_i = torch.randn_like(oi_r)
    (or_k * go_r + oi_k * go_i).sum().backward()
    grads_k = [t.grad.clone() for t in (qr, qi, kr, ki, vr, vi, vf)]
    for t in (qr, qi, kr, ki, vr, vi, vf):
        t.grad.zero_()
    (or_r * go_r + oi_r * go_i).sum().backward()
    for gk, gr in zip(grads_k, [t.grad for t in (qr, qi, kr, ki, vr, vi, vf)]):
        assert gr is not None
        assert (gk - gr).abs().max().item() < T5_ATTN_TOL


def test_t5_02_born_attn_denom_clamp_boundary_and_bf16_vac_shapes() -> None:
    qr = torch.full((1, 2, 4, 4), 1.0e-4, dtype=torch.float64, requires_grad=True)
    qi = torch.zeros((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    kr = torch.full((1, 2, 4, 4), 1.0e-4, dtype=torch.float64, requires_grad=True)
    ki = torch.zeros((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    vr = torch.ones((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    vi = torch.ones((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    vf = torch.tensor([1.0e-12, 1.0], dtype=torch.float64, requires_grad=True)
    ds = torch.zeros((1, 4), dtype=torch.int64)
    or_s, oi_s = tpu_flash_born_attention(
        qr, qi, kr, ki, vr, vi, TpuBornAttnConfig(vac_eps=1.0e-6), aux_tensors=(ds, vf)
    )
    (or_s + oi_s).sum().backward()
    assert vf.grad is not None
    assert vf.grad[0].item() == 0.0
    assert torch.isfinite(vf.grad).all()

    for vf_shape in ((), (2,), (1, 2, 1, 1)):
        z = torch.zeros((1, 2, 8, 4), dtype=torch.bfloat16, requires_grad=True)
        v_one = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16, requires_grad=True)
        vf_bf = torch.full(vf_shape, 1.0e-8, dtype=torch.bfloat16, requires_grad=True)
        o_r, o_i = tpu_flash_born_attention(
            z, z, z, z, v_one, v_one, TpuBornAttnConfig(), aux_tensors=(torch.zeros(1, 8, dtype=torch.int64), vf_bf)
        )
        (o_r + o_i).float().sum().backward()
        assert vf_bf.grad is not None and torch.isfinite(vf_bf.grad).all()


def test_t5_03_readout_all_ignore_oob_proj0_int8_ste_and_collinear() -> None:
    torch.manual_seed(123)
    for y_t in (
        torch.full((2, 4), -100, dtype=torch.int64),
        torch.tensor([[0, T5_VOCAB, 99, -1], [5, -100, T5_VOCAB - 1, 40]], dtype=torch.int64),
    ):
        ro = Wave102UnboundedFactoredReadout(
            FactoredReadoutConfig(d_model_ri=64, vocab_size=T5_VOCAB, vocab_pad=T5_VOCAB, proj_dim=16, chunk_tokens=16)
        )
        h = torch.randn(2, 4, 64, requires_grad=True)
        loss = ro.forward_loss(h, y_t, eval_mode=False)
        loss.backward()
        assert torch.isfinite(loss)
        assert h.grad is not None and torch.isfinite(h.grad).all()

    ro_p0 = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(d_model_ri=64, vocab_size=T5_VOCAB, vocab_pad=T5_VOCAB, proj_dim=0, chunk_tokens=16)
    )
    h1 = torch.randn(2, 5, 64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    y = torch.randint(0, T5_VOCAB, (2, 5))
    l1 = ro_p0.forward_loss(h1, y, eval_mode=False)
    l1.backward()
    g1 = h1.grad.clone()
    ro_p0.zero_grad()
    l2 = ro_p0.forward_loss(h2, y, eval_mode=True)
    l2.backward()
    assert abs(l1.item() - l2.item()) < 1.0e-6
    assert (g1 - h2.grad).abs().max().item() < 1.0e-6

    ro_ste = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(
            d_model_ri=64, vocab_size=T5_VOCAB, vocab_pad=T5_PAD_VOCAB, proj_dim=16, chunk_tokens=16, enable_int8_ste=True
        )
    )
    with torch.no_grad():
        ro_ste.w_sub.mul_(10.0)
    h_s = torch.randn(2, 4, 64, requires_grad=True)
    ro_ste.forward_loss(h_s, torch.randint(0, T5_VOCAB, (2, 4)), eval_mode=False).backward()
    assert ro_ste.w_sub.grad is not None
    assert ro_ste.w_sub.grad[:T5_VOCAB].norm().item() > 0.0
    assert ro_ste.w_sub.grad[T5_VOCAB:].norm().item() == 0.0

    ro_deg = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(d_model_ri=64, vocab_size=T5_VOCAB, vocab_pad=T5_PAD_VOCAB, proj_dim=16, chunk_tokens=16)
    )
    with torch.no_grad():
        ro_deg.w_sub.zero_()
        ro_deg.w_sub[0].fill_(1.0)
        ro_deg.w_sub[1:T5_VOCAB].copy_(ro_deg.w_sub[0:1].expand(T5_VOCAB - 1, -1))
    l_deg = ro_deg.forward_loss(torch.randn(2, 4, 64), torch.randint(0, T5_VOCAB, (2, 4)))
    assert abs(l_deg.item() - math.log(T5_VOCAB)) < 1.0e-4


def test_t5_04_readout_and_eval_log_rescaling_prevents_fp32_overflow() -> None:
    """Enforces C1 fix: log-space `u_max_1d` rescaling across readout + all PyTorch evaluators."""
    torch.manual_seed(0)
    m = _make_small_wave102()
    with torch.no_grad():
        m.readout.b_raw.fill_(T5_EXTREME_B_RAW)
    idx = torch.randint(0, T5_VOCAB, (2, 8))
    tgt = torch.randint(0, T5_VOCAB, (2, 8))

    h_f = m.forward_features(idx)
    loss_tr = m.readout.forward_loss(h_f, tgt, eval_mode=False)
    assert torch.isfinite(loss_tr), f"Readout forward_loss overflowed at b_raw={T5_EXTREME_B_RAW}: {loss_tr.item()}"

    ev_nll, _, _ = m.eval_chunked_logits_loss_top1(h_f.detach(), tgt)
    assert math.isfinite(ev_nll), f"eval_chunked_logits_loss_top1 overflowed: {ev_nll}"

    nll_ar, _ = eda.compute_batch_per_token_nll_and_top1(m, idx, tgt, eval_vocab_chunk=16)
    assert torch.isfinite(nll_ar).all(), "eval_downstream_ar overflowed at extreme b_raw"

    base_st = ettt._extract_readout_base_state(m.readout, h_f.detach())
    r_val = torch.matmul(base_st.xc_proj[:8].float(), base_st.w_valid_t.float())
    yc = tgt.reshape(-1)[:8]
    _, nll_p4 = ettt._compute_rval_intens_and_nll(
        r_val, base_st, (0, 8), yc, (yc >= 0) & (yc < T5_VOCAB), (1.0, 0.0)
    )
    assert torch.isfinite(nll_p4).all(), "P4 _compute_rval_intens_and_nll overflowed at extreme b_raw"

    for fock_pi in (None, torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float32)):
        up_m = torch.tensor([[2.0, 3.0, 1.0e12]], dtype=torch.float32, requires_grad=True)
        w_pos_m = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        col_v = torch.tensor([[True, True, False]])
        _, nll_m = homodyne_rescaled_intens_and_nll(
            up_m, w_pos_m, torch.tensor([0], dtype=torch.int64), 1.0e-12, col_valid=col_v, fock_pi=fock_pi
        )
        assert torch.isfinite(nll_m).all()
        nll_m.sum().backward()
        assert up_m.grad is not None and torch.isfinite(up_m.grad).all()
        assert up_m.grad[0, 2].item() == 0.0


def test_t5_05_in_graph_adamw_matches_eager_during_beta_freeze() -> None:
    """Enforces H1 fix: `_adamw_tensors_in_graph_` must not mutate frozen `b_raw` AdamW state."""
    torch.manual_seed(7)
    opt_cfg = Wave102OptimConfig(
        beta_freeze_steps=T5_FREEZE_STEPS,
        beta_ramp_steps=T5_RAMP_STEPS,
        muon_lr=0.01,
        adam_lr=1.0e-3,
        beta_lr=1.0e-2,
        ema_update_every=1,
    )
    m_e = _make_small_wave102()
    m_g = copy.deepcopy(m_e)
    b_e = build_wave102_xla_optimizers(m_e, opt_cfg)
    b_g = build_wave102_xla_optimizers(m_g, opt_cfg)
    preallocate_optimizer_buffers_(m_g, b_g["muon"], b_g["adamw"])
    idx = torch.randint(0, T5_VOCAB, (2, 8))
    tgt = torch.randint(0, T5_VOCAB, (2, 8))
    for step_num in (1, 2, T5_FREEZE_STEPS + 1):
        m_e.zero_grad()
        m_g.zero_grad()
        m_e.forward_loss(idx, tgt).backward()
        m_g.forward_loss(idx, tgt).backward()
        b_e["step_fn"](step_num)
        bm = compute_beta_lr_multiplier(step_num, opt_cfg)
        step_optimizers_in_graph_(
            m_g,
            b_g["muon"],
            b_g["adamw"],
            step_t=torch.tensor(step_num, dtype=torch.int64),
            beta_mult_t=torch.tensor(bm, dtype=torch.float32),
        )
    assert abs(m_e.readout.b_raw.item() - m_g.readout.b_raw.item()) < 1.0e-6


def test_t5_06_ema_phase_precision_and_jax_uint16_bf16_offloader() -> None:
    """Enforces M2 + C2 fixes: FP32 `phase_fp32` EMA staging & `uint16` BF16 bitcast unpack/repack."""
    m_ema = _make_small_wave102()
    with torch.no_grad():
        for name, p in m_ema.named_parameters():
            if "phase_fp32" in name:
                p.fill_(math.pi - 0.025)
    ema = Wave102CPUEmaOffloader(m_ema, cfg=Wave102OptimConfig(ema_update_every=1), tokens_per_step=1000.0)
    ema.update(step=1, total_steps=10)
    orig = {n: p.detach().clone() for n, p in m_ema.named_parameters() if "phase_fp32" in n}
    with ema.average_parameters(slot="fast"):
        for n, p in m_ema.named_parameters():
            if "phase_fp32" in n:
                assert (orig[n] - p).abs().max().item() < T5_PHASE_TOL_RAD

    j_cfg = Wave102JaxModelConfig(
        d_c=T5_MED_DC,
        n_heads=4,
        num_ve_banks=1,
        topology_mode="unlooped_8l",
        mlp_mode="dense_4x",
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=2 * T5_MED_DC, vocab_size=64, vocab_pad=64, proj_dim=16),
        bfloat16_weights=True,
    )
    j_params = init_wave102_jax_params(j_cfg, seed=0)
    j_ema = Wave102JaxCPUEmaOffloader(cfg=Wave102JaxOptimConfig(ema_update_every=1))
    j_ema.update(j_params, step=1)
    resolved = j_ema.resolve_ema_params(j_params, slot="fast")
    assert resolved["readout"]["w_sub"].dtype == np.uint16
    assert np.array_equal(resolved["readout"]["w_sub"], j_params["readout"]["w_sub"])


def test_t5_07_partition_all_topologies_stiefel_lr0_and_spectral_soup() -> None:
    """Enforces 100% parameter partitioning (`4x2`), rank-0 soup safety, and `M1` `lr=0` Stiefel fix."""
    for topo in ("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"):
        for mlp in ("dense_4x", "tebd_8x"):
            mt = _make_small_wave102(topo=topo, mlp=mlp, d_c=T5_MED_DC)
            parts = partition_wave102_parameters(mt)
            ids_req = {id(p) for p in mt.parameters() if p.requires_grad}
            ids_part = {id(p) for v in parts.values() for p in v}
            assert ids_req == ids_part

    for mlp in ("dense_4x", "tebd_8x"):
        ma = _make_small_wave102(topo="looped_k3", mlp=mlp, d_c=T5_MED_DC)
        mb = _make_small_wave102(topo="looped_k3", mlp=mlp, d_c=T5_MED_DC)
        with torch.no_grad():
            for name, p in mb.named_parameters():
                if "phase_fp32" in name:
                    p.copy_(ma.state_dict()[name] + math.pi)
                elif p.ndim >= 2 and min(p.shape[-2:]) >= 4:
                    p.zero_()
        for alpha in (0.0, 0.5, 1.0):
            blended, _ = blend_wave102_spectral_soup(ma.state_dict(), mb.state_dict(), alpha=alpha)
            assert all(torch.isfinite(v).all() for v in blended.values() if v.is_floating_point())

    p_st = torch.randn(2, 8, 8, requires_grad=True)
    opt_st = Wave102XLAStiefelMuon([{"params": [p_st], "stiefel_penalty": 0.05}], lr=0.0)
    (p_st ** 2).sum().backward()
    p_before = p_st.detach().clone()
    opt_st.step()
    assert (p_st - p_before).abs().max().item() == 0.0


def test_t5_08_carry_non_bos_boundary_and_tiny_tebd8x() -> None:
    for topo in ("unlooped_8l", "looped_k3"):
        mc = _make_small_wave102(topo=topo, mlp="dense_4x", d_c=T5_MED_DC).eval()
        torch.manual_seed(99)
        idx_full = torch.randint(1, T5_VOCAB, (1, 64))
        idx_full[0, 0] = 0
        idx_full[0, 45] = 0
        carry_cfg = ettt.CarryEvalConfig(
            seq_len=64, batch_size=1, local_kv_carry=256, global_kv_carry=256, no_triton=True
        )
        with torch.no_grad():
            h_full = mc.forward_features(idx_full)
            for split in (20, 32):
                st = ettt.CarryEvalState()
                h_c1 = ettt.forward_trunk_with_carry(mc, idx_full[:, :split], st, carry_cfg)
                h_c2 = ettt.forward_trunk_with_carry(mc, idx_full[:, split:], st, carry_cfg)
                assert (torch.cat((h_c1, h_c2), dim=1) - h_full).abs().max().item() < T5_CARRY_TOL
            st1 = ettt.CarryEvalState()
            h_1 = torch.cat(
                [ettt.forward_trunk_with_carry(mc, idx_full[:, t : t + 1], st1, carry_cfg) for t in range(8)],
                dim=1,
            )
            assert (h_1 - h_full[:, :8]).abs().max().item() < T5_CARRY_TOL

    m_tebd = Wave102XLAAndLoopedQuantumGPT(
        Wave102ModelConfig(
            d_c=8,
            n_heads=2,
            num_ve_banks=0,
            topology_mode="unlooped_8l",
            mlp_mode="tebd_8x",
            attn_cfg=TpuBornAttnConfig(window_size=4, block_q=4, block_k=4),
            readout_cfg=FactoredReadoutConfig(
                d_model_ri=16, vocab_size=T5_VOCAB, vocab_pad=T5_VOCAB, proj_dim=0, chunk_tokens=8
            ),
            bfloat16_weights=False,
        )
    )
    x_t = torch.randint(0, T5_VOCAB, (1, 6))
    l_t = m_tebd.forward_loss(x_t, x_t)
    l_t.backward()
    assert torch.isfinite(l_t)


def test_t5_09_jax_p12_bipartite_guard_and_bridge_key_validation() -> None:
    """Enforces H4 + L1 fixes: JAX `P12` `bipartite_mat_dim` guard & extra-key rejection."""
    with pytest.raises(ValueError):
        Wave102JaxModelConfig(
            d_c=64,
            n_heads=4,
            bipartite_mat_dim=4,
            num_ve_banks=1,
            topology_mode="unlooped_8l",
            mlp_mode="dense_4x",
            readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, vocab_size=64, vocab_pad=64, proj_dim=16),
            bfloat16_weights=False,
        )

    j_cfg = Wave102JaxModelConfig(
        d_c=T5_MED_DC,
        n_heads=4,
        num_ve_banks=1,
        topology_mode="unlooped_8l",
        mlp_mode="dense_4x",
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=2 * T5_MED_DC, vocab_size=64, vocab_pad=64, proj_dim=16),
        bfloat16_weights=False,
    )
    sd = jax_params_to_torch_state_dict(init_wave102_jax_params(j_cfg, seed=0))
    for bad_key in (
        "unexpected_extra_tensor",
        "blocks.0.unexpected_sub.weight",
        "blocks.weight",
        "read_in.fat_readin.unexpected.phase_fp32",
    ):
        sd_bad = dict(sd)
        sd_bad[bad_key] = torch.zeros(2, 2)
        with pytest.raises(KeyError):
            torch_state_dict_to_jax_params(sd_bad)

    with pytest.raises(KeyError):
        torch_state_dict_to_jax_params({})
    for req_key in ("readout.b_raw", "readout.lo_bias", "readout.w_sub", "blocks.0.block_lambdas"):
        sd_miss = dict(sd)
        del sd_miss[req_key]
        with pytest.raises(KeyError):
            torch_state_dict_to_jax_params(sd_miss)

    for topo in ("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"):
        for mlp in ("dense_4x", "tebd_8x"):
            cfg_rt = Wave102JaxModelConfig(
                d_c=T5_MED_DC,
                n_heads=4,
                num_ve_banks=0 if topo == "looped_k3" else 1,
                topology_mode=topo,
                mlp_mode=mlp,
                readout_cfg=Wave102JaxReadoutConfig(
                    d_model_ri=2 * T5_MED_DC,
                    vocab_size=64,
                    vocab_pad=64,
                    proj_dim=0 if mlp == "tebd_8x" else 16,
                ),
                bfloat16_weights=False,
            )
            rt = torch_state_dict_to_jax_params(jax_params_to_torch_state_dict(init_wave102_jax_params(cfg_rt, seed=1)))
            assert "readout" in rt and "read_in" in rt

    pt_loop = _make_small_wave102(topo="looped_k3", mlp="dense_4x", d_c=T5_MED_DC)
    rt_pt = torch_state_dict_to_jax_params(pt_loop.state_dict())
    assert "core_blocks" in rt_pt and "prelude_blocks" in rt_pt and "coda_blocks" in rt_pt


def test_t5_10_eval_cli_offline_flag_empty_continuations_and_short_val() -> None:
    """Enforces H2, H3, and M3 fixes across `eval_downstream_ar` & `eval_wave102_test_time_and_downstream`."""
    m = _make_small_wave102().eval()
    d_cfg = eda.DownstreamEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk=16)

    res_both_empty = eda.score_sequence_continuations(m, pairs=[([], [])], eval_cfg=d_cfg)
    assert res_both_empty == [(0.0, 0, False)]

    res_empty_cont = eda.score_sequence_continuations(m, pairs=[([1, 2, 3], [])], eval_cfg=d_cfg)
    assert res_empty_cont == [(0.0, 0, False)]

    args_off = eda.parse_cli_args(["--checkpoint", "foo.pt", "--no-offline-fallback"])
    assert args_off.downstream_cfg.offline_fallback is False

    for mod in (eda, ettt):
        args_alias = mod.parse_cli_args(["--checkpoint", "foo.pt", "--out-json", "bar.json"])
        assert str(args_alias.json_out) == "bar.json"

    res_len1 = ettt._run_stream_group(
        m,
        torch.randint(1, T5_VOCAB, (1,), dtype=torch.int64),
        ettt.Shard0EvalRunSpec(max_tokens=16, evaluate_rep64k=False, verify_zero_peek=False),
        ettt.CarryEvalConfig(seq_len=8, batch_size=2, eval_vocab_chunk_size=16, no_triton=True),
        [("base", (1.0, 0.0))],
    )
    assert res_len1["base"]["eval_tokens"] == 0

    rare_spec = eda.TokenBatchEvalSpec(max_rare_tokens=16, zipf_source="bpe_rank_zipf", bos_token_id=0)
    for n_tok, exp_eval in ((0, 0), (1, 0), (2, 1)):
        v_src = torch.randint(1, T5_VOCAB, (n_tok,), dtype=torch.int64)
        res_rare = eda.evaluate_rare_rep_and_zipf_deciles(m, rare_spec, d_cfg, val_override=v_src)
        assert res_rare["eval_tokens"] == exp_eval
        assert math.isfinite(res_rare["zipf_deciles"]["common_d0_d2_ce"])
        assert math.isfinite(res_rare["zipf_deciles"]["rare_d7_d9_ce"])
        if exp_eval == 0:
            assert res_rare["zipf_deciles"]["common_d0_d2_ce"] == 0.0
            assert res_rare["rare_repetition"]["combined_first_nll"] == 0.0
    res_zero_budget = eda.evaluate_rare_rep_and_zipf_deciles(
        m,
        eda.TokenBatchEvalSpec(max_rare_tokens=0, zipf_source="bpe_rank_zipf", bos_token_id=0),
        d_cfg,
        val_override=torch.randint(1, T5_VOCAB, (16,), dtype=torch.int64),
    )
    assert res_zero_budget["eval_tokens"] == 0
