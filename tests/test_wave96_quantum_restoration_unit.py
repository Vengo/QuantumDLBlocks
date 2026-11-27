"""Unit Tests for Wave 96 Milestone M1 Quantum Architecture Restoration (`EXPERIMENT_PLAN_116.md`).

Covers:
1. `Wave96BornGatedComplexMLP`: exact U(1) equivariance (`fp32` & `bf16`), `gradcheck`, `0` `relu`.
2. `Wave96BipartiteMatrixEntangler`: `(U_A x U_B) Psi` 2-GEMM parity vs explicit Kronecker,
   McWeeny idempotency, eval-only `rho_A` purity/entropy (`0` train `linalg_eigh`).
3. `Wave96BornPOVMReadout`: `float64` `gradcheck` on `Wave96BornPOVMCEFn`, Triton vs eager parity,
   `50,304` padding zeroing, `ignore_index` & `token_weights`, `per_token_nll_detached` vs
   `eval_chunked_logits_loss_top1`, `0` forbidden ops.
4. `Wave96ChunkwiseCompactWYHouseholder`: exact chunkwise vs sequential parity across `T in
   {1, 15, 31, 32, 33, 63, 64, 65}` with mid-chunk `<BOS>` resets, norm preservation,
   non-commutativity, and `Wave96KVCache` AR/speculative-block parity.
5. `Wave96KroneckerInt8ReadIn` & `Wave96QuantumSpeedrunGPT`: `INT8_DELTA == 0.0`, `<BOS>` smear
   isolation, `100%` optimizer param coverage, Born decoding (`0` `softmax`), `0` Dynamo breaks.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig
from qdlblocks.benchmarks.wave96_speedrun_adapter import (
    Wave96ProgressiveSequenceCurriculum,
    Wave96SpeedrunAdapter,
    resolve_wave96_preset,
)
from qdlblocks.layers.wave96_born_povm_readout import (
    Wave96BornPOVMCEFn,
    Wave96BornPOVMConfig,
    Wave96BornPOVMReadout,
)
from qdlblocks.layers.wave96_quantum_blocks import (
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96BornGatedComplexMLP,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96KroneckerInt8ReadIn,
    Wave96Psi0Highway,
    Wave96ReadInConfig,
)
from qdlblocks.models.wave96_quantum_speedrun_gpt import (
    Wave96KVCache,
    Wave96QuantumConfig,
    Wave96QuantumSpeedrunGPT,
    compute_wave96_doc_ids,
)
from qdlblocks.optim.wave96_optimizers import (
    build_wave96_optimizers,
    partition_wave96_parameters,
    wrap_wave96_phases_,
)
from tests.wave96_e2e_helpers import (
    bipartite_local_unitaries_ri,
    phase_rotate_ri,
    sequential_householder_apply_ri,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
U1_TOL_FP32: float = 1.0e-6
U1_TOL_BF16: float = 2.0e-2
WY_SEQ_PARITY_TOL: float = 1.0e-5
UNIT_TEST_SEED: int = 9601


@pytest.mark.parametrize("theta", [0.0, 0.41, math.pi / 2.0, -1.85])
def test_born_gated_complex_mlp_u1_equivariance_and_gradcheck(theta: float) -> None:
    """Verify exact U(1) equivariance in fp32/bf16, finite-diff gradcheck, and 0 forbidden ops."""
    torch.manual_seed(UNIT_TEST_SEED)
    mlp = Wave96BornGatedComplexMLP(16, mlp_expansion=2.0, bfloat16_weights=False)
    x_re = torch.randn(2, 6, 16)
    x_im = torch.randn(2, 6, 16)
    rx_re, rx_im = phase_rotate_ri(x_re, x_im, theta)

    with StrictQuantumDispatchMode() as mode:
        y = mlp(torch.cat((x_re, x_im), dim=-1))
        ry = mlp(torch.cat((rx_re, rx_im), dim=-1))
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []

    y_re, y_im = y.detach().chunk(2, dim=-1)
    ry_re, ry_im = ry.detach().chunk(2, dim=-1)
    exp_re, exp_im = phase_rotate_ri(y_re, y_im, theta)
    assert float((ry_re - exp_re).abs().max()) < U1_TOL_FP32
    assert float((ry_im - exp_im).abs().max()) < U1_TOL_FP32

    if theta == 0.41:
        mlp_64 = Wave96BornGatedComplexMLP(4, mlp_expansion=2.0, bfloat16_weights=False).double()
        x_64 = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(mlp_64, (x_64,), eps=1.0e-6, atol=1.0e-4)

        mlp_bf = Wave96BornGatedComplexMLP(32, mlp_expansion=2.0, bfloat16_weights=True).to(dtype=torch.bfloat16)
        xb_r = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        xb_i = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        rxb_r, rxb_i = phase_rotate_ri(xb_r.float(), xb_i.float(), theta)
        yb_r, yb_i = mlp_bf(torch.cat((xb_r, xb_i), dim=-1)).detach().float().chunk(2, dim=-1)
        ryb_r, ryb_i = mlp_bf(torch.cat((rxb_r.bfloat16(), rxb_i.bfloat16()), dim=-1)).detach().float().chunk(2, dim=-1)
        exb_r, exb_i = phase_rotate_ri(yb_r, yb_i, theta)
        assert float((ryb_r - exb_r).abs().max()) < U1_TOL_BF16
        assert float((ryb_i - exb_i).abs().max()) < U1_TOL_BF16


def test_bipartite_matrix_entangler_2gemm_parity_mcweeny_and_rdm() -> None:
    """Verify `(U_A x U_B) Psi` 2-GEMM parity, McWeeny idempotency, and eval-only `rho_A`."""
    torch.manual_seed(UNIT_TEST_SEED + 1)
    ent = Wave96BipartiteMatrixEntangler(Wave96BipartiteConfig(d_c=64, mat_dim=8, num_mat_heads=1, bfloat16_weights=False))
    psi_re = torch.randn(1, 5, 8, 8)
    psi_im = torch.randn(1, 5, 8, 8)
    out_r, out_i = ent._apply_local_unitaries(psi_re, psi_im, torch.float32)
    ref_r, ref_i = bipartite_local_unitaries_ri(
        psi_re[0], psi_im[0], (ent.u_a_re[0], ent.u_a_im[0]), (ent.u_b_re[0], ent.u_b_im[0])
    )
    assert float((out_r[0] - ref_r).abs().max()) < 1.0e-5
    assert float((out_i[0] - ref_i).abs().max()) < 1.0e-5

    # McWeeny idempotency test on near-idempotent mixed Gram G
    ent_mcw = Wave96BipartiteMatrixEntangler(
        Wave96BipartiteConfig(d_c=512, mat_dim=32, num_mat_heads=1, use_mcweeny=True, bfloat16_weights=False)
    )
    assert ent_mcw.in_proj is not None and ent_mcw.out_proj is not None
    x_proj = torch.randn(1, 4, 1024, requires_grad=True)
    with StrictQuantumDispatchMode() as mode:
        y_proj = ent_mcw(x_proj)
        y_proj.square().mean().backward()
    assert mode.op_counts.get("aten.linalg_eigh", 0) == 0
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []

    p_r = torch.eye(8).unsqueeze(0).unsqueeze(0) * 0.7
    p_r[0, 0, 0, 0] = 0.95
    p_i = torch.zeros_like(p_r)
    m_r, m_i = ent._mcweeny_purify(p_r, p_i)
    g0 = p_r[0, 0].t() @ p_r[0, 0]
    g1 = m_r[0, 0].t() @ m_r[0, 0] + m_i[0, 0].t() @ m_i[0, 0]
    assert float((g1 - g1 @ g1).abs().max()) < float((g0 - g0 @ g0).abs().max())

    ent.eval()
    _ = ent(torch.randn(2, 6, 128))
    stats = ent.audit_bipartite_rho_a()
    assert 0.0 < stats["purity_a"] < 1.0 - 1.0e-4
    assert stats["entropy_a"] > 0.05


def test_born_povm_readout_gradcheck_padding_and_nll_parity() -> None:
    """Verify `Wave96BornPOVMCEFn` gradcheck, padding zeroing, `ignore_index`, & NLL parity."""
    torch.manual_seed(UNIT_TEST_SEED + 2)
    n_tok, d_c, v_pad, v_val = 5, 4, 16, 11
    xc = torch.randn(n_tok, 2 * d_c, dtype=torch.float64)
    xc = xc * torch.rsqrt(xc.square().sum(dim=-1, keepdim=True))
    xc.requires_grad_(True)
    w_eff = torch.randn(v_pad, 2 * d_c, dtype=torch.float64)
    w_eff[v_val:] = 0.0
    w_eff.requires_grad_(True)
    w_pos = (torch.rand(v_pad, dtype=torch.float64) + 0.2) * (torch.arange(v_pad) < v_val).double()
    w_pos.requires_grad_(True)
    alpha_b = torch.tensor(1.35, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 3, -100, v_val, 7], dtype=torch.long)
    t_weights = torch.tensor([1.0, 2.0, 1.0, 1.0, 0.5], dtype=torch.float64)
    meta = (v_val, 2, 3, 1.0e-4, False)

    assert torch.autograd.gradcheck(
        lambda a, b, c, d: Wave96BornPOVMCEFn.apply(a, b, c, d, targets, t_weights, meta),
        (xc, w_eff, w_pos, alpha_b),
        eps=1.0e-6,
        atol=1.0e-4,
    )

    ro = Wave96BornPOVMReadout(
        Wave96BornPOVMConfig(d_c=16, vocab_size=256, valid_vocab_size=240, chunk_tokens=8, bfloat16_weights=False)
    )
    x_in = torch.randn(2, 6, 32, requires_grad=True)
    y_in = torch.randint(0, 240, (2, 6))
    y_in[0, 2] = -100
    with StrictQuantumDispatchMode() as mode:
        loss = ro.forward_ce(x_in, y_in, ignore_index=-100)
        loss.backward()
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    assert ro.w_vocab is not None and ro.w_vocab.grad is not None
    assert float(ro.w_vocab.grad[240:].abs().max()) == 0.0

    with torch.no_grad():
        ro.eval()
        tok_nll = ro.per_token_nll_detached(x_in, y_in, ignore_index=-100)
        assert float(tok_nll[0, 2]) == 0.0
        nll_sum, _, valid_cnt = ro.eval_chunked_logits_loss_top1(x_in, y_in, eval_chunk_size=4)
        assert valid_cnt == 11
        assert abs(nll_sum - float(tok_nll.sum())) < 1.0e-4
        assert abs(float(loss) - nll_sum / float(valid_cnt)) < 1.0e-4
        probs = ro.compute_valid_probs(x_in)
        assert float(probs[..., 240:].abs().max()) == 0.0
        assert float((probs[..., :240].sum(dim=-1) - 1.0).abs().max()) < 1.0e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton Born POVM kernel parity check requires CUDA")
def test_born_povm_triton_vs_eager_cuda_parity() -> None:
    """Verify CUDA Triton `_wave96_born_povm_ce_inplace_kernel` matches `_eager_born_povm_ce_chunk`."""
    torch.manual_seed(UNIT_TEST_SEED + 3)
    dev = torch.device("cuda")
    cfg = Wave96BornPOVMConfig(d_c=64, vocab_size=50304, valid_vocab_size=50257, chunk_tokens=64, bfloat16_weights=False)
    ro_tri = Wave96BornPOVMReadout(cfg).to(dev)
    ro_eag = Wave96BornPOVMReadout(cfg).to(dev)
    ro_eag.load_state_dict(ro_tri.state_dict())

    x_a = torch.randn(2, 24, 128, device=dev, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    y = torch.randint(0, 50257, (2, 24), device=dev)
    y[0, 5] = -100
    w = torch.rand(2, 24, device=dev) + 0.5

    loss_tri = ro_tri.forward_ce(x_a, y, token_weights=w, use_triton_ce=True)
    loss_tri.backward()
    loss_eag = ro_eag.forward_ce(x_b, y, token_weights=w, use_triton_ce=False)
    loss_eag.backward()

    assert abs(float(loss_tri) - float(loss_eag)) < 1.0e-4
    assert x_a.grad is not None and x_b.grad is not None
    assert float((x_a.grad - x_b.grad).abs().max()) < 1.0e-4
    assert ro_tri.w_vocab is not None and ro_eag.w_vocab is not None
    assert ro_tri.w_vocab.grad is not None and ro_eag.w_vocab.grad is not None
    assert float((ro_tri.w_vocab.grad - ro_eag.w_vocab.grad).abs().max()) < 1.0e-4
    assert ro_tri.povm_theta.grad is not None and ro_eag.povm_theta.grad is not None
    assert float((ro_tri.povm_theta.grad - ro_eag.povm_theta.grad).abs().max()) < 1.0e-4


@pytest.mark.parametrize("seq_len", [1, 15, 31, 32, 33, 63, 64, 65])
def test_compact_wy_chunkwise_vs_sequential_and_bos_isolation(seq_len: int) -> None:
    """Verify exact chunkwise Compact-WY vs sequential unitary parity across chunk boundaries."""
    torch.manual_seed(UNIT_TEST_SEED + 10 + seq_len)
    wy = Wave96ChunkwiseCompactWYHouseholder(32, head_dim=16, chunk_size=32, bfloat16_weights=False)
    x = torch.randn(2, seq_len, 64)
    doc_ids = torch.zeros((2, seq_len), dtype=torch.int64)
    if seq_len >= 12:
        doc_ids[0, 5:] = 1
    if seq_len >= 35:
        doc_ids[0, 33:] = 2

    with torch.no_grad():
        v_re, v_im, tau_re, tau_im = wy._compute_reflectors_and_tau(x, torch.float32)
        out_wy = wy(x, doc_ids=doc_ids)

    out_re, out_im = out_wy.chunk(2, dim=-1)
    xr, xi = x.chunk(2, dim=-1)
    psi_r = xr.view(2, seq_len, wy.num_heads, wy.head_dim).transpose(1, 2)
    psi_i = xi.view(2, seq_len, wy.num_heads, wy.head_dim).transpose(1, 2)

    # Check every token j against sequential product of its own document
    for b_i in range(2):
        for t_j in range(seq_len):
            doc_val = int(doc_ids[b_i, t_j])
            start_t = t_j
            while start_t > 0 and int(doc_ids[b_i, start_t - 1]) == doc_val:
                start_t -= 1
            vr_seg = v_re[b_i : b_i + 1, :, start_t : t_j + 1, :].squeeze(0)
            vi_seg = v_im[b_i : b_i + 1, :, start_t : t_j + 1, :].squeeze(0)
            tr_seg = tau_re[b_i, :, start_t : t_j + 1]
            ti_seg = tau_im[b_i, :, start_t : t_j + 1]
            # Sequential H_j = I + tau_j v_j v_j^H
            cur_r = psi_r[b_i, :, t_j].clone()
            cur_i = psi_i[b_i, :, t_j].clone()
            for k_s in range(vr_seg.size(1)):
                vk_r, vk_i = vr_seg[:, k_s], vi_seg[:, k_s]
                dot_r = (vk_r * cur_r + vk_i * cur_i).sum(dim=-1, keepdim=True)
                dot_i = (vk_r * cur_i - vk_i * cur_r).sum(dim=-1, keepdim=True)
                tk_r, tk_i = tr_seg[:, k_s : k_s + 1], ti_seg[:, k_s : k_s + 1]
                upd_r = tk_r * dot_r - tk_i * dot_i
                upd_i = tk_r * dot_i + tk_i * dot_r
                cur_r = cur_r + (vk_r * upd_r - vk_i * upd_i)
                cur_i = cur_i + (vk_r * upd_i + vk_i * upd_r)
            wy_r_j = out_re[b_i, t_j].view(wy.num_heads, wy.head_dim)
            wy_i_j = out_im[b_i, t_j].view(wy.num_heads, wy.head_dim)
            assert float((wy_r_j - cur_r).abs().max()) < WY_SEQ_PARITY_TOL
            assert float((wy_i_j - cur_i).abs().max()) < WY_SEQ_PARITY_TOL

    # Also check sequential_householder_apply_ri helper on real-beta Householder check
    if seq_len == 33:
        x_h = torch.randn(1, 8)
        v_h = torch.randn(1, seq_len, 8)
        betas = 2.0 / (v_h.square().sum(dim=-1) + 1.0e-8)
        sr, _ = sequential_householder_apply_ri(x_h, torch.zeros_like(x_h), v_h, torch.zeros_like(v_h), betas)
        assert float((sr.square().sum() - x_h.square().sum()).abs()) < 1.0e-4


def test_compact_wy_kv_cache_and_kronecker_readin_smear() -> None:
    """Verify Compact-WY KV-cached parity (AR + speculative block) & Kronecker `<BOS>` isolation."""
    torch.manual_seed(UNIT_TEST_SEED + 4)
    wy = Wave96ChunkwiseCompactWYHouseholder(32, head_dim=16, chunk_size=16, bfloat16_weights=False)
    x = torch.randn(1, 22, 64)
    docs = torch.zeros((1, 22), dtype=torch.int64)
    docs[0, 10:] = 1

    with torch.no_grad():
        full_out = wy(x, doc_ids=docs)
        kv = Wave96KVCache()
        p1 = wy.forward_kv_cached(x[:, :8], docs[:, :8], kv, cache_key=0, commit_cache=True)
        kv.wy_doc_end = docs[:, 7]
        spec = wy.forward_kv_cached(x[:, 8:12], docs[:, 8:12], kv, cache_key=0, commit_cache=False)
        assert float((spec - full_out[:, 8:12]).abs().max()) < WY_SEQ_PARITY_TOL
        # Ensure speculative call did not mutate kv_cache.wy_s_re
        s_snap = kv.wy_s_re[0].clone()
        ar_steps = [p1]
        for t in range(8, 22):
            step_out = wy.forward_kv_cached(x[:, t : t + 1], docs[:, t : t + 1], kv, cache_key=0, commit_cache=True)
            kv.wy_doc_end = docs[:, t]
            ar_steps.append(step_out)
            if t == 8:
                assert not torch.equal(s_snap, kv.wy_s_re[0])
        cat_out = torch.cat(ar_steps, dim=1)
        assert float((cat_out - full_out).abs().max()) < WY_SEQ_PARITY_TOL

    # Kronecker int8 read-in <BOS> smear isolation & INT8_DELTA == 0.0
    ri = Wave96KroneckerInt8ReadIn(Wave96ReadInConfig(d_c=64, vocab_size=256, valid_vocab_size=250, bos_token_id=249))
    idx_a = torch.randint(0, 249, (1, 16))
    idx_a[0, 8] = 249
    idx_b = idx_a.clone()
    idx_b[0, :8] = torch.randint(0, 249, (8,))
    with torch.no_grad():
        d_a = compute_wave96_doc_ids(idx_a, 249)
        d_b = compute_wave96_doc_ids(idx_b, 249)
        fa = ri(idx_a, apply_smear=True, doc_ids=d_a)
        fb = ri(idx_b, apply_smear=True, doc_ids=d_b)
        assert float((fa[:, 8:] - fb[:, 8:]).abs().max()) == 0.0
        q_code = ri.phase_table.export_int8()
        ri.phase_table.phase_fp32.add_(2.5)
        ri.phase_table.load_int8_(q_code)
        fa_reloaded = ri(idx_a, apply_smear=True, doc_ids=d_a)
        assert float((fa - fa_reloaded).abs().max()) == 0.0

    # Psi0Highway norm preservation
    hw = Wave96Psi0Highway(64, num_layers=4)
    x_hw = torch.randn(2, 8, 128)
    x0_hw = torch.randn(2, 8, 128)
    with torch.no_grad():
        out_hw = hw(x_hw, x0_hw, layer_idx=2)
        assert float((x_hw.square().sum(dim=-1) - out_hw.square().sum(dim=-1)).abs().max()) < 1.0e-4


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_wave96_speedrun_gpt_end_to_end_and_optimizers(topology: str) -> None:
    """Verify full `Wave96QuantumSpeedrunGPT` fwd/bwd, Born decode, `100%` optimizer coverage, & 0 Dynamo breaks."""
    torch.manual_seed(UNIT_TEST_SEED + 5)
    cfg = Wave96QuantumConfig(
        complex_dim=64, num_heads=4, num_phases=32, topology_mode=topology,  # type: ignore[arg-type]
        num_layers=4, prelude_layers=1, core_layers=1, coda_layers=1, num_loops=2,
        bipartite_dim=8, householder_dim=32, mlp_expansion=2.0, window_size=32, max_seq_len=128,
        vocab_size=256, valid_vocab_size=250, bos_token_id=249, mask_token_id=250,
        readout_chunk_tokens=32, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    model = Wave96QuantumSpeedrunGPT(cfg)
    part = partition_wave96_parameters(model)
    assert isinstance(part, dict)
    assigned_ids = {id(p) for grp in part.values() for p in grp}
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert assigned_ids == trainable_ids

    muon_opt, adam_opt = build_wave96_optimizers(model)
    idx = torch.randint(0, 249, (2, 16))
    y = torch.randint(0, 249, (2, 16))
    with StrictQuantumDispatchMode() as mode:
        loss, _ = model.forward_loss(idx, y)
        loss.backward()
        ar_gen = model.generate_ar_kv_cached(idx[:1, :4], max_new_tokens=3, temperature=0.0)
        bd_gen = model.generate_parallel_blocks_kv_cached(idx[:1, :4], num_blocks=1, block_size=4, decode_steps=2)
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    assert ar_gen.shape == (1, 7) and bd_gen.shape == (1, 8)

    muon_opt.step()
    adam_opt.step()
    assert wrap_wave96_phases_(model) >= 1

    torch._dynamo.reset()
    expl = torch._dynamo.explain(model._run_ar_trunk_eager)(idx)
    assert expl.graph_break_count == 0


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_kv_cache_vs_full_forward_ar_parity_and_greedy_decode(topology: str) -> None:
    """Verify trained `Wave96QuantumSpeedrunGPT` KV-cache AR & greedy decode match full forward."""
    torch.manual_seed(UNIT_TEST_SEED + 20)
    cfg = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, topology_mode=topology,  # type: ignore[arg-type]
        num_layers=4, prelude_layers=1, core_layers=2, coda_layers=1, num_loops=2,
        bipartite_dim=4, householder_dim=16, compact_wy_layers=(1, 3), mlp_expansion=2.0,
        window_size=4, max_seq_len=64, vocab_size=256, valid_vocab_size=250,
        bos_token_id=249, mask_token_id=250, readout_chunk_tokens=32,
        bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    model = Wave96QuantumSpeedrunGPT(cfg)
    muon_opt, adam_opt = build_wave96_optimizers(model)
    for step_i in range(3):
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        x_tr = torch.randint(0, 249, (2, 12))
        y_tr = torch.randint(0, 249, (2, 12))
        loss, _ = model.forward_loss(x_tr, y_tr)
        loss.backward()
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
        if step_i == 0:
            with torch.no_grad():
                model.read_in.smear_gate_raw.fill_(0.8)

    model.eval()
    model.prepare_eval_cache()
    prompt = torch.tensor([[12, 45, 249, 77, 19, 88]], dtype=torch.long)
    with torch.no_grad():
        kv = Wave96KVCache()
        h_pref_kv = model._step_kv_cached_trunk(prompt, None, kv, mode="kv_cached_ar", commit_cache=True)
        h_pref_full = model.extract_readout_features(prompt)
        assert float((h_pref_kv - h_pref_full).abs().max()) < 1.0e-4

        snap_len = kv.cached_len
        snap_prev_re = kv.prev_readin_re.clone() if kv.prev_readin_re is not None else None
        spec_blk = torch.tensor([[250, 250, 15, 250]], dtype=torch.long)
        t_blk = torch.full((1, 4), 0.5, dtype=torch.float32)
        _ = model._step_kv_cached_trunk(spec_blk, t_blk, kv, mode="kv_cached_block", commit_cache=False)
        assert kv.cached_len == snap_len
        assert snap_prev_re is not None and kv.prev_readin_re is not None
        assert torch.equal(snap_prev_re, kv.prev_readin_re)

        seq = prompt.clone()
        for next_tok in (31, 249, 64, 102):
            nxt = torch.tensor([[next_tok]], dtype=torch.long)
            seq = torch.cat((seq, nxt), dim=1)
            h_step_kv = model._step_kv_cached_trunk(nxt, None, kv, mode="kv_cached_ar", commit_cache=True)
            h_step_full = model.extract_readout_features(seq)[:, -1:]
            assert float((h_step_kv - h_step_full).abs().max()) < 1.0e-4

        kv_blk = Wave96KVCache()
        _ = model._step_kv_cached_trunk(prompt, None, kv_blk, mode="kv_cached_ar", commit_cache=True)
        blk_commit = torch.tensor([[31, 64, 102, 55]], dtype=torch.long)
        h_blk_kv = model._step_kv_cached_trunk(blk_commit, None, kv_blk, mode="kv_cached_ar", commit_cache=True)
        h_blk_full = model.extract_readout_features(torch.cat((prompt, blk_commit), dim=1))[:, prompt.size(1) :]
        assert float((h_blk_kv - h_blk_full).abs().max()) < 1.0e-4

        gen_kv = model.generate_ar_kv_cached(prompt, max_new_tokens=5, temperature=0.0)
        seq_ref = prompt.clone()
        for _ in range(5):
            h_ref = model.extract_readout_features(seq_ref)[:, -1:]
            p_ref = model.readout.compute_valid_probs(h_ref, read_in=model.read_in)[:, 0, : cfg.valid_vocab_size]
            seq_ref = torch.cat((seq_ref, p_ref.argmax(dim=-1, keepdim=True)), dim=1)
        assert torch.equal(gen_kv, seq_ref)


def _call_ro_forward_ce_with_params(
    ro: Wave96BornPOVMReadout,
    x_in: Tensor,
    params: tuple[Tensor, Tensor, Tensor],
    targets: Tensor,
    t_weights: Tensor,
) -> Tensor:
    """Invoke `Wave96BornPOVMReadout.forward_ce` with perturbed tensors for `gradcheck`."""
    w_v, th, a_raw = params
    orig = (ro._parameters["w_vocab"], ro._parameters["povm_theta"], ro._parameters["alpha_raw"])
    ro._parameters["w_vocab"] = w_v
    ro._parameters["povm_theta"] = th
    ro._parameters["alpha_raw"] = a_raw
    try:
        return ro.forward_ce(x_in, targets, ignore_index=-100, token_weights=t_weights, use_triton_ce=False)
    finally:
        ro._parameters["w_vocab"], ro._parameters["povm_theta"], ro._parameters["alpha_raw"] = orig


def test_born_povm_readout_forward_ce_float64_gradcheck() -> None:
    """Verify `Wave96BornPOVMReadout.forward_ce` passes direct `float64` `gradcheck`."""
    torch.manual_seed(UNIT_TEST_SEED + 21)
    ro = Wave96BornPOVMReadout(
        Wave96BornPOVMConfig(d_c=4, vocab_size=16, valid_vocab_size=11, chunk_tokens=3, bfloat16_weights=False)
    ).double()
    assert ro.w_vocab is not None
    xc = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    w_v = ro.w_vocab.detach().clone().requires_grad_(True)
    th = ro.povm_theta.detach().clone().requires_grad_(True)
    a_r = ro.alpha_raw.detach().clone().requires_grad_(True)
    targets = torch.tensor([[0, 3, -100, 11, 7]], dtype=torch.long)
    t_weights = torch.tensor([[1.0, 2.0, 1.0, 1.0, 0.5]], dtype=torch.float64)

    assert torch.autograd.gradcheck(
        lambda x_in, w_p, th_p, ar_p: _call_ro_forward_ce_with_params(ro, x_in, (w_p, th_p, ar_p), targets, t_weights),
        (xc, w_v, th, a_r),
        eps=1.0e-6,
        atol=1.0e-4,
    )


def test_zero_local_scalar_dense_sync_in_forward_and_decoding() -> None:
    """Assert `StrictQuantumDispatchMode` logs `0` `aten._local_scalar_dense` syncs."""
    torch.manual_seed(UNIT_TEST_SEED + 22)
    ro = Wave96BornPOVMReadout(
        Wave96BornPOVMConfig(d_c=16, vocab_size=256, valid_vocab_size=240, chunk_tokens=8, bfloat16_weights=False)
    )
    x_ro = torch.randn(2, 6, 32, requires_grad=True)
    y_ro = torch.randint(0, 240, (2, 6))
    with StrictQuantumDispatchMode() as mode_ro:
        loss_ro = ro.forward_ce(x_ro, y_ro, use_triton_ce=False)
        loss_ro.backward()
    assert mode_ro.op_counts.get("aten._local_scalar_dense", 0) == 0

    cfg = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, topology_mode="unlooped",
        num_layers=2, bipartite_dim=4, householder_dim=16, compact_wy_layers=(1,), mlp_expansion=2.0,
        window_size=16, max_seq_len=64, vocab_size=256, valid_vocab_size=250,
        bos_token_id=249, mask_token_id=250, readout_chunk_tokens=16,
        bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    model = Wave96QuantumSpeedrunGPT(cfg)
    idx = torch.randint(0, 249, (2, 12))
    tgt = torch.randint(0, 249, (2, 12))
    with StrictQuantumDispatchMode() as mode_gpt:
        loss_gpt, _ = model.forward_loss(idx, tgt)
        loss_gpt.backward()
        _ = model.generate_ar_kv_cached(idx[:1, :4], max_new_tokens=3, temperature=0.0)
        _ = model.generate_parallel_blocks_kv_cached(idx[:1, :4], num_blocks=1, block_size=4, decode_steps=2)
    assert mode_gpt.forbidden_hits() == {} and mode_gpt.complex_alloc_ops == []
    assert mode_gpt.op_counts.get("aten._local_scalar_dense", 0) == 0


def test_born_povm_compute_valid_probs_zero_input_and_min_theta() -> None:
    """Verify `compute_valid_probs` sums to `1.0` even for `h_3d == 0` and `povm_theta == -3.9`."""
    torch.manual_seed(UNIT_TEST_SEED + 23)
    ro = Wave96BornPOVMReadout(
        Wave96BornPOVMConfig(d_c=16, vocab_size=256, valid_vocab_size=240, chunk_tokens=8, bfloat16_weights=False)
    )
    with torch.no_grad():
        ro.povm_theta.fill_(-3.9)
        ro.eval()
        h_zero = torch.zeros(2, 4, 32, dtype=torch.float32)
        probs = ro.compute_valid_probs(h_zero)
        assert float(probs[..., 240:].abs().max()) == 0.0
        assert float((probs.sum(dim=-1) - 1.0).abs().max()) < 1.0e-5
        assert float((probs[..., :240].sum(dim=-1) - 1.0).abs().max()) < 1.0e-5


def test_m2_v75_window_mode_unet_skips_and_looped_ve_clamping() -> None:
    """Verify M2 `window_mode`, `use_unet_skips`, and `looped` VE bank clamping (`0` dead params)."""
    torch.manual_seed(UNIT_TEST_SEED + 30)
    cfg_hyb = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, topology_mode="unlooped", num_layers=8,
        bipartite_dim=4, householder_dim=16, compact_wy_layers=(2,), mlp_expansion=2.0,
        window_size=12, window_mode="hybrid_3_1", max_seq_len=64, vocab_size=256,
        valid_vocab_size=250, bos_token_id=249, mask_token_id=250, readout_chunk_tokens=16,
        bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    m_hyb = Wave96QuantumSpeedrunGPT(cfg_hyb)
    assert m_hyb.window_schedule == (12, 12, 12, 0, 12, 12, 12, 0)
    assert m_hyb.skip_weights is not None and len(m_hyb.skip_weights) == 4

    cfg_uni = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, topology_mode="unlooped", num_layers=8,
        bipartite_dim=4, householder_dim=16, compact_wy_layers=(2,), mlp_expansion=2.0,
        window_size=12, window_mode="uniform", use_unet_skips=False, max_seq_len=64,
        vocab_size=256, valid_vocab_size=250, bos_token_id=249, mask_token_id=250,
        readout_chunk_tokens=16, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    m_uni = Wave96QuantumSpeedrunGPT(cfg_uni)
    assert m_uni.window_schedule == (12, 12, 12, 12, 12, 12, 12, 12)
    assert m_uni.skip_weights is None

    # Looped mode with num_ve_banks=3 clamps to prelude(1) + coda(1) = 2 banks with 0 dead grads
    cfg_loop = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, num_ve_banks=3, topology_mode="looped",
        prelude_layers=1, core_layers=2, coda_layers=1, num_loops=2, bipartite_dim=4,
        householder_dim=16, mlp_expansion=2.0, window_size=12, window_mode="hybrid_3_1",
        max_seq_len=64, vocab_size=256, valid_vocab_size=250, bos_token_id=249, mask_token_id=250,
        readout_chunk_tokens=16, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    m_loop = Wave96QuantumSpeedrunGPT(cfg_loop)
    assert len(m_loop.ve_banks) == 2
    idx = torch.randint(0, 249, (2, 16))
    y = torch.randint(0, 249, (2, 16))
    loss, _ = m_loop.forward_loss(idx, y)
    loss.backward()
    dead_ve = [n for n, p in m_loop.ve_banks.named_parameters() if p.requires_grad and p.grad is None]
    assert dead_ve == [], f"Unused VE bank parameters in looped topology: {dead_ve}"


def test_m2_progressive_curriculum_and_presets() -> None:
    """Verify `Wave96ProgressiveSequenceCurriculum` stage mapping & all named presets."""
    curr = Wave96ProgressiveSequenceCurriculum(
        seq_lens=(512, 1024, 2048),
        token_fracs=(0.20, 0.65, 1.00),
        micro_batches={512: 16, 1024: 8, 2048: 2},
        batch_tokens=65_536,
    )
    i0, s0 = curr.stage_for_step(1, 100)
    i1, s1 = curr.stage_for_step(20, 100)
    i2, s2 = curr.stage_for_step(21, 100)
    i3, s3 = curr.stage_for_step(65, 100)
    i4, s4 = curr.stage_for_step(66, 100)
    i5, s5 = curr.stage_for_step(100, 100)
    assert (i0, s0.seq_len, s0.micro_batch, s0.grad_accum, s0.batch_seqs) == (0, 512, 16, 8, 128)
    assert (i1, s1.seq_len) == (0, 512)
    assert (i2, s2.seq_len, s2.micro_batch, s2.grad_accum, s2.batch_seqs) == (1, 1024, 8, 8, 64)
    assert (i3, s3.seq_len) == (1, 1024)
    assert (i4, s4.seq_len, s4.micro_batch, s4.grad_accum, s4.batch_seqs) == (2, 2048, 2, 16, 32)
    assert (i5, s5.seq_len) == (2, 2048)

    c_v75 = resolve_wave96_preset("unlooped_12l_d512", 1024)
    c_no = resolve_wave96_preset("unlooped_12l_d512_no_v75", 1024)
    c_k3 = resolve_wave96_preset("looped_k3_d512", 1024)
    c_tie = resolve_wave96_preset("unlooped_12l_d512_int8tied", 1024)
    assert c_v75.window_mode == "hybrid_3_1" and c_v75.num_ve_banks == 3 and c_v75.use_unet_skips is True
    assert c_no.window_mode == "uniform" and c_no.window_size == 512 and c_no.num_ve_banks == 2 and c_no.use_unet_skips is False
    assert c_k3.topology_mode == "looped" and c_k3.num_ve_banks == 2 and c_k3.num_loops == 3
    assert c_tie.readout_mode == "int8_tied"


def test_m2_speedrun_adapter_checkpoint_save_resume_roundtrip(tmp_path: Path) -> None:
    """Verify `Wave96SpeedrunAdapter` checkpoint roundtrip preserves Muon step count, cursors, & loss."""
    tiny_cfg = Wave96QuantumConfig(
        complex_dim=32, num_heads=4, num_phases=16, num_ve_banks=2, topology_mode="unlooped",
        num_layers=4, bipartite_dim=4, householder_dim=16, compact_wy_layers=(1, 3), mlp_expansion=2.0,
        window_size=16, window_mode="hybrid_3_1", max_seq_len=64, vocab_size=256,
        valid_vocab_size=250, bos_token_id=249, mask_token_id=250, readout_chunk_tokens=16,
        bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    torch.manual_seed(UNIT_TEST_SEED + 40)
    batches = [(torch.randint(0, 249, (2, 16)), torch.randint(0, 249, (2, 16))) for _ in range(4)]

    run_cfg = SpeedrunConfig(run_key="w96_m2_ckpt_test", seq_len=16, batch_tokens=32, micro_batch_size=2, device="cpu", compile_model=False)
    torch.manual_seed(UNIT_TEST_SEED + 41)
    ad_full = Wave96SpeedrunAdapter(name="full", preset="tiny", model_cfg=tiny_cfg)
    ad_full.configure_run(run_cfg, total_steps=4)
    ad_full.build_fresh_model(torch.device("cpu"))

    ckpt_p = tmp_path / "m2_ckpt.pt"
    cursors_step2 = [11, 29, 47, 63]
    loss_full = torch.tensor(0.0)
    for step_i in range(1, 5):
        ad_full.prepare_for_step(step_i, 4)
        loss_full = ad_full.step_batch(batches[step_i - 1])
        ad_full.finalize_step(step_i, 4)
        if step_i == 2:
            ad_full.save_checkpoint(ckpt_p, step=2, tokens_seen=64, streamer_cursors=cursors_step2)

    ad_res = Wave96SpeedrunAdapter(name="res", preset="tiny", model_cfg=tiny_cfg)
    ad_res.configure_run(run_cfg, total_steps=4)
    ad_res.build_fresh_model(torch.device("cpu"))
    loaded = ad_res.load_checkpoint(ckpt_p)
    assert loaded["step"] == 2 and loaded["tokens_seen"] == 64
    assert loaded["streamer_cursors"] == cursors_step2
    assert int(ad_res.optimizers[0].param_groups[0]["_muon_step_count"]) == 2

    loss_res = torch.tensor(0.0)
    for step_i in range(3, 5):
        ad_res.prepare_for_step(step_i, 4)
        loss_res = ad_res.step_batch(batches[step_i - 1])
        ad_res.finalize_step(step_i, 4)

    assert int(ad_res.optimizers[0].param_groups[0]["_muon_step_count"]) == 4
    assert abs(float(loss_full) - float(loss_res)) <= 1.0e-5


def test_m2_stable_compact_wy_block_inverse_no_gradient_explosion() -> None:
    """Verify `Wave96StableCompactWYHouseholder` avoids `17B` `M^8` cancellation gradients."""
    from qdlblocks.models.wave96_quantum_speedrun_gpt import (
        Wave96QuantumConfig,
        Wave96QuantumSpeedrunGPT,
        Wave96StableCompactWYHouseholder,
        _block_tril_inverse_complex,
    )

    tril = torch.tril(torch.ones(16, 16, dtype=torch.bool), -1)
    s = torch.arange(16, dtype=torch.float64)
    v_r = torch.zeros((1, 16, 64), dtype=torch.float64)
    v_i = torch.zeros((1, 16, 64), dtype=torch.float64)
    v_r[0, :, 0] = torch.cos(s * 0.1)
    v_i[0, :, 0] = torch.sin(s * 0.1)
    gr = torch.bmm(v_r, v_r.transpose(-1, -2)) + torch.bmm(v_i, v_i.transpose(-1, -2))
    gi = torch.bmm(v_r, v_i.transpose(-1, -2)) - torch.bmm(v_i, v_r.transpose(-1, -2))
    l_r = torch.where(tril, gr, 0.0)
    l_i = torch.where(tril, gi, 0.0)
    tr, ti = -1.0, -1.0  # alpha = 1.0
    mr = (tr * l_r - ti * l_i).float().requires_grad_(True)
    mi = (tr * l_i + ti * l_r).float().requires_grad_(True)
    ir, ii = _block_tril_inverse_complex(mr, mi, 16)
    assert max(float(ir.detach().abs().max()), float(ii.detach().abs().max())) < 2.0
    (ir.sum() + ii.sum()).backward()
    assert mr.grad is not None and mi.grad is not None
    assert max(float(mr.grad.abs().max()), float(mi.grad.abs().max())) < 20.0

    mr64 = (tr * l_r - ti * l_i).detach().requires_grad_(True)
    mi64 = (tr * l_i + ti * l_r).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b: _block_tril_inverse_complex(a.tril(-1), b.tril(-1), 16),
        (mr64, mi64),
        eps=1.0e-6,
        atol=1.0e-4,
    )

    m = Wave96QuantumSpeedrunGPT(
        Wave96QuantumConfig(
            complex_dim=32, num_heads=4, num_phases=16, num_ve_banks=2, topology_mode="unlooped",
            num_layers=4, bipartite_dim=4, householder_dim=16, compact_wy_layers=(1, 3), mlp_expansion=2.0,
            window_size=16, max_seq_len=64, vocab_size=256, valid_vocab_size=250,
            bos_token_id=249, mask_token_id=250, readout_chunk_tokens=16,
            bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
        )
    )
    assert isinstance(m.blocks[1].compact_wy, Wave96StableCompactWYHouseholder)
    assert isinstance(m.blocks[3].compact_wy, Wave96StableCompactWYHouseholder)


@pytest.mark.parametrize("chunk_size", [2, 3, 4, 5, 6])
def test_m2_wave96_tril_inv_complex_small_and_odd_chunk_no_aliasing(chunk_size: int) -> None:
    """Verify `qdlblocks::wave96_tril_inv_complex` has zero aliasing & exact solve for `chunk_size<=6`."""
    from qdlblocks.models.wave96_quantum_speedrun_gpt import Wave96StableCompactWYHouseholder

    torch.manual_seed(UNIT_TEST_SEED + 50 + chunk_size)
    tril = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), -1)
    mr_raw = torch.randn(2, chunk_size, chunk_size, dtype=torch.float32) * tril * 0.4
    mi_raw = torch.randn(2, chunk_size, chunk_size, dtype=torch.float32) * tril * 0.4
    mr = mr_raw.clone().requires_grad_(True)
    mi = mi_raw.clone().requires_grad_(True)

    ir, ii = torch.ops.qdlblocks.wave96_tril_inv_complex(mr, mi, chunk_size)
    assert ir.data_ptr() != ii.data_ptr()
    assert ir.data_ptr() != mr.data_ptr() and ii.data_ptr() != mi.data_ptr()

    eye_c = torch.eye(chunk_size, dtype=torch.complex128).unsqueeze(0)
    m_c128 = torch.complex(mr_raw.double(), mi_raw.double())
    ref_inv = torch.linalg.solve(eye_c - m_c128, eye_c.expand(2, -1, -1))
    got_inv = torch.complex(ir.detach().double(), ii.detach().double())
    assert float((got_inv - ref_inv).abs().max()) < 1.0e-5

    (ir.sum() + ii.sum()).backward()
    assert mr.grad is not None and mi.grad is not None
    ref_x_h = ref_inv.conj().transpose(-1, -2)
    ref_g = torch.complex(torch.ones_like(mr_raw.double()), torch.ones_like(mi_raw.double()))
    ref_dm = (ref_x_h @ ref_g @ ref_x_h) * tril
    assert float((mr.grad.double() - ref_dm.real).abs().max()) < 1.0e-4
    assert float((mi.grad.double() - ref_dm.imag).abs().max()) < 1.0e-4

    if chunk_size in (2, 4, 6):
        wy = Wave96StableCompactWYHouseholder(32, head_dim=16, chunk_size=chunk_size, bfloat16_weights=False)
        x_in = torch.randn(1, chunk_size + 1, 64, requires_grad=True)
        out = wy(x_in)
        out.square().mean().backward()
        assert x_in.grad is not None and torch.isfinite(x_in.grad).all()


def test_m2_prog_speedrun_step500_preserves_rich_checkpoint_when_save_every_not_divisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `run_progressive_or_resumable_speedrun` passes `save_ckpt_path=None` & preserves rich ckpts at step 500."""
    import argparse
    import scripts.run_wave96_speedrun as runner

    tiny_cfg = Wave96QuantumConfig(
        complex_dim=16, num_heads=4, num_phases=16, num_ve_banks=2, topology_mode="unlooped",
        num_layers=2, bipartite_dim=4, householder_dim=8, compact_wy_layers=(1,), mlp_expansion=2.0,
        window_size=8, window_mode="hybrid_3_1", max_seq_len=32,
        readout_chunk_tokens=16, bfloat16_weights=False, use_triton_attn=False, use_triton_ce=False,
    )
    monkeypatch.setattr("qdlblocks.benchmarks.wave96_speedrun_adapter.resolve_wave96_preset", lambda p, s=1024: tiny_cfg)
    monkeypatch.setattr(runner, "DEFAULT_LIVE_LOGS_DIR", tmp_path / "live_logs")
    monkeypatch.setattr(runner, "DEFAULT_MODEL_CARDS_DIR", tmp_path / "model_cards")

    ckpt_in = tmp_path / "step498.pt"
    ckpt_out = tmp_path / "prog_out.pt"
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    ad_seed = Wave96SpeedrunAdapter(name="seed", preset="tiny", model_cfg=tiny_cfg)
    ad_seed.configure_run(SpeedrunConfig(run_key="seed", seq_len=8, batch_tokens=16, micro_batch_size=2, device=dev_str, compile_model=False), 505)
    ad_seed.build_fresh_model(torch.device(dev_str))
    rich_meta = {"train_wall_s": 12.5, "best_rep64k_ce": 4.2, "eval_history": [{"step": 0, "rep64k_val_ce": 5.5}]}
    ad_seed.save_checkpoint(ckpt_in, step=498, tokens_seen=498 * 16, streamer_cursors=[], extra_meta=rich_meta)

    seen_save_paths: list[Path | str | None] = []
    save_calls: list[dict[str, object]] = []
    orig_init = Wave96SpeedrunAdapter.__init__
    orig_save = Wave96SpeedrunAdapter.save_checkpoint

    def wrapped_init(self: Wave96SpeedrunAdapter, *a: object, **kw: object) -> None:
        seen_save_paths.append(kw.get("save_ckpt_path"))  # type: ignore[arg-type]
        orig_init(self, *a, **kw)  # type: ignore[arg-type]

    def wrapped_save(self: Wave96SpeedrunAdapter, path: Path | str, **kw: object) -> Path:
        save_calls.append({"step": kw.get("step"), "extra_meta": kw.get("extra_meta")})
        return orig_save(self, path, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(Wave96SpeedrunAdapter, "__init__", wrapped_init)
    monkeypatch.setattr(Wave96SpeedrunAdapter, "save_checkpoint", wrapped_save)

    args = argparse.Namespace(
        run_key="w96_step500_guard", wave_id="W96", preset="tiny", synthetic_tokens=2048,
        seq_len=8, batch_size=2, batch_tokens=16, micro_batch_size=2, eval_batch_size=2,
        max_tokens=505 * 16, stop_at_tokens=501 * 16, max_wall_s=0.0,
        eval_interval_tokens=4096, log_every_steps=100, targets="4.5", stop_on_targets=False,
        skip_official_10m=True, max_eval_10m_tokens=256, eval_seq_lens="",
        progressive_context=False, prog_seqs="8", prog_fracs="1.0", mb_512=2, mb_1024=2, mb_2048=2,
        resume_ckpt=str(ckpt_in), save_ckpt=str(ckpt_out), eval_only=False,
        save_every_steps=300, save_milestone_tokens="", no_compile=True,
        muon_lr=0.03, phase_lr=0.08, head_lr=0.008, povm_lr=0.02, scalar_lr=0.01,
        seed=1337, json_out=str(tmp_path / "out.json"), out_json="",
    )
    runner.run_progressive_or_resumable_speedrun(args)

    assert seen_save_paths == [None]
    assert not any(c["step"] == 500 for c in save_calls)
    loaded = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    assert loaded["step"] == 501 and loaded["extra_meta"]["train_wall_s"] >= 12.5
    assert len(loaded["extra_meta"]["eval_history"]) >= 1



