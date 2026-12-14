"""Stage 1 Mathematical, Kernel Parity, & Compliance Unit Tests for Option 2.5 Purified Highway.

Runnable directly with `python3 -m unittest tests/test_option25_purified_highway_unit.py`
(without `pytest`) as well as via `pytest` when available:
1. Chunk-64 WY Gated Kraus-DeltaNet parity: eager vs sequential $S_t$ recurrence (`T=19, 130`),
   Triton `bf16` vs eager `fp32` fwd/bwd parity, and `<BOS>` reset isolation.
2. Traceless `alg_ramp` (`pure_quantum`) & `ReLU^2` (`hybrid`) Triton vs eager fwd/bwd parity
   and `<BOS>` `doc_ids` isolation.
3. `L=6, D=512, H=8` architecture checks (`r=2` & `r=4`): `[K,K,K,A,K,A]` schedule,
   `||Psi_t||_F == 1.0` across all layers, Layer-0 `Tr(rho^2) in [0.55, 0.75]`,
   `tau_h in [-0.15, 0.80]`, and active trunk params in `[50M, 70M]`.
4. `StrictQuantumDispatchMode` (`0` forbidden ops, `0` complex allocations) in `pure_quantum`
   and Rule-9 `OpCountingDispatchMode` audit on `Option25ChunkedFlatBornReadout`.
5. `torch.compile(dynamic=False)` CUDA fwd/bwd, explicit `partition_option25_parameters()`,
   `--mode hybrid` & `use_conv=False` switches, and `0` `NaN`/`Inf` gradients.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import (  # noqa: E402
    StrictQuantumDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.kernels.option25_triton_kernels import (  # noqa: E402
    Op25GDNConfig,
    Op25TracelessAttnConfig,
    _eager_op25_gdn_chunk64,
    _eager_traceless_born_attn,
    op25_gdn_chunk64,
    op25_traceless_born_attn,
)
from qdlblocks.layers.option25_hybrid_nonlinearities import resolve_option25_nonlinearity_strategy  # noqa: E402
from qdlblocks.layers.option25_purified_highway import (  # noqa: E402
    Option25GatedKrausDeltaNetLayer,
    Option25Layer0PurifiedEmbedding,
    Option25PurifiedBlock,
    Option25TracelessBornAttentionLayer,
    complex_l2_normalize_fp32,
    frobenius_normalize_beam_fp32,
)
from qdlblocks.layers.option25_readout import Option25ChunkedFlatBornReadout  # noqa: E402
from qdlblocks.models.option25_purified_highway_gpt import (  # noqa: E402
    Option25PurifiedHighwayConfig,
    Option25PurifiedHighwayGPT,
    build_option25_optimizer,
    partition_option25_parameters,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP25_TEST_FP32_ATOL: float = 1.0e-4
OP25_TEST_ATTN_BWD_ATOL: float = 1.0e-2
OP25_TEST_BF16_FWD_ATOL: float = 2.0e-2
OP25_TEST_BF16_BWD_REL_TOL: float = 5.0e-2
OP25_TEST_FROB_FP32_TOL: float = 1.0e-5
OP25_TEST_FROB_BF16_TOL: float = 1.5e-2
OP25_TEST_PURITY_MIN: float = 0.55
OP25_TEST_PURITY_MAX: float = 0.75
OP25_TEST_TRUNK_MIN: int = 50_000_000
OP25_TEST_TRUNK_MAX: int = 70_000_000
OP25_TEST_MAX_BWD_BMM_RATIO: float = 3.05
OP25_TEST_MAX_BWD_POW_RATIO: float = 1.05
OP25_TEST_SMALL_VOCAB: int = 1024
OP25_TEST_SMALL_VALID_VOCAB: int = 1000
OP25_TEST_SMALL_BOS: int = 999
OP25_TEST_STEP0_NORM_MIN: float = 0.15
OP25_TEST_STEP0_NORM_MAX: float = 1.20
OP25_TEST_RESID_SCALE_TARGET: float = 0.20
OP25_TEST_RESID_SCALE_TOL: float = 1.0e-2
OP25_TEST_BLOCK_PURITY_MAX: float = 0.75


def _sequential_gdn_reference(
    q_re: torch.Tensor,
    q_im: torch.Tensor,
    k_re: torch.Tensor,
    k_im: torch.Tensor,
    v_re: torch.Tensor,
    v_im: torch.Tensor,
    gates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential O(T) recurrence `S_t = lam_t (I - beta_t k_t k_t^H) S_{t-1} + gamma_t k_t v_t^T`."""
    b_sz, h_num, seq_t, d_h = q_re.shape
    lam = gates[0].float()
    beta = gates[1].float()
    gamma = gates[2].float()
    eye = torch.eye(d_h, device=q_re.device, dtype=torch.float32).view(1, 1, d_h, d_h)
    s_re = torch.zeros((b_sz, h_num, d_h, d_h), device=q_re.device, dtype=torch.float32)
    s_im = torch.zeros((b_sz, h_num, d_h, d_h), device=q_re.device, dtype=torch.float32)
    o_re_l, o_im_l = [], []
    for t in range(seq_t):
        qr, qi = q_re[:, :, t].float(), q_im[:, :, t].float()
        kr, ki = k_re[:, :, t].float(), k_im[:, :, t].float()
        vr, vi = v_re[:, :, t].float(), v_im[:, :, t].float()
        lt = lam[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        gt = gamma[:, :, t].unsqueeze(-1).unsqueeze(-1)

        kk_r = kr.unsqueeze(-1) * kr.unsqueeze(-2) + ki.unsqueeze(-1) * ki.unsqueeze(-2)
        kk_i = ki.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * ki.unsqueeze(-2)
        a_r = lt * (eye - bt * kk_r)
        a_i = -lt * (bt * kk_i)
        kv_r = kr.unsqueeze(-1) * vr.unsqueeze(-2) - ki.unsqueeze(-1) * vi.unsqueeze(-2)
        kv_i = kr.unsqueeze(-1) * vi.unsqueeze(-2) + ki.unsqueeze(-1) * vr.unsqueeze(-2)

        s_re_n = torch.matmul(a_r, s_re) - torch.matmul(a_i, s_im) + gt * kv_r
        s_im_n = torch.matmul(a_r, s_im) + torch.matmul(a_i, s_re) + gt * kv_i
        s_re, s_im = s_re_n, s_im_n

        o_r = (qr.unsqueeze(-2) @ s_re + qi.unsqueeze(-2) @ s_im).squeeze(-2)
        o_i = (qr.unsqueeze(-2) @ s_im - qi.unsqueeze(-2) @ s_re).squeeze(-2)
        o_re_l.append(o_r)
        o_im_l.append(o_i)
    return torch.stack(o_re_l, dim=2), torch.stack(o_im_l, dim=2)


def _make_small_config(
    *,
    nonlinearity_mode: str = "pure_quantum",
    hybrid_attn_mode: str = "relu_sq",
    rank: int = 2,
    num_layers: int = 4,
    d_model: int = 128,
    num_heads: int = 2,
    use_conv: bool = True,
    use_grad_checkpoint: bool = False,
) -> Option25PurifiedHighwayConfig:
    return Option25PurifiedHighwayConfig(
        vocab_size=OP25_TEST_SMALL_VOCAB,
        valid_vocab_size=OP25_TEST_SMALL_VALID_VOCAB,
        bos_token_id=OP25_TEST_SMALL_BOS,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        rank=rank,
        frame_k=16,
        chunk_size=64,
        max_seq_len=128,
        nonlinearity_mode=nonlinearity_mode,  # type: ignore[arg-type]
        hybrid_attn_mode=hybrid_attn_mode,  # type: ignore[arg-type]
        use_conv=use_conv,
        readout_slice_tokens=64,
        vocab_chunk_size=512,
        use_grad_checkpoint=use_grad_checkpoint,
    )


class TestOption25PurifiedHighway(unittest.TestCase):
    """Comprehensive Option 2.5 unit & Stage 1 invariant tests (`unittest.TestCase`)."""

    def test_gdn_eager_vs_sequential_recurrence_and_bos_isolation(self) -> None:
        torch.manual_seed(2501)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for seq_t in (19, 130):
            qr, qi = complex_l2_normalize_fp32(
                torch.randn(2, 2, seq_t, 64, device=device), torch.randn(2, 2, seq_t, 64, device=device)
            )
            kr, ki = complex_l2_normalize_fp32(
                torch.randn(2, 2, seq_t, 64, device=device), torch.randn(2, 2, seq_t, 64, device=device)
            )
            vr = torch.randn(2, 2, seq_t, 64, device=device)
            vi = torch.randn(2, 2, seq_t, 64, device=device)
            lam = torch.sigmoid(torch.randn(2, 2, seq_t, device=device) + 0.8)
            if seq_t > 12:
                lam[:, :, 11] = 0.0
            if seq_t > 70:
                lam[:, :, 70] = 0.0
            beta = torch.sigmoid(torch.randn(2, 2, seq_t, device=device))
            gam = torch.sigmoid(torch.randn(2, 2, seq_t, device=device))
            gates = torch.stack((lam, beta, gam), dim=0)

            or_par, oi_par = op25_gdn_chunk64(
                (qr, qi), (kr, ki), (vr, vi), gates, Op25GDNConfig(use_triton=False)
            )
            or_seq, oi_seq = _sequential_gdn_reference(qr, qi, kr, ki, vr, vi, gates)
            self.assertLessEqual(float((or_par - or_seq).abs().max().item()), OP25_TEST_FP32_ATOL)
            self.assertLessEqual(float((oi_par - oi_seq).abs().max().item()), OP25_TEST_FP32_ATOL)

        # Verify <BOS> isolation: mutating tokens before lam[:, :, 64] = 0 cannot affect t >= 64
        qr, qi = complex_l2_normalize_fp32(
            torch.randn(1, 2, 128, 64, device=device), torch.randn(1, 2, 128, 64, device=device)
        )
        kr, ki = complex_l2_normalize_fp32(
            torch.randn(1, 2, 128, 64, device=device), torch.randn(1, 2, 128, 64, device=device)
        )
        vr, vi = torch.randn(1, 2, 128, 64, device=device), torch.randn(1, 2, 128, 64, device=device)
        lam = torch.sigmoid(torch.randn(1, 2, 128, device=device) + 1.0)
        lam[:, :, 64] = 0.0
        gates = torch.stack((lam, torch.full_like(lam, 0.4), torch.full_like(lam, 0.4)), dim=0)

        or1, oi1 = op25_gdn_chunk64((qr, qi), (kr, ki), (vr, vi), gates, Op25GDNConfig(use_triton=False))
        vr_alt, vi_alt = vr.clone(), vi.clone()
        vr_alt[:, :, :64] = torch.randn_like(vr_alt[:, :, :64])
        vi_alt[:, :, :64] = torch.randn_like(vi_alt[:, :, :64])
        or2, oi2 = op25_gdn_chunk64((qr, qi), (kr, ki), (vr_alt, vi_alt), gates, Op25GDNConfig(use_triton=False))
        self.assertLessEqual(float((or1[:, :, 64:] - or2[:, :, 64:]).abs().max().item()), 1.0e-6)
        self.assertLessEqual(float((oi1[:, :, 64:] - oi2[:, :, 64:]).abs().max().item()), 1.0e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel parity")
    def test_triton_vs_eager_gdn_bf16_fwd_bwd_parity(self) -> None:
        torch.manual_seed(2502)
        device = torch.device("cuda")
        b_sz, h_num, seq_t, d_h = 2, 4, 128, 64
        qr, qi = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        kr, ki = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        vr, vi = torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        qr_t, qi_t = qr.bfloat16().detach().requires_grad_(True), qi.bfloat16().detach().requires_grad_(True)
        kr_t, ki_t = kr.bfloat16().detach().requires_grad_(True), ki.bfloat16().detach().requires_grad_(True)
        vr_t, vi_t = vr.bfloat16().detach().requires_grad_(True), vi.bfloat16().detach().requires_grad_(True)
        lam_t = torch.sigmoid(torch.randn(b_sz, h_num, seq_t, device=device) + 1.0)
        lam_t[:, :, 50] = 0.0
        lam_t = lam_t.detach().requires_grad_(True)
        beta_t = torch.sigmoid(torch.randn(b_sz, h_num, seq_t, device=device)).detach().requires_grad_(True)
        gam_t = torch.sigmoid(torch.randn(b_sz, h_num, seq_t, device=device)).detach().requires_grad_(True)

        or_t, oi_t = op25_gdn_chunk64(
            (qr_t, qi_t), (kr_t, ki_t), (vr_t, vi_t), torch.stack((lam_t, beta_t, gam_t), dim=0), Op25GDNConfig()
        )
        loss_t = (or_t.float().square() + oi_t.float().square()).sum()
        grads_t = torch.autograd.grad(loss_t, (qr_t, qi_t, kr_t, ki_t, vr_t, vi_t, lam_t, beta_t, gam_t))

        ref_in = [x.detach().clone().requires_grad_(True) for x in (qr_t, qi_t, kr_t, ki_t, vr_t, vi_t, lam_t, beta_t, gam_t)]
        or_e, oi_e = _eager_op25_gdn_chunk64(
            (ref_in[0], ref_in[1]), (ref_in[2], ref_in[3]), (ref_in[4], ref_in[5]),
            torch.stack((ref_in[6], ref_in[7], ref_in[8]), dim=0),
        )
        loss_e = (or_e.float().square() + oi_e.float().square()).sum()
        grads_e = torch.autograd.grad(loss_e, ref_in)

        self.assertLessEqual(float((or_t.float() - or_e).abs().max().item()), OP25_TEST_BF16_FWD_ATOL)
        self.assertLessEqual(float((oi_t.float() - oi_e).abs().max().item()), OP25_TEST_BF16_FWD_ATOL)
        for gt, ge in zip(grads_t, grads_e):
            self.assertTrue(torch.isfinite(gt).all())
            rel_err = float((gt.float() - ge.float()).norm().item() / max(1.0e-6, float(ge.float().norm().item())))
            self.assertLessEqual(rel_err, OP25_TEST_BF16_BWD_REL_TOL)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton attention parity")
    def test_triton_vs_eager_traceless_born_attn_both_modes(self) -> None:
        torch.manual_seed(2503)
        device = torch.device("cuda")
        b_sz, h_num, seq_t, d_h = 2, 4, 128, 64
        qr, qi = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        kr, ki = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        vr, vi = torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        doc_ids = torch.zeros((b_sz, seq_t), device=device, dtype=torch.int32)
        doc_ids[:, 45:] = 1

        for mode in ("pure_quantum", "hybrid"):
            strat = resolve_option25_nonlinearity_strategy(mode)
            use_relu = mode == "hybrid"
            for is_2d in (False, True):
                t_in = [x.detach().clone().requires_grad_(True) for x in (qr, qi, kr, ki, vr, vi)]
                if is_2d:
                    tb_t = torch.stack((torch.full((h_num,), -0.05, device=device), torch.full((h_num,), 4.0, device=device)), dim=0).requires_grad_(True)
                else:
                    tb_t = torch.full((h_num,), -0.05, device=device, dtype=torch.float32, requires_grad=True)
                or_t, oi_t = op25_traceless_born_attn(
                    (t_in[0], t_in[1]), (t_in[2], t_in[3]), (t_in[4], t_in[5]),
                    (doc_ids, tb_t, strat.attn_score_weight), Op25TracelessAttnConfig(use_relu_sq=use_relu),
                )
                g_t = torch.autograd.grad((or_t.square() + oi_t.square()).sum(), (*t_in, tb_t))

                e_in = [x.detach().clone().requires_grad_(True) for x in (qr, qi, kr, ki, vr, vi)]
                tb_e = tb_t.detach().clone().requires_grad_(True)
                or_e, oi_e = _eager_traceless_born_attn(
                    (e_in[0], e_in[1]), (e_in[2], e_in[3]), (e_in[4], e_in[5]),
                    (doc_ids, tb_e, strat.attn_score_weight), Op25TracelessAttnConfig(use_relu_sq=use_relu),
                )
                g_e = torch.autograd.grad((or_e.square() + oi_e.square()).sum(), (*e_in, tb_e))

                self.assertLessEqual(float((or_t - or_e).abs().max().item()), OP25_TEST_FP32_ATOL)
                self.assertLessEqual(float((oi_t - oi_e).abs().max().item()), OP25_TEST_FP32_ATOL)
                for gt, ge in zip(g_t, g_e):
                    abs_err = float((gt - ge).abs().max().item())
                    rel_err = float((gt - ge).norm().item() / max(1.0e-6, float(ge.norm().item())))
                    self.assertTrue(abs_err <= OP25_TEST_ATTN_BWD_ATOL or rel_err <= 1.0e-4)

        # Verify <BOS> doc_ids isolation in attention
        vr_alt = vr.clone()
        vr_alt[:, : , :45] = torch.randn_like(vr_alt[:, :, :45])
        strat = resolve_option25_nonlinearity_strategy("pure_quantum")
        tau0 = torch.full((h_num,), -0.05, device=device, dtype=torch.float32)
        o1_r, _ = op25_traceless_born_attn((qr, qi), (kr, ki), (vr, vi), (doc_ids, tau0, strat.attn_score_weight))
        o2_r, _ = op25_traceless_born_attn((qr, qi), (kr, ki), (vr_alt, vi), (doc_ids, tau0, strat.attn_score_weight))
        self.assertLessEqual(float((o1_r[:, :, 45:] - o2_r[:, :, 45:]).abs().max().item()), 1.0e-6)

    def test_l6_d512_architecture_invariants_and_param_budget(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for rank in (2, 4):
            torch.manual_seed(2504 + rank)
            cfg = Option25PurifiedHighwayConfig(
                vocab_size=50304,
                valid_vocab_size=50257,
                bos_token_id=50256,
                num_layers=6,
                d_model=512,
                num_heads=8,
                rank=rank,
                max_seq_len=128,
                nonlinearity_mode="pure_quantum",
                use_grad_checkpoint=False,
            )
            model = Option25PurifiedHighwayGPT(cfg).to(device)
            self.assertEqual(model.layer_schedule, ("kraus", "kraus", "kraus", "attn", "kraus", "attn"))

            counts = model.count_params_breakdown()
            self.assertGreaterEqual(counts["active_trunk_params"], OP25_TEST_TRUNK_MIN)
            self.assertLessEqual(counts["active_trunk_params"], OP25_TEST_TRUNK_MAX)

            idx = torch.randint(0, 50256, (1, 64), device=device, dtype=torch.long)
            reports = model.inspect_layer_purity_invariants(idx)
            self.assertEqual(len(reports), 7)
            layer0_purity = reports[0]["fp32_precast"]["mean_purity"]
            self.assertGreaterEqual(layer0_purity, OP25_TEST_PURITY_MIN)
            self.assertLessEqual(layer0_purity, OP25_TEST_PURITY_MAX)
            self.assertLessEqual(reports[0]["fp32_precast"]["max_frob_err"], OP25_TEST_FROB_FP32_TOL)

            for row in reports:
                st = row["bf16_highway"]
                self.assertLessEqual(st["max_frob_err"], OP25_TEST_FROB_BF16_TOL)
                self.assertLessEqual(st["max_trace_err"], OP25_TEST_FROB_BF16_TOL)
                self.assertGreaterEqual(st["min_eig"], -OP25_TEST_FROB_BF16_TOL)

            taus = model.get_attention_tau_and_beta_range()
            self.assertGreaterEqual(taus["min_tau"], -0.15)
            self.assertLessEqual(taus["max_tau"], 0.80)
            self.assertAlmostEqual(taus["mean_tau"], -0.05, places=3)
            self.assertAlmostEqual(taus["mean_beta"], 4.0, places=3)
            del model

        cfg_no_last = Option25PurifiedHighwayConfig(num_layers=6, last_layer_attn=False, max_seq_len=64)
        self.assertEqual(
            Option25PurifiedHighwayGPT(cfg_no_last).layer_schedule,
            ("kraus", "kraus", "kraus", "attn", "kraus", "kraus"),
        )

    def test_pure_quantum_strict_dispatch_purity(self) -> None:
        torch.manual_seed(2505)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = _make_small_config(nonlinearity_mode="pure_quantum", rank=2, num_layers=4, use_grad_checkpoint=False)
        model = Option25PurifiedHighwayGPT(cfg).to(device)
        model.train()
        idx = torch.randint(0, OP25_TEST_SMALL_VALID_VOCAB - 1, (1, 64), device=device, dtype=torch.long)
        idx[:, 0] = OP25_TEST_SMALL_BOS
        tgt = torch.randint(0, OP25_TEST_SMALL_VALID_VOCAB - 1, (1, 64), device=device, dtype=torch.long)

        with StrictQuantumDispatchMode() as mode:
            loss, _ = model.forward_loss(idx, tgt)
            loss.backward()

        self.assertEqual(mode.forbidden_hits(), {})
        self.assertEqual(mode.complex_alloc_ops, [])

    def test_rule9_chunked_flat_born_readout_audit_and_eval(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for mode in ("pure_quantum", "hybrid"):
            torch.manual_seed(2506)
            strat = resolve_option25_nonlinearity_strategy(mode)
            embed = Option25Layer0PurifiedEmbedding(
                vocab_size=OP25_TEST_SMALL_VOCAB, strategy=strat, d_model=128, rank=2, frame_k=16
            ).to(device)
            ro = Option25ChunkedFlatBornReadout(
                strategy=strat, valid_vocab_size=OP25_TEST_SMALL_VALID_VOCAB, slice_tokens=32, vocab_chunk_size=512
            ).to(device)
            x_beam = torch.randn((2, 64, 2, 256), device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            x_beam = (x_beam / x_beam.float().norm(dim=(-2, -1), keepdim=True)).to(x_beam.dtype).detach().requires_grad_(True)
            targets = torch.randint(0, OP25_TEST_SMALL_VALID_VOCAB, (2, 64), device=device, dtype=torch.long)
            targets[:, 0] = -100

            report = audit_chunked_nll_autograd_efficiency(
                lambda: ro.forward_loss(x_beam, targets, embed)[0],
                fn_name=f"Option25ChunkedFlatBorn[{mode}]",
                num_chunks=4,
                max_bwd_to_fwd_bmm_ratio=OP25_TEST_MAX_BWD_BMM_RATIO,
                max_bwd_to_fwd_pow_ratio=OP25_TEST_MAX_BWD_POW_RATIO,
                forbid_exponential_ops=(mode == "pure_quantum"),
            )
            self.assertTrue(report.passed, msg=f"Rule 9 failed for {mode}: {report}")
            ro.prepare_eval_cache(embed)
            nll_s, hits_s, cnt_s = ro.evaluate_chunked_nll_and_top1(x_beam.detach(), targets, embed)
            self.assertEqual(cnt_s, 126)
            self.assertTrue(math.isfinite(nll_s) and nll_s > 0.0)
            self.assertTrue(0.0 <= hits_s <= float(cnt_s))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for compiled backward & optimizer test")
    def test_compiled_cuda_backward_partition_hybrid_and_ablation(self) -> None:
        device = torch.device("cuda")
        combos = (
            ("pure_quantum", "relu_sq", 2, True),
            ("pure_quantum", "relu_sq", 4, False),
            ("hybrid", "relu_sq", 2, True),
            ("hybrid", "boltzmann_softmax", 2, True),
        )
        for mode, h_attn, rank, use_conv in combos:
            torch.manual_seed(2507 + rank)
            cfg = _make_small_config(
                nonlinearity_mode=mode, hybrid_attn_mode=h_attn, rank=rank, num_layers=4, use_conv=use_conv, use_grad_checkpoint=True
            )
            model = Option25PurifiedHighwayGPT(cfg).to(device)
            parts = partition_option25_parameters(model)
            assigned = {id(p) for grp in parts.values() for p in grp}
            trainable = {id(p) for p in model.parameters() if p.requires_grad}
            self.assertEqual(assigned, trainable)

            real_muon_names = {
                n for n, p in model.named_parameters()
                if id(p) in {id(x) for x in parts["muon_real_matrices"]}
            }
            self.assertTrue(any(n.endswith(".mlp.w_mod") for n in real_muon_names))
            self.assertTrue(any(n.endswith(".mlp.w_up") for n in real_muon_names))
            self.assertTrue(any(n.endswith(".mlp.w_down") for n in real_muon_names))
            cplx_muon_names = {
                n for n, p in model.named_parameters()
                if id(p) in {id(x) for x in parts["muon_complex_pairs"]}
            }
            self.assertTrue(any(n.endswith(".w_g_re") for n in cplx_muon_names))
            adam_tau_names = {
                n for n, p in model.named_parameters()
                if id(p) in {id(x) for x in parts["adam_tau"]}
            }
            if mode == "pure_quantum":
                self.assertTrue(any(n.endswith(".tau_raw") for n in adam_tau_names))
                self.assertTrue(any(n.endswith(".attn_beta_raw") for n in adam_tau_names))
            elif h_attn == "boltzmann_softmax":
                self.assertTrue(any(n.endswith(".attn_beta_raw") for n in adam_tau_names))

            opt = build_option25_optimizer(model)
            model.enable_compiled_blocks(dynamic=False)
            model.train()
            idx = torch.randint(0, OP25_TEST_SMALL_VALID_VOCAB - 1, (2, 128), device=device, dtype=torch.long)
            idx[:, 0] = OP25_TEST_SMALL_BOS
            tgt = torch.randint(0, OP25_TEST_SMALL_VALID_VOCAB - 1, (2, 128), device=device, dtype=torch.long)

            opt.zero_grad(set_to_none=True)
            loss, _ = model.forward_loss(idx, tgt)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, msg=f"Missing grad for {name}")
                    assert p.grad is not None
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad in {name}")
            step_res = opt.step()
            self.assertFalse(bool(step_res["skipped"]))
            for name, p in model.named_parameters():
                self.assertTrue(torch.isfinite(p).all(), msg=f"Non-finite param after step in {name}")

            model.eval()
            telem = model.collect_attention_telemetry(idx, query_chunk_size=64)
            self.assertIn("layer_3_attn", telem)
            self.assertTrue(math.isfinite(telem["layer_3_attn"]["s_tilde_mean"]))
            self.assertGreaterEqual(telem["layer_3_attn"]["attn_zero_pct"], 0.0)
            self.assertLessEqual(telem["layer_3_attn"]["attn_zero_pct"], 100.0)

    def test_step0_residual_balance_and_6layer_purity_preservation(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for rank in (2, 4):
            torch.manual_seed(2508 + rank)
            cfg = Option25PurifiedHighwayConfig(
                vocab_size=50304,
                valid_vocab_size=50257,
                bos_token_id=50256,
                num_layers=6,
                d_model=512,
                num_heads=8,
                rank=rank,
                max_seq_len=64,
                nonlinearity_mode="pure_quantum",
                use_grad_checkpoint=False,
            )
            model = Option25PurifiedHighwayGPT(cfg).to(device)
            model.eval()
            idx = torch.randint(0, 50256, (1, 32), device=device, dtype=torch.long)
            idx[:, 0] = 50256
            doc_ids = model._compute_doc_ids(idx)
            with torch.no_grad():
                h = model.embed(idx)
                for blk in model.blocks:
                    self.assertIsInstance(blk, Option25PurifiedBlock)
                    mix_norm = frobenius_normalize_beam_fp32(blk.mixer(h, doc_ids))
                    scaled_mix = blk.mixer_scale.view(1, 1, -1, 1) * mix_norm
                    mix_frob = float(scaled_mix.norm(dim=(-2, -1)).mean().item())
                    self.assertGreaterEqual(mix_frob, OP25_TEST_STEP0_NORM_MIN)
                    self.assertLessEqual(mix_frob, OP25_TEST_STEP0_NORM_MAX)
                    self.assertLessEqual(abs(mix_frob - OP25_TEST_RESID_SCALE_TARGET), OP25_TEST_RESID_SCALE_TOL)
                    h_mid = frobenius_normalize_beam_fp32(h.float() + scaled_mix).to(dtype=h.dtype)
                    y_mlp_norm = frobenius_normalize_beam_fp32(blk.mlp(h_mid))
                    scaled_mlp = (blk.mlp_scale.view(1, 1, -1, 1) * y_mlp_norm).to(dtype=h_mid.dtype)
                    mlp_frob = float(scaled_mlp.float().norm(dim=(-2, -1)).mean().item())
                    self.assertGreaterEqual(mlp_frob, OP25_TEST_STEP0_NORM_MIN)
                    self.assertLessEqual(mlp_frob, OP25_TEST_STEP0_NORM_MAX)
                    self.assertLessEqual(abs(mlp_frob - OP25_TEST_RESID_SCALE_TARGET), OP25_TEST_RESID_SCALE_TOL)
                    h = blk.beam_mixer(h_mid, scaled_mlp)

            reports = model.get_layer_purity_and_eff_rank(idx)
            self.assertEqual(len(reports), 7)
            for row in reports:
                self.assertLess(row["mean_purity"], OP25_TEST_BLOCK_PURITY_MAX)
            del model

        with self.assertRaises(ValueError):
            Option25PurifiedHighwayConfig(grad_checkpoint_every=0)
        with self.assertRaises(ValueError):
            Option25PurifiedHighwayConfig(attn_ramp_power=4)

    def _assert_layer_bos_and_long_range(
        self, layer: torch.nn.Module, rank: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        x = frobenius_normalize_beam_fp32(torch.randn(2, 64, rank, 1024, device=device, dtype=dtype)).to(dtype)
        doc = torch.zeros((2, 64), device=device, dtype=torch.int32)
        doc[0, 17:], doc[1, 29:] = 1, 1
        x_doc_mut = x.clone()
        x_doc_mut[0, :17] = frobenius_normalize_beam_fp32(torch.randn(17, rank, 1024, device=device, dtype=dtype)).to(dtype)
        x_doc_mut[1, :29] = frobenius_normalize_beam_fp32(torch.randn(29, rank, 1024, device=device, dtype=dtype)).to(dtype)
        with torch.no_grad():
            y1, y2 = layer(x, doc), layer(x_doc_mut, doc)
            self.assertEqual(float((y1[0, 17:] - y2[0, 17:]).abs().max().item()), 0.0)
            self.assertEqual(float((y1[1, 29:] - y2[1, 29:]).abs().max().item()), 0.0)

            same_doc = torch.zeros((2, 64), device=device, dtype=torch.int32)
            x_long = x.clone()
            x_long[:, 10] = frobenius_normalize_beam_fp32(torch.randn(2, rank, 1024, device=device, dtype=dtype)).to(dtype)
            yl1, yl2 = layer(x, same_doc), layer(x_long, same_doc)
            self.assertEqual(float((yl1[:, :10] - yl2[:, :10]).abs().max().item()), 0.0)
            self.assertGreater(float((yl1[:, 20] - yl2[:, 20]).abs().max().item()), 1.0e-2)
            self.assertGreater(float((yl1[:, 35] - yl2[:, 35]).abs().max().item()), 5.0e-4)

    def test_e2e_layer_bos_isolation_and_long_range_context(self) -> None:
        torch.manual_seed(2509)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        for mode, h_attn in (("pure_quantum", "relu_sq"), ("hybrid", "relu_sq"), ("hybrid", "boltzmann_softmax")):
            strat = resolve_option25_nonlinearity_strategy(mode, hybrid_attn_mode=h_attn)
            for rank in (2, 4):
                gdn = Option25GatedKrausDeltaNetLayer(strat, d_model=512, num_heads=8).to(device).eval()
                attn = Option25TracelessBornAttentionLayer(strat, d_model=512, num_heads=8).to(device).eval()
                self._assert_layer_bos_and_long_range(gdn, rank, device, dtype)
                self._assert_layer_bos_and_long_range(attn, rank, device, dtype)

    def test_e2e_6layer_gpt_bos_isolation_and_long_range_context(self) -> None:
        torch.manual_seed(2510)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for mode, h_attn, ramp_p in (("pure_quantum", "relu_sq", 2), ("pure_quantum", "relu_sq", 3), ("hybrid", "boltzmann_softmax", 2)):
            for rank in (2, 4):
                cfg = Option25PurifiedHighwayConfig(
                    vocab_size=50304, valid_vocab_size=50257, bos_token_id=50256,
                    num_layers=6, d_model=512, num_heads=8, rank=rank, max_seq_len=64,
                    nonlinearity_mode=mode, hybrid_attn_mode=h_attn, attn_ramp_power=ramp_p,  # type: ignore[arg-type]
                    use_grad_checkpoint=False,
                )
                model = Option25PurifiedHighwayGPT(cfg).to(device).eval()
                idx = torch.randint(0, 50256, (2, 64), device=device, dtype=torch.long)
                idx[:, 0], idx[0, 17], idx[1, 29] = 50256, 50256, 50256
                idx_mut = idx.clone()
                idx_mut[0, 1:17] = torch.randint(0, 50256, (16,), device=device, dtype=torch.long)
                idx_mut[1, 1:29] = torch.randint(0, 50256, (28,), device=device, dtype=torch.long)
                with torch.no_grad():
                    h1, _ = model(idx)
                    h2, _ = model(idx_mut)
                    self.assertEqual(float((h1[0, 17:] - h2[0, 17:]).abs().max().item()), 0.0)
                    self.assertEqual(float((h1[1, 29:] - h2[1, 29:]).abs().max().item()), 0.0)

                    idx_same = torch.randint(0, 50256, (2, 64), device=device, dtype=torch.long)
                    idx_same[:, 0] = 50256
                    idx_long = idx_same.clone()
                    idx_long[:, 10] = (idx_same[:, 10] + 123) % 50256
                    hs1, _ = model(idx_same)
                    hs2, _ = model(idx_long)
                    self.assertEqual(float((hs1[:, :10] - hs2[:, :10]).abs().max().item()), 0.0)
                    self.assertGreater(float((hs1[:, 50] - hs2[:, 50]).abs().max().item()), 1.0e-3)
                del model

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton p=3 attention parity")
    def test_triton_vs_eager_traceless_born_attn_p3_parity(self) -> None:
        torch.manual_seed(2511)
        device = torch.device("cuda")
        b_sz, h_num, seq_t, d_h = 2, 4, 128, 64
        qr, qi = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        kr, ki = complex_l2_normalize_fp32(
            torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        )
        vr, vi = torch.randn(b_sz, h_num, seq_t, d_h, device=device), torch.randn(b_sz, h_num, seq_t, d_h, device=device)
        doc_ids = torch.zeros((b_sz, seq_t), device=device, dtype=torch.int32)
        doc_ids[:, 45:] = 1

        for mode in ("pure_quantum", "hybrid"):
            strat = resolve_option25_nonlinearity_strategy(mode, attn_ramp_power=3)
            cfg_attn = Op25TracelessAttnConfig(use_relu_sq=(mode == "hybrid"), ramp_power=3)
            t_in = [x.detach().clone().requires_grad_(True) for x in (qr, qi, kr, ki, vr, vi)]
            tb_t = torch.stack((torch.full((h_num,), -0.05, device=device), torch.full((h_num,), 4.0, device=device)), dim=0).requires_grad_(True)
            or_t, oi_t = op25_traceless_born_attn((t_in[0], t_in[1]), (t_in[2], t_in[3]), (t_in[4], t_in[5]), (doc_ids, tb_t, strat.attn_score_weight), cfg_attn)
            g_t = torch.autograd.grad((or_t.square() + oi_t.square()).sum(), (*t_in, tb_t))

            e_in = [x.detach().clone().requires_grad_(True) for x in (qr, qi, kr, ki, vr, vi)]
            tb_e = tb_t.detach().clone().requires_grad_(True)
            or_e, oi_e = _eager_traceless_born_attn((e_in[0], e_in[1]), (e_in[2], e_in[3]), (e_in[4], e_in[5]), (doc_ids, tb_e, strat.attn_score_weight), cfg_attn)
            g_e = torch.autograd.grad((or_e.square() + oi_e.square()).sum(), (*e_in, tb_e))

            self.assertLessEqual(float((or_t - or_e).abs().max().item()), OP25_TEST_FP32_ATOL)
            self.assertLessEqual(float((oi_t - oi_e).abs().max().item()), OP25_TEST_FP32_ATOL)
            for gt, ge in zip(g_t, g_e):
                abs_err = float((gt - ge).abs().max().item())
                rel_err = float((gt - ge).norm().item() / max(1.0e-6, float(ge.norm().item())))
                self.assertTrue(abs_err <= OP25_TEST_ATTN_BWD_ATOL or rel_err <= 1.0e-4)


if __name__ == "__main__":
    unittest.main()
