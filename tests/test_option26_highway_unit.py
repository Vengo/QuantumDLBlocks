"""Unit, Invariant, Rule-9 & Gate-G4 Tests for Option 2.6 Asymmetric Multi-Beam Highway.

Runnable directly with `python3 -m unittest tests/test_option26_highway_unit.py -v`
(with `CUDA_VISIBLE_DEVICES=""` for CPU Phase A checks, and `CUDA_VISIBLE_DEVICES=1` for GPU Phase B):
1. Highway-basis Fermi-Dirac splitter (`|u| >> 1` finite grads, zero `U_h` matmuls, zero `clamp_min`).
2. `mHC` `H^res` `U(r)` retraction (`H^res^H H^res == I_r` init & post-Muon step), asymmetric
   orthogonal `H^pre`/`H^post` Step-0 init, and exact `||scale * H^post(y_hat)||_F == 0.20`.
3. `use_grad_checkpoint = False` default and `selective_highway_ckpt` fwd/bwd parity.
4. `Option26BachHermitianReadout`: tracelessness vs oracle, `U(r)` beam invariance (`r in {2, 4}`),
   train-vs-eval NLL parity, cache hygiene, and Rule-9 audit (`chunked_flat_born` & `bach_hermitian`).
5. `L=6, D=512, H=8` schedule, `66_159_692` active trunk params, `1.782473` / `0.881302` analytical
   `3xfwd` GFLOPs/tok, `||Psi||_F == 1.0`, Layer-0 `Tr(rho^2)`, `tau_h`, `EffRank`, and profiling views.
6. `<BOS>` zero cross-doc leakage & `t=10 -> t=50` propagation across `r in {2, 4}`, `p in {2, 3}`, `hybrid`.
7. 100% parameter routing (`adam_tau` 10x LR, Bach `w_vocab -> adam_embed`) & `StrictQuantumDispatchMode`.
8. CUDA-only (`@unittest.skipUnless`): `0` Dynamo graph breaks (`blocks[0]`, `blocks[3]`, profile views),
   compiled fwd/bwd/opt step, and `collect_attention_telemetry`.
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
from qdlblocks.layers.option26_highway import (  # noqa: E402
    OPTION26_RESID_SCALE_INIT,
    Option26AsymmetricBlock,
    Option26BlockSpec,
    Option26FermiDiracMHCHighway,
    Option26Layer0PurifiedEmbedding,
    complex_l2_normalize_fp32,
    frobenius_normalize_beam_fp32,
)
from qdlblocks.layers.option26_hybrid_nonlinearities import resolve_option26_nonlinearity_strategy  # noqa: E402
from qdlblocks.layers.option26_readout import (  # noqa: E402
    Option25ChunkedFlatBornReadout,
    Option26BachHermitianReadout,
)
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    Option26HighwayGPT,
    build_option26_optimizer,
    compliance_g4_probe,
    compute_option26_analytical_gf_per_tok,
    partition_option26_parameters,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_TEST_SMALL_VOCAB: int = 512
OP26_TEST_SMALL_VALID_VOCAB: int = 500
OP26_TEST_SMALL_BOS: int = 499
OP26_TEST_TRUNK_EXACT_R2: int = 66_159_692
OP26_TEST_TRUNK_MIN: int = 50_000_000
OP26_TEST_TRUNK_MAX: int = 70_000_000
OP26_TEST_GF_BORN_R2: float = 1.782473
OP26_TEST_GF_BACH_R2: float = 0.881302
OP26_TEST_MAX_BWD_BMM_RATIO: float = 3.05
OP26_TEST_MAX_BWD_POW_RATIO: float = 1.05
OP26_TEST_PURITY_MIN: float = 0.55
OP26_TEST_PURITY_MAX: float = 0.75
OP26_TEST_FROB_TOL: float = 1.5e-2
OP26_TEST_UNITARY_INIT_TOL: float = 1.0e-5
OP26_TEST_UNITARY_STEP_TOL: float = 1.0e-3
OP26_TEST_CKPT_PARITY_TOL: float = 1.0e-5
OP26_TEST_BACH_PARITY_TOL: float = 1.0e-5


def _make_small_cfg(
    *,
    mode: str = "pure_quantum",
    hybrid_attn_mode: str = "relu_sq",
    attn_ramp_power: int = 2,
    rank: int = 2,
    readout_type: str = "bach_hermitian",
    use_conv: bool = True,
    selective_highway_ckpt: bool = False,
) -> Option26HighwayConfig:
    return Option26HighwayConfig(
        vocab_size=OP26_TEST_SMALL_VOCAB,
        valid_vocab_size=OP26_TEST_SMALL_VALID_VOCAB,
        bos_token_id=OP26_TEST_SMALL_BOS,
        num_layers=4,
        d_model=128,
        num_heads=2,
        rank=rank,
        frame_k=16,
        chunk_size=64,
        max_seq_len=128,
        mode=mode,  # type: ignore[arg-type]
        hybrid_attn_mode=hybrid_attn_mode,  # type: ignore[arg-type]
        attn_ramp_power=attn_ramp_power,
        use_conv=use_conv,
        readout_type=readout_type,  # type: ignore[arg-type]
        readout_slice_tokens=32,
        vocab_chunk_size=256,
        bach_packet_dim=8,
        bach_proj_dim=128,
        use_grad_checkpoint=False,
        selective_highway_ckpt=selective_highway_ckpt,
    )


def _bach_traceless_oracle(psi_ri: torch.Tensor, packet_dim: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_t, rank, two_d = psi_ri.shape
    d_model = two_d // 2
    n_packets = d_model // packet_dim
    pf = psi_ri.float()
    re = pf[..., :d_model].view(bsz, seq_t, rank, n_packets, packet_dim)
    im = pf[..., d_model:].view(bsz, seq_t, rank, n_packets, packet_dim)
    rho_re = torch.einsum("btrmd,btrme->btmde", re, re) + torch.einsum("btrmd,btrme->btmde", im, im)
    rho_im = torch.einsum("btrmd,btrme->btmde", im, re) - torch.einsum("btrmd,btrme->btmde", re, im)
    tr_val = torch.diagonal(rho_re, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    eye = torch.eye(packet_dim, device=psi_ri.device, dtype=torch.float32)
    return rho_re - (tr_val / float(packet_dim)) * eye, rho_im


class TestOption26Highway(unittest.TestCase):
    """Comprehensive Option 2.6 CPU + GPU unit, invariant, Rule-9, and Gate-G4 tests."""

    def test_fermi_dirac_extreme_u_finite_grads_and_zero_uh(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        for mode in ("pure_quantum", "hybrid"):
            torch.manual_seed(2601)
            strat = resolve_option26_nonlinearity_strategy(mode)
            for b_sign in (1.0e4, -1.0e4):
                hw = Option26FermiDiracMHCHighway(strat, d_model=128, num_heads=2, rank=2).to(device)
                with torch.no_grad():
                    hw.alpha_fd.fill_(10.0)
                    hw.b_fd.fill_(b_sign)
                x = frobenius_normalize_beam_fp32(torch.randn(2, 16, 2, 256, device=device)).to(dtype).requires_grad_(True)
                y_sub = torch.randn(2, 16, 256, device=device, dtype=dtype, requires_grad=True)
                scale = torch.tensor([0.20], device=device, dtype=torch.float32, requires_grad=True)
                ket, byp = hw.pre_sublayer(x)
                out = hw.post_sublayer(byp, y_sub, scale)
                loss = ket.float().square().sum() + out.float().square().sum()
                loss.backward()
                self.assertTrue(torch.isfinite(out).all())
                for name, p in hw.named_parameters():
                    self.assertIsNotNone(p.grad, msg=f"Missing grad for {name}")
                    assert p.grad is not None
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad for {name} (b={b_sign})")
                self.assertTrue(torch.isfinite(x.grad).all())

        cfg_chk = _make_small_cfg()
        model = Option26HighwayGPT(cfg_chk)
        for pname, _ in model.named_parameters():
            self.assertNotIn("u_h", pname.lower())

    def test_mhc_hres_unitary_retraction_and_asymmetric_init(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        strat = resolve_option26_nonlinearity_strategy("pure_quantum")
        for rank in (2, 4):
            torch.manual_seed(2610 + rank)
            hw = Option26FermiDiracMHCHighway(strat, d_model=128, num_heads=2, rank=rank).to(device)
            ur, ui = hw.h_res_unitary_re.float(), hw.h_res_unitary_im.float()
            gram_re = torch.matmul(ur.transpose(-2, -1), ur) + torch.matmul(ui.transpose(-2, -1), ui)
            gram_im = torch.matmul(ur.transpose(-2, -1), ui) - torch.matmul(ui.transpose(-2, -1), ur)
            eye = torch.eye(rank, device=device, dtype=torch.float32).unsqueeze(0)
            self.assertLessEqual(float((gram_re - eye).abs().max().item()), OP26_TEST_UNITARY_INIT_TOL)
            self.assertLessEqual(float(gram_im.abs().max().item()), OP26_TEST_UNITARY_INIT_TOL)

            hp_r, hp_i = complex_l2_normalize_fp32(hw.h_pre_re, hw.h_pre_im)
            hq_r, hq_i = complex_l2_normalize_fp32(hw.h_post_re, hw.h_post_im)
            dot_re = (hp_r * hq_r + hp_i * hq_i).sum(dim=-1)
            dot_im = (hp_r * hq_i - hp_i * hq_r).sum(dim=-1)
            self.assertLessEqual(float(dot_re.abs().max().item()), OP26_TEST_UNITARY_INIT_TOL)
            self.assertLessEqual(float(dot_im.abs().max().item()), OP26_TEST_UNITARY_INIT_TOL)

            y = torch.randn(2, 16, 256, device=device, dtype=dtype)
            zero_byp = torch.zeros(2, 16, rank, 256, device=device, dtype=dtype)
            # Check exact ||resid_scale * H^post(y_hat)||_F == 0.20 before outer beam renormalization
            yf = y.float()
            y_hat = yf * torch.rsqrt(yf.square().sum(dim=-1, keepdim=True) + 1.0e-7)
            yr = y_hat[..., :128].view(2, 16, 1, 2, 64)
            yi = y_hat[..., 128:].view(2, 16, 1, 2, 64)
            upd_r = OPTION26_RESID_SCALE_INIT * (yr * hq_r.t().view(1, 1, rank, 2, 1) - yi * hq_i.t().view(1, 1, rank, 2, 1))
            upd_i = OPTION26_RESID_SCALE_INIT * (yr * hq_i.t().view(1, 1, rank, 2, 1) + yi * hq_r.t().view(1, 1, rank, 2, 1))
            upd_frob = (upd_r.square() + upd_i.square()).sum(dim=(-3, -2, -1)).sqrt()
            self.assertLessEqual(float((upd_frob - OPTION26_RESID_SCALE_INIT).abs().max().item()), 1.0e-4)

            out = hw.post_sublayer(zero_byp, y, torch.tensor([OPTION26_RESID_SCALE_INIT], device=device))
            out_frob = out.float().norm(dim=(-2, -1))
            self.assertLessEqual(float((out_frob - 1.0).abs().max().item()), 1.0e-2)

            cfg = _make_small_cfg(rank=rank)
            model = Option26HighwayGPT(cfg).to(device)
            opt = build_option26_optimizer(model)
            idx = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 64), device=device, dtype=torch.long)
            idx[:, 0] = OP26_TEST_SMALL_BOS
            tgt = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 64), device=device, dtype=torch.long)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss, _ = model.forward_loss(idx, tgt)
                loss.backward()
                opt.step()
            for blk in model.blocks:
                assert isinstance(blk, Option26AsymmetricBlock)
                for hw_m in (blk.mixer_highway, blk.mlp_highway):
                    ur_s, ui_s = hw_m.h_res_unitary_re.float(), hw_m.h_res_unitary_im.float()
                    gr = torch.matmul(ur_s.transpose(-2, -1), ur_s) + torch.matmul(ui_s.transpose(-2, -1), ui_s)
                    gi = torch.matmul(ur_s.transpose(-2, -1), ui_s) - torch.matmul(ui_s.transpose(-2, -1), ur_s)
                    self.assertLessEqual(float((gr - eye).abs().max().item()), OP26_TEST_UNITARY_STEP_TOL)
                    self.assertLessEqual(float(gi.abs().max().item()), OP26_TEST_UNITARY_STEP_TOL)

    def test_no_grad_ckpt_default_and_selective_highway_ckpt_parity(self) -> None:
        default_cfg = Option26HighwayConfig()
        self.assertFalse(default_cfg.use_grad_checkpoint)
        self.assertFalse(default_cfg.selective_highway_ckpt)

        torch.manual_seed(2620)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_off = _make_small_cfg(selective_highway_ckpt=False)
        cfg_on = _make_small_cfg(selective_highway_ckpt=True)
        m_off = Option26HighwayGPT(cfg_off).to(device)
        m_on = Option26HighwayGPT(cfg_on).to(device)
        m_on.load_state_dict(m_off.state_dict())
        m_off.train()
        m_on.train()

        idx = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 64), device=device, dtype=torch.long)
        idx[:, 0] = OP26_TEST_SMALL_BOS
        tgt = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 64), device=device, dtype=torch.long)
        l_off, _ = m_off.forward_loss(idx, tgt)
        l_off.backward()
        l_on, _ = m_on.forward_loss(idx, tgt)
        l_on.backward()
        self.assertLessEqual(float((l_off - l_on).abs().item()), OP26_TEST_CKPT_PARITY_TOL)
        for (n1, p1), (_, p2) in zip(m_off.named_parameters(), m_on.named_parameters()):
            if p1.grad is not None and p2.grad is not None:
                self.assertLessEqual(
                    float((p1.grad.float() - p2.grad.float()).abs().max().item()),
                    OP26_TEST_CKPT_PARITY_TOL,
                    msg=f"selective_highway_ckpt parity mismatch in {n1}",
                )

    def test_bach_hermitian_readout_traceless_ur_invariance_and_rule9(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        # Default strategy=None and embed=None contract (scripts/verify_option26_e2e.py:805-810)
        ro_def = Option26BachHermitianReadout(d_model=128, valid_vocab_size=OP26_TEST_SMALL_VALID_VOCAB, proj_dim=128).to(device)
        psi_def = frobenius_normalize_beam_fp32(torch.randn(1, 32, 2, 256, device=device)).to(dtype).requires_grad_(True)
        tgt_def = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB, (1, 32), device=device, dtype=torch.long)
        l_def, _ = ro_def(psi_def, tgt_def)
        self.assertTrue(torch.isfinite(l_def))

        for rank in (2, 4):
            torch.manual_seed(2630 + rank)
            psi = frobenius_normalize_beam_fp32(torch.randn(2, 16, rank, 256, device=device)).to(dtype)
            packed = ro_def.compute_traceless_packed_fp32(psi)
            rho_re_ref, rho_im_ref = _bach_traceless_oracle(psi, packet_dim=8)
            tr_ref = torch.diagonal(rho_re_ref, dim1=-2, dim2=-1).sum(dim=-1)
            self.assertLessEqual(float(tr_ref.abs().max().item()), 1.0e-5)

            from qdlblocks.functional import complex_polar_express_orth

            a_r = torch.randn(rank, rank, device=device, dtype=torch.float32)
            a_i = torch.randn(rank, rank, device=device, dtype=torch.float32)
            u_r, u_i = complex_polar_express_orth(a_r, a_i, steps=5, compute_dtype=torch.float32)
            eye_r = torch.eye(rank, device=device, dtype=torch.float32)
            for _ in range(4):
                gr = u_r.t() @ u_r + u_i.t() @ u_i
                gi = u_r.t() @ u_i - u_i.t() @ u_r
                cr, ci = 1.5 * eye_r - 0.5 * gr, -0.5 * gi
                u_r, u_i = u_r @ cr - u_i @ ci, u_r @ ci + u_i @ cr
            pr, pi = psi[..., :128].float(), psi[..., 128:].float()
            rot_r = torch.einsum("ab,ctbd->ctad", u_r, pr) - torch.einsum("ab,ctbd->ctad", u_i, pi)
            rot_i = torch.einsum("ab,ctbd->ctad", u_r, pi) + torch.einsum("ab,ctbd->ctad", u_i, pr)
            psi_rot = torch.cat((rot_r, rot_i), dim=-1).to(dtype)
            packed_rot = ro_def.compute_traceless_packed_fp32(psi_rot)
            self.assertLessEqual(float((packed - packed_rot).abs().max().item()), 5.0e-2 if dtype == torch.bfloat16 else 1.0e-5)
            rho_re_rot, rho_im_rot = _bach_traceless_oracle(psi_rot, packet_dim=8)
            self.assertLessEqual(float((rho_re_ref - rho_re_rot).abs().max().item()), 5.0e-2 if dtype == torch.bfloat16 else 1.0e-5)
            self.assertLessEqual(float((rho_im_ref - rho_im_rot).abs().max().item()), 5.0e-2 if dtype == torch.bfloat16 else 1.0e-5)

        for mode in ("pure_quantum", "hybrid"):
            torch.manual_seed(2640)
            strat = resolve_option26_nonlinearity_strategy(mode)
            embed = Option26Layer0PurifiedEmbedding(
                vocab_size=OP26_TEST_SMALL_VOCAB, strategy=strat, d_model=128, rank=2, frame_k=16
            ).to(device)
            targets = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB, (2, 64), device=device, dtype=torch.long)
            targets[:, 0] = -100
            x_beam = frobenius_normalize_beam_fp32(torch.randn(2, 64, 2, 256, device=device)).to(dtype).detach().requires_grad_(True)

            bach = Option26BachHermitianReadout(
                strategy=strat, d_model=128, valid_vocab_size=OP26_TEST_SMALL_VALID_VOCAB,
                packet_dim=8, proj_dim=128, slice_tokens=32,
            ).to(device)
            rep_bach = audit_chunked_nll_autograd_efficiency(
                lambda: bach(x_beam, targets)[0],
                fn_name=f"Option26BachHermitian[{mode}]",
                num_chunks=4,
                max_bwd_to_fwd_bmm_ratio=OP26_TEST_MAX_BWD_BMM_RATIO,
                max_bwd_to_fwd_pow_ratio=OP26_TEST_MAX_BWD_POW_RATIO,
                forbid_exponential_ops=(mode == "pure_quantum"),
            )
            self.assertTrue(rep_bach.passed, msg=f"Rule-9 failed on Bach[{mode}]: {rep_bach}")

            train_loss, _ = bach.forward_loss(x_beam.detach(), targets)
            bach.prepare_eval_cache()
            nll_s, hits_s, cnt_s = bach.evaluate_chunked_nll_and_top1(x_beam.detach(), targets)
            self.assertEqual(cnt_s, 126)
            self.assertLessEqual(abs(float(train_loss.item()) - (nll_s / float(cnt_s))), OP26_TEST_BACH_PARITY_TOL)
            self.assertTrue(0.0 <= hits_s <= float(cnt_s))
            bach.invalidate_eval_cache()
            self.assertIsNone(bach._eval_w_vocab)

            born = Option25ChunkedFlatBornReadout(
                strategy=strat, valid_vocab_size=OP26_TEST_SMALL_VALID_VOCAB, slice_tokens=32, vocab_chunk_size=256
            ).to(device)
            rep_born = audit_chunked_nll_autograd_efficiency(
                lambda: born.forward_loss(x_beam, targets, embed)[0],
                fn_name=f"Option26ChunkedFlatBorn[{mode}]",
                num_chunks=4,
                max_bwd_to_fwd_bmm_ratio=OP26_TEST_MAX_BWD_BMM_RATIO,
                max_bwd_to_fwd_pow_ratio=OP26_TEST_MAX_BWD_POW_RATIO,
                forbid_exponential_ops=(mode == "pure_quantum"),
            )
            self.assertTrue(rep_born.passed, msg=f"Rule-9 failed on Born[{mode}]: {rep_born}")

    def test_l6_d512_params_analytical_flops_and_purity(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for readout_type, expected_gf in (
            ("chunked_flat_born", OP26_TEST_GF_BORN_R2),
            ("bach_hermitian", OP26_TEST_GF_BACH_R2),
        ):
            cfg = Option26HighwayConfig(
                num_layers=6, d_model=512, num_heads=8, rank=2, max_seq_len=2048,
                readout_type=readout_type,  # type: ignore[arg-type]
            )
            gf = compute_option26_analytical_gf_per_tok(cfg, seq_len=2048)
            self.assertAlmostEqual(gf, expected_gf, places=6)

        for rank in (2, 4):
            torch.manual_seed(2650 + rank)
            cfg = Option26HighwayConfig(num_layers=6, d_model=512, num_heads=8, rank=rank, max_seq_len=64)
            model = Option26HighwayGPT(cfg).to(device)
            self.assertEqual(model.layer_schedule, ("kraus", "kraus", "kraus", "attn", "kraus", "attn"))
            counts = model.count_params_breakdown()
            if rank == 2:
                self.assertEqual(counts["active_trunk_params"], OP26_TEST_TRUNK_EXACT_R2)
            self.assertGreaterEqual(counts["active_trunk_params"], OP26_TEST_TRUNK_MIN)
            self.assertLessEqual(counts["active_trunk_params"], OP26_TEST_TRUNK_MAX)

            idx = torch.randint(0, 50256, (1, 64), device=device, dtype=torch.long)
            idx[:, 0] = cfg.bos_token_id
            rows = model.get_layer_purity_and_eff_rank(idx)
            self.assertEqual(
                tuple(r["layer_name"] for r in rows),
                ("embed_0", "layer_0_kraus", "layer_1_kraus", "layer_2_kraus", "layer_3_attn", "layer_4_kraus", "layer_5_attn"),
            )
            self.assertGreaterEqual(rows[0]["mean_purity"], OP26_TEST_PURITY_MIN)
            self.assertLessEqual(rows[0]["mean_purity"], OP26_TEST_PURITY_MAX)
            for r in rows:
                self.assertLessEqual(r["max_frob_err"], OP26_TEST_FROB_TOL)
                self.assertGreaterEqual(r["eff_rank_inv_purity"], 1.0 - 1.0e-3)
                self.assertLessEqual(r["eff_rank_inv_purity"], float(rank) + 1.0e-3)

            taus = model.get_attention_tau_and_beta_range()
            self.assertGreaterEqual(taus["min_tau"], -0.15)
            self.assertLessEqual(taus["max_tau"], 0.80)
            telem = model.collect_attention_telemetry(idx, query_chunk_size=32)
            self.assertIn("layer_3_attn", telem)
            self.assertIn("layer_5_attn", telem)
            self.assertTrue(math.isfinite(telem["layer_3_attn"]["s_tilde_mean"]))
            comps = model.blocks[0].get_profile_components()
            self.assertEqual(
                set(comps.keys()),
                {"highway_pre_1", "mixer", "highway_post_1", "highway_pre_2", "mlp", "highway_post_2"},
            )
            del model

    def test_r2_r4_bos_zero_leakage_and_long_range_t10_to_t50(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        combos = (("pure_quantum", "relu_sq", 2), ("pure_quantum", "relu_sq", 3), ("hybrid", "boltzmann_softmax", 2))
        for mode, h_attn, ramp_p in combos:
            for rank in (2, 4):
                torch.manual_seed(2660 + rank + ramp_p)
                cfg = Option26HighwayConfig(
                    vocab_size=50304, valid_vocab_size=50257, bos_token_id=50256,
                    num_layers=6, d_model=512, num_heads=8, rank=rank, max_seq_len=64,
                    mode=mode, hybrid_attn_mode=h_attn, attn_ramp_power=ramp_p,  # type: ignore[arg-type]
                )
                model = Option26HighwayGPT(cfg).to(device).eval()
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

    def test_partition_routing_and_strict_quantum_dispatch_purity(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = _make_small_cfg(readout_type="bach_hermitian")
        model = Option26HighwayGPT(cfg).to(device)
        parts = partition_option26_parameters(model)
        assigned = {id(p) for grp in parts.values() for p in grp}
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(assigned, trainable)

        name_by_bucket = {
            bkt: {n for n, p in model.named_parameters() if id(p) in {id(x) for x in grp}}
            for bkt, grp in parts.items()
        }
        self.assertIn("readout.w_vocab", name_by_bucket["adam_embed"])
        self.assertIn("readout.w_proj", name_by_bucket["muon_real_matrices"])
        self.assertTrue(any(n.endswith(".w_qkv_re") for n in name_by_bucket["muon_complex_pairs"]))
        self.assertTrue(any(n.endswith(".h_res_unitary_re") for n in name_by_bucket["muon_complex_unitary"]))
        self.assertTrue(any(n.endswith(".tau_raw") for n in name_by_bucket["adam_tau"]))
        self.assertTrue(any(n.endswith(".h_pre_re") for n in name_by_bucket["adam_body"]))
        self.assertTrue(any(n.endswith(".alpha_fd") for n in name_by_bucket["adam_body"]))
        self.assertTrue(any(n.endswith(".bw_proj_w") for n in name_by_bucket["adam_body"]))
        self.assertTrue(any(n.endswith(".mixer_scale") for n in name_by_bucket["adam_body"]))

        for ro_type in ("bach_hermitian", "chunked_flat_born"):
            probe = compliance_g4_probe(readout_type=ro_type)
            with StrictQuantumDispatchMode() as mode:
                loss = probe["loss_fn"]()
                loss.backward()
            self.assertEqual(mode.forbidden_hits(), {}, msg=f"G4 forbidden ops for {ro_type}")
            self.assertEqual(mode.complex_alloc_ops, [], msg=f"G4 complex allocs for {ro_type}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for compiled block & telemetry checks")
    def test_compiled_cuda_zero_graph_breaks_fwd_bwd_and_telemetry(self) -> None:
        device = torch.device("cuda")
        for rank in (2, 4):
            torch.manual_seed(2680 + rank)
            cfg = _make_small_cfg(rank=rank, readout_type="bach_hermitian")
            model = Option26HighwayGPT(cfg).to(device)
            x_blk = frobenius_normalize_beam_fp32(torch.randn(1, 128, rank, 256, device=device)).to(torch.bfloat16)
            doc_ids = torch.zeros((1, 128), device=device, dtype=torch.int32)
            for b_idx in (0, 3):
                exp_out = torch._dynamo.explain(model.blocks[b_idx])(x_blk, doc_ids)
                self.assertEqual(int(getattr(exp_out, "graph_break_count", -1)), 0)

            comps = model.blocks[0].get_profile_components()
            ket_c, byp_c = comps["highway_pre_1"](x_blk)
            y_c = comps["mixer"](ket_c, doc_ids)
            for cname, fn_args in (
                ("highway_pre_1", (x_blk,)),
                ("mixer", (ket_c, doc_ids)),
                ("highway_post_1", (byp_c, y_c)),
            ):
                exp_c = torch._dynamo.explain(comps[cname])(*fn_args)
                self.assertEqual(int(getattr(exp_c, "graph_break_count", -1)), 0)

            opt = build_option26_optimizer(model)
            model.enable_compiled_blocks(dynamic=False)
            model.train()
            idx = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 128), device=device, dtype=torch.long)
            idx[:, 0] = OP26_TEST_SMALL_BOS
            tgt = torch.randint(0, OP26_TEST_SMALL_VALID_VOCAB - 1, (2, 128), device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss, _ = model.forward_loss(idx, tgt)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            step_res = opt.step()
            self.assertFalse(bool(step_res["skipped"]))

            model.eval()
            telem = model.collect_attention_telemetry(idx, query_chunk_size=64)
            self.assertIn("layer_3_attn", telem)
            model.prepare_eval_cache()
            nll_s, hits_s, cnt_s = model.evaluate_chunked_nll_and_top1(idx, tgt)
            self.assertGreater(cnt_s, 0)
            self.assertTrue(math.isfinite(nll_s))
            self.assertTrue(0.0 <= hits_s <= float(cnt_s))
            model.invalidate_eval_cache()


if __name__ == "__main__":
    unittest.main()
