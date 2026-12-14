"""CPU Unit, Invariant, Dynamo, and Gate-G4 Tests for Option 2.6 Tail Arm B (`TN-gram` + `K=64`).

Runnable directly with:
`CUDA_VISIBLE_DEVICES="" /home/nixos/scratch/.venv/bin/python -m unittest -v tests/test_option26_tail_arm_b_unit.py`
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.layers.option26_highway import frobenius_normalize_beam_fp32  # noqa: E402
from qdlblocks.layers.option26_tngram import Option26CollisionFreeTNGramMemory  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    Option26HighwayGPT,
    compliance_g4_probe,
    compute_option26_analytical_gf_per_tok,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ARM_B_BOS_TOKEN: int = 50256
ARM_B_FULL_VOCAB: int = 50304
ARM_B_FULL_VALID_VOCAB: int = 50257
ARM_B_EXACT_TRUNK_R2: int = 66_159_692
ARM_B_GATE_INIT_TARGET: float = 0.10
ARM_B_GATE_INIT_TOL: float = 0.025
ARM_B_ISO_ERR_TOL: float = 5.0e-4
ARM_B_PURITY_MIN: float = 0.55
ARM_B_PURITY_MAX: float = 0.75
ARM_B_SMALL_VOCAB: int = 512
ARM_B_SMALL_VALID_VOCAB: int = 500
ARM_B_SMALL_BOS: int = 499


def _make_arm_b_small_cfg(
    *,
    frame_k: int = 64,
    use_tngram: bool = True,
    ngram_rank: int = 32,
    use_grad_checkpoint: bool = False,
    selective_highway_ckpt: bool = False,
) -> Option26HighwayConfig:
    return Option26HighwayConfig(
        vocab_size=ARM_B_SMALL_VOCAB,
        valid_vocab_size=ARM_B_SMALL_VALID_VOCAB,
        bos_token_id=ARM_B_SMALL_BOS,
        num_layers=4,
        d_model=128,
        num_heads=2,
        rank=2,
        frame_k=frame_k,
        chunk_size=64,
        max_seq_len=128,
        mode="pure_quantum",
        readout_type="bach_hermitian",
        use_tngram=use_tngram,
        ngram_rank=ngram_rank,
        ngram_layers=(0, 1, 2),
        use_grad_checkpoint=use_grad_checkpoint,
        grad_checkpoint_every=1,
        selective_highway_ckpt=selective_highway_ckpt,
        readout_slice_tokens=32,
        vocab_chunk_size=256,
        bach_packet_dim=8,
        bach_proj_dim=128,
    )


class TestOption26TailArmB(unittest.TestCase):
    """Arm B CPU unit tests for `Option26CollisionFreeTNGramMemory` & `Option26HighwayGPT` wiring."""

    def test_config_validation_frame_k_and_tngram_params(self) -> None:
        with self.assertRaises(ValueError):
            Option26HighwayConfig(frame_k=0)
        with self.assertRaises(ValueError):
            Option26HighwayConfig(ngram_rank=0)
        with self.assertRaises(ValueError):
            Option26HighwayConfig(vac_proj_floor=-0.01)
        with self.assertRaises(ValueError):
            Option26HighwayConfig(vac_proj_floor=float("nan"))
        with self.assertRaises(ValueError):
            Option26HighwayConfig(ngram_layers=(-1, 0))
        with self.assertRaises(ValueError):
            Option26HighwayConfig(num_layers=2, use_tngram=True, ngram_layers=(0, 1, 2))
        with self.assertRaises(ValueError):
            Option26CollisionFreeTNGramMemory(vocab_size=ARM_B_SMALL_VOCAB, d_model=128, rank_ng=0)

        cfg_small_no_ng = Option26HighwayConfig(num_layers=2, use_tngram=False)
        self.assertEqual(cfg_small_no_ng.ngram_layers, (0, 1, 2))
        cfg_small_valid_ng = Option26HighwayConfig(num_layers=2, use_tngram=True, ngram_layers=(0, 1))
        self.assertEqual(cfg_small_valid_ng.ngram_layers, (0, 1))

        cfg_diff = Option26HighwayConfig(
            readout_type="diffuse_homodyne_plus",
            frame_k=64,
            r_diff=32,
            lambda_diff_min=0.05,
            lambda_diff_max=0.35,
            vac_proj_floor=0.05,
        )
        gf = compute_option26_analytical_gf_per_tok(cfg_diff, seq_len=2048)
        self.assertGreater(gf, 0.5)

    def test_bos_zero_cross_document_leakage_features_and_backbone(self) -> None:
        torch.manual_seed(26001)
        tngram = Option26CollisionFreeTNGramMemory(
            vocab_size=ARM_B_FULL_VOCAB, d_model=128, rank_ng=64, inject_layers=(0, 1, 2)
        ).eval()

        # Sequence length edge cases (T=1, T=2, doc_ids=None)
        f_t1 = tngram.compute_ngram_features(torch.tensor([[10]]), torch.tensor([[0]]))
        self.assertEqual(float(f_t1.abs().max().item()), 0.0)
        f_t2 = tngram.compute_ngram_features(torch.tensor([[10, 20]]), None)
        self.assertEqual(float(f_t2[:, 0].abs().max().item()), 0.0)
        self.assertGreater(float(f_t2[:, 1, :64].abs().max().item()), 0.0)
        self.assertEqual(float(f_t2[:, 1, 64:].abs().max().item()), 0.0)

        # Mid-sequence <BOS> leakage test on f_2, f_3
        idx_a = torch.randint(0, ARM_B_BOS_TOKEN, (2, 48), dtype=torch.long)
        idx_a[:, 0] = ARM_B_BOS_TOKEN
        idx_a[0, 19] = ARM_B_BOS_TOKEN
        idx_a[1, 27] = ARM_B_BOS_TOKEN

        idx_b = idx_a.clone()
        idx_b[0, :19] = torch.randint(0, ARM_B_BOS_TOKEN, (19,), dtype=torch.long)
        idx_b[1, :27] = torch.randint(0, ARM_B_BOS_TOKEN, (27,), dtype=torch.long)

        doc_a = (idx_a == ARM_B_BOS_TOKEN).to(torch.int32).cumsum(dim=-1)
        doc_b = (idx_b == ARM_B_BOS_TOKEN).to(torch.int32).cumsum(dim=-1)
        feat_a = tngram.compute_ngram_features(idx_a, doc_a)
        feat_b = tngram.compute_ngram_features(idx_b, doc_b)

        # Exact 0.0 diff at and after <BOS>
        self.assertEqual(float((feat_a[0, 19:] - feat_b[0, 19:]).abs().max().item()), 0.0)
        self.assertEqual(float((feat_a[1, 27:] - feat_b[1, 27:]).abs().max().item()), 0.0)
        # Exact 0.0 at <BOS> itself, f_3 == 0 at <BOS>+1, both active at <BOS>+2
        self.assertEqual(float(feat_a[0, 19].abs().max().item()), 0.0)
        self.assertGreater(float(feat_a[0, 20, :64].abs().max().item()), 0.0)
        self.assertEqual(float(feat_a[0, 20, 64:].abs().max().item()), 0.0)
        self.assertGreater(float(feat_a[0, 21, 64:].abs().max().item()), 0.0)

        # Full Option26HighwayGPT backbone x_beam zero leakage across mid-sequence <BOS>
        cfg = _make_arm_b_small_cfg(frame_k=64, use_tngram=True, ngram_rank=32)
        model = Option26HighwayGPT(cfg).eval()
        idx_m1 = torch.randint(0, ARM_B_SMALL_BOS, (2, 48), dtype=torch.long)
        idx_m1[:, 0] = ARM_B_SMALL_BOS
        idx_m1[0, 17] = ARM_B_SMALL_BOS
        idx_m1[1, 29] = ARM_B_SMALL_BOS
        idx_m2 = idx_m1.clone()
        idx_m2[0, :17] = torch.randint(0, ARM_B_SMALL_BOS, (17,), dtype=torch.long)
        idx_m2[1, :29] = torch.randint(0, ARM_B_SMALL_BOS, (29,), dtype=torch.long)
        with torch.no_grad():
            x1, _ = model(idx_m1)
            x2, _ = model(idx_m2)
        self.assertEqual(float((x1[0, 17:] - x2[0, 17:]).abs().max().item()), 0.0)
        self.assertEqual(float((x1[1, 29:] - x2[1, 29:]).abs().max().item()), 0.0)

    def test_step0_gate_mean_and_non_scalar_variance_telemetry(self) -> None:
        torch.manual_seed(26002)
        cfg = _make_arm_b_small_cfg(frame_k=64, use_tngram=True, ngram_rank=32)
        model = Option26HighwayGPT(cfg).eval()
        idx = torch.randint(0, ARM_B_SMALL_BOS, (2, 64), dtype=torch.long)
        idx[:, 0] = ARM_B_SMALL_BOS

        telem = model.collect_tngram_telemetry(idx)
        self.assertEqual(set(telem.keys()), {"layer_0", "layer_1", "layer_2"})
        assert model.tngram is not None
        self.assertEqual(model.tngram.get_gate_telemetry(), telem)
        for l_key, stats in telem.items():
            self.assertAlmostEqual(
                stats["gate_mean"], ARM_B_GATE_INIT_TARGET, delta=ARM_B_GATE_INIT_TOL, msg=f"{l_key} gate_mean"
            )
            self.assertGreater(stats["gate_token_var"], 0.0, msg=f"{l_key} must vary across tokens")
            self.assertGreater(stats["gate_channel_std"], 0.0, msg=f"{l_key} must vary across channels")

        # Direct inject_into_ket contract check (injected vs pass-through layer)
        doc_ids = model._compute_doc_ids(idx)
        ng_feat = model.tngram.compute_ngram_features(idx, doc_ids)
        ket = torch.randn(2, 64, 256)
        k_out0, st0 = model.tngram.inject_into_ket(0, ket, ng_feat, collect_telemetry=True)
        k_out3, st3 = model.tngram.inject_into_ket(3, ket, ng_feat, collect_telemetry=True)
        self.assertIsNotNone(st0)
        self.assertIsNone(st3)
        self.assertEqual(float((k_out3 - ket).abs().max().item()), 0.0)
        self.assertGreater(float((k_out0 - ket).abs().max().item()), 0.0)

    def test_k64_tngram_l6_d512_invariants_and_backward_grads(self) -> None:
        torch.manual_seed(26003)
        cfg_full = Option26HighwayConfig(
            vocab_size=ARM_B_FULL_VOCAB,
            valid_vocab_size=ARM_B_FULL_VALID_VOCAB,
            bos_token_id=ARM_B_BOS_TOKEN,
            num_layers=6,
            d_model=512,
            num_heads=8,
            rank=2,
            frame_k=64,
            max_seq_len=64,
            use_tngram=True,
            ngram_rank=128,
            ngram_layers=(0, 1, 2),
        )
        model_full = Option26HighwayGPT(cfg_full).eval()
        counts = model_full.count_params_breakdown()
        self.assertEqual(counts["active_trunk_params"], ARM_B_EXACT_TRUNK_R2)
        self.assertGreater(counts["tngram_params"], 0)
        for n, _ in model_full.tngram.named_parameters():  # type: ignore[union-attr]
            full_n = f"tngram.{n}"
            self.assertIn("ngram", full_n.lower())

        idx_f = torch.randint(0, ARM_B_BOS_TOKEN, (1, 32), dtype=torch.long)
        idx_f[:, 0] = ARM_B_BOS_TOKEN
        rows = model_full.get_layer_purity_and_eff_rank(idx_f)
        self.assertGreaterEqual(rows[0]["mean_purity"], ARM_B_PURITY_MIN)
        self.assertLessEqual(rows[0]["mean_purity"], ARM_B_PURITY_MAX)
        for row in rows:
            self.assertLessEqual(row["max_frob_err"], ARM_B_ISO_ERR_TOL, msg=f"IsoErr failed at {row['layer_name']}")
        del model_full

        # Backward finite-grad check (default & checkpointed)
        for use_ckpt, hw_ckpt in ((False, False), (True, True)):
            cfg_s = _make_arm_b_small_cfg(
                frame_k=64, use_tngram=True, ngram_rank=32,
                use_grad_checkpoint=use_ckpt, selective_highway_ckpt=hw_ckpt,
            )
            m = Option26HighwayGPT(cfg_s).train()
            idx_s = torch.randint(0, ARM_B_SMALL_BOS, (2, 64), dtype=torch.long)
            idx_s[:, 0] = ARM_B_SMALL_BOS
            tgt_s = torch.randint(0, ARM_B_SMALL_BOS, (2, 64), dtype=torch.long)
            loss, _ = m.forward_loss(idx_s, tgt_s)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            assert m.tngram is not None
            for pname, p in m.tngram.named_parameters():
                self.assertIsNotNone(p.grad, msg=f"Missing grad on tngram.{pname}")
                assert p.grad is not None
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on tngram.{pname}")

    def test_strict_quantum_dispatch_and_dynamo_zero_graph_breaks(self) -> None:
        for ro_type in ("bach_hermitian", "chunked_flat_born"):
            probe = compliance_g4_probe(readout_type=ro_type, use_tngram=True, frame_k=64)
            with StrictQuantumDispatchMode() as mode:
                loss = probe["loss_fn"]()
                loss.backward()
            self.assertEqual(mode.forbidden_hits(), {}, msg=f"G4 forbidden ops for {ro_type}")
            self.assertEqual(mode.complex_alloc_ops, [], msg=f"G4 complex allocs for {ro_type}")

        cfg = _make_arm_b_small_cfg(frame_k=64, use_tngram=True, ngram_rank=32)
        model = Option26HighwayGPT(cfg).eval()
        assert model.tngram is not None
        x_blk = frobenius_normalize_beam_fp32(torch.randn(1, 64, 2, 256)).to(torch.float32)
        doc_ids = torch.zeros((1, 64), dtype=torch.int32)
        idx = torch.randint(0, ARM_B_SMALL_BOS, (1, 64), dtype=torch.long)
        idx[:, 0] = ARM_B_SMALL_BOS
        ng_feat = model.tngram.compute_ngram_features(idx, doc_ids)
        inj0 = model.tngram.get_layer_injector(0)
        assert inj0 is not None

        for blk_idx in (0, 3):
            exp_2 = torch._dynamo.explain(model.blocks[blk_idx])(x_blk, doc_ids)
            self.assertEqual(int(getattr(exp_2, "graph_break_count", -1)), 0)
            exp_4 = torch._dynamo.explain(model.blocks[blk_idx])(x_blk, doc_ids, inj0, ng_feat)
            self.assertEqual(int(getattr(exp_4, "graph_break_count", -1)), 0)
            exp_3 = torch._dynamo.explain(model.blocks[blk_idx])(x_blk, doc_ids, lambda k: inj0(k, ng_feat))
            self.assertEqual(int(getattr(exp_3, "graph_break_count", -1)), 0)

    def test_diffuse_homodyne_plus_config_propagation_and_uncached_eval(self) -> None:
        torch.manual_seed(26004)
        cfg = Option26HighwayConfig(
            vocab_size=384,
            valid_vocab_size=360,
            bos_token_id=359,
            num_layers=2,
            d_model=128,
            num_heads=2,
            rank=2,
            frame_k=16,
            chunk_size=32,
            max_seq_len=64,
            readout_type="diffuse_homodyne_plus",
            readout_slice_tokens=16,
            r_diff=16,
            lambda_diff_min=0.10,
            lambda_diff_max=0.40,
            vac_proj_floor=0.12,
        )
        model = Option26HighwayGPT(cfg).eval()
        ro = model.readout
        self.assertEqual(ro.d_model, 128)
        self.assertEqual(ro.num_heads, 2)
        self.assertEqual(ro.rank, 2)
        self.assertEqual(ro.valid_vocab_size, 360)
        self.assertEqual(ro.padded_vocab_size, 384)
        self.assertEqual(ro.r_diff, 16)
        self.assertEqual(ro.u_diff.shape, (256, 16))
        self.assertEqual(ro.v_diff.shape, (256, 16))
        self.assertAlmostEqual(ro.lambda_min, 0.10, places=6)
        self.assertAlmostEqual(ro.lambda_max, 0.40, places=6)
        self.assertAlmostEqual(ro.vac_proj_floor, 0.12, places=6)
        self.assertEqual(ro.slice_tokens, 16)
        self.assertTrue(ro.cfg.quadrature_init)
        self.assertEqual(len(ro._w_vocab_ref_box), 1)
        self.assertIs(ro._w_vocab_ref_box[0], model.embed)
        self.assertIsNone(ro._eval_w_vocab)

        # Verify no parameter double-registration under readout.*
        ro_param_names = [n for n, _ in ro.named_parameters()]
        self.assertFalse(any("psi_re" in n or "frame_re" in n for n in ro_param_names))

        idx = torch.randint(0, 359, (2, 16), dtype=torch.long)
        idx[:, 0] = 359
        tgt = torch.randint(0, 359, (2, 16), dtype=torch.long)
        tgt[:, 0] = -100
        with torch.no_grad():
            x_beam = model.forward_backbone(idx)
            nll_tok, ranks = ro.compute_exact_nll_and_rank(x_beam, tgt.reshape(-1))
            nll_sum, top1_hits, n_valid = ro.evaluate_chunked_nll_and_top1(x_beam, tgt)
            m_nll_sum, m_top1_hits, m_n_valid = model.evaluate_chunked_nll_and_top1(idx, tgt)

        self.assertEqual(n_valid, 30)
        self.assertEqual(m_n_valid, 30)
        self.assertAlmostEqual(nll_sum, m_nll_sum, places=5)
        self.assertEqual(top1_hits, m_top1_hits)
        self.assertAlmostEqual(float(nll_tok.sum().item()), nll_sum, places=5)
        self.assertEqual(ranks.shape, (32,))
        self.assertTrue((ranks >= 1).all() and (ranks <= 360).all())
        telem = ro.get_diffuse_telemetry()
        self.assertGreaterEqual(telem["lambda_diff_min"], 0.10 - 1.0e-6)
        self.assertLessEqual(telem["lambda_diff_max"], 0.40 + 1.0e-6)
        self.assertGreaterEqual(telem["vac_proj_min"], 0.12 - 1.0e-6)
