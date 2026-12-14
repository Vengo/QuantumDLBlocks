#!/usr/bin/env python3
"""Opaque-Box E2E Verification Unit & Compliance Tests for Option 2.6 Tail Ablation & Race.

Covers `TEST_INFRA.md` Tiers 1–4 on CPU by default (`CUDA_VISIBLE_DEVICES=""`):
- Tier 1: `K=64` Layer-0 purity & isometry, Arm A `|psi_diff>` orthogonality + non-normalized
  `sqrt(2*D/r_diff)` variance parity + purity-routed `lambda_diff in [0.05, 0.35]` + `vac_proj >= 0.05`,
  Arm B `<BOS>`-safe `TN-gram` CP factors + `0.10` gate init, 5-bucket calibration exact identity.
- Tier 2: `EffRank == 1.0` collapse safety, `<BOS>` mid-sequence `0.0` leakage & short seqs (`T=1,2`),
  extreme `Ngram`/`Embed+Readout` grad spikes leaving `Backbone` unthrottled, Stiefel `<= 1e-5`.
- Tier 3: Combined `K=64` + Arm A + Arm B + `StrictQuantumDispatchMode` + EMA + 5-bucket calibration.
- Tier 4: Real repo `--verify` (AST `--strict`, Rule-9, G1–G6, `git diff --name-only`), synthetic
  Stage 1 / `50M` / `4,000s` artifact audits (incl. `gpu_power_limit_w == 250.0`), optional `--run-gpu`.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.layers.option25_purified_highway import (  # noqa: E402
    Option25Layer0PurifiedEmbedding,
    Option25PureQuantumNonlinearityStrategy,
    rational_sigmoid_01,
)
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    _compute_gram_eigs_real_block,
)
from scripts.custom_autograd_efficiency_linter import lint_autograd_source  # noqa: E402
from scripts.verify_option26_tail_e2e import (  # noqa: E402
    CALIB_BUCKET_NAMES,
    EXPECTED_EFFRANK_LAYERS,
    TAIL_LAMBDA_DIFF_MAX,
    TAIL_LAMBDA_DIFF_MIN,
    TAIL_MAX_ISO_ERR,
    TAIL_STIEFEL_TOL,
    TAIL_VAC_PROJ_MIN,
    arm_a_orthogonal_diffuse_oracle,
    arm_b_tngram_oracle,
    five_bucket_calibration_oracle,
    run_gpu_tail_e2e_suite,
    run_verify,
    validate_five_bucket_calibration_dict,
    validate_tail_run_results,
    validate_tail_stage1_results,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TAIL_TEST_ORTH_TOL: float = 1.0e-5
TAIL_TEST_BOS_TOL: float = 1.0e-6
TAIL_TEST_CE_TOL: float = 1.0e-6


def _require_tail_modules(mod_names: tuple[str, ...]) -> dict[str, object]:
    """Import M1/M2/M3 modules or skip cleanly during Phase 1 unless `OPTION26_TAIL_REQUIRE_ARTIFACTS=1`."""
    strict = os.environ.get("OPTION26_TAIL_REQUIRE_ARTIFACTS") == "1"
    loaded: dict[str, object] = {}
    missing: list[str] = []
    for m in mod_names:
        try:
            loaded[m] = importlib.import_module(m)
        except ImportError:
            missing.append(m)
    if missing:
        msg = f"Tail module(s) not yet implemented (Phase 1): {', '.join(missing)}"
        if strict:
            raise AssertionError(msg)
        raise unittest.SkipTest(msg)
    return loaded


def _write_temp_tail_run(
    tmp_dir: Path,
    run_key: str,
    extra_summary: dict[str, object],
    eval_records: list[dict[str, object]],
) -> Path:
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="OPT26_TAIL",
        plan_id="TAIL_E2E_VERIFY",
        task_domain="fineweb_speedrun",
        hypothesis_intent="Synthetic Option 2.6 tail E2E artifact validation.",
        architecture_summary="Option2.6 6Lx512 r=2 K=64 tail",
        hardware_budget="NVIDIA GeForce RTX 3090 (250.0W local RTX 3090)",
        arch_family="option26_tail_ablations",
        batch_size=8,
        seq_len=2048,
        total_steps=3052,
        target_tokens_M=50.0,
        params_M=120.5,
        active_dense_params_M=66.4,
        embed_dim=512,
        num_layers=6,
    )
    logger = StandardizedExperimentLogger(
        intent,
        live_logs_dir=tmp_dir,
        model_cards_dir=tmp_dir / "cards",
        auto_write_header=True,
    )
    logger.log_step(1, 9.8, 29000.0, lr_mult=1.0, tokens_M=0.0164)
    logger.log_step(3052, 4.25, 29500.0, lr_mult=1.0, tokens_M=50.0)
    for ev in eval_records:
        logger.log_eval(int(ev.get("step", 3052)), dict(ev))
    logger.finalize(extra_summary=dict(extra_summary))
    return logger.results_path


def _synthetic_tail_summary(tmp_cal: dict[str, object]) -> dict[str, object]:
    diag = {
        "layer_eff_ranks_inv": {k: 1.62 for k in EXPECTED_EFFRANK_LAYERS},
        "layer_eff_ranks_vn": {k: 1.75 for k in EXPECTED_EFFRANK_LAYERS},
        "tau_range": {"min_tau": -0.09, "max_tau": 0.08, "mean_tau": -0.01},
        "iso_err": 2.4e-4,
        "diffuse_telemetry": {"lambda_diff_min": 0.08, "lambda_diff_max": 0.31, "lambda_diff_mean": 0.19, "vac_proj_min": 0.07},
    }
    return {
        "variant": "diffuse_homodyne_plus",
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "gpu_power_limit_w": 250.0,
        "num_steps": 3052,
        "zero_data_peek_verified": True,
        "step0_official_10m_ce": 10.95,
        "steady_tok_per_s": 29500.0,
        "param_counts": {"active_trunk_params": 66_200_000},
        "final_diagnostics": diag,
        "official_10m_raw_val_ce": 4.35,
        "official_10m_ema_val_ce": 4.27,
        "calibration_raw_rep64k": tmp_cal,
        "calibration_ema_rep64k": tmp_cal,
        "calibration_raw_shard0_1m": tmp_cal,
        "calibration_ema_shard0_1m": tmp_cal,
        "grad_balance_history": [
            {
                "step": 100,
                "grad_norm_backbone": 0.42,
                "grad_norm_embed_readout": 0.84,
                "grad_norm_ngram": 0.31,
                "grad_norm_ratio_er_over_bb": 2.0,
                "grad_norm_ratio_ng_over_bb": 0.738,
                "grad_norm_ratio_alert": False,
            }
        ],
    }


class TestOption26TailE2E(unittest.TestCase):
    """Comprehensive CPU-safe E2E test suite covering Option 2.6 tail Tiers 1–4."""

    def test_tier1_k64_layer0_purity_and_isometry(self) -> None:
        torch.manual_seed(2601)
        default_cfg = Option26HighwayConfig()
        self.assertEqual(default_cfg.frame_k, 32)
        k64_cfg = Option26HighwayConfig(frame_k=64)
        self.assertEqual(k64_cfg.frame_k, 64)

        strategy = Option25PureQuantumNonlinearityStrategy(attn_ramp_power=3)
        emb = Option25Layer0PurifiedEmbedding(vocab_size=256, strategy=strategy, d_model=128, rank=2, frame_k=64)
        self.assertEqual(tuple(emb.frame_re.shape), (64, 128))
        idx = torch.randint(0, 256, (4, 64), dtype=torch.long)
        psi0 = emb(idx)
        _, stats = _compute_gram_eigs_real_block(psi0)
        self.assertLessEqual(stats["max_frob_err"], TAIL_MAX_ISO_ERR)
        self.assertGreaterEqual(stats["mean_purity"], 0.55)
        self.assertLessEqual(stats["mean_purity"], 0.75)

    def test_tier1_arm_a_orthogonality_variance_scaling_and_purity_routing(self) -> None:
        torch.manual_seed(2602)
        b_sz, seq_t, d_m, n_h, r_diff = 2, 16, 128, 4, 32
        psi_raw = torch.randn((b_sz, seq_t, 2, 2 * d_m), dtype=torch.float32)
        psi_beam = psi_raw / psi_raw.norm(dim=(-2, -1), keepdim=True)
        h_re = torch.tensor([[0.95, 0.25]] * n_h, dtype=torch.float32)
        h_im = torch.zeros((n_h, 2), dtype=torch.float32)

        psi_s, psi_d = arm_a_orthogonal_diffuse_oracle(psi_beam, h_re, h_im)
        sr, si = psi_s[..., :d_m], psi_s[..., d_m:]
        dr, di = psi_d[..., :d_m], psi_d[..., d_m:]
        ov_re = (sr * dr + si * di).sum(dim=-1)
        ov_im = (sr * di - si * dr).sum(dim=-1)
        self.assertLessEqual(float(ov_re.abs().max().item()), TAIL_TEST_ORTH_TOL)
        self.assertLessEqual(float(ov_im.abs().max().item()), TAIL_TEST_ORTH_TOL)
        self.assertLessEqual(float((psi_d.norm(dim=-1) - 1.0).abs().max().item()), TAIL_TEST_ORTH_TOL)

        # Non-normalized sqrt(2*D / r_diff) scaling matches sharp 1/sqrt(2*D) std, avoiding 1/r_diff collision floor
        two_d = 2 * d_m
        u_q, _ = torch.linalg.qr(torch.randn((two_d, r_diff), dtype=torch.float32))
        v_q, _ = torch.linalg.qr(torch.randn((two_d, r_diff), dtype=torch.float32))
        e_v = torch.randn((512, two_d), dtype=torch.float32)
        e_v = e_v / e_v.norm(dim=-1, keepdim=True)
        x_d = torch.randn((64, two_d), dtype=torch.float32)
        x_d = x_d / x_d.norm(dim=-1, keepdim=True)
        scale = (float(two_d) / float(r_diff)) ** 0.5
        c_diff = scale * ((x_d @ v_q) @ (e_v @ u_q).t())
        c_sharp = x_d @ e_v.t()
        self.assertAlmostEqual(float(c_diff.std().item()), float(c_sharp.std().item()), delta=0.02)
        # Inner L2 normalization would inflate std to ~1/sqrt(r_diff) = 0.177 vs 0.0625
        c_bad = (torch.nn.functional.normalize(x_d @ v_q, dim=-1)) @ (torch.nn.functional.normalize(e_v @ u_q, dim=-1)).t()
        self.assertGreater(float(c_bad.std().item()), 2.0 * float(c_sharp.std().item()))

        # Purity-routed lambda_diff in [0.05, 0.35] and smooth vac_proj >= 0.05
        purities = torch.linspace(0.5, 1.0, 32)
        gate = rational_sigmoid_01(4.0 * ((1.0 - purities) - 0.25))
        lam_diff = TAIL_LAMBDA_DIFF_MIN + (TAIL_LAMBDA_DIFF_MAX - TAIL_LAMBDA_DIFF_MIN) * gate
        self.assertGreaterEqual(float(lam_diff.min().item()), TAIL_LAMBDA_DIFF_MIN)
        self.assertLessEqual(float(lam_diff.max().item()), TAIL_LAMBDA_DIFF_MAX)
        vac_raw = torch.tensor([-50.0, 0.0, 5.0])
        vac_proj = TAIL_VAC_PROJ_MIN + vac_raw.square() * 0.0 + TAIL_VAC_PROJ_MIN * rational_sigmoid_01(vac_raw)
        self.assertGreaterEqual(float(vac_proj.min().item()), TAIL_VAC_PROJ_MIN)

    def test_tier1_arm_a_module_contract_and_rule9(self) -> None:
        loaded = _require_tail_modules(("qdlblocks.layers.option26_diffuse_homodyne",))
        dh_mod = loaded["qdlblocks.layers.option26_diffuse_homodyne"]
        dh_path = REPO_ROOT / "src" / "qdlblocks" / "layers" / "option26_diffuse_homodyne.py"
        _, ag_v = lint_autograd_source(dh_path.read_text(encoding="utf-8"), file_path=str(dh_path))
        self.assertEqual(ag_v, [], msg=f"Rule-9 autograd violation: {ag_v}")

        torch.manual_seed(2603)
        w_ref = torch.randn((512, 256), dtype=torch.float32)
        w_ref = w_ref / w_ref.norm(dim=-1, keepdim=True)
        ro_cfg = dh_mod.Option26DiffuseHomodynePlusConfig(
            d_model=128, num_heads=4, rank=2, valid_vocab_size=500, padded_vocab_size=512, r_diff=16, slice_tokens=16
        )
        ro = dh_mod.Option26DiffuseHomodynePlusReadout(ro_cfg, w_vocab_ref=w_ref)
        x_b = torch.randn((2, 8, 2, 256), dtype=torch.float32)
        x_b = (x_b / x_b.norm(dim=(-2, -1), keepdim=True)).requires_grad_(True)
        tgt = torch.randint(0, 500, (2, 8), dtype=torch.long)
        loss = ro(x_b, tgt)
        self.assertLessEqual(float(loss.item()), 11.00)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(x_b.grad).all().item()))
        nll_sum, _, tot = ro.evaluate_chunked_nll_and_top1(x_b.detach(), tgt, chunk_size=8)
        nll_vec, _ = ro.compute_exact_nll_and_rank(x_b.detach(), tgt.reshape(-1), chunk_size=8)
        self.assertLessEqual(abs((nll_sum / max(1, tot)) - float(nll_vec.mean().item())), TAIL_TEST_CE_TOL)
        telem = ro.get_diffuse_telemetry()
        self.assertGreaterEqual(float(telem["lambda_diff_min"]), TAIL_LAMBDA_DIFF_MIN - 1e-6)
        self.assertLessEqual(float(telem["lambda_diff_max"]), TAIL_LAMBDA_DIFF_MAX + 1e-6)
        self.assertGreaterEqual(float(telem["vac_proj_min"]), TAIL_VAC_PROJ_MIN - 1e-6)
        self.assertLessEqual(float(telem["u_diff_orth_err"]), TAIL_STIEFEL_TOL)
        self.assertLessEqual(float(telem["v_diff_orth_err"]), TAIL_STIEFEL_TOL)

    def test_tier1_arm_b_tngram_cp_and_context_gate_init(self) -> None:
        gate_init = float(rational_sigmoid_01(torch.tensor(-4.0 / 3.0)).item())
        self.assertAlmostEqual(gate_init, 0.10, places=5)

        loaded = _require_tail_modules(("qdlblocks.layers.option26_tngram",))
        ng_mod = loaded["qdlblocks.layers.option26_tngram"]
        ng = ng_mod.Option26CollisionFreeTNGramMemory(vocab_size=256, d_model=128, rank_ng=32, inject_layers=(0, 1, 2))
        idx = torch.randint(0, 256, (2, 16), dtype=torch.long)
        doc_ids = torch.zeros((2, 16), dtype=torch.int32)
        feat = ng.compute_ngram_features(idx, doc_ids)
        self.assertEqual(tuple(feat.shape), (2, 16, 64))
        ket = torch.randn((2, 16, 256), dtype=torch.float32)
        ket = ket / ket.norm(dim=-1, keepdim=True)
        k_in0, stats0 = ng.inject_into_ket(0, ket, feat, collect_telemetry=True)
        k_in3, stats3 = ng.inject_into_ket(3, ket, feat, collect_telemetry=True)
        self.assertGreater(float((k_in0 - ket).abs().max().item()), 1e-6)
        self.assertLessEqual(float((k_in3 - ket).abs().max().item()), 1e-6)
        self.assertIsNotNone(stats0)
        self.assertIsNone(stats3)
        telem = ng.get_gate_telemetry()
        self.assertIn("layer_0", telem)
        self.assertAlmostEqual(float(telem["layer_0"]["gate_mean"]), 0.10, delta=0.05)

    def test_tier1_five_bucket_calibration_exact_decomposition(self) -> None:
        torch.manual_seed(2604)
        ranks = torch.tensor([1, 1, 2, 4, 5, 6, 25, 50, 51, 400, 1000, 1001, 5000], dtype=torch.int64)
        nlls = torch.linspace(0.5, 12.0, ranks.numel(), dtype=torch.float32)
        cal = five_bucket_calibration_oracle(nlls, ranks)
        self.assertEqual(validate_five_bucket_calibration_dict(cal, "oracle_5bucket"), [])
        for b in CALIB_BUCKET_NAMES:
            self.assertIn(b, cal["buckets"])

    def test_tier2_effrank_one_collapse_safety_and_finite_grads(self) -> None:
        torch.manual_seed(2605)
        b_sz, seq_t, d_m, n_h = 2, 8, 64, 4
        ket = torch.randn((b_sz, seq_t, 2 * d_m), dtype=torch.float32)
        ket = ket / ket.norm(dim=-1, keepdim=True)
        # Strictly collinear r=2 bundle -> EffRank == 1.0, purity == 1.0
        psi_col = torch.stack((0.8 * ket, 0.6 * ket), dim=2).detach().requires_grad_(True)
        h_re = torch.tensor([[0.95, 0.25]] * n_h, dtype=torch.float32)
        h_im = torch.zeros((n_h, 2), dtype=torch.float32)
        psi_s, psi_d = arm_a_orthogonal_diffuse_oracle(psi_col, h_re, h_im)
        loss = psi_s.square().sum() + psi_d.square().sum()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(psi_s).all().item()))
        self.assertTrue(bool(torch.isfinite(psi_d).all().item()))
        self.assertTrue(bool(torch.isfinite(psi_col.grad).all().item()))

    def test_tier2_bos_mid_sequence_zero_leakage_and_short_seqs(self) -> None:
        torch.manual_seed(2606)
        v_sz, r_ng = 128, 16
        e0 = torch.randn((v_sz, r_ng))
        e1 = torch.randn((v_sz, r_ng))
        e2 = torch.randn((v_sz, r_ng))
        a1 = torch.randn((r_ng,))
        a2 = torch.randn((r_ng,))

        for seq_t in (1, 2, 16):
            idx = torch.randint(0, v_sz, (2, seq_t), dtype=torch.long)
            doc_ids = torch.zeros((2, seq_t), dtype=torch.int32)
            if seq_t > 8:
                doc_ids[:, 8:] = 1
            f2_a, f3_a = arm_b_tngram_oracle(idx, doc_ids, e0, e1, e2, a1, a2)
            self.assertEqual(tuple(f2_a.shape), (2, seq_t, r_ng))
            if seq_t > 8:
                idx_alt = idx.clone()
                idx_alt[:, :8] = torch.randint(0, v_sz, (2, 8), dtype=torch.long)
                f2_b, f3_b = arm_b_tngram_oracle(idx_alt, doc_ids, e0, e1, e2, a1, a2)
                self.assertLessEqual(float((f2_a[:, 8:] - f2_b[:, 8:]).abs().max().item()), TAIL_TEST_BOS_TOL)
                self.assertLessEqual(float((f3_a[:, 8:] - f3_b[:, 8:]).abs().max().item()), TAIL_TEST_BOS_TOL)

    def test_tier2_extreme_grad_spike_3group_clip_and_stiefel_retraction(self) -> None:
        loaded = _require_tail_modules(("qdlblocks.models.option26_tail_optimizer",))
        opt_mod = loaded["qdlblocks.models.option26_tail_optimizer"]

        class _ToyTailNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = torch.nn.Linear(16, 16, bias=False)
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False)])
                self.ngram = torch.nn.Linear(16, 16, bias=False)
                self.readout = torch.nn.Module()
                u0, _ = torch.linalg.qr(torch.randn((32, 8), dtype=torch.float32))
                self.readout.u_diff = torch.nn.Parameter(u0)

        net_clean = _ToyTailNet()
        net_spike = _ToyTailNet()
        net_spike.load_state_dict(net_clean.state_dict())
        cfg = opt_mod.Option26TailOptimizerConfig(separate_group_clip=True, adam_ngram_lr=9.0e-4, adam_ngram_wd=0.0)
        opt_clean = opt_mod.Option26TailRiemannianOptimizer(net_clean, cfg)
        opt_spike = opt_mod.Option26TailRiemannianOptimizer(net_spike, cfg)

        for p_c, p_s in zip(net_clean.parameters(), net_spike.parameters()):
            g = torch.randn_like(p_c) * 0.02
            p_c.grad = g.clone()
            p_s.grad = g.clone()
        net_spike.ngram.weight.grad.mul_(1.0e4)
        net_spike.embed.weight.grad.mul_(1.0e4)

        opt_clean.step(lr_mult=1.0)
        opt_spike.step(lr_mult=1.0)
        bb_diff = float((net_clean.blocks[0].weight - net_spike.blocks[0].weight).abs().max().item())
        self.assertLessEqual(bb_diff, 1.0e-6, msg="Extreme Ngram/Embed spike throttled Backbone!")
        self.assertTrue(bool(opt_spike.last_grad_telemetry["grad_norm_ratio_alert"]))

        for _ in range(4):
            for p_s in net_spike.parameters():
                p_s.grad = torch.randn_like(p_s) * 0.1
            opt_spike.step(lr_mult=1.0)
        u_m = net_spike.readout.u_diff.detach().float()
        orth_err = float((u_m.t() @ u_m - torch.eye(8)).abs().max().item())
        self.assertLessEqual(orth_err, TAIL_STIEFEL_TOL)

    def test_tier3_combined_k64_arm_a_arm_b_strict_dispatch_and_calibration(self) -> None:
        loaded = _require_tail_modules(
            (
                "qdlblocks.models.option26_tail_optimizer",
                "qdlblocks.layers.option26_diffuse_homodyne",
                "qdlblocks.layers.option26_tngram",
                "qdlblocks.models.option26_highway_gpt",
                "qdlblocks.benchmarks.option26_calibration",
            )
        )
        m_mod = loaded["qdlblocks.models.option26_highway_gpt"]
        opt_mod = loaded["qdlblocks.models.option26_tail_optimizer"]
        cal_mod = loaded["qdlblocks.benchmarks.option26_calibration"]

        cfg = m_mod.Option26HighwayConfig(
            vocab_size=256,
            valid_vocab_size=250,
            bos_token_id=249,
            num_layers=2,
            d_model=128,
            num_heads=4,
            rank=2,
            frame_k=64,
            readout_type="diffuse_homodyne_plus",
            r_diff=16,
            readout_slice_tokens=8,
            use_tngram=True,
            ngram_rank=16,
            ngram_layers=(0, 1),
            mode="pure_quantum",
            attn_ramp_power=3,
        )
        model = m_mod.Option26HighwayGPT(cfg)
        opt = opt_mod.Option26TailRiemannianOptimizer(model, opt_mod.Option26TailOptimizerConfig())
        ema = opt_mod.Option26TailManifoldEma(horizon_tokens=1024, update_every_tokens=16)
        idx = torch.randint(0, 250, (2, 8), dtype=torch.long)
        idx[:, 0] = 249
        tgt = torch.randint(0, 250, (2, 8), dtype=torch.long)

        with StrictQuantumDispatchMode() as mode:
            loss, _ = model.forward_loss(idx, tgt)
            loss.backward()
        self.assertEqual(mode.complex_alloc_ops, [])
        self.assertEqual(mode.forbidden_hits(), {})
        bal = cal_mod.compute_grad_norm_balance(model)
        self.assertIn("grad_norm_ngram", bal)
        opt.step(lr_mult=1.0)
        ema.maybe_update(model, 16)
        sd_ema = ema.export_state_dict()
        self.assertTrue(bool(sd_ema))
        cal = cal_mod.evaluate_option26_calibration_rep64k(model, eval_pack=(idx, tgt), batch_size=2)
        self.assertEqual(validate_five_bucket_calibration_dict(cal, "tier3_combined_calib"), [])
        # Verify 2-arg backward compatibility on Option26AsymmetricBlock
        x_blk = torch.randn((1, 8, 2, 256), dtype=torch.bfloat16)
        x_blk = (x_blk / x_blk.float().norm(dim=(-2, -1), keepdim=True)).to(torch.bfloat16)
        out_blk = model.blocks[0](x_blk, torch.zeros((1, 8), dtype=torch.int32))
        self.assertEqual(tuple(out_blk.shape), (1, 8, 2, 256))
        ema.close()

    def test_tier4_static_compliance_git_diff_and_synthetic_artifacts(self) -> None:
        rep = run_verify(files=[], results=[], stage1_results=[], require_artifacts=False, run_gpu=False, root=REPO_ROOT)
        self.assertTrue(rep["overall_pass"], msg=json.dumps(rep, indent=2))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            s1_p = tmp_p / "stage1.json"
            s1_ok = {
                "gpu_name": "NVIDIA GeForce RTX 3090",
                "gpu_power_limit_w": 250.0,
                "total_graph_breaks": 0,
                "iso_err": 2.1e-4,
                "nan_grad_steps": 0,
                "steady_tok_per_s": 28500.0,
                "step0_official_10m_ce": 10.95,
            }
            s1_p.write_text(json.dumps(s1_ok), encoding="utf-8")
            self.assertTrue(validate_tail_stage1_results(s1_p, root=REPO_ROOT).passed)

            s1_bad = dict(s1_ok, gpu_power_limit_w=420.0)
            s1_p.write_text(json.dumps(s1_bad), encoding="utf-8")
            self.assertFalse(validate_tail_stage1_results(s1_p, root=REPO_ROOT).passed)

            cal = five_bucket_calibration_oracle(
                torch.tensor([0.8, 2.5, 4.7, 7.6, 11.4]),
                torch.tensor([1, 3, 20, 200, 2500]),
            )
            res_p = _write_temp_tail_run(tmp_p, "op26_tail_synth", _synthetic_tail_summary(cal), [{"step": 3052, "val_ce": 4.35}])
            self.assertTrue(validate_tail_run_results(res_p, root=REPO_ROOT).passed)

            raw = json.loads(res_p.read_text(encoding="utf-8"))
            raw["steps"] = 3052
            res_p.write_text(json.dumps(raw), encoding="utf-8")
            self.assertFalse(validate_tail_run_results(res_p, root=REPO_ROOT).passed)

        if os.environ.get("OPTION26_TAIL_E2E_RUN_GPU") == "1":
            gpu_out = run_gpu_tail_e2e_suite(require_modules=True)
            self.assertTrue(gpu_out.passed, msg=str(gpu_out.violations))


if __name__ == "__main__":
    unittest.main()
