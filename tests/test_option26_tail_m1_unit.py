"""CPU Unit Tests for Option 2.6 Tail M1: Optimizer, Stiefel Retraction, EMA, & Calibration.

Runnable directly with:
`CUDA_VISIBLE_DEVICES="" /home/nixos/scratch/.venv/bin/python -m unittest -v tests/test_option26_tail_m1_unit.py`
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.option26_calibration import (  # noqa: E402
    _FiveBucketAccumulator,
    _batch_nll_and_rank_flat,
    compute_grad_norm_balance,
    evaluate_option26_calibration_rep64k,
)
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    Option26HighwayConfig,
    Option26HighwayGPT,
    partition_option26_parameters,
)
from qdlblocks.models.option26_tail_optimizer import (  # noqa: E402
    Option26TailManifoldEma,
    Option26TailOptimizerConfig,
    Option26TailRiemannianOptimizer,
    build_option26_tail_optimizer,
    partition_option26_tail_parameters,
)


def _ortho_real_init(rows: int, cols: int, seed: int) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn(rows, cols, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q


def _ortho_complex_init(dim: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(dim, dim, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(x, mode="reduced")
    return q, torch.zeros_like(q)


class _SyntheticTailModel(nn.Module):
    """Minimal self-contained model exercising all Option 2.6 + Arm A + Arm B param groups."""

    def __init__(self, d_stiefel: int = 32, r_diff: int = 8) -> None:
        super().__init__()
        self.embed = nn.Module()
        self.embed.psi_re = nn.Parameter(torch.randn(16, 8))
        self.embed.frame_re = nn.Parameter(torch.randn(4, 8))

        blk0 = nn.Module()
        blk0.w_q_re = nn.Parameter(torch.randn(8, 8))
        blk0.w_q_im = nn.Parameter(torch.randn(8, 8))
        u_re, u_im = _ortho_complex_init(2, seed=11)
        blk0.h_res_unitary_re = nn.Parameter(u_re)
        blk0.h_res_unitary_im = nn.Parameter(u_im)
        blk0.mlp = nn.Module()
        blk0.mlp.w_up = nn.Parameter(torch.randn(8, 16))
        blk0.tau_raw = nn.Parameter(torch.tensor([-0.05]))
        blk0.body_bias = nn.Parameter(torch.randn(8))
        blk0.ngram_proj = nn.Parameter(torch.randn(8, 8))
        self.blocks = nn.ModuleList([blk0])

        self.readout = nn.Module()
        self.readout.w_vocab = nn.Parameter(torch.randn(16, 8))
        self.readout.w_proj = nn.Parameter(torch.randn(8, 8))
        self.readout.povm_theta = nn.Parameter(torch.randn(8))
        self.readout.u_diff = nn.Parameter(_ortho_real_init(d_stiefel, r_diff, seed=101))
        self.readout.v_diff = nn.Parameter(_ortho_real_init(d_stiefel, r_diff, seed=202))

        self.ngram = nn.Module()
        self.ngram.e0 = nn.Parameter(torch.randn(16, 8))
        self.ngram.a1 = nn.Parameter(torch.zeros(8))


class _RealStiefelPairModel(nn.Module):
    """Isolated `(1024, 32)` Stiefel pair model for 50-step QR / NS-3 retraction verification."""

    def __init__(self, rows: int = 1024, cols: int = 32) -> None:
        super().__init__()
        self.readout = nn.Module()
        self.readout.u_diff = nn.Parameter(_ortho_real_init(rows, cols, seed=303))
        self.readout.v_diff = nn.Parameter(_ortho_real_init(rows, cols, seed=404))


class _DuckTypedReadout(nn.Module):
    """Duck-typed readout implementing `compute_exact_nll_and_rank` across all 5 rank buckets."""

    def __init__(self, valid_vocab_size: int = 2000) -> None:
        super().__init__()
        self.valid_vocab_size = int(valid_vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))
        self.last_targets_shape: tuple[int, ...] | None = None
        self.last_chunk_size: int | None = None

    def compute_exact_nll_and_rank(
        self,
        x_beam: Tensor,
        targets_flat: Tensor,
        chunk_size: int = 2048,
    ) -> tuple[Tensor, Tensor]:
        self.last_targets_shape = tuple(targets_flat.shape)
        self.last_chunk_size = int(chunk_size)
        n_tok = int(targets_flat.numel())
        ranks = torch.empty((n_tok,), device=x_beam.device, dtype=torch.int64)
        nlls = torch.empty((n_tok,), device=x_beam.device, dtype=torch.float32)
        sample_ranks = (1, 3, 25, 400, 1500)
        sample_nlls = (0.4, 1.8, 4.2, 7.5, 11.2)
        for i in range(n_tok):
            idx = i % len(sample_ranks)
            ranks[i] = sample_ranks[idx]
            nlls[i] = sample_nlls[idx]
        return nlls, ranks


class _DuckTypedReadoutWithEmbed(nn.Module):
    """Duck-typed readout whose `compute_exact_nll_and_rank` explicitly accepts `embed`."""

    def __init__(self, valid_vocab_size: int = 2000) -> None:
        super().__init__()
        self.valid_vocab_size = int(valid_vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))
        self.last_chunk_size: int | None = None
        self.last_embed: object = None

    def compute_exact_nll_and_rank(
        self,
        x_beam: Tensor,
        targets_flat: Tensor,
        chunk_size: int = 2048,
        embed: object = None,
    ) -> tuple[Tensor, Tensor]:
        self.last_chunk_size = int(chunk_size)
        self.last_embed = embed
        n_tok = int(targets_flat.numel())
        return (
            torch.full((n_tok,), 1.5, device=x_beam.device, dtype=torch.float32),
            torch.ones((n_tok,), device=x_beam.device, dtype=torch.int64),
        )


class _DuckTypedCalibrationModel(nn.Module):
    """Minimal model for testing `evaluate_option26_calibration_rep64k` duck-typed dispatch."""

    def __init__(self, valid_vocab_size: int = 2000) -> None:
        super().__init__()
        self.embed = nn.Module()
        self.readout = _DuckTypedReadout(valid_vocab_size=valid_vocab_size)
        self.cache_prepared = False

    def prepare_eval_cache(self) -> None:
        self.cache_prepared = True

    def forward_backbone(self, xb: Tensor) -> Tensor:
        bsz, seq_t = xb.shape
        return torch.ones((bsz, seq_t, 2, 16), device=xb.device, dtype=torch.float32)


def _assign_grads_with_norms(
    model: _SyntheticTailModel,
    bb_norm: float,
    er_norm: float,
    ng_norm: float,
) -> None:
    """Assign deterministic gradients with exact target L2 norms per parameter group."""
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {"backbone": [], "embed_readout": [], "ngram": []}
    for name, p in model.named_parameters():
        if "ngram" in name.lower():
            groups["ngram"].append((name, p))
        elif name.startswith(("embed.", "readout.")):
            groups["embed_readout"].append((name, p))
        else:
            groups["backbone"].append((name, p))

    targets = {"backbone": bb_norm, "embed_readout": er_norm, "ngram": ng_norm}
    for gname, items in groups.items():
        raw_sq = 0.0
        for idx, (_, p) in enumerate(items):
            g = torch.full_like(p.data, 0.1 * float(idx + 1))
            p.grad = g
            raw_sq += float(g.float().square().sum().item())
        scale = targets[gname] / math.sqrt(max(raw_sq, 1.0e-12))
        for _, p in items:
            assert p.grad is not None
            p.grad.mul_(scale)


class TestOption26TailM1(unittest.TestCase):
    """CPU unit tests for M1 optimizer, Stiefel retraction, EMA, and 5-bucket calibration."""

    def test_partition_routing_covers_all_params_and_preserves_option26(self) -> None:
        torch.manual_seed(7)
        base_cfg = Option26HighwayConfig(
            vocab_size=256,
            valid_vocab_size=250,
            bos_token_id=249,
            num_layers=2,
            d_model=64,
            num_heads=2,
            rank=2,
            frame_k=16,
            chunk_size=32,
            max_seq_len=64,
            readout_type="bach_hermitian",
            bach_packet_dim=8,
            bach_proj_dim=64,
        )
        base_model = Option26HighwayGPT(base_cfg)
        orig_parts = partition_option26_parameters(base_model)
        tail_parts = partition_option26_tail_parameters(base_model)
        for key, orig_list in orig_parts.items():
            self.assertEqual([id(p) for p in tail_parts[key]], [id(p) for p in orig_list])
        self.assertEqual(tail_parts["muon_real_unitary"], [])
        self.assertEqual(tail_parts["adam_ngram"], [])

        syn = _SyntheticTailModel()
        parts = partition_option26_tail_parameters(syn)
        all_req = [p for p in syn.parameters() if p.requires_grad]
        assigned = [p for plist in parts.values() for p in plist]
        self.assertEqual(len(assigned), len(all_req))
        self.assertEqual({id(p) for p in assigned}, {id(p) for p in all_req})

        self.assertEqual(
            {id(p) for p in parts["adam_ngram"]},
            {id(syn.ngram.e0), id(syn.ngram.a1), id(syn.blocks[0].ngram_proj)},
        )
        self.assertEqual(
            {id(p) for p in parts["muon_real_unitary"]},
            {id(syn.readout.u_diff), id(syn.readout.v_diff)},
        )
        self.assertEqual({id(p) for p in parts["adam_embed"]}, {id(syn.embed.psi_re), id(syn.embed.frame_re), id(syn.readout.w_vocab)})
        self.assertEqual({id(p) for p in parts["muon_real_matrices"]}, {id(syn.readout.w_proj), id(syn.blocks[0].mlp.w_up)})
        self.assertEqual({id(p) for p in parts["adam_readout"]}, {id(syn.readout.povm_theta)})
        self.assertEqual({id(p) for p in parts["adam_tau"]}, {id(syn.blocks[0].tau_raw)})
        self.assertEqual({id(p) for p in parts["adam_body"]}, {id(syn.blocks[0].body_bias)})

    def test_adam_ngram_zero_wd_and_3x_lr(self) -> None:
        torch.manual_seed(13)
        syn = _SyntheticTailModel()
        with torch.no_grad():
            syn.ngram.e0.fill_(10.0)
            syn.blocks[0].body_bias.fill_(10.0)
        cfg = Option26TailOptimizerConfig(
            adam_body_lr=3.0e-4,
            adam_ngram_lr=9.0e-4,
            adam_ngram_wd=0.0,
            separate_group_clip=False,
            grad_clip_norm=0.0,
        )
        opt = build_option26_tail_optimizer(syn, cfg)
        self.assertAlmostEqual(cfg.adam_ngram_lr, 3.0 * cfg.adam_body_lr, places=12)
        self.assertEqual(cfg.adam_ngram_wd, 0.0)

        syn.ngram.e0.grad = torch.ones_like(syn.ngram.e0)
        syn.blocks[0].body_bias.grad = torch.ones_like(syn.blocks[0].body_bias)
        opt.step()
        # With constant unit grad at step 1, AdamW(wd=0) moves exactly -lr regardless of weight=10.0
        ng_delta = (10.0 - syn.ngram.e0).mean().item()
        bb_delta = (10.0 - syn.blocks[0].body_bias).mean().item()
        self.assertAlmostEqual(ng_delta, 9.0e-4, places=6)
        self.assertAlmostEqual(bb_delta, 3.0e-4, places=6)
        self.assertAlmostEqual(ng_delta / bb_delta, 3.0, places=2)

    def test_three_group_independent_clipping_leaves_backbone_unthrottled(self) -> None:
        torch.manual_seed(42)
        model_a = _SyntheticTailModel()
        model_b = _SyntheticTailModel()
        model_b.load_state_dict(model_a.state_dict())

        cfg = Option26TailOptimizerConfig(
            separate_group_clip=True,
            grad_clip_norm_backbone=1.0,
            grad_clip_norm_embed_readout=1.0,
            grad_clip_norm_ngram=1.0,
        )
        opt_a = Option26TailRiemannianOptimizer(model_a, cfg)
        opt_b = Option26TailRiemannianOptimizer(model_b, cfg)

        _assign_grads_with_norms(model_a, bb_norm=0.5, er_norm=0.5, ng_norm=0.5)
        _assign_grads_with_norms(model_b, bb_norm=0.5, er_norm=100.0, ng_norm=100.0)

        res_a = opt_a.step()
        res_b = opt_b.step()

        self.assertFalse(bool(res_a["grad_norm_ratio_alert"]))
        self.assertTrue(bool(res_b["grad_norm_ratio_alert"]))
        self.assertTrue(bool(opt_b.last_grad_telemetry["grad_norm_ratio_alert"]))
        self.assertAlmostEqual(float(opt_b.last_grad_telemetry["grad_norm_backbone"]), 0.5, places=4)
        self.assertAlmostEqual(float(opt_b.last_grad_telemetry["grad_norm_embed_readout"]), 100.0, places=3)
        self.assertAlmostEqual(float(opt_b.last_grad_telemetry["grad_norm_ngram"]), 100.0, places=3)
        self.assertGreater(float(opt_b.last_grad_telemetry["grad_norm_ratio_er_over_bb"]), 10.0)
        self.assertGreater(float(opt_b.last_grad_telemetry["grad_norm_ratio_ng_over_bb"]), 10.0)

        # Backbone gradients and updated parameters must be 100% identical despite 100.0 spikes
        bb_names = [
            n for n, _ in model_a.named_parameters()
            if "ngram" not in n.lower() and not n.startswith(("embed.", "readout."))
        ]
        pa = dict(model_a.named_parameters())
        pb = dict(model_b.named_parameters())
        for name in bb_names:
            self.assertTrue(torch.equal(pa[name].grad, pb[name].grad), msg=f"Backbone grad altered on {name}")
            self.assertTrue(torch.equal(pa[name].data, pb[name].data), msg=f"Backbone weight altered on {name}")

        # Verify embed_readout and ngram grads were clipped independently to norm == 1.0 in model_b
        er_norm_post = math.sqrt(
            sum(float(p.grad.square().sum().item()) for n, p in pb.items() if n.startswith(("embed.", "readout.")))
        )
        ng_norm_post = math.sqrt(
            sum(float(p.grad.square().sum().item()) for n, p in pb.items() if "ngram" in n.lower())
        )
        self.assertAlmostEqual(er_norm_post, 1.0, places=4)
        self.assertAlmostEqual(ng_norm_post, 1.0, places=4)

    def test_lr_scale_and_nonfinite_grad_skip(self) -> None:
        torch.manual_seed(99)
        syn = _SyntheticTailModel()
        opt = Option26TailRiemannianOptimizer(syn)
        before = syn.blocks[0].body_bias.detach().clone()
        opt.set_lr_scale(0.0)
        self.assertEqual(opt.lr_scale, 0.0)
        syn.blocks[0].body_bias.grad = torch.ones_like(before)
        res_zero = opt.step()
        self.assertFalse(bool(res_zero["skipped"]))
        self.assertTrue(torch.equal(syn.blocks[0].body_bias.data, before))

        opt.set_lr_scale(1.0)
        syn.blocks[0].body_bias.grad = torch.full_like(before, float("nan"))
        res_nan = opt.step()
        self.assertTrue(bool(res_nan["skipped"]))
        self.assertEqual(opt.skipped_steps, 1)
        self.assertTrue(torch.equal(syn.blocks[0].body_bias.data, before))

    def test_real_stiefel_50_steps_qr_and_ns3_and_ema_export(self) -> None:
        eye_32 = torch.eye(32, dtype=torch.float32)
        for retract_mode in ("qr", "ns3"):
            torch.manual_seed(2026)
            model = _RealStiefelPairModel(rows=1024, cols=32)
            cfg = Option26TailOptimizerConfig(muon_lr=0.02, real_stiefel_retract=retract_mode)
            opt = Option26TailRiemannianOptimizer(model, cfg)
            with patch("torch.linalg.eigh", side_effect=AssertionError("eigh must not be called")):
                for step_i in range(50):
                    opt.zero_grad()
                    model.readout.u_diff.grad = torch.randn(1024, 32)
                    model.readout.v_diff.grad = torch.randn(1024, 32)
                    opt.step()
                    if step_i in (0, 24, 49):
                        u = model.readout.u_diff.data
                        v = model.readout.v_diff.data
                        err_u = float((u.t() @ u - eye_32).norm().item())
                        err_v = float((v.t() @ v - eye_32).norm().item())
                        self.assertLessEqual(err_u, 1.0e-5, msg=f"{retract_mode} step {step_i} u_diff err={err_u}")
                        self.assertLessEqual(err_v, 1.0e-5, msg=f"{retract_mode} step {step_i} v_diff err={err_v}")

        # Verify Option26TailManifoldEma SVD polar retraction on blended .u_diff / .v_diff
        ema = Option26TailManifoldEma(horizon_tokens=1024, update_every_tokens=1)
        m1 = _RealStiefelPairModel(rows=1024, cols=32)
        ema.maybe_update(m1, step_tokens=256, force=True)
        m2 = _RealStiefelPairModel(rows=1024, cols=32)
        with torch.no_grad():
            m2.readout.u_diff.copy_(_ortho_real_init(1024, 32, seed=909))
            m2.readout.v_diff.copy_(_ortho_real_init(1024, 32, seed=910))
        ema.maybe_update(m2, step_tokens=256, force=True)
        sd = ema.export_state_dict()
        ema.close()
        err_ema_u = float((sd["readout.u_diff"].t() @ sd["readout.u_diff"] - eye_32).norm().item())
        err_ema_v = float((sd["readout.v_diff"].t() @ sd["readout.v_diff"] - eye_32).norm().item())
        self.assertLessEqual(err_ema_u, 1.0e-5)
        self.assertLessEqual(err_ema_v, 1.0e-5)

    def test_compute_grad_norm_balance_three_groups_and_alert(self) -> None:
        syn = _SyntheticTailModel()
        _assign_grads_with_norms(syn, bb_norm=1.0, er_norm=3.0, ng_norm=4.0)
        bal_ok = compute_grad_norm_balance(syn)
        self.assertAlmostEqual(float(bal_ok["grad_norm_backbone"]), 1.0, places=4)
        self.assertAlmostEqual(float(bal_ok["grad_norm_embed_readout"]), 3.0, places=4)
        self.assertAlmostEqual(float(bal_ok["grad_norm_ngram"]), 4.0, places=4)
        self.assertAlmostEqual(float(bal_ok["grad_norm_ratio_er_over_bb"]), 3.0, places=4)
        self.assertAlmostEqual(float(bal_ok["grad_norm_ratio_ng_over_bb"]), 4.0, places=4)
        self.assertFalse(bool(bal_ok["grad_norm_ratio_alert"]))

        _assign_grads_with_norms(syn, bb_norm=0.5, er_norm=1.0, ng_norm=6.0)
        bal_alert = compute_grad_norm_balance(syn)
        self.assertAlmostEqual(float(bal_alert["grad_norm_ratio_ng_over_bb"]), 12.0, places=3)
        self.assertTrue(bool(bal_alert["grad_norm_ratio_alert"]))

    def test_calibration_duck_typed_dispatch_and_ce_sum_identity(self) -> None:
        model = _DuckTypedCalibrationModel(valid_vocab_size=2000)
        xb = torch.randint(0, 1999, (4, 15), dtype=torch.long)
        yb = torch.randint(0, 1999, (4, 15), dtype=torch.long)
        yb[0, :5] = -100  # Verify ignore_index tokens are masked cleanly
        res = evaluate_option26_calibration_rep64k(model, eval_pack=(xb, yb), batch_size=2, chunk_size=32)

        self.assertTrue(model.cache_prepared)
        self.assertEqual(model.readout.last_targets_shape, (30,))
        self.assertEqual(model.readout.last_chunk_size, 32)
        self.assertEqual(res["eval_tokens"], 55)

        ce_sum = sum(float(b["ce_contrib"]) for b in res["buckets"].values())
        freq_sum = sum(float(b["freq"]) for b in res["buckets"].values())
        self.assertAlmostEqual(ce_sum, float(res["val_ce"]), places=5)
        self.assertAlmostEqual(freq_sum, 1.0, places=5)
        self.assertAlmostEqual(
            float(res["top5_minus_top1_pct"]),
            float(res["top5_recall_pct"]) - float(res["top1_acc_pct"]),
            places=4,
        )

    def test_five_bucket_ce_sum_precision_100_random_and_boundary_ranks(self) -> None:
        # 100 random rank distributions checking exact ce_contrib sum parity <= 1e-6
        for seed in range(100):
            gen = torch.Generator().manual_seed(seed + 1000)
            n_tok = int(torch.randint(17, 257, (1,), generator=gen).item())
            ranks = torch.randint(1, 2001, (n_tok,), generator=gen, dtype=torch.int64)
            nlls = torch.rand((n_tok,), generator=gen, dtype=torch.float32) * 14.0 + 0.05
            valid = torch.ones((n_tok,), dtype=torch.bool)
            acc = _FiveBucketAccumulator()
            acc.update(nlls, ranks, valid)
            res = acc.summarize(eval_wall_s=0.01)
            ce_sum = sum(float(b["ce_contrib"]) for b in res["buckets"].values())
            self.assertLessEqual(
                abs(ce_sum - float(res["val_ce"])),
                1.0e-6,
                msg=f"seed={seed}: sum(ce_contrib)={ce_sum} vs val_ce={res['val_ce']}",
            )
            self.assertLessEqual(
                abs(float(res["top5_minus_top1_pct"]) - (float(res["top5_recall_pct"]) - float(res["top1_acc_pct"]))),
                1.0e-6,
            )

        # Boundary ranks (1, 5, 6, 50, 51, 1000, 1001) + exact 1/3 top5_minus_top1 check
        acc_b = _FiveBucketAccumulator()
        b_ranks = torch.tensor([1, 5, 6, 50, 51, 1000, 1001], dtype=torch.int64)
        b_nlls = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=torch.float32)
        acc_b.update(b_nlls, b_ranks, torch.ones((7,), dtype=torch.bool))
        res_b = acc_b.summarize(eval_wall_s=0.01)
        self.assertEqual(res_b["buckets"]["rank_1"]["count"], 1.0)
        self.assertEqual(res_b["buckets"]["ranks_2_5"]["count"], 1.0)
        self.assertEqual(res_b["buckets"]["ranks_6_50"]["count"], 2.0)
        self.assertEqual(res_b["buckets"]["ranks_51_1000"]["count"], 2.0)
        self.assertEqual(res_b["buckets"]["ranks_gt_1000"]["count"], 1.0)
        self.assertLessEqual(abs(sum(float(b["ce_contrib"]) for b in res_b["buckets"].values()) - float(res_b["val_ce"])), 1.0e-6)

        acc_third = _FiveBucketAccumulator()
        acc_third.update(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            torch.tensor([1, 3, 1500], dtype=torch.int64),
            torch.ones((3,), dtype=torch.bool),
        )
        res_third = acc_third.summarize(eval_wall_s=0.01)
        self.assertLessEqual(abs(float(res_third["top5_minus_top1_pct"]) - (100.0 / 3.0)), 1.0e-6)

    def test_bf16_grad_norm_balance_parity_with_optimizer_on_cpu(self) -> None:
        torch.manual_seed(77)
        syn = _SyntheticTailModel()
        # Include a large (50304, 512) bf16 embed tensor and a frozen parameter with .grad set
        syn.embed.w_vocab_bf16 = nn.Parameter(torch.empty((50304, 512), dtype=torch.bfloat16))
        syn.blocks[0].frozen_extra = nn.Parameter(torch.zeros(64), requires_grad=False)
        for p in syn.parameters():
            if p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)

        opt = Option26TailRiemannianOptimizer(syn)
        for name, p in syn.named_parameters():
            p.grad = torch.randn(p.shape, dtype=p.dtype) * (0.2 if "w_vocab_bf16" not in name else 0.05)

        bal = compute_grad_norm_balance(syn)
        opt.step()
        tel = opt.last_grad_telemetry

        for key in (
            "grad_norm_backbone",
            "grad_norm_embed_readout",
            "grad_norm_ngram",
            "grad_norm_ratio_er_over_bb",
            "grad_norm_ratio_ng_over_bb",
        ):
            self.assertLessEqual(
                abs(float(bal[key]) - float(tel[key])),
                1.0e-6,
                msg=f"Parity mismatch on {key}: bal={bal[key]} vs tel={tel[key]}",
            )
        self.assertEqual(bool(bal["grad_norm_ratio_alert"]), bool(tel["grad_norm_ratio_alert"]))

        # NaN in ngram must trigger NaN-safe alert=True even when er/bb <= 10.0
        syn.ngram.e0.grad.fill_(float("nan"))
        bal_nan = compute_grad_norm_balance(syn)
        self.assertTrue(bool(bal_nan["grad_norm_ratio_alert"]))

    def test_frozen_re_partner_raises_descriptive_value_error(self) -> None:
        syn_free = _SyntheticTailModel()
        syn_free.blocks[0].w_q_re.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "Missing or mismatched _re partner for blocks\\.0\\.w_q_im"):
            partition_option26_tail_parameters(syn_free)

        syn_unit = _SyntheticTailModel()
        syn_unit.blocks[0].h_res_unitary_re.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "Missing or mismatched _re partner for blocks\\.0\\.h_res_unitary_im"):
            partition_option26_tail_parameters(syn_unit)

    def test_batch_nll_and_rank_flat_forwards_embed_only_when_accepted(self) -> None:
        x_beam = torch.ones((2, 5, 2, 16), dtype=torch.float32)
        targets = torch.randint(0, 1000, (2, 5), dtype=torch.long)
        sentinel_embed = object()

        ro_no_embed = _DuckTypedReadout(valid_vocab_size=2000)
        nll_a, rank_a, val_a = _batch_nll_and_rank_flat(
            ro_no_embed, x_beam, targets, embed=sentinel_embed, chunk_size=17
        )
        self.assertEqual(ro_no_embed.last_chunk_size, 17)
        self.assertEqual(tuple(nll_a.shape), (10,))
        self.assertEqual(tuple(rank_a.shape), (10,))
        self.assertEqual(tuple(val_a.shape), (10,))

        ro_with_embed = _DuckTypedReadoutWithEmbed(valid_vocab_size=2000)
        nll_b, rank_b, val_b = _batch_nll_and_rank_flat(
            ro_with_embed, x_beam, targets, embed=sentinel_embed, chunk_size=23
        )
        self.assertIs(ro_with_embed.last_embed, sentinel_embed)
        self.assertEqual(ro_with_embed.last_chunk_size, 23)
        self.assertEqual(tuple(nll_b.shape), (10,))
        self.assertEqual(tuple(rank_b.shape), (10,))
        self.assertEqual(tuple(val_b.shape), (10,))


if __name__ == "__main__":
    unittest.main()
