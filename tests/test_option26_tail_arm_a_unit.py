"""Unit, Parity, Invariant, Rule-9 & Gate-G4 Tests for Option 2.6 Arm A Diffuse Kraus Readout.

Runnable directly with:
`CUDA_VISIBLE_DEVICES=0 /home/nixos/scratch/.venv/bin/python -m unittest -v tests/test_option26_tail_arm_a_unit.py`
(and CPU-only subset with `CUDA_VISIBLE_DEVICES=""`).

Covers:
1. Triton vs pure-PyTorch parity (`max_err <= 1e-6`) for `_s2_diffuse_u8_ce_{fwd,bwd}_kernel`
   across standard, `m_run` overflow-rescaling (`up > 16`), negative-cutoff (`u < -12`),
   and `ignore_index = -100` regimes, plus exact `lambda=0` parity with `option26_s2_flat_triton`.
2. Finite-difference gradient verification for diffuse `S2` kernel and `Option26DiffuseHomodynePlusReadout`.
3. `|psi_diff>` complex Gram-Schmidt orthogonality (`|<psi_sharp | psi_diff>| < 1e-5`) and
   `EffRank == 1.0` collapse safety (`lambda_diff in [0.05, 0.35]`, zero NaN/Inf).
4. Non-normalized rank-32 Kraus projection std parity (`std(c_diff) ~ 1/sqrt(2*D)`) and
   Step-0 CE (`<= 11.00`) on `V = 50,257` with `Option25Layer0PurifiedEmbedding(frame_k=64)`.
5. Smooth `vac_proj` floor (`vac_sq >= 0.05` always, zero `clamp_min`).
6. `compute_exact_nll_and_rank` parity against `forward_loss` & `evaluate_chunked_nll_and_top1`.
7. `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`) and `0` Dynamo graph breaks.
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

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.kernels.option26_readout_triton import align_vocab_size  # noqa: E402
from qdlblocks.kernels.option26_s2_diffuse_triton import (  # noqa: E402
    OP26_S2D_IGNORE_INDEX,
    Op26S2DiffuseParams,
    fallback_s2_diffuse_u8_ce_bwd,
    fallback_s2_diffuse_u8_ce_fwd,
    triton_s2_diffuse_u8_ce_bwd,
    triton_s2_diffuse_u8_ce_fwd,
)
from qdlblocks.kernels.option26_s2_flat_triton import (  # noqa: E402
    Op26S2FlatParams,
    triton_s2_u8_ce_bwd,
    triton_s2_u8_ce_fwd,
)
from qdlblocks.layers.option25_purified_highway import (  # noqa: E402
    Option25Layer0PurifiedEmbedding,
    Option25PureQuantumNonlinearityStrategy,
    frobenius_normalize_beam_fp32,
)
from qdlblocks.layers.option26_diffuse_homodyne import (  # noqa: E402
    Option26DiffuseHomodynePlusConfig,
    Option26DiffuseHomodynePlusReadout,
    _FastS2DiffuseFlatCEFn,
    _S2DiffuseFlatCEMeta,
    _s2_diffuse_slice_eval_eager,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_ARM_A_PARITY_TOL: float = 1.0e-6
OP26_ARM_A_FD_TOL: float = 2.0e-4
OP26_ARM_A_ORTH_TOL: float = 1.0e-5
OP26_ARM_A_LAM_MIN: float = 0.05
OP26_ARM_A_LAM_MAX: float = 0.35
OP26_ARM_A_VAC_FLOOR: float = 0.05
OP26_ARM_A_STEP0_CE_MAX: float = 11.00


def _make_unit_beam(bsz: int, seq_t: int, rank: int, d_model: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((bsz, seq_t, rank, 2 * d_model), generator=gen, dtype=torch.float32)
    return frobenius_normalize_beam_fp32(raw)


def _make_unit_vocab(v_valid: int, d_model: int, seed: int = 1) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_pad = align_vocab_size(v_valid)
    raw = torch.randn((v_valid, 2 * d_model), generator=gen, dtype=torch.float32)
    unit = raw * torch.rsqrt(raw.square().sum(dim=-1, keepdim=True) + 1.0e-7)
    out = torch.zeros((v_pad, 2 * d_model), dtype=torch.float32)
    out[:v_valid] = unit
    return out


class TestOption26TailArmACPU(unittest.TestCase):
    """CPU unit tests for diffuse Kraus readout math, collapse safety, fallback, and Gate G4."""

    def test_fallback_finite_difference_gradients(self) -> None:
        torch.manual_seed(11)
        n_rows, v_valid = 4, 37
        v_pad = align_vocab_size(v_valid)
        sc_sharp = torch.randn((n_rows, v_pad), dtype=torch.float32) * 0.4
        sc_diff = torch.randn((n_rows, v_pad), dtype=torch.float32) * 0.4
        sc_sharp[:, v_valid:] = 0.0
        sc_diff[:, v_valid:] = 0.0
        povm_w = torch.rand((v_valid,), dtype=torch.float32) + 0.5
        s_row = torch.rand((n_rows,), dtype=torch.float32) * 4.0 + 2.0
        d_row = torch.randn((n_rows,), dtype=torch.float32) * 0.5
        lam_row = torch.linspace(0.06, 0.34, n_rows, dtype=torch.float32)
        gamma_c = torch.tensor(0.75, dtype=torch.float32)
        alpha_quad = torch.tensor(0.50, dtype=torch.float32)
        targets = torch.tensor([2, 15, OP26_S2D_IGNORE_INDEX, 31], dtype=torch.long)
        params = Op26S2DiffuseParams(valid_vocab=v_valid)

        nll, cnt, z_s, i_s, iu_s = fallback_s2_diffuse_u8_ce_fwd(
            sc_sharp, sc_diff, povm_w, (s_row, d_row, lam_row, gamma_c, alpha_quad), targets, params
        )
        self.assertEqual(int(cnt.item()), 3)
        grad_tok = torch.tensor(1.0 / float(cnt.item()), dtype=torch.float32)
        d_cs, d_cd, d_s, d_d, d_lam, d_gam, d_aq, d_pw = fallback_s2_diffuse_u8_ce_bwd(
            sc_sharp,
            sc_diff,
            povm_w,
            (s_row, d_row, lam_row, gamma_c, alpha_quad, targets),
            (z_s, i_s, iu_s, grad_tok),
            params,
        )
        self.assertTrue(torch.all(d_cs[:, v_valid:] == 0.0))
        self.assertTrue(torch.all(d_cd[:, v_valid:] == 0.0))

        eps = 5.0e-3

        def _eval_loss(
            cs: torch.Tensor,
            cd: torch.Tensor,
            sr: torch.Tensor,
            dr: torch.Tensor,
            lr: torch.Tensor,
            gm: torch.Tensor,
            aq: torch.Tensor,
            pw: torch.Tensor,
        ) -> float:
            n_val, _, _, _, _ = fallback_s2_diffuse_u8_ce_fwd(
                cs, cd, pw, (sr, dr, lr, gm, aq), targets, params
            )
            return float((n_val * grad_tok).item())

        for name, tensor, grad in (
            ("gamma", gamma_c, d_gam),
            ("alpha_quad", alpha_quad, d_aq),
            ("s_row[0]", s_row, d_s),
            ("d_row[1]", d_row, d_d),
            ("lam_row[0]", lam_row, d_lam),
            ("povm_w[2]", povm_w, d_pw),
            ("sc_sharp[0,5]", sc_sharp, d_cs),
            ("sc_diff[1,7]", sc_diff, d_cd),
        ):
            t_p = tensor.clone()
            t_m = tensor.clone()
            idx = () if tensor.ndim == 0 else ((0, 5) if name == "sc_sharp[0,5]" else ((1, 7) if name == "sc_diff[1,7]" else ((2,) if name == "povm_w[2]" else ((1,) if name == "d_row[1]" else (0,)))))
            t_p[idx] += eps
            t_m[idx] -= eps
            args_p = [sc_sharp, sc_diff, s_row, d_row, lam_row, gamma_c, alpha_quad, povm_w]
            args_m = [sc_sharp, sc_diff, s_row, d_row, lam_row, gamma_c, alpha_quad, povm_w]
            slot = {
                "sc_sharp[0,5]": 0,
                "sc_diff[1,7]": 1,
                "s_row[0]": 2,
                "d_row[1]": 3,
                "lam_row[0]": 4,
                "gamma": 5,
                "alpha_quad": 6,
                "povm_w[2]": 7,
            }[name]
            args_p[slot] = t_p
            args_m[slot] = t_m
            fd = (_eval_loss(*args_p) - _eval_loss(*args_m)) / (2.0 * eps)
            an = float(grad[idx].item()) if grad.ndim > 0 else float(grad.item())
            tol = OP26_ARM_A_FD_TOL * max(1.0, abs(an))
            self.assertLessEqual(abs(fd - an), tol, msg=f"FD mismatch on {name}: fd={fd} vs an={an}")

    def test_psi_diff_orthogonality_and_effrank1_collapse_safety(self) -> None:
        d_model, num_heads, rank, v_valid = 64, 4, 2, 192
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=16,
                slice_tokens=8,
            )
        )
        x_beam = _make_unit_beam(2, 6, rank, d_model, seed=7)
        z_sharp = ro.compressor(x_beam)
        psi_diff, lam_row, purity_t = ro._extract_diffuse_beam_and_lambda(x_beam, z_sharp)

        zs_r, zs_i = z_sharp[:, :d_model], z_sharp[:, d_model:]
        pd_r, pd_i = psi_diff[:, :d_model], psi_diff[:, d_model:]
        inner_re = (zs_r * pd_r + zs_i * pd_i).sum(dim=-1)
        inner_im = (zs_r * pd_i - zs_i * pd_r).sum(dim=-1)
        max_inner = float(torch.maximum(inner_re.abs().max(), inner_im.abs().max()).item())
        self.assertLess(max_inner, OP26_ARM_A_ORTH_TOL)
        self.assertTrue(torch.all(lam_row >= OP26_ARM_A_LAM_MIN))
        self.assertTrue(torch.all(lam_row <= OP26_ARM_A_LAM_MAX))
        self.assertTrue(torch.all((purity_t >= 0.49) & (purity_t <= 1.0001)))

        # Collapse test: EffRank == 1.0 (beam 1 proportional to beam 0 up to complex phase)
        psi0 = x_beam[:, :, 0:1, :].clone()
        x_collapse = torch.cat((psi0, 0.5 * psi0), dim=2)
        x_collapse = frobenius_normalize_beam_fp32(x_collapse)
        x_collapse.requires_grad_(True)
        w_vocab = _make_unit_vocab(v_valid, d_model, seed=8)
        targets = torch.randint(0, v_valid, (2, 6), dtype=torch.long)

        # Force extreme negative bias to verify rational_sigmoid_01 anti-collapse floor >= lambda_min
        with torch.no_grad():
            ro.lam_bias.fill_(-50.0)
        loss, aux = ro.forward_loss(x_collapse, targets, embed=w_vocab)
        loss.backward()
        telem = ro.get_diffuse_telemetry()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(x_collapse.grad)
        self.assertTrue(torch.isfinite(x_collapse.grad).all().item())
        self.assertGreaterEqual(telem["lambda_diff_min"], OP26_ARM_A_LAM_MIN)
        self.assertLessEqual(telem["lambda_diff_max"], OP26_ARM_A_LAM_MAX)
        self.assertGreaterEqual(float(aux["lambda_diff_mean"].item()), OP26_ARM_A_LAM_MIN)

    def test_vac_proj_floor_and_nonnormalized_std_and_step0_ce(self) -> None:
        d_model, num_heads, rank, v_valid = 512, 8, 2, 50_257
        strategy = Option25PureQuantumNonlinearityStrategy()
        embed = Option25Layer0PurifiedEmbedding(
            vocab_size=align_vocab_size(v_valid),
            strategy=strategy,
            d_model=d_model,
            rank=rank,
            frame_k=64,
        )
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=32,
                slice_tokens=16,
                quadrature_init=True,
            ),
            w_vocab_ref=embed,
        )
        torch.manual_seed(23)
        idx = torch.randint(0, v_valid, (2, 8), dtype=torch.long)
        targets = torch.randint(0, v_valid, (2, 8), dtype=torch.long)
        with torch.no_grad():
            x_beam = embed(idx)
            z_sharp = ro.compressor(x_beam)
            psi_diff, _, _ = ro._extract_diffuse_beam_and_lambda(x_beam, z_sharp)
            w_vocab = ro._resolve_w_vocab(embed, z_sharp.dtype)
            q_diff, p_vocab = ro._project_diffuse_features(psi_diff, w_vocab, z_sharp.dtype)
            c_diff = torch.mm(q_diff, p_vocab[:v_valid].t()).float()
            std_cdiff = float(c_diff.std().item())
            expected_std = 1.0 / math.sqrt(float(2 * d_model))
            self.assertGreater(std_cdiff, 0.70 * expected_std)
            self.assertLess(std_cdiff, 1.35 * expected_std)
            # Confirm vectors in R^{r_diff} are NOT unit L2-normalized.
            p_norms = p_vocab[:v_valid].float().norm(dim=-1)
            self.assertLess(float(p_norms.mean().item()), 0.5)

            # Perturb vac_proj randomly and confirm vac_sq >= 0.05 floor always holds.
            ro.vac_proj.weight.normal_(std=0.25)
            _, _, _, _, _, _, vac_sq = ro._compute_ctrl_and_scalars(z_sharp)
            self.assertGreaterEqual(float(vac_sq.amin().item()), OP26_ARM_A_VAC_FLOOR)

        # Reset vac_proj to zero and verify Step-0 CE <= 11.00.
        with torch.no_grad():
            ro.vac_proj.weight.zero_()
        loss = ro(x_beam, targets)
        self.assertLessEqual(float(loss.item()), OP26_ARM_A_STEP0_CE_MAX)

    def test_vac_proj_default_init_nonzero_grad_and_step0_ce(self) -> None:
        d_model, num_heads, rank, v_valid = 512, 8, 2, 50_257
        strategy = Option25PureQuantumNonlinearityStrategy()
        embed = Option25Layer0PurifiedEmbedding(
            vocab_size=align_vocab_size(v_valid),
            strategy=strategy,
            d_model=d_model,
            rank=rank,
            frame_k=64,
        )
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=32,
                slice_tokens=16,
                quadrature_init=True,
            ),
            w_vocab_ref=embed,
        )
        self.assertGreater(float(ro.vac_proj.weight.detach().abs().max().item()), 0.0)
        torch.manual_seed(24)
        idx = torch.randint(0, v_valid, (2, 8), dtype=torch.long)
        targets = torch.randint(0, v_valid, (2, 8), dtype=torch.long)
        with torch.no_grad():
            x_beam = embed(idx)
        loss, aux = ro.forward_loss(x_beam, targets)
        self.assertLessEqual(float(loss.item()), OP26_ARM_A_STEP0_CE_MAX)
        self.assertGreaterEqual(float(aux["vac_proj_mean"].item()), OP26_ARM_A_VAC_FLOOR)
        self.assertIsNotNone(ro._last_vac_sq_t)
        self.assertGreaterEqual(float(ro._last_vac_sq_t.amin().item()), OP26_ARM_A_VAC_FLOOR)  # type: ignore[union-attr]
        loss.backward()
        self.assertIsNotNone(ro.vac_proj.weight.grad)
        self.assertTrue(torch.isfinite(ro.vac_proj.weight.grad).all().item())  # type: ignore[arg-type]
        self.assertGreater(float(ro.vac_proj.weight.grad.abs().max().item()), 0.0)  # type: ignore[union-attr]

    def test_exact_nll_and_rank_eval_parity_and_strict_dispatch_cpu(self) -> None:
        torch.manual_seed(31)
        d_model, num_heads, rank, v_valid = 64, 4, 2, 192
        w_vocab = _make_unit_vocab(v_valid, d_model, seed=19)
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=16,
                slice_tokens=7,
            ),
            w_vocab_ref=w_vocab,
        )
        x_beam = _make_unit_beam(2, 10, rank, d_model, seed=17).requires_grad_(True)
        targets = torch.randint(0, v_valid, (2, 10), dtype=torch.long)
        targets[0, 0] = OP26_S2D_IGNORE_INDEX

        with StrictQuantumDispatchMode() as mode:
            loss, _ = ro.forward_loss(x_beam, targets)
            loss.backward()
            nll_sum, top1_hits, valid_cnt = ro.evaluate_chunked_nll_and_top1(x_beam.detach(), targets, chunk_size=5)
            nll_tok, ranks_tok = ro.compute_exact_nll_and_rank(x_beam.detach(), targets.reshape(-1), chunk_size=6)

        self.assertEqual(len(mode.forbidden_hits()), 0, msg=f"Forbidden ops: {mode.forbidden_hits()}")
        self.assertEqual(len(mode.complex_alloc_ops), 0, msg=f"Complex64 ops: {mode.complex_alloc_ops}")
        self.assertEqual(valid_cnt, 19)
        self.assertAlmostEqual(float(loss.item()), nll_sum / float(valid_cnt), places=5)
        self.assertAlmostEqual(float(nll_tok.sum().item()), nll_sum, places=5)
        valid_mask = targets.reshape(-1) != OP26_S2D_IGNORE_INDEX
        self.assertEqual(int((ranks_tok[valid_mask] == 1).sum().item()), int(top1_hits))

        # Also test prepare_eval_cache / invalidate_eval_cache path, including CPU bfloat16 without w_vocab_ref.
        ro.prepare_eval_cache()
        nll_cached, rk_cached = ro.compute_exact_nll_and_rank(x_beam.detach(), targets.reshape(-1), chunk_size=2048)
        self.assertLessEqual(float((nll_cached - nll_tok).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertTrue(torch.equal(rk_cached, ranks_tok))
        ro.invalidate_eval_cache()

        ro_no_ref = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model, num_heads=num_heads, rank=rank, valid_vocab_size=v_valid, r_diff=16, slice_tokens=7
            )
        )
        ro_no_ref.prepare_eval_cache(w_vocab)
        nll_bf16, rk_bf16 = ro_no_ref.compute_exact_nll_and_rank(
            x_beam.detach().to(dtype=torch.bfloat16), targets.reshape(-1), chunk_size=8
        )
        self.assertEqual(nll_bf16.dtype, torch.float32)
        self.assertEqual(rk_bf16.dtype, torch.int64)
        self.assertTrue(torch.isfinite(nll_bf16).all().item())
        ro_no_ref.invalidate_eval_cache()

        # Verify full readout autograd against finite differences on b_raw & alpha_quad_raw.
        x_leaf = _make_unit_beam(1, 3, rank, d_model, seed=29)
        tgt_s = torch.tensor([[3, 19, 42]], dtype=torch.long)
        ro.zero_grad(set_to_none=True)
        l_an = ro(x_leaf, tgt_s)
        l_an.backward()
        an_aq = float(ro.alpha_quad_raw.grad.item())  # type: ignore[union-attr]
        an_br = float(ro.b_raw.grad.item())  # type: ignore[union-attr]

        eps = 5.0e-3
        for param, an_val, p_name in (
            (ro.alpha_quad_raw, an_aq, "alpha_quad_raw"),
            (ro.b_raw, an_br, "b_raw"),
        ):
            with torch.no_grad():
                orig = float(param.item())
                param.fill_(orig + eps)
                lp = float(ro(x_leaf, tgt_s).item())
                param.fill_(orig - eps)
                lm = float(ro(x_leaf, tgt_s).item())
                param.fill_(orig)
            fd = (lp - lm) / (2.0 * eps)
            self.assertLessEqual(abs(fd - an_val), OP26_ARM_A_FD_TOL * max(1.0, abs(an_val)), msg=f"{p_name}: fd={fd} vs an={an_val}")

    def test_cpu_prepare_eval_cache_vs_uncached_bf16_exact_parity(self) -> None:
        torch.manual_seed(4242)
        d_model, num_heads, rank, v_valid = 128, 4, 2, 360
        strategy = Option25PureQuantumNonlinearityStrategy()
        embed = Option25Layer0PurifiedEmbedding(
            vocab_size=align_vocab_size(v_valid),
            strategy=strategy,
            d_model=d_model,
            rank=rank,
            frame_k=64,
        )
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=16,
                slice_tokens=7,
            ),
            w_vocab_ref=embed,
        )
        idx = torch.randint(0, v_valid, (3, 11), dtype=torch.long)
        targets = torch.randint(0, v_valid, (3, 11), dtype=torch.long)
        targets[0, 0] = OP26_S2D_IGNORE_INDEX
        targets[2, 5] = OP26_S2D_IGNORE_INDEX
        with torch.no_grad():
            x_beam = embed(idx)
            self.assertEqual(x_beam.dtype, torch.bfloat16)

            ro.invalidate_eval_cache()
            nll_unc, rk_unc = ro.compute_exact_nll_and_rank(x_beam, targets.reshape(-1), chunk_size=7)

            ro.prepare_eval_cache()
            self.assertEqual(ro._eval_p_vocab.dtype, torch.float32)  # type: ignore[union-attr]
            nll_cac, rk_cac = ro.compute_exact_nll_and_rank(x_beam, targets.reshape(-1), chunk_size=7)

            loss_fwd, _ = ro.forward_loss(x_beam, targets)

        valid_mask = targets.reshape(-1) != OP26_S2D_IGNORE_INDEX
        max_nll_diff = float((nll_unc - nll_cac).abs().max().item())
        rank_mismatches = int((rk_unc[valid_mask] != rk_cac[valid_mask]).sum().item())
        self.assertLessEqual(max_nll_diff, OP26_ARM_A_PARITY_TOL, msg=f"CPU cached vs uncached NLL diff={max_nll_diff}")
        self.assertEqual(rank_mismatches, 0, msg=f"CPU cached vs uncached rank mismatches={rank_mismatches}")
        self.assertTrue(torch.equal(rk_unc, rk_cac))
        mean_cac = float(nll_cac.sum().item()) / float(valid_mask.sum().item())
        self.assertLessEqual(abs(mean_cac - float(loss_fwd.item())), OP26_ARM_A_PARITY_TOL)
        ro.invalidate_eval_cache()

        # Also check explicit Tensor w_vocab passed to prepare_eval_cache with bfloat16 x_beam on CPU.
        w_cpu = _make_unit_vocab(v_valid, d_model, seed=91)
        ro_t = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model, num_heads=num_heads, rank=rank, valid_vocab_size=v_valid, r_diff=16, slice_tokens=7
            )
        )
        with torch.no_grad():
            nll_t_unc, rk_t_unc = ro_t.compute_exact_nll_and_rank(x_beam, targets.reshape(-1), chunk_size=7, embed=w_cpu)
            ro_t.prepare_eval_cache(w_cpu)
            nll_t_cac, rk_t_cac = ro_t.compute_exact_nll_and_rank(x_beam, targets.reshape(-1), chunk_size=7)
        self.assertLessEqual(float((nll_t_unc - nll_t_cac).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertTrue(torch.equal(rk_t_unc, rk_t_cac))
        ro_t.invalidate_eval_cache()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton diffuse S2 kernel tests")
class TestOption26TailArmACUDA(unittest.TestCase):
    """GPU (cuda:0) Triton parity, lambda=0 reduction, Gate G4, and Dynamo tests."""

    def test_triton_vs_fallback_parity_fp32_all_regimes(self) -> None:
        dev = torch.device("cuda:0")
        torch.manual_seed(101)
        n_rows, v_valid = 32, 2500
        v_pad = align_vocab_size(v_valid)
        sc_sharp = torch.randn((n_rows, v_pad), device=dev, dtype=torch.float32) * 0.08
        sc_diff = torch.randn((n_rows, v_pad), device=dev, dtype=torch.float32) * 0.08
        # Trigger m_run overflow rescaling (up > 16) on rows 0..7 and extreme negative (u < -12) on rows 8..15.
        sc_sharp[:8, 1200] = 2.5
        sc_diff[:8, 1200] = 2.0
        sc_sharp[8:16, 10] = -10.0
        sc_diff[8:16, 10] = -8.0
        sc_sharp[:, v_valid:] = 0.0
        sc_diff[:, v_valid:] = 0.0

        povm_w = torch.rand((v_valid,), device=dev, dtype=torch.float32) + 0.5
        s_row = torch.full((n_rows,), 15.6, device=dev, dtype=torch.float32)
        d_row = torch.linspace(-0.5, 0.5, n_rows, device=dev, dtype=torch.float32)
        lam_row = torch.linspace(0.05, 0.35, n_rows, device=dev, dtype=torch.float32)
        gamma_c = torch.tensor(0.70588, device=dev, dtype=torch.float32)
        alpha_quad = torch.tensor(0.50, device=dev, dtype=torch.float32)
        targets = torch.randint(0, v_valid, (n_rows,), device=dev, dtype=torch.long)
        targets[8:12] = 10
        targets[16] = OP26_S2D_IGNORE_INDEX
        targets[17] = OP26_S2D_IGNORE_INDEX
        params = Op26S2DiffuseParams(valid_vocab=v_valid)

        ctrl = (s_row, d_row, lam_row, gamma_c, alpha_quad)
        t_nll, t_cnt, t_z, t_i, t_iu = triton_s2_diffuse_u8_ce_fwd(
            sc_sharp, sc_diff, povm_w, ctrl, targets, params
        )
        f_nll, f_cnt, f_z, f_i, f_iu = fallback_s2_diffuse_u8_ce_fwd(
            sc_sharp, sc_diff, povm_w, ctrl, targets, params
        )
        self.assertEqual(int(t_cnt.item()), int(f_cnt.item()))
        self.assertLessEqual(float(((t_nll - f_nll) / torch.maximum(f_nll.abs(), f_nll.new_ones(()))).abs().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float(((t_z - f_z) / torch.maximum(f_z, f_z.new_ones(()))).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float(((t_i - f_i) / torch.maximum(f_i, f_i.new_ones(()))).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float((t_iu - f_iu).abs().max().item()), OP26_ARM_A_PARITY_TOL)

        grad_tok = torch.tensor(1.0 / float(f_cnt.item()), device=dev, dtype=torch.float32)
        d_s_t = torch.zeros_like(s_row)
        d_d_t = torch.zeros_like(d_row)
        d_lam_t = torch.zeros_like(lam_row)
        d_gam_t = torch.zeros((), device=dev, dtype=torch.float32)
        d_aq_t = torch.zeros((), device=dev, dtype=torch.float32)
        d_pw_t = torch.zeros_like(povm_w)

        t_dcs, t_dcd = triton_s2_diffuse_u8_ce_bwd(
            sc_sharp,
            sc_diff,
            povm_w,
            (s_row, d_row, lam_row, gamma_c, alpha_quad, targets),
            (t_z, t_i, t_iu, grad_tok),
            (d_s_t, d_d_t, d_lam_t, d_gam_t, d_aq_t, d_pw_t),
            (True, True, True, True, True, True),
            params,
        )
        f_dcs, f_dcd, f_ds, f_dd, f_dlam, f_dgam, f_daq, f_dpw = fallback_s2_diffuse_u8_ce_bwd(
            sc_sharp,
            sc_diff,
            povm_w,
            (s_row, d_row, lam_row, gamma_c, alpha_quad, targets),
            (f_z, f_i, f_iu, grad_tok),
            params,
        )
        for name, a, b in (
            ("d_sc_sharp", t_dcs, f_dcs),
            ("d_sc_diff", t_dcd, f_dcd),
            ("d_s_row", d_s_t, f_ds),
            ("d_d_row", d_d_t, f_dd),
            ("d_lam_row", d_lam_t, f_dlam),
            ("d_gamma", d_gam_t, f_dgam),
            ("d_alpha_quad", d_aq_t, f_daq),
            ("d_povm", d_pw_t, f_dpw),
        ):
            err = float((a - b).abs().max().item())
            self.assertLessEqual(err, OP26_ARM_A_PARITY_TOL, msg=f"{name} parity err={err}")

    def test_lambda_zero_matches_flat_s2_kernel_and_bf16_readout_e2e(self) -> None:
        dev = torch.device("cuda:0")
        torch.manual_seed(202)
        n_rows, v_valid = 16, 50_257
        v_pad = align_vocab_size(v_valid)
        sc_sharp = torch.randn((n_rows, v_pad), device=dev, dtype=torch.float32) * 0.2
        sc_diff = torch.randn((n_rows, v_pad), device=dev, dtype=torch.float32) * 0.2
        povm_w = torch.ones((v_valid,), device=dev, dtype=torch.float32)
        s_row = torch.full((n_rows,), 15.6, device=dev, dtype=torch.float32)
        d_row = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
        lam_zero = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
        gamma_c = torch.tensor(0.70588, device=dev, dtype=torch.float32)
        alpha_quad = torch.tensor(0.50, device=dev, dtype=torch.float32)
        targets = torch.randint(0, v_valid, (n_rows,), device=dev, dtype=torch.long)

        d_nll, d_cnt, d_z, d_i, d_iu = triton_s2_diffuse_u8_ce_fwd(
            sc_sharp,
            sc_diff,
            povm_w,
            (s_row, d_row, lam_zero, gamma_c, alpha_quad),
            targets,
            Op26S2DiffuseParams(valid_vocab=v_valid),
        )
        f_nll, f_cnt, f_z, f_i, f_iu = triton_s2_u8_ce_fwd(
            sc_sharp, povm_w, (s_row, d_row, gamma_c), targets, Op26S2FlatParams(valid_vocab=v_valid)
        )
        self.assertEqual(int(d_cnt.item()), int(f_cnt.item()))
        self.assertLessEqual(float(((d_nll - f_nll) / torch.maximum(f_nll.abs(), f_nll.new_ones(()))).abs().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float(((d_z - f_z) / torch.maximum(f_z, f_z.new_ones(()))).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float(((d_i - f_i) / torch.maximum(f_i, f_i.new_ones(()))).abs().max().item()), OP26_ARM_A_PARITY_TOL)

        grad_tok = torch.tensor(1.0 / float(n_rows), device=dev, dtype=torch.float32)
        ds1, dd1, dl1, dg1, da1, dp1 = (
            torch.zeros_like(s_row),
            torch.zeros_like(d_row),
            torch.zeros_like(lam_zero),
            torch.zeros((), device=dev),
            torch.zeros((), device=dev),
            torch.zeros_like(povm_w),
        )
        ds2, dd2, dg2, dp2 = (
            torch.zeros_like(s_row),
            torch.zeros_like(d_row),
            torch.zeros((), device=dev),
            torch.zeros_like(povm_w),
        )
        dcs1, _ = triton_s2_diffuse_u8_ce_bwd(
            sc_sharp,
            sc_diff,
            povm_w,
            (s_row, d_row, lam_zero, gamma_c, alpha_quad, targets),
            (d_z, d_i, d_iu, grad_tok),
            (ds1, dd1, dl1, dg1, da1, dp1),
            (True, True, True, True, True, True),
            Op26S2DiffuseParams(valid_vocab=v_valid),
        )
        dcs2 = triton_s2_u8_ce_bwd(
            sc_sharp,
            povm_w,
            (s_row, d_row, gamma_c, targets),
            (f_z, f_i, f_iu, grad_tok),
            (ds2, dd2, dg2, dp2),
            (True, True, True, True),
            Op26S2FlatParams(valid_vocab=v_valid),
        )
        self.assertLessEqual(float((dcs1 - dcs2).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertLessEqual(float((ds1 - ds2).abs().max().item()), OP26_ARM_A_PARITY_TOL)

        # Full bf16 CUDA readout forward/backward + exact_nll_and_rank + StrictQuantumDispatchMode + Dynamo check.
        d_model, num_heads, rank = 128, 4, 2
        w_vocab = _make_unit_vocab(v_valid, d_model, seed=33).to(device=dev, dtype=torch.bfloat16).requires_grad_(True)
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model,
                num_heads=num_heads,
                rank=rank,
                valid_vocab_size=v_valid,
                r_diff=32,
                slice_tokens=16,
            ),
            w_vocab_ref=w_vocab,
        ).to(dev)
        x_beam = _make_unit_beam(2, 16, rank, d_model, seed=44).to(device=dev, dtype=torch.bfloat16).requires_grad_(True)
        tgts = torch.randint(0, v_valid, (2, 16), device=dev, dtype=torch.long)

        loss, _ = ro.forward_loss(x_beam, tgts)
        loss.backward()
        self.assertIsNotNone(ro.u_diff.grad)
        self.assertIsNotNone(ro.v_diff.grad)
        self.assertIsNotNone(ro.alpha_quad_raw.grad)
        self.assertIsNotNone(ro.vac_proj.weight.grad)
        self.assertGreater(float(ro.vac_proj.weight.grad.abs().max().item()), 0.0)  # type: ignore[union-attr]
        self.assertTrue(torch.isfinite(x_beam.grad).all().item())  # type: ignore[arg-type]

        nll_sum, hits, cnt = ro.evaluate_chunked_nll_and_top1(x_beam.detach(), tgts, chunk_size=16)
        nll_tok, rk_tok = ro.compute_exact_nll_and_rank(x_beam.detach(), tgts.reshape(-1), chunk_size=16)
        self.assertEqual(cnt, 32)
        self.assertLessEqual(abs(float(loss.item()) - nll_sum / 32.0), 1.0e-4)
        self.assertLessEqual(abs(float(nll_tok.sum().item()) - nll_sum), 1.0e-4)
        self.assertEqual(int((rk_tok == 1).sum().item()), int(hits))

        # StrictQuantumDispatchMode on CUDA fallback path (automatically routes to pure PyTorch).
        ro.zero_grad(set_to_none=True)
        with StrictQuantumDispatchMode() as mode:
            l_strict, _ = ro.forward_loss(x_beam.detach().requires_grad_(True), tgts)
            l_strict.backward()
        self.assertEqual(len(mode.forbidden_hits()), 0, msg=f"Forbidden ops: {mode.forbidden_hits()}")
        self.assertEqual(len(mode.complex_alloc_ops), 0, msg=f"Complex64 ops: {mode.complex_alloc_ops}")

        # 0 torch.compile graph breaks on diffuse extraction, control, and slice eval helpers.
        torch._dynamo.reset()
        z_s = ro.compressor(x_beam.detach())
        exp_ext = torch._dynamo.explain(ro._extract_diffuse_beam_and_lambda)(x_beam.detach(), z_s)
        self.assertEqual(exp_ext.graph_break_count, 0, msg=f"Extract breaks: {exp_ext.break_reasons}")
        exp_ctrl = torch._dynamo.explain(ro._compute_ctrl_and_scalars)(z_s)
        self.assertEqual(exp_ctrl.graph_break_count, 0, msg=f"Ctrl breaks: {exp_ctrl.break_reasons}")

        s_r, d_r, gam_c, aq_c, pw_c, _, _ = ro._compute_ctrl_and_scalars(z_s)
        psi_d, lam_r, _ = ro._extract_diffuse_beam_and_lambda(x_beam.detach(), z_s)
        q_d, p_v = ro._project_diffuse_features(psi_d, w_vocab.detach(), z_s.dtype)
        exp_eval = torch._dynamo.explain(_s2_diffuse_slice_eval_eager)(
            z_s[:16],
            w_vocab.detach().t(),
            q_d[:16],
            p_v.t(),
            tgts.reshape(-1)[:16],
            (s_r[:16], d_r[:16], lam_r[:16], gam_c, aq_c, pw_c),
        )
        self.assertEqual(exp_eval.graph_break_count, 0, msg=f"Eval breaks: {exp_eval.break_reasons}")

    def test_cpu_prepare_eval_cache_then_move_to_cuda_without_invalidate(self) -> None:
        dev = torch.device("cuda:0")
        torch.manual_seed(303)
        d_model, num_heads, rank, v_valid = 64, 4, 2, 192
        w_cpu = _make_unit_vocab(v_valid, d_model, seed=37)
        ro = Option26DiffuseHomodynePlusReadout(
            Option26DiffuseHomodynePlusConfig(
                d_model=d_model, num_heads=num_heads, rank=rank, valid_vocab_size=v_valid, r_diff=16, slice_tokens=8
            )
        )
        ro.prepare_eval_cache(w_cpu)
        self.assertEqual(ro._eval_w_vocab.device.type, "cpu")  # type: ignore[union-attr]
        self.assertEqual(ro._eval_p_vocab.device.type, "cpu")  # type: ignore[union-attr]
        self.assertEqual(ro._eval_povm_w.device.type, "cpu")  # type: ignore[union-attr]

        ro = ro.to(dev)
        w_cuda = w_cpu.to(device=dev, dtype=torch.bfloat16)
        x_cuda = _make_unit_beam(2, 8, rank, d_model, seed=41).to(device=dev, dtype=torch.bfloat16)
        tgts = torch.randint(0, v_valid, (2, 8), device=dev, dtype=torch.long)

        # Case 1: all three cached tensors still on CPU -> must fall back cleanly to live CUDA tensors.
        nll_stale, rk_stale = ro.compute_exact_nll_and_rank(x_cuda, tgts.reshape(-1), chunk_size=8, embed=w_cuda)
        self.assertEqual(nll_stale.device, dev)
        self.assertTrue(torch.isfinite(nll_stale).all().item())

        # Case 2: _eval_w_vocab on CUDA while _eval_p_vocab & _eval_povm_w remain on CPU -> must guard p_vocab too.
        ro._eval_w_vocab = ro._eval_w_vocab.to(dev)  # type: ignore[union-attr]
        nll_half, rk_half = ro.compute_exact_nll_and_rank(x_cuda, tgts.reshape(-1), chunk_size=8, embed=w_cuda)
        self.assertLessEqual(float((nll_half - nll_stale).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertTrue(torch.equal(rk_half, rk_stale))

        # Parity vs freshly invalidated & re-cached CUDA eval.
        ro.invalidate_eval_cache()
        ro.prepare_eval_cache(w_cuda)
        nll_fresh, rk_fresh = ro.compute_exact_nll_and_rank(x_cuda, tgts.reshape(-1), chunk_size=8)
        self.assertLessEqual(float((nll_stale - nll_fresh).abs().max().item()), OP26_ARM_A_PARITY_TOL)
        self.assertTrue(torch.equal(rk_stale, rk_fresh))

    def test_bf16_multislice_grad_p_fp32_accumulation_parity(self) -> None:
        dev = torch.device("cuda:0")
        torch.manual_seed(777)
        n_tok, v_valid, d_ri, r_diff = 2048, 50_257, 1024, 32
        v_pad = align_vocab_size(v_valid)
        zq_base = torch.cat(
            (
                torch.randn((n_tok, d_ri), device=dev, dtype=torch.float32) * 0.03,
                torch.randn((n_tok, r_diff), device=dev, dtype=torch.float32) * 0.18,
            ),
            dim=-1,
        ).bfloat16()
        w_base = (torch.randn((v_pad, d_ri), device=dev, dtype=torch.float32) * 0.03).bfloat16()
        p_base = (torch.randn((v_pad, r_diff), device=dev, dtype=torch.float32) * 0.03).bfloat16().float()
        w_base[v_valid:] = 0.0
        p_base[v_valid:] = 0.0
        ctrl = torch.stack(
            (
                torch.full((n_tok,), 15.6, device=dev, dtype=torch.float32),
                torch.zeros((n_tok,), device=dev, dtype=torch.float32),
                torch.full((n_tok,), 0.2, device=dev, dtype=torch.float32),
            ),
            dim=0,
        )
        sp = torch.cat(
            (
                torch.ones((v_valid,), device=dev, dtype=torch.float32),
                torch.tensor([0.70588, 0.5], device=dev, dtype=torch.float32),
            ),
            dim=0,
        )
        tgts = torch.randint(0, v_valid, (n_tok,), device=dev, dtype=torch.long)

        # Multi-slice (16 slices of 128) with fp32 p_vocab so orig_p_dtype=fp32 exposes exact accumulated grad_p.
        zq1 = zq_base.detach().clone().requires_grad_(True)
        w1 = w_base.detach().clone().requires_grad_(True)
        p1 = p_base.detach().clone().requires_grad_(True)
        loss_multi = _FastS2DiffuseFlatCEFn.apply(
            zq1, w1, p1, ctrl, sp, tgts, _S2DiffuseFlatCEMeta(128, v_valid, d_ri, r_diff, True, True)
        )
        loss_multi.backward()
        gp_multi = p1.grad.detach().clone()  # type: ignore[union-attr]

        # Single-slice (1 slice of 2048).
        zq2 = zq_base.detach().clone().requires_grad_(True)
        w2 = w_base.detach().clone().requires_grad_(True)
        p2 = p_base.detach().clone().requires_grad_(True)
        loss_single = _FastS2DiffuseFlatCEFn.apply(
            zq2, w2, p2, ctrl, sp, tgts, _S2DiffuseFlatCEMeta(n_tok, v_valid, d_ri, r_diff, True, True)
        )
        loss_single.backward()
        gp_single = p2.grad.detach().clone()  # type: ignore[union-attr]

        multi_vs_single = float((gp_multi - gp_single).abs().max().item())
        self.assertLessEqual(
            multi_vs_single, OP26_ARM_A_PARITY_TOL, msg=f"multi(128) vs single(2048) grad_p err={multi_vs_single:.3e}"
        )

        # Independent fp64 GEMM oracle on exact Triton backward d_diff.
        params = Op26S2DiffuseParams(valid_vocab=v_valid)
        pw_f = sp[:v_valid]
        g_f, aq_f = sp[v_valid], sp[v_valid + 1]
        sc_sharp = torch.mm(zq_base[:, :d_ri], w_base.t())
        sc_diff = torch.mm(zq_base[:, d_ri:], p_base.to(zq_base.dtype).t())
        _, cnt_f, z_f, i_f, iu_f = triton_s2_diffuse_u8_ce_fwd(
            sc_sharp, sc_diff, pw_f, (ctrl[0], ctrl[1], ctrl[2], g_f, aq_f), tgts, params
        )
        grad_tok = 1.0 / cnt_f.float()
        _, d_diff_full = triton_s2_diffuse_u8_ce_bwd(
            sc_sharp,
            sc_diff,
            pw_f,
            (ctrl[0], ctrl[1], ctrl[2], g_f, aq_f, tgts),
            (z_f, i_f, iu_f, grad_tok),
            (
                torch.zeros_like(ctrl[0]),
                torch.zeros_like(ctrl[1]),
                torch.zeros_like(ctrl[2]),
                torch.zeros((), device=dev, dtype=torch.float32),
                torch.zeros((), device=dev, dtype=torch.float32),
                torch.zeros_like(pw_f),
            ),
            (False, False, False, False, False, False),
            params,
        )
        gp_fp64 = torch.mm(d_diff_full.double().t(), zq_base[:, d_ri:].double()).float()
        multi_vs_fp64 = float((gp_multi - gp_fp64).abs().max().item())
        self.assertLessEqual(
            multi_vs_fp64, OP26_ARM_A_PARITY_TOL, msg=f"multi(128) vs fp64 oracle grad_p err={multi_vs_fp64:.3e}"
        )


if __name__ == "__main__":
    unittest.main()
