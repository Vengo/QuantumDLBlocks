#!/usr/bin/env python3
"""Opaque-Box E2E Verification Unit & Compliance Tests for Option 2.6 (`TEST_INFRA.md`).

CPU-only safe by default (zero GPU workloads executed unless `OPTION26_E2E_RUN_GPU=1`):
- Tier 1: AST `--strict`, `pure_quantum` static purity (incl. `tl.exp` in `@triton.jit`),
  G6 `"steps"` non-collision check, zero cloud/TPU compliance, `StrictQuantumDispatchMode`.
- Tier 2: GDN-2 Option A extreme forgetting (`prod alpha < 1e-4`, proving no `Gamma_i` floor)
  & `<BOS>` isolation, 4-tap causal conv `<BOS>` isolation, Fermi-Dirac `|u| >> 1` saturation
  (`+ 1e-6` finite grads), Bach tracelessness & `U(r)` gauge invariance (`r=2, 4`), short seqs.
- Tier 4: Phase 1 `10M`, Stage 1 (component sum consistency, MFU vs `71.0 TF`, readout `>15%`),
  and Stage 3 (`Rep64K`, `Official 10.49M` raw+EMA, Wave 114 deltas, zero-peek) artifact audits
  plus CPU dry-run on existing Option 2.5 scripts/logs.
"""

from __future__ import annotations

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
from qdlblocks.layers.option2_density_highway import (  # noqa: E402
    build_isometric_mask_tensors,
    pack_hermitian_isometric_with_masks,
    unpack_hermitian_isometric_with_masks,
)
from scripts.verify_option26_e2e import (  # noqa: E402
    EXPECTED_EFFRANK_LAYERS,
    RTX3090_PEAK_BF16_TFLOPS,
    bach_traceless_block_oracle,
    check_ast_and_autograd_lint,
    check_g5_g6_results_contract,
    check_pure_quantum_static_files,
    check_zero_cloud_tpu_compliance,
    discover_option26_python_files,
    run_gpu_e2e_suite,
    run_verify,
    sequential_causal_conv4_oracle,
    sequential_gdn2_option_a_oracle,
    validate_phase1_results,
    validate_stage1_results,
    validate_stage3_results,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_E2E_FD_EPS: float = 1.0e-6
OP26_E2E_EXTREME_U: float = 1.0e4
OP26_E2E_TRACE_TOL: float = 1.0e-5
OP26_E2E_GAUGE_TOL: float = 1.0e-5
OP26_E2E_BOS_TOL: float = 1.0e-6
OP26_E2E_ORACLE_TOL: float = 1.0e-5


def _write_temp_logger_run(
    tmp_dir: Path,
    run_key: str,
    task_domain: str,
    extra_summary: dict[str, object],
    eval_records: list[dict[str, object]],
) -> Path:
    """Create a complete StandardizedExperimentLogger `.log` + `_results.json` pair in `tmp_dir`."""
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="OPT26",
        plan_id="E2E_VERIFY",
        task_domain=task_domain,
        hypothesis_intent="E2E verification synthetic artifact test.",
        architecture_summary="Option2.6 6Lx512 r=2",
        hardware_budget="NVIDIA GeForce RTX 3090 (71.0 TF)",
        arch_family="option26_highway",
        batch_size=8,
        seq_len=2048,
        total_steps=50,
        target_tokens_M=0.8192,
        params_M=119.4,
        active_dense_params_M=66.16,
        embed_dim=512,
        num_layers=6,
    )
    logger = StandardizedExperimentLogger(
        intent,
        live_logs_dir=tmp_dir,
        model_cards_dir=tmp_dir / "cards",
        auto_write_header=True,
    )
    logger.log_step(1, 9.8, 22500.0, lr_mult=1.0, tokens_M=0.0164)
    logger.log_step(50, 4.4, 23000.0, lr_mult=1.0, tokens_M=0.8192)
    for ev in eval_records:
        logger.log_eval(int(ev.get("step", 50)), dict(ev))
    logger.finalize(extra_summary=dict(extra_summary))
    return logger.results_path


def _sample_effrank_block() -> dict[str, object]:
    pur = {name: 0.65 for name in EXPECTED_EFFRANK_LAYERS}
    inv = {name: 1.54 for name in EXPECTED_EFFRANK_LAYERS}
    vn = {name: 1.70 for name in EXPECTED_EFFRANK_LAYERS}
    return {
        "layer_purities": pur,
        "layer_eff_ranks_inv": inv,
        "layer_eff_ranks_vn": vn,
        "tau_range": {"min_tau": -0.10, "max_tau": 0.25, "mean_tau": 0.04},
    }


class TestOption26E2EVerification(unittest.TestCase):
    """Comprehensive CPU-safe E2E verification suite for Option 2.6 & Phase 1."""

    def test_tier1_ast_and_pure_quantum_static_validators_positive_and_adversarial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "qdlblocks" / "kernels").mkdir(parents=True)
            (root / "src" / "qdlblocks" / "layers").mkdir(parents=True)

            good_src = (
                '"""Valid pure_quantum module with unicode/escapes."""\n'
                "import torch\n"
                'TAG = "alpha_\\n\\t\\"beta\\"\\\\gamma"\n'
                "def rational_gate(u: torch.Tensor) -> torch.Tensor:\n"
                "    return 0.5 + 0.5 * u * torch.rsqrt(1.0 + u.square())\n"
            )
            good_p = root / "src" / "qdlblocks" / "layers" / "option26_good.py"
            good_p.write_text(good_src, encoding="utf-8")

            hybrid_p = root / "src" / "qdlblocks" / "layers" / "option26_hybrid_nonlinearities.py"
            hybrid_p.write_text(
                "import torch\ndef h_sig(u):\n    return torch.sigmoid(u)\n",
                encoding="utf-8",
            )

            bad_triton_p = root / "src" / "qdlblocks" / "kernels" / "option26_bad_triton.py"
            bad_triton_p.write_text(
                "import triton\nimport triton.language as tl\n"
                "@triton.jit\ndef k_bad(x):\n    return tl.exp(x)\n",
                encoding="utf-8",
            )

            bad_ast_p = root / "src" / "qdlblocks" / "layers" / "option26_bad_ast.py"
            bad_ast_p.write_text(
                "def too_many(a1, a2, a3, a4, a5, a6, a7, a8, a9):\n"
                "    x = a1 + a2; return x\n",
                encoding="utf-8",
            )

            self.assertTrue(check_ast_and_autograd_lint([good_p, hybrid_p], root=root).passed)
            self.assertTrue(check_pure_quantum_static_files([good_p, hybrid_p], root=root).passed)

            bad_pq = check_pure_quantum_static_files([bad_triton_p], root=root)
            self.assertFalse(bad_pq.passed)
            self.assertTrue(any("triton.language.exp" in v or "tl.exp" in v for v in bad_pq.violations))

            bad_ast = check_ast_and_autograd_lint([bad_ast_p], root=root)
            self.assertFalse(bad_ast.passed)
            self.assertTrue(any("Rule2" in v for v in bad_ast.violations))
            self.assertTrue(any("NoSemicolonPacking" in v for v in bad_ast.violations))

    def test_tier1_g6_steps_collision_validator_on_op25_logs_and_fixed_schema(self) -> None:
        s1_log = REPO_ROOT / ".cache" / "live_logs" / "op25_s1_pure_quantum_r2_compiled_ckpt2_mb8_results.json"
        s3_log = REPO_ROOT / ".cache" / "live_logs" / "op25_s3_r2_pureq_50m_results.json"
        if s1_log.is_file():
            res_s1 = check_g5_g6_results_contract(s1_log, root=REPO_ROOT)
            self.assertTrue(res_s1.passed, msg=str(res_s1.violations))
        if s3_log.is_file():
            res_s3 = check_g5_g6_results_contract(s3_log, root=REPO_ROOT)
            self.assertFalse(res_s3.passed)
            self.assertTrue(any("`steps` must be a list" in v for v in res_s3.violations))

        with tempfile.TemporaryDirectory() as tmp:
            p_ok = _write_temp_logger_run(
                Path(tmp),
                "op26_g6_ok",
                "micro_verification",
                {"num_steps": 50, "int8_reload_max_delta": None},
                [{"step": 50, "val_ce": 4.4, "tok_per_s": 23000.0}],
            )
            res_ok = check_g5_g6_results_contract(p_ok, root=REPO_ROOT)
            self.assertTrue(res_ok.passed, msg=str(res_ok.violations))

            raw = json.loads(p_ok.read_text(encoding="utf-8"))
            raw["steps"] = 50
            p_ok.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            res_bad = check_g5_g6_results_contract(p_ok, root=REPO_ROOT)
            self.assertFalse(res_bad.passed)

    def test_tier1_zero_cloud_tpu_compliance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok_py = root / "ok_opt26.py"
            ok_py.write_text("import torch\nx = torch.zeros(2)\n", encoding="utf-8")
            ok_json = root / "ok_results.json"
            ok_json.write_text(
                json.dumps({"hardware_budget": "NVIDIA GeForce RTX 3090", "gpu_name": "NVIDIA GeForce RTX 3090"}),
                encoding="utf-8",
            )
            self.assertTrue(check_zero_cloud_tpu_compliance([ok_py], [ok_json], root=root).passed)

            bad_py = root / "bad_tpu.py"
            bad_py.write_text("import jax\nimport torch_xla\n", encoding="utf-8")
            bad_json = root / "bad_results.json"
            bad_json.write_text(
                json.dumps({"hardware_budget": "Google Cloud TPU v5e", "gpu_name": "TPU-v5e"}),
                encoding="utf-8",
            )
            out_bad = check_zero_cloud_tpu_compliance([bad_py], [bad_json], root=root)
            self.assertFalse(out_bad.passed)
            self.assertGreaterEqual(len(out_bad.violations), 3)

    def test_tier2_gdn2_option_a_oracle_extreme_decay_and_bos_isolation(self) -> None:
        torch.manual_seed(2610)
        for seq_t in (1, 19, 64, 130):
            b_sz, n_h, d_h = 2, 2, 16
            qr = torch.randn((b_sz, n_h, seq_t, d_h))
            qi = torch.randn((b_sz, n_h, seq_t, d_h))
            kr = torch.randn((b_sz, n_h, seq_t, d_h))
            ki = torch.randn((b_sz, n_h, seq_t, d_h))
            kn = torch.rsqrt(kr.square().sum(-1, keepdim=True) + ki.square().sum(-1, keepdim=True) + 1e-7)
            kr, ki = kr * kn, ki * kn
            er, ei = 0.4 * kr, 0.4 * ki
            zr, zi = torch.randn((b_sz, n_h, seq_t, d_h)), torch.randn((b_sz, n_h, seq_t, d_h))
            lam = torch.full((b_sz, n_h, seq_t), 0.45)
            or_1, oi_1 = sequential_gdn2_option_a_oracle((qr, qi), (kr, ki), (er, ei), (zr, zi), lam)
            self.assertEqual(tuple(or_1.shape), (b_sz, n_h, seq_t, d_h))
            self.assertTrue(bool(torch.isfinite(or_1).all().item()))
            self.assertTrue(bool(torch.isfinite(oi_1).all().item()))

        # Prove extreme decay (<1e-4 cumulative product) diverges from a 1e-4 Gamma_i floored formulation
        seq_long = 28
        qr = torch.ones((1, 1, seq_long, 4))
        qi = torch.zeros((1, 1, seq_long, 4))
        kr = torch.full((1, 1, seq_long, 4), 0.5)
        ki = torch.zeros((1, 1, seq_long, 4))
        er, ei = torch.zeros_like(kr), torch.zeros_like(ki)
        zr = torch.zeros_like(kr)
        zr[:, :, 0, :] = 1.0
        zi = torch.zeros_like(ki)
        lam = torch.full((1, 1, seq_long), 0.45)
        or_exact, _ = sequential_gdn2_option_a_oracle((qr, qi), (kr, ki), (er, ei), (zr, zi), lam)
        cum_prod = torch.cumprod(lam, dim=-1)
        self.assertLess(float(cum_prod[0, 0, -1].item()), 1.0e-4)
        # If Gamma were floored at 1e-4, step 27 would falsely see ratio 1e-4/1e-4 = 1.0 instead of 0.45^27
        floored_gamma = torch.clamp(cum_prod, min=1.0e-4)
        floored_ratio = float((floored_gamma[0, 0, -1] / floored_gamma[0, 0, 13]).item())
        exact_ratio = float((cum_prod[0, 0, -1] / cum_prod[0, 0, 13]).item())
        self.assertGreater(abs(floored_ratio - exact_ratio), 0.5)
        self.assertLess(float(or_exact[0, 0, -1].abs().max().item()), 1.0e-6)

        # <BOS> isolation at t = 64
        seq_bos = 96
        qr2 = torch.randn((1, 2, seq_bos, 8))
        qi2 = torch.randn((1, 2, seq_bos, 8))
        kr2 = torch.randn((1, 2, seq_bos, 8))
        ki2 = torch.randn((1, 2, seq_bos, 8))
        er2, ei2 = 0.25 * kr2, 0.25 * ki2
        zr2, zi2 = torch.randn((1, 2, seq_bos, 8)), torch.randn((1, 2, seq_bos, 8))
        lam2 = torch.full((1, 2, seq_bos), 0.8)
        lam2[:, :, 64] = 0.0
        or_a, oi_a = sequential_gdn2_option_a_oracle((qr2, qi2), (kr2, ki2), (er2, ei2), (zr2, zi2), lam2)
        zr2_alt, zi2_alt = zr2.clone(), zi2.clone()
        zr2_alt[:, :, :64] = torch.randn_like(zr2_alt[:, :, :64])
        zi2_alt[:, :, :64] = torch.randn_like(zi2_alt[:, :, :64])
        or_b, oi_b = sequential_gdn2_option_a_oracle((qr2, qi2), (kr2, ki2), (er2, ei2), (zr2_alt, zi2_alt), lam2)
        self.assertLessEqual(float((or_a[:, :, 64:] - or_b[:, :, 64:]).abs().max().item()), OP26_E2E_BOS_TOL)
        self.assertLessEqual(float((oi_a[:, :, 64:] - oi_b[:, :, 64:]).abs().max().item()), OP26_E2E_BOS_TOL)

    def test_tier2_causal_conv4_oracle_and_doc_ids_isolation(self) -> None:
        torch.manual_seed(2611)
        for seq_t in (1, 19, 64, 130):
            qkv = torch.randn((2, 2, seq_t, 3 * 512))
            cw = torch.randn((4, 3 * 512))
            doc_ids = torch.zeros((2, seq_t), dtype=torch.int32)
            if seq_t > 65:
                doc_ids[:, 64:] = 1
            qr, kr, vr = sequential_causal_conv4_oracle(qkv, cw, doc_ids, num_heads=8)
            self.assertEqual(tuple(qr.shape), (2, 2, 8, seq_t, 64))
            if seq_t > 65:
                qkv_alt = qkv.clone()
                qkv_alt[:, :, :64, :] = torch.randn_like(qkv_alt[:, :, :64, :])
                qr2, kr2, vr2 = sequential_causal_conv4_oracle(qkv_alt, cw, doc_ids, num_heads=8)
                self.assertLessEqual(float((qr[:, :, :, 64:] - qr2[:, :, :, 64:]).abs().max().item()), OP26_E2E_BOS_TOL)
                self.assertLessEqual(float((kr[:, :, :, 64:] - kr2[:, :, :, 64:]).abs().max().item()), OP26_E2E_BOS_TOL)
                self.assertLessEqual(float((vr[:, :, :, 64:] - vr2[:, :, :, 64:]).abs().max().item()), OP26_E2E_BOS_TOL)

    def test_tier2_fermi_dirac_highway_basis_saturation_finite_grads(self) -> None:
        torch.manual_seed(2612)
        d_model = 64
        psi = torch.randn((2, 16, 2, 2 * d_model), dtype=torch.float32)
        psi = (psi / psi.norm(dim=(-2, -1), keepdim=True)).detach().requires_grad_(True)
        alpha_fd = torch.full((d_model,), 10.0, dtype=torch.float32, requires_grad=True)
        b_fd = torch.cat(
            (torch.full((d_model // 2,), OP26_E2E_EXTREME_U), torch.full((d_model // 2,), -OP26_E2E_EXTREME_U))
        ).detach().requires_grad_(True)

        with StrictQuantumDispatchMode() as mode:
            re, im = psi[..., :d_model], psi[..., d_model:]
            energy = (re.square() + im.square()).sum(dim=-2)
            u = alpha_fd * (float(d_model) * energy - 1.0) + b_fd
            g = 0.5 + 0.5 * u * torch.rsqrt(1.0 + u.square())
            c_act = torch.sqrt(g + OP26_E2E_FD_EPS).unsqueeze(-2)
            c_byp = torch.sqrt(1.0 - g + OP26_E2E_FD_EPS).unsqueeze(-2)
            psi_act = torch.cat((c_act * re, c_act * im), dim=-1)
            psi_byp = torch.cat((c_byp * re, c_byp * im), dim=-1)
            loss = psi_act.square().sum() + 0.5 * psi_byp.square().sum()
            loss.backward()

        self.assertEqual(mode.complex_alloc_ops, [])
        self.assertEqual(mode.forbidden_hits(), {})
        for t in (psi.grad, alpha_fd.grad, b_fd.grad):
            self.assertIsNotNone(t)
            self.assertTrue(bool(torch.isfinite(t).all().item()))

    def test_tier2_bach_hermitian_tracelessness_and_ur_gauge_invariance(self) -> None:
        torch.manual_seed(2613)
        packet_dim = 8
        d_model = 64
        pack_re, pack_im_t, urh, uil, _ = build_isometric_mask_tensors(packet_dim)
        for rank in (2, 4):
            psi = torch.randn((2, 8, rank, 2 * d_model), dtype=torch.float32)
            psi = psi / psi.norm(dim=(-2, -1), keepdim=True)
            rho_tr, rho_ti = bach_traceless_block_oracle(psi, packet_dim=packet_dim)
            diag_sum = torch.diagonal(rho_tr, dim1=-2, dim2=-1).sum(dim=-1)
            self.assertLessEqual(float(diag_sum.abs().max().item()), OP26_E2E_TRACE_TOL)
            packed = pack_hermitian_isometric_with_masks(rho_tr, rho_ti, pack_re, pack_im_t)
            unp_re, unp_im = unpack_hermitian_isometric_with_masks(packed, urh, uil, d_h=packet_dim)
            self.assertLessEqual(float((unp_re - rho_tr).abs().max().item()), OP26_E2E_ORACLE_TOL)
            self.assertLessEqual(float((unp_im - rho_ti).abs().max().item()), OP26_E2E_ORACLE_TOL)

            # Random U(r) beam rotation must preserve block density and packed features
            z = torch.complex(torch.randn((rank, rank)), torch.randn((rank, rank)))
            q_mat, _ = torch.linalg.qr(z)
            u_re, u_im = q_mat.real, q_mat.imag
            re, im = psi[..., :d_model], psi[..., d_model:]
            rot_re = torch.einsum("ar,btrd->btad", u_re, re) - torch.einsum("ar,btrd->btad", u_im, im)
            rot_im = torch.einsum("ar,btrd->btad", u_re, im) + torch.einsum("ar,btrd->btad", u_im, re)
            psi_rot = torch.cat((rot_re, rot_im), dim=-1)
            rho_rr, rho_ri = bach_traceless_block_oracle(psi_rot, packet_dim=packet_dim)
            packed_rot = pack_hermitian_isometric_with_masks(rho_rr, rho_ri, pack_re, pack_im_t)
            self.assertLessEqual(float((packed - packed_rot).abs().max().item()), OP26_E2E_GAUGE_TOL)

    def test_tier4_stage1_validator_component_sum_and_mfu_formula(self) -> None:
        s1_op25 = REPO_ROOT / ".cache" / "live_logs" / "op25_s1_pure_quantum_r2_compiled_ckpt2_mb8_results.json"
        if s1_op25.is_file():
            out_op25 = validate_stage1_results(s1_op25, root=REPO_ROOT, require_option26_breakdown=False)
            self.assertTrue(out_op25.passed, msg=str(out_op25.violations))

        with tempfile.TemporaryDirectory() as tmp:
            tps = 23000.0
            gf = 1.782473
            ach_tf = round(tps * gf / 1000.0, 3)
            mfu = round(100.0 * ach_tf / RTX3090_PEAK_BF16_TFLOPS, 3)
            step_ms = 1000.0 * 16384.0 / tps
            comp_ms = {
                "embed": 0.03 * step_ms,
                "deltanet": 0.25 * step_ms,
                "traceless_attn": 0.12 * step_ms,
                "borngated_mlp": 0.20 * step_ms,
                "highway_split_merge": 0.05 * step_ms,
                "readout": 0.28 * step_ms,
                "optimizer": 0.07 * step_ms,
            }
            summary_ok = {
                "num_steps": 50,
                "oom": False,
                "use_grad_checkpoint": False,
                "total_graph_breaks": 0,
                "graph_breaks": {"block_0_kraus": {"graph_break_count": 0}, "block_3_attn": {"graph_break_count": 0}},
                "max_frob_err_init": 2.0e-4,
                "max_frob_err_post": 3.0e-4,
                "max_frob_err_post_fresh": 3.0e-4,
                "nan_inf_grads": 0,
                "nan_inf_losses": 0,
                "skipped_steps": 0,
                "steady_tok_per_s": tps,
                "analytical_gf_per_tok": gf,
                "achieved_tflops_3xfwd": ach_tf,
                "mfu_71_0_3xfwd_pct": mfu,
                "step_ms_mean": round(step_ms, 3),
                "peak_vram_gib": 13.1,
                "component_ms": comp_ms,
            }
            p_s1 = _write_temp_logger_run(
                Path(tmp),
                "op26_s1_synth",
                "micro_verification",
                summary_ok,
                [{"step": 50, "val_ce": 4.4, "tok_per_s": tps}],
            )
            res_ok = validate_stage1_results(p_s1, root=REPO_ROOT, require_option26_breakdown=True)
            self.assertTrue(res_ok.passed, msg=str(res_ok.violations))
            self.assertTrue(res_ok.metrics["meets_20k_target"])
            self.assertTrue(res_ok.metrics["readout_exceeds_15pct"])

            bad = json.loads(p_s1.read_text(encoding="utf-8"))
            bad["component_ms"]["readout"] = 0.01 * step_ms
            bad["mfu_71_0_3xfwd_pct"] = 99.9
            p_s1.write_text(json.dumps(bad, indent=2), encoding="utf-8")
            res_bad = validate_stage1_results(p_s1, root=REPO_ROOT, require_option26_breakdown=True)
            self.assertFalse(res_bad.passed)
            self.assertTrue(any("Component sum consistency" in v for v in res_bad.violations))
            self.assertTrue(any("mfu_71_0_3xfwd_pct mismatch" in v for v in res_bad.violations))

    def test_tier4_phase1_and_stage3_validators_and_cpu_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            eff_blk = _sample_effrank_block()
            p1_evals = [
                {"step": 0, "val_ce": 10.8, "tok_per_s": 0.0, "s_tilde_mean": 0.01, "s_tilde_max": 0.25, "attn_zero_pct": 0.0, **eff_blk},
                {"step": 100, "val_ce": 6.4, "tok_per_s": 12000.0, "s_tilde_mean": 0.02, "s_tilde_max": 0.31, "attn_zero_pct": 0.0},
                {"step": 500, "val_ce": 5.6, "tok_per_s": 12100.0, "s_tilde_mean": 0.03, "s_tilde_max": 0.42, "attn_zero_pct": 0.0},
                {"step": 611, "val_ce": 5.45, "tok_per_s": 12100.0, "eval_scope": "screening_65k_ema_final", "ema_val_ce": 5.41, **eff_blk},
            ]
            p1_path = _write_temp_logger_run(
                tmp_p,
                "op26_p1_synth",
                "fineweb_speedrun",
                {"num_steps": 611, "final_rep64k_ce": 5.45, "diagnostics": eff_blk},
                p1_evals,
            )
            p1_out = validate_phase1_results(p1_path, root=REPO_ROOT)
            self.assertTrue(p1_out.passed, msg=str(p1_out.violations))
            self.assertTrue(p1_out.metrics["improves_over_op25_10m"])

            s3_evals = [
                {"step": 0, "val_ce": 10.8, "eval_scope": "screening_65k", "tok_per_s": 0.0},
                {"step": 3052, "val_ce": 4.35, "eval_scope": "screening_65k", "tok_per_s": 22500.0},
            ]
            s3_summary = {
                "num_steps": 3052,
                "zero_data_peek_verified": True,
                "steady_tok_per_s": 22500.0,
                "mfu_71_0_3xfwd_pct": 56.5,
                "peak_vram_gib": 13.2,
                "param_counts": {"active_trunk_params": 66_159_692},
                "diagnostics": eff_blk,
                "official_10m_milestones": [
                    {"step": 3052, "val_ce": 4.38, "tag": "tok50M"},
                    {"step": 3052, "val_ce": 4.29, "tag": "tok50M_ema"},
                ],
            }
            s3_path = _write_temp_logger_run(tmp_p, "op26_s3_synth", "fineweb_speedrun", s3_summary, s3_evals)
            s3_out = validate_stage3_results(s3_path, root=REPO_ROOT)
            self.assertTrue(s3_out.passed, msg=str(s3_out.violations))

            s3_bad = json.loads(s3_path.read_text(encoding="utf-8"))
            s3_bad["zero_data_peek_verified"] = False
            s3_path.write_text(json.dumps(s3_bad, indent=2), encoding="utf-8")
            self.assertFalse(validate_stage3_results(s3_path, root=REPO_ROOT).passed)

        # CPU dry-run on Option 2.5 scripts + any discovered Option 2.6 files
        dry_files = ["scripts/run_option25_stage1_bench.py", "scripts/run_option25_stage3_fineweb.py"]
        for p in discover_option26_python_files(REPO_ROOT):
            dry_files.append(str(p.relative_to(REPO_ROOT)))
        rep = run_verify(
            files=dry_files,
            phase1_results=[],
            stage1_results=[],
            stage3_results=[],
            allow_missing_artifacts=True,
            run_gpu=False,
            root=REPO_ROOT,
        )
        self.assertTrue(rep["overall_pass"], msg=json.dumps(rep, indent=2))

        if os.environ.get("OPTION26_E2E_RUN_GPU") == "1":
            gpu_out = run_gpu_e2e_suite()
            self.assertTrue(gpu_out.passed, msg=str(gpu_out.violations))


if __name__ == "__main__":
    unittest.main()
