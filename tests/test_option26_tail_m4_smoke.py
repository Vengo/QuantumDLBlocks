#!/usr/bin/env python3
"""CPU Smoke & Unit Tests for M4 `scripts/run_option26_tail_ablations.py`."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.layers.option26_diffuse_homodyne import Option26DiffuseHomodynePlusReadout  # noqa: E402
from qdlblocks.layers.option26_homodyne_plus import Option26R1HomodynePlusReadout  # noqa: E402
from scripts import run_option26_tail_ablations as tail_runner  # noqa: E402


class TestOption26TailM4Smoke(unittest.TestCase):
    """CPU-safe unit tests for CLI parsing, model wiring, `--require-250w`, telemetry, & compile hygiene."""

    def test_inductor_compile_threads_set_before_torch_import(self) -> None:
        self.assertEqual(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"), "2")
        src_path = REPO_ROOT / "scripts" / "run_option26_tail_ablations.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        env_line, torch_line = None, None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "TORCHINDUCTOR_COMPILE_THREADS":
                    env_line = node.lineno
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" and torch_line is None:
                        torch_line = node.lineno
        self.assertIsNotNone(env_line)
        self.assertIsNotNone(torch_line)
        assert env_line is not None and torch_line is not None
        self.assertLess(env_line, torch_line)

    def test_cli_parsing_defaults_and_overrides(self) -> None:
        args_def = tail_runner.parse_args(["--arm", "arm_a"])
        rcfg_def = tail_runner.build_tail_run_config(args_def)
        self.assertEqual(rcfg_def.arm, "arm_a")
        self.assertEqual(rcfg_def.rank, 2)
        self.assertEqual(rcfg_def.frame_k, 64)
        self.assertEqual(rcfg_def.r_diff, 32)
        self.assertAlmostEqual(rcfg_def.lambda_diff_min, 0.05)
        self.assertAlmostEqual(rcfg_def.lambda_diff_max, 0.35)
        self.assertAlmostEqual(rcfg_def.vac_proj_floor, 0.05)
        self.assertEqual(rcfg_def.ngram_rank, 128)
        self.assertEqual(rcfg_def.ngram_layers, (0, 1, 2))
        self.assertAlmostEqual(rcfg_def.ngram_lr, 9.0e-4)
        self.assertTrue(rcfg_def.separate_group_clip)
        self.assertEqual(rcfg_def.real_stiefel_retract, "qr")
        self.assertEqual(rcfg_def.grad_log_every, 100)
        self.assertEqual(rcfg_def.target_tokens, 50_000_000)
        self.assertEqual(rcfg_def.schedule, "flat")
        self.assertEqual(rcfg_def.slice_tokens, 2048)
        self.assertEqual(rcfg_def.calib_shard0_tokens, 1_048_576)
        self.assertFalse(rcfg_def.require_250w)
        self.assertEqual(rcfg_def.arm_b_readout, "2b_r1_homodyne_plus")

        args_ov = tail_runner.parse_args([
            "--arm", "combined", "--no-separate-group-clip", "--real-stiefel-retract", "ns3",
            "--ngram-layers", "0,1,2,4", "--continue-to-wall-s", "4000", "--schedule", "cosine_50pct",
            "--require-250w", "--json-out", "/tmp/tail_out.json",
        ])
        rcfg_ov = tail_runner.build_tail_run_config(args_ov)
        self.assertFalse(rcfg_ov.separate_group_clip)
        self.assertEqual(rcfg_ov.real_stiefel_retract, "ns3")
        self.assertEqual(rcfg_ov.ngram_layers, (0, 1, 2, 4))
        self.assertEqual(rcfg_ov.continue_to_wall_s, 4000.0)
        self.assertEqual(rcfg_ov.schedule, "cosine_50pct")
        self.assertTrue(rcfg_ov.require_250w)
        self.assertEqual(rcfg_ov.json_out, Path("/tmp/tail_out.json"))
        self.assertIn("diffuse", rcfg_ov.resolved_variant())
        self.assertIn("tngram", rcfg_ov.resolved_variant())

    def test_config_validation_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            tail_runner.parse_ngram_layers(" , ")
        with self.assertRaises(ValueError):
            tail_runner.TailRunConfig(arm="arm_a", lambda_diff_min=0.40, lambda_diff_max=0.20)
        with self.assertRaises(ValueError):
            tail_runner.TailRunConfig(arm="arm_b", vac_proj_floor=-0.01)
        with self.assertRaises(ValueError):
            tail_runner.TailRunConfig(arm="arm_a", frame_k=0)

    def test_build_tail_model_cfg_arms(self) -> None:
        cfg_a = tail_runner.build_tail_model_cfg(tail_runner.TailRunConfig(arm="arm_a"))
        self.assertEqual(cfg_a.frame_k, 64)
        self.assertEqual(cfg_a.readout_type, "diffuse_homodyne_plus")
        self.assertFalse(cfg_a.use_tngram)
        self.assertEqual(cfg_a.r_diff, 32)
        self.assertFalse(cfg_a.use_grad_checkpoint)
        self.assertEqual(cfg_a.mode, "pure_quantum")
        self.assertEqual(cfg_a.attn_ramp_power, 3)

        cfg_b = tail_runner.build_tail_model_cfg(tail_runner.TailRunConfig(arm="arm_b"))
        self.assertEqual(cfg_b.readout_type, "chunked_flat_born")
        self.assertTrue(cfg_b.use_tngram)
        self.assertEqual(cfg_b.ngram_rank, 128)
        self.assertEqual(cfg_b.ngram_layers, (0, 1, 2))

        cfg_c = tail_runner.build_tail_model_cfg(tail_runner.TailRunConfig(arm="combined"))
        self.assertEqual(cfg_c.readout_type, "diffuse_homodyne_plus")
        self.assertTrue(cfg_c.use_tngram)

    def test_build_tail_model_cpu_arms_and_extra_telemetry(self) -> None:
        cpu = torch.device("cpu")
        m_a = tail_runner.build_tail_model(tail_runner.TailRunConfig(arm="arm_a"), cpu)
        self.assertIsInstance(m_a.readout, Option26DiffuseHomodynePlusReadout)
        self.assertIsNone(m_a.tngram)
        self.assertEqual(tuple(m_a.embed.frame_re.shape), (64, 512))
        self.assertIs(m_a.readout._w_vocab_ref_box[0], m_a.embed)
        del m_a

        m_b = tail_runner.build_tail_model(tail_runner.TailRunConfig(arm="arm_b"), cpu)
        self.assertIsInstance(m_b.readout, Option26R1HomodynePlusReadout)
        self.assertIsNotNone(m_b.tngram)
        self.assertEqual(float(m_b.readout.compressor.h_ro_re.abs().max().item()), 0.0)
        del m_b

        m_c = tail_runner.build_tail_model(tail_runner.TailRunConfig(arm="combined"), cpu)
        self.assertIsInstance(m_c.readout, Option26DiffuseHomodynePlusReadout)
        self.assertIsNotNone(m_c.tngram)
        idx = torch.randint(0, 50257, (1, 8), dtype=torch.long)
        idx[:, 0] = 50256
        tgt = torch.randint(0, 50257, (1, 8), dtype=torch.long)
        extra = tail_runner._collect_tail_extra_telemetry(m_c, idx, tgt, refresh_diffuse=True)
        self.assertIn("diffuse_telemetry", extra)
        self.assertIn("ngram_telemetry", extra)
        dt = extra["diffuse_telemetry"]
        self.assertGreaterEqual(dt["lambda_diff_min"], 0.05 - 1e-6)
        self.assertLessEqual(dt["lambda_diff_max"], 0.35 + 1e-6)
        self.assertGreaterEqual(dt["vac_proj_min"], 0.05 - 1e-6)
        ng = extra["ngram_telemetry"]
        self.assertEqual(set(ng.keys()), {"layer_0", "layer_1", "layer_2"})
        for stats in ng.values():
            self.assertIn("gate_mean", stats)
            self.assertIn("gate_token_var", stats)
            self.assertIn("gate_channel_std", stats)
        line = tail_runner._format_tail_extra_line("smoke_combined", extra)
        self.assertIn("[smoke_combined][TAIL]", line)
        self.assertIn("lam=[", line)
        self.assertIn("tngram=[", line)

    def test_enforce_power_cap_guard(self) -> None:
        cuda0 = torch.device("cuda:0")
        with patch.object(tail_runner, "query_gpu_power_limit_w", return_value=420.0):
            with self.assertRaises(RuntimeError):
                tail_runner._enforce_power_cap(cuda0, require_250w=True)
            self.assertEqual(tail_runner._enforce_power_cap(cuda0, require_250w=False), 420.0)
        with patch.object(tail_runner, "query_gpu_power_limit_w", return_value=None):
            with self.assertRaises(RuntimeError):
                tail_runner._enforce_power_cap(cuda0, require_250w=True)
        with patch.object(tail_runner, "query_gpu_power_limit_w", return_value=250.0):
            self.assertEqual(tail_runner._enforce_power_cap(cuda0, require_250w=True), 250.0)

    def test_zero_duplicate_compile_and_safe_grad_balance(self) -> None:
        src_path = REPO_ROOT / "scripts" / "run_option26_tail_ablations.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        compile_calls_by_fn: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                cnt = sum(
                    1
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "enable_compiled_blocks"
                )
                compile_calls_by_fn[node.name] = cnt
        self.assertEqual(compile_calls_by_fn.get("run_tail_ablation_or_race", 0), 0)
        self.assertEqual(compile_calls_by_fn.get("run_stage1_check", 0), 0)
        self.assertLessEqual(compile_calls_by_fn.get("_run_stage1_step0", 0), 1)

        gb_nan = tail_runner._extract_grad_balance({"grad_norm_backbone": float("nan"), "grad_norm_ratio_alert": True})
        self.assertIsNone(gb_nan["grad_norm_backbone"])
        self.assertTrue(gb_nan["grad_norm_ratio_alert"])


if __name__ == "__main__":
    unittest.main()
