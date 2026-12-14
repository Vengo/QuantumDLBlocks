#!/usr/bin/env python3
"""CPU Unit Tests for M4 Stage 3 FineWeb Comparison Script (`scripts/run_option25_stage3_fineweb.py`)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    FINEWEB_HEADER_INT32_COUNT,
    FINEWEB_MAGIC_HEADER,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
)
from qdlblocks.models.option25_purified_highway_gpt import (  # noqa: E402
    Option25PurifiedHighwayConfig,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    Wave110CudaModelConfig,
    Wave110CudaReadoutConfig,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import Wave112CudaModelConfig  # noqa: E402
from qdlblocks.models.wave114_cuda_quantum_gpt import (  # noqa: E402
    Wave114CudaModelConfig,
    Wave114CudaQuantumGPT,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    Wave110CudaOptimConfig,
    partition_wave110_cuda_params,
)
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import (  # noqa: E402
    Wave114JaxModelConfig,
    init_wave114_jax_params,
    partition_wave114_jax_params,
)
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    Option25ArmAdapter,
    PureKetArmAdapter,
    S3_MIN_LR_RATIO,
    S3_SEQ_LEN,
    Stage3RunConfig,
    build_arg_parser,
    build_config_from_args,
    build_wave114_cuda_optimizer,
    compute_option25_analytical_gf_per_tok,
    compute_pureket_beta_mult,
    compute_warmup_stable_lr_mult,
    parse_wall_clock_checkpoints,
    resolve_stage3_adapter,
)


def _write_synthetic_fineweb_shard(path: Path, n_tokens: int = 8192) -> Path:
    """Write a valid synthetic FineWeb `.bin` shard with 256-int32 header and uint16 tokens."""
    header = np.zeros((FINEWEB_HEADER_INT32_COUNT,), dtype=np.int32)
    header[0] = FINEWEB_MAGIC_HEADER
    header[1] = 1
    header[2] = int(n_tokens)
    tokens = np.arange(n_tokens, dtype=np.uint16) % 50000
    tokens[0] = 50256
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.tobytes())
    return path


class TestOption25Stage3FinewebUnit(unittest.TestCase):
    """Deterministic CPU unit tests for Stage 3 LR schedule, Wave 114 parity, Spy, and Config."""

    def test_warmup_stable_lr_mult_ramp_and_strict_plateau(self) -> None:
        total_steps = 3052
        warmup_steps = 61
        self.assertAlmostEqual(compute_warmup_stable_lr_mult(0, total_steps, warmup_steps), S3_MIN_LR_RATIO, places=7)
        self.assertAlmostEqual(compute_warmup_stable_lr_mult(1, total_steps, warmup_steps), S3_MIN_LR_RATIO, places=7)
        mid_lr = compute_warmup_stable_lr_mult(30, total_steps, warmup_steps)
        self.assertAlmostEqual(mid_lr, 30.0 / 61.0, places=7)
        self.assertAlmostEqual(compute_warmup_stable_lr_mult(61, total_steps, warmup_steps), 1.0, places=7)
        for s in (62, 500, 1526, 3051, 3052, 5000, 10000):
            self.assertEqual(compute_warmup_stable_lr_mult(s, total_steps, warmup_steps), 1.0)
        self.assertEqual(compute_pureket_beta_mult(0), 0.0)
        self.assertAlmostEqual(compute_pureket_beta_mult(9_830_400), 0.5, places=6)
        self.assertEqual(compute_pureket_beta_mult(13_107_200), 1.0)

    def test_wave114_15param_optimizer_bucket_parity_cpu(self) -> None:
        w110_cfg = Wave110CudaModelConfig(
            d_c=512,
            n_heads=8,
            num_layers=6,
            mlp_expansion=4.0,
            bfloat16_weights=False,
            skip_mode="su2_cayley",
            mtp_weight=0.20,
            use_triton_attn=False,
            readout_cfg=Wave110CudaReadoutConfig(d_model_ri=1024, tail_dim=512),
        )
        w114_cfg = Wave114CudaModelConfig(
            base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode="none", wy_mode="damped"),
            gate_mode="damped",
        )
        m114 = Wave114CudaQuantumGPT(w114_cfg)

        j109_cfg = Wave109JaxModelConfig(
            d_c=512,
            n_heads=8,
            num_layers=6,
            mlp_expansion=4.0,
            bfloat16_weights=False,
            attn_cfg=Wave109BornAttnConfig(use_pallas=False),
            readout_cfg=Wave109JaxReadoutConfig(d_model_ri=1024, tail_dim=512),
        )
        j114_cfg = Wave114JaxModelConfig(
            base=Wave112JaxModelConfig(
                base=Wave110JaxModelConfig(base=j109_cfg, skip_mode="su2_cayley", mtp_weight=0.20),
                entangler_mode="none",
                wy_mode="damped",
            ),
            gate_mode="damped",
        )
        jp = init_wave114_jax_params(j114_cfg, seed=1337)
        b_jax = partition_wave114_jax_params(jp, wy_mode="damped", gate_mode="damped")

        raw_cuda_buckets = partition_wave110_cuda_params(m114)
        pre_diffs = [k for k in sorted(b_jax) if raw_cuda_buckets.get(k) != b_jax[k]]
        self.assertEqual(len(pre_diffs), 15)

        opt = build_wave114_cuda_optimizer(
            m114,
            d_c=512,
            opt_cfg=Wave110CudaOptimConfig(muon_lr=0.01, adam_lr=3.0e-4, beta_lr=0.01),
            gate_mode="damped",
        )
        post_diffs = [(k, opt.buckets.get(k), b_jax[k]) for k in sorted(b_jax) if opt.buckets.get(k) != b_jax[k]]
        self.assertEqual(post_diffs, [])
        self.assertEqual(opt.buckets["read_in.fat_readin.smear_gate.weight"], "scalar")
        self.assertEqual(opt.buckets["psi0_highway.theta_x0"], "head_root")
        self.assertIn("psi0_highway.theta_x0", opt._adam_by_bkt["head_root"])
        self.assertNotIn("psi0_highway.theta_x0", opt._adam_by_bkt.get("scalar", []))
        for idx in range(6):
            for suf in ("attn_gate.weight", "ve_gate.weight"):
                k = f"blocks.{idx}.{suf}"
                self.assertEqual(opt.buckets[k], "real_muon")
                self.assertIn(k, opt._real_muon)
                self.assertIn(k, opt.muon_buf)
                self.assertNotIn(k, opt.adam_m)
                self.assertNotIn(k, opt.adam_v)
        for idx in (3, 5):
            k = f"blocks.{idx}.compact_wy.alpha_gate_proj.weight"
            self.assertEqual(opt.buckets[k], "real_muon")
            self.assertIn(k, opt._real_muon)
            self.assertIn(k, opt.muon_buf)

    def test_training_shard_read_spy_blocks_train_and_allows_step0_val(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = Path(tmp_dir)
            fake_train = _write_synthetic_fineweb_shard(tmp_p / "fineweb_train_000001.bin", n_tokens=8192)
            fake_val = _write_synthetic_fineweb_shard(tmp_p / "fineweb_val_000000.bin", n_tokens=8192)

            with _TrainingShardReadSpy() as spy_bad:
                _ = fake_train.read_bytes()[:16]
                _ = BOSAlignedMultiShardStreamer(shard_paths=(fake_train,), max_streams=2)
            self.assertTrue(any("fineweb_train_000001.bin" in v for v in spy_bad.violations))
            self.assertIn("BOSAlignedMultiShardStreamer.__init__", spy_bad.violations)

            with _TrainingShardReadSpy() as spy_ok:
                raw_hdr = np.fromfile(fake_val, dtype=np.int32, count=FINEWEB_HEADER_INT32_COUNT)
                self.assertEqual(int(raw_hdr[0]), FINEWEB_MAGIC_HEADER)
                if DEFAULT_FINEWEB_VAL_PATH.is_file():
                    x_p, y_p = load_representative_shard0_64k_eval_pack(
                        seq_len=S3_SEQ_LEN, cache_dir=DEFAULT_FINEWEB_VAL_PATH.parent
                    )
                    self.assertEqual(tuple(x_p.shape), (32, S3_SEQ_LEN))
                    self.assertEqual(tuple(y_p.shape), (32, S3_SEQ_LEN))
            self.assertEqual(spy_ok.violations, [])

    def test_stage3_config_validation_adapters_and_analytical_flops(self) -> None:
        args = build_arg_parser().parse_args([])
        cfg = build_config_from_args(args)
        self.assertEqual(cfg.arch, "option25")
        self.assertEqual(cfg.seq_len, 2048)
        self.assertEqual(cfg.micro_batch_size, 8)
        self.assertEqual(cfg.grad_accum, 1)
        self.assertEqual(cfg.grad_checkpoint_every, 2)
        self.assertEqual(cfg.readout_slice_tokens, 1024)
        self.assertTrue(cfg.step0_official_10m)
        self.assertEqual(cfg.total_steps(), 3052)
        self.assertEqual(cfg.warmup_steps(), 61)
        self.assertEqual(cfg.resolved_muon_lr(), 0.015)

        self.assertIsInstance(resolve_stage3_adapter("option25"), Option25ArmAdapter)
        self.assertIsInstance(resolve_stage3_adapter("wave114_pure_ket"), PureKetArmAdapter)
        self.assertIsInstance(resolve_stage3_adapter("wave110_pure_ket"), PureKetArmAdapter)
        with self.assertRaises(ValueError):
            resolve_stage3_adapter("unknown_arch")

        self.assertEqual(parse_wall_clock_checkpoints("1800, 1200s, 1500, 1200"), (1200.0, 1500.0, 1800.0))

        op25_cfg = Option25PurifiedHighwayConfig(rank=2, max_seq_len=2048)
        gf_tok = compute_option25_analytical_gf_per_tok(op25_cfg, 2048)
        self.assertGreater(gf_tok, 2.25)
        self.assertLess(gf_tok, 2.35)

        with self.assertRaises(ValueError):
            Stage3RunConfig(arch="invalid_arch")
        with self.assertRaises(ValueError):
            Stage3RunConfig(rank=3)
        with self.assertRaises(ValueError):
            Stage3RunConfig(seq_len=8)
        with self.assertRaises(ValueError):
            Stage3RunConfig(grad_checkpoint_every=0)
        with self.assertRaises(ValueError):
            Stage3RunConfig(continue_to_wall_s=-1.0)


if __name__ == "__main__":
    unittest.main()
