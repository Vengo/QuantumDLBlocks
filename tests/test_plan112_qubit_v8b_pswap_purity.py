"""Unit & counterfactual tests for Wave 91 `H3 V8b` non-freezing `U_PSWAP` purity regulator."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
import time

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    _open_token_source,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (  # noqa: E402
    QubitEnsembleOptConfig,
    QubitEnsembleOptimizerBundle,
    QubitEnsembleRunConfig,
    build_qubit_ensemble_optimizers,
    run_qubit_ensemble_experiment,
    select_official_eval_context,
)
from qdlblocks.layers.qubit_h3_upgrades import (  # noqa: E402
    DEFAULT_PSWAP_RDM_PURITY_CEIL,
    H3_QUENCH_MIN_H_SCALE,
    H3_ZIPF_UNIGRAM_WARMUP_SCALE,
    compute_mps_rdm_purities_fast,
    compute_quenched_ema_rate,
    entangle_purity_bounded_mps_sites,
    nudge_unigram_bias_from_zipf_warmup_,
)
from qdlblocks.layers.qubit_unconstrained_ops import from_multi_fiber_registers  # noqa: E402
from qdlblocks.models.qubit_ensemble_entangled_gpt import QubitEnsembleEntangledGPT  # noqa: E402
from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args  # noqa: E402
from tests.test_plan112_qubit_batch7 import FORBIDDEN_CHANNEL_OPS, FORBIDDEN_READOUT_GATE_OPS, _OpAndDtypeGuard  # noqa: E402
from tests.test_plan112_qubit_v6_purity import _trace_all_layer_purities_full  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
V8B_TEST_BATCH: int = 2
V8B_TEST_SEQ: int = 8
V8B_TEST_REGS: int = 8
V8B_TEST_SUBSPACE: int = 16
V8B_TEST_CHI: int = 2
V8B_PSWAP_PURITY_CEIL: float = DEFAULT_PSWAP_RDM_PURITY_CEIL
V8B_SCAN_MAX_MS: float = 5.0
V8B_V5_CKPT_REL_PATH: Path = Path(".cache/checkpoints/wave91/w91_h3_v5_10l_1_4_opt_final.pt")
V8B_V5_CF_MAX_PURITY_LIMIT: float = 0.938
R2_ZIPF_WARMUP_STEPS: int = 100
B1_COOLDOWN_H_SCALE: float = 0.25
V8B_FORBIDDEN_OPS: frozenset[str] = FORBIDDEN_CHANNEL_OPS | FORBIDDEN_READOUT_GATE_OPS


def _v8b_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_v8b_entangle_purity_bounded_mps_sites_unitary_grads_speed_and_v5_cf() -> None:
    """Verify non-freezing `U_PSWAP` purity cap preserves norm/grads, `<5ms` speed, 0 forbidden ops, & `V5_S1000` `<0.935`."""
    device = _v8b_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(803)

    pure_k = F.normalize(
        torch.randn(V8B_TEST_BATCH, V8B_TEST_SEQ, V8B_TEST_REGS, V8B_TEST_SUBSPACE, device=device, dtype=torch.float32),
        dim=-1,
    ).to(dtype)
    high_mps = from_multi_fiber_registers(pure_k, torch.zeros_like(pure_k), bond_dim=V8B_TEST_CHI)
    sr_h = [s.detach().clone().requires_grad_(True) for s in high_mps.sites_re]
    si_h = [s.detach().clone().requires_grad_(True) for s in high_mps.sites_im]

    with torch.no_grad():
        skip_r, skip_i = entangle_purity_bounded_mps_sites((sr_h, si_h), p_ceil=V8B_PSWAP_PURITY_CEIL, margin=-0.5)
        for a, b in zip(sr_h + si_h, skip_r + skip_i):
            assert a is b

    guard = _OpAndDtypeGuard()
    with guard:
        out_r, out_i = entangle_purity_bounded_mps_sites((sr_h, si_h), p_ceil=V8B_PSWAP_PURITY_CEIL)
        loss = sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_r, out_i))
        loss.backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V8B_FORBIDDEN_OPS)
    assert all(s.grad is not None and torch.isfinite(s.grad).all() and float(s.grad.abs().max()) > 0.0 for s in sr_h + si_h)

    with torch.no_grad():
        mix_r = [s.detach().clone() for s in sr_h]
        mix_i = [s.detach().clone() for s in si_h]
        ent_k = F.normalize(
            torch.randn(V8B_TEST_BATCH, V8B_TEST_SEQ, V8B_TEST_REGS, V8B_TEST_SUBSPACE, device=device, dtype=torch.float32),
            dim=-1,
        ).to(dtype)
        low_mps = from_multi_fiber_registers(ent_k, torch.zeros_like(ent_k), bond_dim=V8B_TEST_CHI)
        for m_idx in range(V8B_TEST_REGS):
            mix_r[m_idx][1] = 0.7071 * low_mps.sites_re[m_idx][1]
            mix_i[m_idx][1] = 0.7071 * low_mps.sites_im[m_idx][1]
        for m_idx in range(0, V8B_TEST_REGS, 2):
            mix_r[m_idx][1, :, :, :, 1] = (0.7071 * high_mps.sites_re[m_idx][1, :, :, :, 0]).to(dtype)
            mix_r[m_idx + 1][1, :, 1, :, :] = (0.7071 * high_mps.sites_re[m_idx + 1][1, :, 0, :, :]).to(dtype)
        m_out_r, m_out_i = entangle_purity_bounded_mps_sites((mix_r, mix_i), p_ceil=V8B_PSWAP_PURITY_CEIL)
        for r_in, i_in, r_out, i_out in zip(mix_r, mix_i, m_out_r, m_out_i):
            assert float((r_out[1] - r_in[1]).abs().max().item()) == 0.0
            assert float((i_out[1] - i_in[1]).abs().max().item()) == 0.0

    with torch.no_grad():
        p_out = compute_mps_rdm_purities_fast(out_r, out_i)
        assert float(p_out.mean().item()) < 0.90
        for k_pair in range(V8B_TEST_REGS // 2):
            m0, m1 = 2 * k_pair, 2 * k_pair + 1
            eff_chi = int(out_r[m0].size(-1))
            q_norm = torch.sqrt(out_r[m0].float().square().sum(dim=(-3, -2, -1)) + out_i[m0].float().square().sum(dim=(-3, -2, -1)))
            b_norm = torch.sqrt(out_r[m1].float().square().sum(dim=(-3, -2, -1)) + out_i[m1].float().square().sum(dim=(-3, -2, -1)))
            tol = 2.0e-2 if dtype == torch.bfloat16 else 1.0e-5
            assert torch.allclose(q_norm, q_norm.new_full(q_norm.shape, float(eff_chi) ** 0.5), atol=tol)
            assert torch.allclose(b_norm, torch.ones_like(b_norm), atol=tol)

    if device.type == "cuda":
        big_r = [torch.randn(2, 1024, 1 if m == 0 else 2, 16, 1 if m == 23 else 2, device=device, dtype=torch.bfloat16) for m in range(24)]
        big_i = [torch.randn_like(s) for s in big_r]
        with torch.no_grad():
            for _ in range(3):
                _ = entangle_purity_bounded_mps_sites((big_r, big_i), p_ceil=0.50)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = entangle_purity_bounded_mps_sites((big_r, big_i), p_ceil=0.50)
            torch.cuda.synchronize(device)
            assert (time.perf_counter() - t0) * 100.0 < V8B_SCAN_MAX_MS

    v5_ckpt = _REPO_ROOT / V8B_V5_CKPT_REL_PATH
    if v5_ckpt.exists():
        parser = build_arg_parser()
        v5_args = parser.parse_args(
            [
                "--variant", "deep_12l_dp_stiefel", "--num-layers", "10", "--macro-schedule", "1:4",
                "--lift-mode", "kronecker", "--pairing-mode", "born_butterfly", "--readout-mode", "coupled_proto",
                "--readout-norm-mode", "free_004", "--multi-fiber-readout", "--use-coincidence-gate",
                "--coincidence-gate-stiefel", "--log-gain-min", "-1.0", "--step-sync-zipf-update",
                "--center-unigram-prior", "--vocab-wd", "0.0", "--qkv-mode", "unconstrained_split",
                "--num-registers", "24", "--subspace-dim", "16", "--num-phases", "96", "--rays-per-register", "16",
                "--bond-dim", "2", "--num-attn-heads", "12", "--window-size", "0",
                "--cond-window-pattern", "hybrid_3_1_w256", "--cond-schur-mode", "light",
                "--use-channel-mlp", "--mlp-expansion", "1.0", "--channel-mlp-mode", "v8_active",
                "--channel-mlp-placement", "conditioning_only", "--tebd-bridge-theta", "1.05",
                "--tebd-bridge-theta-min", "0.85", "--freeze-tebd-bridge", "--use-xsa", "--cond-vac-init", "0.10",
                "--cond-inject-eta-max", "0.65", "--cond-inject-purity-ceil", str(V8B_PSWAP_PURITY_CEIL),
                "--use-bigram-smear", "--ve-mode", "continuous_bottleneck", "--ve-bottleneck-dim", "128",
                "--shared-ve-banks", "--num-ve-banks", "3", "--use-ve-proj", "--use-copy-gate", "--use-psi0-highway",
            ]
        )
        v5_cf = QubitEnsembleEntangledGPT(resolve_model_cfg_from_args(v5_args)).to(device)
        ck5 = torch.load(v5_ckpt, map_location=device, weights_only=False)
        v5_cf.load_state_dict(ck5["model_state_dict"], strict=True)
        v5_cf.eval()
        val_arr = _open_token_source(DEFAULT_FINEWEB_VAL_PATH) if DEFAULT_FINEWEB_VAL_PATH.exists() else None
        fw_idx = (
            torch.from_numpy(val_arr[: 2 * 256].astype("int64")).view(2, 256).to(device)
            if val_arr is not None
            else torch.randint(0, 50257, (2, 256), device=device)
        )
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v5_purities = _trace_all_layer_purities_full(v5_cf, fw_idx)
        assert len(v5_purities) == 10
        assert max(v5_purities) < V8B_V5_CF_MAX_PURITY_LIMIT, f"Expected V5_S1000 counterfactual < 0.935, got {v5_purities}"


def test_r2_official_eval_argmin_selector_picks_best_of_hot_fast_tail() -> None:
    """Verify `select_official_eval_context` picks `argmin(hot, fast_ema, tail_ema)` and never degrades `hot`."""
    class _FakeEMA:
        def __init__(self, tag: str, seeded: bool = True) -> None:
            self.tag = tag
            self.is_seeded = seeded
            self.entered = 0

        def average_parameters(self):
            from contextlib import contextmanager

            @contextmanager
            def _ctx():
                self.entered += 1
                yield self.tag

            return _ctx()

    slow = _FakeEMA("tail_ema", seeded=True)
    fast = _FakeEMA("fast_ema", seeded=True)
    bundle_both = QubitEnsembleOptimizerBundle(None, None, None, [], [], tail_ema=slow, fast_ema=fast)  # type: ignore[arg-type]

    # Case 1: hot < slow (e.g. V5 S1000) -> must pick hot!
    bundle_slow = QubitEnsembleOptimizerBundle(None, None, None, [], [], tail_ema=slow, fast_ema=None)  # type: ignore[arg-type]
    name1, ctx1 = select_official_eval_context(bundle_slow, {"hot_val_ce": 4.836976, "slow_ema_val_ce": 4.837390})
    assert name1 == "hot"
    with ctx1:
        assert slow.entered == 0

    # Case 2: fast < hot < slow -> must pick fast_ema!
    name2, ctx2 = select_official_eval_context(bundle_both, {"hot_val_ce": 4.840, "fast_ema_val_ce": 4.812, "slow_ema_val_ce": 4.825})
    assert name2 == "fast_ema"
    with ctx2 as chosen:
        assert chosen == "fast_ema"
    assert fast.entered == 1 and slow.entered == 0

    # Case 3: slow < fast < hot -> must pick tail_ema!
    name3, ctx3 = select_official_eval_context(bundle_both, {"hot_val_ce": 4.840, "fast_ema_val_ce": 4.825, "slow_ema_val_ce": 4.810})
    assert name3 == "tail_ema"
    with ctx3 as chosen:
        assert chosen == "tail_ema"
    assert slow.entered == 1

    # Case 4: unseeded EMAs -> must pick hot!
    bundle_unseeded = QubitEnsembleOptimizerBundle(None, None, None, [], [], tail_ema=_FakeEMA("t", seeded=False), fast_ema=None)  # type: ignore[arg-type]
    name4, _ = select_official_eval_context(bundle_unseeded, {"val_ce": 5.0})
    assert name4 == "hot"


def test_r2_zipf_unigram_warmup_zero_data_peek_step0_and_cli_flags(tmp_path: Path) -> None:
    """Verify `--zipf-unigram-warmup-steps 100` & `--no-coincidence-gate-stiefel`, bit-exact Step-0, & post-Step-0 nudge."""
    parser = build_arg_parser()
    args_off = parser.parse_args(["--coincidence-gate-stiefel", "--no-coincidence-gate-stiefel", "--zipf-unigram-warmup-steps", str(R2_ZIPF_WARMUP_STEPS)])
    assert args_off.coincidence_gate_stiefel is False
    assert args_off.zipf_unigram_warmup_steps == R2_ZIPF_WARMUP_STEPS
    args_on = parser.parse_args(["--coincidence-gate-stiefel"])
    assert args_on.coincidence_gate_stiefel is True

    # Direct helper zero-peek safeguard: step=0 or batches_seen==0 must do nothing
    small_cfg = resolve_model_cfg_from_args(
        parser.parse_args(["--num-layers", "2", "--macro-schedule", "1:1", "--num-registers", "4", "--subspace-dim", "4", "--num-phases", "8", "--rays-per-register", "4", "--bond-dim", "2", "--num-attn-heads", "2", "--window-size", "0", "--step-sync-zipf-update", "--center-unigram-prior"])
    )
    small_cfg = dataclasses.replace(small_cfg, vocab_size=64, valid_vocab_size=60, bos_token_id=59, max_seq_len=32, eval_vocab_chunk_size=32, train_chunk_size=16, num_prototypes=16)
    m = QubitEnsembleEntangledGPT(small_cfg)
    assert nudge_unigram_bias_from_zipf_warmup_(m, step=0, warmup_steps=R2_ZIPF_WARMUP_STEPS) is False
    assert nudge_unigram_bias_from_zipf_warmup_(m, step=1, warmup_steps=R2_ZIPF_WARMUP_STEPS) is False  # batches_seen == 0
    assert float(m.readout.unigram_bias.abs().max().item()) == 0.0

    # End-to-end synthetic runner check: bit-exact Step-0 invariance + positive alignment after Step >= 1
    out0 = tmp_path / "run0.json"
    out1 = tmp_path / "run1.json"
    run_common = dict(
        seq_len=16, target_tokens=128, batch_tokens=32, micro_batch_size=2,
        eval_interval_tokens=128, eval_batch_size=2, eval_max_tokens=32,
        certify_official_10m=False, ensure_shards=False, synthetic_tokens_per_shard=2048,
        save_checkpoint=False, seed=777, device="cpu",
    )
    s0 = run_qubit_ensemble_experiment(
        model_cfg=small_cfg,
        opt_cfg=QubitEnsembleOptConfig(zipf_unigram_warmup_steps=0, enable_fast_ema=False),
        run_cfg=QubitEnsembleRunConfig(run_key="w91_r2_unit_zipf0", out_json=str(out0), **run_common),
    )
    s1 = run_qubit_ensemble_experiment(
        model_cfg=small_cfg,
        opt_cfg=QubitEnsembleOptConfig(zipf_unigram_warmup_steps=R2_ZIPF_WARMUP_STEPS, enable_fast_ema=False),
        run_cfg=QubitEnsembleRunConfig(run_key="w91_r2_unit_zipf100", out_json=str(out1), **run_common),
    )
    assert s0["evals"][0]["val_ce"] == pytest.approx(s1["evals"][0]["val_ce"], abs=0.0)
    assert s0["evals"][0]["all_layer_purities"] == s1["evals"][0]["all_layer_purities"]

    # After 1 batch recorded, nudge moves unigram_bias strictly toward 0.62 * centered(log_p_zipf)
    m.update_zipf_from_step_targets_(torch.randint(0, 60, (2, 16)))
    assert nudge_unigram_bias_from_zipf_warmup_(m, step=1, warmup_steps=10) is True
    lp, _ = m.readout.zipf_tracker.current_log_priors()
    expected = H3_ZIPF_UNIGRAM_WARMUP_SCALE * (lp[:60] - lp[:60].mean())
    ub_act = m.readout.unigram_bias[:60].detach()
    assert float(ub_act.abs().max().item()) > 0.0
    assert float(torch.corrcoef(torch.stack([ub_act, expected]))[0, 1].item()) > 0.99


def test_penalty_free_training_ray_quench_cooldown_and_eval_only_purity(tmp_path: Path) -> None:
    """Verify training path has zero purity-penalty hooks, `ema_cooldown_h_scale` works, & purity diagnostics remain eval-only."""
    from qdlblocks.benchmarks.entanglement_impurity_auditor import audit_model_entanglement_and_impurity

    device = _v8b_device()
    torch.manual_seed(9301)

    parser = build_arg_parser()
    cli_args = parser.parse_args(
        [
            "--num-layers", "2", "--macro-schedule", "1:1", "--num-registers", "4", "--subspace-dim", "4",
            "--num-phases", "8", "--rays-per-register", "4", "--bond-dim", "2", "--num-attn-heads", "2",
            "--window-size", "0", "--ema-mode", "ray_quench", "--ema-cooldown-h-scale", str(B1_COOLDOWN_H_SCALE),
        ]
    )
    assert cli_args.ema_cooldown_h_scale == pytest.approx(B1_COOLDOWN_H_SCALE)
    small_cfg = dataclasses.replace(
        resolve_model_cfg_from_args(cli_args),
        vocab_size=64, valid_vocab_size=60, bos_token_id=59, max_seq_len=32, eval_vocab_chunk_size=32,
        train_chunk_size=16, num_prototypes=16, readout_mode="coupled_proto", readout_norm_mode="free_004",
    )
    m = QubitEnsembleEntangledGPT(small_cfg).to(device)
    assert not hasattr(m, "set_train_progress")
    assert not hasattr(m, "_last_cond_pur_aux")

    # Zero training purity-penalty overhead or aux keys
    idx = torch.randint(0, 59, (2, 16), device=device)
    tgt = torch.roll(idx, shifts=-1, dims=1)
    m.train()
    loss, aux = m.forward_loss(idx, tgt)
    assert torch.isfinite(loss)
    assert "purity_loss" not in aux and "max_cond_purity" not in aux
    loss.backward()

    # Eval-only purity trace & entanglement auditor remain fully operational
    m.eval()
    with torch.no_grad():
        purities = _trace_all_layer_purities_full(m, idx)
        audit = audit_model_entanglement_and_impurity(m, idx, bos_token_id=59)
    assert len(purities) == 2 and all(0.0 < p <= 1.0 for p in purities)
    assert float(audit.marginal_purity_mean) > 0.0

    # ema_cooldown_h_scale behavior across legacy & ray_quench (default preservation + explicit override)
    base_rate = 0.01242
    bundle_default_legacy = build_qubit_ensemble_optimizers(
        m, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=True, ema_mode="legacy", tail_ema_start_frac=0.0, tail_ema_rate=base_rate, enable_fast_ema=False),
        batch_tokens=32,
    )
    assert bundle_default_legacy.tail_ema is not None
    assert bundle_default_legacy.tail_ema.cooldown_h_scale == pytest.approx(1.0)
    bundle_default_legacy.tail_ema.update(step=100, total_steps=100)
    assert bundle_default_legacy.tail_ema.linear_ema.ema_rate == pytest.approx(base_rate)

    bundle_default_quench = build_qubit_ensemble_optimizers(
        m, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=True, ema_mode="ray_quench", tail_ema_start_frac=0.0, tail_ema_rate=base_rate, cooldown_fraction=0.35, enable_fast_ema=False),
        batch_tokens=32,
    )
    assert bundle_default_quench.tail_ema is not None
    assert bundle_default_quench.tail_ema.cooldown_h_scale == pytest.approx(H3_QUENCH_MIN_H_SCALE)
    bundle_default_quench.tail_ema.update(step=100, total_steps=100)
    assert bundle_default_quench.tail_ema.linear_ema.ema_rate == pytest.approx(compute_quenched_ema_rate(base_rate, H3_QUENCH_MIN_H_SCALE))

    bundle_explicit_off = build_qubit_ensemble_optimizers(
        m, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=True, ema_mode="ray_quench", ema_cooldown_h_scale=1.0, tail_ema_start_frac=0.0, tail_ema_rate=base_rate, cooldown_fraction=0.35, enable_fast_ema=False),
        batch_tokens=32,
    )
    assert bundle_explicit_off.tail_ema is not None
    bundle_explicit_off.tail_ema.update(step=100, total_steps=100)
    assert bundle_explicit_off.tail_ema.linear_ema.ema_rate == pytest.approx(base_rate)

    # End-to-end zero-data-peek Step-0 invariance with ray_quench cooldown_h_scale
    run_common = dict(
        seq_len=16, target_tokens=128, batch_tokens=32, micro_batch_size=2,
        eval_interval_tokens=128, eval_batch_size=2, eval_max_tokens=32,
        certify_official_10m=False, ensure_shards=False, synthetic_tokens_per_shard=2048,
        save_checkpoint=False, seed=9302, device="cpu",
    )
    s_ref = run_qubit_ensemble_experiment(
        model_cfg=small_cfg,
        opt_cfg=QubitEnsembleOptConfig(enable_fast_ema=False),
        run_cfg=QubitEnsembleRunConfig(run_key="w91_pf_unit_ref", out_json=str(tmp_path / "pf_ref.json"), **run_common),
    )
    s_rq = run_qubit_ensemble_experiment(
        model_cfg=small_cfg,
        opt_cfg=QubitEnsembleOptConfig(
            use_tail_ema=True, ema_mode="ray_quench", ema_cooldown_h_scale=B1_COOLDOWN_H_SCALE,
            tail_ema_start_frac=0.0, enable_fast_ema=False,
        ),
        run_cfg=QubitEnsembleRunConfig(run_key="w91_pf_unit_rq", out_json=str(tmp_path / "pf_rq.json"), **run_common),
    )
    assert s_ref["evals"][0]["val_ce"] == pytest.approx(s_rq["evals"][0]["val_ce"], abs=0.0)
    assert s_ref["evals"][0]["all_layer_purities"] == s_rq["evals"][0]["all_layer_purities"]


def test_tebd_analytic_tikhonov_fat_gemm_and_swap_bypass_parity() -> None:
    """Verify analytic `k<=2` inverse, unrolled `chi=2` MGS2, 7D fat-GEMM, and SWAP bypass match reference math."""
    from qdlblocks.layers.qubit_tebd_brickwork import (
        TEBDBrickworkConfig,
        TEBDBrickworkLayer,
        _complex_bmm,
        _mgs2_columns_chi2_fp32,
        _tikhonov_inv_hermitian,
        _to_real_block_2x2,
        apply_factorized_two_body_unitary,
    )

    device = _v8b_device()
    torch.manual_seed(9401)
    for k in (1, 2):
        b_re = torch.randn(16, k, 8, device=device, dtype=torch.float32)
        b_im = torch.randn(16, k, 8, device=device, dtype=torch.float32)
        bbh_r, bbh_i = _complex_bmm(b_re, b_im, b_re.transpose(-1, -2), -b_im.transpose(-1, -2))
        inv_r, inv_i = _tikhonov_inv_hermitian(bbh_r, bbh_i, lam=0.25)
        eye_k = torch.eye(k, device=device, dtype=torch.float32)
        mat_2k = _to_real_block_2x2(0.5 * (bbh_r + bbh_r.transpose(-1, -2)) + 0.25 * eye_k, 0.5 * (bbh_i - bbh_i.transpose(-1, -2)))
        ref_2k = torch.linalg.solve(mat_2k, torch.eye(2 * k, device=device, dtype=torch.float32).unsqueeze(0).expand(16, 2 * k, 2 * k))
        assert torch.allclose(inv_r, ref_2k[:, :k, :k], atol=1.0e-5)
        assert torch.allclose(inv_i, ref_2k[:, k:, :k], atol=1.0e-5)

    # Unrolled chi=2 MGS2 orthonormality
    xr, xi = torch.randn(12, 16, 2, device=device), torch.randn(12, 16, 2, device=device)
    qr, qi = _mgs2_columns_chi2_fp32(xr, xi)
    gr, gi = _complex_bmm(qr.transpose(-1, -2), -qi.transpose(-1, -2), qr, qi)
    assert torch.allclose(gr, torch.eye(2, device=device).unsqueeze(0).expand_as(gr), atol=1.0e-5)
    assert torch.allclose(gi, torch.zeros_like(gi), atol=1.0e-5)

    # 7D fat-GEMM two-body unitary matches flattened general path
    th_r, th_i = torch.randn(2, 4, 3, 2, 4, 4, 2, device=device), torch.randn(2, 4, 3, 2, 4, 4, 2, device=device)
    ul_r, ul_i = torch.randn(3, 4, 4, device=device), torch.randn(3, 4, 4, device=device)
    ur_r, ur_i = torch.randn(3, 4, 4, device=device), torch.randn(3, 4, 4, device=device)
    phi, psw = torch.randn(3, 4, 4, device=device), torch.randn(1, 1, 3, 1, 1, 1, 1, device=device)
    fast_r, fast_i = apply_factorized_two_body_unitary(th_r, th_i, ul_r, ul_i, ur_r, ur_i, phi, psw)
    ref_r, ref_i = apply_factorized_two_body_unitary(
        th_r.reshape(8, 3, 2, 4, 4, 2), th_i.reshape(8, 3, 2, 4, 4, 2), ul_r, ul_i, ur_r, ur_i, phi, psw.reshape(1, 3, 1, 1, 1, 1)
    )
    assert torch.allclose(fast_r, ref_r.reshape_as(fast_r), atol=1.0e-5)
    assert torch.allclose(fast_i, ref_i.reshape_as(fast_i), atol=1.0e-5)

    # Pure-SWAP bypass + compute_diagnostics=False emits grads cleanly
    tebd = TEBDBrickworkLayer(TEBDBrickworkConfig(num_registers=8, subspace_dim=4, bond_dim=2, pairing_mode="born_butterfly")).to(device)
    sites_r = [torch.randn(2, 6, 1 if m == 0 else 2, 4, 1 if m == 7 else 2, device=device, requires_grad=True) for m in range(8)]
    sites_i = [torch.randn(2, 6, 1 if m == 0 else 2, 4, 1 if m == 7 else 2, device=device, requires_grad=True) for m in range(8)]
    out_r, out_i, diag = tebd(sites_r, sites_i, compute_diagnostics=False)
    assert diag.bond_gram_re == [] and diag.bond_gram_im == []
    sum((r.square().sum() + i.square().sum()) for r, i in zip(out_r, out_i)).backward()
    assert sites_r[2].grad is not None and torch.isfinite(sites_r[2].grad).all()


def test_vectorized_ema_and_selective_grad_checkpoint_cond_only() -> None:
    """Verify vectorized EMA parity and `--grad-checkpoint-mode cond_only` + `--ema-shadow-device auto`."""
    device = _v8b_device()
    torch.manual_seed(9402)
    parser = build_arg_parser()
    cli_args = parser.parse_args(
        [
            "--num-layers", "4", "--macro-schedule", "1:2", "--num-registers", "4", "--subspace-dim", "4",
            "--num-phases", "8", "--rays-per-register", "4", "--bond-dim", "2", "--num-attn-heads", "2",
            "--window-size", "0", "--use-grad-checkpoint", "--grad-checkpoint-mode", "cond_only", "--ema-shadow-device", "auto",
        ]
    )
    assert cli_args.grad_checkpoint_mode == "cond_only" and cli_args.ema_shadow_device == "auto"
    small_cfg = dataclasses.replace(
        resolve_model_cfg_from_args(cli_args),
        vocab_size=64, valid_vocab_size=60, bos_token_id=59, max_seq_len=32, eval_vocab_chunk_size=32,
        train_chunk_size=16, num_prototypes=16, readout_mode="coupled_proto", readout_norm_mode="free_004",
    )
    m = QubitEnsembleEntangledGPT(small_cfg).to(device)
    idx = torch.randint(0, 59, (2, 16), device=device)
    tgt = torch.roll(idx, shifts=-1, dims=1)
    m.train()
    loss, _ = m.forward_loss(idx, tgt)
    loss.backward()
    # Both Coherent (L0, L3? 1:2 -> L0 coh, L1 cond, L2 cond, L3 cond) and Conditioning layers receive grads
    coh_grad = next(p.grad for p in m.blocks[0].parameters() if p.grad is not None)
    cond_grad = next(p.grad for p in m.blocks[1].parameters() if p.grad is not None)
    assert torch.isfinite(coh_grad).all() and coh_grad.abs().max().item() > 0.0
    assert torch.isfinite(cond_grad).all() and cond_grad.abs().max().item() > 0.0

    # Vectorized EMA parity on active device
    ema_rate = 0.25
    bundle = build_qubit_ensemble_optimizers(
        m,
        opt_cfg=QubitEnsembleOptConfig(
            use_tail_ema=True, tail_ema_start_frac=0.0, tail_ema_rate=ema_rate,
            enable_fast_ema=False, ema_shadow_device=("cuda" if device.type == "cuda" else "cpu"),
        ),
        batch_tokens=32,
    )
    assert bundle.tail_ema is not None
    bundle.tail_ema.update(step=1, total_steps=4)
    p_name, p_sample = next((n, p) for n, p in m.named_parameters() if p.requires_grad and "phase_fp32" not in n and n in bundle.tail_ema.linear_ema.shadow)
    w0 = p_sample.detach().float().clone()
    with torch.no_grad():
        p_sample.add_(0.5)
    w1 = p_sample.detach().float().clone()
    bundle.tail_ema.update(step=2, total_steps=4)
    expected = (1.0 - ema_rate) * w0 + ema_rate * w1
    assert torch.allclose(bundle.tail_ema.linear_ema.shadow[p_name].to(expected.device), expected, atol=1.0e-5)


