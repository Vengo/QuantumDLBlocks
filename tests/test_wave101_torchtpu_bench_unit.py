"""CPU Unit, Wave 101 Parity, Op-Purity, Fullgraph Compile, & FlopCounter Tests (`Wave 102` / `Plan 121`)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.models.wave101_colab_quantum_gpt import (
    WAVE101_BETA_SPAN_WIDE,
    Wave101ColabQuantumConfig,
    Wave101ColabQuantumGPT,
)
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    build_wave102_torchtpu_optimizers,
    compute_wave101_analytical_flops_per_token,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_
from scripts.bench_wave101_torchtpu_mfu import (
    _ast_count_item_syncs,
    measure_cpu_flop_counter,
    run_purity_and_int8_self_check,
)


def _make_small_parity_configs(
    checkpoint_readout: bool = False,
    bfloat16_weights: bool = False,
    checkpoint_blocks: bool = False,
) -> tuple[Wave101ColabQuantumConfig, Wave102TorchTPUConfig]:
    """Create matched small `4L x d_c=64` configs exercising U-Net skips, Compact-WY, & Bipartite."""
    w101_cfg = Wave101ColabQuantumConfig(
        complex_dim=64,
        num_layers=4,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        bfloat16_weights=bfloat16_weights,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    w102_cfg = Wave102TorchTPUConfig(
        complex_dim=64,
        num_layers=4,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        attn_q_chunk_size=0,
        bfloat16_weights=bfloat16_weights,
        checkpoint_readout=checkpoint_readout,
        checkpoint_blocks=checkpoint_blocks,
    )
    return w101_cfg, w102_cfg


def test_wave102_torchtpu_parity_with_wave101() -> None:
    """Verify exact state_dict compatibility, forward loss parity, and parameter grad parity vs `Wave101`."""
    torch.manual_seed(1234)
    w101_cfg, w102_cfg = _make_small_parity_configs(checkpoint_readout=True, bfloat16_weights=False)
    w101 = Wave101ColabQuantumGPT(w101_cfg)
    w102 = Wave102TorchTPUWave101Model(w102_cfg)
    w102.load_state_dict(w101.inner.state_dict(), strict=True)
    assert w101.count_parameter_breakdown() == w102.count_parameter_breakdown()

    idx = torch.randint(0, 248, (2, 64), dtype=torch.long)
    idx[:, 0] = 249
    idx[0, 32] = 249
    tgt = torch.randint(0, 248, (2, 64), dtype=torch.long)

    w101.train()
    w102.train()
    loss_101, _ = w101.forward_loss(idx, tgt)
    loss_101.backward()
    loss_102 = w102.forward_loss(idx, tgt)
    loss_102.backward()

    loss_diff = abs(float(loss_101.detach()) - float(loss_102.detach()))
    assert loss_diff < 1.0e-5, f"Forward loss mismatch: {loss_diff}"

    p101 = dict(w101.inner.named_parameters())
    p102 = dict(w102.named_parameters())
    assert set(p101.keys()) == set(p102.keys())
    max_grad_diff = 0.0
    max_grad_name = ""
    for name, param_a in p101.items():
        param_b = p102[name]
        assert (param_a.grad is None) == (param_b.grad is None), f"Grad presence mismatch at {name}"
        if param_a.grad is not None and param_b.grad is not None:
            diff = float((param_a.grad - param_b.grad).abs().max())
            if diff > max_grad_diff:
                max_grad_diff = diff
                max_grad_name = name
    assert max_grad_diff < 1.0e-4, f"Gradient mismatch at {max_grad_name}: {max_grad_diff}"


def test_wave102_chunked_readout_checkpoint_equivalence() -> None:
    """Verify chunked readout & block checkpointing match uncheckpointed loss & grads."""
    torch.manual_seed(42)
    _, cfg_no_ckpt = _make_small_parity_configs(checkpoint_readout=False, bfloat16_weights=False, checkpoint_blocks=False)
    _, cfg_ckpt = _make_small_parity_configs(checkpoint_readout=True, bfloat16_weights=False, checkpoint_blocks=True)
    m_a = Wave102TorchTPUWave101Model(cfg_no_ckpt)
    m_b = Wave102TorchTPUWave101Model(cfg_ckpt)
    m_b.load_state_dict(m_a.state_dict(), strict=True)

    idx = torch.randint(0, 248, (2, 64), dtype=torch.long)
    tgt = torch.randint(0, 248, (2, 64), dtype=torch.long)
    la = m_a.forward_loss(idx, tgt)
    la.backward()
    lb = m_b.forward_loss(idx, tgt)
    lb.backward()

    assert abs(float(la.detach()) - float(lb.detach())) < 1.0e-6
    for name, pa in m_a.named_parameters():
        pb = dict(m_b.named_parameters())[name]
        if pa.grad is not None and pb.grad is not None:
            assert float((pa.grad - pb.grad).abs().max()) < 1.0e-5, f"Readout ckpt grad drift at {name}"


def test_wave102_op_purity_int8_delta_and_zero_sync() -> None:
    """Verify `0` forbidden ops, `0` `complex64`, `INT8_DELTA == 0.0`, and `0` hot-path `.item()` syncs."""
    _, cfg = _make_small_parity_configs(checkpoint_readout=True, bfloat16_weights=False)
    res = run_purity_and_int8_self_check(cfg)
    assert res["op_purity_passed"], f"Self-check failed: {res}"
    assert res["forbidden_ops"] == {}
    assert res["complex64_allocs"] == 0
    assert res["int8_delta_max"] == 0.0
    assert res["hot_step_item_syncs"] == 0

    helper_path = Path(__file__).resolve().parents[1] / "src" / "qdlblocks" / "models" / "wave102_torchtpu_bench_helpers.py"
    assert _ast_count_item_syncs(helper_path, ("tpu_pure_born_attn", "_run_compact_wy_xla")) == 0


def test_wave102_bf16_and_fullgraph_compile() -> None:
    """Verify native `bfloat16` trunk execution and `0`-graph-break `torch.compile(fullgraph=True)`."""
    torch.manual_seed(99)
    _, cfg = _make_small_parity_configs(checkpoint_readout=True, bfloat16_weights=True)
    model = Wave102TorchTPUWave101Model(cfg)
    model.train()

    idx = torch.randint(0, 248, (2, 64), dtype=torch.long)
    tgt = torch.randint(0, 248, (2, 64), dtype=torch.long)

    with StrictQuantumDispatchMode() as mode:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            feat = model.forward_features(idx)
            assert feat.dtype == torch.bfloat16
            loss = model.forward_loss(idx, tgt)
        loss.backward()
    assert not mode.forbidden_hits(), f"BF16 op-purity violations: {mode.forbidden_hits()}"
    assert not mode.complex_alloc_ops

    compiled_fn = torch.compile(model.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        c_loss = compiled_fn(idx, tgt)
    c_loss.backward()
    assert torch.isfinite(c_loss.detach())


def test_wave102_flop_counter_parity() -> None:
    """Verify `compute_wave101_analytical_flops_per_token` matches `FlopCounterMode` within `< 0.5%`."""
    torch.manual_seed(7)
    for ckpt_blk, ckpt_ro in ((False, False), (False, True), (True, False), (True, True)):
        _, cfg = _make_small_parity_configs(
            checkpoint_readout=ckpt_ro,
            bfloat16_weights=False,
            checkpoint_blocks=ckpt_blk,
        )
        res = measure_cpu_flop_counter(cfg, micro_batch=2, seq_len=64)
        assert res["flop_parity_rel_err_pct"] < 0.5, f"FLOP parity drift (blk={ckpt_blk}, ro={ckpt_ro}): {res}"

        # Also cross-check direct FlopCounterMode vs analytical helper
        model = Wave102TorchTPUWave101Model(cfg)
        x = torch.randint(0, 248, (2, 64), dtype=torch.long)
        y = torch.randint(0, 248, (2, 64), dtype=torch.long)
        with FlopCounterMode(display=False) as fc:
            loss = model.forward_loss(x, y)
            loss.backward()
        analytical = compute_wave101_analytical_flops_per_token(cfg, seq_len=64)
        measured = float(fc.get_total_flops()) / 128.0
        rel_err = abs(measured - analytical["executed_flops_per_tok"]) / analytical["executed_flops_per_tok"]
        assert rel_err < 0.005, f"Direct FlopCounter drift (blk={ckpt_blk}, ro={ckpt_ro}): {rel_err}"

    # Verify explicit invalid bipartite_mat_dim raises ValueError instead of silently clamping
    try:
        compute_wave101_analytical_flops_per_token(Wave102TorchTPUConfig(complex_dim=1024, bipartite_mat_dim=64), 1024)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for incompatible bipartite_mat_dim=64 at complex_dim=1024")


def test_wave102_torchtpu_optimizers_step() -> None:
    """Verify `build_wave102_torchtpu_optimizers` partitions 100% of params & executes clean steps."""
    torch.manual_seed(11)
    _, cfg = _make_small_parity_configs(checkpoint_readout=True, bfloat16_weights=False)
    model = Wave102TorchTPUWave101Model(cfg)
    muon_opt, adam_opt = build_wave102_torchtpu_optimizers(
        model, Wave96OptConfig(use_compile=False), compile_backend="eager"
    )
    idx = torch.randint(0, 248, (2, 64), dtype=torch.long)
    tgt = torch.randint(0, 248, (2, 64), dtype=torch.long)

    for _ in range(2):
        model.zero_grad(set_to_none=True)
        loss = model.forward_loss(idx, tgt)
        loss.backward()
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
        assert torch.isfinite(loss.detach())
