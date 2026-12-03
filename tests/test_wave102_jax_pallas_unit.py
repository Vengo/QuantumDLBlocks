#!/usr/bin/env python3
"""Unit & Parity Tests for Milestone P10 (`JAX / Pallas + Optax` Wave 102 Stack).

Runs cleanly on local CPU (`0` failed, `0` skipped, even without `jax` installed) AND runs full
JAX/Pallas kernel/model/HLO-purity tests when executed on Cloud TPU (`--run-live` or `HAS_JAX=True`).
"""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# IMPORTANT: Import `qdlblocks_jax` (JAX PJRT initialization) BEFORE any `torch` / `qdlblocks.*`
# (`torch_tpu`) import so JAX acquires `/dev/vfio/0` first on single-chip Cloud TPU (`v5e-1`).
from qdlblocks_jax.wave102_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU, JaxBornAttnConfig  # noqa: E402
from qdlblocks_jax.wave102_optax_muon import (  # noqa: E402
    Wave102JaxCPUEmaOffloader,
    Wave102JaxOptimConfig,
    _train_step_core,
    compute_beta_lr_multiplier,
    make_wave102_jax_train_step,
    partition_jax_params_by_path,
)
from qdlblocks_jax.wave102_pallas_quantum_gpt import (  # noqa: E402
    WAVE102_INT8_QMAX,
    WAVE102_INT8_SCALE_FLOOR,
    WAVE102_POLAR_QUINTIC_MAPS,
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_SAFE_DIV_FLOOR,
    WAVE102_VALID_VOCAB_SIZE,
    Wave102JaxModelConfig,
    Wave102JaxReadoutConfig,
    compute_wave102_jax_analytical_flops_per_token,
    count_jax_parameter_breakdown,
    init_wave102_jax_params,
    jax_params_to_torch_state_dict,
    load_torch_pt_into_jax,
    save_jax_checkpoint_as_torch_pt,
)
from scripts.bench_wave102_jax_pallas_mfu import (  # noqa: E402
    parse_args as parse_bench_args,
    scan_stablehlo_and_jaxpr_purity,
)
from scripts.run_wave102_jax_pallas_scaling import (  # noqa: E402
    STATIC_PROGRESSIVE_BUCKETS,
    compute_jax_beta_eff,
    compute_jax_wsd_lr_mult,
    parse_args as parse_scaling_args,
    resolve_static_context_bucket,
    summarize_rep64k_metrics,
)

import torch  # noqa: E402

from qdlblocks.benchmarks.speedrun_adapters import load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.functional import COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    VALID_MLP_MODES,
    VALID_TOPOLOGY_MODES,
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from scripts.bench_wave102_pallas_mfu import (  # noqa: E402
    PallasBenchModelConfig,
    compute_wave102_pallas_analytical_flops_per_token,
)
from scripts.eval_downstream_ar import load_ar_eval_model  # noqa: E402
from scripts.eval_wave102_test_time_and_downstream import load_wave101_or_wave102_checkpoint  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
EXPECTED_UNLOOPED_8L_PARAMS: int = 300_931_439
EXPECTED_UNLOOPED_8L_TRUNK: int = 205_697_360
FLOP_PARITY_TOL_PCT: float = 0.05
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
HIGH_SHARPNESS_B_RAW_PARITY_VALS: tuple[float, ...] = (0.0, 10.0, 50.0, 200.0, 1000.0, 1.0e4, 1.0e5)
HIGH_SHARPNESS_EXTREME_B_RAW_VALS: tuple[float, ...] = (-1.0e6, 1.0e6)
NEG_RVAL_B_RAW_VALS: tuple[float, ...] = (1.0e4, 1.0e5, 1.0e6)
ORTHO_RVAL_B_RAW_VALS: tuple[float, ...] = (1.5e4, 2.0e4, 5.0e4, 1.0e5, 1.0e6)
PROD_ORTHO_B_RAW_VALS: tuple[float, ...] = (1.0e4, 1.8e4, 2.0e4, 5.0e4, 1.0e5)
HIGH_SHARPNESS_PARITY_TOL: float = 1.0e-3


def test_qdlblocks_jax_import_and_ast_op_purity() -> None:
    """`qdlblocks_jax.wave102_*` imports cleanly and has zero forbidden ops in AST."""
    import qdlblocks_jax  # noqa: F401

    p10_files = [
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave102_pallas_kernels.py",
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave102_pallas_quantum_gpt.py",
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave102_optax_muon.py",
    ]
    for fpath in p10_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("complex64", "complex128"):
                raise AssertionError(f"{fpath.name} references forbidden `{node.attr}`")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in STATIC_FORBIDDEN_ATTRS:
                    obj_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                    if obj_name not in ("math", "np", "numpy"):
                        raise AssertionError(f"{fpath.name} calls forbidden `{obj_name}.{node.func.attr}`")


def test_pt_checkpoint_bridge_roundtrip_and_pytorch_schema(tmp_path: Path) -> None:
    """Bidirectional `.pt` bridge loads `strict=True` in M3/M4 across all `8/8` configs (`0` skipped)."""
    assert WAVE102_POLAR_QUINTIC_MAPS == COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS
    x = torch.randint(0, 238, (2, 16), dtype=torch.long)
    x[:, 0] = 239
    y = torch.randint(0, 238, (2, 16), dtype=torch.long)

    for topo in VALID_TOPOLOGY_MODES:
        for mlp in VALID_MLP_MODES:
            for is_bf16 in (False, True):
                j_cfg = Wave102JaxModelConfig(
                    d_c=64,
                    n_heads=4,
                    topology_mode=topo,
                    mlp_mode=mlp,
                    max_seq_len=64,
                    bipartite_mat_dim=0,
                    ve_num_phases=16,
                    num_ve_banks=3,
                    bos_token_id=239,
                    bfloat16_weights=is_bf16,
                    remat_policy="none",
                    attn_cfg=JaxBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
                    readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16),
                )
                j_params = init_wave102_jax_params(j_cfg, seed=101)
                pt_path = tmp_path / f"bridge_{topo}_{mlp}_{'bf16' if is_bf16 else 'fp32'}.pt"
                save_jax_checkpoint_as_torch_pt(pt_path, j_params, j_cfg, meta={"step": 7})

                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
                assert set(blob.keys()) >= {"model", "cfg", "meta"}
                assert blob["cfg"]["topology_mode"] == topo
                assert "readout_cfg" in blob["cfg"]

                # M3 loaders (`strict=True` inside Wave102XLAAndLoopedQuantumGPT)
                m3_ttt, arch_ttt, _ = load_wave101_or_wave102_checkpoint(pt_path, torch.device("cpu"), no_triton=True)
                m3_ar, arch_ar, _ = load_ar_eval_model(pt_path, torch.device("cpu"), no_triton=True)
                assert arch_ttt == "wave102_looped" and arch_ar == "wave102_looped"
                assert isinstance(m3_ttt, Wave102XLAAndLoopedQuantumGPT) and isinstance(m3_ar, Wave102XLAAndLoopedQuantumGPT)

                reloaded, _, meta = load_torch_pt_into_jax(pt_path)
                assert meta["step"] == 7
                sd_round = jax_params_to_torch_state_dict(reloaded)
                for k, v in blob["model"].items():
                    assert k in sd_round and sd_round[k].dtype == v.dtype and sd_round[k].shape == v.shape
                    assert torch.equal(sd_round[k], v)

                if not is_bf16 and topo in ("unlooped_8l", "looped_k3"):
                    loss = m3_ttt.forward_loss(x, y)
                    loss.backward()
                    assert torch.isfinite(loss)


def test_topologies_params_and_analytical_flop_parity() -> None:
    """Param budgets and analytical FLOPs/tok match PyTorch Wave 102 across topologies & MLPs."""
    j_cfg = Wave102JaxModelConfig(d_c=1024, n_heads=16, topology_mode="unlooped_8l", mlp_mode="dense_4x", remat_policy="none")
    t_cfg = PallasBenchModelConfig(complex_dim=1024, num_layers=8, num_heads=16, vocab_pad=WAVE102_POW2_VOCAB_PAD, valid_vocab_size=WAVE102_VALID_VOCAB_SIZE)
    j_flops = compute_wave102_jax_analytical_flops_per_token(j_cfg, 1024)
    t_flops = compute_wave102_pallas_analytical_flops_per_token(t_cfg, 1024)
    rel_err = 100.0 * abs(j_flops["model_flops_per_tok"] - t_flops["model_flops_per_tok"]) / t_flops["model_flops_per_tok"]
    assert rel_err < FLOP_PARITY_TOL_PCT

    # Full 8L parameter count parity on d_c=64 proxy & exact analytical topology scaling
    j_tebd = Wave102JaxModelConfig(d_c=1024, n_heads=16, topology_mode="unlooped_8l", mlp_mode="tebd_8x", remat_policy="none")
    tebd_flops = compute_wave102_jax_analytical_flops_per_token(j_tebd, 1024)
    assert abs(tebd_flops["model_flops_per_tok"] - j_flops["model_flops_per_tok"]) < 1.0

    for topo in ("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"):
        for mlp in ("dense_4x", "tebd_8x"):
            sm = Wave102JaxModelConfig(
                d_c=64, n_heads=4, topology_mode=topo, mlp_mode=mlp, max_seq_len=64,
                bipartite_mat_dim=0, ve_num_phases=16,
                readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
            )
            p = init_wave102_jax_params(sm, seed=11)
            bkts = partition_jax_params_by_path(p)
            stats = count_jax_parameter_breakdown(p)
            assert stats["total_params"] > 0 and len(bkts) > 0
            if topo in ("unlooped_8l", "looped_k3") and mlp == "dense_4x":
                j_m4 = Wave102JaxModelConfig(
                    d_c=64, n_heads=4, topology_mode=topo, mlp_mode=mlp, max_seq_len=64,
                    bipartite_mat_dim=0, ve_num_phases=16,
                    readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
                )
                t_sm = Wave102ModelConfig(
                    d_c=64, n_heads=4, topology_mode=topo, mlp_mode=mlp, max_seq_len=64,
                    ve_num_phases=16, attn_cfg=TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
                    readout_cfg=FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
                )
                j_stats = count_jax_parameter_breakdown(init_wave102_jax_params(j_m4, seed=11))
                t_stats = Wave102XLAAndLoopedQuantumGPT(t_sm).count_parameter_breakdown()
                assert j_stats == t_stats, f"Param breakdown mismatch for {topo}/{mlp}: {j_stats} vs {t_stats}"


def test_optimizer_beta_ramp_cpu_ema_and_hlo_purity_scanner() -> None:
    """Verify `beta_raw` freeze/ramp, CPU $S^1$ circular EMA, progressive buckets, & HLO scanner."""
    ocfg = Wave102JaxOptimConfig(beta_freeze_steps=100, beta_ramp_steps=400, ema_update_every=2)
    assert compute_beta_lr_multiplier(0, ocfg) == 0.0
    assert compute_beta_lr_multiplier(100, ocfg) == 0.0
    assert math.isclose(compute_beta_lr_multiplier(101, ocfg), 0.25 + 0.75 / 300.0, rel_tol=1e-6)
    assert compute_beta_lr_multiplier(400, ocfg) == 1.0

    sm = Wave102JaxModelConfig(
        d_c=32, n_heads=2, topology_mode="looped_k3", mlp_mode="tebd_8x", max_seq_len=32,
        bipartite_mat_dim=0, ve_num_phases=8, bfloat16_weights=False,
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=64, proj_dim=16, vocab_size=60, vocab_pad=64, chunk_tokens=16),
    )
    params = init_wave102_jax_params(sm, seed=5)
    ema = Wave102JaxCPUEmaOffloader(ocfg, tokens_per_step=1024.0)
    assert ema.update(params, step=1) is False
    assert ema.update(params, step=2) is True
    # Antipodal phase test: push phase by +pi and verify [-pi, pi) wrap + finite S^1 resolution
    params_flip = dict(params)
    params_flip["read_in"] = {
        "fat_readin": {
            **params["read_in"]["fat_readin"],
            "phase_table": {"phase_fp32": params["read_in"]["fat_readin"]["phase_table"]["phase_fp32"] + math.pi},
        }
    }
    assert ema.update(params_flip, step=4) is True
    resolved = ema.resolve_ema_params(params_flip, slot="blend", blend_alpha=0.5)
    ph = np.asarray(resolved["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])
    assert np.all(np.isfinite(ph)) and np.all(ph >= -math.pi - 1e-6) and np.all(ph <= math.pi + 1e-6)

    assert scan_stablehlo_and_jaxpr_purity("func @f() { %1 = stablehlo.log %0 : f32 }", "func @trunk() { }")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("stablehlo.exponential %0")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("stablehlo.logistic %0")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("stablehlo.maximum %0, %cst_0.000000e+00")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("complex<f32>")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("stablehlo.log %0", "stablehlo.log %0")["op_purity_passed"]

    seen_buckets = {resolve_static_context_bucket(f, True) for f in (0.0, 0.24, 0.25, 0.74, 0.75, 1.0)}
    assert seen_buckets == set(STATIC_PROGRESSIVE_BUCKETS) and len(seen_buckets) <= 3

    assert parse_bench_args(["--out-json", "out_a.json"]).json_out == "out_a.json"
    assert parse_bench_args(["--json-out", "out_b.json"]).json_out == "out_b.json"
    s_def = parse_scaling_args([])
    assert s_def.remat_policy == "none" and s_def.readout_chunk_tokens == 2048
    s_alt = parse_scaling_args(["--remat-policy", "half_2", "--readout-chunk-tokens", "1024", "--out-json", "out_c.json"])
    assert s_alt.remat_policy == "half_2" and s_alt.readout_chunk_tokens == 1024 and s_alt.json_out == "out_c.json"
    assert parse_scaling_args(["--json-out", "out_d.json"]).json_out == "out_d.json"


def test_jax_runtime_or_torch_bridge_forward_parity() -> None:
    """Execute live JAX purity + readout overflow check when `HAS_JAX`, else verify M4 Torch bridge."""
    if HAS_JAX:
        from scripts.bench_wave102_jax_pallas_mfu import run_purity_and_int8_audit

        audit = run_purity_and_int8_audit(Wave102JaxModelConfig(d_c=64, n_heads=4), Wave102JaxOptimConfig())
        assert audit["passed"] is True
        return

    # Local CPU without JAX: verify `.pt` exported from JAX config runs cleanly end-to-end in M4 Wave102
    j_cfg = Wave102JaxModelConfig(
        d_c=64, n_heads=4, topology_mode="looped_k3", mlp_mode="tebd_8x", max_seq_len=64,
        bipartite_mat_dim=0, ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16),
    )
    t_cfg = Wave102ModelConfig(
        d_c=64, n_heads=4, topology_mode="looped_k3", mlp_mode="tebd_8x", max_seq_len=64,
        ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        attn_cfg=TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16),
    )
    j_params = init_wave102_jax_params(j_cfg, seed=7)
    t_model = Wave102XLAAndLoopedQuantumGPT(t_cfg)
    t_model.load_state_dict(jax_params_to_torch_state_dict(j_params), strict=True)
    x = torch.randint(0, 238, (2, 32), dtype=torch.long)
    x[:, 0] = 239
    y = torch.randint(0, 238, (2, 32), dtype=torch.long)
    loss = t_model.forward_loss(x, y)
    loss.backward()
    assert torch.isfinite(loss)


def _torch_f64_unscaled_readout_loss_and_grads(
    ro_p: dict[str, Any], h_np: np.ndarray, y_np: np.ndarray, rcfg: Wave102JaxReadoutConfig
) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
    """Exact `float64` PyTorch unscaled reference loss & gradients for `wave102_jax_readout_loss`."""
    ro_t: dict[str, torch.Tensor] = {}
    for k, v in ro_p.items():
        arr = np.asarray(v["weight"] if isinstance(v, dict) else v, dtype=np.float64)
        ro_t[k] = torch.tensor(arr, dtype=torch.float64, requires_grad=True)
    h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
    y_t = torch.tensor(y_np, dtype=torch.long)

    d_ri = int(rcfg.d_model_ri)
    v_valid, v_pad = int(rcfg.vocab_size), int(rcfg.vocab_pad)
    xc = h_t / torch.sqrt((h_t * h_t).sum(dim=-1, keepdim=True) + 1.0e-6)
    z_sub = xc @ ro_t["u_out"] if "u_out" in ro_t else xc
    v_mask = (torch.arange(v_pad) < v_valid).to(torch.float64)
    w_eff = (ro_t["w_sub"] / torch.sqrt((ro_t["w_sub"] ** 2).sum(dim=-1, keepdim=True) + 1.0e-6)) * v_mask[:, None]
    hp = 0.5 * (ro_t["povm_theta"] + torch.sqrt(ro_t["povm_theta"] ** 2 + 1.0))
    w_pos = (hp * hp + 1.0e-7) * v_mask

    beta_0 = 0.50 * math.sqrt(float(d_ri))
    beta_floor = float(rcfg.beta_floor_ratio) * beta_0
    z_b = float(rcfg.beta_slope) * ro_t["b_raw"]
    rad_b = torch.sqrt(z_b * z_b + 1.0)
    pos_b = torch.where(z_b >= 0.0, rad_b + z_b, 1.0 / (rad_b + torch.abs(z_b)))
    beta_eff = beta_floor + (beta_0 - beta_floor) * pos_b

    vac_amp = xc @ ro_t["vac_proj"].T
    row_scale = (beta_eff / torch.sqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))).reshape(-1)
    lo_raw = (xc @ ro_t["lo_proj"].T).squeeze(-1) + ro_t["lo_bias"]
    row_detune = (12.0 * lo_raw / torch.sqrt(1.0 + lo_raw * lo_raw)).reshape(-1)

    r_val = z_sub.reshape(-1, z_sub.shape[-1]) @ w_eff.T
    u = 1.0 + 0.125 * (row_scale[:, None] * r_val - row_detune[:, None])
    up = 0.5 * (u + torch.sqrt(u * u + 1.0e-3))
    intens = torch.where(v_mask[None, :] > 0.0, w_pos[None, :] * (up ** 8) + 1.0e-12, torch.zeros_like(up))
    z_t = intens.sum(dim=-1)
    y_flat = y_t.reshape(-1)
    v_row = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = torch.where(v_row, y_flat, torch.zeros_like(y_flat))
    i_y = intens[torch.arange(y_flat.numel()), y_safe]
    loss = ((torch.log(z_t) - torch.log(i_y)) * v_row.to(torch.float64)).sum() / torch.clamp(v_row.to(torch.float64).sum(), min=1.0)
    loss.backward()
    grads_ro = {k: t.grad.detach().numpy() for k, t in ro_t.items()}
    return float(loss.detach()), grads_ro, h_t.grad.detach().numpy()


def run_live_tpu_kernel_and_model_checks() -> dict[str, Any]:
    """Run full live TPU purity, readout high-sharpness parity (`+1e5`/`+1e6`), & `8/8` M4 `.pt` parity (`--run-live`)."""
    assert HAS_JAX and HAS_PALLAS_TPU, "Live TPU checks require JAX + Pallas TPU."
    import jax
    import jax.numpy as jnp
    from qdlblocks_jax.wave102_pallas_quantum_gpt import (
        _ro_chunked_scan_fn,
        _ro_eval_chunk,
        wave102_jax_readout_loss,
    )
    from scripts.bench_wave102_jax_pallas_mfu import run_purity_and_int8_audit, run_pytorch_parity_check

    pur = run_purity_and_int8_audit(Wave102JaxModelConfig(d_c=64, n_heads=4), Wave102JaxOptimConfig())
    par_results = {
        f"{topo}/{mlp}": run_pytorch_parity_check(REPO_ROOT / ".cache", topology_mode=topo, mlp_mode=mlp)
        for topo in VALID_TOPOLOGY_MODES
        for mlp in VALID_MLP_MODES
    }
    assert all(v["all_passed"] for v in par_results.values()), f"M4 parity failed: {par_results}"

    # Verify readout u_+^8 scaling matches exact float64 unscaled readout up to b_raw=+1e5 & stays finite at +/-1e6
    rcfg = Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16)
    j_cfg = Wave102JaxModelConfig(
        d_c=64, n_heads=4, max_seq_len=64, bipartite_mat_dim=0, ve_num_phases=16, bfloat16_weights=False, readout_cfg=rcfg
    )
    ro_base = init_wave102_jax_params(j_cfg, seed=19)["readout"]
    rng = np.random.default_rng(19)
    h_np = rng.standard_normal((2, 16, 128)).astype(np.float32)
    y_np = rng.integers(0, 239, (2, 16), dtype=np.int32)
    h_in, y_in = jnp.asarray(h_np), jnp.asarray(y_np)
    b_sweep: dict[str, dict[str, Any]] = {}
    val_grad_fn = jax.jit(jax.value_and_grad(lambda rp, h: wave102_jax_readout_loss(rp, h, y_in, rcfg), argnums=(0, 1)))

    for b_val in HIGH_SHARPNESS_B_RAW_PARITY_VALS:
        ro_mod = {**ro_base, "b_raw": jnp.array(b_val, dtype=jnp.float32)}
        loss_c, (g_ro_c, g_h_c) = val_grad_fn(ro_mod, h_in)
        loss_n, g_ro_n, g_h_n = _torch_f64_unscaled_readout_loss_and_grads(ro_mod, h_np, y_np, rcfg)
        ldiff = abs(float(loss_c) - float(loss_n))
        grad_rel: dict[str, float] = {}
        for name, gc, gn in [("dh", g_h_c, g_h_n)] + [
            (k, g_ro_c[k]["weight"] if isinstance(g_ro_c[k], dict) else g_ro_c[k], g_ro_n[k]) for k in g_ro_c
        ]:
            ac, an = np.asarray(gc, dtype=np.float64), np.asarray(gn, dtype=np.float64)
            grad_rel[name] = float(np.linalg.norm(ac - an) / max(float(np.linalg.norm(an)), 1.0e-12))
        max_rel = max(grad_rel.values())
        b_sweep[str(b_val)] = {"loss_c": float(loss_c), "loss_f64": float(loss_n), "ldiff": ldiff, "max_grad_rel": max_rel}
        assert ldiff < HIGH_SHARPNESS_PARITY_TOL, f"Loss mismatch at b_raw={b_val}: {b_sweep[str(b_val)]}"
        assert max_rel < HIGH_SHARPNESS_PARITY_TOL, f"Grad mismatch at b_raw={b_val}: {grad_rel}"

    for b_val in HIGH_SHARPNESS_EXTREME_B_RAW_VALS:
        ro_mod = {**ro_base, "b_raw": jnp.array(b_val, dtype=jnp.float32)}
        loss_v, (g_ro, g_h) = val_grad_fn(ro_mod, h_in)
        all_fin = bool(
            np.isfinite(float(loss_v))
            and all(bool(np.all(np.isfinite(np.asarray(g)))) for g in jax.tree_util.tree_leaves((g_ro, g_h)))
        )
        b_sweep[str(b_val)] = {"loss": float(loss_v), "all_finite": all_fin}
        assert all_fin, f"Non-finite loss/grad at b_raw={b_val}: {b_sweep[str(b_val)]}"

    # Verify TPU FTZ floor stays strictly non-zero and negative-r_val rows are finite & exact at b_raw >= 1e4
    ftz_floor_val = float(jnp.maximum(jnp.array(0.0, dtype=jnp.float32), WAVE102_SAFE_DIV_FLOOR))
    assert ftz_floor_val > 0.0, f"WAVE102_SAFE_DIV_FLOOR={WAVE102_SAFE_DIV_FLOOR} flushed to zero on TPU FTZ"
    w_neg_np = np.zeros((256, 32), dtype=np.float32)
    w_neg_np[:, 0] = 1.0
    u_eye_np = np.eye(128, 32, dtype=np.float32)
    h_neg_all_np = np.zeros((2, 16, 128), dtype=np.float32)
    h_neg_all_np[:, :, 0] = -1.0
    h_neg_mix_np = h_np.copy()
    h_neg_mix_np[0, 0, :] = 0.0
    h_neg_mix_np[0, 0, 0] = -1.0
    ro_neg_f32 = {**ro_base, "u_out": jnp.asarray(u_eye_np), "w_sub": jnp.asarray(w_neg_np)}
    j_cfg_bf = Wave102JaxModelConfig(
        d_c=64, n_heads=4, max_seq_len=64, bipartite_mat_dim=0, ve_num_phases=16, bfloat16_weights=True, readout_cfg=rcfg
    )
    ro_neg_bf16 = {
        **init_wave102_jax_params(j_cfg_bf, seed=19)["readout"],
        "u_out": jnp.asarray(u_eye_np, dtype=jnp.bfloat16),
        "w_sub": jnp.asarray(w_neg_np, dtype=jnp.bfloat16),
    }
    neg_rval_sweep: dict[str, dict[str, Any]] = {}
    for b_val in NEG_RVAL_B_RAW_VALS:
        ro_m32 = {**ro_neg_f32, "b_raw": jnp.array(b_val, dtype=jnp.float32)}
        loss_32, (g_ro_32, g_h_32) = val_grad_fn(ro_m32, jnp.asarray(h_neg_all_np))
        fin_32 = bool(
            np.isfinite(float(loss_32))
            and all(bool(np.all(np.isfinite(np.asarray(g)))) for g in jax.tree_util.tree_leaves((g_ro_32, g_h_32)))
        )
        loss_64, g_ro_64, g_h_64 = _torch_f64_unscaled_readout_loss_and_grads(ro_m32, h_neg_all_np, y_np, rcfg)
        ldiff_neg = abs(float(loss_32) - float(loss_64))
        rel_neg = max(
            float(
                np.linalg.norm(np.asarray(gc, dtype=np.float64) - np.asarray(gn, dtype=np.float64))
                / max(float(np.linalg.norm(gn)), 1.0e-12)
            )
            for _, gc, gn in [("dh", g_h_32, g_h_64)]
            + [(k, g_ro_32[k]["weight"] if isinstance(g_ro_32[k], dict) else g_ro_32[k], g_ro_64[k]) for k in g_ro_32]
        )
        ro_mbf = {**ro_neg_bf16, "b_raw": jnp.array(b_val, dtype=jnp.float32)}
        loss_bf, (g_ro_bf, g_h_bf) = val_grad_fn(ro_mbf, jnp.asarray(h_neg_mix_np, dtype=jnp.bfloat16))
        fin_bf = bool(
            np.isfinite(float(loss_bf))
            and all(bool(np.all(np.isfinite(np.asarray(g)))) for g in jax.tree_util.tree_leaves((g_ro_bf, g_h_bf)))
        )
        neg_rval_sweep[str(b_val)] = {
            "fp32_all_finite": fin_32, "fp32_ldiff": ldiff_neg, "fp32_max_grad_rel": rel_neg,
            "bf16_all_finite": fin_bf, "bf16_loss": float(loss_bf),
        }
        assert fin_32 and ldiff_neg < HIGH_SHARPNESS_PARITY_TOL and rel_neg < HIGH_SHARPNESS_PARITY_TOL, neg_rval_sweep[str(b_val)]
        assert fin_bf, f"BF16 negative-r_val non-finite at b_raw={b_val}: {neg_rval_sweep[str(b_val)]}"

    # Verify orthogonal r_val=0.0 rows (z_t_s in [1.175e-38, 1e-30]) avoid false-underflow negative CE & 67x grad error
    w_ortho_np = rng.standard_normal((256, 32)).astype(np.float32)
    w_ortho_np[:, 0] = 0.0
    h_ortho_np = np.zeros((2, 16, 128), dtype=np.float32)
    h_ortho_np[:, :, 0] = 1.0
    ro_ortho = {**ro_base, "u_out": jnp.asarray(u_eye_np), "w_sub": jnp.asarray(w_ortho_np)}
    ortho_sweep: dict[str, dict[str, Any]] = {}
    for b_val in ORTHO_RVAL_B_RAW_VALS:
        ro_o32 = {**ro_ortho, "b_raw": jnp.array(b_val, dtype=jnp.float32)}
        loss_o32, (g_ro_o32, g_h_o32) = val_grad_fn(ro_o32, jnp.asarray(h_ortho_np))
        loss_o64, g_ro_o64, g_h_o64 = _torch_f64_unscaled_readout_loss_and_grads(ro_o32, h_ortho_np, y_np, rcfg)
        ldiff_o = abs(float(loss_o32) - float(loss_o64))
        rel_pairs: list[tuple[str, Any, Any]] = [("dh", g_h_o32, g_h_o64)] + [
            (k, g_ro_o32[k]["weight"] if isinstance(g_ro_o32[k], dict) else g_ro_o32[k], g_ro_o64[k]) for k in g_ro_o32
        ]
        rel_o = 0.0
        abs_zero_o = 0.0
        for _, gc, gn in rel_pairs:
            ac, an = np.asarray(gc, dtype=np.float64), np.asarray(gn, dtype=np.float64)
            gn_norm = float(np.linalg.norm(an))
            if gn_norm >= 1.0e-4:
                rel_o = max(rel_o, float(np.linalg.norm(ac - an) / gn_norm))
            else:
                abs_zero_o = max(abs_zero_o, float(np.linalg.norm(ac - an)))
        ortho_sweep[str(b_val)] = {
            "loss_32": float(loss_o32), "loss_f64": float(loss_o64), "ldiff": ldiff_o,
            "max_grad_rel": rel_o, "max_near_zero_grad_abs": abs_zero_o,
        }
        assert float(loss_o32) > 0.0 and ldiff_o < HIGH_SHARPNESS_PARITY_TOL, ortho_sweep[str(b_val)]
        assert rel_o < HIGH_SHARPNESS_PARITY_TOL and abs_zero_o < 1.0e-2, ortho_sweep[str(b_val)]

    # Production scale (d_ri=2048, proj_dim=512, vocab_pad=65536, bfloat16, r_val=0.0, b_raw=1e4..1e5): must give ~+10.825 CE
    rcfg_prod = Wave102JaxReadoutConfig(
        d_model_ri=2048, proj_dim=512, vocab_size=WAVE102_VALID_VOCAB_SIZE, vocab_pad=WAVE102_POW2_VOCAB_PAD, chunk_tokens=8
    )
    w_prod_np = np.zeros((WAVE102_POW2_VOCAB_PAD, 512), dtype=np.float32)
    w_prod_np[:, 1] = 1.0
    h_prod_np = np.zeros((1, 8, 2048), dtype=np.float32)
    h_prod_np[:, :, 0] = 1.0
    y_prod = jnp.ones((1, 8), dtype=jnp.int32)
    ro_prod = {
        "u_out": jnp.asarray(np.eye(2048, 512, dtype=np.float32), dtype=jnp.bfloat16),
        "w_sub": jnp.asarray(w_prod_np, dtype=jnp.bfloat16),
        "povm_theta": jnp.zeros((WAVE102_POW2_VOCAB_PAD,), dtype=jnp.float32),
        "b_raw": jnp.array(PROD_ORTHO_B_RAW_VALS[0], dtype=jnp.float32),
        "lo_bias": jnp.array(0.0, dtype=jnp.float32),
        "vac_proj": {"weight": jnp.zeros((4, 2048), dtype=jnp.bfloat16)},
        "lo_proj": {"weight": jnp.zeros((1, 2048), dtype=jnp.bfloat16)},
    }
    prod_vg = jax.jit(jax.value_and_grad(lambda rp, h: wave102_jax_readout_loss(rp, h, y_prod, rcfg_prod), argnums=(0, 1)))
    h_prod_bf16 = jnp.asarray(h_prod_np, dtype=jnp.bfloat16)
    prod_check: dict[str, dict[str, Any]] = {}
    for b_prod in PROD_ORTHO_B_RAW_VALS:
        ro_prod_b = {**ro_prod, "b_raw": jnp.array(b_prod, dtype=jnp.float32)}
        prod_loss, (g_ro_prod, g_h_prod) = prod_vg(ro_prod_b, h_prod_bf16)
        prod_fin = bool(
            np.isfinite(float(prod_loss))
            and all(bool(np.all(np.isfinite(np.asarray(g)))) for g in jax.tree_util.tree_leaves((g_ro_prod, g_h_prod)))
        )
        prod_check[str(b_prod)] = {"loss": float(prod_loss), "expected": math.log(WAVE102_VALID_VOCAB_SIZE), "all_finite": prod_fin}
        assert prod_fin and float(prod_loss) > 0.0 and abs(float(prod_loss) - math.log(WAVE102_VALID_VOCAB_SIZE)) < 0.05, prod_check[str(b_prod)]

    # Verify direct _ro_chunked_scan_fn with unmasked w_pos=ones matches jax.grad(_ro_eval_chunk) including s=1e4
    zc_1 = jnp.asarray(rng.standard_normal((1, 8, 32)).astype(np.float32))
    w_eff_1 = jnp.asarray(rng.standard_normal((256, 32)).astype(np.float32))
    w_pos_1 = jnp.ones((256,), dtype=jnp.float32)
    s_1, d_1 = jnp.ones((1, 8), dtype=jnp.float32), jnp.zeros((1, 8), dtype=jnp.float32)
    y_1 = jnp.asarray(rng.integers(0, 240, (1, 8), dtype=np.int32))
    c_mask_1 = jnp.arange(256, dtype=jnp.int32) < 240
    g_scan = jax.grad(lambda z, we, wp, s, d: _ro_chunked_scan_fn(z, we, wp, s, d, y_1, (240, 256)), argnums=(0, 1, 2, 3, 4))(
        zc_1, w_eff_1, w_pos_1, s_1, d_1
    )
    g_ref = jax.grad(lambda z, we, wp, s, d: _ro_eval_chunk(z[0], we, wp, (s[0], d[0]), y_1[0], c_mask_1, (240, 1.0 / 8.0)), argnums=(0, 1, 2, 3, 4))(
        zc_1, w_eff_1, w_pos_1, s_1, d_1
    )
    direct_diffs = [float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(g_scan, g_ref)]
    assert max(direct_diffs) < 1.0e-5, f"Direct _ro_chunked_scan_fn unmasked w_pos mismatch: {direct_diffs}"

    s_hi = jnp.full((1, 8), 1.0e4, dtype=jnp.float32)
    g_eval_hi_f32 = jax.grad(lambda z, we, wp, s, d: _ro_eval_chunk(z[0], we, wp, (s[0], d[0]), y_1[0], c_mask_1, (240, 1.0 / 8.0)), argnums=(0, 1, 2, 3, 4))(
        zc_1, w_eff_1, w_pos_1, s_hi, d_1
    )
    g_eval_hi_bf16 = jax.grad(lambda z, we, wp, s, d: _ro_eval_chunk(z[0], we, wp, (s[0], d[0]), y_1[0], c_mask_1, (240, 1.0 / 8.0)), argnums=(0, 1, 2, 3, 4))(
        zc_1.astype(jnp.bfloat16), w_eff_1.astype(jnp.bfloat16), w_pos_1, s_hi, d_1
    )
    assert all(bool(np.all(np.isfinite(np.asarray(g)))) for g in g_eval_hi_f32), "jax.grad(_ro_eval_chunk) fp32 non-finite at s=1e4"
    assert all(bool(np.all(np.isfinite(np.asarray(g)))) for g in g_eval_hi_bf16), "jax.grad(_ro_eval_chunk) bf16 non-finite at s=1e4"

    assert pur["passed"], f"Live purity failed: {pur}"

    # Verify WSD lr_mult step (6-arg default & 7-arg dynamic lr_mult) + INT8 STE readout parity on TPU
    from qdlblocks_jax.wave102_optax_muon import build_wave102_jax_train_state
    sm_ste = Wave102JaxModelConfig(
        d_c=64, n_heads=4, max_seq_len=64, bipartite_mat_dim=0, ve_num_phases=16, bfloat16_weights=True, remat_policy="none",
        attn_cfg=JaxBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=True),
    )
    p_ste = init_wave102_jax_params(sm_ste, seed=29)
    opt_s, opt_m = build_wave102_jax_train_state(p_ste, sm_ste, Wave102JaxOptimConfig(grad_accum_steps=2))
    step_fn = make_wave102_jax_train_step(sm_ste, Wave102JaxOptimConfig(grad_accum_steps=2), opt_m["buckets"], include_opt=True, int8_ste_active=True)
    xb_s = jnp.asarray(rng.integers(0, 238, (2, 2, 16), dtype=np.int32))
    yb_s = jnp.asarray(rng.integers(0, 238, (2, 2, 16), dtype=np.int32))
    p_ste, opt_s, l_def = step_fn(p_ste, opt_s, xb_s, yb_s, jnp.array(1.0, jnp.float32), jnp.array(0.0, jnp.float32))
    p_ste, opt_s, l_wsd = step_fn(p_ste, opt_s, xb_s, yb_s, jnp.array(2.0, jnp.float32), jnp.array(0.0, jnp.float32), jnp.array(0.02, jnp.float32))
    assert np.isfinite(float(l_def)) and np.isfinite(float(l_wsd))
    assert p_ste["readout"]["w_sub"].dtype == jnp.bfloat16

    return {
        "purity_audit": pur,
        "ftz_floor_val": ftz_floor_val,
        "pytorch_parity_8x8": par_results,
        "b_raw_sweep": b_sweep,
        "neg_rval_sweep": neg_rval_sweep,
        "ortho_rval_sweep": ortho_sweep,
        "prod_ortho_check": prod_check,
        "direct_scan_max_diff": max(direct_diffs),
        "eval_grad_s1e4_finite": True,
        "wsd_int8_ste_step_finite": True,
    }


def test_wsd_lr_mult_step_signature_and_schedule() -> None:
    """Verify WSD `lr_mult` schedule (plateau, linear, cosine) & backwards-compatible signatures."""
    assert compute_jax_wsd_lr_mult(1, 1000, warmup_steps=100, cooldown_frac=0.0) == pytest.approx(0.01)
    assert compute_jax_wsd_lr_mult(50, 1000, warmup_steps=100, cooldown_frac=0.0) == pytest.approx(0.50)
    assert compute_jax_wsd_lr_mult(100, 1000, warmup_steps=100, cooldown_frac=0.0) == pytest.approx(1.0)
    assert compute_jax_wsd_lr_mult(1000, 1000, warmup_steps=100, cooldown_frac=0.0) == pytest.approx(1.0)

    assert compute_jax_wsd_lr_mult(800, 1000, warmup_steps=100, cooldown_frac=0.20, min_lr_mult=0.02) == pytest.approx(1.0)
    assert compute_jax_wsd_lr_mult(900, 1000, warmup_steps=100, cooldown_frac=0.20, min_lr_mult=0.02) == pytest.approx(0.51)
    assert compute_jax_wsd_lr_mult(1000, 1000, warmup_steps=100, cooldown_frac=0.20, min_lr_mult=0.02) == pytest.approx(0.02)
    assert compute_jax_wsd_lr_mult(900, 1000, warmup_steps=100, cooldown_frac=0.20, min_lr_mult=0.02, decay_style="cosine") == pytest.approx(0.51)
    assert compute_jax_wsd_lr_mult(850, 1000, warmup_steps=100, cooldown_frac=0.20, min_lr_mult=0.02, decay_style="cosine") > 0.51

    sig_mk = inspect.signature(make_wave102_jax_train_step)
    assert "int8_ste_active" in sig_mk.parameters and sig_mk.parameters["int8_ste_active"].default is None
    src_muon = (REPO_ROOT / "src" / "qdlblocks_jax" / "wave102_optax_muon.py").read_text(encoding="utf-8")
    assert "lr_mult: Any = 1.0" in src_muon and "eff_lr_muon" in src_muon
    assert callable(_train_step_core)

    s_wsd = parse_scaling_args(["--wsd-cooldown-frac", "0.20", "--wsd-decay-style", "cosine", "--min-lr-mult", "0.02", "--enable-int8-ste", "--int8-ste-start-frac", "0.80", "--save-every", "500"])
    assert s_wsd.wsd_cooldown_frac == 0.20 and s_wsd.wsd_decay_style == "cosine"
    assert s_wsd.enable_int8_ste is True and s_wsd.int8_ste_start_frac == 0.80 and s_wsd.save_every == 500


def test_enable_int8_ste_purity_and_ste_grad() -> None:
    """Verify `enable_int8_ste` op-purity, zero-row safety, unit-L2 invariance, & exact STE gradient."""
    rcfg = Wave102JaxReadoutConfig(enable_int8_ste=True)
    assert rcfg.enable_int8_ste is True and Wave102JaxReadoutConfig().enable_int8_ste is False

    # Verify AST op-purity on both wave102_pallas_quantum_gpt.py and run_wave102_jax_pallas_scaling.py
    for fpath in (
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave102_pallas_quantum_gpt.py",
        REPO_ROOT / "scripts" / "run_wave102_jax_pallas_scaling.py",
    ):
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("complex64", "complex128"):
                raise AssertionError(f"{fpath.name} references forbidden `{node.attr}`")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in STATIC_FORBIDDEN_ATTRS:
                obj = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if obj not in ("math", "np", "numpy"):
                    raise AssertionError(f"{fpath.name} calls forbidden `{obj}.{node.func.attr}`")

    # Verify symmetric per-row INT8 STE math & exact pass-through gradient parity with PyTorch FactoredReadout
    t_cfg = FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=True)
    ro = Wave102UnboundedFactoredReadout(t_cfg)
    w_eff_t = ro.normalized_vocab_weights()
    assert torch.all(torch.isfinite(w_eff_t))
    norms_valid = w_eff_t[:240].square().sum(dim=-1).sqrt()
    assert torch.allclose(norms_valid, torch.ones_like(norms_valid), atol=1e-4)
    assert torch.allclose(w_eff_t[240:], torch.zeros_like(w_eff_t[240:]), atol=1e-6)

    w_np = ro.w_sub.detach().numpy().astype(np.float32)
    s_row = np.maximum(np.max(np.abs(w_np), axis=-1, keepdims=True) / WAVE102_INT8_QMAX, WAVE102_INT8_SCALE_FLOOR)
    w_q = np.round(w_np / s_row) * s_row
    w_q_eff = (w_q / np.sqrt(np.sum(w_q * w_q, axis=-1, keepdims=True) + 1.0e-6))
    w_q_eff[240:] = 0.0
    assert np.max(np.abs(w_eff_t.detach().numpy() - w_q_eff)) < 1.0e-5

    h_in = torch.randn((2, 8, 128), dtype=torch.float32)
    tgt = torch.randint(0, 239, (2, 8), dtype=torch.long)
    loss = ro.forward_loss(h_in, tgt)
    loss.backward()
    assert ro.w_sub.grad is not None and torch.all(torch.isfinite(ro.w_sub.grad)) and ro.w_sub.grad[:240].abs().sum() > 0


def test_rep64k_t2048_pos1024_split_and_zero_peek_spy() -> None:
    """Verify `Rep64K` `2048`-block slicing, `pos<1024`/`pos>=1024` NLL split, & zero-peek spy."""
    with _TrainingShardReadSpy() as spy:
        x_2048, y_2048 = load_rep64k_or_synthetic_pack(2048, 131_074, valid_vocab_size=240)
    assert not spy.violations
    assert x_2048.shape == (32, 2048) and y_2048.shape == (32, 2048)
    assert torch.equal(x_2048[:, 1:], y_2048[:, :-1])
    x_1024, y_1024 = x_2048.reshape(-1, 1024), y_2048.reshape(-1, 1024)
    assert x_1024.shape == (64, 1024) and torch.equal(x_1024[:, 1:], y_1024[:, :-1])

    with _TrainingShardReadSpy() as spy_bad:
        _ = Path("/tmp/fineweb_train_000001.bin").name
        try:
            open("/nonexistent_dir/fineweb_train_000001.bin", "rb")
        except OSError:
            pass
    assert len(spy_bad.violations) == 1 and "fineweb_train_000001.bin" in spy_bad.violations[0]

    nll = np.ones((4, 2048), dtype=np.float32)
    nll[:, :1024] = 4.0
    nll[:, 1024:] = 3.0
    hits = np.zeros((4, 2048), dtype=np.float32)
    hits[:, :1024] = 0.25
    hits[:, 1024:] = 0.75
    y_arr = np.ones((4, 2048), dtype=np.int32)
    m_2048 = summarize_rep64k_metrics(nll, hits, y_arr, 240, (22.63, 0.25))
    assert m_2048["val_ce"] == pytest.approx(3.5) and m_2048["short_pos_ce"] == pytest.approx(4.0) and m_2048["long_pos_ce"] == pytest.approx(3.0)
    assert m_2048["top1_acc"] == pytest.approx(50.0) and m_2048["current_beta"] == pytest.approx(22.63)

    m_1024 = summarize_rep64k_metrics(nll[:, :1024], hits[:, :1024], y_arr[:, :1024], 240, (22.63, 0.1))
    assert "short_pos_ce" not in m_1024 and "long_pos_ce" not in m_1024
    assert compute_jax_beta_eff(0.0, Wave102JaxReadoutConfig(d_model_ri=2048)) == pytest.approx(0.5 * math.sqrt(2048.0))


def test_ema_pt_export_and_stage5a_manifest(tmp_path: Path) -> None:
    """Verify `ema.resolve_ema_params(slot='blend')` `.pt` export loads in M3 & Stage 5A manifest is valid."""
    j_cfg = Wave102JaxModelConfig(
        d_c=64, n_heads=4, topology_mode="unlooped_8l", mlp_mode="dense_4x", max_seq_len=64,
        bipartite_mat_dim=0, ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        attn_cfg=JaxBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=True),
    )
    ocfg = Wave102JaxOptimConfig(ema_update_every=1)
    p0 = init_wave102_jax_params(j_cfg, seed=13)
    p1 = init_wave102_jax_params(j_cfg, seed=17)
    ema = Wave102JaxCPUEmaOffloader(ocfg, tokens_per_step=4096.0)
    assert ema.update(p0, step=1, total_steps=2) is True
    assert ema.update(p1, step=2, total_steps=2) is True
    ema_blend = ema.resolve_ema_params(p1, slot="blend")
    ema_pt = tmp_path / "run_ema_final.pt"
    save_jax_checkpoint_as_torch_pt(ema_pt, ema_blend, j_cfg, meta={"step": 2, "ema_slot": "blend"})

    m3_ema, arch_ema, blob = load_wave101_or_wave102_checkpoint(ema_pt, torch.device("cpu"), no_triton=True)
    assert arch_ema == "wave102_looped" and blob["meta"]["ema_slot"] == "blend"
    x = torch.randint(0, 238, (2, 16), dtype=torch.long)
    x[:, 0] = 239
    loss = m3_ema.forward_loss(x, torch.randint(0, 238, (2, 16), dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss)

    manifest = json.loads((REPO_ROOT / "configs" / "wave102_jax_v5e1_stage5a.json").read_text(encoding="utf-8"))
    runs = manifest["runs"]
    assert len(runs) == 4 and len({r["session"] for r in runs}) <= 4
    for r in runs:
        assert r["script"] == "scripts/run_wave102_jax_pallas_scaling.py"
        parsed = parse_scaling_args(shlex.split(r["cli_args"]))
        assert parsed.target_tokens == 65_536_000 and parsed.grad_accum == 8 and parsed.readout_chunk_tokens == 2048


if __name__ == "__main__":
    if "--run-live" in sys.argv:
        import json

        print(json.dumps(run_live_tpu_kernel_and_model_checks(), indent=2))
    else:
        raise SystemExit(pytest.main(["-v", __file__]))
