r"""Wave 102 Milestone M2 E2E Tests: MFU Gate, $\mathcal{A}_+$, Factored Readout, CPU EMA, P8, & P10.

Dynamic imports (`require_target_module`) keep `--collect-only` error-free and let M2 tests fail
fast before M2 modules (`wave102_unbounded_factored_readout`, `wave102_xla_optimizers`,
`bench_wave102_pallas_mfu.py`) land. Zero skips.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import (
    interpolate_state_dicts_riemannian_or_linear,
)
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable

from .conftest import (
    P10_MAX_COMPILE_WALL_S,
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_DC,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    TPU_V5E1_MIN_MODEL_MFU_PCT,
    TPU_V5E1_PEAK_TFLOPS,
    assert_strict_quantum_purity,
    json_loads_strict_rfc8259,
    make_tiny_optim_cfg,
    make_tiny_readout_cfg,
    require_target_module,
    require_target_script,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.m2_target

READOUT_MOD: str = "qdlblocks.layers.wave102_unbounded_factored_readout"
OPTIM_MOD: str = "qdlblocks.optim.wave102_xla_optimizers"
BENCH_SCRIPT: str = "scripts/bench_wave102_pallas_mfu.py"
EXPECTED_BETA0_DC1024: float = 0.50 * math.sqrt(2048.0)
BETA_FLOOR_FRAC: float = 0.125
BETA_SLOPE: float = 0.50
PARITY_ATOL_FP32: float = 1.0e-4
PARITY_ATOL_BF16: float = 2.0e-2
MAX_FLOP_ERR_PCT: float = 1.0


def _run_m2_bench(env: dict[str, str], out_json: Path, extra_args: list[str]) -> tuple[int, dict[str, Any], str]:
    """Execute `scripts/bench_wave102_pallas_mfu.py` in isolated CPU subprocess and parse JSON."""
    require_target_script(BENCH_SCRIPT, "M2")
    proc = run_w102_cli(
        BENCH_SCRIPT,
        ["--device", "cpu", "--compile-backend", "eager", *extra_args, "--json-out", str(out_json)],
        env=env,
    )
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    return proc.returncode, payload, proc.stderr


def _build_tiny_readout_with_phase(enable_int8_ste: bool = False) -> tuple[nn.Module, Any]:
    """Build a minimal `nn.Module` pairing `Int8EquatorialPhaseTable` + `Wave102UnboundedFactoredReadout`."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg(
        d_model_ri=TINY_DC * 2,
        proj_dim=32,
        enable_int8_ste=enable_int8_ste,
    )

    class _ToyQuantumHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.phase_table = Int8EquatorialPhaseTable(TINY_VOCAB_SIZE, 16)
            self.proj = nn.Linear(32, TINY_DC * 2, bias=False)
            self.readout = ro_mod.Wave102UnboundedFactoredReadout(cfg)

        def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
            phi = self.phase_table(idx)
            cs = torch.cat((torch.cos(phi), torch.sin(phi)), dim=-1)
            return self.proj(cs)

        def forward_loss(self, idx: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            return self.readout.forward_loss(self.forward_features(idx), tgt)

    return _ToyQuantumHead(), ro_mod


def _find_beta_raw_param(readout: nn.Module) -> nn.Parameter:
    """Locate the scalar `b_raw` / `beta_raw` parameter inside `Wave102UnboundedFactoredReadout`."""
    for name, p in readout.named_parameters():
        if "beta" in name.lower() or "b_raw" in name.lower():
            return p
    raise AssertionError("Expected a `b_raw`/`beta_raw` parameter on Wave102UnboundedFactoredReadout")


def _collect_tensors_recursive(obj: Any, seen: set[int] | None = None) -> list[torch.Tensor]:
    """Recursively discover all `torch.Tensor` leaves inside an EMA offloader (skipping `nn.Module`)."""
    visited = seen if seen is not None else set()
    obj_id = id(obj)
    if obj_id in visited:
        return []
    visited.add(obj_id)
    if isinstance(obj, torch.nn.Module):
        return []
    if isinstance(obj, torch.Tensor):
        return [obj]
    found: list[torch.Tensor] = []
    if isinstance(obj, dict):
        for val in obj.values():
            found.extend(_collect_tensors_recursive(val, visited))
    elif isinstance(obj, (list, tuple, set)):
        for val in obj:
            found.extend(_collect_tensors_recursive(val, visited))
    elif hasattr(obj, "__dict__"):
        found.extend(_collect_tensors_recursive(vars(obj), visited))
    return found


# ==============================================================================
# Feature #2 (P0-MFU Recovery & Gate) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f2_t1_01_m2_bench_cli_cpu_json_schema(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T1-01: `bench_wave102_pallas_mfu.py` emits valid JSON telemetry & purity check on CPU."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_bench.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "64",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--duration-s", "0.1",
            "--warmup-steps", "1",
            "--sync-interval", "1",
            "--self-check-purity",
        ],
    )
    assert rc == 0, f"M2 bench CLI failed (rc={rc}): {stderr}"
    assert payload["purity_check"]["op_purity_passed"] is True
    bench = payload["benchmark"]
    for key in ("steady_tok_per_s", "mfu_pct", "model_gflops_per_tok", "nan_steps", "final_loss"):
        assert key in bench
    assert bench["nan_steps"] == 0


@pytest.mark.tier1
def test_f2_t1_02_m2_bench_include_opt_step(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T1-02: `--include-opt` completes full fwd+bwd+`Wave102XLAStiefelMuon`+`AdamW` step cleanly."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_bench_opt.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "64",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--duration-s", "0.1",
            "--warmup-steps", "1",
            "--sync-interval", "1",
            "--include-opt",
            "--self-check-purity",
        ],
    )
    assert rc == 0, f"M2 bench --include-opt failed: {stderr}"
    assert payload["benchmark"]["include_opt"] is True
    assert payload["benchmark"]["nan_steps"] == 0
    assert math.isfinite(float(payload["benchmark"]["final_loss"]))


@pytest.mark.tier1
def test_f2_t1_03_m2_bench_flop_counter_parity(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T1-03: `--measure-flop-counter` reports `< 1.0%` FLOP parity without full-block recompute tax."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_flops.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--skip-bench",
            "--measure-flop-counter",
            "--micro-batch", "1",
            "--seq-len", "64",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
        ],
    )
    assert rc == 0, f"M2 FlopCounter failed: {stderr}"
    assert payload["flop_counter"]["flop_parity_rel_err_pct"] < MAX_FLOP_ERR_PCT


@pytest.mark.tier1
def test_f2_t1_04_m2_bench_vocab_pad_65536_vs_50304(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T1-04: `--vocab-pad 65536` vs `50304` analytical parameter/FLOP accounting succeeds cleanly."""
    _, env = isolated_w102_env
    results: dict[int, dict[str, Any]] = {}
    for v_pad in (50304, 65536):
        out_json = tmp_path / f"m2_vpad_{v_pad}.json"
        rc, payload, stderr = _run_m2_bench(
            env,
            out_json,
            [
                "--skip-bench",
                "--vocab-pad", str(v_pad),
                "--num-layers", "2",
                "--complex-dim", "64",
            ],
        )
        assert rc == 0, f"vocab-pad {v_pad} failed: {stderr}"
        results[v_pad] = payload
    assert results[50304] and results[65536]


@pytest.mark.tier1
def test_f2_t1_05_m2_optimizers_and_readout_aot_eager_compile(deterministic_seed: int) -> None:
    """F2-T1-05: `torch.compile(..., backend='aot_eager', fullgraph=True)` compiles M2 readout step."""
    _ = deterministic_seed
    toy, _ = _build_tiny_readout_with_phase()
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    compiled_fn = torch.compile(toy.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    loss = compiled_fn(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f2_t2_01_m2_bench_zero_duration_and_warmup_boundary(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T2-01: `--duration-s 0.0` completes `steady_steps >= 1` without division-by-zero."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_zero_dur.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "32",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--duration-s", "0.0",
            "--warmup-steps", "0",
            "--sync-interval", "1",
        ],
    )
    assert rc == 0, f"duration-s 0.0 failed: {stderr}"
    assert payload["benchmark"]["steady_steps"] >= 1


@pytest.mark.tier2
def test_f2_t2_02_m2_bench_sync_interval_multiple(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T2-02: `steady_steps` is an exact positive multiple of `--sync-interval 3`."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_sync3.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "32",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--duration-s", "0.05",
            "--warmup-steps", "1",
            "--sync-interval", "3",
        ],
    )
    assert rc == 0, f"sync-interval 3 failed: {stderr}"
    steps = int(payload["benchmark"]["steady_steps"])
    assert steps >= 3 and steps % 3 == 0


@pytest.mark.tier2
def test_f2_t2_03_m2_bench_skip_bench_purity_only(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F2-T2-03: `--skip-bench --self-check-purity` omits timed bench and still validates purity."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_skip_bench.json"
    rc, payload, stderr = _run_m2_bench(env, out_json, ["--skip-bench", "--self-check-purity"])
    assert rc == 0, f"skip-bench purity failed: {stderr}"
    assert "purity_check" in payload and payload["purity_check"]["op_purity_passed"] is True


@pytest.mark.tier2
def test_f2_t2_04_m2_bench_invalid_cli_flags_fail_fast(
    isolated_w102_env: tuple[Path, dict[str, str]],
) -> None:
    """F2-T2-04: Invalid `--device bogus` or `--complex-dim 65 --num-heads 4` exits non-zero fast."""
    _, env = isolated_w102_env
    require_target_script(BENCH_SCRIPT, "M2")
    for bad_args in (
        ["--device", "bogus", "--skip-bench"],
        ["--device", "cpu", "--complex-dim", "65", "--num-heads", "4", "--skip-bench"],
    ):
        proc = run_w102_cli(BENCH_SCRIPT, bad_args, env=env)
        assert proc.returncode != 0


@pytest.mark.tier2
def test_f2_t2_05_m2_ast_zero_forbidden_sync_and_cuda_traps() -> None:
    """F2-T2-05: M2 scripts and modules contain `0` `torch.tpu.synchronize` and `0` `.item()` in hot steps."""
    bench_p = require_target_script(BENCH_SCRIPT, "M2")
    src = bench_p.read_text(encoding="utf-8")
    assert "tpu.synchronize" not in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_hot_step":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in ("item", "cpu"), "Forbidden host sync in _run_hot_step"


# ==============================================================================
# Feature #4 (P1 Unbounded Algebraic Sharpness A_+ & Ramp) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f4_t1_01_step0_identity_at_braw_zero() -> None:
    """F4-T1-01: At `b_raw = 0.0`, `compute_beta_eff()` equals `beta_0` (`22.6274` at `d_c=1024`)."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg(d_model_ri=2048, proj_dim=32, vocab_size=240, vocab_pad=256)
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    beta_0 = float(ro.compute_beta_eff().detach())
    assert abs(beta_0 - EXPECTED_BETA0_DC1024) < 1.0e-3


@pytest.mark.tier1
def test_f4_t1_02_monotonic_and_constant_asymptotic_derivative() -> None:
    """F4-T1-02: `d(beta_eff)/d(b_raw)` approaches `2 * s * (beta_0 - beta_floor)` cleanly."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg(d_model_ri=2048, proj_dim=32, vocab_size=240, vocab_pad=256)
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    b_raw = _find_beta_raw_param(ro)
    expected_slope = 2.0 * BETA_SLOPE * EXPECTED_BETA0_DC1024 * (1.0 - BETA_FLOOR_FRAC)

    slopes: list[float] = []
    for val in (2.0, 10.0, 50.0):
        ro.zero_grad(set_to_none=True)
        with torch.no_grad():
            b_raw.fill_(val)
        be = ro.compute_beta_eff()
        be.sum().backward()
        assert b_raw.grad is not None
        slopes.append(float(b_raw.grad.detach()))
    assert slopes[0] < slopes[1] <= slopes[2] + 1.0e-4
    assert abs(slopes[-1] - expected_slope) / expected_slope < 1.0e-2


@pytest.mark.tier1
def test_f4_t1_03_unbounded_growth_past_legacy_ceiling() -> None:
    """F4-T1-03: `beta_eff` grows cleanly past `200.0` via gradient steps without ceiling stall."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg(d_model_ri=2048, proj_dim=32, vocab_size=240, vocab_pad=256)
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    b_raw = _find_beta_raw_param(ro)
    with torch.no_grad():
        b_raw.fill_(15.0)
    be = ro.compute_beta_eff()
    assert float(be.detach()) > 200.0
    assert torch.isfinite(be)


@pytest.mark.tier1
def test_f4_t1_04_beta_raw_100_step_freeze_and_400_ramp(deterministic_seed: int) -> None:
    """F4-T1-04: `b_raw` freezes for steps `1..100` (`delta == 0.0`) and ramps across `100..400`."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    b_raw = _find_beta_raw_param(toy.readout)
    b0 = float(b_raw.detach().clone())

    opt_bundle = opt_mod.build_wave102_xla_optimizers(
        toy, make_tiny_optim_cfg(beta_freeze_steps=100, beta_ramp_steps=400)
    )
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))

    for step in (1, 50, 100):
        toy.zero_grad(set_to_none=True)
        toy.forward_loss(idx, tgt).backward()
        opt_bundle["step_fn"](step)
        assert float(b_raw.detach()) == b0, f"b_raw changed during freeze at step {step}"

    for step in (101, 250, 400):
        toy.zero_grad(set_to_none=True)
        toy.forward_loss(idx, tgt).backward()
        opt_bundle["step_fn"](step)
    assert float(b_raw.detach()) != b0, "b_raw remained frozen after freeze window ended"


@pytest.mark.tier1
def test_f4_t1_05_unbounded_sharpness_op_purity(deterministic_seed: int) -> None:
    """F4-T1-05: `compute_beta_eff()` and `forward_loss()` dispatch `0` `exp`/`softplus`/`clamp_min`."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg()
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    assert_strict_quantum_purity(lambda: ro.forward_loss(h_ri, tgt) + ro.compute_beta_eff() * 0.01)


@pytest.mark.tier2
def test_f4_t2_01_extreme_negative_braw_stays_strictly_positive() -> None:
    """F4-T2-01: Extreme negative `b_raw = -1e4` remains strictly `>= beta_floor > 0` without NaN."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg()
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    b_raw = _find_beta_raw_param(ro)
    with torch.no_grad():
        b_raw.fill_(-1.0e4)
    be = float(ro.compute_beta_eff().detach())
    assert math.isfinite(be) and be > 0.0


@pytest.mark.tier2
def test_f4_t2_02_extreme_positive_braw_finite_in_bf16() -> None:
    """F4-T2-02: Extreme positive `b_raw = +1e4` stays finite under `bfloat16` autocast."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg()
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    b_raw = _find_beta_raw_param(ro)
    with torch.no_grad():
        b_raw.fill_(1.0e4)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        be = ro.compute_beta_eff()
    assert torch.isfinite(be).all() and float(be.detach()) > 1000.0


@pytest.mark.tier2
def test_f4_t2_03_high_beta_safety_above_300_finite_grads(deterministic_seed: int) -> None:
    """F4-T2-03: Loss and backward stay finite when `beta_eff > 300.0`."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg()
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    b_raw = _find_beta_raw_param(ro)
    with torch.no_grad():
        b_raw.fill_(80.0)
    assert float(ro.compute_beta_eff().detach()) > 300.0
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    loss = ro.forward_loss(h_ri, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach()) and b_raw.grad is not None and torch.isfinite(b_raw.grad).all()


@pytest.mark.tier2
def test_f4_t2_04_beta_schedule_boundary_steps_continuous(deterministic_seed: int) -> None:
    """F4-T2-04: Transition at `step=0, 99, 100, 101, 400, 401` executes smoothly with finite steps."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    for step in (0, 99, 100, 101, 400, 401):
        toy.zero_grad(set_to_none=True)
        loss = toy.forward_loss(idx, tgt)
        loss.backward()
        bundle["step_fn"](step)
        assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f4_t2_05_invalid_beta_floor_or_slope_raises() -> None:
    """F4-T2-05: Non-positive `beta_floor_ratio` or `beta_slope` raises `ValueError`."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    with pytest.raises(ValueError):
        ro_mod.Wave102UnboundedFactoredReadout(
            ro_mod.FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, beta_floor_ratio=0.0)
        )
    with pytest.raises(ValueError):
        ro_mod.Wave102UnboundedFactoredReadout(
            ro_mod.FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, beta_slope=-0.5)
        )


# ==============================================================================
# Feature #5 (P2 St(2048, 512) Factored Readout) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f5_t1_01_factored_512_parameter_reduction_and_stiefel_tag() -> None:
    """F5-T1-01: `proj_dim=512` cuts `d_model_ri=2048, vocab_pad=50304` params by `~73%` & routes `u_out` to StiefelMuon."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    ro_dense = ro_mod.Wave102UnboundedFactoredReadout(
        ro_mod.FactoredReadoutConfig(d_model_ri=2048, proj_dim=0, vocab_size=50257, vocab_pad=50304)
    )
    ro_fact = ro_mod.Wave102UnboundedFactoredReadout(
        ro_mod.FactoredReadoutConfig(d_model_ri=2048, proj_dim=512, vocab_size=50257, vocab_pad=50304)
    )
    n_dense = sum(p.numel() for p in ro_dense.parameters())
    n_fact = sum(p.numel() for p in ro_fact.parameters())
    ratio = n_fact / float(n_dense)
    assert 0.24 < ratio < 0.30, f"Expected ~73% reduction, got {n_fact} / {n_dense} = {ratio:.4f}"

    toy, _ = _build_tiny_readout_with_phase()
    u_out = getattr(toy.readout, "u_out", None)
    assert u_out is not None, "Factored readout must expose `u_out` Stiefel projection"
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    muon_ids = {id(p) for g in bundle["muon"].param_groups for p in g["params"]}
    adam_ids = {id(p) for g in bundle["adamw"].param_groups for p in g["params"]}
    assert id(u_out) in muon_ids and id(u_out) not in adam_ids, "u_out must route strictly to StiefelMuon"


@pytest.mark.tier1
def test_f5_t1_02_chunked_vs_unchunked_ce_parity(deterministic_seed: int) -> None:
    """F5-T1-02: Chunked `forward_loss` (`chunk_tokens=4`) matches unchunked (`chunk_tokens=256`)."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg_small = make_tiny_readout_cfg(chunk_tokens=4)
    cfg_full = make_tiny_readout_cfg(chunk_tokens=256)
    ro_a = ro_mod.Wave102UnboundedFactoredReadout(cfg_small)
    ro_b = ro_mod.Wave102UnboundedFactoredReadout(cfg_full)
    ro_b.load_state_dict(ro_a.state_dict(), strict=True)

    h_a = torch.randn((2, 16, TINY_DC * 2), dtype=torch.float32, requires_grad=True)
    h_b = h_a.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    la = ro_a.forward_loss(h_a, tgt)
    lb = ro_b.forward_loss(h_b, tgt)
    assert abs(float(la.detach()) - float(lb.detach())) < PARITY_ATOL_FP32
    la.backward()
    lb.backward()
    assert h_a.grad is not None and h_b.grad is not None
    assert float((h_a.grad - h_b.grad).abs().max()) < PARITY_ATOL_FP32


@pytest.mark.tier1
def test_f5_t1_03_eval_mode_equivalence_and_zero_host_sync(deterministic_seed: int) -> None:
    """F5-T1-03: `eval_mode=True` matches `eval_mode=False` and `forward_loss` has `0` `.item()`/`.cpu()`."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg())
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.float32)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    l_train = ro.forward_loss(h_ri, tgt, eval_mode=False)
    with torch.no_grad():
        l_eval = ro.forward_loss(h_ri, tgt, eval_mode=True)
    assert abs(float(l_train.detach()) - float(l_eval.detach())) < 1.0e-5

    src = (REPO_ROOT / "src" / "qdlblocks" / "layers" / "wave102_unbounded_factored_readout.py").read_text()
    assert "addmm_" not in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in ("item", "cpu", "bincount"), (
                        f"Forbidden host sync `{sub.func.attr}` in {node.name}"
                    )


@pytest.mark.tier1
def test_f5_t1_04_vocab_pad_masks_padding_columns(deterministic_seed: int) -> None:
    """F5-T1-04: Mutating padding vocab rows `[vocab_size : vocab_pad]` produces `0.0` loss delta."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(vocab_size=240, vocab_pad=256))
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.float32)
    tgt = torch.randint(0, 239, (2, 16))
    loss_before = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
    with torch.no_grad():
        for name, p in ro.named_parameters():
            if p.ndim == 2 and p.shape[0] == 256:
                p[240:256].add_(50.0)
    loss_after = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
    assert abs(loss_before - loss_after) < 1.0e-6


@pytest.mark.tier1
def test_f5_t1_05_factored_readout_op_purity(deterministic_seed: int) -> None:
    """F5-T1-05: Factored readout fwd+bwd passes `StrictQuantumDispatchMode` (`0` forbidden ops/`complex64`)."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg())
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    assert_strict_quantum_purity(lambda: ro.forward_loss(h_ri, tgt))


@pytest.mark.tier2
def test_f5_t2_01_unfactored_proj_dim_zero_fallback(deterministic_seed: int) -> None:
    """F5-T2-01: `proj_dim=0` unfactored fallback runs fwd+bwd cleanly with finite `FlopCounterMode`."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(proj_dim=0))
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.float32, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    with FlopCounterMode(display=False) as fc:
        loss = ro.forward_loss(h_ri, tgt)
        loss.backward()
    assert torch.isfinite(loss.detach()) and fc.get_total_flops() > 0


@pytest.mark.tier2
def test_f5_t2_02_tail_chunk_and_single_token_bt1() -> None:
    """F5-T2-02: `chunk_tokens > B*T` (`B=1, T=1` and `B=1, T=7`) execute cleanly."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(chunk_tokens=64))
    for seq_t in (1, 7):
        h_ri = torch.randn((1, seq_t, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
        tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, seq_t))
        loss = ro.forward_loss(h_ri, tgt)
        loss.backward()
        assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f5_t2_03_boundary_target_ids_zero_and_bos() -> None:
    """F5-T2-03: Boundary targets `0` and `TINY_BOS_TOKEN_ID` (`vocab_size - 1`) yield finite grads."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg())
    h_ri = torch.randn((1, 4, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.tensor([[0, TINY_BOS_TOKEN_ID, 0, TINY_BOS_TOKEN_ID]], dtype=torch.long)
    loss = ro.forward_loss(h_ri, tgt)
    loss.backward()
    for p in ro.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.tier2
def test_f5_t2_04_all_zero_hidden_input_stabilized() -> None:
    """F5-T2-04: All-zero `h_ri` input produces finite loss and finite gradients without NaN."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg())
    h_ri = torch.zeros((2, 8, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 8))
    loss = ro.forward_loss(h_ri, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach()) and h_ri.grad is not None and torch.isfinite(h_ri.grad).all()


@pytest.mark.tier2
def test_f5_t2_05_invalid_vocab_pad_or_dim_raises() -> None:
    """F5-T2-05: `vocab_pad < vocab_size` or mismatched `h_ri.shape[-1]` raises `ValueError`/`RuntimeError`."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    with pytest.raises((ValueError, RuntimeError)):
        ro_mod.Wave102UnboundedFactoredReadout(
            ro_mod.FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=128)
        )
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg())
    with pytest.raises((ValueError, RuntimeError)):
        ro.forward_loss(torch.randn((2, 8, 64)), torch.zeros((2, 8), dtype=torch.long))


# ==============================================================================
# Feature #6 (P3 CPU-Offloaded Fast/Slow EMA & Spectral Soup) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f6_t1_01_cpu_ema_shadows_reside_on_cpu(deterministic_seed: int) -> None:
    """F6-T1-01: CPU-offloaded Fast/Slow EMA shadows live strictly on `cpu`."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    assert ema is not None
    ema.update(step=16, total_steps=32)
    live_ptrs = {p.data_ptr() for p in toy.parameters()}
    if hasattr(ema, "cpu_shadow_tensors"):
        shadows = list(ema.cpu_shadow_tensors())
    else:
        shadows = _collect_tensors_recursive(ema)
    assert len(shadows) > 0, "Expected non-empty CPU EMA shadow tensors"
    assert all(tensor.device.type == "cpu" for tensor in shadows)
    assert all(tensor.data_ptr() not in live_ptrs for tensor in shadows), (
        "EMA shadow tensors must be distinct from live model parameters"
    )


@pytest.mark.tier1
def test_f6_t1_02_cpu_ema_update_every_16_cadence(deterministic_seed: int) -> None:
    """F6-T1-02: `update_every=16` returns `False` on non-multiples and `True` on step `16` / `total_steps`."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    assert ema.update(step=1, total_steps=32) is False
    assert ema.update(step=15, total_steps=32) is False
    assert ema.update(step=16, total_steps=32) is True
    assert ema.update(step=32, total_steps=32) is True


@pytest.mark.tier1
def test_f6_t1_03_s1_circular_phase_ema_antipodal_wrap(deterministic_seed: int) -> None:
    """F6-T1-03: $S^1$ circular `(cos, sin) -> atan2` averages `+3.10` and `-3.10` near `±pi`, not `0.0`."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    with torch.no_grad():
        toy.phase_table.phase_fp32.fill_(3.10)
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    ema.update(step=16, total_steps=32)
    with torch.no_grad():
        toy.phase_table.phase_fp32.fill_(-3.10)
    ema.update(step=32, total_steps=32)
    with ema.average_parameters():
        mean_cos = float(torch.cos(toy.phase_table.phase_fp32.detach()).mean())
        assert mean_cos < -0.90, f"Expected circular mean near ±pi (cos < -0.9), got cos={mean_cos}"


@pytest.mark.tier1
def test_f6_t1_04_wave83_riemannian_spectral_soup_preserves_sv(deterministic_seed: int) -> None:
    """F6-T1-04: `wave83` `riemannian_spectral` soup rescues Stiefel singular-value shrinkage."""
    _ = deterministic_seed
    q_a, _ = torch.linalg.qr(torch.randn(32, 32))
    q_b, _ = torch.linalg.qr(torch.randn(32, 32))
    sd_a = {"block.q_proj": q_a}
    sd_b = {"block.q_proj": q_b}
    blended_sd, metrics = interpolate_state_dicts_riemannian_or_linear(
        sd_a, sd_b, alpha=0.5, mode="riemannian_spectral"
    )
    svs = torch.linalg.svdvals(blended_sd["block.q_proj"].float())
    assert float((svs - 1.0).abs().max()) < 1.0e-4
    assert metrics["mean_trunk_sv_shrinkage_rescued"] > 0.0


@pytest.mark.tier1
def test_f6_t1_05_ema_export_and_int8_delta_zero(deterministic_seed: int) -> None:
    """F6-T1-05: Applying EMA shadow preserves lossless `Int8EquatorialPhaseTable` (`INT8_DELTA == 0.0`)."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    ema.update(step=16, total_steps=16)
    with ema.average_parameters():
        q = toy.phase_table.export_int8()
        idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 8))
        before = toy.phase_table(idx).clone()
        toy.phase_table.load_int8_(q)
        after = toy.phase_table(idx)
        assert float((before - after).detach().abs().max()) == 0.0


@pytest.mark.tier2
def test_f6_t2_01_exact_pi_boundary_no_nan(deterministic_seed: int) -> None:
    """F6-T2-01: Opposite phases `0.0` and `pi` never produce `atan2(0, 0)` NaN."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    with torch.no_grad():
        toy.phase_table.phase_fp32.fill_(math.pi - 1.0e-4)
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    ema.update(step=16, total_steps=32)
    with torch.no_grad():
        toy.phase_table.phase_fp32.fill_(-math.pi + 1.0e-4)
    ema.update(step=32, total_steps=32)
    with ema.average_parameters():
        assert torch.isfinite(toy.phase_table.phase_fp32).all()


@pytest.mark.tier2
def test_f6_t2_02_total_steps_lt_16_still_updates_on_final_step(deterministic_seed: int) -> None:
    """F6-T2-02: Runs shorter than `16` steps (`total_steps=5`) update EMA cleanly at final step `5`."""
    _ = deterministic_seed
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    toy, _ = _build_tiny_readout_with_phase()
    bundle = opt_mod.build_wave102_xla_optimizers(toy, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    assert ema.update(step=4, total_steps=5) is False
    assert ema.update(step=5, total_steps=5) is True


@pytest.mark.tier2
def test_f6_t2_03_zero_matrix_spectral_soup_no_nan() -> None:
    """F6-T2-03: Zero-valued matrices in `wave83` soup handle `W83_SVD_EPS` without NaN."""
    z = torch.zeros(16, 16)
    blended_sd, _ = interpolate_state_dicts_riemannian_or_linear({"m": z}, {"m": z}, alpha=0.5)
    assert torch.isfinite(blended_sd["m"]).all() and float(blended_sd["m"].abs().max()) == 0.0


@pytest.mark.tier2
def test_f6_t2_04_spectral_soup_alpha_endpoints_exact() -> None:
    """F6-T2-04: `alpha=0.0` returns `sd_a` and `alpha=1.0` returns `sd_b` identically."""
    sd_a = {"w": torch.randn(16, 16)}
    sd_b = {"w": torch.randn(16, 16)}
    out_0, _ = interpolate_state_dicts_riemannian_or_linear(sd_a, sd_b, alpha=0.0)
    out_1, _ = interpolate_state_dicts_riemannian_or_linear(sd_a, sd_b, alpha=1.0)
    assert torch.equal(out_0["w"], sd_a["w"])
    assert torch.equal(out_1["w"], sd_b["w"])


@pytest.mark.tier2
def test_f6_t2_05_spectral_soup_mismatched_keys_raise() -> None:
    """F6-T2-05: Mismatched keys or shapes between `sd_a` and `sd_b` raise `KeyError`/`ValueError`/`RuntimeError`."""
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        interpolate_state_dicts_riemannian_or_linear(
            {"w_a": torch.randn(8, 8)},
            {"w_b": torch.randn(8, 8)},
            alpha=0.5,
        )


# ==============================================================================
# Feature #11 (P8 GPU FP8 Readout & Cross-Hardware INT8 QAT) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f11_t1_01_cuda_fp8_device_gating_on_cpu() -> None:
    """F11-T1-01: `enable_cuda_fp8=True` on CPU either falls back to BF16/FP32 or raises clean device guard."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    cfg = make_tiny_readout_cfg(enable_cuda_fp8=True)
    ro = ro_mod.Wave102UnboundedFactoredReadout(cfg)
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    try:
        loss = ro.forward_loss(h_ri, tgt)
        loss.backward()
        assert torch.isfinite(loss.detach())
    except RuntimeError as exc:
        assert "cuda" in str(exc).lower() or "fp8" in str(exc).lower()


@pytest.mark.tier1
def test_f11_t1_02_symmetric_int8_ste_grad_flow_and_purity(deterministic_seed: int) -> None:
    """F11-T1-02: `enable_int8_ste=True` produces non-zero finite STE grads and `0` forbidden ops."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    assert_strict_quantum_purity(lambda: ro.forward_loss(h_ri, tgt))
    for p in ro.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.tier1
def test_f11_t1_03_int8_ste_with_equatorial_phase_table(deterministic_seed: int) -> None:
    """F11-T1-03: Pairing `enable_int8_ste=True` readout with `Int8EquatorialPhaseTable` preserves `INT8_DELTA == 0.0`."""
    _ = deterministic_seed
    toy, _ = _build_tiny_readout_with_phase(enable_int8_ste=True)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    toy.forward_loss(idx, tgt).backward()
    with torch.no_grad():
        q = toy.phase_table.export_int8()
        f0 = toy.forward_features(idx).clone()
        toy.phase_table.load_int8_(q)
        f1 = toy.forward_features(idx)
        assert float((f0 - f1).abs().max()) == 0.0


@pytest.mark.tier1
def test_f11_t1_04_unit_norm_w_eff_outlier_free_invariant() -> None:
    """F11-T1-04: Valid vocabulary rows remain unit-L2 normalized (coordinate magnitudes `<= 1.0`)."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    assert hasattr(ro, "normalized_vocab_weights"), "Expected `normalized_vocab_weights()` on readout"
    w_eff = ro.normalized_vocab_weights().detach()
    norms = w_eff[:TINY_VALID_VOCAB_SIZE].float().norm(dim=-1)
    assert torch.isfinite(norms).all()
    assert float((norms - 1.0).abs().max()) < 1.0e-3, (
        f"w_eff rows not unit-L2 normalized: {float(norms.min()):.4f}..{float(norms.max()):.4f}"
    )
    assert float(w_eff[:TINY_VALID_VOCAB_SIZE].float().abs().max()) <= 1.0 + 1.0e-4


@pytest.mark.tier1
def test_f11_t1_05_int8_ste_vs_bf16_bounded_quant_drift(deterministic_seed: int) -> None:
    """F11-T1-05: `enable_int8_ste=True` vs `False` shows bounded drift (`< 0.1` nats) on tiny inputs."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro_f = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=False))
    ro_q = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    ro_q.load_state_dict(ro_f.state_dict(), strict=True)
    h_ri = torch.randn((2, 16, TINY_DC * 2), dtype=torch.float32)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 16))
    with torch.no_grad():
        lf = float(ro_f.forward_loss(h_ri, tgt, eval_mode=True))
        lq = float(ro_q.forward_loss(h_ri, tgt, eval_mode=True))
    assert abs(lf - lq) < 0.1


@pytest.mark.tier2
def test_f11_t2_01_int8_ste_all_zero_vocab_row_no_nan() -> None:
    """F11-T2-01: All-zero row in `w_sub` with `enable_int8_ste=True` avoids `0 / 0` NaN."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    with torch.no_grad():
        ro.w_sub[0].zero_()
    h_ri = torch.randn((1, 4, TINY_DC * 2), dtype=torch.float32, requires_grad=True)
    tgt = torch.zeros((1, 4), dtype=torch.long)
    loss = ro.forward_loss(h_ri, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach()) and ro.w_sub.grad is not None and torch.isfinite(ro.w_sub.grad).all()


@pytest.mark.tier2
def test_f11_t2_02_int8_ste_padding_rows_remain_masked() -> None:
    """F11-T2-02: Padding rows `[vocab_size : vocab_pad]` remain ignored under `enable_int8_ste=True`."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    h_ri = torch.randn((1, 8, TINY_DC * 2), dtype=torch.float32)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 8))
    l0 = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
    with torch.no_grad():
        ro.w_sub[TINY_VALID_VOCAB_SIZE:].fill_(123.0)
    l1 = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
    assert abs(l0 - l1) < 1.0e-5


@pytest.mark.tier2
def test_f11_t2_03_fp8_and_int8_ste_simultaneous_deterministic() -> None:
    """F11-T2-03: Enabling both `enable_cuda_fp8=True` and `enable_int8_ste=True` resolves deterministically."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_cuda_fp8=True, enable_int8_ste=True))
    h_ri = torch.randn((1, 16, TINY_DC * 2), dtype=torch.bfloat16)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 16))
    try:
        l0 = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
        l1 = float(ro.forward_loss(h_ri, tgt, eval_mode=True).detach())
        assert l0 == l1
    except RuntimeError as exc:
        assert "cuda" in str(exc).lower() or "fp8" in str(exc).lower()


@pytest.mark.tier2
def test_f11_t2_04_non16_chunk_tokens_with_fp8_guard() -> None:
    """F11-T2-04: Non-16-aligned `chunk_tokens=17` with `enable_cuda_fp8=True` handles or rejects cleanly."""
    ro_mod = require_target_module(READOUT_MOD, "M2")
    try:
        ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(chunk_tokens=17, enable_cuda_fp8=True))
        h_ri = torch.randn((1, 17, TINY_DC * 2), dtype=torch.bfloat16)
        tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 17))
        loss = ro.forward_loss(h_ri, tgt, eval_mode=True)
        assert torch.isfinite(loss)
    except (ValueError, RuntimeError) as exc:
        msg = str(exc).lower()
        assert any(tok in msg for tok in ("cuda", "fp8", "chunk", "16", "align")), (
            f"Unexpected exception for chunk_tokens=17 with enable_cuda_fp8=True: {exc}"
        )


@pytest.mark.tier2
def test_f11_t2_05_int8_ste_eval_mode_deterministic(deterministic_seed: int) -> None:
    """F11-T2-05: Repeated `eval_mode=True` calls with `enable_int8_ste=True` are bitwise identical."""
    _ = deterministic_seed
    ro_mod = require_target_module(READOUT_MOD, "M2")
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_int8_ste=True))
    h_ri = torch.randn((2, 8, TINY_DC * 2), dtype=torch.float32)
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 8))
    with torch.no_grad():
        l0 = float(ro.forward_loss(h_ri, tgt, eval_mode=True))
        l1 = float(ro.forward_loss(h_ri, tgt, eval_mode=True))
    assert l0 == l1


# ==============================================================================
# Feature #13 (P10 Contingent JAX/Pallas Gate) — 3 Gate Tests
# ==============================================================================
@pytest.mark.tier1
def test_f13_g01_p0_cache_telemetry_defers_p10_behind_p0b_gate() -> None:
    """F13-G01: Real `P0` `.cache` telemetry (`<35%` MFU, `<300s` compile) grounds `P0b` before `P10`."""
    plan_txt = (REPO_ROOT / "EXPERIMENT_PLAN_122.md").read_text(encoding="utf-8")
    assert "35.0%" in plan_txt and "300.0s" in plan_txt and "P0b" in plan_txt and "P10" in plan_txt
    require_target_script(BENCH_SCRIPT, "M2")

    for fname in (
        "w101_torchtpu_v5e1_bench.json",
        "w101_torchtpu_v5e1_v65536.json",
        "w101_torchtpu_v5e1_opt.json",
        "w101_torchtpu_v5e1_smoke_sync2.json",
    ):
        data = json_loads_strict_rfc8259((REPO_ROOT / ".cache" / fname).read_text(encoding="utf-8"))
        bench = data["benchmark"]
        mfu_pct = float(bench["mfu_pct"])
        compile_wall_s = float(bench["compile_wall_s"])
        assert 0.0 < mfu_pct < TPU_V5E1_MIN_MODEL_MFU_PCT, f"{fname} mfu_pct={mfu_pct}"
        assert compile_wall_s < P10_MAX_COMPILE_WALL_S, f"{fname} compile_wall_s={compile_wall_s}"


@pytest.mark.tier1
def test_f13_g02_p0b_bench_cli_emits_mfu_compile_and_peak_hbm_for_gate(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F13-G02: `bench_wave102_pallas_mfu.py` emits `mfu_pct`, `compile_wall_s`, & `peak_hbm_gb` for P0b/P10."""
    _, env = isolated_w102_env
    out_json = tmp_path / "m2_p10_gate_metrics.json"
    rc, payload, stderr = _run_m2_bench(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "64",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--duration-s", "0.05",
            "--warmup-steps", "1",
            "--sync-interval", "1",
            "--self-check-purity",
        ],
    )
    assert rc == 0, f"M2 P0b gate CLI failed (rc={rc}): {stderr}"
    bench = payload["benchmark"]
    assert math.isfinite(float(bench["mfu_pct"]))
    assert math.isfinite(float(bench["compile_wall_s"]))
    assert float(bench["tpu_v5e1_peak_tflops"]) == TPU_V5E1_PEAK_TFLOPS
    assert int(bench["nan_steps"]) == 0
    assert "peak_hbm_gb" in bench


@pytest.mark.tier1
def test_f13_g03_m2_modules_do_not_import_qdlblocks_jax() -> None:
    """F13-G03: Wave 102 PyTorch M1/M2 modules contain zero AST `qdlblocks_jax` imports."""
    for rel in (
        "src/qdlblocks/kernels/tpu_pallas_born_attn.py",
        "src/qdlblocks/layers/wave102_unbounded_factored_readout.py",
        "src/qdlblocks/optim/wave102_xla_optimizers.py",
        BENCH_SCRIPT,
    ):
        p = REPO_ROOT / rel
        assert p.is_file(), f"[M2] Missing {rel}"
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("qdlblocks_jax"), f"Unexpected qdlblocks_jax import in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("qdlblocks_jax"), f"Unexpected qdlblocks_jax import in {rel}"
