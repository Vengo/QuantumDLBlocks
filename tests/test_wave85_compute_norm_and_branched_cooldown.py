"""Unit & regression tests for Wave 85 Track A (Active Compute & Eval Normalizer) and Track B (Branched Cooldown)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
    infer_active_dense_params_m,
    split_homogeneous_trajectory_and_official_10m,
)
from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
    VALID_FINEWEB_VOCAB_SIZE,
)
from qdlblocks.benchmarks.experiment_logger import (
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.wave79_fused_schur_and_induction_baton import FusedUnifiedBatonConfig
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import Wave80ScaleVariantKind
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import Wave81AcceleratedConfig
from qdlblocks.benchmarks.wave82_deep_wide_900m_baton import Wave82ScaleVariantKind
from qdlblocks.benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import (
    load_quantum_baton_checkpoint_polymorphic,
    precondition_optimizers_zero_shock,
)
from qdlblocks.benchmarks.wave83b_value_embed_and_gated_unet_baton import (
    BosonActivationKind,
    UNetSkipRoutingKind,
    Wave83BArchSpec,
    Wave83BValueEmbedGatedUNetBatonLM,
)
from qdlblocks.benchmarks.wave84_lindblad_denoiser_and_riemannian_flow import (
    RiemannianRefinementKind,
    build_wave84_denoiser_adapter,
)
from qdlblocks.benchmarks.wave85_branched_cooldown_counterfactual import (
    Fixed128StreamCounterfactualStreamer,
    W85_BRANCH_RAMP_INIT_FRAC,
    Wave85BranchedCooldownSpec,
    Wave85BranchedRuntimeSpec,
    advance_streamer_to_parent_offset,
    compute_branched_wsd_lr_multiplier,
)
from qdlblocks.benchmarks.wave85_unified_12l_ketflow_2048_runner import (
    W85C_MAX_FINEWEB_SHARDS,
    W85C_SEQ_LEN_2048,
    Wave85CKetFlowSpeedrunConfig,
    Wave85CRuntimeSpec,
    build_w85c_d2_ketflow_spec,
    discover_multi_shard_fineweb_paths,
    resolve_w85c_micro_batch_size,
)


def _write_synthetic_fineweb_shard(path: Path, num_tokens: int = 16_384) -> Path:
    header = np.zeros(FINEWEB_HEADER_INT32_COUNT, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = num_tokens
    rng = np.random.default_rng(42)
    toks = rng.integers(0, 256, size=(num_tokens,), dtype=np.uint16)
    toks[::128] = FINEWEB_BOS_TOKEN_ID
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(toks.tobytes())
    return path


class _UntiedWithVEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.wte_ket = nn.Embedding(512, 32)
        self.ve_banks = nn.ModuleList([nn.Embedding(512, 32), nn.Embedding(512, 32)])
        self.trunk = nn.Linear(32, 32, bias=False)
        self.lm_head = nn.Linear(32, 500, bias=False)


class _WeightTiedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.wte = nn.Embedding(512, 32)
        self.trunk = nn.Linear(32, 32, bias=False)
        self.lm_head = nn.Linear(32, 512, bias=False)
        self.lm_head.weight = self.wte.weight


def test_active_dense_param_accounting_untied_vs_tied() -> None:
    untied = _UntiedWithVEModel()
    bd_u = count_active_dense_and_sparse_params(untied)
    assert bd_u.sparse_lookup_params == 3 * 512 * 32
    assert bd_u.trunk_dense_params == 32 * 32
    assert bd_u.lm_head_dense_params == 500 * 32
    assert bd_u.active_dense_params == (32 * 32 + 500 * 32)
    assert bd_u.total_params == bd_u.active_dense_params + bd_u.sparse_lookup_params

    tied = _WeightTiedModel()
    bd_t = count_active_dense_and_sparse_params(tied)
    assert bd_t.sparse_lookup_params == 0
    assert bd_t.active_dense_params == bd_t.total_params == (512 * 32 + 32 * 32)


def test_infer_active_dense_params_parity_w82_w83b_w83c_w84c() -> None:
    w82_act = infer_active_dense_params_m(
        "w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd",
        {
            "params_M": 227.7602,
            "embed_dim": 1024,
            "architecture_summary": "W82 S4 (8L, d=512 / D=1024, T=1024) (227.76M total, 124.79M trunk)",
        },
    )
    w83b_act = infer_active_dense_params_m(
        "w83b_w82_s4_d512_8l_t1024_ve3_leaky_gatedskip_900m_wsd",
        {
            "params_M": 382.3046,
            "embed_dim": 1024,
            "architecture_summary": "W83B (8L, d=512, ve=3) (382.30M total, 124.80M trunk, 257.51M vocab)",
        },
    )
    w83c_act = infer_active_dense_params_m(
        "w83c_d512_12l_t1024_ve3_b256k_cd35_900m_wsd",
        {
            "params_M": 441.0271,
            "embed_dim": 1024,
            "architecture_summary": "W83C (12L, d=512, ve=3) (441.03M total, 183.52M trunk)",
        },
    )
    w84c_act = infer_active_dense_params_m(
        "w84c_8l_d512_quantum_denoiser_900m_wsd",
        {
            "params_M": 390.7588,
            "embed_dim": 1024,
            "architecture_summary": "W84C (8L, d=512, ve=3) (390.76M total, 133.25M trunk)",
        },
    )
    assert abs(w82_act - 176.25) < 0.05
    assert abs(w83b_act - 176.26) < 0.05
    assert abs(w82_act - w83b_act) / w82_act < 0.001
    assert abs(w83c_act - 234.98) < 0.05
    assert abs(w84c_act - 184.71) < 0.05


def test_split_homogeneous_trajectory_and_logger_official_10m_no_spike(tmp_path: Path) -> None:
    legacy_evals = [
        {"step": 10987, "tokens_M": 890.044, "val_ce": 3.3636, "top1_acc": 37.83},
        {"step": 11063, "tokens_M": 900.006, "val_ce": 3.3570, "top1_acc": 37.89},
        {"step": 11063, "tokens_M": 900.006, "val_ce": 3.4177, "top1_acc": 37.27},
    ]
    clean_evals, off_summary = split_homogeneous_trajectory_and_official_10m(
        legacy_evals,
        raw_payload={},
        active_dense_params_m=176.2595,
    )
    assert len(clean_evals) == 2
    assert clean_evals[-1]["val_ce"] == 3.3570
    assert off_summary is not None
    assert off_summary["val_ce"] == 3.4177
    assert abs(clean_evals[-1]["compute_tflops"] - compute_active_dense_tflops(176.2595, 900.006)) < 1.0

    logger = StandardizedExperimentLogger(
        ExperimentIntentSpec(
            run_key="test_w85_logger_separation",
            wave_id="W85",
            plan_id="EXPERIMENT_PLAN_106",
            task_domain="micro_verification",
            hypothesis_intent="Verify 16K vs 10.49M logger separation.",
            architecture_summary="2L test model (10.0M total, 5.0M active dense)",
            hardware_budget="CPU",
            batch_size=4,
            seq_len=64,
            total_steps=10,
            target_tokens_M=1.0,
            params_M=10.0,
            active_dense_params_M=5.0,
        ),
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    logger.log_eval(10, {"tokens_M": 1.0, "val_ce": 3.3500, "top1_acc": 38.0})
    logger.log_official_shard0(10, {"tokens_M": 1.0, "val_ce": 3.4200, "top1_acc": 37.2})
    res = logger.finalize()
    assert len(res["evals"]) == 1
    assert res["evals"][-1]["val_ce"] == 3.3500
    assert res["official_10m_val_ce"] == 3.4200
    assert "[OFFICIAL_SHARD0_10M" in logger.log_path.read_text(encoding="utf-8")


def test_branched_schedule_cursor_preservation_and_zero_shock_precond(tmp_path: Path) -> None:
    lr_s1 = compute_branched_wsd_lr_multiplier(1, 100, 16, start_lr_mult=1.60, end_lr_floor=0.01)
    lr_s16 = compute_branched_wsd_lr_multiplier(16, 100, 16, start_lr_mult=1.60, end_lr_floor=0.01)
    lr_s58 = compute_branched_wsd_lr_multiplier(58, 100, 16, start_lr_mult=1.60, end_lr_floor=0.01)
    lr_s100 = compute_branched_wsd_lr_multiplier(100, 100, 16, start_lr_mult=1.60, end_lr_floor=0.01)
    assert abs(lr_s1 - W85_BRANCH_RAMP_INIT_FRAC * 1.60) < 1e-6
    assert abs(lr_s16 - 1.60) < 1e-6
    assert lr_s16 > lr_s58 > lr_s100
    assert abs(lr_s100 - 0.01) < 1e-6

    shard_file = _write_synthetic_fineweb_shard(tmp_path / "fineweb_synth.bin", num_tokens=32_768)
    streamer = Fixed128StreamCounterfactualStreamer(
        shard_paths=(shard_file,),
        packing_mode="bos_aligned_100pct",
        max_streams=4,
    )
    parent_mock = {
        "evals": [
            {"step": 0, "tokens_M": 0.0},
            {"step": 4, "tokens_M": (4 * 2 * 32) / 1e6},
            {"step": 8, "tokens_M": (4 * 2 * 32 + 4 * 4 * 32) / 1e6},
        ]
    }
    off_info = advance_streamer_to_parent_offset(
        streamer=streamer,
        start_tokens=4 * 2 * 32 + 4 * 4 * 32,
        seq_len=32,
        parent_results=parent_mock,
    )
    assert off_info["mode"] == "exact_parent_bos_replay"
    assert off_info["min_cursor_advance_tokens"] > 0
    assert len(streamer.stream_cursors) == 4

    # Requesting 2x max_streams (8 rows vs 4 cursors) must NOT append extra cursors!
    xb, yb, _ = streamer.sample_sequential_batch(1, batch_size=8, seq_len=32, device=torch.device("cpu"))
    assert xb.shape == (8, 32)
    assert yb.shape == (8, 32)
    assert len(streamer.stream_cursors) == 4

    # Verify polymorphic checkpoint load + zero-shock optimizer preconditioning (max_weight_diff == 0.0)
    cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=32,
        num_layers=2,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=False,
        attn_backend="eager_sdpa",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S2_D384_6L_T1024,
        precision_mode="bf16_padded",
        rms_matched_schur=True,
        compile_backbone=False,
        num_layers_override=2,
    )
    arch_spec = Wave83BArchSpec(
        scale_variant=Wave82ScaleVariantKind.S2_D384_6L_T1024,
        boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
        unet_skip_mode=UNetSkipRoutingKind.SCALAR_LEGACY,
        num_ve_banks=1,
        precision_mode="bf16_padded",
        compile_backbone=False,
        compile_epilogue=False,
    )
    tiny_model = Wave83BValueEmbedGatedUNetBatonLM(cfg=cfg, w81_cfg=w81_cfg, arch_spec=arch_spec)
    ckpt_file = tmp_path / "tiny_w83b_600m.pt"
    torch.save(
        {
            "run_key": "w83b_tiny_test",
            "variant": "w82_s2_d384_6l_t1024",
            "precision_mode": "bf16_padded",
            "rms_matched_schur": True,
            "w83b_arch_spec": {
                "scale_variant": "w82_s2_d384_6l_t1024",
                "boson_activation": "monotone_leaky_boson",
                "unet_skip_mode": "scalar_legacy",
                "num_ve_banks": 1,
                "wsd_min_lr_floor": 0.01,
            },
            "complex_dim": 32,
            "num_layers": 2,
            "seq_len": 32,
            "tokens_consumed": 1024,
            "model_state_dict": tiny_model.state_dict(),
        },
        ckpt_file,
    )
    loaded_model, adapter, meta = load_quantum_baton_checkpoint_polymorphic(
        ckpt_file, device=torch.device("cpu")
    )
    assert meta["complex_dim"] == 32
    adapter.micro_batch_size = 2
    max_diff = precondition_optimizers_zero_shock(
        adapter=adapter,
        streamer=streamer,
        precond_steps=2,
        batch_seqs=4,
        seq_len=32,
    )
    assert max_diff == 0.0
    # Verify configs instantiate cleanly with <= 8 fields
    spec = Wave85BranchedCooldownSpec(run_key="w85_unit", checkpoint_path=ckpt_file)
    rt = Wave85BranchedRuntimeSpec(micro_batch_size=2, precond_steps=2, ramp_steps=2)
    assert spec.end_lr_floor == 0.01
    assert rt.precond_steps == 2


def test_wave85c_d2_ketflow_2048_spec_multishard_and_fwd_bwd(tmp_path: Path) -> None:
    cfg_12l = Wave85CKetFlowSpeedrunConfig()
    rt_12l = Wave85CRuntimeSpec()
    diff_12l = build_w85c_d2_ketflow_spec(cfg_12l)
    assert cfg_12l.seq_len == W85C_SEQ_LEN_2048 == 2048
    assert rt_12l.max_shards == W85C_MAX_FINEWEB_SHARDS == 18
    assert diff_12l.refinement_mode == RiemannianRefinementKind.AUX_SCORE_ONLY_S0
    assert diff_12l.lindblad_tau_max == 0.0
    assert resolve_w85c_micro_batch_size(torch.device("cpu"), 8, 2048, 12) == 8

    # Verify >9 shards (1..12) are discovered cleanly
    for idx in range(1, 13):
        _write_synthetic_fineweb_shard(tmp_path / f"fineweb_train_{idx:06d}.bin", num_tokens=2048)
    found_12 = discover_multi_shard_fineweb_paths(max_shards=18, cache_dir=tmp_path)
    assert len(found_12) == 12

    # Verify D2 Ket-Flow model forward+backward + T=2048 RoPE cache + active dense param accounting
    tiny_cfg = Wave85CKetFlowSpeedrunConfig(
        run_key="w85c_cpu_smoke",
        num_layers=4,
        complex_dim=32,
        num_ve_banks=2,
        seq_len=128,
        target_tokens=1024,
        max_batch_tokens=256,
    )
    adapter = build_wave84_denoiser_adapter(
        diff_spec=build_w85c_d2_ketflow_spec(tiny_cfg),
        precision_mode="bf16_padded",
        device=torch.device("cpu"),
        micro_batch_size=2,
        warmup_steps=2,
        wsd_cooldown_fraction=0.35,
        compile_cuda=False,
        seed=7,
    )
    cos_2k, sin_2k = adapter.w84_model._get_rope_cos_sin(2048, torch.device("cpu"))
    assert cos_2k.shape == (1, 1, 2048, 16)
    assert sin_2k.shape == (1, 1, 2048, 16)

    bd = count_active_dense_and_sparse_params(adapter.model)
    assert bd.sparse_lookup_params > bd.active_dense_params
    assert adapter.w84_model.score_refiner is not None
    assert adapter.w84_model.score_refiner.num_flow_steps == 0

    xb = torch.randint(0, 256, (2, 128), dtype=torch.long)
    yb = torch.randint(0, 256, (2, 128), dtype=torch.long)
    tr_loss, lr_mult = adapter.train_step_at_tau(xb, yb, step=1, tau_progress=0.1)
    assert np.isfinite(tr_loss)
    assert lr_mult > 0.0
    assert adapter.w84_model._last_denoise_loss_value > 0.0

