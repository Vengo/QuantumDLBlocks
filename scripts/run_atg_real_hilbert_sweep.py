#!/usr/bin/env python3
"""ATG-Guided Real vs. Complex Hilbert Space Born-Attention Pre-Flight & `200M`-Token Sweep Runner.

When to Use This Script:
- `--preflight`: Run Triton/eager numerical parity, Gate G4 (`StrictQuantumDispatchMode`), short-side
  Gram audit (`QKV/O/MLP/p_tail`), Guardrail #1 vacuum-floor + Step-1/Step-2 `Q/K` grad-norm parity,
  1-step CUDA stage-time breakdown, and compiled steady `tok/s` + MFU (`71.0 TFLOP/s` BF16) + VRAM.
- Default (training): Run `200M`-token (or `--target-tokens`) `8L × d_real=2048` `Arm B2`, `B1-poly`,
  or `B1-pure` on a single RTX 3090 (`250W`), with `16K -> 32K -> 64K` dynamic batch ramp, `Lin50%`
  cooldown, `14` zero-overlap FineWeb shards, `Rep64K` trajectory (raw + EMA), and Official `10.49M`
  Shard-0 (`baseline` + `P4` continuous carry) evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.option26_calibration import query_gpu_power_limit_w  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _load_source_slice,
    _open_token_source,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.kernels.atg_real_born_triton import (  # noqa: E402
    TritonRealBornConfig,
    _eager_real_born_attn,
    _eager_real_born_attn_unnorm,
    triton_real_born_attn,
    triton_real_born_attn_unnorm,
)
from qdlblocks.layers.atg_pass2_modules import (  # noqa: E402
    SR2_SAMPLED_SWITCH_TAU,
    AtgSampledFlatHomodyneReadout,
    EOSBestFitMultiShardStreamer,
)
from qdlblocks.layers.atg_pass3_modules import (  # noqa: E402
    AtgMultiOffsetBornCopyHead,
    compute_group_grad_norms,
    run_pass3_calibration_audit,
)
from qdlblocks.layers.atg_pass4_sparse import SR4_SPARSE_NUM_ROWS_4M  # noqa: E402
from qdlblocks.layers.atg_pass6_walsh_cplm import AtgWalsh4HCplmCopyHead  # noqa: E402
from qdlblocks.layers.atg_pass7_modules import (  # noqa: E402
    SR7_ARMS,
    SR7_LOCAL_GQA_KV_HEADS,
    SR7_LOCAL_WINDOW_SIZE,
    SR7_SPLIT_SPARSE_ARMS,
    SR8A_TST_SWITCH_TAU,
    SR8B_COPY_PLATEAU_END_TAU,
    SR_TST_ARMS,
    AtgRealGQAProj,
    AtgUncappedSplitGatedSparseTable,
    collect_split_sparse_gate_diag,
    resolve_decoupled_copy_lr_mult,
    verify_tst_zero_target_leakage,
)
from qdlblocks.layers.atg_pass9_modules import (  # noqa: E402
    SR9_ARMS,
    SR10_ARMS,
    AtgEngramL2FourOrderSparseTable,
    collect_engram4_gate_diag,
    verify_tst_cplm_zero_target_leakage,
)
from qdlblocks.layers.atg_pass11_modules import (  # noqa: E402
    SR13_ARMS,
    SR15_ARMS,
    SR_CANON_ARMS,
    build_sr_pass11_13_optim_cfg,
    collect_canon_and_weight_rms_diag,
    collect_g1_attn_gate_diag,
    collect_legacy_sr2a_copy_diag,
    collect_resformer_v0_diag,
    summarize_aux_and_grad_diag,
    verify_model_canon_bos_isolation,
)
from qdlblocks.layers.atg_pass15_carry_eval import (  # noqa: E402
    evaluate_official_10m_atg_carry_kv,
    verify_carry_kv_2x128_vs_1x256_parity,
)
from qdlblocks.layers.atg_pass15_modules import (  # noqa: E402
    AtgEngram3DepthFullProjSparseTable,
    collect_born_sharpness_diag,
    collect_engram3d_gate_diag,
)
from qdlblocks.layers.atg_speedrun_blocks import (  # noqa: E402
    check_real_kernel_parity,
    measure_mudd_rms_ratios,
    measure_qk_grad_norms,
)
from qdlblocks.models.atg_real_hilbert_gpt import (  # noqa: E402
    ATG_DEFAULT_D_ATTN,
    ATG_DEFAULT_D_C,
    ATG_DEFAULT_MAX_SEQ_LEN,
    ATG_DEFAULT_MLP_D_HID,
    ATG_DEFAULT_N_HEADS,
    ATG_DEFAULT_ROPE_BASE,
    ATG_DEFAULT_WINDOW_SIZE,
    ATG_RTX3090_PEAK_BF16_TF,
    ATG_VALID_ARMS,
    AtgRealHilbertConfig,
    AtgRealHilbertGPT,
    AtgTiedHomodynePlusReadout,
    init_atg_real_hilbert_model,
    profile_atg_one_step_cuda,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    W110_CUDA_VALID_VOCAB,
    W110_CUDA_VOCAB_PAD,
    Wave110CudaReadoutConfig,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    W110_OPT_EMA_HORIZON_TOKENS,
    W110_OPT_EMA_UPDATE_TOKENS,
    Wave110CudaAsyncManifoldEma,
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
)
from scripts.eval_wave110_cuda import (  # noqa: E402
    W110_CUDA_EVAL_PPL_CAP,
    CudaEvalConfig,
    evaluate_official_10m_cuda,
    evaluate_rep64k_cuda,
)
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GIB_DIVISOR,
    discover_fineweb_train_shards,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ATG_WAVE_ID: str = "ATG_3090"
ATG_PLAN_ID: str = "ATG_REAL_VS_COMPLEX_HILBERT"
ATG_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "atg_real_hilbert"
ATG_WARMUP_FRAC: float = 0.02
ATG_COOLDOWN_START_FRAC: float = 0.50
ATG_SR_COOLDOWN_START_FRAC: float = 0.35
ATG_SR_MIN_LR_MULT: float = 0.10
ATG_BRAMP_TO_32K_FRAC: float = 0.20
ATG_BRAMP_TO_64K_FRAC: float = 0.45
ATG_STEADY_SKIP_STEPS: int = 8
ATG_SPEEDRUN_ARMS: tuple[str, ...] = ("sr0_c2_nowy", "sr1_mudd_anvil2", "sr1a_anvil2", "sr1b_mudd_norm", "sr2a_cplm_copy", "sr2b_sampled_flat", "sr3a_cplm_flat", "sr3b_cplm2h_flat", "sr4a_cplm4h_flat", "sr4b_sparse_signtrick", "sr5a_cplm4h_sparse", "sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity", "sr7a_w136_k1_sssl_gqa_split", "sr7b_tst_s2_to_s1", "sr8a_sr6b_tst_tau25", "sr8b_sr7b_repaired_decoupled_cplm", "sr9a_w138_m1_engram_l2", "sr9b_tst_s2_active_cplm") + SR10_ARMS + SR_CANON_ARMS
ATG_TWIN_RAIL_ARMS: tuple[str, ...] = ("sr1_mudd_anvil2", "sr1a_anvil2", "sr2a_cplm_copy", "sr2b_sampled_flat", "sr3a_cplm_flat", "sr3b_cplm2h_flat", "sr4a_cplm4h_flat", "sr4b_sparse_signtrick", "sr5a_cplm4h_sparse", "sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity", "sr7a_w136_k1_sssl_gqa_split", "sr7b_tst_s2_to_s1", "sr8a_sr6b_tst_tau25", "sr8b_sr7b_repaired_decoupled_cplm", "sr9a_w138_m1_engram_l2", "sr9b_tst_s2_active_cplm") + SR10_ARMS + SR_CANON_ARMS
ATG_SR6_PARITY_ARMS: tuple[str, ...] = ("sr6a_parity_8l768", "sr6b_w134_full_parity", "sr7a_w136_k1_sssl_gqa_split", "sr7b_tst_s2_to_s1", "sr8a_sr6b_tst_tau25", "sr8b_sr7b_repaired_decoupled_cplm", "sr9a_w138_m1_engram_l2", "sr9b_tst_s2_active_cplm") + SR10_ARMS + SR_CANON_ARMS
ATG_SR6_L0_MUON_LR: float = 0.015
ATG_SR6_L0_ADAM_LR: float = 0.00045
ATG_SR6_MTP_WEIGHT: float = 0.20
ATG_SR6_MTP_SKIP_TAU: float = 0.35


@dataclass(frozen=True)
class AtgSweepRunConfig:
    """Bundled configuration for ATG Step 1 & Speedrun sweep runs (`<= 8` fn args)."""

    arm: str
    target_tokens: int = 200_000_000
    micro_batch_size: int = 4
    grad_accum: int = 2
    batch_ramp: str = "16k_32k_64k"
    schedule: str = "linear_50pct"
    rope_base: float = ATG_DEFAULT_ROPE_BASE
    vac_scale_override: float = 0.0
    grad_ckpt: bool = False
    num_shards: int = 14
    seed: int = 1337
    run_key: str = ""
    json_out: Path | None = None
    skip_step0_official: bool = False
    d_c: int = 0
    d_attn: int = 0
    n_heads: int = 0
    mlp_d_hid: int = 0
    num_ve_banks: int = 0
    tail_ema_start_frac: float = 0.0
    sparse_num_rows: int = SR4_SPARSE_NUM_ROWS_4M
    sampled_switch_tau: float = SR2_SAMPLED_SWITCH_TAU
    sparse_min_mult: float = 0.0
    mtp_weight: float = -1.0
    mtp_skip_tau: float = -1.0


def _build_atg_model_cfg(rcfg: AtgSweepRunConfig) -> AtgRealHilbertConfig:
    """Resolve `AtgRealHilbertConfig` with Wave 127/133/134/136/138/139 speedrun defaults."""
    is_sr = rcfg.arm in ATG_SPEEDRUN_ARMS
    is_sr7_trunk = (rcfg.arm in SR7_SPLIT_SPARSE_ARMS) or (rcfg.arm in ("sr9a_w138_m1_engram_l2", "sr10a_engram_l2_n1_rms_gqa256") + SR_CANON_ARMS)
    is_h3 = rcfg.arm in ("sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity", "sr10b_sr6b_trunk_engram_l2_n1") or is_sr7_trunk or rcfg.arm in SR_TST_ARMS
    is_sr6 = rcfg.arm in ATG_SR6_PARITY_ARMS
    d_c = int(rcfg.d_c) if int(rcfg.d_c) > 0 else (384 if is_h3 else (512 if is_sr else ATG_DEFAULT_D_C))
    d_attn = int(rcfg.d_attn) if int(rcfg.d_attn) > 0 else (512 if is_sr else ATG_DEFAULT_D_ATTN)
    n_heads = int(rcfg.n_heads) if int(rcfg.n_heads) > 0 else (4 if is_sr else ATG_DEFAULT_N_HEADS)
    mlp_d_hid = int(rcfg.mlp_d_hid) if int(rcfg.mlp_d_hid) > 0 else (1536 if is_h3 else ATG_DEFAULT_MLP_D_HID)
    n_ve = int(rcfg.num_ve_banks) if int(rcfg.num_ve_banks) > 0 else (8 if is_sr6 else 4)
    mtp_w = float(rcfg.mtp_weight) if float(rcfg.mtp_weight) >= 0.0 else (ATG_SR6_MTP_WEIGHT if rcfg.arm in ("sr6b_w134_full_parity", "sr7a_w136_k1_sssl_gqa_split", "sr9a_w138_m1_engram_l2") + SR10_ARMS + SR_CANON_ARMS else 0.0)
    mtp_tau = float(rcfg.mtp_skip_tau) if float(rcfg.mtp_skip_tau) > 0.0 else (SR8A_TST_SWITCH_TAU if rcfg.arm == "sr8a_sr6b_tst_tau25" else ATG_SR6_MTP_SKIP_TAU)
    win_sz = SR7_LOCAL_WINDOW_SIZE if is_sr7_trunk else ATG_DEFAULT_WINDOW_SIZE
    n_kv = SR7_LOCAL_GQA_KV_HEADS if is_sr7_trunk else 0
    ro_cfg = Wave110CudaReadoutConfig(readout_mode="a2_s2", d_model_ri=2 * d_c, vocab_size=W110_CUDA_VALID_VOCAB, vocab_pad=W110_CUDA_VOCAB_PAD, tail_dim=d_c)
    return AtgRealHilbertConfig(
        arm=rcfg.arm, d_c=d_c, d_attn=d_attn, n_heads=n_heads, mlp_d_hid=mlp_d_hid, num_ve_banks=n_ve,
        window_size=win_sz, rope_base=float(rcfg.rope_base), vac_scale_override=float(rcfg.vac_scale_override),
        grad_checkpoint_blocks=bool(rcfg.grad_ckpt), sparse_num_rows=int(rcfg.sparse_num_rows),
        sampled_switch_tau=float(rcfg.sampled_switch_tau), mtp_weight=mtp_w, mtp_skip_tau=mtp_tau,
        local_gqa_kv_heads=n_kv, readout_cfg=ro_cfg,
    )


def _build_atg_optim_cfg(arm: str) -> Wave110CudaOptimConfig:
    """Resolve `Wave110CudaOptimConfig` (`L0` + narrow-width boost for `SR-6..13`, Update-Cautious WD for `SR-11..13`)."""
    p11_13 = build_sr_pass11_13_optim_cfg(arm, ATG_SR6_L0_MUON_LR, ATG_SR6_L0_ADAM_LR)
    if p11_13 is not None:
        return p11_13
    if arm in ATG_SR6_PARITY_ARMS:
        return Wave110CudaOptimConfig(
            muon_lr=ATG_SR6_L0_MUON_LR, adam_lr=ATG_SR6_L0_ADAM_LR, use_twin_rail_muon=True, allow_narrow_width_boost=True,
            sparse_gate_1x_lr=(arm in ("sr8b_sr7b_repaired_decoupled_cplm", "sr9a_w138_m1_engram_l2", "sr9b_tst_s2_active_cplm") + SR10_ARMS),
        )
    return Wave110CudaOptimConfig(use_twin_rail_muon=(arm in ATG_TWIN_RAIL_ARMS))


def _resolve_atg_sched_mult(prog_frac: float, schedule: str) -> float:
    """Pure schedule LR multiplier (`0..1`, decoupled from batch-size `b_mult`)."""
    cd_start = ATG_SR_COOLDOWN_START_FRAC if schedule == "linear_65pct_min10" else ATG_COOLDOWN_START_FRAC
    if prog_frac < ATG_WARMUP_FRAC:
        return 0.05 + 0.95 * (prog_frac / ATG_WARMUP_FRAC)
    if schedule == "flat" or prog_frac <= cd_start:
        return 1.0
    if schedule == "linear_65pct_min10":
        u = min(1.0, max(0.0, (prog_frac - cd_start) / (1.0 - cd_start)))
        return max(ATG_SR_MIN_LR_MULT, 1.0 - (1.0 - ATG_SR_MIN_LR_MULT) * u)
    u = min(1.0, max(0.0, (prog_frac - cd_start) / (1.0 - cd_start)))
    return max(0.0, 1.0 - u) if schedule == "linear_50pct" else 0.5 * (1.0 + math.cos(math.pi * u))


def resolve_atg_batch_and_lr(
    prog_frac: float,
    batch_ramp: str,
    schedule: str,
    mb: int,
    base_ga: int,
    seq_len: int,
) -> tuple[int, float]:
    """Return `(cur_ga, lr_mult)` for token progress `prog_frac in [0, 1]`."""
    mb_tok = max(1, int(mb) * int(seq_len))
    if batch_ramp == "10_20_70_64k_ref":
        # Pass 6 TPU W134 parity: 10% 16K -> 20% 32K -> 70% 64K, LR anchored at 64K (b_mult: 0.5 -> 0.707 -> 1.0).
        if prog_frac < 0.10:
            cur_ga, b_mult = max(1, 16_384 // mb_tok), 0.5
        elif prog_frac < 0.30:
            cur_ga, b_mult = max(1, 32_768 // mb_tok), 1.0 / math.sqrt(2.0)
        else:
            cur_ga, b_mult = max(1, 65_536 // mb_tok), 1.0
    elif batch_ramp == "16k_32k_64k":
        if prog_frac < ATG_BRAMP_TO_32K_FRAC:
            cur_ga, b_mult = max(1, 16_384 // mb_tok), 1.0
        elif prog_frac < ATG_BRAMP_TO_64K_FRAC:
            cur_ga, b_mult = max(1, 32_768 // mb_tok), math.sqrt(2.0)
        else:
            cur_ga, b_mult = max(1, 65_536 // mb_tok), 2.0
    else:
        cur_ga, b_mult = int(base_ga), 1.0
    return cur_ga, _resolve_atg_sched_mult(prog_frac, schedule) * b_mult


def _run_with_ema_weights_atg(
    model: AtgRealHilbertGPT,
    ema: Wave110CudaAsyncManifoldEma,
    fn: Any,
) -> Any:
    if (not ema.initialized) or ema.pending_tokens > 0:
        ema.maybe_update(model, 0, force=True)
    ema_sd = ema.export_state_dict()
    param_map = dict(model.named_parameters())
    live_cpu: dict[str, Tensor] = {}
    try:
        with torch.no_grad():
            for k, v_ema in ema_sd.items():
                if k in param_map:
                    p = param_map[k]
                    live_cpu[k] = p.data.detach().cpu().clone()
                    p.data.copy_(v_ema.to(device=p.device, dtype=p.dtype))
        return fn()
    finally:
        with torch.no_grad():
            for k, v_live in live_cpu.items():
                p = param_map[k]
                p.data.copy_(v_live.to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def _evaluate_atg_rep64k(
    model: AtgRealHilbertGPT,
    precomputed_ro: dict[str, Tensor],
    seq_len: int,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate `Rep64K` (`65,536` tok) cleanly for `A2+S2`, flat readouts, and `SR-2a` copy head."""
    use_custom = isinstance(model.readout, (AtgTiedHomodynePlusReadout, AtgSampledFlatHomodyneReadout)) or getattr(model, "copy_head", None) is not None
    if not use_custom:
        return evaluate_rep64k_cuda(model, precomputed_ro, seq_len, batch_size)
    dev = next(model.parameters()).device
    eff_seq = int(seq_len) if (SHARD0_OFFICIAL_BLOCK_LEN_2048 % int(seq_len) == 0) else 1024
    x_all, y_all = load_representative_shard0_64k_eval_pack(seq_len=eff_seq)
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    n_seqs, b_step = int(x_all.size(0)), max(1, int(batch_size))
    t0 = time.perf_counter()
    tot_nll, tot_hits, tot_tok = 0.0, 0, 0
    for b0 in range(0, n_seqs, b_step):
        b1 = min(n_seqs, b0 + b_step)
        xb = x_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        yb = y_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        nll_c, hits_c, tok_c = model.eval_batch_ce_and_top1(xb, yb, precomputed_ro)
        tot_nll += nll_c
        tot_hits += hits_c
        tot_tok += tok_c
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
    }


@torch.no_grad()
def _evaluate_atg_official_10m(
    model: AtgRealHilbertGPT,
    precomputed_ro: dict[str, Tensor],
    eval_cfg: CudaEvalConfig,
) -> dict[str, float]:
    """Evaluate Official `10,485,760` Shard-0 tokens cleanly for `A2+S2`, flat readouts, and `SR-2a` copy head."""
    use_custom = isinstance(model.readout, (AtgTiedHomodynePlusReadout, AtgSampledFlatHomodyneReadout)) or getattr(model, "copy_head", None) is not None
    if not use_custom:
        return evaluate_official_10m_cuda(model, precomputed_ro, eval_cfg)
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    opened = _open_token_source(eval_cfg.val_path)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    t_fixed = min(max(1, int(eval_cfg.seq_len)), n_avail)
    b_max = max(1, int(eval_cfg.batch_size))
    tokens_per_batch = b_max * t_fixed
    n_target = min(int(eval_cfg.max_eval_tokens), (n_avail // t_fixed) * t_fixed)
    if n_target < t_fixed:
        n_target = min(n_avail, int(eval_cfg.max_eval_tokens))
    t0 = time.perf_counter()
    tot_nll, tot_hits, tot_tok = 0.0, 0, 0
    for offset in range(0, n_target, tokens_per_batch):
        take = min(tokens_per_batch, n_target - offset)
        b_cur, t_cur = (max(1, take // t_fixed), t_fixed) if take >= t_fixed else (1, take)
        span = b_cur * t_cur
        if span < 1:
            break
        seq = _load_source_slice(opened, offset, offset + span + 1, v_eff, dev)
        xb = seq[:-1].view(b_cur, t_cur).contiguous()
        yb = seq[1:].view(b_cur, t_cur).contiguous()
        nll_c, hits_c, tok_c = model.eval_batch_ce_and_top1(xb, yb, precomputed_ro)
        tot_nll += nll_c
        tot_hits += hits_c
        tot_tok += tok_c
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
    }


def run_preflight(rcfg: AtgSweepRunConfig) -> dict[str, Any]:
    """Run parity, Gate G4, short-side Gram audit, Q/K grad check, 1-step profiler, and compiled tok/s."""
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(rcfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(rcfg.seed)
        torch.cuda.empty_cache()

    parity = check_real_kernel_parity(dev) if dev.type == "cuda" else {}

    # Gate G4 check on compact model (exact op graph, fast)
    g4_cfg = AtgRealHilbertConfig(
        arm=rcfg.arm, d_c=128, d_attn=128, n_heads=4, num_layers=2, mlp_d_hid=384, num_ve_banks=2,
        max_seq_len=64, window_size=32, use_triton_attn=False,
        mtp_weight=(ATG_SR6_MTP_WEIGHT if rcfg.arm in ("sr6b_w134_full_parity", "sr7a_w136_k1_sssl_gqa_split", "sr9a_w138_m1_engram_l2") + SR10_ARMS + SR_CANON_ARMS else 0.0),
        local_gqa_kv_heads=(SR7_LOCAL_GQA_KV_HEADS if (rcfg.arm in SR7_SPLIT_SPARSE_ARMS or rcfg.arm in ("sr9a_w138_m1_engram_l2", "sr10a_engram_l2_n1_rms_gqa256") + SR_CANON_ARMS) else 0),
        readout_cfg=Wave110CudaReadoutConfig(d_model_ri=256, tail_dim=128, head_vocab=1024, num_clusters=8, cluster_cap=64, vocab_size=1500, vocab_pad=1536, chunk_tokens=64),
    )
    g4_m = init_atg_real_hilbert_model(g4_cfg, seed=rcfg.seed, device=dev)
    gx = torch.randint(0, 1500, (2, 64), device=dev, dtype=torch.long)
    gy = torch.randint(0, 1500, (2, 64), device=dev, dtype=torch.long)
    with StrictQuantumDispatchMode():
        gl = g4_m.forward_loss(gx, gy, eval_mode=False)
        gl.backward()
        if getattr(g4_m, "tst_s2_active", False):
            g4_m.tst_s2_active = False
            g4_m.mtp_active = False
            g4_m.forward_loss(gx, gy, eval_mode=False).backward()
    del g4_m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cfg = _build_atg_model_cfg(rcfg)
    model = init_atg_real_hilbert_model(cfg, seed=rcfg.seed, device=dev)
    opt = Wave110CudaRiemannianOptimizer(model, d_c=int(cfg.d_c), cfg=_build_atg_optim_cfg(cfg.arm))
    gram_rows = opt.audit_short_side_grams()
    for r in gram_rows:
        m_d, n_d = int(r["shape"][-2]), int(r["shape"][-1])
        assert int(r["gram_dim"]) == min(m_d, n_d), f"Gram violation: {r}"

    mb, ga_n = int(rcfg.micro_batch_size), int(rcfg.grad_accum)
    xb = torch.randint(0, 50257, (mb, ATG_DEFAULT_MAX_SEQ_LEN), device=dev, dtype=torch.long)
    yb = torch.randint(0, 50257, (mb, ATG_DEFAULT_MAX_SEQ_LEN), device=dev, dtype=torch.long)

    # Guardrail #1: Q/K grad norm audit (fresh model copy via step 1 & step 2)
    qk_grad_stats = measure_qk_grad_norms(model, opt, xb, yb)
    ht_parity: dict[str, float] | None = None
    if isinstance(model.readout, AtgSampledFlatHomodyneReadout):
        with torch.no_grad():
            h_s, _ = model.forward_features(xb[:1, :256], eval_mode=True)
            hf_s = h_s.float()
            xc_s = (hf_s * torch.rsqrt((hf_s * hf_s).sum(dim=-1, keepdim=True) + 1.0e-6)).to(h_s.dtype)
            yb_s = yb[:1, :256]
            model.readout.sampled_mode = False
            l_full = float(model.readout.forward_loss(xc_s, yb_s, eval_mode=False).item())
            model.readout.sampled_mode = True
            l_k_all = float(model.readout.forward_loss(xc_s, yb_s, eval_mode=False, k_override=model.readout.valid_vocab).item())
            mc_vals = [float(model.readout.forward_loss(xc_s, yb_s, eval_mode=False).item()) for _ in range(16)]
            ht_parity = {
                "loss_full_50257": round(l_full, 6),
                "loss_ht_k_all": round(l_k_all, 6),
                "k_all_abs_err": round(abs(l_full - l_k_all), 8),
                "mc16_k4096_mean": round(sum(mc_vals) / len(mc_vals), 6),
                "mc16_k4096_err": round(abs((sum(mc_vals) / len(mc_vals)) - l_full), 6),
            }

    # 1-step eager/Triton stage-time breakdown (exact event markers per component)
    stage_prof = profile_atg_one_step_cuda(model, opt, xb, yb, n_warmup=2, n_measure=4) if dev.type == "cuda" else {}

    # Compiled steady-state throughput & peak VRAM check
    sparse_preflight: dict[str, Any] | None = None
    if getattr(model, "sparse_table", None) is not None:
        bos_leak = float(model.sparse_table.verify_bos_isolation(int(cfg.bos_token_id)))
        assert bos_leak == 0.0, f"Sparse <BOS> isolation violation: max_leak={bos_leak}"
        sparse_preflight = {"bos_max_leak": bos_leak, "opt_mode": model.sparse_table.opt_mode, **model.sparse_table.inspect_stats()}
        if "sparse_table.gate_proj.weight" in opt.buckets:
            sparse_preflight["gate_proj_bucket"] = opt.buckets["sparse_table.gate_proj.weight"]
        if "sparse_table.gate_proj_x0.weight" in opt.buckets:
            sparse_preflight["gate_proj_x0_bucket"] = opt.buckets["sparse_table.gate_proj_x0.weight"]
            sparse_preflight["gate_proj_l2_bucket"] = opt.buckets["sparse_table.gate_proj_l2.weight"]
    walsh_bos_leak: float | None = None
    if isinstance(model.copy_head, AtgWalsh4HCplmCopyHead):
        walsh_bos_leak = float(model.copy_head.verify_walsh_bos_isolation(int(cfg.bos_token_id)))
        assert walsh_bos_leak == 0.0, f"Walsh <BOS> isolation violation: max_leak={walsh_bos_leak}"
    canon_audit: dict[str, Any] | None = None
    if cfg.arm in SR_CANON_ARMS:
        canon_audit = verify_model_canon_bos_isolation(model, int(cfg.bos_token_id))
        assert canon_audit["canon_bos_leak_max"] == 0.0, f"Canon <BOS> leak: {canon_audit}"
        canon_audit["canon_bucket"] = opt.buckets.get("blocks.0.canon_a.weight")
        canon_audit["canon_e_bucket"] = opt.buckets.get("sparse_table.canon_e.weight")
        canon_audit["use_update_cautious_wd"] = bool(opt.cfg.use_update_cautious_wd)
        canon_audit["muon_wd"] = float(opt.cfg.muon_wd)
        canon_audit["head_wd"] = float(opt.cfg.head_wd)
        canon_audit["phase_wd"] = float(opt.cfg.phase_wd)
        canon_audit["sparse_gate_wd"] = float(opt.cfg.sparse_gate_wd)
    tst_leak_audit: dict[str, float] | None = None
    if cfg.arm in SR_TST_ARMS:
        tst_leak_audit = verify_tst_zero_target_leakage(model, int(cfg.bos_token_id))
        assert tst_leak_audit["tst_target_leak_max"] == 0.0, f"TST target leak: {tst_leak_audit}"
        assert tst_leak_audit["tst_bos_leak_max"] == 0.0, f"TST <BOS> leak: {tst_leak_audit}"
        if cfg.arm == "sr9b_tst_s2_active_cplm":
            cplm_leak = verify_tst_cplm_zero_target_leakage(model, int(cfg.bos_token_id))
            assert cplm_leak["tst_cplm_target_leak_max"] == 0.0, f"TST CPLM target leak: {cplm_leak}"
            assert cplm_leak["tst_cplm_gate_leak_max"] == 0.0, f"TST CPLM gate leak: {cplm_leak}"
            tst_leak_audit.update(cplm_leak)

    if cfg.arm in SR15_ARMS:
        carry_par = verify_carry_kv_2x128_vs_1x256_parity(model, int(cfg.bos_token_id))
        assert carry_par["carry_2x128_vs_1x256_nll_mean_diff"] < 2.0e-5, f"carry_kv mean parity failed: {carry_par}"
        assert carry_par["carry_2x128_vs_1x256_nll_max_diff"] < 5.0e-5, f"carry_kv max parity failed: {carry_par}"
        assert carry_par["carry_2x128_vs_1x256_xc_max_diff"] < 2.0e-5, f"carry_kv xc parity failed: {carry_par}"
        assert carry_par["carry_1x256_vs_std_ce_diff"] < 2.0e-5, f"carry_kv std parity failed: {carry_par}"
        if canon_audit is not None:
            canon_audit["carry_kv_parity"] = carry_par
            canon_audit["engram_proj_bucket"] = opt.buckets.get("sparse_table.engram_proj_e0.weight")
            canon_audit["sharpness_bucket"] = opt.buckets.get("readout.sharpness_proj.weight")
    model.enable_compiled_blocks(dynamic=False)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t_acc, tok_acc = 0.0, 0
    step_toks_pf = mb * ga_n * ATG_DEFAULT_MAX_SEQ_LEN
    for s_i in range(1, 13):
        if model.tst_s2_active:
            model.tst_s2_offset = s_i & 1
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        opt.zero_grad()
        if getattr(model, "sparse_table", None) is not None:
            model.sparse_table.clear_pending_grads()
        for _ in range(ga_n):
            loss = model.forward_loss(xb, yb, eval_mode=False)
            (loss / float(ga_n)).backward()
        opt.step(lr_mult=1.0)
        if getattr(model, "sparse_table", None) is not None:
            sp_m = 0.30 if s_i == 12 else 1.0
            model.sparse_table.apply_pending_step(sp_m, step_total_tokens=step_toks_pf)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        if s_i > 4:
            t_acc += dt
            tok_acc += step_toks_pf

    tok_s = float(tok_acc) / max(1.0e-6, t_acc)
    gflops = model.compute_analytical_gflops_per_tok(ATG_DEFAULT_MAX_SEQ_LEN)
    mfu_pct = 100.0 * (tok_s * gflops["total_gf"] / 1000.0) / ATG_RTX3090_PEAK_BF16_TF
    peak_gib = float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR if dev.type == "cuda" else 0.0
    full50k_peak_gib: float | None = None
    full50k_ga4_tok_s: float | None = None
    if isinstance(model.readout, AtgSampledFlatHomodyneReadout) and dev.type == "cuda":
        ga_stress = max(ga_n, 4)
        stress_toks = mb * ga_stress * ATG_DEFAULT_MAX_SEQ_LEN
        if model.mtp_unitary is not None or model.tst_s2_active:
            opt.zero_grad()
            if getattr(model, "sparse_table", None) is not None:
                model.sparse_table.clear_pending_grads()
            for _ in range(ga_stress):
                (model.forward_loss(xb, yb, eval_mode=False) / float(ga_stress)).backward()
            opt.step(lr_mult=1.0)
            if getattr(model, "sparse_table", None) is not None:
                model.sparse_table.apply_pending_step(1.0, step_total_tokens=stress_toks)
            model.mtp_active = False
            model.tst_s2_active = False
        model.readout.sampled_mode = False
        t_f0 = 0.0
        for f_i in range(3):
            if f_i == 1:
                torch.cuda.synchronize(dev)
                t_f0 = time.perf_counter()
            opt.zero_grad()
            if getattr(model, "sparse_table", None) is not None:
                model.sparse_table.clear_pending_grads()
            for _ in range(ga_stress):
                loss_f = model.forward_loss(xb, yb, eval_mode=False)
                (loss_f / float(ga_stress)).backward()
            opt.step(lr_mult=1.0)
            if getattr(model, "sparse_table", None) is not None:
                model.sparse_table.apply_pending_step(0.30, step_total_tokens=stress_toks)
        torch.cuda.synchronize(dev)
        full50k_ga4_tok_s = round(float(2 * stress_toks) / max(1.0e-6, time.perf_counter() - t_f0), 1)
        full50k_peak_gib = round(float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR, 3)
        model.readout.sampled_mode = True
        if model.mtp_unitary is not None:
            model.mtp_active = True
        if cfg.arm in SR_TST_ARMS:
            model.tst_s2_active = True
    if sparse_preflight is not None and getattr(model, "sparse_table", None) is not None:
        sparse_preflight.update(model.sparse_table.inspect_stats())

    # Unique gram summary
    gram_summary: dict[str, dict[str, Any]] = {}
    for r in gram_rows:
        k_tag = f"{r['bucket']}:{r['shape']}"
        gram_summary[k_tag] = {"gram_dim": r["gram_dim"], "flipped": r["flipped"], "count": gram_summary.get(k_tag, {}).get("count", 0) + 1}

    res = {
        "preflight": True,
        "arm": cfg.arm,
        "d_real": 2 * int(cfg.d_c),
        "d_attn": int(cfg.d_attn),
        "mlp_d_hid": int(cfg.mlp_d_hid),
        "sampled_switch_tau": float(cfg.sampled_switch_tau),
        "vac_scale": cfg.resolved_vac_scale(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "gpu_power_limit_w": query_gpu_power_limit_w(dev),
        "gate_g4_passed": True,
        "kernel_parity_fp32": parity,
        "param_counts": model.count_params_breakdown(),
        "analytical_gflops_per_tok": gflops,
        "tokens_for_0p2250_ef": int(round(0.2250e9 / max(1.0e-6, float(gflops["total_gf"])))),
        "short_side_gram_audit": gram_summary,
        "qk_grad_norms": qk_grad_stats,
        "ht_sampled_vs_full_parity": ht_parity,
        "one_step_stage_breakdown": stage_prof,
        "compiled_steady_tok_per_s": round(tok_s, 1),
        "compiled_mfu_pct_vs_71t": round(mfu_pct, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "full50k_ga4_peak_vram_gib": full50k_peak_gib,
        "full50k_ga4_tok_per_s": full50k_ga4_tok_s,
        "walsh_bos_max_leak": walsh_bos_leak,
        "canon_preflight_audit": canon_audit,
        "tst_leak_audit": tst_leak_audit,
        "resolved_optim_lrs": opt.lrs,
        "sparse_table_preflight": sparse_preflight,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_atg_sweep(rcfg: AtgSweepRunConfig) -> dict[str, Any]:
    """Run full ATG Step 1 FineWeb training with `Rep64K` trajectory & Official `10.49M` (baseline + carry)."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(rcfg.seed))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(rcfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    resolved_key = rcfg.run_key.strip() or f"atg_8l{2*(rcfg.d_c or (512 if rcfg.arm in ATG_SPEEDRUN_ARMS else 1024))}_{rcfg.arm}_{rcfg.schedule}_{int(round(rcfg.target_tokens / 1e6))}m"
    cfg = _build_atg_model_cfg(rcfg)
    power_w = query_gpu_power_limit_w(dev)
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    model = init_atg_real_hilbert_model(cfg, seed=int(rcfg.seed), device=dev)
    opt = Wave110CudaRiemannianOptimizer(model, d_c=int(cfg.d_c), cfg=_build_atg_optim_cfg(cfg.arm))
    ema = Wave110CudaAsyncManifoldEma(horizon_tokens=W110_OPT_EMA_HORIZON_TOKENS, update_every_tokens=W110_OPT_EMA_UPDATE_TOKENS)
    ema85 = Wave110CudaAsyncManifoldEma(horizon_tokens=8_388_608, update_every_tokens=1_048_576) if cfg.arm in SR13_ARMS else None
    tail_ema_seeded, tail_ema85_seeded = False, False
    cwd_step500_diag: dict[str, Any] | None = None
    cwd_final_diag: dict[str, Any] | None = None
    counts = model.count_params_breakdown()
    gflops = model.compute_analytical_gflops_per_tok(ATG_DEFAULT_MAX_SEQ_LEN)

    ro_tag = (
        "Flat-Tied-2b-HomodynePlus"
        if cfg.arm == "o26_readout"
        else ("StratHT-Sampled-to-Full-Flat" if isinstance(model.readout, AtgSampledFlatHomodyneReadout) else "A2+S2")
    )
    intent = ExperimentIntentSpec(
        run_key=resolved_key,
        wave_id=ATG_WAVE_ID,
        plan_id=ATG_PLAN_ID,
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"ATG 8Lx{2*int(cfg.d_c)}r {cfg.arm} (vac_scale={cfg.resolved_vac_scale():.5f}, tau_full={cfg.sampled_switch_tau:.2f}, bramp={rcfg.batch_ramp}, {rcfg.schedule}) at {power_w}W.",
        architecture_summary=f"ATG 8Lx{2*int(cfg.d_c)}r mlp={cfg.mlp_d_hid}r {cfg.arm} A1-RealMLP + Real-QKV/O + {ro_tag}",
        hardware_budget=f"{hw_name} ({power_w}W local RTX 3090)",
        batch_size=int(rcfg.micro_batch_size) * int(rcfg.grad_accum),
        seq_len=ATG_DEFAULT_MAX_SEQ_LEN,
        total_steps=max(1, int(rcfg.target_tokens) // (int(rcfg.micro_batch_size) * int(rcfg.grad_accum) * ATG_DEFAULT_MAX_SEQ_LEN)),
        target_tokens_M=round(float(rcfg.target_tokens) / 1.0e6, 3),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_dense_params"]) / 1.0e6, 3),
        embed_dim=2 * int(cfg.d_c),
        num_layers=int(cfg.num_layers),
        arch_family="atg_real_hilbert",
        schedule=rcfg.schedule,
    )
    logger = StandardizedExperimentLogger(intent)
    val_path = DEFAULT_FINEWEB_VAL_PATH
    eval_bsz = max(2, min(4, int(rcfg.micro_batch_size)))
    eval_cfg = CudaEvalConfig(val_path=val_path, max_eval_tokens=DEFAULT_SHARD0_VAL_TOKENS, batch_size=eval_bsz, seq_len=ATG_DEFAULT_MAX_SEQ_LEN)

    try:
        # Step-0 zero-data-peek verification
        model.eval()
        ro0 = model.prepare_eval_readout()
        with _TrainingShardReadSpy() as spy:
            s0_rep = _evaluate_atg_rep64k(model, ro0, ATG_DEFAULT_MAX_SEQ_LEN, eval_bsz)
            s0_off = None if rcfg.skip_step0_official else _evaluate_atg_official_10m(model, ro0, eval_cfg)
        assert len(spy.violations) == 0, f"Step-0 spy violations: {spy.violations}"
        print(
            f"[{resolved_key}] Step 0 Rep64K={s0_rep['ce']:.4f} "
            f"Off10M={s0_off['ce'] if s0_off else 'skip'} spy_violations=0 "
            f"active_dense={counts['active_dense_params']/1e6:.2f}M sparse={counts['sparse_phase_params']/1e6:.2f}M "
            f"GF/tok={gflops['total_gf']:.4f}",
            flush=True,
        )
        logger.log_eval(0, {"val_ce": float(s0_rep["ce"]), "val_ppl": float(s0_rep["ppl"]), "top1_acc": float(s0_rep["top1"]), "tokens_M": 0.0})

        train_shards = discover_fineweb_train_shards(max_shards=int(rcfg.num_shards))
        streamer: Any = (
            EOSBestFitMultiShardStreamer(shard_paths=train_shards, max_streams=64)
            if isinstance(model.readout, AtgSampledFlatHomodyneReadout)
            else BOSAlignedMultiShardStreamer(shard_paths=train_shards, packing_mode="bos_aligned_100pct", max_streams=64)
        )
        model.enable_compiled_blocks(dynamic=False)
        full_ro_switched = False
        grad_ratio_hist: list[dict[str, float]] = []
        step500_sparse_diag: dict[str, Any] | None = None
        tst_trace: list[dict[str, Any]] = []
        tst_post_rep_logged = False

        target_m = round(float(rcfg.target_tokens) / 1.0e6, 3)
        grid = (10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 330.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0)
        ms_list = [m for m in grid if m < target_m - 0.1] + [target_m]
        ms_tok = [int(round(m * 1.0e6)) for m in ms_list]
        off_eval_set = (150, 330, 500, 700, 900) if target_m > 400.0 else (150, 250, 300, 500)
        ms_idx = 0
        tokens_seen, step_idx, train_wall_s = 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        last_ga = -1
        milestones: list[dict[str, Any]] = []
        mb = int(rcfg.micro_batch_size)
        seq_len = ATG_DEFAULT_MAX_SEQ_LEN

        while tokens_seen < int(rcfg.target_tokens):
            step_idx += 1
            prog = float(tokens_seen) / float(max(1, int(rcfg.target_tokens)))
            if float(rcfg.tail_ema_start_frac) > 0.0 and (not tail_ema_seeded) and prog >= float(rcfg.tail_ema_start_frac):
                ema.reset(horizon_tokens=W110_OPT_EMA_HORIZON_TOKENS, update_every_tokens=1_048_576)
                ema.maybe_update(model, 0, force=True)
                tail_ema_seeded = True
                print(f"[{resolved_key}][TAIL EMA SEEDED @ {tokens_seen/1e6:.2f}M] prog={prog:.3f}", flush=True)
            if ema85 is not None and (not tail_ema85_seeded) and prog >= 0.85:
                ema85.reset(horizon_tokens=8_388_608, update_every_tokens=1_048_576)
                ema85.maybe_update(model, 0, force=True)
                tail_ema85_seeded = True
                print(f"[{resolved_key}][TAIL EMA85 SEEDED @ {tokens_seen/1e6:.2f}M] prog={prog:.3f}", flush=True)
            if isinstance(model.readout, AtgSampledFlatHomodyneReadout) and (not full_ro_switched) and prog >= float(cfg.sampled_switch_tau):
                model.readout.sampled_mode = False
                full_ro_switched = True
                print(f"[{resolved_key}][READOUT SWITCH SAMPLED->FULL 50,304 @ {tokens_seen/1e6:.2f}M] prog={prog:.3f} (tau={cfg.sampled_switch_tau:.2f})", flush=True)
            if model.tst_s2_active and prog >= float(cfg.mtp_skip_tau):
                model.eval()
                pre_rep = _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz)
                pre_ema = _run_with_ema_weights_atg(model, ema, lambda: _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz))
                model.tst_s2_active = False
                model.mtp_active = False
                tst_trace.append({"event": "pre_switch_rep64k", "step": step_idx, "tokens_M": round(tokens_seen / 1e6, 4), "raw_ce": pre_rep["ce"], "ema_ce": pre_ema["ce"]})
                print(f"[{resolved_key}][TST SWITCH s=2->s=1 @ {tokens_seen/1e6:.2f}M] prog={prog:.3f} pre_Rep64K(raw/ema)={pre_rep['ce']:.4f}/{pre_ema['ce']:.4f}", flush=True)
            elif model.mtp_unitary is not None and model.mtp_active and (not model.tst_s2_active) and prog >= float(cfg.mtp_skip_tau):
                model.mtp_active = False
                print(f"[{resolved_key}][MTP t+2 DROPPED @ {tokens_seen/1e6:.2f}M] prog={prog:.3f} (tau={cfg.mtp_skip_tau:.2f})", flush=True)
            if model.tst_s2_active:
                model.tst_s2_offset = step_idx & 1
            cur_ga, lr_mult = resolve_atg_batch_and_lr(prog, rcfg.batch_ramp, rcfg.schedule, mb, int(rcfg.grad_accum), seq_len)
            sched_mult = _resolve_atg_sched_mult(prog, rcfg.schedule)
            if cur_ga != last_ga:
                print(f"[{resolved_key}][BATCH RAMP @ {tokens_seen/1e6:.2f}M] ga={cur_ga} eff_tok={mb*cur_ga*seq_len:,} lr_mult={lr_mult:.4f}", flush=True)
                last_ga = cur_ga

            eff_seqs = mb * cur_ga
            step_toks = eff_seqs * seq_len
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(step_idx=step_idx - 1, batch_size=eff_seqs, seq_len=seq_len, device=torch.device("cpu"))
            xb_dev = xb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)
            yb_dev = yb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)

            t0 = time.perf_counter()
            model.train()
            opt.zero_grad()
            if model.sparse_table is not None:
                model.sparse_table.clear_pending_grads()
            loss_acc = 0.0
            w_ga = 1.0 / float(cur_ga)
            for g_i in range(cur_ga):
                s0, s1 = g_i * mb, (g_i + 1) * mb
                mb_loss = model.forward_loss(xb_dev[s0:s1], yb_dev[s0:s1], eval_mode=False)
                (mb_loss * w_ga).backward()
                loss_acc += float(mb_loss.detach().item()) * w_ga
            gn_grp = compute_group_grad_norms(model) if (step_idx == 1 or step_idx % 100 == 0) else None
            if gn_grp is not None:
                grad_ratio_hist.append(gn_grp)
            copy_lr_m = (
                resolve_decoupled_copy_lr_mult(prog, float(cfg.mtp_skip_tau), SR8B_COPY_PLATEAU_END_TAU, ATG_SR_MIN_LR_MULT)
                if cfg.arm == "sr8b_sr7b_repaired_decoupled_cplm"
                else None
            )
            cwd_probe = bool(cfg.arm in SR13_ARMS) and (step_idx in (499, 500) or (tokens_seen + 2 * step_toks) >= int(rcfg.target_tokens))
            step_res = opt.step(lr_mult=float(lr_mult), copy_lr_mult=copy_lr_m, capture_cwd_diag=cwd_probe)
            if cwd_probe and step_idx == 500:
                cwd_step500_diag = opt.summarize_and_clear_cwd_probe()
                print(f"[{resolved_key}][CWD MASK @ STEP 500] {cwd_step500_diag}", flush=True)
            elif cwd_probe and (tokens_seen + step_toks) >= int(rcfg.target_tokens):
                cwd_final_diag = opt.summarize_and_clear_cwd_probe()
                print(f"[{resolved_key}][CWD MASK @ FINAL] {cwd_final_diag}", flush=True)
            if model.sparse_table is not None:
                base_sp_m = sched_mult if model.sparse_table.opt_mode == "raw_sgd" else float(lr_mult)
                sp_lr_mult = max(float(rcfg.sparse_min_mult), base_sp_m) if prog >= ATG_WARMUP_FRAC else base_sp_m
                model.sparse_table.apply_pending_step(sp_lr_mult, step_total_tokens=step_toks)
                if step_idx == 500:
                    step500_sparse_diag = model.sparse_table.inspect_stats()
                    print(f"[{resolved_key}][SPARSE @ STEP 500] {step500_sparse_diag}", flush=True)
            ema.maybe_update(model, step_toks)
            if ema85 is not None and tail_ema85_seeded:
                ema85.maybe_update(model, step_toks)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_s = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_s
            tokens_seen += step_toks
            if bool(step_res.get("skipped", False)):
                skipped_steps += 1
            if step_idx > ATG_STEADY_SKIP_STEPS:
                steady_tokens += step_toks
                steady_wall_s += dt_s
            tau_sw = float(cfg.mtp_skip_tau)
            if cfg.arm in SR_TST_ARMS and (tau_sw - 0.010) <= prog <= (tau_sw + 0.025) and (step_idx % 5 == 0 or abs(prog - tau_sw) < 0.004):
                tst_trace.append({"event": "step", "step": step_idx, "tokens_M": round(tokens_seen / 1e6, 4), "prog": round(prog, 5), "s2": bool(model.tst_s2_active), "train_ce": round(loss_acc, 4), "gnorm": round(float(step_res.get("grad_norm", 0.0)), 4)})
            if cfg.arm in SR_TST_ARMS and (not model.tst_s2_active) and (not tst_post_rep_logged) and prog >= tau_sw + 0.01:
                model.eval()
                p_rep = _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz)
                p_ema = _run_with_ema_weights_atg(model, ema, lambda: _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz))
                tst_trace.append({"event": "post_switch_rep64k", "step": step_idx, "tokens_M": round(tokens_seen / 1e6, 4), "raw_ce": p_rep["ce"], "ema_ce": p_ema["ce"]})
                tst_post_rep_logged = True
                print(f"[{resolved_key}][TST POST-SWITCH +1% @ {tokens_seen/1e6:.2f}M] Rep64K(raw/ema)={p_rep['ce']:.4f}/{p_ema['ce']:.4f}", flush=True)

            steady_tps = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
            if step_idx == 1 or step_idx % 100 == 0:
                mfu_now = 100.0 * (steady_tps * gflops["total_gf"] / 1000.0) / ATG_RTX3090_PEAK_BF16_TF
                logger.log_step(step_idx, train_ce=round(loss_acc, 6), tok_per_s=round(steady_tps, 1), lr_mult=round(lr_mult, 5), tokens_M=round(tokens_seen / 1e6, 4))
                print(
                    f"[{resolved_key}] step={step_idx} tok={tokens_seen/1e6:.2f}M lr={lr_mult:.4f} "
                    f"train_ce={loss_acc:.4f} tok/s={steady_tps:,.1f} mfu={mfu_now:.1f}% wall={train_wall_s:.1f}s gnorm={float(step_res.get('grad_norm', 0.0)):.3f}",
                    flush=True,
                )

            while ms_idx < len(ms_tok) and tokens_seen >= ms_tok[ms_idx]:
                m_int = int(round(ms_list[ms_idx]))
                is_final = tokens_seen >= int(rcfg.target_tokens)
                model.eval()
                ro_r = model.prepare_eval_readout()
                raw_rep = _evaluate_atg_rep64k(model, ro_r, seq_len, eval_bsz)
                ema_rep = _run_with_ema_weights_atg(
                    model, ema, lambda: _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz)
                )
                # Overwrite-in-place latest checkpoint BEFORE slow Official 10.49M evals so progress is never lost.
                if m_int >= 25 or is_final:
                    ATG_CKPT_DIR.mkdir(parents=True, exist_ok=True)
                    torch.save({"step": step_idx, "tokens_seen": tokens_seen, "arm": cfg.arm, "state_dict": model.state_dict()}, str(ATG_CKPT_DIR / f"{resolved_key}_latest.pt"))
                raw_off, ema_off, ema_carry = None, None, None
                if is_final or m_int in off_eval_set:
                    raw_off = _evaluate_atg_official_10m(model, ro_r, eval_cfg)
                    ema_off = _run_with_ema_weights_atg(
                        model, ema, lambda: _evaluate_atg_official_10m(model, model.prepare_eval_readout(), eval_cfg)
                    )
                    if is_final and cfg.arm in SR15_ARMS:
                        ema_carry = _run_with_ema_weights_atg(
                            model, ema, lambda: evaluate_official_10m_atg_carry_kv(model, model.prepare_eval_readout(), eval_cfg)
                        )
                mb_rec = {
                    "tag": f"tok{m_int}M",
                    "step": step_idx,
                    "tokens_seen": tokens_seen,
                    "tokens_M": round(tokens_seen / 1e6, 4),
                    "train_wall_s": round(train_wall_s, 2),
                    "steady_tok_per_s": round(steady_tps, 1),
                    "raw_rep64k": raw_rep,
                    "ema_rep64k": ema_rep,
                    "raw_official_10m": raw_off,
                    "ema_official_10m": ema_off,
                    "ema_official_10m_carry": ema_carry,
                }
                milestones.append(mb_rec)
                logger.log_eval(step_idx, {"val_ce": float(ema_rep["ce"]), "val_ppl": float(ema_rep["ppl"]), "top1_acc": float(ema_rep["top1"]), "tokens_M": round(tokens_seen / 1e6, 4)})
                print(
                    f"[{resolved_key}][tok{m_int}M] step={step_idx} tok={tokens_seen/1e6:.2f}M wall={train_wall_s:.1f}s "
                    f"Rep64K(raw/ema)={raw_rep['ce']:.4f}/{ema_rep['ce']:.4f} "
                    f"Off10M(raw/ema)={raw_off['ce'] if raw_off else 'skip'}/{ema_off['ce'] if ema_off else 'skip'}",
                    flush=True,
                )
                ms_idx += 1

        steady_tps = float(steady_tokens) / max(1.0e-6, steady_wall_s)
        mfu_pct = 100.0 * (steady_tps * gflops["total_gf"] / 1000.0) / ATG_RTX3090_PEAK_BF16_TF
        peak_gib = float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR if dev.type == "cuda" else 0.0
        last_m = milestones[-1]
        bv_diag, gn_bal = summarize_aux_and_grad_diag(model, grad_ratio_hist)
        mudd_diag: dict[str, Any] = {}
        if model.mudd_skips is not None:
            model.eval()
            x_val_s, _ = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
            ratios = measure_mudd_rms_ratios(model, x_val_s[: min(4, int(x_val_s.size(0)))].to(device=dev, dtype=torch.long))
            for k_m, ms_m in model.mudd_skips.items():
                st_m = ms_m.inspect_state()
                if f"L{k_m}" in ratios:
                    st_m.update(ratios[f"L{k_m}"])
                mudd_diag[f"L{k_m}"] = st_m
        copy_diag: dict[str, Any] = {}
        cal_audit_raw: dict[str, Any] | None = None
        cal_audit_ema: dict[str, Any] | None = None
        split_gate_diag: dict[str, float] | None = None
        g1_gate_diag: dict[str, Any] | None = None
        born_sharp_diag: dict[str, float] | None = None
        if isinstance(model.copy_head, (AtgMultiOffsetBornCopyHead, AtgWalsh4HCplmCopyHead)):
            x_v, y_v = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
            cal_audit_raw = run_pass3_calibration_audit(model, x_v, y_v, batch_size=eval_bsz, device=dev)
            cal_audit_ema = _run_with_ema_weights_atg(model, ema, lambda: run_pass3_calibration_audit(model, x_v, y_v, batch_size=eval_bsz, device=dev))
            copy_diag = cal_audit_ema["copy_head_diag"]
            split_gate_diag = (
                collect_engram3d_gate_diag(model, x_v, dev)
                if isinstance(model.sparse_table, AtgEngram3DepthFullProjSparseTable)
                else (
                    collect_engram4_gate_diag(model, x_v, dev)
                    if isinstance(model.sparse_table, AtgEngramL2FourOrderSparseTable)
                    else collect_split_sparse_gate_diag(model, x_v, dev)
                )
            )
            g1_gate_diag = _run_with_ema_weights_atg(model, ema, lambda: collect_g1_attn_gate_diag(model, x_v, dev))
            born_sharp_diag = _run_with_ema_weights_atg(model, ema, lambda: collect_born_sharpness_diag(model, x_v, dev))
        elif model.copy_head is not None:
            x_v, y_v = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
            copy_diag = collect_legacy_sr2a_copy_diag(model, x_v, y_v, eval_bsz, dev)
        final_rep64k_ema85: dict[str, float] | None = None
        official_10m_ema85: dict[str, float] | None = None
        if ema85 is not None and tail_ema85_seeded:
            model.eval()
            final_rep64k_ema85 = _run_with_ema_weights_atg(model, ema85, lambda: _evaluate_atg_rep64k(model, model.prepare_eval_readout(), seq_len, eval_bsz))
            official_10m_ema85 = _run_with_ema_weights_atg(model, ema85, lambda: _evaluate_atg_official_10m(model, model.prepare_eval_readout(), eval_cfg))
            print(f"[{resolved_key}][FINAL EMA@85%] Rep64K={final_rep64k_ema85['ce']:.4f} Off10M={official_10m_ema85['ce']:.6f} top1={official_10m_ema85['top1']:.2f}%", flush=True)
        total_ef = round(float(tokens_seen) * float(gflops["total_gf"]) / 1.0e9, 5)
        summary: dict[str, Any] = {
            "run_key": resolved_key,
            "arm": cfg.arm,
            "d_real": 2 * int(cfg.d_c),
            "d_attn": int(cfg.d_attn),
            "n_heads": int(cfg.n_heads),
            "mlp_d_hid": int(cfg.mlp_d_hid),
            "vac_scale": cfg.resolved_vac_scale(),
            "rope_base": float(cfg.rope_base),
            "batch_ramp": rcfg.batch_ramp,
            "schedule": rcfg.schedule,
            "tail_ema_start_frac": float(rcfg.tail_ema_start_frac),
            "sampled_switch_tau": float(cfg.sampled_switch_tau),
            "sparse_min_mult": float(rcfg.sparse_min_mult),
            "gpu_name": hw_name,
            "gpu_power_limit_w": power_w,
            "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "total_ef": total_ef,
            "train_wall_s": round(train_wall_s, 2),
            "steady_tok_per_s": round(steady_tps, 2),
            "mfu_pct_vs_71t": round(mfu_pct, 2),
            "peak_vram_gib": round(peak_gib, 3),
            "param_counts": counts,
            "analytical_gflops_per_tok": gflops,
            "skipped_steps": int(skipped_steps),
            "step0_rep64k_ce": s0_rep["ce"],
            "step0_official_10m_ce": s0_off["ce"] if s0_off else None,
            "official_10m_raw_val_ce": last_m["raw_official_10m"]["ce"] if last_m["raw_official_10m"] else None,
            "official_10m_ema_val_ce": last_m["ema_official_10m"]["ce"] if last_m["ema_official_10m"] else None,
            "official_10m_ema_carry_val_ce": last_m["ema_official_10m_carry"]["ce"] if last_m["ema_official_10m_carry"] else None,
            "final_official_10m": last_m["raw_official_10m"],
            "official_10m_ema": last_m["ema_official_10m"],
            "official_10m_ema_carry": last_m["ema_official_10m_carry"],
            "milestones": milestones,
            "corpus_coverage": streamer.corpus_coverage_stats(),
            "zero_data_peek_verified": True,
            "bilinear_v_gamma_diag": bv_diag if bv_diag else None,
            "mudd_skip_diag": mudd_diag if mudd_diag else None,
            "copy_head_diag": copy_diag if copy_diag else None,
            "grad_norm_balance": gn_bal,
            "calibration_audit_raw": cal_audit_raw,
            "calibration_audit_ema": cal_audit_ema,
            "sparse_table_step500_diag": step500_sparse_diag,
            "sparse_table_final_diag": model.sparse_table.inspect_stats() if model.sparse_table is not None else None,
            "split_sparse_gate_diag": split_gate_diag,
            "canon_and_weight_rms_diag": collect_canon_and_weight_rms_diag(model, opt),
            "g1_attn_gate_diag": g1_gate_diag,
            "born_sharpness_diag": born_sharp_diag,
            "resformer_v0_diag": collect_resformer_v0_diag(model),
            "final_rep64k_ema85": final_rep64k_ema85,
            "official_10m_ema85": official_10m_ema85,
            "cwd_mask_step500_diag": cwd_step500_diag,
            "cwd_mask_final_diag": cwd_final_diag,
            "tst_transition_trace": tst_trace if tst_trace else None,
        }
        logger.finalize(extra_summary=summary)
        if rcfg.json_out is not None:
            rcfg.json_out.parent.mkdir(parents=True, exist_ok=True)
            rcfg.json_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[DONE {resolved_key}] tok={tokens_seen/1e6:.2f}M wall={train_wall_s:.1f}s "
            f"tok/s={steady_tps:,.1f} MFU={mfu_pct:.1f}% "
            f"Off10M(raw/ema/carry)={summary['official_10m_raw_val_ce']}/{summary['official_10m_ema_val_ce']}/{summary['official_10m_ema_carry_val_ce']}",
            flush=True,
        )
        return summary
    finally:
        ema.close()
        if ema85 is not None:
            ema85.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ATG Step 1 Real vs. Complex Hilbert Space Born Attention Sweep")
    p.add_argument("--arm", choices=list(ATG_VALID_ARMS), required=True)
    p.add_argument("--target-tokens", type=int, default=200_000_000)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--batch-ramp", choices=["none", "16k_32k_64k", "10_20_70_64k_ref"], default="16k_32k_64k")
    p.add_argument("--schedule", choices=["flat", "linear_50pct", "cosine_50pct", "linear_65pct_min10"], default="linear_50pct")
    p.add_argument("--rope-base", type=float, default=ATG_DEFAULT_ROPE_BASE)
    p.add_argument("--vac-scale-override", type=float, default=0.0)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--num-shards", type=int, default=14)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default="")
    p.add_argument("--skip-step0-official", action="store_true")
    p.add_argument("--d-c", type=int, default=0)
    p.add_argument("--d-attn", type=int, default=0)
    p.add_argument("--n-heads", type=int, default=0)
    p.add_argument("--mlp-d-hid", type=int, default=0)
    p.add_argument("--num-ve-banks", type=int, default=0)
    p.add_argument("--tail-ema-start-frac", type=float, default=0.0)
    p.add_argument("--sparse-num-rows", type=int, default=SR4_SPARSE_NUM_ROWS_4M)
    p.add_argument("--sampled-switch-tau", type=float, default=SR2_SAMPLED_SWITCH_TAU)
    p.add_argument("--sparse-min-mult", type=float, default=0.0)
    p.add_argument("--mtp-weight", type=float, default=-1.0)
    p.add_argument("--mtp-skip-tau", type=float, default=-1.0)
    p.add_argument("--preflight", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rcfg = AtgSweepRunConfig(
        arm=args.arm,
        target_tokens=int(args.target_tokens),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        batch_ramp=args.batch_ramp,
        schedule=args.schedule,
        rope_base=float(args.rope_base),
        vac_scale_override=float(args.vac_scale_override),
        grad_ckpt=bool(args.grad_ckpt),
        num_shards=int(args.num_shards),
        seed=int(args.seed),
        run_key=args.run_key,
        json_out=Path(args.json_out) if args.json_out else None,
        skip_step0_official=bool(args.skip_step0_official),
        d_c=int(args.d_c),
        d_attn=int(args.d_attn),
        n_heads=int(args.n_heads),
        mlp_d_hid=int(args.mlp_d_hid),
        num_ve_banks=int(args.num_ve_banks),
        tail_ema_start_frac=float(args.tail_ema_start_frac),
        sparse_num_rows=int(args.sparse_num_rows),
        sampled_switch_tau=float(args.sampled_switch_tau),
        sparse_min_mult=float(args.sparse_min_mult),
        mtp_weight=float(args.mtp_weight),
        mtp_skip_tau=float(args.mtp_skip_tau),
    )
    if args.preflight:
        run_preflight(rcfg)
    else:
        run_atg_sweep(rcfg)


if __name__ == "__main__":
    main()
