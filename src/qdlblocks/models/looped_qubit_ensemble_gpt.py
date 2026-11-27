r"""Looped Qubit-Ensemble Quantum Language Model (`Wave 92` / `Track A` / `EXPERIMENT_PLAN_113.md`).

When to Use This Building Block:
- Use `LoopedQubitEnsembleGPT`, `LoopedQubitEnsembleConfig`, `build_looped_qubit_ensemble_model`,
  and `build_looped_qubit_ensemble_optimizers` for recurrent-depth ("looped") quantum language
  modeling in a Prelude -> Recurrent Core^K -> Coda topology:
  1. **Zero-Data-Peek Boundary Layers (`Prelude` & `Coda`)**: Keeps `QubitEnsembleReadIn`
     (`Int8EquatorialPhaseTable`), `CausalBigramKetSmear`, `ContinuousBottleneckVEBank`, and
     `QubitEnsembleReadout` outside the weight-tied loop to preserve memorization capacity.
  2. **Recurrent Quantum Core (`t = 1..K`)**: Supports `fixed`, `adaptive_ouro` (rational
     stick-breaking + KL prior at readout), and `adaptive_mor` (causal token-choice router +
     RoPE/causality-safe active-token compaction at eval), with `su2_geodesic` or `isometric_concat`
     Prelude injection, per-loop diagonal unitary phases, DeepLoop $N^{-1/2}$ residual scaling,
     `per_step` vs. `shared_prefix` KV modes, and optional `truncated_bptt_steps`.
  3. **Wave 91 Pivot & Invariants**: `0` training-time purity penalty (`compute_loop_diagnostics`
     is strictly `@torch.no_grad()` eval-only), `TEBD_TIKHONOV_REG_LAMBDA = 0.25` smooth `MGS2`
     gradients, `0` `torch.complex64`, `0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`
     inside backbone and halting/routing blocks, and `100%` `partition_qubit_ensemble_parameters`
     + $1/\sqrt{K}$ core LR scaling compatibility.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_113.md` / `docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md`):
- Composes frozen Wave 91 primitives (`qubit_ensemble_entangled_gpt.py`, `qubit_conditioning_block.py`,
  `qubit_tebd_brickwork.py`, `axis2_householder_entangler.py`, `qubit_phase_lift.py`) in a clean,
  flag-free module (Rule 6) without modifying any frozen legacy file.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
import functools
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..benchmarks.qubit_ensemble_eval import DEFAULT_EVAL_VOCAB_CHUNK_SIZE
from ..benchmarks.qubit_ensemble_runner import (
    DEFAULT_QE_BATCH_TOKENS, DEFAULT_QE_DEPTH_MUP_BASE_LAYERS, DEFAULT_QE_FREE_VOCAB_WD,
    QubitEnsembleOptConfig, QubitEnsembleOptimizerBundle, QubitEnsembleTailEMA,
)
from ..benchmarks.qubit_v8_opt_helpers import (
    QubitEnsembleParameterPartition, compute_qubit_ensemble_unitary_errors, partition_qubit_ensemble_parameters,
)
from ..layers.looped_quantum_blocks import (
    LOOP_INJECT_MAX_ANGLE, LOOP_NORM_EPS, InjectionMode, IsometricConcatInputInjector, KVMode,
    LoopStepPhaseConditioner, RationalHaltingGate, SU2GeodesicInputInjector,
    _finish_cond_post_attn, apply_psi0_highway_from_theta, compute_iteration_residual_and_cosine,
    compute_mps_site_norms, compute_ouro_kl_loss, compute_pairwise_token_fidelity, run_coh_compacted,
    run_cond_compacted, run_layer_dense, scatter_active_sites, stabilize_mps_norms_bf16,
    summarize_exit_distribution, summarize_mps_q4_iteration,
)
from ..layers.qubit_channel_and_copy import (
    CHANNEL_MLP_ADD_SCALE, CHANNEL_MLP_V8_ADD_SCALE, COPY_GATE_INIT_BIAS,
    ChannelMLPMode, RationalGatedChannelMLP,
)
from ..layers.qubit_conditioning_block import (
    ConditioningBlockConfig, QuantumConditioningBlock, _split_complex_l2_normalize,
    compute_doc_ids_from_tokens, extract_mps_site_summary, run_purity_bounded_post_block_steps,
)
from ..layers.qubit_h3_upgrades import CondSchurMode, CondWindowPattern, accumulate_algebraic_p_vac
from ..layers.qubit_phase_lift import (
    DEFAULT_FREE_READOUT_W_STD, DEFAULT_UNIGRAM_PRIOR_SCALE, LOG_GAIN_CLAMP_MIN,
    QubitEnsembleReadIn, QubitEnsembleReadout, QubitPhaseLiftConfig, QubitReadoutConfig,
)
from ..layers.qubit_tebd_brickwork import TEBD_TIKHONOV_REG_LAMBDA, to_single_site_purifications
from ..layers.qubit_unconstrained_ops import (
    PSI0_HW_MAX_THETA, ComplexRegisterVEProj, Psi0HighwayGate, QKVProjMode, from_multi_fiber_registers,
)
from ..layers.qubit_ve_and_smear import (
    BIGRAM_SMEAR_DEFAULT_ALPHA, VE_BOTTLENECK_DEFAULT_DIM,
    CausalBigramKetSmear, ContinuousBottleneckVEBank, ContinuousBottleneckVEGenerator,
)
from ..optim.muon import StiefelMuon, StiefelMuonConfig
from .qubit_ensemble_entangled_gpt import (
    DEFAULT_AXIS2_TOP_K, DEFAULT_BOS_TOKEN_ID, DEFAULT_MAX_SEQ_LEN, DEFAULT_NUM_GROUPS,
    DEFAULT_NUM_PROTOTYPES, DEFAULT_PURITY_CEIL, DEFAULT_ROPE_BASE, DEFAULT_TRAIN_TOKEN_CHUNK_SIZE,
    DEFAULT_VALID_VOCAB_SIZE, DEFAULT_VOCAB_SIZE, Axis2GateMode, GradCheckpointMode,
    Int8PhaseVEBank, LiftMode, MacroScheduleMode, PairingMode, QuantumCoherentBlock,
    QubitEnsembleModelConfig, ReadoutMode, ReadoutNormMode, UnitaryMode, VEMode,
    _init_site_probe_pair, _resolve_cond_windows_and_ve,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_113.md §3
# ==============================================================================
LOOP_DEFAULT_PRELUDE_LAYERS: int = 1
LOOP_DEFAULT_CORE_LAYERS: int = 3
LOOP_DEFAULT_CODA_LAYERS: int = 1
LOOP_DEFAULT_NUM_LOOPS: int = 3
LOOP_DEEPLOOP_REF_DEPTH: int = 10
LOOP_HALT_KL_BETA: float = 0.05
LOOP_HALT_EXIT_THRESHOLD: float = 0.90
LOOP_TEBD_TIKHONOV_LAMBDA: float = TEBD_TIKHONOV_REG_LAMBDA

LoopMode = Literal["fixed", "adaptive_ouro", "adaptive_mor"]
CoreLRScaleMode = Literal["none", "inv_sqrt_k", "inv_k"]
ResidualScaleMode = Literal["deeploop_sqrt_n", "loop_mup_inv_k_sqrt_l"]


@dataclass(frozen=True)
class LoopedQubitEnsembleConfig:
    """Configuration for `LoopedQubitEnsembleGPT` (`M3` / `Track A` / `EXPERIMENT_PLAN_113.md`).

    Note: Combining `0 < truncated_bptt_steps < num_loops` with `kv_mode="shared_prefix"` runs
    `loop_idx == 0` under `torch.no_grad()`, so Core conditioning `k_proj`, `v_proj`, and `v0_raw`
    prefix projections remain detached across TBPTT steps unless `truncated_bptt_steps >= num_loops` or `None`.
    """

    prelude_layers: int = LOOP_DEFAULT_PRELUDE_LAYERS
    core_layers: int = LOOP_DEFAULT_CORE_LAYERS
    coda_layers: int = LOOP_DEFAULT_CODA_LAYERS
    num_loops: int = LOOP_DEFAULT_NUM_LOOPS
    loop_mode: LoopMode = "fixed"
    injection_mode: InjectionMode = "su2_geodesic"
    kv_mode: KVMode = "per_step"
    residual_scale_mode: ResidualScaleMode = "deeploop_sqrt_n"
    deep_loop_residual_scale: bool = True
    truncated_bptt_steps: int | None = None
    core_lr_scale_mode: CoreLRScaleMode = "inv_sqrt_k"

    ouro_kl_beta: float = LOOP_HALT_KL_BETA
    mor_ponder_beta: float = 0.0
    early_exit_threshold: float = LOOP_HALT_EXIT_THRESHOLD
    enable_eval_compaction: bool = True
    halting_bias_init: float = 0.0

    vocab_size: int = DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = DEFAULT_VALID_VOCAB_SIZE
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    num_phases: int = 96
    num_registers: int = 24
    qubits_per_register: int = 4
    subspace_dim: int = 16
    bond_dim: int = 2
    num_attn_heads: int = 12
    macro_schedule: MacroScheduleMode = "1:2"
    lift_mode: LiftMode = "kronecker"
    readout_mode: ReadoutMode = "coupled_proto"
    readout_norm_mode: ReadoutNormMode = "free_004"
    qkv_proj_mode: QKVProjMode = "unconstrained_split"
    unitary_mode: UnitaryMode = "cayley"
    pairing_mode: PairingMode = "born_butterfly"
    axis2_top_k: int = DEFAULT_AXIS2_TOP_K
    axis2_gate_mode: Axis2GateMode = "trig"
    window_size: int = 512
    cond_window_pattern: CondWindowPattern = "hybrid_3_1"
    cond_schur_mode: CondSchurMode = "light"
    rope_base: float = DEFAULT_ROPE_BASE
    rope_per_register: bool = False
    purity_ceil: float = DEFAULT_PURITY_CEIL
    cond_vac_init: float | None = 0.10
    cond_inject_eta_max: float = 0.72
    use_xsa: bool = True
    use_algebraic_p_vac: bool = False

    num_ve_banks: int = 2
    shared_ve_banks: bool = True
    ve_mode: VEMode = "continuous_bottleneck"
    ve_bottleneck_dim: int = VE_BOTTLENECK_DEFAULT_DIM
    use_ve_proj: bool = True
    use_bigram_smear: bool = True
    bigram_smear_init: float = 0.15
    use_channel_mlp: bool = True
    mlp_expansion: float = 2.0
    channel_mlp_mode: ChannelMLPMode = "v8_active"
    channel_mlp_placement: Literal["all", "conditioning_only"] = "conditioning_only"
    use_psi0_highway: bool = True
    psi0_hw_max_theta: float = PSI0_HW_MAX_THETA

    rays_per_register: int = 16
    num_groups: int = DEFAULT_NUM_GROUPS
    num_prototypes: int = DEFAULT_NUM_PROTOTYPES
    multi_fiber_readout: bool = True
    initial_fibers: int = 2
    use_copy_gate: bool = True
    copy_gate_init_bias: float = COPY_GATE_INIT_BIAS
    use_coincidence_gate: bool = True
    use_online_zipf_ema: bool = True
    step_sync_zipf_update: bool = True
    center_unigram_prior: bool = True
    log_gain_min: float = LOG_GAIN_CLAMP_MIN
    proto_log_tau_max: float = 5.0
    free_readout_w_std: float = DEFAULT_FREE_READOUT_W_STD
    unigram_prior_scale: float = DEFAULT_UNIGRAM_PRIOR_SCALE

    tebd_bridge_theta: float | None = 1.05
    tebd_bridge_theta_min: float = 0.85
    freeze_tebd_bridge: bool = True
    use_grad_checkpoint: bool = False
    grad_checkpoint_mode: GradCheckpointMode = "cond_only"
    eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK_SIZE
    train_chunk_size: int = DEFAULT_TRAIN_TOKEN_CHUNK_SIZE
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN

    def __post_init__(self) -> None:
        if self.prelude_layers < 1 or self.core_layers < 1 or self.coda_layers < 1 or self.num_loops < 1:
            raise ValueError("prelude_layers, core_layers, coda_layers, and num_loops must all be >= 1.")
        if int(self.bond_dim) < 1 or int(self.num_registers) < 1 or int(self.num_phases) < 1 or int(self.subspace_dim) < 1:
            raise ValueError(
                f"bond_dim, num_registers, num_phases, and subspace_dim must all be >= 1, got "
                f"{(self.bond_dim, self.num_registers, self.num_phases, self.subspace_dim)}"
            )
        if self.loop_mode not in ("fixed", "adaptive_ouro", "adaptive_mor"):
            raise ValueError(f"Unknown loop_mode: {self.loop_mode!r}")
        if self.injection_mode not in ("su2_geodesic", "isometric_concat"):
            raise ValueError(f"Unknown injection_mode: {self.injection_mode!r}")
        if self.kv_mode not in ("per_step", "shared_prefix"):
            raise ValueError(f"Unknown kv_mode: {self.kv_mode!r}")
        if self.residual_scale_mode not in ("deeploop_sqrt_n", "loop_mup_inv_k_sqrt_l"):
            raise ValueError(f"Unknown residual_scale_mode: {self.residual_scale_mode!r}")
        if self.core_lr_scale_mode not in ("none", "inv_sqrt_k", "inv_k"):
            raise ValueError(f"Unknown core_lr_scale_mode: {self.core_lr_scale_mode!r}")
        if self.lift_mode == "kronecker" and int(self.subspace_dim) != (1 << int(self.qubits_per_register)):
            raise ValueError(
                f"kronecker lift requires subspace_dim == 1 << qubits_per_register ({1 << int(self.qubits_per_register)}), "
                f"got {self.subspace_dim}"
            )
        if self.complex_dim % self.num_attn_heads != 0:
            raise ValueError(f"complex_dim ({self.complex_dim}) must divide num_attn_heads ({self.num_attn_heads})")

    @property
    def complex_dim(self) -> int:
        return int(self.num_registers) * int(self.subspace_dim)

    @property
    def effective_bond_dim(self) -> int:
        return 1 if self.macro_schedule == "pure_conditioning" else int(self.bond_dim)

    @property
    def physical_depth(self) -> int:
        return int(self.prelude_layers) + int(self.core_layers) + int(self.coda_layers)

    @property
    def unrolled_depth(self) -> int:
        return int(self.prelude_layers) + int(self.num_loops) * int(self.core_layers) + int(self.coda_layers)

    def to_stage_model_cfg(self, effective_layers: int) -> QubitEnsembleModelConfig:
        """Build `QubitEnsembleModelConfig` for `QuantumCoherentBlock` / `Int8PhaseVEBank` (`<= 8` args)."""
        valid = {f.name for f in fields(QubitEnsembleModelConfig)}
        kw = {k: v for k, v in asdict(self).items() if k in valid}
        kw.update({"num_layers": max(1, int(effective_layers)), "use_unet_skips": False, "cond_inject_purity_ceil": 0.0})
        return QubitEnsembleModelConfig(**kw)


def _resolve_stage_kinds(num_layers: int, macro_schedule: MacroScheduleMode, stage: str) -> list[str]:
    """Resolve deterministic block kinds (`'coh'` / `'cond'`) for Prelude, Core, or Coda."""
    if macro_schedule == "pure_conditioning":
        return ["cond"] * num_layers
    if stage in ("prelude", "coda") and num_layers == 1:
        return ["cond"]
    if macro_schedule in ("1:2", "1:3", "1:4", "1:5"):
        period = {"1:2": 3, "1:3": 4, "1:4": 5, "1:5": 6}[macro_schedule]
        kinds = ["coh" if (i % period == 0) else "cond" for i in range(num_layers)]
    else:
        step = 4 if macro_schedule == "3:1" else (3 if macro_schedule == "2:1" else 2)
        kinds = ["cond" if (i % step == step - 1) else "coh" for i in range(num_layers)]
    if stage in ("prelude", "coda"):
        kinds[-1] = "cond"
    return kinds


def _compute_deeploop_scale(cfg: LoopedQubitEnsembleConfig) -> float:
    """Compute DeepLoop $N^{-1/2}$ or Loop-muP $1/(K\\sqrt{L_R})$ residual scaling factor."""
    if not cfg.deep_loop_residual_scale:
        return 1.0
    if cfg.residual_scale_mode == "loop_mup_inv_k_sqrt_l":
        raw = math.sqrt(float(LOOP_DEEPLOOP_REF_DEPTH)) / (float(cfg.num_loops) * math.sqrt(float(cfg.core_layers)))
        return min(1.0, max(0.15, raw))
    return math.sqrt(float(LOOP_DEEPLOOP_REF_DEPTH) / float(max(LOOP_DEEPLOOP_REF_DEPTH, cfg.unrolled_depth)))


def _build_stage_blocks(
    cfg: LoopedQubitEnsembleConfig,
    stage_kinds: list[str],
    global_offset: int,
    win_map: dict[int, int],
    ve_map: dict[int, int],
    eta_scale: float,
) -> tuple[nn.ModuleList, dict[int, int]]:
    """Construct `QuantumCoherentBlock` / `QuantumConditioningBlock` modules for one stage (`<= 8` args)."""
    eff_layers = cfg.unrolled_depth if (eta_scale < 1.0 and cfg.deep_loop_residual_scale) else cfg.physical_depth
    stage_cfg = cfg.to_stage_model_cfg(eff_layers)
    blocks: list[nn.Module] = []
    stage_ve_map: dict[int, int] = {}
    coh_counter = global_offset
    for local_i, kind in enumerate(stage_kinds):
        g_idx = global_offset + local_i
        if kind == "coh":
            blocks.append(QuantumCoherentBlock(stage_cfg, g_idx, coh_idx=coh_counter))
            coh_counter += 1
        else:
            if g_idx in ve_map:
                stage_ve_map[local_i] = ve_map[g_idx]
            blocks.append(QuantumConditioningBlock(ConditioningBlockConfig(
                num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim, bond_dim=cfg.effective_bond_dim,
                num_attn_heads=cfg.num_attn_heads, window_size=win_map.get(g_idx, cfg.window_size),
                has_ve=(g_idx in ve_map), has_v0=True, purity_ceil=cfg.purity_ceil, eps=LOOP_NORM_EPS,
                rope_base=cfg.rope_base, qkv_proj_mode=cfg.qkv_proj_mode, shared_ve_banks=cfg.shared_ve_banks,
                use_xsa=cfg.use_xsa, cond_vac_init=cfg.cond_vac_init,
                cond_inject_eta_max=cfg.cond_inject_eta_max * eta_scale, cond_schur_mode=cfg.cond_schur_mode,
                rope_per_register=cfg.rope_per_register, use_algebraic_p_vac=cfg.use_algebraic_p_vac,
            )))
    return nn.ModuleList(blocks), stage_ve_map


def _build_stage_mlps(cfg: LoopedQubitEnsembleConfig, stage_kinds: list[str], add_scale_mult: float) -> tuple[dict[int, int], nn.ModuleList]:
    """Build per-stage `RationalGatedChannelMLP` list with optional DeepLoop scaling."""
    mlp_map: dict[int, int] = {}
    mlps: list[RationalGatedChannelMLP] = []
    if not cfg.use_channel_mlp:
        return mlp_map, nn.ModuleList(mlps)
    hidden = max(cfg.complex_dim, int(round(float(cfg.complex_dim) * float(cfg.mlp_expansion))))
    base_add = CHANNEL_MLP_V8_ADD_SCALE if cfg.channel_mlp_mode in ("v8_active", "cayley_unitary") else CHANNEL_MLP_ADD_SCALE
    for idx, kind in enumerate(stage_kinds):
        if cfg.channel_mlp_placement == "conditioning_only" and kind != "cond":
            continue
        mlp_map[idx] = len(mlps)
        mlps.append(RationalGatedChannelMLP(cfg.complex_dim, hidden_dim=hidden, eps=LOOP_NORM_EPS, mode=cfg.channel_mlp_mode, add_scale=base_add * add_scale_mult))
    return mlp_map, nn.ModuleList(mlps)


def _fold_mor_exit_probs(mor_probs: Tensor, k_loops: int) -> Tensor:
    """Truncate and fold tail MoR exit probabilities onto step `k_loops` when `k_loops < cfg.num_loops`."""
    if k_loops >= int(mor_probs.size(-1)):
        return mor_probs
    if k_loops <= 1:
        return torch.ones_like(mor_probs[..., :1])
    return torch.cat([mor_probs[..., : k_loops - 1], mor_probs[..., k_loops - 1 :].sum(dim=-1, keepdim=True)], dim=-1)


class LoopedQubitEnsembleGPT(nn.Module):
    """Literature-informed Prelude–Core^K–Coda Looped Quantum Language Model (`F9` / `Plan 113`)."""

    def __init__(self, cfg: LoopedQubitEnsembleConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers, self.subspace_dim = int(cfg.num_registers), int(cfg.subspace_dim)
        self.bond_dim, self.complex_dim = cfg.effective_bond_dim, cfg.complex_dim
        self.bos_token_id = int(cfg.bos_token_id)
        self.tebd_tikhonov_lambda = LOOP_TEBD_TIKHONOV_LAMBDA

        lift_cfg = QubitPhaseLiftConfig(
            vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size, num_phases=cfg.num_phases,
            num_registers=cfg.num_registers, qubits_per_register=cfg.qubits_per_register, subspace_dim=cfg.subspace_dim,
            lift_mode=cfg.lift_mode, bigram_smear_init=(0.0 if cfg.use_bigram_smear else cfg.bigram_smear_init),
            bos_token_id=cfg.bos_token_id, initial_fibers=cfg.initial_fibers,
        )
        self.read_in = QubitEnsembleReadIn(lift_cfg)
        self.bigram_smear: CausalBigramKetSmear | None = (
            CausalBigramKetSmear(self.num_registers, alpha_init=BIGRAM_SMEAR_DEFAULT_ALPHA, bos_token_id=self.bos_token_id)
            if cfg.use_bigram_smear else None
        )
        self.readout = QubitEnsembleReadout(QubitReadoutConfig(
            readout_mode=cfg.readout_mode, num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim,
            rays_per_register=cfg.rays_per_register, num_groups=cfg.num_groups, num_prototypes=cfg.num_prototypes,
            vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size, eval_chunk_size=cfg.eval_vocab_chunk_size,
            train_chunk_size=cfg.train_chunk_size, d_bot=lift_cfg.bottleneck_dim, use_online_zipf_ema=cfg.use_online_zipf_ema,
            use_copy_gate=cfg.use_copy_gate, bos_token_id=cfg.bos_token_id, readout_norm_mode=cfg.readout_norm_mode,
            unigram_prior_scale=cfg.unigram_prior_scale, copy_gate_init_bias=cfg.copy_gate_init_bias,
            log_gain_min=cfg.log_gain_min, use_coincidence_gate=cfg.use_coincidence_gate,
            step_sync_zipf_update=cfg.step_sync_zipf_update, center_unigram_prior=cfg.center_unigram_prior,
            proto_log_tau_max=cfg.proto_log_tau_max, free_readout_w_std=cfg.free_readout_w_std,
        ), read_in=self.read_in)
        self._last_eval_copy_ctx: tuple[Tensor, tuple[Tensor, Tensor]] | None = None
        self._last_eval_aux: dict[str, Any] = {}
        self._compiled_trunk_fn: dict[Any, Any] | None = None
        self._compile_summary: dict[str, Any] | None = None
        self._active_num_loops: int = int(cfg.num_loops)

        self.prelude_kinds = _resolve_stage_kinds(cfg.prelude_layers, cfg.macro_schedule, "prelude")
        self.core_kinds = _resolve_stage_kinds(cfg.core_layers, cfg.macro_schedule, "core")
        self.coda_kinds = _resolve_stage_kinds(cfg.coda_layers, cfg.macro_schedule, "coda")
        cond_indices = [i for i, k in enumerate(self.prelude_kinds + self.core_kinds + self.coda_kinds) if k == "cond"]
        win_map, ve_map = _resolve_cond_windows_and_ve(
            cond_indices, cfg.macro_schedule, cfg.window_size, cfg.num_ve_banks,
            shared_ve_banks=cfg.shared_ve_banks, cond_window_pattern=cfg.cond_window_pattern,
        )
        if cond_indices:
            win_map[cond_indices[-1]] = 0
        n_ve = (max(ve_map.values()) + 1) if (cfg.shared_ve_banks and ve_map) else min(max(0, int(cfg.num_ve_banks)), len(cond_indices))
        if cfg.ve_mode == "continuous_bottleneck":
            self.ve_banks = nn.ModuleList([ContinuousBottleneckVEBank(cfg.vocab_size, cfg.ve_bottleneck_dim) for _ in range(n_ve)])
            self.ve_generator: ContinuousBottleneckVEGenerator | None = ContinuousBottleneckVEGenerator(self.num_registers, self.subspace_dim, cfg.ve_bottleneck_dim) if n_ve > 0 else None
        else:
            stage_ve_cfg = cfg.to_stage_model_cfg(cfg.physical_depth)
            self.ve_banks = nn.ModuleList([Int8PhaseVEBank(stage_ve_cfg) for _ in range(n_ve)])
            self.register_module("ve_generator", None)
        self.ve_proj: ComplexRegisterVEProj | None = ComplexRegisterVEProj(self.num_registers, self.subspace_dim) if (cfg.use_ve_proj and len(self.ve_banks) > 0) else None

        s_dl = _compute_deeploop_scale(cfg)
        self.deeploop_scale = float(s_dl)
        self.prelude_blocks, self.prelude_ve_map = _build_stage_blocks(cfg, self.prelude_kinds, 0, win_map, ve_map, 1.0)
        self.core_blocks, self.core_ve_map = _build_stage_blocks(cfg, self.core_kinds, cfg.prelude_layers, win_map, ve_map, s_dl)
        self.coda_blocks, self.coda_ve_map = _build_stage_blocks(cfg, self.coda_kinds, cfg.prelude_layers + cfg.core_layers, win_map, ve_map, 1.0)

        self.prelude_mlp_map, self.prelude_channel_mlps = _build_stage_mlps(cfg, self.prelude_kinds, 1.0)
        self.core_mlp_map, self.core_channel_mlps = _build_stage_mlps(cfg, self.core_kinds, s_dl)
        self.coda_mlp_map, self.coda_channel_mlps = _build_stage_mlps(cfg, self.coda_kinds, 1.0)

        hw_thetas = [cfg.psi0_hw_max_theta] * cfg.prelude_layers + [cfg.psi0_hw_max_theta * s_dl] * cfg.core_layers + [cfg.psi0_hw_max_theta] * cfg.coda_layers
        self.psi0_highway: Psi0HighwayGate | None = (
            Psi0HighwayGate(cfg.physical_depth, self.num_registers, max_theta=cfg.psi0_hw_max_theta, layer_max_theta=hw_thetas)
            if cfg.use_psi0_highway else None
        )

        inj_cls = SU2GeodesicInputInjector if cfg.injection_mode == "su2_geodesic" else IsometricConcatInputInjector
        self.input_injector: nn.Module = inj_cls(self.num_registers, self.subspace_dim, cfg.num_loops, max_angle=LOOP_INJECT_MAX_ANGLE * s_dl, eps=LOOP_NORM_EPS)
        self.step_phase_table = LoopStepPhaseConditioner(cfg.num_loops, self.num_registers, self.subspace_dim)
        self.halting_gate = RationalHaltingGate(self.complex_dim, cfg.num_loops, bias_init=cfg.halting_bias_init)
        sp_re, sp_im = _init_site_probe_pair(self.num_registers, max(1, self.bond_dim * self.bond_dim))
        self.register_buffer("state_probe_re", sp_re.detach().clone(), persistent=True)
        self.register_buffer("state_probe_im", sp_im.detach().clone(), persistent=True)

        self.readout_fiber_weights: nn.Parameter | None = None
        if self.bond_dim > 1 and cfg.multi_fiber_readout:
            self.readout_fiber_weights = nn.Parameter(torch.ones(self.num_registers, self.bond_dim * self.bond_dim, dtype=torch.float32))
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)
        elif self.bond_dim > 1:
            self.readout_env_probe_re, self.readout_env_probe_im = _init_site_probe_pair(self.num_registers, self.bond_dim * self.bond_dim)
        else:
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)

    def core_parameter_modules(self) -> list[nn.Module]:
        """Return modules belonging to the weight-tied Core for $1/\\sqrt{K}$ LR scaling."""
        return [self.core_blocks, self.core_channel_mlps, self.input_injector, self.step_phase_table]

    def set_active_num_loops(self, num_loops: int) -> int:
        """Clamp and set active Core recurrence depth `1 <= k <= cfg.num_loops` for curriculum warmup."""
        k_val = max(1, min(int(self.cfg.num_loops), int(num_loops)))
        self._active_num_loops = k_val
        return k_val

    def _can_use_compiled_blocks(
        self, *, use_compaction: bool = False, use_fp32_core: bool = False, capture_audit: bool = False
    ) -> bool:
        """Return True iff post-Step-0 compiled regional blocks are active and safe for the current pass."""
        return bool(
            self._compiled_trunk_fn is not None
            and (not use_compaction)
            and (not use_fp32_core)
            and (not capture_audit)
            and torch._C._len_torch_dispatch_stack() == 0
            and (not torch.compiler.is_compiling())
        )

    def enable_compiled_blocks(self, *, dynamic: bool = False, mode: str | None = None) -> dict[str, Any]:
        """Compile safe regional/per-block submodules AFTER Step-0 audits (`<= 8` args).

        Graph-Break & Compatibility Caveats (documented per `EXPERIMENT_PLAN_113.md`):
        - Must ONLY be called after Step-0 determinism, `OpCountingDispatchMode`, `StrictQuantumDispatchMode`,
          and `FlopCounterMode` complete (never in `__init__`).
        - `QuantumConditioningBlock.forward_with_vac` traces pre-attn and post-attn regions around the
          Triton `flash_causal_pboson_doc_sw_attn_triton` custom `autograd.Function` (1 intentional graph break).
        - `QuantumCoherentBlock` (`TEBDBrickworkLayer` + `Axis2HouseholderEntangler`) stays eager at the
          block boundary so `TEBD`'s internal `dynamic=True` `_COMPILED_MGS2_CHI2` kernel and
          `_SequentialHouseholderAdjointFn` custom autograd execute without nested-compile fallback.
        - `QubitEnsembleReadout._ParsevalProtoChunkedCEFn`, `StiefelMuon` PolarExpress, and dynamic-shape
          compacted eval (`use_compaction=True` / `use_fp32_core`) remain eager to avoid recompile thrashing.
        """
        if self._compiled_trunk_fn is not None and self._compile_summary is not None:
            return {**self._compile_summary, "already_compiled": True}

        kw: dict[str, Any] = {"dynamic": bool(dynamic)}
        if mode is not None:
            kw["mode"] = mode

        inj_target = (
            self.input_injector.forward_from_gamma
            if hasattr(self.input_injector, "forward_from_gamma")
            else self.input_injector.forward_from_gamma_raw
        )
        cmap: dict[Any, Any] = {
            "read_in": torch.compile(self.read_in.forward, **kw),
            "input_injector": torch.compile(inj_target, **kw),
            "step_phase_table": torch.compile(self.step_phase_table.forward_from_phi, **kw),
            "stabilize_mps": torch.compile(stabilize_mps_norms_bf16, **kw),
            "halting_halt": torch.compile(self.halting_gate.forward_halt_from_bias, **kw),
            "halting_mor": torch.compile(self.halting_gate.forward_mor_probs, **kw),
            "cond_post": torch.compile(_finish_cond_post_attn, **kw),
            "extract_final": torch.compile(self._extract_final_readout_states, **kw),
            "readout_features": torch.compile(self.readout.extract_readout_features, **kw),
        }
        if self.bigram_smear is not None:
            cmap["bigram_smear"] = torch.compile(self.bigram_smear.forward, **kw)
        if self.ve_generator is not None:
            cmap["ve_generator"] = torch.compile(self.ve_generator.forward, **kw)
        if self.ve_proj is not None:
            cmap["ve_proj"] = torch.compile(self.ve_proj.forward, **kw)
        if self.psi0_highway is not None:
            cmap["psi0_highway_tensor"] = torch.compile(
                functools.partial(apply_psi0_highway_from_theta, self.psi0_highway), **kw
            )

        compiled_mlps, compiled_cond = 0, 0
        for mlp in (*self.prelude_channel_mlps, *self.core_channel_mlps, *self.coda_channel_mlps):
            cmap[id(mlp)] = torch.compile(mlp.forward, **kw)
            compiled_mlps += 1
        for blk in (*self.prelude_blocks, *self.core_blocks, *self.coda_blocks):
            if isinstance(blk, QuantumConditioningBlock):
                cmap[id(blk)] = torch.compile(blk.forward_with_vac, **kw)
                cmap[("q_proj", id(blk))] = torch.compile(blk.q_proj.forward, **kw)
                cmap[("k_proj", id(blk))] = torch.compile(blk.k_proj.forward, **kw)
                cmap[("v_proj", id(blk))] = torch.compile(blk.v_proj.forward, **kw)
                compiled_cond += 1

        self._compiled_trunk_fn = cmap
        summary: dict[str, Any] = {
            "compiled_groups": [
                "read_in", "channel_mlps", "conditioning_blocks", "input_injector",
                "step_phase_table", "stabilize_mps", "halting_gate", "extract_final", "readout_features",
            ]
            + (["bigram_smear"] if "bigram_smear" in cmap else [])
            + (["ve_proj_gen"] if ("ve_generator" in cmap or "ve_proj" in cmap) else [])
            + (["psi0_highway"] if "psi0_highway" in cmap else []),
            "compiled_mlp_count": compiled_mlps,
            "compiled_cond_count": compiled_cond,
            "skipped_eager": [
                "coherent_blocks (TEBD uses internal _COMPILED_MGS2_CHI2 + Axis2 custom autograd)",
                "readout_chunked_ce (_ParsevalProtoChunkedCEFn Rule-9 custom autograd)",
                "adaptive_compacted_eval (dynamic N_act shapes)",
                "stiefel_muon_polar_express (optimizer step)",
            ],
            "graph_break_caveats": [
                "Triton flash_causal_pboson_doc_sw_attn_triton traces with 0 Dynamo breaks per QuantumConditioningBlock",
                "24-site MPS list[Tensor] loops are unrolled at trace time for static M=num_registers",
                "loop_idx/hw_slot tensors are sliced eagerly outside compiled graphs (0 per-step recompiles)",
                "dynamic=False specializes on static training/dense-eval (B, T)",
            ],
            "dynamic": bool(dynamic),
            "mode": mode,
            "already_compiled": False,
        }
        self._compile_summary = summary
        return dict(summary)

    def build_optimizers(
        self, opt_cfg: QubitEnsembleOptConfig | None = None, core_lr_scale_mode: CoreLRScaleMode | None = None, batch_tokens: int = DEFAULT_QE_BATCH_TOKENS
    ) -> list[torch.optim.Optimizer]:
        """Return `[muon_opt, adam_opt]` matching `LoopedQubitEnsembleSpeedrunAdapter`."""
        bundle = build_looped_qubit_ensemble_optimizers(self, opt_cfg=opt_cfg, core_lr_scale_mode=core_lr_scale_mode, batch_tokens=batch_tokens)
        return [o for o in (bundle.muon_opt, bundle.adam_opt) if o is not None]

    def _prepare_inputs(
        self, idx: Tensor, doc_ids: Tensor | None, allow_compiled: bool = True
    ) -> tuple[Tensor, tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor], list[tuple[Tensor, Tensor]], list[Tensor], list[Tensor]]:
        d_ids = compute_doc_ids_from_tokens(idx, bos_token_id=self.bos_token_id) if doc_ids is None else doc_ids
        cmap = self._compiled_trunk_fn if (allow_compiled and self._can_use_compiled_blocks()) else None
        psi0_re, psi0_im, z0_re, z0_im = cmap["read_in"](idx) if (cmap is not None and "read_in" in cmap) else self.read_in(idx)
        if self.bigram_smear is not None:
            smear_fn = cmap["bigram_smear"] if (cmap is not None and "bigram_smear" in cmap) else self.bigram_smear
            psi0_re, psi0_im = smear_fn(psi0_re, psi0_im, doc_ids=d_ids, idx=idx)
        bsz, seq_t = psi0_re.shape[:2]
        if psi0_re.ndim == 5:
            v0_r, v0_i = _split_complex_l2_normalize(psi0_re.mean(dim=-1), psi0_im.mean(dim=-1), eps=LOOP_NORM_EPS)
            v0_pair = (v0_r.reshape(bsz, seq_t, self.complex_dim), v0_i.reshape(bsz, seq_t, self.complex_dim))
        else:
            v0_pair = (psi0_re.reshape(bsz, seq_t, self.complex_dim), psi0_im.reshape(bsz, seq_t, self.complex_dim))
        ve_gen = cmap["ve_generator"] if (cmap is not None and "ve_generator" in cmap) else self.ve_generator
        ve_prj = cmap["ve_proj"] if (cmap is not None and "ve_proj" in cmap) else self.ve_proj
        ve_outputs = [
            ve_prj(*(ve_gen(b(idx)) if ve_gen is not None else b(idx)))
            if ve_prj is not None else (ve_gen(b(idx)) if ve_gen is not None else b(idx))
            for b in self.ve_banks
        ]
        mps = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        return d_ids, (psi0_re, psi0_im), (z0_re, z0_im), v0_pair, ve_outputs, mps.sites_re, mps.sites_im

    def _run_stage_blocks(
        self, stage_sites: tuple[list[Tensor], list[Tensor]], stage_spec: tuple[Any, ...], ctx_pack: tuple[Any, ...], p_vac: Tensor | None,
        allow_compiled: bool = True,
    ) -> tuple[list[Tensor], list[Tensor], Tensor | None]:
        sites_re, sites_im = stage_sites
        blocks, kinds, ve_map, mlp_map, mlps, hw_offset = stage_spec
        doc_ids, v0_pair, ve_outputs, psi0_pair = ctx_pack
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled())
        cmap = self._compiled_trunk_fn if (allow_compiled and not use_ckpt and self._can_use_compiled_blocks()) else None
        for i, blk in enumerate(blocks):
            ve_pair = ve_outputs[ve_map[i]] if i in ve_map else None
            mlp_mod = mlps[mlp_map[i]] if i in mlp_map else None
            mlp_fn = cmap.get(id(mlp_mod), mlp_mod) if (cmap is not None and mlp_mod is not None) else mlp_mod
            if use_ckpt and (self.cfg.grad_checkpoint_mode == "all" or kinds[i] == "cond"):
                def _ckpt(sr_t: tuple[Tensor, ...], si_t: tuple[Tensor, ...], b_m: nn.Module = blk, k_s: str = kinds[i], vp: Any = ve_pair, mm: Any = mlp_mod, slot: int = hw_offset + i):
                    nr, ni, p_nc, _, _ = run_layer_dense(b_m, k_s, (list(sr_t), list(si_t)), (doc_ids, v0_pair, vp, psi0_pair), (slot, mm, self.psi0_highway))
                    return tuple(nr), tuple(ni), (p_nc if p_nc is not None else nr[0].new_empty(0))

                nr_t, ni_t, p_nc_t = checkpoint(_ckpt, tuple(sites_re), tuple(sites_im), use_reentrant=False)
                sites_re, sites_im, p_nc = list(nr_t), list(ni_t), (p_nc_t if p_nc_t.numel() > 0 else None)
            else:
                sites_re, sites_im, p_nc, _, _ = run_layer_dense(
                    blk, kinds[i], (sites_re, sites_im), (doc_ids, v0_pair, ve_pair, psi0_pair), (hw_offset + i, mlp_fn, self.psi0_highway, cmap)
                )
            if p_nc is not None:
                p_vac = accumulate_algebraic_p_vac(p_vac, p_nc, self.num_registers)
        return sites_re, sites_im, p_vac

    def _run_core_iteration_dense(
        self, cur_sites: tuple[list[Tensor], list[Tensor]], pre_sites: tuple[list[Tensor], list[Tensor]],
        target_norms: list[Tensor], loop_idx: int, ctx_pack: tuple[Any, ...],
        cached_kv: dict[int, Any], p_vac: Tensor | None, audit_or_mask: Tensor | bool | None = None,
    ) -> tuple[list[Tensor], list[Tensor], Tensor | None, list[dict[str, Any]], list[dict[str, Any]]]:
        doc_ids, v0_pair, ve_outputs, psi0_pair = ctx_pack
        capture_audit = bool(audit_or_mask is True)
        eff_mask = audit_or_mask if isinstance(audit_or_mask, Tensor) else None
        use_fp32_core = cur_sites[0][0].dtype == torch.float32 and self._has_bf16_core_weights() is False and (not self.training) and self.cfg.loop_mode in ("adaptive_ouro", "adaptive_mor") and cur_sites[0][0].is_cuda
        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks(use_fp32_core=use_fp32_core, capture_audit=capture_audit) else None
        norm_fn = cmap.get("stabilize_mps", stabilize_mps_norms_bf16) if cmap is not None else stabilize_mps_norms_bf16
        if cmap is not None and "input_injector" in cmap:
            gamma_t = (
                self.input_injector.compute_gamma(loop_idx)
                if hasattr(self.input_injector, "compute_gamma")
                else self.input_injector.compute_gamma_raw(loop_idx)
            )
            cur_re, cur_im = cmap["input_injector"](cur_sites, pre_sites, gamma_t)
        else:
            cur_re, cur_im = self.input_injector(cur_sites, pre_sites, loop_idx)
        if cmap is not None and "step_phase_table" in cmap:
            cur_re, cur_im = cmap["step_phase_table"](cur_re, cur_im, self.step_phase_table.compute_phi(loop_idx))
        else:
            cur_re, cur_im = self.step_phase_table(cur_re, cur_im, loop_idx)
        cur_re, cur_im = norm_fn(cur_re, cur_im, target_norms, eps=LOOP_NORM_EPS)
        tebd_recs, axis2_recs = [], []
        hw_off, use_shared_kv = self.cfg.prelude_layers, (self.cfg.kv_mode == "shared_prefix")
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled() and not capture_audit)
        core_cmap = cmap if not use_ckpt else None

        for i, blk in enumerate(self.core_blocks):
            ve_pair = ve_outputs[self.core_ve_map[i]] if i in self.core_ve_map else None
            mlp_mod = self.core_channel_mlps[self.core_mlp_map[i]] if i in self.core_mlp_map else None
            mlp_fn = core_cmap.get(id(mlp_mod), mlp_mod) if (core_cmap is not None and mlp_mod is not None) else mlp_mod
            if use_shared_kv and loop_idx > 0 and self.core_kinds[i] == "cond":
                ckv: Any = (eff_mask, cached_kv.get(i), "shared_adaptive") if eff_mask is not None else cached_kv.get(i)
            elif eff_mask is not None:
                ckv = (eff_mask, cached_kv.get(i))
            else:
                ckv = None
            if use_ckpt and (self.cfg.grad_checkpoint_mode == "all" or self.core_kinds[i] == "cond") and eff_mask is None:
                def _ckpt(sr_t: tuple[Tensor, ...], si_t: tuple[Tensor, ...], ck_in: Any, b_m: nn.Module = blk, k_s: str = self.core_kinds[i], vp: Any = ve_pair, mm: Any = mlp_mod, slot: int = hw_off + i):
                    nr, ni, p_nc, nkv, _ = run_layer_dense(
                        b_m, k_s, (list(sr_t), list(si_t)), (doc_ids, v0_pair, vp, psi0_pair),
                        (slot, mm, self.psi0_highway), cached_kv=ck_in, use_shared_prefix=use_shared_kv,
                    )
                    empty = nr[0].new_empty(0)
                    kv_out = nkv if (nkv is not None and len(nkv) == 4) else (empty, empty, empty, empty)
                    return tuple(nr), tuple(ni), (p_nc if p_nc is not None else empty), kv_out

                nr_t, ni_t, p_nc_t, kv_t = checkpoint(_ckpt, tuple(cur_re), tuple(cur_im), ckv, use_reentrant=False)
                cur_re, cur_im = list(nr_t), list(ni_t)
                p_nc = p_nc_t if p_nc_t.numel() > 0 else None
                new_kv = kv_t if kv_t[0].numel() > 0 else None
                a_info = None
            else:
                cur_re, cur_im, p_nc, new_kv, a_info = run_layer_dense(
                    blk, self.core_kinds[i], (cur_re, cur_im), (doc_ids, v0_pair, ve_pair, psi0_pair),
                    (hw_off + i, mlp_fn, self.psi0_highway, core_cmap), cached_kv=ckv, use_shared_prefix=use_shared_kv, capture_audit=capture_audit,
                )
            if new_kv is not None and ((eff_mask is not None) or (use_shared_kv and loop_idx == 0)):
                cached_kv[i] = new_kv
            if p_nc is not None:
                if eff_mask is not None:
                    if bool(eff_mask.any().item()):
                        p_nc_masked = torch.where(eff_mask.unsqueeze(1), p_nc, p_nc.new_zeros(()))
                        p_vac = accumulate_algebraic_p_vac(p_vac, p_nc_masked, self.num_registers)
                else:
                    p_vac = accumulate_algebraic_p_vac(p_vac, p_nc, self.num_registers)
            if a_info is not None:
                tebd_recs.append(a_info["tebd"])
                axis2_recs.append(a_info["axis2"])
        cur_re, cur_im = norm_fn(cur_re, cur_im, target_norms, eps=LOOP_NORM_EPS)
        return cur_re, cur_im, p_vac, tebd_recs, axis2_recs

    def _run_core_iteration_compacted(
        self, cur_sites: tuple[list[Tensor], list[Tensor]], pre_sites: tuple[list[Tensor], list[Tensor]],
        target_norms: list[Tensor], loop_idx: int, active_flat: Tensor, ctx_pack: tuple[Any, ...],
        kv_buffers: dict[int, Any], p_vac: Tensor | None,
    ) -> tuple[list[Tensor], list[Tensor], Tensor | None]:
        doc_ids, v0_pair, ve_outputs, psi0_pair = ctx_pack
        bsz, seq_t = doc_ids.shape
        active_info = (active_flat, active_flat // seq_t, active_flat % seq_t, seq_t)
        gather = lambda ts: [s.reshape(bsz * seq_t, *s.shape[2:])[active_flat].unsqueeze(0) for s in ts]
        act_re, act_im = gather(cur_sites[0]), gather(cur_sites[1])
        pre_act_re, pre_act_im = gather(pre_sites[0]), gather(pre_sites[1])
        tgt_act = [t.reshape(bsz * seq_t, 1, 1, 1)[active_flat].unsqueeze(0) for t in target_norms]
        v0_act = (v0_pair[0].reshape(bsz * seq_t, self.complex_dim)[active_flat].unsqueeze(0), v0_pair[1].reshape(bsz * seq_t, self.complex_dim)[active_flat].unsqueeze(0))
        p0_act = (psi0_pair[0].reshape(bsz * seq_t, *psi0_pair[0].shape[2:])[active_flat].unsqueeze(0), psi0_pair[1].reshape(bsz * seq_t, *psi0_pair[1].shape[2:])[active_flat].unsqueeze(0))

        act_re, act_im = self.input_injector((act_re, act_im), (pre_act_re, pre_act_im), loop_idx)
        act_re, act_im = self.step_phase_table(act_re, act_im, loop_idx)
        act_re, act_im = stabilize_mps_norms_bf16(act_re, act_im, tgt_act, eps=LOOP_NORM_EPS)

        hw_off, use_shared_kv = self.cfg.prelude_layers, (self.cfg.kv_mode == "shared_prefix")
        for i, blk in enumerate(self.core_blocks):
            kind = self.core_kinds[i]
            if kind == "coh":
                if i not in kv_buffers:
                    kv_buffers[i] = (act_re[0].new_zeros((bsz, self.num_registers, seq_t, self.subspace_dim)), act_im[0].new_zeros((bsz, self.num_registers, seq_t, self.subspace_dim)))
                act_re, act_im, kv_buffers[i] = run_coh_compacted(blk, (act_re, act_im), kv_buffers[i], active_info, doc_ids)
            else:
                assert isinstance(blk, QuantumConditioningBlock)
                ve_act = (
                    (ve_outputs[self.core_ve_map[i]][0].reshape(bsz * seq_t, self.complex_dim)[active_flat].unsqueeze(0),
                     ve_outputs[self.core_ve_map[i]][1].reshape(bsz * seq_t, self.complex_dim)[active_flat].unsqueeze(0))
                    if i in self.core_ve_map else None
                )
                if i not in kv_buffers:
                    kv_buffers[i] = tuple(act_re[0].new_zeros((bsz, blk.num_heads, seq_t, blk.head_dim)) for _ in range(4))
                act_re, act_im, pnc_act, kv_buffers[i] = run_cond_compacted(
                    blk, (act_re, act_im), kv_buffers[i], (doc_ids, v0_act, ve_act), active_info, reuse_kv=(use_shared_kv and loop_idx > 0)
                )
                if pnc_act is not None:
                    pnc_full = pnc_act.new_zeros((bsz * seq_t, blk.num_heads)).index_copy(0, active_flat, pnc_act.squeeze(0).transpose(0, 1)).reshape(bsz, seq_t, blk.num_heads).transpose(1, 2)
                    p_vac = accumulate_algebraic_p_vac(p_vac, pnc_full, self.num_registers)
            mlp_mod = self.core_channel_mlps[self.core_mlp_map[i]] if i in self.core_mlp_map else None
            act_re, act_im = run_purity_bounded_post_block_steps(
                (act_re, act_im), mlp_mod, self.psi0_highway, (hw_off + i, kind, p0_act),
                (getattr(blk, "site_probe_re", None), getattr(blk, "site_probe_im", None)), 0.0, eps=LOOP_NORM_EPS,
            )
        act_re, act_im = stabilize_mps_norms_bf16(act_re, act_im, tgt_act, eps=LOOP_NORM_EPS)
        full_re, full_im = scatter_active_sites(cur_sites, (act_re, act_im), active_flat, bsz, seq_t)
        return full_re, full_im, p_vac

    def _extract_ket_summary_4d(self, sites_re: list[Tensor], sites_im: list[Tensor]) -> Tensor:
        bsz, seq_t = sites_re[0].shape[:2]
        xr, xi = extract_mps_site_summary(sites_re, sites_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
        return torch.sqrt(xr.float().square() + xi.float().square() + LOOP_NORM_EPS).view(bsz, seq_t, self.num_registers, self.subspace_dim)

    def _extract_final_readout_states(self, sites_re: list[Tensor], sites_im: list[Tensor], bsz: int, seq_t: int) -> tuple[Tensor, Tensor]:
        if self.bond_dim == 1:
            return _split_complex_l2_normalize(torch.stack([s[:, :, 0, :, 0] for s in sites_re], dim=2), torch.stack([s[:, :, 0, :, 0] for s in sites_im], dim=2), eps=LOOP_NORM_EPS)
        pur_re, pur_im = to_single_site_purifications(sites_re, sites_im)
        if self.cfg.multi_fiber_readout:
            return pur_re, pur_im
        r_env = pur_re.size(-1)
        assert self.readout_env_probe_re is not None and self.readout_env_probe_im is not None
        pr = self.readout_env_probe_re[:, :r_env].view(1, 1, self.num_registers, 1, r_env).to(dtype=pur_re.dtype)
        pi = self.readout_env_probe_im[:, :r_env].view(1, 1, self.num_registers, 1, r_env).to(dtype=pur_im.dtype)
        return _split_complex_l2_normalize(
            (pur_re * pr + pur_im * pi).sum(dim=-1).view(bsz, seq_t, self.num_registers, self.subspace_dim),
            (pur_im * pr - pur_re * pi).sum(dim=-1).view(bsz, seq_t, self.num_registers, self.subspace_dim),
            eps=LOOP_NORM_EPS,
        )

    def _has_bf16_core_weights(self) -> bool:
        """Return True if Core/Coda weights were explicitly cast to `bfloat16`."""
        return any(
            p.dtype == torch.bfloat16
            for mod in (self.core_blocks, self.core_channel_mlps, self.coda_blocks, self.coda_channel_mlps)
            for p in mod.parameters()
        )

    def forward_backbone_with_aux(
        self, idx: Tensor, doc_ids: Tensor | None = None, return_loop_states: bool = False, compact_active_tokens: bool | None = None
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor], Tensor | None, dict[str, Any]]:
        """Run Prelude -> Core^K -> Coda (`0` forbidden ops, `0` `complex64`) returning `(psi_re, psi_im, z0, p_vac, aux)`."""
        is_adaptive = self.cfg.loop_mode in ("adaptive_ouro", "adaptive_mor")
        eval_adaptive = (not self.training) and is_adaptive
        use_fp32_adaptive_eval = eval_adaptive and idx.is_cuda and (
            self.cfg.enable_eval_compaction if compact_active_tokens is None else (self.cfg.enable_eval_compaction or bool(compact_active_tokens))
        )
        bf16_core_weights = eval_adaptive and self._has_bf16_core_weights()
        use_fp32_core = use_fp32_adaptive_eval and (not bf16_core_weights)
        req_compaction = self.cfg.enable_eval_compaction if compact_active_tokens is None else bool(compact_active_tokens)
        use_compaction = eval_adaptive and req_compaction and (not bf16_core_weights)
        allow_compiled = self._can_use_compiled_blocks(use_compaction=use_compaction, use_fp32_core=use_fp32_core)
        cmap = self._compiled_trunk_fn if allow_compiled else None

        d_ids, psi0_pair, z0_pair, v0_pair, ve_outputs, sites_re, sites_im = self._prepare_inputs(
            idx, doc_ids, allow_compiled=allow_compiled
        )
        bsz, seq_t = idx.shape
        ctx_pack = (d_ids, v0_pair, ve_outputs, psi0_pair)
        pre_spec = (self.prelude_blocks, self.prelude_kinds, self.prelude_ve_map, self.prelude_mlp_map, self.prelude_channel_mlps, 0)
        pre_re, pre_im, p_vac = self._run_stage_blocks(
            (sites_re, sites_im), pre_spec, ctx_pack, None, allow_compiled=allow_compiled
        )
        target_norms = compute_mps_site_norms(pre_re, pre_im, eps=LOOP_NORM_EPS)

        k_loops = max(1, min(int(self.cfg.num_loops), int(self._active_num_loops)))
        tbptt = self.cfg.truncated_bptt_steps
        detach_before = k_loops - int(tbptt) if (self.training and torch.is_grad_enabled() and tbptt is not None and 0 < int(tbptt) < k_loops) else 0
        cached_kv: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        kv_buffers: dict[int, Any] = {}
        loop_states: list[Tensor] = []
        aux: dict[str, Any] = {}

        prev_tf32: bool | None = None
        if use_fp32_core and idx.is_cuda and not torch.compiler.is_compiling():
            prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = False

        try:
            with (torch.amp.autocast(device_type=idx.device.type, enabled=False) if use_fp32_core else nullcontext()):
                if use_fp32_core:
                    pre_re, pre_im = [s.float() for s in pre_re], [s.float() for s in pre_im]
                    v0_pair = (v0_pair[0].float(), v0_pair[1].float())
                    ve_outputs = [(vr.float(), vi.float()) for vr, vi in ve_outputs]
                    psi0_pair = (psi0_pair[0].float(), psi0_pair[1].float())
                    p_vac = p_vac.float() if p_vac is not None else None
                    ctx_pack = (d_ids, v0_pair, ve_outputs, psi0_pair)

                cur_re, cur_im = pre_re, pre_im
                acc_re, acc_im = [s.new_zeros(s.shape) for s in cur_re], [s.new_zeros(s.shape) for s in cur_im]
                survival = idx.new_ones((bsz, seq_t), dtype=torch.float32)
                cum_pi = idx.new_zeros((bsz, seq_t), dtype=torch.float32)
                active_mask = idx.new_ones((bsz, seq_t), dtype=torch.bool)
                exit_steps = idx.new_full((bsz, seq_t), k_loops, dtype=torch.long)
                pi_list: list[Tensor] = []
                mor_probs, mor_assigned = None, None
                if self.cfg.loop_mode == "adaptive_mor":
                    xp_r, xp_i = extract_mps_site_summary(pre_re, pre_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
                    mor_fn = cmap["halting_mor"] if cmap is not None else self.halting_gate.forward_mor_probs
                    mor_probs = _fold_mor_exit_probs(mor_fn(xp_r, xp_i), k_loops)
                    mor_assigned = mor_probs.argmax(dim=-1) + 1
                    aux["exit_probs"] = mor_probs
                    aux["expected_loops"] = (mor_probs * torch.arange(1, k_loops + 1, device=idx.device, dtype=torch.float32)).sum(dim=-1)

                for t in range(k_loops):
                    with (torch.no_grad() if t < detach_before else torch.enable_grad()):
                        if t == detach_before and detach_before > 0:
                            cur_re, cur_im = [s.detach() for s in cur_re], [s.detach() for s in cur_im]
                            acc_re, acc_im = [s.detach() for s in acc_re], [s.detach() for s in acc_im]
                            survival, pi_list = survival.detach(), [p.detach() for p in pi_list]
                            p_vac = p_vac.detach() if p_vac is not None else None

                        if use_compaction:
                            if self.cfg.loop_mode == "adaptive_mor" and mor_assigned is not None:
                                active_mask = mor_assigned >= (t + 1)
                            active_flat = torch.nonzero(active_mask.reshape(-1), as_tuple=False).squeeze(-1)
                            if active_flat.numel() == bsz * seq_t:
                                cur_re, cur_im, p_vac, _, _ = self._run_core_iteration_dense(
                                    (cur_re, cur_im), (pre_re, pre_im), target_norms, t, ctx_pack, cached_kv, p_vac, active_mask
                                )
                                kv_buffers.update(cached_kv)
                            elif active_flat.numel() > 0:
                                cur_re, cur_im, p_vac = self._run_core_iteration_compacted((cur_re, cur_im), (pre_re, pre_im), target_norms, t, active_flat, ctx_pack, kv_buffers, p_vac)
                        else:
                            step_mask = (mor_assigned >= (t + 1)) if (self.cfg.loop_mode == "adaptive_mor" and mor_assigned is not None) else active_mask
                            audit_arg = step_mask if eval_adaptive else None
                            next_re, next_im, p_vac, _, _ = self._run_core_iteration_dense((cur_re, cur_im), (pre_re, pre_im), target_norms, t, ctx_pack, cached_kv, p_vac, audit_arg)
                            if eval_adaptive:
                                m_f = step_mask.view(bsz, seq_t, 1, 1, 1)
                                cur_re, cur_im = [torch.where(m_f, nr, cr) for nr, cr in zip(next_re, cur_re)], [torch.where(m_f, ni, ci) for ni, ci in zip(next_im, cur_im)]
                            else:
                                cur_re, cur_im = next_re, next_im

                        if self.cfg.loop_mode == "adaptive_ouro":
                            xt_r, xt_i = extract_mps_site_summary(cur_re, cur_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
                            if cmap is not None and "halting_halt" in cmap:
                                h_t = cmap["halting_halt"](xt_r, xt_i, self.halting_gate.step_bias_for(t))
                            else:
                                h_t = self.halting_gate.forward_halt_prob(xt_r, xt_i, t)
                            pi_t = survival * h_t if t < k_loops - 1 else survival
                            survival = survival * (1.0 - h_t)
                            pi_list.append(pi_t)
                            if self.training:
                                w_5d = pi_t.view(bsz, seq_t, 1, 1, 1)
                                acc_re, acc_im = [ar + w_5d.to(dtype=cr.dtype) * cr for ar, cr in zip(acc_re, cur_re)], [ai + w_5d.to(dtype=ci.dtype) * ci for ai, ci in zip(acc_im, cur_im)]
                            else:
                                cum_next = cum_pi + pi_t
                                exit_now = active_mask & ((cum_next >= float(self.cfg.early_exit_threshold)) | (t == k_loops - 1))
                                w_5d = torch.where(exit_now, 1.0 - cum_pi, torch.where(active_mask, pi_t, pi_t.new_zeros(()))).view(bsz, seq_t, 1, 1, 1)
                                acc_re, acc_im = [ar + w_5d.to(dtype=cr.dtype) * cr for ar, cr in zip(acc_re, cur_re)], [ai + w_5d.to(dtype=ci.dtype) * ci for ai, ci in zip(acc_im, cur_im)]
                                exit_steps, cum_pi, active_mask = torch.where(exit_now, t + 1, exit_steps), torch.where(active_mask, cum_next, cum_pi), active_mask & (~exit_now)
                        elif self.cfg.loop_mode == "adaptive_mor" and mor_probs is not None and mor_assigned is not None:
                            if self.training:
                                w_5d = mor_probs[:, :, t].view(bsz, seq_t, 1, 1, 1)
                                acc_re, acc_im = [ar + w_5d.to(dtype=cr.dtype) * cr for ar, cr in zip(acc_re, cur_re)], [ai + w_5d.to(dtype=ci.dtype) * ci for ai, ci in zip(acc_im, cur_im)]
                            else:
                                ex = (mor_assigned == (t + 1)).view(bsz, seq_t, 1, 1, 1)
                                acc_re, acc_im, exit_steps = [torch.where(ex, cr, ar) for ar, cr in zip(acc_re, cur_re)], [torch.where(ex, ci, ai) for ai, ci in zip(acc_im, cur_im)], mor_assigned

                        if return_loop_states:
                            loop_states.append(self._extract_ket_summary_4d(cur_re, cur_im))

                if is_adaptive:
                    while return_loop_states and len(loop_states) < k_loops:
                        loop_states.append(loop_states[-1])
                    norm_fn = cmap.get("stabilize_mps", stabilize_mps_norms_bf16) if cmap is not None else stabilize_mps_norms_bf16
                    core_out_re, core_out_im = norm_fn(acc_re, acc_im, target_norms, eps=LOOP_NORM_EPS)
                    if self.cfg.loop_mode == "adaptive_ouro" and pi_list:
                        while len(pi_list) < k_loops:
                            pi_list.append(pi_list[-1].new_zeros((bsz, seq_t)))
                        ep = torch.stack(pi_list, dim=-1)
                        aux["exit_probs"] = ep
                        aux["expected_loops"] = (ep * torch.arange(1, k_loops + 1, device=idx.device, dtype=torch.float32)).sum(dim=-1)
                    aux["exit_steps"] = exit_steps
                else:
                    core_out_re, core_out_im = cur_re, cur_im

                if return_loop_states:
                    aux["loop_states"] = loop_states
                coda_spec = (self.coda_blocks, self.coda_kinds, self.coda_ve_map, self.coda_mlp_map, self.coda_channel_mlps, self.cfg.prelude_layers + self.cfg.core_layers)
                fin_re, fin_im, p_vac = self._run_stage_blocks(
                    (core_out_re, core_out_im), coda_spec, ctx_pack, p_vac, allow_compiled=allow_compiled
                )
                fin_fn = cmap.get("extract_final", self._extract_final_readout_states) if cmap is not None else self._extract_final_readout_states
                psi_re, psi_im = fin_fn(fin_re, fin_im, bsz, seq_t)
                return psi_re, psi_im, z0_pair, p_vac, aux
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True

    def forward_backbone(self, idx: Tensor, doc_ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Run Prelude -> Core^K -> Coda returning readout register states `(psi_re, psi_im)`."""
        psi_re, psi_im, _, _, _ = self.forward_backbone_with_aux(idx, doc_ids=doc_ids)
        return psi_re, psi_im

    def _run_readout_features(self, psi_re: Tensor, psi_im: Tensor, p_vac: Tensor | None) -> Tensor:
        use_fp32_core = psi_re.is_cuda and psi_re.dtype == torch.float32 and (not self.training) and (not self._has_bf16_core_weights())
        if self._can_use_compiled_blocks(use_fp32_core=use_fp32_core) and self._compiled_trunk_fn is not None and "readout_features" in self._compiled_trunk_fn:
            return self._compiled_trunk_fn["readout_features"](psi_re, psi_im, fiber_weights=self.readout_fiber_weights, p_vac=p_vac)
        return self.readout.extract_readout_features(psi_re, psi_im, fiber_weights=self.readout_fiber_weights, p_vac=p_vac)

    def extract_readout_features(self, idx: Tensor, doc_ids: Tensor | None = None, compact_active_tokens: bool | None = None) -> Tensor:
        """Compute `(B, T, d_read)` features for `evaluate_qubit_ensemble_*` without full logits."""
        psi_re, psi_im, z0_pair, p_vac, aux = self.forward_backbone_with_aux(idx, doc_ids=doc_ids, compact_active_tokens=compact_active_tokens)
        self._last_eval_aux = aux
        if self.cfg.use_copy_gate:
            self._last_eval_copy_ctx = (idx.detach(), (z0_pair[0].detach(), z0_pair[1].detach()))
        return self._run_readout_features(psi_re, psi_im, p_vac)

    def forward_loss(self, idx: Tensor, targets: Tensor, doc_ids: Tensor | None = None) -> tuple[Tensor, dict[str, Any]]:
        """Compute chunked CE loss (+ Ouro KL prior if `adaptive_ouro`) with zero training purity penalty."""
        return self.forward(idx, doc_ids=doc_ids, targets=targets, return_loop_states=False)

    def forward(
        self, idx: Tensor, doc_ids: Tensor | None = None, targets: Tensor | None = None,
        return_loop_states: bool = False, compact_active_tokens: bool | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Return `(loss, aux)` when `targets` is given, else `(h_read, aux)` (`PROJECT.md` contract)."""
        psi_re, psi_im, z0_pair, p_vac, aux = self.forward_backbone_with_aux(
            idx, doc_ids=doc_ids, return_loop_states=return_loop_states, compact_active_tokens=compact_active_tokens
        )
        h_read = self._run_readout_features(psi_re, psi_im, p_vac)
        if targets is None:
            if self.cfg.use_copy_gate:
                self._last_eval_copy_ctx = (idx.detach(), (z0_pair[0].detach(), z0_pair[1].detach()))
            aux["readout_norm"] = h_read.detach().float().norm(dim=-1).mean()
            return h_read, aux
        ce_loss, r_aux = self.readout.forward_loss_from_features(
            h_read, targets, phase_table=self.read_in.phase_table, read_in=self.read_in, idx=idx, z0_pair=z0_pair
        )
        out_aux: dict[str, Any] = {**r_aux, **aux, "ce_loss": ce_loss.detach()}
        total_loss = ce_loss
        if self.cfg.loop_mode == "adaptive_ouro" and "exit_probs" in aux:
            kl_loss = compute_ouro_kl_loss(aux["exit_probs"], self.cfg.ouro_kl_beta)
            total_loss = total_loss + kl_loss
            out_aux["kl_exit_loss"] = kl_loss
        elif self.cfg.loop_mode == "adaptive_mor" and self.cfg.mor_ponder_beta > 0.0 and "expected_loops" in aux:
            ponder_loss = float(self.cfg.mor_ponder_beta) * aux["expected_loops"].mean()
            total_loss = total_loss + ponder_loss
            out_aux["mor_ponder_loss"] = ponder_loss
        return total_loss, out_aux

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(self.read_in.phase_table, read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(self, h_read: Tensor, targets: Tensor, eval_chunk_size: int | None = None) -> tuple[float, float, int]:
        eff_chunk = int(self.cfg.eval_vocab_chunk_size if eval_chunk_size is None else eval_chunk_size)
        idx_arg, z0_arg = None, None
        if self.cfg.use_copy_gate and self._last_eval_copy_ctx is not None:
            if tuple(self._last_eval_copy_ctx[0].shape) == tuple(h_read.shape[:-1]):
                idx_arg, z0_arg = self._last_eval_copy_ctx
            self._last_eval_copy_ctx = None
        return self.readout.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=eff_chunk, idx=idx_arg, z0_pair=z0_arg)

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.readout.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def wrap_phases_(self) -> None:
        self.read_in.phase_table.wrap_phases_()
        self.step_phase_table.phase_table.wrap_phases_()
        for bank in self.ve_banks:
            if hasattr(bank, "phase_table"):
                bank.phase_table.wrap_phases_()
        if hasattr(self.readout.strategy, "_eval_cache_valid"):
            self.readout.strategy._eval_cache_valid = False

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        return {
            "read_in": self.read_in.phase_table.export_int8(),
            "step_phase": self.step_phase_table.phase_table.export_int8(),
            **{f"ve_{i}": b.phase_table.export_int8() for i, b in enumerate(self.ve_banks) if hasattr(b, "phase_table")},
        }

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        if "read_in" in exported:
            self.read_in.phase_table.load_int8_(exported["read_in"])
        if "step_phase" in exported:
            self.step_phase_table.phase_table.load_int8_(exported["step_phase"])
        for i, bank in enumerate(self.ve_banks):
            if f"ve_{i}" in exported and hasattr(bank, "phase_table"):
                bank.phase_table.load_int8_(exported[f"ve_{i}"])
        if hasattr(self.readout.strategy, "_eval_cache_valid"):
            self.readout.strategy._eval_cache_valid = False

    @torch.no_grad()
    def compute_loop_diagnostics(self, idx: Tensor, doc_ids: Tensor | None = None) -> dict[str, Any]:
        """Strictly eval-only per-loop `Q4` entanglement + over-smoothing + `IsoErr` telemetry."""
        was_training = self.training
        saved_cmap = self._compiled_trunk_fn
        self._compiled_trunk_fn = None
        self.eval()
        try:
            d_ids, psi0_pair, _, v0_pair, ve_outputs, sites_re, sites_im = self._prepare_inputs(idx, doc_ids, allow_compiled=False)
            ctx_pack = (d_ids, v0_pair, ve_outputs, psi0_pair)
            pre_spec = (self.prelude_blocks, self.prelude_kinds, self.prelude_ve_map, self.prelude_mlp_map, self.prelude_channel_mlps, 0)
            pre_re, pre_im, _ = self._run_stage_blocks((sites_re, sites_im), pre_spec, ctx_pack, None, allow_compiled=False)
            target_norms = compute_mps_site_norms(pre_re, pre_im, eps=LOOP_NORM_EPS)
            cur_re, cur_im, cached_kv = pre_re, pre_im, {}
            prev_ket = extract_mps_site_summary(cur_re, cur_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
            prev_purity = float(summarize_mps_q4_iteration(cur_re, cur_im, [], [], self.subspace_dim)["marginal_purity_mean"])

            k_diag = max(1, min(int(self.cfg.num_loops), int(self._active_num_loops)))
            per_loop, pi_list, survival = [], [], idx.new_ones(idx.shape, dtype=torch.float32)
            for t in range(k_diag):
                cur_re, cur_im, _, tebd_recs, axis2_recs = self._run_core_iteration_dense((cur_re, cur_im), (pre_re, pre_im), target_norms, t, ctx_pack, cached_kv, None, True)
                q4 = summarize_mps_q4_iteration(cur_re, cur_im, tebd_recs, axis2_recs, self.subspace_dim)
                cur_ket = extract_mps_site_summary(cur_re, cur_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
                fid = compute_pairwise_token_fidelity(cur_ket[0], cur_ket[1])
                res, step_cos = compute_iteration_residual_and_cosine(prev_ket, cur_ket)
                p_drift = float(q4["marginal_purity_mean"]) - prev_purity
                prev_ket, prev_purity = cur_ket, float(q4["marginal_purity_mean"])
                if self.cfg.loop_mode == "adaptive_ouro":
                    h_t = self.halting_gate.forward_halt_prob(cur_ket[0], cur_ket[1], t)
                    pi_list.append(survival * h_t if t < k_diag - 1 else survival)
                    survival = survival * (1.0 - h_t)
                per_loop.append({
                    "loop_idx": t + 1, **q4, "pairwise_token_fidelity": round(fid, 6),
                    "iteration_contraction_residual": round(res, 6), "fixed_point_residual": round(res, 6),
                    "step_cosine": round(step_cos, 6), "rdm_purity_drift": round(p_drift, 6),
                })

            exp_loops, exit_entropy, per_step_probs = float(k_diag), 0.0, [0.0] * k_diag
            per_step_probs[-1] = 1.0
            if self.cfg.loop_mode == "adaptive_ouro" and pi_list:
                exp_loops, exit_entropy, per_step_probs = summarize_exit_distribution(torch.stack(pi_list, dim=-1))
            elif self.cfg.loop_mode == "adaptive_mor":
                xp_r, xp_i = extract_mps_site_summary(pre_re, pre_im, self.state_probe_re, self.state_probe_im, eps=LOOP_NORM_EPS)
                mor_probs = _fold_mor_exit_probs(self.halting_gate.forward_mor_probs(xp_r, xp_i), k_diag)
                exp_loops, exit_entropy, per_step_probs = summarize_exit_distribution(mor_probs)
            return {
                "per_loop": per_loop, "iso_err": compute_qubit_ensemble_unitary_errors(self),
                "expected_loops": exp_loops, "exit_entropy": exit_entropy, "per_step_exit_probs": per_step_probs,
                "max_pairwise_token_fidelity": max((float(r["pairwise_token_fidelity"]) for r in per_loop), default=0.0),
            }
        finally:
            self._compiled_trunk_fn = saved_cmap
            if was_training:
                self.train()


def build_looped_qubit_ensemble_model(cfg: LoopedQubitEnsembleConfig) -> LoopedQubitEnsembleGPT:
    """Construct a zero-data-peek `LoopedQubitEnsembleGPT` from `LoopedQubitEnsembleConfig`."""
    return LoopedQubitEnsembleGPT(cfg)


def _split_core_params(params: list[nn.Parameter], core_ids: set[int]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    return [p for p in params if id(p) not in core_ids], [p for p in params if id(p) in core_ids]


def build_looped_qubit_ensemble_optimizers(
    model: LoopedQubitEnsembleGPT, opt_cfg: QubitEnsembleOptConfig | None = None,
    core_lr_scale_mode: CoreLRScaleMode | None = None, batch_tokens: int = DEFAULT_QE_BATCH_TOKENS,
) -> QubitEnsembleOptimizerBundle:
    """Build `StiefelMuon` + zero-WD `AdamW` with Loop-muP $1/\\sqrt{K}$ core LR scaling (`<= 8` args)."""
    del batch_tokens
    cfg = opt_cfg if opt_cfg is not None else QubitEnsembleOptConfig(use_tail_ema=False, enable_fast_ema=False)
    part: QubitEnsembleParameterPartition = partition_qubit_ensemble_parameters(model, coincidence_gate_stiefel=bool(cfg.coincidence_gate_stiefel))
    k_loops = max(1, int(model.cfg.num_loops))
    mode = model.cfg.core_lr_scale_mode if core_lr_scale_mode is None else core_lr_scale_mode
    core_scale = 1.0 if mode == "none" else (1.0 / float(k_loops) if mode == "inv_k" else 1.0 / math.sqrt(float(k_loops)))
    d_scale = math.sqrt(float(DEFAULT_QE_DEPTH_MUP_BASE_LAYERS) / float(max(DEFAULT_QE_DEPTH_MUP_BASE_LAYERS, int(model.cfg.physical_depth)))) if cfg.use_depth_mup else 1.0
    core_ids = {id(p) for mod in model.core_parameter_modules() for p in mod.parameters()}

    muon_groups: list[dict[str, Any]] = []
    tc_non, tc_core = _split_core_params(part.trunk_complex_pairs, core_ids)
    for plist, lr_m in ((tc_non, cfg.muon_lr * d_scale), (tc_core, cfg.muon_lr * d_scale * core_scale)):
        if plist:
            muon_groups.append({"params": plist, "lr": lr_m, "weight_decay": 0.0, "is_complex_pair_group": True})
    if part.io_complex_pairs:
        muon_groups.append({"params": part.io_complex_pairs, "lr": cfg.stiefel_lr, "weight_decay": 0.0, "is_complex_pair_group": True})
    if cfg.rays_stiefel_muon and part.adamw_rays:
        muon_groups.append({"params": part.adamw_rays, "lr": cfg.rays_lr, "weight_decay": 0.0, "is_complex_pair_group": True})
    if part.muon_real_stiefel:
        muon_groups.append({"params": part.muon_real_stiefel, "lr": cfg.stiefel_lr, "weight_decay": 0.0, "is_complex_pair_group": False})
    for plist, scale in zip(_split_core_params(part.muon_real_euclidean, core_ids), (1.0, core_scale)):
        if plist:
            muon_groups.append({"params": plist, "lr": cfg.muon_lr * scale, "stiefel_penalty": 0.0, "polar_stiefel_retract": False, "weight_decay": cfg.weight_decay, "is_complex_pair_group": False})

    muon_opt = StiefelMuon(
        muon_groups, lr=cfg.muon_lr, momentum=0.95, weight_decay=cfg.weight_decay, decay_mode="cautious",
        aspect_scale=True, batched_ns=True, momentum_warmup_steps=int(cfg.momentum_warmup_steps), ema_momentum=bool(cfg.ema_momentum),
        config=StiefelMuonConfig(nesterov=True, ns_steps=5, polar_method="polar_express", stiefel_penalty=cfg.stiefel_penalty, retract_every=max(1, int(cfg.stiefel_retract_every)), use_normuon=True, normuon_beta2=0.95, polar_stiefel_retract=bool(cfg.polar_stiefel_retract)),
    ) if muon_groups else None

    is_free = bool(getattr(model.readout.strategy, "is_free_004", False))
    eff_vwd = float(cfg.vocab_wd) if cfg.vocab_wd is not None else (DEFAULT_QE_FREE_VOCAB_WD if is_free else 0.0)
    adam_groups: list[dict[str, Any]] = []
    for pl, lr_v, wd_v, is_ph in (
        (part.adamw_s1_phases, cfg.phase_lr, 0.0, True), (part.adamw_vocab_and_proto, cfg.vocab_lr, eff_vwd, False),
        (part.adamw_unigram, cfg.unigram_lr, float(cfg.unigram_wd), False), (part.adamw_cayley_and_angles, cfg.cayley_lr, 0.0, False),
        (part.adamw_scalar_gates, cfg.scalar_lr, 0.0, False), (part.adamw_ve_embeds, cfg.ve_lr, float(cfg.ve_wd), False),
    ):
        non_c, cor_c = _split_core_params(pl, core_ids)
        if non_c:
            adam_groups.append({"params": non_c, "lr": float(lr_v), "weight_decay": float(wd_v), "is_phase_group": is_ph})
        if cor_c:
            adam_groups.append({"params": cor_c, "lr": float(lr_v) * core_scale, "weight_decay": float(wd_v), "is_phase_group": is_ph})
    if not cfg.rays_stiefel_muon and part.adamw_rays:
        adam_groups.append({"params": part.adamw_rays, "lr": float(cfg.rays_lr), "weight_decay": 0.0, "is_phase_group": False})

    adam_opt = torch.optim.AdamW(adam_groups, lr=cfg.scalar_lr, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=0.0) if adam_groups else None
    base_muon_lrs = [float(pg["lr"]) for pg in muon_opt.param_groups] if muon_opt is not None else []
    base_adam_lrs = [float(pg["lr"]) for pg in adam_opt.param_groups] if adam_opt is not None else []
    m_dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    tail_ema = QubitEnsembleTailEMA(model, part.phase_tables, cfg.tail_ema_start_frac, cfg.tail_ema_rate, cfg.tail_ema_blend_alpha, shadow_device=(m_dev if m_dev.type == "cuda" else "cpu"), ema_mode=cfg.ema_mode, cooldown_fraction=cfg.cooldown_fraction) if cfg.use_tail_ema else None
    return QubitEnsembleOptimizerBundle(muon_opt=muon_opt, adam_opt=adam_opt, partition=part, base_muon_lrs=base_muon_lrs, base_adam_lrs=base_adam_lrs, tail_ema=tail_ema)


__all__ = [
    "CoreLRScaleMode", "LOOP_DEEPLOOP_REF_DEPTH", "LOOP_DEFAULT_CODA_LAYERS", "LOOP_DEFAULT_CORE_LAYERS",
    "LOOP_DEFAULT_NUM_LOOPS", "LOOP_DEFAULT_PRELUDE_LAYERS", "LOOP_HALT_EXIT_THRESHOLD", "LOOP_HALT_KL_BETA",
    "LOOP_TEBD_TIKHONOV_LAMBDA", "LoopMode", "LoopedQubitEnsembleConfig", "LoopedQubitEnsembleGPT",
    "ResidualScaleMode", "build_looped_qubit_ensemble_model", "build_looped_qubit_ensemble_optimizers",
]
