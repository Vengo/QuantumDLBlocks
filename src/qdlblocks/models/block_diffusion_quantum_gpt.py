r"""DiffusionGemma-Style Joint AR + Block-Diffusion Quantum LM (`EXPERIMENT_PLAN_114.md` / `Track B` / `F12`).

When to Use This Building Block:
- Use `BlockDiffusionQuantumGPT`, `BlockDiffusionQuantumConfig`, and `BlockDiffusionCorruptionArm`
  to run controlled 4-arm head-to-head comparisons on an **identical shared quantum backbone**:
  - Arm 0 (`PURE_AR`): Standard causal AR baseline (`forward_ar`).
  - Arm 1 (`UNIFORM_RANDOM`): DiffusionGemma-style uniform vocabulary token corruption (no `[MASK]`).
  - Arm 2 (`ABSORBING_MASK`): Discrete absorbing `[MASK]` (`50257`) block diffusion + unbiased MDLM
    `$1/t$` NELBO (`_WeightedParsevalProtoChunkedCEFn`).
  - Arm 3 (`QUANTUM_PHASE_CPTP`): Continuous $S^1$ equatorial phase diffusion + CPTP depolarization
    toward $I / d_{\text{sub}}$ with reverse quantum purification (`ControlledMcWeenyPurifier`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_114.md` / `M4`):
- Composes Wave 91 `QubitEnsembleReadIn`, `TEBDBrickworkLayer`, `ControlledMcWeenyPurifier`,
  `RationalGatedChannelMLP`, `Psi0HighwayGate`, `SU2QuantumKetBridge`, and `QubitEnsembleReadout`
  unchanged (Rule 6) with `F11`'s `flash_block_diffusion_pboson_attn_triton`,
  `BlockMaskedAxis2Entangler`, and `BlockIsolatedBigramKetSmear`.
- Enforces zero future-block / clean-target leakage (`doc_ids_2l` from `x_0`, `copy_gate` off on
  `z_t`, Arm 3 `ve_banks` + `v0_pair` + `read_in` corrupted cleanly with `0` `x_0` dependence at `t=1.0`),
  `0` `torch.complex64`, `0` forbidden ops in attention/entangler/purifier, and `0` training-time purity penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import functools
import math
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..kernels.block_diffusion_born_attn_triton import BlockDiffMaskConfig, CleanPrefixMaskMode
from ..layers.axis2_householder_entangler import Axis2GateMode
from ..layers.block_diffusion_blocks import (
    BlockDiffusionCoherentBlock,
    BlockDiffusionConditioningBlock,
    BlockDiffusionKVCache,
    BlockForwardContext,
    CoherentBlockParams,
    TimestepPhaseConditioner,
    _WeightedParsevalProtoChunkedCEFn,
    born_power_probs,
    build_latin_square_cptp_mps,
    compute_cached_readout_logits,
    eval_chunked_per_token_nll,
    sample_next_token,
)
from ..layers.block_masked_axis2_entangler import BlockIsolatedBigramKetSmear
from ..layers.looped_quantum_blocks import apply_psi0_highway_from_theta
from ..layers.qubit_channel_and_copy import ChannelMLPMode, RationalGatedChannelMLP
from ..layers.qubit_conditioning_block import (
    COND_INJECT_MAX_ETA,
    ConditioningBlockConfig,
    _resolve_compute_dtype,
    _split_complex_l2_normalize,
    compute_doc_ids_from_tokens,
    extract_mps_site_summary,
)
from ..layers.qubit_h3_upgrades import (
    ChannelMLPPlacement,
    CondSchurMode,
    CondWindowPattern,
    accumulate_algebraic_p_vac,
)
from ..layers.qubit_phase_lift import (
    DEFAULT_UNIGRAM_PRIOR_SCALE,
    TWO_PI,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
    _ParsevalProtoReadoutStrategy,
    compute_double_phase_bot_amplitudes,
)
from ..layers.qubit_tebd_brickwork import (
    MPSRegisterState,
    _mgs2_columns_fp32,
    from_product_registers,
    to_single_site_purifications,
)
from ..layers.qubit_unconstrained_ops import (
    PSI0_HW_MAX_THETA,
    ComplexRegisterVEProj,
    Psi0HighwayGate,
    QKVProjMode,
    from_multi_fiber_registers,
)
from ..layers.qubit_ve_and_smear import (
    BIGRAM_SMEAR_DEFAULT_ALPHA,
    VE_BOTTLENECK_DEFAULT_DIM,
    ContinuousBottleneckVEBank,
    ContinuousBottleneckVEGenerator,
)
from ..models.qubit_ensemble_entangled_gpt import (
    Int8PhaseVEBank,
    SU2QuantumKetBridge,
    _init_site_probe_pair,
    _resolve_cond_windows_and_ve,
    _resolve_macro_schedule,
    LiftMode,
    MacroScheduleMode,
    PairingMode,
    ReadoutMode,
    ReadoutNormMode,
    UnitaryMode,
    VEMode,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_114.md §3
# ==============================================================================
DEFAULT_BD_VOCAB_SIZE: int = 50304
DEFAULT_BD_VALID_VOCAB_SIZE: int = 50257
DEFAULT_BD_BOS_TOKEN_ID: int = 50256
DEFAULT_BD_MASK_TOKEN_ID: int = 50257
DEFAULT_BD_BLOCK_SIZE: int = 16
DEFAULT_BD_T_MIN: float = 0.05
DEFAULT_BD_T_MAX: float = 0.95
DEFAULT_BD_AR_LOSS_WEIGHT: float = 1.0
DEFAULT_BD_LOSS_WEIGHT: float = 1.0
DEFAULT_BD_EVAL_MC_SAMPLES: int = 4
DEFAULT_BD_DECODE_STEPS: int = 8
BD_FULL_NOISE_THRESHOLD: float = 1.0 - 1.0e-6
BD_NORM_EPS: float = 1.0e-7
BD_READOUT_DEFAULT_CHUNK: int = 4096
BD_TRAIN_DEFAULT_CHUNK: int = 1024


class BlockDiffusionCorruptionArm(str, Enum):
    """Track B corruption formulation arms over an identical shared quantum backbone."""

    PURE_AR = "pure_ar"
    UNIFORM_RANDOM = "uniform_random"
    ABSORBING_MASK = "absorbing_mask"
    QUANTUM_PHASE_CPTP = "quantum_phase_cptp"


@dataclass(frozen=True)
class BlockDiffusionQuantumConfig:
    """Configuration for `BlockDiffusionQuantumGPT` (`EXPERIMENT_PLAN_114.md`)."""

    vocab_size: int = DEFAULT_BD_VOCAB_SIZE
    valid_vocab_size: int = DEFAULT_BD_VALID_VOCAB_SIZE
    bos_token_id: int = DEFAULT_BD_BOS_TOKEN_ID
    mask_token_id: int = DEFAULT_BD_MASK_TOKEN_ID
    num_phases: int = 64
    num_registers: int = 32
    qubits_per_register: int = 2
    subspace_dim: int = 4
    bond_dim: int = 4
    num_attn_heads: int = 8
    num_layers: int = 8
    macro_schedule: MacroScheduleMode = "1:1"
    lift_mode: LiftMode = "double_phase_stiefel"
    readout_mode: ReadoutMode = "coupled_proto"
    readout_norm_mode: ReadoutNormMode = "unit_l2"
    qkv_proj_mode: QKVProjMode = "unconstrained_split"
    unitary_mode: UnitaryMode = "cayley"
    pairing_mode: PairingMode = "born_butterfly"
    window_size: int = 0
    num_ve_banks: int = 2
    shared_ve_banks: bool = True
    ve_mode: VEMode = "phase_table"
    ve_bottleneck_dim: int = VE_BOTTLENECK_DEFAULT_DIM
    use_unet_skips: bool = True
    use_channel_mlp: bool = True
    mlp_expansion: float = 1.0
    channel_mlp_mode: ChannelMLPMode = "v8_active"
    channel_mlp_placement: ChannelMLPPlacement = "all"
    use_psi0_highway: bool = True
    use_xsa: bool = True
    use_bigram_smear: bool = True
    use_axis2: bool = True
    use_grad_checkpoint: bool = False
    max_seq_len: int = 2048
    eval_vocab_chunk_size: int = BD_READOUT_DEFAULT_CHUNK
    train_chunk_size: int = BD_TRAIN_DEFAULT_CHUNK
    axis2_top_k: int = 4
    axis2_gate_mode: Axis2GateMode = "trig"
    rays_per_register: int = 8
    num_groups: int = 4
    num_prototypes: int = 256
    purity_ceil: float = 0.80
    rope_base: float = 10000.0
    rope_per_register: bool = False
    cond_schur_mode: CondSchurMode = "light"
    cond_window_pattern: CondWindowPattern = "last_global"
    log_gain_min: float = -0.35
    use_online_zipf_ema: bool = True
    step_sync_zipf_update: bool = True
    center_unigram_prior: bool = True
    use_copy_gate: bool = False
    use_ve_proj: bool = False
    initial_fibers: int = 1
    multi_fiber_readout: bool = False
    use_algebraic_p_vac: bool = False
    cond_bond_ortho: bool = False
    block_size: int = DEFAULT_BD_BLOCK_SIZE
    corruption_arm: BlockDiffusionCorruptionArm | str = BlockDiffusionCorruptionArm.PURE_AR
    clean_mask_mode: CleanPrefixMaskMode = "token_causal"
    t_min: float = DEFAULT_BD_T_MIN
    t_max: float = DEFAULT_BD_T_MAX
    ar_loss_weight: float = DEFAULT_BD_AR_LOSS_WEIGHT
    bd_loss_weight: float = DEFAULT_BD_LOSS_WEIGHT
    use_nelbo_weight: bool = True
    loss_on_all_block_tokens: bool = True
    eval_mc_samples: int = DEFAULT_BD_EVAL_MC_SAMPLES
    decode_steps_per_block: int = DEFAULT_BD_DECODE_STEPS
    use_timestep_phase_cond: bool = True

    def __post_init__(self) -> None:
        arm = BlockDiffusionCorruptionArm(self.corruption_arm)
        object.__setattr__(self, "corruption_arm", arm)
        if not (self.valid_vocab_size <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"Expected valid_vocab_size <= mask_token_id < vocab_size, got {self.mask_token_id}")
        if not (0 <= self.bos_token_id < self.valid_vocab_size):
            raise ValueError(f"Expected 0 <= bos_token_id < valid_vocab_size, got {self.bos_token_id}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if not (0.0 < float(self.t_min) <= float(self.t_max) <= 1.0):
            raise ValueError(f"Expected 0 < t_min <= t_max <= 1, got [{self.t_min}, {self.t_max}]")
        if self.complex_dim % self.num_attn_heads != 0:
            raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by num_attn_heads ({self.num_attn_heads})")

    @property
    def complex_dim(self) -> int:
        return int(self.num_registers) * int(self.subspace_dim)

    @property
    def effective_bond_dim(self) -> int:
        return 1 if self.macro_schedule == "pure_conditioning" else int(self.bond_dim)


class BlockDiffusionQuantumGPT(nn.Module):
    """Shared quantum backbone supporting Pure-AR, Uniform-Random, Absorbing `[MASK]`, and Quantum $S^1$+CPTP."""

    def __init__(self, cfg: BlockDiffusionQuantumConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bond_dim = cfg.effective_bond_dim
        self.complex_dim = cfg.complex_dim
        self.bos_token_id = int(cfg.bos_token_id)

        lift_cfg = QubitPhaseLiftConfig(
            vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size, num_phases=cfg.num_phases,
            num_registers=cfg.num_registers, qubits_per_register=cfg.qubits_per_register, subspace_dim=cfg.subspace_dim,
            lift_mode=cfg.lift_mode, bigram_smear_init=0.0, bos_token_id=cfg.bos_token_id,
            initial_fibers=cfg.initial_fibers,
        )
        self.read_in = QubitEnsembleReadIn(lift_cfg)
        self.bigram_smear: BlockIsolatedBigramKetSmear | None = (
            BlockIsolatedBigramKetSmear(self.num_registers, alpha_init=BIGRAM_SMEAR_DEFAULT_ALPHA, bos_token_id=self.bos_token_id)
            if cfg.use_bigram_smear
            else None
        )
        self.time_cond: TimestepPhaseConditioner | None = (
            TimestepPhaseConditioner(self.num_registers, self.subspace_dim) if cfg.use_timestep_phase_cond else None
        )
        self.readout = QubitEnsembleReadout(
            QubitReadoutConfig(
                readout_mode=cfg.readout_mode, num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim,
                rays_per_register=cfg.rays_per_register, num_groups=cfg.num_groups, num_prototypes=cfg.num_prototypes,
                vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size,
                eval_chunk_size=cfg.eval_vocab_chunk_size, train_chunk_size=cfg.train_chunk_size,
                d_bot=lift_cfg.bottleneck_dim, use_online_zipf_ema=cfg.use_online_zipf_ema,
                use_copy_gate=False, bos_token_id=cfg.bos_token_id, readout_norm_mode=cfg.readout_norm_mode,
                unigram_prior_scale=DEFAULT_UNIGRAM_PRIOR_SCALE, log_gain_min=cfg.log_gain_min,
                step_sync_zipf_update=cfg.step_sync_zipf_update, center_unigram_prior=cfg.center_unigram_prior,
            ),
            read_in=self.read_in,
        )

        self.layer_kinds = _resolve_macro_schedule(cfg.num_layers, cfg.macro_schedule)
        cond_indices = [i for i, k in enumerate(self.layer_kinds) if k == "cond"]
        win_map, self.cond_ve_map = _resolve_cond_windows_and_ve(
            cond_indices, cfg.macro_schedule, cfg.window_size, cfg.num_ve_banks,
            shared_ve_banks=cfg.shared_ve_banks, cond_window_pattern=cfg.cond_window_pattern,
        )
        n_ve = (max(self.cond_ve_map.values()) + 1) if (cfg.shared_ve_banks and self.cond_ve_map) else min(max(0, int(cfg.num_ve_banks)), len(cond_indices))
        if cfg.ve_mode == "continuous_bottleneck":
            self.ve_banks = nn.ModuleList([ContinuousBottleneckVEBank(cfg.vocab_size, cfg.ve_bottleneck_dim) for _ in range(n_ve)])
            self.ve_generator: ContinuousBottleneckVEGenerator | None = ContinuousBottleneckVEGenerator(self.num_registers, self.subspace_dim, cfg.ve_bottleneck_dim) if n_ve > 0 else None
        else:
            self.ve_banks = nn.ModuleList([Int8PhaseVEBank(cfg) for _ in range(n_ve)])  # type: ignore[arg-type]
            self.register_module("ve_generator", None)
        self.ve_proj: ComplexRegisterVEProj | None = ComplexRegisterVEProj(self.num_registers, self.subspace_dim) if (cfg.use_ve_proj and len(self.ve_banks) > 0) else None

        blocks_list: list[nn.Module] = []
        coh_counter = 0
        for idx, kind in enumerate(self.layer_kinds):
            if kind == "coh":
                blocks_list.append(BlockDiffusionCoherentBlock(CoherentBlockParams(
                    num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim, bond_dim=self.bond_dim,
                    num_layers=cfg.num_layers, layer_idx=idx, coh_idx=coh_counter,
                    unitary_mode=cfg.unitary_mode, pairing_mode=cfg.pairing_mode, qkv_proj_mode=cfg.qkv_proj_mode,
                    axis2_top_k=cfg.axis2_top_k, axis2_gate_mode=cfg.axis2_gate_mode, use_axis2=cfg.use_axis2,
                    rope_base=cfg.rope_base, bos_token_id=cfg.bos_token_id,
                )))
                coh_counter += 1
            else:
                blocks_list.append(BlockDiffusionConditioningBlock(ConditioningBlockConfig(
                    num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim, bond_dim=self.bond_dim,
                    num_attn_heads=cfg.num_attn_heads, window_size=win_map[idx], has_ve=(idx in self.cond_ve_map),
                    has_v0=True, purity_ceil=cfg.purity_ceil, eps=BD_NORM_EPS, rope_base=cfg.rope_base,
                    qkv_proj_mode=cfg.qkv_proj_mode, shared_ve_banks=cfg.shared_ve_banks, use_xsa=cfg.use_xsa,
                    cond_inject_eta_max=COND_INJECT_MAX_ETA, cond_schur_mode=cfg.cond_schur_mode,
                    rope_per_register=cfg.rope_per_register, use_algebraic_p_vac=cfg.use_algebraic_p_vac,
                    cond_bond_ortho=cfg.cond_bond_ortho, inject_purity_ceil=0.0,
                ), layer_idx=idx))
        self.blocks = nn.ModuleList(blocks_list)

        self.channel_mlp_map: dict[int, int] = {}
        mlp_list: list[nn.Module] = []
        if cfg.use_channel_mlp:
            hidden_dim = max(1, int(round(float(self.complex_dim) * float(cfg.mlp_expansion))))
            for idx, kind in enumerate(self.layer_kinds):
                if cfg.channel_mlp_placement == "conditioning_only" and kind != "cond":
                    continue
                self.channel_mlp_map[idx] = len(mlp_list)
                mlp_list.append(RationalGatedChannelMLP(self.complex_dim, hidden_dim=hidden_dim, eps=BD_NORM_EPS, mode=cfg.channel_mlp_mode))
        self.channel_mlps = nn.ModuleList(mlp_list)

        self.psi0_highway: Psi0HighwayGate | None = Psi0HighwayGate(cfg.num_layers, self.num_registers, max_theta=PSI0_HW_MAX_THETA) if cfg.use_psi0_highway else None
        half_l = cfg.num_layers // 2
        self.unet_pair_map: dict[int, int] = {}
        bridges: list[SU2QuantumKetBridge] = []
        if cfg.use_unet_skips and cfg.num_layers >= 2:
            for idx in range(half_l, cfg.num_layers):
                if self.layer_kinds[idx] == "cond" and (cfg.num_layers - 1 - idx) < half_l:
                    self.unet_pair_map[idx] = len(bridges)
                    bridges.append(SU2QuantumKetBridge(self.complex_dim, cfg.num_attn_heads, cfg.num_layers, num_registers=self.num_registers, subspace_dim=self.subspace_dim))
        self.unet_bridges = nn.ModuleList(bridges)

        if self.bond_dim > 1 and cfg.multi_fiber_readout:
            self.readout_fiber_weights: nn.Parameter | None = nn.Parameter(torch.ones(self.num_registers, self.bond_dim * self.bond_dim, dtype=torch.float32))
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)
        elif self.bond_dim > 1:
            self.readout_env_probe_re, self.readout_env_probe_im = _init_site_probe_pair(self.num_registers, self.bond_dim * self.bond_dim)
            self.register_parameter("readout_fiber_weights", None)
        else:
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)
            self.register_parameter("readout_fiber_weights", None)
        self._base_window_map: dict[int, int] = dict(win_map)
        self._compiled_trunk_fn: dict[Any, Any] | None = None
        self._compile_summary: dict[str, Any] | None = None

    def _can_use_compiled_blocks(self, blk_ctx: BlockForwardContext | None = None) -> bool:
        return (
            self._compiled_trunk_fn is not None
            and not torch.compiler.is_compiling()
            and torch._C._len_torch_dispatch_stack() == 0
            and (blk_ctx is None or (blk_ctx.kv_cache is None and not blk_ctx.capture_audit))
        )

    def set_conditioning_windows_(self, window_size: int | None = None) -> None:
        """Update conditioning active window sizes without mutating frozen config (`<= 8` args)."""
        for idx, blk in enumerate(self.blocks):
            if isinstance(blk, BlockDiffusionConditioningBlock):
                blk.active_window_size = int(self._base_window_map[idx] if window_size is None else window_size)

    def enable_compiled_blocks(self, *, dynamic: bool = False, mode: str | None = None) -> dict[str, Any]:
        """Compile pure-tensor Track B submodules post-Step-0 without mutating `state_dict` keys."""
        if self._compiled_trunk_fn is not None:
            return {**dict(self._compile_summary or {}), "already_compiled": True}
        kw: dict[str, Any] = {"dynamic": bool(dynamic)}
        if mode is not None:
            kw["mode"] = mode
        cmap: dict[Any, Any] = {
            "extract_final": torch.compile(self._extract_final_readout_states, **kw),
            "readout_features": torch.compile(self.readout.extract_readout_features, **kw),
        }
        if self.bigram_smear is not None:
            cmap["bigram_smear"] = torch.compile(self.bigram_smear.forward, **kw)
        if self.ve_generator is not None:
            cmap["ve_generator"] = torch.compile(self.ve_generator.forward, **kw)
        if self.ve_proj is not None:
            cmap["ve_proj"] = torch.compile(self.ve_proj.forward, **kw)
        if self.time_cond is not None:
            cmap["time_cond_fwd"] = torch.compile(self.time_cond.forward, **kw)
        if self.psi0_highway is not None:
            cmap["psi0_highway_tensor"] = torch.compile(
                functools.partial(apply_psi0_highway_from_theta, self.psi0_highway), **kw
            )
        n_cond, n_mlp, n_br = 0, 0, 0
        for blk in self.blocks:
            if isinstance(blk, BlockDiffusionConditioningBlock):
                blk.enable_compiled_subregions(dynamic=dynamic, mode=mode)
                n_cond += 1
        for mlp in self.channel_mlps:
            cmap[id(mlp)] = torch.compile(mlp.forward, **kw)
            n_mlp += 1
        for br in self.unet_bridges:
            cmap[id(br)] = torch.compile(br.forward, **kw)
            n_br += 1
        self._compiled_trunk_fn = cmap
        self._compile_summary = {
            "compiled_groups": [k for k in cmap if isinstance(k, str)] + ["cond_pre_post"],
            "compiled_cond_count": n_cond,
            "compiled_mlp_count": n_mlp,
            "compiled_bridge_count": n_br,
            "skipped_eager": [
                "read_in (Int8EquatorialPhaseTable STE + lift kept exact eager <0.5% runtime)",
                "BlockDiffusionCoherentBlock (TEBD dispatch-stack checks + Axis2 custom autograd)",
                "flash_block_diffusion_pboson_attn_triton (SRAM-tiled Triton O(T) HBM)",
                "readout_chunked_ce (_ParsevalProto / _WeightedParsevalProto custom autograd)",
            ],
            "dynamic": bool(dynamic),
            "mode": mode,
            "already_compiled": False,
        }
        return dict(self._compile_summary)

    def _extract_v0_pair(self, psi0_re: Tensor, psi0_im: Tensor) -> tuple[Tensor, Tensor]:
        bsz, seq_t = psi0_re.shape[:2]
        if psi0_re.ndim == 5:
            v0_r, v0_i = _split_complex_l2_normalize(psi0_re.mean(dim=-1), psi0_im.mean(dim=-1), eps=BD_NORM_EPS)
            return v0_r.reshape(bsz, seq_t, self.complex_dim), v0_i.reshape(bsz, seq_t, self.complex_dim)
        return psi0_re.reshape(bsz, seq_t, self.complex_dim), psi0_im.reshape(bsz, seq_t, self.complex_dim)

    def _eval_ve_banks(self, idx: Tensor, cmap: dict[Any, Any] | None = None) -> list[tuple[Tensor, Tensor]]:
        ve_gen = cmap["ve_generator"] if (cmap is not None and "ve_generator" in cmap) else self.ve_generator
        ve_prj = cmap["ve_proj"] if (cmap is not None and "ve_proj" in cmap) else self.ve_proj
        if ve_gen is not None:
            return [ve_prj(*ve_gen(bank(idx))) if ve_prj is not None else ve_gen(bank(idx)) for bank in self.ve_banks]
        return [ve_prj(*bank(idx)) if ve_prj is not None else bank(idx) for bank in self.ve_banks]

    def _sample_block_noise_levels(
        self, bsz: int, seq_l: int, device: torch.device, fixed_noise_t: dict[str, Any] | None = None
    ) -> Tensor:
        if fixed_noise_t is not None and "t_tok" in fixed_noise_t:
            return fixed_noise_t["t_tok"].to(device=device, dtype=torch.float32)
        b_blk = int(self.cfg.block_size)
        n_blk = max(1, (seq_l + b_blk - 1) // b_blk)
        if fixed_noise_t is not None and "t_blk" in fixed_noise_t:
            t_blk = fixed_noise_t["t_blk"].to(device=device, dtype=torch.float32)
        else:
            t_blk = torch.empty((bsz, n_blk), device=device, dtype=torch.float32).uniform_(float(self.cfg.t_min), float(self.cfg.t_max))
        return t_blk.repeat_interleave(b_blk, dim=1)[:, :seq_l].contiguous()

    def _apply_arm3_phase_and_cptp(
        self, x_clean: Tensor | None, t_tok: Tensor, fixed_noise_t: dict[str, Any] | None = None
    ) -> tuple[MPSRegisterState, Tensor, Tensor, tuple[Tensor, Tensor], list[tuple[Tensor, Tensor]]]:
        """Build Arm 3 corrupted MPS, `(psi0_re, psi0_im)`, `v0_pair`, and `ve_outputs` (0 `x_0` dep at `t=1`)."""
        bsz, seq_l = t_tok.shape
        dev = t_tok.device
        n_ph = int(self.cfg.num_phases)
        fn = fixed_noise_t or {}
        gen: torch.Generator | None = None
        if "noise_seed" in fn:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(fn["noise_seed"]))

        use_clean_phi = t_tok < BD_FULL_NOISE_THRESHOLD
        if "phi_override" in fn:
            phi_noisy = fn["phi_override"].to(device=dev, dtype=torch.float32)
        else:
            dphi = fn["dphi_in"].to(dev) if "dphi_in" in fn else (
                (torch.rand((bsz, seq_l, n_ph), device=dev, dtype=torch.float32, generator=gen) * 2.0 - 1.0) * (math.pi * t_tok.unsqueeze(-1))
            )
            if x_clean is not None and bool(use_clean_phi.any().item()):
                phi_wrapped = torch.remainder(self.read_in.phase_table(x_clean) + dphi + math.pi, TWO_PI) - math.pi
                phi_noisy = torch.where(use_clean_phi.unsqueeze(-1), phi_wrapped, dphi)
            else:
                phi_noisy = dphi

        dummy_idx = x_clean if x_clean is not None else torch.zeros((bsz, seq_l), device=dev, dtype=torch.long)
        psi_ph_re, psi_ph_im, z_ph_re, z_ph_im = self.read_in.lift_strategy(phi_noisy, dummy_idx)
        if self.read_in.multi_fiber_lift is not None:
            psi_ph_re, psi_ph_im = self.read_in.multi_fiber_lift(psi_ph_re, psi_ph_im, z_ph_re, z_ph_im)
            psi_ket_re, psi_ket_im = psi_ph_re[..., 0], psi_ph_im[..., 0]
        else:
            psi_ket_re, psi_ket_im = psi_ph_re, psi_ph_im

        m_num, d_sub, chi = self.num_registers, self.subspace_dim, self.bond_dim
        r_eff = min(d_sub, chi) if chi > 1 else 1
        w_c = torch.sqrt(torch.maximum(1.0 - t_tok, t_tok.new_zeros(()))).unsqueeze(-1).unsqueeze(-1)
        w_n = torch.sqrt(torch.maximum(t_tok, t_tok.new_zeros(()))).unsqueeze(-1).unsqueeze(-1)
        rv_r = fn["rand_v0_re"].to(dev) if "rand_v0_re" in fn else torch.randn((bsz, seq_l, m_num, d_sub), device=dev, dtype=torch.float32, generator=gen)
        rv_i = fn["rand_v0_im"].to(dev) if "rand_v0_im" in fn else torch.randn((bsz, seq_l, m_num, d_sub), device=dev, dtype=torch.float32, generator=gen)
        rv_r, rv_i = _split_complex_l2_normalize(rv_r, rv_i, eps=BD_NORM_EPS)

        target_dt = _resolve_compute_dtype(psi_ket_re)
        if r_eff > 1:
            anc_r = fn["rand_anc_re"].to(dev) if "rand_anc_re" in fn else torch.randn((bsz, seq_l, m_num, d_sub, r_eff - 1), device=dev, dtype=torch.float32, generator=gen)
            anc_i = fn["rand_anc_im"].to(dev) if "rand_anc_im" in fn else torch.randn((bsz, seq_l, m_num, d_sub, r_eff - 1), device=dev, dtype=torch.float32, generator=gen)
            cols_r = torch.cat([psi_ket_re.unsqueeze(-1).float(), anc_r.float()], dim=-1).reshape(-1, d_sub, r_eff)
            cols_i = torch.cat([psi_ket_im.unsqueeze(-1).float(), anc_i.float()], dim=-1).reshape(-1, d_sub, r_eff)
            orth_r, orth_i = _mgs2_columns_fp32(cols_r, cols_i)
            mps_noisy = build_latin_square_cptp_mps(
                orth_r.view(bsz, seq_l, m_num, d_sub, r_eff),
                orth_i.view(bsz, seq_l, m_num, d_sub, r_eff),
                t_tok,
                bond_dim=chi,
                out_dtype=target_dt,
            )
        else:
            dep_r, dep_i = _split_complex_l2_normalize(w_c * psi_ket_re.float() + w_n * rv_r.float(), w_c * psi_ket_im.float() + w_n * rv_i.float(), eps=BD_NORM_EPS)
            mps_noisy = from_product_registers(dep_r.to(target_dt), dep_i.to(target_dt), bond_dim=1)
            psi_ket_re, psi_ket_im = dep_r.to(target_dt), dep_i.to(target_dt)

        v0_r, v0_i = _split_complex_l2_normalize(w_c * psi_ket_re.float() + w_n * rv_r.float(), w_c * psi_ket_im.float() + w_n * rv_i.float(), eps=BD_NORM_EPS)
        v0_pair = (v0_r.to(target_dt).reshape(bsz, seq_l, self.complex_dim), v0_i.to(target_dt).reshape(bsz, seq_l, self.complex_dim))

        ve_outputs: list[tuple[Tensor, Tensor]] = []
        dphi_ve_list, rve_re_list, rve_im_list = fn.get("dphi_ve"), fn.get("rand_ve_re"), fn.get("rand_ve_im")
        for b_idx, bank in enumerate(self.ve_banks):
            ve_rr = rve_re_list[b_idx].to(dev) if rve_re_list is not None else torch.randn((bsz, seq_l, m_num, d_sub), device=dev, dtype=torch.float32, generator=gen)
            ve_ri = rve_im_list[b_idx].to(dev) if rve_im_list is not None else torch.randn((bsz, seq_l, m_num, d_sub), device=dev, dtype=torch.float32, generator=gen)
            ve_rr, ve_ri = _split_complex_l2_normalize(ve_rr, ve_ri, eps=BD_NORM_EPS)
            if isinstance(bank, Int8PhaseVEBank):
                dphi_ve = dphi_ve_list[b_idx].to(dev) if dphi_ve_list is not None else ((torch.rand((bsz, seq_l, n_ph), device=dev, dtype=torch.float32, generator=gen) * 2.0 - 1.0) * (math.pi * t_tok.unsqueeze(-1)))
                phi_ve_n = torch.where(use_clean_phi.unsqueeze(-1), torch.remainder(bank.phase_table(x_clean) + dphi_ve + math.pi, TWO_PI) - math.pi, dphi_ve) if (x_clean is not None and bool(use_clean_phi.any().item())) else dphi_ve
                if bank.ve_lift is not None:
                    zv_r, zv_i = compute_double_phase_bot_amplitudes(phi_ve_n)
                    lv_r, lv_i = bank.ve_lift(zv_r, zv_i)
                    vp_r, vp_i = _split_complex_l2_normalize(lv_r.view(bsz, seq_l, m_num, d_sub), lv_i.view(bsz, seq_l, m_num, d_sub), eps=BD_NORM_EPS)
                else:
                    ang = torch.matmul(phi_ve_n.view(bsz, seq_l, m_num, bank.k_qubits), bank.binary_bits.t())  # type: ignore[operator]
                    vp_r, vp_i = (torch.cos(ang) * bank.norm_scale).to(torch.bfloat16), (torch.sin(ang) * bank.norm_scale).to(torch.bfloat16)
            else:
                assert self.ve_generator is not None
                if x_clean is not None and bool(use_clean_phi.any().item()):
                    vp_rf, vp_if = self.ve_generator(bank(x_clean))
                    vp_r, vp_i = vp_rf.view(bsz, seq_l, m_num, d_sub), vp_if.view(bsz, seq_l, m_num, d_sub)
                else:
                    vp_r, vp_i = ve_rr, ve_ri
            mv_r, mv_i = _split_complex_l2_normalize(w_c * vp_r.float() + w_n * ve_rr.float(), w_c * vp_i.float() + w_n * ve_ri.float(), eps=BD_NORM_EPS)
            mv_pair = (mv_r.to(target_dt).reshape(bsz, seq_l, self.complex_dim), mv_i.to(target_dt).reshape(bsz, seq_l, self.complex_dim))
            ve_outputs.append(self.ve_proj(*mv_pair) if self.ve_proj is not None else mv_pair)

        return mps_noisy, psi_ph_re.to(target_dt), psi_ph_im.to(target_dt), v0_pair, ve_outputs

    def _run_layer(
        self,
        layer_idx: int,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        layer_inputs: tuple[BlockForwardContext, tuple[Tensor, Tensor], tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor]],
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], dict[str, Any] | None, Tensor | None]:
        blk_ctx, v0_pair, ve_pair, enc_pair, psi0_pair = layer_inputs
        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks(blk_ctx) else None
        blk = self.blocks[layer_idx]
        p_noclick: Tensor | None = None
        if self.layer_kinds[layer_idx] == "coh":
            out_re, out_im, x_pair, audit_info = blk(sites_re, sites_im, blk_ctx)  # type: ignore[misc]
        else:
            unet_mix: tuple[Tensor, Tensor] | None = None
            if enc_pair is not None and layer_idx in self.unet_pair_map:
                dec_re, dec_im = extract_mps_site_summary(sites_re, sites_im, blk.site_probe_re, blk.site_probe_im, eps=BD_NORM_EPS)  # type: ignore[arg-type]
                br_mod = self.unet_bridges[self.unet_pair_map[layer_idx]]
                br_fn = cmap.get(id(br_mod), br_mod) if cmap is not None else br_mod
                unet_mix = br_fn(dec_re, dec_im, enc_pair[0], enc_pair[1])
            out_re, out_im, x_pair, p_noclick = blk.forward_with_vac(sites_re, sites_im, blk_ctx, v0_pair, ve_pair, unet_mix)  # type: ignore[attr-defined]
            audit_info = None

        if layer_idx in self.channel_mlp_map:
            mlp_mod = self.channel_mlps[self.channel_mlp_map[layer_idx]]
            mlp_fn = cmap.get(id(mlp_mod), mlp_mod) if cmap is not None else mlp_mod
            out_re, out_im = mlp_fn(out_re, out_im, getattr(blk, "site_probe_re", None), getattr(blk, "site_probe_im", None))
        if self.psi0_highway is not None:
            if cmap is not None and "psi0_highway_tensor" in cmap:
                out_re, out_im = cmap["psi0_highway_tensor"](self.psi0_highway.effective_theta(layer_idx), out_re, out_im, psi0_pair)
            else:
                out_re, out_im = self.psi0_highway(layer_idx, out_re, out_im, psi0_pair[0], psi0_pair[1])
        if audit_info is not None:
            audit_info["tebd"]["sites_re"] = [s.detach() for s in out_re]
            audit_info["tebd"]["sites_im"] = [s.detach() for s in out_im]
        return out_re, out_im, x_pair, audit_info, p_noclick

    def _run_mps_stack(
        self,
        mps_init: MPSRegisterState,
        psi0_pair: tuple[Tensor, Tensor],
        v0_pair: tuple[Tensor, Tensor],
        ve_outputs: list[tuple[Tensor, Tensor]],
        blk_ctx: BlockForwardContext,
    ) -> tuple[Tensor, list[dict[str, Any]], list[dict[str, Any]]]:
        sites_re, sites_im = mps_init.sites_re, mps_init.sites_im
        enc_kets: dict[int, tuple[Tensor, Tensor]] = {}
        half_l = self.cfg.num_layers // 2
        tebd_records, axis2_records = [], []
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled() and not blk_ctx.capture_audit and blk_ctx.kv_cache is None)
        p_vac: Tensor | None = None

        for layer_idx in range(self.cfg.num_layers):
            ve_pair = ve_outputs[self.cond_ve_map[layer_idx]] if layer_idx in self.cond_ve_map else None
            enc_pair = enc_kets.get(self.cfg.num_layers - 1 - layer_idx) if layer_idx in self.unet_pair_map else None
            layer_inputs = (blk_ctx, v0_pair, ve_pair, enc_pair, psi0_pair)
            if use_ckpt:
                def _ckpt_fn(sr_t: tuple[Tensor, ...], si_t: tuple[Tensor, ...], li: int = layer_idx, inp: tuple[Any, ...] = layer_inputs):
                    nr, ni, x_p, _, p_nc = self._run_layer(li, list(sr_t), list(si_t), inp)
                    return tuple(nr), tuple(ni), x_p[0], x_p[1], (p_nc if p_nc is not None else x_p[0].new_empty(0))

                nr_t, ni_t, xr, xi, p_nc_t = checkpoint(_ckpt_fn, tuple(sites_re), tuple(sites_im), use_reentrant=False)
                sites_re, sites_im, x_pair, audit_info = list(nr_t), list(ni_t), (xr, xi), None
                p_noclick = p_nc_t if p_nc_t.numel() > 0 else None
            else:
                sites_re, sites_im, x_pair, audit_info, p_noclick = self._run_layer(layer_idx, sites_re, sites_im, layer_inputs)
            if p_noclick is not None:
                p_vac = accumulate_algebraic_p_vac(p_vac, p_noclick, self.num_registers)
            if layer_idx < half_l:
                enc_kets[layer_idx] = x_pair
            if blk_ctx.capture_audit and audit_info is not None:
                tebd_records.append(audit_info["tebd"])
                axis2_records.append(audit_info["axis2"])
            elif blk_ctx.capture_audit and self.cfg.macro_schedule == "pure_conditioning":
                tebd_records.append({"sites_re": [s.detach() for s in sites_re], "sites_im": [s.detach() for s in sites_im], "bond_re": [], "bond_im": [], "subspace_dim": self.subspace_dim})

        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks(blk_ctx) else None
        ext_fn = cmap["extract_final"] if (cmap is not None and "extract_final" in cmap) else self._extract_final_readout_states
        psi_re, psi_im = ext_fn(sites_re, sites_im)
        ro_fn = cmap["readout_features"] if (cmap is not None and "readout_features" in cmap) else self.readout.extract_readout_features
        h_read = ro_fn(psi_re, psi_im, fiber_weights=self.readout_fiber_weights, p_vac=p_vac)
        return h_read, tebd_records, axis2_records

    def _extract_final_readout_states(self, sites_re: list[Tensor], sites_im: list[Tensor]) -> tuple[Tensor, Tensor]:
        bsz, seq_t = sites_re[0].shape[:2]
        if self.bond_dim == 1:
            return _split_complex_l2_normalize(
                torch.stack([s[:, :, 0, :, 0] for s in sites_re], dim=2),
                torch.stack([s[:, :, 0, :, 0] for s in sites_im], dim=2),
                eps=BD_NORM_EPS,
            )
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
            eps=BD_NORM_EPS,
        )

    def _corrupt_and_build_2l_inputs(
        self,
        x_0: Tensor,
        doc_ids: Tensor | None,
        fixed_z_t: Tensor | None,
        fixed_noise_t: dict[str, Any] | None,
    ) -> tuple[MPSRegisterState, tuple[Tensor, Tensor], tuple[Tensor, Tensor], list[tuple[Tensor, Tensor]], Tensor, Tensor, Tensor | None]:
        bsz, seq_l = x_0.shape
        doc_clean = compute_doc_ids_from_tokens(x_0, self.bos_token_id) if doc_ids is None else doc_ids
        doc_2l = torch.cat([doc_clean, doc_clean], dim=1)
        t_tok = self._sample_block_noise_levels(bsz, seq_l, x_0.device, fixed_noise_t=fixed_noise_t)
        mask_2l = BlockDiffMaskConfig(mode="joint_2l", block_size=self.cfg.block_size, clean_mask_mode=self.cfg.clean_mask_mode, window_size=self.cfg.window_size, base_seq_len=seq_l)

        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks() else None
        read_in_fn = cmap["read_in"] if (cmap is not None and "read_in" in cmap) else self.read_in
        c_raw_re, c_raw_im, _, _ = read_in_fn(x_0)
        c_ve = self._eval_ve_banks(x_0, cmap=cmap)
        z_t_ids: Tensor | None = None

        if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP:
            mps_noisy, n_raw_re, n_raw_im, n_v0, n_ve = self._apply_arm3_phase_and_cptp(x_0, t_tok, fixed_noise_t=fixed_noise_t)
        else:
            if fixed_z_t is not None:
                z_t_ids = fixed_z_t.to(device=x_0.device, dtype=torch.long)
            elif self.cfg.corruption_arm == BlockDiffusionCorruptionArm.ABSORBING_MASK:
                z_t_ids = torch.where(torch.rand((bsz, seq_l), device=x_0.device) < t_tok, x_0.new_full((), self.cfg.mask_token_id), x_0)
            else:
                u_rand = torch.randint(0, self.cfg.valid_vocab_size, (bsz, seq_l), device=x_0.device, dtype=torch.long)
                z_t_ids = torch.where(torch.rand((bsz, seq_l), device=x_0.device) < t_tok, u_rand, x_0)
            n_raw_re, n_raw_im, _, _ = read_in_fn(z_t_ids)
            n_ve = self._eval_ve_banks(z_t_ids, cmap=cmap)

        if self.bigram_smear is not None:
            smear_fn = cmap["bigram_smear"] if (cmap is not None and "bigram_smear" in cmap) else self.bigram_smear
            psi_2l_re, psi_2l_im = smear_fn(torch.cat([c_raw_re, n_raw_re], dim=1), torch.cat([c_raw_im, n_raw_im], dim=1), doc_ids=doc_2l, mask_cfg=mask_2l)
            c_psi_re, n_psi_re = psi_2l_re[:, :seq_l], psi_2l_re[:, seq_l:]
            c_psi_im, n_psi_im = psi_2l_im[:, :seq_l], psi_2l_im[:, seq_l:]
        else:
            c_psi_re, c_psi_im, n_psi_re, n_psi_im = c_raw_re, c_raw_im, n_raw_re, n_raw_im

        if self.cfg.corruption_arm != BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP:
            n_v0 = self._extract_v0_pair(n_psi_re, n_psi_im)
            mps_noisy = from_multi_fiber_registers(n_psi_re, n_psi_im, bond_dim=self.bond_dim)

        c_v0 = self._extract_v0_pair(c_psi_re, c_psi_im)
        mps_clean = from_multi_fiber_registers(c_psi_re, c_psi_im, bond_dim=self.bond_dim)
        sites_2l_re = [torch.cat([sr_c, sr_n], dim=1) for sr_c, sr_n in zip(mps_clean.sites_re, mps_noisy.sites_re)]
        sites_2l_im = [torch.cat([si_c, si_n], dim=1) for si_c, si_n in zip(mps_clean.sites_im, mps_noisy.sites_im)]
        psi0_2l_re, psi0_2l_im = torch.cat([c_psi_re, n_psi_re], dim=1), torch.cat([c_psi_im, n_psi_im], dim=1)

        if self.time_cond is not None:
            t_2l = torch.cat([torch.zeros_like(t_tok), t_tok], dim=1)
            tc_fn = cmap["time_cond_fwd"] if (cmap is not None and "time_cond_fwd" in cmap) else self.time_cond
            psi0_2l_re, psi0_2l_im = tc_fn(psi0_2l_re, psi0_2l_im, t_2l)
            sites_2l_re, sites_2l_im = self.time_cond.rotate_mps_sites(sites_2l_re, sites_2l_im, t_tok, start_col=seq_l)

        v0_2l = (torch.cat([c_v0[0], n_v0[0]], dim=1), torch.cat([c_v0[1], n_v0[1]], dim=1))
        ve_2l = [(torch.cat([cv[0], nv[0]], dim=1), torch.cat([cv[1], nv[1]], dim=1)) for cv, nv in zip(c_ve, n_ve)]
        return MPSRegisterState(sites_re=sites_2l_re, sites_im=sites_2l_im), (psi0_2l_re, psi0_2l_im), v0_2l, ve_2l, doc_2l, t_tok, z_t_ids

    def extract_joint_readout_features(
        self,
        x_0: Tensor,
        doc_ids: Tensor | None = None,
        fixed_z_t: Tensor | None = None,
        fixed_noise_t: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run `[x_0 || z_t]` trunk returning `(h_read_2l, meta)` with zero full-vocab logits (`<= 8` args)."""
        seq_l = x_0.size(1)
        mps_2l, psi0_2l, v0_2l, ve_2l, doc_2l, t_tok, z_t_ids = self._corrupt_and_build_2l_inputs(x_0, doc_ids, fixed_z_t, fixed_noise_t)
        mask_2l = BlockDiffMaskConfig(mode="joint_2l", block_size=self.cfg.block_size, clean_mask_mode=self.cfg.clean_mask_mode, window_size=self.cfg.window_size, base_seq_len=seq_l)
        h_2l, _, _ = self._run_mps_stack(mps_2l, psi0_2l, v0_2l, ve_2l, BlockForwardContext(mask_cfg=mask_2l, doc_ids=doc_2l))
        return h_2l, {"t_tok": t_tok, "z_t_ids": z_t_ids, "doc_ids_2l": doc_2l}

    def _compute_bd_loss(self, h_bd: Tensor, x_0: Tensor, t_tok: Tensor, z_t_ids: Tensor | None) -> Tensor:
        valid_x = (x_0 >= 0) & (x_0 < self.cfg.valid_vocab_size)
        if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.ABSORBING_MASK and z_t_ids is not None:
            is_masked = z_t_ids == self.cfg.mask_token_id
            active = valid_x if (self.cfg.loss_on_all_block_tokens and not self.cfg.use_nelbo_weight) else (valid_x & is_masked)
            if self.cfg.use_nelbo_weight:
                weights = torch.where(active, 1.0 / torch.maximum(t_tok, t_tok.new_tensor(1.0e-4)), t_tok.new_zeros(()))
                weight_denom = float(max(1, int(valid_x.sum().item())))
            else:
                weights = active.float()
                weight_denom = float(max(1, int(active.sum().item())))
            targets_bd = torch.where(active, x_0, x_0.new_full((), -100))
        else:
            weights = torch.where(valid_x, 1.0 / torch.maximum(t_tok, t_tok.new_tensor(1.0e-4)), t_tok.new_zeros(())) if self.cfg.use_nelbo_weight else valid_x.float()
            weight_denom = float(max(1, int(valid_x.sum().item())))
            targets_bd = torch.where(valid_x, x_0, x_0.new_full((), -100))

        strat = self.readout.strategy
        if isinstance(strat, _ParsevalProtoReadoutStrategy):
            w_cent = strat._build_effective_vocab_centered(self.read_in.phase_table, read_in=self.read_in, rays=(self.readout.rays_re, self.readout.rays_im)).to(h_bd.dtype)
            beta_t = strat._effective_beta_tensor()
            scalars = (float(beta_t.detach().item()), strat.gamma, int(self.cfg.train_chunk_size), strat.logit_softcap, weight_denom)
            return _WeightedParsevalProtoChunkedCEFn.apply(
                h_bd.reshape(-1, strat.d_read), w_cent, targets_bd.reshape(-1).long(),
                self.readout._current_log_prior()[: strat.v_act], weights.reshape(-1), scalars, beta_t,
            )
        loss_bd, _ = self.readout.forward_loss_from_features(h_bd, targets_bd, phase_table=self.read_in.phase_table, read_in=self.read_in)
        return loss_bd

    def forward_ar(self, x_0: Tensor, y_ar: Tensor | None = None, doc_ids: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Run clean causal `L`-token AR forward returning `(loss, aux)` or `(h_ar, aux)` (`<= 8` args)."""
        doc_clean = compute_doc_ids_from_tokens(x_0, self.bos_token_id) if doc_ids is None else doc_ids
        ar_cfg = BlockDiffMaskConfig(mode="pure_ar", block_size=self.cfg.block_size, window_size=self.cfg.window_size)
        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks() else None
        read_in_fn = cmap["read_in"] if (cmap is not None and "read_in" in cmap) else self.read_in
        smear_fn = cmap["bigram_smear"] if (cmap is not None and "bigram_smear" in cmap) else self.bigram_smear
        raw_re, raw_im, _, _ = read_in_fn(x_0)
        psi0_re, psi0_im = smear_fn(raw_re, raw_im, doc_ids=doc_clean, mask_cfg=ar_cfg, idx=x_0) if smear_fn is not None else (raw_re, raw_im)
        mps_c = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        h_ar, _, _ = self._run_mps_stack(mps_c, (psi0_re, psi0_im), self._extract_v0_pair(psi0_re, psi0_im), self._eval_ve_banks(x_0, cmap=cmap), BlockForwardContext(mask_cfg=ar_cfg, doc_ids=doc_clean))
        if y_ar is None:
            return h_ar, {"readout_norm": h_ar.detach().float().norm(dim=-1).mean()}
        loss_ar, extra = self.readout.forward_loss_from_features(h_ar, y_ar, phase_table=self.read_in.phase_table, read_in=self.read_in)
        return loss_ar, {"loss_ar": loss_ar.detach(), "loss_bd": loss_ar.new_zeros(()), "total_loss": loss_ar.detach(), **extra}

    def forward_1l_annealed(
        self,
        x_0: Tensor,
        y_ar: Tensor | None = None,
        *,
        doc_ids: Tensor | None = None,
        t_range: tuple[float, float] = (0.35, 0.85),
        future_alpha: float = 1.0,
        fixed_noise_t: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run `1xL` Uniform-Random denoising -> annealed `future_alpha` (`1.0 -> 0.0`) -> Causal AR (`<= 8` args)."""
        fa = max(0.0, min(1.0, float(future_alpha)))
        if fa <= 0.0:
            return self.forward_ar(x_0, y_ar=y_ar, doc_ids=doc_ids)
        bsz, seq_l = x_0.shape
        doc_clean = compute_doc_ids_from_tokens(x_0, self.bos_token_id) if doc_ids is None else doc_ids
        if fixed_noise_t is not None and "t_tok" in fixed_noise_t:
            t_tok = fixed_noise_t["t_tok"].to(device=x_0.device, dtype=torch.float32)
        else:
            b_blk = int(self.cfg.block_size)
            n_blk = max(1, (seq_l + b_blk - 1) // b_blk)
            t_blk = torch.empty((bsz, n_blk), device=x_0.device, dtype=torch.float32).uniform_(float(t_range[0]), float(t_range[1]))
            t_tok = (fa * t_blk).repeat_interleave(b_blk, dim=1)[:, :seq_l].contiguous()
        if fixed_noise_t is not None and "z_t_ids" in fixed_noise_t:
            z_t = fixed_noise_t["z_t_ids"].to(device=x_0.device, dtype=torch.long)
        else:
            u_rand = torch.randint(0, self.cfg.valid_vocab_size, (bsz, seq_l), device=x_0.device, dtype=torch.long)
            z_t = torch.where(torch.rand((bsz, seq_l), device=x_0.device) < t_tok, u_rand, x_0)

        cmap = self._compiled_trunk_fn if self._can_use_compiled_blocks() else None
        read_in_fn = cmap["read_in"] if (cmap is not None and "read_in" in cmap) else self.read_in
        smear_fn = cmap["bigram_smear"] if (cmap is not None and "bigram_smear" in cmap) else self.bigram_smear
        ar_cfg = BlockDiffMaskConfig(mode="pure_ar", block_size=self.cfg.block_size, window_size=self.cfg.window_size)
        raw_re, raw_im, _, _ = read_in_fn(z_t)
        psi0_re, psi0_im = smear_fn(raw_re, raw_im, doc_ids=doc_clean, mask_cfg=ar_cfg, idx=z_t) if smear_fn is not None else (raw_re, raw_im)
        mps_n = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        sites_re, sites_im = mps_n.sites_re, mps_n.sites_im
        if self.time_cond is not None:
            tc_fn = cmap["time_cond_fwd"] if (cmap is not None and "time_cond_fwd" in cmap) else self.time_cond
            psi0_re, psi0_im = tc_fn(psi0_re, psi0_im, t_tok)
            sites_re, sites_im = self.time_cond.rotate_mps_sites(sites_re, sites_im, t_tok, start_col=0)
            mps_n = MPSRegisterState(sites_re=sites_re, sites_im=sites_im)
        ann_cfg = BlockDiffMaskConfig(mode="block_annealed", block_size=self.cfg.block_size, window_size=self.cfg.window_size, future_alpha=fa)
        h_1l, _, _ = self._run_mps_stack(mps_n, (psi0_re, psi0_im), self._extract_v0_pair(psi0_re, psi0_im), self._eval_ve_banks(z_t, cmap=cmap), BlockForwardContext(mask_cfg=ann_cfg, doc_ids=doc_clean))
        if y_ar is None:
            return h_1l, {"t_tok": t_tok, "z_t_ids": z_t, "future_alpha": fa}
        if fa >= 1.0 - 1.0e-6:
            loss_bd, extra = self.readout.forward_loss_from_features(h_1l, x_0, phase_table=self.read_in.phase_table, read_in=self.read_in)
            return loss_bd, {"loss_ar": loss_bd.new_zeros(()), "loss_bd": loss_bd.detach(), "total_loss": loss_bd.detach(), "future_alpha": fa, **extra}
        was_ro_train = self.readout.training
        if was_ro_train:
            self.readout.train(False)
        try:
            loss_bd, _ = self.readout.forward_loss_from_features(h_1l, x_0, phase_table=self.read_in.phase_table, read_in=self.read_in)
        finally:
            if was_ro_train:
                self.readout.train(True)
        loss_ar, extra_ar = self.readout.forward_loss_from_features(h_1l, y_ar, phase_table=self.read_in.phase_table, read_in=self.read_in)
        total = fa * loss_bd + (1.0 - fa) * loss_ar
        return total, {"loss_ar": loss_ar.detach(), "loss_bd": loss_bd.detach(), "total_loss": total.detach(), "future_alpha": fa, **extra_ar}

    def forward_joint_2l(
        self, x_0: Tensor, y_ar: Tensor | None = None, doc_ids: Tensor | None = None, fixed_z_t: Tensor | None = None, fixed_noise_t: dict[str, Any] | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run vectorized `[x_0 || z_t]` joint AR + Block-Diffusion forward (`<= 8` args)."""
        if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.PURE_AR:
            return self.forward_ar(x_0, y_ar=y_ar, doc_ids=doc_ids)
        seq_l = x_0.size(1)
        h_2l, meta = self.extract_joint_readout_features(x_0, doc_ids=doc_ids, fixed_z_t=fixed_z_t, fixed_noise_t=fixed_noise_t)
        h_ar, h_bd = h_2l[:, :seq_l], h_2l[:, seq_l:]
        if y_ar is None:
            return h_2l, {"h_ar": h_ar, "h_bd": h_bd, **meta}
        loss_ar, extra = self.readout.forward_loss_from_features(h_ar, y_ar, phase_table=self.read_in.phase_table, read_in=self.read_in)
        loss_bd = self._compute_bd_loss(h_bd, x_0, meta["t_tok"], meta["z_t_ids"])
        total = float(self.cfg.ar_loss_weight) * loss_ar + float(self.cfg.bd_loss_weight) * loss_bd
        return total, {"loss_ar": loss_ar.detach(), "loss_bd": loss_bd.detach(), "total_loss": total.detach(), **extra}

    def forward_joint_2l_from_pair(self, x_0: Tensor, z_t: Tensor, doc_ids: Tensor | None = None, t_block: Tensor | None = None) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Explicit `(x_0, z_t)` joint `2L` pass returning `(h_ar, h_bd, meta)` (`<= 8` args)."""
        seq_l = x_0.size(1)
        h_2l, meta = self.extract_joint_readout_features(x_0, doc_ids=doc_ids, fixed_z_t=z_t, fixed_noise_t=({"t_tok": t_block} if t_block is not None else None))
        return h_2l[:, :seq_l], h_2l[:, seq_l:], meta

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Any]]:
        return self.forward_joint_2l(idx, y_ar=targets)

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        """Update online Zipf tracker once per optimizer step (`step_sync_zipf_update=True`)."""
        self.readout.update_zipf_from_targets_(targets)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, dict[str, Any]]:
        return self.forward_loss(idx, targets) if targets is not None else self.forward_ar(idx)

    @torch.no_grad()
    def extract_readout_features(self, idx: Tensor) -> Tensor:
        h_ar, _ = self.forward_ar(idx)
        return h_ar

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(self.read_in.phase_table, read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(self, h_read: Tensor, targets: Tensor, eval_chunk_size: int | None = None) -> tuple[float, float, int]:
        eff_chunk = int(self.cfg.eval_vocab_chunk_size if eval_chunk_size is None else eval_chunk_size)
        return self.readout.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=eff_chunk)

    @torch.no_grad()
    def eval_denoising_nll(
        self, x_0: Tensor, mc_samples: int | None = None, doc_ids: Tensor | None = None, noise_grid: tuple[float, ...] | None = None
    ) -> dict[str, Any]:
        """Evaluate Monte-Carlo or fixed-grid block-diffusion denoising NLL, ELBO, & Top-1 (`<= 8` args)."""
        was_training = self.training
        self.eval()
        self.prepare_eval_cache()
        bsz, seq_l = x_0.shape
        if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.PURE_AR:
            if was_training:
                self.train()
            return {"denoising_nll": float("nan"), "denoising_nelbo": float("nan"), "denoising_top1_acc": 0.0, "per_t_nll": {}}

        grid = noise_grid if noise_grid is not None else tuple(torch.linspace(float(self.cfg.t_min), float(self.cfg.t_max), int(mc_samples or self.cfg.eval_mc_samples)).tolist())
        total_nll_flat, total_nelbo, total_hits, total_cnt = 0.0, 0.0, 0.0, 0
        per_t_nll: dict[str, float] = {}
        for t_val in grid:
            t_tok = torch.full((bsz, seq_l), float(t_val), device=x_0.device, dtype=torch.float32)
            h_2l, meta = self.extract_joint_readout_features(x_0, doc_ids=doc_ids, fixed_noise_t={"t_tok": t_tok})
            nll_bt, hits_bt, valid_bt = eval_chunked_per_token_nll(self.readout, h_2l[:, seq_l:], x_0)
            if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.ABSORBING_MASK and meta["z_t_ids"] is not None:
                active = valid_bt & (meta["z_t_ids"] == self.cfg.mask_token_id)
                n_act = max(1, int(active.sum().item()))
                nll_t = float(nll_bt[active].sum().item()) / float(n_act) if bool(active.any().item()) else 0.0
                nelbo_t = float((nll_bt[active].sum().item() / max(1.0e-4, float(t_val))) / float(max(1, int(valid_bt.sum().item()))))
                hits_t, cnt_t = float(hits_bt[active].sum().item()), int(active.sum().item())
            else:
                n_act = max(1, int(valid_bt.sum().item()))
                nll_t = float(nll_bt[valid_bt].sum().item()) / float(n_act)
                nelbo_t = nll_t / max(1.0e-4, float(t_val))
                hits_t, cnt_t = float(hits_bt[valid_bt].sum().item()), n_act
            per_t_nll[f"{float(t_val):.2f}"] = round(nll_t, 5)
            total_nll_flat += nll_t
            total_nelbo += nelbo_t
            total_hits += hits_t
            total_cnt += cnt_t

        if was_training:
            self.train()
        n_g = max(1, len(grid))
        return {
            "denoising_nll": round(total_nll_flat / float(n_g), 5),
            "denoising_nelbo": round(total_nelbo / float(n_g), 5),
            "denoising_top1_acc": round(100.0 * total_hits / float(max(1, total_cnt)), 3),
            "per_t_nll": per_t_nll,
        }

    def init_kv_cache(self, batch_size: int, max_seq_len: int, device: torch.device) -> BlockDiffusionKVCache:
        return BlockDiffusionKVCache(max_seq_len=int(max_seq_len), doc_ids_buf=torch.zeros((batch_size, int(max_seq_len)), device=device, dtype=torch.long))

    @torch.no_grad()
    def _forward_kv_cached_clean(self, tokens: Tensor, cache: BlockDiffusionKVCache, commit_cache: bool = True) -> Tensor:
        bsz, seq_q = tokens.shape
        p_len = int(cache.cached_len)
        doc_slice = compute_doc_ids_from_tokens(tokens, self.bos_token_id) + (cache.doc_ids_buf[:, p_len - 1 : p_len] if p_len > 0 else 0)
        if commit_cache:
            cache.doc_ids_buf[:, p_len : p_len + seq_q].copy_(doc_slice)
            doc_cat = cache.doc_ids_buf[:, : p_len + seq_q]
        else:
            doc_cat = torch.cat([cache.doc_ids_buf[:, :p_len], doc_slice], dim=1)

        prev_ctx = (cache.last_clean_psi0_re, cache.last_clean_psi0_im, cache.last_clean_doc) if (p_len > 0 and cache.last_clean_psi0_re is not None and cache.last_clean_psi0_im is not None) else None
        ar_cfg = BlockDiffMaskConfig(mode="kv_cached_ar", block_size=self.cfg.block_size, window_size=self.cfg.window_size)
        raw_re, raw_im, _, _ = self.read_in(tokens)
        psi0_re, psi0_im = self.bigram_smear(raw_re, raw_im, doc_ids=doc_slice, mask_cfg=ar_cfg, idx=tokens, prev_ctx=prev_ctx) if self.bigram_smear is not None else (raw_re, raw_im)
        mps_c = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        h_q, _, _ = self._run_mps_stack(mps_c, (psi0_re, psi0_im), self._extract_v0_pair(psi0_re, psi0_im), self._eval_ve_banks(tokens), BlockForwardContext(mask_cfg=ar_cfg, doc_ids=doc_cat, prefix_len=p_len, kv_cache=cache, commit_cache=commit_cache))
        if commit_cache:
            cache.last_clean_psi0_re, cache.last_clean_psi0_im, cache.last_clean_doc = raw_re[:, -1:].detach(), raw_im[:, -1:].detach(), doc_slice[:, -1:].detach()
            cache.cached_len = p_len + seq_q
        return h_q

    @torch.no_grad()
    def _forward_kv_cached_noisy_block(
        self, z_blk: Tensor | None, t_val: float, cache: BlockDiffusionKVCache, q_len: int, fixed_noise_t: dict[str, Any] | None = None
    ) -> Tensor:
        p_len = int(cache.cached_len)
        bsz, dev = cache.doc_ids_buf.size(0), cache.doc_ids_buf.device
        doc_q = (cache.doc_ids_buf[:, p_len - 1 : p_len] if p_len > 0 else torch.zeros((bsz, 1), device=dev, dtype=torch.long)).expand(bsz, q_len)
        doc_cat = torch.cat([cache.doc_ids_buf[:, :p_len], doc_q], dim=1) if p_len > 0 else doc_q
        blk_cfg = BlockDiffMaskConfig(mode="kv_cached_block", block_size=self.cfg.block_size, window_size=self.cfg.window_size)
        t_tok = torch.full((bsz, q_len), float(t_val), device=dev, dtype=torch.float32)

        if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP:
            mps_n, psi0_re, psi0_im, v0_pair, ve_out = self._apply_arm3_phase_and_cptp(z_blk, t_tok, fixed_noise_t=fixed_noise_t)
            if self.bigram_smear is not None:
                psi0_re, psi0_im = self.bigram_smear(psi0_re, psi0_im, doc_ids=doc_q, mask_cfg=blk_cfg)
        else:
            assert z_blk is not None
            raw_re, raw_im, _, _ = self.read_in(z_blk)
            psi0_re, psi0_im = self.bigram_smear(raw_re, raw_im, doc_ids=doc_q, mask_cfg=blk_cfg, idx=z_blk) if self.bigram_smear is not None else (raw_re, raw_im)
            v0_pair, ve_out = self._extract_v0_pair(psi0_re, psi0_im), self._eval_ve_banks(z_blk)
            mps_n = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)

        if self.time_cond is not None:
            psi0_re, psi0_im = self.time_cond(psi0_re, psi0_im, t_tok)
            mps_n = MPSRegisterState(*self.time_cond.rotate_mps_sites(mps_n.sites_re, mps_n.sites_im, t_tok, start_col=0))

        h_q, _, _ = self._run_mps_stack(mps_n, (psi0_re, psi0_im), v0_pair, ve_out, BlockForwardContext(mask_cfg=blk_cfg, doc_ids=doc_cat, prefix_len=p_len, kv_cache=cache, commit_cache=False))
        return h_q

    @torch.no_grad()
    def generate_ar(self, prompt_ids: Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = 0) -> tuple[Tensor, dict[str, float]]:
        """KV-cached sequential AR generation (`1` token/step) returning `(full_ids, stats)`."""
        was_training = self.training
        self.eval()
        self.prepare_eval_cache()
        bsz, p_len = prompt_ids.shape
        cache = self.init_kv_cache(bsz, p_len + int(max_new_tokens), prompt_ids.device)
        if prompt_ids.is_cuda:
            torch.cuda.synchronize(prompt_ids.device)
        t0 = time.perf_counter()

        h_pref = self._forward_kv_cached_clean(prompt_ids, cache, commit_cache=True)
        out_tokens = [prompt_ids]
        next_tok = sample_next_token(compute_cached_readout_logits(self.readout, h_pref[:, -1:]).squeeze(1), temperature, top_k)
        out_tokens.append(next_tok.unsqueeze(1))
        for _ in range(1, int(max_new_tokens)):
            h_step = self._forward_kv_cached_clean(next_tok.unsqueeze(1), cache, commit_cache=True)
            next_tok = sample_next_token(compute_cached_readout_logits(self.readout, h_step).squeeze(1), temperature, top_k)
            out_tokens.append(next_tok.unsqueeze(1))

        if prompt_ids.is_cuda:
            torch.cuda.synchronize(prompt_ids.device)
        wall_s = max(1.0e-6, time.perf_counter() - t0)
        if was_training:
            self.train()
        return torch.cat(out_tokens, dim=1), {"tok_per_s": float(max_new_tokens) / wall_s, "wall_s": wall_s}

    @torch.no_grad()
    def generate_parallel_blocks(
        self, prompt_ids: Tensor, max_new_tokens: int, steps_per_block: int | None = None, temperature: float = 1.0, remask_mode: str = "cosine"
    ) -> tuple[Tensor, dict[str, float]]:
        """KV-cached semi-autoregressive parallel block denoising returning `(full_ids, stats)`."""
        was_training = self.training
        self.eval()
        self.prepare_eval_cache()
        bsz, p_len = prompt_ids.shape
        n_new, n_steps, b_blk = int(max_new_tokens), max(1, int(self.cfg.decode_steps_per_block if steps_per_block is None else steps_per_block)), int(self.cfg.block_size)
        cache = self.init_kv_cache(bsz, p_len + n_new, prompt_ids.device)
        if prompt_ids.is_cuda:
            torch.cuda.synchronize(prompt_ids.device)
        t0 = time.perf_counter()

        self._forward_kv_cached_clean(prompt_ids, cache, commit_cache=True)
        generated: list[Tensor] = []
        remaining, fwd_calls = n_new, 1

        while remaining > 0:
            q_len = min(b_blk, remaining)
            locked = torch.zeros((bsz, q_len), device=prompt_ids.device, dtype=torch.bool)
            x_cur = torch.randint(0, self.cfg.valid_vocab_size, (bsz, q_len), device=prompt_ids.device, dtype=torch.long)
            if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.ABSORBING_MASK:
                x_cur.fill_(self.cfg.mask_token_id)

            for s in range(n_steps):
                t_val = max(float(self.cfg.t_min), 1.0 - float(s) / float(n_steps))
                if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP:
                    dphi_s = (torch.rand((bsz, q_len, self.cfg.num_phases), device=prompt_ids.device) * 2.0 - 1.0) * (math.pi * t_val)
                    phi_clean = self.read_in.phase_table(x_cur)
                    phi_in = torch.where(locked.unsqueeze(-1), phi_clean, dphi_s if s == 0 else torch.remainder(phi_clean + dphi_s + math.pi, TWO_PI) - math.pi)
                    h_blk = self._forward_kv_cached_noisy_block(x_cur, t_val, cache, q_len, fixed_noise_t={"phi_override": phi_in})
                else:
                    h_blk = self._forward_kv_cached_noisy_block(x_cur, t_val, cache, q_len)
                fwd_calls += 1

                logits_b = compute_cached_readout_logits(self.readout, h_blk)
                x_pred = sample_next_token(logits_b.view(-1, logits_b.size(-1)), temperature, 0).view(bsz, q_len)
                probs_b = born_power_probs(logits_b.float())
                conf = torch.where(locked, torch.full((bsz, q_len), 2.0, device=prompt_ids.device), probs_b.gather(-1, x_pred.unsqueeze(-1)).squeeze(-1))
                if s == n_steps - 1:
                    x_cur = torch.where(locked, x_cur, x_pred)
                    break

                frac = (1.0 - math.cos(0.5 * math.pi * float(s + 1) / float(n_steps))) if remask_mode == "cosine" else (float(s + 1) / float(n_steps))
                n_keep = max(1, min(q_len, int(round(q_len * frac))))
                new_locked = torch.zeros_like(locked).scatter(1, torch.topk(conf, k=n_keep, dim=-1).indices, True) | locked
                x_next_base = torch.where(new_locked, torch.where(locked, x_cur, x_pred), x_pred)
                if self.cfg.corruption_arm == BlockDiffusionCorruptionArm.ABSORBING_MASK:
                    x_cur = torch.where(new_locked, x_next_base, x_cur.new_full((), self.cfg.mask_token_id))
                elif self.cfg.corruption_arm == BlockDiffusionCorruptionArm.UNIFORM_RANDOM:
                    t_next = max(float(self.cfg.t_min), 1.0 - float(s + 1) / float(n_steps))
                    re_rand = (torch.rand((bsz, q_len), device=prompt_ids.device) < t_next) & (~new_locked)
                    x_cur = torch.where(re_rand, torch.randint(0, self.cfg.valid_vocab_size, (bsz, q_len), device=prompt_ids.device, dtype=torch.long), x_next_base)
                else:
                    x_cur = x_next_base
                locked = new_locked

            generated.append(x_cur)
            remaining -= q_len
            if remaining > 0:
                self._forward_kv_cached_clean(x_cur, cache, commit_cache=True)
                fwd_calls += 1

        if prompt_ids.is_cuda:
            torch.cuda.synchronize(prompt_ids.device)
        wall_s = max(1.0e-6, time.perf_counter() - t0)
        if was_training:
            self.train()
        return torch.cat([prompt_ids, *generated], dim=1), {"tok_per_s": float(n_new) / wall_s, "wall_s": wall_s, "speedup_tokens_per_forward": float(n_new) / float(max(1, fwd_calls))}

    @torch.no_grad()
    def wrap_phases_(self) -> None:
        self.read_in.phase_table.wrap_phases_()
        for bank in self.ve_banks:
            if hasattr(bank, "phase_table"):
                bank.phase_table.wrap_phases_()
        if hasattr(self.readout.strategy, "_eval_cache_valid"):
            self.readout.strategy._eval_cache_valid = False

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        return {"read_in": self.read_in.phase_table.export_int8(), **{f"ve_{i}": b.phase_table.export_int8() for i, b in enumerate(self.ve_banks) if hasattr(b, "phase_table")}}

    @torch.no_grad()
    def extract_entanglement_audit_data(self, tokens: Tensor, bos_token_id: int = DEFAULT_BD_BOS_TOKEN_ID) -> dict[str, list[dict[str, Any]]]:
        """Return `tebd_layers` and `axis2_layers` telemetry records for eval-only `entanglement_impurity_auditor`."""
        del bos_token_id
        doc_clean = compute_doc_ids_from_tokens(tokens, self.bos_token_id)
        ar_cfg = BlockDiffMaskConfig(mode="pure_ar", block_size=self.cfg.block_size, window_size=self.cfg.window_size)
        raw_re, raw_im, _, _ = self.read_in(tokens)
        psi0_re, psi0_im = self.bigram_smear(raw_re, raw_im, doc_ids=doc_clean, mask_cfg=ar_cfg, idx=tokens) if self.bigram_smear is not None else (raw_re, raw_im)
        mps_c = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        _, tebd_records, axis2_records = self._run_mps_stack(
            mps_c, (psi0_re, psi0_im), self._extract_v0_pair(psi0_re, psi0_im), self._eval_ve_banks(tokens),
            BlockForwardContext(mask_cfg=ar_cfg, doc_ids=doc_clean, capture_audit=True),
        )
        return {"tebd_layers": tebd_records, "axis2_layers": axis2_records}


__all__ = [
    "BlockDiffusionCorruptionArm",
    "BlockDiffusionQuantumConfig",
    "BlockDiffusionQuantumGPT",
    "_WeightedParsevalProtoChunkedCEFn",
    "eval_chunked_per_token_nll",
]
