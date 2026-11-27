r"""Wave 99 High-MFU Structured Macro-Block Quantum Speedrun Model (`EXPERIMENT_PLAN_119.md`).

When to Use This Building Block:
- Use `Wave99StructuredTrunkGPT` and `build_wave99_optimizers` to evaluate `512`-phase L2-resident
  `int8` read-in (`Wave99ReadInMode`) and exact iso-FLOP macro-block structured quantum MLPs
  (`STIEFEL_QUAD_KERR_4X`, `ARROWHEAD_STIEFEL_KERR_7X`, `BLOCK_TRIDIAG_TEBD_8X`) on top of
  Wave 98's winning `p=4` Vacuum-Augmented Coherent Homodyne readout (`beta_max=48.0`).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_119.md` / `Wave 99` / Rule 6):
- Dedicated flag-free per-wave model preserving Wave 95, Wave 96, Wave 97, Wave 98, and all `33`
  frozen legacy files untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ..layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    complex_rms_norm,
    rational_sigmoid_01,
)
from ..layers.wave96_quantum_blocks import (
    WAVE96_BOS_TOKEN_ID,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96Psi0Highway,
)
from ..layers.wave98_multi_fock_readout import (
    WAVE98_PADDED_VOCAB_SIZE,
    WAVE98_READOUT_CHUNK_TOKENS,
    WAVE98_VACUUM_DIM,
    WAVE98_VALID_VOCAB_SIZE,
    Wave98MultiFockConfig,
    Wave98MultiFockReadout,
    Wave98ReadoutMode,
)
from ..layers.wave99_structured_quantum_blocks import (
    Wave99BlockSpec,
    Wave99MLPMode,
    Wave99QuantumBlock,
    Wave99ReadInMode,
    Wave99UnitaryInt8ReadIn,
)
from ..models.wave96_quantum_speedrun_gpt import (
    WAVE96_COMPACT_WY_LAYERS,
    WAVE96_DEFAULT_DC,
    WAVE96_DEFAULT_NUM_HEADS,
    WAVE96_DEFAULT_NUM_LAYERS,
    WAVE96_SKIP_RAW_INIT,
    WAVE96_V75_VE_BANKS,
    WAVE96_V75_WINDOW_SIZE,
    _v75_window_schedule,
    compute_wave96_doc_ids,
)
from ..optim.compiled_batched_polar_express import (
    COMPILED_ADAM_BETA1,
    COMPILED_ADAM_BETA2,
    COMPILED_ADAM_EPS,
    CompiledBatchedStiefelMuon,
)
from ..optim.wave96_optimizers import (
    WAVE96_REAL_MUON_MIN_DIM,
    Wave96CompiledBatchedStiefelMuon,
    Wave96OptConfig,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_119.md Section 3
# ==============================================================================
WAVE99_DEFAULT_DC: int = WAVE96_DEFAULT_DC
WAVE99_DEFAULT_NUM_HEADS: int = WAVE96_DEFAULT_NUM_HEADS
WAVE99_DEFAULT_NUM_LAYERS: int = WAVE96_DEFAULT_NUM_LAYERS
WAVE99_DEFAULT_WINDOW_SIZE: int = WAVE96_V75_WINDOW_SIZE
WAVE99_DEFAULT_VE_BANKS: int = WAVE96_V75_VE_BANKS
WAVE99_DEFAULT_MAX_SEQ_LEN: int = 2048


@dataclass(frozen=True)
class Wave99StructuredTrunkConfig:
    """Master configuration for `Wave99StructuredTrunkGPT` (`Wave 99` / `Plan 119`)."""

    readin_mode: Wave99ReadInMode = Wave99ReadInMode.LIFTED_512_STIEFEL
    mlp_mode: Wave99MLPMode = Wave99MLPMode.BLOCK_TRIDIAG_TEBD_8X
    readout_mode: Wave98ReadoutMode = Wave98ReadoutMode.SINGLE_FOCK_P4
    complex_dim: int = WAVE99_DEFAULT_DC
    num_heads: int = WAVE99_DEFAULT_NUM_HEADS
    num_layers: int = WAVE99_DEFAULT_NUM_LAYERS
    num_ve_banks: int = WAVE99_DEFAULT_VE_BANKS
    window_size: int = WAVE99_DEFAULT_WINDOW_SIZE
    max_seq_len: int = WAVE99_DEFAULT_MAX_SEQ_LEN
    compact_wy_layers: tuple[int, ...] = WAVE96_COMPACT_WY_LAYERS
    vocab_size: int = WAVE98_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE98_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    readout_chunk_tokens: int = WAVE98_READOUT_CHUNK_TOKENS
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    use_triton_ce: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS

    @property
    def real_dim(self) -> int:
        return 2 * int(self.complex_dim)

    @property
    def head_dim(self) -> int:
        return int(self.complex_dim) // int(self.num_heads)


class Wave99StructuredTrunkGPT(nn.Module):
    """Pure-quantum Wave 99 AR model with `512`-phase read-in & macro-block structured Stiefel MLPs."""

    def __init__(self, cfg: Wave99StructuredTrunkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.window_schedule = _v75_window_schedule(cfg.num_layers, cfg.window_size, "hybrid_3_1")

        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=cfg.complex_dim,
            mode=cfg.readin_mode,
            vocab_size=cfg.vocab_size,
            valid_vocab_size=cfg.valid_vocab_size,
            bfloat16_weights=cfg.bfloat16_weights,
        )
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    cfg.complex_dim,
                    vocab_size=cfg.vocab_size,
                    bfloat16_weights=cfg.bfloat16_weights,
                )
                for _ in range(cfg.num_ve_banks)
            ]
        )
        self.rope = Wave96ComplexRoPE(cfg.head_dim, max_seq_len=cfg.max_seq_len, base=FAT_QUANTUM_ROPE_BASE)
        self.psi0_highway = Wave96Psi0Highway(cfg.complex_dim, cfg.num_layers, eps=cfg.eps)
        self.skip_weights = nn.Parameter(torch.full((cfg.num_layers // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32))

        wy_set = set(cfg.compact_wy_layers)
        self.blocks = nn.ModuleList(
            [
                Wave99QuantumBlock(
                    Wave99BlockSpec(
                        complex_dim=cfg.complex_dim,
                        num_heads=cfg.num_heads,
                        window_size=self.window_schedule[idx_l],
                        mlp_mode=cfg.mlp_mode,
                        use_compact_wy=(idx_l in wy_set),
                        bfloat16_weights=cfg.bfloat16_weights,
                        use_triton_attn=cfg.use_triton_attn,
                        eps=cfg.eps,
                    ),
                    layer_idx=idx_l,
                )
                for idx_l in range(cfg.num_layers)
            ]
        )
        self.readout = Wave98MultiFockReadout(
            Wave98MultiFockConfig(
                d_c=cfg.complex_dim,
                mode=cfg.readout_mode,
                vocab_size=cfg.vocab_size,
                valid_vocab_size=cfg.valid_vocab_size,
                vacuum_dim=WAVE98_VACUUM_DIM,
                chunk_tokens=cfg.readout_chunk_tokens,
                bfloat16_weights=cfg.bfloat16_weights,
            )
        )
        self._compiled_backbone_fn: Any = None

    def enable_compiled_backbone(self, dynamic: bool = False) -> None:
        self._compiled_backbone_fn = torch.compile(self._run_ar_trunk_eager, dynamic=bool(dynamic))

    def disable_compiled_backbone(self) -> None:
        self._compiled_backbone_fn = None

    def _ve_for_layer(self, idx_l: int, n_tot: int, ves: list[Tensor]) -> Tensor | None:
        n_ve = len(ves)
        if n_ve == 0:
            return None
        if idx_l < n_ve:
            return ves[idx_l]
        rev = n_tot - 1 - idx_l
        return ves[rev] if rev < n_ve else None

    def _run_ar_trunk_eager(self, idx: Tensor) -> Tensor:
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        x_0 = self.read_in(idx, apply_smear=True, doc_ids=doc_ids)
        ves = [bank(idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        x = x_0
        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.psi0_highway(x, x_0, idx_l)
            x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, ve_ri=self._ve_for_layer(idx_l, n_tot, ves))
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def forward_features(self, idx: Tensor) -> Tensor:
        if self._compiled_backbone_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            return self._compiled_backbone_fn(idx)
        return self._run_ar_trunk_eager(idx)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        return self.forward_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Any]]:
        h = self.forward_features(idx)
        loss = self.readout.forward_loss(h, targets, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
        return loss, {}

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE98_READOUT_CHUNK_TOKENS,
    ) -> tuple[float, float, int]:
        return self.readout.eval_chunked_logits_loss_top1(
            h_read, targets, eval_chunk_size=eval_chunk_size, read_in=self.read_in
        )

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.readout.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def count_parameter_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trunk = sum(p.numel() for p in self.blocks.parameters())
        mlp_params = sum(p.numel() for blk in self.blocks for p in blk.mlp.parameters())
        readin = sum(p.numel() for p in self.read_in.parameters())
        readout = sum(p.numel() for p in self.readout.parameters())
        return {
            "total_params": int(total),
            "trunk_params": int(trunk),
            "mlp_params": int(mlp_params),
            "readin_params": int(readin),
            "readout_params": int(readout),
        }

    @torch.no_grad()
    def audit_bipartite_entanglement(self, idx: Tensor) -> dict[str, float]:
        was_train = self.training
        self.eval()
        _ = self._run_ar_trunk_eager(idx)
        purities, entropies = [], []
        for blk in self.blocks:
            if getattr(blk.entangler, "_eval_last_pre_psi", None) is not None:
                stats = blk.entangler.audit_bipartite_rho_a(None)
                purities.append(stats["purity_a"])
                entropies.append(stats["entropy_a"])
        if was_train:
            self.train()
        n = max(1, len(purities))
        return {
            "bipartite_mean_purity_a": sum(purities) / float(n),
            "bipartite_mean_entropy_a": sum(entropies) / float(n),
        }

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        self.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])


def partition_wave99_parameters(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    """Deterministically partition 100% of trainable params, routing batched Stiefel lifts to `StiefelMuon`."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assigned: set[int] = set()
    c_free, c_unit, r_muon, phases, heads, povms, scalars = [], [], [], [], [], [], []

    for name, p in named.items():
        if id(p) in assigned:
            continue
        low = name.lower()
        if "phase_fp32" in low:
            phases.append(p)
            assigned.add(id(p))
        elif "w_vocab" in low:
            heads.append(p)
            assigned.add(id(p))
        elif any(k in low for k in ("povm_theta", "beta_raw", "lo_bias", "vac_proj", "lo_proj", "fock_proj", "fock_bias")):
            povms.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in named and p.ndim in (2, 3):
            p_im = named[name[:-3] + "_im"]
            is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj"))
            (c_unit if is_unitary else c_free).extend((p, p_im))
            assigned.add(id(p))
            assigned.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in named and p.ndim in (2, 3):
            continue
        elif p.ndim >= 2 and min(p.shape[-2], p.shape[-1]) >= WAVE96_REAL_MUON_MIN_DIM and "gate" not in low:
            r_muon.append(p)
            assigned.add(id(p))
        else:
            scalars.append(p)
            assigned.add(id(p))

    all_ids = {id(p) for p in named.values()}
    if assigned != all_ids:
        raise RuntimeError(f"Wave99 parameter partition missed {len(all_ids - assigned)} parameters.")
    return {
        "complex_unitary_pairs": tuple(c_unit),
        "complex_free_pairs": tuple(c_free),
        "real_muon_matrices": tuple(r_muon),
        "phase_params": tuple(phases),
        "head_params": tuple(heads),
        "povm_params": tuple(povms),
        "scalar_params": tuple(scalars),
    }


def build_wave99_optimizers(
    model: nn.Module,
    opt_cfg: Wave96OptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(Wave96CompiledBatchedStiefelMuon, fused AdamW)` with 100% parameter coverage."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    part = partition_wave99_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    if part["complex_free_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_free_pairs"]),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["complex_unitary_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_unitary_pairs"]),
                "lr": cfg.muon_lr,
                "weight_decay": 0.0,
                "stiefel_penalty": cfg.stiefel_penalty,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["real_muon_matrices"]:
        muon_groups.append(
            {
                "params": list(part["real_muon_matrices"]),
                "lr": cfg.muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": False,
                "use_compile": cfg.use_compile,
            }
        )

    adam_groups: list[dict[str, Any]] = []
    for key, lr_val in (
        ("phase_params", cfg.phase_lr),
        ("head_params", cfg.head_lr),
        ("povm_params", cfg.povm_lr),
        ("scalar_params", cfg.scalar_lr),
    ):
        if part[key]:
            adam_groups.append({"params": list(part[key]), "lr": lr_val, "weight_decay": 0.0})

    muon_opt = Wave96CompiledBatchedStiefelMuon(muon_groups, lr=cfg.muon_lr, use_compile=cfg.use_compile)
    use_fused = any(p.is_cuda for g in adam_groups for p in g["params"])
    adam_opt = torch.optim.AdamW(
        adam_groups,
        lr=cfg.head_lr,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=use_fused,
    )
    return muon_opt, adam_opt


__all__ = [
    "WAVE99_DEFAULT_DC",
    "WAVE99_DEFAULT_MAX_SEQ_LEN",
    "WAVE99_DEFAULT_NUM_HEADS",
    "WAVE99_DEFAULT_NUM_LAYERS",
    "WAVE99_DEFAULT_VE_BANKS",
    "WAVE99_DEFAULT_WINDOW_SIZE",
    "Wave99StructuredTrunkConfig",
    "Wave99StructuredTrunkGPT",
    "build_wave99_optimizers",
    "partition_wave99_parameters",
]
