r"""Wave 97 AR-Only Vacuum-Homodyne Quantum Speedrun GPT (`EXPERIMENT_PLAN_117.md`).

When to Use This Building Block:
- Use `Wave97QuantumHomodyneGPT` and `build_wave97_optimizers` to evaluate Wave 96's genuine
  Tensor-Core quantum trunk (`Wave96KroneckerInt8ReadIn`, `Wave96BornGatedComplexMLP`,
  `Wave96BipartiteMatrixEntangler`, `Wave96StableCompactWYHouseholder`, `3:1` Flash Born Triton
  attention, `3`-bank `int8` VE, U-Net skips, `Wave96Psi0Highway`) paired with any
  `Wave97ReadoutMode` (`p = 1, 2, 4, 8` Vacuum-Augmented Coherent Homodyne Born vs. honest
  `SOFTMAX_REFERENCE`), plus optional clean `mlp_zero_init` on `w_down`.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_117.md` / `Wave 97` / Rule 6):
- Composes frozen Wave 96 building blocks into a clean, dedicated, flag-free per-wave model
  with zero modifications to Wave 95, Wave 96, or any of the `33` frozen legacy files.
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
    WAVE96_BIPARTITE_MAT_DIM,
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_MLP_EXPANSION_MULT,
    WAVE96_READIN_PHASE_COLS,
    Wave96BlockConfig,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96KroneckerInt8ReadIn,
    Wave96Psi0Highway,
    Wave96QuantumBlock,
    Wave96ReadInConfig,
)
from ..layers.wave97_vacuum_homodyne_readout import (
    WAVE97_PADDED_VOCAB_SIZE,
    WAVE97_READOUT_CHUNK_TOKENS,
    WAVE97_VACUUM_DIM,
    WAVE97_VALID_VOCAB_SIZE,
    Wave97HomodyneReadoutConfig,
    Wave97ReadoutMode,
    Wave97VacuumHomodyneReadout,
)
from ..models.wave96_quantum_speedrun_gpt import (
    WAVE96_COMPACT_WY_LAYERS,
    WAVE96_DEFAULT_DC,
    WAVE96_DEFAULT_NUM_HEADS,
    WAVE96_DEFAULT_NUM_LAYERS,
    WAVE96_SKIP_RAW_INIT,
    WAVE96_V75_VE_BANKS,
    WAVE96_V75_WINDOW_SIZE,
    Wave96StableCompactWYHouseholder,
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
# Synchronized with EXPERIMENT_PLAN_117.md Section 3
# ==============================================================================
WAVE97_DEFAULT_DC: int = WAVE96_DEFAULT_DC
WAVE97_DEFAULT_NUM_HEADS: int = WAVE96_DEFAULT_NUM_HEADS
WAVE97_DEFAULT_NUM_LAYERS: int = WAVE96_DEFAULT_NUM_LAYERS
WAVE97_DEFAULT_WINDOW_SIZE: int = WAVE96_V75_WINDOW_SIZE
WAVE97_DEFAULT_VE_BANKS: int = WAVE96_V75_VE_BANKS
WAVE97_DEFAULT_MAX_SEQ_LEN: int = 2048


@dataclass(frozen=True)
class Wave97QuantumHomodyneConfig:
    """Configuration for `Wave97QuantumHomodyneGPT` (`Wave 97` / `Plan 117`)."""

    readout_mode: Wave97ReadoutMode = Wave97ReadoutMode.VACUUM_HOMODYNE_P2
    complex_dim: int = WAVE97_DEFAULT_DC
    num_heads: int = WAVE97_DEFAULT_NUM_HEADS
    num_layers: int = WAVE97_DEFAULT_NUM_LAYERS
    num_ve_banks: int = WAVE97_DEFAULT_VE_BANKS
    window_size: int = WAVE97_DEFAULT_WINDOW_SIZE
    max_seq_len: int = WAVE97_DEFAULT_MAX_SEQ_LEN
    mlp_zero_init: bool = False
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    use_triton_ce: bool = True
    vacuum_dim: int = WAVE97_VACUUM_DIM
    readout_chunk_tokens: int = WAVE97_READOUT_CHUNK_TOKENS
    compact_wy_layers: tuple[int, ...] = WAVE96_COMPACT_WY_LAYERS
    bipartite_dim: int = WAVE96_BIPARTITE_MAT_DIM
    mlp_expansion: float = WAVE96_MLP_EXPANSION_MULT
    vocab_size: int = WAVE97_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE97_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    eps: float = FAT_QUANTUM_NORM_EPS

    @property
    def real_dim(self) -> int:
        return 2 * int(self.complex_dim)

    @property
    def head_dim(self) -> int:
        return int(self.complex_dim) // int(self.num_heads)

    @property
    def use_entangler(self) -> bool:
        return True

    @property
    def use_mcweeny(self) -> bool:
        return False

    @property
    def householder_dim(self) -> int:
        return min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim)


class Wave97QuantumHomodyneGPT(nn.Module):
    """Wave 96 genuine quantum trunk + `Wave97VacuumHomodyneReadout` (`p=1,2,4,8` or `softmax_ref`)."""

    def __init__(self, cfg: Wave97QuantumHomodyneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.window_schedule = _v75_window_schedule(cfg.num_layers, cfg.window_size, "hybrid_3_1")

        self.read_in = Wave96KroneckerInt8ReadIn(
            Wave96ReadInConfig(
                d_c=cfg.complex_dim,
                vocab_size=cfg.vocab_size,
                valid_vocab_size=cfg.valid_vocab_size,
                num_phase_cols=WAVE96_READIN_PHASE_COLS,
                bos_token_id=cfg.bos_token_id,
                eps=cfg.eps,
            )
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
        blocks: list[Wave96QuantumBlock] = []
        for idx_l in range(cfg.num_layers):
            blk = Wave96QuantumBlock(
                cfg,
                layer_idx=idx_l,
                window_size=self.window_schedule[idx_l],
                use_compact_wy=(idx_l in wy_set),
            )
            if blk.compact_wy is not None:
                blk.compact_wy = Wave96StableCompactWYHouseholder.wrap_existing(blk.compact_wy)
            if cfg.mlp_zero_init:
                with torch.no_grad():
                    blk.mlp.w_down_re.zero_()
                    blk.mlp.w_down_im.zero_()
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

        self.readout = Wave97VacuumHomodyneReadout(
            Wave97HomodyneReadoutConfig(
                d_c=cfg.complex_dim,
                mode=cfg.readout_mode,
                vocab_size=cfg.vocab_size,
                valid_vocab_size=cfg.valid_vocab_size,
                vacuum_dim=cfg.vacuum_dim,
                chunk_tokens=cfg.readout_chunk_tokens,
                weight_mode="untied",
                bfloat16_weights=cfg.bfloat16_weights,
            )
        )
        self._compiled_backbone_fn: Any = None

    def enable_compiled_backbone(self, dynamic: bool = False) -> None:
        """Compile pure-tensor quantum trunk with `0` Dynamo graph breaks."""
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
        if rev < n_ve:
            return ves[rev]
        return None

    def _run_ar_trunk_eager(self, idx: Tensor) -> Tensor:
        """Execute 100% genuine quantum trunk `(B, T) -> (B, T, 2*d_c)` (`0` forbidden ops)."""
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
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=None, ve_ri=ve_l, resid_scale=1.0)
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def forward_features(self, idx: Tensor) -> Tensor:
        if self._compiled_backbone_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            return self._compiled_backbone_fn(idx)
        return self._run_ar_trunk_eager(idx)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        """Official evaluator interface (`evaluate_qubit_ensemble_rep64k` / `shard0_validation`)."""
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
        eval_chunk_size: int = WAVE97_READOUT_CHUNK_TOKENS,
    ) -> tuple[float, float, int]:
        return self.readout.eval_chunked_logits_loss_top1(
            h_read, targets, eval_chunk_size=eval_chunk_size, read_in=self.read_in
        )

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.readout.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def audit_bipartite_entanglement(self, idx: Tensor) -> dict[str, float]:
        """Eval-only bipartite $\\rho_A = \\Psi\\Psi^\\dagger$ purity and entropy across all blocks."""
        was_train = self.training
        self.eval()
        _ = self._run_ar_trunk_eager(idx)
        purities: list[float] = []
        entropies: list[float] = []
        for blk in self.blocks:
            if blk.entangler is not None and blk.entangler._eval_last_pre_psi is not None:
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


def partition_wave97_parameters(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    """Deterministically partition 100% of trainable parameters in `Wave97QuantumHomodyneGPT`."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assigned: set[int] = set()
    c_free: list[nn.Parameter] = []
    c_unit: list[nn.Parameter] = []
    r_muon: list[nn.Parameter] = []
    phases: list[nn.Parameter] = []
    heads: list[nn.Parameter] = []
    povms: list[nn.Parameter] = []
    scalars: list[nn.Parameter] = []

    for name, p in named.items():
        if id(p) in assigned:
            continue
        low = name.lower()
        if "phase_fp32" in low:
            phases.append(p)
            assigned.add(id(p))
        elif "w_vocab" in low or "lm_head" in low:
            heads.append(p)
            assigned.add(id(p))
        elif any(k in low for k in ("povm_theta", "beta_raw", "lo_bias", "vac_proj", "lo_proj", "unigram_bias")):
            povms.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in named and p.ndim in (2, 3):
            p_im = named[name[:-3] + "_im"]
            is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy"))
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
        raise RuntimeError(f"Wave97 parameter partition missed {len(all_ids - assigned)} parameters.")
    return {
        "complex_unitary_pairs": tuple(c_unit),
        "complex_free_pairs": tuple(c_free),
        "real_muon_matrices": tuple(r_muon),
        "phase_params": tuple(phases),
        "head_params": tuple(heads),
        "povm_params": tuple(povms),
        "scalar_params": tuple(scalars),
    }


def build_wave97_optimizers(
    model: nn.Module,
    opt_cfg: Wave96OptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(Wave96CompiledBatchedStiefelMuon, fused AdamW)` with 100% parameter coverage."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    part = partition_wave97_parameters(model)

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
    for key, lr_val, wd_val in (
        ("phase_params", cfg.phase_lr, 0.0),
        ("head_params", cfg.head_lr, 0.0),
        ("povm_params", cfg.povm_lr, 0.0),
        ("scalar_params", cfg.scalar_lr, 0.0),
    ):
        if part[key]:
            adam_groups.append({"params": list(part[key]), "lr": lr_val, "weight_decay": wd_val})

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
    "WAVE97_DEFAULT_DC",
    "WAVE97_DEFAULT_MAX_SEQ_LEN",
    "WAVE97_DEFAULT_NUM_HEADS",
    "WAVE97_DEFAULT_NUM_LAYERS",
    "WAVE97_DEFAULT_VE_BANKS",
    "WAVE97_DEFAULT_WINDOW_SIZE",
    "Wave97QuantumHomodyneConfig",
    "Wave97QuantumHomodyneGPT",
    "build_wave97_optimizers",
    "partition_wave97_parameters",
]
