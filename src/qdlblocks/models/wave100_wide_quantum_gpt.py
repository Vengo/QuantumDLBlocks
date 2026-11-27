r"""Wave 100 Wide Power-of-2 & VE-256 Quantum Speedrun Model (`EXPERIMENT_PLAN_120.md`).

When to Use This Building Block:
- Use `Wave100WideQuantumGPT` and `build_wave100_optimizers` to scale pure-quantum AR speedrun
  models across widths `d_c in {512, 768, 1024}` and depths `num_layers in {8, 12}` with:
  1. `512`-phase L2-resident `int8` equatorial phase read-in (`25.76 MB`, `INT8_DELTA == 0.0`).
  2. Upgraded `256`-phase `int8` Value Embedding banks (`Wave96Int8PhaseVEBank(num_phases=256)`).
  3. Zero-projection unified `1 x (32x32)` square bipartite matrix entangler at `d_c = 1024`
     (and `2 x (16x16)` at `512`, `3 x (16x16)` at `768`), keeping `head_dim = 64` fixed for
     verified Flash Born Triton attention tiles.
  4. `4.0x` Dense 2-GEMM PolarExpress Stiefel Isometric-Lift Split-Quadrature Kerr MLP +
     `p = 4` ($u_+^8$) Vacuum-Augmented Coherent Homodyne Readout (`beta_max = 48.0`).
  5. Parseval width LR scaling (`sqrt(512 / d_c)`) for stable wide training on `16 GB` GPUs.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_120.md` / `Wave 100` / Rule 6):
- Dedicated flag-free per-wave model preserving Waves 95–99 and all `33` frozen legacy files
  strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, fat_born_attn
from ..layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from ..layers.wave96_quantum_blocks import (
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_VAC_RAW_INIT,
    WAVE96_VAC_SCALE,
    WAVE96_XSA_RAW_INIT,
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96Psi0Highway,
    _apply_causal_half_key_shift,
    _complex_head_unit_norm,
    _resolve_bipartite_dims,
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
from ..layers.wave98_quantum_trunk_blocks import Wave98MLPMode, Wave98StiefelKerrComplexMLP
from ..layers.wave99_structured_quantum_blocks import (
    WAVE99_MLP_DENSE_4X_MULT,
    Wave99ReadInMode,
    Wave99UnitaryInt8ReadIn,
)
from ..models.wave96_quantum_speedrun_gpt import (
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
# Synchronized with EXPERIMENT_PLAN_120.md Section 3
# ==============================================================================
WAVE100_READIN_PHASES: int = 512
WAVE100_VE_PHASES_256: int = 256
WAVE100_HEAD_DIM_FIXED: int = 64
WAVE100_BIPARTITE_MAT_16: int = 16
WAVE100_BIPARTITE_MAT_32: int = 32
WAVE100_COMPACT_WY_8L: tuple[int, ...] = (3, 7)
WAVE100_COMPACT_WY_12L: tuple[int, ...] = (3, 7, 11)
WAVE100_BASE_WIDTH_REF: int = 512
WAVE100_DEFAULT_MAX_SEQ_LEN: int = 2048


def resolve_wave100_compact_wy_layers(num_layers: int) -> tuple[int, ...]:
    """Select `25%` global-rhythm Compact-WY layers (`(3, 7)` for `8L`, `(3, 7, 11)` for `12L`)."""
    n_l = int(num_layers)
    if n_l == 12:
        return WAVE100_COMPACT_WY_12L
    if n_l == 8:
        return WAVE100_COMPACT_WY_8L
    if n_l < 4:
        return (n_l - 1,)
    return tuple(idx for idx in range(3, n_l, 4))


def resolve_wave100_bipartite_layout(d_c: int, preferred_mat_dim: int) -> tuple[int, int]:
    """Return zero-projection `(mat_dim, num_mat_heads)` (`32x32` at `d_c=1024`, `16x16` at `512/768`)."""
    d_int = int(d_c)
    pref = int(preferred_mat_dim)
    if pref > 0 and d_int % (pref * pref) == 0:
        return pref, d_int // (pref * pref)
    return _resolve_bipartite_dims(d_int)


@dataclass(frozen=True)
class Wave100BlockSpec:
    """Configuration for `Wave100QuantumBlock` (`<= 8` fields, Rule 2)."""

    complex_dim: int
    num_heads: int
    window_size: int
    bipartite_mat_dim: int = WAVE100_BIPARTITE_MAT_16
    use_compact_wy: bool = False
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS


class Wave100QuantumBlock(nn.Module):
    """Wave 100 wide quantum block: Flash Born (`d_h=64`) + Compact-WY + Bipartite + `4.0x` Stiefel Kerr."""

    def __init__(self, spec: Wave100BlockSpec, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(spec.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(spec.num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(spec.window_size)
        self.eps = float(spec.eps)
        self.use_triton_attn = bool(spec.use_triton_attn)
        self.qk_scale = float(self.head_dim) ** 0.25
        bf16_w = bool(spec.bfloat16_weights)

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.sa_lambdas = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=bf16_w)
        self.out_proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=bf16_w)
        self.gate_ch = min(16, self.real_dim)
        self.attn_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        self.ve_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
            self.ve_gate.weight.zero_()
        if bf16_w:
            self.attn_gate.to(dtype=torch.bfloat16)
            self.ve_gate.to(dtype=torch.bfloat16)
        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_XSA_RAW_INIT, dtype=torch.float32))

        if spec.use_compact_wy:
            base_wy = Wave96ChunkwiseCompactWYHouseholder(
                d_c=self.complex_dim,
                head_dim=min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim),
                bfloat16_weights=bf16_w,
            )
            self.compact_wy: Wave96StableCompactWYHouseholder | None = Wave96StableCompactWYHouseholder.wrap_existing(
                base_wy
            )
        else:
            self.compact_wy = None

        mat_dim, num_mat_heads = resolve_wave100_bipartite_layout(self.complex_dim, spec.bipartite_mat_dim)
        self.entangler = Wave96BipartiteMatrixEntangler(
            Wave96BipartiteConfig(
                d_c=self.complex_dim,
                mat_dim=mat_dim,
                num_mat_heads=num_mat_heads,
                use_mcweeny=False,
                bfloat16_weights=bf16_w,
                eps=self.eps,
            )
        )
        self.mlp = Wave98StiefelKerrComplexMLP(
            self.complex_dim,
            mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
            mlp_expansion=WAVE99_MLP_DENSE_4X_MULT,
            eps=self.eps,
            bfloat16_weights=bf16_w,
        )

    def _effective_vac_floor(self) -> Tensor:
        vr = self.vac_raw.float()
        return self.eps + WAVE96_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor | None = None,
        ve_ri: Tensor | None = None,
    ) -> Tensor:
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg = (
                2.0
                * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())
            ).unsqueeze(-1).to(v_re.dtype)
            s0, s1 = self.sa_lambdas[0].to(v_re.dtype), self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re * vg)
            v_im = s0 * v_im + s1 * (ve_im * vg)

        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        if self.window_size == 0 and seq_t > 1:
            k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, doc_ids)

        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale
        eff_cfg = FatBornAttnConfig(
            mode="pure_ar", window_size=self.window_size, eps=self.eps, use_triton=self.use_triton_attn
        )
        o_re, o_im = fat_born_attn(
            (q_re, q_im), (k_re, k_im), (v_re, v_im),
            doc_ids=doc_ids, vac_floor=self._effective_vac_floor(), cfg=eff_cfg,
        )

        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

        ag = (
            2.0
            * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())
        ).unsqueeze(-1).to(x_ri.dtype)
        o_re_f = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        o_im_f = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        x = x + self.out_proj(torch.cat((o_re_f, o_im_f), dim=-1))

        if self.compact_wy is not None:
            x = self.compact_wy(x, doc_ids=doc_ids)
        x = self.entangler(x)
        return x + self.mlp(x)


@dataclass(frozen=True)
class Wave100WideQuantumConfig:
    """Master configuration for `Wave100WideQuantumGPT` (`Wave 100` / `Plan 120`)."""

    complex_dim: int = 512
    num_layers: int = 12
    num_heads: int = 8
    ve_num_phases: int = WAVE100_VE_PHASES_256
    bipartite_mat_dim: int = WAVE100_BIPARTITE_MAT_16
    num_ve_banks: int = WAVE96_V75_VE_BANKS
    window_size: int = WAVE96_V75_WINDOW_SIZE
    max_seq_len: int = WAVE100_DEFAULT_MAX_SEQ_LEN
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


class Wave100WideQuantumGPT(nn.Module):
    """Pure-quantum Wave 100 AR model supporting `d_c in {512, 768, 1024}`, `VE-256`, & `32x32` bipartite."""

    def __init__(self, cfg: Wave100WideQuantumConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.window_schedule = _v75_window_schedule(cfg.num_layers, cfg.window_size, "hybrid_3_1")
        self.compact_wy_layers = resolve_wave100_compact_wy_layers(cfg.num_layers)

        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=cfg.complex_dim,
            mode=Wave99ReadInMode.LIFTED_512_STIEFEL,
            vocab_size=cfg.vocab_size,
            valid_vocab_size=cfg.valid_vocab_size,
            bfloat16_weights=cfg.bfloat16_weights,
        )
        eff_ve_ph = min(int(cfg.ve_num_phases), int(cfg.complex_dim))
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    cfg.complex_dim,
                    num_phases=eff_ve_ph,
                    vocab_size=cfg.vocab_size,
                    bfloat16_weights=cfg.bfloat16_weights,
                )
                for _ in range(cfg.num_ve_banks)
            ]
        )
        self.rope = Wave96ComplexRoPE(cfg.head_dim, max_seq_len=cfg.max_seq_len, base=FAT_QUANTUM_ROPE_BASE)
        self.psi0_highway = Wave96Psi0Highway(cfg.complex_dim, cfg.num_layers, eps=cfg.eps)
        self.skip_weights = nn.Parameter(torch.full((cfg.num_layers // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32))

        wy_set = set(self.compact_wy_layers)
        self.blocks = nn.ModuleList(
            [
                Wave100QuantumBlock(
                    Wave100BlockSpec(
                        complex_dim=cfg.complex_dim,
                        num_heads=cfg.num_heads,
                        window_size=self.window_schedule[idx_l],
                        bipartite_mat_dim=cfg.bipartite_mat_dim,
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
                mode=Wave98ReadoutMode.SINGLE_FOCK_P4,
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
        ve_params = sum(p.numel() for p in self.ve_banks.parameters())
        readin = sum(p.numel() for p in self.read_in.parameters())
        readout = sum(p.numel() for p in self.readout.parameters())
        return {
            "total_params": int(total),
            "trunk_params": int(trunk),
            "ve_params": int(ve_params),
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
            "bipartite_mat_dim": float(self.blocks[0].entangler.mat_dim),
            "bipartite_num_heads": float(self.blocks[0].entangler.num_mat_heads),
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


def partition_wave100_parameters(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    """Deterministically partition 100% of trainable params, routing Stiefel/unitary lifts to `StiefelMuon`."""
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
        raise RuntimeError(f"Wave100 parameter partition missed {len(all_ids - assigned)} parameters.")
    return {
        "complex_unitary_pairs": tuple(c_unit),
        "complex_free_pairs": tuple(c_free),
        "real_muon_matrices": tuple(r_muon),
        "phase_params": tuple(phases),
        "head_params": tuple(heads),
        "povm_params": tuple(povms),
        "scalar_params": tuple(scalars),
    }


def build_wave100_optimizers(
    model: Wave100WideQuantumGPT,
    opt_cfg: Wave96OptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(Wave96CompiledBatchedStiefelMuon, fused AdamW)` with Parseval width LR scaling `sqrt(512/d_c)`."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    width_scale = math.sqrt(float(WAVE100_BASE_WIDTH_REF) / float(max(WAVE100_BASE_WIDTH_REF, model.cfg.complex_dim)))
    eff_muon_lr = float(cfg.muon_lr) * width_scale
    eff_head_lr = float(cfg.head_lr) * width_scale
    part = partition_wave100_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    if part["complex_free_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_free_pairs"]),
                "lr": eff_muon_lr,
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
                "lr": eff_muon_lr,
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
                "lr": eff_muon_lr,
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": False,
                "use_compile": cfg.use_compile,
            }
        )

    adam_groups: list[dict[str, Any]] = []
    for key, lr_val in (
        ("phase_params", cfg.phase_lr),
        ("head_params", eff_head_lr),
        ("povm_params", cfg.povm_lr),
        ("scalar_params", cfg.scalar_lr),
    ):
        if part[key]:
            adam_groups.append({"params": list(part[key]), "lr": lr_val, "weight_decay": 0.0})

    muon_opt = Wave96CompiledBatchedStiefelMuon(muon_groups, lr=eff_muon_lr, use_compile=cfg.use_compile)
    use_fused = any(p.is_cuda for g in adam_groups for p in g["params"])
    adam_opt = torch.optim.AdamW(
        adam_groups,
        lr=eff_head_lr,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=use_fused,
    )
    return muon_opt, adam_opt


__all__ = [
    "WAVE100_BASE_WIDTH_REF",
    "WAVE100_BIPARTITE_MAT_16",
    "WAVE100_BIPARTITE_MAT_32",
    "WAVE100_COMPACT_WY_8L",
    "WAVE100_COMPACT_WY_12L",
    "WAVE100_DEFAULT_MAX_SEQ_LEN",
    "WAVE100_HEAD_DIM_FIXED",
    "WAVE100_READIN_PHASES",
    "WAVE100_VE_PHASES_256",
    "Wave100BlockSpec",
    "Wave100QuantumBlock",
    "Wave100WideQuantumConfig",
    "Wave100WideQuantumGPT",
    "build_wave100_optimizers",
    "partition_wave100_parameters",
    "resolve_wave100_bipartite_layout",
    "resolve_wave100_compact_wy_layers",
]
