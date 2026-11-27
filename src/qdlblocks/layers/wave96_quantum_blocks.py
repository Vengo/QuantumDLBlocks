r"""Tensor-Core-Native Quantum Building Blocks (`Wave 96` / `EXPERIMENT_PLAN_116.md`).

When to Use This Building Block:
- Compose these clean, flag-free (Rule 6), `bfloat16`-native, `0`-`complex64`, `0`-forbidden-op
  (`0` `exp`/`exp2`/`softmax`/`tanh`/`sigmoid`/`relu`/`softplus`/`clamp_min`) primitives into
  high-MFU (`>= 50%` BF16 MFU) quantum language models (`Wave96QuantumSpeedrunGPT`):
  1. `Wave96KroneckerInt8ReadIn`: Exact `k = 4`-qubit Kronecker `int8` $S^1$ equatorial phase
     read-in (`INT8_DELTA == 0.0` via `Int8EquatorialPhaseTable` & `_KroneckerPhaseLiftStrategy`)
     plus `<BOS>`-isolated rational bigram smear.
  2. `Wave96BornGatedComplexMLP`: Packed complex GEMMs `(4*d_hidden, 2*d_c)` and
     `(2*d_c, 2*d_hidden)` gated strictly by Born modulus-squared intensity
     `(|z_gate|^2 / (1 + |z_gate|^2)) * z_up`, obeying exact $U(1)$ phase equivariance
     $f(e^{i\theta}\psi) = e^{i\theta}f(\psi)$ with `0` `relu`.
  3. `Wave96BipartiteMatrixEntangler`: Genuine 2-party matrix state $\Psi \in \mathbb{C}^{d \times d}$
     (`16x16` multi-head `H_mat = 2` default, or `32x32` `H_mat = 1`) via 2 fat `torch.bmm` GEMMs
     for $(U_A \otimes U_B)\Psi = U_A \Psi U_B^\top$, exact Partial-SWAP, controlled phase $e^{i\Phi_{ab}}$,
     and optional 2-GEMM Matrix McWeeny purification; includes eval-only $\rho_A = \Psi\Psi^\dagger$
     purity & von Neumann entropy inspection with `0` training penalty.
  4. `Wave96ChunkwiseCompactWYHouseholder`: Non-commutative ($U_1 U_2 \neq U_2 U_1$) DeltaNet-style
     chunkwise Compact-WY Block Householder ($Q_c = I + V_c T_c V_c^H$) using a 5-step nilpotent
     `torch.bmm` triangular inverse (`0` Dynamo graph breaks, `100%` `FlopCounterMode` FLOPs),
     strict `<BOS>` intra-chunk/inter-chunk isolation, and KV-cache carry state updates.
  5. `Wave96Psi0Highway`, `Wave96Int8PhaseVEBank` (`128`-phase), `Wave96ComplexRoPE`, and
     `Wave96QuantumBlock`: Composing `PackedComplexQKVLinear`, `PackedComplexLinear`, and
     `qdlblocks::fat_born_attn_fwd` (`0` Dynamo breaks).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96`):
- Restores genuine quantum mechanical structure across all three classical shortcuts introduced in
  Wave 95 (`FatRationalChannelMLP`, `FatBlockUnitaryEntangler`, flat lift, no non-commutativity)
  while preserving Tensor-Core saturation (`>= 50%` BF16 MFU on `RTX 5060 Ti`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..benchmarks.entanglement_impurity_auditor import compute_marginal_purity_and_entropy
from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, FatBornAttnMode, fat_born_attn
from ..kernels.wave96_sparse_bd_attn_custom_op import wave96_sparse_bd_attn
from .fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    FAT_QUANTUM_UNIFORM_SQRT3,
    FatComplexRoPE,
    FatLoopStepPhaseConditioner,
    FatSU2GeodesicInjector,
    FatTimestepPhaseConditioner,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    _init_complex_unitary_pair,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from .qubit_phase_lift import Int8EquatorialPhaseTable, QubitPhaseLiftConfig, _KroneckerPhaseLiftStrategy

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_VALID_VOCAB_SIZE: int = 50_257
WAVE96_PADDED_VOCAB_SIZE: int = 50_304
WAVE96_BOS_TOKEN_ID: int = 50_256
WAVE96_KRONECKER_QUBITS: int = 4
WAVE96_READIN_PHASE_COLS: int = 128
WAVE96_MLP_EXPANSION_MULT: float = 4.0
WAVE96_BIPARTITE_MAT_DIM: int = 16
WAVE96_BIPARTITE_PSWAP_INIT: float = 0.35
WAVE96_BIPARTITE_GATE_INIT: float = 0.25
WAVE96_BIPARTITE_CTRL_PHI_STD: float = 0.20
WAVE96_COMPACT_WY_CHUNK_SIZE: int = 32
WAVE96_COMPACT_WY_HEAD_DIM: int = 64
WAVE96_COMPACT_WY_THETA_INIT: float = 0.50
WAVE96_V75_VE_PHASES: int = 128
WAVE96_PSI0_HIGHWAY_THETA_INIT: float = 0.08
WAVE96_PSI0_HIGHWAY_MAX_THETA: float = 0.25
WAVE96_SMEAR_INIT: float = -2.0
WAVE96_VAC_RAW_INIT: float = 0.25
WAVE96_VAC_SCALE: float = 0.20
WAVE96_XSA_RAW_INIT: float = 0.0
WAVE96_MAX_AUDIT_TOKENS: int = 32


@dataclass(frozen=True)
class Wave96ReadInConfig:
    """Configuration for `Wave96KroneckerInt8ReadIn` (`<= 8` fields, Rule 2)."""

    d_c: int = 512
    vocab_size: int = WAVE96_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE
    qubits_per_register: int = WAVE96_KRONECKER_QUBITS
    num_phase_cols: int = WAVE96_READIN_PHASE_COLS
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    smear_init: float = WAVE96_SMEAR_INIT
    eps: float = FAT_QUANTUM_NORM_EPS


@dataclass(frozen=True)
class Wave96BipartiteConfig:
    """Configuration for `Wave96BipartiteMatrixEntangler` (`<= 8` fields, Rule 2)."""

    d_c: int = 512
    mat_dim: int = WAVE96_BIPARTITE_MAT_DIM
    num_mat_heads: int = 2
    use_mcweeny: bool = False
    pswap_init: float = WAVE96_BIPARTITE_PSWAP_INIT
    gate_init: float = WAVE96_BIPARTITE_GATE_INIT
    eps: float = FAT_QUANTUM_NORM_EPS
    bfloat16_weights: bool = True


@dataclass(frozen=True)
class Wave96BlockConfig:
    """Configuration for `Wave96QuantumBlock` (`<= 8` fields, Rule 2)."""

    complex_dim: int = 512
    num_heads: int = 8
    window_size: int = 256
    mlp_expansion: float = WAVE96_MLP_EXPANSION_MULT
    bipartite_dim: int = WAVE96_BIPARTITE_MAT_DIM
    use_mcweeny: bool = False
    use_compact_wy: bool = False
    bfloat16_weights: bool = True


def _complex_head_unit_norm(
    z_re: Tensor,
    z_im: Tensor,
    eps: float = FAT_QUANTUM_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Normalize `(..., d)` split complex vectors to unit L2 norm (`0` forbidden ops)."""
    nsq = z_re.float().square().sum(dim=-1, keepdim=True) + z_im.float().square().sum(dim=-1, keepdim=True)
    inv_n = torch.rsqrt(nsq + float(eps))
    return (z_re.float() * inv_n).to(z_re.dtype), (z_im.float() * inv_n).to(z_im.dtype)


def _resolve_kronecker_layout(d_c: int, qubits_per_register: int) -> tuple[int, int, int, int]:
    """Resolve `(qubits_per_reg, subspace_dim, num_registers, phase_cols)` for `d_c`."""
    k = int(qubits_per_register)
    d_sub = 1 << k
    if k in (2, 4) and d_c % d_sub == 0:
        n_reg = d_c // d_sub
        return k, d_sub, n_reg, n_reg * k
    if d_c % 16 == 0:
        n_reg = d_c // 16
        return 4, 16, n_reg, n_reg * 4
    if d_c % 4 == 0:
        n_reg = d_c // 4
        return 2, 4, n_reg, n_reg * 2
    raise ValueError(f"d_c ({d_c}) must be divisible by 4 or 16 for Kronecker phase read-in.")


class Wave96ComplexRoPE(FatComplexRoPE):
    """Complex RoPE supporting arbitrary 2D `(B, L_total)` `pos_offsets` for sparse BD (`Wave 96`)."""

    def get_cos_sin_by_positions(self, pos_offsets: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Gather `(cos, sin)` shaped `(B, 1, L_total, d_h)` at integer positions `pos_offsets`."""
        cos_src = self.cos_bf16 if dtype == torch.bfloat16 else self.cos_f32
        sin_src = self.sin_bf16 if dtype == torch.bfloat16 else self.sin_f32
        pos_safe = torch.minimum(
            torch.maximum(pos_offsets.long(), pos_offsets.new_zeros((), dtype=torch.int64)),
            pos_offsets.new_full((), self.max_seq_len - 1, dtype=torch.int64),
        )
        c_t = F.embedding(pos_safe, cos_src)
        s_t = F.embedding(pos_safe, sin_src)
        if c_t.dtype != dtype:
            c_t = c_t.to(dtype)
            s_t = s_t.to(dtype)
        return c_t.unsqueeze(1), s_t.unsqueeze(1)


class Wave96KroneckerInt8ReadIn(nn.Module):
    """Exact `k`-qubit Kronecker `int8` $S^1$ phase read-in + `<BOS>`-safe rational bigram smear."""

    def __init__(
        self,
        cfg_or_dc: Wave96ReadInConfig | int,
        vocab_size: int = WAVE96_PADDED_VOCAB_SIZE,
        bos_token_id: int = WAVE96_BOS_TOKEN_ID,
    ) -> None:
        super().__init__()
        if isinstance(cfg_or_dc, Wave96ReadInConfig):
            cfg = cfg_or_dc
        else:
            cfg = Wave96ReadInConfig(d_c=int(cfg_or_dc), vocab_size=int(vocab_size), bos_token_id=int(bos_token_id))
        self.cfg = cfg
        self.complex_dim = int(cfg.d_c)
        self.vocab_size = int(cfg.vocab_size)
        self.bos_token_id = int(cfg.bos_token_id)
        self.eps = float(cfg.eps)

        eff_k, d_sub, n_reg, n_phases = _resolve_kronecker_layout(self.complex_dim, cfg.qubits_per_register)
        self.qubits_per_register = eff_k
        self.subspace_dim = d_sub
        self.num_registers = n_reg
        self.num_phases = n_phases

        self.phase_table = Int8EquatorialPhaseTable(vocab_size=self.vocab_size, num_phases=self.num_phases)
        lift_cfg = QubitPhaseLiftConfig(
            vocab_size=self.vocab_size,
            valid_vocab_size=min(int(cfg.valid_vocab_size), self.vocab_size),
            num_phases=self.num_phases,
            num_registers=self.num_registers,
            qubits_per_register=self.qubits_per_register,
            subspace_dim=self.subspace_dim,
            lift_mode="kronecker",
            bigram_smear_init=0.0,
            bos_token_id=self.bos_token_id,
        )
        self.kronecker = _KroneckerPhaseLiftStrategy(lift_cfg)
        self.smear_gate_raw = nn.Parameter(torch.tensor(float(cfg.smear_init), dtype=torch.float32))

    def compute_raw_ket(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Compute raw pre-smear `(psi_re, psi_im)` shaped `(B, T, d_c)` in `float32`."""
        bsz, seq_t = idx.shape
        phi_ste = self.phase_table(idx)
        psi_re_f, psi_im_f = self.kronecker._compute_raw_kronecker_fp32(phi_ste)
        return psi_re_f.reshape(bsz, seq_t, self.complex_dim), psi_im_f.reshape(bsz, seq_t, self.complex_dim)

    def forward(
        self,
        idx: Tensor,
        apply_smear: bool = True,
        doc_ids: Tensor | None = None,
    ) -> Tensor:
        """Lift `(B, T)` tokens to unit-RMS `(B, T, 2*d_c)` split-`(re, im)` `bfloat16` states."""
        bsz, seq_t = idx.shape
        out_dt = (
            torch.bfloat16
            if (idx.is_cuda and (torch.is_autocast_enabled() or self.smear_gate_raw.is_cuda))
            else torch.float32
        )
        psi_re, psi_im = self.compute_raw_ket(idx)

        if apply_smear and seq_t > 1:
            g_raw = self.smear_gate_raw.float()
            g_rat = g_raw * torch.rsqrt(1.0 + g_raw * g_raw)
            prev_re = torch.cat((psi_re.new_zeros((bsz, 1, self.complex_dim)), psi_re[:, :-1]), dim=1)
            prev_im = torch.cat((psi_im.new_zeros((bsz, 1, self.complex_dim)), psi_im[:, :-1]), dim=1)
            keep = idx != self.bos_token_id
            if doc_ids is not None:
                same_doc = torch.ones_like(keep)
                same_doc[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
                keep = keep & same_doc
            keep[:, 0] = False
            mask_3d = keep.unsqueeze(-1)
            psi_re = psi_re + g_rat * torch.where(mask_3d, prev_re, prev_re.new_zeros(()))
            psi_im = psi_im + g_rat * torch.where(mask_3d, prev_im, prev_im.new_zeros(()))

        x_ri = torch.cat((psi_re, psi_im), dim=-1).to(dtype=out_dt)
        return complex_rms_norm(x_ri, eps=self.eps)

    def materialize_int8_vocab_basis(self, dtype: torch.dtype) -> Tensor:
        """Materialize lossless `int8` Kronecker ket basis `(vocab_size, 2*d_c)` for tied readout."""
        phi_all = self.phase_table.phase_fp32
        q = ((torch.round(phi_all * (128.0 / math.pi)).to(torch.int64) + 128) & 255) - 128
        phi_q = q.to(torch.float32) * (math.pi / 128.0)
        phi_ste = phi_q.detach() + (phi_all - phi_all.detach())
        psi_re_f, psi_im_f = self.kronecker._compute_raw_kronecker_fp32(phi_ste)
        scale = self.kronecker.flat_scale
        v_sz = phi_all.size(0)
        re_flat = (psi_re_f.reshape(v_sz, self.complex_dim) * scale).to(dtype=dtype)
        im_flat = (psi_im_f.reshape(v_sz, self.complex_dim) * scale).to(dtype=dtype)
        return torch.cat((re_flat, im_flat), dim=-1)


class Wave96BornGatedComplexMLP(nn.Module):
    """Exact $U(1)$-equivariant Born-intensity gated complex MLP (`0` `relu`, `2` fat GEMMs)."""

    def __init__(
        self,
        d_c: int,
        mlp_expansion: float = WAVE96_MLP_EXPANSION_MULT,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        raw_hid = max(16, int(round(float(d_c) * float(mlp_expansion))))
        self.hidden_dim = ((raw_hid + 127) // 128) * 128 if self.complex_dim >= 128 else raw_hid
        self.eps = float(eps)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        std_in = 0.5 / math.sqrt(float(max(1, self.complex_dim)))
        bound_in = FAT_QUANTUM_UNIFORM_SQRT3 * std_in
        std_out = 0.5 / math.sqrt(float(max(1, self.hidden_dim)))
        bound_out = FAT_QUANTUM_UNIFORM_SQRT3 * std_out

        self.w_up_re = nn.Parameter(torch.empty((self.hidden_dim, self.complex_dim)).uniform_(-bound_in, bound_in).to(w_dt))
        self.w_up_im = nn.Parameter(torch.empty((self.hidden_dim, self.complex_dim)).uniform_(-bound_in, bound_in).to(w_dt))
        self.w_gate_re = nn.Parameter(torch.empty((self.hidden_dim, self.complex_dim)).uniform_(-bound_in, bound_in).to(w_dt))
        self.w_gate_im = nn.Parameter(torch.empty((self.hidden_dim, self.complex_dim)).uniform_(-bound_in, bound_in).to(w_dt))
        self.w_down_re = nn.Parameter(torch.empty((self.complex_dim, self.hidden_dim)).uniform_(-bound_out, bound_out).to(w_dt))
        self.w_down_im = nn.Parameter(torch.empty((self.complex_dim, self.hidden_dim)).uniform_(-bound_out, bound_out).to(w_dt))

    def forward(self, x_ri: Tensor) -> Tensor:
        """Execute stacked complex `up+gate` GEMM, Born-intensity gate, and `down` GEMM (`0` `relu`)."""
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h = complex_rms_norm(x_ri, eps=self.eps)
        if h.dtype != dt:
            h = h.to(dt)

        wur = self.w_up_re if self.w_up_re.dtype == dt else self.w_up_re.to(dt)
        wui = self.w_up_im if self.w_up_im.dtype == dt else self.w_up_im.to(dt)
        wgr = self.w_gate_re if self.w_gate_re.dtype == dt else self.w_gate_re.to(dt)
        wgi = self.w_gate_im if self.w_gate_im.dtype == dt else self.w_gate_im.to(dt)
        wdr = self.w_down_re if self.w_down_re.dtype == dt else self.w_down_re.to(dt)
        wdi = self.w_down_im if self.w_down_im.dtype == dt else self.w_down_im.to(dt)

        w_up_blk = torch.cat((torch.cat((wur, -wui), dim=1), torch.cat((wui, wur), dim=1)), dim=0)
        w_gt_blk = torch.cat((torch.cat((wgr, -wgi), dim=1), torch.cat((wgi, wgr), dim=1)), dim=0)
        w_ug_blk = torch.cat((w_up_blk, w_gt_blk), dim=0)

        z_ug = F.linear(h, w_ug_blk)
        u_r, u_i, g_r, g_i = z_ug.chunk(4, dim=-1)

        acc_dt = torch.float64 if x_ri.dtype == torch.float64 else torch.float32
        s = g_r.to(acc_dt).square() + g_i.to(acc_dt).square()
        gamma = s / (1.0 + s)
        y_ri = torch.cat(((gamma * u_r.to(acc_dt)).to(dt), (gamma * u_i.to(acc_dt)).to(dt)), dim=-1)

        w_dn_blk = torch.cat((torch.cat((wdr, -wdi), dim=1), torch.cat((wdi, wdr), dim=1)), dim=0)
        return F.linear(y_ri, w_dn_blk).to(dtype=x_ri.dtype)


def _resolve_bipartite_dims(d_c: int, preferred_dim: int | None = None) -> tuple[int, int]:
    """Resolve `(mat_dim, num_mat_heads)` cleanly dividing `d_c` when no projection is requested."""
    if preferred_dim is not None and d_c % (preferred_dim * preferred_dim) == 0:
        return int(preferred_dim), int(d_c) // (int(preferred_dim) * int(preferred_dim))
    for cand in (16, 8, 4, 2):
        if d_c % (cand * cand) == 0:
            return cand, d_c // (cand * cand)
    raise ValueError(f"d_c ({d_c}) must be divisible by d^2 for d in (16, 8, 4, 2) or use explicit projection.")


class Wave96BipartiteMatrixEntangler(nn.Module):
    """Genuine bipartite tensor-product matrix state `Psi in C^{d x d}` entangler (`0` train penalty)."""

    def __init__(
        self,
        cfg_or_dc: Wave96BipartiteConfig | int,
        use_mcweeny: bool = False,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(cfg_or_dc, Wave96BipartiteConfig):
            cfg = cfg_or_dc
        else:
            d_c_int = int(cfg_or_dc)
            m_dim, h_mat = _resolve_bipartite_dims(d_c_int)
            cfg = Wave96BipartiteConfig(
                d_c=d_c_int,
                mat_dim=m_dim,
                num_mat_heads=h_mat,
                use_mcweeny=bool(use_mcweeny),
                bfloat16_weights=bool(bfloat16_weights),
            )
        self.cfg = cfg
        self.complex_dim = int(cfg.d_c)
        self.mat_dim = int(cfg.mat_dim)
        self.num_mat_heads = int(cfg.num_mat_heads)
        self.flat_mat_dim = self.num_mat_heads * self.mat_dim * self.mat_dim
        self.use_mcweeny = bool(cfg.use_mcweeny)
        self.eps = float(cfg.eps)
        w_dt = torch.bfloat16 if cfg.bfloat16_weights else torch.float32

        if self.flat_mat_dim != self.complex_dim:
            self.in_proj: PackedComplexLinear | None = PackedComplexLinear(
                self.complex_dim, self.flat_mat_dim, zero_init=False, bfloat16_weights=cfg.bfloat16_weights
            )
            self.out_proj: PackedComplexLinear | None = PackedComplexLinear(
                self.flat_mat_dim, self.complex_dim, zero_init=False, bfloat16_weights=cfg.bfloat16_weights
            )
        else:
            self.in_proj = None
            self.out_proj = None

        ua_r_list, ua_i_list, ub_r_list, ub_i_list = [], [], [], []
        for _ in range(self.num_mat_heads):
            ar, ai = _init_complex_unitary_pair(self.mat_dim, self.mat_dim, scale=1.0)
            br, bi = _init_complex_unitary_pair(self.mat_dim, self.mat_dim, scale=1.0)
            ua_r_list.append(ar)
            ua_i_list.append(ai)
            ub_r_list.append(br)
            ub_i_list.append(bi)

        self.u_a_re = nn.Parameter(torch.stack(ua_r_list, dim=0).to(w_dt))
        self.u_a_im = nn.Parameter(torch.stack(ua_i_list, dim=0).to(w_dt))
        self.u_b_re = nn.Parameter(torch.stack(ub_r_list, dim=0).to(w_dt))
        self.u_b_im = nn.Parameter(torch.stack(ub_i_list, dim=0).to(w_dt))
        self.pswap_theta = nn.Parameter(torch.full((self.num_mat_heads,), float(cfg.pswap_init), dtype=torch.float32))
        self.ctrl_phi = nn.Parameter(
            torch.empty((self.num_mat_heads, self.mat_dim, self.mat_dim), dtype=torch.float32).uniform_(
                -WAVE96_BIPARTITE_CTRL_PHI_STD, WAVE96_BIPARTITE_CTRL_PHI_STD
            )
        )
        self.gate_raw = nn.Parameter(torch.tensor(float(cfg.gate_init), dtype=torch.float32))
        self._eval_last_pre_psi: tuple[Tensor, Tensor] | None = None
        self._eval_last_post_psi: tuple[Tensor, Tensor] | None = None

    def _apply_local_unitaries(self, psi_re: Tensor, psi_im: Tensor, dt: torch.dtype) -> tuple[Tensor, Tensor]:
        """Compute `(U_A x U_B) Psi = U_A Psi U_B^T` in 2 fat Tensor-Core `torch.bmm` calls."""
        h_mat, n_tok, d, _ = psi_re.shape
        uar = self.u_a_re if self.u_a_re.dtype == dt else self.u_a_re.to(dt)
        uai = self.u_a_im if self.u_a_im.dtype == dt else self.u_a_im.to(dt)
        ubr = self.u_b_re if self.u_b_re.dtype == dt else self.u_b_re.to(dt)
        ubi = self.u_b_im if self.u_b_im.dtype == dt else self.u_b_im.to(dt)

        ua_blk = torch.cat((torch.cat((uar, -uai), dim=2), torch.cat((uai, uar), dim=2)), dim=1)
        pr_l = psi_re.permute(0, 2, 1, 3).reshape(h_mat, d, n_tok * d)
        pi_l = psi_im.permute(0, 2, 1, 3).reshape(h_mat, d, n_tok * d)
        tmp_l = torch.bmm(ua_blk, torch.cat((pr_l, pi_l), dim=1))
        tr_l, ti_l = tmp_l.chunk(2, dim=1)
        tr = tr_l.view(h_mat, d, n_tok, d).permute(0, 2, 1, 3)
        ti = ti_l.view(h_mat, d, n_tok, d).permute(0, 2, 1, 3)

        ubr_t = ubr.transpose(-1, -2)
        ubi_t = ubi.transpose(-1, -2)
        ub_blk = torch.cat((torch.cat((ubr_t, -ubi_t), dim=1), torch.cat((ubi_t, ubr_t), dim=1)), dim=2)
        t_cat = torch.cat((tr.reshape(h_mat, n_tok * d, d), ti.reshape(h_mat, n_tok * d, d)), dim=-1)
        out_cat = torch.bmm(t_cat, ub_blk)
        r1, i1 = out_cat.chunk(2, dim=-1)
        return r1.view(h_mat, n_tok, d, d), i1.view(h_mat, n_tok, d, d)

    def _mcweeny_purify(self, psi_re: Tensor, psi_im: Tensor) -> tuple[Tensor, Tensor]:
        """Apply 2-GEMM Matrix McWeeny purification `Psi <- 3 Psi G - 2 Psi G^2` (`G = Psi^H Psi`)."""
        h_mat, n_tok, d, _ = psi_re.shape
        dt = psi_re.dtype
        pr = psi_re.reshape(h_mat * n_tok, d, d)
        pi = psi_im.reshape(h_mat * n_tok, d, d)
        pr_t = pr.transpose(-1, -2)
        pi_t = pi.transpose(-1, -2)
        gr = torch.bmm(pr_t, pr) + torch.bmm(pi_t, pi)
        gi = torch.bmm(pr_t, pi) - torch.bmm(pi_t, pr)
        g2r = torch.bmm(gr, gr) - torch.bmm(gi, gi)
        g2i = torch.bmm(gr, gi) + torch.bmm(gi, gr)
        lin_r = (3.0 * gr.float() - 2.0 * g2r.float()).to(dt)
        lin_i = (3.0 * gi.float() - 2.0 * g2i.float()).to(dt)
        mr = torch.bmm(pr, lin_r) - torch.bmm(pi, lin_i)
        mi = torch.bmm(pr, lin_i) + torch.bmm(pi, lin_r)
        nsq = mr.float().square().sum(dim=(-2, -1), keepdim=True) + mi.float().square().sum(dim=(-2, -1), keepdim=True)
        inv_n = torch.rsqrt(nsq + self.eps)
        return (mr.float() * inv_n).to(dt).view(h_mat, n_tok, d, d), (mi.float() * inv_n).to(dt).view(h_mat, n_tok, d, d)

    def forward(self, x_ri: Tensor) -> Tensor:
        """Entangle bipartite `(d x d)` matrix state and add algebraic residual (`0` train penalty)."""
        bsz, seq_t, _ = x_ri.shape
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h_ri = complex_rms_norm(x_ri, eps=self.eps)
        if h_ri.dtype != dt:
            h_ri = h_ri.to(dt)
        if self.in_proj is not None:
            h_ri = self.in_proj(h_ri)

        n_tok = bsz * seq_t
        h_re, h_im = h_ri.reshape(n_tok, 2 * self.flat_mat_dim).chunk(2, dim=-1)
        psi_re = h_re.view(n_tok, self.num_mat_heads, self.mat_dim, self.mat_dim).transpose(0, 1).contiguous()
        psi_im = h_im.view(n_tok, self.num_mat_heads, self.mat_dim, self.mat_dim).transpose(0, 1).contiguous()

        nsq = psi_re.float().square().sum(dim=(-2, -1), keepdim=True) + psi_im.float().square().sum(dim=(-2, -1), keepdim=True)
        inv_n = torch.rsqrt(nsq + self.eps)
        pr0 = (psi_re.float() * inv_n).to(dt)
        pi0 = (psi_im.float() * inv_n).to(dt)

        r1, i1 = self._apply_local_unitaries(pr0, pi0, dt)

        c_ps = torch.cos(self.pswap_theta.float()).view(self.num_mat_heads, 1, 1, 1)
        s_ps = torch.sin(self.pswap_theta.float()).view(self.num_mat_heads, 1, 1, 1)
        r2_f = c_ps * r1.float() - s_ps * i1.float().transpose(-1, -2)
        i2_f = c_ps * i1.float() + s_ps * r1.float().transpose(-1, -2)

        c_cp = torch.cos(self.ctrl_phi.float()).unsqueeze(1)
        s_cp = torch.sin(self.ctrl_phi.float()).unsqueeze(1)
        r3 = (c_cp * r2_f - s_cp * i2_f).to(dt)
        i3 = (c_cp * i2_f + s_cp * r2_f).to(dt)

        if self.use_mcweeny:
            r4, i4 = self._mcweeny_purify(r3, i3)
            out_r, out_i = r4, i4
        else:
            r4, i4 = None, None
            out_r, out_i = r3, i3

        if not self.training and not torch.compiler.is_compiling():
            n_keep = min(n_tok, WAVE96_MAX_AUDIT_TOKENS)
            self._eval_last_pre_psi = (r3[:, :n_keep].detach(), i3[:, :n_keep].detach())
            self._eval_last_post_psi = (r4[:, :n_keep].detach(), i4[:, :n_keep].detach()) if (r4 is not None and i4 is not None) else None

        out_r_bt = out_r.transpose(0, 1).reshape(bsz, seq_t, self.flat_mat_dim)
        out_i_bt = out_i.transpose(0, 1).reshape(bsz, seq_t, self.flat_mat_dim)
        psi_out_ri = torch.cat((out_r_bt, out_i_bt), dim=-1)
        if self.out_proj is not None:
            psi_out_ri = self.out_proj(psi_out_ri)

        g_raw = self.gate_raw.float()
        gate = (g_raw * g_raw / (1.0 + g_raw * g_raw)).to(dtype=x_ri.dtype)
        return x_ri + gate * psi_out_ri.to(dtype=x_ri.dtype)

    @torch.no_grad()
    def audit_bipartite_rho_a(self, x_ri: Tensor | None = None) -> dict[str, float]:
        """Eval-only exact `rho_A = Psi Psi^H` purity and von Neumann entropy diagnostics."""
        if x_ri is not None:
            was_train = self.training
            self.eval()
            _ = self.forward(x_ri)
            if was_train:
                self.train()
        if self._eval_last_pre_psi is None:
            raise RuntimeError("No bipartite matrix state cached; pass `x_ri` or run `forward()` in eval() mode.")
        pre_r, pre_i = self._eval_last_pre_psi
        purity_pre, entropy_pre = compute_marginal_purity_and_entropy(pre_r, pre_i)
        res: dict[str, float] = {
            "purity_a": float(purity_pre),
            "entropy_a": float(entropy_pre),
            "purity_pre_mcw": float(purity_pre),
            "entropy_pre_mcw": float(entropy_pre),
        }
        if self._eval_last_post_psi is not None:
            post_r, post_i = self._eval_last_post_psi
            purity_post, entropy_post = compute_marginal_purity_and_entropy(post_r, post_i)
            res["purity_post_mcw"] = float(purity_post)
            res["entropy_post_mcw"] = float(entropy_post)
        return res

    @torch.no_grad()
    def inspect_bipartite_rho_a(self, x_ri: Tensor | None = None) -> tuple[float, float]:
        """Return `(purity_a, vn_entropy_a)` from eval-only `rho_A = Psi Psi^H` (`T1-04` contract)."""
        stats = self.audit_bipartite_rho_a(x_ri)
        return stats["purity_a"], stats["entropy_a"]


def _complex_bmm_packed(a_re: Tensor, a_im: Tensor, b_re: Tensor, b_im: Tensor) -> tuple[Tensor, Tensor]:
    """Multiply batched complex matrices `(M, R, K) @ (M, K, C)` in 1 packed `torch.bmm`."""
    a_blk = torch.cat((torch.cat((a_re, -a_im), dim=-1), torch.cat((a_im, a_re), dim=-1)), dim=-2)
    b_cat = torch.cat((b_re, b_im), dim=-2)
    return torch.bmm(a_blk, b_cat).chunk(2, dim=-2)


def _nilpotent_tril_inverse_bmm(
    m_re: Tensor,
    m_im: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute `(I - M)^{-1}` for strictly lower-triangular `C x C` `M` via nilpotent `torch.bmm`."""
    n_batch = m_re.size(0)
    work_dt = m_re.dtype
    m_blk = torch.cat((torch.cat((m_re, -m_im), dim=-1), torch.cat((m_im, m_re), dim=-1)), dim=-2)
    eye_2c = torch.eye(2 * chunk_size, device=m_re.device, dtype=work_dt).unsqueeze(0).expand(n_batch, -1, -1)
    inv = eye_2c + m_blk
    p = m_blk
    n_sq = max(0, int(math.ceil(math.log2(max(2, chunk_size)))) - 1)
    for _ in range(n_sq):
        p = torch.bmm(p, p)
        inv = inv + torch.bmm(inv, p)
    return inv[:, :chunk_size, :chunk_size], inv[:, chunk_size:, :chunk_size]


class Wave96ChunkwiseCompactWYHouseholder(nn.Module):
    """Non-commutative DeltaNet-style Chunkwise Compact-WY Block Householder (`0` Dynamo breaks)."""

    def __init__(
        self,
        d_c: int = 512,
        head_dim: int = WAVE96_COMPACT_WY_HEAD_DIM,
        chunk_size: int = WAVE96_COMPACT_WY_CHUNK_SIZE,
        theta_init: float = WAVE96_COMPACT_WY_THETA_INIT,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        eff_hd = min(int(head_dim), self.complex_dim)
        if self.complex_dim % eff_hd != 0:
            eff_hd = math.gcd(self.complex_dim, int(head_dim))
        self.head_dim = eff_hd
        self.num_heads = self.complex_dim // self.head_dim
        self.chunk_size = int(chunk_size)
        self.eps = float(eps)

        self.proj_k = PackedComplexLinear(
            self.complex_dim, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights
        )
        self.alpha_gate_proj = nn.Linear(2 * self.complex_dim, self.num_heads, bias=False)
        std_g = 1.0 / math.sqrt(float(max(1, 2 * self.complex_dim)))
        bound_g = FAT_QUANTUM_UNIFORM_SQRT3 * std_g
        with torch.no_grad():
            self.alpha_gate_proj.weight.uniform_(-bound_g, bound_g)
        if bfloat16_weights:
            self.alpha_gate_proj.to(dtype=torch.bfloat16)
        self.theta_wy = nn.Parameter(torch.full((self.num_heads,), float(theta_init), dtype=torch.float32))

    def _compute_reflectors_and_tau(self, x_ri: Tensor, work_dt: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project unit reflector keys `(v_re, v_im)` and Cayley scalars `(tau_re, tau_im)`."""
        bsz, seq_t, _ = x_ri.shape
        h_h, d_h = self.num_heads, self.head_dim
        k_ri = self.proj_k(x_ri.to(work_dt))
        k_re, k_im = k_ri.chunk(2, dim=-1)
        k_re = k_re.view(bsz, seq_t, h_h, d_h).transpose(1, 2)
        k_im = k_im.view(bsz, seq_t, h_h, d_h).transpose(1, 2)
        v_re, v_im = _complex_head_unit_norm(k_re, k_im, eps=self.eps)

        g_in = x_ri.to(self.alpha_gate_proj.weight.dtype)
        g_raw = self.alpha_gate_proj(g_in).float()
        g_sq = g_raw.square()
        alpha = (self.theta_wy.float().view(1, 1, h_h) * (g_sq / (1.0 + g_sq))).transpose(1, 2)
        denom = 1.0 + alpha * alpha
        tau_re = ((-2.0 * alpha * alpha) / denom).to(work_dt)
        tau_im = ((-2.0 * alpha) / denom).to(work_dt)
        return v_re, v_im, tau_re, tau_im

    def _run_chunked_wy(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        v_re: Tensor,
        v_im: Tensor,
        tau_re: Tensor,
        tau_im: Tensor,
        doc_ids: Tensor,
        seed_state: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run causal chunkwise Compact-WY over `(B, H, T, d_h)`, returning `(y_re, y_im, s_re, s_im, doc_end)`."""
        bsz, h_h, seq_t, d_h = psi_re.shape
        work_dt = psi_re.dtype
        c_sz = self.chunk_size
        n_bh = bsz * h_h

        rem = seq_t % c_sz
        pad_len = (c_sz - rem) if rem != 0 else 0
        if pad_len > 0:
            psi_re = F.pad(psi_re, (0, 0, 0, pad_len))
            psi_im = F.pad(psi_im, (0, 0, 0, pad_len))
            v_re = F.pad(v_re, (0, 0, 0, pad_len))
            v_im = F.pad(v_im, (0, 0, 0, pad_len))
            tau_re = F.pad(tau_re, (0, pad_len))
            tau_im = F.pad(tau_im, (0, pad_len))
            doc_pad = torch.cat((doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)), dim=1)
        else:
            doc_pad = doc_ids

        t_pad = seq_t + pad_len
        n_blk = t_pad // c_sz
        p_r = psi_re.reshape(n_bh, n_blk, c_sz, d_h)
        p_i = psi_im.reshape(n_bh, n_blk, c_sz, d_h)
        v_r = v_re.reshape(n_bh, n_blk, c_sz, d_h)
        v_i = v_im.reshape(n_bh, n_blk, c_sz, d_h)
        tr_c = tau_re.reshape(n_bh, n_blk, c_sz)
        ti_c = tau_im.reshape(n_bh, n_blk, c_sz)
        doc_c = doc_pad.unsqueeze(1).expand(bsz, h_h, t_pad).reshape(n_bh, n_blk, c_sz)

        gram_re = torch.matmul(v_r, v_r.transpose(-1, -2)) + torch.matmul(v_i, v_i.transpose(-1, -2))
        gram_im = torch.matmul(v_r, v_i.transpose(-1, -2)) - torch.matmul(v_i, v_r.transpose(-1, -2))
        same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
        tril_strict = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=-1)
        tril_diag = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)
        triu_diag = torch.triu(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)

        l_mask = same_doc & tril_strict.unsqueeze(0).unsqueeze(0)
        l_re = torch.where(l_mask, gram_re, gram_re.new_zeros(()))
        l_im = torch.where(l_mask, gram_im, gram_im.new_zeros(()))

        m_re = (tr_c.unsqueeze(-1) * l_re - ti_c.unsqueeze(-1) * l_im).reshape(n_bh * n_blk, c_sz, c_sz)
        m_im = (tr_c.unsqueeze(-1) * l_im + ti_c.unsqueeze(-1) * l_re).reshape(n_bh * n_blk, c_sz, c_sz)
        inv_re, inv_im = _nilpotent_tril_inverse_bmm(m_re, m_im, c_sz)
        inv_re = inv_re.view(n_bh, n_blk, c_sz, c_sz)
        inv_im = inv_im.view(n_bh, n_blk, c_sz, c_sz)

        t_mask = same_doc & tril_diag.unsqueeze(0).unsqueeze(0)
        t_re = torch.where(t_mask, inv_re * tr_c.unsqueeze(-2) - inv_im * ti_c.unsqueeze(-2), inv_re.new_zeros(()))
        t_im = torch.where(t_mask, inv_re * ti_c.unsqueeze(-2) + inv_im * tr_c.unsqueeze(-2), inv_im.new_zeros(()))

        eye_d = torch.eye(d_h, device=psi_re.device, dtype=work_dt).view(1, 1, d_h, d_h).expand(n_bh, n_blk, -1, -1)
        end_m = (doc_c == doc_c[:, :, -1:]).to(work_dt).unsqueeze(-1)
        ve_r = (v_r * end_m).reshape(n_bh * n_blk, c_sz, d_h)
        ve_i = (v_i * end_m).reshape(n_bh * n_blk, c_sz, d_h)
        tc_r_f = t_re.reshape(n_bh * n_blk, c_sz, c_sz)
        tc_i_f = t_im.reshape(n_bh * n_blk, c_sz, c_sz)
        tvh_r, tvh_i = _complex_bmm_packed(tc_r_f, tc_i_f, ve_r, -ve_i)
        q_r_upd, q_i_upd = _complex_bmm_packed(ve_r.transpose(-1, -2), ve_i.transpose(-1, -2), tvh_r, tvh_i)
        q_r = eye_d + q_r_upd.view(n_bh, n_blk, d_h, d_h)
        q_i = q_i_upd.view(n_bh, n_blk, d_h, d_h)

        s_doc = doc_c[:, :, 0]
        e_doc = doc_c[:, :, -1]
        single = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1)

        # Parallel Hillis-Steele inclusive prefix scan over chunks (O(log2(n_blk)) steps, 0 token loops)
        sr_scan, si_scan, sd_scan, sg_scan = q_r, q_i, s_doc, single
        stride = 1
        while stride < n_blk:
            n_pair = n_blk - stride
            link = sg_scan[:, stride:] & (e_doc[:, :-stride] == sd_scan[:, stride:])
            pr_r, pr_i = _complex_bmm_packed(
                sr_scan[:, stride:].reshape(n_bh * n_pair, d_h, d_h),
                si_scan[:, stride:].reshape(n_bh * n_pair, d_h, d_h),
                sr_scan[:, :-stride].reshape(n_bh * n_pair, d_h, d_h),
                si_scan[:, :-stride].reshape(n_bh * n_pair, d_h, d_h),
            )
            link_4d = link.unsqueeze(-1).unsqueeze(-1)
            sr_scan = torch.cat((sr_scan[:, :stride], torch.where(link_4d, pr_r.view(n_bh, n_pair, d_h, d_h), sr_scan[:, stride:])), dim=1)
            si_scan = torch.cat((si_scan[:, :stride], torch.where(link_4d, pr_i.view(n_bh, n_pair, d_h, d_h), si_scan[:, stride:])), dim=1)
            sd_scan = torch.cat((sd_scan[:, :stride], sd_scan[:, :-stride]), dim=1)
            sg_scan = torch.cat((sg_scan[:, :stride], sg_scan[:, :-stride] & link), dim=1)
            stride *= 2

        if seed_state is not None:
            seed_r = seed_state[0].reshape(n_bh, 1, d_h, d_h).to(work_dt).expand(n_bh, n_blk, d_h, d_h)
            seed_i = seed_state[1].reshape(n_bh, 1, d_h, d_h).to(work_dt).expand(n_bh, n_blk, d_h, d_h)
            doc_prev0 = seed_state[2].unsqueeze(1).expand(bsz, h_h).reshape(n_bh)
            link_s = (sg_scan & (sd_scan == doc_prev0.unsqueeze(-1))).unsqueeze(-1).unsqueeze(-1)
            qs_r, qs_i = _complex_bmm_packed(
                sr_scan.reshape(n_bh * n_blk, d_h, d_h),
                si_scan.reshape(n_bh * n_blk, d_h, d_h),
                seed_r.reshape(n_bh * n_blk, d_h, d_h),
                seed_i.reshape(n_bh * n_blk, d_h, d_h),
            )
            s_out_r = torch.where(link_s, qs_r.view(n_bh, n_blk, d_h, d_h), sr_scan)
            s_out_i = torch.where(link_s, qs_i.view(n_bh, n_blk, d_h, d_h), si_scan)
        else:
            seed_r = eye_d[:, :1]
            seed_i = torch.zeros_like(seed_r)
            doc_prev0 = doc_c[:, 0, 0] - 1
            s_out_r, s_out_i = sr_scan, si_scan

        if n_blk > 1:
            s_in_r = torch.cat((seed_r[:, :1], s_out_r[:, :-1]), dim=1).reshape(n_bh * n_blk, d_h, d_h)
            s_in_i = torch.cat((seed_i[:, :1], s_out_i[:, :-1]), dim=1).reshape(n_bh * n_blk, d_h, d_h)
            prev_end = torch.cat((doc_prev0.unsqueeze(1), e_doc[:, :-1]), dim=1)
        else:
            s_in_r = seed_r[:, :1].reshape(n_bh * n_blk, d_h, d_h)
            s_in_i = seed_i[:, :1].reshape(n_bh * n_blk, d_h, d_h)
            prev_end = doc_prev0.unsqueeze(1)

        p_rf = p_r.reshape(n_bh * n_blk, c_sz, d_h)
        p_if = p_i.reshape(n_bh * n_blk, c_sz, d_h)
        v_rf = v_r.reshape(n_bh * n_blk, c_sz, d_h)
        v_if = v_i.reshape(n_bh * n_blk, c_sz, d_h)
        dc_f = doc_c.reshape(n_bh * n_blk, c_sz)
        carry_m = ((dc_f == prev_end.reshape(n_bh * n_blk, 1)) & (dc_f == s_doc.reshape(n_bh * n_blk, 1))).unsqueeze(-1)

        car_r, car_i = _complex_bmm_packed(p_rf, p_if, s_in_r.transpose(-1, -2), s_in_i.transpose(-1, -2))
        p_eff_r = torch.where(carry_m, car_r, p_rf)
        p_eff_i = torch.where(carry_m, car_i, p_if)

        a_r, a_i = _complex_bmm_packed(v_rf, -v_if, p_eff_r.transpose(-1, -2), p_eff_i.transpose(-1, -2))
        sd_f = same_doc.reshape(n_bh * n_blk, c_sz, c_sz)
        a_r = torch.where(sd_f, a_r, a_r.new_zeros(()))
        a_i = torch.where(sd_f, a_i, a_i.new_zeros(()))

        w_r_raw, w_i_raw = _complex_bmm_packed(tc_r_f, tc_i_f, a_r, a_i)
        w_r = torch.where(triu_diag.unsqueeze(0), w_r_raw, a_r.new_zeros(()))
        w_i = torch.where(triu_diag.unsqueeze(0), w_i_raw, a_i.new_zeros(()))
        upd_r, upd_i = _complex_bmm_packed(w_r.transpose(-1, -2), w_i.transpose(-1, -2), v_rf, v_if)

        y_re = (p_eff_r + upd_r).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
        y_im = (p_eff_i + upd_i).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
        last_real_doc = doc_ids[:, seq_t - 1]
        return y_re, y_im, s_out_r[:, -1].view(bsz, h_h, d_h, d_h), s_out_i[:, -1].view(bsz, h_h, d_h, d_h), last_real_doc

    def forward(self, x_ri: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Apply norm-preserving causal chunkwise Compact-WY Householder unitaries `(B, T, 2*d_c)`."""
        bsz, seq_t, _ = x_ri.shape
        if seq_t == 0:
            return x_ri
        work_dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        xr_in, xi_in = x_ri.to(work_dt).chunk(2, dim=-1)
        psi_re = xr_in.view(bsz, seq_t, self.num_heads, self.head_dim).transpose(1, 2)
        psi_im = xi_in.view(bsz, seq_t, self.num_heads, self.head_dim).transpose(1, 2)
        v_re, v_im, tau_re, tau_im = self._compute_reflectors_and_tau(x_ri, work_dt)
        docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_t), device=x_ri.device, dtype=torch.int64)
        y_re, y_im, _, _, _ = self._run_chunked_wy(psi_re, psi_im, v_re, v_im, tau_re, tau_im, docs, seed_state=None)
        out_re = y_re.transpose(1, 2).reshape(bsz, seq_t, self.complex_dim)
        out_im = y_im.transpose(1, 2).reshape(bsz, seq_t, self.complex_dim)
        return torch.cat((out_re, out_im), dim=-1).to(dtype=x_ri.dtype)

    @torch.no_grad()
    def forward_kv_cached(
        self,
        x_ri: Tensor,
        doc_ids: Tensor | None,
        kv_cache: Any,
        cache_key: int,
        commit_cache: bool,
    ) -> Tensor:
        """KV-cached Compact-WY step supporting 1-token AR & parallel block decode (`<= 8` args)."""
        bsz, seq_q, _ = x_ri.shape
        h_h, d_h = self.num_heads, self.head_dim
        work_dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        xr_in, xi_in = x_ri.to(work_dt).chunk(2, dim=-1)
        psi_re = xr_in.view(bsz, seq_q, h_h, d_h).transpose(1, 2)
        psi_im = xi_in.view(bsz, seq_q, h_h, d_h).transpose(1, 2)
        v_re, v_im, tau_re, tau_im = self._compute_reflectors_and_tau(x_ri, work_dt)
        docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_q), device=x_ri.device, dtype=torch.int64)

        has_seed = cache_key in kv_cache.wy_s_re and kv_cache.wy_doc_end is not None
        if seq_q == 1 and has_seed:
            s_prev_r = kv_cache.wy_s_re[cache_key].reshape(bsz * h_h, d_h, d_h).float()
            s_prev_i = kv_cache.wy_s_im[cache_key].reshape(bsz * h_h, d_h, d_h).float()
            eye_d = torch.eye(d_h, device=x_ri.device, dtype=torch.float32).unsqueeze(0).expand(bsz * h_h, -1, -1)
            cont = (docs[:, 0] == kv_cache.wy_doc_end).unsqueeze(1).expand(bsz, h_h).reshape(bsz * h_h, 1, 1)
            s_in_r = torch.where(cont, s_prev_r, eye_d)
            s_in_i = torch.where(cont, s_prev_i, torch.zeros_like(eye_d))

            vr = v_re.reshape(bsz * h_h, d_h, 1).float()
            vi = v_im.reshape(bsz * h_h, d_h, 1).float()
            tr = tau_re.reshape(bsz * h_h, 1, 1).float()
            ti = tau_im.reshape(bsz * h_h, 1, 1).float()
            vh_s_r = torch.bmm(vr.transpose(-1, -2), s_in_r) + torch.bmm(vi.transpose(-1, -2), s_in_i)
            vh_s_i = torch.bmm(vr.transpose(-1, -2), s_in_i) - torch.bmm(vi.transpose(-1, -2), s_in_r)
            tv_r = tr * vr - ti * vi
            tv_i = tr * vi + ti * vr
            s_new_r = s_in_r + torch.bmm(tv_r, vh_s_r) - torch.bmm(tv_i, vh_s_i)
            s_new_i = s_in_i + torch.bmm(tv_r, vh_s_i) + torch.bmm(tv_i, vh_s_r)

            pr = psi_re.reshape(bsz * h_h, d_h, 1).float()
            pi = psi_im.reshape(bsz * h_h, d_h, 1).float()
            yr = torch.bmm(s_new_r, pr) - torch.bmm(s_new_i, pi)
            yi = torch.bmm(s_new_r, pi) + torch.bmm(s_new_i, pr)
            if commit_cache:
                kv_cache.wy_s_re[cache_key] = s_new_r.view(bsz, h_h, d_h, d_h)
                kv_cache.wy_s_im[cache_key] = s_new_i.view(bsz, h_h, d_h, d_h)
            out_re = yr.view(bsz, h_h, 1, d_h).transpose(1, 2).reshape(bsz, 1, self.complex_dim)
            out_im = yi.view(bsz, h_h, 1, d_h).transpose(1, 2).reshape(bsz, 1, self.complex_dim)
            return torch.cat((out_re, out_im), dim=-1).to(dtype=x_ri.dtype)

        seed = (kv_cache.wy_s_re[cache_key], kv_cache.wy_s_im[cache_key], kv_cache.wy_doc_end) if has_seed else None
        y_re, y_im, s_end_r, s_end_i, _ = self._run_chunked_wy(
            psi_re.float(), psi_im.float(), v_re.float(), v_im.float(), tau_re.float(), tau_im.float(), docs, seed_state=seed
        )
        if commit_cache:
            kv_cache.wy_s_re[cache_key] = s_end_r.float()
            kv_cache.wy_s_im[cache_key] = s_end_i.float()
        out_re = y_re.transpose(1, 2).reshape(bsz, seq_q, self.complex_dim)
        out_im = y_im.transpose(1, 2).reshape(bsz, seq_q, self.complex_dim)
        return torch.cat((out_re, out_im), dim=-1).to(dtype=x_ri.dtype)


class Wave96Psi0Highway(nn.Module):
    """Per-token norm-preserving geodesic `Psi_0` highway (`v75` / `Wave 96`)."""

    def __init__(
        self,
        d_c: int,
        num_layers: int,
        theta_init: float = WAVE96_PSI0_HIGHWAY_THETA_INIT,
        max_theta: float = WAVE96_PSI0_HIGHWAY_MAX_THETA,
        eps: float = FAT_QUANTUM_NORM_EPS,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        self.num_layers = max(1, int(num_layers))
        self.max_theta = float(max_theta)
        self.eps = float(eps)
        self.theta_x0 = nn.Parameter(torch.full((self.num_layers,), float(theta_init), dtype=torch.float32))

    def forward(self, x_ri: Tensor, x0_ri: Tensor, layer_idx: int) -> Tensor:
        """Geodesically blend `x_ri` with norm-matched `x0_ri`, preserving `||x_ri||_2`."""
        idx = min(max(0, int(layer_idx)), self.num_layers - 1)
        th = self.theta_x0[idx].float()
        th_eff = th * torch.rsqrt(1.0 + (th / self.max_theta).square())
        xf = x_ri.float()
        x0f = x0_ri.float()
        nx = torch.sqrt(xf.square().sum(dim=-1, keepdim=True) + self.eps)
        nx0 = torch.sqrt(x0f.square().sum(dim=-1, keepdim=True) + self.eps)
        x0_scaled = x0f * (nx / nx0)
        m = torch.cos(th_eff) * xf + torch.sin(th_eff) * x0_scaled
        nm = torch.sqrt(m.square().sum(dim=-1, keepdim=True) + self.eps)
        return (m * (nx / nm)).to(dtype=x_ri.dtype)


class Wave96Int8PhaseVEBank(nn.Module):
    """`128`-aligned lossless `int8` $S^1$ equatorial Value Embedding bank (`v75` / `Wave 96`)."""

    def __init__(
        self,
        complex_dim: int,
        num_phases: int = WAVE96_V75_VE_PHASES,
        vocab_size: int = WAVE96_PADDED_VOCAB_SIZE,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_phases = int(num_phases)
        self.phase_scale = 1.0 / math.sqrt(float(max(1, self.num_phases)))
        self.phase_table = Int8EquatorialPhaseTable(vocab_size=int(vocab_size), num_phases=self.num_phases)
        self.lift_proj = PackedComplexLinear(
            self.num_phases, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights
        )

    def forward(self, idx: Tensor) -> Tensor:
        """Return contiguous `(B, T, 2*d_c)` `bfloat16` value-embedding quantum state."""
        out_dt = (
            torch.bfloat16
            if (idx.is_cuda and (self.lift_proj.weight_re.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
            else self.lift_proj.weight_re.dtype
        )
        phi = self.phase_table(idx)
        cs = torch.cat((torch.cos(phi) * self.phase_scale, torch.sin(phi) * self.phase_scale), dim=-1).to(out_dt)
        return self.lift_proj(cs)


def _apply_causal_half_key_shift(
    k_re: Tensor,
    k_im: Tensor,
    doc_ids: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Apply `<BOS>`-isolated 1-token causal half-head key shift (`d_half = d_h // 2`)."""
    bsz, _, seq_t, d_h = k_re.shape
    d_half = d_h // 2
    kr_prev = torch.cat((k_re[:, :, :1, d_half:], k_re[:, :, :-1, d_half:]), dim=2)
    ki_prev = torch.cat((k_im[:, :, :1, d_half:], k_im[:, :, :-1, d_half:]), dim=2)
    if doc_ids is not None:
        same_d = torch.cat(
            (doc_ids.new_zeros((bsz, 1), dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1
        ).view(bsz, 1, seq_t, 1)
        kr_prev = torch.where(same_d, kr_prev, k_re[:, :, :, d_half:])
        ki_prev = torch.where(same_d, ki_prev, k_im[:, :, :, d_half:])
    return torch.cat((k_re[..., :d_half], kr_prev), dim=-1), torch.cat((k_im[..., :d_half], ki_prev), dim=-1)


class Wave96QuantumBlock(nn.Module):
    """Quantum-restored `bfloat16` block: Flash Born Attn + Compact-WY + Bipartite + Born MLP."""

    def __init__(
        self,
        cfg: Any,
        layer_idx: int,
        window_size: int,
        use_compact_wy: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(window_size)
        self.eps = float(getattr(cfg, "eps", FAT_QUANTUM_NORM_EPS))
        self.use_triton_attn = bool(getattr(cfg, "use_triton_attn", True))
        self.qk_scale = float(self.head_dim) ** 0.25
        bf16_w = bool(getattr(cfg, "bfloat16_weights", True))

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

        self.compact_wy: Wave96ChunkwiseCompactWYHouseholder | None = (
            Wave96ChunkwiseCompactWYHouseholder(
                d_c=self.complex_dim,
                head_dim=int(getattr(cfg, "householder_dim", WAVE96_COMPACT_WY_HEAD_DIM)),
                chunk_size=WAVE96_COMPACT_WY_CHUNK_SIZE,
                eps=self.eps,
                bfloat16_weights=bf16_w,
            )
            if use_compact_wy
            else None
        )

        if bool(getattr(cfg, "use_entangler", True)):
            b_dim = int(getattr(cfg, "bipartite_dim", WAVE96_BIPARTITE_MAT_DIM))
            if self.complex_dim % (b_dim * b_dim) == 0:
                eff_b, h_mat = b_dim, self.complex_dim // (b_dim * b_dim)
            elif b_dim == 32 and self.complex_dim == 512:
                eff_b, h_mat = 32, 1
            else:
                eff_b, h_mat = _resolve_bipartite_dims(self.complex_dim)
            b_cfg = Wave96BipartiteConfig(
                d_c=self.complex_dim,
                mat_dim=eff_b,
                num_mat_heads=h_mat,
                use_mcweeny=bool(getattr(cfg, "use_mcweeny", False)),
                eps=self.eps,
                bfloat16_weights=bf16_w,
            )
            self.entangler: Wave96BipartiteMatrixEntangler | None = Wave96BipartiteMatrixEntangler(b_cfg)
        else:
            self.entangler = None

        self.mlp = Wave96BornGatedComplexMLP(
            self.complex_dim,
            mlp_expansion=float(getattr(cfg, "mlp_expansion", WAVE96_MLP_EXPANSION_MULT)),
            eps=self.eps,
            bfloat16_weights=bf16_w,
        )

    def _effective_vac_floor(self) -> Tensor:
        vr = self.vac_raw.float()
        return self.eps + WAVE96_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def _apply_xsa_and_out(
        self,
        h: Tensor,
        o_re: Tensor,
        o_im: Tensor,
        v_re: Tensor,
        v_im: Tensor,
        x_dtype: torch.dtype,
    ) -> Tensor:
        """Apply carrier-orthogonal XSA projection, rational attention gate, and `out_proj`."""
        bsz, seq_t, _ = h.shape
        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_dtype)
        ag = (2.0 * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())).unsqueeze(-1).to(x_dtype)
        o_flat = torch.cat(
            ((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)),
            dim=-1,
        )
        return self.out_proj(o_flat)

    def _project_qkv_rope(
        self,
        h: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        ve_ri: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Project normalized `h`, inject optional VE, unit-norm Q/K, and apply RoPE."""
        bsz, seq_t, _ = h.shape
        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg = (2.0 * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())).unsqueeze(-1).to(v_re.dtype)
            s0 = self.sa_lambdas[0].to(v_re.dtype)
            s1 = self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re * vg)
            v_im = s0 * v_im + s1 * (ve_im * vg)
        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        return q_re, q_im, k_re, k_im, v_re, v_im

    def _apply_entangler_and_mlp(self, x: Tensor, resid_scale: float) -> Tensor:
        """Apply optional bipartite entangler and Born-gated MLP with `resid_scale`."""
        if self.entangler is not None:
            ent_out = self.entangler(x)
            x = x + (ent_out - x) * resid_scale if resid_scale != 1.0 else ent_out
        mlp_out = self.mlp(x)
        return x + (mlp_out * resid_scale if resid_scale != 1.0 else mlp_out)

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor | None = None,
        attn_cfg: FatBornAttnConfig | tuple[Any, Tensor, Tensor] | None = None,
        ve_ri: Tensor | None = None,
        resid_scale: float = 1.0,
    ) -> Tensor:
        """Execute 1 quantum-restored block in contiguous `(B, T, 2*d_c)` `bfloat16` (`<= 8` args)."""
        seq_t = x_ri.size(1)
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)
        q_re, q_im, k_re, k_im, v_re, v_im = self._project_qkv_rope(h, cos_4d, sin_4d, ve_ri)
        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale

        if isinstance(attn_cfg, tuple):
            sp_cfg, z_blk_idx, wy_docs = attn_cfg
            o_re, o_im = wave96_sparse_bd_attn(
                (q_re, q_im), (k_re, k_im), (v_re, v_im),
                doc_ids=doc_ids, z_block_orig_idx=z_blk_idx, vac_floor=self._effective_vac_floor(), cfg=sp_cfg,
            )
        else:
            eff_cfg = attn_cfg if attn_cfg is not None else FatBornAttnConfig(
                mode="pure_ar", window_size=self.window_size, eps=self.eps, use_triton=self.use_triton_attn
            )
            if eff_cfg.window_size == 0 and eff_cfg.mode == "pure_ar" and seq_t > 1:
                k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, doc_ids)
            wy_docs = doc_ids
            o_re, o_im = fat_born_attn(
                (q_re, q_im), (k_re, k_im), (v_re, v_im),
                doc_ids=doc_ids, vac_floor=self._effective_vac_floor(), cfg=eff_cfg,
            )
        attn_ri = self._apply_xsa_and_out(h, o_re, o_im, v_re, v_im, x_ri.dtype)
        x = x + (attn_ri * resid_scale if resid_scale != 1.0 else attn_ri)
        if self.compact_wy is not None:
            x = self.compact_wy(x, doc_ids=wy_docs)
        return self._apply_entangler_and_mlp(x, resid_scale)

    def forward_kv_cached(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        kv_cache: Any,
        cache_meta: tuple[int, FatBornAttnMode, bool] | tuple[int, FatBornAttnMode, bool, int | None],
        ve_ri: Tensor | None = None,
        resid_scale: float = 1.0,
    ) -> Tensor:
        """KV-cached forward pass supporting `Wave96KVCache` AR & parallel block decoding (`<= 8` args)."""
        if len(cache_meta) == 4:
            cache_key, mode, commit_cache, window_override = cache_meta
            eff_window = self.window_size if window_override is None else int(window_override)
        else:
            cache_key, mode, commit_cache = cache_meta
            eff_window = self.window_size
        seq_q = x_ri.size(1)
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)
        q_re, q_im, k_re, k_im, v_re, v_im = self._project_qkv_rope(h, cos_4d, sin_4d, ve_ri)
        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale

        if cache_key in kv_cache.k_re and kv_cache.cached_len > 0:
            p_len = kv_cache.cached_len
            k_re_full = torch.cat((kv_cache.k_re[cache_key][:, :, :p_len], k_re), dim=2)
            k_im_full = torch.cat((kv_cache.k_im[cache_key][:, :, :p_len], k_im), dim=2)
            v_re_full = torch.cat((kv_cache.v_re[cache_key][:, :, :p_len], v_re), dim=2)
            v_im_full = torch.cat((kv_cache.v_im[cache_key][:, :, :p_len], v_im), dim=2)
        else:
            p_len = 0
            k_re_full, k_im_full, v_re_full, v_im_full = k_re, k_im, v_re, v_im

        if commit_cache:
            kv_cache.k_re[cache_key] = k_re_full
            kv_cache.k_im[cache_key] = k_im_full
            kv_cache.v_re[cache_key] = v_re_full
            kv_cache.v_im[cache_key] = v_im_full

        k_re_attn, k_im_attn = k_re_full, k_im_full
        if eff_window == 0 and mode == "kv_cached_ar" and k_re_full.size(2) > 1:
            k_re_attn, k_im_attn = _apply_causal_half_key_shift(k_re_full, k_im_full, kv_cache.doc_ids)

        eff_cfg = FatBornAttnConfig(mode=mode, window_size=eff_window, eps=self.eps, use_triton=self.use_triton_attn)
        o_re, o_im = fat_born_attn(
            (q_re, q_im), (k_re_attn, k_im_attn), (v_re_full, v_im_full),
            doc_ids=kv_cache.doc_ids, vac_floor=self._effective_vac_floor(), cfg=eff_cfg,
        )
        attn_ri = self._apply_xsa_and_out(h, o_re, o_im, v_re, v_im, x_ri.dtype)
        x = x + (attn_ri * resid_scale if resid_scale != 1.0 else attn_ri)

        if self.compact_wy is not None:
            q_docs = kv_cache.doc_ids[:, p_len : p_len + seq_q] if kv_cache.doc_ids is not None else None
            x = self.compact_wy.forward_kv_cached(x, q_docs, kv_cache, cache_key, commit_cache)
        return self._apply_entangler_and_mlp(x, resid_scale)


__all__ = [
    "FAT_QUANTUM_NORM_EPS",
    "FAT_QUANTUM_ROPE_BASE",
    "FatLoopStepPhaseConditioner",
    "FatSU2GeodesicInjector",
    "FatTimestepPhaseConditioner",
    "PackedComplexLinear",
    "PackedComplexQKVLinear",
    "WAVE96_BIPARTITE_GATE_INIT",
    "WAVE96_BIPARTITE_MAT_DIM",
    "WAVE96_BIPARTITE_PSWAP_INIT",
    "WAVE96_BOS_TOKEN_ID",
    "WAVE96_COMPACT_WY_CHUNK_SIZE",
    "WAVE96_COMPACT_WY_HEAD_DIM",
    "WAVE96_KRONECKER_QUBITS",
    "WAVE96_MLP_EXPANSION_MULT",
    "WAVE96_PADDED_VOCAB_SIZE",
    "WAVE96_PSI0_HIGHWAY_MAX_THETA",
    "WAVE96_PSI0_HIGHWAY_THETA_INIT",
    "WAVE96_READIN_PHASE_COLS",
    "WAVE96_V75_VE_PHASES",
    "WAVE96_VALID_VOCAB_SIZE",
    "Wave96BipartiteConfig",
    "Wave96BipartiteMatrixEntangler",
    "Wave96BlockConfig",
    "Wave96BornGatedComplexMLP",
    "Wave96ChunkwiseCompactWYHouseholder",
    "Wave96ComplexRoPE",
    "Wave96Int8PhaseVEBank",
    "Wave96KroneckerInt8ReadIn",
    "Wave96Psi0Highway",
    "Wave96QuantumBlock",
    "Wave96ReadInConfig",
]
