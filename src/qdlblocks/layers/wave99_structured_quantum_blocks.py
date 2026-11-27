r"""Wave 99 High-MFU Structured Macro-Block Quantum Trunk Primitives (`EXPERIMENT_PLAN_119.md`).

When to Use This Building Block:
- Compose these `0`-forbidden-op (`0` `exp`/`softmax`/`tanh`/`relu`/`sigmoid`/`softplus`/`clamp_min`),
  `0`-`complex64`, `bfloat16`-native Tensor-Core primitives to scale trunk capacity and BF16 MFU
  (`>= 50%–55%`) on top of Wave 98's winning `p=4` Vacuum Homodyne + `2x(16x16)` Bipartite trunk:
  1. `Wave99UnitaryInt8ReadIn` (`LIFTED_256_STIEFEL`, `LIFTED_512_STIEFEL`, `DIRECT_512_PHASE`):
     Full-rank `512`-phase L2-resident `int8` equatorial phase table (`25.76 MB`, `INT8_DELTA == 0.0`)
     removing Wave 98's `256 -> 512` input rank bottleneck.
  2. `Wave99ArrowheadStiefelKerrMLP` (`ARROWHEAD_STIEFEL_KERR_7X`):
     Exact iso-param & iso-FLOP (`4.0 * d_c^2` complex weights/dir) Macro-Arrowhead Quantum Bus MLP
     with `128`-mode global ancilla bus + `3 x 128` local registers lifting to `3,584` complex
     (`7,168` real, `7.0x`) Kerr neurons (`1.75x` dense `4.0x`) via `1` batched `bmm` + `2` dense GEMMs.
  3. `Wave99BlockTridiagTEBDKerrMLP` (`BLOCK_TRIDIAG_TEBD_8X`):
     Exact iso-param & iso-FLOP (`4.0 * d_c^2` complex weights/dir) Macro-Block-Tridiagonal 2-site
     TEBD Brickwork MLP lifting `4` overlapping `256`-mode pairs to `4,096` complex (`8,192` real,
     `8.0x`) Kerr neurons (`2.0x` dense `4.0x`) in just `2` batched `torch.bmm` calls total.
  4. `Wave99QuantumBlock`: Clean per-wave block composing Flash Born attention + Compact-WY +
     `2x(16x16)` Bipartite Entangler + selected `Wave99MLPMode`.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_119.md` / `Wave 99` / Rule 6):
- Clean, flag-free Wave 99 module leaving Wave 95, Wave 96, Wave 97, Wave 98, and all `33` frozen
  legacy files strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, fat_born_attn
from .fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FatInt8PhaseReadIn,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from .qubit_phase_lift import Int8EquatorialPhaseTable
from .wave96_quantum_blocks import (
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_PADDED_VOCAB_SIZE,
    WAVE96_VAC_RAW_INIT,
    WAVE96_VAC_SCALE,
    WAVE96_VALID_VOCAB_SIZE,
    WAVE96_XSA_RAW_INIT,
    Wave96BipartiteMatrixEntangler,
    Wave96ChunkwiseCompactWYHouseholder,
    _apply_causal_half_key_shift,
    _complex_head_unit_norm,
)
from .wave98_quantum_trunk_blocks import (
    WAVE98_KERR_RAMP_EPS,
    Wave98MLPMode,
    Wave98StiefelKerrComplexMLP,
    _init_exact_stiefel_isometry,
)
from ..models.wave96_quantum_speedrun_gpt import Wave96StableCompactWYHouseholder

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_119.md Section 3
# ==============================================================================
WAVE99_READIN_256_PHASES: int = 256
WAVE99_READIN_512_PHASES: int = 512
WAVE99_MLP_DENSE_4X_MULT: float = 4.0
WAVE99_MLP_DENSE_6X_MULT: float = 6.0
WAVE99_STRUCTURED_NUM_BLOCKS: int = 4
WAVE99_ARROWHEAD_BUS_EXPANSION: int = 4
WAVE99_ARROWHEAD_REG_EXPANSION: int = 8
WAVE99_TEBD_PAIR_EXPANSION: int = 4
WAVE99_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


class Wave99ReadInMode(str, Enum):
    """Read-in strategy enum (`Rule 3`): `256+Stiefel`, `512+Stiefel`, or direct `512`-phase."""

    LIFTED_256_STIEFEL = "lifted_256_stiefel"
    LIFTED_512_STIEFEL = "lifted_512_stiefel"
    DIRECT_512_PHASE = "direct_512_phase"


class Wave99MLPMode(str, Enum):
    """MLP strategy enum (`Rule 3`): Dense `4.0x`, Dense `6.0x`, Arrowhead `7.0x`, BlockTridiag `8.0x`."""

    STIEFEL_QUAD_KERR_4X = "stiefel_quad_kerr_4x"
    STIEFEL_QUAD_KERR_6X = "stiefel_quad_kerr_6x"
    ARROWHEAD_STIEFEL_KERR_7X = "arrowhead_stiefel_kerr_7x"
    BLOCK_TRIDIAG_TEBD_8X = "block_tridiag_tebd_8x"


def _init_batched_stiefel_isometry(k_blocks: int, out_c: int, in_c: int) -> tuple[Tensor, Tensor]:
    """Initialize `k_blocks` independent exact complex Stiefel isometries `(K, out_c, in_c)`."""
    re_list, im_list = [], []
    for _ in range(int(k_blocks)):
        ur, ui = _init_exact_stiefel_isometry(out_c, in_c)
        re_list.append(ur)
        im_list.append(ui)
    return torch.stack(re_list, dim=0).contiguous(), torch.stack(im_list, dim=0).contiguous()


def _build_complex_block_weight(w_re: Tensor, w_im: Tensor) -> Tensor:
    """Pack `(out, in)` complex pair into `(2*out, 2*in)` real-block matrix for `F.linear`."""
    return torch.cat((torch.cat((w_re, -w_im), dim=-1), torch.cat((w_im, w_re), dim=-1)), dim=-2)


def _build_batched_complex_bmm_weight(w_re: Tensor, w_im: Tensor) -> Tensor:
    """Pack `(K, out, in)` complex pair into `(K, 2*in, 2*out)` transposed matrix for `torch.bmm`."""
    wr_t = w_re.transpose(-2, -1)
    wi_t = w_im.transpose(-2, -1)
    top = torch.cat((wr_t, wi_t), dim=-1)
    bot = torch.cat((-wi_t, wr_t), dim=-1)
    return torch.cat((top, bot), dim=-2)


def _algebraic_quad_kerr(z_ri: Tensor, thresh: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Smooth algebraic Split-Quadrature Kerr activation (`0` `relu`/`exp`/`clamp_min`)."""
    acc_dt = torch.float64 if z_ri.dtype == torch.float64 else torch.float32
    shifted = z_ri.to(acc_dt) - thresh.to(acc_dt)
    a_pos = 0.5 * (shifted + torch.sqrt(shifted.square() + WAVE98_KERR_RAMP_EPS))
    return a_pos.square().to(dtype=out_dtype)


class Wave99UnitaryInt8ReadIn(nn.Module):
    """L2-resident `int8` $S^1$ phase read-in supporting `256+Stiefel`, `512+Stiefel`, & direct `512`."""

    def __init__(
        self,
        d_c: int,
        mode: Wave99ReadInMode = Wave99ReadInMode.LIFTED_512_STIEFEL,
        vocab_size: int = WAVE96_PADDED_VOCAB_SIZE,
        valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        self.mode = mode
        self.vocab_size = int(vocab_size)
        self.valid_vocab_size = int(valid_vocab_size)

        if mode in (Wave99ReadInMode.LIFTED_256_STIEFEL, Wave99ReadInMode.LIFTED_512_STIEFEL):
            target_ph = (
                WAVE99_READIN_512_PHASES if mode == Wave99ReadInMode.LIFTED_512_STIEFEL else WAVE99_READIN_256_PHASES
            )
            n_ph = min(target_ph, self.complex_dim)
            self.fat_readin: FatInt8PhaseReadIn | None = FatInt8PhaseReadIn(
                complex_dim=self.complex_dim,
                num_phases=n_ph,
                vocab_size=self.vocab_size,
                bos_token_id=WAVE96_BOS_TOKEN_ID,
                bfloat16_weights=bfloat16_weights,
            )
            self.direct_phase_table: Int8EquatorialPhaseTable | None = None
            self.smear_raw: nn.Parameter | None = None
        else:
            self.fat_readin = None
            self.direct_phase_table = Int8EquatorialPhaseTable(
                vocab_size=self.vocab_size, num_phases=self.complex_dim
            )
            self.smear_raw = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
            self.phase_scale = 1.0 / math.sqrt(float(max(1, self.complex_dim)))

    @property
    def phase_table(self) -> Int8EquatorialPhaseTable:
        if self.fat_readin is not None:
            return self.fat_readin.phase_table
        assert self.direct_phase_table is not None
        return self.direct_phase_table

    def forward(self, idx: Tensor, apply_smear: bool = True, doc_ids: Tensor | None = None) -> Tensor:
        if self.fat_readin is not None:
            return self.fat_readin(idx, apply_smear=apply_smear, doc_ids=doc_ids)
        assert self.direct_phase_table is not None and self.smear_raw is not None
        dt = torch.bfloat16 if (idx.is_cuda and torch.is_autocast_enabled()) else torch.float32
        phi_ste = self.direct_phase_table(idx)
        c_ph = torch.cos(phi_ste) * self.phase_scale
        s_ph = torch.sin(phi_ste) * self.phase_scale
        x_ri = torch.cat((c_ph, s_ph), dim=-1).to(dtype=dt)
        if apply_smear and idx.size(1) > 1:
            g = rational_sigmoid_01(self.smear_raw.float()).to(dtype=x_ri.dtype)
            prev = torch.cat((torch.zeros_like(x_ri[:, :1, :]), x_ri[:, :-1, :]), dim=1)
            if doc_ids is not None:
                same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).to(dtype=x_ri.dtype)
                mask = torch.cat((torch.zeros_like(same_doc[:, :1]), same_doc), dim=1).unsqueeze(-1)
                prev = prev * mask
            x_ri = complex_rms_norm(x_ri + g * prev)
        return x_ri


class Wave99ArrowheadStiefelKerrMLP(nn.Module):
    """Exact Iso-FLOP (`4.0 * d_c^2`/dir) `7.0x` Macro-Arrowhead Quantum Ancilla Bus Kerr MLP."""

    def __init__(
        self,
        d_c: int,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        if int(d_c) % WAVE99_STRUCTURED_NUM_BLOCKS != 0:
            raise ValueError(f"d_c ({d_c}) must be divisible by {WAVE99_STRUCTURED_NUM_BLOCKS}.")
        self.complex_dim = int(d_c)
        self.d_bus = self.complex_dim // WAVE99_STRUCTURED_NUM_BLOCKS
        self.d_reg = self.complex_dim // WAVE99_STRUCTURED_NUM_BLOCKS
        self.k_regs = WAVE99_STRUCTURED_NUM_BLOCKS - 1
        self.d_bus_hid = WAVE99_ARROWHEAD_BUS_EXPANSION * self.d_bus
        self.d_reg_hid = WAVE99_ARROWHEAD_REG_EXPANSION * self.d_reg
        self.hidden_dim = self.d_bus_hid + self.k_regs * self.d_reg_hid
        self.eps = float(eps)

        self.bus_scale = math.sqrt(float(self.d_bus_hid) / float(self.complex_dim))
        self.diag_scale = math.sqrt(float(self.d_reg_hid) / float(self.d_reg)) * WAVE99_INV_SQRT2
        self.col_scale = math.sqrt(float(self.k_regs * self.d_reg_hid) / float(self.d_bus)) * WAVE99_INV_SQRT2
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        # Exact Stiefel isometric up-projections (100% iso-param to dense 4.0x: 4.0 * d_c^2 complex)
        ub_re, ub_im = _init_exact_stiefel_isometry(self.d_bus_hid, self.complex_dim)
        self.stiefel_up_bus_re = nn.Parameter(ub_re.to(w_dt))
        self.stiefel_up_bus_im = nn.Parameter(ub_im.to(w_dt))

        ud_re, ud_im = _init_batched_stiefel_isometry(self.k_regs, self.d_reg_hid, self.d_reg)
        self.stiefel_up_diag_re = nn.Parameter(ud_re.to(w_dt))
        self.stiefel_up_diag_im = nn.Parameter(ud_im.to(w_dt))

        uc_re, uc_im = _init_exact_stiefel_isometry(self.k_regs * self.d_reg_hid, self.d_bus)
        self.stiefel_up_col_re = nn.Parameter(uc_re.to(w_dt))
        self.stiefel_up_col_im = nn.Parameter(uc_im.to(w_dt))

        self.kerr_thresh_bus = nn.Parameter(torch.zeros((2 * self.d_bus_hid,), dtype=torch.float32))
        self.kerr_thresh_reg = nn.Parameter(torch.zeros((self.k_regs, 1, 2 * self.d_reg_hid), dtype=torch.float32))

        # Exact transposed Macro-Arrowhead down-projections (zero-init, 4.0 * d_c^2 complex)
        self.w_down_bus_row_re = nn.Parameter(torch.zeros((self.d_bus, self.hidden_dim), dtype=w_dt))
        self.w_down_bus_row_im = nn.Parameter(torch.zeros((self.d_bus, self.hidden_dim), dtype=w_dt))
        self.w_down_bus_to_reg_re = nn.Parameter(torch.zeros((self.k_regs * self.d_reg, self.d_bus_hid), dtype=w_dt))
        self.w_down_bus_to_reg_im = nn.Parameter(torch.zeros((self.k_regs * self.d_reg, self.d_bus_hid), dtype=w_dt))
        self.w_down_diag_re = nn.Parameter(torch.zeros((self.k_regs, self.d_reg, self.d_reg_hid), dtype=w_dt))
        self.w_down_diag_im = nn.Parameter(torch.zeros((self.k_regs, self.d_reg, self.d_reg_hid), dtype=w_dt))

    def forward(self, x_ri: Tensor) -> Tensor:
        """Execute Macro-Arrowhead up-lift (`1 bmm + 2 GEMMs`), Kerr, & transposed down-proj."""
        orig_shape = x_ri.shape[:-1]
        n_tok = int(math.prod(orig_shape))
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h = complex_rms_norm(x_ri, eps=self.eps).reshape(n_tok, 2 * self.complex_dim)
        if h.dtype != dt:
            h = h.to(dt)

        h_re, h_im = h.chunk(2, dim=-1)
        x0_ri = torch.cat((h_re[:, : self.d_bus], h_im[:, : self.d_bus]), dim=-1)
        xr_re = h_re[:, self.d_bus :].view(n_tok, self.k_regs, self.d_reg).transpose(0, 1)
        xr_im = h_im[:, self.d_bus :].view(n_tok, self.k_regs, self.d_reg).transpose(0, 1)
        xr_ri = torch.cat((xr_re, xr_im), dim=-1)

        # 1. Global bus top row: (N, 2*d_c) -> (N, 2*d_bus_hid)
        w_bus = _build_complex_block_weight(self.stiefel_up_bus_re.to(dt), self.stiefel_up_bus_im.to(dt))
        z_bus = F.linear(h, w_bus) * self.bus_scale
        y_bus = _algebraic_quad_kerr(z_bus, self.kerr_thresh_bus, dt)

        # 2. Diagonal register lift (`1 bmm`) + ancilla bus broadcast (`1 GEMM`)
        w_diag = _build_batched_complex_bmm_weight(self.stiefel_up_diag_re.to(dt), self.stiefel_up_diag_im.to(dt))
        z_loc = torch.bmm(xr_ri, w_diag) * self.diag_scale
        w_col = _build_complex_block_weight(self.stiefel_up_col_re.to(dt), self.stiefel_up_col_im.to(dt))
        z_col_all = F.linear(x0_ri, w_col) * self.col_scale
        zc_re, zc_im = z_col_all.chunk(2, dim=-1)
        zc_ri = torch.cat(
            (
                zc_re.view(n_tok, self.k_regs, self.d_reg_hid).transpose(0, 1),
                zc_im.view(n_tok, self.k_regs, self.d_reg_hid).transpose(0, 1),
            ),
            dim=-1,
        )
        y_reg = _algebraic_quad_kerr(z_loc + zc_ri, self.kerr_thresh_reg, dt)

        # 3. Transposed Macro-Arrowhead down-projection
        yb_re, yb_im = y_bus.chunk(2, dim=-1)
        yr_re, yr_im = y_reg.chunk(2, dim=-1)
        yr_re_flat = yr_re.transpose(0, 1).reshape(n_tok, self.k_regs * self.d_reg_hid)
        yr_im_flat = yr_im.transpose(0, 1).reshape(n_tok, self.k_regs * self.d_reg_hid)
        y_all = torch.cat((yb_re, yr_re_flat, yb_im, yr_im_flat), dim=-1)

        w_dr = _build_complex_block_weight(self.w_down_bus_row_re.to(dt), self.w_down_bus_row_im.to(dt))
        out0_ri = F.linear(y_all, w_dr)
        out0_re, out0_im = out0_ri.chunk(2, dim=-1)

        w_b2r = _build_complex_block_weight(self.w_down_bus_to_reg_re.to(dt), self.w_down_bus_to_reg_im.to(dt))
        oreg_bus = F.linear(y_bus, w_b2r)
        ob_re, ob_im = oreg_bus.chunk(2, dim=-1)

        w_dd = _build_batched_complex_bmm_weight(self.w_down_diag_re.to(dt), self.w_down_diag_im.to(dt))
        oreg_loc = torch.bmm(y_reg, w_dd)
        ol_re, ol_im = oreg_loc.chunk(2, dim=-1)
        reg_re = (ol_re.transpose(0, 1).reshape(n_tok, self.k_regs * self.d_reg) + ob_re) * WAVE99_INV_SQRT2
        reg_im = (ol_im.transpose(0, 1).reshape(n_tok, self.k_regs * self.d_reg) + ob_im) * WAVE99_INV_SQRT2

        out_ri = torch.cat((out0_re, reg_re, out0_im, reg_im), dim=-1)
        return out_ri.reshape(*orig_shape, 2 * self.complex_dim).to(dtype=x_ri.dtype)


class Wave99BlockTridiagTEBDKerrMLP(nn.Module):
    """Exact Iso-FLOP (`4.0 * d_c^2`/dir) `8.0x` Macro-Block-Tridiagonal 2-Site TEBD Brickwork MLP."""

    def __init__(
        self,
        d_c: int,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        if int(d_c) % WAVE99_STRUCTURED_NUM_BLOCKS != 0:
            raise ValueError(f"d_c ({d_c}) must be divisible by {WAVE99_STRUCTURED_NUM_BLOCKS}.")
        self.complex_dim = int(d_c)
        self.k_blocks = WAVE99_STRUCTURED_NUM_BLOCKS
        self.d_reg = self.complex_dim // self.k_blocks
        self.d_pair = 2 * self.d_reg
        self.d_reg_hid = WAVE99_TEBD_PAIR_EXPANSION * self.d_pair
        self.hidden_dim = self.k_blocks * self.d_reg_hid
        self.frame_scale = math.sqrt(float(self.d_reg_hid) / float(self.d_pair))
        self.eps = float(eps)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        # 4 independent exact Stiefel isometries (4, d_reg_hid, d_pair) -> 4.0 * d_c^2 complex
        u_re, u_im = _init_batched_stiefel_isometry(self.k_blocks, self.d_reg_hid, self.d_pair)
        self.stiefel_up_tebd_re = nn.Parameter(u_re.to(w_dt))
        self.stiefel_up_tebd_im = nn.Parameter(u_im.to(w_dt))
        self.kerr_thresh = nn.Parameter(torch.zeros((self.k_blocks, 1, 2 * self.d_reg_hid), dtype=torch.float32))

        # Exact adjoint 2-site brickwork down-projection (zero-init, 4.0 * d_c^2 complex)
        self.w_down_tebd_re = nn.Parameter(torch.zeros((self.k_blocks, self.d_pair, self.d_reg_hid), dtype=w_dt))
        self.w_down_tebd_im = nn.Parameter(torch.zeros((self.k_blocks, self.d_pair, self.d_reg_hid), dtype=w_dt))

    def forward(self, x_ri: Tensor) -> Tensor:
        """Execute 1 batched `bmm` up, `8.0x` Kerr activation, & 1 batched `bmm` brickwork fold down."""
        orig_shape = x_ri.shape[:-1]
        n_tok = int(math.prod(orig_shape))
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h = complex_rms_norm(x_ri, eps=self.eps).reshape(n_tok, 2 * self.complex_dim)
        if h.dtype != dt:
            h = h.to(dt)

        h_re, h_im = h.chunk(2, dim=-1)
        b_re = h_re.view(n_tok, self.k_blocks, self.d_reg).transpose(0, 1)
        b_im = h_im.view(n_tok, self.k_blocks, self.d_reg).transpose(0, 1)
        b_re_next = torch.cat((b_re[1:], b_re[:1]), dim=0)
        b_im_next = torch.cat((b_im[1:], b_im[:1]), dim=0)
        p_re = torch.cat((b_re, b_re_next), dim=-1)
        p_im = torch.cat((b_im, b_im_next), dim=-1)
        p_ri = torch.cat((p_re, p_im), dim=-1)

        # 1 single batched bmm up: (4, N, 2*d_pair) @ (4, 2*d_pair, 2*d_reg_hid)
        w_up = _build_batched_complex_bmm_weight(self.stiefel_up_tebd_re.to(dt), self.stiefel_up_tebd_im.to(dt))
        z_ri = torch.bmm(p_ri, w_up) * self.frame_scale
        y_ri = _algebraic_quad_kerr(z_ri, self.kerr_thresh, dt)

        # 1 single batched bmm down + cyclic 2-site adjoint fold -> exact Block-Tridiagonal coupling
        w_dn = _build_batched_complex_bmm_weight(self.w_down_tebd_re.to(dt), self.w_down_tebd_im.to(dt))
        o_ri = torch.bmm(y_ri, w_dn)
        o_re, o_im = o_ri.chunk(2, dim=-1)
        l_re, r_re = o_re.chunk(2, dim=-1)
        l_im, r_im = o_im.chunk(2, dim=-1)
        r_re_prev = torch.cat((r_re[-1:], r_re[:-1]), dim=0)
        r_im_prev = torch.cat((r_im[-1:], r_im[:-1]), dim=0)
        fold_re = (l_re + r_re_prev) * WAVE99_INV_SQRT2
        fold_im = (l_im + r_im_prev) * WAVE99_INV_SQRT2

        out_re = fold_re.transpose(0, 1).reshape(n_tok, self.complex_dim)
        out_im = fold_im.transpose(0, 1).reshape(n_tok, self.complex_dim)
        return torch.cat((out_re, out_im), dim=-1).reshape(*orig_shape, 2 * self.complex_dim).to(dtype=x_ri.dtype)


@dataclass(frozen=True)
class Wave99BlockSpec:
    """Block specification (`<= 8` fields, Rule 2) for `Wave99QuantumBlock`."""

    complex_dim: int
    num_heads: int
    window_size: int
    mlp_mode: Wave99MLPMode
    use_compact_wy: bool = False
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS


def _build_wave99_mlp(spec: Wave99BlockSpec) -> nn.Module:
    if spec.mlp_mode == Wave99MLPMode.STIEFEL_QUAD_KERR_4X:
        return Wave98StiefelKerrComplexMLP(
            spec.complex_dim,
            mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
            mlp_expansion=WAVE99_MLP_DENSE_4X_MULT,
            eps=spec.eps,
            bfloat16_weights=spec.bfloat16_weights,
        )
    if spec.mlp_mode == Wave99MLPMode.STIEFEL_QUAD_KERR_6X:
        return Wave98StiefelKerrComplexMLP(
            spec.complex_dim,
            mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
            mlp_expansion=WAVE99_MLP_DENSE_6X_MULT,
            eps=spec.eps,
            bfloat16_weights=spec.bfloat16_weights,
        )
    if spec.mlp_mode == Wave99MLPMode.ARROWHEAD_STIEFEL_KERR_7X:
        return Wave99ArrowheadStiefelKerrMLP(
            spec.complex_dim, eps=spec.eps, bfloat16_weights=spec.bfloat16_weights
        )
    return Wave99BlockTridiagTEBDKerrMLP(
        spec.complex_dim, eps=spec.eps, bfloat16_weights=spec.bfloat16_weights
    )


class Wave99QuantumBlock(nn.Module):
    """Wave 99 quantum block: exact Wave 98 Flash Born attn + Compact-WY + Bipartite + Structured MLP."""

    def __init__(self, spec: Wave99BlockSpec, layer_idx: int) -> None:
        super().__init__()
        self.spec = spec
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

        self.entangler = Wave96BipartiteMatrixEntangler(self.complex_dim, use_mcweeny=False, bfloat16_weights=bf16_w)
        self.mlp = _build_wave99_mlp(spec)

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


__all__ = [
    "WAVE99_ARROWHEAD_BUS_EXPANSION",
    "WAVE99_ARROWHEAD_REG_EXPANSION",
    "WAVE99_INV_SQRT2",
    "WAVE99_MLP_DENSE_4X_MULT",
    "WAVE99_MLP_DENSE_6X_MULT",
    "WAVE99_READIN_256_PHASES",
    "WAVE99_READIN_512_PHASES",
    "WAVE99_STRUCTURED_NUM_BLOCKS",
    "WAVE99_TEBD_PAIR_EXPANSION",
    "Wave99ArrowheadStiefelKerrMLP",
    "Wave99BlockSpec",
    "Wave99BlockTridiagTEBDKerrMLP",
    "Wave99MLPMode",
    "Wave99QuantumBlock",
    "Wave99ReadInMode",
    "Wave99UnitaryInt8ReadIn",
]
