r"""Wave 98 Quantum Trunk Upgrades (`EXPERIMENT_PLAN_118.md`): Stiefel-Lift Complex Kerr MLP, L2-Resident Unitary Read-In, & Unified `16×32` Rectangular Bipartite Entangler.

When to Use This Building Block:
- Compose these `0`-forbidden-op (`0` `exp`/`softmax`/`tanh`/`relu`/`sigmoid`/`softplus`/`clamp_min`),
  `0`-`complex64`, `bfloat16`-native Tensor-Core primitives to close the isolated `+0.41`-nat trunk gap:
  1. `Wave98StiefelKerrComplexMLP` (`Wave98MLPMode.STIEFEL_MODRELU2` & `STIEFEL_QUAD_KERR`):
     2-GEMM Stinespring isometric lift $W_{\text{up}} \in \mathrm{St}_{\mathbb{C}}(2048, 512)$
     (Parseval frame scale $\sqrt{d_{\text{hid}}/d_c}$) followed by either exact $U(1)$-equivariant
     unbounded Complex Kerr / ModReLU² or Split-Quadrature Kerr (`33%` fewer MLP FLOPs than Wave 96).
  2. `Wave98UnitaryInt8ReadIn` (`Wave98ReadInMode.KRONECKER_128`, `KRONECKER_128_STIEFEL`,
     `LIFTED_256_STIEFEL`): Lossless `int8` equatorial phase tables (`6.44 MB` or `12.88 MB`, both
     fitting in `RTX 5060 Ti`'s `32 MB` L2 cache, `INT8_DELTA == 0.0`) with optional Stiefel lift.
  3. `Wave98RectBipartiteEntangler` (`Wave98EntanglerMode.BIPARTITE_RECT_16X32`):
     Zero-projection unified bipartite matrix state $\Psi \in \mathbb{C}^{16 \times 32}$
     ($16 \times 32 = 512 = d_c$) entangling all `512` complex dims in 1 layer via
     $(U_A \otimes U_B)\Psi = U_A \Psi U_B^\top$, rectangular Block-SWAP, and controlled phase
     $e^{i\Phi_{ab}}$, with eval-only $\rho_A = \Psi\Psi^\dagger \in \mathbb{C}^{16 \times 16}$ audit.
  4. `Wave98QuantumBlock`: Clean per-wave block composing Flash Born attention + Compact-WY +
     selected `Wave98EntanglerMode` + selected `Wave98MLPMode`.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_118.md` / `Wave 98` / Rule 6):
- Clean, flag-free Wave 98 module leaving Wave 95, Wave 96, Wave 97, and all `33` frozen legacy
  files strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..benchmarks.entanglement_impurity_auditor import compute_marginal_purity_and_entropy
from ..functional import complex_polar_express_orth
from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, fat_born_attn
from .fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FatInt8PhaseReadIn,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    _init_complex_unitary_pair,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from .wave96_quantum_blocks import (
    WAVE96_BIPARTITE_CTRL_PHI_STD,
    WAVE96_BIPARTITE_GATE_INIT,
    WAVE96_BIPARTITE_PSWAP_INIT,
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_MAX_AUDIT_TOKENS,
    WAVE96_MLP_EXPANSION_MULT,
    WAVE96_PADDED_VOCAB_SIZE,
    WAVE96_READIN_PHASE_COLS,
    WAVE96_VAC_RAW_INIT,
    WAVE96_VAC_SCALE,
    WAVE96_VALID_VOCAB_SIZE,
    WAVE96_XSA_RAW_INIT,
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96BornGatedComplexMLP,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96KroneckerInt8ReadIn,
    Wave96ReadInConfig,
    _apply_causal_half_key_shift,
    _complex_head_unit_norm,
)
from ..models.wave96_quantum_speedrun_gpt import Wave96StableCompactWYHouseholder

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_118.md Section 3
# ==============================================================================
WAVE98_KERR_THRESH_INIT: float = 0.25
WAVE98_KERR_RAMP_EPS: float = 1.0e-3
WAVE98_READIN_256_PHASES: int = 256
WAVE98_RECT_BIPARTITE_A: int = 16
WAVE98_RECT_BIPARTITE_B: int = 32


class Wave98MLPMode(str, Enum):
    """MLP strategy enum (`Rule 3`): Wave 96 baseline vs. 2-GEMM Stiefel Complex Kerr MLPs."""

    WAVE96_BORN_GATED = "wave96_born_gated"
    STIEFEL_MODRELU2 = "stiefel_modrelu2"
    STIEFEL_QUAD_KERR = "stiefel_quad_kerr"


class Wave98ReadInMode(str, Enum):
    """Read-in strategy enum (`Rule 3`): `128` Kronecker vs. `128+Stiefel` vs. `256+Stiefel`."""

    KRONECKER_128 = "kronecker_128"
    KRONECKER_128_STIEFEL = "kronecker_128_stiefel"
    LIFTED_256_STIEFEL = "lifted_256_stiefel"


class Wave98EntanglerMode(str, Enum):
    """Bipartite entangler strategy enum (`Rule 3`): `2x(16x16)` vs. `16x32` vs. `32x32`."""

    BIPARTITE_2X16X16 = "bipartite_2x16x16"
    BIPARTITE_RECT_16X32 = "bipartite_rect_16x32"
    BIPARTITE_32X32_LIFTED = "bipartite_32x32_lifted"


def _init_exact_stiefel_isometry(out_c: int, in_c: int) -> tuple[Tensor, Tensor]:
    """Initialize exact complex Stiefel isometry `W^H W = I_{in_c}` (`out_c >= in_c`)."""
    g_re = torch.randn(out_c, in_c, dtype=torch.float32)
    g_im = torch.randn(out_c, in_c, dtype=torch.float32)
    u_re, u_im = complex_polar_express_orth(g_re, g_im, steps=8, compute_dtype=torch.float32)
    return u_re.contiguous(), u_im.contiguous()


class Wave98StiefelKerrComplexMLP(nn.Module):
    """2-GEMM Stiefel Isometric-Lift Complex Kerr MLP (`STIEFEL_MODRELU2` & `STIEFEL_QUAD_KERR`)."""

    def __init__(
        self,
        d_c: int,
        mode: Wave98MLPMode = Wave98MLPMode.STIEFEL_MODRELU2,
        mlp_expansion: float = WAVE96_MLP_EXPANSION_MULT,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        self.mode = mode
        raw_hid = max(16, int(round(float(d_c) * float(mlp_expansion))))
        self.hidden_dim = ((raw_hid + 127) // 128) * 128 if self.complex_dim >= 128 else raw_hid
        self.frame_scale = math.sqrt(float(self.hidden_dim) / float(max(1, self.complex_dim)))
        self.eps = float(eps)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        u_re, u_im = _init_exact_stiefel_isometry(self.hidden_dim, self.complex_dim)
        self.stiefel_up_re = nn.Parameter(u_re.to(w_dt))
        self.stiefel_up_im = nn.Parameter(u_im.to(w_dt))

        # Zero-init down-projection for clean deep residual stream from Step 0
        self.w_down_re = nn.Parameter(torch.zeros((self.complex_dim, self.hidden_dim), dtype=w_dt))
        self.w_down_im = nn.Parameter(torch.zeros((self.complex_dim, self.hidden_dim), dtype=w_dt))

        if mode == Wave98MLPMode.STIEFEL_MODRELU2:
            self.kerr_thresh = nn.Parameter(torch.full((self.hidden_dim,), WAVE98_KERR_THRESH_INIT, dtype=torch.float32))
        else:
            self.kerr_thresh = nn.Parameter(torch.zeros((2 * self.hidden_dim,), dtype=torch.float32))

    def forward(self, x_ri: Tensor) -> Tensor:
        """Execute 1 fat Stiefel up-GEMM, unbounded Kerr nonlinearity, and 1 down-GEMM (`0` `relu`)."""
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h = complex_rms_norm(x_ri, eps=self.eps)
        if h.dtype != dt:
            h = h.to(dt)

        wur = self.stiefel_up_re if self.stiefel_up_re.dtype == dt else self.stiefel_up_re.to(dt)
        wui = self.stiefel_up_im if self.stiefel_up_im.dtype == dt else self.stiefel_up_im.to(dt)
        w_up_blk = torch.cat((torch.cat((wur, -wui), dim=1), torch.cat((wui, wur), dim=1)), dim=0)
        z_ri = F.linear(h, w_up_blk)

        acc_dt = torch.float64 if x_ri.dtype == torch.float64 else torch.float32
        z_f = z_ri.to(acc_dt) * self.frame_scale

        if self.mode == Wave98MLPMode.STIEFEL_MODRELU2:
            z_r, z_i = z_f.chunk(2, dim=-1)
            rad = torch.sqrt(z_r.square() + z_i.square() + WAVE98_KERR_RAMP_EPS)
            shifted = rad - self.kerr_thresh.to(acc_dt)
            a_pos = 0.5 * (shifted + torch.sqrt(shifted.square() + WAVE98_KERR_RAMP_EPS))
            scale = a_pos.square() / rad
            y_ri = torch.cat(((scale * z_r).to(dt), (scale * z_i).to(dt)), dim=-1)
        else:
            shifted = z_f - self.kerr_thresh.to(acc_dt)
            a_pos = 0.5 * (shifted + torch.sqrt(shifted.square() + WAVE98_KERR_RAMP_EPS))
            y_ri = a_pos.square().to(dt)

        wdr = self.w_down_re if self.w_down_re.dtype == dt else self.w_down_re.to(dt)
        wdi = self.w_down_im if self.w_down_im.dtype == dt else self.w_down_im.to(dt)
        w_dn_blk = torch.cat((torch.cat((wdr, -wdi), dim=1), torch.cat((wdi, wdr), dim=1)), dim=0)
        return F.linear(y_ri, w_dn_blk).to(dtype=x_ri.dtype)


class Wave98UnitaryInt8ReadIn(nn.Module):
    """L2-friendly `int8` $S^1$ read-in supporting `128` Kronecker, `128+Stiefel`, & `256+Stiefel`."""

    def __init__(
        self,
        d_c: int,
        mode: Wave98ReadInMode = Wave98ReadInMode.KRONECKER_128,
        vocab_size: int = WAVE96_PADDED_VOCAB_SIZE,
        valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        self.mode = mode
        self.vocab_size = int(vocab_size)
        self.valid_vocab_size = int(valid_vocab_size)

        if mode == Wave98ReadInMode.LIFTED_256_STIEFEL:
            n_ph = min(WAVE98_READIN_256_PHASES, self.complex_dim)
            self.fat_readin: FatInt8PhaseReadIn | None = FatInt8PhaseReadIn(
                complex_dim=self.complex_dim,
                num_phases=n_ph,
                vocab_size=self.vocab_size,
                bos_token_id=WAVE96_BOS_TOKEN_ID,
                bfloat16_weights=bfloat16_weights,
            )
            self.kron_readin: Wave96KroneckerInt8ReadIn | None = None
            self.stiefel_lift: PackedComplexLinear | None = None
        else:
            self.fat_readin = None
            self.kron_readin = Wave96KroneckerInt8ReadIn(
                Wave96ReadInConfig(
                    d_c=self.complex_dim,
                    vocab_size=self.vocab_size,
                    valid_vocab_size=self.valid_vocab_size,
                    num_phase_cols=WAVE96_READIN_PHASE_COLS,
                    bos_token_id=WAVE96_BOS_TOKEN_ID,
                )
            )
            if mode == Wave98ReadInMode.KRONECKER_128_STIEFEL:
                self.stiefel_lift = PackedComplexLinear(
                    self.complex_dim, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights
                )
                with torch.no_grad():
                    nn.init.eye_(self.stiefel_lift.weight_re)
                    self.stiefel_lift.weight_im.zero_()
            else:
                self.stiefel_lift = None

    @property
    def phase_table(self) -> Any:
        if self.fat_readin is not None:
            return self.fat_readin.phase_table
        assert self.kron_readin is not None
        return self.kron_readin.phase_table

    def forward(self, idx: Tensor, apply_smear: bool = True, doc_ids: Tensor | None = None) -> Tensor:
        if self.fat_readin is not None:
            return self.fat_readin(idx, apply_smear=apply_smear, doc_ids=doc_ids)
        assert self.kron_readin is not None
        x_ri = self.kron_readin(idx, apply_smear=apply_smear, doc_ids=doc_ids)
        if self.stiefel_lift is not None:
            x_ri = complex_rms_norm(self.stiefel_lift(x_ri))
        return x_ri


class Wave98RectBipartiteEntangler(nn.Module):
    """Zero-projection unified rectangular bipartite `Psi in C^{16 x 32}` (`16*32 = 512 = d_c`) entangler."""

    def __init__(
        self,
        d_c: int,
        dim_a: int = WAVE98_RECT_BIPARTITE_A,
        dim_b: int = WAVE98_RECT_BIPARTITE_B,
        eps: float = FAT_QUANTUM_NORM_EPS,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(d_c)
        if int(dim_a) * int(dim_b) == self.complex_dim and int(dim_b) % int(dim_a) == 0:
            self.dim_a, self.dim_b = int(dim_a), int(dim_b)
        else:
            # Clean tiny-test fallback: factor d_c = a * (2*a) or a * a
            a_cand = int(math.isqrt(self.complex_dim // 2))
            if a_cand > 0 and 2 * a_cand * a_cand == self.complex_dim:
                self.dim_a, self.dim_b = a_cand, 2 * a_cand
            else:
                a_sq = int(math.isqrt(self.complex_dim))
                if a_sq * a_sq != self.complex_dim:
                    raise ValueError(f"d_c ({d_c}) must factor cleanly as a*b for rectangular bipartite state.")
                self.dim_a, self.dim_b = a_sq, a_sq
        self.n_blocks_b = self.dim_b // self.dim_a
        self.eps = float(eps)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        uar, uai = _init_complex_unitary_pair(self.dim_a, self.dim_a, scale=1.0)
        ubr, ubi = _init_complex_unitary_pair(self.dim_b, self.dim_b, scale=1.0)
        self.u_a_re = nn.Parameter(uar.to(w_dt))
        self.u_a_im = nn.Parameter(uai.to(w_dt))
        self.u_b_re = nn.Parameter(ubr.to(w_dt))
        self.u_b_im = nn.Parameter(ubi.to(w_dt))
        self.pswap_theta = nn.Parameter(torch.tensor(WAVE96_BIPARTITE_PSWAP_INIT, dtype=torch.float32))
        self.ctrl_phi = nn.Parameter(
            torch.empty((self.dim_a, self.dim_b), dtype=torch.float32).uniform_(
                -WAVE96_BIPARTITE_CTRL_PHI_STD, WAVE96_BIPARTITE_CTRL_PHI_STD
            )
        )
        self.gate_raw = nn.Parameter(torch.tensor(WAVE96_BIPARTITE_GATE_INIT, dtype=torch.float32))
        self._eval_last_pre_psi: tuple[Tensor, Tensor] | None = None

    def _apply_local_unitaries(self, psi_re: Tensor, psi_im: Tensor, dt: torch.dtype) -> tuple[Tensor, Tensor]:
        """Compute `U_A Psi U_B^T` in 2 fat Tensor-Core GEMMs (`U_A in U(a)`, `U_B in U(b)`)."""
        n_tok, da, db = psi_re.shape
        uar = self.u_a_re if self.u_a_re.dtype == dt else self.u_a_re.to(dt)
        uai = self.u_a_im if self.u_a_im.dtype == dt else self.u_a_im.to(dt)
        ubr = self.u_b_re if self.u_b_re.dtype == dt else self.u_b_re.to(dt)
        ubi = self.u_b_im if self.u_b_im.dtype == dt else self.u_b_im.to(dt)

        # Left multiply: U_A (da, da) @ Psi (da, n_tok * db)
        ua_blk = torch.cat((torch.cat((uar, -uai), dim=1), torch.cat((uai, uar), dim=1)), dim=0)
        pr_l = psi_re.transpose(0, 1).reshape(da, n_tok * db)
        pi_l = psi_im.transpose(0, 1).reshape(da, n_tok * db)
        tmp_l = torch.mm(ua_blk, torch.cat((pr_l, pi_l), dim=0))
        tr_l, ti_l = tmp_l.chunk(2, dim=0)
        tr = tr_l.view(da, n_tok, db).transpose(0, 1).reshape(n_tok * da, db)
        ti = ti_l.view(da, n_tok, db).transpose(0, 1).reshape(n_tok * da, db)

        # Right multiply: T (n_tok * da, db) @ U_B^T (db, db)
        ubr_t, ubi_t = ubr.t(), ubi.t()
        ub_blk = torch.cat((torch.cat((ubr_t, -ubi_t), dim=0), torch.cat((ubi_t, ubr_t), dim=0)), dim=1)
        out_cat = torch.mm(torch.cat((tr, ti), dim=-1), ub_blk)
        r1, i1 = out_cat.chunk(2, dim=-1)
        return r1.view(n_tok, da, db), i1.view(n_tok, da, db)

    def _apply_rect_block_pswap(self, r1: Tensor, i1: Tensor) -> tuple[Tensor, Tensor]:
        """Apply exact unitary cross-block Partial-SWAP between `A` and split `B` blocks."""
        c_ps = torch.cos(self.pswap_theta.float())
        s_ps = torch.sin(self.pswap_theta.float())
        r1_f, i1_f = r1.float(), i1.float()
        if self.n_blocks_b == 2:
            r_l, r_r = r1_f.chunk(2, dim=-1)
            i_l, i_r = i1_f.chunk(2, dim=-1)
            o_rl = c_ps * r_l - s_ps * i_r.transpose(-1, -2)
            o_il = c_ps * i_l + s_ps * r_r.transpose(-1, -2)
            o_rr = c_ps * r_r - s_ps * i_l.transpose(-1, -2)
            o_ir = c_ps * i_r + s_ps * r_l.transpose(-1, -2)
            return torch.cat((o_rl, o_rr), dim=-1), torch.cat((o_il, o_ir), dim=-1)
        return (
            c_ps * r1_f - s_ps * i1_f.transpose(-1, -2),
            c_ps * i1_f + s_ps * r1_f.transpose(-1, -2),
        )

    def forward(self, x_ri: Tensor) -> Tensor:
        """Entangle full `d_c` state as one `16 x 32` bipartite matrix state (`0` train penalty)."""
        bsz, seq_t, _ = x_ri.shape
        dt = torch.bfloat16 if (x_ri.is_cuda and torch.is_autocast_enabled()) else x_ri.dtype
        h_ri = complex_rms_norm(x_ri, eps=self.eps)
        if h_ri.dtype != dt:
            h_ri = h_ri.to(dt)
        n_tok = bsz * seq_t
        h_re, h_im = h_ri.reshape(n_tok, 2 * self.complex_dim).chunk(2, dim=-1)
        psi_re = h_re.view(n_tok, self.dim_a, self.dim_b)
        psi_im = h_im.view(n_tok, self.dim_a, self.dim_b)

        nsq = psi_re.float().square().sum(dim=(-2, -1), keepdim=True) + psi_im.float().square().sum(dim=(-2, -1), keepdim=True)
        inv_n = torch.rsqrt(nsq + self.eps)
        r1, i1 = self._apply_local_unitaries((psi_re.float() * inv_n).to(dt), (psi_im.float() * inv_n).to(dt), dt)
        r2_f, i2_f = self._apply_rect_block_pswap(r1, i1)

        c_cp = torch.cos(self.ctrl_phi.float()).unsqueeze(0)
        s_cp = torch.sin(self.ctrl_phi.float()).unsqueeze(0)
        r3 = (c_cp * r2_f - s_cp * i2_f).to(dt)
        i3 = (c_cp * i2_f + s_cp * r2_f).to(dt)

        if not self.training and not torch.compiler.is_compiling():
            n_keep = min(n_tok, WAVE96_MAX_AUDIT_TOKENS)
            self._eval_last_pre_psi = (r3[:n_keep].unsqueeze(0).detach(), i3[:n_keep].unsqueeze(0).detach())

        psi_out_ri = torch.cat((r3.reshape(bsz, seq_t, self.complex_dim), i3.reshape(bsz, seq_t, self.complex_dim)), dim=-1)
        g_raw = self.gate_raw.float()
        gate = (g_raw * g_raw / (1.0 + g_raw * g_raw)).to(dtype=x_ri.dtype)
        return x_ri + gate * psi_out_ri.to(dtype=x_ri.dtype)

    @torch.no_grad()
    def audit_bipartite_rho_a(self, x_ri: Tensor | None = None) -> dict[str, float]:
        """Eval-only exact `rho_A = Psi Psi^H in C^{16 x 16}` purity and von Neumann entropy."""
        if x_ri is not None:
            was_train = self.training
            self.eval()
            _ = self.forward(x_ri)
            if was_train:
                self.train()
        if self._eval_last_pre_psi is None:
            raise RuntimeError("No bipartite matrix state cached; pass `x_ri` or run `forward()` in eval().")
        pre_r, pre_i = self._eval_last_pre_psi
        purity_a, entropy_a = compute_marginal_purity_and_entropy(pre_r, pre_i)
        return {"purity_a": float(purity_a), "entropy_a": float(entropy_a)}


@dataclass(frozen=True)
class Wave98BlockSpec:
    """Configuration for `Wave98QuantumBlock` (`<= 8` fields, Rule 2)."""

    complex_dim: int = 512
    num_heads: int = 8
    window_size: int = 256
    mlp_mode: Wave98MLPMode = Wave98MLPMode.STIEFEL_MODRELU2
    entangler_mode: Wave98EntanglerMode = Wave98EntanglerMode.BIPARTITE_2X16X16
    use_compact_wy: bool = False
    bfloat16_weights: bool = True
    use_triton_attn: bool = True


class Wave98QuantumBlock(nn.Module):
    """Wave 98 genuine quantum block: Flash Born Attn + Compact-WY + Bipartite + Stiefel Kerr MLP."""

    def __init__(self, spec: Wave98BlockSpec, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(spec.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(spec.num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(spec.window_size)
        self.eps = FAT_QUANTUM_NORM_EPS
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
            self.compact_wy: Wave96StableCompactWYHouseholder | None = Wave96StableCompactWYHouseholder.wrap_existing(base_wy)
        else:
            self.compact_wy = None

        if spec.entangler_mode == Wave98EntanglerMode.BIPARTITE_RECT_16X32:
            self.entangler: nn.Module = Wave98RectBipartiteEntangler(
                self.complex_dim, bfloat16_weights=bf16_w
            )
        elif spec.entangler_mode == Wave98EntanglerMode.BIPARTITE_32X32_LIFTED:
            self.entangler = Wave96BipartiteMatrixEntangler(
                Wave96BipartiteConfig(
                    d_c=self.complex_dim,
                    mat_dim=min(32, self.complex_dim),
                    num_mat_heads=1,
                    use_mcweeny=False,
                    bfloat16_weights=bf16_w,
                )
            )
        else:
            self.entangler = Wave96BipartiteMatrixEntangler(
                self.complex_dim, use_mcweeny=False, bfloat16_weights=bf16_w
            )

        if spec.mlp_mode == Wave98MLPMode.WAVE96_BORN_GATED:
            self.mlp: nn.Module = Wave96BornGatedComplexMLP(
                self.complex_dim, mlp_expansion=WAVE96_MLP_EXPANSION_MULT, bfloat16_weights=bf16_w
            )
        else:
            self.mlp = Wave98StiefelKerrComplexMLP(
                self.complex_dim, mode=spec.mlp_mode, mlp_expansion=WAVE96_MLP_EXPANSION_MULT, bfloat16_weights=bf16_w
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
        """Execute 1 Wave 98 quantum block (`<= 8` args, `0` forbidden ops, `0` Dynamo breaks)."""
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
        x = x + self.mlp(x)
        return x


__all__ = [
    "WAVE98_KERR_RAMP_EPS",
    "WAVE98_KERR_THRESH_INIT",
    "WAVE98_READIN_256_PHASES",
    "WAVE98_RECT_BIPARTITE_A",
    "WAVE98_RECT_BIPARTITE_B",
    "Wave98BlockSpec",
    "Wave98EntanglerMode",
    "Wave98MLPMode",
    "Wave98QuantumBlock",
    "Wave98ReadInMode",
    "Wave98RectBipartiteEntangler",
    "Wave98StiefelKerrComplexMLP",
    "Wave98UnitaryInt8ReadIn",
]
