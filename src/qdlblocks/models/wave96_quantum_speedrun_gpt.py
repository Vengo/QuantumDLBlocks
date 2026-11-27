r"""Tensor-Core-Native Quantum-Restored Speedrun Backbone (`Wave 96` / `EXPERIMENT_PLAN_116.md`).

When to Use This Building Block:
- Use `Wave96QuantumSpeedrunGPT` and `Wave96QuantumConfig` for `>= 50%` BF16 MFU, `0` Dynamo
  graph breaks, `0` `complex64`, and `0` forbidden ops (`exp`/`exp2`/`softmax`/`tanh`/`relu`/
  `sigmoid`/`softplus`/`clamp_min`) across both the quantum trunk and Born POVM readout:
  1. `topology_mode="unlooped"` (`12L`, `d_c = 512`, `3:1` hybrid `[256, 256, 256, G]` windows,
     `3`-bank `128`-aligned `int8` VE, LIFO U-Net skips, norm-preserving `Wave96Psi0Highway`).
  2. `topology_mode="looped"` (`Prelude(1) + Core(3)^K + Coda(1)`, `K = 3`, DeepLoop `K^{-1/2}`
     scaling, `FatSU2GeodesicInjector`, `FatLoopStepPhaseConditioner`).
  3. Genuine quantum restoration: `Wave96KroneckerInt8ReadIn` (`INT8_DELTA == 0.0`),
     `Wave96BornGatedComplexMLP` ($U(1)$-equivariant), `Wave96BipartiteMatrixEntangler`
     ($\Psi \in \mathbb{C}^{d \times d}$ with eval-only $\rho_A$ audit), `Wave96ChunkwiseCompactWYHouseholder`
     ($U_1 U_2 \neq U_2 U_1$), and `Wave96BornPOVMReadout` (`50,304`-col `0`-softmax readout/decode).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96` / Rule 6):
- Clean, flag-free per-wave model preserving all Wave 95 and 33 frozen legacy files untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, FatBornAttnMode
from ..kernels.wave96_sparse_bd_attn_custom_op import Wave96SparseBDAttnConfig
from ..layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    FatLoopStepPhaseConditioner,
    FatSU2GeodesicInjector,
    FatTimestepPhaseConditioner,
    ReadoutWeightMode,
    complex_rms_norm,
    rational_sigmoid_01,
)
from ..layers.wave96_born_povm_readout import (
    WAVE96_BORN_POVM_CHUNK_TOKENS,
    WAVE96_PADDED_VOCAB_SIZE,
    WAVE96_VALID_VOCAB_SIZE,
    Wave96BornPOVMConfig,
    Wave96BornPOVMReadout,
)
from ..layers.wave96_quantum_blocks import (
    WAVE96_BIPARTITE_MAT_DIM,
    WAVE96_BOS_TOKEN_ID,
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_MLP_EXPANSION_MULT,
    WAVE96_READIN_PHASE_COLS,
    Wave96BipartiteMatrixEntangler,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96KroneckerInt8ReadIn,
    Wave96Psi0Highway,
    Wave96QuantumBlock,
    Wave96ReadInConfig,
    _complex_bmm_packed,
    _nilpotent_tril_inverse_bmm,
)
from ..layers.wave96_sparse_bd_helpers import (
    WAVE96_BD_HARD_BLOCK_RATIO,
    Wave96SparseBDSpec,
    run_sparse_joint_step,
    sample_middle_band_timesteps,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_DEFAULT_DC: int = 512
WAVE96_DEFAULT_NUM_HEADS: int = 8
WAVE96_DEFAULT_NUM_LAYERS: int = 12
WAVE96_DEFAULT_PRELUDE_LAYERS: int = 1
WAVE96_DEFAULT_CORE_LAYERS: int = 3
WAVE96_DEFAULT_CODA_LAYERS: int = 1
WAVE96_DEFAULT_NUM_LOOPS: int = 3
WAVE96_MASK_TOKEN_ID: int = 50_257
WAVE96_COMPACT_WY_LAYERS: tuple[int, ...] = (3, 9)
WAVE96_V75_WINDOW_SIZE: int = 256
WAVE96_V75_VE_BANKS: int = 3
WAVE96_SKIP_RAW_INIT: float = -1.5
WAVE96_BD_T_MIN: float = 0.05
WAVE96_BD_BLOCK_SIZE: int = 16

TopologyMode = Literal["unlooped", "looped"]
WindowMode = Literal["hybrid_3_1", "uniform"]
DiffusionArmMode = Literal["uniform_random", "absorbing_mask"]


@dataclass(frozen=True)
class Wave96QuantumConfig:
    """Master configuration for `Wave96QuantumSpeedrunGPT` (`Wave 96` / `Plan 116`)."""

    vocab_size: int = WAVE96_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    mask_token_id: int = WAVE96_MASK_TOKEN_ID
    complex_dim: int = WAVE96_DEFAULT_DC
    num_heads: int = WAVE96_DEFAULT_NUM_HEADS
    num_phases: int = WAVE96_READIN_PHASE_COLS
    num_ve_banks: int = WAVE96_V75_VE_BANKS
    topology_mode: TopologyMode = "unlooped"
    num_layers: int = WAVE96_DEFAULT_NUM_LAYERS
    prelude_layers: int = WAVE96_DEFAULT_PRELUDE_LAYERS
    core_layers: int = WAVE96_DEFAULT_CORE_LAYERS
    coda_layers: int = WAVE96_DEFAULT_CODA_LAYERS
    num_loops: int = WAVE96_DEFAULT_NUM_LOOPS
    mlp_expansion: float = WAVE96_MLP_EXPANSION_MULT
    bipartite_dim: int = WAVE96_BIPARTITE_MAT_DIM
    use_mcweeny: bool = False
    householder_dim: int = WAVE96_COMPACT_WY_HEAD_DIM
    compact_wy_layers: tuple[int, ...] = WAVE96_COMPACT_WY_LAYERS
    window_size: int = WAVE96_V75_WINDOW_SIZE
    window_mode: WindowMode = "hybrid_3_1"
    max_seq_len: int = 2048
    rope_base: float = FAT_QUANTUM_ROPE_BASE
    readout_mode: ReadoutWeightMode = "untied"
    readout_chunk_tokens: int = WAVE96_BORN_POVM_CHUNK_TOKENS
    use_v75_upgrades: bool = True
    use_unet_skips: bool = True
    use_entangler: bool = True
    use_compact_wy: bool = True
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    use_triton_ce: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS

    def __post_init__(self) -> None:
        if self.complex_dim % self.num_heads != 0:
            raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by num_heads ({self.num_heads})")
        if self.vocab_size % 128 != 0:
            raise ValueError(f"vocab_size ({self.vocab_size}) must be 128-aligned for Tensor Cores")
        if not (self.valid_vocab_size <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"mask_token_id ({self.mask_token_id}) must lie in [{self.valid_vocab_size}, {self.vocab_size})")

    @property
    def real_dim(self) -> int:
        return 2 * int(self.complex_dim)

    @property
    def head_dim(self) -> int:
        return int(self.complex_dim) // int(self.num_heads)

    @property
    def effective_depth(self) -> int:
        if self.topology_mode == "looped":
            return int(self.prelude_layers + self.core_layers * self.num_loops + self.coda_layers)
        return int(self.num_layers)


@dataclass
class Wave96KVCache:
    """Mutable KV + Compact-WY + read-in prefix cache for AR & parallel block decoding."""

    k_re: dict[int, Tensor] = field(default_factory=dict)
    k_im: dict[int, Tensor] = field(default_factory=dict)
    v_re: dict[int, Tensor] = field(default_factory=dict)
    v_im: dict[int, Tensor] = field(default_factory=dict)
    wy_s_re: dict[int, Tensor] = field(default_factory=dict)
    wy_s_im: dict[int, Tensor] = field(default_factory=dict)
    doc_ids: Tensor | None = None
    wy_doc_end: Tensor | None = None
    prev_readin_re: Tensor | None = None
    prev_readin_im: Tensor | None = None
    prev_doc_ids: Tensor | None = None
    cached_len: int = 0


def compute_wave96_doc_ids(idx: Tensor, bos_token_id: int = WAVE96_BOS_TOKEN_ID) -> Tensor:
    """Compute `<BOS>`-delimited document IDs `(B, T)` (`int64`, `0` forbidden ops)."""
    return (idx == int(bos_token_id)).to(torch.int64).cumsum(dim=1)


def _v75_window_schedule(
    effective_depth: int,
    base_win: int,
    window_mode: WindowMode = "hybrid_3_1",
) -> tuple[int, ...]:
    """Unified `3:1` `[256, 256, 256, G]` or uniform sliding-window schedule (`0` = global)."""
    if base_win <= 0:
        return tuple(0 for _ in range(effective_depth))
    if window_mode == "uniform":
        return tuple(int(base_win) for _ in range(effective_depth))
    return tuple(0 if (v_idx % 4 == 3 or v_idx == effective_depth - 1) else int(base_win) for v_idx in range(effective_depth))


def _inv_rec_tril_complex(m_re: Tensor, m_im: Tensor, chunk_size: int) -> tuple[Tensor, Tensor]:
    """Invert `(I - M)` for strictly lower-triangular `C x C` `M` via recursive `2x2` block solve.

    Why It Was Built (`Wave 96` / `EXPERIMENT_PLAN_116.md` M2 NaN Fix):
    - `_nilpotent_tril_inverse_bmm` forms `(I + M)(I + M^2)(I + M^4)(I + M^8)` in `bfloat16`; its
      intermediate `M^8` terms suffer `44M-17B` autograd cancellation and non-unitary `> 65504`
      Hillis-Steele blow-up at `theta_wy >= 0.5`. Recursive `16 -> 8 -> 4` block inversion in
      `float32`/`float64` uses exact `X_10 = X_1 M_10 X_0` with `0` `M^8` powers.
    """
    if chunk_size <= 4 or (chunk_size % 2) != 0:
        inv_r, inv_i = _nilpotent_tril_inverse_bmm(m_re, m_im, chunk_size)
        return inv_r.contiguous().clone(), inv_i.contiguous().clone()
    mid = chunk_size // 2
    x0_r, x0_i = _inv_rec_tril_complex(m_re[:, :mid, :mid], m_im[:, :mid, :mid], mid)
    x1_r, x1_i = _inv_rec_tril_complex(m_re[:, mid:, mid:], m_im[:, mid:, mid:], mid)
    t_r, t_i = _complex_bmm_packed(m_re[:, mid:, :mid], m_im[:, mid:, :mid], x0_r, x0_i)
    x10_r, x10_i = _complex_bmm_packed(x1_r, x1_i, t_r, t_i)
    zeros = x0_r.new_zeros(x0_r.shape)
    inv_re = torch.cat((torch.cat((x0_r, zeros), dim=-1), torch.cat((x10_r, x1_r), dim=-1)), dim=-2)
    inv_im = torch.cat((torch.cat((x0_i, zeros), dim=-1), torch.cat((x10_i, x1_i), dim=-1)), dim=-2)
    return inv_re, inv_im


@torch.library.custom_op("qdlblocks::wave96_tril_inv_complex", mutates_args=())
def _wave96_tril_inv_op(m_re: Tensor, m_im: Tensor, chunk_size: int) -> tuple[Tensor, Tensor]:
    """Zero-graph-break `(I - M)^{-1}` custom op avoiding Inductor recursive-BMM bloat."""
    return _inv_rec_tril_complex(m_re, m_im, int(chunk_size))


@_wave96_tril_inv_op.register_fake
def _wave96_tril_inv_fake(m_re: Tensor, m_im: Tensor, chunk_size: int) -> tuple[Tensor, Tensor]:
    _ = (m_im, chunk_size)
    return torch.empty_like(m_re), torch.empty_like(m_re)


def _wave96_tril_inv_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    _ = inputs
    ctx.save_for_backward(output[0], output[1])


def _wave96_tril_inv_bwd(ctx: Any, gx_r: Tensor, gx_i: Tensor) -> tuple[Tensor, Tensor, None]:
    """Exact 2-BMM adjoint `dM = tril(X^H G X^H, -1)` (`O(1)` vs `17B` Neumann cancellation)."""
    xr, xi = ctx.saved_tensors
    xht_r, xht_i = xr.transpose(-1, -2), -xi.transpose(-1, -2)
    t_r, t_i = _complex_bmm_packed(xht_r, xht_i, gx_r, gx_i)
    dm_r, dm_i = _complex_bmm_packed(t_r, t_i, xht_r, xht_i)
    return dm_r.tril(-1), dm_i.tril(-1), None


_wave96_tril_inv_op.register_autograd(_wave96_tril_inv_bwd, setup_context=_wave96_tril_inv_setup)


def _block_tril_inverse_complex(m_re: Tensor, m_im: Tensor, chunk_size: int) -> tuple[Tensor, Tensor]:
    """Dispatch `(I - M)^{-1}` via `custom_op` under compile and `_inv_rec` under dispatch tools."""
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    if dispatch_active:
        return _inv_rec_tril_complex(m_re, m_im, chunk_size)
    return _wave96_tril_inv_op(m_re, m_im, int(chunk_size))


class Wave96StableCompactWYHouseholder(Wave96ChunkwiseCompactWYHouseholder):
    """Numerically exact `float32`-inverted `Wave96ChunkwiseCompactWYHouseholder` (`0` `M^8` blow-up)."""

    @classmethod
    def wrap_existing(cls, orig: Wave96ChunkwiseCompactWYHouseholder) -> Wave96StableCompactWYHouseholder:
        """Reuse initialized `proj_k`, `alpha_gate_proj`, and `theta_wy` with zero RNG/state drift."""
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst.complex_dim = int(orig.complex_dim)
        inst.head_dim = int(orig.head_dim)
        inst.num_heads = int(orig.num_heads)
        inst.chunk_size = int(orig.chunk_size)
        inst.eps = float(orig.eps)
        inst.proj_k = orig.proj_k
        inst.alpha_gate_proj = orig.alpha_gate_proj
        inst.theta_wy = orig.theta_wy
        return inst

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
        """Run causal chunkwise Compact-WY using `acc_dt` recursive `16->8->4` block inversion."""
        bsz, h_h, seq_t, d_h = psi_re.shape
        work_dt = psi_re.dtype
        acc_dt = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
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
        tr_c = tau_re.reshape(n_bh, n_blk, c_sz).to(acc_dt)
        ti_c = tau_im.reshape(n_bh, n_blk, c_sz).to(acc_dt)
        doc_c = doc_pad.unsqueeze(1).expand(bsz, h_h, t_pad).reshape(n_bh, n_blk, c_sz)

        gram_re = (torch.matmul(v_r, v_r.transpose(-1, -2)) + torch.matmul(v_i, v_i.transpose(-1, -2))).to(acc_dt)
        gram_im = (torch.matmul(v_r, v_i.transpose(-1, -2)) - torch.matmul(v_i, v_r.transpose(-1, -2))).to(acc_dt)
        same_doc = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
        tril_strict = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=-1)
        tril_diag = torch.tril(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)
        triu_diag = torch.triu(torch.ones((c_sz, c_sz), device=psi_re.device, dtype=torch.bool), diagonal=0)

        l_mask = same_doc & tril_strict.unsqueeze(0).unsqueeze(0)
        l_re = torch.where(l_mask, gram_re, gram_re.new_zeros(()))
        l_im = torch.where(l_mask, gram_im, gram_im.new_zeros(()))
        m_re = (tr_c.unsqueeze(-1) * l_re - ti_c.unsqueeze(-1) * l_im).reshape(n_bh * n_blk, c_sz, c_sz)
        m_im = (tr_c.unsqueeze(-1) * l_im + ti_c.unsqueeze(-1) * l_re).reshape(n_bh * n_blk, c_sz, c_sz)
        inv_re, inv_im = _block_tril_inverse_complex(m_re, m_im, c_sz)
        inv_re = inv_re.view(n_bh, n_blk, c_sz, c_sz)
        inv_im = inv_im.view(n_bh, n_blk, c_sz, c_sz)

        t_mask = same_doc & tril_diag.unsqueeze(0).unsqueeze(0)
        t_re = torch.where(t_mask, inv_re * tr_c.unsqueeze(-2) - inv_im * ti_c.unsqueeze(-2), inv_re.new_zeros(())).to(work_dt)
        t_im = torch.where(t_mask, inv_re * ti_c.unsqueeze(-2) + inv_im * tr_c.unsqueeze(-2), inv_im.new_zeros(())).to(work_dt)

        eye_d = torch.eye(d_h, device=psi_re.device, dtype=work_dt).view(1, 1, d_h, d_h).expand(n_bh, n_blk, -1, -1)
        end_m = (doc_c == doc_c[:, :, -1:]).to(work_dt).unsqueeze(-1)
        ve_r = (v_r * end_m).reshape(n_bh * n_blk, c_sz, d_h)
        ve_i = (v_i * end_m).reshape(n_bh * n_blk, c_sz, d_h)
        tc_r_f, tc_i_f = t_re.reshape(n_bh * n_blk, c_sz, c_sz), t_im.reshape(n_bh * n_blk, c_sz, c_sz)
        tvh_r, tvh_i = _complex_bmm_packed(tc_r_f, tc_i_f, ve_r, -ve_i)
        q_r_upd, q_i_upd = _complex_bmm_packed(ve_r.transpose(-1, -2), ve_i.transpose(-1, -2), tvh_r, tvh_i)
        q_r = eye_d + q_r_upd.view(n_bh, n_blk, d_h, d_h)
        q_i = q_i_upd.view(n_bh, n_blk, d_h, d_h)

        s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
        single = (doc_c == s_doc.unsqueeze(-1)).all(dim=-1)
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
                sr_scan.reshape(n_bh * n_blk, d_h, d_h), si_scan.reshape(n_bh * n_blk, d_h, d_h),
                seed_r.reshape(n_bh * n_blk, d_h, d_h), seed_i.reshape(n_bh * n_blk, d_h, d_h),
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

        p_rf, p_if = p_r.reshape(n_bh * n_blk, c_sz, d_h), p_i.reshape(n_bh * n_blk, c_sz, d_h)
        v_rf, v_if = v_r.reshape(n_bh * n_blk, c_sz, d_h), v_i.reshape(n_bh * n_blk, c_sz, d_h)
        dc_f = doc_c.reshape(n_bh * n_blk, c_sz)
        carry_m = ((dc_f == prev_end.reshape(n_bh * n_blk, 1)) & (dc_f == s_doc.reshape(n_bh * n_blk, 1))).unsqueeze(-1)
        car_r, car_i = _complex_bmm_packed(p_rf, p_if, s_in_r.transpose(-1, -2), s_in_i.transpose(-1, -2))
        p_eff_r, p_eff_i = torch.where(carry_m, car_r, p_rf), torch.where(carry_m, car_i, p_if)

        a_r, a_i = _complex_bmm_packed(v_rf, -v_if, p_eff_r.transpose(-1, -2), p_eff_i.transpose(-1, -2))
        sd_f = same_doc.reshape(n_bh * n_blk, c_sz, c_sz)
        a_r, a_i = torch.where(sd_f, a_r, a_r.new_zeros(())), torch.where(sd_f, a_i, a_i.new_zeros(()))
        w_r_raw, w_i_raw = _complex_bmm_packed(tc_r_f, tc_i_f, a_r, a_i)
        w_r = torch.where(triu_diag.unsqueeze(0), w_r_raw, a_r.new_zeros(()))
        w_i = torch.where(triu_diag.unsqueeze(0), w_i_raw, a_i.new_zeros(()))
        upd_r, upd_i = _complex_bmm_packed(w_r.transpose(-1, -2), w_i.transpose(-1, -2), v_rf, v_if)

        y_re = (p_eff_r + upd_r).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
        y_im = (p_eff_i + upd_i).view(bsz, h_h, t_pad, d_h)[:, :, :seq_t]
        return y_re, y_im, s_out_r[:, -1].view(bsz, h_h, d_h, d_h), s_out_i[:, -1].view(bsz, h_h, d_h, d_h), doc_ids[:, seq_t - 1]


def _install_stable_compact_wy_(blocks: nn.ModuleList) -> None:
    """Wrap block `compact_wy` modules with `Wave96StableCompactWYHouseholder` in-place."""
    for blk in blocks:
        if getattr(blk, "compact_wy", None) is not None:
            blk.compact_wy = Wave96StableCompactWYHouseholder.wrap_existing(blk.compact_wy)  # type: ignore[arg-type]


class Wave96QuantumSpeedrunGPT(nn.Module):
    """Quantum-restored `>= 50%` BF16 MFU LM supporting Unlooped `12L` & Looped `K=3` (`Wave 96`)."""

    def __init__(self, cfg: Wave96QuantumConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else Wave96QuantumConfig()
        self.complex_dim = int(self.cfg.complex_dim)
        self.real_dim = int(self.cfg.real_dim)
        self.embed_dim = self.real_dim
        self.num_layers = self.cfg.effective_depth
        self.num_heads = int(self.cfg.num_heads)
        self.bos_token_id = int(self.cfg.bos_token_id)
        self.window_schedule: tuple[int, ...] = _v75_window_schedule(
            self.num_layers, self.cfg.window_size, self.cfg.window_mode
        )

        self.read_in = Wave96KroneckerInt8ReadIn(
            Wave96ReadInConfig(
                d_c=self.complex_dim,
                vocab_size=self.cfg.vocab_size,
                valid_vocab_size=self.cfg.valid_vocab_size,
                bos_token_id=self.cfg.bos_token_id,
                eps=self.cfg.eps,
            )
        )
        n_ve = max(0, int(self.cfg.num_ve_banks))
        if self.cfg.topology_mode == "looped":
            n_ve = min(n_ve, int(self.cfg.prelude_layers) + int(self.cfg.coda_layers))
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    complex_dim=self.complex_dim,
                    num_phases=self.cfg.num_phases,
                    vocab_size=self.cfg.vocab_size,
                    bfloat16_weights=self.cfg.bfloat16_weights,
                )
                for _ in range(n_ve)
            ]
        )
        self.rope = Wave96ComplexRoPE(
            head_dim=self.cfg.head_dim,
            max_seq_len=max(2048, self.cfg.max_seq_len),
            base=self.cfg.rope_base,
        )
        self.time_cond = FatTimestepPhaseConditioner(self.complex_dim)
        self.psi0_highway: Wave96Psi0Highway | None = (
            Wave96Psi0Highway(self.complex_dim, self.num_layers, eps=self.cfg.eps)
            if self.cfg.use_v75_upgrades
            else None
        )

        wy_set = set(int(i) for i in self.cfg.compact_wy_layers)
        if self.cfg.topology_mode == "looped":
            self.blocks = nn.ModuleList()
            self.prelude_blocks = nn.ModuleList(
                [
                    Wave96QuantumBlock(self.cfg, i, window_size=self.window_schedule[i], use_compact_wy=False)
                    for i in range(self.cfg.prelude_layers)
                ]
            )
            wy_core_idx = min(1, max(0, self.cfg.core_layers - 1))
            self.core_blocks = nn.ModuleList(
                [
                    Wave96QuantumBlock(
                        self.cfg,
                        i,
                        window_size=self.window_schedule[min(self.cfg.prelude_layers + i, self.num_layers - 1)],
                        use_compact_wy=bool(self.cfg.use_compact_wy and i == wy_core_idx),
                    )
                    for i in range(self.cfg.core_layers)
                ]
            )
            coda_base = self.cfg.prelude_layers + self.cfg.core_layers * self.cfg.num_loops
            self.coda_blocks = nn.ModuleList(
                [
                    Wave96QuantumBlock(
                        self.cfg,
                        i,
                        window_size=self.window_schedule[min(coda_base + i, self.num_layers - 1)],
                        use_compact_wy=False,
                    )
                    for i in range(self.cfg.coda_layers)
                ]
            )
            self.loop_injector: FatSU2GeodesicInjector | None = FatSU2GeodesicInjector(
                self.complex_dim, max_loops=max(4, self.cfg.num_loops), bfloat16_weights=self.cfg.bfloat16_weights
            )
            self.loop_phase: FatLoopStepPhaseConditioner | None = FatLoopStepPhaseConditioner(
                max_loops=max(4, self.cfg.num_loops), complex_dim=self.complex_dim
            )
            self.register_parameter("skip_weights", None)
        else:
            self.blocks = nn.ModuleList(
                [
                    Wave96QuantumBlock(
                        self.cfg,
                        i,
                        window_size=self.window_schedule[i],
                        use_compact_wy=bool(self.cfg.use_compact_wy and i in wy_set),
                    )
                    for i in range(self.cfg.num_layers)
                ]
            )
            self.prelude_blocks = nn.ModuleList()
            self.core_blocks = nn.ModuleList()
            self.coda_blocks = nn.ModuleList()
            self.loop_injector = None
            self.loop_phase = None
            n_half = self.cfg.num_layers // 2
            if self.cfg.use_v75_upgrades and self.cfg.use_unet_skips:
                self.skip_weights: nn.Parameter | None = nn.Parameter(
                    torch.full((max(1, n_half),), WAVE96_SKIP_RAW_INIT, dtype=torch.float32)
                )
            else:
                self.register_parameter("skip_weights", None)

        self.readout = Wave96BornPOVMReadout(
            Wave96BornPOVMConfig(
                d_c=self.complex_dim,
                vocab_size=self.cfg.vocab_size,
                valid_vocab_size=self.cfg.valid_vocab_size,
                chunk_tokens=self.cfg.readout_chunk_tokens,
                weight_mode=self.cfg.readout_mode,
                bfloat16_weights=self.cfg.bfloat16_weights,
            )
        )
        _install_stable_compact_wy_(self.blocks)
        _install_stable_compact_wy_(self.core_blocks)
        self._compiled_backbone_fn: Any = None
        self._compiled_sparse_joint_fn: Any = None

    def enable_compiled_backbone(self, dynamic: bool = False) -> None:
        """Compile the full AR quantum trunk with `0` Dynamo graph breaks."""
        self._compiled_backbone_fn = torch.compile(self._run_ar_trunk_eager, dynamic=dynamic)

    def enable_compiled_sparse_joint(self, dynamic: bool = False) -> None:
        """Compile the sparse `[x_0 || z_t]` joint BD trunk with `0` Dynamo graph breaks."""
        self._compiled_sparse_joint_fn = torch.compile(self._run_sparse_joint_trunk_eager, dynamic=dynamic)

    @staticmethod
    def _resolve_layer_attn_cfg(attn_cfg_override: Any, win_v: int) -> Any:
        if isinstance(attn_cfg_override, tuple):
            return (replace(attn_cfg_override[0], window_size=int(win_v)), attn_cfg_override[1], attn_cfg_override[2])
        if attn_cfg_override is not None:
            return replace(attn_cfg_override, window_size=int(win_v))
        return None

    def _ve_for_layer(self, layer_idx: int, total_layers: int, ve_list: list[Tensor]) -> Tensor | None:
        n_ve = len(ve_list)
        if n_ve == 0:
            return None
        if layer_idx < n_ve:
            return ve_list[layer_idx]
        if layer_idx >= total_layers - n_ve:
            return ve_list[layer_idx - (total_layers - n_ve)]
        return None

    def _run_trunk_blocks(
        self,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor,
        ve_list: list[Tensor] | None = None,
        attn_cfg_override: FatBornAttnConfig | tuple[Any, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Run unlooped U-Net or looped `Prelude + Core^K + Coda` quantum-restored trunk."""
        x = x_0
        ves = ve_list or []
        n_win = len(self.window_schedule)
        if self.cfg.topology_mode == "looped":
            v_idx = 0
            for i_p, blk in enumerate(self.prelude_blocks):
                if self.psi0_highway is not None:
                    x = self.psi0_highway(x, x_0, v_idx)
                ve_p = ves[i_p] if i_p < len(ves) else None
                win_p = self.window_schedule[min(v_idx, n_win - 1)]
                step_cfg = self._resolve_layer_attn_cfg(attn_cfg_override, win_p)
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=step_cfg, ve_ri=ve_p, resid_scale=1.0)
                v_idx += 1
            x_pre = x
            k_loops = max(1, int(self.cfg.num_loops))
            deeploop_scale = 1.0 / math.sqrt(float(k_loops))
            for k_idx in range(k_loops):
                if k_idx > 0 and self.loop_injector is not None:
                    x = self.loop_injector(x, x_pre, k_idx)
                if self.loop_phase is not None:
                    x = self.loop_phase(x, k_idx)
                for blk in self.core_blocks:
                    if self.psi0_highway is not None:
                        x = self.psi0_highway(x, x_0, v_idx)
                    win_c = self.window_schedule[min(v_idx, n_win - 1)]
                    step_cfg = self._resolve_layer_attn_cfg(attn_cfg_override, win_c) or FatBornAttnConfig(
                        mode="pure_ar", window_size=win_c, eps=self.cfg.eps, use_triton=self.cfg.use_triton_attn,
                    )
                    x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=step_cfg, ve_ri=None, resid_scale=deeploop_scale)
                    v_idx += 1
            for i_c, blk in enumerate(self.coda_blocks):
                if self.psi0_highway is not None:
                    x = self.psi0_highway(x, x_0, v_idx)
                ve_c = ves[-(i_c + 1)] if i_c < len(ves) else None
                win_d = self.window_schedule[min(v_idx, n_win - 1)]
                step_cfg = self._resolve_layer_attn_cfg(attn_cfg_override, win_d)
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=step_cfg, ve_ri=ve_c, resid_scale=1.0)
                v_idx += 1
            return complex_rms_norm(x, eps=self.cfg.eps)

        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states and self.skip_weights is not None:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            if self.psi0_highway is not None:
                x = self.psi0_highway(x, x_0, idx_l)
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            win_l = self.window_schedule[min(idx_l, n_win - 1)]
            step_cfg = self._resolve_layer_attn_cfg(attn_cfg_override, win_l)
            x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=step_cfg, ve_ri=ve_l, resid_scale=1.0)
            if idx_l < n_half and self.skip_weights is not None:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def _run_ar_trunk_eager(self, idx: Tensor) -> Tensor:
        """Pure-tensor causal AR quantum trunk `(B, T) -> (B, T, 2*d_c)` (`0` graph breaks)."""
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        x_0 = self.read_in(idx, apply_smear=True, doc_ids=doc_ids)
        ve_list = [bank(idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        return self._run_trunk_blocks(x_0, cos_4d, sin_4d, doc_ids, ve_list=ve_list, attn_cfg_override=None)

    def _run_sparse_joint_trunk_eager(
        self,
        x0_tok: Tensor,
        zt_tok: Tensor,
        t_noisy: Tensor,
        pos_offsets: Tensor,
        z_block_orig_idx: Tensor,
        base_doc_ids: Tensor,
        wy_doc_ids: Tensor,
        block_size: int,
    ) -> Tensor:
        """Pure-tensor sparse `[x_0 || z_t]` quantum trunk (`<= 8` args, `0` graph breaks)."""
        base_len = x0_tok.size(1)
        h_clean = self.read_in(x0_tok, apply_smear=True, doc_ids=base_doc_ids[:, :base_len])
        h_noisy = self.time_cond(self.read_in(zt_tok, apply_smear=False, doc_ids=None), t_noisy)
        x_0 = torch.cat((h_clean, h_noisy), dim=1)
        tok_cat = torch.cat((x0_tok, zt_tok), dim=1)
        ve_list = [bank(tok_cat) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin_by_positions(pos_offsets, dtype=x_0.dtype)
        sp_cfg = Wave96SparseBDAttnConfig(
            mode="sparse_joint",
            window_size=self.cfg.window_size,
            block_size=int(block_size),
            base_seq_len=base_len,
            eps=self.cfg.eps,
            use_triton=self.cfg.use_triton_attn,
        )
        return self._run_trunk_blocks(
            x_0,
            cos_4d,
            sin_4d,
            base_doc_ids,
            ve_list=ve_list,
            attn_cfg_override=(sp_cfg, z_block_orig_idx, wy_doc_ids),
        )

    def _run_sparse_joint_trunk(
        self,
        x0_tok: Tensor,
        zt_tok: Tensor,
        t_noisy: Tensor,
        pos_offsets: Tensor,
        z_block_orig_idx: Tensor,
        base_doc_ids: Tensor,
        wy_doc_ids: Tensor,
        block_size: int,
    ) -> Tensor:
        """Dispatch compiled sparse joint trunk when active and not under dispatch tools."""
        if self._compiled_sparse_joint_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            return self._compiled_sparse_joint_fn(
                x0_tok, zt_tok, t_noisy, pos_offsets, z_block_orig_idx, base_doc_ids, wy_doc_ids, int(block_size)
            )
        return self._run_sparse_joint_trunk_eager(
            x0_tok, zt_tok, t_noisy, pos_offsets, z_block_orig_idx, base_doc_ids, wy_doc_ids, int(block_size)
        )

    def forward_sparse_joint(
        self,
        x0_ids: Tensor,
        surprise_scores: Tensor | None = None,
        y_ar: Tensor | None = None,
        block_size: int = WAVE96_BD_BLOCK_SIZE,
        canvas_ratio: float = WAVE96_BD_HARD_BLOCK_RATIO,
        t_sampler: Callable[[tuple[int, ...]], Tensor] | None = None,
        arm: DiffusionArmMode = "absorbing_mask",
        use_nelbo_weight: bool = True,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Run sparse hard-block Joint AR+BD step (`<= 8` args, detached surprise)."""
        spec = Wave96SparseBDSpec(
            block_size=int(block_size),
            canvas_ratio=float(canvas_ratio),
            arm=arm,
            use_nelbo_weight=bool(use_nelbo_weight),
        )
        return run_sparse_joint_step(self, x0_ids, surprise_scores=surprise_scores, y_ar=y_ar, spec=spec, t_sampler=t_sampler)

    def forward_features(self, idx: Tensor) -> Tensor:
        """Compute final normalized quantum trunk features `(B, T, 2*d_c)` (compiled when active)."""
        if self._compiled_backbone_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            return self._compiled_backbone_fn(idx)
        return self._run_ar_trunk_eager(idx)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        """Official evaluator interface (`evaluate_qubit_ensemble_rep64k` / `shard0_validation`)."""
        return self.forward_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Compute causal AR training loss via compiled trunk + Born POVM readout."""
        h = self.forward_features(idx)
        loss = self.readout.forward_loss(h, targets, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
        return loss, {}

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Standard `(probs_or_none, loss_or_none)` interface (`0` forbidden ops)."""
        h = self.forward_features(idx)
        loss = (
            self.readout.forward_loss(h, targets, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
            if targets is not None
            else None
        )
        probs = self.readout.compute_valid_probs(h, read_in=self.read_in) if return_logits else None
        return probs, loss

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE96_BORN_POVM_CHUNK_TOKENS,
    ) -> tuple[float, float, int]:
        """Official `10.49M` Shard-0 & `Rep64K` Born-POVM evaluation interface."""
        return self.readout.eval_chunked_logits_loss_top1(
            h_read, targets, eval_chunk_size=eval_chunk_size, read_in=self.read_in
        )

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.readout.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Export all `Int8EquatorialPhaseTable` tables to lossless `int8` codes."""
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()  # type: ignore[union-attr]
        if self.loop_phase is not None:
            out["loop_phase"] = self.loop_phase.phase_table.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, codes: dict[str, Tensor]) -> None:
        """Reload exported `int8` phase codes with exact `INT8_DELTA == 0.0`."""
        self.read_in.phase_table.load_int8_(codes["read_in"])
        for i, bank in enumerate(self.ve_banks):
            k = f"ve_{i}"
            if k in codes:
                bank.phase_table.load_int8_(codes[k])  # type: ignore[union-attr]
        if self.loop_phase is not None and "loop_phase" in codes:
            self.loop_phase.phase_table.load_int8_(codes["loop_phase"])

    @torch.no_grad()
    def audit_bipartite_entanglement(self, idx: Tensor) -> dict[str, Any]:
        """Eval-only `rho_A = Psi Psi^H` purity & von Neumann entropy audit across layers."""
        was_train = self.training
        self.eval()
        _ = self.extract_readout_features(idx)
        purities: list[float] = []
        entropies: list[float] = []
        per_layer: list[dict[str, float]] = []
        for mod in self.modules():
            if isinstance(mod, Wave96BipartiteMatrixEntangler) and mod._eval_last_pre_psi is not None:
                stats = mod.audit_bipartite_rho_a()
                purities.append(stats["purity_a"])
                entropies.append(stats["entropy_a"])
                per_layer.append(stats)
        if was_train:
            self.train()
        n_ent = max(1, len(purities))
        return {
            "num_entanglers": len(purities),
            "mean_purity_a": sum(purities) / float(n_ent),
            "mean_entropy_a": sum(entropies) / float(n_ent),
            "per_layer": per_layer,
        }

    @torch.no_grad()
    def _compute_kv_read_in(
        self,
        idx_chunk: Tensor,
        chunk_docs: Tensor,
        kv_cache: Wave96KVCache,
        apply_smear: bool,
        commit_cache: bool,
    ) -> Tensor:
        """Compute KV-cached read-in with `<BOS>`-isolated smear across `seq_q == 1` & block seams."""
        bsz, seq_q = idx_chunk.shape
        out_dt = (
            torch.bfloat16
            if (idx_chunk.is_cuda and (torch.is_autocast_enabled() or self.read_in.smear_gate_raw.is_cuda))
            else torch.float32
        )
        psi_re, psi_im = self.read_in.compute_raw_ket(idx_chunk)
        psi_re_s, psi_im_s = psi_re, psi_im
        if apply_smear:
            g_raw = self.read_in.smear_gate_raw.float()
            g_rat = g_raw * torch.rsqrt(1.0 + g_raw * g_raw)
            if kv_cache.prev_readin_re is not None and kv_cache.prev_readin_im is not None and kv_cache.prev_doc_ids is not None:
                prev_re = torch.cat((kv_cache.prev_readin_re, psi_re[:, :-1]), dim=1)
                prev_im = torch.cat((kv_cache.prev_readin_im, psi_im[:, :-1]), dim=1)
                prev_docs = torch.cat((kv_cache.prev_doc_ids, chunk_docs[:, :-1]), dim=1)
                keep = (idx_chunk != self.bos_token_id) & (chunk_docs == prev_docs)
            else:
                prev_re = torch.cat((psi_re.new_zeros((bsz, 1, self.complex_dim)), psi_re[:, :-1]), dim=1)
                prev_im = torch.cat((psi_im.new_zeros((bsz, 1, self.complex_dim)), psi_im[:, :-1]), dim=1)
                keep = idx_chunk != self.bos_token_id
                if seq_q > 1:
                    same_d = torch.ones_like(keep)
                    same_d[:, 1:] = chunk_docs[:, 1:] == chunk_docs[:, :-1]
                    keep = keep & same_d
                keep[:, 0] = False
            mask_3d = keep.unsqueeze(-1)
            psi_re_s = psi_re + g_rat * torch.where(mask_3d, prev_re, prev_re.new_zeros(()))
            psi_im_s = psi_im + g_rat * torch.where(mask_3d, prev_im, prev_im.new_zeros(()))
        if commit_cache:
            kv_cache.prev_readin_re = psi_re[:, -1:].detach()
            kv_cache.prev_readin_im = psi_im[:, -1:].detach()
            kv_cache.prev_doc_ids = chunk_docs[:, -1:].detach()
        return complex_rms_norm(torch.cat((psi_re_s, psi_im_s), dim=-1).to(dtype=out_dt), eps=self.cfg.eps)

    @torch.no_grad()
    def _step_kv_cached_trunk(
        self,
        idx_chunk: Tensor,
        t_steps: Tensor | None,
        kv_cache: Wave96KVCache,
        mode: FatBornAttnMode,
        commit_cache: bool,
    ) -> Tensor:
        """Run trunk over `idx_chunk` using `Wave96KVCache` for AR or block denoising."""
        p_len = kv_cache.cached_len
        seq_q = idx_chunk.size(1)
        chunk_docs = compute_wave96_doc_ids(idx_chunk, self.bos_token_id)
        if kv_cache.doc_ids is not None and p_len > 0:
            last_doc = kv_cache.doc_ids[:, p_len - 1 : p_len]
            chunk_docs = chunk_docs + last_doc
            full_docs = torch.cat((kv_cache.doc_ids[:, :p_len], chunk_docs), dim=1)
        else:
            full_docs = chunk_docs
        prev_docs = kv_cache.doc_ids
        kv_cache.doc_ids = full_docs

        x_0 = self._compute_kv_read_in(idx_chunk, chunk_docs, kv_cache, apply_smear=(t_steps is None), commit_cache=commit_cache)
        x_0 = self.time_cond(x_0, t_steps)
        ve_list = [bank(idx_chunk) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(seq_q, dtype=x_0.dtype, offset=p_len)
        x = x_0

        if self.cfg.topology_mode == "looped":
            c_idx = 0
            n_win = len(self.window_schedule)
            for i_p, blk in enumerate(self.prelude_blocks):
                if self.psi0_highway is not None:
                    x = self.psi0_highway(x, x_0, c_idx)
                ve_p = ve_list[i_p] if i_p < len(ve_list) else None
                win_p = self.window_schedule[min(c_idx, n_win - 1)]
                x = blk.forward_kv_cached(
                    x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache, win_p), ve_ri=ve_p, resid_scale=1.0
                )
                c_idx += 1
            x_pre = x
            k_loops = max(1, int(self.cfg.num_loops))
            deeploop_scale = 1.0 / math.sqrt(float(k_loops))
            for k_idx in range(k_loops):
                if k_idx > 0 and self.loop_injector is not None:
                    x = self.loop_injector(x, x_pre, k_idx)
                if self.loop_phase is not None:
                    x = self.loop_phase(x, k_idx)
                for blk in self.core_blocks:
                    if self.psi0_highway is not None:
                        x = self.psi0_highway(x, x_0, c_idx)
                    win_c = self.window_schedule[min(c_idx, n_win - 1)]
                    x = blk.forward_kv_cached(
                        x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache, win_c), ve_ri=None, resid_scale=deeploop_scale
                    )
                    c_idx += 1
            for i_c, blk in enumerate(self.coda_blocks):
                if self.psi0_highway is not None:
                    x = self.psi0_highway(x, x_0, c_idx)
                ve_c = ve_list[-(i_c + 1)] if i_c < len(ve_list) else None
                win_d = self.window_schedule[min(c_idx, n_win - 1)]
                x = blk.forward_kv_cached(
                    x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache, win_d), ve_ri=ve_c, resid_scale=1.0
                )
                c_idx += 1
        else:
            n_tot = len(self.blocks)
            n_half = n_tot // 2
            enc_states: list[Tensor] = []
            for idx_l, blk in enumerate(self.blocks):
                if idx_l >= n_half and enc_states and self.skip_weights is not None:
                    sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                    x = x + sk * enc_states.pop()
                if self.psi0_highway is not None:
                    x = self.psi0_highway(x, x_0, idx_l)
                ve_l = self._ve_for_layer(idx_l, n_tot, ve_list)
                x = blk.forward_kv_cached(
                    x, x_0, cos_4d, sin_4d, kv_cache, (idx_l, mode, commit_cache, self.window_schedule[idx_l]), ve_ri=ve_l, resid_scale=1.0
                )
                if idx_l < n_half and self.skip_weights is not None:
                    enc_states.append(x)

        if commit_cache:
            kv_cache.cached_len = p_len + seq_q
            kv_cache.wy_doc_end = full_docs[:, p_len + seq_q - 1]
        else:
            kv_cache.doc_ids = prev_docs
        return complex_rms_norm(x, eps=self.cfg.eps)

    @torch.no_grad()
    def generate_ar_kv_cached(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> Tensor:
        """Sequential KV-cached Born-POVM AR decoding (`0` `torch.softmax`, `0` `.item()`)."""
        self.eval()
        self.prepare_eval_cache()
        kv = Wave96KVCache()
        h = self._step_kv_cached_trunk(prompt, None, kv, mode="kv_cached_ar", commit_cache=True)
        generated = [prompt]
        v_valid = self.cfg.valid_vocab_size
        for _ in range(int(max_new_tokens)):
            probs = self.readout.compute_valid_probs(
                h[:, -1:], read_in=self.read_in, temperature=temperature if temperature > 0.0 else 1.0
            )[:, 0, :v_valid]
            if temperature > 0.0:
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                nxt = probs.argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            h = self._step_kv_cached_trunk(nxt, None, kv, mode="kv_cached_ar", commit_cache=True)
        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def generate_parallel_blocks_kv_cached(
        self,
        prompt: Tensor,
        num_blocks: int,
        block_size: int = WAVE96_BD_BLOCK_SIZE,
        decode_steps: int = 8,
        arm: DiffusionArmMode = "absorbing_mask",
    ) -> Tensor:
        """KV-cached `s`-step Born-POVM parallel block decoding (`0` `torch.softmax`, `0` `.item()`)."""
        self.eval()
        self.prepare_eval_cache()
        bsz = prompt.size(0)
        kv = Wave96KVCache()
        self._step_kv_cached_trunk(prompt, None, kv, mode="kv_cached_ar", commit_cache=True)
        chunks = [prompt]
        steps = max(1, int(decode_steps))
        v_valid = self.cfg.valid_vocab_size

        for _ in range(int(num_blocks)):
            if arm == "absorbing_mask":
                blk = torch.full((bsz, block_size), self.cfg.mask_token_id, device=prompt.device, dtype=prompt.dtype)
            else:
                blk = torch.randint(0, v_valid, (bsz, block_size), device=prompt.device, dtype=prompt.dtype)
            unmasked = torch.zeros((bsz, block_size), device=prompt.device, dtype=torch.bool)
            prev_committed = 0
            for s_i in range(steps):
                t_val = max(WAVE96_BD_T_MIN, 1.0 - float(s_i) / float(steps))
                t_step = torch.full((bsz, block_size), t_val, device=prompt.device, dtype=torch.float32)
                h_blk = self._step_kv_cached_trunk(blk, t_step, kv, mode="kv_cached_block", commit_cache=False)
                probs = self.readout.compute_valid_probs(h_blk, read_in=self.read_in)[..., :v_valid]
                conf, pred = probs.max(dim=-1)
                if s_i == steps - 1:
                    blk = torch.where(unmasked, blk, pred)
                    unmasked.fill_(True)
                else:
                    n_commit = max(1, (block_size * (s_i + 1)) // steps)
                    score = torch.where(unmasked, torch.full_like(conf, -1.0), conf)
                    k_now = max(1, n_commit - prev_committed)
                    topk_idx = score.topk(min(k_now, block_size), dim=-1).indices
                    commit_mask = torch.zeros_like(unmasked).scatter(1, topk_idx, True)
                    blk = torch.where(commit_mask & (~unmasked), pred, blk)
                    unmasked = unmasked | commit_mask
                    prev_committed = min(block_size, prev_committed + k_now)
            self._step_kv_cached_trunk(blk, None, kv, mode="kv_cached_ar", commit_cache=True)
            chunks.append(blk)
        return torch.cat(chunks, dim=1)


class Wave96BlockDiffusion(nn.Module):
    """Smart Sparse Hard-Block Block-Diffusion wrapper over `Wave96QuantumSpeedrunGPT` (`Wave 96`)."""

    def __init__(self, model: Wave96QuantumSpeedrunGPT) -> None:
        super().__init__()
        self.model = model

    @staticmethod
    def sample_middle_band_timesteps(
        batch_size: int,
        seq_len: int,
        block_size: int = WAVE96_BD_BLOCK_SIZE,
        device: torch.device | str | None = None,
    ) -> Tensor:
        """Sample middle-band `t in (0.35, 0.75)` block-constant noise schedule."""
        return sample_middle_band_timesteps(batch_size, seq_len, block_size=block_size, device=device)

    def forward_sparse_joint(
        self,
        x0_ids: Tensor,
        surprise_scores: Tensor | None = None,
        y_ar: Tensor | None = None,
        block_size: int = WAVE96_BD_BLOCK_SIZE,
        canvas_ratio: float = WAVE96_BD_HARD_BLOCK_RATIO,
        t_sampler: Callable[[tuple[int, ...]], Tensor] | None = None,
        arm: DiffusionArmMode = "absorbing_mask",
        use_nelbo_weight: bool = True,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Delegate sparse hard-block Joint AR+BD step (`<= 8` args)."""
        return self.model.forward_sparse_joint(
            x0_ids,
            surprise_scores=surprise_scores,
            y_ar=y_ar,
            block_size=block_size,
            canvas_ratio=canvas_ratio,
            t_sampler=t_sampler,
            arm=arm,
            use_nelbo_weight=use_nelbo_weight,
        )


__all__ = [
    "DiffusionArmMode",
    "TopologyMode",
    "WindowMode",
    "WAVE96_BD_BLOCK_SIZE",
    "WAVE96_COMPACT_WY_LAYERS",
    "WAVE96_DEFAULT_CODA_LAYERS",
    "WAVE96_DEFAULT_CORE_LAYERS",
    "WAVE96_DEFAULT_DC",
    "WAVE96_DEFAULT_NUM_HEADS",
    "WAVE96_DEFAULT_NUM_LAYERS",
    "WAVE96_DEFAULT_NUM_LOOPS",
    "WAVE96_DEFAULT_PRELUDE_LAYERS",
    "WAVE96_MASK_TOKEN_ID",
    "WAVE96_V75_VE_BANKS",
    "WAVE96_V75_WINDOW_SIZE",
    "Wave96BlockDiffusion",
    "Wave96KVCache",
    "Wave96QuantumConfig",
    "Wave96QuantumSpeedrunGPT",
    "compute_wave96_doc_ids",
    "sample_middle_band_timesteps",
]
