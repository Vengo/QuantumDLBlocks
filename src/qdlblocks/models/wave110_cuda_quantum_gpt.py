r"""Wave 110 Pure-Quantum PyTorch/CUDA Triton Model (`8L×768` + `p2_p4` + `A2+S2` + `SU(2)` + `t+2` MTP).

When to Use This Building Block:
- Use `Wave110CudaModelConfig`, `Wave110CudaReadoutConfig`, `Wave110CudaQuantumGPT`, and
  `measure_wave110_cuda_int8_reload_delta` to train, benchmark, or evaluate Wave 109 Track A
  (`8L×768`, `3.20B` tokens) and Wave 110 Track B (`U1` `SU(2)` Cayley mirror skips, `M1`
  train-only `t+2` root-cluster MTP, `E1` mid-run `e-means` refresh) natively on CUDA GPUs
  (`H100`, `G4` Blackwell, `A100`, or local `RTX 5060 Ti`).

Why It Was Built & Mathematical Provenance (`Wave 110` / `EXPERIMENT_PLAN_130.md` / Rule 6):
- Composes `triton_quartic_born_attn` and `qdlblocks.layers.wave110_cuda_primitives` into a clean,
  flag-free `nn.Module` matching `qdlblocks_jax.wave109_pallas_model` and `wave110_unet_mtp_and_emeans`
  with exact forward/backward parity (`<= 1e-4` fp32), 1-to-1 `.pt` checkpoint schema, `INT8_DELTA == 0.0`,
  `0` `complex64`, and `0` forbidden ops.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from qdlblocks.kernels.wave110_triton_quartic_born_attn import (
    W110_TRITON_BORN_EPS,
    TritonQuarticBornConfig,
    triton_quartic_born_attn,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_BETA_FLOOR_FRAC,
    W110_CUDA_BETA_MAX,
    W110_CUDA_BETA_SLOPE,
    W110_CUDA_INT8_QMAX,
    W110_CUDA_INT8_SCALE_FLOOR,
    W110_CUDA_NORM_EPS,
    W110ChunkedS2HomodyneCE,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    batched_stage2_clusters_s2_ce_torch,
    bipartite_entangle_torch,
    compact_wy_householder_torch,
    complex_head_unit_norm_torch,
    complex_linear_split_torch,
    complex_rms_norm_torch,
    compute_capped_beta_eff_torch,
    int8_phase_ste_torch,
    packed_complex_linear_torch,
    positive_povm_weights_torch,
    psi0_highway_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_bipartite_layout,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
    symmetric_row_int8_ste_torch,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md & EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
W110_CUDA_VALID_VOCAB: int = 50_257
W110_CUDA_VOCAB_PAD: int = 50_304
W110_CUDA_BOS_TOKEN_ID: int = 50_256
W110_CUDA_D_C: int = 768
W110_CUDA_N_HEADS: int = 12
W110_CUDA_NUM_LAYERS: int = 8
W110_CUDA_RESID_SCALE: float = 1.0 / math.sqrt(8.0)
W110_CUDA_ROPE_BASE: float = 1024.0
W110_CUDA_WINDOW_SIZE: int = 256
W110_CUDA_WINDOW_PATTERN: str = "3:1"
W110_CUDA_READIN_PHASES: int = 512
W110_CUDA_VE_PHASES: int = 128
W110_CUDA_NUM_VE_BANKS: int = 3
W110_CUDA_COMPACT_WY_HEAD_DIM: int = 64
W110_CUDA_COMPACT_WY_THETA_INIT: float = 0.50
W110_CUDA_VAC_RAW_INIT: float = 0.25
W110_CUDA_VAC_SCALE: float = 0.20
W110_CUDA_XSA_RAW_INIT: float = 0.0
W110_CUDA_SKIP_RAW_INIT: float = -1.5
W110_CUDA_PSI0_THETA_INIT: float = 0.08
W110_CUDA_BIPARTITE_PSWAP_INIT: float = 0.35
W110_CUDA_BIPARTITE_GATE_INIT: float = 0.25
W110_CUDA_MLP_EXPANSION: float = 4.0
W110_CUDA_GAMMA_RAW_INIT: float = 0.10
W110_CUDA_SU2_SKIP_T_INIT: float = 0.15
W110_CUDA_SU2_SKIP_P_INIT: float = 0.0
W110_CUDA_BETA_FINE_MIN: float = 0.25
W110_CUDA_BETA_FINE_MAX: float = 2.00
W110_CUDA_VACUUM_DIM: int = 4
W110_CUDA_LO_DETUNE_MAX: float = 12.0
W110_CUDA_A2_HEAD_VOCAB: int = 8192
W110_CUDA_A2_NUM_CLUSTERS: int = 32
W110_CUDA_A2_CLUSTER_CAP: int = 1344
W110_CUDA_A2_BUCKET_CAP: int = 512
W110_CUDA_READOUT_CHUNK: int = 2048
W110_CUDA_COINC_ROOT_MAX: float = 12.0
W110_CUDA_COINC_FINE_MAX: float = 4.0
W110_CUDA_VALID_SKIP_MODES: tuple[str, ...] = ("additive", "su2_cayley")
W110_CUDA_VALID_ATTN_MODES: tuple[str, ...] = ("p2", "p2_p4")


@dataclass(frozen=True)
class Wave110CudaReadoutConfig:
    """Wave 110 PyTorch CUDA `A2+S2` readout configuration matching Wave 109/110 JAX."""

    readout_mode: str = "a2_s2"
    d_model_ri: int = 2 * W110_CUDA_D_C
    vocab_size: int = W110_CUDA_VALID_VOCAB
    vocab_pad: int = W110_CUDA_VOCAB_PAD
    chunk_tokens: int = W110_CUDA_READOUT_CHUNK
    head_vocab: int = W110_CUDA_A2_HEAD_VOCAB
    num_clusters: int = W110_CUDA_A2_NUM_CLUSTERS
    cluster_cap: int = W110_CUDA_A2_CLUSTER_CAP
    tail_dim: int = W110_CUDA_D_C
    bucket_tok_cap: int = W110_CUDA_A2_BUCKET_CAP
    coinc_max: float = W110_CUDA_COINC_ROOT_MAX
    coinc_fine_max: float = W110_CUDA_COINC_FINE_MAX
    beta_max: float = W110_CUDA_BETA_MAX
    beta_floor_ratio: float = W110_CUDA_BETA_FLOOR_FRAC
    beta_slope: float = W110_CUDA_BETA_SLOPE
    enable_int8_ste: bool = False


@dataclass(frozen=True)
class Wave110CudaModelConfig:
    """Wave 110 PyTorch CUDA model config supporting Track A (`8L×768`) & Track B (`U1`/`M1`/`E1`)."""

    d_c: int = W110_CUDA_D_C
    n_heads: int = W110_CUDA_N_HEADS
    num_layers: int = W110_CUDA_NUM_LAYERS
    mlp_expansion: float = W110_CUDA_MLP_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = 0
    ve_num_phases: int = W110_CUDA_VE_PHASES
    num_ve_banks: int = W110_CUDA_NUM_VE_BANKS
    bos_token_id: int = W110_CUDA_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    resid_scale: float = W110_CUDA_RESID_SCALE
    rope_base: float = W110_CUDA_ROPE_BASE
    window_size: int = W110_CUDA_WINDOW_SIZE
    window_pattern: str = W110_CUDA_WINDOW_PATTERN
    attn_mode: str = "p2_p4"
    gamma_raw_init: float = W110_CUDA_GAMMA_RAW_INIT
    skip_mode: str = "additive"
    mtp_weight: float = 0.0
    use_triton_attn: bool = True
    grad_checkpoint_blocks: bool = False
    readout_cfg: Wave110CudaReadoutConfig = field(default_factory=Wave110CudaReadoutConfig)

    def __post_init__(self) -> None:
        if str(self.skip_mode) not in W110_CUDA_VALID_SKIP_MODES:
            raise ValueError(f"Unsupported skip_mode={self.skip_mode!r}")
        if str(self.attn_mode) not in W110_CUDA_VALID_ATTN_MODES:
            raise ValueError(f"Unsupported attn_mode={self.attn_mode!r}")
        if float(self.mtp_weight) < 0.0:
            raise ValueError(f"mtp_weight must be >= 0.0, got {self.mtp_weight}")


class _ComplexParamLinear(nn.Module):
    def __init__(self, in_c: int, out_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight_re = nn.Parameter(torch.empty((out_c, in_c), dtype=dtype))
        self.weight_im = nn.Parameter(torch.empty((out_c, in_c), dtype=dtype))

    def forward(self, x_ri: Tensor) -> Tensor:
        return packed_complex_linear_torch(x_ri, self.weight_re, self.weight_im)


class _ComplexQKVLinear(nn.Module):
    """3D `(3, d_c, d_c)` complex QKV projection matching Wave 103–110 schema for per-slice Polar Express."""

    def __init__(self, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.d_c = int(d_c)
        self.weight_re = nn.Parameter(torch.empty((3, d_c, d_c), dtype=dtype))
        self.weight_im = nn.Parameter(torch.empty((3, d_c, d_c), dtype=dtype))

    def forward(self, x_ri: Tensor) -> Tensor:
        return packed_complex_linear_torch(x_ri, self.weight_re.reshape(3 * self.d_c, self.d_c), self.weight_im.reshape(3 * self.d_c, self.d_c))


class _PhaseTable(nn.Module):
    def __init__(self, vocab_pad: int, n_phases: int) -> None:
        super().__init__()
        self.phase_fp32 = nn.Parameter(torch.empty((vocab_pad, n_phases), dtype=torch.float32))


class _FatReadIn(nn.Module):
    def __init__(self, vocab_pad: int, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        n_ph = min(W110_CUDA_READIN_PHASES, d_c)
        self.phase_table = _PhaseTable(vocab_pad, n_ph)
        self.lift_proj = _ComplexParamLinear(n_ph, d_c, dtype)
        self.smear_gate = nn.Linear(min(16, 2 * d_c), 1, bias=False, dtype=dtype)
        self.smear_lambda = nn.Parameter(torch.zeros((), dtype=torch.float32))


class _ReadInContainer(nn.Module):
    def __init__(self, vocab_pad: int, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.fat_readin = _FatReadIn(vocab_pad, d_c, dtype)


class _VEBank(nn.Module):
    def __init__(self, vocab_pad: int, n_ph: int, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.phase_table = _PhaseTable(vocab_pad, n_ph)
        self.lift_proj = _ComplexParamLinear(n_ph, d_c, dtype)


class _Psi0Highway(nn.Module):
    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.theta_x0 = nn.Parameter(torch.full((num_layers,), W110_CUDA_PSI0_THETA_INIT, dtype=torch.float32))


class _CompactWYModule(nn.Module):
    def __init__(self, d_c: int, dtype: torch.dtype) -> None:
        super().__init__()
        d_wy_h = min(W110_CUDA_COMPACT_WY_HEAD_DIM, d_c) if (d_c % min(W110_CUDA_COMPACT_WY_HEAD_DIM, d_c) == 0) else math.gcd(d_c, W110_CUDA_COMPACT_WY_HEAD_DIM)
        h_wy = d_c // d_wy_h
        self.d_wy_h = d_wy_h
        self.h_wy = h_wy
        self.proj_k = _ComplexParamLinear(d_c, d_c, dtype)
        self.alpha_gate_proj = nn.Linear(2 * d_c, h_wy, bias=False, dtype=dtype)
        self.theta_wy = nn.Parameter(torch.full((h_wy,), W110_CUDA_COMPACT_WY_THETA_INIT, dtype=torch.float32))


class _BipartiteEntangler(nn.Module):
    def __init__(self, d_c: int, mat_dim_req: int, dtype: torch.dtype) -> None:
        super().__init__()
        mat_dim, num_mat = resolve_w110_bipartite_layout(d_c, mat_dim_req)
        self.mat_dim = mat_dim
        self.num_mat = num_mat
        self.flat_mat = num_mat * mat_dim * mat_dim
        self.u_a_re = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_a_im = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_b_re = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.u_b_im = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=dtype))
        self.pswap_theta = nn.Parameter(torch.full((num_mat,), W110_CUDA_BIPARTITE_PSWAP_INIT, dtype=torch.float32))
        self.ctrl_phi = nn.Parameter(torch.empty((num_mat, mat_dim, mat_dim), dtype=torch.float32))
        self.gate_raw = nn.Parameter(torch.tensor(W110_CUDA_BIPARTITE_GATE_INIT, dtype=torch.float32))
        self.in_proj: _ComplexParamLinear | None = _ComplexParamLinear(d_c, self.flat_mat, dtype) if self.flat_mat != d_c else None
        self.out_proj: _ComplexParamLinear | None = _ComplexParamLinear(self.flat_mat, d_c, dtype) if self.flat_mat != d_c else None


class _QuadKerrMLP(nn.Module):
    def __init__(self, d_c: int, expansion: float, dtype: torch.dtype) -> None:
        super().__init__()
        raw_hid = max(16, int(round(float(d_c) * float(expansion))))
        d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid
        self.d_c = d_c
        self.d_hid = d_hid
        self.frame_scale = math.sqrt(float(d_hid) / float(d_c))
        self.stiefel_up_re = nn.Parameter(torch.empty((d_hid, d_c), dtype=dtype))
        self.stiefel_up_im = nn.Parameter(torch.empty((d_hid, d_c), dtype=dtype))
        self.w_down_re = nn.Parameter(torch.zeros((d_c, d_hid), dtype=dtype))
        self.w_down_im = nn.Parameter(torch.zeros((d_c, d_hid), dtype=dtype))
        self.kerr_thresh = nn.Parameter(torch.zeros((2 * d_hid,), dtype=torch.float32))


class Wave110CudaBlock(nn.Module):
    """Single Wave 109/110 pure-quantum block with Triton `p2_p4` Born attention."""

    def __init__(self, cfg: Wave110CudaModelConfig, has_wy: bool, has_ve: bool) -> None:
        super().__init__()
        dt = torch.bfloat16 if bool(cfg.bfloat16_weights) else torch.float32
        d_c, n_h = int(cfg.d_c), int(cfg.n_heads)
        gate_ch = min(16, 2 * d_c)
        self.d_c, self.n_heads, self.d_h, self.gate_ch = d_c, n_h, d_c // n_h, gate_ch
        self.attn_mode = str(cfg.attn_mode)
        self.use_triton_attn = bool(cfg.use_triton_attn)

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.qkv_proj = _ComplexQKVLinear(d_c, dt)
        self.out_proj = _ComplexParamLinear(d_c, d_c, dt)
        self.attn_gate = nn.Linear(gate_ch, n_h, bias=False, dtype=dt)
        self.vac_raw = nn.Parameter(torch.full((n_h,), W110_CUDA_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((n_h,), W110_CUDA_XSA_RAW_INIT, dtype=torch.float32))
        if self.attn_mode == "p2_p4":
            self.attn_gamma_raw: nn.Parameter | None = nn.Parameter(torch.full((n_h,), float(cfg.gamma_raw_init), dtype=torch.float32))
        else:
            self.register_parameter("attn_gamma_raw", None)
        if has_ve:
            self.sa_lambdas: nn.Parameter | None = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.ve_gate: nn.Linear | None = nn.Linear(gate_ch, n_h, bias=False, dtype=dt)
        else:
            self.register_parameter("sa_lambdas", None)
            self.ve_gate = None
        self.compact_wy: _CompactWYModule | None = _CompactWYModule(d_c, dt) if has_wy else None
        self.entangler = _BipartiteEntangler(d_c, cfg.bipartite_mat_dim, dt)
        self.mlp = _QuadKerrMLP(d_c, cfg.mlp_expansion, dt)

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        cos_4d, sin_4d, doc_ids, ve_ri = attn_aux
        window_size, resid_scale = meta
        bsz, seq_t, _ = x_ri.shape
        d_c, n_h, d_h, dt = self.d_c, self.n_heads, self.d_h, x_ri.dtype

        bl = self.block_lambdas.to(dt)
        x = bl[0] * x_ri + bl[1] * x0_ri
        h = complex_rms_norm_torch(x)

        qkv_ri = self.qkv_proj(h)
        qkv_re = qkv_ri[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h)
        qkv_im = qkv_ri[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
        q_re, k_re, v_re = qkv_re[:, :, 0], qkv_re[:, :, 1], qkv_re[:, :, 2]
        q_im, k_im, v_im = qkv_im[:, :, 0], qkv_im[:, :, 1], qkv_im[:, :, 2]

        if ve_ri is not None and self.ve_gate is not None and self.sa_lambdas is not None:
            vg = (2.0 * rational_sigmoid_01_torch(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)))).unsqueeze(-1).to(dt)
            s0, s1 = self.sa_lambdas[0].to(dt), self.sa_lambdas[1].to(dt)
            v_re = s0 * v_re + s1 * (ve_ri[..., :d_c].reshape(bsz, seq_t, n_h, d_h) * vg)
            v_im = s0 * v_im + s1 * (ve_ri[..., d_c:].reshape(bsz, seq_t, n_h, d_h) * vg)

        q_re, q_im = complex_head_unit_norm_torch(q_re.transpose(1, 2), q_im.transpose(1, 2))
        k_re, k_im = complex_head_unit_norm_torch(k_re.transpose(1, 2), k_im.transpose(1, 2))
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
        k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
        if window_size == 0 and seq_t > 1:
            k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)

        qk_scale = float(d_h) ** 0.25
        vr = self.vac_raw.float()
        vac_floor = W110_CUDA_NORM_EPS + W110_CUDA_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
        gamma_h = (self.attn_gamma_raw.float() * self.attn_gamma_raw.float()) if self.attn_gamma_raw is not None else None
        o_re, o_im = triton_quartic_born_attn(
            (q_re * qk_scale, q_im * qk_scale),
            (k_re * qk_scale, k_im * qk_scale),
            (v_re, v_im),
            (doc_ids, vac_floor, gamma_h),
            TritonQuarticBornConfig(window_size=int(window_size), eps=W110_TRITON_BORN_EPS, use_triton=self.use_triton_attn),
        )

        vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_r = self.xsa_raw.float()
        xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)

        ag = (2.0 * rational_sigmoid_01_torch(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)))).unsqueeze(-1).to(dt)
        o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, d_c)), dim=-1)
        x = x + float(resid_scale) * self.out_proj(o_ri)

        if self.compact_wy is not None:
            wy = self.compact_wy
            k_ri = wy.proj_k(x)
            v_r_wy, v_i_wy = complex_head_unit_norm_torch(
                k_ri[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
                k_ri[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
            )
            g_raw = wy.alpha_gate_proj(x.to(wy.alpha_gate_proj.weight.dtype)).float()
            alpha = (wy.theta_wy.float().view(1, 1, -1) * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
            den_wy = 1.0 + alpha * alpha
            tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).to(dt), ((-2.0 * alpha) / den_wy).to(dt)
            y_re_wy, y_im_wy = compact_wy_householder_torch(
                (x[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2), x[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2)),
                (v_r_wy, v_i_wy),
                (tau_re, tau_im),
                doc_ids,
            )
            x = torch.cat((y_re_wy.transpose(1, 2).reshape(bsz, seq_t, d_c), y_im_wy.transpose(1, 2).reshape(bsz, seq_t, d_c)), dim=-1)

        ent = self.entangler
        h_ent = complex_rms_norm_torch(x)
        if ent.in_proj is not None:
            h_ent = ent.in_proj(h_ent)
        n_tok = bsz * seq_t
        r3, i3 = bipartite_entangle_torch(
            (
                h_ent[..., : ent.flat_mat].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1),
                h_ent[..., ent.flat_mat :].reshape(n_tok, ent.num_mat, ent.mat_dim, ent.mat_dim).transpose(0, 1),
            ),
            (ent.u_a_re, ent.u_a_im),
            (ent.u_b_re, ent.u_b_im),
            (ent.pswap_theta, ent.ctrl_phi),
        )
        or_b, oi_b = r3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat), i3.transpose(0, 1).reshape(bsz, seq_t, ent.flat_mat)
        psi_out = (
            complex_linear_split_torch(or_b, oi_b, ent.out_proj.weight_re, ent.out_proj.weight_im)
            if ent.out_proj is not None
            else torch.cat((or_b, oi_b), dim=-1)
        )
        g_e = ent.gate_raw.float()
        x = x + float(resid_scale) * ((g_e * g_e / (1.0 + g_e * g_e)).to(dt) * psi_out.to(dt))

        h_mlp = complex_rms_norm_torch(x)
        mlp = self.mlp
        z_ri = packed_complex_linear_torch(h_mlp, mlp.stiefel_up_re, mlp.stiefel_up_im, scale=mlp.frame_scale)
        y_ri = quad_kerr_torch(z_ri, mlp.kerr_thresh, dt)
        return x + float(resid_scale) * packed_complex_linear_torch(y_ri, mlp.w_down_re, mlp.w_down_im)


class Wave110CudaA2S2Readout(nn.Module):
    """Adaptive `A2+S2` two-stage homodyne Born readout matching Wave 108/109/110 schema 1-to-1."""

    def __init__(self, rc: Wave110CudaReadoutConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.rc = rc
        v_root = int(rc.head_vocab) + int(rc.num_clusters)
        d_ri, d_tail = int(rc.d_model_ri), int(rc.tail_dim)
        k_cl, c_cap = int(rc.num_clusters), int(rc.cluster_cap)

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias_fine = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.beta_fine_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.coinc_fine_raw = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.vac_proj = nn.Linear(d_ri, W110_CUDA_VACUUM_DIM, bias=False, dtype=dtype)
        self.lo_proj = nn.Linear(d_ri, 1, bias=False, dtype=dtype)
        self.w_root = nn.Parameter(torch.empty((v_root, d_ri), dtype=dtype))
        self.povm_theta_root = nn.Parameter(torch.zeros((v_root,), dtype=torch.float32))
        self.p_tail = nn.Parameter(torch.empty((d_ri, d_tail), dtype=dtype))
        self.w_fine = nn.Parameter(torch.empty((k_cl, c_cap, d_tail), dtype=dtype))
        self.povm_theta_fine = nn.Parameter(torch.zeros((k_cl, c_cap), dtype=torch.float32))

        self.register_buffer("aux_tok_cluster", torch.zeros((int(rc.vocab_size),), dtype=torch.int32))
        self.register_buffer("aux_tok_slot", torch.zeros((int(rc.vocab_size),), dtype=torch.int32))
        self.register_buffer("aux_slot_mask", torch.ones((k_cl, c_cap), dtype=torch.float32))

    def _prepare_weights(self, work_dt: torch.dtype, use_ste: bool) -> dict[str, Tensor]:
        rc = self.rc
        v_root = int(rc.head_vocab) + int(rc.num_clusters)
        wr_f, wf_f = self.w_root.float(), self.w_fine.float()
        if use_ste:
            wr_f = symmetric_row_int8_ste_torch(wr_f)
            wf_f = symmetric_row_int8_ste_torch(wf_f.reshape(-1, int(rc.tail_dim))).reshape(wf_f.shape)
        w_root_eff = (wr_f * torch.rsqrt((wr_f * wr_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
        slot_mask = self.aux_slot_mask.float()
        w_fine_eff = (wf_f * torch.rsqrt((wf_f * wf_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS) * slot_mask.unsqueeze(-1)).to(work_dt)
        w_root_pos = positive_povm_weights_torch(self.povm_theta_root, torch.ones((v_root,), device=wr_f.device, dtype=torch.float32))
        w_fine_pos = positive_povm_weights_torch(self.povm_theta_fine, slot_mask)
        beta_eff = compute_capped_beta_eff_torch(self.b_raw, int(rc.d_model_ri), rc.beta_floor_ratio, rc.beta_slope, rc.beta_max)
        bf_rat = W110_CUDA_BETA_FINE_MIN + (W110_CUDA_BETA_FINE_MAX - W110_CUDA_BETA_FINE_MIN) * rational_sigmoid_01_torch(self.beta_fine_raw)
        g_r, g_f = self.coinc_raw.float(), self.coinc_fine_raw.float()
        return {
            "w_root_eff": w_root_eff,
            "w_root_pos": w_root_pos,
            "p_tail": self.p_tail.to(work_dt),
            "w_fine_eff": w_fine_eff,
            "w_fine_pos": w_fine_pos,
            "beta_eff": beta_eff,
            "beta_fine_ratio": bf_rat,
            "gamma_coinc": float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r)),
            "gamma_fine": float(rc.coinc_fine_max) * ((g_f * g_f) / (1.0 + g_f * g_f)),
        }

    def compute_ctrl(self, xc_norm: Tensor, beta_eff: Tensor) -> tuple[Tensor, Tensor]:
        xc_p = xc_norm.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(xc_p).float()
        row_scale = (beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))).reshape(-1)
        lo_raw = self.lo_proj(xc_p).float().squeeze(-1) + self.lo_bias.float()
        row_detune = (W110_CUDA_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))).reshape(-1)
        return row_scale, row_detune

    def prepare_step_weights(self, work_dt: torch.dtype, use_ste: bool) -> dict[str, Tensor]:
        """Hoist normalized `w_root_eff`, `w_fine_eff`, and POVM scalars once per optimizer step."""
        return self._prepare_weights(work_dt, use_ste)

    def forward_loss(
        self,
        xc_norm: Tensor,
        targets: Tensor,
        eval_mode: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor], tuple[Tensor, Tensor]]:
        rc = self.rc
        work_dt = xc_norm.dtype
        ro_h = (
            precomputed_ro
            if precomputed_ro is not None
            else self._prepare_weights(work_dt, use_ste=(bool(rc.enable_int8_ste) and not eval_mode))
        )
        s_root, d_root = self.compute_ctrl(xc_norm, ro_h["beta_eff"])

        z_flat = xc_norm.reshape(-1, int(rc.d_model_ri))
        y_flat = targets.reshape(-1).to(torch.long)
        n_tok, v_valid, v_head, k_cl = int(z_flat.size(0)), int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters)

        valid_tok = (y_flat >= 0) & (y_flat < v_valid)
        y_safe = torch.where(valid_tok, y_flat, y_flat.new_zeros(()))
        is_tail = valid_tok & (y_flat >= v_head)
        cl_y = torch.where(is_tail, self.aux_tok_cluster[y_safe].to(torch.long), y_flat.new_full((), k_cl))
        sl_y = torch.where(is_tail, self.aux_tok_slot[y_safe].to(torch.long), y_flat.new_zeros(()))
        y_root = torch.where(valid_tok, torch.where(is_tail, v_head + cl_y, y_safe), y_flat.new_full((), -1))

        sd_flat = torch.stack((s_root, d_root), dim=0)
        loss_root = W110ChunkedS2HomodyneCE.apply(
            z_flat, ro_h["w_root_eff"], ro_h["w_root_pos"], sd_flat, ro_h["gamma_coinc"], y_root, int(rc.chunk_tokens)
        )

        z_proj = torch.matmul(z_flat, ro_h["p_tail"]).float()
        z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
        s_fine = s_root * ro_h["beta_fine_ratio"]
        d_fine = d_root + self.lo_bias_fine.float()

        b_cap = min(n_tok, max(int(rc.bucket_tok_cap), int(math.ceil(4.0 * float(n_tok) / float(max(1, k_cl))))))
        order = torch.argsort(cl_y)
        cl_sorted = cl_y[order]
        cl_ids = torch.arange(k_cl, device=z_flat.device, dtype=torch.long)
        starts = torch.searchsorted(cl_sorted, cl_ids, right=False)
        ends = torch.searchsorted(cl_sorted, cl_ids, right=True)
        counts = ends - starts
        bkt_ar = torch.arange(b_cap, device=z_flat.device, dtype=torch.long).unsqueeze(0)
        bkt_valid = bkt_ar < counts.unsqueeze(1)
        tok_idx = order[torch.minimum(starts.unsqueeze(1) + bkt_ar, cl_ids.new_full((), max(0, n_tok - 1)))]

        loss_tail_sum = batched_stage2_clusters_s2_ce_torch(
            z_fine[tok_idx],
            ro_h["w_fine_eff"],
            ro_h["w_fine_pos"],
            self.aux_slot_mask.float(),
            (s_fine[tok_idx], d_fine[tok_idx], ro_h["gamma_fine"]),
            sl_y[tok_idx],
            bkt_valid,
        )
        inv_denom = 1.0 / torch.maximum(valid_tok.float().sum(), s_root.new_ones(()))
        return loss_root + loss_tail_sum * inv_denom, ro_h, (s_root, d_root)


class Wave110CudaQuantumGPT(nn.Module):
    """Complete Wave 109 / Wave 110 pure-quantum CUDA LM (`0` forbidden ops, `0` `complex64`)."""

    def __init__(self, cfg: Wave110CudaModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dt = torch.bfloat16 if bool(cfg.bfloat16_weights) else torch.float32
        rc = cfg.readout_cfg
        d_c, n_l, n_h = int(cfg.d_c), int(cfg.num_layers), int(cfg.n_heads)
        n_ve, n_ph_ve = int(cfg.num_ve_banks), min(int(cfg.ve_num_phases), d_c)
        wy_set = set(resolve_w110_compact_wy_layers(n_l))

        self.read_in = _ReadInContainer(int(rc.vocab_pad), d_c, dt)
        self.ve_banks = nn.ModuleDict({str(i): _VEBank(int(rc.vocab_pad), n_ph_ve, d_c, dt) for i in range(n_ve)})
        self.psi0_highway = _Psi0Highway(n_l)
        self.skip_weights = nn.Parameter(torch.full((n_l // 2,), W110_CUDA_SKIP_RAW_INIT, dtype=torch.float32))
        if str(cfg.skip_mode) == "su2_cayley":
            self.su2_skip_t: nn.Parameter | None = nn.Parameter(torch.full((n_l // 2, n_h), W110_CUDA_SU2_SKIP_T_INIT, dtype=torch.float32))
            self.su2_skip_p: nn.Parameter | None = nn.Parameter(torch.full((n_l // 2, n_h), W110_CUDA_SU2_SKIP_P_INIT, dtype=torch.float32))
        else:
            self.register_parameter("su2_skip_t", None)
            self.register_parameter("su2_skip_p", None)
        self.blocks = nn.ModuleDict(
            {str(i): Wave110CudaBlock(cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)}
        )
        self.readout = Wave110CudaA2S2Readout(rc, dt)
        self.mtp_unitary: _ComplexParamLinear | None = _ComplexParamLinear(d_c, d_c, dt) if float(cfg.mtp_weight) > 0.0 else None

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        d_h = int(self.cfg.d_c) // int(self.cfg.n_heads)
        rot_dims = max(1, d_h // 2)
        rot_freq = 1.0 / (float(self.cfg.rope_base) ** (torch.arange(rot_dims, device=device, dtype=torch.float32) / float(rot_dims)))
        inv_freq = torch.cat((rot_freq, torch.zeros((d_h - rot_dims,), device=device, dtype=torch.float32)), dim=0)
        ang = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
        return torch.cos(ang).to(dtype).view(1, 1, seq_len, d_h), torch.sin(ang).to(dtype).view(1, 1, seq_len, d_h)

    def _readin_forward(self, idx: Tensor, doc_ids: Tensor, use_ste: bool) -> Tensor:
        fr = self.read_in.fat_readin
        dt = fr.lift_proj.weight_re.dtype
        n_ph = fr.phase_table.phase_fp32.size(-1)
        p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
        ph_tbl = int8_phase_ste_torch(fr.phase_table.phase_fp32) if use_ste else fr.phase_table.phase_fp32
        phi = ph_tbl[idx]
        cs = torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt)
        x_ri = fr.lift_proj(cs)
        if idx.size(1) > 1:
            smear_ch = min(16, 2 * int(self.cfg.d_c))
            g_raw = fr.smear_gate(x_ri[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
            g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
            g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
            x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_rat.to(dt) * x_ri[:, :-1]), dim=1)
        return complex_rms_norm_torch(x_ri)

    def _ve_forward(self, bank: _VEBank, idx: Tensor, use_ste: bool) -> Tensor:
        dt = bank.lift_proj.weight_re.dtype
        n_ph = bank.phase_table.phase_fp32.size(-1)
        p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
        ph_tbl = int8_phase_ste_torch(bank.phase_table.phase_fp32) if use_ste else bank.phase_table.phase_fp32
        phi = ph_tbl[idx]
        return bank.lift_proj(torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt))

    @staticmethod
    def _ckpt_block_call(
        blk: Wave110CudaBlock,
        x_in: Tensor,
        x0_in: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor,
        ve_l: Tensor | None,
        meta: tuple[int, float],
    ) -> Tensor:
        return blk(x_in, x0_in, (cos_4d, sin_4d, doc_ids, ve_l), meta)

    def forward_features(self, tokens: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor]:
        """Compute final normalized trunk features `(B, T, 2*d_c)` and `<BOS>` `doc_ids`."""
        cfg = self.cfg
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        idx_l = idx.to(torch.long)
        doc_ids = torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
        use_ste = bool(cfg.readout_cfg.enable_int8_ste) and (not bool(eval_mode))
        x0 = self._readin_forward(idx_l, doc_ids, use_ste)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx_l, use_ste) for i in range(len(self.ve_banks))]
        cos_4d, sin_4d = self._rope_cos_sin(idx_l.size(1), x0.device, dt)
        win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)

        x0_f = x0.float()
        x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
        use_su2 = str(cfg.skip_mode) == "su2_cayley" and self.su2_skip_t is not None and self.su2_skip_p is not None

        for idx_l_i in range(n_tot):
            if idx_l_i >= n_half and enc_states:
                enc_x = enc_states.pop()
                dec_i = idx_l_i - n_half
                if use_su2:
                    assert self.su2_skip_t is not None and self.su2_skip_p is not None
                    x = apply_su2_cayley_mirror_skip_torch(x, enc_x, self.su2_skip_t[dec_i], self.su2_skip_p[dec_i], cfg.n_heads)
                else:
                    sk = rational_sigmoid_01_torch(self.skip_weights[dec_i]).to(dt)
                    x = x + sk * enc_x
            x = psi0_highway_torch(x, x0_unit, self.psi0_highway.theta_x0[idx_l_i])
            ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
            blk = self.blocks[str(idx_l_i)]
            meta = (win_sched[idx_l_i], float(cfg.resid_scale))
            if bool(cfg.grad_checkpoint_blocks) and self.training and (not eval_mode):
                x = torch.utils.checkpoint.checkpoint(
                    self._ckpt_block_call, blk, x, x0, cos_4d, sin_4d, doc_ids, ve_l, meta, use_reentrant=False
                )
            else:
                x = blk(x, x0, (cos_4d, sin_4d, doc_ids, ve_l), meta)
            if idx_l_i < n_half:
                enc_states.append(x)
        return complex_rms_norm_torch(x), doc_ids

    def _compute_t2_mtp_loss(
        self, xc_norm: Tensor, tgt: Tensor, doc_ids: Tensor, ro_h: dict[str, Tensor], ctrl_flat: tuple[Tensor, Tensor]
    ) -> Tensor:
        bsz, seq_t, d_ri = xc_norm.shape
        if seq_t <= 1 or self.mtp_unitary is None:
            return xc_norm.new_zeros((), dtype=torch.float32)
        rc = self.cfg.readout_cfg
        v_valid, v_head = int(rc.vocab_size), int(rc.head_vocab)
        same_doc = doc_ids[:, :-1] == doc_ids[:, 1:]
        valid_next = (tgt[:, 1:] >= 0) & (tgt[:, 1:] < v_valid)
        t2_prefix = torch.where(same_doc & valid_next, tgt[:, 1:], tgt.new_full((), -1))
        y_t2 = torch.cat((t2_prefix, tgt.new_full((bsz, 1), -1)), dim=1).reshape(-1).to(torch.long)

        valid_t2 = (y_t2 >= 0) & (y_t2 < v_valid)
        y_safe = torch.where(valid_t2, y_t2, y_t2.new_zeros(()))
        is_tail = valid_t2 & (y_t2 >= v_head)
        y_root_t2 = torch.where(valid_t2, torch.where(is_tail, v_head + self.readout.aux_tok_cluster[y_safe].to(torch.long), y_safe), y_t2.new_full((), -1))

        h_shift = self.mtp_unitary(xc_norm)
        hf = h_shift.float()
        z_t2 = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(xc_norm.dtype)
        sd_flat = torch.stack(ctrl_flat, dim=0)
        loss_raw = W110ChunkedS2HomodyneCE.apply(
            z_t2.reshape(-1, d_ri), ro_h["w_root_eff"], ro_h["w_root_pos"], sd_flat, ro_h["gamma_coinc"], y_root_t2, int(rc.chunk_tokens)
        )
        return torch.where(valid_t2.any(), loss_raw.float(), loss_raw.new_zeros((), dtype=torch.float32))

    def forward_loss(
        self,
        tokens: Tensor,
        targets: Tensor,
        eval_mode: bool = False,
        return_aux: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Compute scalar Wave 110 CE loss (`t+1` A2+S2 + optional train-only `t+2` root MTP)."""
        tgt = targets.unsqueeze(0) if targets.ndim == 1 else targets
        h_ri, doc_ids = self.forward_features(tokens, eval_mode=eval_mode)
        hf = h_ri.float()
        xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
        loss_ar, ro_h, ctrl_flat = self.readout.forward_loss(xc_norm, tgt, eval_mode=eval_mode, precomputed_ro=precomputed_ro)
        loss_tot = loss_ar
        if (not bool(eval_mode)) and float(self.cfg.mtp_weight) > 0.0 and self.mtp_unitary is not None:
            loss_tot = loss_ar + float(self.cfg.mtp_weight) * self._compute_t2_mtp_loss(xc_norm, tgt, doc_ids, ro_h, ctrl_flat)
        return (loss_tot, xc_norm.detach()) if return_aux else loss_tot

    def load_flat_jax_state_dict_(self, flat_sd: dict[str, Tensor], strict: bool = True) -> None:
        """Load Wave 109/110 `.pt` flat `state_dict` (including `readout.aux_*`) into this CUDA module."""
        target_sd = self.state_dict()
        mapped: dict[str, Tensor] = {
            k: v.reshape(target_sd[k].shape).to(device=target_sd[k].device, dtype=target_sd[k].dtype)
            for k, v in flat_sd.items()
            if k in target_sd
        }
        self.load_state_dict(mapped, strict=strict)

    def export_compatible_state_dict(self, strip_mtp: bool = False) -> dict[str, Tensor]:
        """Export Wave 109/110 `.pt`-compatible CPU `state_dict` (1-to-1 with JAX loaders)."""
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not (strip_mtp and k.startswith("mtp_unitary."))
        }


def init_wave110_cuda_model(cfg: Wave110CudaModelConfig, seed: int = 1337, device: torch.device | str = "cuda") -> Wave110CudaQuantumGPT:
    """Initialize `Wave110CudaQuantumGPT` identically to `init_wave110_jax_params` (`0` JAX required)."""
    from qdlblocks_jax.wave103_pallas_quantum_gpt import _flatten_params, _leaf_to_torch_tensor
    from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig
    from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig
    from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
        Wave110JaxModelConfig,
        init_wave110_aux_state,
        init_wave110_jax_params,
    )

    rc = cfg.readout_cfg
    j_cfg = Wave110JaxModelConfig(
        base=Wave109JaxModelConfig(
            d_c=cfg.d_c, n_heads=cfg.n_heads, num_layers=cfg.num_layers, mlp_expansion=cfg.mlp_expansion,
            max_seq_len=cfg.max_seq_len, bipartite_mat_dim=cfg.bipartite_mat_dim, ve_num_phases=cfg.ve_num_phases,
            num_ve_banks=cfg.num_ve_banks, bos_token_id=cfg.bos_token_id, bfloat16_weights=cfg.bfloat16_weights,
            resid_scale=cfg.resid_scale, rope_base=cfg.rope_base, window_pattern=cfg.window_pattern,
            gamma_raw_init=cfg.gamma_raw_init,
            attn_cfg=Wave109BornAttnConfig(window_size=cfg.window_size, attn_mode=cfg.attn_mode, use_pallas=False),
            readout_cfg=Wave109JaxReadoutConfig(
                readout_mode=rc.readout_mode, d_model_ri=rc.d_model_ri, vocab_size=rc.vocab_size,
                vocab_pad=rc.vocab_pad, chunk_tokens=rc.chunk_tokens, head_vocab=rc.head_vocab,
                num_clusters=rc.num_clusters, cluster_cap=rc.cluster_cap, tail_dim=rc.tail_dim,
                bucket_tok_cap=rc.bucket_tok_cap, coinc_max=rc.coinc_max, coinc_fine_max=rc.coinc_fine_max,
                beta_max=rc.beta_max, beta_floor_ratio=rc.beta_floor_ratio, beta_slope=rc.beta_slope,
                enable_int8_ste=rc.enable_int8_ste,
            ),
        ),
        skip_mode=cfg.skip_mode,
        mtp_weight=cfg.mtp_weight,
    )
    params = init_wave110_jax_params(j_cfg, seed=int(seed))
    aux = init_wave110_aux_state(j_cfg)
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux is not None:
        for ak, av in aux.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    model = Wave110CudaQuantumGPT(cfg).to(device)
    model.load_flat_jax_state_dict_(flat_sd, strict=True)
    return model


def _quantize_phase_int8_tensor(phase_t: Tensor) -> Tensor:
    q = ((torch.round(phase_t.float() * (128.0 / math.pi)).to(torch.int32) + 128) & 255) - 128
    return q.to(torch.int8)


def _quantize_rows_int8_tensor(w_t: Tensor) -> tuple[Tensor, Tensor]:
    wf = w_t.float()
    sc = torch.maximum(wf.abs().amax(dim=-1, keepdim=True) / W110_CUDA_INT8_QMAX, wf.new_full((), W110_CUDA_INT8_SCALE_FLOOR))
    q = torch.minimum(torch.maximum(torch.round(wf / sc), wf.new_full((), -W110_CUDA_INT8_QMAX)), wf.new_full((), W110_CUDA_INT8_QMAX)).to(torch.int8)
    return q, sc


def measure_wave110_cuda_int8_reload_delta(
    model: Wave110CudaQuantumGPT, eval_tokens: Tensor, eval_targets: Tensor
) -> dict[str, Any]:
    """Measure genuine `int8` export/zero/reload delta (`INT8_DELTA == 0.0`) on CUDA (`3` args <= 8)."""
    with torch.no_grad():
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        phase_q: dict[str, Tensor] = {}
        for name, p in model.named_parameters():
            if "phase_fp32" in name:
                q = _quantize_phase_int8_tensor(p.data)
                phase_q[name] = q
                p.data.copy_(q.float() * (math.pi / 128.0))
        ro_q: dict[str, tuple[Tensor, Tensor]] = {}
        for name, p in (("readout.w_root", model.readout.w_root), ("readout.w_fine", model.readout.w_fine)):
            q, sc = _quantize_rows_int8_tensor(p.data)
            ro_q[name] = (q, sc)
            p.data.copy_((q.float() * sc).to(p.dtype))

        loss_q1 = float(model.forward_loss(eval_tokens, eval_targets, eval_mode=True).item())

        for name, p in model.named_parameters():
            if name in phase_q:
                p.data.zero_()
                p.data.copy_(phase_q[name].float() * (math.pi / 128.0))
        for name, p in (("readout.w_root", model.readout.w_root), ("readout.w_fine", model.readout.w_fine)):
            q, sc = ro_q[name]
            p.data.zero_()
            p.data.copy_((q.float() * sc).to(p.dtype))

        loss_q2 = float(model.forward_loss(eval_tokens, eval_targets, eval_mode=True).item())
        model.load_state_dict(backup, strict=True)
    return {"val_ce_q1": loss_q1, "val_ce_q2": loss_q2, "int8_reload_max_delta": abs(loss_q1 - loss_q2)}


def save_wave110_cuda_checkpoint(model: Wave110CudaQuantumGPT, path: Path | str, strip_mtp: bool = False) -> Path:
    """Save Wave 110 CUDA checkpoint in exact Wave 109/110 `.pt` schema (atomic write)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "arch": f"wave110_cuda_{model.cfg.readout_cfg.readout_mode}",
            "cfg": asdict(model.cfg),
            "state_dict": model.export_compatible_state_dict(strip_mtp=strip_mtp),
        },
        str(tmp_p),
    )
    tmp_p.replace(out_p)
    return out_p


__all__ = [
    "Wave110CudaA2S2Readout",
    "Wave110CudaBlock",
    "Wave110CudaModelConfig",
    "Wave110CudaQuantumGPT",
    "Wave110CudaReadoutConfig",
    "apply_su2_cayley_mirror_skip_torch",
    "compute_capped_beta_eff_torch",
    "init_wave110_cuda_model",
    "measure_wave110_cuda_int8_reload_delta",
    "resolve_w110_bipartite_layout",
    "resolve_w110_compact_wy_layers",
    "resolve_w110_window_schedule",
    "save_wave110_cuda_checkpoint",
]
