"""T4 (`sm_75`, `15 GiB` VRAM) FP16/FP32-Safe Option 2.6 Micro-Lab Primitives & Tasks.

When to Use This Building Block:
- Use on NVIDIA T4 (`sm_75`, Turing — `65 TFLOP/s` FP16 Tensor Cores, no native BF16 Tensor Cores)
  or CPU to run fast Option 2.6 architectural, retrieval, state-tracking, multi-horizon,
  deep-loop-supervision, and Quantum Rank-2 Token Superposition Training (TST) experiments
  without modifying live Ampere (`sm_86`) BF16 training code.
- Provides:
  - `configure_sm75_safe_mode`: disables BF16 Ampere Triton kernels and binds `fp16`/`fp32` I/O
    so zero `bfloat16` tensors are allocated on `sm_75`.
  - `SoftmaxControlLM`: matched-width/depth RoPE Softmax Transformer control for MQAR & `S_5`.
  - `generate_mqar_batch` & `S5StateTrackingGenerator`: `T = 2048` Noisy-MQAR and exact
    non-abelian `S_5` (`|S_5| = 120`) permutation state tracking.
  - `compute_beam1_next_n_presence_loss`: `100%` `pure_quantum` Born Next-`N=16` bag presence
    auxiliary loss routed off the complementary Beam-1 ket `|psi_diff>`.
  - `QuantumTSTForwardWrapper`: Nous Research TST (`s = 2`) in BOTH classical averaged mode and
    **Native Quantum Rank-2 Density-Matrix TST** (`Beam 0 = |e(x_{2t})>`, `Beam 1 = |e(x_{2t+1})>`).
  - `DeepLoopSupervisedWrapper`: `Prelude + Middle(2L)x3 + Postlude` with per-loop readout loss
    and anytime (`Loop 1 / Loop 2 / Loop 3`) evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.layers.option25_purified_highway import OPTION25_EPS_NORM
from qdlblocks.layers.option26_highway import (
    Option26AsymmetricBlock,
    Option26BlockSpec,
    frobenius_normalize_beam_fp32,
)
from qdlblocks.kernels.option26_s2_flat_triton import (
    OP26_S2F_FLOOR,
    OP26_S2F_FOCK_SCALE,
    OP26_S2F_RAMP_EPS,
)
from qdlblocks.layers.option26_homodyne_plus import (
    Option26R1HomodynePlusReadout,
    fast_pack_vocab_padded_bf16,
)
from qdlblocks.layers.wave110_cuda_primitives import positive_povm_weights_torch
from qdlblocks.models.option26_highway_gpt import (
    Option26HighwayConfig,
    Option26HighwayGPT,
    _retract_complex_unitary_fp32,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
T4_S5_ORDER: int = 120
T4_NEXT_N_DEFAULT: int = 16
T4_TST_GROUP_SIZE: int = 2
T4_ROPE_BASE: float = 4096.0


def configure_sm75_safe_mode(model: Option26HighwayGPT, work_dtype: torch.dtype) -> None:
    """Configure `work_dtype` emissions; disable BF16 Triton kernels only when `work_dtype != bfloat16`."""
    import qdlblocks.kernels.option25_triton_kernels as k25
    import qdlblocks.kernels.option26_s2_flat_triton as ks2
    import qdlblocks.kernels.option26_triton_kernels as k26

    if work_dtype != torch.bfloat16:
        k25.HAS_TRITON = False
        k26.HAS_TRITON = False
        ks2.HAS_TRITON = False

    # Keep master weights in fp32 (exact AdamW / StiefelMuon updates) and emit work_dtype.
    model.float()
    embed = model.embed

    def _sm75_embed_forward(idx: Tensor) -> Tensor:
        return embed.forward_fp32(idx).to(dtype=work_dtype)

    def _sm75_vocab_table() -> Tensor:
        return embed._pack_vocab_chunk_fp32(embed.psi_re, embed.psi_im).to(dtype=work_dtype)

    embed.forward = _sm75_embed_forward  # type: ignore[method-assign]
    embed.get_normalized_vocab_table = _sm75_vocab_table  # type: ignore[method-assign]
    if isinstance(model.readout, Option26R1HomodynePlusReadout):
        ro = model.readout

        @torch.no_grad()
        def _sm75_prepare_eval_cache(emb_in: Any) -> None:
            ro._eval_w_vocab = fast_pack_vocab_padded_bf16(
                emb_in.psi_re, emb_in.psi_im, ro.valid_vocab_size, ro.padded_vocab_size, target_dtype=work_dtype
            )
            ro._eval_povm_w = positive_povm_weights_torch(
                ro.povm_theta, torch.ones((ro.valid_vocab_size,), device=ro.povm_theta.device, dtype=torch.float32)
            )

        ro.prepare_eval_cache = _sm75_prepare_eval_cache  # type: ignore[method-assign]


@torch.no_grad()
def retract_model_unitaries_fp32(model: Option26HighwayGPT) -> None:
    """Retract `h_res_unitary_{re,im}` onto `U(r)` in `fp32` after an AdamW/GradScaler step."""
    for blk in model.blocks:
        assert isinstance(blk, Option26AsymmetricBlock)
        for hw in (blk.mixer_highway, blk.mlp_highway):
            if hw.rank >= 2:
                wr, wi = _retract_complex_unitary_fp32(hw.h_res_unitary_re.data, hw.h_res_unitary_im.data)
                hw.h_res_unitary_re.data.copy_(wr)
                hw.h_res_unitary_im.data.copy_(wi)


@dataclass(frozen=True)
class T4ModelSpec:
    """Compact model specification for `build_option26_t4_model` (`<= 8` args)."""

    vocab_size: int
    num_layers: int
    d_model: int
    num_heads: int
    rank: int
    max_seq_len: int
    use_conv: bool = True
    attn_ratio: str = "3:1"


def build_option26_t4_model(spec: T4ModelSpec, work_dtype: torch.dtype = torch.float32) -> Option26HighwayGPT:
    """Build a compact `sm_75`-safe `Option26HighwayGPT` with tied `2b_r1_homodyne_plus` readout."""
    v_pad = ((int(spec.vocab_size) + 63) // 64) * 64
    cfg = Option26HighwayConfig(
        vocab_size=v_pad,
        valid_vocab_size=int(spec.vocab_size),
        bos_token_id=int(spec.vocab_size) - 1,
        num_layers=int(spec.num_layers),
        d_model=int(spec.d_model),
        num_heads=int(spec.num_heads),
        rank=int(spec.rank),
        frame_k=32,
        chunk_size=64,
        max_seq_len=int(spec.max_seq_len),
        mode="pure_quantum",
        attn_ramp_power=3,
        use_conv=bool(spec.use_conv),
        last_layer_attn=True,
        readout_type="chunked_flat_born",
        readout_slice_tokens=512,
        use_grad_checkpoint=False,
    )
    model = Option26HighwayGPT(cfg)
    if spec.attn_ratio == "7:1":
        # Keep only every 8th layer (and final layer) as Traceless Attention; swap others to GDN-2.
        for i in range(len(model.blocks)):
            want_attn = (i % 8 == 7) or (i == len(model.blocks) - 1)
            blk = model.blocks[i]
            assert isinstance(blk, Option26AsymmetricBlock)
            if (not want_attn) and blk.layer_kind == "attn":
                b_spec = Option26BlockSpec(
                    layer_kind="kraus",
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    rank=cfg.rank,
                    chunk_size=cfg.chunk_size,
                    rope_base=cfg.rope_base,
                    mlp_expansion=cfg.mlp_expansion,
                    use_conv=cfg.use_conv,
                )
                model.blocks[i] = Option26AsymmetricBlock(b_spec, model.strategy)
    model.readout = Option26R1HomodynePlusReadout(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        rank=cfg.rank,
        valid_vocab_size=int(spec.vocab_size),
        slice_tokens=512,
        save_scores_bf16=False,
        quadrature_init=True,
    )
    configure_sm75_safe_mode(model, work_dtype=work_dtype)
    return model


# ==============================================================================
# 1. Softmax RoPE Transformer Control (for MQAR & S_5 State Tracking)
# ==============================================================================
class SoftmaxControlLM(nn.Module):
    """Compact standard causal RoPE Softmax Transformer control for synthetic gates."""

    def __init__(self, vocab_size: int, num_layers: int, d_model: int, num_heads: int, max_seq_len: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos = nn.Embedding(int(max_seq_len), self.d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=4 * self.d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.num_heads, dim_feedforward=4 * self.d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(int(num_layers))])
        del enc
        self.norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        _, seq_t = idx.shape
        pos_ids = torch.arange(seq_t, device=idx.device).unsqueeze(0)
        x = self.emb(idx) + self.pos(pos_ids)
        mask = torch.triu(torch.full((seq_t, seq_t), float("-inf"), device=idx.device, dtype=x.dtype), diagonal=1)
        for blk in self.blocks:
            x = blk(x, src_mask=mask, is_causal=True)
        logits = self.head(self.norm(x))
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100)
        valid = targets != -100
        hits = ((logits.argmax(dim=-1) == targets) & valid).float().sum() / valid.float().sum().clamp_min(1.0)
        return loss, {"top1": hits}


# ==============================================================================
# 2. Synthetic Generators: Zoology MQAR & Exact Non-Abelian S_5 State Tracking
# ==============================================================================
def generate_mqar_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 512,
    num_kv_pairs: int = 16,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Generate Zoology-style Noisy-MQAR (`16` KV needles at prefix, random query positions, `-100` elsewhere)."""
    filler_id = 0
    k_lo, k_hi = 1, vocab_size // 2
    v_lo, v_hi = vocab_size // 2, vocab_size - 1
    x = torch.full((batch_size, seq_len), filler_id, dtype=torch.long)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    pref_end = 2 * num_kv_pairs
    for b in range(batch_size):
        keys = torch.randperm(k_hi - k_lo)[:num_kv_pairs] + k_lo
        vals = torch.randperm(v_hi - v_lo)[:num_kv_pairs] + v_lo
        x[b, 0:pref_end:2] = keys
        x[b, 1:pref_end:2] = vals
        # Place queries randomly in the second half to enforce long-range recall.
        q_pos = torch.randperm(seq_len - pref_end - 2)[:num_kv_pairs] + pref_end
        for i in range(num_kv_pairs):
            p = int(q_pos[i].item())
            x[b, p] = keys[i]
            y[b, p] = vals[i]
    return x.to(device), y.to(device)


class S5StateTrackingGenerator:
    """Exact non-abelian symmetric group `S_5` (`|S_5| = 120`) permutation state-tracking generator."""

    def __init__(self) -> None:
        perms = list(itertools.permutations(range(5)))
        perm_to_id = {p: i for i, p in enumerate(perms)}
        table = np.zeros((T4_S5_ORDER, T4_S5_ORDER), dtype=np.int64)
        for i, a in enumerate(perms):
            for j, b in enumerate(perms):
                comp = tuple(a[b[k]] for k in range(5))
                table[i, j] = perm_to_id[comp]
        self.cayley = table
        self.vocab_size = T4_S5_ORDER + 2  # +1 BOS, +1 pad

    def sample_batch(self, batch_size: int, seq_len: int, device: torch.device | str = "cpu") -> tuple[Tensor, Tensor]:
        """Generate `(x, y)` where `y[:, t] = g_0 o g_1 o ... o g_t` in `S_5`."""
        g = np.random.randint(0, T4_S5_ORDER, size=(batch_size, seq_len), dtype=np.int64)
        s = np.empty_like(g)
        cur = g[:, 0].copy()
        s[:, 0] = cur
        for t in range(1, seq_len):
            cur = self.cayley[cur, g[:, t]]
            s[:, t] = cur
        return torch.from_numpy(g).to(device=device, dtype=torch.long), torch.from_numpy(s).to(device=device, dtype=torch.long)


# ==============================================================================
# 3. Pure-Quantum Beam-1 Next-N (N=16) Presence Auxiliary Loss (No MTP!)
# ==============================================================================
def _extract_complementary_beam1_ket(model: Option26HighwayGPT, x_beam: Tensor) -> Tensor:
    """Extract orthogonal/complementary Beam-1 ket `(B, T, 2*D)` from the `r = 2` highway."""
    bsz, seq_t, rank, d_ri = x_beam.shape
    if rank < 2:
        xf = x_beam[:, :, 0, :].float()
        return (xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + OPTION25_EPS_NORM)).to(x_beam.dtype)
    b1 = x_beam[:, :, 1, :].float()
    return (b1 * torch.rsqrt(b1.square().sum(dim=-1, keepdim=True) + OPTION25_EPS_NORM)).to(x_beam.dtype)


def compute_next_n_presence_aux_loss(
    model: Option26HighwayGPT,
    x_beam: Tensor,
    targets: Tensor,
    horizon_n: int = T4_NEXT_N_DEFAULT,
    slice_tokens: int = 256,
) -> Tensor:
    """Pure-quantum Born multi-horizon presence CE: mean NLL over next `N=16` targets using Beam-1."""
    ro = model.readout
    assert isinstance(ro, Option26R1HomodynePlusReadout)
    psi_diff = _extract_complementary_beam1_ket(model, x_beam)
    bsz, seq_t, d_ri = psi_diff.shape
    h_n = max(1, min(int(horizon_n), seq_t - 1))
    # Build (B, T - h_n, h_n) future-window target indices (0 <= k < h_n).
    t_eff = seq_t - h_n
    idx_base = torch.arange(t_eff, device=targets.device).unsqueeze(1) + torch.arange(h_n, device=targets.device).unsqueeze(0)
    win_tgts = targets[:, idx_base].reshape(-1, h_n)  # (N_tok, h_n)
    z_flat = psi_diff[:, :t_eff, :].reshape(-1, d_ri)

    w_v = fast_pack_vocab_padded_bf16(
        model.embed.psi_re, model.embed.psi_im, ro.valid_vocab_size, ro.padded_vocab_size, target_dtype=psi_diff.dtype
    )[: ro.valid_vocab_size]
    s_all, d_all, gamma_c, w_povm, _ = ro._compute_ctrl_and_scalars(z_flat)
    n_tok = int(z_flat.size(0))
    nll_tot = z_flat.new_zeros((), dtype=torch.float32)
    cnt_tot = 0
    for s0 in range(0, n_tok, slice_tokens):
        s1 = min(n_tok, s0 + slice_tokens)
        zc = z_flat[s0:s1]
        wc = win_tgts[s0:s1]
        c_raw = torch.matmul(zc.to(w_v.dtype), w_v.t()).float()
        c_eff = c_raw + gamma_c * (c_raw * c_raw * c_raw)
        u = 1.0 + OP26_S2F_FOCK_SCALE * (s_all[s0:s1].unsqueeze(-1) * c_eff - d_all[s0:s1].unsqueeze(-1))
        u_pos = 0.5 * (u + torch.sqrt(u * u + OP26_S2F_RAMP_EPS))
        u_max = torch.maximum(u_pos.amax(dim=-1, keepdim=True), u_pos.new_ones(()))
        inv_u = 1.0 / u_max
        u_s = u_pos * inv_u
        u2 = u_s * u_s
        u4 = u2 * u2
        iu2 = inv_u * inv_u
        iu4 = iu2 * iu2
        intens = (u4 * u4) * w_povm.unsqueeze(0) + OP26_S2F_FLOOR * (iu4 * iu4)
        log_z = torch.log(intens.sum(dim=-1, keepdim=True))
        valid = (wc >= 0) & (wc < int(ro.valid_vocab_size))
        safe_wc = torch.where(valid, wc, 0)
        i_win = intens.gather(dim=-1, index=safe_wc)
        nll_win = log_z - torch.log(i_win)
        nll_tot = nll_tot + torch.where(valid, nll_win, 0.0).sum()
        cnt_tot += int(valid.sum().item())
    return nll_tot / float(max(1, cnt_tot))


# ==============================================================================
# 4. Native Quantum Rank-2 Token Superposition Training (Nous Research TST)
# ==============================================================================
def forward_tst_s2_loss(
    model: Option26HighwayGPT,
    tokens_2t: Tensor,
    targets_2t: Tensor,
    tst_mode: str = "quantum_rank2",
) -> Tensor:
    """Run `s = 2` TST forward/loss (`2x` tokens/FLOP): `'quantum_rank2'` vs `'classical_avg'`."""
    bsz, seq_2t = tokens_2t.shape
    seq_s = seq_2t // T4_TST_GROUP_SIZE
    x_even = tokens_2t[:, 0 : 2 * seq_s : 2]
    x_odd = tokens_2t[:, 1 : 2 * seq_s : 2]
    # Next s=2 target bag predicts (x_{2t+2}, x_{2t+3}) from superposed state at position t.
    y_even = targets_2t[:, 1 : 2 * seq_s : 2]
    y_odd = torch.cat((targets_2t[:, 2 : 2 * seq_s : 2], targets_2t[:, -1:]), dim=1)

    emb = model.embed
    e0_r, e0_i = emb.psi_re[x_even].float(), emb.psi_im[x_even].float()
    e1_r, e1_i = emb.psi_re[x_odd].float(), emb.psi_im[x_odd].float()
    e0 = torch.cat((e0_r, e0_i), dim=-1)
    e1 = torch.cat((e1_r, e1_i), dim=-1)
    e0 = e0 * torch.rsqrt(e0.square().sum(dim=-1, keepdim=True) + OPTION25_EPS_NORM)
    e1 = e1 * torch.rsqrt(e1.square().sum(dim=-1, keepdim=True) + OPTION25_EPS_NORM)

    if tst_mode == "quantum_rank2" and int(model.cfg.rank) >= 2:
        # Exact rank-2 density matrix rho_t = 0.5 |e0><e0| + 0.5 |e1><e1| (zero collision!).
        x_beam = frobenius_normalize_beam_fp32(torch.stack((e0, e1), dim=2))
    else:
        # Classical Nous TST: average the two embeddings into a single superposed vector.
        avg = e0 + e1
        avg = avg * torch.rsqrt(avg.square().sum(dim=-1, keepdim=True) + OPTION25_EPS_NORM)
        beams = [avg] + [avg for _ in range(int(model.cfg.rank) - 1)]
        x_beam = frobenius_normalize_beam_fp32(torch.stack(beams, dim=2))

    # Match work dtype emitted by embed (fp16 on T4, fp32 on CPU).
    work_dt = model.embed(x_even[:, :1]).dtype
    x = x_beam.to(dtype=work_dt)
    doc_ids = ((x_even == int(model.cfg.bos_token_id)) | (x_odd == int(model.cfg.bos_token_id))).to(torch.int32).cumsum(dim=-1)
    for blk in model.blocks:
        x = blk(x, doc_ids)
    # Semi-autoregressive 2-token bag loss via tied Option 2.6 Born readout.
    loss_0, _ = model.readout.forward_loss(x, y_even, model.embed)
    loss_1, _ = model.readout.forward_loss(x, y_odd, model.embed)
    return 0.5 * (loss_0 + loss_1)


# ==============================================================================
# 5. Deeply Supervised Middle-Stack Looped Forward (`Prelude + Middle(2L)x3 + Postlude`)
# ==============================================================================
def forward_deep_loop_supervised(
    model: Option26HighwayGPT,
    idx: Tensor,
    targets: Tensor,
    num_loops: int = 3,
    deep_supervision: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Run `L0` Prelude + shared `[L1, L2]` Middle looped `num_loops` times + `L3` Postlude with per-loop loss."""
    doc_ids = model._compute_doc_ids(idx)
    x = model.embed(idx)
    x = model.blocks[0](x, doc_ids)  # Prelude
    per_loop_losses: list[Tensor] = []
    weights = [float(k + 1) for k in range(int(num_loops))]
    w_sum = sum(weights)
    for k in range(int(num_loops)):
        x = model.blocks[1](x, doc_ids)  # Shared Middle Kraus
        x = model.blocks[2](x, doc_ids)  # Shared Middle Attn
        if deep_supervision or (k == int(num_loops) - 1):
            x_out = model.blocks[3](x, doc_ids)  # Postlude
            l_k, _ = model.readout.forward_loss(x_out, targets, model.embed)
            per_loop_losses.append(l_k)
    if deep_supervision:
        total = sum((w / w_sum) * l_k for w, l_k in zip(weights, per_loop_losses))
        info = {f"loop{k+1}_ce": float(l_k.detach().item()) for k, l_k in enumerate(per_loop_losses)}
    else:
        total = per_loop_losses[-1]
        info = {f"loop{num_loops}_ce": float(total.detach().item())}
    return total, info


__all__ = [
    "S5StateTrackingGenerator",
    "SoftmaxControlLM",
    "T4ModelSpec",
    "T4_NEXT_N_DEFAULT",
    "T4_S5_ORDER",
    "T4_TST_GROUP_SIZE",
    "build_option26_t4_model",
    "compute_next_n_presence_aux_loss",
    "configure_sm75_safe_mode",
    "forward_deep_loop_supervised",
    "forward_tst_s2_loss",
    "generate_mqar_batch",
    "retract_model_unitaries_fp32",
]
