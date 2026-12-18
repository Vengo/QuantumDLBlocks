"""Option 2.6 ("1x-FLOP Asymmetric Multi-Beam Highway") GPT Architecture, Diagnostics & Optimizers.

When to Use This Building Block:
- Use `Option26HighwayGPT`, `Option26HighwayConfig`, `partition_option26_parameters`,
  `Option26RiemannianOptimizer`, `build_option26_optimizer`, and `compute_option26_analytical_gf_per_tok`
  for the Option 2.6 (`L = 6, D = 512, H = 8, d_head = 64, r = 2|4`) Asymmetric Multi-Beam Highway LM
  with 3:1 `[K, K, K, A, K, A]` stack, `chunked_flat_born` or `bach_hermitian` readout,
  `use_grad_checkpoint = False` default (+ `selective_highway_ckpt` option), and `pure_quantum` vs `hybrid`.
- Compatible with `evaluate_qubit_ensemble_rep64k` / `evaluate_qubit_ensemble_shard0_validation` via
  `prepare_eval_cache()`, `invalidate_eval_cache()`, and `evaluate_chunked_nll_and_top1(x_b, y_b)`.

Why It Was Built & Provenance (Option 2.6 / `PROJECT_OPT26.md` Features #6-#7):
- Cuts sublayer FLOPs in half (`0.547357 GF/tok` trunk `3xfwd`, `66.16M` active trunk params) via
  highway-basis Fermi-Dirac energy splitting + asymmetric `H^pre`/`H^post`/`U(r) H^res` `mHC` highway,
  disables block-level recomputation by default, routes `adam_tau` (`10x` LR), `h_res_unitary_{re,im}`
  (`NS-2` polar retraction), and Bach `w_vocab -> adam_embed` (`3e-3`) / `w_proj -> muon_real_matrices`,
  and stays 100% compliant with AST (`--strict`), Rule 9, and Gate G4 (`StrictQuantumDispatchMode`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from qdlblocks.layers.option26_highway import (
    OPTION26_ATTN_TELEM_CHUNK,
    OPTION26_CHUNK_SIZE,
    OPTION26_DEFAULT_RAMP_POWER,
    OPTION26_DEFAULT_RANK,
    OPTION26_D_MODEL,
    OPTION26_EPS_NORM,
    OPTION26_FRAME_K,
    OPTION26_MLP_ALIGN,
    OPTION26_MLP_EXPANSION,
    OPTION26_NUM_HEADS,
    OPTION26_ROPE_BASE,
    LayerKind,
    Option26AsymmetricBlock,
    Option26BlockSpec,
    Option26Layer0PurifiedEmbedding,
    Option26TracelessBornAttentionLayer,
    alg_ramp,
)
from qdlblocks.layers.option26_hybrid_nonlinearities import (
    HybridAttnMode,
    NonlinearityMode,
    resolve_option26_nonlinearity_strategy,
)
from qdlblocks.layers.option26_readout import (
    OPTION26_BACH_PACKET_DIM,
    OPTION26_BACH_PROJ_DIM,
    OPTION26_READOUT_SLICE_TOKENS,
    Option25ChunkedFlatBornReadout,
    Option26BachHermitianReadout,
)
from qdlblocks.layers.option26_tngram import Option26CollisionFreeTNGramMemory
from qdlblocks.layers.option25_purified_highway import OPTION25_VOCAB_CHUNK_SIZE
from qdlblocks.optim.muon import StiefelMuon
from qdlblocks.optim.wave110_cuda_riemannian_muon import (
    W110_OPT_ADAM_BETA1,
    W110_OPT_ADAM_BETA2,
    W110_OPT_ADAM_EPS,
    W110_OPT_MUON_MOMENTUM,
    W110_OPT_MUON_MOMENTUM_INIT,
    W110_OPT_MUON_MOMENTUM_WARMUP,
    _apply_wd_step,
    _polar_express_complex_compiled,
    _polar_express_complex_eager,
    _polar_express_real_compiled,
    _polar_express_real_eager,
    _unitary_step_kernel_compiled,
    _unitary_step_kernel_eager,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Feature #7
# ==============================================================================
OPTION26_DEFAULT_VOCAB_SIZE: int = 50304
OPTION26_DEFAULT_VALID_VOCAB_SIZE: int = 50257
OPTION26_DEFAULT_BOS_TOKEN_ID: int = 50256
OPTION26_DEFAULT_NUM_LAYERS: int = 6
OPTION26_DEFAULT_MAX_SEQ_LEN: int = 2048
OPTION26_STACK_PERIOD: int = 4
OPTION26_ATTN_OFFSET_IN_PERIOD: int = 3
OPTION26_VOCAB_CHUNK_SIZE: int = OPTION25_VOCAB_CHUNK_SIZE
OPTION26_DEFAULT_MUON_LR: float = 0.015
OPTION26_DEFAULT_MUON_WD: float = 0.01
OPTION26_DEFAULT_STIEFEL_PENALTY: float = 0.02
OPTION26_DEFAULT_ADAM_BODY_LR: float = 3.0e-4
OPTION26_DEFAULT_ADAM_TAU_LR: float = 3.0e-3
OPTION26_DEFAULT_ADAM_EMBED_LR: float = 3.0e-3
OPTION26_DEFAULT_ADAM_READOUT_LR: float = 8.0e-3
OPTION26_DEFAULT_ADAM_BETAS: tuple[float, float] = (0.80, 0.95)
OPTION26_DEFAULT_GRAD_CLIP: float = 1.0
OPTION26_DIAG_EIG_EPS: float = 1.0e-12
OPTION26_UNITARY_NS_POLISH_STEPS: int = 3
OPTION26_DEFAULT_R_DIFF: int = 32
OPTION26_DEFAULT_LAMBDA_DIFF_MIN: float = 0.05
OPTION26_DEFAULT_LAMBDA_DIFF_MAX: float = 0.35
OPTION26_DEFAULT_VAC_PROJ_FLOOR: float = 0.05
OPTION26_DEFAULT_NGRAM_RANK: int = 128
OPTION26_DEFAULT_NGRAM_LAYERS: tuple[int, ...] = (0, 1, 2)

ReadoutType = Literal["chunked_flat_born", "bach_hermitian", "diffuse_homodyne_plus"]


@dataclass(frozen=True)
class Option26HighwayConfig:
    """Configuration for `Option26HighwayGPT` (`use_grad_checkpoint = False` default)."""

    vocab_size: int = OPTION26_DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = OPTION26_DEFAULT_VALID_VOCAB_SIZE
    bos_token_id: int = OPTION26_DEFAULT_BOS_TOKEN_ID
    num_layers: int = OPTION26_DEFAULT_NUM_LAYERS
    d_model: int = OPTION26_D_MODEL
    num_heads: int = OPTION26_NUM_HEADS
    rank: int = OPTION26_DEFAULT_RANK
    frame_k: int = OPTION26_FRAME_K
    chunk_size: int = OPTION26_CHUNK_SIZE
    rope_base: float = OPTION26_ROPE_BASE
    mlp_expansion: float = OPTION26_MLP_EXPANSION
    max_seq_len: int = OPTION26_DEFAULT_MAX_SEQ_LEN
    mode: NonlinearityMode = "pure_quantum"
    hybrid_attn_mode: HybridAttnMode = "relu_sq"
    attn_ramp_power: int = OPTION26_DEFAULT_RAMP_POWER
    use_conv: bool = True
    last_layer_attn: bool = True
    readout_type: ReadoutType = "chunked_flat_born"
    readout_slice_tokens: int = OPTION26_READOUT_SLICE_TOKENS
    vocab_chunk_size: int = OPTION26_VOCAB_CHUNK_SIZE
    bach_packet_dim: int = OPTION26_BACH_PACKET_DIM
    bach_proj_dim: int = OPTION26_BACH_PROJ_DIM
    r_diff: int = OPTION26_DEFAULT_R_DIFF
    lambda_diff_min: float = OPTION26_DEFAULT_LAMBDA_DIFF_MIN
    lambda_diff_max: float = OPTION26_DEFAULT_LAMBDA_DIFF_MAX
    vac_proj_floor: float = OPTION26_DEFAULT_VAC_PROJ_FLOOR
    use_tngram: bool = False
    ngram_rank: int = OPTION26_DEFAULT_NGRAM_RANK
    ngram_layers: tuple[int, ...] = OPTION26_DEFAULT_NGRAM_LAYERS
    use_grad_checkpoint: bool = False
    grad_checkpoint_every: int = 2
    selective_highway_ckpt: bool = False

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if int(self.frame_k) < 1:
            raise ValueError(f"frame_k must be >= 1, got {self.frame_k}")
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model={self.d_model} must divide num_heads={self.num_heads}")
        if self.d_model % self.bach_packet_dim != 0:
            raise ValueError(f"d_model={self.d_model} must divide bach_packet_dim={self.bach_packet_dim}")
        if int(self.rank) not in (1, 2, 4):
            raise ValueError(f"rank must be in (1, 2, 4), got {self.rank}")
        if self.grad_checkpoint_every < 1:
            raise ValueError(f"grad_checkpoint_every must be >= 1, got {self.grad_checkpoint_every}")
        if self.mode not in ("pure_quantum", "hybrid"):
            raise ValueError(f"Unknown mode={self.mode!r}")
        if self.hybrid_attn_mode not in ("relu_sq", "boltzmann_softmax"):
            raise ValueError(f"Unknown hybrid_attn_mode={self.hybrid_attn_mode!r}")
        if int(self.attn_ramp_power) not in (2, 3):
            raise ValueError(f"Unsupported attn_ramp_power={self.attn_ramp_power}")
        if self.readout_type not in ("chunked_flat_born", "bach_hermitian", "diffuse_homodyne_plus"):
            raise ValueError(f"Unknown readout_type={self.readout_type!r}")
        if int(self.r_diff) < 1 or int(self.ngram_rank) < 1:
            raise ValueError(f"r_diff={self.r_diff} and ngram_rank={self.ngram_rank} must be >= 1")
        if not (0.0 <= float(self.lambda_diff_min) <= float(self.lambda_diff_max) <= 1.0):
            raise ValueError("lambda_diff_min/max must satisfy 0 <= min <= max <= 1")
        if not (float(self.vac_proj_floor) >= 0.0):
            raise ValueError(f"vac_proj_floor must be >= 0.0, got {self.vac_proj_floor}")
        if any(int(i) < 0 for i in self.ngram_layers):
            raise ValueError(f"ngram_layers must be non-negative, got {self.ngram_layers}")
        if self.use_tngram and any(int(i) >= int(self.num_layers) for i in self.ngram_layers):
            raise ValueError(
                f"ngram_layers indices must be < num_layers ({self.num_layers}), got {self.ngram_layers}"
            )

    @property
    def nonlinearity_mode(self) -> NonlinearityMode:
        """Alias `nonlinearity_mode` to `mode` for Option 2.5 script compatibility."""
        return self.mode


@dataclass(frozen=True)
class Option26OptimizerConfig:
    """Optimizer hyperparameters for `Option26RiemannianOptimizer` (`adam_tau` 10x LR)."""

    muon_lr: float = OPTION26_DEFAULT_MUON_LR
    muon_wd: float = OPTION26_DEFAULT_MUON_WD
    stiefel_penalty: float = OPTION26_DEFAULT_STIEFEL_PENALTY
    adam_body_lr: float = OPTION26_DEFAULT_ADAM_BODY_LR
    adam_tau_lr: float = OPTION26_DEFAULT_ADAM_TAU_LR
    adam_embed_lr: float = OPTION26_DEFAULT_ADAM_EMBED_LR
    adam_readout_lr: float = OPTION26_DEFAULT_ADAM_READOUT_LR
    adam_betas: tuple[float, float] = OPTION26_DEFAULT_ADAM_BETAS
    grad_clip_norm: float = OPTION26_DEFAULT_GRAD_CLIP


def resolve_option26_layer_schedule(num_layers: int, last_layer_attn: bool = True) -> tuple[LayerKind, ...]:
    """Resolve 3:1 hybrid stack schedule (`[K, K, K, A, K, A]` at `L=6` with `last_layer_attn=True`)."""
    n_l = int(num_layers)
    return tuple(
        "attn" if ((i % OPTION26_STACK_PERIOD) == OPTION26_ATTN_OFFSET_IN_PERIOD or (last_layer_attn and i == n_l - 1))
        else "kraus"
        for i in range(n_l)
    )


def compute_option26_analytical_gf_per_tok(
    cfg: Option26HighwayConfig,
    seq_len: int,
    full_gate_proj: bool = True,
) -> float:
    """Compute analytical `3xfwd` GFLOPs/token for Option 2.6 (`1.782473` / `0.881302` at `L=6, D=512, r=2`)."""
    d_m = float(cfg.d_model)
    n_h = float(cfg.num_heads)
    d_h = d_m / n_h
    c_sz = float(cfg.chunk_size)
    seq_f = float(seq_len)
    sched = resolve_option26_layer_schedule(cfg.num_layers, cfg.last_layer_attn)
    n_attn = float(sum(1 for k in sched if k == "attn"))
    n_kraus = float(cfg.num_layers) - n_attn

    raw_hid = max(32, int(round(2.0 * d_m * float(cfg.mlp_expansion))))
    d_hid = float(((raw_hid + OPTION26_MLP_ALIGN - 1) // OPTION26_MLP_ALIGN) * OPTION26_MLP_ALIGN)
    if int(d_hid) % 2 != 0:
        d_hid += 1.0

    kraus_fwd = n_kraus * (48.0 * d_m * d_m + 64.0 * n_h * c_sz * d_h)
    if not full_gate_proj:
        kraus_fwd -= n_kraus * (2.0 * (2.0 * d_m) * (2.0 * d_m) - 2.0 * n_h * d_h * (2.0 * d_h))
    attn_fwd = n_attn * (32.0 * d_m * d_m + 6.0 * seq_f * d_m)
    mlp_fwd = float(cfg.num_layers) * (6.0 * (2.0 * d_m) * d_hid)
    trunk_fwd = kraus_fwd + attn_fwd + mlp_fwd

    v_act = float(cfg.valid_vocab_size)
    if cfg.readout_type == "chunked_flat_born":
        ro_fwd = float(cfg.rank) * 4.0 * (2.0 * d_m) * v_act
    elif cfg.readout_type == "diffuse_homodyne_plus":
        ro_fwd = (2.0 * (2.0 * d_m) + 2.0 * float(cfg.r_diff)) * v_act
    else:
        n_pkt = cfg.d_model // cfg.bach_packet_dim
        packed_dim = float(n_pkt * cfg.bach_packet_dim * cfg.bach_packet_dim)
        feat_dim = float(cfg.bach_proj_dim if cfg.bach_proj_dim > 0 else packed_dim)
        proj_fwd = 2.0 * packed_dim * float(cfg.bach_proj_dim) if cfg.bach_proj_dim > 0 else 0.0
        ro_fwd = proj_fwd + 2.0 * feat_dim * v_act
    return 3.0 * (trunk_fwd + ro_fwd) / 1.0e9


def _build_diffuse_homodyne_readout(cfg: Option26HighwayConfig, w_vocab_ref: Any = None) -> nn.Module:
    """Lazy-import and instantiate `Option26DiffuseHomodynePlusReadout` matching M2 contract."""
    from qdlblocks.layers.option26_diffuse_homodyne import (
        Option26DiffuseHomodynePlusConfig,
        Option26DiffuseHomodynePlusReadout,
    )

    ro_cfg = Option26DiffuseHomodynePlusConfig(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        rank=cfg.rank,
        valid_vocab_size=cfg.valid_vocab_size,
        padded_vocab_size=cfg.vocab_size,
        r_diff=cfg.r_diff,
        lambda_min=cfg.lambda_diff_min,
        lambda_max=cfg.lambda_diff_max,
        vac_proj_floor=cfg.vac_proj_floor,
        slice_tokens=cfg.readout_slice_tokens,
        quadrature_init=True,
    )
    return Option26DiffuseHomodynePlusReadout(ro_cfg, w_vocab_ref=w_vocab_ref)


def _compute_gram_eigs_real_block(psi_bf16: Tensor) -> tuple[Tensor, dict[str, float]]:
    """Compute exact non-zero eigenvalues of `rho = Psi^T Psi^*` via `(r x r)` Gram `G = Psi^* Psi^T`."""
    d_m = psi_bf16.size(-1) // 2
    pf = psi_bf16.float()
    pr, pi = pf[..., :d_m], pf[..., d_m:]
    frob_sq = (pr.square() + pi.square()).sum(dim=(-2, -1))
    frob_err = float((frob_sq.sqrt() - 1.0).abs().max().item())

    g_re = torch.matmul(pr, pr.transpose(-2, -1)) + torch.matmul(pi, pi.transpose(-2, -1))
    g_im = torch.matmul(pr, pi.transpose(-2, -1)) - torch.matmul(pi, pr.transpose(-2, -1))
    herm_re_err = (g_re - g_re.transpose(-2, -1)).abs().max()
    herm_im_err = (g_im + g_im.transpose(-2, -1)).abs().max()
    herm_err = float(torch.maximum(herm_re_err, herm_im_err).item())

    tr = torch.diagonal(g_re, dim1=-2, dim2=-1).sum(dim=-1)
    max_trace_err = float((tr - 1.0).abs().max().item())

    top = torch.cat((g_re, -g_im), dim=-1)
    bot = torch.cat((g_im, g_re), dim=-1)
    sym = torch.cat((top, bot), dim=-2)
    sym = 0.5 * (sym + sym.transpose(-2, -1))
    eigs = torch.linalg.eigvalsh(sym)[..., ::2]
    min_eig = float(eigs.min().item())

    purity = (g_re.square() + g_im.square()).sum(dim=(-2, -1))
    mean_purity = float(purity.mean().item())
    eff_rank_inv = 1.0 / max(OPTION26_DIAG_EIG_EPS, mean_purity)

    probs = alg_ramp(eigs, 1.0e-9)
    probs = probs / (probs.sum(dim=-1, keepdim=True) + OPTION26_EPS_NORM)
    vn_ent = -(probs * torch.log(probs + OPTION26_DIAG_EIG_EPS)).sum(dim=-1).mean().item()
    eff_rank_vn = math.exp(min(10.0, float(vn_ent)))
    return eigs, {
        "max_frob_err": frob_err,
        "herm_err": herm_err,
        "max_trace_err": max_trace_err,
        "min_eig": min_eig,
        "mean_purity": mean_purity,
        "eff_rank_inv_purity": eff_rank_inv,
        "eff_rank_vn": eff_rank_vn,
    }


class Option26HighwayGPT(nn.Module):
    """Option 2.6 Asymmetric Multi-Beam Highway LM (`3:1` GDN-2 + Traceless Attn, `1x` sublayers)."""

    def __init__(self, cfg: Option26HighwayConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.strategy = resolve_option26_nonlinearity_strategy(
            cfg.mode,
            hybrid_attn_mode=cfg.hybrid_attn_mode,
            attn_ramp_power=int(cfg.attn_ramp_power),
        )
        self.embed = Option26Layer0PurifiedEmbedding(
            vocab_size=cfg.vocab_size,
            strategy=self.strategy,
            d_model=cfg.d_model,
            rank=cfg.rank,
            frame_k=cfg.frame_k,
        )
        self.tngram: Option26CollisionFreeTNGramMemory | None = (
            Option26CollisionFreeTNGramMemory(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                rank_ng=cfg.ngram_rank,
                inject_layers=cfg.ngram_layers,
            )
            if cfg.use_tngram
            else None
        )
        self.layer_schedule = resolve_option26_layer_schedule(cfg.num_layers, cfg.last_layer_attn)
        blocks: list[Option26AsymmetricBlock] = []
        for kind in self.layer_schedule:
            b_spec = Option26BlockSpec(
                layer_kind=kind,
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                rank=cfg.rank,
                chunk_size=cfg.chunk_size,
                rope_base=cfg.rope_base,
                mlp_expansion=cfg.mlp_expansion,
                use_conv=cfg.use_conv,
            )
            blocks.append(
                Option26AsymmetricBlock(b_spec, self.strategy, selective_highway_ckpt=cfg.selective_highway_ckpt)
            )
        self.blocks = nn.ModuleList(blocks)
        if cfg.readout_type == "chunked_flat_born":
            self.readout: nn.Module = Option25ChunkedFlatBornReadout(
                strategy=self.strategy,
                valid_vocab_size=cfg.valid_vocab_size,
                slice_tokens=cfg.readout_slice_tokens,
                vocab_chunk_size=cfg.vocab_chunk_size,
            )
        elif cfg.readout_type == "diffuse_homodyne_plus":
            self.readout = _build_diffuse_homodyne_readout(cfg, w_vocab_ref=self.embed)
        else:
            self.readout = Option26BachHermitianReadout(
                strategy=self.strategy,
                d_model=cfg.d_model,
                valid_vocab_size=cfg.valid_vocab_size,
                packet_dim=cfg.bach_packet_dim,
                proj_dim=cfg.bach_proj_dim,
                slice_tokens=cfg.readout_slice_tokens,
            )
        self._compiled_blocks: list[Any] = []
        self.active_num_layers: int | None = None

    def _active_blocks(self) -> list[nn.Module]:
        n_tot = len(self.blocks)
        n_act = n_tot if self.active_num_layers is None else max(1, min(n_tot, int(self.active_num_layers)))
        return list(self.blocks)[:n_act]

    def enable_compiled_blocks(self, dynamic: bool = False) -> None:
        """Compile per-layer blocks outside `nn.Module` state while keeping chunked readout eager."""
        self._compiled_blocks = [torch.compile(blk, dynamic=dynamic) for blk in self.blocks]

    def disable_compiled_blocks(self) -> None:
        """Disable compiled block dispatch and revert to eager `self.blocks`."""
        self._compiled_blocks = []

    def _compute_doc_ids(self, idx: Tensor) -> Tensor:
        return (idx == int(self.cfg.bos_token_id)).to(torch.int32).cumsum(dim=-1)

    def forward_backbone_from_beam(
        self, x: Tensor, doc_ids: Tensor, ng_feat: Tensor | None = None
    ) -> Tensor:
        """Run the active 3:1 asymmetric highway stack from a normalized `(B, T, r, 2*D)` `bf16` beam."""
        every = max(1, int(self.cfg.grad_checkpoint_every))
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled())
        can_compile = bool(self._compiled_blocks) and (torch._C._len_torch_dispatch_stack() == 0)
        for i, blk in enumerate(self._active_blocks()):
            fn = self._compiled_blocks[i] if can_compile else blk
            inj = self.tngram.get_layer_injector(i) if self.tngram is not None else None
            if use_ckpt and (i % every == 0):
                if inj is not None:
                    x = checkpoint(fn, x, doc_ids, inj, ng_feat, use_reentrant=False)
                else:
                    x = checkpoint(fn, x, doc_ids, use_reentrant=False)
            elif inj is not None:
                x = fn(x, doc_ids, inj, ng_feat)
            else:
                x = fn(x, doc_ids)
        return x

    def forward_backbone(self, idx: Tensor) -> Tensor:
        """Run Layer-0 embedding and 3:1 asymmetric highway stack returning `(B, T, r, 2*D)` `bf16`."""
        doc_ids = self._compute_doc_ids(idx)
        x = self.embed(idx)
        ng_feat = self.tngram.compute_ngram_features(idx, doc_ids) if self.tngram is not None else None
        return self.forward_backbone_from_beam(x, doc_ids, ng_feat=ng_feat)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Run asymmetric highway + configured chunked readout returning `(loss, aux)`."""
        x_out = self.forward_backbone(idx)
        return self.readout.forward_loss(x_out, targets, self.embed)

    def forward_tst_s2_loss(self, idx_2t: Tensor, targets_2t: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Run `s = 2` classical-average Token Superposition (`2x` real tokens/trunk step) with full `embed` + compiled blocks."""
        seq_s = int(idx_2t.size(1)) // 2
        x_even = idx_2t[:, 0 : 2 * seq_s : 2]
        x_odd = idx_2t[:, 1 : 2 * seq_s : 2]
        y_even = targets_2t[:, 1 : 2 * seq_s : 2]
        pad_ign = torch.full((idx_2t.size(0), 1), -100, device=targets_2t.device, dtype=targets_2t.dtype)
        y_odd = torch.cat((targets_2t[:, 2 : 2 * seq_s : 2], pad_ign), dim=1)

        x0_f = self.embed.forward_fp32(x_even)
        x1_f = self.embed.forward_fp32(x_odd)
        x_sum = 0.5 * (x0_f + x1_f)
        frob = torch.sqrt(x_sum.square().sum(dim=(-2, -1), keepdim=True) + OPTION26_EPS_NORM)
        x = (x_sum / frob).to(dtype=torch.bfloat16)

        bos = int(self.cfg.bos_token_id)
        doc_ids = ((x_even == bos) | (x_odd == bos)).to(torch.int32).cumsum(dim=-1)
        x_out = self.forward_backbone_from_beam(x, doc_ids, ng_feat=None)
        l0, aux0 = self.readout.forward_loss(x_out, y_even, self.embed)
        l1, _ = self.readout.forward_loss(x_out, y_odd, self.embed)
        return 0.5 * (l0 + l1), aux0

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Return `(loss, aux)` when `targets` is provided, else `(x_beam, aux)`."""
        if targets is not None:
            return self.forward_loss(idx, targets)
        x_out = self.forward_backbone(idx)
        return x_out, {"highway_frob_norm": x_out.detach().float().norm(dim=(-2, -1)).mean()}

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        """Hoist readout eval tables once before chunked validation loops."""
        self.readout.prepare_eval_cache(self.embed)

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Clear cached eval tables after optimizer updates."""
        self.readout.invalidate_eval_cache()

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_b: Tensor, y_b: Tensor) -> tuple[float, float, int]:
        """Contract for `evaluate_qubit_ensemble_rep64k` & `evaluate_qubit_ensemble_shard0_validation`."""
        x_out = self.forward_backbone(x_b)
        return self.readout.evaluate_chunked_nll_and_top1(x_out, y_b, self.embed)

    @torch.no_grad()
    def inspect_layer_purity_invariants(self, idx: Tensor) -> list[dict[str, Any]]:
        """Inspect `||Psi||_F`, Hermiticity, PSD, trace, purity, and effective rank across all layers."""
        reports: list[dict[str, Any]] = []
        doc_ids = self._compute_doc_ids(idx)
        x0_fp32 = self.embed.forward_fp32(idx)
        x = x0_fp32.to(dtype=torch.bfloat16)
        ng_feat = self.tngram.compute_ngram_features(idx, doc_ids) if self.tngram is not None else None
        _, fp32_stats = _compute_gram_eigs_real_block(x0_fp32)
        _, bf16_stats = _compute_gram_eigs_real_block(x)
        reports.append({"layer_name": "embed_0", "fp32_precast": fp32_stats, "bf16_highway": bf16_stats})

        for i, blk in enumerate(self._active_blocks()):
            assert isinstance(blk, Option26AsymmetricBlock)
            inj = self.tngram.get_layer_injector(i) if self.tngram is not None else None
            x = blk(x, doc_ids, inj, ng_feat) if inj is not None else blk(x, doc_ids)
            _, st = _compute_gram_eigs_real_block(x)
            reports.append({"layer_name": f"layer_{i}_{blk.layer_kind}", "bf16_highway": st})
        return reports

    @torch.no_grad()
    def get_layer_purity_and_eff_rank(self, idx: Tensor) -> list[dict[str, Any]]:
        """Return compact per-layer purity `Tr(rho^2)` and effective rank summary (`L0..L5`)."""
        rows = self.inspect_layer_purity_invariants(idx)
        out: list[dict[str, Any]] = []
        for row in rows:
            st = row.get("fp32_precast", row["bf16_highway"])
            out.append({
                "layer_name": row["layer_name"],
                "max_frob_err": st["max_frob_err"],
                "mean_purity": st["mean_purity"],
                "eff_rank_inv_purity": st["eff_rank_inv_purity"],
                "eff_rank_vn": st["eff_rank_vn"],
            })
        return out

    @torch.no_grad()
    def get_attention_tau_range(self) -> dict[str, float]:
        """Return `(min_tau, max_tau, mean_tau)` across all `Option26TracelessBornAttentionLayer`s."""
        taus: list[Tensor] = []
        for blk in self.blocks:
            assert isinstance(blk, Option26AsymmetricBlock)
            if isinstance(blk.mixer, Option26TracelessBornAttentionLayer):
                taus.append(blk.mixer.get_tau_h().detach().float())
        if not taus:
            return {"min_tau": 0.0, "max_tau": 0.0, "mean_tau": 0.0}
        all_t = torch.cat(taus, dim=0)
        return {
            "min_tau": float(all_t.min().item()),
            "max_tau": float(all_t.max().item()),
            "mean_tau": float(all_t.mean().item()),
        }

    @torch.no_grad()
    def get_attention_tau_and_beta_range(self) -> dict[str, float]:
        """Return `(min/max/mean)` for both `tau_h` and `beta_h` across attention layers."""
        taus, betas = [], []
        for blk in self.blocks:
            assert isinstance(blk, Option26AsymmetricBlock)
            if isinstance(blk.mixer, Option26TracelessBornAttentionLayer):
                taus.append(blk.mixer.get_tau_h().detach().float())
                betas.append(blk.mixer.get_beta_h().detach().float())
        if not taus:
            return {"min_tau": 0.0, "max_tau": 0.0, "mean_tau": 0.0, "min_beta": 1.0, "max_beta": 1.0, "mean_beta": 1.0}
        all_t, all_b = torch.cat(taus, dim=0), torch.cat(betas, dim=0)
        return {
            "min_tau": float(all_t.min().item()),
            "max_tau": float(all_t.max().item()),
            "mean_tau": float(all_t.mean().item()),
            "min_beta": float(all_b.min().item()),
            "max_beta": float(all_b.max().item()),
            "mean_beta": float(all_b.mean().item()),
        }

    @torch.no_grad()
    def collect_attention_telemetry(
        self, idx: Tensor, query_chunk_size: int = OPTION26_ATTN_TELEM_CHUNK
    ) -> dict[str, dict[str, float]]:
        """Collect eval-only chunked `fp32` `S_tilde` stats & attention sparsity on `1x` mixer input."""
        doc_ids = self._compute_doc_ids(idx)
        x = self.embed(idx)
        ng_feat = self.tngram.compute_ngram_features(idx, doc_ids) if self.tngram is not None else None
        out: dict[str, dict[str, float]] = {}
        for i, blk in enumerate(self._active_blocks()):
            assert isinstance(blk, Option26AsymmetricBlock)
            inj = self.tngram.get_layer_injector(i) if self.tngram is not None else None
            if isinstance(blk.mixer, Option26TracelessBornAttentionLayer):
                psi_in = blk.get_mixer_input(x)
                if inj is not None and ng_feat is not None:
                    psi_in = inj(psi_in, ng_feat)
                out[f"layer_{i}_attn"] = blk.mixer.compute_attention_telemetry(
                    psi_in, doc_ids, query_chunk_size=query_chunk_size
                )
            x = blk(x, doc_ids, inj, ng_feat) if inj is not None else blk(x, doc_ids)
        return out

    @torch.no_grad()
    def collect_tngram_telemetry(self, idx: Tensor) -> dict[str, dict[str, float]]:
        """Collect eval-only per-layer `TN-gram` gate telemetry (`gate_mean`, `gate_token_var`, `gate_channel_std`)."""
        if self.tngram is None:
            return {}
        doc_ids = self._compute_doc_ids(idx)
        x = self.embed(idx)
        ng_feat = self.tngram.compute_ngram_features(idx, doc_ids)
        kets: dict[int, Tensor] = {}
        for i, blk in enumerate(self.blocks):
            assert isinstance(blk, Option26AsymmetricBlock)
            inj = self.tngram.get_layer_injector(i)
            if inj is not None:
                kets[i] = blk.get_mixer_input(x)
            x = blk(x, doc_ids, inj, ng_feat) if inj is not None else blk(x, doc_ids)
        return self.tngram.compute_gate_telemetry(kets)

    def count_params_breakdown(self) -> dict[str, int]:
        """Return exact breakdown of total, active trunk, sparse embed, readout, and tngram parameter counts."""
        total_p = sum(p.numel() for p in self.parameters())
        trunk_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("blocks."))
        embed_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("embed."))
        readout_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("readout."))
        tngram_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("tngram."))
        return {
            "total_params": int(total_p),
            "active_trunk_params": int(trunk_p),
            "embed_lookup_params": int(embed_p),
            "readout_params": int(readout_p),
            "tngram_params": int(tngram_p),
        }


def partition_option26_parameters(model: Option26HighwayGPT) -> dict[str, list[nn.Parameter]]:
    """Partition 100% of `Option26HighwayGPT` params (`adam_tau` 10x, Bach `w_vocab -> adam_embed`)."""
    param_map = {name: p for name, p in model.named_parameters() if p.requires_grad}
    muon_complex_pairs: list[nn.Parameter] = []
    muon_complex_unitary: list[nn.Parameter] = []
    muon_real_matrices: list[nn.Parameter] = []
    adam_embed: list[nn.Parameter] = []
    adam_body: list[nn.Parameter] = []
    adam_tau: list[nn.Parameter] = []
    adam_readout: list[nn.Parameter] = []
    assigned_ids: set[int] = set()

    complex_free_suffixes = (".w_qkv_re", ".w_q_re", ".w_k_re", ".w_v_re", ".w_o_re", ".w_g_re")
    unitary_suffixes = (".h_res_unitary_re", ".h_res_re", ".m_beam_unitary_re")
    real_muon_suffixes = (".mlp.w_mod", ".mlp.w_up", ".mlp.w_down")

    for name, p in param_map.items():
        if id(p) in assigned_ids:
            continue
        if name.startswith("embed.") or name == "readout.w_vocab":
            adam_embed.append(p)
            assigned_ids.add(id(p))
        elif name == "readout.w_proj" and p.ndim == 2:
            muon_real_matrices.append(p)
            assigned_ids.add(id(p))
        elif name.startswith("readout."):
            adam_readout.append(p)
            assigned_ids.add(id(p))
        elif name.endswith((".tau_raw", ".attn_beta_raw")):
            adam_tau.append(p)
            assigned_ids.add(id(p))
        elif name.endswith(complex_free_suffixes) and p.ndim == 2:
            p_im = param_map.get(name[:-3] + "_im")
            if p_im is None or p_im.shape != p.shape:
                raise ValueError(f"Missing or mismatched _im partner for {name}")
            muon_complex_pairs.extend([p, p_im])
            assigned_ids.add(id(p))
            assigned_ids.add(id(p_im))
        elif name.endswith(unitary_suffixes) and p.ndim in (2, 3):
            p_im = param_map.get(name[:-3] + "_im")
            if p_im is None or p_im.shape != p.shape:
                raise ValueError(f"Missing or mismatched _im partner for {name}")
            if min(p.size(-2), p.size(-1)) >= 2:
                muon_complex_unitary.extend([p, p_im])
            else:
                adam_body.extend([p, p_im])
            assigned_ids.add(id(p))
            assigned_ids.add(id(p_im))
        elif name.endswith("_im") and (
            (name[:-3] + "_re").endswith(complex_free_suffixes) or (name[:-3] + "_re").endswith(unitary_suffixes)
        ):
            continue
        elif name.endswith(real_muon_suffixes) and p.ndim == 2:
            muon_real_matrices.append(p)
            assigned_ids.add(id(p))
        else:
            adam_body.append(p)
            assigned_ids.add(id(p))

    if len(assigned_ids) != len(param_map) or (len(muon_complex_pairs) % 2 != 0) or (len(muon_complex_unitary) % 2 != 0):
        raise ValueError(f"Incomplete Option 2.6 parameter partition: {len(assigned_ids)} / {len(param_map)}")
    return {
        "muon_complex_pairs": muon_complex_pairs,
        "muon_complex_unitary": muon_complex_unitary,
        "muon_real_matrices": muon_real_matrices,
        "adam_embed": adam_embed,
        "adam_body": adam_body,
        "adam_tau": adam_tau,
        "adam_readout": adam_readout,
    }


def _retract_complex_unitary_fp32(
    wr: Tensor, wi: Tensor, n_steps: int = OPTION26_UNITARY_NS_POLISH_STEPS
) -> tuple[Tensor, Tensor]:
    """Polish `(N, m, n)` (`m >= n`) complex matrix in `fp32` via Newton-Schulz (`1.5 I - 0.5 X^H X`)."""
    xr, xi = wr.float(), wi.float()
    n_dim = int(xr.size(-1))
    eye = torch.eye(n_dim, device=wr.device, dtype=torch.float32).unsqueeze(0)
    frob = torch.sqrt((xr * xr + xi * xi).sum(dim=(-2, -1), keepdim=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    pre_s = torch.where(frob > max_frob, max_frob / frob, frob.new_ones(()))
    xr, xi = xr * pre_s, xi * pre_s
    for _ in range(max(1, int(n_steps))):
        xrt, xit = xr.transpose(-2, -1), xi.transpose(-2, -1)
        gr = torch.bmm(xrt, xr) + torch.bmm(xit, xi)
        gi = torch.bmm(xrt, xi) - torch.bmm(xit, xr)
        cr = 1.5 * eye - 0.5 * gr
        ci = -0.5 * gi
        xr_n = torch.bmm(xr, cr) - torch.bmm(xi, ci)
        xi_n = torch.bmm(xr, ci) + torch.bmm(xi, cr)
        xr, xi = xr_n, xi_n
    return xr.to(dtype=wr.dtype), xi.to(dtype=wi.dtype)


class Option26RiemannianOptimizer:
    """High-MFU single-sync batched Polar Express + `NS-2` + Foreach AdamW for Option 2.6."""

    def __init__(self, model: Option26HighwayGPT, cfg: Option26OptimizerConfig | None = None) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else Option26OptimizerConfig()
        self.parts = partition_option26_parameters(model)
        self.param_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
        self.step_count: int = 0
        self.skipped_steps: int = 0

        self.muon_buf: dict[int, Tensor] = {}
        self.adam_m: dict[int, Tensor] = {}
        self.adam_v: dict[int, Tensor] = {}
        for key in ("muon_complex_pairs", "muon_complex_unitary", "muon_real_matrices"):
            for p in self.parts[key]:
                self.muon_buf[id(p)] = torch.zeros_like(p.data)
        for key in ("adam_embed", "adam_body", "adam_tau", "adam_readout"):
            for p in self.parts[key]:
                self.adam_m[id(p)] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                self.adam_v[id(p)] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
        self._all_params = [p for p in model.parameters() if p.requires_grad]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, lr_mult: float = 1.0) -> dict[str, float | bool]:
        """Execute one clipped, single-sync `isfinite`-guarded Riemannian Muon + Foreach AdamW step."""
        grads = [p.grad for p in self._all_params if p.grad is not None]
        if not grads:
            return {"grad_norm": 0.0, "skipped": False}

        per_norms = torch._foreach_norm(grads)
        g_norm = float(torch.linalg.vector_norm(torch.stack([n.float() for n in per_norms])).item())
        if not math.isfinite(g_norm):
            self.skipped_steps += 1
            return {"grad_norm": g_norm, "skipped": True}

        clip_lim = float(self.cfg.grad_clip_norm)
        if clip_lim > 0.0 and g_norm > clip_lim:
            torch._foreach_mul_(grads, clip_lim / max(g_norm, 1.0e-12))

        self.step_count += 1
        step_f = float(self.step_count)
        frac = min(1.0, step_f / float(W110_OPT_MUON_MOMENTUM_WARMUP))
        mom = (1.0 - frac) * W110_OPT_MUON_MOMENTUM_INIT + frac * W110_OPT_MUON_MOMENTUM
        lr_muon = float(self.cfg.muon_lr) * float(lr_mult)

        self._step_complex_unitary(lr_muon, mom)
        self._step_complex_free(lr_muon, mom)
        self._step_real_muon(lr_muon, mom)
        self._step_adamw_foreach(step_f, float(lr_mult))
        return {"grad_norm": g_norm, "skipped": False}

    def _step_complex_unitary(self, lr_muon: float, mom: float) -> None:
        pairs = self.parts["muon_complex_unitary"]
        if not pairs:
            return
        groups: dict[tuple[int, int, int, bool], list[tuple[nn.Parameter, nn.Parameter]]] = {}
        for i in range(0, len(pairs), 2):
            pr, pi = pairs[i], pairs[i + 1]
            if pr.grad is None or pi.grad is None:
                continue
            m, n = int(pr.size(-2)), int(pr.size(-1))
            n_sl = int(pr.size(0)) if pr.ndim == 3 else 1
            groups.setdefault((max(m, n), min(m, n), n_sl, m < n), []).append((pr, pi))
        for (_, _, n_sl, flipped), items in groups.items():
            wr_l, wi_l, gr_l, gi_l, br_l, bi_l = [], [], [], [], [], []
            for pr, pi in items:
                wr = pr.data if pr.ndim == 3 else pr.data.unsqueeze(0)
                wi = pi.data if pi.ndim == 3 else pi.data.unsqueeze(0)
                gr = pr.grad if pr.grad.ndim == 3 else pr.grad.unsqueeze(0)
                gi = pi.grad if pi.grad.ndim == 3 else pi.grad.unsqueeze(0)
                br = self.muon_buf[id(pr)] if pr.ndim == 3 else self.muon_buf[id(pr)].unsqueeze(0)
                bi = self.muon_buf[id(pi)] if pi.ndim == 3 else self.muon_buf[id(pi)].unsqueeze(0)
                wr_l.append(wr)
                wi_l.append(wi)
                gr_l.append(gr)
                gi_l.append(gi)
                br_l.append(br)
                bi_l.append(bi)
            wr_s, wi_s = torch.cat(wr_l, 0), torch.cat(wi_l, 0)
            gr_s, gi_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            br_s, bi_s = torch.cat(br_l, 0), torch.cat(bi_l, 0)
            if flipped:
                wr_s, wi_s = wr_s.transpose(-2, -1).contiguous(), (-wi_s.transpose(-2, -1)).contiguous()
                gr_s, gi_s = gr_s.transpose(-2, -1).contiguous(), (-gi_s.transpose(-2, -1)).contiguous()
                br_s, bi_s = br_s.transpose(-2, -1).contiguous(), (-bi_s.transpose(-2, -1)).contiguous()
            hp_t = torch.tensor((lr_muon, mom), device=wr_s.device, dtype=torch.float32)
            fn = _unitary_step_kernel_compiled if wr_s.is_cuda else _unitary_step_kernel_eager
            wn_r, wn_i, bt_r, bt_i = fn(wr_s, wi_s, gr_s, gi_s, br_s, bi_s, hp_t)
            if wr_s.dtype == torch.float32:
                wn_r, wn_i = _retract_complex_unitary_fp32(wn_r, wn_i)
            if flipped:
                wn_r, wn_i = wn_r.transpose(-2, -1), -wn_i.transpose(-2, -1)
                bt_r, bt_i = bt_r.transpose(-2, -1), -bt_i.transpose(-2, -1)
            for idx_k, (pr, pi) in enumerate(items):
                off = idx_k * n_sl
                pr.data.copy_(wn_r[off : off + n_sl] if pr.ndim == 3 else wn_r[off])
                pi.data.copy_(wn_i[off : off + n_sl] if pi.ndim == 3 else wn_i[off])
                self.muon_buf[id(pr)].copy_(bt_r[off : off + n_sl] if pr.ndim == 3 else bt_r[off])
                self.muon_buf[id(pi)].copy_(bt_i[off : off + n_sl] if pi.ndim == 3 else bt_i[off])

    def _step_complex_free(self, lr_muon: float, mom: float) -> None:
        pairs = self.parts["muon_complex_pairs"]
        if not pairs:
            return
        one_m, wd = 1.0 - mom, float(self.cfg.muon_wd)
        groups: dict[tuple[int, int], list[tuple[nn.Parameter, nn.Parameter]]] = {}
        for i in range(0, len(pairs), 2):
            pr, pi = pairs[i], pairs[i + 1]
            if pr.grad is not None and pi.grad is not None:
                groups.setdefault((int(pr.size(-2)), int(pr.size(-1))), []).append((pr, pi))
        for (m_o, n_o), items in groups.items():
            flip = m_o < n_o
            gr_l, gi_l = [], []
            for pr, pi in items:
                br = (mom * self.muon_buf[id(pr)].float() + one_m * pr.grad.float()).to(pr.dtype)
                bi = (mom * self.muon_buf[id(pi)].float() + one_m * pi.grad.float()).to(pi.dtype)
                self.muon_buf[id(pr)].copy_(br)
                self.muon_buf[id(pi)].copy_(bi)
                gnr = (one_m * pr.grad.float() + mom * br.float()).to(pr.dtype).unsqueeze(0)
                gni = (one_m * pi.grad.float() + mom * bi.float()).to(pi.dtype).unsqueeze(0)
                if flip:
                    gnr, gni = gnr.transpose(-2, -1).contiguous(), (-gni.transpose(-2, -1)).contiguous()
                gr_l.append(gnr)
                gi_l.append(gni)
            g_re_s, g_im_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            pe_fn = _polar_express_complex_compiled if g_re_s.is_cuda else _polar_express_complex_eager
            ur_b, ui_b = pe_fn(g_re_s, g_im_s)
            lr_step = lr_muon * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
            for idx_k, (pr, pi) in enumerate(items):
                ur_i, ui_i = ur_b[idx_k], ui_b[idx_k]
                if flip:
                    ur_i, ui_i = ur_i.transpose(-2, -1), -ui_i.transpose(-2, -1)
                pr.data.copy_(_apply_wd_step(pr.data, ur_i, lr_step, wd, "cautious"))
                pi.data.copy_(_apply_wd_step(pi.data, ui_i, lr_step, wd, "cautious"))

    def _step_real_muon(self, lr_muon: float, mom: float) -> None:
        mats = self.parts["muon_real_matrices"]
        if not mats:
            return
        one_m, wd = 1.0 - mom, float(self.cfg.muon_wd)
        groups: dict[tuple[int, int], list[nn.Parameter]] = {}
        for p in mats:
            if p.grad is not None:
                groups.setdefault((int(p.size(-2)), int(p.size(-1))), []).append(p)
        for (m_o, n_o), items in groups.items():
            flip = m_o < n_o
            g_l = []
            for p in items:
                b = (mom * self.muon_buf[id(p)].float() + one_m * p.grad.float()).to(p.dtype)
                self.muon_buf[id(p)].copy_(b)
                gn = (one_m * p.grad.float() + mom * b.float()).to(p.dtype).unsqueeze(0)
                if flip:
                    gn = gn.transpose(-2, -1).contiguous()
                g_l.append(gn)
            g_s = torch.cat(g_l, 0)
            pe_fn = _polar_express_real_compiled if g_s.is_cuda else _polar_express_real_eager
            u_b = pe_fn(g_s)
            lr_step = lr_muon * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
            for idx_k, p in enumerate(items):
                u_i = u_b[idx_k].transpose(-2, -1) if flip else u_b[idx_k]
                p.data.copy_(_apply_wd_step(p.data, u_i, lr_step, wd, "cautious"))

    def _step_adamw_foreach(self, step_f: float, lr_mult: float) -> None:
        b1, b2 = self.cfg.adam_betas
        eps = W110_OPT_ADAM_EPS
        bc1, bc2 = max(1.0 - (b1 ** step_f), 1.0e-12), max(1.0 - (b2 ** step_f), 1.0e-12)
        inv_s_bc2 = 1.0 / math.sqrt(bc2)
        lr_map = {
            "adam_embed": float(self.cfg.adam_embed_lr) * lr_mult,
            "adam_body": float(self.cfg.adam_body_lr) * lr_mult,
            "adam_tau": float(self.cfg.adam_tau_lr) * lr_mult,
            "adam_readout": float(self.cfg.adam_readout_lr) * lr_mult,
        }
        for bkt, lr_f in lr_map.items():
            if lr_f <= 0.0:
                continue
            ps, gs, ms, vs = [], [], [], []
            for p in self.parts[bkt]:
                if p.grad is not None:
                    ps.append(p.data)
                    gs.append(p.grad.float())
                    ms.append(self.adam_m[id(p)])
                    vs.append(self.adam_v[id(p)])
            if not ps:
                continue
            torch._foreach_mul_(ms, b1)
            torch._foreach_add_(ms, gs, alpha=1.0 - b1)
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denoms, inv_s_bc2)
            torch._foreach_add_(denoms, eps)
            upds = torch._foreach_div(ms, denoms)
            step_sz = lr_f / bc1
            f32_p = [p for p in ps if p.dtype == torch.float32]
            f32_u = [u for p, u in zip(ps, upds) if p.dtype == torch.float32]
            if f32_p:
                torch._foreach_add_(f32_p, f32_u, alpha=-step_sz)
            for p, u in zip(ps, upds):
                if p.dtype != torch.float32:
                    p.copy_((p.float() - step_sz * u).to(p.dtype))


def build_option26_optimizer(
    model: Option26HighwayGPT,
    cfg: Option26OptimizerConfig | None = None,
) -> Option26RiemannianOptimizer:
    """Build single-sync compiled `Option26RiemannianOptimizer` with 100% parameter coverage."""
    return Option26RiemannianOptimizer(model, cfg=cfg)


def build_option26_stiefel_adamw(
    model: Option26HighwayGPT,
    cfg: Option26OptimizerConfig | None = None,
) -> tuple[StiefelMuon, torch.optim.AdamW]:
    """Build standard `(StiefelMuon, AdamW)` pair using `partition_option26_parameters`."""
    opt_cfg = cfg if cfg is not None else Option26OptimizerConfig()
    parts = partition_option26_parameters(model)
    muon_groups: list[dict[str, Any]] = []
    if parts["muon_complex_pairs"]:
        muon_groups.append({
            "params": parts["muon_complex_pairs"], "is_complex_pair_group": True,
            "stiefel_penalty": 0.0, "aspect_scale": True,
        })
    if parts["muon_complex_unitary"]:
        muon_groups.append({
            "params": parts["muon_complex_unitary"], "is_complex_pair_group": True,
            "stiefel_penalty": opt_cfg.stiefel_penalty, "retract_every": 1,
        })
    if parts["muon_real_matrices"]:
        muon_groups.append({
            "params": parts["muon_real_matrices"], "is_complex_pair_group": False,
            "stiefel_penalty": 0.0, "aspect_scale": True,
        })
    muon_opt = StiefelMuon(
        muon_groups, lr=opt_cfg.muon_lr, weight_decay=opt_cfg.muon_wd,
        polar_method="polar_express", batched_ns=True, decay_mode="cautious",
    )
    adam_groups: list[dict[str, Any]] = []
    if parts["adam_embed"]:
        adam_groups.append({"params": parts["adam_embed"], "lr": opt_cfg.adam_embed_lr, "weight_decay": 0.0})
    if parts["adam_body"]:
        adam_groups.append({"params": parts["adam_body"], "lr": opt_cfg.adam_body_lr, "weight_decay": 0.0})
    if parts["adam_tau"]:
        adam_groups.append({"params": parts["adam_tau"], "lr": opt_cfg.adam_tau_lr, "weight_decay": 0.0})
    if parts["adam_readout"]:
        adam_groups.append({"params": parts["adam_readout"], "lr": opt_cfg.adam_readout_lr, "weight_decay": 0.0})
    adam_opt = torch.optim.AdamW(adam_groups, betas=opt_cfg.adam_betas, weight_decay=0.0)
    return muon_opt, adam_opt


def compliance_g4_probe(
    readout_type: ReadoutType = "bach_hermitian",
    use_tngram: bool = True,
    frame_k: int = 64,
) -> dict[str, Any]:
    """Differentiable G4 op-purity runtime probe for `scripts/verify_agent_compliance.py`."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Option26HighwayConfig(
        vocab_size=512,
        valid_vocab_size=500,
        bos_token_id=499,
        num_layers=4,
        d_model=128,
        num_heads=2,
        rank=2,
        frame_k=frame_k,
        chunk_size=64,
        max_seq_len=64,
        mode="pure_quantum",
        readout_type=readout_type,
        use_tngram=use_tngram,
        ngram_rank=32,
        ngram_layers=(0, 1, 2),
        use_grad_checkpoint=False,
        readout_slice_tokens=32,
        vocab_chunk_size=256,
        bach_packet_dim=8,
        bach_proj_dim=128,
    )
    model = Option26HighwayGPT(cfg).to(device)
    model.train()
    idx = torch.randint(0, 498, (1, 64), device=device, dtype=torch.long)
    idx[:, 0] = 499
    tgt = torch.randint(0, 498, (1, 64), device=device, dtype=torch.long)
    return {
        "trunk_fn": lambda: model.forward_backbone(idx),
        "loss_fn": lambda: model.forward_loss(idx, tgt)[0],
        "poly_born": True,
    }


__all__ = [
    "OPTION26_DEFAULT_ADAM_BETAS",
    "OPTION26_DEFAULT_ADAM_BODY_LR",
    "OPTION26_DEFAULT_ADAM_EMBED_LR",
    "OPTION26_DEFAULT_ADAM_READOUT_LR",
    "OPTION26_DEFAULT_ADAM_TAU_LR",
    "OPTION26_DEFAULT_BOS_TOKEN_ID",
    "OPTION26_DEFAULT_GRAD_CLIP",
    "OPTION26_DEFAULT_MAX_SEQ_LEN",
    "OPTION26_DEFAULT_MUON_LR",
    "OPTION26_DEFAULT_MUON_WD",
    "OPTION26_DEFAULT_NUM_LAYERS",
    "OPTION26_DEFAULT_STIEFEL_PENALTY",
    "OPTION26_DEFAULT_VALID_VOCAB_SIZE",
    "OPTION26_DEFAULT_VOCAB_SIZE",
    "Option26HighwayConfig",
    "Option26HighwayGPT",
    "Option26OptimizerConfig",
    "Option26RiemannianOptimizer",
    "ReadoutType",
    "build_option26_optimizer",
    "build_option26_stiefel_adamw",
    "compliance_g4_probe",
    "compute_option26_analytical_gf_per_tok",
    "partition_option26_parameters",
    "resolve_option26_layer_schedule",
]
