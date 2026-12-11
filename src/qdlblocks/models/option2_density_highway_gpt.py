"""Option 2 (`8 x d=16`) Density-Matrix Highway GPT Architecture & Optimizers (`EXPERIMENT_PLAN_134.md`).

When to Use This Building Block:
- Use `Option2DensityHighwayGPT`, `Option2DensityHighwayConfig`, `partition_option2_parameters`, and
  `build_option2_optimizers` for the `8 x d=16` (`2,048` packed real floats/token) full-rank
  complex Hermitian density-matrix highway model with a 3:1 Kraus-DeltaNet + Traceless attention
  stack, `chunked_flat_born` or `coarse_born_dag` readout, and `pure_quantum` vs `hybrid` modes.
- Fully compatible with `evaluate_qubit_ensemble_rep64k` / `evaluate_qubit_ensemble_shard0_validation`
  via `evaluate_chunked_nll_and_top1(x_b, y_b)` and `prepare_eval_cache()`.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_134.md` / `SPEC.md §3.4–§3.5`):
- Keeps residual stream states in contiguous `torch.bfloat16`, uses `use_reentrant=False` per-layer
  activation checkpointing and regional post-Step-0 `torch.compile(dynamic=False)` gated on
  `torch._C._len_torch_dispatch_stack() == 0`, and exposes non-mutating diagnostic inspectors for
  Stage 1–3 verification on `RTX 5060 Ti 16 GB`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..layers.option2_density_highway import (
    OPTION2_CHUNK_SIZE,
    OPTION2_DEFAULT_DQK,
    OPTION2_EPS_NORM,
    OPTION2_FRAME_K,
    OPTION2_IGNORE_INDEX,
    OPTION2_KRAUS_JUMPS,
    OPTION2_NUM_PACKETS,
    OPTION2_PACKET_DIM,
    OPTION2_ROPE_BASE,
    OPTION2_VOCAB_CHUNK_SIZE,
    ChannelOpMode,
    Option2BlockSpec,
    Option2DensityBlock,
    Option2Layer0DensityEmbedding,
    TracelessBornAttentionLayer,
    alg_ramp,
    canonicalize_density_fp32,
    unpack_hermitian_isometric,
)
from ..layers.option2_density_readout import (
    OPTION2_DAG_NUM_CODES,
    OPTION2_DAG_REFRESH_EVERY,
    OPTION2_DAG_TOP_M,
    OPTION2_READOUT_SLICE_TOKENS,
    Option2ChunkedFlatBornReadout,
    Option2CoarseBornDAGReadout,
)
from ..layers.option2_hybrid_nonlinearities import NonlinearityMode, resolve_option2_nonlinearity_strategy
from ..optim.muon import StiefelMuon

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md & SPEC.md §3.4–§3.5
# ==============================================================================
OPTION2_DEFAULT_VOCAB_SIZE: int = 50304
OPTION2_DEFAULT_VALID_VOCAB_SIZE: int = 50257
OPTION2_DEFAULT_BOS_TOKEN_ID: int = 50256
OPTION2_DEFAULT_NUM_LAYERS: int = 4
OPTION2_DEFAULT_MAX_SEQ_LEN: int = 2048
OPTION2_STACK_PERIOD: int = 4
OPTION2_ATTN_OFFSET_IN_PERIOD: int = 3
OPTION2_DEFAULT_MUON_LR: float = 0.015
OPTION2_DEFAULT_MUON_WD: float = 0.01
OPTION2_DEFAULT_STIEFEL_PENALTY: float = 0.02
OPTION2_DEFAULT_ADAM_BODY_LR: float = 0.003
OPTION2_DEFAULT_ADAM_READOUT_LR: float = 0.008
OPTION2_DEFAULT_ADAM_BETAS: tuple[float, float] = (0.80, 0.95)
OPTION2_DIAG_EIG_EPS: float = 1.0e-12

ReadoutKind = Literal["chunked_flat_born", "coarse_born_dag"]


@dataclass(frozen=True)
class Option2DensityHighwayConfig:
    """Configuration for `Option2DensityHighwayGPT` (`SPEC.md §3.4`)."""

    vocab_size: int = OPTION2_DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = OPTION2_DEFAULT_VALID_VOCAB_SIZE
    bos_token_id: int = OPTION2_DEFAULT_BOS_TOKEN_ID
    num_layers: int = OPTION2_DEFAULT_NUM_LAYERS
    num_packets: int = OPTION2_NUM_PACKETS
    packet_dim: int = OPTION2_PACKET_DIM
    frame_k: int = OPTION2_FRAME_K
    chunk_size: int = OPTION2_CHUNK_SIZE
    d_qk: int = OPTION2_DEFAULT_DQK
    rope_base: float = OPTION2_ROPE_BASE
    max_seq_len: int = OPTION2_DEFAULT_MAX_SEQ_LEN
    nonlinearity_mode: NonlinearityMode = "pure_quantum"
    channel_op: ChannelOpMode = "lindblad"
    readout_mode: ReadoutKind = "chunked_flat_born"
    kraus_jumps: int = OPTION2_KRAUS_JUMPS
    readout_slice_tokens: int = OPTION2_READOUT_SLICE_TOKENS
    vocab_chunk_size: int = OPTION2_VOCAB_CHUNK_SIZE
    coarse_num_codes: int = OPTION2_DAG_NUM_CODES
    coarse_top_m: int = OPTION2_DAG_TOP_M
    coarse_refresh_every: int = OPTION2_DAG_REFRESH_EVERY
    use_grad_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.num_packets < 1 or self.packet_dim < 2:
            raise ValueError(f"Invalid packet geometry: ({self.num_packets}, {self.packet_dim})")
        if self.d_qk < 1:
            raise ValueError(f"d_qk must be >= 1, got {self.d_qk}")
        if self.nonlinearity_mode not in ("pure_quantum", "hybrid"):
            raise ValueError(f"Unknown nonlinearity_mode={self.nonlinearity_mode!r}")
        if self.channel_op not in ("lindblad", "power"):
            raise ValueError(f"Unknown channel_op={self.channel_op!r}")
        if self.readout_mode not in ("chunked_flat_born", "coarse_born_dag"):
            raise ValueError(f"Unknown readout_mode={self.readout_mode!r}")


@dataclass(frozen=True)
class Option2OptimizerConfig:
    """Optimizer hyperparameters for `build_option2_optimizers` (`<= 8` fields, Rule 2)."""

    muon_lr: float = OPTION2_DEFAULT_MUON_LR
    muon_wd: float = OPTION2_DEFAULT_MUON_WD
    stiefel_penalty: float = OPTION2_DEFAULT_STIEFEL_PENALTY
    adam_body_lr: float = OPTION2_DEFAULT_ADAM_BODY_LR
    adam_readout_lr: float = OPTION2_DEFAULT_ADAM_READOUT_LR
    adam_betas: tuple[float, float] = OPTION2_DEFAULT_ADAM_BETAS


def _compute_hermitian_eigs_real_block(rho_re: Tensor, rho_im: Tensor) -> Tensor:
    """Compute exact eigenvalues of Hermitian `(rho_re + i rho_im)` via `2d x 2d` real symmetric embedding."""
    top = torch.cat((rho_re.float(), -rho_im.float()), dim=-1)
    bot = torch.cat((rho_im.float(), rho_re.float()), dim=-1)
    sym_mat = torch.cat((top, bot), dim=-2)
    sym_mat = 0.5 * (sym_mat + sym_mat.transpose(-2, -1))
    eigs_doubled = torch.linalg.eigvalsh(sym_mat)
    return eigs_doubled[..., ::2]


def _summarize_density_invariants(rho_re: Tensor, rho_im: Tensor) -> dict[str, float]:
    """Compute Hermiticity error, trace error, min eigenvalue, purity, and effective rank."""
    rr = rho_re.float()
    ri = rho_im.float()
    herm_re_err = (rr - rr.transpose(-2, -1)).abs().max()
    herm_im_err = (ri + ri.transpose(-2, -1)).abs().max()
    herm_err = float(torch.maximum(herm_re_err, herm_im_err).item())

    tr = torch.diagonal(rr, dim1=-2, dim2=-1).sum(dim=-1)
    max_trace_err = float((tr - 1.0).abs().max().item())

    eigs = _compute_hermitian_eigs_real_block(rr, ri)
    min_eig = float(eigs.min().item())
    purity = (rr.square() + ri.square()).sum(dim=(-2, -1))
    mean_purity = float(purity.mean().item())
    eff_rank_inv = 1.0 / max(OPTION2_DIAG_EIG_EPS, mean_purity)

    probs = alg_ramp(eigs, 1.0e-9)
    probs = probs / (probs.sum(dim=-1, keepdim=True) + OPTION2_EPS_NORM)
    vn_ent = -(probs * torch.log(probs + OPTION2_DIAG_EIG_EPS)).sum(dim=-1).mean().item()
    eff_rank_vn = math.exp(min(10.0, float(vn_ent)))

    return {
        "herm_err": herm_err,
        "max_trace_err": max_trace_err,
        "min_eig": min_eig,
        "mean_purity": mean_purity,
        "eff_rank_inv_purity": eff_rank_inv,
        "eff_rank_vn": eff_rank_vn,
    }


class Option2DensityHighwayGPT(nn.Module):
    """Option 2 (`8 x d=16`) Density-Matrix Highway LM with 3:1 Kraus-DeltaNet + Traceless Attention."""

    def __init__(self, cfg: Option2DensityHighwayConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.strategy = resolve_option2_nonlinearity_strategy(cfg.nonlinearity_mode)
        self.embed = Option2Layer0DensityEmbedding(
            vocab_size=cfg.vocab_size,
            strategy=self.strategy,
            num_packets=cfg.num_packets,
            packet_dim=cfg.packet_dim,
            frame_k=cfg.frame_k,
        )

        blocks: list[Option2DensityBlock] = []
        for idx in range(cfg.num_layers):
            kind: Literal["kraus", "attn"] = (
                "attn" if (idx % OPTION2_STACK_PERIOD) == OPTION2_ATTN_OFFSET_IN_PERIOD else "kraus"
            )
            b_spec = Option2BlockSpec(
                layer_kind=kind,
                channel_op=cfg.channel_op,
                num_packets=cfg.num_packets,
                packet_dim=cfg.packet_dim,
                chunk_size=cfg.chunk_size,
                d_qk=cfg.d_qk,
                max_seq_len=cfg.max_seq_len,
                rope_base=cfg.rope_base,
            )
            blocks.append(Option2DensityBlock(b_spec, self.strategy, kraus_jumps=cfg.kraus_jumps))
        self.blocks = nn.ModuleList(blocks)

        if cfg.readout_mode == "chunked_flat_born":
            self.readout: nn.Module = Option2ChunkedFlatBornReadout(
                strategy=self.strategy,
                valid_vocab_size=cfg.valid_vocab_size,
                slice_tokens=cfg.readout_slice_tokens,
                vocab_chunk_size=cfg.vocab_chunk_size,
            )
        else:
            self.readout = Option2CoarseBornDAGReadout(
                strategy=self.strategy,
                valid_vocab_size=cfg.valid_vocab_size,
                num_codes=cfg.coarse_num_codes,
                top_m=cfg.coarse_top_m,
                refresh_every=cfg.coarse_refresh_every,
            )

        self._compiled_blocks: list[Any] = []

    def enable_compiled_blocks(self, dynamic: bool = False) -> None:
        """Compile per-layer blocks outside `nn.Module` state while keeping chunked readout eager."""
        self._compiled_blocks = [torch.compile(blk, dynamic=dynamic) for blk in self.blocks]

    def disable_compiled_blocks(self) -> None:
        """Disable compiled block dispatch and revert to eager `self.blocks`."""
        self._compiled_blocks = []

    def forward_backbone(self, idx: Tensor) -> Tensor:
        """Run Layer-0 embedding and 3:1 density highway stack returning `(B, T, 8, 256)` `bf16`."""
        x = self.embed(idx)
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled())
        can_compile = bool(self._compiled_blocks) and (torch._C._len_torch_dispatch_stack() == 0)

        for i, blk in enumerate(self.blocks):
            fn = self._compiled_blocks[i] if can_compile else blk
            if use_ckpt:
                x = checkpoint(fn, x, use_reentrant=False)
            else:
                x = fn(x)
        return x

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Run density highway + chunked/coarse-DAG readout returning `(loss, aux)`."""
        x_out = self.forward_backbone(idx)
        loss, aux = self.readout.forward_loss(x_out, targets, self.embed)
        if self.training and isinstance(self.readout, Option2CoarseBornDAGReadout):
            top_m = aux.get("top_m_codes")
            if isinstance(top_m, Tensor):
                self.readout.accumulate_route_counts_(top_m)
        return loss, aux

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Return `(loss, aux)` when `targets` is provided, else `(x_packed, aux)`."""
        if targets is not None:
            return self.forward_loss(idx, targets)
        x_out = self.forward_backbone(idx)
        return x_out, {"highway_norm": x_out.detach().float().norm(dim=-1).mean()}

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        """Hoist `W_vocab` (`bf16`) once before chunked validation loops."""
        self.readout.prepare_eval_cache(self.embed)

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Clear cached eval tables after optimizer updates."""
        self.readout.invalidate_eval_cache()

    @torch.no_grad()
    def maybe_refresh_coarse_dag(self, step: int) -> bool:
        """Trigger `N=250` coarse-DAG bucket refresh when `readout_mode == 'coarse_born_dag'`."""
        if isinstance(self.readout, Option2CoarseBornDAGReadout):
            return self.readout.maybe_refresh_coarse_dag(step, self.embed)
        return False

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_b: Tensor, y_b: Tensor) -> tuple[float, float, int]:
        """Contract for `evaluate_qubit_ensemble_rep64k` & `evaluate_qubit_ensemble_shard0_validation`."""
        x_out = self.forward_backbone(x_b)
        return self.readout.evaluate_chunked_nll_and_top1(x_out, y_b, self.embed)

    @torch.no_grad()
    def inspect_layer_density_invariants(self, idx: Tensor) -> list[dict[str, Any]]:
        """Inspect `fp32` pre-pack, raw `bf16`, and canonicalized `bf16` invariants across every layer."""
        reports: list[dict[str, Any]] = []
        r0_re, r0_im = self.embed.forward_density_fp32(idx)
        x = self.embed(idx)
        raw0_re, raw0_im = unpack_hermitian_isometric(x.float(), self.cfg.packet_dim)
        can0_re, can0_im = canonicalize_density_fp32(raw0_re, raw0_im)
        reports.append(
            {
                "layer_name": "embed_0",
                "fp32_prepack": _summarize_density_invariants(r0_re, r0_im),
                "bf16_raw": _summarize_density_invariants(raw0_re, raw0_im),
                "bf16_canonicalized": _summarize_density_invariants(can0_re, can0_im),
            }
        )

        for i, blk in enumerate(self.blocks):
            assert isinstance(blk, Option2DensityBlock)
            x, rp_re, rp_im = blk.forward_density_and_pack(x)
            raw_re, raw_im = unpack_hermitian_isometric(x.float(), self.cfg.packet_dim)
            can_re, can_im = canonicalize_density_fp32(raw_re, raw_im)
            reports.append(
                {
                    "layer_name": f"layer_{i}_{blk.layer_kind}",
                    "fp32_prepack": _summarize_density_invariants(rp_re, rp_im),
                    "bf16_raw": _summarize_density_invariants(raw_re, raw_im),
                    "bf16_canonicalized": _summarize_density_invariants(can_re, can_im),
                }
            )
        return reports

    @torch.no_grad()
    def get_layer_purity_and_eff_rank(self, idx: Tensor) -> list[dict[str, Any]]:
        """Return compact per-layer mean purity `Tr(rho^2)` and effective rank summary."""
        invariants = self.inspect_layer_density_invariants(idx)
        return [
            {
                "layer_name": row["layer_name"],
                "mean_purity": row["fp32_prepack"]["mean_purity"],
                "eff_rank_inv_purity": row["fp32_prepack"]["eff_rank_inv_purity"],
                "eff_rank_vn": row["fp32_prepack"]["eff_rank_vn"],
            }
            for row in invariants
        ]

    @torch.no_grad()
    def get_attention_tau_range(self) -> dict[str, float]:
        """Return `(min_tau, max_tau, mean_tau)` across all `TracelessBornAttentionLayer`s."""
        taus: list[Tensor] = []
        for blk in self.blocks:
            assert isinstance(blk, Option2DensityBlock)
            if isinstance(blk.mixer, TracelessBornAttentionLayer):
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
    def get_coarse_dag_stats(
        self,
        idx: Tensor | None = None,
        targets: Tensor | None = None,
    ) -> dict[str, Any]:
        """Return `coarse_born_dag` bucket balance stats and optional `m=4` oracle hit rate."""
        if not isinstance(self.readout, Option2CoarseBornDAGReadout):
            return {"enabled": False}
        sizes = self.readout.bucket_sizes.float()
        stats: dict[str, Any] = {
            "enabled": True,
            "min_bucket_size": int(self.readout.bucket_sizes.min().item()),
            "median_bucket_size": float(sizes.median().item()),
            "max_bucket_size": int(self.readout.bucket_sizes.max().item()),
            "b_bal_min": float(self.readout.b_bal.min().item()),
            "b_bal_max": float(self.readout.b_bal.max().item()),
            "route_counts_min": float(self.readout.route_counts.min().item()),
            "route_counts_max": float(self.readout.route_counts.max().item()),
        }
        if idx is not None and targets is not None:
            x_out = self.forward_backbone(idx)
            x_flat = x_out.reshape(-1, self.cfg.num_packets * self.cfg.packet_dim * self.cfg.packet_dim)
            t_flat = targets.reshape(-1)
            valid = t_flat != OPTION2_IGNORE_INDEX
            if bool(valid.any().item()):
                x_v = x_flat[valid]
                y_v = t_flat[valid]
                p_code = self.readout.compute_code_probs(x_v)
                top_m = torch.topk(p_code + self.readout.b_bal.unsqueeze(0), k=self.readout.top_m, dim=-1).indices
                true_c = self.readout.vocab_to_code.index_select(0, y_v).unsqueeze(-1)
                stats["top_m_hit_rate"] = float((top_m == true_c).any(dim=-1).float().mean().item())
        return stats


def partition_option2_parameters(model: Option2DensityHighwayGPT) -> dict[str, list[nn.Parameter]]:
    """Partition 100% of `Option2DensityHighwayGPT` parameters into `StiefelMuon` and `AdamW` groups."""
    param_map = {name: p for name, p in model.named_parameters() if p.requires_grad}
    muon_complex_pairs: list[nn.Parameter] = []
    adam_body: list[nn.Parameter] = []
    adam_readout: list[nn.Parameter] = []
    assigned_ids: set[int] = set()

    complex_muon_prefixes = (
        ".w_k_ket_re",
        ".w_v_ket_re",
        ".w_q_re",
        ".w_k_re",
        ".channel.u_re",
        ".channel_impl.b_re",
        "readout.u1_re",
        "readout.u2_re",
    )

    for name, p in param_map.items():
        if id(p) in assigned_ids:
            continue
        if name.endswith(complex_muon_prefixes) and p.ndim in (2, 3):
            im_name = name[:-3] + "_im"
            p_im = param_map.get(im_name)
            if p_im is None or p_im.shape != p.shape:
                raise ValueError(f"Missing or mismatched _im partner for {name}")
            muon_complex_pairs.extend([p, p_im])
            assigned_ids.add(id(p))
            assigned_ids.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in param_map and (name[:-3] + "_re").endswith(
            complex_muon_prefixes
        ):
            continue
        elif name.startswith("readout.") and not name.startswith(("readout.u1_", "readout.u2_")):
            adam_readout.append(p)
            assigned_ids.add(id(p))
        else:
            adam_body.append(p)
            assigned_ids.add(id(p))

    if len(assigned_ids) != len(param_map) or (len(muon_complex_pairs) % 2 != 0):
        raise ValueError(
            f"Incomplete Option 2 parameter partition: assigned {len(assigned_ids)} / {len(param_map)}"
        )
    return {
        "muon_complex_pairs": muon_complex_pairs,
        "adam_body": adam_body,
        "adam_readout": adam_readout,
    }


def build_option2_optimizers(
    model: Option2DensityHighwayGPT,
    cfg: Option2OptimizerConfig | None = None,
) -> tuple[StiefelMuon, torch.optim.AdamW]:
    """Construct `(StiefelMuon, AdamW)` pair with 100% parameter coverage (`SPEC.md §3.5`)."""
    opt_cfg = cfg if cfg is not None else Option2OptimizerConfig()
    parts = partition_option2_parameters(model)
    muon_opt = StiefelMuon(
        [{"params": parts["muon_complex_pairs"], "is_complex_pair_group": True}],
        lr=opt_cfg.muon_lr,
        weight_decay=opt_cfg.muon_wd,
        polar_method="polar_express",
        batched_ns=True,
        stiefel_penalty=opt_cfg.stiefel_penalty,
        retract_every=1,
    )
    adam_groups: list[dict[str, Any]] = []
    if parts["adam_body"]:
        adam_groups.append({"params": parts["adam_body"], "lr": opt_cfg.adam_body_lr, "weight_decay": 0.0})
    if parts["adam_readout"]:
        adam_groups.append({"params": parts["adam_readout"], "lr": opt_cfg.adam_readout_lr, "weight_decay": 0.0})
    adam_opt = torch.optim.AdamW(adam_groups, betas=opt_cfg.adam_betas, weight_decay=0.0)
    return muon_opt, adam_opt


__all__ = [
    "OPTION2_DEFAULT_ADAM_BETAS",
    "OPTION2_DEFAULT_ADAM_BODY_LR",
    "OPTION2_DEFAULT_ADAM_READOUT_LR",
    "OPTION2_DEFAULT_BOS_TOKEN_ID",
    "OPTION2_DEFAULT_MAX_SEQ_LEN",
    "OPTION2_DEFAULT_MUON_LR",
    "OPTION2_DEFAULT_MUON_WD",
    "OPTION2_DEFAULT_NUM_LAYERS",
    "OPTION2_DEFAULT_STIEFEL_PENALTY",
    "OPTION2_DEFAULT_VALID_VOCAB_SIZE",
    "OPTION2_DEFAULT_VOCAB_SIZE",
    "Option2DensityHighwayConfig",
    "Option2DensityHighwayGPT",
    "Option2OptimizerConfig",
    "ReadoutKind",
    "build_option2_optimizers",
    "partition_option2_parameters",
]
