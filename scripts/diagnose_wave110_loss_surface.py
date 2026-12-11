#!/usr/bin/env python3
"""Wave 111 Loss-Surface, Curvature, & Parameter-Saliency Diagnostic CLI (`RTX 5060 Ti` / CUDA / CPU).

When to Use This Building Block:
- Use `load_quantum_checkpoint_for_cuda(ckpt_path, LoaderSpec(...))` as the single unified loader
  for any Wave 105–110 JAX or CUDA `.pt` checkpoint (`wave106_a2_s2`, `wave109_a2_s2`,
  `wave110_additive`, `wave110_su2_cayley`, `wave110_cuda_a2_s2`, `wave105_*`) onto CUDA/CPU.
- Run this CLI on saved checkpoints to measure per-group & per-block first-order saliency,
  gradient-noise SNR, FP32 central finite-difference HVP Hutchinson trace, OBD saliency, global
  `lambda_max(H)`, 1D loss-surface slices (with 0D–3D filter normalization), group noise-perturbation
  sensitivity, `su2_skip_{t,p}` rotation angles/phases, and layer-wise activation delta telemetry.

Why It Was Built & Provenance (`Wave 111` / `EXPERIMENT_PLAN_131.md` / Rules 1–9):
- `W110ChunkedS2HomodyneCE` and `triton_quartic_born_attn` implement first-order custom backward
  (`create_graph=True` is unsupported), and `bfloat16` ULP (~7.8e-3) rounds away `eps ~ 1e-4`
  perturbations. Evaluating in FP32 (`bfloat16_weights=False`) with exact base-parameter restore
  gives drift-free central FD-HVPs (`~7.0 GB` VRAM on `8L×768`) with `0` `complex64` and `0`
  forbidden nonlinearities (`StrictQuantumDispatchMode`-verified via `compliance_g4_probe()`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.layers.wave110_cuda_primitives import (  # noqa: E402
    W110_CUDA_BETA_FLOOR_FRAC,
    W110_CUDA_BETA_MAX,
    W110_CUDA_BETA_SLOPE,
    rational_sigmoid_01_torch,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    W110_CUDA_A2_BUCKET_CAP,
    W110_CUDA_A2_CLUSTER_CAP,
    W110_CUDA_A2_HEAD_VOCAB,
    W110_CUDA_A2_NUM_CLUSTERS,
    W110_CUDA_BOS_TOKEN_ID,
    W110_CUDA_COINC_ROOT_MAX,
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_MLP_EXPANSION,
    W110_CUDA_NUM_VE_BANKS,
    W110_CUDA_READOUT_CHUNK,
    W110_CUDA_ROPE_BASE,
    W110_CUDA_VALID_VOCAB,
    W110_CUDA_VE_PHASES,
    W110_CUDA_VOCAB_PAD,
    W110_CUDA_WINDOW_PATTERN,
    W110_CUDA_WINDOW_SIZE,
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_131.md Constants & Calibration Ledger
# ==============================================================================
FD_HVP_EPS0: float = 1.0e-4
W111_FD_HVP_MAX_ELEM_STEP: float = 1.0e-3
W111_DIAG_HVP_BATCHES: int = 2
W111_DIAG_HUTCHINSON_PROBES: int = 8
W111_DIAG_POWER_ITERS: int = 8
W111_DIAG_GRAD_BATCHES: int = 8
W111_DIAG_SLICE_POINTS: int = 17
W111_DIAG_SLICE_MAX_ALPHA: float = 0.2
W111_DIAG_NOISE_SIGMAS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
W111_DIAG_NORM_FLOOR: float = 1.0e-3
W111_DIAG_EPS_DENOM: float = 1.0e-12
W111_DIAG_SEQ_LEN: int = 2048
W111_DIAG_GRAD_MB: int = 1
W111_DIAG_SLICE_SEQS: int = 8
W111_DIAG_SLICE_MB: int = 4
W111_DIAG_SEED: int = 1310
W111_W109_FINAL_WINDOW_SIZE: int = 512
W111_W109_FINAL_WINDOW_PATTERN: str = "1:1"
W111_DEFAULT_JAX_COINC_FINE_MAX: float = 24.0
W111_DIAG_PARAM_GROUPS: tuple[str, ...] = (
    "read_in_ve",
    "attn_qkv",
    "attn_out_gate",
    "compact_wy",
    "entangler",
    "channel_mlp",
    "skips_highways",
    "readout_root",
    "readout_fine",
    "mtp",
)


@dataclass(frozen=True)
class LoaderSpec:
    """Configuration for unified Wave 105–110 checkpoint loading onto CUDA/CPU (`<= 8` fields)."""

    device: str = "cuda"
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    grad_checkpoint_blocks: bool = False
    final_w109_override: bool | None = None
    window_size_override: int | None = None
    window_pattern_override: str | None = None


@dataclass(frozen=True)
class DiagnosticConfig:
    """Configuration for FP32 central FD-HVP loss-surface, curvature, and saliency diagnostics (`8` fields)."""

    grad_batches: int = W111_DIAG_GRAD_BATCHES
    hvp_batches: int = W111_DIAG_HVP_BATCHES
    hutchinson_probes: int = W111_DIAG_HUTCHINSON_PROBES
    power_iters: int = W111_DIAG_POWER_ITERS
    slice_points: int = W111_DIAG_SLICE_POINTS
    slice_max_alpha: float = W111_DIAG_SLICE_MAX_ALPHA
    noise_sigmas: tuple[float, ...] = W111_DIAG_NOISE_SIGMAS
    seed: int = W111_DIAG_SEED


def _resolve_device(device_req: str) -> torch.device:
    if str(device_req).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_req)


def _unpack_ckpt_cfg(
    blob: dict[str, Any], sd: dict[str, Tensor], ckpt_path: Path, loader_cfg: LoaderSpec
) -> tuple[dict[str, Any], str, float, tuple[int, str, str, float]]:
    raw_cfg = dict(blob["cfg"])
    if "base" in raw_cfg:
        base_cfg = dict(raw_cfg["base"])
        skip_default = "su2_cayley" if "su2_skip_t" in sd else "additive"
        skip_mode = str(raw_cfg.get("skip_mode", base_cfg.get("skip_mode", skip_default)))
        mtp_raw = float(raw_cfg.get("mtp_weight", base_cfg.get("mtp_weight", 0.0)))
    else:
        base_cfg = raw_cfg
        skip_default = "su2_cayley" if "su2_skip_t" in sd else "additive"
        skip_mode = str(base_cfg.get("skip_mode", skip_default))
        mtp_raw = float(base_cfg.get("mtp_weight", 0.0))

    arch = str(blob.get("arch") or "")
    attn_cfg = dict(base_cfg.get("attn_cfg", {}))
    window_size = int(base_cfg.get("window_size", attn_cfg.get("window_size", W110_CUDA_WINDOW_SIZE)))
    window_pattern = str(base_cfg.get("window_pattern", W110_CUDA_WINDOW_PATTERN))
    has_attn_gamma = any(k.endswith(".attn_gamma_raw") for k in sd)
    default_attn = (
        "p2"
        if (arch == "wave106_a2_s2" or arch.startswith("wave105") or (not has_attn_gamma))
        else "p2_p4"
    )
    attn_mode = str(base_cfg.get("attn_mode", attn_cfg.get("attn_mode", default_attn)))
    rope_base = float(base_cfg.get("rope_base", W110_CUDA_ROPE_BASE))

    is_final = (
        ("final" in ckpt_path.name.lower())
        if loader_cfg.final_w109_override is None
        else bool(loader_cfg.final_w109_override)
    )
    if arch == "wave109_a2_s2" and is_final:
        window_size = W111_W109_FINAL_WINDOW_SIZE
        window_pattern = W111_W109_FINAL_WINDOW_PATTERN
    if loader_cfg.window_size_override is not None:
        window_size = int(loader_cfg.window_size_override)
    if loader_cfg.window_pattern_override is not None:
        window_pattern = str(loader_cfg.window_pattern_override)
    return base_cfg, skip_mode, mtp_raw, (window_size, window_pattern, attn_mode, rope_base)


def _build_cuda_readout_cfg(base_cfg: dict[str, Any], d_c: int) -> Wave110CudaReadoutConfig:
    ro_cfg = dict(base_cfg.get("readout_cfg", {}))
    return Wave110CudaReadoutConfig(
        readout_mode=str(ro_cfg.get("readout_mode", "a2_s2")),
        d_model_ri=int(ro_cfg.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_cfg.get("vocab_size", W110_CUDA_VALID_VOCAB)),
        vocab_pad=int(ro_cfg.get("vocab_pad", W110_CUDA_VOCAB_PAD)),
        chunk_tokens=min(int(ro_cfg.get("chunk_tokens", W110_CUDA_READOUT_CHUNK)), W110_CUDA_READOUT_CHUNK),
        head_vocab=int(ro_cfg.get("head_vocab", W110_CUDA_A2_HEAD_VOCAB)),
        num_clusters=int(ro_cfg.get("num_clusters", W110_CUDA_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_cfg.get("cluster_cap", W110_CUDA_A2_CLUSTER_CAP)),
        tail_dim=int(ro_cfg.get("tail_dim", d_c)),
        bucket_tok_cap=int(ro_cfg.get("bucket_tok_cap", W110_CUDA_A2_BUCKET_CAP)),
        coinc_max=float(ro_cfg.get("coinc_max", W110_CUDA_COINC_ROOT_MAX)),
        coinc_fine_max=float(ro_cfg.get("coinc_fine_max", W111_DEFAULT_JAX_COINC_FINE_MAX)),
        beta_max=float(ro_cfg.get("beta_max", W110_CUDA_BETA_MAX)),
        beta_floor_ratio=float(ro_cfg.get("beta_floor_ratio", W110_CUDA_BETA_FLOOR_FRAC)),
        beta_slope=float(ro_cfg.get("beta_slope", W110_CUDA_BETA_SLOPE)),
        enable_int8_ste=False,
    )


def load_quantum_checkpoint_for_cuda(
    ckpt_path: str | Path,
    loader_cfg: LoaderSpec = LoaderSpec(),
) -> tuple[Wave110CudaQuantumGPT, dict[str, Any]]:
    """Load any Wave 105–110 JAX or CUDA `.pt` checkpoint into `Wave110CudaQuantumGPT` (`strict=True`)."""
    p = Path(ckpt_path)
    blob = torch.load(str(p), map_location="cpu", weights_only=False)
    arch = str(blob.get("arch") or "")
    raw_sd = blob.get("state_dict") if blob.get("state_dict") is not None else blob.get("model")
    if raw_sd is None:
        raise KeyError(f"Checkpoint {p} contains neither 'state_dict' nor 'model'.")
    sd: dict[str, Tensor] = dict(raw_sd)

    base_cfg, skip_mode, mtp_raw, (win_sz, win_pat, attn_mode, rope_base) = _unpack_ckpt_cfg(
        blob, sd, p, loader_cfg
    )
    d_c = int(base_cfg["d_c"])
    n_heads = int(base_cfg["n_heads"])
    num_layers = int(base_cfg["num_layers"])
    has_mtp = "mtp_unitary.weight_re" in sd
    mtp_weight = float(mtp_raw) if has_mtp else 0.0
    readout_cfg = _build_cuda_readout_cfg(base_cfg, d_c)

    dev = _resolve_device(loader_cfg.device)
    use_triton = bool(loader_cfg.use_triton_attn) and (dev.type == "cuda")
    model_cfg = Wave110CudaModelConfig(
        d_c=d_c,
        n_heads=n_heads,
        num_layers=num_layers,
        mlp_expansion=float(base_cfg.get("mlp_expansion", W110_CUDA_MLP_EXPANSION)),
        max_seq_len=int(base_cfg.get("max_seq_len", W111_DIAG_SEQ_LEN)),
        bipartite_mat_dim=int(base_cfg.get("bipartite_mat_dim", 0)),
        ve_num_phases=int(base_cfg.get("ve_num_phases", W110_CUDA_VE_PHASES)),
        num_ve_banks=int(base_cfg.get("num_ve_banks", W110_CUDA_NUM_VE_BANKS)),
        bos_token_id=int(base_cfg.get("bos_token_id", W110_CUDA_BOS_TOKEN_ID)),
        bfloat16_weights=bool(loader_cfg.bfloat16_weights),
        resid_scale=float(base_cfg.get("resid_scale", 1.0 / math.sqrt(float(max(1, num_layers))))),
        rope_base=rope_base,
        window_size=win_sz,
        window_pattern=win_pat,
        attn_mode=attn_mode,
        gamma_raw_init=float(base_cfg.get("gamma_raw_init", W110_CUDA_GAMMA_RAW_INIT)),
        skip_mode=skip_mode,
        mtp_weight=mtp_weight,
        use_triton_attn=use_triton,
        grad_checkpoint_blocks=bool(loader_cfg.grad_checkpoint_blocks),
        readout_cfg=readout_cfg,
    )
    model = Wave110CudaQuantumGPT(model_cfg).to(dev)
    model.load_flat_jax_state_dict_(sd, strict=True)
    meta: dict[str, Any] = {
        "ckpt_path": str(p),
        "arch": arch,
        "device": str(dev),
        "d_c": d_c,
        "n_heads": n_heads,
        "num_layers": num_layers,
        "mlp_expansion": model_cfg.mlp_expansion,
        "skip_mode": skip_mode,
        "attn_mode": attn_mode,
        "window_size": win_sz,
        "window_pattern": win_pat,
        "rope_base": rope_base,
        "coinc_fine_max": readout_cfg.coinc_fine_max,
        "has_mtp_weights": has_mtp,
        "mtp_weight_raw": mtp_raw,
        "mtp_weight_loaded": mtp_weight,
        "step": blob.get("step"),
        "tokens_seen": blob.get("tokens_seen"),
        "rep64k_ce": blob.get("rep64k_ce"),
    }
    return model, meta


def compliance_g4_probe() -> dict[str, Any]:
    """Runtime G4 op-purity & zero-`complex64` probe for `scripts/verify_agent_compliance.py`."""
    torch.manual_seed(W111_DIAG_SEED)
    ro_cfg = Wave110CudaReadoutConfig(
        d_model_ri=64,
        vocab_size=64,
        vocab_pad=64,
        chunk_tokens=16,
        head_vocab=32,
        num_clusters=4,
        cluster_cap=16,
        tail_dim=32,
        bucket_tok_cap=16,
        enable_int8_ste=False,
    )
    m_cfg = Wave110CudaModelConfig(
        d_c=32,
        n_heads=2,
        num_layers=2,
        mlp_expansion=2.0,
        max_seq_len=32,
        ve_num_phases=8,
        num_ve_banks=1,
        bos_token_id=63,
        bfloat16_weights=False,
        window_size=8,
        window_pattern="1:1",
        attn_mode="p2_p4",
        skip_mode="su2_cayley",
        mtp_weight=0.1,
        use_triton_attn=False,
        readout_cfg=ro_cfg,
    )
    model = Wave110CudaQuantumGPT(m_cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.05)
            elif "phase_fp32" in name:
                p.uniform_(-math.pi, math.pi)
        v_valid = int(ro_cfg.vocab_size)
        v_head = int(ro_cfg.head_vocab)
        k_cl = int(ro_cfg.num_clusters)
        c_cap = int(ro_cfg.cluster_cap)
        tok_cl = torch.zeros((v_valid,), dtype=torch.int32)
        tok_sl = torch.zeros((v_valid,), dtype=torch.int32)
        for tok in range(v_head, v_valid):
            rel = tok - v_head
            tok_cl[tok] = rel % k_cl
            tok_sl[tok] = (rel // k_cl) % c_cap
        model.readout.aux_tok_cluster.copy_(tok_cl)
        model.readout.aux_tok_slot.copy_(tok_sl)
        model.readout.aux_slot_mask.fill_(1.0)
    idx = torch.randint(0, 64, (2, 16), dtype=torch.long)
    tgt = torch.randint(0, 64, (2, 16), dtype=torch.long)

    def _trunk_fn() -> Tensor:
        h_ri, _ = model.forward_features(idx, eval_mode=False)
        return h_ri

    def _loss_fn() -> Tensor:
        return model.forward_loss(idx, tgt, eval_mode=False)

    return {"trunk_fn": _trunk_fn, "loss_fn": _loss_fn, "poly_born": True}


def classify_wave110_parameter(name: str) -> str:
    """Map every `Wave110CudaQuantumGPT` parameter name deterministically to the 9+1 taxonomy."""
    if name.startswith(("read_in.fat_readin.", "ve_banks.")):
        return "read_in_ve"
    if name.startswith("psi0_highway.") or name in ("skip_weights", "su2_skip_t", "su2_skip_p"):
        return "skips_highways"
    if name.endswith(".block_lambdas"):
        return "skips_highways"
    if name.startswith("blocks."):
        if ".qkv_proj." in name:
            return "attn_qkv"
        if any(
            tok in name
            for tok in (".out_proj.", ".attn_gate.", ".vac_raw", ".xsa_raw", ".attn_gamma_raw", ".sa_lambdas", ".ve_gate.")
        ):
            return "attn_out_gate"
        if ".compact_wy." in name:
            return "compact_wy"
        if ".entangler." in name:
            return "entangler"
        if ".mlp." in name:
            return "channel_mlp"
    if name in (
        "readout.w_root",
        "readout.povm_theta_root",
        "readout.b_raw",
        "readout.lo_bias",
        "readout.coinc_raw",
    ) or name.startswith(("readout.vac_proj.", "readout.lo_proj.")):
        return "readout_root"
    if name in (
        "readout.p_tail",
        "readout.w_fine",
        "readout.povm_theta_fine",
        "readout.lo_bias_fine",
        "readout.beta_fine_raw",
        "readout.coinc_fine_raw",
    ):
        return "readout_fine"
    if name.startswith("mtp_unitary."):
        return "mtp"
    raise ValueError(f"Unclassified Wave110CudaQuantumGPT parameter: {name!r}")


def build_parameter_groups(
    model: Wave110CudaQuantumGPT,
) -> tuple[list[tuple[str, nn.Parameter]], dict[str, list[int]], dict[str, list[int]]]:
    """Partition all trainable parameters into 9+1 canonical groups & per-block rollups (100% coverage)."""
    items = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    group_indices: dict[str, list[int]] = {}
    block_indices: dict[str, list[int]] = {}
    covered: set[int] = set()
    for idx, (name, _p) in enumerate(items):
        grp = classify_wave110_parameter(name)
        group_indices.setdefault(grp, []).append(idx)
        covered.add(idx)
        if name.startswith("blocks."):
            blk_id = name.split(".", 2)[1]
            block_indices.setdefault(f"block_{blk_id}", []).append(idx)
    if len(covered) != len(items):
        raise RuntimeError(f"Parameter coverage mismatch: {len(covered)} != {len(items)}")
    return items, group_indices, block_indices


def collect_structural_telemetry(model: Wave110CudaQuantumGPT) -> dict[str, Any]:
    """Extract `su2_skip_{t,p}` rotation angles/phases, `attn_gamma_raw`, and `skip_weights`."""
    skip_raw = model.skip_weights.detach().float().cpu()
    skip_sig = rational_sigmoid_01_torch(skip_raw)
    su2_layers: list[dict[str, Any]] = []
    if model.su2_skip_t is not None and model.su2_skip_p is not None:
        t_mat = model.su2_skip_t.detach().float().cpu().numpy()
        p_mat = model.su2_skip_p.detach().float().cpu().numpy()
        for dec_i in range(t_mat.shape[0]):
            t_row = t_mat[dec_i]
            p_row = p_mat[dec_i]
            theta_abs = 2.0 * np.arctan(np.abs(t_row))
            phi_rad = 2.0 * np.arctan(p_row)
            su2_layers.append(
                {
                    "decoder_idx": int(dec_i),
                    "theta_mean_rad": round(float(np.mean(theta_abs)), 6),
                    "theta_max_rad": round(float(np.max(theta_abs)), 6),
                    "theta_per_head_rad": [round(float(v), 5) for v in theta_abs.tolist()],
                    "phi_mean_rad": round(float(np.mean(phi_rad)), 6),
                    "phi_per_head_rad": [round(float(v), 5) for v in phi_rad.tolist()],
                    "raw_t_per_head": [round(float(v), 5) for v in t_row.tolist()],
                    "raw_p_per_head": [round(float(v), 5) for v in p_row.tolist()],
                }
            )
    gamma_layers: list[dict[str, Any]] = []
    for l_i in range(int(model.cfg.num_layers)):
        blk = model.blocks[str(l_i)]
        if blk.attn_gamma_raw is not None:
            gr = blk.attn_gamma_raw.detach().float().cpu().numpy()
            gamma_layers.append(
                {
                    "layer_idx": int(l_i),
                    "gamma_raw_mean": round(float(np.mean(gr)), 6),
                    "gamma_eff_mean": round(float(np.mean(gr * gr)), 6),
                    "gamma_eff_max": round(float(np.max(gr * gr)), 6),
                    "gamma_raw_per_head": [round(float(v), 5) for v in gr.tolist()],
                }
            )
    return {
        "skip_mode": str(model.cfg.skip_mode),
        "skip_weights_raw": [round(float(v), 6) for v in skip_raw.tolist()],
        "skip_weights_rational_sigmoid": [round(float(v), 6) for v in skip_sig.tolist()],
        "su2_skip_telemetry": su2_layers,
        "attn_gamma_telemetry": gamma_layers,
    }


@torch.no_grad()
def collect_layerwise_activation_telemetry(model: Wave110CudaQuantumGPT, x_probe: Tensor) -> list[dict[str, Any]]:
    """Record per-block input RMS, output RMS, and residual delta norm on one probe batch."""
    was_train = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    handles: list[Any] = []
    for l_i in range(int(model.cfg.num_layers)):
        blk = model.blocks[str(l_i)]

        def _make_hook(layer_idx: int) -> Any:
            def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Tensor) -> None:
                x_in = inputs[0].float()
                x_out = output.float()
                in_rms = float(x_in.square().mean().sqrt().item())
                out_rms = float(x_out.square().mean().sqrt().item())
                delta_rms = float((x_out - x_in).square().mean().sqrt().item())
                rows.append(
                    {
                        "layer_idx": int(layer_idx),
                        "in_rms": round(in_rms, 6),
                        "out_rms": round(out_rms, 6),
                        "delta_rms": round(delta_rms, 6),
                        "rel_delta": round(delta_rms / max(in_rms, W111_DIAG_EPS_DENOM), 6),
                    }
                )

            return _hook

        handles.append(blk.register_forward_hook(_make_hook(l_i)))
    try:
        model.forward_features(x_probe, eval_mode=True)
    finally:
        for h in handles:
            h.remove()
        if was_train:
            model.train()
    return sorted(rows, key=lambda r: r["layer_idx"])


def _snapshot_params_cpu(items: list[tuple[str, nn.Parameter]]) -> list[Tensor]:
    return [p.detach().float().cpu().clone() for _, p in items]


def _restore_params_from_cpu(items: list[tuple[str, nn.Parameter]], base_cpu: list[Tensor]) -> None:
    with torch.no_grad():
        for (_, p), p0 in zip(items, base_cpu):
            p.data.copy_(p0.to(device=p.device, dtype=p.dtype))


def _dot_cpu_lists(a_list: list[Tensor], b_list: list[Tensor], indices: list[int] | None = None) -> float:
    acc = 0.0
    if indices is None:
        for a, b in zip(a_list, b_list):
            acc += float((a.double() * b.double()).sum().item())
        return acc
    for idx in indices:
        acc += float((a_list[idx].double() * b_list[idx].double()).sum().item())
    return acc


def _norm_sq_cpu_list(vec_list: list[Tensor], indices: list[int] | None = None) -> float:
    return _dot_cpu_lists(vec_list, vec_list, indices)


def _zero_grad_list(items: list[tuple[str, nn.Parameter]]) -> None:
    for _, p in items:
        p.grad = None


def _accumulate_grad_into_cpu(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    batches: list[tuple[Tensor, Tensor]],
    scale: float,
    acc_cpu: list[Tensor],
) -> None:
    for xb, yb in batches:
        _zero_grad_list(items)
        loss = model.forward_loss(xb, yb, eval_mode=True)
        (loss * float(scale)).backward()
        for i, (_, p) in enumerate(items):
            if p.grad is not None:
                acc_cpu[i].add_(p.grad.detach().float().cpu())
    _zero_grad_list(items)


def central_fd_hvp_cpu(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    base_cpu: list[Tensor],
    v_cpu: list[Tensor],
    batches: list[tuple[Tensor, Tensor]],
) -> list[Tensor]:
    """Compute central finite-difference Hessian-vector product `(g(+eps*v) - g(-eps*v)) / (2*eps)`."""
    theta_norm = math.sqrt(max(0.0, _norm_sq_cpu_list(base_cpu)))
    v_norm = math.sqrt(max(0.0, _norm_sq_cpu_list(v_cpu)))
    v_inf = max((float(t.abs().max().item()) for t in v_cpu if t.numel() > 0), default=0.0)
    eps_global = FD_HVP_EPS0 * max(1.0, theta_norm) / max(v_norm, W111_DIAG_EPS_DENOM)
    eps_elem = W111_FD_HVP_MAX_ELEM_STEP / max(v_inf, W111_DIAG_EPS_DENOM)
    eps = min(eps_global, eps_elem)
    inv_k = 1.0 / float(max(1, len(batches)))
    hv_cpu = [torch.zeros_like(t) for t in base_cpu]

    try:
        with torch.no_grad():
            for (_, p), p0, vp in zip(items, base_cpu, v_cpu):
                p.data.copy_((p0 + eps * vp).to(device=p.device, dtype=p.dtype))
        _accumulate_grad_into_cpu(model, items, batches, inv_k, hv_cpu)

        with torch.no_grad():
            for (_, p), p0, vp in zip(items, base_cpu, v_cpu):
                p.data.copy_((p0 - eps * vp).to(device=p.device, dtype=p.dtype))
        neg_cpu = [torch.zeros_like(t) for t in base_cpu]
        _accumulate_grad_into_cpu(model, items, batches, inv_k, neg_cpu)
        for i in range(len(hv_cpu)):
            hv_cpu[i].sub_(neg_cpu[i]).div_(2.0 * eps)
    finally:
        _restore_params_from_cpu(items, base_cpu)
        _zero_grad_list(items)
    return hv_cpu


def _summarize_first_order_subset(
    indices: list[int],
    base_cpu: list[Tensor],
    g_bar_cpu: list[Tensor],
    g_sq_norm_sum: list[float],
    n_batches: int,
) -> dict[str, Any]:
    numel = sum(int(base_cpu[i].numel()) for i in indices)
    w_sq = _norm_sq_cpu_list(base_cpu, indices)
    g_sq = _norm_sq_cpu_list(g_bar_cpu, indices)
    dot_gw = _dot_cpu_lists(g_bar_cpu, base_cpu, indices)
    taylor_sum = sum(float((g_bar_cpu[i].double() * base_cpu[i].double()).abs().sum().item()) for i in indices)
    mean_g_sq_norm = sum(g_sq_norm_sum[i] for i in indices) / float(max(1, n_batches))
    noise_var = max(mean_g_sq_norm - g_sq, 0.0)
    w_rms = math.sqrt(w_sq / float(max(1, numel)))
    g_rms = math.sqrt(g_sq / float(max(1, numel)))
    cos_gw = dot_gw / max(math.sqrt(w_sq * g_sq), W111_DIAG_EPS_DENOM)
    emp_fisher = mean_g_sq_norm / float(max(1, numel))
    snr = g_sq / max(noise_var, W111_DIAG_EPS_DENOM)
    return {
        "param_count": int(numel),
        "w_norm": round(math.sqrt(w_sq), 6),
        "w_rms": round(w_rms, 8),
        "g_rms": round(g_rms, 8),
        "mean_taylor_saliency": round(taylor_sum / float(max(1, numel)), 8),
        "radial_cosine": round(cos_gw, 6),
        "empirical_fisher": round(emp_fisher, 10),
        "grad_noise_snr": round(snr, 6),
    }


def compute_first_order_diagnostics(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    base_cpu: list[Tensor],
    batches: list[tuple[Tensor, Tensor]],
    group_map: tuple[dict[str, list[int]], dict[str, list[int]]],
) -> tuple[dict[str, Any], list[Tensor]]:
    """Compute per-group, per-block, and global first-order saliency & gradient-noise SNR."""
    group_indices, block_indices = group_map
    k_grad = max(1, len(batches))
    g_sum_cpu = [torch.zeros_like(t) for t in base_cpu]
    g_sq_norm_sum = [0.0 for _ in items]
    losses: list[float] = []

    model.eval()
    for xb, yb in batches:
        _zero_grad_list(items)
        loss = model.forward_loss(xb, yb, eval_mode=True)
        losses.append(float(loss.item()))
        loss.backward()
        for i, (_, p) in enumerate(items):
            if p.grad is not None:
                gf = p.grad.detach().float().cpu()
                g_sum_cpu[i].add_(gf)
                g_sq_norm_sum[i] += float(gf.double().square().sum().item())
    _zero_grad_list(items)

    g_bar_cpu = [t / float(k_grad) for t in g_sum_cpu]
    all_idx = list(range(len(items)))
    groups_out = {
        g: _summarize_first_order_subset(idxs, base_cpu, g_bar_cpu, g_sq_norm_sum, k_grad)
        for g, idxs in group_indices.items()
    }
    blocks_out = {
        b: _summarize_first_order_subset(idxs, base_cpu, g_bar_cpu, g_sq_norm_sum, k_grad)
        for b, idxs in sorted(block_indices.items(), key=lambda kv: int(kv[0].split("_")[1]))
    }
    return {
        "mean_probe_ce": round(float(np.mean(losses)), 6),
        "global": _summarize_first_order_subset(all_idx, base_cpu, g_bar_cpu, g_sq_norm_sum, k_grad),
        "groups": groups_out,
        "blocks": blocks_out,
    }, g_bar_cpu


def _summarize_second_order_subset(
    indices: list[int], base_cpu: list[Tensor], trace_sums: list[float], n_probes: int
) -> dict[str, Any]:
    numel = sum(int(base_cpu[i].numel()) for i in indices)
    w_sq = _norm_sq_cpu_list(base_cpu, indices)
    tr_g = sum(trace_sums[i] for i in indices) / float(max(1, n_probes))
    mean_curv = tr_g / float(max(1, numel))
    obd = 0.5 * mean_curv * w_sq
    return {
        "hutchinson_trace": round(tr_g, 4),
        "mean_curvature": round(mean_curv, 8),
        "obd_saliency": round(obd, 6),
    }


def compute_second_order_diagnostics(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    base_cpu: list[Tensor],
    hvp_pack: tuple[list[tuple[Tensor, Tensor]], list[Tensor], DiagnosticConfig],
    group_map: tuple[dict[str, list[int]], dict[str, list[int]]],
) -> tuple[dict[str, Any], list[Tensor]]:
    """Compute Hutchinson trace, OBD saliency, and power-iteration `lambda_max(H)` via central FD-HVPs."""
    batches, g_bar_cpu, diag_cfg = hvp_pack
    group_indices, block_indices = group_map
    gen = torch.Generator(device="cpu").manual_seed(int(diag_cfg.seed))
    trace_sums = [0.0 for _ in items]
    m_probes = max(1, int(diag_cfg.hutchinson_probes))

    for _ in range(m_probes):
        v_rad = [
            (torch.randint(0, 2, t.shape, generator=gen, dtype=torch.int8).float() * 2.0 - 1.0)
            for t in base_cpu
        ]
        hv = central_fd_hvp_cpu(model, items, base_cpu, v_rad, batches)
        for i in range(len(items)):
            trace_sums[i] += float((v_rad[i].double() * hv[i].double()).sum().item())

    v_pow = [torch.randn(t.shape, generator=gen, dtype=torch.float32) for t in base_cpu]
    v_nrm = math.sqrt(max(0.0, _norm_sq_cpu_list(v_pow)))
    v_pow = [t / max(v_nrm, W111_DIAG_EPS_DENOM) for t in v_pow]
    lam_history: list[float] = []
    rayleigh = 0.0

    for _ in range(max(1, int(diag_cfg.power_iters))):
        hv = central_fd_hvp_cpu(model, items, base_cpu, v_pow, batches)
        rayleigh = _dot_cpu_lists(v_pow, hv)
        lam_history.append(round(rayleigh, 4))
        hv_nrm = math.sqrt(max(0.0, _norm_sq_cpu_list(hv)))
        if hv_nrm > W111_DIAG_EPS_DENOM:
            v_pow = [t / hv_nrm for t in hv]

    g_nrm = math.sqrt(max(0.0, _norm_sq_cpu_list(g_bar_cpu)))
    v_nrm_fin = math.sqrt(max(0.0, _norm_sq_cpu_list(v_pow)))
    cos_vmax_g = abs(_dot_cpu_lists(v_pow, g_bar_cpu)) / max(g_nrm * v_nrm_fin, W111_DIAG_EPS_DENOM)

    all_idx = list(range(len(items)))
    return {
        "global": {
            **_summarize_second_order_subset(all_idx, base_cpu, trace_sums, m_probes),
            "lambda_max": round(rayleigh, 4),
            "lambda_max_history": lam_history,
            "cos_vmax_gbar": round(cos_vmax_g, 6),
        },
        "groups": {
            g: _summarize_second_order_subset(idxs, base_cpu, trace_sums, m_probes)
            for g, idxs in group_indices.items()
        },
        "blocks": {
            b: _summarize_second_order_subset(idxs, base_cpu, trace_sums, m_probes)
            for b, idxs in sorted(block_indices.items(), key=lambda kv: int(kv[0].split("_")[1]))
        },
    }, v_pow


def filter_normalize_direction_tensor(w: Tensor, d: Tensor, floor: float = W111_DIAG_NORM_FLOOR) -> Tensor:
    """Filter-normalize Gaussian tensor `d` to match `w` across explicit `0D/1D/2D/3D+` shapes."""
    wf = w.detach().float()
    df = d.detach().float()
    if wf.ndim == 0:
        scale = max(float(wf.abs().item()), float(floor))
        return df * scale
    if wf.ndim == 1:
        tgt = max(float(wf.square().sum().sqrt().item()), float(floor) * math.sqrt(float(wf.numel())))
        dn = max(float(df.square().sum().sqrt().item()), W111_DIAG_EPS_DENOM)
        return df * (tgt / dn)
    feat_scale = float(floor) * math.sqrt(float(max(1, wf.shape[-1])))
    w_row = wf.square().sum(dim=-1, keepdim=True).sqrt()
    tgt_row = torch.maximum(w_row, wf.new_full((), feat_scale))
    d_row = torch.maximum(df.square().sum(dim=-1, keepdim=True).sqrt(), df.new_full((), W111_DIAG_EPS_DENOM))
    return df * (tgt_row / d_row)


def build_filter_normalized_gaussian_dir(base_cpu: list[Tensor], seed: int) -> list[Tensor]:
    """Sample a filter-normalized Gaussian perturbation direction matching every tensor shape."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
    return [
        filter_normalize_direction_tensor(w0, torch.randn(w0.shape, generator=gen, dtype=torch.float32))
        for w0 in base_cpu
    ]


@torch.no_grad()
def evaluate_probe_subset_ce(
    model: Wave110CudaQuantumGPT, slice_batches: list[tuple[Tensor, Tensor]]
) -> float:
    """Evaluate exact mean cross-entropy on the held-out `Rep64K` `16,384`-token probe subset."""
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    for xb, yb in slice_batches:
        ce_b = float(model.forward_loss(xb, yb, eval_mode=True).item())
        n_tok = int(xb.numel())
        tot_nll += ce_b * float(n_tok)
        tot_tok += n_tok
    return tot_nll / float(max(1, tot_tok))


def compute_1d_loss_slices(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    base_cpu: list[Tensor],
    directions: dict[str, list[Tensor]],
    slice_pack: tuple[list[tuple[Tensor, Tensor]], DiagnosticConfig],
) -> dict[str, Any]:
    """Evaluate 17-point 1D loss slices in `[-alpha, +alpha]` along `-g_hat`, `v_max`, and random filter-norm."""
    slice_batches, diag_cfg = slice_pack
    alphas = np.linspace(-float(diag_cfg.slice_max_alpha), float(diag_cfg.slice_max_alpha), int(diag_cfg.slice_points))
    out: dict[str, Any] = {"alphas": [round(float(a), 6) for a in alphas.tolist()], "curves": {}}
    try:
        for dir_name, d_cpu in directions.items():
            losses: list[float] = []
            for a_val in alphas.tolist():
                with torch.no_grad():
                    for (_, p), p0, dp in zip(items, base_cpu, d_cpu):
                        p.data.copy_((p0 + float(a_val) * dp).to(device=p.device, dtype=p.dtype))
                losses.append(round(evaluate_probe_subset_ce(model, slice_batches), 6))
            out["curves"][dir_name] = losses
    finally:
        _restore_params_from_cpu(items, base_cpu)
    return out


def compute_safe_param_scale(w: Tensor, floor: float = W111_DIAG_NORM_FLOOR) -> float:
    """Compute `max(std(w, unbiased=False), rms(w), floor)` safely for `0-D` scalars and zero-init params."""
    wf = w.detach().float()
    std_v = float(wf.std(unbiased=False).item())
    rms_v = float(wf.square().mean().sqrt().item())
    return max(std_v, rms_v, float(floor))


def compute_group_perturbation_sensitivity(
    model: Wave110CudaQuantumGPT,
    items: list[tuple[str, nn.Parameter]],
    base_cpu: list[Tensor],
    group_indices: dict[str, list[int]],
    slice_pack: tuple[list[tuple[Tensor, Tensor]], DiagnosticConfig],
) -> dict[str, Any]:
    """Measure `delta_CE(group, sigma)` across Gaussian noise scales using `unbiased=False`/RMS-safe scaling."""
    slice_batches, diag_cfg = slice_pack
    base_ce = evaluate_probe_subset_ce(model, slice_batches)
    gen = torch.Generator(device="cpu").manual_seed(int(diag_cfg.seed) + 999)
    scales = [compute_safe_param_scale(w0) for w0 in base_cpu]
    out: dict[str, Any] = {"base_ce": round(base_ce, 6), "sigmas": list(diag_cfg.noise_sigmas), "groups": {}}

    try:
        for grp, idxs in group_indices.items():
            noise_grp = {i: torch.randn(base_cpu[i].shape, generator=gen, dtype=torch.float32) for i in idxs}
            grp_res: dict[str, float] = {}
            for sig in diag_cfg.noise_sigmas:
                with torch.no_grad():
                    for i in idxs:
                        _, p = items[i]
                        p.data.copy_((base_cpu[i] + (float(sig) * scales[i]) * noise_grp[i]).to(device=p.device, dtype=p.dtype))
                ce_p = evaluate_probe_subset_ce(model, slice_batches)
                grp_res[f"{sig:.3f}"] = round(ce_p - base_ce, 6)
            with torch.no_grad():
                for i in idxs:
                    _, p = items[i]
                    p.data.copy_(base_cpu[i].to(device=p.device, dtype=p.dtype))
            out["groups"][grp] = grp_res
    finally:
        _restore_params_from_cpu(items, base_cpu)
    return out


def _prepare_probe_batches(
    x_pack: Tensor, y_pack: Tensor, device: torch.device, diag_cfg: DiagnosticConfig
) -> tuple[list[tuple[Tensor, Tensor]], list[tuple[Tensor, Tensor]], list[tuple[Tensor, Tensor]]]:
    n_seq = int(x_pack.size(0))
    grad_batches = [
        (x_pack[i : i + 1].to(device=device, dtype=torch.long), y_pack[i : i + 1].to(device=device, dtype=torch.long))
        for i in range(min(int(diag_cfg.grad_batches), n_seq))
    ]
    hvp_batches = grad_batches[: min(int(diag_cfg.hvp_batches), len(grad_batches))]
    n_slice = min(W111_DIAG_SLICE_SEQS, n_seq)
    slice_batches = [
        (
            x_pack[i : min(n_slice, i + W111_DIAG_SLICE_MB)].to(device=device, dtype=torch.long),
            y_pack[i : min(n_slice, i + W111_DIAG_SLICE_MB)].to(device=device, dtype=torch.long),
        )
        for i in range(0, n_slice, W111_DIAG_SLICE_MB)
    ]
    return grad_batches, hvp_batches, slice_batches


def diagnose_single_checkpoint(
    ckpt_path: Path,
    loader_cfg: LoaderSpec,
    diag_cfg: DiagnosticConfig,
    rep64k_pack: tuple[Tensor, Tensor],
) -> dict[str, Any]:
    """Run full FP32 central FD-HVP, saliency, slice, and perturbation diagnostics on one `.pt` ckpt."""
    t0 = time.perf_counter()
    model, meta = load_quantum_checkpoint_for_cuda(ckpt_path, loader_cfg)
    device = next(model.parameters()).device
    items, group_indices, block_indices = build_parameter_groups(model)
    base_cpu = _snapshot_params_cpu(items)
    grad_batches, hvp_batches, slice_batches = _prepare_probe_batches(
        rep64k_pack[0], rep64k_pack[1], device, diag_cfg
    )

    structural = collect_structural_telemetry(model)
    act_telemetry = collect_layerwise_activation_telemetry(model, grad_batches[0][0])
    first_order, g_bar_cpu = compute_first_order_diagnostics(
        model, items, base_cpu, grad_batches, (group_indices, block_indices)
    )
    second_order, v_max_cpu = compute_second_order_diagnostics(
        model, items, base_cpu, (hvp_batches, g_bar_cpu, diag_cfg), (group_indices, block_indices)
    )

    g_nrm = math.sqrt(max(0.0, _norm_sq_cpu_list(g_bar_cpu)))
    neg_g_hat = [-t / max(g_nrm, W111_DIAG_EPS_DENOM) for t in g_bar_cpu]
    rand_dir = build_filter_normalized_gaussian_dir(base_cpu, diag_cfg.seed)
    slices = compute_1d_loss_slices(
        model,
        items,
        base_cpu,
        {"neg_grad_hat": neg_g_hat, "v_max": v_max_cpu, "random_filter_norm": rand_dir},
        (slice_batches, diag_cfg),
    )
    perturb = compute_group_perturbation_sensitivity(
        model, items, base_cpu, group_indices, (slice_batches, diag_cfg)
    )
    wall_s = time.perf_counter() - t0
    vram_gb = (float(torch.cuda.max_memory_allocated(device)) / 1.0e9) if device.type == "cuda" else 0.0
    return {
        "meta": meta,
        "diagnostic_config": asdict(diag_cfg),
        "wall_s": round(wall_s, 2),
        "peak_vram_gb": round(vram_gb, 3),
        "structural": structural,
        "layerwise_activations": act_telemetry,
        "first_order": first_order,
        "second_order": second_order,
        "loss_slices_1d": slices,
        "group_perturbation": perturb,
    }


def _print_diagnostic_summary(res: dict[str, Any]) -> None:
    m = res["meta"]
    g1, g2 = res["first_order"]["global"], res["second_order"]["global"]
    print(
        f"\n=== Loss-Surface Diagnostic: {Path(m['ckpt_path']).name} "
        f"({m['num_layers']}Lx{m['d_c']}, skip={m['skip_mode']}, W={m['window_size']}:{m['window_pattern']}, "
        f"wall={res['wall_s']:.1f}s, VRAM={res['peak_vram_gb']:.2f}GB) ===",
        flush=True,
    )
    print(
        f"Global: probe_CE={res['first_order']['mean_probe_ce']:.4f} | "
        f"Tr(H)={g2['hutchinson_trace']:.1f} | mean_curv={g2['mean_curvature']:.2e} | "
        f"lambda_max={g2['lambda_max']:.1f} | cos(v_max,g)={g2['cos_vmax_gbar']:.4f} | "
        f"SNR={g1['grad_noise_snr']:.3f}",
        flush=True,
    )
    print(
        "| Group | Params | w_rms | g_rms | Taylor | Fisher | SNR | Mean Curv | OBD Sal | dCE(0.02) |",
        flush=True,
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for grp in W111_DIAG_PARAM_GROUPS:
        if grp not in res["first_order"]["groups"]:
            continue
        f_g = res["first_order"]["groups"][grp]
        s_g = res["second_order"]["groups"][grp]
        p_g = res["group_perturbation"]["groups"][grp]
        d02 = p_g.get("0.020", 0.0)
        print(
            f"| {grp} | {f_g['param_count']:,} | {f_g['w_rms']:.4f} | {f_g['g_rms']:.2e} | "
            f"{f_g['mean_taylor_saliency']:.2e} | {f_g['empirical_fisher']:.2e} | {f_g['grad_noise_snr']:.3f} | "
            f"{s_g['mean_curvature']:.2e} | {s_g['obd_saliency']:.3f} | {d02:+.5f} |",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Wave 111 loss-surface & saliency diagnostics."""
    p = argparse.ArgumentParser(description="Wave 111 FP32 Central FD-HVP Loss-Surface & Saliency Diagnostics")
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--grad-batches", type=int, default=W111_DIAG_GRAD_BATCHES)
    p.add_argument("--hvp-batches", type=int, default=W111_DIAG_HVP_BATCHES)
    p.add_argument("--hutchinson-probes", type=int, default=W111_DIAG_HUTCHINSON_PROBES)
    p.add_argument("--power-iters", type=int, default=W111_DIAG_POWER_ITERS)
    p.add_argument("--slice-points", type=int, default=W111_DIAG_SLICE_POINTS)
    p.add_argument("--slice-max-alpha", type=float, default=W111_DIAG_SLICE_MAX_ALPHA)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--final-w109-override", action="store_true")
    p.add_argument("--no-final-w109-override", action="store_true")
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--window-pattern", type=str, default=None)
    p.add_argument("--seed", type=int, default=W111_DIAG_SEED)
    p.add_argument("--json-out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run FP32 central FD-HVP loss-surface & saliency diagnostics across target checkpoints."""
    args = parse_args(argv)
    fin_ov: bool | None = None
    if bool(args.final_w109_override):
        fin_ov = True
    elif bool(args.no_final_w109_override):
        fin_ov = False

    loader_cfg = LoaderSpec(
        device=str(args.device),
        bfloat16_weights=False,
        use_triton_attn=not bool(args.no_triton),
        grad_checkpoint_blocks=bool(args.grad_checkpoint),
        final_w109_override=fin_ov,
        window_size_override=args.window_size,
        window_pattern_override=args.window_pattern,
    )
    diag_cfg = DiagnosticConfig(
        grad_batches=int(args.grad_batches),
        hvp_batches=int(args.hvp_batches),
        hutchinson_probes=int(args.hutchinson_probes),
        power_iters=int(args.power_iters),
        slice_points=int(args.slice_points),
        slice_max_alpha=float(args.slice_max_alpha),
        noise_sigmas=W111_DIAG_NOISE_SIGMAS,
        seed=int(args.seed),
    )

    with _TrainingShardReadSpy() as spy:
        rep64k_pack = load_representative_shard0_64k_eval_pack(seq_len=W111_DIAG_SEQ_LEN)
        results: list[dict[str, Any]] = []
        for ckpt in args.checkpoints:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            res = diagnose_single_checkpoint(ckpt, loader_cfg, diag_cfg, rep64k_pack)
            _print_diagnostic_summary(res)
            results.append(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")

    payload = {"checkpoints": results, "training_shard_read_violations": spy.violations}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved loss-surface diagnostics -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
