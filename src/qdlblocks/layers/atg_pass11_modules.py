r"""Speedrun Pass 11 Modules: `W140 O3_B_O1` Causal `Canon-A/C/E` (`k=4`) & Weight-RMS Telemetry.

When to Use This Building Block:
- `SR-11a` (`sr11a_w140_o3bo1_canon_cwd15`):
  - Exact PyTorch/CUDA port of TPU Wave 140 `O3_B_O1` (`3.3725 baseline / 3.3434 carry_kv`) on top of
    `SR-10a` (`3.3982`): zero-initialized `<BOS>`-isolated causal `k = 4` depthwise shifts (`Canon-A`
    post-RMSNorm before QKV, `Canon-C` post-RMSNorm before MLP `W_up`, `Canon-E` on gated `384d` `L2`
    Engram output before `W139 N1` RMS-invariant fusion, routed to `1×` `4.5e-4` AdamW with `0.0` WD)
    plus `ANVIL2` Update-Cautious WD `1.5×` (`(u_b * p) > 0`, `wd_eff = 0.015`).
- `SR-11b` (`sr11b_cwd25_adamw_cwd02`):
  - Bit-identical architecture to `SR-11a` pushing `ANVIL2` Update-Cautious WD to `2.5×` (`0.025`) and
    extending Update-Cautious WD (`(u_adam * p) > 0`, `wd = 0.02`) to dense `AdamW` tables (`w_vocab`,
    `w_embed`, `8×VE`), keeping `wd = 0.0` on scalars, biases, sparse gates, and `Canon` convs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.layers.wave110_cuda_primitives import rational_sigmoid_01_torch

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR11_ARMS: tuple[str, ...] = ("sr11a_w140_o3bo1_canon_cwd15", "sr11b_cwd25_adamw_cwd02")
SR12_ARMS: tuple[str, ...] = ("sr12a_w141_p3a_canon_abcde_g1", "sr12b_sr11b_phase_wd0")
SR13_ARMS: tuple[str, ...] = ("sr13a_lr125_cwd25_02", "sr13b_high_mom_cwd25_02")
SR14_ARMS: tuple[str, ...] = ("sr14a_nonunif_engram_rows", "sr14b_resformer_v0_resid")
SR15_ARMS: tuple[str, ...] = ("sr15a_t1_engram3d_sharp", "sr15b_t1_sharp_canon_copy_m4")
SR_CANON_ABCDE_G1_ARMS: tuple[str, ...] = ("sr12a_w141_p3a_canon_abcde_g1",) + SR13_ARMS + SR14_ARMS + SR15_ARMS
SR_CANON_ARMS: tuple[str, ...] = SR11_ARMS + SR12_ARMS + SR13_ARMS + SR14_ARMS + SR15_ARMS
SR14A_ROW_MULTS: tuple[float, float, float, float] = (0.5, 1.5, 2.0, 0.75)
SR11_CANON_KERNEL: int = 4
SR12_G1_RANK: int = 32
SR11A_MUON_WD: float = 0.015
SR11B_MUON_WD: float = 0.025
SR11B_ADAMW_DENSE_WD: float = 0.020
SR12B_MUON_WD: float = 0.035
SR12B_ADAMW_DENSE_WD: float = 0.040
SR13A_DENSE_LR_MULT: float = 1.25
SR13B_MUON_MOMENTUM: float = 0.97
SR13B_RAIL_FAST_BETA: float = 0.92
SR13B_ADAM_BETA1: float = 0.92
SR13B_ADAM_BETA2: float = 0.97


def _causal_canon4_eager(h: Tensor, doc_ids: Tensor, weight: Tensor) -> Tensor:
    """Zero-gather full-shape `(B, T, D)` `<BOS>`-isolated causal 4-tap shift (`0` atomic scatter, Inductor-fused)."""
    seq_t = int(h.size(1))
    wb = weight.to(h.dtype)
    y = h + h * wb[0]
    z0 = h.new_zeros(())
    d = doc_ids
    for j in (1, 2, 3):
        if seq_t > j:
            h_s = F.pad(h[:, :-j], (0, 0, j, 0))
            d_s = F.pad(d[:, :-j], (j, 0), value=-1)
            y = y + torch.where((d == d_s).unsqueeze(-1), h_s * wb[j], z0)
    return y


class AtgCausalCanon4(nn.Module):
    """Zero-initialized `<BOS>`-isolated causal `k = 4` depthwise residual shift (`Canon-A/C/E`, Gate G4 PASS)."""

    def __init__(self, dim: int, kernel_size: int = SR11_CANON_KERNEL) -> None:
        super().__init__()
        if int(kernel_size) != SR11_CANON_KERNEL:
            raise ValueError(f"Expected kernel_size={SR11_CANON_KERNEL}, got {kernel_size}")
        self.dim = int(dim)
        self.kernel_size = int(kernel_size)
        # Keep fp32 master weights `(4, D)` (~12 KB/layer) so 1x AdamW (`4.5e-4`, `0` WD) has exact precision near 0.
        self.weight = nn.Parameter(torch.zeros((self.kernel_size, self.dim), dtype=torch.float32))

    def forward(self, h: Tensor, doc_ids: Tensor) -> Tensor:
        return _causal_canon4_eager(h, doc_ids, self.weight)

    @torch.no_grad()
    def inspect_tap_rms(self) -> dict[str, float]:
        wf = self.weight.detach().float()
        taps = [float(wf[j].pow(2).mean().sqrt().item()) for j in range(self.kernel_size)]
        w13 = float(wf[1:].pow(2).mean().sqrt().item())
        return {
            "w0_rms": round(taps[0], 6),
            "w1_rms": round(taps[1], 6),
            "w2_rms": round(taps[2], 6),
            "w3_rms": round(taps[3], 6),
            "w1_3_rms": round(w13, 6),
            "max_abs": round(float(wf.abs().max().item()), 6),
        }


class AtgG1LowRankAttnGate(nn.Module):
    """`W141 P3_A` `G1` low-rank elementwise Gate-G4 pre-`W_o` gate (`768 -> 32 -> 512`, Step-0 `g == 1.0`)."""

    def __init__(self, d_in: int, d_out: int, rank: int = SR12_G1_RANK) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        # Keep fp32 master params (~1.3 MB across 8L) so 1x AdamW (`4.5e-4`, `0` WD) has zero bf16 underflow near 0.
        self.w1 = nn.Parameter(torch.empty((self.rank, self.d_in), dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros((self.d_out, self.rank), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.d_out,), dtype=torch.float32))

    @torch.no_grad()
    def reset_g1_parameters(self, rng: np.random.Generator) -> None:
        std = 1.0 / math.sqrt(float(max(1, self.d_in)))
        self.w1.copy_(torch.from_numpy((rng.standard_normal((self.rank, self.d_in)) * std).astype(np.float32)))
        self.w2.zero_()
        self.bias.zero_()

    def compute_gate(self, h_a: Tensor) -> Tensor:
        dt = h_a.dtype
        z = F.linear(h_a, self.w1.to(dt))
        u = F.linear(z, self.w2.to(dt)).float() + self.bias.float()
        return (2.0 * rational_sigmoid_01_torch(u)).to(dt)

    def forward(self, attn_out: Tensor, h_a: Tensor) -> Tensor:
        return attn_out * self.compute_gate(h_a)


@torch.no_grad()
def verify_model_canon_bos_isolation(model: Any, bos_token_id: int = 50256) -> dict[str, float]:
    """Prove exact `0.0` cross-`<BOS>` leakage for `Canon-A`, `Canon-C`, and `Canon-E` with nonzero probe weights."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(140)
    seq_a = torch.tensor([[10, 20, 30, 40, bos_token_id, 50, 60, 70, 80, 90]], device=dev, dtype=torch.long)
    seq_b = torch.tensor([[99, 88, 77, 66, bos_token_id, 50, 60, 70, 80, 90]], device=dev, dtype=torch.long)
    doc_a = torch.cumsum((seq_a == int(bos_token_id)).to(torch.int32), dim=1)
    doc_b = torch.cumsum((seq_b == int(bos_token_id)).to(torch.int32), dim=1)

    max_leak = 0.0
    n_checked = 0
    for _, mod in model.named_modules():
        if not isinstance(mod, AtgCausalCanon4):
            continue
        n_checked += 1
        w_orig = mod.weight.detach().clone()
        mod.weight.copy_(torch.randn(mod.weight.shape, device=dev, dtype=torch.float32, generator=gen) * 0.25)
        h_a = torch.randn((1, seq_a.size(1), mod.dim), device=dev, dtype=torch.bfloat16, generator=gen)
        h_b = h_a.clone()
        h_b[:, :4] = torch.randn((1, 4, mod.dim), device=dev, dtype=torch.bfloat16, generator=gen)
        y_a = _causal_canon4_eager(h_a, doc_a, mod.weight)
        y_b = _causal_canon4_eager(h_b, doc_b, mod.weight)
        max_leak = max(max_leak, float((y_a[:, 4:] - y_b[:, 4:]).abs().max().item()))
        mod.weight.copy_(w_orig)
    return {"canon_modules_checked": float(n_checked), "canon_bos_leak_max": max_leak}


@torch.no_grad()
def _rms_over_params(params: list[Tensor]) -> float:
    sq, cnt = 0.0, 0
    for p in params:
        pf = p.detach().float()
        sq += float((pf * pf).sum().item())
        cnt += int(pf.numel())
    return round((sq / max(1, cnt)) ** 0.5, 6)


@torch.no_grad()
def collect_canon_and_weight_rms_diag(model: Any, opt: Any | None = None) -> dict[str, Any]:
    """Collect final `Canon-ABCDE` `w[1..3]` RMS and parameter RMS across `trunk (ANVIL2)`, `w_vocab`, `w_embed`, `8×VE`."""
    site_ws: dict[str, list[Tensor]] = {k: [] for k in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c", "canon_d")}
    per_layer: dict[str, dict[str, float]] = {}
    for i in range(int(model.cfg.num_layers)):
        blk = model.blocks[str(i)]
        mods = {
            "canon_a": getattr(blk, "canon_a", None),
            "canon_bq": getattr(blk, "canon_bq", None),
            "canon_bk": getattr(blk, "canon_bk", None),
            "canon_bv": getattr(blk, "canon_bv", None),
            "canon_c": getattr(blk, "canon_c", None),
            "canon_d": getattr(blk.mlp, "canon_d", None),
        }
        for sk, cm in mods.items():
            if isinstance(cm, AtgCausalCanon4):
                site_ws[sk].append(cm.weight)
                per_layer[f"L{i}_{sk}"] = cm.inspect_tap_rms()

    ce_diag: dict[str, float] | None = None
    ce0_diag: dict[str, float] | None = None
    ce7_diag: dict[str, float] | None = None
    cq_diag: dict[str, float] | None = None
    ck_diag: dict[str, float] | None = None
    sp = getattr(model, "sparse_table", None)
    if sp is not None and isinstance(getattr(sp, "canon_e", None), AtgCausalCanon4):
        ce_diag = sp.canon_e.inspect_tap_rms()
    if sp is not None and isinstance(getattr(sp, "canon_e0", None), AtgCausalCanon4):
        ce0_diag = sp.canon_e0.inspect_tap_rms()
    if sp is not None and isinstance(getattr(sp, "canon_e7", None), AtgCausalCanon4):
        ce7_diag = sp.canon_e7.inspect_tap_rms()
    cp = getattr(model, "copy_head", None)
    if cp is not None and isinstance(getattr(cp, "canon_cq", None), AtgCausalCanon4):
        cq_diag = cp.canon_cq.inspect_tap_rms()
    if cp is not None and isinstance(getattr(cp, "canon_ck", None), AtgCausalCanon4):
        ck_diag = cp.canon_ck.inspect_tap_rms()

    def _agg_taps(ws: list[Tensor]) -> dict[str, float] | None:
        if not ws:
            return None
        # Handle mixed-dim sites (`canon_bk`/`canon_bv`: `256d` local + `512d` global) cleanly via cat on dim=-1.
        cat = torch.cat([w.detach().float() for w in ws], dim=-1)  # (4, sum_D)
        return {
            "w0_rms": round(float(cat[0].pow(2).mean().sqrt().item()), 6),
            "w1_rms": round(float(cat[1].pow(2).mean().sqrt().item()), 6),
            "w2_rms": round(float(cat[2].pow(2).mean().sqrt().item()), 6),
            "w3_rms": round(float(cat[3].pow(2).mean().sqrt().item()), 6),
            "w1_3_rms": round(float(cat[1:].pow(2).mean().sqrt().item()), 6),
            "max_abs": round(float(cat.abs().max().item()), 6),
        }

    # Parameter RMS audit: trunk (ANVIL2 real_muon + real_unitary), w_vocab, w_embed, 8×VE
    buckets = opt.buckets if opt is not None else {}
    trunk_ps, trunk_free_ps, trunk_unit_ps = [], [], []
    w_vocab_ps, w_embed_ps, ve_8x_ps = [], [], []
    for name, p in model.named_parameters():
        bkt = buckets.get(name, "")
        if bkt in ("real_muon", "real_unitary") and name.startswith("blocks."):
            trunk_ps.append(p)
            (trunk_unit_ps if bkt == "real_unitary" else trunk_free_ps).append(p)
        elif name == "readout.w_vocab":
            w_vocab_ps.append(p)
        elif name == "read_in.fat_readin.phase_table.phase_fp32":
            w_embed_ps.append(p)
        elif name.startswith("ve_banks.") and name.endswith("phase_fp32"):
            ve_8x_ps.append(p)

    out: dict[str, Any] = {
        "canon_a_agg": _agg_taps(site_ws["canon_a"]),
        "canon_c_agg": _agg_taps(site_ws["canon_c"]),
        "canon_e": ce_diag,
        "canon_per_layer": per_layer,
        "weight_rms": {
            "trunk_anvil2_all": _rms_over_params(trunk_ps),
            "trunk_anvil2_free": _rms_over_params(trunk_free_ps),
            "trunk_anvil2_unitary": _rms_over_params(trunk_unit_ps),
            "w_vocab": _rms_over_params(w_vocab_ps),
            "w_embed_phase": _rms_over_params(w_embed_ps),
            "ve_8x_phase": _rms_over_params(ve_8x_ps),
        },
    }
    for extra_k in ("canon_bq", "canon_bk", "canon_bv", "canon_d"):
        if site_ws[extra_k]:
            out[f"{extra_k}_agg"] = _agg_taps(site_ws[extra_k])
    if ce0_diag is not None:
        out["canon_e0"] = ce0_diag
    if ce7_diag is not None:
        out["canon_e7"] = ce7_diag
    if cq_diag is not None:
        out["canon_cq"] = cq_diag
    if ck_diag is not None:
        out["canon_ck"] = ck_diag
    return out


@torch.no_grad()
def collect_g1_attn_gate_diag(model: Any, x_val: Tensor, device: torch.device) -> dict[str, Any] | None:
    """Measure learned per-layer `G1` attention gate distributions `(mean, std, min, max)` and weight RMS on val tokens."""
    g1_mods = [(i, getattr(model.blocks[str(i)], "g1_attn_gate", None)) for i in range(int(model.cfg.num_layers))]
    if not any(isinstance(m, AtgG1LowRankAttnGate) for _, m in g1_mods):
        return None
    was_train = model.training
    was_comp = bool(getattr(model, "_compiled_blocks", {}))
    model.eval()
    if was_comp:
        model.disable_compiled_blocks()
    hooks: list[Any] = []
    captured: dict[int, dict[str, float]] = {}
    try:
        for l_i, gm in g1_mods:
            if not isinstance(gm, AtgG1LowRankAttnGate):
                continue

            def _make_hook(layer_idx: int, mod: AtgG1LowRankAttnGate) -> Any:
                def _hk(_m: nn.Module, inp: tuple[Tensor, ...], _out: Tensor) -> None:
                    gf = mod.compute_gate(inp[1]).float()
                    captured[layer_idx] = {
                        "mean": round(float(gf.mean().item()), 5),
                        "std": round(float(gf.std().item()), 5),
                        "min": round(float(gf.min().item()), 5),
                        "max": round(float(gf.max().item()), 5),
                        "w1_rms": round(float(mod.w1.detach().float().pow(2).mean().sqrt().item()), 6),
                        "w2_rms": round(float(mod.w2.detach().float().pow(2).mean().sqrt().item()), 6),
                        "bias_rms": round(float(mod.bias.detach().float().pow(2).mean().sqrt().item()), 6),
                    }

                return _hk

            hooks.append(gm.register_forward_hook(_make_hook(l_i, gm)))
        xb = x_val[: min(4, int(x_val.size(0)))].to(device=device, dtype=torch.long).clamp(0, int(model.cfg.readout_cfg.vocab_size) - 1)
        model.forward_features(xb, eval_mode=True)
        means = [v["mean"] for v in captured.values()]
        stds = [v["std"] for v in captured.values()]
        return {
            "g1_mean_avg": round(sum(means) / max(1, len(means)), 5),
            "g1_std_avg": round(sum(stds) / max(1, len(stds)), 5),
            "per_layer": {f"L{k}": captured[k] for k in sorted(captured.keys())},
        }
    finally:
        for hk in hooks:
            hk.remove()
        if was_comp:
            model.enable_compiled_blocks(dynamic=False)
        model.train(was_train)


def resolve_engram4_order_rows(arm: str, base_rows: int) -> tuple[int, int, int, int]:
    """Return `(r_bi, r_tri, r_4g, r_skip)` for 4-order `Engram-L2` (`9.000 GiB` iso-VRAM for `SR-14a`)."""
    n_b = max(64, int(base_rows))
    if str(arm) == "sr14a_nonunif_engram_rows":
        return tuple(max(64, int(round(n_b * m))) for m in SR14A_ROW_MULTS)  # type: ignore[return-value]
    return (n_b, n_b, n_b, n_b)


@torch.no_grad()
def collect_resformer_v0_diag(model: Any) -> dict[str, Any] | None:
    """Collect learned per-layer/per-head `ResFormer V_0` residual weights `alpha = 2 * rat_sig(logit) - 1` (`L1..L7`)."""
    per_l: dict[str, dict[str, Any]] = {}
    all_a: list[float] = []
    for i in range(int(model.cfg.num_layers)):
        p = getattr(model.blocks[str(i)], "resformer_v0_logit", None)
        if p is None:
            continue
        a = (2.0 * rational_sigmoid_01_torch(p.detach().float()) - 1.0).cpu().tolist()
        all_a.extend(a)
        per_l[f"L{i}"] = {
            "mean": round(sum(a) / max(1, len(a)), 5),
            "abs_mean": round(sum(abs(x) for x in a) / max(1, len(a)), 5),
            "min": round(min(a), 5),
            "max": round(max(a), 5),
            "values": [round(x, 5) for x in a],
        }
    if not per_l:
        return None
    return {
        "alpha_mean_all": round(sum(all_a) / max(1, len(all_a)), 5),
        "alpha_abs_mean_all": round(sum(abs(x) for x in all_a) / max(1, len(all_a)), 5),
        "per_layer": per_l,
    }


def build_sr_pass11_13_optim_cfg(arm: str, muon_lr: float, adam_lr: float) -> Any | None:
    """Resolve `Wave110CudaOptimConfig` for Pass 11–14 (`SR-11a..SR-14b`) arms (`0` extra FLOPs)."""
    from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaOptimConfig

    cwd_map: dict[str, tuple[float, float, float, float]] = {
        "sr11a_w140_o3bo1_canon_cwd15": (SR11A_MUON_WD, 0.0, 0.0, -1.0),
        "sr11b_cwd25_adamw_cwd02": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr12a_w141_p3a_canon_abcde_g1": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr12b_sr11b_phase_wd0": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, 0.0, 0.0),
        "sr13a_lr125_cwd25_02": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr13b_high_mom_cwd25_02": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr14a_nonunif_engram_rows": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr14b_resformer_v0_resid": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr15a_t1_engram3d_sharp": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
        "sr15b_t1_sharp_canon_copy_m4": (SR11B_MUON_WD, SR11B_ADAMW_DENSE_WD, SR11B_ADAMW_DENSE_WD, 0.0),
    }
    if arm not in cwd_map:
        return None
    m_wd, h_wd, p_wd, sg_wd = cwd_map[arm]
    is_13a = arm == "sr13a_lr125_cwd25_02"
    is_13b = arm == "sr13b_high_mom_cwd25_02"
    return Wave110CudaOptimConfig(
        muon_lr=float(muon_lr),
        adam_lr=float(adam_lr),
        muon_wd=m_wd,
        head_wd=h_wd,
        phase_wd=p_wd,
        sparse_gate_wd=sg_wd,
        use_update_cautious_wd=True,
        use_twin_rail_muon=True,
        allow_narrow_width_boost=True,
        sparse_gate_1x_lr=True,
        dense_peak_lr_mult=(SR13A_DENSE_LR_MULT if is_13a else 1.0),
        muon_momentum=(SR13B_MUON_MOMENTUM if is_13b else 0.95),
        rail_fast_beta=(SR13B_RAIL_FAST_BETA if is_13b else 0.85),
        rail_slow_beta=0.98,
        adam_beta1=(SR13B_ADAM_BETA1 if is_13b else 0.80),
        adam_beta2=(SR13B_ADAM_BETA2 if is_13b else 0.95),
        adam_high_mom_dense_only=True,
    )


def collect_legacy_sr2a_copy_diag(
    model: Any,
    x_v: Tensor,
    y_v: Tensor,
    eval_bsz: int,
    device: torch.device,
) -> dict[str, Any]:
    """Collect legacy single-head `SR-2a` copy-pointer diagnostics on `Rep64K`."""
    model.eval()
    ro_d = model.prepare_eval_readout()
    acc_c = {"nll_sum": 0.0, "vocab_nll_sum": 0.0, "hit_nll_sum": 0.0, "hit_vocab_nll_sum": 0.0, "n_valid": 0, "n_in_ctx": 0, "g_sum": 0.0, "g_max": 0.0}
    with torch.no_grad():
        for b0 in range(0, int(x_v.size(0)), int(eval_bsz)):
            xb_d = x_v[b0 : b0 + eval_bsz].to(device=device, dtype=torch.long).clamp(0, 50256)
            yb_d = y_v[b0 : b0 + eval_bsz].to(device=device, dtype=torch.long).clamp(0, 50256)
            h_d, d_d = model.forward_features(xb_d, eval_mode=True)
            hf_d = h_d.float()
            xc_d = (hf_d * torch.rsqrt((hf_d * hf_d).sum(dim=-1, keepdim=True) + 1.0e-6)).to(h_d.dtype)
            r_d = model.copy_head.evaluate_batch_blended(model.readout, xc_d, xb_d, yb_d, d_d, ro_d)
            for k_c in ("nll_sum", "vocab_nll_sum", "hit_nll_sum", "hit_vocab_nll_sum", "n_valid", "n_in_ctx", "g_sum"):
                acc_c[k_c] += r_d[k_c]
            acc_c["g_max"] = max(acc_c["g_max"], float(r_d["g_max"]))
    nv, ni = max(1, int(acc_c["n_valid"])), max(1, int(acc_c["n_in_ctx"]))
    return {
        "mean_g_t": round(acc_c["g_sum"] / nv, 5),
        "max_g_t": round(acc_c["g_max"], 5),
        "in_ctx_pct": round(100.0 * ni / nv, 3),
        "vocab_only_ce": round(acc_c["vocab_nll_sum"] / nv, 6),
        "blended_ce": round(acc_c["nll_sum"] / nv, 6),
        "overall_copy_delta": round((acc_c["nll_sum"] - acc_c["vocab_nll_sum"]) / nv, 6),
        "copy_hit_nll_savings": round((acc_c["hit_vocab_nll_sum"] - acc_c["hit_nll_sum"]) / ni, 6),
        "copy_gate_bias": round(float(model.copy_head.copy_gate_bias.item()), 5),
    }


def summarize_aux_and_grad_diag(
    model: Any,
    grad_ratio_hist: list[dict[str, float]],
) -> tuple[dict[str, Any] | None, dict[str, float] | None]:
    """Summarize per-layer `bilinear_v_gamma` and periodic `grad_norm_balance` ratios."""
    bv_diag: dict[str, Any] = {}
    for l_i in range(int(model.cfg.num_layers)):
        bv_p = getattr(model.blocks[str(l_i)], "bilinear_v_gamma", None)
        if bv_p is not None:
            vals = bv_p.detach().float().cpu().tolist()
            bv_diag[f"L{l_i}"] = {
                "abs_mean": round(sum(abs(x) for x in vals) / max(1, len(vals)), 5),
                "min": round(min(vals), 5),
                "max": round(max(vals), 5),
                "values": [round(x, 5) for x in vals],
            }
    gn_bal: dict[str, float] | None = None
    if grad_ratio_hist:
        n_g = float(len(grad_ratio_hist))
        gn_bal = {
            "embed_over_backbone_mean": round(sum(r["embed_over_backbone"] for r in grad_ratio_hist) / n_g, 5),
            "embed_over_backbone_max": round(max(r["embed_over_backbone"] for r in grad_ratio_hist), 5),
            "embed_over_backbone_last": round(grad_ratio_hist[-1]["embed_over_backbone"], 5),
            "readout_over_backbone_mean": round(sum(r["readout_over_backbone"] for r in grad_ratio_hist) / n_g, 5),
            "readout_over_backbone_last": round(grad_ratio_hist[-1]["readout_over_backbone"], 5),
            "copy_over_backbone_mean": round(sum(r["copy_over_backbone"] for r in grad_ratio_hist) / n_g, 5),
            "copy_over_backbone_last": round(grad_ratio_hist[-1]["copy_over_backbone"], 5),
        }
    return (bv_diag if bv_diag else None), gn_bal


__all__ = [
    "SR11A_MUON_WD",
    "SR11B_ADAMW_DENSE_WD",
    "SR11B_MUON_WD",
    "SR11_ARMS",
    "SR11_CANON_KERNEL",
    "SR12B_ADAMW_DENSE_WD",
    "SR12B_MUON_WD",
    "SR12_ARMS",
    "SR12_G1_RANK",
    "SR13A_DENSE_LR_MULT",
    "SR13B_ADAM_BETA1",
    "SR13B_ADAM_BETA2",
    "SR13B_MUON_MOMENTUM",
    "SR13B_RAIL_FAST_BETA",
    "SR13_ARMS",
    "SR14A_ROW_MULTS",
    "SR14_ARMS",
    "SR_CANON_ABCDE_G1_ARMS",
    "SR_CANON_ARMS",
    "AtgCausalCanon4",
    "AtgG1LowRankAttnGate",
    "build_sr_pass11_13_optim_cfg",
    "collect_canon_and_weight_rms_diag",
    "collect_g1_attn_gate_diag",
    "collect_resformer_v0_diag",
    "resolve_engram4_order_rows",
    "summarize_aux_and_grad_diag",
    "verify_model_canon_bos_isolation",
]
