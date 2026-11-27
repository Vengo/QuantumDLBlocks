r"""Wave 90 High-Depth Completely Quantum Study Runner & Conservation Audits (`EXPERIMENT_PLAN_111.md`).

Provenance & Mathematical Rationale
-----------------------------------
Orchestrates the `6L` vs. `24L` completely-quantum depth scaling study on `local_rtx5060ti`
for `Wave 90` (`EXPERIMENT_PLAN_111.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while keeping `wave90_deep_pure_quantum_models.py` and `wave90_deep_pure_quantum_lab.py` each
comfortably below the `1,000`-SLOC soft limit:

- Joint-Complex `StiefelMuon` (`polar_express`, `is_complex_pair_group=True`) with Depth-$\mu\text{P}$
  trunk LR scaling $\eta_{\text{trunk}}(L) = \eta_0 \sqrt{12 / \max(12, L)}$.
- Physical conservation, complex unitarity, right-$U(R)$ gauge invariance ($L \mapsto L G$), and
  `24L` layerwise gradient health audits.
- Standardized live progress logging (`ColabMirroredExperimentLogger`), Representative `64K`
  (`Rep64K`) screening, and Official `10,485,760`-token `FineWeb` Shard-0 certification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..layers.parseval_mup_chunked_ce import parseval_mup_dyadic_chunked_ce
from ..optim.muon import StiefelMuon, StiefelMuonConfig
from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .architecture_xray_diagnostics import (
    VALID_FINEWEB_VOCAB_SIZE,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
)
from .experiment_logger import ExperimentIntentSpec
from .shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
    PackingStrategyMode,
)
from .wave83c_deep12l_256k_colab_runner import ColabMirroredExperimentLogger
from .wave85_branched_cooldown_counterfactual import (
    PolymorphicZeroAllocEMATracker,
    W85_XRAY_VAL_TOKENS,
    eval_polymorphic_xray_ce_and_top1,
)
from .wave85_unified_12l_ketflow_2048_runner import (
    discover_multi_shard_fineweb_paths,
    ensure_multi_shard_fineweb_cached,
    load_shard0_eval_pack_for_seq_len,
)
from .wave86_deep_rapid_ketflow_runner import W86_SCREENING_VAL_TOKENS_64K
from .wave90_deep_pure_quantum_models import (
    DEFAULT_W90_CKPT_DIR,
    W90_ATTN_BOSON_DEGREE_4,
    W90_CHOLESKY_PURIF_RANK_4,
    W90_COMPLEX_DIM_128,
    W90_COMPLEX_HEAD_DIM_16,
    W90_COOLDOWN_FRACTION_40,
    W90_DEEP_LAYERS_24L,
    W90_DEFAULT_TARGET_TOKENS_12M,
    W90_PARSEVAL_BETA_COEFF,
    W90_POLY_BORN_EPS,
    W90_POLY_BORN_MAX_COORD,
    W90_READOUT_BOSON_DEGREE_16,
    W90_SHALLOW_LAYERS_6L,
    W90_VACUUM_COMPLEX_DIM_4,
    W90_VOCAB_TOKEN_CHUNK_1024,
    PureDensityMatrixChannelBlock,
    SU2QuantumKetUNetBridge,
    TracePreservingDensityUNetBridge,
    UnitaryBornInterferenceBlock,
    Wave90ArmSpec,
    Wave90ArmVariant,
    Wave90DeepQuantumLM,
    Wave90QuantumParadigmMode,
    _SinglePassVacuumPolynomialBornCEFn,
    _build_polynomial_rope_cos_sin,
    cholesky_to_hermitian_and_isometric,
    compute_poly_positive_weights,
    get_wave90_arm_spec,
    normalize_cholesky_purification,
    normalize_complex_ket_sphere,
    vacuum_polynomial_born_chunked_ce,
)


@dataclass(frozen=True)
class Wave90RuntimeSpec:
    """Local GPU runtime & certification specification (`<= 8` fields, Rule 2)."""

    target_tokens: int = W90_DEFAULT_TARGET_TOKENS_12M
    seq_len: int = 1024
    batch_tokens: int = 32_768
    eval_interval_tokens: int = 3_145_728
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    ensure_shards: bool = True
    seed: int = 1337


def build_wave90_quantum_optimizers(
    model: Wave90DeepQuantumLM,
) -> tuple[list[torch.optim.Optimizer], dict[str, float]]:
    """Build Joint-Complex `StiefelMuon` (`is_complex_pair_group=True`) + `AdamW` with Depth-muP."""
    n_lay = model.num_layers
    depth_mult = math.sqrt(12.0 / float(max(12, n_lay)))
    trunk_lr = 0.030 * depth_mult

    param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}
    complex_pairs: list[nn.Parameter] = []
    real_ortho_2d: list[nn.Parameter] = []
    embed_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []
    assigned: set[int] = set()

    for name, p in param_dict.items():
        if id(p) in assigned:
            continue
        if name.startswith(("wte_", "value_embeds.")):
            embed_params.append(p)
            assigned.add(id(p))
        elif name in ("m_sharp", "m_diff", "w_vocab_born", "povm_theta"):
            head_params.append(p)
            assigned.add(id(p))
        elif name.endswith("_re") and (name[:-3] + "_im") in param_dict:
            p_im = param_dict[name[:-3] + "_im"]
            complex_pairs.extend([p, p_im])
            assigned.add(id(p))
            assigned.add(id(p_im))
        elif name.endswith("_im") and (name[:-3] + "_re") in param_dict:
            continue
        elif p.ndim == 2 and min(p.shape) >= 8 and "gate" not in name and "vac_proj" not in name:
            real_ortho_2d.append(p)
            assigned.add(id(p))
        else:
            scalar_params.append(p)
            assigned.add(id(p))

    muon_groups: list[dict[str, Any]] = [
        {
            "params": complex_pairs,
            "lr": trunk_lr,
            "is_complex_pair_group": True,
            "stiefel_penalty": 0.01,
            "use_normuon": True,
        }
    ]
    if real_ortho_2d:
        muon_groups.append(
            {
                "params": real_ortho_2d,
                "lr": 0.025,
                "is_complex_pair_group": False,
                "stiefel_penalty": 0.01,
                "use_normuon": True,
            }
        )
    muon_opt = StiefelMuon(
        muon_groups,
        lr=trunk_lr,
        momentum=0.95,
        weight_decay=0.01,
        decay_mode="cautious",
        aspect_scale=True,
        config=StiefelMuonConfig(
            nesterov=True,
            ns_steps=5,
            polar_method="polar_express",
            stiefel_penalty=0.01,
            use_normuon=True,
            use_twin_rail=False,
        ),
        batched_ns=True,
    )
    adam_opt = torch.optim.AdamW(
        [
            {"params": embed_params, "lr": 0.08, "weight_decay": 0.0},
            {"params": head_params, "lr": 0.008, "weight_decay": 0.0},
            {"params": scalar_params, "lr": 0.006, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1.0e-8,
    )
    meta = {
        "depth_mup_multiplier": round(depth_mult, 6),
        "trunk_complex_muon_lr": round(trunk_lr, 6),
        "complex_unitary_pair_count": float(len(complex_pairs) // 2),
    }
    return [muon_opt, adam_opt], meta


class Wave90DeepQuantumAdapter:
    """Polymorphic training & evaluation adapter compatible with `Wave 80/85/88` Shard-0 tools."""

    def __init__(
        self,
        key: str,
        model: Wave90DeepQuantumLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 4,
        warmup_steps: int = 30,
    ) -> None:
        self.key = key
        self.label = f"W90 ({model.num_layers}L, {model.paradigm.value})"
        self.model = model
        self.wide_model = model
        self.optimizers = optimizers
        self.device = device
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.warmup_steps = max(2, int(warmup_steps))
        self.embed_dim = model.real_dim
        self.num_layers = model.num_layers
        self.base_lrs = [[float(pg["lr"]) for pg in opt.param_groups] for opt in optimizers]

    def parameter_breakdown(self) -> dict[str, int]:
        """Compute total, trunk, and vocabulary parameter counts."""
        tot = sum(p.numel() for p in self.model.parameters())
        voc = sum(
            p.numel()
            for n, p in self.model.named_parameters()
            if n.startswith(("wte_", "value_embeds.")) or n in ("m_sharp", "m_diff", "w_vocab_born", "povm_theta")
        )
        return {"total_params": tot, "vocab_params": voc, "trunk_params": tot - voc}

    @torch.no_grad()
    def forward_logits(self, xb: Tensor) -> Tensor:
        """Return `(B, T, V)` scores for diagnostic probes."""
        return self.model.forward_eval_logits(xb)

    @torch.no_grad()
    def predict_log_probs_and_span(self, x_batch: Tensor) -> tuple[Tensor, Tensor]:
        """Return normalized `(log_probs, logit_span)` for `compute_stratified_nat_gap_xray`."""
        scores = self.model.forward_eval_logits(x_batch)[..., :VALID_FINEWEB_VOCAB_SIZE].float()
        span = scores.amax(dim=-1) - scores.median(dim=-1).values
        if self.model.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
            return scores, span
        return F.log_softmax(scores, dim=-1), span

    def train_step_at_tau(self, xb: Tensor, yb: Tensor, step: int, tau_progress: float) -> tuple[float, float]:
        """Run zero-OOM micro-batched training step under 40% linear WSD cooldown."""
        self.model.train()
        w_mult = min(1.0, float(step) / float(self.warmup_steps))
        q_start = 1.0 - W90_COOLDOWN_FRACTION_40
        if tau_progress <= q_start:
            c_mult = 1.0
        else:
            frac = (tau_progress - q_start) / max(1.0e-6, W90_COOLDOWN_FRACTION_40)
            c_mult = max(0.02, 1.0 - 0.98 * frac)
        lr_mult = w_mult * c_mult

        for opt, b_lrs in zip(self.optimizers, self.base_lrs):
            for pg, blr in zip(opt.param_groups, b_lrs):
                pg["lr"] = blr * lr_mult
            opt.zero_grad(set_to_none=True)

        bsz = int(xb.size(0))
        mb = min(self.micro_batch_size, bsz)
        amp_on = self.device.type == "cuda"
        loss_acc = 0.0

        for b0 in range(0, bsz, mb):
            b1 = min(bsz, b0 + mb)
            weight = float(b1 - b0) / float(bsz)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_on):
                loss = self.model.forward_loss(xb[b0:b1], yb[b0:b1])
            (loss * weight).backward()
            loss_acc += float(loss.detach().item()) * weight
            del loss

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
        for opt in self.optimizers:
            opt.step()
        return loss_acc, lr_mult


@torch.no_grad()
def audit_right_unitary_gauge_invariance(
    num_heads: int = 8,
    head_dim: int = W90_COMPLEX_HEAD_DIM_16,
    purif_rank: int = W90_CHOLESKY_PURIF_RANK_4,
    seq_len: int = 16,
) -> dict[str, float]:
    """Verify exact right-$U(R)$ gauge invariance ($L \\mapsto L G$) of `PureDensityMatrixChannelBlock` + Bridge."""
    torch.manual_seed(2026)
    blk = PureDensityMatrixChannelBlock(num_heads, head_dim, num_layers=24, has_ve=False).eval()
    bridge = TracePreservingDensityUNetBridge(num_heads, head_dim, num_layers=24).eval()
    cos_t, sin_t = _build_polynomial_rope_cos_sin(seq_len, head_dim, torch.device("cpu"))
    t_idx = torch.arange(seq_len)
    doc_mask = (t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)).view(1, 1, seq_len, seq_len)

    l_re, l_im = normalize_cholesky_purification(
        torch.randn(2, num_heads, seq_len, head_dim, purif_rank),
        torch.randn(2, num_heads, seq_len, head_dim, purif_rank),
    )
    enc_re, enc_im = normalize_cholesky_purification(
        torch.randn(2, num_heads, seq_len, head_dim, purif_rank),
        torch.randn(2, num_heads, seq_len, head_dim, purif_rank),
    )
    g_cplx, _ = torch.linalg.qr(
        torch.complex(torch.randn(purif_rank, purif_rank), torch.randn(purif_rank, purif_rank))
    )
    gr, gi = g_cplx.real, g_cplx.imag
    l_g_re = torch.matmul(l_re, gr) - torch.matmul(l_im, gi)
    l_g_im = torch.matmul(l_re, gi) + torch.matmul(l_im, gr)
    enc_g_re = torch.matmul(enc_re, gr) - torch.matmul(enc_im, gi)
    enc_g_im = torch.matmul(enc_re, gi) + torch.matmul(enc_im, gr)

    b1_re, b1_im = bridge(l_re, l_im, enc_re, enc_im)
    o1_re, o1_im = blk(b1_re, b1_im, cos_t, sin_t, doc_mask, None)
    rho1_re, rho1_im, _ = cholesky_to_hermitian_and_isometric(o1_re, o1_im)

    b2_re, b2_im = bridge(l_g_re, l_g_im, enc_g_re, enc_g_im)
    o2_re, o2_im = blk(b2_re, b2_im, cos_t, sin_t, doc_mask, None)
    rho2_re, rho2_im, _ = cholesky_to_hermitian_and_isometric(o2_re, o2_im)

    max_diff = float(
        torch.maximum((rho1_re - rho2_re).abs(), (rho1_im - rho2_im).abs()).amax().item()
    )
    tr_err = float(
        (torch.diagonal(rho2_re, dim1=-2, dim2=-1).sum(dim=-1) - 1.0).abs().amax().item()
    )
    return {"max_density_gauge_diff": max_diff, "max_trace_err": tr_err}


def audit_quantum_conservation_and_layer_gradients(
    model: Wave90DeepQuantumLM, x_eval: Tensor, y_eval: Tensor
) -> dict[str, Any]:
    """Audit `24L` unit-ket / trace-1 physical conservation, unitarity error, & layerwise gradient health."""
    was_tr = model.training
    model.eval()
    dev = next(model.parameters()).device
    xb = x_eval[:2, : min(256, int(x_eval.size(1)))].to(dev)
    yb = y_eval[:2, : min(256, int(y_eval.size(1)))].to(dev)
    model.zero_grad(set_to_none=True)

    amp_on = dev.type == "cuda"
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
        feat, traced_states, norm_errs = model.encode_quantum_trunk(xb, record_trace=True)
        if model.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
            psi_v = model._project_q2_vacuum_ket(feat).reshape(-1, model.real_dim)
            w_norm = F.normalize(model.w_vocab_born, dim=-1) * (
                W90_PARSEVAL_BETA_COEFF * math.sqrt(float(model.real_dim))
            )
            loss = vacuum_polynomial_born_chunked_ce(
                psi_v, w_norm.to(psi_v.dtype), model.povm_theta, yb.reshape(-1)
            )
        else:
            psi_s = F.normalize(feat, dim=-1)
            psi_d = F.normalize(model.diff_proj(feat.to(model.diff_proj.weight.dtype)), dim=-1)
            ms = F.normalize(model.m_sharp, dim=-1).to(psi_s.dtype)
            md = F.normalize(model.m_diff, dim=-1).to(psi_d.dtype)
            loss = parseval_mup_dyadic_chunked_ce(psi_s, psi_d, ms, md, yb, model.parseval_spec)
    loss.backward()

    grad_rms_per_layer = [
        float(st.grad.float().square().mean().sqrt().item()) if st.grad is not None else 0.0
        for st in traced_states
    ]
    g_max = max(grad_rms_per_layer) if grad_rms_per_layer else 0.0
    g_min = min(grad_rms_per_layer) if grad_rms_per_layer else 0.0
    g_ratio = g_min / max(1.0e-12, g_max)

    unitarity_errs: list[float] = []
    with torch.no_grad():
        p_dict = dict(model.named_parameters())
        for n, p_re in p_dict.items():
            if n.endswith("_re") and (n[:-3] + "_im") in p_dict and p_re.size(-1) == p_re.size(-2):
                p_im = p_dict[n[:-3] + "_im"]
                z = torch.complex(p_re.float(), p_im.float())
                eye = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
                gram = torch.matmul(z.mH, z)
                unitarity_errs.append(float((gram - eye).abs().amax().item()))

    model.zero_grad(set_to_none=True)
    if was_tr:
        model.train()
    max_norm_err = max(norm_errs) if norm_errs else 0.0
    return {
        "max_layer_state_norm_or_trace_err": round(max_norm_err, 6),
        "max_complex_unitarity_err": round(max(unitarity_errs) if unitarity_errs else 0.0, 5),
        "grad_rms_min_over_max": round(g_ratio, 5),
        "grad_rms_first_layer": round(grad_rms_per_layer[0] if grad_rms_per_layer else 0.0, 6),
        "grad_rms_last_layer": round(grad_rms_per_layer[-1] if grad_rms_per_layer else 0.0, 6),
        "passes_quantum_conservation_and_grad_gate": bool(max_norm_err <= 0.02 and g_ratio >= 0.08),
    }


def run_wave90_pure_quantum_arm(
    arm_spec: Wave90ArmSpec,
    runtime: Wave90RuntimeSpec,
    device: torch.device,
    certify_official_10m: bool = True,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
) -> dict[str, Any]:
    """Train & certify one `Wave 90` completely-quantum arm on `local_rtx5060ti` (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(int(runtime.seed))
    if is_cuda:
        torch.cuda.manual_seed_all(int(runtime.seed))

    needed_shards = max(1, (int(runtime.target_tokens) + 99_999_999) // 100_000_000)
    if runtime.ensure_shards:
        ensure_multi_shard_fineweb_cached(max_shards=needed_shards)
    shard_paths = discover_multi_shard_fineweb_paths(max_shards=needed_shards)

    seq_len = int(runtime.seq_len)
    eff_mb = arm_spec.default_micro_batch
    if is_cuda and arm_spec.paradigm == Wave90QuantumParadigmMode.Q3_PURE_DENSITY_MATRIX_CHANNEL:
        eff_mb = 4
    elif is_cuda and arm_spec.num_layers >= 16:
        eff_mb = min(eff_mb, 8)
    eval_mb = max(1, min(4, eff_mb))

    if int(runtime.target_tokens) >= W86_SCREENING_VAL_TOKENS_64K and (2048 % seq_len == 0):
        x_screen, y_screen = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
        screening_scope = "rep_64k_shard0"
    else:
        tiny_tok = max(seq_len * 2, min(W85_XRAY_VAL_TOKENS, int(runtime.target_tokens)))
        x_screen, y_screen = load_shard0_eval_pack_for_seq_len(tiny_tok, seq_len)
        screening_scope = "smoke_prefix"

    decile_map = build_empirical_zipf_decile_map(device=device)
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=packing_mode,
        max_streams=max(64, int(runtime.batch_tokens) // max(1, seq_len)),
    )

    model = Wave90DeepQuantumLM(arm_spec).to(device)
    if arm_spec.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
        cal_mm = np.memmap(shard_paths[0], dtype=np.uint16, mode="r", offset=256 * 4)
        cal_slice = torch.from_numpy(np.asarray(cal_mm[: min(len(cal_mm), 2_000_000)], dtype=np.int64))
        model.calibrate_empirical_unigram_povm(cal_slice)

    opts, mup_meta = build_wave90_quantum_optimizers(model)
    bsz = max(1, int(runtime.batch_tokens) // seq_len)
    step_tok = bsz * seq_len
    total_steps = max(1, (int(runtime.target_tokens) + step_tok - 1) // step_tok)
    warmup_steps = min(40, max(4, total_steps // 10))
    run_key = arm_spec.variant.value

    adapter = Wave90DeepQuantumAdapter(
        key=run_key,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=eff_mb,
        warmup_steps=warmup_steps,
    )
    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(model)
    ema_tracker = PolymorphicZeroAllocEMATracker(model, shadow_dtype=torch.float32)

    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W90",
            plan_id="EXPERIMENT_PLAN_111",
            task_domain="fineweb_speedrun" if certify_official_10m else "micro_verification",
            hypothesis_intent=(
                f"Wave 90 ({runtime.target_tokens/1e6:.2f}M tok) {arm_spec.role_description} "
                f"testing first-principles quantum depth scaling without bf16 swamping."
            ),
            architecture_summary=(
                f"W90 {arm_spec.num_layers}L d={arm_spec.complex_dim} {arm_spec.paradigm.value} "
                f"({p_info['total_params']/1e6:.2f}M total, {active_bd.active_dense_params_m:.2f}M active dense)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family=f"wave90_{arm_spec.paradigm.value}",
            batch_size=bsz,
            seq_len=seq_len,
            total_steps=total_steps,
            target_tokens_M=round(runtime.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_cd40_joint_complex_stiefel_muon",
        ),
        out_json_path=None,
    )

    step0_ce, step0_top1 = eval_polymorphic_xray_ce_and_top1(adapter, x_screen, y_screen, micro_batch=eval_mb)
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0, "compute_tflops": 0.0, "tau_progress": 0.0,
            "val_ce": step0_ce, "top1_acc": step0_top1 * 100.0,
            "eval_scope": screening_scope, "eval_tokens": int(x_screen.numel()),
        },
    )
    checkpoints: list[dict[str, Any]] = [
        {"step": 0.0, "tokens_M": 0.0, "hot_val_ce": round(step0_ce, 5), "slow_ema_val_ce": round(step0_ce, 5)}
    ]

    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed = 0
    eval_iv = max(step_tok, int(runtime.eval_interval_tokens))
    next_eval = eval_iv
    q_start = 1.0 - W90_COOLDOWN_FRACTION_40

    for step in range(1, total_steps + 1):
        tau = min(1.0, float(consumed + step_tok) / float(max(1, runtime.target_tokens)))
        xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, lr_m = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok
        consumed += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=(tau >= q_start))
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0

        if step % 25 == 0 or step == total_steps:
            logger.log_step(
                step=step, train_ce=tr_loss, tok_per_s=cur_tps, lr_mult=lr_m, consumed_tokens=consumed
            )

        if step == total_steps or consumed >= next_eval:
            next_eval = ((consumed // eval_iv) + 1) * eval_iv
            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_screen, y_screen, micro_batch=eval_mb)
            best_c = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_c = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            rec = dict(snap)
            rec["step"] = float(step)
            rec["tokens_M"] = round(consumed / 1.0e6, 3)
            checkpoints.append(rec)
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": rec["tokens_M"],
                    "compute_tflops": compute_active_dense_tflops(active_bd.active_dense_params_m, consumed / 1.0e6),
                    "tau_progress": tau,
                    "val_ce": best_c,
                    "top1_acc": top1_c * 100.0,
                    "tok_per_s": cur_tps,
                    "eval_scope": screening_scope,
                    "eval_tokens": int(x_screen.numel()),
                },
            )
            print(
                f"  [{run_key} | {consumed/1e6:5.2f}M] Rep64K={best_c:.4f} "
                f"(Hot={snap['hot_val_ce']:.4f}, Slow={snap['slow_ema_val_ce']:.4f}) | "
                f"Top1={top1_c*100:.2f}% | {cur_tps:,.0f} tok/s",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    final_snap = checkpoints[-1]
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")
    del ema_tracker

    q_audit = audit_quantum_conservation_and_layer_gradients(model, x_screen, y_screen)
    xray = compute_stratified_nat_gap_xray(
        adapter,
        x_screen[: min(8, int(x_screen.size(0)))],
        y_screen[: min(8, int(y_screen.size(0)))],
        decile_map,
        ref_profile=None,
        micro_batch=1,
    )

    off_res: dict[str, Any] | None = None
    if certify_official_10m:
        shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
        shard0_bsz = (
            (8 if arm_spec.paradigm == Wave90QuantumParadigmMode.Q3_PURE_DENSITY_MATRIX_CHANNEL else 16)
            if is_cuda
            else eval_mb
        )
        off_res = evaluate_wave80_chunked_official_shard0_validation(
            adapter,
            shard0_path=shard0_path,
            val_tokens_budget=runtime.shard0_val_tokens,
            batch_size=shard0_bsz,
            seq_len=seq_len,
        )

    DEFAULT_W90_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = DEFAULT_W90_CKPT_DIR / f"{run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": run_key,
            "w90_arm_variant": arm_spec.variant.value,
            "w90_paradigm": arm_spec.paradigm.value,
            "tokens_consumed": consumed,
            "official_10m_shard0_primary": off_res,
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        },
        ckpt_p,
    )

    avg_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else float(consumed) / max(1.0e-6, wall_s)
    logger.inner.completed = True
    if off_res is not None:
        logger.log_official_shard0(
            step=total_steps,
            metrics={
                "tokens_M": round(consumed / 1.0e6, 3),
                "compute_tflops": compute_active_dense_tflops(active_bd.active_dense_params_m, consumed / 1.0e6),
                "tau_progress": 1.0,
                "val_ce": float(off_res["official_shard0_val_ce"]),
                "top1_acc": float(off_res["official_shard0_top1_pct"]),
                "tok_per_s": avg_tps,
            },
        )

    del adapter, model
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    rep_best = min(final_snap["hot_val_ce"], final_snap["slow_ema_val_ce"])
    arm_summary = {
        "run_key": run_key,
        "variant": arm_spec.variant.value,
        "paradigm": arm_spec.paradigm.value,
        "num_layers": arm_spec.num_layers,
        "complex_dim": arm_spec.complex_dim,
        "num_ve_banks": arm_spec.num_ve_banks,
        "role_description": arm_spec.role_description,
        "checkpoint_path": str(ckpt_p),
        "depth_mup_meta": mup_meta,
        "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 4),
        "active_dense_params_M": active_bd.active_dense_params_m,
        "tokens_M": round(consumed / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "wall_min": round(wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "step0_rep64k_val_ce": round(step0_ce, 5),
        "final_rep64k_val_ce": round(rep_best, 5),
        "official_10m_val_ce": float(off_res["official_shard0_val_ce"]) if off_res is not None else None,
        "official_10m_top1_pct": float(off_res["official_shard0_top1_pct"]) if off_res is not None else None,
        "quantum_conservation_and_grad_audit": q_audit,
        "stratified_xray": xray,
        "checkpoints": checkpoints,
    }
    (DEFAULT_W90_CKPT_DIR / f"{run_key}_arm_summary.json").write_text(
        json.dumps(arm_summary, indent=2), encoding="utf-8"
    )
    return arm_summary


def run_wave90_deep_pure_quantum_suite(
    variants: tuple[Wave90ArmVariant, ...],
    runtime: Wave90RuntimeSpec,
    device: torch.device,
    summary_json_path: Path | None = None,
    reuse_completed: bool = False,
) -> dict[str, Any]:
    """Execute the controlled `6L` vs. `24L` `Wave 90` completely-quantum study & evaluate `H1–H4` (`<= 8` args)."""
    t0 = time.perf_counter()
    DEFAULT_W90_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tgt_m = float(runtime.target_tokens) / 1.0e6
    rows: list[dict[str, Any]] = []
    by_var: dict[str, dict[str, Any]] = {}

    for var in variants:
        spec = get_wave90_arm_spec(var)
        sum_p = DEFAULT_W90_CKPT_DIR / f"{var.value}_arm_summary.json"
        if reuse_completed and sum_p.is_file():
            cached = json.loads(sum_p.read_text(encoding="utf-8"))
            if (
                cached.get("official_10m_val_ce") is not None
                and abs(float(cached.get("tokens_M", 0.0)) - tgt_m) <= max(0.5, 0.06 * tgt_m)
            ):
                print(
                    f"  [Reused W90 Arm] {var.value}: Off10.49M={cached['official_10m_val_ce']:.4f}",
                    flush=True,
                )
                rows.append(cached)
                by_var[var.value] = cached
                continue
        print(f"\n=== [Wave 90 Pure Quantum Arm] {var.value} | {spec.role_description} ===", flush=True)
        res = run_wave90_pure_quantum_arm(spec, runtime, device, certify_official_10m=True)
        rows.append(res)
        by_var[var.value] = res

    verdicts = _evaluate_wave90_hypotheses(by_var)
    payload = {
        "wave_id": "W90",
        "plan_id": "EXPERIMENT_PLAN_111",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "runtime_spec": asdict(runtime),
        "arms": rows,
        "hypothesis_comparisons": verdicts,
    }
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _evaluate_wave90_hypotheses(by_var: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute `H1–H4` depth gains (`24L - 6L`) and physical conservation gates."""
    comp: dict[str, Any] = {}
    deep_keys = [
        Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN.value,
        Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN.value,
        Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY.value,
    ]
    present_deep = [by_var[k] for k in deep_keys if k in by_var]
    if present_deep:
        comp["h1_all_24l_pass_quantum_conservation_and_grad_gate"] = all(
            bool(r["quantum_conservation_and_grad_audit"]["passes_quantum_conservation_and_grad_gate"])
            for r in present_deep
        )

    pairs = [
        (
            "q1_unitary_born",
            Wave90ArmVariant.W90A_6L_Q1_UNITARY_BORN.value,
            Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN.value,
            -0.045,
            "h2_q1_24l_beats_6l_by_45mnat",
        ),
        (
            "q2_e2e_poly_born",
            Wave90ArmVariant.W90C_6L_Q2_E2E_POLY_BORN.value,
            Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN.value,
            -0.040,
            "h3_q2_24l_beats_6l_by_40mnat",
        ),
        (
            "q3_pure_density",
            Wave90ArmVariant.W90E_6L_Q3_PURE_DENSITY.value,
            Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY.value,
            -0.035,
            "h4_q3_24l_beats_6l_by_35mnat",
        ),
    ]
    for tag, k6, k24, thresh, h_key in pairs:
        if k6 in by_var and k24 in by_var:
            ce6 = by_var[k6]["official_10m_val_ce"]
            ce24 = by_var[k24]["official_10m_val_ce"]
            if ce6 is not None and ce24 is not None:
                delta = round(float(ce24) - float(ce6), 5)
                comp[f"{tag}_24l_minus_6l_official_10m_nats"] = delta
                comp[h_key] = bool(delta <= thresh)
    return comp


__all__ = [
    "DEFAULT_W90_CKPT_DIR",
    "PureDensityMatrixChannelBlock",
    "SU2QuantumKetUNetBridge",
    "TracePreservingDensityUNetBridge",
    "UnitaryBornInterferenceBlock",
    "W90_ATTN_BOSON_DEGREE_4",
    "W90_CHOLESKY_PURIF_RANK_4",
    "W90_COMPLEX_DIM_128",
    "W90_COMPLEX_HEAD_DIM_16",
    "W90_COOLDOWN_FRACTION_40",
    "W90_DEEP_LAYERS_24L",
    "W90_DEFAULT_TARGET_TOKENS_12M",
    "W90_PARSEVAL_BETA_COEFF",
    "W90_POLY_BORN_EPS",
    "W90_POLY_BORN_MAX_COORD",
    "W90_READOUT_BOSON_DEGREE_16",
    "W90_SHALLOW_LAYERS_6L",
    "W90_VACUUM_COMPLEX_DIM_4",
    "W90_VOCAB_TOKEN_CHUNK_1024",
    "Wave90ArmSpec",
    "Wave90ArmVariant",
    "Wave90DeepQuantumAdapter",
    "Wave90DeepQuantumLM",
    "Wave90QuantumParadigmMode",
    "Wave90RuntimeSpec",
    "_SinglePassVacuumPolynomialBornCEFn",
    "audit_quantum_conservation_and_layer_gradients",
    "audit_right_unitary_gauge_invariance",
    "build_wave90_quantum_optimizers",
    "cholesky_to_hermitian_and_isometric",
    "compute_poly_positive_weights",
    "get_wave90_arm_spec",
    "normalize_cholesky_purification",
    "normalize_complex_ket_sphere",
    "run_wave90_deep_pure_quantum_suite",
    "run_wave90_pure_quantum_arm",
    "vacuum_polynomial_born_chunked_ce",
]
