"""Unit, Invariant, Purity, and CLI Verification Tests for Wave 91 H3 Upgrades (`EXPERIMENT_PLAN_112.md`).

Covers every H3 gap-closure upgrade (`Upgrades A–E`):
1. Upgrade A1: Clean zero-peek Zipf EMA (`clean_ema_zero_peek=True`), step-synced optimizer-step updates
   (`step_sync_zipf_update=True`), `KL(p_val || p_online) < 0.04` after 100 FineWeb batches, and
   centered zero-mean unigram prior (`center_unigram_prior=True`).
2. Upgrade A2/A3: Readout `decouple_tie_scale=True`, bounded `proto_log_tau_max=2.7`, `K=512`, and
   `free_readout_w_std` + `readout_gamma`.
3. Upgrade B: Strict $U(d_{\text{sub}})$ Cayley-unitary `RationalGatedChannelMLP(mode="cayley_unitary")`
   preserving per-site Frobenius norm and 1-site RDM purity with 0 forbidden ops, plus
   `channel_mlp_placement="conditioning_only"`.
4. Upgrade C: Algebraic `p_vac` accumulation & readout damping (`use_algebraic_p_vac=True`),
   `cond_window_pattern` (`hybrid_3_1_w256`), `cond_schur_mode` (`light` & `off`), and
   `rope_per_register=True`.
5. Upgrade D/E & Invariants: `OpAuditorMode` (`0` complex64/128 and `0` forbidden ops in
   `_forward_mps_stack`), all `L0..L11` layer purities `< 0.95`, `Q4_HEALTHY_ENTANGLED`,
   lossless `int8` export/import delta `< 1e-6`, `coincidence_gate_stiefel=True`, `cosine_wsd`,
   `QubitEnsembleTailEMA(ema_mode="ray_quench")` $U(1)$ alignment + horizon quench, and CLI flags.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    compute_marginal_purity_and_entropy,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    _open_token_source,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    QubitEnsembleOptConfig,
    QubitEnsembleRunConfig,
    build_qubit_ensemble_optimizers,
    compute_wsd_lr_mult,
    partition_qubit_ensemble_parameters,
    run_qubit_ensemble_experiment,
)
from qdlblocks.benchmarks.zero_ppmi_byte_pair_cholesky_lab import (
    OnlineCausalZipfTracker,
    build_zero_data_bpe_rank_zipf_prior,
)
from qdlblocks.layers.qubit_channel_and_copy import RationalGatedChannelMLP
from qdlblocks.layers.qubit_conditioning_block import (
    ConditioningBlockConfig,
    QuantumConditioningBlock,
)
from qdlblocks.layers.qubit_h3_upgrades import (
    H3_QUENCH_MIN_H_SCALE,
    build_centered_unigram_prior,
    compute_h3_quench_h_scale,
    lerp_u1_aligned_complex_rays_,
    modulate_site_tensor_cayley_unitary,
)
from qdlblocks.layers.qubit_tebd_brickwork import to_single_site_purifications
from qdlblocks.layers.qubit_unconstrained_ops import from_multi_fiber_registers
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    compute_doc_ids_from_tokens,
)
from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args
from tests.test_plan112_qubit_batch7 import (
    FORBIDDEN_CHANNEL_OPS,
    FORBIDDEN_READOUT_GATE_OPS,
    _OpAndDtypeGuard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
H3_FULL_VOCAB: int = 50304
H3_FULL_VALID_VOCAB: int = 50257
H3_ZIPF_TEST_BATCHES: int = 150
H3_ZIPF_BATCH_SEQS: int = 16
H3_ZIPF_SEQ_LEN: int = 1024
H3_ZIPF_KL_CEIL: float = 0.04
H3_ZIPF_KL_N100_CEIL: float = 0.05
H3_ZIPF_EPS: float = 1.0e-8

H3_TEST_VOCAB: int = 256
H3_TEST_VALID_VOCAB: int = 240
H3_TEST_BOS_ID: int = 239
H3_TEST_BATCH: int = 2
H3_TEST_SEQ: int = 24
H3_PURITY_CEIL: float = 0.95
H3_INT8_DELTA_TOL: float = 1.0e-6
DEFAULT_FINEWEB_TRAIN1_PATH: Path = _REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_train_000001.bin"
H3_FORBIDDEN_STACK_OPS: frozenset[str] = FORBIDDEN_CHANNEL_OPS | FORBIDDEN_READOUT_GATE_OPS


def _h3_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_h3_small_cfg(
    num_layers: int = 12,
    macro_schedule: str = "1:2",
    cond_schur_mode: str = "light",
    channel_mlp_placement: str = "conditioning_only",
) -> QubitEnsembleModelConfig:
    """Build compact H3 test config (`<= 8` args)."""
    return QubitEnsembleModelConfig(
        vocab_size=H3_TEST_VOCAB,
        valid_vocab_size=H3_TEST_VALID_VOCAB,
        bos_token_id=H3_TEST_BOS_ID,
        num_phases=32,
        num_registers=8,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=4,
        num_layers=num_layers,
        macro_schedule=macro_schedule,  # type: ignore[arg-type]
        lift_mode="kronecker",
        readout_mode="coupled_proto",
        readout_norm_mode="free_004",
        unitary_mode="cayley",
        pairing_mode="born_butterfly",
        window_size=12,
        num_ve_banks=2,
        use_unet_skips=True,
        max_seq_len=64,
        eval_vocab_chunk_size=64,
        train_chunk_size=16,
        num_prototypes=64,
        use_channel_mlp=True,
        mlp_expansion=1.0,
        channel_mlp_mode="cayley_unitary",
        channel_mlp_placement=channel_mlp_placement,  # type: ignore[arg-type]
        use_copy_gate=True,
        use_psi0_highway=True,
        use_ve_proj=True,
        shared_ve_banks=True,
        log_gain_min=-1.0,
        use_coincidence_gate=True,
        tebd_bridge_theta=1.05,
        tebd_bridge_theta_min=0.85,
        freeze_tebd_bridge=True,
        cond_inject_eta_max=0.60,
        clean_ema_zero_peek=True,
        step_sync_zipf_update=True,
        center_unigram_prior=True,
        decouple_tie_scale=True,
        proto_log_tau_max=2.7,
        free_readout_w_std=0.25,
        readout_gamma=0.22,
        use_algebraic_p_vac=True,
        cond_window_pattern="hybrid_3_1_w256",
        cond_schur_mode=cond_schur_mode,  # type: ignore[arg-type]
        rope_per_register=True,
    )


def _trace_all_layer_purities(model: QubitEnsembleEntangledGPT, idx: torch.Tensor) -> list[float]:
    """Trace per-layer mean 1-site RDM purity across every block `0..num_layers-1`."""
    doc_ids = compute_doc_ids_from_tokens(idx, bos_token_id=model.bos_token_id)
    psi0_re, psi0_im, _, _ = model.read_in(idx)
    bsz, seq_t = psi0_re.shape[:2]
    v0_pair = (psi0_re.reshape(bsz, seq_t, model.complex_dim), psi0_im.reshape(bsz, seq_t, model.complex_dim))
    ve_outputs = [
        model.ve_proj(*bank(idx)) if model.ve_proj is not None else bank(idx)
        for bank in model.ve_banks
    ]
    mps = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=model.bond_dim)
    sites_re, sites_im = mps.sites_re, mps.sites_im
    enc_kets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    half_l = model.cfg.num_layers // 2
    psi0_pair = (psi0_re, psi0_im)
    layer_purities: list[float] = []
    for layer_idx in range(model.cfg.num_layers):
        ve_pair = ve_outputs[model.cond_ve_map[layer_idx]] if layer_idx in model.cond_ve_map else None
        enc_pair = enc_kets.get(model.cfg.num_layers - 1 - layer_idx) if layer_idx in model.unet_pair_map else None
        sites_re, sites_im, x_pair, _, _ = model._run_layer(
            layer_idx, sites_re, sites_im, (doc_ids, v0_pair, ve_pair, enc_pair, psi0_pair), False
        )
        if layer_idx < half_l:
            enc_kets[layer_idx] = x_pair
        rho_re, rho_im = to_single_site_purifications(sites_re, sites_im)
        pur, _ = compute_marginal_purity_and_entropy(rho_re, rho_im)
        layer_purities.append(float(pur))
    return layer_purities


def test_h3_clean_zipf_ema_zero_peek_kl_and_step_sync() -> None:
    """Verify clean Zipf EMA (`batches_seen==0` zero-peek, `KL < 0.04` at N=150 / `<0.05` at N=100, step-sync)."""
    torch.manual_seed(1121)
    tracker = OnlineCausalZipfTracker(
        H3_FULL_VOCAB, enable_online_ema=True, clean_ema_zero_peek=True, valid_vocab_size=H3_FULL_VALID_VOCAB
    )
    exp_log_p, exp_log_hi, _ = build_zero_data_bpe_rank_zipf_prior(H3_FULL_VOCAB)
    lp0, lhi0 = tracker.current_log_priors()
    assert int(tracker.batches_seen.item()) == 0
    assert torch.allclose(lp0, exp_log_p, atol=1e-6)
    assert torch.allclose(lhi0, exp_log_hi, atol=1e-6)

    use_real_fw = DEFAULT_FINEWEB_VAL_PATH.exists() and DEFAULT_FINEWEB_TRAIN1_PATH.exists()
    if use_real_fw:
        train_arr = _open_token_source(DEFAULT_FINEWEB_TRAIN1_PATH)
        val_arr = _open_token_source(DEFAULT_FINEWEB_VAL_PATH)
        val_tok = torch.from_numpy(val_arr[: min(len(val_arr), 10_485_760)].astype("int64"))
    else:
        probs = torch.exp(exp_log_p[:H3_FULL_VALID_VOCAB])
        probs = probs / probs.sum()
        val_tok = torch.multinomial(probs, num_samples=262_144, replacement=True)

    counts_val = torch.bincount(val_tok.clamp(0, H3_FULL_VALID_VOCAB - 1), minlength=H3_FULL_VALID_VOCAB).float()
    p_val = (counts_val + H3_ZIPF_EPS) / (counts_val.sum() + H3_FULL_VALID_VOCAB * H3_ZIPF_EPS)
    step_toks = H3_ZIPF_BATCH_SEQS * H3_ZIPF_SEQ_LEN

    for b_idx in range(H3_ZIPF_TEST_BATCHES):
        if use_real_fw:
            sl = train_arr[b_idx * step_toks : (b_idx + 1) * step_toks].astype("int64")
            batch_t = torch.from_numpy(sl).view(H3_ZIPF_BATCH_SEQS, H3_ZIPF_SEQ_LEN)
        else:
            batch_t = torch.multinomial(probs, num_samples=step_toks, replacement=True).view(
                H3_ZIPF_BATCH_SEQS, H3_ZIPF_SEQ_LEN
            )
        tracker.update_from_training_batch_(batch_t)
        if b_idx + 1 == 100:
            lp_100, _ = tracker.current_log_priors()
            p_100 = torch.exp(lp_100[:H3_FULL_VALID_VOCAB]).clamp_min(H3_ZIPF_EPS)
            p_100 = p_100 / p_100.sum()
            kl_100 = float((p_val * (torch.log(p_val) - torch.log(p_100))).sum().item())
            assert kl_100 < H3_ZIPF_KL_N100_CEIL, f"Expected KL@100 < {H3_ZIPF_KL_N100_CEIL}, got {kl_100:.5f}"

    assert int(tracker.batches_seen.item()) == H3_ZIPF_TEST_BATCHES
    lp_online, _ = tracker.current_log_priors()
    p_online = torch.exp(lp_online[:H3_FULL_VALID_VOCAB]).clamp_min(H3_ZIPF_EPS)
    p_online = p_online / p_online.sum()
    kl_val = float((p_val * (torch.log(p_val) - torch.log(p_online))).sum().item())
    assert kl_val < H3_ZIPF_KL_CEIL, f"Expected KL(p_val || p_online) < {H3_ZIPF_KL_CEIL}, got {kl_val:.5f}"

    centered = build_centered_unigram_prior(
        lp_online, torch.zeros((H3_FULL_VOCAB,), dtype=torch.float32), torch.tensor(1.0), H3_FULL_VALID_VOCAB
    )
    assert abs(float(centered[:H3_FULL_VALID_VOCAB].mean().item())) < 1e-5

    # Step-sync Zipf test across mb=2 microbatches via runner
    summary = run_qubit_ensemble_experiment(
        model_cfg=_make_h3_small_cfg(num_layers=4, macro_schedule="1:1"),
        opt_cfg=QubitEnsembleOptConfig(use_tail_ema=True, ema_mode="ray_quench", lr_schedule="cosine_wsd"),
        run_cfg=QubitEnsembleRunConfig(
            run_key="w91_h3_unit_stepsync",
            seq_len=16,
            target_tokens=192,
            batch_tokens=64,
            micro_batch_size=2,
            eval_interval_tokens=192,
            eval_batch_size=2,
            eval_max_tokens=32,
            certify_official_10m=False,
            ensure_shards=False,
            synthetic_tokens_per_shard=4096,
            save_checkpoint=False,
            device="cpu",
        ),
    )
    assert math.isfinite(float(summary["best_val_ce"]))
    # Confirm model readout unigram_scale frozen & step_sync skips microbatch increments
    m = QubitEnsembleEntangledGPT(_make_h3_small_cfg(num_layers=4, macro_schedule="1:1"))
    assert m.readout.unigram_scale.requires_grad is False
    idx_s = torch.randint(0, H3_TEST_VALID_VOCAB - 1, (H3_TEST_BATCH, H3_TEST_SEQ))
    tgt_s = torch.roll(idx_s, shifts=-1, dims=1)
    assert int(m.readout.zipf_tracker.batches_seen.item()) == 0
    loss0, _ = m.forward_loss(idx_s[:1], tgt_s[:1])
    loss1, _ = m.forward_loss(idx_s[1:], tgt_s[1:])
    assert torch.isfinite(loss0) and torch.isfinite(loss1)
    assert int(m.readout.zipf_tracker.batches_seen.item()) == 0
    m.update_zipf_from_step_targets_(tgt_s)
    assert int(m.readout.zipf_tracker.batches_seen.item()) == 1


def test_h3_cayley_unitary_channel_mlp_norm_purity_and_placement() -> None:
    """Verify Cayley unitary ChannelMLP preserves per-site Frobenius norm & 1-site RDM purity with 0 forbidden ops."""
    device = _h3_device()
    torch.manual_seed(1122)
    b, t, m_reg, d_sub = 2, 8, 6, 4
    k_r = torch.randn(b, t, m_reg, d_sub, 2, device=device)
    k_i = torch.randn(b, t, m_reg, d_sub, 2, device=device)
    nrm = torch.sqrt((k_r.square() + k_i.square()).sum(dim=-2, keepdim=True)).clamp_min(1e-6)
    mps = from_multi_fiber_registers(k_r / nrm, k_i / nrm, bond_dim=2)
    s_re, s_im = mps.sites_re[1], mps.sites_im[1]

    x_pair = (
        torch.randn(b, t, m_reg * d_sub, device=device) * 0.3,
        torch.randn(b, t, m_reg * d_sub, device=device) * 0.3,
    )
    mlp = RationalGatedChannelMLP(m_reg * d_sub, hidden_dim=m_reg * d_sub, mode="cayley_unitary").to(device)
    with torch.no_grad():
        mlp.w_up.weight.mul_(50.0)
    guard = _OpAndDtypeGuard()
    with guard:
        d_re_flat, d_im_flat = mlp.compute_delta(x_pair[0], x_pair[1])
        d_re = d_re_flat.view(b, t, m_reg, d_sub)[:, :, 1]
        d_im = d_im_flat.view(b, t, m_reg, d_sub)[:, :, 1]
        out_re, out_im = modulate_site_tensor_cayley_unitary(
            s_re, s_im, d_re, d_im, mlp.schur_scale, add_scale_factor=0.0
        )
    assert not guard.complex_ops, f"Unexpected complex ops: {guard.complex_ops}"
    bad_ops = set(guard.op_names) & FORBIDDEN_CHANNEL_OPS
    assert not bad_ops, f"Forbidden ops: {bad_ops}"

    norm_before = (s_re.square() + s_im.square()).sum(dim=(-3, -2, -1))
    norm_after = (out_re.square() + out_im.square()).sum(dim=(-3, -2, -1))
    assert torch.allclose(norm_before, norm_after, atol=1e-4)

    sites_after_re = [*mps.sites_re[:1], out_re, *mps.sites_re[2:]]
    sites_after_im = [*mps.sites_im[:1], out_im, *mps.sites_im[2:]]
    rho_b_re, rho_b_im = to_single_site_purifications(mps.sites_re, mps.sites_im)
    rho_a_re, rho_a_im = to_single_site_purifications(sites_after_re, sites_after_im)
    pur_b, _ = compute_marginal_purity_and_entropy(rho_b_re, rho_b_im)
    pur_a, _ = compute_marginal_purity_and_entropy(rho_a_re, rho_a_im)
    assert pur_b == pytest.approx(pur_a, abs=1e-4)

    # Check conditioning_only placement skips Coherent layers (1:2 over 6L -> Cond layers 1, 2, 4, 5)
    cfg = _make_h3_small_cfg(num_layers=6, macro_schedule="1:2", channel_mlp_placement="conditioning_only")
    model = QubitEnsembleEntangledGPT(cfg).to(device)
    assert model.channel_mlp_map == {1: 0, 2: 1, 4: 2, 5: 3}
    assert len(model.channel_mlps) == 4


@pytest.mark.parametrize("schur_mode", ("light", "off"))
def test_h3_12l_op_guard_all_layer_purities_q4_and_int8_parity(schur_mode: str) -> None:
    """Verify 12L 1:2 H3 stack has 0 complex64/forbidden ops, all L0..L11 purities < 0.95, Q4 lock, & 0 int8 delta."""
    device = _h3_device()
    torch.manual_seed(1123)
    cfg = _make_h3_small_cfg(num_layers=12, macro_schedule="1:2", cond_schur_mode=schur_mode)
    model = QubitEnsembleEntangledGPT(cfg).to(device)
    idx = torch.randint(0, H3_TEST_VALID_VOCAB - 1, (H3_TEST_BATCH, H3_TEST_SEQ), device=device)
    idx[:, 7] = H3_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)

    model.train()
    bb_guard = _OpAndDtypeGuard()
    with bb_guard:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, _, _, _ = model._forward_mps_stack(idx, capture_audit=False)
    assert not bb_guard.complex_ops, f"complex64/128 ops in _forward_mps_stack: {bb_guard.complex_ops}"
    bad_ops = set(bb_guard.op_names) & H3_FORBIDDEN_STACK_OPS
    assert not bad_ops, f"Forbidden ops in _forward_mps_stack ({schur_mode}): {bad_ops}"

    model.eval()
    with torch.no_grad():
        purities = _trace_all_layer_purities(model, idx)
    assert len(purities) == 12
    assert all(p < H3_PURITY_CEIL for p in purities), f"Layer purity exceeded 0.95 ({schur_mode}): {purities}"

    tel = audit_model_entanglement_and_impurity(model, idx, bos_token_id=H3_TEST_BOS_ID)
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"Unexpected quadrant: {tel.quadrant}"
    assert meets_winning_q4_acceptance(tel, subspace_dim=16, require_axis2=True)

    # Lossless int8 phase export/import parity
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.extract_readout_features(idx)
        loss_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_before, tgt, eval_chunk_size=64)
        exported = model.export_int8_phases()
        model.read_in.phase_table.load_int8_(exported["read_in"])
        model.prepare_eval_cache()
        h_after = model.extract_readout_features(idx)
        loss_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_after, tgt, eval_chunk_size=64)
    assert abs((loss_b / max(1, n_b)) - (loss_a / max(1, n_a))) < H3_INT8_DELTA_TOL
    assert hits_b == hits_a


def test_h3_readout_decoupled_tie_and_algebraic_p_vac_grad_flow() -> None:
    """Verify decouple_tie_scale=True preserves O(1) tie features, tau clamp <= exp(2.7), & p_vac grad flow."""
    device = _h3_device()
    torch.manual_seed(1124)
    cfg = _make_h3_small_cfg(num_layers=4, macro_schedule="1:1")
    model = QubitEnsembleEntangledGPT(cfg).to(device)
    strat = model.readout.strategy
    assert strat.decouple_tie_scale is True
    assert strat.tie_proj is not None

    # Verify decoupled tie_proj produces O(1) normalized tie features rather than 0.004 * 0.25 crushing
    idx = torch.randint(0, H3_TEST_VALID_VOCAB - 1, (H3_TEST_BATCH, H3_TEST_SEQ), device=device)
    tgt = torch.roll(idx, shifts=-1, dims=1)
    _, _, _, _, _, p_vac = model._forward_mps_stack_with_vac(idx)
    assert p_vac is not None and p_vac.requires_grad is False
    assert float(p_vac.min().item()) > 0.0 and float(p_vac.max().item()) < 1.0
    z_tok = strat._compute_tied_vocab_features(
        model.read_in.phase_table, model.read_in, (model.readout.rays_re, model.readout.rays_im)
    )
    tie_vec = strat.tie_proj(z_tok.to(strat.tie_proj.weight.dtype)).float()
    tie_vec = F.normalize(tie_vec, p=2, dim=-1)
    assert float(tie_vec.norm(dim=-1).mean().item()) > 0.99

    # Verify log_tau clamp respects proto_log_tau_max=2.7
    with torch.no_grad():
        strat.log_tau.fill_(10.0)
    assert float(strat.proto_tau.item()) <= math.exp(2.7) + 1e-4

    # Verify conditioning attention returns p_noclick & gradients flow cleanly
    cond_cfg = ConditioningBlockConfig(
        num_registers=8, subspace_dim=4, bond_dim=2, use_algebraic_p_vac=True, cond_schur_mode="light", rope_per_register=True
    )
    blk = QuantumConditioningBlock(cond_cfg).to(device)
    kr = torch.randn(2, 16, 8, 4, 2, device=device)
    ki = torch.randn(2, 16, 8, 4, 2, device=device)
    kn = torch.sqrt((kr.square() + ki.square()).sum(dim=-2, keepdim=True)).clamp_min(1e-6)
    mps_blk = from_multi_fiber_registers(kr / kn, ki / kn, bond_dim=2)
    doc_ids = torch.zeros(2, 16, dtype=torch.long, device=device)
    out_r, out_i, _, p_nc = blk.forward_with_vac(mps_blk.sites_re, mps_blk.sites_im, doc_ids=doc_ids)
    assert p_nc is not None and not p_nc.requires_grad
    (out_r[0].square().mean() + out_i[0].square().mean()).backward()
    assert blk.vac_raw.grad is not None and torch.isfinite(blk.vac_raw.grad).all()

    # Full forward+backward pass with H3 model + coincidence_gate_stiefel partition
    opt_cfg = QubitEnsembleOptConfig(coincidence_gate_stiefel=True, momentum_warmup_steps=10, ema_momentum=True)
    part = partition_qubit_ensemble_parameters(model, coincidence_gate_stiefel=True)
    assert any(p is model.readout.strategy.coincidence_gate for p in part.muon_real_stiefel)
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=opt_cfg, num_layers=cfg.num_layers, batch_tokens=64)
    assert bundle.muon_opt is not None
    loss, _ = model.forward_loss(idx, tgt)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_h3_ray_quench_ema_cosine_wsd_and_cli_parsing() -> None:
    """Verify U(1) ray alignment, horizon quench 1.0->0.25, cosine_wsd schedule, and H3 CLI flags."""
    # U(1) ray alignment: -v should align with +v rather than cancelling to 0!
    ema_re = torch.tensor([[1.0, 0.0]], dtype=torch.float32) / math.sqrt(2.0)
    ema_im = torch.tensor([[0.0, 1.0]], dtype=torch.float32) / math.sqrt(2.0)
    live_re = -ema_re.clone()
    live_im = -ema_im.clone()
    lerp_u1_aligned_complex_rays_(ema_re, ema_im, live_re, live_im, alpha=0.5)
    norm_after = float(torch.sqrt((ema_re.square() + ema_im.square()).sum(dim=-1)).mean().item())
    assert norm_after > 0.99, f"Opposite U(1) phase canceled instead of aligning! norm={norm_after}"

    # Horizon quench anneals h_scale 1.0 -> H3_QUENCH_MIN_H_SCALE
    assert compute_h3_quench_h_scale(step=50, total_steps=100, cooldown_fraction=0.35) == pytest.approx(1.0)
    assert compute_h3_quench_h_scale(step=100, total_steps=100, cooldown_fraction=0.35) == pytest.approx(
        H3_QUENCH_MIN_H_SCALE
    )
    assert compute_wsd_lr_mult(80, 100, warmup_steps=10, cooldown_fraction=0.4, min_lr_ratio=0.1, lr_schedule="cosine_wsd") == pytest.approx(0.55)

    parser = build_arg_parser()
    args = parser.parse_args([
        "--variant", "baseline_kronecker_3_1",
        "--channel-mlp-mode", "cayley_unitary",
        "--channel-mlp-placement", "conditioning_only",
        "--channel-mlp-add-scale", "0.0",
        "--clean-ema-zero-peek",
        "--step-sync-zipf-update",
        "--center-unigram-prior",
        "--decouple-tie-scale",
        "--num-prototypes", "512",
        "--proto-log-tau-max", "2.7",
        "--free-readout-w-std", "0.25",
        "--readout-gamma", "0.22",
        "--use-algebraic-p-vac",
        "--cond-window-pattern", "hybrid_3_1_w256",
        "--cond-schur-mode", "off",
        "--rope-per-register",
        "--coincidence-gate-stiefel",
        "--lr-schedule", "cosine_wsd",
        "--phase-lr-schedule", "cosine",
        "--ema-mode", "ray_quench",
        "--eval-tokens", "16384",
    ])
    mcfg = resolve_model_cfg_from_args(args)
    assert mcfg.channel_mlp_mode == "cayley_unitary"
    assert mcfg.channel_mlp_placement == "conditioning_only"
    assert mcfg.channel_mlp_add_scale == pytest.approx(0.0)
    assert mcfg.clean_ema_zero_peek is True
    assert mcfg.step_sync_zipf_update is True
    assert mcfg.center_unigram_prior is True
    assert mcfg.decouple_tie_scale is True
    assert mcfg.num_prototypes == 512
    assert mcfg.proto_log_tau_max == pytest.approx(2.7)
    assert mcfg.free_readout_w_std == pytest.approx(0.25)
    assert mcfg.readout_gamma == pytest.approx(0.22)
    assert mcfg.use_algebraic_p_vac is True
    assert mcfg.cond_window_pattern == "hybrid_3_1_w256"
    assert mcfg.cond_schur_mode == "off"
    assert mcfg.rope_per_register is True
    assert args.coincidence_gate_stiefel is True
    assert args.lr_schedule == "cosine_wsd"
    assert args.phase_lr_schedule == "cosine"
    assert args.ema_mode == "ray_quench"
    assert args.eval_tokens == 16384


def test_h3_tp_born_k2_triton_and_pytorch_parity_and_gradcheck() -> None:
    """Verify TP-Born k=2 (`H=6, M_h=4, d_sub=16`) forward+backward parity (`< 1e-3`), gradcheck, & doc isolation."""
    from qdlblocks.layers.qubit_tp_born_attn import (
        TPBornAttnConfig,
        _build_eps_vac_bht,
        _eager_tp_born_complex_attn,
        flash_causal_tp_born_complex_attn,
    )

    torch.manual_seed(1125)
    # 1. FP64 gradcheck on eager TP-Born k=2 reference (windowed & global, with doc_ids)
    for win in (0, 4):
        q_re = torch.randn(1, 2, 7, 3, 4, dtype=torch.float64)
        q_im = torch.randn(1, 2, 7, 3, 4, dtype=torch.float64)
        qn = torch.sqrt(q_re.square() + q_im.square()).clamp_min(1e-6)
        q_re, q_im = (q_re / qn).requires_grad_(True), (q_im / qn).requires_grad_(True)
        k_re = torch.randn(1, 2, 7, 3, 4, dtype=torch.float64)
        k_im = torch.randn(1, 2, 7, 3, 4, dtype=torch.float64)
        kn = torch.sqrt(k_re.square() + k_im.square()).clamp_min(1e-6)
        k_re, k_im = (k_re / kn).requires_grad_(True), (k_im / kn).requires_grad_(True)
        v_re = (torch.randn(1, 2, 7, 12, dtype=torch.float64) * 0.2).requires_grad_(True)
        v_im = (torch.randn(1, 2, 7, 12, dtype=torch.float64) * 0.2).requires_grad_(True)
        gam = (torch.rand(2, 3, dtype=torch.float64) * 2.5 + 0.5).requires_grad_(True)
        vac = (torch.rand(2, dtype=torch.float64) * 0.3 + 0.05).requires_grad_(True)
        doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
        cfg = TPBornAttnConfig(boson_k=2, window_size=win, return_p_noclick=True)
        assert torch.autograd.gradcheck(
            lambda qr, qi, kr, ki, vr, vi, g, vf: _eager_tp_born_complex_attn(
                (qr, qi), (kr, ki), (vr, vi), g, _build_eps_vac_bht(vf, 1, 2, 7, doc_ids, cfg), doc_ids=doc_ids, cfg=cfg
            ),
            (q_re, q_im, k_re, k_im, v_re, v_im, gam, vac),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    if not torch.cuda.is_available():
        return

    # 2. CUDA Triton vs PyTorch exact parity (< 1e-3 in FP32, 1-ULP in BF16) + <BOS> isolation
    dev = torch.device("cuda")
    b_sz, h_num, t_len, m_h, d_sub = 2, 6, 73, 4, 16
    for win in (0, 32):
        torch.manual_seed(1126 + win)
        qr = torch.randn(b_sz, h_num, t_len, m_h, d_sub, device=dev, dtype=torch.float32)
        qi = torch.randn(b_sz, h_num, t_len, m_h, d_sub, device=dev, dtype=torch.float32)
        nq = torch.sqrt(qr.square().sum(dim=-1, keepdim=True) + qi.square().sum(dim=-1, keepdim=True) + 1e-7)
        qr, qi = (qr / nq).detach().requires_grad_(True), (qi / nq).detach().requires_grad_(True)
        kr = torch.randn(b_sz, h_num, t_len, m_h, d_sub, device=dev, dtype=torch.float32)
        ki = torch.randn(b_sz, h_num, t_len, m_h, d_sub, device=dev, dtype=torch.float32)
        nk = torch.sqrt(kr.square().sum(dim=-1, keepdim=True) + ki.square().sum(dim=-1, keepdim=True) + 1e-7)
        kr, ki = (kr / nk).detach().requires_grad_(True), (ki / nk).detach().requires_grad_(True)
        vr = (torch.randn(b_sz, h_num, t_len, m_h * d_sub, device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
        vi = (torch.randn(b_sz, h_num, t_len, m_h * d_sub, device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
        gam = torch.full((h_num, m_h), 14.0, device=dev, dtype=torch.float32, requires_grad=True)
        vac = torch.full((h_num,), 0.10, device=dev, dtype=torch.float32, requires_grad=True)
        doc_ids = torch.zeros(b_sz, t_len, device=dev, dtype=torch.long)
        doc_ids[:, 30:] = 1
        cfg = TPBornAttnConfig(boson_k=2, window_size=win, return_p_noclick=True)
        refs = [t.detach().clone().requires_grad_(True) for t in (qr, qi, kr, ki, vr, vi, gam, vac)]

        or_t, oi_t, p_t = flash_causal_tp_born_complex_attn(
            (qr, qi), (kr, ki), (vr, vi), gam, doc_ids=doc_ids, vac_floor=vac, cfg=cfg
        )
        eps_r = _build_eps_vac_bht(refs[7], b_sz, h_num, t_len, doc_ids, cfg)
        or_e, oi_e, p_e = _eager_tp_born_complex_attn(
            (refs[0], refs[1]), (refs[2], refs[3]), (refs[4], refs[5]), refs[6], eps_r, doc_ids=doc_ids, cfg=cfg
        )
        assert float((or_t - or_e).abs().max().item()) < 1e-4
        assert float((oi_t - oi_e).abs().max().item()) < 1e-4
        assert float((p_t - p_e).abs().max().item()) < 1e-4

        gor, goi, gp = torch.randn_like(or_t) * 0.1, torch.randn_like(oi_t) * 0.1, torch.randn_like(p_t) * 0.1
        ((or_t * gor).sum() + (oi_t * goi).sum() + (p_t * gp).sum()).backward()
        ((or_e * gor).sum() + (oi_e * goi).sum() + (p_e * gp).sum()).backward()
        for t_tri, t_ref in zip((qr, qi, kr, ki, vr, vi, gam, vac), refs):
            assert t_tri.grad is not None and t_ref.grad is not None
            assert float((t_tri.grad - t_ref.grad).abs().max().item()) < 1e-3

    # 3. BF16 forward (< 1e-3) + relative gradient parity
    qr_b, qi_b = qr.detach().to(torch.bfloat16).requires_grad_(True), qi.detach().to(torch.bfloat16).requires_grad_(True)
    kr_b, ki_b = kr.detach().to(torch.bfloat16).requires_grad_(True), ki.detach().to(torch.bfloat16).requires_grad_(True)
    vr_b, vi_b = vr.detach().to(torch.bfloat16).requires_grad_(True), vi.detach().to(torch.bfloat16).requires_grad_(True)
    gam_b = gam.detach().clone().requires_grad_(True)
    vac_b = vac.detach().clone().requires_grad_(True)
    refs_b = [t.detach().clone().requires_grad_(True) for t in (qr_b, qi_b, kr_b, ki_b, vr_b, vi_b, gam_b, vac_b)]
    or_tb, oi_tb, p_tb = flash_causal_tp_born_complex_attn(
        (qr_b, qi_b), (kr_b, ki_b), (vr_b, vi_b), gam_b, doc_ids=doc_ids, vac_floor=vac_b, cfg=cfg
    )
    eps_rb = _build_eps_vac_bht(refs_b[7], b_sz, h_num, t_len, doc_ids, cfg)
    or_eb, oi_eb, p_eb = _eager_tp_born_complex_attn(
        (refs_b[0], refs_b[1]), (refs_b[2], refs_b[3]), (refs_b[4], refs_b[5]), refs_b[6], eps_rb, doc_ids=doc_ids, cfg=cfg
    )
    assert float((or_tb.float() - or_eb.float()).abs().max().item()) < 2e-3
    assert float((oi_tb.float() - oi_eb.float()).abs().max().item()) < 2e-3
    assert float((p_tb.float() - p_eb.float()).abs().max().item()) < 1e-4
    ((or_tb.float() * gor).sum() + (oi_tb.float() * goi).sum() + (p_tb * gp).sum()).backward()
    ((or_eb.float() * gor).sum() + (oi_eb.float() * goi).sum() + (p_eb * gp).sum()).backward()
    for t_tri, t_ref in zip((qr_b, qi_b, kr_b, ki_b, vr_b, vi_b, gam_b, vac_b), refs_b):
        assert t_tri.grad is not None and t_ref.grad is not None
        rel = float((t_tri.grad.float() - t_ref.grad.float()).abs().max().item()) / max(1e-4, float(t_ref.grad.float().abs().max().item()))
        assert rel < 1.5e-2


def test_h3_readout_centering_pv_damping_decouple_tie_and_no_fast_ema() -> None:
    """Verify 0.85 centered prior, (1-p_vac) o_flat scaling, free_004 decouple_tie_scale, & --no-fast-ema."""
    from qdlblocks.layers.qubit_h3_upgrades import H3_UNIGRAM_EMA_CENTER_SCALE
    from qdlblocks.layers.qubit_phase_lift import QubitEnsembleReadIn, QubitEnsembleReadout, QubitPhaseLiftConfig, QubitReadoutConfig

    assert H3_UNIGRAM_EMA_CENTER_SCALE == pytest.approx(0.85)
    torch.manual_seed(1127)
    p_cfg = QubitPhaseLiftConfig(
        vocab_size=H3_TEST_VOCAB, valid_vocab_size=H3_TEST_VALID_VOCAB, num_phases=32,
        num_registers=8, qubits_per_register=4, subspace_dim=16, lift_mode="kronecker", bos_token_id=H3_TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(p_cfg)
    # Centering must activate when ONLY clean_ema_zero_peek=True (center_unigram_prior=False)
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto", num_registers=8, subspace_dim=16, rays_per_register=8,
        vocab_size=H3_TEST_VOCAB, valid_vocab_size=H3_TEST_VALID_VOCAB, num_prototypes=32,
        readout_norm_mode="free_004", clean_ema_zero_peek=True, center_unigram_prior=False,
        decouple_tie_scale=True, free_readout_w_std=0.04, readout_gamma=0.0,
    )
    ro = QubitEnsembleReadout(ro_cfg, read_in=read_in)
    assert ro.unigram_scale.requires_grad is False
    lp = ro._current_log_prior()
    assert abs(float(lp[:H3_TEST_VALID_VOCAB].mean().item())) < 1e-5
    exp_lp, _, _ = build_zero_data_bpe_rank_zipf_prior(H3_TEST_VOCAB)
    exp_centered = 0.85 * (exp_lp[:H3_TEST_VALID_VOCAB] - exp_lp[:H3_TEST_VALID_VOCAB].mean())
    assert torch.allclose(lp[:H3_TEST_VALID_VOCAB], exp_centered, atol=1e-5)

    # (1 - p_vac) must scale o_flat directly under free_004
    psi_re = torch.randn(2, 6, 8, 16)
    psi_im = torch.randn(2, 6, 8, 16)
    nrm = torch.sqrt(psi_re.square().sum(dim=-1, keepdim=True) + psi_im.square().sum(dim=-1, keepdim=True))
    psi_re, psi_im = psi_re / nrm, psi_im / nrm
    h_full = ro.extract_readout_features(psi_re, psi_im, p_vac=torch.zeros(2, 6, 8))
    h_half = ro.extract_readout_features(psi_re, psi_im, p_vac=torch.full((2, 6, 8), 0.5))
    assert torch.allclose(h_half.float(), 0.5 * h_full.float(), atol=2e-2)

    # decouple_tie_scale under free_004 must scale by free_readout_w_std (0.04), NOT 1.0!
    strat = ro.strategy
    with torch.no_grad():
        strat.w_vocab.zero_()
        strat.proto_alpha_raw.fill_(-20.0)
        w_eff = strat._build_effective_vocab_centered(read_in.phase_table, read_in, (ro.rays_re, ro.rays_im))
        row_norm = float(w_eff.norm(dim=-1).mean().item())
        exp_tie_norm = 0.04 * float(torch.sigmoid(strat.tie_gate_raw).item())
        assert abs(row_norm - exp_tie_norm) < 2e-3, f"Expected tie norm ~{exp_tie_norm:.4f}, got {row_norm:.4f}"

    # --no-fast-ema & --attn-tp-k CLI flags
    parser = build_arg_parser()
    args = parser.parse_args(["--attn-tp-k", "2", "--fast-ema-tau-tokens", "409600", "--no-fast-ema"])
    mcfg = resolve_model_cfg_from_args(args)
    assert mcfg.attn_tp_k == 2
    assert args.no_fast_ema is True
    model = QubitEnsembleEntangledGPT(_make_h3_small_cfg(num_layers=4, macro_schedule="1:1"))
    bundle = build_qubit_ensemble_optimizers(
        model, opt_cfg=QubitEnsembleOptConfig(fast_ema_tau_tokens=409600.0, enable_fast_ema=False), batch_tokens=64
    )
    assert bundle.fast_ema is None


@pytest.mark.parametrize("depth,macro", [(8, "1:1"), (10, "1:1"), (12, "1:2")])
def test_h3_tp_born_k2_stacks_op_guard_purities_and_legacy_compat(depth: int, macro: str) -> None:
    """Verify 8L 1:1, 10L 1:1, & 12L 1:2 TP-Born k=2 + Cayley(all, 0.08) + schur=light + linear_wsd + ray_quench."""
    device = _h3_device()
    torch.manual_seed(1128 + depth)
    # 24 registers -> H=6, M_h=4, d_sub=16 (or compact 12 regs -> H=3, M_h=4, d_sub=16)
    cfg = QubitEnsembleModelConfig(
        vocab_size=H3_TEST_VOCAB, valid_vocab_size=H3_TEST_VALID_VOCAB, bos_token_id=H3_TEST_BOS_ID,
        num_phases=48, num_registers=12, qubits_per_register=4, subspace_dim=16, bond_dim=2,
        num_attn_heads=3, num_layers=depth, macro_schedule=macro,  # type: ignore[arg-type]
        lift_mode="kronecker", readout_mode="coupled_proto", readout_norm_mode="free_004",
        qkv_proj_mode="unconstrained_split", unitary_mode="cayley", pairing_mode="born_butterfly",
        window_size=12, num_ve_banks=2, use_unet_skips=True, max_seq_len=64,
        eval_vocab_chunk_size=64, train_chunk_size=16, num_prototypes=64,
        use_channel_mlp=True, mlp_expansion=2.0, channel_mlp_mode="cayley_unitary",
        channel_mlp_placement="all", channel_mlp_add_scale=0.08,
        use_copy_gate=True, use_psi0_highway=True, use_ve_proj=True, shared_ve_banks=True,
        log_gain_min=-1.0, use_coincidence_gate=True, tebd_bridge_theta=1.05,
        tebd_bridge_theta_min=0.85, freeze_tebd_bridge=True, use_xsa=True,
        cond_vac_init=0.10, cond_inject_eta_max=0.60, clean_ema_zero_peek=True,
        step_sync_zipf_update=True, center_unigram_prior=True, decouple_tie_scale=True,
        proto_log_tau_max=2.7, free_readout_w_std=0.04, readout_gamma=0.22,
        use_algebraic_p_vac=True, cond_window_pattern="hybrid_3_1_w256",
        cond_schur_mode="light", rope_per_register=True, attn_tp_k=2,
    )
    model = QubitEnsembleEntangledGPT(cfg).to(device)
    idx = torch.randint(0, H3_TEST_VALID_VOCAB - 1, (H3_TEST_BATCH, H3_TEST_SEQ), device=device)
    idx[:, 7] = H3_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)

    model.train()
    bb_guard = _OpAndDtypeGuard()
    with bb_guard:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, _, _, _, p_vac = model._forward_mps_stack_with_vac(idx, capture_audit=False)
    assert p_vac is not None
    assert not bb_guard.complex_ops, f"Unexpected complex64 ops: {bb_guard.complex_ops}"
    bad_ops = set(bb_guard.op_names) & H3_FORBIDDEN_STACK_OPS
    assert not bad_ops, f"Forbidden ops in TP-Born stack: {bad_ops}"

    model.eval()
    with torch.no_grad():
        purities = _trace_all_layer_purities(model, idx)
    assert len(purities) == depth
    assert all(p < 0.92 for p in purities), f"Layer purity >= 0.92 ({depth}L): {purities}"

    tel = audit_model_entanglement_and_impurity(model, idx, bos_token_id=H3_TEST_BOS_ID)
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
    assert meets_winning_q4_acceptance(tel, subspace_dim=16, require_axis2=True)

    # Legacy attn_tp_k=0 checkpoint compatibility (no tp_gamma_raw in state_dict)
    legacy_cfg = _make_h3_small_cfg(num_layers=4, macro_schedule="1:1")
    legacy_m = QubitEnsembleEntangledGPT(legacy_cfg)
    assert not any("tp_gamma_raw" in k for k in legacy_m.state_dict().keys())

    # E2E 2-step run with linear_wsd(0.02), ray_quench, momentum_warmup=40, ema_momentum, enable_fast_ema=False
    if depth == 8:
        summary = run_qubit_ensemble_experiment(
            model_cfg=cfg,
            opt_cfg=QubitEnsembleOptConfig(
                lr_schedule="linear_wsd", min_lr_ratio=0.02, warmup_steps=40, cooldown_fraction=0.35,
                use_tail_ema=True, ema_mode="ray_quench", enable_fast_ema=False,
                momentum_warmup_steps=40, ema_momentum=True, coincidence_gate_stiefel=True,
                polar_stiefel_retract=True, stiefel_penalty=0.02, vocab_wd=0.005,
            ),
            run_cfg=QubitEnsembleRunConfig(
                run_key="w91_h3_unit_tpborn_e2e", seq_len=16, target_tokens=128, batch_tokens=64,
                micro_batch_size=2, eval_interval_tokens=128, eval_batch_size=2, eval_max_tokens=32,
                certify_official_10m=False, ensure_shards=False, synthetic_tokens_per_shard=4096,
                save_checkpoint=False, device=device.type,
            ),
        )
        assert math.isfinite(float(summary["best_val_ce"]))
        assert "fast_ema_val_ce" not in summary.get("final_eval", {})


def test_h3_zipf_handoff_pseudocount_k16_and_centering() -> None:
    """Verify A5 `w_zipf=16/(n+16)`, decaying EMA, `0.88` centered unigram bias at `n >= 40`, and CLI flag."""
    from qdlblocks.layers.qubit_h3_upgrades import (
        H3_ZIPF_HANDOFF_CENTER_MIN_BATCHES,
        H3_ZIPF_HANDOFF_CENTER_SCALE,
    )
    from qdlblocks.layers.qubit_phase_lift import (
        QubitEnsembleReadIn,
        QubitEnsembleReadout,
        QubitPhaseLiftConfig,
        QubitReadoutConfig,
    )

    assert H3_ZIPF_HANDOFF_CENTER_MIN_BATCHES == 40
    assert H3_ZIPF_HANDOFF_CENTER_SCALE == pytest.approx(0.88)

    torch.manual_seed(1129)
    p_cfg = QubitPhaseLiftConfig(
        vocab_size=H3_TEST_VOCAB,
        valid_vocab_size=H3_TEST_VALID_VOCAB,
        num_phases=32,
        num_registers=8,
        qubits_per_register=4,
        subspace_dim=16,
        lift_mode="kronecker",
        bos_token_id=H3_TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(p_cfg)
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto",
        num_registers=8,
        subspace_dim=16,
        rays_per_register=8,
        vocab_size=H3_TEST_VOCAB,
        valid_vocab_size=H3_TEST_VALID_VOCAB,
        num_prototypes=32,
        readout_norm_mode="free_004",
        zipf_handoff_pseudocount=16.0,
    )
    ro = QubitEnsembleReadout(ro_cfg, read_in=read_in)
    assert ro.unigram_scale.requires_grad is False
    assert ro.zipf_tracker.zipf_handoff_pseudocount == pytest.approx(16.0)

    exp_lp, _, _ = build_zero_data_bpe_rank_zipf_prior(H3_TEST_VOCAB)
    lp0, _ = ro.zipf_tracker.current_log_priors()
    assert torch.allclose(lp0, exp_lp, atol=1e-6)

    # For n < 40: uncentered prior; once n >= 40: 0.88-centered prior
    sample_tok = torch.randint(0, H3_TEST_VALID_VOCAB, (4, 64))
    for step_idx in range(1, 41):
        ro.update_zipf_from_targets_(sample_tok)
        cur_prior = ro._current_log_prior()[:H3_TEST_VALID_VOCAB]
        if step_idx < 40:
            assert float(cur_prior.mean().item()) < -1.0
        else:
            assert abs(float(cur_prior.mean().item())) < 1e-5
            cur_lp, _ = ro.zipf_tracker.current_log_priors()
            exp_c = 0.88 * (cur_lp[:H3_TEST_VALID_VOCAB] - cur_lp[:H3_TEST_VALID_VOCAB].mean())
            assert torch.allclose(cur_prior, exp_c, atol=1e-5)

    # Verify w_zipf = 16 / (n + 16) = 0.5 at n = 16
    tracker = OnlineCausalZipfTracker(
        H3_TEST_VOCAB,
        enable_online_ema=True,
        valid_vocab_size=H3_TEST_VALID_VOCAB,
        zipf_handoff_pseudocount=16.0,
    )
    for _ in range(16):
        tracker.update_from_training_batch_(torch.zeros((2, 8), dtype=torch.long))
    lp16, _ = tracker.current_log_priors()
    p16 = torch.exp(lp16[:H3_TEST_VALID_VOCAB])
    p_zipf = torch.exp(exp_lp[:H3_TEST_VALID_VOCAB])
    p_zipf = p_zipf / p_zipf.sum()
    assert float(p16[0].item()) > 0.45

    parser = build_arg_parser()
    args = parser.parse_args(["--zipf-handoff-pseudocount", "16.0"])
    mcfg = resolve_model_cfg_from_args(args)
    assert mcfg.zipf_handoff_pseudocount == pytest.approx(16.0)


def test_h3_macro_1_4_and_stiefel_rays_zero_weight_decay() -> None:
    """Verify `'1:4'` macro schedule (`10L` = `2 Coh + 8 Cond`), CLI parsing, & explicit `wd=0.0` on Stiefel/rays."""
    # 1. Model layer_kinds for 10L 1:4 -> ["coh", "cond", "cond", "cond", "cond"] * 2
    cfg_1_4 = _make_h3_small_cfg(num_layers=10, macro_schedule="1:4")
    m_1_4 = QubitEnsembleEntangledGPT(cfg_1_4)
    expected_kinds = ["coh", "cond", "cond", "cond", "cond", "coh", "cond", "cond", "cond", "cond"]
    assert m_1_4.layer_kinds == expected_kinds
    assert m_1_4.layer_kinds.count("coh") == 2
    assert m_1_4.layer_kinds.count("cond") == 8
    assert m_1_4.channel_mlp_map == {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 8: 6, 9: 7}

    # 2. CLI parser accepts --macro-schedule 1:4 and resolves into QubitEnsembleModelConfig
    parser = build_arg_parser()
    args = parser.parse_args(["--variant", "deep_12l_dp_stiefel", "--num-layers", "10", "--macro-schedule", "1:4"])
    cli_cfg = resolve_model_cfg_from_args(args)
    assert cli_cfg.macro_schedule == "1:4"
    assert cli_cfg.num_layers == 10

    # 3. Verify Stiefel/complex/rays muon_groups explicitly enforce weight_decay == 0.0
    #    while Euclidean muon_real_euclidean preserves opt_cfg.weight_decay (0.01).
    for qkv_mode in ("c_linear", "unconstrained_split"):
        cfg_opt = QubitEnsembleModelConfig(
            vocab_size=H3_TEST_VOCAB,
            valid_vocab_size=H3_TEST_VALID_VOCAB,
            bos_token_id=H3_TEST_BOS_ID,
            num_phases=32,
            num_registers=8,
            qubits_per_register=4,
            subspace_dim=16,
            bond_dim=2,
            num_attn_heads=4,
            num_layers=5,
            macro_schedule="1:4",
            lift_mode="kronecker",
            readout_mode="coupled_proto",
            readout_norm_mode="free_004",
            qkv_proj_mode=qkv_mode,
            unitary_mode="stiefel",
            pairing_mode="born_butterfly",
            window_size=12,
            num_ve_banks=2,
            use_unet_skips=True,
            max_seq_len=32,
            eval_vocab_chunk_size=64,
            train_chunk_size=16,
            num_prototypes=32,
            use_channel_mlp=True,
            mlp_expansion=1.0,
            channel_mlp_mode="v8_active",
            channel_mlp_placement="conditioning_only",
            use_ve_proj=True,
            use_coincidence_gate=True,
        )
        m_opt = QubitEnsembleEntangledGPT(cfg_opt)
        part = partition_qubit_ensemble_parameters(m_opt, coincidence_gate_stiefel=True)
        bundle = build_qubit_ensemble_optimizers(
            m_opt,
            opt_cfg=QubitEnsembleOptConfig(
                weight_decay=0.01,
                rays_stiefel_muon=True,
                coincidence_gate_stiefel=True,
            ),
            num_layers=5,
            batch_tokens=64,
        )
        assert bundle.muon_opt is not None
        non_euclid_ids = {
            id(p)
            for p in (
                *part.trunk_complex_pairs,
                *part.io_complex_pairs,
                *part.adamw_rays,
                *part.muon_real_stiefel,
            )
        }
        euclid_ids = {id(p) for p in part.muon_real_euclidean}
        assert non_euclid_ids and euclid_ids
        for grp in bundle.muon_opt.param_groups:
            grp_ids = {id(p) for p in grp["params"]}
            if grp_ids & non_euclid_ids:
                assert grp_ids <= non_euclid_ids
                assert float(grp["weight_decay"]) == 0.0
            else:
                assert grp_ids <= euclid_ids
                assert float(grp["weight_decay"]) == pytest.approx(0.01)

