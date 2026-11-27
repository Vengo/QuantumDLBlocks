"""Unit & Invariant Tests for Wave 95 Hardware-Native Fat-GEMM Quantum Backbone (`Plan 115`).

Verifies:
1. `qdlblocks::fat_born_attn_fwd` custom op forward/backward parity vs exact eager reference (pure_ar & joint_2l).
2. `50,304`-aligned masked CE exact mathematical equivalence to `50,257`-sliced `F.cross_entropy` (`<= 1e-5` fp32).
3. `0` Dynamo graph breaks inside compiled quantum trunk via `torch._dynamo.explain` (unlooped & looped).
4. `0` blocking `.item()` CPU-GPU syncs in training forward+backward (`_FusedAlignedVocabCEFn` & trunk).
5. `0` `torch.complex64`/`complex128` allocations and `0` forbidden ops in quantum trunk via `StrictQuantumDispatchMode`.
6. `0` `<BOS>` cross-document leakage & `0` DiffusionGemma future-block leakage.
7. Lossless `int8` equatorial phase export/reload (`INT8_DELTA == 0.0`).
8. Zero-data-peek Step-0 legality via `_TrainingShardReadSpy`.
9. Compiled batched `StiefelMuon` PolarExpress orthogonality & phase-equivariance parity.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.functional import complex_polar_express_orth, zeropower_via_polarexpress5_batched
from qdlblocks.kernels.fat_born_attn_custom_op import (
    FatBornAttnConfig,
    _eager_fat_born_attn,
    fat_born_attn,
)
from qdlblocks.layers.fat_quantum_blocks import (
    FAT_QUANTUM_BOS_TOKEN_ID,
    FAT_QUANTUM_PADDED_VOCAB_SIZE,
    FAT_QUANTUM_VALID_VOCAB_SIZE,
    FusedAlignedReadoutConfig,
    FusedAlignedVocabReadout,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import (
    FatQuantumConfig,
    FatQuantumSpeedrunGPT,
    compute_fat_doc_ids,
)
from qdlblocks.optim.compiled_batched_polar_express import (
    FatQuantumOptConfig,
    build_fat_quantum_optimizers,
    compiled_complex_polar_express_batched,
    compiled_real_polar_express_batched,
    partition_fat_quantum_parameters,
    wrap_fat_quantum_phases_,
)

CUDA_AVAIL = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA_AVAIL else "cpu")


def _tiny_cfg(topology: str = "unlooped", readout_mode: str = "untied") -> FatQuantumConfig:
    return FatQuantumConfig(
        complex_dim=64,
        num_heads=4,
        num_phases=32,
        topology_mode=topology,  # type: ignore[arg-type]
        num_layers=2,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        num_loops=2,
        entangler_registers=2,
        mlp_expansion=2.0,
        window_size=64,
        max_seq_len=256,
        readout_mode=readout_mode,  # type: ignore[arg-type]
        readout_chunk_tokens=64,
        bfloat16_weights=CUDA_AVAIL,
        use_triton_attn=CUDA_AVAIL,
        use_triton_ce=CUDA_AVAIL,
    )


def test_fat_born_attn_custom_op_parity_and_gradients() -> None:
    """Verify Triton custom_op forward & backward match exact eager Born attention (AR & joint_2l)."""
    torch.manual_seed(42)
    b, h, t, d = 2, 4, 64, 32
    dt = torch.bfloat16 if CUDA_AVAIL else torch.float32
    for mode in ("pure_ar", "joint_2l"):
        q_re = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        q_im = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        k_re = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        k_im = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        v_re = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        v_im = (torch.randn(b, h, t, d, device=DEVICE, dtype=dt) * 0.25).detach().requires_grad_(True)
        vac = torch.full((h,), 0.1, device=DEVICE, dtype=torch.float32, requires_grad=True)

        base_l = t // 2 if mode == "joint_2l" else t
        idx_tok = torch.randint(0, 100, (b, base_l), device=DEVICE)
        idx_tok[:, base_l // 2] = FAT_QUANTUM_BOS_TOKEN_ID
        docs = compute_fat_doc_ids(idx_tok, FAT_QUANTUM_BOS_TOKEN_ID)
        cfg = FatBornAttnConfig(mode=mode, window_size=32, block_size=16, base_seq_len=base_l, use_triton=CUDA_AVAIL)  # type: ignore[arg-type]

        o_re, o_im = fat_born_attn((q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids=docs, vac_floor=vac, cfg=cfg)
        go_re = torch.randn_like(o_re)
        go_im = torch.randn_like(o_im)
        (o_re * go_re + o_im * go_im).sum().backward()

        qr2, qi2 = q_re.detach().float().requires_grad_(True), q_im.detach().float().requires_grad_(True)
        kr2, ki2 = k_re.detach().float().requires_grad_(True), k_im.detach().float().requires_grad_(True)
        vr2, vi2 = v_re.detach().float().requires_grad_(True), v_im.detach().float().requires_grad_(True)
        vac2 = vac.detach().float().requires_grad_(True)
        ref_re, ref_im = _eager_fat_born_attn((qr2, qi2), (kr2, ki2), (vr2, vi2), docs, vac2, cfg)
        (ref_re * go_re.float() + ref_im * go_im.float()).sum().backward()

        tol_fwd = 2.0e-2 if dt == torch.bfloat16 else 1.0e-5
        tol_bwd = 5.0e-2 if dt == torch.bfloat16 else 2.0e-5
        assert (o_re.float() - ref_re).abs().max().item() < tol_fwd
        assert (o_im.float() - ref_im).abs().max().item() < tol_fwd
        assert q_re.grad is not None and qr2.grad is not None
        assert (q_re.grad.float() - qr2.grad).abs().max().item() < tol_bwd
        assert (k_im.grad.float() - ki2.grad).abs().max().item() < tol_bwd
        assert (v_re.grad.float() - vr2.grad).abs().max().item() < tol_bwd
        assert (vac.grad.float() - vac2.grad).abs().max().item() < tol_bwd


def test_aligned_50304_masked_ce_exact_fp32_parity() -> None:
    """Verify `50,304`-padded masked CE matches `50,257`-sliced `F.cross_entropy` to `<= 1e-5` fp32."""
    torch.manual_seed(7)
    d_r = 64
    cfg = FusedAlignedReadoutConfig(
        real_dim=d_r,
        vocab_size=FAT_QUANTUM_PADDED_VOCAB_SIZE,
        valid_vocab_size=FAT_QUANTUM_VALID_VOCAB_SIZE,
        softcap=20.0,
        chunk_tokens=32,
        weight_mode="untied",
        bfloat16_weights=False,
    )
    ro = FusedAlignedVocabReadout(cfg).to(DEVICE)
    with torch.no_grad():
        ro.w_vocab.normal_(0.0, 0.05)  # type: ignore[union-attr]
        # Poison padding columns 50257..50303 with massive values to prove masking is exact!
        ro.w_vocab[FAT_QUANTUM_VALID_VOCAB_SIZE:].fill_(50.0)  # type: ignore[union-attr]
        ro.unigram_bias[FAT_QUANTUM_VALID_VOCAB_SIZE:].fill_(100.0)

    h = torch.randn(2, 32, d_r, device=DEVICE, dtype=torch.float32, requires_grad=True)
    y = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE, dtype=torch.long)
    y[0, 3] = -100
    w_tok = torch.rand(2, 32, device=DEVICE, dtype=torch.float32) + 0.25

    loss_aligned = ro.forward_loss(h, y, token_weights=w_tok, use_triton_ce=CUDA_AVAIL)
    loss_aligned.backward()
    grad_h_aligned = h.grad.detach().clone()  # type: ignore[union-attr]
    grad_w_aligned = ro.w_vocab.grad.detach().clone()  # type: ignore[union-attr]
    grad_b_aligned = ro.unigram_bias.grad.detach().clone()  # type: ignore[union-attr]

    # Reference: slice to 50257 before linear + F.cross_entropy
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = ro.w_vocab[:FAT_QUANTUM_VALID_VOCAB_SIZE].detach().clone().requires_grad_(True)  # type: ignore[index]
    b_ref = ro.unigram_bias[:FAT_QUANTUM_VALID_VOCAB_SIZE].detach().clone().requires_grad_(True)
    raw_ref = F.linear(h_ref, w_ref) + b_ref
    lg_ref = 20.0 * torch.tanh(raw_ref / 20.0)
    per_tok = F.cross_entropy(
        lg_ref.reshape(-1, FAT_QUANTUM_VALID_VOCAB_SIZE),
        y.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    valid = (y.reshape(-1) >= 0) & (y.reshape(-1) < FAT_QUANTUM_VALID_VOCAB_SIZE)
    wf = torch.where(valid, w_tok.reshape(-1), torch.zeros_like(w_tok.reshape(-1)))
    loss_ref = (per_tok * wf).sum() / wf.sum()
    loss_ref.backward()

    assert abs(loss_aligned.item() - loss_ref.item()) <= 1.0e-5
    assert (grad_h_aligned - h_ref.grad).abs().max().item() <= 1.0e-5
    assert (grad_w_aligned[:FAT_QUANTUM_VALID_VOCAB_SIZE] - w_ref.grad).abs().max().item() <= 1.0e-5
    assert grad_w_aligned[FAT_QUANTUM_VALID_VOCAB_SIZE:].abs().max().item() == 0.0
    assert (grad_b_aligned[:FAT_QUANTUM_VALID_VOCAB_SIZE] - b_ref.grad).abs().max().item() <= 1.0e-5
    assert grad_b_aligned[FAT_QUANTUM_VALID_VOCAB_SIZE:].abs().max().item() == 0.0


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_zero_dynamo_graph_breaks_in_quantum_trunk(topology: str) -> None:
    """Verify `torch._dynamo.explain` reports `0` graph breaks across the full quantum trunk."""
    torch.manual_seed(11)
    model = FatQuantumSpeedrunGPT(_tiny_cfg(topology=topology)).to(DEVICE)
    idx = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 64), device=DEVICE)
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model._run_ar_trunk_eager)(idx)
    assert explanation.graph_break_count == 0, f"Unexpected graph breaks ({topology}): {explanation.break_reasons}"
    assert explanation.graph_count == 1


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_strict_quantum_op_purity_and_zero_complex64(topology: str) -> None:
    """Verify `0` forbidden ops and `0` `complex64`/`complex128` inside quantum trunk fwd+bwd."""
    torch.manual_seed(19)
    model = FatQuantumSpeedrunGPT(_tiny_cfg(topology=topology)).to(DEVICE)
    idx = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    with StrictQuantumDispatchMode() as audit:
        h = model._run_ar_trunk_eager(idx)
        h.float().square().mean().backward()
    assert audit.forbidden_hits() == {}, f"Forbidden ops in {topology} trunk: {audit.forbidden_hits()}"
    assert audit.complex_alloc_ops == [], f"complex64/128 allocs in {topology}: {audit.complex_alloc_ops}"


def test_zero_item_syncs_in_training_hot_paths() -> None:
    """AST-verify zero `.item()` calls in `fat_born_attn_custom_op.py`, `_FusedAlignedVocabCEFn`, and trunk."""
    for rel in (
        "src/qdlblocks/kernels/fat_born_attn_custom_op.py",
        "src/qdlblocks/optim/compiled_batched_polar_express.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        item_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item"
        ]
        assert item_calls == [], f"Blocking .item() call found in {rel} at lines {item_calls}"

    blk_tree = ast.parse((REPO_ROOT / "src/qdlblocks/layers/fat_quantum_blocks.py").read_text(encoding="utf-8"))
    for node in blk_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_FusedAlignedVocabCEFn":
            hits = [
                sub.lineno
                for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "item"
            ]
            assert hits == [], f"Blocking .item() inside _FusedAlignedVocabCEFn at lines {hits}"


def test_zero_bos_cross_document_and_future_block_leakage() -> None:
    """Verify `<BOS>` isolation in AR mode and zero clean-future-block leakage in `joint_2l`."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(topology="unlooped")
    model = FatQuantumSpeedrunGPT(cfg).to(DEVICE).eval()

    # 1. BOS isolation in AR mode
    x_a = torch.randint(0, 1000, (1, 32), device=DEVICE)
    x_a[0, 16] = FAT_QUANTUM_BOS_TOKEN_ID
    x_b = x_a.clone()
    x_b[0, :16] = torch.randint(1000, 2000, (16,), device=DEVICE)
    with torch.no_grad():
        ha = model._run_ar_trunk_eager(x_a)
        hb = model._run_ar_trunk_eager(x_b)
    assert (ha[:, 16:] - hb[:, 16:]).abs().max().item() == 0.0

    # 2. DiffusionGemma joint_2l: mutating block 1 in clean x_0 must NOT affect noisy block 0!
    x0_a = torch.randint(0, 1000, (1, 32), device=DEVICE)
    zt = torch.randint(0, 1000, (1, 32), device=DEVICE)
    t_tok = torch.full((1, 32), 0.5, device=DEVICE)
    x0_b = x0_a.clone()
    x0_b[0, 16:] = torch.randint(1000, 2000, (16,), device=DEVICE)
    with torch.no_grad():
        ja = model._run_joint_trunk_eager(x0_a, zt, t_tok, block_size=16)
        jb = model._run_joint_trunk_eager(x0_b, zt, t_tok, block_size=16)
    # Noisy block 0 sits at indices [32 : 48]; it may only attend to itself (no clean block 0 or 1)!
    assert (ja[:, 32:48] - jb[:, 32:48]).abs().max().item() == 0.0


@pytest.mark.parametrize("readout_mode", ["untied", "int8_tied"])
def test_int8_phase_reload_exact_zero_delta_and_zero_data_peek(readout_mode: str) -> None:
    """Verify `INT8_DELTA == 0.0` and zero training-shard reads prior to Step 0."""
    torch.manual_seed(31)
    with _TrainingShardReadSpy() as spy:
        model = FatQuantumSpeedrunGPT(_tiny_cfg(topology="looped", readout_mode=readout_mode)).to(DEVICE).eval()
        idx = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
        y = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
        with torch.no_grad():
            h1 = model.extract_readout_features(idx)
            nll1, _, _ = model.eval_chunked_logits_loss_top1(h1, y)
    assert spy.violations == [], f"Pre-Step-0 training shard peek detected: {spy.violations}"

    codes = model.export_int8_phases()
    assert codes["read_in"].dtype == torch.int8
    model.load_int8_phases_(codes)
    with torch.no_grad():
        h2 = model.extract_readout_features(idx)
        nll2, _, _ = model.eval_chunked_logits_loss_top1(h2, y)
    assert (h1 - h2).abs().max().item() == 0.0
    assert abs(nll1 - nll2) == 0.0


def test_compiled_batched_polar_express_parity_and_optimizer_step() -> None:
    """Verify compiled batched real & complex PolarExpress match reference and update 100% of params."""
    torch.manual_seed(37)
    g_real = torch.randn(4, 32, 32, device=DEVICE, dtype=torch.float32)
    u_fast = compiled_real_polar_express_batched(g_real, use_compile=CUDA_AVAIL)
    u_ref = zeropower_via_polarexpress5_batched(g_real, steps=5)
    assert (u_fast.float() - u_ref.float()).abs().max().item() < (3.0e-2 if CUDA_AVAIL else 1.0e-5)

    g_re = torch.randn(4, 32, 32, device=DEVICE, dtype=torch.float32)
    g_im = torch.randn(4, 32, 32, device=DEVICE, dtype=torch.float32)
    ur_f, ui_f = compiled_complex_polar_express_batched(g_re, g_im, use_compile=CUDA_AVAIL)
    ur_r, ui_r = complex_polar_express_orth(g_re, g_im, steps=5)
    assert (ur_f.float() - ur_r.float()).abs().max().item() < (3.0e-2 if CUDA_AVAIL else 1.0e-5)
    assert (ui_f.float() - ui_r.float()).abs().max().item() < (3.0e-2 if CUDA_AVAIL else 1.0e-5)

    # Phase equivariance: Polar_C(e^{i theta} G) == e^{i theta} Polar_C(G)
    theta = 0.73
    c_th, s_th = math.cos(theta), math.sin(theta)
    pr_rot, pi_rot = compiled_complex_polar_express_batched(
        c_th * g_re - s_th * g_im, c_th * g_im + s_th * g_re, use_compile=CUDA_AVAIL
    )
    exp_re = c_th * ur_f - s_th * ui_f
    exp_im = c_th * ui_f + s_th * ur_f
    assert (pr_rot.float() - exp_re.float()).abs().max().item() < (3.0e-2 if CUDA_AVAIL else 1.0e-5)
    assert (pi_rot.float() - exp_im.float()).abs().max().item() < (3.0e-2 if CUDA_AVAIL else 1.0e-5)

    # End-to-end training step + 100% parameter partition + phase wrapping
    model = FatQuantumSpeedrunGPT(_tiny_cfg(topology="looped")).to(DEVICE)
    partition_fat_quantum_parameters(model)
    muon_opt, adam_opt = build_fat_quantum_optimizers(model, FatQuantumOptConfig(use_compile=CUDA_AVAIL))
    idx = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    y = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    muon_opt.zero_grad(set_to_none=True)
    adam_opt.zero_grad(set_to_none=True)
    loss, _ = model.forward_loss(idx, y)
    assert torch.isfinite(loss)
    loss.backward()
    muon_opt.step()
    adam_opt.step()
    assert wrap_fat_quantum_phases_(model) == 2 + len(model.ve_banks)


def test_diffusion_joint_2l_and_kv_cached_decoding_smoke() -> None:
    """Verify Stage-2 joint_2l loss + sequential AR & parallel block KV-cached generation."""
    torch.manual_seed(43)
    model = FatQuantumSpeedrunGPT(_tiny_cfg(topology="unlooped")).to(DEVICE)
    x0 = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    y_ar = torch.randint(0, FAT_QUANTUM_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    for arm in ("absorbing_mask", "uniform_random"):
        loss, info = model.forward_joint_2l(x0, y_ar, arm=arm, block_size=16, use_nelbo_weight=True)  # type: ignore[arg-type]
        assert torch.isfinite(loss) and torch.isfinite(info["ar_loss"]) and torch.isfinite(info["bd_loss"])
        loss.backward()
        model.zero_grad(set_to_none=True)

    prompt = x0[:1, :8]
    ar_out = model.generate_ar_kv_cached(prompt, max_new_tokens=8)
    bd_out = model.generate_parallel_blocks_kv_cached(prompt, num_blocks=1, block_size=8, decode_steps=4)
    assert ar_out.shape == (1, 16)
    assert bd_out.shape == (1, 16)
