"""Stage 1 Mathematical, Numerical, & Efficiency Unit Tests for Option 2 Density Highway (`EXPERIMENT_PLAN_134.md`).

Black-box verification against `SPEC.md` (§1, §3, §4 Stage 1) and `Option2DensityHighwayGPT` public interfaces:
1. Isometric `sqrt(2)` Hermitian packing/unpacking parity vs. `impure_density_mirror_block` and traceless centering.
2. All-layer density invariants (`L = 4`, `hybrid` & `pure_quantum`, `lindblad` & `power`) + Kraus-DeltaNet scan parity.
3. `coarse_born_dag` probability normalization (`sum_v P(v | rho) == 1.0`), `refresh_coarse_dag` bucket balance, & eval contract.
4. `torch.compile(dynamic=False)` forward/backward/optimizer (`StiefelMuon` + `AdamW`) cleanliness & 100% param coverage.
5. `StrictQuantumDispatchMode` op-purity (`0` forbidden ops / `0` complex allocations) & Rule-9 `OpCountingDispatchMode`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks import colab_poller  # noqa: E402
from qdlblocks.benchmarks.autograd_efficiency_auditor import (  # noqa: E402
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.layers.impure_density_mirror_block import (  # noqa: E402
    pack_hermitian_isometric as mirror_pack_hermitian_isometric,
    unpack_hermitian_isometric as mirror_unpack_hermitian_isometric,
)
from qdlblocks.layers.option2_density_highway import (  # noqa: E402
    OPTION2_PACKET_DIM,
    KrausDeltaNetLayer,
    TracelessBornAttentionLayer,
    _parallel_associative_scan_kraus,
    canonicalize_density_fp32,
    complex_l2_normalize_fp32,
    pack_hermitian_isometric,
    traceless_center_packed,
    unpack_hermitian_isometric,
)
from qdlblocks.layers.option2_density_readout import (  # noqa: E402
    Option2ChunkedFlatBornReadout,
    Option2CoarseBornDAGReadout,
    _ChunkedBornMeta,
    _Option2ChunkedBornCEFn,
)
from qdlblocks.layers.option2_hybrid_nonlinearities import resolve_option2_nonlinearity_strategy  # noqa: E402
from qdlblocks.models.option2_density_highway_gpt import (  # noqa: E402
    Option2DensityHighwayConfig,
    Option2DensityHighwayGPT,
    _summarize_density_invariants,
    build_option2_optimizers,
    partition_option2_parameters,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with SPEC.md §3.2 & §4 Stage 1
# ==============================================================================
STAGE1_FP32_ATOL: float = 1.0e-6
STAGE1_BF16_ATOL: float = 1.0e-2
STAGE1_SCAN_PARITY_ATOL: float = 1.0e-5
STAGE1_MIN_LAYER0_PURITY: float = 0.40
STAGE1_FP32_HERM_TOL: float = 1.0e-6
STAGE1_FP32_PSD_TOL: float = -1.0e-5
STAGE1_FP32_TRACE_TOL: float = 1.0e-5
STAGE1_BF16_HERM_TOL: float = 1.0e-6
STAGE1_BF16_TRACE_TOL: float = 2.0e-2
STAGE1_BF16_PSD_TOL: float = -1.0e-2
STAGE1_PROB_SUM_TOL: float = 1.0e-4
STAGE1_MAX_BWD_POW_RATIO: float = 1.05
STAGE1_MAX_BWD_BMM_RATIO: float = 3.05

TEST_VOCAB_SIZE: int = 1024
TEST_VALID_VOCAB_SIZE: int = 1000
TEST_BOS_TOKEN_ID: int = 999
TEST_NUM_LAYERS: int = 4
TEST_DQK: int = 64
TEST_CHUNK_SIZE: int = 64
TEST_COARSE_CODES: int = 256
TEST_COARSE_TOP_M: int = 4
TEST_COARSE_REFRESH_EVERY: int = 250


def _make_test_config(
    *,
    nonlinearity_mode: str = "pure_quantum",
    channel_op: str = "lindblad",
    readout_mode: str = "chunked_flat_born",
    seq_len: int = 128,
    use_grad_checkpoint: bool = False,
) -> Option2DensityHighwayConfig:
    """Build compact `L=4, 8 x d=16` Option 2 config for deterministic Stage 1 unit tests."""
    return Option2DensityHighwayConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        bos_token_id=TEST_BOS_TOKEN_ID,
        num_layers=TEST_NUM_LAYERS,
        chunk_size=TEST_CHUNK_SIZE,
        d_qk=TEST_DQK,
        max_seq_len=max(seq_len, 128),
        nonlinearity_mode=nonlinearity_mode,  # type: ignore[arg-type]
        channel_op=channel_op,  # type: ignore[arg-type]
        readout_mode=readout_mode,  # type: ignore[arg-type]
        readout_slice_tokens=64,
        vocab_chunk_size=512,
        coarse_num_codes=TEST_COARSE_CODES,
        coarse_top_m=TEST_COARSE_TOP_M,
        coarse_refresh_every=TEST_COARSE_REFRESH_EVERY,
        use_grad_checkpoint=use_grad_checkpoint,
    )


def _random_unit_density_pair(
    batch_shape: tuple[int, ...],
    d_h: int = OPTION2_PACKET_DIM,
    rank: int = 4,
    seed: int = 134,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize random Hermitian PSD unit-trace density matrices `(rho_re, rho_im)` in `fp32`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_re = torch.randn((*batch_shape, rank, d_h), generator=gen, dtype=torch.float32)
    v_im = torch.randn((*batch_shape, rank, d_h), generator=gen, dtype=torch.float32)
    rho_re = torch.matmul(v_re.transpose(-2, -1), v_re) + torch.matmul(v_im.transpose(-2, -1), v_im)
    rho_im = torch.matmul(v_im.transpose(-2, -1), v_re) - torch.matmul(v_re.transpose(-2, -1), v_im)
    return canonicalize_density_fp32(rho_re, rho_im)


def _sequential_kraus_recurrence(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    w_re: torch.Tensor,
    w_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference O(T) sequential recurrence `M_t = A_t M_{t-1} A_t^H + W_t` from `M_{-1} = I/d`."""
    bsz, n_pkt, seq_t, d_h, _ = a_re.shape
    eye = torch.eye(d_h, device=a_re.device, dtype=torch.float32)
    cur_re = (eye / float(d_h)).view(1, 1, d_h, d_h).expand(bsz, n_pkt, d_h, d_h).clone()
    cur_im = torch.zeros_like(cur_re)
    out_re: list[torch.Tensor] = []
    out_im: list[torch.Tensor] = []
    for t in range(seq_t):
        at_r = a_re[:, :, t]
        at_i = a_im[:, :, t]
        tmp_r = torch.matmul(at_r, cur_re) - torch.matmul(at_i, cur_im)
        tmp_i = torch.matmul(at_r, cur_im) + torch.matmul(at_i, cur_re)
        att_r = at_r.transpose(-2, -1)
        att_i = at_i.transpose(-2, -1)
        cur_re = torch.matmul(tmp_r, att_r) + torch.matmul(tmp_i, att_i) + w_re[:, :, t]
        cur_im = torch.matmul(tmp_i, att_r) - torch.matmul(tmp_r, att_i) + w_im[:, :, t]
        out_re.append(cur_re)
        out_im.append(cur_im)
    return torch.stack(out_re, dim=2), torch.stack(out_im, dim=2)


def test_isometric_packing_parity_and_traceless_centering() -> None:
    """Verify exact parity with `impure_density_mirror_block` (`fp32`/`bf16`) and traceless norm identity."""
    rho_a_re, rho_a_im = _random_unit_density_pair((2, 5, 8), d_h=OPTION2_PACKET_DIM, rank=4, seed=11)
    rho_b_re, rho_b_im = _random_unit_density_pair((2, 5, 8), d_h=OPTION2_PACKET_DIM, rank=3, seed=22)

    p_opt2_a = pack_hermitian_isometric(rho_a_re, rho_a_im)
    p_mir_a = mirror_pack_hermitian_isometric(rho_a_re, rho_a_im)
    assert float((p_opt2_a - p_mir_a).abs().max().item()) <= STAGE1_FP32_ATOL

    u_opt2_re, u_opt2_im = unpack_hermitian_isometric(p_opt2_a, OPTION2_PACKET_DIM)
    u_mir_re, u_mir_im = mirror_unpack_hermitian_isometric(p_mir_a, OPTION2_PACKET_DIM)
    assert float((u_opt2_re - u_mir_re).abs().max().item()) <= STAGE1_FP32_ATOL
    assert float((u_opt2_im - u_mir_im).abs().max().item()) <= STAGE1_FP32_ATOL
    assert float((u_opt2_re - rho_a_re).abs().max().item()) <= STAGE1_FP32_ATOL
    assert float((u_opt2_im - rho_a_im).abs().max().item()) <= STAGE1_FP32_ATOL

    p_opt2_b = pack_hermitian_isometric(rho_b_re, rho_b_im)
    inner_packed = (p_opt2_a * p_opt2_b).sum(dim=-1)
    ab_re = torch.matmul(rho_a_re, rho_b_re) - torch.matmul(rho_a_im, rho_b_im)
    tr_ab = torch.diagonal(ab_re, dim1=-2, dim2=-1).sum(dim=-1)
    assert float((inner_packed - tr_ab).abs().max().item()) <= STAGE1_FP32_ATOL

    p_bf16_opt2 = pack_hermitian_isometric(rho_a_re.bfloat16(), rho_a_im.bfloat16())
    p_bf16_mir = mirror_pack_hermitian_isometric(rho_a_re.bfloat16(), rho_a_im.bfloat16())
    assert float((p_bf16_opt2 - p_bf16_mir).abs().max().item()) <= STAGE1_BF16_ATOL
    ub_opt2_re, ub_opt2_im = unpack_hermitian_isometric(p_bf16_opt2, OPTION2_PACKET_DIM)
    ub_mir_re, ub_mir_im = mirror_unpack_hermitian_isometric(p_bf16_mir, OPTION2_PACKET_DIM)
    assert float((ub_opt2_re - ub_mir_re).abs().max().item()) <= STAGE1_BF16_ATOL
    assert float((ub_opt2_im - ub_mir_im).abs().max().item()) <= STAGE1_BF16_ATOL

    p_cent = traceless_center_packed(p_opt2_a, d_h=OPTION2_PACKET_DIM)
    cent_re, cent_im = unpack_hermitian_isometric(p_cent, OPTION2_PACKET_DIM)
    cent_trace = torch.diagonal(cent_re, dim1=-2, dim2=-1).sum(dim=-1)
    assert float(cent_trace.abs().max().item()) <= STAGE1_FP32_ATOL
    assert float((cent_im + cent_im.transpose(-2, -1)).abs().max().item()) <= STAGE1_FP32_ATOL

    purity = (rho_a_re.square() + rho_a_im.square()).sum(dim=(-2, -1))
    cent_norm_sq = p_cent.square().sum(dim=-1)
    expected_cent_sq = purity - (1.0 / float(OPTION2_PACKET_DIM))
    assert float((cent_norm_sq - expected_cent_sq).abs().max().item()) <= STAGE1_FP32_ATOL


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
@pytest.mark.parametrize("channel_op", ["lindblad", "power"])
def test_all_layer_density_invariants_l4(nonlinearity_mode: str, channel_op: str) -> None:
    """Verify Layer-0 purity >= 0.40 and Hermiticity/PSD/Trace invariants across all 4 layers."""
    torch.manual_seed(1340)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_test_config(nonlinearity_mode=nonlinearity_mode, channel_op=channel_op, seq_len=128)
    model = Option2DensityHighwayGPT(cfg).to(device)
    model.eval()

    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 128), device=device, dtype=torch.long)
    reports = model.inspect_layer_density_invariants(idx)
    expected_names = ["embed_0", "layer_0_kraus", "layer_1_kraus", "layer_2_kraus", "layer_3_attn"]
    assert [row["layer_name"] for row in reports] == expected_names

    assert reports[0]["fp32_prepack"]["mean_purity"] >= STAGE1_MIN_LAYER0_PURITY
    for row in reports:
        for key in ("fp32_prepack", "bf16_canonicalized"):
            metrics = row[key]
            assert metrics["herm_err"] <= STAGE1_FP32_HERM_TOL, f"{row['layer_name']} {key}: {metrics}"
            assert metrics["min_eig"] >= STAGE1_FP32_PSD_TOL, f"{row['layer_name']} {key}: {metrics}"
            assert metrics["max_trace_err"] <= STAGE1_FP32_TRACE_TOL, f"{row['layer_name']} {key}: {metrics}"

        raw_m = row["bf16_raw"]
        assert raw_m["herm_err"] <= STAGE1_BF16_HERM_TOL, f"{row['layer_name']} bf16_raw: {raw_m}"
        assert raw_m["max_trace_err"] <= STAGE1_BF16_TRACE_TOL, f"{row['layer_name']} bf16_raw: {raw_m}"
        assert raw_m["min_eig"] >= STAGE1_BF16_PSD_TOL, f"{row['layer_name']} bf16_raw: {raw_m}"

    tau_stats = model.get_attention_tau_range()
    assert 0.0 < tau_stats["min_tau"] <= tau_stats["max_tau"] <= 0.80


@pytest.mark.parametrize("seq_len", [19, 130])
def test_kraus_deltanet_scan_vs_sequential_recurrence(seq_len: int) -> None:
    """Verify chunk-64 Hillis-Steele parallel Kraus scan matches sequential recurrence within `1e-5`."""
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz, n_pkt, d_h = 2, 4, OPTION2_PACKET_DIM
    k_re, k_im = complex_l2_normalize_fp32(
        torch.randn(bsz, n_pkt, seq_len, d_h, device=device),
        torch.randn(bsz, n_pkt, seq_len, d_h, device=device),
    )
    v_re, v_im = complex_l2_normalize_fp32(
        torch.randn(bsz, n_pkt, seq_len, d_h, device=device),
        torch.randn(bsz, n_pkt, seq_len, d_h, device=device),
    )
    lam = torch.sigmoid(torch.randn(bsz, n_pkt, seq_len, device=device) + 1.0)
    beta = torch.sigmoid(torch.randn(bsz, n_pkt, seq_len, device=device))
    gamma = torch.sigmoid(torch.randn(bsz, n_pkt, seq_len, device=device))

    eye = torch.eye(d_h, device=device, dtype=torch.float32).view(1, 1, 1, d_h, d_h)
    kk_re = k_re.unsqueeze(-1) * k_re.unsqueeze(-2) + k_im.unsqueeze(-1) * k_im.unsqueeze(-2)
    kk_im = k_im.unsqueeze(-1) * k_re.unsqueeze(-2) - k_re.unsqueeze(-1) * k_im.unsqueeze(-2)
    sqrt_lam = torch.sqrt(lam + 1.0e-7).unsqueeze(-1).unsqueeze(-1)
    a_re = sqrt_lam * (eye - beta.unsqueeze(-1).unsqueeze(-1) * kk_re)
    a_im = -sqrt_lam * (beta.unsqueeze(-1).unsqueeze(-1) * kk_im)

    vv_re = v_re.unsqueeze(-1) * v_re.unsqueeze(-2) + v_im.unsqueeze(-1) * v_im.unsqueeze(-2)
    vv_im = v_im.unsqueeze(-1) * v_re.unsqueeze(-2) - v_re.unsqueeze(-1) * v_im.unsqueeze(-2)
    w_re = gamma.unsqueeze(-1).unsqueeze(-1) * vv_re + (1.0e-6 / float(d_h)) * eye
    w_im = gamma.unsqueeze(-1).unsqueeze(-1) * vv_im

    par_re, par_im = _parallel_associative_scan_kraus(a_re, a_im, w_re, w_im, chunk_size=TEST_CHUNK_SIZE)
    seq_re, seq_im = _sequential_kraus_recurrence(a_re, a_im, w_re, w_im)
    assert float((par_re - seq_re).abs().max().item()) <= STAGE1_SCAN_PARITY_ATOL
    assert float((par_im - seq_im).abs().max().item()) <= STAGE1_SCAN_PARITY_ATOL

    strategy = resolve_option2_nonlinearity_strategy("pure_quantum")
    layer_full = KrausDeltaNetLayer(strategy, chunk_size=TEST_CHUNK_SIZE).to(device)
    layer_seq = KrausDeltaNetLayer(strategy, chunk_size=1).to(device)
    layer_seq.load_state_dict(layer_full.state_dict())
    rho_in_re, rho_in_im = _random_unit_density_pair((1, seq_len, 8), d_h=d_h, rank=3, seed=99)
    x_in = pack_hermitian_isometric(rho_in_re, rho_in_im).to(device=device, dtype=torch.bfloat16)
    out_full_re, out_full_im = layer_full.forward_density(x_in)
    out_seq_re, out_seq_im = layer_seq.forward_density(x_in)
    assert float((out_full_re - out_seq_re).abs().max().item()) <= STAGE1_SCAN_PARITY_ATOL
    assert float((out_full_im - out_seq_im).abs().max().item()) <= STAGE1_SCAN_PARITY_ATOL


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
def test_coarse_born_dag_prob_sum_refresh_and_eval_contract(nonlinearity_mode: str) -> None:
    """Verify `sum_v P(v | rho) == 1.0`, `refresh_coarse_dag` bounds/bias update, & eval tuples."""
    torch.manual_seed(1341)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_test_config(
        nonlinearity_mode=nonlinearity_mode,
        channel_op="lindblad",
        readout_mode="coarse_born_dag",
        seq_len=64,
    )
    model = Option2DensityHighwayGPT(cfg).to(device)
    assert isinstance(model.readout, Option2CoarseBornDAGReadout)

    model.eval()
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=device, dtype=torch.long)
    with torch.no_grad():
        x_out = model.forward_backbone(idx)
        probs = model.readout.predict_full_probs(x_out, model.embed)
    assert probs.shape == (32, TEST_VALID_VOCAB_SIZE)
    assert torch.isfinite(probs).all()
    assert float(probs.min().item()) >= 0.0
    row_sums = probs.sum(dim=-1)
    assert float((row_sums - 1.0).abs().max().item()) <= STAGE1_PROB_SUM_TOL

    model.train()
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=device, dtype=torch.long)
    loss, _ = model.forward_loss(idx, targets)
    assert torch.isfinite(loss)
    assert float(model.readout.route_counts.sum().item()) > 0.0
    assert not model.maybe_refresh_coarse_dag(1)

    refreshed = model.maybe_refresh_coarse_dag(TEST_COARSE_REFRESH_EVERY)
    assert refreshed
    assert float(model.readout.route_counts.sum().item()) == 0.0
    assert float(model.readout.b_bal.abs().max().item()) > 0.0
    assert float(model.readout.b_bal.abs().max().item()) <= 0.10 + 1.0e-6

    stats = model.get_coarse_dag_stats(idx, targets)
    expected_max_cap = 2 * math.ceil(TEST_VALID_VOCAB_SIZE / TEST_COARSE_CODES)
    assert stats["enabled"] is True
    assert stats["min_bucket_size"] >= 1
    assert stats["max_bucket_size"] <= expected_max_cap
    assert int(model.readout.bucket_sizes.sum().item()) == TEST_VALID_VOCAB_SIZE
    assert 0.0 <= float(stats["top_m_hit_rate"]) <= 1.0

    model.eval()
    model.prepare_eval_cache()
    nll_sum, hits, count = model.evaluate_chunked_nll_and_top1(idx, targets)
    assert count == 32
    assert math.isfinite(nll_sum) and nll_sum > 0.0
    assert 0.0 <= hits <= float(count)

    masked_targets = torch.full_like(targets, -100)
    nll_empty, hits_empty, count_empty = model.evaluate_chunked_nll_and_top1(idx, masked_targets)
    assert (nll_empty, hits_empty, count_empty) == (0.0, 0.0, 0)


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
def test_chunked_flat_born_eval_contract(nonlinearity_mode: str) -> None:
    """Verify `chunked_flat_born` `evaluate_chunked_nll_and_top1` returns finite `(nll, hits, count)`."""
    torch.manual_seed(1342)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_test_config(
        nonlinearity_mode=nonlinearity_mode,
        channel_op="power",
        readout_mode="chunked_flat_born",
        seq_len=64,
    )
    model = Option2DensityHighwayGPT(cfg).to(device)
    model.eval()
    model.prepare_eval_cache()
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=device, dtype=torch.long)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=device, dtype=torch.long)
    targets[:, 0] = -100
    nll_sum, hits, count = model.evaluate_chunked_nll_and_top1(idx, targets)
    assert count == 30
    assert math.isfinite(nll_sum) and nll_sum > 0.0
    assert 0.0 <= hits <= float(count)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch.compile Stage 1 gate")
@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
@pytest.mark.parametrize("channel_op", ["lindblad", "power"])
@pytest.mark.parametrize("readout_mode", ["chunked_flat_born", "coarse_born_dag"])
def test_compiled_cuda_backward_and_optimizer_coverage(
    nonlinearity_mode: str,
    channel_op: str,
    readout_mode: str,
) -> None:
    """Verify `torch.compile(dynamic=False)` forward/backward/step on CUDA with zero NaNs & 100% coverage."""
    torch.manual_seed(1343)
    device = torch.device("cuda")
    cfg = _make_test_config(
        nonlinearity_mode=nonlinearity_mode,
        channel_op=channel_op,
        readout_mode=readout_mode,
        seq_len=128,
        use_grad_checkpoint=True,
    )
    model = Option2DensityHighwayGPT(cfg).to(device)
    parts = partition_option2_parameters(model)
    assigned = {id(p) for grp in parts.values() for p in grp}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert assigned == trainable
    assert len(parts["muon_complex_pairs"]) % 2 == 0

    muon_opt, adam_opt = build_option2_optimizers(model)
    model.enable_compiled_blocks(dynamic=False)
    model.train()

    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 128), device=device, dtype=torch.long)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 128), device=device, dtype=torch.long)
    muon_opt.zero_grad(set_to_none=True)
    adam_opt.zero_grad(set_to_none=True)
    loss, _ = model.forward_loss(idx, targets)
    assert torch.isfinite(loss)
    loss.backward()

    missing_grads: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing_grads.append(name)
            continue
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert not missing_grads, f"Parameters missing gradients: {missing_grads}"

    muon_opt.step()
    adam_opt.step()
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter after optimizer step: {name}"


@pytest.mark.parametrize("channel_op,readout_mode", [("lindblad", "chunked_flat_born"), ("power", "coarse_born_dag")])
def test_pure_quantum_strict_dispatch_purity(channel_op: str, readout_mode: str) -> None:
    """Verify `pure_quantum` mode has 0 forbidden nonlinearities and 0 `complex64`/`complex128` allocations."""
    torch.manual_seed(1344)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_test_config(
        nonlinearity_mode="pure_quantum",
        channel_op=channel_op,
        readout_mode=readout_mode,
        seq_len=64,
        use_grad_checkpoint=False,
    )
    model = Option2DensityHighwayGPT(cfg).to(device)
    model.train()
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 32), device=device, dtype=torch.long)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 32), device=device, dtype=torch.long)

    with StrictQuantumDispatchMode() as mode:
        loss, _ = model.forward_loss(idx, targets)
        loss.backward()

    assert mode.forbidden_hits() == {}, f"Forbidden ATen ops detected: {mode.forbidden_hits()}"
    assert mode.complex_alloc_ops == [], f"Complex dtype allocations detected: {mode.complex_alloc_ops}"


@pytest.mark.parametrize("nonlinearity_mode", ["pure_quantum", "hybrid"])
def test_chunked_born_ce_op_counting_efficiency(nonlinearity_mode: str) -> None:
    """Verify Rule-9 single-pass backward ratios (`bwd_pow/fwd_pow <= 1.05`, `bwd_bmm/fwd_bmm <= 3.05`)."""
    torch.manual_seed(1345)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strategy = resolve_option2_nonlinearity_strategy(nonlinearity_mode)
    readout = Option2ChunkedFlatBornReadout(
        strategy=strategy,
        valid_vocab_size=256,
        slice_tokens=32,
        vocab_chunk_size=128,
    ).to(device)

    n_tok = 64
    x_flat = torch.randn(n_tok, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_vocab = torch.randn(256, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 256, (n_tok,), device=device, dtype=torch.long)
    scale_param = readout._active_scale_param()
    has_povm = readout.povm_theta is not None
    povm_arg = readout.povm_theta if readout.povm_theta is not None else scale_param.new_empty(0)
    meta = _ChunkedBornMeta(strategy=strategy, slice_tokens=32, has_povm=has_povm)

    def _run_loss() -> torch.Tensor:
        return _Option2ChunkedBornCEFn.apply(x_flat, w_vocab, targets, scale_param, povm_arg, meta)

    report = audit_chunked_nll_autograd_efficiency(
        _run_loss,
        fn_name=f"_Option2ChunkedBornCEFn[{nonlinearity_mode}]",
        num_chunks=2,
        max_bwd_to_fwd_bmm_ratio=STAGE1_MAX_BWD_BMM_RATIO,
        max_bwd_to_fwd_pow_ratio=STAGE1_MAX_BWD_POW_RATIO,
        forbid_exponential_ops=(nonlinearity_mode == "pure_quantum"),
    )
    assert report.passed, f"Autograd efficiency audit failed: {report}"
    assert report.bwd_to_fwd_pow_ratio <= STAGE1_MAX_BWD_POW_RATIO
    assert report.bwd_to_fwd_bmm_ratio <= STAGE1_MAX_BWD_BMM_RATIO

    with OpCountingDispatchMode() as fwd_mode:
        loss2 = _run_loss()
    with OpCountingDispatchMode() as bwd_mode:
        loss2.backward()
    assert bwd_mode.op_counts.get("aten.bmm", 0) <= 3.05 * max(1, fwd_mode.op_counts.get("aten.bmm", 0))
    assert bwd_mode.op_counts.get("aten.pow", 0) <= 1.05 * max(1, fwd_mode.op_counts.get("aten.pow", 0))


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
def test_kraus_extreme_decays_non64_lengths_and_all_below_tau_fallback(nonlinearity_mode: str) -> None:
    """Gate 2 regression: extreme decays, `T in {1,63,64,65,129}`, `T > max_seq_len`, & `eps_self` fallback."""
    torch.manual_seed(1346)
    strat = resolve_option2_nonlinearity_strategy(nonlinearity_mode)
    base_re, base_im = _random_unit_density_pair((2, 8), d_h=OPTION2_PACKET_DIM, rank=6, seed=77)
    eye = torch.eye(OPTION2_PACKET_DIM, dtype=torch.float32).view(1, 1, OPTION2_PACKET_DIM, OPTION2_PACKET_DIM) / 16.0
    mixed_re, mixed_im = 0.9 * base_re + 0.1 * eye, 0.9 * base_im

    k_layer = KrausDeltaNetLayer(strat, chunk_size=64)
    with torch.no_grad():
        k_layer.lambda_proj_w.zero_()
        k_layer.beta_proj_w.zero_()
        k_layer.gamma_proj_w.zero_()
        k_layer.lambda_proj_b.fill_(100.0)
        k_layer.beta_proj_b.fill_(100.0)
        k_layer.gamma_proj_b.fill_(-100.0)
    x_ext = pack_hermitian_isometric(mixed_re, mixed_im).unsqueeze(1).expand(2, 65, 8, 256).clone().bfloat16()
    x_ext.requires_grad_(True)
    kr_e, ki_e = k_layer.forward_density(x_ext)
    inv_e = _summarize_density_invariants(kr_e, ki_e)
    assert inv_e["herm_err"] <= STAGE1_FP32_HERM_TOL
    assert inv_e["min_eig"] >= STAGE1_FP32_PSD_TOL
    assert inv_e["max_trace_err"] <= STAGE1_FP32_TRACE_TOL
    kr_e.square().sum().backward()
    assert x_ext.grad is not None and torch.isfinite(x_ext.grad).all()

    a_layer = TracelessBornAttentionLayer(strat, d_qk=64, max_seq_len=64)
    for seq_t in (1, 63, 64, 65, 129):
        x_t = pack_hermitian_isometric(mixed_re, mixed_im).unsqueeze(1).expand(2, seq_t, 8, 256).clone().bfloat16()
        ar, ai = a_layer.forward_density(x_t)
        inv_a = _summarize_density_invariants(ar, ai)
        assert inv_a["herm_err"] <= STAGE1_FP32_HERM_TOL
        assert inv_a["min_eig"] >= STAGE1_FP32_PSD_TOL
        assert inv_a["max_trace_err"] <= STAGE1_FP32_TRACE_TOL

    with torch.no_grad():
        a_layer.tau_raw.fill_(100.0)
        a_layer.w_q_re.zero_()
        a_layer.w_q_im.zero_()
        a_layer.w_k_re.zero_()
        a_layer.w_k_im.zero_()
        a_layer.w_q_re[:, 0, 0] = 1.0
        a_layer.w_k_re[:, 1, 1] = 1.0
    x_tau = pack_hermitian_isometric(mixed_re, mixed_im).unsqueeze(1).expand(2, 16, 8, 256).clone().bfloat16()
    scores, weights = a_layer.compute_attention_scores_and_weights(x_tau)
    assert bool((scores < a_layer.get_tau_h().view(1, 8, 1, 1)).all())
    assert float(torch.diagonal(weights, dim1=-2, dim2=-1).min().item()) > 0.95


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
def test_chunked_born_ce_fn_gradient_parity_with_ignore_index(nonlinearity_mode: str) -> None:
    """Gate 2 differential check: `_Option2ChunkedBornCEFn` backward vs pure autograd with `-100` slices."""
    torch.manual_seed(1347)
    strat = resolve_option2_nonlinearity_strategy(nonlinearity_mode)
    n_tok, vocab_sz, slice_tok = 70, 128, 32
    x_base = torch.randn(n_tok, 256, dtype=torch.float32) * 0.5
    w_base = torch.randn(vocab_sz, 256, dtype=torch.float32) * 0.5
    targets = torch.randint(0, vocab_sz, (n_tok,), dtype=torch.long)
    targets[32:64] = -100
    targets[0:4] = -100
    scale_init = 5.0 if nonlinearity_mode == "hybrid" else 1.2
    theta_init = torch.randn(vocab_sz, dtype=torch.float32) * 0.5
    has_povm = nonlinearity_mode == "pure_quantum"
    meta = _ChunkedBornMeta(strategy=strat, slice_tokens=slice_tok, has_povm=has_povm)

    x1, w1 = x_base.clone().requires_grad_(True), w_base.clone().requires_grad_(True)
    s1 = torch.tensor(scale_init, dtype=torch.float32, requires_grad=True)
    t1 = theta_init.clone().requires_grad_(True)
    loss_custom = _Option2ChunkedBornCEFn.apply(x1, w1, targets, s1, t1, meta)
    loss_custom.backward()

    x2, w2 = x_base.clone().requires_grad_(True), w_base.clone().requires_grad_(True)
    s2 = torch.tensor(scale_init, dtype=torch.float32, requires_grad=True)
    t2 = theta_init.clone().requires_grad_(True)
    tot, cnt = x2.new_zeros(()), 0
    for s0 in range(0, n_tok, slice_tok):
        s_end = min(n_tok, s0 + slice_tok)
        sc = (x2[s0:s_end] @ w2.t()) * (1.0 / 8.0)
        nll_s, vm = strat.chunked_readout_slice_loss(sc, targets[s0:s_end], s2, t2 if has_povm else None)
        tot = tot + nll_s
        cnt += int(vm.sum().item())
    loss_ref = tot / float(max(1, cnt))
    loss_ref.backward()

    assert abs(float(loss_custom.item()) - float(loss_ref.item())) < 1.0e-6
    assert float((x1.grad - x2.grad).abs().max().item()) < 1.0e-5
    assert float((w1.grad - w2.grad).abs().max().item()) < 1.0e-5
    assert float((s1.grad - s2.grad).abs().max().item()) < 1.0e-5
    if has_povm:
        assert float((t1.grad - t2.grad).abs().max().item()) < 1.0e-5


@pytest.mark.parametrize("nonlinearity_mode", ["hybrid", "pure_quantum"])
@pytest.mark.parametrize("readout_mode", ["chunked_flat_born", "coarse_born_dag"])
def test_train_eval_loss_agreement_and_skewed_dag_refresh(nonlinearity_mode: str, readout_mode: str) -> None:
    """Gate 2 check: `forward_loss` matches `evaluate_chunked_nll_and_top1` and skewed refresh keeps `[1, max_cap]`."""
    torch.manual_seed(1348)
    cfg = _make_test_config(nonlinearity_mode=nonlinearity_mode, readout_mode=readout_mode, seq_len=32)
    model = Option2DensityHighwayGPT(cfg)
    model.eval()
    model.prepare_eval_cache()
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 13), dtype=torch.long)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 13), dtype=torch.long)
    targets[0, :4] = -100
    with torch.no_grad():
        loss_tr, _ = model.forward_loss(idx, targets)
        nll_ev, _, cnt_ev = model.evaluate_chunked_nll_and_top1(idx, targets)
    assert cnt_ev == 22
    assert abs(float(loss_tr.item()) - nll_ev / float(cnt_ev)) < 1.0e-5

    if isinstance(model.readout, Option2CoarseBornDAGReadout):
        with torch.no_grad():
            model.readout.route_counts.zero_()
            model.readout.route_counts[0] = 1.0e6
            model.readout.b_bal.fill_(-10.0)
            model.readout.b_bal[0] = 10.0
            model.readout.refresh_coarse_dag_(model.embed)
        sizes = model.readout.bucket_sizes
        assert int(sizes.min().item()) >= 1
        assert int(sizes.max().item()) <= model.readout.max_cap
        assert int(sizes.sum().item()) == TEST_VALID_VOCAB_SIZE


def test_coarse_born_dag_non_square_packet_num_codes_contract() -> None:
    """Gate 2 regression: `coarse_num_codes != packet_dim^2` must either succeed or raise ValueError at init."""
    try:
        cfg = Option2DensityHighwayConfig(
            vocab_size=512,
            valid_vocab_size=500,
            bos_token_id=499,
            num_layers=1,
            max_seq_len=32,
            readout_mode="coarse_born_dag",
            coarse_num_codes=64,
            use_grad_checkpoint=False,
        )
        model = Option2DensityHighwayGPT(cfg)
    except ValueError:
        return
    assert isinstance(model.readout, Option2CoarseBornDAGReadout)
    idx = torch.randint(0, 500, (1, 4), dtype=torch.long)
    with torch.no_grad():
        probs = model.readout.predict_full_probs(model.forward_backbone(idx), model.embed)
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < STAGE1_PROB_SUM_TOL


def test_colab_poller_session_discovery_no_prefix_collision(tmp_path: Path) -> None:
    """Gate 2 regression: `query_colab_account_status` must not false-match `slot1` from `slot10`."""
    cfg_dir = tmp_path / ".config" / "colab-cli"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "sessions.json").write_text(json.dumps({"tpu_w115_slot1": {}, "tpu_w115_slot10": {}}), encoding="utf-8")

    class _FakeProc:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout
            self.stderr = ""

    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            colab_poller.subprocess,
            "run",
            side_effect=[
                _FakeProc("tpu_w115_slot10  V5E1  READY\n"),
                _FakeProc("Current balance: 800.0\nUsage rate: 1.0/hr\nActive assignments: 1\n"),
            ],
        ),
    ):
        res = colab_poller.query_colab_account_status(force_refresh=True)
    assert res["assigned_sessions"] == ["tpu_w115_slot10"]


def test_wave115_cli_backward_compat_and_manifest_parse() -> None:
    """Gate 2 check: `run_wave114_speed_ablations.py` preserves W114 defaults and parses W115 manifest."""
    manifest = json.loads((REPO_ROOT / "configs" / "wave115_flagship_8l1024_mlp3.json").read_text(encoding="utf-8"))
    cli_args = shlex.split(manifest["runs"][0]["cli_args"])
    probe_code = (
        "import json, sys; sys.path[:0]=['"
        + str(REPO_ROOT)
        + "','"
        + str(REPO_ROOT / "src")
        + "']; import scripts.run_wave114_speed_ablations as r114; cap={}; "
        "r114.run_wave114_training=lambda a: cap.update(vars(a)) or {}; "
        "sys.argv=['r','--run-key','a','--json-out','/tmp/a.json']; r114.main(); a=dict(cap); cap.clear(); "
        "sys.argv=['r']+"
        + repr(cli_args)
        + "+['--json-out','/tmp/b.json']; r114.main(); "
        "print(json.dumps({'w114':[a['wave_id'],a['plan_id']],'w115':[cap['wave_id'],cap['plan_id'],cap['target_tokens'],cap['gate_mode'],cap['entangler_mode']]}))"
    )
    out = subprocess.run([sys.executable, "-c", probe_code], text=True, capture_output=True, check=True)
    parsed = json.loads(out.stdout.strip().splitlines()[-1])
    assert parsed["w114"] == ["W114", "EXPERIMENT_PLAN_133"]
    assert parsed["w115"] == ["W115", "EXPERIMENT_PLAN_134", 1900000000, "damped", "none"]
