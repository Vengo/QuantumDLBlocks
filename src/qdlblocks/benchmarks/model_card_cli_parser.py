"""CLI argument parser and parameter-estimation helpers for Run Model Cards (`qdlblocks.benchmarks.model_card_cli_parser`).

Extracted from ``qdlblocks.benchmarks.model_card`` during Milestone M2 (WebUI Dashboard Visibility
Fix for Waves > 105) so ``model_card.py`` stays well below the strict ``1,000`` SLOC ceiling
while preserving every public and legacy symbol via re-export.

Supports both PyTorch GPU/TPU ``examples/11_fineweb_100m_multiepoch_gpu_tpu.py`` flags and
JAX/Pallas TPU Wave 104–108 fleet flags (``--d-c``, ``--n-heads``, ``--base-micro-batch``,
``--base-batch-tokens``, ``--schedule-mode``, ``--wsd-cooldown-frac``).
"""

from __future__ import annotations

import argparse
import re
from shlex import split as shlex_split
from typing import Any

# Canonical FineWeb GPT-2 vocabulary and validation defaults (Waves 1–108)
FINEWEB_PADDED_VOCAB_SIZE: int = 50_304
FINEWEB_ACTIVE_VAL_VOCAB_SIZE: int = 50_257
DEFAULT_SEQ_LEN_VAL: int = 512
DEFAULT_SHARD_TOKENS_M: float = 100.0
DEFAULT_QUANTUM_SEED_DIM: int = 128
DEFAULT_FRAME_EXPANSION_RATIO: float = 1.5
TWO_BEAM_DEFAULT_FRAME_EXPANSION: float = 2.0
CLASSICAL_MLP_EXPANSION_RATIO: int = 4
DEFAULT_WSD_DECAY_FRACTION: float = 0.20
DEFAULT_WSD_MIN_LR_RATIO: float = 0.10
DEFAULT_MTP_WEIGHT: float = 0.25
DEFAULT_MTP_STRIDE: int = 4
DEFAULT_LOGIT_SOFTCAP: float = 15.0
DEFAULT_VAL_TOKENS: int = 10_485_760
DEFAULT_CLASSICAL_ATTN_SCALE: float = 0.12
DEFAULT_CLASSICAL_ROPE_BASE: float = 1024.0
DEFAULT_CLASSICAL_NUM_VE: int = 3
DEFAULT_MUON_MOMENTUM: float = 0.95
DEFAULT_MUON_LR_QUANTUM: float = 0.025
DEFAULT_MUON_LR_CLASSICAL_LEADERBOARD: float = 0.05
DEFAULT_MUON_LR_ADAMW: float = 0.003
DEFAULT_MUON_LR_SGD: float = 0.05

WAVE_DEFAULT_LABELS: dict[str, str] = {
    "Baseline": "Baseline (Single-Shard Multi-Epoch Controls)",
    "W1": "Wave 1 (Plans 002–005: MTP, Seed Scaling, Tangent Stiefel, Kraus, Tiled POVM)",
    "W2": "Wave 2 (Plans 006–007: Overcomplete 2d Frame & Seed Readout Adapter)",
    "W2B": "Wave 2b (Plan 007 SeedAdapter Ablations)",
    "W3": "Wave 3 (Plans 008–010: Two-Beam Interference & Phase-Sensitive Seed Adapter)",
    "W4": "Wave 4 (Plan 011: 900M Unique FineWeb Multi-Shard Speedrun & WSD Cooldown)",
    "W5": "Wave 5 (Plan 012: 120M–211M Multi-Axis Parameter Scaling on 900M Tokens)",
    "W6": "Wave 6 (Plan 013: Dynamic Bloch-Purity Beta & Classical Modded-NanoGPT Baselines)",
    "W7": "Wave 7 (Plan 014: Early-Epoch Quantum Fixes & Classical 12L Speedrun)",
    "W8": "Wave 8 (Plan 015: True Cross-Layer Layer-0 V^(0) & Fused Triton Purified Born)",
    "W9": "Wave 9 (Plan 016: PR #360 Speedrun V2, Quantum Unification & Optimizer Ablations)",
    "W10": "Wave 10 (Plan 018: Speedrun V3 Step-Budget Scaling, Fast SDPA, SGD Ablation & Deep L=12 Quantum)",
    "W11": "Wave 11 (Plan 019: Exact Modded-NanoGPT Leaderboard Parity & Deep L=12 4d-Frame Quantum Unification)",
    "W12": "Wave 12 (Plan 020: Classical Leaderboard-Exact Unification & Deep L=12 H=8 d128 Quantum V5)",
    "W13": "Wave 13 (Plan 021: 9-Shard PPMI-SVD Co-Occurrence Init, Hashed N-Gram Embeddings & ANVIL Cat A/B/C)",
    "W14": "Wave 14 (Plan 022: 64-Qubit Sparse Fock Excitation Space, Sparse 1/2/3-Gram Qubit Encodings & 4M Density Matrix Layers)",
    "W15": "Wave 15 (Plan 023: 16-Qubit Multi-Register Amplitudes & 256-State Interacting Quantum Hierarchy)",
    "W16": "Wave 16 (Plan 026–027: 100% Quantum Two-Beam k-Boson Mixed-State Readout & Scheduled Rank-r Kraus Semantic Bath)",
    "W17": "Wave 17 (Plan 028: Stereographic Radial Lift, Cosine Phase-Interference Two-Beam Readout & Quadratic Kraus Fidelity)",
    "W18": "Wave 18 (Plans 031–033: Full-Ambient 16x32 Qubits, J_anti Isometry, Gentle Qubit LR & Soft Spectral Floor)",
    "W19": "Wave 19 (Plan 034: Tied 2^16 Wavelet-Cholesky Pyramid & Mach-Zehnder Two-Beam Interference)",
    "W20": "Wave 20 (Plan 035: Radical N=2^16 Multi-Resolution Wavelet-Cholesky U-Net & Kronecker Readout)",
    "W21": "Wave 21 (Plan 036: Fused Kronecker U-Net 2^16 Wavelet-Cholesky Readout)",
    "W22": "Wave 22 (Plan 037: Wavelet-Cholesky Calibration & Batched SPD Fixes 2, 3, & 4)",
    "W23": "Wave 23 (Plan 038: Last-Layer Measurement Operator & Traceless Observable Born Readout)",
    "W24": "Wave 24 (Plan 039: Convex-Peak Traceless Born & CIFAR-100 / 1,000-Class Vision Ablations)",
    "W25": "Wave 25 (Plan 040: Convex-Peak Traceless Born 3,600-Step FineWeb-Edu & ImageNet-1K Ablations)",
    "W26": "Wave 26 (Plan 041: 15GB B=48 Fused FP8 Dyadic Hierarchical Convex-Peak Traceless Born)",
    "W27": "Wave 27 (Plan 042: Iso-Token Smaller-Batch Wider-Network d=384/512 Proportional Wavelet Scaling)",
    "W28": "Wave 28 (Plan 043: Flag-Free Analytical Parseval muP Scaling beta_0(d)=c*sqrt(d) & Smith CLR)",
    "W29": "Wave 29 (Plan 044–045: Standardized Parseval muP Dyadic Wavelet-Cholesky Scaling)",
    "W104": "Wave 104 (Plan 124: JAX/Pallas TPU v5e-1 A2+S2 e-Means Adaptive Cluster POVM & Squeeze)",
    "W105": "Wave 105 (Plan 125: JAX/Pallas 12L+S2 & 8L+A2+S2 Critical-Batch Ramp + INT8 STE)",
    "W106": "Wave 106 (Plan 126: 12L+A2+S2 Selective Remat, StiefelMuon LR Sweep & Decoupled Coincidence)",
    "W107": "Wave 107 (Plan 127: True Riemannian Tangent-Space StiefelMuon & Polar CPU EMA)",
    "W108": "Wave 108 (Plan 128: Quantum Chinchilla Iso-FLOP Scaling Laws & Schedule Ablations)",
    "VERIFY": "Pre-Launch Micro-Verifications & Controlled Hypothesis Tests (Plans 013–045)",
}

WAVE_DEFAULT_PLANS: dict[str, str] = {
    "Baseline": "EXPERIMENT_PLAN_001",
    "W1": "EXPERIMENT_PLAN_002_005",
    "W2": "EXPERIMENT_PLAN_006",
    "W2B": "EXPERIMENT_PLAN_007",
    "W3": "EXPERIMENT_PLAN_008_010",
    "W4": "EXPERIMENT_PLAN_011",
    "W5": "EXPERIMENT_PLAN_012",
    "W6": "EXPERIMENT_PLAN_013",
    "W7": "EXPERIMENT_PLAN_014",
    "W8": "EXPERIMENT_PLAN_015",
    "W9": "EXPERIMENT_PLAN_016",
    "W10": "EXPERIMENT_PLAN_018",
    "W11": "EXPERIMENT_PLAN_019",
    "W12": "EXPERIMENT_PLAN_020",
    "W13": "EXPERIMENT_PLAN_021",
    "W14": "EXPERIMENT_PLAN_022",
    "W15": "EXPERIMENT_PLAN_023",
    "W16": "EXPERIMENT_PLAN_027",
    "W17": "EXPERIMENT_PLAN_028",
    "W18": "EXPERIMENT_PLAN_031_033",
    "W19": "EXPERIMENT_PLAN_034",
    "W20": "EXPERIMENT_PLAN_035",
    "W21": "EXPERIMENT_PLAN_036",
    "W22": "EXPERIMENT_PLAN_037",
    "W23": "EXPERIMENT_PLAN_038",
    "W24": "EXPERIMENT_PLAN_039",
    "W25": "EXPERIMENT_PLAN_040",
    "W26": "EXPERIMENT_PLAN_041",
    "W27": "EXPERIMENT_PLAN_042",
    "W28": "EXPERIMENT_PLAN_043",
    "W29": "EXPERIMENT_PLAN_044_045",
    "W104": "EXPERIMENT_PLAN_124",
    "W105": "EXPERIMENT_PLAN_125",
    "W106": "EXPERIMENT_PLAN_126",
    "W107": "EXPERIMENT_PLAN_127",
    "W108": "EXPERIMENT_PLAN_128",
    "VERIFY": "EXPERIMENT_PLAN_013_045",
}


def _estimate_params_m(arch: dict[str, Any]) -> float:
    """Estimate parameter count in millions from parsed architectural parameters when log header is not yet present."""
    vocab = FINEWEB_PADDED_VOCAB_SIZE
    d = int(arch.get("embed_dim", 1024))
    layers = int(arch.get("num_layers", 6))
    family = arch.get("family", "quantum_born")
    num_ve = int(arch.get("num_value_embeddings", 0))
    skip_layers = set(arch.get("skip_attn_layers", []))
    unet_mode = arch.get("unet_skip_mode", "matrix")

    if bool(arch.get("use_sparse_64qubit", False)):
        n_q = int(arch.get("num_qubits", 64))
        sp_k = int(arch.get("sparse_ngram_k", 16))
        ngram_params = int(arch.get("ngram_vocab_size", 262144)) * sp_k + vocab * (n_q + sp_k)
    elif bool(arch.get("use_ngram_hash", False)):
        ngram_params = int(arch.get("ngram_vocab_size", 262144)) * d
    else:
        ngram_params = 0

    if family == "classical_modded":
        hidden = int(arch.get("hidden_dim", CLASSICAL_MLP_EXPANSION_RATIO * d))
        untied = bool(arch.get("zero_init_residual_and_head", False))
        wte_params = vocab * d * (2 if untied else 1)
        ve_params = num_ve * vocab * d
        attn_layers = max(0, layers - len(skip_layers))
        attn_params = attn_layers * (4 * d * d)
        mlp_params = layers * (2 * d * hidden)
        unet_params = (layers // 2) * (d * d if unet_mode == "matrix" else (1 if unet_mode == "scalar_preblock" else d))
        total = wte_params + ve_params + ngram_params + attn_params + mlp_params + unet_params
        return round(total / 1e6, 2)

    seed_dim = int(arch.get("seed_dim", DEFAULT_QUANTUM_SEED_DIM))
    readout_mode = arch.get("readout_mode", "tied_stiefel")
    two_beam = bool(arch.get("overcomplete_two_beam", False))
    one_beam_frame = bool(arch.get("overcomplete_frame", False))
    rho = float(arch.get("frame_expansion", TWO_BEAM_DEFAULT_FRAME_EXPANSION))
    hidden = int(round(rho * d)) if (two_beam or one_beam_frame) else int(arch.get("hidden_dim", int(DEFAULT_FRAME_EXPANSION_RATIO * d)))

    if bool(arch.get("use_hierarchical_16qubit", False)):
        q_reg = int(arch.get("qubit_registers", 16))
        q_amp = int(arch.get("qubit_amplitudes", 32))
        n_hier = int(arch.get("num_higher_states", 256))
        emb_params = (
            vocab * (q_reg * q_amp) * 2
            + n_hier * (q_reg * q_amp + q_reg * n_hier + vocab)
            + q_reg * (q_amp * q_amp)
        )
    elif readout_mode == "asymmetric":
        emb_params = vocab * seed_dim + d * seed_dim + vocab * d
    elif readout_mode == "tied_vocab":
        emb_params = vocab * seed_dim + d * seed_dim + d * d
    else:
        emb_params = 2 * vocab * seed_dim + d * seed_dim + d * d

    density_layer_params = (d * d + int(arch.get("num_qubits", 64)) ** 2) if bool(arch.get("use_sparse_density_layer", False)) else 0
    ve_params = num_ve * vocab * d
    attn_layers = max(0, layers - len(skip_layers))
    attn_params = attn_layers * (4 * d * d)
    beams = 2 if (two_beam or not one_beam_frame) else 1
    mlp_params = layers * ((beams + 1) * d * hidden)
    adapter = arch.get("seed_adapter", "None")
    if adapter == "2BeamAdapter":
        adap_params = 2 * d * hidden + hidden * seed_dim
    elif adapter == "1BeamAdapter":
        adap_params = d * hidden + hidden * seed_dim
    else:
        adap_params = 0
    unet_params = (layers // 2) * (d * d if unet_mode == "matrix" else d)
    total = emb_params + ve_params + ngram_params + density_layer_params + attn_params + mlp_params + adap_params + unet_params
    return round(total / 1e6, 2)


def _build_cli_arg_parser() -> argparse.ArgumentParser:
    """Build non-exiting argument parser covering Waves 1–108 GPU/TPU fleet CLI flags."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--backend", type=str, default="cuda")
    parser.add_argument("--architecture", type=str, default="quantum_born")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--eval-every-tokens-m", type=float, default=50.0)
    parser.add_argument("--schedule", "--schedule-mode", dest="schedule", type=str, default="cosine")
    parser.add_argument("--wsd-decay-fraction", "--wsd-cooldown-frac", dest="wsd_decay_fraction", type=float, default=DEFAULT_WSD_DECAY_FRACTION)
    parser.add_argument("--wsd-min-lr-ratio", type=float, default=DEFAULT_WSD_MIN_LR_RATIO)
    parser.add_argument("--seq-curriculum", type=str, default="")
    parser.add_argument("--mtp-horizons", type=int, default=1)
    parser.add_argument("--mtp-weight", type=float, default=DEFAULT_MTP_WEIGHT)
    parser.add_argument("--mtp-stride", type=int, default=DEFAULT_MTP_STRIDE)
    parser.add_argument("--seed-dim", type=int, default=None)
    parser.add_argument("--stiefel-optimizer", type=str, default="standard")
    parser.add_argument("--kraus-beams", type=int, default=1)
    parser.add_argument("--fused-povm-tile-size", type=int, default=0)
    parser.add_argument("--overcomplete-frame", action="store_true")
    parser.add_argument("--overcomplete-seed-adapter", action="store_true")
    parser.add_argument("--overcomplete-two-beam", action="store_true")
    parser.add_argument("--two-beam-seed-adapter", action="store_true")
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--embed-dim", "--complex-dim", "--d-c", dest="embed_dim", type=int, default=1024)
    parser.add_argument("--num-heads", "--n-heads", dest="num_heads", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--frame-expansion", type=float, default=None)
    parser.add_argument("--readout-mode", type=str, default="tied_stiefel")
    parser.add_argument("--depth-scaled-residual", action="store_true")
    parser.add_argument("--dynamic-povm-beta", action="store_true")
    parser.add_argument("--ortho-decouple", action="store_true")
    parser.add_argument("--povm-log-prior", action="store_true")
    parser.add_argument("--gated-spherical-residual", action="store_true")
    parser.add_argument("--purified-born-attn", action="store_true")
    parser.add_argument("--zero-init-classical", action="store_true")
    parser.add_argument("--true-layer0-v-residual", action="store_true")
    parser.add_argument("--classical-stiefel-penalty", type=float, default=0.0)
    parser.add_argument("--batch-size", "--micro-batch-size", "--base-micro-batch", dest="batch_size", type=int, default=128)
    parser.add_argument("--max-batch-tokens", "--base-batch-tokens", dest="max_batch_tokens", type=int, default=0)
    parser.add_argument("--target-tokens", type=int, default=0)
    parser.add_argument("--cooldown-fraction", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN_VAL)
    parser.add_argument("--num-value-embeddings", "--num-ve-banks", dest="num_value_embeddings", type=int, default=0)
    parser.add_argument("--unet-skip-mode", type=str, default="matrix")
    parser.add_argument("--fused-qkv", "--use-fused-qkv", dest="use_fused_qkv", action="store_true")
    parser.add_argument("--skip-attn-layers", type=str, default="")
    parser.add_argument("--zero-half-rope", action="store_true")
    parser.add_argument("--doc-mask-attn", action="store_true")
    parser.add_argument("--sliding-window", type=int, default=0)
    parser.add_argument("--muon-momentum-warmup", type=int, default=0)
    parser.add_argument("--direct-chunked-ce", dest="direct_chunked_ce", action="store_true", default=False)
    parser.add_argument("--no-direct-chunked-ce", dest="direct_chunked_ce", action="store_false")
    parser.add_argument("--stage-shard-on-gpu", dest="stage_shard_on_gpu", action="store_true", default=False)
    parser.add_argument("--no-stage-shard-on-gpu", dest="stage_shard_on_gpu", action="store_false")
    parser.add_argument("--optimizer-mode", type=str, default="muon_adamw")
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--leaderboard-exact-classical", action="store_true")
    parser.add_argument("--progressive-window", action="store_true")
    parser.add_argument("--ppmi-svd-init", action="store_true")
    parser.add_argument("--ppmi-svd-shards", type=int, default=9)
    parser.add_argument("--ppmi-svd-alpha", type=float, default=0.65)
    parser.add_argument("--ngram-hash", action="store_true")
    parser.add_argument("--ngram-vocab-size", type=int, default=262144)
    parser.add_argument("--polar-express", action="store_true")
    parser.add_argument("--normuon", action="store_true")
    parser.add_argument("--twin-rail-muon", action="store_true")
    parser.add_argument("--cautious-wd", action="store_true")
    parser.add_argument("--tail-ema", action="store_true")
    parser.add_argument("--mudd-and-gates", action="store_true")
    parser.add_argument("--smear-gate", action="store_true")
    parser.add_argument("--tapered-mtp", action="store_true")
    parser.add_argument("--align-to-bos", action="store_true")
    parser.add_argument("--sampled-softmax-candidates", type=int, default=0)
    parser.add_argument("--embed-step-every", type=int, default=1)
    parser.add_argument("--fp8-linear", action="store_true")
    parser.add_argument("--sparse-64qubit", action="store_true")
    parser.add_argument("--num-qubits", type=int, default=64)
    parser.add_argument("--sparse-ngram-k", type=int, default=16)
    parser.add_argument("--sparse-density-layer", action="store_true")
    parser.add_argument("--density-matrix-rank", type=int, default=4)
    parser.add_argument("--no-fock-coupler", action="store_true")
    parser.add_argument("--hierarchical-16qubit", action="store_true")
    parser.add_argument("--qubit-registers", type=int, default=16)
    parser.add_argument("--qubit-amplitudes", type=int, default=32)
    parser.add_argument("--num-higher-states", type=int, default=256)
    parser.add_argument("--no-block-hierarchy-bridge", action="store_true")
    parser.add_argument("--no-bridge-causal-memory", "--embed-only-causal-memory", dest="no_bridge_causal_memory", action="store_true")
    parser.add_argument("--last-layer-softmax", action="store_true")
    parser.add_argument("--two-beam-kboson-readout", "--two-beam-kboson", dest="two_beam_kboson_readout", action="store_true")
    parser.add_argument("--diffuse-rank", type=int, default=16)
    parser.add_argument("--diffuse-schedule", type=str, default="free_decay")
    parser.add_argument("--lambda-diff-min", type=float, default=0.08)
    parser.add_argument("--lambda-diff-max", type=float, default=0.35)
    parser.add_argument("--lambda-diff-start", type=float, default=0.22)
    parser.add_argument("--lambda-diff-end", type=float, default=0.12)
    parser.add_argument("--contextual-purity-gain", type=float, default=0.20)
    parser.add_argument("--stereographic-lift", action="store_true")
    parser.add_argument("--cosine-phase-beam-gate", action="store_true")
    parser.add_argument(
        "--quadratic-diffuse-fidelity",
        "--quad-diffuse-weight",
        dest="quadratic_diffuse_fidelity",
        nargs="?",
        const=0.50,
        type=float,
        default=0.0,
    )
    parser.add_argument("--bipolar-kboson", action="store_true")
    parser.add_argument("--bipolar-hole-weight", type=float, default=0.85)
    parser.add_argument("--logit-softcap", type=float, default=DEFAULT_LOGIT_SOFTCAP)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    return parser


_CLI_PARSER = _build_cli_arg_parser()


def parse_cli_args_to_card_sections(cli_args: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Parse a fleet runner CLI string into `(architecture, optimization, data_and_batch)`."""
    tokens = shlex_split(cli_args or "")
    ns, _ = _CLI_PARSER.parse_known_args(tokens)

    family = str(ns.architecture)
    num_layers = int(ns.num_layers)
    embed_dim = int(ns.embed_dim)
    num_heads = int(ns.num_heads)
    head_dim = embed_dim // max(1, num_heads)

    skip_attn_layers = [
        int(tok.strip())
        for tok in str(ns.skip_attn_layers).split(",")
        for _ in (0,)
        if tok.strip() and tok.strip().lstrip("-").isdigit()
    ]

    if family == "classical_modded":
        hidden_dim = int(ns.hidden_dim) if ns.hidden_dim is not None else CLASSICAL_MLP_EXPANSION_RATIO * embed_dim
        frame_expansion = round(hidden_dim / max(1, embed_dim), 2)
        seed_dim = embed_dim
        if ns.leaderboard_exact_classical:
            readout_mode = "untied_softcap_15"
        else:
            readout_mode = "untied_softcap_30" if ns.zero_init_classical else "tied_softcap_30"
        seed_adapter = "None"
        d_ff_display = f"{hidden_dim} (ReLU^2 MLP)"
    else:
        if ns.frame_expansion is not None:
            frame_expansion = float(ns.frame_expansion)
        elif ns.overcomplete_two_beam or ns.overcomplete_frame:
            frame_expansion = TWO_BEAM_DEFAULT_FRAME_EXPANSION
        else:
            frame_expansion = DEFAULT_FRAME_EXPANSION_RATIO

        if ns.overcomplete_two_beam or ns.overcomplete_frame:
            hidden_dim = int(round(frame_expansion * embed_dim))
        elif ns.hidden_dim is not None:
            hidden_dim = int(ns.hidden_dim)
            frame_expansion = round(hidden_dim / max(1, embed_dim), 2)
        else:
            hidden_dim = int(round(DEFAULT_FRAME_EXPANSION_RATIO * embed_dim))

        if ns.two_beam_kboson_readout:
            readout_mode = (
                "two_beam_kboson_povm" if ns.hierarchical_16qubit else "two_beam_kboson"
            )
        elif ns.last_layer_softmax:
            readout_mode = (
                "calibrated_hierarchical_softmax" if ns.hierarchical_16qubit else "calibrated_softmax"
            )
        else:
            readout_mode = "hierarchical_povm" if ns.hierarchical_16qubit else str(ns.readout_mode)
        if ns.seed_dim is not None:
            seed_dim = int(ns.seed_dim)
        elif ns.hierarchical_16qubit:
            seed_dim = int(ns.qubit_registers) * int(ns.qubit_amplitudes)
        elif readout_mode == "asymmetric":
            seed_dim = embed_dim
        else:
            seed_dim = DEFAULT_QUANTUM_SEED_DIM

        if ns.two_beam_seed_adapter:
            seed_adapter = "2BeamAdapter"
        elif ns.overcomplete_seed_adapter:
            seed_adapter = "1BeamAdapter"
        else:
            seed_adapter = "None"

        if ns.sparse_density_layer:
            d_ff_display = f"Density{embed_dim}x{embed_dim} (4.19M, R={int(ns.density_matrix_rank)})"
        elif ns.overcomplete_two_beam:
            rho_int = int(frame_expansion) if frame_expansion.is_integer() else frame_expansion
            d_ff_display = f"{hidden_dim}x2 ({rho_int}d-TwoBeam)"
        elif ns.overcomplete_frame:
            d_ff_display = f"{hidden_dim} (1-Beam 2d-Frame)"
        else:
            d_ff_display = f"{hidden_dim}x2 (2-Beam Bilinear)"

    architecture: dict[str, Any] = {
        "family": family,
        "num_layers": num_layers,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "d_ff_display": d_ff_display,
        "frame_expansion": frame_expansion,
        "seed_dim": seed_dim,
        "params_M": 0.0,
        "readout_mode": readout_mode,
        "seed_adapter": seed_adapter,
        "zero_init_residual_and_head": bool(ns.zero_init_classical or ns.leaderboard_exact_classical),
        "depth_scaled_residual": bool(ns.depth_scaled_residual) and not bool(ns.leaderboard_exact_classical),
        "true_layer0_v_residual": bool(ns.true_layer0_v_residual) and not bool(ns.leaderboard_exact_classical),
        "num_value_embeddings": int(ns.num_value_embeddings),
        "unet_skip_mode": str(ns.unet_skip_mode),
        "use_fused_qkv": bool(ns.use_fused_qkv),
        "skip_attn_layers": skip_attn_layers,
        "zero_half_rope": bool(ns.zero_half_rope or ns.leaderboard_exact_classical),
        "doc_mask_attn": bool(ns.doc_mask_attn),
        "sliding_window": int(ns.sliding_window),
        "dynamic_povm_beta": bool(ns.dynamic_povm_beta),
        "ortho_decouple": bool(ns.ortho_decouple),
        "povm_log_prior": bool(ns.povm_log_prior),
        "gated_spherical_residual": bool(ns.gated_spherical_residual),
        "purified_born_attn": bool(ns.purified_born_attn),
        "overcomplete_two_beam": bool(ns.overcomplete_two_beam),
        "overcomplete_frame": bool(ns.overcomplete_frame or ns.overcomplete_two_beam),
        "kraus_beams": int(ns.kraus_beams),
        "mtp_horizons": int(ns.mtp_horizons),
        "ppmi_svd_init": bool(ns.ppmi_svd_init),
        "ppmi_svd_shards": int(ns.ppmi_svd_shards),
        "ppmi_svd_alpha": float(ns.ppmi_svd_alpha),
        "use_ngram_hash": bool(ns.ngram_hash),
        "ngram_vocab_size": int(ns.ngram_vocab_size),
        "use_mudd_and_gates": bool(ns.mudd_and_gates),
        "use_smear_gate": bool(ns.smear_gate),
        "fp8_linear": bool(ns.fp8_linear),
        "use_sparse_64qubit": bool(ns.sparse_64qubit),
        "num_qubits": int(ns.num_qubits),
        "sparse_ngram_k": int(ns.sparse_ngram_k),
        "use_sparse_density_layer": bool(ns.sparse_density_layer),
        "density_matrix_rank": int(ns.density_matrix_rank),
        "use_fock_coupler": not bool(ns.no_fock_coupler),
        "use_hierarchical_16qubit": bool(ns.hierarchical_16qubit),
        "qubit_registers": int(ns.qubit_registers),
        "qubit_amplitudes": int(ns.qubit_amplitudes),
        "num_higher_states": int(ns.num_higher_states),
        "use_block_hierarchy_bridge": not bool(ns.no_block_hierarchy_bridge),
        "bridge_causal_memory": not bool(ns.no_bridge_causal_memory),
        "use_last_layer_softmax": bool(ns.last_layer_softmax),
        "use_two_beam_kboson_readout": bool(ns.two_beam_kboson_readout),
        "two_beam_kboson_readout": bool(ns.two_beam_kboson_readout),
        "diffuse_rank": int(ns.diffuse_rank),
        "diffuse_schedule": str(ns.diffuse_schedule),
        "lambda_diff_min": float(ns.lambda_diff_min),
        "lambda_diff_max": float(ns.lambda_diff_max),
        "lambda_diff_start": float(ns.lambda_diff_start),
        "lambda_diff_end": float(ns.lambda_diff_end),
        "contextual_purity_gain": float(ns.contextual_purity_gain),
        "use_stereographic_lift": bool(ns.stereographic_lift),
        "stereographic_lift": bool(ns.stereographic_lift),
        "use_cosine_phase_beam_gate": bool(ns.cosine_phase_beam_gate),
        "cosine_phase_beam_gate": bool(ns.cosine_phase_beam_gate),
        "quadratic_diffuse_fidelity": float(ns.quadratic_diffuse_fidelity),
        "quad_diffuse_weight": float(ns.quadratic_diffuse_fidelity),
        "use_bipolar_kboson": bool(ns.bipolar_kboson),
        "bipolar_kboson": bool(ns.bipolar_kboson),
        "bipolar_hole_weight": float(ns.bipolar_hole_weight),
        "logit_softcap": float(ns.logit_softcap),
    }

    opt_mode = str(ns.optimizer_mode)
    if ns.stiefel_optimizer == "tangent" and opt_mode == "muon_adamw":
        opt_mode = "tangent_stiefel_muon"

    zero_init = bool(ns.zero_init_classical or ns.leaderboard_exact_classical)
    muon_lr_val = (
        float(ns.muon_lr)
        if ns.muon_lr is not None
        else (
            DEFAULT_MUON_LR_ADAMW
            if opt_mode == "pure_adamw"
            else (DEFAULT_MUON_LR_SGD if opt_mode == "sgd_nesterov" else DEFAULT_MUON_LR_QUANTUM)
        )
    )
    optimization: dict[str, Any] = {
        "optimizer_mode": opt_mode,
        "schedule": str(ns.schedule).lower(),
        "wsd_decay_fraction": float(ns.wsd_decay_fraction),
        "wsd_min_lr_ratio": float(ns.wsd_min_lr_ratio),
        "muon_lr": muon_lr_val,
        "muon_momentum": DEFAULT_MUON_MOMENTUM,
        "muon_momentum_warmup_steps": int(ns.muon_momentum_warmup),
        "batched_newton_schulz": opt_mode not in ("pure_adamw", "sgd_nesterov"),
        "polar_method": "polar_express" if ns.polar_express else "newton_schulz",
        "use_normuon": bool(ns.normuon),
        "use_twin_rail": bool(ns.twin_rail_muon),
        "cautious_wd": bool(ns.cautious_wd),
        "tail_ema": bool(ns.tail_ema),
        "tapered_mtp": bool(ns.tapered_mtp),
        "sampled_softmax_candidates": int(ns.sampled_softmax_candidates),
        "embed_step_every": int(ns.embed_step_every),
        "stiefel_penalty": float(ns.classical_stiefel_penalty) if family == "classical_modded" else 0.01,
        "adamw_lr_wte": 0.20 if (family == "classical_modded" and zero_init) else 0.004,
        "adamw_lr_head": 0.008 if ((family == "classical_modded" and zero_init) or bool(ns.last_layer_softmax)) else 0.004,
        "adamw_lr_scalar": 0.02 if (family == "classical_modded" and zero_init) else 0.004,
        "direct_chunked_ce": bool(ns.direct_chunked_ce),
        "stage_shard_on_gpu": bool(ns.stage_shard_on_gpu),
    }

    if ns.leaderboard_exact_classical:
        architecture["leaderboard_exact_classical"] = True
        architecture["logit_softcap"] = DEFAULT_LOGIT_SOFTCAP
        architecture["attn_scale"] = DEFAULT_CLASSICAL_ATTN_SCALE
        architecture["rope_base"] = DEFAULT_CLASSICAL_ROPE_BASE
        architecture["unet_skip_mode"] = "scalar_preblock"
        architecture["skip_attn_layers"] = skip_attn_layers if skip_attn_layers else [7]
        architecture["num_value_embeddings"] = (
            int(ns.num_value_embeddings) if int(ns.num_value_embeddings) > 0 else DEFAULT_CLASSICAL_NUM_VE
        )
        architecture["use_fused_qkv"] = True
        optimization["ema_momentum"] = True
        optimization["weight_decay"] = 0.0
        optimization["muon_lr"] = (
            float(ns.muon_lr)
            if "--muon-lr" in cli_args and ns.muon_lr is not None
            else DEFAULT_MUON_LR_CLASSICAL_LEADERBOARD
        )
        optimization["adam_wte_lr"] = 0.6
        optimization["adam_scalar_lr"] = 0.04
        optimization["adam_head_lr"] = 0.008
        optimization["adamw_lr_wte"] = 0.6
        optimization["adamw_lr_scalar"] = 0.04
        optimization["adamw_lr_head"] = 0.008
        optimization["warmup_steps"] = 0

    if ns.progressive_window:
        architecture["progressive_window"] = True
        architecture["progressive_window_schedule"] = "128->1792 (long/short)"
        if int(architecture.get("sliding_window", 0)) <= 0:
            architecture["sliding_window"] = 128

    architecture["params_M"] = _estimate_params_m(architecture)
    architecture["params_M_est"] = architecture["params_M"]

    if ns.cooldown_fraction is not None:
        optimization["wsd_decay_fraction"] = float(ns.cooldown_fraction)
        optimization["schedule"] = "wsd"

    seq_len_train = int(ns.seq_len)
    batch_size = int(ns.batch_size)
    grad_accum = int(ns.grad_accum)
    tokens_per_step = int(ns.max_batch_tokens) if int(ns.max_batch_tokens) > 0 else (batch_size * seq_len_train * grad_accum)
    num_shards = int(ns.num_shards)
    epochs = int(ns.epochs)
    target_tokens_m = (
        round(float(ns.target_tokens) / 1e6, 2)
        if int(ns.target_tokens) > 0
        else round(float(num_shards * epochs * DEFAULT_SHARD_TOKENS_M), 1)
    )

    data_and_batch: dict[str, Any] = {
        "dataset": "FineWeb10B (GPT-2 Vocab 50,304 / Active Val Vocab 50,257)",
        "num_shards": num_shards,
        "epochs": epochs,
        "target_tokens_M": target_tokens_m,
        "seq_len_train": seq_len_train,
        "seq_len_val": DEFAULT_SEQ_LEN_VAL,
        "val_tokens": int(ns.val_tokens),
        "val_vocab_size": FINEWEB_ACTIVE_VAL_VOCAB_SIZE,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "align_to_bos": bool(ns.align_to_bos),
    }
    return architecture, optimization, data_and_batch


def _infer_legacy_cli_args(entry: dict[str, Any]) -> str:
    """Synthesize representative CLI arguments for historical Wave 1–5 `FLEET_SPECS` entries."""
    key = str(entry.get("key", ""))
    label = str(entry.get("label", ""))
    kind = str(entry.get("kind", "gpu"))
    backend = "tpu" if kind == "tpu" else "cuda"
    parts = [f"--backend {backend}"]

    if "classical" in key or "Classical" in label:
        parts.append("--architecture classical_modded")
    else:
        parts.append("--architecture quantum_born")

    if any(
        p in key
        for p in (
            "w4_900m_",
            "w5_900m_",
            "w6_900m_",
            "w7_900m_",
            "w8_900m_",
            "w9_900m_",
            "w10_900m_",
            "w11_900m_",
            "w12_900m_",
            "w13_900m_",
        )
    ) or "900M" in label:
        parts.append("--epochs 1 --num-shards 9 --eval-every-tokens-m 50.0")
    elif "5ep" in key or "5-Epoch" in label or "500M" in label:
        parts.append("--epochs 5 --num-shards 1")
    else:
        parts.append("--epochs 3 --num-shards 1")

    if "wsd" in key.lower() or "WSD" in label:
        parts.append("--schedule wsd")
    else:
        parts.append("--schedule cosine")

    m_seed = re.search(r"(?:D_seed=|seed|D)(\d+)", label + " " + key)
    if m_seed:
        parts.append(f"--seed-dim {m_seed.group(1)}")

    m_layers = re.search(r"\bL=(\d+)", label)
    if m_layers:
        parts.append(f"--num-layers {m_layers.group(1)}")
    elif "deep12" in key or "12L" in key:
        parts.append("--num-layers 12")
    elif "deep9" in key:
        parts.append("--num-layers 9")
    elif "tied10" in key:
        parts.append("--num-layers 10")

    m_dim = re.search(r"\bd=(\d+)", label)
    if m_dim:
        parts.append(f"--embed-dim {m_dim.group(1)}")
    elif "wide1536" in key:
        parts.append("--embed-dim 1536 --num-heads 24")

    if "4096x2" in label or "frame4d" in key:
        parts.append("--overcomplete-two-beam --frame-expansion 4.0")
    elif "3072x2" in label or "frame3d" in key:
        parts.append("--overcomplete-two-beam --frame-expansion 3.0")
    elif "2048x2" in label or "OvercompleteTwoBeam" in label or "2beam_frame" in key:
        parts.append("--overcomplete-two-beam --frame-expansion 2.0")
    elif "Overcomplete 2d Frame" in label or "frame256" in key or "frame_wsd" in key:
        parts.append("--overcomplete-frame --frame-expansion 2.0")

    if "2BeamAdapter" in label or "TwoBeamSeedAdapter" in label or "full_synergy" in key or "2beam_seed" in key:
        parts.append("--two-beam-seed-adapter")
    elif "SeedAdapter" in label or "adapter" in key:
        parts.append("--overcomplete-seed-adapter")

    if "Asymmetric" in label or "asym1024" in key:
        parts.append("--readout-mode asymmetric")
    elif "tied_vocab" in label or "tied10" in key:
        parts.append("--readout-mode tied_vocab")

    if "DepthRes" in label or "Depth-Scaled" in label:
        parts.append("--depth-scaled-residual")
    if "DynamicBeta" in label or "dynbeta" in key:
        parts.append("--dynamic-povm-beta")
    if "EarlyFix" in label or "earlyfix" in key:
        parts.append("--ortho-decouple --povm-log-prior --gated-spherical-residual --purified-born-attn")
    if "ZeroInit" in label or "zeroinit" in key:
        parts.append("--zero-init-classical")
    if "Layer0-V" in label or "layer0v" in key:
        parts.append("--true-layer0-v-residual")
    if "Tangent" in label:
        parts.append("--stiefel-optimizer tangent")
    if "MTP=3" in label:
        parts.append("--mtp-horizons 3")
    if "K=4" in label:
        parts.append("--kraus-beams 4")

    return " ".join(parts)


__all__ = [
    "WAVE_DEFAULT_LABELS",
    "WAVE_DEFAULT_PLANS",
    "_CLI_PARSER",
    "_build_cli_arg_parser",
    "_estimate_params_m",
    "_infer_legacy_cli_args",
    "parse_cli_args_to_card_sections",
]
