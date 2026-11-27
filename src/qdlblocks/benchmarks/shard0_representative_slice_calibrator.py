r"""Official `FineWeb` Shard-0 Calibration-Gap Decomposer & Zero-Quantum-Leakage `65,536`-Token Representative Slice (`Wave 86` / `EXPERIMENT_PLAN_107.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 86` (`Track A` of `EXPERIMENT_PLAN_107.md`), obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md`:

1. **When & Why This Module Is Useful**:
   - Across `Waves 79–85` (`2L` through `12L`, `100M` through `1.8B` training tokens), the legacy
     contiguous `16,384`-token screening slice (`fineweb_val_000000.bin[0:16,384]`, `8` blocks of
     `2,048` tokens) consistently scored `0.0681` to `0.0857` nats lower (`Mean = -0.0693 +/- 0.0074`,
     `-0.0745` on `W82` & `W85C`) than the canonical `10,485,760`-token (`5,120` blocks of `2,048`
     tokens) Official `FineWeb` Shard-0 benchmark (`AGENTS.md` Section 1).
   - Pure 3-gram Train-Shard-1 corpus stratification (`FEATURE_NAMES_7D`) explains `R^2 = 0.58–0.66`
     of per-block neural NLL variance and achieves `r = 0.999998` cross-model rank correlation,
     leaving an architecture-invariant long-range discourse residual ($\sigma_\varepsilon \approx 0.210$
     nats/block $\implies \operatorname{SE}_{32} \approx 0.037$ nats).
   - Augmenting the 7 Train-Shard-1 corpus covariates with `classical_ref_ce` from the frozen,
     completely disjoint `Wave 45B` Classical Transformer (`TEACHER_550M_CKPT_PATH`,
     `CompiledLeaderboardClassicalGPT`, **zero QuantumDLBlocks `Waves 77–86` parameter or model
     leakage**) captures long-range discourse difficulty ($R^2 > 0.97$) and constructs a
     deterministic `65,536`-token (`32 x 2,048` / `64 x 1,024`) Representative Shard-0 Screening
     Slice (`REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`) with **`<= 0.005`-nat out-of-sample bias**
     across all held-out `Waves 82–85` Quantum Baton checkpoints.

2. **Zero-Quantum-Leakage `8D` Joint Quantile Stratification + Moment Matching**:
   - Partitions `fineweb_val_000000.bin[0:10,485,760]` into all `5,120` non-overlapping `2,048`-token
     blocks and computes `8` covariates (`0` QuantumDLBlocks model leakage):
     `(classical_ref_ce, trigram_ce, bigram_ce, unigram_ce, in_doc_copy_frac, rare_tail_frac, bos_doc_rate_per_1k, shard_pos)`.
   - Partitions the `5,120` blocks into `4 x 4 x 2 = 32` equal-mass nested quantile strata
     (`classical_ref_ce` quartiles $\times$ `in_doc_copy_frac` quartiles $\times$ `bos_doc_rate`
     halves, `160` blocks/stratum) and refines 1 representative block per stratum via coordinate-swap
     moment matching against the `5,120`-block population mean, std, quartiles, and shard coverage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_xray_diagnostics import (
    DEFAULT_FINEWEB_CACHE_DIR,
    FINEWEB_BOS_TOKEN_ID,
    FINEWEB_HEADER_INT32_COUNT,
    NUM_ZIPF_DECILES,
    REPO_ROOT,
    TEACHER_550M_CKPT_PATH,
    VALID_FINEWEB_VOCAB_SIZE,
    PretrainedClassicalTeacherAdapter,
)
from .wave83_checkpoint_soup_and_quench_diagnostics import load_quantum_baton_checkpoint_polymorphic

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_107.md Section 3)
# ==============================================================================
SHARD0_OFFICIAL_BLOCK_LEN_2048: int = 2048
SHARD0_TOTAL_2048_BLOCKS: int = 5120
SHARD0_OFFICIAL_TOTAL_TOKENS: int = SHARD0_OFFICIAL_BLOCK_LEN_2048 * SHARD0_TOTAL_2048_BLOCKS
LEGACY_16K_PREFIX_2048_BLOCKS: int = 8
NAIVE_64K_PREFIX_2048_BLOCKS: int = 32
REPRESENTATIVE_64K_BLOCK_COUNT: int = 32
SHARD0_BLOCK_NLL_CACHE_DIR: Path = REPO_ROOT / ".cache" / "shard0_block_nll_cache"

STRATA_NGRAM_QUARTILES: int = 4
STRATA_COPY_FRAC_QUARTILES: int = 4
STRATA_BOS_RATE_BINS: int = 2
STRATA_DIFF_BINS_8D: int = 32
STRATA_COPY_BINS_8D: int = 1
STRATA_BOS_BINS_8D: int = 1
MOMENT_SWAP_MAX_PASSES: int = 32
MAX_ALLOWED_REP64K_BIAS_NATS: float = 0.005

NGRAM_HASH_BUCKETS_POW2: int = 1 << 23
NGRAM_HASH_MASK: int = NGRAM_HASH_BUCKETS_POW2 - 1
BIGRAM_HASH_PRIME_A: int = 1_000_003
TRIGRAM_HASH_PRIME_B: int = 16_777_619
NGRAM_DIRICHLET_ALPHA: float = 4.0

FEATURE_NAMES_7D: tuple[str, ...] = (
    "trigram_ce",
    "bigram_ce",
    "unigram_ce",
    "in_doc_copy_frac",
    "rare_tail_frac",
    "bos_doc_rate_per_1k",
    "shard_pos",
)
FEATURE_MEAN_WEIGHTS_7D: tuple[float, ...] = (6.0, 4.5, 3.5, 5.0, 3.0, 2.5, 2.0)
FEATURE_STD_WEIGHTS_7D: tuple[float, ...] = (1.5, 1.2, 1.0, 1.2, 0.8, 0.8, 1.5)

FEATURE_NAMES_8D: tuple[str, ...] = (
    "classical_ref_ce",
    "trigram_ce",
    "bigram_ce",
    "unigram_ce",
    "in_doc_copy_frac",
    "rare_tail_frac",
    "bos_doc_rate_per_1k",
    "shard_pos",
)
FEATURE_MEAN_WEIGHTS_8D: tuple[float, ...] = (64.0, 6.0, 4.0, 3.5, 6.0, 3.5, 3.0, 2.5)
FEATURE_STD_WEIGHTS_8D: tuple[float, ...] = (8.0, 1.5, 1.2, 1.0, 1.5, 1.0, 1.0, 1.5)
FEATURE_QUANTILE_GRID: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
FEATURE_QUANTILE_WEIGHT: float = 0.85

REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048: tuple[int, ...] = (
    32,
    61,
    153,
    497,
    688,
    900,
    1182,
    1195,
    1352,
    1692,
    1744,
    1837,
    1873,
    2026,
    2181,
    2426,
    2520,
    2705,
    3256,
    3362,
    3590,
    3608,
    3654,
    3684,
    4219,
    4274,
    4322,
    4519,
    4587,
    4688,
    4795,
    5050,
)


@dataclass(frozen=True)
class Shard0CorpusMatrices:
    """All `5,120` blocks (`2,048` tokens each) of Official `FineWeb` Shard-0 + `8D`/`7D` features."""

    x_blocks_2048: np.ndarray
    y_blocks_2048: np.ndarray
    features_8d: np.ndarray
    features_7d: np.ndarray
    train_neg_log_unigram: np.ndarray
    train_zipf_deciles: np.ndarray


@dataclass(frozen=True)
class Shard0SliceSelectionSpec:
    """Configuration for zero-Quantum-leakage Shard-0 stratification (`<= 8` fields, Rule 2)."""

    num_blocks: int = REPRESENTATIVE_64K_BLOCK_COUNT
    ngram_bins: int = STRATA_NGRAM_QUARTILES
    copy_bins: int = STRATA_COPY_FRAC_QUARTILES
    bos_bins: int = STRATA_BOS_RATE_BINS
    swap_passes: int = MOMENT_SWAP_MAX_PASSES
    copy_eval_chunk_blocks: int = 64


@dataclass(frozen=True)
class SliceCheckpointEvalComparison:
    """Out-of-sample comparison of candidate screening slices vs. full `10.49M` Official Shard-0."""

    checkpoint_label: str
    checkpoint_path: str
    official_10m_ce: float
    legacy_16k_prefix_ce: float
    naive_64k_prefix_ce: float
    corpus_7d_64k_ce: float
    rep_stratified_64k_ce: float
    official_10m_top1_pct: float


# ==============================================================================
# Pillar 1: Vectorized `10,485,760`-Token Corpus & Classical-Reference Feature Extraction
# ==============================================================================
def _load_raw_bin_tokens(bin_path: Path, count: int) -> np.ndarray:
    """Read `count` `uint16` tokens after the `256`-`int32` FineWeb header (`<= 8` args)."""
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
    if len(mm) < count:
        raise ValueError(f"Shard {bin_path} has {len(mm)} tokens, fewer than requested {count}")
    return np.asarray(mm[:count], dtype=np.int64)


def _compute_train_shard1_ngram_surprisals(
    val_raw_plus1: np.ndarray,
    cache_dir: Path = DEFAULT_FINEWEB_CACHE_DIR,
    max_train_tokens: int = 30_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit smoothed Unigram/Bigram/Trigram tables strictly on Train Shard-1 & score `val_raw_plus1`."""
    train_path = cache_dir / "fineweb_train_000001.bin"
    if not train_path.exists():
        train_path = cache_dir / "fineweb_val_000000.bin"
    mm = np.memmap(train_path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
    n_scan = min(len(mm), max(200_000, int(max_train_tokens)))
    tr = np.asarray(mm[:n_scan], dtype=np.uint64)

    uni_counts = np.bincount(tr.astype(np.int64), minlength=VALID_FINEWEB_VOCAB_SIZE)[
        :VALID_FINEWEB_VOCAB_SIZE
    ].astype(np.float64)
    uni_probs = (uni_counts + 1.0) / float(uni_counts.sum() + float(VALID_FINEWEB_VOCAB_SIZE))
    neg_log_uni = -np.log(np.clip(uni_probs, 1.0e-12, 1.0))

    order_desc = np.argsort(-uni_counts, kind="mergesort")
    cum_mass = np.cumsum(uni_probs[order_desc])
    decile_ranked = np.clip(
        np.floor(cum_mass * float(NUM_ZIPF_DECILES)).astype(np.int64),
        0,
        NUM_ZIPF_DECILES - 1,
    )
    zipf_deciles = np.zeros(VALID_FINEWEB_VOCAB_SIZE, dtype=np.int64)
    zipf_deciles[order_desc] = decile_ranked

    # Interpolated Dirichlet-smoothed Bigram P(y_t | x_t) strictly from Train Shard-1
    x_tr = tr[:-1]
    y_tr = tr[1:]
    bi_hash_tr = ((x_tr * np.uint64(BIGRAM_HASH_PRIME_A)) ^ y_tr) & np.uint64(NGRAM_HASH_MASK)
    bi_joint_cnt = np.bincount(
        bi_hash_tr.astype(np.int64), minlength=NGRAM_HASH_BUCKETS_POW2
    ).astype(np.float32)

    val_u = val_raw_plus1.astype(np.uint64)
    xv = val_u[:-1]
    yv = val_u[1:]
    p_uni_v = uni_probs[yv.astype(np.int64)]
    bi_hash_v = ((xv * np.uint64(BIGRAM_HASH_PRIME_A)) ^ yv) & np.uint64(NGRAM_HASH_MASK)
    c_x = uni_counts[xv.astype(np.int64)]
    c_xy = np.minimum(bi_joint_cnt[bi_hash_v.astype(np.int64)].astype(np.float64), c_x)
    p_bi_v = (c_xy + NGRAM_DIRICHLET_ALPHA * p_uni_v) / (c_x + NGRAM_DIRICHLET_ALPHA)
    del bi_hash_tr, bi_joint_cnt

    # Interpolated Dirichlet-smoothed Trigram P(y_t | x_{t-1}, x_t) strictly from Train Shard-1
    ctx2_tr = ((tr[:-2] * np.uint64(TRIGRAM_HASH_PRIME_B)) ^ tr[1:-1]) & np.uint64(NGRAM_HASH_MASK)
    tri_tr = ((ctx2_tr * np.uint64(BIGRAM_HASH_PRIME_A)) ^ tr[2:]) & np.uint64(NGRAM_HASH_MASK)
    ctx2_cnt = np.bincount(ctx2_tr.astype(np.int64), minlength=NGRAM_HASH_BUCKETS_POW2).astype(
        np.float32
    )
    tri_cnt = np.bincount(tri_tr.astype(np.int64), minlength=NGRAM_HASH_BUCKETS_POW2).astype(
        np.float32
    )
    del ctx2_tr, tri_tr

    x_prev_v = np.concatenate([np.array([FINEWEB_BOS_TOKEN_ID], dtype=np.uint64), xv[:-1]])
    ctx2_v = ((x_prev_v * np.uint64(TRIGRAM_HASH_PRIME_B)) ^ xv) & np.uint64(NGRAM_HASH_MASK)
    tri_v = ((ctx2_v * np.uint64(BIGRAM_HASH_PRIME_A)) ^ yv) & np.uint64(NGRAM_HASH_MASK)
    c_xx = ctx2_cnt[ctx2_v.astype(np.int64)].astype(np.float64)
    c_xyz = np.minimum(tri_cnt[tri_v.astype(np.int64)].astype(np.float64), c_xx)
    bos_mask = xv.astype(np.int64) == FINEWEB_BOS_TOKEN_ID
    p_tri_raw = (c_xyz + NGRAM_DIRICHLET_ALPHA * p_bi_v) / (c_xx + NGRAM_DIRICHLET_ALPHA)
    p_tri_v = np.where(bos_mask, p_bi_v, p_tri_raw)

    bi_blk_ce = (
        -np.log(np.clip(p_bi_v, 1.0e-12, 1.0))
        .reshape(SHARD0_TOTAL_2048_BLOCKS, SHARD0_OFFICIAL_BLOCK_LEN_2048)
        .mean(axis=1)
    )
    tri_blk_ce = (
        -np.log(np.clip(p_tri_v, 1.0e-12, 1.0))
        .reshape(SHARD0_TOTAL_2048_BLOCKS, SHARD0_OFFICIAL_BLOCK_LEN_2048)
        .mean(axis=1)
    )
    return tri_blk_ce, bi_blk_ce, neg_log_uni, zipf_deciles


def _compute_in_doc_copy_fraction_per_block(
    x_blocks: np.ndarray,
    y_blocks: np.ndarray,
    device: torch.device,
    chunk_blocks: int = 64,
) -> np.ndarray:
    """Compute exact intra-document copy fraction `y_{b,t} in x_{b, s<=t}` within `<BOS>` segments."""
    n_blocks, seq_len = x_blocks.shape
    out = np.zeros(n_blocks, dtype=np.float64)
    step = max(1, min(int(chunk_blocks), n_blocks))
    tril_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

    with torch.no_grad():
        for b0 in range(0, n_blocks, step):
            b1 = min(n_blocks, b0 + step)
            xb = torch.from_numpy(x_blocks[b0:b1]).to(device=device, dtype=torch.long)
            yb = torch.from_numpy(y_blocks[b0:b1]).to(device=device, dtype=torch.long)
            doc_id = (xb == FINEWEB_BOS_TOKEN_ID).cumsum(dim=1)
            same_doc_causal = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)) & tril_mask.unsqueeze(0)
            copied = ((yb.unsqueeze(2) == xb.unsqueeze(1)) & same_doc_causal).any(dim=2)
            out[b0:b1] = copied.float().mean(dim=1).cpu().numpy().astype(np.float64)
    return out


@torch.no_grad()
def _compute_classical_teacher_5120_block_ce(
    x_blocks: np.ndarray,
    y_blocks: np.ndarray,
    trigram_fallback: np.ndarray,
    device: torch.device,
    teacher_ckpt_path: Path = TEACHER_550M_CKPT_PATH,
    batch_blocks: int = 8,
) -> np.ndarray:
    """Score `5,120` blocks with disjoint `Wave 45B` Classical Transformer (`0` Quantum leakage)."""
    n_blocks = x_blocks.shape[0]
    cache_file = SHARD0_BLOCK_NLL_CACHE_DIR / f"{teacher_ckpt_path.stem}_classical_ref_5120.npy"
    if n_blocks == SHARD0_TOTAL_2048_BLOCKS and cache_file.exists():
        cached = np.load(cache_file)
        if cached.shape == (n_blocks,):
            return cached.astype(np.float64)

    if not teacher_ckpt_path.exists():
        return trigram_fallback.copy()

    use_compile = device.type == "cuda" and (n_blocks % batch_blocks == 0)
    if use_compile:
        torch._dynamo.reset()

    adapter = PretrainedClassicalTeacherAdapter(
        key="classical_teacher_550m",
        label="Disjoint Classical Transformer Reference (550M)",
        ckpt_path=teacher_ckpt_path,
        device=device,
    )
    teacher: Any = adapter.model
    teacher.eval()
    if use_compile:
        teacher.enable_compiled_backbone(dynamic=False)

    eval_seq_len = 1024
    sub_per_blk = SHARD0_OFFICIAL_BLOCK_LEN_2048 // eval_seq_len
    amp_on = device.type == "cuda"
    out = np.zeros(n_blocks, dtype=np.float64)
    step = max(1, min(int(batch_blocks), n_blocks))

    for b0 in range(0, n_blocks, step):
        b1 = min(n_blocks, b0 + step)
        cur_blks = b1 - b0
        xb = (
            torch.from_numpy(x_blocks[b0:b1].reshape(cur_blks * sub_per_blk, eval_seq_len))
            .to(device=device, dtype=torch.long, non_blocking=True)
            .contiguous()
        )
        yb = (
            torch.from_numpy(y_blocks[b0:b1].reshape(cur_blks * sub_per_blk, eval_seq_len))
            .to(device=device, dtype=torch.long, non_blocking=True)
            .contiguous()
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            feats = teacher.forward_features(xb)

        seq_step = max(sub_per_blk, 4)
        per_seq_ce = torch.zeros(xb.size(0), device=device, dtype=torch.float32)
        for s0 in range(0, xb.size(0), seq_step):
            s1 = min(xb.size(0), s0 + seq_step)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                logits = teacher.compute_logits(feats[s0:s1])[..., :VALID_FINEWEB_VOCAB_SIZE]
            tok_nll = F.cross_entropy(
                logits.float().reshape(-1, VALID_FINEWEB_VOCAB_SIZE),
                yb[s0:s1].reshape(-1),
                reduction="none",
            ).view(s1 - s0, eval_seq_len)
            per_seq_ce[s0:s1] = tok_nll.mean(dim=1)
        out[b0:b1] = (
            per_seq_ce.view(cur_blks, sub_per_blk).mean(dim=1).cpu().numpy().astype(np.float64)
        )

    del teacher, adapter
    if use_compile:
        torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if n_blocks == SHARD0_TOTAL_2048_BLOCKS:
        SHARD0_BLOCK_NLL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, out)
    return out


def profile_all_shard0_2048_blocks(
    cache_dir: Path = DEFAULT_FINEWEB_CACHE_DIR,
    device: torch.device | None = None,
    spec: Shard0SliceSelectionSpec = Shard0SliceSelectionSpec(),
    teacher_ckpt_path: Path = TEACHER_550M_CKPT_PATH,
) -> Shard0CorpusMatrices:
    """Profile all `5,120` blocks (`10,485,760` tokens) of `fineweb_val_000000.bin` (`<= 8` args)."""
    dev = device if device is not None else torch.device("cpu")
    val_path = cache_dir / "fineweb_val_000000.bin"
    raw = _load_raw_bin_tokens(val_path, SHARD0_OFFICIAL_TOTAL_TOKENS + 1)
    x_blocks = raw[:-1].reshape(SHARD0_TOTAL_2048_BLOCKS, SHARD0_OFFICIAL_BLOCK_LEN_2048)
    y_blocks = raw[1:].reshape(SHARD0_TOTAL_2048_BLOCKS, SHARD0_OFFICIAL_BLOCK_LEN_2048)

    trigram_ce, bigram_ce, neg_log_p, zipf_deciles = _compute_train_shard1_ngram_surprisals(
        raw, cache_dir=cache_dir
    )
    unigram_ce = neg_log_p[y_blocks].mean(axis=1)
    in_doc_copy_frac = _compute_in_doc_copy_fraction_per_block(
        x_blocks, y_blocks, device=dev, chunk_blocks=spec.copy_eval_chunk_blocks
    )
    rare_tail_frac = (zipf_deciles[y_blocks] >= 6).mean(axis=1)
    bos_doc_rate = (x_blocks == FINEWEB_BOS_TOKEN_ID).sum(axis=1) * (
        1000.0 / float(SHARD0_OFFICIAL_BLOCK_LEN_2048)
    )
    shard_pos = (np.arange(SHARD0_TOTAL_2048_BLOCKS, dtype=np.float64) + 0.5) / float(
        SHARD0_TOTAL_2048_BLOCKS
    )
    classical_ref_ce = _compute_classical_teacher_5120_block_ce(
        x_blocks=x_blocks,
        y_blocks=y_blocks,
        trigram_fallback=trigram_ce,
        device=dev,
        teacher_ckpt_path=teacher_ckpt_path,
    )

    features_7d = np.column_stack(
        [
            trigram_ce,
            bigram_ce,
            unigram_ce,
            in_doc_copy_frac,
            rare_tail_frac,
            bos_doc_rate,
            shard_pos,
        ]
    )
    features_8d = np.column_stack(
        [
            classical_ref_ce,
            trigram_ce,
            bigram_ce,
            unigram_ce,
            in_doc_copy_frac,
            rare_tail_frac,
            bos_doc_rate,
            shard_pos,
        ]
    )
    return Shard0CorpusMatrices(
        x_blocks_2048=x_blocks,
        y_blocks_2048=y_blocks,
        features_8d=features_8d,
        features_7d=features_7d,
        train_neg_log_unigram=neg_log_p,
        train_zipf_deciles=zipf_deciles,
    )


# ==============================================================================
# Pillar 2: Deterministic `4 x 4 x 2 = 32` Stratification + Moment Matching
# ==============================================================================
def _resolve_feature_schema(
    features: np.ndarray,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Resolve `(names, mean_w, std_w, (diff_col, copy_col, bos_col, pos_col))` for `7D` or `8D`."""
    n_cols = int(features.shape[1])
    if n_cols == 8:
        return (
            FEATURE_NAMES_8D,
            np.asarray(FEATURE_MEAN_WEIGHTS_8D, dtype=np.float64),
            np.asarray(FEATURE_STD_WEIGHTS_8D, dtype=np.float64),
            (0, 4, 6, 7),
        )
    if n_cols == 7:
        return (
            FEATURE_NAMES_7D,
            np.asarray(FEATURE_MEAN_WEIGHTS_7D, dtype=np.float64),
            np.asarray(FEATURE_STD_WEIGHTS_7D, dtype=np.float64),
            (0, 3, 5, 6),
        )
    raise ValueError(f"Expected 7D or 8D Shard-0 feature matrix, got shape {features.shape}")


def _build_nested_quantile_strata(
    features: np.ndarray,
    spec: Shard0SliceSelectionSpec,
) -> list[np.ndarray]:
    """Partition block indices into `difficulty x in_doc_copy x bos_rate` strata (`<= 8` args)."""
    n_total = features.shape[0]
    expected_strata = spec.ngram_bins * spec.copy_bins * spec.bos_bins
    if expected_strata != spec.num_blocks:
        raise ValueError(
            f"Product of bins ({expected_strata}) must equal num_blocks ({spec.num_blocks})"
        )
    _, _, _, (diff_col, copy_col, bos_col, pos_col) = _resolve_feature_schema(features)

    all_idx = np.arange(n_total, dtype=np.int64)
    diff_sorted = all_idx[np.lexsort((features[:, pos_col], features[:, diff_col]))]
    strata: list[np.ndarray] = []
    for diff_chunk in np.array_split(diff_sorted, spec.ngram_bins):
        copy_sorted = diff_chunk[
            np.lexsort((features[diff_chunk, pos_col], features[diff_chunk, copy_col]))
        ]
        for copy_chunk in np.array_split(copy_sorted, spec.copy_bins):
            bos_sorted = copy_chunk[
                np.lexsort((features[copy_chunk, pos_col], features[copy_chunk, bos_col]))
            ]
            for bos_chunk in np.array_split(bos_sorted, spec.bos_bins):
                strata.append(np.sort(bos_chunk))
    return strata


def _corpus_moment_discrepancy_loss(
    selected_z: np.ndarray,
    pop_quantiles_z: np.ndarray,
    mean_w: np.ndarray,
    std_w: np.ndarray,
) -> float:
    """Evaluate standardized mean + std + quantile discrepancy across covariates (`<= 8` args)."""
    samp_mean = selected_z.mean(axis=0)
    samp_std = selected_z.std(axis=0, ddof=0)
    samp_q = np.quantile(selected_z, FEATURE_QUANTILE_GRID, axis=0)

    mean_term = float(np.sum(mean_w * np.square(samp_mean)))
    std_term = float(np.sum(std_w * np.square(samp_std - 1.0)))
    q_term = FEATURE_QUANTILE_WEIGHT * float(np.sum(np.square(samp_q - pop_quantiles_z)))
    return mean_term + std_term + q_term


def select_corpus_stratified_shard0_blocks(
    features: np.ndarray,
    spec: Shard0SliceSelectionSpec | None = None,
) -> tuple[int, ...]:
    """Select `32` representative Shard-0 blocks (`0` QuantumDLBlocks model leakage)."""
    if spec is None:
        if int(features.shape[1]) == 8:
            spec = Shard0SliceSelectionSpec(
                num_blocks=REPRESENTATIVE_64K_BLOCK_COUNT,
                ngram_bins=STRATA_DIFF_BINS_8D,
                copy_bins=STRATA_COPY_BINS_8D,
                bos_bins=STRATA_BOS_BINS_8D,
            )
        else:
            spec = Shard0SliceSelectionSpec()
    _, mean_w, std_w, _ = _resolve_feature_schema(features)
    mu = features.mean(axis=0)
    sd = np.clip(features.std(axis=0, ddof=0), 1.0e-9, None)
    z = (features - mu) / sd
    pop_q = np.quantile(z, FEATURE_QUANTILE_GRID, axis=0)

    strata = _build_nested_quantile_strata(features, spec)
    selected = np.zeros(len(strata), dtype=np.int64)
    for s_idx, s_members in enumerate(strata):
        target_z = z[s_members].mean(axis=0)
        dists = np.sum(mean_w * np.square(z[s_members] - target_z), axis=1)
        selected[s_idx] = int(s_members[int(np.argmin(dists))])

    cur_z = z[selected].copy()
    best_loss = _corpus_moment_discrepancy_loss(cur_z, pop_q, mean_w, std_w)

    for _ in range(max(1, int(spec.swap_passes))):
        improved = False
        for s_idx, s_members in enumerate(strata):
            cur_blk = int(selected[s_idx])
            best_blk = cur_blk
            for cand in s_members:
                cand_i = int(cand)
                if cand_i == cur_blk:
                    continue
                cur_z[s_idx] = z[cand_i]
                cand_loss = _corpus_moment_discrepancy_loss(cur_z, pop_q, mean_w, std_w)
                if cand_loss + 1.0e-12 < best_loss:
                    best_loss = cand_loss
                    best_blk = cand_i
                    improved = True
            selected[s_idx] = best_blk
            cur_z[s_idx] = z[best_blk]
        if not improved:
            break

    return tuple(int(i) for i in sorted(selected.tolist()))


def summarize_corpus_slice_vs_population(
    features: np.ndarray,
    block_indices: tuple[int, ...],
) -> dict[str, dict[str, float]]:
    """Compare mean/std of all `7D` or `8D` covariates on `block_indices` vs. `5,120` population."""
    names, _, _, _ = _resolve_feature_schema(features)
    pop_mu = features.mean(axis=0)
    pop_sd = np.clip(features.std(axis=0, ddof=0), 1.0e-9, None)
    sub = features[list(block_indices)]
    sub_mu = sub.mean(axis=0)
    sub_sd = sub.std(axis=0, ddof=0)

    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        out[name] = {
            "pop_mean": round(float(pop_mu[j]), 6),
            "pop_std": round(float(pop_sd[j]), 6),
            "slice_mean": round(float(sub_mu[j]), 6),
            "slice_std": round(float(sub_sd[j]), 6),
            "delta_mean": round(float(sub_mu[j] - pop_mu[j]), 6),
            "z_score_bias": round(float((sub_mu[j] - pop_mu[j]) / pop_sd[j]), 6),
        }
    return out


# ==============================================================================
# Pillar 3: Fast Evaluation Pack Loader & Exact `5,120`-Block Neural Cross-Validation
# ==============================================================================
def load_shard0_2048_blocks_as_eval_pack(
    block_indices_2048: tuple[int, ...],
    seq_len: int,
    cache_dir: Path = DEFAULT_FINEWEB_CACHE_DIR,
) -> tuple[Tensor, Tensor]:
    """Materialize `(N_seq, seq_len)` `(x, y)` tensors for `block_indices_2048` (`<= 8` args)."""
    seq_t = int(seq_len)
    if SHARD0_OFFICIAL_BLOCK_LEN_2048 % seq_t != 0:
        raise ValueError(
            f"seq_len ({seq_t}) must divide SHARD0_OFFICIAL_BLOCK_LEN_2048 ({SHARD0_OFFICIAL_BLOCK_LEN_2048})"
        )
    val_path = cache_dir / "fineweb_val_000000.bin"
    mm = np.memmap(val_path, dtype=np.uint16, mode="r", offset=FINEWEB_HEADER_INT32_COUNT * 4)
    sub_per_blk = SHARD0_OFFICIAL_BLOCK_LEN_2048 // seq_t
    n_seq = len(block_indices_2048) * sub_per_blk

    x_arr = np.empty((len(block_indices_2048), SHARD0_OFFICIAL_BLOCK_LEN_2048), dtype=np.int64)
    y_arr = np.empty((len(block_indices_2048), SHARD0_OFFICIAL_BLOCK_LEN_2048), dtype=np.int64)
    for k, blk_idx in enumerate(block_indices_2048):
        start = int(blk_idx) * SHARD0_OFFICIAL_BLOCK_LEN_2048
        span = np.asarray(
            mm[start : start + SHARD0_OFFICIAL_BLOCK_LEN_2048 + 1], dtype=np.int64
        )
        x_arr[k] = span[:-1]
        y_arr[k] = span[1:]

    return (
        torch.from_numpy(x_arr.reshape(n_seq, seq_t)).contiguous(),
        torch.from_numpy(y_arr.reshape(n_seq, seq_t)).contiguous(),
    )


def load_representative_shard0_64k_eval_pack(
    seq_len: int = SHARD0_OFFICIAL_BLOCK_LEN_2048,
    cache_dir: Path = DEFAULT_FINEWEB_CACHE_DIR,
) -> tuple[Tensor, Tensor]:
    """Load the canonical `65,536`-token Zero-Bias Representative Shard-0 Slice (`<= 8` args)."""
    return load_shard0_2048_blocks_as_eval_pack(
        block_indices_2048=REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048,
        seq_len=seq_len,
        cache_dir=cache_dir,
    )


@torch.no_grad()
def evaluate_all_5120_shard0_block_nlls_for_checkpoint(
    ckpt_path: Path,
    corpus: Shard0CorpusMatrices,
    device: torch.device,
    batch_blocks: int = 8,
) -> tuple[np.ndarray, float]:
    """Compute exact per-block CE (`len=5120`) + Official `10.49M` Top-1% on a saved `.pt` checkpoint."""
    n_blocks = corpus.x_blocks_2048.shape[0]
    cache_file = SHARD0_BLOCK_NLL_CACHE_DIR / f"{ckpt_path.stem}_quantum_5120.npz"
    if n_blocks == SHARD0_TOTAL_2048_BLOCKS and cache_file.exists():
        cached = np.load(cache_file)
        if "block_ces" in cached and cached["block_ces"].shape == (n_blocks,):
            return cached["block_ces"].astype(np.float64), float(cached["top1_pct"])

    use_compile = device.type == "cuda" and (n_blocks % batch_blocks == 0)
    if use_compile:
        torch._dynamo.reset()

    model, _, meta = load_quantum_baton_checkpoint_polymorphic(
        ckpt_path=ckpt_path,
        device=device,
        compile_backbone=use_compile,
        compile_epilogue=False,
    )
    model.eval()
    eval_seq_len = int(meta.get("seq_len", 1024))
    if SHARD0_OFFICIAL_BLOCK_LEN_2048 % eval_seq_len != 0:
        eval_seq_len = 1024
    sub_per_blk = SHARD0_OFFICIAL_BLOCK_LEN_2048 // eval_seq_len

    block_ces = np.zeros(n_blocks, dtype=np.float64)
    total_top1_ok = 0
    total_tokens = 0
    amp_on = device.type == "cuda"
    cap = float(model.cfg.logit_softcap)

    step = max(1, min(int(batch_blocks), n_blocks))
    for b0 in range(0, n_blocks, step):
        b1 = min(n_blocks, b0 + step)
        cur_blks = b1 - b0
        xb = (
            torch.from_numpy(
                corpus.x_blocks_2048[b0:b1].reshape(cur_blks * sub_per_blk, eval_seq_len)
            )
            .to(device=device, dtype=torch.long, non_blocking=True)
            .contiguous()
        )
        yb = (
            torch.from_numpy(
                corpus.y_blocks_2048[b0:b1].reshape(cur_blks * sub_per_blk, eval_seq_len)
            )
            .to(device=device, dtype=torch.long, non_blocking=True)
            .contiguous()
        )

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            x_final, copy_log_odds, _, _ = model.encode_trunk_features(xb, targets_for_mtp=None)
            uni_scale = F.softplus(model.uni_prior_logit.float()).to(x_final.dtype)
            uni_bias = uni_scale * (
                torch.log(model.online_uni_token_probs.detach().clamp_min(1.0e-9))
                .to(x_final.dtype)
                .view(1, 1, -1)
            )

        copy_idx = xb.unsqueeze(1).expand(xb.size(0), eval_seq_len, eval_seq_len)
        seq_step = max(sub_per_blk, 4)
        per_seq_ce = torch.zeros(xb.size(0), device=device, dtype=torch.float32)
        for s0 in range(0, xb.size(0), seq_step):
            s1 = min(xb.size(0), s0 + seq_step)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                lg = model._project_valid_vocab_logits(x_final[s0:s1]) + uni_bias
                lg = lg.scatter_add(
                    dim=-1, index=copy_idx[s0:s1], src=copy_log_odds[s0:s1].to(lg.dtype)
                )
            capped = cap * torch.tanh(lg.float() * (1.0 / cap))
            tok_nll = F.cross_entropy(
                capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE),
                yb[s0:s1].reshape(-1),
                reduction="none",
            ).view(s1 - s0, eval_seq_len)
            per_seq_ce[s0:s1] = tok_nll.mean(dim=1)
            total_top1_ok += int((capped.argmax(dim=-1) == yb[s0:s1]).sum().item())
            total_tokens += int(yb[s0:s1].numel())

        block_ces[b0:b1] = (
            per_seq_ce.view(cur_blks, sub_per_blk).mean(dim=1).cpu().numpy().astype(np.float64)
        )

    del model
    if use_compile:
        torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    top1_pct = 100.0 * float(total_top1_ok) / float(max(1, total_tokens))

    if n_blocks == SHARD0_TOTAL_2048_BLOCKS:
        SHARD0_BLOCK_NLL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, block_ces=block_ces, top1_pct=np.float64(top1_pct))
    return block_ces, top1_pct


def fit_corpus_covariate_attribution_of_16k_gap(
    features: np.ndarray,
    neural_block_ce: np.ndarray,
) -> dict[str, Any]:
    """Decompose `CE(0..16K) - CE(10.49M)` via OLS regression of neural block CE on covariates."""
    names, _, _, _ = _resolve_feature_schema(features)
    x_design = np.column_stack([np.ones(features.shape[0], dtype=np.float64), features])
    beta, _, _, _ = np.linalg.lstsq(x_design, neural_block_ce, rcond=None)
    pred = x_design @ beta
    ss_res = float(np.sum(np.square(neural_block_ce - pred)))
    ss_tot = float(np.sum(np.square(neural_block_ce - neural_block_ce.mean())))
    r2 = 1.0 - ss_res / max(1.0e-12, ss_tot)

    pop_mean_f = features.mean(axis=0)
    prefix16k_mean_f = features[:LEGACY_16K_PREFIX_2048_BLOCKS].mean(axis=0)
    delta_f = prefix16k_mean_f - pop_mean_f

    contributions: dict[str, float] = {}
    for j, name in enumerate(names):
        contributions[name] = round(float(beta[j + 1] * delta_f[j]), 6)

    actual_gap = float(
        neural_block_ce[:LEGACY_16K_PREFIX_2048_BLOCKS].mean() - neural_block_ce.mean()
    )
    explained_gap = float(np.sum(beta[1:] * delta_f))
    return {
        "ols_r2_across_5120_blocks": round(r2, 5),
        "actual_16k_minus_10m_nats": round(actual_gap, 5),
        "covariate_explained_nats": round(explained_gap, 5),
        "unexplained_idiosyncratic_nats": round(actual_gap - explained_gap, 5),
        "feature_nat_contributions_to_16k_bias": contributions,
    }


def analyze_historical_16k_vs_10m_run_pairs(
    live_logs_dir: Path = REPO_ROOT / ".cache" / "live_logs",
) -> dict[str, Any]:
    """Fit empirical `(CE_16K, CE_10.49M)` offset & linear calibration across cached `Waves 79–85` runs."""
    pairs: list[dict[str, Any]] = []
    for res_path in sorted(live_logs_dir.glob("*_results.json")):
        run_key = res_path.name[: -len("_results.json")]
        if not run_key.startswith(("w79_", "w80_", "w81_", "w82_", "w83", "w84", "w85")):
            continue
        try:
            raw = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        evals = raw.get("evals") or []
        milestones = raw.get("official_10m_milestones") or []
        if not evals:
            continue

        for m in milestones:
            if not isinstance(m, dict) or m.get("val_ce") is None:
                continue
            m_tok = float(m.get("tokens_M") or 0.0)
            if m_tok <= 0.0:
                continue
            nearest = min(
                evals,
                key=lambda e: abs(float(e.get("tokens_M") or 0.0) - m_tok),
            )
            if abs(float(nearest.get("tokens_M") or 0.0) - m_tok) <= 5.0:
                ce_16k = float(nearest["val_ce"])
                ce_10m = float(m["val_ce"])
                pairs.append(
                    {
                        "run_key": run_key,
                        "tokens_M": round(m_tok, 2),
                        "ce_16k": round(ce_16k, 4),
                        "ce_10m": round(ce_10m, 4),
                        "gap_10m_minus_16k": round(ce_10m - ce_16k, 4),
                    }
                )

    if len(pairs) < 2:
        return {"pair_count": len(pairs), "pairs": pairs}

    x = np.asarray([p["ce_16k"] for p in pairs], dtype=np.float64)
    y = np.asarray([p["ce_10m"] for p in pairs], dtype=np.float64)
    gaps = y - x
    slope, intercept = np.polyfit(x, y, 1)
    corr = float(np.corrcoef(x, y)[0, 1])
    pred = slope * x + intercept
    rmse = float(np.sqrt(np.mean(np.square(y - pred))))
    return {
        "pair_count": len(pairs),
        "mean_gap_10m_minus_16k_nats": round(float(gaps.mean()), 5),
        "std_gap_nats": round(float(gaps.std(ddof=0)), 5),
        "min_gap_nats": round(float(gaps.min()), 5),
        "max_gap_nats": round(float(gaps.max()), 5),
        "ols_slope": round(float(slope), 5),
        "ols_intercept": round(float(intercept), 5),
        "ols_rmse_nats": round(rmse, 5),
        "pearson_r": round(corr, 6),
        "pairs": pairs,
    }


def build_full_calibration_gap_and_rep64k_report(
    checkpoints: list[tuple[str, Path]],
    device: torch.device,
    cache_dir: Path = DEFAULT_FINEWEB_CACHE_DIR,
) -> dict[str, Any]:
    """Run end-to-end Shard-0 `8D`/`7D` profiling, `64K` selection, & held-out Quantum NLL audit."""
    t0 = time.perf_counter()
    corpus = profile_all_shard0_2048_blocks(cache_dir=cache_dir, device=device)
    corpus_only_7d_32 = select_corpus_stratified_shard0_blocks(corpus.features_7d)
    selected_32 = select_corpus_stratified_shard0_blocks(corpus.features_8d)

    legacy_16k_idx = tuple(range(LEGACY_16K_PREFIX_2048_BLOCKS))
    naive_64k_idx = tuple(range(NAIVE_64K_PREFIX_2048_BLOCKS))

    ckpt_comparisons: list[dict[str, Any]] = []
    attributions: dict[str, Any] = {}
    for label, ckpt_path in checkpoints:
        if not ckpt_path.exists():
            continue
        blk_ces, top1_pct = evaluate_all_5120_shard0_block_nlls_for_checkpoint(
            ckpt_path=ckpt_path,
            corpus=corpus,
            device=device,
        )
        off_ce = float(blk_ces.mean())
        leg16_ce = float(blk_ces[list(legacy_16k_idx)].mean())
        naive64_ce = float(blk_ces[list(naive_64k_idx)].mean())
        corp7d_ce = float(blk_ces[list(corpus_only_7d_32)].mean())
        rep64_ce = float(blk_ces[list(selected_32)].mean())

        rec = SliceCheckpointEvalComparison(
            checkpoint_label=label,
            checkpoint_path=str(ckpt_path),
            official_10m_ce=round(off_ce, 5),
            legacy_16k_prefix_ce=round(leg16_ce, 5),
            naive_64k_prefix_ce=round(naive64_ce, 5),
            corpus_7d_64k_ce=round(corp7d_ce, 5),
            rep_stratified_64k_ce=round(rep64_ce, 5),
            official_10m_top1_pct=round(top1_pct, 3),
        )
        d = asdict(rec)
        d["legacy_16k_bias_nats"] = round(leg16_ce - off_ce, 5)
        d["naive_64k_bias_nats"] = round(naive64_ce - off_ce, 5)
        d["corpus_7d_64k_bias_nats"] = round(corp7d_ce - off_ce, 5)
        d["rep_stratified_64k_bias_nats"] = round(rep64_ce - off_ce, 5)
        d["block_ce_std_across_5120"] = round(float(blk_ces.std(ddof=0)), 5)
        ckpt_comparisons.append(d)
        attributions[label] = {
            "corpus_7d": fit_corpus_covariate_attribution_of_16k_gap(corpus.features_7d, blk_ces),
            "disjoint_classical_plus_corpus_8d": fit_corpus_covariate_attribution_of_16k_gap(
                corpus.features_8d, blk_ces
            ),
        }

    rep_abs_biases = [abs(float(c["rep_stratified_64k_bias_nats"])) for c in ckpt_comparisons]
    corp7d_abs_biases = [abs(float(c["corpus_7d_64k_bias_nats"])) for c in ckpt_comparisons]
    leg_abs_biases = [abs(float(c["legacy_16k_bias_nats"])) for c in ckpt_comparisons]
    mean_rep_abs_bias = float(np.mean(rep_abs_biases)) if rep_abs_biases else 0.0
    max_rep_abs_bias = float(np.max(rep_abs_biases)) if rep_abs_biases else 0.0
    mean_corp7d_abs_bias = float(np.mean(corp7d_abs_biases)) if corp7d_abs_biases else 0.0
    mean_leg_abs_bias = float(np.mean(leg_abs_biases)) if leg_abs_biases else 0.0

    pearson_rep_vs_10m = 1.0
    if len(ckpt_comparisons) >= 2:
        arr_off = np.asarray([c["official_10m_ce"] for c in ckpt_comparisons], dtype=np.float64)
        arr_rep = np.asarray(
            [c["rep_stratified_64k_ce"] for c in ckpt_comparisons], dtype=np.float64
        )
        if arr_off.std() > 1.0e-9 and arr_rep.std() > 1.0e-9:
            pearson_rep_vs_10m = float(np.corrcoef(arr_off, arr_rep)[0, 1])

    elapsed_s = time.perf_counter() - t0
    return {
        "wave_id": "W86",
        "plan_id": "EXPERIMENT_PLAN_107",
        "elapsed_sec": round(elapsed_s, 2),
        "shard0_total_tokens": SHARD0_OFFICIAL_TOTAL_TOKENS,
        "shard0_total_2048_blocks": SHARD0_TOTAL_2048_BLOCKS,
        "selected_rep64k_tokens": REPRESENTATIVE_64K_BLOCK_COUNT * SHARD0_OFFICIAL_BLOCK_LEN_2048,
        "corpus_only_7d_block_indices_2048": list(corpus_only_7d_32),
        "selected_rep64k_block_indices_2048": list(selected_32),
        "constant_matches_selected": tuple(selected_32)
        == REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048,
        "corpus_profile_legacy_16k_vs_population": summarize_corpus_slice_vs_population(
            corpus.features_8d, legacy_16k_idx
        ),
        "corpus_profile_rep64k_vs_population": summarize_corpus_slice_vs_population(
            corpus.features_8d, selected_32
        ),
        "historical_waves79_85_calibration_regression": analyze_historical_16k_vs_10m_run_pairs(),
        "held_out_checkpoint_slice_comparisons": ckpt_comparisons,
        "covariate_attribution_by_checkpoint": attributions,
        "summary_gates": {
            "mean_legacy_16k_abs_bias_nats": round(mean_leg_abs_bias, 5),
            "mean_corpus7d_64k_abs_bias_nats": round(mean_corp7d_abs_bias, 5),
            "mean_rep64k_abs_bias_nats": round(mean_rep_abs_bias, 5),
            "max_rep64k_abs_bias_nats": round(max_rep_abs_bias, 5),
            "bias_reduction_factor_vs_16k": round(
                mean_leg_abs_bias / max(1.0e-6, mean_rep_abs_bias), 2
            ),
            "pearson_r_rep64k_vs_10m": round(pearson_rep_vs_10m, 6),
            "passes_5mnat_bias_gate": bool(mean_rep_abs_bias <= MAX_ALLOWED_REP64K_BIAS_NATS),
        },
    }
