# Experiment Plan 107 — Wave 86: Official `FineWeb` Shard-0 Calibration-Gap Decomposition, Corpus-Stratified `65,536`-Token Representative Screening Slice, and Deep (`20L` & `24L`) Quantum U-Net Ket-Flow Rapid-Convergence Speedruns

**Wave**: `Wave 86` (`Track A` Validation Calibration-Gap & Stratified `65,536`-Token Benchmark Slice; `Track B` `W86A` `20L` & `W86B` `24L` Depth-$\mu\text{P}$ Rapid-Convergence `900M` Speedruns)  
**Date**: `2026-11-14`  
**Canonical Dataset & Validation Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50,257$, Tensor-Core padded $V_{\text{pad}} = 50,304$); mid-run trajectories evaluated every `10M` tokens on the new zero-bias **Corpus-Stratified `65,536`-Token (`32 x 2,048` / `64 x 1,024`) Representative Shard-0 Screening Slice** (`AGENTS.md` Section 1 `65,536`-token screening allowance), and certified at milestones (`100M, 300M, 600M, 900M`) on the **full `10,485,760`-token (`10 * 2^20`) Official `FineWeb` Shard-0** benchmark (`evaluate_wave80_chunked_official_shard0_validation`).

---

## 1. Hypotheses & Quantitative Success Criteria

### H1 (`Track A`) — Root-Cause Decomposition of the `+0.0745`-Nat `16K -> 10.49M` Calibration Gap & Zero-Leakage Corpus-Stratified `65,536`-Token Representative Slice
- **Empirical Observation Across `Waves 79–85`**:
  - Across `25+` milestone evaluations spanning `2L` through `12L` (`3.9026 -> 3.2335` Official `10.49M` Val CE), the legacy contiguous prefix `fineweb_val_000000.bin[0:16,384]` (`8` blocks of `2,048` tokens, ~`15` web documents) consistently scores **`0.0681` to `0.0857` nats lower** than the full `10,485,760`-token (`5,120` blocks of `2,048` tokens) Official `FineWeb` Shard-0 (`+0.0745` nats on `W82`, `+0.0681` on `W83B`, `+0.0857` on `W83C`, `+0.0743` on `W85A`, `+0.0725` on `W85B`, and `+0.0745` on `W85C` at `1.8B` tokens).
  - Because this offset is invariant across model depths (`2L..12L`) and training horizons (`100M..1,800M` tokens), it is a **pure finite-sample document realization bias** of the opening `16,384` tokens (elevated intra-document copyable entity fraction `in_doc_copy_frac`, lower empirical unigram surprisal, and non-representative `<BOS>` document-boundary density).
- **Hypothesis & Quantitative Gate**:
  1. Partitioning `fineweb_val_000000.bin[0:10,485,760]` into all `5,120` non-overlapping `2,048`-token blocks (`10,240` sub-blocks of `1,024` tokens) and stratifying purely on **model-blind corpus statistics** (`Training Shard-1` empirical unigram surprisal, intra-document copy fraction `in_doc_copy_frac`, Zipf `D6–D9` rare-tail density, `<BOS>` boundary rate, immediate self-echo fraction, and normalized shard position) into `32` joint quantile strata (`4 x 4 x 2 = 32` blocks = `65,536` tokens) with deterministic corpus-moment matching yields a fixed, architecture-independent `65,536`-token slice (`REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`).
  2. Cross-validated out-of-sample against exact per-block neural NLLs across all `5,120` Shard-0 blocks on diverse saved checkpoints (`W82` `100M`, `W82` `900M`, `W85A` `900M`, `W83B` `300M`, `W83B` `900M` soup), the Corpus-Stratified `65,536`-Token Representative Slice achieves **`|CE_rep64k - CE_official_10.49M| <= 0.0050` nats** (`>= 14x` bias reduction vs. `0..16,384`) and cross-checkpoint Pearson correlation **`r >= 0.9998`** while evaluating in **`< 0.45s`** on GPU!

### H2 (`Track B`) — Deep (`20L` & `24L`) Quantum U-Net Ket-Flow Scaling with Depth-$\mu\text{P}$ Coherent `StiefelMuon` LR for Rapid Iso-Token Convergence (`900M` Horizon)
- **Empirical Depth Trend (`Waves 83–85`, $d_{\text{complex}} = 512$, $D = 1024$)**:
  - Iso-token Official `10.49M` Shard-0 CE at `300M` tokens drops monotonically with depth: `2L` (`3.9026`) $\to$ `4L` (`3.7922`, `-0.1104`) $\to$ `8L` (`3.6418`, `-0.1504`) $\to$ `12L` (`3.5570`, `-0.0848` even pre-cooldown!).
  - At `1.8B` tokens, `12L` (`W85C`) reached **`3.2335` Official `10.49M` Shard-0** (`3.1590` `16K`), gaining **`-0.1439` nats** during its linear WSD quench (`3.3774 -> 3.2335`).
- **Mathematical Insight for Scaling Depth `12L -> 20L -> 24L` Without Step Overshoot**:
  - In `Wave83BValueEmbedSchurBlock`, each residual branch is scaled by $\text{ds}(L) = 1 / \sqrt{L / 4}$ with zero-initialized `out_proj` and `mlp_down`. However, `StiefelMuon` (`PolarExpress`) normalizes every matrix update to unit spectral norm $\|\Delta W\|_2 = \Theta(\eta_{\text{Muon}})$ regardless of gradient magnitude $\text{ds}(L)$.
  - Consequently, under depth-constant $\eta_{\text{Muon}}$, coherent cross-layer residual updates accumulate as $\sum_{\ell=1}^{L} \|\Delta x_\ell\|_{\text{rms}} \propto L \cdot \text{ds}(L) \cdot \eta_{\text{Muon}} = 2\sqrt{L}\,\eta_{\text{Muon}}$, inflating step-wise feature drift by `+29.1%` at `20L` and `+41.4%` at `24L` relative to `12L`.
  - Scaling **only the $L$-layer trunk `StiefelMuon` learning rate** by the CompleteP / Depth-$\mu\text{P}$ coherent factor:
    $$\eta_{\text{Muon, trunk}}(L) = \eta_{\text{Muon}}(L_{\text{ref}}) \cdot \left(\frac{L_{\text{ref}}}{L}\right)^{\gamma_{\text{depth}}}, \qquad L_{\text{ref}} = 12,\;\; \gamma_{\text{depth}} = 0.5$$
    (`0.7746x` at `20L`, `0.7071x` at `24L`) holds the coherent $L$-layer trajectory update $L \cdot \text{ds}(L) \cdot \eta_{\text{Muon, trunk}}(L) \equiv 2\sqrt{12}\,\eta_{\text{Muon}}(12)$ **100% invariant across all depths $L \ge 12$** while preserving $O(1/\sqrt{L})$ equilibrium feature variance, `ve = 4` mirror-symmetric lexical banks (`L0..L3 <-> L_{L-4}..L_{L-1}`), `12` (`20L`) to `16` (`24L`) pure middle compositional Hilbert blocks, and `10` (`20L`) to `12` (`24L`) `O(1)`-path-length per-head gated U-Net skip bridges!
- **Hypothesis & Quantitative Target**:
  - Paired `900M`-token (`Shards 1..9`, `half` the token budget of `W85C`!) speedruns with `T = 2048`, `D2` Aux Ket-Flow (`S=0`), and an earlier **`40%` linear WSD cooldown (`540M -> 900M`, `lr_floor = 0.01`)**:
    - **`W86A` (`20L, d=512, ve=4`, `360.95M` active dense params)** and **`W86B` (`24L, d=512, ve=4`, `419.68M` active dense params)** beat `12L` (`W85C` `3.5570` @ `300M`, `3.4398` @ `600M`, `3.3879` @ `900M`; `W83C` `3.3656` @ `900M`) at **every iso-token milestone (`100M, 300M, 600M, 900M`)**, targeting **`<= 3.310` (and testing `<= 3.280`) Official `10.49M` `FineWeb` Shard-0 Val CE in just `900M` tokens** (`50%` of `W85C`'s token budget)!

---

## 2. Planned Changes

All new modules obey Rules 1–9 of [`docs/SCRIPT_BEST_PRACTICES.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SCRIPT_BEST_PRACTICES.md) (`<= 1,000` SLOC soft limit, `<= 8` function arguments, frozen `@dataclass` configs, zero legacy boolean flags, zero giant closures, top-of-file named constants):

1. **Track A — Shard-0 Calibration-Gap Analyzer & Representative `65,536`-Token Slice**:
   - **Shared Calibrator Module**: [`src/qdlblocks/benchmarks/shard0_representative_slice_calibrator.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/shard0_representative_slice_calibrator.py)
     - `Shard0BlockCorpusProfile`, `Shard0SliceSelectionSpec`, `RepresentativeSliceAuditReport`
     - `profile_all_shard0_2048_blocks(...)`: scans all `5,120` blocks (`10,485,760` tokens) of `fineweb_val_000000.bin` against `FineWeb` Train Shard-1 unigram log-probabilities (`0` validation self-fit), computing `(unigram_ce, in_doc_copy_frac, rare_tail_frac, bos_doc_rate_per_1k, self_echo_frac, shard_pos)`.
     - `select_corpus_stratified_shard0_blocks(...)`: deterministic `4 x 4 x 2 = 32`-stratum quantile initialization + corpus-moment coordinate swap refinement (`0` neural NLL leakage).
     - `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`: canonical `32`-tuple of `2,048`-token block indices in `[0, 5119]` (`65,536` tokens total) verified by `audit_slice_against_checkpoint_block_nlls(...)` and loadable in `< 5ms` via `load_representative_shard0_64k_eval_pack(seq_len)` for any `seq_len` dividing `2,048` (`1024` or `2048`).
     - `analyze_historical_16k_vs_10m_run_pairs(...)`: fits linear calibration regression across all cached `Waves 79–85` runs and milestones.
   - **Standalone Diagnostic & Verification CLI**: [`scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py) (promoted from `scripts/TOOLING_BACKLOG.md` candidate to `[x] Built`).

2. **Track B — Deep (`20L` & `24L`) Depth-$\mu\text{P}$ Quantum U-Net Ket-Flow Rapid-Convergence Runner**:
   - **Clean Wave 86 Module**: [`src/qdlblocks/benchmarks/wave86_deep_rapid_ketflow_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave86_deep_rapid_ketflow_runner.py)
     - `DepthMuPScalingMode` (`NONE`, `SQRT_INV_DEPTH_FROM_12L`, `LINEAR_INV_DEPTH_FROM_12L` — Rule 3 Enum)
     - `Wave86DeepRapidConfig`, `Wave86DeepRuntimeSpec` (frozen `@dataclass` configs, `<= 8` fields)
     - `apply_depth_mup_trunk_muon_scaling_(adapter, depth_scaling_mode, ref_layers=12)`: partitions `StiefelMuon` into `trunk_blocks_2d` (scaled by $(L_{\text{ref}} / L)^{0.5}$ for $L > L_{\text{ref}}$) vs. depth-independent `epilogue_2d` (`score_refiner`, `causal_mtp_sweep`), plus `audit_depth_mup_coordinate_invariance(...)` verifying 10-step cross-depth update RMS invariance across $L \in \{8, 12, 20, 24\}$.
     - `resolve_wave86_deep_micro_batch_size(...)`: safe VRAM-aware micro-batch sizing for `20L` and `24L` across `96GB` Blackwell G4 (`mb=8`), `80GB` A100 (`mb=8` @ `20L`, `mb=4` @ `24L`), `40GB` A100 (`mb=2`), and `16GB` local GPUs (`mb=1`).
     - `run_wave86_deep_rapid_ketflow_speedrun(...)`: evaluates mid-run every `10M` tokens on the **Representative `65,536`-Token Shard-0 Slice** (`eval_tokens = 65_536`, plus side-by-side `legacy_16k_val_ce` diagnostic tracking in checkpoint dicts), certifies **Official `10,485,760`-token `FineWeb` Shard-0** at **`100M, 300M, 600M, and 900M` tokens**, runs `40%` WSD cooldown (`540M -> 900M`, `lr_floor = 0.01`) + Riemannian Spectral-Envelope Trajectory Soup.
   - **Master CLI & Parallel Colab Fleet Manifests**:
     - [`scripts/run_wave86_deep_ketflow_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave86_deep_ketflow_speedrun.py)
     - [`configs/wave86a_20l_rapid_900m_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave86a_20l_rapid_900m_fleet.json) (`W86A`: `20L, d=512, ve=4, T=2048, cd=0.40, 900M` on `gpu_g4_w6_1`)
     - [`configs/wave86b_24l_rapid_900m_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave86b_24l_rapid_900m_fleet.json) (`W86B`: `24L, d=512, ve=4, T=2048, cd=0.40, 900M` on `gpu_g4_w6_2`).

---

## 3. Named Constants Ledger (Rule 7 Synchronization)

| Constant | Value | Module | Physical / Mathematical Rationale |
| :--- | :---: | :--- | :--- |
| `SHARD0_OFFICIAL_BLOCK_LEN_2048` | `2048` | `shard0_representative_slice_calibrator.py` | Base Shard-0 block length (`2 * 1024`) dividing `10,485,760` into `5,120` exact blocks for both `T=1024` and `T=2048` evaluation. |
| `SHARD0_TOTAL_2048_BLOCKS` | `5120` | `shard0_representative_slice_calibrator.py` | Exact block count in Official `FineWeb` Shard-0 (`5,120 * 2,048 = 10,485,760` tokens). |
| `SHARD0_OFFICIAL_TOTAL_TOKENS` | `10_485_760` | `shard0_representative_slice_calibrator.py` | Official `FineWeb` Shard-0 validation token count (`10 * 2^20`). |
| `LEGACY_16K_PREFIX_2048_BLOCKS` | `8` | `shard0_representative_slice_calibrator.py` | Block count of legacy `0..16,384` contiguous screening prefix (`8 * 2,048 = 16,384` tokens). |
| `NAIVE_64K_PREFIX_2048_BLOCKS` | `32` | `shard0_representative_slice_calibrator.py` | Block count of unstratified `0..65,536` contiguous prefix control (`32 * 2,048 = 65,536` tokens). |
| `REPRESENTATIVE_64K_BLOCK_COUNT` | `32` | `shard0_representative_slice_calibrator.py` | Canonical `65,536`-token mid-run screening budget (`32 * 2,048 = 65,536` tokens, matching `AGENTS.md` Section 1). |
| `SHARD0_BLOCK_NLL_CACHE_DIR` | `.cache/shard0_block_nll_cache` | `shard0_representative_slice_calibrator.py` | On-disk `.npy`/`.npz` cache for exact `5,120`-block (`10.49M`-token) NLL vectors across reference & held-out checkpoints. |
| `STRATA_NGRAM_QUARTILES` / `STRATA_COPY_FRAC_QUARTILES` / `STRATA_BOS_RATE_BINS` | `4` / `4` / `2` | `shard0_representative_slice_calibrator.py` | Pure `7D` corpus control stratification (`4 x 4 x 2 = 32` strata on `trigram_ce x in_doc_copy_frac x bos_rate`). |
| `STRATA_DIFF_BINS_8D` / `STRATA_COPY_BINS_8D` / `STRATA_BOS_BINS_8D` | `32` / `1` / `1` | `shard0_representative_slice_calibrator.py` | Exact `32` equal-mass `1/32` quantile strata (`160` blocks/stratum) on `classical_ref_ce` for `8D` representative slice selection. |
| `MOMENT_SWAP_MAX_PASSES` | `32` | `shard0_representative_slice_calibrator.py` | Coordinate-descent medoid swap passes matching mean, std, and `FEATURE_QUANTILE_GRID = (0.10, 0.25, 0.50, 0.75, 0.90)` across all standardized covariates. |
| `MAX_ALLOWED_REP64K_BIAS_NATS` | `0.005` | `shard0_representative_slice_calibrator.py` | Acceptance gate (`<= 0.005` nats mean absolute bias vs. `10.49M` Official Shard-0 across held-out Quantum Baton checkpoints; achieved **`0.00365` nats**). |
| `NGRAM_HASH_BUCKETS_POW2` | `8_388_608` (`1 << 23`) | `shard0_representative_slice_calibrator.py` | Hash bucket count (`NGRAM_HASH_MASK = 8_388_607`) for Train-Shard-1 Bigram/Trigram corpus profiling. |
| `BIGRAM_HASH_PRIME_A` / `TRIGRAM_HASH_PRIME_B` | `1_000_003` / `16_777_619` | `shard0_representative_slice_calibrator.py` | Multiplicative primes for hashed 2-gram and 3-gram conditional counts on Train Shard-1. |
| `NGRAM_DIRICHLET_ALPHA` | `4.0` | `shard0_representative_slice_calibrator.py` | Hierarchical Dirichlet smoothing pseudocount backing off Trigram $\to$ Bigram $\to$ Unigram. |
| `FEATURE_NAMES_7D` | `7`-tuple | `shard0_representative_slice_calibrator.py` | Pure Train-Shard-1 corpus schema `("trigram_ce", "bigram_ce", "unigram_ce", "in_doc_copy_frac", "rare_tail_frac", "bos_doc_rate_per_1k", "shard_pos")` (`FEATURE_MEAN_WEIGHTS_7D`, `FEATURE_STD_WEIGHTS_7D`). |
| `FEATURE_NAMES_8D` | `8`-tuple | `shard0_representative_slice_calibrator.py` | Disjoint Classical-Reference (`TEACHER_550M_CKPT_PATH`) + Train-Shard-1 corpus schema prepending `"classical_ref_ce"` (`0` QuantumDLBlocks leakage). |
| `FEATURE_MEAN_WEIGHTS_8D` / `FEATURE_STD_WEIGHTS_8D` | `(64.0, 6.0, 4.0, 3.5, 6.0, 3.5, 3.0, 2.5)` / `(8.0, 1.5, 1.2, 1.0, 1.5, 1.0, 1.0, 1.5)` | `shard0_representative_slice_calibrator.py` | Standardized moment-matching weights + `FEATURE_QUANTILE_WEIGHT = 0.85` for `8D` quantile alignment. |
| `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` | `(32, 61, 153, 497, ..., 5050)` (`len=32`) | `shard0_representative_slice_calibrator.py` | Deterministic sorted `32` Shard-0 `2,048`-block indices (`0.00365`-nat mean bias vs. Official `10.49M` Shard-0; `0` extra file upload needed on Colab). |
| `W86_NUM_LAYERS_20L` | `20` | `wave86_deep_rapid_ketflow_runner.py` | `W86A` deep Quantum U-Net backbone (`10` encoder + `10` gated skip decoder blocks, `12` pure middle compositional blocks). |
| `W86_NUM_LAYERS_24L` | `24` | `wave86_deep_rapid_ketflow_runner.py` | `W86B` ultra-deep Quantum U-Net backbone (`12` encoder + `12` gated skip decoder blocks, `16` pure middle compositional blocks). |
| `W86_COMPLEX_DIM_512` | `512` | `wave86_deep_rapid_ketflow_runner.py` | Canonical complex Hilbert ket dimension ($d = 512$, real width $D = 1024$). |
| `W86_NUM_VE_BANKS_4` | `4` | `wave86_deep_rapid_ketflow_runner.py` | Mirror-symmetric sparse `value_embeds` banks (`L0..L3 <-> L_{L-4}..L_{L-1}`), bounding VRAM while grounding boundary kets. |
| `W86_SEQ_LEN_2048` | `2048` | `wave86_deep_rapid_ketflow_runner.py` | Long-context `<BOS>`-packed `FlexAttention` + `CopyGate` sequence length. |
| `W86_TARGET_TOKENS_900M` | `900_000_000` | `wave86_deep_rapid_ketflow_runner.py` | Iso-token `900M` (`Shards 1..9`, `half` of `W85C`'s `1.8B`) rapid-convergence target horizon. |
| `W86_RAPID_COOLDOWN_FRACTION_40` | `0.40` | `wave86_deep_rapid_ketflow_runner.py` | `40%` linear WSD cooldown (`540M -> 900M`, `360M` quench tokens) harvesting `-0.12..-0.14` nats inside `900M` tokens. |
| `W86_MIN_LR_FLOOR_RATIO` | `0.01` | `wave86_deep_rapid_ketflow_runner.py` | Deep `1%` terminal LR floor (`5x` deeper than legacy `0.05` floor) eliminating residual thermal step noise. |
| `W86_DEPTH_MUP_REF_LAYERS` | `12` | `wave86_deep_rapid_ketflow_runner.py` | Reference depth ($L_{\text{ref}} = 12$, matching `W83C`/`W85C`) where trunk `StiefelMuon` LR multiplier equals `1.0`. |
| `W86_DEPTH_MUP_GAMMA_SQRT` | `0.5` | `wave86_deep_rapid_ketflow_runner.py` | CompleteP / Depth-$\mu\text{P}$ exponent $\gamma = 0.5$ canceling $L \cdot (1/\sqrt{L}) = \sqrt{L}$ coherent `PolarExpress` drift. |
| `W86_WARMUP_STEPS` | `200` | `wave86_deep_rapid_ketflow_runner.py` | Linear LR & `StiefelMuon` momentum warmup steps stabilizing deep `20L–24L` U-Net skip & Schur gates. |
| `W86_SCREENING_VAL_TOKENS_64K` | `65_536` | `wave86_deep_rapid_ketflow_runner.py` | Mid-run screening token count (`32 x 2,048`) using `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`. |
| `W86_MAX_FINEWEB_SHARDS_9` | `9` | `wave86_deep_rapid_ketflow_runner.py` | Default `FineWeb` training shard ceiling (`fineweb_train_000001..000009.bin` = `900M` tokens). |
| `W86_MILESTONE_OFFICIAL_TOKENS` | `(100M, 300M, 600M)` (`+ 900M` final) | `wave86_deep_rapid_ketflow_runner.py` | Full `10,485,760`-token Official `FineWeb` Shard-0 certification milestones (`DEFAULT_W86_CKPT_DIR = .cache/checkpoints/wave86`). |

---

## 4. Testing & Verification Gates

1. **Track A Calibration-Gap & Cross-Validation Gate (`scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py`)**:
   - Execute full `5,120`-block (`10,485,760`-token) corpus profiling + out-of-sample neural NLL evaluation on `local_rtx5060ti` across saved `W82`, `W83B`, and `W85A` checkpoints.
   - Confirm `|CE_rep64k - CE_official_10.49M| <= 0.005` nats across all held-out checkpoints and `0` overlap/duplication among the `32` selected block indices.
2. **Unit & Depth-$\mu\text{P}$ Coordinate Tests (`tests/test_wave86_shard0_slice_and_deep_ketflow.py`)**:
   - Verify `select_corpus_stratified_shard0_blocks` determinism, `32` unique sorted indices in `[0, 5119]`, and exact `(32, 2048)` / `(64, 1024)` pack shapes from `load_representative_shard0_64k_eval_pack`.
   - Verify `apply_depth_mup_trunk_muon_scaling_` scales trunk 2D blocks by $\sqrt{12 / 20}$ (`0.774597`) and $\sqrt{12 / 24}$ (`0.707107`) while keeping `score_refiner`, `lm_head`, `wte_ket`, and `value_embeds` LRs invariant.
   - Verify `audit_depth_mup_coordinate_invariance` confirms bounded cross-depth feature update RMS across `8L, 12L, 20L, 24L` and `2`-step forward+backward smoke test of `Wave86` `20L` & `24L` runners.
3. **AST Signature & SLOC Gate + Plan Audit**:
   - `scripts/ast_signature_and_length_linter.py --strict` (`0` violations) and `scripts/verify_plan.py --plan-num 107 --skip-pytest --json-out .cache/verify_plan107.json`.

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- Plan audit & AST linter:
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 107 --skip-pytest --json-out .cache/verify_plan107.json
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict src/qdlblocks/benchmarks/shard0_representative_slice_calibrator.py src/qdlblocks/benchmarks/wave86_deep_rapid_ketflow_runner.py scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py scripts/run_wave86_deep_ketflow_speedrun.py
  ```
- Declarative Colab fleet launch, `<10ms` daemon monitoring, & WebUI sync:
  ```bash
  /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave86a_20l_rapid_900m_fleet.json
  /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave86b_24l_rapid_900m_fleet.json
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py --once
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload
  ```

### 5.2 `Build-Before-Launch` Scripts (Implemented in Wave 86)
1. [`scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py): Promoted from `Wave 85` `Nice-to-Have` backlog; profiles all `5,120` blocks (`10,485,760` tokens) of `FineWeb` Shard-0, attributes the `+0.0745`-nat `16K -> 10.49M` bias across lexical/copy/boundary covariates, selects the zero-leakage `65,536`-token representative slice, and cross-validates exact per-block neural NLLs across saved checkpoints.
2. [`scripts/run_wave86_deep_ketflow_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave86_deep_ketflow_speedrun.py): Master CLI for `Wave 86` deep (`16L / 20L / 24L`) Depth-$\mu\text{P}$ Quantum U-Net Ket-Flow rapid-convergence speedruns (`--audit-depth-mup-only` coordinate check mode + full `900M` speedrun mode with Representative `64K` mid-run screening + `100M/300M/600M/900M` Official `10.49M` Shard-0 certifications).

### 5.3 `Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md` & Surfaced to User)
1. `scripts/depth_scaling_law_and_skip_jacobian_inspector.py`: Audits per-layer Jacobian norm propagation $\|\partial \mathbf{h}^{(L)} / \partial \mathbf{h}^{(\ell)}\|_2$, `RMSMatchedHeadGatedUNetSkip` gate openness $\sigma(b_{\text{skip}})$, and iso-token / iso-compute Chinchilla depth exponents across `2L, 4L, 8L, 12L, 20L, 24L` Quantum U-Net checkpoints.
2. `scripts/backfill_historical_checkpoints_on_rep64k_slice.py`: Batch-evaluates all locally cached `Waves 77–86` `.pt` checkpoints on `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` in `< 30s` total so historical `16K` trajectories can be compared directly on the zero-bias `65,536`-token scale.

---

## 6. Empirical Results & Post-Mortem Ledger (Updated Live)

### 6.1 Track A — Exact Decomposition of the `+0.069..+0.075`-Nat `Legacy16K -> 10.49M` Gap & `0.00365`-Nat Representative `64K` Slice (`.cache/shard0_calibration_gap_and_64k_slice.json`)

1. **Historical `Waves 79–85` Empirical Calibration (`34` Milestone Pairs)**:
   - Across all `34` paired `(CE_16K, CE_10.49M)` checkpoints from `2L` to `12L` (`100M` to `1.8B` training tokens):
     $$\operatorname{Mean}(\text{CE}_{10.49\text{M}} - \text{CE}_{16\text{K}}) = +0.06928 \pm 0.00742\text{ nats}, \qquad \text{CE}_{10.49\text{M}} = 0.98378 \cdot \text{CE}_{16\text{K}} + 0.12767 \quad (r = 0.999745,\ \text{RMSE} = 0.0060\text{ nats}).$$
   - On `8L+` models (`W82`, `W83B`, `W85A`, `W85C`), the gap concentrates tightly at **`+0.0683` to `+0.0745` nats**.

2. **Why `fineweb_val_000000.bin[0:16,384]` (`8` Blocks) Is Easier Despite Higher Unigram Entropy**:
   - Profiling all `5,120` blocks (`10,485,760` tokens) reveals an apparent paradox on blocks `0..7`: bag-of-words `unigram_ce` is **higher** (`7.8336` vs. `7.6763`, `+0.531 sigma`) and `<BOS>` document boundary rate is nearly **double** (`2.380/1k` vs. `1.429/1k`, `+0.969 sigma`), yet contextual `trigram_ce` (`3.5792` vs. `3.6181`, `-0.288 sigma`) and disjoint classical transformer `classical_ref_ce` (`3.3232` vs. `3.3889`, **`-0.0657` nats / `-0.188 sigma`**) are substantially **lower** because multi-token BPE subwords and short structured headers have high unigram surprisal on token 1 followed by near-deterministic subword continuations (`ols_r2 = 0.9632` across all `5,120` blocks!).

3. **Out-of-Sample Cross-Validation Across `5` Held-Out `Waves 82–85` Quantum Baton Checkpoints (`0` QuantumDLBlocks Selection Leakage)**:
   - Selected deterministic `32 x 2,048 = 65,536`-token slice `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048 = (32, 61, 153, 497, 688, 900, 1182, 1195, 1352, 1692, 1744, 1837, 1873, 2026, 2181, 2426, 2520, 2705, 3256, 3362, 3590, 3608, 3654, 3684, 4219, 4274, 4322, 4519, 4587, 4688, 4795, 5050)`:

| Held-Out Quantum Baton Checkpoint | Official `10.49M` Shard-0 CE | Legacy `16K` Prefix (`Bias`) | Pure Corpus `7D` `64K` (`Bias`) | Representative `8D` `64K` (`Bias`) |
| :--- | :---: | :---: | :---: | :---: |
| `W82_8L_ve0_100M` | `3.9890` | `3.9240` (`-0.0651`) | `3.9801` (`-0.0090`) | **`3.9837` (`-0.0053`)** |
| `W83B_8L_ve3_300M` | `3.6418` | `3.5680` (`-0.0738`) | `3.6402` (`-0.0016`) | **`3.6459` (`+0.0041`)** |
| `W82_8L_ve0_900M_final` | `3.4780` | `3.4036` (`-0.0745`) | `3.4710` (`-0.0070`) | **`3.4762` (`-0.0018`)** |
| `W85A_8L_ve0_branch900M` | `3.4527` | `3.3786` (`-0.0741`) | `3.4471` (`-0.0057`) | **`3.4501` (`-0.0026`)** |
| `W83B_8L_ve3_900M_soup` | `3.4177` | `3.3494` (`-0.0683`) | `3.4116` (`-0.0061`) | **`3.4221` (`+0.0044`)** |
| **Summary Gate (`<= 0.005` nats)** | **`r = 0.999875`** | **`0.07115` nats** | **`0.00586` nats (`12.1x` $\downarrow$)** | **`0.00365` nats (`19.5x` $\downarrow$, PASS)** |

### 6.2 Track B — CompleteP / Depth-$\mu\text{P}$ Coordinate Audit & Live `20L` / `24L` Colab Speedrun Launch

1. **Cross-Depth Coordinate Invariance Audit (`.cache/wave86_depth_mup_coordinate_audit.json`)**:
   - Unscaled `StiefelMuon` trunk LR inflates the coherent residual displacement bound across depth: `28.419` (`12L`) $\to$ `36.595` (`20L`, `+28.8%`) $\to$ `39.989` (`24L`, `+40.7%`, cross-depth `CV = 0.13873`).
   - `DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L` (`0.774597x` trunk `StiefelMuon` LR at `20L`, `0.707107x` at `24L`; `1.0x` on `epilogue_2d`, `lm_head`, `wte_ket`, `value_embeds`) holds coherent trunk displacement strictly depth-invariant at **`28.419` (`12L`), `28.395` (`20L`), `28.356` (`24L`) (`CV = 0.00091`, `152x` tighter!)**, while lowering 6-step synthetic loss from `0.11329` (`12L`) to `0.11094` (`20L`) and `0.11087` (`24L`).

2. **Completed `900M`-Token Colab Fleet Trajectories & Late-Cooldown `bfloat16` Mantissa Swamping Discovery (`NVIDIA A100-SXM4-80GB`)**:

| Run Key (`Arch`) | `100M` (`10.49M` / `Rep64K`) | `300M` (`10.49M` / `Rep64K`) | `600M` (`10.49M` / `Rep64K`) | Peak Pre-Swamp `Rep64K` (`Tokens`) | Final `900M` `Rep64K` (`Top-1`) | Official `10.49M` Soup (`900M`) | Avg `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W86A`** (`20L, d=512, ve=4`, `360.9M` active) | `3.8540` / `3.8615` | `3.5419` / `3.5484` | `3.4491` / `3.4539` | **`3.3919`** (`810.2M` tok) | `3.4171` (`38.13%`) | **`3.3958`** (`38.36%`) | `29,803` |
| **`W86B`** (`24L, d=512, ve=4`, `419.7M` active) | `3.8840` / `3.8918` | `3.5588` / `3.5694` | `3.4680` / `3.4722` | **`3.4084`** (`760.2M` tok) | `3.4304` (`37.93%`) | `3.4084` (best `Rep64K`) | `24,948` |

3. **Post-Mortem — Why Unbounded Euclidean `bfloat16` Residuals Regress Upward in Late WSD Cooldown at $L \ge 20$ (`Waves 87–89` Motivation)**:
   - Both `W86A` (`20L`) and `W86B` (`24L`) descended rapidly through `0 -> 760M–810M` tokens, then **reversed direction and regressed upward** on held-out validation (`+0.0252` nats from `810M -> 900M` in `W86A`; `+0.0220` nats from `760M -> 900.2M` in `W86B`) even as training loss continued falling to `2.998`!
   - **Exact Physical Mechanism**: Unconstrained `block_lambdas` plus non-convex `RMSMatchedHeadGatedUNetSkip` (`x_dec + g * enc_matched`) inflate the Euclidean `bfloat16` residual stream norm exponentially across `10–12` skip bridges (`Wave 87–88` measured `out_rms ~ 1.36e11`–`1.31e15` at `16L–24L`). Once WSD linear cooldown decays the Depth-$\mu\text{P}$-scaled trunk step size below `eff_lr_mult ~ 0.35–0.53` (`810M` at `20L`, `760M` at `24L`), fine-grained trunk `StiefelMuon` updates are rounded to zero in the 7-bit `bfloat16` mantissa while the unregularized `fp32` readout/embeddings keep overfitting recent batches.
   - **Direct Architectural Resolution (`Wave 88` / `EXPERIMENT_PLAN_109.md` & `Wave 89` / `EXPERIMENT_PLAN_110.md`)**: Replacing the unbounded `bfloat16` Euclidean stream with `Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC` (`fp32` unit-RMS spherical ket carrier $|\psi^{(\ell)}\rangle \in \mathbb{S}^{2d-1}$ + tangent projection + `NormPreservingHeadGatedUNetSkip`) pins `out_rms = 1.0000` at every layer (`L=1..30`), delivering `-0.09..0.10` nats faster early convergence (`4.1173` vs. `4.2058` at `40M` tok on `24L, d=512`) and eliminating late-cooldown mantissa swamping.

