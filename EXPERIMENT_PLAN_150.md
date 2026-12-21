# EXPERIMENT_PLAN_150 — Wave 131: Gate-G4 Born `CPLM` Copy/Pointer (`SR-2a`), Stratified Horvitz-Thompson (`SR-2b`), `10L` + Case-Canon, & 5-Bucket / $R_{\text{PR}}$ / GradNorm Audit

## 1. Hypotheses & Motivation
Building directly on our certified Wave 130 `Arm E2` base (`3.5641 baseline / 3.5306 carry_kv` @ `0.1894 EF`, `ANVIL2`, `x0_only`, `sparse_per_hit_wd = 0.001`, `cd = 0.65 linear`, `0` NaN skips), our 2×RTX 3090 Pass 2 delivered two orthogonal, Gate-G4 pure wins:
1. **`SR-2a` Gate-G4 Born `CPLM` Copy/Pointer Head**: `-62.9` mnats Tail-EMA at `+0.24%` FLOPs (`d_copy = 64`, strictly causal `s < t` same-doc `B1-poly` pointer with upper-32 half-key induction shift `h_{s-1} -> x_s`, zero-`exp` probability blend `(1 - g_t) p_vocab + g_t p_copy`, exact log-space responsibility autograd). Directly attacks the `52.7%` in-context repeat tokens sitting in Wave 130's `rank > 100` tail.
2. **`SR-2b` Stratified Without-Replacement Horvitz-Thompson Sampler**: Deterministically fixing the top-`1,024` highest-`povm_w` Zipf head tokens alongside unique in-slice targets (`q = 1.0`, `K = 4,096` on `2,048`-token slices, exact `V_full * born_floor`) cuts sampling Jensen bias `150x` (`227 -> 1.51` mnats) and yielded `-34.1` mnats (`+0.42%` Top-1) on 3090.
3. **Diagnostic & `0.227 EF` Stack (`Arm F2`)**: Adding `10L` depth (filling our `<= 0.23 EF` ceiling), zero-FLOP ASCII case-insensitive GPT-2 BPE token canonicalization on the `10M × 1024` hash keys, and separate group grad clipping (informed by `GradNorm(Embed/Sparse) / GradNorm(Backbone)` telemetry).

## 2. Experimental Matrix (~75-Min Single `v6e-1` Session, Immediate Auto-Delete After Arm F2)

| Arm | Depth | Horizon | `EF` | Changes Over `W130 Arm E2` (`3.5641 / 3.5306`) |
|---|---:|---:|---:|---|
| **Arm F1** (`w131_f1_cplm_strat_8l_330m`) | `8L` | `330M` | `~0.190` | `+ SR-2a CPLM` (`d_copy=64`, `s < t` same-doc) `+ SR-2b Stratified-HT` (`top-1024 povm_w`, `K=4096`) |
| **Arm F2** (`w131_f2_cplm_10l_case_330m`) | `10L` | `330M` | `~0.227` | `Arm F1` `+ 10L depth` `+ case-insensitive 10M×1024 sparse LUT` `+ separate group grad clipping` |

Both arms log:
- Official `10.49M` FineWeb Shard-0 `baseline` & `carry_kv` (`zero_data_peek_verified == True`, with full 2048-tok rolling `CPLM` carry in `carry_kv`).
- **5-Bucket Target-Rank CE** (`Rank 1`, `Ranks 2–5`, `Ranks 6–50`, `Ranks 51–1000`, `>1000`) + **`Top-5 − Top-1`** gap + hidden-state **Participation Ratio $R_{\text{PR}}$**.
- **`CPLM` telemetry**: `mean_g_t`, `max_g_t`, `in_ctx_pct`, `copy_hit_nll_savings`, `vocab_only_ce` vs `blended_ce`.
- **Live training `GradNorm(Embed/Sparse) / GradNorm(Backbone)` ratio**.

## 3. Top-of-File Named Constants Synchronization (Rule 7)
- `WAVE131_COPY_DIM = 64`, `WAVE131_COPY_GATE_BIAS_INIT = -3.5`, `WAVE131_COPY_VAC_RAW_INIT = 0.25`, `WAVE131_COPY_VAC_SCALE = 0.005`, `WAVE131_COPY_VAC_EPS = 1e-6`, `WAVE131_COPY_GAMMA_RAW_INIT = 0.10`, `WAVE131_COPY_PROB_FLOOR = 1e-12`: Exact `SR-2a` `AtgBornCopyPointerHead` constants.
- `WAVE131_STRAT_HEAD_K = 1024`, `WAVE131_SAMPLED_SLICE_TOKENS = 2048`, `WAVE131_SAMPLED_K = 4096`: Exact `SR-2b` Stratified-HT constants.
- `WAVE131_5BUCKET_NAMES = ("rank_1", "rank_2_5", "rank_6_50", "rank_51_1000", "rank_gt_1000")`: 5-bucket Target-Rank CE partition.

## 4. Verification & Acceptance Gates
1. `pytest -v tests/test_wave131_cplm_and_strat_ht.py`: Verifies strict `s < t` causality + `<BOS>` doc isolation, Stratified-HT `q=1.0` determinism + exact `E[Z_hat] == Z_full` unbiasedness, `CPLM` log-space responsibility gradient exactness, 5-bucket conservation + `Top-5 − Top-1` + $R_{\text{PR}}$, case-canon LUT preservation of `<|endoftext|>`, and separate group grad clipping.
2. `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py`: `AST PASS` and `ALL 6 GATES PASSED` (`0` forbidden ops, `0` legacy edits).
3. In-TPU Official `10.49M` FineWeb Shard-0 cert (`training_shards_read == 0`, `HBM <= 27.5 GiB`, `0` NaN skips) + immediate `v6e-1` deletion.

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used**: `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, Wave 128–130 shared builders.
- **`Build-Before-Launch` Scripts**: [`scripts/run_wave131_cplm_and_strat_ht.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave131_cplm_and_strat_ht.py) executing Arms `F1` & `F2` autonomously with live `GradNorm` ratio telemetry, 5-bucket/$R_{\text{PR}}$ autopsy, and Official `10.49M` certs.
- **`Nice-to-Have` Scripts**:
  1. `scripts/compare_rank_buckets_and_rpr.py`: Side-by-side 5-bucket Rank-CE + $R_{\text{PR}}$ + `CPLM` hit-savings table generator across Wave 130–132 JSONs.
