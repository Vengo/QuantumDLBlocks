# EXPERIMENT_PLAN_147 — Wave 128 Full-Width `10M x 1024` Sign-Trick Sparse + Sampled Flat Homodyne (`<= 0.225 EF`)

## 1. Objective & Hypothesis
Close the `~347`-mnat gap from Wave 127 `Arm C2` (`3.6270` `baseline` / `3.5916` `carry` @ `0.1662 EF`, `No-WY`, `239.5k tok/s`) toward the **`< 3.280` Official `10.49M` Val CE under `<= 0.225 EF`** (`< 39s` on `8xH100`) speedrun frontier by addressing the three primary structural bottlenecks identified after Wave 127:
1. **Rank-32 Sparse Bottleneck → Full-Width `10M x 1024` Sign-Trick Table (`20.48 GB` BF16 HBM, Zero-State Indexed SGD)**:
   - Eliminates the `32 -> 1024` linear bottleneck by storing full-width `d_ri = 1024` vectors directly in a unified `10M`-row hashed bigram+trigram table with independent `+-1` sign hashing, zero-init (`0` FP32 scratch, `0` Step-0 noise), zero per-row optimizer state (`Peak HBM <= 27 GiB`), and direct `x0` + scalar `x_final` injection.
2. **`A2+S2` Cluster Quantization → Unbiased Sampled Flat `2b_r1_homodyne_plus` Born Readout (`K = 4,096` shared negatives for `tau < 0.70` → Full `50,304` for `tau >= 0.70`)**:
   - 100% Gate-G4 pure (`0` `exp`/`softmax`/`logsumexp`/`relu`/`sqrt`) algebraic analog of sampled-softmax using exact Horvitz-Thompson negative scaling `(V - U_pos) / U_neg` so $\mathbb{E}[\hat{Z}] \equiv Z_{\text{full}}$ with zero transition shift at `tau = 0.70`.
3. **Depth (`8L -> 10L`) + EOS-Aligned Best-Fit Document Packing (`EOSBestFitMultiShardStreamer`)**:
   - Uses our unused `0.166 -> 0.225 EF` headroom on `10L` depth and packs complete `<|endoftext|>`-bounded FineWeb documents from a `64`-doc lookahead pool.

## 2. Paired Experimental Design (`v6e-1`, `us-east5-a`, ~70 min total)
- **Pre-Flight Gate (`~60s`, `--preflight-only`)**: Verify `5_opt < 12%` and `Peak HBM <= 27 GiB` on `v6e-1` (`31.25 GiB` HBM) for BOTH `Arm D1` and `Arm D2` before training.
- **Arm D1 (`w128_d1_fullsparse_330m`, `330M` tokens, `~0.166 EF`)**: Exact 1-variable isolation over Wave 127 `Arm C2` (`8L x d_real=1024`, `No-WY`, `H=4x128r`, `3072r qt3_mlp`, `A2+S2`, `bos_aligned_100pct`), upgrading ONLY the sparse n-gram table to unified full-width `10M x 1024` sign-trick + zero-state indexed SGD.
- **Arm D2 (`w128_d2_sampled_10l_330m`, `330M` tokens, `~0.21–0.225 EF`)**: Stacks Arm D1's `10M x 1024` table + `10L` depth + `eos_best_fit` packing + sampled-to-full flat `2b_r1_homodyne_plus` readout (`K=4096` for `tau < 0.70`, full `50,304` for `tau >= 0.70`).
- **In-TPU Official `10.49M` Certification & Immediate Teardown**: Certifies BOTH `baseline` (`B=8, T=2048`) and `carry_kv` (`B=4, T=2048`) directly on `v6e-1` (`training_shards_read == 0`, ~25–35s each, zero `20.5 GB` `.pt` download), saves compact certified JSONs, and **deletes the `v6e-1` immediately** after Arm D2 finishes.

## 3. Named Constants (Rule 7 Synchronized with `wave128_speedrun_model.py`, `wave128_sampled_readout_and_eval.py`, & `run_wave128_speedrun.py`)
| Constant | Value | Rationale |
| --- | --- | --- |
| `WAVE128_DEFAULT_SPARSE_ROWS` | `10_000_000` | Unified full-width `10M x 1024` BF16 table (`20.48 GB` HBM <= `27 GiB` envelope) |
| `WAVE128_SIGN_BI_P1` / `P2` | `37199` / `29473` | Overflow-safe decorrelated `int32` primes for `+-1` bigram sign trick |
| `WAVE128_SIGN_TRI_P1` / `P2` / `P3` | `16381` / `27449` / `41117` | Overflow-safe decorrelated `int32` primes for `+-1` trigram sign trick |
| `WAVE128_SPARSE_IN_LAMBDA_INIT` | `1.0` | Direct unscaled injection into `x0` (zero-init table leaves Step-0 untouched) |
| `WAVE128_SPARSE_OUT_LAMBDA_INIT` | `0.05` | Single learnable scalar 1-hop skip into `x_final` for immediate rare n-gram grad |
| `WAVE128_SPARSE_LR_DEFAULT` | `0.15` | Zero-state indexed SGD LR scaled by `1/sqrt(B/16K)` above BF16 ULP |
| `WAVE128_SPARSE_STEP_CLIP` | `0.10` | Per-occurrence step bound preventing frequent-bigram Step-1 overshoot |
| `WAVE128_DEFAULT_SAMPLED_NEG_K` | `4096` | Shared uniform negatives giving `M = 8192` candidates (`6.14x` readout speedup) |
| `WAVE128_DEFAULT_FULL_VOCAB_TAU` | `0.70` | Exact full-`50,304` flat Born readout over final `30%` of training |
| `WAVE128_EOS_POOL_DOCS` | `64` | Lookahead document pool for `EOSBestFitMultiShardStreamer` |
| `WAVE128_PREFLIGHT_OPT_CEILING_PCT` | `12.0` | Hard `5_opt` + gather/scatter pre-flight latency gate |
| `WAVE128_PREFLIGHT_HBM_CEILING_GIB` | `27.0` | Hard HBM guardrail keeping `>= 4.25 GiB` margin on `31.25 GiB` `v6e-1` |

## 4. Verification Plan
1. `pytest -q tests/test_wave128_speedrun_model.py`: sign-hash `<BOS>` isolation + carry, zero-state SGD row-0 invariant, exact sampled-vs-full homodyne parity (`< 1e-4`), Arm D1 & D2 train step + in-TPU Official evaluator (`zero_data_peek_verified == True`), `EOSBestFitMultiShardStreamer`, and analytical `EF <= 0.228`.
2. `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`).
3. 60-second `v6e-1` pre-flight check (`5_opt < 12%` & `Peak HBM <= 27 GiB`), paired Arm D1 → Arm D2 run + in-TPU Official `10.49M` `baseline`/`carry_kv` cert, and immediate `v6e-1` deletion.

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used**: `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts**: `scripts/run_wave128_speedrun.py` (with integrated `--preflight-only` HBM + `5_opt` gate and in-TPU Official `10.49M` certifier).
- **`Nice-to-Have` Scripts**: `scripts/gcp_tpu_fleet.py` (automated `v6e-1` provisioning, shard pull from `gs://qdlblocks-data-3f145c04/fineweb10B/`, dashboard sync, and auto-delete-on-exit).
