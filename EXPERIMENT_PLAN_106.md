# Experiment Plan 106 — Wave 85: Active Dense-Compute Normalization, Branched `600M -> 900M` Early-Cooldown Counterfactuals (`W82` & `W83B`), and `12L` Ket-Flow `T=2048` `< 3.280` Official Shard-0 Speedrun

**Wave**: `Wave 85` (`W85A` Telemetry/Compute Normalization, `W85B` Branched `600M -> 900M` Early-Cooldown Counterfactuals, `W85C` Unified `12L + D2 Ket-Flow + T=2048` `1.8B` Speedrun)  
**Date**: `2026-11-13`  
**Canonical Dataset & Validation Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50,257$, Tensor-Core padded $V_{\text{pad}} = 50,304$); validated on **both** the homogeneous `16,384`-token screening slice (`fineweb_val_000000.bin` first `16,384` tokens, for continuous trajectory curves) **and** the canonical **`10,485,760`-token (`10 * 2^20`) Official `FineWeb` Shard-0** benchmark (`evaluate_wave80_chunked_official_shard0_validation`).

---

## 1. Hypotheses & Quantitative Success Criteria

### H1 — Active Dense-Compute (`compute_tflops`) & Dual-Scale (`16K` vs. `10.49M`) Telemetry Integrity (`Option 1`)
- **Problem Diagnosed**:
  1. Speedrun loggers previously computed $\text{TFLOPs} = 6 N_{\text{total}} D / 10^{12}$ using total parameter storage $N_{\text{total}}$, charging sparse `nn.Embedding` lookup tables (`wte_ket` `51.51M` + `3` `ve_banks` `154.53M` = `206.05M` parameters that execute `0` dense GEMM FLOPs) as if they were dense matrix multiplications (`2,064,459` TFLOPs for `W83B` vs. `1,229,913` TFLOPs for `W82`, plus a `* 1e-3` fallback unit mismatch in WebUI `getEvalX`).
  2. Appending the post-run `10,485,760`-token Official Shard-0 certification as a second `[Epoch 1.00 | Step S | 900.01M tok]` entry in `evals` drew an artificial `+0.061..+0.086`-nat vertical spike at `x = 900M` on the `16,384`-token trajectory polylines.
- **Hypothesis & Quantitative Gate**:
  - Excluding zero-matmul sparse embedding tables (`wte`, `wte_ket`, `ve_banks`, `MultiHashBigramKetBank.tables`) yields $N_{\text{active\_dense}} = 176.25\text{M}$ for `W82` and $176.27\text{M}$ for `W83B` (`|Δ| < 0.02%`, `~951.8k` TFLOPs at `900M` tok), $184.71\text{M}$ for `W84C` (`997.5k` TFLOPs), and $234.98\text{M}$ for `W83C` (`1,268.9k` TFLOPs).
  - Separating `official_10m_val_ce` (`◆` diamond endpoint markers + dedicated leaderboard column) from homogeneous `evals` (`16K` screening curve) guarantees **`0` duplicate-step `+0.03`-nat spikes** across `100%` of `runs_catalog` trajectories (`max_duplicate_step_jump == 0.0`).

### H2 — Branched `600M -> 900M` Early-Cooldown Counterfactuals on `W82` & `W83B` (`Option 2`)
- **Motivation**: Both `W82` (`ve=0`, `3.4036` `16K` / `3.4781` `10.49M`, constrained by late `720M` cooldown onset and a `5%` LR floor) and `W83B` (`ve=3`, `3.3570` `16K` / `3.3496` soup / `3.4177` `10.49M`, where `STR` hit `0.000` at `550M–720M` under `B = 128K`) maintained steep downward `d(CE)/d(tok)` slopes at `900M`.
- **Hypothesis & Quantitative Target**:
  - Branching directly from the saved `600M` `SlowEMA` checkpoints onto unseen `FineWeb` `Shards 7..9` (`600,112,896 -> 900,000,000` tokens) with `8` zero-LR optimizer-state preconditioning steps (`max_weight_diff == 0.0`), a `16`-step gentle ramp, and a full `300M`-token linear WSD quench to `lr_floor = 0.01` (`+ B = 256K` on `W83B`) will beat each parent's `900M` `16K` and `10.49M` Official Val CE (`<= 3.385` `16K` for `W82` branch vs. `3.4036`; **`<= 3.320` and testing `< 3.280` on `16K`** for `W83B` branch vs. `3.3496`, plus exact `10,485,760`-token Official Shard-0 certification).

### H3 — Unified `12L, d=512, ve=3` + `D2` Auxiliary Ket-Flow Denoiser + `T=2048` `1.8B`-Token Speedrun (`Option 3`)
- **Motivation**:
  - `Wave 83C` (`12L, d=512, ve=3, T=1024, B_max=256K, cd=0.35`) reached **`3.2799`** on `16K` X-Ray and **`3.3656`** on Official `10.49M` Shard-0 at `900M` tokens (`-0.0521` nats vs. `8L` `W83B`).
  - `Wave 84C` (`8L + D2 Aux Ket-Flow Score Matching S=0`) improved `8L` by an additional `-0.0225` nats on `16K` (`3.3271`) and `-0.0057..0.025` nats across checkpoints with **`0` extra inference FLOPs**.
  - Extending `<BOS>`-packed `FlexAttention` + `CopyGate` from $T = 1024 \to 2048$ cuts orphan mid-document prefixes in half while unlocking long-range entity copy, and doubling unique `FineWeb` tokens from `900M -> 1.8B` (`Shards 1..18`) provides `-0.065..-0.085` nats of Chinchilla token scaling.
- **Hypothesis & Quantitative Target**:
  - At the `900M` iso-token milestone, `W85C` (`12L + D2 Aux Ket-Flow + T=2048`) achieves **`< 3.350` Official `10.49M` Shard-0 Val CE** (beating `W83C`'s `3.3656`).
  - At `1.8B` tokens (`35%` WSD cooldown `1.17B -> 1.80B` + Riemannian Spectral-Envelope Soup), `W85C` breaks **`<= 3.280` Val CE on the full `10,485,760`-token Official `FineWeb` Shard-0**!

---

## 2. Planned Changes (Strict Execution Order: Option 1 $\to$ Option 2 $\to$ Option 3)

All new modules obey Rules 1–9 of [`docs/SCRIPT_BEST_PRACTICES.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SCRIPT_BEST_PRACTICES.md) (`<= 1,000` SLOC soft limit, `<= 8` function arguments, frozen `@dataclass` configs, zero legacy boolean flags, top-of-file named constants):

1. **Track A (`Option 1` — Complete & Verify First)**:
   - **New Shared Normalizer Module**: [`src/qdlblocks/benchmarks/active_compute_and_eval_normalizer.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/active_compute_and_eval_normalizer.py)
     - `ActiveComputeBreakdown`, `count_active_dense_and_sparse_params(model)`, `infer_active_dense_params_m(run_key, raw_payload, model_card)`
     - `split_homogeneous_trajectory_and_official_10m(evals, raw_payload, active_dense_params_m)`
     - `normalize_run_artifacts_in_place(live_logs_dir, model_cards_dir, summary_dir)`
   - **Logger, Ingestor, SQLite, & WebUI Updates**:
     - [`src/qdlblocks/benchmarks/experiment_logger.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/experiment_logger.py): add `active_dense_params_M: float | None = None` to `ExperimentIntentSpec` and `log_official_shard0(step, metrics)` (plus automatic routing if `eval_scope == "official_10m"` in `log_eval`) emitting `[OFFICIAL_SHARD0_10M ...]` lines instead of duplicate `[Epoch ...]` spikes.
     - [`src/qdlblocks/benchmarks/wave_ingestor.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave_ingestor.py) & [`src/qdlblocks/benchmarks/db.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/db.py): propagate `active_dense_params_M`, `official_10m_val_ce`, `official_10m_val_ppl`, `official_10m_top1_acc`, and `xray_soup_val_ce`, and compute `compute_tflops` strictly from `active_dense_params_M`.
     - [`scripts/monitor_colab_runs.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py): parse `[OFFICIAL_SHARD0_10M ...]`, deduplicate legacy post-run jumps in `parse_log_metrics`, fix `getEvalX` (`6.0 * activeP * tokens_M`), add **`◆ 10.49M Official Diamonds`** chart overlay toggle, and add sortable **`Official 10.49M CE`** leaderboard column.
   - **Reusable Backfill CLI**: [`scripts/normalize_webui_compute_and_eval_scales.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/normalize_webui_compute_and_eval_scales.py).

2. **Track B (`Option 2` — Build & Launch Second)**:
   - **Fleet Checkpoint Pre-Upload Support**: Extend [`scripts/colab_fleet.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py) to support optional `"pre_upload": [{"local": "...", "remote": "..."}]` entries per run via `colab upload -s <session>` before launching detached processes.
   - **Clean Branched Counterfactual Module**: [`src/qdlblocks/benchmarks/wave85_branched_cooldown_counterfactual.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave85_branched_cooldown_counterfactual.py)
     - `Wave85BranchedCooldownSpec`: loads any polymorphic `600M` `SlowEMA` checkpoint (`W82` or `W83B`), advances `BOSAlignedMultiShardStreamer` to `start_tokens = 600_112_896` (`Shards 7..9` unseen tokens), seeds the `0..600M` `evals` prefix from the parent run's `_results.json` for seamless WebUI overlay, runs `W85_BRANCH_PRECOND_STEPS = 8` zero-LR optimizer preconditioning steps + `W85_BRANCH_RAMP_STEPS = 16` gentle ramp into a smooth linear WSD quench (`start_lr_mult -> 0.01`), evaluates `16K` X-Ray every `10M` tokens, runs Riemannian Spectral-Envelope Soup (`600M` anchor + midpoint `750M` anchor vs. `900M` final), and certifies Official `10,485,760`-token Shard-0 (`log_official_shard0`).
   - **CLI & Fleet Manifest**:
     - [`scripts/run_wave85_branched_cooldown.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave85_branched_cooldown.py)
     - `W82` branch (`w85a_w82_branch600m_cd33_floor01_900m`) launched detached on `local_rtx5060ti` (`B = 131,072`, `0` CU/hr).
     - `W83B` branch (`w85b_w83b_branch600m_b256k_cd33_900m`) launched detached via [`configs/wave85b_w83b_branch_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave85b_w83b_branch_fleet.json) on `gpu_g4_w6_1` (`RTX PRO 6000 Blackwell 96GB`, `B = 262,144`, ~`62 min`).

3. **Track C (`Option 3` — Build & Launch Third Once Option 1 Is Complete & Option 2 Is Running)**:
   - **Multi-Shard (`1..18`, `1.8B` Token) Downloader & `12L + D2 Ket-Flow + T=2048` Module**:
     - [`src/qdlblocks/benchmarks/wave85_unified_12l_ketflow_2048_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave85_unified_12l_ketflow_2048_runner.py) composing `Wave84QuantumDenoiserBatonLM` (`num_layers=12, complex_dim=512, seq_len=2048, num_ve_banks=3, refinement_mode=AUX_SCORE_ONLY_S0, hash_prior_mode=NONE, lindblad_mode=NONE`), extended `ensure_official_fineweb_shards_cached(max_shards=18)`, `BOSAlignedMultiShardStreamer` at `T = 2048`, `DynamicThermalGapBatchController` (`B: 32K -> 64K -> 128K -> 256K`, `35%` WSD cooldown), and Official `10,485,760`-token Shard-0 certification at **both** `900M` (iso-token comparison) and `1.8B` (record attempt, evaluated at both `T_val = 1024` and `T_val = 2048` causal document-packed Shard-0).
   - **CLI & Fleet Manifest**:
     - [`scripts/run_wave85c_12l_ketflow_1p8b_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave85c_12l_ketflow_1p8b_speedrun.py)
     - [`configs/wave85c_12l_ketflow_1p8b_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave85c_12l_ketflow_1p8b_fleet.json) on `gpu_g4_w6_2`.

---

## 3. Named Constants Ledger (Rule 7 Synchronization)

| Constant | Value | Module | Physical / Mathematical Rationale |
| :--- | :---: | :--- | :--- |
| `FLOPS_PER_PARAM_TOKEN_FWD_BWD` | `6.0` | `active_compute_and_eval_normalizer.py` | Standard dense GEMM forward (`2N`) + backward (`4N`) FLOPs per active non-embedding parameter per token. |
| `FINEWEB_PADDED_VOCAB_50304` | `50_304` | `active_compute_and_eval_normalizer.py` | Tensor-Core `128`-aligned vocabulary rows in `wte_ket` and `ve_banks`. |
| `FINEWEB_VALID_LM_HEAD_ROWS` | `50_257` | `active_compute_and_eval_normalizer.py` | Active GPT-2 BPE vocabulary rows in untied dense `lm_head` projection (`51,463,168` params at $D=1024$). |
| `DUPLICATE_STEP_OFFICIAL_JUMP_MIN_NATS` | `0.025` | `active_compute_and_eval_normalizer.py` | Minimum `+ΔCE` threshold identifying legacy untagged post-run `10.49M` Official Shard-0 evals appended at an identical step/token index as the final `16K` screening eval. |
| `W85_BRANCH_DEFAULT_START_TOKENS` | `600_112_896` | `wave85_branched_cooldown_counterfactual.py` | Exact `600M` `SlowEMA` checkpoint token offset (`Shard 7` start, zero overlap with `0..600M`). |
| `W85_BRANCH_DEFAULT_TARGET_TOKENS` | `900_000_000` | `wave85_branched_cooldown_counterfactual.py` | Canonical `900M` iso-token horizon (`300M` unseen cooldown tokens). |
| `W85_BRANCH_MIDPOINT_TOKENS` | `750_000_000` | `wave85_branched_cooldown_counterfactual.py` | Mid-quench `SlowEMA` snapshot milestone (`750M` tokens) for Riemannian spectral trajectory soup. |
| `W85_BRANCH_PRECOND_STEPS` | `8` | `wave85_branched_cooldown_counterfactual.py` | Zero-LR (`lr = 0.0, stiefel_penalty = 0.0`) forward+backward steps warming `StiefelMuon` momentum/NorMuon and `AdamW` second moments with `0.0` weight perturbation. |
| `W85_BRANCH_RAMP_STEPS` | `16` | `wave85_branched_cooldown_counterfactual.py` | Gentle linear warmup steps from `W85_BRANCH_RAMP_INIT_FRAC * start_lr_mult` to `start_lr_mult` before linear WSD quench. |
| `W85_BRANCH_RAMP_INIT_FRAC` | `0.15` | `wave85_branched_cooldown_counterfactual.py` | Initial step-1 LR fraction during post-preconditioning ramp so `Hot` weights stay inside the `600M` `SlowEMA` valley. |
| `W85_BRANCH_START_LR_MULT_128K` | `1.45` | `wave85_branched_cooldown_counterfactual.py` | Initial cooldown LR multiplier for `B = 128K` branched `SlowEMA` quench (`W82`). |
| `W85_BRANCH_START_LR_MULT_256K` | `1.60` | `wave85_branched_cooldown_counterfactual.py` | Initial cooldown LR multiplier for `B = 256K` branched `SlowEMA` quench (`W83B`). |
| `W85_BRANCH_MIN_LR_FLOOR` | `0.01` | `wave85_branched_cooldown_counterfactual.py` | Terminal `1%` WSD learning-rate floor at `900M` tokens (`5x` deeper cool than `W82`'s `0.05` floor). |
| `W85_DEFAULT_STREAM_COUNT` | `128` | `wave85_branched_cooldown_counterfactual.py` | Canonical `128`-stream `<BOS>`-aligned shard stripe count preserved across `B = 128K` and `B = 256K` counterfactuals. |
| `W85_XRAY_VAL_TOKENS` | `16_384` | `wave85_branched_cooldown_counterfactual.py` | Homogeneous `FineWeb` Shard-0 screening validation budget (`16 * 1024`) matching `Waves 82–84`. |
| `W85C_NUM_LAYERS_12L` | `12` | `wave85_unified_12l_ketflow_2048_runner.py` | Deep `12L` quantum U-Net backbone depth (`6` middle compositional blocks + `6` RMS-gated skip bridges). |
| `W85C_COMPLEX_DIM_512` | `512` | `wave85_unified_12l_ketflow_2048_runner.py` | Complex Hilbert ket width ($d = 512$, real embedding width $D = 1024$). |
| `W85C_NUM_VE_BANKS_3` | `3` | `wave85_unified_12l_ketflow_2048_runner.py` | Mirror-symmetric sparse value-embedding bank count (`L0..L2 <-> L9..L11`). |
| `W85C_SEQ_LEN_2048` | `2048` | `wave85_unified_12l_ketflow_2048_runner.py` | Long-context `<BOS>`-packed `FlexAttention` + `CopyGate` training sequence length. |
| `W85C_TARGET_TOKENS_1P8B` | `1_800_000_000` | `wave85_unified_12l_ketflow_2048_runner.py` | `18`-shard (`1.8B` unique `FineWeb` tokens) horizon targeting `< 3.280` Official `10.49M` Shard-0 Val CE. |
| `W85C_MAX_FINEWEB_SHARDS` | `18` | `wave85_unified_12l_ketflow_2048_runner.py` | Maximum official `kjj0/fineweb10B-gpt2` training shards (`fineweb_train_000001..000018.bin`) cached on Colab. |
| `W85C_COOLDOWN_FRACTION_35` | `0.35` | `wave85_unified_12l_ketflow_2048_runner.py` | Linear WSD cooldown fraction (`1.17B -> 1.80B`) matching `Wave 83C`'s winning `35%` quench. |
| `W85C_WARMUP_STEPS` | `180` | `wave85_unified_12l_ketflow_2048_runner.py` | Initial linear LR warmup steps at `B_init = 32,768` (`16 x 2048`). |
| `W85C_DEFAULT_MICRO_BATCH_80GB` | `8` | `wave85_unified_12l_ketflow_2048_runner.py` | Tensor-Core micro-batch (`8 x 2048 = 16,384` tok/micro-step) matching `16 x 1024` activation footprint on `80–96 GB` GPUs. |
| `W85C_MILESTONE_EVAL_TOKENS` | `(300M..1.5B)` | `wave85_unified_12l_ketflow_2048_runner.py` | Mid-run Official `10.49M` Shard-0 certification milestones (`300M, 600M, 900M, 1.2B, 1.5B`). |
| `DEFAULT_SERVER_RELOAD_TIMEOUT_SEC` | `10.0` | `scripts/colab_fleet.py` | HTTP socket timeout for zero-downtime `/api/reload` notifications across `135+` model cards. |
| `PRE_UPLOAD_CHUNK_BYTES` | `18_874_368` | `scripts/colab_fleet.py` | `18 MiB` binary upload chunk size (`~24 MiB` base64 JSON) staying safely under Colab's `32 MiB` `/api/contents/` proxy cap. |
| `PRE_UPLOAD_PART_RETRIES` | `3` | `scripts/colab_fleet.py` | Per-chunk retry ceiling for resumable `colab upload` artifact staging. |

---

## 4. Testing & Verification Gates

1. **Unit & Regression Tests (`tests/test_wave85_compute_norm_and_branched_cooldown.py`)**:
   - Verify `count_active_dense_and_sparse_params` and `infer_active_dense_params_m` match exact parameter counts on `W82` (`176.25M` active vs `227.76M` total), `W83B` (`176.27M` active vs `382.30M` total), `W84C` (`184.71M` active vs `390.76M` total), and `W83C` (`234.98M` active vs `441.03M` total).
   - Verify `split_homogeneous_trajectory_and_official_10m` and `StandardizedExperimentLogger.log_official_shard0` produce `0` duplicate-step spikes (`max_duplicate_step_jump == 0.0`) while preserving `official_10m_val_ce`.
   - Verify `Wave85BranchedCooldownSpec` zero-LR preconditioning (`max_weight_diff == 0.0`), unseen-shard streamer offset (`consumed_tokens >= 600_112_896`), and `2`-step CPU/CUDA smoke test.
   - Verify `Wave85C` `12L + D2 Ket-Flow + T=2048` forward+backward + `active_dense_params_M` parity.
2. **AST Signature & SLOC Gate**:
   - `scripts/ast_signature_and_length_linter.py --strict` passes with `0` violations across all new/modified modules and scripts.
3. **Live WebUI Snapshot Verification**:
   - Query `http://127.0.0.1:8765/api/snapshot` after Option 1 restart and confirm `W82` and `W83B` report `~951.8k` TFLOPs (`|Δ| < 0.1%`), `0` duplicate `900.006M` spike in `evals`, and populated `official_10m_val_ce` (`3.4781`, `3.4177`, `3.4120`, `3.3656`).

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- Plan pre/post audit:
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 106 --skip-pytest --json-out .cache/verify_plan106.json
  ```
- AST SLOC & signature linter:
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --paths src/qdlblocks/benchmarks/active_compute_and_eval_normalizer.py src/qdlblocks/benchmarks/wave85_branched_cooldown_counterfactual.py scripts/normalize_webui_compute_and_eval_scales.py scripts/run_wave85_branched_cooldown.py
  ```
- Colab fleet launch, monitoring (`<10ms` snapshot), & WebUI sync:
  ```bash
  /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave85b_w83b_branch_fleet.json
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py --once
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload
  ```

### 5.2 `Build-Before-Launch` Scripts (Implemented in Wave 85)
1. [`scripts/normalize_webui_compute_and_eval_scales.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/normalize_webui_compute_and_eval_scales.py): Deterministic CLI that backfills `active_dense_params_M`, active-dense `compute_tflops`, and separated `official_10m_val_ce` across all `.cache/live_logs/*.log`, `*_results.json`, `.cache/model_cards/*.json`, and `.cache/benchmarks.db`.
2. [`scripts/run_wave85_branched_cooldown.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave85_branched_cooldown.py): Reusable CLI launching zero-shock branched WSD cooldown counterfactuals from any saved milestone `.pt` checkpoint on local or Colab GPUs.
3. [`scripts/run_wave85c_12l_ketflow_1p8b_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave85c_12l_ketflow_1p8b_speedrun.py): Master CLI for the `12L + D2 Aux Ket-Flow + T=2048` multi-shard (`900M / 1.8B`) speedrun.
4. `pre_upload` manifest extension in [`scripts/colab_fleet.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py): Declarative `colab upload -s <session>` pre-staging for branched checkpoint runs.

### 5.3 `Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md` & Surfaced to User)
1. `scripts/xray_16k_vs_official_10m_calibration_gap_analyzer.py`: Fits the empirical mapping and Zipf-decile variance between the `16,384`-token screening slice and the `10,485,760`-token Official Shard-0 benchmark across `Waves 80–85` (`ΔCE ≈ +0.068..+0.086` nats) and identifies a stratified `65,536`-token micro-slice with `< 0.005`-nat bias to `10.49M` Shard-0.
2. `scripts/multi_checkpoint_riemannian_trajectory_soup_explorer.py`: Extends 2-point `riemannian_spectral` soup to $K$-checkpoint Fréchet/Karcher barycenter averaging across `(600M, 750M, 825M, 900M)` WSD cooldown snapshots.

---

## 6. Empirical Results & Post-Mortem Ledger (Updated Live)

### 6.1 Option 1 (`Track A`) — Active Dense-Compute Normalization & Dual-Scale (`16K` vs. `◆ 10.49M`) Separation (`COMPLETE`)
- Backfilled **`355` cached run artifacts** via [`scripts/normalize_webui_compute_and_eval_scales.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/normalize_webui_compute_and_eval_scales.py) (`max_duplicate_step_jump == 0.0` across `100%` of trajectories).
- Live `/api/snapshot` verification on `http://127.0.0.1:8765`:

| Run Key | Architecture | Total Params (`M`) | Active Dense Params (`M`) | Active Compute @ `900M` (`TFLOPs`) | Final `16K` Val CE (Soup) | Official `◆ 10.49M` Shard-0 CE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `w82_..._900m_wsd` | `8L, d=512, ve=0, T=1024` | `227.76` | **`176.25`** | **`951,744`** | `3.4036` | **`3.4781`** |
| `w83b_..._900m_wsd` | `8L, d=512, ve=3, T=1024` | `382.30` | **`176.26`** | **`951,801`** | `3.3570` (`3.3496`) | **`3.4177`** |
| `w84c_8l_d512_quantum_denoiser_900m_wsd` | `8L, d=512, ve=3 + D2 Ket-Flow` | `390.76` | **`184.71`** | **`997,451`** | `3.3301` (`3.3271`) | **`3.4120`** |
| `w83c_d512_12l_t1024_ve3_b256k_cd35_900m_wsd` | `12L, d=512, ve=3, B=256K` | `441.03` | **`234.98`** | **`1,268,903`** | **`3.2818`** (**`3.2799`**) | **`3.3656`** |

### 6.2 Option 2 (`Track B`) — Branched `600M -> 900M` Early-Cooldown Counterfactuals (`COMPLETE`)
- Both zero-shock `600M -> 900M` early-cooldown counterfactuals (`precond_max_abs_weight_diff == 0.0`, `exact_parent_bos_replay` onto unseen `FineWeb` `Shards 7..9`, linear WSD quench to `lr_floor = 0.01`, plus 2-anchor Riemannian/trajectory soup) completed cleanly and beat their `900M` parents by **`-0.0175` to `-0.0293` nats** across both `16,384`-token X-Ray and `10,485,760`-token Official Shard-0 benchmarks:

| Run Key | Parent Baseline (`900M`) | Branched Schedule (`600M -> 900M`) | `16K` Val CE (Single / **Soup**) | $\Delta$ vs. Parent (`16K`) | `◆ 10.49M` Official Shard-0 CE (**PPL** / Top-1) | $\Delta$ vs. Parent (`◆ 10.49M`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`w85a_w82_branch600m_cd33_floor01_900m`** (`local_rtx5060ti`) | `W82` (`3.4036` `16K` / `3.4781` `10.49M`) | `B = 131,072`, `lr = 1.45 -> 0.01` (`20.7k tok/s`) | `3.3792` / **`3.3784`** | **`-0.0252`** | **`3.4527`** (`31.59` / `36.88%`) | **`-0.0254`** |
| **`w85b_w83b_branch600m_b256k_cd33_900m`** (`gpu_g4_w6_1` A100) | `W83B` (`3.3570` single, `3.3496` soup / `3.4177` `10.49M`) | `B = 262,144`, `lr = 1.60 -> 0.01` (`83.7k tok/s`) | `3.3281` / **`3.3277`** | **`-0.0293`** (`-0.0219` vs soup) | **`3.4002`** (`29.97` / `37.47%`) | **`-0.0175`** |

- **Empirical Answer to the `< 3.28` Noise-Floor Hypothesis**:
  1. **Thermal Step-Radius Noise Fully Quenched**: Widening the linear WSD cooldown from `20%` (`720M -> 900M`) to `33.3%` (`600M -> 900M`, `lr_floor = 0.01`) and doubling `W83B` to `B = 256K` eliminated the `550M–720M` `STR = 0.000` thermal stall—`W85B` matched `W83B`'s `900M` score (`3.3556`) `100M` tokens early at **`800.13M` tokens**, and set a new all-time **`8L` project record** (`3.3277` `16K`, **`3.4002` Official `10.49M` Shard-0**, `38.13%` `16K` Top-1, `37.47%` Official Top-1, beating `8L` `W84C` `3.4120`).
  2. **Why `8L` Settled at `3.3277` (`16K`) / `3.4002` (`10.49M`) Rather Than `< 3.280`**: Stratified X-Ray on `W85B` reveals that long-context tokens (`pos >= 128`, `62.4%` of validation tokens) **did** drop well below `3.28` to **`3.2350` CE** (`39.14%` Top-1) and in-doc copy reached **`1.8995` CE** (`57.34%` Top-1), while out-of-doc parametric recall (`4.5281` CE, `54.3%` of tokens) hit the intrinsic `8L` (`176.3M` active dense parameter) Chinchilla capacity ceiling at `900M` tokens. Meanwhile, the systematic gap between the `16K` screening prefix and the full `10.49M` Official Shard-0 remained invariant (`+0.0743` nats on `W85A`, `+0.0725` nats on `W85B`).
  3. **Direct Bridge to `W85C`**: Because `12L` (`W83C`, `235.0M` active dense) already crossed **`3.2799`** on `16K` (`3.3656` on `10.49M`) at `900M`, combining `12L` depth + `D2` Ket-Flow + `T = 2048` long-context `<BOS>` packing + `1.8B` tokens (`W85C`) directly targets the `~0.086`-nat gap required to push **Official `10.49M` Shard-0 itself `<= 3.280`**.

### 6.3 Option 3 (`Track C`) — Unified `12L + D2 Ket-Flow + T=2048` `1.8B` Speedrun (`COMPLETE` — **`3.2335` Official `◆ 10.49M` Shard-0!**)
- **`W85C` (`w85c_12l_d512_ve3_ketflow_t2048_1p8b_wsd` on `gpu_g4_w6_2` `NVIDIA A100-SXM4-80GB`)**:
  - Completed all `18` unique `FineWeb` shards (`fineweb_train_000001..000018.bin`, **`1,800.14M` tokens**, `Step 10,225`, `676.53 min` wall time, `43,006 tok/s` average / `46,158 tok/s` steady-state, `243.48M` active dense / `449.48M` total params, `2,629,838` active TFLOPs).
  - **Shattered the `3.280` Modded-NanoGPT Target on BOTH Validation Scales**:
    - **`16,384`-Token Screening Slice (`T=2048`)**: **`3.1590` Val CE** (`23.55 PPL`, **`40.02%` Top-1**, `70.04%` Top-5 — **`-0.1210` nats below `3.280`**, `-0.0240` nats below the `3.183` Slowrun reference!).
    - **Canonical `10,485,760`-Token (`10 * 2^20`) Official `FineWeb` Shard-0 (`T=2048`)**: **`◆ 3.2335` Val CE** (**`25.37 PPL`, `39.49%` Top-1** — **`-0.0465` nats below the `3.280` Modded-NanoGPT world-record target on full Official Shard-0!**).
  - **Full `300M -> 1,800M` Official `◆ 10.49M` Shard-0 & `16K` Milestone Progression**:

| Milestone (`tokens_M`) | Step | Active Compute (`TFLOPs`) | Schedule Phase (`tau`) | `16K` Screening CE | `◆ 10.49M` Official Shard-0 CE (**PPL** / Top-1) | Gap (`10.49M - 16K`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `300.16M` | `4,503` | `438,498` | `0.167` (`peak lr=1.95`) | `3.4834` | **`3.5570`** (`35.06` / `35.88%`) | `+0.0736` |
| `600.05M` | `5,647` | `876,613` | `0.333` (`peak lr=1.95`) | `3.3642` | **`3.4398`** (`31.18` / `37.05%`) | `+0.0756` |
| `900.20M` | `6,792` | `1,315,110` | `0.500` (`peak lr=1.95`, pre-cool) | `3.3144` | **`3.3879`** (`29.60` / `37.61%`) | `+0.0735` |
| `1,200.10M` | `7,936` | `1,753,225` | `0.667` (`cd=35%` quench onset) | `3.3032` | **`3.3774`** (`29.29` / `37.82%`) | `+0.0742` |
| `1,500.25M` | `9,081` | `2,191,723` | `0.833` (`mid-quench`) | `3.2254` | **`3.3030`** (`27.19` / `38.66%`) | `+0.0776` |
| **`1,800.14M`** | **`10,225`** | **`2,629,838`** | **`1.000` (`quenched + soup`)** | **`3.1590`** | **`3.2335`** (**`25.37`** / **`39.49%`**) | **`+0.0745`** |

  - **Key Takeaways Driving `Wave 86` (`EXPERIMENT_PLAN_107.md`)**:
    1. **Massive `-0.1439`-Nat Cooldown Yield (`3.3774 -> 3.2335` on `10.49M`, `3.3032 -> 3.1590` on `16K`)**: Linear WSD cooldown across the final `630M` tokens yielded `-0.144` nats on both benchmarks.
    2. **Constant `+0.0745`-Nat Prefix Bias (`16K` vs. `10.49M`)**: Across all 6 milestones (`300M..1,800M`), the offset `CE_10.49M - CE_16K` stayed locked within `+0.0735..+0.0776` nats (`+0.0745` at `1.8B`, identical to `W82`'s `+0.0745` and `W85A`'s `+0.0743`), proving it is a pure corpus-realization artifact of `fineweb_val_000000.bin[0:16,384]`—motivating `Wave 86` Track A's corpus-stratified `65,536`-token representative slice (`< 0.005`-nat bias).
    3. **Monotonic Depth-Convergence Scaling (`2L -> 4L -> 8L -> 12L -> 20L/24L`)**: Scaling depth from `12L` to `20L` and `24L` (`Wave 86` Track B) with Depth-$\mu\text{P}$ coherent residual LR scaling + `40%` WSD cooldown tests whether deeper Quantum U-Net Ket-Flow models converge below `3.280` Official `10.49M` Shard-0 in **half the tokens (`900M`)**!



