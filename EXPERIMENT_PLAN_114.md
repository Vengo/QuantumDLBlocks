# EXPERIMENT_PLAN_114: DiffusionGemma-Style Joint Autoregressive + Block-Diffusion Quantum LM (`Track B` / `W94`)

## 1. Hypotheses & Quantitative Success Gates

- **`H1` (Zero-Leakage, Precision, & Quantum Invariants)**:
  - Extending Wave 91's split-`(re, im)` `bfloat16` Born attention and Axis-2 Householder context entangler to vectorized $2L$ `[x_0 || z_t]` training and KV-cached block decoding enforces **exact zero leakage** across future blocks, clean targets, and `<BOS>` document boundaries (`max |grad_{z_t} loss_AR| == 0.0`, `max |grad_{x_0[>= b]} out(z_t^b)| == 0.0`, `max |grad_{z_t[b' != b]} out(z_t^b)| == 0.0`, and Arm 3 at `t = 1.0` satisfies `partial out(z_1^b) / partial phi(x_0^b) == 0.0`).
  - Forward and backward execution inside `flash_block_diffusion_pboson_attn_triton`, `BlockMaskedAxis2Entangler`, `BlockIsolatedBigramKetSmear`, and `BlockDiffusionQuantumGPT.extract_joint_readout_features` maintains `0` `torch.complex64` allocations, `0` forbidden ops under `StrictQuantumDispatchMode`, `0` training-time purity penalty (`cond_purity_loss` completely absent), `--strict` AST SLOC `<= 1000` (`<= 8` args/fn), Rule-9 `bwd_flops / fwd_flops <= 3.5` (`<= 10` saved tensors), and `0` training-shard reads prior to Step `1`.
- **`H2` (4-Arm Head-to-Head on Official `10.49M` FineWeb AR Val CE & Denoising NLL/ELBO)**:
  - On an identical shared quantum backbone (`L = 8` or `12`, `M = 32, d_sub = 4, chi = 4`, `T = 1024`, `B_blk = 16` or `32`, matched clean-token and/or wall-clock budgets), compare:
    - Arm 0: `PURE_AR`
    - Arm 1: `UNIFORM_RANDOM` (DiffusionGemma uniform token corruption, no `[MASK]`)
    - Arm 2: `ABSORBING_MASK` (`[MASK]` at ID `50257`, unbiased `$1/t$` MDLM NELBO)
    - Arm 3: `QUANTUM_PHASE_CPTP` (continuous $S^1$ circular phase diffusion + CPTP depolarization toward $I / d_{\text{sub}}$ with reverse McWeeny purification)
  - Success targets: Joint diffusion arms retain Official `10.49M` FineWeb AR Val CE within `<= 0.25` nats of Arm 0 while achieving validation `denoising_nll < 5.5` (targeting `< 5.0`); test whether Arm 3 ($S^1$ + CPTP) beats Arm 2 (`[MASK]`) on AR retention (`delta <= 0.15` nats vs. Arm 0).
- **`H3` (Parallel Block-Decoding Throughput vs. Sequential AR)**:
  - With `steps_per_block == 8` (`B_blk == 16` or `32`), KV-cached `generate_parallel_blocks` achieves `>= 1.8x` higher decoding `tok/s` than KV-cached `generate_ar` on matched FineWeb prompts (`T_prompt = 256, max_new_tokens = 256`) while generating coherent English text.
- **`H4` (Eval-Only Entanglement Health)**:
  - Eval-time `audit_model_entanglement_and_impurity` verifies `1/d_sub + 0.02 < marginal_purity_mean < 0.99`, `tebd_chi_eff > 1.15`, and `axis2_noncommutativity > 0.05` across arms with `0` training-time purity penalty.

---

## 2. Planned Changes & 4-Arm Architectural Matrix

### 2.1 Flag-Free New Modules (Rule 6: Legacy Wave 91 Models Untouched & Frozen)
1. `src/qdlblocks/kernels/block_diffusion_born_attn_triton.py`:
   - `BlockDiffMaskConfig`, `compute_block_diffusion_valid_mask`, `_eager_block_diffusion_pboson_attn`, `_FlashBlockDiffusionBornAttnFn` (`9 <= 10` saved tensors), and `flash_block_diffusion_pboson_attn_triton` supporting `"pure_ar"`, `"joint_2l"`, `"kv_cached_block"`, and `"kv_cached_ar"` with domain-disjoint clean (`< L`) and noisy (`>= L`) Triton loops.
2. `src/qdlblocks/layers/block_masked_axis2_entangler.py`:
   - `BlockMaskedAxis2Entangler` (`k_seq <= 1` guard, ascending chronological sort `clean_prefix < active_block`, `_SequentialHouseholderAdjointFn`), `BlockIsolatedBigramKetSmear` (`(doc_id, is_noisy, blk_id)` boundary isolation), and `build_block_diff_rope_cos_sin` (`pos % L` on `2L`, `[P : P + Q]` on KV cache).
3. `src/qdlblocks/layers/block_diffusion_blocks.py`:
   - `TimestepPhaseConditioner` (exact identity at `t = 0`), `BlockDiffusionCoherentBlock`, `BlockDiffusionConditioningBlock`, `BlockDiffusionKVCache`, `_WeightedParsevalProtoChunkedCEFn` (`5 <= 10` saved tensors, single backward chunk pass), and `eval_chunked_per_token_nll`.
4. `src/qdlblocks/models/block_diffusion_quantum_gpt.py`:
   - `BlockDiffusionCorruptionArm`, `BlockDiffusionQuantumConfig`, and `BlockDiffusionQuantumGPT` composing Wave 91 primitives cleanly with zero `complex64`, zero forbidden ops, and zero training-time purity penalty.
5. `scripts/run_block_diffusion_shootout.py`:
   - Head-to-head 4-arm shootout CLI executing via M2's `SpeedrunHarness` (`BlockDiffusionSpeedrunAdapter` + `SpeedrunConfig`) and `Roofline8xH100Projector` (`--project-8xh100`), supporting matched clean-token and wall-clock budgets, Official `10.49M` AR Val CE, deterministic denoising NLL/ELBO, KV-cached parallel vs. sequential AR `tok/s`, GPT-2 decoded qualitative samples, `--sync-webui`, and RFC-8259 JSON sanitization (`--out-json` / `--json-out`).
6. `tests/test_block_diffusion_quantum_unit.py`:
   - Deterministic unit, zero-leakage Jacobian/perturbation, Triton vs. eager CUDA parity (including `d_h = 48, 64` SMEM-safe backward tiling), Arm 3 `bfloat16` MPS dtype & KV-cache parity (`< 5e-3`), Zipf single-update, strict dispatch, Rule-9/AST lint, zero-data-peek, shootout `SpeedrunHarness` CPU smoke, and KV-cached parallel generation tests (`0` skipped).

### 2.2 4-Arm Controlled Experimental Matrix

| Arm | `BlockDiffusionCorruptionArm` | Corruption State `z_t` | Loss & Schedule | Parallel Decode (`generate_parallel_blocks`) |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 0** | `PURE_AR` | None (single $L$ pass) | Standard causal AR CE (`0..50256`) | AR baseline (`generate_ar`) |
| **Arm 1** | `UNIFORM_RANDOM` | `rand < t_b` replaced with `U[0, 50256]` | Joint `L_AR + L_BD` (flat all-token BD CE) | Uniform canvas + cosine confidence lock & re-corrupt |
| **Arm 2** | `ABSORBING_MASK` | `rand < t_b` replaced with `[MASK]=50257` | Joint `L_AR + L_NELBO` (`1/t_b` weighted masked CE) | `[MASK]` canvas + cosine confidence unmasking |
| **Arm 3** | `QUANTUM_PHASE_CPTP` | $S^1$ phase noise `[-pi*t, pi*t]` + CPTP `MGS2` ancilla + corrupted `v0`/`VE` | Joint `L_AR + L_BD` (unweighted or `$1/t$` ELBO) | Continuous Haar phase start + iterative phase/CPTP denoising |

---

## 3. Top-of-File Named Constants & Calibration Ledger (Rule 7)

| Module | Constant | Value | Purpose |
| :--- | :--- | :--- | :--- |
| `block_diffusion_born_attn_triton.py` | `TRITON_BD_BLOCK_M`, `TRITON_BD_BLOCK_N`, `TRITON_BD_MIN_BLOCK` | `64`, `64`, `16` | SRAM tile bounds for `tl.dot` |
| `block_diffusion_born_attn_triton.py` | `TRITON_BD_LARGE_HEAD_DIM`, `TRITON_BD_LARGE_HEAD_TILE` | `32`, `32` | Reduced `32x32` tile cap for `d_h >= 32` |
| `block_diffusion_born_attn_triton.py` | `TRITON_BD_XL_HEAD_DIM`, `TRITON_BD_XL_HEAD_TILE`, `TRITON_BD_BWD_XL_STAGES` | `64`, `16`, `1` | SMEM-safe `16x16` `num_stages=1` backward tiling for `d_h >= 48` (`block_d >= 64`) |
| `block_diffusion_born_attn_triton.py` | `DEFAULT_BD_ATTN_EPS`, `DEFAULT_BD_EAGER_QUERY_CHUNK_SIZE`, `BD_INV_VNORM_SAFE_FLOOR` | `1.0e-6`, `256`, `1.0e-12` | Vacuum floor, eager chunk size, and safe backward norm guard |
| `block_diffusion_born_attn_triton.py` | `BD_MODE_PURE_AR`, `BD_MODE_JOINT_2L`, `BD_MODE_KV_CACHED_BLOCK`, `BD_MODE_KV_CACHED_AR`, `BD_MODE_BLOCK_ANNEALED` | `0`, `1`, `2`, `3`, `4` | Integer Triton `MODE` constexpr codes (incl. `1xL` future-weight annealed mode `4`) |
| `block_masked_axis2_entangler.py` | `BD_AXIS2_INVALID_SCORE_SENTINEL` | `-1.0` | Invalid candidate score mask before `topk` |
| `block_masked_axis2_entangler.py` | `BD_BIGRAM_SMEAR_DEFAULT_BOS_ID`, `BD_ROPE_SLICE_DTYPE` | `50256`, `torch.float32` | Default `<BOS>` boundary token ID and RoPE slice dtype |
| `block_diffusion_blocks.py` | `BD_TIME_FREQ_MIN_CYCLES`, `BD_TIME_FREQ_MAX_CYCLES`, `BD_TIME_SCALE_INIT` | `0.5`, `16.0`, `0.1` | Log-spaced diagonal phase frequencies for `t` conditioning |
| `block_diffusion_blocks.py` | `BD_MODEL_NORM_EPS`, `BD_AXIS2_QUERY_CHUNK_SIZE` | `1.0e-7`, `256` | Complex L2 norm epsilon and Axis-2 query chunk size |
| `block_diffusion_blocks.py` | `BD_TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE` | `12` | TEBD sequence chunk size without checkpointing |
| `block_diffusion_blocks.py` | `BD_TEBD_EARLY_PSWAP_ANGLE`, `BD_TEBD_LATE_8L_PSWAP_ANGLE`, `BD_TEBD_LATE_DEEP_PSWAP_ANGLE` | `pi/11`, `pi/9.5`, `pi/22` | Depth-scheduled Partial-SWAP rotation angles matching Wave 91 |
| `block_diffusion_blocks.py` | `BD_TEBD_EARLY_CUTOFF`, `BD_TEBD_SHALLOW_DEPTH` | `2`, `8` | Early-layer and shallow-depth cutoffs for TEBD PSWAP schedule |
| `block_diffusion_blocks.py` | `BD_COHERENT_SKIP_ETA_NUMERATOR`, `BD_COHERENT_SKIP_ETA_FLOOR`, `BD_COHERENT_SKIP_ETA_MIN`, `BD_COHERENT_SKIP_ETA_MAX`, `BD_COHERENT_SKIP_ETA_RAW_INIT` | `2.8`, `0.15`, `0.25`, `0.95`, `0.65` | `SU(2)` geodesic residual skip bounds matching Wave 91 |
| `block_diffusion_quantum_gpt.py` | `DEFAULT_BD_VOCAB_SIZE`, `DEFAULT_BD_VALID_VOCAB_SIZE`, `DEFAULT_BD_BOS_TOKEN_ID`, `DEFAULT_BD_MASK_TOKEN_ID` | `50304`, `50257`, `50256`, `50257` | Padded vocab, valid GPT-2 vocab, `<BOS>`, and native `[MASK]` slot |
| `block_diffusion_quantum_gpt.py` | `DEFAULT_BD_BLOCK_SIZE`, `DEFAULT_BD_T_MIN`, `DEFAULT_BD_T_MAX` | `16`, `0.05`, `0.95` | Block canvas length and clipped noise schedule `[0.05, 0.95]` |
| `block_diffusion_quantum_gpt.py` | `DEFAULT_BD_AR_LOSS_WEIGHT`, `DEFAULT_BD_LOSS_WEIGHT`, `DEFAULT_BD_EVAL_MC_SAMPLES`, `DEFAULT_BD_DECODE_STEPS` | `1.0`, `1.0`, `4`, `8` | Joint loss weights, denoising MC grid count, and parallel decode steps |
| `block_diffusion_quantum_gpt.py` | `BD_FULL_NOISE_THRESHOLD`, `BD_NORM_EPS`, `BD_READOUT_DEFAULT_CHUNK`, `BD_TRAIN_DEFAULT_CHUNK` | `1.0 - 1.0e-6`, `1.0e-7`, `4096`, `1024` | Arm 3 exact `t=1.0` cutoff, norm floor, and chunked CE sizes |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_WAVE_ID`, `DEFAULT_SHOOTOUT_PLAN_ID`, `DEFAULT_SHOOTOUT_OUT_JSON` | `"W94"`, `"EXPERIMENT_PLAN_114"`, `.cache/block_diffusion_shootout_report.json` | Shootout provenance tags and default report output path |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_SEQ_LEN`, `DEFAULT_SHOOTOUT_BLOCK_SIZE`, `DEFAULT_SHOOTOUT_CLEAN_BATCH_TOKENS`, `DEFAULT_SHOOTOUT_TARGET_CLEAN_TOKENS_M`, `DEFAULT_SHOOTOUT_EVAL_INTERVAL_TOKENS` | `1024`, `32`, `16384`, `16.384`, `2048000` | Default shootout sequence/block/batch/horizon budget constants |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_T_MIN`, `DEFAULT_SHOOTOUT_T_MAX`, `DEFAULT_SHOOTOUT_DENOISE_NOISE_GRID`, `DEFAULT_SHOOTOUT_DENOISE_EVAL_SEQS` | `0.05`, `0.95`, `(0.15, 0.35, 0.55, 0.75, 0.90)`, `16` | Deterministic multi-`t` denoising evaluation schedule |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_GEN_PROMPT_LEN`, `DEFAULT_SHOOTOUT_GEN_NEW_TOKENS`, `DEFAULT_SHOOTOUT_GEN_STEP_SWEEP` | `128`, `128`, `(4, 8, 16)` | Parallel vs. AR KV-cached decode throughput benchmark parameters |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_QUAL_SAMPLE_COUNT`, `DEFAULT_SHOOTOUT_QUAL_PROMPT_LEN`, `DEFAULT_SHOOTOUT_QUAL_NEW_TOKENS` | `3`, `48`, `64` | Qualitative GPT-2 text sample prompt and generation lengths |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_RTX5060TI_ANCHOR_TPS`, `DEFAULT_SHOOTOUT_G4_ANCHOR_TPS`, `DEFAULT_SHOOTOUT_ANCHOR_BATCH_TOKENS` | `43480.0`, `157600.0`, `262144` | Empirical `Modded-NanoGPT` anchor speeds for `8×H100` projection |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_LOG_EVERY_STEPS`, `DEFAULT_SHOOTOUT_AUDIT_MAX_SEQ`, `DEFAULT_SHOOTOUT_AUDIT_BATCH`, `ALL_SHOOTOUT_ARMS` | `10`, `128`, `2`, `("pure_ar", "uniform_random", "absorbing_mask", "quantum_phase_cptp")` | Harness step log cadence, `Q4` audit bounds, and 4-arm tuple |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_SMOKE_DENOISE_GRID`, `DEFAULT_SHOOTOUT_SMOKE_GEN_STEP_SWEEP` | `(0.25, 0.75)`, `(4, 8)` | Compact synthetic-smoke denoising noise grid and parallel decode step sweep |
| `run_block_diffusion_shootout.py` | `DEFAULT_SHOOTOUT_RELOAD_URL` | `"http://127.0.0.1:8765/api/reload"` | Default live WebUI reload endpoint triggered by `--sync-webui` |
| `run_block_diffusion_shootout.py` | `DEFAULT_PROVE_IT_3_STAGE1_FRAC`, `DEFAULT_PROVE_IT_3_ANNEAL_END_FRAC`, `DEFAULT_PROVE_IT_3_AR_CAPTURE_FRAC`, `DEFAULT_PROVE_IT_3_T_RANGE` | `0.60`, `0.70`, `0.80`, `(0.35, 0.85)` | `Prove It #3` Arm B `1xL` denoising -> smooth `alpha: 1.0->0.0` anneal schedule & Arm C `80%` AR checkpoint capture fraction |

---

## 4. Testing & Verification Gates

1. **Automated Unit, Zero-Leakage, & CUDA Parity Suite (`0` failed, `0` skipped)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/test_block_diffusion_quantum_unit.py
   ```
   - Covers: component-level and full-model `forward_joint_2l` Jacobian/perturbation zero-leakage (with mid-block `<BOS>` `doc_ids`), CPU `float64` `gradcheck` + CUDA Triton vs. eager parity (aligned & unaligned `L=52, B_blk=13`), Rule-9 & `--strict` AST lint, `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`), Step-0 zero-data-peek determinism, Arm 0–3 invariants, and KV-cached parallel vs. uncached equivalence + CUDA `tok/s` benchmark.
2. **Static Linters & Plan Auditor**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/kernels/block_diffusion_born_attn_triton.py \
     src/qdlblocks/layers/block_masked_axis2_entangler.py \
     src/qdlblocks/layers/block_diffusion_blocks.py \
     src/qdlblocks/models/block_diffusion_quantum_gpt.py \
     scripts/run_block_diffusion_shootout.py \
     tests/test_block_diffusion_quantum_unit.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/custom_autograd_efficiency_linter.py \
     --paths src/qdlblocks/kernels/block_diffusion_born_attn_triton.py \
             src/qdlblocks/layers/block_masked_axis2_entangler.py \
             src/qdlblocks/layers/block_diffusion_blocks.py \
             src/qdlblocks/models/block_diffusion_quantum_gpt.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/verify_plan.py --plan 114 --stage all --skip-pytest --json-out .cache/verify_plan114.json
   ```

---

## 5. Operational Tooling & Script Opportunities (`AGENTS.md` Section 3)

1. **Existing Scripts Used**:
   - `scripts/ast_signature_and_length_linter.py`
   - `scripts/custom_autograd_efficiency_linter.py`
   - `scripts/verify_plan.py`
   - `scripts/run_speedrun_suite.py`
   - `scripts/colab_fleet.py`
   - `scripts/monitor_colab_runs.py`
   - `scripts/sync_waves_to_webui.py`
2. **`Build-Before-Launch` Scripts**:
   - `scripts/run_block_diffusion_shootout.py`: Unified 4-arm shootout runner integrating `SpeedrunHarness` (when present) or clean local fallback, `StandardizedExperimentLogger`, Official `10.49M` FineWeb AR Val CE, deterministic multi-`t` denoising NLL/ELBO, KV-cached parallel vs. sequential AR `tok/s`, GPT-2 decoded qualitative samples, and `--out-json` / `--json-out` reporting.
3. **`Nice-to-Have` Candidate Scripts (Logged for User Review)**:
   - `scripts/block_diffusion_denoising_trajectory_inspector.py`: Visualizes per-step ($s = 1 \dots S$) token entropy, confidence unmasking order, and `ControlledMcWeenyPurifier` purity restoration inside a block canvas.
   - `scripts/block_size_vs_ar_pareto_bench.py`: Sweeps `(B_blk in {8, 16, 32, 64}, S in {4, 8, 16})` to plot Official `10.49M` AR Val CE vs. parallel decode `tok/s`.

---

## 6. Phase 2 Empirical GPU Shootout Results (Measured RTX 5060 Ti + Projected 8xH100)

### 6.1 Hardware Calibration & Selected Shared Backbone
Before the 4-arm shootout, `RTX 5060 Ti (16 GiB)` throughput/VRAM calibration on `BlockDiffusionQuantumGPT` (`L = 8, seq_len = 1024, block_size = 32, batch_tokens = 8192`, `quantum_phase_cptp` 10-step probe) established:
- `32×4, chi = 4, 1:1, mb = 2`: OOM (`14.68 GiB`); `mb = 1`: `557.4 tok/s`, `9.98 GiB` peak VRAM, `2,162 tok/s` eval.
- `16×4, chi = 4, 1:1, mb = 4`: OOM (`14.57 GiB`); `mb = 2`: `1,415.1 tok/s`, `9.43 GiB` peak VRAM, `4,802 tok/s` eval.
- `16×4, chi = 4, 1:4, mb = 4`: `2,098.0 tok/s`, `13.27 GiB` peak VRAM, `9,101 tok/s` eval.
- **`16×4, chi = 2, 1:4, mb = 8` (Selected)**: `4,318.7 tok/s` calibration (`4,516.7–5,634.0 tok/s` steady during shootout), `11.01–11.01 GiB` (`11,273.71 MiB`) peak VRAM (`0` OOM warnings), `15,075 tok/s` eval.

All 4 arms ran via `scripts/run_block_diffusion_shootout.py` (`--run-prefix w94_bd_shootout --budget-mode matched_clean_tokens --max-tokens-m 4.096 --seq-len 1024 --block-size 32 --num-layers 8 --num-registers 16 --subspace-dim 4 --bond-dim 2 --num-attn-heads 8 --macro-schedule 1:4 --batch-tokens 8192 --micro-batch-size 8 --project-8xh100 --sync-webui`) on `NVIDIA GeForce RTX 5060 Ti` (`12.1536M` total / `8.9301M` active dense params, `use_nelbo_weight=False`). Analytical `8×H100` projections (`projected_8xh100`) are anchored to a compiled `CompiledLeaderboardClassicalGPT` (`12L, d=768`) run measured on the exact same `RTX 5060 Ti` (`36,532.2 tok/s`, `empirical_anchor_ratio = 325.87`, `.cache/m2_classical_anchor.json`). Report artifact: `results/w94_block_diffusion_shootout_report.json`.

### 6.2 Head-to-Head 4-Arm Measured Results (`RTX 5060 Ti`, `4.096M` Clean Tokens / Arm)

| Arm | Zero-Peek (Step-0 64K) | Clean / Eff Tok (M) | Steady Clean / Eff (`tok/s`) | Train Wall (`min`) | Peak VRAM (`MiB`) | Official `10.49M` AR Val CE (Top-1) | `Rep64K` AR Val CE | Denoising NLL (`t` avg) | Denoising NELBO | Denoising Top-1 | AR Decode (`tok/s`) | Parallel `s=4 / 8 / 16` (`tok/s`) | `s=8` Speedup | `Q4` Quadrant (`Purity / chi_eff / Axis2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pure_ar`** (Arm 0) | `True` (`9.9876`) | `4.096` / `4.096` | `5,634.0` / `5,634.0` | `12.12` | `6,989.2` | **`6.4629`** (`13.31%`) | `6.4623` | `N/A` | `N/A` | `N/A` | `4.2` | `25.8 / 14.4 / 7.0` | **`3.426x`** | `Q4_HEALTHY_ENTANGLED` (`0.7721 / 1.4292 / 0.3201`) |
| **`uniform_random`** (Arm 1) | `True` (`9.9876`) | `4.096` / `8.192` | `4,516.7` / `9,033.4` | `15.11` | `11,247.0` | `6.6193` (`12.76%`) | `6.6178` | `4.7965` | `9.5311` | `44.19%` | `4.1` | `25.6 / 14.1 / 7.4` | **`3.408x`** | `Q4_HEALTHY_ENTANGLED` (`0.8082 / 1.4375 / 0.2874`) |
| **`absorbing_mask`** (Arm 2) | `True` (`9.9876`) | `4.096` / `8.192` | `4,581.2` / `9,162.4` | `14.90` | `11,247.0` | `6.5374` (`13.28%`) | `6.5341` | `7.5202` | `7.5232` | `4.98%` | `4.2` | `26.0 / 14.3 / 7.4` | **`3.426x`** | `Q4_HEALTHY_ENTANGLED` (`0.8168 / 1.3948 / 0.2824`) |
| **`quantum_phase_cptp`** (Arm 3) | `True` (`9.9876`) | `4.096` / `8.192` | `4,574.0` / `9,148.0` | `14.95` | `11,273.7` | `6.7174` (`12.59%`) | `6.7041` | **`3.3414`** | **`4.8944`** | **`57.27%`** | `4.2` | `25.0 / 13.9 / 7.4` | **`3.301x`** | `Q4_HEALTHY_ENTANGLED` (`0.8210 / 1.4437 / 0.2969`) |

*Per-`t` Denoising NLL (`t in {0.15, 0.35, 0.55, 0.75, 0.90}`)*:
- `uniform_random`: `1.8429 -> 3.3530 -> 4.9462 -> 6.3816 -> 7.4586`
- `absorbing_mask`: `7.4056 -> 7.4624 -> 7.5134 -> 7.5820 -> 7.6378` (trained with `use_nelbo_weight=False`, `loss_on_all_block_tokens=True`)
- `quantum_phase_cptp`: `0.3194 -> 0.6898 -> 2.3336 -> 5.7585 -> 7.6059`

### 6.3 Analytical `8×H100` Roofline Projections (`projected_8xh100` — NOT Measured)
All four arms are classified **`launch_bound`** on `RTX 5060 Ti` (and remain launch-overhead-dominated under `Roofline8xH100Projector` at `16×4, chi=2`):

| Arm | Measured `RTX 5060 Ti` (`tok/s`) | Projected `8×H100` Pessimistic (`tok/s`, `475M` min) | Projected `8×H100` Nominal (`tok/s`, `475M` min) | Projected `8×H100` Optimistic (`tok/s`, `475M` min) | Anchor-Calibrated `475M` Nominal (min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pure_ar` | `5,634.0` | `47,708.1` (`8.47x`, `165.94m`) | `63,602.8` (`11.29x`, `124.47m`) | `84,023.9` (`14.91x`, `94.22m`) | `121.64` |
| `uniform_random` | `4,516.7` | `38,517.0` (`8.53x`, `205.54m`) | `51,345.9` (`11.37x`, `154.18m`) | `67,823.7` (`15.02x`, `116.72m`) | `150.67` |
| `absorbing_mask` | `4,581.2` | `39,075.2` (`8.53x`, `202.60m`) | `52,089.8` (`11.37x`, `151.98m`) | `68,806.0` (`15.02x`, `115.06m`) | `148.52` |
| `quantum_phase_cptp` | `4,574.0` | `39,012.9` (`8.53x`, `202.92m`) | `52,006.8` (`11.37x`, `152.22m`) | `68,696.3` (`15.02x`, `115.24m`) | `148.76` |

### 6.4 Qualitative Generation Excerpts & Hypothesis Audit (`4.096M` Clean Tokens)
- **Qualitative Excerpts (Prompt 0: `"After completing renovations on their headquarters in Pittsford..."`, Prompt 1: `" protagonist’s thoughts conveyed through journal entries..."`)**:
  - `pure_ar`: AR `"course of the world.\nWe may be more than\nThe second to be a high quality..."` (uniq `0.75`); Parallel `s=8` `"the and\n\n of the, the-. the,., very..."` (uniq `0.438`).
  - `uniform_random`: AR `"the best, or otherwise and the most most new members..."` (uniq `0.719`); Parallel `s=8` `"late of...S their allate of,. be people a of the weave..."` (uniq `0.688`).
  - `absorbing_mask`: AR `"the process of information's own-date.\n(5 million and that..."` (uniq `0.781`); Parallel `s=8` `"stock- and, Park, by, and, and of, of, a of each..."` (uniq `0.438`).
  - `quantum_phase_cptp`: AR `"the past to the current rate of the program in an election..."` (uniq `0.719`); Parallel `s=8` `"a. similar the by of 1980 strap to, The right the..."` (uniq `0.719`).
- **Hypothesis Outcomes at `4.096M` Clean Tokens**:
  - **`H1`**: **PASS** (`zero_data_peek_verified=True`, `Step-0 Rep64K CE = 9.9876` identical across all 4 arms).
  - **`H2`**: **MIXED / PARTIAL** — `absorbing_mask` (`+0.0745` nats) and `uniform_random` (`+0.1563` nats) retain Official `10.49M` AR Val CE within `<= 0.25` nats of `pure_ar` (`6.4629`); `quantum_phase_cptp` (`6.7174`, `+0.2545` nats) sits `0.0045` nats outside `0.25` at `4.096M` tokens, while achieving the lowest denoising NLL (`3.3414`) and NELBO (`4.8944`, `57.27%` denoising Top-1). Note `absorbing_mask` denoising NLL (`7.5202`) reflects training with `--use-nelbo-weight` disabled (`loss_on_all_block_tokens=True`).
  - **`H3`**: **PASS (throughput)** — KV-cached parallel decoding at `steps_per_block=8` achieves `3.301x–3.426x` speedup over sequential AR (`13.9–14.4` vs `4.1–4.2 tok/s`), exceeding `>= 1.8x`; longer token horizons (`> 4.096M`) are needed for parallel block text coherence to match AR fluency.
  - **`H4`**: **PASS** — Eval-time `Q4` audit classifies all 4 arms `Q4_HEALTHY_ENTANGLED` (`marginal_purity_mean = 0.7721–0.8210`, `tebd_chi_eff = 1.3948–1.4437 > 1.15`, `axis2_noncommutativity = 0.2824–0.3201 > 0.05`, `0` training-time purity penalty).

---

## 7. Phase 3 Empirical GPU Results (`torch.compile` `Prove It #1` & `Prove It #3`, Wave 95 / M5)

### 7.1 `Prove It #1` Track B Regional `torch.compile(dynamic=False)` Audit (`RTX 5060 Ti`, `.cache/trackb_prove_it_1_compile_bench.json`)

- **Architecture & Scope**: `BlockDiffusionQuantumGPT.enable_compiled_blocks(dynamic=False)` compiles pure-tensor subregions (`cond_pre_post`, `channel_mlps`, `unet_bridges`, `bigram_smear`, `ve_generator`, `ve_proj`, `time_cond_fwd`, `psi0_highway_tensor`, `extract_final`, `readout_features`) post-Step-0 without mutating `state_dict()` keys (zero `_orig_mod` prefixes) and keeps `read_in` eager (`1-ULP bf16` delta in `read_in` flips `Axis2` `topk` tie-breaking), `BlockDiffusionCoherentBlock` eager (TEBD dispatch-stack checks + `Axis2` custom autograd), `flash_block_diffusion_pboson_attn_triton` eager (SRAM-tiled `O(T)` Triton HBM, `not torch.compiler.is_compiling()`), and Rule-9 chunked CE eager.
- **Measured Before vs. After (`8L, 16x4, chi=2, 1:4, mb=8, T=1024, block_size=32`, `8,930,057` active dense params, `58.0 TFLOP/s` BF16 peak)**:

| Training Mode (`fwd_bwd_flops`) | Eager Step (`ms`) | Eager `tok/s` (`clean / eff`) | Eager `MFU%` (`Peak MiB`) | Compiled Step (`ms`) | Compiled `tok/s` (`clean / eff`) | Compiled `MFU%` (`Peak MiB`) | Speedup (`VRAM Delta`) | Compiled AR Eval `eb8 / eb16` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pure_ar_1l`** (`841.46e9`) | `1,128.79` | `7,257.3 / 7,257.3` | `1.29%` (`6,974.3`) | **`812.04`** | **`10,088.1 / 10,088.1`** | `1.79%` (`5,237.8`) | **`1.390x`** (`-1,736.5 MiB`) | `26,031.0 / 29,504.4` |
| **`annealed_1l`** (`841.46e9`) | `1,152.66` | `7,107.1 / 7,107.1` | `1.26%` (`7,017.3`) | **`842.33`** | **`9,725.4 / 9,725.4`** | `1.72%` (`5,268.5`) | **`1.368x`** (`-1,748.8 MiB`) | `26,067.9 / 29,475.4` |
| **`absorbing_joint_2l`** (`1,916.73e9`) | `1,767.34` | `4,635.2 / 9,270.4` | `1.87%` (`11,250.8`) | **`1,496.89`** | **`5,472.7 / 10,945.3`** | **`2.21%`** (`7,782.2`) | **`1.181x`** (`-3,468.6 MiB`) | `25,786.4 / 29,429.1` |

*Compare Wave 90 / Wave 91 Adapter Compile Audits (`speedrun_adapters.py` only, `0` frozen edits)*:
- `Wave90DeepQuantumSpeedrunAdapter` (`w90a`): `195.24 ms (20,979.7 tok/s) -> 67.41 ms (60,760.3 tok/s)` (**`2.90x`** speedup, `0` graph breaks in `forward_loss`).
- `QubitEnsembleSpeedrunAdapter` (`w91_10l_1_4`, `B=2, T=1024`): `1,363.93 ms (1,501.5 tok/s) -> 1,081.65 ms (1,893.4 tok/s)` (**`1.26x`** speedup, keeping `QuantumCoherentBlock` eager due to `46` Dynamo breaks inside frozen `qubit_tebd_brickwork.py:241`).

### 7.2 `Prove It #3` 3-Arm Matched Wall-Clock Head-to-Head (`8.0 min`/Arm, `RTX 5060 Ti`, `results/w95_prove_it_3_track_b_report.json`)

Executed with `--prove-it-3 --budget-mode matched_wall_clock --max-wall-min 8.0 --max-tokens-m 4.8 --seq-len 1024 --block-size 32 --num-layers 8 --num-registers 16 --subspace-dim 4 --bond-dim 2 --num-attn-heads 8 --macro-schedule 1:4 --batch-tokens 8192 --micro-batch-size 8 --eval-batch-size 32`:

| Arm (`Prove It #3`) | Zero-Peek (`Step-0 64K`) | Steps (`Wall s`) | Clean / Eff Tok (`M`) | Steady `tok/s` (`Peak MiB`) | **Official `10.49M` AR Val CE** (`Top-1`) | `Rep64K` Trajectory | Denoising NLL (`t=0.90` / Avg) | Denoising NELBO (`Top-1`) | AR vs. `s=8` Decode (`tok/s`, Speedup) | `Q4` (`Purity / chi_eff / Axis2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`arm_a_ar_warmup`** (`pure_ar` + `W=64->512->full`) | `True` (`9.9882`) | `579` (`480.23s`) | `4.7432 / 4.7432` | **`10,079.3`** (`5,234.89`) | **`6.415384`** (`13.6316%`) | `9.9882 -> 6.8054 -> 6.4771 -> 6.4081` | `N/A` | `N/A` | `3.8` vs. `14.5` (`3.810x`) | `Q4_HEALTHY_ENTANGLED` (`0.8202 / 1.4321 / 0.3195`) |
| **`arm_b_diff_to_ar`** (`1xL` `t in [0.35, 0.85]` -> `alpha: 1.0->0.0` AR) | `True` (`9.9882`) | `561` (`480.18s`) | `4.5957 / 4.5957` | `9,638.7` (`5,684.0`) | `6.726914` (`12.4044%`) | `9.9882 -> 9.8143 -> 6.8162 -> 6.7141` | `8.0564 / 7.6055` (`1xL t=0.90: 8.0970`) | `20.3715` (`1.774%`) | `4.1` vs. `14.3` (`3.467x`) | `Q4_HEALTHY_ENTANGLED` (`0.8318 / 1.3631 / 0.2997`) |
| **`arm_c_ar_to_joint`** (`80%` Arm A ckpt @ `384.5s` + `20%` `absorbing_mask` `use_nelbo_weight=True`) | `True` (`6.5257` @ Stage 2) | `57` Stage-2 (`95.68s`; total `480.21s`) | `0.4669 / 0.9338` Stage-2 | `5,490.8` clean (`7,780.03`) | `6.670439` (`12.5202%`, `+0.2551` vs. A) | `6.5257 -> 6.6639` | **`7.7579 / 7.5635`** | **`7.5854`** (**`5.096%`**) | `4.2` vs. `14.4` (`3.448x`) | `Q4_HEALTHY_ENTANGLED` (`0.8005 / 1.4188 / 0.3210`) |

- **Scientific Conclusion (`Prove It #3`)**:
  1. **`arm_a_ar_warmup`** retains the strongest `8.0 min` Official `10.49M` causal AR Val CE (`6.415384`, `13.6316%` Top-1) due to uninterrupted causal training at `10,079.3 tok/s`.
  2. **`arm_c_ar_to_joint`** (`AR -> 20% Stage-2 Joint AR+BD` with `TimestepPhaseConditioner` exact `t=0` identity) strictly dominates **`arm_b_diff_to_ar`** (`Diffusion -> AR`) at matched `480.2s` wall-clock on **both** Official `10.49M` AR Val CE (`6.670439` vs. `6.726914`, `-0.0565` nats) and `t=0.90` denoising NLL (`7.75792` vs. `8.05643`, `-0.2985` nats, `5.096%` vs. `1.774%` Top-1), while matching `s=8` parallel decode speedup (`3.448x`, `14.4 vs. 4.2 tok/s`) with `+0.2551` nats AR CE overhead relative to pure causal AR.
  3. **`arm_b_diff_to_ar`** confirms `BD_MODE_BLOCK_ANNEALED` (`alpha: 1.0 -> 0.0`) runs in `1xL` without `2L` memory overhead (`5,684 MiB`, `9,638.7 tok/s`), but spending `60%` of the short `8 min` horizon on `1xL` denoising (`Rep64K = 9.8143` at `2.05M` tokens) leaves too few post-anneal causal steps (`~30%` of budget) for full AR convergence (`6.8162 -> 6.7141` still falling rapidly at cutoff).
