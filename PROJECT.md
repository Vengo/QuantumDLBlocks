# Project: QuantumDLBlocks Standardized Speedrun, Agent Instructions, Looped QLM (Track A), & DiffusionGemma QLM (Track B)

## Architecture
The campaign builds cleanly on `QuantumDLBlocks`'s verified Wave 91 `QubitEnsembleEntangledGPT` and Wave 45 `CompiledLeaderboardClassicalGPT` primitives while keeping all frozen legacy wave models untouched (Rule 6):

1. **Agent Instruction & Fresh-Agent Compliance Layer (R1)**:
   - Task-indexed `.agents/skills/qdlblocks-component-usage/SKILL.md` + synchronized `AGENTS.md` and `docs/BUILDING_BLOCKS.md` (correcting stale `V7-L` purity-loss symbols, `flash_born.py` filenames, and `mgs2_truncated_schmidt_split` / `_tikhonov_inv_hermitian` names).
   - Programmatic 6-Gate Compliance Verifier (`G1`–`G6`) validating fresh, uncoached subagent trials.

2. **Standardized Speedrun & `8×H100` Roofline Projection Layer (R2)**:
   - `SpeedrunHarness` (`src/qdlblocks/benchmarks/speedrun_harness.py`) enforcing strict zero-data-peek Step-0 legality, periodic `Rep64K` screening, and threshold-triggered **Official `10,485,760`-token Shard-0 Val CE** certification (`< 4.5, < 4.0, < 3.5, < 3.28`).
   - Empirical `Modded-NanoGPT` (`CompiledLeaderboardClassicalGPT`) reference anchor on the same measured GPU (`1×G4` or calibrated `RTX 5060 Ti` fallback).
   - `Roofline8xH100Projector` (`src/qdlblocks/benchmarks/roofline_h100_projector.py` + `scripts/project_8xh100_speedrun.py`) modeling compute vs. HBM roofline + NVLink 4.0 all-reduce overlap sensitivity (`blocking`, `bucketed`, `layer-pipelined`), strictly separating `"measured"` from `"projected_8xh100"`.

3. **Track A — Looped Quantum Transformers (`EXPERIMENT_PLAN_113.md`, R3)**:
   - `LoopedQubitEnsembleGPT` (`src/qdlblocks/models/looped_qubit_ensemble_gpt.py`) using a **Prelude–Recurrent Core–Coda** topology built from `Int8EquatorialPhaseTable`, `QubitEnsembleReadIn`, `TEBDBrickworkLayer` (`mgs2_truncated_schmidt_split` with `TEBD_TIKHONOV_REG_LAMBDA = 0.25`), `Axis2HouseholderEntangler`, `QuantumConditioningBlock` (`flash_causal_pboson_doc_sw_attn_triton`), `RationalGatedChannelMLP`, `QubitEnsembleReadout`, and `StiefelMuon`.
   - Implements `SU(2)` geodesic / isometric input injection, per-iteration diagonal phase conditioning, DeepLoop $N^{-1/2}$ residual scaling, sandwich `bfloat16` normalization, fixed-depth (`K=2,3,4`) vs. Ouro/MoR `exp`-free adaptive halting + token compaction, and eval-only `Q4` + inter-token over-smoothing diagnostics across iterations `t = 1..K`.

4. **Track B — DiffusionGemma-Style Joint AR + Block-Diffusion Quantum LM (`EXPERIMENT_PLAN_114.md`, R4)**:
   - `flash_block_diffusion_pboson_attn_triton` (`src/qdlblocks/kernels/block_diffusion_born_attn_triton.py`) + `BlockMaskedAxis2Entangler` (`src/qdlblocks/layers/block_masked_axis2_entangler.py`) extending split-`(re, im)` `bfloat16` Born attention and Householder context coupling for vectorized `2L` `[x_0 || z_t]` training with masks `(M_AR / M_BC, M_BD, M_OBC)` and zero future-block or clean-target leakage.
   - `BlockDiffusionQuantumGPT` (`src/qdlblocks/models/block_diffusion_quantum_gpt.py`) running four controlled arms on the exact same shared quantum backbone: Arm 0 (`Pure-AR`), Arm 1 (`Uniform-Random Block Diffusion`), Arm 2 (`Absorbing [MASK] Block Diffusion` at ID `50257`), and Arm 3 (`Quantum S^1 Circular-Phase / CPTP Depolarization + ControlledMcWeenyPurifier`), evaluated on Official `10.49M` AR Val CE, denoising NLL/ELBO, generation samples, and parallel vs. sequential `tok/s`.

5. **E2E Testing & Integration Track (Dual Track)**:
   - Independent opaque-box E2E test suite (`TEST_INFRA.md` + Tiers 1–4 + `TEST_READY.md`) and final integration milestone (`M5`) handling WebUI sync, Colab cleanup, `docs/BUILDING_BLOCKS.md` updates, and comprehensive wrap-up documentation.

## Feature Inventory
Every feature from the Phase 0 Survey and `ORIGINAL_REQUEST.md` (`2026-11-23T19:03:39Z`) is assigned a Milestone below:

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Agent Component-Usage Instructions | Task-indexed composition guide (`.agents/skills/qdlblocks-component-usage/SKILL.md`) + `AGENTS.md` / `docs/BUILDING_BLOCKS.md` synchronization fixing stale `V7-L` / naming mismatches and anti-pattern rules | M1 | R1 / Survey 1 |
| F2 | Fresh-Agent Compliance Rubric & Verifier | Automated 6-Gate (`G1`–`G6`) verifier checking imports, anti-patterns, frozen-file immutability, `--strict` AST lint, Rule-9 autograd, `0` `complex64`, `StandardizedExperimentLogger`, and metric outcomes | M1 | R1 / Survey 1 |
| F3 | Independent Fresh-Agent Trials (`>= 2`) | Execute `>= 2` clean subagent verification trials given ONLY instruction docs + task brief and record rubric pass/fail evidence | M1 | R1 / Survey 1 |
| F4 | Standardized Speedrun Harness | Reproducible `SpeedrunHarness` (`< 4.5, 4.0, 3.5, 3.28` Official `10.49M` Shard-0 Val CE) with zero-data-peek Step-0 enforcement, `Rep64K` screening, and `StandardizedExperimentLogger` | M2 | R2 / Survey 2 |
| F5 | Empirical `Modded-NanoGPT` Anchor | Measure `CompiledLeaderboardClassicalGPT` on exact reference GPU (`1×G4` and/or `RTX 5060 Ti`) to anchor hardware scaling and `8×H100` calibration | M2 | R2 / Survey 2 |
| F6 | `1×GPU → 8×H100` Roofline & Overlap Projector | Unit-tested `Roofline8xH100Projector` combining measured FLOPs/HBM/step time, `Modded-NanoGPT` anchor, and NVLink4 all-reduce overlap sensitivity, strictly separating measured vs. projected | M2 | R2 / Survey 2 |
| F7 | Existing Repository Model Speedrun Baselines | Measured wall-clock speedrun baselines for `QubitEnsembleEntangledGPT` and canonical `QuantumDLBlocks` models through `< 4.5`, `< 4.0` (and `< 3.5`/`< 3.28` where budget permits or `unreached_within_budget`) | M2 | R2 / Survey 2 |
| F8 | Looped QLM Literature Review & `EXPERIMENT_PLAN_113.md` | Literature synthesis (`docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md`: Huginn, Ouro, DeepLoop, MoR, Saunshi et al., CDB, spectral margins) mapped to `QuantumDLBlocks` + `EXPERIMENT_PLAN_113.md` | M3 | R3 / Survey 2 |
| F9 | Looped Quantum Transformer Implementation | Flag-free `LoopedQubitEnsembleGPT` (Fixed-Depth & Ouro/MoR `exp`-free Adaptive-Depth, `SU(2)` injection, DeepLoop $N^{-1/2}$ scaling, `TEBD_TIKHONOV_REG_LAMBDA`, `0` `complex64`, `--strict` AST, Rule-9, `100%` `pytest`) | M3 | R3 / Survey 2 |
| F10 | Track A Speedrun Benchmarks & Loop Diagnostics | Controlled comparison of Unlooped vs. Fixed-Depth vs. Adaptive-Depth targeting time-to-CE `< 4.5, 4.0, 3.5`, plus `IsoErr`, gradients, `tok/s`, and eval-time `Q4` + over-smoothing across iterations | M3 | R3 / Survey 2 |
| F11 | Block-Causal + Intra-Block Born Attention & Masked Entanglers | Native `bfloat16` split-`(re, im)` `flash_block_diffusion_pboson_attn_triton` + `BlockMaskedAxis2Entangler` + isolated `CausalBigramKetSmear` + `pos % L` `ComplexRoPE` with verified zero future-block / clean-target leakage | M4 | R4 / Survey 3 |
| F12 | `BlockDiffusionQuantumGPT` & 4-Arm Implementation + `EXPERIMENT_PLAN_114.md` | Shared quantum backbone supporting Arm 0 (Pure-AR), Arm 1 (Uniform-Random), Arm 2 (Absorbing `[MASK]` at `50257`), Arm 3 (Quantum $S^1$ Phase / CPTP Depolarization + McWeeny purification) + `EXPERIMENT_PLAN_114.md` | M4 | R4 / Survey 3 |
| F13 | Track B 4-Arm Head-to-Head Benchmark & Parallel Decoding | Controlled comparison on Official `10.49M` FineWeb AR Val CE, block-diffusion denoising NLL/ELBO, qualitative generation samples, and parallel vs. sequential `tok/s` | M4 | R4 / Survey 3 |
| F14 | Final Integration, Verification, WebUI Sync, Colab Cleanup, & Wrap-Up | Full `pytest`, `--strict` AST, Rule-9 autograd, `verify_plan.py`, `docs/BUILDING_BLOCKS.md` + `README.md` contribute-back, `sync_waves_to_webui.py --trigger-reload`, `0` Colab sessions, and final wrap-up report | M5 | R5 / All |

*Cross-check*: All 14 features (`F1`–`F14`) are assigned to milestones (`M1`–`M5`). Zero features unassigned.

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| E2E | E2E Testing Track (`sub_orch_v9_e2e`) | Requirement-driven opaque-box E2E test suite (`TEST_INFRA.md`, Tiers 1–4 across `F1`–`F14`, `TEST_READY.md`) | Interface Contracts defined below | DONE (Iter 2 Gate PASS `5/5`: `186` cases `0` skipped, `:8765` socket guard verified, `TEST_READY.md` published; `9` escalated M4-G4/repo/pending-M5 items tracked for M5) |
| M1 | Agent Instructions & Fresh-Agent Compliance (`sub_orch_v9_m1`) | F1, F2, F3: Component-usage instructions, 6-Gate verifier, `>= 2` independent fresh-agent trials | none (non-GPU first; check `nvidia-smi` for any quick GPU check) | DONE (Iter 2 Gate PASS 5/5: Trials A & B `ALL 6 GATES PASSED`, `19` pytest pass) |
| M2 | Standardized Speedrun Harness, `8×H100` Projector, & Baselines (`sub_orch_v9_m2`) | F4, F5, F6, F7: Speedrun harness, Roofline/overlap projector, unit tests, `Modded-NanoGPT` anchor + existing model baselines | none for code/unit tests; exclusive local GPU / Colab `G4` slot for baseline runs | DONE (Phase 1 PASS `5/5`, Phase 2 Iter 2 PASS `5/5`: `4` matched `1×A100` baselines + Wave 91 `1×G4` ref, `docs/SPEEDRUN_BASELINE_LEADERBOARD.md` `132/132` cells verified, `:8765` live, `0` Colab sessions) |
| M3 | Track A: Looped Quantum Transformers (`sub_orch_v9_m3`) | F8, F9, F10: Literature review, `EXPERIMENT_PLAN_113.md`, `LoopedQubitEnsembleGPT`, unit/invariant tests, compiled CUDA `tok/s`/`MFU` + controlled speedrun ablations (incl. `Prove It #2` `K=1->2->4` + `W=64->512->full` warmup curriculum) | Code+unit tests: none; GPU speedrun benchmarks wait on M2's `SpeedrunHarness` & GPU slot clearance | DONE (Phase 1 Iter 3 **PASS 5/5**: `21/21` CUDA / `32/32` CPU, `2.07x–2.15x` post-Step-0 `torch.compile`; Phase 2 Iter 2 **PASS 5/5**: `38/38` CPU+CUDA pytest `0` skipped, Stage 1 `6` arms + Stage 2 `5` compiled arms `10.49M` Official Val CE on `RTX 5060 Ti`: `arm3=6.6944`, `arm3b=6.6976`, `arm7=6.7297` [`Prove It #2`, beat `arm3`/`arm3b` at `0.524M`], `arm6=6.7341`, `arm0=6.9475`, `17` `w92_m3_*` DB rows, `0` GPU/Colab procs) |
| M4 | Track B: DiffusionGemma Joint AR + Block-Diffusion QLM (`sub_orch_v9_m4`) | F11, F12, F13: `EXPERIMENT_PLAN_114.md`, block-masked Born Triton attention + Axis2 + `BlockDiffusionQuantumGPT` (4 arms), zero-leakage tests, 4-arm benchmark | Code+unit tests: none; GPU benchmarks wait on M2's `SpeedrunHarness` & GPU slot clearance | DONE (Phase 1 Iter 2 PASS `5/5`; Phase 2 PASS `5/5`: `w94_bd_shootout` 4 arms @ `4.096M` on `RTX 5060 Ti`: `pure_ar=6.4629`, `absorbing=6.5374`, `uniform=6.6193`/`4.7965 NLL`, `quantum_phase_cptp=6.7174`/`3.3414 NLL`, `3.30–3.43x` `s=8`, `Q4_HEALTHY_ENTANGLED`, `0` GPU procs; Gate-G4 polish & `torch.compile` wired in M5) |
| M5 | Final Integration, E2E Gate (Tiers 1–5), & Campaign Wrap-Up (`sub_orch_v9_m5`) | F14: Track B `torch.compile` (`Prove It #1/#3` Arm A/B/C head-to-head + Wave90/91 adapter checks), fix 9 escalated E2E findings + doc nits, pass 100% E2E Tiers 1–4 + Tier 5 adversarial hardening, sync WebUI, verify `0` Colab sessions, update `SKILL.md` / `docs/BUILDING_BLOCKS.md`, write final wrap-up report | M1, M2, M3, M4, and E2E (`TEST_READY.md`) | DONE (5/5 Gate PASS/CLEAN + Tier 5 `NO_GAPS`: `186/186` E2E `0` skipped `0` cache leaks, `28/28` CUDA+CPU Track B+Looped, `9/9` Tier 5 hardening, Wave 90 `2.90x` & Wave 91 `1.26x` compile audits `0` frozen edits, Track B `Prove It #1` `1.18x–1.39x` & `Prove It #3` `6.4154`/`6.6704`/`6.7269`, `:8765` live `HTTP 200` `877` runs `ok`, `0` GPU/Colab procs, `docs/SESSION_WRAPUP_SPEEDRUN_LOOPED_AND_DIFFUSION_QLM.md`) |

## Interface Contracts

### Shared GPU & Colab Coordination Contract (R5)
- **Local `RTX 5060 Ti` Mutex**: Before ANY local CUDA test or training run, the executing Worker MUST run `nvidia-smi` and check for active GPU compute processes. Heavy local GPU training runs (>2 min) are strictly serialized and scheduled by the Project Orchestrator (`M2` baselines -> `M3` Track A -> `M4` Track B, or split cleanly between Colab `G4` and local `RTX 5060 Ti`). Never kill Wave 91 or external processes.
- **Colab Fleet Guardrails**: All Colab interactions go through `scripts/colab_fleet.py` (`--manifest configs/...`) and `http://127.0.0.1:8765/api/report` (max `<= 2` concurrent Colab sessions; `0` active sessions at milestone exit). If Colab returns `503` / unavailable, fall back cleanly to calibrated local `RTX 5060 Ti`.

### `M1` Agent Instructions & Fresh-Agent Compliance Interface
- Primary instruction doc: `.agents/skills/qdlblocks-component-usage/SKILL.md` (linked from `AGENTS.md` and `docs/BUILDING_BLOCKS.md`).
- Automated compliance verifier CLI: `scripts/verify_agent_compliance.py --files <py_files...> [--results-json <path>] [--required-imports <sym...>] [--json-out <path>]` returning exit code `0` iff Gates `G1`–`G6` pass.

### `M2` Speedrun Harness & `8×H100` Projector Interface
- `src/qdlblocks/benchmarks/speedrun_harness.py`:
  - `SpeedrunThresholdRecord` / `SpeedrunReport` dataclasses (explicit `"measured": {...}` vs `"projected_8xh100": {...}`).
  - `SpeedrunModelAdapter` protocol / wrapper supporting: `name`, `total_params`, `active_dense_params`, `zero_data_peek_legal: bool`, `build_fresh_model(device) -> nn.Module`, `step_batch(batch) -> loss_tensor`, `eval_rep64k(val_tokens) -> float`, `eval_official_10m() -> dict`.
  - `run_speedrun_benchmark(adapter, config: SpeedrunConfig) -> SpeedrunReport`: enforces Step-0 zero-data-peek audit, streams `FineWeb` via `BOSAlignedMultiShardStreamer` strictly after Step 0, runs `Rep64K` screening, triggers Official `10,485,760`-token Shard-0 certification on threshold crossings (`4.5, 4.0, 3.5, 3.28`), logs via `StandardizedExperimentLogger`, and writes JSON results to `.cache/live_logs/{run_key}_results.json`.
- `src/qdlblocks/benchmarks/roofline_h100_projector.py` + `scripts/project_8xh100_speedrun.py`:
  - `HardwareAnchorSpec(gpu_name, classical_anchor_tok_per_s, classical_anchor_step_ms, classical_8xh100_speedrun_min=0.665)`
  - `ModelProfileTelemetry(name, seq_len, batch_tokens, step_time_ms, steady_tok_per_s, fwd_bwd_flops, hbm_bytes_est, muon_param_bytes, adam_param_bytes, embed_param_bytes, num_layers, is_compute_bound)`
  - `project_single_gpu_to_8xh100(profile, anchor, overlap_sweep=("blocking", "bucketed", "layer_pipelined")) -> dict` returning `"measured"` vs `"projected_8xh100"` (`pessimistic`, `nominal`, `optimistic` `tok/s` and `wall_min` per target).
- CLI runner: `scripts/run_speedrun_suite.py --suite <baselines|looped|diffusion|all> --max-tokens-m <float> --json-out <path>`.

### `M3` Track A Looped Quantum Transformer Interface
- `docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md` + `EXPERIMENT_PLAN_113.md`.
- `src/qdlblocks/models/looped_qubit_ensemble_gpt.py`:
  - `LoopedQubitEnsembleConfig` (`@dataclass(frozen=True)`, <= 8 args per method per Rule 2): `prelude_layers`, `core_layers`, `coda_layers`, `num_loops`, `loop_mode` (`"fixed"` | `"adaptive_ouro"` | `"adaptive_mor"`), `injection_mode` (`"su2_geodesic"` | `"isometric_concat"`), `kv_mode` (`"per_step"` | `"shared_prefix"`), `deep_loop_residual_scale` (`True` -> $N^{-1/2}$), `truncated_bptt_steps`.
  - `LoopedQubitEnsembleGPT(nn.Module)` exposing `forward(idx, doc_ids=None, targets=None, return_loop_states=False)` and `compute_loop_diagnostics(idx, doc_ids=None)` (eval-only `Q4` metrics + per-loop pairwise fidelity over-smoothing + iteration fixed-point residual).
  - Compatible with `SpeedrunHarness` and `StandardizedExperimentLogger`.

### `M4` Track B Block-Diffusion Quantum LM Interface
- `EXPERIMENT_PLAN_114.md`.
- `src/qdlblocks/kernels/block_diffusion_born_attn_triton.py`:
  - `flash_block_diffusion_pboson_attn_triton(q_pair, k_pair, v_pair, doc_ids, mask_cfg: BlockDiffMaskConfig, vac_floor=None)` supporting $2L$ `[x_0 || z_t]` layout (`M_AR` or `M_BC` on `x_0`, `M_OBC` on `z_t -> x_0^{<b}`, `M_BD` on `z_t^b <-> z_t^b`, exact zero future/clean-target leakage) in native `bfloat16` split `(re, im)` with `0` `complex64` and `0` `exp`/`softmax`/`relu`.
- `src/qdlblocks/layers/block_masked_axis2_entangler.py`:
  - `BlockMaskedAxis2Entangler` + block-isolated `CausalBigramKetSmear` helper honoring identical `(doc_id, is_noisy, blk_id)` mask invariants.
- `src/qdlblocks/models/block_diffusion_quantum_gpt.py`:
  - `BlockDiffusionCorruptionArm` enum (`PURE_AR`, `UNIFORM_RANDOM`, `ABSORBING_MASK`, `QUANTUM_PHASE_CPTP`).
  - `BlockDiffusionQuantumConfig` (`block_size`, `corruption_arm`, `mask_token_id=50257`, `valid_vocab_size=50257`, `vocab_size=50304`, `t_min=0.05`, `t_max=0.95`, `ar_loss_weight`, `bd_loss_weight`, `use_nelbo_weight`).
  - `BlockDiffusionQuantumGPT(nn.Module)` supporting `forward_joint_2l(x_0, doc_ids=None)`, `forward_ar(x_0, doc_ids=None)` (Official `10.49M` causal AR evaluation), `eval_denoising_nll(x_0, doc_ids=None)`, and `generate_parallel_blocks(...)` vs. `generate_ar(...)` throughput benchmarking.

## Code Layout
- **Frozen Legacy Files (DO NOT MODIFY)**:
  - `src/qdlblocks/models/{born_gpt.py, classical_modded_gpt.py, wavelet_cholesky_2pow16_gpt.py, gemini_packed_complex_rope_gpt.py, tied_holo_born_complex_gpt.py, kronecker_multimeaning_16x4_gpt.py, calibrated_kronecker_born_gpt.py, qubit_ensemble_entangled_gpt.py}` (leave Wave 91 `qubit_ensemble_*` frozen; import primitives cleanly into new flag-free modules)
  - `src/qdlblocks/layers/{direct_chunked_ce.py, dynamic_povm_purity.py}`
  - `src/qdlblocks/benchmarks/wave{78..82}_*.py`
  - `examples/11_*.py`, `examples/35_*.py`..`42_*.py`
- **New / Updated Modules & Docs**:
  - R1: `.agents/skills/qdlblocks-component-usage/SKILL.md`, `AGENTS.md`, `docs/BUILDING_BLOCKS.md`, `scripts/verify_agent_compliance.py`, `tests/test_fresh_agent_compliance.py`
  - R2: `src/qdlblocks/benchmarks/{speedrun_harness.py, roofline_h100_projector.py}`, `scripts/{run_speedrun_suite.py, project_8xh100_speedrun.py}`, `tests/test_speedrun_harness_and_projector.py`
  - R3 (Track A): `EXPERIMENT_PLAN_113.md`, `docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md`, `src/qdlblocks/models/looped_qubit_ensemble_gpt.py`, `scripts/run_looped_quantum_speedrun.py`, `tests/test_looped_qubit_ensemble_unit.py`
  - R4 (Track B): `EXPERIMENT_PLAN_114.md`, `src/qdlblocks/kernels/block_diffusion_born_attn_triton.py`, `src/qdlblocks/layers/block_masked_axis2_entangler.py`, `src/qdlblocks/models/block_diffusion_quantum_gpt.py`, `scripts/run_block_diffusion_shootout.py`, `tests/test_block_diffusion_quantum_unit.py`
  - E2E: `TEST_INFRA.md`, `TEST_READY.md`, `tests/e2e/test_campaign_e2e_tiers.py`
  - Wrap-Up: `docs/SESSION_WRAPUP_SPEEDRUN_LOOPED_AND_DIFFUSION_QLM.md`, `README.md`
