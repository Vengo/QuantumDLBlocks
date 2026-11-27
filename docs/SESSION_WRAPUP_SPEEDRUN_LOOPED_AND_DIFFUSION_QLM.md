# Session Wrap-Up Report: Standardized Speedrun Harness, Fresh-Agent Compliance, Looped QLM (`Track A`), & DiffusionGemma Joint AR + Block-Diffusion QLM (`Track B`)

**Campaign**: Milestones `M1`–`M5` (`F1`–`F14`, Waves `W92`–`W95`)  
**Repository**: `/home/festivity/agy/QuantumDLBlocks`  
**Canonical Plans**: [`EXPERIMENT_PLAN_113.md`](../EXPERIMENT_PLAN_113.md) (`Track A` / `W92`), [`EXPERIMENT_PLAN_114.md`](../EXPERIMENT_PLAN_114.md) (`Track B` / `W94`–`W95`)  
**Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50{,}257$), `seq_len = 1024`, strict zero-data-peek Step-0 legality (`0` training-shard reads prior to Step 0), stratified `Rep64K` mid-run screening, and canonical **Official `10,485,760`-token (`10 * 2^20`) Shard-0 Validation Cross-Entropy** (`fineweb_val_000000.bin`).  
**Measurement vs. Projection Rule**: All measured `1×A100-SXM4-80GB` (`M2`) and local `1×NVIDIA GeForce RTX 5060 Ti 16 GB` (`M2` anchor, `M3` Track A, `M4`/`M5` Track B) results are strictly separated from analytical `8×H100 SXM5` projections (`Roofline8xH100Projector`, tagged `projected_8xh100` — never presented as measured).

---

## 1. Executive Summary (`M1`–`M5` / `F1`–`F14`)

1. **Agent Component Instructions & 6-Gate Compliance (`M1` / `F1`–`F3`)**:
   - Authored task-indexed skills (`.agents/skills/qdlblocks-component-usage/SKILL.md`, `.agents/skills/qdlblocks-tooling-and-invariants/SKILL.md`), synced [`docs/BUILDING_BLOCKS.md`](BUILDING_BLOCKS.md) and [`README.md`](../README.md) (while preserving Wave 91's `2026-11-24T02:02-02:03Z` sections), and hardened `scripts/verify_agent_compliance.py` (`G1`–`G6`, including `StrictQuantumDispatchMode`, zero-data-peek spy, Rule 9, and `--strict` AST `<= 1,000` SLOC).
   - Two context-isolated un-coached subagent trials (**Trial A**: 2-layer `QubitEnsembleEntangledGPT` + `audit_model_entanglement_and_impurity` + `int8` reload; **Trial B**: novel 2-iteration recurrent quantum block + `pytest`) both passed **`6/6` Gates (`G1`–`G6`)** on their first attempt ([`docs/AGENT_COMPLIANCE_VERIFICATION_REPORT.md`](AGENT_COMPLIANCE_VERIFICATION_REPORT.md)).
2. **Standardized Speedrun Harness, Empirical Leaderboard, & Wave 90/91 Compile Audit (`M2` / `F4`–`F7` + `M5`)**:
   - Implemented `SpeedrunHarness` (`src/qdlblocks/benchmarks/speedrun_harness.py`), `Roofline8xH100Projector` (`src/qdlblocks/benchmarks/roofline_h100_projector.py`), `speedrun_adapters.py`, `scripts/run_speedrun_suite.py`, and `scripts/project_8xh100_speedrun.py`.
   - Measured **`1×NVIDIA A100-SXM4-80GB`** baseline leaderboard ([`docs/SPEEDRUN_BASELINE_LEADERBOARD.md`](SPEEDRUN_BASELINE_LEADERBOARD.md)) plus a local **`RTX 5060 Ti`** compiled `CompiledLeaderboardClassicalGPT` (`12L d=768`, `121.21M` active / `275.74M` total) anchor at **`36,532.2 tok/s`** (`.cache/m2_classical_anchor.json`).
   - **M5 Wave 90 / Wave 91 Adapter Compile Audit (`speedrun_adapters.py` only, `0` frozen edits)**: Adding `activate_post_step0_compile()` (`torch.compile(dynamic=False)` strictly post-Step-0 with zero `state_dict()` mutation) delivers **`2.90×` speedup** on `Wave90DeepQuantumSpeedrunAdapter` (`195.24 ms / 20,979.7 tok/s -> 67.41 ms / 60,760.3 tok/s`) and **`1.26×` speedup** on `QubitEnsembleSpeedrunAdapter` (`1,363.93 ms / 1,501.5 tok/s -> 1,081.65 ms / 1,893.4 tok/s`, leaving `QuantumCoherentBlock` eager due to `46` Dynamo graph breaks inside frozen `qubit_tebd_brickwork.py:241`).
3. **Track A: Literature-Informed Looped Quantum Transformers (`M3` / `F8`–`F10`, `Prove It #1` & `Prove It #2`)**:
   - Synthesized Huginn / Ouro / MoR / DeepLoop / Loop-$\mu$P into [`docs/LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md`](LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md) and built flag-free `LoopedQubitEnsembleGPT` (`src/qdlblocks/models/looped_qubit_ensemble_gpt.py`, `src/qdlblocks/layers/looped_quantum_blocks.py`) with $1/\sqrt{K}$ DeepLoop scaling, $1/\sqrt{K}$ core LR, $SU(2)$ & isometric concat injectors, Ouro/MoR rational halting, active-token compaction, and post-Step-0 regional `torch.compile`.
   - Regional `torch.compile` accelerated Track A by **`2.07×–2.11×`** (`arm3_fixed_k3`: `534.7 -> 1,121.8 tok/s`; `arm5_adaptive_ouro_k4`: `402.5 -> 849.3 tok/s`).
   - On `12.0 min` matched wall-clock `RTX 5060 Ti` runs with Official `10.49M` eval, **every looped arm beat the `11L` unlooped control `arm0_unlooped_11l` (`6.9475`) by `-0.213` to `-0.253` nats** (`arm3_fixed_k3 = 6.6944`, `arm3b_fixed_k3_1_1 = 6.6976`, `arm7_curriculum = 6.7297`, `arm6_adaptive_mor_k4 = 6.7341`) with `23–29%` fewer total parameters (`53.7M–58.4M` vs. `76.0M`) and `+15%–57%` higher throughput. On `Prove It #2`, the curriculum (`K=1->2->4, W=64->512->full`) won at `0.524M` tokens (`6.8774` in `7.30 min` vs. `arm3` `6.9484` in `8.05 min`), before cold `K=4` transition overhead left it `+0.035` nats behind `K=3` at `12.0 min`.
4. **Track B: DiffusionGemma-Style Joint AR + Block-Diffusion QLM (`M4`–`M5` / `F11`–`F14`, `Prove It #1` & `Prove It #3`)**:
   - Built `flash_block_diffusion_pboson_attn_triton` (clean `0`–`4` modes including `BD_MODE_BLOCK_ANNEALED = 4` with zero-recompile scalar `future_alpha`), `BlockMaskedAxis2Entangler`, `BlockIsolatedBigramKetSmear`, `TimestepPhaseConditioner` (exact identity at `t=0`), `BlockDiffusionQuantumGPT`, and `scripts/run_block_diffusion_shootout.py`.
   - **4-Arm `w94` Shootout (`8L 16x4 chi=2 1:4 mb=8`, `4.096M` clean tokens/arm)**: `pure_ar` reached **`6.4629`** Official `10.49M` AR Val CE; `absorbing_mask` (`6.5374`, `+0.0745`) and `uniform_random` (`6.6193`, `+0.1563`) satisfied `<= 0.25` nats AR retention; `quantum_phase_cptp` (`6.7174`, `+0.2545`) delivered the best denoising NLL (**`3.3414`**, **`57.27%` Top-1**), and all arms achieved **`3.30×–3.43×`** KV-cached parallel decode speedup (`s=8`) in `Q4_HEALTHY_ENTANGLED`.
   - **Track B `torch.compile` (`Prove It #1`)**: Regional `enable_compiled_blocks(dynamic=False)` sped up `pure_ar_1l` **`1.390×`** (`7,257.3 -> 10,088.1 tok/s`, `-1,736.5 MiB`), `annealed_1l` **`1.368×`** (`7,107.1 -> 9,725.4 tok/s`, `-1,748.8 MiB`), and `absorbing_joint_2l` **`1.181×`** (`4,635.2 -> 5,472.7 clean / 10,945.3 eff tok/s`, **`-3,468.6 MiB` VRAM**), with compiled AR eval reaching **`29,504.4 tok/s`** (`eb=16`).
   - **Track B `Prove It #3` (`8.0 min`/arm `RTX 5060 Ti` head-to-head)**: `arm_a_ar_warmup` achieved **`6.4154`** Official `10.49M` AR Val CE; **`arm_c_ar_to_joint`** (`80%` Arm A ckpt + `20%` Stage-2 Joint `AR+BD`) strictly beat **`arm_b_diff_to_ar`** (`1xL` `t in [0.35, 0.85]` -> smooth `alpha: 1.0->0.0` AR) on **both** Official `10.49M` AR Val CE (**`6.6704` vs. `6.7269`**) and `t=0.90` denoising NLL (**`7.7579` vs. `8.0564`**, `5.096%` vs. `1.774%` Top-1) at matched `480.2s` wall-clock.

---

## 2. Milestones `M1` & `M2`: Compliance (`G1`–`G6`), Baseline Leaderboard, & Wave 90/91 Compile Audit

### 2.1 Fresh-Agent Compliance Trials (`M1` / `F1`–`F3`)
| Trial | Target Files | `G1` (Components) | `G2` (Frozen) | `G3` (AST/Rule-9) | `G4` (Op-Purity/Zero-Peek) | `G5` (Logger/`pytest`) | `G6` (Behavior) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trial A** (`trial_a_v9`) | `.cache/fresh_agent_trials/trial_a/run_trial_a.py` | **PASS** | **PASS** | **PASS** | **PASS** *(Static AST)* | **PASS** | **PASS** |
| **Trial B** (`trial_b_v9`) | `.cache/fresh_agent_trials/trial_b/{recurrent_quantum_block.py,test_recurrent_quantum_block.py}` | **PASS** | **PASS** | **PASS** | **PASS** *(Runtime `StrictQuantumDispatchMode`)* | **PASS** | **PASS** |

### 2.2 Measured `1×NVIDIA A100-SXM4-80GB` Leaderboard & Analytical `8×H100` Projections (`M2` / `F4`–`F7`)
All runs enforced `zero_data_peek_verified = True` (`diff = 0.0`) on Official `FineWeb` (`seq_len = 1024`). Anchor reference for `Roofline8xH100Projector`: `Modded-NanoGPT` `0.665 min` (`475.0M` tokens).

| Model (`Adapter`) | Measured `1×A100` Steady `tok/s` (`MFU%`) | Official `10.49M` Val CE (`Top-1`) | `< 4.5` (`1×A100` Wall) | `< 4.0` (`1×A100` Wall) | `8×H100` Projected (`Pess / Nom / Opt tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`classical_modded_anchor`** (`BF16`, `12L d=768`) | **`180,170.0`** (`44.5%`) | **`3.9829`** (`32.33%`) | `3.36m` (`24.18M`) | `7.09m` (`64.49M`) | `1,425,584` / **`1,761,310`** / `2,151,198` (`4.49m` `475M` Nom.) |
| **`w88_w85_ketflow_quantum`** (`6L d=256`) | `49,976.6` (`5.58%`) | `4.6020` (`27.52%`) | `unreached` (`11.09m` @ `24.58M`) | `unreached` | `379,843` / **`461,600`** / `561,958` (`17.15m` `475M` Nom.) |
| **`w90a_q1_unitary_born`** (`6L d=128`) | `28,118.7` (`0.97%`) | `5.3410` (`19.67%`) | `unreached` (`14.61m` @ `24.58M`) | `unreached` | `213,591` / **`258,748`** / `314,930` (`30.60m` `475M` Nom.) |
| **`w91_qubit_ensemble_10l`** (`10L 1:4 24x16 chi=2`) | `3,093.7` (`0.75%`) | `5.6579` (`20.79%`) | `unreached` (`20.04m` @ `3.70M`) | `unreached` | `23,522` / **`28,482`** / `34,683` (`277.95m` `475M` Nom.) |

### 2.3 M5 Wave 90 & Wave 91 `torch.compile(dynamic=False)` Adapter Audit (`speedrun_adapters.py` ONLY, `0` Frozen Edits)
- **`Wave90DeepQuantumSpeedrunAdapter` (`w90a`, `RTX 5060 Ti`)**: `forward_loss` traces as **`1` graph, `0` breaks**. Regional `blocks` + `unet_bridges` compilation reduced step time from **`195.24 ms` (`20,979.7 tok/s`)** to **`67.41 ms` (`60,760.3 tok/s`)** — **`2.90×` speedup** with `state_dict_eq = True`.
- **`QubitEnsembleSpeedrunAdapter` (`w91_10l_1_4`, `B=2, T=1024`, `RTX 5060 Ti`)**: Frozen `QuantumCoherentBlock` (`TEBDBrickworkLayer` + `Axis2HouseholderEntangler`) exhibits **`46` Dynamo graph breaks** (because `qubit_tebd_brickwork.py:241` calls `_len_torch_dispatch_stack()` per pair inside `_mgs2_columns_fp32`, plus `_SequentialHouseholderAdjointFn`). Compiling `read_in`, `QuantumConditioningBlock.forward_with_vac` (guarded by `_len_torch_dispatch_stack() == 0`), `channel_mlps`, `unet_bridges`, `ve_generator`, `ve_proj`, and `readout.extract_readout_features` inside `activate_post_step0_compile()` reduced step time from **`1,363.93 ms` (`1,501.5 tok/s`)** to **`1,081.65 ms` (`1,893.4 tok/s`)** — **`1.26×` speedup** (`state_dict_eq = True`; vs. `1.06×` without `forward_with_vac` compiled).

---

## 3. Track A (`M3` / `F8`–`F10`, Wave 92): Looped Quantum Transformer Results (`RTX 5060 Ti`)

### 3.1 Track A `torch.compile(dynamic=False)` Before vs. After (`tiny=False, seq_len=1024, batch_tokens=4096, mb=1`)
| Arm | Eager `tok/s` (`Step ms`, `MFU%`, `VRAM`) | Compiled `tok/s` (`Step ms`, `MFU%`, `VRAM`) | Speedup (`VRAM Delta`) |
| :--- | :---: | :---: | :---: |
| **`arm3_fixed_k3`** (`45.55M` active) | `534.7` (`7,660.51 ms`, `0.82%`, `10,687.2 MiB`) | **`1,121.8`** (`3,651.30 ms`, `1.72%`, `10,684.4 MiB`) | **`2.10×`** (`-2.8 MiB`) |
| **`arm4_fixed_k4`** (`45.55M` active) | `418.4` (`9,789.20 ms`, `0.73%`, `12,844.6 MiB`) | **`865.2`** (`4,734.19 ms`, `1.50%`, `12,380.8 MiB`) | **`2.07×`** (`-463.8 MiB`) |
| **`arm5_adaptive_ouro_k4`** (`45.55M` active) | `402.5` (`10,175.33 ms`, `0.70%`, `12,889.6 MiB`) | **`849.3`** (`4,822.93 ms`, `1.47%`, `12,419.0 MiB`) | **`2.11×`** (`-470.6 MiB`) |

### 3.2 Track A Stage 2 Head-to-Head + `Prove It #2` (`12.0 min` Matched Wall-Clock, Official `10.49M` Eval)
| Arm | Params (`Tot / Act M`) | Steps / Tok (`M`) | `steady tok/s` | `K_eff` | `Rep64K` (`0.262M / 0.524M / Final`) | **Official `10.49M` Val CE** (`PPL / Top-1`) | `Q4` `chi_eff` / `Purity` | `8×H100` Nom. (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_unlooped_11l`** | `75.97 / 66` | `34 / 0.5571` | `765.3` | `11.0` | `7.3615 / 6.9754 / 6.9437` | `6.9475` (`1040.57 / 11.51%`) | `1.223 / 0.819` | `8,646` |
| **`arm3_fixed_k3`** (`1:2`) | `58.43 / 45.55` | `49 / 0.8028` | `1,135.9` | `3.0` | `7.3863 / 6.9484 / 6.6889` | **`6.6944`** (**`807.83 / 13.03%`**) | `1.436 / 0.600` | `12,906` |
| **`arm3b_fixed_k3_1_1`** (`1:1`) | `53.71 / 40.83` | **`52 / 0.8520`** | **`1,204.3`** | `3.0` | `7.3787 / 6.9753 /` **`6.6882`** | `6.6976` (`810.46 / 12.94%`) | `1.458 / 0.602` | **`13,669`** |
| **`arm6_adaptive_mor_k4`** | `58.43 / 45.55` | `38 / 0.6226` | `883.1` | **`1.532`** | **`7.2180 / 6.8123`** `/ 6.7294` | `6.7341` (`840.57 / 13.03%`) | **`1.458`** `/ 0.620` | `10,017` |
| **`arm7_curriculum_k124_w64_512_full`** (`Prove It #2`) | `58.43 / 45.55` | `46 / 0.7537` | `1,188.3` | `4.0` (end) | `7.2753 / 6.8774 / 6.7260` | `6.7297` (`836.91 / 12.80%`) | `1.457 / 0.610` | `13,539` |

- **Scientific Findings (`Track A`)**: Looped models decisively outperform the unlooped `11L` control (`-0.213` to `-0.253` nats) at matched wall-clock with `23–29%` fewer parameters (`0` over-smoothing collapse: `max_pairwise_token_fidelity = 0.007–0.030`). `Prove It #2` curriculum reached `6.8774` in **`7.30 min`** (`0.524M` tok), beating `arm3` (`6.9484` in `8.05 min`), before Step-33 `K=4` transition and cold compile specialization left it `+0.035` nats behind `K=3` at `12.0 min`.

---

## 4. Track B (`M4`–`M5` / `F11`–`F14`, Waves `W94`–`W95`): Joint AR + Block-Diffusion QLM (`RTX 5060 Ti`)

Shared Backbone (`8L, 16x4, chi=2, 1:4, mb=8, T=1024, block_size=32`): `12.1536M` total / `8.9301M` active dense parameters (`58.0 TFLOP/s` BF16 RTX 5060 Ti peak).

### 4.1 Phase 2 `w94` 4-Arm Shootout (`4.096M` Clean Tokens / Arm, `results/w94_block_diffusion_shootout_report.json`)
| Arm | `Zero-Peek` (`64K`) | Steady Clean (`tok/s`, `Wall`) | Peak VRAM (`MiB`) | **Official `10.49M` AR Val CE** (`Top-1`) | Denoising NLL (`NELBO` / `Top-1`) | AR vs. `s=8` Decode (`tok/s`, Speedup) | `Q4` (`Purity / chi_eff / Axis2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pure_ar`** | `True` (`9.9876`) | `5,634.0` (`12.12m`) | `6,989.2` | **`6.4629`** (`13.31%`) | `N/A` | `4.2` vs. `14.4` (`3.426×`) | `Q4_HEALTHY_ENTANGLED` (`0.7721 / 1.4292 / 0.3201`) |
| **`uniform_random`** | `True` (`9.9876`) | `4,516.7` (`15.11m`) | `11,247.0` | `6.6193` (`12.76%`) | `4.7965` (`9.5311` / `44.19%`) | `4.1` vs. `14.1` (`3.408×`) | `Q4_HEALTHY_ENTANGLED` (`0.8082 / 1.4375 / 0.2874`) |
| **`absorbing_mask`** | `True` (`9.9876`) | `4,581.2` (`14.90m`) | `11,247.0` | `6.5374` (`13.28%`) | `7.5202` (`7.5232` / `4.98%`) | `4.2` vs. `14.3` (`3.426×`) | `Q4_HEALTHY_ENTANGLED` (`0.8168 / 1.3948 / 0.2824`) |
| **`quantum_phase_cptp`** | `True` (`9.9876`) | `4,574.0` (`14.95m`) | `11,273.7` | `6.7174` (`12.59%`) | **`3.3414`** (**`4.8944` / `57.27%`**) | `4.2` vs. `13.9` (`3.301×`) | `Q4_HEALTHY_ENTANGLED` (`0.8210 / 1.4437 / 0.2969`) |

### 4.2 `Prove It #1` Track B `torch.compile(dynamic=False)` Before vs. After (`.cache/trackb_prove_it_1_compile_bench.json`)
`enable_compiled_blocks(dynamic=False)` compiles `cond_pre_post`, `channel_mlps`, `unet_bridges`, `bigram_smear`, `ve_generator`, `ve_proj`, `time_cond_fwd`, `psi0_highway_tensor`, `extract_final`, and `readout_features`, leaving `read_in` eager (preserving exact `Axis2` `topk` tie-breaking against `1-ULP bf16` shifts), `BlockDiffusionCoherentBlock` eager, SRAM-tiled Triton `flash_block_diffusion_pboson_attn_triton` eager (`not torch.compiler.is_compiling()`), and Rule-9 chunked CE eager (`0` `state_dict` key mutations, `0` recompiles across `future_alpha` / window changes):

| Mode (`fwd_bwd_flops`) | Eager Step (`ms`) | Eager `tok/s` (`MFU%`, `VRAM`) | Compiled Step (`ms`) | Compiled `tok/s` (`MFU%`, `VRAM`) | Speedup (`VRAM Delta`) | Compiled AR Eval `eb8 / eb16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pure_ar_1l`** (`841.46e9`) | `1,128.79` | `7,257.3` (`1.29%`, `6,974.3 MiB`) | **`812.04`** | **`10,088.1`** (`1.79%`, `5,237.8 MiB`) | **`1.390×`** (`-1,736.5 MiB`) | `26,031.0 / 29,504.4 tok/s` |
| **`annealed_1l`** (`841.46e9`) | `1,152.66` | `7,107.1` (`1.26%`, `7,017.3 MiB`) | **`842.33`** | **`9,725.4`** (`1.72%`, `5,268.5 MiB`) | **`1.368×`** (`-1,748.8 MiB`) | `26,067.9 / 29,475.4 tok/s` |
| **`absorbing_joint_2l`** (`1,916.73e9`) | `1,767.34` | `4,635.2` clean (`1.87%`, `11,250.8 MiB`) | **`1,496.89`** | **`5,472.7`** clean / `10,945.3` eff (`2.21%`, `7,782.2 MiB`) | **`1.181×`** (**`-3,468.6 MiB`**) | `25,786.4 / 29,429.1 tok/s` |

### 4.3 `Prove It #3` 3-Arm Matched Wall-Clock (`8.0 min`/Arm, `results/w95_prove_it_3_track_b_report.json`)
| Arm (`Prove It #3`) | Steps (`Wall s`) | Clean / Eff Tok (`M`) | Steady `tok/s` (`Peak MiB`) | **Official `10.49M` AR Val CE** (`Top-1`) | `Rep64K` Trajectory | Denoising NLL (`t=0.90` / Avg) | Denoising NELBO (`Top-1`) | AR vs. `s=8` (`tok/s`, Speedup) | `Q4` (`Purity / chi_eff / Axis2`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`arm_a_ar_warmup`** (`pure_ar`, `W=64->512->full`) | `579` (`480.23s`) | `4.7432 / 4.7432` | **`10,079.3`** (`5,234.89`) | **`6.415384`** (`13.6316%`) | `9.9882 -> 6.8054 -> 6.4771 -> 6.4081` | `N/A` | `N/A` | `3.8` vs. `14.5` (`3.810×`) | `Q4_HEALTHY_ENTANGLED` (`0.8202 / 1.4321 / 0.3195`) |
| **`arm_b_diff_to_ar`** (`1xL` `t in [0.35, 0.85]` -> `alpha: 1.0->0.0` AR) | `561` (`480.18s`) | `4.5957 / 4.5957` | `9,638.7` (`5,684.0`) | `6.726914` (`12.4044%`) | `9.9882 -> 9.8143 -> 6.8162 -> 6.7141` | `8.0564 / 7.6055` (`1xL t=0.90: 8.0970`) | `20.3715` (`1.774%`) | `4.1` vs. `14.3` (`3.467×`) | `Q4_HEALTHY_ENTANGLED` (`0.8318 / 1.3631 / 0.2997`) |
| **`arm_c_ar_to_joint`** (`80%` Arm A ckpt + `20%` Joint `AR+BD` `absorbing_mask` `NELBO`) | `57` Stage-2 (`95.68s`; `480.21s` tot) | `0.4669 / 0.9338` Stage-2 | `5,490.8` clean (`7,780.03`) | `6.670439` (`12.5202%`, `+0.2551` vs. A) | `6.5257 -> 6.6639` | **`7.7579 / 7.5635`** | **`7.5854`** (**`5.096%`**) | `4.2` vs. `14.4` (`3.448×`) | `Q4_HEALTHY_ENTANGLED` (`0.8005 / 1.4188 / 0.3210`) |

- **Scientific Conclusion (`Prove It #3`)**: Pure causal AR warmup (`arm_a_ar_warmup`) retains the best `8.0 min` Official `10.49M` Val CE (`6.415384`). Between the two hybrid regimes at equal `480.2s` wall-clock, **`arm_c_ar_to_joint` (`AR -> Stage-2 Joint AR+BD`)** beats **`arm_b_diff_to_ar` (`Diffusion -> AR`)** on both Official `10.49M` AR Val CE (`6.6704` vs. `6.7269`, `-0.0565` nats) and `t=0.90` denoising NLL (`7.7579` vs. `8.0564`, `-0.2985` nats, `5.096%` vs. `1.774%` masked Top-1), while delivering `3.448×` `s=8` parallel decode throughput (`14.4` vs. `4.2 tok/s`). `BD_MODE_BLOCK_ANNEALED` (`alpha: 1.0 -> 0.0`) avoids the `2L` memory cost cleanly (`5,684 MiB`), but dedicating `60%` of an `8 min` run to `1xL` denoising leaves too short a post-anneal causal polishing phase to catch `arm_a`.

---

## 5. Final Integration, E2E Remediation, & Verification Summary (`M5` / `F14`)

All `9` escalated E2E findings (`reviewer_v9_e2e_1`) were resolved cleanly without weakening any test assertions:
1. **G4 Op-Purity on Track B**: Split `block_diffusion_readout.py`, replaced `torch.exp` with `math.exp` in `TimestepPhaseConditioner.__init__`, and replaced `F.softmax` with `born_power_probs` across `block_diffusion_blocks.py` and `block_diffusion_quantum_gpt.py`.
2. **`verify_agent_compliance.py`**: Caught `SyntaxError` inside `_discover_probe_specs` so malformed targets write structured `G4` JSON reports cleanly.
3. **`verify_plan.py`**: Propagates non-zero exit code `1` whenever `overall_pass=False` or plan files are missing.
4. **`scripts/audit_qubit_checkpoint.py` & `TOOLING_BACKLOG.md`**: Implemented `--strict` AST-compliant checkpoint auditor (`204` SLOC) and synchronized backlog metadata.
5. **Frozen Immutability (`G2`)**: Restored the pre-campaign diff on `src/qdlblocks/benchmarks/wave79_flex_and_mtp_diagnostics.py` and verified `0` frozen legacy files modified.
6. **Package Re-Exports (`qdlblocks.{models,layers,kernels}`)**: Exported all Track A & Track B symbols while preserving `QDL_SLIM_SERVER=1` torch-free isolation.
7. **Doc & Module SLOC Alignment**: Synced exact `TEST_INFRA.md` and `TEST_READY.md` module SLOC counts (`518`, `529`, `829`, `306`, `538`) and test counts (`66` functions in `test_e2e_m3_m4_tiers.py`).
8. **`live_db` Guard & Clean Caches**: Isolated synthetic WebUI DB paths cleanly in `tests/e2e/` (`QDL_E2E_BLOCKED_DB_PATH`) and removed synthetic `e2e_*` artifacts from `.cache/live_logs/` and `.cache/model_cards/`.
9. **WebUI `:8765` Sync & Final Sign-Off**: All campaign files pass `ast_signature_and_length_linter.py --strict`, `custom_autograd_efficiency_linter.py`, `verify_plan.py` (`113` & `114`), WebUI `:8765` sync + `PRAGMA integrity_check == ok`, Track A/B/M1/M2/Tooling unit suites, and the full `186`-case CPU E2E suite (`0` skipped).
