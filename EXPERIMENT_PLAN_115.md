# Experiment Plan 115 (Wave 95): Hardware-Native `>= 50%` BF16 MFU Quantum Speedrun Backbone — Fat-GEMM Complex Born, `K = 3` Looped Core, `128`-Aligned Readout, & DiffusionGemma AR→BD Readiness

**Status**: Completed — Phase 0 (Hard `>= 50%` BF16 MFU Gate), Phase 1 (4-Arm FineWeb Speedruns breaking `< 4.5` & `< 4.0` Official `10.49M` Shard-0 Val CE), and Phase 2 (Stage-2 DiffusionGemma `AR -> Joint AR+BD` Transfer with `2.31×` KV-Cached Parallel Block Decoding Speedup) Verified on Local `RTX 5060 Ti (16 GB)`  
**Benchmark Harness**: `src/qdlblocks/benchmarks/speedrun_harness.py` (`SpeedrunHarness`, Official `FineWeb` `kjj0/fineweb10B-gpt2`, `10,485,760`-token Shard-0 Val CE, strict zero-data-peek Step-0 legality)  
**Hardware Targets**: Local `RTX 5060 Ti (16 GB)` (`56.59%` classical BF16 MFU anchor, `49.92 TF` bare `cuBLAS` ceiling), plus calibrated `8×H100` projection via `src/qdlblocks/benchmarks/roofline_h100_projector.py` (strictly separating `"measured"` from `"projected_8xh100"`).

---

## 1. Hypotheses & Quantitative Success Gates

- **H1 — `>= 50%` BF16 MFU on a Pure Quantum Backbone (Hard Systems Gate)**:
  - Replacing Wave 91's `24 × (16×2)` sequential MPS/TEBD/Axis-2 Householder loops (`73.7%` uncompiled block time, `1.72%` MFU even after `torch.compile`) with **fat packed split-`(re, im)` complex GEMMs** (`d_c = 512`, real width `1024`, `0` Python `list[Tensor]` loops), **`0`-graph-break `torch.compile(..., dynamic=False)`** (registering Flash `p = 2` Born Triton attention via `torch.library.custom_op`), a **`128`-aligned `50,304`-column fused readout GEMM**, and **compiled shape-batched `StiefelMuon` PolarExpress** achieves:
    - **`>= 50.0%` measured BF16 MFU** on the local `RTX 5060 Ti` (`>= 45.0%` on `1×A100-80GB` / `1×G4`) at `seq_len = 1024`, `batch_tokens = 65,536` (`>= 25×` MFU gain over Wave 91/92's `1.72%`!).
    - `0` graph breaks inside the compiled quantum trunk (`torch._dynamo.explain`), `0` blocking `.item()` CPU-GPU syncs inside training steps, and `<= 5%` optimizer overhead per step.
- **H2 — Preserved Quantum, Precision, & Zero-Data-Peek Invariants**:
  - `0` `torch.complex64`/`complex128` allocations or dispatches in hot forward/backward paths (strictly contiguous split-`(re, im)` `torch.bfloat16`).
  - `0` forbidden ops (`exp`, `exp2`, `_softmax`, `_log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`, and backward counterparts) inside read-in, packed complex projections, Flash `p = 2` Born attention, fat block-unitary entangler, and rational-gated channel MLP.
  - Lossless `int8` $S^1$ equatorial phase input embedding reload (`INT8_DELTA = 0.0`), `0` cross-document `<BOS>` leakage, `0` training-time purity penalty, and `0` training-shard reads before Step 0.
- **H3 — Wall-Clock FineWeb Speedrun Competitiveness (`< 4.5`, `< 4.0`, `< 3.5`, `< 3.28`)**:
  - Beats all existing `QuantumDLBlocks` baselines (`w88_w85_ketflow_quantum`, `w90a_q1_unitary_born`, `w91_qubit_ensemble_10l`, `w92_looped_k3`) by **`>= 3×–10×` faster wall-clock time** to Official `10.49M` FineWeb Shard-0 Val CE **`< 4.5`**, **`< 4.0`**, and **`< 3.5`**, closing the wall-clock gap toward `classical_modded_anchor` (`3.36m` to `< 4.5`, `7.09m` to `< 4.0` on `1×A100`) and tracking `< 3.28` with calibrated `projected_8xh100` bounds.
- **H4 — Looped L2-Reuse MFU & Val-CE Advantage (`K = 3` Weight-Tied Core)**:
  - Sharing a fat `d_c = 512` Prelude–Core^K–Coda quantum trunk (`K = 3`, validated in Wave 92 / `EXPERIMENT_PLAN_113.md`) maintains or *improves* measured BF16 MFU via L2 weight-cache reuse while outperforming an iso-parameter unlooped fat-GEMM control by `<= -0.05` nats at matched wall-clock time.
- **H5 — Drop-In DiffusionGemma AR→BD Adaptation Readiness**:
  - Shared fat-GEMM backbone natively supports both causal `M_AR` and block-causal + intra-block bidirectional `(M_BC, M_OBC, M_BD)` masks (`pos % L` `ComplexRoPE`, `[MASK] = 50257` in the `50,304`-padded vocab, `TimestepPhaseConditioner` exact identity at `t = 0`) so a fast `1×L` AR checkpoint transfers directly into Stage-2 DiffusionGemma adaptation with zero architecture surgery.

---

## 2. Planned Architecture & Vocab-Aligned Readout Design

### 2.1 Flag-Free New Modules (Rule 6 — Zero Edits to Frozen Legacy Models)
1. **`src/qdlblocks/kernels/fat_born_attn_custom_op.py`**:
   - Registers split-`(re, im)` `bfloat16` Flash `p = 2` Born Triton attention (both causal `<BOS>`-isolated and DiffusionGemma block-causal/bidirectional modes) via `torch.library.custom_op` + `register_autograd` so `torch.compile(dynamic=False)` traces the entire transformer block with **`0` graph breaks**.
2. **`src/qdlblocks/layers/fat_quantum_blocks.py`**:
   - **`FatInt8PhaseReadIn`**: Wraps `Int8EquatorialPhaseTable` (`valid_vocab_size = 50,257`, padded `vocab_size = 50,304`, `num_phases = 128`) lifted in **one fused GEMM** `(B·T, 256) @ (256, 2·d_c)` into contiguous `(B, T, 2·d_c)` `bfloat16` states (`0` Python register loops).
   - **`PackedComplexQKVLinear` & `PackedComplexProj`**: Packs split `(re, im)` QKV weights into a single Tensor-Core-saturated GEMM `(B·T, 2·d_c) @ (2·d_c, 6·d_c)` (with exact complex-linear structure enforced via weight assembly before GEMM, reducing 28 tiny GEMMs/layer to **2 fat GEMMs**!).
   - **`FatBlockUnitaryEntangler`**: Tensor-Core-native intra-token register entangling via batched `StiefelMuon`-constrained `d_sub = 64–128` complex unitary mixing in contiguous `(B, T, M, d_sub)` tensors (replacing sequential `24 × (16×2)` MGS2/Householder).
   - **`FatRationalChannelMLP`**: Wide `4×` rational-gated channel MLP (`u * rsqrt(1 + u^2)`) compiling into 2 fat GEMMs + 1 fused Inductor epilogue.
   - **`FusedAlignedVocabReadout` (128-Aligned `50,304`-Column Fat Readout)**:
     - **Unchanged Vocab Contract**: `valid_vocab_size = 50,257` (GPT-2 BPE), padded `vocab_size = 50,304` (multiple of `128`), `<BOS> = 50,256`, `[MASK] = 50,257` (first padding slot), zero-data-peek `OnlineCausalZipfTracker` + learned `unigram_bias` (`(50,304,)`).
     - **Tensor-Core Alignment Fix**: Runs the chunked GEMM strictly at full `50,304` padded columns (never slicing to odd `50,257` before `torch.mm`/`torch._scaled_mm`, unlocking full `128`-aligned BF16 & FP8 Tensor Cores!), then masks columns `>= 50,257` to `-inf` inside a **compiled fused Inductor chunk CE epilogue** with **`0` `.item()` syncs**, optional `20 * tanh(logits / 20)` softcap, and zero `WelchCopyGate` `scatter_add` overhead.
     - Supports both **untied `bfloat16`/FP8 `w_vocab`** (highest MFU & best Wave 91 Val CE) and optional **`int8`-materialized tied readout** (`(50304, 256) @ (256, 2·d_c)` once per step, `< 0.3 ms`).
3. **`src/qdlblocks/models/fat_quantum_speedrun_gpt.py`**:
   - Clean, flag-free `FatQuantumSpeedrunGPT` supporting both **unlooped `12L`** (`d_c = 512`, real width `1024`) and **looped `Prelude(1) + Core(3)^K + Coda(1)`** (`K = 3`, DeepLoop $N^{-1/2}$ residual scaling + `SU2GeodesicInputInjector` + per-step unitary phase) with `enable_compiled_backbone(dynamic=False)` and optional `TimestepPhaseConditioner` (`t = 0` exact identity) for Stage-2 DiffusionGemma adaptation.
4. **`src/qdlblocks/optim/compiled_batched_polar_express.py`**:
   - Shape-batched `@torch.compile(dynamic=False)` `StiefelMuon` PolarExpress orthogonalizer grouping same-shape matrices into a single batched `torch.bmm` call to keep optimizer time `< 4%` of step time.
5. **`scripts/bench_fat_quantum_mfu.py`** & **`scripts/run_fat_quantum_speedrun.py`**:
   - Dedicated MFU micro-benchmark (proving `>= 50%` BF16 MFU + `0` graph breaks BEFORE launching full training) and `SpeedrunHarness` CLI runner.

### 2.2 Phased Experimental Matrix
- **Phase 0 — Silicon Ceiling & MFU Gate (Fast ~10-Min Proof)**:
  - Measure bare `cuBLAS` BF16 GEMM ceiling, `classical_modded_anchor` (`58.5%` RTX 5060 Ti / `44.5%` A100), and `FatQuantumSpeedrunGPT` (`12L` unlooped vs `K = 3` looped, `d_c = 512`, `mb = 4/8/16`, BF16 + optional FP8 readout) — **hard stop/iterate until measured BF16 MFU >= `50%` on `RTX 5060 Ti` (`>= 45%` on `A100`/`G4`) with `0` graph breaks**.
- **Phase 1 — FineWeb Wall-Clock Speedrun (`< 4.5`, `< 4.0`, `< 3.5`, `< 3.28`)**:
  - Compare `FatQuantumSpeedrunGPT` (`12L` unlooped vs `K = 3` looped, untied vs `int8`-tied fat readout) head-to-head against `classical_modded_anchor` and `w88`/`w91`/`w92` baselines on `1×G4` / `1×A100` (with calibrated `8×H100` projection).
- **Phase 2 — Stage-2 DiffusionGemma AR→BD Transfer on the Fast Backbone**:
  - Take the `< 4.0` / `< 3.5` `FatQuantumSpeedrunGPT` AR checkpoint and run a `10–15%`-budget Stage-2 joint AR + Block-Diffusion adaptation (`uniform_random` vs fixed `absorbing_mask` with `use_nelbo_weight=True`) to test high-MFU parallel block decoding.

---

## 3. Top-of-File Named Constants (Rule 7 — Planned Targets)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `FAT_QUANTUM_VALID_VOCAB_SIZE` | `50257` | `fat_quantum_blocks.py` | Official GPT-2 BPE FineWeb vocab size (scored in CE) |
| `FAT_QUANTUM_PADDED_VOCAB_SIZE` | `50304` | `fat_quantum_blocks.py` | `128`-aligned Tensor-Core vocab width (`50257..50303` masked `-inf` in fused epilogue) |
| `FAT_QUANTUM_MASK_TOKEN_ID` | `50257` | `fat_quantum_blocks.py` | First padding slot for zero-collision DiffusionGemma `[MASK]` arm |
| `FAT_QUANTUM_DEFAULT_NUM_PHASES` | `256` | `fat_quantum_blocks.py` | Lossless `int8` $S^1$ equatorial phase width lifted in 1 fat GEMM |
| `FAT_QUANTUM_VE_NUM_PHASES` | `64` | `fat_quantum_blocks.py` | Lossless `int8` $S^1$ equatorial phase width for `2` Value Embedding banks |
| `FAT_QUANTUM_READOUT_SOFTCAP` | `15.0` | `fat_quantum_blocks.py` | Smooth readout softcap `15 * tanh(z / 15)` matching `CompiledLeaderboardClassicalGPT` |
| `FAT_QUANTUM_MLP_RAMP_EPS_SQ` | `1.0e-4` | `fat_quantum_blocks.py` | Squared algebraic ramp MLP `(0.5 * (u + sqrt(u^2 + eps)))^2` (`0` `relu`) |
| `FAT_QUANTUM_DEFAULT_DC` | `512` | `fat_quantum_speedrun_gpt.py` | Complex width (`2*d_c = 1024` real Tensor-Core GEMM width) |
| `FAT_QUANTUM_DEFAULT_NUM_HEADS` | `8` | `fat_quantum_speedrun_gpt.py` | `d_h = 64` complex head dim matching Flash Born Triton tile size |
| `FAT_QUANTUM_READOUT_CHUNK_TOKENS` | `4096` | `fat_quantum_blocks.py` | Tensor-Core-saturated chunk size for `50304`-wide fused CE |
| `FAT_QUANTUM_MFU_TARGET_5060TI` | `0.50` | `bench_fat_quantum_mfu.py` | Hard Phase-0 measured BF16 MFU gate (`>= 50%`) |
| `COMPILED_MUON_DEFAULT_LR` | `0.03` | `compiled_batched_polar_express.py` | Tuned `CompiledBatchedStiefelMuon` LR (`phase_lr=0.08`, `head_lr=0.008`) |
| `FAT_QUANTUM_BATCH_TOKENS` | `65536` | `run_fat_quantum_speedrun.py` | Matches `classical_modded_anchor` to amortize PolarExpress (`< 4.5%` step time) |

---

## 4. Testing & Verification Gates

- `pytest` (`0` failed, `0` skipped): `tests/test_fat_quantum_speedrun_unit.py` (**12/12 PASSED**): `torch.library.custom_op` forward/backward gradcheck + parity vs reference Born attention, `50,304`-padded masked CE exact mathematical equivalence to `50,257`-sliced CE (`<= 1e-5` fp32), `0` graph breaks via `torch._dynamo.explain`, `0` `.item()` syncs, `0` `complex64`, `0` forbidden ops via `StrictQuantumDispatchMode`, `INT8_DELTA = 0.0`, zero-data-peek Step-0 spy, and compiled PolarExpress orthogonality parity.
- Static gates: `scripts/ast_signature_and_length_linter.py --strict` (7/7 PASS), `scripts/custom_autograd_efficiency_linter.py` (`_FusedAlignedVocabCEFn` PASS: 3 saved tensors, 1 chunk loop, 0 dup calls), `scripts/verify_plan.py --plan-num 115` (`overall_pass=True`), `.cache/frozen_legacy_hashes.json` (`33/33` intact).

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used**:
  - `scripts/run_speedrun_suite.py`, `scripts/project_8xh100_speedrun.py`, `scripts/sync_waves_to_webui.py`, `scripts/ast_signature_and_length_linter.py --strict`, `scripts/custom_autograd_efficiency_linter.py`, `scripts/verify_plan.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts (Built & Verified)**:
  - `scripts/bench_fat_quantum_mfu.py`: Standalone Phase-0 MFU + `torch._dynamo.explain` graph-break + optimizer-overhead gate verifying `>= 50%` BF16 MFU before any multi-hour run.
  - `scripts/run_fat_quantum_speedrun.py`: `SpeedrunHarness`-integrated CLI runner for Phase 1 (AR speedrun + `8×H100` projection) & Phase 2 (`--stage2-diffusion` AR→BD transfer + KV-cached parallel decoding benchmark).
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  - `scripts/mfu_roofline_profiler.py`: Automated per-op Tensor Core vs. HBM roofline breakdown reporter (comparing any `SpeedrunAdapter` against `cuBLAS` silicon peak so low-MFU bottlenecks are caught in 30 seconds on any new wave).
  - `scripts/compare_speedrun_curves.py`: Plots/prints side-by-side wall-clock Val CE curves (`1×G4`, `1×A100`, `RTX 5060 Ti`, and `projected_8xh100`) across Waves 88–95.

---

## 6. Verified Execution Results (`Wave 95` — Local `1×RTX 5060 Ti 16 GB`)

### 6.1 Phase 0 — Hard `>= 50%` BF16 MFU Gate (**PASSED — Beats Classical Anchor!**)
Measured at `seq_len = 1024`, `batch_tokens = 65,536`, `mb = 8`, `RTX 5060 Ti` (`58.0 TF` BF16 spec, bare `cuBLAS` `49.92 TF` / `86.1%`, `.cache/w95_phase0_mfu_gate_final.json`):

| Variant | Params (Tot/Act M) | Step ms (Opt %) | `tok/s` | `TFLOP/s` | Measured BF16 MFU | Breaks | VRAM MiB | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical_modded_anchor` (`12L d=768`) | `275.7 / 121.2` | `1539.6 (4.46%)` | `42,568.1` | `32.82` | **`56.59%`** | `0` | `6,826` | PASS |
| **`fat_quantum_12l_unlooped_bf16`** (`12L d_c=512`) | `200.2 / 193.7` | `2661.6 (4.28%)` | `24,622.8` | `34.00` | **`58.63%`** | `0` | `7,556` | **PASS** |
| **`fat_quantum_k3_looped_bf16`** (`K=3 d_c=512`) | `125.5 / 119.0` | `2459.7 (2.03%)` | `26,644.3` | `34.53` | **`59.54%`** | `0` | `6,821` | **PASS** |

### 6.2 Phase 1 — FineWeb Wall-Clock Speedruns (`[MEASURED]` vs. `[PROJECTED — 8×H100]`)
All 4 arms certified `zero_data_peek_verified = True` (`ce_diff = 0.0`), `compute_bound` regime, Official `10,485,760`-token FineWeb Shard-0 validation:

| Arm (`run_key`) | Params (Act / Tot) | Sustained MFU | Steady `tok/s` (`5060 Ti`) | `< 4.5` (`10.49M` CE / Wall) | `< 4.0` (`10.49M` CE / Wall) | Final `10.49M` CE (`Top-1`) | **[PROJECTED]** `8×H100` Nom. `tok/s` (`475M` min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w95_unlooped_12l_d512`** | `193.7M / 200.3M` | **`57.80%`** | `24,273.4` | **`4.4640`** (`22.61m` @ `32.8M`) | **`3.9949`** (`45.11m` @ `65.5M`) | **`3.9949`** (`32.12%`) | `528,700 tok/s` (`14.97m`) |
| **`w95_unlooped_12l_d384`** | `124.9M / 131.4M` | **`54.89%`** | `36,769.9` | **`4.4819`** (`16.57m` @ `32.8M`) | `unreached` (`4.0930` @ `65.5M`) | **`4.0930`** (`31.18%`) | `765,561 tok/s` (`10.34m`) |
| **`w95_looped_k3_d512`** | `119.0M / 125.5M` | **`58.67%`** | `26,257.2` | **`4.4445`** (`20.92m` @ `32.8M`) | `unreached` (`32.8M` budget) | **`4.4445`** (`28.24%`) | `581,918 tok/s` (`13.60m`) |
| **`w95_unlooped_12l_d512_int8tied`** | `143.2M / 149.8M` | `compute_bound` | `23,074.4` | `unreached` (`16.4M` screen) | `unreached` (`16.4M` screen) | **`4.6411`** (`27.30%` @ `16.4M`) | `676,299 tok/s` (`11.71m`) |

### 6.3 Phase 2 — Stage-2 DiffusionGemma `AR -> Joint AR+BD` Transfer (Zero Surgery)
Initialized from `w95_unlooped_12l_d512_ckpt.pt` (`3.9949` Official `10.49M` AR Val CE), `8.39M` Stage-2 tokens (`12.8%` budget, `B = 16`, `use_nelbo_weight = True`):

| Stage-2 Arm | Train Wall (`2L` tok/s) | Official `10.49M` AR Retention (`Top-1`) | Fair `t = 0.90` Denoising NLL (`Pre -> Post`) | `t = 0.90` Top-1 (`Pre -> Post`) | KV-Cached Parallel `s = 8` vs AR (`Speedup`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`w95_stage2_bd_absorbing`** (`[MASK]=50257`) | `13.02m` (`24,650`) | **`4.1116`** (`30.80%`) | **`9.7938 -> 6.4808`** (**`-3.3130`**) | `2.23% -> 10.10%` | **`43.5 vs 18.9 tok/s` (`2.31×`)** |
| **`w95_stage2_bd_uniform`** | `11.55m` (`24,470`) | **`4.0896`** (`30.86%`) | **`10.1106 -> 6.9560`** (`-3.1546`) | `2.94% -> 7.27%` | **`43.7 vs 26.0 tok/s` (`1.68×`)** |
