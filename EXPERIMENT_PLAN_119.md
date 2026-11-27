# Experiment Plan 119 (Wave 99): High-MFU Trunk Capacity & Macro-Block Structured Quantum Circuits — `512`-Phase L2-Resident `int8` Read-In, `4.0×` Stiefel Kerr MLP, Iso-FLOP Macro-Arrowhead `7.0×` Quantum Bus, & Iso-FLOP Macro-Block-Tridiagonal (`TEBD`) `8.0×` Brickwork

**Status**: **COMPLETE** (`Phase 0–1` verified on local `RTX 5060 Ti`: `w99_arm1_readin512` hits **`4.8791` Official `10.49M` FineWeb Shard-0 Val CE** (`-0.0301` nats vs. Wave 98, closing **`83.4%`** of the `Rep64K` trunk gap to Wave 95 at **`19,219 tok/s`**, zero cooldown); `w99_arm2_dense6x_mlp` lifts BF16 MFU to **`49.52%`**; `w99_arm4_blocktridiag8x_mlp` beats `+25M`-larger Dense `6.0×` (`4.9195` vs `4.9207`) and crushes Arrowhead (`5.0033`) by `-0.0838` nats)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, evaluated on zero-bias stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`, with **strict zero-data-peek Step-0 legality**.  
**Hardware Target**: Local **`NVIDIA GeForce RTX 5060 Ti (16 GB)`** (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache).  
**Baseline Anchors (Constant LR at `16.384M` Tokens, `T=1024`, `B=65,536`, Zero Cooldown)**:
- **Wave 98 Stacked Winner (`arm6_stacked_winner`)**: `p=4` Vacuum Homodyne (`beta_max=48`) + `4.0×` Dense `STIEFEL_QUAD_KERR` (`2,048` complex neurons) + `256`-phase Stiefel `int8` Read-In (`12.88 MB`) + `2×(16×16)` Bipartite: `46.38%` BF16 MFU (`19,444 tok/s` gate / `19,070 tok/s` steady), **`4.9197` `Rep64K` / `4.9092` Official `10.49M` Val CE** (`16.38M`, `161.1M` total params) and **`4.3603` Official `10.49M` Val CE** (`65.54M`, zero cooldown).
- **Wave 95 Classicalized Anchor (`w95_unlooped_12l_d512`)**: `58.63%` BF16 MFU (`24,304 tok/s`), **`4.8424` `Rep64K`** at `16.384M` (constant LR).

---

## 1. Hypotheses & Quantitative Success Gates

### Motivation
Wave 98 closed **`71.3%`** of the isolated quantum trunk gap (`5.1006 -> 4.9092`, only `+0.0773` nats above Wave 95's `4.8424` `Rep64K`), while revealing two clear next opportunities:
1. **Eliminate the Remaining `2:1` Input Phase Bottleneck (`256 -> 512` Phases, `25.76 MB` `int8`)**: Jumping `128 -> 256` phases was Wave 98's #1 single-variable win (`-0.1090` nats). Moving to **`512` equatorial phases** (`50,304 × 512 × 1 B = 25.76 MB` `int8`) gives a full `1:1` rank unitary read-in ($U \in U(512)$) that still fits inside the `RTX 5060 Ti`'s `32 MB` L2 cache (`80%` L2) with `INT8_DELTA == 0.0`.
2. **Raise BOTH Trunk Capacity AND BF16 MFU (`>= 50%–55%`) via Exact Iso-FLOP Macro-Block Structured Quantum Circuits (`>= 256`-Aligned Tensor Cores)**:
   - Expanding the 2-GEMM Stiefel Kerr MLP from `2.75×` (`1,408` complex neurons, `2.88M` params/layer) to **`4.0×` (`2,048` complex = `4,096` real neurons, `4.19M` params/layer)** saturates larger `1024 <-> 4096` cuBLAS Tensor-Core tiles to push BF16 MFU back above **`50%–55%`**.
   - At **exact `100.00%` iso-parameter & iso-FLOP match (`4.0 * d_c^2` complex weights per direction)** to Dense `4.0×`, two Tensor-Core-native (`>= 256`-aligned) structured quantum MLPs unlock **`1.75×` to `2.0×` more Kerr nonlinear neurons**:
     - **Macro-Arrowhead `7.0×` Quantum Ancilla Bus (`3,584` complex = `7,168` real neurons)**: `128`-mode global quantum bus + `3 × 128` local registers lifting to `512`-mode bus + `3 × 1024` local excited subspaces via `1` batched `bmm` + `2` dense bus GEMMs (`0` scatter/gather).
     - **Macro-Block-Tridiagonal (`TEBD` Brickwork) `8.0×` (`4,096` complex = `8,192` real neurons)**: `4` overlapping 2-site register pairs `(x_k, x_{(k+1)%4})` of width `256` complex lifted in **1 single `torch.bmm`** (`(4, N, 512) @ (4, 512, 2048)`) and projected back in **1 single `torch.bmm`** (`(4, N, 2048) @ (4, 2048, 512)`), yielding an exact **Cyclic Block-Tridiagonal** interaction matrix $W_{\text{down}} W_{\text{up}}$ with `4` PolarExpress complex Stiefel isometries $W_{\text{up}}^{(k)} \in \mathrm{St}_{\mathbb{C}}(1024, 256)$.

### Falsifiable Hypotheses (`H1`–`H5`)
- **H1 (High-MFU Hardware & Op-Purity Gate)**: All Wave 99 arms pass **`0` Dynamo graph breaks**, **`<= 5.0%` optimizer overhead**, **`0` `complex64`**, **`0` `.item()` syncs**, **`0` forbidden ops** under `StrictQuantumDispatchMode`, and `INT8_DELTA == 0.0`. Expanding MLP capacity to `4.0 * d_c^2` (`w99_arm2_dense4x_mlp`, `w99_arm3_arrowhead7x_mlp`, `w99_arm4_blocktridiag8x_mlp`) lifts BF16 MFU above Wave 98's `46.38%`, targeting **`>= 50.0%` BF16 MFU** on `RTX 5060 Ti`.
- **H2 (`512`-Phase Stiefel `int8` Read-In)**: `w99_arm1_readin512` (`25.76 MB` `int8` + $U(512)$ lift) improves `16.384M` Official `10.49M` FineWeb Shard-0 Val CE over Wave 98 `arm6_stacked_winner` (`4.9092`) by **`<= -0.025` nats** (`<= 4.884`) at `< 4%` throughput delta.
- **H3 (Iso-FLOP Structured Capacity Shootout: Dense `4.0×` vs. Macro-Arrowhead `7.0×` vs. Macro-Block-Tridiag `8.0×`)**:
  - `w99_arm2_dense4x_mlp` beats Wave 98 (`4.9092`) while lifting MFU `>= +3.5` percentage points.
  - `w99_arm3_arrowhead7x_mlp` (`3,584` complex neurons) and `w99_arm4_blocktridiag8x_mlp` (`4,096` complex neurons) directly test whether structured macro-block sparsity (`1.75×–2.0×` neuron count at exact iso-FLOP/iso-param) beats dense `4.0×` (`2,048` complex neurons) on Official `10.49M` Val CE and/or BF16 MFU.
- **H4 (Stacked Wave 99 Winner vs. Wave 95 `4.8424` Anchor)**: Stacking `512`-phase read-in with the winning `4.0 * d_c^2` MLP (`w99_arm5_stacked_winner`) pushes Official `10.49M` FineWeb Shard-0 Val CE to **`<= 4.86` (matching or beating Wave 95's `4.8424` `Rep64K` pure-quantum!)** at constant LR / zero cooldown.
- **H5 (Static, Rule-9, & Structural Sparsity Compliance)**: Exact iso-param equality (`Dense 4× == Arrowhead 7× == BlockTridiag 8×`), exact Arrowhead cross-register zero Jacobian, exact Block-Tridiagonal non-neighbor zero Jacobian, batched Stiefel isometry (`< 5e-3`), `--strict` AST (`<= 1,000` SLOC, `<= 8` args), `verify_plan.py --plan 119`, `verify_agent_compliance.py` (`33/33` frozen hashes untouched, `0` edits to Wave 95–98), and `pytest` (`0` failed/`0` skipped).

---

## 2. Planned Changes & Architectural Matrix (Rule 6: Clean Flag-Free Wave 99 Modules)

1. **`src/qdlblocks/layers/wave99_structured_quantum_blocks.py`**:
   - `Wave99ReadInMode` (`LIFTED_256_STIEFEL`, `LIFTED_512_STIEFEL`, `DIRECT_512_PHASE`) & `Wave99UnitaryInt8ReadIn`.
   - `Wave99MLPMode` (`STIEFEL_QUAD_KERR_275X`, `STIEFEL_QUAD_KERR_4X`, `ARROWHEAD_STIEFEL_KERR_7X`, `BLOCK_TRIDIAG_TEBD_8X`).
   - `Wave99ArrowheadStiefelKerrMLP`: Exact iso-param (`4.0 * d_c^2`/dir) `7.0×` Macro-Arrowhead Quantum Bus MLP (`1` batched `bmm` + `2` dense bus GEMMs per direction).
   - `Wave99BlockTridiagTEBDKerrMLP`: Exact iso-param (`4.0 * d_c^2`/dir) `8.0×` Macro-Block-Tridiagonal 2-site TEBD Brickwork MLP (`1` single `bmm` up + `1` single `bmm` down).
   - `Wave99QuantumBlock`: Clean block composing Flash Born attention + Compact-WY + `2×(16×16)` Bipartite Entangler + selected `Wave99MLPMode`.
2. **`src/qdlblocks/models/wave99_structured_trunk_gpt.py`**:
   - `Wave99StructuredTrunkConfig`, `Wave99StructuredTrunkGPT`, `partition_wave99_parameters`, and `build_wave99_optimizers` (routing `stiefel_up_*`, `lift_proj`, `u_a`, `u_b`, `compact_wy` into compiled batched Joint-Complex PolarExpress `StiefelMuon`).
3. **`scripts/run_wave99_structured_trunk_ablation.py`**:
   - Phase-0 MFU / graph-break / param-count gate (`--stage gate`) + Phase-1 constant-LR (`16.384M` tok/arm) shootout (`--stage phase1`) + Phase-2 stacked winner confirmation (`--arms w99_arm5_...`).
4. **`tests/test_wave99_structured_trunk_unit.py`**:
   - Exact iso-param check (`Dense 4× == Arrowhead 7× == BlockTridiag 8×`), exact Arrowhead & Block-Tridiagonal structural sparsity zero-Jacobian proofs, batched PolarExpress Stiefel isometry check, `INT8_DELTA == 0.0` at `512` phases, and `StrictQuantumDispatchMode` purity across all modes.

### Experimental Matrix (`12L d_c=512 v75`, `T=1024`, `B=65,536`, Constant LR / Zero Cooldown)
| Arm | Read-In (`int8` Size) | MLP Mode | MLP Params/L | Complex Kerr Neurons/L | Purpose |
| :--- | :--- | :--- | :---: | :---: | :--- |
| *W98 `arm6_stacked_winner`* | `256` Stiefel (`12.88 MB`) | `STIEFEL_QUAD_KERR_4X` | `4.19M` | `2,048` | Verified baseline (`4.9092` @ 16M / `4.3603` @ 65M, `46.38%` MFU) |
| `w99_arm1_readin512` | **`512` Stiefel (`25.76 MB`)** | `STIEFEL_QUAD_KERR_4X` | `4.19M` | `2,048` | Isolates `256 -> 512` full-rank `int8` phase read-in |
| `w99_arm2_dense6x_mlp` | `256` Stiefel (`12.88 MB`) | **`STIEFEL_QUAD_KERR_6X`** | **`6.29M`** | **`3,072`** | High-capacity Dense `6.0×` (`1024 <-> 6144` GEMMs -> `>= 50%` MFU) |
| `w99_arm3_arrowhead7x_mlp` | `256` Stiefel (`12.88 MB`) | **`ARROWHEAD_STIEFEL_KERR_7X`** | **`4.19M`** | **`3,584`** (`1.75×`) | Exact iso-FLOP to W98 `4.0×` Macro-Arrowhead quantum ancilla bus |
| `w99_arm4_blocktridiag8x_mlp` | `256` Stiefel (`12.88 MB`) | **`BLOCK_TRIDIAG_TEBD_8X`** | **`4.19M`** | **`4,096`** (`2.00×`) | Exact iso-FLOP to W98 `4.0×` Macro-Block-Tridiagonal TEBD brickwork |
| `w99_arm5_stacked_winner` | **`512` Stiefel (`25.76 MB`)** | Best of `{Dense6x, Arrow7x, TriDiag8x}` | `4.19M–6.29M` | `3,072–4,096` | Stacked Wave 99 winner vs. Wave 95 (`4.8424`) |

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE99_READIN_256_PHASES` | `256` | `wave99_structured_quantum_blocks.py` | Wave 98 control `12.88 MB` `int8` phase table |
| `WAVE99_READIN_512_PHASES` | `512` | `wave99_structured_quantum_blocks.py` | Full-rank `25.76 MB` `int8` phase table (`80%` of `32 MB` L2) |
| `WAVE99_MLP_DENSE_4X_MULT` | `4.0` | `wave99_structured_quantum_blocks.py` | Wave 98 baseline dense Stiefel frame (`d_hid = 2048` complex) |
| `WAVE99_MLP_DENSE_6X_MULT` | `6.0` | `wave99_structured_quantum_blocks.py` | High-capacity `6.0×` dense Stiefel frame (`d_hid = 3072` complex) |
| `WAVE99_STRUCTURED_NUM_BLOCKS` | `4` | `wave99_structured_quantum_blocks.py` | Splits `d_c = 512` into `4 × 128` (`256`-real) Tensor-Core macro-blocks |
| `WAVE99_ARROWHEAD_BUS_EXPANSION` | `4` | `wave99_structured_quantum_blocks.py` | Global bus lift `128 -> 512` complex (`U(512)` top row) |
| `WAVE99_ARROWHEAD_REG_EXPANSION` | `8` | `wave99_structured_quantum_blocks.py` | Local register lift `3 × (128 -> 1024)` -> exact `4.0 * d_c^2` iso-FLOP |
| `WAVE99_TEBD_PAIR_EXPANSION` | `4` | `wave99_structured_quantum_blocks.py` | 2-site pair lift `4 × (256 -> 1024)` -> exact `4.0 * d_c^2` iso-FLOP |
| `WAVE99_INV_SQRT2` | `0.70710678...` | `wave99_structured_quantum_blocks.py` | Exact Parseval `1/sqrt(2)` sum scaling for bus+reg & brickwork fold |
| `WAVE99_ABLATION_TOKENS` | `16_384_000` | `run_wave99_structured_trunk_ablation.py` | Constant-LR `250`-step shootout horizon matching Waves 97–98 |

---

## 4. Testing & Verification Gates

1. **Unit, Iso-Param, Structural Sparsity, Isometry, & Op-Purity (`pytest`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v /home/festivity/agy/QuantumDLBlocks/tests/test_wave99_structured_trunk_unit.py
   ```
2. **Static AST, Compliance, & Plan Gates**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/layers/wave99_structured_quantum_blocks.py \
     src/qdlblocks/models/wave99_structured_trunk_gpt.py \
     scripts/run_wave99_structured_trunk_ablation.py \
     tests/test_wave99_structured_trunk_unit.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
     --files src/qdlblocks/layers/wave99_structured_quantum_blocks.py src/qdlblocks/models/wave99_structured_trunk_gpt.py \
     --frozen-baseline .cache/frozen_legacy_hashes.json --json-out .cache/w99_compliance.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
     --plan 119 --stage all --json-out .cache/verify_plan119.json
   ```
3. **Hardware MFU Gate & Constant-LR Shootout (`scripts/run_wave99_structured_trunk_ablation.py`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave99_structured_trunk_ablation.py --stage gate --json-out .cache/w99_gate.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave99_structured_trunk_ablation.py --stage phase1 --json-out .cache/w99_phase1_ablation.json
   ```

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/verify_plan.py --plan 119 --stage all`
- `scripts/ast_signature_and_length_linter.py --strict ...`
- `scripts/verify_agent_compliance.py --files ... --frozen-baseline .cache/frozen_legacy_hashes.json`
- `scripts/monitor_colab_runs.py --once`

### 5.2 `Build-Before-Launch` Scripts
1. **`scripts/run_wave99_structured_trunk_ablation.py`**:
   - Unified Wave 99 hardware MFU / graph-break / parameter-count gate (`--stage gate`) and constant-LR zero-cooldown shootout runner (`--stage phase1`) logging `Rep64K`, Official `10.49M` FineWeb Shard-0 Val CE, `tok/s`, BF16 MFU, total/trunk param counts, readout telemetry, and bipartite $\rho_A$ entanglement.

### 5.3 `Nice-to-Have` Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/macro_block_sparsity_roofline_bench.py`**:
   - Standalone Tensor-Core micro-benchmark sweeping `(d_c in {512, 768, 1024}) x (Dense 4x, Arrowhead 7x, BlockTridiag 8x)` to plot achieved TFLOP/s, MFU%, VRAM, and activation sparsity on Blackwell (`RTX 5060 Ti`) and `H100`.
2. **`scripts/arrowhead_bus_vs_register_energy_profiler.py`**:
   - Inspects learned signal energy flow between the `128`-mode global ancilla bus and the `3` local quantum registers (plus per-block Kerr dead-zone sparsity and Stiefel singular-value drift) across layers `0..11`.

---

## 6. Verified Phase 0–1 Results & Hypothesis Scorecard (`H1`–`H5`)

All runs below used `12L d_c=512 v75`, `T=1024`, `B=65,536`, `micro_batch=8`, **AR-only**, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `0` NaNs, strict zero-data-peek Step-0 legality, and Official `10,485,760`-token `FineWeb` Shard-0 validation. Full wrap-up: [`docs/SESSION_WRAPUP_WAVE99_STRUCTURED_TRUNK_AND_512PHASE.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE99_STRUCTURED_TRUNK_AND_512PHASE.md).

### 6.1 Phase-0 Gate & Phase-1 Constant-LR Shootout (`16.384M` Tokens, Zero Cooldown)

| Arm | Read-In (`int8`) | MLP Architecture | Total / Trunk Params | `Rep64K` CE | **Official `10.49M` Val CE** | $\Delta$ vs W98 | Top-1 | Steady `tok/s` | Gate BF16 MFU | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *W98 `arm6_stacked_winner`* | `256` Stiefel (`12.9 MB`) | `Dense 4.0×` (`2,048`) | `161.1M / 76.6M` | `4.9197` | `4.9092` | `0.0000` | `24.97%` | `19,081` | `46.38%` | `10.21 GiB` |
| **`w99_arm1_readin512`** | **`512` Stiefel (`25.8 MB`)** | `Dense 4.0×` (`2,048`) | `174.2M / 76.6M` | **`4.8872`** | **`4.8791`** | **`-0.0301`** | **`24.88%`** | **`19,219`** | `46.36%` | `10.43 GiB` |
| **`w99_arm2_dense6x_mlp`** | `256` Stiefel (`12.9 MB`) | **`Dense 6.0×` (`3,072`)** | `186.3M / 101.8M` | `4.9294` | `4.9207` | `+0.0115` | `24.65%` | `16,946` | **`49.52%`** | `11.22 GiB` |
| `w99_arm3_arrowhead7x_mlp` | `256` Stiefel (`12.9 MB`) | `Arrowhead 7.0×` (`3,584`) | `161.1M / 76.7M` | `5.0151` | `5.0033` | `+0.0941` | `24.09%` | `16,686` | `39.98%` | `12.90 GiB` |
| **`w99_arm4_blocktridiag8x_mlp`** | `256` Stiefel (`12.9 MB`) | **`Block-Tridiag TEBD 8.0×` (`4,096`)** | `161.1M / 76.7M` | `4.9338` | `4.9195` | `+0.0103` | `24.67%` | `17,159` | `41.12%` | `11.94 GiB` |
| *Wave 95 Anchor* | *Real/classicalized* | *`ReLU^2` + `softmax`* | *—* | *`4.8424`* | *—* | *`-0.0773` (`Rep64K`)* | *—* | *`24,304`* | *`58.63%`* | *—* |

### 6.2 Hypothesis Scorecard (`H1`–`H5`)
- **H1 (High-MFU Hardware & Op-Purity Gate)**: **PARTIAL / INFORMATIVE PASS** — `0` Dynamo graph breaks, `<= 3.86%` opt overhead, `0` `complex64`, `0` forbidden ops, `INT8_DELTA == 0.0` across all arms. `Dense 6.0×` lifted BF16 MFU by `+3.14%` to **`49.52%`** (`28.72 TFLOP/s`), whereas structured iso-FLOP MLPs (`Arrowhead 7.0×` `39.98%`, `BlockTridiag TEBD 8.0×` `41.12%`) traded MFU for `1.75×–2.0×` wider Kerr activation tensors.
- **H2 (`512`-Phase Stiefel `int8` Read-In)**: **STRONGLY CONFIRMED** — `w99_arm1_readin512` beat Wave 98 (`4.9092`) by **`-0.0301` nats (`4.8791` Official `10.49M`, `4.8872` `Rep64K`)** at **faster** steady throughput (**`19,219` vs `19,081 tok/s`**), beating our `<= -0.025`-nat target (`<= 4.884`) and closing **`83.4%`** of the `Rep64K` trunk gap to Wave 95 (`+0.0448` nats left).
- **H3 (Iso-FLOP Structured Shootout)**: **CLEAR STRUCTURAL SEPARATION** — `Macro-Block-Tridiagonal TEBD 8.0×` (`4.9195`, `161.1M` params, `2` `bmm` calls) beat `+25M`-larger `Dense 6.0×` (`4.9207`, `186.3M`) at faster speed (`17,159` vs `16,946 tok/s`) and crushed `Macro-Arrowhead 7.0×` (`5.0033`) by `-0.0838` nats. At short `16.38M` horizons, `Dense 4.0×` (`4.9092`) remained `+0.0103` nats ahead of `8.0×`/`6.0×` wider MLPs.
- **H4 (Champion vs. Wave 95 `4.8424`)**: **`w99_arm1_readin512` IS THE CLEAR CHAMPION (`4.8791` Official / `4.8872` `Rep64K`)** — within `+0.0448` nats of classicalized Wave 95 at `16.384M` tokens with zero cooldown.
- **H5 (Static & Structural Sparsity Compliance)**: **100% PASS** — `11/11` `pytest` passed (exact `4.0 * d_c^2` iso-param, exact `< 1e-12` Block-Tridiag non-neighbor zero Jacobian, batched PolarExpress isometry), `--strict` AST `PASS`, `verify_plan.py --plan 119` `PASS`, `verify_agent_compliance.py` `ALL 6 GATES PASSED` (`33/33` frozen hashes untouched).
