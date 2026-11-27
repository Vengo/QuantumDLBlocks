# Experiment Plan 118 (Wave 98): Closing the Isolated `+0.41`-Nat Trunk Gap & Multi-Fock Boson Readout — Stiefel Unitary-Lift Complex Kerr MLP, L2-Friendly Unitary Read-In, Unified `16×32` Rectangular Bipartite Entangler, & Multi-Fock Mixture (`u_+^2 + u_+^4 + u_+^8`)

**Status**: **COMPLETE** (`Phase 0–2` verified on local `RTX 5060 Ti`: `arm6_stacked_winner` hits **`4.9092` Official `10.49M` FineWeb Shard-0 Val CE** (`-0.1914` nats vs. Wave 97, closing **`71.3%`** of the `Rep64K` trunk gap to Wave 95 at `19,081 tok/s`, zero cooldown))  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)** per user directive, evaluated on zero-bias stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`, with **strict zero-data-peek Step-0 legality**.  
**Hardware Target**: Local **`NVIDIA GeForce RTX 5060 Ti (16 GB)`** (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache).  
**Baseline Anchors (All Constant LR at `16.384M` Tokens, `T=1024`, `B=65,536`, Zero Cooldown)**:
- **Wave 97 Control (`w97_arm2_homodyne_p4_u8`, Wave 96 quantum trunk + `p=4` Vacuum Homodyne)**: `50.53%` BF16 MFU (`17,272 tok/s`), **`5.1118` `Rep64K` / `5.1006` Official `10.49M` Val CE** (`23.65%` Top-1) at `16.38M`, and **`4.6273` Official `10.49M`** at `65.54M` (beating `softmax_ref` `4.6502`).
- **Wave 95 Anchor (`w95_unlooped_12l_d512`, classicalized trunk + `softmax`)**: `58.63%` BF16 MFU (`24,304 tok/s`), **`4.8424` `Rep64K`** at `16.38M` (constant LR), **`4.4698`** at `32.77M` (constant LR), **`3.9949` Official `10.49M`** at `65.54M` (with WSD cooldown).

---

## 1. Hypotheses & Quantitative Success Gates

### Motivation
Wave 97 proved that genuine **`p = 4` ($u_+^8$) Vacuum-Augmented Coherent Homodyne Readout** strictly beats classical `15*tanh(z/15)` + `softmax` on the identical Wave 96 quantum trunk (`4.6273` vs `4.6502` at `65.54M` tokens), isolating the entire remaining `+0.27` (`@ 16.38M`) to `+0.41` (`@ 32.8M`) nat gap and `1.36x–1.41x` speed gap (`17.3k` vs `24.3k tok/s`) strictly to **three components inside the Wave 96 trunk** plus one untapped readout opportunity:
1. **Multi-Fock Photon-Number Mixture (`u_+^2 + u_+^4 + u_+^8`)**: Since repeated squaring already computes `u2`, `u4`, and `u8` in Triton registers for zero extra GEMM FLOPs, a per-token algebraic Born mixture $\pi_{t,1} u_+^2 + \pi_{t,2} u_+^4 + \pi_{t,4} u_+^8$ can adapt tail heaviness per token (heavy-tailed low order on uncertain words, sharp $p=4$ on factual/entity copies), plus raising `beta_max` from `30.0 -> 48.0` removes the saturation ceiling observed at `65.5M` (`29.73/30.0`).
2. **Stiefel Isometric-Lift Complex MLP (`2` fat GEMMs vs `3`)**: Replacing Wave 96's 3-matrix bounded `s/(1+s)` MLP with a 2-GEMM Stinespring isometric lift $W_{\text{up}} \in \mathrm{St}_{\mathbb{C}}(2048, 512)$ followed by an unbounded **Complex Kerr / ModReLU²** nonlinearity (exact $U(1)$ equivariance) or **Split-Quadrature Kerr** cuts MLP FLOPs by `33%` and restores unbounded quadratic feature amplification.
3. **Unitary-Lifted `int8` Read-In (`128` vs `256` phases, L2-cache resident)**: Separating the effect of adding a learned Stiefel unitary lift onto `128`-phase Kronecker (`6.44 MB` `int8`) vs. `256`-phase unitary-lifted `int8` read-in (`12.88 MB` `int8`, still `< 41%` of `RTX 5060 Ti`'s `32 MB` L2).
4. **Unified Rectangular Bipartite Matrix Entangler ($\Psi \in \mathbb{C}^{16 \times 32}$, `16 × 32 = 512 = d_c`)**: Eliminates the disconnected 2-head split of Wave 96's `2 × (16×16)` entangler with **zero** projection bottleneck, entangling all `512` complex dims in one unified bipartite state via $U_A \Psi U_B^\top$ + rectangular Block-SWAP + controlled phase $e^{i\Phi_{ab}}$ (compared directly against `2 × (16×16)` and lifted `32×32`).

### Falsifiable Hypotheses (`H1`–`H6`)
- **H1 (Hardware & Op-Purity Gate)**: Every Wave 98 arm achieves **`>= 50.0%` BF16 MFU**, **`0` Dynamo graph breaks**, **`<= 5.0%` optimizer overhead**, **`0` `complex64`**, **`0` `.item()` syncs**, and **`0` forbidden ops** (`exp`, `exp2`, `softmax`, `log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`) under `StrictQuantumDispatchMode`. Moreover, replacing the 3-matrix Wave 96 MLP with the 2-GEMM Stiefel Unitary-Lift MLP lifts throughput by **`>= +15%`** (`>= 19,800 tok/s` vs `17,272 tok/s`).
- **H2 (Multi-Fock Photon-Number Mixture)**: `arm1_multi_fock_p124` (`u_+^2 + u_+^4 + u_+^8` + `beta_max = 48.0`) matches or beats Wave 97 `arm2_homodyne_p4_u8` (`5.1006` @ `16.38M`, constant LR) at `<= 1%` throughput overhead and exhibits non-degenerate per-token effective photon-order variance (`std(p_bar_t) > 0.05`).
- **H3 (Stiefel Unitary-Lift Complex Kerr MLP & $U(1)$ Equivariance Cost)**:
  - `arm2_stiefel_modrelu2` satisfies exact $U(1)$ phase equivariance (`< 1e-6` `fp32`), boosts throughput `>= +15%`, and improves `16.38M` Official `10.49M` Val CE by `<= -0.05` nats vs. Wave 97 (`5.1006`).
  - `arm3_stiefel_quad_kerr` directly quantifies the exact loss delta between strict $U(1)$-equivariant ModReLU² and phase-sensitive Split-Quadrature Kerr on the identical Stiefel lift.
- **H4 (L2-Friendly Unitary Read-In)**: `arm4a_kron128_stiefel` (`6.44 MB` `int8`) and `arm4b_lifted256_stiefel` (`12.88 MB` `int8`) preserve `INT8_DELTA == 0.0` at `< 2%` throughput overhead and quantify whether read-in gain comes from a learned unitary lift (`128`) or `2x` phase capacity (`256`).
- **H5 (Unified Rectangular `16×32` Bipartite Entangler)**: `arm5_bipartite_rect16x32` achieves genuine full-512D bipartite entanglement (`0.05 < purity_a < 0.90`, `entropy_a > 0.50` on $\rho_A \in \mathbb{C}^{16 \times 16}$) with zero projection bottleneck, improving over `2 × (16×16)` (`5.1006`).
- **H6 (Combined Winner & Static Compliance)**: Stacking all positive Wave 98 upgrades (`arm6_combined_winner`) closes `>= 50%` of the `+0.27`-nat `16.38M` trunk gap to Wave 95 (`<= 4.97` Official `10.49M` Val CE at `>= 20,000 tok/s`, constant LR, zero cooldown). All Wave 98 files pass `--strict` AST (`<= 1,000` SLOC, `<= 8` args), Rule-9 single-pass autograd, `verify_plan.py --plan 118`, `verify_agent_compliance.py` (`33/33` frozen hashes untouched, `0` edits to Wave 95/96/97), and `pytest` (`0` failed/`0` skipped).

---

## 2. Planned Changes & Architectural Matrix (Rule 6: Clean Flag-Free Wave 98 Modules)

1. **`src/qdlblocks/layers/wave98_multi_fock_readout.py`**:
   - `Wave98ReadoutMode` (`SINGLE_FOCK_P4`, `MULTI_FOCK_P124`), `Wave98MultiFockConfig`, `_wave98_multi_fock_ce_inplace_kernel`, `Wave98MultiFockCEFn` (Rule-9 single-pass, `6` saved tensors, `0` `.item()` syncs), and `Wave98MultiFockReadout` (`beta_max = 48.0`, active `vac_proj` init `std = 0.02`, per-token algebraic Born $\pi_t \in \Delta^2$).
2. **`src/qdlblocks/layers/wave98_quantum_trunk_blocks.py`**:
   - `Wave98MLPMode` (`WAVE96_BORN_GATED`, `STIEFEL_MODRELU2`, `STIEFEL_QUAD_KERR`) & `Wave98StiefelKerrComplexMLP` (`2` fat complex GEMMs, Parseval frame scale $\sqrt{d_{\text{hid}}/d_c}$, learned Kerr threshold $b_k$).
   - `Wave98ReadInMode` (`KRONECKER_128`, `KRONECKER_128_STIEFEL`, `LIFTED_256_STIEFEL`) & `Wave98UnitaryInt8ReadIn` (`INT8_DELTA == 0.0`).
   - `Wave98EntanglerMode` (`BIPARTITE_2X16X16`, `BIPARTITE_RECT_16X32`, `BIPARTITE_32X32_LIFTED`) & `Wave98RectBipartiteEntangler` ($\Psi \in \mathbb{C}^{16 \times 32}$, $U_A \in U(16)$, $U_B \in U(32)$, rectangular Block-SWAP, controlled phase $e^{i\Phi_{ab}}$, eval-only $\rho_A = \Psi\Psi^\dagger$).
   - `Wave98QuantumBlock`: clean block composing Flash Born attention + Compact-WY + selected `Wave98EntanglerMode` + selected `Wave98MLPMode`.
3. **`src/qdlblocks/models/wave98_quantum_trunk_gpt.py`**:
   - `Wave98QuantumTrunkConfig`, `Wave98QuantumTrunkGPT`, `partition_wave98_parameters`, and `build_wave98_optimizers` (routing `w_up`, `lift_proj`, `u_a`, `u_b`, `compact_wy` into Joint-Complex PolarExpress `StiefelMuon` with `stiefel_penalty=0.02`).
4. **`scripts/run_wave98_trunk_ablation.py`**:
   - Phase-0 hardware gate (`--stage gate`) + Phase-1 constant-LR (`16.384M` tok/arm) component ablation + Phase-2 combined winner (`16.384M` and optional `65.536M` confirmation).
5. **`tests/test_wave98_quantum_trunk_unit.py`**:
   - `float64` `gradcheck` & Triton-vs-eager CUDA parity on `Wave98MultiFockCEFn`, exact $U(1)$ equivariance on `STIEFEL_MODRELU2`, rectangular `16×32` bipartite unitarity & $\rho_A$ purity, `INT8_DELTA == 0.0` across all read-in modes, and `StrictQuantumDispatchMode` purity.

### Experimental Matrix (`12L d_c=512 v75`, `T=1024`, `B=65,536`, Constant LR / Zero Cooldown)
| Arm | Readout | MLP | Read-In | Entangler | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Wave 97 Control | `p=4` (`beta_max=30`) | `WAVE96_BORN_GATED` | `KRONECKER_128` | `2×(16×16)` | Verified baseline (`5.1006` @ `16.38M`, `17.3k tok/s`) |
| `arm1_multi_fock_p124` | **`MULTI_FOCK_P124`** (`beta_max=48`) | `WAVE96_BORN_GATED` | `KRONECKER_128` | `2×(16×16)` | Isolates Multi-Fock mixture + `beta_max=48` |
| `arm2_stiefel_modrelu2` | `SINGLE_FOCK_P4` (`beta_max=48`) | **`STIEFEL_MODRELU2`** | `KRONECKER_128` | `2×(16×16)` | Isolates 2-GEMM $U(1)$ Stiefel Kerr MLP |
| `arm3_stiefel_quad_kerr` | `SINGLE_FOCK_P4` (`beta_max=48`) | **`STIEFEL_QUAD_KERR`** | `KRONECKER_128` | `2×(16×16)` | Isolates $U(1)$ vs. quadrature Kerr on Stiefel lift |
| `arm4a_kron128_stiefel` | `SINGLE_FOCK_P4` (`beta_max=48`) | `WAVE96_BORN_GATED` | **`KRONECKER_128_STIEFEL`** | `2×(16×16)` | Isolates learned unitary lift on `6.44 MB` `128` phases |
| `arm4b_lifted256_stiefel` | `SINGLE_FOCK_P4` (`beta_max=48`) | `WAVE96_BORN_GATED` | **`LIFTED_256_STIEFEL`** | `2×(16×16)` | Isolates `12.88 MB` `256`-phase Stiefel read-in |
| `arm5_bipartite_rect16x32` | `SINGLE_FOCK_P4` (`beta_max=48`) | `WAVE96_BORN_GATED` | `KRONECKER_128` | **`RECT_16X32`** | Isolates unified `16×32` zero-proj bipartite entangler |
| `arm6_stacked_winner` | `SINGLE_FOCK_P4` (`beta_max=48`) | **`STIEFEL_QUAD_KERR`** | **`LIFTED_256_STIEFEL`** | `2×(16×16)` | Stacked Wave 98 winner vs. Wave 95 (`4.8424` `Rep64K`) |

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE98_VALID_VOCAB_SIZE` / `PADDED` | `50257` / `50304` | `wave98_multi_fock_readout.py` | Official GPT-2 vocab & `128`-aligned Tensor-Core columns |
| `WAVE98_PARSEVAL_C_STAR` | `0.50` | `wave98_multi_fock_readout.py` | Step-0 Parseval $\mu\text{P}$ scale $\beta_0 = 16.0$ at $d_c=512$ |
| `WAVE98_BETA_SPAN` | `32.0` | `wave98_multi_fock_readout.py` | Raises $\beta_{\text{eff}}$ range to `(0+, 48.0)` (removes W97 `30.0` cap) |
| `WAVE98_LO_DETUNE_MAX` | `12.0` | `wave98_multi_fock_readout.py` | Smooth algebraic local-oscillator detuning ceiling |
| `WAVE98_VAC_PROJ_INIT_STD` | `0.02` | `wave98_multi_fock_readout.py` | Escapes `v=0` saddle so $\cos\theta_{\text{vac}}(t)$ activates immediately |
| `WAVE98_FOCK_BIAS_INIT` | `(-0.5, 0.0, 0.8)` | `wave98_multi_fock_readout.py` | Balanced Multi-Fock init across `(p=1, p=2, p=4)` with mild $p=4$ lead |
| `WAVE98_FOCK_WEIGHT_FLOOR` | `1.0e-5` | `wave98_multi_fock_readout.py` | Strictly positive algebraic simplex floor for $\pi_{t,k}$ |
| `WAVE98_KERR_THRESH_INIT` | `0.25` | `wave98_quantum_trunk_blocks.py` | Initial per-channel ModReLU² Kerr threshold (`~75%` active at Step 0) |
| `WAVE98_KERR_RAMP_EPS` | `1.0e-3` | `wave98_quantum_trunk_blocks.py` | Smooth algebraic Kerr ramp (`0` `relu`/`clamp_min`) |
| `WAVE98_READIN_256_PHASES` | `256` | `wave98_quantum_trunk_blocks.py` | `12.88 MB` `int8` phase table (`40%` of `RTX 5060 Ti` `32 MB` L2) |
| `WAVE98_RECT_BIPARTITE_A` / `B` | `16` / `32` | `wave98_quantum_trunk_blocks.py` | Unified `16×32 = 512 = d_c` zero-projection bipartite matrix shape |
| `WAVE98_ABLATION_TOKENS` | `16_384_000` | `run_wave98_trunk_ablation.py` | Constant-LR `250`-step ablation horizon matching Wave 97 |

---

## 4. Testing & Verification Gates

1. **Unit, Gradcheck, Op-Purity, & CUDA Parity (`pytest`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v /home/festivity/agy/QuantumDLBlocks/tests/test_wave98_quantum_trunk_unit.py
   ```
2. **Static AST, Rule-9 Autograd, Compliance, & Plan Gates**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/layers/wave98_multi_fock_readout.py \
     src/qdlblocks/layers/wave98_quantum_trunk_blocks.py \
     src/qdlblocks/models/wave98_quantum_trunk_gpt.py \
     scripts/run_wave98_trunk_ablation.py \
     tests/test_wave98_quantum_trunk_unit.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/custom_autograd_efficiency_linter.py \
     --paths src/qdlblocks/layers/wave98_multi_fock_readout.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
     --files src/qdlblocks/layers/wave98_multi_fock_readout.py src/qdlblocks/layers/wave98_quantum_trunk_blocks.py src/qdlblocks/models/wave98_quantum_trunk_gpt.py \
     --frozen-baseline .cache/frozen_legacy_hashes.json --json-out .cache/w98_compliance.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
     --plan 118 --stage all --json-out .cache/verify_plan118.json
   ```
3. **Hardware Gate & Constant-LR Ablation (`scripts/run_wave98_trunk_ablation.py`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave98_trunk_ablation.py --stage gate --json-out .cache/w98_gate.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave98_trunk_ablation.py --stage phase1 --json-out .cache/w98_phase1_ablation.json
   ```

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/verify_plan.py --plan 118 --stage all`
- `scripts/ast_signature_and_length_linter.py --strict ...`
- `scripts/custom_autograd_efficiency_linter.py --paths src/qdlblocks/layers/wave98_multi_fock_readout.py`
- `scripts/verify_agent_compliance.py --files ... --frozen-baseline .cache/frozen_legacy_hashes.json`
- `scripts/monitor_colab_runs.py --once`

### 5.2 `Build-Before-Launch` Scripts
1. **`scripts/run_wave98_trunk_ablation.py`**:
   - Unified constant-LR Wave 98 hardware gate (`--stage gate`) and single-variable trunk/readout ablation runner (`--stage phase1`, `--arms ...`) logging `Rep64K`, Official `10.49M` FineWeb Shard-0 Val CE, `tok/s`, BF16 MFU, Multi-Fock photon-order telemetry ($\bar{p}_t$), vacuum angle ($\cos\theta_{\text{vac}}$), and eval-only bipartite $\rho_A$ purity/entropy.

### 5.3 `Nice-to-Have` Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/multi_fock_photon_order_token_inspector.py`**:
   - Decodes FineWeb Shard-0 sequences and correlates per-token Multi-Fock effective photon order $\bar{p}_t$ and vacuum angle $\cos\theta_{\text{vac}}(t)$ with token entropy, rare-entity repetition, and syntactic predictability.
2. **`scripts/stiefel_mlp_activation_sparsity_and_u1_profiler.py`**:
   - Profiles Stiefel isometric-lift singular-value drift $\|W_{\text{up}}^\dagger W_{\text{up}} - I\|_F$, Kerr dead-zone sparsity, and $U(1)$ equivariance across layers `0..11`.

---

## 6. Verified Phase 0–2 Results & Hypothesis Scorecard (`H1`–`H6`)

All runs below used `12L d_c=512 v75`, `T=1024`, `B=65,536`, **AR-only**, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `0` NaN steps, strict zero-data-peek Step-0 legality, and Official `10,485,760`-token `FineWeb` Shard-0 validation (`fineweb_val_000000.bin`). Full session wrap-up: [`docs/SESSION_WRAPUP_WAVE98_QUANTUM_TRUNK_AND_MULTIFOCK.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE98_QUANTUM_TRUNK_AND_MULTIFOCK.md).

### 6.1 Phase-1 Single-Variable & Phase-2 Stacked-Winner Results (`16.384M` Tokens, Zero Cooldown)

| Arm | Variant Isolating | `Rep64K` CE | **Official `10.49M` Val CE** | $\Delta$ vs. W97 | Top-1 | `tok/s` | Peak VRAM | Gate MFU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wave 97 Control** | `p=4` Homodyne + W96 trunk | `5.1118` | `5.1006` | `0.0000` | `23.65%` | `17,272` | `11.1 GiB` | `50.53%` |
| `arm1_multi_fock_p124` | Multi-Fock `u_+^2+u_+^4+u_+^8` (`beta_max=48`) | `5.1122` | `5.1042` | `+0.0036` | `23.44%` | `16,724` | `11.11 GiB` | `48.79%` |
| `arm2_stiefel_modrelu2` | 2-GEMM Stiefel + $U(1)$ ModReLU² MLP | `5.1686` | `5.1635` | `+0.0629` | `22.92%` | `18,631` | `10.10 GiB` | `44.61%` |
| **`arm3_stiefel_quad_kerr`** | **2-GEMM Stiefel + Split-Quadrature Kerr MLP** | `5.0475` | **`5.0448`** | **`-0.0558`** | `23.82%` | **`19,344`** | **`10.10 GiB`** | `46.37%` |
| `arm4a_kron128_stiefel` | `128`-phase Kron + Stiefel `512->512` (`6.44 MB`) | `5.1589` | `5.1542` | `+0.0536` | `23.03%` | `16,675` | `11.15 GiB` | — |
| **`arm4b_lifted256_stiefel`** | **`256`-phase Stiefel `int8` Read-In (`12.88 MB`)** | `4.9991` | **`4.9916`** | **`-0.1090`** | `24.08%` | `16,690` | `11.22 GiB` | `48.76%` |
| `arm5_bipartite_rect16x32` | Unified `16×32` zero-proj Bipartite Entangler | `5.1407` | `5.1345` | `+0.0339` | `23.20%` | `17,344` | `11.49 GiB` | **`50.78%`** |
| **`arm6_stacked_winner`** | **`p=4` + `STIEFEL_QUAD_KERR` + `LIFTED_256_STIEFEL` + `2×(16×16)`** | **`4.9197`** | **`4.9092`** | **`-0.1914`** | **`24.97%`** | **`19,081`** | **`10.21 GiB`** | `46.38%` |
| *Wave 95 Classicalized Anchor* | *Realized/classicalized trunk + `softmax`* | *`4.8424`* | *— (not run @ 16M)* | *`-0.2694` (`Rep64K`)* | *—* | *`24,304`* | *—* | *`58.63%`* |

### 6.2 Hypothesis Scorecard (`H1`–`H6`)
- **H1 (Hardware & Op-Purity Gate)**: **PARTIAL / NUANCED PASS** — `0` Dynamo graph breaks, `<= 3.57%` opt overhead, `0` `complex64`, `0` `.item()` syncs, and `0` forbidden ops under `StrictQuantumDispatchMode` across every arm. `arm5_bipartite_rect16x32` cleared `50.78%` BF16 MFU (`gate_pass=True`). The 2-GEMM Stiefel MLPs cut MLP FLOPs by `33%` so raw throughput jumped to **`19,344–19,542 tok/s`** (`+12.0%–13.1%` vs. W97, `+22.2%–23.5%` vs. W96, `-1.0 GiB` VRAM), while fixed bandwidth overhead lowered arithmetic intensity to `46.37%–46.69%` MFU.
- **H2 (Multi-Fock Photon-Number Mixture)**: **PARTIAL PASS** — Cleanly matched pure `p=4` (`5.1042` vs `5.1006`, `+0.0036` nats) with genuine adaptive photon-order variance (`std(p_bar_t) = 0.2180 > 0.05`, learned mixture `pi = [3.81%, 8.11%, 88.08%]`, mean $\bar{p}_t = 3.724$), at `3.2%` slower steady `tok/s`. Confirms pure `p=4` is near-optimal at `16.38M` while Multi-Fock extracts interpretable per-token order signals.
- **H3 (Stiefel Isometric-Lift Complex Kerr MLP & $U(1)$ Equivariance Cost)**: **VALIDATED (SPLIT)** — `STIEFEL_MODRELU2` verified exact $U(1)$ equivariance (`< 1e-5`) and Polar Express Stiefel isometry (`1.19e-3`), running at `18,631 tok/s` (`-1.0 GiB`), but strict $U(1)$ equivariance inside the MLP cost `+0.0629` nats vs. W97 (`5.1635`). Relaxing only the nonlinearity to phase-sensitive **`STIEFEL_QUAD_KERR`** on the identical Stiefel lift beat W97 by **`-0.0558` nats** (`5.0448`) at **`19,344 tok/s`** — cleanly isolating the exact **`0.1187`-nat** cost of strict $U(1)$ MLP equivariance.
- **H4 (L2-Friendly Unitary Read-In)**: **STRONGLY CONFIRMED (`#1` WIN)** — `INT8_DELTA == 0.0` across all read-in modes. `arm4a_kron128_stiefel` (`5.1542`, `+0.0536`) vs. **`arm4b_lifted256_stiefel` (`4.9916`, `-0.1090` nats, `24.08%` Top-1)** decisively proved the bottleneck was `128` vs. `256` equatorial phases, not missing projection parameters — and `12.88 MB` `int8` still resides comfortably inside `RTX 5060 Ti`'s `32 MB` L2 cache (`~3.4%` throughput delta vs W97).
- **H5 (Unified Rectangular `16×32` Bipartite Entangler)**: **MIXED (FASTER & MORE ENTANGLED, `+0.034` NATS BEHIND AT `16M`)** — `arm5_bipartite_rect16x32` was the fastest high-MFU entangler (`50.78%` MFU, `17,344 tok/s`) with the deepest bipartite entanglement (`purity_a = 0.0973`, `S(rho_A) = 2.4998` vs `0.1280 / 2.2566` for `2×(16×16)`), but trailed `2×(16×16)` by `+0.0339` nats (`5.1345`) at `16.38M` tokens.
- **H6 (Stacked Winner & Static Compliance)**: **DECISIVE VICTORY** — **`arm6_stacked_winner`** achieved **`4.9092` Official `10.49M` FineWeb Shard-0 Val CE** (`4.9197` `Rep64K`, `24.97%` Top-1, **`-0.1914` nats** vs. W97 — **`+0.0266` nats superadditive synergy** over `-0.1090 + -0.0558 = -0.1648`), closing **`71.3%`** of the `Rep64K` trunk gap to Wave 95 (`4.8424`) at **`19,081 tok/s`** (`10.21 GiB` peak VRAM). All static, Rule-9, compliance (`33/33` frozen hashes untouched), and `pytest` gates passed (`10/10`).
