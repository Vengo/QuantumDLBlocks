# Session Wrap-Up — Wave 98 (`EXPERIMENT_PLAN_118.md`): Closing `71.3%` of the Isolated Quantum Trunk Gap with Stiefel-Lift Kerr MLP, `256`-Phase L2-Resident `int8` Read-In, Multi-Fock Readout, & Rectangular Bipartite Entanglement

**Date**: 2026-11-26  
**Hardware**: Local `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache)  
**Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `16,384,000` tokens/arm (`250` steps at `B = 65,536`, `T = 1024`), strict zero-data-peek Step-0 legality, certified on stratified `Rep64K` and the **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`).  
**Plan**: [`EXPERIMENT_PLAN_118.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_118.md) (**COMPLETE — DECISIVE TRUNK WIN**)

---

## 1. Executive Summary

Wave 97 proved that our **`p = 4` ($u_+^8$) Vacuum-Augmented Coherent Homodyne Readout** strictly beats classical `15*tanh(z/15)` + `softmax` on the identical Wave 96 quantum trunk (`4.6273` vs `4.6502` Official `10.49M` Val CE at `65.54M` tokens), isolating the entire remaining `+0.27`-nat (`@ 16.38M`) gap to classicalized Wave 95 (`4.8424` `Rep64K`) strictly inside the Wave 96 trunk.

In **Wave 98 (`Wave98QuantumTrunkGPT`)**, we systematically ablated four clean, flag-free quantum upgrades (`arm1`–`arm5`) under identical constant-LR zero-cooldown training, then stacked the verified winners (`arm6_stacked_winner`):

1. **Stacked Winner (`arm6_stacked_winner`) Crushes Wave 97 by `-0.1914` Nats (`+0.0266` Superadditive Synergy)**:
   - Combining **`p = 4` Vacuum Homodyne (`beta_max = 48.0`)** + **2-GEMM Stiefel Isometric-Lift Split-Quadrature Kerr MLP (`STIEFEL_QUAD_KERR`)** + **`256`-phase Stiefel-lifted `int8` Read-In (`LIFTED_256_STIEFEL`, `12.88 MB` L2-resident)** + **`2×(16×16)` Bipartite Matrix Entangler** achieves **`4.9092` Official `10.49M` FineWeb Shard-0 Val CE** (`4.9197` `Rep64K`, **`24.97%` Top-1**, `PPL = 135.53`) at `16.384M` tokens with zero cooldown.
   - That closes **`71.3%`** of the `Rep64K` gap from Wave 97 (`5.1118`) to classicalized Wave 95 (`4.8424`), leaving only **`+0.0773` nats** while staying **100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`-free** and **`0` `complex64`**.
   - Simultaneously, wall-clock training throughput climbs to **`19,081 tok/s`** (`+10.5%` faster than Wave 97 `17,272 tok/s`, `+20.6%` faster than Wave 96 `15,826 tok/s`) and peak VRAM drops by `~1.0 GiB` to **`10.21 GiB`**.

2. **Clean Single-Variable Scientific Attribution**:
   - **#1 Quality Win (`-0.1090` nats)**: **`LIFTED_256_STIEFEL`** (`4.9916` vs `5.1006`). Contrasting `arm4a_kron128_stiefel` (`5.1542`, `+0.0536`) against `arm4b_lifted256_stiefel` (`4.9916`, `-0.1090`) proved the read-in bottleneck was **`128` vs `256` equatorial phases**, not missing linear projection capacity — and `12.88 MB` of `int8` phases still fits easily inside the `RTX 5060 Ti`'s `32 MB` L2 cache (`INT8_DELTA == 0.0`).
   - **#2 Quality + Speed Win (`-0.0558` nats AND `+12.0%` faster `19,344 tok/s`, `-1.0 GiB` VRAM)**: **`STIEFEL_QUAD_KERR`** (`5.0448` vs `5.1006`). Directly contrasting `STIEFEL_MODRELU2` (`5.1635`) against `STIEFEL_QUAD_KERR` (`5.0448`) on the exact same 2-GEMM PolarExpress Stiefel lift isolated the precise **`0.1187`-nat cost of strict $U(1)$ equivariance inside the MLP**.
   - **Multi-Fock Photon-Number Mixture (`u_+^2 + u_+^4 + u_+^8`)**: Matched pure `p = 4` (`5.1042` vs `5.1006`, `+0.0036` nats) while cleanly learning token-adaptive photon orders (`pi = [3.81%, 8.11%, 88.08%]`, mean $\bar{p}_t = 3.724 \pm 0.218$) at zero extra GEMM FLOPs (`3.2%` Triton register overhead).
   - **Unified `16×32` Rectangular Bipartite Entangler**: Highest BF16 MFU (`50.78%`, `17,484 tok/s` gate) and deepest bipartite entanglement (`purity_a = 0.0973`, `S(rho_A) = 2.500` vs `0.1280 / 2.257` for `2×(16×16)`), but `+0.0339` nats behind `2×(16×16)` at `16.38M` tokens (`5.1345`).

---

## 2. Complete Phase-0 Hardware & Op-Purity Gate (`.cache/w98_gate.json` & `.cache/w98_gate_stacked.json`)

Every arm passed **`0` Dynamo graph breaks**, **`<= 3.57%` optimizer overhead**, **`0` `complex64`**, **`0` `.item()` syncs**, and **`0` forbidden ops** under `StrictQuantumDispatchMode`.

| Arm | Readout | MLP | Read-In | Entangler | Graph Breaks | `step_ms` | Opt Frac | `tok/s` | TFLOP/s | BF16 MFU | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm1_multi_fock_p124` | `MULTI_FOCK_P124` | `W96_BORN` | `KRON_128` | `2×(16×16)` | `0` | `3895.5` | `3.42%` | `16,823` | `28.30` | `48.79%` | `10.92 GiB` |
| `arm2_stiefel_modrelu2` | `SINGLE_FOCK_P4` | `MODRELU2` | `KRON_128` | `2×(16×16)` | `0` | `3495.7` | `3.36%` | `18,747` | `25.88` | `44.61%` | `9.91 GiB` |
| `arm3_stiefel_quad_kerr` | `SINGLE_FOCK_P4` | `QUAD_KERR` | `KRON_128` | `2×(16×16)` | `0` | `3363.4` | `3.51%` | **`19,485`** | `26.89` | `46.37%` | **`9.91 GiB`** |
| `arm4b_lifted256_stiefel` | `SINGLE_FOCK_P4` | `W96_BORN` | `LIFT_256S` | `2×(16×16)` | `0` | `3905.4` | `3.46%` | `16,781` | `28.28` | `48.76%` | `11.03 GiB` |
| `arm5_bipartite_rect16x32` | `SINGLE_FOCK_P4` | `W96_BORN` | `KRON_128` | `RECT_16X32` | `0` | `3748.3` | `3.57%` | `17,484` | **`29.45`** | **`50.78%`** | `11.30 GiB` |
| `arm6_combo_u1` | `MULTI_FOCK_P124` | `MODRELU2` | `LIFT_256S` | `RECT_16X32` | `0` | `3353.6` | `3.57%` | **`19,542`** | `27.08` | `46.69%` | `10.40 GiB` |
| **`arm6_stacked_winner`** | **`SINGLE_FOCK_P4`** | **`QUAD_KERR`** | **`LIFT_256S`** | **`2×(16×16)`** | **`0`** | **`3370.4`** | **`3.54%`** | **`19,444`** | `26.90` | `46.38%` | **`10.02 GiB`** |

> **Honest MFU vs. Wall-Clock Speed Note**: Cutting the MLP from 3 fat GEMMs (`Wave96BornGatedComplexMLP`) to 2 fat GEMMs (`Wave98StiefelKerrComplexMLP`) removes `33%` of MLP FLOPs while fixed bandwidth overhead (Compact-WY + Flash Born + Triton readout) stays constant. That lowers the *ratio* `TFLOP/s / 58.0` from `~50.5%` to `46.4%`, while making actual wall-clock tokens/sec **`+12.6%` faster** than Wave 97 (`19,444` vs `17,272 tok/s`) and **`+22.9%` faster** than Wave 96 (`15,826 tok/s`) with `-1.0 GiB` less VRAM.

---

## 3. Complete Phase-1 & Phase-2 Constant-LR Ablation (`16.384M` Tokens, Zero Cooldown)

Artifacts: [`.cache/w98_phase1_ablation.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_phase1_ablation.json), [`.cache/w98_phase2_stacked_winner.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_phase2_stacked_winner.json). All runs recorded `nan_steps = 0` and Step-0 `Rep64K = 9.12–9.15` (`zero_data_peek = True`).

| Arm | `Rep64K` (`4.1M`) | `Rep64K` (`8.3M`) | `Rep64K` (`12.4M`) | `Rep64K` (`16.4M`) | **Official `10.49M` Val CE** | $\Delta$ vs W97 | PPL | Top-1 | Steady `tok/s` | Wall (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Wave 97 Control (`p=4` + W96 trunk)* | — | — | — | `5.1118` | `5.1006` | `0.0000` | `164.12` | `23.65%` | `17,272` | — |
| `arm1_multi_fock_p124` | `6.2713` | `5.7210` | `5.3282` | `5.1122` | `5.1042` | `+0.0036` | `164.71` | `23.44%` | `16,724` | `16.53` |
| `arm2_stiefel_modrelu2` | `6.3050` | `5.7754` | `5.4007` | `5.1686` | `5.1635` | `+0.0629` | `174.78` | `22.92%` | `18,631` | `14.79` |
| **`arm3_stiefel_quad_kerr`** | `6.1767` | `5.5814` | `5.2501` | `5.0475` | **`5.0448`** | **`-0.0558`** | `155.21` | `23.82%` | **`19,344`** | **`14.25`** |
| `arm4a_kron128_stiefel` | `6.2918` | `5.7301` | `5.3719` | `5.1589` | `5.1542` | `+0.0536` | `173.16` | `23.03%` | `16,675` | `19.36` |
| **`arm4b_lifted256_stiefel`** | `6.1159` | `5.4350` | `5.1549` | `4.9991` | **`4.9916`** | **`-0.1090`** | `147.17` | `24.08%` | `16,690` | `16.50` |
| `arm5_bipartite_rect16x32` | `6.2777` | `5.7557` | `5.3615` | `5.1407` | `5.1345` | `+0.0339` | `169.77` | `23.20%` | `17,344` | `15.88` |
| **`arm6_stacked_winner`** | **`6.0372`** | **`5.3549`** | **`5.0765`** | **`4.9197`** | **`4.9092`** | **`-0.1914`** | **`135.53`** | **`24.97%`** | **`19,081`** | **`14.48`** |
| *Wave 95 Anchor (classicalized trunk)* | — | — | — | *`4.8424`* | *—* | *`-0.2694` (`Rep64K`)* | *—* | *—* | *`24,304`* | *—* |

### 3.1 Phase-3 `65.54M`-Token Constant-LR Confirmation (`arm6_stacked_winner`, Zero Cooldown)

Artifact: [`.cache/w98_phase3_stacked_65m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_phase3_stacked_65m.json).

| Model | Horizon | Schedule | `Rep64K` (`33M`) | `Rep64K` (`65.5M`) | **Official `10.49M` Val CE** | PPL | Top-1 | Steady `tok/s` | $\beta_{\text{eff}}$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 96 (`w96_ar_12l`) | `65.54M` | WSD Cooldown | — | — | `4.7197` | `112.14` | — | `15,826` | — |
| Wave 96 (`w96_ar_12l`) | `131.07M` | WSD Cooldown | — | — | `4.3726` | `79.25` | — | `15,826` | — |
| Wave 97 `softmax_ref` (W96 trunk) | `65.54M` | Constant LR (0 cooldown) | `4.909` | — | `4.6502` | `104.61` | `26.58%` | `17,676` | — |
| Wave 97 `p=4` Homodyne (W96 trunk) | `65.54M` | Constant LR (0 cooldown) | `4.880` | — | `4.6273` | `102.24` | `26.86%` | `17,272` | `29.73/30.0` (capped) |
| **Wave 98 `arm6_stacked_winner`** | **`65.54M`** | **Constant LR (0 cooldown)** | **`4.5773`** | **`4.3582`** | **`4.3603`** | **`78.28`** | **`28.84%`** | **`19,070`** | **`39.58/48.0`** |
| *Wave 95 Classicalized Anchor* | *`32.8M / 65.5M`* | *Const @ 33M / WSD @ 65M* | *`4.4698`* | *—* | *`3.9949` (WSD)* | *`54.32`* | *—* | *`24,304`* | *—* |

- **Key `65.54M` Takeaways**:
  - Beats Wave 97 (`4.6273`) by **`-0.2670` nats** (the gain *widened* from `-0.1914` at `16.4M` to `-0.2670` at `65.5M`).
  - Beats Wave 96 at **`131.07M` tokens WITH WSD cooldown (`4.3726`)** in **half the tokens and zero cooldown** (`4.3603`, `57.44 min` training + `6.83 min` eval).
  - Raising `beta_max` from `30.0 -> 48.0` paid off directly: $\beta_{\text{eff}}$ climbed freely to **`39.58`** (with active vacuum gating `cos_theta_vac = 0.974 ± 0.026` and LO detuning `+2.41 ± 1.94`).
  - Constant-LR `33M` gap vs. Wave 95 (`4.4698`) shrank from `+0.41` nats (Wave 97) to **`+0.107` nats** (`74%` of the trunk gap closed).

---

## 4. Quantum Telemetry (Readout Homodyne, Multi-Fock Order, & Bipartite $\rho_A$ Entanglement)

| Arm | $\beta_{\text{eff}}$ (`max=48`) | $\cos\theta_{\text{vac}}$ (`mean ± std`) | $\delta_{\text{LO}}$ (`mean ± std`) | Multi-Fock $\pi = (\pi_1, \pi_2, \pi_4)$ | $\bar{p}_t$ (`mean ± std`) | $\operatorname{Tr}(\rho_A^2)$ | $S(\rho_A)$ (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm1_multi_fock_p124` | `28.39` | `0.974 ± 0.018` | `+2.70 ± 1.85` | `(3.8%, 8.1%, 88.1%)` | `3.724 ± 0.218` | `0.1280` | `2.2566` |
| `arm2_stiefel_modrelu2` | `29.14` | `0.973 ± 0.020` | `+1.18 ± 1.93` | `(0, 0, 100%)` | `4.000 ± 0.000` | `0.1308` | `2.2410` |
| `arm3_stiefel_quad_kerr` | `27.78` | `0.981 ± 0.014` | `+1.71 ± 1.72` | `(0, 0, 100%)` | `4.000 ± 0.000` | `0.1307` | `2.2399` |
| `arm4a_kron128_stiefel` | `29.13` | `0.974 ± 0.016` | `+1.60 ± 2.02` | `(0, 0, 100%)` | `4.000 ± 0.000` | `0.1281` | `2.2570` |
| `arm4b_lifted256_stiefel` | `29.15` | `0.977 ± 0.016` | `+1.14 ± 2.06` | `(0, 0, 100%)` | `4.000 ± 0.000` | `0.1289` | `2.2521` |
| `arm5_bipartite_rect16x32` | `28.64` | `0.981 ± 0.013` | `+1.50 ± 2.10` | `(0, 0, 100%)` | `4.000 ± 0.000` | **`0.0973`** | **`2.4998`** |
| **`arm6_stacked_winner`** | **`28.48`** | **`0.985 ± 0.010`** | **`+2.50 ± 1.66`** | `(0, 0, 100%)` | `4.000 ± 0.000` | `0.1323` | `2.2330` |

**Key Quantum Observations**:
1. **Why `arm6_stacked_winner` is Superadditive (`-0.1914` vs `-0.1648` linear sum)**: Giving the model `256` equatorial phases (`LIFTED_256_STIEFEL`) feeds richer phase structure into the `STIEFEL_QUAD_KERR` quadrature nonlinearity, which can selectively gate both `Re` and `Im` quadratures without hitting the bounded `s/(1+s)` saturation of `Wave96BornGatedComplexMLP`.
2. **Honest Quantum Fidelity Tradeoff**: `STIEFEL_QUAD_KERR` keeps the exact Stinespring isometric lift $W_{\text{up}} \in \mathrm{St}_{\mathbb{C}}(2048, 512)$ on the complex Stiefel manifold (Polar Express orthogonalized), `0` `relu`/`exp`/`softmax`, and genuine complex inner-product readout/attention/Compact-WY/Bipartite entangling, while trading away strict $U(1)$ global phase equivariance inside the MLP (measuring a **`0.1187`-nat** cost for strict $U(1)$ equivariance in `arm2_stiefel_modrelu2`).
3. **Raised `beta_max = 48.0`**: At `16.38M` tokens, $\beta_{\text{eff}}$ settled naturally around `27.8–29.2` with plenty of headroom remaining for `65M–350M+` runs (unlike Wave 97, which saturated at `29.73/30.0` by `65.5M`).

---

## 5. Created Modules, Artifacts, & Verification Summary

- **Modules & Scripts**:
  - [`src/qdlblocks/layers/wave98_multi_fock_readout.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/wave98_multi_fock_readout.py)
  - [`src/qdlblocks/layers/wave98_quantum_trunk_blocks.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/wave98_quantum_trunk_blocks.py)
  - [`src/qdlblocks/models/wave98_quantum_trunk_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/wave98_quantum_trunk_gpt.py)
  - [`scripts/run_wave98_trunk_ablation.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave98_trunk_ablation.py)
  - [`tests/test_wave98_quantum_trunk_unit.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave98_quantum_trunk_unit.py)
- **Checkpoints & JSON Artifacts**:
  - [`.cache/w98_gate.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_gate.json), [`.cache/w98_gate_stacked.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_gate_stacked.json)
  - [`.cache/w98_phase1_ablation.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_phase1_ablation.json), [`.cache/w98_phase2_stacked_winner.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_phase2_stacked_winner.json)
  - Best checkpoint: [`.cache/w98_arm6_stacked_winner_ckpt.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w98_arm6_stacked_winner_ckpt.pt)
- **All Verification Gates Verified Post-Edit**:
  - `pytest -v tests/test_wave98_quantum_trunk_unit.py`: `10 passed, 0 failed, 0 skipped`
  - `scripts/ast_signature_and_length_linter.py --strict`: `PASS` on all 5 Wave 98 files
  - `scripts/custom_autograd_efficiency_linter.py`: `PASS` (`4` saved tensors, `1` chunk loop, `0` exp calls)
  - `scripts/verify_agent_compliance.py`: `ALL 6 GATES PASSED` (`33/33` frozen legacy hashes untouched, `0` edits to Wave 95/96/97)
  - `scripts/verify_plan.py --plan 118 --stage all`: `overall_pass = True`
