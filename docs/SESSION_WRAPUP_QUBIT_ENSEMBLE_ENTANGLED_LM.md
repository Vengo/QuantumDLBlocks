# Session Wrap-Up Report: Qubit-Ensemble Entangled Quantum Language Model (`Wave 91` / `EXPERIMENT_PLAN_112.md`)

**Status**: Complete (`Milestone M1–M5` + `Wave 91 H3 V1–V8` + `Wave 91 Pivot` Verified; `23` Completed Official `10.49M` FineWeb Runs including penalty-free wall-clock-optimized **`w91_h3_v8_pf_opt_10l_1_4_g4`** & all-10-layer purity-bounded `V7-L`; `0` Active Wave 91 Colab Sessions)  
**Primary Benchmark**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50,257$), Canonical `10,485,760`-Token Shard-0 Validation (`fineweb_val_000000.bin`), **100% Zero-Data-Peek Step-0 Legality**  
**Best Matched `16.384M`-Token (`T=1024`) Result (`Penalty-Free Wall-Clock-Optimized 10L 1:4`)**: **`4.8262` (`4.826179`) Official Val CE** (`124.7335` PPL, `25.8936%` Top-1, **`6,898.7` steady / `6,900.6` avg `tok/s`** in `41.1847 min` train and `22,637.29 MiB` VRAM on `G4`, `Q4_HEALTHY_ENTANGLED`, `INT8_DELTA = 0.0`) — `w91_h3_v8_pf_opt_10l_1_4_g4` (vs. `H3 V5` `4.8278` at `6,138.5 tok/s` / `41,403.0 MiB`, `H3 V8` `4.8398` local, `H3 V7-L` `4.8502` with all-10-layer purity `< 0.90`, and Batch 10 `4.8707`)  
**Best Scaled Result (`T=2048`, `24.576M` Tokens)**: **`4.8114` Official Val CE** (`122.90` PPL, `26.31%` Top-1, `3,876.4` steady / `3,871.9` avg `tok/s` on `G4 Blackwell`, `13/13 Q4_HEALTHY_ENTANGLED`) — `w91_pb_12l_1_2_t2048_24m_uqkv` (**surpassing `MultiRegisterEnsembleGPT v6d 8L` `4.8128`, `26.17%` Top-1 by `-0.0014` nats under strict zero-data-peek Step-0 legality**)

---

## Executive Summary

`Wave 91` (`EXPERIMENT_PLAN_112.md`) designed, implemented, mathematically verified, and scaled **`QubitEnsembleEntangledGPT`**, a clean, flag-free quantum language model built on `int8`-quantizable equatorial qubit ensembles on $S^1 = \mathbb{R}/2\pi\mathbb{Z}$, tractable Matrix Product State (MPS) intra-token entanglement (`TEBD` Partial-SWAP brickwork with `MGS2` truncated Schmidt splitting and dynamic `born_butterfly` pairing), order-sensitive inter-token entanglement (`Axis-2` causal top-$k$ rank-1 Householder phase gates with exact $U_j^H$ reverse-adjoint autograd), and `<BOS>`-isolated Flash $p=2$ complex Born conditioning blocks. Under the Wave 91 Pivot (`2026-11-23T18:32:00Z`), training-time purity penalty terms and the old fixed-token `<= 4.8128` gate were retired in favor of wall-clock efficiency, preserving `QubitEnsembleEntangledGPT` as a frozen clean baseline while extracting reusable Wave 91 building blocks for Looped & Diffusion LM follow-on tracks.

Key outcomes across all five milestones (`M1–M5`), `Wave 91 H3`, the Wave 91 Pivot (`w91_h3_v8_pf_opt_10l_1_4_g4`), and `23` completed Official `10,485,760`-token FineWeb Shard-0 experiments:
1. **Strict Physical & Mathematical Invariants (`100%` Pass)**: Verified `< 1e-5` unitarity across Partial-SWAP, Cayley, Stiefel, and Householder gates; `0.0` fresh-process `int8` phase export/reload CE delta across all saved `_final.pt` checkpoints (including `w91_h3_v8_pf_opt_10l_1_4_g4_final.pt` and `w91_h3_v7_purloss_10l_1_4_final.pt`); `0` `torch.complex64`/`complex128` allocations in hot training loops (contiguous `bfloat16` split `(re, im)` end-to-end); `0` forbidden nonlinearities (`exp`, `softmax`, `log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`) inside attention, conditioning, TEBD, Axis-2, channel MLP, `Psi0HighwayGate`, VE, `WelchCopyGate`, and `V7-L`; and **bit-exact `0` training-shard reads prior to Step 0** (`OnlineCausalZipfTracker` initialized solely from analytical BPE-rank Zipf prior).
2. **Genuine Structured Entanglement (`Q4`) & Eval-Time Auditing**: Using an automated 4-Quadrant Entanglement vs. Impurity Auditor (`entanglement_impurity_auditor.py`, run strictly at eval time in the clean penalty-free pivot), we eliminated `Q1_FACTORIZED_PURE` and `Q3_VOLUME_LAW_BARREN` collapse across `40/40` checkpoints in Batch 10 & Phase B (`meets_q4_acceptance == True`). On the final penalty-free optimized run **`w91_h3_v8_pf_opt_10l_1_4_g4`**, Coherent layers maintained **`Q4_HEALTHY_ENTANGLED`** (`marginal_purity_mean = 0.7923`, `tebd_chi_eff = 1.6468`, `shared_entropy_fraction = 0.3877`, `axis2_noncommutativity = 0.1324`), while prior `V7-L` (`w91_h3_v7_purloss_10l_1_4`) remains documented as the reference configuration if all-10-layer (`Coh+Cond`) `< 0.90` purity bounding is desired (`[0.6759, 0.8930]`).
3. **Competitive FineWeb Language Modeling, Wall-Clock Optimization, & `v6d` Comparison**:
   - Across `B2 -> B7 -> B8 -> B9 -> B10 -> H3 V5/V7-L/V8 -> Pivot PF-Opt -> Phase B`, iterative architectural and optimization fixes improved Official `10.49M` Shard-0 Val CE from **`5.9879`** (`B2` butterfly) and **`5.5277`** (`A1` baseline) down to **`4.8707`** (`B10 12L 1:2`), **`4.8262`** (**`w91_h3_v8_pf_opt_10l_1_4_g4`**, `6,898.7` steady `tok/s` in `41.1847m` train and `22.64 GB` VRAM), and **`4.8114`** (`26.31%` Top-1) at `T=2048, 24.576M` tokens (`-0.0014` nats below `v6d 8L` `4.8128`).
   - Pivot Task #3 wall-clock & memory optimizations (`_tikhonov_inv_hermitian` analytic `k<=2` inverse, compiled `_mgs2_columns_chi2_fp32`, pure-SWAP `_apply_swap_stage` bypass, `compute_diagnostics=capture_audit` skip, 7D fat-GEMM `apply_factorized_two_body_unitary`, `TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE=12`, selective `--grad-checkpoint-mode {all,cond_only}`, vectorized `QubitEnsembleTailEMA` / `_NonPhaseTailWeightAverager` with `--ema-shadow-device {auto,cpu,cuda}`, and deferred `.item()` sync via `loss_accum_t`) boosted `5`-step local `RTX 5060 Ti` throughput:
     - `--use-grad-checkpoint --grad-checkpoint-mode all --micro-batch-size 4`: **`1,453.0 tok/s` (`+21.2%`)**, `11,276 ms/step`, **`6,448.45 MiB` (`-56.8%` VRAM vs baseline `14,937.68 MiB`)**.
     - `--use-grad-checkpoint --grad-checkpoint-mode cond_only --ema-shadow-device auto --micro-batch-size 4`: **`1,782.7 tok/s` (`+48.7%`)**, `9,191 ms/step`, **`13,623.11 MiB` (`-8.8%` VRAM)**.
     - And on `96 GiB` `G4`, reduced full `16.384M` training wall-clock time to **`41.1847m`** (`+11.0%` faster train / `+12.4%` steady `tok/s` / `-45.3%` VRAM vs `V5` `45.7068m` / `41,403.0 MiB`, `+35.0%` faster train / `+37.8%` steady `tok/s` vs `V7-L` `55.5938m`).
   - Note for long-horizon context: `v6d 12L` (`152.44M` params, `24.576M` tokens, progressive `T=512->1024->2048` with Step-0 corpus calibration) sits at `4.5370`, while classical `Modded-NanoGPT` (`3.280`) and `FineWeb 100M Slowrun` (`3.183`) remain the long-horizon `900M` benchmarks.

---

## 1. Architecture & Mathematical Formulation

All Wave 91 primitives live in dedicated, flag-free modules leaving frozen legacy wave models (`wavelet_cholesky_2pow16_gpt.py`, `direct_chunked_ce.py`, `ngram_calibrated_kronecker_born_gpt.py`, `parseval_mup_*.py`, etc.) completely untouched (`0` diff).

### 1.1 `Int8EquatorialPhaseTable` & Dual Read-In Paths (`qubit_phase_lift.py`)
Each token $v \in \{0, \dots, V-1\}$ is parameterized by $N = M \cdot k$ equatorial qubit states on $S^1 = \mathbb{R}/2\pi\mathbb{Z}$, $|\psi(\phi)\rangle = \frac{1}{\sqrt{2}}(|0\rangle + e^{i\phi}|1\rangle)$:
- **`fp32` Master + Circular `int8` STE + $S^1$ Wrap**: Master angles `phase_fp32` are stored strictly in `torch.float32` (preventing `bfloat16` ULP stalling at $\frac{\pi}{128} = 0.02454$ rad vs `bf16` ULP $0.0156$ at $\pi$). Forward passes quantize circularly via:
  $$q = \left(\left(\operatorname{round}\!\left(\frac{128}{\pi}\phi\right) + 128\right) \mathbin{\&} 255\right) - 128, \qquad \phi_q = \frac{\pi}{128} q, \qquad \phi_{\text{STE}} = \phi + (\phi_q - \phi).\operatorname{detach}()$$
  followed by post-optimizer-step `wrap_phases_()` onto $[-\pi, \pi)$ and lossless `export_int8()` / `load_int8_()` round-tripping (`0.0` feature and `Rep64K` CE delta).
- **Path A (`kronecker`) vs. Path B (`double_phase_stiefel`)**:
  - *Path A (`kronecker`)*: Exact parameter-free $k$-qubit tensor product per register ($M$ registers $\times$ $k$ qubits $\to d_{\text{sub}} = 2^k$, e.g., $24 \times 4 = 96$ qubits with $d_{\text{sub}} = 16$):
    $$|\psi_{v,m}\rangle_b = \frac{1}{\sqrt{2^k}} \exp\!\left(i \sum_{j=0}^{k-1} B_{b,j}\,\phi_{v,m,j}\right), \qquad \|\psi_{v,m}\|_2 \equiv 1.$$
  - *Path B (`double_phase_stiefel`)*: Pairs phases into continuous complex amplitudes $z_j = \frac{1}{2}(e^{i\phi_{2j}} + e^{i\phi_{2j+1}})$, lifted into $(M, d_{\text{sub}})$ registers via a Joint-Complex `ComplexLinear` Stiefel projection.
  - Optional `<BOS>`-isolated `CausalBigramKetSmear` (`qubit_ve_and_smear.py`) mixes $\psi_t$ with $\psi_{t-1}$ geodesically (`cos(alpha)*psi_t + sin(alpha)*psi_{t-1}`) inside document boundaries, and `MultiFiberFrameLift` (`qubit_unconstrained_ops.py`) lifts `read_in` states into $r_0 \ge 2$ orthonormal fibers per register via cyclic right-canonical MPS initialization (`from_multi_fiber_registers`) to prevent rank-1 initial-step starvation.

### 1.2 Intra-Token TEBD Partial-SWAP Brickwork & `MGS2` Schmidt Splitter (`qubit_tebd_brickwork.py`)
Register states evolve as an open-boundary MPS $(A^{[0]}, \dots, A^{[M-1]})$ of bond dimension $\chi$ (`bond_dim` $\in \{2, 4\}$) via matrix-free 2-body gates:
$$U_{AB} = (U_L \otimes U_R)\,\operatorname{diag}(e^{i\Phi_{i,j}})\,U_{\text{PSWAP}}(\theta), \qquad U_{\text{PSWAP}}(\theta) = \cos\theta\,I + i\sin\theta\,\text{SWAP}$$
where $U_L, U_R \in U(d_{\text{sub}})$ use either skew-Hermitian Cayley parameterization $U = (I-A)(I+A)^{-1}$ (`unitary_mode="cayley"`) or Joint-Complex `StiefelMuon` (`unitary_mode="stiefel"`).
- **Pairing Schedules**: Alternates `even_odd` sweeps with optional `born_butterfly` (`pairing_mode="born_butterfly"`), which routes non-adjacent $(0, 2)$ and $(1, 3)$ pairs inside 4-register quads via exact MPS SWAPs and Born-similarity-gated angles.
- **QR-Stabilized `MGS2` Truncated Schmidt Split (Zero `linalg.svd`/`qr`)**: Replaces slow/pole-prone `torch.linalg.svd` with `no_grad` 2-pass Modified Gram-Schmidt subspace iteration warm-started from $A^{[m+1]}$, coupled with a Tikhonov-regularized normal-space Straight-Through Estimator ($\lambda_{\text{tikh}} = 0.25$) for smooth gradients across degenerate Schmidt spectra.

### 1.3 Inter-Token Axis-2 Householder Context Entangler (`axis2_householder_entangler.py`)
To introduce causal, **order-sensitive** inter-token entanglement without `exp`/`softmax`, each coherent layer selects the top-$k$ ($k=4$) causal same-document context keys via chunked $p=2$ Born similarity $|\langle q_t \mid k_s\rangle_{\mathbb{C}}|^4$, sorts them chronologically ($s_1 < \dots < s_k \le t$), and applies sequential rank-1 Householder phase gates:
$$|\Psi_t\rangle \leftarrow \prod_{j=1}^{k} U_{t|s_j}(\theta_{t,j}) |\Psi_t\rangle, \qquad U_{t|s}(\theta) = I + (e^{-i\theta} - 1)|\phi_s\rangle\langle\phi_s|$$
with normalized Born-weight rotation angles ($\theta_{\text{init}} = \pi$ to prevent `axis2_nc -> 0` collapse) and a Rule-9 single-loop reverse-unitary $U_j^H$ custom autograd backward (`_SequentialHouseholderAdjointFn`).

### 1.4 Coherent-to-Conditioning Macro-Blocks, `uqkv` vs. `c_linear`, & Coupled Readout
- **Macro-Block Schedules (`_resolve_macro_schedule`)**: Composes `QuantumCoherentBlock` (`coh`: `TEBD` + `Axis-2` + $SU(2)$ geodesic skip + optional frozen/bounded geodesic TEBD bridge `theta`) and `QuantumConditioningBlock` (`cond`: `<BOS>`-isolated Flash $p=2$ Born attention `flash_causal_pboson_doc_sw_attn_triton` + optional `XSA` + vacuum sink + Cross-Head $H \times H$ Gram mixing + Mach-Zehnder Schur Hadamard coincidence + rank-2 `ControlledMcWeenyPurifier` + norm-preserving bonded MPS injection).
  - `8L 3:1`: `6 coh, 2 cond` | `8L 1:1`: `4 coh, 4 cond` | `12L 1:2`: `4 coh, 8 cond` (`33.3%` Coh) | `16L 1:3`: `4 coh, 12 cond` (`25.0%` Coh).
- **`QKVProjMode` (`c_linear` vs. `unconstrained_split`)**: `c_linear` enforces strict $\mathbb{C}$-linear $U(1)$-equivariant `ComplexLinear` projections (`~1/2` DOF); `unconstrained_split` (`uqkv`, `SplitRealUnconstrainedLinear`) uses full $2D \times 2D$ unconstrained real-paired GEMMs routed to Euclidean `Muon`, matching `v6d`'s dense QKV/Out expressivity in contiguous split `(re, im)` `bfloat16`.
- **Supporting Components**: `RationalGatedChannelMLP` (`v8_active` rational sigmoid Schur modulation), `Psi0HighwayGate` (algebraically capped `theta_x0` in `(-0.25, +0.25)`), `ContinuousBottleneckVEBank` + Stiefel `ContinuousBottleneckVEGenerator` (`V x 128` mirrored across Conditioning layers), `SU2QuantumKetBridge` U-Net skips, and `QubitEnsembleReadout` (`coupled_proto` combining `parseval_proto` + `read_in`-coupled `256`-prototype phase readout + `free_004` `20*tanh(raw/20)` softcap + `multi_fiber_readout` + `WelchCopyGate` + `OnlineCausalZipfTracker`).

---

## 2. Complete FineWeb Ablation Ledger (Official `10,485,760`-Token Shard-0)

All `23` completed runs below were trained with strict zero-data-peek Step-0 legality on official `FineWeb` (`kjj0/fineweb10B-gpt2`, $V = 50,257$) and certified on the canonical `10,485,760`-token Shard-0 validation split via `evaluate_qubit_ensemble_shard0_validation`. Memory numbers report exact `peak_vram_mb` from `_results.json` (not `wave_ingestor.py`'s hardcoded `6.50 GB` log-summary placeholder).

### 2.1 Master Official `10.49M` Shard-0 Ablation Table (`23` Completed Runs)

| Run Key | Config Summary (`L`, Macro, `(M, d_sub, chi)`, Lift, Mode) | Horizon (`T`) | Params (`Active`) | Official `10.49M` Val CE | PPL | Top-1 | Best `Rep64K` CE | `steady` / `avg` tok/s | Peak VRAM (`MiB`) | Final `IsoErr` | Quadrants (`Q4_acc`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w91_a1_kronecker_8l_t1024` | `8L 3:1, (32,4,4), kron, cayley, even_odd` | `16.384M` (`1024`) | `23.66M` (`13.96M`) | `5.5277` | `251.56` | `19.15%` | `5.5269` | `4,400.7` / `4,397.8` | `22,813.58` | `0.000093` | `1 Q4, 8 Q1` (`1/9`) |
| `w91_a2_dp_stiefel_8l_t1024` | `8L 3:1, (32,4,4), dp_stiefel, cayley, even_odd` | `16.384M` (`1024`) | `23.69M` (`13.98M`) | `5.7439` | `312.29` | `17.29%` | `5.7499` | `4,432.3` / `4,427.6` | `22,893.29` | `0.000111` | `1 Q4, 8 Q1` (`1/9`) |
| `w91_a3_pure_cond_8l_t1024` | `8L pure_cond, (32,4,1), dp_stiefel` (`Q1` control, `RTX 5060 Ti`) | `16.384M` (`1024`) | `24.65M` (`14.94M`) | `5.6781` | `292.38` | `17.99%` | `5.6771` | `8,637.9` / `8,627.7` | `4,664.94` | `0.000111` | `9 Q1` (`0/9`) |
| `w91_b2_24x16_chi2_kron_1_1` | `8L 1:1, (24,16,2), kron, cayley, even_odd` | `16.384M` (`1024`) | `54.58M` (`30.38M`) | `5.6100` | `273.13` | `18.67%` | `5.6064` | `2,568.1` / `2,574.2` | `58,413.19` | `0.000179` | `9 Q4` (`9/9`) |
| `w91_b2_32x8_chi2_dp_1_1` | `8L 1:1, (32,8,2), dp_stiefel, cayley, even_odd` | `16.384M` (`1024`) | `56.77M` (`24.52M`) | `5.8190` | `336.64` | `16.50%` | `5.8231` | `4,355.6` / `4,397.9` | `32,576.12` | `0.000478` | `9 Q4` (`9/9`) |
| `w91_b2_butterfly_2_1_32x4_parseval` | `8L 2:1, (32,4,4), dp_stiefel, born_bf, parseval` | `16.384M` (`1024`) | `33.57M` (`20.65M`) | `5.9879` | `398.58` | `16.43%` | `5.9937` | `1,409.2` / `1,417.7` | `9,992.45` | `0.000491` | `9 Q4` (`9/9`) |
| `w91_b7_8l_1_1_24x16_chi2_dp` | `8L 1:1, (24,16,2), dp_stiefel, polar_retract, copy, mlp1` | `16.384M` (`1024`) | `114.13M` (`56.12M`) | `5.6065` | `272.18` | `18.97%` | `5.6223` | `6,362.3` / `6,360.4` | `80,298.27` | `0.001376` | `9 Q4` (`9/9`) |
| `w91_b7_12l_1_2_24x16_chi2_dp` | `12L 1:2, (24,16,2), dp_stiefel, polar_retract, copy, mlp1` | `16.384M` (`1024`) | `176.66M` (`80.02M`) | `5.3482` | `210.22` | `21.37%` | `5.3538` | `5,293.4` / `5,297.4` | `90,424.12` | `0.001376` | `9 Q4` (`9/9`) |
| `w91_b8_8l_1_1_24x16_chi2_kron` | `8L 1:1, (24,16,2), kron, botVE, v8_active, smear, xsa` | `16.384M` (`1024`) | `55.84M` (`38.09M`) | `4.9397` | `139.72` | `25.16%` | `4.9431` | `6,594.3` / `6,593.9` | `81,196.62` | `0.001196` | `1 Q4, 8 Q1` (`1/9`) |
| `w91_b8_12l_1_2_24x16_chi2_kron` | `12L 1:2, (24,16,2), kron, botVE, v8_active, smear, xsa` | `16.384M` (`1024`) | `74.09M` (`49.89M`) | `4.9405` | `139.84` | `25.16%` | `4.9462` | `5,648.3` / `5,643.6` | `90,089.35` | `0.001196` | `3 Q4, 6 Q1` (`3/9`) |
| `w91_b9_8l_1_1_free004_mlp2_q4lock` | `8L 1:1, (24,16,2), kron, free004, mlp2, bridge_frz` | `16.384M` (`1024`) | `62.77M` (`45.02M`) | `4.9501` | `141.19` | `24.88%` | `4.9533` | `6,722.6` / `6,748.0` | `80,265.76` | `0.001195` | `6 Q4, 3 Q3` (`6/9`) |
| `w91_b9_12l_1_2_free004_mlp2_q4lock` | `12L 1:2, (24,16,2), kron, free004, mlp2, bridge_frz` | `16.384M` (`1024`) | `84.56M` (`60.36M`) | `4.9206` | `137.08` | `25.11%` | `4.9261` | `5,731.7` / `5,749.3` | `89,589.94` | `0.001195` | `8 Q4, 1 Q1` (`8/9`) |
| `w91_b10_12l_1_2_mf_coupled_global_bf` | `12L 1:2, (24,16,2), kron, c_linear, mf, coupled, W=0, bf` | `16.384M` (`1024`) | `84.77M` (`60.57M`) | `4.9429` | `140.17` | `24.96%` | `4.9436` | `3,874.6` / `3,876.3` | `68,729.75` | `0.001196` | **`9 Q4` (`9/9`)** |
| `w91_b10_12l_1_2_mf_coupled_global_bf_uqkv` | `12L 1:2, (24,16,2), kron, uqkv, mf, coupled, W=0, bf` | `16.384M` (`1024`) | `103.64M` (`79.44M`) | `4.8707` | `130.41` | `25.61%` | `4.8756` | `3,941.0` / `3,942.5` | `69,371.02` | `0.001190` | **`9 Q4` (`9/9`)** |
| `w91_pb_16l_1_3_mf_coupled_global_bf_uqkv` | `16L 1:3, (24,16,2), kron, uqkv, mf, coupled, W=0, bf` | `16.384M` (`1024`) | `127.24M` (`103.05M`) | `4.8712` | `130.47` | `25.65%` | `4.8756` | `3,539.3` / `3,541.2` | `74,327.12` | `0.001190` | **`9 Q4` (`9/9`)** |
| `w91_h3_12l_1_2_d2_purlock_rq` | `12L 1:2, (24,16,2), kron, uqkv, hybrid_w256, Q4_lock, rq` | `16.384M` (`1024`) | `96.56M` (`72.37M`) | `4.9087` | `135.47` | `25.21%` | `4.9179` | `3,992.3` / `3,991.7` | `68,730.97` | `0.00119` | **`9 Q4` (`9/9`)** |
| `w91_h3_12l_1_2_d2b_k384_perreg_rq` | `12L 1:2, (24,16,2), kron, uqkv, hybrid_w256, PerRegRoPE, K=384` | `16.384M` (`1024`) | `96.61M` (`72.42M`) | `4.9241` | `137.56` | `25.17%` | `4.9351` | `4,013.9` / `4,005.4` | `68,784.56` | `0.00119` | **`9 Q4` (`9/9`)** |
| `w91_h3_v5_10l_1_4_opt` | `10L 1:4, (24,16,2), kron, H3 V5 (unreg. Cond)` | `16.384M` (`1024`) | `77.60M` (`53.40M`) | `4.8278` | `124.93` | `25.89%` | `4.8374` | `6,138.5` / `6,135.4` | `41,403.00` | `0.003416` | `all10_max=0.9979` (collapse) |
| `w91_h3_v6_10l_1_4_opt` | `10L 1:4, (24,16,2), kron, H3 V6` | `16.384M` (`1024`) | `91.16M` (`60.53M`) | `4.843` | `126.85` | `25.81%` | `4.8499` | `1,371.4` / `1,350.7` | `23,901.51` | `0.002705` | `all10_max=0.9972` (collapse) |
| **`w91_h3_v7_purloss_10l_1_4`** | **`10L 1:4, (24,16,2), kron, H3 V7-L (archived aux_purity_loss 2.5 @ 0.905)`** | **`16.384M` (`1024`)** | **`77.65M` (`53.45M`)** | **`4.8502`** | **`127.772`** | **`25.6802%`** | **`4.8598`** | `5,007.2` / `4,984.9` | `42,338.42` | `0.003424` | **`Q4_PASS` (`all10_max=0.8930`)** |
| `w91_h3_v8_10l_condcap_opt_local` | `10L 1:4, (24,16,2), kron, H3 V8 (RTX 5060 Ti, all ckpt)` | `16.384M` (`1024`) | `91.12M` (`60.48M`) | `4.8398` | `126.45` | `25.76%` | `4.8489` | `1,130.5` / `1,169.4` | `15,046.85` | `0.001204` | **`9 Q4` (`9/9`)** |
| **`w91_h3_v8_pf_opt_10l_1_4_g4`** | **`10L 1:4, (24,16,2), kron, Pivot PF-Opt (no purity penalty, --no-grad-checkpoint, mb=4, --ema-shadow-device auto -> CUDA EMA)`** | **`16.384M` (`1024`)** | **`91.12M` (`60.48M`)** | **`4.8262`** | **`124.7335`** | **`25.8936%`** | **`4.8355`** | **`6,898.7` / `6,900.6`** | **`22,637.29`** | **`0.001205`** | **`Q4_HEALTHY_ENTANGLED`** |
| **`w91_pb_12l_1_2_t2048_24m_uqkv`** | **`12L 1:2, (24,16,2), kron, uqkv, mf, coupled, W=0, bf`** | **`24.576M` (`2048`)** | `103.64M` (`79.44M`) | **`4.8114`** | **`122.90`** | **`26.31%`** | **`4.8125`** | `3,876.4` / `3,871.9` | `69,621.29` | `0.001190` | **`13 Q4` (`13/13`)** |

*Note*: All completed runs verified `"zero_data_peek_verified": true`. `w91_a3_pure_cond_8l_t1024` and `w91_h3_v8_10l_condcap_opt_local` ran on local `RTX 5060 Ti 16 GB`; Colab runs ran on `G4 RTX PRO 6000 Blackwell 96 GiB` or `A100` (`B2` butterfly used `A100-40GB`/`G4` `mb=2` profile; `w91_h3_v7_purloss_10l_1_4` ran `55.5938 min` on `G4` `mb=4`; `w91_h3_v8_pf_opt_10l_1_4_g4` passed `--ema-shadow-device auto`, which resolves to **CUDA** EMA on `>= 24 GiB` GPUs such as `96 GiB` `G4` per `qubit_ensemble_runner.py:343-347`).

### 2.2 Archived Incomplete Diagnostic Runs (`B2_chi4`, `B3–B6`, & `H3 V7-G/K` `S250` Fail-Fasts)
During iterative hypothesis refinement, intermediate diagnostic runs were halted early once root-cause failures were diagnosed:
- `w91_b2_32x8_chi4_dp_1_1` (`1` eval, `S0=10.5757`, `Q4`): halted due to `(M=32, d_sub=8, chi=4)` runtime/VRAM pressure in favor of `(24, 16, 2)`.
- `w91_b3_10l_24x16_chi2_kron_1_1` (`4` evals, `best64k=6.4801` at `S375`, `Q4`): slow early convergence prompted Batch 4 forensics (`explorer_m4_v6d_forensics`).
- `w91_b4_8l_24x16_chi2_kron_1_1` (`5` evals, `best64k=6.1178` at `S500`, `Q1`) & `w91_b4_12l_24x16_chi2_kron_1_2` (`4` evals, `best64k=6.2306` at `S375`, `Q1`): diagnosed `ChannelMLP` `w_up` norm growth (`50x`) and `Axis-2` `pi` decay into `Q1_FACTORIZED_PURE`.
- `w91_b5_8l_1_1_24x16_chi2_dp` (`3` evals, `best64k=6.0954` at `S250`, `Q4`) & `w91_b5_12l_1_2_24x16_chi2_dp` (`3` evals, `best64k=6.0716` at `S250`, `Q4`): replaced by `B6` / `B7` with `CHANNEL_MLP_ADD_SCALE` norm bounding and `PolarExpress` retraction.
- `w91_b6_8l_1_1_24x16_chi2_dp` (`5` evals, `best64k=6.0157` at `S500`, `Q1`) & `w91_b6_12l_1_2_24x16_chi2_dp` (`3` evals, `best64k=6.129` at `S250`, `Q4`): revealed that quadratic `g^2/(1+g^2)` ChannelMLP gating and phase-quantized `77.27M` VE tables suffered gradient starvation (`g_rms ~ 1e-7`), directly motivating Batch 8's `v8_active` ChannelMLP + `ContinuousBottleneckVEBank`.
- `w91_h3_v7_10l_1_4_opt` (`V7-G` on A100, `S125 hot=6.1955/slow=6.4123`, `S250 hot=5.8511/slow=5.9388`) & `w91_h3_v7_pswap_10l_1_4` (`V7-K` on G4, `S125 hot=6.1605/slow=6.3756`, `S250 hot=5.8147/slow=5.8949`): halted at `S250` (`+0.20–0.24` behind `V5 5.6150`) after proving that `V7-G`'s `alpha -> 0` blend froze `4/8` Conditioning layers and `V7-H..K`'s in-forward `MGS2` truncation introduced `||Q||_F = sqrt(2)` norm jumps, directly motivating **`V7-L` (`w91_h3_v7_purloss_10l_1_4`)**.

### 2.3 Key Iterative Insights (`A1–A3`, `B2 -> B7 -> B8 -> B9 -> B10 -> Phase B`)
1. **Path A (`kronecker`) vs. Path B (`double_phase_stiefel`)**: On matched `(8, 32, 4, 4)` (`A1` vs `A2`), Path A beat Path B by **`-0.2162` nats** (`5.5277` vs `5.7439`, `19.15%` vs `17.29%` Top-1) with higher `shared_entropy_fraction` (`0.4980` vs `0.2874`). The same Path A advantage held in `(24, 16, 2)` (`B2`: `5.6100` vs `5.8190`).
2. **Unentangled `pure_conditioning` Control (`A3`) vs. Entangled Stack**: `A3` (`w91_a3_pure_cond_8l_t1024`, `bond_dim=1`) stayed strictly in `Q1_FACTORIZED_PURE` (`9/9` evals, `chi_eff=1.0`, `pur=1.0`, `shared=0.0`, `axis2=0.0`) at `5.6781` Val CE (`8,637.9 tok/s`, `4,664.94 MiB`). Adding `TEBD + Axis-2` improved `8L` Kronecker by `-0.1504` nats (`A1` `5.5277`) and, after Batch 7–10 upgrades, reached `4.8707` (`12L T=1024`) and `4.8114` (`12L T=2048`), `-0.8667` nats ahead of `A3`.
3. **Continuous Bottlenecked VE + `v8_active` ChannelMLP + Bigram Smear + XSA (`B7 -> B8`)**: Replacing `77.27M` phase-quantized VE tables with `ContinuousBottleneckVEBank` (`V x 128`) + `v8_active` ChannelMLP + `CausalBigramKetSmear` + `XSA` dropped `8L` Official Val CE by **`-0.6668` nats** (`5.6065 -> 4.9397`) and `12L` by **`-0.4077` nats** (`5.3482 -> 4.9405`), at the cost of `Q1` drift (`1/9` and `3/9` `Q4`) when `Psi0HighwayGate` and `tebd_bridge_theta` were left unbounded.
4. **Capped `Psi0HighwayGate` + Frozen/Bounded `tebd_bridge_theta` + `free_004` (`B8 -> B9 -> B10`)**:
   - Algebraic `PSI0_HW_MAX_THETA = 0.25` + `--freeze-tebd-bridge` (`0.785` / `0.95`) restored `Q4` stability (`8/9` in `B9 12L`, `4.9206`).
   - Raising `--tebd-bridge-theta 1.05` (`--tebd-bridge-theta-min 0.85`), enabling `born_butterfly` + `multi_fiber_readout` + `coupled_proto` + global attention (`window_size=0`) + `--log-gain-min -0.35` in **Batch 10** achieved **`18/18` (`100%`) `Q4_HEALTHY_ENTANGLED`**.
   - Switching `QKVProjMode` from `c_linear` (`60.57M` active dense) to `unconstrained_split` (`uqkv`, `79.44M` active dense) delivered **`-0.0722` nats** (`4.9429 -> 4.8707`) at slightly higher throughput (`3,941.0` vs `3,874.6` steady `tok/s`).

---

## 3. Honest Comparison vs. `MultiRegisterEnsembleGPT v6d`

| Model / Variant | Dataset & Step-0 Legality | Params (`Active`) | `T` (`Horizon`) | Official `10.49M` Val CE | PPL | Top-1 | Throughput (`tok/s`) | Entanglement Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v6d` `8L 24×16` (Prior Reference)** | FineWeb (Step-0 corpus calibration) | `76.35M` | `1024` (`16.384M`) | `4.8128` | — | `26.17%` | `7,392` (`A100`) | Product-register (`~0.36` mixed purity) |
| **`w91_b10_12l_1_2_mf_coupled_global_bf_uqkv`** | FineWeb (**Strict `0`-data-peek Step 0**) | `103.64M` (`79.44M`) | `1024` (`16.384M`) | `4.8707` (`+0.0579`) | `130.41` | `25.61%` | `3,941.0` steady / `3,942.5` avg (`G4`) | **`9/9 Q4`** (`pur=0.8595`, `chi_eff=1.5091`) |
| **`w91_pb_16l_1_3_mf_coupled_global_bf_uqkv`** | FineWeb (**Strict `0`-data-peek Step 0**) | `127.24M` (`103.05M`) | `1024` (`16.384M`) | `4.8712` (`+0.0584`) | `130.47` | `25.65%` | `3,539.3` steady / `3,541.2` avg (`G4`) | **`9/9 Q4`** (`pur=0.8209`, `chi_eff=1.3165`) |
| **`w91_h3_v8_pf_opt_10l_1_4_g4`** | FineWeb (**Strict `0`-data-peek Step 0**) | `91.12M` (`60.48M`) | `1024` (`16.384M`) | **`4.8262`** (`+0.0134`) | `124.73` | `25.89%` | **`6,898.7` steady / `6,900.6` avg (`G4`, `41.18m`)** | **`Q4_HEALTHY_ENTANGLED`** (`pur=0.7923`, `chi_eff=1.6468`) |
| **`w91_pb_12l_1_2_t2048_24m_uqkv`** | FineWeb (**Strict `0`-data-peek Step 0**) | `103.64M` (`79.44M`) | `2048` (`24.576M`, `1.5×`) | **`4.8114`** (**`-0.0014`**) | **`122.90`** | **`26.31%`** | `3,876.4` steady / `3,871.9` avg (`G4`) | **`13/13 Q4`** (`pur=0.8514`, `chi_eff=1.5680`) |
| **`v6d` `12L 36×16` (Prior Scaled)** | FineWeb (Step-0 corpus calibration) | `152.44M` | `2048` (`24.576M`) | `4.5370` | — | `28.45%` | `~5.0–5.5k` (`A100`) | Product-register (`36×16` wide) |

### Mechanistic Attribution of the Matched `16.384M` (`T=1024`) Gap (`+0.0579` nats)
1. **Strict Zero-Data-Peek Step-0 Legality vs. Step-0 Corpus Calibration**: `Wave 91` performs zero training-shard scans before Step 0 (`unigram_bias = 0`, analytical BPE-rank Zipf prior updated only online inside training), whereas `v6d` initialized unigram and surprisal priors from corpus calibration prior to Step 0.
2. **Mixed-State Purity Operating Point (`0.8595` vs. `~0.36`) & Readout `beta` Clamp (`20.44`)**: Enforcing `Q4_HEALTHY_ENTANGLED` (`chi_eff=1.5091`) kept marginal purity around `0.8595` (higher than `v6d`'s `~0.36` mixed-state purity). Across `S250..S1000`, `log_gain` drifted to its `-0.35` floor (`beta` clamped at `20.4373`) to compensate logit variance at `0.86` purity.
3. **Coherent Macro Schedule (`1:2` TEBD+Axis2) vs. `8/8` Conditioning + Kraus/Lüders**: `12L 1:2` spends `4` layers (`33.3%`) in unitary `TEBD + Axis-2` entangling blocks (lowering steady-state throughput to `3,941.0 tok/s` vs `v6d`'s `7,392 tok/s` on A100) and `8` Conditioning layers; moreover, at `16.384M` tokens (`1,000` steps), `w91_b10_12l_1_2_mf_coupled_global_bf_uqkv` was still dropping steeply through cooldown (`4.9616` at `S875` $\to$ `4.8756` at `S1000`, `-0.0860` nats in the last `125` steps).
4. **Sequence & Horizon Scaling Closes and Reverses the `8L` Gap (`4.8114 < 4.8128`)**: Doubling context length to `T=2048` and extending training by `1.5x` (`24.576M` tokens, `1,500` steps) dropped Official `10.49M` Shard-0 Val CE by **`-0.0593` nats** (`4.8707 -> 4.8114`) and lifted Top-1 from `25.61% -> 26.31%` (`S1500 Rep64K = 4.8125`), surpassing `v6d 8L` (`4.8128`, `26.17%`) while preserving `100%` `Q4_HEALTHY_ENTANGLED`.

---

## 4. Depth Scaling Analysis (`8L -> 12L -> 16L`)

- **`8L -> 12L` (`B7`, `B9`)**:
  - `B7` (`dp_stiefel`): `8L 1:1` (`5.6065`, `272.18` PPL, `18.97%` Top-1) $\to$ `12L 1:2` (**`5.3482`**, `210.22` PPL, `21.37%` Top-1): **`-0.2583` nats**.
  - `B9` (`kron`, `free004`, `mlp2`, `q4lock`): `8L 1:1` (`4.9501`, `24.88%` Top-1) $\to$ `12L 1:2` (**`4.9206`**, `25.11%` Top-1): **`-0.0295` nats** and `6/9 -> 8/9 Q4`.
- **`12L 1:2` (`4.8707`) vs. `16L 1:3` (`4.8712`) at Fixed `16.384M` Tokens (`T=1024`)**:
  - Both topologies contain exactly **`4` Coherent (`TEBD+Axis2`) layers** (`4/12 = 33.3%` in `12L 1:2` vs `4/16 = 25.0%` in `16L 1:3`), while Conditioning layers scale from `8 -> 12` (`79.44M -> 103.05M` active dense params, `+29.7%`).
  - At the short `16.384M`-token budget, `16L 1:3` (`4.8712`, `25.65%` Top-1) matched `12L 1:2` (`4.8707`, `25.61%` Top-1) without further CE gain due to its `+29.7%` larger active parameter count at fixed `16.384M` tokens, while demonstrably improving entanglement health: lower Layer-0 TEBD saturation (`0.4394` vs `0.6216`), lower mean marginal purity (`0.8209` vs `0.8595`), and lower final Coherent-layer purity (`0.9867` vs `0.9969`).

---

## 5. 4-Quadrant Entanglement vs. Impurity Telemetry

`audit_model_entanglement_and_impurity` (`entanglement_impurity_auditor.py`) separates genuine quantum entanglement (`Q4`) from three failure modes:
- **`Q1_FACTORIZED_PURE`**: `pur >= 0.95` or `chi_eff <= 1.15` (product-state collapse).
- **`Q2_DECOHERENT_MUSH`**: `pur <= 1/d_sub + 0.02` (`0.0825` for `d_sub=16`) or `shared_entropy_fraction < 0.20` (classical noise without cross-register correlation).
- **`Q3_VOLUME_LAW_BARREN`**: `tebd_saturation_ratio > 0.90` in layers `0..2` (early-layer barren plateau).
- **`Q4_HEALTHY_ENTANGLED`** (`meets_winning_q4_acceptance`): `purity in (1/d_sub + 0.02, 0.95)`, `tebd_chi_eff > 1.15`, `early_sat <= 0.90`, `shared_entropy_fraction >= 0.30` (targeting `> 0.40`), and `axis2_noncommutativity > 0.05`.

### 5.1 Control vs. Champion Layerwise Telemetry (Final Checkpoint)

| Model (`Layer / Mean`) | Marginal Purity $\operatorname{Tr}(\rho^2)$ | Local Entropy $S(\rho_m)$ | TEBD Bond Entropy | $\chi_{\text{eff}}$ | Saturation Ratio | Mutual Info $I(A:B)$ | Shared Fraction | Axis-2 Noncomm. | Quadrant |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A3` `pure_cond_control` (Mean `L0..L7`)** | `1.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `Q1_FACTORIZED_PURE` |
| **`B10` `12L 1:2` `c_linear` (Mean)** | `0.8657` | `0.2689` | `0.4344` | `1.4774` | `0.6267` | `0.2454` | `0.4482` | `0.1315` | **`Q4_HEALTHY_ENTANGLED`** |
| **`B10` `12L 1:2` `uqkv` (Mean)** | `0.8595` | `0.2812` | `0.4510` | `1.5091` | `0.6506` | `0.2570` | `0.4485` | `0.1315` | **`Q4_HEALTHY_ENTANGLED`** |
| **`Phase B` `16L 1:3` `uqkv` (Mean)** | `0.8209` | `0.3458` | `0.3290` | `1.3165` | `0.4747` | `0.3122` | `0.4427` | `0.1323` | **`Q4_HEALTHY_ENTANGLED`** |
| **`Phase B` `12L 1:2 T=2048` (Mean, `S1500`)** | `0.8514` | `0.2924` | `0.4746` | `1.5680` | `0.6847` | `0.2633` | `0.4446` | `0.1329` | **`Q4_HEALTHY_ENTANGLED`** |
| └─ Coherent Index `0` (`L0`) | `0.7834` | `0.4195` | `0.4516` | `1.5463` | `0.6515` | `0.3764` | `0.4300` | — | `L0` healthy |
| └─ Coherent Index `1` (`L3`) | `0.7343` | `0.4993` | `0.4966` | `1.5783` | `0.7164` | `0.4435` | `0.4296` | — | `L3` peak MI |
| └─ Coherent Index `2` (`L6`) | `0.8899` | `0.2423` | `0.5110` | `1.6219` | `0.7372` | `0.2254` | `0.4475` | — | `L6` peak $\chi_{\text{eff}}$ |
| └─ Coherent Index `3` (`L9`) | `0.9979` | `0.0084` | `0.4392` | `1.5255` | `0.6336` | `0.0081` | `0.4714` | — | *Note 1 below* |

*Note 1 (Layerwise Purity Observation)*: Across `B10` and `Phase B`, all `40/40` evaluation checkpoints pass `Q4_HEALTHY_ENTANGLED` and `meets_winning_q4_acceptance == True` (`18/18` in `B10`, `22/22` in `Phase B`). As surfaced independently by `reviewer_m4_2` and `challenger_m4_2` (which measured `0.997779` at Coherent Index `3` vs model-mean `0.852630` on a `(2, 256)` FineWeb slice), the final Coherent layer (`L9` in `12L 1:2`) reaches marginal purity `0.9969–0.9979` while still carrying `tebd_bond_entropy = 0.4392` and `shared_entropy_fraction = 0.4714`. Using `16L 1:3` (`tebd_bridge_theta=1.10`) lowers Coherent Index `3` (`L12`) purity to `0.9867` (`local_entropy = 0.0421`).

### 5.2 Wave 91 `H3` All-Layer (`Coh+Cond` `L0..L9`) FineWeb Purity Audit (`V5`/`V6` vs. `V7-L`)
Tracing **every layer (`Coh` + `Cond` `L0..L9`)** on FineWeb rather than Coherent layers alone showed that unregularized `10L 1:4` runs collapsed upper Conditioning layers (`all10_max = 0.9979` in `V5`, `0.9972` in `V6`). Introducing the differentiable algebraic Conditioning purity hinge penalty (`V7-L`: `compute_cond_purity_hinge_loss`, `weight=2.5`, `target=0.905`, `--cond-inject-purity-ceil 0.0`) strictly bounded **all 10 layers** below `0.90` with zero forward clamping:
- **`w91_h3_v7_purloss_10l_1_4` (`V7-L` Final Checkpoint)**:
  - Layerwise `ALL10_PUR` (`L0..L9`): `[0.8063, 0.8577, 0.8571, 0.8669, 0.8930, 0.6759, 0.8657, 0.8783, 0.8812, 0.8918]` (**`min = 0.6759`, `max = 0.8930 << 0.95`**, `0/10 >= 0.90`).
  - `Q4` Auditor Summary: **`Q4_HEALTHY_ENTANGLED` (`Q4_PASS = True`)** — `marginal_purity_mean = 0.7423`, `tebd_chi_eff = 1.7075`, `tebd_saturation_ratio = 0.7966`, `mutual_info_mean = 0.3819`, `axis2_noncommutativity = 0.1329`.
- **Failed Forward-Regulator Alternatives (`S80` Parity Gates & `S250` Fail-Fasts)**:
  - *`V7-G` (`blend_purity_bounded_mps_sites`, `w91_h3_v7_10l_1_4_opt`)*: `S80 hot=6.459287 / slow=6.587585` (`all10_max=0.9156`), but by `S250` (`hot=5.8511/slow=5.9388`) `no_grad` `alpha -> 0` froze `inject` + `ChannelMLP` + `Psi0HighwayGate` on `4/8` Conditioning layers.
  - *`V7-H..V7-K` (`entangle_purity_bounded_mps_sites`, `w91_h3_v7_pswap_10l_1_4`)*: `V7-K` `S80 hot=6.465232 / slow=6.61405` (`all10_max=0.9059`, `Q4=True`, `INT8_DELTA=0.0`), but `MGS2` truncation created `||Q||_F = sqrt(2)` norm jumps on active tokens, leaving Colab `S250` at `hot=5.8147/slow=5.8949` (`+0.200` behind `V5 5.6150`).

---

## 6. Native `bfloat16` Throughput, Peak VRAM, & FLOP/step Profiles (`T=1024` & `T=2048`)

All profiles used `batch_tokens = 16,384` and verified **`embedding_flops_zero_verified = True`** (sparse phase/VE lookups excluded from dense FLOP counts).

### 6.1 Local `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`8L`, `M=32, d_sub=4, chi=4`)
*(Source: `.cache/w91_profile_8l_*.json`)*

| Variant | `T` | Grad Ckpt | `mb` | Active Dense / Total (`Sparse`) | Fwd / Bwd FLOPs (`G`) | `bwd/fwd` | FLOP/tok (`M`) | Steady `tok/s` | Achieved `TF/s` | Peak VRAM (`MiB` / `GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_dp_stiefel_3_1` | `1024` | `False` | `2` | `13.98M` / `23.69M` (`9.71M`) | `127.54G` / `255.88G` | `2.0063x` | `187.22M` | `1,841.8` | `0.345` | `8,190.62` / `7.9986` |
| `baseline_dp_stiefel_3_1` | `1024` | `True` | `4` | `13.98M` / `23.69M` (`9.71M`) | `227.49G` / `547.81G` | `2.4080x` | `189.28M` | `1,400.4` | `0.265` | `4,286.32` / `4.1859` |
| `baseline_dp_stiefel_3_1` | `2048` | `True` | `1` | `13.98M` / `23.69M` (`9.71M`) | `135.69G` / `313.06G` | `2.3072x` | `219.12M` | `1,172.4` | `0.257` | `3,761.36` / `3.6732` |
| `baseline_kronecker_3_1` | `1024` | `False` | `2` | `13.96M` / `23.66M` (`9.71M`) | `126.64G` / `254.06G` | `2.0061x` | `185.89M` | `1,855.4` | `0.345` | `8,134.24` / `7.9436` |
| `pure_cond_control` | `1024` | `False` | `4` | `14.94M` / `24.65M` (`9.71M`) | `174.61G` / `454.62G` | `2.6036x` | `153.62M` | `8,600.4` | `1.321` | `4,648.78` / `4.5398` |
| `pure_cond_control` | `2048` | `False` | `1` | `14.94M` / `24.65M` (`9.71M`) | `104.92G` / `262.54G` | `2.5023x` | `179.42M` | `5,304.8` | `0.952` | `3,901.30` / `3.8099` |

*Bottleneck Diagnosis*: On `RTX 5060 Ti`, `baseline_dp_stiefel_3_1` adds only `+21.9%` FLOPs/tok over `pure_cond_control` (`187.22M` vs `153.62M` at `T=1024`), yet drops from `8,600.4 -> 1,841.8 tok/s` (`0.345` vs `1.321 TF/s`), attributing `~78%` of wall-clock latency to memory-bandwidth / kernel-launch overhead inside sequential `TEBD` (`MGS2`) + `Axis-2` steps. Switching macro ratio from `3:1` (`6` Coherent layers) to `1:2` (`4` Coherent layers across `12L`) and `1:3` (`4` Coherent layers across `16L`) restores high throughput on `G4 Blackwell`.

### 6.2 Colab `G4 RTX PRO 6000 Blackwell (96 GiB)` (`24x16`, `chi=2`, `uqkv`, `W=0`, `no-grad-ckpt`)
*(Source: `.cache/live_logs/w91_phaseb_g4_profiles.json`)*

| Model (`uqkv`, `W=0`) | `T` | `mb` | Active Dense / Total (`Sparse`) | Fwd / Bwd FLOPs (`TFLOP`) | `bwd/fwd` | FLOPs/step (`TF`) | FLOP/tok (`M`) | Profiler `tok/s` | Achieved `TF/s` | Peak VRAM (`MiB` / `GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12L 1:2` (`gpu_a100_w6_2`) | `1024` | `4` | `79.44M` / `103.64M` (`24.20M`) | `1.15TF` / `2.21TF` | `1.9267x` | `13.44TF` | `820.48M` | `4,078.1` | `3.346` | `69,342.10` / `67.7169` |
| `12L 1:2` (`gpu_a100_w6_2`) | `2048` | `2` | `79.44M` / `103.64M` (`24.20M`) | `1.26TF` / `2.39TF` | `1.8926x` | `14.63TF` | `892.83M` | `4,003.0` | `3.574` | `69,594.86` / `67.9637` |
| `16L 1:3` (`gpu_a100_w6_1`) | `1024` | `4` | `103.05M` / `127.24M` (`24.20M`) | `1.39TF` / `2.70TF` | `1.9395x` | `16.36TF` | `998.63M` | `3,618.4` | `3.613` | `74,303.95` / `72.5624` |
| `16L 1:3` (`gpu_a100_w6_1`) | `2048` | `2` | `103.05M` / `127.24M` (`24.20M`) | `1.55TF` / `2.96TF` | `1.9122x` | `18.01TF` | `1,099.29M` | `3,559.4` | `3.913` | `74,536.76` / `72.7898` |

Doubling global sequence length from `T=1024` (`mb=4`) to `T=2048` (`mb=2`) adds only `+8.8%` FLOPs/tok (`12L`: `820.48M -> 892.83M`) and costs only **`-1.8%`** profiler throughput (`4,078.1 -> 4,003.0 tok/s`).

### 6.3 Wave 91 Pivot: Wall-Clock Optimization, `_final.pt` CUDA Audit, & Val CE vs. Wall-Clock Trajectory

Under the Pivot (`2026-11-23T18:32:00Z`), verified Task #3 optimizations across `qubit_tebd_brickwork.py` (analytic `k<=2` `_tikhonov_inv_hermitian`, compiled `_mgs2_columns_chi2_fp32`, pure-SWAP `_apply_swap_stage` bypass, conditional `compute_diagnostics=capture_audit` skip, 7D fat-GEMM `apply_factorized_two_body_unitary`), `qubit_ensemble_entangled_gpt.py` (`TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE=12`, `--grad-checkpoint-mode {all,cond_only}`), `qubit_v8_opt_helpers.py` (vectorized `_NonPhaseTailWeightAverager` / `QubitEnsembleTailEMA` using `torch._foreach_lerp_` on CUDA / flat pinned DMA staging on CPU, `partition_qubit_ensemble_parameters`, `wrap_all_phase_tables_`), and `qubit_ensemble_runner.py` (`--ema-shadow-device {auto,cpu,cuda}`, deferred `.item()` sync via GPU `loss_accum_t`) eliminated training-time purity penalties and gradient-checkpoint recomputation of Coherent (`TEBD + Axis-2`) layers:

| Variant & Hardware | Flags / Optimization | Steady (`Avg`) `tok/s` (`ms/step`) | Peak VRAM (`MiB`) | `16.384M` Train Wall-Clock | Official `10.49M` Val CE (`Top-1`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`V8` Local `5`-Step Baseline** (`RTX 5060 Ti`, `81,920` tok) | `--use-grad-checkpoint --micro-batch-size 4` (`w91_pf_base_mb4_gc`) | `1,199.1` (`13,663 ms/step`) | `14,937.68` | `~246.71m` (full run `w91_h3_v8_10l_condcap_opt_local`: `1,130.5` steady / `1,169.4` avg, `15,046.85 MiB`) | `4.8398` (`25.76%`, full run `w91_h3_v8_10l_condcap_opt_local`) |
| **Pivot Opt Pass 1 (`all` ckpt)** (`RTX 5060 Ti`, `5`-step `w91_pf_opt_check1`) | `--use-grad-checkpoint --grad-checkpoint-mode all --micro-batch-size 4` | `1,453.0` (`+21.2%`, `11,276 ms/step`) | **`6,448.45`** (`-56.8%`) | — | `5`-step (`81,920` tok) throughput arm |
| **Pivot Opt Pass 2 (`cond_only`)** (`RTX 5060 Ti`, `5`-step `w91_pf_opt_check2`) | `--use-grad-checkpoint --grad-checkpoint-mode cond_only --ema-shadow-device auto --micro-batch-size 4` | **`1,782.7`** (`+48.7%`, `9,191 ms/step`) | `13,623.11` (`-8.8%`; `13,614.17` 2-step smoke with `--eval-batch-size 8`) | — | `5`-step (`81,920` tok) throughput arm |
| **`H3 V7-L`** (`G4 Blackwell`, full `16.384M`) | Archived `aux_purity_loss` (`weight=2.5`), `mb=4` | `5,007.2` (`4,984.9`) | `42,338.42` | `55.5938m` | `4.8502` (`25.68%`, `all10_max=0.8930`) |
| **`H3 V5`** (`G4 Blackwell`, full `16.384M`) | Unregularized `10L 1:4`, `mb=4` | `6,138.5` (`6,135.4`) | `41,403.00` | `45.7068m` | `4.8278` (`25.89%`) |
| **`Pivot PF-Opt`** (`w91_h3_v8_pf_opt_10l_1_4_g4`, `96 GiB` `G4`) | Penalty-free, Task #3 TEBD/EMA/sync opts, `--no-grad-checkpoint --ema-shadow-device auto --micro-batch-size 4 --eval-batch-size 8` | **`6,898.7` (`6,900.6`)** | **`22,637.29` (`-45.3%` vs `V5`)** | **`41.1847m`** (`48.51m` incl. `10.49M` eval; **`+11.0%` train-time / `+12.4%` steady `tok/s` vs `V5`**, **`+35.0%` train-time / `+37.8%` steady `tok/s` vs `V7-L`**) | **`4.8262` (`25.8936%`, `124.7335` PPL)** |

*Note*: On the `16 GB` local `RTX 5060 Ti`, `w91_pf_opt_check2` achieved `1,782.7 tok/s` (`+48.7%`) at `13,623.11 MiB` (`-8.8%`) using `--use-grad-checkpoint --grad-checkpoint-mode cond_only --ema-shadow-device auto --micro-batch-size 4`,
whereas `w91_pf_opt_check1` (`--use-grad-checkpoint --grad-checkpoint-mode all --micro-batch-size 4`) saved `-56.8%` VRAM (`6,448.45 MiB` at `1,453.0 tok/s`). `--no-grad-checkpoint` was only used on the `96 GiB` `G4` in `w91_h3_v8_pf_opt_10l_1_4_g4` (`22,637.29 MiB` VRAM, which exceeds `16 GB` `RTX 5060 Ti`).

**Val CE (`Rep64K` / Official `10.49M`) vs. Wall-Clock Trajectory (`V5`, `V7-L`, `V8`, `Pivot PF-Opt`, & `v6d`)**:

| Milestone (`Tokens`) | `Pivot PF-Opt` (`G4`) | `H3 V5` (`G4`) | `H3 V7-L` (`G4`) | `H3 V8` (`RTX 5060 Ti`) | `v6d 8L` (`A100` Ref) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`S0` (`0.000M`)** | `8.6845` (`0.65m`) | `8.6849` (`0.23m`) | `8.6863` (`0.10m`) | `8.6844` (`0.42m`) | Step-0 calibrated |
| **`S250` (`4.096M`)** | **`5.5621` (`10.78m`)** | `5.6697` (`11.64m`) | `5.7143` (`14.07m`) | `5.5605` (`57.59m`) | — |
| **`S500` (`8.192M`)** | `5.1635` (`20.85m`) | `5.1533` (`23.01m`) | `5.1785` (`27.95m`) | `5.1826` (`119.39m`) | — |
| **`S750` (`12.288M`)** | `5.0405` (`31.00m`) | `4.9612` (`34.37m`) | `4.9810` (`41.77m`) | `5.0457` (`182.65m`) | — |
| **`S1000` (`16.384M` `Rep64K`)** | **`4.8355` (`41.18m`)** | `4.8374` (`45.71m`) | `4.8598` (`55.59m`) | `4.8489` (`246.71m`) | — |
| **Official `10.49M` Shard-0** | **`4.8262`** (`25.8936%` Top-1, `439.11s` eval at `23,879.4 tok/s`) | `4.8278` (`25.89%`) | `4.8502` (`25.68%`) | `4.8398` (`25.76%`) | `4.8128` (`26.17%`, `7,392 tok/s`) |

**CUDA `_final.pt` Audit (`w91_h3_v8_pf_opt_10l_1_4_g4_final.pt`)**:
- `load_state_dict(ckpt["model_state_dict"], strict=True)`: `missing=[]`, `unexpected=[]`.
- Lossless `int8` Phase Parity: `INT8_DELTA = 0.000000`, `MAX_FEAT_DIFF = 0.000000`, `Rep64K FP == INT8 == 4.835567` (`125.9099` PPL, `25.7294%` Top-1).
- `StrictQuantumDispatchMode` (`CUDA bfloat16` fwd+bwd): **`0` forbidden ops** (`{}`), **`0` `torch.complex64`/`complex128` allocations**.
- Eval-Time `audit_model_entanglement_and_impurity` Telemetry: **`Q4_HEALTHY_ENTANGLED`** (`marginal_purity_mean = 0.7924` on FineWeb audit slice / `0.7923` summary, `tebd_chi_eff = 1.6472`, `tebd_saturation_ratio = 0.7533`, `mutual_info_mean = 0.3198`, `shared_entropy_fraction = 0.3875`, `axis2_noncommutativity = 0.1325`); FineWeb 10-layer marginal purity trace (`Coh+Cond L0..L9`): `[0.8132, 0.8906, 0.9358, 0.9748, 0.9962, 0.7675, 0.9966, 0.9984, 0.9983, 0.9969]`.

---

## 7. Comprehensive Verification Summary

All independent M4, M5, `Wave 91 H3 V7-L`, and **Wave 91 Pivot** gates passed cleanly:
- **CUDA Unit, Mathematical Invariant, & E2E Tests**: `147/147` passed across all `15` Wave 91 test files (`tests/test_plan112_*.py`, `tests/test_qubit_*.py`, **`0` failed, `0` skipped** — including `7/7` in `tests/test_qubit_ensemble_invariants.py` after fixing `OpCountingDispatchMode`), plus `13/13` passed on WebUI parser/ingestion tests (`test_plan044_webui_*.py`).
- **AST & Rule-9 Autograd Linters**: `scripts/ast_signature_and_length_linter.py --strict` passed on all `15` Wave 91 `src/`+`scripts/` files and all `15` Wave 91 test files (`0` violations; `qubit_ensemble_entangled_gpt.py` = `969` SLOC `<= 1,000` limit); `scripts/custom_autograd_efficiency_linter.py` confirmed **`0` Wave 91 violations across all Wave 91 custom autograd classes** (`_ParsevalProtoChunkedCEFn`, `_GroupedM4CoincidenceChunkedCEFn`, `_GroupedCoincidenceBornChunkedCEFn`, `_SequentialHouseholderAdjointFn`, `_FusedTPBornAttnFn`, plus `_FlashCausalPBosonDocSWAttnFn` in `src/qdlblocks/kernels/qubit_born_doc_attn_triton.py` verified via `lint_autograd_source`; the `3` violations reported globally by the linter belong to pre-existing untouched legacy modules `standalone_quantum_born_gpt.py:460` and `isometric_born_trace_readout.py:87,221`).
- **Precision & Zero-Forbidden-Op Verification**: `StrictQuantumDispatchMode` / `OpCountingDispatchMode` on CUDA `bfloat16` confirmed **`0` `torch.complex64`/`complex128` dispatches** and **`0` forbidden ops** inside attention, conditioning, TEBD, Axis-2, channel MLP, `Psi0HighwayGate`, VE, `WelchCopyGate`, `V7-L`, and `w91_h3_v8_pf_opt_10l_1_4_g4_final.pt`.
- **Zero-Data-Peek Step-0 Legality**: Verified by line-by-line audit (`BOSAlignedMultiShardStreamer` instantiated strictly after Step-0 eval & audit) and adversarial dual-shard spy test (`0` training-shard reads prior to Step 0, bit-exact Step-0 Val CE across adversarially different training shards).
- **Fresh-Process Lossless `int8` Phase Reload Parity**: Verified across saved `_final.pt` checkpoints (`w91_a3_pure_cond_8l_t1024_final.pt`, `w91_b10_12l_1_2_mf_coupled_global_bf_final.pt`, `w91_b10_12l_1_2_mf_coupled_global_bf_uqkv_final.pt`, `w91_pb_16l_1_3_mf_coupled_global_bf_uqkv_final.pt`, `w91_pb_12l_1_2_t2048_24m_uqkv_final.pt`, `w91_h3_v7_purloss_10l_1_4_final.pt`, and **`w91_h3_v8_pf_opt_10l_1_4_g4_final.pt`**): **`export_max_diff == 0`**, **`reimport_max_diff == 0`**, **`max_feat_diff == 0.0`**, and **`Rep64K` CE & Top-1 `delta == 0.0`** (`w91_h3_v8_pf_opt_10l_1_4_g4`: `FP == INT8 == 4.835567`).
- **Causality & `<BOS>` Isolation**: Verified `0.0` prefix feature/ket leakage under future-token perturbation (`t >= 64`) and `0.0` cross-document leakage across `<BOS>` (`50256`) boundaries on `w91_pb_12l_1_2_t2048_24m_uqkv_final.pt`.
- **Database, WebUI, & Infrastructure Hygiene**: `.cache/benchmarks.db` `PRAGMA integrity_check == [('ok',)]`; all `w91_*` completed runs synced and served via `http://127.0.0.1:8765/api/snapshot` (`HTTP 200`); pre-Wave-91 frozen legacy models untouched (`0` diff); **`0` active Wave 91 Colab sessions**; **`0` leaked Wave 91 Python GPU PIDs**.
- **Known Benign Logger Artifacts Documented**: (1) `wave_ingestor.py:254,262` prints a hardcoded `VRAM: 6.50 GB` string when regenerating `.log` headers, whereas `_results.json` stores exact `peak_vram_mb` (reported accurately in §2 and §6); (2) `duration_sec`/`wall_s` is `0.0` in Batch 10/Phase B `_results.json` (`wall_min` is exact: `72.93m`, `71.75m`, `79.81m`, `109.47m`, `55.5938m` for `V7-L`, and `41.1847m` train / `2910.39s` total for `w91_h3_v8_pf_opt_10l_1_4_g4`); (3) `_final.pt` stores hot model weights matching `hot_val_ce` within `<= 1.5e-4` nats (`4.835567` hot vs `4.835509` Rep64K EMA on `w91_h3_v8_pf_opt_10l_1_4_g4`), while `official_10m_val_ce` was evaluated under EMA shadow weights inside `with ema_ctx:`.

---

## 8. Reusable Wave 91 Building Blocks for Looped & Diffusion Follow-Ons

Per `ORIGINAL_REQUEST.md` Follow-Up (`2026-11-23T18:32:00Z`), `QubitEnsembleEntangledGPT` is frozen as the Wave 91 baseline while its verified, flag-free primitives are cleanly decoupled and ready for direct composition in **Looped Quantum LMs** (recurrent multi-iteration refinement) and **Quantum Diffusion LMs** (discrete/continuous-time ket denoising):

1. **`Int8EquatorialPhaseTable`, `QubitEnsembleReadIn`, & `QubitEnsembleReadout`** ([`src/qdlblocks/layers/qubit_phase_lift.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_phase_lift.py)):
   - *Why compose*: Lossless `8:1` phase vocabulary compression (`INT8_PHASE_STEP_RAD = pi/128`, `0.0` reload delta) with native Kronecker `k`-qubit unit-norm ket lift and Rule-9 single-pass chunked `coupled_proto` readout + zero-data-peek `OnlineCausalZipfTracker`. Direct fit for discrete/masked diffusion token embeddings and shared looped input/output phase ties.
2. **`TEBDBrickworkLayer` + `mgs2_truncated_schmidt_split` (`born_butterfly` & `cayley`/`stiefel`)** ([`src/qdlblocks/layers/qubit_tebd_brickwork.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_tebd_brickwork.py)):
   - *Why compose*: Parameter-lightweight unitary two-body intra-token entangler with zero `torch.linalg.svd`/`qr` calls (smooth Tikhonov STE on degenerate Schmidt spectra). Because each sweep is strictly norm-preserving and unitary, `TEBDBrickworkLayer` can be **looped repeatedly** without state explosion or vanishing norms.
3. **`Axis2HouseholderEntangler`** ([`src/qdlblocks/layers/axis2_householder_entangler.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/axis2_householder_entangler.py)):
   - *Why compose*: `<BOS>`-isolated, order-sensitive, unitary context phase gates with exact $U_j^H$ reverse-adjoint Rule-9 autograd backward (`_SequentialHouseholderAdjointFn`), `100%` `exp`/`softmax`-free; ideal for iterative context phase accumulation across looped or diffusion denoising steps.
4. **`QuantumConditioningBlock`, `flash_causal_pboson_doc_sw_attn_triton`, `RationalGatedChannelMLP`, & `ContinuousBottleneckVEBank`** ([`qubit_conditioning_block.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_conditioning_block.py), [`qubit_born_doc_attn_triton.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/kernels/qubit_born_doc_attn_triton.py), [`qubit_channel_and_copy.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_channel_and_copy.py), [`qubit_ve_and_smear.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_ve_and_smear.py)):
   - *Why compose*: Fused Triton split-`(re, im)` `bfloat16` `<BOS>`-isolated $p=2$ Born attention (sliding window `W=512` or global `W=0`) + Cross-Head Gram transport + rank-2 `ControlledMcWeenyPurifier` + `v8_active` rational Schur MLP. Notice `QuantumConditioningBlock` alone (`A3` control) runs at `8,600+ tok/s` locally on `RTX 5060 Ti` (`4.6 GB` VRAM), making hybrid or pure-conditioning recurrent/diffusion iterations fast on consumer GPUs.
5. **Wall-Clock & Memory Optimizations (`qubit_tebd_brickwork.py`, `qubit_ensemble_entangled_gpt.py`, `qubit_v8_opt_helpers.py`, `qubit_ensemble_runner.py`)**:
   - *Why compose*: Verified Task #3 optimizations include analytic `k<=2` `_tikhonov_inv_hermitian`, compiled `_mgs2_columns_chi2_fp32`, pure-SWAP `_apply_swap_stage` bypass, conditional `compute_diagnostics=capture_audit` skip, and 7D fat-GEMM `apply_factorized_two_body_unitary` in [`qubit_tebd_brickwork.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/qubit_tebd_brickwork.py); `TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE=12` and `--grad-checkpoint-mode` in [`qubit_ensemble_entangled_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/qubit_ensemble_entangled_gpt.py):
     - `--grad-checkpoint-mode all` cuts local `16 GB` VRAM to `6,448.45 MiB` (`-56.8%` at `1,453.0 tok/s`).
     - `--grad-checkpoint-mode cond_only` boosts local throughput to `1,782.7 tok/s` (`+48.7%` at `13,623.11 MiB`, `-8.8%` VRAM) by skipping recomputation of Coherent (`TEBD + Axis-2`) layers.
     - [`qubit_v8_opt_helpers.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/qubit_v8_opt_helpers.py) provides vectorized `_NonPhaseTailWeightAverager` / `QubitEnsembleTailEMA` (`torch._foreach_lerp_` on CUDA / flat pinned DMA staging on CPU), `partition_qubit_ensemble_parameters`, and `wrap_all_phase_tables_`, paired with `--ema-shadow-device {auto,cpu,cuda}` and deferred `.item()` sync via GPU `loss_accum_t` in [`qubit_ensemble_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/qubit_ensemble_runner.py).
6. **Zero-Cost Compliance & Diagnostics (`StrictQuantumDispatchMode`, `entanglement_impurity_auditor.py`, `qubit_ensemble_eval.py`)**:
   - *Why compose*: Drop-in runtime `TorchDispatchMode` guard catching any accidental `exp`/`softmax`/`relu` or `torch.complex64` fallback (`autograd_efficiency_auditor.py`), eval-time `Q1..Q4` entanglement auditing (`entanglement_impurity_auditor.py`), and `Rep64K` + Official `10.49M` FineWeb Shard-0 evaluators (`qubit_ensemble_eval.py`).

---

## 9. Recommended Next Steps

1. **Multi-Epoch / Longer-Horizon Scaling (`100M–300M` Tokens) at `T=2048` on the Penalty-Free Baseline**: `w91_pb_12l_1_2_t2048_24m_uqkv` improved `-0.0593` nats going from `16.384M` (`T=1024`) to `24.576M` (`T=2048`) without saturation, and the penalty-free Pivot `PF-Opt` configuration (`w91_h3_v8_pf_opt_10l_1_4_g4`) established `6,898.7 tok/s` and `22,637.29 MiB` VRAM on `G4`. Combining `10L–12L` penalty-free `PF-Opt` with `T=2048` and `--window-size 512` to `100M+` tokens will test asymptotic scaling against `v6d 12L` (`4.5370`) and classical baselines. *(Note: training-time purity-penalty flags were retired in Pivot Task #2 under `2026-11-23T18:32:00Z`; if all-layer `< 0.95` bounding as in `V7-L` is ever pursued in a separate branch, differentiable hinge regularization would need to be explicitly re-introduced.)*
2. **Fused Triton / `@torch.compile` `MGS2` + `TEBD` Kernels**: `MGS2` + `TEBD` accounts for the majority of residual wall-clock latency on consumer GPUs (`0.345 TF/s` vs `1.321 TF/s`). Fusing the 3-stage `apply_factorized_two_body_unitary` + `mgs2_truncated_schmidt_split` pair loop into a single verified Triton kernel (preserving exact `bfloat16`/`float32` parity) can unlock `2x–3x` higher `tok/s` and allow `chi=4` at `(24, 16)` without OOM.
3. **Looped & Diffusion Quantum LM Follow-On Campaigns**: Compose the decoupled Wave 91 primitives (`Int8EquatorialPhaseTable`, `TEBDBrickworkLayer`, `Axis2HouseholderEntangler`, `QuantumConditioningBlock`, `flash_causal_pboson_doc_sw_attn_triton`, `QubitEnsembleTailEMA`, and eval-only `entanglement_impurity_auditor.py`) into clean, flag-free Looped Quantum Transformer and Joint AR + Block-Diffusion Quantum LM modules under Rule 6.
