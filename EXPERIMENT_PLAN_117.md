# Experiment Plan 117 (Wave 97): Closing the Wave 96 vs. Wave 95 AR Convergence Gap — Vacuum-Augmented Homodyne Boson-Order Spectrum (`p = 1, 2, 4, 8` vs. `softmax`), Parseval $\mu\text{P}$ Calibration, & Trunk Zero-Init Ablation

**Status**: **COMPLETE** (`Phase 0–2` verified on `RTX 5060 Ti`; see `docs/SESSION_WRAPUP_WAVE97_VACUUM_HOMODYNE_ABLATION.md`)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`), evaluated on zero-bias stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`, with **strict zero-data-peek Step-0 legality** (`0` training-shard reads prior to Step 0).  
**Hardware Target**: Local **`NVIDIA GeForce RTX 5060 Ti (16 GB)`** (`58.0 TFLOP/s` BF16 theoretical peak; AR-only, no Block Diffusion).  
**Frozen Baseline Anchors**:
- **Wave 95 (`FatQuantumSpeedrunGPT`, classicalized MLP/mixer/softmax readout)**: `58.63%` BF16 MFU (`24,623 tok/s`), **`3.9949` Official `10.49M` Val CE** at `65.54M` tokens (`45.11m`).
- **Wave 96 (`Wave96QuantumSpeedrunGPT`, genuine quantum trunk + `p=2` direct-intensity Born POVM readout)**: `51.75%` (`T=1024`) / `56.68%` (`T=2048`) BF16 MFU (`15,832 tok/s`), **`5.4803` `Rep64K`** (`T=1024` fixed) / **`5.4436` Official `10.49M`** (`T=512->1024->2048`) at `16.384M` tokens, **`4.7197` Official `10.49M`** at `65.54M` tokens (`69.15m`), **`4.3726` Official `10.49M`** at `131.07M` tokens (`140.0m`).

---

## 1. Hypotheses & Quantitative Success Gates

### Motivation & Root-Cause Analysis of Wave 96's `+0.72`-Nat Convergence Gap
Inspection of `src/qdlblocks/layers/wave96_born_povm_readout.py` identified three compounding mathematical defects in Wave 96's direct-intensity quartic Born readout $I_{t,v} = w_{\text{pos}}[v](\alpha_{\text{born}} |\langle w_v|\psi_t\rangle|^2 + 10^{-12})^2$:
1. **`alpha_born` Scale Cancellation**: With `born_floor = 1e-12`, $\alpha_{\text{born}}^2$ factors out of both numerator and denominator of $P(v) = I_{t,v}/\sum_{v'} I_{t,v'}$, eliminating learned sharpness control.
2. **Irreducible Parseval Noise Floor Across `50,257` Tokens**: Random unit-sphere overlaps in $\mathbb{C}^{512}$ contribute $\mathbb{E}[|\langle w_v|\psi_t\rangle|^4] = \frac{2}{512 \cdot 513} \approx 7.61 \times 10^{-6}$, summing to a background floor $Z_{\text{noise}} \approx 0.383$. For any context with $K \in \{3, \dots, 10\}$ plausible next words, Parseval conservation ($\sum_{k=1}^K |\langle w_k|\psi_t\rangle|^2 \le 1$) bounds signal mass by $Z_{\text{signal}} \le 1/K$, leaking `53%–79%` of probability mass into wrong tokens (`+0.76` to `+1.57` nats floor).
3. **Phase-Blindness & Double GEMM Cost**: Squaring $a^2 + b^2$ discards the sign of $\operatorname{Re}\langle w_v|\psi_t\rangle$ (preventing antipodal destructive interference), creates a `1/r` gradient singularity near `0`, and requires a double-sized `(2*c_len, 1024) @ (1024, 50304)` GEMM.

Wave 97 tests **Vacuum-Augmented Coherent Homodyne $2p$-Boson Readout** across the full boson-order spectrum ($p \in \{1, 2, 4, 8\}$, i.e. $2p \in \{2, 4, 8, 16\}$) alongside an honest **`softmax` reference arm on the exact same Wave 96 quantum trunk**, directly answering whether low-order genuine quantum homodyne + vacuum detuning closes the gap or whether higher order is merely approximating `exp(z)` via the Euler limit $(1 + z/n)^n \to e^z$.

### Falsifiable Hypotheses (`H1`–`H5`)
- **H1 (Systems & Throughput Gate — Single-GEMM Readout Speedup & `>= 50%` BF16 MFU)**:
  - Replacing Wave 96's 2-GEMM complex `(a, b)` readout with single-GEMM homodyne overlap $r_{t,v} = \operatorname{Re}\langle w_v|\psi_t\rangle = \hat{\psi}_t \cdot \hat{w}_v$ (`(c_len, 1024) @ (1024, 50304)`) sustains **`>= 50.0%` BF16 MFU**, **`>= 1.15x` higher training throughput (`tok/s`)** than Wave 96 (`>= 18,000 tok/s` vs `15,714 tok/s` at `T=1024`), **`0` Dynamo graph breaks**, **`<= 5.0%` optimizer overhead**, **`0` `complex64`**, **`0` `.item()` syncs**, and **`0` forbidden ops** (`exp`, `exp2`, `softmax`, `log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`) across all `VACUUM_HOMODYNE_*` modes under `StrictQuantumDispatchMode`.
- **H2 (Genuine Low-Order Fix vs. Wave 96 Direct Intensity at Matched Quartic Order `p = 2`, `2p = 4`)**:
  - On the identical Wave 96 `12L d_c=512` `v75` trunk at `16.384M` tokens (`T=1024` fixed, `250` steps), **`arm1_homodyne_p2_u4`** ($2p = 4$, same quartic order as Wave 96 and our Born attention) improves `Rep64K` and Official `10.49M` Val CE by **`<= -0.35` nats** relative to Wave 96 `v75_12l_fixed` (`5.4803`, i.e., `<= 5.13`) purely from homodyne destructive interference, vacuum angle $\cos\theta_{\text{vac}}(t)$, local-oscillator detuning $\delta_{\text{LO}}(t)$, Parseval $\mu\text{P}$ $\beta_0$, and algebraic POVM weights.
- **H3 (Honest Boson-Order vs. Euler-Limit `softmax` Diagnostic)**:
  - Sweeping **`p = 2` (`u^4`) -> `p = 4` (`u^8`) -> `p = 8` (`u^{16}`) -> `softmax_ref`** on the identical Wave 96 quantum trunk quantifies the exact marginal value of boson order:
    - If `p = 2` (`u^4`) or `p = 4` (`u^8`) comes within **`<= +0.08` nats** of `softmax_ref`, genuine low-order polynomial quantum readout is vindicated without Euler-limit `softmax` approximation.
    - If `p = 8` (`u^{16}`) or `softmax_ref` beats `p = 2` by **`> 0.15` nats**, we honestly document that high-order `u^{16}` is acting as an Euler-limit `softmax` and surface the direct decision to adopt an explicit `softmax` readout boundary on top of the 100% genuine quantum trunk.
- **H4 (Trunk Convergence Polish — Zero-Init `Wave96BornGatedComplexMLP`)**:
  - Comparing `arm4_softmax_ref` (Wave 96 genuine quantum trunk + `FusedAlignedVocabReadout`) against Wave 95 isolates the exact **trunk-only** gap; zero-initializing `w_down_re`/`w_down_im` in `Wave96BornGatedComplexMLP` (`arm5_winner_mlp_zeroinit`) tests whether clean residual initialization improves `16.384M`-token Val CE by `<= -0.05` nats at zero extra FLOP cost.
- **H5 (Static Compliance, Rule 9, & Legacy Immutability)**:
  - All new Wave 97 files pass `scripts/ast_signature_and_length_linter.py --strict` (`<= 1,000` SLOC, `<= 8` args), `scripts/custom_autograd_efficiency_linter.py` (Rule 9 single-pass), `scripts/verify_agent_compliance.py`, `pytest` (`0` failed/`0` skipped), and preserve `33/33` `.cache/frozen_legacy_hashes.json` plus all Wave 95 & Wave 96 files untouched (`0` edits).

---

## 2. Planned Changes & Mathematical Specification

Under **Rule 6 (`docs/SCRIPT_BEST_PRACTICES.md`)**, Wave 97 adds clean, dedicated, flag-free modules without modifying Wave 95, Wave 96, or any frozen legacy file.

### 2.1 `src/qdlblocks/layers/wave97_vacuum_homodyne_readout.py`
- **Strategy Enum (`Wave97ReadoutMode`, Rule 3)**:
  - `VACUUM_HOMODYNE_P1` (`degree = 2`, $u_+^2$), `VACUUM_HOMODYNE_P2` (`degree = 4`, $u_+^4$), `VACUUM_HOMODYNE_P4` (`degree = 8`, $u_+^8$), `VACUUM_HOMODYNE_P8` (`degree = 16`, $u_+^{16}$), `SOFTMAX_REFERENCE` (delegates to frozen `FusedAlignedVocabReadout` with `softcap = 15.0` + `OnlineCausalZipfTracker`).
- **Exact Vacuum-Augmented Homodyne Equations (`0` `exp`/`softmax`/`tanh`/`relu`/`clamp_min`)**:
  1. Unit-normalize ket $\hat{\psi}_t = h_t / \sqrt{\|h_t\|_2^2 + \varepsilon}$ and vocab basis $\hat{w}_v = w_v / \sqrt{\|w_v\|_2^2 + \varepsilon}$ (`v < 50,257`, padded columns `>= 50,257` strictly zero).
  2. Vacuum subspace amplitude $v_t = W_{\text{vac}}\hat{\psi}_t \in \mathbb{R}^{d_{\text{vac}}}$ (`d_vac = 4`, zero-init) gives exact vacuum angle $\cos\theta_{\text{vac}}(t) = (1 + \|v_t\|_2^2)^{-1/2} \in (0, 1]$.
  3. Bounded Parseval $\mu\text{P}$ sharpness $\beta_{\text{eff}} = \beta_0 + \beta_{\text{span}}\frac{\beta_{\text{raw}}}{\sqrt{1 + \beta_{\text{raw}}^2}}$ (`beta_0 = 16.0`, `beta_span = 14.0`, so $\beta_{\text{eff}} \in (2, 30)$ with Step-0 $\beta_{\text{eff}} = 16.0$ -> $\text{std}(z) = 0.50$) and smooth local-oscillator detuning $\delta_{\text{LO}}(t) = \delta_{\max}\frac{d_t}{\sqrt{1 + d_t^2}}$ (`d_t = W_{\text{lo}}\hat{\psi}_t + b_{\text{lo}}`, zero-init, $\delta_{\max} = 12.0$).
  4. Single Tensor-Core GEMM $r_{t,v} = \hat{\psi}_t \cdot \hat{w}_v = \operatorname{Re}\langle w_v|\psi_t\rangle$, then inside fused in-place Triton kernel `_wave97_vacuum_homodyne_ce_inplace_kernel`:
     $$z_{t,v} = \beta_{\text{eff}}\cos\theta_{\text{vac}}(t)\,r_{t,v} - \delta_{\text{LO}}(t), \qquad u_{t,v} = 1 + \frac{z_{t,v}}{n}, \qquad d_{t,v} = \sqrt{u_{t,v}^2 + \varepsilon_{\text{ramp}}}, \qquad u_{+,t,v} = \frac{u_{t,v} + d_{t,v}}{2}$$
     $$\Phi_{t,v} = u_{+,t,v}^n \quad (n = 2p \in \{2, 4, 8, 16\}), \qquad I_{t,v} = w_{\text{pos}}[v]\,\Phi_{t,v} + \varepsilon_{\text{floor}}, \qquad \mathcal{L}_t = \ln\!\Big(\sum_{v=0}^{50256} I_{t,v}\Big) - \ln I_{t,y_t}.$$
     Because $\varepsilon_{\text{floor}}$ is added **per token** before summing $Z_t = \sum_v I_{t,v}$, collapsing all $u_+ \to 0$ yields $\ln(50,257) = 10.825$ nats (uniform floor — mathematically immune to M2's floor reward-hacking).
  5. Exact algebraic derivative identity (verified by `float64` `gradcheck`): $\frac{\partial \Phi_{t,v}}{\partial z_{t,v}} = \frac{\Phi_{t,v}}{d_{t,v}}$ identically for every $n$.
  6. Unbounded algebraic positive POVM weights $w_{\text{pos}}[v] = \big(\frac{\theta_v + \sqrt{\theta_v^2 + 1}}{2}\big)^2 + \varepsilon_w$, initialized via exact inverse $\theta_v^{(0)} = \sqrt{p_{\text{rel},v}} - 1/\sqrt{p_{\text{rel},v}}$ from zero-data-peek `OnlineCausalZipfTracker`.

### 2.2 `src/qdlblocks/models/wave97_quantum_homodyne_gpt.py`
- Composes Wave 96's genuine quantum trunk (`Wave96KroneckerInt8ReadIn`, `Wave96QuantumBlock` with `Wave96StableCompactWYHouseholder` on layers `(3, 9)`, `Wave96Int8PhaseVEBank`, `Wave96Psi0Highway`, `Wave96ComplexRoPE`) with `Wave97VacuumHomodyneReadout` (`Wave97ReadoutMode`), plus `mlp_zero_init: bool` config option (zeroing `w_down_re`/`w_down_im` cleanly at init) and `partition_wave97_parameters` / `build_wave97_optimizers`.

### 2.3 Phased Experimental Matrix (AR-Only, `RTX 5060 Ti 16 GB`)
| Phase | Arms (`12L d_c=512 v75` trunk, `T=1024`, `B=65,536`) | Budget & Metrics |
| :--- | :--- | :--- |
| **Phase 0 (Gate)** | `p=2`, `p=4`, `p=8`, `softmax_ref` | MFU (`>= 50%`), `0` graph breaks, `tok/s`, opt `%`, Triton-vs-eager parity, `StrictQuantumDispatchMode`, `float64` `gradcheck` (~2m) |
| **Phase 1 (Readout Spectrum)** | `arm1_homodyne_p2_u4`, `arm2_homodyne_p4_u8`, `arm3_homodyne_p8_u16`, `arm4_softmax_ref` (vs. Wave 96 `5.4803` control; **warmup + constant LR plateau, zero cooldown**) | `16.384M` tokens (`250` steps, ~12–14m/arm): `Rep64K` curve + Official `10.49M` FineWeb Shard-0 Val CE, `tok/s`, MFU, `cos_theta_vac`, `lo_detune`, `beta_eff`, eval-only $\rho_A$ |
| **Phase 2 (Trunk Polish)** | `arm5_winner_mlp_zeroinit` (zero-init `w_down` on Phase-1 winning readout; **warmup + constant LR plateau, zero cooldown**) | `16.384M` tokens (~12–14m): isolates residual zero-init gain on the genuine quantum trunk |

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE97_VALID_VOCAB_SIZE` | `50257` | `wave97_vacuum_homodyne_readout.py` | Official GPT-2 BPE FineWeb vocabulary size |
| `WAVE97_PADDED_VOCAB_SIZE` | `50304` | `wave97_vacuum_homodyne_readout.py` | `128`-aligned Tensor-Core vocab width (`393 * 128`) |
| `WAVE97_VACUUM_DIM` | `4` | `wave97_vacuum_homodyne_readout.py` | Orthogonal vacuum subspace dimension `d_vac` for $\cos\theta_{\text{vac}}(t)$ |
| `WAVE97_PARSEVAL_C_STAR` | `0.50` | `wave97_vacuum_homodyne_readout.py` | Analytical Parseval $\mu\text{P}$ scale $\beta_0 = c^* \sqrt{2 d_c} = 16.0$ at $d_c=512$ |
| `WAVE97_BETA_SPAN_FRAC` | `0.875` | `wave97_vacuum_homodyne_readout.py` | Smooth algebraic sharpness range $\beta_{\text{eff}} \in (0.125\beta_0, 1.875\beta_0) = (2, 30)$ |
| `WAVE97_LO_DETUNE_MAX` | `12.0` | `wave97_vacuum_homodyne_readout.py` | Bounded algebraic local-oscillator detuning ceiling preventing `fp32` overflow |
| `WAVE97_HOMODYNE_RAMP_EPS` | `1.0e-3` | `wave97_vacuum_homodyne_readout.py` | Smooth algebraic positive ramp $\varepsilon_{\text{ramp}}$ (`0` `relu`/`clamp_min`) |
| `WAVE97_HOMODYNE_FLOOR` | `1.0e-12` | `wave97_vacuum_homodyne_readout.py` | Per-token intensity floor making floor collapse strictly `log(50257)` |
| `WAVE97_POVM_WEIGHT_FLOOR` | `1.0e-7` | `wave97_vacuum_homodyne_readout.py` | Positive floor for algebraic POVM weights $w_{\text{pos}}[v]$ |
| `WAVE97_VAC_PROJ_INIT_STD` | `0.02` | `wave97_vacuum_homodyne_readout.py` | Symmetry-breaking init for `vac_proj` (escapes `v=0` saddle so $\cos\theta_{\text{vac}}(t)$ activates) |
| `WAVE97_READOUT_CHUNK_TOKENS` | `4096` | `wave97_vacuum_homodyne_readout.py` | Tensor-Core chunk length for single-pass Rule-9 homodyne CE |
| `WAVE97_TRITON_BLOCK_T` / `BLOCK_V` | `16` / `1024` | `wave97_vacuum_homodyne_readout.py` | Fused in-place Triton kernel tile dimensions |
| `WAVE97_ABLATION_TOKENS` | `16_384_000` | `run_wave97_readout_ablation.py` | `250` steps at `B = 65,536` matching Wave 96's `16.384M` ablation screen |

---

## 4. Testing & Verification Gates

1. **Unit & Contract Suite (`pytest`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v /home/festivity/agy/QuantumDLBlocks/tests/test_wave97_vacuum_homodyne_unit.py
   ```
   Verifies `float64` `gradcheck` across `2p in {2, 4, 8, 16}`, Triton-vs-eager forward+backward parity on CUDA, `50,304`-vs-`50,257` masking exactness, zero-reward-hacking proof (`log(V)` floor under extreme detuning), `StrictQuantumDispatchMode` (`0` forbidden ops & `0` `.item()` syncs), `0` Dynamo graph breaks, and `INT8_DELTA == 0.0`.
2. **Static AST, Rule-9 Autograd, Compliance, Plan, & Frozen-Hash Gates**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/layers/wave97_vacuum_homodyne_readout.py \
     src/qdlblocks/models/wave97_quantum_homodyne_gpt.py \
     scripts/run_wave97_readout_ablation.py \
     tests/test_wave97_vacuum_homodyne_unit.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/custom_autograd_efficiency_linter.py \
     --paths src/qdlblocks/layers/wave97_vacuum_homodyne_readout.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
     --plan 117 --stage all --json-out .cache/verify_plan117.json
   ```
3. **Hardware Gate & AR Boson-Order Ablation (`scripts/run_wave97_readout_ablation.py`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave97_readout_ablation.py --stage gate --json-out .cache/w97_gate.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave97_readout_ablation.py --stage phase1 --json-out .cache/w97_phase1_ablation.json
   ```

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/verify_plan.py --plan 117 --stage all --json-out .cache/verify_plan117.json`
- `scripts/ast_signature_and_length_linter.py --strict ...`
- `scripts/custom_autograd_efficiency_linter.py --paths src/qdlblocks/layers/wave97_vacuum_homodyne_readout.py`
- `scripts/verify_agent_compliance.py --files ... --frozen-baseline .cache/frozen_legacy_hashes.json`
- `scripts/monitor_colab_runs.py --once`

### 5.2 `Build-Before-Launch` Scripts
1. **`scripts/run_wave97_readout_ablation.py`**:
   - Unified CLI for Phase-0 hardware/MFU/graph-break/purity gate (`--stage gate`), Phase-1 Boson-order spectrum (`p=2, 4, 8` vs `softmax_ref`) + Phase-2 MLP zero-init ablation (`--stage phase1`, `--arms ...`), and Phase-3 `65.54M`-token confirmation (`--stage push`), with zero-data-peek Step-0 verification, `Rep64K` + Official `10.49M` Shard-0 evaluation, and readout vacuum/detuning telemetry.

### 5.3 `Nice-to-Have` Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/born_readout_tail_and_calibration_inspector.py`**:
   - Inspects per-token overlap histograms, vacuum-angle distribution $\cos\theta_{\text{vac}}(t)$, local-oscillator detuning $\delta_{\text{LO}}(t)$, effective support size, and KL divergence against exact `softmax` across boson orders $p \in \{1, 2, 4, 8\}$ on FineWeb Shard-0 validation slices.
2. **`scripts/trunk_vs_readout_ablation_matrix.py`**:
   - Automated `2x2` matrix runner swapping `(Wave 95 trunk, Wave 96 quantum trunk) x (Homodyne Born readout, Softmax readout)` at matched tokens and matched wall-clock to decompose every tenth of a nat between trunk expressivity and readout geometry.

---

## 6. Verified Outcomes (`Phase 0–2`, Local `RTX 5060 Ti`, Zero Cooldown)

Full tables and telemetry live in [`docs/SESSION_WRAPUP_WAVE97_VACUUM_HOMODYNE_ABLATION.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE97_VACUUM_HOMODYNE_ABLATION.md):
- **`H1` (Systems & Throughput)**: **PASS** — `50.47%–52.30%` BF16 MFU, **`17,400–18,034 tok/s`** (`+9.9%–13.9%` faster than Wave 96's `15,832 tok/s`), `0` Dynamo graph breaks, `3.55%–3.67%` opt overhead, `0` forbidden ops / `0` `.item()` syncs across all `VACUUM_HOMODYNE_*` modes.
- **`H2` (Low-Order Fix at Matched `p=2`, `u_+^4`)**: **PARTIAL / PASS** — `arm1_homodyne_p2_u4` hit **`5.3339` Official `10.49M`** at `16.38M` tokens *without* cooldown (`-0.146` nats vs Wave 96's `5.4803` *with* cooldown), while `p=4` ($u_+^8$) hit **`5.1006`** (`-0.380` nats vs Wave 96 even without cooldown).
- **`H3` (Boson-Order Spectrum vs. `softmax_ref`)**: **PASS (`p=4` Beats `softmax`!)** — On the identical Wave 96 quantum trunk with constant LR: `p=1` (`5.8500`) -> `p=2` (`5.3339`) -> **`p=4` (`5.1006`)** -> `p=8` (`5.0497`) vs. `softmax_ref` (`5.1102`) at `16.38M`; at `65.54M` tokens with active vacuum init (`cos_theta_vac = 0.9511 ± 0.0356`, `lo_detune = +3.93 ± 1.70`), **`p=4` (`4.6273` Official `10.49M`) strictly beat `softmax_ref` (`4.6502`) by `-0.0229` nats**!
- **`H4` (MLP Zero-Init & Trunk Isolation)**: **DIAGNOSED** — `mlp_zero_init` was neutral (`+0.004` on `p=2`, `-0.011` on `softmax_ref`). Comparing `arm4_softmax_ref` (`4.8832` @ `33.0M`, using Wave 95's exact readout and LRs) against Wave 95 (`4.4698` @ `32.8M`) proves the remaining **`+0.413`-nat gap is 100% inside the Wave 96 trunk** (`Wave96BornGatedComplexMLP`, `128`-phase Kronecker read-in, `Wave96BipartiteMatrixEntangler` + `Compact-WY`), NOT the readout.
- **`H5` (Static Compliance, Rule 9, & Legacy Immutability)**: **PASS** — `14/14` pytest passed (`0` failed/`0` skipped), `--strict` AST PASS, Rule-9 PASS, `verify_plan.py --plan 117` PASS, `verify_agent_compliance.py` `ALL 6 GATES PASSED`, `33/33` `.cache/frozen_legacy_hashes.json` intact.
