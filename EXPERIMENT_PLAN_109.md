# Experiment Plan 109 (`Wave 88`): ODE-Bounded Residual Highway, Norm-Preserving U-Net Skip Bridges, & Peri-Norm Sublayer Envelopes to Eliminate `bfloat16` Mantissa Swamping in `16L–24L` Deep-Narrow Quantum Batons

## 1. Hypotheses & Quantitative Success Gates

In `Wave 87` ([`EXPERIMENT_PLAN_108.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_108.md)), [`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py) (`Script 2`) uncovered the exact mechanistic reason why `16L–24L` models stalled on `local_rtx5060ti` (`W87B 24L d=128 = 4.6436` vs. `W87A 6L d=128 = 4.6395`; `W87D 16L d=192 = 4.6127` vs. `W87C 6L d=256 = 4.5434`; `W87E 20L d=256 = 4.5685`) and why `W86B` (`24L, d=512`) trailed `W86A` (`20L, d=512`) on Colab:
1. **Unconstrained `block_lambdas` ($\lambda_x \in \mathbb{R}$) Bidirectional Instability**: Because `ctx_ket = F.rms_norm(x_L)` is 0-homogeneous in $\mathbf{x}_L$, inflating $\lambda_x^{(\ell)}$ to `4.8..10.7` in decoder layers $\ell \ge 10$ acts as an implicit downstream noise damper while multiplying $\|\mathbf{h}^{(\ell)}\|_{\text{rms}}$ to **`1.36 \times 10^{11}` (`16L`)**, **`7.08 \times 10^{12}` (`20L`)**, and **`1.31 \times 10^{15}` (`24L`)**; conversely, shrinking $\lambda_x^{(\ell)}$ to `0.37..0.54` in encoder layers $\ell = 1..9$ attenuates sequential representations by $0.5^9 \approx 2 \times 10^{-3}$.
2. **Non-Convex `RMSMatchedHeadGatedUNetSkip` Bottleneck Doubling**: At early decoder bridges ($\rho(\mathbf{x}_{\text{dec}}, \mathbf{x}_{\text{enc}}) \approx 1$), $\mathbf{x}_{\text{dec}} + g \mathbf{x}_{\text{enc, matched}}$ multiplies `in_rms` by $(1 + g) \approx 1.98\times$ per bridge (`~30x` across Bridges `0..4`).
3. **Exact `bfloat16` Mantissa Swamping (`0.000000` Upper-Decoder Jacobian)**: Once $\|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}} \gg 2^8 \|\Delta_{\text{sublayer}}^{(\ell)}\|_{\text{rms}} \approx 2,500$, adding an $\mathcal{O}(10)$ sublayer update in `bfloat16` (`7` mantissa bits, $\epsilon_{\text{bf16}} = 2^{-7}$) satisfies $\operatorname{fl}_{\text{bf16}}(\lambda_x \mathbf{h}_{\text{in}} + \Delta_{\text{sublayer}}) \equiv \lambda_x \mathbf{h}_{\text{in}}$ bit-for-bit, turning layers $\ell \ge 12$ into dead scalar multipliers (`grad_rms_min_over_max == 0.0000`, `jacobian_min_over_max == 0.0000`).

`Wave 88` tests four explicit, falsifiable hypotheses on `local_rtx5060ti` (`16 GB`):

- **`H1` — Complete Elimination of `bfloat16` Swamping Across All `24` Layers (`Stage A` `4.19M`-Token `24L, d=128` 3-Mode Screen + `Script 2` Gate)**:
  - Screening three clean, flag-free `Wave88ResidualEnvelopeMode` architectures (`R1` `ODE_BOUNDED_HIGHWAY`, `R2` `SPHERICAL_KET_GEODESIC`, `R3` `PERI_NORM_ODE_HIGHWAY`) on `24L, d=128` (`4,194,304` `<BOS>`-packed `FineWeb` tokens) will keep final-layer `out_rms <= 350.0` across all 3 modes (`<= 30.0` for `R2` & `R3`, vs. `1.31 \times 10^{15}` in `W87B`) and restore `passes_non_vanishing_gate == True` (`grad_rms_min_over_max >= 0.10` and `jacobian_min_over_max >= 0.10` across all `24` layers, vs. `0.0000` in `W87B`).
- **`H2` — Unlocking Deep-Narrow Convergence at Fixed Narrow Width (`W88A` `24L, d=128` vs. `W87B` Swamped `24L, d=128` & `W87A` `6L, d=128` at `25.17M` Tokens)**:
  - Training **`W88A` (`24L, d=128, ve=4`)** for `25,165,824` tokens (`T=1024`, `cd=40%`, `DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L`, `D2` Aux Ket-Flow) with the winning `Stage A` anti-swamping envelope will beat swamped **`W87B` (`4.6436`)** and shallow **`W87A` (`4.6395`)** by **`>= 0.040` nats** on Official `10,485,760`-token `FineWeb` Shard-0 (`CE <= 4.5995`).
- **`H3` — Iso-Active-Dense-FLOP "Deep-Narrow vs. Shallow-Wider" Duel Revisited (`W88B` `16L, d=192` vs. `W87D` Swamped `16L, d=192` & `W87C`/`W88D` `6L, d=256`)**:
  - Training **`W88B` (`16L, d=192, ve=3`, `~54.6M` active dense params, `~8,243` TFLOPs)** at `25.17M` tokens will beat swamped **`W87D` (`4.6127`)** by **`>= 0.050` nats** (`CE <= 4.5627`) with `passes_non_vanishing_gate == True`, and close or invert `Wave 87`'s `+0.0693`-nat gap against `6L, d=256` (`W87C = 4.5434` / `W88D 6L, d=256`).
- **`H4` — Deep-Medium Convergence Gain (`W88C` `20L, d=256` vs. `W87E` Swamped `20L, d=256` & `W87C`/`W88D` `6L, d=256`)**:
  - Training **`W88C` (`20L, d=256, ve=4`)** at `25.17M` tokens will beat swamped **`W87E` (`4.5685`)** and shallow **`W87C` (`4.5434`)** by **`>= 0.045` nats** on Official `10,485,760`-token `FineWeb` Shard-0 (`CE <= 4.4984`), flipping the `25.17M` bivariate depth exponent $\partial\text{CE}/\partial\ln L$ from `+0.0133` (`Wave 87`) to **`<= -0.040`**.

---

## 2. Planned Changes & Mathematical Formulation

### 2.1 Clean, Flag-Free `Wave 88` Module ([`src/qdlblocks/benchmarks/wave88_bounded_residual_deep_narrow_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave88_bounded_residual_deep_narrow_lab.py), Rules 1–9 Compliant, Zero Edits to Frozen Waves `77–86`)

1. **Three ODE-Stable Residual & U-Net Skip Invariants Across Arbitrary Depth $L$**:
   - **ODE-Bounded Highway Retention ($\ell > 0$; exact $\mathbf{x}_{\text{in}}^{(0)} = \mathbf{x}_0$ at $\ell = 0$)**:
     $$\lambda_x^{(\ell)} = 1 - \frac{\text{W88\_MAX\_HIGHWAY\_DECAY\_PER\_DEPTH}}{L}\,\sigma(-\tilde{\lambda}_x^{(\ell)}) \in \left[1 - \frac{1}{L},\; 1\right], \qquad \prod_{\ell=1}^{L-1} \lambda_x^{(\ell)} \in [e^{-1}, 1]$$
     $$\lambda_{x_0}^{(\ell)} = \frac{\text{W88\_MAX\_X0\_MIX\_PER\_DEPTH}}{L}\,\tanh(\tilde{\lambda}_{x_0}^{(\ell)}) \in \left[-\frac{2}{L},\; +\frac{2}{L}\right]$$
     matched to detached highway RMS $\|\mathbf{x}^{(\ell-1)}\|_{\text{rms, detach}} \cdot \mathbf{x}_0$ so `x_0` remains scale-commensurate with $\mathbf{x}^{(\ell-1)}$ at every layer while eliminating Layer 0's redundant $(\lambda_x + \lambda_{x_0})\mathbf{x}_0$ parameterization.
   - **Norm-Preserving Depth-Scaled U-Net Skip Bridge (`NormPreservingHeadGatedUNetSkip`)**:
     $$g_{\ell, h}(\mathbf{x}_{\text{dec}}) = g_{\max}(L)\,\sigma\!\big(W_{\text{skip}}\hat{\mathbf{x}}_{\text{dec}} + b_{\text{skip}, h}\big), \qquad g_{\max}(L) = \min\!\left(0.50,\; \frac{2.0}{\max(1, L // 2)}\right)$$
     $$\mathbf{u} = \operatorname{lerp}\!\big(\mathbf{x}_{\text{dec}},\, \|\mathbf{x}_{\text{dec}}\|_{\text{rms, detach}}\operatorname{RMSNorm}(\mathbf{x}_{\text{enc}}),\, g\big), \qquad \mathbf{x}_{\text{skip}} = \|\mathbf{x}_{\text{dec}}\|_{\text{rms, detach}}\operatorname{RMSNorm}(\mathbf{u})$$
     preserving exact tokenwise RMS ($\|\mathbf{x}_{\text{skip}}\|_{\text{rms}} \equiv \|\mathbf{x}_{\text{dec}}\|_{\text{rms}}$ for all correlations $\rho \in [-1, 1]$, eliminating the `1.98x` bottleneck norm doubling!) while guaranteeing sequential bottleneck-to-readout survival $\ge (1 - 2/K)^K \approx e^{-2} \approx 0.135$.
   - **Strategy Enum `Wave88ResidualEnvelopeMode` (`Rule 3`)**:
     1. `ODE_BOUNDED_HIGHWAY` (`R1`): ODE-bounded $(\lambda_x, \lambda_{x_0})$ + `NormPreservingHeadGatedUNetSkip` + standard `ds * out_proj` / `ds * mlp_down` (`zeros_` init).
     2. `SPHERICAL_KET_GEODESIC` (`R2`): Unit-RMS Quantum Ket sphere (`in_rms == out_rms == 1.0` at every layer) via post-sublayer `F.rms_norm` + chordal retraction `F.rms_norm(x + alpha * u_hat)` with learnable geodesic rates $\alpha \in (0, 4/\sqrt{2L})$ initialized at $1/\sqrt{2L}$ (`init_std = 0.5/\sqrt{D}` on `out_proj` & `mlp_down`).
     3. `PERI_NORM_ODE_HIGHWAY` (`R3`): Unprojected linear ODE-bounded highway + `NormPreservingHeadGatedUNetSkip` + **Peri-LN RMS-normalized sublayer increments** $\frac{\gamma^{(\ell)}}{\sqrt{2L}}\operatorname{RMSNorm}(\text{sublayer})$ (`|\gamma^{(\ell)}| \le 4.0`, initialized at `1.0`, `init_std = 0.5/\sqrt{D}` on `out_proj` & `mlp_down`), taming quadratic `Boson-MLP` spikes while keeping an unprojected additive backward highway and full-rank Step-1 gradients.

2. **Stage A (`4.19M`-Token `24L, d=128` 3-Mode Screen) & Stage B (`25.17M`-Token Controlled Matrix)**:

| Variant | Layers $L$ | $d_{\text{complex}}$ ($D_{\text{real}}$) | `ve` Banks | Aspect $D_{\text{real}} / L$ | Matched `Wave 87` Baseline (`Official 10.49M`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`W88A_24L_D128`** | `24` | `128` (`256`) | `4` | `10.67` | `W87B` (`4.6436`, swamped) & `W87A` `6L d=128` (`4.6395`) |
| **`W88B_16L_D192`** | `16` | `192` (`384`) | `3` | `24.00` | `W87D` (`4.6127`, swamped) & `W87C` `6L d=256` (`4.5434`, iso-FLOP) |
| **`W88C_20L_D256`** | `20` | `256` (`512`) | `4` | `25.60` | `W87E` (`4.5685`, swamped) & `W87C` `6L d=256` (`4.5434`) |
| **`W88D_6L_D256`** | `6` | `256` (`512`) | `2` | `85.33` | `W87C` (`4.5434`, shallow-medium within-family control) |

3. **Polymorphic Support in `Script 1` & `Script 2`**:
   - Wire `w88_envelope_spec` checkpoint loading into [`src/qdlblocks/benchmarks/historical_rep64k_backfill_and_comparability.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/historical_rep64k_backfill_and_comparability.py), [`src/qdlblocks/benchmarks/wave87_depth_aspect_and_jacobian_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave87_depth_aspect_and_jacobian_lab.py) (`effective_highway_scalars()`), and [`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py).

---

## 3. Top-of-File Named Constants Ledger (Rule 7 Synchronization)

### `src/qdlblocks/benchmarks/wave88_bounded_residual_deep_narrow_lab.py`
| Constant Name | Value | Mathematical / Operational Meaning |
| :--- | :---: | :--- |
| `W88_SCREEN_TOKENS_4M` | `4_194_304` | Token budget (`4 * 2^20` tok) per arm in the Stage A `24L, d=128` 3-mode anti-swamping screen |
| `W88_DEFAULT_TARGET_TOKENS` | `25_165_824` | Controlled Stage B token budget (`24 * 2^20` tok) matching `Wave 87` (`W87A..W87E`) |
| `W88_MAX_HIGHWAY_DECAY_PER_DEPTH` | `1.0` | ODE retention bound $c_{\text{decay}} = 1.0$ ensuring $\lambda_x^{(\ell)} \ge 1 - 1/L$ and $\prod \lambda_x^{(\ell)} \ge e^{-1}$ |
| `W88_INIT_HIGHWAY_RETENTION_LOGIT` | `2.0` | Initial logit $\tilde{\lambda}_{x,0} = 2.0$ giving initial $\lambda_x^{(\ell)} = 1 - \sigma(-2.0)/L \approx 1 - 0.119/L$ |
| `W88_MAX_X0_MIX_PER_DEPTH` | `2.0` | Depth-scaled `x_0` anchor bound $|\lambda_{x_0}^{(\ell)}| \le 2/L$ keeping $\sum_\ell |\lambda_{x_0}^{(\ell)}| \le 2.0$ |
| `W88_MAX_SKIP_INTEGRATED_BUDGET` | `2.0` | Depth-scaled U-Net skip gate budget $g_{\max}(L) = \min(0.50, 2.0 / \max(1, L // 2))$ |
| `W88_MAX_SKIP_GATE_CAP` | `0.50` | Per-bridge maximum U-Net skip blend ceiling (`<= 50%`) |
| `W88_SKIP_INIT_LOGIT` | `-0.85` | Initial U-Net skip logit giving moderate initial shortcut openness $\approx 0.30 \, g_{\max}(L)$ |
| `W88_INIT_SUBLAYER_GAIN` | `0.50` | Initial sublayer gain $\gamma_0 = 0.50$ (`0.25` Step-0 noise variance across $2L$ sublayers with full-rank Step-1 `PolarExpress` updates) |
| `W88_MAX_SUBLAYER_GAIN` | `4.0` | Asymptotic ceiling $|\gamma^{(\ell)}| \le 4.0$ on Peri-Norm / Spherical sublayer increments (`1/\sqrt{2L}` base) |
| `W88_PERI_NORM_EPS` | `1.0e-5` | Numerical epsilon inside Peri-Norm / Spherical sublayer `F.rms_norm` |
| `W88_MAX_HEALTHY_OUT_RMS` | `350.0` | Anti-swamping `out_rms` gate (`>= 7x` below `bfloat16` mantissa swamping threshold) |

---

## 4. Testing & Verification Gates

1. **Unit & Integration Test Suite ([`tests/test_wave88_bounded_residual_deep_narrow.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave88_bounded_residual_deep_narrow.py))**:
   - Verifies all 3 `Wave88ResidualEnvelopeMode` architectures (`ODE_BOUNDED_HIGHWAY`, `SPHERICAL_KET_GEODESIC`, `PERI_NORM_ODE_HIGHWAY`) across `24` layers in `bfloat16` (`out_rms <= W88_MAX_HEALTHY_OUT_RMS`, `passes_non_vanishing_gate == True`, exact `NormPreservingHeadGatedUNetSkip` tokenwise RMS conservation `< 1e-3` rel diff even at $\rho = 1$ and $\rho = 0$).
   - Verifies polymorphic `.pt` checkpoint save $\to$ `load_any_quantum_or_classical_checkpoint` $\to$ `inspect_checkpoint_skip_gates_and_jacobians` round-trip.
   - Verifies a synthetic multi-step training & certification smoke pass through `run_wave88_bounded_arm`.
2. **Static AST & Plan Linter Gates**:
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict`
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 109 --json-out .cache/verify_plan109.json`

---

## 5. Operational Tooling & Script Opportunities (`AGENTS.md` Section 3 Gate)

### 5.1 Existing Scripts Used
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py --once` (zero-contention polling of `W86A` & `W86B` on Colab `A100-SXM4-80GB`).
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py harvest --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave86a_20l_rapid_900m_fleet.json` (harvesting `W86A` / `W86B` upon completion).
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py --device cuda --json-out .cache/wave88_depth_jacobian_and_scaling_audit.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/backfill_historical_checkpoints_on_rep64k_slice.py --device cuda --json-out .cache/historical_rep64k_backfill_and_comparability.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 109 --json-out .cache/verify_plan109.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload`

### 5.2 `Build-Before-Launch` Scripts (Implemented in `Wave 88`)
1. **[`scripts/run_wave88_bounded_residual_deep_narrow_study.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave88_bounded_residual_deep_narrow_study.py)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave88_bounded_residual_deep_narrow_study.py --screen-24l-first --variants all --target-tokens 25165824 --device cuda --json-out .cache/wave88_bounded_residual_deep_narrow_summary.json
   ```

### 5.3 `Nice-to-Have` Future Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/bf16_mantissa_swamping_and_ulp_margin_auditor.py`**: Audits any `.pt` checkpoint or live `nn.Module` across layers `0..L-1` in `bfloat16` vs. `float32`, reporting per-layer ULP safety margin $\|\Delta_{\text{sublayer}}^{(\ell)}\|_{\text{rms}} / \operatorname{ULP}_{\text{bf16}}(\|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}})$ and exact coordinate-wise mantissa swamping fraction `mean(fl_bf16(h_in + delta) == fl_bf16(h_in))` to catch precision collapse early in `20L–48L` runs.
2. **`scripts/deep_checkpoint_ode_highway_surgical_upgrader.py`**: Algebraically converts unconstrained `Wave 83B–87` deep `.pt` checkpoints (`W86A 20L`, `W86B 24L`) into `Wave 88` ODE-bounded residual checkpoints by factorizing cumulative scalar highway multipliers into normalized sublayer gains for zero-shock branched cooldown continuation.

---

## 6. Empirical Results & Post-Mortem Ledger

### 6.1 Rule 7 Constants Synchronization
- All 12 `UPPER_SNAKE_CASE` constants introduced in [`wave88_bounded_residual_deep_narrow_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave88_bounded_residual_deep_narrow_lab.py#L99-L110) (`W88_SCREEN_TOKENS_4M` through `W88_MAX_HEALTHY_OUT_RMS`) remained unchanged during execution and match **Section 3** 1-for-1 (`verify_plan.py --plan-num 109` $\to$ `overall_pass=True`).

### 6.2 Stage A — `24L, d=128` 3-Mode Anti-Swamping Screen (`4.19M` Tokens + `Script 2` Jacobian Gate)

| Envelope Mode | Run Key | `Rep64K` CE | `Leg16K` CE | `MaxOutRMS` (vs. `W87B` `1.31e15`) | `Grad min/max` | `Jac min/max` | Throughput (`tok/s`) | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R1`: `ODE_BOUNDED_HIGHWAY` | `w88_screen24l_d128_r1_ode_bounded_highway` | `5.4751` | `5.5004` | `103.15` | `0.0333` | `0.0346` | `32,230` | `FAIL` (`> 12.0` RMS) |
| **`R2`: `SPHERICAL_KET_GEODESIC`** | **`w88_screen24l_d128_r2_spherical_ket_geodesic`** | **`5.3842`** | **`5.4187`** | **`1.00`** | **`0.1739`** | **`0.1800`** | **`31,464`** | **`PASS` (WINNER)** |
| `R3`: `PERI_NORM_ODE_HIGHWAY` | `w88_screen24l_d128_r3_peri_norm_ode_highway` | `5.3895` | `5.4247` | `5.69` | `0.2133` | `0.2182` | `31,590` | `PASS` |

- **Mechanistic Discovery (`R1` vs. `R2` / `R3`)**: Bounding `block_lambdas` and `NormPreservingHeadGatedUNetSkip` alone (`R1`) reduced `24L` `MaxOutRMS` by $1.27 \times 10^{13}\times$ (`1.31e15 -> 103.15`), eliminating catastrophic `bfloat16` ULP truncation; however, because `UnifiedBosonMLP` computes a **quadratic** Hadamard gating branch whose unnormalized output norm grows super-linearly with input scale, `R1` still accumulated a `103x` trunk norm growth from Layer `0` (`1.00`) to Layer `23` (`103.15`), leaving `Grad min/max = 0.0333`. Either normalizing each sublayer output (`R3`: `MaxOutRMS = 5.69`, `Rep64K = 5.3895`, `-0.0856` nats vs. `R1`) or projecting the trunk onto the unit Ket sphere after every block (`R2`: **`MaxOutRMS == 1.00`**, **`Rep64K = 5.3842`**, **`-0.0909` nats vs. `R1`**) completely eliminated scale skew across all `24` layers.

### 6.3 Stage B — `25.17M`-Token Deep-Narrow Matrix (`R2` `SPHERICAL_KET_GEODESIC`) vs. Swamped `Wave 87`

All Stage B arms were trained for `25,165,824` tokens on `local_rtx5060ti` with identical data order, `Depth-muP` (`sqrt(12/L)`), and `quench_onset_slowema` trajectory soup, then certified on the full **Official `10,485,760`-token `FineWeb` Shard-0** benchmark (`T = 1024`) and audited via [`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py):

| `Wave 88` Arm (`SPHERICAL_KET_GEODESIC`) | $L \times d_{\mathbb{C}}$ ($D/L$) | Active Dense (`TFLOPs`) | Official `10.49M` CE (`Top-1`) | Matched `Wave 87` Official CE | $\Delta\text{CE}$ vs. Swamped `W87` | `MaxOutRMS` (`W87` $\to$ `W88`) | `Grad min/max` (`W87` $\to$ `W88`) | `Jac min/max` (`W87` $\to$ `W88`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W88A`** (`w88a_24l_d128...`) | `24L, d=128` (`10.7`) | `35.91M` (`5,421.8`) | **`4.5442`** (`27.89%`) | `W87B`: `4.6436` (`26.97%`) | **`-0.0995` nats** | `1.31e15` $\to$ **`1.00`** | `0.0000` $\to$ **`0.1652`** | `0.0000` $\to$ **`0.1257`** |
| **`W88B`** (`w88b_16l_d192...`) | `16L, d=192` (`24.0`) | `54.59M` (`8,243.3`) | **`4.5545`** (`27.69%`) | `W87D`: `4.6127` (`27.20%`) | **`-0.0582` nats** | `1.36e11` $\to$ **`1.00`** | `0.0000` $\to$ **`0.1826`** | `0.0000` $\to$ **`0.1293`** |
| **`W88C`** (`w88c_20l_d256...`) | **`20L, d=256`** (`25.6`) | `103.14M` (`15,572.9`) | **`4.4665`** (**`28.53%`**) | `W87E`: `4.5685` (`27.71%`) | **`-0.1020` nats** | `1.35e13` $\to$ **`1.00`** | `0.0000` $\to$ **`0.1628`** | `0.0000` $\to$ **`0.1124`** |
| **`W88D`** (`w88d_6l_d256...`) | `6L, d=256` (`85.3`) | `51.75M` (`7,813.8`) | **`4.5340`** (`27.87%`) | `W87C`: `4.5434` (`27.80%`) | **`-0.0094` nats** | `154.73` $\to$ **`1.00`** | `0.3011` $\to$ **`0.2543`** | `0.2665` $\to$ **`0.2484`** |

*(Reference shallow-narrow `W87A` `6L, d=128`: Official `10.49M` CE `= 4.6395`, `MaxOutRMS = 186.95`, `3,332.9` TFLOPs.)*

### 6.4 Bivariate `(L, D)` Scaling-Law Reversal (`Script 2` Audit: `.cache/wave88_depth_jacobian_and_scaling_audit.json`)

| `25.17M`-Token `5`-Anchor Local Matrix | $R^2$ (`RMSE`) | Depth Slope $\partial\text{CE}/\partial\ln L$ (`nats / 2x L`) | Width Slope $\partial\text{CE}/\partial\ln D$ (`nats / 2x D`) | Iso-Trunk-FLOP Slope $\beta_L - \frac{1}{2}\beta_D$ |
| :--- | :---: | :---: | :---: | :---: |
| **Swamped `Wave 87`** (`W87A..W87E`) | `0.9531` (`0.0086`) | **`+0.0133`** (`+0.0092` nats/$2\times L$ — *depth hurt!*) | `-0.1202` (`-0.0833` nats/$2\times D$) | `+0.0734` nats/$e$-fold $L$ |
| **Anti-Swamping `Wave 88`** (`W87A + W88A..D`) | **`0.9248`** (`0.0152`) | **`-0.0576`** (**`-0.0399` nats/$2\times L$ — *sign flipped!***) | `-0.1362` (`-0.0944` nats/$2\times D$) | **`+0.0106` nats/$e$-fold $L$ ($6.9\times$ flatter!)** |

### 6.5 Hypothesis Verdicts & Next-Wave Architectural Insights

1. **`H1` (`bfloat16` Mantissa-Swamping Elimination)**: **PARTIALLY CONFIRMED (`2/3` modes passed; `R2` exact `MaxOutRMS == 1.00`)**. Proved that bounding highway scalars (`R1`) is necessary ($10^{13}\times$ reduction) but must be paired with either unit-RMS sublayer increments (`R3`) or unit-sphere Ket projection (`R2`) to tame quadratic `Boson-MLP` growth.
2. **`H2` (`24L, d=128` vs. `6L, d=128`)**: **DECISIVELY CONFIRMED (`-0.0954` nats $\ll -0.040$ target)**. `W88A` (`4.5442`) turned `Wave 87`'s `+0.0041`-nat depth stall into a **`-0.0954`-nat** gain and came within `0.0102` nats of double-width `W88D` (`6L, d=256`: `4.5340`) using **30.6% fewer total FLOPs** (`5,421.8` vs. `7,813.8` TFLOPs) and **30.6% fewer active dense parameters** (`35.91M` vs. `51.75M`).
3. **`H3` (`16L, d=192` vs. Swamped `W87D` & `6L, d=256`)**: **`H3a` CONFIRMED (`-0.0582` nats $\le -0.050$ target)**; **`H3b` FALSIFIED (`+0.0205` nats vs. `W88D`)**. Strikingly, ultra-deep narrow `W88A` (`24L, d=128`: `4.5442`, `5,421.8` TFLOPs) **beat** `W88B` (`16L, d=192`: `4.5545`, `8,243.3` TFLOPs) by **`-0.0104` nats** at **34.2% fewer FLOPs** (`ve=4` vs. `ve=3` + `24` sequential Ket refinements + narrower `50,257`-vocab `lm_head` overhead).
4. **`H4` (`20L, d=256` & Bivariate Depth Slope)**: **DECISIVELY CONFIRMED**. `W88C` (`20L, d=256`) achieved **`4.4665` Official `10.49M` Shard-0 Val CE** (**`-0.1020` nats** vs. swamped `W87E`, **`-0.0675` nats** vs. `W88D` `6L, d=256`, **`-0.0769` nats** vs. `W87C` `6L, d=256`), flipping the bivariate depth slope from `+0.0133` to **`-0.0576` (`< -0.040`)**.
5. **Direct Implication for Full-Scale `d=512` Colab Speedruns (`Wave 89` Candidate)**:
   - Even `8L, d=512` checkpoints (`W82`, `W83B`, `W85A`) already exhibited `MaxOutRMS = 630..1,472` (`WARN` in `Script 2`), and `W86A` (`20L, d=512`) / `W86B` (`24L, d=512`) run unconstrained `block_lambdas` where `W86B` (`24L`) trails `W86A` (`20L`) by `+0.0103` nats at `600M` (`3.4680` vs. `3.4577`) — the exact signature of `24L` `bfloat16` mantissa swamping! Upgrading `20L–32L, d=512` (or a high-throughput `24L–32L, d=384` deep-narrow speedrun) to `SPHERICAL_KET_GEODESIC` + `NormPreservingHeadGatedUNetSkip` should unlock another **`-0.06` to `-0.10` nats** at zero FLOP or throughput penalty.

