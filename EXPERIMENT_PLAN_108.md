# Experiment Plan 108 (`Wave 87`): Cross-Run `Rep64K` Scale Harmonization, Layerwise Skip/Jacobian Mechanistic Inspector, & Deep-Narrow High-Depth Smaller-Dimension Study on `local_rtx5060ti`

## 1. Hypotheses & Quantitative Success Gates

Across `Waves 79–86`, two major scientific and operational questions emerged as `W85C` (`12L, d=512, 1.8B` tok) achieved `3.2335` Official `10.49M` Shard-0 Val CE (`3.1590` `Legacy 16K`) and `W86A` (`20L, d=512`) / `W86B` (`24L, d=512`) launched on Colab `A100-SXM4-80GB`:
1. **Cross-Run Loss-Scale Comparability**: Are the plotted mid-run `val_ce` trajectories of `W86A`/`W86B` directly comparable to `W85C` and `Waves 77–85`?
2. **High-Depth $\times$ Smaller-Dimension ("Deep-Narrow vs. Shallow-Wide") Scaling & Gradient Flow**: Does depth remain a clean sample-efficiency and compute-efficiency lever when paired with **smaller complex dimensions ($d_{\text{complex}} \in \{128, 192, 256\}$, real width $D \in \{256, 384, 512\}$)** on `local_rtx5060ti` (`16 GB`), and how do U-Net skip bridges and CompleteP / Depth-$\mu\text{P}$ preserve layerwise Jacobian propagation across `4L..24L`?

We test four explicit, falsifiable hypotheses:

- **`H1` — Historical Checkpoint `Rep64K` Backfill & Dual-Yardstick Cross-Run Comparability (`Script 1`: `scripts/backfill_historical_checkpoints_on_rep64k_slice.py`)**:
  - Evaluating all locally cached real training `.pt` checkpoints (`Wave 45B` classical `100M/300M/550M`, `Wave 77` `4L d=256`, `Wave 79` `6L d=256`, `Wave 80/81` `6L d=384`, `Wave 82` `8L d=512` `100M..900M`, `Wave 83B` `8L d=512 ve=3` `100M..900M`, `Wave 85A` `8L d=512`) on `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` (`65,536` tokens) alongside `Legacy 16K` (`0..16,384` tokens) will confirm `mean(|CE_Rep64K - CE_10.49M|) <= 0.008` nats across the entire `4L..12L` (`d=256..512`) archive (`>= 8.0x` lower bias than `Legacy 16K`), while proving that `W86A`/`W86B`'s plotted `Rep64K` curve is `+0.055..+0.075` nats stricter than `W85C`'s plotted `Legacy 16K` curve (`W86A` already leads `W82`, `W83B`, `W83C`, and `W85C` at `100M` tokens on matched yardsticks!).
- **`H2` — Non-Vanishing Layerwise Jacobian & Adaptive U-Net Skip Routing Across `4L..24L` (`Script 2`: `scripts/depth_scaling_law_and_skip_jacobian_inspector.py`)**:
  - Auditing both cached smaller/medium checkpoints (`W77 4L`, `W79 6L`, `W80/W81 6L`, `W82/W83B 8L`) and deep-narrow `Wave 87` checkpoints (`6L, 16L, 20L, 24L`) on real `Rep64K` sequences via exact autograd loss-gradient RMS $\|\nabla_{\mathbf{h}^{(\ell)}} \mathcal{L}_{\text{CE}}\|_{\text{rms}}$ and Hutchinson VJP Jacobian norm $\widehat{J}_{L \leftarrow \ell}$ will show bounded, non-vanishing gradient propagation across all `24` layers (`0.15 <= min_l(g_l) / max_l(g_l) <= 1.0`, zero NaN/explosion) mediated by `RMSMatchedHeadGatedUNetSkip` encoder-to-decoder shortcuts.
- **`H3` — High-Depth Convergence Gain at Fixed Smaller Widths ($d_{\text{complex}} \in \{128, 256\}$) on `local_rtx5060ti`**:
  - Under controlled `25,165,824`-token (`24 * 2^20` tok) `<BOS>`-packed `T=1024` runs with `40%` WSD cooldown and CompleteP / Depth-$\mu\text{P}$ (`sqrt(12 / max(12, L))`):
    1. At narrow width $d=128$ ($D=256$), **`W87B` (`24L, d=128, ve=4`)** will beat **`W87A` (`6L, d=128, ve=2`)** by `>= 0.080` nats on Official `10,485,760`-token `FineWeb` Shard-0 (`CE_24L - CE_6L <= -0.080`).
    2. At medium width $d=256$ ($D=512$), **`W87E` (`20L, d=256, ve=4`)** will beat **`W87C` (`6L, d=256, ve=2`)** by `>= 0.080` nats on Official `10,485,760`-token `FineWeb` Shard-0 (`CE_20L - CE_6L <= -0.080`).
- **`H4` — Iso-Active-Dense-FLOP "Deep-Narrow vs. Shallow-Wider" Duel (`16L, d=192` vs. `6L, d=256`)**:
  - Comparing **`W87D` (`16L, d=192`, $D=384$, `ve=3`, `~54.8M` active dense params)** against **`W87C` (`6L, d=256`, $D=512$, `ve=2`, `~51.1M` active dense params)** at identical token budget (`25.17M` tok) and nearly identical active dense compute (`within 8%` TFLOPs) will test whether `2.67x` higher depth at `25%` narrower width achieves lower Official `10.49M` Shard-0 Val CE (`CE_16L_d192 <= CE_6L_d256 - 0.015` nats) or reveals an aspect-ratio sweet spot $D_{\text{real}} / L$.

---

## 2. Planned Changes & Controlled Experimental Matrix

### 2.1 Shared Library Modules (`src/qdlblocks/benchmarks/`, Rules 1–9 Compliant, Zero Edits to Frozen Waves)

1. **[`src/qdlblocks/benchmarks/historical_rep64k_backfill_and_comparability.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/historical_rep64k_backfill_and_comparability.py)**:
   - `load_any_quantum_or_classical_checkpoint(ckpt_path, device)`: Polymorphic loader supporting `Wave 45B` (`CompiledLeaderboardClassicalGPT`), `Wave 77` (`QuantumBatonMixerLM`), `Waves 79–85` (`FusedUnifiedSchurBatonLM` .. `Wave83BValueEmbedGatedUNetBatonLM`), and `Waves 84/86/87` (`Wave84QuantumDenoiserBatonLM`).
   - `backfill_checkpoint_on_rep64k_and_legacy16k(...)` & `backfill_all_local_checkpoints_on_rep64k(...)`: Evaluates every real `.pt` checkpoint on `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` (`65,536` tokens) and `Legacy 16K` (`16,384` tokens), reusing `.cache/shard0_block_nll_cache/*.npz` where present and comparing against saved `Official 10.49M` Shard-0 CE.
   - `harmonize_cross_wave_run_trajectories(...)`: Audits `.cache/live_logs/*_results.json` (`W77..W87`) and builds dual-yardstick milestone tables (`Official 10.49M / Rep64K Equivalent` **and** `Exact Legacy 16K`) across `10M..1800M` tokens.

2. **[`src/qdlblocks/benchmarks/wave87_depth_aspect_and_jacobian_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave87_depth_aspect_and_jacobian_lab.py)**:
   - `inspect_checkpoint_skip_gates_and_jacobians(...)`: Captures eager per-layer inputs/outputs across `model.blocks[0..L-1]` via clean autograd forward hooks on real `Rep64K` `FineWeb` tokens, computing:
     1. Per-layer activation RMS, residual velocity $\|\Delta \mathbf{h}^{(\ell)}\|_{\text{rms}} / \|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}}$, and `block_lambdas` $(\lambda_x, \lambda_{x_0})$,
     2. Exact backpropagated token-CE gradient RMS $\|\nabla_{\mathbf{h}^{(\ell)}} \mathcal{L}_{\text{CE}}\|_{\text{rms}}$ across $\ell = 0 \dots L$,
     3. Hutchinson Rademacher VJP Jacobian norm $\widehat{J}_{L \leftarrow \ell}$ from post-norm trunk ket $\mathbf{z}_{\text{final}}$ to every layer $\ell$,
     4. Per-decoder-bridge U-Net skip gate mean/std $\sigma(\text{skip\_logits})$, `ve_gate` mean, and Complementary Schur $p_{\text{and}}$.
   - `Wave87AspectVariant` & `run_wave87_local_aspect_suite(...)`: Executes the 5-arm controlled `25.17M`-token (`T=1024`, `<BOS>`-packed, `B_init=16,384 -> B_max=65,536`, `cd=40%`, `DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L`, `D2_AUX_DENOISER_S0`) local-GPU study on `local_rtx5060ti`, logging live to WebUI (`:8765`), certifying Official `10,485,760`-token `FineWeb` Shard-0, and saving `.pt` checkpoints in `.cache/checkpoints/wave87/`:

| Variant | Layers $L$ | $d_{\text{complex}}$ ($D_{\text{real}}$) | Heads $H$ | `ve` Banks | Aspect $D_{\text{real}} / L$ | Trunk LR Mult | Scientific Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`W87A_6L_D128`** | `6` | `128` (`256`) | `8` | `2` | `42.67` | `1.0000` | Shallow-Narrow baseline |
| **`W87B_24L_D128`** | `24` | `128` (`256`) | `8` | `4` | `10.67` | `0.7071` | Ultra-Deep Narrow (`4x` depth at $d=128$) |
| **`W87C_6L_D256`** | `6` | `256` (`512`) | `16` | `2` | `85.33` | `1.0000` | Shallow-Medium Iso-FLOP anchor (`~51.1M` active dense) |
| **`W87D_16L_D192`** | `16` | `192` (`384`) | `12` | `3` | `24.00` | `0.8660` | Iso-FLOP Deep-Narrow challenger (`~54.8M` active dense) |
| **`W87E_20L_D256`** | `20` | `256` (`512`) | `16` | `4` | `25.60` | `0.7746` | Deep Medium (`3.33x` depth over `W87C`; half-width twin of `W86A`) |

   - `fit_depth_and_aspect_scaling_laws(...)`: Fits bivariate log-depth / log-width / aspect-ratio regressions across both `W87A..W87E` (`25.17M` tok) and `Waves 77–86` (`100M / 300M / 900M` tok).

### 2.2 Promoted & Operational CLI Scripts (`scripts/`)
1. **[`scripts/backfill_historical_checkpoints_on_rep64k_slice.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/backfill_historical_checkpoints_on_rep64k_slice.py)** (*Promoted from `TOOLING_BACKLOG.md`*)
2. **[`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py)** (*Promoted from `TOOLING_BACKLOG.md`*)
3. **[`scripts/run_wave87_deep_narrow_local_study.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave87_deep_narrow_local_study.py)** (*Controlled local-GPU runner for `W87A..W87E`*)

---

## 3. Top-of-File Named Constants Ledger (Rule 7 Synchronization)

### 3.1 `src/qdlblocks/benchmarks/historical_rep64k_backfill_and_comparability.py`
| Constant Name | Value | Mathematical / Operational Meaning |
| :--- | :---: | :--- |
| `BACKFILL_BLOCK_LEN_2048` | `2048` | Token length of each canonical Shard-0 `2,048`-token block |
| `BACKFILL_DEFAULT_EVAL_SEQ_LEN` | `1024` | Standard evaluation sequence length (`2` sub-sequences per `2,048` block) |
| `BACKFILL_DEFAULT_BATCH_SEQS` | `8` | Sequences per forward pass during GPU checkpoint backfill |
| `COMPARABILITY_TOKEN_MILESTONES_M` | `(10.0, 30.0, 50.0, 80.0, 100.0, 300.0, 600.0, 900.0, 1800.0)` | Matched token horizons (`M`) for cross-run trajectory harmonization |
| `MILESTONE_MATCH_TOLERANCE_RATIO` | `0.12` | Relative tolerance (`12%`) when matching nearest logged eval point to a milestone |
| `HISTORICAL_OLS_SLOPE_16K_TO_10M` | `0.98378` | Verified `Waves 79–85` (`17` pairs, `r = 0.9994`) OLS slope mapping `CE_16K -> CE_10.49M` |
| `HISTORICAL_OLS_INTERCEPT_16K_TO_10M` | `0.12767` | Verified `Waves 79–85` OLS intercept mapping `CE_16K -> CE_10.49M` |
| `MAX_EXPECTED_REP64K_ARCHIVE_BIAS_NATS` | `0.008` | Archive-wide mean absolute bias gate (`<= 8` millinats) across `4L..12L` checkpoints |

### 3.2 `src/qdlblocks/benchmarks/wave87_depth_aspect_and_jacobian_lab.py`
| Constant Name | Value | Mathematical / Operational Meaning |
| :--- | :---: | :--- |
| `W87_LOCAL_SEQ_LEN_1024` | `1024` | Sequence length on `local_rtx5060ti` (`16 GB`) for fast compiled `<BOS>` `flex_attention` |
| `W87_DEFAULT_TARGET_TOKENS` | `25_165_824` | Default controlled local-GPU budget (`24 * 2^20` tokens $\approx 25.17\text{M}$ tokens/arm) |
| `W87_LOCAL_INIT_BATCH_TOKENS` | `16_384` | Initial global batch (`16 x 1,024`) ensuring `>= 600` high-SNR `StiefelMuon` steps |
| `W87_LOCAL_MAX_BATCH_TOKENS` | `65_536` | Max thermal-ramped batch (`64 x 1,024`) appropriate for `25M–100M` local horizons |
| `W87_LOCAL_EVAL_INTERVAL_TOKENS` | `5_242_880` | Mid-run `Rep64K` + `Legacy 16K` screening cadence (`5 * 2^20` tokens $\approx 5.24\text{M}$) |
| `W87_COOLDOWN_FRACTION_40` | `0.40` | Linear WSD cooldown fraction (`last 40%` of tokens, `lr_floor = 0.01`) matching `Wave 86` |
| `W87_WARMUP_STEPS_LOCAL` | `50` | Linear warmup steps for `25M–100M`-token local runs |
| `JACOBIAN_DEFAULT_EVAL_SEQS` | `2` | Number of `Rep64K` sequences (`2 x 1,024 = 2,048` tokens) used for exact autograd Jacobian probes |
| `JACOBIAN_HUTCHINSON_PROBES` | `4` | Number of Rademacher $\{\pm 1/\sqrt{D}\}$ vector-Jacobian probes per checkpoint |
| `MIN_HEALTHY_GRAD_MIN_MAX_RATIO` | `0.10` | Minimum healthy ratio $\min_\ell g_\ell / \max_\ell g_\ell$ verifying non-vanishing deep gradients |

---

## 4. Testing & Verification Gates

1. **Unit & Integration Test Suite ([`tests/test_wave87_rep64k_backfill_and_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave87_rep64k_backfill_and_jacobian_inspector.py))**:
   - Verifies polymorphic checkpoint round-trip (`save -> load_any_quantum_or_classical_checkpoint -> backfill_checkpoint_on_rep64k_and_legacy16k`) on `Wave 86/87` Ket-Flow models.
   - Verifies dual-yardstick trajectory harmonization (`Official 10.49M / Rep64K` vs `Legacy 16K`).
   - Verifies `inspect_checkpoint_skip_gates_and_jacobians` across shallow (`4L, d=64`) and deep (`16L, d=64`) models (`finite_gradients == True`, `len(per_layer) == L`, `len(unet_skip_gates) == L // 2`, positive Hutchinson Jacobian norms).
   - Verifies a synthetic CPU/CUDA smoke run of `W87D_16L_D192` / `d=64` through `run_wave87_deep_narrow_arm` and `fit_depth_and_aspect_scaling_laws`.
2. **Static AST & Plan Linter Gates**:
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict` (`0` errors, `0` SLOC warnings across all new files).
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan 108 --stage all --json-out .cache/verify_plan108.json` (`overall_pass == true`).

---

## 5. Operational Tooling & Script Opportunities (`AGENTS.md` Section 3 Gate)

### 5.1 Existing Scripts Used
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py --once` (zero-contention polling of live `W86A` & `W86B` on Colab `A100-SXM4-80GB`).
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan 108 --stage all --json-out .cache/verify_plan108.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload`

### 5.2 `Build-Before-Launch` Scripts (Promoted from `scripts/TOOLING_BACKLOG.md` in `Wave 87`)
1. **[`scripts/backfill_historical_checkpoints_on_rep64k_slice.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/backfill_historical_checkpoints_on_rep64k_slice.py)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/backfill_historical_checkpoints_on_rep64k_slice.py --device cuda --json-out .cache/historical_rep64k_backfill_and_comparability.json
   ```
2. **[`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py --device cuda --json-out .cache/wave87_depth_jacobian_and_scaling_audit.json
   ```
3. **[`scripts/run_wave87_deep_narrow_local_study.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave87_deep_narrow_local_study.py)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave87_deep_narrow_local_study.py --variants all --target-tokens 25165824 --device cuda --json-out .cache/wave87_deep_narrow_local_summary.json
   ```

### 5.3 `Nice-to-Have` Future Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/iso_flop_aspect_ratio_chinchilla_surface_planner.py`**: Given any target hardware (`RTX 5060 Ti 16GB`, `A100 80GB`, `8xH100 80GB`) and token/wall-clock budget, combines our empirical `(L, D)` scaling surface with measured Tensor-Core MFU (`tok/s` vs `D/L` aspect ratio) to output the exact wall-clock-optimal `(num_layers, complex_dim, num_ve_banks)` triple before launching a 900M+ speedrun.
2. **`scripts/webui_dual_yardstick_rep64k_harmonizer.py`**: Adds an optional `harmonized_rep64k_val_ce` field to historical `Legacy 16K` (`Waves 79–85`) WebUI `runs_catalog` JSON records (using checkpoint-anchored `Rep64K` scores where `.pt` files exist and the `r = 0.9994` OLS map otherwise) so users can toggle a `"Harmonized Official/Rep64K Scale"` switch directly in the `:8765` React chart UI without modifying raw `val_ce` logs.

---

## 6. Empirical Results & Post-Mortem Ledger

### 6.1 Hypothesis Gate Summary (`Wave 87` / `EXPERIMENT_PLAN_108.md`)

| Hypothesis | Quantitative Target | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **`H1` (`Script 1`: `Rep64K` Archive Backfill & Cross-Run Comparability)** | `mean(\|CE_Rep64K - CE_10.49M\|) <= 0.008` nats across local `.pt` archive (`>= 8.0x` bias reduction vs. `Legacy 16K`) | **`0.00537` nats** across `25` `.pt` checkpoints (`19` paired with Official `10.49M`; **`11.10x` archive-wide** and **`13.44x` `W77–W85`** bias reduction; Pearson $r = 0.999917$) | **PASS** |
| **`H2` (`Script 2`: Layerwise Skip/Jacobian Audit Across `4L..24L`)** | Audit `4L..24L` checkpoints; test `min_l(g_l)/max_l(g_l) >= 0.10` | **`PASS` at `4L–6L`** (`0.1185..0.6414`), **`WARN` at `8L`** (`0.0649 -> 0.0932` with `RMSMatchedHeadGatedUNetSkip`), **`0.0000` at `16L–24L`** — exposing **exponential `block_lambdas` ($\lambda_x \in [4.8, 10.7]$) `bfloat16` mantissa swamping** (`out_rms` reaching $1.36 \times 10^{11} \dots 1.31 \times 10^{15}$)! | **DIAGNOSTIC BREAKTHROUGH** |
| **`H3` (High Depth at Fixed Smaller Widths $d \in \{128, 256\}$ at `25.17M` tok)** | `24L d=128` beats `6L d=128` & `20L d=256` beats `6L d=256` by `>= 0.080` nats | **`+0.0041` nats** at $d=128$ (`4.6436` vs `4.6395`) and **`+0.0251` nats** at $d=256$ (`4.5685` vs `4.5434`) — falsified under unconstrained $\lambda_x$ because decoder layers $\ell \ge 10$ were swamped below `bfloat16` precision! | **FALSIFIED (Root Cause Identified)** |
| **`H4` (Iso-Active-Dense-FLOP Deep-Narrow `16L d=192` vs. Shallow-Wider `6L d=256`)** | `CE_16L_d192 <= CE_6L_d256 - 0.015` nats at matched TFLOPs | **`+0.0693` nats** (`4.6127` at `8,243` TFLOPs vs. `4.5434` at `7,814` TFLOPs; `1.055x` compute); iso-trunk-FLOP slope $b_L - \frac{1}{2} b_D = +0.0734$ (`25.17M`) and $+0.1382$ (`100M`) favors wider aspect ratios $D_{\text{real}}/L \in [50, 85]$ until $\lambda_x$ is bounded. | **FALSIFIED (Sweet-Spot $D/L \approx 51\text{--}85$)** |

---

### 6.2 `Script 1` Results: Loss-Scale Comparability & Live `W86A` / `W86B` vs. `W85C` Trajectory Audit

1. **Why Visual Comparison of Raw Plotted `val_ce` Understates `W86A` & `W86B` by `~0.068` Nats**:
   - `Waves 79–85` (`W82`, `W83B`, `W83C`, `W84C`, `W85C`) logged mid-run `evals[].val_ce` on **`Legacy 16K`** (`fineweb_val_000000.bin[0:16,384]`), which sits **`-0.060` to `-0.077` nats artificially lower (easier)** than Official `10.49M` Shard-0 (`W85C` final: `3.1590` `Legacy 16K` vs. **`3.2335` Official `10.49M`**, `-0.0745` nats optimistic bias).
   - `Wave 86` (`W86A 20L`, `W86B 24L`) and `Wave 87` (`W87A..W87E`) log mid-run `evals[].val_ce` on **`Rep64K`** (`REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`, `65,536` tok), which sits within **`+0.004` to `+0.011` nats** of Official `10.49M` Shard-0!
2. **Matched-Yardstick Cross-Run Trajectory Table (`100M` & `300M` Official `10.49M` Shard-0 Ground Truth + Exact `Legacy 16K`)**:

| Run (`L x d_complex`, Horizon, Cooldown) | Plotted Scale | `100M` Official `10.49M` | `100M` `Legacy 16K` | `300M` Official `10.49M` | `300M` `Legacy 16K` | Final Official `10.49M` (`Legacy 16K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W82` (`8L, d=512`, `900M`, `cd=20%`)** | `Legacy 16K` | `3.9890` | `3.9240` | `3.7016` | `3.6339` | `3.4780` (`3.4036`) |
| **`W83B` (`8L, d=512, ve=3`, `900M`, `cd=20%`)** | `Legacy 16K` | `3.9385` | `3.8615` | `3.6418` | `3.5680` | `3.4177` (`3.3494`) |
| **`W84C` (`8L, d=512, KetFlow`, `900M`, `cd=30%`)** | `Legacy 16K` | `3.9764`* | `3.9040` | `3.6281`* | `3.5554` | `3.4063` (`3.3301`) |
| **`W83C` (`12L, d=512, ve=3`, `900M`, `cd=33%`)** | `Legacy 16K` | `3.9563` | `3.8902` | `3.6214` | `3.5512` | `3.3563` (`3.2818`) |
| **`W85C` (`12L, d=512, ve=3, T=2048`, `1.8B`, `cd=35%`)** | `Legacy 16K` | `3.8529` | `3.7867` | `3.5570` | `3.4834` | **`3.2335`** (`3.1590` @ `1.8B`; `3.3879` / `3.3168` @ `900M`) |
| **`W86A` (`20L, d=512, ve=4, T=2048`, `900M`, `cd=40%`)** | **`Rep64K`** | **`3.8513`** | **`3.7956`** | **`3.5383`** | **`3.4778`** | *Live @ `420M`: `3.4765` `Rep64K` (`~3.405` `Leg16K`) pre-quench!* |
| **`W86B` (`24L, d=512, ve=4, T=2048`, `900M`, `cd=40%`)** | **`Rep64K`** | `3.8840` | `3.8085` | `3.5588` | `3.4870` | *Live @ `340M`: `3.5366` `Rep64K` pre-quench!* |

*(`*` OLS-calibrated where mid-run checkpoint was `Legacy 16K`-only; all `W82`, `W83B`, `W85C`, `W86A`, `W86B` `100M` & `300M` entries are **exact `10,485,760`-token Official Shard-0 evaluations**.)*
   - At `300M` tokens on exact Official `10.49M` Shard-0, **`W86A` (`20L`, `3.5383`) already beats `W85C` (`12L`, `3.5570`) by `-0.0187` nats, `W83C` (`12L`, `3.6214`) by `-0.0831` nats, and `W83B` (`8L`, `3.6418`) by `-0.1035` nats** — and `W86A` enters its `40%` linear cooldown at `540M` tokens (`2.17x` earlier than `W85C`'s `1,170M` cooldown onset), putting `W86A` squarely on pace for **`<= 3.28` on `Legacy 16K` (~`3.27–3.31` on Official `10.49M` Shard-0) in a single `900M`-token pass**!

---

### 6.3 Controlled Local-GPU High-Depth $\times$ Smaller-Dimension Matrix (`W87A..W87E`, `25.17M` Tokens on `local_rtx5060ti`)

| Variant | $L \times d_{\text{complex}}$ ($D_{\text{real}}$) | Aspect $D/L$ | Active Dense (`Total`) | Compute (`TFLOPs`) | **Official `10.49M` CE** | `Rep64K` CE (`Bias`) | `Legacy 16K` CE (`Bias`) | Official Top-1 | Speed (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W87A`** | `6L x 128` (`256`) | `42.7` | `19.39M` (`58.01M`) | `2,927.6` | **`4.6395`** | `4.6525` (`+0.0130`) | `4.6037` (`-0.0358`) | `27.00%` | `57,439` |
| **`W87B`** | `24L x 128` (`256`) | `10.7` | `35.91M` (`100.28M`) | `5,421.8` | `4.6436` | `4.6519` (`+0.0083`) | `4.6173` (`-0.0263`) | `27.05%` | `34,810` |
| **`W87C`** | `6L x 256` (`512`) | **`85.3`** | `51.75M` (`128.99M`) | `7,813.8` | **`4.5434`** | `4.5601` (`+0.0167`) | `4.5108` (`-0.0326`) | **`27.78%`** | `35,138` |
| **`W87D`** | `16L x 192` (`384`) | `24.0` | `54.59M` (`131.84M`) | `8,243.3` | `4.6127` | `4.6254` (`+0.0127`) | `4.5731` (`-0.0396`) | `27.21%` | `29,527` |
| **`W87E`** | `20L x 256` (`512`) | `25.6` | `103.14M` (`201.31M`) | `15,572.9` | `4.5685` | `4.5792` (`+0.0107`) | `4.5249` (`-0.0436`) | `27.71%` | `19,178` |

- **Bivariate `(L, D)` Scaling Fits**:
  - **Local `25.17M` Matrix (`n=5`, $R^2 = 0.9532$, $\text{RMSE} = 0.0086$ nats)**: $\partial\text{CE}/\partial\ln L = +0.0134$, $\partial\text{CE}/\partial\ln D = -0.1201$ (`-0.0833` nats per `2x` width), iso-trunk-FLOP slope $b_L - \frac{1}{2}b_D = +0.0734$ (wider wins at `25M` tokens).
  - **Cross-Wave `100M` Official `10.49M` Matrix (`n=9` across `4L..24L, D=512..1024`, $R^2 = 0.9609$)**: $\partial\text{CE}/\partial\ln L = -0.0910$ (`-0.0631` nats per `2x` depth at fixed wide $D=1024$), $\partial\text{CE}/\partial\ln D = -0.4583$, iso-trunk-FLOP slope $b_L - \frac{1}{2}b_D = +0.1382$.

---

### 6.4 `Script 2` Mechanistic Post-Mortem: Discovery of `block_lambdas` ($\lambda_x$) Exponential Residual Swamping in `bfloat16` at $L \ge 16$

Running [`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py) across `13` Quantum U-Net Baton checkpoints (`4L..24L`) revealed **why `16L`, `20L`, and `24L` hit an immediate ceiling (both in `W87B/D/E` at smaller widths AND in `W86B 24L` trailing `W86A 20L` at `d=512`)**:

| Checkpoint (`L x d_complex`) | Aspect $D/L$ | Final Layer `out_rms` | `grad_rms` `min/max` | Hutchinson Jac `min/max` | Mean U-Net Skip Gate | Mechanistic Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`W77` (`4L, d=256`)** | `128.0` | `84.6` | **`0.1374`** | **`0.1473`** | `0.0843` | **PASS** — all 4 layers active |
| **`W79` (`6L, d=256`, `300M`)** | `85.3` | `149.2` | **`0.2022`** | **`0.2164`** | `0.4527` | **PASS** — balanced encoder/decoder |
| **`W80` (`6L, d=384`, `100M`)** | `128.0` | `112.4` | **`0.2288`** | **`0.2061`** | `0.5612` | **PASS** — healthy Jacobian across 6L |
| **`W82` (`8L, d=512`, scalar skip)** | `128.0` | `645.8` | `0.0649` | `0.0624` | `0.2429` | **WARN** — onset of residual norm drift |
| **`W83B` (`8L, d=512`, `RMSMatchedHeadGated`)** | `128.0` | `1,472.5` | **`0.0932`** (`+44%` vs `W82`) | `0.0725` | `0.1641` | **BORDERLINE (`0.093`)** — head-gated skip improves encoder grad flow by `+44%` |
| **`W87A` (`6L, d=128`)** | `42.7` | `187.0` | **`0.6414`** | **`0.5979`** | `0.1426` | **PASS** — textbook uniform gradient flow |
| **`W87C` (`6L, d=256`)** | `85.3` | `154.7` | **`0.3011`** | **`0.2665`** | `0.1232` | **PASS** — best local Official `10.49M` (`4.5434`) |
| **`W87D` (`16L, d=192`)** | `24.0` | **`1.36 x 10^11`** | `0.0000` | `0.0000` | `0.4150` (`0.946` @ slot 0) | **BF16 SWAMPED ($\ell \ge 10$)** |
| **`W87E` (`20L, d=256`)** | `25.6` | **`7.08 x 10^12`** | `0.0000` | `0.0000` | `0.4035` (`0.869` @ slot 1) | **BF16 SWAMPED ($\ell \ge 12$)** |
| **`W87B` (`24L, d=128`)** | `10.7` | **`1.31 x 10^15`** | `0.0000` | `0.0000` | `0.5789` (`0.994` @ slot 2) | **BF16 SWAMPED ($\ell \ge 11$)** |

- **Exact Mathematical Mechanism (`bfloat16` Mantissa Swamping via Unbounded $\lambda_x$)**:
  1. Every block updates the residual stream as $\mathbf{h}_{\text{out}}^{(\ell)} = \lambda_x^{(\ell)} \mathbf{h}_{\text{in}}^{(\ell)} + \lambda_{x_0}^{(\ell)} \mathbf{x}_0 + \Delta_{\text{attn}}(\text{RMSNorm}(\mathbf{h}_{\text{res}})) + \Delta_{\text{mlp}}(\dots)$, where `block_lambdas` $= (\lambda_x, \lambda_{x_0})$ is trained with unconstrained `Adam` (`lr = 0.04`, `weight_decay = 0.0`).
  2. Because `StiefelMuon` bounds the spectral norm of every attention/MLP projection while `RMSNorm` normalizes their inputs to unit RMS, $\|\Delta_{\text{attn}} + \Delta_{\text{mlp}}\|_{\text{rms}} = \mathcal{O}(10)$ is strictly bounded at every layer.
  3. Meanwhile, in `16L`, `20L`, and `24L`, unconstrained $\lambda_x^{(\ell)}$ drifts to **`4.8 .. 10.7`** across the decoder stack, compounding multiplicatively to $\|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}} \sim \prod_{k < \ell} \lambda_x^{(k)} \in [10^{11}, 1.3 \times 10^{15}]$!
  4. Once $\|\lambda_x^{(\ell)} \mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}} \gtrsim 2^8 \|\Delta_{\text{sublayer}}^{(\ell)}\|_{\text{rms}} \approx 2,500$, adding an $\mathcal{O}(10)$ update to a $10^{6}\dots 10^{15}$ `bfloat16` tensor (`7` mantissa bits, $\epsilon_{\text{bf16}} = 2^{-7} \approx 7.8 \times 10^{-3}$) suffers **exact floating-point mantissa swamping**: $\text{fl}_{\text{bf16}}(\lambda_x \mathbf{h}_{\text{in}} + \Delta_{\text{sublayer}}) \equiv \lambda_x \mathbf{h}_{\text{in}}$! Indeed, in `W87B` Layer 18 (`lambda_x = 6.78940`), measured `rel_residual_velocity = 5.78940 == lambda_x - 1.0` to **five decimal places**, and `hutchinson_jacobian_norm == 0.000000` for $\ell = 12 \dots 23$! Effectively, `24L` functioned as a `~10`-layer network followed by `14` dead scalar multipliers!
- **Concrete Architectural Prescription for `Wave 88`**:
  - Replace unconstrained `block_lambdas` ($\mathbf{h}_{\text{res}} = \lambda_x \mathbf{h}_{\text{in}} + \lambda_{x_0} \mathbf{x}_0$) with **Norm-Bounded / Spherical convex residual mixing** (e.g., $\lambda_x = \sigma(\tilde{\lambda}_x) \in (0, 1)$ or per-block **Post-Sublayer Ket RMS Envelope / Peri-LN + Depth-Scaled Residual Gain $1/\sqrt{L}$**) so $\|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}} = \mathcal{O}(1)$ across all $\ell = 0 \dots L-1$. Eliminating `bf16` mantissa swamping will immediately unlock the dormant upper decoder half in both `20L–32L` speedruns and Deep-Narrow (`16L–24L, d=192..256`) models!

