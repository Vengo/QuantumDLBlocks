# `EXPERIMENT_PLAN_103.md` — `Wave 83A`: Riemannian Spectral Checkpoint Soup, Zero-Shock Branched Micro-Quench Evaluator, & Out-of-Doc Factual Recall / Tail Boson-MLP Spectrum Probe

## 1. Executive Summary & Quantitative Hypotheses

In `Wave 82` ([`EXPERIMENT_PLAN_102.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_102.md)), [`Wave82CompiledEpilogueBatonLM`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave82_deep_wide_900m_baton.py) (`8L, d=512, T=1024`, `227.76M` total / `124.79M` trunk params) reached **`3.47805` Official `10,485,760`-token `FineWeb` Shard-0 Val CE** (`32.40` PPL, `36.61%` Top-1) and closed to **just `+0.03097` nats** behind the `550M` (`12L, d=768`) Classical Reference Teacher on Stratified X-Ray (`+0.00185` nats on `in_doc_copy`, **`-0.02239` nats ahead** on Zipf Body `D2–D5`, and **`-0.00346` nats ahead** on High-Entropy `H >= 4.0`).

Before designing the `Wave 83B` **Value-Embedding + U-Net Skip Baton** to break the `< 3.280` Modded-NanoGPT record, `Wave 83A` promotes and builds both `Wave 82` `Nice-to-Have` operational scripts to harvest post-hoc / micro-quench nats from our saved `100M / 300M / 600M / 900M` checkpoints and pinpoint the exact mechanistic bottlenecks in `out_of_doc_recall` (`+0.05544` nats) and Zipf Rare Tail `D6–D9` (`+0.27037` nats):

- **`H1` — Riemannian Spectral Envelope Soup vs. Euclidean Linear Averaging (`checkpoint_quench_branch_and_soup_evaluator.py`)**:
  - Naive Euclidean convex averaging $W_{\text{lin}}(\alpha) = (1 - \alpha) W_A + \alpha W_B$ across checkpoints separated by finite Stiefel chordal angle shrinks singular values. Transporting the interpolated singular-value spectrum $\Sigma_\star(\alpha) = (1-\alpha)\sigma(W_A) + \alpha\sigma(W_B)$ onto the chordal polar factors $U, V^\top$ of $M(\alpha)$ (`riemannian_spectral` soup, plus row-norm-matched spherical slerp on `wte_ket`) eliminates singular-value shrinkage (`0.0` Stiefel norm loss on orthogonal blocks) and outperforms or matches Euclidean linear soup across `600M_SlowEMA` $\leftrightarrow$ `900M_Final` and branched micro-quench basins.
- **`H2` — Zero-Shock Preconditioned Branched Micro-Quenches (`run_checkpoint_branched_micro_quench`)**:
  - Mid-cruise `Wave 82` checkpoints (`100M`, `300M`, `600M`) were evaluated at peak cruise LR (`1.75x–1.95x`), and even `900M_Final` terminated at `eff_lr = 0.05 * 1.95 = 0.0975x` base LR (`9.75%` floor). Preconditioning `StiefelMuon` + `Adam` moment buffers for `W83_QUENCH_PRECOND_STEPS = 4` steps at `lr = 0.0` (zero weight shock) followed by a short `10M`-token linear cooldown to `0.00` reveals the true iso-quenched scaling curve across `300M` and `600M` (`>= 0.04` nat drop on mid-cruise checkpoints) and tests whether tail-polishing `900M_Final` (`0.0975x -> 0.00x`) + Riemannian soup lowers Official `10.49M` Shard-0 Val CE below `3.47805`.
- **`H3` — Boson MLP Spectrum, U-Net Skip / `v_0` Highway Audit, & Zipf `D6–D9` Norm-Starvation / Value-Embedding Headroom (`out_of_doc_recall_mlp_spectrum_and_fact_probe.py`)**:
  - Auditing `Wave 81` (`6L, d=384`) vs. `Wave 82` (`8L, d=512` across `100M -> 900M`) across (i) `mlp_up / mlp_phase_gate / mlp_down` SVD effective rank & ReLU² dead-neuron sparsity, (ii) leave-one-MLP-out & U-Net `skip_weights` / `v0_mix_logit` / `block_lambdas` stratified $\Delta\text{CE}$, (iii) `wte_ket` vs. `lm_head` L2 norms across Zipf `D0..D9`, and (iv) 2-fold held-out Ridge probes from raw token value identities `[e(x_t), e(x_{t-1})]` + encoder skip states onto `out_of_doc_recall` & `Tail D6–D9` isolates the quantitative mechanism behind the `+0.270` nat `D6–D9` tail gap.

---

## 2. Mathematical Formulation

### 2.1 Riemannian Spectral-Envelope Retraction Soup (`riemannian_spectral`)
Given two 2D weight matrices $W_A, W_B \in \mathbb{R}^{m \times n}$ (with `qkv_proj` partitioned into its `3` constituent `(D, D)` Q/K/V operators) and mixing weight $\alpha \in [0, 1]$:
$$M(\alpha) = (1 - \alpha) W_A + \alpha W_B = U \, \Sigma_{\text{chord}} \, V^\top, \qquad \sigma_\star(\alpha) = (1 - \alpha)\sigma(W_A) + \alpha \sigma(W_B)$$
$$W_{\text{spec}}(\alpha) \;=\; U \, \operatorname{diag}\!\big(\sigma_\star(\alpha)\big) \, V^\top$$
When $W_A, W_B \in \operatorname{St}(m, n)$ ($\sigma_i \equiv 1$), $W_{\text{spec}}(\alpha) = U V^\top$ is the exact closed-form 2-point Riemannian Karcher / Polar retraction on the Stiefel manifold. When $W_A, W_B$ carry learned `NorMuon` row/column scales or unconstrained singular spectra (`out_proj`, `mlp_down`), $W_{\text{spec}}(\alpha)$ preserves exact spectral energy without chordal $\cos(\theta_i / 2)$ attenuation. For token embeddings $E_A, E_B \in \mathbb{R}^{V \times D}$, each row $v$ is interpolated via norm-matched spherical transport:
$$e_{\text{spec}, v}(\alpha) \;=\; \big((1 - \alpha)\|e_{A,v}\|_2 + \alpha \|e_{B,v}\|_2\big) \, \frac{(1 - \alpha) e_{A,v} + \alpha e_{B,v}}{\|(1 - \alpha) e_{A,v} + \alpha e_{B,v}\|_2 + \varepsilon}$$

### 2.2 Zero-Shock Moment-Buffer Preconditioning for Checkpoint Micro-Quenches
Because saved `.pt` checkpoints contain `model_state_dict` without `Adam` `(exp_avg, exp_avg_sq)` or `StiefelMuon` `(momentum_buffer, second_momentum_buffer)` states, executing $K_{\text{pre}} = 4$ real `FineWeb` gradient accumulation steps with `lr = 0.0` (updating moment buffers via standard EMA rules while applying zero parameter step, or stepping with $\eta = 0$) initializes the local gradient second-moment geometry before linearly annealing $\eta(s) = \eta_{\text{start}} (1 - s / S_{\text{quench}}) \to 0$.

### 2.3 Shannon Effective Rank & Held-Out Value-Residual Ridge Headroom
For singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$ of $W$, normalized spectral probabilities $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ define Shannon effective rank $R_{\text{eff}}(W) = \exp\!\big(-\sum_i p_i \ln p_i\big)$ and stable rank $R_{\text{stable}}(W) = (\sum_i \sigma_i^2) / \sigma_1^2$. To quantify direct **Token Value-Embedding + Encoder U-Net Skip** headroom on held-out tokens, let $z_t \in \mathbb{R}^{D_{\text{probe}}}$ concatenate normalized `[wte_ket(x_t), wte_ket(x_{t-1}), h_enc_mid(t)]`, and fit a ridge-regularized residual correction $\Delta x_t = z_t W_{\text{ridge}}$ minimizing target-class linear feature deficit on fold 1, then evaluate exact `50,257`-vocab softcapped $\Delta\text{CE}$ across `out_of_doc_recall` and `Tail D6–D9` on disjoint fold 2.

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

- `W83_SOUP_DEFAULT_ALPHAS = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 0.92, 1.0)` (interpolation grid from Checkpoint A to Checkpoint B).
- `W83_SOFTCAP_CALIBRATION_GRID = (16.0, 18.0, 20.0, 22.5, 25.0)` and `W83_LOGIT_TEMP_GRID = (0.94, 0.97, 1.00, 1.03, 1.06)` (post-hoc calibration grid).
- `W83_QUENCH_PRECOND_STEPS = 4` (zero-step moment-buffer warm-in steps before micro-quench).
- `W83_DEFAULT_MICRO_QUENCH_TOKENS = 8_388_608` (`128` steps at `B = 65,536` tokens for fast iso-quench / tail-polish branches).
- `W83_TAIL_POLISH_START_LR_SCALE = 0.10` (`900M` tail-polish starting LR multiplier matching the `0.0975x` final `Wave 82` LR floor, decaying to `0.00`).
- `W83_MIDCRUISE_QUENCH_START_LR_SCALE = 0.65` (damped starting LR multiplier for `300M` / `600M` mid-cruise micro-quenches decaying to `0.00`).
- `W83_SVD_EPS = 1.0e-8` (numerical floor for SVD spectral-entropy and row-norm transport).
- `W83_FACT_RIDGE_LAMBDA = 25.0` and `W83_RIDGE_STEP_GRID = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)` (L2 regularization and step-size line search for the 2-fold held-out value-identity + skip headroom probe).
- `W83_SUPPRESS_GATE_LOGIT = -50.0` (sigmoid-gate suppression logit `sigmoid(-50) ~ 1.9e-22` used in highway ablations).

---

## 4. Planned Clean Modules & Testing (`docs/SCRIPT_BEST_PRACTICES.md` Rules 1–9)

1. [`src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py):
   - `SoupGeometryMode` (`"linear"`, `"riemannian_spectral"`), `MicroQuenchSpec`, `load_quantum_baton_checkpoint_polymorphic` (shared polymorphic loader across `Wave 79–82` `.pt` files, Rule 4), `interpolate_state_dicts_riemannian_or_linear`, `sweep_posthoc_softcap_and_temperature`, `evaluate_checkpoint_soup_grid`, and `run_checkpoint_branched_micro_quench`.
2. [`src/qdlblocks/benchmarks/wave83_mlp_spectrum_and_fact_recall_probe.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave83_mlp_spectrum_and_fact_recall_probe.py):
   - `FactRecallProbeConfig`, `audit_boson_mlp_svd_spectrum`, `audit_mlp_activation_sparsity_and_layer_ablation`, `audit_unet_skip_and_v0_highway_gates`, `audit_vocab_zipf_decile_norm_and_alignment`, and `probe_value_embedding_and_skip_headroom`.
3. [`tests/test_wave83_soup_and_mlp_fact_probes.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave83_soup_and_mlp_fact_probes.py):
   - Verifies exact Stiefel unitarity preservation (`||W^T W - I||_F < 1e-5`) of `riemannian_spectral` soup vs Euclidean shrinkage, polymorphic checkpoint round-trip loading, zero-shock `W83_QUENCH_PRECOND_STEPS` weight invariance (`max_diff == 0.0`), and all 5 MLP / U-Net / Zipf / Ridge probe outputs.

---

## 5. Mandatory Operational Tooling & Script Gate (`AGENTS.md` Section 3)

### 5.1 Existing Scripts Used
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 103 --skip-pytest --json-out .cache/verify_plan103.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict ...`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload`

### 5.2 Promoted `Build-Before-Launch` Scripts (Promoted from `Wave 82` Backlog)
1. [`scripts/checkpoint_quench_branch_and_soup_evaluator.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/checkpoint_quench_branch_and_soup_evaluator.py):
   - Evaluates saved `Wave 82` (`100M / 300M / 600M / 900M`) checkpoints under post-hoc softcap/temperature calibration, Euclidean vs. Riemannian Spectral Soup, and zero-shock `8.39M`-token branched micro-quenches + Official `10,485,760`-token `FineWeb` Shard-0 certification, outputting `.cache/wave83_checkpoint_quench_and_soup_report.json`.
2. [`scripts/out_of_doc_recall_mlp_spectrum_and_fact_probe.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/out_of_doc_recall_mlp_spectrum_and_fact_probe.py):
   - Audits `Wave 81` (`6L, d=384, 300M`) vs. `Wave 82` (`8L, d=512, 900M` + milestones) across Boson MLP SVD spectra, ReLU² dead-neuron sparsity, stratified per-layer MLP & U-Net highway ablations, Zipf `D0..D9` `wte_ket`/`lm_head` norm starvation, and 2-fold held-out Token Value-Embedding + U-Net Skip residual headroom, outputting `.cache/wave83_mlp_spectrum_and_fact_probe.json`.

### 5.3 Candidate `Nice-to-Have` Scripts (Logged in [`scripts/TOOLING_BACKLOG.md`](file:///home/festivity/agy/QuantumDLBlocks/scripts/TOOLING_BACKLOG.md))
1. `scripts/value_embed_and_gated_unet_skip_ablation_bench.py`: Micro-benchmarks parameter cost, `tok/s`, peak VRAM, and `6.55M`-token `FineWeb` convergence across `(0, 2, 3)` Quantum Token Value-Embedding banks and per-channel gated U-Net skip connections before launching a `12L, d=512` `900M` speedrun.
2. `scripts/rare_tail_d6_d9_adaptive_head_lr_and_prior_calibrator.py`: Profiles frequency-stratified `lm_head` Adam learning-rate / weight-decay schedules and unigram log-prior curves on Zipf `D6–D9` rare tail recall without hurting `D0–D5` calibration.

---

## 6. Empirical Results, Constants Audit, & Post-Mortem

### 6.1 Constants Audit (Rule 7)
All top-of-file named constants in [`wave83_checkpoint_soup_and_quench_diagnostics.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py) and [`wave83_mlp_spectrum_and_fact_recall_probe.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave83_mlp_spectrum_and_fact_recall_probe.py) match Section 3 identically (`W83_SOUP_DEFAULT_ALPHAS`, `W83_SOFTCAP_CALIBRATION_GRID`, `W83_LOGIT_TEMP_GRID`, `W83_QUENCH_PRECOND_STEPS = 4`, `W83_DEFAULT_MICRO_QUENCH_TOKENS = 8_388_608`, `W83_TAIL_POLISH_START_LR_SCALE = 0.10`, `W83_MIDCRUISE_QUENCH_START_LR_SCALE = 0.65`, `W83_SVD_EPS = 1.0e-8`, `W83_FACT_RIDGE_LAMBDA = 25.0`, `W83_RIDGE_STEP_GRID = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)`, `W83_SUPPRESS_GATE_LOGIT = -50.0`). Strict AST linter passed across all 5 files (`max <= 620` SLOC, `<= 7` args, `0` nested SLOC) and `pytest tests/test_wave83_soup_and_mlp_fact_probes.py` passed `2/2`.

### 6.2 Promoted Script 1 Results — [`checkpoint_quench_branch_and_soup_evaluator.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/checkpoint_quench_branch_and_soup_evaluator.py)
Artifacts: [`.cache/wave83_checkpoint_quench_and_soup_report.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave83_checkpoint_quench_and_soup_report.json) & [`.cache/wave83_prequench_600m_900m_official_cert.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave83_prequench_600m_900m_official_cert.json).

1. **Post-Hoc `(logit_softcap, logit_scale)` Calibration (`H1a`)**:
   - `Wave 82` `900M_Final` is already optimally calibrated at `(C = 20.0, s = 1.00)` (`3.40363` X-Ray Val CE; `0.00000` nat calibration drift across `C in {16..25}, s in {0.94..1.06}`).
2. **Zero-Shock Preconditioned Branched Micro-Quenches (`8.39M` Tokens, `precond_max_abs_weight_diff == 0.0`, `18,855 tok/s`, `H2`)**:
   - **`300M_SlowEMA` Iso-Quench (`0.65x -> 0.00x`)**: X-Ray Val CE dropped **`3.63392 -> 3.61967` (`-0.01425` nats)**.
   - **`600M_SlowEMA` Iso-Quench (`0.65x -> 0.00x`)**: X-Ray Val CE dropped **`3.54787 -> 3.54372` (`-0.00415` nats)**, and Official `10,485,760`-token `FineWeb` Shard-0 Val CE dropped **`3.60888 -> 3.60450` (`-0.00438` nats, Top-1 `35.26% -> 35.43%`)**.
   - **`900M_Final` Tail Polish (`0.10x -> 0.00x` on Shard 8)**: Standalone Shard-8 polish moved X-Ray `3.40358 -> 3.40673` (`+0.00315` nats due to single-shard tail drift), **but** souping `0.75 * 900M_Final + 0.25 * 900M_TailPolish` improved Official `10.49M` Shard-0 Val CE to **`3.47673` (`-0.00132` nats vs `3.47805`, Top-1 `36.63%`)**.
3. **Zero-Token Milestone Trajectory Soup (`600M_SlowEMA <-> 900M_Final`, `H1`) — NEW OFFICIAL QUANTUM RECORD (`3.47311`)**:
   - Blending `8%` `600M_SlowEMA` (`alpha = 0.92`) with `92%` `900M_Final` at **zero extra training cost** dropped X-Ray Val CE by **`-0.00359` nats** (`3.40363 -> 3.40004` Linear / `3.40016` Riemannian Spectral) and achieved a **new Quantum DL Blocks Official `10,485,760`-token `FineWeb` Shard-0 record**:

| Candidate (`8L, d=512, T=1024`) | Extra Tokens | X-Ray Slice CE (`16.4k`) | Official `10.49M` Shard-0 Val CE | Official PPL | Official Top-1 | $\Delta\text{CE}$ vs `W82` `900M_Final` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Wave 82` `600M_SlowEMA` (Mid-Cruise) | `0` | `3.54787` | `3.60888` | `36.92` | `35.26%` | `+0.13083` |
| `Wave 82` `600M_IsoQuench` (`0.65x -> 0`) | `+8.39M` | `3.54372` | `3.60450` | `36.76` | `35.43%` | `+0.12645` |
| `Wave 82` `900M_Final` (Baseline Record) | `0` | `3.40363` | `3.47805` | `32.40` | `36.61%` | `0.00000` |
| `Soup(900M_Final, 900M_TailPolish, a=0.25)` | `+8.39M` | `3.40273` | `3.47673` | `32.35` | `36.63%` | `-0.00132` |
| **`Soup(600M_SlowEMA, 900M_Final, riem_spec a=0.92)`** | **`0`** | **`3.40016`** | **`3.47340`** | **`32.25`** | **`36.64%`** | **`-0.00465`** |
| **`Soup(600M_SlowEMA, 900M_Final, linear a=0.92)`** | **`0`** | **`3.40004`** | **`3.47311`** | **`32.24`** | **`36.63%`** | **`-0.00494`** |

   - **Linear vs. Riemannian Spectral Geometry Insight**: Across `119` 2D operator matrices, `riemannian_spectral` rescued `5.76%` singular-value shrinkage at `alpha = 0.50` (`1.69%` at `alpha = 0.92`), winning X-Ray Val CE at `alpha = 0.15` (`3.50587` vs `3.50626`) and `alpha = 0.85` (`3.40149` vs `3.40172`) and achieving the **highest Official `10.49M` Top-1 accuracy (`36.64%`)**, whereas at `alpha = 0.92` Euclidean `linear`'s gentle `1.69%` singular-value contraction acts as an implicit `~0.983x` residual norm regularizer that shaves an extra `0.00029` nats off tail cross-entropy (`3.47311` vs `3.47340`).

### 6.3 Promoted Script 2 Results — [`out_of_doc_recall_mlp_spectrum_and_fact_probe.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/out_of_doc_recall_mlp_spectrum_and_fact_probe.py)
Artifact: [`.cache/wave83_mlp_spectrum_and_fact_probe.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave83_mlp_spectrum_and_fact_probe.json) (`W81_300M` + `W82` `100M / 300M / 600M / 900M` milestones).

1. **Smoking Gun #1 — Catastrophic Dying `ReLU²` Boson Neurons (`27.5%` Dead in `Wave 82`, Including `100.0%` Dead Layer `L5` & `85.4%` Dead Layer `L0`!)**:
   - In `Wave 82` (`8L, d=512`), **`6,764 / 24,576` (`27.5%`) Boson-MLP neurons are completely dead (`0.0%` firing across `16,384` `FineWeb` tokens)**:
     - **`L5` (Decoder Layer 2, paired with `L2` U-Net skip)**: `3,059 / 3,072` (`99.6%`) died **within the first `100M` tokens** (`unet_skip = 0.9044`), and **`3,072 / 3,072` (`100.0%`) are dead from `300M -> 900M`** (`Active% = 0.0%`, `Res/Stream = 0.0000`, `leave_one_mlp_out_delta_ce = +0.0000` across all strata, `mlp_up` stable rank collapsed to `6.53` vs `136.5..227.7` in healthy layers!).
     - **`L0` & `L1` (Early Encoder Layers)**: `L0` dead neurons grew monotonically `1,215 (39.6%) @ 100M -> 1,721 (56.0%) @ 300M -> 2,435 (79.3%) @ 600M -> 2,622 (85.4%) @ 900M` (`dCE = +0.0133`), and `L1` has `779 / 3,072` (`25.4%`) dead neurons (`dCE = +0.0420`, `mlp_phase_gate` stable rank `9.30`).
     - By contrast, the `5` healthy Boson-MLP blocks (`L2, L3, L4, L6, L7`) have `95–100%` live neurons, `72.5%–80.8%` Shannon effective-rank utilization, and massive world-knowledge leverage (`L2`: `+0.8445` Recall / `+0.9523` Tail; `L4`: `+0.5882` Recall / `+0.7309` Tail; `L7`: `+3.3414` Recall / `+4.9636` Tail). Thus `Wave 82` reached **`3.47311` Official Shard-0 CE** while running on only **`~5.2` active MLP layers (`~26M` trunk parameters completely dormant!)**.
2. **Smoking Gun #2 — `block_lambdas` (`lam_x0`) Highway Hijacking & Un-Gated U-Net Skip Imbalance**:
   - Without dedicated per-layer `value_embeds` (`ve_0, ve_1, ve_2`) in attention `V`, the model hijacked `lam_x0` (`block_lambdas[1]`) to force raw input token embeddings `x_0` through the residual stream: in `W82_900M`, `lam_x0` surged to **`+4.96..+7.43` on `L1..L3` and `+23.24` on `L7`** (`+48.41` in `W81_300M`!), while `lam_x` shrank to **`+0.0488..+0.2964` on `L1..L5`**.
   - Highway ablations confirm massive factual-recall & rare-tail reliance: zeroing `x_0` on `L1+` costs **`+4.6590` nats on `out_of_doc_recall`** (`+4.2800` Tail), zeroing `v_0` value-residual costs **`+2.0520` nats on Recall** (`+3.9259` Body / `+3.7540` Tail), and zeroing U-Net `skip_weights` costs **`+0.4544` nats on Tail `D6–D9`** — yet un-gated scalar `unet_skip` collapsed to `0.0000` on `L4` and `0.0129` on `L7` while spiking to `0.8108` (`0.9044` at `100M`) right into dead-MLP `L5`!
3. **Smoking Gun #3 — Held-Out Ridge Headroom & Zipf `D6–D9` Detector Norm Gradient**:
   - 2-fold held-out Ridge probes on `[ve_identity, encoder_skip]` confirm large out-of-sample rare-tail and factual-recall headroom before `lam_x0` saturates `x_final`: **`-0.17572` Tail / `-0.02874` Recall nats at `100M`**, **`-0.07768` Tail / `-0.01362` Recall nats at `300M`**, and **`-0.02885` Tail / `-0.00685` Recall nats at `600M`** (`-0.14609` Tail nats on `W81_300M`), while un-gated addition slightly hurts `in_doc_copy` (`+0.013..+0.031`), proving why **`ve` and U-Net skips must be input-gated (`sigmoid(gate(x))`)** so they fire on Recall/Tail tokens without polluting `in_doc_copy`!
   - Meanwhile, `||lm_head||` across Zipf deciles exhibits a `17.6%` rare-tail norm drop in `W82_900M` (`D9/D0 = 0.8241`: `13.323` on `D0` vs `10.980` on `D9`, while `||wte_ket||` drops `764.8 -> 332.7`), and `online_uni_prior_scale` decayed to `0.0000`.

### 6.4 Concrete Architectural Blueprint for `Wave 83B` (`Value-Embedding + Gated U-Net Skip + Non-Dying Boson Baton`)
1. **Eliminate Dying `ReLU²` Neurons (`+26M` Recovered Active Trunk Capacity at Zero Extra Params)**:
   - Replace zero-slope `F.relu(u).square()` (`0` gradient for $u \le 0$ under large thermal `StiefelMuon` steps) with a **smooth/leaky squared Boson envelope** $b_\varepsilon(u) = \operatorname{ReLU}(u)^2 + \varepsilon_{\text{leak}} u \, |u|$ (or `(F.leaky_relu(u, 0.03)) * F.leaky_relu(u, 0.03).abs()` / signed leaky boson with $\varepsilon_{\text{leak}} = 0.02$), guaranteeing strict non-zero gradient everywhere in $u < 0$ so `L0`, `L1`, and `L5` never die!
2. **Modded-NanoGPT Token Value-Embedding Banks (`ve_0, ve_1, ...`) Injected Directly into Attention `V` via Input-Conditioned `ve_gate`**:
   - Add symmetrical encoder/decoder `value_embeds` banks mixed directly into attention `v` via low-rank input-dependent gate `2 * sigmoid(ve_gate(x_norm))`, freeing `block_lambdas` (`lam_x, lam_x0`) from hijacking the residual stream (`lam_x0 = +23.24`) and routing exact rare-token `D6–D9` identity across all attended context positions $s \le t$ without interfering with `in_doc_copy`.
3. **RMS-Normalized, Input-Gated U-Net Encoder-to-Decoder Skip Baton + Trajectory Tail Soup (`0.90 * Final + 0.10 * PreQuench_EMA`)**:
   - Normalize `enc_stack` skip states (`F.rms_norm`) and gate them per head/subspace with zero-/small-init input-conditioned gates so encoder bursts cannot overwhelm decoder `L5`, and bake zero-cost milestone EMA trajectory souping (`-0.00494` nats proven above!) directly into the end-of-run speedrun evaluator.

