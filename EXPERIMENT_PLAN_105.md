# `EXPERIMENT_PLAN_105.md` — `Wave 84`: Context-Conditional Quantum Lindblad Denoising (`Design A`), Auxiliary Spherical Score-Matching, & Deterministic Euler–Riemannian Refinement (`Design B`)

## 1. Executive Summary & Quantitative Hypotheses

While `Wave 83B` ([`EXPERIMENT_PLAN_104.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_104.md)) eliminates Boson-MLP neuron death (`monotone_leaky_boson`), encoder-to-decoder U-Net skip shock (`RMSMatchedHeadGatedUNetSkip`), and single-token value-norm starvation (`value_embeds`), standard autoregressive next-token training still leaves three major diffusion-and-memory opportunities untapped under the `modded-nanogpt` rules (untouched token streams, exact causal validation normalization $\sum_{v=0}^{50,256} P(v \mid x_{<t}) = 1$, default `torch.compile`, uncapped parameter count):

1. **Zero-FLOP Multi-Token Lexical Memory + Input Overfitting Control (`Design A`)**: Standard `Layer 0` begins from isolated unigram embeddings and expends early dense `StiefelMuon` trunk GEMMs reconstructing surface bigrams/trigrams. Adding a zero-matmul-FLOP **Multi-Hash Causal Bigram Ket Bank** $E_{\text{hash}}(x_{t-1}, x_t)$ (`O(1)` gather, rank-shardable across `8xH100` `640 GB` HBM3e) injects immediate multi-token lexical memory, while corrupting non-`<BOS>` input/prior kets via an **Orthogonal Spherical Lindblad Depolarizing Channel** ($\tau_t \in [0, \tau_{\max}]$) prevents hash-table memorization and trains the 8-layer Quantum U-Net trunk to act as a context-conditional quantum denoiser on $\mathbb{S}^{D-1}$.
2. **Context-Conditional Quantum Score-Denoising as an Auxiliary Learning Task (`Aux Ket-Flow`)**: Standard Cross-Entropy supervises the trunk context ket $c_t = \operatorname{RMSNorm}(x_{\text{trunk}}(t))$ solely through a flat `50,257`-way softmax dominated early in training by high-frequency `D0–D1` tokens. Adding a training-only **Conditional Spherical Flow / Score-Matching Objective** $\mathcal{L}_{\text{denoise}}$ (`O(B T D)`, zero `50,304`-vocab GEMMs, `0` validation FLOPs when $S = 0$) forces $c_t$ to reconstruct the continuous Riemannian tangent direction toward the detached target detector ket $|u_{\star}(t)\rangle = \operatorname{stopgrad}(\operatorname{RMSNorm}(w_{\text{head}}[y_t]))$ across all noise levels $\tau_t \sim \mathcal{U}[0, 1]$.
3. **Post-Trunk Deterministic Euler–Riemannian Tangent Transport (`Design B`, $S \in \{1, 2\}$)**: Rather than relying on a single flat inner product $\langle w_v, c_t \rangle$ to separate `50,257` classes, integrating the learned conditional score field $\mathcal{V}_{\theta}(|z_t^{(s)}\rangle, c_t, \tau_s) \in T_{z_t^{(s)}}\mathcal{S}$ for $S \in \{1, 2\}$ attention-free **Euler–Riemannian Predictor–Corrector Steps** curves decision boundaries on the unit ket sphere while preserving `100%` single-pass causal probability normalization at validation. *(Note: `Design C` noisy future sequence expansion is intentionally omitted in `Wave 84` to preserve exact $T = 1024$ `FlexAttention` block-mask alignment and avoid sequence-expansion FLOP tax, while retaining our zero-attention `HorizonPooledCausalMTPMPSSweep`.)*

`Wave 84` implements `Design A`, `Aux Ket-Flow`, and `Design B` in dedicated flag-free modules (leaving `Waves 79–83B` 100% frozen per Rule 6), runs a 6-arm progressive causal ablation screen (`D0..D5`) on `8L, d=512, T=1024`, and launches the Pareto-winning `300M–900M` `FineWeb` speedrun:

- **`H1` — Orthogonal Lindblad Input/Prior Corruption + Multi-Hash Bigram Ket Bank (`Design A`, `D1` vs `D0`)**:
  - Applying trace-preserving orthogonal spherical Lindblad noise $|\tilde{\psi}_t^{(0)}\rangle = \sqrt{1 - \tau_t}|\psi_t^{(0)}\rangle + \sqrt{\tau_t}|\eta_{t,\perp}\rangle$ ($\langle \psi_t^{(0)}, \eta_{t,\perp} \rangle = 0$, `<BOS>` and `CopyGate` `ket0` kept `100%` clean, $\tau_{\max} \to 0$ across WSD quench) over a 2-prime `65,536`-bucket head-normalized `MultiHashBigramKetBank` improves `FineWeb` Shard-0 `Val CE` by **`<= -0.010` nats** over `D0_W83B_BASELINE` in the `4.19M`-token screen (`<= 4%` throughput overhead, `0` extra matmul FLOPs in the hash gather).
- **`H2` — Zero-Inference-Cost Auxiliary Conditional Quantum Score Denoiser (`D2` vs `D0`)**:
  - Training `c_t` with the auxiliary Riemannian tangent flow-matching loss $\lambda_{\text{denoise}} \mathcal{L}_{\text{denoise}}$ ($\lambda_{\text{denoise}} = 0.15$, $S = 0$ inference steps) improves `out_of_doc_recall` and `Tail D6–D9` `Val CE` over `D0_W83B_BASELINE` (`< 0.0` $\Delta\text{CE}$) at **`100.0%` identical validation throughput and parameter count**.
- **`H3` — Unified `Design A + Design B` Euler–Riemannian Predictor–Corrector Speedrun (`D3..D5`, Target New Quantum Record `< Wave 83B` & `< 3.43` Official Shard-0 Val CE)**:
  - Unrolling $S \in \{1, 2\}$ tangent-projected Euler–Riemannian refinement steps along $\mathcal{V}_{\theta}$ (`< 6%` step-time cost, zero radial norm drift $\|\operatorname{RMS}(z^{(S)}) - 1\|_{\infty} < 10^{-5}$) stacks constructively with `Design A` in `D5_UNIFIED_DESIGN_A_PLUS_B`, wins the wall-clock Pareto screen, and sets a new Official `10,485,760`-token `FineWeb` Shard-0 Quantum record.

---

## 2. Mathematical Formulation

### 2.1 `Design A`: Multi-Hash Causal Bigram Ket Bank & Orthogonal Spherical Lindblad Channel
For consecutive intra-document tokens $(x_{t-1}, x_t)$ (masked to `0` whenever $t = 0$ or $x_t = \text{BOS}$ or $x_{t-1} = \text{BOS}$ so zero cross-document bigram leakage occurs across packed `<BOS>` boundaries), compute $K_{\text{hash}} = 2$ universal prime hashes into $B_{\text{hash}} = 65,536$ (`2^{16}`) buckets:
$$h_k(x_{t-1}, x_t) \;=\; \big(p_{k,1}\,x_{t-1} \;\oplus\; p_{k,2}\,x_t\big) \bmod B_{\text{hash}}, \qquad k \in \{0, 1\}$$
Look up low-rank ket rows $e_{t,k} = E_{\text{hash}}^{(k)}[h_k(x_{t-1}, x_t)] \in \mathbb{R}^{d_{\text{hash}}}$ ($d_{\text{hash}} = 256$), lift via `StiefelMuon` semi-orthogonal operator $U_{\text{hash}} \in \mathrm{St}(D, d_{\text{hash}})$, apply head-wise `F.rms_norm` in $\mathbb{R}^{32} \cong \mathbb{C}^{16}$ (`0%` Zipf norm starvation), and blend into the trunk input ket via input-conditioned gate $g_{\text{hash}}(t) = 2\sigma(W_{\text{hash-gate}} h_0(t)_{1:32}) \cdot \gamma_{\text{hash}}$:
$$|\psi_t^{(0)}\rangle \;=\; \operatorname{RMSNorm}_{\mathbb{R}^D}\!\Big(x_{\text{wte}}(t) \;+\; \mathbb{I}[\text{valid\_bigram}(t)] \cdot g_{\text{hash}}(t) \odot \operatorname{RMSNorm}_{\text{head}}\!\big(U_{\text{hash}}(e_{t,0} + e_{t,1})\big)\Big)$$
During **training** on non-`<BOS>` positions, sample $\tau_t \sim \mathcal{U}[0, \tau_{\max}(\tau_{\text{prog}})]$ where $\tau_{\max}(\tau_{\text{prog}})$ anneals linearly to `0.0` during WSD cooldown ($\tau_{\text{prog}} \in [0.78, 1.0]$). Sample Gaussian $\zeta_t \sim \mathcal{N}(0, I_D)$, project strictly orthogonal to $|\psi_t^{(0)}\rangle$, and normalize to unit RMS:
$$|\eta_{t,\perp}\rangle \;=\; \operatorname{RMSNorm}_{\mathbb{R}^D}\!\left(\zeta_t - \frac{\langle \psi_t^{(0)}, \zeta_t \rangle}{D}\,|\psi_t^{(0)}\rangle\right), \qquad |\tilde{\psi}_t^{(0)}\rangle \;=\; \sqrt{1 - \tau_t}\,|\psi_t^{(0)}\rangle \;+\; \sqrt{\tau_t}\,|\eta_{t,\perp}\rangle$$
Because $\langle \psi_t^{(0)}, \eta_{t,\perp} \rangle = 0$ and $\operatorname{RMS}(\psi_t^{(0)}) = \operatorname{RMS}(\eta_{t,\perp}) = 1$, $\|\tilde{\psi}_t^{(0)}\|_{\text{RMS}} \equiv 1$ deterministically and $\mathbb{E}_{\zeta}[|\tilde{\psi}_t^{(0)}\rangle\langle\tilde{\psi}_t^{(0)}|] = (1 - \tau_t)|\psi_t^{(0)}\rangle\langle\psi_t^{(0)}| + \frac{\tau_t}{D-1}(I_D - |\psi_t^{(0)}\rangle\langle\psi_t^{(0)}|)$ is an exact trace-preserving Lindblad depolarizing channel. Meanwhile, `ket0` passed to `SurprisalConditionedWalshBiTriggerCopyGate` remains `100%` uncorrupted.

### 2.2 Auxiliary Conditional Quantum Score-Matching Objective (`Aux Ket-Flow`)
Let $c_t = \operatorname{RMSNorm}_{\mathbb{R}^D}(x_{\text{trunk}}(t)) \in \mathcal{S}$ be the causal trunk output ket and $|u_{\star}(t)\rangle = \operatorname{stopgrad}(\operatorname{RMSNorm}_{\mathbb{R}^D}(w_{\text{head}}[y_t])) \in \mathcal{S}$ be the detached unit-RMS target detector ket for $y_t$. During training, sample $\tau_t \sim \mathcal{U}[0, 1]$ and independent unit-RMS noise $|\xi_t\rangle \in \mathcal{S}$ (zero target leakage into $c_t$), and form the chordal-spherical interpolant:
$$|\psi_t^{(\tau_t)}\rangle \;=\; \operatorname{RMSNorm}_{\mathbb{R}^D}\!\Big((1 - \tau_t)\,|\xi_t\rangle \;+\; \tau_t\,|u_{\star}(t)\rangle\Big)$$
Define the conditional Riemannian velocity operator $\mathcal{V}_{\theta}(|z\rangle, c_t, \tau) \in T_z\mathcal{S}$ using a `monotone_leaky_boson` + `ComplementarySchur` block modulated by Fourier time features $\phi(\tau) \in \mathbb{R}^{32}$ and projected strictly onto the tangent plane $T_z\mathcal{S}$:
$$\mathcal{V}_{\theta}\!\big(|z\rangle, c_t, \tau\big) \;=\; \operatorname{proj}_{T_z\mathcal{S}}\!\big(f_{\theta}(|z\rangle, c_t, \phi(\tau))\big), \qquad \operatorname{proj}_{T_z\mathcal{S}}(v) \;:=\; v \;-\; \frac{\langle z, v \rangle}{D}\,z$$
The auxiliary conditional quantum denoiser loss matches the tangent-projected target direction $v_{\star,\perp}(t) = \operatorname{proj}_{T_{\psi_t^{(\tau_t)}}\mathcal{S}}(|u_{\star}(t)\rangle)$:
$$\mathcal{L}_{\text{denoise}} \;=\; \frac{1}{BT}\sum_{b,t} \big(0.5 + \tau_{b,t}\big)\,\frac{1}{D}\Big\|\mathcal{V}_{\theta}\!\big(|\psi_{b,t}^{(\tau_{b,t})}\rangle,\, c_{b,t},\, \tau_{b,t}\big) \;-\; v_{\star,\perp}(b, t)\Big\|_2^2$$
$$\mathcal{L}_{\text{total}} \;=\; \mathcal{L}_{\text{CE}} \;+\; \mathcal{L}_{\text{MTP}} \;+\; \lambda_{\text{denoise}}\,\mathcal{L}_{\text{denoise}}$$

### 2.3 `Design B`: Deterministic $S$-Step Euler–Riemannian Tangent Transport ($S \in \{0, 1, 2\}$)
On both training and validation causal readout paths, initialize $|z_t^{(0)}\rangle = c_t \in \mathcal{S}$. For $S \ge 1$ deterministic flow steps $s \in \{0, \dots, S-1\}$ at fixed collocation times $\tau_s = \frac{1 + s}{S + 1}$ (e.g., $\tau_0 = 0.5$ for $S = 1$; $\tau_0 = 1/3, \tau_1 = 2/3$ for $S = 2$):
$$|z_t^{(s+1)}\rangle \;=\; \operatorname{RMSNorm}_{\mathbb{R}^D}\!\Big(|z_t^{(s)}\rangle \;+\; \frac{\gamma_{\text{flow}, s}}{S}\,\mathcal{V}_{\theta_s}\!\big(|z_t^{(s)}\rangle,\, c_t,\, \tau_s\big)\Big)$$
with learnable scalar step gain $\gamma_{\text{flow}, s}$ initialized to `0.15` (so Step-0 perturbations are gentle and strictly tangent to $|z_t^{(s)}\rangle$). Final causal logits are evaluated on $|z_t^{(S)}\rangle$ via `lm_head` + `CopyGate` + `logit_softcap`.

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

- `W84_HASH_NUM_TABLES = 2`, `W84_HASH_BUCKETS = 65_536`, `W84_HASH_LOWRANK_DIM = 256`, `W84_HASH_PRIME_A = (2654435761, 2246822519)`, and `W84_HASH_PRIME_B = (1597334677, 3266489917)` (`2`-table universal causal bigram hash ket bank, `33.82M` params = `~676 MB` training VRAM, `0` dense lookup FLOPs).
- `W84_HASH_INIT_STD = 0.50`, `W84_HASH_HEAD_INIT_SCALE = 0.35`, and `W84_HASH_BASE_LR = 0.06` (`Adam` base LR and head-normalized initial scale for `MultiHashBigramKetBank`).
- `W84_LINDBLAD_TAU_MAX = 0.20` (peak input/prior Lindblad depolarizing corruption fraction $\tau_t \in [0, 0.20]$ during WSD cruise, preserving $\cos\theta_t = \sqrt{1 - \tau_t} \ge 0.894$ semantic fidelity and annealing linearly to `0.0` across WSD quench $\tau_{\text{prog}} \in [0.78, 1.0]$).
- `W84_DENOISE_LOSS_WEIGHT = 0.15` and `W84_DENOISE_TIME_FREQS = 16` (`32`-D sin/cos Fourier $\tau$-embedding width and auxiliary conditional score-matching loss weight $\lambda_{\text{denoise}}$).
- `W84_REFINER_EXPANSION = 2`, `W84_REFINER_DOWN_INIT_SCALE = 0.02`, and `W84_FLOW_STEP_INIT_GAIN = 0.15` (`2D` hidden width for `SphericalRiemannianScoreRefiner` `StiefelMuon` operators, non-zero down-projection init scale for immediate Step-0 gradient flow, and initial tangent Euler step gain $\gamma_{\text{flow}, s}$).
- `W84_FAST_DEFAULT_LAYERS = 2`, `W84_COLAB_FAST_SPEEDRUN_TOKENS = 300_000_000`, `W84_DEFAULT_COOLDOWN_FRACTION = 0.32`, `W84_ABLATION_TOKENS = 4_194_304`, `W84_ABLATION_BATCH_TOKENS = 16_384`, `W84_ABLATION_EVAL_SHARD0_TOKENS = 65_536`, `W84_ABLATION_WARMUP_STEPS = 20`, and `W84_PARETO_TIE_MARGIN_NATS = 0.0015` (rapid `1L / 2L` quantum-diffusion experimentation default on Colab `RTX PRO 6000 Blackwell` + `32%` WSD & Lindblad quench fraction + iso-token `256`-step 6-arm `D0..D5` screen on `65,536` Shard-0 tokens + automatic `300M`-token `FineWeb` speedrun on the Pareto winner).

---

## 4. Planned Clean Modules & Testing (`docs/SCRIPT_BEST_PRACTICES.md` Rules 1–9)

1. [`src/qdlblocks/benchmarks/wave84_lindblad_denoiser_and_riemannian_flow.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave84_lindblad_denoiser_and_riemannian_flow.py):
   - Strategy enums `LexicalHashPriorKind` (`NONE`, `MULTI_HASH_BIGRAM`), `LindbladCorruptionKind` (`NONE`, `ORTHOGONAL_QUENCH_ANNEALED`), and `RiemannianRefinementKind` (`NONE`, `AUX_SCORE_ONLY_S0`, `SHARED_EULER_S1`, `PREDICTOR_CORRECTOR_S2`), frozen `@dataclass(frozen=True) Wave84DiffusionSpec`, `MultiHashBigramKetBank`, `apply_orthogonal_lindblad_ket_channel`, `SphericalRiemannianScoreRefiner`, `Wave84QuantumDenoiserBatonLM` (composing `Wave83BValueEmbedGatedUNetBatonLM` cleanly without modifying `Wave 83B`), `build_wave84_mup_optimizers`, and `build_wave84_denoiser_adapter`.
2. [`src/qdlblocks/benchmarks/wave84_ablation_and_speedrun_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave84_ablation_and_speedrun_runner.py):
   - `Wave84AblationArmKind` (`D0_W83B_BASELINE`, `D1_DESIGN_A_HASH_LINDBLAD`, `D2_AUX_DENOISER_S0`, `D3_DESIGN_B_EULER_S1`, `D4_DESIGN_B_PC_S2`, `D5_UNIFIED_A_PLUS_B`), `run_wave84_diffusion_ablation_screen`, `inspect_conditional_ket_denoising_curve` (auditing tangent cosine reconstruction across $\tau \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ and per-step Euler–Riemannian geodesic angle rotation), and `run_wave84_quantum_denoiser_speedrun`.
3. Polymorphic Checkpoint Support in [`src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py):
   - Extends `load_quantum_baton_checkpoint_polymorphic` for `w84_diffusion_spec` so all trajectory soup and `Wave 83A` probes work seamlessly on `Wave 84` checkpoints.
4. [`tests/test_wave84_lindblad_denoiser_and_riemannian_flow.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave84_lindblad_denoiser_and_riemannian_flow.py):
   - Unit tests verifying: (a) exact unit-RMS & orthogonality $\langle \psi, \eta_{\perp}\rangle = 0$ of `apply_orthogonal_lindblad_ket_channel` + zero `<BOS>` corruption + exact $\tau = 0$ quench/eval identity, (b) zero cross-`<BOS>` bigram leakage in `MultiHashBigramKetBank`, (c) exact tangent-space orthogonality $\langle z, \mathcal{V}_{\theta}(z, c, \tau)\rangle = 0$ and zero validation target leakage (`max_diff == 0.0` when future targets change), (d) strict `StiefelMuon` vs `Adam` parameter partition, and (e) finite-gradient steps across `D0..D5`.

---

## 5. Mandatory Operational Tooling & Script Gate (`AGENTS.md` Section 3)

### 5.1 Existing Scripts Used
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 105 --skip-pytest --json-out .cache/verify_plan105.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict ...`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/out_of_doc_recall_mlp_spectrum_and_fact_probe.py --checkpoints ...`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload`

### 5.2 `Build-Before-Launch` Scripts
1. [`scripts/quantum_lindblad_and_riemannian_refiner_ablation_bench.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/quantum_lindblad_and_riemannian_refiner_ablation_bench.py):
   - Executes the 6-arm `8L, d=512, T=1024` `FineWeb` micro-ablation screen (`D0_W83B_BASELINE` .. `D5_UNIFIED_A_PLUS_B`), profiling `tok/s`, `peak_vram_mb`, conditional ket-denoising tangent cosine across $\tau \in [0.1, 0.9]$, Euler–Riemannian geodesic step angles, and Stratified `Overall / Copy / Recall / Body / Tail` Shard-0 Val CE -> `.cache/wave84_diffusion_ablation_screen.json`.
2. [`scripts/run_wave84_quantum_denoiser_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave84_quantum_denoiser_speedrun.py):
   - Launches the Pareto-winning `Wave 84` Quantum Lindblad Denoiser + Euler–Riemannian Refiner `300M–900M` closed-loop `FineWeb` speedrun with `100M / 300M / 600M / 900M` Official `10,485,760`-token Shard-0 milestones + built-in pre-quench trajectory soup -> `.cache/wave84_quantum_denoiser_speedrun_summary.json`.

### 5.3 Candidate `Nice-to-Have` Scripts (Logged in [`scripts/TOOLING_BACKLOG.md`](file:///home/festivity/agy/QuantumDLBlocks/scripts/TOOLING_BACKLOG.md))
1. `scripts/spherical_score_field_and_geodesic_trajectory_inspector.py`: Visualizes token-by-token geodesic arc-length $\|z_t^{(s+1)} - z_t^{(s)}\|_2$, top-5 vocabulary rank flips across Euler–Riemannian steps $s = 0 \to 1 \to 2$, and conditional denoising $R^2(\tau)$ across Zipf `D0..D9` on saved `Wave 84` checkpoints.
2. `scripts/sharded_8xh100_hash_ket_memory_bandwidth_simulator.py`: Simulates rank-sharded `512M`–`2B` parameter `MultiHashBigramKetBank` all-to-all gather + async `Adam` overlap on `8xH100 SXM5 80GB` NVLink 4.0 (`900 GB/s`) to size zero-wallclock-overhead hash tables for an official `< 3.28` leaderboard PR.

---

## 6. Empirical Results, Constants Audit, & Post-Mortem

### 6.1 Rule 7 Constants Synchronization Audit
All top-of-file named constants in [`wave84_lindblad_denoiser_and_riemannian_flow.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave84_lindblad_denoiser_and_riemannian_flow.py) and [`wave84_ablation_and_speedrun_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave84_ablation_and_speedrun_runner.py) match Section 3 (`W84_HASH_NUM_TABLES = 2`, `W84_HASH_BUCKETS = 65_536`, `W84_HASH_LOWRANK_DIM = 256`, `W84_HASH_PRIME_A = (2654435761, 2246822519)`, `W84_HASH_PRIME_B = (1597334677, 3266489917)`, `W84_HASH_INIT_STD = 0.50`, `W84_HASH_HEAD_INIT_SCALE = 0.35`, `W84_HASH_BASE_LR = 0.06`, `W84_LINDBLAD_TAU_MAX = 0.20`, `W84_DENOISE_LOSS_WEIGHT = 0.15`, `W84_DENOISE_TIME_FREQS = 16`, `W84_REFINER_EXPANSION = 2`, `W84_REFINER_DOWN_INIT_SCALE = 0.02`, `W84_FLOW_STEP_INIT_GAIN = 0.15`, `W84_FAST_DEFAULT_LAYERS = 2`, `W84_COLAB_FAST_SPEEDRUN_TOKENS = 300_000_000`, `W84_DEFAULT_COOLDOWN_FRACTION = 0.32`, `W84_ABLATION_TOKENS = 4_194_304`, `W84_ABLATION_BATCH_TOKENS = 16_384`, `W84_ABLATION_EVAL_SHARD0_TOKENS = 65_536`, `W84_ABLATION_WARMUP_STEPS = 20`, `W84_PARETO_TIE_MARGIN_NATS = 0.0015`, plus `DEFAULT_W84_CKPT_DIR = REPO_ROOT / ".cache" / "checkpoints" / "wave84"`).

### 6.2 `2L` & `4L` 6-Arm Causal Quantum-Diffusion Ablation Screens (`4.19M` `FineWeb` Tokens, `65,536` Shard-0 Eval)
Executed on `gpu_g4_w6_2` (`NVIDIA RTX PRO 6000 Blackwell Server Edition, 96GB`; artifacts in [`.cache/wave84_2l_diffusion_ablation_screen.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave84_2l_diffusion_ablation_screen.json) and [`.cache/wave84_4l_diffusion_ablation_screen.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave84_4l_diffusion_ablation_screen.json)):

| Arm | `2L` (`ve=1`) `Hot CE` ($\Delta$) | `2L` `Recall` / `Tail CE` | `4L` (`ve=2`, U-Net) `Hot CE` ($\Delta$) | `4L` `SlowEMA CE` ($\Delta$) | `4L` `Recall` / `Tail CE` | `4L` `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D0_W83B_BASELINE` | `5.35054` (`0.0000`) | `6.9525` / `11.8021` | `5.28238` (`0.0000`) | `5.50302` (`0.0000`) | `6.8652` / `11.7551` | `85,618` |
| `D1_DESIGN_A_HASH_LINDBLAD` | `5.32584` (`-0.0247`) | `6.9120` / `11.4927` | `5.24674` (`-0.0356`) | **`5.43278` (`-0.0702`)** | `6.8152` / **`11.0525`** | `83,835` |
| **`D2_AUX_DENOISER_S0`** | `5.31102` (`-0.0395`) | `6.8832` / **`11.1868`** | **`5.24328` (`-0.0391`)** | `5.48634` (`-0.0167`) | **`6.8074`** / `11.2190` | `79,581` |
| `D3_DESIGN_B_EULER_S1` | **`5.30769` (`-0.0429`)** | `6.8797` / `11.2822` | `5.24491` (`-0.0375`) | `5.49031` (`-0.0127`) | `6.8087` / `11.3372` | `76,519` |
| `D4_DESIGN_B_PC_S2` | `5.30913` (`-0.0414`) | **`6.8760`** / `11.3456` | `5.26502` (`-0.0174`) | `5.49593` (`-0.0071`) | `6.8359` / `11.3849` | `69,906` |
| `D5_UNIFIED_A_PLUS_B` | `5.31512` (`-0.0354`) | `6.8977` / `11.4319` | `5.25691` (`-0.0255`) | `5.43893` (`-0.0641`) | `6.8286` / `11.1823` | `78,234` |

### 6.3 Progressive `300M` (`2L`, `4L`) & `900M` (`8L`) Speedrun Leaderboard vs `Wave 83B` (`8L` Non-Denoiser)
All runs certified on the **Official `10,485,760`-token `FineWeb` Shard-0 (`T=1024`)** benchmark (`gpu_g4_w6_2`; summaries in [`.cache/w84_2l_d512_quantum_denoiser_screen_and_300m_wsd_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w84_2l_d512_quantum_denoiser_screen_and_300m_wsd_summary.json), [`.cache/w84b_4l_d512_quantum_denoiser_screen_and_300m_wsd_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w84b_4l_d512_quantum_denoiser_screen_and_300m_wsd_summary.json), and [`.cache/w84c_8l_d512_quantum_denoiser_900m_wsd_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w84c_8l_d512_quantum_denoiser_900m_wsd_summary.json)):

| Run / Model (`T=1024`) | Horizon | Eval Params | `100M` Shard-0 | `300M` Shard-0 | `600M` Shard-0 | Final Single Shard-0 | **Final Soup Shard-0 (`Top-1`)** | `16K` X-Ray Soup | Steady `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W84A` (`2L, ve=1`, `D3` `euler_s1`) | `300M` | `199.65M` | `4.16406` | `3.90796` | `—` | `3.90796` | **`3.90257`** (`32.44%`) | `3.83749` | `114,457` |
| `W84B` (`4L, ve=2`, `D2` `aux_s0`) | `300M` | `272.06M` | `4.06114` | `3.79734` | `—` | `3.79734` | **`3.79219`** (`33.68%`) | `3.71694` | `100,827` |
| `W83B` (`8L, ve=3`, Non-Denoiser) | `900M` | `382.30M` | **`3.93854`** | `3.64175` | `3.54578` | `3.42527` | `3.41774` (`37.27%`) | `3.34956` | `18,811` (5060Ti) |
| **`W84C` (`8L, ve=3`, `D2` `aux_s0`)** | `900M` | **`382.30M`** | `3.97635` | **`3.62808`** | **`3.52473`** | **`3.41477`** | **`3.41201` (`37.33%`)** | **`3.32707`** | **`77,225`** (Blackwell) |

### 6.4 Hypothesis Evaluation & Mechanistic Post-Mortem
1. **`H1` (`Design A`: `MultiHashBigramKetBank` + Orthogonal Lindblad Channel) — CONFIRMED IN ISOLATION (`-0.0247` at `2L`, `-0.0356` Hot / `-0.0702` SlowEMA at `4L`)**:
   - Exceeded the `<= -0.010` nat target by **`3.5x`** on `Hot CE` (`-0.0356` nats) and **`7.0x`** on `SlowEMA CE` (`-0.0702` nats), slashing rare Zipf `Tail D6–D9` CE by **`-0.7026` nats** (`11.7551 -> 11.0525`) with only `2.1%` throughput overhead (`83,835` vs `85,618 tok/s`).
2. **`H2` (Zero-Inference-Cost `Aux Ket-Flow` `D2_AUX_DENOISER_S0`) — STRONGLY CONFIRMED & `900M` SPEEDRUN WINNER**:
   - Won the `4L` screen outright (`-0.0391` nats) and beat `Wave 83B` (`8L` `900M` non-denoiser) at **`300M` (`-0.0137`), `600M` (`-0.0211`), `900M` single-endpoint (`-0.0105`, `3.41477` already beating `W83B`'s `3.41774` soup!), and `900M` Riemannian Spectral Soup (`3.41201` vs `3.41774`, `-0.00573` nats)** with **`100.0%` identical active inference parameters (`382.30M`) and validation FLOPs**.
   - On `16K` Stratified X-Ray (`3.32707` vs `3.34956`, **`-0.02249` nats**), `Aux Ket-Flow` improved **`out_of_doc_recall` (`4.52174` vs `4.54532`, `-0.0236` nats, `+0.60%` Top-1)**, **`in_doc_copy` (`1.90601` vs `1.92686`, `-0.0209` nats)**, and **`Tail D6–D9` (`6.05703` vs `6.18369`, `-0.1267` nats, `+1.72%` Top-1)**, while deepening the power-law asymptote $L_{\infty}$ from `3.2729` (`W83B`) to **`3.1336` (`-0.1393` nats)** and enabling `DynamicThermalGapBatchController` to step cleanly to `B = 256K` (`~79.8k tok/s` vs `W83B` stalling at `B = 128K`).
   - Conditional spherical tangent score cosines reached `0.545 / 0.749 / 0.761 / 0.718 / 0.629` across $\tau \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$.
3. **`H3` (`Design B` Post-Trunk Euler Transport $S \in \{1, 2\}$ & `D5` Unified Stacking) — REFUTED FOR $S \ge 1$ READOUT TRANSPORT, REVEALING TWO KEY `WAVE 85` MECHANISMS**:
   - **Self-Annealing of Post-Trunk Euler Step Gain ($\gamma_{\text{flow}} \to 0$)**: In `w84_2l` (`300M` tok, `D3` `shared_euler_s1`), the optimizer **spontaneously annealed `flow_step_gains` from `0.15` to `-0.00232` (`0.0663°` geodesic step)** (`[0.00224]` in `4L` `D3`). Because $|z_t^{(0)}\rangle = c_t$ on clean inference inputs makes the odd discrepancy channel $p_{\text{odd}} = \frac{1}{2}(c_t - z_t^{(0)}) \equiv 0$, a shared score network trained on noisy chordal interpolants $(1-\tau)\xi + \tau u_\star$ delivers `>99%` of its value by shaping the trunk representation $c_t$ via $\mathcal{L}_{\text{denoise}}$ ($S=0$) rather than rotating $c_t$ post-trunk.
   - **Sub-Additive `D5` (`Design A + Aux Ket-Flow`) Interference & `Wave 85` Fixes**: While `D1` (`-0.0702` SlowEMA) and `D2` (`-0.0391` Hot) both strongly beat `D0`, combining them naively in `D5` (`-0.0255` Hot, though `-0.0641` SlowEMA) experienced early gradient competition because `W84_HASH_BASE_LR = 0.06` rapidly updated surface bigram kets while `W84_LINDBLAD_TAU_MAX = 0.20` simultaneously injected input ket noise into $c_t$ during $\mathcal{L}_{\text{denoise}}$ target matching. **Next-Wave (`Wave 85`) Priorities**: (1) combine **`Aux Ket-Flow` (`aux_score_only_s0`) with the `12L, d=512` `Wave 83C` (`3.2818` CE) backbone** (and test `1.8B`-token multi-epoch WSD horizons where `W84C`'s `L_\infty = 3.1336` asymptote predicts substantial additional gains), and (2) pair `MultiHashBigramKetBank` (`hash_lr = 0.025`, delayed Lindblad warmup or clean-branch $\mathcal{L}_{\text{denoise}}$) with `12L + Aux Ket-Flow`.

