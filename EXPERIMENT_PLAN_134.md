# EXPERIMENT_PLAN_134 — Wave 115 `8L×1024 mlp=3.0` TPU Flagship (`1.90B`) & Option 2 (`8 × d=16`) Density-Matrix Highway Prototype

## 1. Motivation & Dual-Track Scope

This plan coordinates two parallel engineering and research tracks:

1. **Track A — Wave 115 `8L×1024 mlp=3.0` TPU Flagship (`1.90B` Tokens Targeting `<= 3.270` Official `10.49M` Val CE)**:
   - Wave 114 (`EXPERIMENT_PLAN_133.md`) certified three independent wins at `250.09M` tokens on `TPU v5e-1`:
     - `gate_mode="damped"` (`-0.0079` nats, `lambda_max` `-32%`, `33×` lower `read_in_ve` curvature).
     - `entangler_mode="none"` (`+12.8%` TPU throughput with dead `1×32×32` entangler pruned, `-0.0014` nats).
     - `8L×1024 (mlp=3.0)` (`-0.0081` nats over `6L×1024`, `-19%` Hessian trace).
   - Combining all three wins (`gate=damped, ent=none, wy_mode=damped, skip_mode=su2_cayley, mb=2, muon_lr=0.01, mtp_decay_mode=linear_cooldown`) with `P4` continuous carry projects `<= 3.270` Official `10.49M` Val CE at nominal `1.76B` tokens (`1.69B–1.95B` sensitivity range). Setting `--target-tokens 1900000000` (`w115_flagship_8l1024_mlp3_1p9b`) completes inside a single `V5E1` (or `V6E1`) VM with zero 24h VM handoff.

2. **Track B — Option 2 (`8 × d=16`) Density-Matrix Highway Prototype (`RTX 5060 Ti 16 GB`)**:
   - Pure-ket residual streams restrict each register to rank-1 pure states, discarding mixed-state superposition capacity unless width or bond dimension grows. Option 2 represents every token's residual stream as **`8` independent full-rank `16×16` complex Hermitian density matrices** (`8 × 256 = 2,048` packed real floats per token with isometric $\sqrt{2}$ off-diagonal scaling) kept in contiguous `torch.bfloat16` (`0` `complex64`/`complex128` allocations).
   - Uses a `3:1` stack per `4` layers (`3` decoupled-gate `KrausDeltaNetLayer` recurrent layers with `chunk_size=64` associative parallel scan + `1` `TracelessBornAttentionLayer` with decoupled `d_qk=64` `ComplexRoPE` probes), followed by packet-wise $U(16)$ conjugation and either `lindblad` ($K=4$ gated rank-1 Kraus jumps) or `power` (gated Bures-Wasserstein sharpening).
   - Evaluates **both** `"hybrid"` (`sigmoid`, `exp(-softplus)`, `ReLU^2`, `softmax`) and `"pure_quantum"` (`100%` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`/`softplus`/`clamp_min`-free via `rational_sigmoid_01`, `alg_ramp`, division-free Hillis-Steele scan, and positive-base polynomial Born readout) side-by-side across `chunked_flat_born` and `coarse_born_dag` readouts.

---

## 2. Hypotheses & Experimental Matrices

### 2.1 Track A — Wave 115 TPU Flagship (`configs/wave115_flagship_8l1024_mlp3.json`)
- **H0 (Wave 115 Single-VM `<= 3.270` Horizon)**: `8L×1024 (mlp=3.0, gate=damped, ent=none, wy=damped, skip=su2_cayley, mb=2, muon_lr=0.01, linear_cooldown)` trained for `1.90B` tokens (`~16–17h` on `1× V5E1`, faster on `V6E1`) clears `<= 3.270` Official `10,485,760`-token `FineWeb` Shard-0 Val CE under `P4` carry without requiring a 24h VM handoff, with `INT8_DELTA == 0.00e+00` and strict Step-0 zero-data-peek legality.

### 2.2 Track B — Option 2 Staged Hypotheses (Stages 1–3 on `RTX 5060 Ti 16 GB`)
- **H1 (Stage 1 — Exact Isometric Packing & Density Closure)**: Isometric $\sqrt{2}$ Hermitian packing preserves $\langle P(A), P(B) \rangle = \operatorname{Tr}(AB)$, keeps `fp32` pre-pack / canonicalized density matrices Hermitian (`<= 1e-6`), PSD (`min_eig >= -1e-5`), and unit-trace (`|Tr(rho) - 1.0| <= 1e-5`) across all `L=4` layers (`bf16` round-trip bounded), gives `|sum_v P(v|rho) - 1.0| <= 1e-4` for `coarse_born_dag`, compiles cleanly with zero `NaN`/`Inf` gradients, and passes `StrictQuantumDispatchMode` (`0` forbidden ops) & Rule-9 backward efficiency (`bwd_pow/fwd_pow <= 1.05`, `bwd_bmm/fwd_bmm <= 3.05`).
- **H2 (Stage 2 — Decoupled `d_qk = 64` Interference Suppression & Purity Retention)**: At `T = 2048` Noisy-MQAR (`16` key-value needle pairs among `2,016` non-pair tokens), decoupled `d_qk = 64` probes suppress empirical max distractor overlap $\max_{j \neq j_{\text{needle}}} |\langle q_t \mid k_j \rangle|^2$ by `~3–4×` vs. direct `d_qk = 16` packet scoring (`~0.12` vs `~0.47` at init) and improve needle weight $w_{t, j_{\text{needle}}}$ after adaptation; meanwhile 3 consecutive Kraus-DeltaNet layers maintain mean purity $\operatorname{Tr}(\rho^2) > 1/16 = 0.0625$ (target `>= 0.12`) without collapsing to $I_{16}/16$.
- **H3 (Stage 3 — `FineWeb` `L = 4, T = 2048` 6-Arm Smoke Benchmark)**: Across `(a) chunked_flat_born + power`, `(b) chunked_flat_born + lindblad`, and `(c) coarse_born_dag + lindblad` × `{hybrid, pure_quantum}` (`1,000` steps, `mb=2, ga=2`, `8.192M` tokens, zero-data-peek Step 0, `Rep64K` + Official `10.49M` Shard-0):
  1. All 6 configs fit comfortably inside `16 GB` VRAM (`~2.5–3.8 GB` peak).
  2. `pure_quantum` achieves competitive `FineWeb` Val CE against `hybrid` with zero `exp`/`softmax`/`relu`/`sigmoid`.
  3. `lindblad` maintains healthier effective rank (`1 / Tr(rho^2)`, `exp(S)`) than `power` sharpening, and `coarse_born_dag` maintains balanced buckets (`1 <= size <= 394`) via `N = 250` aux-loss-free `b_bal` refreshes.

---

## 3. Named Constants Registry (Rule 7 Synchronization)

### 3.1 `src/qdlblocks/layers/option2_hybrid_nonlinearities.py`
| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `OPTION2_HYBRID_CENTER_OFFSET` | `1.0 / 16.0` | Uniform-state baseline `Tr((I/16)|psi><psi|)` subtracted before readout scaling. |
| `OPTION2_HYBRID_NEG_INF` | `-1.0e9` | Safe padding mask value for `softmax`/`log_softmax` inside padded buckets. |
| `OPTION2_HYBRID_PROB_EPS` | `1.0e-12` | Numerical floor for hybrid probability logs. |
| `OPTION2_HYBRID_IGNORE_INDEX` | `-100` | Standard masked-target index excluded from NLL and gradient sums. |
| `OPTION2_HYBRID_BETA_INIT` | `20.0` | Initial logit temperature multiplier `beta_read` for hybrid Born readout. |
| `OPTION2_HYBRID_W_MIX_RAW_INIT` | `0.50` | `sigmoid(0.50) = 0.6225` Layer-0 private-vs-frame mixture weight (`Tr(rho^2) >= 0.40`). |
| `OPTION2_HYBRID_LAMBDA_RAW_INIT` | `-1.50` | `exp(-softplus(-1.50)) ~ 0.818` initial Kraus-DeltaNet retention decay `lambda_t`. |
| `OPTION2_HYBRID_BETA_GATE_RAW_INIT` | `-0.50` | Initial selective key-erase gate bias (`sigmoid(-0.50) = 0.378`). |
| `OPTION2_HYBRID_GAMMA_GATE_RAW_INIT` | `-0.50` | Initial decoupled write gate bias (`sigmoid(-0.50) = 0.378`). |
| `OPTION2_HYBRID_ETA_RAW_INIT` | `-1.10` | `sigmoid(-1.10) = 0.250` initial highway residual blend gate preventing purity collapse. |
| `OPTION2_HYBRID_CHANNEL_GATE_RAW_INIT` | `-1.10` | `sigmoid(-1.10) = 0.250` initial Lindblad/Power channel gate bias. |
| `OPTION2_HYBRID_TAU_RAW_INIT` | `-2.50` | `0.80 * sigmoid(-2.50) = 0.0607` initial Traceless attention threshold `tau_h`. |

### 3.2 `src/qdlblocks/layers/option2_density_highway.py`
| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `OPTION2_NUM_PACKETS` | `8` | Number of independent $16 \times 16$ complex Hermitian density packets per token. |
| `OPTION2_PACKET_DIM` | `16` | Complex Hilbert dimension $d_{\text{pkt}} = 16$ per packet. |
| `OPTION2_PACKED_DIM` | `256` | Isometric real coordinates $d_{\text{pkt}}^2 = 256$ per packet. |
| `OPTION2_HIGHWAY_DIM` | `2048` | Total packed highway width `8 * 256 = 2,048` `bfloat16` floats/token. |
| `OPTION2_SQRT2` / `OPTION2_INV_SQRT2` | `sqrt(2)` / `1/sqrt(2)` | Isometric off-diagonal scaling preserving $\langle P(A), P(B) \rangle = \operatorname{Tr}(AB)$. |
| `OPTION2_INV_D_PKT` | `1.0 / 16.0` | Maximally mixed state $I_{16}/16$ diagonal entry and purity lower bound. |
| `OPTION2_INV_NUM_PACKETS` | `1.0 / 8.0` | Packet-averaging factor across `8` density packets in readout scoring. |
| `OPTION2_EPS_NORM` | `1.0e-7` | Stabilizer inside `rsqrt` and trace/probability denominators (`0` `clamp_min`). |
| `OPTION2_EPS_TRACE` | `1.0e-6` | Isotropic floor $(\varepsilon_{\text{trace}}/16) I_{16}$ in Kraus write matrix $W_{t,h}$. |
| `OPTION2_EPS_RAMP` | `1.0e-3` | Smoothing radius in `alg_ramp(u) = 0.5*(u + sqrt(u^2 + eps^2))`. |
| `OPTION2_EPS_BORN` | `1.0e-6` | Positive intensity floor in polynomial $p=2$ Born readout (`pure_quantum`). |
| `OPTION2_POVM_C` | `0.5` | Symmetric rational POVM bound parameter giving $w_{\text{povm},v} \in (1/9, 9)$, `1.0` at `0`. |
| `OPTION2_FRAME_K` | `32` | Shared overcomplete non-orthogonal frame size $K=32$ in $\mathbb{C}^{16}$ per packet. |
| `OPTION2_PURE_W_MIX_RAW_INIT` | `0.26` | `rational_sigmoid_01(0.26) = 0.6258` matching hybrid Step-0 mixture purity `>= 0.40`. |
| `OPTION2_PURE_LAMBDA_RAW_INIT` | `-0.80` | `1 - rational_sigmoid_01(-0.80) = 0.812` matching hybrid initial retention decay. |
| `OPTION2_PURE_BETA_GATE_RAW_INIT` | `-0.26` | `rational_sigmoid_01(-0.26) = 0.374` matching hybrid key-erase gate init. |
| `OPTION2_PURE_GAMMA_GATE_RAW_INIT` | `-0.26` | `rational_sigmoid_01(-0.26) = 0.374` matching hybrid write gate init. |
| `OPTION2_PURE_ETA_RAW_INIT` | `-0.58` | `rational_sigmoid_01(-0.58) = 0.249` matching hybrid highway blend gate init. |
| `OPTION2_PURE_CHANNEL_GATE_RAW_INIT` | `-0.58` | `rational_sigmoid_01(-0.58) = 0.249` matching hybrid channel gate init. |
| `OPTION2_PURE_TAU_RAW_INIT` | `-1.80` | `0.80 * rational_sigmoid_01(-1.80) = 0.0527` matching hybrid `tau_h` init. |
| `OPTION2_PURE_ALPHA_RAW_INIT` | `1.0` | `alpha_read = 2 * (1 + alg_ramp(1.0)) ~ 4.0` initial polynomial readout scale. |
| `OPTION2_CHUNK_SIZE` | `64` | Associative Hillis-Steele parallel scan chunk size (`6` intra-chunk steps). |
| `OPTION2_DEFAULT_DQK` | `64` | Decoupled `ComplexRoPE` attention probe dimension suppressing $O(T)$ Born noise. |
| `OPTION2_TAU_MAX` | `0.80` | Upper clamp on per-head Traceless attention threshold `tau_h in (0, 0.80]`. |
| `OPTION2_EPS_SELF` | `1.0e-4` | Causal self-token diagonal fallback preventing zero attention weight sums. |
| `OPTION2_KRAUS_JUMPS` | `4` | Rank-1 Lindblad jump count $K=4$ per packet (`B_h` row-orthonormal in $\mathbb{C}^{4\times 16}$). |
| `OPTION2_KRAUS_GAMMA_MAX` | `0.95` | Upper bound on Lindblad jump gate $\gamma_k$ preserving positive $1 - \gamma_k \ge 0.05$. |
| `OPTION2_ROPE_BASE` | `10000.0` | `ComplexRoPE` geometric frequency base evaluated in `fp32`. |
| `OPTION2_IGNORE_INDEX` | `-100` | Masked target token ID. |
| `OPTION2_VOCAB_CHUNK_SIZE` | `4096` | Checkpointed vocabulary synthesis chunk size avoiding global `(V, 8, 16, 16)` `fp32`. |

### 3.3 `src/qdlblocks/layers/option2_density_readout.py` & `src/qdlblocks/models/option2_density_highway_gpt.py`
| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `OPTION2_READOUT_SLICE_TOKENS` | `512` | Token-slice size inside Rule-9 single-pass `_Option2ChunkedBornCEFn`. |
| `OPTION2_DAG_SLICE_TOKENS` | `256` | Token-slice size inside checkpointed `Option2CoarseBornDAGReadout`. |
| `OPTION2_DAG_NUM_CODES` | `256` | Coarse-DAG routing buckets $K = 16 \times 16 = 256$. |
| `OPTION2_DAG_SIDE_CODES` | `16` | Two-step Stiefel routing branching factor (`16` codes per step). |
| `OPTION2_DAG_TOP_M` | `4` | Candidate buckets evaluated per token during inference/evaluation top-1 search. |
| `OPTION2_DAG_REFRESH_EVERY` | `250` | Step cadence for zero-data-peek `b_bal` & `vocab_to_code` assignment refresh. |
| `OPTION2_DAG_BAL_STEP` | `0.01` | Aux-loss-free load-balance bias update step $\delta_{\text{bal}}$. |
| `OPTION2_DAG_BAL_CLAMP` | `0.10` | Symmetric clamp `[-0.10, +0.10]` on routing balance bias `b_bal`. |
| `OPTION2_DAG_MAX_CAP_MULT` | `2` | Upper bucket capacity cap `2 * ceil(50257 / 256) = 394` tokens/bucket. |
| `OPTION2_DEFAULT_VOCAB_SIZE` / `VALID` / `BOS` | `50304` / `50257` / `50256` | Tensor-Core padded GPT-2 BPE FineWeb vocabulary constants. |
| `OPTION2_DEFAULT_NUM_LAYERS` / `MAX_SEQ_LEN` | `4` / `2048` | Stage 3 `3:1` highway depth (`3` Kraus + `1` Attn) and sequence horizon. |
| `OPTION2_STACK_PERIOD` / `ATTN_OFFSET_IN_PERIOD` | `4` / `3` | Places `TracelessBornAttentionLayer` at index `3 mod 4 == 3` (`3:1` cadence). |
| `OPTION2_DEFAULT_MUON_LR` / `WD` / `STIEFEL_PENALTY` | `0.015` / `0.01` / `0.02` | Joint-Complex `StiefelMuon` (`polar_express`, `retract_every=1`) hyperparameters. |
| `OPTION2_DEFAULT_ADAM_BODY_LR` / `READOUT_LR` / `BETAS` | `0.003` / `0.008` / `(0.80, 0.95)` | Zero-WD `AdamW` hyperparameters for embeddings, frames, gates, and readout scalars. |
| `OPTION2_DIAG_EIG_EPS` | `1.0e-12` | Stability floor for `eigvalsh` von Neumann effective rank $\exp(S(\rho))$. |

### 3.4 Stage 2 & Stage 3 Scripts (`scripts/probe_option2_stage2_mqar.py` & `scripts/run_option2_stage3_fineweb.py`)
| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `STAGE2_SEQ_LEN` / `NUM_NEEDLE_PAIRS` / `NUM_DISTRACTORS` | `2048` / `16` / `2016` | Noisy-MQAR horizon (`16` key-value pairs = `32` tokens + `2,016` remaining tokens). |
| `STAGE2_ADAPT_STEPS` / `PROBE_BATCH` / `ADAPT_BATCH` | `40` / `4` / `2` | Rapid RTX 5060 Ti synthetic MQAR adaptation & score-noise evaluation budget. |
| `STAGE2_DQK_DECOUPLED` / `STAGE2_DQK_DIRECT` | `64` / `16` | Controlled `d_qk` geometric interference comparison arms. |
| `STAGE2_MAX_MIXED_PURITY_FLOOR` / `PURITY_TARGET_FLOOR` | `0.0625` / `0.12` | Maximally mixed `1/16` floor and Stage 2 target purity ceiling across 3 Kraus layers. |
| `STAGE3_DEFAULT_STEPS` / `MICRO_BATCH` / `GRAD_ACCUM` | `1000` / `2` / `2` | `8,192` tok/step (`8.192M` tokens/run) within `16 GB` RTX 5060 Ti VRAM. |
| `STAGE3_DEFAULT_EVAL_EVERY` / `LOG_EVERY` | `250` / `50` | `Rep64K` screening cadence (`0, 250, 500, 750, 1000`) aligned with DAG refresh. |
| `STAGE3_WSD_WARMUP_STEPS` / `COOLDOWN_FRAC` / `MIN_LR_RATIO` | `40` / `0.25` / `0.05` | WSD warmup + 25% linear cooldown schedule for Stage 3 FineWeb runs. |

---

## 4. Implementation & Staged Verification Plan

1. **Wave 115 TPU Launch (`M1`)**:
   - `scripts/run_wave114_speed_ablations.py` (optional `--wave-id` / `--plan-id`), `src/qdlblocks/benchmarks/colab_poller.py` (dynamic session discovery in `query_colab_account_status`), and `configs/wave115_flagship_8l1024_mlp3.json` (`1.90B` tokens on `tpu_w115_slot1`, `V6E1` with fallback to `V5E1`).
2. **Option 2 Core Modules (`M2`)**:
   - `src/qdlblocks/layers/option2_hybrid_nonlinearities.py` (isolated `"hybrid"` strategy).
   - `src/qdlblocks/layers/option2_density_highway.py` (`PureQuantumNonlinearityStrategy`, isometric $\sqrt{2}$ buffers, `Option2Layer0DensityEmbedding`, `KrausDeltaNetLayer`, `TracelessBornAttentionLayer`, `PacketUnitaryAndChannel`, `Option2DensityBlock`).
   - `src/qdlblocks/layers/option2_density_readout.py` (`Option2ChunkedFlatBornReadout` + Rule-9 `_Option2ChunkedBornCEFn`, `Option2CoarseBornDAGReadout`).
   - `src/qdlblocks/models/option2_density_highway_gpt.py` (`Option2DensityHighwayGPT`, `partition_option2_parameters`, `build_option2_optimizers`).
3. **Staged Verification (`M3` — Sequential GPU Execution)**:
   - **Stage 1**: `.venv/bin/python -m pytest -v tests/test_option2_density_highway_unit.py`
   - **Stage 2**: `.venv/bin/python scripts/probe_option2_stage2_mqar.py --json-out .cache/option2_stage2_mqar.json`
   - **Stage 3**: `.venv/bin/python scripts/run_option2_stage3_fineweb.py --steps 1000 --micro-batch-size 2 --grad-accum 2 --seq-len 2048`
   - **Compliance**: `.venv/bin/python scripts/ast_signature_and_length_linter.py --strict ...` + `scripts/custom_autograd_efficiency_linter.py` + `scripts/verify_agent_compliance.py`.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**:
  - `scripts/provision_tpu_with_fallback.py` (`V6E1 -> V5E1` provisioning for `tpu_w115_slot1`).
  - `scripts/colab_fleet.py` & `scripts/monitor_colab_runs.py` (detached launch, PID/TPU health, and `.cache/live_logs/` telemetry sync for Wave 115).
  - `scripts/run_wave114_speed_ablations.py` (Wave 115 training runner with `--wave-id W115 --plan-id EXPERIMENT_PLAN_134`).
  - `scripts/ast_signature_and_length_linter.py`, `scripts/custom_autograd_efficiency_linter.py`, and `scripts/verify_agent_compliance.py` (Rules 1–9 & Gate G1–G6 verification).
- **`Build-Before-Launch` Scripts**:
  - `scripts/probe_option2_stage2_mqar.py` (Stage 2 `T=2048` Noisy-MQAR `d_qk=64` vs `d_qk=16` interference + 3-layer Kraus purity stability probe).
  - `scripts/run_option2_stage3_fineweb.py` (Stage 3 `L=4, T=2048` 6-arm zero-data-peek FineWeb smoke benchmark with `Rep64K`, Official `10.49M` Shard-0, and Markdown/JSON table export).
- **`Nice-to-Have` Scripts (Surfaced to User at Launch)**:
  1. `scripts/option2_density_spectrum_inspector.py`: Audits per-packet $16 \times 16$ eigenvalue spectra, coherence off-diagonal energy, and Lindblad jump-gate distributions on saved Stage 3 checkpoints.
  2. `scripts/coarse_dag_bucket_semantic_inspector.py`: Inspects GPT-2 token clusters inside `Option2CoarseBornDAGReadout`'s `256` learned buckets after `N=250` refreshes to measure semantic purity and frequency balance.
  3. `scripts/wave115_p4_carry_projection_tracker.py`: Polls live `w115_flagship_8l1024_mlp3_1p9b` milestones and overlays `P4` carry trajectories against the `3.270` target envelope.

---

## 6. Certified Results (`RTX 5060 Ti 16 GB`, `2026-12-11`)

### 6.1 Stage 1 — Mathematical & Numerical Invariants (`tests/test_option2_density_highway_unit.py`)
- **`23 / 23` unit tests PASSED** on `NVIDIA GeForce RTX 5060 Ti`:
  - Exact Hermiticity, PSD (`min_eig >= -1e-5`), and `|Tr(rho) - 1.0| <= 1e-5` across all 4 layers (`L = 4`, both `hybrid` and `pure_quantum`, both `lindblad` and `power`, plus bounded raw `bf16` round-trip tolerances).
  - Exact isometric $\sqrt{2}$ packing parity against `impure_density_mirror_block`.
  - `coarse_born_dag` full probability normalization `|sum_v P(v | rho) - 1.0| <= 1e-4` and `N = 250` bucket balance bounds `[1, 394]`.
  - Clean forward + backward under `torch.compile(dynamic=False)` (`0` `NaN`/`Inf` gradients, 100% parameter gradient coverage).
  - `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`/`complex128` allocations) and Rule-9 `OpCountingDispatchMode` single-pass backward gate (`bwd_pow/fwd_pow <= 1.05`, `bwd_bmm/fwd_bmm <= 3.05`).

### 6.2 Stage 2 — `T = 2048` Noisy-MQAR & 3-Layer Kraus-DeltaNet Purity Stability (`.cache/option2_stage2_mqar.{json,md}`)

#### Decoupled `d_qk = 64` vs. Direct `d_qk = 16` (`16` Needle Pairs + `2,016` Distractors, `40` Adapt Steps)
| Mode | `d_qk` | Init Max Dist `|<q|k>|^2` | Init Needle Wt | Post Max Dist `|<q|k>|^2` | Post Needle Key Wt | Post Needle Pair Wt | Post SNR Margin | MQAR CE (Init->Post) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid` | `64` | `0.1224` | `0.00018` | `0.1785` | `0.00109` | `0.00155` | `-0.1402` | `10.83 -> 10.98` |
| `hybrid` | `16` | `0.4206` | `0.00030` | `0.4961` | `0.00063` | `0.00124` | `-0.3447` | `10.82 -> 10.84` |
| `pure_quantum` | `64` | `0.1224` | `0.00021` | `0.1549` | `0.00097` | `0.00223` | `-0.1201` | `10.83 -> 10.79` |
| `pure_quantum` | `16` | `0.4208` | `0.00032` | `0.4677` | `0.00034` | `0.00072` | `-0.3579` | `10.82 -> 10.74` |

- **Takeaway (H2 Confirmed)**: Decoupled `d_qk = 64` reduces empirical max distractor overlap by **`3.44×` at init** (`0.1224` vs. `0.4206–0.4208`) and **`2.78×–3.02×` post-adaptation** (`0.1549–0.1785` vs. `0.4677–0.4961`), while delivering **`1.73×–2.85×` higher needle key weight** and **`3.10×` higher needle pair weight** in `pure_quantum`.

#### Three Consecutive Kraus-DeltaNet Layers Purity Stability (`Tr(rho^2)` vs. `1/16 = 0.0625` Floor)
| Mode | Channel Op | `embed_0` `Tr(rho^2)` | `kraus_L0` | `kraus_L1` | `kraus_L2` | Min Mean Purity (`L2`) | `> 0.0625` | `>= 0.12` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid` | `lindblad` | `0.4300` | `0.2533` | `0.1656` | `0.1220` | `0.1220` | `True` | `True` |
| `hybrid` | `power` | `0.4300` | `0.3804` | `0.3478` | `0.3255` | `0.3255` | `True` | `True` |
| `pure_quantum` | `lindblad` | `0.4339` | `0.2557` | `0.1671` | `0.1230` | `0.1230` | `True` | `True` |
| `pure_quantum` | `power` | `0.4339` | `0.3829` | `0.3495` | `0.3265` | `0.3265` | `True` | `True` |

### 6.3 Stage 3 — `FineWeb` Smoke Benchmark (`L = 4, T = 2048`, `1,000` Steps, `8.192M` Tokens, `.cache/option2_stage3_summary.{json,md}`)

| Run Key | Readout + Channel | Variant | Step-0 `Rep64K` | Final `Rep64K` | **Official `10.49M` CE** (`PPL`, `Top-1`) | `tok/s` | Peak VRAM (GB) | Purity `L0..L3` | EffRank `1/Tr` / `exp(S)` | `tau_h` `[min..max]` | Coarse-DAG `min/med/max` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| `opt2_s3_flat_power_hybrid` | `chunked_flat_born + power` | `hybrid` | `10.8433` | `6.2149` | **`6.2257`** (`505.6`, `17.33%`) | **`6,354.4`** | **`2.45`** | `0.384/0.424/0.633/0.890` | `1.12 / 1.31` | `0.053..0.149` | `n/a` |
| `opt2_s3_flat_power_pureq` | `chunked_flat_born + power` | `pure_quantum` | `10.8334` | `6.2584` | **`6.2623`** (`524.4`, `16.29%`) | `5,261.9` | **`2.45`** | `0.440/0.476/0.618/0.808` | `1.24 / 1.59` | `0.039..0.188` | `n/a` |
| `opt2_s3_flat_lindblad_hybrid` | `chunked_flat_born + lindblad` | `hybrid` | `10.8269` | `6.2487` | **`6.2702`** (`528.6`, `16.85%`) | `6,039.8` | **`2.45`** | `0.284/0.280/0.704/0.826` | `1.21 / 1.57` | `0.075..0.172` | `n/a` |
| `opt2_s3_flat_lindblad_pureq` | `chunked_flat_born + lindblad` | `pure_quantum` | `10.8257` | `6.2582` | **`6.2703`** (`528.6`, `16.13%`) | `5,067.2` | **`2.45`** | `0.268/0.257/0.749/0.686` | **`1.46 / 2.30`** | `0.064..0.195` | `n/a` |
| `opt2_s3_dag_lindblad_hybrid` | `coarse_born_dag + lindblad` | `hybrid` | `10.8360` | `6.8736` | `6.8779` (`970.5`, `13.58%`) | `5,262.7` | `3.99` | `0.292/0.310/0.804/0.900` | `1.11 / 1.30` | `0.079..0.159` | `1/194/394` |
| `opt2_s3_dag_lindblad_pureq` | `coarse_born_dag + lindblad` | `pure_quantum` | `10.8343` | `7.2675` | `7.2871` (`1461.3`, `7.35%`) | `5,181.1` | `3.99` | `0.287/0.270/0.747/0.811` | `1.23 / 1.65` | `0.070..0.195` | `1/179/394` |

- **Key Stage 3 Findings**:
  1. **VRAM & Throughput**: All 6 `L = 4, T = 2048` runs fit cleanly within `2.45–3.99 GB` peak VRAM on `RTX 5060 Ti 16 GB` (`5,067–6,354 tok/s`).
  2. **`pure_quantum` Parity**: Under `chunked_flat_born + lindblad`, `pure_quantum` (`6.2703` Official `10.49M` CE) matches `hybrid` (`6.2702`) within **`0.0001` nats** while preserving higher von Neumann effective rank (`exp(S) = 2.30` vs. `1.57`) and using zero `exp`/`softmax`/`relu`/`sigmoid`. Under `power`, `pure_quantum` (`6.2623`) trails `hybrid` (`6.2257`) by `+0.0366` nats.
  3. **`coarse_born_dag` Diagnostic**: Aux-loss-free `b_bal` kept buckets within `[1, 394]` (median `194` hybrid / `179` pure_quantum), but hierarchical `K = 256` routing trails `chunked_flat_born` by `+0.608` nats (`hybrid`, `m = 4` oracle hit rate `37.1%`). Notably, `opt2_s3_dag_lindblad_pureq` reached `Rep64K 7.0299` (`38.2%` hit rate) at Step `750` before the final-step (`step = 1000`) `N = 250` bucket reassignment shifted `top_m` hit rate to `21.6%` (`7.2675`) with zero post-refresh adaptation steps—indicating future `coarse_born_dag` schedules should freeze bucket reassignments during WSD cooldown.
  4. **Wave 115 TPU Status**: Tracked independently under `configs/wave115_flagship_8l1024_mlp3.json` (`w115_flagship_8l1024_mlp3_1p9b`).
