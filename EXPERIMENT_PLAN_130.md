# Experiment Plan 130 (Wave 110): `v6e-1` Microbatch Roofline & Pure-Quantum Architectural Levers (`SU(2)` U-Net Mirror Skips, Train-Only `t+2` Root-Cluster MTP `P11`, & Mid-Run `e-means` Refresh)

**Status**: **DRAFTED — READY FOR IMPLEMENTATION & `v6e-1` LAUNCH**  
**Predecessor Plan**: [`EXPERIMENT_PLAN_129.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_129.md) (Wave 109 Track B verified `8L×768` + `p2_p4` quartic Born `35.55%` `MQAR-32` + progressive window `128→256→512` + `rope_base = 4096.0` + `+36%` live MFU fix)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, **`40` training shards = `4.0B` tokens**), AR-only, **strict zero-data-peek Step-0 legality**, mid-run `Rep64K`, disjoint `Dev64K`, and **Official `10,485,760`-token FineWeb Shard-0** certification (`cal_only` + `baseline`).  
**Hardware Targets**: **Google Colab TPU `v6e-1` ONLY** (`918 TFLOP/s` BF16, `256×256` MXU, `32 GB` HBM — skipping `v5e-1` fallback per user directive), running in parallel with Wave 109 Track A (`w109_track_a_8l768_3p2b` on `v6e-1` Slot 1).

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H5`)

### Motivation
Wave 109 proved two zero-slowdown pure-quantum breakthroughs on our `#1` Iso-Wallclock **`8L×768`** (`162.63M` active, `3×(16×16)` bipartite) backbone:
1. Progressive sliding window (`128→256→512`, `3:1→1:1`) + `rope_base = 4096.0`: **`-0.0080` nats `Rep64K` / `-0.0060` Official `10.49M cal_only`** + `50.0%` `Ind@128`.
2. Quartic Born attention (`w = s^2 + gamma_h * s^4`, `gamma_h = g_raw^2`, `g_raw = 0.1` init, `fp32` accum): **`-0.0040` nats `Rep64K` / `-0.0028` Official `10.49M cal_only`** + **all-time project-record `35.55%` `MQAR-32` (`3.37×` baseline!)**.

Wave 110 tests the three highest-ROI deferred pure-quantum levers from [`EXPERIMENT_PLAN_129.md §2.4`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_129.md#L58-L62) on **`v6e-1`** (`~18–20 min` per `250M` arm!):
1. **Per-Head Norm-Preserving `SU(2)` Complex Quantum U-Net Mirror Skips (`U1`)**: Replaces Wave 103–109's single-scalar additive skip `x = x + sk * enc` with an exact rational-Cayley per-head complex `SU(2)` beamsplitter $|\psi'_h\rangle = c_h |x_h\rangle + s_h e^{i\phi_h} |\tilde{e}_h\rangle$ ($c_h^2 + s_h^2 \equiv 1$, $|e^{i\phi_h}| \equiv 1$, zero `exp`/`sigmoid`/`tanh`/`relu`, `96` scalar params, `0` extra GEMMs).
2. **Train-Only `t+2` Root-Cluster Multi-Token Prediction (`M1` / `P11`, Zero Inference Cost)**: Applies a train-only unitary shift operator $W_{\text{mtp}} \in U(d_c)$ (`complex_unitary`, `NS-2`, discarded at inference) to trunk state $h_t$ and predicts target $y_{t+2}$ (strictly document-isolated via `doc_ids[:, t] == doc_ids[:, t+1]`) through the `8,224`-way Stage-1 `A2+S2` root+cluster head (`< 4%` extra FLOPs, full-vocab coverage via top-`8,192` exact tokens + `32` semantic `e-means` clusters).
3. **Mid-Run `e-means` Cluster Refresh (`E1`, `tau = 0.25`)**: Refreshes the `K = 32` tail-token `e-means` assignments once more at `tau = 0.25` (`62.5M` tokens on `250M`) using mature trunk embeddings + lossless permutation (`permute_fine_table_lossless_np`) instead of freezing Step-400 (`13.1M`) clusters permanently.

### Quantitative Success Gates (`H1`–`H5`)
- **`H1` (`v6e-1` Roofline & Microbatch Gate)**: Sweep `mb ∈ {2, 4, 8}` on `v6e-1` (`32 GB` HBM, `256×256` MXU) for `8L×768` (`p2_p4`), selecting the highest-throughput zero-OOM `mb*` (`peak_hbm_gb <= 26.0`, `0` forbidden HLO ops, `INT8_DELTA == 0.0`, `step1_g_raw_grad_norm > 0`).
- **`H2` (`U1`: `SU(2)` U-Net Mirror Skips, `250M`)**: Beat Wave 110 Control (`8L×768 + p2_p4 + prog_win_rope`) by `<= -0.005` nats on `Rep64K EMA` / `Official 10.49M cal_only` with `<= 2%` throughput overhead and exact norm-preservation (`||c_h^2 + s_h^2 - 1|| <= 1e-6`).
- **`H3` (`M1`: Train-Only `t+2` Root-Cluster MTP `P11`, `250M`)**: Beat Control by `<= -0.005` nats on `Rep64K EMA` / `Official 10.49M cal_only` with `<= 6%` train overhead and **0 extra inference FLOPs/params** (verified by evaluating with `mtp` parameters stripped).
- **`H4` (`E1`: Mid-Run `e-means` Refresh at `tau = 0.25`, `250M`)**: Improve rare-tail `Zipf D7–D9` and beat Control on `Rep64K EMA` / `Official 10.49M cal_only` with `0` training spike (`loss_post - loss_pre <= 0.15` within `50` steps).
- **`H5` (`C1` Combined Winner + Strict Compliance)**: Combine winning `U1`/`M1`/`E1` levers into a verified `250M` arm + `pytest` (`0` skips), strict AST (`<= 1,000` SLOC, `<= 8` args), `verify_plan.py --plan-num 130`, `verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `33/33` frozen untouched).

---

## 2. Planned Changes (Clean Rule-6 Wave 110 Modules — Zero Edits to Frozen / Waves 95–109)

1. **`src/qdlblocks_jax/wave110_unet_mtp_and_emeans.py`** *(New, Rule 6)*:
   - `Wave110JaxModelConfig`: Extends Wave 109's `8L×768` (`p2_p4 + prog_win_rope`) config with `skip_mode ∈ {"additive", "su2_cayley"}`, `mtp_weight: float = 0.0` (`0.20` when enabled), and `emeans_refresh_tau: float = 0.0` (`0.25` when enabled).
   - `apply_su2_cayley_mirror_skip_jax(x_dec, x_enc, skip_theta_t, skip_phase_p)`: Exact rational-Cayley `SU(2)` per-head norm-preserving complex beamsplitter (`0` `exp`/`sigmoid`/`tanh`/`relu`/`trig`).
   - `compute_train_only_t2_root_mtp_loss_jax(...)`: Document-isolated (`doc_ids[:, :-1] == doc_ids[:, 1:]`) `t+2` Stage-1 `8,224`-way root+cluster Born CE loss via unitary shift operator `mtp_shift` (`complex_unitary`, `NS-2`, zero inference overhead).
   - `init_wave110_jax_params`, `prepare_wave110_step_weights`, `wave110_forward_features_from_hoisted`, `wave110_forward_loss_from_hoisted`, `make_wave110_jax_train_step`, and `.pt` save/load helpers (fully compatible with `eval_wave109_jax_tpu.py` when `skip_mode == "additive"`, plus native `eval_wave110_jax_tpu` support for `su2_cayley`).
2. **`scripts/run_wave110_v6e1_ablations.py`** *(New, Build-Before-Launch)*:
   - Unified `v6e-1` trainer supporting `--bench-mb-only` (`mb ∈ {2, 4, 8}` roofline sweep), `U1`, `M1`, `E1`, `C1`, mid-run `e-means` refresh at `--emeans-refresh-tau`, and atomic `.resume.pt`.
3. **`configs/wave110_v6e1_fleet.json`** & **`tests/test_wave110_unit.py`** *(New)*:
   - `V6E1`-only fleet manifest (`allowed_tpus: ["V6E1"]`) and local CPU/GPU unit tests (`0` skips).

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

| Constant Name | Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE110_SU2_SKIP_T_INIT` | `0.15` | `wave110_unet_mtp_and_emeans.py` | Rational Cayley `t_h = 0.15` init (`sin ≈ 0.293, cos ≈ 0.956`), matching smooth early U-Net skip |
| `WAVE110_SU2_SKIP_PHASE_INIT` | `0.0` | `wave110_unet_mtp_and_emeans.py` | Identity relative phase `e^{i0} = 1` at Step 0 |
| `WAVE110_MTP_DEFAULT_WEIGHT` | `0.20` | `wave110_unet_mtp_and_emeans.py` | Train-only `t+2` root-cluster auxiliary loss weight (`0.0` at inference) |
| `WAVE110_EMEANS_REFRESH_TAU` | `0.25` | `wave110_unet_mtp_and_emeans.py` | Mid-run `e-means` cluster refresh milestone (`25%` progress) |
| `WAVE110_V6E1_MAX_HBM_GB` | `26.0` | `run_wave110_v6e1_ablations.py` | Safe HBM ceiling on `32 GB` Colab `v6e-1` TPU |

---

## 4. Testing & Verification Plan

- **Unit Tests (`tests/test_wave110_unit.py`, `0` skips)**:
  1. `apply_su2_cayley_mirror_skip_jax` exact unit-circle identity (`c^2 + s^2 == 1`), complex phase unit norm, RMS norm-preservation on orthogonal inputs, and nonzero gradients for both `t_h` and `p_h`.
  2. `compute_train_only_t2_root_mtp_loss_jax` strict `<BOS>` document-boundary masking (zero leakage across documents) and exact invariance when `mtp` weights are stripped at eval time (`0` inference delta).
  3. Static AST + PyTorch `StrictQuantumDispatchMode` purity (`0` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`/`softplus`, `0` `complex64`).
  4. Mid-run `e-means` refresh lossless permutation parity (`permute_fine_table_lossless_np`) and `INT8_DELTA == 0.0`.
- **Mandatory Gates**: `verify_plan.py --plan-num 130 --skip-pytest`, `pytest -v tests/test_wave110_unit.py`, `ast_signature_and_length_linter.py --strict`, `verify_agent_compliance.py`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used**:
  - `scripts/colab_multi_accel_dispatcher.py` (`V6E1`-only dispatch), `scripts/colab_fleet.py`, `scripts/eval_wave109_jax_tpu.py`, `scripts/diag_wave109_mqar_and_mfu.py`, `scripts/sync_waves_to_webui.py`, `scripts/verify_plan.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts**:
  - `scripts/run_wave110_v6e1_ablations.py`: `v6e-1` `mb` roofline gate + Wave 110 `U1`/`M1`/`E1`/`C1` trainer.
- **`Nice-to-Have` Scripts (To Log in `scripts/TOOLING_BACKLOG.md`)**:
  1. `scripts/v6e1_keepalive_and_resume_guardian.py`: Lightweight CLI daemon that pings active `v6e-1` Colab sessions every 10 minutes (preventing ~90-minute idle-disconnect) and pulls atomic `.resume.pt` backups locally every `500M` tokens.
  2. `scripts/wave110_su2_skip_phase_inspector.py`: Inspects learned per-head `SU(2)` U-Net mixing angles $\theta_h$ and complex phase shifts $\phi_h$ across layers `l -> L-1-l`.
