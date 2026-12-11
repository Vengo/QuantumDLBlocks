# Experiment Plan 131 (Wave 111): ~13h Compute-Window Action Plan — Open Architectural Ablations, High-$D/N_{\text{active}}$ `6L`/`8L` Scaling, & FP32 Loss-Surface / Curvature / Saliency Diagnostics

**Status**: **DRAFTED — READY FOR STAGE-2 IMPLEMENTATION, LOCAL `RTX 5060 Ti` EXECUTION, & `V5E1` SCHEDULING**  
**Predecessor Plans**: [`EXPERIMENT_PLAN_130.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_130.md) (Wave 110 `U1`/`M1`/`E1` on `TPU v5e-1`) & [`EXPERIMENT_PLAN_128.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_128.md) / [`docs/WAVE108_POST_MORTEM.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/WAVE108_POST_MORTEM.md) (Quantum Chinchilla Scaling Refit)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, **`40` training shards = `4.0B` tokens** cached in `.cache/fineweb_100M/`), AR-only, **strict zero-data-peek Step-0 legality** (`0` training-shard reads prior to Step 1), mid-run/diagnostic `Rep64K` (`65,536` stratified Shard-0 tokens), and **Official `10,485,760`-token (`10 * 2^20`) FineWeb Shard-0** certification.  
**Hardware Targets & Scheduling Window**:
- **Local `NVIDIA GeForce RTX 5060 Ti` (`16.311 GB` VRAM)**: **Idle — immediate execution** (`~11.5–12.0h` long run + `~20 min` multi-checkpoint diagnostic sweep; **DO NOT** pass outer `--compile` due to `>90s` inductor stall over inner `@torch.compile` + Triton `custom_op`).
- **`tpu_w110_v5e1_slot1` (`TPU v5e-1`, `16 GB` HBM)**: **ACTIVE — DO NOT DISTURB** (`w109_track_a_8l768_3p2b` at `step=30,300`, `1,185.71M / 3,200M` tokens, `44,551 tok/s`, `~12.5–13.0h` remaining).
- **`tpu_w110_v5e1_slot2` (`TPU v5e-1`, `16 GB` HBM)**: **ACTIVE — DO NOT DISTURB** (`M1` `~56 min` left + `E1` `~1.75h` = `~2.7h` until queue empties; reuse post-`E1` for `~10h` inside window).
- **3rd `V5E1` / Colab GPUs**: Opportunistic check for `1x` extra `V5E1` (Colab GPU tiers including `gpu_w110_l4_slot3` currently return `HTTP 503`; do not block on GPU `503`). All `colab` CLI calls MUST serialize via `.cache/live_logs/.colab_cli.lock`.

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H5`)

### Research Context & Motivation
While `tpu_w110_v5e1_slot1` finishes `w109_track_a_8l768_3p2b` (`~12.5–13.0h` remaining) and `tpu_w110_v5e1_slot2` finishes Wave 110 `M1` + `E1` (`~2.7h` remaining, where `U1` already passed H2 with `Rep64K EMA = 3.721500` vs `Ctrl = 3.727129`, `-0.005629` nats), we face three high-leverage questions:
1. **Breaking the Wave 108 `(E, A, alpha)` Chinchilla Ridge**: Wave 108 fits (`docs/WAVE108_POST_MORTEM.md`) spanned only $D/N_{\text{active}} \in [1.5, 10.3]$, leaving a flat `(E, A, alpha)` ridge (`E = 1.70..2.84`, $R^2 \approx 0.991\text{--}0.993$). Pushing smaller `6L×512` (`N_active = 69.88M`, `0.6225 GF/tok`) to **`750M–800M` tokens** locally ($D/N_{\text{active}} \in [10.7, 11.4]$) and **`2.10B` tokens** on `V5E1` Slot 2 ($D/N_{\text{active}} = 30.05$, or split `1.50B` `6L×512` + `600M` `8L×512`) pins down the true loss floor $E$.
2. **FP32 Loss-Surface, Curvature, & 9-Group Parameter Saliency**: Because `W110ChunkedS2HomodyneCE` (`torch.autograd.Function`) and `triton_quartic_born_attn` (`torch.library.custom_op` + `register_autograd`) provide first-order backward only (`create_graph=True` unsupported) and `bfloat16` ULP ($\approx 7.8 \times 10^{-3}$) rounds away $\varepsilon \sim 10^{-4}$ perturbations, FP32 central finite-difference Hessian-vector products (`FD_HVP_EPS0 = 1e-4`) on `RTX 5060 Ti` (`7.005 GB` VRAM, `1.069 s`/step on `8L×768`) cleanly separate parameter groups driving useful loss reduction from groups inducing rough curvature or gradient noise across Wave 108 and harvested Wave 110 checkpoints.
3. **Open Architectural Ablations (`C1`, `L1`–`L4`)**: Guided by Slot-2 `M1`/`E1` outcomes and 9-group saliency/curvature diagnostics, prepare and schedule `C1 = U1 + M1 [+ E1]` plus `L1` (`mlp_expansion`), `L2` (`8L×512` depth-vs-width), `L3` (MTP weight/horizon & `SU(2)` phase init), and `L4` (readout root/fine balance).

### Quantitative Success Gates (`H1`–`H5`)
- **`H1` — Unified Checkpoint Loader & Pure-Quantum Parity / Dispatch Gate**:
  - `load_quantum_checkpoint_for_cuda` loads all 4 checkpoint families (`wave106_a2_s2`, `wave109_a2_s2` final vs non-final, nested `wave110_additive`/`wave110_su2_cayley` with stripped `mtp_unitary` guard `mtp_weight = 0.0`, and `wave110_cuda_a2_s2`) with `strict=True`, `0` missing/unexpected keys, **`|cuda_rep64k - jax_rep64k| <= 0.0020`** nats on Wave 108 baselines (`6L×512`, `12L×512`, `8L×768`), **`INT8_DELTA == 0.0`**, and `compliance_g4_probe()` passing `StrictQuantumDispatchMode` with **`0` forbidden nonlinearities** (`exp`/`softmax`/`log_softmax`/`logsumexp`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`) and **`0` `complex64`/`complex128` allocations**.
- **`H2` — FP32 Central FD-HVP Curvature, Loss-Surface, & 9-Group Saliency Gate**:
  - `scripts/diagnose_wave110_loss_surface.py` runs end-to-end on `RTX 5060 Ti` using **`<= 8.5 GB`** peak VRAM and **`<= 3.5 min`** per `8L×768` checkpoint (`~1.8–2.9 min` expected), achieving relative central FD-HVP error **`<= 1e-3`** against exact analytical Hessians on synthetic quadratics, `0` `NaN` metrics across 0D–3D filter-normalized slices (`unbiased=False` scale floor `>= 1e-3`), exact 100% parameter assignment across the 9 canonical groups (+ optional `mtp`), and reproducible per-group curvature (`Tr(H_g)/|g|`, $\lambda_{\max}$), gradient-noise $\text{SNR}_g$, OBD saliency, and noise-perturbation sensitivity $\Delta\text{CE}(g, \sigma)$ across local Wave 108 (`6L×512`, `12L×512`, `8L×768`) and harvested Wave 110 (`Ctrl`, `U1`, and `M1`/`E1` when ready) checkpoints.
- **`H3` — Local `RTX 5060 Ti` High-$D/N_{\text{active}}$ `6L×512` Scaling Run (`L_cuda_6l512_800m`) & Official `10.49M` Eval**:
  - `scripts/run_wave110_cuda_scaling.py` (`6L×512, 8H`, `N_active = 69.88M`, `Wave 110` `p2_p4 + su2_cayley + prog_win_rope` + `mtp_weight=0.20` if `M1 <= Ctrl`, `mb=2, ga=4, T=2048`, **no outer `--compile`**, `--save-milestones` at `100M, 200M, 400M, 600M, 800M`) sustains **`>= 16,500 tok/s`** (`~18.7k` measured), **`peak_vram_gb <= 7.0`**, reaches **`750M–800M` tokens** ($D/N_{\text{active}} \in [10.7, 11.4]$) inside `~11.2–11.9h`, and `scripts/eval_wave110_cuda.py` certifies **`val_ce_official <= 3.600`** on `10,485,760` Shard-0 tokens (beating Wave 108 `6L×512` `720M` `Off10M = 3.6213` by `<= -0.020` nats).
- **`H4` — Open Architectural Ablations (`C1`, `L1`–`L4`) & Post-`E1` `V5E1` Slot-2 Scaling (`D/N_active` up to `30.05`)**:
  - Re-queueing `tpu_w110_v5e1_slot2` **strictly after** `E1` completes and is harvested (using `configs/wave111_slot2_scaling_v5e1.json` + `--no-auto-stop`) launches either **Option A (`V5E1_6l512_2p1b`: `6L×512`, `C1`, `2.10B` tokens, $D/N_{\text{active}} = 30.05$, `1.31e18` FLOPs, `~9.0–9.7h`)** or **Option B (`V5E1_6l512_1p5b` `1.50B` + `V5E1_8l512_600m` `600M`)** if a 3rd `V5E1` provisions, achieving `>= 55,000 tok/s` (`~60k–65k`), `0` NaN skips, milestone saves every `250M` tokens, and improving the `scripts/refit_wave108_chinchilla_laws.py` Chinchilla scaling-law fit to **`R^2 >= 0.994`** (`Off10M <= 3.470` at `2.10B`).
- **`H5` — Non-Disruption, `.colab_cli.lock` Safety, & Strict Repository Compliance**:
  - `tpu_w110_v5e1_slot1` (`w109_track_a_8l768_3p2b`) and `tpu_w110_v5e1_slot2` (during active `M1`/`E1`) suffer **`0` interruptions**; **`100%`** of `colab` CLI invocations acquire `.cache/live_logs/.colab_cli.lock`; `0` frozen baseline files modified; all new/edited Python files pass `ast_signature_and_length_linter.py --strict` (`<= 1,000` SLOC soft ceiling, `<= 8` args/function), `verify_plan.py --plan-num 131`, `verify_agent_compliance.py` (`ALL 6 GATES PASSED`), and `pytest` (`0` skips).

---

## 2. Planned Changes, Verified Model Budgets, Ablation Roadmap, & Compute Schedule

### 2.1 Files to Create or Extend (Zero Edits to Frozen Files)
1. **`scripts/diagnose_wave110_loss_surface.py`** *(New, Rule 1–9 & `G3`/`G4` compliant)*:
   - Exposes `load_quantum_checkpoint_for_cuda(ckpt_path, loader_cfg)` (`<= 8` args via `@dataclass(frozen=True) LoaderSpec`), handling Wave 108 (`wave106_a2_s2`), Wave 109 (`wave109_a2_s2` final `512/1:1` vs intermediate), nested Wave 110 (`wave110_additive` / `wave110_su2_cayley` with stripped `mtp_unitary` guard forcing `mtp_weight = 0.0` when `mtp_unitary.weight_re` is absent), Wave 110 CUDA (`wave110_cuda_a2_s2`), and Wave 105 fallback.
   - Exposes `compliance_g4_probe()` returning `{"trunk_fn": ..., "loss_fn": ..., "poly_born": True}` for `StrictQuantumDispatchMode` auditing (leveraging `_eager_quartic_born_attn` fallback cleanly).
   - Implements FP32 master-weight central FD-HVP ($\varepsilon = \varepsilon_0 \cdot \max(1.0, \|\theta\|_2)/\max(\|v\|_2, 10^{-12})$ with exact delta restoration $\theta_0$), Hutchinson trace (`M = 8` Rademacher probes), power-iteration $\lambda_{\max}(H)$ (`T_pow = 8`) + $|\langle v_{\max}, \bar{g}\rangle|$, $K_{\text{grad}} = 8$ gradient-noise $\text{SNR}_g$ & empirical Fisher, deterministic **9-group** taxonomy (`read_in_ve`, `attn_qkv`, `attn_out_gate`, `compact_wy`, `entangler`, `channel_mlp`, `skips_highways`, `readout_root`, `readout_fine`, plus optional `mtp`) + per-block (`block_0..L-1`) rollup and `su2_skip_{t,p}` angle/phase telemetry, 0D–3D filter-normalized 1D loss slices (`17` points in `[-0.2, 0.2]`), and `unbiased=False`/RMS-safe group perturbation sweeps ($\sigma \in \{0.005, 0.01, 0.02, 0.05\}$).
2. **`scripts/eval_wave110_cuda.py`** *(New, Rule 1–9 compliant)*:
   - Clean, flag-free Official `10,485,760`-token FineWeb Shard-0 + `Rep64K` CUDA evaluator reusing `load_quantum_checkpoint_for_cuda` so any Wave 108/109/110 JAX or CUDA `.pt` checkpoint (including `su2_cayley` and `L_cuda_6l512_800m` milestones) is certified locally on `RTX 5060 Ti` (`~3–5 min` per checkpoint, zero disruption to live TPUs).
3. **`scripts/run_wave110_cuda_scaling.py`** *(Extend non-frozen `522`-SLOC trainer)*:
   - Add `--save-milestones` (saving immutable `{run_key}_tok{M}M.pt` alongside `_latest.pt` at geometric/scheduled token milestones) and `--mlp-expansion` (default `W111_CUDA_MLP_EXPANSION_DEFAULT = 4.0`). Keep `no --compile` as the recommended `RTX 5060 Ti` mode (`13–17s` warmup).
4. **`scripts/run_wave110_v6e1_ablations.py`** *(Extend non-frozen `526`-SLOC trainer; local edits do not touch running Slot 2 `/content` bundle)*:
   - Add `--save-every-tokens` (periodic immutable `_tok{M}M.pt` milestones), `--resume-ckpt` (atomic `.resume.pt` restart recovery), and `--mlp-expansion` (default `W111_CUDA_MLP_EXPANSION_DEFAULT = 4.0`).
5. **`configs/wave111_slot2_scaling_v5e1.json`** & **`configs/wave111_local_5060ti.json`** *(New)*:
   - `configs/wave111_slot2_scaling_v5e1.json`: Post-`E1` Stage-2 `V5E1` manifest (`V5E1_6l512_2p1b` `C1` with `--save-every-tokens 250000000` and `--resume-ckpt`, **no `.pt` globs in `extra_harvest`** to avoid WebSocket base64 OOM/timeouts; launch with `--no-auto-stop`).
   - `configs/wave111_local_5060ti.json`: Declarative spec for local `RTX 5060 Ti` `L_cuda_6l512_800m` (`6L×512`, `750M–800M` tokens, `--save-milestones 100M,200M,400M,600M,800M`) and `diagnose_wave110_loss_surface.py` + `eval_wave110_cuda.py` runs.
6. **`tests/test_wave110_diagnostics.py`** *(New, `0` skips)*:
   - Tests (1) all 4 schema adapters (`wave106_a2_s2`, `wave109_a2_s2` final vs non-final, nested `wave110_su2_cayley` with stripped `mtp_unitary`, `wave110_cuda_a2_s2`), (2) FP32 central FD-HVP accuracy against analytical quadratic Hessian & Hutchinson trace positivity, (3) 0D–3D filter-normalization + `unbiased=False` zero-init scalar safety, and (4) `StrictQuantumDispatchMode` compliance via `compliance_g4_probe()`.

### 2.2 Verified Model Budgets, FLOPs/Token, VRAM, & Throughput (`mlp_expansion = 4.0`)

| Scale | `n_heads` | $N_{\text{total}}$ (`51200` / `50304`) | $N_{\text{active}}$ (`trunk` + `ro_active`) | FLOPs/Token (`GF/tok`) | `RTX 5060 Ti` (`mb=2,ga=4`, `no --compile`) | `RTX 5060 Ti` VRAM / `12h` Tok | `V5E1` `tok/s` (`W110` Est.) / `10h` Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6L×512`** | `8` | `116.67M` / `115.87M` | **`69.88M`** (`38.86M + 31.02M`) | **`0.6225 GF`** | **`18,691.4 tok/s`** (`24.50%` MFU) | `6.048 GB` / **`~807M`** | **`~60k–65k`** / **`~2.16B–2.34B`** |
| **`8L×512`** | `8` | `129.27M` / `128.46M` | **`82.47M`** (`51.45M + 31.02M`) | **`0.7876 GF`** | **`15,345.0 tok/s`** (`25.44%` MFU) | `7.009 GB` / `~663M` | **`~47k–51k`** / `~1.69B–1.84B` |
| **`12L×512`** | `8` | `154.99M` / `154.19M` | **`108.20M`** (`77.18M + 31.02M`) | **`1.1487 GF`** | — | — | `~36k–39k` / `~1.30B–1.40B` |
| **`6L×768`** | `12` | `181.55M` / `180.74M` | **`134.29M`** (`87.39M + 46.90M`) | **`1.2854 GF`** | **`10,818.1 tok/s`** (`29.28%` MFU) | `8.780 GB` / `~467M` | **`~48k–50k`** / `~1.73B–1.80B` |
| **`8L×768`** | `12` | `209.88M` / `209.07M` | **`162.63M`** (`115.73M + 46.90M`) | **`1.6462 GF`** | **`9,008.0 tok/s`** (`mb=1,ga=8`, `31.22%`) | `6.930 GB` / `~389M` | **`42.8k–44.6k`** / `~1.54B–1.60B` |

*(Note: `SU(2)` Cayley skips add `num_layers * n_heads` scalars — `48` for `6L×8H`, `96` for `8L×12H`; `M1` adds `2 * d_c^2` train-only params stripped before `_ema_final.pt`.)*

### 2.3 Open Architectural Ablations (`C1`, `L1`–`L4`), Loss-vs-FLOP Runs, & Non-Disruptive Schedule
1. **Open Architectural Ablations**:
   - **`C1` (`U1 + M1 [+ E1]`)**: `U1` passed H2 (`3.727129 -> 3.721500`, `-0.005629` nats). Once `M1` (`~56 min`) and `E1` (`~1.75h`) finish on Slot 2, include `M1` if `M1 < Ctrl` and include `E1` iff `E1 <= Ctrl - 0.002` nats with `< 1%` refresh overhead.
   - **`L1` — Channel vs Readout Capacity (`mlp_expansion = 4.0 -> {2.0, 3.0, 5.0}`)**: Test whether trimming channel FLOPs (`2.0`/`3.0`) or expanding capacity (`5.0`) improves loss-per-FLOP, gated by `channel_mlp` vs `readout_{root,fine}` curvature & Taylor saliency in §2.4.
   - **`L2` — Depth vs Width (`8L×512` vs `6L×512`, `12L×512`, `6L×768`)**: Wave 108 `12L×512` (`1.149 GF/tok`, `Rep64K=3.5428`) matched `8L×768` (`1.646 GF/tok`, `Rep64K=3.5437`) at `30%` fewer FLOPs/tok; `8L×512` (`82.47M` active, `0.788 GF/tok`) fills the missing Wave 110 depth anchor.
   - **`L3` — MTP Weight / Horizon & `SU(2)` Phase Initialization**: Sweep `mtp_weight in {0.10, 0.20, 0.30}` and `t+2` vs `t+1+t+2`, informed by harvested `U1` `su2_skip_{t,p}` rotation angles $\theta_l = 2\arctan(|t_l|)$ and phases $\phi_l$.
   - **`L4` — Readout Root/Fine Balance (`head_vocab`, `cluster_cap`, `coinc_fine_max`)**: Guided by `readout_root` vs `readout_fine` gradient SNR, Hutchinson curvature, and 2% noise sensitivity.
2. **Longer Loss-vs-FLOP Runs & Non-Disruptive Timeline**:
   - **`T+0:00 -> T+0:40` (Local `RTX 5060 Ti` + Lock-Safe Harvest)**: Implement & pass all tests/gates; run `diagnose_wave110_loss_surface.py` on local Wave 108 (`6L×512`, `12L×512`, `8L×768`) + harvested Wave 110 (`Ctrl`, `U1`) via `colab download` under `.cache/live_logs/.colab_cli.lock`. Opportunistically probe for `1x` extra `V5E1` (skip if `503`).
   - **`T+0:40 -> T+1:15` (`M1` Harvest + Local `L_cuda_6l512_800m` Launch)**: Download `w110_m1_t2_mtp_250m_ema_final.pt` (`~T+0:56`), run FP32 diagnostic, finalize `C1`, and launch **`L_cuda_6l512_800m`** (`6L×512`, `750M–800M` tok, $D/N_{\text{active}} = 10.7\text{--}11.4$, `4.66–4.98e17` FLOPs, `~11.2–11.9h`, milestones `100M,200M,400M,600M,800M`).
   - **`T+2:30 -> T+2:50` (`E1` Harvest + Slot-2 Stage-2 Re-Queue)**: Download `w110_e1_emeans_refresh_250m_ema_final.pt` **before or right at `E1` completion** (preventing data loss from auto-stop), then re-queue `tpu_w110_v5e1_slot2` with `configs/wave111_slot2_scaling_v5e1.json` + `--no-auto-stop` (`V5E1_6l512_2p1b` Option A: `2.10B` tok, $D/N_{\text{active}}=30.05$, `1.31e18` FLOPs, `~9.0–9.7h`; or Option B `1.50B` `6L×512` + `600M` `8L×512` if 3rd `V5E1` available).
   - **`T+12:30 -> T+13:00` (Closure)**: `w109_track_a_8l768_3p2b` (Slot 1), `V5E1_6l512_2p1b` (Slot 2), and `L_cuda_6l512_800m` (Local) finish; run `eval_wave110_cuda.py` (`Off10M`) and `scripts/refit_wave108_chinchilla_laws.py`.

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

| Constant Name | Value | Module / Script | Rationale |
| :--- | :---: | :--- | :--- |
| `FD_HVP_EPS0` | `1.0e-4` | `scripts/diagnose_wave110_loss_surface.py` | Base perturbation scale for FP32 central FD-HVP ($\varepsilon = \varepsilon_0 \max(1, \|\theta\|_2)/\max(\|v\|_2, 10^{-12})$), above FP32 ULP & safe from nonlinear drift |
| `W111_FD_HVP_MAX_ELEM_STEP` | `1.0e-3` | `scripts/diagnose_wave110_loss_surface.py` | Caps per-element FD perturbation on localized power-iteration eigenvectors so scalar params do not jump `> 1.0` |
| `W111_DIAG_HVP_BATCHES` | `2` | `scripts/diagnose_wave110_loss_surface.py` | Number of `Rep64K` `2048`-token batches (`4,096` tok) per FD-HVP evaluation (`~4.3s`/HVP on `8L×768`) |
| `W111_DIAG_HUTCHINSON_PROBES` | `8` | `scripts/diagnose_wave110_loss_surface.py` | Rademacher probe count $M = 8$ for per-group Hessian trace $\widehat{\operatorname{Tr}}(H_g)$ |
| `W111_DIAG_POWER_ITERS` | `8` | `scripts/diagnose_wave110_loss_surface.py` | Power-iteration steps $T_{\text{pow}} = 8$ for global top Hessian eigenvalue $\lambda_{\max}(H)$ & eigenvector cosine |
| `W111_DIAG_GRAD_BATCHES` | `8` | `scripts/diagnose_wave110_loss_surface.py` | `Rep64K` batches ($K_{\text{grad}} = 8$) for Taylor saliency, empirical Fisher, and gradient-noise $\text{SNR}_g$ |
| `W111_DIAG_SLICE_POINTS` | `17` | `scripts/diagnose_wave110_loss_surface.py` | Uniform grid count across $[-\alpha_{\max}, +\alpha_{\max}]$ for 1D loss-surface slices (`-g`, `v_max`, filter-normalized random) |
| `W111_DIAG_SLICE_MAX_ALPHA` | `0.2` | `scripts/diagnose_wave110_loss_surface.py` | Maximum 1D perturbation radius $\alpha_{\max} = 0.2$ for loss-surface slice curves |
| `W111_DIAG_NOISE_SIGMAS` | `(0.005, 0.01, 0.02, 0.05)` | `scripts/diagnose_wave110_loss_surface.py` | Relative group-noise perturbation scales $\sigma$ using `unbiased=False` + RMS scale floor |
| `W111_DIAG_NORM_FLOOR` | `1.0e-3` | `scripts/diagnose_wave110_loss_surface.py` | Safe norm/scale floor preventing zero-division on zero-init scalars (`kerr_thresh`, `coinc_raw`, `xsa_raw`) in 0D–3D filter normalization & noise perturbations |
| `W111_DIAG_EPS_DENOM` | `1.0e-12` | `scripts/diagnose_wave110_loss_surface.py` | Vector norm denominator floor preventing division by zero in FD-HVP step scaling and SNR estimation |
| `W111_DIAG_SLICE_SEQS` / `W111_DIAG_SEQ_LEN` | `8` / `2048` | `scripts/diagnose_wave110_loss_surface.py` | Deterministic `16,384`-token `Rep64K` subset (`8 × 2,048` tokens, `W111_DIAG_SLICE_MB = 4`, `W111_DIAG_GRAD_MB = 1`, `W111_DIAG_SEED = 1310`) |
| `W111_W109_FINAL_WINDOW_SIZE` | `512` | `scripts/diagnose_wave110_loss_surface.py` | Final progressive sliding-window size (`prog = 1.0`) applied automatically when loading `wave109_a2_s2` final EMA checkpoints |
| `W111_W109_FINAL_WINDOW_PATTERN` | `"1:1"` | `scripts/diagnose_wave110_loss_surface.py` | Final progressive window pattern (`prog = 1.0`) applied automatically when loading `wave109_a2_s2` final EMA checkpoints |
| `W111_DEFAULT_JAX_COINC_FINE_MAX` | `24.0` | `scripts/diagnose_wave110_loss_surface.py` | Default JAX `A2+S2` fine-coincidence ceiling (`24.0`) fallback when omitted in legacy `.pt` `readout_cfg` |
| `W110_CUDA_EVAL_DEFAULT_BATCH_SIZE` | `4` | `scripts/eval_wave110_cuda.py` | Default CUDA eval batch size (`8,192` tokens/step at `W110_CUDA_EVAL_DEFAULT_SEQ_LEN = 2048`) |
| `W110_CUDA_EVAL_TOP1_CHUNK` | `256` | `scripts/eval_wave110_cuda.py` | Bounded-VRAM token chunk size (`256`) for exact `A2+S2` Top-1 logit scoring on `16 GB` GPUs (`W110_CUDA_EVAL_INT8_SEQ_LEN = 512`, `W110_CUDA_EVAL_PPL_CAP = 20.0`) |
| `W110_CUDA_DEFAULT_MLP_EXPANSION` / `WAVE110_DEFAULT_MLP_EXPANSION` | `4.0` | `scripts/run_wave110_cuda_scaling.py`, `scripts/run_wave110_v6e1_ablations.py` | Default `stiefel_up` channel expansion ratio (`W111_CUDA_MLP_EXPANSION_DEFAULT = 4.0`) matching Wave 108–110 baselines (parameterized for `L1` sweeps) |
| `W111_SLOT2_SAVE_EVERY_TOKENS` | `250_000_000` | `configs/wave111_slot2_scaling_v5e1.json` | Periodic immutable milestone checkpoint cadence (`250M` tokens) for `V5E1_6l512_2p1b` Chinchilla trajectory tracking |

---

## 4. Testing & Verification Plan

1. **Plan Pre-Audit**:
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 131 --skip-pytest --json-out .cache/verify_plan131.json` (`overall_pass: true`).
2. **Unit & Integration Tests (`tests/test_wave110_diagnostics.py` + Wave 110 regression suite, `0` skips)**:
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -q tests/test_wave110_diagnostics.py tests/test_wave110_unit.py tests/test_wave110_cuda_model_and_optim.py tests/test_wave110_cuda_triton.py tests/test_wave108_contour_and_refit.py`
   - Covers all 4 checkpoint schema adapters (`wave106_a2_s2`, `wave109_a2_s2` final vs non-final, nested `wave110_su2_cayley` with stripped `mtp_unitary`, `wave110_cuda_a2_s2`), central FD-HVP quadratic accuracy + Hutchinson positivity, 0D–3D filter-normalization + `unbiased=False` zero-init scalar safety, and `StrictQuantumDispatchMode` via `compliance_g4_probe()`.
3. **Rule 1–9 Strict AST & Agent Compliance Gates**:
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict scripts/diagnose_wave110_loss_surface.py scripts/eval_wave110_cuda.py scripts/run_wave110_cuda_scaling.py scripts/run_wave110_v6e1_ablations.py tests/test_wave110_diagnostics.py`
   - `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py --files scripts/diagnose_wave110_loss_surface.py scripts/eval_wave110_cuda.py tests/test_wave110_diagnostics.py --json-out .cache/verify_compliance_w111.json`
4. **Live `RTX 5060 Ti` Diagnostics & Scaling Execution (`no --compile`)**:
   - Diagnostic sweep: `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/diagnose_wave110_loss_surface.py --checkpoints .cache/checkpoints/wave108/w108_c2_m1_6l512_ema_final.pt .cache/checkpoints/wave108/w108_c3_m2_12l512_ema_final.pt .cache/checkpoints/wave108/w108_c3_m3_8l768_ema_final.pt --hvp-batches 2 --hutchinson-probes 8 --power-iters 8 --json-out .cache/diagnostics/w108_loss_surface.json` (plus harvested `w110_{ctrl,u1,m1,e1}` checkpoints).
   - Roofline verification: `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave110_cuda_scaling.py --bench-local --num-layers 6 --d-c 512 --n-heads 8 --base-micro-batch 2 --bench-grad-accum 4 --bench-seq-len 2048 --json-out .cache/bench_6l512.json`
   - Local scaling run (`L_cuda_6l512_800m`) + Official `10.49M` certification via `scripts/eval_wave110_cuda.py`, followed by Chinchilla law refit via `scripts/refit_wave108_chinchilla_laws.py`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used**:
  - `scripts/monitor_colab_runs.py` (`:8765/api/snapshot` & `/api/report` single source of truth; zero competing `colab exec` status calls), `scripts/colab_multi_accel_dispatcher.py` (using `.cache/live_logs/.colab_cli.lock` and `--no-auto-stop`), `scripts/colab_fleet.py`, `scripts/inspect_model.py`, `scripts/overfit_probe.py`, `scripts/refit_wave108_chinchilla_laws.py`, `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts**:
  - `scripts/diagnose_wave110_loss_surface.py`: Unified Wave 108/109/110 `.pt` loader + FP32 central FD-HVP curvature, 1D loss-surface slice, & 9-group saliency CLI.
  - `scripts/eval_wave110_cuda.py`: Standalone Official `10,485,760`-token FineWeb Shard-0 + `Rep64K` CUDA certifier across Wave 108/109/110 JAX & CUDA checkpoints.
  - Extensions to `scripts/run_wave110_cuda_scaling.py` (`--save-milestones`, `--mlp-expansion`) and `scripts/run_wave110_v6e1_ablations.py` (`--save-every-tokens`, `--resume-ckpt`, `--mlp-expansion`).
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)**:
  1. `scripts/wave111_checkpoint_curator_and_sync.py`: Lock-safe (`.cache/live_logs/.colab_cli.lock`) post-run Colab checkpoint harvester & Google Drive mirror verifier that pulls completed `_ema_final.pt` / `_tok*M.pt` bundles before `colab_multi_accel_dispatcher.py` auto-stops an idle TPU VM.
  2. `scripts/wave111_chinchilla_diagnostics_correlator.py`: Joins `diagnose_wave110_loss_surface.py` JSON outputs (9-group Hutchinson trace, $\lambda_{\max}$, gradient SNR, noise sensitivity) with `refit_wave108_chinchilla_laws.py` fits to rank architectural levers (`L1`–`L4`) by curvature-to-saliency ratio.
  3. `scripts/wave111_live_gpu_tpu_timeline_planner.py`: Reads `:8765/api/snapshot` + local `nvidia-smi` telemetry to compute updated finish ETAs, remaining CU budgets, and non-disruptive re-queue manifests for `V5E1` + `RTX 5060 Ti` scheduling windows.

---

## 6. Execution Sync Notes (Rule 7 Constant Parity)

- **CUDA ↔ JAX Optimizer LR Parity Fix (`wave110_cuda_riemannian_muon.py` & `run_wave110_cuda_scaling.py`)**: Synchronized all CUDA optimizer constants to exact `Wave109JaxOptimConfig` / `wave103_optax_muon.py` parity (`W110_OPT_MUON_LR = 0.020`, `W110_OPT_ADAM_LR = 3.0e-4`, `W110_OPT_BETA_LR = 0.010`, `W110_OPT_ADAM_BETA1 = 0.80`, `W110_OPT_ADAM_PHASE_MULT = 200.0` → `0.060`, `W110_OPT_ADAM_HEAD_MULT = 25.0` → `0.0075`, `W110_OPT_ADAM_POVM_MULT = 60.0` → `0.018`, `W110_OPT_ADAM_SCALAR_MULT = 60.0` → `0.018`, `W110_OPT_REAL_MUON_MIN_DIM = 8`, and `--muon-lr 0.02`), eliminating the `200×` phase / `120×` POVM-scalar / `25×` head / `2×` Muon LR under-training gap on `w111_cuda_6l512_c1_800m`. Promoted `--emeans-refresh-tau 0.25` into `configs/wave111_local_5060ti.json` and `configs/wave111_slot2_scaling_v5e1.json` after `E1` beat `Ctrl` by `-0.0040` nats EMA (`-0.0050` raw) at `250M`.

## 7. Completed Overnight Results & Wave 111 Synthesis (`2026-12-07`)

### 7.1 Official `10,485,760`-Token FineWeb Shard-0 Certified Runs (`INT8_DELTA == 0.0` Everywhere)
| Run Key | Arch (`N_active`) | Tokens | Hardware | `Rep64K` EMA | Official `10.49M` (`T=2048`) | Official `Top-1` | Notes |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `w109_track_a_8l768_3p2b` | `8L×768` (`162.6M`) | `3.20B` | `V5E1` | `3.3056` | **`3.2852`** (`3.2971` raw) | **`38.56%`** | Continuous `P4` carry (`-0.0119`), **new all-time pure-quantum record** (pre-`C1`) |
| `w111_v5e1_6l768_c1_1p5b` | `6L×768 C1` (`134.3M`) | `1.50B` | `V5E1` | **`3.4730`** | **`3.4688`** (`PPL 32.10`) | **`36.16%`** | **#1 FLOP-optimal & smoothest landscape** (`lambda_max=453.1`); beats `8L×512 @ 1.50B` by `-0.0746` |
| `w111_v5e1_8l512_c1_1p5b` | `8L×512 C1` (`82.5M`) | `1.50B` | `V5E1` | `3.5454` | `3.5434` (`PPL 34.58`) | `35.45%` | Beats `6L×512 @ 2.10B` in `29%` fewer tokens & `0.91h` less wall-clock |
| `w111_v5e1_6l512_c1_2p1b` | `6L×512 C1` (`69.9M`) | `2.10B` | `V5E1` | `3.5461` | `3.5449` (`PPL 34.64`) | `35.38%` | Confirms `d_c=512` capacity floor & saturation roughness (`lambda_max=671.1`) |
| `w111_cuda_6l512_c1_800m` | `6L×512 C1` (`69.9M`) | `800M` | `RTX 5060 Ti` (`0 CU`) | `3.6543` | `3.6601` (`PPL 38.86`) | `34.42%` | Exact CUDA↔JAX parity after LR fix; `100M–800M` trajectory saved |
| `w110_u1_su2_unet_250m` | `8L×768 U1` (`164.0M`) | `250M` | `V5E1` | `3.7215` | `3.7160` (`-0.00494`) | `33.86%` | `SU(2)` Cayley U-Net (`43×` lower `skips_highways` OBD saliency vs additive) |
| `w110_e1_emeans_refresh_250m` | `8L×768 E1` (`164.0M`) | `250M` | `V5E1` | `3.7231` | `3.7164` (`-0.00453`) | `33.85%` | Mid-run `tau=0.25` spherical `e-means` refresh (`0` inference cost) |
| `w110_m1_t2_mtp_250m` | `8L×768 M1` (`164.0M`) | `250M` | `V5E1` | `3.7224` | `3.7175` (`-0.00342`) | `33.83%` | Train-only `t+2` MTP (`0` inference cost) |
| `w110_ctrl_w109_combo_250m` | `8L×768 Ctrl` (`164.0M`) | `250M` | `V5E1` | `3.7271` | `3.7209` (baseline) | `33.78%` | Wave 110 baseline control |

### 7.2 Refitted 20-Anchor Chinchilla Law (`scripts/refit_wave111_chinchilla_laws.py`)
- Fit (`n=20`, `100M–3.20B`, `69.9M–371.6M` active): `E = 3.0066, alpha = 1.4066, beta = 0.3484` (`R² = 0.98992, RMSE = 0.02525 nats`).
- **`6L×768` (`134.3M`) ranks #1 on total FLOPs (`8.36 EF` to `3.30` Rep64K) and 6.5h `V5E1` wall-clock (`3.478` pred vs `3.473` actual)**.
- **`8L×768 C1 @ 3.20B` projects `~3.272` Official `10.49M`** (with Wave 110 `C1` `-0.013` + Wave 109 continuous `P4` carry `-0.020`) in `~20.3h` on a single `V5E1`, comfortably clearing `3.280` inside one 24h Colab VM window.
- **`6L×1024` (`218.4M`) ranks #1 on `V5E1` wall-clock to `3.280` raw (`42.4h`, beating `12L×768`'s `47.2h` by `4.8h`)**.

### 7.3 FP32 Loss-Surface & Saliency Findings (`w111_loss_surface.json`, `w111_6l768_loss_surface.json`, `w111_cuda_trajectory_loss_surface.json`)
1. **`entangler` is dead weight across all 6 profiled models (`100M → 3.20B`)**: `g_rms <= 2.5e-7`, `OBD = 0.000`, `dCE(0.02) = 0.00000` — top Wave 112 candidate to prune for free MFU or re-parameterize.
2. **`SU(2)` Cayley U-Net calms `skips_highways` dramatically**: `w_rms` `8×` smaller (`2.17` vs `16.99`) and OBD saliency `43×` lower (`52.6` vs `2259.3`) than Wave 109 additive skips.
3. **Width (`d_c=768`) calms `compact_wy` curvature `3.8×` and eliminates saturation walls**: `6L×768 @ 1.50B` has the lowest `lambda_max` (`453.1`) and lowest `cos(v_max, g)` (`0.0140`) of any post-cooldown model (`24×` calmer than saturated `6L×512 @ 2.10B`'s `0.3330` and `attn_out_gate dCE(0.02) = +3.201`).
4. **Trajectory saddle-escape → sharpening (`100M → 2.10B`)**: `lambda_max` flips from `-544.2 → -105.2` (`100M–200M`) to `+231.3 → +306.4` (`400M–600M`), sharpens `2.6×` during WSD cooldown (`Tr(H): 1911 → 5025`), and hits canyon walls under `30×` overtraining (`2.10B`).
