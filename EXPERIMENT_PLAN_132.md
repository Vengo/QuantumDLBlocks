# EXPERIMENT_PLAN_132 — Wave 112: Bipartite Entangler Resurrection, Compact-WY Curvature Damping, Sub-`3.280` `8L×768 @ 3.20B`, & `6L×1024 @ 1.50B`

## 1. Motivation & Empirical Root-Cause Diagnosis (From Wave 111 FP32 Loss-Surface Audits)

Wave 111's FP32 Central FD-HVP loss-surface diagnostics ([w111_loss_surface.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w111_loss_surface.json), [w111_6l768_loss_surface.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w111_6l768_loss_surface.json), [w111_cuda_trajectory_loss_surface.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w111_cuda_trajectory_loss_surface.json)) uncovered **two exact architectural/optimization defects** across every Wave 103–111 model:

1. **Bipartite Entangler Double-Kill Bug (`g_rms ~ 2e-8`, `OBD = 0.000`, `dCE(0.02) = 0.00000` on 6/6 models)**:
   - **Norm Collapse (`22.6×`–`45.3×`)**: `h_ent = _complex_rms_norm_jax(x)` has unit RMS (`1.0`), so each `mat_dim × mat_dim` complex block has Frobenius norm $\sqrt{2}\cdot \text{mat\_dim}$ (`22.6` at `d_c=512,768`; `45.3` at `d_c=1024`). Inside `wave103_jax_ref_bipartite_32x32`, `inv_n = rsqrt(sum(re^2+im^2)+eps)` divides out the Frobenius norm to `1.0` and never restores it.
   - **Dead-Zone Gate Attractor at `gate_raw = 0`**: `u_a, u_b` start as random Haar unitaries, while `gate = g^2 / (1 + g^2)` starts at `g = 0.25`. Adam immediately drives `gate_raw` into `0.002–0.009` (`gate ≈ 4e-6`), where $\frac{d}{dg}\frac{g^2}{1+g^2} \to 0$ permanently freezes the entangler.
2. **Compact-WY Curvature Hotspot (`Mean Curv = 3.0e-3` at `d_c=512`, `8.0e-4` at `d_c=768` — `100×` higher than `attn_qkv`)**:
   - **No Pre-Norm**: `compact_wy` is the only sub-layer reading unnormalized `x` directly into `alpha_gate_proj` and `proj_k`.
   - **Optimizer Mis-Routing (`80×` Weight Blowup)**: `alpha_gate_proj.weight` (`shape = (h_wy, 2*d_c)`) matched `"gate" in low` in `_classify_w109_leaf`, routing it into `scalar` (`lr = 0.018`, `wd = 0.0`) instead of `real_muon` (`wd = 0.01`), blowing its RMS from `0.025` up to `1.96` (`max = 5.94`) and saturating `g^2/(1+g^2) -> 0.9999`.
   - **Unbounded Chunk-Amplified Phase `theta_wy`**: Sequential multiplication of `32` Householder reflections amplifies Hessian curvature by $O(c_{\text{sz}}^2)$, driving `theta_wy` to collapse to `0.0001–0.0004`.

Meanwhile, Wave 109–111 established two decisive scaling results ([wave111_chinchilla_refit.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/wave111_chinchilla_refit.json)):
- **`w109_track_a_8l768_3p2b`** hit **`3.2852` Official `10.49M`** (`PPL 26.71`, `Top-1 = 38.56%`) WITHOUT Wave 110's `C1 = U1+M1+E1` (`-0.0129` nats additive at `250M`), projecting **`8L×768 C1 @ 3.20B ≈ 3.272` Official `10.49M`** (first pure-quantum sub-`3.280` FineWeb record!) in `~20.3h` on `V5E1` (or `~6–7h` on `V6E1`).
- **`6L×768 C1 @ 1.50B`** hit **`3.4688` Official `10.49M`** (`PPL 32.10`, `Top-1 = 36.16%`) with the smoothest landscape in the suite (`lambda_max = 453.1`, `cos(v_max, g) = 0.0140`), and the 20-anchor Chinchilla refit ranks **`6L×1024` (`218.4M` active)** #1 on wall-clock to `3.280` raw (`42.4h` vs `12L×768`'s `47.2h`).

---

## 2. Hypotheses & 4-Arm `250M` Ablation Matrix (`8L×768 C1 = U1+M1+E1`)

All 4 arms share exact Wave 110 `C1` (`skip_mode="su2_cayley"`, `mtp_weight=0.20`, `emeans_refresh_tau=0.25`, `p2_p4`, `rope_base=4096.0`, `window_stages=0.0:128:3:1,0.35:256:3:1,0.70:512:1:1`, `250M` tokens, `0` data-peek Step 0, `100%` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`-free):

| Arm Key | `entangler_mode` | `wy_mode` | Hypothesis |
| :--- | :--- | :--- | :--- |
| **`w112_a0_ent_none_250m`** | `none` | `legacy` | **Pruned Control**: Removing dead entangler gives `+3–6%` MFU and establishes the clean `8L×768 C1` `250M` baseline (`~3.709` Rep64K / `~3.704` Off10M). |
| **`w112_a1_ent_inline_250m`** | `inline_unitary` | `legacy` | **H1 (Inline Near-Identity Unitary)**: Removing `inv_n` collapse + initializing `u_a, u_b = polar(I + eps*skew)`, `pswap_theta = 0`, `ctrl_phi = 0` and applying `x = U_bip(x)` directly delivers `O(1)` Step-0 gradients, exact norm preservation, and beats `a0_ent_none` on `Rep64K` & `Off10M`. |
| **`w112_a2_ent_cayley_250m`** | `su2_cayley` | `legacy` | **H2 (Norm-Restored + Per-Head `SU(2)` Cayley Mix)**: Restoring unit RMS per bipartite block (`rsqrt(mean(re^2+im^2)+eps)`) + mixing with `x` via exact rational `SU(2)` Cayley beamsplitter `(1-t^2)/(1+t^2)*x + (2t)/(1+t^2)*e^{ip}*U_bip(h_ent)` (`t_init = 0.05`, slope `2.0` at `t=0`) resurrects the entangler without dead-zone collapse and beats `a0_ent_none`. |
| **`w112_a3_wy_damped_250m`** | `none` | `damped` | **H3 (Compact-WY Curvature Damping)**: Adding `_complex_rms_norm_jax(x)` pre-norm, `1/sqrt(2*d_c)` gate scaling, bounded rational phase cap $\alpha_{\max} = 1/\sqrt{32} \approx 0.1768$, and routing `alpha_gate_proj.weight` to `real_muon` cuts `compact_wy` Hessian curvature by `>= 5×`, eliminates the `80×` weight blowup, and matches or beats `a0_ent_none`. |

**Promotion Gate**: After the 4-arm `250M` sweep + local Official `10.49M` & FP32 loss-surface audit (`RTX 5060 Ti`, `0 CU`), promote the winning `(entangler_mode, wy_mode)` into both flagship Wave 112 runs:
1. **`w112_flagship_8l768_3p2b`**: `8L×768` (`~162.6M` active), `3.20B` tokens → target **`< 3.280` Official `10.49M` FineWeb Shard-0**!
2. **`w112_frontier_6l1024_1p5b`**: `6L×1024` (`~218.4M` active, `n_heads=16`, `mat_dim=32`), `1.50B` tokens → anchor the wide-shallow `d_c=1024` Chinchilla frontier!

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Defined at top of `src/qdlblocks_jax/wave112_entangler_and_wy.py` and mirrored identically in `src/qdlblocks/models/wave112_cuda_quantum_gpt.py`:

| Constant | Value | Mathematical Rationale |
| :--- | :--- | :--- |
| `WAVE112_VALID_ENTANGLER_MODES` | `("none", "inline_unitary", "su2_cayley", "legacy")` | Flag-free enum strategy dispatch (Rule 3 & Rule 6). |
| `WAVE112_VALID_WY_MODES` | `("legacy", "damped")` | Flag-free strategy dispatch for Compact-WY curvature damping. |
| `WAVE112_ENT_NEAR_ID_EPS` | `0.02` | Skew-Hermitian perturbation scale before exact polar retraction `polar(I + eps*skew)` for `inline_unitary` Step-0 near-identity symmetry breaking. |
| `WAVE112_ENT_CAYLEY_NEAR_ID_EPS` | `0.05` | Near-identity unitary perturbation scale for `su2_cayley` bipartite blocks (`u_a, u_b`). |
| `WAVE112_ENT_SU2_T_INIT` | `0.05` | Initial rational Cayley mixing tangent (`s = 2t/(1+t^2) ≈ 0.10`, non-zero slope `2.0` at `t=0`, eliminates `g=0` dead zone). |
| `WAVE112_ENT_SU2_P_INIT` | `0.0` | Initial rational Cayley relative phase (`e^{i*0} = 1`). |
| `WAVE112_ENT_PSWAP_ZERO_INIT` | `0.0` | Exact Step-0 identity partial-SWAP angle for resurrected entangler modes. |
| `WAVE112_WY_CHUNK_SIZE` | `32` | Compact-WY sequential Householder chunk size `c_sz`. |
| `WAVE112_WY_ALPHA_MAX` | `1.0 / sqrt(32) ≈ 0.1767767` | Bounds cumulative random-walk unitary rotation across `32` sequential Householder gates to `O(1)` rad while damping per-step Hessian wrt `theta_wy` by `32×`. |
| `WAVE112_WY_DAMPED_THETA_INIT` | `0.25` | Initial bounded rational angle parameter `theta_wy` (`theta / sqrt(1 + theta^2) ≈ 0.243`, active gradient `0.91` at Step 0). |

---

## 4. Implementation & Verification Plan

1. **`src/qdlblocks_jax/wave112_entangler_and_wy.py`** (clean flag-free JAX module composing Wave 109/110 primitives; frozen Waves 95–110 untouched).
2. **`src/qdlblocks/models/wave112_cuda_quantum_gpt.py`** (exact PyTorch CUDA mirror for `eval_wave112_cuda.py`, `diagnose_wave110_loss_surface.py` parity, and JAX↔PyTorch verification).
3. **`scripts/run_wave112_ablations.py`** (unified JAX `V6E1`/`V5E1` runner supporting all 4 ablation modes + flagship `8L×768 @ 3.20B` & `6L×1024 @ 1.50B`).
4. **`configs/wave112_ablations_v6e1.json`**, **`configs/wave112_ablations_v5e1.json`**, and **`configs/wave112_flagship_runs.json`**.
5. **`tests/test_wave112_unit.py`**: unit-test norm preservation, Step-0 non-zero entangler gradients, Compact-WY phase cap + `real_muon` routing + curvature reduction, JAX↔PyTorch checkpoint parity (`< 1e-4` FP32, `INT8_DELTA == 0.0`), zero forbidden ops, and strict AST compliance.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**:
  - `scripts/colab_multi_accel_dispatcher.py` & `scripts/colab_fleet.py` (declarative code sync, launch, harvest, model cards).
  - `scripts/ast_signature_and_length_linter.py` & `scripts/verify_agent_compliance.py` (Rules 1–9 static verification).
  - `scripts/eval_wave110_cuda.py` / `scripts/diagnose_wave110_loss_surface.py` (Official `10.49M` FineWeb Shard-0 & FP32 Central FD-HVP audits).
  - `scripts/refit_wave111_chinchilla_laws.py` & `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**:
  - `scripts/run_wave112_ablations.py` (Wave 112 unified TPU runner with `--entangler-mode` and `--wy-mode`).
  - `scripts/eval_wave112_cuda.py` (extends Official `10.49M` + FP32 loss-surface loader cleanly for Wave 112 checkpoints without mutating frozen Wave 110 scripts).
- **`Nice-to-Have` Scripts (Surfaced to User at Launch)**:
  1. `scripts/provision_tpu_with_fallback.py`: Declarative TPU provisioner that tries `V6E1` with a configurable timeout (e.g. `150s`), cleans up stalled attempts, and automatically falls back to `V5E1` / `G4` without manual retry loops.
  2. `scripts/compare_loss_surface_deltas.py`: Side-by-side markdown diff of two FP32 loss-surface JSON reports (`before` vs `after` an ablation like `a0_ent_none` vs `a1_ent_inline` / `a3_wy_damped`), automatically highlighting curvature/OBD/gradient changes per parameter group.

---

## 6. Certified `250M`-Token Ablation Results & FP32 Loss-Surface Proof (`8L×768 C1`, `2× V5E1`)

All 4 ablation arms completed cleanly (`0` NaN skips, `INT8_DELTA == 0.00e+00`, exact JAX↔CUDA parity within `<0.0001` nats) and were certified on **Official `10,485,760`-token FineWeb Shard-0** + **FP32 Central FD-HVP Loss-Surface Diagnostics** on local `RTX 5060 Ti` (`0 CU`):

| Arm (`run_key`) | `entangler_mode` | `wy_mode` | `Rep64K` EMA | **Official `10.49M` CE** (`PPL`, `Top-1`) | Delta vs `A0` | Global `Tr(H)` | Global `lambda_max` | `cos(v_max, g)` | Key Mechanism Metric | Speed (`V5E1`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`A3`** (`w112_a3_wy_damped_250m`) | `none` | **`damped`** | **`3.7124`** | **`3.708048`** (`40.77`, `33.97%`) | **`-0.00931`** | **`1655.7`** (`-51.9%`) | **`10.5`** (**`32.4×` lower!**) | `0.2246` | `compact_wy` curv `7.18e-4 → -9.50e-7` (`756×` drop), `w_rms 0.105 → 0.026` | `43.9k tok/s` |
| **`A2`** (`w112_a2_ent_cayley_250m`) | **`su2_cayley`** | `legacy` | `3.7184` | **`3.714316`** (`41.03`, `33.91%`) | **`-0.00304`** | **`2427.1`** (`-29.5%`) | `288.8` (`-15.1%`) | **`0.0394`** (`7.1×` lower) | `entangler` `g_rms = 1.41e-4` (**`~7,000×` resurrected**), `OBD = 0.532` | `40.3k tok/s` |
| **`A0`** (`w112_a0_ent_none_250m`) | `none` | `legacy` | `3.7221` | `3.717358` (`41.16`, `33.86%`) | `0.00000` | `3441.8` | `340.0` | `0.2806` | `compact_wy` legacy hotspot `7.18e-4` (`46×` above MLP) | `44.9k tok/s` |
| **`A1`** (`w112_a1_ent_inline_250m`) | `inline_unitary` | `legacy` | `3.7379` | `3.734526` (`41.87`, `33.67%`) | `+0.01717` | `4119.7` (`+19.7%`) | `473.9` (`+39.4%`) | `0.3026` | `entangler` un-gated curv spike `2.06e-3` (`13.3×` sharper than `A2`) | `41.5k tok/s` |

### Key Conclusions
1. **Compact-WY Damping (`wy_mode=damped`, `A3`) Eliminated the `32.4×` Global Curvature Wall**: Promoting `alpha_gate_proj.weight` out of `60×` zero-WD `scalar` Adam into `real_muon`, pre-normalizing input `x`, scaling by `1/sqrt(2*d_c)`, and rationally capping phase rotation at $\alpha_{\max} = 1/\sqrt{32}$ dropped global `lambda_max` from **`340.0 → 10.5` (`32.4×` lower)**, cut global `Tr(H)` by **`-51.9%`**, boosted `readout_root` SNR `+67%` (`0.291 → 0.487`), and set a **new all-time `250M`-token `8L×768` pure-quantum record of `3.708048` Official `10.49M`** (`-0.00931` vs `A0`, `-0.01285` vs Wave 110 Control `3.7209`).
2. **Unit-RMS + `SU(2)` Cayley Beamsplitter Entangler (`entangler_mode=su2_cayley`, `A2`) Resurrected Entanglement**: Restoring unit RMS (fixing Wave 103's `22.6×`–`45.3×` `sum`-vs-`mean` norm collapse) and gating with a zero-initialized per-head `SU(2)` Cayley beamsplitter resurrected entangler gradients `~7,000×` (`g_rms: ~2e-8 → 1.41e-4`, `OBD: 0.000 → 0.532`), lowered global `Tr(H)` by `-29.5%`, improved `cos(v_max, g)` `7.1×` (`0.2806 → 0.0394`), and improved Official `10.49M` by **`-0.00304` nats** (`3.714316`). Un-gated `inline_unitary` (`A1`) spiked entangler curvature `13.3×` and regressed `+0.01717` nats.
3. **Promoted Flagship Configuration (`--entangler-mode su2_cayley --wy-mode damped`)**: Launched simultaneously on `2× V5E1` TPUs (`01:30Z`–`01:37Z`):
   - **`w112_flagship_8l768_3p2b`** (`tpu_w112_flagship_8l768`, fresh `24h` V5E1): `8L×768` (`162.6M` active), `3.20B` tokens (`1.50B` milestone certified below), `40.8k tok/s` (targeting sub-`3.280` Official `10.49M`).
   - **`w112_frontier_6l1024_1p5b`** (`tpu_w112_v5e1_slot2`, terminated immediately upon completion at `14:57Z`): `6L×1024` (`218.4M` active, exact `1×(32×32)` bipartite), `1.50B` tokens — **COMPLETED & CERTIFIED**!

---

## 7. Certified Flagship & Milestone Results (`su2_cayley + wy_damped`)

| Run / Milestone | Arch (`Active`) | Tokens | Eval State | **Official `10.49M` CE** (`PPL`, `Top-1`) | `INT8_DELTA` | Global `Tr(H)` | **`lambda_max`** | `cos(v_max, g)` | `entangler` `OBD` |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w112_frontier_6l1024_1p5b` (FINAL)** | `6L×1024` (`218.4M`) | **`1.50B`** | Cooled, `W=512:1:1` | **`3.398137`** (**`29.91`**, `36.90%`) | `0.00e+00` | `2419.9` | **`10.3`** (`44×` vs W111) | **`0.0178`** | **`1.000`** |
| `w112_frontier_6l1024_1p5b` (`800M` ms) | `6L×1024` (`218.4M`) | `0.80B` | Mid-LR `1.0`, `W=256` | `3.597366` (`36.50`, `34.79%`) | `0.00e+00` | `526.9` | **`6.3`** | `0.1702` | `0.292` |
| `w112_flagship_8l768_3p2b` (`1.50B` ms) | `8L×768` (`162.6M`) | `1.50B` | Mid-LR `1.0`, `W=256` | `3.573362` (`35.64`, `34.96%`) | `0.00e+00` | `811.0` | **`4.8`** | `0.3167` | **`1.100`** |
| **`w112_flagship_8l768_3p2b` (FINAL)** | `8L×768` (`162.6M`) | **`3.20B`** | Cooled, `W=512:1:1` | **`3.350063`** (`28.50`, `37.42%`) | `0.00e+00` | `2074.9` | **`10.3`** (`44×` vs W111) | **`0.0194`** | **`3.372`** (`3.1×` QKV!) |

### Flagship Diagnostic Finding (Wave 113 Priority Fix: `--muon-lr 0.01` + MTP Cooldown Decay)
- **`6L×1024 @ 1.50B` (`w112_frontier_6l1024_1p5b`)** set a **new `1.50B`-token pure-quantum record** of **`3.398137` Official `10.49M` (`PPL 29.91`, `Top-1 = 36.90%`, `INT8_DELTA = 0.00e+00`)**, crushing `6L×768 C1 @ 1.50B` (`3.4688`) by **`-0.0707` nats** with `lambda_max = 10.3` (`44×` smoother than Wave 111) and `cos(v_max, g) = 0.0178`.
- **`8L×768 @ 3.20B` (`w112_flagship_8l768_3p2b`)** achieved ultra-smooth convergence (`lambda_max = 10.3`, `cos(v_max, g) = 0.0194`) and proved the resurrected `su2_cayley` entangler keeps scaling up (`OBD Sal = 3.372`, `3.1×` higher than `attn_qkv`'s `1.096`), **but finished at `3.3501` Official `10.49M` (`3.3511` Rep64K) — `+0.0455` behind `w109_track_a_8l768_3p2b` (`3.3056` Rep64K / `3.2971` raw / `3.2852` P4 carry)**.
- **Root Cause Identified**: `run_wave112_ablations.py` instantiated `Wave109JaxOptimConfig()` with default `muon_lr = 0.02` (`2×` higher than `w109_track_a_8l768_3p2b`'s explicit `--muon-lr 0.01`) AND kept `mtp_weight = 0.20` active all the way through WSD cooldown (`tau = 0.80 -> 1.00`). On `3.20B` (`52,980` steps, `~20` tok/param), the `2×` Muon LR caused `readout_fine` `w_rms` to bloat `2.1×` (`2.175` vs `1.034` on `6L×1024 @ 1.50B`) and `attn_out_gate` `dCE(0.02)` to spike to `+2.483`, keeping raw plateau CE `+0.08` hot (`3.622` vs `3.543` at `2.40B`) despite `1.50B EMA` (`3.574`) beating `w109` (`~3.612`) by `-0.038`.
- **24-Anchor Chinchilla Refit** ([wave112_chinchilla_refit.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/wave112_chinchilla_refit.json)): `E = 3.0357`, `alpha = 1.5457`, `beta = 0.3619` (`R² = 0.99060`, `RMSE = 0.02436`). **`6L×1024`** beat its Chinchilla prediction (`3.4048` vs `3.4093`) while beating `12L×768` on both speed (`31.7k` vs `30.8k tok/s`) and FLOPs (`2.187` vs `2.419 GF/tok`).
- **Wave 113 Recommended Next Step**: Expose `--muon-lr` (set `0.01` for `>= 2.5B` runs) + linear `mtp_weight` decay (`0.20 -> 0.0` during WSD cooldown) in `run_wave112_ablations.py`, then run **`6L×1024 @ 3.20B` (`su2_cayley + wy_damped`)** and/or **`8L×768 @ 3.20B` (`--muon-lr 0.01`)** to smash well below `3.280` Official `10.49M`.

---

## 8. Wave 113 Follow-Up Implementation (`--muon-lr`, Linear MTP Cooldown Decay, & Clean Val Chart Logging)
- **Named Constants Synchronized (Rule 7)** in `scripts/run_wave112_ablations.py`:
  - `WAVE112_DEFAULT_MUON_LR = 0.01` (matching `w109_track_a_8l768_3p2b`), `WAVE112_DEFAULT_ADAM_LR = 0.0003`, `WAVE112_DEFAULT_MUON_WD = 0.01`, `WAVE112_DEFAULT_WSD_COOLDOWN_FRAC = 0.20`, `WAVE112_DEFAULT_MTP_DECAY_MODE = "linear_cooldown"` (`("linear_cooldown", "constant")`).
- **Zero-Recompile Dynamic MTP Cooldown Decay**: `compute_wave112_mtp_weight(...)` linearly decays `mtp_weight: base -> 0.0` over `tau in [1 - wsd_cooldown_frac, 1.0]`, passed dynamically as `step_scalars = [beta_m, mtp_eff]` into `make_wave112_jax_train_step` (`mtp_weight_override` in `wave112_forward_loss_from_hoisted`, zero XLA recompiles).
- **Mid-Run V-Dip Chart Fix**: Mid-run milestone EMA evaluations (`eval_scope: "rep64k_ema_milestone"`) are no longer emitted into the raw-weights `logger.log_eval` series (still printed to stdout and recorded in `milestone_records`), keeping the live Val CE chart cleanly on raw weights during training and final EMA at completion.
- **Wave 113 Flagship Manifests**:
  - `configs/wave113_flagship_6l1024_3p2b_slot1.json` (+ `configs/wave113_flagship_6l1024_3p2b_slot1_r2.json` for clean `2.40B → 3.20B` 24h VM handoff): `w113_flagship_6l1024_3p2b` (`6L×1024`, `3.20B`, `su2_cayley + wy_damped`, `--muon-lr 0.01`, `--mtp-decay-mode linear_cooldown`, milestones `1.50B, 2.40B`, resume-protected).
  - `configs/wave113_flagship_8l768_3p2b_slot2.json`: `w113_flagship_8l768_3p2b` (`8L×768`, `3.20B`, `su2_cayley + wy_damped`, `--muon-lr 0.01`, `--mtp-decay-mode linear_cooldown`, milestone `1.50B`, resume-protected).

---

## 9. Certified Wave 113 `3.20B` Flagship Results (`--muon-lr 0.01` + Linear MTP Cooldown Decay)

Both Wave 113 `3.20B` flagships completed cleanly with **`0` NaN skips**, **`INT8_DELTA == 0.00e+00`**, strict zero-data-peek Step-0 legality, and `100%` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`-free pure-quantum dynamics. All checkpoints were certified locally on `RTX 5060 Ti` (`0 CU`) on **Official `10,485,760`-token FineWeb Shard-0** (non-overlapping `T=2048` chunks) and **FP32 Central FD-HVP Loss-Surface Diagnostics**:

| Run / Milestone | Arch (`Active`) | Tokens | Eval State | `Rep64K` EMA | **Official `10.49M` CE** (`PPL`, `Top-1`) | `INT8_DELTA` | Global `Tr(H)` | **`lambda_max`** | `cos(v_max, g)` | `attn_out_gate` `dCE(0.02)` |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w113_flagship_6l1024_3p2b` (FINAL)** | `6L×1024` (`218.4M`) | **`3.20B`** | Cooled, `W=512:1:1` (raw) | **`3.2531`** | **`3.246805`** (**`25.71`**, **`38.59%`**) | `0.00e+00` | `5834.2` | **`21.1`** | `0.0380` | **`+0.3147`** |
| **`w113_flagship_6l1024_3p2b` (`P4` Carry)** | `6L×1024` (`218.4M`) | **`3.20B`** | Cooled, `carry_kv_wy/continuous` | `3.2531` | **`3.236581`** (**`25.45`**, **`38.78%`**) | `0.00e+00` | `5834.2` | **`21.1`** | `0.0380` | **`+0.3147`** |
| `w113_flagship_6l1024_3p2b` (`2.40B` ms) | `6L×1024` (`218.4M`) | `2.40B` | Mid-LR `1.0`, `W=512` | `3.3751` | `3.372704` (`29.16`, `37.18%`) | `0.00e+00` | — | — | — | — |
| `w113_flagship_6l1024_3p2b` (`1.50B` ms) | `6L×1024` (`218.4M`) | `1.50B` | Mid-LR `1.0`, `W=256` | `3.4316` | `3.430338` (`30.89`, `36.60%`) | `0.00e+00` | `1243.4` | **`11.2`** | **`0.0095`** | `+0.1720` |
| **`w113_flagship_8l768_3p2b` (FINAL)** | `8L×768` (`162.6M`) | **`3.20B`** | Cooled, `W=512:1:1` (raw) | **`3.2918`** | **`3.285715`** (**`26.73`**, **`38.22%`**) | `0.00e+00` | `3994.7` | **`17.6`** | **`0.0134`** | `+0.7457` |
| **`w113_flagship_8l768_3p2b` (`P4` Carry)** | `8L×768` (`162.6M`) | **`3.20B`** | Cooled, `carry_kv_wy/continuous` | `3.2918` | **`3.255511`** (**`25.93`**, **`38.58%`**) | `0.00e+00` | `3994.7` | **`17.6`** | **`0.0134`** | `+0.7457` |
| `w113_flagship_8l768_3p2b` (`1.50B` ms) | `8L×768` (`162.6M`) | `1.50B` | Mid-LR `1.0`, `W=256` | `3.4754` | `3.473343` (`32.24`, `36.18%`) | `0.00e+00` | `848.8` | **`9.4`** | `0.0207` | `+0.1390` |

### Key Wave 113 Takeaways
1. **First Pure-Quantum Model to Shatter `3.280` Official `10.49M` FineWeb Shard-0 on Strict Non-Overlapping Chunks**:
   - **`w113_flagship_6l1024_3p2b`** (`6L×1024`, `218.4M` active) certified **`3.246805` Official `10.49M` (`PPL 25.71`, `Top-1 = 38.59%`, `INT8_DELTA = 0.00e+00`)**, beating the `3.280` Modded-NanoGPT speedrun benchmark by **`-0.0332` nats** without needing overlapping `P4` carry, beating Wave 113 `8L×768` (`3.285715`) by **`-0.0389` nats**, and beating our prior all-time `w109_track_a_8l768_3p2b` (`3.2971` raw / `3.2852` P4 carry) by **`-0.0503` nats raw** (`-0.0384` even vs `w109` P4 carry).
   - Clean 24h VM handoff at `2.40B` (`step=46876`, `2,435.2 MB` chunked `.resume.pt` uploaded to fresh `V5E1` `tpu_w113_slot1_6l1024_r2`) completed `2.40B → 3.20B` seamlessly (`0` NaN steps, `iso_ema_final max_iso_err = 0.002756`, stitched full `0 → 3.20B` log in `.cache/live_logs/w113_flagship_6l1024_3p2b.log`).
2. **`--muon-lr 0.01` + Linear MTP Cooldown Decay Confirmed (`-0.06435` Nats on `8L×768`)**:
   - **`w113_flagship_8l768_3p2b`** certified **`3.285715` Official `10.49M` (`PPL 26.73`, `Top-1 = 38.22%`, `INT8_DELTA = 0.00e+00`)**, beating Wave 112 `8L×768` (`3.350063`, `muon_lr=0.02`, constant `mtp=0.20`) by **`-0.06435` nats** and beating `w109_track_a_8l768_3p2b` (`3.2971` raw) by **`-0.0114` nats**.
   - Both final FP32 loss-surface audits ([w113_6l1024_3p2b_loss_surface.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w113_6l1024_3p2b_loss_surface.json), [w113_8l768_3p2b_loss_surface.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w113_8l768_3p2b_loss_surface.json)) confirm `compact_wy` curvature completely eliminated (`Mean Curv = -3.30e-7` / `-1.20e-7`), global `lambda_max = 21.1` / `17.6` (`21×`–`25×` smoother than Wave 111), and `attn_out_gate` `dCE(0.02)` cut `3.3×`–`7.9×` vs Wave 112 (`+0.3147` on `6L×1024`, `+0.7457` on `8L×768` vs `+2.483`).
3. **26-Anchor Chinchilla Refit** ([wave113_chinchilla_refit.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/wave113_chinchilla_refit.json)):
   - `E = 2.9524`, `alpha = 1.4439`, `beta = 0.3339` (`R² = 0.98950`, `RMSE = 0.02754`). Both Wave 113 flagships **outperformed the legacy-anchored Chinchilla curve by `-0.032` nats (`8L×768`) to `-0.050` nats (`6L×1024`)**, shifting the pure-quantum Pareto frontier decisively downward (`E: 3.0357 → 2.9524`).





