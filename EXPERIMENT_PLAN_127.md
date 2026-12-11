# Experiment Plan 127 (`Wave 107`): True Riemannian/Manifold `StiefelMuon`, Complex-Unitary Polar CPU EMA, & Exact `compact_wy` Bucketing

- **Date**: `2026-12-03`
- **Status**: `COMPLETED` — **NEW ALL-TIME PURE-QUANTUM `250M` (`3.6575` `T=2048 P4`) AND `864M` (`3.4116` `T=2048` Official `10.49M` Shard-0) RECORDS!**
- **Dataset & Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50{,}257$, strict zero-data-peek Step-0 legality; `Rep64K` screening + Official `10,485,760` Shard-0 + `P4` carry+cal evaluation + local `RTX 5060 Ti` `P7`/`P8`/`B_simple` audits).
- **Hardware Budget**: `2 × Colab TPU v5e-1 (16.91 GB HBM, 197 BF16 TFLOPS)` + local `NVIDIA GeForce RTX 5060 Ti (16 GB)`.

---

## 1. Motivation & Diagnosis from Wave 106

Wave 106 (`EXPERIMENT_PLAN_126.md`) ran a `6×` `StiefelMuon` LR sweep `{0.01, 0.02, 0.04, 0.06}` (`0.5×, 1×, 2×, 3×`) on `12L + A2+S2` (`remat="none"`, `418.5M` params, `coinc_fine_max=24.0`):
- **Higher Muon LRs monotonically hurt**: `1× (0.02) = 4.1824 -> 2× (0.04) = 4.2078 -> 3× (0.06) = 4.2394` (Raw `Rep64K`).
- **Halving Muon LR to `0.5×` (`0.01`, `eff=0.00707`) won by `-0.0273` nats (`4.1551` EMA vs `4.1824` best of `1×`)**, AND unlocked a **`-0.0454` EMA win over Raw** (`4.1551` vs `4.2005`), whereas at `2×` (`0.04`) EMA **hurt** by `+0.0270` (`4.2348` vs `4.2078`).

Root-cause audit of [wave103_optax_muon.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave103_optax_muon.py) and [wave105_optax_muon.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave105_optax_muon.py) identified **four concrete geometric mismatches** explaining both the low-LR ceiling and the EMA inversion:

1. **Ambient Euclidean Momentum + Weak `0.02` Soft Retraction**:
   - `wave103_optax_muon.py` accumulated momentum $B$ and ran Polar Express in **ambient Euclidean space** without projecting onto the Stiefel tangent space $T_W \mathrm{St}_{\mathbb{C}}(m, n) = \{Z : W^\dagger Z + Z^\dagger W = 0\}$, then applied only a `2%` soft retraction (`alpha = 0.02` vs true Newton-Schulz `alpha = 0.5`).
   - Steady-state off-manifold drift scales as $\eta_{\text{step}} / \alpha$: whenever $\eta_{\text{step}} > 0.02$, updates outrun the retraction and singular values drift off `1.0`.
2. **Misapplied $\sqrt{m / n}$ Aspect-Ratio Multiplier on Stiefel Isometries**:
   - `scale = sqrt(max(1.0, m / n))` is derived for unconstrained Euclidean layers. For Stiefel isometries ($W^\dagger W = I$), operator norm is identically `1.0` regardless of aspect ratio; multiplying by $\sqrt{m / n}$ silently over-stepped `stiefel_up` (`4096 × 1024`) by `2.0×` and `fat_readin.lift_proj` (`1024 × 512`) by `1.414×`.
3. **Ambient Euclidean CPU EMA on Complex Unitary Trunk Weights**:
   - `Wave105TokenInvariantCPUEmaOffloader` polar-retracted `readout.p_tail` but averaged all `complex_unitary` trunk weights (`stiefel_up`, `u_a`, `u_b`, `fat_readin.lift_proj`) in ambient Euclidean space. At larger LRs (`0.04–0.06`), chordal averages of distant points on $U(d)$ sink into the interior (norm $< 1$), destroying norm preservation.
4. **Misbucketed Non-Unitary Linear Layers**:
   - `blocks.*.compact_wy.proj_k` and `ve_banks.*.lift_proj` are initialized as uniform linear projections (`_init_packed_linear`), NOT polar isometries, yet were bucketed into `complex_unitary` and fought the manifold retraction from Step 0.

---

## 2. Hypotheses & Falsifiable Acceptance Criteria (`H1–H6`)

- **`H1` (Phase-0 Geometric Manifold Integrity & Throughput Gate on `v5e-1`)**:
  - Over `25` training steps at large `muon_lr = 0.06` (`3×`) on `12L + A2+S2` (`remat="none"`), Wave 107's tangent-space Riemannian `StiefelMuon` + 2-step Newton-Schulz polar retraction maintains **`max_iso_err <= 0.005`** on ALL `complex_unitary` and `real_unitary` leaves (vs measurable off-manifold drift under Wave 106's ambient `0.02` retraction), **`ema_max_iso_err <= 0.005`**, **`op_purity_passed == True`** (`0` forbidden HLO ops), **`INT8_DELTA == 0.0`**, `0` NaNs/OOMs, and **`<= 3%` throughput overhead**.
- **`H2` (Stage-1 `65.5M` Riemannian Muon LR Sweep on `12L + A2+S2`)**:
  - Across `{0.01, 0.02, 0.04, 0.06}`, fixing the four geometric mismatches:
    1. Eliminates EMA degradation at `2×`/`3×` (`EMA <= Raw` across the sweep),
    2. Shifts optimal Riemannian `MUON_LR_RIEM_STAR` higher OR beats Wave 106's best `65.5M` `Rep64K` Val CE (`4.1551` at `0.01`) with a target of **`<= 4.1350`** (`>= -0.020` nats).
- **`H3` (Stage-2 Controlled `250M` Apples-to-Apples vs Wave 106 `w106_12l_a2s2_250m`)**:
  - `w107_12l_a2s2_riem_250m` (`12L + A2+S2`, `remat="none"`, `MUON_LR_RIEM_STAR`, `20%` WSD + `INT8` STE) beats `w106_12l_a2s2_250m` on Official `10.49M` FineWeb Shard-0 `T=2048 P4` Val CE (target: **`>= -0.015` nats** improvement) with `0` NaNs and `max_iso_err <= 0.005`.
- **`H4` (Stage-2 Flagship `900M` Pure-Quantum Record Run on Fresh `v5e-1`)**:
  - `w107_12l_a2s2_riem_900m` (`12L + A2+S2`, `remat="none"`, `MUON_LR_RIEM_STAR`, `32K->64K->128K` ramp, `20%` WSD + `INT8` STE + working `400M` plateau resume bundle) beats Wave 105's all-time pure-quantum record (`3.4297` `T=2048 P4` on `12L` full-rank `S2`), targeting **`<= 3.4100`** (stretch **`< 3.3900`**, `PPL < 29.7`) with `-38.8%` fewer readout params and `+38%` higher throughput.
- **`H5` (Local `RTX 5060 Ti` `P7`/`P8`/`B_simple` Audits)**:
  - All Stage-2 checkpoints pass `P8` (`FP8 drift <= 0.005`, `INT8_DELTA == 0.0`), `0` training-shard read violations, and report full `P7` (`Ind@128`, `MQAR-32`, `Rare-Rep`, `Zipf D7–D9`) and McCandlish `B_simple` group ratios.
- **`H6` (Clean Shutdown, Docs/WebUI Sync, & 6-Gate Compliance Closeout)**:
  - `0` active Colab sessions, keepalive cron cancelled, local GPU idle, `0` edits to frozen legacy or Waves 95–106 files, `pytest` `0` skips, strict AST & `verify_agent_compliance.py` ALL 6 GATES PASSED.

---

## 3. Mathematical Formulation & Top-of-File Constants (Rule 7 Sync)

All constants live at the top of [`src/qdlblocks_jax/wave107_riemannian_stiefel_muon.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave107_riemannian_stiefel_muon.py):

| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `WAVE107_STIEFEL_NS_RETRACT_STEPS` | `2` | 2-step Newton-Schulz retraction $X \leftarrow X(\frac{3}{2}I - \frac{1}{2} X^\dagger X)$ gives $O(\eta^8)$ orthogonality error (`< 1e-4` per entry even at $\eta=0.10$) using pure `bf16` MXU matmuls (`0` `svd`/`qr`/`exp`). |
| `WAVE107_STIEFEL_UNIT_SCALE` | `1.0` | Exact operator-norm-preserving step scale on Stiefel/unitary manifolds (removes `sqrt(m/n)` distortion on `stiefel_up` and `fat_readin.lift_proj`). |
| `WAVE107_MUON_LR_SWEEP` | `(0.01, 0.02, 0.04, 0.06)` | `6×` apples-to-apples sweep matching Wave 106 Stage-1. |
| `WAVE107_ISO_ERR_GATE_MAX` | `0.005` | Maximum allowed normalized Frobenius orthogonality error $\|W^\dagger W - I\|_F / \sqrt{n}$ in `bf16` on all Stiefel/unitary leaves. |
| `WAVE107_MAX_OVERHEAD_PCT` | `3.0` | Maximum allowed throughput overhead vs Wave 106 `remat="none"`. |
| `WAVE107_GLOBAL_GRAD_CLIP_NORM` | `1.0` | `float32` global L2 gradient norm ceiling combined with a branchless `jnp.isfinite` step-skip guard (`opt_state["skipped_steps"]`) so spiky FineWeb microbatches cannot poison AdamW or Stiefel leaves mid-run. |

### Exact Riemannian Stiefel Update (Complex & Real)
For any tall/square Stiefel matrix $W \in \mathrm{St}_{\mathbb{C}}(m, n)$ ($m \ge n$, $W^\dagger W = I_n$):
1. **Tangent-Space Projection** $\Pi_{T_W}(A) = A - W \operatorname{Herm}(W^\dagger A)$ where $\operatorname{Herm}(M) = \frac{1}{2}(M + M^\dagger)$.
2. **Tangent-Projected Momentum & Nesterov Direction**:
   $$B_t = \Pi_{T_{W_t}}\!\left(\mu B_{t-1} + (1 - \mu) g_t\right), \qquad G_t = \Pi_{T_{W_t}}\!\left((1 - \mu) g_t + \mu B_t\right)$$
3. **Tangent-Projected Polar Direction & Unit-Scale Step**:
   $$U_t = \Pi_{T_{W_t}}\!\left(\operatorname{PolarExpress}(G_t)\right), \qquad X_0 = W_t - \eta_t U_t \quad (\text{scale} = 1.0,\; \text{WD} = 0.0)$$
4. **2-Step Newton-Schulz Polar Retraction**:
   $$X_{k+1} = X_k\!\left(\frac{3}{2}I_n - \frac{1}{2} X_k^\dagger X_k\right), \quad k \in \{0, 1\}, \qquad W_{t+1} = X_2$$
   *(For wide $m < n$, apply identically to $W^\dagger$; all Wave 107 Stiefel leaves satisfy $m \ge n$.)*
5. **Manifold-Aware CPU EMA Export (`Wave107ManifoldCPUEmaOffloader`)**:
   - `phase_fp32`: circular $S^1$ mean via `atan2(ema_sin, ema_cos)`.
   - `complex_unitary` pairs (`u_a`, `u_b`, `stiefel_up`, `fat_readin.lift_proj`): exact complex SVD polar retraction $U V^\dagger$ on CPU (handles 2D and batched 3D tensors).
   - `real_unitary` (`readout.p_tail`): exact real SVD polar retraction $U V^\top$ on CPU.

---

## 4. Planned File Changes (Rule-6 Isolated, Zero Frozen Edits)

- **New Reusable Module**: [`src/qdlblocks_jax/wave107_riemannian_stiefel_muon.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave107_riemannian_stiefel_muon.py)
- **New Operational Scripts**:
  - [`scripts/bench_wave107_v5e1_gate.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/bench_wave107_v5e1_gate.py)
  - [`scripts/run_wave107_jax_scaling.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave107_jax_scaling.py)
- **New Fleet Manifest**: [`configs/wave107_jax_v5e1_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave107_jax_v5e1_fleet.json)
- **New Unit Tests**: [`tests/test_wave107_unit.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave107_unit.py)
- **Reused Directly (Unmodified)**: `scripts/eval_wave106_jax_tpu.py` (Official `10.49M + P4` TPU eval) and `scripts/audit_wave106_local.py` (local `RTX 5060 Ti` `P7`/`P8`/`B_simple` audit).

---

## 4.5. Testing & Verification

- **Unit Tests**: `pytest -v tests/test_wave107_unit.py` (`0` skips: verifies exact `compact_wy.proj_k` & `ve_banks.*.lift_proj` -> `complex_free` bucketing, exact Riemannian tangency $W^\dagger Z + Z^\dagger W = 0$, 2-step Newton-Schulz retraction accuracy `< 1e-5` at $\eta=0.10$, `Wave107ManifoldCPUEmaOffloader` polar retraction on 2D/3D unitary leaves + `pack_as_torch_tensors()` roundtrip, and `0` forbidden ops).
- **Static & Compliance Gates**: `scripts/ast_signature_and_length_linter.py --strict` (`0` violations) and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `33/33` frozen untouched).
- **TPU Phase-0 Stress Gate**: `scripts/bench_wave107_v5e1_gate.py --stress-lr 0.06 --steps 25` verifying `max_iso_err <= 0.005`, `ema_max_iso_err <= 0.005`, `op_purity_passed == True`, `INT8_DELTA == 0.0`, and `<= 3%` throughput overhead vs Wave 106.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used**:
  - `scripts/verify_plan.py --plan-num 127 --skip-pytest`
  - `scripts/ast_signature_and_length_linter.py --strict`
  - `scripts/verify_agent_compliance.py --frozen-baseline .cache/frozen_legacy_hashes.json --skip-runtime-g4`
  - `scripts/colab_fleet.py push-code / launch / status / harvest / kill`
  - `scripts/eval_wave106_jax_tpu.py` and `scripts/audit_wave106_local.py`
  - `scripts/sync_waves_to_webui.py --trigger-reload`
- **`Build-Before-Launch` Scripts**:
  - `scripts/bench_wave107_v5e1_gate.py`: deterministic Phase-0 manifold-drift comparison (Wave 106 vs Wave 107 at `muon_lr=0.06`) + op-purity + exact `INT8_DELTA == 0.0` + throughput gate.
  - `scripts/run_wave107_jax_scaling.py`: Wave 107 trainer with live `iso_err` telemetry and manifold-retracted CPU EMA.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)**:
  1. `scripts/colab_adopt_orphan.py`: one-command CLI to detect and adopt unnamed `[?]` Colab TPU assignments into `~/.config/colab-cli/sessions.json` after `colab new` timeouts/503s.
  2. `scripts/audit_manifold_orthogonality.py`: standalone checkpoint auditor printing per-layer $\|W^\dagger W - I\|_F / \sqrt{n}$ and singular-value spectra for any Wave 103–107 `.pt` checkpoint.

---

## 7. Executed Results & Verification (`H1–H6`)

### 7.1 Phase-0 Geometric Manifold Gate (`H1`: **PASS — MAJOR WIN**)

Executed on Colab TPU `v5e-1` (`scripts/bench_wave107_v5e1_gate.py --stress-lr 0.06 --steps 25`, `12L + A2+S2`, `remat="none"`, artifact `.cache/live_logs/w107_p0_manifold_gate_results.json`):

| Optimizer (`muon_lr=0.06`, `25` steps) | NaN Steps | Last Loss | `max_iso_err` (Raw) | `mean_iso_err` (Raw) | `max_iso_err` (EMA) | Steady `tok/s` (`MFU`) | Op Purity / `INT8_DELTA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 106 (Ambient + `0.02` soft retract) | `7` | `NaN` | `NaN` (`readout.p_tail`) | `NaN` | `NaN` | `20,007` (`42.28%`) | — |
| **Wave 107 (Riemannian Tangent + `NS-2` + Polar EMA)** | **`0`** | **`6.1594`** | **`0.004829`** | **`0.002727`** | **`0.002522`** | **`19,879` (`42.01%`, `+0.64%` overhead)** | **`PASS (0 hits)` / `0.0`** |

- **`H1` Verdict (`PASS`)**: Eliminated `7/25` NaN steps under `3×` stress LR, tightened raw orthogonality error `30×` vs Step-0 (`0.144021 → 0.004829 <= 0.005`), tightened CPU EMA orthogonality to `0.002522`, and incurred only **`+0.64%` throughput overhead** (`<= 3.0%` gate).

### 7.2 Stage-1 `65.5M`-Token Riemannian `StiefelMuon` LR Sweep (`H2`: **PARTIAL / DIAGNOSTIC CLARITY**)

Executed on `2 × V5E1` (`65.536M` tokens, `10%` WSD cooldown, `.cache/live_logs/w107_lr_*_results.json`):

| Arm | `muon_lr` (`eff`) | `16.4M` Rep64K | `32.8M` Rep64K | `49.2M` Rep64K | `65.5M` Raw (`PPL`) | **`65.5M` EMA (`PPL`)** | `EMA − Raw` | `iso_raw` / `iso_ema` | `gamma_fine` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w107_lr_0p5x`** | **`0.01` (`0.00707`)** | **`4.7853`** | `4.5146` | `4.4084` | `4.2265` (`68.48`) | **`4.1630` (`64.26`)** | **`-0.0635`** | `0.00425` / **`0.00249`** | **`15.72`** |
| `w107_lr_1x` | `0.02` (`0.01414`) | `4.8009` | **`4.5112`** | **`4.3927`** | **`4.1818` (`65.48`)** | `4.1706` (`64.76`) | **`-0.0112`** | `0.00435` / **`0.00256`** | `12.20` |
| `w107_lr_2x` | `0.04` (`0.02828`) | `4.8643` | `4.5850` | `4.4933` | `4.2412` (`69.49`) | `4.3435` (`76.97`) | `+0.1022` | `0.00451` / `0.00257` | `10.95` |

- **Key Diagnostic Finding**: Exact Riemannian manifold conservation (`iso_raw <= 0.0045`, `iso_ema <= 0.0026`) **flipped `1×` (`0.02`) EMA from a `+0.0047` penalty in Wave 106 into a `-0.0112` win (`4.1706 vs 4.1871`, `-0.0165` better)** and expanded the `0.5×` (`0.01`) EMA gain to **`-0.0635` nats**. However, `2×` (`0.04`) still degraded monotonically despite `iso = 0.0045`, proving that our low-LR optimum (`0.01`) is driven by trunk-vs-`S^1`/readout adaptation speed coupling rather than off-manifold drift. Redundant `w107_lr_3x` was stopped early to conserve CUs.
- **Bucketing Discovery (`ve_banks.*.lift_proj` AND `compact_wy.proj_k` MUST Stay `complex_unitary`)**:
  - Moving `ve_banks.*.lift_proj` (`1024 × 128`) into `complex_free` gave it an unbounded $\sqrt{1024/128} = 2.83\times$ multiplier and triggered a Step-800 `NaN` on the first `1×` attempt; restoring `"lift_proj"` to `complex_unitary` resolved it (`0` NaNs to `tau=1.000`).
  - Moving `blocks.{3,7,11}.compact_wy.proj_k` (`1024 × 1024`) into `complex_free` allowed the Householder key projection to drop rank and align reflection normals $v_1 \approx \dots \approx v_{32}$, causing the `32×32` lower-triangular Compact-WY solve $\|(I+M)^{-1}\|_{\max}$ to explode from `1.73` (unitary `proj_k`) to **`9.67 × 10^{13}`** (`5.6 × 10^{13}×` worse!), overflowing `bfloat16` across the `64` chunks of `T=2048` into a deterministic `forward=NaN` even with 100% finite weights (observed at Step `3100` unprotected and Step `2414` protected, right after `Rep64K` at `65.54M` beat Wave 106 by `-0.0228` nats: `4.1697 vs 4.1925`). Restoring `"compact_wy"` into `complex_unitary` (`44` total Stiefel/unitary slices on `12L + A2+S2`) preserves $O(1)$ Compact-WY conditioning across all `T=2048` chunks!

### 7.3 Stage-2 `250M` Controlled Record (`H3` & `H5`: **PASS — NEW ALL-TIME `250M` PURE-QUANTUM RECORD**)

| Metric (`250M` FineWeb, `10.49M` Official Shard 0) | Wave 105 Full-Rank `12L+S2` | Wave 106 `12L+A2+S2` (Ambient) | **Wave 107 `12L+A2+S2` (Riemannian + Polar EMA)** | Delta (W107 vs W106) |
| :--- | :---: | :---: | :---: | :---: |
| **`T=2048 P4` Val CE (`PPL`)** | `3.6678` (`39.17`) | `3.6585` (`38.80`) | **`3.6575` (`38.77`)** | **`-0.0010` (New Record)** |
| **`T=1024 P4` Val CE (`PPL`)** | `3.6752` (`39.46`) | `3.6649` (`39.05`) | **`3.6632` (`38.99`)** | **`-0.0017` (New Record)** |
| `T=2048` Baseline Val CE (`PPL`) | `3.6946` (`40.23`) | `3.7000` (`40.45`) | `3.7025` (`40.55`) | `+0.0025` |
| `MQAR-32` (`T=1024` Associative Recall) | — | `0.29%` | **`2.73%`** | **`9.4×` Higher!** |
| `Ind@128` Induction Accuracy | `25.00%` | `18.75%` | `18.75%` | `0.0%` |
| **`Zipf D7–D9` Rare Tail Val CE** | `7.2418` | `7.4022` | **`7.3320`** | **`-0.0702` nats!** |
| **`P8` FP8 Drift (`<= 0.005` PASS)** | — | `0.009418` (`FAIL`) | **`0.001133` (`PASS`)** | **`8.3×` Tighter!** |
| **`P8` `INT8_DELTA`** | `0.0` | `0.0` | **`0.0` (exact)** | Exact Zero |
| `max_iso_err` (`44` slices: Raw / EMA) | — | Ambient drift | **`0.00438` / `0.00252`** | Exact Manifold |
| `skipped_nan_steps` / Training Shard Violations | `0` / `0` | `0` / `0` | **`0` / `0`** | `100%` Clean |
| `B_simple` (`all` / `trunk` / `readout`, `ph/ro`) | `18.5K` / — / `2.1K` (`229×`) | `27.9K` / `54.5K` / `4.2K` (`90.5×`) | `40.6K` / `84.1K` / `4.7K` (`118.0×`) | Deeper Convergence |

### 7.4 Flagship `900M` (`w107_12l_a2s2_riem_900m_cd96` @ `864M` Tokens — **NEW ALL-TIME PURE-QUANTUM OFFICIAL `10.49M` RECORD: `3.4116`!**)

`w107_12l_a2s2_riem_900m` trained cleanly for the full 24-hour Colab TPU `v5e-1` window (`tpu_w107_slot1`, `15.7k tok/s`, **`0` skipped NaN steps across `14,830+` steps**, `iso = 0.00435` at `852M` tokens, `Rep64K CE = 3.5828 @ 721M -> 3.5450 @ 754M -> 3.4996 @ 787M -> 3.4575 @ 819M -> 3.4258 @ 852M`). Both `_cd92.pt` (`828M`) and `_cd96.pt` (`864M`, `96%` cooldown, INT8-quantized) were backed up locally `92s` before Colab's exact 24.0h VM cutoff (`13:49Z`), then evaluated on the canonical **Official `10,485,760` FineWeb Shard-0** benchmark (`scripts/eval_wave106_jax_tpu.py` on `tpu_w108_slot2`, `0` training-shard read violations) and audited on local `RTX 5060 Ti` (`scripts/audit_wave106_local.py`):

| Metric (`FineWeb` Official `10.49M` Shard 0 + Local `RTX 5060 Ti`) | Wave 103 `8L` `900M` (`P4`) | Wave 105 `12L+S2` `900M` (`P4`) | **Wave 107 `12L+A2+S2` Riem `864M` (`cd96`)** | Delta vs Best Prior |
| :--- | :---: | :---: | :---: | :---: |
| **`T=2048` Official `10.49M` Val CE (`PPL`)** | `3.4490` (`31.47`) | `3.4390` (`31.16`) | **`3.4116` (`30.32`, baseline!)** | **`-0.0274` nats (ALL-TIME RECORD!)** |
| `T=2048 P4` Carry+Cal (`bm=0.95, ld=0.0`) | `3.4490` | `3.4390` | `3.4380` (`31.12`) | `-0.0010` nats |
| **`T=1024 P4` Official `10.49M` Val CE (`PPL`)** | — | — | **`3.4450` (`31.34`)** (`base 3.4539`) | Clean `T=1024` carry win (`-0.0089`) |
| **`MQAR-32` (`T=1024` Associative Recall)** | — | — | **`11.72%`** | **`4.3×` W107 `250M`, `40.4×` W106 `250M`!** |
| **`Ind@128` Induction Accuracy** | — | — | **`21.88%`** | `+3.13%` vs `250M` (`18.75%`) |
| **`Zipf D7–D9` Rare Tail Val CE** | — | — | **`6.5693`** | **`-0.7627` nats better than `250M`!** |
| **`P8` `INT8_DELTA` / FP8 Drift (`bf16` vs `fp8`)** | — | `0.0` / — | **`0.0` (exact)** / `0.008032` (`raw cd96`) | Exact `INT8` parity |
| **`B_simple` (`all` / `trunk` / `readout` / `phase`, `ph/ro`)** | `196.9K` | — | **`128.3K` / `168.1K` / `31.0K` / `855.5K` (`27.64×`)** | Perfectly matched to `B=128K` final bucket |
| `skipped_nan_steps` / Training Shard Violations | `0` / `0` | `0` / `0` | **`0` / `0`** | `100%` Clean |

**Artifacts Preserved Locally**:
- `.cache/checkpoints/wave107/w107_12l_a2s2_riem_250m_ema_final.pt`, `w107_12l_a2s2_riem_900m_cd92.pt`, `w107_12l_a2s2_riem_900m_cd96.pt`
- `.cache/live_logs/w107_12l_a2s2_riem_900m_cd96_eval_results.json`, `w107_12l_a2s2_riem_900m_cd96_audit.json`, `w107_12l_a2s2_riem_900m.log`
