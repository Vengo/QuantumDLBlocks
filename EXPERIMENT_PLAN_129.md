# Experiment Plan 129 (Wave 109): Live-MFU Fix, Tier-1 Track B (`250M` + `MQAR-32`), `T=2048 P4` Fix, & Gated `8L×768` (`2.86B–3.21B`) `< 3.28` Push

**Status**: **READY FOR EXECUTION (`M4` CODE, PLAN, & PARITY TESTS VERIFIED)**  
**Predecessor Plan & Refit**: [`EXPERIMENT_PLAN_128.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_128.md) & [`docs/WAVE108_POST_MORTEM.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/WAVE108_POST_MORTEM.md) (backed by `.cache/live_logs/wave108_chinchilla_refit.json`)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, **`40` training shards = `4,000,000,000` tokens** pre-fetched to shared Colab storage), AR-only, **strict zero-data-peek Step-0 legality** (`0` training-shard reads prior to Step 1), evaluated mid-run on `Rep64K` (`32 × 2,048`), tuned on disjoint `Dev64K` (`[14_485_760 : 14_551_296]`), and certified on the **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0**.  
**Verified Accelerators (`docs/GPU_PALLAS_BACKEND_GATE.md`)**: Google Colab **TPU `v6e-1`** (`918 TF` BF16, `32 GB` HBM) -> **TPU `v5e-1`** fallback (`197 TF` BF16, `16.91 GB` HBM, `3.26 CU/hr`). `H100`/`G4` are explicitly gated OFF because Pallas Born kernels are TPU-only.

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H5`)

### Post-Wave-108 Refit Selection (`8L×768`)
Removing Wave 108's `alpha <= 0.600` ceiling and correcting active FLOPs (`k_eff = 10.1226` for `8L×768`, `1.687× 6N`) in `.cache/live_logs/wave108_chinchilla_refit.json` proves:
- **`8L×768` (`162.63M` active, `3×(16×16)` bipartite)** is the `#1` Iso-Wallclock scale to **`3.315 Rep64K ≈ 3.280 Official P4`**, requiring **`2.86B` (`15-pt`) to `3.21B` (`14-pt`)** tokens (`32–36` shards inside `40` shards, `0` epoch repeats).
- **Pre-MFU-Fix = HARD NO-GO**: At Wave 108's dropped live rate (`33,548 tok/s` / `28.03%` MFU), `2.86B–3.21B` requires **`23.69h–26.57h`** on `1×v5e-1` (breaching Colab's `24.0h` VM limit).
- **Post-MFU-Fix = GO (`<= 20h`, `<= 64 CU`)**: Restoring Phase-0 speed (`46,034 tok/s` / `38.47%` MFU) reduces `8L×768` wall-clock to **`17.26h–19.36h`** (**`56.27–63.11 CU`** on `v5e-1`, **`3.70h–4.16h`** on `v6e-1`), beating `10L×768` (`19.37h–21.78h`), `12L×768` (`21.05h–23.77h`), and `8L×1024` (`20.39h–23.21h`).

### Falsifiable Hypotheses & Quantitative Gates

1. **`H1` — Live `8L×768` `-27.1%` MFU Fix (Hard Blocker for Track A)**:
   - Replacing synchronous 100-leaf D2H EMA (`262K` cadence), per-step `block_until_ready(xc_cap)`, 4-sync scalar logging, and unleaked `compiled_cache` with `Wave109AsyncManifoldCPUEmaOffloader` (`>= 2,097,152` cadence), cadenced `k_capture` (`stride = 4`), 1-sync `pack_step_scalars_jax`, and `evict_stale_compiled_buckets` under `mb = 2` on `v5e-1` achieves **`>= 42,500 tok/s` (`>= 35.5%` MFU)** and **`peak_hbm_gb <= 3.5 GB`** (`target ~45–46k tok/s`).
2. **`H2` — Mandatory Eval-Only `T=2048 P4` Carry/Cal Fix (`w107_900m_cd96`)**:
   - Isolating `cal_only`, `carry_kv_only` (disabling Compact-WY `wy_s` cross-chunk carry), `chunk_reset` vs `continuous` RoPE, and decoupled `(beta_root, beta_fine)` on disjoint `64K` dev `[14_485_760 : 14_551_296]` eliminates the `+0.0263` regression (`carry_plus_cal_ce <= baseline_ce`) and computes non-zero `a2_s2` `top1_acc_pct > 0.0`.
3. **`H3` — `8L×768` `31.93%` MQAR-32 Structural Diagnosis**:
   - Controlled `100M`-token diagnostics isolate whether `31.93% MQAR-32` (`5.0×` over `12L×512`) is driven by `3×(16×16)` vs `1×(32×32)` (`bipartite_mat_dim`), `resid_scale` (`0.354` vs `0.289`), or `n_heads` (`12` vs `16` vs `8`), preserving `>= 28%` MQAR-32 on the selected Track A config.
4. **`H4` — Tier-1 `250M`-Token Track B Ablations `(a)–(d)` (`Rep64K` & `Official 10.49M`)**:
   - Execute `(a)` `abs_token_ramp` (`16K->32K->64K`), `(b)` progressive window (`128->256->512`, `3:1->1:1`) + `rope_base=4096.0`, `(c)` unfrozen `g_r` + decoupled `lr_scales_5d` + cautious WD (`phase_tables` `wd=0.0`), and `(d)` sharper pure-quantum Born `w = s^2 + gamma_h * s^4` (`gamma_h = g_raw^2 >= 0`, `g_raw = 0.1` init, `fp32` score accum). Any arm beating control by `>= 0.005` nats (`<= -0.005` `Rep64K` / `Official 10.49M` delta) at `<= 5%` throughput cost rolls into Track A.
5. **`H5` — Gated Track A `8L×768` (`2.86B–3.21B`, `< 3.28` Official `10.49M` Val CE)**:
   - Launches **ONLY AFTER** `H1` (`>= 42,500 tok/s`), `H2` (`P4` fix verified), `40` shards pre-fetched (`epoch_repeat_count == 0`), and `.resume.pt` roundtrip verified. Targets **`val_ce_official < 3.280`** (`<= 3.315 Rep64K`), `0` NaN skips, `max_iso_err <= 0.005`, `INT8_DELTA == 0.0`.

---

## 2. Planned Changes, CLI/Config Diffs, CU Estimates, & Wave 110 Backlog

### 2.1 Clean Rule-6 Modules & Scripts (Zero Edits to Frozen or `wave10[3-8]_*.py`)
1. `src/qdlblocks_jax/wave109_pallas_kernels.py`: `w = s^2 + gamma_h * s^4` Pallas TPU (`<= 8` args/kernel) + JAX ref + PyTorch ref, `gamma_h = g_raw^2 >= 0`, `g_raw = 0.1` init, `fp32` accum, `(2 * d_h) % 128 == 0` guard, progressive window schedule (`3:1` vs `1:1`).
2. `src/qdlblocks_jax/wave109_pallas_model.py`: Flag-free `Wave109JaxModelConfig` / `Wave109JaxReadoutConfig`, `gamma_h` + `rope_base` hoisting, flexible `3×(16×16)` vs `1×(32×32)` at `d_c=768`, explicit `resid_scale`, `.pt` I/O.
3. `src/qdlblocks_jax/wave109_optax_muon.py`: Decoupled buckets (`coinc`, `beta`, `attn_gamma`, `head_root`, `head_fine`, `phase`), `compact_wy.proj_k` & `ve_banks.*.lift_proj` kept in `complex_unitary` (`NS-2`), `0.0` WD on `phase_tables`/`1d_scalar`/`g_raw`, cautious WD on `complex_free`/`real_muon`/`head_*`, optional tangent-projected unitary anchor decay, `lr_scales_5d`, `Wave109AsyncManifoldCPUEmaOffloader` (`>= 2M` cadence, single coalesced `device_get`, `ThreadPoolExecutor(1)`).
4. `src/qdlblocks_jax/wave109_schedules.py`: `WAVE109_MAX_SHARDS = 40`, atomic `.resume.tmp -> .replace()`, `abs_token_ramp` & `mcandlish_decoupled` `lr_scales_5d`, progressive window stages, `evict_stale_compiled_buckets`, 1-sync `pack_step_scalars_jax`, `WAVE109_VAL_DEV64K_START = 14_485_760`, `END = 14_551_296`.
5. `scripts/run_wave109_scaling.py`, `scripts/eval_wave109_jax_tpu.py`, `scripts/diag_wave109_mqar_and_mfu.py`, `configs/wave109_track_b_fleet.json`, `configs/wave109_track_a_8l768.json`, `tests/test_wave109_unit.py`.

### 2.2 Exact CLI / Config Diffs vs Wave 108
```diff
- --ema-every-tokens 262144 (sync per-leaf D2H)   + --ema-mode async_cpu --ema-every-tokens 2097152 (coalesced 1-call D2H)
- hard cap min(9, shards)                         + --num-shards 40 --save-every-tokens 67108864 --resume-ckpt <path>.resume.pt
- block_until_ready(xc_cap) every step <= 400     + --k-capture-every 4 (no host stall) + evict_stale_compiled_buckets
- 4 scalar D2H syncs per log                      + pack_step_scalars_jax (1 sync)
- coupled bm in eval_wave106 + wy_s always carried+ --modes baseline,cal_only,carry_kv_only,carry_wy_only,carry_plus_cal --rope-offset-mode chunk_reset (decoupled beta_root, beta_fine on Dev64K)
```

### 2.3 Accelerator CU & Wall-Clock Estimates (`2 × v5e-1` / `v6e-1`)
| Phase | Jobs | `2 × v5e-1` Wall | `v5e-1` CUs (`3.26/hr`) | `v6e-1` Wall | Track A Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 0 + P4 Fix** | `w109_p0_mfu_gate`, `live_mfu_smoke`, `w109_t2048_p4_fix_w107` | `~0.35h` | `~2.3 CU` | `~0.10h` | Must hit `>= 42.5k tok/s` & `P4 <= Base` |
| **Phase 1: Track B Tier-1** | `ctrl`, `(a)–(d)` (`5 × 250M`) + `2 × 100M` MQAR diag | `~4.8h` (`2×v5e-1`) | `~31.3 CU` | `~1.8h` (`1×v6e-1`) | Roll validated `<= -0.005` wins into Track A |
| **Phase 2: Track A (`2.86B–3.21B`)** | `w109_track_a_8l768_3p2b` (`mb=2`) + Official eval | `17.26h–19.36h` (`1×v5e-1`) | **`56.27–63.11 CU`** | **`3.70h–4.16h`** | **GO** iff H1+H2+40 shards+`.resume.pt` PASS |

### 2.4 Wave 110 / Spare-Budget Backlog (Deferred — Do Not Rush in Wave 109)
- `SU(2)` Quantum U-Net mirror skips (`layer l -> layer L-1-l`).
- Train-only `t+2` MTP auxiliary head (`P11`).
- Mid-run `e-means` cluster refresh (`tau = 0.25`).
- `2.5×–3.0×` MLP expansion & exploratory progressive untying (`4×3 -> 12×1` vs `3L -> 6L -> 12L` depth stacking).

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

| Constant Name | Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE109_GAMMA_RAW_INIT` | `0.1` | `wave109_pallas_kernels.py` | Initializes $\gamma_h = g_{\text{raw}}^2 = 0.01 > 0$, avoiding the Step-0 $g_{\text{raw}}=0$ zero-gradient trap |
| `WAVE109_TPU_VREG_SUBLANE_MULTIPLE` | `128` | `wave109_pallas_kernels.py` | Mosaic `(2 * d_h) % 128 == 0` guard preventing crashes on `n_heads ∈ {8, 16}` at `d_c=768` |
| `WAVE109_EMA_UPDATE_EVERY_TOKENS` | `2_097_152` | `wave109_optax_muon.py` | `8×` sparser coalesced async CPU EMA cadence eliminating the 200-step MFU sawtooth |
| `WAVE109_INT8_DELTA_TOL` | `0.0` | `wave109_optax_muon.py` | Strict `INT8_DELTA == 0.0` pure-quantum tolerance |
| `WAVE109_MAX_SHARDS` | `40` | `wave109_schedules.py` | Lifts `min(9, ...)` ceiling to `40` FineWeb shards (`4.0B` tokens, zero repeats) |
| `WAVE109_VAL_DEV64K_START` / `_END` | `14_485_760` / `14_551_296` | `wave109_schedules.py` | Disjoint `64K` calibration dev split for `eval_wave109_jax_tpu.py` |
| `WAVE109_MFU_TARGET_TOK_S_8L768` | `42_500.0` | `diag_wave109_mqar_and_mfu.py` | Hard pre-flight throughput gate (`>= 35.5%` MFU on `v5e-1`) before Track A launch |

---

## 4. Testing & Verification

- **Unit & Parity Tests (`tests/test_wave109_unit.py`, `0` skipped locally)**:
  1. `StrictQuantumDispatchMode` parity & Step-0 `g_raw = 0.1` nonzero gradient test (`0` `exp`/`softmax`/`relu`/`tanh`/`sigmoid`/`softplus`, `0` `complex64`, finite `fp32` accum, exact gradient vs finite differences).
  2. Optimizer partition (`compact_wy.proj_k` & `ve_banks.*.lift_proj` in `complex_unitary`, `0.0` WD on `phase`/`scalar`/`g_raw`, cautious WD, `INT8_DELTA == 0.0`).
  3. `40`-shard resolution, atomic `.resume.pt` roundtrip (`0` `.resume.tmp` leftover), async CPU EMA polar retraction, `abs_token_ramp`, progressive window, `Dev64K` disjointness, dynamic `unlooped_{L}l` topology, and TPU-callable `run_wave109_jax_tpu_parity_suite()` under `if HAS_JAX:`.
- **Mandatory Gates**: `scripts/verify_plan.py --plan-num 129 --skip-pytest`, `pytest -v tests/test_wave109_unit.py`, `scripts/ast_signature_and_length_linter.py --strict`, and `scripts/verify_agent_compliance.py --trial-profile trial_b`.

---

## 5. Operational Tooling & Script Opportunities

- **Existing & Wave 109 Scripts Used**:
  - `scripts/colab_multi_accel_dispatcher.py` (heterogeneous `V6E1`/`V5E1` work-queue dispatch + auto-stop; run Phase 0 first via `--only w109_p0_mfu_gate,w109_p0_live_mfu_smoke,w109_t2048_p4_fix_w107 --no-auto-stop`, then launch the 7 scratch-trained Track B / MQAR runs in parallel across both `tpu_w109_slot1` and `tpu_w109_slot2` via `--only w109_tb_ctrl_8l768,w109_tb_a_abs_batch,w109_tb_b_prog_win_rope,w109_tb_c_decoupled_wd,w109_tb_d_quartic_born,w109_diag_mqar_1x32,w109_diag_mqar_resid12l` or full-manifest dispatch)
  - `scripts/monitor_colab_runs.py` (`:8765` single-source-of-truth monitoring)
  - `scripts/run_wave109_scaling.py` (unified Track B & Track A trainer with MFU fix, `.resume.pt`, `40` shards)
  - `scripts/eval_wave109_jax_tpu.py` (`T=2048 P4` carry/cal fix & Official `10.49M` certifier)
  - `scripts/diag_wave109_mqar_and_mfu.py` (MQAR-32 dynamic-topology audit & TPU MFU/HLO gate)
  - `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py`
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)**:
  1. `scripts/wave109_shard_prefetch_drive_sync.py`: Parallel multi-shard verifier & SHA/size auditor for FineWeb shards `001–040` across Drive and `/content/.cache/fineweb_100M/`.
  2. `scripts/wave109_trackb_ablation_aggregator.py`: Auto-ranks Track B `(a)–(d)` `Rep64K`, `Official 10.49M`, `MQAR-32`, and `tok/s` deltas against control and emits Track A CLI overrides.

---

## 6. Known Risks & Mitigations

- **Local CPU lacks `jax` (`HAS_JAX = False`)**: Mitigated by dual PyTorch/NumPy reference parity + `StrictQuantumDispatchMode` locally (`0` skips) and immediate TPU `--tpu-gate` verification (`run_wave109_jax_tpu_parity_suite`) before launching Track B.
- **Colab `24.0h` VM timeout on `1×v5e-1`**: Mitigated by enforcing `>= 42,500 tok/s` MFU gate (`17.26h–19.36h <= 20h`) and atomic `67M`-token `.resume.pt` checkpointing.
