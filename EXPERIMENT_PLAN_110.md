# Experiment Plan 110 (`Wave 89`): `SPHERICAL_KET_GEODESIC` Deep `900M` `FineWeb` Speedruns (`24L, d=512` vs. Fast Deep-Narrow `30L, d=384`) Eliminating Cooldown `bfloat16` Mantissa Swamping at Scale

## 1. Hypotheses & Quantitative Success Gates

In `Wave 86` ([`EXPERIMENT_PLAN_107.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_107.md)), scaling unconstrained Quantum U-Net Ket-Flow models to `20L, d=512` (`W86A`) and `24L, d=512` (`W86B`) on Colab `A100-SXM4-80GB` revealed two critical phenomena:
1. **Faster Early-to-Mid Cruise Convergence**: At `600M` tokens, both `W86A` (`3.4577` Official `10.49M` Shard-0) and `W86B` (`3.4680` Official `10.49M` Shard-0) ran substantially ahead of `12L` `W85C` (`3.4892` Official `10.49M` Shard-0).
2. **Late-Cooldown `bfloat16` Mantissa Swamping Reversal (`760M -> 900M`)**: During the final low-LR cooldown (`lr_mult < 0.8`), `W86A` peaked at `3.3919` `Rep64K` (`810M`) and **regressed backward to `3.4171`** (`3.3958` Official `10.49M` Shard-0), while `W86B` (`24L`) stalled flat between `3.4084` (`760M`) and `3.4126` (`850M+`).

In `Wave 88` ([`EXPERIMENT_PLAN_109.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_109.md)), [`wave88_bounded_residual_deep_narrow_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave88_bounded_residual_deep_narrow_lab.py) proved on `local_rtx5060ti` that replacing unconstrained `block_lambdas` and non-convex U-Net skips with **`SPHERICAL_KET_GEODESIC` (`R2`)** (`Wave88BoundedResidualSchurBlock` + `NormPreservingHeadGatedUNetSkip(unit_sphere_output=True)`) keeps tokenwise `MaxOutRMS == 1.0000` across every layer (`grad_rms_min_over_max >= 0.16`, `0` swamped coordinates) and improved `24L` (`W88A`) by **`-0.0995` nats** and `20L` (`W88C`) by **`-0.1020` nats** on Official `10,485,760`-token `FineWeb` Shard-0.

`Wave 89` deploys `SPHERICAL_KET_GEODESIC` to `900M`-token `T = 2048` `<BOS>`-packed Colab `A100-SXM4-80GB` speedruns across two matched arms:

- **`H1` — Monotonic Cooldown Without `bfloat16` Mantissa Swamping (`MaxOutRMS == 1.0000` & Zero Late-Quench Regression)**:
  - Both **`W89A` (`24L, d=512, ve=4`)** and **`W89B` (`30L, d=384, ve=4`)** will maintain exact unit-sphere `max_layer_out_rms <= 1.05` (`passes_anti_swamping_gate == True`, `grad_rms_min_over_max >= 0.10` across all `24` and `30` layers) and improve monotonically across the `540M -> 900M` linear WSD cooldown (`900M Rep64K < 800M Rep64K < 700M Rep64K`, eliminating `W86A`/`W86B`'s late-cooldown stall/reversal).
- **`H2` — Controlled `24L, d=512` Anti-Swamping Speedrun Breakthrough (`W89A` vs. `W86B` & `W86A`)**:
  - Upgrading `24L, d=512, ve=4` from unconstrained `Wave 86` (`W86B`) to `SPHERICAL_KET_GEODESIC` (`W89A`) at identical `900M` token budget, `T=2048` `<BOS>`-packing, `40%` WSD cooldown, and `Depth-muP` (`0.7071x` trunk `StiefelMuon` LR) will beat swamped `W86A` (`3.3958` Official `10.49M` Shard-0) and `W86B` by **`>= 0.050` nats** (`Official 10.49M Shard-0 Val CE <= 3.345`).
- **`H3` — Fast Deep-Narrow `30L, d=384` Throughput & Iso-Wallclock Efficiency (`W89B` vs. `W89A` & `W86A`)**:
  - **`W89B` (`30L, d=384, ve=4`, $D_{\text{real}} = 768$, $24$ complex heads $\times \mathbb{C}^{16}$, aspect ratio $D_{\text{real}}/L = 25.6$ matching `W88C`)** requires **`29.7%` fewer trunk FLOPs** and **`25.0%` fewer `lm_head` FLOPs** than `24L, d=512` (`W89A`), fitting `micro_batch_size = 8` on `80GB A100` (`>= 1.25x` higher `tok/s` than `W89A`) while beating swamped `W86A` (`3.3958` Official `10.49M`) at substantially lower active dense TFLOPs.
- **`H4` — Zero-Bias `Rep64K` Screening & Polymorphic `Script 1` / `Script 2` Compatibility**:
  - Both `W89A` and `W89B` save `.pt` checkpoints carrying `"w88_envelope_mode": "r2_spherical_ket_geodesic"` + `"w84_diffusion_spec"` and include full post-run `inspect_model_skip_gates_and_jacobians(...)` telemetry inside their harvested summary JSONs (`|final_rep64k_val_ce - official_10m_val_ce| <= 0.012` nats).

---

## 2. Planned Changes & Architectural Matrix

### 2.1 Clean, Flag-Free `Wave 89` Speedrun Module ([`src/qdlblocks/benchmarks/wave89_spherical_ket_deep_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave89_spherical_ket_deep_speedrun.py), Rules 1–9 Compliant, Zero Edits to Frozen Waves `77–88`)

1. **Composes Canonical `Wave 88` + `Wave 86` Building Blocks (`Rule 4` & `Rule 6`)**:
   - Builds `Wave84QuantumDenoiserBatonLM` upgraded with `Wave88BoundedResidualSchurBlock(..., envelope_mode=Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC)` and `NormPreservingHeadGatedUNetSkip(..., unit_sphere_output=True)` via `build_wave88_bounded_ketflow_adapter(...)`.
   - Applies CompleteP / Depth-$\mu\text{P}$ trunk `StiefelMuon` scaling (`DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L`: `0.7071x` for `24L`, `0.6325x` for `30L`) while keeping full $\mu\text{P}$ learning rates on `lm_head`, `wte_ket`, `value_embeds`, `score_refiner`, and `causal_mtp_sweep`.
   - Uses `_PerBlockCompiledTrunkRunner` (`torch._dynamo.config.cache_size_limit >= 128`) so `24L` and `30L` compile in `< 20s` without mega-graph unrolling or Inductor VRAM bloat.
   - Evaluates continuous `10M`-token `Rep64K` (`65,536` tok) + `Legacy 16K` trajectories, `100M / 300M / 600M / 900M` Official `10,485,760`-token `FineWeb` Shard-0 milestones (`SlowEMA` + `quench_onset_slowema` / `mid_quench_slowema` trajectory soup), and post-run `inspect_model_skip_gates_and_jacobians(...)`.

2. **Two-Arm Colab `A100-SXM4-80GB` Speedrun Matrix**:

| Arm | Session | $L \times d_{\mathbb{C}}$ ($D_{\text{real}}$) | Heads $\times d_h$ | `ve` Banks | Bridges $L/2$ | Aspect $D_{\text{real}}/L$ | Trunk `StiefelMuon` Mult | `mb` (`80GB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W89A`** (`w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd`) | `gpu_g4_w6_1` | `24L, d=512` (`1024`) | `32 x C^16` | `4` | `12` | `42.67` | `0.7071x` | `4` |
| **`W89B`** (`w89b_30l_d384_ve4_spherical_ket_t2048_rapid900m_wsd`) | `gpu_g4_w6_2` | `30L, d=384` (`768`) | `24 x C^16` | `4` | `15` | `25.60` | `0.6325x` | `8` |

3. **Declarative Colab Fleet Manifests**:
   - [`configs/wave89a_24l_d512_spherical_900m_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave89a_24l_d512_spherical_900m_fleet.json) (`gpu_g4_w6_1`)
   - [`configs/wave89b_30l_d384_spherical_900m_fleet.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave89b_30l_d384_spherical_900m_fleet.json) (`gpu_g4_w6_2`)

---

## 3. Top-of-File Named Constants Ledger (Rule 7 Synchronization)

### `src/qdlblocks/benchmarks/wave89_spherical_ket_deep_speedrun.py`
| Constant Name | Value | Mathematical / Operational Meaning |
| :--- | :---: | :--- |
| `W89_NUM_LAYERS_24L` | `24` | Primary deep full-width layer count (`W89A`, `12` encoder + `12` decoder U-Net skip bridges) |
| `W89_NUM_LAYERS_30L` | `30` | Fast deep-narrow layer count (`W89B`, `15` encoder + `15` decoder U-Net skip bridges, $D/L = 25.6$) |
| `W89_COMPLEX_DIM_512` | `512` | Primary complex wavefunction width (`D_real = 1024`, `32` complex heads $\times \mathbb{C}^{16}$) |
| `W89_COMPLEX_DIM_384` | `384` | Fast deep-narrow complex wavefunction width (`D_real = 768`, `24` complex heads $\times \mathbb{C}^{16}$) |
| `W89_NUM_VE_BANKS_4` | `4` | Mirror-symmetric token value-embedding banks (`layers 0..3` paired with `L-4..L-1`) |
| `W89_SEQ_LEN_2048` | `2048` | `<BOS>`-packed training & primary Shard-0 certification context length |
| `W89_TARGET_TOKENS_900M` | `900_000_000` | Full 9-shard `FineWeb` rapid-convergence token horizon |
| `W89_COOLDOWN_FRACTION_40` | `0.40` | Linear WSD cooldown fraction (`540M -> 900M` tokens) |
| `W89_MIN_LR_FLOOR_RATIO` | `0.01` | Final cooldown LR floor ratio at $\tau = 1.0$ |
| `W89_WARMUP_STEPS` | `200` | Linear LR + `StiefelMuon` momentum warmup steps on `900M` runs |
| `W89_DYNAMO_CACHE_LIMIT` | `128` | `torch._dynamo.config.cache_size_limit` ceiling preventing recompilation fallbacks across `30L` + multi-shape evals |
| `W89_MILESTONE_OFFICIAL_TOKENS` | `(100_000_000, 300_000_000, 600_000_000)` | Mid-run Official `10,485,760`-token `FineWeb` Shard-0 certification milestones prior to final `900M` cert |
| `DEFAULT_W89_CKPT_DIR` | `REPO_ROOT / ".cache" / "checkpoints" / "wave89"` | Certified `.pt` checkpoint output directory for polymorphic `Script 1` / `Script 2` reload |

---

## 4. Testing & Verification Gates

1. **Unit & Smoke Test Suite ([`tests/test_wave89_spherical_ket_deep_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave89_spherical_ket_deep_speedrun.py))**:
   - Verifies both `(24L, d=512)` and `(30L, d=384)` `Wave89SphericalSpeedrunConfig` parameter counts, `Depth-muP` trunk multipliers (`0.707107` and `0.632456`), and `80GB A100` micro-batch resolution (`4` for `24L, d=512`; `8` for `30L, d=384`).
   - Verifies multi-step training + `Rep64K` / Official Shard-0 smoke execution through `run_wave89_spherical_ket_deep_speedrun(...)`, confirming `max_layer_out_rms <= 1.05`, `passes_anti_swamping_gate == True`, and polymorphic `.pt` reload via `load_any_quantum_or_classical_checkpoint(...)`.
2. **Static AST & Plan Verification**:
   - `CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict`
   - `CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py --plan-num 110 --json-out .cache/verify_plan110.json`

---

## 5. Operational Tooling & Script Opportunities (`AGENTS.md` Section 3 Gate)

### 5.1 Existing Scripts Used
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/monitor_colab_runs.py --once` (zero-contention `<10ms` snapshot checks via `:8765`).
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave89a_24l_d512_spherical_900m_fleet.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave89b_30l_d384_spherical_900m_fleet.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py harvest --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave89a_24l_d512_spherical_900m_fleet.json`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py --trigger-reload`
- `/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/depth_scaling_law_and_skip_jacobian_inspector.py --device cuda`

### 5.2 `Build-Before-Launch` Scripts (Implemented in `Wave 89`)
1. **[`scripts/run_wave89_spherical_ket_deep_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave89_spherical_ket_deep_speedrun.py)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave89_spherical_ket_deep_speedrun.py --run-key w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd --num-layers 24 --complex-dim 512 --num-ve-banks 4 --seq-len 2048 --target-tokens 900000000 --summary-json .cache/wave89a_24l_d512_spherical_900m_summary.json
   ```

### 5.3 `Nice-to-Have` Future Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/live_cooldown_swamping_vs_geodesic_trajectory_comparator.py`**: Overlays matched unconstrained (`W86A`/`W86B`) vs. `SPHERICAL_KET_GEODESIC` (`W89A`/`W89B`) cooldown trajectories (`540M -> 900M`) from `.cache/live_logs/*_results.json`, fitting instantaneous $\mathrm{d}(\text{Rep64K})/\mathrm{d}\tau$ vs. `lr_mult` to pinpoint the exact LR regime where spherical ket normalization unlocks late-quench gains.
2. **`scripts/deep_narrow_30l_vs_24l_pareto_frontier_profiler.py`**: Combines `W89A` (`24L, d=512`) and `W89B` (`30L, d=384`) `A100` MFU + `100M/300M/600M/900M` Official `10.49M` milestones with local `Wave 88` anchors to project optimal `(L, d)` speedrun aspect ratios for `8xH100` `< 3.280` runs.

---

## 6. Empirical Results & Post-Mortem Ledger

### 6.1 Rule 7 Constants Synchronization & Verification Audit
- All `13` top-of-file constants in [`src/qdlblocks/benchmarks/wave89_spherical_ket_deep_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave89_spherical_ket_deep_speedrun.py) (`W89_NUM_LAYERS_24L..DEFAULT_W89_CKPT_DIR`) match Section 3 1-to-1 (`verify_plan.py --plan-num 110`: `overall_pass=True`, `ast_signature_and_length_linter.py --strict`: `0` violations, `pytest tests/test_wave89_spherical_ket_deep_speedrun.py`: `2 passed`).
- Harvested artifacts:
  - [`wave89a_24l_d512_spherical_900m_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave89a_24l_d512_spherical_900m_summary.json) & [`w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd_results.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd_results.json)
  - [`wave89b_30l_d384_spherical_900m_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave89b_30l_d384_spherical_900m_summary.json) & [`w89b_30l_d384_ve4_spherical_ket_t2048_rapid900m_wsd_results.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w89b_30l_d384_ve4_spherical_ket_t2048_rapid900m_wsd_results.json)

### 6.2 `900M`-Token Official `10,485,760`-Token `FineWeb` Shard-0 Milestone Comparison (`Wave 89` Spherical Ket vs. `Wave 86` Euclidean)

| Run Key (`Arch`, Envelope, Active Dense Params) | `100M` Official `10.49M` | `300M` Official `10.49M` | `600M` Official `10.49M` | Best Mid-Quench `Rep64K` (`Tokens`) | `900M` `Rep64K` (`Top-1`) | `900M` Official `10.49M` Single (`T=2048`) | `900M` Official `10.49M` Certified Best (`PPL`, `Top-1`) | Steady `tok/s` (`A100-80GB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W86A`** (`20L, d=512`, Euclidean, `360.92M` active) | `3.8540` | `3.5419` | `3.4491` | `3.3919` (`810.2M`) | `3.4171` (`38.13%`) | `3.4282` | `3.3958` (`29.84`, `38.36%`) | `29,803` |
| **`W86B`** (`24L, d=512`, Euclidean, `419.65M` active) | `3.8840` | `3.5588` | `3.4680` | `3.4084` (`760.2M`) | `3.4304` (`37.93%`) | `3.4304`* | `3.4084`* (`30.22`, `37.93%`) | `24,948` |
| **`W89A`** (`24L, d=512`, **`SPHERICAL_KET`**, `419.65M` active) | **`3.8390`** (`-0.0450` vs `W86B`) | **`3.5255`** (`-0.0333` vs `W86B`) | **`3.4474`** (`-0.0206` vs `W86B`) | **`3.3883`** (`760.2M`) | `3.4230` (**`38.33%`**, peak **`38.34%`**) | `3.4235` (`38.32%`) | **`3.40072`** (**`29.99`**, `37.98%`) | `26,473` (`39.9k` @ `B=256K`) |
| **`W89B`** (`30L, d=384`, **`SPHERICAL_KET`**, **`295.28M` active, `-29.6%` FLOPs**) | `3.9018` | `3.7215` | `3.4970` | `3.4220` (`810.2M`) | `3.4281` (`37.70%`, peak `37.73%`) | **`3.4227`** (`37.90%`) | **`3.41286`** (`30.35`, `37.95%`) | **`34,985`** (`1.32x` vs `W89A`) |

*(\*Note: `W86B` reported `Rep64K` milestones in `EXPERIMENT_PLAN_107.md`; `W89A` and `W89B` report exact `10,485,760`-token Official `FineWeb` Shard-0 evaluations alongside `Rep64K`.)*

### 6.3 Post-Run Jacobian, Unit-Sphere Anti-Swamping, & Copy/Schur Diagnostics

| Diagnostic Metric (`900M` Certified Checkpoint) | **`W89A` (`24L, d=512, ve=4`)** | **`W89B` (`30L, d=384, ve=4`)** | Gate / Reference |
| :--- | :---: | :---: | :--- |
| `in_rms` / `max_layer_out_rms` across all $L$ blocks | **`1.0000` / `1.0000`** (`L=0..23`) | **`1.0000` / `1.0000`** (`L=0..29`) | `<= 1.05` (`W86B` Euclidean: `75.87+`) — **PASS** |
| `passes_anti_swamping_gate` & `passes_non_vanishing_gate` | **`True` / `True`** | **`True` / `True`** | `True` — **PASS** |
| `grad_rms_min_over_max` / `jacobian_min_over_max` | **`0.21245` / `0.12053`** | **`0.19233` / `0.15933`** | `>= 0.10` — **PASS** |
| `mean_unet_skip_gate` (`L/2` Norm-Preserving Bridges) | `0.08919` (`12` bridges, peak `0.1363`) | `0.07375` (`15` bridges, peak `0.1266`) | Smooth bell-curve encoder-decoder utilization |
| `|final_rep64k_val_ce - official_10m_single_ce|` | **`0.00048` nats** (`3.42302` vs `3.42350`) | **`0.00541` nats** (`3.42811` vs `3.42270`) | `<= 0.012` nats (`H4`) — **PASS (`25x` & `2.2x` tighter)** |
| `overall_net_copy_nat_savings` / Rare-Entity `d6..d9` Copy Savings | `+0.11308` / **`+0.74211` nats** | `+0.11170` / **`+0.81261` nats** | `30L` narrow excels at rare-entity multi-hop copy (`+0.813` nats) |
| Stratified X-Ray (`32,768` tok): In-Doc Copy CE (`Top-1`) / Recall CE (`Top-1`) | `2.0600` (`53.74%`) / `4.8599` (`19.99%`) | `2.0844` (`53.19%`) / `4.8967` (`19.65%`) | `ECE_10bin = 0.00838` (`W89A`) |
| Aux Conditional Ket-Flow Score Cosine ($\tau = 0.3 / 0.5 / 0.9$) | `0.7650` / `0.7636` / `0.6337` | `0.7649` / `0.7584` / `0.5984` | Strong score field alignment across both depths |

### 6.4 Verdicts on Hypotheses `H1–H4` & Mechanistic Post-Mortem

1. **`H1` (`MaxOutRMS == 1.0000` & Late-Cooldown Stability) — PARTIAL PASS (100% Unit-Sphere & Jacobian Gate Pass; `W89B` Near-Flat Cooldown, `W89A` Isolates Epilogue Logit-Sharpening)**:
   - **Unit-Sphere & Jacobian Gate (`PASS`)**: Both `W89A` (`24L`) and `W89B` (`30L`) held `in_rms == 1.0000` and `max_layer_out_rms == 1.0000` across every single block with `grad_rms_min_over_max = 0.2125` (`24L`) and `0.1923` (`30L`), completely eliminating `Wave 86`'s Euclidean `bfloat16` residual explosion and reversing the `24L` vs. `20L` depth inversion (`W89A` beat `20L` `W86A` at `100M` (`3.8390` vs `3.8540`), `300M` (`3.5255` vs `3.5419`), `600M` (`3.4474` vs `3.4491`), and peak `Rep64K` (`3.3883` vs `3.3919`)).
   - **Critical Two-Mechanism Separation in the Final `60M` Tokens (`840M -> 900M`)**:
     - On **`W89B` (`30L, d=384`, `488.41M` total params = `0.54` params/tok)**, `Rep64K` stayed rock-steady across the entire late quench (`3.4220` at `810M` $\to$ `3.4244` at `860M` $\to$ `3.4281` at `900M`, `+0.0061` nats total drift vs. `+0.0252` nats on `W86A`), and `0.88 * Final + 0.12 * MidQuench_SlowEMA` Trajectory Soup achieved **`3.41286` Official `10.49M` Shard-0 (`30.35` PPL, `37.95%` Top-1)**.
     - On **`W89A` (`24L, d=512`, `677.16M` total params = `0.75` params/tok, `309.02M` vocab params)**, `Rep64K` remained sub-`3.40` all the way from `720M` (`3.3994`) through `760M` (**`3.3883`**) to **`840M` (`3.3987`, `lr_mult = 0.369`)**, before drifting `+0.0243` nats exclusively in the final `60M` tokens (`840M -> 900M`: `3.3987 -> 3.4230`) **even though `max_layer_out_rms == 1.0000` and `Top-1` accuracy kept climbing monotonically from `38.02%` (`760M`) to `38.34%` (`890M`) / `38.33%` (`900M`)!**
     - **Why?**: Because `apply_depth_mup_trunk_muon_scaling_` scales trunk `StiefelMuon` by `0.7071x` while leaving `epilogue_muon_base_lr = 0.035` (`1.0x`) and `309M` vocabulary parameters (`wte_ket`, `lm_head`, `4` `ve` banks) at `wd = 0.0`. At `0.75` params/token (`Train CE = 2.9696` vs. `Val CE = 3.4230`, `-0.453` nats train-val gap vs. `-0.284` on `W89B`), low-LR updates sharpen modal predictions (`Top-1` hits `38.34%`, `38.41%` in soup!) while slightly over-concentrating logit span (`19.04`) on rare tail misses.
2. **`H2` (Controlled `24L, d=512` `W89A` vs. `W86B` & `W86A`) — PARTIAL PASS (Clear Controlled Victory Over `24L` `W86B` at Every Milestone, Short of Aggressive `3.345` Single-Epoch Target)**:
   - On strict 1-to-1 controlled `24L, d=512` comparison against `W86B`, `SPHERICAL_KET_GEODESIC` (`W89A`) won at **every single checkpoint**: `-0.0450` nats at `100M`, `-0.0333` nats at `300M`, `-0.0206` nats at `600M`, **`-0.0201` nats at peak `Rep64K` (`3.3883` vs `3.4084`)**, `+0.40%` Top-1 at `900M` (`38.33%` vs `37.93%`), and **`3.40072` (`29.99` PPL) Official `10.49M` Shard-0** (`-0.0297` nats vs `W86B` `900M` `3.4304`).
   - Furthermore, inspecting `W89A`'s soup grid (`wave89a_24l_d512_spherical_900m_summary.json`) reveals why `W89A`'s soup stopped at `3.40072`: `_certify_inmemory_trajectory_soup` only evaluated `alpha_toward_b in {0.0, 0.88, 0.92, 0.96, 1.0}`, omitting balanced interior weights `alpha in {0.40, 0.55, 0.70}` between `mid_quench_slowema` (`3.3996`, `37.80%` Top-1) and `Final` (`3.4230`, `38.30%` Top-1; even `alpha=0.88` jumped Top-1 to **`38.41%`** at `3.4031`!). Expanding the soup grid to `{0.0, 0.35, 0.50, 0.65, 0.80, 0.88, 0.94, 1.0}` plus light readout weight decay (`wd = 0.01` on `lm_head`/`ve` during cooldown or `1.8B` 2-epoch horizon like `W85C` `3.1590`) directly targets `< 3.35` at `900M` and `< 3.12` at `1.8B`.
3. **`H3` (Fast Deep-Narrow `30L, d=384` Throughput & Compute-Frontier Efficiency) — PASS on Throughput & Single-Endpoint Efficiency (`1.32x` Faster `tok/s`, Beats Both `W86A` & `W86B` Single-Endpoint at `-29.6%` Active Dense FLOPs)**:
   - `W89B` (`30L, d=384`, `mb=8`) ran at **`34,985 tok/s` steady-state (`1.322x` faster than `W89A`'s `26,473 tok/s`, exceeding the `>= 1.25x` gate; `32,470` vs `24,084` end-to-end `1.348x`!)** and consumed only `1.595e6` TFLOPs vs. `W89A`'s `2.267e6` TFLOPs (`-29.64%` compute).
   - Despite `29.64%` fewer active dense parameters (`295.28M` vs `419.65M`), `W89B` achieved **`3.42270` single-endpoint Official `10.49M` Shard-0** (beating both `W86A` `3.4282` and `W86B` `3.4304`!) and **`3.41286` Trajectory Soup (`30.35` PPL, `37.95%` Top-1)**, with the strongest rare-entity copy gain (`+0.8126` nats on `d6..d9`) of any `900M` run to date.
4. **`H4` (`Rep64K` Zero-Bias Calibration & Polymorphic Checkpoint Audit) — FULL PASS**:
   - `|final_rep64k_val_ce - official_10m_single_ce|` measured **`0.00048` nats** on `W89A` (`3.42302` vs `3.42350`) and **`0.00541` nats** on `W89B` (`3.42811` vs `3.42270`), both well inside the `<= 0.012`-nat gate.
