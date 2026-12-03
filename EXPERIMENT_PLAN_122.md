# Experiment Plan 122 (Wave 102): `TorchTPU` (`v5e-1`) Pure-Quantum Execution, Unbounded Algebraic `beta`, Subspace-Factored Readout, CPU Fast/Slow EMA, & `d_c = 1024` Looped Architecture

**Status**: **COMPLETED — Milestones M1–M5 & Contingent P10 DONE; P11 Formally Deferred (AR Val CE > 3.50)**  
**Technical Roadmap Reference**: [`docs/WAVE101_PLUS_TECHNICAL_ROADMAP.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/WAVE101_PLUS_TECHNICAL_ROADMAP.md)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, `9` training shards = `900,000,000` tokens), AR-only, **zero-data-peek Step-0 legality**, evaluated mid-run on stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and at milestones (`65M / 200M / 350M`) on the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`.  
**Hardware Targets**: Primary: Google Colab **TPU `v5e-1`** (`197.0 TFLOP/s` BF16 peak, `16.91 GB` HBM, `47.0 GB` host RAM, PyTorch `TorchTPU` `torch.compile(..., backend="tpu")`, `torch.amp.autocast("tpu", dtype=torch.bfloat16)`). Secondary / Local: `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 peak).  
**Verified Wave 101 & `P0` `TorchTPU` Baseline Anchors**:
- **`w101_local_8l_d1024_beta64_200m`** (`Wave101ColabQuantumGPT`, `8L × d_c = 1024`, `355.69M` total / `205.70M` trunk / `103.08M` readout, unified `1×(32×32)` bipartite, `beta_span = 64.0`, zero cooldown): **`3.9592` Official `10.49M` FineWeb Shard-0 Val CE (`52.42` PPL, `31.86%` Top-1)** at `200.02M` tokens (`9,349.3 tok/s`, `11.02 GiB` VRAM, `51.82%` BF16 MFU on `RTX 5060 Ti`), with `beta_eff` saturating to **`82.77 / 86.63` (`95.5%`)**.
- **`w101_local_8l_d1024_beta128_250m_wsd`** (WSD continuation from `200M` with `beta_span = 128.0`, `128K` batch, linear WSD `1.00 -> 0.02` on `RTX 5060 Ti`): **`3.7306` Official `10.49M` FineWeb Shard-0 Val CE (`41.70` PPL, `34.12%` Top-1, `-0.2287` nats vs `200M` plateau `3.9592`)** and **`3.7311` `Rep64K`** at `250.09M` tokens (`step 2408`, `9,408.7 tok/s`, `10,893.8 MiB` VRAM, `0` NaNs), with `beta_eff` jumping from `82.77 -> 97.51 / 150.63` (`64.7%`) and `S(rho_A) = 2.958` nats (`purity_a = 0.0632`, `R_eff = 15.83 / 32`).
- **`P0` Live `TorchTPU` (`tpu_probe_v5e1`, `V5E1`)** (`Wave102TorchTPUWave101Model`, `8L × d_c = 1024, mb=4, T=1024`, `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256`):
  - `V_pad = 50,304` (`sync=10`, `120.90s`, `360` steps, `.cache/w101_torchtpu_v5e1_bench.json`): **`12,197.0 tok/s`** (`+30.5%` vs RTX 5060 Ti), **`42.208 TFLOP/s` (`21.425%` model MFU)** / **`52.913 TFLOP/s` (`26.860%` executed MFU at `4.3382` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `4.6067`/`56.187`/`28.522%` before the `use_reentrant=False` `EarlyStop` `w_down` correction)*, `compile_wall_s = 141.36s`, `CV = 0.168%`, `peak_hbm_gb = 16.8965` (`sync=2` `5s` smoke `.cache/w101_torchtpu_v5e1_smoke_sync2.json`: **`13,236.88 tok/s`**, **`57.424 TFLOP/s` / `29.149%` executed MFU**, `13.5483 GB`; Challenger's live `15s` reproduction: **`13,229.26 tok/s`**, **`23.238%` model MFU / `29.133%` executed MFU (`57.391 TFLOP/s`)**, **`13.5483 GB`**), `0` NaNs, `op_purity_passed = true`, `INT8_DELTA == 0.0`, `FlopCounterMode` parity `8.88e-5%` (`3.4605 GFLOPs/tok`).
  - `V_pad = 65,536` (`sync=4`, `30.72s`, `96` steps, `.cache/w101_torchtpu_v5e1_v65536.json`): **`12,801.16 tok/s`**, **`46.694 TFLOP/s` (`23.703%` model MFU)** / **`58.729 TFLOP/s` (`29.812%` executed MFU at `4.5878` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `4.8562`/`62.165`/`31.556%`)*, `compile_wall_s = 142.53s`, `CV = 0.051%`, `peak_hbm_gb = 16.6663`, `0` NaNs.
  - `--include-opt` (`StiefelMuon+AdamW`, `sync=2`, `20.19s`, `46` steps, `.cache/w101_torchtpu_v5e1_opt.json`): **`9,333.56 tok/s`**, **`32.299 TFLOP/s` (`16.395%` model MFU)** / **`40.491 TFLOP/s` (`20.554%` executed MFU at `4.3382` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `42.996`/`21.826%`)*, `compile_wall_s = 164.72s`, `loss 13.95 -> 0.1623`, `peak_hbm_gb = 12.8130`, `0` NaNs (`129.3 ms/step` opt overhead at `mb=4`, amortizing to `~2.6%` at `grad_accum=16`).
- **Critical Batch Probe** (`.cache/w101_critical_batch_probe.json` at `65.54M` tokens): **`95.7×` critical-batch disparity** across `phase_tables` ($\widehat{B}_{\text{simple}} = 334,361$), `trunk_muon` ($\widehat{B}_{\text{simple}} = 33,605$, `PolarExpress` cosine `0.679 @ 128K`), and `readout_head` ($\widehat{B}_{\text{simple}} = 3,495$).

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H6`)

### Motivation
Wave 101 proved that power-of-2 `8L × d_c = 1024` with unified `1×(32×32)` bipartite entanglement (`S(rho_A) = 2.9481` nats = `85.1%` of $\ln 32$) breaks `4.00` Official `10.49M` Val CE by `200M` tokens (`3.9592`, zero cooldown), while exposing four concrete bottlenecks that Wave 102 resolves cleanly under Rule 6:
1. **Six CUDA-Only Seams Blocking `TorchTPU` (`v5e-1`)**: `.is_cuda` / `torch.is_autocast_enabled()` guards dropping `PolarExpress` to uncompiled `float32`, `_eager_fat_born_attn` upcasting `Q, K, V` to `float32` before matmul, `@torch.library.custom_op("qdlblocks::wave96_tril_inv_complex")`, `Wave98MultiFockCEFn` (`no_grad` + `out=` + `addmm_`, which also undercounts `206.05M` FLOPs/tok in `FlopCounterMode`), `torch.bincount` in compiled graphs, and hardcoded CUDA runner syncs.
2. **Readout Sharpness Ceiling & Cubic Gradient Collapse**: Bounded `b_pos = b_raw * rsqrt(1 + b_raw^2)` hit `95.5%` ceiling (`82.77 / 86.63`) and attenuated `dbeta_eff / db_raw` by `25×` (`(1 + b_raw^2)^(-3/2)`).
3. **Dense Readout Noise Disparity & HBM Footprint (`103.08M` Params, `B_simple = 3,495`)**: A single `(50304, 2048)` readout matrix creates a `95.7×` batch-scale gap vs `phase_tables` and consumes `29.0%` of model parameters (`17.9%` of total FLOPs).
4. **Trajectory Noise & Effective Depth Under `16.91 GB` TPU HBM**: `2 × FP32` EMA (`2.85 GB`) exceeds `16.91 GB` TPU HBM headroom unless offloaded to CPU (`47.0 GB` RAM), and `12L × 1024` (`458.5M`) squeezes `16.91 GB` HBM—motivating a `d_c = 1024` looped core (`Prelude(1) + Core(2)^K + Coda(1)`).

### Falsifiable Hypotheses (`H1`–`H6`) — Verified Outcomes
- **H1 (`P0` & `M1` — `TorchTPU` Pure-PyTorch `v5e-1` BF16 Benchmark & TPU Flash-Born Kernel — COMPLETED)**: Eliminating the 6 CUDA-only seams in `src/qdlblocks/models/wave102_torchtpu_bench_helpers.py` (`3.4605` model / `4.3382` executed GFLOPs/tok at `V=50,304`) executed cleanly (`12,197.0 tok/s`, `21.425%` model / `26.860%` executed MFU at `V=50,304`; `12,801.16 tok/s`, `23.703%` / `29.812%` at `V=65,536`; `9,333.56 tok/s` w/ opt). In **`M1`**, `src/qdlblocks/kernels/tpu_pallas_born_attn.py` (`tpu_flash_born_attention`) eliminated `(B, H, q_chunk, T)` HBM materialization and resolved the uncheckpointed `18.08 GiB > 15.75 GiB` XLA OOM down to **`11.938 GiB`** (`19,269.9 tok/s`, `0` NaNs, `m1_target` `12/12` PASS).
- **H1b (`P0b` / `M2` -> Triggered Contingent `P10` `JAX/Pallas + Optax` — COMPLETED & PASS)**: In **`M2`**, `bench_wave102_pallas_mfu.py` (`--include-opt`, `sync=1`) reached **`21.097%` MFU** (`41.56 TFLOP/s`, `14,508.24 tok/s`, `15.4922 GB` HBM, `119.12s` compile in `.cache/w102_pallas_v5e1_opt_sync1_mfu.json`; Reviewer R2 live `21.065%` MFU), falling below the `P0b` gate (`mfu_pct >= 35.0%` and `compile_wall_s <= 300.0s`) and cleanly triggering **`P10` (`src/qdlblocks_jax/wave102_*`)**. Under **`P10`** (`jax.lax.scan` `grad_accum=8`, Pallas `Flash-Born` / `Compact-WY` / `Bipartite 32x32`), `bench_wave102_jax_pallas_mfu.py` achieved **`40.23%` MFU** (`79.253 TFLOP/s`, `27,666.37 tok/s`, `10.8613 GB <= 14.5 GB`, `56.104s` compile in `.cache/w102_jax_pallas_v5e1_opt_mfu.json`; R6 live TPU verification: **`40.259%` MFU**, `79.311 TFLOP/s`, `27,686.53 tok/s`, `53.158s` compile) and `T=2048` hit `39.941%` MFU (`10.8069 GB`, `27,003.33 tok/s`).
- **H2 (`P1` — Unbounded Algebraic Softplus `beta_eff` + Anti-Stall Ramp — VERIFIED)**: $\mathcal{A}_+(b_{\text{raw}})$ (`s = 0.50`, `beta_floor = 0.125 * beta_0`) + `100`-step freeze / `100..400` ramp scaled `beta_eff` smoothly from `22.6274 -> 35.73..37.25` (`65.54M`) and `88.68..93.37` (`250.02M` WSD) with `0` NaNs and `0` saturation ceiling; note absolute `250M` CE (`3.8574`–`3.9517`) stayed higher than unfactored `w101_250m_wsd` (`3.6742`–`3.7306`) due to the `73%`-smaller `St(2048, 512)` factored readout tradeoff.
- **H3 (`P2` — Stiefel Subspace-Factored Readout `2048 -> 512 -> 65,536` — VERIFIED)**: `Wave102UnboundedFactoredReadout` cut readout params by `~73%` (`103.1M -> 26.86M`/`33.55M`), cut total GFLOPs/tok (`3.4605 -> 2.8646` at `V=65,536`), and sustained **`27,568–27,662 tok/s`** (`2.09×–2.96×` vs `P0` `TorchTPU`), trading rare-tail capacity (`Zipf d7-d9 = 8.38–8.50` vs `w101` `7.17`) for throughput and `Ind@128` (`35.94%`).
- **H4 (`P3` & `P4` — CPU-Offloaded Fast/Slow EMA + `wave83` Spectral Soup + Zero-Backward Eval — VERIFIED)**: CPU `bfloat16`-staged Fast/Slow $S^1$ EMA ran at `0` extra TPU HBM, `alpha=0.5` `wave83` soups improved `Rep64K` on `3/4` arms (`arm4_p6@T=2048`: `3.913145 -> 3.908623`, `arm1@T=1024`: `3.938081 -> 3.935244`) and boosted `Ind@128` by `+4.7%..+7.8%`, and zero-backward `P4` TTT (`carry_plus_cal`) improved Official `10.49M` Val CE by **`-0.0254` to `-0.0831` nats** (`w101_250m_wsd`: `3.730586 -> 3.674159`; `arm1_soup`: `3.933482 -> 3.857436`; `arm4_p6_soup`: `3.951724 -> 3.868615`, `0` training-shard reads).
- **H5 (`P5` / `P6` / `P9` — Looped `d_c = 1024`, Wide TEBD `8.0×`, `P6` `T=2048`, & Depth-12 — MIXED / DEPTH-12 ABORTED)**:
  - **`P6` (`512->1024->2048`, `<= 3` buckets)**: `arm4_p6` achieved **`3.9130` `Rep64K`** (`long_pos=3.8702` vs `short_pos=3.9558`) and **`3.907969` Official `10.49M`** native `T=2048` baseline (`combo_final`: `3.919147`).
  - **`TEBD 8.0×` (`P5`)**: `arm3` matched `arm1` on `Rep64K` (`3.9384` vs `3.9380` at `250M`), while `combo` (`tebd_8x + P6`) achieved `3.9212` `Rep64K` / `3.919147` `10.49M`.
  - **`Looped K=3` (`P5`)**: Screened at `65.54M` (`4.6181` raw / `4.5317` EMA `Rep64K` vs `arm1` `4.5489` / `4.4140` at `202.31M` params).
  - **Depth-12 (`unlooped_12l` `P9` & `looped_k5` `P5`)**: Unrematted probes exceeded `14.5 GB` (`14.7725 GB`, `14.8842 GB`) and diverged to `bf16` NaNs early (Step `175` `unlooped_12l`, Steps `50–75` `looped_k5`), cleanly aborted and documented as requiring `1/sqrt(L)` residual scaling / LR adjustment.
- **H6 (Compliance, Downstream Harness, `P8`, `P11`, & Iso-FLOP Anchor — VERIFIED)**: `167/167` E2E + `64/64` unit tests + `AST --strict` + `verify_agent_compliance.py` (`33/33` frozen hashes untouched) + Stage 5C (`CLEAN`/`APPROVE`/`CONFIRM`) passed. `200M` Iso-FLOP `CompiledLeaderboardClassicalGPT` (`666.652M` params, `op_purity_exempt: true`) hit **`3.925854` Official `10.49M`** (`3.9214` `Rep64K`), beaten by Quantum `arm4_p6_soup@T=2048` (`3.907969`) and `P4` `carry_plus_cal` (`3.857436`–`3.887481`), while `arm1_soup` hit **`35.94%` `Ind@128`** (**23×** Classical `1.56%`). `P8` confirmed `int8_delta = 0.0` (`0.000000` nats on `arm4_p6_final.pt`) and FP8 `0.00061 <= 0.005` nats drift. **`P11` (`K=4` MTP) is formally deferred** (`3.857436 > 3.50`).

---

## 2. Planned Changes & Experimental Matrix (Rule 6: Clean Flag-Free Wave 102 Modules)

1. **`scripts/bench_wave101_torchtpu_mfu.py`, `src/qdlblocks/models/wave102_torchtpu_bench_helpers.py`, & `tests/test_wave101_torchtpu_bench_unit.py`** *(COMPLETED `P0` Deliverable)*:
   - Clean, flag-free `TorchTPU` benchmark (`FlopCounterMode` parity `8.88e-5%` at `3.4605` model / `4.3382` executed GFLOPs/tok); `wave102_torchtpu_bench_helpers.py` kept frozen/untouched at `987`/`989` SLOC.
2. **`src/qdlblocks/kernels/tpu_pallas_born_attn.py` & `tests/test_wave102_pallas_born_attn_unit.py`** *(COMPLETED `M1` Deliverable)*:
   - VMEM-tiled split-`(re, im)` `bfloat16` `<BOS>`-isolated $p=2$ Flash-Born attention (`TpuBornAttnConfig`, `tpu_flash_born_attention`), Rule-9 `<= 7` saved tensors, single-pass backward (`bwd_bmm/fwd_bmm = 2.667 <= 3.05`), `(denom > vac_eps)` clamped bwd, resolving `18.08 GiB` OOM down to `11.938 GiB` uncheckpointed `8L` (`19,269.9 tok/s`, `0` NaNs).
3. **`src/qdlblocks/layers/wave102_unbounded_factored_readout.py`, `src/qdlblocks/optim/wave102_xla_optimizers.py`, & `scripts/bench_wave102_pallas_mfu.py`** *(COMPLETED `M2` Deliverables)*:
   - `Wave102UnboundedFactoredReadout` ($\mathcal{A}_+$, `St(2048, 512)`, `V_pad in {50304, 65536}`, CUDA `float8_e4m3fn` `_CudaFp8LinearFn`, pre-norm INT8 STE `INT8_DELTA == 0.0`), `Wave102XLAStiefelMuon` + `Wave102CPUEmaOffloader` + `blend_wave102_spectral_soup`, and `bench_wave102_pallas_mfu.py` (`21.097%` MFU @ `sync=1` -> triggered contingent `P10`).
4. **Contingent `P10` `JAX/Pallas + Optax` Stack (`src/qdlblocks_jax/wave102_pallas_kernels.py`, `src/qdlblocks_jax/wave102_pallas_quantum_gpt.py`, `src/qdlblocks_jax/wave102_optax_muon.py`, `scripts/bench_wave102_jax_pallas_mfu.py`, `scripts/run_wave102_jax_pallas_scaling.py`, `configs/wave102_jax_v5e1_stage5a.json`, `tests/test_wave102_jax_pallas_unit.py`)** *(COMPLETED `P10` & `M5` Deliverables)*:
   - Native Pallas VMEM `Flash-Born`, `Compact-WY`, and `Bipartite 32x32` kernels, Flax/Equinox-free pytree model with bidirectional `.pt` bridge (`<= 0.000145` nats `Rep64K` parity), and `jax.lax.scan` `grad_accum=8` `StiefelMuon` + `Optax AdamW` + CPU $S^1$ EMA (`40.23%` saved / `40.259%` R6 live MFU w/ opt, `10.8613 GB` HBM).
5. **`src/qdlblocks/models/wave102_xla_and_looped_quantum_gpt.py`, `scripts/run_wave102_tpu_and_gpu_scaling.py`, `configs/wave102_tpu_v5e1_fleet.json`, & `tests/test_wave102_xla_looped_and_readout_unit.py`** *(COMPLETED `M4` Deliverables)*:
   - Flag-free `{unlooped_8l, looped_k3, looped_k5, unlooped_12l} x {dense_4x, tebd_8x}` PyTorch/XLA model + progressive `(8, 512) -> (4, 1024) -> (2, 2048)` runner + `P12` `1x(32x32)` bipartite guard.
6. **`scripts/eval_wave102_test_time_and_downstream.py`, `scripts/eval_downstream_ar.py`, `scripts/run_wave102_classical_anchor_gpu.py`, `scripts/eval_wave102_p8_fp8_and_soup.py`, & `tests/test_wave102_m5_classical_and_p8_unit.py`** *(COMPLETED `M3` & `M5` Deliverables)*:
   - Zero-backward `P4` `<BOS>`-reset carry + disjoint-dev scalar calibration, `P7` 6-metric downstream AR suite, `200M` Iso-FLOP `CompiledLeaderboardClassicalGPT` GPU anchor (`op_purity_exempt: true`), and `P8` FP8/INT8 + `wave83` spectral soup tool.

### Wave 102 Experimental Matrix & Verified Stage 5A/5B/5C Outcomes (`d_c = 1024`, `1×(32×32)` Bipartite, `512`-Phase Read-In, `VE-128`)

| Arm / Run | Topology & Regime | Tok/s | MFU / Peak HBM | `Rep64K` Val CE (EMA) | Official `10.49M` Baseline (`P4` TTT `carry+cal`) | Key Telemetry / Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`w102_p0_torchtpu_gate`** (`TorchTPU`) | `8L dense_4x` (`ckpt`, `V=50304/65536`) | `12,197–12,801` (`9,334` w/ opt) | `21.43–23.70%` / `13.55–16.90 GB` | — | — | **DONE (`P0`)** (`0` NaN, triggered `M1` & `M2`) |
| **`w102_m1_flash_born`** (`TorchTPU`) | `8L dense_4x` unckpt (`mb=4, T=1024`) | `19,269.9` | `11.938 GiB` | — | — | **DONE (`M1`)** (Resolved `18.08 GiB` OOM) |
| **`w102_m2_p0b_opt_sync1`** (`TorchTPU`) | `8L dense_4x` + Factored + Opt | `14,508.2` | `21.097%` (`21.065%` R2) / `15.49 GB` | — | — | **DONE (`M2`)** (`p10_triggered=true`) |
| **`w102_p10_jax_opt_gate`** (`JAX/Pallas`) | `8L dense_4x` + `ga=8` + Pallas | `27,666–27,687` | **`40.23%`** (`40.259%` R6) / **`10.8613 GB`** | — | — | **PASS (`P10`)** (`53.2–56.1s` compile, `0` NaN) |
| **`s5a_arm1`** (`65.54M` screen) | `8L dense_4x, T=1024` | `27,662.0` | `40.22%` / `10.8613 GB` | `4.5489` (`4.4140`) | — | `beta_eff=22.63->36.54`, `43.58m` |
| **`s5a_arm2`** (`65.54M` screen) | `looped_k3, dense_4x, T=1024` (`202.31M`) | `24,025.8` | `36.06%` / `<14.5 GB` | `4.6181` (`4.5317`) | — | `beta_eff=22.63->36.51`, `49.14m` |
| **`s5a_arm3`** (`65.54M` screen) | `8L tebd_8x, T=1024` | `24,963.2` | `36.30%` / `<14.5 GB` | `4.5640` (`4.4339`) | — | `beta_eff=22.63->35.73`, `47.79m` |
| **`s5a_arm4`** (`65.54M` screen) | `8L dense_4x, P6 512->1024->2048` | `27,655.9` (`27,038`@`2048`) | `39.99%` / `10.8069 GB` | `4.5984` (`4.4460`) | — | `short=4.6351` / `long=4.5616` (`-0.0735`) |
| **`s5b_arm4_p6_soup`** (`250.02M` WSD) | `8L dense_4x, P6 512->1024->2048` | `27,567.8` (`27,007`@`2048`) | `39.95%` / `10.8069 GB` | **`3.908623`** (`final=3.9130`) | **`3.907969`** (`T=2048`) / (`3.868615` `T=1024` TTT) | **`3.8347` `Rare-Rep`**, `beta_eff=93.37`, `166.36m` |
| **`s5b_combo`** (`250.02M` WSD) | `8L tebd_8x, P6 512->1024->2048` | `24,882.5` (`24,432`@`2048`) | `36.14%` / `12.7039 GB` | `3.921217` (`3.9212` JAX) | **`3.919147`** (`T=2048`) / (`3.887481` `T=1024` TTT) | `beta_eff=89.64`, `182.59m` |
| **`s5b_arm1_soup`** (`250.02M` WSD) | `8L dense_4x, T=1024` | `27,655.1` | `40.21%` / `10.8613 GB` | `3.935244` (`final=3.9380`) | `3.933482` (**`3.857436`** `P4` TTT) | **`35.94%` `Ind@128`** (**23×** Classical), `beta_eff=92.13` |
| **`s5b_arm3_soup`** (`250.02M` WSD) | `8L tebd_8x, T=1024` | `24,970.3` | `36.31%` / `<14.5 GB` | `3.936413` (`final=3.9384`) | `3.940016` (`3.865605` `P4` TTT) | `18.75%` `Ind@256`, `beta_eff=88.68` |
| **`s5b_depth12`** (`P9` & `P5` `k5`) | `unlooped_12l` / `looped_k5` | — | `14.7725` / `14.8842 GB > 14.5` | — | — | **ABORTED** (`bf16` NaNs @ Step `175` / `50–75`) |
| **`w102_classical_iso_200m`** (`RTX 5060 Ti`) | `CompiledLeaderboardClassicalGPT` (`24L d=1152`, `666.65M`) | `7,020.4` | `11.7244 GB` VRAM | `3.9214` | `3.925854` (`50.70` PPL, `33.56%` Top-1) | **`op_purity_exempt: true`**, `Ind@128=1.56%` |
| **`w102_p11_mtp_k4`** (`Gate <= 3.50`) | `K=4` MTP + `32`-Token Superposition | — | — | — | — | **FORMALLY DEFERRED** (`3.857436 > 3.50`) |
| **`w102_p12_bipartite_guard`** | `64x64` / `128x128` @ `d_c=1024` | — | — | — | — | **DROPPED** (Enforced `1x(32x32)` guard) |

**Preserved Accuracy & Comparison Caveats (Challenger Verified)**:
1. **Quantum Step-0 Prior vs. Classical Uniform**: Quantum Step-0 Val CE is `9.6766` (`9.6779` `arm2`) from the zero-data BPE-rank Zipf prior `_np_zipf_povm_theta` (`0..50256` indices only), whereas Classical Step-0 is `10.8249` ($\ln 50257$); both satisfy strict `zero_data_peek_verified=True`.
2. **`final_kraus_stiefel_err=0.0` Logger Default**: JSON logs record `0.0` when `kraus_stiefel_err` is not passed to `StandardizedExperimentLogger`; direct measurement on Stage 5B `.pt` tensors shows bounded soft-retraction error (`0.0414–0.1592` post-WSD; `0.264–0.577` constant LR).
3. **Classical (`200M`) vs. Quantum (`250M`) Token Horizon**: Classical Anchor (`200.02M` tokens, `T=1024`) hit `3.925854` Official `10.49M` (`3.9214` `Rep64K`). At `200.02M` pre-cooldown (`lr_mult=1.0`), Quantum `Rep64K` was `4.2395–4.2500`; at `250.02M` WSD (`T=1024` baseline), Quantum (`3.9335–3.9630`) trails Classical (`3.925854`), while Quantum native `T=2048` (`3.9080`, `3.9191`) and `P4` `carry_plus_cal` (`3.8574–3.8875`) beat Classical (`3.925854` and `3.9214`).
4. **`P8` FP8 Scope**: `eval_wave102_p8_fp8_and_soup.py p8-verify` (`loss_drift_nats = 0.00061 <= 0.005`, `0.9941x`) tests a fresh synthetic readout, whereas Challenger verified **`0.000000` nats INT8-STE drift (`int8_delta = 0.0`)** directly on real `arm4_p6_final.pt` weights + FineWeb tokens.
5. **`P7` Offline MC Fallback & Local JAX**: `LAMBADA`/`HellaSwag`/`PIQA`/`ARC-Easy` used `offline_fallback` (`4–8` ex) matching `w101`; `Induction/MQAR` and `Rare-Repetition/Zipf` (`524K`/`4M`) are full-scale. Local `.venv` lacks `jax`, so local compliance used `--skip-runtime-g4` paired with saved live TPU StableHLO/purity JSONs.

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `TPU_V5E1_BF16_PEAK_TFLOPS` | `197.0` | `wave102_torchtpu_bench_helpers.py` / `bench_wave101_torchtpu_mfu.py` | Google Cloud TPU `v5e-1` BF16 systolic MXU roofline (`16.91 GB` HBM) |
| `DEFAULT_SYNC_INTERVAL` | `4` | `bench_wave101_torchtpu_mfu.py` | Prevents TorchTPU async HBM allocator queuing (`sync=10` pushed `13.55 -> 16.90 GB`; target `2..4` via `torch.accelerator.synchronize()`) |
| `WAVE102_POW2_VOCAB_PAD` | `65_536` | `wave102_torchtpu_bench_helpers.py` | MXU-aligned `2^16` vocab padding (`12,801 tok/s`, `23.70%` model / `29.81%` exec MFU, `CV=0.051%` vs `50304`) |
| `WAVE102_BETA_FLOOR_FRAC` | `0.125` | `wave102_unbounded_factored_readout.py` | Strict algebraic positivity floor `beta_floor = 0.125 * beta_0` (`2.828` at `d_c=1024`) |
| `WAVE102_BETA_SLOPE_SCALE` | `0.50` | `wave102_unbounded_factored_readout.py` | Linear-asymptote slope `s = 0.50` giving constant `d(beta_eff)/d(b_raw) -> 19.80` |
| `WAVE102_BETA_FREEZE_STEPS` | `100` | `run_wave102_tpu_and_gpu_scaling.py` | Freeze `beta_raw` during linear LR warmup (`0–6.5M` tok) to stop early-noise stall |
| `WAVE102_BETA_RAMP_END_STEP` | `400` | `run_wave102_tpu_and_gpu_scaling.py` | Ramp `beta_raw` LR `0.25x -> 1.0x` over steps `100..400` after trunk aligns |
| `WAVE102_FACTORED_SUBSPACE_DIM` | `512` | `wave102_unbounded_factored_readout.py` | Stiefel readout rank `St(2048, 512)` cutting head params `73%` (`103.1M -> 27.9M`) |
| `WAVE102_EMA_UPDATE_EVERY` | `16` | `wave102_xla_optimizers.py` / `wave102_optax_muon.py` / `run_wave102_tpu_and_gpu_scaling.py` | Amortizes `0.71 GB` `bfloat16` D2H EMA transfer to `<= 1.5%` step wall (`0` extra HBM) |
| `WAVE102_EMA_FAST_TAU_TOKENS`, `WAVE102_EMA_SLOW_TAU_TOKENS` | `8_000_000.0`, `32_000_000.0` | `wave102_xla_optimizers.py` / `wave102_optax_muon.py` | Token-invariant Fast/Slow CPU EMA horizons (with FP32 $S^1$ circular `(cos,sin)` phase EMA) |
| `WAVE102_LOOPED_CORE_LAYERS` | `2` | `wave102_xla_and_looped_quantum_gpt.py` | `Prelude(1) + Core(2)^K + Coda(1)` (`K=3` gives `8` eff. layers, `K=5` gives `12`) |
| `DEFAULT_PROGRESSIVE_BUCKETS` / `STATIC_PROGRESSIVE_BUCKETS` | `((8, 512), (4, 1024), (2, 2048))` | `run_wave102_tpu_and_gpu_scaling.py` / `run_wave102_jax_pallas_scaling.py` | Caps XLA HLO recompiles at `<= 3` static `(mb, T)` shapes |
| `BORN_QUARTIC_GRAD_COEFF` | `4.0` | `tpu_pallas_born_attn.py` (`WAVE102_BORN_QUARTIC_GRAD_COEFF` in `wave102_pallas_kernels.py`) | Exact quartic $p=2$ Born backward derivative multiplier $4 c (c_{\text{re}}^2 + c_{\text{im}}^2)$ |
| `WAVE102_HOMODYNE_NEG_CUTOFF` | `-16.0` | `wave102_pallas_quantum_gpt.py` | Rational homodyne negative cutoff preventing `bfloat16` underflow/NaN |
| `WAVE102_HOMODYNE_UP_SWITCH` | `1000.0` | `wave102_pallas_quantum_gpt.py` / `wave102_unbounded_factored_readout.py` | Rational homodyne log-space rescaling switch preventing `up**8` FP32 overflow |
| `WAVE102_SAFE_DIV_FLOOR` | `1.0e-37` | `wave102_pallas_quantum_gpt.py` / `wave102_unbounded_factored_readout.py` | TPU FTZ-safe denominator floor preserving nonzero gradients in `bfloat16`/`float32` |
| `WAVE102_POLAR_FROB_MARGIN` | `1.01` / `1.05` | `wave102_unbounded_factored_readout.py` (`1.01`) / `wave102_optax_muon.py` (`1.05`) | Frobenius norm safety margin in quintic Polar Express orthogonalization |
| `WAVE102_MUON_MAX_CHUNK_K` | `2` | `wave102_xla_optimizers.py` | Bounds `StiefelMuon` XLA parameter chunking to prevent register spill |
| `WAVE102_DEFAULT_DC`, `WAVE102_LOOPED_K3`, `WAVE102_LOOPED_K5`, `WAVE102_UNLOOPED_12L` | `1024`, `3`, `5`, `12` | `wave102_xla_and_looped_quantum_gpt.py` | Default Hilbert width `d_c=1024` and topology loop counts (`K=3, 5`, `12L`) |

---

## 4. Testing & Verification Gates (Verified Pass)

1. **Static AST, Plan, Custom Autograd, & Frozen-Hash Compliance Gates (Local CPU, `CUDA_VISIBLE_DEVICES=""`)**:
   - `scripts/verify_plan.py --plan-num 122 --skip-pytest --json-out .cache/verify_plan122.json`: **PASS** (`overall_pass=True`).
   - `scripts/ast_signature_and_length_linter.py --strict` across all Wave 102 files (`33/33` + `test_wave101_torchtpu_bench_unit.py`): **PASS** (`<= 1,000` SLOC, `<= 8` args, `<= 40` nested SLOC).
   - `scripts/custom_autograd_efficiency_linter.py --paths src/qdlblocks/kernels/tpu_pallas_born_attn.py src/qdlblocks/layers/wave102_unbounded_factored_readout.py`: **PASS** (`0` violations).
   - `scripts/verify_agent_compliance.py --frozen-baseline .cache/frozen_legacy_hashes.json --skip-runtime-g4`: **PASS** (`6/6` gates, `33/33` frozen legacy hashes intact, `0` edits to Waves 95–101).
2. **CPU Unit & E2E Acceptance Suites (`CUDA_VISIBLE_DEVICES=""`)**:
   - `pytest -v tests/test_wave102*.py tests/test_wave101_torchtpu_bench_unit.py`: **PASS (`64 passed, 0 failed, 0 skipped`)**.
   - `pytest -v tests/e2e_wave102`: **PASS (`167 passed, 0 failed, 0 skipped, 0 warnings`**, `3` deselected `live_hardware`).
3. **Stage 5C Independent Verification & Cleanup Gate**:
   - **Auditor (`CLEAN`)**, **Reviewer (`APPROVE`)**, **Challenger (`CONFIRM`)** (`sub_orch_m5/handoff.md`), with **`/home/festivity/.local/bin/colab ls` == `0` active sessions** and local `RTX 5060 Ti` idle.

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/bench_wave101_torchtpu_mfu.py` *(COMPLETED `P0` `TorchTPU` forward/backward & MFU benchmark — also executes `P0b`)*
- `scripts/wave101_critical_batch_and_polar_cosine_probe.py` *(re-run on `w102_arm2_factored512_ema` to verify `readout_head` $\widehat{B}_{\text{simple}} \ge 15,000$)*
- `scripts/colab_fleet.py launch / status / harvest --manifest configs/wave102_tpu_v5e1_fleet.json`
- `scripts/monitor_colab_runs.py --once` (and `--serve` on `127.0.0.1:8765`)
- `scripts/modded_nanogpt_10m_per_decile_ce_breakdown.py` (Zipf decile NLL comparison vs Iso-FLOP classical anchor)
- `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`

### 5.2 Built / Implemented Scripts
1. **`scripts/bench_wave101_torchtpu_mfu.py`** (`P0`), **`scripts/bench_wave102_pallas_mfu.py`** (`M2` P0b gate), & **`scripts/bench_wave102_jax_pallas_mfu.py`** (`P10` gate): Reproducible TPU `v5e-1` BF16 MFU, compile-wall, HBM, StableHLO/TorchDispatch op-purity, `INT8_DELTA == 0.0`, and `.pt` parity benchmarks.
2. **`scripts/run_wave102_tpu_and_gpu_scaling.py`** (`M4`), **`scripts/run_wave102_jax_pallas_scaling.py`** (`P10` `M5` TPU runner), & **`scripts/run_wave102_classical_anchor_gpu.py`** (`P7` `200M` GPU anchor): Official `FineWeb` progressive-context (`512->1024->2048`) trainers with strict zero-data-peek Step-0 legality, CPU $S^1$ EMA, and `configs/wave102_tpu_v5e1_fleet.json` / `configs/wave102_jax_v5e1_stage5a.json`.
3. **`scripts/eval_wave102_test_time_and_downstream.py`** (`P4`), **`scripts/eval_downstream_ar.py`** (`P7`), & **`scripts/eval_wave102_p8_fp8_and_soup.py`** (`P8` + `wave83` soup): Zero-backward causal `<BOS>`-reset carry + disjoint-dev scalar calibration, 6-metric downstream AR suite, and FP8/INT8 + spectral soup CLI.

### 5.3 `Nice-to-Have` Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/colab_fleet.py push-code --session` / `--validate-manifest` & `scripts/colab_push_and_exec.py`** *(Surfaced by Worker 1 & M1/P10 Friction)*: Single-session code sync, pre-launch manifest flag validation, and deterministic `tar.xz` push + kernel restart.
2. **`scripts/m_gate.py` & `/dev/vfio/0` PJRT Lock Check Helper** *(Surfaced by M4/P10 Friction)*: One-command milestone verification (`AST --strict` + `verify_agent_compliance.py` + `custom_autograd_efficiency_linter.py` + `pytest`) and remote TPU `/dev/vfio/0` lock check before `bench_wave102_*`.
3. **Centralized Offline HF Dataset Cache Helper & `--auto-vram-batch`** *(Surfaced by M3/M5 Friction)*: Offline `LAMBADA`/`HellaSwag`/`PIQA`/`ARC-Easy` caching and automatic `micro_batch`/`grad_accum` VRAM sizing on `16 GB` GPUs.
4. **`scripts/torchtpu_xla_hlo_recompile_and_op_audit.py`**, **`scripts/readout_beta_and_grad_noise_trajectory_auditor.py`**, & **`scripts/cpu_ema_and_spectral_soup_posthoc_evaluator.py`**: Post-hoc XLA bucket compile auditing, $\beta_{\text{eff}}(t)$/$\widehat{B}_{\text{simple}}(t)$ tracking, and multi-checkpoint EMA/soup sweeps.
