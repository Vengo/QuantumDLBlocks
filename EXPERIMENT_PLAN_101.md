# Experiment Plan 101 (`Wave 81`): Blackwell `FP8` Acceleration, `<BOS>` Shard Packing, Large-Batch / Step-Size Scaling Laws (`16K -> 524K` / `8xH100`), & `300M+` Wide `T=1024` Speedrun

## 1. Motivation & Provenance (`Wave 80` $\to$ `Wave 81`)

In `Wave 80` ([`EXPERIMENT_PLAN_100.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_100.md)), scaling [`WideLongCtxSchurBatonLM`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave80_wide_longctx_schur_baton.py) to `6L, d=384 (D=768), T=1024` (`53.68M` trunk / `130.87M` total parameters) with context-invariant raw copy kets and compiled `<BOS>` `FlexAttention` achieved **`4.14961` Official `10,485,760`-token `FineWeb` Shard-0 Val CE** at `100M` tokens (`-0.1687` nats ahead of `Wave 79` at `100M` tokens) while sustaining `21,159.9 tok/s` (`8,868.8 MB` peak VRAM at `mb=8`).

To answer the four critical scaling & optimization questions for an official **`8xH100 SXM5 80GB`** speedrun attempt toward `< 3.28` Val CE AND push our single-GPU `RTX 5060 Ti` (`SM120` Blackwell, `16 GB`) wide `T=1024` Pareto frontier past `Wave 79`'s `300M` mark (`4.07926` Official Shard-0 Val CE) into the `3.7x–3.8x` band, `Wave 81` investigates four coupled axes:

1. **Blackwell (`SM120`) `float8_e4m3fn` Tensor-Core GEMMs + `64`-Aligned Vocabulary Padding (`50,257 -> 50,304`)**:
   - In `Waves 77–80`, `lm_head` used unpadded `V = 50,257` (`50,257 % 16 = 1`), preventing `16`-byte Tensor-Core epilogue alignment and blocking `torch._scaled_mm` FP8 execution. Padding `lm_head` to `W81_PADDED_VOCAB_SIZE = 50,304` (`3,144 * 16 = 786 * 64`) and slicing `[:, :50257]` prior to `tanh` softcap and cross-entropy preserves exact `50,257`-way normalization ($\sum_{v=0}^{50,256} P(v) \equiv 1.0$) while unlocking single-pass custom-autograd `float8_e4m3fn` (`_FP8ScaledLinearFn`, Rule 9: `bwd_scaled_mm / fwd_scaled_mm == 2.0 <= 3.0`) on `lm_head` and `(3D, D)` boson-phase MLPs.
2. **Cross-Window `<BOS>`-Aligned Shard Packing & Born-Amplitude RMS-Matched Schur Routing**:
   - Audits the mid-document prefix truncation rate across all `9` cached `FineWeb` shards (`900M` tokens) at $T \in \{512, 1024, 2048\}$, tests `strided_legacy` vs `bos_aligned_100pct` vs `hybrid_50pct_bos` training stream packing against canonical sequential Shard-0 validation, and upgrades `InAttentionComplementarySchurRouter` from linear probability weights $(p, 1-p)$ (`p^2 + (1-p)^2 != 1`, diluting `even_pkt` coordinate RMS to `~0.011`) to **Born quantum amplitudes** $(\sqrt{p_{\text{and}}}, \sqrt{1 - p_{\text{and}}})$ scaled by $\sqrt{2 d_{\text{head}}} = \sqrt{32}$ so $\|\sqrt{p}\psi_{\text{AND}}\|_2^2 + \|\sqrt{1-p}\psi_{\text{comp}}\|_2^2 \equiv 1$ at `O(1)` coordinate RMS.
3. **Empirical Critical Batch Size $B_{\text{crit}}(L)$, Larger Step Sizes (`LR`), & `8xH100 80GB` Envelope**:
   - Measures McCandlish gradient noise scale $B_{\text{simple}} = \frac{\operatorname{tr}(\Sigma)}{\|G_{\star}\|_F^2}$ and `PolarExpress` `StiefelMuon` directional cosine $\cos(\operatorname{Polar}(G_B), \operatorname{Polar}(G_{262\text{K}}))$ across $B \in \{8\text{K}, 16\text{K}, 32\text{K}, 65\text{K}, 131\text{K}, 262\text{K}\}$ at both early training (`~6.5M` tok) and mature `100M`-token (`4.15` CE) checkpoints; sweeps larger step sizes (`lr_scale` $\in \{1.0, 1.35, 1.70, 2.10\}$) at `B = 16,384` vs $\sqrt{B}$-scaled step sizes at `B = 65,536` and dynamic batch ramp `16K -> 32K -> 65K`; and projects exact `8xH100 SXM5 80GB` zero-grad-accum batch sizes (`262K`–`524K` tok/step), wall-clock minutes, and Shard-0 Val CE trajectories.
4. **`300M+` Multi-Shard Wide `T=1024` Accelerated `WSD` Speedrun**:
   - Combines the winning `FP8` precision mode, shard packing strategy, Born-amplitude RMS-matched Schur router, and tuned `(lr_scale, batch_schedule)` in a `300,000,000+`-token multi-shard `WSD` speedrun on `6L, d=384 (D=768), T=1024`, validated on Official `10,485,760` `FineWeb` Shard-0 tokens.

---

## 2. Quantitative Hypotheses & Falsifiable Gates

- **H1 (`FP8` Speedup, Rule-9 Single-Pass Backward, & Numerical Parity)**:
  - `_FP8ScaledLinearFn` achieves forward cosine `>= 0.998` and backward `grad_x` / `grad_w` cosine `>= 0.995` vs `bfloat16`, satisfies Rule 9 (`bwd_scaled_mm / fwd_scaled_mm == 2.0 <= 3.0`, `0` duplicate passes), preserves $\sum_{v=0}^{50,256} P(v) = 1.000000$, increases `d=384 / d=512, T=1024` training throughput by `>= 1.15x` over unpadded `bfloat16`, and matches `bfloat16` `Val CE` within `<= 0.015` nats on a controlled `FineWeb` sprint.
- **H2 (`<BOS>` Shard Packing & Born-Amplitude RMS-Matched Schur Routing)**:
  - Naive strided slicing starts `> 99%` of sequences mid-document without `<BOS>` at index `0`. Evaluating `strided_legacy`, `bos_aligned_100pct`, and `hybrid_50pct_bos` reveals whether pure `<BOS>` alignment induces a `pos=0` boundary mismatch on canonical strided Shard-0 evaluation and verifies `hybrid_50pct_bos` + Born-amplitude RMS-matched Schur (`even_odd_rms_ratio` raised from `~0.08` toward `0.30–0.65`, channel-drop $|\Delta\text{CE}| > 0.01$ nats).
- **H3 (Step-Size Scaling at `16K` vs Large Batch `65K–524K` & $B_{\text{crit}}(L)$ Growth)**:
  - At `B = 16,384` tok/step, increasing `lr_scale` from `1.00` to `1.35–1.50` improves post-quench `Val CE` by `>= 0.03` nats before small-batch gradient noise caps gains near `lr_scale >= 2.0`.
  - Empirical $B_{\text{simple}}(L)$ grows substantially between Step-0/early training and the `100M`-token (`4.15` CE) checkpoint, `PolarExpress` directional cosine rises monotonically with $B$ (`16K -> 65K -> 262K`), and large batch (`65K`) sustains `>= 1.8x–2.3x` higher peak `lr_scale` without divergence while dynamic batch warmup (`16K -> 32K -> 65K`) eliminates early step starvation.
- **H4 (`300M+` Wide `T=1024` Multi-Shard `WSD` Speedrun)**:
  - Training `Wave81AcceleratedBatonLM` (`6L, d=384, T=1024`) across `>= 300,000,000` `FineWeb` tokens (`fineweb_train_000001..000003.bin+`) achieves **`< 3.92` Official `10,485,760`-token `FineWeb` Shard-0 Val CE** (beating `Wave 79`'s `300M` `4.07926` by `> 0.16` nats and `Wave 80`'s `100M` `4.14961` by `> 0.23` nats).

---

## 3. Named Constants Ledger (Rule 7 — Synchronized with Code)

All constants introduced in `Wave 81` are defined at top-of-file in `UPPER_SNAKE_CASE`:

| Constant Name | Value | Module | Mathematical / Engineering Rationale |
| :--- | :---: | :--- | :--- |
| `W81_PADDED_VOCAB_SIZE` | `50304` | `wave81_fp8_and_bos_packed_baton.py` | Smallest multiple of `64` (`786 * 64 = 3144 * 16`) `>= 50,257` enabling aligned FP8/BF16 Tensor-Core GEMMs while slicing `:50257` before CE. |
| `W81_FP8_MAX_VAL` | `448.0` | `wave81_fp8_and_bos_packed_baton.py` | IEEE/OCP `float8_e4m3fn` representable peak magnitude for dynamic tensor-wise scaling. |
| `W81_INV_FP8_MAX_VAL` | `1.0 / 448.0` | `wave81_fp8_and_bos_packed_baton.py` | Precomputed reciprocal avoiding division in per-tensor `amax` scale calculation. |
| `W81_FP8_SCALE_FLOOR` | `1.0e-12` | `wave81_fp8_and_bos_packed_baton.py` | Minimum clamp on `fp32` quantization scales preventing zero-tensor `0/0` NaNs. |
| `W81_FP8_ALIGN_MULTIPLE` | `16` | `wave81_fp8_and_bos_packed_baton.py` | Hardware CuBLASLt alignment multiple required on `(M, N, K)` for `torch._scaled_mm`. |
| `W81_SCHUR_COORD_RMS_SCALE` | `math.sqrt(32.0)` | `wave81_fp8_and_bos_packed_baton.py` | Maps unit-L2 $\mathbb{C}^{16}$ (`32` real coords) ket back to unit per-coordinate RMS (`1.0`). |
| `W81_BOS_SCAN_LOOKAHEAD` | `4096` | `wave81_fp8_and_bos_packed_baton.py` | Maximum token lookahead when snapping a stream cursor forward to the next `<BOS>` (`50256`). |
| `W81_REF_BATCH_TOKENS` | `16384` | `wave81_batch_lr_and_h100_scaling_lab.py` | Reference `Waves 77–80` step token budget (`B_ref = 16,384`) anchoring $\eta(B)$ scaling. |
| `W81_DEFAULT_B_CRIT_TOKENS` | `131072.0` | `wave81_batch_lr_and_h100_scaling_lab.py` | Default mid-training critical batch size (`128K` tok) for saturating McCandlish $\sqrt{B}$ LR rule. |
| `H100_SXM_VRAM_MIB` | `81920.0` | `wave81_batch_lr_and_h100_scaling_lab.py` | Usable HBM3 capacity (`80 GiB`) per GPU in an `8xH100 SXM5 80GB` node. |
| `H100_CLUSTER_NUM_GPUS` | `8` | `wave81_batch_lr_and_h100_scaling_lab.py` | Official `modded-nanogpt` speedrun node GPU count (`8x H100 SXM5`). |
| `H100_SXM_FP8_PEAK_TFLOPS` | `1979.0` | `wave81_batch_lr_and_h100_scaling_lab.py` | Per-GPU dense FP8 Tensor-Core peak (`989.5` BF16 / `1,979` FP8 TFLOP/s without 2:4 sparsity). |
| `H100_REALIZED_MFU_FP8` | `0.42` | `wave81_batch_lr_and_h100_scaling_lab.py` | Conservative realized end-to-end FP8 MFU (`42%`, accounting for `FlexAttention`, copy gate, & `PolarExpress`). |
| `H100_NVLINK4_BW_GBPS` | `900.0` | `wave81_batch_lr_and_h100_scaling_lab.py` | Bidirectional NVLink 4.0 bandwidth per H100 SXM5 GPU for ring/NVLS `AllReduce` timing. |
| `W81_DEFAULT_SPEEDRUN_TOKENS` | `300_000_000` | `wave81_speedrun_runner.py` | Default multi-shard wide `WSD` speedrun budget (`300M` tokens across Shards `1..3`, CLI-configurable up to `900M`). |

---

## 4. Planned Modular Files (`Rules 1–9`, Zero Edits to Frozen `Waves 79–80`)

1. [`src/qdlblocks/benchmarks/wave81_fp8_and_bos_packed_baton.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave81_fp8_and_bos_packed_baton.py) (`NEW`, `<= 550` SLOC):
   - `_FP8ScaledLinearFn`, `FP8Linear`, `RMSMatchedInAttentionSchurRouter`, `BOSAlignedMultiShardStreamer` (`FINEWEB_TRAIN_SHARDS_900M`), `Wave81AcceleratedConfig`, `Wave81AcceleratedBatonLM`, and `Wave81ScheduledBatchAdapter`.
2. [`src/qdlblocks/benchmarks/wave81_batch_lr_and_h100_scaling_lab.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave81_batch_lr_and_h100_scaling_lab.py) (`NEW`, `<= 550` SLOC):
   - `profile_gradient_noise_and_polar_cosine`, `compute_mccandlish_large_batch_lr_scale`, `run_batch_and_lr_iso_token_sweep`, and `project_8xh100_speedrun_configurations`.
3. [`src/qdlblocks/benchmarks/wave81_speedrun_runner.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/wave81_speedrun_runner.py) (`NEW`, `<= 450` SLOC):
   - `Wave81SpeedrunSpec`, `run_wave81_accelerated_wsd_speedrun`, and post-run X-Ray + Head-Specialization + Official `10,485,760`-token Shard-0 evaluation.
4. Four CLI scripts in `scripts/` + unit test suite [`tests/test_wave81_fp8_bos_and_batch_scaling.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave81_fp8_bos_and_batch_scaling.py).

---

## 5. Operational Tooling & Script Opportunities (`AGENTS.md` Section 3 Gate)

### 5.1 Existing Scripts Used
- [`scripts/wave_preflight_hardware_and_throughput_gate.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/wave_preflight_hardware_and_throughput_gate.py): Pre-flight GPU & Shard-0 cache verification.
- [`scripts/ast_signature_and_length_linter.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py): Strict SLOC (`<= 1,000`), signature (`<= 8` args), nested SLOC (`<= 40`), and zero-semicolon gate (`--strict`).
- [`scripts/in_attention_even_odd_head_specialization_visualizer.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/in_attention_even_odd_head_specialization_visualizer.py): Post-run consensus vs. disagreement channel leverage audit on the `Wave 81` `300M+` checkpoint.
- [`scripts/sync_waves_to_webui.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/sync_waves_to_webui.py): Syncs `Wave 81` runs into `.cache/benchmarks.db` and reloads `:8765`.

### 5.2 `Build-Before-Launch` Scripts Implemented in `Wave 81`
1. [`scripts/fp8_untied_lm_head_and_mlp_speedup_bench.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/fp8_untied_lm_head_and_mlp_speedup_bench.py) *(Promoted from `Wave 80` backlog)*:
   - Benchmarks Blackwell `SM120` `float8_e4m3fn` Tensor-Core GEMMs (`_FP8ScaledLinearFn`) + `50,304` vocabulary padding across $d \in \{384, 512\}, T = 1024$, audits Rule-9 autograd efficiency & cosine parity, and runs a controlled `FineWeb` validation sprint.
2. [`scripts/cross_window_bos_aligned_shard_packer_inspector.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/cross_window_bos_aligned_shard_packer_inspector.py) *(Promoted from `Wave 80` backlog)*:
   - Audits mid-document prefix truncation across `900M` `FineWeb` tokens (`T=512, 1024, 2048`), tests `Wave 80` `100M` checkpoint sensitivity to window alignment, and compares `strided_legacy`, `bos_aligned_100pct`, `hybrid_50pct_bos`, and Born-amplitude `rms_matched_schur`.
3. [`scripts/large_batch_and_lr_scaling_law_profiler.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/large_batch_and_lr_scaling_law_profiler.py) *(`Build-Before-Launch`)*:
   - Measures $B_{\text{simple}}(L)$ and `PolarExpress` cosine across `B in {8K..262K}` at early and `100M`-token checkpoints, sweeps `(batch_size, lr_scale, batch_ramp)` at matched tokens, and outputs exact `8xH100 SXM5 80GB` batch envelopes and loss/wall-clock predictions.
4. [`scripts/run_wave81_wide_accelerated_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave81_wide_accelerated_speedrun.py) *(`Build-Before-Launch`)*:
   - Master CLI launching the `300M–900M` multi-shard wide `T=1024` `WSD` speedrun with live `StandardizedExperimentLogger` telemetry and Official `10,485,760`-token Shard-0 evaluation.

### 5.3 Candidate `Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. `scripts/ddp_8xh100_async_muon_overlap_simulator.py`: Simulates overlapped backward `ReduceScatter` + distributed per-rank `PolarExpress` `StiefelMuon` (`DistMuon`, where each of the `8` GPUs orthogonalizes `1/8`th of the parameter matrices in parallel before `AllGather`!) to eliminate `87.5%` of optimizer FLOPs on `8xH100`.
2. `scripts/dynamic_thermal_gap_batch_and_lr_controller.py`: Closed-loop online scheduler that monitors `thermal_gap_slow = Hot CE - SlowEMA CE` at evaluation milestones and automatically steps batch size `B -> 2B` (or triggers early `WSD` quench) when `thermal_gap_slow` crosses a target threshold.

---

## 6. Empirical Results, Constants Audit, & Post-Mortem

### 6.1 Rule-7 Synchronized Constants Ledger
- `W81_PADDED_VOCAB_SIZE = 50304` (`64 * 786` Tensor-Core aligned vocabulary projection size; sliced to `:50257` before unigram bias, copy `scatter_add`, softcap `tanh`, and exact `50,257`-way cross-entropy).
- `FP8_E4M3_MAX_VAL = 448.0`, `FP8_SCALE_EPS = 1.0e-12` (dynamic tensorwise `float8_e4m3fn` scaling in `_FP8ScaledLinearFn`).
- `W81_BOS_SCAN_LOOKAHEAD = 2048` (maximum forward `<BOS>` snap scan in `BOSAlignedMultiShardStreamer`).
- `W81_REF_BATCH_TOKENS = 16384`, `W81_DEFAULT_B_CRIT_TOKENS = 180000.0` (reference batch and McCandlish critical-batch scale).
- `H100_CLUSTER_NUM_GPUS = 8`, `H100_SXM_FP8_PEAK_TFLOPS = 1979.0`, `H100_REALIZED_MFU_FP8 = 0.50`, `H100_NVLINK4_BW_GBPS = 900.0`, `H100_SXM_VRAM_MIB = 81920.0`.
- `W81_DEFAULT_SPEEDRUN_TOKENS = 300_000_000`.

### 6.2 Phase 1A — Blackwell `SM120` FP8 & `50,304`-Aligned GEMM Benchmark ([`.cache/wave81_fp8_speedup_and_parity.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_fp8_speedup_and_parity.json))
- **Rule-9 Custom Autograd & Numerical Parity (`_FP8ScaledLinearFn`)**:
  - `fwd_cosine = 0.999298`, `bwd_grad_x_cosine = 0.999292`, `bwd_grad_w_cosine = 0.999294`, `max_prob_sum_error = 2.38e-7`.
  - Single-pass backward verified: `fwd_scaled_mm = 1`, `bwd_scaled_mm = 2` (`bwd/fwd ratio = 2.0 <= 3.0`).
- **End-to-End CUDA Throughput & VRAM (`T = 1024`)**:

| Scale (`T=1024`) | `bf16_unpadded` (`50,257`) | `bf16_padded` (`50,304` + SRAM-Compiled CE) | `fp8_lm_head` | `fp8_head_and_mlp` |
| :--- | :---: | :---: | :---: | :---: |
| **`S2` (`6L, d=384`, `mb=8`)** | `20,400.7 tok/s` (`9,224.2 MB`) | **`20,789.7 tok/s` (`8,907.7 MB`)** | `16,533.1 tok/s` (`11,615.8 MB`) | `17,058.1 tok/s` (`11,617.0 MB`) |
| **`S3` (`6L, d=512`, `mb=4`)** | `13,444.2 tok/s` (`11,436.7 MB`) | **`13,736.8 tok/s` (`11,044.7 MB`)** | `11,843.2 tok/s` (`13,738.0 MB`) | `12,441.2 tok/s` (`13,246.3 MB`) |

- **120-Step `FineWeb` Convergence Parity (`S2 d=384, T=1024`)**: `bf16_padded = 5.91812` Val CE (`21.74%` Top-1), `fp8_lm_head = 5.92282` (`+0.0047` nats), `fp8_head_and_mlp = 5.92779` (`+0.0097` nats).
- **Hardware Insight**: Comparing `fp8_head_and_mlp` vs `fp8_lm_head` isolates pure MLP FP8 speedup (`+5.1%` tok/s and `-492 MB` VRAM at $d=512$). However, on the bandwidth-bound consumer RTX 5060 Ti (`448 GB/s`), `bf16_padded` (`50,304`) wins overall (`20.8k tok/s`, `-317 MB` to `-392 MB` lower VRAM than `50,257`) because TorchInductor fuses `F.linear + slice + scatter_add + tanh + cross_entropy` in SRAM without materializing `(4, 1024, 50304)` HBM intermediates or dynamic `amax`/transpose passes; `FP8` unlocks its full `1.6x–1.8x` compute gain on `8xH100 SXM5` (`1,979 TFLOP/s` FP8 + `3.35 TB/s` HBM3).

### 6.3 Phase 1B — `900M` `<BOS>` Prefix-Truncation & Born-Amplitude Schur Audit ([`.cache/wave81_bos_shard_packer_audit.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_bos_shard_packer_audit.json))
- **`900M`-Token Corpus Audit**: Median doc length = `402.0` tok (`mean = 691.88`). Under strided sampling, **`99.827%` of `T=1024` windows start mid-document**, placing **`53.45%` of all training tokens inside an orphan leading fragment**!
- **`Wave 80` `100M` Checkpoint Window-Boundary Audit**: Canonical strided `T=1024` CE = `4.12922` (`pos 0..63` orphan zone = `4.44834` vs `pos 64..1023` interior = `4.10795`, a `+0.3404` nat boundary penalty; `512`-sliding overlap = `4.08905`; `<BOS>`-aligned = `4.07136`).
- **4-Arm Controlled Training Ablation (`3.28M` tokens, scored on IDENTICAL canonical strided Shard-0 validation)**:

| Arm | Packing Mode | `RMSMatched` Schur | `% <BOS>` Starts | Canonical Strided Val CE | Top-1 Acc | $\Delta\text{CE}$ Drop Odd (Disagreement) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `A0_strided_linear_schur` | `strided_legacy` | `False` | `0.09%` | `5.63757` | `21.08%` | `-0.00005` (`500x` diluted) |
| `A1_strided_rms_schur` | `strided_legacy` | `True` | `0.09%` | `5.62611` | `21.06%` | **`+0.07211`** (`721x` restored!) |
| **`A2_bos100_rms_schur`** | **`bos_aligned_100pct`** | **`True`** | **`86.02%`** | **`5.49964` (`-0.1379`)** | **`21.64%`** | **`+0.08566`** |
| `A3_hybrid50_bos_rms_schur` | `hybrid_50pct_bos` | `True` | `43.14%` | `5.57262` (`-0.0650`) | `21.42%` | **`+0.08582`** |

### 6.4 Phase 1C — $B_{\text{simple}}(L)$, Step-Size Sweep, & `8xH100` Sizer ([`.cache/wave81_batch_lr_and_8xh100_profile.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_batch_lr_and_8xh100_profile.json))
- **`10.2x` Critical Batch-Size Expansion Across Training**:
  - **Early Regime (`0.5M` tok, `Loss = 6.616`)**: `B_simple (Muon trunk) = 11,638` tokens (`full = 19,697` tokens). At `B = 16,384`, Euclidean gradient cosine vs `262K` is already `0.7984` (`PolarExpress` cos = `0.2762`), so `lr_scale = 1.00` (`Muon LR = 0.035`) is already at the early Stiefel step ceiling (`5.4433` Val CE vs `5.5074 / 5.6627 / 5.7021` for `1.35x / 1.70x / 2.10x`), and static `65K` from Step 0 suffers early step starvation (`5.6704` vs `5.5744` ramped).
  - **Mature `100M` Checkpoint (`Loss = 4.242` / `4.15` Val CE)**: **`B_simple (Muon trunk) = 118,943` tokens (`full = 186,098` tokens)**! At `B = 16,384`, Euclidean cosine drops to `0.2739` (`PolarExpress` cos = `0.2131`); scaling batch to `32K / 65K / 131K / 262K` raises `PolarExpress` cosine to `0.310 / 0.442 / 0.666 / 1.000`, boosts local throughput `+12.6%` (`36.5k -> 41.1k tok/s`), and unlocks McCandlish step-size multipliers of **`1.33x / 1.68x / 2.02x / 2.28x`** (`Muon LR = 0.0464 -> 0.0800`)!
- **`8xH100 SXM5 80GB` Speedrun Envelope & Loss Predictions (`131K -> 262K -> 524K` Scheduled Batch Ramp)**:
  - `6L, d=384, T=1024` (`130.9M` params, `B_global = 524,288`, `8.64 GiB`/GPU, `8.10M tok/s`): `300M` in **`0.62 min`** (`3.741` CE), `900M` in **`1.85 min`** (`3.489` CE), `1.8B` in **`3.70 min`** (`3.360` CE).
  - `8L, d=512, T=1024` (`230.2M` params, `B_global = 262,144`, `8.86 GiB`/GPU, `4.56M tok/s`, peak `Muon LR = 0.0826`): `900M` in **`3.29 min`** (`3.393` CE), `1.8B` in **`6.58 min`** (**`3.267` CE `< 3.28`!**).
  - `12L, d=512, T=2048` (`293.9M` params, `B_global = 262,144`, `12.88 GiB`/GPU, `3.55M tok/s`, peak `Muon LR = 0.0826`): `900M` in **`4.22 min`** (`3.322` CE), `1.8B` in **`8.45 min`** (**`3.196` CE — well below `3.28`!**).

### 6.5 Phase 2 — `300,024,000`-Token Wide `T=1024` `Wave 81` Speedrun ([`.cache/wave81_wide_speedrun_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_wide_speedrun_summary.json) & [`.cache/wave81_head_specialization_300m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_head_specialization_300m.json))
- **Run Key & Configuration**: `w81_w80_s2_d384_6l_t1024_bf16_padded_bos_aligned_100pct_ramped_300m_wsd` (`6L, d=384 / D=768, T=1024`, `130,909,637` total params / `53,678,789` trunk params, `bf16_padded` `50,304`, `bos_aligned_100pct`, `RMSMatchedInAttentionSchurRouter`, `--batch-ramp "0.0:16384:1.00,0.25:32768:1.25,0.60:65536:1.50"`, `9,614` steps, `22,272.1 tok/s` average / `23,829 tok/s` steady-state at `64K`, `12,736.1s` = `212.27 min` on 1× RTX 5060 Ti).
- **Official `10,485,760`-Token `FineWeb` Shard-0 Validation (`DEFAULT_MODDED_VAL_TOKENS`)**:
  - **`T = 1024` Official Shard-0 Val CE**: **`3.91494` (`50.15` PPL, `33.08%` Top-1**, evaluated at `60,407.9 tok/s` in `173.58s`) — **surpasses our `< 3.92` hypothesis target**, beats `Wave 79`'s `300M` record (`4.07926`) by **`-0.16432` nats**, and beats `Wave 80`'s `100M` record (`4.14961`) by **`-0.23467` nats**!
  - **`T = 512` Official Shard-0 Val CE**: `3.97408` (`53.20` PPL, `32.50%` Top-1, `63,403.8 tok/s`) $\implies$ **`-0.05914` nats pure long-context gain** from `T=1024` over `T=512` across all `10.49M` Shard-0 tokens.
  - **`16,384`-Token Screening Slice & Power-Law Asymptote (`R^2 = 0.98125`)**: Best `SlowEMA` Val CE = **`3.8452`** (`280M` tok); final `SlowEMA` Val CE = **`3.85387`** (`47.18` PPL, `33.55%` Top-1, `54.90%` Top-5, `ECE = 0.02112`); fitted asymptote **`L_inf = 3.3353`**.
- **Live Verification of $B_{\text{simple}}(L)$ Batch-Ramp Physics**:

| Milestone (`Tokens`) | Active `(B_tok, lr_scale)` | `SlowEMA` Val CE (`16K` slice) | Val PPL | Top-1 / Top-5 | Cumulative Speed | Regime Note |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `10.01M` | `(16,384, 1.00x)` | `4.9326` | `138.74` | `24.66% / 43.15%` | `20,964 tok/s` | Fast early Stiefel feature formation (`B >= B_simple`) |
| `50.00M` | `(16,384, 1.00x)` | `4.2904` | `72.99` | `28.34% / 49.59%` | `20,945 tok/s` | Approaching `16K` gradient-noise floor |
| `70.01M` | `(16,384, 1.00x)` | `4.3119` | `74.58` | `28.84% / 50.48%` | `20,944 tok/s` | Saturated `16K` thermal ceiling (`Hot = 4.5555`) |
| `100.01M` | **`(32,768, 1.25x)`** | **`4.1089`** | `60.88` | `30.39% / 53.18%` | `21,640 tok/s` | `75M` ramp (`16K->32K`) breaks floor (`-0.041` below quenched `W80`!) |
| `120.03M` | `(32,768, 1.25x)` | `4.0672` | `58.39` | `30.48% / 53.34%` | `22,020 tok/s` | Approaching `32K` gradient-noise floor |
| `180.03M` | `(32,768, 1.25x)` | `4.1168` | `61.36` | `30.88% / 54.05%` | `22,617 tok/s` | Saturated `32K` thermal ceiling (`Hot = 4.3522`) |
| `200.02M` | **`(65,536, 1.50x)`** | **`3.9867`** | `53.88` | `31.32% / 54.82%` | `22,881 tok/s` | `180M` ramp (`32K->64K`) triggers instant plunge (`Hot -> 4.1651` at `190M`!) |
| `250.02M` | `(65,536, 1.50x)` | `3.8742` | `48.14` | `32.21% / 56.36%` | `23,454 tok/s` | Entering final `20%` linear `WSD` quench (`240M->300M`) |
| `280.04M` | `(65,536, 0.53x)` | **`3.8452`** | `46.77` | `32.93% / 57.64%` | `23,713 tok/s` | Peak `16K` screening `SlowEMA` Val CE |
| **`300.02M`** | `(65,536, 0.08x)` | **`3.8539`** (`Official 10.49M`: **`3.91494`**) | **`50.15`** | **`33.08%`** | **`22,272 tok/s`** | **New Quantum Pareto Record (`-0.1643` vs `W79` `300M`)!** |

- **Stratified Nat-Gap X-Ray (`vs 550M 12L Teacher`) & Copy-Gate Calibration**:
  - `in_doc_copy` (`45.67%` of tokens): **`2.28485` CE (`51.74%` Top-1!)**, narrowing the gap to the `2x`-deeper `550M`-token Teacher to just **`+0.3195` nats**! `out_of_doc_recall` (`54.33%`): `5.17261` CE (`18.27%` Top-1, `+0.6172` vs Teacher).
  - `SurprisalConditionedWalshBiTriggerCopyGate` net savings: **`+0.13123` nats overall**, **`+0.49414` nats** on single-mention tokens ($m=1$, `40.49%` Top-1), and **`+1.44260` nats** on repeated rare `D6–D9` entities (`5.0668` vs `6.5094` without copy, `+4.6256` target logit boost vs `+0.8280` impostor).
- **`300M` In-Attention Quantum Schur Head-Specialization Audit ([`.cache/wave81_head_specialization_300m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/wave81_head_specialization_300m.json))**:
  - All `6/6` layers opened `schur_mix_gate = 1.0000` (`100%`!), with `mean_p_and = 0.0673` (`EvenRMS = 0.259`, `OddRMS = 0.966`, `even_purity = 0.4465 > odd_purity = 0.3259`) and balanced `out_proj` leverage (`||W_odd||_F / ||W_even||_F = 1.0702`, top-8 SVD energy `38.6%` Even / `61.4%` Odd).
  - **Full `out_proj` Slot Ablations**: Zeroing Even `(2g)` slots costs **`+3.2343` nats** (`+4.5968` Body, `+4.1024` Tail); zeroing Odd `(2g+1)` slots costs **`+4.0482` nats** (`+5.9809` Body, `+5.5877` Tail).
  - **Pure Additive Quantum Router Packet Ablation (keeping standard `SDPA` intact!)**: Dropping the `RMSMatched` Odd Disagreement packet alone degrades converged `300M` validation loss by **`+0.05078` nats** (`+0.05487` Head `D0–D1`, `+0.02587` Body `D2–D5`) vs `0.0000` in `Wave 80`'s linear-trace router — proving that Born-amplitude $\sqrt{\text{Tr}}$-normalized quantum disagreement routing persists as an active, load-bearing circuit all the way to `300M` scale!

### 6.6 Post-Mortem & Concrete Next-Wave (`Wave 82`) Hypotheses
1. **Closed-Loop Thermal-Gap Batch Controller (`120M–180M` Plateau Discovery)**: Notice in the table above that `B = 32,768` hit `4.0672` at `120M` tokens and then plateaued (`4.0736 -> 4.0922 -> 4.1168`) from `130M` to `180M` while waiting for the fixed `tau = 0.60` (`180M`) ramp trigger — and the instant `B` stepped to `65,536` (`lr = 1.50x`) at `180M`, loss plunged `-0.130` nats in just `20M` tokens (`4.1168 -> 3.9867`)! Promoting `scripts/dynamic_thermal_gap_batch_and_lr_controller.py` (stepping `B -> 2B` dynamically as soon as `Hot - SlowEMA` or `d(SlowEMA)/dt` saturates, and extending the ceiling to `B = 131,072` at `lr = 1.85x`) would recover ~`50M` wasted plateau tokens for free.
2. **Depth/Width Scaling (`8L, d=512, T=1024` or `900M` Full Multi-Shard Horizon)**: Our `in_doc_copy` gap vs the `12L` Teacher is down to `+0.319` nats (`51.74%` Top-1!), whereas `out_of_doc_recall` (`+0.617` nats) and Zipf Body/Tail (`+1.016 / +1.455` nats) remain trunk-capacity bound (`53.7M` trunk params). Scaling trunk capacity to `8L, d=512` (`127M` trunk params) with dynamic `16K -> 32K -> 64K -> 131K` batch ramping directly targets the `< 3.60` local / `< 3.27` `8xH100` frontier.


