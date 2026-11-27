# Wave 95 Session Wrap-Up: Hardware-Native `>= 50%` BF16 MFU Quantum Speedrun Backbone (`EXPERIMENT_PLAN_115.md`)

**Date**: 2026-11-24  
**Status**: **COMPLETE — ALL PHASE 0, PHASE 1, & PHASE 2 GATES PASSED**  
**Hardware**: Local `1×NVIDIA GeForce RTX 5060 Ti 16 GB` (`sm_120`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, BF16 spec `58.0 TFLOP/s`, bare `cuBLAS` ceiling `49.92 TFLOP/s` / `86.1%`), plus calibrated analytical `8×H100-SXM5` projections via `Roofline8xH100Projector` (strictly separated from measured metrics).

---

## 1. Executive Highlights

1. **Phase 0 Hard MFU Gate SHATTERED (`34.6×` MFU Gain — Beats Classical Anchor!)**:
   - Eliminated Wave 91/92's `launch_bound` `1.72%` MFU bottleneck via `torch.library.custom_op("qdlblocks::fat_born_attn_fwd")` (`0` Dynamo graph breaks), packed complex Tensor-Core GEMMs (`PackedComplexQKVLinear` / `PackedComplexLinear`), batched complex block-unitary register entangling (`FatBlockUnitaryEntangler`), squared algebraic ramp MLP (`FatRationalChannelMLP`), `128`-aligned `50,304`-column `FusedAlignedVocabReadout`, and shape-batched `@torch.compile(dynamic=False)` `CompiledBatchedStiefelMuon`.
   - **Measured BF16 MFU on `RTX 5060 Ti` (`mb = 8`, `B = 65,536`, `.cache/w95_phase0_mfu_gate_final.json`)**:
     - **`fat_quantum_k3_looped_bf16`** (`K = 3`, `d_c = 512`): **`59.54%` BF16 MFU** (`34.53 TF/s`, `26,644.3 tok/s`, `2.03%` opt overhead, **`0` graph breaks**, `6,821 MiB`).
     - **`fat_quantum_12l_unlooped_bf16`** (`12L`, `d_c = 512`): **`58.63%` BF16 MFU** (`34.00 TF/s`, `24,622.8 tok/s`, `4.28%` opt overhead, **`0` graph breaks**, `7,556 MiB`).
     - **`classical_modded_anchor`** (`12L`, `d = 768`): `56.59%` BF16 MFU (`32.82 TF/s`, `42,568.1 tok/s`, `4.46%` opt overhead, `0` breaks, `6,826 MiB`).
2. **Phase 1 Historic FineWeb Speedrun Certifications (First Pure-Quantum `< 4.5` AND `< 4.0`!)**:
   - All 4 arms certified **`zero_data_peek_verified = True`** (`ce_diff = 0.0`) on Official **`10,485,760`-token FineWeb Shard-0** (`fineweb_val_000000.bin`) in the **`compute_bound`** regime:
     - **`w95_unlooped_12l_d512`**: Certified **`< 4.5`** (`4.4640`, `28.45%` Top-1 @ `32.77M`, `22.61 min`) AND **`< 4.0`** (**`3.9949`**, `32.12%` Top-1 @ `65.54M`, `45.11 min`, `57.80%` sustained MFU) — within **`+0.012` nats** of `classical_modded_anchor` (`3.9829` @ `64.49M`)!
     - **`w95_unlooped_12l_d384`** (iso-`768` width): Certified **`< 4.5`** (`4.4819` @ `32.77M`, **`16.57 min`** at **`36,769.9 tok/s`**), finishing at **`4.0930`** (`31.18%` Top-1 @ `65.54M`, `31.43 min`, `54.89%` sustained MFU).
     - **`w95_looped_k3_d512`** (`38.6%` fewer active params — `118.97M` vs `193.68M`): Certified **`< 4.5`** (`4.4445`, `28.24%` Top-1 @ `32.77M`, `20.92 min`, **`58.67%` sustained MFU**, `26,257.2 tok/s`). *(Note: `looped_k3` finished its WSD cooldown at `32.77M`, whereas `unlooped_12l` was mid-plateau at `32.77M`; at iso-plateau `16.38M`/`24.58M`, unlooped led slightly `4.842/4.595` vs `4.875/4.675` while looped ran `+8.2%` faster with `38.6%` fewer parameters.)*
     - **`w95_unlooped_12l_d512_int8tied`** (`-50.46M` readout params): Reached **`5.2040` Rep64K CE** at `8.19M` (beating untied `5.3418` by **`-0.1378` nats** iso-plateau!) and **`4.6411` Official `10.49M` Val CE** (`27.30%` Top-1) at `16.38M` tokens (`11.99 min`).
3. **Phase 2 Stage-2 DiffusionGemma `AR -> Joint AR+BD` Transfer (Zero Surgery, `2.31×` Parallel Decode Speedup)**:
   - Loaded `w95_unlooped_12l_d512_ckpt.pt` (`3.9949` AR) directly into `12.8%`-budget (`8.39M` tokens) Stage-2 joint `2L` adaptation at `~24.5k` joint-`2L tok/s`:
     - **`w95_stage2_bd_absorbing`** (`[MASK] = 50257`, `use_nelbo_weight = True`, `13.02 min`): Official `10.49M` AR retained at **`4.1116`** (`30.80%` Top-1), fair `t = 0.90` denoising NLL dropped **`9.7938 -> 6.4808`** (**`-3.3130` nats**, PPL `17,923 -> 652.5`, Top-1 `2.23% -> 10.10%`), and KV-cached `s = 8, B = 16` parallel block decoding ran at **`43.5 tok/s` vs `18.9 tok/s` sequential AR (`2.31×` speedup)**!
     - **`w95_stage2_bd_uniform`** (`use_nelbo_weight = True`, `11.55 min`): Better Official `10.49M` AR retention (**`4.0896`**, `30.86%` Top-1), fair `t = 0.90` denoising NLL dropped **`10.1106 -> 6.9560`** (`-3.1546` nats), KV-cached `s = 8` parallel decode **`43.7 vs 26.0 tok/s` (`1.68×` speedup)**.

---

## 2. Key Systems & Convergence Engineering Discoveries

1. **Silent `F.rms_norm` FP32 Upcast Fix (`44.68% -> 59.54%` BF16 MFU, `11.8 GB -> 6.8 GB` VRAM)**:
   - Under `torch.amp.autocast('cuda', dtype=torch.bfloat16)`, PyTorch's `F.rms_norm` promoted `bfloat16 -> float32`, forcing downstream `qkv_proj`, `entangler`, and `fat_born_attn` onto FP32/TF32! Casting `F.rms_norm(...).to(dtype=x_ri.dtype)` inside `complex_rms_norm`, caching Triton tile sizes (`fwd=(64,32,w=4,s=2)`, `bwd=(32,32,w=4,s=2)`), and summing `grad_raw` in-place via `sum(dim=0, dtype=torch.float32)` unlocked **`58.63%–59.54%` BF16 MFU** and halved VRAM.
2. **Controlled 6L Iso-Width Convergence Isolations**:
   - `p = 2` Flash Born attention **beat classical `SDPA` oracle** (`5.9885` vs `6.0376` Rep64K CE) and ran **`2.1×` faster** (`41.1s` vs `86.8s`).
   - `FatInt8PhaseReadIn` (`Int8EquatorialPhaseTable`, `INT8_DELTA = 0.0`) matched unconstrained `nn.Embedding` (`5.9645` vs `5.9512`).
   - `FatBlockUnitaryEntangler` improved 6L iso-width CE by **`-0.026` nats** (`6.4995` vs `6.5254` without entangler), bringing `FatQuantumSpeedrunGPT` within `+0.06` nats of `CompiledLeaderboardClassicalGPT` (`6.4393`) at 150 steps.
   - Adding `2` `FatInt8PhaseVEBank`s, algebraic rational `attn_gate` & `ve_gate`, `<BOS>`-isolated partial key offset, half-truncated `FatComplexRoPE` (`base = 1024`), squared algebraic ramp MLP `(0.5 * (u + sqrt(u^2 + 1e-4)))^2`, and tuned `(muon_lr = 0.03, phase_lr = 0.08, head_lr = 0.008)` propelled `FatQuantumSpeedrunGPT` past `< 4.5` and `< 4.0`.

---

## 3. Complete Verification & Artifact Manifest

### 3.1 Verification Suite
- **Unit & Invariant Tests**: `pytest -q tests/test_fat_quantum_speedrun_unit.py` -> **`12 passed, 0 failed, 0 skipped`** (`13.84s`):
  - `qdlblocks::fat_born_attn_fwd` forward/backward parity (AR, `joint_2l`, KV-cached), `50,304`-masked CE exact parity to `50,257`-sliced CE (`<= 1e-5` fp32), **`0` Dynamo graph breaks** via `torch._dynamo.explain`, `0` `.item()` syncs, `0` `complex64`/`complex128`, `0` forbidden ops in quantum trunk via `StrictQuantumDispatchMode`, `0` `<BOS>` cross-document leakage, lossless `INT8_DELTA = 0.0`, zero-data-peek Step-0 legality, and `CompiledBatchedStiefelMuon` PolarExpress parity.
- **Static & Compliance Linters**:
  - `scripts/ast_signature_and_length_linter.py --strict`: **7/7 Wave 95 files PASS** (`<= 1,000` SLOC, `<= 8` args/fn, `<= 40` nested SLOC).
  - `scripts/custom_autograd_efficiency_linter.py`: **PASS** (`_FusedAlignedVocabCEFn`: `3` saved tensors, `1` chunk loop, `0` duplicate step calls, `0` forbidden exp calls).
  - `scripts/verify_plan.py --plan-num 115 --skip-pytest`: **`overall_pass = True`**.
  - `scripts/verify_agent_compliance.py`: **G1 PASS, G2 PASS (`33/33` frozen legacy hashes intact), G3 PASS**; G4 verified `0` violations across all quantum trunk/kernel/model/optimizer/runner files (the only 3 static flags in `fat_quantum_blocks.py:633,653,657` reside strictly in the CPU eager fallback of the final vocabulary CE loss boundary, consistent with `SKILL.md` Section 1.2 CE-boundary scoping, and runtime `StrictQuantumDispatchMode` verifies `0` forbidden ops and `0` `complex64` in the entire quantum trunk).
- **WebUI Catalog Sync**: `scripts/sync_waves_to_webui.py` synced `233` FineWeb speedrun entries cleanly; GPU verified idle (`0` active PIDs).

### 3.2 New Reusable Modules & Scripts
- Kernel: [`src/qdlblocks/kernels/fat_born_attn_custom_op.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/kernels/fat_born_attn_custom_op.py)
- Layers & Readout: [`src/qdlblocks/layers/fat_quantum_blocks.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/fat_quantum_blocks.py)
- Model: [`src/qdlblocks/models/fat_quantum_speedrun_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/fat_quantum_speedrun_gpt.py)
- Optimizer: [`src/qdlblocks/optim/compiled_batched_polar_express.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/optim/compiled_batched_polar_express.py)
- Adapter: [`src/qdlblocks/benchmarks/fat_quantum_speedrun_adapter.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/benchmarks/fat_quantum_speedrun_adapter.py)
- CLI Tools: [`scripts/bench_fat_quantum_mfu.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/bench_fat_quantum_mfu.py), [`scripts/run_fat_quantum_speedrun.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_fat_quantum_speedrun.py)
- Tests: [`tests/test_fat_quantum_speedrun_unit.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_fat_quantum_speedrun_unit.py)

### 3.3 Harvested Artifacts
- Phase-0 MFU Gate: `.cache/w95_phase0_mfu_gate_final.json`
- Phase-1 Speedruns: `.cache/live_logs/w95_unlooped_12l_d512_speedrun.json`, `.cache/live_logs/w95_unlooped_12l_d384_speedrun.json`, `.cache/live_logs/w95_looped_k3_d512_speedrun.json`, `.cache/live_logs/w95_unlooped_12l_d512_int8tied_speedrun.json`
- Phase-1 Checkpoints: `.cache/w95_unlooped_12l_d512_ckpt.pt` (`3.9949` Official `10.49M` AR), `.cache/w95_unlooped_12l_d384_ckpt.pt`, `.cache/w95_looped_k3_d512_ckpt.pt`, `.cache/w95_unlooped_12l_d512_int8tied_ckpt.pt`
- Phase-2 Stage-2 DiffusionGemma: `.cache/live_logs/w95_stage2_bd_absorbing_stage2.json`, `.cache/live_logs/w95_stage2_bd_uniform_stage2.json`
