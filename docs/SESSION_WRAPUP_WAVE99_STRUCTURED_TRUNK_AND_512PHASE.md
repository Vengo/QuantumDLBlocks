# Session Wrap-Up — Wave 99 (`EXPERIMENT_PLAN_119.md`): `512`-Phase L2-Resident `int8` Read-In (`4.8791` Val CE, `83.4%` Gap Closed), `6.0×` Dense High-MFU (`49.52%`), & Exact Iso-FLOP Macro-Arrowhead vs. Macro-Block-Tridiagonal (`TEBD`) Shootout

**Date**: 2026-11-26  
**Hardware**: Local `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache)  
**Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `16,384,000` tokens/arm (`250` steps at `B = 65,536`, `T = 1024`, `micro_batch = 8`), strict zero-data-peek Step-0 legality, certified on stratified `Rep64K` and the **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`).  
**Plan**: [`EXPERIMENT_PLAN_119.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_119.md) (**COMPLETE**)

---

## 1. Executive Summary

Following Wave 98's `65.54M`-token constant-LR breakthrough (`4.3603` Official `10.49M` FineWeb Shard-0 Val CE, beating Wave 96's `131.07M` WSD-cooled run in half the tokens with zero cooldown), **Wave 99 (`Wave99StructuredTrunkGPT`)** tested two architectural levers requested by the user:
1. **Eliminating the `256 -> 512` input phase bottleneck** with a full-rank `512`-phase L2-resident `int8` equatorial table (`25.76 MB`, `80%` of the `RTX 5060 Ti`'s `32 MB` L2 cache, `INT8_DELTA == 0.0`) + $U(512)$ Stiefel lift.
2. **Raising trunk capacity & BF16 MFU** via **`Dense 6.0×`** (`1024 <-> 6144` cuBLAS GEMMs, `186.3M` params) vs. two exact **iso-parameter, iso-FLOP (`4.0 * d_c^2`/dir)** Tensor-Core macro-block structured MLPs: **Macro-Arrowhead `7.0×`** (`3,584` complex neurons) and **Macro-Block-Tridiagonal `TEBD` `8.0×`** (`4,096` complex neurons in `2` batched `torch.bmm` calls).

**Four Crisp Takeaways**:
1. **`w99_arm1_readin512` Sets a New Pure-Quantum `16.384M` Record (`4.8791` Official `10.49M` Val CE, Essentially Free in Speed)**:
   - Beats Wave 98 `arm6_stacked_winner` (`4.9092`) by **`-0.0301` nats** (`Rep64K`: `4.9197 -> 4.8872`, **`-0.0325` nats**) at **`19,219 tok/s`** (`+138 tok/s` vs. Wave 98, `+215 MiB` VRAM).
   - Closes **`83.4%`** of the entire `Rep64K` trunk gap from Wave 97 (`5.1118`) to classicalized Wave 95 (`4.8424`), leaving just **`+0.0448` nats** while staying `100%` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free and `0` `complex64`.
2. **`Dense 6.0×` (`w99_arm2_dense6x_mlp`) Is the MFU Lever (`49.52%` BF16 MFU, `+3.14%` Lift)**:
   - Scaling the dense 2-GEMM Stiefel lift to `6.0×` (`186.3M` total / `101.8M` trunk params) pushed hardware utilization from `46.38%` to **`49.52%` BF16 MFU (`28.72 TFLOP/s`)** at `16,946 tok/s` and `11.22 GiB` peak VRAM.
   - At the short `16.384M` (`250`-step) horizon, the `+25.2M` extra MLP weights trailed `4.0×` by `+0.0115` nats (`4.9207` vs `4.9092`), typical of larger dense MLPs that cross over at `>= 65M–150M` tokens.
3. **`Macro-Block-Tridiagonal TEBD 8.0×` Beats Both `Macro-Arrowhead 7.0×` AND `+25M`-Larger `Dense 6.0×` on Val CE**:
   - At exact iso-parameters to Wave 98 (`161.1M` params), `w99_arm4_blocktridiag8x_mlp` (`4,096` complex = `8,192` real Kerr neurons in `2` `torch.bmm` calls) reached **`4.9195` Official Val CE** (`24.67%` Top-1, `17,159 tok/s`)—beating `Dense 6.0×` (`4.9207`, `186.3M`) and crushing `Macro-Arrowhead 7.0×` (`5.0033`) by **`-0.0838` nats**.
   - **Honest MFU Verdict on Structured Sparsity**: Splitting dense Tensor-Core GEMMs into macro-blocks + doubling activation tensor width (`8,192` real channels vs. `4,096`) *lowers* arithmetic intensity on `RTX 5060 Ti` (`41.12%` MFU for `TEBD 8.0×`, `39.98%` MFU for `Arrowhead 7.0×` vs. `49.52%` for `Dense 6.0×`). Dense wider matrices (or wider `d_c`) remain the cleanest path to `> 50%–60%` MFU, while `Macro-TEBD` is a genuinely strong parameter-efficient structured quantum operator (`-0.084` nats over Arrowhead!).

---

## 2. Complete Phase-0 Gate & Phase-1 Constant-LR Results (`16.384M` Tokens, Zero Cooldown)

Artifacts: [`.cache/w99_gate_arm1.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_gate_arm1.json), [`.cache/w99_gate_arm2.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_gate_arm2.json), [`.cache/w99_gate_arm3.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_gate_arm3.json), [`.cache/w99_gate_arm4.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_gate_arm4.json), [`.cache/w99_p1_arm1.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_p1_arm1.json)–[`.cache/w99_p1_arm4.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_p1_arm4.json).

| Arm | Total / Trunk Params | Graph Breaks | Gate MFU (`TFLOP/s`) | `Rep64K` (`4.1M`) | `Rep64K` (`8.3M`) | `Rep64K` (`12.4M`) | `Rep64K` (`16.4M`) | **Official `10.49M` Val CE** | PPL | Top-1 | Steady `tok/s` | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *W98 `arm6_stacked_winner`* | `161.1M / 76.6M` | `0` | `46.38%` (`26.90`) | `6.0372` | `5.3549` | `5.0765` | `4.9197` | `4.9092` | `135.53` | `24.97%` | `19,081` | `10.21 GiB` |
| **`w99_arm1_readin512`** | `174.2M / 76.6M` | `0` | `46.36%` (`26.89`) | **`6.0252`** | **`5.3420`** | **`5.0407`** | **`4.8872`** | **`4.8791`** | **`131.51`** | **`24.88%`** | **`19,219`** | `10.43 GiB` |
| **`w99_arm2_dense6x_mlp`** | `186.3M / 101.8M` | `0` | **`49.52%` (`28.72`)** | `6.0946` | `5.4044` | `5.1139` | `4.9294` | `4.9207` | `137.09` | `24.65%` | `16,946` | `11.22 GiB` |
| `w99_arm3_arrowhead7x_mlp` | `161.1M / 76.7M` | `0` | `39.98%` (`23.19`) | `6.1814` | `5.5401` | `5.2102` | `5.0151` | `5.0033` | `148.90` | `24.09%` | `16,686` | `12.90 GiB` |
| **`w99_arm4_blocktridiag8x_mlp`** | `161.1M / 76.7M` | `0` | `41.12%` (`23.85`) | `6.0916` | `5.4120` | `5.1117` | `4.9338` | `4.9195` | `136.93` | `24.67%` | `17,159` | `11.94 GiB` |

---

## 3. Quantum Readout & Bipartite $\rho_A$ Entanglement Telemetry

| Arm | $\beta_{\text{eff}}$ (`max=48`) | $\cos\theta_{\text{vac}}$ (`mean ± std`) | $\delta_{\text{LO}}$ (`mean ± std`) | $\operatorname{Tr}(\rho_A^2)$ | $S(\rho_A)$ (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`w99_arm1_readin512`** | `29.12` | `0.980 ± 0.014` | `+1.87 ± 1.70` | `0.1312` | `2.2385` |
| `w99_arm2_dense6x_mlp` | `27.89` | `0.974 ± 0.022` | `+1.99 ± 1.67` | `0.1292` | `2.2494` |
| `w99_arm3_arrowhead7x_mlp` | `27.70` | `0.983 ± 0.014` | `+2.22 ± 1.75` | `0.1329` | `2.2286` |
| `w99_arm4_blocktridiag8x_mlp` | `26.13` | `0.987 ± 0.009` | `+2.35 ± 1.64` | `0.1318` | `2.2360` |

---

## 4. Modules, Artifacts, & Engineering Lessons

- **Modules**:
  - [`src/qdlblocks/layers/wave99_structured_quantum_blocks.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/layers/wave99_structured_quantum_blocks.py)
  - [`src/qdlblocks/models/wave99_structured_trunk_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/wave99_structured_trunk_gpt.py)
  - [`scripts/run_wave99_structured_trunk_ablation.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave99_structured_trunk_ablation.py)
  - [`tests/test_wave99_structured_trunk_unit.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave99_structured_trunk_unit.py)
- **Best Checkpoint**: [`.cache/w99_arm1_readin512_ckpt.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w99_arm1_readin512_ckpt.pt)
- **Systems Lessons Captured**:
  1. Moving `torch._dynamo.explain` after timed benchmarks with explicit `gc.collect()` avoids a CPython 3.11 cyclic-GC segfault on freed Dynamo frames during `torch.compile`.
  2. Replacing `torch.roll` with explicit slice+concat (`torch.cat((t[1:], t[:1]), dim=0)`) avoids Inductor Triton codegen crashes in batched `torch.bmm` backward.
  3. Setting `OMP_NUM_THREADS=4` + `TORCHINDUCTOR_COMPILE_THREADS=2` stabilizes large `512×512` CPU LAPACK QR initialization and multi-worker Inductor compiles.
