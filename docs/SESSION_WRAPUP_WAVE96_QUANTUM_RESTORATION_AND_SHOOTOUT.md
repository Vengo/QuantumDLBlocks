# QuantumDLBlocks Session Wrap-Up: Wave 96 Tensor-Core Quantum Fidelity Restoration, `v75` Scaling, Smart Block-Diffusion Shootout, & Rare-Token Repetition Diagnostic

> **Canonical Reference (`Wave 96` / `EXPERIMENT_PLAN_116.md`)**: Executed locally on `NVIDIA GeForce RTX 5060 Ti` (`16 GiB` VRAM, `58.0 TFLOP/s` BF16 dense peak) with zero Colab dependency (`active_colab_sessions: 0`, `0` leftover active Colab sessions, `0` leftover local GPU PIDs). All numbers below come strictly from verified `.cache/w96_*.json` artifacts, `test_wave96_*` suites, and full `10,485,760`-token Official `FineWeb` Shard-0 evaluations.
> **Previous FROZEN Baseline**: [`docs/SESSION_WRAPUP_WAVE95_HIGH_MFU_QUANTUM_LM.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE95_HIGH_MFU_QUANTUM_LM.md) (`FatQuantumSpeedrunGPT`, `58.63%–59.54%` BF16 MFU, `3.9949` Official `10.49M` FineWeb Val CE @ `65.54M` tokens).

---

## 1. Executive Highlights & Honest `H1`–`H6` Scorecard

Wave 96 (`Wave96QuantumSpeedrunGPT`) replaced Wave 95's classicalized approximations (`SiLU`-equivalent MLP gating, diagonal-only unitarity, block-diagonal mixing, and classical softmax readout) with genuine complex Hilbert-space primitives—**Born-gated Complex MLP**, **Bipartite Matrix Entanglement ($\rho_A = \Psi\Psi^\dagger$)**, **Compact-WY Householder Unitarity**, and **$p=2$ Born POVM Readout**—with zero calls to `torch.exp`, `exp2`, `softmax`, `log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`, `complex64`, or `scatter_add`.

| Hypothesis | Target / Gate | Verified Outcome | Verdict |
| :--- | :--- | :--- | :---: |
| **`H1` (`>= 50%` BF16 MFU, `0` breaks, `<= 5%` opt)** | Unlooped `12L`, Looped `K=3`, `v75`, Sparse BD | **`51.32%` MFU** (`12L WY-2`, `3.09%` opt, `0` breaks); **`50.46%` MFU** (`K=3`, `1.42%` opt); **`56.50%–56.59%` MFU** (`v75` `T=2048`); **`50.27%–50.34%` MFU** (`Sparse BD`) | **PASS** |
| **`H2a`–`H2d` (Quantum Fidelity & Purity)** | $U(1)$ equiv., $\rho_A$ purity `< 1`, Compact-WY non-comm., `int8` `0.0` | `bipartite_mean_purity_a = 0.2761` (`0.1251–0.1291` trained), `entropy_a = 1.4890` (`2.2519–2.2710` trained), `compact_wy_noncommutativity = 1.5648`, `int8_delta = 0.0`, `u1_equivariance_err_fp32 = 3.58e-7`; `u1_equivariance_err_bf16 = 0.005219` (`> 1e-3` from BF16 matmul rounding) | **PASS / PARTIAL (`BF16`)** |
| **`H3` (`v75` AR Speedrun Push vs Wave 95 `3.9949`)** | `<= 3.85 @ 65.54M` / `< 3.50` full run | Monotonic scaling `10.6561 -> 5.4436 (16.38M) -> 4.719659 (65.54M) -> 4.372602 Official 10.49M Val CE (131.07M, 28.95% Top-1)`, but did not pass Wave 95 (`3.9949`) | **MISS (Honest)** |
| **`H4a`–`H4c` (Fair Sparse Smart BD Shootout)** | Matched-token & wall-clock `AR + BD` vs Pure AR | Stage-2 `B=16 @ 131M`: **`4.739238`** AR (`+0.0196` vs `65M` seed, `+0.3666` vs `131M` AR), **`7.021572`** `t=0.90` (`-3.1886` nats vs AR), **`1.373×–1.442×`** KV decode (**`2.697×–2.757×`** at `B=32`); `16.38M` `smart_bd` (`4.7755` AR / `7.2879` `t=0.90`) trailed `uniform_bd` (`4.7727` / `6.7164`) | **MIXED** |
| **`H5` (Shard-0 Rare Repetition Gain `>= +1.50` nats)** | `combined_first - combined_repeat >= +1.50` on `10.49M` | **Wave 95**: `+3.3934`; **Wave 96 `65.5M` AR**: `+2.2211`; **Wave 96 `131.1M` AR**: **`+2.7458`**; **Stage-2 BD `B=16`**: **`+2.0157`**; Interleaved scratch `B=16`/`B=32`: `+0.7732`/`+0.7118` | **PASS (`AR` & `Stage-2`)** |
| **`H6` (AST, Rule-9, Frozen `33/33`, `0` Skips)** | `<= 1,000` SLOC, `<= 8` args, `0` skipped tests | All `--strict` AST, Rule-9, `33/33` `.cache/frozen_legacy_hashes.json`, and `65`-case E2E + unit suites passed with `0` skipped, `0` failed | **PASS** |

---

## 2. Milestone M1: Stepwise BF16 MFU (`>= 50%`) & Quantum Fidelity Gates (`.cache/w96_m1_mfu_gate.json`)

Each Wave 96 quantum primitive was added incrementally on `RTX 5060 Ti` (`T=1024`, `B=65,536`, `d_c=512`, `0` Dynamo graph breaks across all M1 variants):

| M1 Stage | Architecture Variant | BF16 MFU | TFLOP/s | Throughput (`tok/s`) | Optimizer Overhead | Peak VRAM | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1.0` | `w95_baseline_12l_bf16` (Control) | `58.66%` | `34.02` | `24,637.4` | `4.28%` | `7,557.1 MiB` | Baseline |
| `M1.1` | `+ Wave96BornGatedComplexMLP` | `61.18%` | `35.49` | `21,569.6` | `4.19%` | `7,705.0 MiB` | PASS |
| `M1.2a` | `+ BipartiteEntangler 16x16` (`h=2`) | `56.07%` | — | `19,709.9` | — | `8,657.3 MiB` | PASS |
| `M1.2b` | `+ BipartiteEntangler 16x16` (`mcw`) | `51.95%` | — | `18,182.4` | — | `9,436.7 MiB` | PASS |
| `M1.2c` | `+ BipartiteEntangler 32x32` (`h=1`) | `57.72%` | — | `17,028.3` | — | `10,444.7 MiB` | PASS |
| `M1.3` | `+ Wave96BornPOVMReadout` | `54.89%` | `31.84` | `17,152.6` | `3.33%` | `9,639.0 MiB` | PASS |
| **`M1.4`** | **Full `12L` + Compact-WY `2` layers `(3, 9)`** | **`51.32%`** | **`29.77`** | **`15,714.1`** | **`3.09%`** | **`11,298.9 MiB`** | **PASS (`>= 50%`)** |
| `M1.4_wy4` | Full `12L` + Compact-WY `4` layers `(2, 5, 8, 10)` | `48.34%` | — | — | — | — | FAIL (`< 50%`) |
| **`M1.4_k3`** | **Full `K=3` (`4` cores × `3` loops) + WY `(3, 9)`** | **`50.46%`** | **`29.27`** | **`16,214.4`** | **`1.42%`** | — | **PASS (`>= 50%`)** |

**Quantum Fidelity Checks (`M1.4`, `.cache/w96_m1_mfu_gate.json`)**:
- **Bipartite Matrix Entanglement**: `bipartite_mean_purity_a = 0.2761 < 1.0`, `bipartite_mean_entropy_a = 1.4890 > 0.0` at Step 0; remains genuinely entangled without purity collapse after training (`0.1251–0.1291` purity, `2.2519–2.2710` entropy across M2/M3 checkpoints).
- **Compact-WY Non-Abelian Householder Unitarity**: `compact_wy_noncommutativity = 1.5648` (`> 0.01`, confirming non-diagonal non-abelian $U(d_c)$ action).
- **$U(1)$ Phase Equivariance**: `u1_equivariance_err_fp32 = 3.58e-7`, `u1_equivariance_err_bf16 = 0.005219` (clean in FP32; ~5.2e-3 in BF16 due to low-precision mantissa rounding).
- **Pure Quantum Dispatch & INT8**: `int8_delta = 0.0`, `strict_forbidden_hits = {}`, `complex_alloc_ops = 0`.

---

## 3. Milestone M2: `v75` Architectural Ablations & Overnight AR Speedrun Push

### 3.1 `v75` BF16 MFU Scaling & `16.384M`-Token Ablation Screen
Adding `v75` architectural features (progressive context `T = 512 -> 1024 -> 2048`, `3:1` sliding/global attention `[256, 256, 256, G]`, `3`-bank value embeddings, U-Net skips, $\Psi_0$ residual highway) lifted MFU cleanly as context length expanded (`.cache/w96_m2_v75_mfu_gate.json`):
- `no_v75` (`T=1024`): `51.73%` MFU
- `v75_12l` (`T=512` warmup / `T=1024` / `T=2048 mb4` / `T=2048 mb2`): `49.57%` / `51.75%` / **`56.50%`** (`11,215.5 MiB`) / **`56.59%`** (`7,047.3 MiB`)
- `v75_k3` (`T=1024` / `T=2048 mb4`): `50.99%` / **`55.13%`**

On matched `16.384M`-token FineWeb screens (`250` steps):
- `no_v75`: `Rep64K = 5.5718`
- `v75_12l_fixed` (`T=1024`): `Rep64K = 5.4803`
- **`v75_12l_prog` (`T=512->1024->2048`)**: **`Rep64K = 5.4600`** (`5.4383 @ T=1024`), **Official `10.49M` Shard-0 = `5.4436`** (Selected winner)
- `v75_k3_prog`: `Rep64K = 5.6246` (`5.6111 @ T=1024`), Official `10.49M` = `5.6082`

### 3.2 Overnight `131.072M`-Token `v75` `12L` (`d_c=512`) Speedrun Push
From `.cache/w96_m4_diagnostics.json` metadata and full `10,485,760`-token official evaluation:

| Checkpoint | Step | Tokens Seen | Wall-Clock (`min`) | Sustained `tok/s` | `Rep64K` Val CE | Official `10.49M` Val CE | Official `PPL` | Official Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w96_m2_v75_12l` (Step 0) | `0` | `0.0M` | `0.00m` | — | `10.65606` | — | — | — |
| **`w96_m2_v75_12l_65m_ckpt.pt`** | `1000` | `65.536M` | `69.15m` | `15,831.7` | `4.72382` | **`4.719659`** | `112.13` | `26.0272%` |
| **`w96_m2_v75_12l_131m_ckpt.pt`** | `2000` | `131.072M` | `139.96m` | `15,626.6` | `4.342088` | **`4.372602`** | `79.2496` | `28.9504%` |
| `w95_unlooped_12l_d512_ckpt.pt` (`Wave 95`, FROZEN) | `—` | `65.54M` | `45.11m` | `~24,200` | — | **`3.994924`** | `54.3217` | `32.1154%` |

**Honest Post-Mortem on `H3` Gap**: Wave 96 `v75` improved smoothly and monotonically by **`-6.28` nats** (`10.6561 -> 4.3726`), with `65.54M -> 131.07M` contributing **`-0.3471` nats**, yet remained `+0.7247` nats behind FROZEN Wave 95 (`3.9949`) at `65.54M` tokens. Two structural factors explain this: (1) Wave 96's genuine bipartite matrix entanglement + `p=2` Born POVM readout costs `~1.57×` more FLOPs/token than Wave 95 (`15,627` vs `~24,200 tok/s`), and (2) unnormalized Born squared overlaps `|<psi, W_v>|^2` over `50,304` padded tokens converge more slowly under fixed step budgets than classical cross-entropy logits.

---

## 4. Milestone M3: Sparse Hard-Block Smart Block-Diffusion Shootout

### 4.1 Triton Sparse-Joint Hardware Gate & `16.38M` Ablation
- **Triton Kernel Gate (`.cache/w96_m3_gate.json`)**: `5/5` parity checks passed against eager BF16 reference (`fwd max_diff <= 0.015625`, `bwd max_diff <= 0.000488`), `0` Dynamo graph breaks, **`50.27%` MFU** at `B=16` (`8,541.8` clean / `11,745.0` canvas `tok/s`) and **`50.34%` MFU** at `B=32` (`8,553.6` clean / `11,761.2` canvas `tok/s`).
- **`16.384M` Ablation (`.cache/w96_m3_ablation_results.json`)**: `uniform_bd` reached `4.7727` AR / `6.7164` `t=0.90` at `11,261.1 tok/s`; `smart_bd` (`v2` reducible surprise) reached `4.7755` AR / `7.2879` `t=0.90` at `8,506.9 tok/s`.

### 4.2 Fair 4-Arm Shootout (Matched Tokens & Matched Wall-Clock, `.cache/w96_m4_diagnostics.json`)
| Arm | Stage-1 Seed | Clean Tokens | Total Train Wall (`min`) | Official `10.49M` AR Val CE | `t=0.90` Denoising NLL (`Top-1`) | KV `s=8` Parallel vs AR Speedup (`tok/s`) | Bipartite $\rho_A$ `(Purity, Entropy)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pure_ar` (`131M`)** | Scratch | `131.072M` | `139.96m` | **`4.372602`** (`28.95%`) | `10.210125` (`0.92%`) | `1.395×` (`24.12 vs 17.29`) | `(0.126102, 2.267787)` |
| **`stage2_sparse_bd_b16`** | `65.54M` AR (`69.15m`) | `65.536M + 65.536M` (`131.07M`) | `197.79m` (`+128.63m`) | **`4.739238`** (`24.71%`, `+0.0196` vs seed) | **`7.021572`** (**`8.41%`**, `-3.1886` nats) | `1.373×` (`23.58 vs 17.17`) | `(0.125104, 2.270992)` |
| **`interleaved_sparse_bd_b16`** | Scratch | `65.536M` | `116.67m` | `5.304984` (`19.89%`) | `7.295593` (`6.71%`) | `1.383×` (`23.28 vs 16.83`) | `(0.126574, 2.265423)` |
| **`interleaved_sparse_bd_b32`** | Scratch | `65.536M` | `113.69m` | `5.390592` (`19.47%`) | `7.518431` (`6.24%`) | **`2.697×`** (`46.09 vs 17.09`) | `(0.126325, 2.265709)` |

### 4.3 Critical Integrity Disclosure (Challenger M3 Challenge 2)
Challenger M3's independent audit established that `_apply_causal_half_key_shift` executes on global (`window_size=0`) layers during `pure_ar` (`Wave96QuantumBlock.forward`), whereas it is skipped inside `Wave96BlockDiffusion.forward_sparse_joint`. Consequently, handing off `w96_m2_v75_12l_65m_ckpt.pt` from `pure_ar` into `stage2_sparse_bd_b16` caused an immediate **`+0.4795` nat** initial CE jump at Stage-2 Step 0 before 1,000 steps of Stage-2 training re-adapted the global layers (`-0.0100` nat post-adaptation difference).

### 4.4 Decoded English Greedy Samples (`s=8` KV-Cached Prompt Continuation)
From `.cache/w96_m4_diagnostics.json` (prompt from FineWeb Shard 0: *"After completing renovations on their headquarters in Pittsford, the duo have settled into ... ranging in cost from $25"*):
- **`pure_ar @ 131M` (AR)**: `" to $25.\nThe company has been working on a new project for the past two years, and has been working on a new project for the past two years..."`
- **`stage2_sparse_bd_b16` (AR)**: `",000 to $1,000.\nThe company has been working on a new home for the past few years, and has been working on a new home for the..."`
- **`stage2_sparse_bd_b16` (Parallel BD `s=8`)**: `",000 to $2525,000 construction, the $, and $, $25, $ $25, $25, $, $25,, $25, $25, $ $25..."` (recognizes `$25,000` / `construction` locally but lacks multi-token sequential syntax at `t=0.90` -> single-pass parallel greedy decode without confidence-based iterative unmasking).
- **`interleaved_sparse_bd_b32` (Parallel BD `s=8`, `2.697×` faster)**: `" million.,,, and,,,, and,, and and,,,,,,,,,"`

---

## 5. Milestone M4: Full `10,485,760`-Token Official `FineWeb` Shard-0 Rare-Token & Entity Repetition Diagnostic (`H5`)

Evaluated deterministically (`@torch.no_grad()`, zero training-shard peeks, `WAVE96_RARE_BPE_ID_MIN = 15,000`, `WAVE96_BOS_TOKEN_ID = 50,256` per-document set reset) across all **`10,485,760`** Shard-0 tokens (`.cache/w96_m4_diagnostics.json`; target `H5 >= +1.50` nats):

| Checkpoint | Tail `1st -> 2nd+` (`Gain`) | Entity `1st -> 2nd+` (`Gain`) | Combined `1st -> 2nd+` | Combined Gain (`nats`) | `H5 (>= 1.50)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`w95_unlooped_12l_d512_ckpt`** (`Wave 95`, FROZEN) | `8.1091 -> 4.5868` (`+3.5223`) | `7.2190 -> 3.9693` (`+3.2497`) | `7.4499 -> 4.0565` | **`+3.3934`** | **PASS (`True`)** |
| **`w96_m2_v75_12l_65m_ckpt`** (`Wave 96 AR 65.5M`) | `9.3370 -> 7.4386` (`+1.8983`) | `8.0275 -> 5.9547` (`+2.0728`) | `8.4592 -> 6.2381` | **`+2.2211`** | **PASS (`True`)** |
| **`w96_m2_v75_12l_131m_ckpt`** (`Wave 96 AR 131.1M`) | `8.8102 -> 6.3188` (`+2.4914`) | `7.6788 -> 5.0090` (`+2.6698`) | `8.0208 -> 5.2750` | **`+2.7458`** | **PASS (`True`)** |
| **`w96_m3_stage2_bd_b16_ckpt`** (`Stage-2 BD 131.1M`) | `9.2931 -> 7.5941` (`+1.6990`) | `8.0263 -> 6.1212` (`+1.9051`) | `8.4234 -> 6.4076` | **`+2.0157`** | **PASS (`True`)** |
| **`w96_m3_interleaved_bd_b16_ckpt`** (`Scratch BD 65.5M`) | `9.9364 -> 9.4006` (`+0.5358`) | `8.3940 -> 7.9367` (`+0.4574`) | `8.9414 -> 8.1683` | `+0.7732` | `False` |
| **`w96_m3_interleaved_bd_b32_ckpt`** (`Scratch BD 65.5M`) | `10.0211 -> 9.5213` (`+0.4999`) | `8.4450 -> 8.0793` (`+0.3657`) | `9.0154 -> 8.3036` | `+0.7118` | `False` |

*Sample Counts (`10,485,760` Shard-0 tokens)*: `tail_first = 768,519`, `tail_repeat = 251,526`, `entity_first = 758,059`, `entity_repeat = 333,905`, `combined_first = 1,264,470`, `combined_repeat = 480,750`. Scaling Wave 96 AR from `65.5M -> 131.1M` increased in-context repetition copying by **`+0.5247` nats** (`+2.2211 -> +2.7458` nats), and Stage-2 Sparse BD preserved **`+2.0157` nats** (`H5=True`) while gaining `-3.05` nats on masked denoising.

---

## 6. Verification, Reusable Tooling, & Colab Fleet Cleanup Manifest

- **New Reusable Modules & CLIs Exported in `qdlblocks.{kernels,layers,models,optim,benchmarks}`**:
  - `src/qdlblocks/layers/wave96_quantum_blocks.py`, `src/qdlblocks/layers/wave96_born_povm_readout.py`, `src/qdlblocks/layers/wave96_sparse_bd_helpers.py`
  - `src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py` (`wave96_sparse_bd_attn`)
  - `src/qdlblocks/models/wave96_quantum_speedrun_gpt.py` (`Wave96QuantumSpeedrunGPT`, `Wave96BlockDiffusion`)
  - `src/qdlblocks/optim/wave96_optimizers.py`, `src/qdlblocks/benchmarks/wave96_speedrun_adapter.py`, `src/qdlblocks/benchmarks/wave96_repetition_diagnostic.py` (`evaluate_shard0_rare_repetition`)
  - `scripts/bench_wave96_mfu.py`, `scripts/run_wave96_speedrun.py`, `scripts/run_wave96_bd_shootout.py`, `scripts/eval_wave96_diagnostics.py`
- **Verification Gates Run After Final Edit**:
  - `scripts/ast_signature_and_length_linter.py --strict` across all Wave 96 `.py` files (`<= 1,000` SLOC, `<= 8` args, `0` semicolons)
  - `scripts/custom_autograd_efficiency_linter.py` on `wave96_born_povm_readout.py` & `wave96_sparse_bd_attn_custom_op.py`
  - `scripts/verify_plan.py --plan 116 --stage all` & `scripts/verify_agent_compliance.py --frozen-baseline .cache/frozen_legacy_hashes.json` (`33/33` frozen files intact)
  - `pytest`: `tests/test_wave96_quantum_restoration_unit.py`, `tests/test_wave96_sparse_bd_unit.py`, `tests/test_wave96_contract_and_structural_e2e.py`, and `tests/test_wave96_quantum_restoration_e2e.py` (`65 passed, 0 skipped, 0 failed`)
- **Colab Fleet & GPU Hygiene**:
  - `scripts/monitor_colab_runs.py --once` verified `active_colab_sessions: 0` (`0` leftover active Colab sessions; all remote GPU/TPU slots `Idle / Not Running` or `Completed`).
  - `nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader` verified `0` active GPU compute processes on `RTX 5060 Ti`.
