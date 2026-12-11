# Wave 101+ Technical Analysis & Prioritized R&D Experiment Roadmap

> **Execution Status Note**: This roadmap documents the pre-execution R&D technical analysis (`T1`–`T11`, `P0`–`P12`). For the completed Wave 102 execution outcomes (`M1`–`M5`, contingent `P10` `JAX/Pallas`, `4x 250M` TPU scaling, `200M` Classical Anchor, `P4`/`P7`/`P8`, Depth-12 findings, and `P11` formal deferral), see [`EXPERIMENT_PLAN_122.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_122.md).

**Scope**: Rigorous technical assessment and prioritized R&D roadmap for `QuantumDLBlocks` post-Wave 101 (`Wave101ColabQuantumGPT`, `EXPERIMENT_PLAN_121.md`), grounded in verified Wave 95–101 measurements, repository code paths, and `TorchTPU` (`v5e-1`) environment diagnostics.

**Guardrail Boundary**: All pure-quantum proposals strictly enforce AR-only modeling, `0` forbidden ops (`exp`, `softmax`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`), `0` `complex64`/`complex128` allocations, `0` `.item()` syncs inside hot compiled steps, `INT8_DELTA == 0.0` equatorial phase round-trip invariance, Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`, `<BOS> = 50,256`), strict zero-data-peek Step-0 legality, and Rule 6 (zero edits to frozen legacy files or Waves 95–101). Where a roadmap option intentionally leaves pure-quantum op-purity (Topic 10 Classical Anchor) or requires an explicit op-purity rewrite (Topic 8 multi-label BCE), that boundary is explicitly flagged.

---

## 0. Verified Wave 101 Empirical Baselines & Constraints

| Baseline / Artifact | Configuration & Hardware | Tokens | Official `10.49M` Shard-0 Val CE | `Rep64K` Val CE | Key Telemetry / Constraint |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`w100_arm5_8l_d1024_ve128`** (`.cache/w100_gate_arm5_ve128.json`, `EXPERIMENT_PLAN_120.md`) | `8L × d_c=1024`, `VE-128`, `1×(32×32)` bipartite, `beta_span=32.0`, `355.69M` params (`RTX 5060 Ti`, `mb=4`) | `65.54M` (`0` cd) | **`4.2973`** (`29.25%` Top-1) | — | `51.82%` BF16 MFU (`30.06 TF` `FlopCounterMode` / `3.461B` true GEMM FLOPs/tok), `10.89–11.02 GiB` VRAM, `beta_eff = 48.89 / 54.63` (`89.5%`) |
| **`w101_local_8l_d1024_beta64_200m`** (`.cache/w101_local_8l_d1024_beta64_200m.json`) | `Wave101ColabQuantumGPT` (`8L × d_c=1024`, `355.69M`: `205.70M` trunk, `103.08M` readout, `26.80M` readin, `20.10M` VE), `beta_span=64.0`, `64K->128K` ramp | `200.02M` (`0` cd) | **`3.9592`** (`52.42` PPL, `31.86%` Top-1) | `3.9598` | `9,349.3 tok/s`, `11.02 GiB` VRAM, `0` NaN, `beta_eff = 74.14 -> 79.99 -> 82.77 / 86.63` (`95.5%`), `S(rho_A) = 2.9481`, `purity_a = 0.064165` |
| **`w101_local_8l_d1024_beta128_250m_wsd`** (`.cache/w101_local_8l_d1024_beta128_250m_wsd.json`) | WSD continuation from `200M` with `beta_span=128.0` (`beta_max=150.63`), `128K` batch (`RTX 5060 Ti`, `mb=4`) | `250.09M` (`WSD`) | **`3.7306`** (`41.70` PPL, `34.12%` Top-1, `-0.2287` vs `200M`) | `3.7311` | `9,408.7 tok/s`, `10,893.8 MiB` VRAM, `0` NaN, **`beta_eff = 97.51 / 150.63` (`64.7%`)**, `S(rho_A) = 2.9582`, `purity_a = 0.063174` (`R_eff = 15.83`) |
| **Critical Batch Probe** (`.cache/w101_critical_batch_probe.json`) | `w100_arm5_8l_d1024_ve128` (`B_small=2K`, `B_big=262K`) | `0M` / `65.54M` | — | — | `@65.5M`: `phase_tables B_simple = 334,361`, `trunk_muon = 33,605`, `readout_head = 3,495` (**`95.7×` disparity**); `PolarExpress` cos vs `262K` = `0.455 @ 64K`, `0.679 @ 128K` |
| **TPU `v5e-1` Probe** (`tpu_probe_v5e1.jsonl`) | Google Colab `V5E1` (`py 3.13.18`, `torch 2.14.1+cpu`, `PrivateUse1='tpu'`, `jax 0.11.2`, no `torch_xla`) | Synthetic | — | — | `16.91 GB` HBM (`47.0 GB` host RAM), `197 TFLOP/s` BF16 peak; `4096×4096` BF16 `torch.compile(..., backend='tpu')` hit **`186.1 TFLOP/s` (`94.5%` MFU, `2.04s` compile)** |
| **Wave 101 `TorchTPU` `V=50304`** (`.cache/w101_torchtpu_v5e1_bench.json`, `mb=4, T=1024`) | `Wave102TorchTPUWave101Model` (`8L×1024`, `355.69M`, `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256`, `sync=10`) | `1.475M` (`360` st, `120.90s`) | — | — | **`12,197.0 tok/s`** (`+30.5%` vs RTX 5060 Ti), **`42.208 TFLOP/s` (`21.425%` model MFU)** / **`52.913 TFLOP/s` (`26.860%` exec MFU @ `4.3382` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `4.6067`/`56.187`/`28.522%` before `use_reentrant=False` `EarlyStop` `w_down` correction)*, `compile=141.36s`, `CV=0.168%`, `peak_hbm=16.8965 GB` (`sync=2` smoke `.cache/w101_torchtpu_v5e1_smoke_sync2.json`: `13,236.88 tok/s`, `57.424 TF`/`29.149%` exec MFU, `13.5483 GB`; Challenger `15s` repro: `13,229.26 tok/s`, `23.238%` model/`29.133%` exec MFU, `13.5483 GB`), `0` NaN, `op_purity=True`, `INT8_DELTA=0.0`; unckpt `mb=4` hit `18.08 GiB > 15.75 GiB` XLA OOM |
| **Wave 101 `TorchTPU` `V=65536`** (`.cache/w101_torchtpu_v5e1_v65536.json`, `mb=4, T=1024`) | Power-of-2 `V_pad=65536` (`400.55M`, `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256`, `sync=4`) | `393.2K` (`96` st, `30.72s`) | — | — | **`12,801.16 tok/s`**, **`46.694 TFLOP/s` (`23.703%` model MFU)** / **`58.729 TFLOP/s` (`29.812%` exec MFU @ `4.5878` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `4.8562`/`62.165`/`31.556%`)*, `compile=142.53s`, `CV=0.051%`, `peak_hbm=16.6663 GB`, `0` NaN (`3.6477` model / `4.5878` exec GFLOPs/tok) |
| **Wave 101 `TorchTPU` `--include-opt`** (`.cache/w101_torchtpu_v5e1_opt.json`, `mb=4, V=50304`) | Full fwd+bwd+opt (`StiefelMuon+AdamW`, `sync=2`, checkpointed blocks+readout) | `188.4K` (`46` st, `20.19s`) | — | — | **`9,333.56 tok/s`**, `32.299` model (`16.395%`) / `40.491` exec (`20.554%`) TFLOP/s @ `4.3382` GFLOPs/tok *(raw `.cache` recorded uncalibrated `42.996`/`21.826%`)*, `compile=164.72s`, `CV=1.378%`, `peak_hbm=12.8130 GB`, **`loss 13.95 -> 0.1623`**, `0` NaN (`FlopCounterMode` parity `8.88e-5%`, `.cache/w102_full_8l_flop_counter.json`) |

---

## 1. Detailed Technical Analysis of Open R2 Topics (T1–T11 + Looped)

### T1. Unbounded Readout Sharpness (`beta`) & Early-Noise Anti-Stall Scheduling

#### Verified Codebase & Empirical Evidence
- In `Wave98MultiFockReadout` (`src/qdlblocks/layers/wave98_multi_fock_readout.py:51-52, 449-450, 520-527`), the base Parseval $\mu\text{P}$ sharpness is `beta_0 = WAVE98_PARSEVAL_C_STAR * sqrt(2 * d_c)` $= 0.50\sqrt{2048} = \mathbf{22.6274}$ at $d_c = 1024$.
- The current parameterization maps unconstrained `beta_raw` into a **bounded** interval $(0.125\,\beta_0,\, \beta_0 + \beta_{\text{span}})$:
  $$b_{\text{pos}} = \frac{b_{\text{raw}}}{\sqrt{1 + b_{\text{raw}}^2}} \in (-1, 1), \qquad \beta_{\text{eff}} = \begin{cases} \beta_0 + \beta_{\text{span}}\, b_{\text{pos}}, & b_{\text{raw}} \ge 0 \\ \beta_0(1 + 0.875\, b_{\text{pos}}), & b_{\text{raw}} < 0 \end{cases}$$
- **Repeated Ceiling Saturation**:
  - `Wave 97` ($\beta_{\max} = 30.0$): saturated to `29.73 / 30.0` (`99.1%`) by `65.5M` tokens.
  - `Wave 100` ($\beta_{\text{span}} = 32.0, \beta_{\max} = 54.63$): saturated to `48.89 / 54.63` (`89.5%`) by `65.54M` tokens.
  - `Wave 101` ($\beta_{\text{span}} = 64.0, \beta_{\max} = 86.63$, `w101_local_8l_d1024_beta64_200m`): climbed `74.14` (`65.5M`) $\to$ `79.99` (`131.1M`) $\to$ **`82.77 / 86.63` (`95.5%`)** at `200.02M` tokens. Once `rescale_beta_raw_for_new_span_` expanded `beta_span` to `128.0` ($\beta_{\max} = 150.63$) in `w101_local_8l_d1024_beta128_250m_wsd`, **`beta_eff` immediately jumped from `82.77 -> 97.51` (`64.7%`)** in just `50M` WSD tokens alongside a **`-0.2287`-nat Official `10.49M` drop (`3.9592 -> 3.7306`)**—proving the `86.63` ceiling was actively throttling sharpness!
- **Cubic Gradient Decay Pathology**: Differentiating the positive branch yields
  $$\frac{d\beta_{\text{eff}}}{db_{\text{raw}}} = \beta_{\text{span}}\,(1 + b_{\text{raw}}^2)^{-3/2}.$$
  At `200M` tokens ($b_{\text{pos}} = (82.77 - 22.6274)/64 = 0.9397 \implies b_{\text{raw}} \approx 2.749$), the gradient scale is $(1 + 2.749^2)^{-3/2} = \mathbf{0.0399}$—a **`25×` attenuation**! Bumping `WAVE101_BETA_SPAN_WIDE = 128.0` ($\beta_{\max} = 150.63$) only postpones saturation rather than eliminating the $(1 + b_{\text{raw}}^2)^{-3/2}$ singularity.

#### Algebraic Unbounded Positive Parameterizations (`0` `exp`/`softplus`)
To stay 100% op-pure (`0` `exp`/`softplus`) while keeping $\beta_{\text{eff}} > 0$ everywhere and eliminating vanishing gradients as $\beta_{\text{eff}} \to \infty$, we evaluate two algebraic parameterizations centered at $\beta_{\text{eff}}(0) = \beta_0 = 22.6274$:

1. **Recommended — Linear-Asymptote Algebraic Softplus ($\mathcal{A}_+$)**:
   $$\beta_{\text{eff}}(b_{\text{raw}}) = \beta_{\text{floor}} + (\beta_0 - \beta_{\text{floor}})\left(s \cdot b_{\text{raw}} + \sqrt{(s \cdot b_{\text{raw}})^2 + 1}\right), \qquad \beta_{\text{floor}} = 0.125\,\beta_0 = 2.828,\quad s = 0.50.$$
   - At $b_{\text{raw}} = 0$: $\beta_{\text{eff}}(0) = \beta_{\text{floor}} + (\beta_0 - \beta_{\text{floor}}) \cdot 1 = \beta_0 = 22.6274$ (exact Parseval $\mu\text{P}$ Step-0 initialization).
   - As $b_{\text{raw}} \to -\infty$: $\beta_{\text{eff}} \to \beta_{\text{floor}} > 0$ algebraically without clipping.
   - As $b_{\text{raw}} \to +\infty$: $\beta_{\text{eff}} \sim 2 s (\beta_0 - \beta_{\text{floor}}) b_{\text{raw}} = 19.80\, b_{\text{raw}}$ with **constant asymptotic derivative** $\frac{d\beta_{\text{eff}}}{db_{\text{raw}}} \to 2 s (\beta_0 - \beta_{\text{floor}}) = \mathbf{19.80} > 0$ (no cubic gradient collapse, no quadratic curvature explosion under AdamW!).
2. **Alternative — Asymmetric Quadratic-Linear Hybrid**: $\beta_0 \cdot \phi_+(b_{\text{raw}})^2$ where $\phi_+(b) = \frac{b + \sqrt{b^2+1}}{2}$. Rejected as primary because $\frac{d^2\beta}{db^2}$ grows linearly, causing AdamW step oscillations once $\beta_{\text{eff}} > 100$.

#### Early-Noise Anti-Stall Schedule & Trade-Offs
- **Why early `beta` spikes stall trunk learning**: In `Wave98MultiFockReadout`, logits scale as $\beta_{\text{eff}} \cos\theta_{\text{vac}} (\dots)^p$ with $p=4$. If `beta_raw` (`povm_lr = 0.02` in `Wave96OptConfig`) shoots upward while trunk kets and `w_vocab` rows are still unaligned (Steps `0..200`, `0–13M` tokens), softmax-free negative gradient pressure collapses onto a few random high-overlap tokens and starves orthogonal `w_vocab` alignment.
- **Concrete Schedule**:
  1. Freeze `beta_raw` (`lr_mult_beta = 0.0`) during linear LR warmup (`steps 1..100`, `~6.5M` tokens) so initial updates align `w_vocab` and `wte` at exact Parseval scale $\beta_0 = 22.63$;
  2. Ramp `beta_raw` LR smoothly (`0.25× -> 1.0×` over `steps 100..400`, `6.5M–26M` tokens) with `s = 0.50` and `base_lr_beta = 0.01` (half of `povm_lr = 0.02`, giving smooth `d(beta_eff)/step <= 0.25`);
  3. Apply a soft `weight_decay = 1e-4` on `max(0, b_raw)` **only** if `beta_eff` exceeds `300.0` (numerical BF16 safety for $u_+^4$, since `150^4` is normalized inside `z_t` via `log(z_t) - log(i_y)`, whereas `beta_eff * (1 + u_c - detune)` stays well inside `float32` dynamic range up to $\beta_{\text{eff}} \le 500$).
- **Priority & Quantitative Acceptance Gate**: **Test Now on TPU & GPU (Wave 102)**. **Pass Gate**: `beta_eff` rises smoothly past `97.51` (`115–160+` at `350M+` with zero ceiling stall or cubic gradient collapse), `0` NaNs, `0` `exp`/`softplus`, and improves Official `10.49M` Val CE by **`<= -0.03` nats** vs `beta_span = 128.0` at `350M` (`<= 3.93` at `200M` constant LR / `<= 3.69` at `250M` WSD).

---

### T2. Bipartite Entanglement Scaling (`64×64` / `128×128` vs. `32×32`)

#### Verified Codebase & Empirical Evidence
- `Wave96BipartiteMatrixEntangler` (`src/qdlblocks/layers/wave96_quantum_blocks.py:342-535`) reshapes the normalized complex state into `(num_mat_heads, mat_dim, mat_dim)` (`H_mat × d × d`). Its **zero-projection invariant** (`lines 373-382`) holds iff `flat_mat_dim = H_mat * mat_dim^2 == d_c`:
  - At `d_c = 512`: `2 × (16×16)` (`flat_mat_dim = 512`, `0` projections), measured `purity_a = 0.1312`, `S(rho_A) = 2.239` nats (`80.7%` of $\ln 16 = 2.7726$, Schmidt rank `7.62`).
  - At `d_c = 1024`: `1 × (32×32)` (`flat_mat_dim = 1024`, `0` projections), measured in `w101_local_8l_d1024_beta64_200m` at `S(rho_A) = 2.9481` nats (`85.1%` of $\ln 32 = 3.4657$) and `purity_a = 0.064165` (**Schmidt rank = `15.58`**).
- When `flat_mat_dim != d_c`, the module instantiates dense complex lifting matrices `in_proj: PackedComplexLinear(d_c -> flat_mat_dim)` and `out_proj: PackedComplexLinear(flat_mat_dim -> d_c)`.

#### Exact Compute & Memory Penalty at `d_c = 1024`
| Bipartite Layout (`d_c = 1024`) | `flat_mat_dim` | Extra `in_proj + out_proj` Params / Layer | Extra Params Across `8L` | Extra Fwd+Bwd FLOPs / Tok (`8L`) | `S_max = ln(d)` | HBM / Purity Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1 × (32×32)` (Current)** | `1,024` | **`0`** | **`0`** | `12.6M` (`U_A Psi U_B^T` only) | `3.4657` (`2.948` meas.) | **Optimal** (`85.1%` saturated, zero projection bottleneck) |
| **`1 × (64×64)`** | `4,096` | **`+16.78M`** (`2×2×1024×4096`) | **`+134.22M`** *(+`0.123M` `U_A,U_B,ctrl_phi` = `+134.34M`)* | **`+1.611 GFLOPs/tok`** (`+46.5%` total FLOPs!) | `4.1589` | Total params explode `355.7M -> 490.0M`; squeezes `16.91 GB` TPU HBM |
| **`1 × (128×128)`** | `16,384` | **`+67.11M`** (`2×2×1024×16384`) | **`+536.87M`** *(+`0.66M` unitaries = `+537.5M`)* | **`+6.442 GFLOPs/tok`** (`+186%` total FLOPs!) | `4.8520` | Total params `893.2M` — **OOM on `16.91 GB` TPU `v5e-1`** |

- **Empirical Precedent**: In `EXPERIMENT_PLAN_118.md:156`, forcing a larger rectangular bipartite state via projection/mismatch (`arm5_bipartite_rect16x32` at `d_c = 512`) raised `S(rho_A)` from `2.2566 -> 2.4998`, yet **degraded Official `10.49M` Val CE by `+0.0339` nats** (`5.1345` vs `5.1006`). Linear lift projections create a low-rank bottleneck (`rank <= d_c = 1024` inside $\mathbb{C}^{4096}$) that cannot be authentically populated by an `8L × d_c=1024` trunk.

#### Priority & Recommendation
- **Defer / Drop** `64×64` and `128×128` at `d_c = 1024`. Keep `1 × (32×32)` as the canonical `d_c = 1024` entangler (zero projection bottleneck, already `85.1%` of $\ln 32$). Only scale bipartite dimension when trunk width satisfies the zero-projection invariant (`2 × (32×32)` at `d_c = 2048`, or `1 × (64×64)` at `d_c = 4096`). *(Note: optionally test `use_mcweeny=True` only at eval or on 1–2 layers if higher marginal purity is ever desired, though Wave 91–101 showed penalty-free `use_mcweeny=False` wins on Val CE.)*

---

### T3. Factored / Prototype / Sparse-Overlap Vocab Readout & Per-Layer AdamW Cadence

#### Verified Critical-Batch Disparity & Codebase Gaps
From `.cache/w101_critical_batch_probe.json` (`ckpt_65m`, `65.54M` tokens, loss `4.4011`):
- `phase_tables` (`25.76M` Read-In + `20.10M` VE): $\widehat{B}_{\text{simple}} = \mathbf{334,360.7}$ (`signal_g2 = 1.1825e-6`, `noise_tr = 0.39537`).
- `trunk_muon` (`205.70M` complex linear/Stiefel): $\widehat{B}_{\text{simple}} = \mathbf{33,605.4}$ (`signal_g2 = 0.062100`, `noise_tr = 2,086.90`), `PolarExpress` cosine vs `262K` = `0.4546 @ 64K`, `0.6788 @ 128K`.
- `readout_head` (`103.08M` `w_vocab (50304, 2048)` + `povm_theta`): $\widehat{B}_{\text{simple}} = \mathbf{3,495.2}$ (`signal_g2 = 0.047037`, `noise_tr = 164.40`).
- **Root Cause of `95.7×` (`~96×`) Disparity**: Each token puts positive attraction on `1` target row of `w_vocab` while pushing down `50,256` negative rows densely, so row-level gradient noise variance stays high relative to per-token target signal (`B_simple = 3.5K`), whereas `phase_tables` only touch visited tokens per batch (`B_simple = 334K`).

#### Factored / Prototype / Sparse-Overlap Readout on TPU Shapes (`50,304` vs `65,536`)
- **TPU Shape Alignment (Analytic vs. Live `v5e-1` Measurement)**:
  - TPU `v5e-1` systolic MXUs operate on `128×128` tiles. Analytically, `V_pad = 50,304 = 393 × 128` (`50,304 % 128 == 0`) is already `128`-aligned with only `47` pad columns (`0.09%` overhead), whereas `V_pad = 65,536` adds `15,279` ancilla columns (`+30.3%` readout columns, `+5.4%` total model FLOPs/tok: `3.4605 -> 3.6477 GFLOPs/tok`).
  - **Live `tpu_probe_v5e1` Finding** (`.cache/w101_torchtpu_v5e1_v65536.json` vs `.cache/w101_torchtpu_v5e1_bench.json`): On `v5e-1`, padding `V_pad` to power-of-2 `65,536` (`sync=4`, `30.72s`) actually achieved **higher steady throughput (`12,801.16 tok/s`, `CV = 0.051%`)** and **higher BF16 MFU (`46.694 TFLOP/s` = `23.703%` model / `58.729 TFLOP/s` = `29.812%` executed)** than `V_pad = 50,304` (`sync=10`: `12,197.0 tok/s`, `21.425%` model / `26.860%` executed; `sync=2` `5s` smoke `.cache/w101_torchtpu_v5e1_smoke_sync2.json`: `309.181 ms` vs `319.759 ms`, only `+3.4%` step time!). Thus XLA/MXU tiling strongly favors power-of-2 `65,536` (`2^16`) vocab columns over odd-multiple `393 × 128 = 50,304`, and pairing `St(2048, 512)` factored readout with `V_pad = 65,536` cuts the `65,536` column cost by `4×` (`33.55M` params instead of `134.29M`).
- **Existing Unwired Primitives**: The repo already contains `QubitEnsembleReadout` (`parseval_proto` `256` prototypes, `grouped_coincidence` in `src/qdlblocks/layers/qubit_phase_lift.py:177-187`), `SharedStiefelSubspaceFrameBoundary` (`128D` vocab sphere + `St(512, 128)` frames in `src/qdlblocks/benchmarks/quantum_subsystem_vocab_lab.py:703-720`), `LudersSequentialInstrumentBoundary` (`256 ⊕ 197`), and `FatQuantumSpeedrunGPT` `int8_tied` (`fat_quantum_speedrun_gpt.py:113`), **none** of which are wired into `Wave98MultiFockReadout`.
- **Two Concrete Pure-Quantum Wave 102 Readout Designs**:
  1. **Stiefel Subspace-Factored Vacuum Homodyne (`2048 -> R_sub -> 50,304`, `R_sub = 512` or `384`)**:
     - Project normalized hidden state through a Stiefel-orthogonalized frame $U_{\text{out}} \in \operatorname{St}(2048, 512)$ (`2.1M` params, optimized by `StiefelMuon`), then compute Vacuum-Homodyne $u_+^4$ against unit-norm $W_{\text{sub}} \in \mathbb{R}^{50304 \times 512}$ (`25.76M` params, `% 128 == 0`).
     - **Impact**: Cuts `readout_head` params by **`73%`** (`103.1M -> 27.9M`, saving `~0.60 GB` HBM), cuts readout FLOPs by **`75%`** (`618M -> 155M` FLOPs/tok, **`-13.4%` total model FLOPs**!), and triples per-parameter gradient SNR (`B_simple` rises from `3.5K` toward `15K–30K`).
  2. **Shared-Prototype + Sparse-Overlap Residual (`K_proto = 256` or `512` coarse clusters + $L$-hot sparse overlap)**:
     - Compute `256` exact prototype overlaps (aligned to `2 × 128` TPU tiles) plus a small `128D` residual/sparse-overlap code (`4` overlapping codes per token in `50,304`, using an algebraic 2-stage conditional Born product $P(v|h) = P(c(v)|h) \cdot P(v | c(v), h)$ or additive `K_proto` shared basis + `128D` token residual). Note: a conditional 2-stage `256 × 197` tree (`50,432 = 394 × 128` padded) reduces readout GEMM FLOPs by **`> 95%`** while letting `256` dense prototypes absorb negative-class variance (`B_simple` jumps `> 50K`), though pure-quantum $p=4$ Vacuum Homodyne must be verified not to lose >`0.02` nats from coarse clustering.
  - **Recommendation**: Test **Subspace-Factored (`2048 -> 512 -> 50,304`, `St(2048, 512)`)** first (preserves single-GEMM flat calibration + exact `128`-aligned `50,304` shape), alongside `256 × 197` hierarchical Born as an aggressive FLOP-reduction arm.

#### Per-Layer / Per-Group AdamW Cadence (`update_every`) vs. LR Scaling vs. Accumulation
| Strategy for `96×` Disparity | Mathematical Effect on `B_simple` Mismatch | Optimizer State & HBM Impact | XLA / `TorchTPU` Static-Graph Impact | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **A. Decoupled LR Scaling (Current W101)** | Scales `muon/phase` LR (`1.0->1.25->1.45`) vs `head` LR (`1.0->1.10->1.15`). Partial fix: `readout_head` still updates at `128K–256K` (`>> 3.5K` `B_simple`). | `0` extra HBM, `1` compiled step graph. | **Clean**: single static HLO graph. | Good baseline; incomplete if `head` lags at `256K`. |
| **B. Separate AdamW Cadence (`phase/trunk` every `k=4` steps, `readout_head` every `1` step)** | Lets `readout_head` take `4×` more steps (`64K` micro-batches) while `phase/trunk` accumulate to `256K`. | **Requires `+0.82 GB` extra FP32 grad buffer** for `trunk+phase` across `k` micro-steps, AND breaks $\beta_1, \beta_2$ unless $\beta_i^{\text{eff}} = \beta_i^k$. | **Severe**: `if step % k == 0` splits XLA into **2 separate compiled HLO graphs** (or forces `lax.cond` overhead) and causes `readout_head` weights to drift mid-accumulation for `trunk` gradients. | **Avoid on TPU** unless inner-loop unrolled statically (`for i in range(4)`). |
| **C. Factored Readout + Batch-Matched LR/Schedule (Recommended)** | Raises `readout_head` `B_simple` toward `15K–30K` (`4×–8×` reduction in `B_simple` gap!) + uses `sqrt(B/B_0)` scaling on `phase_tables` and conservative `min(1.15, (B/B_0)^0.2)` on `head`. | **`-0.60 GB` HBM saved** (`St(2048, 512)` readout). | **100% XLA-clean**: single static HLO step graph, zero extra accum buffers. | **Test Now on TPU & GPU (Wave 102)**. |

---

### T4. CUDA-to-XLA & `JAX/XLA/Haliax/Levanter` Migration Assessment

#### Verified 6 TorchTPU Seams in Wave 101
Explorer 1 verified the exact 6 seams preventing unmodified `Wave101ColabQuantumGPT` from reaching peak BF16 MXU utilization on `TorchTPU` (`torch 2.14.1+cpu`, `PrivateUse1='tpu'`, `torch.compile(..., backend='tpu')`, zero `torch_xla`):
1. **`.is_cuda` and `torch.is_autocast_enabled()` guards** (on TPU, `.is_cuda == False` and `torch.is_autocast_enabled()` queries `"cuda"` and returns `False` inside `autocast("tpu", bfloat16)`):
   - `compiled_batched_polar_express.py:54,72,143,157,172` silently falls back to **uncompiled `float32` PolarExpress**;
   - `wave98_multi_fock_readout.py:297,329,506,549`, `wave99_structured_quantum_blocks.py:182,252,344`, `wave98_quantum_trunk_blocks.py:153,339`, `wave96_quantum_blocks.py`, `fat_quantum_blocks.py`, and `wave101_colab_quantum_gpt.py:322` (`fused=is_cuda`) all check `.is_cuda`.
2. **`_eager_fat_born_attn` forces `float32` GEMMs (`fat_born_attn_custom_op.py:966-995`)**: explicitly casts `Q, K, V` to `acc_dt = torch.float32` *before* `torch.matmul(qr_c, kr_t)` and `torch.matmul(u, vr_f)`, bypassing TPU `v5e-1`'s `197 TFLOP/s` BF16 MXUs onto FP32 ALUs!
3. **`@torch.library.custom_op("qdlblocks::wave96_tril_inv_complex")` (`wave96_quantum_speedrun_gpt.py:218-252`)**: CUDA-Inductor `custom_op` lacks a TorchTPU lowering, whereas `_inv_rec_tril_complex` (`lines 195-215`) is 100% pure PyTorch ops (`torch.bmm`, `torch.cat`, slicing) and lowers directly to XLA HLO.
4. **`Wave98MultiFockCEFn` (`wave98_multi_fock_readout.py:271-428`)**: `torch.autograd.Function` running `with torch.no_grad():`, pre-allocated `out=` buffers, and `dw_work.addmm_()` in a Python chunk loop (`Wave100WideQuantumGPT.enable_compiled_backbone()` also leaves readout uncompiled!). Replacing with pure-PyTorch chunked `F.linear` + optional `torch.utils.checkpoint` lets `TorchTPU` compile forward+backward end-to-end (and eliminates the `206.05M` FLOPs/tok `addmm_` undercount in `FlopCounterMode`).
5. **`OnlineCausalZipfTracker.update_from_targets_` (`wave98_multi_fock_readout.py:558-559`)**: calls `torch.bincount`, which must stay outside compiled XLA step graphs.
6. **Hardcoded CUDA runner APIs** (`torch.cuda.synchronize`, `torch.cuda.max_memory_allocated`, `torch.amp.autocast("cuda", ...)`) in `scripts/run_wave101_colab_scaling.py` and `scripts/run_wave100_width_scaling_ablation.py`.

#### Verified State of `src/qdlblocks_jax/`
Inspection of `src/qdlblocks_jax/__init__.py:1-213`, `pallas_flash_born.py`, `haliax_modules.py`, `levanter_model.py`, and `optim.py` confirms:
- `qdlblocks_jax` was built during Plans 001–005/023 for legacy **real-valued `ReLU`** (`maximum(scores, 0)`) `HaxQuantumBornGPT` (`pallas_flash_born.py`).
- It contains **internal JAX monkeypatches** (`_jtu.BuiltInKeyEntry`, `jax.core.is_constant_dim`, `_lax_numpy._einsum`, `__init__.py:10-16`) that are fragile under `jax 0.11.2`.
- **`0` Wave 96–101 complex primitives** exist in `qdlblocks_jax/` (missing: split-`(re, im)` `p=2` Born attention, `Wave96StableCompactWYHouseholder`, `Wave96BipartiteMatrixEntangler`, `Wave98StiefelKerrComplexMLP`, `Int8EquatorialPhaseTable`, `Wave98MultiFockReadout`, and Joint-Complex `PolarExpress`).

#### Realistic Engineering Estimate, Live `P0` Measurements, & `P0b` Decision Gate
| Migration Path | Engineering Effort | Kernel / Primitive Coverage | Risk & Velocity | Decision |
| :--- | :---: | :--- | :--- | :--- |
| **Path A: Clean Rule-6 `TorchTPU` Path (`wave102_torchtpu_bench_helpers.py` + `bench_wave101_torchtpu_mfu.py`)** | **`0.5–1.5` eng-weeks** *(`P0` bench complete)* | Reuses frozen Wave 96–100 sub-modules with BF16 split-`(re, im)` `tpu_pure_born_attn`, pure-PyTorch `_inv_rec_tril_complex`, pure-PyTorch chunked `F.linear` readout, `backend="tpu"` `PolarExpress`, and `torch.accelerator.synchronize()`. | **Low risk**: Live `tpu_probe_v5e1` `P0` achieved `0` NaNs, `0` forbidden ops, `8.88e-5%` `FlopCounterMode` parity, and **`12,197–12,801 tok/s`** (`+30.5%–36.9%` vs RTX 5060 Ti). | **COMPLETED `P0`; RUN `P0b` BEFORE `P10`** |
| **Path B: Full `JAX / Pallas / Haliax / Levanter` Port (`qdlblocks_jax`)** | **`4.0–6.0` eng-weeks** *(1 wk complex ops + Joint PolarExpress; 1.5 wk Pallas TPU `p=2` Born + `p=4` readout; 1.5 wk Haliax/Levanter sharding + `jax 0.11.2` fixes; 1 wk parity/compliance)* | Full native XLA/Pallas SRAM tiling + multi-chip GSPMD sharding (`v5e-8` / `v6e-8` pods). | **High opportunity cost**: delays Wave 102–103 scientific answers by 1+ month and splits the codebase across two frameworks. | **DEFER behind `P0b` gate** |

- **Live `P0` `TorchTPU` Findings & Analytical Consequence**:
  1. **Uncheckpointed `mb=4` Compile OOM vs. Checkpointed Steady Run**: Uncheckpointed `8L × d_c=1024, mb=4, T=1024` hit `18.08 GiB > 15.75 GiB` XLA compile-time HBM OOM (`CompileTimeHbmOom`). With `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256` (`+25.4%` net recompute FLOPs: `3.4605 -> 4.3382 GFLOPs/tok` after PyTorch `use_reentrant=False` `EarlyStop` skips terminal `mlp.w_down` `0.2684 GFLOPs/tok`):
     - `V_pad=50,304` (`sync=10`, `120.90s`, `360` steps, `.cache/w101_torchtpu_v5e1_bench.json`): **`12,197.0 tok/s`** (`+30.5%` vs `RTX 5060 Ti`'s `9,349.3 tok/s`), **`42.208 TFLOP/s` (`21.425%` model MFU)** / **`52.913 TFLOP/s` (`26.860%` executed MFU)** *(raw `.cache` recorded uncalibrated `56.187`/`28.522%`)*, `compile_wall_s = 141.36s`, `CV = 0.168%`, `peak_hbm_gb = 16.8965` (`sync=2` `5s` smoke `.cache/w101_torchtpu_v5e1_smoke_sync2.json`: `13,236.88 tok/s`, `57.424 TFLOP/s` / `29.149%` executed MFU, `13.5483 GB`; Challenger `15s` repro: `13,229.26 tok/s`, `23.238%` model / `29.133%` executed MFU, `13.5483 GB`), `0` NaNs.
     - `V_pad=65,536` (`sync=4`, `30.72s`, `96` steps, `.cache/w101_torchtpu_v5e1_v65536.json`): **`12,801.16 tok/s`**, **`46.694 TFLOP/s` (`23.703%` model MFU)** / **`58.729 TFLOP/s` (`29.812%` executed MFU at `4.5878` GFLOPs/tok)** *(raw `.cache` recorded uncalibrated `4.8562`/`62.165`/`31.556%`)*, `compile_wall_s = 142.53s`, `CV = 0.051%`, `peak_hbm_gb = 16.6663`, `0` NaNs.
     - `--include-opt` (`StiefelMuon+AdamW`, `sync=2`, `20.19s`, `46` steps, `.cache/w101_torchtpu_v5e1_opt.json`): **`9,333.56 tok/s`**, **`32.299` model (`16.395%`) / `40.491` executed (`20.554%`) TFLOP/s** *(raw `.cache` recorded `42.996`/`21.826%`)*, `loss 13.95 -> 0.1623`, `peak_hbm_gb = 12.8130`, `0` NaNs (`129.3 ms/step` opt overhead at `mb=4`, amortizing to `~2.6%` at `grad_accum=16`).
  2. **Sync & Allocator API Trap (`sync_interval=2..4`)**: `torch.tpu.synchronize()` raises `RuntimeError` on TorchTPU `2.14.1+cpu`; runners MUST use `torch.accelerator.synchronize()` / `torch.accelerator.max_memory_allocated()`. Increasing `--sync-interval` from `2` to `10` queued multiple async steps in HBM (`13.55 GB -> 16.90 GB`) and slowed throughput (`13,237 -> 12,197 tok/s`), so `sync_interval=2..4` (`DEFAULT_SYNC_INTERVAL = 4`) is mandatory (plus `colab restart-kernel` before runs to clear `~10 GB` persistent Jupyter HBM retention; candidate tooling script: `scripts/colab_push_and_exec.py`).
  3. **Crisp `P0b` Gate Before Triggering `JAX/Pallas`**: Because checkpointed `TorchTPU` `model_mfu` landed at **`21.43%–23.70%`** (`< 35%` trigger threshold; calibrated `executed_mfu = 26.86%–29.81%`, `compile = 141.4s`), do **not** immediately spend `4.0–6.0` eng-weeks on `qdlblocks_jax`. First execute **`P0b`**: benchmark **selective/no block checkpointing at `mb=2` (and attention-only checkpointing at `mb=4`), `sync_interval=2..4`, and `V_pad=65,536` padding** on `tpu_probe_v5e1` (`target: model_mfu >= 35% / >= 69 TFLOP/s, peak_hbm_gb <= 14.5, compile < 150s`). Trigger Path B (`JAX/Pallas`, `P10`) **only if** `P0b` selective/uncheckpointed `TorchTPU` also fails `>= 35%` model MFU (or `compile > 300s`), or when scaling to multi-chip pods (`v5e-8`/`v6e-8`).

---

### T5. CPU-Offloaded Fast/Slow EMA vs. Checkpoint Soup

#### Exact HBM & Host Bandwidth Arithmetic (`Wave101` `355.69M` Params)
- **Memory Footprint**:
  - `1 × FP32 EMA shadow`: `355.69M × 4 B` = **`1.423 GB`**.
  - `2 × FP32 EMA shadows (Fast + Slow)`: **`2.846 GB`** (plus `1.423 GB` flat staging tensor if copied in one shot = **`4.27 GB`**).
  - On TPU `v5e-1` (`16.91 GB` HBM, where `Wave101` `mb=4..8` + optimizer states take `~11.4–14.0 GB`) and `RTX 5060 Ti` (`16 GB`, already at `11.02 GiB` peak VRAM), holding `2.85 GB` of FP32 EMA shadows on-device leaves **zero headroom** for `mb=8`, `T=2048`, or `12L`. Conversely, host RAM is abundant (`47.0 GB` on `v5e-1`!).
- **Existing Repository Primitives**:
  - `_NonPhaseTailWeightAverager` (`src/qdlblocks/benchmarks/qubit_v8_opt_helpers.py:255-282`): already supports `shadow_device="cpu"`, pinned flat host buffers (`_cpu_shadow_flat`, `_cpu_stage_flat`), and `update_every`.
  - `QubitEnsembleTailEMA` (`lines 285-360`): maintains **$S^1$ circular `(cos, sin) -> atan2` EMA** on `Int8EquatorialPhaseTable.phase_fp32` (essential because linear averaging across the $\pm\pi$ wrap boundary corrupts phases!) plus `U(1)` ray alignment.
  - `TokenInvariantForeachEMATracker`: Fast/Slow token-horizon rates `(819.2K, 3.28M)`.
  - `wave83` `interpolate_state_dicts_riemannian_or_linear(..., mode="riemannian_spectral")` (`src/qdlblocks/benchmarks/wave83_checkpoint_soup_and_quench_diagnostics.py:284-418`): preserves exact interpolated SVD singular-value envelopes (`_svd_spectral_envelope_blend_2d`) and per-row L2 norms (`_rowwise_norm_matched_transport`), rescuing chord norm shrinkage on Stiefel/unit-norm weights.
- **Amortized CPU-Offload Protocol (Avoiding XLA Sync Stalls)**:
  - Calling `.to("cpu")` on device tensors forces an XLA graph synchronization/device-to-host DMA (`~10–15 GB/s`, so `1.42 GB` FP32 = `95–140 ms`/update; staging in `bfloat16` `0.71 GB` before upcasting to FP32 on CPU cuts transfer to **`47–70 ms`**!).
  - **Cadence Rule**: Run CPU Fast+Slow EMA strictly outside the compiled `TorchTPU` step at **`update_every = 16` or `32`** (e.g., every `2M–4M` tokens at `128K–256K` batch, updating Fast `tau_fast ≈ 8M` tokens and Slow `tau_slow ≈ 32M` tokens with appropriately scaled $\alpha_{\text{eff}} = 1 - \exp(-\Delta N_{\text{tok}} / \tau)$). Overhead drops to `50 ms / (16 × 1000 ms)` $\approx$ **`0.3%–1.5%` wall-clock** with **`0` extra accelerator HBM**!
  - *(Note: `Wave101` `phase_fp32` tables (`45.9M` params) MUST use `QubitEnsembleTailEMA`'s `(cos, sin) -> atan2` circular EMA on CPU, never naive Euclidean `lerp_`.)*

#### Why Fast/Slow CPU EMA + End-of-Run Checkpoint Soup Are Complementary
- **CPU Fast/Slow EMA** provides high-frequency trajectory denoising across the plateau and cooldown (`update_every = 16`), giving instant `Fast` (responsive during WSD cooldown) and `Slow` (variance-reduced) weights with zero HBM cost.
- **End-of-Run `wave83` Riemannian Spectral Soup** blends `3–5` saved late-cooldown checkpoints (or blends `Fast EMA` with `Slow EMA` / final checkpoint) via `_svd_spectral_envelope_blend_2d` + `_rowwise_norm_matched_transport` **offline at eval time (`0` training HBM, `0` step overhead)**. Because Stiefel matrices live on a curved manifold, Euclidean EMA/soup slightly shrinks singular values below `1.0`, which `riemannian_spectral` soup restores exactly (`shrink_ratio -> 0.0`).
- **Priority & Gate**: **Test Now on TPU & GPU (Wave 102)**. **Pass Gate**: `<= 2.0%` throughput overhead, `0` extra HBM, and `>= 0.025` nats gain on Official `10.49M` Shard-0 Val CE (evaluating both CPU Fast/Slow EMA and post-run `riemannian_spectral` soup).

---

### T6. Progressive Context Length Scaling to `2048`

#### Verified Codebase Mechanics & FLOP Profile
- `Wave101ColabQuantumConfig` already initializes `max_seq_len = 2048` (`Wave96ComplexRoPE`) and `hybrid_3_1` attention (`window_schedule = (256, 256, 256, 0, 256, 256, 256, 0)` across `8L`, i.e., `6` local `W=256` layers and `2` global `W=0` layers).
- `Wave96ProgressiveSequenceCurriculum` (`src/qdlblocks/benchmarks/wave96_speedrun_adapter.py:51-53, 76-126`) implements discrete stages `T = 512 -> 1024 -> 2048` at constant `65,536` tokens/step (`token_fracs = (0.20, 0.65, 1.00)`, `mb = 16 -> 8 -> 2`).
- **Critical Compute Trap in Eager/XLA Born Attention**:
  - In `fat_born_attn_custom_op.py`, the CUDA Triton kernel skips masked tiles (`O(T · W)`), whereas `_eager_fat_born_attn` materializes the full `(B, H, T, T)` score & value matmuls *before* masking!
  - At `T = 1024`, `_eager_fat_born_attn` costs `36 * d_c * T = 37.75M` FLOPs/tok/layer (`302M` across `8L` = `8.7%` of model FLOPs).
  - At **`T = 2048`**, dense `_eager_fat_born_attn` quadruples per-layer attention FLOPs/seq (`2×` per token) to **`75.50M` FLOPs/tok/layer** (`604M` across `8L`, **`+17.5%` total step FLOPs**, AND `(mb, 16, 2048, 2048)` BF16 intermediate tensors take `1.07 GB` per layer at `mb=4`!).
  - **Fix for TorchTPU**: For the `6` `W=256` layers, split `Q` into `T/256` blocks attending only to current + previous `256`-token block (`256 × 512` tiles!). That keeps `6/8` of attention strictly **$O(T \cdot W)$** (`~18.9M` FLOPs/tok/layer independent of `T=512..2048`) and shrinks `(B, H, T, T)` HBM peaks by `4×–8×`!

#### XLA Static-Bucket Curriculum Design
- On `TorchTPU`/XLA, every distinct `(mb, T)` shape triggers a full XLA HLO recompilation (`Wave96StableCompactWYHouseholder` `chunk_size=32` padding and `Wave96ComplexRoPE` slices depend statically on `T`).
- **Live `v5e-1` HBM Constraint & Bucket Design**:
  - Because uncheckpointed `8L × d_c=1024, mb=4, T=1024` already hit `18.08 GiB > 15.75 GiB` XLA compile-time HBM OOM (while `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256 --sync-interval 2` ran cleanly at `12.81–13.55 GB`, vs `16.90 GB` allocator queuing at `sync=10`), scaling to `T=2048` on `v5e-1` (`16.91 GB`) **strictly requires** `mb=2` (or `1`), block-windowed `O(T · W)` Born attention on `6/8` layers, block/selective activation checkpointing, and `sync_interval=2..4` via `torch.accelerator.synchronize()`.
- **Concrete Curriculum (`<= 3` static `(mb, T)` buckets)**:
  1. **Bucket 1 (`0% -> 25%` tokens)**: `T = 512`, `mb = 8` (checkpointed if needed), `4,096` tok/fwd (`1` compile, fast early trunk alignment);
  2. **Bucket 2 (`25% -> 75%` tokens)**: `T = 1024`, `mb = 4` (verified `12.81–13.55 GB` at `sync=2` with checkpointed blocks+readout), `4,096` tok/fwd (`1` compile, bulk feature learning);
  3. **Bucket 3 (`75% -> 100%` tokens, WSD cooldown)**: `T = 2048`, `mb = 2` (with block-windowed Born attn + checkpointing + `sync=2..4`), `4,096` tok/fwd (`1` compile, long-context adaptation + global attention alignment).
  - Note: Keep `Compact-WY` on layers `(3, 7)` aligned with `global W=0` layers (`c_sz = 32` divides `512, 1024, 2048` cleanly with zero remainder padding!).
- **Priority & Gate**: **Test Now on TPU with `<= 3` static `(mb, T)` buckets** (after `P0b` settles selective checkpointing & `TorchTPU` MFU). **Pass Gate**: `<= 3` total XLA recompiles, block-windowed `T=2048` step throughput `>= 0.85×` `T=1024` `tok/s`, `peak_hbm_gb <= 14.5`, and `2048`-context eval improves long-range token NLL (`pos >= 1024`) vs `1024`-windowed eval by **`>= 0.05` nats** while matching or beating `T=1024` Official `10.49M` Val CE.

---

### T7. FP8 Readout & Cross-Hardware QAT Resilience

#### Verified Hardware Asymmetry (`RTX 5060 Ti` Blackwell vs. TPU `v5e-1`)
| Hardware | Native `BF16` Peak | Native `INT8` Peak | Native `FP8` (`e4m3fn`) | Implication for `Wave98MultiFockReadout` (`50,304 × 2048`) |
| :--- | :---: | :---: | :---: | :--- |
| **`RTX 5060 Ti` / `G4` (Blackwell)** | `58.0` / `503.8 TF` | Native | **Native FP8/FP4 Tensor Cores** (`torch._scaled_mm`, `~2×` BF16) | `FusedAlignedVocabReadout(..., use_fp8=True)` (`fat_quantum_blocks.py:667-755`) speeds up the `618.14M` FLOPs/tok (`17.9%`) readout GEMM. |
| **Google TPU `v5e-1`** | `197.0 TF` | **`394 TOPS` (Native INT8 MXU)** | **NO native FP8 MXU** | `float8_e4m3fn` casts back to `BF16` or fails `_scaled_mm` lowering; FP8 gives **zero speedup** on `v5e-1`! |

- **Current Repo Gap**: `Wave98MultiFockReadout` (`wave98_multi_fock_readout.py`) runs `torch.mm` strictly in `bfloat16` (zero FP8 support), whereas `FusedAlignedVocabReadout` supports `float8_e4m3fn` (`448.0`, requiring `c_len % 16 == 0`, `v_pad = 50,304 % 128 == 0`, `2*d_c = 2048 % 16 == 0`). Meanwhile, `Int8EquatorialPhaseTable` already enforces `INT8_DELTA == 0.0` across Read-In (`512`) and `3×` VE (`128`).
- **Why `Wave98` Readout Is Naturally FP8/INT8-Friendly**: Because `w_eff = w_vocab * rsqrt(||w_vocab||^2 + eps)` normalizes every row to exact unit $L_2$ norm (`||w_eff[v]||_2 = 1.0`, typical coordinate `~0.022`, max `<< 0.3`), there are **zero outlier channels** in `w_eff` or `xc_norm` (`||xc_norm||_2 = 1.0`)!
- **Cross-Hardware QAT Design**:
  1. **Universal `INT8` QAT Layer (`TPU v5e-1` + `RTX 5060 Ti`)**: Keep `Int8EquatorialPhaseTable` (`INT8_DELTA == 0.0`) on embeddings/VE, and optionally add symmetric per-row `INT8` STE quantization on `w_vocab` (`q = round(clamp(w_eff / s_row, -127, 127)) * s_row`) during the final `20%` cooldown—hardware-compatible with TPU `v5e-1` `INT8` MXUs and GPU Tensor Cores alike.
  2. **Device-Conditioned FP8 Readout (`GPU Only`)**: Port `float8_e4m3fn` `torch._scaled_mm` chunked GEMM (with `max_abs / 448.0` scaling on `xc_norm` and `w_eff`, keeping `u_+^4` and `log(z_t) - log(i_y)` in `float32`) into a clean Rule-6 Wave 102 readout, gated strictly on SM89/SM90/SM120 CUDA devices (`RTX 5060 Ti`, `G4`, `H100`), while executing `BF16` GEMM on `TorchTPU`.
- **Priority & Gate**: **Wait for GPU (`RTX 5060 Ti` / `G4`)** for FP8 readout benchmarking (`INT8` QAT can be sanity-checked on TPU `v5e-1`). **Pass Gate**: `<= 0.005` nats FP8 vs BF16 Val CE drift at `65.5M`, `INT8_DELTA == 0.0`, and `>= 1.30×` readout chunk throughput on `RTX 5060 Ti`.

---

### T8. Short-Window MTP (`K=4`) + `32`-Token Superposition

#### Verified Codebase Primitives & Strict Op-Purity / Legality Audit
- **Existing Primitives**: `CausalVirtualMTPBackwardForwardMPSSweep` (`src/qdlblocks/benchmarks/wave77_quantum_routing_primitives.py:424-557`) performs a `K=4` causal virtual rollout smoothed by a $\chi=8$ backward-forward 1D MPS Schur sweep with stop-grad future-embedding cosine alignment (`1 - cos(...)`, `0` future leakage at eval). `HorizonPooledCausalMTPMPSSweep` (`wave78`) adds learned horizon pooling weights.
- **AR-Only Legality**: Auxiliary training losses over $t+1 \dots t+K$ (`K=4` or `32`-token bag-of-words) are AR-legal **only if** the MTP/superposition heads are strictly discarded at inference/Official Shard-0 eval and receive **zero** future-token inputs (`x_{>t}`) during forward pass.
- **EXPLICIT OP-PURITY VIOLATION IN `32`-TOKEN SUPERPOSITION**:
  - A standard multi-label `32`-token vocabulary presence target ($y_{\text{multi}} \in \{0, 1\}^{50257}$ predicting which tokens appear in $x_{t+1:t+33}$) uses `sigmoid(z)` + Binary Cross-Entropy (`BCEWithLogitsLoss`).
  - Under `QuantumDLBlocks` pure-quantum rules (`StrictQuantumDispatchMode`: `0` `exp`/`softmax`/`sigmoid`/`tanh`/`softplus`), **`sigmoid` and `BCEWithLogitsLoss` are FORBIDDEN OPS**.
  - **Algebraic Pure-Quantum Alternative (if ever tested)**: Parameterize multi-label presence probability per token via a rational Born detector $q_v(h_t) = \frac{\alpha_s u_v^2}{1 + \alpha_s u_v^2} \in [0, 1)$ (where $u_v = \langle w_v | h_t \rangle$ shares the main readout projection or a lightweight rank-$256$ probe!) and evaluate algebraic binary log-loss $-y_v \log(q_v + \epsilon) - (1 - y_v) \log(1 - q_v + \epsilon)$ (`log` at loss boundary only, `0` `exp`/`sigmoid`).
- **Compute & Gradient Competition Trade-Off**:
  - Computing a separate `(N_tok, 50304)` GEMM for `32`-token multi-label loss adds `+618M` FLOPs/tok (`+18%` step cost) and pulls `w_vocab` toward diffuse bag-of-words co-occurrence rather than sharp next-token discrimination—directly fighting `beta_eff` sharpening!
  - By contrast, `CausalVirtualMTPBackwardForwardMPSSweep` (`K=4` cosine embedding alignment) requires **zero extra `50,304`-vocab GEMM** (`< 3%` FLOP overhead).
- **Priority & Gate**: **Defer `32`-token superposition until post-`3.50` AR Val CE** (flagged as requiring algebraic $u^2/(1+u^2)$ Born formulation to preserve op-purity). Only screen `K=4` `CausalVirtualMTPBackwardForwardMPSSweep` after T1/T3/T5/T9 establish the `350M–900M` trajectory. **Pass Gate**: `<= 5%` throughput cost, `0` forbidden ops under `StrictQuantumDispatchMode`, and `>= 0.02` nats Official `10.49M` improvement over AR-only baseline.

---

### T9. Depth/Width (`12L × d_c=1024`, TEBD `8.0×`) & Looped Architectures

#### Verified Empirical Anchors
1. **`12L × d_c=1024` (`w100_arm4_12l_d1024`, `EXPERIMENT_PLAN_120.md:136`)**: `478.6M` (`VE-256`) / `458.5M` (`VE-128`, `308.5M` trunk). Ran at `mb=2` on `RTX 5060 Ti` (`10.88 GiB` VRAM, `50.15%` MFU = `29.09 TFLOP/s`, `6,182 tok/s`, `4.8978` Official `10.49M` @ `16.38M`, `4.8805` true GFLOPs/tok).
2. **`Wave99BlockTridiagTEBDKerrMLP` (`8.0×`, `EXPERIMENT_PLAN_119.md:137`)**: At `12L × d_c=512` (`161.1M` params, `2` batched `bmm` calls), beat `+25M`-larger `Dense 6.0×` (`4.9195` vs `4.9207` @ `16.38M`) at higher speed (`17,159` vs `16,946 tok/s`, `41.12%` MFU on `RTX 5060 Ti`). Untested at `d_c=1024`, where `4` local registers of `d_reg = 256` (`512` real) expand `2×` into `8.0×` block-tridiagonal `bmm` (`4 × 512 -> 4 × 2048` real), giving Tensor Cores / TPU `128×128` MXUs full `512`-wide tiles instead of `256`-wide tiles!
3. **`Wave88` Geodesic Depth Stability (`EXPERIMENT_PLAN_109.md`)**: Unconstrained residual skips across `16L–24L` caused `bfloat16` mantissa swamping (`out_rms = 1.31e15`), resolved by norm-preserving spherical/geodesic skips and $N^{-1/2}$ depth scaling.
4. **Looped Architecture Precedent (`FatQuantumSpeedrunGPT(topology_mode="looped")`, `Wave 95`, `EXPERIMENT_PLAN_115.md:108, 117`)**:
   - `Prelude(1) + Core(3)^K + Coda(1)` (`K=3` = `11` effective layers, `125.5M` total / `119.0M` active params) achieved **`59.54%` BF16 MFU (`34.53 TFLOP/s`, `26,644 tok/s`, `2.03%` opt overhead, `6,821 MiB` VRAM)** and reached **`4.4445` Official `10.49M` Val CE at `32.77M` tokens**—**beating unlooped `12L` (`4.4640` at `32.77M`, `200.3M` params)** with `37%` fewer total parameters!
   - **Zero Wave 96–101 primitives** (`1×(32×32)` bipartite, `Compact-WY`, `STIEFEL_QUAD_KERR`, `512`-phase Read-In, `VE-128`, unbounded `Wave98MultiFockReadout`) have been combined into a looped `d_c = 1024` trunk yet!

#### Concrete Wave 102+ Looped & TEBD `8.0×` Proposals Fitting `16.91 GB` TPU HBM
1. **Proposed `Wave102LoopedQuantumGPT` (`Prelude(1) + Core(2)^K + Coda(1)` at `d_c = 1024`, `K = 3` or `4`, OR `Core(4)^3` = `14` eff. layers)**:
   - **`8L`-Equivalent Looped (`Prelude(1) + Core(2)^3 + Coda(1)`, `K=3` $\implies$ `8` effective layers, `4` unique physical blocks)**:
     - Trunk params drop from `205.7M -> ~102.8M` (`~252.8M` total with `VE-128` + full readout, or **`~177.6M` total** with T3 factored `512D` readout!).
     - Static TPU HBM (weights + grads + Muon + AdamW) drops from `~2.8 GB -> ~1.5 GB`, freeing HBM for `mb = 8` on TPU `v5e-1` (`<= 12 GB / 16.91 GB`) and cutting `PolarExpress` time in half!
   - **`12L`-Equivalent / Deep Looped (`Prelude(1) + Core(2)^5 + Coda(1)`, `K=5` $\implies$ `12` effective layers, or `Core(3)^3 + Prelude(1) + Coda(1)` $\implies$ `11` eff. layers)**:
     - Gives full `11L–12L` effective reasoning depth (`308M`-equivalent compute per token) with only **`103M–129M` trunk weights**, bypassing `12L × 1024` (`458.5M` params) HBM limits and `PolarExpress` variance!
   - **Required Stability Primitives**: Reuse `FatSU2GeodesicInjector` (`fat_quantum_blocks.py`), `FatLoopStepPhaseConditioner` (per-loop step phase tag so loop iterations $k=0 \dots K-1$ are distinguishable), and DeepLoop $N^{-1/2}$ residual scaling (`(2 * L_eff)^(-1/2)`) to prevent `Wave88` mantissa drift, placing `Compact-WY` on `Coda` (or the second layer of `Core` to match `hybrid_3_1`).
2. **Wide `8L × d_c=1024` `Wave99BlockTridiagTEBDKerrMLP` (`8.0×`)**:
   - At `d_c=1024`, `8.0×` block-tridiagonal splits into `4` registers of `d_reg = 256` (`512` real) with `2048`-wide intermediate Kerr activations (`8,192` total hidden width, iso-param `4.0 * d_c^2`!)—giving `2×` wider Kerr feature capacity than `Dense 4.0×` (`4,096` hidden) at equal parameter count (`~205.7M` trunk) and better TPU `128×128` MXU block size (`512 × 2048` vs `256 × 1024` at `d_c=512`).
- **Priority & Gates** *(incorporating live `v5e-1` HBM constraint: uncheckpointed `8L × 1024, mb=4` hit `18.08 GiB > 15.75 GiB` XLA compile OOM, while checkpointed `8L` + `StiefelMuon+AdamW` @ `sync=2` used `12.81 GB` with `129.3 ms/step` opt overhead)*:
  - **Looped `d_c = 1024` (`Prelude(1)+Core(2)^3+Coda(1)` `K=3` and `K=4..5`)**: **Test Now on TPU** (Wave 102/103, after `P0b` settles checkpointing). Halving unique trunk weights (`205.7M -> 102.8M`) cuts static HBM + optimizer state (`~2.8 GB -> ~1.5 GB`) and `PolarExpress` time in half (`~65 ms/step`), relieving `v5e-1` HBM pressure. **Pass Gate**: `K=3` (`8` eff. layers) matches or beats unlooped `8L` at `<= 0.72×` total params (`~178M–253M` vs `355.7M`), and `K=5` (`12` eff. layers) beats unlooped `8L` (`3.9592` @ `200M`) by **`<= -0.06` nats** within `16.91 GB` TPU HBM (`peak_hbm_gb <= 14.5` @ `sync=2..4`).
  - **`8L × d_c=1024` TEBD `8.0×`**: **Test on TPU (or `G4`/`RTX 5060 Ti`)** once T1+T3+T4 settle. **Pass Gate**: beats `Dense 4.0×` by `<= -0.025` nats at `>= 100M` tokens (`>= 35%–45%` TPU MFU).
  - **Unlooped `12L × d_c=1024` (`458.5M`)**: **Defer until `G4 96 GB` / `A100 80 GB` (or post-P2 `mb=2` + checkpointing fit check on `v5e-1`)**: since uncheckpointed `8L` at `mb=4` already hit `18.08 GiB` XLA compile OOM on `v5e-1`, `12L` (`458.5M` -> `~383M` w/ P2 factored head) strictly requires `--checkpoint-blocks`, `mb=2`, `sync=2..4`, and T3 factored readout (`-0.60 GB` HBM) to fit under `15.75 GiB` XLA compile HBM.

---

### T10. Strict Iso-FLOP Classical Anchor & Downstream Behavior Plan

#### Verified Classical Anchor Status & Op-Purity Exemption
- **Repository Classical Anchor**: `CompiledLeaderboardClassicalGPT` (`src/qdlblocks/models/compiled_leaderboard_classical_gpt.py`, `Wave 45`): `12L d=768` (`162.21M` params, `59.4%` MFU, `45,273 tok/s` on `RTX 5060 Ti`; `w12` hit **`3.3095` Official `10.49M` Val CE at `900M` tokens**). External records in `src/qdlblocks/benchmarks/fleet_specs.py:22-26`: `SLOWRUN_RECORD_VAL_CE = 3.183`, `NANOGPT_SPEEDRUN_VAL_CE = 3.280` (`0.665` min on `8×H100`).
- **Explicit Op-Purity Exemption**: `CompiledLeaderboardClassicalGPT` intentionally uses `softmax` (`flex_attention`), `15 * tanh(z/15)` softcap, `ReLU^2`, and `sigmoid` gates (`smear_gate`, `attn_gate`, `ve_gate`). It is **exempt from the pure-quantum op-purity gate strictly as the classical control anchor**.
- **Iso-FLOP Calibration Gap**: Wave 101 `8L × d_c=1024` executes **`3.461 GFLOPs/tok`** (true dense fwd+bwd GEMM), roughly **`4×–5×` more FLOPs/tok** than `12L d=768` (`~0.72 GFLOPs/tok`). A strict Iso-FLOP classical anchor at `200M–350M` tokens (or Iso-Wallclock on TPU `v5e-1`) requires sizing `CompiledLeaderboardClassicalGPT` to **`20L × d=1408` or `24L × d=1280` (`~3.3–3.5 GFLOPs/tok`, `~450M–500M` params)** and training both models with identical `BOSAlignedMultiShardStreamer`, `FineWeb` shards (`0` Step-0 peek), `64K->128K->256K` batch schedule, and `evaluate_compiled_leaderboard_validation` vs `evaluate_qubit_ensemble_shard0_validation`.

#### Confirmed Downstream Evaluation Gap & Concrete Harness Plan
- **Verified Gap**: Searches across `src/` and `scripts/` confirm **`0` downstream NLP evaluation harnesses** (`LAMBADA`, `HellaSwag`, `PIQA`, `ARC-Easy`, `WinoGrande`) currently exist in `QuantumDLBlocks`—only `FineWeb` `val_ce`/`top1`/`top5`, synthetic `Induction`/`MQAR`, and `evaluate_shard0_rare_repetition` (`Wave 96`).
- **Concrete Script Plan (`scripts/eval_downstream_ar.py`, Rule 6 / `TOOLING_BACKLOG.md`)**:
  - Implement a zero-backward, checkpoint-agnostic evaluator taking any model implementing `(extract_readout_features, eval_chunked_logits_loss_top1)` or `evaluate_chunked_nll_and_top1` (`Wave101ColabQuantumGPT`, `Wave102`, `CompiledLeaderboardClassicalGPT`):
  - **6-Metric Diagnostic Suite**:
    1. **`LAMBADA` (OpenAI split)**: last-word exact-match Top-1 accuracy & target NLL (tests long-range discourse completion);
    2. **`HellaSwag` (validation subset)**: length-normalized continuation log-likelihood accuracy (`4`-way);
    3. **`PIQA` & `ARC-Easy`**: physical/science zero-shot multiple-choice log-likelihood accuracy;
    4. **Query-Masked `50,257`-Vocab `Induction` & `MQAR`** (`Wave 80` protocol): exact associative retrieval;
    5. **`FineWeb` Rare-Repetition Breakdown** (`evaluate_shard0_rare_repetition` + Zipf decile NLL via `scripts/modded_nanogpt_10m_per_decile_ce_breakdown.py`): verifies whether quantum vs classical gains come from common syntax (`D0–D2`) vs rare entities (`D6–D9`).
- **Priority & Gate**: **Build `scripts/eval_downstream_ar.py` now** (CPU/GPU compatible, `< 5 min` per checkpoint) and **run Iso-FLOP Classical Anchor on TPU/GPU** once `Wave 102` `TorchTPU` MFU is measured. **Pass Gate**: FLOPs/tok within `<= 3%` between classical anchor and quantum model, and full downstream table reported alongside Official `10.49M` Val CE.

---

### T11. Quantum-Native Test-Time Speedrun Improvements (Strictly Zero Backward Passes)

#### SpeedrunHarness Legality Constraints
- Under `evaluate_qubit_ensemble_shard0_validation` (`src/qdlblocks/benchmarks/qubit_ensemble_eval.py:130-180`) and `SpeedrunHarness` (`src/qdlblocks/benchmarks/speedrun_harness.py:1-120`), Official `10.49M` validation enforces:
  1. **`0` backward passes** (`@torch.no_grad()`, `model.eval()`);
  2. **Strict AR causality** (`y_t` depends only on `x_{<=t}`);
  3. **Zero test-set peeking** (no fitting scalars on the `[0 : 10,485,760]` target tokens of `fineweb_val_000000.bin`).
- Precedent: `Wave83A` `sweep_posthoc_softcap_and_temperature` (`wave83_checkpoint_soup_and_quench_diagnostics.py:493-564`).

#### Legal Quantum-Native Zero-Backward Techniques (Ranked by Expected Nats/$)
1. **Causal Cross-Window `Compact-WY` + `W=256` KV State Carry (Respecting `<BOS>`)**:
   - *Verified Bottleneck*: `evaluate_qubit_ensemble_shard0_validation` chunks `fineweb_val_000000.bin` into independent `1024`-token rows (`x_b = seq[:-1].view(b_cur, t_cur)`), resetting attention history and `Compact-WY` state at positions `0, 1024, 2048, ...` even mid-document!
   - *Zero-Backward Fix*: Maintain causal `W=256` rolling KV buffers and `Compact-WY` / global attention state across consecutive `1024`-token windows (masking strictly at `<BOS> = 50256` token boundaries). Eliminates the `pos < 128` context-cold-start penalty on ~`10%–12%` of Shard-0 tokens at **~`1.0×` eval FLOPs** (`<= +2%` wall-clock).
2. **Disjoint-Dev-Split Calibration of Readout Scalars (`beta_eff`, `lo_bias`, `vac_scale`)**:
   - On a **strictly disjoint** validation slice (e.g., `Rep64K` or `fineweb_val_000000.bin[10_485_760 : 11_000_000]`—never the Official `10.49M` prefix!), run a `10s` zero-grad 2D grid search over `(beta_mult in [0.95..1.20], lo_bias_delta in [-0.5..+0.5])` using cached `extract_readout_features` (`1` forward pass of trunk!), then apply the frozen scalar shift to Official `10.49M` eval. Especially valuable when `beta_eff` was ceiling-damped during training (`w101` `82.77/86.63`).
3. **Looped-$K$ Inference Depth Extrapolation (`K_train=3 -> K_eval=4..5`)**:
   - In `Wave102LoopedQuantumGPT`, running `1` extra recurrent `Core` iteration at eval (`@torch.no_grad()`, zero new weights) refines ambiguous tokens before readout, trading `+25%` eval wall time for free depth gain.
4. **CPU EMA + `wave83` Riemannian Spectral Checkpoint Soup Eval**:
   - Zero-cost at inference once blended weights are loaded (see T5).
5. *(Lower priority / throughput-traded)* **Multi-Branch Phase-Dithered Born Ensemble**:
   - Averaging Born probabilities $\bar{p}(y|x) = \frac{1}{M}\sum_{m=1}^M p(y | U_{\delta\theta_m}\psi_t)$ over $M=4$ tiny equatorial phase perturbations (`0` backward passes) acts as a quantum MC variance reducer, though at `M×` eval wall time (only worth testing for Slowrun quality records, not wall-clock Speedrun).

- **Priority & Gate**: **Test Now (eval-only on `w101_local_8l_d1024_beta64_200m_final.pt` and `w101_250m_wsd`)**. **Pass Gate**: `0` `SpeedrunHarness` spy/causality violations, `0` backward passes, and **`<= -0.020` nats** combined Official `10.49M` Val CE reduction from (1) + (2).

---

## 2. Prioritized Master R&D Experiment Roadmap Table

| Priority | Topic | Action Tier | Concrete Experiment / Deliverable | Dependencies | HBM / FLOP Impact | Quantitative Pass / Fail Gate |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | **T4 (`TorchTPU` Checkpointed Baseline)** | **COMPLETED** | Ran `scripts/bench_wave101_torchtpu_mfu.py` on `tpu_probe_v5e1` (`8L×1024`, `mb=4, T=1024`, `--checkpoint-blocks --checkpoint-readout --attn-q-chunk-size 256`). | Live `tpu_probe_v5e1` (`V5E1`) | Unckpt `mb=4` OOM (`18.08G > 15.75G`); ckpt @ `sync=2` `13.55 GB` (`12.81 GB` w/ opt); `3.461B` model / `4.338B` exec FLOPs/tok (`4.607B` raw pre-fix) | **`12,197.0 tok/s`** (`21.425%` model / `26.860%` exec MFU, `compile=141.36s`, `CV=0.168%`) @ `V=50304` (`13,236.88 tok/s` / `29.149%` exec @ `sync=2`); **`12,801.16 tok/s`** (`23.703%` / `29.812%` MFU) @ `V=65536`; **`9,333.56 tok/s`** (`16.395%`/`20.554%`) w/ opt (`loss 13.95->0.1623`, `0` NaN, `0` forbidden ops). |
| **P0b** | **T4 (`TorchTPU` Selective/No-Ckpt & `sync=2..4` Gate)** | **Test Next on TPU** *(Before `P10`)* | Sweep selective/no block checkpointing at `mb=2` (and attention-only checkpointing at `mb=4`), `sync_interval=2..4` (`torch.accelerator.synchronize()`), and `V_pad=65,536` (`colab restart-kernel`; tooling: `scripts/colab_push_and_exec.py`). | P0 artifacts | Eliminates `+25.4%` block+readout recompute FLOPs & `sync=10` HBM queuing (`16.90 -> <= 13.6 GB`) | **`model_mfu >= 35.0%`** (`>= 69.0 TFLOP/s`), `compile < 150s`, `peak_hbm_gb <= 14.5`, `0` NaN. *(Escalate to `P10` `JAX/Pallas` ONLY if `P0b` `< 35%` model MFU or compile `> 300s`.)* |
| **P1** | **T1 (Unbounded `beta`)** | **Test Now on TPU** *(and GPU)* | Replace bounded `b_pos` with Linear-Asymptote Algebraic Softplus $\mathcal{A}_+$ (`beta_floor=0.125*beta_0`, `s=0.50`) + `100`-step freeze / `400`-step ramp (`0` `exp`/`softplus`). | P0 (`P0b` preferred) | `0` extra HBM/FLOPs | `beta_eff > 115` @ `350M` without ceiling stall, `0` NaN, **`<= -0.03` nats** vs `beta_span=128` (`<= 3.69` @ `250M` WSD / `<= 3.93` @ `200M` plateau). |
| **P2** | **T3 (Factored Readout + Batch-Matched LR)** | **Test Now on TPU** *(and GPU)* | Wire Stiefel Subspace-Factored Vacuum Homodyne (`2048 -> 512 -> 50,304` or `65,536`, `St(2048,512)`) + batch-matched group LR multipliers (unified 1-graph XLA cadence). | P0 + P1 | **`-0.60 GB` HBM**, **`-13.4%` total FLOPs** (`3.46B -> 3.00B`/tok); cuts `V=65536` MXU pad cost `4×` | `readout_head` `B_simple >= 15K`, `>= 1.15×` tok/s, **`<= -0.04` nats** iso-wallclock @ `65M–200M`. |
| **P3** | **T5 (CPU Fast/Slow EMA + Spectral Soup)** | **Test Now on TPU** *(and GPU)* | Wire CPU-offloaded Fast/Slow EMA (`_NonPhaseTailWeightAverager` `bfloat16` D2H stage, `update_every=16`, + `QubitEnsembleTailEMA` $S^1$ circular phase EMA) + offline `wave83` `riemannian_spectral` cooldown soup. | P0 | **`0` extra HBM** (`2.85 GB` on `47 GB` host RAM); `< 1.5%` wall cost | `<= 2.0%` throughput overhead, **`<= -0.025` nats** combined EMA+soup gain on Official `10.49M` eval. |
| **P4** | **T11 (Zero-Backward Eval Gains)** | **Test Now on GPU / CPU** *(Eval-Only)* | Eval `w101` `200M`/`250M` checkpoints with: (a) Causal `<BOS>`-reset cross-window state carry, (b) disjoint-dev-split `(beta_eff, lo_bias)` scalar calibration. | Existing `.pt` ckpts | `0` train HBM, `<= +2%` eval wall | `0` `SpeedrunHarness` violations, `0` backward passes, **`<= -0.020` nats** Official `10.49M` gain. |
| **P5** | **T9 (Looped `d_c=1024` + TEBD `8.0×`)** | **Test Now on TPU** | Build `Wave102LoopedQuantumGPT` (`Prelude(1)+Core(2)^K+Coda(1)`, `K=3` & `K=5`, DeepLoop $N^{-1/2}$ + `FatSU2GeodesicInjector` + `FatLoopStepPhaseConditioner`) and ablate `8L` `Wave99BlockTridiagTEBDKerrMLP` (`8.0×`). | P0b + P1 + P2 | Looped `K=3`: **`-0.8 GB` HBM** (`~178M` w/ factored head); `K=5`: `12L` depth at `8L` HBM | Looped `K=3` matches unlooped `8L` at `<= 0.72×` params; `K=5` beats `8L` by **`<= -0.06` nats** @ `200M`; TEBD `8.0×` `>= 35%–45%` TPU MFU. |
| **P6** | **T6 (Progressive Context `512->1024->2048`)** | **Test Now on TPU** | Run `Wave96ProgressiveSequenceCurriculum` with `<= 3` static `(mb, T)` buckets (`mb=2` @ `T=2048`, `sync=2..4`) + block-banded `W=256` Born attention (`O(T·W)` on `6/8` layers). | P0b + P5 | Fits `16.91 GB` HBM (`mb=2` + ckpt @ `T=2048`, `sync=2..4`) | `<= 3` XLA recompiles, `T=2048` `>= 0.85×` `T=1024` tok/s, `peak_hbm_gb <= 14.5`, `pos >= 1024` improves by **`>= 0.05` nats**. |
| **P7** | **T10 (Iso-FLOP Classical Anchor + Downstream)** | **Test Now on GPU / TPU** | Build `scripts/eval_downstream_ar.py` (`LAMBADA`, `HellaSwag`, `PIQA`, `ARC-Easy`, `Induction/MQAR`, `Rare-Repetition`); run Iso-FLOP `CompiledLeaderboardClassicalGPT` (`~20L–24L d=1280..1408`, **op-purity exempt**). | P0 (for Iso-FLOP parity) | Matched `~3.0–3.5B` FLOPs/tok (`<= 3%` delta) | Complete downstream + `10.49M` CE Pareto table across `200M–350M` tokens. |
| **P8** | **T7 (FP8 Readout + Cross-HW QAT)** | **Wait for GPU** *(INT8 QAT on TPU)* | Port `float8_e4m3fn` `_scaled_mm` chunked readout into `Wave102` readout for `RTX 5060 Ti`/`G4`/`H100` only; test `INT8` `w_vocab` QAT (`INT8_DELTA == 0.0` phases) across TPU+GPU. | P2 + GPU access | `-50%` readout tensor memory on Blackwell; `0` TPU FP8 speedup | `<= 0.005` nats FP8 vs BF16 drift, `>= 1.30×` readout speed on `RTX 5060 Ti`. |
| **P9** | **T9 (`12L × d_c=1024` Unlooped `458.5M`)** | **Wait for GPU** *(or Post-P2 TPU Fit)* | Full `12L × d_c=1024` (`458.5M` -> `~383M` w/ P2 factored head) `350M–900M` scaling run. | P2 + `G4`/`A100` or TPU `mb=2`+ckpt check | `4.88B` true FLOPs/tok; requires `mb=2` + ckpt + P2 on `16.91 GB` `v5e-1` | Beats `8L` unlooped & `Looped K=5` past `350M` tokens (`<= -0.04` nats). |
| **P10** | **T4 (`JAX / Pallas / Levanter` Port)** | **Defer** *(Contingent on `P0b`)* | Full rewrite of Wave 96–102 complex primitives + Pallas `p=2`/`p=4` kernels in `src/qdlblocks_jax/` (`4–6` eng-weeks). | **ONLY if** `P0b` model MFU `< 35%` or compile `> 300s` | Native XLA/Pallas SPMD sharding | Triggered only on `P0b` `TorchTPU` gate failure or multi-chip `v5e-8`/`v6e-8` pod scaling. |
| **P11** | **T8 (`K=4` MTP + `32`-Tok Superposition)** | **Defer** | Defer `32`-token multi-label superposition (BCE/`sigmoid` **op-purity violation** unless rewritten to algebraic $u^2/(1+u^2)$ Born log-loss) until post-`3.50` AR Val CE; optionally screen `K=4` `CausalVirtualMTPBackwardForwardMPSSweep` later. | AR Val CE `<= 3.50` | `32`-tok: `+18%` FLOPs; `K=4` MPS: `< 3%` FLOPs | `0` forbidden ops, `0` future leakage, `>= 0.02` nats AR gain. |
| **P12** | **T2 (`64×64` / `128×128` Bipartite @ `d_c=1024`)** | **Drop** | Do NOT add `d_c=1024 -> 4096 -> 1024` (`+134.2M` params) or `16384` (`+536.9M` params) projections. | — | `+46.5%` to `+186%` FLOPs, OOM risk | Dropped via zero-projection invariant (`mat_dim^2 == d_c / H_mat`). Revisit only at `d_c >= 2048` (`2×32×32`). |
