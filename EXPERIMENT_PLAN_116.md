# Experiment Plan 116 (Wave 96): Tensor-Core-Native Quantum Fidelity Restoration (`>= 50%` BF16 MFU), `v75` Speedrun Push, Fair High-Token Smart Block-Diffusion Shootout, & In-Context Rare-Token Repetition Diagnostic

**Status**: **COMPLETE** (`M1`–`M4` + E2E verified on `RTX 5060 Ti`; see `docs/SESSION_WRAPUP_WAVE96_QUANTUM_RESTORATION_AND_SHOOTOUT.md`)  
**Benchmark Harness**: `src/qdlblocks/benchmarks/speedrun_harness.py` (`SpeedrunHarness`, Official `FineWeb` `kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`), evaluated on the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation(...)` and zero-bias stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k(...)`), with **strict zero-data-peek Step-0 legality** (`BOSAlignedMultiShardStreamer` instantiated strictly after Step-0 eval/audit; `OnlineCausalZipfTracker` + `build_zero_data_bpe_rank_zipf_prior`).  
**Hardware Target**: Local **`NVIDIA GeForce RTX 5060 Ti (16 GB)`** (`58.0 TFLOP/s` BF16 theoretical peak; `49.92 TFLOP/s` measured bare `cuBLAS` ceiling), using rolling checkpoint-resumable execution (`> 10h` overnight local budget). *(Environment Note: Inside this sandbox, `/home/festivity/.config` is mounted read-only, raising `OSError: [Errno 30] Read-only file system: '/home/festivity/.config/colab-cli'`, and no `~/.colab*` OAuth/session files exist, so remote `colab` / `scripts/colab_fleet.py` execution is unavailable from the sandbox; all Wave 96 manifests and scripts remain Colab `G4`/`A100` compatible if launched from a host environment.)*  
**Baseline Anchors (`Wave 95` — `EXPERIMENT_PLAN_115.md`, `FatQuantumSpeedrunGPT`)**:
- **Phase 0 MFU Gate** (`RTX 5060 Ti`, `seq_len = 1024`, `batch_tokens = 65,536`, `mb = 8`):
  - `classical_modded_anchor` (`12L d=768`): `56.59%` BF16 MFU (`42,568.1 tok/s`, `32.82 TFLOP/s`, `opt = 4.46%`, `0` graph breaks).
  - `fat_quantum_12l_unlooped_bf16` (`12L d_c=512`, `200.25M` tot / `193.68M` act): **`58.63%` BF16 MFU** (`24,622.8 tok/s`, `34.00 TFLOP/s`, `opt = 4.28%`, `7,556.1 MiB` VRAM, `0` graph breaks).
  - `fat_quantum_k3_looped_bf16` (`K=3 d_c=512`, `125.54M` tot / `118.97M` act): **`59.54%` BF16 MFU** (`26,644.3 tok/s`, `34.53 TFLOP/s`, `opt = 2.03%`, `6,820.6 MiB` VRAM, `0` graph breaks).
- **Phase 1 AR Speedrun** (`RTX 5060 Ti`, `B = 65,536`, `zero_data_peek_verified = True`):
  - `w95_unlooped_12l_d512`: `4.4640` Official `10.49M` Val CE at `32.77M` tokens (`22.61m`) and **`3.9949` Official `10.49M` Val CE** (`Top-1 32.12%`, `Rep64K 4.0030`) at `65.54M` tokens (`45.11m`, `57.80%` sustained MFU).
  - `w95_looped_k3_d512`: **`4.4445` Official `10.49M` Val CE** at `32.77M` tokens (`20.92m`, `58.67%` sustained MFU).
- **Phase 2 Stage-2 DiffusionGemma Transfer** (`8.39M` Stage-2 tokens from `3.9949` AR ckpt, `block_size = 16`, uniform `t ~ U(0.05, 0.95)`, full `2L` canvas):
  - `w95_stage2_bd_absorbing`: **`4.1116` Official `10.49M` AR Val CE** (`+0.1167` retention penalty), `6.4808` `t = 0.90` denoising NLL, `43.47 vs 18.86 tok/s` (`2.306x` `s = 8` decode speedup).
  - `w95_stage2_bd_uniform`: **`4.0896` Official `10.49M` AR Val CE** (`+0.0947` retention penalty), `6.9560` `t = 0.90` denoising NLL, `43.72 vs 26.00 tok/s` (`1.682x` `s = 8` decode speedup).

---

## 1. Hypotheses & Quantitative Success Gates

### Motivation & Problem Statement
Wave 95 (`FatQuantumSpeedrunGPT`) broke the `50%` BF16 MFU wall (`58.63%–59.54%`, `0` Dynamo graph breaks) by replacing Wave 91's sequential `24 × (16×2)` TEBD/Axis-2 loops (`1.72%` MFU) with fat `2*d_c = 1024` BF16 Tensor-Core GEMMs and `qdlblocks::fat_born_attn_fwd`, **but introduced three classical architectural shortcuts** (and a flat phase lift) identified in `src/qdlblocks/layers/fat_quantum_blocks.py`:
1. `FatRationalChannelMLP`: real `nn.Linear` + smoothed `ReLU^2` (`0.5*(u + sqrt(u^2 + 1e-4))` squared), breaking exact $U(1)$ phase equivariance.
2. `FatBlockUnitaryEntangler`: block-diagonal direct-sum `torch.bmm` + `torch.roll` shuffle rather than a genuine bipartite tensor-product state $\Psi \in \mathbb{C}^{d \times d}$ with $\rho_A = \Psi\Psi^\dagger$.
3. `FusedAlignedVocabReadout`: real linear GEMM + `15 * tanh(z / 15)` softcap + `tl.exp` softmax CE (plus `torch.softmax` in `generate_*_kv_cached`), violating the `0` `exp`/`tanh`/`softmax` invariant at the readout/decoding boundary.
4. `FatInt8PhaseReadIn` & missing non-commutativity: flat `PackedComplexLinear` lift instead of $k$-qubit Kronecker `int8` $S^1$ phase read-in, and zero non-commutative word-order operator ($U_1 U_2 \neq U_2 U_1$).

Wave 96 tests whether restoring genuine Tensor-Core-native quantum fidelity across all four components (`H1`–`H2`), layering high-MFU `v75` upgrades (`H3`), upgrading Block Diffusion to detached AR-surprise sparse hard-block masking + middle-band `t` sampling (`H4`), and adding an in-context rare/entity repetition diagnostic (`H5`) preserves `>= 50%` BF16 MFU while improving language-modeling and parallel-decoding Pareto frontiers.

### Falsifiable Hypotheses (`H1`–`H6`)

- **H1 — Tensor-Core-Native Quantum Restoration Preserves `>= 50%` BF16 MFU & Zero Forbidden Ops (Hard Systems Gate)**:
  - Replacing Wave 95's classical shortcuts sequentially across **M1 Steps 1–4** (`Wave96BornGatedComplexMLP`, `Wave96BipartiteMatrixEntangler`, `Wave96BornPOVMReadout` + Born decoding, `Wave96ChunkwiseCompactWYHouseholder` on `2–4` of `12` layers + `Wave96KroneckerInt8ReadIn`) achieves at `seq_len = 1024`, `batch_tokens = 65,536` on `RTX 5060 Ti`:
    - **Measured BF16 MFU `>= 50.0%`** (aiming toward `>= 55%–60%`) after **every** M1 restoration step (`0` steps may regress below `50.0%` without remediation before advancing).
    - **`0` TorchDynamo graph breaks** (`torch._dynamo.explain`), **`<= 5.0%` optimizer step-time fraction**, **`0` `torch.complex64`/`complex128` allocations**, **`0` blocking `.item()` CPU-GPU syncs** inside forward/backward training steps, and **`0` forbidden ops** (`exp`, `exp2`, `_softmax`, `_log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min` and backward equivalents) across **both** the quantum trunk and `Wave96BornPOVMReadout` / Born decoding (verified by `StrictQuantumDispatchMode`, allowing only `-torch.log(p_target)` for scalar NLL computation).

- **H2 — Programmatic Quantum-Fidelity Verification (`H2a`–`H2d`)**:
  - **H2a ($U(1)$ Phase Equivariance)**: For any $\theta \in [-\pi, \pi)$ and complex input $\psi \in \mathbb{C}^{B \times T \times d_c}$, `Wave96BornGatedComplexMLP` satisfies:
    $$\max \big| f(e^{i\theta}\psi) - e^{i\theta} f(\psi) \big| < 1.0 \times 10^{-6} \text{ (`fp32`)}, \qquad < 1.0 \times 10^{-3} \text{ (`bfloat16`)}.$$
  - **H2b (Genuine Bipartite Matrix-State Entanglement, Eval-Only)**: `Wave96BipartiteMatrixEntangler` constructs unit-Frobenius matrix states $\Psi \in \mathbb{C}^{d_{\text{mat}} \times d_{\text{mat}}}$ (`16x16` multi-head `H_mat = 2` default or `32x32` single-head) with reduced density matrix $\rho_A = \Psi\Psi^\dagger$. With **`0` training-time purity penalty**, eval-only diagnostics measure:
    $$\mathrm{Tr}(\rho_A^2) < 1.0 - 1.0 \times 10^{-4} \quad (\text{target } \in [0.15, 0.95]), \qquad S(\rho_A) = -\mathrm{Tr}(\rho_A \ln \rho_A) > 0.05 \text{ nats}.$$
  - **H2c (Non-Commutative Compact-WY Word Order)**: `Wave96ChunkwiseCompactWYHouseholder` ($Q_c = I + V_c T_c V_c^\dagger$ at `d_h = 64`) satisfies:
    1. Non-commutativity: $\|(U_2 U_1 - U_1 U_2)\psi\|_F / (\|\psi\|_F + 10^{-8}) > 1.0 \times 10^{-3}$ for non-collinear inputs.
    2. Exact chunkwise-vs-sequential parity: $\max |Y_{\text{chunkWY}} - Y_{\text{seq}}| < 1.0 \times 10^{-5}$ (`fp32`) / $< 2.0 \times 10^{-2}$ (`bfloat16`).
    3. Exact unitarity: $\|Q^\dagger Q - I\|_F / \sqrt{d_h} < 1.0 \times 10^{-5}$ (`fp32`).
  - **H2d (Lossless `int8` Phase Reload & Zero-Data-Peek Step-0)**: `export_int8_phases()` -> corrupt `phase_fp32` -> `load_int8_phases_()` yields `INT8_DELTA == 0.0` (`max |feat_diff| == 0.0`, `|val_ce_diff| == 0.0`), and `0` reads from `fineweb_train_*.bin` occur prior to Step-0 eval/audit completion.

- **H3 — High-MFU `v75` Upgrades & AR Speedrun Push (`< 3.5` Aspirational Official `10.49M` Val CE)**:
  - Layering `v75` upgrades—(a) discrete 3-stage `Wave96ProgressiveSequenceCurriculum` (`T = 512 -> 1024 -> 2048` at constant `tokens_per_step = 65,536`) + `3:1` hybrid sliding-window `[256, 256, 256, G]` `fat_born_attn`, and (b) dense `128`-aligned `3`-bank VE (`Wave96Int8PhaseVEBank`, `num_ve_banks = 3`, `num_phases = 128`) + LIFO U-Net mirror skips + norm-preserving `Wave96Psi0Highway` (`0` `16x16` loops, `0` `scatter_add`)—passes **`>= 50.0%` BF16 MFU (`0` Dynamo breaks)** on `RTX 5060 Ti`.
  - Selecting the stronger candidate between `12L d_c = 512` unlooped and `K = 3` looped (`Prelude(1) + Core(3)^3 + Coda(1)`) at the `32.77M`-token ablation gate and pushing it over the overnight budget (`131M–262M+` tokens, checkpoint-resumable) achieves:
    - **`<= 3.85` Official `10.49M` FineWeb Val CE at `65.54M` tokens** (beating Wave 95's `3.9949` by `<= -0.14` nats at matched tokens), and
    - Tracks toward the aspirational target of **Official `10.49M` FineWeb Val CE `< 3.50`** within the overnight `RTX 5060 Ti` compute budget.

- **H4 — Fair High-Token (`65M–150M+`) Smart Block-Diffusion Shootout**:
  - Augmenting Block Diffusion on the shared quantum-restored trunk with:
    1. Detached clean-`x_0` AR-surprise-prioritized masking (`clip(loss_AR, max=6.0)` / reducible surprise `max(0, loss_AR - unigram_loss)` + `0.15` uniform floor) + sparse hard-block canvas (`1.25xL–1.50xL`, packing top `25%–50%` hardest blocks into `z_t`), and
    2. Middle-band noise sampling (`t in [0.35, 0.75]` via algebraic logit-normal / Beta(`2.5, 2.5`) replacing `U(0.05, 0.95)`),
  - Across **`65.54M–150M+` tokens per arm** (`65.54M` minimum floor per arm with rolling checkpoints, compared against **both matched tokens and matched wall-clock minutes**) across:
    1. `Pure 1xL AR`,
    2. `DiffusionGemma AR -> Stage-2 Joint AR+BD` (middle-band `t` + sparse hard-block canvas), and
    3. `From-scratch / Interleaved Sparse Hard-Block Joint AR+BD` (`1.375xL` default, testing `block_size = 32` vs `16`),
  - Achieves vs. Wave 95 Stage-2 (`+0.0947..+0.1167` retention gap, `6.4808` `t=0.90` NLL, `2.31x` `s=8` speedup):
    - **`<= +0.05` nats AR retention penalty** vs. `Pure 1xL AR` at matched tokens,
    - **`<= 5.80` fair `t = 0.90` denoising NLL** (improving `>= 0.68` nats over Wave 95's `6.4808`), and
    - **`>= 2.0x` KV-cached `s = 8` parallel block decoding speedup** (`block_size = 32` `>= 1.2x` faster than `block_size = 16` in `tok/s`).

- **H5 — In-Context Rare / Entity / Acronym Repetition Diagnostic**:
  - Eval-only deterministic diagnostic on Official `FineWeb` Shard-0 (`10,485,760` tokens, `<BOS> = 50,256`-delimited) measuring `1st-occurrence` vs `2nd+-occurrence` NLL on:
    - **Tail-BPE Rare Bucket** (`BPE_ID >= 15,000`, `!= 50256`) and **Capitalized / Acronym Entity Tokens** (`^[A-Z][A-Za-z0-9]{2,}$` or `^[A-Z]{2,}$` after stripping leading GPT-2 space `Ġ`),
  - Predicts `combined_gain_nats = combined_first_nll - combined_repeat_nll >= 1.50` nats (`combined_repeat_nll <= combined_first_nll - 1.50`, gating `H5` across the union of tail-BPE rare tokens and capitalized/acronym entity occurrences, while logging `tail_gain_nats` and `entity_gain_nats` separately) on the `v75` + quantum-restored model, reported alongside Official `10.49M` AR Val CE, fair uniform `t = 0.90` denoising NLL, and `s = 8` KV-cached parallel decoding speed/samples.

- **H6 — Static Compliance, Rule 9, & Legacy Immutability**:
  - Full `pytest` (`0` failed/skipped), `scripts/ast_signature_and_length_linter.py --strict` (`0` violations), `scripts/custom_autograd_efficiency_linter.py` (`bwd_pow/fwd_pow <= 1.0`, `bwd_bmm/fwd_bmm <= 3.0`, `bwd_flops/fwd_flops <= 3.5`, `<= 10` saved tensors), `scripts/verify_agent_compliance.py`, `33/33` `.cache/frozen_legacy_hashes.json` untouched (`0` mismatches), and `0` active Colab sessions at wrap-up.

---

## 2. Planned Changes & Architectural Matrix

Under **Rule 6 (`docs/SCRIPT_BEST_PRACTICES.md`)**, Wave 96 creates clean, dedicated, flag-free modules composing proven Wave 95/94/91 primitives (`fat_born_attn_custom_op.py`, `compiled_batched_polar_express.py`, `Int8EquatorialPhaseTable`, `OnlineCausalZipfTracker`, `SpeedrunHarness`) without modifying Wave 95's `fat_quantum_speedrun_gpt.py` / `fat_quantum_blocks.py` or any of the `33` frozen legacy files.

### 2.1 `src/qdlblocks/layers/wave96_quantum_blocks.py`
All quantum layers strictly maintain contiguous split-`(re, im)` `torch.bfloat16` tensors (`0` `complex64`/`complex128`), `float32` only for reductions/angles/scalars, and `0` forbidden ops (`exp`, `exp2`, `_softmax`, `_log_softmax`, `logsumexp`, `relu`, `sigmoid`, `tanh`, `softplus`, `clamp_min`).

1. **`Wave96KroneckerInt8ReadIn(nn.Module)`**:
   - **Signature**: `__init__(self, cfg: Wave96ReadInConfig)` where `Wave96ReadInConfig` (`@dataclass(frozen=True)`, `<= 8` fields) holds `(d_c=512, vocab_size=50304, valid_vocab_size=50257, qubits_per_register=4, num_phase_cols=128, bos_token_id=50256, smear_init=-2.0, eps=1e-6)`.
   - **Parameters & Shapes**:
     - `d_sub = 2**qubits_per_register = 16`, `num_registers = d_c // 16 = 32`, `phase_dim = num_registers * qubits_per_register = 128`.
     - `phase_table = Int8EquatorialPhaseTable(vocab_size=50304, num_phases=128)` (`phase_fp32` `(50304, 128)` initialized `U(-pi, pi)` wrapped to `[-pi, pi)`, quantized losslessly onto `256` `int8` $S^1$ bins `{-128..127}`).
     - Fixed buffer `binary_bits`: `(16, 4)` `float32` binary matrix $\{0, 1\}^{16 \times 4}$.
     - `smear_gate_raw`: scalar `nn.Parameter` `float32`, init `-2.0`.
   - **Forward** `forward(idx: Tensor, apply_smear: bool = True, doc_ids: Tensor | None = None) -> Tensor`:
     - `phi = self.phase_table(idx)` -> `(B, T, 128)` `float32` -> reshape `(B, T, 32, 4)`.
     - `angles = phi @ binary_bits.T` -> `(B, T, 32, 16)`.
     - `inv_sqrt = 1.0 / math.sqrt(16.0)`; `psi_re = (torch.cos(angles) * inv_sqrt).reshape(B, T, d_c).bfloat16()`, `psi_im = (torch.sin(angles) * inv_sqrt).reshape(B, T, d_c).bfloat16()`.
     - **Edge cases**: If `apply_smear` and `T > 1`, compute rational gate $g = r / \sqrt{1 + r^2}$; shift `psi[:, :-1]` right by 1 (`0` at `t = 0`), mask to `0` wherever `idx[:, t] == bos_token_id` OR `(doc_ids is not None and doc_ids[:, t] != doc_ids[:, t-1])`, add `g * prev_psi`, and unit-normalize per register/token (`_complex_unit_norm_bf16`). On noisy diffusion tokens `z_t`, callers MUST pass `apply_smear=False` so `[MASK]` never leaks across tokens. Output shape: `(B, T, 2*d_c)` `bfloat16` (`[re || im]`).
   - **`int8` parity**: `export_int8()` / `load_int8_()` guarantees `INT8_DELTA == 0.0`.

2. **`Wave96BornGatedComplexMLP(nn.Module)`**:
   - **Signature**: `__init__(self, d_c: int, mlp_mult: float = 4.0, eps: float = 1e-6)`.
   - **Parameters & Shapes** (`d_hidden = int(d_c * mlp_mult) = 2048`, `128`-aligned):
     - Complex packed projections (`PackedComplexLinear` semantics: `weight_re`, `weight_im` of shape `(out_c, in_c)` `bfloat16`, initialized with complex He/Xavier `std = 1 / sqrt(2 * in_c)`):
       - `w_up_re, w_up_im`: `(2048, 512)`
       - `w_gate_re, w_gate_im`: `(2048, 512)` (assembled with `w_up` into one stacked `2*d_c -> 4*d_hidden` real-equivalent GEMM `W_stack = [[W_r, W_i], [-W_i, W_r]]` so `z_up, z_gate` execute in **1 fat GEMM** `(B*T, 1024) @ (1024, 8192)`!).
       - `w_down_re, w_down_im`: `(512, 2048)` (1 fat GEMM `(B*T, 4096) @ (4096, 1024)`).
   - **Exact Equations (`U(1)`-Equivariant, `0` `relu`)**:
     - Split output into `u_r, u_i, g_r, g_i` (each `(B, T, d_hidden)` `bfloat16`).
     - In `float32` (compiled into fused Inductor epilogue):
       $$s = g_r^2 + g_i^2, \qquad \gamma = \frac{s}{1.0 + s} \in [0, 1),$$
       $$y_r = (\gamma \cdot u_r).\text{to(bf16)}, \qquad y_i = (\gamma \cdot u_i).\text{to(bf16)}.$$
     - Output: `w_down(cat(y_r, y_i))` -> `(B, T, 2*d_c)` `bfloat16`.
   - **Equivariance Check**: $f(e^{i\theta}\psi) = e^{i\theta}f(\psi)$ identically because $|e^{i\theta} z_{\text{gate}}|^2 = |z_{\text{gate}}|^2$ and $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ are strictly $\mathbb{C}$-linear.

3. **`Wave96BipartiteMatrixEntangler(nn.Module)`**:
   - **Signature**: `__init__(self, cfg: Wave96BipartiteConfig)` where `Wave96BipartiteConfig` (`@dataclass(frozen=True)`, `<= 8` fields) holds `(d_c=512, mat_dim=16, num_mat_heads=2, use_mcweeny=False, pswap_init=0.35, gate_init=0.25, eps=1e-6)`.
   - **Shape & Dimension Mapping**:
     - Default (`mat_dim=16, num_mat_heads=2`): `num_mat_heads * mat_dim * mat_dim = 2 * 16 * 16 = 512 = d_c`, reshaping `(B, T, d_c)` directly into `(B*T*2, 16, 16)` with **zero** projection bottleneck.
     - Ablated (`mat_dim=32, num_mat_heads=1`): projects `d_c (512) -> 1024 -> d_c (512)` via complex-linear `PackedComplexLinear` so $\Psi \in \mathbb{C}^{32 \times 32}$.
   - **Parameters**:
     - `u_a_re, u_a_im`, `u_b_re, u_b_im`: `(H_mat, d, d)` `bfloat16` initialized via complex QR unitary (`Q_r + i Q_i`), routed to `CompiledBatchedStiefelMuon` (`is_complex_pair_group=True, stiefel_penalty=0.02`).
     - `pswap_theta`: `(H_mat,)` `float32`, init `0.35`.
     - `ctrl_phi`: `(H_mat, d, d)` `float32`, init `U(-0.2, 0.2)`.
     - `gate_raw`: scalar `float32`, init `0.25`.
   - **Exact Forward Equations** (contiguous `(N, d, d)` `bfloat16`, $N = B \cdot T \cdot H_{\text{mat}}$):
     1. Unit normalize: $\Psi \leftarrow \Psi / \sqrt{\|\Psi\|_F^2 + \varepsilon}$ (`float32` norm-sq, cast `bfloat16`).
     2. Local unitaries (2 complex batched GEMMs): $\Psi_1 = U_A \Psi U_B^\top$ (computed via `(u_a @ psi)` then `(@ u_b.transpose(-1, -2))` using `torch.bmm` on split `(re, im)`).
     3. Exact Partial-SWAP: $\Psi_2 = \cos(\theta_{\text{pswap}})\,\Psi_1 + i\sin(\theta_{\text{pswap}})\,\Psi_1^\top$ (split `(re, im)`: `r2 = c*r1 - s*i1.transpose(-1,-2)`, `i2 = c*i1 + s*r1.transpose(-1,-2)`).
     4. Controlled phase: $\Psi_3 = e^{i\Phi_{ab}} \odot \Psi_2$.
     5. Optional Matrix McWeeny purification (when `use_mcweeny=True`, 2 complex batched GEMMs): $G = \Psi_3^\dagger \Psi_3$, $\Psi_{\text{mcw}} = 3\Psi_3 G - 2\Psi_3 G^2$, $\Psi_4 = \Psi_{\text{mcw}} / \sqrt{\|\Psi_{\text{mcw}}\|_F^2 + \varepsilon}$.
     6. Algebraic residual output (preserving `[re || im]` layout): let `(out_re, out_im)` be the selected output state ($\Psi_3$ if `use_mcweeny=False`, else $\Psi_4$), reshape each `(B*T*H_mat, d, d)` -> `(B, T, d_c)` (or project `1024 -> d_c` when `mat_dim=32, num_mat_heads=1`), form `psi_out_ri = torch.cat([out_re.reshape(B, T, d_c), out_im.reshape(B, T, d_c)], dim=-1)`, compute `gate = gate_raw^2 / (1 + gate_raw^2)`, and return `x_ri + gate * psi_out_ri` (`0` `sigmoid`/`tanh`, `0` training purity penalty).
   - **Eval-Only Diagnostics** `audit_bipartite_rho_a(x_ri: Tensor) -> dict[str, float]` (`@torch.no_grad()`):
     - Always audits pre-McWeeny $\rho_{A,3} = \Psi_3 \Psi_3^\dagger \in \mathbb{C}^{d \times d}$ (over sampled tokens), computing $P_A = \mathrm{Tr}(\rho_{A,3}^2) = \|\rho_{A,3}\|_F^2$ and von Neumann entropy $S(\rho_{A,3}) = -\sum_k \lambda_k \ln(\lambda_k + 10^{-12})$ via `2d x 2d` real symmetric `torch.linalg.eigvalsh` (`0` `complex64`, matching `entanglement_impurity_auditor._hermitian_eigvalsh_fp32`), returning `{purity_pre_mcw, entropy_pre_mcw}` (and `purity_a = purity_pre_mcw`, `entropy_a = entropy_pre_mcw`); when `use_mcweeny=True`, additionally audits $\rho_{A,4} = \Psi_4 \Psi_4^\dagger$ and includes `{purity_post_mcw, entropy_post_mcw}` in the returned dict.

4. **`Wave96ChunkwiseCompactWYHouseholder(nn.Module)`**:
   - **Signature**: `__init__(self, d_c: int = 512, head_dim: int = 64, chunk_size: int = 32, theta_init: float = 0.5, eps: float = 1e-6)` applied to `2–4` of `12` layers (default layers `(2, 5, 8, 10)`).
   - **Parameters**: `proj_k` (`PackedComplexLinear(d_c, d_c)`), `proj_out` (`PackedComplexLinear(d_c, d_c)`), `theta_wy` `(H_h,)` `float32` init `0.5` (`H_h = d_c // head_dim = 8`), `alpha_gate_proj` (`nn.Linear(2*d_c, H_h, bias=False)`), `mix_gate_raw` scalar `float32` init `-1.0`.
   - **Exact Causal Chunkwise Equations** (`C = chunk_size = 32`, `N_blk = T // C`, `0` Python token loops):
     1. Project & unit-normalize keys $\hat{k}_t \in \mathbb{C}^{B \times H_h \times T \times d_h}$ and compute Cayley unitary factors $\tau_t \in \mathbb{C}^{B \times H_h \times T}$:
        $$\alpha_t = \theta_{\text{wy}} \cdot \frac{g_t^2}{1 + g_t^2}, \qquad \tau_t = \frac{-2\alpha_t^2}{1 + \alpha_t^2} + i\frac{-2\alpha_t}{1 + \alpha_t^2}, \quad (|1 + \tau_t| \equiv 1).$$
     2. Reshape into chunks `(B*H_h, N_blk, C, d_h)`: form $V_c = \hat{k}_c^\top \in \mathbb{C}^{d_h \times C}$ and strictly lower-triangular `<BOS>`-doc-masked Gram $L_c = \mathrm{tril}(V_c^H V_c, -1) \odot \mathbb{I}[\text{doc}_i == \text{doc}_j]$.
     3. Solve lower-triangular Compact-WY recurrence in one batched `float32` call (`2C x 2C` real-block triangular solve, `0` `complex64`):
        $$\big(I - \mathrm{diag}(\tau_c)\, L_c\big)\, T_c = \mathrm{diag}(\tau_c) \implies Q_c = I + V_c T_c V_c^H = \prod_{j=C-1}^{0} (I + \tau_{c,j} v_{c,j} v_{c,j}^H).$$
     4. **Prefix Chunk Carry (`S_c`) with Strict `<BOS>` Isolation + Exact Causal Intra-Chunk Output**:
        - Let `doc_start = doc_c[:, 0]`, `doc_end = doc_c[:, -1]`, and `doc_prev_end = doc_{c-1}[:, -1]` (for $c > 0$). Inside chunk $c$, tokens matching `doc_start` when `c > 0 and doc_start == doc_prev_end` receive the incoming carry $\Psi_c^{\text{carry}} = S_{c-1}\Psi_c$, while tokens with `doc_c != doc_start` (or $c = 0$, or `doc_start != doc_prev_end`) start from $I_{d_h}$ ($\Psi_c^{\text{carry}} = \Psi_c$).
        - Intra-chunk strictly causal output:
          $$Y_c = \Psi_c^{\text{carry}} + V_c \cdot \mathrm{triu}\big( T_c \, (V_c^H \Psi_c^{\text{carry}}),\; 0 \big),$$
          where `triu(..., 0)` enforces $m \le j$ and lower-triangular $T_c$ enforces $k \le m \le j$ (exact sequential $U_j \cdots U_0 \psi_j$).
        - **End-of-Chunk Carry Isolation (`S_c`)**: When updating the outgoing carry $S_c \in \mathbb{C}^{B H_h \times d_h \times d_h}$ for chunk $c+1$, strictly mask $V_c$ to `doc_c == doc_end` so earlier documents inside a boundary-crossing chunk never leak across the chunk boundary:
          $$V_{c,\text{end}} = V_c \odot \mathbb{I}[\text{doc}_c == \text{doc}_{\text{end}}], \qquad Q_{c,\text{end}} = I_{d_h} + V_{c,\text{end}} T_c V_{c,\text{end}}^H,$$
          $$S_c = \begin{cases} Q_{c,\text{end}} S_{c-1} & \text{if } c > 0 \text{ and } \text{doc}_{\text{start}} == \text{doc}_{\text{prev\_end}} \text{ and } \text{doc}_{\text{end}} == \text{doc}_{\text{start}}, \\ Q_{c,\text{end}} & \text{otherwise}. \end{cases}$$
     - **KV-Cached Decoding State (`Wave96KVCache`)**:
       - `Wave96KVCache` stores `(wy_s_re: dict[int, Tensor], wy_s_im: dict[int, Tensor])` each `(B, H_h, d_h, d_h)` `float32` (initialized to $I_{d_h}$) per Compact-WY layer, alongside `(k_re, k_im, v_re, v_im, doc_ids, cached_len)`.
       - **Single-Token AR (`generate_ar_kv_cached`, `seq_q == 1`)**: Reset $S_{\text{prev}} \leftarrow I_{d_h}$ on `<BOS>` (`p_len == 0` or `chunk_docs[:, 0] != doc_prev_end`), compute rank-1 Householder update $S_t = (I + \tau_t v_t v_t^H) S_{\text{prev}} = S_{\text{prev}} + (\tau_t v_t)(v_t^H S_{\text{prev}})$, output $\psi_{\text{out},t} = S_t \psi_t$, and store `(S_t_re, S_t_im)` into `kv_cache` iff `commit_cache=True`.
       - **Parallel Block Decode (`generate_parallel_blocks_kv_cached`, `seq_q = B_blk`)**: During iterative `s = 1..steps` denoising (`mode="kv_cached_block", commit_cache=False`), run chunkwise WY seeded from `(S_prev, doc_prev_end)` read-only (`kv_cache.wy_s_*` unchanged); upon committing the unmasked block (`mode="kv_cached_ar", commit_cache=True`), run chunkwise WY on the clean block and overwrite `(wy_s_re, wy_s_im)` with `(S_end_re, S_end_im)`.
     - **Edge cases & Sparse BD `effective_doc_ids`**: For `T % chunk_size != 0`, pad sequence to a multiple of `chunk_size` with zero-gate (`tau = 0`) dummy tokens and slice back. For `[x_0 || z_t]` in `forward_sparse_joint_bd`, let `base_doc_id = compute_fat_doc_ids(x_0, bos_token_id)` `(B, L)` and gather `z_base_doc_id` from `base_doc_id` at `pos_offsets[:, L:]` (never from masked `z_t`); pass `effective_doc_ids`:
       - `effective_doc_ids[:, :L] = base_doc_id * (K_hard + 1)` for `x_0`,
       - `effective_doc_ids[:, L:] = z_base_doc_id * (K_hard + 1) + 1 + block_slot` for `z_t` (`block_slot = (q - L) // B_blk in {0..K_hard-1}`),
       guaranteeing `0` leakage between `x_0` and `z_t`, across packed `B_blk=16` block slots sharing a `C=32` WY chunk, or across mid-block `<BOS>` boundaries.

5. **`Wave96Psi0Highway` & `Wave96Int8PhaseVEBank`**:
   - **`Wave96Psi0Highway(d_c: int, num_layers: int, theta_init: float = 0.08, max_theta: float = 0.25, eps: float = 1e-6)`**:
     - Parameter `theta_x0` `(num_layers,)` `float32` init `0.08`.
     - Effective bounded angle $\theta_{\text{eff}} = \theta / \sqrt{1 + (\theta / \theta_{\max})^2}$.
     - Per-token norm-preserving geodesic blend (`float32` norms, `bfloat16` output):
       $$m = \cos(\theta_{\text{eff}})\, x + \sin(\theta_{\text{eff}})\, \left(x_0 \frac{\|x\|}{\|x_0\|}\right), \qquad x_{\text{out}} = m \frac{\|x\|}{\|m\|}.$$
   - **`Wave96Int8PhaseVEBank(vocab_size: int = 50304, d_c: int = 512, num_phases: int = 128)`**:
     - `Int8EquatorialPhaseTable(vocab_size=50304, num_phases=128)` -> `PackedComplexLinear(128, d_c)` (`128`-aligned, `0` `16x16` loops, `0` `scatter_add`). Default `num_ve_banks = 3` mapped symmetrically to layers `{0, 1, 2, L-3, L-2, L-1}`.

### 2.2 `src/qdlblocks/layers/wave96_born_povm_readout.py`
Replaces `FusedAlignedVocabReadout` (`tanh` softcap + `tl.exp` softmax) with a **`128`-aligned `50,304`-column Complex Born POVM Readout** (`0` `exp`, `0` `tanh`, `0` `softmax`, `0` `relu`, `0` `.item()` syncs, Rule-9 single-pass backward).

- **Configuration**: `Wave96BornPOVMConfig` (`@dataclass(frozen=True)`, `<= 8` fields): `(d_c=512, vocab_size=50304, valid_vocab_size=50257, boson_power=2, chunk_tokens=4096, born_floor=1.0e-4, weight_floor=1.0e-7, bfloat16_weights=True)`.
- **Parameters & Initialization**:
  - `w_vocab`: `(50304, 2*d_c)` `bfloat16` (`[W_r || W_i]`), initialized row-wise with isotropic complex unit kets (`randn(50304, 2*d_c)` normalized so $\|W_v\|_2 = 1.0$ for `v < 50257`, `0.0` for `v >= 50257`).
  - `povm_theta`: `(50304,)` `float32`, initialized from `build_zero_data_bpe_rank_zipf_prior(50257)` via inverse quartic map $\theta_v = 4 \left(\min(p_v^{1/4}, 3.0) - 1\right)$.
  - `alpha_raw`: scalar `float32` init `0.0` giving positive Born gain $\alpha_{\text{born}} = 1.0 + \alpha_{\text{raw}}^2 \ge 1.0$ (`0` `exp`).
  - `zipf_tracker`: `OnlineCausalZipfTracker(vocab_size=50257, valid_vocab_size=50257)` updated strictly post-step for `reducible` surprise scoring in M3.
- **Autograd Boundary (Unit-Norm & Prior Differentiation Outside `Wave96BornPOVMCEFn`)**:
  - Before calling `Wave96BornPOVMCEFn.apply(...)`, standard PyTorch autograd computes:
    - `xc_norm = (xc.float() * torch.rsqrt(xc.float().square().sum(-1, keepdim=True) + eps)).to(xc.dtype)` `(N, 2*d_c)`,
    - `w_eff = (w_vocab.float() * torch.rsqrt(w_vocab.float().square().sum(-1, keepdim=True) + eps)).to(w_vocab.dtype)` `(50304, 2*d_c)`,
    - `theta_c = torch.minimum(torch.maximum(povm_theta.float(), lo), hi)` (`[-3.9, 12.0]`, `0` `clamp_min`), `w_pos = ((1.0 + 0.25 * theta_c).square().square() + weight_floor) * valid_mask` `(50304,)` `float32` (`w_pos[50257:] = 0.0`),
    - `alpha_born = 1.0 + alpha_raw.float().square()` (`float32` scalar).
  - Thus PyTorch autograd differentiates unit-norm projections and quartic POVM weights **exactly with `0` extra vocabulary-chunk loops**, while `Wave96BornPOVMCEFn` computes exact gradients wrt `(xc_norm, w_eff, w_pos, alpha_born)` in **1** forward chunk loop.
- **Exact Born-Power POVM Forward & Backward Equations** (chunk `xc_chunk = [x_r, x_i]` `(c_len, 2*d_c)`):
  1. Let $W_v = W_{r,v} + i W_{i,v}$ (`w_eff = [W_r, W_i]`) and $\hat{\psi}_t = x_{r,t} + i x_{i,t}$. Then $\langle v \mid \hat{\psi}_t \rangle = a_{t,v} + i b_{t,v}$ where:
     $$a = x_r W_r^T + x_i W_i^T = \texttt{xc\_chunk} @ \texttt{w\_eff}^T, \qquad b = x_i W_r^T - x_r W_i^T = \texttt{xc\_imag\_query} @ \texttt{w\_eff}^T,$$
     with `xc_imag_query = torch.cat([x_i, -x_r], dim=-1)` and `x_both = torch.cat([xc_chunk, xc_imag_query], dim=0)`. Both execute in **1** `128`-aligned Tensor-Core GEMM `raw_both = torch.mm(x_both, w_eff.t())` (`(2*c_len, 1024) @ (1024, 50304)`).
  2. Squared overlap, Born power (`p = 2`), and weighted NLL (`0` `exp`/`tanh`/`softmax`/`relu`):
     $$q_{t,v} = \alpha_{\text{born}} (a_{t,v}^2 + b_{t,v}^2) + \varepsilon_{\text{born}}, \qquad I_{t,v} = w_{\text{pos},v} \cdot q_{t,v}^p \cdot \mathbb{I}[v < 50257],$$
     $$Z_t = \sum_{v=0}^{50256} I_{t,v} + \varepsilon_{\text{born}}, \qquad \ell_t = \ln Z_t - \ln \big(I_{t, y_t} + \varepsilon_{\text{born}}\big), \qquad \mathcal{L} = \sum_{t: y_t \neq \text{ignore\_index}} m_t \ell_t,$$
     where $m_t = \mathbb{I}[y_t \neq \text{ignore\_index}] \cdot \text{token\_weights}[t] / \max(\sum_s \mathbb{I}[y_s \neq \text{ignore\_index}], 1)$ (masked-only mean/NELBO normalization).
  3. **Exact Chunk Gradients**: With $\delta_{t,v} = m_t \left(\frac{1}{Z_t} - \frac{\mathbb{I}[v = y_t]}{I_{t, y_t} + \varepsilon_{\text{born}}}\right) \mathbb{I}[v < 50257]$:
     $$\text{dw\_pos}_v \mathrel{+}= \sum_t \delta_{t,v} \, q_{t,v}^p, \qquad \text{dalpha\_born} \mathrel{+}= \sum_{t,v} \big(\delta_{t,v} w_{\text{pos},v} \, p \, q_{t,v}^{p-1}\big)(a_{t,v}^2 + b_{t,v}^2),$$
     $$s_{t,v} = 2 p \, \alpha_{\text{born}} \, w_{\text{pos},v} \, q_{t,v}^{p-1} \, \delta_{t,v}, \qquad g_{a,t,v} = s_{t,v} a_{t,v}, \qquad g_{b,t,v} = s_{t,v} b_{t,v}.$$
     Packing `g_both = torch.cat([g_a, g_b], dim=0)` `(2*c_len, 50304)`:
     - Input chunk gradient (`dL/dx_r = g_a W_r - g_b W_i`, `dL/dx_i = g_a W_i + g_b W_r`) executes in **1** GEMM `u_both = torch.mm(g_both, w_eff)`, splitting `(du_a, du_b) = u_both.chunk(2, dim=0)` and `[u_r, u_i] = du_b.chunk(2, dim=-1)`:
       $$\texttt{dx\_chunk} = \texttt{du\_a} + \texttt{torch.cat}([-u_i,\; +u_r],\; \texttt{dim=-1}).$$
     - Weight gradient (`dL/dW_r = g_a^T x_r + g_b^T x_i`, `dL/dW_i = g_a^T x_i - g_b^T x_r`) accumulates in **1** GEMM via `dw_eff.addmm_(g_both.t(), x_both)`.
- **Rule-9 Single-Pass `Wave96BornPOVMCEFn(torch.autograd.Function)` & Readout Methods**:
  - `Wave96BornPOVMCEFn.forward()` executes **1** vocabulary-chunk loop (`with torch.no_grad():`, fused Triton `_wave96_born_povm_ce_inplace_kernel`, `BLOCK_V = 1024`, `0` `tl.exp`, `0` `tanh`, plus eager fallback), saving **only 4 tensors** `(dx_norm, dw_eff, dw_pos, dalpha_born)` (`0` `.item()` syncs); `backward(ctx, grad_out)` multiplies by `grad_out` (`0` chunk loops in `backward`, guaranteeing `bwd_pow/fwd_pow <= 1.0`, `bwd_bmm/fwd_bmm <= 3.0`, `bwd_flops/fwd_flops <= 3.5`).
  - `forward_loss(self, h_3d, targets, *, ignore_index: int = -100, token_weights: Tensor | None = None, use_triton_ce: bool = True) -> Tensor`: implements masked-only normalization `sum(mask * token_weights * nll) / max(mask.sum(), 1)`.
  - `per_token_nll_detached(self, h_3d, targets, *, ignore_index: int = -100, use_triton_ce: bool = True) -> Tensor`: `@torch.no_grad()` returns `(B, T)` `float32` per-token Born POVM NLL (`0.0` at `ignore_index`, `0` `exp`/`logsumexp`).
  - `eval_chunked_logits_loss_top1(self, h_read, targets, eval_chunk_size: int = 4096) -> tuple[float, float, int]`: `@torch.no_grad()`, evaluates chunked `I_{t,v}` & `Z_t` (`0` `exp`/`logsumexp`), accumulating `nll_sum = sum(ln Z_t - ln(I_{t,y_t} + eps_born))`, `top1_hits_sum = sum(argmax_v I_{t,v} == y_t)`, and `valid_count` over `targets != -100`, returning `(nll_sum, top1_hits_sum, valid_count)` matching `evaluate_qubit_ensemble_shard0_validation`.
- **Born Decoding (`0` `torch.softmax`)**:
  - `compute_valid_probs(h_3d)` returns exact normalized Born probabilities $I_{t,v} / Z_t$ over `v in [0, 50256]` (`0` `torch.softmax`, `0` `exp`). Both `generate_ar_kv_cached` and `generate_parallel_blocks_kv_cached` sample/rank directly from `compute_valid_probs` (temperature sharpening via Born power $P(v)^{1/\tau} / Z'$ for $\tau > 0$, or `argmax(I_{t,v})` for greedy).

### 2.3 `src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py` & `src/qdlblocks/models/wave96_quantum_speedrun_gpt.py`

1. **`src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py`**:
   - Extends the `qdlblocks::fat_born_attn_fwd` `torch.library.custom_op` + `register_autograd` Triton kernel pattern (`0` Dynamo graph breaks, `0` `exp`/`softmax`/`relu`, `bfloat16` split `(re, im)` `p = 2` Born attention) with `mode="sparse_joint"` accepting `z_block_orig_idx: Tensor` `(B, K_hard)`:
     - **Clean `x_0` queries (`0 <= q < L`)**: attend strictly causally within `0 <= k <= q` and `doc_ids[q] == doc_ids[k]` (`M_AR`, zero attention to `z_t`).
     - **Noisy `z_t` queries (`L <= q < L + K_hard * B_blk`)**: belonging to original block `b_orig = z_block_orig_idx[b, (q - L) // B_blk]`, attend:
       - **Causally to clean prefix `x_0`** strictly preceding `b_orig`: `0 <= k < b_orig * B_blk` AND `doc_ids[k] == doc_ids[q]` (`M_OBC`, zero leakage from clean `x_0` inside `b_orig` or future blocks!), AND
       - **Bidirectionally within the same selected noisy block**: `k >= L` AND `(k - L) // B_blk == (q - L) // B_blk` AND `doc_ids[k] == doc_ids[q]` (`M_BD`).
     - Sliding-window `window_size` (`256` on `3:1` local layers, `0` global on `l % 4 == 3` or `l == L - 1`) applies symmetrically using original token position `orig_pos(q) - orig_pos(k) <= window_size`!
   - Keeps Wave 95's `fat_born_attn_custom_op.py` completely unmodified.

2. **`src/qdlblocks/models/wave96_quantum_speedrun_gpt.py`**:
   - `Wave96KVCache`: `@dataclass` extending `FatQuantumKVCache` with `(k_re, k_im, v_re, v_im, doc_ids, cached_len)` PLUS `(wy_s_re: dict[int, Tensor], wy_s_im: dict[int, Tensor])` storing `(B, H_h, d_h, d_h)` `float32` Compact-WY unitary carries per Compact-WY layer (`generate_ar_kv_cached` & `generate_parallel_blocks_kv_cached` pass `commit_cache=True` on prompt prefill, committed AR tokens, and finalized blocks, and `commit_cache=False` during `s=8` speculative denoising steps).
   - `Wave96QuantumConfig` (`@dataclass(frozen=True)`) + `Wave96QuantumSpeedrunGPT`:
     - Supports `topology_mode in ("unlooped", "looped")` (`12L d_c=512` and `Prelude(1)+Core(3)^3+Coda(1)` with `FatSU2GeodesicInjector` & `FatLoopStepPhaseConditioner`).
     - **`v75` Trunk Upgrades**:
       1. `3:1` hybrid sliding-window `[256, 256, 256, G]` unified across both topologies by virtual depth index `v_idx in 0..(effective_depth - 1)` (`effective_depth = 12` for `12L unlooped`, `effective_depth = 11` for `K=3` looped `Prelude(1)+Core(3)^3+Coda(1)`): `window_size = 0` (global) iff `v_idx % 4 == 3 or v_idx == effective_depth - 1`, else `256` (producing `[256, 256, 256, G] x 3` for `12L` and `[256, 256, 256, G, 256, 256, 256, G, 256, 256, G]` for `K=3`, passed dynamically per virtual step without duplicating shared `Core` weights).
       2. `3`-bank `128`-aligned `Wave96Int8PhaseVEBank` (`{0, 1, 2, L-3, L-2, L-1}`).
       3. LIFO U-Net mirror skips (`rational_sigmoid_01(skip_weights)`).
       4. Norm-preserving `Wave96Psi0Highway`.
       5. Discrete 3-stage `Wave96ProgressiveSequenceCurriculum` (`T = 512 -> 1024 -> 2048` at token fractions `(0.20, 0.65, 1.0)`, keeping `tokens_per_step = 65,536` constant by adjusting `(B_micro, grad_accum)` and compiling once per stage boundary).
     - **Smart Block Diffusion (`forward_sparse_joint_bd`)**:
       1. Run clean `x_0` causal AR trunk pass under `@torch.no_grad()` (`with torch.no_grad(): h_ar_clean = self.forward_features(x_0)`) -> detached per-token AR loss `loss_ar_tok = self.readout.per_token_nll_detached(h_ar_clean, y_ar)` (`(B, L)` `float32`, **zero gradient flow through surprise weights**).
       2. **Exact 1-Token Surprise Alignment**: Since `loss_ar_tok[:, t]` is the AR surprisal of predicting `y_ar[:, t] = x_0[:, t + 1]`, align surprisal to the corrupted token `x_0[:, p]` via:
          - `surprise_tok[:, 1:] = loss_ar_tok[:, :-1]`, `surprise_tok[:, 0] = 0.0`,
          - zero out post-`<BOS>` boundaries (`surprise_tok[:, 1:] = torch.where(x_0[:, :-1] == bos_token_id, 0.0, surprise_tok[:, 1:])`) so cross-document first tokens start cleanly.
          Compute capped/reducible surprise (`reducible` default): `s_raw = torch.maximum(surprise_tok - online_unigram_nll(x_0), zero)` (`0` `clamp_min`, aligned to `x_0`), `s_cap = torch.minimum(s_raw, cap_tensor)` (`cap = 6.0`), then normalize & add uniform floor `eta = 0.15`: $\tilde{s}_t = (1 - \eta) \frac{s_{\text{cap}, t}}{\mathrm{mean}(s_{\text{cap}}) + 10^{-6}} + \eta$.
       3. Partition `L` into $N_{\text{blk}} = L / B_{\text{blk}}$ blocks ($B_{\text{blk}} \in \{16, 32\}$). Score block $b$ by $\bar{s}_b = \mathrm{mean}_{t \in b} \tilde{s}_t$. Select top-$K_{\text{hard}} = \max(1, \mathrm{round}(r_{\text{hard}} N_{\text{blk}}))$ blocks (`r_hard = 0.375` -> `1.375xL` canvas in `[1.25xL, 1.50xL]`).
       4. **Middle-Band Noise Sampling (`t in [0.35, 0.75]`)**: Sample $u_b \sim \mathcal{N}(0, 0.80^2)$ (`logit_normal`) or $\mathrm{Beta}(2.5, 2.5)$ mapped via algebraic sigmoid $\sigma_{\text{alg}}(u) = 0.5(1 + u / \sqrt{1 + u^2})$ (`0` `exp`/`sigmoid`) to $t_b = 0.35 + 0.40\,\sigma_{\text{alg}}(u_b) \in [0.35, 0.75]$.
       5. Bias per-token corruption probability inside selected blocks: $p_{\text{mask}}(t) = \mathrm{clamp}(t_b \cdot \tilde{s}_t / (\bar{s}_b + 10^{-6}), 0.05, 0.95)$ (`torch.minimum`/`maximum`), corrupting into `z_t` (`[MASK] = 50257` or uniform random valid token).
       6. Concatenate `[x_0 || z_t]` `(B, L + K_hard * B_blk)` with:
          - 2D `pos_offsets` `(B, L + K_hard * B_blk)` `int64` (`0..L-1` for `x_0`; `b_orig * B_blk + offset` for `z_t`) indexed into `Wave96ComplexRoPE.get_cos_sin_by_positions(pos_offsets, dtype)` returning `(B, 1, L + K_hard * B_blk, d_h)`,
          - `base_doc_ids` `(B, L + K_hard * B_blk)` (gathering `z_t`'s `base_doc_id` from clean `x_0` at `pos_offsets[:, L:]`) passed to `wave96_sparse_bd_attn` (`0` future leakage, `apply_smear=False` on `z_t`), and `effective_doc_ids` (`base_doc_id * (K_hard + 1)` for `x_0`, `z_base_doc_id * (K_hard + 1) + 1 + block_slot` for `z_t`) passed to `Wave96ChunkwiseCompactWYHouseholder`,
          - `ar_loss = self.readout.forward_loss(h_ar, y_ar)` and masked-only NELBO `bd_loss = self.readout.forward_loss(h_bd, bd_targets, ignore_index=-100, token_weights=bd_weights)`, where `bd_targets = torch.where(is_corrupt_z, x0_z, -100)` (`absorbing_mask`), `t_tok = t_b` (per-block noise level broadcast to `B_blk` tokens of block `b`), and `bd_weights = 1.0 / torch.maximum(t_tok, 0.10)`, normalized by `sum(mask * bd_weights * nll) / max(mask.sum(), 1)`, returning `w_ar * ar_loss + w_bd * bd_loss`.
       7. **Interleaved / From-Scratch Schedule**: Supports both Stage-2 transfer from an AR checkpoint AND from-scratch interleaved training (`joint_every_n_steps` or `ar_warmup_frac = 0.25` followed by `1.375xL` sparse Joint AR+BD).
     - **Evaluator Interface**: Implements `extract_readout_features(idx)` + `eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=4096)` for direct compatibility with `evaluate_qubit_ensemble_shard0_validation` and `evaluate_qubit_ensemble_rep64k`.

### 2.4 `src/qdlblocks/optim/wave96_optimizers.py` & `src/qdlblocks/benchmarks/wave96_repetition_diagnostic.py`
1. **`wave96_optimizers.py`**:
   - `partition_wave96_parameters(model)` verifies 100% trainable parameter coverage:
     - `complex_unitary_pairs` (`CompiledBatchedStiefelMuon`, `stiefel_penalty=0.02`, `wd=0.0`): `u_a_re/im`, `u_b_re/im`, `compact_wy` (`proj_k`, `proj_out`), `loop_injector`.
     - `complex_free_pairs` (`CompiledBatchedStiefelMuon`, `stiefel_penalty=0.0`, `wd=0.01`): `w_up_re/im`, `w_gate_re/im`, `w_down_re/im`, `qkv`, `out_proj`, `ve_proj`.
     - `real_muon_matrices` (`CompiledBatchedStiefelMuon`, `stiefel_penalty=0.0`, `wd=0.01`): 2D real projections (`min(shape) >= 8`, excluding gates/embeddings).
     - `AdamW` (`fused=True` on CUDA): `phase_fp32` (`lr=0.08`), `w_vocab` (`lr=0.008`), `povm_theta`/`alpha_raw` (`lr=0.02`), `scalars`/`skip_weights`/`pswap_theta`/`ctrl_phi`/`theta_wy`/`theta_x0` (`lr=0.02`).
   - Post-step `wrap_wave96_phases_(model)` wraps all `Int8EquatorialPhaseTable.phase_fp32` onto `[-\pi, \pi)`.
2. **`wave96_repetition_diagnostic.py`**:
   - Static deterministic token classification (zero data-peek):
     - `is_tail_bpe(tok_id)`: `tok_id >= 15000` and `tok_id != 50256`.
     - `is_entity_or_acronym(tok_id)`: GPT-2 decoded string (leading `' '` / `'Ġ'` stripped) matches `^[A-Z][A-Za-z0-9]{2,}$` or `^[A-Z]{2,}$`.
   - `evaluate_shard0_rare_repetition(model, val_tokens=DEFAULT_FINEWEB_VAL_PATH, max_eval_tokens=10_485_760, batch_size=16, seq_len=1024, eval_vocab_chunk_size=4096) -> dict[str, Any]`:
     - Evaluates non-overlapping `seq_len = 1024` causal windows strictly independently (zero cross-window `seen` state). Within each window, `seen: set[int]` starts empty and updates causally per position `t`: if `x_t == 50256` (`<BOS>`), `seen.clear()`, else `seen.add(int(x_t))`; then target `y_t` (`!= 50256`) is scored as `repeat` iff `int(y_t) in seen` else `1st-occurrence` when `is_tail_bpe(y_t)` and/or `is_entity_or_acronym(y_t)`. Evaluates chunked per-token NLL (`Wave96BornPOVMReadout.per_token_nll_detached` or `FusedAlignedVocabReadout` compatible), returns `{tail_first_nll, tail_repeat_nll, tail_gain_nats, entity_first_nll, entity_repeat_nll, entity_gain_nats, combined_first_nll, combined_repeat_nll, combined_gain_nats, counts}`, and gates **`H5`** on `combined_gain_nats >= 1.50` while logging `tail_gain_nats` and `entity_gain_nats` separately.

### 2.5 Phased Experimental Matrix (`M1`–`M4`)

| Milestone / Step | Experiment Arms & Variables | Budget / Stop Gate (`RTX 5060 Ti 16 GB`) |
| :--- | :--- | :--- |
| **M1 — Quantum Restoration** | **M1.0**: Wave 95 baseline parity check<br>**M1.1**: + `Wave96BornGatedComplexMLP` (`0` `relu`, $U(1)$ equiv)<br>**M1.2**: + `Wave96BipartiteMatrixEntangler` (`16x16` `H=2` vs `32x32`, `use_mcweeny=False/True`)<br>**M1.3**: + `Wave96BornPOVMReadout` (`p=2`, `50,304`-col) & Born decode (`0` `exp`/`tanh`/`softmax`)<br>**M1.4**: + `Wave96ChunkwiseCompactWYHouseholder` (`2` vs `4` layers) + `Wave96KroneckerInt8ReadIn` | `bench_wave96_mfu.py` after **each** step (`seq_len=1024`, `B=65,536`): **MUST pass `>= 50.0%` BF16 MFU, `0` graph breaks, `<= 5%` opt, `0` `complex64`, `0` forbidden ops, H2a–H2d fidelity gates** before advancing. Short `8.39M`-tok `FineWeb` stability sanity check on full M1 stack. |
| **M2 — `v75` Upgrades & AR Speedrun Push** | **M2.1 (`v75` MFU & `32.77M` ablation)**:<br>1. `M1` baseline (`T=1024`, `w=512`, `2`-bank VE)<br>2. + `3:1` `[256,256,256,G]` + `3`-bank `128`-aligned VE + U-Net skips + `Wave96Psi0Highway`<br>3. + `ProgressiveSequenceCurriculum` (`T=512->1024->2048`)<br>4. `12L d_c=512` unlooped vs `K=3` looped<br>**M2.2 (Overnight AR Push)**: Winning `v75` candidate pushed to `131M–262M+` tokens (`~1.5h–3.0h` checkpoint-resumable) | MFU gate (`>= 50%`, `0` breaks) -> `32.77M` `Rep64K` + `10.49M` Val CE screen (~22m/arm) -> full push targeting **`<= 3.85` @ `65.54M`** and **`< 3.50`** aspirational Official `10.49M` Val CE. |
| **M3 — High-Token (`65M–150M+`) Smart BD Shootout** | On shared quantum-restored trunk (`65.54M–131M` tokens/arm, rolling checkpoints, compared at **matched tokens AND matched wall-clock minutes**):<br>- **Arm 1**: `Pure 1xL AR`<br>- **Arm 2**: `DiffusionGemma AR -> Stage-2 Joint AR+BD` (AR-surprise masking + `1.375xL` sparse hard-block canvas + `t in [0.35, 0.75]`, `B_blk=16`)<br>- **Arm 3a**: `From-scratch / Interleaved Sparse Hard-Block Joint AR+BD` (`1.375xL`, `B_blk=16`)<br>- **Arm 3b**: `From-scratch / Interleaved Sparse Hard-Block Joint AR+BD` (`1.375xL`, `B_blk=32`) | `~45–90m`/arm on `RTX 5060 Ti`. Metrics: Official `10.49M` AR Val CE (`<= +0.05` retention gap), `t=0.90` denoising NLL (`<= 5.80`), `s=8` KV-cached parallel decode speed (`>= 2.0x` vs AR) & qualitative GPT-2 samples. |
| **M4 — Repetition Diagnostic & Final Gates** | Eval-only run via `scripts/eval_wave96_diagnostics.py` across Wave 95 ckpt, M2 pushed AR ckpt, and M3 shootout arms | Official `10.49M` AR CE + Shard-0 rare/entity/acronym 1st-vs-2nd+ NLL (`>= 1.50` nats gain) + `t=0.90` NLL + `s=8` samples + eval-only $\rho_A$ purity/entropy + full `pytest` / `--strict` AST / Rule-9 / `33/33` frozen hashes + `docs/` morning wrap-up. |

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE96_VALID_VOCAB_SIZE` | `50257` | `wave96_born_povm_readout.py` | Official GPT-2 BPE FineWeb vocab size (`<BOS> = 50256`) |
| `WAVE96_PADDED_VOCAB_SIZE` | `50304` | `wave96_born_povm_readout.py` | `128`-aligned Tensor-Core vocab columns (`393 * 128`); slots `>= 50257` masked to `0` |
| `WAVE96_MASK_TOKEN_ID` | `50257` | `wave96_quantum_speedrun_gpt.py` | First padding slot for zero-collision absorbing-mask Block Diffusion |
| `WAVE96_BOS_TOKEN_ID` | `50256` | `wave96_quantum_blocks.py` | Document boundary token for causal `<BOS>` isolation |
| `WAVE96_DEFAULT_DC` | `512` | `wave96_quantum_speedrun_gpt.py` | Complex trunk width (`2*d_c = 1024` real Tensor-Core GEMM width) |
| `WAVE96_DEFAULT_NUM_HEADS` | `8` | `wave96_quantum_speedrun_gpt.py` | `d_h = 64` complex attention head dim matching Flash Born Triton tiles |
| `WAVE96_KRONECKER_QUBITS` | `4` | `wave96_quantum_blocks.py` | $k = 4$ qubits/register (`2^4 = 16` dim, `32` registers $\times$ `4` phases = `128`) |
| `WAVE96_READIN_PHASE_COLS` | `128` | `wave96_quantum_blocks.py` | Kronecker `int8` phase columns (`32` reg $\times$ `4` qubits, quantized to `256` `int8` $S^1$ bins, `INT8_DELTA == 0.0`) |
| `WAVE96_MLP_EXPANSION_MULT` | `4.0` | `wave96_quantum_blocks.py` | `d_hidden = 2048` complex (`4096` real, `128`-aligned) Born-gated MLP |
| `WAVE96_BIPARTITE_MAT_DIM` | `16` | `wave96_quantum_blocks.py` | Default `16x16` multi-head bipartite $\Psi \in \mathbb{C}^{16 \times 16}$ (`H_mat = 2`) |
| `WAVE96_BIPARTITE_PSWAP_INIT` | `0.35` | `wave96_quantum_blocks.py` | Initial Partial-SWAP mixing angle $\theta_{\text{pswap}}$ |
| `WAVE96_COMPACT_WY_CHUNK_SIZE` | `32` | `wave96_quantum_blocks.py` | Chunk size $C = 32$ for DeltaNet-style Compact-WY Householder GEMMs |
| `WAVE96_COMPACT_WY_LAYERS` | `(3, 9)` | `wave96_quantum_speedrun_gpt.py` | `2` of `12` layers applying non-commutative Compact-WY unitaries (`51.43%` MFU; `4`-layer `(2, 5, 8, 10)` ablation `48.40%`) |
| `WAVE96_BORN_POVM_POWER` | `2` | `wave96_born_povm_readout.py` | Born overlap exponent $p = 2$ ($|\langle v|\psi\rangle|^4$, eliminating $1/d_c$ floor bottleneck) |
| `WAVE96_BORN_POVM_FLOOR` | `1.0e-12` | `wave96_born_povm_readout.py` | Strictly positive Born stability floor (`1e-12 == POVM_EPS`; prevents `1e-4` floor-collapse of `povm_theta` at `d_c=512`) |
| `WAVE96_BORN_POVM_CHUNK_TOKENS` | `4096` | `wave96_born_povm_readout.py` | Tensor-Core-saturated chunk length for Rule-9 single-pass `50,304`-col CE |
| `WAVE96_V75_WINDOW_SIZE` | `256` | `wave96_quantum_speedrun_gpt.py` | `3:1` hybrid `[256, 256, 256, G]` sliding window width |
| `WAVE96_V75_VE_BANKS` | `3` | `wave96_quantum_speedrun_gpt.py` | `v75` symmetric `3`-bank `128`-aligned `int8` Value Embeddings (`{0,1,2,L-3,L-2,L-1}`) |
| `WAVE96_V75_VE_PHASES` | `128` | `wave96_quantum_blocks.py` | `128`-aligned `int8` $S^1$ phase dim per VE bank |
| `WAVE96_V75_PROGRESSIVE_SEQS` | `(512, 1024, 2048)` | `wave96_quantum_speedrun_gpt.py` | Discrete 3-stage `T` curriculum (`1` compile per stage boundary) |
| `WAVE96_PSI0_HIGHWAY_THETA_INIT` | `0.08` | `wave96_quantum_blocks.py` | Initial `Wave96Psi0Highway` geodesic angle (`max_theta = 0.25`) |
| `WAVE96_BD_SURPRISE_CAP` | `6.0` | `wave96_quantum_speedrun_gpt.py` | Maximum per-token AR surprise cap preventing unguessable-noise oversampling |
| `WAVE96_BD_SURPRISE_FLOOR` | `0.15` | `wave96_quantum_speedrun_gpt.py` | Minimum uniform probability floor mixed with normalized surprise |
| `WAVE96_BD_HARD_BLOCK_RATIO` | `0.375` | `wave96_quantum_speedrun_gpt.py` | Top `37.5%` hardest blocks packed into `z_t` (`1.375xL` canvas in `[1.25xL, 1.50xL]`) |
| `WAVE96_BD_T_BAND_MIN` | `0.35` | `wave96_sparse_bd_helpers.py` | Lower bound of middle-band noise sampling interval `[0.35, 0.75]` |
| `WAVE96_BD_T_BAND_MAX` | `0.75` | `wave96_sparse_bd_helpers.py` | Upper bound of middle-band noise sampling interval `[0.35, 0.75]` |
| `WAVE96_BD_T_LOGIT_STD` | `0.80` | `wave96_sparse_bd_helpers.py` | Spread of algebraic logit-normal sampler over `[0.35, 0.75]` |
| `WAVE96_BD_T_MIDDLE_MIX` | `0.80` | `wave96_sparse_bd_helpers.py` | Mixture weight (`~89%` in `[0.35, 0.75]` + `20%` `[0.05, 0.95]` tail for `t=0.90` generalization) |
| `SPARSE_BD_SLOT_LOAD_WIDTH` | `32` | `wave96_sparse_bd_attn_custom_op.py` | Vectorized Triton slot-index tile width (`SPARSE_BD_MODE_SPARSE_JOINT = 4`) |
| `WAVE96_MFU_TARGET_5060TI` | `0.50` | `bench_wave96_mfu.py` | Mandatory `>= 50%` BF16 MFU gate for every M1/M2 step |
| `WAVE96_OPT_FRAC_MAX` | `0.05` | `bench_wave96_mfu.py` | Maximum allowed optimizer overhead fraction (`<= 5%` of step time) |
| `WAVE96_V75_MAX_VRAM_MIB` | `14848.0` | `bench_wave96_mfu.py` | `14.5 GiB` peak VRAM budget ceiling on `RTX 5060 Ti 16 GB` (`T=2048` `mb=2` uses `7,185 MiB`, `mb=4` uses `11,491 MiB`) |
| `WAVE96_PROG_SEQ_LENS` | `(512, 1024, 2048)` | `wave96_speedrun_adapter.py` | Discrete 3-stage `v75` progressive context lengths |
| `WAVE96_PROG_TOKEN_FRACS` | `(0.20, 0.65, 1.00)` | `wave96_speedrun_adapter.py` | Token-fraction boundaries for progressive context stages (`512 -> 1024 -> 2048`) |
| `WAVE96_PROG_MICRO_BATCHES` | `{512: 16, 1024: 8, 2048: 2}` | `wave96_speedrun_adapter.py` | Per-stage micro-batches (`2048: 2` gives `7,185 MiB` VRAM, `56.61%` MFU, `15,459.5 tok/s`) |
| `WAVE96_ADAPTER_MUON_LR` / `PHASE_LR` / `HEAD_LR` | `0.03` / `0.08` / `0.008` | `wave96_speedrun_adapter.py` | Wave 96 `Wave96SpeedrunAdapter` base optimizer LRs (`POVM=0.02`, `SCALAR=0.02`, `WARMUP=25`, `COOLDOWN=0.35`, `CLIP=1.0`) |
| `WAVE96_SPEEDRUN_SAVE_EVERY_STEPS` | `250` | `run_wave96_speedrun.py` | Atomic rolling checkpoint cadence (`~16.38M` tokens per save at `B = 65,536`) |
| `WAVE96_RARE_BPE_ID_MIN` / `BOS_TOKEN_ID` / `H5_GAIN_TARGET_NATS` | `15000` / `50256` / `1.50` | `wave96_repetition_diagnostic.py` | Deterministic tail-BPE rare token threshold (`!= 50256`) and `H5` empirical copying gain floor (`+1.50` nats) |
| `EVAL_W96_DEFAULT_BATCH_SIZE` / `SYNTH_LEN` | `16` / `64` | `eval_wave96_diagnostics.py` | Official M4 checkpoint diagnostic runner microbatch / smoke defaults |

---

## 4. Testing & Verification Gates

Every milestone (`M1`–`M4`) and E2E sign-off must pass the following exact CLI gates:

1. **Stepwise MFU, Graph-Break, & Quantum-Fidelity Gate (`bench_wave96_mfu.py`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/bench_wave96_mfu.py \
     --stage all --seq-len 1024 --batch-tokens 65536 --micro-batch-size 8 \
     --mfu-target 0.50 --json-out .cache/w96_mfu_gate.json
   ```
   Verifies `measured_mfu >= 0.50`, `graph_breaks == 0` (`torch._dynamo.explain`), `opt_frac <= 0.05`, `0` `complex64`, `0` forbidden ops via `StrictQuantumDispatchMode`, `U(1)` equivariance `< 1e-3` (`bf16`) / `< 1e-6` (`fp32`), $\mathrm{Tr}(\rho_A^2) < 1.0 - 1e-4$ & $S(\rho_A) > 0.05$, and Compact-WY $U_1 U_2 \neq U_2 U_1$.

2. **Unit & End-to-End Verification Suites (`pytest`)**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v \
     /home/festivity/agy/QuantumDLBlocks/tests/test_wave96_quantum_restoration_unit.py \
     /home/festivity/agy/QuantumDLBlocks/tests/test_wave96_quantum_restoration_e2e.py
   ```
   Required coverage:
   - `Wave96BornGatedComplexMLP`: exact $U(1)$ equivariance (`fp32 < 1e-6`, `bf16 < 1e-3`), `0` `relu`.
   - `Wave96BipartiteMatrixEntangler`: `(U_A ⊗ U_B)Ψ = U_A Ψ U_B^T` parity vs explicit Kronecker `d^2 x d^2` operator (`< 1e-5` `fp32`), PSWAP unitarity, McWeeny idempotency improvement, eval-only $\rho_A = \Psi\Psi^\dagger$ purity `< 1.0` & non-zero entropy, `0` training penalty.
   - `Wave96BornPOVMReadout`: `50,304`-padded masking equivalence to `50,257`-sliced probabilities (`< 1e-5` `fp32`), finite-difference / autograd gradient parity (`bwd/fwd` single-pass), `0` `exp`/`tanh`/`softmax`/`relu` under `StrictQuantumDispatchMode`, `0` `.item()` syncs in forward/backward, and Born KV-cached decoding (`0` `torch.softmax`).
   - `Wave96ChunkwiseCompactWYHouseholder`: exact parity vs sequential $U_k \cdots U_1$ (`< 1e-5` `fp32`), unitarity $\|Q^\dagger Q - I\|_F / \sqrt{d_h} < 1e-5$, non-commutativity $U_1 U_2 \neq U_2 U_1$, and `<BOS>` mid-chunk doc isolation.
   - `Wave96KroneckerInt8ReadIn`: `INT8_DELTA == 0.0` reload parity and strict zero-data-peek Step-0 spy.
   - `Wave96SparseBDAttn` & `forward_sparse_joint_bd`: `0` future-block or intra-block clean `x_0` leakage (perturbing `x_0` tokens inside or after selected hard block changes noisy `z_t` output by `0.0`), `ComplexRoPE` original-position alignment (`1.25xL–1.5xL`), detached surprise gradients (`0` grad wrt `loss_ar_tok`), middle-band `t in [0.35, 0.75]` bounds, and `block_size = 16, 32` smoke tests.
   - `Wave96RepetitionDiagnostic`: deterministic `<BOS>`-scoped 1st-vs-2nd+ occurrence counting and rare/entity classification on synthetic & Shard-0 slices.

3. **Static AST, Rule-9 Autograd, Compliance, Plan, & Frozen-Hash Gates**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/layers/wave96_quantum_blocks.py \
     src/qdlblocks/layers/wave96_born_povm_readout.py \
     src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py \
     src/qdlblocks/models/wave96_quantum_speedrun_gpt.py \
     src/qdlblocks/optim/wave96_optimizers.py \
     src/qdlblocks/benchmarks/wave96_repetition_diagnostic.py \
     scripts/bench_wave96_mfu.py scripts/run_wave96_speedrun.py \
     scripts/run_wave96_bd_shootout.py scripts/eval_wave96_diagnostics.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/custom_autograd_efficiency_linter.py \
     --paths src/qdlblocks/layers/wave96_born_povm_readout.py src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
     --files src/qdlblocks/layers/wave96_quantum_blocks.py src/qdlblocks/layers/wave96_born_povm_readout.py \
     src/qdlblocks/models/wave96_quantum_speedrun_gpt.py --json-out .cache/w96_compliance.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
     --plan 116 --stage all --json-out .cache/verify_plan116.json
   ```

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- **Verification & Compliance**:
  - `scripts/verify_plan.py --plan 116 --stage all --json-out .cache/verify_plan116.json`
  - `scripts/ast_signature_and_length_linter.py --strict ...`
  - `scripts/custom_autograd_efficiency_linter.py --paths ...`
  - `scripts/verify_agent_compliance.py --files ...`
- **Monitoring, Projection, & Reporting**:
  - `scripts/monitor_colab_runs.py --once` (confirm `0` active Colab sessions & check telemetry snapshot)
  - `scripts/project_8xh100_speedrun.py` (calibrated `8×H100` projection strictly labeled `projected_8xh100`)
  - `scripts/sync_waves_to_webui.py --trigger-reload` & `scripts/wave_report.py`

### 5.2 `Build-Before-Launch` Scripts (Required in `scripts/` Before Overnight Runs)
1. **`scripts/bench_wave96_mfu.py`**:
   - Runs stepwise MFU (`>= 50%` BF16 MFU), `torch._dynamo.explain` (`0` graph breaks), optimizer overhead (`<= 5%`), `StrictQuantumDispatchMode`, and H2a–H2d programmatic quantum-fidelity checks before any long training run.
   - CLI: `.venv/bin/python scripts/bench_wave96_mfu.py --stage all --seq-len 1024 --batch-tokens 65536 --json-out .cache/w96_mfu_gate.json`
2. **`scripts/run_wave96_speedrun.py`**:
   - `SpeedrunHarness`-integrated AR speedrun runner supporting M1 sanity runs, M2 `v75` ablations (`T = 512 -> 1024 -> 2048` progressive context, `3:1` `[256,256,256,G]`, `3`-bank VE, U-Net skips, `Psi_0` highway, `12L d_c=512` vs `K=3` looped), rolling checkpoint save/resume (`--resume-from`), `Rep64K` screening, and Official `10.49M` Shard-0 validation.
   - CLI: `.venv/bin/python scripts/run_wave96_speedrun.py --variant w96_v75_12l --target-tokens 131072000 --resume`
3. **`scripts/run_wave96_bd_shootout.py`**:
   - Fair high-token (`65M–150M+`) Smart Block-Diffusion shootout runner executing `Pure 1xL AR`, `DiffusionGemma AR -> Stage-2 Joint AR+BD`, and `From-scratch / Interleaved Sparse Hard-Block Joint AR+BD` (`block_size = 32` vs `16`) with rolling checkpoints, logging both matched-token and matched-wall-clock metrics, `t = 0.90` denoising NLL, and `s = 8` KV-cached parallel decoding speed/samples.
   - CLI: `.venv/bin/python scripts/run_wave96_bd_shootout.py --arms all --tokens-per-arm 65536000 --block-sizes 16,32`
4. **`scripts/eval_wave96_diagnostics.py`**:
   - Eval-only CLI running Official `10.49M` AR Val CE, deterministic Shard-0 rare/entity/acronym repetition diagnostic (`wave96_repetition_diagnostic.py`), uniform `t = 0.90` denoising NLL, `s = 8` KV-cached parallel decoding throughput/samples, and eval-only $\rho_A$ purity/entropy audit on saved checkpoints.
   - CLI: `.venv/bin/python scripts/eval_wave96_diagnostics.py --checkpoint .cache/w96_ar_best.pt --full-shard0 --json-out .cache/w96_diag.json`

### 5.3 `Nice-to-Have` Candidate Scripts (Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/quantum_fidelity_and_op_purity_gate.py`**:
   - Unified cross-wave auditor running $U(1)$ phase equivariance, bipartite $\rho_A = \Psi\Psi^\dagger$ purity/von Neumann entropy, Compact-WY non-commutativity, `INT8_DELTA == 0.0`, `StrictQuantumDispatchMode`, and `0`-`complex64` assertions on any Wave 91–96 model or checkpoint in `< 15s`.
   - Proposed CLI: `.venv/bin/python scripts/quantum_fidelity_and_op_purity_gate.py --checkpoint .cache/w96_ar_best.pt --json-out .cache/w96_fidelity_gate.json`
2. **`scripts/bd_surprise_canvas_efficiency_profiler.py`**:
   - Profiles detached AR-surprise distributions (`capped` vs `reducible`), top-$K$ hard-block selection stability, sparse canvas utilization (`1.25xL–1.50xL`), and `block_size` (`16` vs `32`) MFU/step-ms tradeoffs prior to multi-hour Block-Diffusion shootouts.
   - Proposed CLI: `.venv/bin/python scripts/bd_surprise_canvas_efficiency_profiler.py --ratios 0.25,0.375,0.50 --block-sizes 16,32`
3. **`scripts/shard0_rare_entity_repetition_bench.py`**:
   - Cross-wave comparative CLI evaluating the deterministic Official `FineWeb` Shard-0 rare/tail-BPE & capitalized/acronym 1st-occurrence vs. 2nd+-occurrence NLL diagnostic side-by-side across Wave 95, Wave 96, and `CompiledLeaderboardClassicalGPT` checkpoints.
   - Proposed CLI: `.venv/bin/python scripts/shard0_rare_entity_repetition_bench.py --checkpoints ckpt_a.pt,ckpt_b.pt --json-out .cache/rep_bench.json`

---

## 6. Experiment Outcomes, Verified M1–M4 Tables, & Post-Mortem Notes

All Milestone M1–M4 experiments and full `10,485,760`-token Official `FineWeb` Shard-0 diagnostics ran locally on `NVIDIA GeForce RTX 5060 Ti` (`16 GiB`) and are recorded in `docs/SESSION_WRAPUP_WAVE96_QUANTUM_RESTORATION_AND_SHOOTOUT.md`.

### 6.1 Honest `H1`–`H6` Scorecard
| Hypothesis | Outcome | Verified Measurement |
| :--- | :---: | :--- |
| **`H1` (`>= 50%` BF16 MFU, `0` breaks, `<= 5%` opt)** | **PASS** | Unlooped `12L`: **`51.32%` MFU** (`15,714.1 tok/s`, `3.09%` opt, `0` breaks); Looped `K=3`: **`50.46%` MFU** (`16,214.4 tok/s`, `1.42%` opt, `0` breaks); `v75` `T=2048`: **`56.50%–56.59%` MFU**; Sparse BD: **`50.27%–50.34%` MFU**. |
| **`H2a`–`H2d` (Quantum Fidelity & Purity)** | **PARTIAL / PASS** | `bipartite_mean_purity_a = 0.2761`, `entropy_a = 1.4890` (`0.1251–0.1291` / `2.2519–2.2710` after training); `compact_wy_noncommutativity = 1.5648`; `int8_delta = 0.0`; `0` forbidden ops; `u1_equivariance_err_fp32 = 3.58e-7` (`PASS`), `u1_equivariance_err_bf16 = 0.005219` (BF16 ULP rounding `> 1e-3`). |
| **`H3` (`v75` AR Scaling Push vs Wave 95 `3.9949`)** | **MISS (Scaling +0.347 nats observed)** | Improved monotonically `10.6561 -> 5.4436 (16.38M) -> 4.7197 (65.54M) -> 4.3726 Official 10.49M Val CE (131.07M, 28.95% Top-1)`, but did not surpass Wave 95's `3.9949` (`<= 3.85` / `< 3.50` targets) due to `~1.57×` lower throughput (`15,627` vs `24,637 tok/s`) and `p=2` Born POVM optimization gap (`+0.72` nats at `65.54M`). |
| **`H4a`–`H4c` (Fair Sparse Smart BD Shootout)** | **MIXED (Speed & Denoising PASS, AR Diff Narrow)** | `stage2_sparse_bd_b16 @ 131M` achieved **`4.7392`** AR (`+0.0196` vs `65M` seed `<= +0.05`, `+0.3666` vs `131M` AR), **`7.0216`** `t=0.90` denoising (`-3.1886` nats vs AR's `10.2101`), **`1.373×–1.442×`** KV decode speedup (`2.697×–2.757×` at `B=32`); in `16.38M` ablation `smart_bd` (`4.7755` AR / `7.2879` `t=0.90`) did not beat `uniform_bd` (`4.7727` AR / `6.7164` `t=0.90`). |
| **`H5` (Shard-0 Rare/Entity Repetition `>= +1.50` nats)** | **PASS on AR & Stage-2** | **Wave 95**: `+3.3934`; **Wave 96 `65.54M` AR**: `+2.2211`; **Wave 96 `131.07M` AR**: **`+2.7458`**; **Wave 96 Stage-2 BD `B=16`**: **`+2.0157`**; Interleaved from-scratch BD `B=16`/`B=32`: `+0.7732`/`+0.7118` (`H5=False`). |
| **`H6` (`<= 1,000` SLOC, `<= 8` args, `0` skipped, `33/33` frozen)** | **PASS** | `--strict` AST `PASS` across all Wave 96 `.py` files, Rule-9 `PASS`, `33/33` frozen legacy intact, `0` skipped/`0` failed across all Wave 96 tests. |

### 6.2 Challenger M3 Disclosure: Half-Key Shift in `sparse_joint` Stage-2 Handoff
Independent Challenger M3 audit (`teamwork_challenger_m3/handoff.md`) verified that `_apply_causal_half_key_shift` runs on global (`window_size=0`) layers during `pure_ar` (`Wave96QuantumBlock.forward`), whereas it is skipped in `sparse_joint` BD mode (`Wave96BlockDiffusion.forward_sparse_joint`). This architectural mismatch causes an immediate **`+0.4795` nat** Step-0 CE jump at Stage-2 handoff from `w96_m2_v75_12l_65m_ckpt.pt` (`-0.0100` nats post-adaptation difference after 1,000 steps of Stage-2 adaptation). Any future Stage-2 BD follow-up should either align the global-layer half-key shift across `pure_ar` and `sparse_joint` or mask shift strictly to AR-clean tokens.
