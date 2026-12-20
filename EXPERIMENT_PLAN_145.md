# EXPERIMENT_PLAN_145 — Wave 126 Phase-2 Paired `500M` Validation (`qt3_mlp` + Cooldown MTP Skip + Direct Real `8xVE` + `Bi 524K×256 + Tri 262K×128`)

## 1. Context & Phase-1 Evidence
Wave 125 (`W125-B1poly-Flagship`) established a new all-time pure-quantum record of **`3.240616` Official `10.49M` `carry_kv_wy`** (`3.277051` uncarried `baseline`) in `7.68h` (`2.07 EF`) on Colab `V5E1`.

Wave 126 Phase-1 profiling ([`.cache/diagnostics/w126_phase1_profile.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w126_phase1_profile.json)) identified three high-leverage speed & capacity upgrades on `V5E1`:
1. **Native Zero-Dependency INT8 `qt3_mlp`** ([`wave126_int8_qt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave126_int8_qt.py)): Cuts `2_mlp_6144r` by **`-32.3%`** (`7.45 -> 5.04 µs/tok`) at `T=2048` (`+8.59%` full-step `tok/s`, `37,030 -> 40,213`), `0.00 GB` HBM overhead, Gate G4 PASS, and Step-2 `cos(dW) = 0.99961 / 0.99947`.
2. **Exact Cooldown MTP Skip (`4b0_mtp_t2_loss` = `1.60 µs/tok`)**: Pre-flight audit of `compute_train_only_t2_root_mtp_loss_jax` ([`wave110_unet_mtp_and_emeans.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave110_unet_mtp_and_emeans.py)) confirmed it applies a separate complex unitary `mtp_unitary(xc)` before the `8,224`-way root scan (so `xc @ w_root.T` cannot be reused exactly). Instead, statically setting `enable_mtp = False` at `tau >= 0.35` coincides identically with the `T=1024 -> T=2048` curriculum + `0.65` linear cooldown transition (`0` extra XLA compiles, full **`-1.60 µs/tok`** saved across the entire `65%` cooldown).
3. **Direct Real `O(1024, 128)` `8×VE` Lift (`4b1_readin_bigram_ve` = `1.58–1.88 µs/tok`)**: Replaces each VE bank's redundant rank-`128` chain `complex(64c -> 1024c)` + `ve_proj_real(2048 -> 1024)` with a single unconstrained real Stiefel lift `ve_banks.{i}.lift_proj_real` (`1024 × 128`), eliminating `40` GEMMs/microbatch and `16.8M` redundant dense params.
4. **Zero-FLOP Sparse Capacity (`S2 + S3`)**: Scaling bigrams to `524K × 256` and adding `<BOS>`-isolated `TrigramPhaseLift 262K × 128` fits in `~6.1 GB` HBM (`~10 GB` headroom left on `V5E1`) at `~1%` throughput cost.

**Hardware Constraint:** Leave GCP `v6e-1` (`instance-20261219-220851`) `TERMINATED` (treated as unreliable). Execute Wave 126 Phase-2 strictly on **one Colab `V5E1` session**, stopping immediately upon completion (`0` idle CU).

---

## 2. Hypotheses & Decision Gates
- **H1 (`W126-QT3-Fast`, Arm 1, `500M`):** `qt3_mlp` (MLP-only INT8, BF16 QKV/O) + cooldown MTP skip (`tau >= 0.35`) + direct real `8×VE` achieves **`>= 42,500 tok/s`** at `T=2048` (`~+15%` over `W125`'s `37,030`) and survives full `0.65` linear cooldown with zero late-cooldown quantization drift, certifying **`<= 3.365` Official `10.49M` `carry_kv_wy`** (beating `W124-B2-Full`'s `3.3750`), `0` NaN skips, and `INT8_DELTA == 0.0`.
  - *Fallback:* If `dW` INT8 quantization introduces late-cooldown floor (`> 3.375`), switch flagship to `qt2_mlp` (BF16 `dW`) or BF16-last-15%.
- **H2 (`W126-QT3-Sparse`, Arm 2, `500M`):** Clean 1-variable upgrade to `Bi 524K×256 + <BOS>-isolated Tri 262K×128` improves Official `10.49M` `carry_kv_wy` by **`>= 10–18` mnats** over Arm 1 at `~1%` throughput cost (`~6.1 GB` HBM), enabling a **sub-5.3h `< 3.280` flagship** on `V5E1` at `~720M–800M` tokens.

---

## 3. Planned Code Changes & Top-of-File Constants (Rule 6 & Rule 7)
All Wave 125 files remain **FROZEN**. New flag-free Wave 126 modules:
1. [`src/qdlblocks_jax/wave126_fast_sparse_model.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave126_fast_sparse_model.py):
   - `WAVE126_DEFAULT_MLP_QT_MODE = "qt3_all_int8"`
   - `WAVE126_DEFAULT_MTP_SKIP_TAU = 0.35` (exact `0.65` cooldown / `T=2048` transition)
   - `WAVE126_TRIGRAM_HASH_P1 = 26544357`, `P2 = 31337`, `P3 = 19391`
   - `WAVE126_TRIGRAM_LAMBDA_INIT = 0.08`, `WAVE126_DEFAULT_TRIGRAM_PHASES = 128`
   - `real_ve_direct = True`: `ve_banks.*.lift_proj_real` (`1024 × 128`, routed to `real_unitary` Stiefel Muon).
2. [`scripts/run_wave126_phase2.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave126_phase2.py):
   - `WAVE126_DEFAULT_MTP_WEIGHT = 0.20`, `WAVE126_DEFAULT_EMEANS_REFRESH_TAU = 0.25`, `WAVE126_DEFAULT_WY_CHUNK_SIZE = 64` (locked `d_wy_h = 64`).
   - Static `enable_mtp = prog < mtp_skip_tau` inside `bkt_key` so XLA dead-code-eliminates `4b0_mtp` during `tau >= 0.35`.
3. [`src/qdlblocks/models/wave126_cuda_quantum_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/wave126_cuda_quantum_gpt.py) & [`scripts/eval_wave126_cuda.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/eval_wave126_cuda.py):
   - Exact PyTorch CUDA mirror with `<BOS>`-isolated Trigram carry (`prev_tok_last2, prev_doc_last2`), direct real `8×VE`, Official `10.49M` (`carry_kv_wy / continuous` + `baseline`), `Rep64K`, and `INT8_DELTA == 0.0` across `fat_readin + bigram_readin + trigram_readin + 8×VE`.

---

## 4. Verification & Testing Plan
1. **Local Pytest & Compliance:** Run `pytest tests/test_wave126_fast_sparse_model.py`, `scripts/ast_signature_and_length_linter.py`, and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `0` violations).
2. **Colab `V5E1` Sequential Paired Launch (`tpu_w126_slot1`, `~6.7h` total, `10` FineWeb shards):**
   - Arm 1 (`w126_qt3_fast_500m`): `500M` tokens, `qt3_all_int8`, `mtp_skip_tau=0.35`, `real_ve_direct=True`, `bi=262144x256`, `tri=0`.
   - Arm 2 (`w126_qt3_sparse_500m`): `500M` tokens, `qt3_all_int8`, `mtp_skip_tau=0.35`, `real_ve_direct=True`, `bi=524288x256`, `tri=262144x128`.
   - Auto-download checkpoints/JSONs and stop `tpu_w126_slot1` immediately (`0` idle CU).
3. **Local RTX 5060 Ti Certification:** Run `scripts/eval_wave126_cuda.py` in BOTH `carry_kv_wy / continuous` and `baseline` modes on both checkpoints (`Official 10.49M`, `Rep64K`, `INT8_DELTA == 0.0`), then compute the exact `< 3.280` flagship token budget.

---

## 5. Operational Tooling & Script Opportunities
- **Existing Scripts Used:** `scripts/provision_tpu_with_fallback.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/monitor_colab_runs.py`.
- **`Build-Before-Launch` Scripts:** `scripts/run_wave126_phase2.py`, `scripts/eval_wave126_cuda.py`, `tests/test_wave126_fast_sparse_model.py`.
- **`Nice-to-Have` Scripts (Logged for User):**
  1. `scripts/certify_and_register_wave.py`: Single-command post-harvest wrapper that runs both `carry_kv_wy` and `baseline` Official `10.49M` CUDA evals and appends the certified JSON into the WebUI leaderboard DB automatically.
  2. `scripts/project_wave126_flagship_budget.py`: Fits the paired `W125` + `W126` 500M/1B curve to output the exact token count and projected `V5E1` hours for `< 3.280` with `10–15` mnats safety margin.
