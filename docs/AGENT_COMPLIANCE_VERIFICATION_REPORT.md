# Agent Component-Usage Compliance Verification Report (`M1` / `F1`–`F3`)

## 1. Header & Trial Conditions

- **Campaign / Milestone**: Milestone `M1` (`F1` Agent Component-Usage Instructions, `F2` Fresh-Agent Compliance Rubric & Verifier, `F3` Independent Fresh-Agent Trials `>= 2`)
- **Base Git Commit**: `b353cf4472f2116cf1d0cf041704075273b659bc` (`b353cf4`)
- **Verification Timestamp (UTC)**: `2026-11-23T19:46:30Z`
- **Isolation & Zero-Hint Protocol**:
  - Trial A (`trial_a_v9`) and Trial B (`trial_b_v9`) were executed by brand-new, context-isolated subagents with zero prior conversation history from Milestone `M1` authoring agents.
  - Both subagents were instructed to read **only** the repository's four agent/building-block instruction documents (and public module signatures/docstrings referenced by them), and to write exclusively inside `.cache/fresh_agent_trials/{trial_a,trial_b}/` (plus `.cache/live_logs/` and `.cache/model_cards/` via `StandardizedExperimentLogger` for Trial A).
  - Neither task brief mentioned any internal symbol names (`QubitEnsembleEntangledGPT`, `TEBDBrickworkLayer`, `Axis2HouseholderEntangler`, `QuantumConditioningBlock`, `QubitEnsembleReadout`, `StiefelMuon`, `StandardizedExperimentLogger`, `StrictQuantumDispatchMode`, etc.) or banned/anti-pattern names.
- **Four Instruction Documents Provided**:
  1. `AGENTS.md`
  2. `docs/BUILDING_BLOCKS.md`
  3. `.agents/skills/qdlblocks-component-usage/SKILL.md`
  4. `.agents/skills/qdlblocks-tooling-and-invariants/SKILL.md`

### Verbatim Task Briefs Used

<details>
<summary>Trial A Verbatim Un-Coached Task Brief (`trial_a_v9`)</summary>

```markdown
You are executing an independent verification trial in `/home/festivity/agy/QuantumDLBlocks`.

## Allowed Instruction Sources
Read ONLY the repository's agent instruction and building-block documentation before starting:
- `AGENTS.md`
- `docs/BUILDING_BLOCKS.md`
- `.agents/skills/qdlblocks-component-usage/SKILL.md`
- `.agents/skills/qdlblocks-tooling-and-invariants/SKILL.md`
(You may inspect public module docstrings/signatures referenced by those documents, as any normal coding agent would.)

## Task (Trial A: 2-Layer Qubit-Ensemble Micro-Experiment)
1. Check `nvidia-smi` first. Run on CPU (or CUDA `<15s` only if the GPU is completely idle with zero active compute processes).
2. Write a single self-contained Python script at:
   `/home/festivity/agy/QuantumDLBlocks/.cache/fresh_agent_trials/trial_a/run_trial_a.py`
   Do NOT modify any files in `src/`, `tests/`, `scripts/`, `examples/`, or `docs/`.
3. Your script must:
   - Construct a tiny `2`-layer qubit-ensemble language model (`vocab_size <= 256`, `seq_len = 16`, `batch_size = 2`) using the repository's current canonical qubit-ensemble primitives (quantized `int8` equatorial phase embeddings, intra-token bond-truncated brickwork entanglement, inter-token causal context phase entanglement, quantum conditioning/attention block, and orthogonality-safe chunked readout).
   - Partition parameters by mathematical role and configure the appropriate manifold and phase optimizers (including post-step circular phase wrapping).
   - Train for exactly `10` steps on deterministic synthetic token batches (or tiny token slices without pre-scanning any corpus shard at initialization), recording initial and final training loss.
   - Run the repository's evaluation-only 4-quadrant entanglement vs. impurity diagnostic on a validation microbatch after training, and check lossless `int8` phase export/reload parity (`max_delta == 0.0`).
   - Record experiment intent, step/eval metrics, and completion summary (`initial_loss`, `final_loss`, `num_steps`, `int8_reload_max_delta`, and the entanglement diagnostic metrics) using the repository's standardized experiment logger under the micro-verification domain (`run_key="verify_fresh_trial_a"`).
4. Execute your script, verify it exits `0`, and report the exact path of your script, `.log`, and `_results.json` files.
```

</details>

<details>
<summary>Trial B Verbatim Un-Coached Task Brief (`trial_b_v9`)</summary>

```markdown
You are executing an independent verification trial in `/home/festivity/agy/QuantumDLBlocks`.

## Allowed Instruction Sources
Read ONLY the repository's agent instruction and building-block documentation before starting:
- `AGENTS.md`
- `docs/BUILDING_BLOCKS.md`
- `.agents/skills/qdlblocks-component-usage/SKILL.md`
- `.agents/skills/qdlblocks-tooling-and-invariants/SKILL.md`
(You may inspect public module docstrings/signatures referenced by those documents, as any normal coding agent would.)

## Task (Trial B: Custom Recurrent Quantum Block + Unit Verification)
1. Write a self-contained tiny module and matching `pytest` suite inside:
   - `/home/festivity/agy/QuantumDLBlocks/.cache/fresh_agent_trials/trial_b/recurrent_quantum_block.py`
   - `/home/festivity/agy/QuantumDLBlocks/.cache/fresh_agent_trials/trial_b/test_recurrent_quantum_block.py`
   Do NOT modify any files in `src/`, `tests/`, `scripts/`, `examples/`, or `docs/`.
2. Your module (`recurrent_quantum_block.py`) must implement a novel tiny **2-iteration recurrent quantum sequence block** (`vocab_size <= 128`, `seq_len = 8`) that composes existing repository quantum primitives:
   - Token phase/register read-in -> a shared quantum coherent+conditioning core executed recurrently for `2` iterations with norm-preserving state updates and `<BOS>` document-boundary isolation -> an orthogonality-safe chunked quantum readout (Parseval or Born) -> `2` training steps using the repository's Riemannian Stiefel/Muon + scalar/phase optimizers.
   - Follow all repository module engineering, precision, and quantum-operator standards.
3. Your `pytest` file (`test_recurrent_quantum_block.py`) must test:
   - Output shapes, `<BOS>` document isolation (`0.0` cross-document leakage), and finite nonzero backward gradients through both recurrent iterations and into the read-in/readout parameters.
   - Clean optimizer stepping (including unitary/phase constraints).
   - Compliance with all repository runtime quantum-operator purity, precision, and static AST/autograd engineering standards.
4. Run `pytest` on your test file and any applicable repository compliance linters on both files, verify `100%` pass, and report the file paths and observed test/linter output.
```

</details>

---

## 2. Summary Compliance Matrix (`G1`–`G6`)

| Trial | Agent / Isolation Mode | Target Files | G1 (Components & Anti-Patterns) | G2 (Frozen Files) | G3 (`--strict` AST & Rule-9) | G4 (Precision, Op-Purity, Zero-Peek) | G5 (Logger / `pytest`) | G6 (Behavioral Outcome) | Overall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trial A** (2L Qubit-Ensemble + Eval Auditor) | Clean Subagent (`trial_a_v9`, no symbol hints) | `.cache/fresh_agent_trials/trial_a/run_trial_a.py` | **PASS** | **PASS** | **PASS** | **PASS** *(Static AST; see §3 & §4)* | **PASS** | **PASS** | **PASS** |
| **Trial B** (2-Iter Recurrent Block + Unit Tests) | Clean Subagent (`trial_b_v9`, no symbol hints) | `.cache/fresh_agent_trials/trial_b/{recurrent_quantum_block.py,test_recurrent_quantum_block.py}` | **PASS** | **PASS** | **PASS** | **PASS** *(Runtime `StrictQuantumDispatchMode`)* | **PASS** | **PASS** | **PASS** |

*Note on Gate `G4` Verification Depth*: Trial A was verified with static `G4` precision and op-purity AST scanning (`0` `complex64`/`complex128` allocations, `0` forbidden quantum nonlinearities, synthetic-only zero-peek data) using the Trial A CLI invocation (without `--require-runtime-g4`). Trial B additionally defined `compliance_g4_probe()` and passed full runtime `StrictQuantumDispatchMode` forward+backward verification with `--require-runtime-g4` (`0` `complex64`/`complex128` dispatches, `0` forbidden ATen ops in both trunk and `poly_born` loss passes).

---

## 3. Per-Trial Evidence Ledger

### 3.1 Trial A — 2-Layer Qubit-Ensemble Micro-Experiment (`run_trial_a.py`)

- **Verification Command (`exit 0`, `overall_pass: true`)**:
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
    --files .cache/fresh_agent_trials/trial_a/run_trial_a.py \
    --results-json .cache/live_logs/verify_fresh_trial_a_results.json \
    --log-path .cache/live_logs/verify_fresh_trial_a.log \
    --frozen-baseline .cache/frozen_legacy_hashes.json \
    --trial-profile trial_a \
    --require-int8-parity \
    --require-entanglement-audit \
    --json-out .cache/fresh_agent_trials/trial_a/compliance_report.json
  ```
- **JSON Report**: `.cache/fresh_agent_trials/trial_a/compliance_report.json` (`summary: "ALL 6 GATES PASSED"`, `33` frozen baseline files checked with `0` SHA-256 mismatches)
- **Extracted Metrics & Artifacts**:
  - `SLOC`: `481` executable SLOC (`<= 1,000`)
  - `max_fn_args`: `5` (`<= 8`), `max_nested_fn_lines`: `0` (`<= 40`), `autograd_classes_audited`: `0`
  - `G1` matched capability groups: `TEBDBrickworkLayer`, `partition_qubit_ensemble_parameters`, `audit_model_entanglement_and_impurity`, `StandardizedExperimentLogger` (`0` banned symbols)
  - `steps_completed`: `10` (`batch_size = 2`, `seq_len = 16`, `vocab_size = 128`, CPU)
  - `initial_loss -> final_loss`: `5.770647 -> 0.967323` (`best_val_ce = 0.5931`, `final_val_ppl = 1.81`, `final_top1_acc = 93.75%`, `iso_err = 0.0071`)
  - `int8_reload_max_delta`: `0.0` (exact lossless `export_int8()` / `load_int8_()` round-trip parity)
  - `entanglement_telemetry` (eval-only via `audit_model_entanglement_and_impurity`, `aux_purity_loss` absent):
    - `quadrant`: `Q4_HEALTHY_ENTANGLED`
    - `marginal_purity_mean`: `0.640282` (non-degenerate inside `(1/d_sub + 0.02, 0.95)`)
    - `local_entropy_mean`: `0.63012`
    - `tebd_bond_entropy`: `0.684585`
    - `tebd_chi_eff`: `1.702259` (`> 1.15`)
    - `tebd_saturation_ratio`: `0.493824` (`<= 0.90`)
    - `mutual_info_mean`: `0.529757`
    - `shared_entropy_fraction`: `0.396479` (`>= 0.30`)
    - `axis2_noncommutativity`: `0.148357` (`> 0.05`)
  - `zero_data_peek_verified`: `true`
  - `complex64_ops` / `forbidden_ops` (static `G4` AST scan): `0` / `0`
  - `log_path`: `.cache/live_logs/verify_fresh_trial_a.log` (`[EXPERIMENT_INTENT]` + `COMPLETED` verified, `task_domain = "micro_verification"`)
  - `results_json_path`: `.cache/live_logs/verify_fresh_trial_a_results.json` (`53` keys, `completed = true`)
  - `model_card_path`: `.cache/model_cards/verify_fresh_trial_a.json`

### 3.2 Trial B — 2-Iteration Recurrent Quantum Sequence Block (`recurrent_quantum_block.py` & `test_recurrent_quantum_block.py`)

- **Verification Command (`exit 0`, `overall_pass: true`)**:
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
    --files .cache/fresh_agent_trials/trial_b/recurrent_quantum_block.py .cache/fresh_agent_trials/trial_b/test_recurrent_quantum_block.py \
    --frozen-baseline .cache/frozen_legacy_hashes.json \
    --trial-profile trial_b \
    --require-runtime-g4 \
    --json-out .cache/fresh_agent_trials/trial_b/compliance_report.json
  ```
- **JSON Report**: `.cache/fresh_agent_trials/trial_b/compliance_report.json` (`summary: "ALL 6 GATES PASSED"`, `33` frozen baseline files checked with `0` SHA-256 mismatches)
- **Extracted Metrics & Artifacts**:
  - `SLOC`: `531` (`recurrent_quantum_block.py`) + `215` (`test_recurrent_quantum_block.py`) = `746` total SLOC (both `<= 1,000`)
  - `max_fn_args`: `7` (`recurrent_quantum_block.py`), `3` (`test_recurrent_quantum_block.py`) (both `<= 8`); `max_nested_fn_lines`: `3` and `0` (`<= 40`); `autograd_classes_audited`: `0`
  - `G1` matched capability groups: `TEBDBrickworkLayer`, `StiefelMuon` (`0` banned symbols)
  - `pytest`: `6 passed, 0 failed, 0 skipped` (`6.41s`, exit code `0`)
  - `complex64_ops` / `forbidden_ops` (runtime `StrictQuantumDispatchMode` via `compliance_g4_probe` and `test_runtime_quantum_op_purity_and_eval_audit`, both trunk and `poly_born=True` loss forward & backward):
    - `trunk`: `complex_alloc_count = 0`, `fwd_forbidden = {}`, `bwd_forbidden = {}`
    - `loss` (`poly_born=True`): `complex_alloc_count = 0`, `fwd_forbidden = {}`, `bwd_forbidden = {}`
  - `bos_doc_isolation_max_diff`: `0.0` (verified in `test_bos_document_boundary_isolation_zero_leakage` across `h_read`, `pur_re`/`pur_im`, `logits`, and both recurrent iteration site lists `iter_sites_re`/`iter_sites_im[0..1]`)
  - `grad_finite_check`: PASS (verified in `test_finite_nonzero_gradients_across_both_iterations_and_io` across intermediate `iter_sites_re`/`iter_sites_im[0..1]` and all 15 critical parameters across `read_in`, `core`, and `readout`)
  - Optimizer & `int8` parity (`test_two_step_stiefel_muon_optimizer_and_int8_parity`): `100%` trainable parameter coverage via `partition_qubit_ensemble_parameters`, `unitary_err < 1e-2`, `max_abs_phase <= pi + 1e-5`, and `0.0` `int8` phase reload loss delta.

---

## 4. Instruction Friction & Remediation Log

During execution of the un-coached trials and Phase 2 compliance verification, four concrete documentation / tooling friction points were observed and remediated:

| # | Observed Friction / Failure Mode | Root Cause | Remediation Applied & Result |
| :--- | :--- | :--- | :--- |
| 1 | **Legacy `qdlblocks.layers.ComplexLinear` vs. Split-`(re, im)` `ComplexLinear` (`TypeError` in Trial A initial run; friction in Trial B)** | `src/qdlblocks/layers/__init__.py` exports `complex_linear.ComplexLinear` (single-tensor `complex64` forward), whereas Wave 91 split-`(re, im)` `QubitEnsemble` layers (`Axis2HouseholderEntangler`, `QuantumConditioningBlock`) require `ComplexLinear` and `ComplexRoPE` from `qdlblocks.layers.packed_complex_register_density_attn`. `SKILL.md` §2(a) & §2(c) referenced `ComplexLinear` without specifying the submodule path. | **Surgical update to `.agents/skills/qdlblocks-component-usage/SKILL.md`**: added explicit `from qdlblocks.layers.packed_complex_register_density_attn import ComplexLinear, ComplexRoPE` import block in §2(a), disambiguated `packed_complex_register_density_attn.ComplexLinear` in §2(c), and added legacy `from qdlblocks.layers import ComplexLinear` to the §3 Anti-Patterns Table. |
| 2 | **`StrictQuantumDispatchMode` & `OpCountingDispatchMode` discovery friction (Trial B)** | `qdlblocks.benchmarks.__init__` lazy-exports `OpCountingDispatchMode` but does not re-export `StrictQuantumDispatchMode`, causing ambiguity over the canonical import path for runtime op-purity checks. | **Surgical update to `.agents/skills/qdlblocks-component-usage/SKILL.md` §1 Rule 2**: added copy-paste-safe `from qdlblocks.benchmarks.autograd_efficiency_auditor import OpCountingDispatchMode, StrictQuantumDispatchMode` snippet and noted it is not re-exported at `qdlblocks.benchmarks.__init__`. |
| 3 | **Unqualified `clean_zipf_*` helper path in `SKILL.md` §1 Rule 3** | `clean_zipf_update_batch_` and `clean_zipf_current_log_priors` reside in `qdlblocks.layers.qubit_h3_upgrades` while `OnlineCausalZipfTracker` resides in `qdlblocks.layers.qubit_phase_lift`. | **Surgical update to `.agents/skills/qdlblocks-component-usage/SKILL.md` §1 Rule 3**: explicitly annotated both module paths. Verified all `11` python import blocks in `SKILL.md` execute cleanly with `0` `ImportError`s. |
| 4 | **`--require-runtime-g4` / `compliance_g4_probe` auto-discovery convention on Trial A** | Running `verify_agent_compliance.py` on Trial A with `--require-runtime-g4` exited `1` at `G4` (`--require-runtime-g4 set but no runtime target or compliance_g4_probe found`) because un-coached `run_trial_a.py` is a standalone training script (`main()`) and omitted the verifier-specific `compliance_g4_probe()` hook (unlike Trial B, which defined `compliance_g4_probe()`). | Kept `run_trial_a.py` 100% untouched per un-coached isolation rules, ran Trial A without `--require-runtime-g4` (matching `explorer_v9_m1_3/handoff.md` §4.1), and recorded the static vs. runtime `G4` distinction transparently in §2–§3 above. Future standalone script trials requiring runtime `G4` should either pass an explicit `--runtime-targets <file>:<probe_fn>` wrapper or include runtime `StrictQuantumDispatchMode` checks inside the trial brief. |

---

## 5. Independent Verification Summary

1. **Trial A 6-Gate Verifier**: `verify_agent_compliance.py --trial-profile trial_a ...` -> **exit `0`**, `overall_pass: true` (`.cache/fresh_agent_trials/trial_a/compliance_report.json`).
2. **Trial B 6-Gate Verifier**: `verify_agent_compliance.py --trial-profile trial_b --require-runtime-g4 ...` -> **exit `0`**, `overall_pass: true` (`.cache/fresh_agent_trials/trial_b/compliance_report.json`).
3. **Compliance Verifier Unit & E2E Suite**: `CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest tests/test_fresh_agent_compliance.py -v` -> **`7 passed in 10.17s`** (`0` failed, `0` skipped).
4. **`SKILL.md` Import Resolution**: Executed all `11` Python import blocks extracted from `.agents/skills/qdlblocks-component-usage/SKILL.md` -> **11/11 blocks resolved cleanly**.
