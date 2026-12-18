# `TEST_READY.md` — E2E Testing Track Sign-Off

**Campaign**: `QuantumDLBlocks` Standardized Speedrun, Agent Component-Usage Instructions, Looped QLM (Track A), & DiffusionGemma Joint AR + Block-Diffusion QLM (Track B)  
**Test Infrastructure Spec**: [`TEST_INFRA.md`](./TEST_INFRA.md)  
**Source Authority**: `.agents/teamwork/ORIGINAL_REQUEST.md` (`2026-11-23T19:03:39Z`) & `PROJECT.md` Features `F1`–`F14`

---

## Test Runner

Run strictly on CPU (zero skips, `QDL_DATA_DIR` + `:8765` socket guard isolated):

```bash
# Full opaque-box E2E suite (186 collected cases, 0 skips)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v tests/e2e/

# Static AST (--strict) & Rule-9 custom autograd efficiency checks
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/ast_signature_and_length_linter.py --strict tests/e2e/*.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/custom_autograd_efficiency_linter.py --paths tests/e2e/*.py
```

---

## Coverage Summary

- **Total E2E Tests**: **`186` collected cases (`0` skipped)** (`>= 161` required)
  - **Tier 1 (Feature Coverage)**: `74` cases (`5`–`7` per feature across `F1`–`F14`)
  - **Tier 2 (Boundary & Edge)**: `88` cases (`5`–`12` per feature across `F1`–`F14`)
  - **Tier 3 (Cross-Feature Pairwise)**: `16` cases (`P01`–`P16`)
  - **Tier 4 (End-to-End Scenarios)**: `8` cases (`S01`–`S08`)
- **Test Modules**:
  - `tests/e2e/conftest.py` (`518` SLOC): `QDL_DATA_DIR` isolation, `make_port_blocked_env` (`sitecustomize.py` loopback `:8765` socket + `sqlite3` `live_db` guard), synthetic `20240520` FineWeb `.bin` shards, ephemeral `127.0.0.1:0` HTTP WebUI server, tiny CPU config factories, and mock `SpeedrunModelAdapter`.
  - `tests/e2e/test_e2e_m1_m2_tiers.py` (`529` SLOC): `73` cases (`35` T1 + `38` T2) covering `F1`–`F7`.
  - `tests/e2e/test_e2e_m3_m4_tiers.py` (`829` SLOC): `75` cases (`32` T1 + `43` T2 across `66` test functions) covering `F8`–`F13`.
  - `tests/e2e/test_e2e_f14_tiers.py` (`306` SLOC): `14` cases (`7` T1 + `7` T2) covering `F14`.
  - `tests/e2e/test_e2e_tiers3_4_scenarios.py` (`538` SLOC): `24` cases (`16` T3 + `8` T4).
- **Linter & Hygiene Gates**:
  - `ast_signature_and_length_linter.py --strict tests/e2e/*.py`: **`5/5` PASS** (`<= 829` SLOC/file, `<= 7` args/fn, `<= 2` nested SLOC).
  - `custom_autograd_efficiency_linter.py --paths tests/e2e/*.py`: **`0` violations**.
  - Opaque-box compliance: **`0` skips**, **`0` private `_` imports** from `src/` or `scripts/`.

---

## Feature Checklist (`F1`–`F14`)

| Feature | Description | Milestone | T1 | T2 | T3 Pairwise | T4 Scenarios | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **F1** | Agent Component-Usage Instructions (`SKILL.md`, `AGENTS.md`, `BUILDING_BLOCKS.md`) | M1 | 5 | 5 | `P01`, `P16` | `S05` | Covered (`10` + T3/T4) |
| **F2** | 6-Gate Compliance Verifier (`verify_agent_compliance.py`, `StrictQuantumDispatchMode`) | M1 | 5 | 5 | `P01`–`P04` | `S01`, `S05` | Covered (`10` + T3/T4; `1` escalated repo bug) |
| **F3** | Independent Fresh-Agent Trials (`trial_a`, `trial_b`) & Report | M1 | 5 | 5 | `P01` | `S05` | Covered (`10` + T3/T4) |
| **F4** | Standardized Speedrun Harness (`SpeedrunHarness`, Zero-Peek, `Rep64K`) | M2 | 5 | 8 | `P04`–`P08`, `P10`, `P15` | `S01`, `S06`, `S07` | Covered (`13` + T3/T4) |
| **F5** | Empirical `Modded-NanoGPT` Anchor (`ClassicalSpeedrunAdapter`, `HardwareAnchorSpec`) | M2 | 5 | 5 | `P05`, `P09`, `P11` | `S01` | Covered (`10` + T3/T4) |
| **F6** | `1xGPU -> 8xH100` Roofline & Overlap Projector (`project_8xh100_speedrun.py`) | M2 | 5 | 5 | `P06`, `P09`, `P11` | `S01`, `S04` | Covered (`10` + T3/T4) |
| **F7** | Speedrun Suite CLI (`run_speedrun_suite.py`) & `configs/m2_speedrun_g4_fleet.json` | M2 | 5 | 5 | `P07`, `P15` | `S01`, `S07` | Covered (`10` + T3/T4; `:8765` guard verified) |
| **F8** | Looped QLM Literature Review & `EXPERIMENT_PLAN_113.md` | M3 | 5 | 5 | `P02` | `S08` | Covered (`10` + T3/T4; `1` escalated repo bug) |
| **F9** | `LoopedQubitEnsembleGPT` & `looped_quantum_blocks` (Fixed, Ouro, MoR) | M3 | 6 | 6 | `P02`, `P08`, `P09`, `P12` | `S02` | Covered (`12` + T3/T4) |
| **F10** | `run_looped_quantum_speedrun.py` & `configs/m3_looped_g4_fleet.json` | M3 | 5 | 5 | `P12`, `P15` | `S02` | Covered (`10` + T3/T4; `:8765` guard verified) |
| **F11** | `EXPERIMENT_PLAN_114.md`, `block_diffusion_born_attn_triton`, `block_masked_axis2_entangler` | M4 | 5 | 12 | `P03`, `P13` | `S03`, `S08` | Covered (`17` + T3/T4) |
| **F12** | `block_diffusion_blocks` & `BlockDiffusionQuantumGPT` (4 Arms, KV Cache, Zipf Sync) | M4 | 6 | 6 | `P03`, `P10`, `P11`, `P13`, `P14` | `S03` | Covered (`12` + T3/T4; `P03` escalated M4-G4) |
| **F13** | `run_block_diffusion_shootout.py` & `BlockDiffusionSpeedrunAdapter` (Fixed M4) | M4 | 5 | 9 | `P14`, `P15` | `S03` | Covered (`14` + T3/T4; `:8765` guard verified) |
| **F14** | Final Integration, Exports, Linters, Plan Auditors, WebUI Sync, Docs/Backlog | M5 | 7 | 7 | `P15`, `P16` | `S02`, `S06`, `S08` | **PASS** (`14` + T3/T4 resolved M5) |

---

## Milestone M5 Sign-Off Execution Note (`186 / 186` Passed, `0` Skipped)

Following resolution of all `9` escalated baseline findings (plus `verify_plan.py --plan 0113` normalization and `configs/m3_looped_g4_fleet.json` arm sync), the full `186`-case CPU-only opaque-box E2E suite (`env -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY NO_PROXY=127.0.0.1,localhost CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v tests/e2e/`) passed **`186 passed, 0 failed, 0 skipped in 1747.62s (0:29:07)`**:

1. **`F2` (`test_f2_t2_missing_file_and_syntax_error_robustness`)**: **PASS** (`scripts/verify_agent_compliance.py` catches `SyntaxError` in `_discover_probe_specs` and writes structured `G4` JSON).
2. **`F8` (`test_f8_t2_missing_plan_negative_boundary`, `test_f8_t2_plan_id_normalization_113_vs_0113`)** & **3. `F14` (`test_f14_t2_verify_plan_missing_plan_and_missing_heading`)**: **PASS** (`scripts/verify_plan.py` returns exit code `1` on `overall_pass=False` and normalizes `0113` -> `113`).
4. **`F11`/`F12` (`test_t3_p03_compliance_verifier_on_block_diffusion_f11_f12`)**: **PASS** (`block_diffusion_readout.py` split + `math.exp` init + `born_power_probs` sampling; `0` G4 violations across Track B).
5. **`F14` (`test_f14_t2_frozen_legacy_immutability_g2_real_repo`)**: **PASS** (`wave79_flex_and_mtp_diagnostics.py` stale diff restored; `0` frozen legacy edits).
6. **`F14` (`test_f14_t2_tooling_backlog_built_entries_and_sitemap_integrity`)**: **PASS** (`scripts/audit_qubit_checkpoint.py` implemented, `204` SLOC `--strict` clean, `TOOLING_BACKLOG.md` synced).
7. **`F14` (`test_f14_t1_package_reexports_m1_to_m4_symbols`)**, **8. `F14` (`test_f14_t1_docs_building_blocks_readme_wrapup_and_fleet_sync`)**, & **9. `F1`/`F14` (`test_t3_p16_docs_and_package_exports_alignment_f1_f14`)**: **PASS** (`qdlblocks.{models,layers,kernels}` exports + `QDL_SLIM_SERVER=1` isolation + `docs/BUILDING_BLOCKS.md`, `README.md`, `configs/m3_looped_g4_fleet.json`, and `docs/SESSION_WRAPUP_SPEEDRUN_LOOPED_AND_DIFFUSION_QLM.md` synced).
