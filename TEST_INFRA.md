# `QuantumDLBlocks` End-to-End (E2E) Test Infrastructure (`TEST_INFRA.md`)

**Campaign**: `QuantumDLBlocks` Standardized Speedrun, Agent Component-Usage Instructions, Looped QLM (Track A), & DiffusionGemma Joint AR + Block-Diffusion QLM (Track B)  
**Source Authority**: `ORIGINAL_REQUEST.md` (`2026-11-23T19:03:39Z`) & `PROJECT.md` Features `F1`–`F14`  
**Execution Mode**: Strictly **CPU-only** (`CUDA_VISIBLE_DEVICES=""`), **zero skips** (`0` skipped tests), **opaque-box** (public CLIs, schemas, and public Python APIs only — zero private `_` imports).

---

## 1. Test Philosophy & Opaque-Box Principles

1. **Requirement-Driven Opaque-Box Design**:
   - Every test validates externally observable contracts defined in `PROJECT.md` and `ORIGINAL_REQUEST.md` (`2026-11-23T19:03:39Z`): CLI exit codes, stdout summary tables, RFC-8259 JSON payloads, `StandardizedExperimentLogger` `.log` / `_results.json` / `ModelCard v1.0` / SQLite WAL schemas, HTTP `/api/snapshot` & `/api/ingest` endpoints, zero-data-peek Step-0 enforcement, quantum invariants (`exp`/`softmax`/`relu`-free, `0` `complex64`, zero future-block leakage, lossless `int8` phase export), and static AST / Rule-9 autograd gates.
   - Tests NEVER import private `_helper` functions from `src/` or `scripts/`.
2. **Strict Non-Weakening Gate Contract**:
   - Features `F12`–`F13` test against the **fixed Milestone M4 contract** (`BlockDiffusionQuantumGPT` single-step Zipf sync, `run_block_diffusion_shootout.py` valid `ExperimentIntentSpec` / `StandardizedExperimentLogger` calls, `BlockDiffusionSpeedrunAdapter` `forward_loss(xb_mb, yb_mb)`, `--project-8xh100`, graceful `--sync-webui`).
   - Feature `F14` tests against the **final Milestone M5 state** (package re-exports in `qdlblocks/{models,layers,kernels}/__init__.py`, `docs/BUILDING_BLOCKS.md` & `README.md` contribute-back, `docs/SESSION_WRAPUP_SPEEDRUN_LOOPED_AND_DIFFUSION_QLM.md`, clean linters, and backlog integrity).
3. **Zero-Skip Policy**:
   - `pytest.skip` and `@pytest.mark.skip` are strictly prohibited across `tests/e2e/`. Every test executes deterministically on CPU using tiny synthetic tensor geometries and synthetic FineWeb `.bin` shards.
4. **AST & Rule-9 Self-Compliance**:
   - Every file under `tests/e2e/` complies with `scripts/ast_signature_and_length_linter.py --strict` (`<= 850` SLOC target, well below the `1,000` SLOC ceiling; `<= 8` arguments per function; `<= 40` nested SLOC; `0` semicolon packing) and `scripts/custom_autograd_efficiency_linter.py`.

---

## 2. Feature Inventory & Tier Mapping (`F1`–`F14`)

| Feature ID | Feature Name | Milestone | Tier 1 (Feature Coverage) | Tier 2 (Boundary & Edge) | Tier 3 (Pairwise) | Tier 4 (Scenarios) | Test Module(s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **F1** | Agent Component-Usage Instructions (`SKILL.md`, `AGENTS.md`, `BUILDING_BLOCKS.md`) | M1 | 5 | 5 | `P01`, `P16` | `S05` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F2** | 6-Gate Compliance Verifier & `StrictQuantumDispatchMode` | M1 | 5 | 5 | `P01`–`P04` | `S01`, `S05` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F3** | Independent Fresh-Agent Trials (`trial_a`, `trial_b`) & Report | M1 | 5 | 5 | `P01` | `S05` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F4** | Standardized Speedrun Harness (`SpeedrunHarness`, Zero-Peek, `Rep64K`) | M2 | 5 | 8 | `P04`–`P08`, `P10`, `P15` | `S01`, `S06`, `S07` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F5** | Empirical `Modded-NanoGPT` Anchor (`ClassicalSpeedrunAdapter`, `HardwareAnchorSpec`) | M2 | 5 | 5 | `P05`, `P09`, `P11` | `S01` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F6** | `1xGPU → 8xH100` Roofline & Overlap Projector (`project_8xh100_speedrun.py`) | M2 | 5 | 5 | `P06`, `P09`, `P11` | `S01`, `S04` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F7** | Speedrun Suite CLI (`run_speedrun_suite.py`) & `m2_speedrun_g4_fleet.json` | M2 | 5 | 5 | `P07`, `P15` | `S01`, `S07` | `test_e2e_m1_m2_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F8** | Looped QLM Literature Review & `EXPERIMENT_PLAN_113.md` | M3 | 5 | 5 | `P02` | `S08` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F9** | `LoopedQubitEnsembleGPT` & `looped_quantum_blocks` (Fixed, Ouro, MoR) | M3 | 6 | 6 | `P02`, `P08`, `P09`, `P12` | `S02` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F10** | `run_looped_quantum_speedrun.py` & `configs/m3_looped_g4_fleet.json` | M3 | 5 | 5 | `P12`, `P15` | `S02` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F11** | `EXPERIMENT_PLAN_114.md`, `block_diffusion_born_attn_triton`, `block_masked_axis2_entangler` | M4 | 5 | 12 | `P03`, `P13` | `S03`, `S08` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F12** | `block_diffusion_blocks` & `BlockDiffusionQuantumGPT` (4 Arms, KV Cache, Zipf Sync) | M4 | 6 | 6 | `P03`, `P10`, `P11`, `P13`, `P14` | `S03` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F13** | `run_block_diffusion_shootout.py` & `BlockDiffusionSpeedrunAdapter` (Fixed M4) | M4 | 5 | 9 | `P14`, `P15` | `S03` | `test_e2e_m3_m4_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **F14** | Final Integration, Exports, Linters, Plan Auditors, WebUI Sync, Docs/Backlog | M5 | 7 | 7 | `P15`, `P16` | `S02`, `S06`, `S08` | `test_e2e_f14_tiers.py`, `test_e2e_tiers3_4_scenarios.py` |
| **TOTAL** | **All Campaign Features (`F1`–`F14`)** | **M1–M5** | **74** | **88** | **16** | **8** | **186 collected cases** (`>= 161` threshold) |

---

## 3. Test Architecture & Isolation Contract

### 3.1 Canonical Runner & Linter Commands

```bash
# 1. Run full opaque-box E2E suite (strictly CPU-only, zero skips)
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/e2e/

# 2. Run M1+M2 Tiers (F1-F7)
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/e2e/test_e2e_m1_m2_tiers.py

# 3. Run M3+M4 Tiers (F8-F13)
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/e2e/test_e2e_m3_m4_tiers.py

# 4. Run F14 + Tier 3 + Tier 4
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/e2e/test_e2e_f14_tiers.py tests/e2e/test_e2e_tiers3_4_scenarios.py

# 5. Static AST (--strict) & Rule-9 Autograd Efficiency Linter Compliance
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/ast_signature_and_length_linter.py --strict tests/e2e/*.py
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/custom_autograd_efficiency_linter.py --paths tests/e2e/*.py
```

### 3.2 File Layout (`tests/e2e/`)

| File | Responsibility | Verified SLOC |
| :--- | :--- | :---: |
| `tests/e2e/conftest.py` | Shared fixtures: `isolated_qdl_env`, `synthetic_fineweb_shards`, `ephemeral_webui_server`, `run_cli_subprocess`, tiny synthetic config factories & mock `SpeedrunModelAdapter` | `518` |
| `tests/e2e/test_e2e_m1_m2_tiers.py` | Features `F1`–`F7` Tier 1 (`35` cases) + Tier 2 (`38` cases) = `73` collected cases | `529` |
| `tests/e2e/test_e2e_m3_m4_tiers.py` | Features `F8`–`F13` Tier 1 (`32` cases) + Tier 2 (`43` cases) = `75` collected cases | `829` |
| `tests/e2e/test_e2e_f14_tiers.py` | Feature `F14` Tier 1 (`7` cases) + Tier 2 (`7` cases) = `14` collected cases | `306` |
| `tests/e2e/test_e2e_tiers3_4_scenarios.py` | Tier 3 pairwise (`16` cases `P01`–`P16`) + Tier 4 workflows (`8` cases `S01`–`S08`) = `24` collected cases | `538` |

### 3.3 Side-Effect & Hardware Isolation Mechanisms

1. **`QDL_DATA_DIR` Environment Isolation (`isolated_qdl_env`)**:
   - `src/qdlblocks/benchmarks/model_card.py` resolves `DEFAULT_DATA_DIR`, `DEFAULT_LIVE_LOGS_DIR`, and `DEFAULT_MODEL_CARDS_DIR` from `QDL_DATA_DIR` at import time.
   - Every CLI subprocess and isolated `BenchmarkSQLiteDB` / `StandardizedExperimentLogger` run sets `QDL_DATA_DIR=<tmp_path>/cache` and `CUDA_VISIBLE_DEVICES=""` in the child environment so the live `.cache/benchmarks.db`, `.cache/live_logs/`, and `.cache/model_cards/` are NEVER mutated.
2. **Synthetic FineWeb `.bin` Shards (`synthetic_fineweb_shards`)**:
   - Writes valid `256`-`int32` FineWeb headers (`magic = 20240520`, `version = 1`, `count = N_tokens`) followed by `uint16` GPT-2 BPE token streams containing periodic `<BOS>` (`50256`) markers into `tmp_path/shards/fineweb_train_000001.bin`, `fineweb_train_000002.bin`, and `fineweb_val_000000.bin`.
3. **Ephemeral `127.0.0.1:0` WebUI Server (`ephemeral_webui_server`) & `:8765` Socket Isolation (`make_port_blocked_env`)**:
   - Uses `ServerConfig(host="127.0.0.1", port=0, start_bg_poller=False, initial_skip_remote_poll=True, db_path=tmp_path/"benchmarks.db", ...)` via `create_benchmark_http_server`.
   - `make_isolated_env` and `make_port_blocked_env` inject a `tmp_path`-scoped `sitecustomize.py` socket guard (`QDL_E2E_BLOCKED_PORTS=8765`) so subprocesses running `--sync-webui` deterministically hit `ConnectionRefusedError` locally and never contact live port `:8765`.
4. **Tiny Synthetic CPU Geometries (Fast Targeted Subsets vs. Full Serial Suite)**:
   - Direct model/layer E2E checks use `vocab_size=256`, `valid_vocab_size=240`, `bos_token_id=239`, `mask_token_id=240`, `num_registers=4`–`8`, `subspace_dim=4`, `num_attn_heads=2`, `seq_len=8`–`16`.
   - CLI runners use `--tiny` / `--synthetic-tokens 512..2048` / `--max-tokens-m 0.000032..0.000256` / `--no-certify-10m` / `--no-compile` / `--device cpu` so targeted subsets (`test_e2e_f14_tiers.py`, `--loop-diag-only`, `--profile-only`, `--sync-webui`) finish in `< 5` minutes on CPU, while the full serial `186`-case (`74` T1 + `88` T2 + `16` T3 + `8` T4) CPU suite completes in `~34–41.5` minutes (`2033s` measured in `challenger_v9_e2e_1`).

---

## 4. Coverage Thresholds & Acceptance Gates

| Metric | Required Threshold | Implemented Target |
| :--- | :---: | :---: |
| Tier 1 cases per feature (`F1`–`F14`) | `>= 5` each (`>= 70`) | `74` (`5`–`7` per feature) |
| Tier 2 cases per feature (`F1`–`F14`) | `>= 5` each (`>= 70`) | `88` (`5`–`12` per feature) |
| Tier 3 cross-feature pairwise interactions | `>= 16` | `16` (`P01`–`P16`) |
| Tier 4 realistic end-to-end scenarios | `>= 8` | `8` (`S01`–`S08`) |
| Total collected E2E test cases | `>= 161` (`11*14 + 7`) | **`186`** |
| Skipped tests (`pytest` JUnit / summary) | `0` | **`0`** |
| AST `--strict` linter (`tests/e2e/*.py`) | `100%` PASS (`<= 1,000` SLOC, `<= 8` args) | `<= 829` SLOC/file (`100%` PASS) |
| Rule-9 custom autograd efficiency linter | `0` violations | `0` violations |
