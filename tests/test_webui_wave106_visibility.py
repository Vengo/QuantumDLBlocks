"""Unit and integration tests for Milestone M2: WebUI Dashboard Visibility for Waves > 105."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import sys
import threading
import urllib.request

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
from qdlblocks.benchmarks.http_server import ServerConfig, create_benchmark_http_server
from qdlblocks.benchmarks.log_parser import CatalogEntrySpec, build_catalog_entry, parse_log_metrics
from qdlblocks.benchmarks.log_regex_and_meta import extract_params_m_from_payload, parse_experiment_intent_metadata
from qdlblocks.benchmarks.model_card import (
    DynamicWaveRegistry,
    build_model_card_from_manifest_entry,
    parse_cli_args_to_card_sections,
    save_model_card_atomic,
    update_model_card_telemetry,
)
from qdlblocks.benchmarks.wave_ingestor import (
    _backfill_log_file_if_missing,
    ingest_all_waves_and_verifications,
    normalize_raw_result_to_model_card,
)
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec
from qdlblocks.benchmarks.webui_dashboard import render_html_dashboard
import sync_waves_to_webui


def _http_get_no_proxy(url: str) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


@contextmanager
def _ephemeral_webui_server(tmp_path: Path):
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        configs_dir=tmp_path / "configs",
        model_cards_dir=tmp_path / "model_cards",
        live_logs_dir=tmp_path / "live_logs",
        include_historical_specs=False,
        start_bg_poller=False,
        initial_skip_remote_poll=True,
        db_path=tmp_path / "benchmarks.db",
    )
    server, state = create_benchmark_http_server(config=cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), state
    finally:
        server.shutdown()
        server.server_close()
        state["db"].close()


def test_parse_log_metrics_w108_training_dict_params_and_rep64k() -> None:
    """Verify W108 dict `params`, `d_c`, `steady_tok_per_s`, `eval_history`, and `rep64k_ema_final` parse cleanly."""
    payload = {
        "run_key": "w108_c3_m3_8l768",
        "wave": "W108",
        "device_kind": "tpu v5 lite",
        "num_layers": 8,
        "d_c": 768,
        "n_heads": 12,
        "schedule_mode": "wsd_ramp",
        "tokens_seen": 632356864,
        "active_dense_params": 162625990,
        "steps": 10469,
        "wall_s": 19736.76,
        "steady_tok_per_s": 33548.37,
        "iso_raw_final": {"max_iso_err": 0.004758},
        "iso_ema_final": {"max_iso_err": 0.002685},
        "rep64k_step0": {"val_ce": 11.0258, "val_ppl": 61439.8},
        "rep64k_final_raw": {"val_ce": 3.5443, "val_ppl": 34.62},
        "rep64k_ema_final": {"val_ce": 3.5437, "val_ppl": 34.59},
        "params": {
            "total_params": 209877463,
            "trunk_params": 115725216,
            "readout_params": 46900774,
        },
        "eval_history": [
            {"step": 3216, "tokens_seen": 105381888, "max_iso_err": 0.005052, "val_ce": 4.1704, "val_ppl": 64.74},
            {"step": 9665, "tokens_seen": 526974976, "max_iso_err": 0.005015, "val_ce": 3.7086, "val_ppl": 40.80},
        ],
    }
    parsed = parse_log_metrics("", 197.0, 120000.0, payload, log_mtime=0.0, ps_alive=False)
    assert parsed["completed"] is True
    assert parsed["run_state"] == "COMPLETED"
    assert parsed["embed_dim"] == 768
    assert parsed["num_layers"] == 8
    assert parsed["schedule"] == "WSD_RAMP"
    assert parsed["params_M"] == pytest.approx(209.88, abs=0.02)
    assert parsed["active_dense_params_M"] == pytest.approx(162.626, abs=0.01)
    assert parsed["avg_tok_per_s"] == pytest.approx(33548.4, abs=1.0)
    assert parsed["best_val_ce"] == pytest.approx(3.5437, abs=1e-4)
    assert parsed["slow_ema_val_ce"] == pytest.approx(3.5437, abs=1e-4)
    assert parsed["hot_val_ce"] == pytest.approx(3.5443, abs=1e-4)
    assert parsed["final_iso_err"] == pytest.approx(0.002685, abs=1e-6)
    assert parsed["evals"][-1]["step"] == 10469
    assert parsed["evals"][-1]["val_ce"] == pytest.approx(3.5437, abs=1e-4)


def test_parse_log_metrics_modes_eval_and_p0_gates_and_w107_stdout() -> None:
    """Verify `modes` eval JSON, P0 gate JSONs (including literal NaN), DONE markers, and W107 stdout logs."""
    eval_json = {
        "checkpoint": "/content/w108_ckpts/w108_c3_m3_8l768_ema_final.pt",
        "num_layers": 8,
        "modes": {
            "T2048": {
                "baseline": {"val_ce": 3.5434, "val_ppl": 34.58, "top1_acc_pct": 0.0, "eval_tokens": 10485760.0, "tok_per_s": 74580.5, "wall_s": 140.6},
                "carry_plus_cal": {"val_ce": 3.5083, "val_ppl": 33.39, "top1_acc_pct": 0.0, "eval_tokens": 10485760.0, "tok_per_s": 80947.0, "wall_s": 129.5},
            },
            "T1024": {
                "baseline": {"val_ce": 3.5846, "val_ppl": 36.04, "top1_acc_pct": 0.0, "eval_tokens": 10485760.0, "tok_per_s": 87566.7, "wall_s": 119.7},
            },
        },
    }
    parsed_eval = parse_log_metrics("[W106 EVAL DONE]\n", 197.0, 120000.0, eval_json, ps_alive=False)
    assert parsed_eval["completed"] is True
    assert parsed_eval["run_state"] == "COMPLETED"
    assert parsed_eval["official_10m_val_ce"] == pytest.approx(3.5083, abs=1e-4)
    assert parsed_eval["best_val_ce"] == pytest.approx(3.5083, abs=1e-4)
    assert len(parsed_eval["evals"]) == 1
    assert parsed_eval["evals"][0]["val_ce"] == pytest.approx(3.5083, abs=1e-4)
    assert parsed_eval["evals"][0]["val_ppl"] > 0.0

    gate_json = {
        "gate_passed": True,
        "w106_ambient": {"last_loss": float("nan")},
        "w107_riemannian": {"steady_tok_per_s": 19878.72, "last_loss": 6.159},
    }
    parsed_gate = parse_log_metrics("[W107 P0 DONE]\n", 197.0, 120000.0, gate_json, ps_alive=False)
    assert parsed_gate["completed"] is True
    assert parsed_gate["run_state"] == "COMPLETED"
    assert parsed_gate["avg_tok_per_s"] == pytest.approx(19878.7, abs=0.5)

    w107_log = "\n".join(
        [
            "step= 14700 tok= 846692352 B=128K tau=0.941 lr_m=0.3887 loss=3.3259 beta=76.52 g_r=0.415 g_f=16.780 tps=15782 ste=1 skip=0",
            "[W107 Eval step=14741 tok=852066304] Rep64K CE=3.4258 PPL=30.75 iso=0.00435",
            "step= 14800 tok= 859799552 B=128K tau=0.955 lr_m=0.2995 loss=3.2623 beta=76.54 g_r=0.476 g_f=17.085 tps=15775 ste=1 skip=0",
            "[W107 Cooldown Ckpt] /content/w107_ckpts/w107_12l_a2s2_riem_900m_cd96.pt",
        ]
    )
    parsed_900m = parse_log_metrics(w107_log, 197.0, 120000.0, None, ps_alive=False)
    assert parsed_900m["completed"] is False
    assert parsed_900m["run_state"] == "STOPPED"
    assert parsed_900m["best_val_ce"] == pytest.approx(3.4258, abs=1e-4)
    assert len(parsed_900m["steps"]) == 2
    assert parsed_900m["live_tokens_M"] == pytest.approx(859.8, abs=0.05)


def test_model_card_cli_aliases_and_dynamic_registry_w108(tmp_path: Path) -> None:
    """Verify `--d-c`, `--n-heads`, `--base-micro-batch`, `--base-batch-tokens`, `--schedule-mode`, and completion checks."""
    cli = (
        "--run-key w108_c3_m3_8l768 --num-layers 8 --d-c 768 --n-heads 12 "
        "--base-micro-batch 2 --base-batch-tokens 65536 --target-tokens 632356864 "
        "--schedule-mode wsd_ramp --wsd-cooldown-frac 0.20 --muon-lr 0.01"
    )
    arch, opt, dab = parse_cli_args_to_card_sections(cli)
    assert arch["num_layers"] == 8
    assert arch["embed_dim"] == 768
    assert arch["num_heads"] == 12
    assert opt["schedule"] == "wsd_ramp"
    assert opt["wsd_decay_fraction"] == pytest.approx(0.20)
    assert dab["batch_size"] == 2
    assert dab["tokens_per_step"] == 65536
    assert dab["target_tokens_M"] == pytest.approx(632.36, abs=0.01)

    configs_dir = tmp_path / "configs"
    cards_dir = tmp_path / "model_cards"
    logs_dir = tmp_path / "live_logs"
    for d in (configs_dir, cards_dir, logs_dir):
        d.mkdir(parents=True)

    (logs_dir / "w108_uncarded_results.json").write_text(
        json.dumps({"run_key": "w108_uncarded", "d_c": 512, "num_layers": 6, "rep64k_ema_final": {"val_ce": 3.71}, "params": {"total_params": 116670000}}),
        encoding="utf-8",
    )
    (logs_dir / "w108_uncarded.stdout.log").write_text("[W108 DONE] w108_uncarded\n", encoding="utf-8")

    reg = DynamicWaveRegistry(configs_dir=configs_dir, model_cards_dir=cards_dir, live_logs_dir=logs_dir)
    specs = reg.discover_all_specs(persist_cards=False)
    by_key = {s["key"]: s for s in specs}
    assert "w108_uncarded" in by_key
    assert reg.is_run_completed_locally(by_key["w108_uncarded"]) is True


def test_wave_ingestor_preserves_tpu_logs_hardware_idle_and_ingests_w105_to_w108(tmp_path: Path) -> None:
    """Verify `_backfill_log_file_if_missing` never clobbers TPU logs, `IDLE` cards stay `IDLE`, and W106–W108 ingest."""
    cache_dir = tmp_path / "cache"
    logs_dir = cache_dir / "live_logs"
    cards_dir = cache_dir / "model_cards"
    for d in (cache_dir, logs_dir, cards_dir):
        d.mkdir(parents=True)

    # 1. Existing TPU .log without COMPLETED / tok/s | VRAM: must NEVER be overwritten
    tpu_log_path = logs_dir / "w108_c3_m3_8l768.log"
    orig_log_content = "[EXPERIMENT_INTENT] Run: w108_c3_m3_8l768\nStep 100/9648 (Epoch 0.01 | 6.55M tok) | Train CE: 5.50 | Speed: 33,500 tok/s\n"
    tpu_log_path.write_text(orig_log_content, encoding="utf-8")
    spec = ExperimentIntentSpec(run_key="w108_c3_m3_8l768", wave_id="W108", plan_id="EXPERIMENT_PLAN_128", task_domain="fineweb_speedrun")
    _backfill_log_file_if_missing(tpu_log_path, spec, [{"step": 100, "tokens_M": 6.55, "val_ce": 4.2, "val_ppl": 66.7}], 4.2, 33500.0, is_completed=True)
    assert tpu_log_path.read_text(encoding="utf-8") == orig_log_content

    # 2. Seed existing TPU ModelCards (one completed with results+sibling eval, one IDLE without results)
    done_card = build_model_card_from_manifest_entry(
        {
            "key": "w108_c3_m3_8l768",
            "session": "tpu_w108_slot1",
            "tpu_variant": "V5E1",
            "hardware": "TPU v5e-1 (16GB)",
            "cli_args": "--num-layers 8 --d-c 768 --n-heads 12 --base-micro-batch 2 --base-batch-tokens 65536 --target-tokens 632356864 --schedule-mode wsd_ramp",
            "remote_log": "/content/w108_c3_m3_8l768.log",
            "remote_json": "/content/w108_c3_m3_8l768_results.json",
        },
        wave_id="W108",
        plan_id="EXPERIMENT_PLAN_128",
    )
    save_model_card_atomic(done_card, cards_dir)

    idle_card = build_model_card_from_manifest_entry(
        {
            "key": "w106_12l_a2s2_900m",
            "session": "tpu_w106_slot2",
            "tpu_variant": "V5E1",
            "hardware": "TPU v5e-1 (16GB)",
            "cli_args": "--num-layers 12 --target-tokens 900000000",
        },
        wave_id="W106",
        plan_id="EXPERIMENT_PLAN_126",
    )
    save_model_card_atomic(idle_card, cards_dir)

    (logs_dir / "w108_c3_m3_8l768_results.json").write_text(
        json.dumps(
            {
                "run_key": "w108_c3_m3_8l768",
                "wave": "W108",
                "device_kind": "tpu v5 lite",
                "num_layers": 8,
                "d_c": 768,
                "n_heads": 12,
                "schedule_mode": "wsd_ramp",
                "tokens_seen": 632356864,
                "active_dense_params": 162625990,
                "steps": 10469,
                "wall_s": 19736.76,
                "steady_tok_per_s": 33548.37,
                "rep64k_ema_final": {"val_ce": 3.5437, "val_ppl": 34.59},
                "params": {"total_params": 209877463, "trunk_params": 115725216, "readout_params": 46900774},
                "eval_history": [{"step": 3216, "tokens_seen": 105381888, "val_ce": 4.1704, "val_ppl": 64.74}],
            }
        ),
        encoding="utf-8",
    )
    (logs_dir / "w108_c3_m3_8l768_eval_results.json").write_text(
        json.dumps({"modes": {"T2048": {"carry_plus_cal": {"val_ce": 3.5083, "val_ppl": 33.39, "top1_acc_pct": 0.0, "eval_tokens": 10485760.0, "tok_per_s": 80947.0, "wall_s": 129.5}}}}),
        encoding="utf-8",
    )

    db_path = cache_dir / "benchmarks.db"
    db = BenchmarkSQLiteDB(db_path)
    try:
        ingest_all_waves_and_verifications(db=db, cache_dir=cache_dir, live_logs_dir=logs_dir, model_cards_dir=cards_dir)
        snap = db.load_snapshot_payload()
    finally:
        db.close()

    assert tpu_log_path.read_text(encoding="utf-8") == orig_log_content
    by_key = {r["key"]: r for r in snap["runs_catalog"]}
    assert "w108_c3_m3_8l768" in by_key
    w108 = by_key["w108_c3_m3_8l768"]
    assert w108["wave_id"] == "W108"
    assert w108["kind"] == "tpu"
    assert w108["completed"] is True
    assert w108["run_state"] == "COMPLETED"
    assert w108["best_val_ce"] == pytest.approx(3.5437, abs=1e-4)
    assert w108["official_10m_val_ce"] == pytest.approx(3.5083, abs=1e-4)
    assert w108["params_M"] == pytest.approx(209.88, abs=0.02)
    assert w108["embed_dim"] == 768
    assert w108["model_card"]["hardware"]["cli_args"].startswith("--num-layers 8 --d-c 768")

    assert "w106_12l_a2s2_900m" in by_key
    assert by_key["w106_12l_a2s2_900m"]["run_state"] == "IDLE"
    assert by_key["w106_12l_a2s2_900m"]["completed"] is False


def test_sync_waves_to_webui_configs_dir_and_live_reload(tmp_path: Path) -> None:
    """Verify `sync_waves_to_webui` preserves isolated tmp_path and syncs `--configs-dir` + live reload."""
    configs_dir = tmp_path / "configs"
    cards_dir = tmp_path / "model_cards"
    logs_dir = tmp_path / "live_logs"
    for d in (configs_dir, cards_dir, logs_dir):
        d.mkdir(parents=True)

    (configs_dir / "wave106_jax_v5e1_fleet.json").write_text(
        json.dumps(
            {
                "wave": "W106",
                "plan_id": "EXPERIMENT_PLAN_126",
                "runs": [
                    {
                        "key": "w106_lr_2p5x",
                        "session": "tpu_w106_slot1",
                        "tpu_variant": "V5E1",
                        "hardware": "TPU v5e-1 (16GB)",
                        "cli_args": "--num-layers 12 --target-tokens 65536000",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (logs_dir / "w106_lr_2p5x_results.json").write_text(
        json.dumps(
            {
                "run_key": "w106_lr_2p5x",
                "num_layers": 12,
                "tokens_seen": 65536000,
                "steps": 1000,
                "wall_s": 3300.0,
                "steady_tok_per_s": 19850.0,
                "rep64k_ema_final": {"val_ce": 4.0123, "val_ppl": 55.27},
                "params": {"total_params": 418493493, "trunk_params": 308544510, "readout_params": 63041574},
                "eval_history": [{"step": 500, "tokens_seen": 32768000, "val_ce": 4.35, "val_ppl": 77.48}],
            }
        ),
        encoding="utf-8",
    )

    with _ephemeral_webui_server(tmp_path) as (port, _):
        cfg = sync_waves_to_webui.SyncWavesConfig(
            db_path=str(tmp_path / "benchmarks.db"),
            cache_dir=str(tmp_path),
            live_logs_dir=str(logs_dir),
            model_cards_dir=str(cards_dir),
            configs_dir=str(configs_dir),
            sync_modular=False,
            report_json=str(tmp_path / "sync_report.json"),
            reload_url=f"http://127.0.0.1:{port}/api/reload",
            trigger_reload=True,
        )
        rep = sync_waves_to_webui.run_wave_sync(cfg)
        assert rep["reload_result"]["triggered"] is True
        assert rep["sync_stats"]["snapshot_sync"]["runs_catalog_count"] >= 1

        st_snap, body_snap = _http_get_no_proxy(f"http://127.0.0.1:{port}/api/snapshot")
        assert st_snap == 200
        snap = json.loads(body_snap)
        by_key = {r["key"]: r for r in snap["runs_catalog"]}
        assert "w106_lr_2p5x" in by_key
        assert by_key["w106_lr_2p5x"]["wave_id"] == "W106"
        assert by_key["w106_lr_2p5x"]["best_val_ce"] == pytest.approx(4.0123, abs=1e-4)

        st_html, html = _http_get_no_proxy(f"http://127.0.0.1:{port}/")
        assert st_html == 200
        assert "w106_lr_2p5x" in html
        assert "W106" in html

        con = sqlite3.connect(str(tmp_path / "benchmarks.db"))
        try:
            cnt = con.execute("SELECT COUNT(*) FROM runs WHERE wave_id = 'W106'").fetchone()[0]
            assert cnt == 1
        finally:
            con.close()


def test_wave_ingestor_sanitizes_nan_and_inf_and_partial_params_dict() -> None:
    """Verify non-finite floats never leak into ModelCards/catalogs and partial `params` dicts sum components."""
    payload = {
        "gate_passed": True,
        "steady_tok_per_s": float("inf"),
        "best_val_ce": float("nan"),
        "wall_min": float("inf"),
        "active_dense_params_M": float("nan"),
        "params": {"total_params": float("nan"), "trunk_params": 50e6, "readout_params": 20e6},
        "rep64k_ema_final": {"val_ce": float("nan")},
        "rep64k_final_raw": {"val_ce": 3.9123},
        "evals": [{"step": 10, "val_ce": float("nan")}, {"step": 20, "val_ce": 3.9123}],
    }
    cat, card = normalize_raw_result_to_model_card("w108_inf_nan_test", payload, live_logs_dir=None)
    json.dumps(cat, allow_nan=False)
    json.dumps(card, allow_nan=False)
    assert cat["best_val_ce"] == pytest.approx(3.9123, abs=1e-4)
    assert cat["params_M"] == pytest.approx(70.0, abs=1e-4)
    assert cat["avg_tok_per_s"] == pytest.approx(18000.0, abs=1.0)

    partial_m = extract_params_m_from_payload(
        {"params": {"trunk_params": 100_000_000, "readout_params": 60_000_000}, "d_c": 768, "num_layers": 8}
    )
    assert partial_m == pytest.approx(160.0, abs=1e-4)


def test_parse_experiment_intent_header_for_log_only_tpu_runs() -> None:
    """Verify `[EXPERIMENT_INTENT]` JSON + `Architecture:` + `Target Horizon:` override fallback defaults on log-only runs."""
    log_text = "\n".join(
        [
            '[EXPERIMENT_INTENT] {"active_dense_params_M": 371.59, "arch_family": "quantum_born", "batch_size": 32, "embed_dim": 1024, "num_layers": 12, "params_M": 418.49, "run_key": "w107_12l_a2s2_riem_900m", "seq_len": 2048, "target_tokens_M": 900.0, "total_steps": 13732}',
            "Architecture: Wave107RiemJaxGPT[a2s2,12L,none] (params=418.49M, active_dense=371.59M, L=12, d=1024)",
            "Target Horizon: 13732 steps | 900.00M tokens | B=32 | T=2048 | sched=wsd_ramp",
            "[/EXPERIMENT_INTENT]",
            "step= 14700 tok= 846692352 B=128K tau=0.941 lr_m=0.3887 loss=3.3259 beta=76.52 g_r=0.415 g_f=16.780 tps=15782 ste=1 skip=0",
            "[W107 Eval step=14741 tok=852066304] Rep64K CE=3.4258 PPL=30.75 iso=0.00435",
        ]
    )
    intent = parse_experiment_intent_metadata(log_text)
    assert intent["params_M"] == pytest.approx(418.49)
    assert intent["active_dense_params_M"] == pytest.approx(371.59)
    assert intent["total_steps"] == 13732
    assert intent["seq_len"] == 2048
    assert intent["batch_size"] == 32

    parsed = parse_log_metrics(log_text, 197.0, 120000.0, None, ps_alive=False)
    assert parsed["params_M"] == pytest.approx(418.49)
    assert parsed["active_dense_params_M"] == pytest.approx(371.59)
    assert parsed["total_steps"] == 13732
    assert parsed["seq_len"] == 2048
    assert parsed["batch_size"] == 32

    base_card = build_model_card_from_manifest_entry(
        {"key": "w107_12l_a2s2_riem_900m", "session": "tpu_w107_slot1", "tpu_variant": "V5E1", "cli_args": "--num-layers 12 --target-tokens 900000000"},
        wave_id="W107",
        plan_id="EXPERIMENT_PLAN_127",
    )
    updated_card = update_model_card_telemetry(base_card, parsed)
    cat = build_catalog_entry(
        CatalogEntrySpec(
            key="w107_12l_a2s2_riem_900m",
            label=updated_card["label"],
            short_label=updated_card["short_label"],
            color=updated_card["color"],
            accel="TPU v5e-1 (16GB)",
            kind="tpu",
            wave="Wave 107",
            wave_id="W107",
        ),
        parsed,
        model_card=updated_card,
    )
    assert cat["params_M"] == pytest.approx(418.49)
    assert cat["active_dense_params_M"] == pytest.approx(371.59)
    assert cat["total_steps"] == 13732
    assert cat["seq_len"] == 2048
    assert cat["batch_size"] == 32


def test_eval_runs_inherit_parent_shape_without_overriding_explicit_fields(tmp_path: Path) -> None:
    """Verify `*_eval` runs inherit parent `(embed_dim, num_layers, params_M, active_dense_params_M)` when omitted."""
    configs_dir = tmp_path / "configs"
    cards_dir = tmp_path / "model_cards"
    logs_dir = tmp_path / "live_logs"
    for d in (configs_dir, cards_dir, logs_dir):
        d.mkdir(parents=True)

    (logs_dir / "w108_c2_m1_6l512_results.json").write_text(
        json.dumps(
            {
                "run_key": "w108_c2_m1_6l512",
                "d_c": 512,
                "num_layers": 6,
                "n_heads": 8,
                "active_dense_params": 69878006,
                "params": {"total_params": 116672759, "trunk_params": 49000000, "readout_params": 20878006},
                "rep64k_ema_final": {"val_ce": 3.63},
            }
        ),
        encoding="utf-8",
    )
    eval_payload = {
        "checkpoint": "/content/w108_ckpts/w108_c2_m1_6l512_ema_final.pt",
        "num_layers": 6,
        "modes": {"T2048": {"carry_plus_cal": {"val_ce": 3.604, "val_ppl": 36.75, "eval_tokens": 10485760.0, "tok_per_s": 157976.0, "wall_s": 66.4}}},
    }
    (logs_dir / "w108_c2_m1_6l512_eval_results.json").write_text(json.dumps(eval_payload), encoding="utf-8")

    # Log-only parent for cd96 eval
    (logs_dir / "w107_12l_a2s2_riem_900m.log").write_text(
        '[EXPERIMENT_INTENT] {"active_dense_params_M": 371.59, "embed_dim": 1024, "num_layers": 12, "params_M": 418.49}\n',
        encoding="utf-8",
    )
    cd96_payload = {
        "checkpoint": "/content/w107_ckpts/w107_12l_a2s2_riem_900m_cd96.pt",
        "num_layers": 12,
        "modes": {"T2048": {"carry_plus_cal": {"val_ce": 3.438, "val_ppl": 31.12, "eval_tokens": 10485760.0, "tok_per_s": 60000.0, "wall_s": 170.0}}},
    }
    (logs_dir / "w107_12l_a2s2_riem_900m_cd96_eval_results.json").write_text(json.dumps(cd96_payload), encoding="utf-8")

    (configs_dir / "wave108_fleet.json").write_text(
        json.dumps(
            {
                "wave": "W108",
                "runs": [
                    {
                        "key": "w108_c2_m1_6l512_eval",
                        "session": "tpu_w108_slot1",
                        "tpu_variant": "V5E1",
                        "cli_args": "--checkpoint /content/w108_ckpts/w108_c2_m1_6l512_ema_final.pt --seq-lens 2048,1024",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cat_ev, card_ev = normalize_raw_result_to_model_card("w108_c2_m1_6l512_eval", eval_payload, live_logs_dir=logs_dir)
    assert cat_ev["embed_dim"] == 512
    assert cat_ev["params_M"] == pytest.approx(116.6728, abs=0.01)
    assert cat_ev["active_dense_params_M"] == pytest.approx(69.878, abs=0.01)
    assert card_ev["run_tier"] == "main_benchmark"

    cat_cd96, _ = normalize_raw_result_to_model_card("w107_12l_a2s2_riem_900m_cd96_eval", cd96_payload, live_logs_dir=logs_dir)
    assert cat_cd96["embed_dim"] == 1024
    assert cat_cd96["params_M"] == pytest.approx(418.49, abs=0.01)
    assert cat_cd96["active_dense_params_M"] == pytest.approx(371.59, abs=0.01)

    explicit_eval = {**eval_payload, "hardware": "TPU v5e-1", "d_c": 384, "params": {"total_params": 88_000_000}, "active_dense_params": 55_000_000}
    cat_exp, _ = normalize_raw_result_to_model_card("w108_c2_m1_6l512_eval", explicit_eval, live_logs_dir=logs_dir)
    assert cat_exp["embed_dim"] == 384
    assert cat_exp["params_M"] == pytest.approx(88.0, abs=0.01)

    reg = DynamicWaveRegistry(configs_dir=configs_dir, model_cards_dir=cards_dir, live_logs_dir=logs_dir)
    specs = {s["key"]: s for s in reg.discover_all_specs(persist_cards=False)}
    mc_eval = specs["w108_c2_m1_6l512_eval"]["model_card"]
    assert mc_eval["architecture"]["embed_dim"] == 512
    assert mc_eval["architecture"]["params_M"] == pytest.approx(116.6728, abs=0.01)
    assert mc_eval["architecture"]["active_dense_params_M"] == pytest.approx(69.878, abs=0.01)
    assert "d=512" in mc_eval["label"]


def test_backfill_preserves_nonsentinel_logs_and_tier_idempotency(tmp_path: Path) -> None:
    """Verify non-empty non-legacy logs (W200+/gates) are never overwritten and Pass-1/Pass-2 tiers are idempotent."""
    spec_200 = ExperimentIntentSpec(run_key="w200_synth_nonsentinel", wave_id="W200", plan_id="EXPERIMENT_PLAN_200", task_domain="fineweb_speedrun")
    log_w200 = tmp_path / "w200_synth_nonsentinel.log"
    orig_w200 = "Device type: tpu\n[W200-P0] gate_passed=True\n"
    log_w200.write_text(orig_w200, encoding="utf-8")
    _backfill_log_file_if_missing(log_w200, spec_200, [{"step": 1, "tokens_M": 1.0, "val_ce": 4.0, "val_ppl": 54.6}], 4.0, 50000.0, is_completed=True)
    assert log_w200.read_text(encoding="utf-8") == orig_w200

    log_gate = tmp_path / "w108_synth_gate_nosentinel.log"
    orig_gate = "Initialized TPU\nparity_passed=True\n"
    log_gate.write_text(orig_gate, encoding="utf-8")
    _backfill_log_file_if_missing(log_gate, spec_200, [], 4.0, 50000.0, is_completed=True)
    assert log_gate.read_text(encoding="utf-8") == orig_gate

    log_empty = tmp_path / "w108_synth_empty.log"
    log_empty.write_text("", encoding="utf-8")
    _backfill_log_file_if_missing(log_empty, spec_200, [], 4.0, 50000.0, is_completed=True)
    assert "[EXPERIMENT_INTENT]" in log_empty.read_text(encoding="utf-8")

    raw_m5 = {
        "run_key": "w108_c1_m5_12l1024",
        "wave": "W108",
        "num_layers": 12,
        "d_c": 1024,
        "tokens_seen": 36077568,
        "steps": 597,
        "steady_tok_per_s": 14978.55,
        "rep64k_ema_final": {"val_ce": 4.6177, "val_ppl": 101.26},
        "params": {"total_params": 419296309},
    }
    cat1, card1 = normalize_raw_result_to_model_card("w108_c1_m5_12l1024", raw_m5, existing_card=None, live_logs_dir=None)
    cat2, _ = normalize_raw_result_to_model_card("w108_c1_m5_12l1024", raw_m5, existing_card=card1, live_logs_dir=None)
    assert cat1["run_tier"] == cat2["run_tier"] == "micro_verification"
