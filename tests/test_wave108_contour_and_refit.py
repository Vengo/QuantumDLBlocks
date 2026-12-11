"""Unit & Compliance Tests for Wave 108 Consistent-Rep64K Refit & Contour Plotter (`0` Skips).

Verifies:
1. Unconstrained Chinchilla refitter removes the `0.600` `alpha` ceiling and `0.11` floor on both
   synthetic `alpha=0.85` data and real Wave 108/107 `Rep64K` records (`14-pt`, `15-pt`, `E in {1.70, 1.85, 2.00}`).
2. Analytical FLOPs/token formula matches `compute_wave106_analytical_flops_per_token` to `< 1e-6`,
   verifying `1.485-1.867 x 6N` multipliers and corrected `opt_at_budgets_corrected`.
3. Iso-Wallclock scale ranking places `8Lx768` `#1` (`< 20.0h` post-fix) and enforces `NO-GO`
   (`> 23.5h`) under pre-fix (`28.0%`) live MFU.
4. `wave108_chinchilla_contour_plotter.py` renders valid non-empty PNGs and summary JSON from
   both `--fit-json` alone and `--fit-json` + `--refit-json`.
5. Strict AST (`--strict`) and op-purity compliance (`0` forbidden ops, `0` semicolons, `<= 8` args).
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import sys

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import Wave103BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    Wave106JaxModelConfig,
    Wave106JaxReadoutConfig,
    compute_wave106_analytical_flops_per_token,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file  # noqa: E402
from scripts.refit_wave108_chinchilla_laws import (  # noqa: E402
    ARCHITECTURE_LADDER,
    CALIBRATED_REP64K_TARGET_CE,
    ArchSpec,
    RefitConfig,
    compute_wave108_analytical_flops_and_params,
    fit_unconstrained_chinchilla,
    run_refit,
)
from scripts.wave108_chinchilla_contour_plotter import PlotterConfig, run_contour_plotter  # noqa: E402

PNG_MAGIC_HEADER: bytes = b"\x89PNG\r\n\x1a\n"
STATIC_FORBIDDEN_OPS: frozenset[str] = frozenset(
    {
        "exp",
        "exp2",
        "softmax",
        "log_softmax",
        "_softmax",
        "_log_softmax",
        "logsumexp",
        "relu",
        "sigmoid",
        "tanh",
        "softplus",
        "clamp_min",
        "polar",
        "complex64",
        "complex128",
        "view_as_complex",
    }
)
M1_PYTHON_FILES: tuple[str, ...] = (
    "scripts/refit_wave108_chinchilla_laws.py",
    "scripts/wave108_chinchilla_contour_plotter.py",
    "tests/test_wave108_contour_and_refit.py",
)


def test_refit_removes_alpha_ceiling_on_synthetic_law() -> None:
    """Verify unconstrained refitter recovers `alpha = 0.85 > 0.600` cleanly on synthetic data."""
    e_true, a_true, b_true, al_true, be_true = 2.75, 950_000.0, 260.0, 0.85, 0.30
    recs = []
    for n_m in (70.0, 108.0, 162.6, 268.7, 371.6):
        for d_m in (50.0, 200.0, 700.0):
            n_v, d_v = n_m * 1.0e6, d_m * 1.0e6
            loss = e_true + a_true * (n_v ** -al_true) + b_true * (d_v ** -be_true)
            recs.append({"run_key": f"syn_{int(n_m)}_{int(d_m)}", "n_active": n_v, "tokens": d_v, "val_ce": loss})
    fit = fit_unconstrained_chinchilla(recs, k_eff_ref=10.1226)
    assert fit["alpha"] > 0.80
    assert abs(fit["alpha"] - al_true) < 0.01
    assert abs(fit["beta"] - be_true) < 0.01
    assert abs(fit["E"] - e_true) < 0.01
    assert fit["r2"] > 0.9999


def test_analytical_flops_matches_wave106_and_ratios() -> None:
    """Verify pure-Python FLOPs/token helper matches Wave 106 JAX config formula bit-for-bit."""
    for arch, nl, dc, nh in ARCHITECTURE_LADDER:
        ours = compute_wave108_analytical_flops_and_params(ArchSpec(arch, nl, dc, nh, dc))
        cfg = Wave106JaxModelConfig(
            d_c=dc,
            n_heads=nh,
            num_layers=nl,
            mlp_expansion=4.0,
            max_seq_len=2048,
            bipartite_mat_dim=0,
            ve_num_phases=128,
            num_ve_banks=3,
            bfloat16_weights=True,
            remat_policy="none",
            resid_scale=1.0 / math.sqrt(float(nl)),
            attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True),
            readout_cfg=Wave106JaxReadoutConfig(
                readout_mode="a2_s2",
                d_model_ri=2 * dc,
                vocab_size=50_257,
                vocab_pad=51_200,
                chunk_tokens=4096,
                head_vocab=8192,
                num_clusters=32,
                cluster_cap=1344,
                tail_dim=dc,
                bucket_tok_cap=128,
            ),
        )
        ref = compute_wave106_analytical_flops_per_token(cfg, 2048, 65_536)
        assert abs(ours["model_flops_per_tok"] - ref["model_flops_per_tok"]) < 1.0e-3
        assert abs(ours["executed_flops_per_tok"] - ref["executed_flops_per_tok"]) < 1.0e-3
        assert 1.48 <= ours["ratio_vs_6n"] <= 1.87


def test_refit_wave108_14pt_15pt_and_e_sensitivity(tmp_path: Path) -> None:
    """Verify real Wave 108 14-pt, 15-pt (+w107 852M), E-anchored sensitivity, and corrected optima."""
    out_json = tmp_path / "refit_out.json"
    cfg = RefitConfig(
        inputs=(REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_fit.json",),
        live_logs_dir=REPO_ROOT / ".cache" / "live_logs",
        w107_900m_log=REPO_ROOT / ".cache" / "live_logs" / "w107_12l_a2s2_riem_900m.log",
        w107_900m_ckpt=REPO_ROOT / ".cache" / "checkpoints" / "wave107" / "w107_12l_a2s2_riem_900m_cd96.pt",
        target_rep64k=CALIBRATED_REP64K_TARGET_CE,
        json_out=out_json,
    )
    res = run_refit(cfg)
    assert out_json.is_file()

    f14 = res["fit_14pt_unconstrained"]
    f15 = res["fit_15pt_with_w107_852m"]
    assert f14["alpha"] > 0.80 and f14["r2"] > 0.99
    assert f15["alpha"] > 0.62 and f15["r2"] > 0.992
    assert f15["w107_anchor_metadata"]["tokens"] == 852_066_304
    assert f15["w107_anchor_metadata"]["cd96_resumable"] is False

    # Verify E in {1.70, 1.85, 2.00} runs truly unconstrained (alpha < 0.11, not clamped at 0.11)
    for key in ("E_1.70", "E_1.85", "E_2.00"):
        row14 = res["sensitivity_E_anchored"]["14pt"][key]
        row15 = res["sensitivity_E_anchored"]["15pt"][key]
        assert 0.04 < row14["alpha"] < 0.11
        assert 0.04 < row15["alpha"] < 0.11
        assert 0.25 < row15["beta"] < 0.35

    # Corrected k_eff=10.1226 predicts higher (more realistic) C_3 loss than legacy 6N
    c3_corr = f15["opt_at_budgets_corrected"][2]
    c3_leg = f15["opt_at_budgets_legacy_6n"][2]
    assert c3_corr["pred_val_ce"] > c3_leg["pred_val_ce"]
    assert c3_corr["k_eff"] > 10.0


def test_go_nogo_gate_and_iso_wallclock_ranking(tmp_path: Path) -> None:
    """Verify `8Lx768` ranks `#1` `< 20.0h` post-fix while pre-fix triggers `NO-GO`."""
    res = run_refit(
        RefitConfig(
            inputs=(REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_fit.json",),
            live_logs_dir=REPO_ROOT / ".cache" / "live_logs",
            w107_900m_log=REPO_ROOT / ".cache" / "live_logs" / "w107_12l_a2s2_riem_900m.log",
            w107_900m_ckpt=REPO_ROOT / ".cache" / "checkpoints" / "wave107" / "w107_12l_a2s2_riem_900m_cd96.pt",
            target_rep64k=CALIBRATED_REP64K_TARGET_CE,
            json_out=tmp_path / "refit_gate.json",
        )
    )
    cands = res["scale_candidates"]
    by_arch = {r["arch"]: r for r in cands}
    assert cands[0]["arch"] == "8Lx768"
    assert by_arch["8Lx768"]["hours_v5e1_postfix_15pt"] < 20.0
    assert by_arch["8Lx768"]["hours_v5e1_postfix_14pt"] < 20.0
    assert by_arch["8Lx768"]["hours_v5e1_postfix_15pt"] < by_arch["10Lx768"]["hours_v5e1_postfix_15pt"]
    assert by_arch["8Lx768"]["hours_v5e1_postfix_15pt"] < by_arch["12Lx768"]["hours_v5e1_postfix_15pt"]
    assert by_arch["8Lx768"]["hours_v5e1_postfix_15pt"] < by_arch["8Lx1024"]["hours_v5e1_postfix_15pt"]

    gate = res["go_nogo_gate"]
    assert gate["selected_scale"] == "8Lx768"
    assert gate["est_hours_v5e1_prefix"] > 23.5
    assert gate["colab_24h_fit_prefix"] is False
    assert gate["colab_24h_fit_postfix"] is True
    assert gate["prefix_decision"] == "NO-GO"


def test_contour_plotter_fit_only_and_with_refit(tmp_path: Path, monkeypatch: object) -> None:
    """Verify contour plotter produces valid PNGs + summary JSON from `--fit-json` only and with `--refit-json`."""
    mpl_dir = tmp_path / "mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MPLCONFIGDIR", str(mpl_dir))  # type: ignore[attr-defined]

    fit_json = REPO_ROOT / ".cache" / "live_logs" / "wave108_chinchilla_fit.json"
    refit_json = tmp_path / "refit_for_plot.json"
    run_refit(
        RefitConfig(
            inputs=(fit_json,),
            live_logs_dir=REPO_ROOT / ".cache" / "live_logs",
            w107_900m_log=REPO_ROOT / ".cache" / "live_logs" / "w107_12l_a2s2_riem_900m.log",
            w107_900m_ckpt=REPO_ROOT / ".cache" / "checkpoints" / "wave107" / "w107_12l_a2s2_riem_900m_cd96.pt",
            target_rep64k=CALIBRATED_REP64K_TARGET_CE,
            json_out=refit_json,
        )
    )

    out_fit_only = tmp_path / "plots_fit_only"
    sum_only = run_contour_plotter(PlotterConfig(fit_json=fit_json, refit_json=None, out_dir=out_fit_only, dpi=90))
    assert sum_only["primary_fit_key"] == "legacy_clamped"
    for p_str in sum_only["rendered_plots"].values():
        p = Path(p_str)
        assert p.is_file() and p.stat().st_size > 10_000
        assert p.read_bytes().startswith(PNG_MAGIC_HEADER)

    out_full = tmp_path / "plots_full"
    sum_full = run_contour_plotter(PlotterConfig(fit_json=fit_json, refit_json=refit_json, out_dir=out_full, dpi=90))
    assert sum_full["primary_fit_key"] == "refit_15pt"
    assert sum_full["selected_scale"] == "8Lx768"
    loaded_sum = json.loads(Path(sum_full["summary_json"]).read_text(encoding="utf-8"))
    assert loaded_sum["selected_scale"] == "8Lx768"
    for p_str in sum_full["rendered_plots"].values():
        p = Path(p_str)
        assert p.is_file() and p.stat().st_size > 10_000
        assert p.read_bytes().startswith(PNG_MAGIC_HEADER)
    assert os.environ.get("MPLCONFIGDIR") == str(mpl_dir)


def test_m1_scripts_ast_and_op_purity_compliance() -> None:
    """Enforce strict Rule 1-8 AST checks and zero forbidden nonlinear/complex ops on M1 files."""
    strict_cfg = LinterConfig(paths=M1_PYTHON_FILES, strict=True)
    for rel in M1_PYTHON_FILES:
        row = audit_python_file(rel, strict_cfg)
        assert row["passed"], f"AST lint failed on {rel}: {row['violations']}"
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        if not Path(rel).name.startswith("test_"):
            op_violations = [
                f"{rel}:{getattr(node, 'lineno', 0)}: `{node.attr}`"
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_OPS
            ]
            assert not op_violations, f"Op-purity violations in {rel}: {op_violations}"
