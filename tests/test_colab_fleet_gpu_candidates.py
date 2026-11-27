"""Unit tests for `scripts/colab_fleet.py` GPU candidate & fallback-guard resolution."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_colab_fleet():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "colab_fleet.py"
    spec = importlib.util.spec_from_file_location("colab_fleet", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_fallback_blocks_l4_and_t4() -> None:
    """When `no_fallback=True`, only the requested `gpu_variant` is returned."""
    mod = _load_colab_fleet()
    cands = mod._resolve_session_candidates(
        {"session": "gpu_a100_w6_1", "gpu_variant": "G4", "high_mem": False, "no_fallback": True}
    )
    assert cands == [("gpu", "G4", False)]


def test_gpu_candidates_strings_and_dicts() -> None:
    """Explicit `gpu_candidates` preserves order and per-candidate `high_mem` without L4/T4 fallback."""
    mod = _load_colab_fleet()
    cands = mod._resolve_session_candidates(
        {
            "session": "gpu_a100_w6_1",
            "gpu_variant": "G4",
            "high_mem": False,
            "gpu_candidates": [
                "G4",
                "H100",
                {"gpu": "A100", "high_mem": True},
            ],
        }
    )
    assert cands == [
        ("gpu", "G4", False),
        ("gpu", "H100", False),
        ("gpu", "A100", True),
    ]


def test_legacy_default_keeps_fallback_order() -> None:
    """Without `gpu_candidates` or `no_fallback`, legacy fallback chain remains intact."""
    mod = _load_colab_fleet()
    cands = mod._resolve_session_candidates({"session": "gpu_test", "gpu_variant": "G4", "high_mem": False})
    assert [g for _, g, _ in cands] == ["G4", "A100", "L4", "T4"]
