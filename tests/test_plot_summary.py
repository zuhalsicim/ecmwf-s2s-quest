"""Regression checks on recorded LOYO CV summary and reproducible SVG artifact."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.plot_summary import OUT_SVG, SUMMARY_JSON, render_summary_svg


def test_loyo_summary_invariants() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    results = summary["results"]
    expected = {"tas_p1", "tas_p2", "mslp_p1", "mslp_p2", "pr_p1", "pr_p2"}
    assert set(results.keys()) == expected
    for key, rec in results.items():
        assert rec["loyo_rpss"] > 0.0, f"{key} LOYO RPSS must be positive"
        stats = rec["live_stats"]
        assert stats["any_nan"] is False
        assert stats["max_sum_err"] < 1.0e-12
        assert abs(sum(stats["mean_by_quintile"]) - 1.0) < 1.0e-3


def test_summary_svg_matches_json() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    expected_svg = render_summary_svg(summary)
    assert OUT_SVG.exists(), "Run scripts/plot_summary.py to generate docs/loyo_rpss_summary.svg"
    assert Path(OUT_SVG).read_text(encoding="utf-8") == expected_svg
