"""Snapshot consistency tests for manuscript rendering."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.eval.render_publication_manuscript import render_publication_manuscript


def test_manuscript_uses_current_results_without_unresolved_placeholders(
    tmp_path: Path,
) -> None:
    operational_path = Path("results/benchmark_summary_1200.json")
    significance_path = Path("results/causal_significance_summary.json")
    operational = json.loads(operational_path.read_text(encoding="utf-8"))
    significance = json.loads(significance_path.read_text(encoding="utf-8"))

    output = render_publication_manuscript(
        operational_path,
        Path("results/causal_benchmark_summary_4950.json"),
        significance_path,
        Path("paper/manuscript.template.md"),
        tmp_path / "manuscript.md",
        tmp_path / "tables",
        "gpt-6-astra",
    )
    content = output.read_text(encoding="utf-8")

    assert f"{operational['total_traces_processed']:,}" in content
    assert f"{significance['paired_significance']['stratified']['pct_increase']:.2f}" in content
    assert re.search(r"\{\{[a-z0-9_]+\}\}", content) is None
    assert "preregistered" not in content
    for name in (
        "operational_metrics.md",
        "causal_metrics.md",
        "paired_inference.md",
        "factual_anchoring.md",
    ):
        assert (tmp_path / "tables" / name).exists()
