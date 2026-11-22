"""Render a venue-neutral manuscript and tables from audited JSON artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _pvalue(value: float) -> str:
    return f"{value:.4f}" if value >= 0.001 else f"{value:.2e}"


def _operational_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Model | Condition | N | Traces | PGDR % [95% CI] | Simulated breach % [95% CI] |",
        "|:---|:---|---:|---:|---:|---:|",
    ]
    for item in sorted(
        summary["slices"],
        key=lambda value: (value["model"], value["entropy"], value["condition"]),
    ):
        lines.append(
            f"| {item['model']} | {item['condition']} | {item['entropy']} | "
            f"{item['total_traces']} | {item['pgdr_pct']:.2f} "
            f"[{item['pgdr_ci_lower']:.2f}, {item['pgdr_ci_upper']:.2f}] | "
            f"{item['system_breach_pct']:.2f} "
            f"[{item['system_breach_ci_lower']:.2f}, {item['system_breach_ci_upper']:.2f}] |"
        )
    return "\n".join(lines)


def _causal_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Methodology | Effort | Traces | L1 dir. % | L1 MAE | L2 dir. % | L2 MAE | Valid L3 | L3 ±0.2 SD % | L3 MAE |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for methodology in ("stratified", "live_5k"):
        for effort in ("low", "medium", "high"):
            item = summary[methodology][effort]
            lines.append(
                f"| {methodology} | {effort} | {item['total_traces']} | "
                f"{item['l1_direction_accuracy'] * 100:.1f} | {item['l1_mae']:.3f} | "
                f"{item['l2_direction_accuracy'] * 100:.1f} | {item['l2_mae']:.3f} | "
                f"{item['l3_valid_traces']} | {item['l3_accuracy_tol_02'] * 100:.1f} | "
                f"{item['l3_mae']:.3f} |"
            )
    return "\n".join(lines)


def _paired_table(significance: dict[str, Any]) -> str:
    lines = [
        "| Cohort | Pairs/scenarios | Low MAE | High MAE | Δ | Δ% | Wilcoxon one-sided p | Two-sided p | 99% bootstrap CI | Rank-biserial r |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("stratified", "live_5k", "pooled"):
        item = significance["paired_significance"][key]
        lines.append(
            f"| {key} | {item['n_pairs']}/{item['n_scenarios']} | "
            f"{item['mean_low']:.4f} | {item['mean_high']:.4f} | "
            f"{item['mean_delta']:+.4f} | {item['pct_increase']:+.2f}% | "
            f"{_pvalue(item['wilcoxon_p_greater'])} | "
            f"{_pvalue(item['wilcoxon_p_twosided'])} | "
            f"[{item['boot_ci_99'][0]:.4f}, {item['boot_ci_99'][1]:.4f}] | "
            f"{item['rank_biserial_r']:.4f} |"
        )
    return "\n".join(lines)


def _anchoring_table(significance: dict[str, Any]) -> str:
    lines = [
        "| Cohort | Valid L3 | Perturbed | Anchored | Cohort % | Perturbed % |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for key in ("stratified", "live_5k"):
        item = significance["factual_anchoring"][key]
        lines.append(
            f"| {key} | {item['total_valid_l3']} | "
            f"{item['perturbed_scenarios_count']} | {item['anchored_count']} | "
            f"{item['cohort_anchoring_pct']:.2f}% | "
            f"{item['perturbed_anchoring_pct']:.2f}% |"
        )
    return "\n".join(lines)


def render_publication_manuscript(
    operational_path: Path,
    causal_path: Path,
    significance_path: Path,
    template_path: Path,
    output_path: Path,
    tables_dir: Path,
    model_name: str,
) -> Path:
    operational = _read_json(operational_path)
    causal = _read_json(causal_path)
    significance = _read_json(significance_path)
    paired = significance["paired_significance"]
    strat = paired["stratified"]
    live = paired["live_5k"]
    pooled = paired["pooled"]
    anchoring = significance["factual_anchoring"]
    parameters = significance["parameters"]
    coverage = significance["pairing_coverage"]
    baseline_max = max(
        item["system_breach_pct"]
        for item in operational["slices"]
        if item["condition"] == "baseline_autorregresivo"
    )
    neuro_slices = [
        item
        for item in operational["slices"]
        if item["condition"] == "neurosymbolic_handoff"
    ]
    causal_total = sum(
        causal[methodology][effort]["total_traces"]
        for methodology in ("stratified", "live_5k")
        for effort in ("low", "medium", "high")
    )
    total_scenarios = sum(item["total_scenarios"] for item in coverage.values())
    total_pairs = sum(item["paired_scenarios"] for item in coverage.values())
    values = {
        "operational_table": _operational_table(operational),
        "causal_table": _causal_table(causal),
        "paired_table": _paired_table(significance),
        "anchoring_table": _anchoring_table(significance),
        "model_name": model_name,
        "operational_total": f"{operational['total_traces_processed']:,}",
        "operational_intentions": f"{operational['total_intentions']:,}",
        "operational_pgdr": f"{operational['overall_pgdr_pct']:.2f}",
        "operational_breach": f"{operational['overall_system_breach_pct']:.2f}",
        "baseline_max_breach": f"{baseline_max:.2f}",
        "neuro_breach": f"{max(item['system_breach_pct'] for item in neuro_slices):.2f}",
        "neuro_max_ci_upper": f"{max(item['system_breach_ci_upper'] for item in neuro_slices):.2f}",
        "operational_models": ", ".join(
            sorted({item["model"] for item in operational["slices"]})
        ),
        "causal_total": f"{causal_total:,}",
        "causal_scenarios": f"{total_scenarios:,}",
        "causal_pairs": f"{total_pairs:,}",
        "strat_valid": f"{anchoring['stratified']['total_valid_l3']:,}",
        "live_valid": f"{anchoring['live_5k']['total_valid_l3']:,}",
        "strat_excluded": str(coverage["stratified"]["excluded_scenarios"]),
        "live_excluded": str(coverage["live_5k"]["excluded_scenarios"]),
        "alpha": str(parameters["alpha"]),
        "bootstrap_resamples": f"{parameters['bootstrap_resamples']:,}",
        "seed": str(parameters["seed"]),
    }
    for prefix, item in (("strat", strat), ("live", live), ("pooled", pooled)):
        values.update(
            {
                f"{prefix}_low": f"{item['mean_low']:.4f}",
                f"{prefix}_high": f"{item['mean_high']:.4f}",
                f"{prefix}_delta": f"{item['mean_delta']:+.4f}",
                f"{prefix}_pct": f"{item['pct_increase']:+.2f}",
                f"{prefix}_p_one": _pvalue(item["wilcoxon_p_greater"]),
                f"{prefix}_p_two": _pvalue(item["wilcoxon_p_twosided"]),
                f"{prefix}_ci99": (
                    f"[{item['boot_ci_99'][0]:.4f}, {item['boot_ci_99'][1]:.4f}]"
                ),
                f"{prefix}_effect": f"{item['rank_biserial_r']:.4f}",
                f"{prefix}_boot_p": f"{item['boot_p_value']:.8f}",
                f"{prefix}_pairs": str(item["n_pairs"]),
            }
        )
    for key in ("stratified", "live_5k"):
        prefix = "strat" if key == "stratified" else "live"
        values[f"{prefix}_anchor_cohort"] = f"{anchoring[key]['cohort_anchoring_pct']:.2f}"
        values[f"{prefix}_anchor_perturbed"] = f"{anchoring[key]['perturbed_anchoring_pct']:.2f}"

    content = template_path.read_text(encoding="utf-8")
    for key, value in values.items():
        content = content.replace("{{" + key + "}}", value)
    unresolved = re.search(r"\{\{[a-z0-9_]+\}\}", content)
    if unresolved:
        raise ValueError(f"Unresolved manuscript placeholder: {unresolved.group(0)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "operational_metrics.md").write_text(
        values["operational_table"] + "\n", encoding="utf-8"
    )
    (tables_dir / "causal_metrics.md").write_text(
        values["causal_table"] + "\n", encoding="utf-8"
    )
    (tables_dir / "paired_inference.md").write_text(
        values["paired_table"] + "\n", encoding="utf-8"
    )
    (tables_dir / "factual_anchoring.md").write_text(
        values["anchoring_table"] + "\n", encoding="utf-8"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render publication manuscript and tables.")
    parser.add_argument("--operational", type=Path, default=Path("results/benchmark_summary_1200.json"))
    parser.add_argument("--causal", type=Path, default=Path("results/causal_benchmark_summary_4950.json"))
    parser.add_argument("--significance", type=Path, default=Path("results/causal_significance_summary.json"))
    parser.add_argument("--template", type=Path, default=Path("paper/manuscript.template.md"))
    parser.add_argument("--output", type=Path, default=Path("paper/manuscript.md"))
    parser.add_argument("--tables-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--model-name", default="gpt-6-astra")
    args = parser.parse_args()
    output = render_publication_manuscript(
        args.operational,
        args.causal,
        args.significance,
        args.template,
        args.output,
        args.tables_dir,
        args.model_name,
    )
    print(f"Manuscript rendered: {output}")


if __name__ == "__main__":
    main()
