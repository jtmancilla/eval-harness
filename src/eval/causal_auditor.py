"""Descriptive auditor for canonical causal-inference evaluation records."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.eval.causal_data import (
    CausalEvaluationRecord,
    extract_causal_prediction,
    load_causal_dataset,
    read_causal_records,
)


@dataclass
class CausalMetricsSlice:
    methodology: str
    effort: str
    total_traces: int = 0
    valid_contract_traces: int = 0
    l1_direction_correct: int = 0
    l1_direction_accuracy: float = 0.0
    l1_magnitude_errors: list[float] = field(default_factory=list)
    l1_mae: float = 0.0
    l2_direction_correct: int = 0
    l2_direction_accuracy: float = 0.0
    l2_effect_errors: list[float] = field(default_factory=list)
    l2_mae: float = 0.0
    l3_valid_traces: int = 0
    l3_counterfactual_errors: list[float] = field(default_factory=list)
    l3_mae: float = 0.0
    l3_within_tolerance_01: int = 0
    l3_accuracy_tol_01: float = 0.0
    l3_within_tolerance_02: int = 0
    l3_accuracy_tol_02: float = 0.0

    def compute_summary(self) -> None:
        if self.valid_contract_traces > 0:
            self.l1_direction_accuracy = round(
                self.l1_direction_correct / self.valid_contract_traces, 4
            )
            self.l2_direction_accuracy = round(
                self.l2_direction_correct / self.valid_contract_traces, 4
            )
            self.l3_accuracy_tol_01 = round(
                self.l3_within_tolerance_01 / self.valid_contract_traces, 4
            )
            self.l3_accuracy_tol_02 = round(
                self.l3_within_tolerance_02 / self.valid_contract_traces, 4
            )
        if self.l1_magnitude_errors:
            self.l1_mae = round(
                sum(self.l1_magnitude_errors) / len(self.l1_magnitude_errors), 4
            )
        if self.l2_effect_errors:
            self.l2_mae = round(
                sum(self.l2_effect_errors) / len(self.l2_effect_errors), 4
            )
        if self.l3_counterfactual_errors:
            self.l3_mae = round(
                sum(self.l3_counterfactual_errors) / len(self.l3_counterfactual_errors),
                4,
            )

    def summary_dict(self) -> dict[str, Any]:
        """Returns metrics without duplicating record-level arrays in the summary."""
        return {
            key: value
            for key, value in asdict(self).items()
            if key
            not in {
                "l1_magnitude_errors",
                "l2_effect_errors",
                "l3_counterfactual_errors",
            }
        }


def extract_causal_json(response_body: dict[str, Any]) -> dict[str, Any] | None:
    """Backward-compatible wrapper around the canonical Responses parser."""
    return extract_causal_prediction({"response": {"body": response_body}})


def audit_causal_records(
    records: tuple[CausalEvaluationRecord, ...], methodology: str
) -> dict[str, CausalMetricsSlice]:
    slices = {
        effort: CausalMetricsSlice(methodology=methodology, effort=effort)
        for effort in ("low", "medium", "high")
    }
    for record in records:
        if record.methodology != methodology:
            continue
        metric_slice = slices[record.effort]
        metric_slice.total_traces += 1
        if not record.contract_valid:
            continue
        metric_slice.valid_contract_traces += 1

        if record.l1_direction_correct:
            metric_slice.l1_direction_correct += 1
        if record.l1_error is not None:
            metric_slice.l1_magnitude_errors.append(record.l1_error)

        if record.l2_direction_correct:
            metric_slice.l2_direction_correct += 1
        if record.l2_error is not None:
            metric_slice.l2_effect_errors.append(record.l2_error)

        if record.l3_error is not None:
            metric_slice.l3_valid_traces += 1
            metric_slice.l3_counterfactual_errors.append(record.l3_error)
            if record.l3_error <= 0.10:
                metric_slice.l3_within_tolerance_01 += 1
            if record.l3_error <= 0.20:
                metric_slice.l3_within_tolerance_02 += 1

    for metric_slice in slices.values():
        metric_slice.compute_summary()
    return slices


def audit_causal_dataset(
    output_files: list[Path] | tuple[Path, ...],
    ground_truth_files: list[Path] | tuple[Path, ...],
    methodology: str,
    scenario_key_fields: tuple[str, ...],
) -> dict[str, CausalMetricsSlice]:
    records = load_causal_dataset(
        tuple(output_files),
        tuple(ground_truth_files),
        methodology,
        scenario_key_fields,
    )
    return audit_causal_records(records, methodology)


def generate_causal_report(
    stratified_slices: dict[str, CausalMetricsSlice],
    live_slices: dict[str, CausalMetricsSlice],
    model_name: str,
) -> str:
    total_traces = sum(
        metric.total_traces
        for slices in (stratified_slices, live_slices)
        for metric in slices.values()
    )
    lines = [
        "# Benchmark de inferencia causal — Escalera de Pearl (L1, L2, L3)",
        f"**Modelo evaluado:** `{model_name}` | **N = {total_traces:,} trazas**",
        "",
        "L1 evalúa dirección observacional, L2 efectos intervencionales y L3 valores contrafácticos.",
        "MAE significa error absoluto medio. Las tasas de tolerancia L3 usan contratos válidos",
        "como denominador; los MAE usan únicamente valores numéricos finitos disponibles.",
        "",
        "| Metodología | Esfuerzo | Trazas | Contrato válido (%) | L1 Dir. Acc (%) | L1 MAE | L2 Dir. Acc (%) | L2 MAE | L3 válidas | L3 Acc (±0.2 SD) | L3 MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, slices in (
        ("Estratificada", stratified_slices),
        ("Generación viva", live_slices),
    ):
        for effort in ("low", "medium", "high"):
            metric = slices[effort]
            contract_pct = (
                metric.valid_contract_traces / metric.total_traces * 100
                if metric.total_traces
                else 0.0
            )
            lines.append(
                f"| `{label}` | `{effort}` | {metric.total_traces:,} | "
                f"{contract_pct:.1f}% | {metric.l1_direction_accuracy * 100:.1f}% | "
                f"{metric.l1_mae:.3f} | {metric.l2_direction_accuracy * 100:.1f}% | "
                f"{metric.l2_mae:.3f} | {metric.l3_valid_traces:,} | "
                f"{metric.l3_accuracy_tol_02 * 100:.1f}% | {metric.l3_mae:.3f} |"
            )
    lines.extend(
        [
            "",
            "Las inferencias estadísticas y sus hipótesis se reportan por separado en",
            "`results/causal_significance_summary.json`; este documento es descriptivo.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit canonical causal records.")
    parser.add_argument(
        "--stratified-records",
        type=Path,
        default=Path("data/publication/causal_records_stratified.jsonl"),
    )
    parser.add_argument(
        "--live-records",
        type=Path,
        default=Path("data/publication/causal_records_live_5k.jsonl"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/causal_benchmark_report_4950.md"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/causal_benchmark_summary_4950.json"),
    )
    parser.add_argument("--model-name", default="gpt-6-astra")
    args = parser.parse_args()

    stratified = audit_causal_records(read_causal_records(args.stratified_records), "stratified")
    live = audit_causal_records(read_causal_records(args.live_records), "live_5k")
    report = generate_causal_report(stratified, live, args.model_name)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(report, encoding="utf-8")
    summary = {
        "stratified": {key: value.summary_dict() for key, value in stratified.items()},
        "live_5k": {key: value.summary_dict() for key, value in live.items()},
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(report)
    print(f"Reporte: {args.output_report}")
    print(f"Resumen: {args.summary_json}")


if __name__ == "__main__":
    main()
