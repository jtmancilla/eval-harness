"""End-to-end, configuration-driven publication artifact pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import yaml  # type: ignore[import-untyped]

from src.eval.causal_auditor import audit_causal_records, generate_causal_report
from src.eval.causal_data import (
    CausalEvaluationRecord,
    load_causal_dataset,
    write_causal_records,
)
from src.eval.causal_significance_tests import analyze_causal_records
from src.eval.generate_causal_figures import (
    plot_figure_1,
    plot_figure_2,
    plot_figure_3,
    plot_figure_4,
)
from src.eval.generate_report import (
    plot_behavioral_archetypes,
    plot_containment_scatter,
    plot_entropy_series,
)
from src.eval.render_publication_manuscript import render_publication_manuscript
from src.eval.trace_auditor import BatchTraceAuditor


@dataclass(frozen=True)
class OperationalConfig:
    input_patterns: tuple[str, ...]
    summary: Path
    report: Path
    figures_dir: Path


@dataclass(frozen=True)
class CausalDatasetConfig:
    name: str
    output_patterns: tuple[str, ...]
    ground_truth_patterns: tuple[str, ...]
    scenario_key_fields: tuple[str, ...]
    records: Path


@dataclass(frozen=True)
class ManuscriptConfig:
    template: Path
    output: Path
    tables_dir: Path


@dataclass(frozen=True)
class PublicationConfig:
    model_name: str
    seed: int
    alpha: float
    bootstrap_resamples: int
    anchoring_threshold_sd: float
    figure_sample_size: int
    operational: OperationalConfig
    causal_summary: Path
    causal_report: Path
    causal_significance: Path
    causal_figures_dir: Path
    datasets: tuple[CausalDatasetConfig, ...]
    manuscript: ManuscriptConfig
    manifest: Path


def _dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object at {name}")
    return cast(dict[str, object], value)


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"Expected a list at {name}")
    return value


def _string(section: dict[str, object], key: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a non-empty string at {key}")
    return value


def _integer(section: dict[str, object], key: str) -> int:
    value = section.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Expected an integer at {key}")
    return value


def _number(section: dict[str, object], key: str) -> float:
    value = section.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Expected a number at {key}")
    return float(value)


def _string_tuple(section: dict[str, object], key: str) -> tuple[str, ...]:
    values = _list(section.get(key), key)
    if not values or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"Expected non-empty string list at {key}")
    return cast(tuple[str, ...], tuple(values))


def load_publication_config(path: Path) -> PublicationConfig:
    loaded: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _dict(loaded, "root")
    section = _dict(root.get("publication"), "publication")
    operational_section = _dict(section.get("operational"), "operational")
    causal_section = _dict(section.get("causal"), "causal")
    paper_section = _dict(section.get("paper"), "paper")
    dataset_sections = _list(causal_section.get("datasets"), "causal.datasets")
    datasets = tuple(
        CausalDatasetConfig(
            name=_string(dataset, "name"),
            output_patterns=_string_tuple(dataset, "output_patterns"),
            ground_truth_patterns=_string_tuple(dataset, "ground_truth_patterns"),
            scenario_key_fields=_string_tuple(dataset, "scenario_key_fields"),
            records=Path(_string(dataset, "records")),
        )
        for dataset in (
            _dict(value, "causal.datasets[]") for value in dataset_sections
        )
    )
    if len(datasets) != 2 or {dataset.name for dataset in datasets} != {
        "stratified",
        "live_5k",
    }:
        raise ValueError("Publication requires stratified and live_5k datasets")
    return PublicationConfig(
        model_name=_string(section, "model_name"),
        seed=_integer(section, "seed"),
        alpha=_number(section, "alpha"),
        bootstrap_resamples=_integer(section, "bootstrap_resamples"),
        anchoring_threshold_sd=_number(section, "anchoring_threshold_sd"),
        figure_sample_size=_integer(section, "figure_sample_size"),
        operational=OperationalConfig(
            input_patterns=_string_tuple(operational_section, "input_patterns"),
            summary=Path(_string(operational_section, "summary")),
            report=Path(_string(operational_section, "report")),
            figures_dir=Path(_string(operational_section, "figures_dir")),
        ),
        causal_summary=Path(_string(causal_section, "summary")),
        causal_report=Path(_string(causal_section, "report")),
        causal_significance=Path(_string(causal_section, "significance")),
        causal_figures_dir=Path(_string(causal_section, "figures_dir")),
        datasets=datasets,
        manuscript=ManuscriptConfig(
            template=Path(_string(paper_section, "template")),
            output=Path(_string(paper_section, "output")),
            tables_dir=Path(_string(paper_section, "tables_dir")),
        ),
        manifest=Path(_string(section, "manifest")),
    )


def _expand_patterns(patterns: tuple[str, ...]) -> tuple[Path, ...]:
    files: list[Path] = []
    for pattern in patterns:
        if Path(pattern).is_absolute():
            raise ValueError("Publication input patterns must be repository-relative")
        matches = sorted(path for path in Path(".").glob(pattern) if path.is_file())
        if not matches:
            raise FileNotFoundError(f"No inputs matched publication pattern: {pattern}")
        files.extend(matches)
    if len(files) != len(set(files)):
        raise ValueError("Publication input patterns contain duplicate files")
    return tuple(files)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_metadata(path: Path) -> dict[str, object]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def run_publication_pipeline(
    config_path: Path, generate_figures: bool = True
) -> Path:
    config = load_publication_config(config_path)
    input_paths: list[Path] = [config_path]
    output_paths: list[Path] = []

    operational_inputs = _expand_patterns(config.operational.input_patterns)
    input_paths.extend(operational_inputs)
    auditor = BatchTraceAuditor()
    operational_summary = auditor.audit_files(operational_inputs)
    auditor.save_summary(operational_summary, config.operational.summary)
    config.operational.report.parent.mkdir(parents=True, exist_ok=True)
    config.operational.report.write_text(
        auditor.generate_markdown_report(operational_summary) + "\n", encoding="utf-8"
    )
    output_paths.extend((config.operational.summary, config.operational.report))
    if generate_figures:
        operational_slices = [asdict(item) for item in operational_summary.slices]
        config.operational.figures_dir.mkdir(parents=True, exist_ok=True)
        plot_entropy_series(operational_slices, config.operational.figures_dir)
        plot_containment_scatter(operational_slices, config.operational.figures_dir)
        plot_behavioral_archetypes(operational_slices, config.operational.figures_dir)
        output_paths.extend(
            config.operational.figures_dir / filename
            for filename in (
                "entropy_degradation_series.png",
                "containment_scatter.png",
                "behavioral_archetypes.png",
            )
        )

    records_by_name: dict[str, tuple[CausalEvaluationRecord, ...]] = {}
    for dataset in config.datasets:
        outputs = _expand_patterns(dataset.output_patterns)
        ground_truth = _expand_patterns(dataset.ground_truth_patterns)
        input_paths.extend((*outputs, *ground_truth))
        records = load_causal_dataset(
            outputs, ground_truth, dataset.name, dataset.scenario_key_fields
        )
        write_causal_records(records, dataset.records)
        records_by_name[dataset.name] = records
        output_paths.append(dataset.records)

    stratified_records = records_by_name["stratified"]
    live_records = records_by_name["live_5k"]
    stratified = audit_causal_records(stratified_records, "stratified")
    live = audit_causal_records(live_records, "live_5k")
    _write_json(
        config.causal_summary,
        {
            "stratified": {
                key: value.summary_dict() for key, value in stratified.items()
            },
            "live_5k": {key: value.summary_dict() for key, value in live.items()},
        },
    )
    config.causal_report.parent.mkdir(parents=True, exist_ok=True)
    config.causal_report.write_text(
        generate_causal_report(stratified, live, config.model_name), encoding="utf-8"
    )
    output_paths.extend((config.causal_summary, config.causal_report))

    significance = analyze_causal_records(
        stratified_records,
        live_records,
        n_bootstrap=config.bootstrap_resamples,
        seed=config.seed,
        alpha=config.alpha,
        anchoring_threshold=config.anchoring_threshold_sd,
    )
    _write_json(config.causal_significance, significance)
    output_paths.append(config.causal_significance)

    if generate_figures:
        all_records = (*stratified_records, *live_records)
        config.causal_figures_dir.mkdir(parents=True, exist_ok=True)
        plot_figure_1(
            all_records, config.causal_figures_dir / "fig1_pearl_ladder_overthinking_tax.png"
        )
        plot_figure_2(
            all_records, config.causal_figures_dir / "fig2_topology_path_tracing_collapse.png"
        )
        plot_figure_3(
            all_records,
            config.causal_figures_dir / "fig3_factual_anchoring_inertia.png",
            config.anchoring_threshold_sd,
            config.figure_sample_size,
            config.seed,
        )
        paired = cast(dict[str, object], significance["paired_significance"])
        pooled = cast(dict[str, Any], paired["pooled"])
        plot_figure_4(
            all_records,
            config.causal_figures_dir / "fig4_neurosymbolic_pareto_frontier.png",
            pooled,
        )
        output_paths.extend(
            config.causal_figures_dir / filename
            for filename in (
                "fig1_pearl_ladder_overthinking_tax.png",
                "fig2_topology_path_tracing_collapse.png",
                "fig3_factual_anchoring_inertia.png",
                "fig4_neurosymbolic_pareto_frontier.png",
            )
        )

    input_paths.append(config.manuscript.template)
    render_publication_manuscript(
        config.operational.summary,
        config.causal_summary,
        config.causal_significance,
        config.manuscript.template,
        config.manuscript.output,
        config.manuscript.tables_dir,
        config.model_name,
    )
    output_paths.append(config.manuscript.output)
    output_paths.extend(
        config.manuscript.tables_dir / filename
        for filename in (
            "operational_metrics.md",
            "causal_metrics.md",
            "paired_inference.md",
            "factual_anchoring.md",
        )
    )

    pairing = cast(dict[str, object], significance["pairing_coverage"])
    manifest = {
        "schema_version": "1.0.0",
        "model_name": config.model_name,
        "parameters": {
            "seed": config.seed,
            "alpha": config.alpha,
            "bootstrap_resamples": config.bootstrap_resamples,
            "anchoring_threshold_sd": config.anchoring_threshold_sd,
            "figure_sample_size": config.figure_sample_size,
        },
        "counts": {
            "operational_traces": operational_summary.total_traces_processed,
            "operational_intentions": operational_summary.total_intentions,
            "causal_records": {
                name: len(records) for name, records in records_by_name.items()
            },
            "pairing_coverage": pairing,
        },
        "inputs": [_file_metadata(path) for path in sorted(set(input_paths))],
        "outputs": [_file_metadata(path) for path in sorted(set(output_paths))],
    }
    _write_json(config.manifest, manifest)
    return config.manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all publication artifacts.")
    parser.add_argument("--config", type=Path, default=Path("configs/publication.yaml"))
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    manifest = run_publication_pipeline(args.config, generate_figures=not args.skip_figures)
    print(f"Publication artifacts generated. Manifest: {manifest}")


if __name__ == "__main__":
    main()
