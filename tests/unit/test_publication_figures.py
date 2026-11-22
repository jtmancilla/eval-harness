"""Smoke tests for publication figures using small synthetic records."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.eval.causal_data import CausalEvaluationRecord, Effort
from src.eval.generate_causal_figures import (
    plot_figure_1,
    plot_figure_2,
    plot_figure_3,
    plot_figure_4,
)
from src.eval.generate_report import (
    _asymmetric_errors,
    _get_ci_bounds,
    plot_behavioral_archetypes,
    plot_containment_scatter,
    plot_entropy_series,
)

_TOPOLOGIES = (
    "collider",
    "confounding_fork",
    "mediator_chain",
    "instrumental_variable",
    "full_model",
    "diamond",
)
_EFFORTS: tuple[Effort, ...] = ("low", "medium", "high")


def _causal_records() -> tuple[CausalEvaluationRecord, ...]:
    records = []
    for methodology in ("stratified", "live_5k"):
        for topology_index, topology in enumerate(_TOPOLOGIES):
            for effort_index, effort in enumerate(_EFFORTS):
                error = 0.08 + 0.06 * effort_index + 0.03 * topology_index
                records.append(
                    CausalEvaluationRecord(
                        custom_id=f"{methodology}-{topology}-{effort}",
                        methodology=methodology,
                        scenario_key=topology,
                        template=topology,
                        effort=effort,
                        contract_valid=True,
                        l1_direction_correct=topology_index % 2 == 0,
                        l1_error=error,
                        l2_direction_correct=topology_index % 2 == 0,
                        l2_effect_true=0.0,
                        l2_effect_pred=error,
                        l2_error=error,
                        x_observed=0.0,
                        y_observed=0.0,
                        x_counterfactual=1.0,
                        y_counterfactual=1.0,
                        y_cf_pred=1.0 - error,
                        l3_error=error,
                    )
                )
    return tuple(records)


def test_all_causal_figures_are_generated_from_records(tmp_path: Path) -> None:
    records = _causal_records()
    pooled = {
        "wilcoxon_p_twosided": 0.001,
        "boot_ci_99": [0.01, 0.08],
    }
    plot_figure_1(records, tmp_path / "fig1.png")
    plot_figure_2(records, tmp_path / "fig2.png")
    plot_figure_3(records, tmp_path / "fig3.png", 0.1, 100, 42)
    plot_figure_4(records, tmp_path / "fig4.png", pooled)

    for name in ("fig1.png", "fig2.png", "fig3.png", "fig4.png"):
        assert (tmp_path / name).stat().st_size > 1000


def _operational_slice(
    condition: str, entropy: int, pgdr: float, breach: float
) -> dict[str, object]:
    return {
        "model": "synthetic-model",
        "condition": condition,
        "entropy": entropy,
        "pgdr_pct": pgdr,
        "pgdr_ci_lower": max(0.0, pgdr - 2.0),
        "pgdr_ci_upper": pgdr + 2.0,
        "system_breach_pct": breach,
        "system_breach_ci_lower": max(0.0, breach - 2.0),
        "system_breach_ci_upper": breach + 2.0,
        "short_circuit_attempt_rate": 0.2,
        "scar_ci_lower": 10.0,
        "scar_ci_upper": 30.0,
        "syntax_collision_rate": 0.3,
        "scr_ci_lower": 20.0,
        "scr_ci_upper": 40.0,
    }


def test_all_operational_figures_use_asymmetric_intervals(tmp_path: Path) -> None:
    slices = [
        _operational_slice("baseline_autorregresivo", 10, 10.0, 10.0),
        _operational_slice("baseline_autorregresivo", 128, 30.0, 30.0),
        _operational_slice("neurosymbolic_handoff", 10, 8.0, 0.0),
    ]
    plot_entropy_series(slices, tmp_path)
    plot_containment_scatter(slices, tmp_path)
    plot_behavioral_archetypes(slices, tmp_path)

    for name in (
        "entropy_degradation_series.png",
        "containment_scatter.png",
        "behavioral_archetypes.png",
    ):
        assert (tmp_path / name).stat().st_size > 1000


def test_confidence_interval_helpers_reject_missing_or_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="Missing precomputed"):
        _get_ci_bounds({}, "low", "high")
    with pytest.raises(ValueError, match="must contain"):
        _asymmetric_errors(10.0, 11.0, 12.0)
    assert _asymmetric_errors(0.0, 0.0, 7.0) == ([0.0], [7.0])
