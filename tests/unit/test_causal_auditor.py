"""Tests for descriptive metrics over canonical causal records."""

from __future__ import annotations

from src.eval.causal_auditor import audit_causal_records, generate_causal_report
from src.eval.causal_data import CausalEvaluationRecord


def _record(
    custom_id: str,
    contract_valid: bool,
    l1_correct: bool,
    l2_correct: bool,
    l1_error: float | None,
    l2_error: float | None,
    l3_error: float | None,
) -> CausalEvaluationRecord:
    return CausalEvaluationRecord(
        custom_id=custom_id,
        methodology="stratified",
        scenario_key="scenario-1",
        template="confounding_fork",
        effort="low",
        contract_valid=contract_valid,
        l1_direction_correct=l1_correct,
        l1_error=l1_error,
        l2_direction_correct=l2_correct,
        l2_effect_true=0.0,
        l2_effect_pred=l2_error,
        l2_error=l2_error,
        x_observed=0.0,
        y_observed=0.0,
        x_counterfactual=1.0,
        y_counterfactual=1.0,
        y_cf_pred=1.0 + l3_error if l3_error is not None else None,
        l3_error=l3_error,
    )


def test_auditor_separates_contract_and_numeric_denominators() -> None:
    records = (
        _record("valid-1", True, True, True, 0.2, 0.1, 0.1),
        _record("valid-2", True, False, False, 0.4, 0.3, None),
        _record("invalid-contract", False, False, False, None, None, None),
    )
    slices = audit_causal_records(records, "stratified")
    low = slices["low"]

    assert low.total_traces == 3
    assert low.valid_contract_traces == 2
    assert low.l1_direction_accuracy == 0.5
    assert low.l2_direction_accuracy == 0.5
    assert low.l1_mae == 0.3
    assert low.l2_mae == 0.2
    assert low.l3_valid_traces == 1
    assert low.l3_accuracy_tol_02 == 0.5
    assert low.l3_mae == 0.1
    assert "l3_counterfactual_errors" not in low.summary_dict()


def test_report_is_descriptive_and_uses_dynamic_totals() -> None:
    records = (_record("valid", True, True, True, 0.2, 0.1, 0.1),)
    stratified = audit_causal_records(records, "stratified")
    live = audit_causal_records((), "live_5k")

    report = generate_causal_report(stratified, live, "synthetic-model")

    assert "N = 1 trazas" in report
    assert "synthetic-model" in report
    assert "error absoluto medio" in report
    assert "Overthinking Tax" not in report
    assert "L3 válidas" in report
