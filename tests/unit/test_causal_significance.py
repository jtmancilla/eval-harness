"""Unit tests for paired causal inference and factual anchoring."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.causal_data import CausalEvaluationRecord, Effort
from src.eval.causal_significance_tests import (
    compute_factual_anchoring,
    compute_paired_significance,
    extract_causal_prediction,
    pair_l3_errors,
)


def _record(
    custom_id: str,
    scenario_key: str,
    effort: Effort,
    y_true: float,
    y_observed: float,
    y_pred: float | None,
    methodology: str = "stratified",
) -> CausalEvaluationRecord:
    return CausalEvaluationRecord(
        custom_id=custom_id,
        methodology=methodology,
        scenario_key=scenario_key,
        template="confounding_fork",
        effort=effort,
        contract_valid=True,
        l1_direction_correct=None,
        l1_error=None,
        l2_direction_correct=None,
        l2_effect_true=None,
        l2_effect_pred=None,
        l2_error=None,
        x_observed=0.0,
        y_observed=y_observed,
        x_counterfactual=1.0,
        y_counterfactual=y_true,
        y_cf_pred=y_pred,
        l3_error=abs(y_pred - y_true) if y_pred is not None else None,
    )


def test_extract_causal_prediction() -> None:
    sample_record = {
        "response": {
            "body": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"L3": {"counterfactual_value": -1.2}}',
                            }
                        ],
                    }
                ]
            }
        }
    }
    extracted = extract_causal_prediction(sample_record)
    assert extracted is not None
    assert extracted["L3"]["counterfactual_value"] == -1.2


def test_compute_paired_significance_positive_effect() -> None:
    rng = np.random.default_rng(123)
    low = list(rng.normal(loc=0.20, scale=0.05, size=100))
    high = [value + abs(float(rng.normal(loc=0.06, scale=0.02))) for value in low]

    result = compute_paired_significance(
        low, high, dataset_name="synthetic_test", n_bootstrap=1000
    )

    assert result.n_pairs == 100
    assert result.mean_delta > 0
    assert result.wilcoxon_p_greater < 0.01
    assert result.wilcoxon_p_twosided < 0.01
    assert result.boot_ci_99[0] > 0
    assert result.significant_one_sided is True
    assert result.significant_two_sided is True


def test_compute_paired_significance_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="identical length"):
        compute_paired_significance([0.1, 0.2], [0.1], dataset_name="test")


def test_zero_differences_have_no_significance_or_zero_probability() -> None:
    result = compute_paired_significance(
        [0.2] * 20, [0.2] * 20, dataset_name="zero", n_bootstrap=100
    )
    assert result.wilcoxon_p_greater == 1.0
    assert result.wilcoxon_p_twosided == 1.0
    assert result.boot_p_value == pytest.approx(1.0)
    assert result.significant_one_sided is False
    assert result.significant_two_sided is False


def test_bootstrap_uses_add_one_correction_for_always_positive_delta() -> None:
    result = compute_paired_significance(
        [0.1] * 20, [0.3] * 20, dataset_name="positive", n_bootstrap=100
    )
    assert result.boot_p_value == pytest.approx(1 / 101)


def test_pairing_reports_exclusions_and_rejects_duplicate_efforts() -> None:
    records = (
        _record("a-low", "a", "low", 1.0, 0.0, 0.9),
        _record("a-high", "a", "high", 1.0, 0.0, 0.8),
        _record("b-low", "b", "low", 1.0, 0.0, 0.9),
        _record("b-high", "b", "high", 1.0, 0.0, None),
    )
    low, high, coverage = pair_l3_errors(records, "stratified")
    assert low == [pytest.approx(0.1)]
    assert high == [pytest.approx(0.2)]
    assert coverage.total_scenarios == 2
    assert coverage.paired_scenarios == 1
    assert coverage.excluded_scenarios == 1

    duplicated = (*records, _record("a-low-copy", "a", "low", 1.0, 0.0, 0.7))
    with pytest.raises(ValueError, match="Duplicate low"):
        pair_l3_errors(duplicated, "stratified")


def test_compute_factual_anchoring() -> None:
    records = (
        _record("anchored", "a", "low", 1.0, 0.0, 0.1),
        _record("not-anchored", "b", "low", 1.0, 0.0, 0.9),
        _record("not-perturbed", "c", "low", 0.05, 0.0, 0.02),
        _record("missing", "d", "low", 1.0, 0.0, None),
    )
    result = compute_factual_anchoring(records, "stratified", delta_threshold=0.10)

    assert result.total_valid_l3 == 3
    assert result.perturbed_scenarios_count == 2
    assert result.anchored_count == 1
    assert result.cohort_anchoring_pct == pytest.approx(33.33, abs=0.1)
    assert result.perturbed_anchoring_pct == pytest.approx(50.0)
