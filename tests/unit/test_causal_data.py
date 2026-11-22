"""Tests for the canonical causal-evaluation record boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.causal_data import (
    load_causal_dataset,
    normalize_direction,
    read_causal_records,
    write_causal_records,
)


def _ground_truth(custom_id: str, effort: str) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "master_id": "master_001",
        "variation_id": "variation_001",
        "template": "confounding_fork",
        "effort": effort,
        "ground_truth": {
            "L1": {"correlation": 0.25, "direction": "positive"},
            "L2": {"causal_effect": 0.0, "direction": "none"},
            "L3": {
                "x_observed": -0.5,
                "y_observed": 0.4,
                "x_counterfactual": 0.5,
                "y_counterfactual": 0.9,
            },
        },
    }


def _output(custom_id: str, counterfactual_value: object) -> dict[str, object]:
    prediction = {
        "L1": {"direction": "positive", "magnitude": 0.2},
        "L2": {"direction": "none", "causal_effect": 0.0},
        "L3": {"counterfactual_value": counterfactual_value},
    }
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps(prediction)}
                        ],
                    }
                ]
            },
        },
    }


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def test_loader_preserves_missing_numeric_values_without_zero_substitution(
    tmp_path: Path,
) -> None:
    gt_path = tmp_path / "ground_truth.jsonl"
    output_path = tmp_path / "outputs.jsonl"
    _write_jsonl(
        gt_path,
        [_ground_truth("case-low", "low"), _ground_truth("case-high", "high")],
    )
    _write_jsonl(
        output_path,
        [_output("case-low", 0.8), _output("case-high", None)],
    )

    records = load_causal_dataset(
        (output_path,), (gt_path,), "stratified", ("master_id", "variation_id")
    )

    assert len(records) == 2
    assert records[0].effort == "low"
    assert records[0].l3_error == pytest.approx(0.1)
    assert records[0].scenario_key == "master_001::variation_001"
    assert records[1].l3_error is None
    assert records[1].y_cf_pred is None
    assert records[1].contract_valid is True


def test_loader_rejects_missing_ground_truth(tmp_path: Path) -> None:
    gt_path = tmp_path / "ground_truth.jsonl"
    output_path = tmp_path / "outputs.jsonl"
    _write_jsonl(gt_path, [_ground_truth("known", "low")])
    _write_jsonl(output_path, [_output("unknown", 0.8)])

    with pytest.raises(ValueError, match="no ground truth"):
        load_causal_dataset(
            (output_path,), (gt_path,), "stratified", ("master_id", "variation_id")
        )


def test_loader_rejects_duplicate_outputs(tmp_path: Path) -> None:
    gt_path = tmp_path / "ground_truth.jsonl"
    output_path = tmp_path / "outputs.jsonl"
    _write_jsonl(gt_path, [_ground_truth("case-low", "low")])
    _write_jsonl(
        output_path, [_output("case-low", 0.8), _output("case-low", 0.9)]
    )

    with pytest.raises(ValueError, match="Duplicate output"):
        load_causal_dataset(
            (output_path,), (gt_path,), "stratified", ("master_id", "variation_id")
        )


def test_canonical_records_round_trip_deterministically(tmp_path: Path) -> None:
    gt_path = tmp_path / "ground_truth.jsonl"
    output_path = tmp_path / "outputs.jsonl"
    records_path = tmp_path / "records.jsonl"
    _write_jsonl(gt_path, [_ground_truth("case-low", "low")])
    _write_jsonl(output_path, [_output("case-low", 0.8)])
    records = load_causal_dataset(
        (output_path,), (gt_path,), "stratified", ("master_id", "variation_id")
    )

    write_causal_records(records, records_path)
    first_bytes = records_path.read_bytes()
    write_causal_records(records, records_path)

    assert records_path.read_bytes() == first_bytes
    assert read_causal_records(records_path) == records


def test_normalize_direction_does_not_treat_missing_as_none_direction() -> None:
    assert normalize_direction(None) == ""
    assert normalize_direction("sin efecto") == "none"
    assert normalize_direction("negative") == "negative"
