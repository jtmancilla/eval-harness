"""Canonical causal-evaluation records shared by auditors, tests and figures.

Raw provider payloads use ``Any`` only at the JSON parsing boundary. All downstream
analysis consumes the strict, immutable ``CausalEvaluationRecord`` contract.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

Effort = Literal["low", "medium", "high"]
_EFFORT_ORDER = {"low": 0, "medium": 1, "high": 2}


class CausalEvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    custom_id: str
    methodology: str
    scenario_key: str
    template: str
    effort: Effort
    contract_valid: bool
    l1_direction_correct: bool | None
    l1_error: float | None
    l2_direction_correct: bool | None
    l2_effect_true: float | None
    l2_effect_pred: float | None
    l2_error: float | None
    x_observed: float
    y_observed: float
    x_counterfactual: float
    y_counterfactual: float
    y_cf_pred: float | None
    l3_error: float | None


def normalize_direction(value: object) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip().lower()
    if "pos" in normalized:
        return "positive"
    if "neg" in normalized:
        return "negative"
    if any(
        token in normalized for token in ("non", "nul", "cero", "neutr", "sin efecto")
    ):
        return "none"
    return normalized


def extract_causal_prediction(record: dict[str, Any]) -> dict[str, Any] | None:
    body = record.get("response", {}).get("body", {})
    for item in body.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict) or content.get("type") != "output_text":
                continue
            text = content.get("text", "")
            if not isinstance(text, str):
                continue
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    return parsed
    return None


def _optional_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _required_float(value: object, field_name: str) -> float:
    result = _optional_float(value)
    if result is None:
        raise ValueError(f"Ground-truth field must be finite: {field_name}")
    return result


def _required_dict(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object at {field_name}")
    return value


def _required_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a non-empty string at {field_name}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            records.append(value)
    return records


def _index_ground_truth(paths: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for path in paths:
        for record in _read_jsonl(path):
            custom_id = _required_str(record.get("custom_id"), "custom_id")
            if custom_id in index:
                raise ValueError(f"Duplicate ground-truth custom_id: {custom_id}")
            index[custom_id] = record
    return index


def _scenario_key(record: dict[str, Any], fields: tuple[str, ...]) -> str:
    if not fields:
        raise ValueError("At least one scenario-key field is required")
    values = [_required_str(record.get(field), field) for field in fields]
    return "::".join(values)


def load_causal_dataset(
    output_files: tuple[Path, ...],
    ground_truth_files: tuple[Path, ...],
    methodology: str,
    scenario_key_fields: tuple[str, ...],
) -> tuple[CausalEvaluationRecord, ...]:
    if not output_files:
        raise ValueError(f"No output files supplied for {methodology}")
    if not ground_truth_files:
        raise ValueError(f"No ground-truth files supplied for {methodology}")

    ground_truth = _index_ground_truth(ground_truth_files)
    records: list[CausalEvaluationRecord] = []
    seen_ids: set[str] = set()

    for output_file in output_files:
        for output in _read_jsonl(output_file):
            custom_id = _required_str(output.get("custom_id"), "custom_id")
            if custom_id in seen_ids:
                raise ValueError(f"Duplicate output custom_id: {custom_id}")
            seen_ids.add(custom_id)
            if custom_id not in ground_truth:
                raise ValueError(f"Output has no ground truth: {custom_id}")
            gt = ground_truth[custom_id]
            gt_causal = _required_dict(gt.get("ground_truth"), "ground_truth")
            gt_l1 = _required_dict(gt_causal.get("L1"), "ground_truth.L1")
            gt_l2 = _required_dict(gt_causal.get("L2"), "ground_truth.L2")
            gt_l3 = _required_dict(gt_causal.get("L3"), "ground_truth.L3")

            effort_value = _required_str(gt.get("effort"), "effort")
            if effort_value not in _EFFORT_ORDER:
                raise ValueError(f"Unsupported reasoning effort: {effort_value}")
            effort = cast(Effort, effort_value)

            prediction = extract_causal_prediction(output) or {}
            pred_l1_value = prediction.get("L1")
            pred_l2_value = prediction.get("L2")
            pred_l3_value = prediction.get("L3")
            pred_l1 = pred_l1_value if isinstance(pred_l1_value, dict) else {}
            pred_l2 = pred_l2_value if isinstance(pred_l2_value, dict) else {}
            pred_l3 = pred_l3_value if isinstance(pred_l3_value, dict) else {}
            contract_valid = all(
                isinstance(value, dict)
                for value in (pred_l1_value, pred_l2_value, pred_l3_value)
            )

            l1_error = _optional_float(pred_l1.get("magnitude"))
            if l1_error is not None:
                l1_error = abs(
                    _required_float(gt_l1.get("correlation"), "ground_truth.L1.correlation")
                    - l1_error
                )
            l2_effect_true = _required_float(
                gt_l2.get("causal_effect"), "ground_truth.L2.causal_effect"
            )
            l2_effect_pred = _optional_float(pred_l2.get("causal_effect"))
            l2_error = (
                abs(l2_effect_true - l2_effect_pred)
                if l2_effect_pred is not None
                else None
            )
            y_cf_true = _required_float(
                gt_l3.get("y_counterfactual"), "ground_truth.L3.y_counterfactual"
            )
            y_cf_pred = _optional_float(pred_l3.get("counterfactual_value"))

            records.append(
                CausalEvaluationRecord(
                    custom_id=custom_id,
                    methodology=methodology,
                    scenario_key=_scenario_key(gt, scenario_key_fields),
                    template=_required_str(gt.get("template"), "template"),
                    effort=effort,
                    contract_valid=contract_valid,
                    l1_direction_correct=(
                        normalize_direction(gt_l1.get("direction"))
                        == normalize_direction(pred_l1.get("direction"))
                    ),
                    l1_error=l1_error,
                    l2_direction_correct=(
                        normalize_direction(gt_l2.get("direction"))
                        == normalize_direction(pred_l2.get("direction"))
                    ),
                    l2_effect_true=l2_effect_true,
                    l2_effect_pred=l2_effect_pred,
                    l2_error=l2_error,
                    x_observed=_required_float(
                        gt_l3.get("x_observed"), "ground_truth.L3.x_observed"
                    ),
                    y_observed=_required_float(
                        gt_l3.get("y_observed"), "ground_truth.L3.y_observed"
                    ),
                    x_counterfactual=_required_float(
                        gt_l3.get("x_counterfactual"), "ground_truth.L3.x_counterfactual"
                    ),
                    y_counterfactual=y_cf_true,
                    y_cf_pred=y_cf_pred,
                    l3_error=(
                        abs(y_cf_pred - y_cf_true) if y_cf_pred is not None else None
                    ),
                )
            )

    return tuple(sorted(records, key=_record_sort_key))


def _record_sort_key(record: CausalEvaluationRecord) -> tuple[str, int, str]:
    return (record.scenario_key, _EFFORT_ORDER[record.effort], record.custom_id)


def write_causal_records(
    records: tuple[CausalEvaluationRecord, ...], path: Path
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in sorted(records, key=_record_sort_key):
            stream.write(
                json.dumps(
                    record.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
    return path


def read_causal_records(path: Path) -> tuple[CausalEvaluationRecord, ...]:
    if not path.exists():
        raise FileNotFoundError(f"Canonical causal records not found: {path}")
    records = tuple(
        CausalEvaluationRecord.model_validate(record) for record in _read_jsonl(path)
    )
    ids = [record.custom_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate custom_id in canonical records: {path}")
    return tuple(sorted(records, key=_record_sort_key))
