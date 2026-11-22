"""Paired inference for causal-evaluation records.

The directional Wilcoxon test evaluates the stated high-minus-low hypothesis;
the two-sided result is retained as a conservative sensitivity analysis.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

from src.eval.causal_data import (
    CausalEvaluationRecord,
    extract_causal_prediction,
    read_causal_records,
)

__all__ = [
    "compute_factual_anchoring",
    "compute_paired_significance",
    "extract_causal_prediction",
    "pair_l3_errors",
]


@dataclass(frozen=True)
class PairingCoverage:
    dataset: str
    total_scenarios: int
    paired_scenarios: int
    excluded_scenarios: int


@dataclass(frozen=True)
class PairedSignificanceResult:
    dataset: str
    n_scenarios: int
    n_pairs: int
    excluded_scenarios: int
    mean_low: float
    mean_high: float
    mean_delta: float
    pct_increase: float
    wilcoxon_stat: float
    wilcoxon_p_greater: float
    wilcoxon_p_twosided: float
    rank_biserial_r: float
    t_stat: float | None
    t_pvalue: float | None
    boot_ci_95: list[float]
    boot_ci_99: list[float]
    boot_p_value: float
    alpha: float
    bootstrap_resamples: int
    seed: int
    significant_one_sided: bool
    significant_two_sided: bool


@dataclass(frozen=True)
class FactualAnchoringResult:
    dataset: str
    total_valid_l3: int
    delta_threshold: float
    perturbed_scenarios_count: int
    anchored_count: int
    cohort_anchoring_pct: float
    perturbed_anchoring_pct: float


def pair_l3_errors(
    records: tuple[CausalEvaluationRecord, ...], dataset_name: str
) -> tuple[list[float], list[float], PairingCoverage]:
    dataset_records = [record for record in records if record.methodology == dataset_name]
    scenarios = sorted({record.scenario_key for record in dataset_records})
    low: list[float] = []
    high: list[float] = []
    for scenario in scenarios:
        scenario_records = [
            record for record in dataset_records if record.scenario_key == scenario
        ]
        by_effort: dict[str, float] = {}
        for record in scenario_records:
            if record.l3_error is None:
                continue
            if record.effort in by_effort:
                raise ValueError(
                    f"Duplicate {record.effort} record for scenario {scenario}"
                )
            by_effort[record.effort] = record.l3_error
        if "low" in by_effort and "high" in by_effort:
            low.append(by_effort["low"])
            high.append(by_effort["high"])

    paired = len(low)
    coverage = PairingCoverage(
        dataset=dataset_name,
        total_scenarios=len(scenarios),
        paired_scenarios=paired,
        excluded_scenarios=len(scenarios) - paired,
    )
    return low, high, coverage


def compute_paired_significance(
    low_errors: list[float],
    high_errors: list[float],
    dataset_name: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.01,
    n_scenarios: int | None = None,
) -> PairedSignificanceResult:
    if len(low_errors) != len(high_errors):
        raise ValueError(
            f"Arrays must have identical length: {len(low_errors)} vs {len(high_errors)}"
        )
    if len(low_errors) < 10:
        raise ValueError(f"Sample size too small for significance testing: N={len(low_errors)}")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")

    low_arr = np.array(low_errors, dtype=np.float64)
    high_arr = np.array(high_errors, dtype=np.float64)
    if not np.all(np.isfinite(low_arr)) or not np.all(np.isfinite(high_arr)):
        raise ValueError("Paired errors must be finite")
    deltas = high_arr - low_arr
    n_pairs = len(deltas)
    total_scenarios = n_scenarios if n_scenarios is not None else n_pairs
    if total_scenarios < n_pairs:
        raise ValueError("n_scenarios cannot be smaller than n_pairs")

    mean_low = float(np.mean(low_arr))
    mean_high = float(np.mean(high_arr))
    mean_delta = float(np.mean(deltas))
    pct_increase = (mean_delta / mean_low * 100.0) if mean_low > 0 else 0.0
    nonzero = int(np.sum(deltas != 0))

    if nonzero:
        wilcoxon_greater = stats.wilcoxon(
            high_arr, low_arr, alternative="greater"
        )
        wilcoxon_two = stats.wilcoxon(
            high_arr, low_arr, alternative="two-sided"
        )
        wilcoxon_stat = float(wilcoxon_greater.statistic)
        p_greater = float(wilcoxon_greater.pvalue)
        p_twosided = float(wilcoxon_two.pvalue)
        total_rank = nonzero * (nonzero + 1) / 2.0
        rank_biserial = float((2.0 * wilcoxon_stat - total_rank) / total_rank)
    else:
        wilcoxon_stat = 0.0
        p_greater = 1.0
        p_twosided = 1.0
        rank_biserial = 0.0

    if np.ptp(deltas) > 0.0:
        t_result = stats.ttest_rel(high_arr, low_arr)
        t_stat: float | None = round(float(t_result.statistic), 4)
        t_pvalue: float | None = float(t_result.pvalue)
    else:
        t_stat = None
        t_pvalue = None

    rng = np.random.default_rng(seed)
    bootstrap_chunks: list[np.ndarray] = []
    remaining = n_bootstrap
    while remaining:
        chunk_size = min(remaining, 1000)
        indices = rng.integers(0, n_pairs, size=(chunk_size, n_pairs))
        bootstrap_chunks.append(np.mean(deltas[indices], axis=1))
        remaining -= chunk_size
    bootstrap_means = np.concatenate(bootstrap_chunks)
    ci_95 = [
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    ]
    ci_99 = [
        float(np.percentile(bootstrap_means, 0.5)),
        float(np.percentile(bootstrap_means, 99.5)),
    ]
    bootstrap_p = (int(np.sum(bootstrap_means <= 0.0)) + 1) / (n_bootstrap + 1)
    ci_excludes_zero = ci_99[0] > 0.0 if alpha == 0.01 else ci_95[0] > 0.0

    return PairedSignificanceResult(
        dataset=dataset_name,
        n_scenarios=total_scenarios,
        n_pairs=n_pairs,
        excluded_scenarios=total_scenarios - n_pairs,
        mean_low=round(mean_low, 4),
        mean_high=round(mean_high, 4),
        mean_delta=round(mean_delta, 4),
        pct_increase=round(pct_increase, 2),
        wilcoxon_stat=round(wilcoxon_stat, 2),
        wilcoxon_p_greater=p_greater,
        wilcoxon_p_twosided=p_twosided,
        rank_biserial_r=round(rank_biserial, 4),
        t_stat=t_stat,
        t_pvalue=t_pvalue,
        boot_ci_95=[round(value, 4) for value in ci_95],
        boot_ci_99=[round(value, 4) for value in ci_99],
        boot_p_value=bootstrap_p,
        alpha=alpha,
        bootstrap_resamples=n_bootstrap,
        seed=seed,
        significant_one_sided=bool(p_greater < alpha and ci_excludes_zero),
        significant_two_sided=bool(p_twosided < alpha and ci_excludes_zero),
    )


def compute_factual_anchoring(
    records: tuple[CausalEvaluationRecord, ...],
    dataset_name: str,
    delta_threshold: float = 0.10,
) -> FactualAnchoringResult:
    if delta_threshold < 0:
        raise ValueError("delta_threshold cannot be negative")
    valid = [
        record
        for record in records
        if record.methodology == dataset_name and record.l3_error is not None
    ]
    if not valid:
        return FactualAnchoringResult(dataset_name, 0, delta_threshold, 0, 0, 0.0, 0.0)

    y_true = np.array([record.y_counterfactual for record in valid])
    y_pred = np.array([record.y_cf_pred for record in valid], dtype=np.float64)
    y_observed = np.array([record.y_observed for record in valid])
    perturbed = np.abs(y_true - y_observed) >= delta_threshold
    closer_to_observed = np.abs(y_pred - y_observed) < np.abs(y_pred - y_true)
    anchored = closer_to_observed & perturbed
    perturbed_count = int(np.sum(perturbed))
    anchored_count = int(np.sum(anchored))

    return FactualAnchoringResult(
        dataset=dataset_name,
        total_valid_l3=len(valid),
        delta_threshold=delta_threshold,
        perturbed_scenarios_count=perturbed_count,
        anchored_count=anchored_count,
        cohort_anchoring_pct=round(anchored_count / len(valid) * 100.0, 2),
        perturbed_anchoring_pct=(
            round(anchored_count / perturbed_count * 100.0, 2)
            if perturbed_count
            else 0.0
        ),
    )


def analyze_causal_records(
    stratified_records: tuple[CausalEvaluationRecord, ...],
    live_records: tuple[CausalEvaluationRecord, ...],
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.01,
    anchoring_threshold: float = 0.10,
) -> dict[str, object]:
    strat_low, strat_high, strat_coverage = pair_l3_errors(
        stratified_records, "stratified"
    )
    live_low, live_high, live_coverage = pair_l3_errors(live_records, "live_5k")
    stratified = compute_paired_significance(
        strat_low,
        strat_high,
        "stratified",
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        n_scenarios=strat_coverage.total_scenarios,
    )
    live = compute_paired_significance(
        live_low,
        live_high,
        "live_5k",
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        n_scenarios=live_coverage.total_scenarios,
    )
    pooled = compute_paired_significance(
        strat_low + live_low,
        strat_high + live_high,
        "pooled_combined",
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        n_scenarios=strat_coverage.total_scenarios + live_coverage.total_scenarios,
    )
    return {
        "parameters": {
            "alpha": alpha,
            "bootstrap_resamples": n_bootstrap,
            "seed": seed,
            "directional_hypothesis": "high_minus_low_greater_than_zero",
            "bootstrap_p_value_correction": "add_one",
            "pooled_analysis_role": "secondary",
        },
        "pairing_coverage": {
            "stratified": asdict(strat_coverage),
            "live_5k": asdict(live_coverage),
        },
        "paired_significance": {
            "stratified": asdict(stratified),
            "live_5k": asdict(live),
            "pooled": asdict(pooled),
        },
        "factual_anchoring": {
            "stratified": asdict(
                compute_factual_anchoring(
                    stratified_records, "stratified", anchoring_threshold
                )
            ),
            "live_5k": asdict(
                compute_factual_anchoring(live_records, "live_5k", anchoring_threshold)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired causal significance analysis.")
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
        "--output-json", type=Path, default=Path("results/causal_significance_summary.json")
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--anchoring-threshold", type=float, default=0.10)
    args = parser.parse_args()
    summary = analyze_causal_records(
        read_causal_records(args.stratified_records),
        read_causal_records(args.live_records),
        args.bootstrap_resamples,
        args.seed,
        args.alpha,
        args.anchoring_threshold,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Resumen: {args.output_json}")


if __name__ == "__main__":
    main()
