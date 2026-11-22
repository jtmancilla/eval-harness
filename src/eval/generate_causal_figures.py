"""Publication figures generated exclusively from canonical causal records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats  # type: ignore[import-untyped]

from src.eval.causal_data import CausalEvaluationRecord, read_causal_records

COLOR_STRAT = "#2563EB"
COLOR_LIVE = "#DC2626"
COLOR_NEURO = "#059669"
COLOR_SLATE_DARK = "#0F172A"
COLOR_SLATE_MUTED = "#64748B"
COLOR_GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    }
)


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#475569", width=0.8)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6, color=COLOR_GRID)


def _dataset(
    records: tuple[CausalEvaluationRecord, ...], methodology: str
) -> list[CausalEvaluationRecord]:
    return [record for record in records if record.methodology == methodology]


def _valid_l3(records: list[CausalEvaluationRecord]) -> list[CausalEvaluationRecord]:
    return [record for record in records if record.l3_error is not None]


def _level_accuracy(records: list[CausalEvaluationRecord]) -> list[float]:
    valid = [record for record in records if record.contract_valid]
    if not valid:
        return [0.0, 0.0, 0.0]
    l1 = sum(record.l1_direction_correct is True for record in valid) / len(valid)
    l2 = sum(record.l2_direction_correct is True for record in valid) / len(valid)
    l3 = sum(
        record.l3_error is not None and record.l3_error <= 0.20 for record in valid
    ) / len(valid)
    return [l1 * 100, l2 * 100, l3 * 100]


def _mean_t_interval(
    records: list[CausalEvaluationRecord], effort: str
) -> tuple[float, float, int]:
    values = np.array(
        [record.l3_error for record in _valid_l3(records) if record.effort == effort],
        dtype=np.float64,
    )
    if not len(values):
        return 0.0, 0.0, 0
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0, len(values)
    half_width = float(
        stats.t.ppf(0.975, len(values) - 1)
        * np.std(values, ddof=1)
        / math.sqrt(len(values))
    )
    return mean, half_width, len(values)


def plot_figure_1(
    records: tuple[CausalEvaluationRecord, ...], out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    levels = [
        "L1: Observational\n$P(y|x)$",
        "L2: Interventional\n$P(y|do(x))$",
        "L3: Counterfactual\n$P(y_x|x', y')$",
    ]
    stratified = _dataset(records, "stratified")
    live = _dataset(records, "live_5k")
    accuracy_stratified = _level_accuracy(stratified)
    accuracy_live = _level_accuracy(live)
    x = np.arange(len(levels))
    width = 0.35
    bars_stratified = ax1.bar(
        x - width / 2,
        accuracy_stratified,
        width,
        label="Stratified narratives",
        color=COLOR_STRAT,
        edgecolor="none",
        alpha=0.92,
        zorder=3,
    )
    bars_live = ax1.bar(
        x + width / 2,
        accuracy_live,
        width,
        label="Generative narratives",
        color=COLOR_LIVE,
        edgecolor="none",
        alpha=0.92,
        zorder=3,
    )
    for bars in (bars_stratified, bars_live):
        for bar in bars:
            ax1.annotate(
                f"{bar.get_height():.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax1.set_ylabel("Accuracy / tolerance rate (%)")
    ax1.set_title("(a) Performance across Pearl's causal hierarchy", loc="left", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(levels)
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper right", frameon=True, edgecolor=COLOR_GRID)
    despine(ax1)

    efforts = ("low", "medium", "high")
    for dataset, color, label, marker in (
        (stratified, COLOR_STRAT, "Stratified narratives (95% t CI)", "o"),
        (live, COLOR_LIVE, "Generative narratives (95% t CI)", "s"),
    ):
        estimates = [_mean_t_interval(dataset, effort) for effort in efforts]
        means = [estimate[0] for estimate in estimates]
        half_widths = [estimate[1] for estimate in estimates]
        ax2.errorbar(
            np.arange(3),
            means,
            yerr=half_widths,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            color=color,
            label=label,
            capsize=4,
            zorder=4,
        )
        if means[0] > 0:
            change = (means[2] - means[0]) / means[0] * 100.0
            ax2.annotate(
                f"{change:+.1f}% descriptive (all valid L3)",
                xy=(2, means[2]),
                xytext=(1.35, means[2] + 0.035),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2},
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )
    ax2.set_xlabel("Inference reasoning effort")
    ax2.set_ylabel("L3 counterfactual MAE (SD units)")
    ax2.set_title("(b) Counterfactual error by reasoning effort", loc="left", pad=12)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(["Low", "Medium", "High"])
    ax2.set_ylim(bottom=0.0)
    ax2.legend(loc="upper left", frameon=True, edgecolor=COLOR_GRID)
    despine(ax2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figure_2(
    records: tuple[CausalEvaluationRecord, ...], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    topologies = (
        ("collider", "Collider"),
        ("confounding_fork", "Confounding fork"),
        ("mediator_chain", "Mediator chain"),
        ("instrumental_variable", "Instrumental variable"),
        ("full_model", "Full SCM"),
        ("diamond", "Diamond"),
    )
    y = np.arange(len(topologies))
    height = 0.36
    means_by_dataset = []
    for methodology in ("stratified", "live_5k"):
        dataset = _dataset(records, methodology)
        means_by_dataset.append(
            [
                float(
                    np.mean(
                        [
                            record.l2_error
                            for record in dataset
                            if record.template == key and record.l2_error is not None
                        ]
                    )
                )
                for key, _ in topologies
            ]
        )
    bars_stratified = ax.barh(
        y + height / 2,
        means_by_dataset[0],
        height,
        label="Stratified narratives",
        color=COLOR_STRAT,
        alpha=0.92,
    )
    bars_live = ax.barh(
        y - height / 2,
        means_by_dataset[1],
        height,
        label="Generative narratives",
        color=COLOR_LIVE,
        alpha=0.92,
    )
    for bars in (bars_stratified, bars_live):
        for bar in bars:
            ax.annotate(
                f"{bar.get_width():.3f}",
                xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_xlabel("Interventional causal-effect MAE (SD units)")
    ax.set_title("L2 error by causal topology", loc="left", pad=14)
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label in topologies])
    ax.set_xlim(0, max(*means_by_dataset[0], *means_by_dataset[1]) * 1.22)
    ax.legend(loc="lower right", frameon=True, edgecolor=COLOR_GRID)
    despine(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figure_3(
    records: tuple[CausalEvaluationRecord, ...],
    out_path: Path,
    delta_threshold: float,
    sample_size: int,
    seed: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    rng = np.random.default_rng(seed)
    for ax, methodology, title, color in (
        (axes[0], "stratified", "(a) Stratified narratives", COLOR_STRAT),
        (axes[1], "live_5k", "(b) Generative narratives", COLOR_LIVE),
    ):
        dataset = _valid_l3(_dataset(records, methodology))
        y_true = np.array([record.y_counterfactual for record in dataset])
        y_pred = np.array([record.y_cf_pred for record in dataset], dtype=np.float64)
        y_observed = np.array([record.y_observed for record in dataset])
        perturbed = np.abs(y_true - y_observed) >= delta_threshold
        anchored = (np.abs(y_pred - y_observed) < np.abs(y_pred - y_true)) & perturbed
        anchored_count = int(np.sum(anchored))
        perturbed_count = int(np.sum(perturbed))
        cohort_pct = anchored_count / len(dataset) * 100.0 if dataset else 0.0
        perturbed_pct = (
            anchored_count / perturbed_count * 100.0 if perturbed_count else 0.0
        )
        selected = rng.choice(
            len(dataset), size=min(sample_size, len(dataset)), replace=False
        )
        ax.scatter(
            y_true[selected][~anchored[selected]],
            y_pred[selected][~anchored[selected]],
            color=color,
            alpha=0.35,
            s=22,
            edgecolors="none",
            label="Predicted counterfactual",
            zorder=2,
        )
        ax.scatter(
            y_true[selected][anchored[selected]],
            y_pred[selected][anchored[selected]],
            color="#F59E0B",
            alpha=0.85,
            s=34,
            edgecolors="#78350F",
            linewidths=0.6,
            label=(
                f"Closer to observed fact ({cohort_pct:.1f}% cohort | "
                f"{perturbed_pct:.1f}% perturbed)"
            ),
            zorder=3,
        )
        ax.plot((-3.2, 3.2), (-3.2, 3.2), "--", color=COLOR_SLATE_DARK, alpha=0.75)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("True counterfactual value (SD units)")
        ax.set_ylabel("Predicted counterfactual value (SD units)")
        ax.set_title(f"{title} (valid L3 N={len(dataset):,})", loc="left", pad=12)
        ax.legend(loc="upper left", frameon=True, edgecolor=COLOR_GRID, fontsize=8.2)
        ax.text(
            0.98,
            0.04,
            (
                r"$|\hat{y}_x-y'|<|\hat{y}_x-y_x|$ with "
                rf"$|y_x-y'|\geq{delta_threshold:.2f}$ SD"
            ),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            color=COLOR_SLATE_MUTED,
        )
        despine(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _ecdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.array(sorted(values), dtype=np.float64)
    return ordered, np.arange(1, len(ordered) + 1) / len(ordered)


def plot_figure_4(
    records: tuple[CausalEvaluationRecord, ...],
    out_path: Path,
    pooled_significance: dict[str, Any],
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    valid = _valid_l3(list(records))
    for effort, color, linestyle in (
        ("low", "#0284C7", "-"),
        ("medium", "#4F46E5", "-"),
        ("high", "#DC2626", "--"),
    ):
        errors = [
            record.l3_error
            for record in valid
            if record.effort == effort and record.l3_error is not None
        ]
        x, y = _ecdf(errors)
        ax1.plot(x, y, label=f"{effort.capitalize()} effort", color=color, linestyle=linestyle, linewidth=2.0)
    ax1.axvline(0.20, color="#EF4444", linestyle=":", linewidth=1.3, label="Tolerance: 0.20 SD")
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xlabel("Counterfactual absolute error (SD units)")
    ax1.set_ylabel("Empirical cumulative fraction")
    ax1.set_title("(a) L3 error distribution by reasoning effort", loc="left", pad=12)
    ax1.legend(loc="lower right", frameon=True, edgecolor=COLOR_GRID, fontsize=8.2)
    despine(ax1)
    ax1.annotate(
        (
            f"High vs low (pooled, secondary)\n"
            f"Two-sided Wilcoxon p={float(pooled_significance['wilcoxon_p_twosided']):.2g}\n"
            f"Bootstrap 99% CI={pooled_significance['boot_ci_99']}"
        ),
        xy=(0.35, 0.72),
        xytext=(0.42, 0.38),
        arrowprops={"arrowstyle": "->", "color": COLOR_LIVE, "lw": 1.2},
        fontsize=8.0,
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#FCA5A5", "lw": 0.9},
    )

    topologies = (
        ("collider", "Collider"),
        ("confounding_fork", "Confounding fork"),
        ("mediator_chain", "Mediator chain"),
        ("full_model", "Full SCM"),
        ("instrumental_variable", "Instrumental variable"),
        ("diamond", "Diamond"),
    )
    failure_rates = []
    for key, _ in topologies:
        subset = [record for record in valid if record.template == key]
        failure_rates.append(
            sum(
                record.l3_error is not None and record.l3_error > 0.20
                for record in subset
            )
            / len(subset)
            * 100.0
            if subset
            else 0.0
        )
    y = np.arange(len(topologies))
    bars = ax2.barh(y, failure_rates, 0.5, color=COLOR_LIVE, alpha=0.88)
    for bar, value in zip(bars, failure_rates, strict=True):
        ax2.annotate(
            f"{value:.1f}%",
            xy=(value, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.axvline(
        0.0,
        color=COLOR_NEURO,
        linewidth=3.2,
        label="Symbolic SCM solver: exact by construction",
        zorder=5,
    )
    ax2.set_xlabel("Counterfactual tolerance failure (>0.20 SD, %)")
    ax2.set_title("(b) Model error vs symbolic reference", loc="left", pad=12)
    ax2.set_yticks(y)
    ax2.set_yticklabels([label for _, label in topologies])
    ax2.set_xlim(-2, max(85.0, max(failure_rates) * 1.18))
    ax2.legend(loc="lower right", frameon=True, edgecolor=COLOR_GRID, fontsize=8.0)
    despine(ax2)
    fig.text(
        0.52,
        0.01,
        "The symbolic solver is an architectural reference, not a fitted model or an empirical rate.",
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=COLOR_SLATE_MUTED,
    )
    plt.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication causal figures.")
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
        "--significance",
        type=Path,
        default=Path("results/causal_significance_summary.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--anchoring-threshold", type=float, default=0.10)
    parser.add_argument("--sample-size", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = (
        *read_causal_records(args.stratified_records),
        *read_causal_records(args.live_records),
    )
    significance = json.loads(args.significance.read_text(encoding="utf-8"))
    pooled = significance["paired_significance"]["pooled"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_figure_1(records, args.out_dir / "fig1_pearl_ladder_overthinking_tax.png")
    plot_figure_2(records, args.out_dir / "fig2_topology_path_tracing_collapse.png")
    plot_figure_3(
        records,
        args.out_dir / "fig3_factual_anchoring_inertia.png",
        args.anchoring_threshold,
        args.sample_size,
        args.seed,
    )
    plot_figure_4(records, args.out_dir / "fig4_neurosymbolic_pareto_frontier.png", pooled)
    print(f"Generated four figures from {len(records):,} records in {args.out_dir}")


if __name__ == "__main__":
    main()
