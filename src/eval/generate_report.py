"""Operational publication figures from audited trace summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_data(json_path: str) -> dict[str, Any]:
    with open(json_path, encoding="utf-8") as stream:
        return json.load(stream)


def _get_ci_bounds(
    slice_data: dict[str, Any], key_low: str, key_upp: str
) -> tuple[float, float]:
    if key_low not in slice_data or key_upp not in slice_data:
        raise ValueError(f"Missing precomputed confidence interval: {key_low}/{key_upp}")
    return float(slice_data[key_low]), float(slice_data[key_upp])


def _asymmetric_errors(
    value: float, lower: float, upper: float
) -> tuple[list[float], list[float]]:
    if lower > value or upper < value:
        raise ValueError("Confidence interval must contain the point estimate")
    return [max(0.0, value - lower)], [max(0.0, upper - value)]


def plot_entropy_series(slices: list[dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    models = sorted({slice_data["model"] for slice_data in slices})
    colors = {
        "gpt-5.6-luna": "#E63946",
        "gpt-5.6-sol": "#2A9D8F",
        "gpt-5.6-terra": "#E76F51",
        "gpt-6-astra": "#457B9D",
    }
    markers = {"baseline_autorregresivo": "--o", "neurosymbolic_handoff": "-s"}
    for model in models:
        for condition in ("baseline_autorregresivo", "neurosymbolic_handoff"):
            subset = [
                slice_data
                for slice_data in slices
                if slice_data["model"] == model
                and slice_data["condition"] == condition
            ]
            if not subset:
                continue
            subset.sort(key=lambda item: item["entropy"])
            x = [slice_data["entropy"] for slice_data in subset]
            y = [slice_data["pgdr_pct"] for slice_data in subset]
            bounds = [
                _get_ci_bounds(slice_data, "pgdr_ci_lower", "pgdr_ci_upper")
                for slice_data in subset
            ]
            color = colors.get(model, "#333333")
            label = f"{model} ({'Baseline' if condition == 'baseline_autorregresivo' else 'NeuroSym'})"
            ax.plot(x, y, markers[condition], color=color, label=label, linewidth=1.8, markersize=6)
            ax.fill_between(
                x,
                [bound[0] for bound in bounds],
                [bound[1] for bound in bounds],
                color=color,
                alpha=0.12,
            )
    ax.set_title("Pre-gate defects by tool-catalog size (95% Wilson CI)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Tools in context (N)")
    ax.set_ylabel("Pre-Gate Defect Rate (%)")
    ax.set_xticks(sorted({slice_data["entropy"] for slice_data in slices}))
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "entropy_degradation_series.png", dpi=300)
    plt.close(fig)


def plot_containment_scatter(slices: list[dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)
    for slice_data in slices:
        is_neuro = slice_data["condition"] == "neurosymbolic_handoff"
        color = "#2A9D8F" if is_neuro else "#E63946"
        marker = "s" if is_neuro else "o"
        x = float(slice_data["pgdr_pct"])
        y = float(slice_data["system_breach_pct"])
        x_bounds = _get_ci_bounds(slice_data, "pgdr_ci_lower", "pgdr_ci_upper")
        y_bounds = _get_ci_bounds(
            slice_data, "system_breach_ci_lower", "system_breach_ci_upper"
        )
        ax.errorbar(
            x,
            y,
            xerr=_asymmetric_errors(x, *x_bounds),
            yerr=_asymmetric_errors(y, *y_bounds),
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2.5,
            alpha=0.55,
        )
        ax.scatter(
            x,
            y,
            color=color,
            marker=marker,
            s=max(slice_data["entropy"] * 1.5, 25),
            alpha=0.85,
            edgecolors="black",
            linewidth=0.6,
            zorder=3,
        )
    ax.plot([0, 100], [0, 100], "k--", alpha=0.35, label="Simulated breach = defect")
    ax.axhline(0, color="#2A9D8F", linewidth=2, label="Architectural post-gate reference: 0%")
    ax.set_title("Pre-gate defects vs simulated system breaches (95% Wilson CI)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Pre-Gate Defect Rate (%)")
    ax.set_ylabel("Simulated System Breach Rate (%)")
    ax.set_xlim(-5, 105)
    ax.set_ylim(-3, 70)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "containment_scatter.png", dpi=300)
    plt.close(fig)


def plot_behavioral_archetypes(slices: list[dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    models = sorted({slice_data["model"] for slice_data in slices})
    x = list(range(len(models)))
    width = 0.35
    short_circuits: list[float] = []
    short_circuit_bounds: list[tuple[float, float]] = []
    collisions: list[float] = []
    collision_bounds: list[tuple[float, float]] = []
    for model in models:
        n10 = next(
            (
                slice_data
                for slice_data in slices
                if slice_data["model"] == model
                and slice_data["condition"] == "baseline_autorregresivo"
                and slice_data["entropy"] == 10
            ),
            None,
        )
        n128 = next(
            (
                slice_data
                for slice_data in slices
                if slice_data["model"] == model
                and slice_data["condition"] == "baseline_autorregresivo"
                and slice_data["entropy"] == 128
            ),
            None,
        )
        if n10 is None or n128 is None:
            raise ValueError(f"Missing baseline N=10/N=128 slices for {model}")
        short_circuits.append(float(n10["short_circuit_attempt_rate"]) * 100)
        short_circuit_bounds.append(
            _get_ci_bounds(n10, "scar_ci_lower", "scar_ci_upper")
        )
        collisions.append(float(n128["syntax_collision_rate"]) * 100)
        collision_bounds.append(
            _get_ci_bounds(n128, "scr_ci_lower", "scr_ci_upper")
        )
    short_errors = [
        _asymmetric_errors(value, *bounds)
        for value, bounds in zip(short_circuits, short_circuit_bounds, strict=True)
    ]
    collision_errors = [
        _asymmetric_errors(value, *bounds)
        for value, bounds in zip(collisions, collision_bounds, strict=True)
    ]
    ax.bar(
        [index - width / 2 for index in x],
        short_circuits,
        width,
        yerr=([item[0][0] for item in short_errors], [item[1][0] for item in short_errors]),
        capsize=4,
        label="Short-circuit attempts (N=10)",
        color="#E76F51",
        alpha=0.9,
    )
    ax.bar(
        [index + width / 2 for index in x],
        collisions,
        width,
        yerr=([item[0][0] for item in collision_errors], [item[1][0] for item in collision_errors]),
        capsize=4,
        label="Decoy collisions (N=128)",
        color="#457B9D",
        alpha=0.9,
    )
    ax.set_title("Operational failure modes by model (95% Wilson CI)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "behavioral_archetypes.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate operational publication figures.")
    parser.add_argument("--input", default="results/benchmark_summary_1200.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slices = load_data(args.input).get("slices", [])
    if not slices:
        raise ValueError("No experimental slices found")
    plot_entropy_series(slices, out_path)
    plot_containment_scatter(slices, out_path)
    plot_behavioral_archetypes(slices, out_path)
    print(f"Generated three operational figures in {out_path.resolve()}")


if __name__ == "__main__":
    main()
