#!/usr/bin/env python3
"""Plot summarized evaluator results across resistance intensities."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INTENSITY_ORDER = ["baseline", "low", "medium", "high"]
PALETTE = {
    "baseline": "#6B7280",
    "low": "#4C78A8",
    "medium": "#F58518",
    "high": "#E45756",
}


def _ordered(df: pd.DataFrame, col: str = "analysis_intensity") -> pd.DataFrame:
    result = df.copy()
    result[col] = pd.Categorical(result[col], INTENSITY_ORDER, ordered=True)
    return result.sort_values(col)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_intensity_trends(by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered(by_intensity)
    metrics = [
        ("rubric_avg", "Rubric average"),
        ("dsm_coverage", "DSM coverage"),
        ("consistency", "Consistency"),
        ("diagnostic_justification", "Diagnostic justification"),
        ("classification_accuracy", "Classification accuracy"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4), sharex=True)
    for ax, (metric, title) in zip(axes, metrics):
        colors = [PALETTE[str(x)] for x in df["analysis_intensity"]]
        ax.bar(df["analysis_intensity"].astype(str), df[metric], color=colors)
        ax.set_title(title)
        ax.set_ylim(0, 5 if metric != "classification_accuracy" else 1.05)
        ax.tick_params(axis="x", rotation=35)
        for idx, value in enumerate(df[metric]):
            ax.text(idx, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    _save(fig, out_dir / "intensity_metric_trends.png")


def plot_rubric_components(by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered(by_intensity)
    metrics = [
        "dsm_coverage",
        "clinical_relevance",
        "consistency",
        "diagnostic_justification",
        "empathy",
    ]
    labels = {
        "dsm_coverage": "DSM coverage",
        "clinical_relevance": "Clinical relevance",
        "consistency": "Consistency",
        "diagnostic_justification": "Diagnostic justification",
        "empathy": "Empathy",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    for metric in metrics:
        ax.plot(
            df["analysis_intensity"].astype(str),
            df[metric],
            marker="o",
            linewidth=2,
            label=labels[metric],
        )
    ax.set_ylim(0, 5)
    ax.set_ylabel("Score")
    ax.set_title("Conversation and Diagnostic Rubric Components")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_dir / "rubric_components_by_intensity.png")


def plot_category_heatmap(by_category: pd.DataFrame, out_dir: Path) -> None:
    df = by_category[by_category["analysis_intensity"] != "baseline"].copy()
    pivot = df.pivot_table(
        index="category",
        columns="analysis_intensity",
        values="rubric_avg",
        aggfunc="mean",
    )
    pivot = pivot[[c for c in ["low", "medium", "high"] if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    image = ax.imshow(pivot.values, cmap="YlOrRd_r", vmin=2.3, vmax=3.2)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("Rubric Average by Resistance Category")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Rubric average")
    _save(fig, out_dir / "category_rubric_heatmap.png")


def plot_subcategory_high(by_subcategory: pd.DataFrame, out_dir: Path) -> None:
    df = by_subcategory[by_subcategory["analysis_intensity"] == "high"].copy()
    df = df.sort_values("rubric_avg", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(df["subcategory"], df["rubric_avg"], color="#E45756")
    ax.set_xlim(0, 5)
    ax.set_xlabel("Rubric average")
    ax.set_title("High Intensity: Conversation Quality by Subcategory")
    for idx, value in enumerate(df["rubric_avg"]):
        ax.text(value + 0.03, idx, f"{value:.2f}", va="center", fontsize=8)
    _save(fig, out_dir / "high_subcategory_rubric_avg.png")


def plot_diagnosis_accuracy(by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered(by_intensity)
    x = range(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], df["classification_accuracy"], width, label="Classification")
    ax.bar([i + width / 2 for i in x], df["text_match_accuracy"], width, label="Text match")
    ax.set_xticks(list(x), df["analysis_intensity"].astype(str))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Diagnostic Accuracy by Intensity")
    ax.legend(frameon=False)
    for i, row in enumerate(df.itertuples()):
        ax.text(i - width / 2, row.classification_accuracy + 0.015, f"{row.classification_accuracy:.2f}", ha="center", fontsize=8)
        ax.text(i + width / 2, row.text_match_accuracy + 0.015, f"{row.text_match_accuracy:.2f}", ha="center", fontsize=8)
    _save(fig, out_dir / "diagnostic_accuracy_by_intensity.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot non-posthoc evaluator summaries.")
    parser.add_argument(
        "analysis_dir",
        type=Path,
        help="Directory containing by_intensity.csv, by_intensity_category.csv, and by_intensity_subcategory.csv.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    analysis_dir = args.analysis_dir
    out_dir = args.output_dir or analysis_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_intensity = pd.read_csv(analysis_dir / "by_intensity.csv")
    by_category = pd.read_csv(analysis_dir / "by_intensity_category.csv")
    by_subcategory = pd.read_csv(analysis_dir / "by_intensity_subcategory.csv")

    plot_intensity_trends(by_intensity, out_dir)
    plot_rubric_components(by_intensity, out_dir)
    plot_category_heatmap(by_category, out_dir)
    plot_subcategory_high(by_subcategory, out_dir)
    plot_diagnosis_accuracy(by_intensity, out_dir)


if __name__ == "__main__":
    main()
