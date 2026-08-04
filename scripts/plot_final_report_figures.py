#!/usr/bin/env python3
"""Create report figures from original and posthoc evaluator outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


INTENSITY_ORDER = ["baseline", "low", "medium", "high"]
RESISTANT_ORDER = ["low", "medium", "high"]
PALETTE = {
    "baseline": "#6B7280",
    "low": "#4C78A8",
    "medium": "#F58518",
    "high": "#E45756",
}
CATEGORY_ORDER = ["withholding", "diverting", "reframing", "contesting", "controlling"]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def _ordered_intensity(df: pd.DataFrame, col: str = "analysis_intensity") -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.Categorical(out[col], INTENSITY_ORDER, ordered=True)
    return out.sort_values(col)


def _load_posthoc(paths: dict[str, Path]) -> pd.DataFrame:
    frames = []
    for intensity, path in paths.items():
        df = pd.read_csv(path)
        if "resistance_intensity" in df.columns:
            df["analysis_intensity"] = df["resistance_intensity"].fillna("baseline")
        else:
            df["analysis_intensity"] = intensity
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if "file_name" in out.columns:
        out = out.drop_duplicates(subset=["file_name"], keep="first")
    return out


def _posthoc_resistant(posthoc: pd.DataFrame) -> pd.DataFrame:
    return posthoc[posthoc["resistance_intensity"].notna()].copy()


def _activation_rates(grouped: pd.core.groupby.generic.DataFrameGroupBy) -> pd.Series:
    totals = grouped[["activated_turn_count", "patient_turn_count"]].sum()
    return totals["activated_turn_count"] / totals["patient_turn_count"]


def summarize_posthoc(posthoc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    resistant = _posthoc_resistant(posthoc)
    metric_cols = [
        "activated_resistance_fidelity_mean",
        "activated_question_responsiveness_mean",
        "activated_information_yield_mean",
        "overall_question_responsiveness_mean",
        "overall_information_yield_mean",
        "diagnostic_certainty",
        "diagnostic_uncertainty",
        "activated_turn_count",
        "patient_turn_count",
    ]

    by_intensity = posthoc.groupby("analysis_intensity")[metric_cols].mean().reset_index()
    by_intensity["n"] = posthoc.groupby("analysis_intensity").size().values
    all_rates = _activation_rates(posthoc.groupby("analysis_intensity")).rename("activation_rate").reset_index()
    by_intensity = by_intensity.merge(all_rates, on="analysis_intensity", how="left")
    non_reframing = resistant[resistant["resistance_category"] != "reframing"].copy()
    non_reframing_rates = _activation_rates(non_reframing.groupby("analysis_intensity"))
    by_intensity = by_intensity.merge(
        non_reframing_rates.rename("non_reframing_activation_rate").reset_index(),
        on="analysis_intensity",
        how="left",
    )
    reframing = resistant[resistant["resistance_category"] == "reframing"].copy()
    reframing_rates = _activation_rates(reframing.groupby("analysis_intensity"))
    by_intensity = by_intensity.merge(
        reframing_rates.rename("reframing_activation_rate").reset_index(),
        on="analysis_intensity",
        how="left",
    )
    by_intensity["analysis_intensity"] = pd.Categorical(
        by_intensity["analysis_intensity"], INTENSITY_ORDER, ordered=True
    )
    by_intensity = by_intensity.sort_values("analysis_intensity")

    by_category = (
        resistant.groupby(["analysis_intensity", "resistance_category"])[metric_cols]
        .mean()
        .reset_index()
    )
    by_category["n"] = resistant.groupby(["analysis_intensity", "resistance_category"]).size().values
    by_category["activation_rate"] = _activation_rates(
        resistant.groupby(["analysis_intensity", "resistance_category"])
    ).values

    by_subcategory = (
        resistant.groupby(["analysis_intensity", "resistance_subcategory"])[metric_cols]
        .mean()
        .reset_index()
    )
    by_subcategory["n"] = resistant.groupby(["analysis_intensity", "resistance_subcategory"]).size().values
    by_subcategory["activation_rate"] = _activation_rates(
        resistant.groupby(["analysis_intensity", "resistance_subcategory"])
    ).values

    return by_intensity, by_category, by_subcategory


def merge_original_posthoc(original: pd.DataFrame, posthoc: pd.DataFrame) -> pd.DataFrame:
    original_resistant = original[original["analysis_intensity"] != "baseline"].copy()
    posthoc_resistant = _posthoc_resistant(posthoc).copy()
    merged = original_resistant.merge(
        posthoc_resistant,
        left_on=["analysis_intensity", "file"],
        right_on=["analysis_intensity", "file_name"],
        how="inner",
        suffixes=("_original", "_posthoc"),
    )
    return merged


def plot_quality_and_diagnosis(original_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered_intensity(original_by_intensity)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    ax = axes[0]
    colors = [PALETTE[str(x)] for x in df["analysis_intensity"]]
    ax.bar(df["analysis_intensity"].astype(str), df["rubric_avg"], color=colors)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Score")
    ax.set_title("Overall Conversation Quality")
    for i, value in enumerate(df["rubric_avg"]):
        ax.text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=9)

    ax = axes[1]
    width = 0.36
    x = list(range(len(df)))
    ax.bar([i - width / 2 for i in x], df["classification_accuracy"], width, label="Classification")
    ax.bar([i + width / 2 for i in x], df["text_match_accuracy"], width, label="Text match")
    ax.set_xticks(x, df["analysis_intensity"].astype(str))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Diagnostic Accuracy")
    ax.legend(frameon=False, loc="lower left")
    for i, row in enumerate(df.itertuples()):
        ax.text(i - width / 2, row.classification_accuracy + 0.015, f"{row.classification_accuracy:.2f}", ha="center", fontsize=8)
        ax.text(i + width / 2, row.text_match_accuracy + 0.015, f"{row.text_match_accuracy:.2f}", ha="center", fontsize=8)

    _save(fig, out_dir / "01_quality_and_diagnosis_by_intensity.png")


def plot_diagnostic_accuracy_by_intensity(original_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered_intensity(original_by_intensity)
    x = list(range(len(df)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.bar(
        [i - width / 2 for i in x],
        df["classification_accuracy"],
        width,
        color="#4C78A8",
        label="Classification accuracy",
    )
    ax.bar(
        [i + width / 2 for i in x],
        df["text_match_accuracy"],
        width,
        color="#F58518",
        label="Text match",
    )
    ax.set_xticks(x, df["analysis_intensity"].astype(str))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Diagnostic Accuracy by Resistance Intensity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    for i, row in enumerate(df.itertuples()):
        ax.text(i - width / 2, row.classification_accuracy + 0.015, f"{row.classification_accuracy:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, row.text_match_accuracy + 0.015, f"{row.text_match_accuracy:.2f}", ha="center", fontsize=9)
    _save(fig, out_dir / "09_diagnostic_accuracy_by_intensity.png")


def plot_rubric_components(original_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = _ordered_intensity(original_by_intensity)
    metrics = [
        ("dsm_coverage", "DSM coverage"),
        ("clinical_relevance", "Clinical relevance"),
        ("consistency", "Consistency"),
        ("diagnostic_justification", "Diagnostic justification"),
        ("empathy", "Empathy"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for metric, label in metrics:
        ax.plot(df["analysis_intensity"].astype(str), df[metric], marker="o", linewidth=2, label=label)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Score")
    ax.set_title("Original Evaluator Rubric Components")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save(fig, out_dir / "02_rubric_components_by_intensity.png")


def plot_client_mechanism(posthoc_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = posthoc_by_intensity.copy()
    df["analysis_intensity"] = pd.Categorical(df["analysis_intensity"], INTENSITY_ORDER, ordered=True)
    df = df.sort_values("analysis_intensity")
    resistant_df = df[df["analysis_intensity"].astype(str).isin(RESISTANT_ORDER)].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    x = resistant_df["analysis_intensity"].astype(str)
    colors = [PALETTE[str(v)] for v in x]

    ax = axes[0]
    width = 0.27
    positions = list(range(len(resistant_df)))
    ax.bar([p - width for p in positions], resistant_df["activation_rate"], width, color="#9CA3AF", label="All categories")
    ax.bar(positions, resistant_df["non_reframing_activation_rate"], width, color=colors, label="Non-reframing")
    ax.bar([p + width for p in positions], resistant_df["reframing_activation_rate"], width, color="#10B981", label="Reframing")
    ax.set_xticks(positions, x)
    ax.set_ylim(0, 1)
    ax.set_title("Resistance Activation Rate")
    ax.set_ylabel("Activated turns / patient turns")
    for i, value in enumerate(resistant_df["non_reframing_activation_rate"]):
        ax.text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    ax.bar(x, resistant_df["activated_resistance_fidelity_mean"], color=colors)
    ax.set_ylim(0, 5)
    ax.set_title("Resistance Fidelity")
    ax.set_ylabel("Score")
    for i, value in enumerate(resistant_df["activated_resistance_fidelity_mean"]):
        ax.text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=9)

    ax = axes[2]
    x = df["analysis_intensity"].astype(str)
    ax.plot(x, df["overall_question_responsiveness_mean"], marker="o", linewidth=2, label="Responsiveness")
    ax.plot(x, df["overall_information_yield_mean"], marker="o", linewidth=2, label="Information yield")
    ax.plot(x, df["diagnostic_certainty"], marker="o", linewidth=2, label="Diagnostic certainty")
    ax.set_ylim(0, 5)
    ax.set_title("Client-Side Usability")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    _save(fig, out_dir / "03_client_side_mechanism_by_intensity.png")


def plot_client_mechanism_separate(posthoc_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = posthoc_by_intensity.copy()
    df["analysis_intensity"] = pd.Categorical(df["analysis_intensity"], INTENSITY_ORDER, ordered=True)
    df = df.sort_values("analysis_intensity")
    resistant_df = df[df["analysis_intensity"].astype(str).isin(RESISTANT_ORDER)].copy()
    x_labels = resistant_df["analysis_intensity"].astype(str).tolist()
    colors = [PALETTE[str(v)] for v in x_labels]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.27
    positions = list(range(len(resistant_df)))
    ax.bar([p - width for p in positions], resistant_df["activation_rate"], width, color="#9CA3AF", label="All categories")
    ax.bar(positions, resistant_df["non_reframing_activation_rate"], width, color=colors, label="Non-reframing")
    ax.bar([p + width for p in positions], resistant_df["reframing_activation_rate"], width, color="#10B981", label="Reframing")
    ax.set_xticks(positions, x_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Activated turns / patient turns")
    ax.set_title("Resistance Activation Rate by Intensity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(resistant_df["non_reframing_activation_rate"]):
        ax.text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    _save(fig, out_dir / "03a_activation_rate_by_intensity.png")

    x_labels = df["analysis_intensity"].astype(str).tolist()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.34
    positions = list(range(len(df)))
    ax.bar(
        [p - width / 2 for p in positions],
        df["overall_question_responsiveness_mean"],
        width,
        color="#4C78A8",
        label="Responsiveness",
    )
    ax.bar(
        [p + width / 2 for p in positions],
        df["overall_information_yield_mean"],
        width,
        color="#59A14F",
        label="Information yield",
    )
    ax.set_xticks(positions, x_labels)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Score")
    ax.set_title("Client-Side Conversation Quality by Intensity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i - width / 2, row["overall_question_responsiveness_mean"] + 0.08, f"{row['overall_question_responsiveness_mean']:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, row["overall_information_yield_mean"] + 0.08, f"{row['overall_information_yield_mean']:.2f}", ha="center", fontsize=9)
    _save(fig, out_dir / "03c_client_usability_by_intensity.png")


def plot_resistance_fidelity(posthoc_by_intensity: pd.DataFrame, posthoc_by_category: pd.DataFrame, out_dir: Path) -> None:
    intensity_df = posthoc_by_intensity[
        posthoc_by_intensity["analysis_intensity"].astype(str).isin(RESISTANT_ORDER)
    ].copy()
    intensity_df["analysis_intensity"] = pd.Categorical(
        intensity_df["analysis_intensity"], RESISTANT_ORDER, ordered=True
    )
    intensity_df = intensity_df.sort_values("analysis_intensity")

    category_df = (
        posthoc_by_category.groupby("resistance_category")
        .agg(fidelity=("activated_resistance_fidelity_mean", "mean"))
        .reindex(CATEGORY_ORDER)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    x_labels = intensity_df["analysis_intensity"].astype(str).tolist()
    colors = [PALETTE[str(v)] for v in x_labels]
    ax.bar(x_labels, intensity_df["activated_resistance_fidelity_mean"], color=colors)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Score")
    ax.set_title("By Intensity")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(intensity_df["activated_resistance_fidelity_mean"]):
        ax.text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=9)

    ax = axes[1]
    ax.bar(category_df["resistance_category"], category_df["fidelity"], color="#4C78A8")
    ax.set_ylim(0, 5)
    ax.set_title("By Resistance Category")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(category_df["fidelity"]):
        ax.text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=9)

    fig.suptitle("Resistance Fidelity", y=1.02, fontsize=13)
    _save(fig, out_dir / "03b_resistance_fidelity.png")


def plot_subcategory_fidelity(posthoc_by_subcategory: pd.DataFrame, out_dir: Path) -> None:
    df = (
        posthoc_by_subcategory.groupby("resistance_subcategory")
        .agg(fidelity=("activated_resistance_fidelity_mean", "mean"))
        .sort_values("fidelity", ascending=True)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.barh(df["resistance_subcategory"], df["fidelity"], color="#4C78A8")
    ax.set_xlim(0, 5)
    ax.set_xlabel("Resistance fidelity")
    ax.set_title("Resistance Fidelity by Subcategory")
    ax.grid(axis="x", alpha=0.2)
    for i, value in enumerate(df["fidelity"]):
        ax.text(value + 0.03, i, f"{value:.2f}", va="center", fontsize=8)
    _save(fig, out_dir / "03d_subcategory_resistance_fidelity.png")


def plot_joint_category_heatmap(joint_by_category: pd.DataFrame, out_dir: Path) -> None:
    df = joint_by_category.copy()
    df["resistance_category"] = pd.Categorical(df["resistance_category"], CATEGORY_ORDER, ordered=True)
    df = df.sort_values("resistance_category")

    metrics = [
        ("rubric_avg", "Rubric avg"),
        ("diagnostic_justification", "Diag. justification"),
        ("classification_accuracy", "Class. acc."),
        ("overall_question_responsiveness_mean", "Responsiveness"),
        ("overall_information_yield_mean", "Info yield"),
        ("activated_resistance_fidelity_mean", "Fidelity"),
        ("diagnostic_certainty", "Diag. certainty"),
    ]
    matrix = df[[m for m, _ in metrics]].copy()
    scaled = matrix.copy()
    for col in scaled.columns:
        if col == "classification_accuracy":
            scaled[col] = scaled[col] * 5

    fig, ax = plt.subplots(figsize=(10, 4.6))
    image = ax.imshow(scaled.values, cmap="viridis", vmin=1, vmax=5)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics], rotation=35, ha="right")
    ax.set_yticks(range(len(df)), df["resistance_category"])
    ax.set_title("Joint Metrics by Resistance Category")
    for i in range(scaled.shape[0]):
        for j, (metric, _) in enumerate(metrics):
            value = matrix.iloc[i, j]
            text = f"{value:.2f}"
            text_color = "white" if scaled.iloc[i, j] < 2.6 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=text_color)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03, label="Score scale")
    _save(fig, out_dir / "04_joint_category_heatmap.png")


def plot_information_yield_scatter(merged: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    for intensity in RESISTANT_ORDER:
        subset = merged[merged["analysis_intensity"].astype(str) == intensity]
        ax.scatter(
            subset["overall_information_yield_mean"],
            subset["rubric_avg"],
            s=22,
            alpha=0.65,
            color=PALETTE[intensity],
            label=intensity,
        )
        mean_x = subset["overall_information_yield_mean"].mean()
        mean_y = subset["rubric_avg"].mean()
        sem_x = subset["overall_information_yield_mean"].sem()
        sem_y = subset["rubric_avg"].sem()
        ax.errorbar(
            mean_x,
            mean_y,
            xerr=sem_x,
            yerr=sem_y,
            fmt="o",
            color="black",
            ecolor=PALETTE[intensity],
            elinewidth=2,
            capsize=4,
            markersize=8,
        )
        ax.text(mean_x + 0.03, mean_y + 0.02, f"{intensity} mean", fontsize=8)
    corr = merged["overall_information_yield_mean"].corr(merged["rubric_avg"])
    x_values = merged["overall_information_yield_mean"]
    y_values = merged["rubric_avg"]
    slope, intercept = pd.Series(y_values).cov(pd.Series(x_values)) / pd.Series(x_values).var(), y_values.mean()
    intercept = y_values.mean() - slope * x_values.mean()
    line_x = pd.Series([x_values.min(), x_values.max()])
    ax.plot(line_x, intercept + slope * line_x, color="#111827", linewidth=2, linestyle="--", label="Linear trend")
    ax.set_xlim(0.8, 5.1)
    ax.set_ylim(1.8, 4.1)
    ax.set_xlabel("Overall information yield")
    ax.set_ylabel("Original evaluator rubric average")
    ax.set_title(f"Information Yield vs Conversation Quality (r = {corr:.2f})")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, title="Intensity", loc="lower right")
    _save(fig, out_dir / "05_information_yield_vs_rubric_avg.png")


def plot_information_yield_summary(merged: pd.DataFrame, out_dir: Path) -> None:
    summary = (
        merged.groupby("analysis_intensity")
        .agg(
            information_yield=("overall_information_yield_mean", "mean"),
            information_yield_sem=("overall_information_yield_mean", "sem"),
            rubric_avg=("rubric_avg", "mean"),
            rubric_avg_sem=("rubric_avg", "sem"),
        )
        .reindex(RESISTANT_ORDER)
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(7.4, 4.7))
    x = range(len(summary))
    ax1.errorbar(
        x,
        summary["information_yield"],
        yerr=summary["information_yield_sem"],
        marker="o",
        linewidth=2.5,
        capsize=4,
        label="Information yield",
        color="#2563EB",
    )
    ax1.errorbar(
        x,
        summary["rubric_avg"],
        yerr=summary["rubric_avg_sem"],
        marker="o",
        linewidth=2.5,
        capsize=4,
        label="Rubric average",
        color="#DC2626",
    )
    ax1.set_xticks(list(x), summary["analysis_intensity"])
    ax1.set_ylim(0, 5)
    ax1.set_ylabel("Mean score")
    ax1.set_title("Information Yield and Conversation Quality by Intensity")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False)
    _save(fig, out_dir / "05b_information_yield_and_rubric_summary.png")


def plot_high_subcategory_client_metrics(posthoc_by_subcategory: pd.DataFrame, out_dir: Path) -> None:
    df = posthoc_by_subcategory[posthoc_by_subcategory["analysis_intensity"].astype(str) == "high"].copy()
    df = df.sort_values("overall_information_yield_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6.3))
    y = range(len(df))
    ax.barh([i - 0.18 for i in y], df["overall_question_responsiveness_mean"], height=0.34, label="Responsiveness")
    ax.barh([i + 0.18 for i in y], df["overall_information_yield_mean"], height=0.34, label="Information yield")
    ax.set_yticks(list(y), df["resistance_subcategory"])
    ax.set_xlim(0, 5)
    ax.set_xlabel("Score")
    ax.set_title("High Intensity: Client-Side Usability by Subcategory")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    _save(fig, out_dir / "06_high_subcategory_client_usability.png")


def plot_diagnostic_certainty_by_category(posthoc_by_category: pd.DataFrame, out_dir: Path) -> None:
    df = posthoc_by_category.copy()
    pivot = df.pivot_table(
        index="resistance_category",
        columns="analysis_intensity",
        values="diagnostic_certainty",
        aggfunc="mean",
    )
    pivot = pivot.reindex(CATEGORY_ORDER)
    pivot = pivot[[c for c in RESISTANT_ORDER if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = list(range(len(pivot.index)))
    width = 0.24
    offsets = [-width, 0, width]
    for offset, intensity in zip(offsets, RESISTANT_ORDER):
        values = pivot[intensity]
        ax.bar(
            [i + offset for i in x],
            values,
            width,
            color=PALETTE[intensity],
            label=intensity,
        )
    ax.set_xticks(x, pivot.index, rotation=25, ha="right")
    ax.set_ylim(0, 5)
    ax.set_ylabel("Diagnostic certainty")
    ax.set_title("Diagnostic Certainty by Category and Intensity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_dir / "07_diagnostic_certainty_by_category.png")


def plot_diagnostic_certainty_by_intensity(posthoc_by_intensity: pd.DataFrame, out_dir: Path) -> None:
    df = posthoc_by_intensity.copy()
    df["analysis_intensity"] = pd.Categorical(
        df["analysis_intensity"], INTENSITY_ORDER, ordered=True
    )
    df = df.sort_values("analysis_intensity")
    labels = df["analysis_intensity"].astype(str).tolist()
    colors = [PALETTE[label] for label in labels]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(labels, df["diagnostic_certainty"], color=colors)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Diagnostic certainty")
    ax.set_title("Diagnostic Certainty by Intensity")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(df["diagnostic_certainty"]):
        ax.text(i, value + 0.05, f"{value:.2f}", ha="center", fontsize=9)
    _save(fig, out_dir / "07b_diagnostic_certainty_by_intensity.png")


def plot_stress_test_comparison(
    original: pd.DataFrame,
    original_by_intensity: pd.DataFrame,
    posthoc_by_intensity: pd.DataFrame,
    stress_eval_path: Path,
    stress_posthoc_path: Path,
    out_dir: Path,
) -> None:
    if not stress_eval_path.exists() or not stress_posthoc_path.exists():
        print("Skipped stress-test comparison: evaluator files were not found")
        return

    high_original = original_by_intensity.loc[
        original_by_intensity["analysis_intensity"] == "high"
    ].iloc[0]
    high_original_rows = original.loc[original["analysis_intensity"] == "high"]
    high_posthoc = posthoc_by_intensity.loc[
        posthoc_by_intensity["analysis_intensity"] == "high"
    ].iloc[0]

    stress_eval = pd.read_csv(stress_eval_path)
    stress_posthoc = pd.read_csv(stress_posthoc_path)
    stress_classification = (
        stress_eval["diagnosis_classification"].str.lower()
        == stress_eval["expected_diagnosis"].str.lower()
    ).mean()

    accuracy_labels = ["Classification", "Text match"]
    high_accuracy = [
        high_original["classification_accuracy"],
        high_original["text_match_accuracy"],
    ]
    stress_accuracy = [stress_classification, stress_eval["diagnosis_match"].mean()]

    score_labels = ["Responsiveness", "Info. yield", "Confidence", "Justification", "Certainty"]
    high_scores = [
        high_posthoc["overall_question_responsiveness_mean"],
        high_posthoc["overall_information_yield_mean"],
        high_original_rows["confidence"].mean(),
        high_original["diagnostic_justification"],
        high_posthoc["diagnostic_certainty"],
    ]
    stress_scores = [
        stress_posthoc["overall_question_responsiveness_mean"].mean(),
        stress_posthoc["overall_information_yield_mean"].mean(),
        stress_eval["classification_confidence"].mean(),
        stress_eval["rubric_diagnostic_justification"].mean(),
        stress_posthoc["diagnostic_certainty"].mean(),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), gridspec_kw={"width_ratios": [0.8, 1.7]})
    width = 0.34
    colors = ["#4C78A8", "#E45756"]

    for ax, labels, high_values, stress_values, limit, ylabel in [
        (axes[0], accuracy_labels, high_accuracy, stress_accuracy, 1.05, "Accuracy"),
        (axes[1], score_labels, high_scores, stress_scores, 5.2, "Mean score (1-5)"),
    ]:
        x = list(range(len(labels)))
        ax.bar([i - width / 2 for i in x], high_values, width, color=colors[0], label="Main high")
        ax.bar([i + width / 2 for i in x], stress_values, width, color=colors[1], label="Stress test")
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylim(0, limit)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        for i, value in enumerate(high_values):
            ax.text(i - width / 2, value + limit * 0.025, f"{value:.2f}", ha="center", fontsize=8)
        for i, value in enumerate(stress_values):
            ax.text(i + width / 2, value + limit * 0.025, f"{value:.2f}", ha="center", fontsize=8)

    axes[0].set_title("Diagnostic Accuracy")
    axes[1].set_title("Patient-Response and Diagnostic Scores")
    axes[1].legend(frameon=False, loc="lower left")
    _save(fig, out_dir / "10_stress_test_comparison.png")


def plot_certainty_accuracy_delta(original_by_subcategory: pd.DataFrame, posthoc_by_subcategory: pd.DataFrame, out_dir: Path) -> None:
    certainty = posthoc_by_subcategory.pivot_table(
        index="resistance_subcategory",
        columns="analysis_intensity",
        values="diagnostic_certainty",
        aggfunc="mean",
    )
    accuracy = original_by_subcategory.pivot_table(
        index="subcategory",
        columns="analysis_intensity",
        values="classification_accuracy",
        aggfunc="mean",
    )
    delta = pd.DataFrame(
        {
            "certainty_delta": certainty["high"] - certainty["low"],
            "accuracy_delta": accuracy["high"] - accuracy["low"],
        }
    ).dropna()
    corr = delta["certainty_delta"].corr(delta["accuracy_delta"])

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axhline(0, color="#9CA3AF", linewidth=1)
    ax.axvline(0, color="#9CA3AF", linewidth=1)
    ax.scatter(delta["certainty_delta"], delta["accuracy_delta"], s=55, color="#4C78A8", alpha=0.85)
    for name, row in delta.iterrows():
        label = name.replace("_", " ")
        ax.text(row["certainty_delta"] + 0.01, row["accuracy_delta"] + 0.003, label, fontsize=7)
    ax.set_xlabel("Change in diagnostic certainty, high - low")
    ax.set_ylabel("Change in classification accuracy, high - low")
    ax.set_title(f"Certainty Change vs Accuracy Change by Subcategory (r = {corr:.2f})")
    ax.set_xlim(delta["certainty_delta"].min() - 0.08, delta["certainty_delta"].max() + 0.16)
    ax.set_ylim(delta["accuracy_delta"].min() - 0.04, delta["accuracy_delta"].max() + 0.04)
    ax.grid(alpha=0.2)
    _save(fig, out_dir / "08_certainty_vs_accuracy_delta_by_subcategory.png")


def write_summaries(
    out_dir: Path,
    original: pd.DataFrame,
    posthoc_by_intensity: pd.DataFrame,
    posthoc_by_category: pd.DataFrame,
    posthoc_by_subcategory: pd.DataFrame,
    merged: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    original_resistant = original[original["analysis_intensity"] != "baseline"].copy()
    original_by_category = (
        original_resistant.groupby("category")
        .agg(
            n=("file", "count"),
            classification_accuracy=("classification_match", "mean"),
            text_match_accuracy=("text_match", "mean"),
            rubric_avg=("rubric_avg", "mean"),
            dsm_coverage=("dsm_coverage", "mean"),
            consistency=("consistency", "mean"),
            diagnostic_justification=("diagnostic_justification", "mean"),
            empathy=("empathy", "mean"),
        )
        .reset_index()
    )
    posthoc_cat = (
        posthoc_by_category.groupby("resistance_category")
        .agg(
            activation_rate=("activation_rate", "mean"),
            activated_resistance_fidelity_mean=("activated_resistance_fidelity_mean", "mean"),
            overall_question_responsiveness_mean=("overall_question_responsiveness_mean", "mean"),
            overall_information_yield_mean=("overall_information_yield_mean", "mean"),
            diagnostic_certainty=("diagnostic_certainty", "mean"),
        )
        .reset_index()
    )
    joint_by_category = original_by_category.merge(
        posthoc_cat,
        left_on="category",
        right_on="resistance_category",
        how="inner",
    )

    original_by_subcategory = (
        original_resistant.groupby("subcategory")
        .agg(
            n=("file", "count"),
            classification_accuracy=("classification_match", "mean"),
            rubric_avg=("rubric_avg", "mean"),
            diagnostic_justification=("diagnostic_justification", "mean"),
        )
        .reset_index()
    )
    posthoc_sub = (
        posthoc_by_subcategory.groupby("resistance_subcategory")
        .agg(
            activation_rate=("activation_rate", "mean"),
            activated_resistance_fidelity_mean=("activated_resistance_fidelity_mean", "mean"),
            overall_question_responsiveness_mean=("overall_question_responsiveness_mean", "mean"),
            overall_information_yield_mean=("overall_information_yield_mean", "mean"),
            diagnostic_certainty=("diagnostic_certainty", "mean"),
        )
        .reset_index()
    )
    joint_by_subcategory = original_by_subcategory.merge(
        posthoc_sub,
        left_on="subcategory",
        right_on="resistance_subcategory",
        how="inner",
    )

    posthoc_by_intensity.to_csv(out_dir / "posthoc_by_intensity.csv", index=False)
    posthoc_by_category.to_csv(out_dir / "posthoc_by_intensity_category.csv", index=False)
    posthoc_by_subcategory.to_csv(out_dir / "posthoc_by_intensity_subcategory.csv", index=False)
    merged.to_csv(out_dir / "joined_conversation_level.csv", index=False)
    joint_by_category.to_csv(out_dir / "joint_by_category.csv", index=False)
    joint_by_subcategory.to_csv(out_dir / "joint_by_subcategory.csv", index=False)
    return joint_by_category, joint_by_subcategory


def main() -> None:
    parser = argparse.ArgumentParser(description="Create final report figures.")
    parser.add_argument(
        "--original-analysis-dir",
        type=Path,
        default=Path("analysis/intensity_comparison_gemini_20260716_balanced5"),
    )
    parser.add_argument(
        "--low-posthoc",
        type=Path,
        default=Path("chat_logs/posthoc_low_working_copy_20260717/posthoc_eval/posthoc_metrics_summary.csv"),
    )
    parser.add_argument(
        "--baseline-posthoc",
        type=Path,
        default=Path("chat_logs/posthoc_baseline_working_copy_20260728/posthoc_eval/posthoc_metrics_summary.csv"),
    )
    parser.add_argument(
        "--medium-posthoc",
        type=Path,
        default=Path("chat_logs/posthoc_medium_working_copy_20260717/posthoc_eval/posthoc_metrics_summary.csv"),
    )
    parser.add_argument(
        "--high-posthoc",
        type=Path,
        default=Path("chat_logs/posthoc_high_working_copy_20260716/posthoc_eval/posthoc_metrics_summary.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/resistance_experiment_figures"),
    )
    parser.add_argument(
        "--stress-eval",
        type=Path,
        default=Path(
            "chat_logs/forced_high_level3_stress_5profiles_20260803/"
            "batch_eval_gemini/gemini-2.5-flash_summary.csv"
        ),
    )
    parser.add_argument(
        "--stress-posthoc",
        type=Path,
        default=Path(
            "chat_logs/forced_high_level3_stress_5profiles_20260803/"
            "posthoc_eval/posthoc_metrics_summary.csv"
        ),
    )
    args = parser.parse_args()

    _ensure_dir(args.output_dir)

    original = pd.read_csv(args.original_analysis_dir / "combined_rows.csv")
    original_by_intensity = pd.read_csv(args.original_analysis_dir / "by_intensity.csv")
    posthoc = _load_posthoc(
        {
            "baseline": args.baseline_posthoc,
            "low": args.low_posthoc,
            "medium": args.medium_posthoc,
            "high": args.high_posthoc,
        }
    )

    posthoc_by_intensity, posthoc_by_category, posthoc_by_subcategory = summarize_posthoc(posthoc)
    merged = merge_original_posthoc(original, posthoc)
    joint_by_category, _joint_by_subcategory = write_summaries(
        args.output_dir,
        original,
        posthoc_by_intensity,
        posthoc_by_category,
        posthoc_by_subcategory,
        merged,
    )

    plot_quality_and_diagnosis(original_by_intensity, args.output_dir)
    plot_diagnostic_accuracy_by_intensity(original_by_intensity, args.output_dir)
    plot_rubric_components(original_by_intensity, args.output_dir)
    plot_client_mechanism(posthoc_by_intensity, args.output_dir)
    plot_client_mechanism_separate(posthoc_by_intensity, args.output_dir)
    plot_resistance_fidelity(posthoc_by_intensity, posthoc_by_category, args.output_dir)
    plot_subcategory_fidelity(posthoc_by_subcategory, args.output_dir)
    plot_joint_category_heatmap(joint_by_category, args.output_dir)
    plot_information_yield_scatter(merged, args.output_dir)
    plot_information_yield_summary(merged, args.output_dir)
    plot_high_subcategory_client_metrics(posthoc_by_subcategory, args.output_dir)
    plot_diagnostic_certainty_by_category(posthoc_by_category, args.output_dir)
    plot_diagnostic_certainty_by_intensity(posthoc_by_intensity, args.output_dir)
    plot_stress_test_comparison(
        original,
        original_by_intensity,
        posthoc_by_intensity,
        args.stress_eval,
        args.stress_posthoc,
        args.output_dir,
    )
    original_by_subcategory = pd.read_csv(args.original_analysis_dir / "by_intensity_subcategory.csv")
    plot_certainty_accuracy_delta(original_by_subcategory, posthoc_by_subcategory, args.output_dir)

    print(f"\nConversation-level joined rows: {len(merged)}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
