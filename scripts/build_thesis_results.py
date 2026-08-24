#!/usr/bin/env python3
"""Build thesis tables and figures from the final RAG-reprocessed logs."""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.response_features import response_features


CONDITIONS = ["baseline", "low", "medium", "high", "extreme"]
CATEGORY_ORDER = ["withholding", "diverting", "reframing", "contesting", "controlling"]
COLORS = {
    "baseline": "#6B7280",
    "low": "#2A9D8F",
    "medium": "#E9C46A",
    "high": "#E76F51",
    "extreme": "#8E4A7B",
}
DISPLAY = {name: name.capitalize() for name in CONDITIONS}
BINARY_METRICS = {"classification_accuracy", "text_match_accuracy"}


def nested(data: dict, *keys: str):
    value = data
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def mean_turn_features(turns: list[dict]) -> tuple[float | None, float | None, float | None]:
    if not turns:
        return None, None, None
    features = [response_features(str(turn.get("answer", ""))) for turn in turns]
    return tuple(
        float(np.mean([feature[key] for feature in features]))
        for key in ("word_count", "is_short_answer", "is_nonresponse")
    )


def load_record(path: Path, condition: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    metadata = data.get("metadata") or {}
    activation = metadata.get("resistance_activation") or {}
    llm_eval = nested(data, "evaluation", "llm_evaluation") or {}
    diagnosis_eval = nested(data, "evaluation", "diagnosis_evaluation") or {}
    client = nested(data, "posthoc_evaluation", "client_side") or {}
    diagnosis_side = nested(data, "posthoc_evaluation", "diagnosis_side") or {}
    word_counts = []
    short_answers = []
    nonresponses = []
    conversation = data.get("conversation") or []
    for index, message in enumerate(conversation):
        if message.get("role") != "patient" or index == 1:
            continue
        question = ""
        if index > 0 and conversation[index - 1].get("role") == "assistant":
            question = str(conversation[index - 1].get("content", ""))
        if "?" not in question:
            continue
        answer = str(message.get("content", ""))
        features = response_features(answer)
        word_counts.append(features["word_count"])
        short_answers.append(features["is_short_answer"])
        nonresponses.append(features["is_nonresponse"])

    turn_scores = nested(data, "posthoc_evaluation", "turn_scores") or []
    activated_scores = [turn for turn in turn_scores if turn.get("resistance_activated")]
    eligible_nonactivated_scores = [
        turn
        for turn in turn_scores
        if turn.get("resistance_eligible") is True
        and not turn.get("resistance_activated")
    ]
    active_words, active_short, active_nonresponse = mean_turn_features(activated_scores)

    eligible_nonactivated_information_yield = [
        turn.get("information_yield")
        for turn in eligible_nonactivated_scores
        if turn.get("information_yield") is not None
    ]

    patient_turns = activation.get("patient_turns")
    if patient_turns is None:
        patient_turns = client.get("patient_turn_count")
    activated_turns = activation.get("activated_turns")
    if activated_turns is None:
        activated_turns = client.get("activated_turn_count")
    activation_rate = (
        activated_turns / patient_turns
        if condition != "baseline" and patient_turns and activated_turns is not None
        else 0.0
    )

    expected = str(diagnosis_eval.get("expected") or metadata.get("patient_profile") or "").lower()
    classified = str(
        nested(llm_eval, "diagnosis_classification", "classified_as")
        or diagnosis_eval.get("classification")
        or ""
    ).lower()

    rubric = llm_eval.get("rubric_scores") or {}
    text_match = diagnosis_eval.get("matches")
    if text_match is None:
        text_match = nested(llm_eval, "diagnosis_accuracy", "matches_profile")

    return {
        "file_name": path.name,
        "condition": condition,
        "patient_profile": metadata.get("patient_profile"),
        "resistance_dimension": metadata.get("resistance_dimension"),
        "resistance_category": metadata.get("resistance_category"),
        "resistance_subcategory": metadata.get("resistance_subcategory"),
        "activation_rate": activation_rate,
        "fidelity": client.get("activated_resistance_fidelity_mean"),
        "responsiveness": client.get("overall_question_responsiveness_mean"),
        "information_yield": client.get("overall_information_yield_mean"),
        "activated_responsiveness": client.get("activated_question_responsiveness_mean"),
        "activated_information_yield": client.get("activated_information_yield_mean"),
        "nonactivated_responsiveness": client.get("nonactivated_question_responsiveness_mean"),
        "nonactivated_information_yield": client.get("nonactivated_information_yield_mean"),
        "eligible_nonactivated_information_yield": (
            float(np.mean(eligible_nonactivated_information_yield))
            if eligible_nonactivated_information_yield
            else None
        ),
        "activated_mean_words": active_words,
        "activated_short_answer_rate": active_short,
        "activated_nonresponse_rate": active_nonresponse,
        "mean_words": np.mean(word_counts) if word_counts else None,
        "short_answer_rate": np.mean(short_answers) if short_answers else None,
        "nonresponse_rate": np.mean(nonresponses) if nonresponses else None,
        "dsm_coverage": rubric.get("dsm_coverage"),
        "clinical_relevance": rubric.get("clinical_relevance"),
        "consistency": rubric.get("consistency"),
        "diagnostic_justification": rubric.get("diagnostic_justification"),
        "empathy": rubric.get("empathy"),
        "conversation_rubric_mean": np.mean(
            [
                rubric.get("dsm_coverage"),
                rubric.get("clinical_relevance"),
                rubric.get("consistency"),
                rubric.get("empathy"),
            ]
        )
        if all(rubric.get(key) is not None for key in ["dsm_coverage", "clinical_relevance", "consistency", "empathy"])
        else None,
        "classification_accuracy": float(bool(expected) and classified == expected),
        "text_match_accuracy": float(bool(text_match)),
        "classification_confidence": nested(llm_eval, "diagnosis_classification", "confidence")
        or diagnosis_eval.get("classification_confidence"),
        "diagnostic_certainty": diagnosis_side.get("diagnostic_certainty"),
    }


def load_logs(root: Path) -> pd.DataFrame:
    records = []
    for condition in CONDITIONS:
        paths = sorted((root / condition).glob("chat_*.json"))
        if not paths:
            raise FileNotFoundError(f"No chat logs found for {condition}: {root / condition}")
        records.extend(load_record(path, condition) for path in paths)
    return pd.DataFrame(records)


def ordered_summary(df: pd.DataFrame, group: str) -> pd.DataFrame:
    numeric = df.select_dtypes(include=["number"]).columns
    summary = df.groupby(group, dropna=False)[numeric].mean().reset_index()
    if group == "condition":
        summary[group] = pd.Categorical(summary[group], CONDITIONS, ordered=True)
        summary = summary.sort_values(group)
    return summary


def rq4_activated_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "activated_mean_words",
        "activated_short_answer_rate",
        "activated_nonresponse_rate",
        "activated_responsiveness",
        "activated_information_yield",
    ]
    resistant = df[df["condition"] != "baseline"]
    summary = resistant.groupby("resistance_category")[columns].mean().reindex(CATEGORY_ORDER)
    summary.insert(0, "turn_scope", "activated turns")

    baseline = df[df["condition"] == "baseline"]
    baseline_row = pd.DataFrame(
        {
            "turn_scope": ["all turns (reference)"],
            "activated_mean_words": [baseline["mean_words"].mean()],
            "activated_short_answer_rate": [baseline["short_answer_rate"].mean()],
            "activated_nonresponse_rate": [baseline["nonresponse_rate"].mean()],
            "activated_responsiveness": [baseline["responsiveness"].mean()],
            "activated_information_yield": [baseline["information_yield"].mean()],
        },
        index=["baseline"],
    )
    return pd.concat([baseline_row, summary]).rename_axis("condition_or_category").reset_index()


def reframing_turn_scope_summary(df: pd.DataFrame) -> pd.DataFrame:
    reframing = df[df["resistance_category"] == "reframing"]
    columns = [
        "activated_responsiveness",
        "nonactivated_responsiveness",
        "activated_information_yield",
        "nonactivated_information_yield",
        "eligible_nonactivated_information_yield",
    ]
    by_condition = reframing.groupby("condition", observed=True)[columns].mean().reindex(CONDITIONS[1:])
    by_condition.loc["all resistant conditions"] = reframing[columns].mean()
    return by_condition.rename_axis("condition").reset_index()


def style_axis(ax, ylim=(0, 5.15)):
    ax.set_ylim(*ylim)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


def grouped_mean_ci(df: pd.DataFrame, group: str, labels: list[str], metric: str):
    rng = np.random.default_rng(20260810 + zlib.crc32(metric.encode("utf-8")))
    means = []
    lower = []
    upper = []
    for label in labels:
        values = df.loc[df[group] == label, metric].dropna().to_numpy(dtype=float)
        mean = values.mean()
        if metric in BINARY_METRICS:
            low, high = proportion_confint(int(values.sum()), len(values), method="wilson")
        else:
            draws = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
        means.append(mean)
        lower.append(mean - low)
        upper.append(high - mean)
    return np.asarray(means), np.asarray([lower, upper])


def save(fig, output: Path, stem: str):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_manipulation(df: pd.DataFrame, summary: pd.DataFrame, output: Path):
    resistant = summary[summary["condition"] != "baseline"]
    condition_labels = [str(value) for value in resistant["condition"]]
    labels = [DISPLAY[value] for value in condition_labels]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for axis, metric, color, ylabel, ylim in [
        (axes[0], "activation_rate", "#2667A8", "Observed activation rate", (0, 1.02)),
        (axes[1], "fidelity", "#8E4A7B", "Resistance fidelity (1-5)", (4.7, 5.02)),
    ]:
        means, errors = grouped_mean_ci(df, "condition", condition_labels, metric)
        axis.errorbar(x, means, yerr=errors, color=color, marker="o", linewidth=2.2, capsize=3)
        axis.set_xticks(x, labels)
        axis.set_ylabel(ylabel)
        style_axis(axis, ylim)
    fig.tight_layout(w_pad=2.4)
    save(fig, output, "manipulation_check_by_intensity")


def plot_conversation(df: pd.DataFrame, summary: pd.DataFrame, output: Path):
    condition_labels = [str(value) for value in summary["condition"]]
    labels = [DISPLAY[value] for value in condition_labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))

    for metric, label, color in [
        ("conversation_rubric_mean", "Conversation rubric", "#2A9D8F"),
        ("responsiveness", "Question responsiveness", "#2667A8"),
        ("information_yield", "Information yield", "#D97706"),
    ]:
        means, errors = grouped_mean_ci(df, "condition", condition_labels, metric)
        ax.errorbar(
            x,
            means,
            yerr=errors,
            marker="o",
            linewidth=2.2,
            capsize=3,
            label=label,
            color=color,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean score (1-5)")
    style_axis(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    fig.tight_layout()
    save(fig, output, "conversation_quality_by_intensity")


def plot_diagnosis(df: pd.DataFrame, summary: pd.DataFrame, output: Path):
    condition_labels = [str(value) for value in summary["condition"]]
    labels = [DISPLAY[value] for value in condition_labels]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))

    for metric, label, color in [
        ("classification_accuracy", "Classification accuracy", "#2667A8"),
        ("text_match_accuracy", "Text-match accuracy", "#2A9D8F"),
    ]:
        means, errors = grouped_mean_ci(df, "condition", condition_labels, metric)
        axes[0].errorbar(x, means, yerr=errors, marker="o", linewidth=2.2, capsize=3, label=label, color=color)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Accuracy")
    style_axis(axes[0], (0, 1.05))
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    for metric, label, color in [
        ("diagnostic_justification", "Diagnostic justification", "#D97706"),
        ("diagnostic_certainty", "Diagnostic certainty", "#8E4A7B"),
    ]:
        means, errors = grouped_mean_ci(df, "condition", condition_labels, metric)
        axes[1].errorbar(x, means, yerr=errors, marker="o", linewidth=2.2, capsize=3, label=label, color=color)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Mean score (1-5)")
    style_axis(axes[1])
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    fig.tight_layout(w_pad=2.1)
    save(fig, output, "diagnostic_quality_by_intensity")


def plot_category_extreme(df: pd.DataFrame, output: Path):
    extreme = df[df["condition"] == "extreme"]
    summary = ordered_summary(extreme, "resistance_category").sort_values("classification_accuracy")
    labels = summary["resistance_category"].str.replace("_", " ").str.title()
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    width = 0.34
    category_labels = summary["resistance_category"].tolist()
    class_means, class_errors = grouped_mean_ci(extreme, "resistance_category", category_labels, "classification_accuracy")
    text_means, text_errors = grouped_mean_ci(extreme, "resistance_category", category_labels, "text_match_accuracy")
    ax.barh(y - width / 2, class_means, xerr=class_errors, capsize=2, height=width, color="#2667A8", label="Classification")
    ax.barh(y + width / 2, text_means, xerr=text_errors, capsize=2, height=width, color="#2A9D8F", label="Text match")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#D1D5DB", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    fig.tight_layout()
    save(fig, output, "extreme_diagnostic_accuracy_by_category")


def plot_diagnosis_by_category(df: pd.DataFrame, output: Path):
    resistant = df[df["condition"] != "baseline"]
    category_labels = [
        label for label in CATEGORY_ORDER
        if label in set(resistant["resistance_category"].dropna())
    ]
    labels = [label.title() for label in category_labels]
    y = np.arange(len(labels))
    height = 0.34

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for offset, metric, label, color in [
        (-height / 2, "diagnostic_justification", "Diagnostic justification", "#D97706"),
        (height / 2, "diagnostic_certainty", "Diagnostic certainty", "#8E4A7B"),
    ]:
        means, errors = grouped_mean_ci(
            resistant, "resistance_category", category_labels, metric
        )
        ax.barh(
            y + offset,
            means,
            xerr=errors,
            capsize=2,
            height=height,
            color=color,
            label=label,
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(1, 5.05)
    ax.set_xlabel("Mean score (1-5)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#D1D5DB", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    fig.tight_layout()
    save(fig, output, "diagnostic_quality_by_category")


def plot_yield_quartiles(df: pd.DataFrame, output: Path):
    valid = df.dropna(subset=["information_yield"]).copy()
    valid["quartile"] = pd.qcut(
        valid["information_yield"].rank(method="first"),
        4,
        labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"],
    )
    summary = valid.groupby("quartile", observed=True).agg(
        classification_accuracy=("classification_accuracy", "mean"),
        text_match_accuracy=("text_match_accuracy", "mean"),
        diagnostic_certainty=("diagnostic_certainty", "mean"),
    )
    x = np.arange(len(summary))
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.8))
    axes[0].plot(x, summary["classification_accuracy"], marker="o", linewidth=2.2,
                 color="#2667A8", label="Classification accuracy")
    axes[0].plot(x, summary["text_match_accuracy"], marker="o", linewidth=2.2,
                 color="#2A9D8F", label="Text-match accuracy")
    axes[0].set_xticks(x, summary.index)
    axes[0].set_ylabel("Accuracy")
    style_axis(axes[0], (0.5, 1.03))
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    axes[1].plot(x, summary["diagnostic_certainty"], marker="o", linewidth=2.2,
                 color="#8E4A7B")
    axes[1].set_xticks(x, summary.index)
    axes[1].set_ylabel("Diagnostic certainty (1-5)")
    style_axis(axes[1], (2.8, 4.4))
    fig.tight_layout(h_pad=2.0)
    save(fig, output, "diagnostic_outcomes_by_information_yield_quartile")


def main():
    parser = argparse.ArgumentParser(
        description="Build thesis tables and figures from evaluated conversation logs."
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        required=True,
        help="Directory containing baseline, low, medium, high, and extreme logs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/thesis_results"),
        help="Directory for generated CSV files and figures.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_logs(args.logs_dir)
    intensity = ordered_summary(df, "condition")
    category = ordered_summary(df[df["condition"] != "baseline"], "resistance_category")
    subcategory = ordered_summary(df[df["condition"] != "baseline"], "resistance_subcategory")

    df.to_csv(args.output_dir / "conversation_level_metrics.csv", index=False)
    intensity.to_csv(args.output_dir / "metrics_by_intensity.csv", index=False)
    category.to_csv(args.output_dir / "metrics_by_category.csv", index=False)
    subcategory.to_csv(args.output_dir / "metrics_by_subcategory.csv", index=False)
    rq4_activated_category_summary(df).to_csv(
        args.output_dir / "rq4_activated_by_category.csv", index=False
    )
    reframing_turn_scope_summary(df).to_csv(
        args.output_dir / "rq4_reframing_active_vs_nonactive.csv", index=False
    )

    plot_manipulation(df, intensity, args.output_dir)
    plot_conversation(df, intensity, args.output_dir)
    plot_diagnosis(df, intensity, args.output_dir)
    plot_diagnosis_by_category(df, args.output_dir)
    plot_category_extreme(df, args.output_dir)
    plot_yield_quartiles(df, args.output_dir)
    print(intensity.to_string(index=False))


if __name__ == "__main__":
    main()
