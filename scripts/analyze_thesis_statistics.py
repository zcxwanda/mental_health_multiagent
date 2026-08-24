#!/usr/bin/env python3
"""Run inferential analyses for the thesis results."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.genmod.families import Binomial
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint


CONDITIONS = ["baseline", "low", "medium", "high", "extreme"]
CONTINUOUS_OUTCOMES = [
    "conversation_rubric_mean",
    "responsiveness",
    "information_yield",
    "diagnostic_justification",
    "diagnostic_certainty",
    "mean_words",
    "short_answer_rate",
    "nonresponse_rate",
]
CATEGORY_OUTCOMES = [
    "activation_rate",
    "conversation_rubric_mean",
    "responsiveness",
    "information_yield",
    "mean_words",
    "short_answer_rate",
    "nonresponse_rate",
]
CATEGORY_DIAGNOSTIC_OUTCOMES = [
    "diagnostic_justification",
    "diagnostic_certainty",
]
BINARY_OUTCOMES = ["classification_accuracy", "text_match_accuracy"]
RQ4_ACTIVATED_CATEGORY_OUTCOMES = [
    "activated_mean_words",
    "activated_short_answer_rate",
    "activated_nonresponse_rate",
    "activated_responsiveness",
    "activated_information_yield",
]


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        candidate = (count - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def epsilon_squared(statistic: float, group_count: int, sample_size: int) -> float:
    if sample_size <= group_count:
        return float("nan")
    return max(0.0, (statistic - group_count + 1) / (sample_size - group_count))


def bootstrap_mean_ci(values: pd.Series, rng: np.random.Generator, draws: int) -> tuple[float, float]:
    data = values.dropna().to_numpy(dtype=float)
    if len(data) == 0:
        return float("nan"), float("nan")
    samples = rng.choice(data, size=(draws, len(data)), replace=True).mean(axis=1)
    return tuple(np.quantile(samples, [0.025, 0.975]))


def wilson_proportion_ci(values: pd.Series) -> tuple[float, float]:
    data = values.dropna().to_numpy(dtype=float)
    if len(data) == 0:
        return float("nan"), float("nan")
    return tuple(proportion_confint(int(data.sum()), len(data), method="wilson"))


def summarize_with_ci(
    df: pd.DataFrame,
    group_column: str,
    outcomes: list[str],
    draws: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for group, frame in df.groupby(group_column, dropna=False, observed=True):
        for outcome in outcomes:
            values = frame[outcome].dropna()
            if outcome in BINARY_OUTCOMES:
                low, high = wilson_proportion_ci(values)
            else:
                low, high = bootstrap_mean_ci(values, rng, draws)
            rows.append(
                {
                    "grouping": group_column,
                    "group": group,
                    "outcome": outcome,
                    "n": len(values),
                    "mean": values.mean(),
                    "ci_95_low": low,
                    "ci_95_high": high,
                }
            )
    return pd.DataFrame(rows)


def kruskal_tests(
    df: pd.DataFrame,
    group_column: str,
    outcomes: list[str],
    analysis: str,
) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        groups = []
        labels = []
        for label, frame in df.groupby(group_column, observed=True):
            values = frame[outcome].dropna().to_numpy(dtype=float)
            if len(values):
                labels.append(str(label))
                groups.append(values)
        statistic, p_value = stats.kruskal(*groups)
        sample_size = sum(len(group) for group in groups)
        rows.append(
            {
                "analysis": analysis,
                "outcome": outcome,
                "groups": " | ".join(labels),
                "n": sample_size,
                "test": "Kruskal-Wallis",
                "statistic": statistic,
                "df": len(groups) - 1,
                "p_value": p_value,
                "effect_size": "epsilon_squared",
                "effect_value": epsilon_squared(statistic, len(groups), sample_size),
            }
        )
    return pd.DataFrame(rows)


def pairwise_mann_whitney(
    df: pd.DataFrame,
    group_column: str,
    outcomes: list[str],
    analysis: str,
) -> pd.DataFrame:
    rows = []
    labels = [str(value) for value in df[group_column].dropna().unique()]
    if group_column == "condition":
        labels = [label for label in CONDITIONS if label in labels]
    for outcome in outcomes:
        outcome_rows = []
        for first, second in combinations(labels, 2):
            first_values = df.loc[df[group_column] == first, outcome].dropna().to_numpy(dtype=float)
            second_values = df.loc[df[group_column] == second, outcome].dropna().to_numpy(dtype=float)
            statistic, p_value = stats.mannwhitneyu(first_values, second_values, alternative="two-sided")
            effect = 2 * statistic / (len(first_values) * len(second_values)) - 1
            outcome_rows.append(
                {
                    "analysis": analysis,
                    "outcome": outcome,
                    "group_1": first,
                    "group_2": second,
                    "n_1": len(first_values),
                    "n_2": len(second_values),
                    "median_1": np.median(first_values),
                    "median_2": np.median(second_values),
                    "test": "Mann-Whitney U",
                    "statistic": statistic,
                    "p_value": p_value,
                    "effect_size": "rank_biserial",
                    "effect_value": effect,
                }
            )
        adjusted = holm_adjust([row["p_value"] for row in outcome_rows])
        for row, p_adjusted in zip(outcome_rows, adjusted):
            row["p_holm"] = p_adjusted
            rows.append(row)
    return pd.DataFrame(rows)


def binary_omnibus(df: pd.DataFrame, group_column: str, outcomes: list[str], analysis: str) -> pd.DataFrame:
    rows = []
    for outcome_index, outcome in enumerate(outcomes):
        table = pd.crosstab(df[group_column], df[outcome]).reindex(columns=[0.0, 1.0], fill_value=0)
        statistic, chi_square_p, degrees, expected = stats.chi2_contingency(table)
        if (expected < 5).any():
            method = stats.MonteCarloMethod(
                n_resamples=1_000_000,
                rng=np.random.default_rng(20260811 + outcome_index),
            )
            p_value = stats.fisher_exact(table.to_numpy(), method=method).pvalue
            test = "Fisher exact"
        else:
            p_value = chi_square_p
            test = "Pearson chi-square"
        total = table.to_numpy().sum()
        effect = np.sqrt(statistic / (total * min(table.shape[0] - 1, table.shape[1] - 1)))
        rows.append(
            {
                "analysis": analysis,
                "outcome": outcome,
                "groups": " | ".join(map(str, table.index)),
                "n": total,
                "test": test,
                "statistic": statistic,
                "df": degrees,
                "p_value": p_value,
                "effect_size": "Cramers_V",
                "effect_value": effect,
            }
        )
    return pd.DataFrame(rows)


def binary_effect(first: pd.Series, second: pd.Series) -> dict[str, float]:
    first_success = int(first.sum())
    first_failure = len(first) - first_success
    second_success = int(second.sum())
    second_failure = len(second) - second_success
    difference = first_success / len(first) - second_success / len(second)
    low, high = confint_proportions_2indep(
        first_success,
        len(first),
        second_success,
        len(second),
        method="newcomb",
        compare="diff",
    )
    _, p_value = stats.fisher_exact([[first_success, first_failure], [second_success, second_failure]])
    result = {
        "risk_difference": difference,
        "ci_95_low": low,
        "ci_95_high": high,
        "p_value": p_value,
        "odds_ratio": float("nan"),
        "odds_ratio_ci_95_low": float("nan"),
        "odds_ratio_ci_95_high": float("nan"),
    }
    if all(value > 0 for value in [first_success, first_failure, second_success, second_failure]):
        ratio = first_success * second_failure / (first_failure * second_success)
        standard_error = np.sqrt(
            1 / first_success + 1 / first_failure + 1 / second_success + 1 / second_failure
        )
        result["odds_ratio"] = ratio
        result["odds_ratio_ci_95_low"], result["odds_ratio_ci_95_high"] = np.exp(
            np.log(ratio) + np.array([-1, 1]) * 1.96 * standard_error
        )
    return result


def binary_pairwise(df: pd.DataFrame, outcomes: list[str]) -> pd.DataFrame:
    comparisons = list(combinations(CONDITIONS, 2))
    rows = []
    for outcome in outcomes:
        outcome_rows = []
        for first, second in comparisons:
            first_values = df.loc[df["condition"] == first, outcome].dropna().astype(int)
            second_values = df.loc[df["condition"] == second, outcome].dropna().astype(int)
            effect = binary_effect(first_values, second_values)
            outcome_rows.append(
                {
                    "analysis": "intensity_binary_pairwise",
                    "outcome": outcome,
                    "group_1": first,
                    "group_2": second,
                    "n_1": len(first_values),
                    "n_2": len(second_values),
                    "rate_1": first_values.mean(),
                    "rate_2": second_values.mean(),
                    "test": "Fisher exact",
                    "p_value": effect["p_value"],
                    "effect_size": "risk_difference_group_1_minus_group_2",
                    "effect_value": effect["risk_difference"],
                    "ci_95_low": effect["ci_95_low"],
                    "ci_95_high": effect["ci_95_high"],
                    "odds_ratio": effect["odds_ratio"],
                    "odds_ratio_ci_95_low": effect["odds_ratio_ci_95_low"],
                    "odds_ratio_ci_95_high": effect["odds_ratio_ci_95_high"],
                }
            )
        adjusted = holm_adjust([row["p_value"] for row in outcome_rows])
        for row, p_adjusted in zip(outcome_rows, adjusted):
            row["p_holm"] = p_adjusted
            rows.append(row)
    return pd.DataFrame(rows)


def logistic_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset_name, subset in [("all_conditions", df)]:
        frame = subset.dropna(subset=["information_yield", "classification_accuracy"]).copy()
        frame["yield_z"] = (frame["information_yield"] - frame["information_yield"].mean()) / frame[
            "information_yield"
        ].std(ddof=0)
        for model_name, formula in [
            ("unadjusted", "classification_accuracy ~ yield_z"),
            (
                "adjusted_for_condition_and_profile",
                "classification_accuracy ~ yield_z + C(condition) + C(patient_profile)",
            ),
        ]:
            model = smf.glm(formula=formula, data=frame, family=Binomial()).fit()
            coefficient = model.params["yield_z"]
            low, high = model.conf_int().loc["yield_z"]
            rows.append(
                {
                    "analysis": "RQ3_logistic_regression",
                    "subset": subset_name,
                    "model": model_name,
                    "n": int(model.nobs),
                    "predictor": "information_yield_per_SD",
                    "coefficient": coefficient,
                    "standard_error": model.bse["yield_z"],
                    "wald_z": model.tvalues["yield_z"],
                    "p_value": model.pvalues["yield_z"],
                    "odds_ratio": np.exp(coefficient),
                    "ci_95_low": np.exp(low),
                    "ci_95_high": np.exp(high),
                }
            )
    return pd.DataFrame(rows)


def spearman_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("information_yield", "conversation_rubric_mean"),
        ("responsiveness", "conversation_rubric_mean"),
        ("information_yield", "diagnostic_certainty"),
        ("responsiveness", "diagnostic_certainty"),
    ]
    for subset_name, subset in [
        ("all_conditions", df),
        ("baseline_to_high", df[df["condition"] != "extreme"]),
    ]:
        for first, second in pairs:
            valid = subset[[first, second]].dropna()
            statistic, p_value = stats.spearmanr(valid[first], valid[second])
            rows.append(
                {
                    "analysis": "RQ3_spearman",
                    "subset": subset_name,
                    "metric_1": first,
                    "metric_2": second,
                    "n": len(valid),
                    "test": "Spearman correlation",
                    "statistic": statistic,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def rq4_reframing_turn_scope_test(df: pd.DataFrame) -> pd.DataFrame:
    frame = df[df["resistance_category"] == "reframing"].dropna(
        subset=["activated_information_yield", "eligible_nonactivated_information_yield"]
    )
    statistic, p_value = stats.wilcoxon(
        frame["activated_information_yield"],
        frame["eligible_nonactivated_information_yield"],
        alternative="two-sided",
    )
    differences = (
        frame["activated_information_yield"]
        - frame["eligible_nonactivated_information_yield"]
    )
    return pd.DataFrame(
        [
            {
                "analysis": "RQ4_reframing_activated_vs_nonactivated",
                "outcome": "information_yield",
                "n": len(frame),
                "test": "Wilcoxon signed-rank",
                "statistic": statistic,
                "p_value": p_value,
                "activated_mean": frame["activated_information_yield"].mean(),
                "eligible_nonactivated_mean": frame[
                    "eligible_nonactivated_information_yield"
                ].mean(),
                "mean_difference": differences.mean(),
                "median_difference": differences.median(),
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the statistical analyses reported in the thesis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("artifacts/thesis_results/conversation_level_metrics.csv"),
        help="Conversation-level CSV produced by build_thesis_results.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/thesis_statistics"),
        help="Directory for statistical result tables.",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["condition"] = pd.Categorical(df["condition"], CONDITIONS, ordered=True)
    resistant = df[df["condition"] != "baseline"].copy()
    non_reframing = resistant[resistant["resistance_category"] != "reframing"].copy()
    main_conditions = df[df["condition"] != "extreme"].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ci = pd.concat(
        [
            summarize_with_ci(df, "condition", CONTINUOUS_OUTCOMES + BINARY_OUTCOMES, args.bootstrap_draws, 20260811),
            summarize_with_ci(
                resistant,
                "resistance_category",
                CATEGORY_OUTCOMES + CATEGORY_DIAGNOSTIC_OUTCOMES + BINARY_OUTCOMES,
                args.bootstrap_draws,
                20260812,
            ),
        ],
        ignore_index=True,
    )
    omnibus = pd.concat(
        [
            kruskal_tests(
                resistant,
                "condition",
                ["activation_rate", "fidelity"],
                "manipulation_by_intensity",
            ),
            kruskal_tests(df, "condition", CONTINUOUS_OUTCOMES, "intensity_all_conditions"),
            kruskal_tests(main_conditions, "condition", CONTINUOUS_OUTCOMES, "intensity_baseline_to_high"),
            kruskal_tests(resistant, "resistance_category", CATEGORY_OUTCOMES, "category_all_resistant"),
            kruskal_tests(
                resistant,
                "resistance_category",
                CATEGORY_DIAGNOSTIC_OUTCOMES,
                "category_diagnostic_all_resistant",
            ),
            kruskal_tests(non_reframing, "resistance_category", CATEGORY_OUTCOMES, "category_without_reframing"),
            kruskal_tests(
                non_reframing,
                "resistance_category",
                RQ4_ACTIVATED_CATEGORY_OUTCOMES,
                "RQ4_activated_category_without_reframing",
            ),
            kruskal_tests(
                non_reframing,
                "resistance_category",
                CATEGORY_DIAGNOSTIC_OUTCOMES,
                "category_diagnostic_without_reframing",
            ),
            binary_omnibus(df, "condition", BINARY_OUTCOMES, "intensity_binary_all_conditions"),
            binary_omnibus(main_conditions, "condition", BINARY_OUTCOMES, "intensity_binary_baseline_to_high"),
            binary_omnibus(resistant, "resistance_category", BINARY_OUTCOMES, "category_binary_all_resistant"),
            binary_omnibus(
                non_reframing,
                "resistance_category",
                BINARY_OUTCOMES,
                "category_binary_without_reframing",
            ),
            binary_omnibus(
                resistant[resistant["condition"] == "extreme"],
                "resistance_category",
                BINARY_OUTCOMES,
                "category_binary_extreme",
            ),
        ],
        ignore_index=True,
    )
    pairwise = pd.concat(
        [
            pairwise_mann_whitney(df, "condition", CONTINUOUS_OUTCOMES, "intensity_pairwise"),
            pairwise_mann_whitney(
                non_reframing,
                "resistance_category",
                CATEGORY_OUTCOMES + CATEGORY_DIAGNOSTIC_OUTCOMES,
                "category_pairwise_without_reframing",
            ),
            pairwise_mann_whitney(
                non_reframing,
                "resistance_category",
                RQ4_ACTIVATED_CATEGORY_OUTCOMES,
                "RQ4_activated_category_pairwise_without_reframing",
            ),
        ],
        ignore_index=True,
    )
    binary_pairs = binary_pairwise(df, BINARY_OUTCOMES)
    logistic = logistic_models(df)
    spearman = spearman_tests(df)
    rq4_reframing = rq4_reframing_turn_scope_test(df)

    ci.to_csv(args.output_dir / "summary_with_ci.csv", index=False)
    omnibus.to_csv(args.output_dir / "omnibus_tests.csv", index=False)
    pairwise.to_csv(args.output_dir / "pairwise_tests.csv", index=False)
    binary_pairs.to_csv(args.output_dir / "binary_pairwise_tests.csv", index=False)
    logistic.to_csv(args.output_dir / "rq3_logistic_models.csv", index=False)
    spearman.to_csv(args.output_dir / "rq3_spearman_tests.csv", index=False)
    rq4_reframing.to_csv(args.output_dir / "rq4_reframing_turn_scope_test.csv", index=False)

    print("\nOmnibus tests\n", omnibus.to_string(index=False))
    print("\nBinary pairwise tests\n", binary_pairs.to_string(index=False))
    print("\nRQ3 logistic models\n", logistic.to_string(index=False))
    print("\nRQ3 Spearman tests\n", spearman.to_string(index=False))
    print("\nRQ4 reframing turn-scope test\n", rq4_reframing.to_string(index=False))


if __name__ == "__main__":
    main()
