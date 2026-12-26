"""Part C statistical evidence for the synthetic care and retention capstone.

Run from the repository root:
    python part_c_stats.py

All inferential statistics use closed tickets (non-null resolution_hours),
except the paired agent playbook comparison, which uses all 30 agents.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
OUTPUTS = ROOT / "outputs"
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tickets = pd.read_csv(CLEAN / "tickets.csv")
    agents = pd.read_csv(DATA / "agents.csv")
    features = pd.read_csv(OUTPUTS / "subscriber_features.csv")
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"], errors="raise")
    closed["created_at"] = pd.to_datetime(closed["created_at"], errors="raise")
    return closed, agents, features


def write_descriptives_and_outliers(closed: pd.DataFrame) -> None:
    values = closed["resolution_hours"].to_numpy(dtype=float)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    population_sd = float(np.std(values, ddof=0))
    descriptions = [
        ("n", int(values.size)),
        ("mean", float(np.mean(values))),
        ("median", float(np.median(values))),
        ("std_sample", float(np.std(values, ddof=1))),
        ("std_population", population_sd),
        ("skew", float(stats.skew(values, bias=False))),
        ("q1", float(q1)),
        ("q3", float(q3)),
    ]
    pd.DataFrame(descriptions, columns=["metric", "value"], dtype=object).to_csv(
        OUTPUTS / "descriptives.csv", index=False
    )

    iqr = float(q3 - q1)
    outlier_rows: list[dict[str, object]] = []
    for multiplier in (1.0, 1.5, 3.0):
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        count = int(((values < lower) | (values > upper)).sum())
        outlier_rows.append(
            {"method": "IQR", "parameter": multiplier, "count": count}
        )
    z_scores = (values - float(np.mean(values))) / population_sd
    outlier_rows.append(
        {"method": "z_score", "parameter": 3, "count": int((np.abs(z_scores) > 3).sum())}
    )
    pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"], dtype=object).to_csv(
        OUTPUTS / "outliers.csv", index=False
    )


def write_sampling_and_clt(closed: pd.DataFrame) -> None:
    population = closed.copy()
    population_city_shares = population["city"].value_counts(normalize=True)

    srs = population.sample(n=400, random_state=7)
    stratified = population.groupby("city", group_keys=False).sample(
        frac=400 / len(population), random_state=7
    )
    convenience = population.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for method, sample in (
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ):
        sample_city_shares = sample["city"].value_counts(normalize=True).reindex(
            population_city_shares.index, fill_value=0.0
        )
        city_tvd = 0.5 * float(
            np.abs(sample_city_shares - population_city_shares).sum()
        )
        sampling_rows.append(
            {
                "method": method,
                "n": int(len(sample)),
                "mean_error": abs(
                    float(sample["resolution_hours"].mean())
                    - float(population["resolution_hours"].mean())
                ),
                "city_tvd": city_tvd,
            }
        )
    pd.DataFrame(
        sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]
    ).to_csv(OUTPUTS / "sampling.csv", index=False)

    values = population["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    means = np.array(
        [rng.choice(values, size=50, replace=True).mean() for _ in range(500)],
        dtype=float,
    )
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(50))
    empirical_sd = float(np.std(means, ddof=1))
    clt_result = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": float(stats.skew(means, bias=True)),
        "skew_of_population": float(stats.skew(values, bias=True)),
    }
    (OUTPUTS / "clt.json").write_text(
        json.dumps(clt_result, indent=2) + "\n", encoding="utf-8"
    )


def write_hypothesis_tests(
    closed: pd.DataFrame, agents: pd.DataFrame
) -> None:
    values = closed["resolution_hours"].to_numpy(dtype=float)
    n = values.size
    mean = float(np.mean(values))
    sample_sd = float(np.std(values, ddof=1))

    # T1: one-sample t statistic against the 24-hour service benchmark.
    t1_stat = (mean - 24.0) / (sample_sd / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))

    # T2: independent weekday/weekend comparison, with the specified
    # equal-variance degrees-of-freedom simplification (n1 + n2 - 2).
    is_weekday = closed["created_at"].dt.dayofweek < 5
    weekday = closed.loc[is_weekday, "resolution_hours"].to_numpy(dtype=float)
    weekend = closed.loc[~is_weekday, "resolution_hours"].to_numpy(dtype=float)
    t2_stat = (weekday.mean() - weekend.mean()) / np.sqrt(
        np.var(weekday, ddof=1) / len(weekday)
        + np.var(weekend, ddof=1) / len(weekend)
    )
    t2_df = len(weekday) + len(weekend) - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))

    # T3: paired before/after values belong to the same 30 agents.
    differences = (
        pd.to_numeric(agents["hours_before"], errors="raise").to_numpy(dtype=float)
        - pd.to_numeric(agents["hours_after"], errors="raise").to_numpy(dtype=float)
    )
    t3_stat = float(np.mean(differences) / (np.std(differences, ddof=1) / np.sqrt(len(differences))))
    t3_df = len(differences) - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))

    # T4: NumPy one-way ANOVA sums of squares; SciPy F survival probability.
    metro_groups = [
        closed.loc[closed["city"].eq(city), "resolution_hours"].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]
    grand_mean = float(np.concatenate(metro_groups).mean())
    ss_between = sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in metro_groups)
    ss_within = sum(float(np.square(group - group.mean()).sum()) for group in metro_groups)
    t4_df_between = len(metro_groups) - 1
    t4_df_within = sum(len(group) for group in metro_groups) - len(metro_groups)
    t4_stat = (ss_between / t4_df_between) / (ss_within / t4_df_within)
    t4_p = float(stats.f.sf(t4_stat, t4_df_between, t4_df_within))

    # T5: Pearson chi-square test of city by support channel for the same metros.
    metro = closed.loc[closed["city"].isin(METRO_CITIES)]
    observed = pd.crosstab(metro["city"], metro["channel"]).to_numpy(dtype=float)
    row_totals = observed.sum(axis=1, keepdims=True)
    col_totals = observed.sum(axis=0, keepdims=True)
    expected = row_totals @ col_totals / observed.sum()
    t5_stat = float(np.sum(np.square(observed - expected) / expected))
    t5_df = int((observed.shape[0] - 1) * (observed.shape[1] - 1))
    t5_p = float(stats.chi2.sf(t5_stat, df=t5_df))

    tests = [
        ("T1", "One-sample mean resolution time equals 24 hours", t1_stat, t1_df, t1_p),
        ("T2", "Weekday and weekend mean resolution times are equal", t2_stat, t2_df, t2_p),
        ("T3", "Mean agent hours_before minus hours_after equals zero", t3_stat, t3_df, t3_p),
        ("T4", "Metro-city mean resolution times are equal (one-way ANOVA)", t4_stat, t4_df_between, t4_p),
        ("T5", "Metro city and ticket channel are independent (chi-square)", t5_stat, t5_df, t5_p),
    ]
    rows = [
        {
            "test_id": test_id,
            "description": description,
            "statistic": float(statistic),
            "df": int(degrees),
            "p_value": float(p_value),
            "decision": "reject_H0" if p_value < ALPHA else "fail_to_reject_H0",
        }
        for test_id, description, statistic, degrees, p_value in tests
    ]
    pd.DataFrame(
        rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]
    ).to_csv(OUTPUTS / "hypothesis_tests.csv", index=False)


def write_intervals_and_error_rates(closed: pd.DataFrame) -> None:
    intervals = []
    for city in METRO_CITIES:
        values = closed.loc[closed["city"].eq(city), "resolution_hours"].to_numpy(dtype=float)
        n = len(values)
        mean = float(values.mean())
        margin = float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))
        intervals.append(
            {"city": city, "n": n, "mean": mean, "ci_low": mean - margin, "ci_high": mean + margin}
        )
    pd.DataFrame(
        intervals, columns=["city", "n", "mean", "ci_low", "ci_high"]
    ).to_csv(OUTPUTS / "confidence_intervals.csv", index=False)

    values = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(values.mean())
    scenarios = [(24.0, 40), (28.0, 40), (24.0, 160), (28.0, 160)]
    error_rows = []
    for true_mean, sample_size in scenarios:
        shifted_population = values + (true_mean - base_mean)
        # A fresh generator with this seed is required independently for each scenario.
        rng = np.random.default_rng(11)
        studies = rng.choice(
            shifted_population, size=(2000, sample_size), replace=True
        )
        sample_means = studies.mean(axis=1)
        sample_sds = studies.std(axis=1, ddof=1)
        statistics = (sample_means - 24.0) / (sample_sds / np.sqrt(sample_size))
        critical = stats.t.ppf(0.975, sample_size - 1)
        rejection_rate = float(np.mean(np.abs(statistics) > critical))
        error_rows.append(
            {
                "true_mean": int(true_mean),
                "sample_size": sample_size,
                "rejection_rate": rejection_rate,
            }
        )
    pd.DataFrame(
        error_rows, columns=["true_mean", "sample_size", "rejection_rate"]
    ).to_csv(OUTPUTS / "error_rates.csv", index=False)


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    closed, agents, _features = load_inputs()
    if len(closed) != 3492:
        raise ValueError(f"Expected 3,492 closed tickets, found {len(closed)}")
    write_descriptives_and_outliers(closed)
    write_sampling_and_clt(closed)
    write_hypothesis_tests(closed, agents)
    write_intervals_and_error_rates(closed)
    print(f"closed_tickets={len(closed)}")
    for filename in (
        "descriptives.csv",
        "outliers.csv",
        "sampling.csv",
        "clt.json",
        "hypothesis_tests.csv",
        "confidence_intervals.csv",
        "error_rates.csv",
    ):
        print(filename)


if __name__ == "__main__":
    main()
