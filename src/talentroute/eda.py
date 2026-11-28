"""Exploratory data analysis on DEVELOPMENT data only (train + validation).

The held-out test file is never opened here. Outputs:
  outputs/eda_overview.csv, eda_missing.csv, eda_sample_records.csv
  outputs/figures/eda_01 ... eda_08 (PNG)
Each chart answers one question that matters for the model or the decision;
the question is the chart title.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_prepare import NUMERIC_FEATURES
from .figures import NEUTRAL_DARK, NEUTRAL_LIGHT, OUTCOME_COLOURS, save, style_axes
from .paths import DEVELOPMENT_FILE, FIGURES_DIR, OUTPUTS_DIR, ensure_output_folders
from .settings import load_settings

OUTCOMES = ["Success", "Fail", "Withdrawn"]


def tables(development: pd.DataFrame) -> None:
    """Shape, types, summary statistics, missing values and a few sample rows."""
    overview = development.describe(include="all").T
    overview.insert(0, "dtype", development.dtypes.astype(str))
    overview.to_csv(OUTPUTS_DIR / "eda_overview.csv")
    missing = development.isna().sum().rename("missing_n").to_frame()
    missing["missing_share"] = missing["missing_n"] / len(development)
    missing.loc[missing["missing_n"] > 0].to_csv(OUTPUTS_DIR / "eda_missing.csv")
    development.drop(columns=["id_student"]).sample(8, random_state=7101).to_csv(OUTPUTS_DIR / "eda_sample_records.csv", index=False)
    facts = {
        "rows": int(len(development)),
        "columns": int(development.shape[1]),
        "outcome_counts_by_split": development.groupby(["split", "outcome"]).size().unstack().to_dict(orient="index"),
        "decision_facts": decision_facts(development),
    }
    (OUTPUTS_DIR / "eda_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


def decision_facts(development: pd.DataFrame) -> dict:
    """The few numbers the report quotes as EDA insights (rounded to 3 decimals).

    Each compares the Fail/Withdraw ("adverse") rate of a group a support team can
    see on day 28 with everyone else, so the insight is traceable to this file.
    """
    def rate(mask: pd.Series) -> float:
        """Adverse rate of the rows in `mask`."""
        return round(float(development.loc[mask, "adverse"].mean()), 3)

    def share(mask: pd.Series) -> float:
        """Share of all rows that are in `mask`."""
        return round(float(mask.mean()), 3)

    low_activity = development["active_days"] <= 3
    no_score = development["score_mean"].isna()
    missed = development["assessments_missed"] > 0
    return {
        "adverse_rate_by_split": development.groupby("split")["adverse"].mean().round(3).to_dict(),
        "adverse_rate_by_module": development.groupby("code_module")["adverse"].mean().round(3).to_dict(),
        "low_activity_share": share(low_activity), "low_activity_adverse": rate(low_activity),
        "other_activity_adverse": rate(~low_activity),
        "no_score_share": share(no_score), "no_score_adverse": rate(no_score), "with_score_adverse": rate(~no_score),
        "missed_assessment_share": share(missed), "missed_assessment_adverse": rate(missed),
        "ggg_no_score_share": share(no_score[development["code_module"] == "GGG"]),
    }


def outcome_mix(development: pd.DataFrame) -> None:
    """EDA 1: outcome mix per split (class balance for the classifier)."""
    shares = pd.crosstab(development["split"], development["outcome"], normalize="index")[OUTCOMES].loc[["train", "validation"]]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    left = np.zeros(len(shares))
    for outcome in OUTCOMES:
        ax.barh(shares.index, shares[outcome] * 100, left=left, color=OUTCOME_COLOURS[outcome], label=outcome, edgecolor="white", linewidth=2)
        for i, value in enumerate(shares[outcome]):
            ax.text(left[i] + value * 50, i, f"{value:.0%}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += shares[outcome].to_numpy() * 100
    style_axes(ax, "How many learners Fail or Withdraw? (class balance by split)", "% of eligible enrolments", "")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    save(fig, FIGURES_DIR / "eda_01_outcome_mix.png")


def adverse_by_module(development: pd.DataFrame) -> None:
    """EDA 2: Fail/Withdraw rate by course (why course is a model input)."""
    table = development.groupby(["code_module", "split"])["adverse"].agg(["mean", "size"]).reset_index()
    modules = sorted(development["code_module"].unique())
    x = np.arange(len(modules))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for offset, split, colour in [(-0.2, "train", NEUTRAL_DARK), (0.2, "validation", NEUTRAL_LIGHT)]:
        part = table.loc[table["split"] == split].set_index("code_module").reindex(modules)
        ax.bar(x + offset, part["mean"] * 100, width=0.38, color=colour, label=split)
        for xi, (rate, n) in enumerate(zip(part["mean"], part["size"])):
            if not np.isnan(rate):
                ax.text(xi + offset, rate * 100 + 1, f"n={int(n)}", ha="center", fontsize=6.5, rotation=90)
            else:
                ax.text(xi + offset, 2, "absent", ha="center", fontsize=7, rotation=90, color=NEUTRAL_DARK)
    ax.set_xticks(x, modules)
    ax.set_ylim(0, 100)
    style_axes(ax, "Does risk differ by course? (CCC never appears in training)", "Course module", "% who Fail/Withdraw")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIGURES_DIR / "eda_02_adverse_by_module.png")


def engagement_by_outcome(development: pd.DataFrame) -> None:
    """EDA 3: active days by outcome (the engagement detector's signal)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.arange(0, 31, 1)
    for outcome in OUTCOMES:
        values = development.loc[development["outcome"] == outcome, "active_days"]
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, color=OUTCOME_COLOURS[outcome], label=f"{outcome} (n={len(values)})")
    style_axes(ax, "Are learners who later fail less active by day 28?", "Active days in VLE, days 0-28", "Share of learners")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIGURES_DIR / "eda_03_active_days.png")


def scores_by_outcome(development: pd.DataFrame) -> None:
    """EDA 4: early scores by outcome, including learners with no score yet."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for outcome in OUTCOMES:
        part = development.loc[development["outcome"] == outcome]
        scores = part["score_mean"].dropna()
        no_score = part["score_mean"].isna().mean()
        ax.hist(scores, bins=np.arange(0, 105, 5), density=True, histtype="step", linewidth=2,
                color=OUTCOME_COLOURS[outcome], label=f"{outcome}: {no_score:.0%} have no score yet")
    style_axes(ax, "Early assessment scores - and who has none by day 21", "Mean early score (0-100)", "Share of scored learners")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, FIGURES_DIR / "eda_04_scores.png")


def inactivity_curve(development: pd.DataFrame) -> None:
    """EDA 5: Fail/Withdraw rate by days since the last activity."""
    table = development.groupby("days_since_active")["adverse"].agg(["mean", "size"])
    table = table.loc[table["size"] >= 30]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(table.index, table["mean"] * 100, marker="o", color=NEUTRAL_DARK, linewidth=2)
    style_axes(ax, "Risk rises with days since last activity (groups with n>=30)", "Days since last VLE activity on day 28", "% who Fail/Withdraw")
    save(fig, FIGURES_DIR / "eda_05_inactivity.png")


def activity_drop(development: pd.DataFrame) -> None:
    """EDA 6: activity drop (days 0-14 vs 15-28) by outcome (the change detector's signal)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    data = [development.loc[development["outcome"] == outcome, "activity_drop"] for outcome in OUTCOMES]
    parts = ax.boxplot(data, tick_labels=OUTCOMES, patch_artist=True, showfliers=False, widths=0.5,
                       medianprops={"color": "black", "linewidth": 2})
    for patch, outcome in zip(parts["boxes"], OUTCOMES):
        patch.set_facecolor(OUTCOME_COLOURS[outcome])
        patch.set_alpha(0.6)
    style_axes(ax, "Behaviour change: does a drop from weeks 1-2 to 3-4 signal risk?", "Final outcome", "log early clicks - log recent clicks")
    save(fig, FIGURES_DIR / "eda_06_activity_drop.png")


def correlation_heatmap(development: pd.DataFrame) -> None:
    """EDA 7: correlations between the numeric model features."""
    train = development.loc[development["split"] == "train", NUMERIC_FEATURES + ["adverse"]]
    corr = train.corr()
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Pearson correlation")
    ax.set_title("Which day-28 features move together? (training rows)", loc="left", fontsize=11, fontweight="bold")
    save(fig, FIGURES_DIR / "eda_07_correlations.png")


def budget_curve(development: pd.DataFrame) -> None:
    """Decision relevance: if the team could reach the k% most inactive learners,
    what share of future Fail/Withdraw learners would that be? Shows why capacity matters.

    Scope: the x-axis is the share of learners CONTACTED, and the vertical line marks
    how many can be contacted at the reference budget with the reference call/alert mix.
    It does not trade calls against alerts or staff minutes; that trade-off is shown
    by the results frontier (figures/*_frontier.png, report section 4.3)."""
    validation = development.loc[development["split"] == "validation"]
    order = validation.sort_values(["days_since_active", "active_days"], ascending=[False, True])
    reached = order["adverse"].cumsum() / order["adverse"].sum()
    share = np.arange(1, len(order) + 1) / len(order)
    ceiling = np.minimum(1, share * len(order) / order["adverse"].sum())
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(share * 100, ceiling * 100, color=NEUTRAL_LIGHT, linestyle="--", linewidth=2, label="Perfect ranking (ceiling)")
    ax.plot(share * 100, reached.to_numpy() * 100, color=NEUTRAL_DARK, linewidth=2, label="Ranking by inactivity only")
    ax.plot(share * 100, share * 100, color=NEUTRAL_LIGHT, linewidth=1, label="Random")
    # Share contactable at the reference budget when alerts are at their cap and
    # the remaining minutes buy calls (the shape the decision layer chooses).
    budget = load_settings()["budget"]
    minutes_per_learner = budget["staff_minutes_per_100_learners"] / 100
    alert_share = budget["max_alert_share"]
    call_share = (minutes_per_learner - alert_share * budget["alert_minutes"]) / budget["call_minutes"]
    contact_pct = 100 * (alert_share + call_share)
    ax.axvline(contact_pct, color=NEUTRAL_LIGHT, linewidth=1)
    ax.text(contact_pct + 0.8, 5, f"about {contact_pct:.0f}% of learners can be\ncontacted at the reference budget", fontsize=8, color=NEUTRAL_DARK)
    style_axes(ax, "Budget curve (validation): future Fail/Withdraw reached vs contacted",
               "% of learners contacted", "% of future Fail/Withdraw reached")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, FIGURES_DIR / "eda_08_budget_curve.png")


def run_eda() -> str:
    """Run every EDA table and chart; return where they were written."""
    ensure_output_folders()
    development = pd.read_csv(DEVELOPMENT_FILE)
    tables(development)
    outcome_mix(development)
    adverse_by_module(development)
    engagement_by_outcome(development)
    scores_by_outcome(development)
    inactivity_curve(development)
    activity_drop(development)
    correlation_heatmap(development)
    budget_curve(development)
    return f"EDA written to {OUTPUTS_DIR} and {FIGURES_DIR}"
