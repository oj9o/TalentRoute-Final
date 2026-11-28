"""Charts of the results (validation, and the held-out test run).

COLOUR RULE (fixed for every chart in the project, so a colour never means
two different things):
  Policies  : classifier = blue, rule baseline = orange, oracle = dark grey dashed,
              everything else = light grey.
  Outcomes  : Success = green, Fail = violet, Withdrawn = red.
  Neutral   : greys for counts, splits and population shares.
Both colour sets were checked for colour-blind separation; because some are
light on white, charts carry direct value labels.
"""

import matplotlib

matplotlib.use("Agg")                 # no screen needed (Linux container / CI)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICY_COLOURS = {"classifier": "#257de0", "rule_baseline": "#f47230", "oracle": "#444444"}
OTHER_POLICY = "#b9b9b9"
OUTCOME_COLOURS = {"Success": "#008a17", "Fail": "#6a4ce2", "Withdrawn": "#ec4647"}
NEUTRAL_DARK, NEUTRAL_LIGHT = "#555555", "#c8c8c8"

POLICY_LABELS = {
    "rule_baseline": "Rule baseline (no model)",
    "classifier": "Classifier (TalentRoute)",
    "classifier_reconciled": "Classifier + detector seats",
    "classifier_course_share": "Classifier, seats shared by course need",
    "detector_only": "Engagement detector only",
    "change_only": "Change detector only",
    "oracle": "Oracle (knows outcomes)",
}


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Recessive grid and spines, left-aligned title."""
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def save(fig, path) -> None:
    """Lay out, save as PNG (140 dpi) and close a figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# =============================================================================
# Result charts
# =============================================================================
def budget_frontier(sensitivity: pd.DataFrame, path, cohort_label: str) -> None:
    """Decision frontier: learners helped as staff capacity changes."""
    frame = sensitivity.loc[sensitivity["assumption"] == "budget_minutes_per_100"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for policy in ["oracle", "classifier", "rule_baseline"]:
        part = frame.loc[frame["policy"] == policy]
        ax.plot(part["value"], part["helped_per_1000"], marker="o", linewidth=2,
                color=POLICY_COLOURS[policy], linestyle="--" if policy == "oracle" else "-",
                label=POLICY_LABELS[policy])
        last = part.iloc[-1]
        ax.annotate(f"{last['helped_per_1000']:.1f}", (last["value"], last["helped_per_1000"]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(300, color=NEUTRAL_LIGHT, linewidth=1)
    ax.text(305, ax.get_ylim()[0], " reference budget", fontsize=8, color=NEUTRAL_DARK, va="bottom")
    style_axes(ax, f"Decision frontier - learners helped vs staff capacity ({cohort_label})",
               "Staff minutes per 100 eligible learners", "Learners helped per 1,000 (assumed effects)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, path)


def policy_bars(policies: pd.DataFrame, path, cohort_label: str) -> None:
    """Same plan, different chooser: coverage of real Fail/Withdraw learners."""
    frame = policies.sort_values("adverse_coverage")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colours = [POLICY_COLOURS.get(p, OTHER_POLICY) for p in frame["policy"]]
    bars = ax.barh([POLICY_LABELS[p] for p in frame["policy"]], frame["adverse_coverage"] * 100, color=colours, height=0.6)
    for bar, cov, helped in zip(bars, frame["adverse_coverage"], frame["helped_per_1000"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{cov:.1%}  ({helped:.1f} helped/1k)", va="center", fontsize=8)
    ax.set_xlim(0, frame["adverse_coverage"].max() * 100 * 1.6)   # room for the value labels
    style_axes(ax, f"Same staff plan, different chooser\n({cohort_label})",
               "% of learners who later Fail/Withdraw that receive a call or alert", "")
    ax.grid(axis="y", visible=False)
    save(fig, path)


def layer_escape_bars(escape: pd.DataFrame, path, cohort_label: str) -> None:
    """Swiss-cheese view: share of adverse learners each layer catches."""
    frame = escape.loc[~escape["layer"].str.startswith("escaped")]
    labels = {
        "A_classifier_plan": "A  Classifier (in support plan)",
        "B_engagement_detector": "B  Engagement detector (top 10%)",
        "C_change_detector": "C  Activity-drop detector (top 10%)",
        "D_assessment_rule": "D  Assessment rule",
        "union_A_to_D (needs extra capacity)": "Any layer (needs extra capacity)",
    }
    escaped = escape.loc[escape["layer"] == "escaped_every_layer", "flagged_share"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colours = [POLICY_COLOURS["classifier"] if layer.startswith("A_") else NEUTRAL_DARK for layer in frame["layer"]]
    bars = ax.barh([labels[layer] for layer in frame["layer"]][::-1], (frame["adverse_caught_share"] * 100)[::-1],
                   color=colours[::-1], height=0.6)
    for bar, (_, row) in zip(bars, frame.iloc[::-1].iterrows()):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{row['adverse_caught_share']:.1%} caught, flags {int(row['flagged_n'])}", va="center", fontsize=8)
    ax.set_xlim(0, 100)
    style_axes(ax, f"Swiss cheese: {escaped:.0%} of adverse learners escape all layers\n({cohort_label})",
               "% of learners who later Fail/Withdraw that the layer warns about", "")
    ax.grid(axis="y", visible=False)
    save(fig, path)


def queue_composition(segments: pd.DataFrame, path, cohort_label: str) -> None:
    """Who gets the seats, by module: population share vs adverse share vs seat share."""
    frame = segments.loc[segments["segment"] == "code_module"].sort_values("group")
    x = np.arange(len(frame))
    width = 0.27
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    series = [
        ("share_of_cohort", "Share of eligible learners", NEUTRAL_LIGHT),
        ("share_of_adverse", "Share of learners who later Fail/Withdraw", NEUTRAL_DARK),
        ("share_of_classifier_seats", "Share of classifier support seats", POLICY_COLOURS["classifier"]),
    ]
    for offset, (column, label, colour) in zip([-width, 0, width], series):
        ax.bar(x + offset, frame[column] * 100, width=width - 0.02, color=colour, label=label)
    for xi, value in zip(x, frame["share_of_classifier_seats"]):
        ax.text(xi + width, value * 100 + 0.5, f"{value:.0%}", ha="center", fontsize=7)
    ax.set_xticks(x, frame["group"])
    style_axes(ax, f"Support queue composition by course ({cohort_label})", "Course module", "% of total")
    ax.legend(frameon=False, fontsize=8)
    save(fig, path)


def calibration_plot(calibration: pd.DataFrame, path, cohort_label: str) -> None:
    """Predicted risk vs observed Fail/Withdraw rate, by risk band."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=NEUTRAL_LIGHT, linestyle="--", label="Perfect calibration")
    ax.plot(calibration["mean_predicted"], calibration["observed"], marker="o", color=POLICY_COLOURS["classifier"],
            linewidth=2, label="Classifier")
    style_axes(ax, f"Calibration ({cohort_label})", "Predicted risk of Fail/Withdraw", "Observed Fail/Withdraw rate")
    ax.legend(frameon=False, fontsize=8)
    save(fig, path)


def effect_ratio_plot(sensitivity: pd.DataFrame, path, cohort_label: str) -> None:
    """Which action is worth its cost? Plan mix as the assumed call/alert effect ratio changes."""
    frame = sensitivity.loc[(sensitivity["assumption"] == "call_to_alert_effect_ratio") & (sensitivity["policy"] == "classifier")]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(frame["value"], frame["calls"], marker="o", color=POLICY_COLOURS["classifier"], linewidth=2, label="Calls in plan")
    ax.plot(frame["value"], frame["alerts"], marker="s", color=NEUTRAL_DARK, linewidth=2, label="Alerts in plan")
    ax.axvline(15, color=NEUTRAL_LIGHT, linewidth=1)
    ax.text(15.8, ax.get_ylim()[1] * 0.80, "a call costs\n15 alerts", fontsize=8, color=NEUTRAL_DARK, va="top")
    style_axes(ax, f"Staffing plan vs assumed call/alert effect ratio ({cohort_label})",
               "Assumed effect of a call / effect of an alert", "Learners")
    shown = [v for v in frame["value"] if v not in (12, 13, 14)]   # avoid crowded labels
    ax.set_xticks(shown, [f"{v:g}" for v in shown])
    ax.legend(frameon=False, fontsize=8, loc="center right")
    save(fig, path)


def challenge_plot(challenge: pd.DataFrame, path, cohort_label: str) -> None:
    """Rule vs classifier: adverse learners reached in each challenge set."""
    frame = challenge.loc[challenge["interpretable"]].iloc[::-1]
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for column, policy, marker in [("rule_baseline_coverage", "rule_baseline", "s"), ("classifier_coverage", "classifier", "o")]:
        ax.scatter(frame[column] * 100, y, color=POLICY_COLOURS[policy], marker=marker, s=60, label=POLICY_LABELS[policy], zorder=3)
    for yi, (_, row) in zip(y, frame.iterrows()):
        ax.plot([row["rule_baseline_coverage"] * 100, row["classifier_coverage"] * 100], [yi, yi], color=NEUTRAL_LIGHT, zorder=2)
        ax.text(101, yi, f"n={int(row['n'])}", va="center", fontsize=7, color=NEUTRAL_DARK)
    ax.set_yticks(y, frame["group"])
    ax.set_xlim(0, 110)
    style_axes(ax, f"Challenge sets: adverse learners reached\n({cohort_label})",
               "% of the group's Fail/Withdraw learners who get a call or alert", "")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
    save(fig, path)


def pr_roc_curves(scored: pd.DataFrame, path, cohort_label: str) -> None:
    """Precision-recall and ROC curves for the classifier, the rule and the engagement detector.

    Drawn from the saved per-learner scores; nothing is refitted. The dashed
    horizontal line in the PR panel is the adverse rate (a random ranking).
    """
    from sklearn.metrics import precision_recall_curve, roc_curve
    adverse = scored["adverse"].to_numpy()
    layers = [("classifier", "risk", POLICY_COLOURS["classifier"]),
              ("rule_baseline", "rule_priority", POLICY_COLOURS["rule_baseline"]),
              ("detector_only", "detector_pct", NEUTRAL_DARK)]
    labels = {"classifier": "Classifier", "rule_baseline": "Rule baseline", "detector_only": "Engagement detector"}
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, column, colour in layers:
        precision, recall, _ = precision_recall_curve(adverse, scored[column])
        ax_pr.plot(recall, precision, color=colour, linewidth=2, label=labels[name])
        fpr, tpr, _ = roc_curve(adverse, scored[column])
        ax_roc.plot(fpr, tpr, color=colour, linewidth=2, label=labels[name])
    ax_pr.axhline(adverse.mean(), color=NEUTRAL_LIGHT, linestyle="--", label="Random (adverse rate)")
    ax_roc.plot([0, 1], [0, 1], color=NEUTRAL_LIGHT, linestyle="--", label="Random")
    style_axes(ax_pr, f"Precision-recall ({cohort_label})", "Recall (share of adverse learners found)", "Precision")
    style_axes(ax_roc, f"ROC ({cohort_label})", "False-positive rate", "True-positive rate")
    ax_pr.legend(frameon=False, fontsize=8)
    ax_roc.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, path)


def all_result_figures(folder, figure_folder, cohort_label: str, prefix: str) -> None:
    """Draw every result chart from the CSVs in `folder`."""
    figure_folder.mkdir(parents=True, exist_ok=True)
    budget_frontier(pd.read_csv(folder / "sensitivity.csv"), figure_folder / f"{prefix}_frontier.png", cohort_label)
    policy_bars(pd.read_csv(folder / "policies.csv"), figure_folder / f"{prefix}_policies.png", cohort_label)
    layer_escape_bars(pd.read_csv(folder / "layer_escape.csv"), figure_folder / f"{prefix}_swiss_cheese.png", cohort_label)
    queue_composition(pd.read_csv(folder / "segments.csv"), figure_folder / f"{prefix}_queue_by_module.png", cohort_label)
    calibration_plot(pd.read_csv(folder / "calibration.csv"), figure_folder / f"{prefix}_calibration.png", cohort_label)
    effect_ratio_plot(pd.read_csv(folder / "sensitivity.csv"), figure_folder / f"{prefix}_effect_ratio.png", cohort_label)
    challenge_plot(pd.read_csv(folder / "challenge_sets.csv"), figure_folder / f"{prefix}_challenge_sets.png", cohort_label)
    pr_roc_curves(pd.read_csv(folder / "scored_cohort.csv"), figure_folder / f"{prefix}_pr_roc.png", cohort_label)
