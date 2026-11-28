"""LAYER 3 - The independent warning layers (the "Swiss cheese" model).

Each layer looks at a learner from a different angle on day 28. A learner who
will later Fail or Withdraw "escapes" a layer when that layer does not warn.

  Layer A  Outcome classifier (Classification family)
           Predicts P(Success), P(Fail), P(Withdrawn); risk = 1 - P(Success).
           Fail and Withdrawn are kept as separate classes, so the model is not
           forced to treat them as one mechanism (instructor's concern).
  Layer B  Engagement outlier detector (Outlier-detection family)
           Learns what normal day-28 engagement looks like in TRAINING data and
           scores how unusual each learner is. Two candidates:
             - Isolation Forest (no labels needed)
             - one-sided z-score rule (unusually LOW engagement only)
  Layer C  Behaviour-change detector (Outlier-detection family)
           Flags an unusually sharp drop from days 0-14 to days 15-28,
           compared with the training distribution of drops.
  Layer D  Assessment warning rule (simple, transparent)
           Missed a due assessment, or the mean early score is below 40.

Everything that "learns" (imputer, scaler, forest, z-score means, flag
thresholds) is fitted on TRAINING rows only and then applied unchanged.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_prepare import CATEGORICAL_FEATURES, ENGAGEMENT_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES

OUTCOME_CLASSES = ["Success", "Fail", "Withdrawn"]


# =============================================================================
# Layer A - outcome classifier
# =============================================================================
def _preprocessor() -> ColumnTransformer:
    """Median-impute + scale numbers (with missing-value flags); one-hot the module code.

    handle_unknown="ignore": a module never seen in training (e.g. CCC) simply
    gets all-zero module columns instead of crashing.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    module = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("module", module, CATEGORICAL_FEATURES),
    ])


def make_classifier(name: str, settings: dict, seed: int) -> Pipeline:
    """Return an unfitted classifier pipeline for one pre-declared candidate name."""
    cls = settings["classifier"]
    if name == "logistic":
        model = LogisticRegression(C=cls["logistic_C"], max_iter=3000)
    elif name in ("boosting_small", "boosting_medium"):
        leaves = cls["boosting_small_leaves"] if name == "boosting_small" else cls["boosting_medium_leaves"]
        model = HistGradientBoostingClassifier(
            learning_rate=cls["boosting_learning_rate"],
            max_iter=cls["boosting_max_iter"],
            max_leaf_nodes=leaves,
            l2_regularization=cls["boosting_l2"],
            early_stopping=False,      # no hidden random inner split; fully reproducible
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown classifier candidate: {name}")
    return Pipeline([("prepare", _preprocessor()), ("model", model)])


def class_probabilities(model: Pipeline, rows: pd.DataFrame) -> pd.DataFrame:
    """Return P(Success), P(Fail), P(Withdrawn) as named columns, one row per learner."""
    raw = model.predict_proba(rows[MODEL_FEATURES])
    order = list(model.classes_)
    return pd.DataFrame(
        {label: raw[:, order.index(label)] for label in OUTCOME_CLASSES},
        index=rows.index,
    )


def adverse_risk(model: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    """Risk of a bad outcome = P(Fail) + P(Withdrawn) = 1 - P(Success)."""
    return 1.0 - class_probabilities(model, rows)["Success"].to_numpy()


# =============================================================================
# Layers B and C - detectors
# =============================================================================
class EngagementDetector:
    """Unsupervised 'how unusual is this engagement?' score, fitted on training rows.

    kind = "isolation_forest": unusual in any direction.
    kind = "zscore_rule":      unusually LOW engagement only (one-sided).
    The raw score is turned into a percentile of the TRAINING scores, so 0.95
    means "more unusual than 95% of training learners". A learner is flagged
    when the percentile is above 1 - flag_share.
    """

    def __init__(self, kind: str, settings: dict, seed: int):
        self.kind = kind
        self.settings = settings["detector"]
        self.seed = seed

    def fit(self, train_rows: pd.DataFrame) -> "EngagementDetector":
        """Learn what normal engagement looks like from TRAINING rows only (rule R9)."""
        engagement = train_rows[ENGAGEMENT_FEATURES].to_numpy(float)
        if self.kind == "isolation_forest":
            self.forest = IsolationForest(
                n_estimators=self.settings["n_estimators"],
                max_samples=self.settings["max_samples"],
                random_state=self.seed,
                n_jobs=1,
            ).fit(engagement)
        elif self.kind == "zscore_rule":
            self.means = engagement.mean(axis=0)
            self.stds = engagement.std(axis=0) + 1e-9
        else:
            raise ValueError(f"Unknown detector: {self.kind}")
        self.reference = np.sort(self._raw_score(train_rows))
        return self

    def _raw_score(self, rows: pd.DataFrame) -> np.ndarray:
        """Higher = more unusual (for the z-score rule: lower engagement)."""
        engagement = rows[ENGAGEMENT_FEATURES].to_numpy(float)
        if self.kind == "isolation_forest":
            return -self.forest.score_samples(engagement)
        z = (engagement - self.means) / self.stds
        # days_since_active is "bad when high"; flip it so that every column is "bad when low".
        z[:, ENGAGEMENT_FEATURES.index("days_since_active")] *= -1
        return -z.mean(axis=1)

    def percentile(self, rows: pd.DataFrame) -> np.ndarray:
        """Share of TRAINING learners with a less unusual score (0..1)."""
        return np.searchsorted(self.reference, self._raw_score(rows), side="right") / len(self.reference)

    def flags(self, rows: pd.DataFrame) -> np.ndarray:
        """True for learners above the training-based flag threshold."""
        return self.percentile(rows) > 1 - self.settings["flag_share"]


class ChangeDetector:
    """Flags an unusually sharp activity drop (days 0-14 -> days 15-28).

    The threshold is the training (1 - drop_flag_share) quantile of
    `activity_drop`; nothing from validation or test is used to set it.
    """

    def __init__(self, settings: dict):
        self.flag_share = settings["detector"]["drop_flag_share"]

    def fit(self, train_rows: pd.DataFrame) -> "ChangeDetector":
        """Set the flag threshold from TRAINING activity drops only (rule R9)."""
        self.reference = np.sort(train_rows["activity_drop"].to_numpy(float))
        self.threshold = float(np.quantile(self.reference, 1 - self.flag_share))
        return self

    def percentile(self, rows: pd.DataFrame) -> np.ndarray:
        """Share of TRAINING learners with a smaller activity drop (0..1)."""
        drops = rows["activity_drop"].to_numpy(float)
        return np.searchsorted(self.reference, drops, side="right") / len(self.reference)

    def flags(self, rows: pd.DataFrame) -> np.ndarray:
        """True for learners whose drop is above the training threshold."""
        return rows["activity_drop"].to_numpy(float) > self.threshold


# =============================================================================
# Layer D - assessment warning rule (no fitting)
# =============================================================================
def assessment_flags(rows: pd.DataFrame) -> np.ndarray:
    """True if a due assessment was missed or the mean early score is below 40."""
    missed = rows["assessments_missed"].to_numpy() > 0
    low_score = rows["score_mean"].fillna(100).to_numpy() < 40
    return missed | low_score


# =============================================================================
# The model-free baseline ranking (from the proposal)
# =============================================================================
def rule_priority(rows: pd.DataFrame) -> np.ndarray:
    """Baseline that needs no trained model (proposal section 5).

    Rank by lowest early assessment score; learners with no score are ranked by
    lowest VLE engagement instead; ties are broken by lower engagement.
    Returned as a 0..1 priority (1 = first in line). It is a ranking, not a probability.
    """
    clicks = rows["early_clicks_log"] + rows["recent_clicks_log"]
    engagement_rank = clicks.rank(pct=True)                    # 0..1 within this cohort
    has_score = rows["score_mean"].notna()
    need = np.where(has_score, 1 - rows["score_mean"] / 100, 1 - engagement_rank)
    tie_break = 1e-6 * (1 - engagement_rank)                     # lower engagement first
    return pd.Series(need + tie_break, index=rows.index).rank(pct=True).to_numpy()
