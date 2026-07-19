from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from krx_ai_trader.config import MLConfig
from krx_ai_trader.features import weekly_decision_dates


@dataclass(frozen=True)
class FoldSummary:
    fold_id: int
    evaluation_window: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    test_rows: int
    positive_rate: float


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    folds: list[FoldSummary]
    metrics: dict[str, dict[str, float | int | str | None]]
    feature_columns: list[str]
    frozen_test_start: str
    model_path: Path
    metadata_path: Path


def _classification_metrics(
    frame: pd.DataFrame,
    threshold: float,
    *,
    probability_column: str = "probability",
) -> dict[str, float | int | str | None]:
    observed = frame.dropna(
        subset=["label", probability_column, "forward_excess_return"]
    ).copy()
    if observed.empty:
        return {
            "rows": 0,
            "roc_auc": None,
            "balanced_accuracy": None,
            "brier_score": None,
            "precision_at_threshold": None,
            "mean_daily_rank_ic": None,
        }
    labels = observed["label"].astype(int)
    predicted = (observed[probability_column] >= threshold).astype(int)
    roc_auc = (
        float(roc_auc_score(labels, observed[probability_column]))
        if labels.nunique() > 1
        else None
    )
    def rank_ic(group: pd.DataFrame) -> float:
        if (
            group[probability_column].nunique() < 2
            or group["forward_excess_return"].nunique() < 2
        ):
            return float("nan")
        return float(
            group[probability_column].corr(
                group["forward_excess_return"],
                method="spearman",
            )
        )

    daily_ic = observed.groupby(level="date", observed=True).apply(rank_ic)
    return {
        "rows": int(len(observed)),
        "positive_rate": float(labels.mean()),
        "roc_auc": roc_auc,
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "brier_score": float(brier_score_loss(labels, observed[probability_column])),
        "precision_at_threshold": float(
            precision_score(labels, predicted, zero_division=0)
        ),
        "mean_daily_rank_ic": float(daily_ic.mean()) if daily_ic.notna().any() else None,
    }


class WalkForwardTrainer:
    def __init__(self, config: MLConfig, random_seed: int = 42) -> None:
        self.config = config
        self.random_seed = random_seed

    def _tree_model(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=self.config.learning_rate,
            max_iter=self.config.max_iter,
            max_leaf_nodes=self.config.max_leaf_nodes,
            l2_regularization=self.config.l2_regularization,
            random_state=self.random_seed,
            class_weight="balanced",
            early_stopping=False,
        )

    def _baseline_model(self, features: list[str]) -> Pipeline:
        preprocessing = ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    features,
                )
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                ("preprocess", preprocessing),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=self.random_seed,
                    ),
                ),
            ]
        )

    def run(
        self,
        panel: pd.DataFrame,
        *,
        model_dir: str | Path = "models",
    ) -> WalkForwardResult:
        required = {
            "label",
            "forward_return",
            "forward_excess_return",
            "candidate_score",
            "rule_vote_count",
            "base_rule_weight",
        }
        missing = required.difference(panel.columns)
        if missing:
            raise ValueError(f"Walk-forward panel is missing columns: {sorted(missing)}")
        feature_columns = [
            column
            for column in panel.columns
            if column not in {"label", "forward_return", "forward_excess_return"}
            and pd.api.types.is_numeric_dtype(panel[column])
        ]
        if not feature_columns:
            raise ValueError("No numeric model features found")

        dates = pd.Index(panel.index.get_level_values("date").unique()).sort_values()
        start_index = (
            self.config.min_train_days
            + self.config.label_horizon_days
            + self.config.embargo_days
        )
        if len(dates) <= start_index:
            raise ValueError(
                f"Need more than {start_index} trading dates for walk-forward training; "
                f"received {len(dates)}"
            )
        tentative_start_index = len(dates) - self.config.holdout_days
        decision_dates = weekly_decision_dates(pd.DatetimeIndex(dates))
        eligible_test_starts = decision_dates[
            decision_dates >= pd.Timestamp(dates[tentative_start_index])
        ]
        if eligible_test_starts.empty:
            raise ValueError("No complete weekly decision boundary exists for the test")
        frozen_test_date = pd.Timestamp(eligible_test_starts[0])
        frozen_test_start_index = int(dates.get_loc(frozen_test_date))
        if frozen_test_start_index <= start_index:
            raise ValueError(
                "The frozen test leaves too few dates for development walk-forward folds"
            )
        decision_date_set = set(decision_dates)
        safe_development_decisions: set[pd.Timestamp] = set()
        date_positions = {pd.Timestamp(value): index for index, value in enumerate(dates)}
        for decision_date, next_decision_date in zip(
            decision_dates[:-1],
            decision_dates[1:],
            strict=True,
        ):
            next_execution_index = date_positions[pd.Timestamp(next_decision_date)] + 1
            if next_execution_index < frozen_test_start_index:
                safe_development_decisions.add(pd.Timestamp(decision_date))

        prediction_frames: list[pd.DataFrame] = []
        folds: list[FoldSummary] = []
        fold_id = 0

        def fit_fold(
            test_start_index: int,
            test_end_index: int,
            evaluation_window: str,
        ) -> tuple[HistGradientBoostingClassifier, pd.Timestamp] | None:
            nonlocal fold_id
            train_end_index = (
                test_start_index
                - self.config.label_horizon_days
                - self.config.embargo_days
                - 1
            )
            train_start_index = max(
                0,
                train_end_index - self.config.rolling_train_days + 1,
            )
            train_start = dates[train_start_index]
            train_end = dates[train_end_index]
            test_start = dates[test_start_index]
            test_end = dates[test_end_index]

            date_values = panel.index.get_level_values("date")
            training = panel[
                (date_values >= train_start)
                & (date_values <= train_end)
                & panel["label"].notna()
                & (panel["base_rule_weight"] > 0)
                & date_values.isin(decision_date_set)
            ]
            testing = panel[(date_values >= test_start) & (date_values <= test_end)]
            if len(training) < 250 or training["label"].nunique() < 2:
                return None

            labels = training["label"].astype(int)
            tree = self._tree_model()
            baseline = self._baseline_model(feature_columns)
            tree.fit(training[feature_columns], labels)
            baseline.fit(training[feature_columns], labels)

            fold_predictions = testing[
                [
                    "label",
                    "forward_return",
                    "forward_excess_return",
                    "candidate_score",
                    "base_rule_weight",
                ]
            ].copy()
            fold_predictions["probability"] = tree.predict_proba(testing[feature_columns])[:, 1]
            fold_predictions["baseline_probability"] = baseline.predict_proba(
                testing[feature_columns]
            )[:, 1]
            fold_predictions["fold_id"] = fold_id
            fold_predictions["train_end"] = pd.Timestamp(train_end)
            fold_predictions["is_decision_date"] = (
                fold_predictions.index.get_level_values("date").isin(
                    decision_date_set
                )
            )
            prediction_frames.append(fold_predictions)
            folds.append(
                FoldSummary(
                    fold_id=fold_id,
                    evaluation_window=evaluation_window,
                    train_start=pd.Timestamp(train_start).date().isoformat(),
                    train_end=pd.Timestamp(train_end).date().isoformat(),
                    test_start=pd.Timestamp(test_start).date().isoformat(),
                    test_end=pd.Timestamp(test_end).date().isoformat(),
                    train_rows=int(len(training)),
                    test_rows=int(len(testing)),
                    positive_rate=float(labels.mean()),
                )
            )
            fold_id += 1
            return tree, pd.Timestamp(train_end)

        for test_start_index in range(
            start_index,
            frozen_test_start_index,
            self.config.refit_every_days,
        ):
            test_end_index = min(
                test_start_index + self.config.refit_every_days - 1,
                frozen_test_start_index - 1,
            )
            fit_fold(test_start_index, test_end_index, "development_oos")

        # The last N sessions are mechanically frozen: one model is trained only on
        # pre-test labels, then frozen for the entire test. No expanding or
        # rolling refit is allowed to consume labels from this window.
        locked_fit = fit_fold(
            frozen_test_start_index,
            len(dates) - 1,
            "frozen_test",
        )
        if not prediction_frames or locked_fit is None:
            raise ValueError("No valid walk-forward folds were produced")
        locked_model, locked_train_end = locked_fit
        predictions = pd.concat(prediction_frames).sort_index()
        actionable_predictions = predictions[
            (predictions["base_rule_weight"] > 0)
            & predictions["is_decision_date"]
        ]
        development = actionable_predictions[
            actionable_predictions.index.get_level_values("date").isin(
                safe_development_decisions
            )
        ]
        frozen_test = actionable_predictions[
            actionable_predictions.index.get_level_values("date")
            >= frozen_test_date
        ]
        all_evaluated = pd.concat([development, frozen_test]).sort_index()
        metrics = {
            "all_oos": _classification_metrics(
                all_evaluated,
                self.config.probability_threshold,
            ),
            "development_oos": _classification_metrics(
                development,
                self.config.probability_threshold,
            ),
            "frozen_test": _classification_metrics(
                frozen_test,
                self.config.probability_threshold,
            ),
            "baseline_all_oos": _classification_metrics(
                all_evaluated,
                self.config.probability_threshold,
                probability_column="baseline_probability",
            ),
            "baseline_development_oos": _classification_metrics(
                development,
                self.config.probability_threshold,
                probability_column="baseline_probability",
            ),
            "baseline_frozen_test": _classification_metrics(
                frozen_test,
                self.config.probability_threshold,
                probability_column="baseline_probability",
            ),
        }

        model_path = Path(model_dir) / "frozen_test_meta_model.joblib"
        metadata_path = Path(model_dir) / "frozen_test_meta_model.json"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": locked_model,
                "feature_columns": feature_columns,
                "trained_through": locked_train_end.isoformat(),
                "config": asdict(self.config),
            },
            model_path,
        )
        metadata_path.write_text(
            json.dumps(
                {
                    "model_type": type(locked_model).__name__,
                    "trained_through": locked_train_end.isoformat(),
                    "feature_columns": feature_columns,
                    "walk_forward_folds": [asdict(fold) for fold in folds],
                    "frozen_test_start": frozen_test_date.date().isoformat(),
                    "frozen_test_policy": (
                        "One model trained only on pre-test labels is frozen for "
                        "the entire historical test window."
                    ),
                    "metrics": metrics,
                    "safety_contract": (
                        "The model may filter or relatively reweight rule candidates; "
                        "it may not originate orders or bypass risk limits."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return WalkForwardResult(
            predictions=predictions,
            folds=folds,
            metrics=metrics,
            feature_columns=feature_columns,
            frozen_test_start=frozen_test_date.date().isoformat(),
            model_path=model_path,
            metadata_path=metadata_path,
        )
