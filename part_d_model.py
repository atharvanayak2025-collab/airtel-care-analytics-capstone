"""Part D: churn modelling, leakage audit, model comparison and outreach threshold.

Run from the repository root with: python part_d_model.py
All random operations are fixed to random_state=42 as required by the brief.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "outputs" / "subscriber_features.csv"
OUT = ROOT / "outputs"

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
LEAKAGE_COLUMNS = ["retention_offer_declined", "cancellation_reason"]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]
TARGET = "churned"
RANDOM_STATE = 42


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _prepare_frame() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Read features in their committed order and prepare the exact clean feature set."""
    df = pd.read_csv(DATA_PATH)
    if df["subscriber_id"].duplicated().any():
        raise ValueError("subscriber_id must be unique in subscriber_features.csv")

    # Empty ticket aggregates mean that the subscriber had no matching ticket.
    df[["tickets_90d", "high_priority_tickets"]] = df[
        ["tickets_90d", "high_priority_tickets"]
    ].fillna(0)

    # Dummy encoding is intentionally performed before the train/test split.
    X = pd.get_dummies(
        df[CANDIDATES], columns=["line", "contract"], drop_first=True
    ).astype(float)
    y = df[TARGET].astype(int)
    return df, X, y


def _pipeline(model) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model,
    )


def _json_safe_float(value: float) -> float:
    return float(value) if np.isfinite(value) else 0.0


def task_split_and_leakage(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    lazy_pred = np.zeros(len(y_test), dtype=int)
    baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    # A fixed feature selection order is used for the leakage scan.
    leakage_rows = []
    for feature in NUMERIC_CANDIDATES:
        values = df[feature].copy()
        if feature == "avg_resolution_hours":
            values = values.fillna(values.median())
        else:
            values = values.fillna(0)
        auc = roc_auc_score(y, values)
        auc = max(float(auc), 1.0 - float(auc))
        leakage_rows.append(
            {"feature": feature, "single_feature_auc": auc, "flagged": bool(auc >= 0.90)}
        )

    # retention_offer_declined is already a numeric 0/1 column; only the text
    # leakage column uses a non-empty indicator.
    offer = pd.to_numeric(df["retention_offer_declined"], errors="coerce").fillna(0).astype(int)
    cancellation = df["cancellation_reason"].fillna("").astype(str).str.strip()
    cancellation = (~cancellation.eq("")).astype(int)
    for feature, values in [
        ("retention_offer_declined", offer),
        ("cancellation_reason", cancellation),
    ]:
        auc = roc_auc_score(y, values)
        auc = max(float(auc), 1.0 - float(auc))
        leakage_rows.append(
            {"feature": feature, "single_feature_auc": auc, "flagged": bool(auc >= 0.90)}
        )
    leakage = pd.DataFrame(leakage_rows)
    leakage.to_csv(OUT / "leakage_scan.csv", index=False)

    # Explicitly compare the clean feature set with the two post-outcome columns.
    # These columns are diagnostic only and never enter any later model.
    leak_extra = pd.DataFrame(
        {
            "retention_offer_declined": offer.astype(float),
            "cancellation_reason": cancellation.astype(float),
        },
        index=df.index,
    )
    X_with_leaks = pd.concat([X.reset_index(drop=True), leak_extra.reset_index(drop=True)], axis=1)
    variants = [("clean", X), ("with_leaks", X_with_leaks)]
    comparison_rows = []
    for variant, X_variant in variants:
        Xtr, Xte, ytr, yte = train_test_split(
            X_variant, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        pipe = _pipeline(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
        pipe.fit(Xtr, ytr)
        prob = pipe.predict_proba(Xte)[:, 1]
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        largest = float(np.max(coefs))
        others = np.delete(coefs, int(np.argmax(coefs)))
        median_other = float(np.median(others)) if len(others) else 0.0
        comparison_rows.append(
            {
                "variant": variant,
                "test_auc": float(roc_auc_score(yte, prob)),
                "largest_abs_coefficient": largest,
                "median_abs_other_coefficients": median_other,
            }
        )
    pd.DataFrame(comparison_rows).to_csv(OUT / "leakage_model_comparison.csv", index=False)

    return X_train, X_test, y_train, y_test, baseline


def _model_definitions() -> list[tuple[str, object]]:
    return [
        ("lr", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
    ]


def task_model_comparison(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"}
    rows = []
    for name, estimator in _model_definitions():
        started = time.perf_counter()
        scores = cross_validate(
            _pipeline(clone(estimator)),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        # Use sample standard deviation (ddof=1) as specified in the brief.
        auc_mean = float(np.mean(scores["test_auc"]))
        auc_std = float(np.std(scores["test_auc"], ddof=1))
        rows.append(
            {
                "model": name,
                "cv_f1_mean": float(np.mean(scores["test_f1"])),
                "cv_f1_std": float(np.std(scores["test_f1"], ddof=1)),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2.0 * auc_std,
                "cv_auc_high": auc_mean + 2.0 * auc_std,
                "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
                "train_accuracy_mean": float(np.mean(scores["train_accuracy"])),
                "fit_seconds_mean": float(np.mean(scores["fit_time"])),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "model_comparison.csv", index=False)
    return result


def task_imbalance(X_train, X_test, y_train, y_test, baseline: dict) -> pd.DataFrame:
    rows = []
    strategies = [
        ("none", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ("class_weight_balanced", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, class_weight="balanced")),
    ]
    for name, model in strategies:
        pipe = _pipeline(model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append(_classification_row(name, y_test, pred, prob))

    # Fit preprocessing on training rows only; apply SMOTE only to scaled training rows.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    xtr = scaler.fit_transform(imputer.fit_transform(X_train))
    xte = scaler.transform(imputer.transform(X_test))
    smote = SMOTE(random_state=RANDOM_STATE)
    xtr_smote, ytr_smote = smote.fit_resample(xtr, y_train)
    smote_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    smote_model.fit(xtr_smote, ytr_smote)
    pred = smote_model.predict(xte)
    prob = smote_model.predict_proba(xte)[:, 1]
    rows.append(_classification_row("smote", y_test, pred, prob))

    baseline["smote_train_rows"] = int(len(ytr_smote))
    baseline["smote_train_churners"] = int(np.sum(ytr_smote))
    _write_json(OUT / "split_and_baseline.json", baseline)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "imbalance_comparison.csv", index=False)
    return result


def _classification_row(name, y_true, pred, prob) -> dict:
    return {
        "strategy": name,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
    }


def task_threshold(X_train, X_test, y_train, y_test) -> tuple[dict, pd.DataFrame, np.ndarray, Pipeline]:
    pipe = _pipeline(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    thresholds = np.round(np.arange(0.10, 0.7001, 0.05), 2)
    rows = []
    for threshold in thresholds:
        pred = (prob >= threshold).astype(int)
        tp = int(np.sum((pred == 1) & (y_test.to_numpy() == 1)))
        fp = int(np.sum((pred == 1) & (y_test.to_numpy() == 0)))
        fn = int(np.sum((pred == 0) & (y_test.to_numpy() == 1)))
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                # 0.35 * INR 4,800 = INR 1,680 per retained churner.
                "net_value_inr": int(tp * 1680 - (tp + fp) * 500),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "threshold_table.csv", index=False)

    # Maximum net value, with the lower threshold selected on a tie.
    net_max = table["net_value_inr"].max()
    chosen = table.loc[table["net_value_inr"].eq(net_max)].sort_values("threshold").iloc[0]
    f1_max = table["f1"].max()
    f1_best = table.loc[table["f1"].eq(f1_max)].sort_values("threshold").iloc[0]
    summary = {
        "threshold": float(chosen["threshold"]),
        "net_value_inr": float(chosen["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
    }
    _write_json(OUT / "chosen_threshold.json", summary)
    return summary, table, prob, pipe


def task_scores(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, threshold: float, train_pipe: Pipeline) -> None:
    # Save coefficients from the plain logistic regression fitted only on training rows.
    names = list(X.columns)
    coefs = train_pipe.named_steps["logisticregression"].coef_[0]
    pd.DataFrame({"feature": names, "coefficient": coefs}).to_csv(
        OUT / "lr_coefficients.csv", index=False
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_prob = cross_val_predict(
        _pipeline(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    risk_band = np.where(oof_prob >= threshold, "High", np.where(oof_prob >= threshold / 2.0, "Medium", "Low"))
    scores = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"].to_numpy(),
            "churn_probability": np.round(oof_prob, 4),
            "risk_band": risk_band,
        }
    )
    scores.to_csv(OUT / "churn_scores.csv", index=False)
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_prob)),
        "threshold": float(threshold),
        "rows_per_band": {band: int((scores["risk_band"] == band).sum()) for band in ["High", "Medium", "Low"]},
        "churn_rate_per_band": {
            band: float(y.loc[scores["risk_band"].eq(band)].mean())
            for band in ["High", "Medium", "Low"]
        },
    }
    _write_json(OUT / "churn_scores_summary.json", summary)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Missing outputs/subscriber_features.csv. Complete Part B before Part D."
        )
    df, X, y = _prepare_frame()
    X_train, X_test, y_train, y_test, baseline = task_split_and_leakage(df, X, y)
    _write_json(OUT / "split_and_baseline.json", baseline)
    model_table = task_model_comparison(X_train, y_train)
    imbalance_table = task_imbalance(X_train, X_test, y_train, y_test, baseline)
    threshold_summary, threshold_table, _, train_pipe = task_threshold(
        X_train, X_test, y_train, y_test
    )
    task_scores(df, X, y, threshold_summary["threshold"], train_pipe)

    # Counterfactual economics for the D-4 README trade-off: contact cost doubles.
    doubled = threshold_table.copy()
    doubled["net_value_double_cost_inr"] = (
        doubled["tp"] * 1680 - (doubled["tp"] + doubled["fp"]) * 1000
    )
    best_double = doubled.sort_values(
        ["net_value_double_cost_inr", "threshold"], ascending=[False, True]
    ).iloc[0]

    print("split_and_baseline", json.dumps(baseline, sort_keys=True))
    print("leakage_scan\n", pd.read_csv(OUT / "leakage_scan.csv").to_string(index=False))
    print("leakage_model_comparison\n", pd.read_csv(OUT / "leakage_model_comparison.csv").to_string(index=False))
    print("model_comparison\n", model_table[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]].to_string(index=False))
    print("imbalance_comparison\n", imbalance_table.to_string(index=False))
    print("chosen_threshold", json.dumps(threshold_summary, sort_keys=True))
    print("double_cost_optimum", {"threshold": float(best_double["threshold"]), "net_value_inr": float(best_double["net_value_double_cost_inr"])})
    print("churn_scores_summary", (OUT / "churn_scores_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
