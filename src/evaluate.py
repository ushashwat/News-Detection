"""Holdout evaluation, raw-vs-cleaned comparison, and JSON report export."""

import json
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from src.model import build_pipeline
from src.preprocess import RESULTS_DIR
from src.train import split_data


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute standardised binary metrics with Fake (1) as the positive class."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "fake_f1": round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
        "fake_precision": round(
            float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "fake_recall": round(
            float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def top_weights(model: Pipeline, top_n: int = 10) -> dict[str, list[dict[str, Any]]]:
    """Extract top positive (Fake) and negative (Real) L2 model weights."""
    names = model.named_steps["vec"].get_feature_names_out()
    weights = model.named_steps["clf"].coef_[0]
    return {
        "top_fake": [
            {"feature": str(names[idx]), "weight": round(float(weights[idx]), 3)}
            for idx in weights.argsort()[-top_n:][::-1]
        ],
        "top_real": [
            {"feature": str(names[idx]), "weight": round(float(weights[idx]), 3)}
            for idx in weights.argsort()[:top_n]
        ],
    }


def compare_raw(raw_df: pd.DataFrame, vectoriser_name: str) -> dict[str, Any]:
    """Fit the winning vectoriser on raw uncleaned text to expose source leakage."""
    X_train, X_test, y_train, y_test = split_data(raw_df)
    model = build_pipeline(vectoriser_name)
    model.fit(X_train, y_train)
    metrics = compute_metrics(
        y_test,
        model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )
    return {"metrics": metrics, "top_weights": top_weights(model, top_n=10)}


def evaluate_model(
    model: Pipeline,
    X_test: pd.Series,
    y_test: np.ndarray,
    best_name: str,
    cv_results: list[dict[str, Any]],
    raw_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate the fitted model on the 20% holdout set and save results.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    conf_matrix = confusion_matrix(y_test, y_pred)
    baseline = round(float(max(np.mean(y_test == 0), np.mean(y_test == 1))), 4)
    weights = top_weights(model, top_n=10)
    raw_baseline = compare_raw(raw_df, best_name)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Real (0)", "Fake (1)"],
        output_dict=True,
    )
    report_dict["accuracy"] = round(report_dict["accuracy"], 4)
    for key in ("Real (0)", "Fake (1)", "macro avg", "weighted avg"):
        for metric, val in report_dict[key].items():
            report_dict[key][metric] = int(val) if metric == "support" else round(val, 4)

    payload = {
        "cv_results": cv_results,
        "test_evaluation": {
            "vectoriser": best_name,
            "majority_baseline_accuracy": baseline,
            "metrics": metrics,
            "confusion_matrix": conf_matrix.tolist(),
            "classification_report": report_dict,
        },
        "raw_vs_cleaned": {
            "raw": raw_baseline,
            "cleaned": {"metrics": metrics, "top_weights": weights},
        },
    }
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print("\nTest Set Results (20% Holdout)")
    print(f"Model: {best_name} + L2 LogisticRegression")
    print(f"Majority baseline: {baseline:.4f}")
    print(f"Test metrics: {metrics}")
    for cls_name in ("Real (0)", "Fake (1)"):
        stats = report_dict[cls_name]
        print(
            f"{cls_name}: precision={stats['precision']:.4f}, "
            f"recall={stats['recall']:.4f}, f1={stats['f1-score']:.4f}, "
            f"support={int(stats['support'])}"
        )
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {conf_matrix.tolist()}")
    print(f"Top Fake weights: {[item['feature'] for item in weights['top_fake']]}")
    print(f"Top Real weights: {[item['feature'] for item in weights['top_real']]}")
    return payload
