"""Stratified splitting, 5-fold cross-validation, and model training."""

from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from src.model import SEED, build_logistic_regression, build_pipeline, get_vectorisers
from src.preprocess import MODELS_DIR


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Create a stratified 80% train and 20% holdout test split."""
    return train_test_split(
        df["full_text"].astype(str),
        df["label"].to_numpy(),
        test_size=0.2,
        stratify=df["label"].to_numpy(),
        random_state=SEED,
    )


def train_and_select(
    cleaned_df: pd.DataFrame,
) -> tuple[Pipeline, pd.Series, np.ndarray, str, list[dict[str, Any]]]:
    """Compare vectorisers via 5-fold CV and fit the winning Logistic Regression."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(cleaned_df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n5-Fold Stratified CV (80% Train)")
    cv_results: list[dict[str, Any]] = []
    for name, vectoriser in get_vectorisers().items():
        pipeline = Pipeline(
            [("vec", vectoriser), ("clf", build_logistic_regression())]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )
        row = {
            "vectoriser": name,
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "macro_f1_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "macro_f1_std": round(float(scores["test_f1_macro"].std()), 4),
        }
        cv_results.append(row)
        print(
            f"{name}: Acc={row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}, "
            f"Macro-F1={row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}"
        )

    best_name = max(cv_results, key=lambda row: row["macro_f1_mean"])["vectoriser"]
    model = build_pipeline(best_name)
    model.fit(X_train, y_train)
    joblib.dump(model, MODELS_DIR / "best_model.joblib")
    return model, X_test, y_test, best_name, cv_results
