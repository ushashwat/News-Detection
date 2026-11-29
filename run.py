"""CLI entrypoint for the Fake News Detection pipeline."""

from src.evaluate import evaluate_model
from src.preprocess import load_and_preprocess
from src.train import train_and_select


def main() -> None:
    """Run pre-processing, model selection, training, and holdout evaluation."""
    raw_df, cleaned_df = load_and_preprocess()
    model, X_test, y_test, best_name, cv_results = train_and_select(cleaned_df)
    evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        best_name=best_name,
        cv_results=cv_results,
        raw_df=raw_df,
    )


if __name__ == "__main__":
    main()
