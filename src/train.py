"""Train category and priority classifiers and save their validation results."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import DATASET_NAME, load_splits
from src.evaluate import evaluate_model_and_baseline
from src.paths import MODEL_DIR


RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Build the original TF-IDF and Logistic Regression configuration."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=10000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def save_models(
    category_model: Any,
    priority_model: Any,
    metadata: Dict[str, Any],
    model_dir: Path = MODEL_DIR,
) -> None:
    """Save both fitted pipelines and JSON metadata in the model directory."""
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(category_model, model_dir / "category_pipeline.joblib")
    joblib.dump(priority_model, model_dir / "priority_pipeline.joblib")

    with (model_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def train_models(
    splits: Dict[str, Any], model_dir: Path = MODEL_DIR
) -> Tuple[Pipeline, Pipeline, Dict[str, Any]]:
    """Fit on train, assess on validation, and persist the fitted models."""
    training = splits["train"]
    validation = splits["validation"]

    category_model = build_pipeline()
    priority_model = build_pipeline()
    category_model.fit(training["category_text"], training["category"])
    priority_model.fit(training["priority_text"], training["priority"])

    validation_metrics = {}
    for task, text_column, target_column, model in (
        ("category", "category_text", "category", category_model),
        ("priority", "priority_text", "priority", priority_model),
    ):
        labels = sorted(training[target_column].unique().tolist())
        predictions = model.predict(validation[text_column])
        validation_metrics[task] = evaluate_model_and_baseline(
            validation[target_column].tolist(),
            predictions,
            training[target_column].tolist(),
            labels,
        )

    metadata = {
        "dataset": DATASET_NAME,
        "model_configuration": {
            "vectorizer": {
                "type": "TfidfVectorizer",
                "lowercase": True,
                "stop_words": "english",
                "ngram_range": [1, 2],
                "max_features": 10000,
            },
            "classifier": {
                "type": "LogisticRegression",
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            },
            "category_input": "subject + body",
            "priority_input": "body only",
        },
        "validation_metrics": validation_metrics,
    }
    save_models(category_model, priority_model, metadata, model_dir)
    return category_model, priority_model, metadata


def main() -> None:
    splits = load_splits(split_names=("train", "validation"))
    _, _, metadata = train_models(splits)
    print("Validation metrics:")
    print(json.dumps(metadata["validation_metrics"], indent=2))
    print(f"Saved models and metadata to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
