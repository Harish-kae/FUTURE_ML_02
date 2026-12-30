"""Load saved classifiers and predict category and priority for a new ticket."""

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd

from src.data import prepare_dataframe
from src.paths import MODEL_DIR


def _validate_model(model: Any, model_name: str, model_dir: Path) -> None:
    """Ensure a loaded artifact can predict and exposes non-empty classes_."""
    if not callable(getattr(model, "predict", None)):
        raise ValueError(
            f"Saved model files in {model_dir} must contain fitted predictors "
            f"({model_name} is missing a callable predict method)."
        )

    classes = getattr(model, "classes_", None)
    if classes is None or isinstance(classes, (str, bytes)):
        raise ValueError(
            f"Saved model files in {model_dir} must contain fitted predictors "
            f"with non-empty classes_ ({model_name})."
        )

    try:
        class_count = len(classes)
    except TypeError as error:
        raise ValueError(
            f"Saved model files in {model_dir} must contain fitted predictors "
            f"with non-empty classes_ ({model_name})."
        ) from error

    if class_count == 0:
        raise ValueError(
            f"Saved model files in {model_dir} must contain fitted predictors "
            f"with non-empty classes_ ({model_name})."
        )


def load_models(model_dir: Path = MODEL_DIR) -> Tuple[Any, Any]:
    """Load both pipelines, raising a clear error for absent or invalid artifacts."""
    model_path = Path(model_dir)
    category_path = model_path / "category_pipeline.joblib"
    priority_path = model_path / "priority_pipeline.joblib"
    missing = [path.name for path in (category_path, priority_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing saved model file(s) in {}: {}".format(
                model_dir, ", ".join(missing)
            )
        )

    try:
        category_model = joblib.load(category_path)
        priority_model = joblib.load(priority_path)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ValueError,
        ImportError,
        AttributeError,
        TypeError,
        KeyError,
    ) as error:
        raise ValueError(f"Could not load a valid saved model from {model_dir}.") from error

    _validate_model(category_model, category_path.name, model_path)
    _validate_model(priority_model, priority_path.name, model_path)
    return category_model, priority_model


def _probabilities(model: Any, text: str) -> Optional[Dict[str, float]]:
    """Return uncalibrated class probabilities when the estimator supports them."""
    predict_proba = getattr(model, "predict_proba", None)
    classes = getattr(model, "classes_", None)
    if not callable(predict_proba) or classes is None:
        return None

    values = predict_proba([text])[0]
    if len(values) != len(classes):
        return None
    return {str(label): float(value) for label, value in zip(classes, values)}


def predict_ticket(
    subject: Optional[str],
    body: Optional[str],
    category_model: Any,
    priority_model: Any,
) -> Dict[str, Any]:
    """Predict labels; empty tickets are rejected and empty bodies skip priority."""
    prepared = prepare_dataframe(
        pd.DataFrame([{"subject": subject, "body": body}])
    ).iloc[0]
    category_text = prepared["category_text"]
    priority_text = prepared["priority_text"]
    if not category_text and not priority_text:
        raise ValueError("Enter a subject or ticket body before requesting a prediction.")

    category = category_model.predict([category_text])[0]
    if priority_text:
        priority: Optional[str] = str(priority_model.predict([priority_text])[0])
        priority_probabilities = _probabilities(priority_model, priority_text)
    else:
        priority = None
        priority_probabilities = None

    return {
        "category": str(category),
        "category_probabilities": _probabilities(category_model, category_text),
        "priority": priority,
        "priority_probabilities": priority_probabilities,
    }


def main() -> None:
    category_model, priority_model = load_models()
    subject = input("Ticket subject: ")
    body = input("Ticket body: ")
    print(predict_ticket(subject, body, category_model, priority_model))


if __name__ == "__main__":
    main()
