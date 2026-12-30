import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import SPLIT_NAMES, load_splits, prepare_dataframe
from src.evaluate import (
    evaluate_model_and_baseline,
    evaluate_split,
    format_classification_report,
    format_confusion_matrix,
)
from src.paths import MODEL_DIR, PROJECT_DIR
from src.predict import load_models, predict_ticket
from src.train import save_models, train_models


def _synthetic_model(texts, labels):
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    model.fit(texts, labels)
    return model


def test_prepare_dataframe_handles_missing_text_and_keeps_priority_body_only():
    prepared = prepare_dataframe(
        pd.DataFrame(
            [
                {"subject": "Login issue", "body": "Cannot access", "category": "Access"},
                {"subject": None, "body": "Printer is offline", "category": "Hardware"},
                {"subject": "Empty body", "body": None, "category": "Other"},
            ]
        )
    )

    assert prepared["category_text"].tolist() == [
        "Login issue Cannot access",
        "Printer is offline",
        "Empty body",
    ]
    assert prepared["priority_text"].tolist() == [
        "Cannot access",
        "Printer is offline",
        "",
    ]


def test_models_save_load_and_predict(tmp_path):
    category_model = _synthetic_model(
        ["email login failure", "account password issue", "printer paper jam"],
        ["Software", "Access/Accounts", "Hardware"],
    )
    priority_model = _synthetic_model(
        ["system outage urgent", "routine question", "service unavailable"],
        ["Critical", "Low", "High"],
    )
    metadata = {"dataset": "synthetic", "validation_metrics": {}}
    save_models(category_model, priority_model, metadata, tmp_path)

    loaded_category, loaded_priority = load_models(tmp_path)
    prediction = predict_ticket(
        "Account login failure",
        "Unable to access my account",
        loaded_category,
        loaded_priority,
    )

    assert prediction["category"] in loaded_category.classes_
    assert prediction["priority"] in loaded_priority.classes_
    assert abs(sum(prediction["category_probabilities"].values()) - 1) < 1e-8
    assert abs(sum(prediction["priority_probabilities"].values()) - 1) < 1e-8
    with (tmp_path / "model_metadata.json").open(encoding="utf-8") as file:
        assert json.load(file) == metadata


class _PredictorWithoutClasses:
    def predict(self, texts):
        return ["Low"] * len(texts)


class _PredictorWithEmptyClasses:
    classes_ = []

    def predict(self, texts):
        return ["Low"] * len(texts)


class _PredictorWithSpy:
    classes_ = ["High", "Low"]

    def __init__(self):
        self.predict_calls = 0
        self.predict_proba_calls = 0

    def predict(self, texts):
        self.predict_calls += 1
        return ["High"] * len(texts)

    def predict_proba(self, texts):
        self.predict_proba_calls += 1
        return [[0.7, 0.3] for _ in texts]


def test_subject_only_prediction_skips_priority_model():
    category_model = _synthetic_model(
        ["vpn connection drops", "printer paper jam"],
        ["Network", "Printer"],
    )
    priority_spy = _PredictorWithSpy()

    prediction = predict_ticket(
        "VPN connection drops",
        "   ",
        category_model,
        priority_spy,
    )

    assert prediction["category"] in category_model.classes_
    assert abs(sum(prediction["category_probabilities"].values()) - 1) < 1e-8
    assert prediction["priority"] is None
    assert prediction["priority_probabilities"] is None
    assert priority_spy.predict_calls == 0
    assert priority_spy.predict_proba_calls == 0


def test_body_only_prediction_predicts_category_and_priority():
    category_model = _synthetic_model(
        ["email login failure", "printer paper jam"],
        ["Email", "Printer"],
    )
    priority_model = _synthetic_model(
        ["system outage urgent", "routine question"],
        ["Critical", "Low"],
    )

    prediction = predict_ticket(
        "",
        "System outage urgent affecting everyone",
        category_model,
        priority_model,
    )

    assert prediction["category"] in category_model.classes_
    assert prediction["priority"] in priority_model.classes_
    assert abs(sum(prediction["category_probabilities"].values()) - 1) < 1e-8
    assert abs(sum(prediction["priority_probabilities"].values()) - 1) < 1e-8


@pytest.mark.parametrize(
    ("subject", "body"),
    [(None, "   "), ("", ""), ("   ", "\t\n"), (None, None)],
)
def test_prediction_rejects_empty_ticket(subject, body):
    category_model = _synthetic_model(["login problem", "printer issue"], ["A", "B"])
    priority_model = _synthetic_model(["urgent outage", "routine question"], ["High", "Low"])

    with pytest.raises(ValueError, match="Enter a subject or ticket body"):
        predict_ticket(subject, body, category_model, priority_model)


def test_corrupt_model_file_raises_clear_error(tmp_path):
    (tmp_path / "category_pipeline.joblib").write_bytes(b"not a valid joblib pickle")
    (tmp_path / "priority_pipeline.joblib").write_bytes(b"not a valid joblib pickle")

    with pytest.raises(ValueError, match="Could not load a valid saved model"):
        load_models(tmp_path)


def test_model_missing_classes_raises_clear_error(tmp_path):
    joblib.dump(_PredictorWithoutClasses(), tmp_path / "category_pipeline.joblib")
    joblib.dump(_PredictorWithoutClasses(), tmp_path / "priority_pipeline.joblib")

    with pytest.raises(ValueError, match="classes_"):
        load_models(tmp_path)


def test_model_with_empty_classes_raises_clear_error(tmp_path):
    joblib.dump(_PredictorWithEmptyClasses(), tmp_path / "category_pipeline.joblib")
    joblib.dump(_PredictorWithEmptyClasses(), tmp_path / "priority_pipeline.joblib")

    with pytest.raises(ValueError, match="classes_"):
        load_models(tmp_path)


def test_validate_metadata_handles_invalid_and_mismatched_values():
    import app

    category_model = _synthetic_model(["vpn issue", "printer jam"], ["Network", "Printer"])
    priority_model = _synthetic_model(["urgent outage", "routine"], ["High", "Low"])

    assert app.validate_metadata(["not", "a", "dict"]) == [
        "Model metadata must be a JSON object."
    ]

    bad_metadata = {
        "model_configuration": "invalid",
        "validation_metrics": {
            "category": {
                "model": {
                    "accuracy": "0.95",
                    "macro_f1": True,
                    "weighted_f1": 1.5,
                    "labels": ["Network", "Email"],
                }
            },
            "priority": "invalid",
        },
    }
    warnings = app.validate_metadata(bad_metadata, category_model, priority_model)
    assert any("model_configuration" in msg for msg in warnings)
    assert any("category.accuracy" in msg for msg in warnings)
    assert any("category.macro_f1" in msg for msg in warnings)
    assert any("category.weighted_f1" in msg for msg in warnings)
    assert any("do not match the loaded model classes" in msg for msg in warnings)
    assert any("priority" in msg for msg in warnings)


def test_saved_models_and_metadata_are_consistent_read_only():
    import app

    category_model, priority_model = load_models(MODEL_DIR)
    with (MODEL_DIR / "model_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert app.validate_metadata(metadata, category_model, priority_model) == []

    subject_only = predict_ticket(
        "URGENT: Production database completely down!",
        "",
        category_model,
        priority_model,
    )
    assert subject_only["category"] in category_model.classes_
    assert subject_only["priority"] is None
    assert subject_only["priority_probabilities"] is None

    full_ticket = predict_ticket(
        "VPN drops after login",
        "VPN disconnects every 5 minutes after signing in from home.",
        category_model,
        priority_model,
    )
    assert full_ticket["category"] in category_model.classes_
    assert full_ticket["priority"] in priority_model.classes_
    assert abs(sum(full_ticket["category_probabilities"].values()) - 1) < 1e-8
    assert abs(sum(full_ticket["priority_probabilities"].values()) - 1) < 1e-8


def test_invalid_saved_models_raise_clear_error(tmp_path):
    joblib.dump({"not": "a predictor"}, tmp_path / "category_pipeline.joblib")
    joblib.dump({"not": "a predictor"}, tmp_path / "priority_pipeline.joblib")

    with pytest.raises(ValueError, match="must contain fitted predictors"):
        load_models(tmp_path)


def test_missing_saved_models_raise_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing saved model"):
        load_models(tmp_path)


def test_training_uses_train_and_validation_and_saves_validation_metrics(tmp_path):
    training = pd.DataFrame(
        {
            "category_text": [
                "email account login",
                "password access login",
                "printer paper jam",
                "hardware printer broken",
            ],
            "priority_text": [
                "urgent email outage",
                "critical login outage",
                "routine printer paper",
                "low priority hardware",
            ],
            "category": ["Access", "Access", "Hardware", "Hardware"],
            "priority": ["High", "High", "Low", "Low"],
        }
    )
    validation = training.iloc[[0, 2]].copy()

    _, _, metadata = train_models(
        {"train": training, "validation": validation}, tmp_path
    )

    assert set(metadata["validation_metrics"]) == {"category", "priority"}
    assert set(metadata["validation_metrics"]["category"]) == {
        "model",
        "majority_class",
        "majority_baseline",
    }
    assert (tmp_path / "category_pipeline.joblib").is_file()
    assert (tmp_path / "priority_pipeline.joblib").is_file()


class _FakeSplit:
    def __init__(self, split_name):
        self._frame = pd.DataFrame(
            [
                {
                    "subject": f"{split_name} subject",
                    "body": f"{split_name} body",
                    "category": "Software",
                    "priority": "Medium",
                }
            ]
        )

    def to_pandas(self):
        return self._frame.copy()


def test_load_splits_selective_loading_and_deduplication(monkeypatch):
    calls = []

    def fake_load_dataset(dataset_name, split=None):
        calls.append((dataset_name, split))
        return _FakeSplit(split)

    monkeypatch.setattr("src.data.load_dataset", fake_load_dataset)

    only_train = load_splits("synthetic/ds", split_names=("train",))
    assert list(only_train.keys()) == ["train"]
    assert calls == [("synthetic/ds", "train")]
    assert only_train["train"]["category_text"].tolist() == ["train subject train body"]
    assert only_train["train"]["priority_text"].tolist() == ["train body"]

    calls.clear()
    deduped = load_splits("synthetic/ds", split_names=("train", "validation", "train"))
    assert list(deduped.keys()) == ["train", "validation"]
    assert calls == [("synthetic/ds", "train"), ("synthetic/ds", "validation")]

    calls.clear()
    all_splits = load_splits("synthetic/ds")
    assert tuple(all_splits.keys()) == SPLIT_NAMES
    assert calls == [("synthetic/ds", name) for name in SPLIT_NAMES]


@pytest.mark.parametrize("bad_splits", [(), ("unknown",), ("train", "dev")])
def test_load_splits_rejects_invalid_split_names(bad_splits):
    with pytest.raises(ValueError, match="split"):
        load_splits("synthetic/ds", split_names=bad_splits)


def test_default_model_paths_are_cwd_independent_and_decoupled(monkeypatch, tmp_path):
    import app
    import src.evaluate as evaluate_module
    import src.predict as predict_module
    import src.train as train_module

    expected = (PROJECT_DIR / "models").resolve()
    assert MODEL_DIR.is_absolute()
    assert MODEL_DIR.resolve() == expected
    assert predict_module.MODEL_DIR == expected
    assert train_module.MODEL_DIR == expected
    assert evaluate_module.MODEL_DIR == expected
    assert app.MODEL_DIR == expected

    predict_source = Path(predict_module.__file__).read_text(encoding="utf-8")
    assert "from src.train" not in predict_source
    assert "import src.train" not in predict_source

    monkeypatch.chdir(tmp_path)
    category_model, priority_model = load_models()
    assert len(category_model.classes_) > 0
    assert len(priority_model.classes_) > 0


def test_evaluate_split_supports_validation_and_test_and_rejects_invalid():
    training = pd.DataFrame(
        {
            "category_text": ["login issue", "password reset", "printer jam", "broken printer"],
            "priority_text": ["urgent login", "critical reset", "routine jam", "minor printer"],
            "category": ["Access", "Access", "Printer", "Printer"],
            "priority": ["High", "High", "Low", "Low"],
        }
    )
    validation = training.iloc[[0, 2]].copy()
    test = training.iloc[[1, 3]].copy()
    category_model = _synthetic_model(training["category_text"], training["category"])
    priority_model = _synthetic_model(training["priority_text"], training["priority"])

    splits = {"train": training, "validation": validation, "test": test}
    for split_name in ("validation", "test"):
        results = evaluate_split(splits, category_model, priority_model, split_name)
        assert set(results.keys()) == {"category", "priority"}
        assert "model" in results["category"]
        assert "majority_baseline" in results["priority"]

    with pytest.raises(ValueError, match="validation"):
        evaluate_split(splits, category_model, priority_model, "train")
    with pytest.raises(ValueError, match="validation"):
        evaluate_split(splits, category_model, priority_model, "invalid")


def test_evaluation_formatters_produce_readable_tables():
    results = evaluate_model_and_baseline(
        actual=["High", "High", "Low"],
        predicted=["High", "Low", "Low"],
        training_labels=["High", "High", "Low"],
        labels=["High", "Low"],
    )
    report_text = format_classification_report(
        results["model"]["classification_report"], results["model"]["labels"]
    )
    matrix_text = format_confusion_matrix(
        results["model"]["confusion_matrix"], results["model"]["labels"]
    )

    assert "Precision" in report_text
    assert "macro avg" in report_text
    assert "weighted avg" in report_text
    assert "{" not in report_text
    assert "High" in matrix_text
    assert "Low" in matrix_text


def test_evaluation_reports_metrics_and_majority_baseline():
    results = evaluate_model_and_baseline(
        actual=["High", "High", "Low"],
        predicted=["High", "Low", "Low"],
        training_labels=["High", "High", "Low"],
        labels=["High", "Low"],
    )

    assert results["model"]["accuracy"] == pytest.approx(2 / 3)
    assert results["model"]["macro_f1"] == pytest.approx(2 / 3)
    assert results["model"]["weighted_f1"] == pytest.approx(2 / 3)
    assert results["model"]["confusion_matrix"] == [[1, 1], [0, 1]]
    assert results["majority_class"] == "High"
    assert results["majority_baseline"]["accuracy"] == pytest.approx(2 / 3)
