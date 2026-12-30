"""Streamlit interface for ticket classification and dataset analytics."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.data import DATASET_NAME, load_splits
from src.paths import MODEL_DIR
from src.predict import load_models, predict_ticket


METADATA_PATH = MODEL_DIR / "model_metadata.json"


st.set_page_config(
    page_title="Ticket Triage",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 1rem;
        border-radius: 0.75rem;
    }
    div.stButton > button[kind="primary"] {
        border-radius: 0.55rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_metric_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def validate_metadata(
    metadata: Any,
    category_model: Any = None,
    priority_model: Any = None,
) -> List[str]:
    """Return human-readable warnings for malformed or mismatched metadata."""
    warnings: List[str] = []
    if not isinstance(metadata, dict):
        return ["Model metadata must be a JSON object."]

    for section_name in ("validation_metrics", "model_configuration"):
        if section_name in metadata and not isinstance(metadata[section_name], dict):
            warnings.append(f"Metadata field '{section_name}' is not an object.")

    validation_metrics = _as_dict(metadata.get("validation_metrics"))
    for task, model in (
        ("category", category_model),
        ("priority", priority_model),
    ):
        if task not in validation_metrics:
            continue
        task_metrics = validation_metrics[task]
        if not isinstance(task_metrics, dict):
            warnings.append(f"Metadata validation metrics for '{task}' are invalid.")
            continue
        model_metrics = task_metrics.get("model")
        if model_metrics is None:
            continue
        if not isinstance(model_metrics, dict):
            warnings.append(f"Metadata model metrics for '{task}' are invalid.")
            continue
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            if key not in model_metrics:
                continue
            metric_value = _as_metric_float(model_metrics[key])
            if metric_value is None or not 0.0 <= metric_value <= 1.0:
                warnings.append(
                    f"Metadata metric '{task}.{key}' is not a valid score between 0 and 1."
                )
        if model is not None and "labels" in model_metrics:
            metadata_labels = model_metrics["labels"]
            model_classes = getattr(model, "classes_", None)
            if not isinstance(metadata_labels, (list, tuple)):
                warnings.append(f"Metadata label list for '{task}' is invalid.")
            elif model_classes is not None:
                expected = {str(label) for label in metadata_labels}
                actual = {str(label) for label in model_classes}
                if expected != actual:
                    warnings.append(
                        f"Metadata labels for '{task}' do not match the loaded model classes. "
                        "Saved metrics may be out of date."
                    )

    configuration = _as_dict(metadata.get("model_configuration"))
    for subsection in ("vectorizer", "classifier"):
        if subsection in configuration and not isinstance(configuration[subsection], dict):
            warnings.append(
                f"Metadata configuration field '{subsection}' is not an object."
            )

    return warnings


@st.cache_data(show_spinner=False)
def load_metadata() -> Dict[str, Any]:
    """Read the training metadata saved alongside the fitted pipelines."""
    with METADATA_PATH.open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource(show_spinner=False)
def load_saved_models() -> Tuple[Any, Any]:
    """Cache model objects between Streamlit reruns."""
    return load_models(MODEL_DIR)


@st.cache_data(show_spinner="Loading the official training split...")
def load_training_rows() -> pd.DataFrame:
    """Return labels from the official training split for dataset analytics."""
    splits = load_splits(split_names=("train",))
    return splits["train"][["category", "priority"]].copy()


def _format_ngram_description(ngram_range: Any) -> str:
    if ngram_range in ([1, 2], (1, 2)):
        return "unigrams/bigrams"
    if isinstance(ngram_range, (list, tuple)) and len(ngram_range) == 2:
        return f"{ngram_range[0]}-{ngram_range[1]}-grams"
    return "n-grams"


def show_validation_metrics(metadata: Dict[str, Any]) -> None:
    metrics = _as_dict(metadata.get("validation_metrics"))
    category_task = _as_dict(metrics.get("category"))
    priority_task = _as_dict(metrics.get("priority"))
    category = _as_dict(category_task.get("model"))
    priority = _as_dict(priority_task.get("model"))

    st.subheader("Validation performance")
    columns = st.columns(2)
    for column, title, values, task_data in (
        (columns[0], "Category", category, category_task),
        (columns[1], "Priority", priority, priority_task),
    ):
        with column:
            st.markdown(f"**{title} classification**")
            metric_columns = st.columns(3)
            for metric_column, label, key in zip(
                metric_columns,
                ("Accuracy", "Macro F1", "Weighted F1"),
                ("accuracy", "macro_f1", "weighted_f1"),
            ):
                value = _as_metric_float(values.get(key))
                is_valid = value is not None and 0.0 <= value <= 1.0
                metric_column.metric(
                    label, f"{value:.1%}" if is_valid else "Unavailable"
                )
            baseline = _as_dict(task_data.get("majority_baseline"))
            majority_class = task_data.get("majority_class")
            baseline_acc = _as_metric_float(baseline.get("accuracy"))
            baseline_macro = _as_metric_float(baseline.get("macro_f1"))
            if (
                majority_class is not None
                and baseline_acc is not None
                and baseline_macro is not None
            ):
                st.caption(
                    f"Majority-class baseline (`{majority_class}`): "
                    f"{baseline_acc:.1%} accuracy, {baseline_macro:.1%} macro F1"
                )


def show_prediction(result: Dict[str, Any]) -> None:
    category_probabilities = result.get("category_probabilities")
    priority_probabilities = result.get("priority_probabilities")
    category_label = result.get("category")
    priority_label = result.get("priority")

    category_probability = (
        _as_metric_float(category_probabilities.get(category_label))
        if isinstance(category_probabilities, dict) and category_label is not None
        else None
    )
    priority_probability = (
        _as_metric_float(priority_probabilities.get(priority_label))
        if isinstance(priority_probabilities, dict) and priority_label is not None
        else None
    )

    st.subheader("Suggested triage")
    category_column, priority_column = st.columns(2)
    with category_column:
        st.metric("Predicted category", category_label if category_label is not None else "Unavailable")
        if category_probability is not None:
            st.caption(
                f"Estimated class probability (uncalibrated): {category_probability:.1%}"
            )
        else:
            st.caption("Estimated class probability unavailable.")

    with priority_column:
        if priority_label is None:
            st.metric("Predicted priority", "Unavailable")
            st.info(
                "Enter a ticket description to predict priority. "
                "The priority model uses the description only, so subject-only input "
                "cannot produce a priority prediction."
            )
        else:
            st.metric("Predicted priority", priority_label)
            if priority_probability is not None:
                st.caption(
                    f"Estimated class probability (uncalibrated): {priority_probability:.1%}"
                )
            else:
                st.caption("Estimated class probability unavailable.")

    with st.expander("View estimated class probabilities (uncalibrated)"):
        st.caption(
            "These are estimated class probabilities from a class-weighted model, "
            "not calibrated confidence scores."
        )
        category_column, priority_column = st.columns(2)
        if isinstance(category_probabilities, dict) and category_probabilities:
            category_column.markdown("**Category probabilities (uncalibrated)**")
            category_column.bar_chart(
                pd.Series(category_probabilities, name="Estimated probability").sort_values(
                    ascending=False
                )
            )
        else:
            category_column.info("Category probabilities are not available.")
        if priority_label is None:
            priority_column.info(
                "Enter a ticket description to view estimated priority probabilities."
            )
        elif isinstance(priority_probabilities, dict) and priority_probabilities:
            priority_column.markdown("**Priority probabilities (uncalibrated)**")
            priority_column.bar_chart(
                pd.Series(priority_probabilities, name="Estimated probability").sort_values(
                    ascending=False
                )
            )
        else:
            priority_column.info("Priority probabilities are not available.")


def show_analytics() -> None:
    st.subheader("Training dataset overview")
    try:
        training_rows = load_training_rows()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        st.error(f"Could not load dataset analytics: {error}")
        return

    category_counts = training_rows["category"].value_counts().sort_values(
        ascending=False
    )
    priority_counts = training_rows["priority"].value_counts().sort_values(
        ascending=False
    )
    if category_counts.empty or priority_counts.empty:
        st.warning("The training split contains no category or priority labels.")
        return

    first, second, third = st.columns(3)
    with first:
        st.metric("Training tickets", f"{len(training_rows):,}")
    with second:
        st.metric("Most common category", category_counts.index[0])
        st.caption(f"{category_counts.iloc[0]:,} training tickets")
    with third:
        st.metric("Most common priority", priority_counts.index[0])
        st.caption(f"{priority_counts.iloc[0]:,} training tickets")
    st.caption(
        f"Counts are from the official training split of `{DATASET_NAME}`. "
        "They describe the training dataset, not live ticket activity."
    )

    category_column, priority_column = st.columns(2)
    with category_column:
        st.markdown("**Tickets by category**")
        st.bar_chart(category_counts)
    with priority_column:
        st.markdown("**Tickets by priority**")
        st.bar_chart(priority_counts)

    with st.expander("View exact counts"):
        category_table, priority_table = st.columns(2)
        category_table.dataframe(
            category_counts.rename("Tickets").to_frame()
        )
        priority_table.dataframe(
            priority_counts.rename("Tickets").to_frame()
        )


def main() -> None:
    st.title("Support Ticket Triage")
    st.markdown(
        "Classify incoming IT support requests by **category** and **priority** "
        "with the trained ticket models."
    )

    metadata: Optional[Dict[str, Any]] = None
    category_model = None
    priority_model = None
    try:
        loaded_metadata = load_metadata()
        if isinstance(loaded_metadata, dict):
            metadata = loaded_metadata
        else:
            st.error("Model metadata could not be read: expected a JSON object.")
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
        st.error(f"Model metadata could not be read: {error}")
    try:
        category_model, priority_model = load_saved_models()
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Saved models could not be loaded: {error}")

    if metadata is not None:
        for warning_message in validate_metadata(
            metadata, category_model, priority_model
        ):
            st.warning(warning_message)
        configuration = _as_dict(metadata.get("model_configuration"))
        classifier = _as_dict(configuration.get("classifier"))
        vectorizer = _as_dict(configuration.get("vectorizer"))
        max_features = vectorizer.get("max_features")
        max_features_text = (
            f"{max_features:,}"
            if isinstance(max_features, int) and not isinstance(max_features, bool)
            else "Unavailable"
        )
        ngram_text = _format_ngram_description(vectorizer.get("ngram_range"))
        st.caption(
            f"Dataset: `{metadata.get('dataset', DATASET_NAME)}` · "
            f"Classifier: {classifier.get('type', 'Unavailable')} · "
            f"Features: TF-IDF ({ngram_text}, up to {max_features_text} features)"
        )
        show_validation_metrics(metadata)

    with st.sidebar:
        st.header("Model status")
        if category_model is not None and priority_model is not None:
            st.success("Both classifiers are ready.")
            category_classes = getattr(category_model, "classes_", None)
            priority_classes = getattr(priority_model, "classes_", None)
            if category_classes is not None and priority_classes is not None:
                st.caption(
                    f"Category labels: {len(category_classes)} · "
                    f"Priority labels: {len(priority_classes)}"
                )
        else:
            st.warning("Classification is unavailable until both models load.")
        st.divider()
        st.caption("Model outputs are suggestions; review priority before action.")

    classify_tab, analytics_tab, details_tab = st.tabs(
        ("Classify a ticket", "Dataset analytics", "Model details")
    )

    with classify_tab:
        st.subheader("New support ticket")
        with st.form("ticket_classification_form"):
            subject = st.text_input(
                "Subject",
                placeholder="Example: VPN connection drops after sign-in",
            )
            body = st.text_area(
                "Ticket description",
                height=170,
                placeholder="Describe the issue, what you tried, and any error message.",
            )
            submitted = st.form_submit_button(
                "Classify ticket", type="primary"
            )

        if submitted:
            st.session_state.pop("ticket_prediction", None)
            if not subject.strip() and not body.strip():
                st.warning("Enter a subject or ticket description first.")
            elif category_model is None or priority_model is None:
                st.error("Predictions are unavailable because the models did not load.")
            else:
                try:
                    st.session_state["ticket_prediction"] = predict_ticket(
                        subject, body, category_model, priority_model
                    )
                except ValueError as error:
                    st.warning(str(error))
                except (RuntimeError, TypeError, AttributeError, KeyError) as error:
                    st.error(
                        f"Could not generate a prediction from the loaded models: {error}"
                    )

        prediction = st.session_state.get("ticket_prediction")
        if prediction:
            show_prediction(prediction)

    with analytics_tab:
        show_analytics()

    with details_tab:
        st.subheader("Model configuration")
        if metadata is not None:
            configuration = _as_dict(metadata.get("model_configuration"))
            st.write(
                {
                    "Dataset": metadata.get("dataset", DATASET_NAME),
                    "Category input": configuration.get("category_input"),
                    "Priority input": configuration.get("priority_input"),
                    "Vectorizer": configuration.get("vectorizer"),
                    "Classifier": configuration.get("classifier"),
                }
            )
            st.caption(
                "Metrics shown above are from the saved validation run. "
                "The held-out test split is reserved for final evaluation."
            )
        else:
            st.info("Model configuration is unavailable without readable metadata.")


if __name__ == "__main__":
    main()
