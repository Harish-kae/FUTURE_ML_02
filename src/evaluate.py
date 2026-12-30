"""Metrics and reporting for validation or final test evaluation."""

import argparse
from collections import Counter
from typing import Any, Dict, Iterable, Optional

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.paths import MODEL_DIR


def evaluate_predictions(
    actual: Iterable[str],
    predicted: Iterable[str],
    labels: Optional[list] = None,
) -> Dict[str, Any]:
    """Calculate common classification metrics and per-class diagnostics."""
    actual_values = list(actual)
    predicted_values = list(predicted)
    if labels is None:
        labels = sorted(set(actual_values) | set(predicted_values))

    return {
        "accuracy": float(accuracy_score(actual_values, predicted_values)),
        "macro_f1": float(
            f1_score(
                actual_values,
                predicted_values,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual_values,
                predicted_values,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "classification_report": classification_report(
            actual_values,
            predicted_values,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual_values, predicted_values, labels=labels
        ).tolist(),
        "labels": list(labels),
    }


def evaluate_model_and_baseline(
    actual: Iterable[str],
    predicted: Iterable[str],
    training_labels: Iterable[str],
    labels: Optional[list] = None,
) -> Dict[str, Any]:
    """Compare model metrics with a baseline that always picks the training majority."""
    actual_values = list(actual)
    training_values = list(training_labels)
    if not training_values:
        raise ValueError("Training labels are required for a majority-class baseline.")

    majority_label = Counter(training_values).most_common(1)[0][0]
    baseline_predictions = [majority_label] * len(actual_values)
    return {
        "model": evaluate_predictions(actual_values, predicted, labels),
        "majority_class": majority_label,
        "majority_baseline": evaluate_predictions(
            actual_values, baseline_predictions, labels
        ),
    }


def evaluate_split(
    splits: Dict[str, Any], category_model: Any, priority_model: Any, split_name: str
) -> Dict[str, Any]:
    """Evaluate both models on one named split; training data defines the baseline."""
    if split_name not in ("validation", "test"):
        raise ValueError("split_name must be 'validation' or 'test'.")

    training = splits["train"]
    evaluation = splits[split_name]
    results = {}

    for task, text_column, target_column, model in (
        ("category", "category_text", "category", category_model),
        ("priority", "priority_text", "priority", priority_model),
    ):
        labels = sorted(training[target_column].unique().tolist())
        predictions = model.predict(evaluation[text_column])
        results[task] = evaluate_model_and_baseline(
            evaluation[target_column].tolist(),
            predictions,
            training[target_column].tolist(),
            labels,
        )

    return results


def format_classification_report(
    report: Dict[str, Any], labels: Optional[list] = None
) -> str:
    """Format a sklearn classification_report dict as a readable aligned table."""
    if labels is None:
        ordered_labels = [
            key
            for key in report.keys()
            if key not in ("accuracy", "macro avg", "weighted avg")
        ]
    else:
        ordered_labels = [str(label) for label in labels if str(label) in report]

    label_width = max(
        [len(label) for label in ordered_labels] + [len("weighted avg"), len("Label")]
    )
    header = (
        f"{'Label':<{label_width}}  {'Precision':>9}  {'Recall':>9}  "
        f"{'F1-Score':>9}  {'Support':>8}"
    )
    separator = "-" * len(header)
    lines = [header, separator]

    for label in ordered_labels:
        row = report[label]
        lines.append(
            f"{label:<{label_width}}  {row['precision']:>9.4f}  {row['recall']:>9.4f}  "
            f"{row['f1-score']:>9.4f}  {int(round(row['support'])):>8}"
        )

    lines.append(separator)
    total_support = int(
        round(report.get("weighted avg", report.get("macro avg", {})).get("support", 0))
    )
    if "accuracy" in report:
        lines.append(
            f"{'accuracy':<{label_width}}  {'':>9}  {'':>9}  "
            f"{report['accuracy']:>9.4f}  {total_support:>8}"
        )
    for summary_key in ("macro avg", "weighted avg"):
        if summary_key in report:
            row = report[summary_key]
            lines.append(
                f"{summary_key:<{label_width}}  {row['precision']:>9.4f}  "
                f"{row['recall']:>9.4f}  {row['f1-score']:>9.4f}  "
                f"{int(round(row['support'])):>8}"
            )
    return "\n".join(lines)


def format_confusion_matrix(matrix: list, labels: list) -> str:
    """Format a confusion matrix with row and column labels."""
    label_names = [str(label) for label in labels]
    row_width = max([len(name) for name in label_names] + [5])
    col_widths = [max(len(name), 5) for name in label_names]
    header = (
        f"{'':<{row_width}}  "
        + "  ".join(f"{name:>{width}}" for name, width in zip(label_names, col_widths))
    )
    lines = [header]
    for name, row in zip(label_names, matrix):
        cells = "  ".join(
            f"{value:>{width}}" for value, width in zip(row, col_widths)
        )
        lines.append(f"{name:<{row_width}}  {cells}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved ticket models. Use test only for final evaluation."
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Use validation during development; reserve test for the final evaluation.",
    )
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    args = parser.parse_args()

    from src.data import load_splits
    from src.predict import load_models

    splits = load_splits(split_names=("train", args.split))
    category_model, priority_model = load_models(args.model_dir)
    results = evaluate_split(splits, category_model, priority_model, args.split)
    print(f"{args.split.upper()} EVALUATION")

    for task, task_results in results.items():
        print(f"\n{task.upper()} (majority class: {task_results['majority_class']})")
        for name in ("model", "majority_baseline"):
            metrics = task_results[name]
            print(f"\n{name.replace('_', ' ').title()}:")
            print(
                "Accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f} | "
                "Weighted F1: {weighted_f1:.4f}".format(**metrics)
            )
            print("Classification report:")
            print(
                format_classification_report(
                    metrics["classification_report"], metrics["labels"]
                )
            )
            print("Confusion matrix (rows = actual, columns = predicted):")
            print(
                format_confusion_matrix(
                    metrics["confusion_matrix"], metrics["labels"]
                )
            )


if __name__ == "__main__":
    main()
