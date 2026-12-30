"""Load and prepare the official ticket dataset splits."""

from typing import Dict, Iterable, Optional

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "shreyabatra6/it-ticket-triage"
SPLIT_NAMES = ("train", "validation", "test")


def prepare_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with combined category text and body-only priority text."""
    prepared = dataframe.copy()
    subject = prepared["subject"].fillna("").astype(str)
    body = prepared["body"].fillna("").astype(str)

    prepared["category_text"] = (subject + " " + body).str.strip()
    prepared["priority_text"] = body.str.strip()
    return prepared


def load_splits(
    dataset_name: str = DATASET_NAME,
    split_names: Optional[Iterable[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load selected official Hugging Face splits without combining or reshuffling."""
    if split_names is None:
        requested = SPLIT_NAMES
    else:
        requested = tuple(dict.fromkeys(split_names))
        if not requested:
            raise ValueError("split_names must contain at least one split name.")
        invalid = [name for name in requested if name not in SPLIT_NAMES]
        if invalid:
            raise ValueError(
                "Invalid split name(s): {}. Expected a subset of {}.".format(
                    ", ".join(invalid), ", ".join(SPLIT_NAMES)
                )
            )

    return {
        split_name: prepare_dataframe(
            load_dataset(dataset_name, split=split_name).to_pandas()
        )
        for split_name in requested
    }
