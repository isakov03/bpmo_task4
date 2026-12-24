from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.datasets import fetch_openml

TARGET_COLUMN = "target"
POSITIVE_CLASS = "good"


def load_credit_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.Series, list, list]:
    dataset = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
        parser="auto",
        data_home=str(data_dir),
    )
    features = dataset.data.copy()
    target = dataset.target.astype(str).copy()

    unexpected_classes = set(target.unique()) - {POSITIVE_CLASS, "bad"}
    if unexpected_classes:
        raise ValueError(f"Unexpected target classes: {sorted(unexpected_classes)}")

    categorical_columns = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numerical_columns = [
        column for column in features.columns if column not in categorical_columns
    ]

    for column in categorical_columns:
        features[column] = features[column].astype(str)
    for column in numerical_columns:
        features[column] = pd.to_numeric(features[column])

    target.name = TARGET_COLUMN
    return features, target, categorical_columns, numerical_columns
