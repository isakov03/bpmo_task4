from typing import Tuple

import numpy as np
import pandas as pd

from .data import POSITIVE_CLASS


def simulate_drift(
    features: pd.DataFrame,
    target: pd.Series,
    age_shift: float = 5.0,
    positive_share: float = 0.5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    if "age" not in features:
        raise ValueError("The dataset must contain an age column")
    if not 0 < positive_share < 1:
        raise ValueError("positive_share must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    positive_indices = target[target == POSITIVE_CLASS].index.to_numpy()
    negative_indices = target[target != POSITIVE_CLASS].index.to_numpy()

    positive_count = int(np.floor(len(target) * positive_share))
    negative_count = int(np.floor(len(target) * (1 - positive_share)))
    scale = min(
        1.0,
        len(positive_indices) / positive_count,
        len(negative_indices) / negative_count,
    )
    positive_count = int(np.floor(positive_count * scale))
    negative_count = int(np.floor(negative_count * scale))

    selected_positive = rng.choice(
        positive_indices, size=positive_count, replace=False
    )
    selected_negative = rng.choice(
        negative_indices, size=negative_count, replace=False
    )
    selected_indices = np.concatenate([selected_positive, selected_negative])
    selected_indices = rng.permutation(selected_indices)

    current_features = features.loc[selected_indices].copy()
    current_target = target.loc[selected_indices].copy()
    current_features["age"] = current_features["age"] + age_shift
    return current_features, current_target


def drift_summary(
    reference_features: pd.DataFrame,
    reference_target: pd.Series,
    current_features: pd.DataFrame,
    current_target: pd.Series,
) -> dict:
    def target_distribution(target: pd.Series) -> dict:
        return {
            str(key): float(value)
            for key, value in target.value_counts(normalize=True).sort_index().items()
        }

    return {
        "reference_size": int(len(reference_features)),
        "current_size": int(len(current_features)),
        "age": {
            "reference_mean": float(reference_features["age"].mean()),
            "current_mean": float(current_features["age"].mean()),
            "reference_median": float(reference_features["age"].median()),
            "current_median": float(current_features["age"].median()),
        },
        "reference_target_distribution": target_distribution(reference_target),
        "current_target_distribution": target_distribution(current_target),
    }
