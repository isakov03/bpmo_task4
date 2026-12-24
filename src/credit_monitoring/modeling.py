import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    categorical_columns: List[str],
    random_state: int = 42,
) -> CatBoostClassifier:
    binary_target = (target == "good").astype(int)
    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=random_state,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(features, binary_target, cat_features=categorical_columns)
    return model


def predict_labels(model: CatBoostClassifier, features: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(features)).reshape(-1).astype(int)


def evaluate_model(
    model: CatBoostClassifier, features: pd.DataFrame, target: pd.Series
) -> Dict[str, object]:
    binary_target = (target == "good").astype(int)
    predictions = predict_labels(model, features)
    probabilities = model.predict_proba(features)[:, 1]
    matrix = confusion_matrix(binary_target, predictions, labels=[0, 1])

    return {
        "f1": float(f1_score(binary_target, predictions, zero_division=0)),
        "precision": float(
            precision_score(binary_target, predictions, zero_division=0)
        ),
        "recall": float(recall_score(binary_target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(binary_target, probabilities)),
        "accuracy": float(accuracy_score(binary_target, predictions)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "support": int(len(binary_target)),
    }


def save_model(
    model: CatBoostClassifier,
    model_path: Path,
    categorical_columns: List[str],
    feature_columns: List[str],
) -> None:
    model.save_model(str(model_path))
    metadata_path = model_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "categorical_columns": categorical_columns,
                "feature_columns": feature_columns,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
