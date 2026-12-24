from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def extract_sex(features: pd.DataFrame) -> pd.Series:
    if "personal_status" not in features:
        raise ValueError("The dataset must contain personal_status to derive sex")
    extracted = features["personal_status"].astype(str).str.extract(
        r"^(male|female)", expand=False
    )
    if extracted.isna().any():
        unknown = features.loc[extracted.isna(), "personal_status"].unique().tolist()
        raise ValueError(f"Cannot derive sex from personal_status values: {unknown}")
    extracted.name = "sex"
    return extracted


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _range_difference(values: pd.Series) -> float:
    return float(values.max() - values.min())


def fairness_metrics(
    target: pd.Series, predictions: np.ndarray, features: pd.DataFrame
) -> Dict[str, object]:
    sex = extract_sex(features)
    binary_target = (target == "good").astype(int).to_numpy()
    predictions = np.asarray(predictions).reshape(-1).astype(int)

    rows = []
    for group in sorted(sex.unique()):
        mask = sex.to_numpy() == group
        group_target = binary_target[mask]
        group_predictions = predictions[mask]
        true_positive = int(
            np.sum((group_target == 1) & (group_predictions == 1))
        )
        false_positive = int(
            np.sum((group_target == 0) & (group_predictions == 1))
        )
        false_negative = int(
            np.sum((group_target == 1) & (group_predictions == 0))
        )
        true_negative = int(
            np.sum((group_target == 0) & (group_predictions == 0))
        )

        rows.append(
            {
                "sex": str(group),
                "support": int(mask.sum()),
                "positive_support": int(group_target.sum()),
                "f1": float(
                    f1_score(group_target, group_predictions, zero_division=0)
                ),
                "precision": float(
                    precision_score(
                        group_target, group_predictions, zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(group_target, group_predictions, zero_division=0)
                ),
                "selection_rate": float(group_predictions.mean()),
                "tpr": _ratio(true_positive, true_positive + false_negative),
                "fpr": _ratio(false_positive, false_positive + true_negative),
            }
        )

    groups = pd.DataFrame(rows).set_index("sex")
    selection_rates = groups["selection_rate"]
    tpr_values = groups["tpr"].dropna()
    fpr_values = groups["fpr"].dropna()
    tpr_difference = _range_difference(tpr_values) if len(tpr_values) > 1 else None
    fpr_difference = _range_difference(fpr_values) if len(fpr_values) > 1 else None
    odds_components = [value for value in [tpr_difference, fpr_difference] if value is not None]

    differences = {
        "definition": "max(group metric) - min(group metric)",
        "f1_difference": _range_difference(groups["f1"]),
        "demographic_parity_difference": _range_difference(selection_rates),
        "demographic_parity_ratio": _ratio(
            float(selection_rates.min()), float(selection_rates.max())
        ),
        "equal_opportunity_difference": tpr_difference,
        "fpr_difference": fpr_difference,
        "equalized_odds_difference": max(odds_components) if odds_components else None,
    }
    return {"groups": rows, "differences": differences}


def flatten_fairness(results: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for dataset_name, result in results.items():
        for group in result["groups"]:
            rows.append({"dataset": dataset_name, **group})
    return pd.DataFrame(rows)
