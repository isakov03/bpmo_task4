from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import (
    ClassificationPreset,
    DataDriftPreset,
    TargetDriftPreset,
)

from .data import POSITIVE_CLASS, TARGET_COLUMN

PREDICTION_COLUMN = "prediction"


def build_evidently_report(
    reference_features: pd.DataFrame,
    reference_target: pd.Series,
    reference_predictions: np.ndarray,
    current_features: pd.DataFrame,
    current_target: pd.Series,
    current_predictions: np.ndarray,
    categorical_columns: List[str],
    numerical_columns: List[str],
    output_dir: Path,
) -> Dict[str, object]:
    reference = reference_features.copy()
    reference[TARGET_COLUMN] = reference_target
    reference[PREDICTION_COLUMN] = np.where(
        reference_predictions == 1, POSITIVE_CLASS, "bad"
    )
    current = current_features.copy()
    current[TARGET_COLUMN] = current_target
    current[PREDICTION_COLUMN] = np.where(
        current_predictions == 1, POSITIVE_CLASS, "bad"
    )

    column_mapping = ColumnMapping(
        target=TARGET_COLUMN,
        prediction=PREDICTION_COLUMN,
        pos_label=POSITIVE_CLASS,
        numerical_features=numerical_columns,
        categorical_features=categorical_columns,
    )
    report = Report(
        metrics=[
            DataDriftPreset(drift_share=0.05),
            TargetDriftPreset(),
            ClassificationPreset(),
        ]
    )
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=column_mapping,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_dir / "evidently_report.html"))
    report.save_json(str(output_dir / "evidently_report.json"))

    summary = {"metrics": []}
    for metric in report.as_dict()["metrics"]:
        result = metric.get("result", {})
        item = {"metric": metric["metric"]}
        if "share_of_drifted_columns" in result:
            item.update(
                {
                    "share_of_drifted_columns": result[
                        "share_of_drifted_columns"
                    ],
                    "drifted_columns": [
                        column
                        for column, drift in result.get(
                            "drift_by_columns", {}
                        ).items()
                        if drift.get("drift_detected")
                    ],
                }
            )
            if metric["metric"] != "DataDriftTable":
                item["dataset_drift"] = result.get("dataset_drift")
        elif "drift_by_columns" in result:
            item["drifted_columns"] = [
                column
                for column, drift in result["drift_by_columns"].items()
                if drift.get("drift_detected")
            ]
        elif "column_name" in result:
            item.update(
                {
                    "column": result["column_name"],
                    "drift_detected": result.get("drift_detected"),
                    "stattest": result.get("stattest_name"),
                    "drift_score": result.get("drift_score"),
                }
            )
        summary["metrics"].append(item)
    return summary
