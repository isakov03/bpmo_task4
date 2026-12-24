import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import POSITIVE_CLASS, load_credit_data
from .drift import drift_summary, simulate_drift
from .fairness import fairness_metrics, flatten_fairness
from .modeling import evaluate_model, predict_labels, save_model, train_model
from .reporting import build_evidently_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CatBoost and evaluate data drift, fairness and F1."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--age-shift", type=float, default=5.0)
    parser.add_argument("--positive-share", type=float, default=0.5)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main() -> None:
    args = parse_args()
    artifacts_dir = args.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    features, target, categorical_columns, numerical_columns = load_credit_data(
        args.data_dir
    )
    train_features, reference_features, train_target, reference_target = (
        train_test_split(
            features,
            target,
            test_size=0.3,
            random_state=args.random_state,
            stratify=target,
        )
    )
    current_features, current_target = simulate_drift(
        reference_features,
        reference_target,
        age_shift=args.age_shift,
        positive_share=args.positive_share,
        random_state=args.random_state,
    )

    model = train_model(
        train_features,
        train_target,
        categorical_columns,
        random_state=args.random_state,
    )
    save_model(
        model,
        artifacts_dir / "model.cbm",
        categorical_columns,
        features.columns.tolist(),
    )

    reference_metrics = evaluate_model(model, reference_features, reference_target)
    current_metrics = evaluate_model(model, current_features, current_target)
    reference_predictions = predict_labels(model, reference_features)
    current_predictions = predict_labels(model, current_features)

    fairness = {
        "reference": fairness_metrics(
            reference_target, reference_predictions, reference_features
        ),
        "current": fairness_metrics(
            current_target, current_predictions, current_features
        ),
    }
    flatten_fairness(fairness).to_csv(
        artifacts_dir / "fairness.csv", index=False
    )

    for name, dataset_features, dataset_target, predictions in [
        (
            "reference",
            reference_features,
            reference_target,
            reference_predictions,
        ),
        ("current", current_features, current_target, current_predictions),
    ]:
        output = dataset_features.copy()
        output["target"] = dataset_target
        output["prediction"] = predictions
        output.to_csv(artifacts_dir / f"{name}_predictions.csv", index=False)

    evidently_summary = build_evidently_report(
        reference_features,
        reference_target,
        reference_predictions,
        current_features,
        current_target,
        current_predictions,
        categorical_columns,
        numerical_columns,
        artifacts_dir,
    )

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "positive_class": POSITIVE_CLASS,
        "positive_class_encoding": 1,
        "random_state": args.random_state,
        "drift_simulation": {
            "age_shift": args.age_shift,
            "requested_positive_share": args.positive_share,
        },
        "reference": reference_metrics,
        "current": current_metrics,
        "drift": drift_summary(
            reference_features,
            reference_target,
            current_features,
            current_target,
        ),
        "fairness": fairness,
        "evidently": evidently_summary,
    }
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )

    print(f"Artifacts: {artifacts_dir.resolve()}")
    print(f"Reference F1: {reference_metrics['f1']:.4f}")
    print(f"Current F1:   {current_metrics['f1']:.4f}")
    print(
        "Age mean:     "
        f"{results['drift']['age']['reference_mean']:.2f} -> "
        f"{results['drift']['age']['current_mean']:.2f}"
    )
    print(
        "Good share:   "
        f"{results['drift']['reference_target_distribution']['good']:.2%} -> "
        f"{results['drift']['current_target_distribution']['good']:.2%}"
    )
    print(f"Evidently report: {artifacts_dir / 'evidently_report.html'}")


if __name__ == "__main__":
    main()
