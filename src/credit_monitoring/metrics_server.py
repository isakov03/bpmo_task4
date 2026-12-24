import argparse
import json
import signal
import threading
from datetime import datetime
from pathlib import Path

from prometheus_client import Gauge, start_http_server

F1 = Gauge(
    "credit_model_f1",
    "F1 score for the positive class 'good'.",
    ["dataset"],
)
F1_DROP = Gauge(
    "credit_model_f1_drop",
    "Reference F1 minus current F1; positive values indicate degradation.",
)
LAST_EVALUATION = Gauge(
    "credit_model_last_evaluation_timestamp_seconds",
    "Unix timestamp of the latest model evaluation.",
)


class MetricsReloader:
    def __init__(self, path: Path):
        self.path = path
        self.modified_at = None
        self.reload()

    def reload(self) -> None:
        modified_at = self.path.stat().st_mtime_ns
        if modified_at == self.modified_at:
            return
        results = json.loads(self.path.read_text(encoding="utf-8"))
        reference_f1 = float(results["reference"]["f1"])
        current_f1 = float(results["current"]["f1"])
        F1.labels(dataset="reference").set(reference_f1)
        F1.labels(dataset="current").set(current_f1)
        F1_DROP.set(reference_f1 - current_f1)
        generated_at = datetime.fromisoformat(results["generated_at"])
        LAST_EVALUATION.set(generated_at.timestamp())
        self.modified_at = modified_at
        print(
            f"Loaded metrics: reference F1={reference_f1:.4f}, "
            f"current F1={current_f1:.4f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expose model F1 to Prometheus.")
    parser.add_argument(
        "--metrics-file", type=Path, default=Path("artifacts/metrics.json")
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload-interval", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reloader = MetricsReloader(args.metrics_file)
    start_http_server(args.port, addr=args.host)
    print(
        f"Prometheus metrics: http://127.0.0.1:{args.port}/metrics",
        flush=True,
    )

    stop = threading.Event()

    def request_stop(signum, frame) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    while not stop.wait(args.reload_interval):
        reloader.reload()


if __name__ == "__main__":
    main()
