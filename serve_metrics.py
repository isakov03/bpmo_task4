import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from credit_monitoring.metrics_server import main


if __name__ == "__main__":
    main()
