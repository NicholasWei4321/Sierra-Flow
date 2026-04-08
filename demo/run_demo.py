from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Sierra Flow demo pipeline.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_pipeline(args.config)
    print("Pipeline finished.")
    print(f"Config: {artifacts['config']}")
    print(f"Modeling dataset: {artifacts['modeling_dataset']}")
    for horizon, result in artifacts["results"].items():
        print(f"Horizon {horizon} weeks:")
        print(f"  metrics: {result['tables']['overall_metrics']}")
        print(f"  figures: {result['figures']['test_timeseries']}")


if __name__ == "__main__":
    main()
