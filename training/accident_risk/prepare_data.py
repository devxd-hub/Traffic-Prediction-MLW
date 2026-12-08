"""Standalone CLI entrypoint for A25 Accident Risk Training Data Preparation."""

import json
import logging

from backend.app.ml.accident_risk import run_accident_risk_data_preparation

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    output = run_accident_risk_data_preparation()
    print(json.dumps(output["summary"], indent=2))
