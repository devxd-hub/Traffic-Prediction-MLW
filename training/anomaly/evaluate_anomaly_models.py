"""CLI runner for ROADGUARD A31 Traffic Anomaly Evaluation."""

import json
import logging

from backend.app.ml.anomaly import run_a31_anomaly_evaluation

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_a31_anomaly_evaluation()
    print(json.dumps(out["summary"]["comparison_table"], indent=2))
    print(json.dumps(out["summary"]["selection_decision"], indent=2))
