"""CLI runner for ROADGUARD A27 Accident Risk Evaluation and Calibration."""

import json
import logging

from backend.app.ml.accident_risk import run_a27_risk_evaluation

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_a27_risk_evaluation()
    print(json.dumps(out["summary"]["comparison_table"], indent=2))
    print(json.dumps(out["summary"]["highlights"], indent=2))
