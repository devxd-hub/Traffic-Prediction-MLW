"""Group A ML Prediction Persistence & Provenance Query Service (C14)."""

from .service import (
    ensure_model_version,
    get_prediction_with_explanations,
    query_predictions,
    save_accident_risk_prediction,
    save_traffic_forecast_prediction,
)

__all__ = [
    "ensure_model_version",
    "get_prediction_with_explanations",
    "query_predictions",
    "save_accident_risk_prediction",
    "save_traffic_forecast_prediction",
]
