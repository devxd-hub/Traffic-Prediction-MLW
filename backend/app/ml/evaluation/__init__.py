"""Unified ML Evaluation Framework package for ROADGUARD (scikit-learn backed)."""

from .metrics import (
    compare_evaluation_records,
    evaluate_anomaly_synthetic_or_labeled,
    evaluate_anomaly_unsupervised,
    evaluate_calibration,
    evaluate_classification,
    evaluate_multi_horizon_regression,
    evaluate_regression,
    evaluate_threshold_sweep,
)
from .reporting import (
    plot_actual_vs_predicted,
    plot_anomaly_score_distribution,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_pr_curve,
    plot_residual_distribution,
    plot_roc_curve,
    serialize_evaluation_reports,
)
from .schemas import (
    DEFAULT_EVALUATION_REPORTS_DIR,
    EVALUATION_FRAMEWORK_VERSION,
    VALID_EVALUATION_TASKS,
    EvaluationError,
    EvaluationRecord,
    EvaluationValidationError,
    UnsupportedEvaluationError,
)

__all__ = [
    "EVALUATION_FRAMEWORK_VERSION",
    "DEFAULT_EVALUATION_REPORTS_DIR",
    "VALID_EVALUATION_TASKS",
    "EvaluationError",
    "EvaluationValidationError",
    "UnsupportedEvaluationError",
    "EvaluationRecord",
    "evaluate_regression",
    "evaluate_multi_horizon_regression",
    "evaluate_classification",
    "evaluate_calibration",
    "evaluate_threshold_sweep",
    "evaluate_anomaly_unsupervised",
    "evaluate_anomaly_synthetic_or_labeled",
    "compare_evaluation_records",
    "serialize_evaluation_reports",
    "plot_actual_vs_predicted",
    "plot_residual_distribution",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_pr_curve",
    "plot_calibration_curve",
    "plot_anomaly_score_distribution",
]
