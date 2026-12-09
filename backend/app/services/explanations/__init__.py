"""SHAP Model Explanation Persistence & Query Service (C15)."""

from .service import query_explanations, save_explanation

__all__ = ["query_explanations", "save_explanation"]
