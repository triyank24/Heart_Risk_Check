"""
Model service layer for HeartCheck AI.

In Phase 1 (before data/heart.csv is uploaded and models are trained), all
model-dependent calls raise ModelNotTrainedError so endpoints return HTTP 503
with {"error": "model_not_trained", "message": "..."}.

Phase 2 will replace these checks with real joblib model inference,
SHAP/LIME explanations, and evaluation metrics from models/.
"""

from typing import Any, Dict

from backend.config import MODEL_ARTIFACTS


class ModelNotTrainedError(Exception):
    """Raised when required trained model artifacts do not exist yet."""

    def __init__(
        self,
        message: str = (
            "The model isn't trained yet. Please upload data/heart.csv and run "
            "the Phase 2 training pipeline first."
        ),
    ):
        super().__init__(message)
        self.message = message


def are_models_trained() -> bool:
    """Check whether all Phase 2 trained model artifacts exist on disk."""
    return all(path.is_file() for path in MODEL_ARTIFACTS.values())


def _require_trained_models() -> None:
    """Raise ModelNotTrainedError if any trained artifact is missing."""
    if not are_models_trained():
        raise ModelNotTrainedError()


def predict_risk(validated_input: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate heart disease risk for validated inputs (implemented in Phase 2)."""
    _require_trained_models()
    raise NotImplementedError("Phase 2 inference is not implemented yet.")


def explain_prediction(validated_input: Dict[str, Any]) -> Dict[str, Any]:
    """Compute SHAP and LIME local explanations (implemented in Phase 2)."""
    _require_trained_models()
    raise NotImplementedError("Phase 2 SHAP/LIME explanation is not implemented yet.")


def get_metrics() -> Dict[str, Any]:
    """Return real evaluation metrics, confusion matrices, and ROC curves (Phase 2)."""
    _require_trained_models()
    raise NotImplementedError("Phase 2 metrics loading is not implemented yet.")


def get_global_shap() -> Dict[str, Any]:
    """Return global mean |SHAP| feature importance for both models (Phase 2)."""
    _require_trained_models()
    raise NotImplementedError("Phase 2 global SHAP loading is not implemented yet.")
