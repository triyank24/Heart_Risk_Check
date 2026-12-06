"""
Model service layer for HeartCheck AI (Phase 2).

Loads the trained Logistic Regression and Decision Tree models, preprocessors,
metrics.json, global SHAP importances, and runtime SHAP/LIME explainers from
models/. If any required artifact is missing, raises ModelNotTrainedError so
the API returns HTTP 503 with {"error": "model_not_trained", "message": "..."}.

Privacy note: User inputs are processed in memory only and never logged or saved.
"""

import json
from typing import Any, Dict

import joblib

from backend.config import MODEL_ARTIFACTS, MODELS_DIR
from ml.explain import RuntimeExplainerService
from ml.preprocess import api_input_to_dataframe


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


_cached_bundle: Dict[str, Any] | None = None


def are_models_trained() -> bool:
    """Check whether all Phase 2 trained model artifacts exist on disk."""
    return all(path.is_file() for path in MODEL_ARTIFACTS.values())


def _get_loaded_bundle() -> Dict[str, Any]:
    """Lazily load and cache models, preprocessors, and runtime SHAP/LIME explainers."""
    global _cached_bundle
    if not are_models_trained():
        _cached_bundle = None
        raise ModelNotTrainedError()

    if _cached_bundle is None:
        preprocessor_bundle = joblib.load(MODEL_ARTIFACTS["preprocessor"])
        lr_model = joblib.load(MODEL_ARTIFACTS["logistic_regression"])
        dt_model = joblib.load(MODEL_ARTIFACTS["decision_tree"])
        explainer_service = RuntimeExplainerService(MODELS_DIR)

        with open(MODEL_ARTIFACTS["metrics"], "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        with open(MODEL_ARTIFACTS["shap_global"], "r", encoding="utf-8") as f:
            shap_global_data = json.load(f)

        _cached_bundle = {
            "lr_model": lr_model,
            "dt_model": dt_model,
            "lr_preprocessor": preprocessor_bundle["lr_preprocessor"],
            "tree_preprocessor": preprocessor_bundle["tree_preprocessor"],
            "explainer_service": explainer_service,
            "metrics": metrics_data,
            "shap_global": shap_global_data,
        }

    return _cached_bundle


def _resolve_model_key(requested_model: str, bundle: Dict[str, Any]) -> str:
    """Select the preferable model automatically when 'auto' is requested."""
    if requested_model == "auto":
        return bundle["metrics"].get("default_model", "decision_tree")
    return requested_model


def predict_risk(validated_input: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate heart disease risk using the requested (or preferable auto) model."""
    bundle = _get_loaded_bundle()
    model_key = _resolve_model_key(validated_input["model"], bundle)

    df_raw = api_input_to_dataframe(validated_input)
    if model_key == "logistic_regression":
        X_t = bundle["lr_preprocessor"].transform(df_raw)
        model = bundle["lr_model"]
    else:
        X_t = bundle["tree_preprocessor"].transform(df_raw)
        model = bundle["dt_model"]

    prob_disease = float(model.predict_proba(X_t)[0, 1])
    pred_class = int(model.predict(X_t)[0])
    label = "Higher Risk" if pred_class == 1 else "Lower Risk"

    return {
        "label": label,
        "probability": round(prob_disease, 4),
        "model": model_key,
        "auto_selected": validated_input["model"] == "auto",
    }


def explain_prediction(validated_input: Dict[str, Any]) -> Dict[str, Any]:
    """Compute real local SHAP and LIME explanations for validated inputs."""
    bundle = _get_loaded_bundle()
    resolved_key = _resolve_model_key(validated_input["model"], bundle)
    resolved_input = {**validated_input, "model": resolved_key}
    return bundle["explainer_service"].explain_instance(resolved_input)


def get_metrics() -> Dict[str, Any]:
    """Return real evaluation metrics, confusion matrices, and ROC curves."""
    bundle = _get_loaded_bundle()
    return bundle["metrics"]


def get_global_shap() -> Dict[str, Any]:
    """Return global mean |SHAP| feature importance for both models."""
    bundle = _get_loaded_bundle()
    return bundle["shap_global"]
