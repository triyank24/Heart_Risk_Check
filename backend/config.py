"""
Central backend configuration for HeartCheck AI.

Defines artifact paths, supported models, and validation constraints for the
7 everyday input questions so validation stays consistent with the frontend.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

SUPPORTED_MODELS = ("logistic_regression", "decision_tree")

NUMERIC_FIELD_RULES = {
    "age": {
        "label": "Age",
        "min": 1,
        "max": 120,
        "integer_only": True,
        "unit": "years",
    },
    "trestbps": {
        "label": "Resting blood pressure (top number)",
        "min": 70,
        "max": 250,
        "integer_only": False,
        "unit": "mm Hg",
    },
    "chol": {
        "label": "Total cholesterol",
        "min": 100,
        "max": 600,
        "integer_only": False,
        "unit": "mg/dl",
    },
}

CATEGORICAL_FIELD_RULES = {
    "sex": {
        "label": "Biological sex",
        "allowed": ("female", "male"),
    },
    "cp": {
        "label": "Chest pain type",
        "allowed": ("typical", "atypical", "non_anginal", "asymptomatic"),
    },
    "exang": {
        "label": "Chest pain during exercise",
        "allowed": ("no", "yes"),
    },
    "fbs": {
        "label": "Fasting blood sugar above 120 mg/dl",
        "allowed": ("no", "yes"),
    },
}

MODEL_ARTIFACTS = {
    "logistic_regression": MODELS_DIR / "logistic_regression.joblib",
    "decision_tree": MODELS_DIR / "decision_tree.joblib",
    "preprocessor": MODELS_DIR / "preprocessor.joblib",
    "explainer_background": MODELS_DIR / "explainer_background.joblib",
    "metrics": MODELS_DIR / "metrics.json",
    "shap_global": MODELS_DIR / "shap_global.json",
}
