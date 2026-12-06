"""
Explainability module for HeartCheck AI (Phase 2).

Provides:
- Global mean |SHAP| feature importance across the held-out test set
  (saved to models/shap_global.json).
- Local SHAP explanations via LinearExplainer (Logistic Regression) and
  TreeExplainer (Decision Tree) for the 'disease' class (class 1).
- Local LIME explanations via LimeTabularExplainer trained on raw-scale
  training data with categorical features explicitly declared.

All outputs map back to the 7 plain-language feature names.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from ml.preprocess import (
    FEATURE_KEYS,
    PLAIN_FEATURE_NAMES,
    RANDOM_STATE,
    api_input_to_dataframe,
    format_display_values,
)

LIME_CATEGORICAL_INDICES = [1, 2, 3, 6]  # sex, cp, exang, fbs
LIME_CATEGORICAL_NAMES = {
    1: ["Female", "Male"],
    2: ["Typical angina", "Atypical chest pain", "Non-anginal pain", "Asymptomatic"],
    3: ["No", "Yes"],
    6: ["No", "Yes"],
}


def _map_transformed_col_to_feature_key(col_name: str) -> str:
    """Map a ColumnTransformer output column name back to one of the 7 feature keys."""
    # Examples: 'num__age', 'cat__cp_0', 'cat__cp_3', 'bin__sex'
    short = col_name.split("__", 1)[-1]
    if short.startswith("cp_"):
        return "cp"
    if short in FEATURE_KEYS:
        return short
    raise ValueError(f"Unexpected transformed column name: {col_name}")


def _aggregate_shap_to_7_features(
    shap_matrix: np.ndarray,
    transformed_feature_names: List[str],
) -> Dict[str, np.ndarray]:
    """Sum SHAP contributions across one-hot columns so each of the 7 questions gets one value."""
    aggregated: Dict[str, np.ndarray] = {
        key: np.zeros(shap_matrix.shape[0], dtype=float) for key in FEATURE_KEYS
    }
    for idx, col_name in enumerate(transformed_feature_names):
        key = _map_transformed_col_to_feature_key(col_name)
        aggregated[key] += shap_matrix[:, idx]
    return aggregated


def _extract_disease_shap_matrix(raw_values: Any) -> Tuple[np.ndarray, float | None]:
    """
    Normalize SHAP output across versions for binary classification so we always
    get a 2D array (n_samples, n_features) for the disease class (class 1).
    """
    arr = raw_values
    if isinstance(arr, list):
        # Legacy list format: [class_0_array, class_1_array]
        mat = np.asarray(arr[1], dtype=float)
    else:
        mat = np.asarray(arr, dtype=float)
        if mat.ndim == 3:
            # Modern shap TreeExplainer format: (n_samples, n_features, 2)
            mat = mat[:, :, 1]
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    return mat, None


def _extract_expected_value_for_disease(expected_value: Any) -> float:
    """Extract scalar baseline value for class 1 (disease)."""
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        arr = np.asarray(expected_value, dtype=float).ravel()
        return float(arr[1] if len(arr) > 1 else arr[0])
    return float(expected_value)


def _plain_contribution_sentence(
    feature_name: str,
    display_value: str,
    contribution: float,
    method_name: str,
) -> str:
    """Create a one-line plain-English description for a feature's contribution."""
    abs_val = abs(contribution)
    if abs_val < 1e-4:
        return f"{feature_name} ({display_value}) had almost no effect in this {method_name} view."
    direction = "up" if contribution > 0 else "down"
    if method_name == "SHAP":
        return (
            f"Compared with the training-data reference, this value moved the model score {direction}. "
            "This attribution does not mean that changing only this value would have the same effect."
        )
    return (
        f"In LIME's local approximation around these answers, {feature_name} moved the model score {direction}. "
        "This is a local model explanation, not a real-world cause-and-effect estimate."
    )


def compute_and_save_global_shap(
    lr_model: Any,
    dt_model: Any,
    X_train_lr: np.ndarray,
    X_test_lr: np.ndarray,
    X_test_tree: np.ndarray,
    X_train_raw_imputed: np.ndarray,
    transformed_feature_names: List[str],
    models_dir: Path,
) -> Dict[str, Any]:
    """
    Compute global mean |SHAP| across the test set for both models, save
    models/shap_global.json, and persist background data for runtime explainers.
    """
    lr_masker = shap.maskers.Independent(X_train_lr, max_samples=len(X_train_lr))
    lr_explainer = shap.LinearExplainer(lr_model, lr_masker)
    lr_raw_shap = lr_explainer.shap_values(X_test_lr)
    lr_mat, _ = _extract_disease_shap_matrix(lr_raw_shap)
    lr_agg = _aggregate_shap_to_7_features(lr_mat, transformed_feature_names)

    dt_explainer = shap.TreeExplainer(dt_model)
    dt_raw_shap = dt_explainer.shap_values(X_test_tree)
    dt_mat, _ = _extract_disease_shap_matrix(dt_raw_shap)
    dt_agg = _aggregate_shap_to_7_features(dt_mat, transformed_feature_names)

    def summarize(agg_dict: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
        rows = [
            {
                "feature_key": key,
                "feature_name": PLAIN_FEATURE_NAMES[key],
                "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
            }
            for key, vals in agg_dict.items()
        ]
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        return rows

    global_payload = {
        "models": {
            "logistic_regression": summarize(lr_agg),
            "decision_tree": summarize(dt_agg),
        }
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "shap_global.json", "w", encoding="utf-8") as f:
        json.dump(global_payload, f, indent=2)

    background_bundle = {
        "X_train_lr": X_train_lr,
        "X_train_raw_imputed": X_train_raw_imputed,
        "transformed_feature_names": transformed_feature_names,
    }
    joblib.dump(background_bundle, models_dir / "explainer_background.joblib")

    return global_payload


class RuntimeExplainerService:
    """In-memory SHAP & LIME explainer initialized from saved training artifacts."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.preprocessor_bundle = joblib.load(models_dir / "preprocessor.joblib")
        self.background_bundle = joblib.load(models_dir / "explainer_background.joblib")
        self.lr_model = joblib.load(models_dir / "logistic_regression.joblib")
        self.dt_model = joblib.load(models_dir / "decision_tree.joblib")

        self.lr_prep = self.preprocessor_bundle["lr_preprocessor"]
        self.tree_prep = self.preprocessor_bundle["tree_preprocessor"]
        self.transformed_names = self.background_bundle["transformed_feature_names"]
        self.X_train_lr = self.background_bundle["X_train_lr"]
        self.X_train_raw = self.background_bundle["X_train_raw_imputed"]

        lr_masker = shap.maskers.Independent(self.X_train_lr, max_samples=len(self.X_train_lr))
        self.lr_shap_explainer = shap.LinearExplainer(self.lr_model, lr_masker)
        self.dt_shap_explainer = shap.TreeExplainer(self.dt_model)

        self.lime_explainer = LimeTabularExplainer(
            training_data=self.X_train_raw,
            feature_names=FEATURE_KEYS,
            class_names=["Lower Risk", "Higher Risk"],
            categorical_features=LIME_CATEGORICAL_INDICES,
            categorical_names=LIME_CATEGORICAL_NAMES,
            mode="classification",
            random_state=RANDOM_STATE,
        )

    def _get_model_and_prep(self, model_key: str) -> Tuple[Any, Any]:
        if model_key == "logistic_regression":
            return self.lr_model, self.lr_prep
        return self.dt_model, self.tree_prep

    def explain_instance(self, validated_input: Dict[str, Any]) -> Dict[str, Any]:
        """Return both local SHAP and local LIME explanations for a single user input."""
        model_key = validated_input["model"]
        model, prep = self._get_model_and_prep(model_key)

        df_raw = api_input_to_dataframe(validated_input)
        X_transformed = prep.transform(df_raw)
        prob_disease = float(model.predict_proba(X_transformed)[0, 1])
        display_map = format_display_values(validated_input)

        # --- SHAP ---
        if model_key == "logistic_regression":
            raw_shap = self.lr_shap_explainer.shap_values(X_transformed)
            base_val = _extract_expected_value_for_disease(self.lr_shap_explainer.expected_value)
        else:
            raw_shap = self.dt_shap_explainer.shap_values(X_transformed)
            base_val = _extract_expected_value_for_disease(self.dt_shap_explainer.expected_value)

        shap_mat, _ = _extract_disease_shap_matrix(raw_shap)
        agg_shap = _aggregate_shap_to_7_features(shap_mat, self.transformed_names)

        shap_items = []
        for key in FEATURE_KEYS:
            val = float(agg_shap[key][0])
            fname = PLAIN_FEATURE_NAMES[key]
            if abs(val) < 1e-4:
                direction = "neutral"
            elif val > 0:
                direction = "raises"
            else:
                direction = "lowers"
            shap_items.append(
                {
                    "feature_key": key,
                    "feature_name": fname,
                    "display_value": display_map[key],
                    "contribution": round(val, 5),
                    "direction": direction,
                    "description": _plain_contribution_sentence(
                        fname, display_map[key], val, "SHAP"
                    ),
                }
            )

        # --- LIME ---
        def lime_predict_fn(raw_array: np.ndarray) -> np.ndarray:
            df_batch = pd.DataFrame(raw_array, columns=FEATURE_KEYS)
            X_t = prep.transform(df_batch)
            return model.predict_proba(X_t)

        lime_exp = self.lime_explainer.explain_instance(
            data_row=df_raw.iloc[0].to_numpy(dtype=float),
            predict_fn=lime_predict_fn,
            num_features=len(FEATURE_KEYS),
            labels=(1,),
        )

        lime_weights_by_idx = dict(lime_exp.as_map()[1])
        lime_items = []
        for idx, key in enumerate(FEATURE_KEYS):
            val = float(lime_weights_by_idx.get(idx, 0.0))
            fname = PLAIN_FEATURE_NAMES[key]
            if abs(val) < 1e-4:
                direction = "neutral"
            elif val > 0:
                direction = "raises"
            else:
                direction = "lowers"
            lime_items.append(
                {
                    "feature_key": key,
                    "feature_name": fname,
                    "display_value": display_map[key],
                    "contribution": round(val, 5),
                    "direction": direction,
                    "description": _plain_contribution_sentence(
                        fname, display_map[key], val, "LIME"
                    ),
                }
            )

        # Show an actual one-feature comparison as well as baseline-relative
        # attributions. This answers whether increasing cholesterol changes
        # this model's output while the other six answers stay fixed.
        current_chol = float(validated_input["chol"])
        lower_chol = max(100.0, current_chol - 25.0)
        higher_chol = min(600.0, current_chol + 25.0)

        def probability_at_cholesterol(value: float) -> float:
            counterfactual = df_raw.copy()
            counterfactual.loc[:, "chol"] = value
            transformed = prep.transform(counterfactual)
            return float(model.predict_proba(transformed)[0, 1])

        lower_probability = probability_at_cholesterol(lower_chol)
        higher_probability = probability_at_cholesterol(higher_chol)
        delta = higher_probability - lower_probability
        if abs(delta) < 5e-5:
            sensitivity_direction = "unchanged"
            sensitivity_text = (
                f"With the other answers fixed, changing cholesterol from {lower_chol:g} to "
                f"{higher_chol:g} mg/dL did not change this model's estimate at the displayed precision."
            )
        else:
            sensitivity_direction = "raises" if delta > 0 else "lowers"
            sensitivity_text = (
                f"With the other answers fixed, changing cholesterol from {lower_chol:g} to "
                f"{higher_chol:g} mg/dL {sensitivity_direction} this model's estimate from "
                f"{lower_probability:.2%} to {higher_probability:.2%}."
            )

        return {
            "model": model_key,
            "prediction_probability": round(prob_disease, 4),
            "base_value": round(base_val, 4),
            "shap_scale": "log_odds" if model_key == "logistic_regression" else "probability",
            "lime_scale": "local_probability_weight",
            "cholesterol_sensitivity": {
                "lower_cholesterol": lower_chol,
                "higher_cholesterol": higher_chol,
                "probability_at_lower": round(lower_probability, 4),
                "probability_at_higher": round(higher_probability, 4),
                "direction": sensitivity_direction,
                "description": sensitivity_text,
            },
            "shap": shap_items,
            "lime": lime_items,
        }
