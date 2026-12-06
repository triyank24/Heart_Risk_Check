"""
Evaluation module for HeartCheck AI (Phase 2).

Evaluates Logistic Regression and Decision Tree on the held-out test set,
computes accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve
coordinates, and classification report, sets `default_model` to the higher
ROC-AUC model, and writes models/metrics.json.
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _sanitize_thresholds(thresholds: np.ndarray) -> list[float]:
    """Convert roc_curve thresholds to finite JSON-safe floats."""
    cleaned = []
    for t in thresholds:
        val = float(t)
        if np.isinf(val) or np.isnan(val):
            cleaned.append(1.0)
        else:
            cleaned.append(round(val, 6))
    return cleaned


def evaluate_single_model(
    model: Any,
    model_name: str,
    X_test_transformed: np.ndarray,
    y_test: Any,
    best_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute real test-set metrics for a single fitted classifier."""
    y_pred = model.predict(X_test_transformed)
    y_proba = model.predict_proba(X_test_transformed)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Lower Risk", "Higher Risk"],
        output_dict=True,
    )

    return {
        "name": model_name,
        # Keep enough precision for the frontend to format percentages once.
        # Four decimals made 0.934497... become 0.9345, which then displayed
        # as 93.5% instead of the correctly rounded 93.4%.
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 6),
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(y), 5) for y in tpr],
            "thresholds": _sanitize_thresholds(thresholds),
        },
        "classification_report": report,
        "best_params": {str(k): v for k, v in best_params.items()},
    }


def evaluate_and_save_metrics(
    lr_model: Any,
    dt_model: Any,
    lr_params: Dict[str, Any],
    dt_params: Dict[str, Any],
    X_test_lr: np.ndarray,
    X_test_tree: np.ndarray,
    y_test: Any,
    models_dir: Path,
) -> Dict[str, Any]:
    """Evaluate both models on the test set and save models/metrics.json."""
    lr_metrics = evaluate_single_model(
        lr_model,
        "Logistic Regression",
        X_test_lr,
        y_test,
        lr_params,
    )
    dt_metrics = evaluate_single_model(
        dt_model,
        "Decision Tree",
        X_test_tree,
        y_test,
        dt_params,
    )

    default_model = (
        "decision_tree"
        if dt_metrics["roc_auc"] > lr_metrics["roc_auc"]
        else "logistic_regression"
    )

    payload = {
        "default_model": default_model,
        "models": {
            "logistic_regression": lr_metrics,
            "decision_tree": dt_metrics,
        },
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload

