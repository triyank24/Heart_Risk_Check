"""
Training pipeline entry point for HeartCheck AI (Phase 2).

Loads data/heart.csv, keeps only the 7 everyday inputs, performs a stratified
80/20 split, tunes Logistic Regression and a depth-limited Decision Tree with
5-fold stratified cross-validation, evaluates both on the held-out test set,
computes global SHAP importances, and saves all artifacts to models/.

Run from the heart-xai root:
    python -m ml.train
"""

from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from ml.evaluate import evaluate_and_save_metrics
from ml.explain import compute_and_save_global_shap
from ml.preprocess import RANDOM_STATE, prepare_and_save_splits

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "heart.csv"
DEFAULT_MODELS_DIR = BASE_DIR / "models"

# The transformed tree feature order is: age, resting BP, cholesterol,
# four chest-pain indicators, sex, exercise angina, fasting blood sugar.
# Keep the fitted disease probability non-decreasing as cholesterol rises.
TREE_MONOTONIC_CONSTRAINTS = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]


def run_training_pipeline(
    csv_path: Path = DEFAULT_DATA_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Any]:
    """Execute the full Phase 2 preprocessing, training, evaluation, and XAI setup."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    bundle = prepare_and_save_splits(csv_path, models_dir)
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    X_train_lr = bundle["X_train_lr"]
    X_test_lr = bundle["X_test_lr"]
    X_train_tree = bundle["X_train_tree"]
    X_test_tree = bundle["X_test_tree"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic Regression (scaled numeric features)
    lr_grid = {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
        "class_weight": [None, "balanced"],
    }
    lr_search = GridSearchCV(
        estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        param_grid=lr_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train_lr, y_train)
    best_lr = lr_search.best_estimator_
    lr_feature_names = bundle["preprocessor_bundle"]["lr_preprocessor"].get_feature_names_out()
    cholesterol_index = list(lr_feature_names).index("num__chol")
    cholesterol_coefficient = float(best_lr.coef_[0, cholesterol_index])
    if cholesterol_coefficient < 0:
        raise ValueError(
            "The selected Logistic Regression fit gives cholesterol a negative coefficient. "
            "Inspect the dataset before saving models; the app requires higher cholesterol "
            "to not lower this model's output."
        )

    # 2. Decision Tree (unscaled numeric features, max_depth limited to avoid overfitting)
    dt_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4, 5, 6],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [2, 5, 10],
        "ccp_alpha": [0.0, 0.005, 0.01],
        "class_weight": [None, "balanced"],
        "monotonic_cst": [TREE_MONOTONIC_CONSTRAINTS],
    }
    dt_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=dt_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    dt_search.fit(X_train_tree, y_train)
    best_dt = dt_search.best_estimator_

    # Persist trained models
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_lr, models_dir / "logistic_regression.joblib")
    joblib.dump(best_dt, models_dir / "decision_tree.joblib")

    # Evaluate on held-out test set -> models/metrics.json
    metrics_payload = evaluate_and_save_metrics(
        lr_model=best_lr,
        dt_model=best_dt,
        lr_params=lr_search.best_params_,
        dt_params=dt_search.best_params_,
        X_test_lr=X_test_lr,
        X_test_tree=X_test_tree,
        y_test=y_test,
        models_dir=models_dir,
    )

    # Compute global SHAP importances & persist background arrays -> models/shap_global.json
    global_shap = compute_and_save_global_shap(
        lr_model=best_lr,
        dt_model=best_dt,
        X_train_lr=X_train_lr,
        X_test_lr=X_test_lr,
        X_test_tree=X_test_tree,
        X_train_raw_imputed=bundle["X_train_raw_imputed"],
        transformed_feature_names=bundle["transformed_feature_names"],
        models_dir=models_dir,
    )

    return {
        "inspection": bundle["inspection"],
        "lr_cv_roc_auc": round(float(lr_search.best_score_), 4),
        "dt_cv_roc_auc": round(float(dt_search.best_score_), 4),
        "lr_train_acc": round(float(best_lr.score(X_train_lr, y_train)), 4),
        "dt_train_acc": round(float(best_dt.score(X_train_tree, y_train)), 4),
        "metrics": metrics_payload,
        "global_shap": global_shap,
    }


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("=== Data Inspection ===")
    print(summary["inspection"])
    print("\n=== CV & Train Check ===")
    print(
        f"Logistic Regression: CV ROC-AUC={summary['lr_cv_roc_auc']}, "
        f"Train Acc={summary['lr_train_acc']}"
    )
    print(
        f"Decision Tree      : CV ROC-AUC={summary['dt_cv_roc_auc']}, "
        f"Train Acc={summary['dt_train_acc']}"
    )
    print("\n=== Test Metrics Summary ===")
    print("Default model (highest ROC-AUC):", summary["metrics"]["default_model"])
    for key, m in summary["metrics"]["models"].items():
        print(
            f"{key}: Acc={m['accuracy']}, Prec={m['precision']}, "
            f"Rec={m['recall']}, F1={m['f1']}, ROC-AUC={m['roc_auc']}, "
            f"Best={m['best_params']}"
        )
