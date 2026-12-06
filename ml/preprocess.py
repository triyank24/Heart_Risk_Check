"""
Preprocessing module for HeartCheck AI (Phase 2).

Loads data/heart.csv, inspects data quality, maps target to binary (0/1),
keeps ONLY the 7 everyday features, replaces physiologically invalid zeros
(such as cholesterol == 0) with NaN, encodes categorical values explicitly,
scales numeric features for Logistic Regression ONLY, and saves the fitted
preprocessors to models/preprocessor.joblib.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_KEYS = ["age", "sex", "cp", "exang", "trestbps", "chol", "fbs"]
NUMERIC_COLS = ["age", "trestbps", "chol"]
CATEGORICAL_COLS = ["cp"]
BINARY_COLS = ["sex", "exang", "fbs"]

# Maps standardized lowercase CSV column names to our canonical 7 feature keys
COLUMN_ALIASES = {
    "age": "age",
    "sex": "sex",
    "gender": "sex",
    "cp": "cp",
    "chestpain": "cp",
    "exang": "exang",
    "exerciseangia": "exang",
    "exerciseangina": "exang",
    "trestbps": "trestbps",
    "restingbp": "trestbps",
    "chol": "chol",
    "serumcholestrol": "chol",
    "serumcholesterol": "chol",
    "fbs": "fbs",
    "fastingbloodsugar": "fbs",
}

PLAIN_FEATURE_NAMES = {
    "age": "Age",
    "sex": "Biological sex",
    "cp": "Chest pain type",
    "exang": "Chest pain during exercise",
    "trestbps": "Resting blood pressure (top number)",
    "chol": "Total cholesterol",
    "fbs": "Fasting blood sugar above 120 mg/dl",
}

SEX_TO_CODE = {"female": 0, "male": 1}
CP_TO_CODE = {
    "typical": 0,
    "atypical": 1,
    "non_anginal": 2,
    "asymptomatic": 3,
}
YES_NO_TO_CODE = {"no": 0, "yes": 1}

CP_DISPLAY_LABELS = {
    "typical": "Typical angina (exertion tightness)",
    "atypical": "Atypical chest pain",
    "non_anginal": "Non-anginal pain",
    "asymptomatic": "No chest pain",
}


def load_and_inspect_dataset(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Load heart.csv, inspect raw shape/missing/balance, isolate the 7 features,
    and convert the target to binary (0 = no disease, 1 = disease).
    """
    df_raw = pd.read_csv(csv_path, na_values=["?", "NA", "na", ""])
    raw_shape = df_raw.shape

    df = df_raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Identify target column
    target_col = "target" if "target" in df.columns else "num"
    if target_col not in df.columns:
        raise ValueError(f"Expected 'target' or 'num' column in {csv_path}, found {list(df.columns)}")

    # Rename recognized feature columns to canonical keys
    rename_map = {}
    for col in df.columns:
        if col in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[col]
    df = df.rename(columns=rename_map)

    missing_required = [k for k in FEATURE_KEYS if k not in df.columns]
    if missing_required:
        raise ValueError(f"Dataset is missing required features: {missing_required}")

    X = df[FEATURE_KEYS].copy()
    for col in FEATURE_KEYS:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    y_raw = pd.to_numeric(df[target_col], errors="coerce")
    valid_target_mask = y_raw.notna()
    X = X.loc[valid_target_mask].reset_index(drop=True)
    y = (y_raw.loc[valid_target_mask] > 0).astype(int).reset_index(drop=True)

    # Replace physiologically invalid 0s in cholesterol / resting BP with NaN
    invalid_chol_zeros = int((X["chol"] == 0).sum())
    invalid_bp_zeros = int((X["trestbps"] == 0).sum())
    chol_zero_target_counts = {
        str(k): int(v)
        for k, v in y.loc[X["chol"] == 0].value_counts().sort_index().items()
    }
    X["chol"] = X["chol"].replace(0, np.nan)
    X["trestbps"] = X["trestbps"].replace(0, np.nan)

    inspection = {
        "raw_shape": list(raw_shape),
        "selected_features": FEATURE_KEYS,
        "explicit_nans_in_7_features": int(df[FEATURE_KEYS].isna().sum().sum()),
        "invalid_chol_zeros": invalid_chol_zeros,
        "invalid_chol_zero_target_counts": chol_zero_target_counts,
        "invalid_bp_zeros": invalid_bp_zeros,
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "class_balance": {
            str(k): round(float(v), 4)
            for k, v in y.value_counts(normalize=True).sort_index().items()
        },
    }

    return X, y, inspection


def build_preprocessors() -> Tuple[ColumnTransformer, ColumnTransformer, SimpleImputer]:
    """
    Create separate preprocessors for Logistic Regression (scaled numerics)
    and Decision Tree (unscaled numerics), plus a raw imputer for LIME.
    """
    lr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            (
                "cat",
                OneHotEncoder(
                    categories=[[0, 1, 2, 3]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLS,
            ),
            (
                "bin",
                SimpleImputer(strategy="most_frequent"),
                BINARY_COLS,
            ),
        ],
        remainder="drop",
    )

    tree_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_COLS,
            ),
            (
                "cat",
                OneHotEncoder(
                    categories=[[0, 1, 2, 3]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLS,
            ),
            (
                "bin",
                SimpleImputer(strategy="most_frequent"),
                BINARY_COLS,
            ),
        ],
        remainder="drop",
    )

    raw_lime_imputer = SimpleImputer(strategy="median")
    return lr_preprocessor, tree_preprocessor, raw_lime_imputer


def api_input_to_dataframe(validated_input: Dict[str, Any]) -> pd.DataFrame:
    """Convert one validated API input dict into a 1-row canonical DataFrame."""
    row = {
        "age": float(validated_input["age"]),
        "sex": float(SEX_TO_CODE[validated_input["sex"]]),
        "cp": float(CP_TO_CODE[validated_input["cp"]]),
        "exang": float(YES_NO_TO_CODE[validated_input["exang"]]),
        "trestbps": float(validated_input["trestbps"]),
        "chol": float(validated_input["chol"]),
        "fbs": float(YES_NO_TO_CODE[validated_input["fbs"]]),
    }
    return pd.DataFrame([row], columns=FEATURE_KEYS)


def format_display_values(validated_input: Dict[str, Any]) -> Dict[str, str]:
    """Return human-friendly display strings for each of the 7 input answers."""
    return {
        "age": f"{validated_input['age']} years",
        "sex": "Male" if validated_input["sex"] == "male" else "Female",
        "cp": CP_DISPLAY_LABELS.get(validated_input["cp"], validated_input["cp"]),
        "exang": "Yes" if validated_input["exang"] == "yes" else "No",
        "trestbps": f"{validated_input['trestbps']} mm Hg",
        "chol": f"{validated_input['chol']} mg/dl",
        "fbs": "Yes (> 120 mg/dl)" if validated_input["fbs"] == "yes" else "No (<= 120 mg/dl)",
    }


def prepare_and_save_splits(csv_path: Path, models_dir: Path) -> Dict[str, Any]:
    """
    Load data, perform stratified 80/20 split, fit preprocessors on train only,
    and persist preprocessor bundle with joblib.
    """
    X, y, inspection = load_and_inspect_dataset(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    lr_prep, tree_prep, raw_lime_imputer = build_preprocessors()

    X_train_lr = lr_prep.fit_transform(X_train)
    X_test_lr = lr_prep.transform(X_test)

    X_train_tree = tree_prep.fit_transform(X_train)
    X_test_tree = tree_prep.transform(X_test)

    X_train_raw_imputed = raw_lime_imputer.fit_transform(X_train)

    transformed_feature_names = list(lr_prep.get_feature_names_out())

    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_bundle = {
        "lr_preprocessor": lr_prep,
        "tree_preprocessor": tree_prep,
        "raw_lime_imputer": raw_lime_imputer,
        "feature_keys": FEATURE_KEYS,
        "transformed_feature_names": transformed_feature_names,
        "plain_feature_names": PLAIN_FEATURE_NAMES,
        "inspection": inspection,
    }
    joblib.dump(preprocessor_bundle, models_dir / "preprocessor.joblib")

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_lr": X_train_lr,
        "X_test_lr": X_test_lr,
        "X_train_tree": X_train_tree,
        "X_test_tree": X_test_tree,
        "X_train_raw_imputed": X_train_raw_imputed,
        "transformed_feature_names": transformed_feature_names,
        "preprocessor_bundle": preprocessor_bundle,
        "inspection": inspection,
    }
