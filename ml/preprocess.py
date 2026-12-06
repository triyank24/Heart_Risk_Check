"""
Preprocessing module for HeartCheck AI (Phase 2).

Will load data/heart.csv, handle missing values, map the target to binary
(0 = no disease, 1-4 = disease), isolate the 7 selected features, encode
categorical features with an explicit mapping, scale numeric features for
Logistic Regression only, and persist the preprocessor via joblib.
"""


def run_preprocessing(*args, **kwargs):
    """Placeholder for Phase 2 preprocessing pipeline."""
    raise NotImplementedError(
        "Preprocessing is implemented in Phase 2 after data/heart.csv is uploaded."
    )
