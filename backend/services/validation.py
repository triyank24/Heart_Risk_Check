"""
Server-side input validation for HeartCheck AI.

Validates type, range, and allowed categorical values for all 7 questions plus
the selected model. Never logs or persists user input values.
"""

import math
from typing import Any, Dict

from backend.config import (
    CATEGORICAL_FIELD_RULES,
    NUMERIC_FIELD_RULES,
    SUPPORTED_MODELS,
)


class ValidationError(Exception):
    """Raised when incoming request data fails schema or range validation."""

    def __init__(self, message: str, fields: Dict[str, str] | None = None):
        super().__init__(message)
        self.message = message
        self.fields = fields or {}


def _is_valid_number(value: Any) -> bool:
    """Return True if value is an int or float (excluding booleans) and finite."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_prediction_payload(payload: Any) -> Dict[str, Any]:
    """
    Validate and normalize the JSON payload for /api/predict and /api/explain.

    Returns a clean dictionary containing the 7 validated inputs and `model`.
    Raises ValidationError with per-field messages if any check fails.
    """
    if not isinstance(payload, dict):
        raise ValidationError(
            "Request body must be a JSON object containing the 7 answers and model."
        )

    errors: Dict[str, str] = {}
    cleaned: Dict[str, Any] = {}

    # Validate numeric fields
    for field_name, rules in NUMERIC_FIELD_RULES.items():
        if field_name not in payload or payload[field_name] is None or payload[field_name] == "":
            errors[field_name] = f"{rules['label']} is required."
            continue

        raw_value = payload[field_name]
        if not _is_valid_number(raw_value):
            errors[field_name] = f"{rules['label']} must be a valid number."
            continue

        num_value = float(raw_value)
        if rules["integer_only"] and not num_value.is_integer():
            errors[field_name] = f"{rules['label']} must be a whole number."
            continue

        min_val = rules["min"]
        max_val = rules["max"]
        if num_value < min_val or num_value > max_val:
            errors[field_name] = (
                f"{rules['label']} must be between {min_val} and {max_val} {rules['unit']}."
            )
            continue

        cleaned[field_name] = int(num_value) if rules["integer_only"] else round(num_value, 2)

    # Validate categorical fields
    for field_name, rules in CATEGORICAL_FIELD_RULES.items():
        if field_name not in payload or payload[field_name] is None or payload[field_name] == "":
            errors[field_name] = f"{rules['label']} is required."
            continue

        raw_value = payload[field_name]
        if not isinstance(raw_value, str):
            allowed_str = ", ".join(rules["allowed"])
            errors[field_name] = f"{rules['label']} must be one of: {allowed_str}."
            continue

        normalized = raw_value.strip().lower()
        if normalized not in rules["allowed"]:
            allowed_str = ", ".join(rules["allowed"])
            errors[field_name] = f"{rules['label']} must be one of: {allowed_str}."
            continue

        cleaned[field_name] = normalized

    # Validate model selector (optional or 'auto' picks the preferable model automatically)
    raw_model = payload.get("model", "auto")
    if raw_model is None or raw_model == "":
        cleaned["model"] = "auto"
    elif not isinstance(raw_model, str):
        errors["model"] = (
            "Model must be 'auto', 'logistic_regression', or 'decision_tree'."
        )
    else:
        normalized_model = raw_model.strip().lower()
        if normalized_model != "auto" and normalized_model not in SUPPORTED_MODELS:
            errors["model"] = (
                "Model must be 'auto', 'logistic_regression', or 'decision_tree'."
            )
        else:
            cleaned["model"] = normalized_model

    if errors:
        raise ValidationError(
            "One or more input values are missing or invalid.",
            fields=errors,
        )

    return cleaned
