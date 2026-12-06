"""
Flask backend application for HeartCheck AI.

Provides the REST API endpoints (/api/predict, /api/explain, /api/metrics,
/api/shap/global, /api/health) with CORS enabled and also serves the static
frontend files from frontend/.

Privacy note: User answers are validated in memory only and are never logged
or stored to any file or database.
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from backend.config import FRONTEND_DIR
from backend.services.model_service import (
    ModelNotTrainedError,
    are_models_trained,
    explain_prediction,
    get_global_shap,
    get_metrics,
    predict_risk,
)
from backend.services.validation import ValidationError, validate_prediction_payload


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__, static_folder=None)

    # Enable CORS for API endpoints so frontend can also be hosted separately
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # --- Error Handlers ---

    @app.errorhandler(ValidationError)
    def handle_validation_error(err: ValidationError):
        return (
            jsonify(
                {
                    "error": "validation_error",
                    "message": err.message,
                    "fields": err.fields,
                }
            ),
            400,
        )

    @app.errorhandler(ModelNotTrainedError)
    def handle_model_not_trained(err: ModelNotTrainedError):
        return (
            jsonify(
                {
                    "error": "model_not_trained",
                    "message": err.message,
                }
            ),
            503,
        )

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "error": "not_found",
                        "message": "The requested API endpoint does not exist.",
                    }
                ),
                404,
            )
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return (
            jsonify(
                {
                    "error": "method_not_allowed",
                    "message": "HTTP method is not allowed for this endpoint.",
                }
            ),
            405,
        )

    # --- API Routes ---

    @app.get("/api/health")
    def health_check():
        """Simple service status endpoint."""
        return (
            jsonify(
                {
                    "status": "ok",
                    "models_trained": are_models_trained(),
                }
            ),
            200,
        )

    @app.post("/api/predict")
    def predict():
        """Validate the 7 inputs + model and return risk prediction (503 until trained)."""
        payload = request.get_json(silent=True)
        if payload is None:
            raise ValidationError(
                "Invalid or missing JSON request body. Make sure Content-Type is application/json."
            )
        validated = validate_prediction_payload(payload)
        result = predict_risk(validated)
        return jsonify(result), 200

    @app.post("/api/explain")
    def explain():
        """Validate the 7 inputs + model and return SHAP + LIME explanations (503 until trained)."""
        payload = request.get_json(silent=True)
        if payload is None:
            raise ValidationError(
                "Invalid or missing JSON request body. Make sure Content-Type is application/json."
            )
        validated = validate_prediction_payload(payload)
        result = explain_prediction(validated)
        return jsonify(result), 200

    @app.get("/api/metrics")
    def metrics():
        """Return evaluation metrics, confusion matrices, and ROC curves (503 until trained)."""
        result = get_metrics()
        return jsonify(result), 200

    @app.get("/api/shap/global")
    def shap_global():
        """Return global mean |SHAP| feature importance (503 until trained)."""
        result = get_global_shap()
        return jsonify(result), 200

    # --- Static Frontend Serving ---

    @app.get("/")
    def serve_index():
        """Serve the single-page frontend."""
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/<path:filename>")
    def serve_frontend_asset(filename: str):
        """Serve frontend CSS, JS, and config assets."""
        return send_from_directory(FRONTEND_DIR, filename)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
