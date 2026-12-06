"""
Automated test suite for HeartCheck AI (Phase 2 & 3).

Verifies:
- Data preprocessing (only 7 features, binary target, 0-cholesterol handling)
- Saved model artifacts & real metrics integrity
- Server-side input validation (400 errors on invalid/missing/boolean inputs)
- Live /api/health, /api/predict, /api/explain (SHAP + LIME), /api/metrics,
  and /api/shap/global endpoints for both models
- Plain-language feature names across all XAI responses
"""

import unittest
from pathlib import Path

from backend.app import app
from ml.preprocess import FEATURE_KEYS, PLAIN_FEATURE_NAMES, load_and_inspect_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestHeartCheckAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.sample_payload = {
            "age": 54,
            "sex": "male",
            "cp": "typical",
            "exang": "yes",
            "trestbps": 142,
            "chol": 248,
            "fbs": "no",
            "model": "logistic_regression",
        }

    def test_dataset_preprocessing_uses_only_7_features(self):
        X, y, info = load_and_inspect_dataset(PROJECT_ROOT / "data" / "heart.csv")
        self.assertEqual(list(X.columns), FEATURE_KEYS)
        self.assertEqual(len(X), 1000)
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertEqual(info["invalid_chol_zeros"], 53)
        self.assertEqual(int((X["chol"] == 0).sum()), 0)

    def test_health_reports_models_trained(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json(), {"status": "ok", "models_trained": True})

    def test_validation_rejects_bad_inputs(self):
        bad_payload = {
            "age": True,  # booleans must be rejected
            "sex": "other",
            "cp": "unknown",
            "exang": "maybe",
            "trestbps": 300,
            "chol": 40,
            "fbs": 1,
            "model": "random_forest",
        }
        resp = self.client.post("/api/predict", json=bad_payload)
        self.assertEqual(resp.status_code, 400)
        body = resp.get_json()
        self.assertEqual(body["error"], "validation_error")
        self.assertEqual(set(body["fields"].keys()), set(FEATURE_KEYS + ["model"]))

    def test_predict_and_explain_for_both_models(self):
        plain_names_set = set(PLAIN_FEATURE_NAMES.values())

        for model_id in ("auto", "logistic_regression", "decision_tree"):
            payload = {**self.sample_payload, "model": model_id}

            pred_resp = self.client.post("/api/predict", json=payload)
            self.assertEqual(pred_resp.status_code, 200)
            pred_data = pred_resp.get_json()
            self.assertIn(pred_data["label"], ("Lower Risk", "Higher Risk"))
            self.assertGreaterEqual(pred_data["probability"], 0.0)
            self.assertLessEqual(pred_data["probability"], 1.0)
            expected_model = "decision_tree" if model_id == "auto" else model_id
            self.assertEqual(pred_data["model"], expected_model)
            self.assertEqual(pred_data["auto_selected"], model_id == "auto")

            exp_resp = self.client.post("/api/explain", json=payload)
            self.assertEqual(exp_resp.status_code, 200)
            exp_data = exp_resp.get_json()
            self.assertEqual(exp_data["model"], expected_model)
            self.assertEqual(len(exp_data["shap"]), 7)
            self.assertEqual(len(exp_data["lime"]), 7)

            for method in ("shap", "lime"):
                returned_names = {item["feature_name"] for item in exp_data[method]}
                self.assertEqual(returned_names, plain_names_set)
                for item in exp_data[method]:
                    self.assertIn(item["direction"], ("raises", "lowers", "neutral"))

    def test_metrics_and_global_shap_endpoints(self):
        metrics_resp = self.client.get("/api/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        m = metrics_resp.get_json()
        self.assertIn(m["default_model"], ("logistic_regression", "decision_tree"))

        for model_id in ("logistic_regression", "decision_tree"):
            model_m = m["models"][model_id]
            for metric_key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                self.assertGreater(model_m[metric_key], 0.7)
            self.assertEqual(len(model_m["confusion_matrix"]), 2)
            self.assertGreater(len(model_m["roc_curve"]["fpr"]), 2)

        shap_resp = self.client.get("/api/shap/global")
        self.assertEqual(shap_resp.status_code, 200)
        g = shap_resp.get_json()
        self.assertEqual(len(g["models"]["logistic_regression"]), 7)
        self.assertEqual(len(g["models"]["decision_tree"]), 7)

    def test_frontend_routes_serve_ok(self):
        for route in ("/", "/css/styles.css", "/config/fields.js", "/js/api.js", "/js/charts.js", "/js/main.js"):
            with self.client.get(route) as resp:
                self.assertEqual(resp.status_code, 200, f"Route {route} failed")


if __name__ == "__main__":
    unittest.main()
