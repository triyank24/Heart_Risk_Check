# HeartCheck AI — Explainable AI for Early Detection of Heart Disease

HeartCheck AI is an educational, patient-friendly web application built for a 5th-semester college mini-project. An ordinary user answers **7 everyday health questions**, and a Python machine learning backend estimates heart disease risk using **Logistic Regression** and a **Decision Tree**, explaining *why* using **SHAP** and **LIME**, while displaying real test-set evaluation metrics.

> **Educational Disclaimer:** HeartCheck AI is **not a medical diagnosis** and **not a doctor**. It is for learning and research only. No database is used, and user answers are **never logged or stored**.

---

## Current Status: Phase 1 Complete (Awaiting Dataset)

- **Phase 1 (Done):** Project structure, `requirements.txt`, complete frontend UI, single-config 7-field schema, Flask + CORS backend skeleton with strict server-side input validation and HTTP `503 model_not_trained` responses, and full API documentation below.
- **Phase 2 (Next — waiting for `data/heart.csv`):** Data inspection, preprocessing, training Logistic Regression and Decision Tree models, SHAP & LIME integration, real metrics generation, and replacing `503` responses with live inference.
- **Phase 3:** End-to-end testing, UI/code polish, and final run instructions.

---

## Project Structure

```text
heart-xai/
├── data/
│   └── .gitkeep                 # Upload UCI Cleveland heart.csv here for Phase 2
├── ml/
│   ├── __init__.py
│   ├── preprocess.py            # Phase 2: cleaning, binary target, encoding, scaling
│   ├── train.py                 # Phase 2: stratified split, CV & tuning, joblib save
│   ├── evaluate.py              # Phase 2: test-set metrics, CM, ROC curve -> models/metrics.json
│   └── explain.py               # Phase 2: SHAP (Linear/Tree) & LIME explainers
├── models/
│   └── .gitkeep                 # Phase 2: saved models, preprocessor, metrics.json, background data
├── backend/
│   ├── __init__.py
│   ├── app.py                   # Flask app with CORS, routes, static serving
│   ├── config.py                # Paths, supported models, validation constraints
│   └── services/
│       ├── __init__.py
│       ├── validation.py        # Strict server-side request validation
│       └── model_service.py     # Raises ModelNotTrainedError (HTTP 503) until Phase 2
├── frontend/
│   ├── index.html               # Complete single-page UI
│   ├── config/
│   │   └── fields.js            # Single config file for the 7 everyday questions
│   ├── css/
│   │   └── styles.css           # Accessible, responsive healthcare UI styling
│   └── js/
│       ├── api.js               # Real fetch client for /api/*
│       ├── charts.js            # Chart.js renderers (SHAP/LIME, comparison, ROC, global SHAP)
│       └── main.js              # Dynamic form builder, validation, state handling
├── requirements.txt
└── README.md
```

---

## How to Run (Phase 1)

1. Create/activate a Python virtual environment (recommended) and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. From the `heart-xai/` project root, start the Flask backend:

   ```bash
   python -m backend.app
   ```

3. Open the app in your browser at:

   ```text
   http://127.0.0.1:5000
   ```

   *(You can also serve `frontend/` on another local port — CORS is enabled for `/api/*`.)*

In Phase 1, valid requests to `/api/predict`, `/api/explain`, `/api/metrics`, and `/api/shap/global` return HTTP `503` (`model_not_trained`), and the frontend displays a friendly `"The model isn't trained yet"` notice without showing any fake predictions or metrics.

---

## Single-Config Form Fields

All 7 form fields are defined in one file: `frontend/config/fields.js` (`HeartCheck.FIELDS_CONFIG`). Each field defines `name`, `label`, `type`, `options`, `range`, `unit`, `placeholder`, `plainHint`, `medicalTerm`, and `sampleValue`.

| # | Field (`name`) | Type | Allowed Values / Range | Medical Term |
|---|---|---|---|---|
| 1 | `age` | `number` (integer) | `1` – `120` years | `age` |
| 2 | `sex` | `radio` | `"female"`, `"male"` | `sex` |
| 3 | `cp` | `radio` | `"typical"`, `"atypical"`, `"non_anginal"`, `"asymptomatic"` | `cp` (chest pain type) |
| 4 | `exang` | `radio` | `"no"`, `"yes"` | `exang` (exercise-induced angina) |
| 5 | `trestbps` | `number` | `70` – `250` mm Hg | `trestbps` (resting systolic BP) |
| 6 | `chol` | `number` | `100` – `600` mg/dl | `chol` (serum cholesterol) |
| 7 | `fbs` | `radio` | `"no"`, `"yes"` | `fbs` (fasting blood sugar > 120 mg/dl) |

---

## Backend API Contract (JSON Request & Response Formats)

Base URL: `http://127.0.0.1:5000/api` (or `/api` when served by Flask).

### Common Error Responses

#### Validation Error (`HTTP 400`)
Returned when any of the 7 inputs or `model` fails server-side validation:

```json
{
  "error": "validation_error",
  "message": "One or more input values are missing or invalid.",
  "fields": {
    "age": "Age must be a whole number between 1 and 120 years.",
    "cp": "Chest pain type must be one of: typical, atypical, non_anginal, asymptomatic."
  }
}
```

#### Model Not Trained Yet (`HTTP 503`)
Returned in Phase 1 (and whenever trained model files are missing from `models/`):

```json
{
  "error": "model_not_trained",
  "message": "The model isn't trained yet. Please upload data/heart.csv and run the Phase 2 training pipeline first."
}
```

---

### 1. `GET /api/health`

Checks backend availability and whether trained models exist.

**Response (`HTTP 200`):**

```json
{
  "status": "ok",
  "models_trained": false
}
```

---

### 2. `POST /api/predict`

Validates the 7 answers plus `model` and estimates heart disease risk.

**Request JSON:**

```json
{
  "age": 54,
  "sex": "male",
  "cp": "typical",
  "exang": "yes",
  "trestbps": 142,
  "chol": 248,
  "fbs": "no",
  "model": "logistic_regression"
}
```

- `model`: `"logistic_regression"` or `"decision_tree"`

**Response (`HTTP 200` in Phase 2; `HTTP 503` in Phase 1):**

```json
{
  "label": "Higher Risk",
  "probability": 0.72,
  "model": "logistic_regression"
}
```

- `label`: `"Lower Risk"` or `"Higher Risk"`
- `probability`: float in `[0.0, 1.0]` representing predicted probability of heart disease (`class 1`)
- `model`: `"logistic_regression"` or `"decision_tree"`

---

### 3. `POST /api/explain`

Takes the exact same request payload as `POST /api/predict` and returns local **SHAP** and **LIME** feature explanations using plain-language feature names.

**Request JSON:**

```json
{
  "age": 54,
  "sex": "male",
  "cp": "typical",
  "exang": "yes",
  "trestbps": 142,
  "chol": 248,
  "fbs": "no",
  "model": "logistic_regression"
}
```

**Response (`HTTP 200` in Phase 2; `HTTP 503` in Phase 1):**

```json
{
  "model": "logistic_regression",
  "prediction_probability": 0.72,
  "base_value": 0.45,
  "shap": [
    {
      "feature_key": "exang",
      "feature_name": "Chest pain during exercise",
      "display_value": "Yes",
      "contribution": 0.142,
      "direction": "raises",
      "description": "Having chest pain during exercise pushed the estimated risk higher."
    },
    {
      "feature_key": "fbs",
      "feature_name": "Fasting blood sugar above 120 mg/dl",
      "display_value": "No",
      "contribution": -0.021,
      "direction": "lowers",
      "description": "Normal fasting blood sugar slightly lowered the estimated risk."
    }
  ],
  "lime": [
    {
      "feature_key": "exang",
      "feature_name": "Chest pain during exercise",
      "display_value": "Yes",
      "contribution": 0.135,
      "direction": "raises",
      "description": "Having chest pain during exercise pushed the estimated risk higher."
    }
  ]
}
```

- Positive `contribution` (`direction: "raises"`) = pushes risk higher (shown in orange, bar to the right).
- Negative `contribution` (`direction: "lowers"`) = pushes risk lower (shown in teal, bar to the left).

---

### 4. `GET /api/metrics`

Returns test-set evaluation metrics, confusion matrices, and ROC curve coordinates for both models, plus `default_model` (automatically set to whichever model achieved the higher ROC-AUC).

**Response (`HTTP 200` in Phase 2; `HTTP 503` in Phase 1):**

```json
{
  "default_model": "logistic_regression",
  "models": {
    "logistic_regression": {
      "name": "Logistic Regression",
      "accuracy": 0.80,
      "precision": 0.79,
      "recall": 0.77,
      "f1": 0.78,
      "roc_auc": 0.85,
      "confusion_matrix": [[28, 5], [7, 21]],
      "roc_curve": {
        "fpr": [0.0, 0.12, 1.0],
        "tpr": [0.0, 0.77, 1.0],
        "thresholds": [1.0, 0.5, 0.0]
      },
      "classification_report": {},
      "best_params": {}
    },
    "decision_tree": {
      "name": "Decision Tree",
      "accuracy": 0.75,
      "precision": 0.74,
      "recall": 0.71,
      "f1": 0.72,
      "roc_auc": 0.79,
      "confusion_matrix": [[26, 7], [9, 19]],
      "roc_curve": {
        "fpr": [0.0, 0.21, 1.0],
        "tpr": [0.0, 0.71, 1.0],
        "thresholds": [1.0, 0.5, 0.0]
      },
      "classification_report": {},
      "best_params": {}
    }
  }
}
```

*(Note: All numbers shown in this documentation are schema illustrations only. Real metrics are computed exclusively during Phase 2 from `data/heart.csv`.)*

---

### 5. `GET /api/shap/global`

Returns global mean `|SHAP|` feature importance across the test set for both models using plain-language feature names.

**Response (`HTTP 200` in Phase 2; `HTTP 503` in Phase 1):**

```json
{
  "models": {
    "logistic_regression": [
      {
        "feature_key": "cp",
        "feature_name": "Chest pain type",
        "mean_abs_shap": 0.184
      }
    ],
    "decision_tree": [
      {
        "feature_key": "cp",
        "feature_name": "Chest pain type",
        "mean_abs_shap": 0.162
      }
    ]
  }
}
```

---

## Next Step (To Start Phase 2)

Upload your UCI Cleveland Heart Disease CSV file to:

```text
heart-xai/data/heart.csv
```

Once `data/heart.csv` is uploaded, let me know and we will inspect the dataset and implement Phase 2 (`ml/` training, evaluation, SHAP/LIME explainability, and live backend inference).
