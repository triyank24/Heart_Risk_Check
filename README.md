# HeartCheck AI — Explainable AI for Early Detection of Heart Disease

HeartCheck AI is an educational, patient-friendly web application built for a 5th-semester college mini-project. An ordinary user answers **7 everyday health questions**, and a Python machine learning backend estimates heart disease risk using **Logistic Regression** and a **Decision Tree**, explaining *why* using **SHAP** and **LIME**, while displaying real test-set evaluation metrics.

> **Educational Disclaimer:** HeartCheck AI is **not a medical diagnosis** and **not a doctor**. It is for learning and research only. No database is used, and user answers are **never logged or stored**.

---

## Project Status: Phase 1, 2 & 3 Complete

- **Phase 1:** Project structure, single-config 7-field form (`frontend/config/fields.js`), responsive/accessible UI, Flask + CORS API skeleton with strict server-side input validation.
- **Phase 2:** Dataset inspection (`data/heart.csv`, 1,000 rows), leakage-free preprocessing (`ml/preprocess.py`), stratified 80/20 training with 5-fold CV (`ml/train.py`), real held-out evaluation (`ml/evaluate.py` -> `models/metrics.json`), SHAP (`LinearExplainer`, `TreeExplainer`, global mean `|SHAP|`) & LIME (`LimeTabularExplainer`) explainability (`ml/explain.py`), and live backend inference (`backend/services/model_service.py`).
- **Phase 3:** End-to-end automated test suite (`tests/test_heartcheck.py`), UI polish (including neutral-factor handling), and final documentation.

---

## Project Structure

```text
heart-xai/
├── data/
│   └── heart.csv                # Clinical heart disease dataset (1000 rows, 14 raw cols -> 7 used)
├── ml/
│   ├── __init__.py
│   ├── preprocess.py            # Cleaning, binary target, 7-feature isolation, LR-only scaling
│   ├── train.py                 # Stratified 80/20 split, 5-fold CV & tuning, joblib persistence
│   ├── evaluate.py              # Test-set metrics, CM, ROC curve -> models/metrics.json
│   └── explain.py               # SHAP (Linear/Tree + global) & LIME explainers
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── preprocessor.joblib
│   ├── explainer_background.joblib
│   ├── metrics.json
│   └── shap_global.json
├── backend/
│   ├── __init__.py
│   ├── app.py                   # Flask app with CORS, routes, static serving
│   ├── config.py                # Paths, supported models, validation constraints
│   └── services/
│       ├── __init__.py
│       ├── validation.py        # Strict server-side request validation
│       └── model_service.py     # Live inference, SHAP/LIME, metrics (503 if artifacts missing)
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
├── tests/
│   └── test_heartcheck.py       # Unit & API integration tests
├── requirements.txt
└── README.md
```

---

## How to Run

1. Install dependencies (inside your virtual environment if desired):

   ```bash
   pip install -r requirements.txt
   ```

2. *(Optional — trained artifacts are already in `models/`)* Re-run the ML training & evaluation pipeline from `heart-xai/`:

   ```bash
   python -m ml.train
   ```

3. Start the Flask backend (which also serves the frontend at `/`):

   ```bash
   python -m backend.app
   ```

4. Open the app in your browser at:

   ```text
   http://127.0.0.1:5000
   ```

5. Run the automated test suite:

   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Model Evaluation Summary (7 Everyday Features Only)

Evaluated on the held-out stratified 20% test set (`n = 200`; `84` no disease, `116` disease) from `data/heart.csv` (`1,000` total rows, `0` duplicates, `53` invalid `serumcholestrol == 0` rows median-imputed inside the training pipeline):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Best Tuned Hyperparameters |
|---|---:|---:|---:|---:|---:|---|
| **Decision Tree (Default)** | **92.5%** | **94.7%** | **92.2%** | **93.4%** | **0.9855** | `max_depth=6`, `criterion='entropy'`, `min_samples_split=10`, `min_samples_leaf=2`, `class_weight='balanced'`, cholesterol monotonicity enabled |
| Logistic Regression | 81.5% | 82.6% | 86.2% | 84.4% | 0.9098 | `C=0.1`, `penalty='l1'`, `solver='liblinear'`, `class_weight='balanced'` |

- **Default model:** `decision_tree` (higher test ROC-AUC: `0.9855` vs `0.9098`).
- **Observed limitations:**
  1. Only **7 non-clinical everyday questions** are used (excluding ECG `restingrelectro`, stress-test `maxheartrate`, `oldpeak`, `slope`, and `noofmajorvessels`), so the model has less diagnostic context than a hospital clinical evaluation.
  2. `53` rows in `data/heart.csv` had `serumcholestrol = 0`; all 53 are labeled positive. Zero is treated as missing and imputed from training data, and the inspection output reports the target distribution for these rows. This data-quality pattern can distort the training reference and is not evidence that zero cholesterol is a risk factor. A few non-zero rows also fall slightly outside the public form's `100–600 mg/dl` range (`7` rows `< 100`, `5` rows `601–602`).
  3. Because the Decision Tree is depth-limited (`max_depth=6`), some features (such as `age`, `exang`, and `fbs`) received `0.0` mean `|SHAP|` importance when other splits dominated.
  4. Training enforces a non-negative cholesterol coefficient for Logistic Regression and a monotonic cholesterol constraint for the Decision Tree, so increasing cholesterol cannot lower either model's predicted positive-class probability while the other inputs stay fixed. Local SHAP/LIME attributions are still comparisons with a reference/local approximation; they do not describe the effect of changing only one answer. The explanation view now includes an explicit cholesterol what-if comparison and labels the output scale. Evaluation metrics retain six decimal places so the website rounds each displayed value only once.

---

## Single-Config Form Fields

All 7 form fields are defined in one file: `frontend/config/fields.js` (`HeartCheck.FIELDS_CONFIG`).

| # | Field (`name`) | Type | Allowed Values / Range | Medical Term |
|---|---|---|---|---|
| 1 | `age` | `number` (integer) | `1` – `120` years | `age` |
| 2 | `sex` | `radio` | `"female"`, `"male"` | `sex` / `gender` |
| 3 | `cp` | `radio` | `"typical"`, `"atypical"`, `"non_anginal"`, `"asymptomatic"` | `cp` / `chestpain` |
| 4 | `exang` | `radio` | `"no"`, `"yes"` | `exang` / `exerciseangia` |
| 5 | `trestbps` | `number` | `70` – `250` mm Hg | `trestbps` / `restingBP` |
| 6 | `chol` | `number` | `100` – `600` mg/dl | `chol` / `serumcholestrol` |
| 7 | `fbs` | `radio` | `"no"`, `"yes"` | `fbs` / `fastingbloodsugar` |

---

## Backend API Contract (JSON Request & Response Formats)

Base URL: `http://127.0.0.1:5000/api` (or `/api` when served by Flask).

### Common Error Responses

- **Validation Error (`HTTP 400`):** `{"error": "validation_error", "message": "...", "fields": {...}}`
- **Model Not Trained Yet (`HTTP 503`):** `{"error": "model_not_trained", "message": "..."}` (returned whenever any artifact in `models/` is missing)

### Endpoints

1. **`GET /api/health`** -> `200`: `{"status": "ok", "models_trained": true}`
2. **`POST /api/predict`** -> takes `{ age, sex, cp, exang, trestbps, chol, fbs, model }`, returns `{"label": "Lower Risk" | "Higher Risk", "probability": float, "model": string}`
3. **`POST /api/explain`** -> takes same body as `/api/predict`, returns `{"model", "prediction_probability", "base_value", "shap_scale", "lime_scale", "cholesterol_sensitivity", "shap": [...], "lime": [...]}`. SHAP contributions for Logistic Regression are on the log-odds scale; Decision Tree contributions are on the probability scale. `cholesterol_sensitivity` compares the model output at cholesterol values 25 mg/dL below and above the submitted value, with the other six answers fixed. Feature attributions are reference-relative explanations, not cause-and-effect claims.
4. **`GET /api/metrics`** -> returns `{"default_model": "decision_tree", "models": {"logistic_regression": {...}, "decision_tree": {...}}}` with `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion_matrix`, `roc_curve`, `classification_report`, and `best_params`.
5. **`GET /api/shap/global`** -> returns global mean `|SHAP|` importance per plain-language feature for both models.

