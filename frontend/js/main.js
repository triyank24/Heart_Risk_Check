/**
 * Main UI controller for HeartCheck AI.
 *
 * Dynamically builds the 7-question form from HeartCheck.FIELDS_CONFIG,
 * handles client-side validation, manages loading/503/error states, and
 * coordinates live /api/predict, /api/explain, /api/metrics, and /api/shap/global calls.
 */
(function (global) {
  "use strict";

  const { FIELDS_CONFIG, MODELS_CONFIG, api, charts } = global.HeartCheck;

  const state = {
    predictionModel: "auto",
    metricsModel: "decision_tree",
    defaultModel: null,
    activeXaiMethod: "shap",
    lastValidAnswers: null,
    lastExplainResponse: null,
    metricsData: null,
    globalShapData: null,
    isSubmitting: false,
  };

  // DOM references
  const dom = {};

  function cacheDom() {
    dom.form = document.getElementById("risk-form");
    dom.fieldsRoot = document.getElementById("dynamic-form-fields");
    dom.errorSummary = document.getElementById("form-error-summary");
    dom.submitBtn = document.getElementById("submit-btn");
    dom.sampleBtn = document.getElementById("sample-btn");
    dom.resetBtn = document.getElementById("reset-btn");

    dom.modelSelect = document.getElementById("model-select");
    dom.defaultModelHint = document.getElementById("default-model-hint");
    dom.activeModelBadge = document.getElementById("active-model-badge");
    dom.resultContainer = document.getElementById("result-state-container");
    dom.explanationContainer = document.getElementById("explanation-state-container");

    dom.toggleShap = document.getElementById("toggle-shap");
    dom.toggleLime = document.getElementById("toggle-lime");

    dom.metricsContainer = document.getElementById("metrics-state-container");
    dom.accuracyTabs = Array.from(document.querySelectorAll("[data-metrics-model]"));
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // --- Dynamic Form Builder (Single Config Driven) ---

  function renderFormFields() {
    dom.fieldsRoot.innerHTML = "";

    FIELDS_CONFIG.forEach((field, index) => {
      const group = document.createElement("div");
      group.className = "field-group";
      group.dataset.fieldName = field.name;

      const labelId = `label-${field.name}`;
      const hintId = `hint-${field.name}`;
      const errId = `error-${field.name}`;

      if (field.type === "number") {
        const label = document.createElement("label");
        label.className = "field-label";
        label.setAttribute("for", `input-${field.name}`);
        label.id = labelId;
        label.textContent = `${index + 1}. ${field.label}`;
        group.appendChild(label);
      } else {
        const legendLabel = document.createElement("div");
        legendLabel.className = "field-label";
        legendLabel.id = labelId;
        legendLabel.textContent = `${index + 1}. ${field.label}`;
        group.appendChild(legendLabel);
      }

      const hint = document.createElement("p");
      hint.className = "field-hint";
      hint.id = hintId;
      hint.textContent = field.plainHint;
      group.appendChild(hint);

      const med = document.createElement("p");
      med.className = "field-medical";
      med.textContent = `Medical term: ${field.medicalTerm}`;
      group.appendChild(med);

      if (field.type === "number") {
        const wrap = document.createElement("div");
        wrap.className = "input-with-unit";

        const input = document.createElement("input");
        input.type = "number";
        input.id = `input-${field.name}`;
        input.name = field.name;
        input.className = "text-input";
        input.placeholder = field.placeholder || "";
        input.min = field.range.min;
        input.max = field.range.max;
        input.step = field.range.step || "any";
        input.setAttribute("aria-describedby", `${hintId} ${errId}`);
        input.addEventListener("input", () => clearFieldError(field.name));
        wrap.appendChild(input);

        if (field.unit) {
          const unitSpan = document.createElement("span");
          unitSpan.className = "unit-tag";
          unitSpan.textContent = field.unit;
          wrap.appendChild(unitSpan);
        }

        group.appendChild(wrap);
      } else if (field.type === "select") {
        const select = document.createElement("select");
        select.id = `input-${field.name}`;
        select.name = field.name;
        select.className = "select-input";
        select.setAttribute("aria-labelledby", labelId);
        select.setAttribute("aria-describedby", `${hintId} ${errId}`);

        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "Select an option...";
        select.appendChild(emptyOpt);

        (field.options || []).forEach((opt) => {
          const optionEl = document.createElement("option");
          optionEl.value = opt.value;
          optionEl.textContent = opt.medicalLabel
            ? `${opt.label} (${opt.medicalLabel})`
            : opt.label;
          select.appendChild(optionEl);
        });

        select.addEventListener("change", () => clearFieldError(field.name));
        group.appendChild(select);
      } else if (field.type === "radio") {
        const radioGroup = document.createElement("div");
        radioGroup.className =
          field.options && field.options.length === 2
            ? "radio-group radio-group-two"
            : "radio-group";
        radioGroup.setAttribute("role", "radiogroup");
        radioGroup.setAttribute("aria-labelledby", labelId);
        radioGroup.setAttribute("aria-describedby", `${hintId} ${errId}`);

        (field.options || []).forEach((opt) => {
          const optLabel = document.createElement("label");
          optLabel.className = "radio-option";

          const radio = document.createElement("input");
          radio.type = "radio";
          radio.name = field.name;
          radio.value = opt.value;

          radio.addEventListener("change", () => {
            updateRadioSelectionStyles(radioGroup);
            clearFieldError(field.name);
          });

          const textWrap = document.createElement("span");
          textWrap.className = "radio-label-content";

          const mainText = document.createElement("span");
          mainText.textContent = opt.label;
          textWrap.appendChild(mainText);

          if (opt.medicalLabel) {
            const medSub = document.createElement("span");
            medSub.className = "radio-medical-note";
            medSub.textContent = opt.medicalLabel;
            textWrap.appendChild(medSub);
          }

          optLabel.appendChild(radio);
          optLabel.appendChild(textWrap);
          radioGroup.appendChild(optLabel);
        });

        group.appendChild(radioGroup);
      }

      const errorEl = document.createElement("div");
      errorEl.id = errId;
      errorEl.className = "field-error hidden";
      errorEl.setAttribute("role", "alert");
      group.appendChild(errorEl);

      dom.fieldsRoot.appendChild(group);
    });
  }

  function updateRadioSelectionStyles(radioGroup) {
    const labels = radioGroup.querySelectorAll(".radio-option");
    labels.forEach((lbl) => {
      const input = lbl.querySelector("input[type='radio']");
      lbl.classList.toggle("selected", Boolean(input && input.checked));
    });
  }

  function readFormValues() {
    const values = {};
    FIELDS_CONFIG.forEach((field) => {
      if (field.type === "radio") {
        const checked = dom.form.querySelector(`input[name="${field.name}"]:checked`);
        values[field.name] = checked ? checked.value : "";
      } else {
        const el = document.getElementById(`input-${field.name}`);
        values[field.name] = el ? el.value.trim() : "";
      }
    });
    return values;
  }

  // --- Client-Side Validation ---

  function validateFormValues(rawValues) {
    const errors = {};
    const parsed = {};

    FIELDS_CONFIG.forEach((field) => {
      const raw = rawValues[field.name];

      if (field.type === "number") {
        if (raw === "" || raw === null || raw === undefined) {
          errors[field.name] = `Please enter your ${field.label.toLowerCase().replace("?", "")}.`;
          return;
        }
        const num = Number(raw);
        if (!Number.isFinite(num)) {
          errors[field.name] = "Please enter a valid number.";
          return;
        }
        if (field.range.integerOnly && !Number.isInteger(num)) {
          errors[field.name] = "Please enter a whole number.";
          return;
        }
        if (num < field.range.min || num > field.range.max) {
          const unitText = field.unit ? ` ${field.unit}` : "";
          errors[field.name] =
            `Must be between ${field.range.min} and ${field.range.max}${unitText}.`;
          return;
        }
        parsed[field.name] = field.range.integerOnly ? parseInt(raw, 10) : num;
      } else {
        const allowedValues = (field.options || []).map((o) => o.value);
        if (!raw || !allowedValues.includes(raw)) {
          errors[field.name] = "Please choose one of the options above.";
          return;
        }
        parsed[field.name] = raw;
      }
    });

    return {
      isValid: Object.keys(errors).length === 0,
      errors,
      parsed,
    };
  }

  function clearFieldError(fieldName) {
    const group = dom.fieldsRoot.querySelector(`[data-field-name="${fieldName}"]`);
    if (!group) return;
    group.classList.remove("has-error");
    const errEl = document.getElementById(`error-${fieldName}`);
    if (errEl) {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
    const input = document.getElementById(`input-${fieldName}`);
    if (input) {
      input.removeAttribute("aria-invalid");
    }
  }

  function clearAllErrors() {
    FIELDS_CONFIG.forEach((f) => clearFieldError(f.name));
    dom.errorSummary.innerHTML = "";
    dom.errorSummary.classList.add("hidden");
  }

  function displayFieldErrors(errors) {
    clearAllErrors();
    const errorEntries = Object.entries(errors);
    if (errorEntries.length === 0) return;

    const listItems = errorEntries
      .map(([fieldName, msg]) => {
        const group = dom.fieldsRoot.querySelector(`[data-field-name="${fieldName}"]`);
        if (group) {
          group.classList.add("has-error");
        }
        const errEl = document.getElementById(`error-${fieldName}`);
        if (errEl) {
          errEl.textContent = msg;
          errEl.classList.remove("hidden");
        }
        const input = document.getElementById(`input-${fieldName}`);
        if (input) {
          input.setAttribute("aria-invalid", "true");
        }
        const cfg = FIELDS_CONFIG.find((f) => f.name === fieldName);
        const label = cfg ? cfg.label : fieldName;
        return `<li><strong>${escapeHtml(label)}</strong>: ${escapeHtml(msg)}</li>`;
      })
      .join("");

    dom.errorSummary.innerHTML = `
      <strong>Please check ${errorEntries.length} ${
        errorEntries.length === 1 ? "answer" : "answers"
      } before continuing:</strong>
      <ul>${listItems}</ul>
    `;
    dom.errorSummary.classList.remove("hidden");
  }

  // --- Shared Status Renderers (Never Fake Data) ---

  function renderStatusBanner(container, type, title, bodyText) {
    if (type === "loading") {
      container.innerHTML = `
        <div class="status-banner status-loading">
          <span class="spinner" aria-hidden="true"></span>
          <div>
            <h3>${escapeHtml(title)}</h3>
            <p>${escapeHtml(bodyText)}</p>
          </div>
        </div>
      `;
      return;
    }

    const cssClass = type === "untrained" ? "status-untrained" : "status-error";
    container.innerHTML = `
      <div class="status-banner ${cssClass}" role="alert">
        <div>
          <h3>${escapeHtml(title)}</h3>
          <p>${escapeHtml(bodyText)}</p>
        </div>
      </div>
    `;
  }

  function handleApiFailure(container, err, contextLabel) {
    if (err instanceof api.ApiError && err.type === "model_not_trained") {
      renderStatusBanner(
        container,
        "untrained",
        "The model isn't trained yet",
        `${err.message} No prediction or placeholder data is shown until real models are trained on data/heart.csv.`
      );
      return;
    }

    if (err instanceof api.ApiError && err.type === "network_error") {
      renderStatusBanner(
        container,
        "error",
        `Backend unavailable (${contextLabel})`,
        err.message
      );
      return;
    }

    renderStatusBanner(
      container,
      "error",
      `Could not load ${contextLabel}`,
      err && err.message ? err.message : "An unexpected error occurred."
    );
  }

  // --- Prediction & Explanation Flow ---

  async function runPredictionAndExplanation(answers) {
    if (state.isSubmitting) return;
    state.isSubmitting = true;
    dom.submitBtn.disabled = true;

    const payload = {
      ...answers,
      model: state.predictionModel,
    };

    renderStatusBanner(
      dom.resultContainer,
      "loading",
      "Estimating risk...",
      "Sending your answers to the Python backend."
    );
    renderStatusBanner(
      dom.explanationContainer,
      "loading",
      "Computing SHAP & LIME explanations...",
      "Calculating how each answer contributed."
    );

    const [predictResult, explainResult] = await Promise.allSettled([
      api.predict(payload),
      api.explain(payload),
    ]);

    state.isSubmitting = false;
    dom.submitBtn.disabled = false;

    if (predictResult.status === "fulfilled") {
      renderPredictionResult(predictResult.value);
    } else {
      const err = predictResult.reason;
      if (err instanceof api.ApiError && err.type === "validation_error" && err.fields) {
        displayFieldErrors(err.fields);
      }
      handleApiFailure(dom.resultContainer, err, "risk estimate");
    }

    if (explainResult.status === "fulfilled") {
      state.lastExplainResponse = explainResult.value;
      renderExplanationView();
    } else {
      state.lastExplainResponse = null;
      charts.destroyChart("explanation");
      handleApiFailure(dom.explanationContainer, explainResult.reason, "explanation");
    }
  }

  function renderPredictionResult(data) {
    const prob = Number(data.probability || 0);
    const pct = Math.round(prob * 100);
    const isHigher = data.label === "Higher Risk";
    const modelName =
      (MODELS_CONFIG[data.model] && MODELS_CONFIG[data.model].label) || data.model;

    const badgeClass = isHigher ? "risk-badge-higher" : "risk-badge-lower";
    const fillClass = isHigher ? "probability-fill-higher" : "probability-fill-lower";
    const symbol = isHigher ? "▲" : "✓";

    if (dom.activeModelBadge) {
      dom.activeModelBadge.textContent = data.auto_selected
        ? `Best model: ${modelName}`
        : `Manual: ${modelName}`;
    }

    const plainExplanation = isHigher
      ? `Based on patterns in clinical heart disease data, your combination of answers aligns more closely with the higher-risk group (${pct}% estimated probability).`
      : `Based on patterns in clinical heart disease data, your combination of answers aligns more closely with the lower-risk group (${pct}% estimated probability).`;

    dom.resultContainer.innerHTML = `
      <div class="risk-badge ${badgeClass}">
        <span aria-hidden="true">${symbol}</span>
        <span>${escapeHtml(data.label)}</span>
      </div>

      <div class="probability-row">
        <span>Estimated risk probability</span>
        <span class="probability-value">${pct}%</span>
      </div>

      <div
        class="probability-track"
        role="progressbar"
        aria-valuenow="${pct}"
        aria-valuemin="0"
        aria-valuemax="100"
        aria-label="Estimated heart disease probability"
      >
        <div class="probability-fill ${fillClass}" style="width: ${pct}%"></div>
      </div>

      <p class="result-summary-text">${escapeHtml(plainExplanation)}</p>

      <div class="result-disclaimer-box">
        <strong>Next step &amp; disclaimer:</strong> Only a qualified doctor can evaluate your
        real cardiovascular health using physical exams and clinical tests. If you have chest pain
        or health concerns, please consult a healthcare professional. This result is educational
        only and is not stored.
      </div>
    `;
  }

  function renderExplanationView() {
    const data = state.lastExplainResponse;
    if (!data) return;

    const method = state.activeXaiMethod;
    const items = method === "shap" ? data.shap : data.lime;
    const methodLabel = method.toUpperCase();
    const comparison = data.cholesterol_sensitivity;

    if (!Array.isArray(items) || items.length === 0) {
      renderStatusBanner(
        dom.explanationContainer,
        "error",
        `No ${methodLabel} details returned`,
        "The backend did not include feature contributions for this explanation method."
      );
      return;
    }

    const sorted = [...items].sort(
      (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)
    );

    const factorRows = sorted
      .map((item) => {
        const isNeutral = item.direction === "neutral" || Math.abs(Number(item.contribution)) < 1e-4;
        const raises = !isNeutral && (item.direction === "raises" || Number(item.contribution) > 0);
        const pillClass = isNeutral
          ? "factor-pill-neutral"
          : raises
          ? "factor-pill-higher"
          : "factor-pill-lower";
        const pillText = isNeutral
          ? "— No local effect"
          : raises
          ? "▲ Model estimate up"
          : "▼ Model estimate down";
        return `
          <li class="factor-item">
            <div>
              <strong>${escapeHtml(item.feature_name)}</strong>:
              <span>${escapeHtml(item.display_value)}</span>
              <p class="factor-desc">${escapeHtml(item.description || "")}</p>
            </div>
            <span class="factor-pill ${pillClass}">${pillText}</span>
          </li>
        `;
      })
      .join("");

    dom.explanationContainer.innerHTML = `
      ${comparison ? `<div class="xai-explainer-box"><strong>Cholesterol what-if (model only)</strong><p>${escapeHtml(comparison.description)}</p><p>This changes cholesterol by itself; it is not a medical risk estimate.</p></div>` : ""}
      <div class="chart-legend-strip">
        <span class="legend-item">
          <span class="swatch swatch-teal" aria-hidden="true"></span>
          <span>← Model estimate lower (teal)</span>
        </span>
        <span class="legend-item">
          <span class="swatch swatch-orange" aria-hidden="true"></span>
          <span>Model estimate higher → (orange)</span>
        </span>
      </div>
      <div class="chart-wrap">
        <canvas id="explanation-chart" aria-label="${methodLabel} feature contribution chart"></canvas>
      </div>
      <ul class="factor-list">${factorRows}</ul>
    `;

    const canvas = document.getElementById("explanation-chart");
    charts.renderExplanationChart(canvas, sorted, methodLabel, data.shap_scale);
  }

  // --- Model Accuracy Section ---

  async function loadModelAccuracySection() {
    renderStatusBanner(
      dom.metricsContainer,
      "loading",
      "Loading model evaluation metrics...",
      "Fetching real test-set metrics from /api/metrics."
    );

    const [metricsRes, globalShapRes] = await Promise.allSettled([
      api.getMetrics(),
      api.getGlobalShap(),
    ]);

    if (metricsRes.status === "rejected") {
      handleApiFailure(dom.metricsContainer, metricsRes.reason, "model metrics");
      return;
    }

    state.metricsData = metricsRes.value;
    state.globalShapData = globalShapRes.status === "fulfilled" ? globalShapRes.value : null;

    if (state.metricsData && state.metricsData.default_model) {
      state.defaultModel = state.metricsData.default_model;
      setMetricsModel(state.defaultModel);
      const bestLabel =
        (MODELS_CONFIG[state.defaultModel] && MODELS_CONFIG[state.defaultModel].label) ||
        state.defaultModel;
      dom.defaultModelHint.textContent = `Preferable model: ${bestLabel} (highest ROC-AUC)`;
      if (dom.activeModelBadge && state.predictionModel === "auto") {
        dom.activeModelBadge.textContent = `Best model: ${bestLabel}`;
      }
    }

    renderMetricsDashboard();
  }

  function renderMetricsDashboard() {
    const metricsData = state.metricsData;
    if (!metricsData || !metricsData.models) return;

    const modelKey = state.metricsModel;
    const modelMetrics = metricsData.models[modelKey];
    if (!modelMetrics) return;

    const pct = (val) => `${(Number(val || 0) * 100).toFixed(1)}%`;
    const cm = modelMetrics.confusion_matrix || [
      [0, 0],
      [0, 0],
    ];
    const tn = cm[0][0];
    const fp = cm[0][1];
    const fn = cm[1][0];
    const tp = cm[1][1];

    dom.metricsContainer.innerHTML = `
      <div class="metrics-tiles-grid">
        <div class="metric-tile">
          <div class="metric-tile-label">Accuracy</div>
          <div class="metric-tile-value">${pct(modelMetrics.accuracy)}</div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">Precision</div>
          <div class="metric-tile-value">${pct(modelMetrics.precision)}</div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">Recall (Sensitivity)</div>
          <div class="metric-tile-value">${pct(modelMetrics.recall)}</div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">F1 Score</div>
          <div class="metric-tile-value">${pct(modelMetrics.f1)}</div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">ROC-AUC</div>
          <div class="metric-tile-value">${Number(modelMetrics.roc_auc || 0).toFixed(3)}</div>
        </div>
      </div>

      <div class="accuracy-charts-grid">
        <div class="card chart-card">
          <h3>Logistic Regression vs Decision Tree</h3>
          <p class="chart-card-sub">Test-set comparison across all 5 evaluation metrics.</p>
          <div class="chart-wrap">
            <canvas id="comparison-chart" aria-label="Model comparison bar chart"></canvas>
          </div>
        </div>

        <div class="card chart-card">
          <h3>ROC Curve</h3>
          <p class="chart-card-sub">Shows how well each model separates higher vs lower risk.</p>
          <div class="chart-wrap">
            <canvas id="roc-chart" aria-label="ROC curve chart"></canvas>
          </div>
        </div>
      </div>

      <div class="accuracy-charts-grid">
        <div class="card chart-card">
          <h3>Confusion Matrix (${escapeHtml(MODELS_CONFIG[modelKey].label)})</h3>
          <p class="chart-card-sub">Counts of right and wrong predictions on the held-out test set.</p>
          <table class="cm-table">
            <thead>
              <tr>
                <th>Actual \\ Predicted</th>
                <th>Predicted Lower Risk</th>
                <th>Predicted Higher Risk</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Actual No Disease</th>
                <td class="cm-cell-good">${tn} (True Negative)</td>
                <td class="cm-cell-miss">${fp} (False Positive)</td>
              </tr>
              <tr>
                <th>Actual Disease</th>
                <td class="cm-cell-miss">${fn} (False Negative)</td>
                <td class="cm-cell-good">${tp} (True Positive)</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="card chart-card">
          <h3>Global SHAP Feature Importance</h3>
          <p class="chart-card-sub">Which of the 7 questions mattered most overall for this model.</p>
          <div id="global-shap-container">
            <div class="chart-wrap">
              <canvas id="global-shap-chart" aria-label="Global SHAP importance chart"></canvas>
            </div>
          </div>
        </div>
      </div>
    `;

    charts.renderModelComparisonChart(
      document.getElementById("comparison-chart"),
      metricsData.models
    );
    charts.renderRocCurveChart(document.getElementById("roc-chart"), metricsData.models);

    const globalItems =
      state.globalShapData &&
      state.globalShapData.models &&
      state.globalShapData.models[modelKey];

    if (Array.isArray(globalItems) && globalItems.length > 0) {
      charts.renderGlobalShapChart(
        document.getElementById("global-shap-chart"),
        globalItems
      );
    } else {
      const wrap = document.getElementById("global-shap-container");
      if (wrap) {
        wrap.innerHTML = `
          <div class="empty-state">
            <p class="empty-text">Global SHAP importance data is not available for this model.</p>
          </div>
        `;
      }
    }
  }

  // --- Actions & Sync ---

  function setMetricsModel(modelId) {
    if (!MODELS_CONFIG[modelId]) return;
    state.metricsModel = modelId;

    dom.accuracyTabs.forEach((btn) => {
      const active = btn.dataset.metricsModel === modelId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    if (state.metricsData) {
      renderMetricsDashboard();
    }
  }

  function setPredictionModel(modelMode, rerunIfSubmitted) {
    if (modelMode !== "auto" && !MODELS_CONFIG[modelMode]) return;
    state.predictionModel = modelMode;
    dom.modelSelect.value = modelMode;

    if (modelMode !== "auto") {
      setMetricsModel(modelMode);
    } else if (state.defaultModel) {
      setMetricsModel(state.defaultModel);
    }

    if (rerunIfSubmitted && state.lastValidAnswers) {
      runPredictionAndExplanation(state.lastValidAnswers);
    }
  }

  function fillSamplePerson() {
    clearAllErrors();
    FIELDS_CONFIG.forEach((field) => {
      const val = field.sampleValue;
      if (field.type === "radio") {
        const target = dom.form.querySelector(
          `input[name="${field.name}"][value="${val}"]`
        );
        if (target) {
          target.checked = true;
          const radioGroup = target.closest(".radio-group");
          if (radioGroup) updateRadioSelectionStyles(radioGroup);
        }
      } else {
        const el = document.getElementById(`input-${field.name}`);
        if (el) el.value = val;
      }
    });
  }

  function resetAll() {
    dom.form.reset();
    clearAllErrors();
    dom.form.querySelectorAll(".radio-group").forEach(updateRadioSelectionStyles);

    state.lastValidAnswers = null;
    state.lastExplainResponse = null;
    charts.destroyChart("explanation");

    dom.resultContainer.innerHTML = `
      <div class="empty-state">
        <p class="empty-title">Ready when you are</p>
        <p class="empty-text">
          Fill out the 7 questions on the left (or click <strong>Use a sample person</strong>)
          and press <strong>Check my risk</strong> to request a live estimate from the backend.
        </p>
      </div>
    `;

    dom.explanationContainer.innerHTML = `
      <div class="empty-state">
        <p class="empty-title">Explanation appears after your check</p>
        <p class="empty-text">
          Once a trained model runs your prediction, a diverging bar chart will show which
          factors lowered (teal, left) or raised (orange, right) the estimate.
        </p>
      </div>
    `;
  }

  function bindEvents() {
    dom.form.addEventListener("submit", (e) => {
      e.preventDefault();
      const raw = readFormValues();
      const validation = validateFormValues(raw);

      if (!validation.isValid) {
        displayFieldErrors(validation.errors);
        const firstInvalid = dom.fieldsRoot.querySelector(".has-error input, .has-error select");
        if (firstInvalid) firstInvalid.focus();
        return;
      }

      clearAllErrors();
      state.lastValidAnswers = validation.parsed;
      runPredictionAndExplanation(validation.parsed);
    });

    dom.sampleBtn.addEventListener("click", fillSamplePerson);
    dom.resetBtn.addEventListener("click", resetAll);

    dom.modelSelect.addEventListener("change", (e) => {
      setPredictionModel(e.target.value, true);
    });

    dom.accuracyTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        setMetricsModel(btn.dataset.metricsModel);
      });
    });

    [dom.toggleShap, dom.toggleLime].forEach((btn) => {
      btn.addEventListener("click", () => {
        const method = btn.dataset.xai;
        state.activeXaiMethod = method;

        [dom.toggleShap, dom.toggleLime].forEach((b) => {
          const isSelected = b.dataset.xai === method;
          b.classList.toggle("active", isSelected);
          b.setAttribute("aria-pressed", String(isSelected));
        });

        if (state.lastExplainResponse) {
          renderExplanationView();
        }
      });
    });
  }

  function init() {
    cacheDom();
    renderFormFields();
    bindEvents();
    loadModelAccuracySection();
  }

  document.addEventListener("DOMContentLoaded", init);
})(window);
