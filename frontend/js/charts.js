/**
 * Chart.js visualization helpers for HeartCheck AI.
 *
 * Renders charts strictly from real backend API responses (never fake data).
 */
(function (global) {
  "use strict";

  const chartInstances = new Map();

  const COLORS = {
    teal: "#0d9488",
    tealSoft: "rgba(13, 148, 136, 0.85)",
    orange: "#ea580c",
    orangeSoft: "rgba(234, 88, 12, 0.85)",
    blue: "#0284c7",
    blueSoft: "rgba(2, 132, 199, 0.85)",
    indigo: "#4f46e5",
    slate: "#64748b",
    grid: "#e2e8f0",
    text: "#0f172a",
  };

  function destroyChart(key) {
    const existing = chartInstances.get(key);
    if (existing) {
      existing.destroy();
      chartInstances.delete(key);
    }
  }

  function ensureChartLib() {
    return typeof global.Chart !== "undefined";
  }

  /**
   * Render diverging horizontal bar chart for SHAP or LIME local explanation.
   * Bars show relative model-score contributions, not clinical risk changes.
   */
  function renderExplanationChart(canvas, items, methodLabel, shapScale) {
    if (!canvas || !ensureChartLib() || !Array.isArray(items) || items.length === 0) {
      return;
    }

    destroyChart("explanation");

    const sorted = [...items].sort(
      (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)
    );

    const labels = sorted.map((item) => item.feature_name);
    const values = sorted.map((item) => Number(item.contribution) || 0);
    const colors = values.map((v) =>
      Math.abs(v) < 1e-4 ? "rgba(100, 116, 139, 0.5)" : v > 0 ? COLORS.orangeSoft : COLORS.tealSoft
    );
    const borders = values.map((v) =>
      Math.abs(v) < 1e-4 ? COLORS.slate : v > 0 ? COLORS.orange : COLORS.teal
    );

    const maxAbs = Math.max(...values.map((v) => Math.abs(v)), 0.05);
    const axisBound = Number((maxAbs * 1.18).toFixed(3));

    const chart = new global.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: methodLabel === "SHAP" && shapScale === "log_odds"
              ? "SHAP contribution (log-odds)"
              : methodLabel === "SHAP"
              ? "SHAP contribution (probability)"
              : "LIME local model weight",
            data: values,
            backgroundColor: colors,
            borderColor: borders,
            borderWidth: 1.5,
            borderRadius: 6,
            barThickness: 22,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label(ctx) {
                const item = sorted[ctx.dataIndex];
                const val = Number(item.contribution).toFixed(4);
                const dir =
                  Math.abs(item.contribution) < 1e-4
                    ? "Neutral effect"
                    : item.contribution > 0
                    ? "Moves model score up"
                    : "Moves model score down";
                return `${dir} (${val >= 0 ? "+" : ""}${val}) — Value: ${item.display_value}`;
              },
            },
          },
        },
        scales: {
          x: {
            min: -axisBound,
            max: axisBound,
            grid: {
              color: (ctx) => (ctx.tick && ctx.tick.value === 0 ? "#475569" : COLORS.grid),
              lineWidth: (ctx) => (ctx.tick && ctx.tick.value === 0 ? 1.5 : 1),
            },
            ticks: {
              color: COLORS.slate,
              font: { family: "Inter, sans-serif", size: 11 },
            },
            title: {
              display: true,
              text: methodLabel === "SHAP" && shapScale === "log_odds"
                ? "← Lower log-odds   |   Higher log-odds →"
                : methodLabel === "SHAP"
                ? "← Lower probability   |   Higher probability →"
                : "← Lower local weight   |   Higher local weight →",
              color: COLORS.text,
              font: { family: "Inter, sans-serif", size: 12, weight: "600" },
            },
          },
          y: {
            grid: { display: false },
            ticks: {
              color: COLORS.text,
              font: { family: "Inter, sans-serif", size: 12, weight: "500" },
            },
          },
        },
      },
    });

    chartInstances.set("explanation", chart);
  }

  /**
   * Render comparison bar chart across Accuracy, Precision, Recall, F1, ROC-AUC.
   */
  function renderModelComparisonChart(canvas, modelsData) {
    if (!canvas || !ensureChartLib() || !modelsData) {
      return;
    }

    const lr = modelsData.logistic_regression;
    const dt = modelsData.decision_tree;
    if (!lr || !dt) {
      return;
    }

    destroyChart("comparison");

    const metricKeys = ["accuracy", "precision", "recall", "f1", "roc_auc"];
    const labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"];

    const chart = new global.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Logistic Regression",
            data: metricKeys.map((k) => Number(((lr[k] || 0) * 100).toFixed(1))),
            backgroundColor: COLORS.tealSoft,
            borderColor: COLORS.teal,
            borderWidth: 1.5,
            borderRadius: 6,
          },
          {
            label: "Decision Tree",
            data: metricKeys.map((k) => Number(((dt[k] || 0) * 100).toFixed(1))),
            backgroundColor: COLORS.blueSoft,
            borderColor: COLORS.blue,
            borderWidth: 1.5,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "top",
            labels: {
              color: COLORS.text,
              font: { family: "Inter, sans-serif", size: 12, weight: "600" },
            },
          },
          tooltip: {
            callbacks: {
              label(ctx) {
                return `${ctx.dataset.label}: ${ctx.parsed.y}%`;
              },
            },
          },
        },
        scales: {
          y: {
            min: 0,
            max: 100,
            grid: { color: COLORS.grid },
            ticks: {
              color: COLORS.slate,
              callback: (v) => `${v}%`,
            },
          },
          x: {
            grid: { display: false },
            ticks: {
              color: COLORS.text,
              font: { family: "Inter, sans-serif", size: 12 },
            },
          },
        },
      },
    });

    chartInstances.set("comparison", chart);
  }

  /**
   * Render ROC curves for both models using real FPR/TPR coordinates.
   */
  function renderRocCurveChart(canvas, modelsData) {
    if (!canvas || !ensureChartLib() || !modelsData) {
      return;
    }

    const lr = modelsData.logistic_regression;
    const dt = modelsData.decision_tree;
    if (!lr || !dt || !lr.roc_curve || !dt.roc_curve) {
      return;
    }

    destroyChart("roc");

    const toPoints = (curve) =>
      (curve.fpr || []).map((x, idx) => ({
        x: Number(x),
        y: Number((curve.tpr || [])[idx] || 0),
      }));

    const chart = new global.Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        datasets: [
          {
            label: `Logistic Regression (AUC ${Number(lr.roc_auc || 0).toFixed(3)})`,
            data: toPoints(lr.roc_curve),
            borderColor: COLORS.teal,
            backgroundColor: "rgba(13, 148, 136, 0.1)",
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.15,
            fill: false,
          },
          {
            label: `Decision Tree (AUC ${Number(dt.roc_auc || 0).toFixed(3)})`,
            data: toPoints(dt.roc_curve),
            borderColor: COLORS.blue,
            backgroundColor: "rgba(2, 132, 199, 0.1)",
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.15,
            fill: false,
          },
          {
            label: "Random guess (AUC 0.500)",
            data: [
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ],
            borderColor: "#94a3b8",
            borderDash: [6, 6],
            borderWidth: 1.5,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "top",
            labels: {
              color: COLORS.text,
              font: { family: "Inter, sans-serif", size: 12 },
            },
          },
        },
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 1,
            title: {
              display: true,
              text: "False Positive Rate",
              color: COLORS.text,
            },
            grid: { color: COLORS.grid },
          },
          y: {
            type: "linear",
            min: 0,
            max: 1,
            title: {
              display: true,
              text: "True Positive Rate (Recall)",
              color: COLORS.text,
            },
            grid: { color: COLORS.grid },
          },
        },
      },
    });

    chartInstances.set("roc", chart);
  }

  /**
   * Render global mean |SHAP| feature importance bar chart.
   */
  function renderGlobalShapChart(canvas, items) {
    if (!canvas || !ensureChartLib() || !Array.isArray(items) || items.length === 0) {
      return;
    }

    destroyChart("globalShap");

    const sorted = [...items].sort((a, b) => b.mean_abs_shap - a.mean_abs_shap);

    const chart = new global.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: sorted.map((d) => d.feature_name),
        datasets: [
          {
            label: "Mean |SHAP| impact",
            data: sorted.map((d) => Number(d.mean_abs_shap)),
            backgroundColor: COLORS.blueSoft,
            borderColor: COLORS.blue,
            borderWidth: 1.5,
            borderRadius: 6,
            barThickness: 20,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
        },
        scales: {
          x: {
            beginAtZero: true,
            grid: { color: COLORS.grid },
            title: {
              display: true,
              text: "Average absolute SHAP impact across test data",
              color: COLORS.text,
            },
          },
          y: {
            grid: { display: false },
            ticks: { color: COLORS.text },
          },
        },
      },
    });

    chartInstances.set("globalShap", chart);
  }

  global.HeartCheck = global.HeartCheck || {};
  global.HeartCheck.charts = {
    destroyChart,
    renderExplanationChart,
    renderModelComparisonChart,
    renderRocCurveChart,
    renderGlobalShapChart,
  };
})(window);
