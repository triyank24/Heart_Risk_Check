/**
 * Real API client for HeartCheck AI.
 *
 * Calls /api/predict, /api/explain, /api/metrics, and /api/shap/global.
 * Never fabricates or returns hardcoded predictions, explanations, or metrics.
 */
(function (global) {
  "use strict";

  function resolveApiBaseUrl() {
    if (global.HEARTCHECK_API_BASE) {
      return String(global.HEARTCHECK_API_BASE).replace(/\/+$/, "");
    }
    const { protocol, hostname, port } = global.location;
    if (protocol.startsWith("http") && (port === "5000" || (!port && hostname !== ""))) {
      return "/api";
    }
    return "http://127.0.0.1:5000/api";
  }

  class ApiError extends Error {
    constructor(type, message, details = {}) {
      super(message);
      this.name = "ApiError";
      this.type = type; // "model_not_trained" | "validation_error" | "network_error" | "server_error"
      this.status = details.status || null;
      this.fields = details.fields || null;
    }
  }

  async function requestJson(endpoint, options = {}) {
    const baseUrl = resolveApiBaseUrl();
    const url = `${baseUrl}${endpoint}`;

    let response;
    try {
      response = await fetch(url, {
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {}),
        },
        ...options,
      });
    } catch (_networkErr) {
      throw new ApiError(
        "network_error",
        "Cannot reach the HeartCheck AI Python backend. Make sure the backend server is running at http://127.0.0.1:5000."
      );
    }

    let data = null;
    try {
      data = await response.json();
    } catch (_parseErr) {
      data = null;
    }

    if (response.ok) {
      return data;
    }

    if (response.status === 503 && data && data.error === "model_not_trained") {
      throw new ApiError(
        "model_not_trained",
        data.message || "The model isn't trained yet.",
        { status: 503 }
      );
    }

    if (response.status === 400 && data && data.error === "validation_error") {
      throw new ApiError(
        "validation_error",
        data.message || "Please check your inputs.",
        { status: 400, fields: data.fields || {} }
      );
    }

    const fallbackMsg =
      (data && data.message) || `Backend returned an unexpected error (HTTP ${response.status}).`;
    throw new ApiError("server_error", fallbackMsg, { status: response.status });
  }

  const api = {
    ApiError,
    resolveApiBaseUrl,

    predict(payload) {
      return requestJson("/predict", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },

    explain(payload) {
      return requestJson("/explain", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },

    getMetrics() {
      return requestJson("/metrics", { method: "GET" });
    },

    getGlobalShap() {
      return requestJson("/shap/global", { method: "GET" });
    },
  };

  global.HeartCheck = global.HeartCheck || {};
  global.HeartCheck.api = api;
})(window);
