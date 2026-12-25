import type {
  EdaSummaryResponse,
  EvaluationMetricsResponse,
  FeatureImportanceResponse,
  HealthStatus,
  ModelInfo,
  PredictionInputPayload,
  PredictionResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") || "";

export function buildApiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(buildApiUrl(path), {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });

  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    try {
      const errBody = await res.json();
      if (typeof errBody?.detail === "string") {
        message = errBody.detail;
      }
      if (Array.isArray(errBody?.errors) && errBody.errors.length > 0) {
        const details = errBody.errors
          .map((e: { field?: string; message?: string }) => `${e.field}: ${e.message}`)
          .join("; ");
        message = `${message} (${details})`;
      }
    } catch {
      // keep generic status message
    }
    throw new Error(message);
  }

  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => fetchJson<HealthStatus>("/health"),
  getModelInfo: () => fetchJson<ModelInfo>("/model-info"),
  getMetrics: () => fetchJson<EvaluationMetricsResponse>("/api/metrics"),
  getFeatureImportance: () => fetchJson<FeatureImportanceResponse>("/api/feature-importance"),
  getEdaSummary: () => fetchJson<EdaSummaryResponse>("/api/eda"),
  predict: (payload: PredictionInputPayload) =>
    fetchJson<PredictionResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getChartUrl: (chartName: string) => buildApiUrl(`/api/charts/${chartName}`),
};
