import { useEffect, useState } from "react";
import { AlertCircle, Sparkles } from "lucide-react";
import { apiClient } from "../services/api";
import type { FeatureImportanceResponse } from "../types/api";

export function ExplainabilityPage() {
  const [data, setData] = useState<FeatureImportanceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    apiClient
      .getFeatureImportance()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load explainability data");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return <div className="card-surface p-8 text-center text-sm text-slate-600">Loading explainability insights...</div>;
  }

  if (error || !data) {
    return (
      <div className="card-surface border-red-200 bg-red-50 p-6 text-sm text-red-800">
        {error || "Explainability data unavailable."}
      </div>
    );
  }

  const maxGlobal = Math.max(...data.global_importance.map((d) => d.importance), 0.01);
  const maxPerm = Math.max(...data.permutation_importance.map((d) => Math.max(0, d.importance_mean)), 0.01);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Model Explainability</h1>
        <p className="mt-1 text-sm text-slate-600">
          Global feature importance, test-set permutation importance (30 repeats on ROC-AUC), and
          how local SHAP attributions work for <strong>{data.model_display_name}</strong>.
        </p>
      </div>

      <div className="card-surface border-l-4 border-l-cyan-600 bg-cyan-50/40 p-4 text-sm text-slate-700">
        <div className="flex items-start gap-2.5">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-cyan-700" aria-hidden="true" />
          <div>
            <span className="font-semibold text-slate-900">Association vs. Causation: </span>
            {data.causation_notice}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Global Importance */}
        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">Global Feature Importance</h2>
          <p className="mt-1 text-xs text-slate-500">
            Aggregated absolute model weights / split importance across the 13 raw UCI features.
          </p>
          <div className="mt-4 space-y-3">
            {data.global_importance.map((item) => {
              const pct = Math.max(4, (item.importance / maxGlobal) * 100);
              return (
                <div key={item.feature}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-medium text-slate-700">{item.display_name}</span>
                    <span className="font-semibold text-sky-700">
                      {(item.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full bg-sky-600" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Permutation Importance */}
        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">
            Permutation Importance (Test Set ROC-AUC Drop)
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Measures mean ROC-AUC decrease when each feature is randomly shuffled across 30 trials.
          </p>
          <div className="mt-4 space-y-3">
            {data.permutation_importance.map((item) => {
              const clamped = Math.max(0, item.importance_mean);
              const pct = Math.max(2, (clamped / maxPerm) * 100);
              return (
                <div key={item.feature}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-medium text-slate-700">{item.display_name}</span>
                    <span className="font-semibold text-teal-700">
                      {item.importance_mean.toFixed(4)} ± {item.importance_std.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full bg-teal-600" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Rendered Comparison Chart & Local Explanation Overview */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="card-surface p-6 lg:col-span-7">
          <h2 className="text-base font-bold text-slate-900">Combined Importance Chart</h2>
          <img
            src={apiClient.getChartUrl("feature-importance.png")}
            alt="Global and permutation feature importance chart"
            className="mt-3 w-full rounded-xl border border-slate-100"
          />
        </div>
        <div className="card-surface flex flex-col justify-between p-6 lg:col-span-5">
          <div className="space-y-3">
            <div className="flex items-center gap-2 text-teal-800">
              <Sparkles className="h-5 w-5" aria-hidden="true" />
              <h2 className="text-base font-bold text-slate-900">
                Local Explanation (SHAP Attribution)
              </h2>
            </div>
            <p className="text-sm leading-relaxed text-slate-600">
              For every prediction submitted on the <strong>Prediction Demo</strong> page, the API
              computes additive local feature contributions relative to the training dataset
              baseline. For linear models, exact Linear SHAP computes{" "}
              <code>w · (z − E[z])</code> across encoded features and sums them back to each of the
              13 raw UCI inputs.
            </p>
            <p className="text-sm leading-relaxed text-slate-600">
              Positive contributions push the model score toward Class 1 (disease indicator pattern
              present in the UCI coding), while negative contributions push toward Class 0.
            </p>
          </div>
          <div className="mt-4 rounded-xl bg-sky-50 p-4 text-xs text-slate-600">
            Note: One-hot encoded categories (such as <code>cp</code>, <code>thal</code>, and{" "}
            <code>slope</code>) can behave differently across subcategories even when their aggregated
            importance appears moderate.
          </div>
        </div>
      </div>
    </div>
  );
}
