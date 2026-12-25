import { useEffect, useState } from "react";
import { Award, CheckCircle2 } from "lucide-react";
import { apiClient } from "../services/api";
import { RocCurveSvg } from "../components/RocCurveSvg";
import type { EvaluationMetricsResponse } from "../types/api";

export function ModelAnalyticsPage() {
  const [metrics, setMetrics] = useState<EvaluationMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    apiClient
      .getMetrics()
      .then((data) => {
        if (active) setMetrics(data);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load model metrics");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return <div className="card-surface p-8 text-center text-sm text-slate-600">Loading model analytics...</div>;
  }

  if (error || !metrics) {
    return (
      <div className="card-surface border-red-200 bg-red-50 p-6 text-sm text-red-800">
        {error || "Metrics unavailable."}
      </div>
    );
  }

  const modelList = Object.values(metrics.models);
  const selected = metrics.models[metrics.selected_model];
  const cm = selected.confusion_matrix;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Model Analytics & Comparison</h1>
        <p className="mt-1 text-sm text-slate-600">
          5-fold Stratified Cross-Validation on the training split (n=
          {metrics.split_summary.train_records}) and held-out evaluation on the stratified test
          split (n={metrics.split_summary.test_records}).
        </p>
      </div>

      {/* Selection callout */}
      <div className="card-surface flex flex-col gap-3 border-l-4 border-l-teal-600 p-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <Award className="mt-0.5 h-6 w-6 shrink-0 text-teal-700" aria-hidden="true" />
          <div>
            <div className="text-sm font-bold text-slate-900">
              Selected Model: {metrics.selected_model_display_name}
            </div>
            <div className="text-xs text-slate-600">{metrics.selection_criterion}</div>
          </div>
        </div>
        <div className="text-xs font-semibold text-teal-800">
          Test ROC-AUC: {selected.test_metrics.roc_auc.toFixed(4)} · Macro F1:{" "}
          {selected.test_metrics.f1_macro.toFixed(4)}
        </div>
      </div>

      {/* Comparison Table */}
      <div className="card-surface overflow-x-auto p-6">
        <h2 className="text-base font-bold text-slate-900">
          Cross-Validation & Held-Out Test Performance
        </h2>
        <table className="mt-4 w-full min-w-[700px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-xs uppercase tracking-wider text-slate-500">
              <th className="py-3 pr-4">Model</th>
              <th className="py-3 px-3">CV ROC-AUC</th>
              <th className="py-3 px-3">CV Macro F1</th>
              <th className="py-3 px-3">Test Acc</th>
              <th className="py-3 px-3">Test Precision</th>
              <th className="py-3 px-3">Test Recall</th>
              <th className="py-3 px-3">Test F1</th>
              <th className="py-3 px-3">Test Macro F1</th>
              <th className="py-3 pl-3">Test ROC-AUC</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {modelList.map((m) => {
              const isSelected = m.model_key === metrics.selected_model;
              return (
                <tr key={m.model_key} className={isSelected ? "bg-teal-50/50 font-semibold" : ""}>
                  <td className="py-3.5 pr-4 text-slate-900">
                    <div className="flex items-center gap-2">
                      {isSelected && <CheckCircle2 className="h-4 w-4 text-teal-700" />}
                      <span>{m.display_name}</span>
                    </div>
                  </td>
                  <td className="py-3.5 px-3">
                    {m.cv_metrics.roc_auc_mean.toFixed(3)} ± {m.cv_metrics.roc_auc_std.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-3">{m.cv_metrics.f1_macro_mean.toFixed(3)}</td>
                  <td className="py-3.5 px-3">{(m.test_metrics.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-3">{m.test_metrics.precision.toFixed(3)}</td>
                  <td className="py-3.5 px-3">{m.test_metrics.recall.toFixed(3)}</td>
                  <td className="py-3.5 px-3">{m.test_metrics.f1_score.toFixed(3)}</td>
                  <td className="py-3.5 px-3">{m.test_metrics.f1_macro.toFixed(3)}</td>
                  <td className="py-3.5 pl-3 text-teal-800">{m.test_metrics.roc_auc.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* ROC Curve + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">Test Set ROC Curve Comparison</h2>
          <p className="mt-1 text-xs text-slate-500">
            Interactive SVG view of true positive vs. false positive trade-offs across thresholds.
          </p>
          <div className="mt-4">
            <RocCurveSvg models={modelList} selectedKey={metrics.selected_model} />
          </div>
        </div>

        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">
            Confusion Matrix — {selected.display_name}
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Held-out test set breakdown (n={metrics.split_summary.test_records}).
          </p>
          <div className="mt-5 grid grid-cols-2 gap-3 text-center">
            <div className="rounded-xl border border-sky-200 bg-sky-50 p-4">
              <div className="text-xs font-semibold text-sky-800">True Negative (0 → 0)</div>
              <div className="mt-1 text-3xl font-bold text-slate-900">{cm[0][0]}</div>
            </div>
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
              <div className="text-xs font-semibold text-amber-800">False Positive (0 → 1)</div>
              <div className="mt-1 text-3xl font-bold text-slate-900">{cm[0][1]}</div>
            </div>
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
              <div className="text-xs font-semibold text-amber-800">False Negative (1 → 0)</div>
              <div className="mt-1 text-3xl font-bold text-slate-900">{cm[1][0]}</div>
            </div>
            <div className="rounded-xl border border-teal-200 bg-teal-50 p-4">
              <div className="text-xs font-semibold text-teal-800">True Positive (1 → 1)</div>
              <div className="mt-1 text-3xl font-bold text-slate-900">{cm[1][1]}</div>
            </div>
          </div>

          <div className="mt-5 rounded-xl bg-slate-50 p-4">
            <div className="text-xs font-semibold text-slate-700">Classification Report</div>
            <pre className="mt-2 overflow-x-auto text-xs text-slate-700">
              {selected.classification_report_text}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
