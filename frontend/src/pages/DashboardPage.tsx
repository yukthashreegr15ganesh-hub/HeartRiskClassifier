import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, CheckCircle2, Database, Layers, ShieldCheck } from "lucide-react";
import { apiClient } from "../services/api";
import { MetricCard } from "../components/MetricCard";
import type { EdaSummaryResponse, EvaluationMetricsResponse, ModelInfo } from "../types/api";

export function DashboardPage() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [metrics, setMetrics] = useState<EvaluationMetricsResponse | null>(null);
  const [eda, setEda] = useState<EdaSummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    Promise.all([apiClient.getModelInfo(), apiClient.getMetrics(), apiClient.getEdaSummary()])
      .then(([info, evalData, edaData]) => {
        if (!active) return;
        setModelInfo(info);
        setMetrics(evalData);
        setEda(edaData);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load dashboard data");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="card-surface p-8 text-center text-sm text-slate-600">
        Loading UCI dataset statistics and trained model metrics...
      </div>
    );
  }

  if (error || !modelInfo || !metrics || !eda) {
    return (
      <div className="card-surface border-red-200 bg-red-50 p-6 text-sm text-red-800">
        Unable to load dashboard artifacts: {error || "Backend data unavailable."}
      </div>
    );
  }

  const selectedEval = metrics.models[metrics.selected_model];
  const noIndCount = eda.target_distribution.binary_target["0_no_disease_indicator"] ?? 0;
  const indCount = eda.target_distribution.binary_target["1_disease_indicator_present"] ?? 0;
  const total = eda.dataset.records || 1;
  const noPct = ((noIndCount / total) * 100).toFixed(1);
  const yesPct = ((indCount / total) * 100).toFixed(1);

  return (
    <div className="space-y-6">
      {/* Hero overview */}
      <section className="card-surface overflow-hidden bg-gradient-to-r from-white via-sky-50/60 to-teal-50/70 p-6 sm:p-8">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-3">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-100 px-3 py-1 text-xs font-semibold text-teal-800">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Educational Supervised Classification Demo
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Heart Risk Classification Demo
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              An end-to-end machine learning showcase built on the official{" "}
              <strong className="text-slate-800">UCI Heart Disease (Cleveland)</strong> dataset (
              {eda.dataset.records} historical records, {eda.dataset.features} features), featuring
              leak-free preprocessing pipelines, stratified cross-validation, model comparison,
              and local explainability.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                to="/predict"
                className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-teal-800"
              >
                Try Prediction Demo
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                to="/analytics"
                className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-sky-50"
              >
                Explore Model Analytics
              </Link>
            </div>
          </div>

          <div className="rounded-xl border border-sky-100 bg-white/90 p-4 text-xs text-slate-600 shadow-sm lg:w-80">
            <div className="font-semibold text-slate-800">Selected Final Pipeline</div>
            <div className="mt-1 text-base font-bold text-teal-700">
              {modelInfo.selected_model_name}
            </div>
            <dl className="mt-3 space-y-1.5 border-t border-slate-100 pt-2.5">
              <div className="flex justify-between">
                <dt>Train / Test Split</dt>
                <dd className="font-medium text-slate-800">
                  {metrics.split_summary.train_records} / {metrics.split_summary.test_records} (Stratified)
                </dd>
              </div>
              <div className="flex justify-between">
                <dt>Selection Metric</dt>
                <dd className="font-medium text-slate-800">5-Fold CV ROC-AUC</dd>
              </div>
              <div className="flex justify-between">
                <dt>CV ROC-AUC</dt>
                <dd className="font-medium text-slate-800">
                  {selectedEval.cv_metrics.roc_auc_mean.toFixed(3)} ± {selectedEval.cv_metrics.roc_auc_std.toFixed(3)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt>Random Seed</dt>
                <dd className="font-medium text-slate-800">{modelInfo.random_seed}</dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      {/* Top KPI cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Dataset Records"
          value={eda.dataset.records}
          subtitle={`${eda.dataset.features} features · ${eda.validation.total_missing_cells} missing cells imputed in CV`}
          accent="sky"
        />
        <MetricCard
          label="Test ROC-AUC"
          value={selectedEval.test_metrics.roc_auc.toFixed(3)}
          subtitle={`${modelInfo.selected_model_name} (n=${metrics.split_summary.test_records} test)`}
          accent="teal"
        />
        <MetricCard
          label="Test Macro F1"
          value={selectedEval.test_metrics.f1_macro.toFixed(3)}
          subtitle={`Accuracy: ${(selectedEval.test_metrics.accuracy * 100).toFixed(1)}% · Recall: ${(selectedEval.test_metrics.recall * 100).toFixed(1)}%`}
          accent="cyan"
        />
        <MetricCard
          label="Duplicate Rows"
          value={eda.validation.exact_duplicate_rows}
          subtitle="Verified schema & UCI domain ranges"
          accent="slate"
        />
      </section>

      {/* Target distribution & Data quality */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="card-surface p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <Database className="h-5 w-5 text-cyan-700" aria-hidden="true" />
            <h2 className="text-lg font-bold">Binary Target Balance (Cleveland n={eda.dataset.records})</h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Original UCI target <code>num</code> (0–4) mapped to binary classification: 0 = No
            disease indicator; 1–4 = Disease indicator present.
          </p>

          <div className="mt-5 space-y-4">
            <div>
              <div className="mb-1 flex justify-between text-sm">
                <span className="font-medium text-slate-700">Class 0 — No Disease Indicator</span>
                <span className="font-semibold text-sky-700">
                  {noIndCount} ({noPct}%)
                </span>
              </div>
              <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-sky-500" style={{ width: `${noPct}%` }} />
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-sm">
                <span className="font-medium text-slate-700">Class 1 — Disease Indicator Present (num 1–4)</span>
                <span className="font-semibold text-teal-700">
                  {indCount} ({yesPct}%)
                </span>
              </div>
              <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-teal-600" style={{ width: `${yesPct}%` }} />
              </div>
            </div>

            <div className="rounded-xl bg-sky-50/70 p-4 text-xs text-slate-600">
              <div className="font-semibold text-slate-800">Original Severity Counts (num 0–4)</div>
              <div className="mt-2 grid grid-cols-5 gap-2 text-center">
                {Object.entries(eda.target_distribution.original_num_0_to_4).map(([k, v]) => (
                  <div key={k} className="rounded-lg border border-sky-100 bg-white py-2">
                    <div className="text-[11px] text-slate-500">num={k}</div>
                    <div className="font-bold text-slate-800">{v}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="card-surface p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <Layers className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <h2 className="text-lg font-bold">Preprocessing & Leakage Safeguards</h2>
          </div>
          <ul className="mt-4 space-y-2.5 text-sm text-slate-600">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
              <span>{eda.missing_value_strategy.observation}</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
              <span>{modelInfo.preprocessing.numeric_strategy}</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
              <span>{modelInfo.preprocessing.categorical_strategy}</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
              <span>
                All transformations run inside a single scikit-learn <code>Pipeline</code> fitted
                exclusively on training folds.
              </span>
            </li>
          </ul>
        </div>
      </section>

      {/* Key backend-generated charts */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">Target Distribution (EDA)</h2>
          <img
            src={apiClient.getChartUrl("target-balance.png")}
            alt="UCI Cleveland target balance chart"
            className="mt-3 w-full rounded-xl border border-slate-100"
          />
        </div>
        <div className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900">Confusion Matrix — {modelInfo.selected_model_name}</h2>
          <img
            src={apiClient.getChartUrl("confusion-matrix.png")}
            alt="Test set confusion matrix"
            className="mt-3 w-full rounded-xl border border-slate-100"
          />
        </div>
      </section>
    </div>
  );
}
