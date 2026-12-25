import { BookOpen, Database, Scale, ShieldAlert } from "lucide-react";
import { DisclaimerBanner } from "../components/DisclaimerBanner";

export function AboutResponsibleAiPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">About & Responsible AI</h1>
        <p className="mt-1 text-sm text-slate-600">
          Dataset provenance, modeling methodology, known limitations, and ethical safeguards for
          this educational machine-learning project.
        </p>
      </div>

      <DisclaimerBanner />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="card-surface space-y-3 p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <Database className="h-5 w-5 text-cyan-700" aria-hidden="true" />
            <h2 className="text-lg font-bold">Dataset Source & Attribution</h2>
          </div>
          <p className="text-sm leading-relaxed text-slate-600">
            This demonstration uses the <strong>Cleveland subset</strong> (303 records, 13 input
            features) of the official UCI Heart Disease dataset (ID 45), collected in 1988 by
            Janosi, Steinbrunn, Pfisterer, and Detrano and shared under the{" "}
            <strong>CC BY 4.0</strong> license.
          </p>
          <p className="text-xs text-slate-500">
            Source:{" "}
            <a
              href="https://archive.ics.uci.edu/dataset/45/heart+disease"
              target="_blank"
              rel="noreferrer"
              className="font-medium text-teal-700 underline"
            >
              https://archive.ics.uci.edu/dataset/45/heart+disease
            </a>
          </p>
        </section>

        <section className="card-surface space-y-3 p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <BookOpen className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <h2 className="text-lg font-bold">Modeling Methodology</h2>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
            <li>
              Binary target: original UCI <code>num</code>=0 mapped to Class 0; <code>num</code>{" "}
              1–4 mapped to Class 1.
            </li>
            <li>Stratified 80/20 train/test split with fixed random seed 42.</li>
            <li>
              Missing values (4 in <code>ca</code>, 2 in <code>thal</code>) imputed strictly inside
              scikit-learn <code>ColumnTransformer</code> fitted only on training folds.
            </li>
            <li>
              Three candidate models (Logistic Regression, Random Forest, Gradient Boosting) tuned
              via 5-fold Stratified CV using ROC-AUC, Macro F1, Precision, and Recall.
            </li>
          </ul>
        </section>

        <section className="card-surface space-y-3 p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <ShieldAlert className="h-5 w-5 text-amber-600" aria-hidden="true" />
            <h2 className="text-lg font-bold">Key Dataset & Model Limitations</h2>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
            <li>
              <strong>Small &amp; Historical Cohort:</strong> Only 303 patients collected in the
              late 1980s at a single institution (Cleveland Clinic); medical practice, populations,
              and diagnostics have changed substantially since then.
            </li>
            <li>
              <strong>Limited Representativeness &amp; Demographic Bias:</strong> The Cleveland
              cohort is skewed toward older males (~68% male) and lacks geographic, ethnic, and
              socioeconomic diversity.
            </li>
            <li>
              <strong>Probability Calibration Limits:</strong> With 242 training rows and 61 test
              rows, predicted probabilities have wide statistical uncertainty and are not
              calibrated for clinical decision thresholds.
            </li>
            <li>
              <strong>Test Metrics ≠ Clinical Validity:</strong> High retrospective test ROC-AUC on
              61 historical records does not demonstrate clinical safety, prospective efficacy, or
              generalizability to real-world patients.
            </li>
          </ul>
        </section>

        <section className="card-surface space-y-3 p-6">
          <div className="flex items-center gap-2 text-slate-900">
            <Scale className="h-5 w-5 text-sky-700" aria-hidden="true" />
            <h2 className="text-lg font-bold">Ethical &amp; Privacy Considerations</h2>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
            <li>
              <strong>Not a Diagnostic Tool:</strong> Model outputs represent statistical pattern
              matching on historical dataset features—never a diagnosis, medical advice, or future
              health outcome prediction.
            </li>
            <li>
              <strong>No Causation Claims:</strong> Feature importance and local attributions reflect
              correlations in the 303-record sample, not causal mechanisms.
            </li>
            <li>
              <strong>Zero Data Retention:</strong> The FastAPI backend processes inputs strictly in
              memory, stores no personal health information, and avoids logging prediction payloads.
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
}
