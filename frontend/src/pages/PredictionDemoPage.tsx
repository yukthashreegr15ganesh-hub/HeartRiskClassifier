import { useState, type FormEvent } from "react";
import { Activity, RotateCcw, ShieldAlert, Sparkles } from "lucide-react";
import { apiClient } from "../services/api";
import { DisclaimerBanner } from "../components/DisclaimerBanner";
import type { PredictionInputPayload, PredictionResponse } from "../types/api";

const DEFAULT_VALUES: PredictionInputPayload = {
  age: 54,
  sex: 1,
  cp: 3,
  trestbps: 130,
  chol: 246,
  fbs: 0,
  restecg: 0,
  thalach: 152,
  exang: 0,
  oldpeak: 1.0,
  slope: 2,
  ca: 0,
  thal: 3,
};

const PRESET_HIGHER_PATTERN: PredictionInputPayload = {
  age: 62,
  sex: 1,
  cp: 4,
  trestbps: 150,
  chol: 276,
  fbs: 0,
  restecg: 2,
  thalach: 118,
  exang: 1,
  oldpeak: 2.6,
  slope: 2,
  ca: 2,
  thal: 7,
};

interface ValidationErrors {
  [key: string]: string;
}

function validateInputs(values: PredictionInputPayload): ValidationErrors {
  const errs: ValidationErrors = {};
  if (!Number.isFinite(values.age) || values.age < 18 || values.age > 110) {
    errs.age = "Age must be between 18 and 110 years.";
  }
  if (!Number.isFinite(values.trestbps) || values.trestbps < 60 || values.trestbps > 240) {
    errs.trestbps = "Resting blood pressure must be between 60 and 240 mm Hg.";
  }
  if (!Number.isFinite(values.chol) || values.chol < 80 || values.chol > 650) {
    errs.chol = "Serum cholesterol must be between 80 and 650 mg/dl.";
  }
  if (!Number.isFinite(values.thalach) || values.thalach < 50 || values.thalach > 230) {
    errs.thalach = "Maximum heart rate must be between 50 and 230 bpm.";
  }
  if (!Number.isFinite(values.oldpeak) || values.oldpeak < 0 || values.oldpeak > 10) {
    errs.oldpeak = "ST depression (oldpeak) must be between 0.0 and 10.0.";
  }
  if (![0, 1].includes(values.sex)) errs.sex = "Select 0 or 1.";
  if (![1, 2, 3, 4].includes(values.cp)) errs.cp = "Select 1–4.";
  if (![0, 1].includes(values.fbs)) errs.fbs = "Select 0 or 1.";
  if (![0, 1, 2].includes(values.restecg)) errs.restecg = "Select 0–2.";
  if (![0, 1].includes(values.exang)) errs.exang = "Select 0 or 1.";
  if (![1, 2, 3].includes(values.slope)) errs.slope = "Select 1–3.";
  if (![0, 1, 2, 3].includes(values.ca)) errs.ca = "Select 0–3.";
  if (![3, 6, 7].includes(values.thal)) errs.thal = "Select 3, 6, or 7.";
  return errs;
}

export function PredictionDemoPage() {
  const [form, setForm] = useState<PredictionInputPayload>(DEFAULT_VALUES);
  const [fieldErrors, setFieldErrors] = useState<ValidationErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const handleNumberChange = (key: keyof PredictionInputPayload, raw: string) => {
    const num = raw === "" ? NaN : Number(raw);
    setForm((prev) => ({ ...prev, [key]: num }));
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setApiError(null);
    const errs = validateInputs(form);
    if (Object.keys(errs).length > 0) {
      setFieldErrors(errs);
      return;
    }

    setSubmitting(true);
    try {
      const resp = await apiClient.predict(form);
      setResult(resp);
    } catch (err: unknown) {
      setApiError(err instanceof Error ? err.message : "Prediction request failed");
    } finally {
      setSubmitting(false);
    }
  };

  const probYesPct = result ? (result.probability_indicator_present * 100).toFixed(1) : "0.0";
  const probNoPct = result ? (result.probability_no_indicator * 100).toFixed(1) : "0.0";
  const maxAbsContrib = result
    ? Math.max(...result.explanation.top_contributions.map((c) => c.abs_contribution), 0.01)
    : 1;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Interactive Prediction Demo</h1>
          <p className="mt-1 text-sm text-slate-600">
            Test hypothetical UCI Cleveland feature combinations and inspect local feature
            attributions. Inputs are processed ephemerally and never saved.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => {
              setForm(DEFAULT_VALUES);
              setFieldErrors({});
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-sky-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Sample: Lower Pattern
          </button>
          <button
            type="button"
            onClick={() => {
              setForm(PRESET_HIGHER_PATTERN);
              setFieldErrors({});
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-teal-200 bg-teal-50 px-3 py-2 text-xs font-semibold text-teal-800 hover:bg-teal-100"
          >
            <Activity className="h-3.5 w-3.5" />
            Sample: Higher Pattern
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Form */}
        <form
          onSubmit={handleSubmit}
          noValidate
          className="card-surface space-y-5 p-6 lg:col-span-7"
          aria-label="UCI Heart Disease feature input form"
        >
          <h2 className="text-base font-bold text-slate-900">
            13 UCI Cleveland Dataset Input Features
          </h2>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {/* Age */}
            <div>
              <label htmlFor="age" className="block text-xs font-semibold text-slate-700">
                Age (years, 18–110)
              </label>
              <input
                id="age"
                name="age"
                type="number"
                step="1"
                value={Number.isNaN(form.age) ? "" : form.age}
                onChange={(e) => handleNumberChange("age", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              />
              {fieldErrors.age && <p className="mt-1 text-xs text-red-600">{fieldErrors.age}</p>}
            </div>

            {/* Sex */}
            <div>
              <label htmlFor="sex" className="block text-xs font-semibold text-slate-700">
                Sex (dataset coding)
              </label>
              <select
                id="sex"
                name="sex"
                value={form.sex}
                onChange={(e) => handleNumberChange("sex", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={1}>1 — Male</option>
                <option value={0}>0 — Female</option>
              </select>
            </div>

            {/* cp */}
            <div>
              <label htmlFor="cp" className="block text-xs font-semibold text-slate-700">
                Chest Pain Category (cp)
              </label>
              <select
                id="cp"
                name="cp"
                value={form.cp}
                onChange={(e) => handleNumberChange("cp", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={1}>1 — Typical angina</option>
                <option value={2}>2 — Atypical angina</option>
                <option value={3}>3 — Non-anginal pain</option>
                <option value={4}>4 — Asymptomatic</option>
              </select>
            </div>

            {/* trestbps */}
            <div>
              <label htmlFor="trestbps" className="block text-xs font-semibold text-slate-700">
                Resting Blood Pressure (mm Hg, 60–240)
              </label>
              <input
                id="trestbps"
                name="trestbps"
                type="number"
                step="1"
                value={Number.isNaN(form.trestbps) ? "" : form.trestbps}
                onChange={(e) => handleNumberChange("trestbps", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              />
              {fieldErrors.trestbps && (
                <p className="mt-1 text-xs text-red-600">{fieldErrors.trestbps}</p>
              )}
            </div>

            {/* chol */}
            <div>
              <label htmlFor="chol" className="block text-xs font-semibold text-slate-700">
                Serum Cholesterol (mg/dl, 80–650)
              </label>
              <input
                id="chol"
                name="chol"
                type="number"
                step="1"
                value={Number.isNaN(form.chol) ? "" : form.chol}
                onChange={(e) => handleNumberChange("chol", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              />
              {fieldErrors.chol && <p className="mt-1 text-xs text-red-600">{fieldErrors.chol}</p>}
            </div>

            {/* fbs */}
            <div>
              <label htmlFor="fbs" className="block text-xs font-semibold text-slate-700">
                Fasting Blood Sugar &gt; 120 mg/dl (fbs)
              </label>
              <select
                id="fbs"
                name="fbs"
                value={form.fbs}
                onChange={(e) => handleNumberChange("fbs", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={0}>0 — False (&le; 120 mg/dl)</option>
                <option value={1}>1 — True (&gt; 120 mg/dl)</option>
              </select>
            </div>

            {/* restecg */}
            <div>
              <label htmlFor="restecg" className="block text-xs font-semibold text-slate-700">
                Resting ECG Result (restecg)
              </label>
              <select
                id="restecg"
                name="restecg"
                value={form.restecg}
                onChange={(e) => handleNumberChange("restecg", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={0}>0 — Normal</option>
                <option value={1}>1 — ST-T wave abnormality</option>
                <option value={2}>2 — Left ventricular hypertrophy</option>
              </select>
            </div>

            {/* thalach */}
            <div>
              <label htmlFor="thalach" className="block text-xs font-semibold text-slate-700">
                Max Heart Rate Achieved (50–230)
              </label>
              <input
                id="thalach"
                name="thalach"
                type="number"
                step="1"
                value={Number.isNaN(form.thalach) ? "" : form.thalach}
                onChange={(e) => handleNumberChange("thalach", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              />
              {fieldErrors.thalach && (
                <p className="mt-1 text-xs text-red-600">{fieldErrors.thalach}</p>
              )}
            </div>

            {/* exang */}
            <div>
              <label htmlFor="exang" className="block text-xs font-semibold text-slate-700">
                Exercise Induced Angina (exang)
              </label>
              <select
                id="exang"
                name="exang"
                value={form.exang}
                onChange={(e) => handleNumberChange("exang", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={0}>0 — No</option>
                <option value={1}>1 — Yes</option>
              </select>
            </div>

            {/* oldpeak */}
            <div>
              <label htmlFor="oldpeak" className="block text-xs font-semibold text-slate-700">
                ST Depression (oldpeak, 0.0–10.0)
              </label>
              <input
                id="oldpeak"
                name="oldpeak"
                type="number"
                step="0.1"
                value={Number.isNaN(form.oldpeak) ? "" : form.oldpeak}
                onChange={(e) => handleNumberChange("oldpeak", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              />
              {fieldErrors.oldpeak && (
                <p className="mt-1 text-xs text-red-600">{fieldErrors.oldpeak}</p>
              )}
            </div>

            {/* slope */}
            <div>
              <label htmlFor="slope" className="block text-xs font-semibold text-slate-700">
                Peak Exercise ST Slope (slope)
              </label>
              <select
                id="slope"
                name="slope"
                value={form.slope}
                onChange={(e) => handleNumberChange("slope", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={1}>1 — Upsloping</option>
                <option value={2}>2 — Flat</option>
                <option value={3}>3 — Downsloping</option>
              </select>
            </div>

            {/* ca */}
            <div>
              <label htmlFor="ca" className="block text-xs font-semibold text-slate-700">
                Major Vessels Colored (ca, 0–3)
              </label>
              <select
                id="ca"
                name="ca"
                value={form.ca}
                onChange={(e) => handleNumberChange("ca", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={0}>0 vessels</option>
                <option value={1}>1 vessel</option>
                <option value={2}>2 vessels</option>
                <option value={3}>3 vessels</option>
              </select>
            </div>

            {/* thal */}
            <div className="sm:col-span-2">
              <label htmlFor="thal" className="block text-xs font-semibold text-slate-700">
                Thalassemia Stress Test Result (thal)
              </label>
              <select
                id="thal"
                name="thal"
                value={form.thal}
                onChange={(e) => handleNumberChange("thal", e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
              >
                <option value={3}>3 — Normal</option>
                <option value={6}>6 — Fixed defect</option>
                <option value={7}>7 — Reversable defect</option>
              </select>
            </div>
          </div>

          {apiError && (
            <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-700">
              {apiError}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-xl bg-gradient-to-r from-teal-700 to-cyan-700 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:from-teal-800 hover:to-cyan-800 disabled:opacity-60"
          >
            {submitting ? "Running Educational Classification..." : "Run Educational Classification"}
          </button>
        </form>

        {/* Results & Local Explanation */}
        <div className="space-y-5 lg:col-span-5">
          {!result ? (
            <div className="card-surface flex h-full flex-col justify-center p-6 text-center">
              <Sparkles className="mx-auto h-10 w-10 text-cyan-600" aria-hidden="true" />
              <h2 className="mt-3 text-base font-bold text-slate-900">
                Submit Demo Parameters to View Output
              </h2>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                The trained pipeline will compute an estimated dataset pattern score and a local
                feature attribution breakdown showing how each input pushes the score relative to
                the training baseline.
              </p>
            </div>
          ) : (
            <>
              <div className="card-surface p-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Demo Classifier Output
                  </span>
                  <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-xs font-semibold text-sky-800">
                    {result.model_name}
                  </span>
                </div>

                <div
                  className={`mt-3 rounded-xl border p-4 ${
                    result.predicted_class === 1
                      ? "border-teal-200 bg-teal-50/70 text-teal-950"
                      : "border-sky-200 bg-sky-50/70 text-sky-950"
                  }`}
                >
                  <div className="text-lg font-bold">{result.predicted_label}</div>
                  <div className="mt-1 text-xs font-medium opacity-80">{result.confidence_band}</div>
                </div>

                {/* Probability bars */}
                <div className="mt-5 space-y-3">
                  <div>
                    <div className="mb-1 flex justify-between text-xs font-semibold">
                      <span className="text-slate-700">Class 1 Probability (Indicator Pattern)</span>
                      <span className="text-teal-700">{probYesPct}%</span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-teal-600 transition-all"
                        style={{ width: `${probYesPct}%` }}
                      />
                    </div>
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-xs font-semibold">
                      <span className="text-slate-700">Class 0 Probability (No Indicator Pattern)</span>
                      <span className="text-sky-700">{probNoPct}%</span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-sky-500 transition-all"
                        style={{ width: `${probNoPct}%` }}
                      />
                    </div>
                  </div>
                </div>

                <p className="mt-4 text-[11px] text-slate-500">{result.privacy_notice}</p>
              </div>

              {/* Local Explanation */}
              <div className="card-surface p-6">
                <h3 className="text-base font-bold text-slate-900">
                  Local Feature Attribution (Top 6)
                </h3>
                <p className="mt-1 text-xs text-slate-500">{result.explanation.method}</p>

                <div className="mt-4 space-y-3">
                  {result.explanation.top_contributions.map((item) => {
                    const widthPct = Math.max(6, (item.abs_contribution / maxAbsContrib) * 100);
                    const isPositive = item.contribution > 0;
                    return (
                      <div key={item.feature} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-700">
                            {item.display_name}{" "}
                            <span className="text-slate-400">(val={item.input_value})</span>
                          </span>
                          <span
                            className={`font-semibold ${
                              isPositive ? "text-teal-700" : "text-sky-700"
                            }`}
                          >
                            {isPositive ? "+" : ""}
                            {item.contribution.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                          <div
                            className={`h-full rounded-full ${
                              isPositive ? "bg-teal-600" : "bg-sky-500"
                            }`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="mt-4 flex items-start gap-2 rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
                  <span>{result.explanation.causation_notice}</span>
                </div>
              </div>

              <DisclaimerBanner />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
