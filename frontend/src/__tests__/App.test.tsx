import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";

const MOCK_MODEL_INFO = {
  project_name: "HeartRiskClassifier",
  title: "Heart Risk Classification Demo",
  selected_model_key: "logistic_regression",
  selected_model_name: "Logistic Regression",
  best_hyperparameters: { C: 0.5, solver: "lbfgs" },
  selection_criteria: "Primary: 5-fold Stratified CV ROC-AUC",
  random_seed: 42,
  trained_at_utc: "2026-12-25T16:00:00Z",
  artifact_file: "models/heart_risk_pipeline.joblib",
  dataset: {
    name: "UCI Heart Disease (Cleveland Subset)",
    source_url: "https://archive.ics.uci.edu/dataset/45/heart+disease",
    license: "CC BY 4.0",
    total_records: 303,
    train_records: 242,
    test_records: 61,
    features: ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
  },
  preprocessing: {
    numeric_features: ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"],
    numeric_strategy: "SimpleImputer(median) + StandardScaler (fit on train only)",
    binary_features: ["sex", "fbs", "exang"],
    binary_strategy: "SimpleImputer(most_frequent) (fit on train only)",
    categorical_features: ["cp", "restecg", "slope", "thal"],
    categorical_strategy: "SimpleImputer(most_frequent) + OneHotEncoder (fit on train only)",
  },
  disclaimer: "Educational demo only",
};

const MOCK_METRICS = {
  selected_model: "logistic_regression",
  selected_model_display_name: "Logistic Regression",
  selection_criterion: "Primary: 5-fold Stratified CV ROC-AUC",
  split_summary: {
    total_records: 303,
    train_records: 242,
    test_records: 61,
    train_positive_rate: 0.4587,
    test_positive_rate: 0.459,
    random_seed: 42,
  },
  models: {
    logistic_regression: {
      model_key: "logistic_regression",
      display_name: "Logistic Regression",
      best_params: { C: 0.5 },
      cv_metrics: {
        roc_auc_mean: 0.9,
        roc_auc_std: 0.03,
        f1_macro_mean: 0.82,
        accuracy_mean: 0.82,
        recall_mean: 0.8,
        precision_mean: 0.82,
      },
      test_metrics: {
        accuracy: 0.8689,
        precision: 0.8571,
        recall: 0.8571,
        f1_score: 0.8571,
        f1_macro: 0.868,
        roc_auc: 0.94,
      },
      confusion_matrix: [
        [29, 4],
        [4, 24],
      ],
      classification_report: {},
      classification_report_text: "precision recall f1-score support",
      roc_curve: { fpr: [0, 0.1, 1], tpr: [0, 0.9, 1], thresholds: [null, 0.5, 0] },
    },
  },
};

const MOCK_EDA = {
  dataset: {
    name: "UCI Heart Disease (Cleveland Subset)",
    source_url: "https://archive.ics.uci.edu/dataset/45/heart+disease",
    license: "CC BY 4.0",
    records: 303,
    features: 13,
    continuous_features: ["age", "trestbps", "chol", "thalach", "oldpeak"],
    categorical_features: ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
  },
  validation: {
    total_records: 303,
    feature_count: 13,
    missing_values_by_column: { ca: 4, thal: 2 },
    total_missing_cells: 6,
    rows_with_missing_values: 6,
    missing_row_indices: [87, 166, 192, 266, 287, 302],
    exact_duplicate_rows: 0,
    feature_duplicate_rows: 0,
    validation_passed: true,
  },
  missing_value_strategy: {
    observation: "6 missing values total: 4 in 'ca' and 2 in 'thal'.",
    strategy: "Imputed strictly inside training folds.",
  },
  target_distribution: {
    original_num_0_to_4: { "0": 164, "1": 55, "2": 36, "3": 35, "4": 13 },
    binary_target: { "0_no_disease_indicator": 164, "1_disease_indicator_present": 139 },
    positive_class_rate: 0.4587,
  },
  continuous_feature_stats: {},
  pearson_correlation_with_target: {},
};

const MOCK_FI = {
  model_key: "logistic_regression",
  model_display_name: "Logistic Regression",
  causation_notice: "Statistical associations do not establish causation.",
  global_importance: [
    { feature: "cp", display_name: "Chest Pain Type (cp)", importance: 0.22, signed_sum: 0.5, method: "coef" },
  ],
  permutation_importance: [
    { feature: "thal", display_name: "Thalassemia Stress Result (thal)", importance_mean: 0.04, importance_std: 0.01 },
  ],
  encoded_feature_weights: [],
};

const MOCK_PREDICTION = {
  predicted_class: 1,
  predicted_label: "Disease Indicator Pattern Present (Class 1)",
  probability_indicator_present: 0.84,
  probability_no_indicator: 0.16,
  confidence_band: "Higher Pattern Match (>= 70%)",
  model_name: "Logistic Regression",
  explanation: {
    method: "Exact Linear SHAP (log-odds contribution vs. training mean)",
    base_probability: 0.45,
    predicted_probability: 0.84,
    top_contributions: [
      {
        feature: "thal",
        display_name: "Thalassemia Stress Result",
        input_value: 7,
        baseline_value: 3,
        contribution: 0.92,
        abs_contribution: 0.92,
        direction: "toward_indicator_present",
      },
    ],
    all_contributions: [],
    causation_notice: "Associations do not establish medical causation.",
  },
  disclaimer: "Not a medical device.",
  privacy_notice: "Not stored.",
};

describe("HeartRiskClassifier Frontend", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        let body: unknown = {};
        if (url.endsWith("/model-info")) body = MOCK_MODEL_INFO;
        else if (url.endsWith("/api/metrics")) body = MOCK_METRICS;
        else if (url.endsWith("/api/eda")) body = MOCK_EDA;
        else if (url.endsWith("/api/feature-importance")) body = MOCK_FI;
        else if (url.endsWith("/api/predict")) body = MOCK_PREDICTION;
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Dashboard with educational disclaimer and dataset stats", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(
      screen.getByText(/This application is an educational machine-learning demonstration/i)
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("303")).toBeInTheDocument();
      expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    });
  });

  it("renders Model Analytics, Explainability, and About routes", async () => {
    const { unmount } = render(
      <MemoryRouter initialEntries={["/analytics"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => {
      expect(screen.getByText(/Model Analytics & Comparison/i)).toBeInTheDocument();
    });
    unmount();

    const { unmount: unmountExp } = render(
      <MemoryRouter initialEntries={["/explainability"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => {
      expect(screen.getByText(/Association vs. Causation/i)).toBeInTheDocument();
    });
    unmountExp();

    render(
      <MemoryRouter initialEntries={["/about"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(screen.getByText(/Key Dataset & Model Limitations/i)).toBeInTheDocument();
  });

  it("validates prediction form inputs and submits to API", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/predict"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    const ageInput = screen.getByLabelText(/Age \(years, 18–110\)/i);
    await user.clear(ageInput);
    await user.type(ageInput, "5");
    await user.click(screen.getByRole("button", { name: /Run Educational Classification/i }));

    expect(screen.getByText(/Age must be between 18 and 110 years/i)).toBeInTheDocument();

    await user.clear(ageInput);
    await user.type(ageInput, "60");
    await user.click(screen.getByRole("button", { name: /Run Educational Classification/i }));

    await waitFor(() => {
      expect(screen.getByText(/Disease Indicator Pattern Present \(Class 1\)/i)).toBeInTheDocument();
      expect(screen.getByText(/84.0%/i)).toBeInTheDocument();
    });
  });
});
