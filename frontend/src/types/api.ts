export interface HealthStatus {
  status: "ok" | "degraded";
  model_loaded: boolean;
  model_name: string | null;
  environment: string;
  version: string;
}

export interface ModelInfo {
  project_name: string;
  title: string;
  selected_model_key: string;
  selected_model_name: string;
  best_hyperparameters: Record<string, string | number>;
  selection_criteria: string;
  random_seed: number;
  trained_at_utc: string;
  artifact_file: string;
  dataset: {
    name: string;
    source_url: string;
    license: string;
    total_records: number;
    train_records: number;
    test_records: number;
    features: string[];
  };
  preprocessing: {
    numeric_features: string[];
    numeric_strategy: string;
    binary_features: string[];
    binary_strategy: string;
    categorical_features: string[];
    categorical_strategy: string;
  };
  disclaimer: string;
}

export interface CvMetrics {
  roc_auc_mean: number;
  roc_auc_std: number;
  f1_macro_mean: number;
  accuracy_mean: number;
  recall_mean: number;
  precision_mean: number;
}

export interface TestMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  f1_macro: number;
  roc_auc: number;
}

export interface ModelEvaluation {
  model_key: string;
  display_name: string;
  best_params: Record<string, string | number>;
  cv_metrics: CvMetrics;
  test_metrics: TestMetrics;
  confusion_matrix: number[][];
  classification_report: Record<string, Record<string, number> | number>;
  classification_report_text: string;
  roc_curve: {
    fpr: number[];
    tpr: number[];
    thresholds: (number | null)[];
  };
}

export interface EvaluationMetricsResponse {
  selected_model: string;
  selected_model_display_name: string;
  selection_criterion: string;
  split_summary: {
    total_records: number;
    train_records: number;
    test_records: number;
    train_positive_rate: number;
    test_positive_rate: number;
    random_seed: number;
  };
  models: Record<string, ModelEvaluation>;
}

export interface GlobalImportanceItem {
  feature: string;
  display_name: string;
  importance: number;
  signed_sum: number;
  method: string;
}

export interface PermutationImportanceItem {
  feature: string;
  display_name: string;
  importance_mean: number;
  importance_std: number;
}

export interface EncodedFeatureWeight {
  encoded_feature: string;
  raw_feature: string;
  raw_weight: number;
  normalized_importance: number;
}

export interface FeatureImportanceResponse {
  model_key: string;
  model_display_name: string;
  causation_notice: string;
  global_importance: GlobalImportanceItem[];
  permutation_importance: PermutationImportanceItem[];
  encoded_feature_weights: EncodedFeatureWeight[];
}

export interface EdaSummaryResponse {
  dataset: {
    name: string;
    source_url: string;
    license: string;
    records: number;
    features: number;
    continuous_features: string[];
    categorical_features: string[];
  };
  validation: {
    total_records: number;
    feature_count: number;
    missing_values_by_column: Record<string, number>;
    total_missing_cells: number;
    rows_with_missing_values: number;
    missing_row_indices: number[];
    exact_duplicate_rows: number;
    feature_duplicate_rows: number;
    validation_passed: boolean;
  };
  missing_value_strategy: {
    observation: string;
    strategy: string;
  };
  target_distribution: {
    original_num_0_to_4: Record<string, number>;
    binary_target: Record<string, number>;
    positive_class_rate: number;
  };
  continuous_feature_stats: Record<
    string,
    {
      count: number;
      mean: number;
      std: number;
      min: number;
      q25: number;
      median: number;
      q75: number;
      max: number;
    }
  >;
  pearson_correlation_with_target: Record<string, number>;
}

export interface PredictionInputPayload {
  age: number;
  sex: number;
  cp: number;
  trestbps: number;
  chol: number;
  fbs: number;
  restecg: number;
  thalach: number;
  exang: number;
  oldpeak: number;
  slope: number;
  ca: number;
  thal: number;
}

export interface FeatureContribution {
  feature: string;
  display_name: string;
  input_value: number;
  baseline_value: number;
  contribution: number;
  abs_contribution: number;
  direction: "toward_indicator_present" | "toward_no_indicator" | "neutral";
}

export interface PredictionResponse {
  predicted_class: number;
  predicted_label: string;
  probability_indicator_present: number;
  probability_no_indicator: number;
  confidence_band: string;
  model_name: string;
  explanation: {
    method: string;
    base_probability: number;
    predicted_probability: number;
    top_contributions: FeatureContribution[];
    all_contributions: FeatureContribution[];
    causation_notice: string;
  };
  disclaimer: string;
  privacy_notice: string;
}
