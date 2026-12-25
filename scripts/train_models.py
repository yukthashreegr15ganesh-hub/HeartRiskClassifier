"""
Reproducible ML training, evaluation, and explainability script for HeartRiskClassifier.

Trains and evaluates:
1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

All preprocessing (missing-value imputation, scaling, one-hot encoding) is encapsulated
inside scikit-learn ColumnTransformer + Pipeline and fitted strictly on training data
to prevent data leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "data" / "processed" / "cleveland_clean.csv"
MODELS_DIR = ROOT_DIR / "models"
CHARTS_DIR = MODELS_DIR / "charts"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

FEATURE_DISPLAY_NAMES = {
    "age": "Age (years)",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (cp)",
    "trestbps": "Resting Blood Pressure (trestbps)",
    "chol": "Serum Cholesterol (chol)",
    "fbs": "Fasting Blood Sugar > 120 (fbs)",
    "restecg": "Resting ECG (restecg)",
    "thalach": "Max Heart Rate Achieved (thalach)",
    "exang": "Exercise Induced Angina (exang)",
    "oldpeak": "ST Depression (oldpeak)",
    "slope": "Peak Exercise ST Slope (slope)",
    "ca": "Major Vessels Colored (ca)",
    "thal": "Thalassemia Stress Result (thal)",
}


def build_preprocessor() -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def map_encoded_feature_to_raw(encoded_name: str) -> str:
    """Map ColumnTransformer output feature name back to one of the 13 raw features."""
    if encoded_name.startswith("num__"):
        return encoded_name.replace("num__", "", 1)
    if encoded_name.startswith("bin__"):
        return encoded_name.replace("bin__", "", 1)
    if encoded_name.startswith("cat__"):
        raw = encoded_name.replace("cat__", "", 1)
        for cat_col in CATEGORICAL_FEATURES:
            if raw.startswith(f"{cat_col}_"):
                return cat_col
    return encoded_name


def extract_global_importance(pipeline: Pipeline) -> tuple[list[dict], list[dict]]:
    """Compute global feature importance both at encoded level and aggregated to raw 13 features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "coef_"):
        raw_weights = classifier.coef_[0]
        abs_weights = np.abs(raw_weights)
        method = "standardized_logistic_coefficients"
    elif hasattr(classifier, "feature_importances_"):
        raw_weights = classifier.feature_importances_
        abs_weights = np.abs(raw_weights)
        method = "tree_impurity_importance"
    else:
        raise ValueError("Unsupported classifier for global feature importance.")

    total_abs = float(np.sum(abs_weights)) or 1.0
    encoded_items = []
    agg_scores: dict[str, float] = {feat: 0.0 for feat in ALL_FEATURES}
    agg_signed: dict[str, float] = {feat: 0.0 for feat in ALL_FEATURES}

    for enc_name, weight, abs_w in zip(encoded_names, raw_weights, abs_weights):
        orig = map_encoded_feature_to_raw(enc_name)
        norm_w = float(abs_w / total_abs)
        agg_scores[orig] = agg_scores.get(orig, 0.0) + norm_w
        agg_signed[orig] = agg_signed.get(orig, 0.0) + float(weight)
        encoded_items.append(
            {
                "encoded_feature": enc_name,
                "raw_feature": orig,
                "raw_weight": round(float(weight), 6),
                "normalized_importance": round(norm_w, 6),
            }
        )

    global_raw = []
    for feat in ALL_FEATURES:
        global_raw.append(
            {
                "feature": feat,
                "display_name": FEATURE_DISPLAY_NAMES[feat],
                "importance": round(float(agg_scores[feat]), 6),
                "signed_sum": round(float(agg_signed[feat]), 6),
                "method": method,
            }
        )
    global_raw.sort(key=lambda x: x["importance"], reverse=True)
    encoded_items.sort(key=lambda x: x["normalized_importance"], reverse=True)
    return global_raw, encoded_items


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_results: dict,
) -> dict:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    cls_report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_test, y_pred, zero_division=0)

    return {
        "model_key": name,
        "cv_metrics": cv_results,
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report_dict,
        "classification_report_text": cls_report_text,
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
            "thresholds": [round(float(v), 4) if np.isfinite(v) else None for v in thresholds],
        },
    }


def save_model_charts(
    selected_key: str,
    selected_display: str,
    model_evals: dict[str, dict],
    global_imp: list[dict],
    perm_imp: list[dict],
    charts_dir: Path,
) -> None:
    """Generate confusion matrix, feature importance, and ROC comparison PNG charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Confusion matrix for selected model
    cm = np.array(model_evals[selected_key]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted: No Indicator (0)", "Predicted: Indicator (1)"],
        yticklabels=["Actual: No Indicator (0)", "Actual: Indicator (1)"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Test Set Confusion Matrix — {selected_display}\n(n={int(cm.sum())}, Educational Demo)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Feature importance (Global + Permutation side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=150)
    g_df = pd.DataFrame(global_imp).sort_values("importance", ascending=True)
    axes[0].barh(g_df["feature"], g_df["importance"], color="#0284c7", height=0.65)
    axes[0].set_title("Global Model Importance (Normalized)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Relative Importance Share")

    p_df = pd.DataFrame(perm_imp).sort_values("importance_mean", ascending=True)
    axes[1].barh(
        p_df["feature"],
        p_df["importance_mean"],
        xerr=p_df["importance_std"],
        color="#0f766e",
        ecolor="#475569",
        capsize=3,
        height=0.65,
    )
    axes[1].axvline(0.0, color="#94a3b8", linestyle="--", linewidth=1)
    axes[1].set_title("Permutation Importance on Test Set (ROC-AUC Drop)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean ROC-AUC Decrease (30 repeats)")

    fig.suptitle(
        f"Feature Importance — {selected_display} (Associations do NOT establish causation)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 3. ROC curves across all 3 models
    fig, ax = plt.subplots(figsize=(6.8, 5.5), dpi=150)
    colors = {
        "logistic_regression": "#0284c7",
        "random_forest": "#0f766e",
        "gradient_boosting": "#6366f1",
    }
    labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }
    for key, ev in model_evals.items():
        auc = ev["test_metrics"]["roc_auc"]
        ax.plot(
            ev["roc_curve"]["fpr"],
            ev["roc_curve"]["tpr"],
            label=f"{labels[key]} (Test AUC = {auc:.3f})",
            color=colors[key],
            linewidth=2.2 if key == selected_key else 1.7,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Random Baseline (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Held-Out Test ROC Curves (Cleveland Dataset)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(charts_dir / "roc_comparison.png", bbox_inches="tight")
    plt.close(fig)


def build_explainer_context(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> dict:
    """Persist lightweight training background context for leak-free local SHAP explanations."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())
    X_train_enc = preprocessor.transform(X_train)
    train_enc_mean = np.mean(X_train_enc, axis=0)

    # Compute raw feature medians / modes from training set for UI defaults and baseline comparison
    raw_baseline = {}
    for col in ALL_FEATURES:
        if col in NUMERIC_FEATURES:
            raw_baseline[col] = round(float(X_train[col].median()), 3)
        else:
            raw_baseline[col] = float(X_train[col].mode().iloc[0])

    # Training probabilities baseline
    train_probs = pipeline.predict_proba(X_train)[:, 1]
    base_prob = float(np.mean(train_probs))

    context: dict = {
        "encoded_feature_names": encoded_names,
        "encoded_to_raw": {name: map_encoded_feature_to_raw(name) for name in encoded_names},
        "train_encoded_mean": [round(float(v), 6) for v in train_enc_mean],
        "raw_training_baseline": raw_baseline,
        "training_mean_predicted_probability": round(base_prob, 6),
        "training_positive_rate": round(float(y_train.mean()), 6),
    }

    if hasattr(classifier, "coef_") and hasattr(classifier, "intercept_"):
        context["explanation_method"] = "linear_shap_exact"
        context["intercept_logit"] = round(float(classifier.intercept_[0]), 6)
        context["coefficients"] = [round(float(v), 6) for v in classifier.coef_[0]]
    else:
        context["explanation_method"] = "interventional_shapley_background"
        # Save compact training sample background (all 242 training rows is small and fast)
        context["background_records"] = X_train.fillna(raw_baseline).to_dict(orient="records")

    return context


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {DATA_FILE}. Run scripts/preprocess_eda.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_FILE)
    X = df[ALL_FEATURES]
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    candidates = {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__solver": ["lbfgs"],
            },
        },
        "random_forest": {
            "display_name": "Random Forest Classifier",
            "estimator": RandomForestClassifier(random_state=RANDOM_SEED),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 8],
                "classifier__min_samples_leaf": [2, 4, 6],
            },
        },
        "gradient_boosting": {
            "display_name": "Gradient Boosting Classifier",
            "estimator": GradientBoostingClassifier(random_state=RANDOM_SEED),
            "param_grid": {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3],
                "classifier__subsample": [0.8, 1.0],
            },
        },
    }

    fitted_models: dict[str, Pipeline] = {}
    evaluations: dict[str, dict] = {}
    best_params_map: dict[str, dict] = {}

    for key, cfg in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", cfg["estimator"]),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "f1_macro": "f1_macro",
                "accuracy": "accuracy",
                "recall": "recall",
                "precision": "precision",
            },
            refit="roc_auc",
            n_jobs=1,
        )
        grid.fit(X_train, y_train)
        best_idx = grid.best_index_
        cv_summary = {
            "roc_auc_mean": round(float(grid.cv_results_["mean_test_roc_auc"][best_idx]), 4),
            "roc_auc_std": round(float(grid.cv_results_["std_test_roc_auc"][best_idx]), 4),
            "f1_macro_mean": round(float(grid.cv_results_["mean_test_f1_macro"][best_idx]), 4),
            "accuracy_mean": round(float(grid.cv_results_["mean_test_accuracy"][best_idx]), 4),
            "recall_mean": round(float(grid.cv_results_["mean_test_recall"][best_idx]), 4),
            "precision_mean": round(float(grid.cv_results_["mean_test_precision"][best_idx]), 4),
        }
        best_pipe = grid.best_estimator_
        fitted_models[key] = best_pipe
        best_params_map[key] = {
            k.replace("classifier__", ""): v for k, v in grid.best_params_.items()
        }
        evaluations[key] = evaluate_model(key, best_pipe, X_test, y_test, cv_summary)
        evaluations[key]["display_name"] = cfg["display_name"]
        evaluations[key]["best_params"] = best_params_map[key]

    # Select final model by primary 5-fold CV ROC-AUC, tie-broken by CV Macro-F1 then Test ROC-AUC
    selected_key = max(
        evaluations.keys(),
        key=lambda k: (
            evaluations[k]["cv_metrics"]["roc_auc_mean"],
            evaluations[k]["cv_metrics"]["f1_macro_mean"],
            evaluations[k]["test_metrics"]["roc_auc"],
        ),
    )
    selected_pipeline = fitted_models[selected_key]
    selected_display = candidates[selected_key]["display_name"]

    # Global and permutation importance for the selected pipeline
    global_imp, encoded_imp = extract_global_importance(selected_pipeline)
    perm_res = permutation_importance(
        selected_pipeline,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
        n_jobs=1,
    )
    perm_imp = []
    for feat, mean_v, std_v in zip(ALL_FEATURES, perm_res.importances_mean, perm_res.importances_std):
        perm_imp.append(
            {
                "feature": feat,
                "display_name": FEATURE_DISPLAY_NAMES[feat],
                "importance_mean": round(float(mean_v), 6),
                "importance_std": round(float(std_v), 6),
            }
        )
    perm_imp.sort(key=lambda x: x["importance_mean"], reverse=True)

    # Save charts
    save_model_charts(selected_key, selected_display, evaluations, global_imp, perm_imp, CHARTS_DIR)

    # Persist pipeline
    model_path = MODELS_DIR / "heart_risk_pipeline.joblib"
    joblib.dump(selected_pipeline, model_path)

    # Save evaluation metrics
    eval_payload = {
        "selected_model": selected_key,
        "selected_model_display_name": selected_display,
        "selection_criterion": "Primary: 5-fold Stratified CV ROC-AUC (tie-breaker: CV Macro-F1, Test ROC-AUC)",
        "split_summary": {
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "random_seed": RANDOM_SEED,
        },
        "models": evaluations,
    }
    (MODELS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )

    # Save feature importance
    fi_payload = {
        "model_key": selected_key,
        "model_display_name": selected_display,
        "causation_notice": (
            "Feature importance and permutation scores reflect statistical associations inside this "
            "small historical dataset (n=303) and do NOT establish clinical causation."
        ),
        "global_importance": global_imp,
        "permutation_importance": perm_imp,
        "encoded_feature_weights": encoded_imp,
    }
    (MODELS_DIR / "feature_importance.json").write_text(
        json.dumps(fi_payload, indent=2), encoding="utf-8"
    )

    # Save explainer context
    explainer_ctx = build_explainer_context(selected_pipeline, X_train, y_train)
    (MODELS_DIR / "explainer_context.json").write_text(
        json.dumps(explainer_ctx, indent=2), encoding="utf-8"
    )

    # Save model metadata
    metadata = {
        "project_name": "HeartRiskClassifier",
        "title": "Heart Risk Classification Demo",
        "selected_model_key": selected_key,
        "selected_model_name": selected_display,
        "best_hyperparameters": best_params_map[selected_key],
        "selection_criteria": eval_payload["selection_criterion"],
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": "models/heart_risk_pipeline.joblib",
        "dataset": {
            "name": "UCI Heart Disease (Cleveland Subset)",
            "source_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
            "license": "CC BY 4.0",
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "features": ALL_FEATURES,
        },
        "preprocessing": {
            "numeric_features": NUMERIC_FEATURES,
            "numeric_strategy": "SimpleImputer(median) + StandardScaler (fit on train only)",
            "binary_features": BINARY_FEATURES,
            "binary_strategy": "SimpleImputer(most_frequent) (fit on train only)",
            "categorical_features": CATEGORICAL_FEATURES,
            "categorical_strategy": "SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore') (fit on train only)",
        },
        "disclaimer": (
            "This application is an educational machine-learning demonstration trained on a small historical "
            "public dataset. It is not a medical device, diagnostic tool, or substitute for professional "
            "medical advice. Predictions must not be used to make healthcare decisions."
        ),
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Selected final model: {selected_display} ({selected_key})")
    for k, ev in evaluations.items():
        print(
            f"  {k}: CV ROC-AUC={ev['cv_metrics']['roc_auc_mean']} | "
            f"Test Acc={ev['test_metrics']['accuracy']}, F1={ev['test_metrics']['f1_score']}, "
            f"MacroF1={ev['test_metrics']['f1_macro']}, ROC-AUC={ev['test_metrics']['roc_auc']}"
        )


if __name__ == "__main__":
    main()
