"""
Preprocessing, validation, and exploratory data analysis (EDA) for the
UCI Heart Disease (Cleveland) dataset.

Outputs:
- data/processed/cleveland_clean.csv (validated schema, binary target, NaNs preserved for leak-free CV/train imputation)
- data/processed/eda_summary.json (complete dataset & validation report)
- data/processed/charts/target_balance.png
- data/processed/charts/feature_distributions.png
- data/processed/charts/correlation_heatmap.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT_DIR / "data" / "raw" / "processed.cleveland.data"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHARTS_DIR = PROCESSED_DIR / "charts"

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

FEATURE_COLUMNS = COLUMNS[:-1]
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

ALLOWED_CATEGORICAL_VALUES = {
    "sex": {0.0, 1.0},
    "cp": {1.0, 2.0, 3.0, 4.0},
    "fbs": {0.0, 1.0},
    "restecg": {0.0, 1.0, 2.0},
    "exang": {0.0, 1.0},
    "slope": {1.0, 2.0, 3.0},
    "ca": {0.0, 1.0, 2.0, 3.0},
    "thal": {3.0, 6.0, 7.0},
}

NUMERIC_BOUNDS = {
    "age": (18.0, 110.0),
    "trestbps": (60.0, 240.0),
    "chol": (80.0, 650.0),
    "thalach": (50.0, 230.0),
    "oldpeak": (0.0, 10.0),
}


def load_raw_cleveland(path: Path = RAW_FILE) -> pd.DataFrame:
    """Load processed.cleveland.data converting '?' markers into NaN."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found at {path}")
    df = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        na_values=["?", "NA", ""],
        skipinitialspace=True,
    )
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate schema, types, missing values, duplicates, and domain ranges."""
    if list(df.columns[:14]) != COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    missing_by_col = {col: int(df[col].isna().sum()) for col in COLUMNS}
    rows_with_missing = int(df.isna().any(axis=1).sum())
    missing_row_indices = [int(idx) for idx in df.index[df.isna().any(axis=1)].tolist()]

    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates = int(df[FEATURE_COLUMNS].duplicated().sum())

    range_violations: dict[str, int] = {}
    for col, (low, high) in NUMERIC_BOUNDS.items():
        series = df[col].dropna()
        invalid = int(((series < low) | (series > high)).sum())
        range_violations[col] = invalid

    for col, valid_set in ALLOWED_CATEGORICAL_VALUES.items():
        series = df[col].dropna()
        invalid = int((~series.isin(valid_set)).sum())
        range_violations[col] = invalid

    num_valid = df["num"].isin({0, 1, 2, 3, 4}).all()
    if not num_valid:
        raise ValueError("Target column 'num' contains values outside {0, 1, 2, 3, 4}.")

    if any(v > 0 for v in range_violations.values()):
        raise ValueError(f"Domain range validation failed: {range_violations}")

    return {
        "total_records": int(len(df)),
        "feature_count": len(FEATURE_COLUMNS),
        "missing_values_by_column": missing_by_col,
        "total_missing_cells": int(sum(missing_by_col.values())),
        "rows_with_missing_values": rows_with_missing,
        "missing_row_indices": missing_row_indices,
        "exact_duplicate_rows": exact_duplicates,
        "feature_duplicate_rows": feature_duplicates,
        "range_violations": range_violations,
        "validation_passed": True,
    }


def preprocess_cleveland(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types and derive binary target without leaking imputation."""
    clean = df.copy()
    clean["num"] = clean["num"].astype(int)
    clean["target"] = (clean["num"] > 0).astype(int)
    return clean


def generate_eda_summary(clean_df: pd.DataFrame, validation: dict) -> dict:
    """Compute descriptive statistics and target distributions for documentation & API."""
    numeric_stats = {}
    for col in CONTINUOUS_FEATURES:
        s = clean_df[col].dropna()
        numeric_stats[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "q25": round(float(s.quantile(0.25)), 3),
            "median": round(float(s.median()), 3),
            "q75": round(float(s.quantile(0.75)), 3),
            "max": round(float(s.max()), 3),
        }

    categorical_counts = {}
    for col in CATEGORICAL_FEATURES:
        vc = clean_df[col].value_counts(dropna=False)
        categorical_counts[col] = {
            ("missing" if pd.isna(k) else str(int(k))): int(v) for k, v in vc.items()
        }

    original_num_dist = {
        str(int(k)): int(v) for k, v in clean_df["num"].value_counts().sort_index().items()
    }
    binary_target_dist = {
        "0_no_disease_indicator": int((clean_df["target"] == 0).sum()),
        "1_disease_indicator_present": int((clean_df["target"] == 1).sum()),
    }

    corr_with_target = (
        clean_df[FEATURE_COLUMNS + ["target"]]
        .corr(numeric_only=True)["target"]
        .drop("target")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    return {
        "dataset": {
            "name": "UCI Heart Disease (Cleveland Subset)",
            "source_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
            "license": "CC BY 4.0",
            "records": int(len(clean_df)),
            "features": len(FEATURE_COLUMNS),
            "continuous_features": CONTINUOUS_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        "validation": validation,
        "missing_value_strategy": {
            "observation": (
                "6 missing values total: 4 in 'ca' and 2 in 'thal' across 6 distinct records (1.98% of rows)."
            ),
            "strategy": (
                "Missing values are preserved as NaN in cleveland_clean.csv and imputed strictly inside "
                "scikit-learn ColumnTransformer pipelines fitted only on training folds (most_frequent for "
                "categorical features, median for continuous features) to prevent data leakage."
            ),
        },
        "target_distribution": {
            "original_num_0_to_4": original_num_dist,
            "binary_target": binary_target_dist,
            "positive_class_rate": round(float(clean_df["target"].mean()), 4),
        },
        "continuous_feature_stats": numeric_stats,
        "categorical_feature_counts": categorical_counts,
        "pearson_correlation_with_target": {
            k: round(float(v), 4) for k, v in corr_with_target.items()
        },
    }


def save_eda_charts(clean_df: pd.DataFrame, charts_dir: Path) -> None:
    """Create clean healthcare-themed EDA plots."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="crest")

    # 1. Target balance (binary + original 0-4)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    binary_counts = clean_df["target"].value_counts().sort_index()
    bars0 = axes[0].bar(
        ["No Indicator (0)", "Indicator Present (1)"],
        [binary_counts.get(0, 0), binary_counts.get(1, 0)],
        color=["#0ea5e9", "#0f766e"],
        width=0.55,
    )
    axes[0].set_title("Binary Target Distribution (Cleveland, n=303)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Record Count")
    axes[0].set_ylim(0, max(binary_counts.values) * 1.18)
    for bar in bars0:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)} ({h/len(clean_df)*100:.1f}%)", ha="center", fontsize=9)

    num_counts = clean_df["num"].value_counts().sort_index()
    bars1 = axes[1].bar(
        [str(i) for i in num_counts.index],
        num_counts.values,
        color=["#0ea5e9", "#14b8a6", "#0d9488", "#0f766e", "#115e59"],
        width=0.6,
    )
    axes[1].set_title("Original UCI 'num' Severity Labels (0–4)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Original 'num' Value (1–4 grouped as class 1)")
    axes[1].set_ylabel("Record Count")
    axes[1].set_ylim(0, max(num_counts.values) * 1.18)
    for bar in bars1:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(charts_dir / "target_balance.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Continuous feature distributions by binary target
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), dpi=150)
    axes_flat = axes.flatten()
    for idx, col in enumerate(CONTINUOUS_FEATURES):
        ax = axes_flat[idx]
        for label, name, color in [
            (0, "No Indicator (0)", "#0ea5e9"),
            (1, "Indicator Present (1)", "#0f766e"),
        ]:
            subset = clean_df.loc[clean_df["target"] == label, col].dropna()
            sns.kdeplot(subset, ax=ax, label=name, fill=True, alpha=0.35, color=color, linewidth=1.8)
        ax.set_title(f"{col} Distribution", fontsize=10, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    # Use 6th subplot for chest pain type (cp) vs target
    ax_cp = axes_flat[5]
    cp_ct = pd.crosstab(clean_df["cp"], clean_df["target"])
    cp_ct.plot(kind="bar", ax=ax_cp, color=["#0ea5e9", "#0f766e"], width=0.7)
    ax_cp.set_title("Chest Pain Type (cp) vs Target", fontsize=10, fontweight="bold")
    ax_cp.set_xlabel("cp (1=Typ, 2=Atyp, 3=Non-ang, 4=Asymp)")
    ax_cp.set_ylabel("Record Count")
    ax_cp.tick_params(axis="x", rotation=0)
    ax_cp.legend(["No Indicator (0)", "Indicator Present (1)"], fontsize=8)

    fig.suptitle("UCI Cleveland Heart Disease Feature Distributions (Educational EDA)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(charts_dir / "feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation heatmap
    corr = clean_df[FEATURE_COLUMNS + ["target"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.5, 8.5), dpi=150)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        center=0,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Matrix (Cleveland Dataset)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(charts_dir / "correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_cleveland()
    validation = validate_dataset(raw_df)
    clean_df = preprocess_cleveland(raw_df)

    clean_path = PROCESSED_DIR / "cleveland_clean.csv"
    clean_df.to_csv(clean_path, index=False)

    summary = generate_eda_summary(clean_df, validation)
    summary_path = PROCESSED_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_eda_charts(clean_df, CHARTS_DIR)
    print(f"Saved cleaned dataset to {clean_path} ({len(clean_df)} rows, {len(clean_df.columns)} columns)")
    print(f"Missing values: {validation['missing_values_by_column']}")
    print(f"Exact duplicates: {validation['exact_duplicate_rows']}, Feature duplicates: {validation['feature_duplicate_rows']}")
    print(f"Binary target distribution: {summary['target_distribution']['binary_target']}")


if __name__ == "__main__":
    main()
