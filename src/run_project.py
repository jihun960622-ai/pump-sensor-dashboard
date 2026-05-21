from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "sensor.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_DIR = ROOT / "experiments"
MODELS_DIR = ROOT / "models"
MAX_EXPERIMENT_ROWS = 80000


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    model_name: str
    missing_strategy: str = "median"
    outlier_strategy: str = "none"
    scaling: str = "none"
    feature_set: str = "base"
    sampler: str = "none"
    class_weight: str = "none"


def ensure_dirs() -> None:
    for path in [PROCESSED_DIR, REPORTS_DIR, EXPERIMENTS_DIR, MODELS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["is_anomaly"] = (df["machine_status"] != "NORMAL").astype(int)
    return df


def sensor_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("sensor_")]


def create_eda_report(df: pd.DataFrame) -> None:
    sensors = sensor_columns(df)
    missing = (
        df[sensors]
        .isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_rate=lambda x: x["missing_count"] / len(df))
        .sort_values("missing_rate", ascending=False)
    )
    numeric_summary = df[sensors].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    numeric_summary["iqr"] = numeric_summary["75%"] - numeric_summary["25%"]
    label_summary = df["machine_status"].value_counts(dropna=False).rename_axis("machine_status").reset_index(name="count")
    label_summary["rate"] = label_summary["count"] / len(df)
    hourly = (
        df.assign(hour=df["timestamp"].dt.hour)
        .groupby(["hour", "machine_status"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )

    missing.to_csv(REPORTS_DIR / "missing_summary.csv")
    numeric_summary.to_csv(REPORTS_DIR / "sensor_distribution_summary.csv")
    label_summary.to_csv(REPORTS_DIR / "label_summary.csv", index=False)
    hourly.to_csv(REPORTS_DIR / "hourly_status_summary.csv", index=False)

    report = [
        "# Pump Sensor EDA Summary",
        "",
        f"- Rows: {len(df):,}",
        f"- Columns: {df.shape[1]:,}",
        f"- Sensor columns: {len(sensors):,}",
        f"- Time range: {df['timestamp'].min()} to {df['timestamp'].max()}",
        "",
        "## Label Distribution",
        label_summary.to_markdown(index=False),
        "",
        "## Highest Missing Sensors",
        missing.head(10).reset_index(names="sensor").to_markdown(index=False),
        "",
        "## Modeling Decision",
        "- `BROKEN` has only 7 records, so the primary modeling task is binary anomaly detection.",
        "- Target: `is_anomaly = 1` for `RECOVERING` or `BROKEN`, otherwise 0.",
        "- `BROKEN` rows are preserved for error analysis because missing a true breakdown is operationally important.",
    ]
    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(report), encoding="utf-8")


def add_features(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    sensors = sensor_columns(df)
    out = df[["timestamp", "machine_status", "is_anomaly", *sensors]].copy()
    out["hour"] = out["timestamp"].dt.hour
    out["dayofweek"] = out["timestamp"].dt.dayofweek
    out["elapsed_minutes"] = (out["timestamp"] - out["timestamp"].min()).dt.total_seconds() / 60

    if feature_set in {"diff", "rolling_diff"}:
        for col in sensors:
            out[f"{col}_diff1"] = out[col].diff().fillna(0)

    if feature_set in {"rolling", "rolling_diff"}:
        for col in sensors:
            shifted = out[col].shift(1)
            out[f"{col}_roll5_mean"] = shifted.rolling(5, min_periods=2).mean()
            out[f"{col}_roll5_std"] = shifted.rolling(5, min_periods=2).std()

    return out


def apply_outlier_strategy(train: pd.DataFrame, valid: pd.DataFrame, columns: list[str], strategy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "none":
        return train, valid

    train = train.copy()
    valid = valid.copy()
    if strategy == "iqr_clip":
        q1 = train[columns].quantile(0.25)
        q3 = train[columns].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
    elif strategy == "p01_p99_clip":
        lower = train[columns].quantile(0.01)
        upper = train[columns].quantile(0.99)
    else:
        raise ValueError(f"Unknown outlier strategy: {strategy}")

    train[columns] = train[columns].clip(lower=lower, upper=upper, axis=1)
    valid[columns] = valid[columns].clip(lower=lower, upper=upper, axis=1)
    return train, valid


def build_model(config: ExperimentConfig, positive_rate: float):
    class_weight = None
    scale_pos_weight = None
    if config.class_weight == "balanced":
        class_weight = "balanced"
    if config.class_weight == "scale_pos_weight":
        scale_pos_weight = max((1 - positive_rate) / positive_rate, 1.0)

    if config.model_name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if config.model_name == "logistic":
        return LogisticRegression(max_iter=180, solver="liblinear", class_weight=class_weight)
    if config.model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=70,
            max_depth=10,
            min_samples_leaf=20,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=42,
        )
    if config.model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=100,
            learning_rate=0.07,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    if config.model_name == "xgboost":
        return XGBClassifier(
            n_estimators=90,
            learning_rate=0.07,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    if config.model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=90, learning_rate=0.08, max_leaf_nodes=31, random_state=42)
    raise ValueError(f"Unknown model: {config.model_name}")


def build_pipeline(config: ExperimentConfig, feature_columns: list[str], positive_rate: float):
    steps = []
    imputer = SimpleImputer(strategy=config.missing_strategy)
    transformers = [("num", imputer, feature_columns)]

    if config.scaling == "standard":
        transformers = [("num", Pipeline([("imputer", imputer), ("scaler", StandardScaler())]), feature_columns)]
    elif config.scaling == "robust":
        transformers = [("num", Pipeline([("imputer", imputer), ("scaler", RobustScaler())]), feature_columns)]

    steps.append(("preprocess", ColumnTransformer(transformers=transformers, remainder="drop")))

    if config.sampler == "under":
        steps.append(("sampler", RandomUnderSampler(random_state=42)))
    elif config.sampler == "over":
        steps.append(("sampler", RandomOverSampler(random_state=42)))
    elif config.sampler == "smote":
        steps.append(("sampler", SMOTE(random_state=42, k_neighbors=5)))

    steps.append(("model", build_model(config, positive_rate)))
    return ImbPipeline(steps)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics


def best_threshold_for_f1(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_name: str, n_boot: int = 300) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(classification_metrics(y_true[idx], y_prob[idx])[metric_name])
    if not values:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def mcnemar_p_value(y_true: np.ndarray, base_pred: np.ndarray, new_pred: np.ndarray) -> float:
    base_correct = base_pred == y_true
    new_correct = new_pred == y_true
    b = int(np.sum(base_correct & ~new_correct))
    c = int(np.sum(~base_correct & new_correct))
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n=b + c, p=0.5).pvalue)


def run_experiment(df: pd.DataFrame, config: ExperimentConfig) -> tuple[dict, pd.DataFrame, object]:
    featured = add_features(df, config.feature_set)
    feature_columns = [
        col
        for col in featured.columns
        if col not in {"timestamp", "machine_status", "is_anomaly"} and pd.api.types.is_numeric_dtype(featured[col])
    ]
    y = featured["is_anomaly"].to_numpy()
    oof_prob = np.zeros(len(featured), dtype=float)
    fold_rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, valid_idx) in enumerate(skf.split(featured[feature_columns], y), start=1):
        train_df = featured.iloc[train_idx].copy()
        valid_df = featured.iloc[valid_idx].copy()
        train_df, valid_df = apply_outlier_strategy(train_df, valid_df, feature_columns, config.outlier_strategy)
        X_train, y_train = train_df[feature_columns], train_df["is_anomaly"].to_numpy()
        X_valid, y_valid = valid_df[feature_columns], valid_df["is_anomaly"].to_numpy()
        positive_rate = float(np.mean(y_train))

        pipeline = build_pipeline(config, feature_columns, positive_rate)
        pipeline.fit(X_train, y_train)
        if hasattr(pipeline[-1], "predict_proba"):
            y_prob = pipeline.predict_proba(X_valid)[:, 1]
        else:
            y_prob = pipeline.predict(X_valid).astype(float)
        oof_prob[valid_idx] = y_prob
        metrics = classification_metrics(y_valid, y_prob)
        metrics.update({"experiment_id": config.experiment_id, "fold": fold})
        fold_rows.append(metrics)
        print(f"  fold {fold}: f1={metrics['f1']:.4f}, recall={metrics['recall']:.4f}, precision={metrics['precision']:.4f}", flush=True)

    oof_metrics = classification_metrics(y, oof_prob)
    best_t, best_f1 = best_threshold_for_f1(y, oof_prob)
    ci_low, ci_high = bootstrap_ci(y, oof_prob, "f1")
    oof_metrics.update(
        {
            "experiment_id": config.experiment_id,
            "model_name": config.model_name,
            "best_f1_threshold": best_t,
            "best_threshold_f1": best_f1,
            "f1_ci_low": ci_low,
            "f1_ci_high": ci_high,
            "n_features": len(feature_columns),
            **asdict(config),
        }
    )

    oof = featured[["timestamp", "machine_status", "is_anomaly"]].copy()
    oof["experiment_id"] = config.experiment_id
    oof["oof_probability"] = oof_prob
    oof["oof_prediction"] = (oof_prob >= 0.5).astype(int)
    oof["fold"] = -1
    for fold, (_, valid_idx) in enumerate(skf.split(featured[feature_columns], y), start=1):
        oof.loc[oof.index[valid_idx], "fold"] = fold

    fold_df = pd.DataFrame(fold_rows)
    positive_rate = float(np.mean(y))
    final_pipeline = build_pipeline(config, feature_columns, positive_rate)
    final_pipeline.fit(featured[feature_columns], y)
    return {**oof_metrics, "fold_metrics": fold_df}, oof, final_pipeline


def experiment_configs() -> list[ExperimentConfig]:
    return [
        ExperimentConfig("E00_dummy_baseline", "dummy"),
        ExperimentConfig("E01_logistic_median_standard", "logistic", scaling="standard"),
        ExperimentConfig("E02_rf_median_base", "random_forest"),
        ExperimentConfig("E03_rf_iqr_clip", "random_forest", outlier_strategy="iqr_clip"),
        ExperimentConfig("E04_lgbm_base", "lightgbm"),
        ExperimentConfig("E05_lgbm_class_weight", "lightgbm", class_weight="balanced"),
        ExperimentConfig("E06_lgbm_diff", "lightgbm", feature_set="diff", class_weight="balanced"),
        ExperimentConfig("E07_lgbm_p99_over", "lightgbm", outlier_strategy="p01_p99_clip", sampler="over"),
        ExperimentConfig("E08_xgb_scale_pos", "xgboost", class_weight="scale_pos_weight"),
        ExperimentConfig("E09_hgb_robust", "hist_gradient_boosting", scaling="robust"),
    ]


def save_statistical_comparison(summary: pd.DataFrame, oof_all: pd.DataFrame) -> None:
    baseline_id = "E01_logistic_median_standard"
    baseline = oof_all[oof_all["experiment_id"] == baseline_id].sort_index()
    rows = []
    if baseline.empty:
        return
    y_true = baseline["is_anomaly"].to_numpy()
    base_pred = baseline["oof_prediction"].to_numpy()
    for experiment_id, group in oof_all.groupby("experiment_id"):
        group = group.sort_index()
        pred = group["oof_prediction"].to_numpy()
        p_value = mcnemar_p_value(y_true, base_pred, pred)
        rows.append({"baseline": baseline_id, "experiment_id": experiment_id, "mcnemar_p_value": p_value})
    stat_df = pd.DataFrame(rows).merge(summary[["experiment_id", "f1", "recall", "precision"]], on="experiment_id", how="left")
    stat_df["bonferroni_alpha_0_05"] = 0.05 / max(len(stat_df) - 1, 1)
    stat_df.to_csv(EXPERIMENTS_DIR / "statistical_comparison.csv", index=False)


def create_error_report(best_summary: pd.Series, best_oof: pd.DataFrame, df: pd.DataFrame) -> None:
    errors = best_oof[best_oof["is_anomaly"] != best_oof["oof_prediction"]].copy()
    errors["error_type"] = np.where(errors["is_anomaly"].eq(1), "False Negative", "False Positive")
    errors.to_csv(REPORTS_DIR / "misclassified_cases.csv", index=False)

    status_error = (
        errors.groupby(["machine_status", "error_type"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    status_error.to_csv(REPORTS_DIR / "misclassification_summary.csv", index=False)

    fn = errors[errors["error_type"] == "False Negative"]
    fp = errors[errors["error_type"] == "False Positive"]
    report = [
        "# Misclassification Analysis",
        "",
        f"- Best experiment: {best_summary['experiment_id']}",
        f"- F1: {best_summary['f1']:.4f}",
        f"- Recall: {best_summary['recall']:.4f}",
        f"- Precision: {best_summary['precision']:.4f}",
        f"- False negatives: {len(fn):,}",
        f"- False positives: {len(fp):,}",
        "",
        "## Interpretation",
        "- False negatives are missed anomaly cases and are the highest-risk mistakes in predictive maintenance.",
        "- False positives are unnecessary alerts and should be managed with threshold tuning.",
        "- The Streamlit dashboard lets the user inspect these cases and adjust the decision threshold.",
    ]
    (REPORTS_DIR / "misclassification_analysis.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = load_data()
    df.to_parquet(PROCESSED_DIR / "pump_sensor_labeled.parquet", index=False)
    create_eda_report(df)
    if len(df) > MAX_EXPERIMENT_ROWS:
        sample_frac = MAX_EXPERIMENT_ROWS / len(df)
        df_model = df.groupby("is_anomaly", group_keys=False).sample(frac=sample_frac, random_state=42)
        df_model = df_model.sort_values("timestamp").reset_index(drop=True)
    else:
        df_model = df.copy()
    df_model.to_parquet(PROCESSED_DIR / "pump_sensor_modeling_sample.parquet", index=False)

    all_summaries = []
    all_folds = []
    all_oof = []
    pipelines = {}
    for config in experiment_configs():
        print(f"Running {config.experiment_id}", flush=True)
        summary, oof, model = run_experiment(df_model, config)
        fold_df = summary.pop("fold_metrics")
        all_summaries.append(summary)
        all_folds.append(fold_df)
        all_oof.append(oof)
        pipelines[config.experiment_id] = model

    summary_df = pd.DataFrame(all_summaries).sort_values(["f1", "recall"], ascending=False)
    fold_df = pd.concat(all_folds, ignore_index=True)
    oof_df = pd.concat(all_oof, ignore_index=True)

    summary_df.to_csv(EXPERIMENTS_DIR / "experiment_summary.csv", index=False)
    fold_df.to_csv(EXPERIMENTS_DIR / "fold_metrics.csv", index=False)
    oof_df.to_csv(EXPERIMENTS_DIR / "oof_predictions.csv", index=False)
    save_statistical_comparison(summary_df, oof_df)

    best_id = str(summary_df.iloc[0]["experiment_id"])
    joblib.dump(pipelines[best_id], MODELS_DIR / "best_model.joblib")
    (MODELS_DIR / "best_model_metadata.json").write_text(
        json.dumps(summary_df.iloc[0].to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_oof = oof_df[oof_df["experiment_id"] == best_id].copy()
    create_error_report(summary_df.iloc[0], best_oof, df)
    print("Done")
    print(summary_df[["experiment_id", "f1", "recall", "precision", "pr_auc", "roc_auc"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
