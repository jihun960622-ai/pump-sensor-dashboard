from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
EXPERIMENTS_DIR = ROOT / "experiments"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"


def clean_feature_name(name: str) -> str:
    return name.replace("num__", "")


def load_feature_names(model, sample: pd.DataFrame) -> list[str]:
    try:
        names = model.named_steps["preprocess"].get_feature_names_out()
        return [clean_feature_name(name) for name in names]
    except Exception:
        return [
            col
            for col in sample.columns
            if col not in {"timestamp", "machine_status", "is_anomaly"} and pd.api.types.is_numeric_dtype(sample[col])
        ]


def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).ravel()
    else:
        importance = np.zeros(len(feature_names))

    importance = np.asarray(importance, dtype=float)
    if importance.sum() > 0:
        importance_pct = importance / importance.sum()
    else:
        importance_pct = importance
    return (
        pd.DataFrame({"feature": feature_names, "importance": importance, "importance_pct": importance_pct})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
        .assign(rank=lambda x: np.arange(1, len(x) + 1))
    )


def compare_feature_groups(sample: pd.DataFrame, feature_importance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = feature_importance["feature"].tolist()
    normal = sample[sample["is_anomaly"] == 0]
    anomaly = sample[sample["is_anomaly"] == 1]
    for feature in features:
        if feature not in sample.columns:
            continue
        normal_values = normal[feature].dropna()
        anomaly_values = anomaly[feature].dropna()
        normal_std = normal_values.std()
        anomaly_std = anomaly_values.std()
        pooled = np.sqrt((normal_std**2 + anomaly_std**2) / 2)
        effect_size = (anomaly_values.mean() - normal_values.mean()) / pooled if pooled and not np.isnan(pooled) else np.nan
        try:
            p_value = stats.mannwhitneyu(normal_values, anomaly_values, alternative="two-sided").pvalue
        except Exception:
            p_value = np.nan
        rows.append(
            {
                "feature": feature,
                "normal_mean": normal_values.mean(),
                "anomaly_mean": anomaly_values.mean(),
                "normal_median": normal_values.median(),
                "anomaly_median": anomaly_values.median(),
                "normal_std": normal_std,
                "anomaly_std": anomaly_std,
                "cohen_d_like": effect_size,
                "mannwhitney_p_value": p_value,
                "normal_missing_rate": normal[feature].isna().mean(),
                "anomaly_missing_rate": anomaly[feature].isna().mean(),
            }
        )
    result = pd.DataFrame(rows)
    return feature_importance.merge(result, on="feature", how="left")


def create_correlation_hints(sample: pd.DataFrame, feature_importance: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_features = [col for col in feature_importance["feature"].head(20) if col in sample.columns]
    corr_to_target = []
    for feature in numeric_features:
        corr = sample[[feature, "is_anomaly"]].corr(numeric_only=True).iloc[0, 1]
        corr_to_target.append({"feature": feature, "target_correlation": corr})

    corr_matrix = sample[numeric_features].corr(numeric_only=True).abs()
    pairs = []
    for i, left in enumerate(numeric_features):
        for right in numeric_features[i + 1 :]:
            pairs.append({"feature_a": left, "feature_b": right, "abs_correlation": corr_matrix.loc[left, right]})
    return (
        pd.DataFrame(corr_to_target).sort_values("target_correlation", key=lambda s: s.abs(), ascending=False),
        pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False).head(30),
    )


def build_error_deep_dive(sample: pd.DataFrame, oof: pd.DataFrame, feature_importance: pd.DataFrame) -> pd.DataFrame:
    best_id = pd.read_csv(EXPERIMENTS_DIR / "experiment_summary.csv").iloc[0]["experiment_id"]
    best_oof = oof[oof["experiment_id"] == best_id].reset_index(drop=True).copy()
    joined = sample.reset_index(drop=True).join(best_oof[["oof_probability", "oof_prediction", "fold"]])
    joined["correct"] = joined["is_anomaly"] == joined["oof_prediction"]
    joined["margin_to_threshold"] = (joined["oof_probability"] - 0.5).abs()
    joined["error_type"] = np.select(
        [
            (joined["is_anomaly"] == 1) & (joined["oof_prediction"] == 0),
            (joined["is_anomaly"] == 0) & (joined["oof_prediction"] == 1),
        ],
        ["False Negative", "False Positive"],
        default="Correct",
    )

    top_features = [f for f in feature_importance["feature"].head(8) if f in joined.columns]
    centroids = joined.groupby("is_anomaly")[top_features].median(numeric_only=True)
    scale = joined[top_features].std(numeric_only=True).replace(0, 1)

    def distance_to_class(row, label: int) -> float:
        values = row[top_features]
        return float(np.sqrt((((values - centroids.loc[label]) / scale) ** 2).sum()))

    joined["distance_to_normal_profile"] = joined.apply(lambda row: distance_to_class(row, 0), axis=1)
    joined["distance_to_anomaly_profile"] = joined.apply(lambda row: distance_to_class(row, 1), axis=1)
    joined["profile_closer_to_prediction"] = np.where(
        joined["oof_prediction"] == 1,
        joined["distance_to_anomaly_profile"] < joined["distance_to_normal_profile"],
        joined["distance_to_normal_profile"] < joined["distance_to_anomaly_profile"],
    )
    joined["label_review_flag"] = np.where(
        (~joined["correct"]) & (joined["margin_to_threshold"] >= 0.35) & joined["profile_closer_to_prediction"],
        "High: confident error and profile matches prediction",
        np.where((~joined["correct"]) & (joined["margin_to_threshold"] <= 0.08), "Medium: near threshold ambiguity", "Low"),
    )

    errors = joined[joined["error_type"] != "Correct"].copy()
    errors["error_bucket"] = np.where(errors["margin_to_threshold"] <= 0.08, "Near-threshold miss", "Confident miss")
    selected_columns = [
        "timestamp",
        "machine_status",
        "is_anomaly",
        "oof_probability",
        "oof_prediction",
        "fold",
        "error_type",
        "error_bucket",
        "margin_to_threshold",
        "label_review_flag",
        "distance_to_normal_profile",
        "distance_to_anomaly_profile",
        *top_features,
    ]
    return errors[selected_columns].sort_values(["error_bucket", "margin_to_threshold"])


def create_improvement_plan(
    feature_importance: pd.DataFrame,
    feature_stats: pd.DataFrame,
    error_deep_dive: pd.DataFrame,
) -> None:
    top_features = ", ".join(feature_importance["feature"].head(5).tolist())
    suspicious_count = int((error_deep_dive["label_review_flag"].str.startswith("High")).sum())
    near_count = int((error_deep_dive["error_bucket"] == "Near-threshold miss").sum())
    text = f"""# 모델 고도화 재계획

## 새로 확인한 인사이트

- 최고 모델은 소수의 센서 변수에 강하게 의존합니다. 상위 중요 변수는 `{top_features}`입니다.
- 오분류 중 threshold 근처에서 갈린 애매한 케이스는 {near_count}건입니다.
- 모델이 크게 확신했지만 라벨과 다른 케이스 중 라벨 재검토 우선순위가 높은 건은 {suspicious_count}건입니다.
- 현재 성능이 매우 높으므로 단순 모델 교체보다 검증 방식, 라벨 품질, threshold 운영 정책이 더 중요합니다.

## 다음 실험 우선순위

1. Time-based validation을 추가합니다.
   - 현재 5-fold Stratified CV는 클래스 비율 검증에는 좋지만, 실제 운영처럼 미래 데이터를 맞히는 검증은 아닙니다.
   - 시간 기준 train/test split을 별도로 만들어 성능이 유지되는지 확인합니다.

2. 라벨 재검토 프로세스를 추가합니다.
   - `reports/error_deep_dive.csv`에서 `label_review_flag`가 High인 케이스를 먼저 확인합니다.
   - 센서 프로파일이 예측 클래스와 더 가까운지, 실제 라벨이 잘못되었을 가능성이 있는지 검토합니다.

3. Threshold 정책을 목적별로 나눕니다.
   - 안전 우선: Recall을 높여 놓친 이상을 최소화합니다.
   - 운영 효율 우선: Precision을 높여 불필요한 알람을 줄입니다.
   - 대시보드에서 현장 비용 가정을 넣고 threshold를 선택할 수 있게 합니다.

4. 중요 변수 기반 feature engineering을 강화합니다.
   - 상위 센서의 rolling mean, rolling std, diff, lag feature를 집중적으로 추가합니다.
   - 중요도가 낮은 변수는 제거 실험을 통해 모델 단순화 가능성을 검토합니다.

5. 이상 상태 세분화를 재검토합니다.
   - `BROKEN`은 7건뿐이라 별도 분류가 어렵습니다.
   - 대신 `RECOVERING` 안에서 고장 직전 구간을 시간 기반으로 나누는 weak label을 만들 수 있는지 확인합니다.

## 성공 기준

- Time-based holdout에서도 F1/Recall이 크게 하락하지 않아야 합니다.
- False Negative가 줄어들거나, 줄지 않더라도 라벨 오류/애매 케이스에 대한 설명력이 좋아져야 합니다.
- 최종 모델은 점수뿐 아니라 해석가능성, 알람 비용, 유지보수 용이성을 함께 만족해야 합니다.
"""
    (REPORTS_DIR / "model_improvement_plan.md").write_text(text, encoding="utf-8")


def main() -> None:
    sample = pd.read_parquet(DATA_DIR / "pump_sensor_labeled.parquet")
    oof = pd.read_csv(EXPERIMENTS_DIR / "oof_predictions.csv", parse_dates=["timestamp"])
    model = joblib.load(MODELS_DIR / "best_model.joblib")

    feature_names = load_feature_names(model, sample)
    feature_importance = get_feature_importance(model, feature_names)
    feature_stats = compare_feature_groups(sample, feature_importance)
    corr_target, corr_pairs = create_correlation_hints(sample, feature_importance)
    error_deep_dive = build_error_deep_dive(sample, oof, feature_importance)

    feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    feature_stats.to_csv(REPORTS_DIR / "feature_group_comparison.csv", index=False)
    corr_target.to_csv(REPORTS_DIR / "feature_target_correlation.csv", index=False)
    corr_pairs.to_csv(REPORTS_DIR / "feature_pair_correlation.csv", index=False)
    error_deep_dive.to_csv(REPORTS_DIR / "error_deep_dive.csv", index=False)
    create_improvement_plan(feature_importance, feature_stats, error_deep_dive)


if __name__ == "__main__":
    main()
