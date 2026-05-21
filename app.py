from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
EXPERIMENTS = ROOT / "experiments"

st.set_page_config(page_title="Pump Sensor Analysis Dashboard", layout="wide")


@st.cache_data
def load_data():
    summary = pd.read_csv(EXPERIMENTS / "experiment_summary.csv")
    fold = pd.read_csv(EXPERIMENTS / "fold_metrics.csv")
    stats = pd.read_csv(EXPERIMENTS / "statistical_comparison.csv")
    oof = pd.read_csv(REPORTS / "best_oof_predictions.csv", parse_dates=["timestamp"])
    labels = pd.read_csv(REPORTS / "label_summary.csv")
    importance = pd.read_csv(REPORTS / "feature_importance.csv")
    feature_stats = pd.read_csv(REPORTS / "feature_group_comparison.csv")
    target_corr = pd.read_csv(REPORTS / "feature_target_correlation.csv")
    pair_corr = pd.read_csv(REPORTS / "feature_pair_correlation.csv")
    errors = pd.read_csv(REPORTS / "error_deep_dive.csv", parse_dates=["timestamp"])
    feature_sample = pd.read_csv(REPORTS / "dashboard_feature_sample.csv", parse_dates=["timestamp"])
    improvement_plan = (REPORTS / "model_improvement_plan.md").read_text(encoding="utf-8")
    return summary, fold, stats, oof, labels, importance, feature_stats, target_corr, pair_corr, errors, feature_sample, improvement_plan


def threshold_scores(df: pd.DataFrame, threshold: float) -> dict:
    y_true = df["is_anomaly"].to_numpy()
    y_pred = (df["oof_probability"].to_numpy() >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_threshold_curve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.01):
        row = threshold_scores(df, float(threshold))
        row["threshold"] = round(float(threshold), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def show_metric_cards(best: pd.Series, baseline: pd.Series, labels: pd.DataFrame, errors: pd.DataFrame) -> None:
    anomaly_count = int(labels.loc[labels["machine_status"].ne("NORMAL"), "count"].sum())
    total_count = int(labels["count"].sum())
    cols = st.columns(5)
    cols[0].metric("최고 모델", best["experiment_id"])
    cols[1].metric("OOF F1", f"{best['f1']:.4f}", f"+{best['f1'] - baseline['f1']:.4f} vs baseline")
    cols[2].metric("Recall", f"{best['recall']:.4f}")
    cols[3].metric("Precision", f"{best['precision']:.4f}")
    cols[4].metric("오분류", f"{len(errors):,}", f"이상 비율 {anomaly_count / total_count:.2%}")


def explain_experiment_effect(row: pd.Series) -> str:
    if row["experiment_id"] == "E00_dummy_baseline":
        return "다수 클래스만 찍는 기준선입니다. 이상 탐지 Recall이 0이라 실제로는 사용할 수 없습니다."
    if row["model_name"] == "logistic":
        return "선형 기준선입니다. 이미 높은 성능이지만 비선형 센서 패턴을 완전히 잡지는 못합니다."
    if row["model_name"] == "random_forest":
        return "비선형 패턴을 잘 잡아 Logistic보다 개선됐습니다. IQR clipping은 오히려 Recall을 낮췄습니다."
    if row["experiment_id"] == "E04_lgbm_base":
        return "가장 균형이 좋은 최종 추천 모델입니다. 별도 샘플링 없이도 F1, Precision, Recall이 모두 높습니다."
    if row["experiment_id"] == "E05_lgbm_class_weight":
        return "Recall이 가장 높은 축입니다. 고장을 놓치는 비용이 크다면 운영 후보가 될 수 있습니다."
    if row["experiment_id"] == "E07_lgbm_p99_over":
        return "Oversampling과 clipping을 넣었지만 기본 LightGBM보다 뚜렷한 이득은 작습니다."
    if row["model_name"] == "xgboost":
        return "Recall은 높지만 Precision이 낮아 불필요 알람이 상대적으로 늘어납니다."
    return "성능은 높지만 최종 모델 대비 명확한 운영상 이점은 제한적입니다."


summary, fold, stats, oof, labels, importance, feature_stats, target_corr, pair_corr, errors, feature_sample, improvement_plan = load_data()
best = summary.iloc[0]
baseline = summary[summary["experiment_id"].eq("E01_logistic_median_standard")].iloc[0]
best_oof = oof.copy()

st.title("Pump Sensor 예지보전 실험 분석 대시보드")
st.caption("실험 결과, 입력 변수 분석, 오분류 심화 분석을 한 화면에서 검토하는 인터랙티브 리포트")
show_metric_cards(best, baseline, labels, errors)

tab_results, tab_features, tab_errors = st.tabs(["탭1: 실험 결과", "탭2: 입력 변수 분석", "탭3: 오분류 데이터 심화 분석"])

with tab_results:
    st.header("실험 결과와 통계검증")
    st.write(
        "모든 모델은 5-fold Stratified CV의 OOF 예측으로 비교했습니다. "
        "Logistic Regression을 실질 baseline으로 두고 McNemar test와 bootstrap F1 신뢰구간을 함께 확인합니다."
    )

    table = summary.merge(
        stats[["experiment_id", "mcnemar_p_value", "bonferroni_alpha_0_05"]],
        on="experiment_id",
        how="left",
    )
    table["significant_vs_logistic"] = table["mcnemar_p_value"] < table["bonferroni_alpha_0_05"]
    table["해석"] = table.apply(explain_experiment_effect, axis=1)
    display_cols = [
        "experiment_id",
        "model_name",
        "f1",
        "recall",
        "precision",
        "pr_auc",
        "roc_auc",
        "f1_ci_low",
        "f1_ci_high",
        "mcnemar_p_value",
        "significant_vs_logistic",
        "outlier_strategy",
        "feature_set",
        "sampler",
        "class_weight",
        "해석",
    ]
    st.dataframe(
        table[display_cols].style.format(
            {
                "f1": "{:.4f}",
                "recall": "{:.4f}",
                "precision": "{:.4f}",
                "pr_auc": "{:.4f}",
                "roc_auc": "{:.4f}",
                "f1_ci_low": "{:.4f}",
                "f1_ci_high": "{:.4f}",
                "mcnemar_p_value": "{:.2e}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns([1.1, 0.9])
    with left:
        fig = px.bar(
            summary.sort_values("f1"),
            x="f1",
            y="experiment_id",
            color="model_name",
            orientation="h",
            title="OOF F1 기준 실험 순위",
            hover_data=["recall", "precision", "sampler", "class_weight", "outlier_strategy"],
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.box(
            fold,
            x="f1",
            y="experiment_id",
            points="all",
            orientation="h",
            title="Fold별 F1 안정성",
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("시도한 방법론과 효과 요약")
    st.markdown(
        """
        - **Logistic Regression**: 선형 baseline인데도 성능이 높아 센서값과 이상 상태의 분리가 강함을 확인했습니다.
        - **RandomForest**: 비선형 모델로 baseline보다 개선됐지만 LightGBM보다는 낮았습니다.
        - **IQR clipping**: 이상치가 실제 이상 신호일 수 있어 성능 개선으로 이어지지 않았습니다.
        - **LightGBM 기본형**: 별도 샘플링 없이 가장 균형 좋은 성능을 냈습니다.
        - **Class weight / Oversampling / XGBoost scale_pos_weight**: Recall을 올리는 방향에는 도움되지만 Precision 비용이 생길 수 있습니다.
        """
    )

    st.subheader("향후 추가 실험 방안")
    st.markdown(improvement_plan)

with tab_features:
    st.header("입력 변수 분석")
    st.write(
        "최고 모델의 Feature Importance를 기준으로 중요한 변수와 덜 중요한 변수를 나누고, "
        "정상/이상 그룹의 통계 차이와 상관관계를 함께 확인합니다."
    )

    top_n = st.slider("중요 변수 개수", 5, 20, 10)
    top_features = importance.head(top_n)
    low_features = importance.tail(top_n).sort_values("importance", ascending=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            top_features.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title=f"중요 변수 Top {top_n}",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(
            low_features.sort_values("importance", ascending=False),
            x="importance",
            y="feature",
            orientation="h",
            title=f"중요도 낮은 변수 Bottom {top_n}",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("중요 변수의 정상/이상 통계 차이")
    stat_cols = [
        "feature",
        "rank",
        "importance_pct",
        "normal_mean",
        "anomaly_mean",
        "normal_median",
        "anomaly_median",
        "cohen_d_like",
        "mannwhitney_p_value",
        "normal_missing_rate",
        "anomaly_missing_rate",
    ]
    st.dataframe(
        feature_stats[stat_cols].head(20).style.format(
            {
                "importance_pct": "{:.2%}",
                "normal_mean": "{:.3f}",
                "anomaly_mean": "{:.3f}",
                "normal_median": "{:.3f}",
                "anomaly_median": "{:.3f}",
                "cohen_d_like": "{:.3f}",
                "mannwhitney_p_value": "{:.2e}",
                "normal_missing_rate": "{:.2%}",
                "anomaly_missing_rate": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("EDA에서 얻은 추가 힌트")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            target_corr.head(15).sort_values("target_correlation"),
            x="target_correlation",
            y="feature",
            orientation="h",
            title="이상 여부와 상관이 큰 변수",
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(
            pair_corr.head(15).style.format({"abs_correlation": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("상관이 높은 변수 쌍은 중복 정보일 수 있어 변수 제거/차원 축소 후보입니다.")

    selected_feature = st.selectbox("분포를 볼 변수", importance["feature"].head(30).tolist())
    if selected_feature in feature_sample.columns:
        plot_df = feature_sample[[selected_feature, "machine_status", "is_anomaly"]].dropna()
        fig = px.violin(
            plot_df,
            x="machine_status",
            y=selected_feature,
            color="machine_status",
            box=True,
            points=False,
            title=f"{selected_feature} 상태별 분포",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab_errors:
    st.header("오분류 데이터 심화 분석")
    st.write(
        "최고 성능 모델이 틀린 케이스를 직접 확인합니다. "
        "Threshold 근처의 애매한 오분류와, 모델이 크게 확신했는데 틀린 오분류를 분리해 봅니다."
    )

    threshold = st.slider("검토 threshold", 0.05, 0.95, 0.50, 0.01)
    threshold_metrics = threshold_scores(best_oof, threshold)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1", f"{threshold_metrics['f1']:.4f}")
    m2.metric("Recall", f"{threshold_metrics['recall']:.4f}")
    m3.metric("Precision", f"{threshold_metrics['precision']:.4f}")
    m4.metric("FN / FP", f"{threshold_metrics['fn']} / {threshold_metrics['fp']}")

    curve = make_threshold_curve(best_oof)
    fig = go.Figure()
    for metric_name in ["f1", "recall", "precision"]:
        fig.add_trace(go.Scatter(x=curve["threshold"], y=curve[metric_name], mode="lines", name=metric_name))
    fig.add_vline(x=threshold, line_dash="dash", annotation_text=f"threshold={threshold:.2f}")
    fig.update_layout(title="Threshold 변화에 따른 성능", xaxis_title="Threshold", yaxis_title="Score")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([0.9, 1.1])
    with left:
        cm = np.array([[threshold_metrics["tn"], threshold_metrics["fp"]], [threshold_metrics["fn"], threshold_metrics["tp"]]])
        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred Normal", "Pred Anomaly"],
                y=["True Normal", "True Anomaly"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig.update_layout(title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        bucket = errors.groupby(["error_type", "error_bucket", "label_review_flag"]).size().reset_index(name="count")
        fig = px.bar(bucket, x="error_type", y="count", color="label_review_flag", barmode="group", title="오분류 유형과 라벨 재검토 우선순위")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("아쉽게 틀린 케이스 vs 크게 틀린 케이스")
    near = errors[errors["error_bucket"].eq("Near-threshold miss")].sort_values("margin_to_threshold").head(20)
    confident = errors[errors["error_bucket"].eq("Confident miss")].sort_values("margin_to_threshold", ascending=False).head(20)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Threshold 근처의 애매한 오분류")
        st.dataframe(near, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("#### 모델이 크게 확신했지만 틀린 오분류")
        st.dataframe(confident, use_container_width=True, hide_index=True)

    st.subheader("직접 샘플 검토")
    filter_choice = st.selectbox(
        "샘플 유형",
        ["전체 오분류", "False Negative", "False Positive", "라벨 재검토 High", "Near-threshold miss", "Confident miss"],
    )
    sample_view = errors.copy()
    if filter_choice == "False Negative":
        sample_view = sample_view[sample_view["error_type"].eq("False Negative")]
    elif filter_choice == "False Positive":
        sample_view = sample_view[sample_view["error_type"].eq("False Positive")]
    elif filter_choice == "라벨 재검토 High":
        sample_view = sample_view[sample_view["label_review_flag"].str.startswith("High")]
    elif filter_choice in {"Near-threshold miss", "Confident miss"}:
        sample_view = sample_view[sample_view["error_bucket"].eq(filter_choice)]

    st.dataframe(
        sample_view.sort_values("margin_to_threshold", ascending=False).head(50),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("오분류 분석 기반 고도화 아이디어")
    st.markdown(
        """
        - **Near-threshold miss**: 판단 경계가 애매한 케이스입니다. threshold 정책과 비용 기반 의사결정을 추가하는 것이 우선입니다.
        - **Confident miss**: 모델이 강하게 확신했는데 라벨과 다릅니다. 라벨 오류, 센서 이상, 상태 전환 구간 여부를 우선 검토해야 합니다.
        - **False Negative**: 실제 이상을 정상으로 본 케이스입니다. 예지보전에서는 가장 위험하므로 Recall 우선 threshold와 class weight 모델을 운영 후보로 비교해야 합니다.
        - **라벨 재검토 High**: 센서 프로파일이 예측 클래스에 더 가까운 케이스입니다. 라벨링 오류 또는 상태 정의 불명확 가능성이 있습니다.
        """
    )
