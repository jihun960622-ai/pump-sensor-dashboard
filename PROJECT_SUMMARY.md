# Pump Sensor 예지보전 ML 프로젝트 결과 요약

## 데이터

- Kaggle dataset: `nphantawee/pump-sensor-data`
- 원본 파일: `data/raw/sensor.csv`
- 전체 행 수: 220,320
- 센서 컬럼 수: 52
- 라벨 컬럼: `machine_status`
- 원본 라벨 분포:
  - `NORMAL`: 205,836
  - `RECOVERING`: 14,477
  - `BROKEN`: 7

## 문제 정의

`BROKEN`이 7건뿐이라 3-class 분류를 안정적으로 검증하기 어렵습니다. 따라서 기본 모델링 과제는 다음 이진 분류로 정의했습니다.

- `0`: `NORMAL`
- `1`: `RECOVERING` 또는 `BROKEN`

이 모델은 펌프 센서 상태가 정상인지, 점검이 필요한 이상 상태인지 판단하는 예지보전 모델입니다.

## 실험 설계

- 검증 방식: 5-fold Stratified CV
- 핵심 성능 기준: OOF prediction
- 주요 지표: F1, Recall, Precision, PR-AUC, ROC-AUC, Balanced Accuracy
- 통계검증:
  - bootstrap F1 confidence interval
  - Logistic Regression baseline 대비 McNemar test
  - multiple comparison을 고려한 Bonferroni 기준값 제공
- 모델링 실험은 클래스 비율을 유지한 80,000행 샘플에서 수행했습니다.
- 전체 데이터는 EDA와 최종 산출물에 유지했습니다.

## 비교한 실험

- Dummy baseline
- Logistic Regression
- RandomForest
- RandomForest + IQR clipping
- LightGBM baseline
- LightGBM + class weight
- LightGBM + diff feature
- LightGBM + percentile clipping + oversampling
- XGBoost + scale_pos_weight
- HistGradientBoosting + RobustScaler

## 주요 결과

최고 OOF F1은 `E04_lgbm_base`가 기록했습니다.

- F1: 0.9982
- Recall: 0.9975
- Precision: 0.9989
- PR-AUC: 0.9996
- ROC-AUC: 0.9998
- False Negative: 13
- False Positive: 6

다만 `E05_lgbm_class_weight`는 Recall이 더 높아 고장 미탐을 줄이는 관점에서 운영 후보가 될 수 있습니다.

## 해석

이 데이터셋은 센서 패턴만으로 정상/이상 상태가 매우 잘 구분됩니다. 성능이 높게 나왔기 때문에 단순 점수 경쟁보다는 다음 질문이 더 중요합니다.

- 고장을 놓친 13건은 어떤 센서 패턴을 보였는가?
- Recall을 높이기 위해 threshold를 낮추면 False Positive가 얼마나 늘어나는가?
- class weight 모델이 운영 관점에서 더 적합한가?
- 시간 순서 기반 검증을 적용해도 성능이 유지되는가?

## 산출물

- EDA 요약: `reports/eda_summary.md`
- 결측치 요약: `reports/missing_summary.csv`
- 센서 분포 요약: `reports/sensor_distribution_summary.csv`
- 실험 요약: `experiments/experiment_summary.csv`
- Fold별 성능: `experiments/fold_metrics.csv`
- OOF 예측값: `experiments/oof_predictions.csv`
- 통계검증: `experiments/statistical_comparison.csv`
- 오분류 케이스: `reports/misclassified_cases.csv`
- 오분류 분석: `reports/misclassification_analysis.md`
- 최종 모델: `models/best_model.joblib`
- Streamlit 앱: `app.py`

## 실행 방법

```powershell
cd "C:\Users\USER\Desktop\Day3"
.\.venv\Scripts\python.exe src\run_project.py
.\.venv\Scripts\streamlit.exe run app.py
```

