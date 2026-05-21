# Misclassification Analysis

- Best experiment: E04_lgbm_base
- F1: 0.9994
- Recall: 0.9992
- Precision: 0.9996
- False negatives: 12
- False positives: 6

## Interpretation
- False negatives are missed anomaly cases and are the highest-risk mistakes in predictive maintenance.
- False positives are unnecessary alerts and should be managed with threshold tuning.
- The Streamlit dashboard lets the user inspect these cases and adjust the decision threshold.