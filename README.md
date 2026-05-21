# Pump Sensor Predictive Maintenance Dashboard

Streamlit dashboard for analyzing pump sensor predictive-maintenance experiments.

## What This App Shows

- Experiment comparison with OOF metrics and statistical validation
- Feature importance and sensor-level EDA
- Misclassification deep dive with near-threshold and confident error cases
- Model improvement plan based on additional insights

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\streamlit run app.py
```

## Streamlit Cloud

Main file path:

```text
app.py
```

This deployment version uses compact CSV artifacts under `reports/` and `experiments/`.
Large local files such as raw data, processed parquet files, full OOF predictions, models,
and `.env` are intentionally excluded from Git.

