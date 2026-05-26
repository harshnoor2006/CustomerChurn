# ChurnSense (Streamlit) — Telco Churn App

A polished Streamlit app for **Telco customer churn prediction** based on the pipeline in your notebook.

## What you get
- 📊 **Overview**: KPIs + performance snapshot from `metrics.json`
- 🧑‍💼 **Single prediction**: guided form + raw row editor
- 🧾 **Batch scoring**: upload CSV → download scored CSV
- 🧠 **Explainability**: feature importance + top churn drivers
- 🛠️ **Train / Refit**: train a model in-app (or via CLI) and save artifacts

## Quickstart

### 1) Install dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Train artifacts (choose one)

**Option A — Train from your notebook**
Your notebook already saves:
- `outputs/best_churn_model.joblib`
- `outputs/metrics.json`
- `outputs/feature_importance.csv`
- `outputs/top_churn_drivers.json`

Copy that `outputs/` folder next to `app.py` (or point the app to it in the sidebar).

**Option B — Train via CLI**
```bash
python train.py --data path/to/telco_churn.csv --out outputs
# If you want lightweight tuning (slower):
python train.py --data path/to/telco_churn.csv --out outputs --tuned
```

**Option C — Train inside the app**
Open the app → `Train / Refit` tab → upload a labeled CSV containing a `Churn` column.

### 3) Run the app
```bash
streamlit run app.py
```

## Notes on input data
- The app tries to coerce `TotalCharges` to numeric (common Telco dataset quirk).
- If `customerID` exists, training drops it automatically.
- `Churn` may be `Yes/No` or `0/1`.

## Customization ideas
- Add customer value (ARPU/LTV) and optimize retention campaigns by **expected value saved**
- Add SHAP explanations (`pip install shap`) and show per-customer explanations
- Connect to a feature store / warehouse (Snowflake, BigQuery, etc.)

---
Made to feel “2026-ready” with subtle gradients + glassmorphism — without breaking Streamlit defaults.
