\
# ChurnSense — Telco Customer Churn Prediction (Streamlit app)
# -----------------------------------------------------------
# Drop this folder anywhere, install requirements, then:
#   streamlit run app.py
#
# Artifacts expected (by default in ./outputs):
#   - best_churn_model.joblib
#   - metrics.json
#   - feature_importance.csv (optional)
#   - top_churn_drivers.json (optional)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.churn_pipeline import (
    align_to_expected_columns,
    clean_inference_frame,
    get_cat_options_from_pipeline,
    get_expected_columns_from_pipeline,
    get_feature_groups,
    load_artifacts_from_dir,
    predict_churn_proba,
    train_best_model_from_frame,
)
from src.ui import inject_css, render_footer, render_hero, risk_chip, sparkline


# ---------------------------
# Metrics helpers (robust to schema variants)
# ---------------------------
def _coerce_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _get_metrics_block(metrics_dict: Optional[Dict[str, Any]], key: str, fallbacks: list[str]) -> Dict[str, Any]:
    if not isinstance(metrics_dict, dict):
        return {}
    if key in metrics_dict and isinstance(metrics_dict[key], dict):
        return metrics_dict[key]
    for fb in fallbacks:
        if fb in metrics_dict and isinstance(metrics_dict[fb], dict):
            return metrics_dict[fb]
    # Some training scripts store metrics flat at the top level
    flat_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
    if flat_keys.issubset(metrics_dict.keys()):
        return metrics_dict
    return {}


def _fmt_metric(block: Dict[str, Any], key: str) -> str:
    val = _coerce_float(block.get(key))
    if np.isfinite(val):
        return f"{val:.3f}"
    return "â€”"


def _looks_like_all_zero_metrics(block: Dict[str, Any]) -> bool:
    keys = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
    vals = [_coerce_float(block.get(k)) for k in keys]
    if not vals:
        return False
    # If everything is 0.0 (or NaN), we treat it as suspicious.
    return all((not np.isfinite(v) or v == 0.0) for v in vals)


def _load_metrics_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


# ---------------------------
# Page config + global styles
# ---------------------------
st.set_page_config(
    page_title="ChurnSense • Telco Churn Cockpit",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
render_hero(
    title="ChurnSense",
    subtitle="A modern churn prediction cockpit for Telco teams — fast scoring and explainability.",
    badge_text="",
)

# ---------------------------
# Sidebar: artifacts + actions
# ---------------------------
st.sidebar.markdown("### 📦 Artifacts")
artifact_dir = Path(st.sidebar.text_input("Artifacts folder", value="outputs").strip() or "outputs")
artifact_dir.mkdir(parents=True, exist_ok=True)

# Load artifacts (cached internally)
model, metrics, importance_df, drivers = load_artifacts_from_dir(artifact_dir)

if model is None:
    st.sidebar.error("Model not found.")
else:
    st.sidebar.success("Model loaded ✅")

if metrics is None:
    st.sidebar.warning("metrics.json not found (dashboard will be limited).")
else:
    best_model_name = metrics.get("best_model", "best_model")
    st.sidebar.markdown(f"**Best model:** `{best_model_name}`")

# Convenience: extract schema from pipeline if we have a model
expected_cols: Optional[list[str]] = None
cat_options: Dict[str, list[str]] = {}
if model is not None:
    expected_cols = get_expected_columns_from_pipeline(model)
    cat_options = get_cat_options_from_pipeline(model)

# --------------------------------
# Main navigation (tabs)
# --------------------------------
tabs = st.tabs(
    [
        "Overview",
        "Single Prediction",
        "Explainability",
    ]
)

# ---------------------------
# Tab 1 — Overview
# ---------------------------
with tabs[0]:
    left, right = st.columns([1.35, 1.0], gap="large")

    with left:
        st.markdown("#### Model + dataset summary")
        if metrics is None:
            st.info(
                "Drop `metrics.json` into your artifacts folder to unlock model performance, class balance, and training details."
            )
        else:
            shape = metrics.get("dataset_shape", {})
            dist = metrics.get("class_distribution", {})
            m05 = _get_metrics_block(
                metrics,
                "test_metrics_threshold_0_5",
                ["test_metrics_0_5", "test_metrics_0.5", "metrics_0_5", "metrics_0.5", "test_metrics"],
            )
            m04 = _get_metrics_block(
                metrics,
                "test_metrics_threshold_0_4",
                ["test_metrics_0_4", "test_metrics_0.4", "metrics_0_4", "metrics_0.4"],
            )
            if _looks_like_all_zero_metrics(m05):
                # Fallback: try common artifact locations if current metrics look empty/zeroed.
                fallback_paths = [
                    Path("outputs") / "metrics.json",
                    Path(__file__).parent / "outputs" / "metrics.json",
                ]
                for p in fallback_paths:
                    alt = _load_metrics_file(p)
                    alt_m05 = _get_metrics_block(
                        alt,
                        "test_metrics_threshold_0_5",
                        ["test_metrics_0_5", "test_metrics_0.5", "metrics_0_5", "metrics_0.5", "test_metrics"],
                    )
                    if alt_m05 and not _looks_like_all_zero_metrics(alt_m05):
                        metrics = alt
                        m05 = alt_m05
                        m04 = _get_metrics_block(
                            alt,
                            "test_metrics_threshold_0_4",
                            ["test_metrics_0_4", "test_metrics_0.4", "metrics_0_4", "metrics_0.4"],
                        )
                        st.info(f"Loaded metrics from fallback: `{p}`")
                        break
            if not m05:
                st.warning(
                    "Metrics loaded, but performance keys were not found. "
                    "Check that `metrics.json` includes `test_metrics_threshold_0_5`."
                )

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            with kpi1:
                st.metric("Rows", f"{shape.get('rows', '—')}")
            with kpi2:
                st.metric("Columns", f"{shape.get('cols', '—')}")
            with kpi3:
                st.metric("Churn=1", f"{dist.get('churn_1_yes', '—')}")
            with kpi4:
                st.metric("Churn=0", f"{dist.get('churn_0_no', '—')}")

            st.markdown("#### Threshold sensitivity")
            st.caption("Compare performance at thresholds 0.50 vs 0.40 (often used to prioritize recall).")
            df_thr = pd.DataFrame(
                [
                    {
                        "threshold": m05.get("threshold", 0.5),
                        "accuracy": _coerce_float(m05.get("accuracy")),
                        "precision": _coerce_float(m05.get("precision")),
                        "recall": _coerce_float(m05.get("recall")),
                        "f1": _coerce_float(m05.get("f1")),
                        "roc_auc": _coerce_float(m05.get("roc_auc")),
                        "pr_auc": _coerce_float(m05.get("pr_auc")),
                    },
                    {
                        "threshold": m04.get("threshold", 0.4),
                        "accuracy": _coerce_float(m04.get("accuracy")),
                        "precision": _coerce_float(m04.get("precision")),
                        "recall": _coerce_float(m04.get("recall")),
                        "f1": _coerce_float(m04.get("f1")),
                        "roc_auc": _coerce_float(m04.get("roc_auc")),
                        "pr_auc": _coerce_float(m04.get("pr_auc")),
                    },
                ]
            )
            st.dataframe(df_thr, use_container_width=True, hide_index=True)

    with right:
        st.markdown("#### What changed your model the most?")
        if importance_df is None or importance_df.empty:
            st.info("Add `feature_importance.csv` to see top drivers here.")
        else:
            top = importance_df.sort_values("abs_importance", ascending=False).head(12).copy()
            # Tiny “sparkline-ish” indicator so the panel feels alive
            spark = sparkline((top["importance"].values * 100).tolist(), width=120, height=28)
            st.markdown(spark, unsafe_allow_html=True)

            st.caption("Top 12 features by absolute importance")
            st.dataframe(
                top[["feature", "importance"]].reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### Artifacts status")
        st.write(
            {
                "artifact_dir": str(artifact_dir),
                "model_loaded": model is not None,
                "metrics_loaded": metrics is not None,
                "feature_importance_loaded": importance_df is not None,
                "top_drivers_loaded": drivers is not None,
            }
        )
        with st.expander("Metrics debug", expanded=False):
            st.caption(f"metrics_path: {artifact_dir / 'metrics.json'}")
            st.json(metrics or {})

# ---------------------------
# Tab 2 — Single prediction
# ---------------------------
with tabs[1]:
    st.markdown("#### Score a single customer")
    if model is None:
        st.warning("No model loaded yet. Add artifacts to the `outputs` folder first.")
    else:
        threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)
        st.caption("Tip: keep 0.50 for balanced decisions, or drop it (e.g., 0.40) to prioritize catching churners.")

        if expected_cols is None:
            st.error("Could not infer expected columns from the model pipeline.")
        else:
            # Guided form grouped into “telco-ish” sections
            groups = get_feature_groups(expected_cols)

            row_dict: Dict[str, Any] = {}
            with st.form("guided_form", clear_on_submit=False):
                st.markdown("##### Customer profile")
                cols = st.columns(3)
                # Render grouped widgets
                for gi, (gname, features) in enumerate(groups.items()):
                    with cols[gi % 3]:
                        st.markdown(f"**{gname}**")
                        for feat in features:
                            if feat in cat_options and len(cat_options[feat]) > 0:
                                # Categorical
                                opts = [str(x) for x in cat_options[feat]]
                                row_dict[feat] = st.selectbox(feat, options=opts, index=0, key=f"cat_{feat}")
                            else:
                                # Numeric / unknown
                                # Heuristics for nicer UX on common telco columns
                                if feat.lower() == "tenure":
                                    row_dict[feat] = st.slider(feat, 0, 72, 12, 1, key=f"num_{feat}")
                                elif feat.lower() == "seniorcitizen":
                                    row_dict[feat] = 1 if st.selectbox(
                                        feat, ["No", "Yes"], key=f"cat_{feat}"
                                    ) == "Yes" else 0
                                elif feat.lower() == "partner":
                                    row_dict[feat] = st.selectbox(
                                        feat, ["No", "Yes"], key=f"cat_{feat}"
                                    )
                                elif feat.lower() in {"monthlycharges", "monthly_charges"}:
                                    row_dict[feat] = st.slider(feat, 0.0, 200.0, 70.0, 0.5, key=f"num_{feat}")
                                elif feat.lower() in {"totalcharges", "total_charges"}:
                                    row_dict[feat] = st.number_input(feat, min_value=0.0, value=1000.0, step=10.0, key=f"num_{feat}")
                                else:
                                    row_dict[feat] = st.number_input(feat, value=0.0, step=1.0, key=f"num_{feat}")

                submitted = st.form_submit_button("✨ Score this customer", type="primary", use_container_width=True)

            row = pd.DataFrame([row_dict])

            if not submitted:
                st.info("Fill the form and hit **Score this customer**.")
            else:
                # Clean + align + predict
                row_clean = clean_inference_frame(row)
                row_aligned = align_to_expected_columns(row_clean, expected_cols)
                proba = float(predict_churn_proba(model, row_aligned)[0])
                pred = int(proba >= threshold)

                # UI: results
                r1, r2, r3 = st.columns([1.1, 1.0, 1.1], gap="large")
                with r1:
                    st.markdown("##### Probability of churn")
                    st.metric("Churn probability", f"{proba:.3f}")
                    st.progress(min(max(proba, 0.0), 1.0))

                with r2:
                    st.markdown("##### Decision")
                    st.markdown(risk_chip(proba, threshold), unsafe_allow_html=True)
                    st.write(
                        {
                            "threshold": float(threshold),
                            "prediction": "CHURN" if pred == 1 else "NO CHURN",
                        }
                    )

                with r3:
                    st.markdown("##### Suggested next action")
                    if pred == 1:
                        st.success("Route to retention playbook (offer/discount, proactive support, contract upgrade).")
                        st.caption("Tip: prioritize customers with *high* probability AND high expected value.")
                    else:
                        st.info("Keep in nurture track (upsell bundles, improve service quality, monitor changes).")

                with st.expander("See the exact row that was scored", expanded=False):
                    st.dataframe(row_aligned, use_container_width=True)

# ---------------------------
# Tab 3 — Explainability
# ---------------------------
with tabs[2]:
    st.markdown("#### Explainability (drivers & feature importance)")
    if model is None:
        st.warning("Load or train a model first.")
    else:
        c1, c2 = st.columns([1.05, 0.95], gap="large")
        with c1:
            st.markdown("##### Feature importance")
            if importance_df is None or importance_df.empty:
                st.info("Add `feature_importance.csv` (from your notebook) to show importance plots here.")
            else:
                show_n = st.slider("How many features to show", 5, 30, 15, 1)
                top = importance_df.sort_values("abs_importance", ascending=False).head(show_n).copy()
                top["direction"] = np.where(top["importance"] >= 0, "↑ increases churn", "↓ decreases churn")
                st.dataframe(top[["feature", "importance", "direction"]], use_container_width=True, hide_index=True)

        with c2:
            st.markdown("##### Top churn drivers (human-readable)")
            if drivers is None:
                st.info("Add `top_churn_drivers.json` to show your precomputed drivers.")
            else:
                inc = drivers.get("top_increase_churn_likelihood", [])
                dec = drivers.get("top_decrease_churn_likelihood", [])

                st.markdown("**Factors that increase churn risk**")
                for item in inc[:10]:
                    st.markdown(f"- `{item.get('feature')}`  •  {float(item.get('importance', 0)):+.4f}")

                st.markdown("**Factors that decrease churn risk**")
                for item in dec[:10]:
                    st.markdown(f"- `{item.get('feature')}`  •  {float(item.get('importance', 0)):+.4f}")

        st.markdown("---")
        st.markdown("##### Notes")
        st.caption(
            "Importance values depend on your model type (coefficients for linear models, permutation importance for others). "
            "Use them as directional signals, not absolute truth."
        )

render_footer()
