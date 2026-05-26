\
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------
# Cleaning (train + inference)
# -----------------------------
def clean_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal, safe cleaning for inference/batch scoring.

    - coerces TotalCharges to numeric if present (common in Telco churn datasets)
    - strips whitespace from string columns
    """
    out = df.copy()
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    # Normalize strings a bit (helps with annoying whitespace issues)
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()

    return out


def clean_training_frame(df: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    out = clean_inference_frame(df)

    # Drop customerID if present (typical dataset column)
    if "customerID" in out.columns:
        out = out.drop(columns=["customerID"])

    # Normalize the target to 0/1
    if target_col in out.columns:
        if out[target_col].dtype.name in {"object", "string"}:
            out[target_col] = out[target_col].map({"Yes": 1, "No": 0}).astype("Int64")
        # Some datasets already have 0/1; leave as is
    return out


# -----------------------------
# Preprocessing + model build
# -----------------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numerical_features = X.select_dtypes(include=[np.number, "bool", "Int64"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
        "threshold": float(threshold),
    }


def tune_models(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int,
    tuning_iter: int,
    n_jobs: int,
    random_state: int,
) -> Tuple[str, Pipeline, Dict[str, Any]]:
    """
    RandomizedSearch for LR + RF, returns the best by ROC-AUC.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    base_lr = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state)),
        ]
    )
    base_rf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=-1)),
        ]
    )

    lr_params = {
        "model__C": np.logspace(-3, 2, 20),
        "model__solver": ["liblinear", "lbfgs"],
    }
    rf_params = {
        "model__n_estimators": [200, 400, 600, 800],
        "model__max_depth": [None, 4, 6, 8, 12],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", None],
    }

    lr_search = RandomizedSearchCV(
        base_lr,
        lr_params,
        n_iter=tuning_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    rf_search = RandomizedSearchCV(
        base_rf,
        rf_params,
        n_iter=tuning_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    lr_search.fit(X_train, y_train)
    rf_search.fit(X_train, y_train)

    model_results: Dict[str, Any] = {
        "logistic_regression_tuned": {
            "best_score_roc_auc": float(lr_search.best_score_),
            "best_params": lr_search.best_params_,
            "estimator": lr_search.best_estimator_,
        },
        "random_forest_tuned": {
            "best_score_roc_auc": float(rf_search.best_score_),
            "best_params": rf_search.best_params_,
            "estimator": rf_search.best_estimator_,
        },
    }

    best_model_name = max(model_results, key=lambda k: model_results[k]["best_score_roc_auc"])
    best_pipeline: Pipeline = model_results[best_model_name]["estimator"]
    return best_model_name, best_pipeline, model_results


def extract_feature_importance(best_pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, random_state: int) -> pd.DataFrame:
    """
    - Linear model: coefficients (signed)
    - Other: permutation importance on ROC-AUC (signed mean)
    """
    preprocessor = best_pipeline.named_steps["preprocessor"]
    model = best_pipeline.named_steps["model"]

    if hasattr(model, "coef_"):
        feature_names = preprocessor.get_feature_names_out()
        values = model.coef_[0]
        return (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": values,
                    "abs_importance": np.abs(values),
                }
            )
            .sort_values("abs_importance", ascending=False)
            .reset_index(drop=True)
        )

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=12,
        random_state=random_state,
        n_jobs=-1,
    )
    # Permutation importance mean is typically >= 0 (drop in score). Keep signless but still store in "importance"
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance": perm.importances_mean,
                "abs_importance": np.abs(perm.importances_mean),
            }
        )
        .sort_values("abs_importance", ascending=False)
        .reset_index(drop=True)
    )


# -----------------------------
# Training orchestration
# -----------------------------
def train_best_model_from_frame(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.13,
    random_state: int = 42,
    quick_mode: bool = True,
) -> Tuple[Pipeline, Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    """
    Train a churn model from a labeled dataframe.

    quick_mode=True:
      - skips RandomizedSearchCV tuning for speed
      - uses baseline LR + RF; picks best by ROC-AUC via CV folds

    quick_mode=False:
      - does lightweight tuning similar to your notebook
    """
    dfc = clean_training_frame(df, target_col=target_col)

    if target_col not in dfc.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    X = dfc.drop(columns=[target_col])
    y = dfc[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    tuning_status = "skipped_used_best_baseline"
    tuned_results: Dict[str, Any] = {}

    if quick_mode:
        # Baseline models (fast + solid)
        cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=random_state)

        baseline_models = {
            "logistic_regression_baseline": LogisticRegression(
                max_iter=1200, class_weight="balanced", random_state=random_state
            ),
            "random_forest_baseline": RandomForestClassifier(
                n_estimators=500, random_state=random_state, class_weight="balanced", n_jobs=-1
            ),
        }

        # Cross-validated ROC-AUC for selection
        baseline_scores: Dict[str, Any] = {}
        best_name = None
        best_score = -1.0
        best_pipeline = None

        from sklearn.model_selection import cross_val_score

        for name, model in baseline_models.items():
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
            baseline_scores[name] = {"roc_auc_mean": float(scores.mean()), "roc_auc_std": float(scores.std())}
            if baseline_scores[name]["roc_auc_mean"] > best_score:
                best_score = baseline_scores[name]["roc_auc_mean"]
                best_name = name
                best_pipeline = pipe

        assert best_pipeline is not None and best_name is not None
        best_model_name = f"{best_name}_selected"
        best_pipeline.fit(X_train, y_train)

        baseline_cv_scores = baseline_scores

    else:
        baseline_cv_scores = {}
        best_model_name, best_pipeline, tuned_results = tune_models(
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            cv_splits=10,
            tuning_iter=12,
            n_jobs=-1,
            random_state=random_state,
        )
        tuning_status = "completed"

    # Evaluate with a couple of thresholds
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    metrics_default = evaluate_predictions(y_test, y_prob, threshold=0.5)
    metrics_recall_focus = evaluate_predictions(y_test, y_prob, threshold=0.4)

    importance_df = extract_feature_importance(best_pipeline, X_test, y_test, random_state=random_state)

    top_positive = importance_df.sort_values("importance", ascending=False).head(15)
    top_negative = importance_df.sort_values("importance", ascending=True).head(15)

    artifacts = {
        "best_model": best_model_name,
        "tuning_status": tuning_status,
        "tuning_config": {
            "quick_mode": bool(quick_mode),
            "test_size": float(test_size),
            "random_state": int(random_state),
        },
        "baseline_cv_scores": baseline_cv_scores,
        "tuned_cv_scores": {
            k: {
                "best_score_roc_auc": v["best_score_roc_auc"],
                "best_params": v["best_params"],
            }
            for k, v in tuned_results.items()
        },
        "test_metrics_threshold_0_5": metrics_default,
        "test_metrics_threshold_0_4": metrics_recall_focus,
        "dataset_shape": {"rows": int(dfc.shape[0]), "cols": int(dfc.shape[1])},
        "class_distribution": {
            "churn_0_no": int((y == 0).sum()),
            "churn_1_yes": int((y == 1).sum()),
        },
    }

    top_drivers = {
        "top_increase_churn_likelihood": top_positive[["feature", "importance"]].to_dict("records"),
        "top_decrease_churn_likelihood": top_negative[["feature", "importance"]].to_dict("records"),
    }

    return best_pipeline, artifacts, importance_df, top_drivers


# -----------------------------
# Inference utilities
# -----------------------------
def predict_churn_proba(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    proba = pipeline.predict_proba(df)[:, 1]
    return np.asarray(proba, dtype=float)


def get_expected_columns_from_pipeline(pipeline: Pipeline) -> list[str]:
    pre = pipeline.named_steps.get("preprocessor")
    if pre is None:
        # Some pipelines may not have a preprocessor step
        return []
    cols: list[str] = []
    for _, _, col in pre.transformers_:
        if isinstance(col, (list, tuple, np.ndarray, pd.Index)):
            cols.extend([str(c) for c in col])
        elif isinstance(col, str):
            cols.append(col)
    # Unique while preserving order
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def get_cat_options_from_pipeline(pipeline: Pipeline) -> Dict[str, list[str]]:
    """
    Best-effort extraction of categorical options from the fitted OneHotEncoder.
    If unavailable, returns an empty dict.
    """
    pre = pipeline.named_steps.get("preprocessor")
    if pre is None or not hasattr(pre, "named_transformers_"):
        return {}
    if "cat" not in pre.named_transformers_:
        return {}

    cat_pipe = pre.named_transformers_["cat"]
    if not hasattr(cat_pipe, "named_steps") or "onehot" not in cat_pipe.named_steps:
        return {}

    ohe = cat_pipe.named_steps["onehot"]
    if not hasattr(ohe, "categories_"):
        return {}

    # Find categorical columns
    cat_cols = []
    for name, _, col in pre.transformers_:
        if name == "cat":
            if isinstance(col, (list, tuple, np.ndarray, pd.Index)):
                cat_cols = [str(c) for c in col]
            elif isinstance(col, str):
                cat_cols = [col]

    out: Dict[str, list[str]] = {}
    for col, cats in zip(cat_cols, ohe.categories_):
        out[col] = [str(x) for x in cats.tolist()]
    return out


def align_to_expected_columns(df: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """
    Ensures the inference dataframe has exactly the columns the model expects:
    - add missing columns as NA
    - keep extra columns (they'll be ignored by ColumnTransformer)
    - reorder to match training order (helps with some edge cases)
    """
    out = df.copy()
    for c in expected_cols:
        if c not in out.columns:
            out[c] = np.nan
    # Reorder with expected first, then extras
    extras = [c for c in out.columns if c not in expected_cols]
    out = out[expected_cols + extras]
    return out


# -----------------------------
# Artifacts loader
# -----------------------------
def load_artifacts_from_dir(artifact_dir: Path) -> Tuple[Optional[Pipeline], Optional[Dict[str, Any]], Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """
    Loads model + metadata artifacts from a directory.
    Returns (model, metrics_dict, importance_df, drivers_dict).
    """
    model_path = artifact_dir / "best_churn_model.joblib"
    metrics_path = artifact_dir / "metrics.json"
    importance_path = artifact_dir / "feature_importance.csv"
    drivers_path = artifact_dir / "top_churn_drivers.json"

    model: Optional[Pipeline] = None
    metrics: Optional[Dict[str, Any]] = None
    importance_df: Optional[pd.DataFrame] = None
    drivers: Optional[Dict[str, Any]] = None

    try:
        if model_path.exists():
            model = joblib.load(model_path)
    except Exception:
        model = None

    try:
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        metrics = None

    try:
        if importance_path.exists():
            importance_df = pd.read_csv(importance_path)
            if "abs_importance" not in importance_df.columns and "importance" in importance_df.columns:
                importance_df["abs_importance"] = importance_df["importance"].abs()
    except Exception:
        importance_df = None

    try:
        if drivers_path.exists():
            drivers = json.loads(drivers_path.read_text(encoding="utf-8"))
    except Exception:
        drivers = None

    return model, metrics, importance_df, drivers


# -----------------------------
# Feature grouping helpers
# -----------------------------
def get_feature_groups(expected_cols: list[str]) -> Dict[str, list[str]]:
    """
    UX helper: groups common Telco churn features into friendly sections.
    Falls back gracefully for unknown schemas.
    """
    # Common IBM Telco churn columns (optional)
    groups = {
        "Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"],
        "Account": ["tenure", "Contract", "PaperlessBilling", "PaymentMethod"],
        "Services": [
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ],
        "Charges": ["MonthlyCharges", "TotalCharges"],
    }

    # Build group lists using intersection with expected_cols
    expected_set = set(expected_cols)
    out: Dict[str, list[str]] = {}
    used = set()

    for gname, feats in groups.items():
        present = [f for f in feats if f in expected_set]
        if present:
            out[gname] = present
            used.update(present)

    # Put everything else into “Other”
    other = [c for c in expected_cols if c not in used]
    if other:
        out["Other"] = other

    return out
