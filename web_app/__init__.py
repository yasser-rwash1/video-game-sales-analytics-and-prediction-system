"""Flask application factory for the Video Game Sales Analytics & Prediction System."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
from flask import Flask

from src.config import (
    CLUSTERING_METADATA_PATH,
    CLUSTERING_PCA_PATH,
    CLUSTERING_SCALER_PATH,
    EDA_DATA_PATH,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RESULTS_DIR,
    TEST_DATA_PATH,
)

REG_MODEL_FILES = {
    "Best (5-Fold CV Selected)": "best_regressor.pkl",
    "Linear Regression (Tuned)": "linear_regression.pkl",
    "Decision Tree Regressor (Tuned)": "decision_tree_regressor.pkl",
    "AdaBoost Regressor (Tuned)": "adaboost_regressor.pkl",
}

CLF_MODEL_FILES = {
    "Best (5-Fold CV Selected)": "best_classifier.pkl",
    "Logistic Regression (Tuned)": "logistic_regression.pkl",
    "Decision Tree Classifier (Tuned)": "decision_tree_classifier.pkl",
    "AdaBoost Classifier (Tuned)": "adaboost_classifier.pkl",
}


def load_store() -> dict[str, Any]:
    """Load saved models, preprocessors, datasets, and experiment results once at startup."""
    with open(RESULTS_DIR / "data_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "eda_qa_and_insights.json", "r", encoding="utf-8") as f:
        eda_text = json.load(f)
    with open(RESULTS_DIR / "supervised_notes.json", "r", encoding="utf-8") as f:
        sup_notes = json.load(f)

    eda_df = pd.read_csv(EDA_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    return {
        "preprocessor": joblib.load(PREPROCESSOR_PATH),
        "reg_models": {k: joblib.load(MODELS_DIR / v) for k, v in REG_MODEL_FILES.items()},
        "clf_models": {k: joblib.load(MODELS_DIR / v) for k, v in CLF_MODEL_FILES.items()},
        "kmeans": joblib.load(KMEANS_MODEL_PATH),
        "clustering_scaler": joblib.load(CLUSTERING_SCALER_PATH),
        "clustering_pca": joblib.load(CLUSTERING_PCA_PATH),
        "clustering_meta": joblib.load(CLUSTERING_METADATA_PATH),
        "eda_df": eda_df,
        "test_df": test_df,
        "audit": audit,
        "eda_text": eda_text,
        "sup_notes": sup_notes,
        "prep_exp": pd.read_csv(RESULTS_DIR / "preprocessing_experiments.csv"),
        "sup_comp": pd.read_csv(RESULTS_DIR / "supervised_comparison.csv"),
        "sup_exp": pd.read_csv(RESULTS_DIR / "supervised_experiments.csv"),
        "clust_comp": pd.read_csv(RESULTS_DIR / "clustering_comparison.csv"),
        "clust_prof": pd.read_csv(RESULTS_DIR / "cluster_profiles.csv"),
    }


def create_app() -> Flask:
    """Create and configure the Flask web application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    app.config["STORE"] = load_store()

    from web_app.routes import bp

    app.register_blueprint(bp)
    return app
