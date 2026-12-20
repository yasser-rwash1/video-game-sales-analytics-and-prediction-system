"""Automated unit & integration tests for the Video Game Sales Analytics & Prediction System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import eda_plots
from src.config import (
    ALL_INPUT_FEATURES,
    CLUSTERING_METADATA_PATH,
    CLUSTERING_PCA_PATH,
    CLUSTERING_SCALER_PATH,
    DEMO_DATA_PATH,
    EDA_DATA_PATH,
    KMEANS_MODEL_PATH,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    RESULTS_DIR,
    TARGET_CLF,
    TARGET_REG,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.feature_engineering import GameSchemaSanitizer


def test_leakage_columns_excluded_from_splits():
    """Verify Train, Test, and EDA datasets strictly exclude regional sales & Name."""
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    eda_df = pd.read_csv(EDA_DATA_PATH)

    for df in (train_df, test_df, eda_df):
        for col in LEAKAGE_COLUMNS:
            assert col not in df.columns, f"Leakage column {col} found!"
    assert len(train_df) + len(test_df) == len(eda_df)


def test_schema_sanitizer_handles_corrupted_and_shuffled_inputs():
    """Ensure GameSchemaSanitizer handles 'tbd', missing columns, extra columns, and bad years."""
    sanitizer = GameSchemaSanitizer(clip_future_years=True).fit(pd.DataFrame(columns=ALL_INPUT_FEATURES))
    messy_df = pd.DataFrame(
        [
            {
                "Name": "SecretLeakGame",
                "NA_Sales": 50.0,
                "User_Score": "tbd",
                "Year_of_Release": 2020,
                "Platform": "PS5",
                "Genre": "Action",
            },
            {
                "Platform": "NES",
                "Critic_Score": 150,  # out of bounds -> NaN
                "User_Score": -2,     # out of bounds -> NaN
            },
        ]
    )
    cleaned = sanitizer.transform(messy_df)
    assert list(cleaned.columns) == ALL_INPUT_FEATURES
    assert pd.isna(cleaned.loc[0, "User_Score"])
    assert pd.isna(cleaned.loc[0, "Year_of_Release"])
    assert pd.isna(cleaned.loc[1, "Critic_Score"])
    assert pd.isna(cleaned.loc[1, "User_Score"])


def test_saved_pipeline_and_models_inference_on_demo_csv():
    """Verify end-to-end prediction on committee demo_test_games.csv with zero crashes."""
    prep = joblib.load(PREPROCESSOR_PATH)
    reg = joblib.load(MODELS_DIR / "best_regressor.pkl")
    clf = joblib.load(MODELS_DIR / "best_classifier.pkl")
    c_scaler = joblib.load(CLUSTERING_SCALER_PATH)
    kmeans = joblib.load(KMEANS_MODEL_PATH)
    c_pca = joblib.load(CLUSTERING_PCA_PATH)

    demo_df = pd.read_csv(DEMO_DATA_PATH)
    Xt = prep.transform(demo_df)
    sales = reg.predict(Xt)
    probs = clf.predict_proba(Xt)[:, 1]
    Xc = c_scaler.transform(demo_df)
    clusters = kmeans.predict(Xc)
    pca_coords = c_pca.transform(Xc)

    assert Xt.shape[0] == len(demo_df)
    assert np.all(np.isfinite(sales))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert len(clusters) == len(demo_df)
    assert pca_coords.shape == (len(demo_df), 2)


def test_all_required_experiment_and_report_artifacts_exist():
    """Ensure E01-E09 CSVs, audit JSON, Q&A JSON, and PDF report exist and are non-empty."""
    required_files = [
        RESULTS_DIR / "data_audit.json",
        RESULTS_DIR / "preprocessing_experiments.csv",
        RESULTS_DIR / "eda_qa_and_insights.json",
        RESULTS_DIR / "supervised_comparison.csv",
        RESULTS_DIR / "supervised_experiments.csv",
        RESULTS_DIR / "clustering_comparison.csv",
        RESULTS_DIR / "cluster_profiles.csv",
        RESULTS_DIR / "Video_Game_Sales_Technical_Report.pdf",
    ]
    for path in required_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"

    prep_exp = pd.read_csv(RESULTS_DIR / "preprocessing_experiments.csv")
    assert set(["E01", "E02", "E03", "E04", "E05"]).issubset(set(prep_exp["Experiment"]))

    with open(RESULTS_DIR / "eda_qa_and_insights.json", "r", encoding="utf-8") as f:
        eda_json = json.load(f)
    assert len(eda_json["qa"]) >= 10
    assert len(eda_json["insights"]) >= 5


def test_eda_plotly_functions_return_valid_figures():
    """Verify all 8 mandatory Plotly charts + before/after cleaning figure generate traces."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    eda_df = pd.read_csv(EDA_DATA_PATH)
    figs = [
        eda_plots.plot_sales_over_years(eda_df),
        eda_plots.plot_top_genres_area(eda_df),
        eda_plots.plot_distributions_histogram(eda_df),
        eda_plots.plot_top_platforms_or_publishers_bar(eda_df, by="Platform"),
        eda_plots.plot_market_share_pie(eda_df, by="Genre"),
        eda_plots.plot_genre_boxplot(eda_df, metric="Critic_Score"),
        eda_plots.plot_critic_vs_sales_scatter(eda_df),
        eda_plots.plot_critic_vs_user_bubble(eda_df),
        eda_plots.plot_before_after_cleaning(raw_df, eda_df),
    ]
    assert all(len(fig.data) > 0 for fig in figs)


def test_streamlit_app_all_pages():
    """Headless AppTest verifying all 4 Streamlit pages render and interact without exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    at.radio[0].set_value("2. Single Prediction").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    at.radio[0].set_value("3. Batch Prediction (CSV Upload)").run()
    assert not at.exception
    for btn in at.button:
        if "Demo" in btn.label:
            btn.click().run()
            break
    assert not at.exception

    at.radio[0].set_value("4. Model Comparison").run()
    assert not at.exception
