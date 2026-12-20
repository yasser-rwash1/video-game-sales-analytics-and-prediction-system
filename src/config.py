"""Shared configuration, paths, and feature definitions for the project."""

from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "Video_Games_Sales_as_at_22_Dec_2016.csv"
EDA_DATA_PATH = DATA_DIR / "cleaned_games_for_eda.csv"
TRAIN_DATA_PATH = DATA_DIR / "train.csv"
TEST_DATA_PATH = DATA_DIR / "test.csv"
DEMO_DATA_PATH = DATA_DIR / "demo_test_games.csv"

# Model paths
MODELS_DIR = ROOT_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
CLUSTERING_SCALER_PATH = MODELS_DIR / "clustering_scaler.pkl"
CLUSTERING_PCA_PATH = MODELS_DIR / "clustering_pca.pkl"
CLUSTERING_METADATA_PATH = MODELS_DIR / "clustering_metadata.pkl"

# Results & figures paths
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# Reproducibility & business constants
RANDOM_STATE = 42
TEST_SIZE = 0.20
REFERENCE_YEAR = 2026
HIT_THRESHOLD = 0.50  # Global_Sales >= 0.5M USD units defines a Hit game

# Column schema definitions
LEAKAGE_COLUMNS = ["Name", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
TARGET_REG = "Global_Sales"
TARGET_CLF = "Is_Hit"

RAW_NUMERIC_FEATURES = [
    "Year_of_Release",
    "Critic_Score",
    "Critic_Count",
    "User_Score",
    "User_Count",
]

ENGINEERED_FEATURES = [
    "Game_Age",
    "Score_Diff",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES

CATEGORICAL_FEATURES = [
    "Platform",
    "Genre",
    "Publisher",
    "Developer",
    "Rating",
]

ALL_INPUT_FEATURES = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES
