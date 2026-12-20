"""Member 1 (Data Engineer): Data Audit, Cleaning, Feature Engineering, E01-E05 Experiments, and Pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from src.config import (
    ALL_INPUT_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_DIR,
    EDA_DATA_PATH,
    HIT_THRESHOLD,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_NUMERIC_FEATURES,
    REFERENCE_YEAR,
    RESULTS_DIR,
    TARGET_CLF,
    TARGET_REG,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)
from src.feature_engineering import (
    EngineeredNumericAdder,
    GameSchemaSanitizer,
    OutlierClipper,
    compute_engineered_columns,
)


def _missing_reason(col: str) -> str:
    """Return domain explanation for missing values in a column."""
    reasons = {
        "Name": "Unlisted title entry in VGChartz scrape (2 malformed rows)",
        "Platform": "No missing values",
        "Year_of_Release": "Unreleased/TBA or unindexed release year in source scrape",
        "Genre": "Malformed row missing both title and genre",
        "Publisher": "Unknown or self-published indie/regional publisher",
        "NA_Sales": "No missing values",
        "EU_Sales": "No missing values",
        "JP_Sales": "No missing values",
        "Other_Sales": "No missing values",
        "Global_Sales": "No missing values",
        "Critic_Score": "Pre-Metacritic retro games (<2000) or niche titles without sufficient critic reviews",
        "Critic_Count": "Matches missing Critic_Score (no Metacritic critic aggregation)",
        "User_Score": "Includes missing entries plus 'tbd' (insufficient user reviews on Metacritic)",
        "User_Count": "Matches missing/'tbd' User_Score (insufficient user ratings)",
        "Developer": "Studio metadata missing for older or smaller releases",
        "Rating": "ESRB rating unavailable for non-North-American or pre-ESRB (pre-1994) games",
    }
    return reasons.get(col, "Missing in original VGChartz/Metacritic source")


def perform_data_audit(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Perform a comprehensive pre-cleaning audit of the raw dataset."""
    rows, cols = raw_df.shape
    exact_dups = int(raw_df.duplicated().sum())
    key_dups = int(raw_df.duplicated(subset=["Name", "Platform", "Year_of_Release"]).sum())
    tbd_count = int((raw_df["User_Score"].astype(str).str.lower() == "tbd").sum())
    future_years = raw_df[pd.to_numeric(raw_df["Year_of_Release"], errors="coerce") > 2016]
    missing_name_genre = int(raw_df["Name"].isna().sum())

    # Calculate post-'tbd' conversion missingness for User_Score
    user_score_numeric = pd.to_numeric(raw_df["User_Score"], errors="coerce")

    missing_table = []
    for col in raw_df.columns:
        miss_cnt = int(raw_df[col].isna().sum())
        miss_pct = round(100.0 * miss_cnt / rows, 2)
        extra_note = ""
        if col == "User_Score":
            eff_miss = int(user_score_numeric.isna().sum())
            extra_note = f"Effective missing after 'tbd'->NaN: {eff_miss} ({round(100.0 * eff_miss / rows, 2)}%)"
        missing_table.append(
            {
                "Column": col,
                "Dtype_Raw": str(raw_df[col].dtype),
                "Missing_Count": miss_cnt,
                "Missing_Pct": miss_pct,
                "Effective_Note": extra_note,
                "Reason": _missing_reason(col),
            }
        )

    audit = {
        "raw_rows": int(rows),
        "raw_columns": int(cols),
        "exact_duplicates": exact_dups,
        "key_duplicates_name_platform_year": key_dups,
        "user_score_tbd_count": tbd_count,
        "user_score_effective_missing_after_tbd": int(user_score_numeric.isna().sum()),
        "user_score_effective_missing_pct": round(100.0 * float(user_score_numeric.isna().sum()) / rows, 2),
        "anomalous_years_gt_2016_count": int(len(future_years)),
        "anomalous_years_values": future_years[["Name", "Platform", "Year_of_Release"]].fillna("NaN").to_dict("records"),
        "missing_name_or_genre_rows": missing_name_genre,
        "global_sales_min": float(raw_df["Global_Sales"].min()),
        "global_sales_max": float(raw_df["Global_Sales"].max()),
        "global_sales_mean": round(float(raw_df["Global_Sales"].mean()), 4),
        "global_sales_median": float(raw_df["Global_Sales"].median()),
        "hit_rate_ge_0_5m_pct": round(100.0 * float((raw_df["Global_Sales"] >= HIT_THRESHOLD).mean()), 2),
        "missing_summary": missing_table,
    }
    return audit


def build_preprocessor(
    imputer_strategy: str = "median",
    use_outlier_clipping: bool = False,
    scaler_type: str = "standard",
    use_feature_engineering: bool = True,
    use_pca: bool = False,
    pca_variance: float = 0.95,
    clip_future_years: bool = True,
) -> Pipeline:
    """Build a scikit-learn preprocessing Pipeline with configurable options for E01-E05."""
    # Select numeric imputer
    if imputer_strategy == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    else:
        num_imputer = SimpleImputer(strategy="median")

    numeric_steps: list[tuple[str, Any]] = [("imputer", num_imputer)]

    if use_feature_engineering:
        numeric_steps.append(("feature_adder", EngineeredNumericAdder(reference_year=REFERENCE_YEAR)))

    if use_outlier_clipping:
        numeric_steps.append(("outlier_clipper", OutlierClipper(factor=1.5)))

    if scaler_type == "standard":
        numeric_steps.append(("scaler", StandardScaler()))
    elif scaler_type == "minmax":
        numeric_steps.append(("scaler", MinMaxScaler()))
    # "none" leaves numeric features unscaled

    numeric_pipeline = Pipeline(steps=numeric_steps)

    # Low-cardinality categoricals vs high-cardinality categoricals
    low_card_cats = ["Platform", "Genre", "Rating"]
    high_card_cats = ["Publisher", "Developer"]

    low_cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    high_cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, RAW_NUMERIC_FEATURES),
            ("cat_low", low_cat_pipeline, low_card_cats),
            ("cat_high", high_cat_pipeline, high_card_cats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline_steps: list[tuple[str, Any]] = [
        ("sanitizer", GameSchemaSanitizer(clip_future_years=clip_future_years)),
        ("column_transformer", column_transformer),
    ]

    if use_pca:
        pipeline_steps.append(("pca", PCA(n_components=pca_variance, random_state=RANDOM_STATE)))

    return Pipeline(steps=pipeline_steps)


def _evaluate_pipeline_variant(
    exp_id: str,
    group: str,
    variant_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_reg_train: pd.Series,
    y_reg_test: pd.Series,
    y_clf_train: pd.Series,
    y_clf_test: pd.Series,
) -> dict[str, Any]:
    """Fit a preprocessing pipeline on train, transform train/test, and benchmark Reg & Clf."""
    t0 = time.perf_counter()
    X_train_t = pipeline.fit_transform(X_train)
    X_test_t = pipeline.transform(X_test)
    prep_time = time.perf_counter() - t0

    # Linear/regularized regression benchmark (sensitive to scaling, outliers, PCA)
    reg_model = Ridge(alpha=10.0, random_state=RANDOM_STATE)
    reg_model.fit(X_train_t, y_reg_train)
    reg_pred = reg_model.predict(X_test_t)

    # Tree-based regression benchmark
    rf_reg = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    rf_reg.fit(X_train_t, y_reg_train)
    rf_pred = rf_reg.predict(X_test_t)

    # Classification benchmark (LogisticRegression)
    clf_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf_model.fit(X_train_t, y_clf_train)
    clf_pred = clf_model.predict(X_test_t)
    clf_prob = clf_model.predict_proba(X_test_t)[:, 1]

    return {
        "Experiment": exp_id,
        "Topic": group,
        "Variant": variant_name,
        "Output_Features": int(X_train_t.shape[1]),
        "Prep_Time_Sec": round(prep_time, 3),
        "Ridge_RMSE": round(float(np.sqrt(mean_squared_error(y_reg_test, reg_pred))), 4),
        "Ridge_MAE": round(float(mean_absolute_error(y_reg_test, reg_pred)), 4),
        "Ridge_R2": round(float(r2_score(y_reg_test, reg_pred)), 4),
        "RF_RMSE": round(float(np.sqrt(mean_squared_error(y_reg_test, rf_pred))), 4),
        "RF_R2": round(float(r2_score(y_reg_test, rf_pred)), 4),
        "LogReg_Accuracy": round(float(accuracy_score(y_clf_test, clf_pred)), 4),
        "LogReg_F1": round(float(f1_score(y_clf_test, clf_pred)), 4),
        "LogReg_ROC_AUC": round(float(roc_auc_score(y_clf_test, clf_prob)), 4),
    }


def run_preprocessing_experiments(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_reg_train: pd.Series,
    y_reg_test: pd.Series,
    y_clf_train: pd.Series,
    y_clf_test: pd.Series,
) -> pd.DataFrame:
    """Execute experiments E01 through E05 on the exact same Train/Test split."""
    experiments = [
        # E01: Imputation Strategy
        ("E01", "Imputation", "Median Imputer", dict(imputer_strategy="median")),
        ("E01", "Imputation", "KNN Imputer (k=5)", dict(imputer_strategy="knn")),
        # E02: Outlier Handling
        ("E02", "Outlier Handling", "Keep Outliers", dict(use_outlier_clipping=False)),
        ("E02", "Outlier Handling", "IQR Clipping (1.5x)", dict(use_outlier_clipping=True)),
        # E03: Feature Scaling
        ("E03", "Scaling", "No Scaling", dict(scaler_type="none")),
        ("E03", "Scaling", "StandardScaler", dict(scaler_type="standard")),
        ("E03", "Scaling", "MinMaxScaler", dict(scaler_type="minmax")),
        # E04: Feature Engineering
        ("E04", "Feature Engineering", "Original Features Only", dict(use_feature_engineering=False)),
        ("E04", "Feature Engineering", "With Game_Age & Score_Diff", dict(use_feature_engineering=True)),
        # E05: Dimensionality Reduction (PCA)
        ("E05", "PCA", "Without PCA (Full Features)", dict(use_pca=False)),
        ("E05", "PCA", "With PCA (95% Variance)", dict(use_pca=True, pca_variance=0.95)),
    ]

    results = []
    for exp_id, topic, variant_name, kwargs in experiments:
        print(f"Running {exp_id} [{topic}] -> {variant_name}...")
        pipe = build_preprocessor(**kwargs)
        row = _evaluate_pipeline_variant(
            exp_id,
            topic,
            variant_name,
            pipe,
            X_train,
            X_test,
            y_reg_train,
            y_reg_test,
            y_clf_train,
            y_clf_test,
        )
        results.append(row)

    return pd.DataFrame(results)


def run_member1_pipeline() -> None:
    """Execute Member 1 end-to-end: Audit, Clean, Split, E01-E05, Fit & Save Pipeline."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw dataset and performing Data Audit...")
    raw_df = pd.read_csv(RAW_DATA_PATH)
    audit = perform_data_audit(raw_df)

    # Drop the 2 malformed rows where Name/Genre are missing and remove duplicate key entries
    df_clean = raw_df.dropna(subset=["Name", "Genre"]).copy()
    df_clean = df_clean.drop_duplicates(subset=["Name", "Platform", "Year_of_Release"], keep="first").reset_index(drop=True)

    # Step 2: Prevent Data Leakage by dropping regional sales and Name
    df_no_leak = df_clean.drop(columns=LEAKAGE_COLUMNS, errors="ignore").copy()

    # Step 3: Define Regression and Classification targets
    df_no_leak[TARGET_REG] = pd.to_numeric(df_no_leak[TARGET_REG], errors="coerce")
    df_no_leak[TARGET_CLF] = (df_no_leak[TARGET_REG] >= HIT_THRESHOLD).astype(int)

    # Sanitize raw feature types ('tbd' -> NaN, anomalous years > 2016 -> NaN) WITHOUT fitting/imputing yet
    sanitizer = GameSchemaSanitizer(clip_future_years=True)
    X_sanitized = sanitizer.fit_transform(df_no_leak[ALL_INPUT_FEATURES])

    # Assemble clean un-imputed modeling DataFrame for Train/Test split
    modeling_df = pd.concat([X_sanitized, df_no_leak[[TARGET_REG, TARGET_CLF]]], axis=1)

    # Step 5: Deterministic Train/Test Split (random_state=42, stratified on Is_Hit)
    train_df, test_df = train_test_split(
        modeling_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=modeling_df[TARGET_CLF],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)
    print(f"Saved Train ({train_df.shape}) and Test ({test_df.shape}) splits.")

    # Step 5b: Run E01-E05 Comparison Experiments on the exact same Train/Test split
    X_train = train_df[ALL_INPUT_FEATURES]
    X_test = test_df[ALL_INPUT_FEATURES]
    y_reg_train = train_df[TARGET_REG]
    y_reg_test = test_df[TARGET_REG]
    y_clf_train = train_df[TARGET_CLF]
    y_clf_test = test_df[TARGET_CLF]

    exp_df = run_preprocessing_experiments(
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
    )
    exp_path = RESULTS_DIR / "preprocessing_experiments.csv"
    exp_df.to_csv(exp_path, index=False)
    print(f"Saved E01-E05 experiments to {exp_path}")

    # Step 6: Build and fit final production Pipeline ONLY on Train data
    # Median imputation + Feature Engineering (Game_Age, Score_Diff) + StandardScaler + OneHotEncoder
    # (Keeping raw outliers intact or minimal distortion preserves true blockbuster signal in Global_Sales)
    final_preprocessor = build_preprocessor(
        imputer_strategy="median",
        use_outlier_clipping=False,
        scaler_type="standard",
        use_feature_engineering=True,
        use_pca=False,
        clip_future_years=True,
    )
    final_preprocessor.fit(X_train)
    joblib.dump(final_preprocessor, PREPROCESSOR_PATH)
    print(f"Saved fitted preprocessor pipeline to {PREPROCESSOR_PATH}")

    # Create cleaned_games_for_eda.csv for Member 2 (imputing using Train medians/modes to avoid leakage)
    eda_df = modeling_df.copy()
    for col in RAW_NUMERIC_FEATURES:
        train_median = float(train_df[col].median())
        eda_df[col] = eda_df[col].fillna(train_median)
    for col in CATEGORICAL_FEATURES:
        eda_df[col] = eda_df[col].fillna("Unknown")

    eda_df = compute_engineered_columns(eda_df)
    eda_df.to_csv(EDA_DATA_PATH, index=False)
    print(f"Saved cleaned EDA dataset ({eda_df.shape}) to {EDA_DATA_PATH}")

    # Update audit with post-cleaning stats
    audit["cleaned_rows"] = int(eda_df.shape[0])
    audit["cleaned_columns"] = int(eda_df.shape[1])
    audit["cleaned_missing_total"] = int(eda_df.isna().sum().sum())
    audit["train_rows"] = int(train_df.shape[0])
    audit["test_rows"] = int(test_df.shape[0])
    audit["transformed_feature_count"] = int(final_preprocessor.transform(X_train.iloc[:5]).shape[1])

    with open(RESULTS_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    pd.DataFrame(audit["missing_summary"]).to_csv(RESULTS_DIR / "data_audit_summary.csv", index=False)
    print("Member 1 preprocessing pipeline completed successfully!")


if __name__ == "__main__":
    run_member1_pipeline()
