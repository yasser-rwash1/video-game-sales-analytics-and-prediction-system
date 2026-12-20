"""Custom scikit-learn transformers for schema sanitization and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    ALL_INPUT_FEATURES,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    RAW_NUMERIC_FEATURES,
    REFERENCE_YEAR,
)


def compute_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Game_Age and Score_Diff on a DataFrame with numeric Year/Scores.

    Args:
        df: Input DataFrame containing Year_of_Release, Critic_Score, User_Score.

    Returns:
        Copy of DataFrame with Game_Age and Score_Diff columns added.
    """
    out = df.copy()
    year = pd.to_numeric(out["Year_of_Release"], errors="coerce")
    critic = pd.to_numeric(out["Critic_Score"], errors="coerce")
    user = pd.to_numeric(out["User_Score"], errors="coerce")

    out["Game_Age"] = REFERENCE_YEAR - year
    # Unify scales: Critic_Score is [0, 100], User_Score is [0, 10] -> multiply User_Score by 10
    out["Score_Diff"] = critic - (user * 10.0)
    return out


class GameSchemaSanitizer(BaseEstimator, TransformerMixin):
    """Sanitize raw or uploaded DataFrames into a strict, leakage-free schema.

    Handles:
      - Missing expected columns (filled with NaN)
      - Extra or leakage columns (dropped safely)
      - Shuffled column order (reordered deterministically)
      - 'tbd' or malformed strings in numeric columns (coerced to NaN)
      - Out-of-range anomalies (e.g., Year_of_Release > 2016 in historical scrape or < 1975)
    """

    def __init__(self, clip_future_years: bool = False) -> None:
        self.clip_future_years = clip_future_years

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        """Stateless transformer; records expected feature names."""
        self.feature_names_in_ = np.array(ALL_INPUT_FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Coerce types, enforce schema order, and strip leakage columns."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=ALL_INPUT_FEATURES)
        else:
            X = X.copy()

        # Build clean DataFrame with exact expected columns
        clean = pd.DataFrame(index=X.index)
        for col in ALL_INPUT_FEATURES:
            if col in X.columns:
                clean[col] = X[col]
            else:
                clean[col] = np.nan

        # Coerce numeric fields ('tbd' and invalid strings become NaN)
        for col in RAW_NUMERIC_FEATURES:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

        # Validate reasonable bounds on numeric fields
        if self.clip_future_years:
            clean.loc[clean["Year_of_Release"] > 2016, "Year_of_Release"] = np.nan
        clean.loc[
            (clean["Year_of_Release"] < 1975) | (clean["Year_of_Release"] > REFERENCE_YEAR),
            "Year_of_Release",
        ] = np.nan
        clean.loc[(clean["Critic_Score"] < 0) | (clean["Critic_Score"] > 100), "Critic_Score"] = np.nan
        clean.loc[(clean["User_Score"] < 0) | (clean["User_Score"] > 10), "User_Score"] = np.nan
        clean.loc[clean["Critic_Count"] < 0, "Critic_Count"] = np.nan
        clean.loc[clean["User_Count"] < 0, "User_Count"] = np.nan

        # Normalize categorical fields to clean strings or NaN
        for col in CATEGORICAL_FEATURES:
            series = clean[col].astype("object")
            mask_null = series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "NaN", "null"])
            series = series.where(~mask_null, np.nan)
            clean[col] = series.apply(lambda v: str(v).strip() if pd.notna(v) else np.nan)

        return clean

    def get_feature_names_out(self, input_features=None):
        """Return ordered input feature names."""
        return np.array(ALL_INPUT_FEATURES, dtype=object)


class EngineeredNumericAdder(BaseEstimator, TransformerMixin):
    """Append Game_Age and Score_Diff after numeric imputation.

    Expects an array with columns ordered as RAW_NUMERIC_FEATURES:
      [Year_of_Release, Critic_Score, Critic_Count, User_Score, User_Count]
    """

    def __init__(self, reference_year: int = REFERENCE_YEAR) -> None:
        self.reference_year = reference_year

    def fit(self, X, y=None):  # noqa: N803
        """Stateless transformer."""
        return self

    def transform(self, X):  # noqa: N803
        """Compute and append Game_Age and Score_Diff to numeric array."""
        arr = np.asarray(X, dtype=float)
        year = arr[:, 0]
        critic = arr[:, 1]
        user = arr[:, 3]

        game_age = (self.reference_year - year).reshape(-1, 1)
        score_diff = (critic - (user * 10.0)).reshape(-1, 1)
        return np.hstack([arr, game_age, score_diff])

    def get_feature_names_out(self, input_features=None):
        """Return raw plus engineered numeric feature names."""
        return np.array(RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES, dtype=object)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """IQR-based outlier clipper fit strictly on training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X, y=None):  # noqa: N803
        """Learn lower and upper IQR bounds per numeric feature."""
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X):  # noqa: N803
        """Clip values outside learned IQR bounds."""
        arr = np.asarray(X, dtype=float).copy()
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        """Preserve input feature names."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.array(RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES, dtype=object)


class RawNumericSelector(BaseEstimator, TransformerMixin):
    """Select the ordered raw numeric columns from a sanitized DataFrame."""

    def fit(self, X, y=None):  # noqa: N803
        """Stateless transformer."""
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return raw numeric matrix as float64 ndarray."""
        return X[RAW_NUMERIC_FEATURES].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        """Return raw numeric feature names."""
        return np.array(RAW_NUMERIC_FEATURES, dtype=object)
