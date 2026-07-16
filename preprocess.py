"""
preprocess.py
-------------
Data preprocessing pipeline for the Customer Churn Prediction project.

Responsibilities:
    * Handle missing values
    * Encode categorical variables (LabelEncoder per column)
    * Scale numerical features (StandardScaler)
    * Provide a fit/transform pair so that the exact same transformation
      used at training time can be re-applied at inference time
      (via the Streamlit app or predict.py).

The fitted encoders, scaler, and final feature ordering are bundled into
a single `Preprocessor` object that gets persisted with joblib so training
and inference never drift apart.

Author: Staff ML Engineer
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from utils import (
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    ID_COLUMN,
    RANDOM_STATE,
)


@dataclass
class Preprocessor:
    """
    Bundles every stateful artifact needed to reproduce preprocessing at
    inference time.

    Attributes
    ----------
    label_encoders : dict[str, LabelEncoder]
        One fitted LabelEncoder per categorical column.
    scaler : StandardScaler
        Fitted scaler for numerical columns.
    feature_columns : list[str]
        Final ordered list of feature columns fed into the model.
    target_encoder : LabelEncoder
        Encoder used for the target column (Churn -> 0/1).
    """

    label_encoders: dict = field(default_factory=dict)
    scaler: StandardScaler = None
    feature_columns: list = field(default_factory=list)
    target_encoder: LabelEncoder = None


def _clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and coerce columns to correct dtypes.

    * TotalCharges may arrive as blank strings (as in the real Telco
      dataset) or NaN in the synthetic dataset -> coerce to numeric and
      impute with the median.
    * Any other missing numerical values are imputed with the median.
    * Any missing categorical values are imputed with the column mode.
    """
    df = df.copy()

    # Coerce TotalCharges to numeric (handles blank-string edge case).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    for col in NUMERICAL_COLUMNS:
        if df[col].isna().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and df[col].isna().any():
            mode_value = df[col].mode(dropna=True)
            fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)

    return df


def fit_transform_training_data(df: pd.DataFrame):
    """
    Fit encoders/scaler on the full training dataset and return the fully
    transformed feature matrix, target vector, and the fitted Preprocessor.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset including CustomerID and Churn columns.

    Returns
    -------
    X : pd.DataFrame
        Transformed feature matrix (encoded + scaled).
    y : np.ndarray
        Encoded target vector (0 = No churn, 1 = Churn).
    preprocessor : Preprocessor
        Fitted preprocessing artifacts for reuse at inference time.
    """
    df = _clean_raw_data(df)

    preprocessor = Preprocessor()

    # Drop identifier column; it carries no predictive signal.
    working_df = df.drop(columns=[ID_COLUMN], errors="ignore").copy()

    # Encode target column.
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(working_df[TARGET_COLUMN])
    preprocessor.target_encoder = target_encoder
    working_df = working_df.drop(columns=[TARGET_COLUMN])

    # Encode categorical columns.
    for col in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        working_df[col] = encoder.fit_transform(working_df[col].astype(str))
        preprocessor.label_encoders[col] = encoder

    # Scale numerical columns.
    scaler = StandardScaler()
    working_df[NUMERICAL_COLUMNS] = scaler.fit_transform(working_df[NUMERICAL_COLUMNS])
    preprocessor.scaler = scaler

    preprocessor.feature_columns = list(working_df.columns)

    return working_df, y, preprocessor


def transform_new_data(df: pd.DataFrame, preprocessor: Preprocessor) -> pd.DataFrame:
    """
    Apply a previously fitted Preprocessor to new/unseen data (e.g. a
    single customer submitted through the Streamlit prediction form).

    Handles unseen categorical labels gracefully by mapping them to the
    most frequent class seen during training, rather than raising an
    error, so the demo app never crashes on edge-case user input.
    """
    df = df.copy()

    # Ensure every expected raw column exists; fill sensible defaults
    # for any missing columns (robustness for partial inputs).
    for col in CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    df = _clean_raw_data(df) if TARGET_COLUMN not in df.columns else _clean_raw_data(df)

    working_df = df.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore").copy()

    for col in CATEGORICAL_COLUMNS:
        encoder: LabelEncoder = preprocessor.label_encoders[col]
        known_classes = set(encoder.classes_)

        def _safe_map(value, encoder=encoder, known_classes=known_classes):
            value = str(value)
            if value not in known_classes:
                # Fall back to the first known class instead of raising,
                # keeping the interactive app resilient to odd inputs.
                value = encoder.classes_[0]
            return encoder.transform([value])[0]

        working_df[col] = working_df[col].apply(_safe_map)

    working_df[NUMERICAL_COLUMNS] = preprocessor.scaler.transform(
        working_df[NUMERICAL_COLUMNS]
    )

    # Guarantee column order matches training exactly.
    working_df = working_df[preprocessor.feature_columns]

    return working_df


def split_data(X: pd.DataFrame, y: np.ndarray, test_size: float = 0.2):
    """Stratified train/test split, preserving churn class balance."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
