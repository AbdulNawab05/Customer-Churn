"""
utils.py
--------
Reusable utility functions shared across the Customer Churn Prediction
project. This module centralizes:

    * Dataset generation / loading
    * Model persistence (save / load)
    * Preprocessing artifact persistence (encoders, scaler, feature list)
    * Prediction helper for the Streamlit application
    * Common plotting helpers used both by train.py (EDA / evaluation)
      and by app.py (interactive visualizations)

Keeping these functions in one place avoids duplicated logic between
train.py, predict.py and app.py, and keeps each of those scripts focused
on orchestration rather than implementation detail.

Author: Staff ML Engineer
"""

from __future__ import annotations

import os
import json
import joblib
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Project-wide constants
# ----------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")

DATASET_PATH = os.path.join(DATASET_DIR, "Telco-Customer-Churn.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "Gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERICAL_COLUMNS = [
    "SeniorCitizen",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
]

TARGET_COLUMN = "Churn"
ID_COLUMN = "CustomerID"


def ensure_directories() -> None:
    """Create all project directories required for artifacts if missing."""
    for directory in (DATASET_DIR, MODEL_DIR, SCREENSHOT_DIR):
        os.makedirs(directory, exist_ok=True)


# ----------------------------------------------------------------------
# Dataset generation
# ----------------------------------------------------------------------


def generate_synthetic_dataset(
    n_rows: int = 6000, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """
    Generate a realistic synthetic telecom customer churn dataset.

    The IBM Telco Customer Churn dataset is not reachable from this
    environment (no internet access to external dataset hosts), so a
    statistically realistic synthetic replacement is generated instead.
    The feature distributions and churn-driving relationships are modeled
    to resemble the real-world dataset closely enough for a legitimate
    end-to-end ML pipeline (EDA, training, evaluation, and serving).

    Parameters
    ----------
    n_rows : int
        Number of synthetic customer records to generate.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic churn dataset with 20+ columns.
    """
    rng = np.random.default_rng(random_state)

    customer_ids = [f"CUST-{100000 + i}" for i in range(n_rows)]
    gender = rng.choice(["Male", "Female"], size=n_rows)
    senior_citizen = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, size=n_rows)  # months, 0-72

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.45, 0.55]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_rows, p=[0.35, 0.44, 0.21]
    )

    def _internet_dependent_feature(p_yes=0.4):
        """Generate a Yes/No/No-internet-service feature correlated with internet_service."""
        base = rng.choice(["Yes", "No"], size=n_rows, p=[p_yes, 1 - p_yes])
        return np.where(internet_service == "No", "No internet service", base)

    online_security = _internet_dependent_feature(0.35)
    online_backup = _internet_dependent_feature(0.40)
    device_protection = _internet_dependent_feature(0.40)
    tech_support = _internet_dependent_feature(0.35)
    streaming_tv = _internet_dependent_feature(0.45)
    streaming_movies = _internet_dependent_feature(0.45)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.24, 0.21],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Base monthly charge influenced by internet service + add-ons
    base_charge = rng.normal(45, 8, size=n_rows)
    internet_add = np.select(
        [internet_service == "DSL", internet_service == "Fiber optic"],
        [15, 35],
        default=0,
    )
    addon_count = (
        (online_security == "Yes").astype(int)
        + (online_backup == "Yes").astype(int)
        + (device_protection == "Yes").astype(int)
        + (tech_support == "Yes").astype(int)
        + (streaming_tv == "Yes").astype(int)
        + (streaming_movies == "Yes").astype(int)
    )
    monthly_charges = np.clip(
        base_charge + internet_add + addon_count * 4.5 + rng.normal(0, 5, n_rows),
        18,
        150,
    ).round(2)

    total_charges = np.clip(
        monthly_charges * tenure + rng.normal(0, 50, n_rows), 0, None
    ).round(2)
    # New customers (tenure 0) commonly have TotalCharges close to 0
    total_charges = np.where(tenure == 0, monthly_charges.round(2), total_charges)

    # ----------------------------------------------------------------
    # Churn probability model: combine several realistic risk factors
    # ----------------------------------------------------------------
    churn_logit = (
        -1.4
        + 1.9 * (contract == "Month-to-month")
        + 0.6 * (contract == "One year")
        + 0.0 * (contract == "Two year")
        + 0.9 * (internet_service == "Fiber optic")
        - 0.6 * (internet_service == "No")
        + 0.5 * (payment_method == "Electronic check")
        + 0.35 * (paperless_billing == "Yes")
        - 0.03 * tenure
        + 0.012 * monthly_charges
        - 0.35 * (online_security == "Yes")
        - 0.30 * (tech_support == "Yes")
        + 0.25 * senior_citizen
        - 0.20 * (partner == "Yes")
        - 0.15 * (dependents == "Yes")
        + rng.normal(0, 0.55, n_rows)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(rng.random(n_rows) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )

    # Inject a small percentage of missing values in TotalCharges to mimic
    # the real Telco dataset (which ships with blank strings for new
    # customers) and to exercise the missing-value handling logic.
    missing_idx = rng.choice(n_rows, size=int(0.015 * n_rows), replace=False)
    df.loc[missing_idx, "TotalCharges"] = np.nan

    return df


def load_or_create_dataset(force_regenerate: bool = False) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset from disk. If it does not exist
    (or `force_regenerate` is True), generate a synthetic replacement and
    persist it to `dataset/Telco-Customer-Churn.csv`.
    """
    ensure_directories()

    if (not force_regenerate) and os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)

    df = generate_synthetic_dataset()
    df.to_csv(DATASET_PATH, index=False)
    return df


# ----------------------------------------------------------------------
# Model / preprocessor persistence
# ----------------------------------------------------------------------


def save_model(model, path: str = MODEL_PATH) -> None:
    """Persist a trained model to disk using joblib."""
    ensure_directories()
    joblib.dump(model, path)


def load_model(path: str = MODEL_PATH):
    """Load a trained model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found at '{path}'. Run 'python train.py' first."
        )
    return joblib.load(path)


def save_preprocessor(preprocessor, path: str = PREPROCESSOR_PATH) -> None:
    """Persist the fitted preprocessing pipeline (encoders + scaler)."""
    ensure_directories()
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str = PREPROCESSOR_PATH):
    """Load the fitted preprocessing pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Preprocessor file not found at '{path}'. Run 'python train.py' first."
        )
    return joblib.load(path)


def save_metrics(metrics: dict, path: str = METRICS_PATH) -> None:
    """Persist model comparison metrics as JSON for the Streamlit app."""
    ensure_directories()
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)


def load_metrics(path: str = METRICS_PATH) -> dict:
    """Load previously saved model comparison metrics."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Metrics file not found at '{path}'. Run 'python train.py' first."
        )
    with open(path, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# Prediction helper
# ----------------------------------------------------------------------


def predict_single_customer(customer_dict: dict) -> dict:
    """
    Run inference for a single customer record supplied as a dictionary
    of raw feature values (matching the original dataset schema).

    Parameters
    ----------
    customer_dict : dict
        Raw feature values, e.g. {"Gender": "Female", "Tenure": 12, ...}

    Returns
    -------
    dict
        {
            "prediction": "Yes" | "No",
            "churn_probability": float,
            "stay_probability": float,
        }
    """
    from preprocess import transform_new_data

    model = load_model()
    preprocessor = load_preprocessor()

    raw_df = pd.DataFrame([customer_dict])
    X = transform_new_data(raw_df, preprocessor)

    proba = model.predict_proba(X)[0]
    # Class order follows preprocessor's label encoding: 0 = No, 1 = Yes
    stay_probability = float(proba[0])
    churn_probability = float(proba[1])
    prediction = "Yes" if churn_probability >= 0.5 else "No"

    return {
        "prediction": prediction,
        "churn_probability": round(churn_probability, 4),
        "stay_probability": round(stay_probability, 4),
    }
