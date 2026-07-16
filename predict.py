"""
predict.py
----------
Command-line prediction utility for the Customer Churn Prediction project.

This script demonstrates how to load the persisted model + preprocessor
and run inference on a single customer record. It is used both as a
standalone CLI tool and as a reference implementation for the prediction
logic reused inside the Streamlit app (via utils.predict_single_customer).

Usage
-----
    python predict.py

    (Edit the SAMPLE_CUSTOMER dictionary below, or import
    `predict_single_customer` from utils.py in your own scripts.)

Author: Staff ML Engineer
"""

from __future__ import annotations

import argparse
import json

from utils import predict_single_customer

# A representative example customer used when the script is run directly
# without any CLI arguments — useful as a smoke test after training.
SAMPLE_CUSTOMER = {
    "Gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "Tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.50,
    "TotalCharges": 447.50,
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for optional JSON input."""
    parser = argparse.ArgumentParser(
        description="Predict churn probability for a single customer."
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help=(
            "Path to a JSON file containing a single customer record. "
            "If omitted, a built-in sample customer is used."
        ),
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.json:
        with open(args.json, "r") as f:
            customer = json.load(f)
    else:
        customer = SAMPLE_CUSTOMER
        print("No --json file provided. Using built-in sample customer.\n")

    print("Customer input:")
    print(json.dumps(customer, indent=2))

    result = predict_single_customer(customer)

    print("\nPrediction result:")
    print(json.dumps(result, indent=2))

    if result["prediction"] == "Yes":
        print(
            f"\n⚠️  This customer is LIKELY TO CHURN "
            f"(probability = {result['churn_probability']:.2%})"
        )
    else:
        print(
            f"\n✅ This customer is LIKELY TO STAY "
            f"(probability = {result['stay_probability']:.2%})"
        )


if __name__ == "__main__":
    main()
