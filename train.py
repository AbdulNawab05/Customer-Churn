"""
train.py
--------
End-to-end training pipeline for the Customer Churn Prediction project.

Running this script will:
    1. Load (or synthesize) the Telco Customer Churn dataset.
    2. Run exploratory data analysis and save all charts to screenshots/.
    3. Preprocess the data (missing values, encoding, scaling).
    4. Train three candidate models: Logistic Regression, Decision Tree,
       and Random Forest.
    5. Evaluate every model on the held-out test set (Accuracy, Precision,
       Recall, F1, ROC-AUC).
    6. Automatically select the best model by Accuracy.
    7. Persist the best model, the fitted preprocessor, and the full
       metrics comparison table to model/.
    8. Save evaluation plots (ROC curve, confusion matrix, feature
       importance) to screenshots/.

Usage
-----
    python train.py

Author: Staff ML Engineer
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless backend, safe for servers / CI
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from utils import (
    ensure_directories,
    load_or_create_dataset,
    save_model,
    save_preprocessor,
    save_metrics,
    SCREENSHOT_DIR,
    NUMERICAL_COLUMNS,
    RANDOM_STATE,
)
from preprocess import fit_transform_training_data, split_data

warnings.filterwarnings("ignore")

sns.set_theme(style="darkgrid")
plt.rcParams["figure.facecolor"] = "#0e1117"
plt.rcParams["axes.facecolor"] = "#0e1117"
plt.rcParams["savefig.facecolor"] = "#0e1117"
plt.rcParams["text.color"] = "#e6e6e6"
plt.rcParams["axes.labelcolor"] = "#e6e6e6"
plt.rcParams["xtick.color"] = "#e6e6e6"
plt.rcParams["ytick.color"] = "#e6e6e6"
plt.rcParams["axes.edgecolor"] = "#3a3f4b"

PALETTE = ["#00c8ff", "#ff4b4b", "#7cf29c", "#ffb347", "#c084fc"]


def _savefig(name: str) -> None:
    """Save the current matplotlib figure to screenshots/ and close it."""
    path = f"{SCREENSHOT_DIR}/{name}"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")


# ----------------------------------------------------------------------
# Exploratory Data Analysis
# ----------------------------------------------------------------------


def run_eda(df: pd.DataFrame) -> None:
    """Generate and persist every EDA chart requested for the project."""
    print("\n[2/6] Running exploratory data analysis...")

    # 1. Customer Churn Distribution
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(data=df, x="Churn", hue="Churn", palette=PALETTE, legend=False)
    ax.set_title("Customer Churn Distribution", fontsize=14, weight="bold")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    for container in ax.containers:
        ax.bar_label(container, color="#e6e6e6")
    _savefig("churn_distribution.png")

    # 2. Gender Distribution
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(data=df, x="Gender", hue="Churn", palette=PALETTE)
    ax.set_title("Gender Distribution by Churn", fontsize=14, weight="bold")
    _savefig("gender_distribution.png")

    # 3. Contract Type Distribution
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(
        data=df,
        x="Contract",
        hue="Churn",
        palette=PALETTE,
        order=df["Contract"].value_counts().index,
    )
    ax.set_title("Contract Type Distribution by Churn", fontsize=14, weight="bold")
    _savefig("contract_distribution.png")

    # 4. Internet Service Distribution
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(
        data=df,
        x="InternetService",
        hue="Churn",
        palette=PALETTE,
        order=df["InternetService"].value_counts().index,
    )
    ax.set_title("Internet Service Distribution by Churn", fontsize=14, weight="bold")
    _savefig("internet_service_distribution.png")

    # 5. Monthly Charges Histogram
    plt.figure(figsize=(7, 5))
    ax = sns.histplot(
        data=df, x="MonthlyCharges", hue="Churn", kde=True, palette=PALETTE, bins=30
    )
    ax.set_title("Monthly Charges Distribution", fontsize=14, weight="bold")
    _savefig("monthly_charges_histogram.png")

    # 6. Tenure Histogram
    plt.figure(figsize=(7, 5))
    ax = sns.histplot(
        data=df, x="Tenure", hue="Churn", kde=True, palette=PALETTE, bins=30
    )
    ax.set_title("Customer Tenure Distribution", fontsize=14, weight="bold")
    _savefig("tenure_histogram.png")

    # 7. Correlation Heatmap (numerical features only)
    plt.figure(figsize=(7, 6))
    corr_df = df[NUMERICAL_COLUMNS].copy()
    corr_df["TotalCharges"] = pd.to_numeric(corr_df["TotalCharges"], errors="coerce")
    corr = corr_df.corr()
    sns.heatmap(corr, annot=True, cmap="mako", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap (Numerical Features)", fontsize=14, weight="bold")
    _savefig("correlation_heatmap.png")


# ----------------------------------------------------------------------
# Model training & evaluation
# ----------------------------------------------------------------------


def get_candidate_models() -> dict:
    """Return the dictionary of candidate models to train and compare."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute the full evaluation metric suite for a fitted model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def train_and_compare_models(X_train, X_test, y_train, y_test):
    """
    Train every candidate model, evaluate it, print a full report, and
    return the results dictionary along with the name of the best model.
    """
    print("\n[4/6] Training candidate models...")
    models = get_candidate_models()
    results = {}

    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        metrics["model"] = model
        results[name] = metrics

        print(f"  --- {name} Results ---")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1 Score : {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
        print("  Confusion Matrix:")
        print(" ", confusion_matrix(y_test, metrics["y_pred"]))
        print("  Classification Report:")
        print(classification_report(y_test, metrics["y_pred"]))

    best_model_name = max(results, key=lambda k: results[k]["accuracy"])
    print(
        f"\n  >>> Best model selected by Accuracy: {best_model_name} "
        f"(Accuracy = {results[best_model_name]['accuracy']:.4f})"
    )

    return results, best_model_name


def plot_model_evaluation(
    results: dict, best_model_name: str, X_test, y_test, feature_names
) -> None:
    """Generate ROC curve, confusion matrix, and feature-importance plots."""
    print("\n[5/6] Generating evaluation plots...")

    # ROC Curve — all models overlaid for easy comparison.
    plt.figure(figsize=(7, 6))
    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        plt.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {res['roc_auc']:.3f})",
            color=PALETTE[i % len(PALETTE)],
            linewidth=2,
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Model Comparison", fontsize=14, weight="bold")
    plt.legend(loc="lower right")
    _savefig("roc_curve.png")

    # Confusion Matrix for the best model.
    best_res = results[best_model_name]
    cm = confusion_matrix(y_test, best_res["y_pred"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="mako",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {best_model_name}", fontsize=14, weight="bold")
    _savefig("confusion_matrix.png")

    # Feature Importance (tree-based models expose feature_importances_;
    # for Logistic Regression we fall back to absolute coefficient value).
    best_model = best_res["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])
    else:
        importances = None

    if importances is not None:
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=False)

        plt.figure(figsize=(8, 7))
        ax = sns.barplot(
            data=importance_df,
            x="importance",
            y="feature",
            hue="feature",
            palette="mako",
            legend=False,
        )
        ax.set_title(
            f"Feature Importance — {best_model_name}", fontsize=14, weight="bold"
        )
        _savefig("feature_importance.png")


# ----------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------


def main():
    ensure_directories()

    print("[1/6] Loading dataset (or generating synthetic data)...")
    df = load_or_create_dataset()
    print(f"  Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"  Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")

    run_eda(df)

    print("\n[3/6] Preprocessing data (missing values, encoding, scaling)...")
    X, y, preprocessor = fit_transform_training_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

    results, best_model_name = train_and_compare_models(
        X_train, X_test, y_train, y_test
    )

    plot_model_evaluation(results, best_model_name, X_test, y_test, list(X.columns))

    print("\n[6/6] Persisting best model, preprocessor, and metrics...")
    best_model = results[best_model_name]["model"]
    save_model(best_model)
    save_preprocessor(preprocessor)

    metrics_summary = {
        "best_model": best_model_name,
        "models": {
            name: {
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1_score": res["f1_score"],
                "roc_auc": res["roc_auc"],
            }
            for name, res in results.items()
        },
        "dataset_rows": int(df.shape[0]),
        "churn_rate": float((df["Churn"] == "Yes").mean()),
    }
    save_metrics(metrics_summary)

    print("\n✅ Training complete.")
    print(f"   Best model : {best_model_name}")
    print("   Model saved to      : model/churn_model.pkl")
    print("   Preprocessor saved  : model/preprocessor.pkl")
    print("   Metrics saved       : model/metrics.json")
    print("   Charts saved to     : screenshots/")
    print("\nRun 'streamlit run app.py' to launch the dashboard.")


if __name__ == "__main__":
    main()
