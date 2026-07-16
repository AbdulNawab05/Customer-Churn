"""
app.py
------
Streamlit dashboard for the Customer Churn Prediction project.

Pages:
    * Home                - Project introduction and key metrics
    * Dataset Overview     - Raw data preview, schema, summary statistics
    * Visualizations       - Interactive Plotly EDA charts
    * Model Performance    - Model comparison table + evaluation plots
    * Prediction           - Interactive form to predict churn for a
                              single customer
    * About Project        - Tech stack, author notes, future work

Run with:
    streamlit run app.py

Author: Staff ML Engineer
"""

from __future__ import annotations

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    load_or_create_dataset,
    load_metrics,
    load_model,
    load_preprocessor,
    predict_single_customer,
    SCREENSHOT_DIR,
    MODEL_PATH,
)

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.main {
    background-color: #0e1117;
}
.metric-card {
    padding: 1.2rem;
    border-radius: 12px;
    text-align: center;
    color: white;
    font-weight: 600;
}
.card-stay {
    background: linear-gradient(135deg, #1f9d55, #0d6b34);
    padding: 2rem;
    border-radius: 16px;
    text-align: center;
    color: white;
}
.card-churn {
    background: linear-gradient(135deg, #d9463c, #8b1e18);
    padding: 2rem;
    border-radius: 16px;
    text-align: center;
    color: white;
}
.section-title {
    font-size: 1.4rem;
    font-weight: 700;
    margin-top: 1rem;
    margin-bottom: 0.5rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Cached data / model loaders
# ------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_or_create_dataset()


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_resource(show_spinner=False)
def get_preprocessor():
    return load_preprocessor()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return load_metrics()


def model_artifacts_exist() -> bool:
    return os.path.exists(MODEL_PATH)


# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------

st.sidebar.title("📡 Churn Prediction")
st.sidebar.caption("Telecom Customer Churn Dashboard")

PAGES = [
    "🏠 Home",
    "📊 Dataset Overview",
    "📈 Visualizations",
    "🤖 Model Performance",
    "🔮 Prediction",
    "ℹ️ About Project",
]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built with **Streamlit**, **Scikit-Learn** and **Plotly**\n\n"
    "Run `python train.py` first if the model has not been trained yet."
)


# ------------------------------------------------------------------
# Guard: model must be trained before most pages can render fully
# ------------------------------------------------------------------

if not model_artifacts_exist() and page != "🏠 Home":
    st.warning(
        "⚠️ No trained model found. Please run `python train.py` in your "
        "terminal first to generate the model, preprocessor, and evaluation "
        "artifacts. The Home page below still works without a trained model."
    )

df = get_dataset()


# ------------------------------------------------------------------
# Page: Home
# ------------------------------------------------------------------

if page == "🏠 Home":
    st.title("📡 Customer Churn Prediction Dashboard")
    st.markdown(
        "A machine-learning dashboard that predicts whether a telecom "
        "customer is likely to **churn** (leave the company) based on "
        "their account and service usage information."
    )

    col1, col2, col3, col4 = st.columns(4)
    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    churn_rate = churned / total_customers if total_customers else 0
    avg_tenure = df["Tenure"].mean()

    with col1:
        st.metric("Total Customers", f"{total_customers:,}")
    with col2:
        st.metric("Churned Customers", f"{churned:,}")
    with col3:
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    with col4:
        st.metric("Avg. Tenure (months)", f"{avg_tenure:.1f}")

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("What this app does")
        st.markdown("""
- **Explore** the customer base through interactive visualizations
- **Compare** Logistic Regression, Decision Tree, and Random Forest models
- **Inspect** detailed evaluation metrics for the best-performing model
- **Predict** churn risk for any individual customer in real time
            """)
    with col_b:
        st.subheader("How to use it")
        st.markdown("""
1. Run `python train.py` once to train and save the model
2. Browse **Dataset Overview** and **Visualizations** to understand the data
3. Check **Model Performance** to see how each model compares
4. Head to **Prediction** to try it out on a real (or hypothetical) customer
            """)

    if model_artifacts_exist():
        metrics = get_metrics()
        st.success(
            f"✅ Model ready — best model is **{metrics['best_model']}** with "
            f"**{metrics['models'][metrics['best_model']]['accuracy']:.2%}** accuracy."
        )


# ------------------------------------------------------------------
# Page: Dataset Overview
# ------------------------------------------------------------------

elif page == "📊 Dataset Overview":
    st.title("📊 Dataset Overview")

    st.markdown(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    st.markdown('<div class="section-title">Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            '<div class="section-title">Column Schema</div>', unsafe_allow_html=True
        )
        schema_df = pd.DataFrame(
            {"Column": df.columns, "Dtype": [str(t) for t in df.dtypes]}
        )
        st.dataframe(schema_df, use_container_width=True, height=400)

    with col2:
        st.markdown(
            '<div class="section-title">Summary Statistics</div>',
            unsafe_allow_html=True,
        )
        numeric_df = df.copy()
        numeric_df["TotalCharges"] = pd.to_numeric(
            numeric_df["TotalCharges"], errors="coerce"
        )
        st.dataframe(numeric_df.describe(), use_container_width=True, height=400)

    st.markdown(
        '<div class="section-title">Missing Values</div>', unsafe_allow_html=True
    )
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.info("No missing values detected in the raw dataset preview.")
    else:
        st.dataframe(missing.rename("Missing Count"), use_container_width=True)


# ------------------------------------------------------------------
# Page: Visualizations
# ------------------------------------------------------------------

elif page == "📈 Visualizations":
    st.title("📈 Interactive Visualizations")

    plot_df = df.copy()
    plot_df["TotalCharges"] = pd.to_numeric(plot_df["TotalCharges"], errors="coerce")

    tab1, tab2, tab3 = st.tabs(["Churn Breakdown", "Charges & Tenure", "Correlations"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(
                plot_df,
                names="Churn",
                title="Overall Churn Distribution",
                color="Churn",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
                hole=0.45,
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(
                plot_df,
                x="Contract",
                color="Churn",
                barmode="group",
                title="Churn by Contract Type",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
            )
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig = px.histogram(
                plot_df,
                x="InternetService",
                color="Churn",
                barmode="group",
                title="Churn by Internet Service",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
            )
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = px.histogram(
                plot_df,
                x="Gender",
                color="Churn",
                barmode="group",
                title="Churn by Gender",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                plot_df,
                x="MonthlyCharges",
                color="Churn",
                nbins=40,
                title="Monthly Charges Distribution",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
                marginal="box",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(
                plot_df,
                x="Tenure",
                color="Churn",
                nbins=40,
                title="Tenure Distribution",
                color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
                marginal="box",
            )
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(
            plot_df,
            x="Tenure",
            y="MonthlyCharges",
            color="Churn",
            title="Tenure vs Monthly Charges",
            opacity=0.6,
            color_discrete_map={"Yes": "#ff4b4b", "No": "#00c8ff"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        numeric_cols = ["SeniorCitizen", "Tenure", "MonthlyCharges", "TotalCharges"]
        corr = plot_df[numeric_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="Viridis",
            title="Correlation Heatmap (Numerical Features)",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            "Static, publication-ready versions of these charts (generated "
            "during training) are also available below."
        )
        static_charts = [
            "churn_distribution.png",
            "gender_distribution.png",
            "contract_distribution.png",
            "internet_service_distribution.png",
            "monthly_charges_histogram.png",
            "tenure_histogram.png",
            "correlation_heatmap.png",
        ]
        cols = st.columns(3)
        for i, chart in enumerate(static_charts):
            path = os.path.join(SCREENSHOT_DIR, chart)
            if os.path.exists(path):
                with cols[i % 3]:
                    st.image(
                        path,
                        caption=chart.replace("_", " ").replace(".png", "").title(),
                        use_container_width=True,
                    )


# ------------------------------------------------------------------
# Page: Model Performance
# ------------------------------------------------------------------

elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    if not model_artifacts_exist():
        st.stop()

    metrics = get_metrics()
    models_metrics = metrics["models"]
    best_model_name = metrics["best_model"]

    st.success(f"🏆 Best model (by Accuracy): **{best_model_name}**")

    comparison_df = pd.DataFrame(models_metrics).T
    comparison_df = comparison_df[
        ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ]
    comparison_df.columns = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    comparison_df = comparison_df.round(4)

    st.markdown(
        '<div class="section-title">Model Comparison Table</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        comparison_df.style.highlight_max(axis=0, color="#1f9d55"),
        use_container_width=True,
    )

    fig = go.Figure()
    for metric_name in comparison_df.columns:
        fig.add_trace(
            go.Bar(
                x=comparison_df.index, y=comparison_df[metric_name], name=metric_name
            )
        )
    fig.update_layout(
        barmode="group",
        title="Model Metric Comparison",
        template="plotly_dark",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="section-title">Evaluation Plots</div>', unsafe_allow_html=True
    )
    col1, col2 = st.columns(2)
    with col1:
        roc_path = os.path.join(SCREENSHOT_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(
                roc_path,
                caption="ROC Curve — Model Comparison",
                use_container_width=True,
            )
    with col2:
        cm_path = os.path.join(SCREENSHOT_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(
                cm_path,
                caption=f"Confusion Matrix — {best_model_name}",
                use_container_width=True,
            )

    fi_path = os.path.join(SCREENSHOT_DIR, "feature_importance.png")
    if os.path.exists(fi_path):
        st.image(
            fi_path,
            caption=f"Feature Importance — {best_model_name}",
            use_container_width=True,
        )

    st.markdown(
        '<div class="section-title">Dataset Summary</div>', unsafe_allow_html=True
    )
    st.write(
        f"Trained on **{metrics['dataset_rows']:,}** customer records with an "
        f"overall churn rate of **{metrics['churn_rate']:.2%}**."
    )


# ------------------------------------------------------------------
# Page: Prediction
# ------------------------------------------------------------------

elif page == "🔮 Prediction":
    st.title("🔮 Predict Customer Churn")

    if not model_artifacts_exist():
        st.stop()

    st.markdown(
        "Fill in the customer's details below and click **Predict** to see the result."
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No"
            )
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )

        with col2:
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )

        with col3:
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=100, value=12
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=500.0,
                value=70.0,
                step=0.5,
            )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=float(monthly_charges) * float(tenure),
            step=1.0,
        )

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

    if submitted:
        customer = {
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
        }

        with st.spinner("Running prediction..."):
            result = predict_single_customer(customer)

        st.markdown("---")
        col1, col2 = st.columns([1, 1])

        if result["prediction"] == "Yes":
            with col1:
                st.markdown(
                    f"""
                    <div class="card-churn">
                        <h2>⚠️ Customer Will Churn</h2>
                        <h1>{result['churn_probability']:.1%}</h1>
                        <p>Predicted churn probability</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            with col1:
                st.markdown(
                    f"""
                    <div class="card-stay">
                        <h2>✅ Customer Will Stay</h2>
                        <h1>{result['stay_probability']:.1%}</h1>
                        <p>Predicted retention probability</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col2:
            fig = go.Figure(
                go.Bar(
                    x=["Stay", "Churn"],
                    y=[result["stay_probability"], result["churn_probability"]],
                    marker_color=["#00c8ff", "#ff4b4b"],
                    text=[
                        f"{result['stay_probability']:.1%}",
                        f"{result['churn_probability']:.1%}",
                    ],
                    textposition="auto",
                )
            )
            fig.update_layout(
                title="Prediction Probability Breakdown",
                template="plotly_dark",
                height=320,
                yaxis=dict(range=[0, 1], tickformat=".0%"),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "This prediction is generated by a model trained on historical "
            "customer data and should be used as a decision-support signal, "
            "not as a guaranteed outcome."
        )


# ------------------------------------------------------------------
# Page: About Project
# ------------------------------------------------------------------

elif page == "ℹ️ About Project":
    st.title("ℹ️ About This Project")

    st.markdown("""
### Project Overview
This dashboard is an end-to-end machine learning application that predicts
telecom customer churn — whether a customer is likely to stop using a
company's services. It covers the full ML lifecycle: data preparation,
exploratory analysis, model training and comparison, evaluation, and an
interactive prediction interface.

### Tech Stack
| Layer | Tools |
|---|---|
| Language | Python 3.11 |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Modeling | Scikit-Learn |
| Serialization | Joblib |
| App / UI | Streamlit |

### Models Compared
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The best model is automatically selected based on test-set **Accuracy**
and persisted to `model/churn_model.pkl`.

### Future Improvements
- Add gradient boosting models (XGBoost / LightGBM / CatBoost)
- Hyperparameter tuning with GridSearchCV / Optuna
- SHAP-based explainability for individual predictions
- Batch prediction via CSV upload
- Model monitoring and drift detection in production
- CI/CD pipeline with automated retraining

---
Built as a portfolio-quality demonstration of production ML engineering
practices: clean project structure, reusable modules, reproducible
training, and a polished user-facing application.
        """)
