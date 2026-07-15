"""
Customer Churn Prediction — Streamlit Web Application
-------------------------------------------------------
Internship Project | Week 3 | AlgoHub Software House

This app loads a pre-trained Logistic Regression model (and the
StandardScaler used during training) to predict whether a telecom
customer is likely to churn, based on the customer's account and
service details.

Author : Sapna Jabeen
-------------------------------------------------------
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =========================================================
# PAGE CONFIGURATION  (must be the first Streamlit command)
# =========================================================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# PATHS — all model artifacts live next to this script,
# so the app works the same locally and on Streamlit Cloud.
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic_regression_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "feature_columns.pkl")

# =========================================================
# MODEL METRICS (from the training notebook) — shown in the sidebar
# =========================================================
MODEL_METRICS = {
    "Accuracy": 0.80,
    "Precision": 0.66,
    "Recall": 0.53,
    "F1 Score": 0.59,
    "ROC-AUC": 0.84,
}

# =========================================================
# CUSTOM CSS — gives the app a modern "business dashboard" look
# =========================================================
CUSTOM_CSS = """
<style>
    /* Overall app background: soft gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf3 50%, #eef2f7 100%);
    }

    /* Main content max width + spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }

    /* Headline / hero card */
    .hero-card {
        background: linear-gradient(120deg, #4b3fdb 0%, #7b5cf0 50%, #a663f0 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        color: white;
        box-shadow: 0 10px 30px rgba(75, 63, 219, 0.25);
        margin-bottom: 1.8rem;
    }
    .hero-card h1 {
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }
    .hero-card p {
        font-size: 1.02rem;
        opacity: 0.94;
        max-width: 720px;
        line-height: 1.5;
        margin-bottom: 0;
    }

    /* Section headers */
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #2b2d42;
        margin-top: 1.6rem;
        margin-bottom: 0.6rem;
        border-left: 5px solid #7b5cf0;
        padding-left: 0.7rem;
    }

    /* Generic content card */
    .info-card {
        background: white;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
        margin-bottom: 1.2rem;
    }

    /* Result cards */
    .result-card-stay {
        background: linear-gradient(120deg, #e8faf0 0%, #d7f5e3 100%);
        border: 1px solid #34c78e;
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-top: 1rem;
    }
    .result-card-churn {
        background: linear-gradient(120deg, #fdecec 0%, #fbdada 100%);
        border: 1px solid #e35d5d;
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-top: 1rem;
    }
    .result-title-stay {
        color: #157347;
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .result-title-churn {
        color: #b02a2a;
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }

    /* Recommendation card */
    .reco-card {
        background: #fff9ec;
        border: 1px solid #f0c96b;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
    }
    .reco-card h4 {
        color: #8a6d1d;
        margin-bottom: 0.5rem;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(120deg, #4b3fdb, #7b5cf0);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.7rem 1.4rem;
        border-radius: 12px;
        border: none;
        width: 100%;
        box-shadow: 0 6px 16px rgba(75, 63, 219, 0.28);
        transition: transform 0.15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(75, 63, 219, 0.35);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2b2d42 0%, #3a3d63 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #f2f2f7 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.15);
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #6b6f8a;
        padding-top: 2rem;
        padding-bottom: 0.5rem;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    /* Metric badges in sidebar */
    .metric-badge {
        background: rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.5rem 0.8rem;
        margin-bottom: 0.4rem;
        display: flex;
        justify-content: space-between;
        font-size: 0.92rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =========================================================
# LOAD SAVED ARTIFACTS (model, scaler, feature column order)
# Cached so files are only read from disk once per session.
# =========================================================
@st.cache_resource(show_spinner="Loading trained model...")
def load_artifacts():
    """Load the trained model, scaler and expected feature order.

    joblib is used instead of plain pickle because scikit-learn
    objects (and the numpy arrays inside them) were saved with
    joblib, which is the standard/recommended way to persist
    scikit-learn models.
    """
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)


# =========================================================
# SIDEBAR — Project information
# =========================================================
with st.sidebar:
    st.markdown("## 📊 Project Information")
    st.markdown("---")

    st.markdown("**Internship Project**")
    st.markdown("Week 3")
    st.markdown("**Organization:** AlgoHub Software House")
    st.markdown("**Model Used:** Logistic Regression")

    st.markdown("---")
    st.markdown("### 🎯 Model Performance")
    for metric_name, value in MODEL_METRICS.items():
        st.markdown(
            f"""<div class="metric-badge">
                    <span>{metric_name}</span>
                    <strong>{value*100:.0f}%</strong>
                </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🛠️ Technologies")
    st.markdown("- Python\n- Streamlit\n- Scikit-learn\n- Pandas\n- NumPy")

    st.markdown("---")
    st.caption("Developed by Sapna Jabeen")


# =========================================================
# HOME / HERO SECTION
# =========================================================
st.markdown(
    """
    <div class="hero-card">
        <h1>📉 Customer Churn Prediction</h1>
        <p>
            This application predicts whether a telecom customer is likely to
            <b>churn (leave the service)</b> based on their account and service
            details. It uses a trained <b>Logistic Regression</b> model built
            on historical customer data, so businesses can proactively identify
            at-risk customers and take action to retain them.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Stop early with a friendly error if the model files failed to load
if not artifacts_loaded:
    st.error(
        "⚠️ Could not load the trained model files. Please make sure "
        "`logistic_regression_model.pkl`, `scaler.pkl` and "
        "`feature_columns.pkl` are in the same folder as this app.\n\n"
        f"Details: {load_error}"
    )
    st.stop()


# =========================================================
# CUSTOMER INPUT FORM
# =========================================================
st.markdown('<div class="section-title">🧾 Customer Details</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="info-card">', unsafe_allow_html=True)

    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)

        # ---------- Column 1: Personal details ----------
        with col1:
            st.markdown("**👤 Personal Details**")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])
            tenure = st.number_input(
                "Tenure (months with company)", min_value=0, max_value=100, value=12, step=1
            )

        # ---------- Column 2: Services ----------
        with col2:
            st.markdown("**📡 Services**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )

        # ---------- Column 3: More services + billing ----------
        with col3:
            st.markdown("**💳 Add-ons & Billing**")
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )

        st.markdown("---")
        col4, col5, col6 = st.columns(3)
        with col4:
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        with col5:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
        with col6:
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=1000.0, value=70.0, step=0.5
            )

        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, max_value=100000.0, value=840.0, step=1.0
        )

        submitted = st.form_submit_button("🔮 Predict Churn")

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PREPROCESSING FUNCTION
# Converts raw form inputs into the exact one-hot encoded
# feature vector the model was trained on (same columns,
# same order as `feature_columns.pkl`).
# =========================================================
def build_feature_row(inputs: dict, feature_columns: list) -> pd.DataFrame:
    """Turn user-friendly form inputs into the model's expected input row."""

    # Start with every expected feature set to 0 (this correctly
    # represents the "baseline" category for every dropped dummy).
    row = {col: 0 for col in feature_columns}

    # ---- Numeric features (used as-is) ----
    row["SeniorCitizen"] = 1 if inputs["senior_citizen"] == "Yes" else 0
    row["tenure"] = inputs["tenure"]
    row["MonthlyCharges"] = inputs["monthly_charges"]
    row["TotalCharges"] = inputs["total_charges"]

    # ---- Binary (Yes/No) categorical features ----
    row["gender_Male"] = 1 if inputs["gender"] == "Male" else 0
    row["Partner_Yes"] = 1 if inputs["partner"] == "Yes" else 0
    row["Dependents_Yes"] = 1 if inputs["dependents"] == "Yes" else 0
    row["PhoneService_Yes"] = 1 if inputs["phone_service"] == "Yes" else 0
    row["PaperlessBilling_Yes"] = 1 if inputs["paperless_billing"] == "Yes" else 0

    # ---- Multi-category features (one-hot, baseline category = 0 everywhere) ----
    if inputs["multiple_lines"] == "No phone service":
        row["MultipleLines_No phone service"] = 1
    elif inputs["multiple_lines"] == "Yes":
        row["MultipleLines_Yes"] = 1
    # baseline: "No" -> both stay 0

    if inputs["internet_service"] == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif inputs["internet_service"] == "No":
        row["InternetService_No"] = 1
    # baseline: "DSL" -> both stay 0

    def set_internet_addon(feature_prefix, value):
        if value == "No internet service":
            row[f"{feature_prefix}_No internet service"] = 1
        elif value == "Yes":
            row[f"{feature_prefix}_Yes"] = 1
        # baseline "No" -> both stay 0

    set_internet_addon("OnlineSecurity", inputs["online_security"])
    set_internet_addon("OnlineBackup", inputs["online_backup"])
    set_internet_addon("DeviceProtection", inputs["device_protection"])
    set_internet_addon("TechSupport", inputs["tech_support"])
    set_internet_addon("StreamingTV", inputs["streaming_tv"])
    set_internet_addon("StreamingMovies", inputs["streaming_movies"])

    if inputs["contract"] == "One year":
        row["Contract_One year"] = 1
    elif inputs["contract"] == "Two year":
        row["Contract_Two year"] = 1
    # baseline: "Month-to-month" -> both stay 0

    if inputs["payment_method"] == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1
    elif inputs["payment_method"] == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1
    elif inputs["payment_method"] == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1
    # baseline: "Bank transfer (automatic)" -> all three stay 0

    # Build the DataFrame in the EXACT column order the scaler/model expect
    df_row = pd.DataFrame([row])[feature_columns]
    return df_row


# =========================================================
# PREDICTION & RESULTS
# =========================================================
if submitted:
    try:
        user_inputs = {
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract": contract,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
        }

        # 1) Build the raw feature row in the correct column order
        input_df = build_feature_row(user_inputs, feature_columns)

        # 2) Scale the input using the SAME scaler fitted during training
        input_scaled = scaler.transform(input_df)

        # 3) Predict class + probability
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        prob_stay = probabilities[0]
        prob_churn = probabilities[1]

        st.markdown('<div class="section-title">📈 Prediction Result</div>', unsafe_allow_html=True)

        if prediction == 0:
            # ---------- NO CHURN ----------
            st.markdown(
                f"""
                <div class="result-card-stay">
                    <div class="result-title-stay">✅ Customer is likely to stay.</div>
                    <p style="margin-bottom:0.2rem;">Probability of Staying: <b>{prob_stay*100:.1f}%</b></p>
                    <p>Probability of Churning: <b>{prob_churn*100:.1f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(prob_stay), text=f"Confidence of staying: {prob_stay*100:.1f}%")

            st.markdown(
                """
                <div class="reco-card">
                    <h4>💡 Business Recommendation</h4>
                    <ul>
                        <li>Continue engagement with regular check-ins</li>
                        <li>Reward loyal customers with small perks or recognition</li>
                        <li>Maintain current service quality</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # ---------- CHURN ----------
            st.markdown(
                f"""
                <div class="result-card-churn">
                    <div class="result-title-churn">⚠️ Customer is likely to churn.</div>
                    <p style="margin-bottom:0.2rem;">Probability of Churning: <b>{prob_churn*100:.1f}%</b></p>
                    <p>Probability of Staying: <b>{prob_stay*100:.1f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(prob_churn), text=f"Confidence of churning: {prob_churn*100:.1f}%")

            st.markdown(
                """
                <div class="reco-card">
                    <h4>💡 Business Recommendation</h4>
                    <ul>
                        <li>Offer a loyalty discount</li>
                        <li>Provide personalized offers based on usage</li>
                        <li>Schedule a customer support follow-up call</li>
                        <li>Encourage an upgrade to a longer-term contract</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    except Exception as e:
        st.error(f"⚠️ Something went wrong while making the prediction: {e}")


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
        Developed by <b>Sapna Jabeen</b><br>
        Machine Learning Internship Project<br>
        AlgoHub Software House
    </div>
    """,
    unsafe_allow_html=True,
)
