import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Smart Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = joblib.load("models/loan_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("🏦 Smart Loan Approval Prediction System")

st.markdown("""
Predict whether a loan application is likely to be approved using a Machine Learning model trained on historical loan application data.
""")

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("🏦 Loan Prediction System")

st.sidebar.success("✅ Model Loaded Successfully")

st.sidebar.metric("Model Accuracy", "77.24%")


st.sidebar.markdown("---")

st.sidebar.info(
"""
This application predicts loan approval based on applicant details such as income, loan amount, education, credit history, and property area.
"""
)

# --------------------------------------------------
# Input Form
# --------------------------------------------------

st.subheader("Applicant Details")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Married",
        ["Yes", "No"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0,
        value=5000.0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=1.0,
        value=150.0
    )

with col2:

    dependents = st.selectbox(
        "Dependents",
        ["0", "1", "2", "3+"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["No", "Yes"]
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0.0,
        value=0.0
    )

    loan_term = st.number_input(
        "Loan Amount Term",
        min_value=12.0,
        value=360.0
    )

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0]
    )

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

st.divider()

# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button("🔍 Predict Loan Approval", use_container_width=True):

    input_data = pd.DataFrame({
        "Gender":[gender],
        "Married":[married],
        "Dependents":[dependents],
        "Education":[education],
        "Self_Employed":[self_employed],
        "ApplicantIncome":[applicant_income],
        "CoapplicantIncome":[coapplicant_income],
        "LoanAmount":[loan_amount],
        "Loan_Amount_Term":[loan_term],
        "Credit_History":[credit_history],
        "Property_Area":[property_area]
    })

    # Encode categorical columns
    for col in label_encoders:
        if col in input_data.columns:
            input_data[col] = label_encoders[col].transform(input_data[col])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0].max() * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Congratulations! Your loan is likely to be Approved.")
    else:
        st.error("❌ Sorry! Your loan is likely to be Rejected.")

    st.metric(
        "Prediction Confidence",
        f"{probability:.2f}%"
    )

    st.progress(int(probability))

    st.markdown("---")

    st.subheader("📋 Prediction Insights")

    reasons = []

    if credit_history == 1:
        reasons.append("✅ Good credit history improves the chance of approval.")
    else:
        reasons.append("❌ Poor credit history reduces the chance of approval.")

    if applicant_income >= 5000:
        reasons.append("✅ Applicant income appears sufficient.")
    else:
        reasons.append("⚠ Applicant income is relatively low.")

    if coapplicant_income > 0:
        reasons.append("✅ Co-applicant income strengthens the application.")
    else:
        reasons.append("ℹ No co-applicant income provided.")

    if loan_amount <= 200:
        reasons.append("✅ Loan amount is within the common approval range.")
    else:
        reasons.append("⚠ Requested loan amount is comparatively high.")

    if loan_term <= 360:
        reasons.append("✅ Loan repayment period is standard.")
    else:
        reasons.append("⚠ Loan repayment period is longer than the typical term.")

    if education == "Graduate":
        reasons.append("🎓 Graduate qualification may positively support the application.")

    if self_employed == "Yes":
        reasons.append("💼 Applicant is self-employed.")

    if property_area == "Urban":
        reasons.append("🏙 Property area selected: Urban.")

    elif property_area == "Semiurban":
        reasons.append("🌳 Property area selected: Semiurban.")

    else:
        reasons.append("🌾 Property area selected: Rural.")

    for reason in reasons:
        st.write(reason)

    st.markdown("---")

    st.subheader("Submitted Details")

    st.dataframe(input_data)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Developed as part of AI Internship Week 2 | Loan Approval Prediction using Machine Learning and Streamlit"
)