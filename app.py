import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #312e81, #1d4ed8, #0e7490) fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stMainBlockContainer"] {
    background: rgba(14, 17, 23, 0.88);
    border-radius: 16px;
    padding: 3rem 2.5rem;
}
h1, h2, h3, label, p, [data-testid="stMetricValue"] {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.joblib")


model = load_model()

st.title("📉 Telecom Customer Churn Predictor")
st.caption("Enter a customer's details to estimate the probability that they will leave.")

st.subheader("Customer profile")
c1, c2 = st.columns(2)
gender = c1.selectbox("Gender", ["Female", "Male"])
senior = c2.selectbox("Senior citizen", ["No", "Yes"])
partner = c1.selectbox("Has partner", ["No", "Yes"])
dependents = c2.selectbox("Has dependents", ["No", "Yes"])

st.subheader("Account")
tenure = st.slider("Tenure (months)", 0, 72, 12)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless billing", ["Yes", "No"])
payment = st.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)

st.subheader("Services")
phone = st.selectbox("Phone service", ["Yes", "No"])
if phone == "Yes":
    multiple = st.selectbox("Multiple lines", ["No", "Yes"])
else:
    multiple = "No phone service"
internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

addon_names = ["Online security", "Online backup", "Device protection", "Tech support", "Streaming TV", "Streaming movies"]
if internet == "No":
    addons = ["No internet service"] * 6
    st.info("Add-on services are not available without internet service.")
else:
    cols = st.columns(3)
    addons = [cols[i % 3].selectbox(n, ["No", "Yes"]) for i, n in enumerate(addon_names)]

st.subheader("Billing")
monthly = st.number_input("Monthly charges", 15.0, 130.0, 70.0, step=0.5)
auto_total = round(monthly * tenure, 2)
total = st.number_input("Total charges (defaults to monthly x tenure)", 0.0, 10000.0, float(auto_total), step=10.0)

if st.button("Predict churn", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": "No" if internet == "No" else internet,
        "OnlineSecurity": addons[0], "OnlineBackup": addons[1], "DeviceProtection": addons[2],
        "TechSupport": addons[3], "StreamingTV": addons[4], "StreamingMovies": addons[5],
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])
    prob = float(model.predict_proba(row)[0, 1])

    st.divider()
    st.metric("Churn probability", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if prob >= 0.65:
        st.error("High risk: this customer is likely to churn. Consider a targeted retention offer.")
    elif prob >= 0.40:
        st.warning("Medium risk: monitor this customer and consider proactive support.")
    else:
        st.success("Low risk: this customer is likely to stay.")

st.caption("Model: tuned Gradient Boosting with SMOTE, trained on the Telco Customer Churn dataset.")
