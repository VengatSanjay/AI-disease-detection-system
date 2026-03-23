import streamlit as st
import joblib
import numpy as np

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Disease Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Multi-Disease Risk Prediction System")

# -------------------------------
# SIDEBAR
# -------------------------------
disease = st.sidebar.selectbox(
    "Select Disease",
    ["Heart Disease", "Diabetes"]
)

# -------------------------------
# DIABETES PREDICTION
# -------------------------------
if disease == "Diabetes":

    st.header("Diabetes Risk Prediction")

    col1, col2 = st.columns(2)

    with col1:
        glucose = st.number_input("Glucose", 0, 300)
        bp = st.number_input("Blood Pressure", 0, 200)
        insulin = st.number_input("Insulin", 0, 900)

    with col2:
        bmi = st.number_input("BMI", 0.0, 70.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
        age = st.number_input("Age", 1, 120)

    if st.button("Predict Diabetes Risk"):

        model = joblib.load("models_saved/diabetes_xgb_model.pkl")
        scaler = joblib.load("models_saved/diabetes_scaler.pkl")

        X = np.array([[glucose, bp, insulin, bmi, dpf, age]])
        X = scaler.transform(X)

        prob = model.predict_proba(X)[0][1]
        percent = round(prob * 100, 2)

        if percent < 30:
            level = "🟢 Low Risk"
        elif percent < 60:
            level = "🟡 Moderate Risk"
        else:
            level = "🔴 High Risk"

        st.success(f"Probability: {percent}%")
        st.write(f"Risk Level: {level}")


# -------------------------------
# HEART DISEASE PREDICTION
# -------------------------------
elif disease == "Heart Disease":

    st.header("Heart Disease Risk Prediction")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120)
        sex = st.selectbox("Sex", [0, 1])
        cp = st.number_input("Chest Pain Type (0-3)", 0, 3)
        trestbps = st.number_input("Resting BP", 0, 200)
        chol = st.number_input("Cholesterol", 0, 600)
        fbs = st.selectbox("Fasting Blood Sugar >120", [0, 1])

    with col2:
        restecg = st.number_input("Rest ECG (0-2)", 0, 2)
        thalach = st.number_input("Max Heart Rate", 0, 220)
        exang = st.selectbox("Exercise Angina", [0, 1])
        oldpeak = st.number_input("ST Depression", 0.0, 10.0)
        slope = st.number_input("Slope (0-2)", 0, 2)
        ca = st.number_input("Major Vessels (0-4)", 0, 4)
        thal = st.number_input("Thal (1-3)", 1, 3)

    if st.button("Predict Heart Disease Risk"):

        model = joblib.load("models_saved/xgb_model.pkl")
        scaler = joblib.load("models_saved/scaler.pkl")

        X = np.array([[age, sex, cp, trestbps, chol,
                       fbs, restecg, thalach, exang,
                       oldpeak, slope, ca, thal]])

        X = scaler.transform(X)

        prob = model.predict_proba(X)[0][1]
        percent = round(prob * 100, 2)

        if percent < 30:
            level = "🟢 Low Risk"
        elif percent < 60:
            level = "🟡 Moderate Risk"
        else:
            level = "🔴 High Risk"

        st.success(f"Probability: {percent}%")
        st.write(f"Risk Level: {level}")