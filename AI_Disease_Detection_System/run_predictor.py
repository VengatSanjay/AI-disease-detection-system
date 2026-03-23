import joblib
import pandas as pd

from src.models.risk_score import get_risk_score


# ======================
# MODEL PATHS
# ======================
HEART_MODEL_PATH = "models_saved/heart_xgb_model.pkl"
HEART_SCALER_PATH = "models_saved/heart_scaler.pkl"

DIABETES_MODEL_PATH = "models_saved/diabetes_xgb_model.pkl"
DIABETES_SCALER_PATH = "models_saved/diabetes_scaler.pkl"


# ======================
# HEART DISEASE PREDICTION
# ======================
def predict_heart_disease():
    print("\n--- HEART DISEASE INPUT ---")

    patient = {
        "age": int(input("Age: ")),
        "sex": int(input("Sex (1=Male, 0=Female): ")),
        "cp": int(input("Chest pain type (0–3): ")),
        "trestbps": int(input("Resting BP: ")),
        "chol": int(input("Cholesterol: ")),
        "fbs": int(input("Fasting blood sugar >120 (1=Yes, 0=No): ")),
        "restecg": int(input("ECG result (0–2): ")),
        "thalach": int(input("Max heart rate: ")),
        "exang": int(input("Exercise induced angina (1=Yes, 0=No): ")),
        "oldpeak": float(input("ST depression: ")),
        "slope": int(input("Slope (0–2): "))
    }

    # Load model bundle + scaler
    bundle = joblib.load(HEART_MODEL_PATH)
    model = bundle["model"]
    feature_order = bundle["features"]

    scaler = joblib.load(HEART_SCALER_PATH)

    # Enforce exact feature order
    X = pd.DataFrame([patient])
    X = X[feature_order]
    X_scaled = scaler.transform(X)

    # 🔥 CORRECT PROBABILITY SELECTION
    # In this dataset: target = 0 means HEART DISEASE
    disease_class_index = list(model.classes_).index(0)
    prob = model.predict_proba(X_scaled)[0][disease_class_index]

    risk, level = get_risk_score(prob, disease="heart")

    print("\n--- HEART DISEASE FINAL RISK ---")
    print("Probability:", round(prob, 4))
    print("Risk Score:", risk)
    print("Risk Level:", level)


# ======================
# DIABETES PREDICTION
# ======================
def predict_diabetes():
    print("\n--- DIABETES INPUT ---")

    patient = {
        "Glucose": int(input("Glucose level: ")),
        "BloodPressure": int(input("Blood Pressure: ")),
        "Insulin": int(input("Insulin: ")),
        "BMI": float(input("BMI: ")),
        "DiabetesPedigreeFunction": float(input("Diabetes Pedigree Function: ")),
        "Age": int(input("Age: "))
    }

    model = joblib.load(DIABETES_MODEL_PATH)
    scaler = joblib.load(DIABETES_SCALER_PATH)

    feature_order = [
        "Glucose",
        "BloodPressure",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    X = pd.DataFrame([patient])
    X = X[feature_order]
    X_scaled = scaler.transform(X)

    # Diabetes dataset uses 1 = disease
    prob = model.predict_proba(X_scaled)[0][1]

    risk, level = get_risk_score(prob, disease="diabetes")

    print("\n--- DIABETES FINAL RISK ---")
    print("Probability:", round(prob, 4))
    print("Risk Score:", risk)
    print("Risk Level:", level)


# ======================
# MAIN ENTRY POINT
# ======================
def main():
    print("\n🩺 MULTI-DISEASE RISK PREDICTION SYSTEM")
    print("1. Heart Disease")
    print("2. Diabetes")

    choice = input("Select disease (1/2): ")

    if choice == "1":
        predict_heart_disease()
    elif choice == "2":
        predict_diabetes()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()