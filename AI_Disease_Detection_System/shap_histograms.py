import joblib
import shap
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV


# ===============================
# HEART DISEASE – SHAP HISTOGRAM
# ===============================
def shap_heart_histogram():
    print("\nGenerating SHAP histogram for HEART DISEASE...")

    # Load model bundle
    bundle = joblib.load("models_saved/heart_xgb_model.pkl")
    model = bundle["model"]
    feature_order = bundle["features"]

    # Load scaler
    scaler = joblib.load("models_saved/heart_scaler.pkl")

    # Load dataset
    df = pd.read_csv("dataset/heart_disease/heart.csv")
    X = df[feature_order]
    X_scaled = scaler.transform(X)

    # 🔍 HANDLE BOTH CALIBRATED & NON-CALIBRATED MODELS
    if isinstance(model, CalibratedClassifierCV):
        print("Detected calibrated heart model — unwrapping for SHAP")
        base_model = model.calibrated_classifiers_[0].estimator
    else:
        print("Detected raw XGBoost heart model — using directly for SHAP")
        base_model = model

    # SHAP TreeExplainer
    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_scaled)

    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        show=True
    )


# ===============================
# DIABETES – SHAP HISTOGRAM
# ===============================
def shap_diabetes_histogram():
    print("\nGenerating SHAP histogram for DIABETES...")

    model = joblib.load("models_saved/diabetes_xgb_model.pkl")
    scaler = joblib.load("models_saved/diabetes_scaler.pkl")

    feature_order = [
        "Glucose",
        "BloodPressure",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    df = pd.read_csv("dataset/diabetes/diabetes.csv")
    X = df[feature_order]
    X_scaled = scaler.transform(X)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)

    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        show=True
    )


# ===============================
# MAIN ENTRY
# ===============================
if __name__ == "__main__":
    shap_heart_histogram()
    shap_diabetes_histogram()
