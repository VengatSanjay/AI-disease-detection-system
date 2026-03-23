import numpy as np
import pandas as pd
import joblib

from src.models.risk_score import get_risk_score
from src.utils.config import (
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
    SVM_MODEL_PATH,
    SCALER_PATH
)

# Diabetes paths
DIABETES_MODEL_PATH = "models_saved/diabetes_xgb_model.pkl"
DIABETES_SCALER_PATH = "models_saved/diabetes_scaler.pkl"


def predict_patient_risk(patient_data: dict, feature_order: list, disease: str):
    """
    Predict disease risk for a single patient using
    calibrated models and a unified inference pipeline.

    Parameters
    ----------
    patient_data : dict
        Patient feature dictionary
    feature_order : list
        Ordered list of features used during training
    disease : str
        'heart' or 'diabetes'
    """

    if disease not in ["heart", "diabetes"]:
        raise ValueError("Disease must be 'heart' or 'diabetes'")

    # =========================
    # Load models & scaler
    # =========================
    if disease == "heart":
        models = [
            joblib.load(RF_MODEL_PATH),
            joblib.load(XGB_MODEL_PATH),
            joblib.load(SVM_MODEL_PATH)
        ]
        scaler = joblib.load(SCALER_PATH)

    else:  # diabetes
        models = [
            joblib.load(DIABETES_MODEL_PATH)
        ]
        scaler = joblib.load(DIABETES_SCALER_PATH)

    # =========================
    # Prepare input (KEEP FEATURE NAMES)
    # =========================
    X_input = pd.DataFrame(
        [[patient_data[f] for f in feature_order]],
        columns=feature_order
    )

    # Normalize using trained scaler
    X_scaled = scaler.transform(X_input)

    # =========================
    # Model predictions
    # =========================
    probabilities = []
    model_votes = {}

    for model in models:
        prob = model.predict_proba(X_scaled)[0][1]
        probabilities.append(prob)

        _, level = get_risk_score(prob, disease=disease)
        model_votes[type(model).__name__] = level

    # =========================
    # Final ensemble decision
    # =========================
    final_probability = float(np.mean(probabilities))
    risk_percent, risk_level = get_risk_score(
        final_probability,
        disease=disease
    )

    return {
        "probability": round(final_probability, 4),
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_votes": model_votes
    }
