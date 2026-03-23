import joblib
from src.utils.config import (
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
    SVM_MODEL_PATH,
    SCALER_PATH
)

def save_all_models(rf, xgb, svm, scaler):
    joblib.dump(rf, RF_MODEL_PATH)
    joblib.dump(xgb, XGB_MODEL_PATH)
    joblib.dump(svm, SVM_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("Models and scaler saved successfully.")
