import pandas as pd
import warnings
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names"
)

from sklearn.model_selection import train_test_split

from src.data_preprocessing.load_data import load_heart_data
from src.data_preprocessing.clean_data import clean_heart_data
from src.data_preprocessing.feature_engineering import apply_smote
from src.data_preprocessing.normalization import fit_scaler, transform_data

from src.models.rf_model import train_rf
from src.models.xgb_model import train_xgb
from src.models.svm_model import train_svm
from src.models.save_models import save_all_models
from src.models.predict_patient import predict_patient_risk

from src.evaluation.metrics import compare_models
from src.evaluation.plots import plot_roc_pr
from src.explainability.shap_explainer import shap_explain


# 🔒 Feature order MUST match training data
FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]


def run_pipeline():
    # =========================
    # 1. Load & clean dataset
    # =========================
    df = load_heart_data()
    X, y, _ = clean_heart_data(df)

    # =========================
    # 2. Handle imbalance
    # =========================
    X, y = apply_smote(X, y)

    # =========================
    # 3. Train / Val / Test split
    # =========================
    # 70% Train, 15% Val, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # Reattach feature names
    X_train = pd.DataFrame(X_train, columns=FEATURE_ORDER)
    X_val = pd.DataFrame(X_val, columns=FEATURE_ORDER)
    X_test = pd.DataFrame(X_test, columns=FEATURE_ORDER)

    # =========================
    # 4. Normalization
    # =========================
    scaler = fit_scaler(X_train)

    X_train = transform_data(scaler, X_train)
    X_val = transform_data(scaler, X_val)
    X_test = transform_data(scaler, X_test)

    # =========================
    # 5. Train models (on TRAIN)
    # =========================
    results_val = {}
    results_test = {}

    rf_model, rf_val_metrics = train_rf(X_train, y_train, X_val, y_val)
    results_val["Random Forest"] = rf_val_metrics

    xgb_model, xgb_val_metrics = train_xgb(X_train, y_train, X_val, y_val)
    results_val["XGBoost"] = xgb_val_metrics

    svm_model, svm_val_metrics = train_svm(X_train, y_train, X_val, y_val)
    results_val["SVM"] = svm_val_metrics

    # =========================
    # 6. Evaluate on TEST set
    # =========================
    _, rf_test_metrics = train_rf(X_train, y_train, X_test, y_test)
    _, xgb_test_metrics = train_xgb(X_train, y_train, X_test, y_test)
    _, svm_test_metrics = train_svm(X_train, y_train, X_test, y_test)

    results_test["Random Forest"] = rf_test_metrics
    results_test["XGBoost"] = xgb_test_metrics
    results_test["SVM"] = svm_test_metrics

    # =========================
    # 7. Display results
    # =========================
    print("\n📊 VALIDATION SET PERFORMANCE:\n")
    print(compare_models(results_val))

    print("\n📊 TEST SET PERFORMANCE:\n")
    print(compare_models(results_test))

    # =========================
    # 8. Save best models & scaler
    # =========================
    save_all_models(rf_model, xgb_model, svm_model, scaler)

    # =========================
    # 9. ROC & PR (TEST set only)
    # =========================
    models = {
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
        "SVM": svm_model
    }
    plot_roc_pr(models, X_test, y_test)

    # =========================
    # 10. SHAP (best model – XGB)
    # =========================
    shap_explain(xgb_model, X_train, X_test)

    # =========================
    # 11. Demo patient prediction
    # =========================
    patient_example = {
        "age": 55,
        "sex": 1,
        "cp": 2,
        "trestbps": 145,
        "chol": 260,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 1,
        "oldpeak": 2.3,
        "slope": 1,
        "ca": 0,
        "thal": 2
    }

    result = predict_patient_risk(
    patient_example,
    FEATURE_ORDER,
    disease="heart"
)


    print("\n🧪 PATIENT RISK ASSESSMENT")
    print("Patient parameters:", patient_example)
    print("Predicted probability:", result["probability"])
    print("Risk score (%):", result["risk_percent"])
    print("Risk category:", result["risk_level"])


if __name__ == "__main__":
    run_pipeline()
