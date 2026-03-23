import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

from src.data_preprocessing.feature_filter import remove_unwanted_features
from src.data_preprocessing.normalization import fit_scaler, transform_data


def train_and_save_diabetes_model():
    # Load dataset
    df = pd.read_csv("dataset/diabetes/diabetes.csv")
    df = remove_unwanted_features(df)

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Train-test split FIRST (no leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalize using dedicated module
    scaler = fit_scaler(X_train)
    X_train_scaled = transform_data(scaler, X_train)
    X_test_scaled = transform_data(scaler, X_test)

    # Train model
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # Metrics (sanity check)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)

    print("\nDIABETES MODEL METRICS")
    print("F1:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("PR-AUC:", average_precision_score(y_test, y_prob))

    # Save model and scaler
    joblib.dump(model, "models_saved/diabetes_xgb_model.pkl")
    joblib.dump(scaler, "models_saved/diabetes_scaler.pkl")

    print("\nDiabetes model and scaler saved successfully.")
    print("FINAL FEATURES USED:", X.columns.tolist())


if __name__ == "__main__":
    train_and_save_diabetes_model()
