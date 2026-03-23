import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from xgboost import XGBClassifier


# 🔒 HEART FEATURES (NO LEAKAGE FEATURES)
HEART_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope"
]


def train_and_save_heart_model():
    # ======================
    # Load dataset
    # ======================
    df = pd.read_csv("dataset/heart_disease/heart.csv")

    # 🚨 CRITICAL FIX: REMOVE DUPLICATES
    df = df.drop_duplicates().reset_index(drop=True)

    X = df[HEART_FEATURES]
    y = df["target"]

    # ======================
    # Train / Test split
    # ======================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # ======================
    # Normalization (NO LEAKAGE)
    # ======================
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ======================
    # MODEL (NOT TOO STRONG)
    # ======================
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # ======================
    # Evaluation
    # ======================
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)

    print("\nHEART DISEASE MODEL METRICS (FIXED)")
    print("F1 Score :", round(f1_score(y_test, y_pred), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 4))
    print("PR-AUC   :", round(average_precision_score(y_test, y_prob), 4))

    # ======================
    # Save model + features
    # ======================
    joblib.dump(
        {
            "model": model,
            "features": HEART_FEATURES
        },
        "models_saved/heart_xgb_model.pkl"
    )

    joblib.dump(scaler, "models_saved/heart_scaler.pkl")

    print("\nHeart disease model saved successfully.")


if __name__ == "__main__":
    train_and_save_heart_model()
