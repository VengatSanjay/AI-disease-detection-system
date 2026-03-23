from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

from src.models.calibration import calibrate_model


def train_xgb(X_train, y_train, X_test, y_test):
    model = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    # 🔥 CALIBRATION
    model = calibrate_model(model, X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob)
    }

    return model, metrics
