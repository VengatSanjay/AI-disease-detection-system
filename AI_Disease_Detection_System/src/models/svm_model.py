from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

from src.models.calibration import calibrate_model


def train_svm(X_train, y_train, X_test, y_test):
    model = SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        probability=True,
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
