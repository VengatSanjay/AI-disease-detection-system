import pandas as pd
from sklearn.calibration import CalibratedClassifierCV


def calibrate_model(model, X_train, y_train, method="isotonic"):
    """
    Calibrate model probabilities so outputs are comparable
    across different classifiers.

    Ensures feature names are preserved to avoid sklearn warnings.
    """

    # 🔒 Ensure X_train is a DataFrame with feature names
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)

    calibrated_model = CalibratedClassifierCV(
        estimator=model,   # sklearn >= 1.2
        method=method,
        cv=5
    )

    calibrated_model.fit(X_train, y_train)

    return calibrated_model

