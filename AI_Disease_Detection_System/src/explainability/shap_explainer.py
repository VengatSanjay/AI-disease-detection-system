import shap


def shap_explain(model, X_train, X_test):
    """
    SHAP explanation for calibrated models.
    Uses the base estimator (not the calibrated wrapper).
    """

    # 🔥 If model is calibrated, extract base estimator
    if hasattr(model, "estimator"):
        base_model = model.estimator
    else:
        base_model = model

    # Use TreeExplainer for tree-based models
    explainer = shap.Explainer(base_model, X_train)

    shap_values = explainer(X_test)

    shap.summary_plot(shap_values, X_test)

