def get_risk_score(probability, disease="heart"):
    """
    Convert calibrated probability into a clinical risk category.

    NOTE:
    These thresholds are calibrated-model aware.
    Do NOT use old uncalibrated thresholds with this file.
    """

    prob = float(probability)
    risk_percent = round(prob * 100, 2)

    # =========================
    # HEART DISEASE
    # =========================
    if disease == "heart":
        # Calibrated probability ranges (empirically stable)
        if prob < 0.25:
            return risk_percent, "Low Risk"
        elif prob < 0.50:
            return risk_percent, "Moderate Risk"
        else:
            return risk_percent, "High Risk"

    # =========================
    # DIABETES
    # =========================
    elif disease == "diabetes":
        # Diabetes probabilities tend to be lower after calibration
        if prob < 0.20:
            return risk_percent, "Low Risk"
        elif prob < 0.45:
            return risk_percent, "Moderate Risk"
        else:
            return risk_percent, "High Risk"

    else:
        raise ValueError("Invalid disease type. Use 'heart' or 'diabetes'.")
