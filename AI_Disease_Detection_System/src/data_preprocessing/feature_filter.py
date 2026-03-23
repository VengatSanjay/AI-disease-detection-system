# src/data_preprocessing/feature_filter.py

import pandas as pd

# Central place to control feature inclusion/exclusion
FEATURES_TO_REMOVE = [
    "Pregnancies",
    "SkinThickness"
]

def remove_unwanted_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Safely removes unwanted features if they exist.
    This function is non-destructive and pipeline-safe.
    """
    df = df.copy()

    existing_features = [f for f in FEATURES_TO_REMOVE if f in df.columns]

    if existing_features:
        df.drop(columns=existing_features, inplace=True)

    return df
