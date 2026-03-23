# src/data_preprocessing/normalization.py

from sklearn.preprocessing import StandardScaler
import pandas as pd
from typing import Tuple


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """
    Fit a StandardScaler ONLY on training data.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def transform_data(
    scaler: StandardScaler,
    X: pd.DataFrame
) -> pd.DataFrame:
    """
    Transform data using an already-fitted scaler.
    Preserves column names.
    """
    X_scaled = scaler.transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns)


def fit_and_transform(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Convenience function: fit scaler on train, transform train & test.
    """
    scaler = fit_scaler(X_train)
    X_train_scaled = transform_data(scaler, X_train)
    X_test_scaled = transform_data(scaler, X_test)
    return X_train_scaled, X_test_scaled, scaler
