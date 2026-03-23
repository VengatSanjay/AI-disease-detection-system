import pandas as pd
import joblib

from src.data_preprocessing.load_data import load_heart_data
from src.data_preprocessing.feature_filter import remove_unwanted_features
from src.data_preprocessing.normalization import fit_scaler, transform_data


def verify_diabetes_normalization():
    print("\n==============================")
    print("DIABETES NORMALIZATION CHECK")
    print("==============================")

    df = pd.read_csv("dataset/diabetes/diabetes.csv")
    df = remove_unwanted_features(df)

    X = df.drop("Outcome", axis=1)

    scaler = fit_scaler(X)
    X_scaled = transform_data(scaler, X)

    print("\nMean (rounded):")
    print(X_scaled.mean().round(2))

    print("\nStd (rounded):")
    print(X_scaled.std().round(2))


def verify_heart_normalization():
    print("\n==============================")
    print("HEART DISEASE NORMALIZATION CHECK")
    print("==============================")

    df = load_heart_data()

    X = df.drop("target", axis=1)

    scaler = fit_scaler(X)
    X_scaled = transform_data(scaler, X)

    print("\nMean (rounded):")
    print(X_scaled.mean().round(2))

    print("\nStd (rounded):")
    print(X_scaled.std().round(2))


if __name__ == "__main__":
    verify_diabetes_normalization()
    verify_heart_normalization()
