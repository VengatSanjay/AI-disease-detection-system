import pandas as pd
from src.data_preprocessing.load_data import load_heart_data, load_diabetes_data

def check_basic_info(df, name):
    print(f"\n===== {name} Dataset =====")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nFirst 5 Rows:")
    print(df.head())

def check_target_distribution(df, target_col):
    print("\nTarget Distribution:")
    print(df[target_col].value_counts())
    print("\nTarget Percentage:")
    print(df[target_col].value_counts(normalize=True) * 100)

if __name__ == "__main__":
    heart_df = load_heart_data()
    diabetes_df = load_diabetes_data()

    check_basic_info(heart_df, "Heart Disease")
    check_target_distribution(heart_df, "target")

    check_basic_info(diabetes_df, "Diabetes")
    check_target_distribution(diabetes_df, "Outcome")
