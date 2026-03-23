import pandas as pd
import os

def load_heart_data():
    path = os.path.join("dataset", "heart_disease", "heart.csv")
    df = pd.read_csv(path)
    return df

def load_diabetes_data():
    path = os.path.join("dataset", "diabetes", "diabetes.csv")
    df = pd.read_csv(path)
    return df

if __name__ == "__main__":
    heart_df = load_heart_data()
    diabetes_df = load_diabetes_data()

    print("Heart Disease Dataset Shape:", heart_df.shape)
    print("Diabetes Dataset Shape:", diabetes_df.shape)