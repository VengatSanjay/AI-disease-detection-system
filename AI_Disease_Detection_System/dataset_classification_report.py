import pandas as pd
import matplotlib.pyplot as plt

from src.data_preprocessing.load_data import load_heart_data


def show_table_as_image(df, title):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center"
    )
    table.scale(1, 1.5)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    plt.title(title, pad=20)
    plt.show()


# =========================
# DIABETES DATASET REPORT
# =========================
def diabetes_dataset_report():
    df = pd.read_csv("dataset/diabetes/diabetes.csv")

    # Event column
    event_col = "Outcome"

    summary = {
        "Metric": [
            "Total Samples",
            "Age (Min)",
            "Age (Average)",
            "Age (Max)",
            "Non-Diabetic (0)",
            "Diabetic (1)",
            "Event Rate (%)"
        ],
        "Value": [
            len(df),
            df["Age"].min(),
            round(df["Age"].mean(), 2),
            df["Age"].max(),
            (df[event_col] == 0).sum(),
            (df[event_col] == 1).sum(),
            round(df[event_col].mean() * 100, 2)
        ]
    }

    summary_df = pd.DataFrame(summary)
    show_table_as_image(summary_df, "Diabetes Dataset Classification Summary")

    # Event rate bar plot
    df[event_col].value_counts().plot(
        kind="bar",
        title="Diabetes Event Distribution",
        ylabel="Count",
        xlabel="Outcome (0 = No Diabetes, 1 = Diabetes)"
    )
    plt.show()


# =========================
# HEART DATASET REPORT
# =========================
def heart_dataset_report():
    df = load_heart_data()

    event_col = "target"

    summary = {
        "Metric": [
            "Total Samples",
            "Age (Min)",
            "Age (Average)",
            "Age (Max)",
            "No Heart Disease (0)",
            "Heart Disease (1)",
            "Event Rate (%)"
        ],
        "Value": [
            len(df),
            df["age"].min(),
            round(df["age"].mean(), 2),
            df["age"].max(),
            (df[event_col] == 0).sum(),
            (df[event_col] == 1).sum(),
            round(df[event_col].mean() * 100, 2)
        ]
    }

    summary_df = pd.DataFrame(summary)
    show_table_as_image(summary_df, "Heart Disease Dataset Classification Summary")

    # Gender vs Event plot
    gender_event = pd.crosstab(df["sex"], df[event_col])
    gender_event.plot(
        kind="bar",
        title="Heart Disease by Gender",
        ylabel="Count",
        xlabel="Sex (0 = Female, 1 = Male)"
    )
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    diabetes_dataset_report()
    heart_dataset_report()
