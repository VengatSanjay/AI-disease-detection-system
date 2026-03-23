import pandas as pd

def compare_models(results_dict):
    df = pd.DataFrame(results_dict).T
    df = df.sort_values(by="F1", ascending=False)
    return df
