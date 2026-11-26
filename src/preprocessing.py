import numpy as np
import pandas as pd

LEAKAGE_COLUMNS = {
    "Anomaly_Scores",
    "Fault_Probability",
    "Fault_Diagnosis",
    "Maintenance_Logs",
    "Repair_Logs",
}


def numeric_feature_columns(df, target=None):
    excluded = LEAKAGE_COLUMNS | ({target} if target else set())
    columns = []
    for column in df.select_dtypes(include=np.number).columns:
        if column not in excluded and df[column].nunique(dropna=True) > 1:
            columns.append(column)
    return columns


def feature_matrix(df, features):
    matrix = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    return matrix.replace([np.inf, -np.inf], np.nan).fillna(matrix.median()).fillna(0.0)
