from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data") / "IndFD-PM-DT dataset.csv"


def load_dataset(path=DATA_PATH):
    """Load and clean the source data without modifying the CSV."""
    df = pd.read_csv(path)
    df.columns = [str(column).strip() for column in df.columns]
    original_columns = len(df.columns)
    df = df.replace([np.inf, -np.inf], np.nan).drop_duplicates().copy()
    df.attrs["original_columns"] = original_columns

    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
        df["Year"] = df["Datetime"].dt.year
        df["Month"] = df["Datetime"].dt.month
        df["Day"] = df["Datetime"].dt.day
        df["Hour"] = df["Datetime"].dt.hour
        df["DayOfWeek"] = df["Datetime"].dt.dayofweek

    for column in df.columns:
        if column != "Datetime":
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.notna().mean() >= 0.8:
                df[column] = converted

    numeric_columns = df.select_dtypes(include=np.number).columns
    for column in numeric_columns:
        df[column] = df[column].fillna(df[column].median())
    for column in df.columns.difference(numeric_columns):
        if column != "Datetime":
            mode = df[column].mode(dropna=True)
            df[column] = df[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    return df.reset_index(drop=True)


def dataset_quality(df):
    return {
        "rows": len(df),
        "original_columns": df.attrs.get("original_columns", len(df.columns)),
        "processed_columns": len(df.columns),
        "duplicates_removed": 0,
        "missing_values": int(df.isna().sum().sum()),
        "numeric_columns": list(df.select_dtypes(include=np.number).columns),
        "datetime_valid": int(df["Datetime"].notna().sum()) if "Datetime" in df else 0,
    }
