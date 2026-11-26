import pandas as pd


def hourly_energy(df):
    if "Datetime" not in df or "Energy_Consumption" not in df:
        return pd.DataFrame()
    data = df.dropna(subset=["Datetime"]).copy()
    data["Hour"] = data["Datetime"].dt.hour
    return data.groupby("Hour", as_index=False)["Energy_Consumption"].mean()


def shift_energy(df):
    if "Operator_Shift_Data" not in df or "Energy_Consumption" not in df:
        return pd.DataFrame()
    return df.groupby("Operator_Shift_Data", as_index=False)["Energy_Consumption"].mean()


def day_of_week_energy(df):
    if "Datetime" not in df or "Energy_Consumption" not in df:
        return pd.DataFrame()
    data = df.dropna(subset=["Datetime"]).copy()
    data["DayOfWeek"] = data["Datetime"].dt.dayofweek
    result = data.groupby("DayOfWeek", as_index=False)["Energy_Consumption"].mean()
    result["Day"] = result["DayOfWeek"].map({0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"})
    return result


def monthly_energy(df):
    if "Datetime" not in df or "Energy_Consumption" not in df:
        return pd.DataFrame()
    data = df.dropna(subset=["Datetime"]).copy()
    data["Month"] = data["Datetime"].dt.month
    return data.groupby("Month", as_index=False)["Energy_Consumption"].mean()


def observations(df):
    result = []
    if "Energy_Consumption" in df:
        high = df["Energy_Consumption"].quantile(0.9)
        result.append(f"The upper 10% of records consume at least {high:.2f} energy units.")
    if {"Energy_Consumption", "Production_Rate"}.issubset(df.columns):
        corr = df[["Energy_Consumption", "Production_Rate"]].corr().iloc[0, 1]
        result.append(f"Energy and production have a {corr:.2f} Pearson correlation.")
    if {"Energy_Consumption", "Machine_Utilization_Rate"}.issubset(df.columns):
        corr = df[["Energy_Consumption", "Machine_Utilization_Rate"]].corr().iloc[0, 1]
        result.append(f"Energy and utilization have a {corr:.2f} Pearson correlation.")
    if "Idle_Time" in df:
        result.append(f"Median idle time is {df['Idle_Time'].median():.2f}; the 90th percentile is {df['Idle_Time'].quantile(0.9):.2f}.")
    return result
