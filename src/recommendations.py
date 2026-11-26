import pandas as pd


def build_recommendations(df):
    recommendations = []
    if "Energy_Consumption" in df:
        threshold = df["Energy_Consumption"].quantile(0.9)
        count = int((df["Energy_Consumption"] >= threshold).sum())
        recommendations.append({"Condition": f"Energy >= {threshold:.2f}", "Detected issue": f"{count:,} high-consumption records", "Recommendation": "Review high-consumption operating periods.", "Purpose": "Reduce avoidable energy demand."})
    if "Idle_Time" in df:
        threshold = df["Idle_Time"].quantile(0.9)
        count = int((df["Idle_Time"] >= threshold).sum())
        recommendations.append({"Condition": f"Idle time >= {threshold:.2f}", "Detected issue": f"{count:,} high-idle records", "Recommendation": "Reduce unnecessary idle operation.", "Purpose": "Limit energy use while production is inactive."})
    if "Machine_Load_Percentage" in df:
        threshold = df["Machine_Load_Percentage"].quantile(0.9)
        count = int((df["Machine_Load_Percentage"] >= threshold).sum())
        recommendations.append({"Condition": f"Load >= {threshold:.2f}", "Detected issue": f"{count:,} high-load records", "Recommendation": "Review machine operating load.", "Purpose": "Prevent inefficient high-load operation."})
    if {"Machine_Utilization_Rate", "Energy_Consumption"}.issubset(df.columns):
        low = df["Machine_Utilization_Rate"].quantile(0.25)
        high = df["Energy_Consumption"].quantile(0.75)
        count = int(((df["Machine_Utilization_Rate"] <= low) & (df["Energy_Consumption"] >= high)).sum())
        recommendations.append({"Condition": f"Utilization <= {low:.2f} and energy >= {high:.2f}", "Detected issue": f"{count:,} inefficient-operation records", "Recommendation": "Investigate inefficient operation.", "Purpose": "Align energy use with productive output."})
    if "Temperature_Readings" in df:
        high = df["Temperature_Readings"].quantile(0.95)
        count = int((df["Temperature_Readings"] >= high).sum())
        recommendations.append({"Condition": f"Temperature >= {high:.2f}", "Detected issue": f"{count:,} unusual-temperature records", "Recommendation": "Inspect operating conditions.", "Purpose": "Identify thermal conditions that may precede faults."})
    return pd.DataFrame(recommendations)
