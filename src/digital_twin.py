import pandas as pd


def build_state(df, scored, index, recommendation):
    row = scored.loc[index]
    return {
        "timestamp": row.get("Datetime"),
        "energy_consumption": float(row.get("Energy_Consumption", 0)),
        "production_rate": float(row.get("Production_Rate", 0)),
        "machine_load": float(row.get("Machine_Load_Percentage", 0)),
        "machine_utilization": float(row.get("Machine_Utilization_Rate", 0)),
        "temperature": float(row.get("Temperature_Readings", 0)),
        "vibration": float(row.get("Vibration_Level", 0)),
        "machine_health": float(row.get("Machine_Health_Index", 0)),
        "anomaly_status": row.get("Anomaly_Label", "Unavailable"),
        "fault_class": int(row["Fault_Diagnosis"]) if "Fault_Diagnosis" in row else "Unavailable",
        "recommendation": recommendation,
        "priority": "HIGH" if row.get("Anomaly_Label") == "Anomaly" else "ROUTINE",
    }


def selected_energy_trend(scored, index, window=80):
    ordered = scored.sort_values("Datetime").reset_index()
    position = ordered.index[ordered["index"] == index]
    if len(position) == 0:
        return pd.DataFrame()
    start = max(0, int(position[0]) - window)
    end = min(len(ordered), int(position[0]) + window + 1)
    return ordered.iloc[start:end][["Datetime", "Energy_Consumption", "Anomaly_Label"]]