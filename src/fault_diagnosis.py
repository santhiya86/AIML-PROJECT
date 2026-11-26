from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("models") / "final_fault_diagnosis_balanced_rf.pkl"
DATA_PATH = Path("data/processed") / "IndFD-PM-DT_anomaly_detected.csv"
METRICS_PATH = Path("outputs/results/fault_diagnosis") / "held_out_test_performance_metrics.csv"
TARGET_COLUMN = "Fault_Diagnosis"
FEATURES = (
    "Vibration_Level",
    "Temperature_Readings",
    "Pressure_Data",
    "Acoustic_Signals",
    "Humidity_Levels",
    "Motor_Speed",
    "Torque_Data",
    "Energy_Consumption",
    "Production_Rate",
    "Tool_Wear_Rate",
    "Machine_Utilization_Rate",
    "Cycle_Time_Per_Operation",
    "Idle_Time",
    "Machine_Load_Percentage",
    "Ambient_Temperature",
    "Humidity",
    "Air_Quality_Index",
    "Machine_Health_Index",
    "Failure_Mode_Indicators",
    "Maintenance_Logs",
    "Previous_Fault_Occurrences",
    "Predictive_Maintenance_Scores",
    "Component_Degradation_Index",
    "Real_Time_Performance_Index",
    "Machine_Start_Stop_Events",
    "Downtime_Incidents",
    "Fault_Trigger_Timestamps",
    "Controller_Setpoints",
    "Actual_vs_Setpoint_Values",
    "Alarm_Trigger_Data",
    "Repair_Logs",
    "Spare_Part_Usage",
    "Anomaly_Scores",
    "Fault_Probability",
    "Operator_Shift_Data",
    "Quality_Control_Test_Results",
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
)


def load_fault_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if "Datetime" not in df.columns:
        raise ValueError("Fault validation data is missing required column: Datetime")
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df["Year"] = df["Datetime"].dt.year
    df["Month"] = df["Datetime"].dt.month
    df["Day"] = df["Datetime"].dt.day
    df["Hour"] = df["Datetime"].dt.hour
    df["DayOfWeek"] = df["Datetime"].dt.dayofweek
    missing = [column for column in (*FEATURES, TARGET_COLUMN) if column not in df.columns]
    if missing:
        raise ValueError(f"Fault validation data is missing required columns: {', '.join(missing)}")
    return df


def build_fault_features(df):
    missing = [column for column in FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot prepare fault features; missing columns: {', '.join(missing)}")
    matrix = df.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    if matrix.isna().any().any():
        invalid = matrix.columns[matrix.isna().any()].tolist()
        raise ValueError(f"Fault inputs contain missing or invalid numeric values: {', '.join(invalid)}")
    return matrix


def load_fault_model(path=MODEL_PATH):
    model = joblib.load(path)
    if not isinstance(model, RandomForestClassifier):
        raise TypeError(f"Expected a saved RandomForestClassifier, found {type(model).__name__}.")
    if getattr(model, "n_features_in_", None) != len(FEATURES):
        raise ValueError(
            f"Saved model expects {getattr(model, 'n_features_in_', 'unknown')} features; "
            f"the dashboard feature list contains {len(FEATURES)}."
        )
    if list(model.classes_) != [0, 1, 2, 3, 4]:
        raise ValueError(f"Unexpected fault classes in saved model: {model.classes_.tolist()}")
    return model


def load_fault_metrics(path=METRICS_PATH):
    table = pd.read_csv(path)
    if not {"Metric", "Value"}.issubset(table.columns):
        raise ValueError("Held-out metrics CSV must contain Metric and Value columns.")
    metrics = dict(zip(table["Metric"].astype(str), pd.to_numeric(table["Value"], errors="raise")))
    required = (
        "Accuracy",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1",
        "Macro F1",
    )
    missing = [metric for metric in required if metric not in metrics]
    if missing:
        raise ValueError(f"Held-out metrics CSV is missing: {', '.join(missing)}")
    return metrics


def build_fault_scaler(df):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Fault validation data is missing target column: {TARGET_COLUMN}")
    X_fault = build_fault_features(df)
    y_fault = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
    X_train, _, _, _ = train_test_split(
        X_fault,
        y_fault,
        test_size=0.20,
        random_state=42,
        stratify=y_fault,
    )
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def fault_split_counts(df):
    X_fault = build_fault_features(df)
    y_fault = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
    X_train, X_test, _, _ = train_test_split(
        X_fault,
        y_fault,
        test_size=0.20,
        random_state=42,
        stratify=y_fault,
    )
    return len(X_train), len(X_test)


def predict_faults(model, scaler, df):
    X_fault = build_fault_features(df)
    if model.n_features_in_ != X_fault.shape[1]:
        raise ValueError(
            f"Feature-count mismatch: model expects {model.n_features_in_}, "
            f"but dashboard prepared {X_fault.shape[1]}."
        )
    X_fault_scaled = scaler.transform(X_fault)
    return model.predict(X_fault_scaled)
