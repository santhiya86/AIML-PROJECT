from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

from .preprocessing import feature_matrix, numeric_feature_columns

MODEL_PATH = Path("models") / "isolation_forest.joblib"


def fit_or_load_anomaly_model(df, contamination=0.05):
    features = numeric_feature_columns(df)
    if not features:
        raise ValueError("No valid numeric features are available for Isolation Forest.")
    if MODEL_PATH.exists():
        payload = joblib.load(MODEL_PATH)
        if payload.get("features") == features and payload.get("contamination") == contamination:
            return payload["model"], features

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(feature_matrix(df, features))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "contamination": contamination}, MODEL_PATH)
    return model, features


def score_anomalies(df, model, features):
    scored = df.copy()
    matrix = feature_matrix(scored, features)
    predictions = model.predict(matrix)
    scored["Anomaly_Label"] = pd.Series(predictions, index=scored.index).map({1: "Normal", -1: "Anomaly"})
    scored["Anomaly_Score_Model"] = -model.decision_function(matrix)
    return scored

