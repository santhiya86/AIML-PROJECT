import numpy as np


def explain_record(model, df, features, row_position):
    """Return SHAP values when the installed SHAP version supports the model."""
    try:
        import shap

        matrix = df[features]
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix.iloc[[row_position]])
        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[0]
        return {"values": values.astype(float), "features": features, "error": None}
    except Exception as exc:
        return {"values": None, "features": features, "error": str(exc)}
