from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from src.anomaly_detection import fit_or_load_anomaly_model, score_anomalies
from src.data_loader import dataset_quality, load_dataset
from src.digital_twin import build_state, selected_energy_trend
from src.explainability import explain_record
from src.fault_diagnosis import (
    MODEL_PATH,
    TARGET_COLUMN,
    build_fault_features,
    build_fault_scaler,
    fault_split_counts,
    load_fault_data,
    load_fault_metrics,
    load_fault_model,
    predict_faults,
)
from src.recommendations import build_recommendations
from src.savings import estimated_saving
from src.usage_analysis import day_of_week_energy, hourly_energy, monthly_energy, observations, shift_energy

st.set_page_config(page_title="Energy Twin | IEEE Dashboard", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#102a43; --muted:#627d98; --teal:#087f8c; --mint:#dff6f0; --orange:#f08c46; --line:#d9e2ec; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color:var(--ink); letter-spacing:0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#102a43 0%,#163f5d 100%); }
[data-testid="stSidebar"] * { color:#e8f1f5 !important; }
[data-testid="stSidebar"] .stRadio label { padding:8px 0; }
.hero { background:linear-gradient(115deg,#102a43 0%,#087f8c 62%,#35a88f 100%); border-radius:14px; padding:28px 32px; color:white; margin-bottom:24px; }
.hero h1 { color:white; margin:0 0 8px; font-size:2.25rem; }
.hero p { margin:0; color:#d9f4ef; font-size:1.04rem; }
.kpi { background:#fff; border:1px solid var(--line); border-left:5px solid var(--teal); border-radius:10px; padding:17px 18px; min-height:108px; box-shadow:0 4px 14px rgba(16,42,67,.06); }
.kpi .label { color:var(--muted); font-size:.82rem; text-transform:uppercase; letter-spacing:.07em; font-weight:600; }
.kpi .value { color:var(--ink); font-family:'Space Grotesk'; font-size:1.65rem; font-weight:700; margin-top:7px; }
.workflow { display:flex; gap:8px; flex-wrap:wrap; align-items:stretch; margin:18px 0 28px; }
.step { background:#f0fbf8; border:1px solid #b8e5db; color:#075e68; border-radius:8px; padding:12px 14px; font-weight:600; flex:1 1 120px; text-align:center; }
.arrow { color:var(--orange); font-size:1.5rem; align-self:center; }
.section-label { color:var(--teal); font-size:.78rem; text-transform:uppercase; letter-spacing:.1em; font-weight:700; margin-bottom:4px; }
.notice { background:#fff8ef; border:1px solid #f6c78d; border-radius:8px; padding:14px 16px; color:#7c4a03; }
.twin-shell { display:flex; gap:22px; align-items:center; background:linear-gradient(135deg,#102a43,#087f8c); border-radius:14px; padding:22px; margin:14px 0 20px; color:white; }
.machine-core { width:190px; height:190px; border:2px solid #9de0d2; border-radius:18px; display:flex; flex-direction:column; justify-content:center; align-items:center; gap:8px; background:rgba(255,255,255,.08); }
.machine-ring { width:72px; height:72px; border:8px solid #f6c78d; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:2rem; color:#f6c78d; }
.machine-core span { color:#f6c78d; font-size:.8rem; letter-spacing:.12em; font-weight:700; }
.twin-signals { display:grid; grid-template-columns:repeat(2,minmax(130px,1fr)); gap:12px; flex:1; }
.twin-signals div { background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.2); border-radius:8px; padding:13px; }
.twin-signals b, .twin-signals small { display:block; color:#bdece3; font-size:.72rem; letter-spacing:.08em; }
.twin-signals strong { display:block; font-family:'Space Grotesk'; font-size:1.3rem; margin:5px 0; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset()

@st.cache_resource(show_spinner="Training or loading the Isolation Forest...")
def get_anomaly_results(df, contamination=0.05):
    model, features = fit_or_load_anomaly_model(df, contamination)
    return score_anomalies(df, model, features), model, features

@st.cache_data(show_spinner=False)
def get_fault_validation_data():
    return load_fault_data()

@st.cache_resource(show_spinner=False)
def get_original_fault_model():
    return load_fault_model()

@st.cache_resource(show_spinner="Preparing the fault-model feature scaler...")
def get_fault_scaler():
    return build_fault_scaler(get_fault_validation_data())

@st.cache_data(show_spinner="Generating fault diagnosis predictions...")
def get_fault_predictions(_model, _scaler, validation_data):
    return predict_faults(_model, _scaler, validation_data)

@st.cache_data(show_spinner=False)
def get_original_fault_metrics():
    return load_fault_metrics()

def fmt(value, digits=2):
    return f"{value:,.{digits}f}"

def kpi(label, value):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div></div>', unsafe_allow_html=True)

def header(title, subtitle):
    st.markdown(f'<div class="section-label">AI ENERGY TWIN</div><h1>{title}</h1><p style="color:#627d98;margin-top:-12px">{subtitle}</p>', unsafe_allow_html=True)

def plotly_chart(fig, height=350):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10,r=10,t=42,b=10), font=dict(family="DM Sans"), legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)

def scatter(df, x, title):
    if x not in df.columns or "Energy_Consumption" not in df.columns:
        st.warning(f"The required column for {title} is unavailable.")
        return
    plotly_chart(px.scatter(df.sample(min(5000, len(df)), random_state=42), x=x, y="Energy_Consumption", color="Anomaly_Label" if "Anomaly_Label" in df else None, title=title, opacity=.62), 320)

def overview(df, scored, saving, fault_metrics):
    st.markdown('<div class="hero"><h1>AI-Driven Energy Monitoring</h1><p>Digital Twin Visualization for operational awareness, anomaly intelligence, and optimization decisions.</p></div>', unsafe_allow_html=True)
    anomaly_count = int((scored["Anomaly_Label"] == "Anomaly").sum())
    fault_accuracy = fault_metrics["Accuracy"]
    cards = [("Total Records", f"{len(df):,}"), ("Original Features", f"{dataset_quality(df)['original_columns']}"), ("Total Energy", fmt(df["Energy_Consumption"].sum())), ("Detected Anomalies", f"{anomaly_count:,}"), ("Anomaly Rate", f"{anomaly_count / max(len(df),1) * 100:.2f}%"), ("Fault Classes", f"{df['Fault_Diagnosis'].nunique()}" if "Fault_Diagnosis" in df else "Unavailable"), ("Fault Accuracy", f"{fault_accuracy * 100:.2f}%"), ("Potential Saving", fmt(saving["potential"]))]
    for start in range(0, len(cards), 4):
        cols = st.columns(min(4, len(cards)-start))
        for col, (label, value) in zip(cols, cards[start:start+4]):
            with col: kpi(label, value)
        st.write("")
    st.subheader("Project workflow")
    steps = ["Dataset", "Preprocessing", "Isolation Forest", "Anomaly Detection", "SHAP Explainability", "Usage Pattern Analysis", "Rule-Based Recommendations", "Estimated Potential Energy Saving", "Random Forest Fault Diagnosis", "Digital Twin State Construction", "Digital Twin Visualization"]
    st.markdown('<div class="workflow">' + ''.join(f'<div class="step">{step}</div><div class="arrow">→</div>' for step in steps[:-1]) + f'<div class="step">{steps[-1]}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Energy and anomaly signal")
        trend = scored.dropna(subset=["Datetime"]).sort_values("Datetime").copy()
        trend["Energy rolling mean"] = trend["Energy_Consumption"].rolling(max(24, min(240, len(trend)//30)), min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend["Datetime"], y=trend["Energy rolling mean"], name="Rolling energy", line=dict(color="#087f8c", width=2)))
        fig.add_trace(go.Scatter(x=trend.loc[trend["Anomaly_Label"] == "Anomaly", "Datetime"], y=trend.loc[trend["Anomaly_Label"] == "Anomaly", "Energy_Consumption"], mode="markers", name="Anomaly", marker=dict(color="#f08c46", size=6)))
        plotly_chart(fig, 330)
    with right:
        st.subheader("Data quality")
        quality_info = dataset_quality(df)
        quality = pd.DataFrame({"Metric": ["Rows after cleaning", "Original CSV features", "Processed columns", "Missing values", "Duplicate rows removed", "Valid timestamps"], "Value": [f"{quality_info['rows']:,}", quality_info["original_columns"], quality_info["processed_columns"], quality_info["missing_values"], "Handled during load", quality_info["datetime_valid"]]})
        st.dataframe(quality, hide_index=True, use_container_width=True)
        st.caption("Source: data/IndFD-PM-DT dataset.csv. Original data is read-only; cleaning is performed in memory.")

def energy_page(df, scored):
    header("Energy monitoring", "Explore energy intensity against time, output, loading, utilization, and idle operation.")
    trend = df.dropna(subset=["Datetime"]).sort_values("Datetime")
    plotly_chart(px.line(trend, x="Datetime", y="Energy_Consumption", title="Energy consumption over time", labels={"Energy_Consumption":"Energy consumption"}), 360)
    c1, c2 = st.columns(2)
    with c1: scatter(scored, "Production_Rate", "Energy vs production rate")
    with c2: scatter(scored, "Machine_Load_Percentage", "Energy vs machine load")
    c3, c4 = st.columns(2)
    with c3: scatter(scored, "Machine_Utilization_Rate", "Energy vs machine utilization")
    with c4: scatter(scored, "Idle_Time", "Energy vs idle time")

def anomaly_page(scored, features):
    header("Anomaly detection", "Isolation Forest identifies abnormal combinations of numeric sensor and operational signals.")
    st.caption(f"Leakage-safe model features: {len(features)} numeric columns. Excluded output fields are never model inputs.")
    status = st.columns(4)
    anomaly_count = int((scored["Anomaly_Label"] == "Anomaly").sum())
    for col, label, value in zip(status, ["Total records", "Normal records", "Anomaly records", "Anomaly rate"], [len(scored), len(scored)-anomaly_count, anomaly_count, f"{anomaly_count/len(scored)*100:.2f}%"]):
        with col: kpi(label, f"{value:,}" if isinstance(value, int) else value)
    with st.expander("Filters", expanded=True):
        f1, f2 = st.columns(2)
        selected_status = f1.multiselect("Anomaly status", ["Normal", "Anomaly"], default=["Normal", "Anomaly"])
        date_min, date_max = scored["Datetime"].min().date(), scored["Datetime"].max().date()
        selected_dates = f2.date_input("Date range", (date_min, date_max), min_value=date_min, max_value=date_max)
    filtered = scored[scored["Anomaly_Label"].isin(selected_status)].copy()
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        filtered = filtered[(filtered["Datetime"].dt.date >= selected_dates[0]) & (filtered["Datetime"].dt.date <= selected_dates[1])]
    if filtered.empty:
        st.warning("No records match the selected filters.")
        return
    c1, c2 = st.columns(2)
    with c1:
        timeline = filtered.assign(Date=filtered["Datetime"].dt.date).groupby(["Date", "Anomaly_Label"]).size().reset_index(name="Records")
        plotly_chart(px.bar(timeline, x="Date", y="Records", color="Anomaly_Label", title="Anomaly timeline", color_discrete_map={"Normal":"#9fb3c8", "Anomaly":"#f08c46"}), 330)
    with c2:
        plotly_chart(px.histogram(filtered, x="Anomaly_Score_Model", color="Anomaly_Label", title="Model anomaly score distribution", nbins=45, color_discrete_map={"Normal":"#087f8c", "Anomaly":"#f08c46"}), 330)
    st.subheader("Anomaly records")
    anomalies = filtered[filtered["Anomaly_Label"] == "Anomaly"].sort_values("Anomaly_Score_Model", ascending=False)
    st.dataframe(anomalies.head(500), use_container_width=True, hide_index=True)

def shap_page(scored, model, features):
    header("SHAP explainability", "Inspect the feature contributions behind an individual anomalous Isolation Forest decision.")
    anomalies = scored[scored["Anomaly_Label"] == "Anomaly"].reset_index(drop=True)
    if anomalies.empty:
        st.warning("No anomalous records are available to explain.")
        return
    options = list(range(len(anomalies)))
    selected = st.selectbox("Select anomalous record", options, format_func=lambda i: f"Record {i+1} | {anomalies.iloc[i]['Datetime']} | score {anomalies.iloc[i]['Anomaly_Score_Model']:.4f}")
    result = explain_record(model, anomalies, features, selected)
    if result["values"] is None:
        st.warning(f"SHAP could not explain this record with the installed SHAP/model combination: {result['error']}")
        st.info("The anomaly model remains available; update SHAP if you need local explanations in this environment.")
        return
    shap_df = pd.DataFrame({"Feature": features, "SHAP value": result["values"]}).assign(Absolute=lambda x: x["SHAP value"].abs()).sort_values("Absolute", ascending=False).head(12)
    c1, c2 = st.columns([1.25, 1])
    with c1: plotly_chart(px.bar(shap_df.sort_values("SHAP value"), x="SHAP value", y="Feature", orientation="h", title="Top contributing features", color="SHAP value", color_continuous_scale=["#087f8c", "#f08c46"]), 420)
    with c2:
        st.subheader("Selected record")
        st.dataframe(anomalies.iloc[[selected]][["Datetime", "Anomaly_Label", "Anomaly_Score_Model"] + features].T.rename(columns={selected:"Value"}), use_container_width=True)
        top = shap_df.iloc[0]
        direction = "increased" if top["SHAP value"] > 0 else "decreased"
        st.markdown(f'<div class="notice"><strong>Model explanation:</strong> {top["Feature"]} was the strongest contribution and {direction} this record\'s unusualness relative to the learned operating population.</div>', unsafe_allow_html=True)

def usage_page(df):
    header("Usage pattern analysis", "Find recurring demand patterns and relationships that guide operational decisions.")
    c1, c2, c3 = st.columns(3)
    with c1:
        hourly = hourly_energy(df)
        if hourly.empty: st.warning("Hourly analysis requires Datetime and Energy_Consumption.")
        else: plotly_chart(px.bar(hourly, x="Hour", y="Energy_Consumption", title="Average energy by hour"), 310)
    with c2:
        daily = day_of_week_energy(df)
        if daily.empty: st.warning("Day-of-week analysis requires Datetime and Energy_Consumption.")
        else: plotly_chart(px.bar(daily, x="Day", y="Energy_Consumption", title="Average energy by day of week"), 310)
    with c3:
        monthly = monthly_energy(df)
        if monthly.empty: st.warning("Monthly analysis requires Datetime and Energy_Consumption.")
        else: plotly_chart(px.line(monthly, x="Month", y="Energy_Consumption", markers=True, title="Average energy by month"), 310)
    c4, c5, c6 = st.columns(3)
    with c4:
        shifts = shift_energy(df)
        if shifts.empty: st.warning("Shift analysis requires Operator_Shift_Data and Energy_Consumption.")
        else: plotly_chart(px.bar(shifts, x="Operator_Shift_Data", y="Energy_Consumption", title="Average energy by operator shift"), 310)
    with c5: scatter(df, "Production_Rate", "Energy vs production")
    with c6: scatter(df, "Machine_Load_Percentage", "Energy vs machine load")
    c7, c8 = st.columns(2)
    with c7: scatter(df, "Machine_Utilization_Rate", "Energy vs utilization")
    with c8: scatter(df, "Idle_Time", "Energy vs idle time")
    st.subheader("Dynamic observations")
    for item in observations(df): st.markdown(f"- {item}")

def fault_page(df):
    header("Fault diagnosis", "Predictions from the original saved IEEE AIML fault diagnosis model.")
    try:
        validation_data = get_fault_validation_data()
        model = get_original_fault_model()
        scaler = get_fault_scaler()
        predictions = get_fault_predictions(model, scaler, validation_data)
        metrics = get_original_fault_metrics()
        X_fault = build_fault_features(validation_data)
    except Exception as exc:
        st.error(f"Fault diagnosis could not load or predict: {type(exc).__name__}: {exc}")
        return

    y_fault = pd.to_numeric(validation_data[TARGET_COLUMN], errors="raise")
    training_samples, test_samples = fault_split_counts(validation_data)
    st.subheader("Fault Diagnosis Model")
    st.markdown("**Random Forest (Balanced Class Weight)**")
    model_details = st.columns(4)
    for col, label, value in zip(
        model_details,
        ["Trees", "Features", "Training Samples", "Test Samples"],
        [model.n_estimators, model.n_features_in_, f"{training_samples:,}", f"{test_samples:,}"],
    ):
        with col:
            kpi(label, str(value))

    st.subheader("Original Held-Out Test Performance")
    metric_columns = st.columns(5)
    for col, label in zip(
        metric_columns,
        ["Accuracy", "Weighted Precision", "Weighted Recall", "Weighted F1", "Macro F1"],
    ):
        with col:
            kpi(label, f"{metrics[label]:.2%}")

    st.caption("Predictions are generated using the original saved fault diagnosis model from the IEEE AIML project.")
    st.caption(f"Model file: {MODEL_PATH.as_posix()}. Classes: {', '.join(str(int(value)) for value in model.classes_)}.")

    selected_row = st.number_input(
        "Validation record index",
        min_value=0,
        max_value=len(validation_data) - 1,
        value=0,
        step=1,
    )
    actual_value = int(y_fault.iloc[int(selected_row)])
    predicted_value = int(predictions[int(selected_row)])
    actual_col, prediction_col = st.columns(2)
    with actual_col:
        kpi("Actual Fault Diagnosis", str(actual_value))
    with prediction_col:
        kpi("Predicted Fault Diagnosis", str(predicted_value))

    distribution = y_fault.value_counts().sort_index().rename_axis("Fault Class").reset_index(name="Records")
    plotly_chart(px.bar(distribution, x="Fault Class", y="Records", title="Fault class distribution"), 330)
    preview = validation_data[["Datetime", TARGET_COLUMN]].copy().rename(columns={TARGET_COLUMN: "Actual Fault Diagnosis"})
    preview["Predicted Fault Diagnosis"] = predictions
    st.dataframe(preview.head(250), use_container_width=True, hide_index=True)
    with st.expander("Exact 41-feature input order"):
        st.dataframe(pd.DataFrame({"Position": range(1, X_fault.shape[1] + 1), "Feature": X_fault.columns}), use_container_width=True, hide_index=True)

def recommendations_page(df):
    header("Rule-based recommendations", "Recommendations are generated from quantiles and relationships observed in the actual dataset.")
    recs = build_recommendations(df)
    if recs.empty: st.warning("No recommendation rules could be evaluated with the available columns.")
    else: st.dataframe(recs, use_container_width=True, hide_index=True)


def digital_twin_page(df, scored):
    header("Digital Twin state", "Data-Driven Digital Twin State. This is a historical analytical representation, not live physical-machine synchronization.")
    anomalies = scored[scored["Anomaly_Label"] == "Anomaly"]
    options = anomalies.index.tolist() if not anomalies.empty else scored.index.tolist()
    selected = st.selectbox("Select an analyzed machine observation", options, format_func=lambda index: f"Record {index + 1} | {scored.loc[index, 'Datetime']} | {scored.loc[index, 'Anomaly_Label']}")
    row = scored.loc[selected]
    priority = "HIGH" if row["Anomaly_Label"] == "Anomaly" else "ROUTINE"
    recommendation = "Review high-consumption or unusual operating conditions." if priority == "HIGH" else "Continue routine monitoring of this operating condition."
    state = build_state(df, scored, selected, recommendation)
    energy_status = "HIGH ENERGY" if state["energy_consumption"] >= df["Energy_Consumption"].quantile(.9) else "NORMAL ENERGY"
    machine_condition = "HIGH LOAD" if state["machine_load"] >= df["Machine_Load_Percentage"].quantile(.9) else "NORMAL LOAD"
    cards = [("Machine State", state["anomaly_status"].upper()), ("Energy Status", energy_status), ("Fault Status", f"CLASS {state['fault_class']}"), ("Priority", state["priority"])]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, cards):
        with col: kpi(label, value)
    st.markdown(f'<div class="twin-shell"><div class="machine-core"><div class="machine-ring">⚙</div><strong>INDUSTRIAL MACHINE</strong><span>{state["anomaly_status"].upper()}</span></div><div class="twin-signals"><div><b>ENERGY</b><strong>{state["energy_consumption"]:,.2f}</strong><small>{energy_status}</small></div><div><b>LOAD</b><strong>{state["machine_load"]:,.2f}</strong><small>{machine_condition}</small></div><div><b>HEALTH</b><strong>{state["machine_health"]:,.2f}</strong><small>Machine health index</small></div><div><b>FAULT</b><strong>CLASS {state["fault_class"]}</strong><small>Observed target state</small></div></div></div>', unsafe_allow_html=True)
    trend = selected_energy_trend(scored, selected)
    if not trend.empty:
        fig = px.line(trend, x="Datetime", y="Energy_Consumption", color="Anomaly_Label", markers=True, title="Selected state energy context", color_discrete_map={"Normal": "#087f8c", "Anomaly": "#f08c46"})
        fig.add_vline(x=state["timestamp"], line_dash="dash", line_color="#102a43", annotation_text="Selected state")
        plotly_chart(fig, 340)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=state["energy_consumption"], title={"text": "Selected energy consumption"}, gauge={"axis": {"range": [0, max(df["Energy_Consumption"].quantile(.99), state["energy_consumption"])]}, "bar": {"color": "#087f8c"}, "steps": [{"range": [0, df["Energy_Consumption"].quantile(.9)], "color": "#dff6f0"}, {"range": [df["Energy_Consumption"].quantile(.9), max(df["Energy_Consumption"].quantile(.99), state["energy_consumption"])], "color": "#fff0df"}]}))
        plotly_chart(fig, 300)
    with c2:
        twin_df = pd.DataFrame({"State signal": ["Timestamp", "Energy consumption", "Production rate", "Machine load", "Machine utilization", "Temperature", "Vibration", "Machine health", "Anomaly status", "Fault class", "Recommendation", "Priority"], "Value": [state["timestamp"], state["energy_consumption"], state["production_rate"], state["machine_load"], state["machine_utilization"], state["temperature"], state["vibration"], state["machine_health"], state["anomaly_status"], f"Class {state['fault_class']}", state["recommendation"], state["priority"]]})
        st.dataframe(twin_df, use_container_width=True, hide_index=True)
    st.markdown(f'<div class="notice"><strong>OPERATING CONDITION:</strong> {machine_condition}<br><strong>RECOMMENDATION:</strong> {state["recommendation"]}<br><strong>STATUS:</strong> {state["anomaly_status"].upper()} | <strong>FAULT CLASS:</strong> {state["fault_class"]}</div>', unsafe_allow_html=True)

def saving_page(df, saving):
    header("Estimated energy saving", "A transparent scenario estimate based on the project's target potential, not a measured outcome.")
    cols = st.columns(3)
    for col, label, value in zip(cols, ["Total energy consumption", "Estimated saving percentage", "Estimated potential saving"], [fmt(saving["total"]), f"{saving['rate']*100:.0f}%", fmt(saving["potential"])]):
        with col: kpi(label, value)
    st.markdown('<div class="notice"><strong>Estimated only - not actual measured energy savings.</strong><br>7% represents estimated potential energy saving based on identified inefficient usage patterns. It is not actual measured energy saving.</div>', unsafe_allow_html=True)
    if "Energy_Consumption" in df:
        st.subheader("Energy distribution used in the estimate")
        plotly_chart(px.histogram(df, x="Energy_Consumption", nbins=60, title="Actual energy consumption distribution", color_discrete_sequence=["#087f8c"]), 360)

try:
    df = get_data()
    scored, anomaly_model, anomaly_features = get_anomaly_results(df)
    saving = estimated_saving(df)
    fault_metrics = get_original_fault_metrics()
except Exception as exc:
    st.error(f"The dashboard could not initialize: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("## ⚡ ENERGY TWIN")
    st.caption("IEEE project demonstration")
    page = st.radio("Navigate", ["Overview", "Energy Monitoring", "Anomaly Detection", "SHAP Explainability", "Usage Pattern Analysis", "Fault Diagnosis", "Recommendations", "Energy Saving", "Digital Twin"], label_visibility="collapsed")
    st.divider()
    st.caption(f"{len(df):,} records loaded")
    st.caption("Isolation Forest • SHAP • Fault ML")

if page == "Overview": overview(df, scored, saving, fault_metrics)
elif page == "Energy Monitoring": energy_page(df, scored)
elif page == "Anomaly Detection": anomaly_page(scored, anomaly_features)
elif page == "SHAP Explainability": shap_page(scored, anomaly_model, anomaly_features)
elif page == "Usage Pattern Analysis": usage_page(df)
elif page == "Fault Diagnosis": fault_page(df)
elif page == "Recommendations": recommendations_page(df)
elif page == "Energy Saving": saving_page(df, saving)
else: digital_twin_page(df, scored)
