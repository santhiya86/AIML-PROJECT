# AI-Driven Energy Monitoring and Optimization Using Digital Twin Visualization

Standalone Streamlit dashboard for the IEEE energy monitoring workflow:

Dataset -> preprocessing -> Isolation Forest -> anomaly detection -> SHAP -> usage analysis -> recommendations -> estimated saving -> Random Forest fault diagnosis -> Digital Twin state.

## Run

From the project root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app uses only `data/IndFD-PM-DT dataset.csv`. It reads the source file without modifying it and stores trained artifacts under `models/`.

## Notes

- Isolation Forest uses a default contamination of 0.05 and excludes `Anomaly_Scores`, `Fault_Probability`, `Fault_Diagnosis`, `Maintenance_Logs`, and `Repair_Logs`.
- Official fault diagnosis uses a five-class `RandomForestClassifier` with 120 trees, `class_weight="balanced_subsample"`, `random_state=42`, and `Fault_Diagnosis` as the target. The target and leakage/output fields are excluded from inputs.
- The current `BalancedRandomForestClassifier` artifact is retained and shown as a comparison model.
- The Digital Twin page is a data-driven historical state visualization, not a live sensor synchronization system.
- The 7% figure is an estimated potential, not measured energy savings.
