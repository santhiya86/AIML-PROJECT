def estimated_saving(df, rate=0.07):
    total = float(df["Energy_Consumption"].sum()) if "Energy_Consumption" in df else 0.0
    return {"total": total, "rate": rate, "potential": total * rate}
