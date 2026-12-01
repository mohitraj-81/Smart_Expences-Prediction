from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

def predict_next_month():
    bundle = joblib.load(ROOT / "model" / "expense_model.pkl")
    history = pd.read_csv(ROOT / "model" / "monthly_history.csv", parse_dates=["Month"])
    history = history.dropna(subset=["total"]).sort_values("Month")
    if len(history) < 3:
        raise ValueError("At least three months of history are required.")
    next_month = history["Month"].iloc[-1] + pd.offsets.MonthBegin(1)
    totals = history["total"].astype(float).tolist()
    row = pd.DataFrame([{
        "month_num": next_month.month,
        "time_index": len(history),
        "lag_1": totals[-1],
        "lag_2": totals[-2],
        "rolling_3": sum(totals[-3:]) / 3
    }], columns=bundle["feature_cols"])
    prediction = float(bundle["model"].predict(row)[0])
    return next_month.strftime("%B %Y"), max(0.0, prediction)

if __name__ == "__main__":
    month, amount = predict_next_month()
    print(f"Predicted expenses for {month}: ₹{amount:,.2f}")
