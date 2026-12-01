from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "expenses.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
required = {"Date", "Category", "Amount"}
if not required.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {sorted(required)}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
df = df.dropna(subset=["Date", "Amount"])
df = df[df["Amount"] >= 0]
if df.empty:
    raise ValueError("No valid expense rows found.")

monthly = (df.set_index("Date")["Amount"]
             .resample("MS").sum()
             .asfreq("MS", fill_value=0)
             .rename("total").to_frame())

# Build lag features. Drop initial rows where history is not available.
monthly["month_num"] = monthly.index.month
monthly["time_index"] = range(len(monthly))
monthly["lag_1"] = monthly["total"].shift(1)
monthly["lag_2"] = monthly["total"].shift(2)
monthly["rolling_3"] = monthly["total"].shift(1).rolling(3).mean()
data = monthly.dropna().copy()

if len(data) < 8:
    raise ValueError("Please provide at least 10 consecutive months of expense history.")

feature_cols = ["month_num", "time_index", "lag_1", "lag_2", "rolling_3"]
X, y = data[feature_cols], data["total"]

# Time-ordered holdout: the most recent 20% is used for testing.
split = max(1, int(len(data) * 0.8))
if split >= len(data):
    split = len(data) - 1
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

evaluation_model = LinearRegression()
evaluation_model.fit(X_train, y_train)
pred = evaluation_model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred) if len(y_test) > 1 else float("nan")

# Refit on all available rows for the next-month forecast.
final_model = LinearRegression().fit(X, y)
joblib.dump({"model": final_model, "feature_cols": feature_cols},
            MODEL_DIR / "expense_model.pkl")
monthly.to_csv(MODEL_DIR / "monthly_history.csv", index_label="Month")

print(f"Training complete using {len(X_train)} training months.")
print(f"Testing on {len(X_test)} later months.")
print(f"MAE: ₹{mae:,.2f}")
print(f"RMSE: ₹{rmse:,.2f}")
print(f"R²: {r2:.3f}" if pd.notna(r2) else "R²: unavailable (only one test month)")
print("Saved model/expense_model.pkl and model/monthly_history.csv")
