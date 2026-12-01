from pathlib import Path
import sqlite3
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
from predict import predict_next_month

ROOT = Path(__file__).resolve().parent
DB = ROOT / "expenses.db"
CSV = ROOT / "dataset" / "expenses.csv"
app = Flask(__name__)
app.secret_key = "change-this-demo-secret-before-deployment"

def get_connection():
    return sqlite3.connect(DB)

def init_db():
    with get_connection() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            category TEXT NOT NULL,
            amount REAL NOT NULL CHECK(amount >= 0),
            description TEXT
        )""")

def load_expenses():
    with get_connection() as con:
        return pd.read_sql_query("SELECT * FROM expenses ORDER BY date DESC", con)

@app.route("/")
def index():
    init_db()
    df = load_expenses()
    if df.empty:
        # Import starter sample transactions once into the database.
        sample = pd.read_csv(CSV)
        with get_connection() as con:
            sample[["Date","Category","Amount","Description"]].rename(
                columns={"Date":"date","Category":"category","Amount":"amount","Description":"description"}
            ).to_sql("expenses", con, if_exists="append", index=False)
        df = load_expenses()

    df["date"] = pd.to_datetime(df["date"])
    total = float(df["amount"].sum())
    category_totals = df.groupby("category")["amount"].sum().sort_values(ascending=False)
    monthly = df.set_index("date")["amount"].resample("MS").sum()
    prediction_month, prediction = None, None
    try:
        prediction_month, prediction = predict_next_month()
    except Exception:
        pass
    return render_template("index.html", total=total, count=len(df),
        categories=list(category_totals.index), category_values=[round(float(x),2) for x in category_totals.values],
        months=[x.strftime("%b %Y") for x in monthly.index],
        monthly_values=[round(float(x),2) for x in monthly.values],
        prediction_month=prediction_month, prediction=prediction,
        recent=df.head(10).to_dict(orient="records"))

@app.route("/add", methods=["POST"])
def add_expense():
    date = request.form.get("date","").strip()
    category = request.form.get("category","").strip()
    description = request.form.get("description","").strip()
    try:
        amount = float(request.form.get("amount",""))
        parsed_date = pd.to_datetime(date, errors="raise")
        if amount < 0 or not category:
            raise ValueError()
    except Exception:
        flash("Please enter a valid date, category and non-negative amount.")
        return redirect(url_for("index"))
    with get_connection() as con:
        con.execute("INSERT INTO expenses(date,category,amount,description) VALUES(?,?,?,?)",
                    (parsed_date.strftime("%Y-%m-%d"), category, amount, description))
    flash("Expense added. For updated predictions, export/merge new records into dataset/expenses.csv and retrain.")
    return redirect(url_for("index"))

if __name__ == "__main__":
    init_db()
    app.run(debug=True)