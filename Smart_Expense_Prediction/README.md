# Smart Expense Prediction (Python + Machine Learning + Flask)

A college-level educational project that forecasts next month's total spending using a Linear Regression baseline and historical monthly expenses.

## Requirements
- Python 3.10+
- VS Code (recommended)
- Internet connection for installing packages and loading Chart.js from CDN

## Setup
Open a terminal in this folder:

```bash
python -m venv venv
```

Windows Command Prompt:
```bash
venv\Scripts\activate
```

macOS/Linux:
```bash
source venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## Train and evaluate
```bash
python train.py
```
This uses a chronological holdout test, prints MAE/RMSE/R², then refits the final model on all available months. The sample CSV is synthetic demonstration data, not real user spending.

## Predict next month in terminal
```bash
python predict.py
```

## Run the dashboard
```bash
python app.py
```
Open http://127.0.0.1:5000

The first run initializes a local SQLite database (`expenses.db`) with the sample transactions. Add expenses using the form.

## Important: how to use real data
1. Back up the sample `dataset/expenses.csv`.
2. Replace it with your own records, keeping columns `Date`, `Category`, `Amount`. `Description` is optional.
3. Use at least 10 consecutive months; 12+ months is recommended. More history generally improves the basis for forecasting.
4. Run `python train.py` again after updating the CSV.
5. Run `python app.py` to view the dashboard.

New expenses added through the dashboard are saved in SQLite. This starter version does not automatically merge those records into the training CSV. For refreshed forecasts, export/merge your records into the CSV and retrain the model.

## Model explanation
- Aggregate transaction records into monthly totals.
- Features: calendar month, time index, previous month total, two-month lag, and trailing three-month average.
- Algorithm: Linear Regression.
- Evaluation: time-ordered holdout with MAE, RMSE and R².

This is a simple educational baseline. It may perform poorly on irregular or rapidly changing spending. Compare it with a seasonal-naive baseline and consider more history, category-level models or time-series models before making claims about accuracy.

## Security and deployment
This is a local demo. Before deployment: turn off Flask debug mode, use a strong secret key from environment variables, add authentication/authorization, CSRF protection, validation, backups and secure hosting. Do not upload private financial records to a public repository.
