import numpy as np
import pandas as pd

# Creates a demo dataset so the project runs even if you do not yet have
# the original data_for_training.csv file.
rng = np.random.default_rng(42)
n = 3200

age = rng.integers(21, 66, n)
monthly_income = rng.integers(12000, 150001, n)
monthly_expense = (monthly_income * rng.uniform(0.25, 0.9, n)).astype(int)
loan_amount = rng.integers(20000, 1200000, n)
existing_balance = rng.integers(0, 500000, n)
savings = rng.integers(0, 400000, n)
employment_years = rng.integers(0, 31, n)
payment_history = rng.integers(0, 11, n)
late_payments = rng.integers(0, 9, n)

# Higher risk score means a greater chance of default.
risk = (
    1.2 * (monthly_expense / np.maximum(monthly_income, 1))
    + 0.000002 * loan_amount
    + 0.000002 * existing_balance
    - 0.000003 * savings
    - 0.08 * payment_history
    + 0.16 * late_payments
    - 0.025 * employment_years
    - 0.006 * (age - 21)
)
probability = 1 / (1 + np.exp(-(risk - 1.65)))
default = (rng.random(n) < probability).astype(int)

df = pd.DataFrame({
    "age": age,
    "monthly_income": monthly_income,
    "monthly_expense": monthly_expense,
    "loan_amount": loan_amount,
    "existing_balance": existing_balance,
    "savings": savings,
    "employment_years": employment_years,
    "payment_history_score": payment_history,
    "late_payments": late_payments,
    "employment_type": rng.choice(["Salaried", "Self-employed", "Business"], n),
    "marital_status": rng.choice(["Single", "Married"], n),
    "loan_purpose": rng.choice(["Home", "Education", "Personal", "Business"], n),
    "default": default
})

# Add a few missing values for preprocessing demonstration.
for col in ["monthly_income", "savings", "employment_type"]:
    idx = rng.choice(n, size=35, replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("data_for_training.csv", index=False)
print("Created data_for_training.csv with", len(df), "rows")
