import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, send_file, flash, redirect, url_for

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
MODEL_PATH = "models/best_model.joblib"

def add_features(data):
    data = data.copy()
    data["savings_ratio"] = data["savings"] / (data["monthly_income"] + 1)
    data["expense_to_income_ratio"] = data["monthly_expense"] / (data["monthly_income"] + 1)
    data["balance_to_income_ratio"] = data["existing_balance"] / (data["monthly_income"] + 1)
    data["income_per_loan"] = data["monthly_income"] / (data["loan_amount"] + 1)
    data["expense_per_loan"] = data["monthly_expense"] / (data["loan_amount"] + 1)
    data["payment_reliability"] = data["payment_history_score"] / (data["late_payments"] + 1)
    data["age_group"] = pd.cut(
        data["age"], bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"]
    ).astype("object")
    return data

def get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        model = get_model()
        if model is None:
            flash("Model not found. First run: python train_model.py")
            return redirect(url_for("index"))
        try:
            row = {
                "age": int(request.form["age"]),
                "monthly_income": float(request.form["monthly_income"]),
                "monthly_expense": float(request.form["monthly_expense"]),
                "loan_amount": float(request.form["loan_amount"]),
                "existing_balance": float(request.form["existing_balance"]),
                "savings": float(request.form["savings"]),
                "employment_years": int(request.form["employment_years"]),
                "payment_history_score": int(request.form["payment_history_score"]),
                "late_payments": int(request.form["late_payments"]),
                "employment_type": request.form["employment_type"],
                "marital_status": request.form["marital_status"],
                "loan_purpose": request.form["loan_purpose"]
            }
            sample = add_features(pd.DataFrame([row]))
            probability = float(model.predict_proba(sample)[0][1])
            prediction = "Likely Default" if probability >= 0.5 else "Likely Non-Default"
            risk = "High" if probability >= 0.65 else ("Medium" if probability >= 0.35 else "Low")
            result = {"prediction": prediction, "risk": risk, "probability": round(probability * 100, 2)}
        except Exception as exc:
            flash(f"Please check the entered values. Error: {exc}")
    return render_template("index.html", result=result)

@app.route("/batch", methods=["POST"])
def batch():
    model = get_model()
    if model is None:
        flash("Model not found. First run: python train_model.py")
        return redirect(url_for("index"))
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.endswith(".csv"):
        flash("Please upload a CSV file.")
        return redirect(url_for("index"))
    try:
        data = pd.read_csv(uploaded)
        required = [
            "age", "monthly_income", "monthly_expense", "loan_amount",
            "existing_balance", "savings", "employment_years",
            "payment_history_score", "late_payments", "employment_type",
            "marital_status", "loan_purpose"
        ]
        missing = [col for col in required if col not in data.columns]
        if missing:
            flash("CSV missing columns: " + ", ".join(missing))
            return redirect(url_for("index"))
        probs = model.predict_proba(add_features(data[required]))[:, 1]
        data["default_probability"] = (probs * 100).round(2)
        data["prediction"] = ["Likely Default" if p >= 0.5 else "Likely Non-Default" for p in probs]
        data["risk_level"] = ["High" if p >= 0.65 else ("Medium" if p >= 0.35 else "Low") for p in probs]
        output = "batch_predictions.csv"
        data.to_csv(output, index=False)
        return send_file(output, as_attachment=True)
    except Exception as exc:
        flash(f"Batch prediction failed: {exc}")
        return redirect(url_for("index"))

@app.route("/report")
def report():
    metrics = ""
    if os.path.exists("metrics.txt"):
        with open("metrics.txt", encoding="utf-8") as f:
            metrics = f.read()
    return render_template("report.html", metrics=metrics)

if __name__ == "__main__":
    app.run(debug=True)
