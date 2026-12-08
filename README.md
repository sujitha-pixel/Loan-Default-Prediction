# Intelligent Loan Default Prediction and Credit Risk Assessment System

## 1. Open in VS Code
Extract this ZIP file. In VS Code choose **File -> Open Folder** and select `loan_default_prediction_project`.

## 2. Create virtual environment
Open Terminal in VS Code and run:

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

## 3. Install packages
```bash
pip install -r requirements.txt
```

## 4. Create demo dataset
If you have your own `data_for_training.csv`, place it in this folder and skip this step.
Otherwise run:
```bash
python generate_data.py
```
This creates a 3,200-row DEMO dataset. It is synthetic sample data, not real borrower records.

## 5. Train models
```bash
python train_model.py
```
This trains Random Forest and XGBoost, uses SMOTE inside the training pipeline, evaluates both models, and saves model files and confusion-matrix images.

## 6. Start Flask app
```bash
python app.py
```
Open the local address shown in the terminal, usually:
http://127.0.0.1:5000

## Project files
- `generate_data.py` - creates sample data if you do not have the original dataset
- `train_model.py` - preprocessing, feature engineering, SMOTE, training and evaluation
- `app.py` - Flask single and batch prediction
- `templates/` - web pages
- `static/` - CSS and generated evaluation charts
- `models/` - trained models (created after training)

## Dataset format
The training CSV must contain a target column named `default`:
- `0` = non-default
- `1` = default

It must also contain these columns:
`age, monthly_income, monthly_expense, loan_amount, existing_balance, savings, employment_years, payment_history_score, late_payments, employment_type, marital_status, loan_purpose`

## Important notes
- The demo data is generated for learning and testing only. Its model metrics do not prove real-world credit performance.
- The 88% accuracy and 0.94 ROC-AUC targets in the brief are goals, not guaranteed results. Actual metrics depend on the real dataset.
- This project is an educational prototype, not a system for making real lending decisions.
- The screenshots mention a dataset link at the end of the report, but no dataset URL was provided. Add the URL of the dataset you actually use to your final report.
