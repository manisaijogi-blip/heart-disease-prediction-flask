# Heart Disease Prediction using Machine Learning

**Live demo:** https://heart-disease-prediction-flask-5t80.onrender.com

(The first load may take about a minute.)

Flask web app that compares SVM, Random Forest, Logistic Regression, Decision Tree and KNN on 13 clinical inputs and shows a Low / Moderate / High risk result.

**Data:** 1000 synthetic records modelled loosely on the UCI Heart Disease data. Accuracy figures do not show real-world performance. **Not for medical use.**

## Tech used

Python, Flask, scikit-learn, pandas, SQLite, HTML, CSS, JavaScript

## Run on your computer

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python -m flask --app app run --port 5001
```
