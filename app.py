import json, pickle, sqlite3
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
with open("model.pkl", "rb") as f:
    models = pickle.load(f)
with open("model_meta.json") as f:
    meta = json.load(f)

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


def query(sql, args=()):
    con = sqlite3.connect("heart_predictions.db")
    with con:
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows


query("""CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY, inputs TEXT, risk_level TEXT, risk_score REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")


@app.route("/")
def index():
    return render_template("index.html", meta=meta)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        row = {f: float(data[f]) for f in FEATURES}
        if not (1 <= row["age"] <= 120 and 50 <= row["trestbps"] <= 200
                and 80 <= row["chol"] <= 700 and 50 <= row["thalach"] <= 250
                and 0 <= row["oldpeak"] <= 10):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please enter valid values in every field."), 400

    X = pd.DataFrame([row])
    all_scores = {n: round(float(m.predict_proba(X)[0][1]) * 100, 1)
                  for n, m in models.items()}
    score = all_scores[meta["best"]]
    level = "Low" if score < 35 else "Moderate" if score < 65 else "High"
    query("INSERT INTO predictions (inputs, risk_level, risk_score) VALUES (?, ?, ?)",
          (json.dumps(row), level, score))
    return jsonify(level=level, score=score, models=all_scores)


@app.route("/history")
def history():
    rows = query("SELECT timestamp, risk_level, risk_score FROM predictions ORDER BY id DESC LIMIT 10")
    return jsonify(rows)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
