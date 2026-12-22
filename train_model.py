"""Generate synthetic data, train 5 models and save them."""
import json, pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def generate_dataset(n=1000):
    rng = np.random.default_rng(42)
    d = rng.choice([0, 1], n, p=[0.46, 0.54])  # 1 = disease

    def num(healthy, sick, sd, low, high):
        return np.clip(rng.normal(np.where(d, sick, healthy), sd), low, high)

    def cat(values, healthy, sick):
        return np.where(d, rng.choice(values, n, p=sick), rng.choice(values, n, p=healthy))

    df = pd.DataFrame({
        "age": num(52, 57, 9, 29, 77).astype(int),
        "sex": cat([0, 1], [.44, .56], [.18, .82]),
        "cp": cat([1, 2, 3, 4], [.1, .25, .4, .25], [.05, .07, .15, .73]),
        "trestbps": num(129, 135, 17, 94, 200).astype(int),
        "chol": num(243, 252, 50, 126, 564).astype(int),
        "fbs": cat([0, 1], [.86, .14], [.84, .16]),
        "restecg": cat([0, 1, 2], [.57, .02, .41], [.41, .02, .57]),
        "thalach": num(158, 139, 20, 71, 202).astype(int),
        "exang": cat([0, 1], [.86, .14], [.45, .55]),
        "oldpeak": num(0.6, 1.6, 0.9, 0, 6.2).round(1),
        "slope": cat([1, 2, 3], [.65, .30, .05], [.26, .65, .09]),
        "ca": cat([0, 1, 2, 3], [.79, .13, .05, .03], [.33, .32, .23, .12]),
        "thal": cat([3, 6, 7], [.79, .04, .17], [.26, .09, .65]),
    })
    df["target"] = d
    return df


df = generate_dataset()
df.to_csv("heart_disease_data.csv", index=False)
X, y = df.drop(columns="target"), df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaled = lambda m: make_pipeline(StandardScaler(), m)
models = {
    "SVM": scaled(SVC(C=1.5, probability=True, random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
    "Logistic Regression": scaled(LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "KNN": scaled(KNeighborsClassifier(n_neighbors=7)),
}
results = {}
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = {"accuracy": round(acc * 100, 1), "cv": round(cv * 100, 1)}
    print(f"{name}: test {acc:.1%}, CV {cv:.1%}")

best = max(results, key=lambda k: results[k]["cv"])
with open("model.pkl", "wb") as f:
    pickle.dump(models, f)
with open("model_meta.json", "w") as f:
    json.dump({"best": best, "results": results}, f)
print("Best model:", best)
