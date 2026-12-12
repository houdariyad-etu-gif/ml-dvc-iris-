import json
from pathlib import Path
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["train"]

    df = pd.read_csv("data/iris_preprocessed.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=params.get("random_state", 42),
        stratify=y,
    )

    clf = RandomForestClassifier(
        max_depth=params.get("max_depth", 5),
        n_estimators=params.get("n_estimators", 100),
        random_state=params.get("random_state", 42),
    )
    clf.fit(X_train, y_train)

    y_pred_test = clf.predict(X_test)
    acc_test = float(accuracy_score(y_test, y_pred_test))
    print(f"Accuracy (test): {acc_test:.4f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(clf, "models/random_forest.pkl")

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/train_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy_test": acc_test}, f, indent=4)

    importances = [
        {"feature": col, "importance": float(imp)}
        for col, imp in sorted(
            zip(X.columns, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]
    with open("metrics/feature_importances.json", "w", encoding="utf-8") as f:
        json.dump(importances, f, indent=4)


if __name__ == "__main__":
    main()
