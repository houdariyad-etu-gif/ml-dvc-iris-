import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def main():
    df = pd.read_csv("data/iris_preprocessed.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    clf = joblib.load("models/random_forest.pkl")
    y_pred = clf.predict(X)
    acc_full = float(accuracy_score(y, y_pred))
    print(f"Accuracy (donnees completes): {acc_full:.4f}")

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy_full_data": acc_full}, f, indent=4)

    labels = sorted(y.unique().tolist())
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, y_pred, labels=labels, zero_division=0
    )
    class_rows = [
        {
            "class": str(lbl),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f_score),
            "support": int(s),
        }
        for lbl, p, r, f_score, s in zip(labels, prec, rec, f1, sup)
    ]
    with open("metrics/class_metrics.json", "w", encoding="utf-8") as f:
        json.dump(class_rows, f, indent=4)


if __name__ == "__main__":
    main()
