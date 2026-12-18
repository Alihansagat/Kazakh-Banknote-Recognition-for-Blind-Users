"""Recompute metrics from a saved predictions file, without running any model.

Run: python scripts/metrics.py predictions/resnet18_s0.csv
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASSES = ["500", "1000", "2000", "5000", "10000", "20000"]


def compute(pred):
    y, p = pred["label"].astype(str), pred["pred"].astype(str)
    return dict(accuracy=round(accuracy_score(y, p), 4),
                macro_f1=round(f1_score(y, p, average="macro"), 4))   # mean of per-class F1


if __name__ == "__main__":
    pred = pd.read_csv(sys.argv[1], dtype={"label": str, "pred": str})
    for part in ["all", "A", "B"]:
        sub = pred if part == "all" else pred[pred.batch == part]
        print(part, len(sub), compute(sub))
    print(pd.DataFrame(confusion_matrix(pred.label, pred.pred, labels=CLASSES),
                       index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES]))
