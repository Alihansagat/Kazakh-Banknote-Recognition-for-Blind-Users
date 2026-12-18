"""Run trained models on the TEST set once and save every prediction.

Run (after ALL training and model choices are finished):
  python scripts/evaluate.py --runs runs/*/

Outputs:
  predictions/<run_id>.csv       file, batch, label, pred, confidence + 6 class probabilities
  results/confusion_<run_id>.png
  results/test_metrics.csv       accuracy and macro-F1 on all / batch A / batch B, per run
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay

from train import CLASSES, build_model, get_device, load_small, make_transforms
from metrics import compute


def parse_run_id(run_id):
    """'resnet18_frozen_s0' -> ('resnet18', True)"""
    name = run_id.rsplit("_s", 1)[0].replace("_noaug", "")
    frozen = name.endswith("_frozen")
    return name.replace("_frozen", ""), frozen


@torch.no_grad()
def predict(model, paths, tf, device):
    model.eval()
    probs = []
    for p in paths:
        x = tf(load_small(p)).unsqueeze(0).to(device)   # same preprocessing as in training
        probs.append(torch.softmax(model(x), dim=1)[0].cpu())
    return torch.stack(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", default="test_labels.csv")
    ap.add_argument("--test-dir", default="data/test")
    args = ap.parse_args()

    device = get_device()
    _, eval_tf = make_transforms(aug=False)
    test = pd.read_csv(args.labels, dtype={"label": str})
    paths = [str(Path(args.test_dir) / f) for f in test["file"]]
    Path("predictions").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)

    rows = []
    for run in args.runs:
        run = Path(run); run_id = run.name
        name, frozen = parse_run_id(run_id)
        model = build_model(name, frozen).to(device)
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
        probs = predict(model, paths, eval_tf, device)

        pred = pd.DataFrame({"file": test["file"], "batch": test["batch"], "label": test["label"],
                             "pred": [CLASSES[i] for i in probs.argmax(1)],
                             "confidence": probs.max(1).values.numpy().round(4)})
        for i, c in enumerate(CLASSES):
            pred[f"p_{c}"] = probs[:, i].numpy().round(4)
        pred.to_csv(f"predictions/{run_id}.csv", index=False)

        for part, sub in [("all", pred), ("A", pred[pred.batch == "A"]), ("B", pred[pred.batch == "B"])]:
            m = compute(sub)
            rows.append(dict(run_id=run_id, subset=part, n=len(sub), **m))

        ConfusionMatrixDisplay.from_predictions(pred.label, pred.pred, labels=CLASSES, cmap="Blues")
        plt.title(run_id); plt.tight_layout(); plt.savefig(f"results/confusion_{run_id}.png", dpi=150); plt.close()
        print(run_id, "test macro-F1 (all):", rows[-3]["macro_f1"])

    res = pd.DataFrame(rows)
    res.to_csv("results/test_metrics.csv", index=False)

    # mean ± std over seeds for each configuration
    res["config"] = res.run_id.str.rsplit("_s", n=1).str[0]
    summary = res.groupby(["config", "subset"])["macro_f1"].agg(["mean", "std", "count"]).round(4)
    summary.to_csv("results/test_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
