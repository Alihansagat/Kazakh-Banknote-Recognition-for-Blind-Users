"""Show every wrong test prediction of one run as a picture grid (for error analysis).

Run: python scripts/error_gallery.py predictions/resnet18_s0.csv
Out: results/errors_<run_id>.png and results/errors_<run_id>.csv (add a 'cause' column by hand)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

pred_file = Path(sys.argv[1])
run_id = pred_file.stem
p = pd.read_csv(pred_file, dtype={"label": str, "pred": str})
err = p[p.label != p.pred].sort_values("confidence", ascending=False).reset_index(drop=True)

cols = 5
rows = (len(err) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
for ax in axes.flat:
    ax.axis("off")
for i, r in err.iterrows():
    ax = axes.flat[i]
    ax.imshow(Image.open(Path("data/test") / r.file).convert("RGB"))
    ax.set_title(f"#{i+1} true {r.label} -> {r.pred}\nconf {r.confidence:.2f} ({r.batch})", fontsize=9)
plt.tight_layout()
Path("results").mkdir(exist_ok=True)
plt.savefig(f"results/errors_{run_id}.png", dpi=120)
err.insert(0, "n", range(1, len(err) + 1))
err["cause"] = ""
err[["n", "file", "batch", "label", "pred", "confidence", "cause"]].to_csv(f"results/errors_{run_id}.csv", index=False)
print(f"{len(err)} errors -> results/errors_{run_id}.png")
