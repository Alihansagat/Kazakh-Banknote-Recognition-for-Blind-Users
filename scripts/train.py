"""Train one model on train, choose the best epoch on val. The test set is NOT used here.

Examples:
  python scripts/train.py --model cnn --seed 0
  python scripts/train.py --model resnet18 --seed 0
  python scripts/train.py --model resnet18 --frozen --seed 0
  python scripts/train.py --model resnet18 --no-aug --seed 0
  python scripts/train.py --model mobilenet_v2 --seed 0
  python scripts/train.py --model efficientnet_b0 --seed 0

Outputs (runs/<run_id>/): best.pt, history.csv, loss.png; one row in experiments.csv
"""
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["500", "1000", "2000", "5000", "10000", "20000"]   # index = class id
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]     # ImageNet statistics
IMG = 224


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------- data ----------
def make_transforms(aug):
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    eval_tf = transforms.Compose([transforms.Resize((IMG, IMG))] + norm)
    if not aug:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)),   # different distance / framing
        transforms.RandomHorizontalFlip(),                     # note can be held either way
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),                         # tilted phone
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.05),           # different light
    ] + norm)
    return train_tf, eval_tf


class BanknoteDataset(Dataset):
    """Photos are up to 4000x3000. Decoding them every epoch is slow, so each photo is
    decoded once, shrunk to at most 320 px and kept in memory (cache)."""
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i not in self.cache:
            self.cache[i] = load_small(self.paths[i])
        return self.tf(self.cache[i]), self.labels[i]


def load_small(path, max_side=320):
    img = Image.open(path)
    img.draft("RGB", (max_side, max_side))   # JPEG: decode directly at lower resolution (fast)
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))       # keeps aspect ratio
    return img


# ---------- models ----------
class SmallCNN(nn.Module):
    """Baseline from scratch: 4 blocks of conv -> batchnorm -> relu -> maxpool."""
    def __init__(self, n_classes=6, dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c_out in [32, 64, 128, 256]:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)                 # 224 -> 14 after 4 poolings
        self.pool = nn.AdaptiveAvgPool2d(1)                    # 256 x 14 x 14 -> 256 x 1 x 1
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name, frozen, n_classes=6):
    if name == "cnn":
        return SmallCNN(n_classes)
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        head_attr = "fc"
    elif name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        head_attr = "classifier"
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        head_attr = "classifier"
    else:
        raise ValueError(name)
    if frozen:                                   # feature extractor: pretrained part does not learn
        for p in m.parameters():
            p.requires_grad = False
    # replace the last layer (1000 ImageNet classes) with a new one for our 6 classes
    if head_attr == "fc":
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m


# ---------- train / eval ----------
def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, ys = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()                  # backpropagation: gradients of loss
                optimizer.step()                 # update weights
            total_loss += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            ys += y.tolist()
    acc = float(np.mean(np.array(preds) == np.array(ys)))
    f1 = f1_score(ys, preds, average="macro")
    return total_loss / len(ys), acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"])
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--splits", default="data/splits.csv")
    args = ap.parse_args()

    # defaults: from scratch needs more epochs and a bigger learning rate
    epochs = args.epochs or (25 if args.model == "cnn" else 12)
    lr = args.lr or (1e-3 if args.model == "cnn" or args.frozen else 1e-4)
    aug = not args.no_aug

    set_seed(args.seed)
    device = get_device()
    df = pd.read_csv(args.splits, dtype={"label": str})
    df["y"] = df["label"].map(CLASSES.index)
    train_tf, eval_tf = make_transforms(aug)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(BanknoteDataset(tr.path.tolist(), tr.y.tolist(), train_tf),
                          batch_size=args.batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(BanknoteDataset(va.path.tolist(), va.y.tolist(), eval_tf),
                        batch_size=args.batch_size)

    model = build_model(args.model, args.frozen).to(device)
    loss_fn = nn.CrossEntropyLoss()              # softmax + negative log-likelihood
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)

    run_id = f"{args.model}{'_frozen' if args.frozen else ''}{'' if aug else '_noaug'}_s{args.seed}"
    out = Path("runs") / run_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"{run_id}: device={device} train={len(tr)} val={len(va)} epochs={epochs} lr={lr}")

    hist, best_f1, best_ep, t0 = [], -1, -1, time.time()
    for ep in range(1, epochs + 1):
        tl, ta, tf1 = run_epoch(model, train_dl, loss_fn, device, optimizer)
        vl, vacc, vf1 = run_epoch(model, val_dl, loss_fn, device)
        hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl, train_acc=ta, val_acc=vacc, val_macro_f1=vf1))
        if vf1 > best_f1:                        # keep the epoch with the best val macro-F1
            best_f1, best_ep, best = vf1, ep, hist[-1]
            torch.save(model.state_dict(), out / "best.pt")
        print(f"ep {ep:2d} train_loss {tl:.3f} val_loss {vl:.3f} val_acc {vacc:.3f} val_f1 {vf1:.3f}")

    h = pd.DataFrame(hist)
    h.to_csv(out / "history.csv", index=False)
    plt.figure(figsize=(5, 3.5))
    plt.plot(h.epoch, h.train_loss, label="train"); plt.plot(h.epoch, h.val_loss, label="val")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.title(run_id); plt.legend(); plt.tight_layout()
    plt.savefig(out / "loss.png", dpi=150); plt.close()

    log = Path("experiments.csv")
    row = dict(run_id=run_id, date=datetime.now().isoformat(timespec="minutes"), model=args.model,
               pretrained=args.model != "cnn", frozen=args.frozen, augmentation=aug,
               dropout=0.3 if args.model == "cnn" else "", lr=lr, epochs=epochs,
               batch_size=args.batch_size, img_size=IMG, seed=args.seed, best_epoch=best_ep,
               val_loss=round(best["val_loss"], 4), val_acc=round(best["val_acc"], 4),
               val_macro_f1=round(best_f1, 4), status="ok",
               notes=f"{(time.time() - t0) / 60:.1f} min on {device}")
    new = not log.exists() or log.stat().st_size == 0
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"best epoch {best_ep}, val macro-F1 {best_f1:.4f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
