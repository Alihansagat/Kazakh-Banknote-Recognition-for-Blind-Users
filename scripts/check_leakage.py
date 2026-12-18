"""Check that no test photo is also in train/val.

Two checks:
1. exact copy: same MD5 hash of the file bytes;
2. near copy: same picture resized/recompressed. We use a "difference hash"
   (dHash): shrink to 9x8 grey pixels, compare each pixel with its right
   neighbour -> 64 bits. Similar images give hashes that differ in few bits.

Run: python scripts/check_leakage.py --splits data/splits.csv --test data/test
Any pair printed here must be removed from the TEST set BEFORE you commit it.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

MAX_BITS = 6  # dHash distance <= 6 of 64 bits = "probably the same image"


def dhash(path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size))
    px = list(img.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()

    train = pd.read_csv(args.splits)["path"].tolist()
    test = sorted(p.as_posix() for p in Path(args.test).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    train_md5 = {md5(p): p for p in train}
    train_dh = [(dhash(p), p) for p in train]

    problems = 0
    for t in test:
        if md5(t) in train_md5:
            print(f"EXACT  {t}  ==  {train_md5[md5(t)]}")
            problems += 1
            continue
        h = dhash(t)
        for h2, p in train_dh:
            d = bin(h ^ h2).count("1")
            if d <= MAX_BITS:
                print(f"NEAR({d})  {t}  ~  {p}")
                problems += 1
                break
    print(f"{len(test)} test images checked, {problems} possible leaks")


if __name__ == "__main__":
    main()
