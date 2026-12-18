"""Make a train/val split of the KBID training images.

Idea: photos taken a few seconds apart show the same banknote on the same
background. If one goes to train and its "twin" to val, validation looks
better than it really is (leakage). So we first group photos into
"shooting sessions" by EXIF time, then put whole groups into train or val.

Output: data/splits.csv with columns path,label,group,split
Run:    python scripts/make_split.py --root "data/KBID/images" --out data/splits.csv
"""
import argparse
import hashlib
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

CLASSES = ["500", "1000", "2000", "5000", "10000", "20000"]
SESSION_GAP_SEC = 120   # photos less than 2 minutes apart = same session
VAL_FRACTION = 0.2      # about 20% of groups of each class go to val
SEED = 42


def exif_time(path):
    """Return the time the photo was taken, or None if there is no EXIF."""
    exif = Image.open(path).getexif()
    raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, else DateTime
    if not raw:
        return None
    return datetime.strptime(raw.strip("\x00 "), "%Y:%m:%d %H:%M:%S")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def collect(root):
    """List every image with its label. 5000_old/new/new_single all become '5000'.
    The Mix folder is skipped: those photos have several notes and no label."""
    rows = []
    for label in CLASSES:
        for p in sorted((root / label).rglob("*.jpg")):
            try:
                Image.open(p).verify()   # some files are really HEIC with a .jpg name
            except Exception:
                print("SKIP unreadable:", p)
                continue
            rows.append({"path": p.as_posix(), "label": label})
    return pd.DataFrame(rows)


def add_groups(df):
    """Give every photo a group id. Same class + taken within SESSION_GAP_SEC = same group."""
    df["time"] = [exif_time(p) for p in df["path"]]
    groups = []
    for label, part in df.groupby("label"):
        with_time = part[part["time"].notna()].sort_values("time")
        gid, last = 0, None
        for idx, t in zip(with_time.index, with_time["time"]):
            if last is not None and (t - last).total_seconds() > SESSION_GAP_SEC:
                gid += 1
            groups.append((idx, f"{label}_s{gid}"))
            last = t
        # a photo without EXIF time gets its own group
        for idx in part[part["time"].isna()].index:
            groups.append((idx, f"{label}_noexif_{idx}"))
    df["group"] = pd.Series(dict(groups))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/splits.csv")
    args = ap.parse_args()

    df = collect(Path(args.root))
    n_before = len(df)
    df["md5"] = [md5(p) for p in df["path"]]
    df = df.drop_duplicates("md5")             # remove exact duplicate files
    print(f"{n_before} images, {n_before - len(df)} exact duplicates removed")

    df = add_groups(df)
    rng = random.Random(SEED)
    df["split"] = "train"
    for label, part in df.groupby("label"):    # split each class separately (stratified)
        sizes = part["group"].value_counts().to_dict()   # group -> number of photos
        groups = sorted(sizes)
        rng.shuffle(groups)
        target = VAL_FRACTION * len(part)                 # wanted number of val photos
        val_groups, n_val = [], 0
        for g in groups:                                  # add whole groups until ~20% of photos
            if n_val >= target:
                break
            if n_val + sizes[g] <= 1.3 * target:          # skip a group that is too big
                val_groups.append(g)
                n_val += sizes[g]
        df.loc[df["group"].isin(val_groups), "split"] = "val"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df[["path", "label", "group", "split"]].to_csv(args.out, index=False)
    print(pd.crosstab(df["label"], df["split"], margins=True))
    print("groups per class:", df.groupby("label")["group"].nunique().to_dict())


if __name__ == "__main__":
    main()
