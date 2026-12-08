"""
Step 0: get the full 43-class GTSRB into data/gtsrb/{train,test}/<ClassId>/
and write the track-aware train/val split to data/split.json.

    python prepare_data.py                      # downloads from Kaggle (kagglehub)
    python prepare_data.py --source /path/gtsrb # folder that holds Train.csv / Test.csv
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

import common


def copy_split(root, csv_name, split):
    df = pd.read_csv(root / csv_name)
    out = common.DATA_DIR / split
    copied = 0
    for _, row in df.iterrows():
        src = root / row["Path"]
        dest = out / str(int(row["ClassId"])) / src.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied += 1
    print(f"  {split}: {len(df):,} images listed, {copied:,} copied")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="Folder with Train.csv and Test.csv")
    args = ap.parse_args()

    root = args.source
    if root is None:
        import kagglehub
        root = Path(kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"))
    print(f"Source: {root}")
    print(f"Target: {common.DATA_DIR}")
    copy_split(root, "Train.csv", "train")
    copy_split(root, "Test.csv", "test")

    train, val = common.make_split()
    test = common.load_split("test")
    n_tracks = lambda items: len({common.track_id(p, l) for p, l in items})
    print(f"\nSplit written to {common.SPLIT_FILE}")
    print(f"  train: {len(train):,} images / {n_tracks(train):,} tracks")
    print(f"  val:   {len(val):,} images / {n_tracks(val):,} tracks")
    print(f"  test:  {len(test):,} images")
    print(f"  classes: {len(Counter(l for _, l in train))} train / "
          f"{len(Counter(l for _, l in val))} val / {len(Counter(l for _, l in test))} test")

    overlap = {common.track_id(p, l) for p, l in train} & {common.track_id(p, l) for p, l in val}
    assert not overlap, f"{len(overlap)} tracks appear in both train and val"
    print("  No track appears in both train and val.")


if __name__ == "__main__":
    main()
