"""
Step 0: get the full 43-class GTSRB into data/gtsrb/{train,test}/<ClassId>/
and write the track-aware train/val split to data/split.json.

    python prepare_data.py                      # official GTSRB archives (no login needed)
    DATASET=btsc python prepare_data.py         # second dataset: BelgiumTSC (62 classes, ~250 MB)
    python prepare_data.py --kaggle             # Kaggle copy via kagglehub (needs a Kaggle key)
    python prepare_data.py --source /path/gtsrb # local Kaggle-style folder with Train.csv / Test.csv
"""

import argparse
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

import common

OFFICIAL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
ARCHIVES = ["GTSRB_Final_Training_Images.zip", "GTSRB_Final_Test_Images.zip", "GTSRB_Final_Test_GT.zip"]
BTSC_URL = "https://btsd.ethz.ch/shareddata/BelgiumTSC"
BTSC_ARCHIVES = ["BelgiumTSC_Training.zip", "BelgiumTSC_Testing.zip"]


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


def save_png(src, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.open(src).convert("RGB").save(dest)


def fetch(url, names, raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        zpath = raw / name
        if not zpath.exists():
            print(f"  downloading {name} ...", flush=True)
            urllib.request.urlretrieve(f"{url}/{name}", zpath.with_suffix(".part"))
            zpath.with_suffix(".part").rename(zpath)
        marker = raw / f".{name}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(zpath) as z:
                z.extractall(raw)
            marker.touch()


def prepare_btsc():
    """BelgiumTSC: Training/000CC/TTTTT_FFFFF.ppm and Testing/000CC/*.ppm, labels
    given by the folder. Training files are renamed CCCCC_TTTTT_FFFFF.png so
    common.track_id keeps all images of one physical sign on the same side of
    the train/val split."""
    raw = common.DATA_DIR.parent / "raw_btsc"
    fetch(BTSC_URL, BTSC_ARCHIVES, raw)
    for split, folder in (("train", "Training"), ("test", "Testing")):
        root = next(p for p in raw.rglob(folder) if p.is_dir())
        n = 0
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
            cls = int(cls_dir.name)
            for f in sorted(cls_dir.glob("*.ppm")):
                save_png(f, common.DATA_DIR / split / str(cls) / f"{cls:05d}_{f.stem}.png")
                n += 1
        print(f"  {split}: {n:,} images")


def prepare_official():
    """Official archives: training images are Images/000CC/TTTTT_FFFFF.ppm, test
    images are Images/NNNNN.ppm with labels in GT-final_test.csv. Files are
    converted to PNG and named like the Kaggle copy (CCCCC_TTTTT_FFFFF.png) so
    common.track_id can read the track."""
    raw = common.DATA_DIR.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        zpath = raw / name
        if not zpath.exists():
            print(f"  downloading {name} ...", flush=True)
            urllib.request.urlretrieve(f"{OFFICIAL}/{name}", zpath.with_suffix(".part"))
            zpath.with_suffix(".part").rename(zpath)
        marker = raw / f".{name}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(zpath) as z:
                z.extractall(raw)
            marker.touch()

    train_root = raw / "GTSRB" / "Final_Training" / "Images"
    n = 0
    for cls_dir in sorted(p for p in train_root.iterdir() if p.is_dir()):
        cls = int(cls_dir.name)
        for f in sorted(cls_dir.glob("*.ppm")):
            save_png(f, common.DATA_DIR / "train" / str(cls) / f"{cls:05d}_{f.stem}.png")
            n += 1
    print(f"  train: {n:,} images")

    test_root = raw / "GTSRB" / "Final_Test" / "Images"
    gt = pd.read_csv(raw / "GT-final_test.csv", sep=";")
    for _, row in gt.iterrows():
        src = test_root / row["Filename"]
        save_png(src, common.DATA_DIR / "test" / str(int(row["ClassId"])) / f"{src.stem}.png")
    print(f"  test: {len(gt):,} images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="Kaggle-style folder with Train.csv and Test.csv")
    ap.add_argument("--kaggle", action="store_true", help="Download the Kaggle copy with kagglehub")
    args = ap.parse_args()

    print(f"Target: {common.DATA_DIR}")
    if common.DATASET == "btsc":
        print(f"Source: {BTSC_URL}")
        prepare_btsc()
    elif args.source or args.kaggle:
        root = args.source
        if root is None:
            import kagglehub
            root = Path(kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"))
        print(f"Source: {root}")
        copy_split(root, "Train.csv", "train")
        copy_split(root, "Test.csv", "test")
    else:
        print(f"Source: {OFFICIAL}")
        prepare_official()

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
