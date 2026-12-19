"""
Shared code for the paper experiments: paths, class metadata, the
track-aware train/val split, datasets, transforms, models and the loss.

Every other script imports from here so the recipe is defined in one place.
"""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "TotalDataSetLLm"))

from model_architectures import MODEL_REGISTRY  # noqa: E402
from llm_reviewer import SIGN_NAMES, SEMANTIC_GROUPS, get_semantic_group  # noqa: E402,F401

# DATASET=gtsrb (default) or DATASET=btsc (Belgium Traffic Sign Classification,
# the second dataset). GTSRB keeps the original paths; every other dataset gets
# its own runs/<dataset>/ folder so nothing is mixed up.
DATASET = os.environ.get("DATASET", "gtsrb").lower()
if DATASET not in ("gtsrb", "btsc"):
    raise ValueError(f"DATASET must be gtsrb or btsc, got {DATASET!r}")

if DATASET == "gtsrb":
    DATA_DIR = Path(os.environ.get("GTSRB_DIR", ROOT / "data" / "gtsrb"))
    SPLIT_FILE = Path(os.environ.get("GTSRB_SPLIT", ROOT / "data" / "split.json"))
    OUT_ROOT = ROOT
    NUM_CLASSES = 43
else:
    DATA_DIR = ROOT / "data" / DATASET
    SPLIT_FILE = ROOT / "data" / f"split_{DATASET}.json"
    OUT_ROOT = ROOT / "runs" / DATASET
    NUM_CLASSES = 62
    # Class names and semantic groups exist only for GTSRB, so the rule-based
    # reviewer and the vision-language study are GTSRB-only.
    SIGN_NAMES = {i: f"class {i}" for i in range(NUM_CLASSES)}
    SEMANTIC_GROUPS = {}

CKPT_DIR = OUT_ROOT / "checkpoints"
LOGIT_DIR = OUT_ROOT / "outputs" / "logits"
RESULT_DIR = OUT_ROOT / "outputs" / "results"
FIG_DIR = OUT_ROOT / "outputs" / "figures"

IMG_SIZE = 32
MEAN = [0.3337, 0.3064, 0.3171]
STD = [0.2672, 0.2564, 0.2629]
MODELS = ["convnext_tiny", "resnet18", "efficientnet_b0"]

# Same per-model settings as TotalDataSetLLm/colab_llm.ipynb (CELL 7)
# 30 epochs = exactly two cosine cycles (10 + 20 epochs, T_0=10, T_mult=2), so
# every run ends at the learning-rate minimum. No early stopping: patience 10
# cut runs off right after the restart at epoch 10, before the second cycle
# finished. The best epoch is still chosen on validation.
TRAIN_CFG = {
    "convnext_tiny":   {"epochs": 30, "lr": 4e-4},
    "resnet18":        {"epochs": 30, "lr": 8e-4},
    "efficientnet_b0": {"epochs": 30, "lr": 6e-4},
}
BATCH_SIZE = 128
PATIENCE = None  # set an int to re-enable early stopping
VAL_FRACTION = 0.10
SPLIT_SEED = 0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data index ──────────────────────────────────────────────────────────────
# Folders are named by ClassId. We map the folder name to an int label
# ourselves: torchvision's ImageFolder sorts names as strings ("0","1","10",…),
# which silently shuffles the label order.

def list_split(split):
    root = DATA_DIR / split
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Run prepare_data.py first.")
    items = []
    for d in sorted(root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        if d.is_dir() and d.name.isdigit():
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in (".png", ".ppm", ".jpg"):
                    items.append((str(f), int(d.name)))
    return items


def track_id(path, label):
    """GTSRB training files are named CCCCC_TTTTT_FFFFF.png (class, track, frame).
    All ~30 frames of one track show the same physical sign, so they must
    stay on the same side of the train/val split."""
    parts = Path(path).stem.split("_")
    return (label, parts[1] if len(parts) == 3 else Path(path).stem)


def make_split():
    """Hold out VAL_FRACTION of the tracks of every class as validation."""
    items = list_split("train")
    by_class = defaultdict(lambda: defaultdict(list))
    for path, label in items:
        by_class[label][track_id(path, label)].append(path)

    rng = random.Random(SPLIT_SEED)
    train, val = [], []
    for label in sorted(by_class):
        tracks = sorted(by_class[label])
        rng.shuffle(tracks)
        # A class with a single track keeps it for training (only happens in BTSC).
        n_val = max(1, round(len(tracks) * VAL_FRACTION)) if len(tracks) > 1 else 0
        for i, t in enumerate(tracks):
            dest = val if i < n_val else train
            dest.extend((p, label) for p in by_class[label][t])

    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rel = lambda lst: [(os.path.relpath(p, DATA_DIR), l) for p, l in lst]
    SPLIT_FILE.write_text(json.dumps({"train": rel(train), "val": rel(val)}))
    return train, val


def load_split(name):
    """name: 'train' | 'val' | 'test'. Returns [(abs_path, label), ...]."""
    if name == "test":
        return list_split("test")
    if not SPLIT_FILE.exists():
        make_split()
    data = json.loads(SPLIT_FILE.read_text())
    return [(str(DATA_DIR / p), l) for p, l in data[name]]


# ── Transforms (same as colab_llm.ipynb CELL 4 / CELL 9B) ───────────────────

class AddGaussianNoise:
    def __init__(self, std=0.02):
        self.std = std

    def __call__(self, t):
        return torch.clamp(t + torch.randn_like(t) * self.std, 0.0, 1.0)


class Brightness:
    """Fixed brightness change (a class, not a lambda, so DataLoader workers can pickle it)."""

    def __init__(self, factor):
        self.factor = factor

    def __call__(self, img):
        return transforms.functional.adjust_brightness(img, self.factor)


normalize = transforms.Normalize(MEAN, STD)

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 4, IMG_SIZE + 4)),
    transforms.RandomCrop(IMG_SIZE, padding=2, fill=128),
    transforms.RandomRotation(20, fill=128),
    transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.85, 1.15), fill=128),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
    transforms.RandomAdjustSharpness(2.0, p=0.3),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
    transforms.ToTensor(),
    AddGaussianNoise(0.02),
    normalize,
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    normalize,
])

# Deterministic TTA views (the notebook's ColorJitter view was random; it is
# fixed here so results are reproducible).
tta_transforms = [
    test_transform,
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomRotation((10, 10), fill=128),
                        transforms.ToTensor(), normalize]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomRotation((-10, -10), fill=128),
                        transforms.ToTensor(), normalize]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        Brightness(1.15),
                        transforms.ToTensor(), normalize]),
    transforms.Compose([transforms.Resize((IMG_SIZE + 4, IMG_SIZE + 4)),
                        transforms.CenterCrop(IMG_SIZE),
                        transforms.ToTensor(), normalize]),
]


class SignDataset(Dataset):
    """items: [(path, label)]. `corrupt` is an optional fn(PIL, idx) -> PIL
    applied before the transform (used for the corruption benchmark)."""

    def __init__(self, items, transform, corrupt=None):
        self.items = items
        self.transform = transform
        self.corrupt = corrupt

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.corrupt is not None:
            img = self.corrupt(img, idx)
        return self.transform(img), label


# ── Models and loss ─────────────────────────────────────────────────────────

def build_model(name, pretrained=True):
    return MODEL_REGISTRY[name](num_classes=NUM_CLASSES, pretrained=pretrained)


class CombinedLoss(nn.Module):
    """Label smoothing + focal loss, as in colab_llm.ipynb (CELL 6)."""

    def __init__(self, smoothing=0.1, gamma=1.0):
        super().__init__()
        self.smoothing = smoothing
        self.gamma = gamma

    def forward(self, pred, target):
        n = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, target.view(-1, 1), 1)
        smooth = one_hot * (1 - self.smoothing) + self.smoothing / n
        log_p = F.log_softmax(pred, dim=1)
        focal_w = (1 - torch.exp(log_p)) ** self.gamma
        return -(smooth * focal_w * log_p).sum(1).mean()


def ckpt_path(model, seed, tag="main"):
    return CKPT_DIR / tag / f"{model}_s{seed}.pt"


def logit_path(split, tag="main"):
    """One file per split, holding `labels` and one logit array per checkpoint
    (key "<model>_s<seed>")."""
    return LOGIT_DIR / tag / f"{split}.npz"
