"""
Step 2: run every trained checkpoint over val, test, the TTA views of test
and all corrupted test sets, and save the raw logits. All later analysis
(calibration, gate, baselines, LLM) works from these files, so the GPU is
only needed for this step and for training.

    python predict.py                    # everything for tag "main"
    python predict.py --tag ce --no-corruptions
"""

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import common
import corruptions


def load_models(tag, device):
    models = {}
    for path in sorted((common.CKPT_DIR / tag).glob("*.pt")):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        m = common.build_model(ckpt["model"], pretrained=False)
        m.load_state_dict(ckpt["state_dict"])
        models[path.stem] = m.to(device).eval()
    if not models:
        raise SystemExit(f"No checkpoints in {common.CKPT_DIR / tag}. Run train.py first.")
    return models


def run_split(split, dataset, models, device, args):
    out = common.logit_path(split, args.tag)
    if out.exists() and not args.overwrite:
        with np.load(out) as f:
            missing = set(models) - set(f.files)
        if not missing:
            print(f"  {split}: exists, skipping")
            return
        print(f"  {split}: exists but lacks {sorted(missing)}, recomputing")
    loader = DataLoader(dataset, batch_size=512, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    logits = {k: [] for k in models}
    labels = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            for k, m in models.items():
                logits[k].append(m(x).float().cpu().numpy())
            labels.append(y.numpy())
    arrays = {k: np.concatenate(v) for k, v in logits.items()}
    labels = np.concatenate(labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, labels=labels, **arrays)
    accs = [f"{k}={100 * (v.argmax(1) == labels).mean():.2f}" for k, v in arrays.items()]
    print(f"  {split}: {len(labels):,} images, {time.time() - t0:.0f}s | {' '.join(accs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--no-corruptions", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="Use only the first N images per split (smoke test)")
    args = ap.parse_args()

    device = common.get_device()
    models = load_models(args.tag, device)
    print(f"{len(models)} checkpoints: {', '.join(models)}")

    cut = (lambda items: items[: args.limit]) if args.limit else (lambda items: items)
    val, test = cut(common.load_split("val")), cut(common.load_split("test"))

    run_split("val", common.SignDataset(val, common.test_transform), models, device, args)
    run_split("test", common.SignDataset(test, common.test_transform), models, device, args)
    for i, tfm in enumerate(common.tta_transforms[1:], start=1):
        run_split(f"test_tta{i}", common.SignDataset(test, tfm), models, device, args)

    if not args.no_corruptions:
        for name in corruptions.CORRUPTIONS:
            for sev in corruptions.SEVERITIES:
                ds = common.SignDataset(test, common.test_transform,
                                        corrupt=corruptions.make_corrupter(name, sev))
                run_split(corruptions.split_name(name, sev), ds, models, device, args)


if __name__ == "__main__":
    main()
