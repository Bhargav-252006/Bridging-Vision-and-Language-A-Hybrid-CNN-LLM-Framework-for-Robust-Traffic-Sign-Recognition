"""
Step 1: train one model with one seed. The best epoch is chosen on the
held-out VALIDATION split; the test set is never touched here.

    python train.py --model convnext_tiny --seed 0
    python train.py --model resnet18 --seed 1 --loss ce --no-mixup --tag ce   # ablation
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler

import common


def evaluate(model, loader, device):
    model.eval()
    loss, correct, total = 0.0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss += F.cross_entropy(out.float(), y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
    return loss / total, 100.0 * correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=common.MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=["combined", "ce"], default="combined",
                    help="combined = label smoothing 0.1 + focal (paper recipe); ce = plain cross-entropy")
    ap.add_argument("--no-mixup", action="store_true")
    ap.add_argument("--tag", default="main", help="Sub-folder for checkpoints (keeps ablations apart)")
    ap.add_argument("--epochs", type=int, help="Override the per-model epoch count")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="Use only N train/val images (smoke test)")
    args = ap.parse_args()

    common.seed_everything(args.seed)
    device = common.get_device()
    cfg = dict(common.TRAIN_CFG[args.model])
    if args.epochs:
        cfg["epochs"] = args.epochs
    use_mixup = not args.no_mixup

    train_items, val_items = common.load_split("train"), common.load_split("val")
    if args.limit:
        rng = np.random.default_rng(0)
        train_items = [train_items[i] for i in rng.choice(len(train_items), args.limit, replace=False)]
        val_items = val_items[: args.limit // 4]

    labels = np.array([l for _, l in train_items])
    counts = np.bincount(labels, minlength=common.NUM_CLASSES)
    weights = torch.as_tensor(len(labels) / counts[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, len(weights),
                                    generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(common.SignDataset(train_items, common.train_transform),
                              batch_size=common.BATCH_SIZE, sampler=sampler,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(common.SignDataset(val_items, common.test_transform),
                            batch_size=common.BATCH_SIZE * 2, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = common.build_model(args.model, pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    criterion = common.CombinedLoss(0.1, 1.0) if args.loss == "combined" else nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    mix_rng = np.random.default_rng(args.seed)

    out_path = common.ckpt_path(args.model, args.seed, args.tag)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{args.model} seed={args.seed} loss={args.loss} mixup={use_mixup} "
          f"epochs={cfg['epochs']} lr={cfg['lr']} | train={len(train_items):,} val={len(val_items):,} | {device}")

    history, best_acc, best_loss, best_epoch, stale = [], -1.0, float("inf"), -1, 0
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            mixed = use_mixup and mix_rng.random() < 0.3
            if mixed:
                lam = float(mix_rng.beta(0.4, 0.4))
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
                y2 = y[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x)
                loss = (lam * criterion(out, y) + (1 - lam) * criterion(out, y2)) if mixed else criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * y.numel()
            seen += y.numel()
        scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": run_loss / seen,
                        "val_loss": val_loss, "val_acc": val_acc})
        # Ties on accuracy are broken by validation loss.
        improved = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
        if improved:
            best_acc, best_loss, best_epoch, stale = val_acc, val_loss, epoch + 1, 0
            torch.save({"model": args.model, "state_dict": model.state_dict()}, out_path)
        else:
            stale += 1
        print(f"  epoch {epoch + 1:3d} | train loss {run_loss / seen:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.2f}%{'  *' if improved else ''}", flush=True)
        if common.PATIENCE and stale >= common.PATIENCE:
            print(f"  early stop: no val improvement for {common.PATIENCE} epochs")
            break

    elapsed = time.time() - t0
    meta = {"model": args.model, "seed": args.seed, "loss": args.loss, "mixup": use_mixup,
            "tag": args.tag, "config": cfg, "best_epoch": best_epoch, "best_val_acc": best_acc,
            "best_val_loss": best_loss, "train_seconds": elapsed,
            "params": sum(p.numel() for p in model.parameters()), "history": history}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"done in {elapsed / 60:.1f} min | best val acc {best_acc:.2f}% (epoch {best_epoch}) | {out_path}")


if __name__ == "__main__":
    main()
