"""Train a U-Net (ResNet-34) on comma10k.

Examples
  python train.py                          # full run, 20 epochs
  python train.py --overfit 16 --steps 200 # sanity check, should memorise 16 images
  python train.py --time-steps 20          # time 20 steps and estimate a full run
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import Comma10k, list_split, train_transform, val_transform
from src.metrics import confusion_matrix, iou_from_confusion
from src.model import build_model, get_device
from src.palette import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overfit", type=int, default=0, help="train on this many images only, no augmentation")
    p.add_argument("--steps", type=int, default=200, help="steps for --overfit")
    p.add_argument("--time-steps", type=int, default=0, help="time this many steps, print an estimate, exit")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def loader(ds, batch_size, shuffle, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, drop_last=shuffle)


@torch.no_grad()
def evaluate(model, dl, device, criterion):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    loss_sum, n = 0.0, 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        cm += confusion_matrix(logits.argmax(1), y)
    iou, miou = iou_from_confusion(cm.cpu().numpy())
    return loss_sum / n, iou, miou


def overfit(args, model, device, criterion, train_names):
    """Train on a few images with no augmentation. Loss should go to ~0, otherwise something is broken."""
    ds = Comma10k(train_names[:args.overfit], val_transform())
    dl = loader(ds, min(args.batch_size, len(ds)), True, 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    step, t0 = 0, time.time()
    while step < args.steps:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"step {step:4d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if step >= args.steps:
                break
    _, iou, miou = evaluate(model, loader(ds, 4, False, 0), device, criterion)
    print(f"final train-set mIoU on the {len(ds)} images: {miou:.4f}  per-class: {np.round(iou, 3).tolist()}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    train_names, val_names = list_split()
    print(f"train images: {len(train_names)}  val images: {len(val_names)}")

    if args.overfit:
        return overfit(args, model, device, criterion, train_names)

    train_dl = loader(Comma10k(train_names, train_transform()), args.batch_size, True, args.workers)
    val_dl = loader(Comma10k(val_names, val_transform()), args.batch_size, False, args.workers)
    steps_per_epoch = len(train_dl)
    total_steps = args.epochs * steps_per_epoch

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    if args.time_steps:
        model.train()
        it = iter(train_dl)
        for i in range(args.time_steps + 3):  # 3 warm-up steps are not timed
            if i == 3:
                if device.type == "mps":
                    torch.mps.synchronize()
                t0 = time.time()
            x, y = next(it)
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        per_step = (time.time() - t0) / args.time_steps
        t1 = time.time()
        evaluate(model, val_dl, device, criterion)
        val_time = time.time() - t1
        est = args.epochs * (steps_per_epoch * per_step + val_time)
        print(f"{per_step:.3f} s/step x {steps_per_epoch} steps/epoch + {val_time:.0f} s validation "
              f"= {est / args.epochs / 60:.1f} min/epoch -> {args.epochs} epochs ~ {est / 3600:.2f} h")
        return

    Path("checkpoints").mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)
    csv_path = Path("runs/metrics.csv")
    start_epoch, best_miou = 0, -1.0
    if args.resume and Path("checkpoints/last.pt").exists():
        ck = torch.load("checkpoints/last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best_miou = ck["epoch"] + 1, ck["best_miou"]
        print(f"resumed at epoch {start_epoch}, best mIoU so far {best_miou:.4f}")
    else:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "miou", *[f"iou_{c}" for c in CLASS_NAMES], "lr", "epoch_seconds"])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for step, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps_per_epoch} loss {loss_sum / step:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        train_loss = loss_sum / steps_per_epoch
        val_loss, iou, miou = evaluate(model, val_dl, device, criterion)
        secs = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        print(f"== epoch {epoch + 1}/{args.epochs}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"mIoU {miou:.4f}  " + "  ".join(f"{c} {v:.3f}" for c, v in zip(CLASS_NAMES, iou)) + f"  ({secs / 60:.1f} min)", flush=True)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{miou:.5f}",
                                    *[f"{v:.5f}" for v in iou], f"{lr:.2e}", f"{secs:.0f}"])
        if miou > best_miou:
            best_miou = miou
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "miou": miou, "iou": iou.tolist(),
                        "val_loss": val_loss}, "checkpoints/best.pt")
            print(f"   saved checkpoints/best.pt (mIoU {miou:.4f})", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_miou": best_miou}, "checkpoints/last.pt")
    print(f"done. best val mIoU {best_miou:.4f}")


if __name__ == "__main__":
    main()
