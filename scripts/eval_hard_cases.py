"""Compare mIoU on dark (night / tunnel / heavy-rain) validation frames against the rest,
and save the 6 worst predictions to outputs/failure_cases.png.

Hard cases are picked by brightness: mean luma (0-255) of the image below --dark-threshold.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import CACHE_DIR, DATA_ROOT, IMG_H, IMG_W, list_split, read_rgb, to_tensor
from src.metrics import confusion_matrix, iou_from_confusion
from src.model import build_model, get_device
from src.palette import CLASS_NAMES, NUM_CLASSES, index_to_rgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--dark-threshold", type=float, default=60.0)
    args = p.parse_args()

    device = get_device()
    model = build_model(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    _, val = list_split()

    rows = []  # (name, brightness, per-image confusion matrix)
    with torch.no_grad():
        for i, name in enumerate(val):
            img = read_rgb(DATA_ROOT / "imgs" / name)
            gt = cv2.imread(str(CACHE_DIR / name), cv2.IMREAD_UNCHANGED)
            gt = cv2.resize(gt, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
            small = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
            brightness = float(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).mean())
            pred = model(to_tensor(small)[None].to(device)).argmax(1)[0].cpu()
            cm = confusion_matrix(pred, torch.from_numpy(gt.astype(np.int64))).numpy()
            rows.append((name, brightness, cm))
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(val)}", flush=True)

    b = np.array([r[1] for r in rows])
    print(f"brightness: min {b.min():.0f}  p5 {np.percentile(b, 5):.0f}  median {np.median(b):.0f}  max {b.max():.0f}")
    hard = [r for r in rows if r[1] < args.dark_threshold]
    rest = [r for r in rows if r[1] >= args.dark_threshold]

    results = {}
    for label, group in [("all", rows), ("hard (dark)", hard), ("rest", rest)]:
        iou, miou = iou_from_confusion(sum(r[2] for r in group))
        results[label] = {"n": len(group), "miou": miou, "iou": iou.tolist()}
        print(f"{label:<12} n={len(group):4d}  mIoU {miou:.4f}  " + "  ".join(f"{c} {v:.3f}" for c, v in zip(CLASS_NAMES, iou)))

    # worst 6 by per-image mIoU
    per_img = sorted(((iou_from_confusion(r[2])[1], r) for r in rows), key=lambda t: t[0])[:6]
    fig, axes = plt.subplots(6, 3, figsize=(15, 22))
    with torch.no_grad():
        for row_ax, (miou, (name, bright, _)) in zip(axes, per_img):
            img = cv2.resize(read_rgb(DATA_ROOT / "imgs" / name), (IMG_W, IMG_H))
            gt = cv2.resize(cv2.imread(str(CACHE_DIR / name), cv2.IMREAD_UNCHANGED), (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
            pred = model(to_tensor(img)[None].to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
            for ax, im, title in zip(row_ax, [img, index_to_rgb(gt), index_to_rgb(pred)],
                                     [f"{name[:30]}  (brightness {bright:.0f})", "ground truth", f"prediction  (mIoU {miou:.3f})"]):
                ax.imshow(im); ax.set_title(title, fontsize=9); ax.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/failure_cases.png", dpi=70)
    print("saved outputs/failure_cases.png")
    results["worst6"] = [{"name": r[0], "miou": m, "brightness": r[1]} for m, r in per_img]
    results["dark_threshold"] = args.dark_threshold
    Path("runs/hard_cases.json").write_text(json.dumps(results, indent=2))
    print("saved runs/hard_cases.json")


if __name__ == "__main__":
    main()
