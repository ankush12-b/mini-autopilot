"""Convert masks to class indices and print split sizes, class frequencies and the share of unknown colours.
Also saves outputs/data_samples.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import DATA_ROOT, CACHE_DIR, build_cache, list_split, read_rgb
from src.palette import CLASS_NAMES, index_to_rgb
import cv2

UNKNOWN_LIMIT = 1.0  # percent


def main():
    train, val = list_split()
    n_imgs = len(list((DATA_ROOT / "imgs").glob("*.png")))
    print(f"images in imgs/: {n_imgs}   usable image/mask pairs: {len(train) + len(val)}")
    print(f"train: {len(train)}   val: {len(val)}  (val = names ending in '9.png')")

    stats = build_cache(train + val)
    print(f"mask resolutions (H, W): {stats['shapes']}")

    totals = np.sum(np.array(list(stats["per_file"].values()), dtype=np.int64), axis=0)
    total = totals.sum()
    print("\nclass pixel frequencies (all pairs):")
    for name, c in zip(CLASS_NAMES, totals[:-1]):
        print(f"  {name:<14} {100 * c / total:6.2f}%")
    unknown_pct = 100 * totals[-1] / total
    print(f"  {'unknown->255':<14} {unknown_pct:6.3f}%")

    worst = sorted(stats["per_file"].items(), key=lambda kv: kv[1][-1] / sum(kv[1]), reverse=True)[:5]
    print("files with most unknown pixels:", [(n, f"{100 * c[-1] / sum(c):.2f}%") for n, c in worst])

    # 4 sample images next to their coloured (converted) masks
    rng = np.random.default_rng(0)
    picks = rng.choice(train + val, 4, replace=False)
    fig, axes = plt.subplots(4, 2, figsize=(10, 15))
    for row, name in zip(axes, picks):
        row[0].imshow(read_rgb(DATA_ROOT / "imgs" / name)); row[0].set_title(name)
        row[1].imshow(index_to_rgb(cv2.imread(str(CACHE_DIR / name), cv2.IMREAD_UNCHANGED))); row[1].set_title("class mask")
        for a in row: a.axis("off")
    plt.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    plt.savefig("outputs/data_samples.png", dpi=80)
    print("\nsaved outputs/data_samples.png")

    if unknown_pct > UNKNOWN_LIMIT:
        print(f"\nwarning: {unknown_pct:.3f}% of mask pixels have unknown colours (expected < {UNKNOWN_LIMIT}%)")
        sys.exit(1)


if __name__ == "__main__":
    main()
