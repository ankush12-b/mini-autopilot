# mini-autopilot

Road segmentation for dashcam video. It's a U-Net with a ResNet-34 encoder, trained on
[comma10k](https://github.com/commaai/comma10k) to label each pixel of a frame as one of 5 classes.
`infer_video.py` draws the predictions on top of a video.

| Index | Class | Colour |
|---|---|---|
| 0 | road | `#402020` |
| 1 | lane markings | `#ff0000` |
| 2 | undrivable | `#808060` |
| 3 | movable (cars, people, animals) | `#00ff66` |
| 4 | my car (own hood) | `#cc00ff` |

I trained it on an M5 Pro Mac (24 GB) with PyTorch's `mps` backend. If MPS isn't available it runs on the CPU.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.backends.mps.is_available())"   # True on Apple Silicon
```

`ffmpeg` must be on your PATH for video output (`brew install ffmpeg`).

## Data

```bash
df -h .                        # needs ~15 GB free
bash scripts/fetch_data.sh     # sparse clone of comma10k imgs/ + masks/ only, in resumable batches
python scripts/check_data.py   # caches class-index masks to data/cache/, prints split + class stats,
                               # writes outputs/data_samples.png
```

Validation is every file whose name ends in `9.png`, the dataset's own convention: 8,911 train / 977 val images.
Images are 874x1164 and get resized to 448x576 for training.

## Train

```bash
python train.py --overfit 16 --steps 200   # sanity check: loss should approach 0
python train.py --time-steps 20            # time a few steps and estimate the full run
python train.py                            # full run: 20 epochs, ~4 h on an M5 Pro
python train.py --resume                   # continue from checkpoints/last.pt after an interruption
```

Settings: AdamW with lr 3e-4 and weight decay 1e-4, cosine schedule stepped every batch, cross-entropy with `ignore_index=255`, batch size 8.
Augmentation is a horizontal flip, brightness/contrast jitter and a small scale/shift.
Metrics for each epoch are appended to `runs/metrics.csv` and the checkpoint with the best validation mIoU is saved to `checkpoints/best.pt`.

## Run on a video

```bash
python infer_video.py --input clip.mp4 --output clip_seg.mp4
```

Each output frame is `0.5 * frame + 0.5 * PALETTE[mask]`. At the end it prints the frame rate, both end to end and for the model on its own.

## Results

20 epochs took about 4.3 hours. The best epoch was 17. Scores are on the 977 validation images.

| Class | IoU |
|---|---|
| road | 0.938 |
| lane markings | 0.688 |
| undrivable | 0.978 |
| movable | 0.864 |
| my car | 0.986 |
| mean IoU | 0.891 |

Per-epoch numbers are in `runs/metrics.csv`.

To see how it does in the dark, `scripts/eval_hard_cases.py` splits the validation set by mean image brightness:

| Subset | Images | mIoU | movable IoU |
|---|---|---|---|
| all | 977 | 0.891 | 0.864 |
| dark (brightness < 60: night, dusk, tunnels) | 295 | 0.877 | 0.806 |
| very dark (brightness < 30: true night) | 120 | 0.869 | 0.721 |

Most of the drop at night is in the movable class, since cars at night are mostly just headlights. Road and lane markings barely change.
The 6 worst validation predictions are in `outputs/failure_cases.png`. Only one of them is a night shot. Two are snowy roads,
and in a couple of others the model is mostly right but adds a few lane pixels where the label has none. More detail in [NOTES.md](NOTES.md).

On the M5 Pro, `infer_video.py` does 62 fps for the model alone and 35 fps including video decoding and encoding (1164x874 input).

## Limitations

This is a learning project. Don't use it for anything that controls a car.

- It looks at one camera and one frame at a time. There's no smoothing between frames, so the masks flicker a bit in video.
- comma10k is mostly shot with the same kind of dashcam. Other cameras or mounting heights will probably do worse, and the "my car" class expects the hood to be in view.
- Lane markings are under 1% of the pixels and are the weakest class, especially when they're worn or partly covered.
- Night frames score lower, mostly because of missed cars (see the table above).
