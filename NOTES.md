# Notes

Things I ran into while building this, roughly in order.

## Environment

Python 3.12 from Homebrew. The system default was 3.15 but some wheels weren't out for it yet.
torch 2.15 on MPS works fine for this model, no CPU fallback needed. Full pins are in requirements.txt.

## Data

A plain sparse clone of comma10k kept stalling around 1.8 GB (no bytes moving for minutes), so
scripts/fetch_data.sh pulls imgs/ and masks/ in 100 small batches with a git low-speed timeout and
3 retries per batch. Took about 13 minutes on my connection. About 14 GB on disk including .git.

- All images and masks are 874x1164. I train at 448x576.
- Some file names start with h or u instead of four digits, the last sparse-checkout pass picks those up.
- Split: names ending in 9.png are validation (the dataset's own convention), so 8911 train / 977 val.
- Class pixel shares: road 19.3%, lane markings 0.6%, undrivable 51.9%, movable 2.9%, my car 25.3%.
  No pixels with colours outside the class table.
- Masks get converted to uint8 index PNGs in data/cache/masks once (under a minute with 8 processes).

## Overfit check

Before the real run I trained on 16 images with no augmentation for 200 steps:
loss went 1.72 -> 0.71 (step 10) -> 0.10 (step 100) -> 0.037 (step 200), mIoU on those images 0.94.
Lane markings were the slowest to memorise (0.79). Log: runs/overfit.log.

## Training run

Timed 20 steps first: 0.44 s/step, about 12 min per epoch with validation, so ~4 h for 20 epochs.

It took three goes to get through it:

1. The Mac shut itself down about 8 minutes into epoch 1 (runs/train_attempt1_interrupted.log).
   Nothing saved yet, so I restarted from scratch.
2. The second run got through 9 epochs and then died when the terminal session that launched it closed
   (runs/train_attempt2_epochs1-9.log). No crash, just the parent process going away.
3. Resumed from checkpoints/last.pt with nohup so it wouldn't depend on the terminal, and it finished
   epochs 10-20 (runs/train_resume.log).

Epoch 12 took 26 min instead of 13, no idea why, the loss looked normal.
Best checkpoint was epoch 17 (val mIoU 0.8907). Epochs 17-20 are all within 0.001 of each other.
Final train loss 0.035, val loss 0.048.

## Video inference

No real dashcam clip yet, so outputs/test_clip.mp4 is 200 validation frames stitched together with ffmpeg at 10 fps.
62 fps for the model alone, 35 fps end to end with decoding and encoding.
Don't time this while training is running. The first time I ran it, training was still going and it only got 21 / 16 fps.

## Dark frames and failures

Used mean brightness (grey level 0-255) to pull out night frames from the validation set.
Brightness ranges from 9 to 136, median 76.

| Subset | n | mIoU | lane | movable |
|---|---|---|---|---|
| all | 977 | 0.891 | 0.688 | 0.864 |
| brightness < 60 | 295 | 0.877 | 0.686 | 0.806 |
| brightness < 30 (actual night) | 120 | 0.869 | 0.733 | 0.721 |

Almost all of the night drop is cars, which at night are mostly headlights and tail-lights.
Lane markings actually do better at night. I think most night frames in comma10k are on lit highways
with reflective paint, while the daytime ones include a lot of faded suburban markings.

Brightness doesn't catch rain or snow. Those show up in the worst-6 list instead (outputs/failure_cases.png):
two snowy roads, a wet road seen through the wiper, a parking lot where the labels and the model disagree
about what counts as road, and a couple of frames that are basically fine but have a few stray lane pixels.
That last kind scores badly per image because lane IoU drops to 0 when the label has no lane pixels at all.

Ideas for later: weight the lane class in the loss, train at full resolution, smooth predictions across video frames.
