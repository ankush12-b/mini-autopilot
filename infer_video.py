"""Paint road-segmentation predictions over every frame of a video.

  python infer_video.py --input clip.mp4 --output clip_seg.mp4

overlay = 0.5 * frame + 0.5 * PALETTE[mask]
"""
import argparse
import subprocess
import time

import cv2
import numpy as np
import torch

from src.dataset import IMG_H, IMG_W, to_tensor
from src.model import build_model, get_device
from src.palette import PALETTE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    model = build_model(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"input: {w}x{h} @ {fps_in:.1f} fps")

    # Pipe raw frames to ffmpeg -> H.264 MP4 that QuickTime/browsers can play.
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", f"{fps_in}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.output],
        stdin=subprocess.PIPE)
    palette_bgr = PALETTE[:, ::-1].astype(np.float32)

    n, model_time, t0 = 0, 0.0, time.time()
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = to_tensor(cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR))[None].to(device)
            tm = time.time()
            mask = model(x).argmax(1)[0].to(torch.uint8).cpu().numpy()  # .cpu() waits for the GPU
            model_time += time.time() - tm
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            overlay = 0.5 * frame.astype(np.float32) + 0.5 * palette_bgr[mask]
            ffmpeg.stdin.write(overlay.astype(np.uint8).tobytes())
            n += 1
    cap.release()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    total = time.time() - t0
    print(f"frames: {n}   end-to-end: {n / total:.1f} fps   model only: {n / model_time:.1f} fps")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
