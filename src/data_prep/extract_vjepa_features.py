"""Cache frozen V-JEPA 2 tokens of the 12-class benchmark clips, one folder per observation ratio.

For every clip and ratio: keep the first ceil(ratio * T) frames of the raw video, take NUM_FRAMES
frames spread evenly over that visible part, crop the centred full-height square (the same fixed
crop the R(2+1)D model gets, no actor box), resize to 256 and run the frozen encoder. The pooled
tokens go to <dst>/r<ratio>/<name>.npy as float16 (tokens, 1024). Existing files are skipped, so
an interrupted run just continues.

Run from the project root:
    python -m src.data_prep.extract_vjepa_features                                  # full clips, train + test
    python -m src.data_prep.extract_vjepa_features --splits test --ratios 0.1 0.2   # Task 2
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.rgb.vjepa import RESOLUTION, encode, load_vjepa2_encoder
from src.utils.device import get_device
from src.utils.ntu import load_clips, observed_frames


def read_clip(video, total, ratio, num_frames, size=RESOLUTION):
    """uint8 (num_frames, size, size, 3) RGB frames from the first `ratio` of the video."""
    seen = observed_frames(total, ratio)
    edges = np.linspace(0, seen, num_frames + 1)
    wanted = np.clip(np.floor((edges[:-1] + edges[1:]) / 2).astype(int), 0, seen - 1)
    need, got = set(wanted.tolist()), {}
    cap = cv2.VideoCapture(str(video))
    for i in range(int(wanted.max()) + 1):
        if not cap.grab():
            break
        if i in need:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            x0 = (w - h) // 2
            got[i] = cv2.resize(frame[:, x0:x0 + h], (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    cap.release()
    if not got:
        raise IOError("could not decode %s" % video)
    # a truncated video repeats its last decoded frame rather than being dropped
    last, frames = got[min(got)], []
    for i in wanted:
        last = got.get(int(i), last)
        frames.append(last)
    return np.ascontiguousarray(np.stack(frames))


class Videos(Dataset):
    def __init__(self, clips, src, ratio, num_frames):
        self.clips, self.src, self.ratio, self.num_frames = clips, Path(src), ratio, num_frames

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        frames = read_clip(self.src / c["video"], int(c["video_frames"]), self.ratio, self.num_frames)
        return torch.from_numpy(frames), c["name"]


def init_worker(_):
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/ntu60/nturgbd_raw/rgb_subset")
    ap.add_argument("--dst", default="data/processed/ntu60/vjepa2_vitl")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--protocol", default="cs", help="csval: also allows --splits val (Task 5)")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--pool", type=int, default=4, help="spatial token grid kept per time step")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only N clips per split (testing)")
    ap.add_argument("--full-precision", action="store_true", help="float32 encoder (2.4x slower on MPS)")
    args = ap.parse_args()

    device = get_device()
    encoder = load_vjepa2_encoder().to(device)
    if not args.full_precision and device.type != "cpu":
        encoder = encoder.half()

    for ratio in args.ratios:
        out = Path(args.dst) / ("r%.2f" % ratio)
        out.mkdir(parents=True, exist_ok=True)
        clips = [c for split in args.splits for c in load_clips(split, protocol=args.protocol)[:args.limit or None]]
        todo = [c for c in clips if not (out / (c["name"] + ".npy")).exists()]
        print("ratio %.2f: %d clips, %d to encode -> %s" % (ratio, len(clips), len(todo), out), flush=True)
        loader = DataLoader(Videos(todo, args.src, ratio, args.num_frames), args.batch_size,
                            num_workers=args.num_workers, worker_init_fn=init_worker)
        t0, done = time.time(), 0
        for frames, names in loader:
            tokens = encode(encoder, frames, pool=args.pool).cpu().numpy().astype(np.float16)
            for name, tok in zip(names, tokens):
                tmp = out / (name + ".tmp")
                with open(tmp, "wb") as f:
                    np.save(f, tok)
                os.replace(tmp, out / (name + ".npy"))
            done += len(names)
            if done % (args.batch_size * 100) == 0:
                rate = done / (time.time() - t0)
                print("  %d/%d  %.1f clips/s  ~%.0f min left" % (done, len(todo), rate, (len(todo) - done) / rate / 60),
                      flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
