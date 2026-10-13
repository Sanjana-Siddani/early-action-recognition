"""Cache fixed-length RGB clips from the raw NTU .avi files of the 12-class benchmark.

For every clip in data/metadata/ntu12_clips.csv: sample NUM_FRAMES frames uniformly over the
whole video, crop a square, resize to SIZE x SIZE and save a uint8 (NUM_FRAMES, SIZE, SIZE, 3) .npy.

--crop full (default): the centred full-height square of the 1920x1080 frame, the same for every
video. No person localisation of any kind, so the RGB model gets nothing from the skeletons and
its accuracy can be compared with the pose model's.

--crop actor: a square around the actor, taken from the skeleton's 2D colour-space joints (one
box per clip). This is what the first RGB baseline used; it hands the RGB model the skeleton's
knowledge of where the person is, so it is kept only as an ablation.

Run from the project root:
    python -m src.data_prep.extract_rgb_frames
"""
import argparse
import csv
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.ntu import load_clips, parse_name

IMG_W, IMG_H = 1920, 1080
FULL_BOX = ((IMG_W - IMG_H) // 2, 0, IMG_H)   # centred full-height square
MARGIN = 1.3      # crop side = MARGIN * actor extent
MIN_SIDE = 360    # don't zoom in further than this (px in the 1080p frame)


def skeleton_color_xy(path):
    """(N, 2) colour-space joint positions of every body in every frame of a .skeleton file."""
    with open(path) as f:
        lines = f.read().split("\n")
    n_frames = int(lines[0])
    i, pts = 1, []
    for _ in range(n_frames):
        n_bodies = int(lines[i]); i += 1
        for _ in range(n_bodies):
            i += 1                       # body info line
            n_joints = int(lines[i]); i += 1
            for _ in range(n_joints):
                v = lines[i].split(); i += 1
                pts.append((float(v[5]), float(v[6])))   # colorX, colorY
    return np.asarray(pts, dtype=np.float64)


def actor_box(name, skel_dirs):
    """(x0, y0, side, source) of the square crop around the actor, in 1080p pixel coordinates."""
    for d in skel_dirs:
        p = Path(d) / (name + ".skeleton")
        if p.exists():
            try:
                pts = skeleton_color_xy(p)
            except (ValueError, IndexError):
                break
            if pts.ndim != 2:            # skeleton file with no tracked bodies at all
                break
            ok = np.isfinite(pts).all(1) & (pts[:, 0] > 0) & (pts[:, 0] < IMG_W) \
                & (pts[:, 1] > 0) & (pts[:, 1] < IMG_H)
            pts = pts[ok]
            if len(pts) < 25:
                break
            # 2nd-98th percentile: ignore stray noisy joints / ghost bodies
            x0, x1 = np.percentile(pts[:, 0], [2, 98])
            y0, y1 = np.percentile(pts[:, 1], [2, 98])
            side = float(np.clip(MARGIN * max(x1 - x0, y1 - y0), MIN_SIDE, IMG_H))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bx = float(np.clip(cx - side / 2, 0, IMG_W - side))
            by = float(np.clip(cy - side / 2, 0, IMG_H - side))
            return int(bx), int(by), int(side), "skeleton"
    return FULL_BOX + ("fallback",)


def process(job):
    video, name, dst, skel_dirs, num_frames, size = job
    out = Path(dst) / (name + ".npy")
    x0, y0, side, source = actor_box(name, skel_dirs) if skel_dirs else FULL_BOX + ("full",)

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    row = dict(name=name, **parse_name(name), n_frames=n, crop_x0=x0, crop_y0=y0,
               crop_side=side, crop_source=source, status="ok")
    if out.exists():
        cap.release()
        return row
    if n <= 0:
        row["status"] = "no_frames"
        return row

    wanted = np.linspace(0, n - 1, num_frames).round().astype(int)
    need = set(wanted.tolist())
    got = {}
    for i in range(n):
        if not cap.grab():
            break
        if i in need:
            ok, frame = cap.retrieve()
            if not ok:
                break
            crop = frame[y0:y0 + side, x0:x0 + side]
            got[i] = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]  # BGR->RGB
    cap.release()
    if not got:
        row["status"] = "decode_failed"
        return row

    # a truncated video repeats its last decoded frame rather than being dropped
    last, frames = None, []
    for i in wanted:
        last = got.get(int(i), last if last is not None else got[min(got)])
        frames.append(last)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(np.stack(frames)))
    os.replace(tmp, out)
    return row


def init_worker():
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/ntu60/nturgbd_raw/rgb_subset")
    ap.add_argument("--crop", choices=["full", "actor"], default="full")
    ap.add_argument("--dst", default=None, help="default: data/processed/ntu60/rgb_frames_<crop>")
    ap.add_argument("--skel-dir", default="data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons",
                    help="only read with --crop actor")
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (testing)")
    ap.add_argument("--index-name", default="index.csv")
    args = ap.parse_args()

    dst = args.dst or "data/processed/ntu60/rgb_frames_%s" % args.crop
    clips = load_clips()
    if args.limit:
        clips = clips[::max(1, len(clips) // args.limit)][:args.limit]
    Path(dst).mkdir(parents=True, exist_ok=True)
    print("%d clips, %s crop -> %s" % (len(clips), args.crop, dst), flush=True)

    skel_dirs = [args.skel_dir] if args.crop == "actor" else []
    jobs = [(Path(args.src) / c["video"], c["name"], dst, skel_dirs, args.num_frames, args.size)
            for c in clips]
    rows = []
    with mp.Pool(args.workers, initializer=init_worker) as pool:
        for row in tqdm(pool.imap_unordered(process, jobs, chunksize=8), total=len(jobs), mininterval=20):
            rows.append(row)

    rows.sort(key=lambda r: r["name"])
    with open(Path(dst) / args.index_name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "ok"]
    fb = sum(r["crop_source"] == "fallback" for r in rows)
    print("done: %d ok, %d failed, %d actor crops fell back to the full crop" % (len(rows) - len(bad), len(bad), fb))
    for r in bad[:10]:
        print("  FAILED", r["name"], r["status"])


if __name__ == "__main__":
    main()
