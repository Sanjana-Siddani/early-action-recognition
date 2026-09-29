"""Cache fixed-length, actor-centred RGB clips from the raw NTU .avi files.

For every video: sample NUM_FRAMES frames uniformly over the whole clip, crop a square box
around the actor, resize to SIZE x SIZE and save a uint8 (NUM_FRAMES, SIZE, SIZE, 3) .npy.

The crop box comes from the skeleton's 2D colour-space joints (one box per clip, the same for
every frame). The raw 1920x1080 frames show the actor at ~8% of the frame width, so downscaling
whole frames would leave the RGB model a tiny figure in an empty room. Skeletons are used ONLY
to localise the actor; the RGB model never sees joint coordinates. Clips with no usable skeleton
fall back to a centred full-height square.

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

from src.utils.ntu import NAME_RE, parse_name

IMG_W, IMG_H = 1920, 1080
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


def crop_box(name, skel_dirs):
    """(x0, y0, side, source) of the square crop in 1080p pixel coordinates."""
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
    return (IMG_W - IMG_H) // 2, 0, IMG_H, "fallback"


def process(job):
    video, dst, skel_dirs, num_frames, size = job
    name = video.name[:-len("_rgb.avi")]
    out = Path(dst) / (name + ".npy")
    x0, y0, side, source = crop_box(name, skel_dirs)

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
    ap.add_argument("--dst", default="data/processed/ntu60/rgb_frames")
    ap.add_argument("--skel-dirs", nargs="+", default=[
        "data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons",
        "data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons120"])
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (testing)")
    ap.add_argument("--index-name", default="index.csv")
    args = ap.parse_args()

    # videos of setups S018+ are nested one folder deeper, hence rglob
    videos = sorted(p for p in Path(args.src).rglob("*_rgb.avi")
                    if not p.name.startswith("._") and NAME_RE.search(p.name))
    if args.limit:
        videos = videos[::max(1, len(videos) // args.limit)][:args.limit]
    Path(args.dst).mkdir(parents=True, exist_ok=True)
    print("%d videos -> %s" % (len(videos), args.dst), flush=True)

    jobs = [(v, args.dst, args.skel_dirs, args.num_frames, args.size) for v in videos]
    rows = []
    with mp.Pool(args.workers, initializer=init_worker) as pool:
        for row in tqdm(pool.imap_unordered(process, jobs, chunksize=8), total=len(jobs), mininterval=20):
            rows.append(row)

    rows.sort(key=lambda r: r["name"])
    with open(Path(args.dst) / args.index_name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "ok"]
    fb = sum(r["crop_source"] == "fallback" for r in rows)
    print("done: %d ok, %d failed, %d used the fallback crop" % (len(rows) - len(bad), len(bad), fb))
    for r in bad[:10]:
        print("  FAILED", r["name"], r["status"])


if __name__ == "__main__":
    main()
