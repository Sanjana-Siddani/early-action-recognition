"""Write data/metadata/ntu12_clips.csv, the clip list every 12-class experiment uses.

A clip is in the benchmark if its action is one of the 12 subset classes, its RGB video exists
and its skeleton survived CTR-GCN's preprocessing (59 videos have no usable skeleton). Both
modalities then train and test on identical clips, split cross-subject.

Run from the project root:
    python -m src.data_prep.build_ntu12_clips
"""
import argparse
import csv
from pathlib import Path

import cv2
from tqdm import tqdm

from src.utils.ntu import CLIPS_CSV, NAME_RE, SUBSET_ACTIONS, action_to_label, cs_split, parse_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/ntu60/nturgbd_raw/rgb_subset")
    ap.add_argument("--skeleton-names", default="external/CTR-GCN/data/ntu/statistics/skes_available_name.txt")
    ap.add_argument("--out", default=str(CLIPS_CSV))
    args = ap.parse_args()

    with open(args.skeleton_names) as f:
        with_skeleton = {line.strip() for line in f if line.strip()}
    # videos of setups S018+ are nested one folder deeper, hence rglob
    videos = sorted((p for p in Path(args.src).rglob("*_rgb.avi")
                     if not p.name.startswith("._") and NAME_RE.search(p.name)), key=lambda p: p.name)

    rows, no_skeleton = [], 0
    for video in tqdm(videos, mininterval=10):
        name = video.name[:-len("_rgb.avi")]
        info = parse_name(name)
        if info["action"] not in SUBSET_ACTIONS:
            continue
        if name not in with_skeleton:
            no_skeleton += 1
            continue
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        rows.append(dict(name=name, label=action_to_label(info["action"]), split=cs_split(info["performer"]),
                         **info, video_frames=n, video=str(video.relative_to(args.src))))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_train = sum(r["split"] == "train" for r in rows)
    print("%d clips (%d train, %d test) -> %s; %d videos skipped for lack of a skeleton"
          % (len(rows), n_train, len(rows) - n_train, args.out, no_skeleton))


if __name__ == "__main__":
    main()
