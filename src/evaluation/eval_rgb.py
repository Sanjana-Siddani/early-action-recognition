"""Evaluate the fine-tuned RGB model through the shared evaluate() and log it to the results table.

    python -m src.evaluation.eval_rgb                      # last checkpoint, full sequences (ratio 1.0)
    python -m src.evaluation.eval_rgb --ratios 1.0 0.5     # Task 2: one row set per observation ratio

The checkpoint is written by src/training/train_rgb.py. Logging replaces that run's rows at
each evaluated ratio and keeps everything else in the table.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.evaluation.evaluate import evaluate
from src.evaluation.ingest import NTU15_CLASS_IDS, RUNS
from src.evaluation.results_table import DEFAULT_TABLE, log_result
from src.models.rgb.dataset import NTURGBClips
from src.models.rgb.model import build_r2plus1d_18
from src.utils.device import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="rgb_ntu15")
    ap.add_argument("--checkpoint", default=None, help="default: experiments/checkpoints/<run-name>/last.pt")
    ap.add_argument("--frames-dir", default="data/processed/ntu60/rgb_frames")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0])
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--no-log", action="store_true", help="evaluate and print only")
    args = ap.parse_args()

    run = next(r for r in RUNS if r["run_id"] == "ntu15_rgb_r2plus1d")
    ckpt = Path(args.checkpoint or Path("experiments/checkpoints") / args.run_name / "last.pt")
    device = get_device() if args.device == "auto" else torch.device(args.device)

    model = build_r2plus1d_18(len(NTU15_CLASS_IDS), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(device)

    dataset = NTURGBClips(args.frames_dir, "test", num_frames=args.num_frames)
    # persistent_workers stays off so a new observation ratio actually reaches the workers
    loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    print("%s | %d test clips | device %s" % (ckpt, len(dataset), device), flush=True)

    for ratio in args.ratios:
        result = evaluate(model, loader, observation_ratio=ratio, device=device)
        print("ratio %.2f: top1 %.4f  top5 %.4f  loss %.4f  on %d clips"
              % (ratio, result["top1"], result["top5"], result["loss"], result["n"]), flush=True)
        if not args.no_log:
            log_result(run["run_id"], run["meta"], result, run["class_ids"], path=DEFAULT_TABLE)
    if not args.no_log:
        print("logged ->", DEFAULT_TABLE)


if __name__ == "__main__":
    main()
