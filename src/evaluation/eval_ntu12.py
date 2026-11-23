"""Evaluate a model on the 12-class benchmark at one or more observation ratios and log the results.

    python -m src.evaluation.eval_ntu12 --model pose                 # full sequences (ratio 1.0)
    python -m src.evaluation.eval_ntu12 --model r2plus1d --task2     # Task 2: ratios 0.1 ... 1.0
    python -m src.evaluation.eval_ntu12 --model vjepa2 --ratios 0.2 0.5
    python -m src.evaluation.eval_ntu12 --model pose_cut --task2     # the cut-clip-trained models
    python -m src.evaluation.eval_ntu12 --model pose_cv --task2      # Task 4: trained without camera 1
    python -m src.evaluation.eval_ntu12 --model pose_csval --task2 --split val   # Task 5 validation clips

At ratio r a model sees only the first ceil(r * T) frames of a T-frame clip. One model is
evaluated at every ratio; nothing is retrained per ratio. `pose`, `r2plus1d` and `vjepa2` were
trained on full clips, the `_cut` versions on clips shortened to a random ratio, and the `_cv`
versions like `_cut` but without camera 1, and tested on camera 1 only. Every (model, ratio) replaces its own rows
in results/tables/baseline_results.csv, and the per-clip scores go to
experiments/logs/<run_id>/scores_r<ratio>.npz for later analysis and fusion. The `_csval` models
(Task 5) also save each clip's feature vector (the input of the final layer) in the same file, and
with --split val they are scored on the validation performers instead (scores_val_r<ratio>.npz,
not written to the results table).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.evaluate import evaluate
from src.evaluation.ingest import NTU12_RUNS
from src.evaluation.results_table import DEFAULT_TABLE, log_result
from src.utils.device import get_device
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS

# where each trained model's checkpoint lives under experiments/checkpoints/
CHECKPOINT_DIRS = {"r2plus1d": "r2plus1d_ntu12", "vjepa2": "vjepa2_ntu12", "pose_cut": "ctrgcn_ntu12_cut",
                   "r2plus1d_cut": "r2plus1d_ntu12_cut", "vjepa2_cut": "vjepa2_ntu12_cut",
                   "pose_cv": "ctrgcn_ntu12_cut_cv", "r2plus1d_cv": "r2plus1d_ntu12_cut_cv",
                   "vjepa2_cv": "vjepa2_ntu12_cut_cv", "pose_csval": "ctrgcn_ntu12_cut_csval",
                   "r2plus1d_csval": "r2plus1d_ntu12_cut_csval", "vjepa2_csval": "vjepa2_ntu12_cut_csval"}


def build(model_name, args):
    """(model, test dataset) for one of the benchmark's models."""
    ckpt = args.checkpoint or "experiments/checkpoints/%s/last.pt" % CHECKPOINT_DIRS.get(model_name)
    protocol = next((p for p in ("cv", "csval") if model_name.endswith("_" + p)), "cs")
    split = args.split
    if model_name.startswith("pose"):
        from src.models.pose.dataset import NTU12Pose
        from src.models.pose.model import build_ctrgcn_12way, build_ctrgcn_ntu12
        if model_name == "pose":
            return build_ctrgcn_ntu12(), NTU12Pose("test")
        model = build_ctrgcn_12way(from_ntu60=False)
    elif model_name.startswith("r2plus1d"):
        from src.models.rgb.dataset import NTURGBClips
        from src.models.rgb.model import build_r2plus1d_18
        model = build_r2plus1d_18(len(SUBSET_ACTIONS), pretrained=False)
    else:
        from src.models.rgb.dataset import VJEPAFeatures
        from src.models.rgb.vjepa import AttentiveProbe
        model = AttentiveProbe(len(SUBSET_ACTIONS))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    if model_name.startswith("pose"):
        return model, NTU12Pose(split, protocol=protocol)
    if model_name.startswith("r2plus1d"):
        return model, NTURGBClips(args.frames_dir, split, protocol=protocol)
    return model, VJEPAFeatures(args.features_dir, split, protocol=protocol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NTU12_RUNS))
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0])
    ap.add_argument("--task2", action="store_true", help="all ratios 0.1 ... 1.0")
    ap.add_argument("--split", choices=["test", "val", "train"], default="test",
                    help="val / train: only for the _csval models (train: pose and V-JEPA 2, whose inputs are "
                         "deterministic; used as distillation targets)")
    ap.add_argument("--checkpoint", default=None, help="default: the model's own last.pt")
    ap.add_argument("--frames-dir", default="data/processed/ntu60/rgb_frames_full")
    ap.add_argument("--features-dir", default="data/processed/ntu60/vjepa2_vitl")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--no-log", action="store_true", help="evaluate and print only")
    args = ap.parse_args()
    if args.split != "test" and not args.model.endswith("_csval"):
        ap.error("--split %s needs a _csval model (only they hold the validation performers out)" % args.split)
    if args.split == "train" and args.model.startswith("r2plus1d"):
        ap.error("R(2+1)D training clips are randomly cropped and flipped; there is no deterministic train split")

    run = NTU12_RUNS[args.model]
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model, dataset = build(args.model, args)
    model.to(device)
    # persistent_workers stays off so a new observation ratio actually reaches the workers
    loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    print("%s | %d %s clips | device %s" % (run["run_id"], len(dataset), args.split, device), flush=True)

    # Task 5: keep what goes into the final layer, the feature vector feature-level fusion works on
    feats, hook = [], None
    if args.model.endswith("_csval"):
        hook = model.fc.register_forward_pre_hook(lambda m, inp: feats.append(inp[0].detach().float().cpu()))

    for ratio in (OBSERVATION_RATIOS if args.task2 else args.ratios):
        feats.clear()
        t0 = time.time()
        result = evaluate(model, loader, observation_ratio=ratio, device=device, return_predictions=True)
        result["seconds"] = time.time() - t0
        print("ratio %.2f: top1 %.4f  top5 %.4f  loss %.4f  on %d clips  (%.0fs)"
              % (ratio, result["top1"], result["top5"], result["loss"], result["n"], result["seconds"]), flush=True)
        if args.no_log:
            continue
        if args.split == "test":
            log_result(run["run_id"], run["meta"], result, run["class_ids"], path=DEFAULT_TABLE)
        out = Path("experiments/logs") / run["run_id"]
        out.mkdir(parents=True, exist_ok=True)
        extra = {}
        if hook is not None:
            extra["features"] = torch.cat(feats).numpy().astype(np.float16)
            assert len(extra["features"]) == result["n"], "features do not line up with the clips"
        prefix = "scores_" if args.split == "test" else "scores_%s_" % args.split
        np.savez(out / ("%sr%.2f.npz" % (prefix, ratio)), names=np.array(result["names"]),
                 labels=np.array(result["labels"]), scores=np.array(result["scores"], dtype=np.float32), **extra)
    if not args.no_log:
        print("logged ->", DEFAULT_TABLE if args.split == "test" else "experiments/logs/%s/scores_%s_*.npz" % (run["run_id"], args.split))


if __name__ == "__main__":
    main()
