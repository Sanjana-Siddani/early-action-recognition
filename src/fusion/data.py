"""Load the per-clip outputs of the Task 5 ("csval") models for fusion.

Every model was scored by src/evaluation/eval_ntu12.py at each observation ratio, on the
validation performers (scores_val_r<ratio>.npz) and on the test set (scores_r<ratio>.npz). Each
file holds the clip names, labels, logits and the feature vector that goes into the model's
final layer. Here the files of several models are lined up clip by clip and stacked over ratios,
so one sample = one (clip, observation ratio).
"""
from pathlib import Path

import numpy as np

from src.utils.ntu import OBSERVATION_RATIOS, parse_name

LOGS = Path("experiments/logs")
# model key -> run folder under experiments/logs
RUNS = {"pose": "ntu12_pose_ctrgcn_joint_cut_csval",
        "r2plus1d": "ntu12_rgb_r2plus1d_cut_csval",
        "vjepa2": "ntu12_rgb_vjepa2_cut_csval"}


def score_file(run, split, ratio):
    prefix = "scores_" if split == "test" else "scores_%s_" % split
    return LOGS / run / ("%sr%.2f.npz" % (prefix, ratio))


def load(split, models, ratios=OBSERVATION_RATIOS, runs=None):
    """Dict of aligned arrays over all (clip, ratio) samples of `split` ("val" / "test" / "train").

    keys: names, labels, ratio, subject, logits[model] (N, 12), features[model] (N, D).
    `runs` maps extra model keys to run folders (e.g. a distilled student).
    """
    runs = dict(RUNS, **(runs or {}))
    out = dict(names=[], labels=[], ratio=[], logits={m: [] for m in models}, features={m: [] for m in models})
    for r in ratios:
        ref = None
        for m in models:
            d = np.load(score_file(runs[m], split, r))
            order = np.argsort(d["names"])
            names = d["names"][order]
            if ref is None:
                ref = names
                out["names"].append(names)
                out["labels"].append(d["labels"][order])
                out["ratio"].append(np.full(len(names), r))
            elif not np.array_equal(ref, names):
                raise ValueError("%s and %s do not cover the same clips at ratio %.2f" % (models[0], m, r))
            out["logits"][m].append(d["scores"][order].astype(np.float32))
            if "features" in d:
                out["features"][m].append(d["features"][order].astype(np.float32))
    res = dict(names=np.concatenate(out["names"]), labels=np.concatenate(out["labels"]),
               ratio=np.concatenate(out["ratio"]))
    res["subject"] = np.array([parse_name(n)["performer"] for n in res["names"]])
    res["logits"] = {m: np.concatenate(v) for m, v in out["logits"].items()}
    res["features"] = {m: np.concatenate(v) for m, v in out["features"].items() if v}
    return res


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)
