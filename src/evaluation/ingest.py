"""Load the baseline results that already exist on disk into the shared results table.

    python -m src.evaluation.ingest

Runs whose artifacts are not there yet are skipped, and runs already in the table are kept as
they are (so this never overwrites results the shared evaluate() produced); pass --replace to
force re-ingestion of every run.
"""
import csv
import re
from pathlib import Path

import numpy as np

from src.evaluation.results_table import DEFAULT_TABLE, log_result, read_table
from src.utils.ntu import SUBSET_CLASS_IDS

CTRGCN = Path("external/CTR-GCN")

# N-UCLA labels 0..9 are actions a01-a06, a08, a09, a11, a12 (checked against the feeder's file list).
NUCLA_CLASS_IDS = ["a01", "a02", "a03", "a04", "a05", "a06", "a08", "a09", "a11", "a12"]
NTU60_CLASS_IDS = ["A%03d" % i for i in range(1, 61)]


def result_from_confusion(conf, ratio=1.0, top5=None, loss=None):
    """An evaluate()-style result dict rebuilt from a confusion matrix (rows = true class)."""
    conf = np.asarray(conf, dtype=np.int64)
    n = int(conf.sum())
    support = conf.sum(1)
    return dict(observation_ratio=float(ratio), n=n, top1=float(conf.trace() / n), top5=top5, loss=loss,
                per_class_acc=(conf.diagonal() / np.maximum(support, 1)).tolist(),
                per_class_n=support.tolist(), confusion=conf.tolist())


def parse_ctrgcn_log(path):
    """Top-1 / Top-5 (as fractions) of the LAST evaluation printed in a CTR-GCN log."""
    text = Path(path).read_text().replace("\r", "\n")
    found = {}
    for key in ("Top1", "Top5"):
        hits = re.findall(key + r":\s*([\d.]+)%", text)
        found[key.lower()] = float(hits[-1]) / 100 if hits else None
    return found


def from_ctrgcn_csv(csv_path, log_path=None):
    """CTR-GCN's `epochN_test_each_class_acc.csv`: one row of per-class accuracy, then the confusion matrix."""
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    saved_acc = np.array([float(x) for x in rows[0]])
    conf = np.array([[int(float(x)) for x in r] for r in rows[1:]])
    if conf.shape[0] != conf.shape[1] or conf.shape[0] != len(saved_acc):
        raise ValueError("%s: unexpected layout %s" % (csv_path, conf.shape))
    result = result_from_confusion(conf)
    if not np.allclose(result["per_class_acc"], saved_acc, atol=1e-6):
        raise ValueError("%s: per-class accuracy row disagrees with its confusion matrix" % csv_path)
    if log_path is not None:
        logged = parse_ctrgcn_log(log_path)
        if logged["top1"] is not None and abs(logged["top1"] - result["top1"]) > 1e-4:
            raise ValueError("%s: confusion matrix gives top-1 %.4f but the log says %.4f"
                             % (csv_path, result["top1"], logged["top1"]))
        result["top5"] = logged["top5"]
    return result


RUNS = [
    dict(run_id="ucla_pose_ctrgcn_joint", class_ids=NUCLA_CLASS_IDS,
         meta=dict(dataset="N-UCLA", modality="pose", model="CTR-GCN (joint)",
                   protocol="cross-view (train v1+v2, test v3); trained from scratch; final epoch 65"),
         load=lambda: from_ctrgcn_csv(CTRGCN / "work_dir/ucla/ctrgcn_baseline/epoch65_test_each_class_acc.csv",
                                      CTRGCN / "work_dir/ucla/ctrgcn_baseline/log.txt")),
    dict(run_id="ntu60_pose_ctrgcn_joint_xsub", class_ids=NTU60_CLASS_IDS,
         meta=dict(dataset="NTU RGB+D 60", modality="pose", model="CTR-GCN (joint), pretrained",
                   protocol="cross-subject, all 60 classes; published checkpoint, evaluation only"),
         load=lambda: from_ctrgcn_csv(CTRGCN / "work_dir/ntu60/xsub/eval_joint/epoch1_test_each_class_acc.csv",
                                      CTRGCN / "work_dir/ntu60/xsub/eval_joint.stdout.log")),
]
PENDING = ["N-UCLA RGB baseline (blocked on multiview_action_videos.tgz)"]

# The 12-class benchmark (data/metadata/ntu12_clips.csv): same clips, same cross-subject split and
# same 12 classes for every model. These are evaluated and logged by src/evaluation/eval_ntu12.py.
_NTU12 = "NTU RGB+D 12-class subset"
NTU12_RUNS = {
    "pose": dict(run_id="ntu12_pose_ctrgcn_joint", class_ids=SUBSET_CLASS_IDS,
                 meta=dict(dataset=_NTU12, modality="pose", model="CTR-GCN (joint), NTU-60 pretrained",
                           protocol="cross-subject; published 60-class checkpoint, scores restricted "
                                    "to the 12 classes; evaluation only")),
    "r2plus1d": dict(run_id="ntu12_rgb_r2plus1d", class_ids=SUBSET_CLASS_IDS,
                     meta=dict(dataset=_NTU12, modality="rgb", model="R(2+1)D-18, Kinetics-400 pretrained",
                               protocol="cross-subject; fixed centre crop, no actor box; fine-tuned, final epoch")),
    "vjepa2": dict(run_id="ntu12_rgb_vjepa2", class_ids=SUBSET_CLASS_IDS,
                   meta=dict(dataset=_NTU12, modality="rgb", model="V-JEPA 2 ViT-L (frozen) + attentive probe",
                             protocol="cross-subject; fixed centre crop, no actor box; probe trained, final epoch")),
    # the same three models trained on cut clips: every training clip is shortened to a random ratio
    "pose_cut": dict(run_id="ntu12_pose_ctrgcn_joint_cut", class_ids=SUBSET_CLASS_IDS,
                     meta=dict(dataset=_NTU12, modality="pose", model="CTR-GCN (joint), NTU-60 pretrained",
                               protocol="cross-subject; fine-tuned on the 12 classes with randomly cut clips, "
                                        "final epoch")),
    "r2plus1d_cut": dict(run_id="ntu12_rgb_r2plus1d_cut", class_ids=SUBSET_CLASS_IDS,
                         meta=dict(dataset=_NTU12, modality="rgb", model="R(2+1)D-18, Kinetics-400 pretrained",
                                   protocol="cross-subject; fixed centre crop, no actor box; fine-tuned with "
                                            "randomly cut clips, final epoch")),
    "vjepa2_cut": dict(run_id="ntu12_rgb_vjepa2_cut", class_ids=SUBSET_CLASS_IDS,
                       meta=dict(dataset=_NTU12, modality="rgb", model="V-JEPA 2 ViT-L (frozen) + attentive probe",
                                 protocol="cross-subject; fixed centre crop, no actor box; probe trained with "
                                          "randomly cut clips, final epoch")),
    # Task 4: the cut-clip models retrained without camera 1 and tested on camera 1 (the 45-degree
    # view) of the cross-subject test performers; see the "cv" protocol in src/utils/ntu.py
    "pose_cv": dict(run_id="ntu12_pose_ctrgcn_joint_cut_cv", class_ids=SUBSET_CLASS_IDS,
                    meta=dict(dataset=_NTU12, modality="pose",
                              model="CTR-GCN (joint), NTU-60 pretrained without camera 1",
                              protocol="unseen view: cross-subject train performers on cameras 2+3, test "
                                       "performers on camera 1; fine-tuned with randomly cut clips, final epoch")),
    "r2plus1d_cv": dict(run_id="ntu12_rgb_r2plus1d_cut_cv", class_ids=SUBSET_CLASS_IDS,
                        meta=dict(dataset=_NTU12, modality="rgb", model="R(2+1)D-18, Kinetics-400 pretrained",
                                  protocol="unseen view: cross-subject train performers on cameras 2+3, test "
                                           "performers on camera 1; fixed centre crop; fine-tuned with randomly "
                                           "cut clips, final epoch")),
    "vjepa2_cv": dict(run_id="ntu12_rgb_vjepa2_cut_cv", class_ids=SUBSET_CLASS_IDS,
                      meta=dict(dataset=_NTU12, modality="rgb", model="V-JEPA 2 ViT-L (frozen) + attentive probe",
                                protocol="unseen view: cross-subject train performers on cameras 2+3, test "
                                         "performers on camera 1; fixed centre crop; probe trained with randomly "
                                         "cut clips, final epoch")),
    # Task 5: the cut-clip models retrained without the 4 validation performers (the "csval"
    # protocol in src/utils/ntu.py), so fusion can be fitted on clips no model has trained on
    "pose_csval": dict(run_id="ntu12_pose_ctrgcn_joint_cut_csval", class_ids=SUBSET_CLASS_IDS,
                       meta=dict(dataset=_NTU12, modality="pose",
                                 model="CTR-GCN (joint), NTU-60 pretrained without the validation performers",
                                 protocol="cross-subject minus 4 validation performers; fine-tuned with randomly "
                                          "cut clips, final epoch")),
    "r2plus1d_csval": dict(run_id="ntu12_rgb_r2plus1d_cut_csval", class_ids=SUBSET_CLASS_IDS,
                           meta=dict(dataset=_NTU12, modality="rgb", model="R(2+1)D-18, Kinetics-400 pretrained",
                                     protocol="cross-subject minus 4 validation performers; fixed centre crop; "
                                              "fine-tuned with randomly cut clips, final epoch")),
    "vjepa2_csval": dict(run_id="ntu12_rgb_vjepa2_cut_csval", class_ids=SUBSET_CLASS_IDS,
                         meta=dict(dataset=_NTU12, modality="rgb", model="V-JEPA 2 ViT-L (frozen) + attentive probe",
                                   protocol="cross-subject minus 4 validation performers; fixed centre crop; probe "
                                            "trained with randomly cut clips, final epoch")),
}


def main(table=DEFAULT_TABLE, replace=False):
    have = {r["run_id"] for r in read_table(table)}
    for run in RUNS:
        if run["run_id"] in have and not replace:
            print("kept     %-32s (already in the table; --replace to overwrite)" % run["run_id"])
            continue
        try:
            result = run["load"]()
        except FileNotFoundError as e:
            print("skipped  %-32s (not available yet: %s)" % (run["run_id"], Path(e.filename).name))
            continue
        log_result(run["run_id"], run["meta"], result, run["class_ids"], path=table)
        print("logged   %-32s top1 %.4f on %d clips" % (run["run_id"], result["top1"], result["n"]))
    for p in PENDING:
        print("pending  %s" % p)
    print("table:", table)


if __name__ == "__main__":
    import sys
    main(replace="--replace" in sys.argv)
