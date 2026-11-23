import sys
from pathlib import Path

import torch
import torch.nn as nn

from src.utils.ntu import SUBSET_ACTIONS

CTRGCN = Path("external/CTR-GCN")
NTU60_JOINT_WEIGHTS = CTRGCN / "work_dir/ntu60/xsub/ctrgcn_pretrained/CTRGCN_joint_89.9/runs-60-37560.pt"
# Task 4: the same model pretrained by src/training/pretrain_pose_ntu60.py without camera 1
NTU60_CAMS23_WEIGHTS = Path("experiments/checkpoints/ctrgcn_ntu60_cams23/last.pt")
# Task 5: pretrained without the validation performers (VAL_SUBJECTS), so they stay unseen
NTU60_NOVAL_WEIGHTS = Path("experiments/checkpoints/ctrgcn_ntu60_noval/last.pt")


class ClassSubset(nn.Module):
    """Keep only some of a model's output classes, turning a 60-way classifier into a 12-way one."""

    def __init__(self, model, classes):
        super().__init__()
        self.model = model
        self.register_buffer("classes", torch.as_tensor(classes))

    def forward(self, x):
        return self.model(x)[:, self.classes]


def _ctrgcn(num_class):
    sys.path.insert(0, str(CTRGCN.resolve()))
    from model.ctrgcn import Model
    return Model(num_class=num_class, num_point=25, num_person=2, graph="graph.ntu_rgb_d.Graph",
                 graph_args=dict(labeling_mode="spatial"))


def build_ctrgcn_ntu12(weights=NTU60_JOINT_WEIGHTS):
    """The published NTU-60 cross-subject CTR-GCN (joint), scoring only the 12 subset classes.

    `weights` may also be one of our own 60-class checkpoints ({"model": state_dict, ...}).
    """
    model = _ctrgcn(60)
    state = torch.load(weights, map_location="cpu")
    state = state.get("model", state)
    model.load_state_dict({k.split("module.")[-1]: v for k, v in state.items()})
    return ClassSubset(model, [a - 1 for a in SUBSET_ACTIONS])


def build_ctrgcn_12way(from_ntu60=True, weights=NTU60_JOINT_WEIGHTS):
    """A CTR-GCN with a 12-way output layer, for fine-tuning on the benchmark.

    With `from_ntu60` it starts as the published model: the 12 output rows are copied from its
    60-way layer, so before any training it predicts exactly what build_ctrgcn_ntu12(weights) predicts.
    """
    model = _ctrgcn(len(SUBSET_ACTIONS))
    if from_ntu60:
        source = build_ctrgcn_ntu12(weights).model
        keep = source.state_dict()
        rows = torch.tensor([a - 1 for a in SUBSET_ACTIONS])
        keep["fc.weight"], keep["fc.bias"] = keep["fc.weight"][rows], keep["fc.bias"][rows]
        model.load_state_dict(keep)
    return model
