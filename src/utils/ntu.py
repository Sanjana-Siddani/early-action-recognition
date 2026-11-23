"""Shared helpers for NTU RGB+D file names, the 12-class subset, the splits and the camera views."""
import csv
import math
import random
import re
from pathlib import Path

NAME_RE = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")

# The 12 NTU-60 classes that have RGB videos in data/raw/ntu60/nturgbd_raw/rgb_subset.
# (That folder also holds three NTU-120 classes, A080/A097/A099; they are not used anywhere:
# the pose model is an NTU-60 model, so only these 12 can be compared across modalities.)
SUBSET_ACTIONS = [1, 2, 3, 4, 8, 9, 24, 27, 41, 42, 43, 44]
SUBSET_CLASS_IDS = ["A%03d" % a for a in SUBSET_ACTIONS]
SUBSET_NAMES = ["drink water", "eat meal", "brush teeth", "brush hair", "sit down", "stand up",
                "kicking something", "jump up", "sneeze/cough", "staggering", "falling down", "headache"]

# Standard NTU-60 cross-subject train performers. Everyone else is test.
CS_TRAIN_SUBJECTS = frozenset([1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38])

# Task 4: the unseen-viewpoint protocol ("cv"). Each clip keeps its cross-subject side, and on top
# of that training uses only cameras 2 and 3 and testing only camera 1. The test set is therefore
# the camera-1 part of the cross-subject test set: same unseen performers, but a view that was
# never trained on. (Unlike the standard NTU cross-view split, which trains and tests on the same
# 40 performers.)
PROTOCOLS = ("cs", "cv", "csval")
CV_TRAIN_CAMERAS, CV_TEST_CAMERAS = frozenset([2, 3]), frozenset([1])

# Task 5: the fusion protocol ("csval"). Cross-subject, but 4 of the 20 training performers are held
# out as a validation set (1,573 clips, ~131 per action, all three cameras) that no model trains on,
# so fusion weights can be fitted and chosen without touching the test set. Test is unchanged.
VAL_SUBJECTS = frozenset([1, 18, 27, 28])

# The angle a camera sees the performer from depends on the camera AND the replication: the
# performer faces camera 3 in replication 1 and camera 2 in replication 2, and camera 1 always
# sees them at 45 degrees. Checked on the skeletons: the shoulder line is at about 0, +-33 and
# +-51 degrees to the image plane for front, 45 and side (Kinect flattens the side view).
VIEWS = ("front", "45", "side")


def view_of(camera, replication):
    if camera == 1:
        return "45"
    return "front" if (camera, replication) in ((3, 1), (2, 2)) else "side"


# One row per clip of the 12-class benchmark: the clips that have BOTH an RGB video and a usable
# skeleton, so the RGB and pose models are trained and tested on exactly the same clips.
# Written by src/data_prep/build_ntu12_clips.py.
CLIPS_CSV = Path("data/metadata/ntu12_clips.csv")

# Task 2: the fractions of each clip that the model is allowed to see.
OBSERVATION_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def parse_name(name):
    """'S011C001P016R002A027[_rgb]' -> dict of ints."""
    m = NAME_RE.search(name)
    if m is None:
        raise ValueError("not an NTU sample name: %s" % name)
    setup, camera, performer, replication, action = (int(g) for g in m.groups())
    return dict(setup=setup, camera=camera, performer=performer,
                replication=replication, action=action)


def cs_split(performer):
    return "train" if performer in CS_TRAIN_SUBJECTS else "test"


def action_to_label(action):
    return SUBSET_ACTIONS.index(action)


def file_split(split):
    """The cross-subject half a split's clips come from ("val" clips are cross-subject training clips)."""
    return "test" if split == "test" else "train"


def in_split(row, split, protocol="cs"):
    """Whether a clip-list row belongs to `split` ("train" / "test", and "val" under csval) under `protocol`."""
    if protocol == "csval":
        if split == "test":
            return row["split"] == "test"
        is_val = int(row["performer"]) in VAL_SUBJECTS
        return row["split"] == "train" and is_val == (split == "val")
    if row["split"] != split:
        return False
    if protocol == "cv":
        return int(row["camera"]) in (CV_TRAIN_CAMERAS if split == "train" else CV_TEST_CAMERAS)
    assert protocol == "cs", protocol
    return True


def load_clips(split=None, path=CLIPS_CSV, protocol="cs"):
    """Rows of the benchmark clip list (dicts of strings), optionally only one split of `protocol`."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or in_split(r, split, protocol)]


def observed_frames(total, ratio):
    """How many of a clip's `total` frames are visible at `ratio`: the first ceil(ratio * total)."""
    return max(1, min(total, math.ceil(ratio * total - 1e-9)))


def pick_ratio(observation_ratio, train_ratios):
    """The ratio for one sample: a random one of `train_ratios` if given (cut-clip training), else the fixed one."""
    if train_ratios:
        return train_ratios[random.randrange(len(train_ratios))]
    return observation_ratio
