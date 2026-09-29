"""Shared helpers for NTU RGB+D file names, the 15-class subset and the cross-subject split."""
import re

NAME_RE = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")

# The 15 classes present in data/raw/ntu60/nturgbd_raw/rgb_subset:
# 12 NTU-60 classes plus 3 NTU-120 classes (A080, A097, A099).
# (data/metadata/ntu60_subset_selection.csv is empty, so this list is the source of truth.)
SUBSET_ACTIONS = [1, 2, 3, 4, 8, 9, 24, 27, 41, 42, 43, 44, 80, 97, 99]

# NTU-120 cross-subject train performers (from CTR-GCN data/ntu120/seq_transformation.py).
# Its first 20 ids are exactly the NTU-60 cross-subject train ids, so for the NTU-60
# classes this is the standard NTU-60 cross-subject split. Everyone else is test.
CS_TRAIN_SUBJECTS = frozenset([
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28,
    31, 34, 35, 38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57,
    58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92,
    93, 94, 95, 97, 98, 100, 103,
])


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
