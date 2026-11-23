"""The 12-class benchmark clips as CTR-GCN skeleton inputs, with partial observation.

Reads CTR-GCN's preprocessed NTU60_CS.npz and keeps the clips listed in
data/metadata/ntu12_clips.csv, so the pose model sees exactly the clips the RGB models see.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from src.utils.ntu import CS_TRAIN_SUBJECTS, file_split, load_clips, observed_frames, parse_name, pick_ratio

CTRGCN = Path("external/CTR-GCN")


def _split_names(split, names_file):
    """Clip names in the row order of x_<split> (the order of CTR-GCN's seq_transformation.get_indices)."""
    with open(names_file) as f:
        names = [line.strip() for line in f if line.strip()]
    performer = np.array([parse_name(n)["performer"] for n in names])
    ids = [p for p in sorted(set(performer.tolist())) if (p in CS_TRAIN_SUBJECTS) == (split == "train")]
    order = np.concatenate([np.where(performer == p)[0] for p in ids])
    return [names[i] for i in order]


def _tools():
    """CTR-GCN's feeders.tools (imported on first use, in whichever process needs it)."""
    root = str(CTRGCN.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from feeders import tools
    return tools


def _npz_member(npz_path, key):
    """Memory-map one array of an uncompressed .npz (np.load would read all of it into RAM)."""
    with zipfile.ZipFile(npz_path) as zf:
        info = zf.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return np.load(npz_path)[key]
        with zf.open(info) as f:
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                     else np.lib.format.read_array_header_2_0(f))
            header_len = f.tell()
    with open(npz_path, "rb") as f:   # the local file header's own length precedes the data
        f.seek(info.header_offset + 26)
        name_len, extra_len = np.frombuffer(f.read(4), dtype="<u2")
    offset = info.header_offset + 30 + int(name_len) + int(extra_len) + header_len
    return np.memmap(npz_path, dtype=dtype, mode="r", offset=offset, shape=shape,
                     order="F" if fortran else "C")


class NTU12Pose(Dataset):
    """One item = (skeleton, label, name); skeleton is float (3, window, 25 joints, 2 bodies).

    `observation_ratio` keeps the first ceil(ratio * T) of the clip's T recorded frames. What is
    left then goes through CTR-GCN's own crop-and-resize to `window` frames, so at ratio 1.0 a
    test item is identical to what CTR-GCN's feeder produces. With `train_ratios`, every item is
    instead cut to a randomly chosen one of those ratios (cut-clip training).
    """

    def __init__(self, split, observation_ratio=1.0, window=64, p_interval=(0.95,), random_rot=False,
                 train_ratios=None, protocol="cs",
                 npz_path=CTRGCN / "data/ntu/NTU60_CS.npz",
                 names_file=CTRGCN / "data/ntu/statistics/skes_available_name.txt"):
        assert split in ("train", "val", "test")
        self.split = split
        fsplit = file_split(split)          # "val" clips are rows of the training arrays
        self.observation_ratio = observation_ratio
        self.window = window
        self.p_interval = list(p_interval)
        self.random_rot = random_rot
        self.train_ratios = train_ratios

        row_of = {name: i for i, name in enumerate(_split_names(fsplit, names_file))}
        clips = load_clips(split, protocol=protocol)   # always within the CS split
        rows = np.array([row_of[c["name"]] for c in clips])
        order = np.argsort(rows)             # read the file front to back
        x = _npz_member(npz_path, "x_" + fsplit)
        self.data = np.stack([np.asarray(x[rows[i]]) for i in order])        # (N, 300, 150)
        self.items = [(clips[i]["name"], int(clips[i]["label"])) for i in order]

        # the file's own NTU-60 labels must agree with the clip list, or the row mapping is wrong
        y = np.load(npz_path)["y_" + fsplit].argmax(1)[rows[order]]
        want = np.array([int(clips[i]["action"]) - 1 for i in order])
        if not np.array_equal(y, want):
            raise ValueError("%s rows do not line up with %s" % (npz_path, names_file))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        t = self.data.shape[1]
        d = self.data[i].reshape(t, 2, 25, 3).transpose(3, 0, 2, 1)           # C, T, V, M
        valid = int(np.sum(d.sum(0).sum(-1).sum(-1) != 0))
        seen = observed_frames(valid, pick_ratio(self.observation_ratio, self.train_ratios))
        d = _tools().valid_crop_resize(d[:, :seen], seen, self.p_interval, self.window)
        if self.random_rot:
            d = _tools().random_rot(d)
        return d, label, name
