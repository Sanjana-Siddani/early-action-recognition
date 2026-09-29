"""PyTorch Dataset over the cached, actor-centred NTU RGB clips (see data_prep/extract_rgb_frames.py)."""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.ntu import SUBSET_ACTIONS, action_to_label, cs_split

# Kinetics-400 statistics, as expected by torchvision's pretrained video models
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


class NTURGBClips(Dataset):
    """One item = (clip, label, name); clip is a float (3, num_frames, crop, crop) tensor.

    The class label comes from the 'AaaaA' segment of the file name. `observation_ratio` keeps
    only the first fraction of the cached clip (the cache spans the whole action uniformly), so
    early-recognition experiments just change that number.
    """

    def __init__(self, frames_dir, split, observation_ratio=1.0, num_frames=16, crop=112,
                 index_name="index.csv"):
        assert split in ("train", "test")
        self.dir = Path(frames_dir)
        self.split = split
        self.observation_ratio = observation_ratio
        self.num_frames = num_frames
        self.crop = crop
        with open(self.dir / index_name) as f:
            rows = list(csv.DictReader(f))
        self.items = [
            (r["name"], action_to_label(int(r["action"])))
            for r in rows
            if r["status"] == "ok" and int(r["action"]) in SUBSET_ACTIONS
            and cs_split(int(r["performer"])) == split
        ]

    def __len__(self):
        return len(self.items)

    def _frame_indices(self, cached):
        """num_frames indices into the first `observation_ratio` of the cached frames."""
        m = max(1, math.ceil(self.observation_ratio * cached - 1e-9))
        edges = np.linspace(0, m, self.num_frames + 1)
        if self.split == "train":   # TSN-style: a random frame inside each segment
            idx = np.floor(np.random.uniform(edges[:-1], edges[1:]))
        else:                       # deterministic: the middle of each segment
            idx = np.floor((edges[:-1] + edges[1:]) / 2)
        return np.clip(idx.astype(int), 0, m - 1)

    def __getitem__(self, i):
        name, label = self.items[i]
        frames = np.load(self.dir / (name + ".npy"))                 # (T, S, S, 3) uint8
        frames = frames[self._frame_indices(frames.shape[0])]        # (num_frames, S, S, 3)
        s, c = frames.shape[1], self.crop
        if self.split == "train":
            y, x = np.random.randint(0, s - c + 1, size=2)
            frames = frames[:, y:y + c, x:x + c]
            if np.random.rand() < 0.5:
                frames = frames[:, :, ::-1]
        else:
            o = (s - c) // 2
            frames = frames[:, o:o + c, o:o + c]
        clip = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).float() / 255.0
        return (clip - MEAN) / STD, label, name
