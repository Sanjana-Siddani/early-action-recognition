"""PyTorch Dataset over the cached NTU RGB clips (see data_prep/extract_rgb_frames.py)."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.ntu import load_clips, observed_frames, pick_ratio

# Kinetics-400 statistics, as expected by torchvision's pretrained video models
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


class NTURGBClips(Dataset):
    """One item = (clip, label, name); clip is a float (3, num_frames, crop, crop) tensor.

    The clips and labels come from data/metadata/ntu12_clips.csv. `observation_ratio` keeps only
    the first fraction of the cached clip (the cache spans the whole action uniformly), and the
    model still gets `num_frames` frames, resampled from that visible part. Early-recognition
    experiments just change that number. With `train_ratios`, every item is instead cut to a
    randomly chosen one of those ratios (cut-clip training).
    """

    def __init__(self, frames_dir, split, observation_ratio=1.0, num_frames=16, crop=112, train_ratios=None,
                 protocol="cs"):
        assert split in ("train", "val", "test")
        self.dir = Path(frames_dir)
        self.split = split
        self.observation_ratio = observation_ratio
        self.train_ratios = train_ratios
        self.num_frames = num_frames
        self.crop = crop
        self.items = [(r["name"], int(r["label"])) for r in load_clips(split, protocol=protocol)]

    def __len__(self):
        return len(self.items)

    def _frame_indices(self, cached):
        """num_frames indices into the visible first part of the cached frames."""
        m = observed_frames(cached, pick_ratio(self.observation_ratio, getattr(self, "train_ratios", None)))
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


class VJEPAFeatures(Dataset):
    """One item = (tokens, label, name): frozen V-JEPA 2 tokens cached by data_prep/extract_vjepa_features.py.

    The encoder is not causal, so each observation ratio has its own cache folder (r0.10 ... r1.00)
    holding the tokens of a clip cut to that ratio before encoding. With `train_ratios`, every
    item comes from a randomly chosen one of those folders (cut-clip training).
    """

    def __init__(self, features_dir, split, observation_ratio=1.0, train_ratios=None, protocol="cs"):
        assert split in ("train", "val", "test")
        self.dir = Path(features_dir)
        self.split = split
        self.observation_ratio = observation_ratio
        self.train_ratios = train_ratios
        self.items = [(r["name"], int(r["label"])) for r in load_clips(split, protocol=protocol)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        ratio = pick_ratio(self.observation_ratio, self.train_ratios)
        path = self.dir / ("r%.2f" % ratio) / (name + ".npy")
        if not path.exists():
            raise FileNotFoundError("%s is missing; run src.data_prep.extract_vjepa_features --ratios %s "
                                    "--splits %s" % (path, ratio, self.split))
        return torch.from_numpy(np.load(path)), label, name
