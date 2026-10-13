"""Run from the project root:  python -m unittest tests.test_evaluation tests.test_partial_observation -v"""
import unittest

import numpy as np
import torch
import torch.nn as nn

from src.models.pose.model import ClassSubset
from src.models.rgb.dataset import NTURGBClips
from src.models.rgb.vjepa import AttentiveProbe
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS, observed_frames


class ObservedFramesTest(unittest.TestCase):
    def test_first_ceil_fraction_of_the_clip(self):
        self.assertEqual(observed_frames(77, 0.1), 8)      # ceil(7.7)
        self.assertEqual(observed_frames(80, 0.1), 8)      # exact multiples do not round up
        self.assertEqual(observed_frames(32, 0.1), 4)      # the shortest benchmark clip
        self.assertEqual(observed_frames(77, 1.0), 77)
        self.assertEqual(observed_frames(3, 0.1), 1)       # never zero frames

    def test_more_observation_never_shows_fewer_frames(self):
        for total in (32, 77, 225):
            seen = [observed_frames(total, r) for r in OBSERVATION_RATIOS]
            self.assertEqual(seen, sorted(seen))
            self.assertEqual(seen[-1], total)


class RGBSamplerTest(unittest.TestCase):
    def sampler(self, split, ratio):
        ds = NTURGBClips.__new__(NTURGBClips)              # the sampler needs no files
        ds.split, ds.observation_ratio, ds.num_frames = split, ratio, 16
        return ds

    def test_only_the_observed_prefix_is_sampled(self):
        for split in ("train", "test"):
            for ratio in OBSERVATION_RATIOS:
                idx = self.sampler(split, ratio)._frame_indices(32)
                self.assertEqual(len(idx), 16)
                self.assertTrue((np.diff(idx) >= 0).all())
                self.assertLess(idx.max(), observed_frames(32, ratio))

    def test_full_observation_spans_the_whole_clip(self):
        idx = self.sampler("test", 1.0)._frame_indices(32)
        self.assertEqual(idx.tolist(), list(range(1, 32, 2)))


class ModelPiecesTest(unittest.TestCase):
    def test_class_subset_keeps_the_chosen_scores_in_order(self):
        model = ClassSubset(nn.Identity(), [a - 1 for a in SUBSET_ACTIONS])
        x = torch.arange(60.0).repeat(2, 1)
        self.assertEqual(model(x)[0].tolist(), [float(a - 1) for a in SUBSET_ACTIONS])

    def test_attentive_probe_maps_tokens_to_class_scores(self):
        probe = AttentiveProbe(12, dim=32, heads=4).eval()
        out = probe(torch.randn(3, 128, 32).half())        # cached tokens are float16
        self.assertEqual(tuple(out.shape), (3, 12))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
