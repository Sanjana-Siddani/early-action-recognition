"""Run from the project root:  python -m unittest tests.test_evaluation tests.test_partial_observation -v"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.evaluation import results_table as rt
from src.evaluation.evaluate import evaluate
from src.evaluation.ingest import CTRGCN, from_ctrgcn_csv, result_from_confusion


class Echo(nn.Module):
    """Scores = the input, so a dataset decides exactly which class the model 'predicts'."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + 0 * self.p


class Toy(Dataset):
    """Yields (one-hot of the desired prediction, true label, name)."""

    def __init__(self, labels, preds, ratio_aware=False):
        self.labels, self.preds = labels, preds
        if ratio_aware:
            self.observation_ratio = 1.0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.zeros(3)
        x[self.preds[i]] = 1.0
        # with less than the full sequence observed, class 2 becomes undetectable (all-zero scores)
        if getattr(self, "observation_ratio", 1.0) < 1.0 and self.labels[i] == 2:
            x = torch.zeros(3)
        return x, self.labels[i], "s%d" % i


LABELS = [0, 0, 1, 1, 2, 2]


class EvaluateTest(unittest.TestCase):
    def test_metrics_against_hand_computed_values(self):
        ds = Toy(LABELS, preds=[0, 1, 1, 1, 0, 2])
        r = evaluate(Echo(), DataLoader(ds, batch_size=4))
        self.assertEqual(r["confusion"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertEqual(r["n"], 6)
        self.assertAlmostEqual(r["top1"], 4 / 6)
        self.assertEqual(r["per_class_acc"], [0.5, 1.0, 0.5])
        self.assertEqual(r["per_class_n"], [2, 2, 2])
        self.assertEqual(r["top5"], 1.0)             # only 3 classes, so top-5 always hits
        self.assertTrue(np.isfinite(r["loss"]))
        self.assertEqual(r["observation_ratio"], 1.0)

    def test_return_predictions(self):
        ds = Toy(LABELS, preds=[0, 1, 1, 1, 0, 2])
        r = evaluate(Echo(), DataLoader(ds, batch_size=4), return_predictions=True)
        self.assertEqual(r["names"], ["s%d" % i for i in range(6)])
        self.assertEqual(r["labels"], LABELS)
        self.assertEqual(r["preds"], [0, 1, 1, 1, 0, 2])
        self.assertEqual(np.argmax(r["scores"], 1).tolist(), r["preds"])   # one row of logits per clip

    def test_observation_ratio_is_applied_and_restored(self):
        ds = Toy(LABELS, preds=LABELS, ratio_aware=True)
        loader = DataLoader(ds, batch_size=3)
        self.assertEqual(evaluate(Echo(), loader)["top1"], 1.0)
        half = evaluate(Echo(), loader, observation_ratio=0.5)
        self.assertAlmostEqual(half["top1"], 4 / 6)   # both class-2 clips lost
        self.assertEqual(half["observation_ratio"], 0.5)
        self.assertEqual(ds.observation_ratio, 1.0)   # restored

    def test_ratio_reaches_dataset_through_subset(self):
        ds = Toy(LABELS, preds=LABELS, ratio_aware=True)
        loader = DataLoader(Subset(ds, range(6)), batch_size=3)
        self.assertAlmostEqual(evaluate(Echo(), loader, observation_ratio=0.5)["top1"], 4 / 6)

    def test_dataset_without_ratio_support_refuses_partial_observation(self):
        loader = DataLoader(Toy(LABELS, preds=LABELS), batch_size=3)
        self.assertEqual(evaluate(Echo(), loader)["top1"], 1.0)
        with self.assertRaises(NotImplementedError):
            evaluate(Echo(), loader, observation_ratio=0.5)

    def test_persistent_workers_would_ignore_the_ratio_so_it_is_refused(self):
        ds = Toy(LABELS, preds=LABELS, ratio_aware=True)
        loader = DataLoader(ds, batch_size=3, num_workers=1, persistent_workers=True)
        with self.assertRaises(RuntimeError):
            evaluate(Echo(), loader, observation_ratio=0.5)

    def test_training_mode_is_restored(self):
        model = Echo().train()
        evaluate(model, DataLoader(Toy(LABELS, LABELS), batch_size=3))
        self.assertTrue(model.training)


class ResultsTableTest(unittest.TestCase):
    META = dict(dataset="toy", modality="pose", model="m", protocol="p")
    IDS = ["c0", "c1", "c2"]

    def result(self, ratio):
        r = evaluate(Echo(), DataLoader(Toy(LABELS, LABELS, ratio_aware=True), batch_size=3), ratio)
        return r

    def test_rows_are_replaced_not_duplicated_and_other_runs_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.csv"
            rt.log_result("runA", self.META, self.result(1.0), self.IDS, path)
            rt.log_result("runB", self.META, self.result(1.0), self.IDS, path)
            rt.log_result("runA", self.META, self.result(0.5), self.IDS, path)   # new ratio -> added
            rt.log_result("runA", self.META, self.result(1.0), self.IDS, path)   # same ratio -> replaced
            rows = rt.read_table(path)
            self.assertEqual(len(rows), 3 * (1 + 3))                       # A@1.0, A@0.5, B@1.0
            a1 = [r for r in rows if r["run_id"] == "runA" and r["observation_ratio"] == 1.0]
            self.assertEqual([r["class_id"] for r in a1], ["all", "c0", "c1", "c2"])
            self.assertEqual(a1[0]["acc"], 1.0)
            self.assertEqual(a1[0]["n"], 6)
            self.assertIsNone(a1[1]["top5"])
            self.assertTrue((Path(d) / "confusion" / "runA_r0.50.csv").exists())

    def test_wrong_number_of_class_ids_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                rt.log_result("x", self.META, self.result(1.0), ["only", "two"], Path(d) / "t.csv")


class IngestTest(unittest.TestCase):
    def test_confusion_roundtrip(self):
        r = result_from_confusion([[3, 1], [0, 4]])
        self.assertEqual((r["n"], r["per_class_n"]), (8, [4, 4]))
        self.assertAlmostEqual(r["top1"], 7 / 8)

    def test_existing_baselines_match_the_numbers_already_reported(self):
        ucla = CTRGCN / "work_dir/ucla/ctrgcn_baseline/epoch65_test_each_class_acc.csv"
        ntu = CTRGCN / "work_dir/ntu60/xsub/eval_joint/epoch1_test_each_class_acc.csv"
        if not (ucla.exists() and ntu.exists()):
            self.skipTest("baseline artifacts not on this machine")
        u = from_ctrgcn_csv(ucla, CTRGCN / "work_dir/ucla/ctrgcn_baseline/log.txt")
        self.assertEqual((u["n"], len(u["per_class_acc"])), (464, 10))
        self.assertAlmostEqual(u["top1"], 0.8599, places=4)
        z = from_ctrgcn_csv(ntu, CTRGCN / "work_dir/ntu60/xsub/eval_joint.stdout.log")
        self.assertEqual((z["n"], len(z["per_class_acc"])), (16487, 60))
        self.assertAlmostEqual(z["top1"], 0.8994, places=4)
        self.assertAlmostEqual(z["top5"], 0.9828, places=4)

    def test_inconsistent_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([0.9, 0.9])           # claims 90% but the matrix below gives 50% / 100%
                w.writerow([1, 1])
                w.writerow([0, 3])
            with self.assertRaises(ValueError):
                from_ctrgcn_csv(p)


if __name__ == "__main__":
    unittest.main()
