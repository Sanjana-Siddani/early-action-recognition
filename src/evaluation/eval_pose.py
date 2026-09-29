"""Run a CTR-GCN pose checkpoint through the shared evaluate() and log it to the results table.

    python -m src.evaluation.eval_pose --run-id ucla_pose_ctrgcn_joint \\
        --config config/ucla/default.yaml --weights work_dir/ucla/ctrgcn_baseline/runs-65-20670.pt

`--config` and `--weights` are relative to external/CTR-GCN (the feeders use paths relative to it).
The run_id picks the class list and description from ingest.RUNS. Logging replaces that run's
rows, so a harness run supersedes the rows ingested from CTR-GCN's own eval loop; the script
prints how the two compare first.
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.evaluation.evaluate import evaluate
from src.evaluation.ingest import CTRGCN, RUNS
from src.evaluation.results_table import DEFAULT_TABLE, log_result
from src.utils.device import get_device


def _import_class(path):
    module, cls = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True, choices=[r["run_id"] for r in RUNS])
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-log", action="store_true", help="evaluate and print only")
    args = ap.parse_args()
    run = next(r for r in RUNS if r["run_id"] == args.run_id)

    table = (Path.cwd() / DEFAULT_TABLE).resolve()
    root = (Path.cwd() / CTRGCN).resolve()
    ingested = None
    try:
        ingested = run["load"]()          # the numbers from CTR-GCN's own eval, for the parity check
    except FileNotFoundError:
        pass

    os.chdir(root)                        # CTR-GCN's feeders open data/... relative to its root
    sys.path.insert(0, str(root))
    device = get_device() if args.device == "auto" else torch.device(args.device)

    cfg = yaml.safe_load(open(args.config))
    model = _import_class(cfg["model"])(**cfg["model_args"])
    state = torch.load(args.weights, map_location="cpu")
    model.load_state_dict({k.split("module.")[-1]: v for k, v in state.items()})
    model.to(device)

    dataset = _import_class(cfg["feeder"])(**cfg["test_feeder_args"])
    loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    result = evaluate(model, loader, observation_ratio=1.0, device=device)
    print("harness: top1 %.4f  top5 %.4f  loss %.4f  on %d samples (device %s)"
          % (result["top1"], result["top5"], result["loss"], result["n"], device))
    if ingested is not None:
        same = result["confusion"] == ingested["confusion"]
        print("CTR-GCN's own eval: top1 %.4f on %d samples -> confusion matrix %s"
              % (ingested["top1"], ingested["n"], "IDENTICAL" if same else "DIFFERS"))
    if not args.no_log:
        os.chdir(table.parents[2])        # back to the project root
        log_result(args.run_id, run["meta"], result, run["class_ids"], path=table)
        print("logged", args.run_id, "->", table)


if __name__ == "__main__":
    main()
