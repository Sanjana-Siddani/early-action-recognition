"""The one results table every baseline (and later every Task 2-5 experiment) is logged into.

Long format, one CSV: for each (run_id, observation_ratio) there is an `all` row holding the
overall top-1 / top-5 / loss and one row per class holding that class's accuracy and test-set
size. Long format because different runs have different class sets and Task 2 adds a ratio axis,
so pivoting on (run_id, ratio, class) is one line in pandas or a spreadsheet. The confusion
matrix of each run goes to results/tables/confusion/.
"""
import csv
import os
from pathlib import Path

DEFAULT_TABLE = Path("results/tables/baseline_results.csv")
COLUMNS = ["run_id", "dataset", "modality", "model", "protocol", "num_classes",
           "observation_ratio", "class_id", "n", "acc", "top5", "loss"]


def _fmt(x):
    return "" if x is None else ("%.6f" % x if isinstance(x, float) else str(x))


def result_rows(run_id, meta, result, class_ids):
    """Rows of the long table for one evaluate()-style result."""
    if len(class_ids) != len(result["per_class_acc"]):
        raise ValueError("%d class ids for %d classes" % (len(class_ids), len(result["per_class_acc"])))
    base = dict(run_id=run_id, dataset=meta["dataset"], modality=meta["modality"],
                model=meta["model"], protocol=meta.get("protocol", ""),
                num_classes=len(class_ids), observation_ratio=result["observation_ratio"])
    rows = [dict(base, class_id="all", n=result["n"], acc=result["top1"],
                 top5=result.get("top5"), loss=result.get("loss"))]
    for cid, acc, n in zip(class_ids, result["per_class_acc"], result["per_class_n"]):
        rows.append(dict(base, class_id=cid, n=n, acc=acc, top5=None, loss=None))
    return rows


def _read(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def log_result(run_id, meta, result, class_ids, path=DEFAULT_TABLE, confusion_dir=None):
    """Add (or replace) the rows of one run at one observation ratio, keeping every other run."""
    path = Path(path)
    new = [{k: _fmt(v) for k, v in r.items()} for r in result_rows(run_id, meta, result, class_ids)]
    ratio = _fmt(float(result["observation_ratio"]))
    kept = [r for r in _read(path)
            if not (r["run_id"] == run_id and _fmt(float(r["observation_ratio"])) == ratio)]
    rows = kept + new
    rows.sort(key=lambda r: (r["run_id"], float(r["observation_ratio"]), r["class_id"] != "all", r["class_id"]))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)

    confusion_dir = Path(confusion_dir) if confusion_dir else path.parent / "confusion"
    confusion_dir.mkdir(parents=True, exist_ok=True)
    with open(confusion_dir / ("%s_r%.2f.csv" % (run_id, result["observation_ratio"])), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + list(class_ids))
        for cid, row in zip(class_ids, result["confusion"]):
            w.writerow([cid] + list(row))
    return path


def read_table(path=DEFAULT_TABLE):
    """The table as a list of dicts with numeric fields converted."""
    out = []
    for r in _read(path):
        r = dict(r)
        r["observation_ratio"] = float(r["observation_ratio"])
        r["n"] = int(r["n"])
        for k in ("acc", "top5", "loss"):
            r[k] = float(r[k]) if r[k] != "" else None
        out.append(r)
    return out
