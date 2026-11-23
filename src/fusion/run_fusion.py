"""Task 5: compare RGB-only, pose-only and RGB-pose fusion at every observation ratio.

Protocol: every fusion method is fitted on the validation performers only (clips none of the
models trained on). Its settings are chosen by leave-one-performer-out cross-validation over the 4
validation performers, by the mean accuracy over 10-50% observed ("early"). The chosen setting is
then refitted on all validation clips and evaluated once on the test set; learned heads are run
with 5 seeds and their test accuracy averaged.

    python -m src.fusion.run_fusion
    python -m src.fusion.run_fusion --students vjepa2_kd=vjepa2_kd_run vjepa2_skd=...  # add distilled RGB

Writes results/tables/task5_val_cv.csv (every setting tried), task5_fusion_test.csv (test accuracy
per method, model combination and ratio) and task5_gates.csv (gate weights of the gated head).
"""
import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from src.fusion import methods as M
from src.fusion.data import load, softmax
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_NAMES

TABLES = Path("results/tables")
PRED_DIR = Path("experiments/logs/task5_fusion")
KINDS = ("mlp", "gated", "score_gate", "conf_gate")
EARLY = [0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2, 3, 4]
# feature-level heads learn a classifier from the small validation set, so the grid favours small,
# short-trained heads; the score gates learn only the gate
HEAD_GRIDS = dict(
    mlp=[dict(hidden=h, dropout=d, p_drop=p) for h in (64, 128) for d in (0.3, 0.5) for p in (0.0, 0.3)],
    gated=[dict(hidden=h, dropout=d, p_drop=p) for h in (64, 128) for d in (0.3, 0.5) for p in (0.0, 0.3)],
    score_gate=[dict(hidden=h, dropout=d, p_drop=p) for h in (16, 64) for d in (0.1, 0.3) for p in (0.0, 0.3)],
    conf_gate=[dict(hidden=h, dropout=d, p_drop=p) for h in (16, 64) for d in (0.1, 0.3) for p in (0.0, 0.3)])
HEAD_EPOCHS = [5, 10, 30]
STACK_WD = [1e-4, 1e-3, 1e-2]


def acc_by_ratio(prob, y, ratio):
    hit = prob.argmax(1) == y
    return {r: float(hit[ratio == r].mean()) for r in OBSERVATION_RATIOS}


def early(accs):
    return float(np.mean([accs[r] for r in EARLY]))


def sub(d, mask, models):
    return dict(labels=d["labels"][mask], ratio=d["ratio"][mask],
                logits={m: d["logits"][m][mask] for m in models},
                logit_list=[d["logits"][m][mask] for m in models],
                features=[d["features"][m][mask] for m in models])


def cv(val, models, fit_predict):
    """Leave-one-performer-out predictions on the validation set -> per-ratio accuracy."""
    prob = np.zeros((len(val["labels"]), 12), dtype=np.float32)
    for s in np.unique(val["subject"]):
        tr, te = val["subject"] != s, val["subject"] == s
        prob[te] = fit_predict(sub(val, tr, models), sub(val, te, models))
    return prob


def run_combo(models, val, test, cv_rows, test_rows, gate_rows, kinds=KINDS, tag=""):
    name = "+".join(models)
    yv, rv, yt, rt = val["labels"], val["ratio"], test["labels"], test["ratio"]
    T = sub(test, np.ones(len(yt), bool), models)
    V = sub(val, np.ones(len(yv), bool), models)

    def record_cv(method, setting, prob):
        a = acc_by_ratio(prob, yv, rv)
        cv_rows.append(dict(models=name, method=method, setting=setting, early=early(a),
                            all=float(np.mean(list(a.values())))))
        return early(a)

    def record_test(method, setting, probs_per_seed):
        accs_per_seed = [acc_by_ratio(p, yt, rt) for p in probs_per_seed]
        PRED_DIR.mkdir(parents=True, exist_ok=True)   # seed-averaged test probabilities, for bootstrap CIs
        np.savez(PRED_DIR / ("%s%s__%s.npz" % (tag, name, method)), names=test["names"], labels=yt, ratio=rt,
                 prob=np.mean(probs_per_seed, 0).astype(np.float32))
        mean = {r: float(np.mean([a[r] for a in accs_per_seed])) for r in OBSERVATION_RATIOS}
        sd = {r: float(np.std([a[r] for a in accs_per_seed])) for r in OBSERVATION_RATIOS}
        row = dict(models=name, method=method, setting=setting, seeds=len(accs_per_seed),
                   early=early(mean), early_sd=float(np.std([early(a) for a in accs_per_seed])))
        row.update({"r%.1f" % r: mean[r] for r in OBSERVATION_RATIOS})
        row.update({"sd%.1f" % r: sd[r] for r in OBSERVATION_RATIOS})
        test_rows.append(row)
        print("  %-10s %-38s test early %.1f  | 10%% %.1f  30%% %.1f  100%% %.1f"
              % (method, setting, 100 * row["early"], 100 * mean[0.1], 100 * mean[0.3], 100 * mean[1.0]), flush=True)

    # average: nothing to fit
    record_cv("average", "-", M.average(V["logits"], models))
    record_test("average", "-", [M.average(T["logits"], models)])

    record_cv("geometric", "-", M.geometric(V["logits"], models))
    record_test("geometric", "-", [M.geometric(T["logits"], models)])
    record_cv("temp_average", "-", cv(val, models, lambda a, b: M.temp_average(
        b["logits"], models, M.fit_temperatures(a["logits"], models, a["labels"]))))
    temps = M.fit_temperatures(V["logits"], models, yv)
    record_test("temp_average", "T=" + "/".join("%.2f" % temps[m] for m in models),
                [M.temp_average(T["logits"], models, temps)])

    # weighted and per-ratio weights
    record_cv("weighted", "-", cv(val, models, lambda a, b: M.weighted(
        b["logits"], models, M.fit_weights(a["logits"], models, a["labels"]))))
    w = M.fit_weights(V["logits"], models, yv)
    record_test("weighted", "w=" + "/".join("%.2f" % x for x in w), [M.weighted(T["logits"], models, w)])
    record_cv("per_ratio", "-", cv(val, models, lambda a, b: M.per_ratio(
        b["logits"], models, b["ratio"], M.fit_per_ratio(a["logits"], models, a["labels"], a["ratio"]))))
    ws = M.fit_per_ratio(V["logits"], models, yv, rv)
    record_test("per_ratio", "uses the ratio (reference)", [M.per_ratio(T["logits"], models, rt, ws)])

    # stacking
    best = max(STACK_WD, key=lambda wd: record_cv("stacking", "wd=%g" % wd, cv(val, models, lambda a, b: M.stacking(
        M.fit_stacking(a["logits"], models, a["labels"], wd), b["logits"], models))))
    record_test("stacking", "wd=%g" % best, [M.stacking(
        M.fit_stacking(V["logits"], models, yv, best, seed=s), T["logits"], models) for s in SEEDS])

    # feature-level heads
    for kind in kinds:
        scores = {}
        for cfg in HEAD_GRIDS[kind]:
            probs = {e: np.zeros((len(yv), 12), np.float32) for e in HEAD_EPOCHS}
            for s in np.unique(val["subject"]):
                tr, te = val["subject"] != s, val["subject"] == s
                a, b = sub(val, tr, models), sub(val, te, models)
                _, _, snap = M.train_head(kind, a["features"], yv[tr], cfg, eval_xs=b["features"],
                                          eval_epochs=HEAD_EPOCHS, logits=a["logit_list"],
                                          eval_logits=b["logit_list"])
                for e in HEAD_EPOCHS:
                    probs[e][te] = snap[e]
            for e in HEAD_EPOCHS:
                c = dict(cfg, epochs=e)
                scores[tuple(sorted(c.items()))] = record_cv(kind, str(c), probs[e])
        cfg = dict(max(scores, key=scores.get))
        accs, gates = [], []
        for s in SEEDS:
            model, std, _ = M.train_head(kind, V["features"], yv, cfg, seed=s, logits=V["logit_list"])
            prob, g = M.predict(model, std, T["features"], logits=T["logit_list"])
            accs.append(prob)
            if g is not None:
                gates.append(g)
        record_test(kind, str(cfg), accs)
        if gates:
            g = np.mean(gates, 0)
            for r in OBSERVATION_RATIOS:
                for c in range(12):
                    m = (rt == r) & (yt == c)
                    gate_rows.append(dict(models=name, method=kind, ratio=r, action=SUBSET_NAMES[c],
                                          **{mod: float(g[m, j].mean()) for j, mod in enumerate(models)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="+", default=["pose+vjepa2", "pose+r2plus1d", "pose+r2plus1d+vjepa2"])
    ap.add_argument("--students", nargs="*", default=[], help="key=run_folder of extra models, e.g. distilled RGB")
    ap.add_argument("--tag", default="", help="suffix for the output tables")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), help="learned heads to run")
    args = ap.parse_args()
    torch.set_num_threads(4)
    runs = dict(s.split("=") for s in args.students)
    combos = [tuple(c.split("+")) for c in args.combos]
    models = sorted({m for c in combos for m in c})
    t0 = time.time()
    val, test = load("val", models, runs=runs), load("test", models, runs=runs)
    print("val %d samples, test %d samples (clips x 10 ratios)" % (len(val["labels"]), len(test["labels"])))

    cv_rows, test_rows, gate_rows = [], [], []
    for m in models:   # single models, for reference
        a = acc_by_ratio(softmax(test["logits"][m]), test["labels"], test["ratio"])
        row = dict(models=m, method="single", setting="-", seeds=1, early=early(a), early_sd=0.0)
        row.update({"r%.1f" % r: a[r] for r in OBSERVATION_RATIOS})
        row.update({"sd%.1f" % r: 0.0 for r in OBSERVATION_RATIOS})
        test_rows.append(row)
        print("%-30s single model test early %.1f" % (m, 100 * row["early"]))
    for c in combos:
        print("==", "+".join(c), flush=True)
        run_combo(c, val, test, cv_rows, test_rows, gate_rows, kinds=tuple(args.kinds), tag=args.tag)

    TABLES.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("task5_val_cv", cv_rows), ("task5_fusion_test", test_rows), ("task5_gates", gate_rows)):
        if not rows:
            continue
        with open(TABLES / ("%s%s.csv" % (fname, args.tag)), "w", newline="") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))   # rows may differ in columns
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
    print("done in %.0f s -> results/tables/task5_*%s.csv" % (time.time() - t0, args.tag))


if __name__ == "__main__":
    main()
