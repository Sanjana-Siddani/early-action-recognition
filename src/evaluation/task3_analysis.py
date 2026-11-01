"""Task 3: compare RGB and pose for early recognition, action by action.

    python -m src.evaluation.task3_analysis

Works from the per-clip scores that eval_ntu12 saved (experiments/logs/<run_id>/scores_r*.npz)
for the three cut-clip-trained models, which share the same 3,296 test clips. Writes to
results/tables/: task3_per_class.csv, task3_early_summary.csv, task3_confusions.csv and
task3_agreement.csv, and the figure results/figures/task3_per_class.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.ingest import NTU12_RUNS
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_CLASS_IDS, SUBSET_NAMES

TABLES, FIGURES = Path("results/tables"), Path("results/figures")
MODELS = {"pose_cut": ("#2a78d6", "o", "CTR-GCN (pose)"),
          "r2plus1d_cut": ("#eb6834", "s", "R(2+1)D-18 (RGB)"),
          "vjepa2_cut": ("#1baf7a", "^", "V-JEPA 2 (RGB)")}
RGB = ["r2plus1d_cut", "vjepa2_cut"]
EARLY = [0.1, 0.2, 0.3, 0.4, 0.5]     # "early" = at most half of the clip observed
TARGET = 0.80                         # accuracy level used for "how early is it recognised"
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a63", "#e6e5df", "#fcfcfb"


def load_scores(key, ratio):
    """(labels, scores) of one run at one ratio, with clips in name order so runs line up."""
    d = np.load(Path("experiments/logs") / NTU12_RUNS[key]["run_id"] / ("scores_r%.2f.npz" % ratio))
    order = np.argsort(d["names"])
    return d["names"][order], d["labels"][order], d["scores"][order]


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def bootstrap_ci(diff, rng, n=2000):
    """95% interval of the mean of per-clip differences, resampling clips."""
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    return np.percentile(diff[idx].mean(1), [2.5, 97.5])


def write(name, header, rows):
    with open(TABLES / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    rng = np.random.default_rng(0)
    labels, scores, names = None, {}, None
    for key in MODELS:
        for r in OBSERVATION_RATIOS:
            n, y, s = load_scores(key, r)
            if names is None:
                names, labels = n, y
            assert np.array_equal(n, names) and np.array_equal(y, labels), "runs cover different clips"
            scores[key, r] = s
    correct = {k: s.argmax(1) == labels for k, s in scores.items()}
    classes = range(len(SUBSET_CLASS_IDS))
    acc = {(key, r, c): correct[key, r][labels == c].mean()
           for key in MODELS for r in OBSERVATION_RATIOS for c in classes}

    # 1. accuracy of every action at every ratio
    write("task3_per_class.csv", ["class_id", "action", "model"] + ["%d%%" % round(100 * r) for r in OBSERVATION_RATIOS],
          [[SUBSET_CLASS_IDS[c], SUBSET_NAMES[c], MODELS[key][2]]
           + ["%.1f" % (100 * acc[key, r, c]) for r in OBSERVATION_RATIOS] for c in classes for key in MODELS])

    # 2. per action: how early each model gets there, and whether pose or RGB is ahead early on
    def earliest(key, c):
        """Smallest ratio from which accuracy stays at or above TARGET."""
        ok = [acc[key, r, c] >= TARGET for r in OBSERVATION_RATIOS]
        for i, r in enumerate(OBSERVATION_RATIOS):
            if all(ok[i:]):
                return "%d%%" % round(100 * r)
        return "never"

    early_clip = {key: np.mean([correct[key, r] for r in EARLY], 0) for key in MODELS}   # per clip
    rows, verdicts = [], {}
    for c in classes:
        m = labels == c
        mean = {key: early_clip[key][m].mean() for key in MODELS}
        cis = {k: bootstrap_ci(early_clip["pose_cut"][m] - early_clip[k][m], rng) for k in RGB}
        if all(lo > 0 for lo, _ in cis.values()):
            verdict = "pose earlier"
        elif all(hi < 0 for _, hi in cis.values()):
            verdict = "RGB earlier"
        else:
            verdict = "no clear difference"
        verdicts[c] = verdict
        rows.append([SUBSET_CLASS_IDS[c], SUBSET_NAMES[c], int(m.sum())]
                    + ["%.1f" % (100 * mean[k]) for k in MODELS]
                    + ["%+.1f [%+.1f, %+.1f]" % (100 * (mean["pose_cut"] - mean[k]), 100 * cis[k][0], 100 * cis[k][1])
                       for k in RGB]
                    + [earliest(k, c) for k in MODELS] + [verdict])
    rows.sort(key=lambda r: -(float(r[3]) - max(float(r[4]), float(r[5]))))
    labels_ = [MODELS[k][2] for k in MODELS]
    write("task3_early_summary.csv",
          ["class_id", "action", "test_clips"] + ["mean acc 10-50%%: %s" % l for l in labels_]
          + ["pose minus %s (95%% CI)" % MODELS[k][2] for k in RGB]
          + ["reaches %d%%: %s" % (100 * TARGET, l) for l in labels_] + ["verdict"], rows)

    # 3. what each action is mistaken for early on (30% observed)
    conf_rows = []
    for c in classes:
        for key in MODELS:
            pred = scores[key, 0.3].argmax(1)[labels == c]
            wrong = np.bincount(pred[pred != c], minlength=len(SUBSET_NAMES))
            top = wrong.argsort()[::-1][:2]
            conf_rows.append([SUBSET_CLASS_IDS[c], SUBSET_NAMES[c], MODELS[key][2], "%.1f" % (100 * (pred == c).mean())]
                             + ["%s (%.0f%%)" % (SUBSET_NAMES[t], 100 * wrong[t] / len(pred)) if wrong[t] else ""
                                for t in top])
    write("task3_confusions.csv", ["class_id", "action", "model", "acc at 30%", "most often mistaken for", "second"],
          conf_rows)

    # 4. do pose and RGB fail on the same clips?
    agree = []
    for k in RGB:
        for r in OBSERVATION_RATIOS:
            p, q = correct["pose_cut", r], correct[k, r]
            fused = ((softmax(scores["pose_cut", r]) + softmax(scores[k, r])).argmax(1) == labels).mean()
            agree.append([MODELS[k][2], "%d%%" % round(100 * r)] + ["%.1f" % (100 * v) for v in (
                p.mean(), q.mean(), (p & q).mean(), (p & ~q).mean(), (~p & q).mean(), (~p & ~q).mean(),
                (p | q).mean(), fused)])
    write("task3_agreement.csv", ["RGB model", "observed", "pose acc", "RGB acc", "both right", "only pose right",
                                  "only RGB right", "both wrong", "either right (upper bound)",
                                  "average of the two scores"], agree)

    # figure: one panel per action, ordered from most pose-favoured to most RGB-favoured
    order = [SUBSET_CLASS_IDS.index(r[0]) for r in rows]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True, sharey=True, facecolor=SURFACE)
    xs = [100 * r for r in OBSERVATION_RATIOS]
    for ax, c in zip(axes.flat, order):
        ax.set_facecolor(SURFACE)
        for key, (color, marker, label) in MODELS.items():
            ax.plot(xs, [100 * acc[key, r, c] for r in OBSERVATION_RATIOS], color=color, marker=marker, lw=2, ms=5,
                    mec=SURFACE, mew=1, label=label)
        ax.set_title("%s\n%s" % (SUBSET_NAMES[c], verdicts[c]), color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 103)
        ax.set_xticks([10, 30, 50, 70, 100])
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    for ax in axes[-1]:
        ax.set_xlabel("Share of the clip observed (%)", color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-1 accuracy (%)", color=INK)
    handles, hl = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, hl, loc="upper right", ncol=3, frameon=False, labelcolor=INK, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("Early recognition per action, models trained on cut clips", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "task3_per_class.png", dpi=170, facecolor=SURFACE)

    for name in ("task3_early_summary.csv", "task3_confusions.csv", "task3_agreement.csv"):
        print("\n== %s" % name)
        with open(TABLES / name) as f:
            for row in csv.reader(f):
                print(" | ".join(row))


if __name__ == "__main__":
    main()
