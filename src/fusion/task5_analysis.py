"""Task 5 analysis: RGB-only vs pose-only vs RGB-pose fusion, with confidence intervals and figures.

Reads the test predictions saved by src.fusion.run_fusion (experiments/logs/task5_fusion/) and the
single models' test scores. "Early" = mean accuracy over 10-50% observed, per clip, so a 95%
interval comes from resampling test clips (each clip keeps all its ratios), as in Tasks 3-4.

    python -m src.fusion.task5_analysis

Writes results/tables/task5_summary.csv, task5_paired.csv and results/figures/task5_fusion.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.task3_analysis import EARLY, FIGURES, GRID, INK, MUTED, SURFACE, TABLES, bootstrap_ci
from src.fusion.data import load, softmax
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_NAMES

PRED_DIR = Path("experiments/logs/task5_fusion")
SINGLES = {"pose": ("#2a78d6", "CTR-GCN (pose)"), "r2plus1d": ("#eb6834", "R(2+1)D-18 (RGB)"),
           "vjepa2": ("#1baf7a", "V-JEPA 2 (RGB)")}
FUSION_COLOR = "#7b4bc4"
ALL3 = "pose+r2plus1d+vjepa2"


def per_clip(prob, labels, ratio, names):
    """(clip names, per-clip correctness at each ratio (n_clips, 10)) in name order."""
    clips = np.unique(names)
    hit = np.zeros((len(clips), len(OBSERVATION_RATIOS)))
    pos = {n: i for i, n in enumerate(clips)}
    rows = np.array([pos[n] for n in names])
    for j, r in enumerate(OBSERVATION_RATIOS):
        m = ratio == r
        hit[rows[m], j] = prob[m].argmax(1) == labels[m]
    return clips, hit


def early_of(hit):
    return hit[:, [OBSERVATION_RATIOS.index(r) for r in EARLY]].mean(1)


def write(name, rows):
    with open(TABLES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rng = np.random.default_rng(0)
    test = load("test", list(SINGLES))
    hits = {}
    for m in SINGLES:
        clips, hits[m] = per_clip(softmax(test["logits"][m]), test["labels"], test["ratio"], test["names"])
    for f in sorted(PRED_DIR.glob("*.npz")):
        d = np.load(f)
        c, h = per_clip(d["prob"], d["labels"], d["ratio"], d["names"])
        assert np.array_equal(c, clips)
        hits[f.stem.replace("__", " | ")] = h

    best_single = max(SINGLES, key=lambda m: early_of(hits[m]).mean())   # the strongest baseline on test
    rows = []
    for key, h in hits.items():
        e = early_of(h)
        lo, hi = bootstrap_ci(e - early_of(hits[best_single]), rng)
        row = dict(model=key, early=100 * e.mean(), gain_vs_best_single=100 * (e - early_of(hits[best_single])).mean(),
                   ci_low=100 * lo, ci_high=100 * hi)
        row.update({"r%.1f" % r: 100 * h[:, j].mean() for j, r in enumerate(OBSERVATION_RATIOS)})
        rows.append(row)
    rows.sort(key=lambda r: -r["early"])
    write("task5_summary.csv", rows)
    print("best single model on test (early): %s\n" % best_single)
    print("%-48s %6s %18s   %s" % ("model", "early", "gain [95% CI]", "10% / 30% / 50% / 100%"))
    for r in rows:
        print("%-48s %6.1f %+6.1f [%+.1f, %+.1f]   %.1f / %.1f / %.1f / %.1f" % (
            r["model"], r["early"], r["gain_vs_best_single"], r["ci_low"], r["ci_high"],
            r["r0.1"], r["r0.3"], r["r0.5"], r["r1.0"]))

    # every fusion method against plain averaging of the same models
    paired = []
    for key, h in hits.items():
        if " | " not in key or key.endswith("| average"):
            continue
        base = key.split(" | ")[0] + " | average"
        if base not in hits:
            continue
        d = early_of(h) - early_of(hits[base])
        lo, hi = bootstrap_ci(d, rng)
        paired.append(dict(model=key, vs=base, diff=100 * d.mean(), ci_low=100 * lo, ci_high=100 * hi))
    write("task5_paired.csv", paired)

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), facecolor=SURFACE,
                             gridspec_kw=dict(width_ratios=[1.15, 1, 1.1]))
    xs = [100 * r for r in OBSERVATION_RATIOS]
    ax = axes[0]
    for m, (color, label) in SINGLES.items():
        ax.plot(xs, 100 * hits[m].mean(0), color=color, lw=1.8, marker="o", ms=3.5, label=label)
    for key, ls, label in ((ALL3 + " | geometric", "-", "Fusion of all three (geometric mean)"),
                           ("pose+vjepa2 | geometric", "--", "Pose + V-JEPA 2 (geometric mean)")):
        if key in hits:
            ax.plot(xs, 100 * hits[key].mean(0), color=FUSION_COLOR, lw=2.6 if ls == "-" else 1.8, ls=ls, label=label)
    ax.set_title("Test accuracy by share of the clip observed", color=INK, fontsize=11, loc="left")
    ax.set_ylabel("Top-1 accuracy (%)", color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")

    ax = axes[1]
    for combo, color in (("pose+vjepa2", SINGLES["vjepa2"][0]), ("pose+r2plus1d", SINGLES["r2plus1d"][0]),
                         (ALL3, FUSION_COLOR)):
        key = combo + " | geometric"
        if key in hits:
            ax.plot(xs, 100 * (hits[key].mean(0) - hits[best_single].mean(0)), color=color, lw=2, marker="o", ms=3.5,
                    label=" + ".join(dict(pose="pose", r2plus1d="R(2+1)D", vjepa2="V-JEPA 2")[m] for m in combo.split("+")))
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title("Gain of fusion over the best single model (points)", color=INK, fontsize=11, loc="left")
    ax.set_ylabel("Accuracy gain (points)", color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")

    ax = axes[2]
    gates = TABLES / "task5_gates.csv"
    if gates.exists():
        g = [r for r in csv.DictReader(open(gates)) if r["models"] == ALL3 and r["method"] == "gated"
             and float(r["ratio"]) in EARLY]
        w = {a: np.mean([[float(r[m]) for m in SINGLES] for r in g if r["action"] == a], 0) for a in SUBSET_NAMES}
        order = sorted(SUBSET_NAMES, key=lambda a: w[a][0])
        left = np.zeros(len(order))
        for j, m in enumerate(SINGLES):
            vals = np.array([w[a][j] for a in order])
            ax.barh(order, vals, left=left, color=SINGLES[m][0], label=SINGLES[m][1], height=0.7)
            left += vals
        ax.axvline(1 / 3, color=SURFACE, lw=1, ls=":")
        ax.set_xlim(0, 1)
        ax.set_title("Gated fusion: weight given to each model (10-50%)", color=INK, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=3)
        ax.tick_params(axis="y", colors=INK, labelsize=8.5)
    for i, ax in enumerate(axes):
        ax.set_facecolor(SURFACE)
        if i < 2:
            ax.set_xticks(xs)
            ax.set_xlabel("Share of the clip observed (%)", color=INK)
            ax.grid(axis="y", color=GRID, lw=1)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "task5_fusion.png", dpi=170, facecolor=SURFACE)
    print("\n-> results/tables/task5_summary.csv, task5_paired.csv, results/figures/task5_fusion.png")


if __name__ == "__main__":
    main()
