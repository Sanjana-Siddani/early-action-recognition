"""Task 2 summary: accuracy of every 12-class model at every observation ratio.

    python -m src.evaluation.task2_summary

Reads results/tables/baseline_results.csv and writes results/tables/early_recognition.csv
(one row per model, one column per ratio) and results/figures/early_recognition.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.ingest import NTU12_RUNS
from src.evaluation.results_table import read_table

OUT_TABLE = Path("results/tables/early_recognition.csv")
OUT_FIGURE = Path("results/figures/early_recognition.png")
# fixed colour and marker per model, so a model keeps its look whichever runs are present;
# solid line = trained on randomly cut clips, dashed = trained on full clips only
MODELS = {"pose": ("#2a78d6", "o", "CTR-GCN (pose)"),
          "r2plus1d": ("#eb6834", "s", "R(2+1)D-18 (RGB)"),
          "vjepa2": ("#1baf7a", "^", "V-JEPA 2 (RGB)")}
STYLE = {}
for _key, (_color, _marker, _label) in MODELS.items():
    STYLE[_key] = (_color, _marker, _label + ", full-clip training", (0, (4, 2)), 0.55)
    STYLE[_key + "_cut"] = (_color, _marker, _label + ", cut-clip training", "-", 1.0)
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a63", "#e6e5df", "#fcfcfb"


def main():
    rows = [r for r in read_table() if r["class_id"] == "all"]
    curves = {}
    for key, run in NTU12_RUNS.items():
        pts = sorted((r["observation_ratio"], r["acc"]) for r in rows if r["run_id"] == run["run_id"])
        if pts:
            curves[key] = pts
    ratios = sorted({x for pts in curves.values() for x, _ in pts})

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TABLE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "modality", "model"] + ["%d%%" % round(100 * x) for x in ratios])
        for key, pts in curves.items():
            meta, acc = NTU12_RUNS[key]["meta"], dict(pts)
            w.writerow([NTU12_RUNS[key]["run_id"], meta["modality"], meta["model"]]
                       + ["%.1f" % (100 * acc[x]) if x in acc else "" for x in ratios])

    fig, ax = plt.subplots(figsize=(8, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for key, pts in curves.items():
        color, marker, label, dash, alpha = STYLE[key]
        xs, ys = [100 * x for x, _ in pts], [100 * y for _, y in pts]
        ax.plot(xs, ys, color=color, marker=marker, lw=2, ms=6, mec=SURFACE, mew=1.2, ls=dash, alpha=alpha,
                label=label)
    ax.axhline(100 / 12, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(100, 100 / 12 - 5.5, "chance (12 classes)", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(5, 105)
    ax.set_ylim(0, 102)
    ax.set_xticks(range(10, 101, 10))
    ax.set_xlabel("Share of the clip observed (%)", color=INK)
    ax.set_ylabel("Top-1 accuracy (%)", color=INK)
    ax.set_title("Early recognition on the NTU 12-class benchmark (cross-subject, 3,296 test clips)",
                 color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=8.5, bbox_to_anchor=(1.0, 0.1))
    OUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGURE, dpi=200, bbox_inches="tight", facecolor=SURFACE)

    print("%-40s" % "ratio" + "".join("%6d%%" % round(100 * x) for x in ratios))
    for key, pts in curves.items():
        acc = dict(pts)
        print("%-40s" % STYLE[key][2] + "".join("%7.1f" % (100 * acc[x]) if x in acc else "%7s" % "-" for x in ratios))
    print("wrote", OUT_TABLE, "and", OUT_FIGURE)


if __name__ == "__main__":
    main()
