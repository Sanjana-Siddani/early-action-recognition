"""Task 4: early recognition under viewpoint changes.

    python -m src.evaluation.task4_analysis

Two questions, both answered from the per-clip scores that eval_ntu12 saved:

1. Seen viewpoints. The cut-clip models of Tasks 2-3 were trained on all three cameras. Their
   test accuracy is split by the angle the camera saw the performer from (front, 45 degrees,
   side; see VIEWS in src/utils/ntu.py), at every observation ratio.
2. Unseen viewpoint. The `_cv` models were trained without camera 1, so the 45-degree view is
   new to them. They are compared, clip by clip, with the all-camera models on the same 1,104
   camera-1 test clips: the only difference is whether that view was in training (and the
   training set is a third smaller). Skipped for any model whose `_cv` scores are not there yet.

Writes results/tables/task4_*.csv and results/figures/task4_viewpoint.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.ingest import NTU12_RUNS
from src.evaluation.task3_analysis import (EARLY, FIGURES, GRID, INK, MODELS, MUTED, SURFACE, bootstrap_ci,
                                           load_scores, write)
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_CLASS_IDS, SUBSET_NAMES, VIEWS, parse_name, view_of

VIEW_LABELS = {"front": "front", "45": "45°", "side": "side"}
VIEW_STYLE = {"front": "-", "45": "--", "side": ":"}


def pct(x):
    return "%.1f" % (100 * x)


def ci_text(diff, rng):
    lo, hi = bootstrap_ci(diff, rng)
    return "%+.1f [%+.1f, %+.1f]" % (100 * diff.mean(), 100 * lo, 100 * hi)


def has_scores(key):
    return all((Path("experiments/logs") / NTU12_RUNS[key]["run_id"] / ("scores_r%.2f.npz" % r)).exists()
               for r in OBSERVATION_RATIOS)


def main():
    rng = np.random.default_rng(0)

    # ---- 1. seen viewpoints: the all-camera models, split by view ------------------------------
    correct, names, labels = {}, None, None
    for key in MODELS:
        for r in OBSERVATION_RATIOS:
            n, y, s = load_scores(key, r)
            if names is None:
                names, labels = n, y
            assert np.array_equal(n, names), "runs cover different clips"
            correct[key, r] = s.argmax(1) == y
    info = [parse_name(n) for n in names]
    view = np.array([view_of(i["camera"], i["replication"]) for i in info])
    early = {key: np.mean([correct[key, r] for r in EARLY], 0) for key in MODELS}     # per clip

    rows = []
    for key in MODELS:
        for v in VIEWS:
            m = view == v
            rows.append([MODELS[key][2], VIEW_LABELS[v], int(m.sum())]
                        + [pct(correct[key, r][m].mean()) for r in OBSERVATION_RATIOS] + [pct(early[key][m].mean())])
    write("task4_seen_views.csv", ["model", "view", "test_clips"]
          + ["%d%%" % round(100 * r) for r in OBSERVATION_RATIOS] + ["mean 10-50%"], rows)

    # how much each model depends on the view: front minus side, and front minus 45, early and full
    gap_rows = []
    for key in MODELS:
        for other in ("45", "side"):
            a, b = view == "front", view == other
            for label, per_clip in (("10-50%", early[key]), ("100%", correct[key, 1.0].astype(float))):
                # unpaired views (different clips): resample each view separately
                diffs = [rng.choice(per_clip[a], a.sum()).mean() - rng.choice(per_clip[b], b.sum()).mean()
                         for _ in range(2000)]
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                gap_rows.append([MODELS[key][2], "front minus %s" % VIEW_LABELS[other], label,
                                 "%+.1f [%+.1f, %+.1f]" % (100 * (per_clip[a].mean() - per_clip[b].mean()),
                                                           100 * lo, 100 * hi)])
    write("task4_view_gaps.csv", ["model", "comparison", "observed", "difference (95% CI)"], gap_rows)

    # ---- 2. unseen viewpoint: the same camera-1 clips, view seen vs not seen in training --------
    cv_key = {key: key.replace("_cut", "_cv") for key in MODELS}
    ready = [key for key in MODELS if has_scores(cv_key[key])]
    unseen, unseen_rows, class_rows = {}, [], []
    for key in ready:
        for r in OBSERVATION_RATIOS:
            n, y, s = load_scores(cv_key[key], r)
            m = np.isin(names, n)                              # the camera-1 test clips
            assert np.array_equal(names[m], n) and m.sum() == len(n) == (view == "45").sum()
            unseen[key, r] = (s.argmax(1) == y, correct[key, r][m])
        c1_labels = labels[view == "45"]
        early_unseen = np.mean([unseen[key, r][0] for r in EARLY], 0)
        early_seen = np.mean([unseen[key, r][1] for r in EARLY], 0)
        for r in OBSERVATION_RATIOS + ["10-50%"]:
            u, s_ = (early_unseen, early_seen) if r == "10-50%" else (unseen[key, r][0].astype(float),
                                                                       unseen[key, r][1].astype(float))
            unseen_rows.append([MODELS[key][2], r if isinstance(r, str) else "%d%%" % round(100 * r),
                                pct(s_.mean()), pct(u.mean()), ci_text(u - s_, rng)])
        for c in range(len(SUBSET_CLASS_IDS)):
            m = c1_labels == c
            class_rows.append([SUBSET_CLASS_IDS[c], SUBSET_NAMES[c], MODELS[key][2], int(m.sum()),
                               pct(early_seen[m].mean()), pct(early_unseen[m].mean()),
                               ci_text(early_unseen[m] - early_seen[m], rng)])
    if ready:
        write("task4_unseen_view.csv", ["model", "observed", "45° seen in training", "45° not seen",
                                        "change (95% CI)"], unseen_rows)
        write("task4_unseen_view_per_class.csv", ["class_id", "action", "model", "test_clips",
                                                  "mean 10-50%: seen", "mean 10-50%: not seen", "change (95% CI)"],
              class_rows)
        # is the pose model's drop smaller than an RGB model's? (paired on clips, early ratios)
        drop = {key: np.mean([unseen[key, r][0].astype(float) - unseen[key, r][1] for r in EARLY], 0)
                for key in ready}
        if "pose_cut" in ready:
            write("task4_pose_vs_rgb_drop.csv", ["comparison", "difference in change, 10-50% (95% CI)"],
                  [["pose change minus %s change" % MODELS[k][2], ci_text(drop["pose_cut"] - drop[k], rng)]
                   for k in ready if k != "pose_cut"])

    # ---- figure ----------------------------------------------------------------------------------
    xs = [100 * r for r in OBSERVATION_RATIOS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    ax = axes[0]
    for key, (color, marker, label) in MODELS.items():
        for v in VIEWS:
            m = view == v
            ax.plot(xs, [100 * correct[key, r][m].mean() for r in OBSERVATION_RATIOS], color=color,
                    ls=VIEW_STYLE[v], lw=1.8, label="%s, %s" % (label.split(" (")[0], VIEW_LABELS[v]))
    ax.set_title("All cameras in training: accuracy by view", color=INK, fontsize=11, loc="left")
    ax = axes[1]
    for key in ready:
        color, marker, label = MODELS[key]
        ax.plot(xs, [100 * unseen[key, r][1].mean() for r in OBSERVATION_RATIOS], color=color, lw=1.8, ls="--",
                label="%s, 45° seen" % label.split(" (")[0])
        ax.plot(xs, [100 * unseen[key, r][0].mean() for r in OBSERVATION_RATIOS], color=color, lw=2.2,
                marker=marker, ms=5, mec=SURFACE, label="%s, 45° unseen" % label.split(" (")[0])
    ax.set_title("Camera-1 (45°) test clips: view seen vs unseen in training", color=INK, fontsize=11, loc="left")
    if not ready:
        ax.text(0.5, 0.5, "cross-view runs not finished yet", transform=ax.transAxes, ha="center", color=MUTED)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_ylim(0, 100)
        ax.set_xticks([10, 30, 50, 70, 100])
        ax.set_xlabel("Share of the clip observed (%)", color=INK)
        ax.set_ylabel("Top-1 accuracy (%)", color=INK)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        if ax.lines:
            ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="lower right", ncol=1 if ax is axes[1] else 3)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "task4_viewpoint.png", dpi=170, facecolor=SURFACE)

    names_out = ["task4_seen_views.csv", "task4_view_gaps.csv"]
    if ready:
        names_out += ["task4_unseen_view.csv"] + (["task4_pose_vs_rgb_drop.csv"] if "pose_cut" in ready else [])
    for name in names_out:
        print("\n== %s" % name)
        with open(Path("results/tables", name)) as f:
            for row in csv.reader(f):
                print(" | ".join(row))
    print("cross-view runs with scores: %s" % (", ".join(ready) or "none yet"))


if __name__ == "__main__":
    main()
