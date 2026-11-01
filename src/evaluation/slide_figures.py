"""Pictures for the progress-update slides: sample frames, skeletons, and compact result figures.

    python -m src.evaluation.slide_figures

Writes PNGs to results/figures/slides/. The RGB pictures are zoomed on the actor so they stay
readable on a slide; the models themselves get the wider fixed centre crop. Frames come from
NTU RGB+D, so that folder is gitignored (the dataset's licence forbids redistribution).
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.evaluation.task3_analysis import load_scores
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS, SUBSET_NAMES, load_clips, observed_frames

OUT = Path("results/figures/slides")
VIDEOS = Path("data/raw/ntu60/nturgbd_raw/rgb_subset")
SKELETONS = Path("data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons")
# the slide deck's own colours
NAVY, CREAM, MUTED, GRID = "#1e2b3a", "#f5f3ee", "#6b7280", "#dddad2"
ORANGE, BLUE, GREEN = "#db832c", "#3b6ea5", "#2e8b77"
MODELS = {"pose_cut": (ORANGE, "Pose (CTR-GCN)"), "r2plus1d_cut": (BLUE, "R(2+1)D"), "vjepa2_cut": (GREEN, "V-JEPA 2")}
BONES = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21), (10, 9), (11, 10), (12, 11),
         (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 23), (23, 8),
         (24, 25), (25, 12)]


def read_skeleton(name):
    """Per frame, a list of (25, 2) arrays: each tracked body's joints in 1080p pixel coordinates."""
    lines = (SKELETONS / (name + ".skeleton")).read_text().split("\n")
    i, frames = 1, []
    for _ in range(int(lines[0])):
        n_bodies = int(lines[i]); i += 1
        bodies = []
        for _ in range(n_bodies):
            i += 1
            n_joints = int(lines[i]); i += 1
            pts = np.array([[float(v) for v in lines[i + j].split()[5:7]] for j in range(n_joints)])
            i += n_joints
            bodies.append(pts)
        frames.append(bodies)
    return frames


def main_body(frames, t):
    """The joints of the body that moves most over the clip (ignores ghost detections), at frame t."""
    t = min(t, len(frames) - 1)
    while t > 0 and not frames[t]:
        t -= 1
    if not frames[t]:
        return None
    return max(frames[t], key=lambda b: np.ptp(b[:, 1]))     # the tallest body in the frame


def body_box(skeleton, margin=1.25):
    """(x0, y0, side): a square around everywhere the actor's joints go during the clip."""
    pts = np.concatenate([main_body(skeleton, t) for t in range(len(skeleton)) if skeleton[t]])
    (x0, y0), (x1, y1) = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    side = margin * max(x1 - x0, y1 - y0)
    return (x0 + x1) / 2 - side / 2, (y0 + y1) / 2 - side / 2, side


def read_frame(clip, t):
    cap = cv2.VideoCapture(str(VIDEOS / clip["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError("could not read frame %d of %s" % (t, clip["name"]))
    return frame[:, :, ::-1]


def pick(action, camera=1, nth=0):
    """A test clip of one action from the frontal camera."""
    clips = [c for c in load_clips("test") if int(c["action"]) == action and int(c["camera"]) == camera]
    return clips[nth % len(clips)]


def draw_skeleton(ax, joints, color=ORANGE, lw=2.2, ms=3.5):
    if joints is None:
        return
    for a, b in BONES:
        ax.plot(joints[[a - 1, b - 1], 0], joints[[a - 1, b - 1], 1], color=color, lw=lw, solid_capstyle="round")
    ax.plot(joints[:, 0], joints[:, 1], "o", color="white", ms=ms, mec=color, mew=1)


def show_crop(ax, clip, t, box, skeleton=None, aspect=1.0):
    """The frame at t, zoomed to `box` (x0, y0, side); `aspect` < 1 narrows it to a portrait."""
    x0, y0, side = box
    w = side * aspect
    cx = x0 + side / 2
    ax.imshow(read_frame(clip, t))
    if skeleton is not None:
        draw_skeleton(ax, main_body(skeleton, t))
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(y0 + side, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", OUT / name)


def slide5_action_grid():
    fig, axes = plt.subplots(3, 4, figsize=(9.8, 9.0), facecolor=CREAM)
    for ax, action, label in zip(axes.flat, SUBSET_ACTIONS, SUBSET_NAMES):
        clip = pick(action)
        skel = read_skeleton(clip["name"])
        t = int(0.55 * (int(clip["video_frames"]) - 1))
        show_crop(ax, clip, t, body_box(skel), skel)
        ax.set_title(label, color=NAVY, fontsize=13, fontweight="bold", pad=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.04, hspace=0.16)
    save(fig, "slide05_twelve_actions.png")


def slide6_observation_frames(action=8):
    clip = pick(action)
    skel = read_skeleton(clip["name"])
    total = int(clip["video_frames"])
    box = body_box(skel)
    for ratio in (0.1, 0.3, 0.5, 1.0):
        fig = plt.figure(figsize=(4.1, 5.0), facecolor=CREAM)
        ax = fig.add_axes([0.03, 0.15, 0.94, 0.83])
        t = observed_frames(total, ratio) - 1
        show_crop(ax, clip, t, box, skel, aspect=0.92)
        fig.text(0.5, 0.085, "%d%% observed" % round(100 * ratio), ha="center", color=NAVY, fontsize=17, fontweight="bold")
        fig.text(0.5, 0.025, "last visible frame: %d of %d" % (t + 1, total), ha="center", color=MUTED, fontsize=11)
        save(fig, "slide06_%s_%03d.png" % (SUBSET_NAMES[SUBSET_ACTIONS.index(action)].replace(" ", "_"), round(100 * ratio)))


def slide10_curves_strip():
    labels = load_scores("pose_cut", 1.0)[1]
    fig, axes = plt.subplots(1, 12, figsize=(21.8, 3.0), sharey=True, facecolor=CREAM)
    xs = [100 * r for r in OBSERVATION_RATIOS]
    for c, ax in enumerate(axes):
        ax.set_facecolor(CREAM)
        for key, (color, label) in MODELS.items():
            ys = [100 * (load_scores(key, r)[2].argmax(1) == labels)[labels == c].mean() for r in OBSERVATION_RATIOS]
            ax.plot(xs, ys, color=color, lw=2.2, label=label)
        ax.set_title(SUBSET_NAMES[c], color=NAVY, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 103); ax.set_xticks([10, 50, 100]); ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=10)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Accuracy (%)", color=NAVY, fontsize=11)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, labelcolor=NAVY, fontsize=12, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.995, 0.02, "x-axis: share of the clip observed (%)", ha="right", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    save(fig, "slide10_per_action_curves_strip.png")


def slide12_falling_skeletons(action=43):
    clip = pick(action)
    skel = read_skeleton(clip["name"])
    total = len(skel)
    ts = [observed_frames(total, r) - 1 for r in (0.1, 0.3, 0.5, 0.7)]
    bodies = [main_body(skel, t) for t in ts]
    pts = np.concatenate(bodies)
    cy, half = (pts[:, 1].min() + pts[:, 1].max()) / 2, 0.58 * max(np.ptp(pts[:, 1]), np.ptp(pts[:, 0]))
    cx = (pts[:, 0].min() + pts[:, 0].max()) / 2
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 4.0), facecolor=CREAM)
    for ax, t, joints, lab in zip(axes, ts, bodies, ("10%", "30%", "50%", "70%")):
        ax.set_facecolor("white")
        draw_skeleton(ax, joints, lw=3, ms=5)
        ax.set_xlim(cx - half * 0.8, cx + half * 0.8); ax.set_ylim(cy + half, cy - half)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(lab + " observed", color=NAVY, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.03, "falling down: the skeleton at the last visible frame", ha="center", color=MUTED, fontsize=11.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.11, wspace=0.06)
    save(fig, "slide12_falling_down_skeletons.png")


def slide12_drink_rgb_vs_skeleton(action=1, nth=0, at=0.6):
    clip = pick(action, nth=nth)
    skel = read_skeleton(clip["name"])
    t = int(at * (int(clip["video_frames"]) - 1))
    joints = main_body(skel, t)
    # zoom on the upper body, where the cup is
    head, spine = joints[3], joints[0]
    side = 2.3 * abs(spine[1] - head[1])
    box = (head[0] - side / 2, head[1] - 0.22 * side, side)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), facecolor=CREAM)
    show_crop(axes[0], clip, t, box, aspect=1.15)
    axes[0].set_title("RGB frame: the cup is visible", color=NAVY, fontsize=13, fontweight="bold")
    axes[1].set_facecolor("white")
    draw_skeleton(axes[1], joints, lw=3.5, ms=6)
    axes[1].set_xlim(*axes[0].get_xlim()); axes[1].set_ylim(*axes[0].get_ylim())
    axes[1].set_xticks([]); axes[1].set_yticks([])
    for s in axes[1].spines.values():
        s.set_color(GRID)
    axes[1].set_title("Skeleton: same frame, no cup", color=NAVY, fontsize=13, fontweight="bold")
    for ax in axes:
        ax.set_aspect("equal")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.05)
    save(fig, "slide12_drink_water_rgb_vs_skeleton.png")


def slide13_confusion(key, ratio=0.3):
    # hand-to-face actions first, the four that every model mixes up in the middle of them
    order = [SUBSET_NAMES.index(n) for n in ("drink water", "brush hair", "eat meal", "brush teeth", "sneeze/cough",
                                              "headache", "sit down", "stand up", "kicking something", "jump up",
                                              "staggering", "falling down")]
    _, labels, scores = load_scores(key, ratio)
    pred = scores.argmax(1)
    conf = np.array([[np.mean(pred[labels == a] == b) for b in order] for a in order]) * 100
    fig, ax = plt.subplots(figsize=(8.7, 6.8), facecolor=CREAM)
    ax.imshow(conf, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("navy", ["#ffffff", "#1f4e86"]), vmin=0, vmax=100)
    for i in range(12):
        for j in range(12):
            if conf[i, j] >= 4.5:
                ax.text(j, i, "%.0f" % conf[i, j], ha="center", va="center", fontsize=9.5,
                        color="white" if conf[i, j] > 55 else NAVY)
    names = [SUBSET_NAMES[c].replace("kicking something", "kicking") for c in order]
    ax.set_xticks(range(12)); ax.set_xticklabels(names, rotation=40, ha="right", color=NAVY, fontsize=10.5)
    ax.set_yticks(range(12)); ax.set_yticklabels(names, color=NAVY, fontsize=10.5)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=11); ax.set_ylabel("True action", color=MUTED, fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.add_patch(Rectangle((1.5, 1.5), 4, 4, fill=False, ec="#b7443a", lw=2.8))
    ax.text(5.6, 1.35, "hand-to-face block", color="#b7443a", fontsize=11, fontweight="bold", va="bottom", ha="left")
    ax.set_title("%s at 30%% observed (%% of each true action)" % MODELS[key][1], color=NAVY, fontsize=13,
                 fontweight="bold", loc="left", pad=10)
    fig.tight_layout()
    save(fig, "slide13_confusion_30pct_%s.png" % key.replace("_cut", ""))


def main():
    slide5_action_grid()
    slide6_observation_frames()
    slide10_curves_strip()
    slide12_falling_skeletons()
    slide12_drink_rgb_vs_skeleton()
    for key in MODELS:
        slide13_confusion(key)


if __name__ == "__main__":
    main()
