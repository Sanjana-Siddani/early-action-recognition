"""Backup task: confidence-based early decision ("predict now or wait for more frames").

Each clip is replayed as a stream: the system looks at the first 10%, 20%, ... 100% of it, and at
every step computes a confidence C from the current prediction. If C >= tau it commits to that
prediction; otherwise it waits for the next 10%. At 100% it must predict. A rule is judged by two
numbers on the test set: accuracy, and the mean share of the clip observed when it decided
(earliness). Sweeping tau traces the trade-off between the two.

The scores come from the Task 5 ("csval") models, already computed at every ratio on the
validation performers and the test set, so nothing is retrained. Same protocol as Task 5: the
learned confidence and every threshold tau are chosen on the validation performers only, and the
test set is used once.

Confidence rules (none is told how much of the clip has been seen):
    max_prob   - the highest class probability
    margin     - highest minus second-highest probability
    entropy    - 1 - normalised entropy of the class probabilities
    stable     - max_prob, but only once the top-1 class is the same as at the previous step
    learned    - logistic regression estimating P(prediction is correct) from the above plus the
                 change in max_prob since the last step and how many models agree; fitted on the
                 validation performers (leave-one-performer-out for choosing tau)
Baselines: predicting at a fixed share of the clip (today's setting), and an oracle that decides
at the first step where the prediction is right (a bound no real rule can reach).

    python -m src.decision.early_decision

Writes results/tables/backup_decision_curves.csv, backup_decision_points.csv,
backup_decision_per_action.csv and results/figures/backup_early_decision.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation.task3_analysis import FIGURES, GRID, INK, MUTED, SURFACE, TABLES, bootstrap_ci
from src.fusion.data import load
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_NAMES

MODELS = ["pose", "r2plus1d", "vjepa2"]
PREDICTORS = {"pose": ["pose"], "r2plus1d": ["r2plus1d"], "vjepa2": ["vjepa2"],
              "pose+r2plus1d": ["pose", "r2plus1d"], "fusion": MODELS}   # fusion = geometric mean
LABELS = {"pose": "CTR-GCN (pose)", "r2plus1d": "R(2+1)D-18 (RGB)", "vjepa2": "V-JEPA 2 (RGB)",
          "pose+r2plus1d": "Pose + R(2+1)D (geometric)", "fusion": "Fusion of all three (geometric)"}
COLORS = {"pose": "#2a78d6", "r2plus1d": "#eb6834", "vjepa2": "#1baf7a", "pose+r2plus1d": "#c2448f",
          "fusion": "#7b4bc4"}
RULES = ["max_prob", "margin", "entropy", "stable", "learned"]
RULE_COLORS = {"max_prob": "#7b4bc4", "margin": "#2a78d6", "entropy": "#1baf7a", "stable": "#eb6834",
               "learned": "#c2448f"}
RATIOS = np.array(OBSERVATION_RATIOS)
STEPS = len(RATIOS)
TOLERANCES = [1, 2, 5]          # "lose at most X points of full-clip accuracy"
BUDGETS = [0.3, 0.4, 0.5]       # "observe at most this share of the clip on average"


# ---------------------------------------------------------------- data

def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def sequences(split):
    """Per clip and step: names (N,), labels (N,), performer (N,), {model: log-probs (N, STEPS, 12)}."""
    d = load(split, MODELS)
    n = len(d["labels"]) // STEPS
    names = d["names"].reshape(STEPS, n)
    assert (names == names[0]).all() and np.allclose(d["ratio"].reshape(STEPS, n)[:, 0], RATIOS)
    logp = {m: log_softmax(d["logits"][m]).reshape(STEPS, n, -1).transpose(1, 0, 2) for m in MODELS}
    return names[0], d["labels"][:n], d["subject"][:n], logp


def predictor_probs(logp, members):
    """Class probabilities (N, STEPS, 12) of one model or of the geometric mean of several."""
    lp = log_softmax(np.mean([logp[m] for m in members], 0))
    return np.exp(lp)


def signals(logp, members):
    """Confidence signals per clip and step, each (N, STEPS)."""
    p = predictor_probs(logp, members)
    top = np.sort(p, -1)
    pred = p.argmax(-1)
    s = dict(max_prob=top[..., -1], margin=top[..., -1] - top[..., -2],
             entropy=1 + (p * np.log(p + 1e-12)).sum(-1) / np.log(p.shape[-1]))
    same = np.zeros_like(s["max_prob"])
    same[:, 1:] = pred[:, 1:] == pred[:, :-1]
    s["same_as_prev"] = same
    s["stable"] = s["max_prob"] * same
    delta = np.zeros_like(s["max_prob"])
    delta[:, 1:] = s["max_prob"][:, 1:] - s["max_prob"][:, :-1]
    s["delta"] = delta
    s["agree"] = np.mean([logp[m].argmax(-1) == pred for m in members], 0)
    for m in members:
        s["max_prob_" + m] = np.exp(logp[m]).max(-1)
    return pred, s


def features(s, members):
    keys = ["max_prob", "margin", "entropy", "same_as_prev", "delta", "agree"] + ["max_prob_" + m for m in members]
    return np.stack([s[k] for k in keys], -1)                    # (N, STEPS, F)


def fit_learned(X, correct):
    clf = LogisticRegression(C=1.0, max_iter=2000)
    with np.errstate(all="ignore"):
        clf.fit(X.reshape(-1, X.shape[-1]), correct.reshape(-1))
    return clf


def learned_conf(clf, X):
    with np.errstate(all="ignore"):            # macOS Accelerate raises spurious matmul warnings
        c = clf.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(X.shape[:2])
    assert np.isfinite(c).all()
    return c


# ---------------------------------------------------------------- policy

def decide(conf, taus):
    """Step at which each clip commits, for each threshold: (K, N). Forced at the last step."""
    hit = conf[None] >= np.asarray(taus)[:, None, None]
    hit[..., -1] = True
    return hit.argmax(-1)


def outcome(step, correct):
    """Per clip: correct at the step it decided (0/1) and share of the clip observed then."""
    rows = np.arange(correct.shape[0])
    return correct[rows, step].astype(float), RATIOS[step]


def thresholds(conf_val):
    return np.unique(np.concatenate([np.quantile(conf_val, np.linspace(0, 1, 401)), [np.inf]]))


def curve(conf, correct, taus):
    steps = decide(conf, taus)
    acc = correct[np.arange(correct.shape[0])[None], steps].mean(1)
    return acc, RATIOS[steps].mean(1)


# ---------------------------------------------------------------- main

def main():
    rng = np.random.default_rng(0)
    TABLES.mkdir(parents=True, exist_ok=True)
    val_names, yv, subj_v, lv = sequences("val")
    test_names, yt, _, lt = sequences("test")
    print("val %d clips, test %d clips, %d steps of 10%%" % (len(yv), len(yt), STEPS))

    curve_rows, point_rows, store = [], [], {}
    for pname, members in PREDICTORS.items():
        pv, sv = signals(lv, members)
        pt, st = signals(lt, members)
        cv_, ct_ = pv == yv[:, None], pt == yt[:, None]          # correct at each step (N, STEPS)

        # learned confidence: out-of-fold on validation (to choose tau), refit on all of it for test
        Xv, Xt = features(sv, members), features(st, members)
        sv["learned"] = np.zeros_like(sv["max_prob"])
        for s in np.unique(subj_v):
            tr = subj_v != s
            sv["learned"][~tr] = learned_conf(fit_learned(Xv[tr], cv_[tr]), Xv[~tr])
        st["learned"] = learned_conf(fit_learned(Xv, cv_), Xt)

        fixed_val, fixed_test = cv_.mean(0), ct_.mean(0)
        for j, r in enumerate(RATIOS):
            curve_rows.append(dict(predictor=pname, rule="fixed", tau="", val_acc=fixed_val[j], val_observed=r,
                                   test_acc=fixed_test[j], test_observed=r))
        first = np.where(ct_.any(1), ct_.argmax(1), STEPS - 1)   # oracle: first step that is right
        oracle = (ct_.any(1).mean(), RATIOS[first].mean())
        curve_rows.append(dict(predictor=pname, rule="oracle", tau="", val_acc="", val_observed="",
                               test_acc=oracle[0], test_observed=oracle[1]))
        store[pname] = dict(fixed=fixed_test, oracle=oracle, curves={}, correct=ct_, conf=st)

        for rule in RULES:
            taus = thresholds(sv[rule])
            va, vo = curve(sv[rule], cv_, taus)
            ta, to = curve(st[rule], ct_, taus)
            store[pname]["curves"][rule] = (to, ta)
            for k in range(len(taus)):
                curve_rows.append(dict(predictor=pname, rule=rule, tau=taus[k], val_acc=va[k], val_observed=vo[k],
                                       test_acc=ta[k], test_observed=to[k]))

            # operating points chosen on validation, compared with the fixed rule chosen the same way
            targets = [("within %d pt of full clip" % x, va >= fixed_val[-1] - x / 100,
                        fixed_val >= fixed_val[-1] - x / 100, "acc") for x in TOLERANCES]
            targets += [("observe <= %d%% on average" % (100 * b), vo <= b + 1e-9, RATIOS <= b + 1e-9, "obs")
                        for b in BUDGETS]
            for name, ok, ok_fixed, kind in targets:
                if not ok.any():
                    continue
                cand = np.where(ok)[0]
                k = cand[np.argmin(vo[cand])] if kind == "acc" else cand[np.argmax(va[cand])]
                jf = np.where(ok_fixed)[0]
                jf = jf.min() if kind == "acc" else jf.max()
                hit, obs = outcome(decide(st[rule], [taus[k]])[0], ct_)
                fhit = ct_[:, jf].astype(float)
                dacc = bootstrap_ci(hit - fhit, rng)
                dobs = bootstrap_ci(obs - RATIOS[jf], rng)
                point_rows.append(dict(
                    predictor=pname, rule=rule, target=name, tau=float(taus[k]),
                    val_acc=100 * va[k], val_observed=100 * vo[k],
                    test_acc=100 * hit.mean(), test_observed=100 * obs.mean(),
                    decided_by_50pct=100 * (obs <= 0.5 + 1e-9).mean(),
                    mean_checks=float((decide(st[rule], [taus[k]])[0] + 1).mean()),
                    fixed_ratio=100 * RATIOS[jf], fixed_test_acc=100 * fhit.mean(),
                    acc_diff=100 * (hit - fhit).mean(), acc_diff_low=100 * dacc[0], acc_diff_high=100 * dacc[1],
                    observed_diff=100 * (obs.mean() - RATIOS[jf]), observed_diff_low=100 * dobs[0],
                    observed_diff_high=100 * dobs[1]))
        print("%-14s full clip %.1f | oracle %.1f at %.0f%% observed" % (
            pname, 100 * fixed_test[-1], 100 * oracle[0], 100 * oracle[1]))

    for fname, rows in (("backup_decision_curves.csv", curve_rows), ("backup_decision_points.csv", point_rows)):
        with open(TABLES / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print("\noperating points (tau chosen on validation; test once):")
    print("%-14s %-9s %-28s %6s %6s | fixed %4s %6s | dAcc [95%% CI]      dObserved [95%% CI]" % (
        "predictor", "rule", "target", "acc", "obs", "at", "acc"))
    for r in point_rows:
        if r["predictor"] in ("fusion", "pose", "vjepa2", "r2plus1d", "pose+r2plus1d"):
            print("%-14s %-9s %-28s %6.1f %5.1f%% | %4.0f%% %6.1f | %+5.1f [%+.1f, %+.1f]  %+5.1f [%+.1f, %+.1f]" % (
                r["predictor"], r["rule"], r["target"], r["test_acc"], r["test_observed"], r["fixed_ratio"],
                r["fixed_test_acc"], r["acc_diff"], r["acc_diff_low"], r["acc_diff_high"], r["observed_diff"],
                r["observed_diff_low"], r["observed_diff_high"]))

    # per action, at the headline point: fusion, max_prob, within 2 points of full clip
    head = next(r for r in point_rows if r["predictor"] == "fusion" and r["rule"] == "max_prob"
                and r["target"] == "within 2 pt of full clip")
    f = store["fusion"]
    step = decide(f["conf"]["max_prob"], [head["tau"]])[0]
    hit, obs = outcome(step, f["correct"])
    action_rows = [dict(action=a, clips=int((yt == c).sum()), mean_observed=100 * obs[yt == c].mean(),
                        acc=100 * hit[yt == c].mean(), full_clip_acc=100 * f["correct"][yt == c, -1].mean())
                   for c, a in enumerate(SUBSET_NAMES)]
    action_rows.sort(key=lambda r: r["mean_observed"])
    with open(TABLES / "backup_decision_per_action.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(action_rows[0]))
        w.writeheader()
        w.writerows(action_rows)
    print("\nper action (fusion, max_prob, tau=%.3f): mean %% observed when deciding" % head["tau"])
    for r in action_rows:
        print("  %-22s %5.1f%%  acc %.1f (full clip %.1f)" % (r["action"], r["mean_observed"], r["acc"],
                                                             r["full_clip_acc"]))

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), facecolor=SURFACE, gridspec_kw=dict(width_ratios=[1.1, 1.1, 1]))
    xs = 100 * RATIOS
    ax = axes[0]
    ax.plot(xs, 100 * f["fixed"], color=MUTED, lw=1.6, marker="o", ms=4, label="Fixed share of the clip")
    for rule in RULES:
        to, ta = f["curves"][rule]
        o = np.argsort(to)
        ax.plot(100 * to[o], 100 * ta[o], color=RULE_COLORS[rule], lw=1.8, label="Confidence: " + rule.replace("_", " "))
    ax.plot(100 * f["oracle"][1], 100 * f["oracle"][0], "*", color=INK, ms=11, label="Oracle (first correct step)")
    ax.plot(head["test_observed"], head["test_acc"], "o", mfc="none", mec=INK, ms=12, mew=1.5)
    ax.set_title("Fusion of all three: accuracy vs how much is observed", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")

    ax = axes[1]
    for pname in PREDICTORS:
        to, ta = store[pname]["curves"]["max_prob"]
        o = np.argsort(to)
        ax.plot(100 * to[o], 100 * ta[o], color=COLORS[pname], lw=2.2 if pname == "fusion" else 1.6,
                label=LABELS[pname])
        ax.plot(xs, 100 * store[pname]["fixed"], color=COLORS[pname], lw=1, ls=":", alpha=0.8)
    ax.set_title("Max-probability rule (solid) vs fixed share (dotted)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    for ax in axes[:2]:
        ax.set_xlabel("Mean share of the clip observed when deciding (%)", color=INK)
        ax.set_ylabel("Test accuracy (%)", color=INK)
        ax.set_xticks(xs)
        ax.set_xlim(5, 102)
        ax.grid(axis="y", color=GRID, lw=1)

    ax = axes[2]
    names = [r["action"] for r in action_rows]
    ax.barh(names, [r["mean_observed"] for r in action_rows], color=COLORS["fusion"], height=0.65)
    ax.axvline(head["test_observed"], color=INK, lw=1, ls=":")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Mean share observed when deciding (%)", color=INK)
    ax.set_title("When the system decides, by action (circled point)", color=INK, fontsize=11, loc="left")
    ax.tick_params(axis="y", colors=INK, labelsize=8.5)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "backup_early_decision.png", dpi=170, facecolor=SURFACE)
    print("\n-> results/tables/backup_decision_*.csv, results/figures/backup_early_decision.png")


if __name__ == "__main__":
    main()
