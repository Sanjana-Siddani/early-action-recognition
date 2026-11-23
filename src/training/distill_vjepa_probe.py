"""Task 5: transfer what the pose model knows into the RGB model (cross-modal knowledge distillation).

The student is the V-JEPA 2 attentive probe, trained exactly like vjepa2_ntu12_cut_csval (same
cut-clip ratios, optimiser and schedule), plus a loss that pulls its class probabilities towards
the pose model's (the teacher, ctrgcn_ntu12_cut_csval) on the same clip cut at the same ratio:

    loss = CE(student, label) + alpha * w * T^2 * KL(teacher_T || student_T)

--mode kd   : w = 1 for every clip (copy pose everywhere)
--mode skd  : selective; w = 1 only where pose did better than RGB on that clip, i.e. where the
              teacher gives the true class a higher probability than the original V-JEPA 2 probe
              did, else 0 (copy pose only where it is ahead, keep RGB's own strengths elsewhere)

Teacher and original-probe outputs on the training clips come from
    python -m src.evaluation.eval_ntu12 --model pose_csval   --split train --ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0
    python -m src.evaluation.eval_ntu12 --model vjepa2_csval --split train --ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0
After training the student is scored on the validation and test clips at every ratio, saving
scores and features like eval_ntu12 (experiments/logs/<run>/scores_[val_]r<ratio>.npz), so
src.fusion.run_fusion can use it with --students.

    python -m src.training.distill_vjepa_probe --mode skd --alpha 1.0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.evaluation.evaluate import evaluate
from src.fusion.data import RUNS, score_file, softmax
from src.models.rgb.dataset import VJEPAFeatures
from src.models.rgb.vjepa import AttentiveProbe
from src.utils.device import get_device
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS

TRAIN_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def load_train_outputs(run):
    """{(name, ratio): logits} of one model on the training clips."""
    out = {}
    for r in TRAIN_RATIOS:
        d = np.load(score_file(run, "train", r))
        out.update({(n, r): s for n, s in zip(d["names"], d["scores"])})
    return out


class DistillFeatures(VJEPAFeatures):
    """VJEPAFeatures that also returns the teacher's logits and the distillation weight of each item."""

    def __init__(self, *a, teacher=None, weights=None, **kw):
        super().__init__(*a, **kw)
        self.teacher, self.weights = teacher, weights

    def __getitem__(self, i):
        name, label = self.items[i]
        r = self.train_ratios[np.random.randint(len(self.train_ratios))]
        tokens = torch.from_numpy(np.load(self.dir / ("r%.2f" % r) / (name + ".npy")))
        return tokens, label, torch.from_numpy(self.teacher[(name, r)]), float(self.weights[(name, r)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["kd", "skd"], required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--run-name", default=None, help="default: vjepa2_<mode>_a<alpha>_csval")
    ap.add_argument("--features-dir", default="data/processed/ntu60/vjepa2_vitl")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.run_name = args.run_name or "vjepa2_%s_a%g_csval" % (args.mode, args.alpha)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    log_dir = Path("experiments/logs") / args.run_name
    ckpt_dir = Path("experiments/checkpoints") / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    teacher = load_train_outputs(RUNS["pose"])
    if args.mode == "skd":
        rgb = load_train_outputs(RUNS["vjepa2"])
        train_rows = VJEPAFeatures(args.features_dir, "train", protocol="csval").items
        label = {n: y for n, y in train_rows}
        weights = {k: float(softmax(teacher[k])[label[k[0]]] > softmax(rgb[k])[label[k[0]]]) for k in teacher}
    else:
        weights = {k: 1.0 for k in teacher}
    frac = np.mean(list(weights.values()))

    train_ds = DistillFeatures(args.features_dir, "train", train_ratios=TRAIN_RATIOS, protocol="csval",
                               teacher=teacher, weights=weights)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    print("device %s | %s alpha %g T %g | train %d clips | distilled on %.1f%% of (clip, ratio) pairs"
          % (device, args.mode, args.alpha, args.temperature, len(train_ds), 100 * frac), flush=True)

    model = AttentiveProbe(len(SUBSET_ACTIONS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
                                                pct_start=0.1)
    T = args.temperature
    metrics = log_dir / "metrics.csv"
    metrics.write_text("epoch,train_loss,ce,kd,train_acc,seconds\n")
    t_all = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        tot = tot_ce = tot_kd = correct = seen = 0
        for x, y, t_logits, w in train_loader:
            x, y = x.float().to(device), y.to(device)
            t_logits, w = t_logits.float().to(device), w.float().to(device)
            out = model(x)
            ce = F.cross_entropy(out, y)
            kl = F.kl_div(F.log_softmax(out / T, 1), F.softmax(t_logits / T, 1), reduction="none").sum(1)
            kd = (w * kl).mean() * T * T
            loss = ce + args.alpha * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            n = len(y)
            tot += loss.item() * n
            tot_ce += ce.item() * n
            tot_kd += kd.item() * n
            correct += (out.argmax(1) == y).sum().item()
            seen += n
        secs = time.time() - t0
        with open(metrics, "a") as f:
            f.write("%d,%.4f,%.4f,%.4f,%.4f,%.1f\n" % (epoch + 1, tot / seen, tot_ce / seen, tot_kd / seen,
                                                     correct / seen, secs))
        print("epoch %d/%d | loss %.3f (ce %.3f kd %.3f) acc %.3f | %.1fs"
              % (epoch + 1, args.epochs, tot / seen, tot_ce / seen, tot_kd / seen, correct / seen, secs), flush=True)
    torch.save(dict(model=model.state_dict(), epoch=args.epochs, args=vars(args)), ckpt_dir / "last.pt")
    train_secs = time.time() - t_all

    # score the student on validation and test at every ratio, keeping features for fusion
    feats = []
    model.fc.register_forward_pre_hook(lambda m, inp: feats.append(inp[0].detach().float().cpu()))
    summary = dict(vars(args), distilled_fraction=frac, train_seconds=train_secs)
    for split in ("val", "test"):
        ds = VJEPAFeatures(args.features_dir, split, protocol="csval")
        loader = DataLoader(ds, 128, shuffle=False, num_workers=args.num_workers)
        accs = {}
        for r in OBSERVATION_RATIOS:
            feats.clear()
            res = evaluate(model, loader, observation_ratio=r, device=device, return_predictions=True)
            accs[r] = res["top1"]
            np.savez(score_file(args.run_name, split, r), names=np.array(res["names"]), labels=np.array(res["labels"]),
                     scores=np.array(res["scores"], dtype=np.float32),
                     features=torch.cat(feats).numpy().astype(np.float16))
        summary[split] = accs
        if split == "val":
            print("val accuracy by ratio:", " ".join("%.1f" % (100 * a) for a in accs.values()),
                  "| early %.1f" % (100 * np.mean([accs[r] for r in OBSERVATION_RATIOS[:5]])), flush=True)
    with open(log_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)


if __name__ == "__main__":
    main()
