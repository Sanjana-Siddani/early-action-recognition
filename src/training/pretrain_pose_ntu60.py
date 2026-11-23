"""Pretrain CTR-GCN (joint) on NTU-60 without camera 1, for the unseen-viewpoint experiment (Task 4).

The published CTR-GCN checkpoint was trained on all three cameras, so it has seen the 45-degree
view that the "cv" protocol holds out. This trains the same model from scratch with CTR-GCN's
own NTU-60 recipe (65 epochs, SGD 0.1, warm-up 5, steps at 35 and 55, batch 64), on all 60
classes but only the cross-subject training performers filmed by cameras 2 and 3. The 12-class
fine-tuning (src/training/train_pose.py --protocol cv) then starts from this checkpoint, the same
way the cross-subject run starts from the published one.

With --protocol csval (Task 5) it instead trains on all three cameras but without the validation
performers (VAL_SUBJECTS), so the fusion validation clips are never seen by the pose model.

Run from the project root:
    python -m src.training.pretrain_pose_ntu60
    python -m src.training.pretrain_pose_ntu60 --protocol csval
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.evaluation.evaluate import evaluate
from src.models.pose.dataset import CTRGCN, _npz_member, _split_names, _tools
from src.models.pose.model import _ctrgcn
from src.utils.device import get_device
from src.utils.ntu import CV_TEST_CAMERAS, CV_TRAIN_CAMERAS, VAL_SUBJECTS, parse_name


class NTU60Cameras(Dataset):
    """All 60 classes of one CTR-GCN cross-subject split, restricted to some cameras."""

    def __init__(self, split, cameras, train, exclude_performers=(), npz_path=CTRGCN / "data/ntu/NTU60_CS.npz",
                 names_file=CTRGCN / "data/ntu/statistics/skes_available_name.txt"):
        names = _split_names(split, names_file)
        self.rows = np.array([i for i, n in enumerate(names) if parse_name(n)["camera"] in cameras
                              and parse_name(n)["performer"] not in exclude_performers])
        self.names = [names[i] for i in self.rows]
        self.labels = np.load(npz_path)["y_" + split].argmax(1)[self.rows]
        if not np.array_equal(self.labels, [parse_name(n)["action"] - 1 for n in self.names]):
            raise ValueError("%s rows do not line up with %s" % (npz_path, names_file))
        self.x = _npz_member(npz_path, "x_" + split)      # memory-mapped (N, 300, 150)
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        d = np.asarray(self.x[self.rows[i]])
        d = d.reshape(d.shape[0], 2, 25, 3).transpose(3, 0, 2, 1)                 # C, T, V, M
        valid = int(np.sum(d.sum(0).sum(-1).sum(-1) != 0))
        d = _tools().valid_crop_resize(d, valid, [0.5, 1] if self.train else [0.95], 64)
        if self.train:
            d = _tools().random_rot(d)
        return d, int(self.labels[i]), self.names[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["cv", "csval"], default="cv",
                    help="cv: cameras 2+3 only (Task 4); csval: all cameras, validation performers removed (Task 5)")
    ap.add_argument("--run-name", default=None, help="default: ctrgcn_ntu60_cams23, or ctrgcn_ntu60_noval")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--steps", type=int, nargs="+", default=[35, 55])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=4e-4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-batches", type=int, default=0, help="smoke test: batches per epoch")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.run_name = args.run_name or ("ctrgcn_ntu60_cams23" if args.protocol == "cv" else "ctrgcn_ntu60_noval")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    ckpt_dir = Path("experiments/checkpoints") / args.run_name
    log_dir = Path("experiments/logs") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.protocol == "cv":
        train_ds = NTU60Cameras("train", CV_TRAIN_CAMERAS, train=True)
        # held-out performers at the held-out camera: only watched, never used to pick anything
        test_ds = NTU60Cameras("test", CV_TEST_CAMERAS, train=False)
    else:
        all_cameras = {1, 2, 3}
        train_ds = NTU60Cameras("train", all_cameras, train=True, exclude_performers=VAL_SUBJECTS)
        test_ds = NTU60Cameras("test", all_cameras, train=False)
    kw = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, **kw)
    print("device %s | protocol %s | train %d clips | test %d clips | 60 classes"
          % (device, args.protocol, len(train_ds), len(test_ds)), flush=True)

    model = _ctrgcn(60).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    def lr_at(epoch):   # CTR-GCN's schedule: linear warm-up, then x0.1 at each step
        if epoch < args.warmup:
            return args.lr * (epoch + 1) / args.warmup
        return args.lr * 0.1 ** sum(epoch >= s for s in args.steps)

    start_epoch = 0
    if args.resume and (ckpt_dir / "last.pt").exists():
        ck = torch.load(ckpt_dir / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"]
        print("resumed from epoch", start_epoch, flush=True)

    metrics_path = log_dir / "metrics.csv"
    if start_epoch == 0:
        metrics_path.write_text("epoch,lr,train_loss,train_acc,test_loss,test_acc,seconds\n")
    res = None
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch)
        model.train()
        tot_loss = correct = seen = 0
        for b, (x, y, _) in enumerate(train_loader):
            if args.limit_batches and b >= args.limit_batches:
                break
            x, y = x.float().to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        last = epoch + 1 == args.epochs
        if (epoch + 1) % args.eval_every == 0 or last:
            res = evaluate(model, test_loader, device=device, num_classes=60)
        else:
            res = dict(res or {}, top1=float("nan"), loss=float("nan"))
        secs = time.time() - t0
        with open(metrics_path, "a") as f:
            f.write("%d,%.4g,%.4f,%.4f,%.4f,%.4f,%.0f\n" % (
                epoch + 1, lr_at(epoch), tot_loss / seen, correct / seen, res["loss"], res["top1"], secs))
        print("epoch %d/%d | lr %.4g | train loss %.3f acc %.3f | test loss %.3f acc %.4f | %.0fs"
              % (epoch + 1, args.epochs, lr_at(epoch), tot_loss / seen, correct / seen, res["loss"], res["top1"], secs),
              flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch + 1), ckpt_dir / "last.pt")

    with open(log_dir / "final_eval.json", "w") as f:
        json.dump(dict(epochs=args.epochs, acc=res["top1"], **res), f)
    print("FINAL NTU-60 test acc %.4f on %d clips" % (res["top1"], res["n"]), flush=True)


if __name__ == "__main__":
    main()
