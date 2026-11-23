"""Fine-tune the published NTU-60 CTR-GCN on the 12-class benchmark with randomly cut clips.

Every training clip is shortened to a random observation ratio, so the model learns to
recognise an action from its beginning. With --protocol cv (Task 4) it trains on cameras 2 and 3
only, starting from the NTU-60 model pretrained without camera 1. Run from the project root:
    python -m src.training.train_pose
    python -m src.training.train_pose --protocol cv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.evaluate import evaluate
from src.models.pose.dataset import NTU12Pose
from src.models.pose.model import NTU60_CAMS23_WEIGHTS, NTU60_JOINT_WEIGHTS, NTU60_NOVAL_WEIGHTS, build_ctrgcn_12way
from src.utils.device import get_device
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["cs", "cv", "csval"], default="cs",
                    help="cv: Task 4 unseen view; csval: Task 5, validation performers held out")
    ap.add_argument("--run-name", default=None, help="default: ctrgcn_ntu12_cut, or ctrgcn_ntu12_cut_cv")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=4e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-batches", type=int, default=0, help="smoke test: batches per epoch")
    args = ap.parse_args()
    args.run_name = args.run_name or "ctrgcn_ntu12_cut" + ("" if args.protocol == "cs" else "_" + args.protocol)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    num_classes = len(SUBSET_ACTIONS)
    ckpt_dir = Path("experiments/checkpoints") / args.run_name
    log_dir = Path("experiments/logs") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_ds = NTU12Pose("train", random_rot=True, train_ratios=OBSERVATION_RATIOS, protocol=args.protocol)
    test_ds = NTU12Pose("test", protocol=args.protocol)
    kw = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, **kw)
    print("device %s | protocol %s | train %d clips | test %d clips"
          % (device, args.protocol, len(train_ds), len(test_ds)), flush=True)

    model = build_ctrgcn_12way(weights=dict(cs=NTU60_JOINT_WEIGHTS, cv=NTU60_CAMS23_WEIGHTS,
                                            csval=NTU60_NOVAL_WEIGHTS)[args.protocol])
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    metrics_path = log_dir / "metrics.csv"
    metrics_path.write_text("epoch,train_loss,train_acc,test_loss,test_acc,seconds\n")
    for epoch in range(args.epochs):
        t0 = time.time()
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
        sched.step()
        res = evaluate(model, test_loader, device=device, num_classes=num_classes)   # full clips
        secs = time.time() - t0
        with open(metrics_path, "a") as f:
            f.write("%d,%.4f,%.4f,%.4f,%.4f,%.0f\n" % (
                epoch + 1, tot_loss / seen, correct / seen, res["loss"], res["top1"], secs))
        print("epoch %d/%d | train loss %.3f acc %.3f (cut clips) | test loss %.3f acc %.4f (full clips) | %.0fs"
              % (epoch + 1, args.epochs, tot_loss / seen, correct / seen, res["loss"], res["top1"], secs), flush=True)
        torch.save(dict(model=model.state_dict(), epoch=epoch + 1), ckpt_dir / "last.pt")

    # headline number = the final epoch (no test-set checkpoint selection)
    with open(log_dir / "final_eval.json", "w") as f:
        json.dump(dict(actions=SUBSET_ACTIONS, protocol=args.protocol, epochs=args.epochs, acc=res["top1"], **res), f)
    print("FINAL full-clip test acc %.4f on %d clips" % (res["top1"], res["n"]), flush=True)


if __name__ == "__main__":
    main()
