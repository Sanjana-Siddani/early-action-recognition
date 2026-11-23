"""Train the attentive probe on cached, frozen V-JEPA 2 tokens.

On full clips by default; with --cut-ratios each training clip is drawn at a random one of those
observation ratios (for early recognition). Needs the features of every ratio used, from
src/data_prep/extract_vjepa_features.py. Run from the project root:
    python -m src.training.train_vjepa_probe
    python -m src.training.train_vjepa_probe --cut-ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0
    python -m src.training.train_vjepa_probe --cut-ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0 --protocol cv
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
from src.models.rgb.dataset import VJEPAFeatures
from src.models.rgb.vjepa import AttentiveProbe
from src.utils.device import get_device
from src.utils.ntu import SUBSET_ACTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="data/processed/ntu60/vjepa2_vitl")
    ap.add_argument("--protocol", choices=["cs", "cv", "csval"], default="cs",
                    help="cv: train on cameras 2 and 3 only; csval: validation performers held out")
    ap.add_argument("--run-name", default=None,
                    help="default: vjepa2_ntu12, vjepa2_ntu12_cut with --cut-ratios, plus _cv with --protocol cv")
    ap.add_argument("--cut-ratios", type=float, nargs="+", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.run_name = args.run_name or (("vjepa2_ntu12_cut" if args.cut_ratios else "vjepa2_ntu12")
                                      + ("" if args.protocol == "cs" else "_" + args.protocol))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    num_classes = len(SUBSET_ACTIONS)
    ckpt_dir = Path("experiments/checkpoints") / args.run_name
    log_dir = Path("experiments/logs") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VJEPAFeatures(args.features_dir, "train", train_ratios=args.cut_ratios, protocol=args.protocol)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    test_ds = VJEPAFeatures(args.features_dir, "test", protocol=args.protocol)
    test_loader = DataLoader(test_ds, 128, shuffle=False, num_workers=args.num_workers,
                             persistent_workers=args.num_workers > 0)
    print("device %s | protocol %s | train %d clips | test %d clips | train ratios %s"
          % (device, args.protocol, len(train_ds), len(test_ds), args.cut_ratios or [1.0]), flush=True)

    model = AttentiveProbe(num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
                                                pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss()

    metrics_path = log_dir / "metrics.csv"
    metrics_path.write_text("epoch,train_loss,train_acc,test_loss,test_acc,seconds\n")
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        tot_loss = correct = seen = 0
        for x, y, _ in train_loader:
            x, y = x.float().to(device), y.to(device)   # float16 tensors do not transfer to MPS reliably
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        res = evaluate(model, test_loader, device=device, num_classes=num_classes)
        secs = time.time() - t0
        with open(metrics_path, "a") as f:
            f.write("%d,%.4f,%.4f,%.4f,%.4f,%.1f\n" % (epoch + 1, tot_loss / seen, correct / seen, res["loss"],
                                                      res["top1"], secs))
        print("epoch %d/%d | train loss %.3f acc %.3f | test loss %.3f acc %.4f | %.1fs"
              % (epoch + 1, args.epochs, tot_loss / seen, correct / seen, res["loss"], res["top1"], secs), flush=True)
        torch.save(dict(model=model.state_dict(), epoch=epoch + 1), ckpt_dir / "last.pt")

    # headline number = the final epoch (no test-set checkpoint selection)
    with open(log_dir / "final_eval.json", "w") as f:
        json.dump(dict(actions=SUBSET_ACTIONS, protocol=args.protocol, epochs=args.epochs, acc=res["top1"], **res), f)
    print("FINAL test acc %.4f on %d clips" % (res["top1"], res["n"]), flush=True)


if __name__ == "__main__":
    main()
