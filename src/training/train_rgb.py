"""Fine-tune Kinetics-400 R(2+1)D-18 on the 12-class NTU benchmark (Task 1 RGB baseline).

Trains with the fixed centre crop (no actor box), on full clips or, with --cut, on clips
shortened to a random observation ratio (for early recognition).

Run from the project root:
    python -m src.training.train_rgb
    python -m src.training.train_rgb --cut
    python -m src.training.train_rgb --cut --protocol cv     # Task 4: train on cameras 2 and 3 only
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.evaluate import evaluate
from src.models.rgb.dataset import NTURGBClips
from src.models.rgb.model import build_r2plus1d_18
from src.utils.device import get_device
from src.utils.ntu import OBSERVATION_RATIOS, SUBSET_ACTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="data/processed/ntu60/rgb_frames_full")
    ap.add_argument("--protocol", choices=["cs", "cv", "csval"], default="cs")
    ap.add_argument("--run-name", default=None,
                    help="default: r2plus1d_ntu12, r2plus1d_ntu12_cut with --cut, plus _cv with --protocol cv")
    ap.add_argument("--cut", action="store_true", help="cut every training clip to a random observation ratio")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4, help="pretrained backbone")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="new final layer")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-batches", type=int, default=0, help="smoke test: batches per epoch")
    ap.add_argument("--freeze-early", action="store_true",
                    help="freeze stem + layer1 (~1.7x faster on MPS; they hold generic Kinetics filters)")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="full test evaluation every N epochs (the last epoch is always evaluated)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.run_name = args.run_name or (("r2plus1d_ntu12_cut" if args.cut else "r2plus1d_ntu12")
                                      + ("" if args.protocol == "cs" else "_" + args.protocol))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    num_classes = len(SUBSET_ACTIONS)
    ckpt_dir = Path("experiments/checkpoints") / args.run_name
    log_dir = Path("experiments/logs") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_ds = NTURGBClips(args.frames_dir, "train", num_frames=args.num_frames,
                           train_ratios=OBSERVATION_RATIOS if args.cut else None, protocol=args.protocol)
    test_ds = NTURGBClips(args.frames_dir, "test", num_frames=args.num_frames, protocol=args.protocol)
    kw = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, args.batch_size * 2, shuffle=False, **kw)
    print("device %s | protocol %s | train %d clips | test %d clips | %d classes"
          % (device, args.protocol, len(train_ds), len(test_ds), num_classes), flush=True)

    model = build_r2plus1d_18(num_classes, pretrained=not args.no_pretrained).to(device)
    frozen = [model.stem, model.layer1] if args.freeze_early else []
    for mod in frozen:
        for p in mod.parameters():
            p.requires_grad = False
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr},
                             {"params": head, "lr": args.head_lr}], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    start_epoch = 0
    if args.resume and (ckpt_dir / "last.pt").exists():
        ck = torch.load(ckpt_dir / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"]
        print("resumed from epoch", start_epoch, flush=True)

    metrics_path = log_dir / "metrics.csv"
    if start_epoch == 0:
        metrics_path.write_text("epoch,train_loss,train_acc,test_loss,test_acc,seconds\n")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        for mod in frozen:      # keep frozen layers' BatchNorm statistics at their pretrained values
            mod.eval()
        tot_loss = correct = seen = 0
        for b, (clips, labels, _) in enumerate(tqdm(train_loader, mininterval=30)):
            if args.limit_batches and b >= args.limit_batches:
                break
            clips, labels = clips.to(device), labels.to(device)
            out = model(clips)
            loss = loss_fn(out, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(labels)
            correct += (out.argmax(1) == labels).sum().item()
            seen += len(labels)
        sched.step()

        if args.limit_batches:
            test_loader_iter = torch.utils.data.Subset(test_ds, range(min(len(test_ds), 32)))
            res = evaluate(model, DataLoader(test_loader_iter, 16), device=device, num_classes=num_classes)
        elif (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            res = evaluate(model, test_loader, device=device, num_classes=num_classes)
        else:
            res = dict(top1=float("nan"), loss=float("nan"))
        secs = time.time() - t0
        with open(metrics_path, "a") as f:
            f.write("%d,%.4f,%.4f,%.4f,%.4f,%.0f\n" % (
                epoch + 1, tot_loss / seen, correct / seen, res["loss"], res["top1"], secs))
        print("epoch %d/%d | train loss %.3f acc %.3f | test loss %.3f acc %.4f | %.0fs"
              % (epoch + 1, args.epochs, tot_loss / seen, correct / seen, res["loss"], res["top1"], secs),
              flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=epoch + 1), ckpt_dir / "last.pt")

    # headline number = the final epoch (no test-set checkpoint selection)
    with open(log_dir / "final_eval.json", "w") as f:
        json.dump(dict(actions=SUBSET_ACTIONS, protocol=args.protocol, epochs=args.epochs, acc=res["top1"], **res), f)
    print("FINAL test acc %.4f on %d clips" % (res["top1"], res["n"]), flush=True)
    print("per-class acc:", " ".join("A%03d=%.2f" % (a, p) for a, p in zip(SUBSET_ACTIONS, res["per_class_acc"])))


if __name__ == "__main__":
    main()
