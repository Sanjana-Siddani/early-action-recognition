#!/bin/zsh
# Task 4 unseen-view runs, one after another. Each step logs to experiments/logs/<run>.stdout.log.
set -e
cd "$(dirname "$0")/.."
# a step already marked DONE in the log is skipped, so the queue can simply be restarted
is_done() { grep -q "DONE  $1\$" experiments/logs/task4_queue.log 2>/dev/null; }
step() { echo "$(date '+%F %T') START $1" >> experiments/logs/task4_queue.log; }
done_() { echo "$(date '+%F %T') DONE  $1" >> experiments/logs/task4_queue.log; }

if ! is_done vjepa2_cv; then
step vjepa2_cv
python -m src.training.train_vjepa_probe --cut-ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0 --protocol cv > experiments/logs/vjepa2_ntu12_cut_cv.stdout.log 2>&1
python -m src.evaluation.eval_ntu12 --model vjepa2_cv --task2 >> experiments/logs/vjepa2_ntu12_cut_cv.stdout.log 2>&1
done_ vjepa2_cv
fi

if ! is_done r2plus1d_cv; then
step r2plus1d_cv
python -m src.training.train_rgb --cut --protocol cv --eval-every 5 --resume > experiments/logs/r2plus1d_ntu12_cut_cv.stdout.log 2>&1
python -m src.evaluation.eval_ntu12 --model r2plus1d_cv --task2 >> experiments/logs/r2plus1d_ntu12_cut_cv.stdout.log 2>&1
done_ r2plus1d_cv
fi

if ! is_done pose_pretrain; then
step pose_pretrain
python -m src.training.pretrain_pose_ntu60 --resume > experiments/logs/ctrgcn_ntu60_cams23.stdout.log 2>&1
done_ pose_pretrain
fi

if ! is_done pose_cv; then
step pose_cv
python -m src.training.train_pose --protocol cv > experiments/logs/ctrgcn_ntu12_cut_cv.stdout.log 2>&1
python -m src.evaluation.eval_ntu12 --model pose_cv --task2 >> experiments/logs/ctrgcn_ntu12_cut_cv.stdout.log 2>&1
done_ pose_cv
fi
