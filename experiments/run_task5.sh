#!/bin/zsh
# Task 5 queue: retrain the three cut-clip models without the 4 validation performers ("csval"
# protocol), then score each on the validation and test clips at every observation ratio, saving
# per-clip scores and feature vectors for fusion. Steps run one after another (they share the GPU);
# each logs to experiments/logs/<run>.stdout.log and its start/end time to task5_queue.log.
# A step already marked DONE is skipped, so after an interruption just start the script again:
#     nohup caffeinate -is ./experiments/run_task5.sh &
set -e
cd "$(dirname "$0")/.."
Q=experiments/logs/task5_queue.log
is_done() { grep -q "DONE  $1\$" $Q 2>/dev/null; }
step() { echo "$(date '+%F %T') START $1" >> $Q; }
done_() { echo "$(date '+%F %T') DONE  $1" >> $Q; }
PY=${PY:-eaction/bin/python}
RATIOS="0.1 0.2 0.3 0.4 0.5 0.7 1.0"   # the ratios V-JEPA 2 features are cached at for training clips

# 1. V-JEPA 2 tokens of the validation clips at the three ratios not cached yet (the others exist)
if ! is_done vjepa2_extract_val; then
step vjepa2_extract_val
$PY -m src.data_prep.extract_vjepa_features --protocol csval --splits val --ratios 0.6 0.8 0.9 \
    > experiments/logs/vjepa2_extract_val.stdout.log 2>&1
done_ vjepa2_extract_val
fi

# 2. V-JEPA 2 probe
if ! is_done vjepa2_csval; then
step vjepa2_csval
L=experiments/logs/vjepa2_ntu12_cut_csval.stdout.log
$PY -m src.training.train_vjepa_probe --cut-ratios ${=RATIOS} --protocol csval > $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model vjepa2_csval --task2 --split val >> $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model vjepa2_csval --task2 >> $L 2>&1
done_ vjepa2_csval
fi

# 3. R(2+1)D, fine-tuned end to end (~3 h)
if ! is_done r2plus1d_csval; then
step r2plus1d_csval
L=experiments/logs/r2plus1d_ntu12_cut_csval.stdout.log
$PY -m src.training.train_rgb --cut --protocol csval --eval-every 5 --resume >> $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model r2plus1d_csval --task2 --split val >> $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model r2plus1d_csval --task2 >> $L 2>&1
done_ r2plus1d_csval
fi

# 4. CTR-GCN pretrained on NTU-60 without the validation performers (~14 h)
if ! is_done pose_pretrain_noval; then
step pose_pretrain_noval
$PY -m src.training.pretrain_pose_ntu60 --protocol csval --eval-every 13 --resume \
    >> experiments/logs/ctrgcn_ntu60_noval.stdout.log 2>&1
done_ pose_pretrain_noval
fi

# 5. CTR-GCN fine-tuned on the 12 classes with cut clips
if ! is_done pose_csval; then
step pose_csval
L=experiments/logs/ctrgcn_ntu12_cut_csval.stdout.log
$PY -m src.training.train_pose --protocol csval > $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model pose_csval --task2 --split val >> $L 2>&1
$PY -m src.evaluation.eval_ntu12 --model pose_csval --task2 >> $L 2>&1
done_ pose_csval
fi
