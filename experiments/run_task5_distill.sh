#!/bin/zsh
# Task 5 pose -> RGB distillation sweep: plain (kd) and selective (skd) distillation into the
# V-JEPA 2 probe at three loss weights. The setting is chosen later on the validation clips.
cd "$(dirname "$0")/.."
PY=${PY:-eaction/bin/python}
Q=experiments/logs/task5_queue.log
for mode in kd skd; do
  for a in 0.5 1 2; do
    run=vjepa2_${mode}_a${a}_csval
    grep -q "DONE  $run\$" $Q 2>/dev/null && continue
    echo "$(date '+%F %T') START $run" >> $Q
    $PY -W ignore -m src.training.distill_vjepa_probe --mode $mode --alpha $a > experiments/logs/$run.stdout.log 2>&1
    echo "$(date '+%F %T') DONE  $run" >> $Q
  done
done
