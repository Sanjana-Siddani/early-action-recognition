#!/bin/zsh
# Live view of the Task 4 queue. Refreshes every 30 s; Ctrl+C to stop watching (training keeps going).
cd "$(dirname "$0")/.."
while true; do
  clear
  echo "== $(date '+%a %H:%M:%S')    queue:"
  cat experiments/logs/task4_queue.log
  echo
  if pgrep -f "src.training|src.evaluation" > /dev/null; then echo "running: $(pgrep -fl 'src\.(training|evaluation)' | sed 's/.*-m //' | head -1)"
  else echo "NOTHING RUNNING (finished, or stopped: restart with  nohup caffeinate -is ./experiments/run_task4.sh &)"; fi
  echo
  for f in r2plus1d_ntu12_cut_cv ctrgcn_ntu60_cams23 ctrgcn_ntu12_cut_cv; do
    [ -f experiments/logs/$f.stdout.log ] || continue
    echo "-- $f"
    tail -c 2000 experiments/logs/$f.stdout.log | tr '\r' '\n' | grep -v -i warn | grep . | tail -2
  done
  echo
  echo "memory free: $(memory_pressure | awk '/free percentage/ {print $NF}')   swap used: $(sysctl -n vm.swapusage | awk '{print $6}')"
  sleep 30
done
