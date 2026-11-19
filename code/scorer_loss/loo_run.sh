#!/bin/bash
# Unread-scroll test of label-free tracing on the three labelled scrolls (loo_trace.py). usage: loo_run.sh [PARAMS=df] [SEED=0]
cd /home/lucaswiman/personal/scrollprize; PS=${1:-df}; SD=${2:-0}
for X in 0814 0841 0009B; do for mode in top all bottom oracle; do
  .venv/bin/python -I code/scorer_loss/loo_trace.py $X $mode $SD $PS 100 2>&1 | grep "RESULT\|readability (contrast)" | cut -c1-700 >> outputs/scorer_loss/loo_trace_${PS}_s$SD.txt
done; done; echo "done $(date +%H:%M)"
