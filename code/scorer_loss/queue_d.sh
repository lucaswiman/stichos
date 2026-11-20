#!/bin/bash
# After the first-layer-only unread-scroll test: the same test training all 35,073 adapted weights, for the two arms that bound it
# (oracle = hand labels on six frames, top = label-free tracing of the six most readable frames). -> outputs/scorer_loss/loo_trace_all_s0.txt
cd /home/lucaswiman/personal/scrollprize
until grep -q "RESULT 0009B oracle" outputs/scorer_loss/loo_trace_df_s0.txt 2>/dev/null; do sleep 30; done
for X in 0814 0841 0009B; do for mode in oracle top; do
  .venv/bin/python -I code/scorer_loss/loo_trace.py $X $mode 0 all 100 2>&1 | grep "RESULT" | cut -c1-700 >> outputs/scorer_loss/loo_trace_all_s0.txt
done; done; echo "done $(date +%H:%M)"
