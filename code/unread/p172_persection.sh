#!/bin/bash
# PHerc. 172, the recipe that worked on Scroll 1: one plain refreshed-tracing run per section from the weak model (candidates), each scored on
# the held-out sections v2 v5 v8 by arrangement contrast (selection) and by agreement with the published prediction (reference only).
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
run() { [ -f $S/pool/p172_s$1/step100.pt ] || $P code/scorer_loss/pool_trace.py --tag p172_s$1 --regions $1 --full --steps 100 --ck 50,100 --gate 1.0 --and 0 > $S/pool_p172_s$1.log 2>&1; }
run v1 & run v4 & run v7 & wait; run v3 & run v6 & run v9 & wait; echo "trained $(date +%H:%M)" >> $S/p172_ps.txt
a=""; for s in v1 v4 v7 v3 v6 v9; do for c in 050 100; do a="$a s${s}_$c=$S/pool/p172_s$s/step$c.pt"; done; done
for reg in v2 v5 v8; do A2_REGION=$reg $P code/unread/unread_eval.py $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p172_ps.txt; done; echo "done $(date +%H:%M)" >> $S/p172_ps.txt
