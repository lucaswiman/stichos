#!/bin/bash
# PHerc. 139 (same scan type as Scroll 1): the Scroll 1 recipe. Round 1 = one plain refreshed-tracing run per section on its LEFT half from
# the weak model (4 sections x 2 seeds = 8 candidates, 100 steps); every candidate and the weak start scored on all four sections:
# arrangement contrast (selection; LetterSeg never saw this scroll) and agreement with the published full-resolution prediction on the
# untouched RIGHT halves (reference only). -> outputs/scorer_loss/p139_r1.txt, unread/a<k>.json
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
run() { [ -f $S/pool/p139_$1_s$2/step100.pt ] || $P code/scorer_loss/pool_trace.py --tag p139_$1_s$2 --regions $1 --steps 100 --ck 50,100 --gate 1.0 --and 0 --seed $2 > $S/pool_p139_$1_s$2.log 2>&1; }
run a1 0 & run a2 0 & run a3 0 & run a4 0 & wait; run a1 1 & run a2 1 & run a3 1 & run a4 1 & wait; echo "trained $(date +%H:%M)" >> $S/p139_r1.txt
a="weak=start s1final=$S/pool/pl3/step075.pt"; for r in a1 a2 a3 a4; do for sd in 0 1; do a="$a c${r}s${sd}=$S/pool/p139_${r}_s$sd/step100.pt"; done; done
for reg in a1 a2 a3 a4; do A2_REGION=$reg $P code/unread/unread_eval.py $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p139_r1.txt; done; echo "done $(date +%H:%M)" >> $S/p139_r1.txt
