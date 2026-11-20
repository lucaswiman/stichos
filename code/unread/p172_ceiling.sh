#!/bin/bash
# PHerc. 172 ceiling diagnostic (NOT label-free): adapt the weak model on six sections with the published prediction as labels, 35k weights and
# all weights; agreement with the published prediction on the held-out sections v2 v5 v8. How much can this adaptation give here at all?
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; TR=v1,v3,v4,v6,v7,v9
$P code/scorer_loss/pool_trace.py --tag p172_ref35k --regions $TR --full --reflab --steps 150 --ck 50,100,150 --gate 1.0 > $S/pool_p172_ref35k.log 2>&1 &
A2_ALLW=1 $P code/scorer_loss/pool_trace.py --tag p172_refall --regions $TR --full --reflab --steps 300 --ck 100,200,300 --gate 1.0 --lr 1e-4 > $S/pool_p172_refall.log 2>&1 &
wait
a=""; for c in 050 100 150; do a="$a ref35k_$c=$S/pool/p172_ref35k/step$c.pt"; done; for c in 100 200 300; do a="$a refall_$c=$S/pool/p172_refall/step$c.pt"; done
for reg in v2 v5 v8; do A2_REGION=$reg $P code/unread/unread_eval.py $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p172_ceiling.txt; done; echo "done $(date +%H:%M)" >> $S/p172_ceiling.txt
