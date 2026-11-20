#!/bin/bash
# PHerc. 172 (Scroll 5): label-free pooled tracing on six sections of the window (v1 v3 v4 v6 v7 v9), three sections held out (v2 v5 v8).
#   w0: from the weak model, plain refreshed tracing (as round 1 on Scroll 1)      wg: from the weak model, density gate 0.5 + P >= 0.5
#   tq: from the four-scroll scan-transfer model (never saw PHerc0172), density gate 0.5 + P >= 0.5
# Scored on the held-out sections: arrangement contrast (label-free) and agreement with the published Scroll 5 prediction (reference only).
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; TQ=$PWD/models/tequila/production/four_scrolls_scan_transfer_seed42.pth; TR=v1,v3,v4,v6,v7,v9
$P code/scorer_loss/pool_trace.py --tag p172_w0 --regions $TR --full --steps 150 --ck 25,50,75,100,125,150 --gate 1.0 --and 0 > $S/pool_p172_w0.log 2>&1 &
$P code/scorer_loss/pool_trace.py --tag p172_wg --regions $TR --full --steps 150 --ck 25,50,75,100,125,150 --gate 0.5 --and 0.5 > $S/pool_p172_wg.log 2>&1 &
A2_CKPT=$TQ $P code/scorer_loss/pool_trace.py --tag p172_tq --regions $TR --full --steps 150 --ck 25,50,75,100,125,150 --gate 0.5 --and 0.5 > $S/pool_p172_tq.log 2>&1 &
wait; echo "trained $(date +%H:%M)" >> $S/p172.txt
for reg in v2 v5 v8; do
  a=""; for t in w0 wg; do for c in 050 100 150; do a="$a ${t}_$c=$S/pool/p172_$t/step$c.pt"; done; done
  A2_REGION=$reg $P code/unread/unread_eval.py weak=start $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p172.txt
  a=""; for c in 050 100 150; do a="$a tq_$c=$S/pool/p172_tq/step$c.pt"; done
  A2_CKPT=$TQ A2_REGION=$reg $P code/unread/unread_eval.py tequila=start $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p172.txt
done; echo "done $(date +%H:%M)" >> $S/p172.txt
