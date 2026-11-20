#!/bin/bash
# PHerc1447 with the corrected (original) depth order: label-free pooled tracing from the weak model on the left halves (uA2), scored by
# contrast; the official argus-v3 prediction is used ONLY as a diagnostic reference (agreement printed separately), never for selection.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
until [ -f $S/pool/uA2/step100.pt ]; do sleep 30; done
args="start=start s1best=$S/pool/p35k/step100.pt"; for c in 025 050 075 100; do args="$args uA2_$c=$S/pool/uA2/step$c.pt"; done
for reg in u1 u2; do A2_REGION=$reg $P code/unread/unread_eval.py $args 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/unread_round2.txt; done; echo "done $(date +%H:%M)" >> $S/unread_round2.txt
