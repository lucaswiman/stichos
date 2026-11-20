#!/bin/bash
# How many steps? (user question 2026-11-19: "100 Adam steps is a number pulled out of ...; try 50 and 150"). Pooled tracing from the round-4
# pick for 150 steps, checkpoints every 25, each scored on nine regions (truth + contrast). Starts when the PHerc1447 runs have finished.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
until [ -f $S/pool/uA/step100.pt ] && [ -f $S/pool/uB/step100.pt ]; do sleep 30; done; sleep 60
[ -f $S/pool/ps150/step150.pt ] || A2_CKPT=$PWD/$S/xreg/rd6_start_full.pt $P code/scorer_loss/pool_trace.py --tag ps150 --steps 150 --ck 25,50,75,100,125,150 > $S/pool_ps150.log 2>&1
args=""; for c in 025 050 075 100 125 150; do args="$args ps150_$c=$S/pool/ps150/step$c.pt"; done
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac; if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/step_test.txt
done; echo "done $(date +%H:%M)" >> $S/step_test.txt
