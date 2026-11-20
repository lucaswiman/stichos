#!/bin/bash
# Pooled label-free tracing (pool_trace.py) from the round-4 pick, 35k weights and all weights; then scoring of steps 100/200/300 on all
# nine regions (round_eval.py). -> outputs/scorer_loss/pool_scores.txt
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; export A2_CKPT=$PWD/$S/xreg/rd6_start_full.pt
$P code/scorer_loss/pool_trace.py --tag p35k --lr 1e-3 > $S/pool_p35k.log 2>&1 &
A2_ALLW=1 $P code/scorer_loss/pool_trace.py --tag pall --lr 1e-4 > $S/pool_pall.log 2>&1 &
wait; echo "trained $(date +%H:%M)"; unset A2_CKPT
args=""; for t in p35k pall; do for s in 100 200 300; do args="$args ${t}_$s=$S/pool/$t/step$s.pt"; done; done
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac; if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/pool_scores.txt; echo "scored $reg $(date +%H:%M)"
done
