#!/bin/bash
# Label-free loop with pooled tracing and contrast-based stopping (2026-11-19). Each round: pool_trace.py from the current weights for 100
# steps (35k weights), checkpoints every 25 steps; all scored on nine regions (round_eval.py); the candidate (start or a checkpoint) with the
# highest mean arrangement contrast over the six cross-fitted regions becomes the next start (pick_best.py). Stops when the start wins.
# usage: pool_loop.sh START.pt FIRST_ROUND LAST_ROUND   -> outputs/scorer_loss/pool_loop.txt (picks), rounds/<region>.json (scores)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; X=$S/xreg; CUR=$1; CURN=pl_start
for k in $(seq $2 $3); do
  $P code/scorer_loss/mk_round.py $X/pl${k}_start.pt $CUR > /dev/null
  [ -f $S/pool/pl$k/step100.pt ] || A2_CKPT=$PWD/$X/pl${k}_start_full.pt $P code/scorer_loss/pool_trace.py --tag pl$k --steps 100 --ck 25,50,75,100 --seed $k > $S/pool_pl$k.log 2>&1
  args="pl${k}s=$X/pl${k}_start.pt"; names="pl${k}s"; for c in 025 050 075 100; do args="$args pl${k}_$c=$S/pool/pl$k/step$c.pt"; names="$names pl${k}_$c"; done
  for reg in r1 r2 r7 r3 r4 r6 r5 r8 r9; do
    T=foldA; case $reg in r3|r4|r6) T=foldB;; esac; if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
    $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/pool_loop_scores.txt
  done; unset A2_REGION
  best=$($P code/scorer_loss/pick_best.py $names 2>> $S/pool_loop.txt); echo "round $k: pick $best $(date +%H:%M)" >> $S/pool_loop.txt
  if [ "$best" = "pl${k}s" ]; then echo "start wins, stopping" >> $S/pool_loop.txt; break; fi
  CUR=$S/pool/pl$k/step${best#pl${k}_}.pt
done; echo "done $(date +%H:%M)" >> $S/pool_loop.txt
