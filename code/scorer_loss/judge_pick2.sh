#!/bin/bash
# Fresh test of the arrangement-contrast selector (judge_pick.sh): seeds 1 and 2 of the round-1 tracing runs on r1, r2, r7 (s<seed>_<r>),
# scored on all nine regions. Do region 1's other seeds also give the best weights, and does contrast still rank them?
# usage: judge_pick2.sh -> outputs/scorer_loss/judge_pick2.txt (+ rounds/<region>.json)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; args=""
for r in r1 r2 r7; do A=$S/A2_$r; [ $r = r1 ] && A=$S/A2; for sd in 1 2; do args="$args s${sd}_$r=$A/ls_s${sd}_online_foldA/step100.pt"; done; done
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/judge_pick2.txt; echo "done $reg $(date +%H:%M)"
done
