#!/bin/bash
# Averages of the top candidates by arrangement contrast (judge_pick.sh / judge_pick2.sh ranking, label-free): top4c = the four highest
# (u2_r1, s1_r1, u1_r1, s2_r1: all region 1), top6c = top four + u1_r2, s1_r2. Scored on all nine regions. -> outputs/scorer_loss/judge_pick3.txt
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; X=$S/xreg
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T top4c=$X/top4c.pt top6c=$X/top6c.pt 2>&1 | grep -v "Warn\|vv = " >> $S/judge_pick3.txt; echo "done $reg $(date +%H:%M)"
done
