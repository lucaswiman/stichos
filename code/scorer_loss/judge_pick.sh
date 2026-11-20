#!/bin/bash
# Can the label-free arrangement contrast PICK a good finished update? (2026-11-19) Twelve candidate weight files = each traced region's own
# tracing update from round 1 (u1_<r>, start = weak model) and round 2 (u2_<r>, start = round-1 mean). Every candidate is applied to all
# nine regions and scored by truth (agreement, hand-label AP) and by arrangement contrast (LetterSeg fold that never used that region's
# weak map as noise: foldA for r1 r2 r7, foldB for r3 r4 r6; r5 r8 r9 with foldA, for information).
# Selection rule to test: the candidate with the highest mean contrast over the six folded regions, judged on r5 r8 r9 (never traced).
# usage: judge_pick.sh   -> outputs/scorer_loss/judge_pick.txt (+ rounds/<region>.json)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
until grep -q "^done round 2" $S/rounds_rd2.out; do sleep 30; done
args=""
for r in r1 r2 r7 r3 r4 r6; do
  T=foldA; case $r in r3|r4|r6) T=foldB;; esac; A=$S/A2_$r; [ $r = r1 ] && A=$S/A2
  args="$args u1_$r=$A/ls_s0_online_$T/step100.pt u2_$r=$A/ls_s0_rd2_$T/step100.pt"
done
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/judge_pick.txt; echo "done $reg $(date +%H:%M)"
done
