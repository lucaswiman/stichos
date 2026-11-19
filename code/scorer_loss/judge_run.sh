#!/bin/bash
# Known-good labels as a JUDGE of label-free updates (2026-11-19): for existing adapted weights of each Scroll 1 region (tracing route static /
# refreshed, three hand-labelled letters, plain pseudo-labels), the change in label AP on hand-labelled tiles of the three other scrolls,
# next to the change in agreement on Scroll 1 (anch_eval.py). Does a harmful update on Scroll 1 also cost AP where the truth is known?
# usage: judge_run.sh   -> outputs/scorer_loss/judge_<region>.txt, anch/<region>_judge.json
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
for reg in r3 r1 r4 r2 r6 r7; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi
  ANCH_TAG=_judge $P code/scorer_loss/anch_eval.py traced_s0=$A/oracle_s0_loop1_$T/step100.pt traced_s1=$A/oracle_s1_loop1_$T/step100.pt traced_s2=$A/oracle_s2_loop1_$T/step100.pt refreshed=$A/ls_s0_online_$T/step100.pt letters3=$A/oracle_s0_n3/step100.pt pseudo=$A/pl_s0/step100.pt 2>&1 | grep -v "Warn\|vv = " > $S/judge_$reg.txt; echo "done $reg $(date +%H:%M)"
done
