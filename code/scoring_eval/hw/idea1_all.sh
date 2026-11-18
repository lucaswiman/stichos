#!/bin/bash
cd /home/lucaswiman/personal/scrollprize; mkdir -p outputs/scoring_eval/HW/idea1
for g in s1 o3; do
  for i in letter hwlo rand; do .venv/bin/python -I code/scoring_eval/hw/idea1_ranker.py $g $i > outputs/scoring_eval/HW/idea1/log_${i}_$g.txt 2>&1 & done
  wait
done
grep -h "^| idea1" outputs/scoring_eval/HW/idea1/log_*.txt
