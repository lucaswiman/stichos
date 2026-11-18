#!/bin/bash
# Idea 1 at the letter classifier's native scale, 2 seeds; waits for the H192 arm training to finish
cd /home/lucaswiman/personal/scrollprize
while pgrep -f "hw_train.py H192" > /dev/null; do sleep 20; done
for seed in 0 1; do for g in s1 o3; do
  for i in letter192 rand192; do .venv/bin/python -I code/scoring_eval/hw/idea1_ranker.py $g $i 1500 $seed > outputs/scoring_eval/HW/idea1/log_${i}_${g}_s$seed.txt 2>&1 & done; wait
done; done
grep -h "^| idea1" outputs/scoring_eval/HW/idea1/log_*192*.txt
