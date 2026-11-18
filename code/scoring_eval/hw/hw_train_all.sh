#!/bin/bash
# train the four new arms concurrently; logs in outputs/scoring_eval/HW/<arm>/train.log
cd /home/lucaswiman/personal/scrollprize
for a in R384 H384 H384lo H384fz; do
  mkdir -p outputs/scoring_eval/HW/$a
  .venv/bin/python -I code/scoring_eval/hw/hw_train.py $a > outputs/scoring_eval/HW/$a/train.log 2>&1 &
done
wait
tail -n 1 outputs/scoring_eval/HW/*/train.log
