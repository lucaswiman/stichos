#!/bin/bash
# native-scale reruns of the letter-start arms; waits for the idea1 batch to free the GPU
cd /home/lucaswiman/personal/scrollprize
while pgrep -f idea1_ranker.py > /dev/null; do sleep 20; done
for a in H192fz H192lo; do
  mkdir -p outputs/scoring_eval/HW/$a
  .venv/bin/python -I code/scoring_eval/hw/hw_train.py $a > outputs/scoring_eval/HW/$a/train.txt 2>&1
  .venv/bin/python -I code/scoring_eval/hw/bench_arms.py $a > outputs/scoring_eval/HW/$a/bench.txt 2>&1
done
tail -qn 1 outputs/scoring_eval/HW/H192*/train.txt; grep -h "^| H192" outputs/scoring_eval/HW/H192*/bench.txt
