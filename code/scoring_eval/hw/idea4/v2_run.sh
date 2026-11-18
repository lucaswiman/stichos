#!/bin/bash
cd /home/lucaswiman/personal/scrollprize
.venv/bin/python -I code/scoring_eval/hw/idea4/v2_train.py 3000 v2 > outputs/scoring_eval/HW/idea4/train_v2.txt 2>&1
.venv/bin/python -I code/scoring_eval/hw/idea4/v2_eval.py v2 > outputs/scoring_eval/HW/idea4/eval_v2.txt 2>&1
tail -9 outputs/scoring_eval/HW/idea4/train_v2.txt; cat outputs/scoring_eval/HW/idea4/RESULTS_v2.md
