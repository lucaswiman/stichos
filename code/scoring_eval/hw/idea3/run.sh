#!/bin/bash
cd /home/lucaswiman/personal/scrollprize
for i in letter rand; do .venv/bin/python -I code/scoring_eval/hw/idea3/idea3_level.py $i > outputs/scoring_eval/HW/idea3/log_$i.txt 2>&1; done
grep -h "window AUROC\|mean predicted\|^| idea3" outputs/scoring_eval/HW/idea3/log_*.txt
