#!/bin/bash
cd /home/lucaswiman/personal/scrollprize
for h in linear mlp; do .venv/bin/python -I code/scoring_eval/hw/idea5/idea5_fzladder.py $h > outputs/scoring_eval/HW/idea5/log_$h.txt 2>&1 & done; wait
grep -h "mean score\|^| idea5" outputs/scoring_eval/HW/idea5/log_*.txt
