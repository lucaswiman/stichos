#!/bin/bash
# Idea 5 controls: which ingredient matters (handwriting backbone, the ordering loss, freezing)?
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I code/scoring_eval/hw/idea5/idea5_fzladder.py"; O=outputs/scoring_eval/HW/idea5
$P linear 1500 1.0 imagenet 1 > $O/log_linear_imagenet.txt 2>&1 &
$P linear 1500 1.0 random 1 > $O/log_linear_random.txt 2>&1 &
wait
NHEADS=3 $P linear 1500 1.0 random 0 > $O/log_linear_random_ft.txt 2>&1 &
NHEADS=3 $P linear 1500 1.0 letter 0 > $O/log_linear_ft.txt 2>&1 &
wait
grep -h "^| idea5" $O/log_linear_imagenet.txt $O/log_linear_random.txt $O/log_linear_random_ft.txt $O/log_linear_ft.txt
