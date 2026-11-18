#!/bin/bash
# CPU scoring of finished E6 maps as they appear (GPU left to inference). stops when k7_tta scored.
cd /home/lucaswiman/personal/scrollprize; O=outputs/scoring_eval/E6
while [ ! -f $O/scores/k7_tta.pkl ]; do
  for f in $O/maps/*.npy; do
    n=$(basename $f .npy)
    if [ ! -f $O/scores/$n.pkl ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 15 ]; then
      E6_DEV=cpu OMP_NUM_THREADS=6 .venv/bin/python -I code/scoring_eval/e6_score.py $n 2>&1 | grep -vi warn
    fi
  done; sleep 20
done
