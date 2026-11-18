#!/bin/bash
# usage: l3_pipe.sh NAME=CKPT ...  : infer then score each
cd /home/lucaswiman/personal/scrollprize
PY=".venv/bin/python -I"
for pr in "$@"; do n=${pr%%=*}; 
  $PY code/scoring_eval/l3_infer.py run "$pr" && $PY code/scoring_eval/l3_score.py $n
done
