#!/bin/bash
# Starting agreement on Scroll 1 regions for alternative starting models (A2_CKPT). usage: ckpt_eval.sh NAME=CKPT [NAME=CKPT ...]
# -> outputs/scorer_loss/ckpt_eval.txt  (one line per model and region)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
for a in "$@"; do name=${a%%=*}; ck=${a#*=}
  for reg in r1 r2 r3 r4 r6 r7; do
    if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
    A2_CKPT=$ck APPLY_TAG=_ck_$name $P code/scorer_loss/apply_weights.py 2>&1 | grep "start agreement" | sed "s/^/$name /" >> $S/ckpt_eval.txt
  done
done
