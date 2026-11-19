#!/bin/bash
# three starting points x two test splits; sequential (GPU is shared). usage: confirm_ceiling.sh
cd /home/lucaswiman/personal/scrollprize; O=outputs/scorer_loss/confirm_ceiling
for t in r1,r2 r4,r7; do
  for arm in random letter cleaner; do   # the three arms of one split run side by side
    f=$O/${arm}_${t//,/-}_s0.json
    [ -f $f ] || .venv/bin/python -I code/scorer_loss/confirm_ceiling.py $arm $t 1500 0 > $O/log_${arm}_${t//,/-}.txt 2>&1 &
  done; wait
  for arm in random letter cleaner; do echo "done $arm $t $(date +%H:%M)"; grep "^r" $O/log_${arm}_${t//,/-}.txt | cut -c1-260; done
done
