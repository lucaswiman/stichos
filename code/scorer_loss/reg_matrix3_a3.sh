#!/bin/bash
# Third batch on the three other scrolls: weight averaging (moving average, decay 0.9) for the two usable recipes. Resumable; waits for the second batch.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; O=outputs/scorer_loss/A3
while [ ! -f $O/i5cons_consfib_s1/metrics.json ]; do sleep 60; done
for seed in 0 1; do
  [ -f $O/i5cons_e_s$seed/metrics.json ] || A3_EMA=0.9 $P code/scorer_loss/a3_adapt.py --loss i5 --cons 3 --tag _e --seed $seed > $O/logs/i5cons_e_s$seed.txt 2>&1; echo "done a3 i5cons_e_s$seed $(date +%H:%M)"
  [ -f $O/pl_e_s$seed/metrics.json ] || A3_EMA=0.9 $P code/scorer_loss/a3_adapt.py --loss pl --tag _e --seed $seed > $O/logs/pl_e_s$seed.txt 2>&1; echo "done a3 pl_e_s$seed $(date +%H:%M)"
done
