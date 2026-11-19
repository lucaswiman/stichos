#!/bin/bash
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I code/scorer_loss/a3_adapt.py"
L=outputs/scorer_loss/A3/logs; mkdir -p $L
for s in 0 1 2 3; do [ -f outputs/scorer_loss/A3/i5cons_s$s/metrics.json ] || $P --loss i5 --cons 3 --seed $s > $L/i5cons_s$s.log 2>&1; done
for s in 0 1; do [ -f outputs/scorer_loss/A3/pl_s$s/metrics.json ] || $P --loss pl --seed $s > $L/pl_s$s.log 2>&1; done
for s in 0 1; do [ -f outputs/scorer_loss/A3/i5_s$s/metrics.json ] || $P --loss i5 --seed $s > $L/i5_s$s.log 2>&1; done
[ -f outputs/scorer_loss/A3/i5cons_null_s0/metrics.json ] || $P --loss i5 --cons 3 --null --seed 0 > $L/i5cons_null_s0.log 2>&1
echo ALLDONE > $L/done
