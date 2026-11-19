#!/bin/bash
# second planted batch: how real ink is imitated (mult), and three ways to deal with real ink inside the borrowed noise
cd /home/lucaswiman/personal/scrollprize; O=outputs/scorer_loss/planted
run() { name=$1; shift; env "$@" .venv/bin/python -I code/scorer_loss/planted.py letter r1,r2 others 1500 0 > $O/log2_$name.txt 2>&1; echo "done $name $(date +%H:%M)"; grep "stroke AUROC\|^r" $O/log2_$name.txt | cut -c1-230; }
run mult PL_MODEL=mult & run mult_scr PL_MODEL=mult PL_SCR=1 & run mult_pu PL_MODEL=mult PL_PU=0.12 & run mult_ign PL_MODEL=mult PL_IGN=1 & wait
