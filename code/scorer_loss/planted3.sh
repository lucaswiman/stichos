#!/bin/bash
# third planted batch: ink planted with the measured depth profile, alone and with the three ways of handling real ink in the noise
cd /home/lucaswiman/personal/scrollprize; O=outputs/scorer_loss/planted
run() { name=$1; shift; env "$@" .venv/bin/python -I code/scorer_loss/planted.py letter r1,r2 others 1500 0 > $O/log3_$name.txt 2>&1; echo "done $name $(date +%H:%M)"; grep "stroke AUROC\|^r" $O/log3_$name.txt | cut -c1-230; }
run depth PL_MODEL=depth & run depth_scr PL_MODEL=depth PL_SCR=1 & run depth_pu PL_MODEL=depth PL_PU=0.12 & run depth_ign PL_MODEL=depth PL_IGN=1 & wait
