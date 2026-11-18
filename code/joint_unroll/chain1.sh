#!/bin/sh
cd /home/lucaswiman/personal/scrollprize; PY=".venv/bin/python -I"; Cd=code/joint_unroll; O=outputs/joint_unroll/S1
while [ ! -f $O/maps/R3_t50.npy ] || [ ! -f $O/s11_table.md ]; do sleep 15; done
sleep 5
$PY $Cd/s12_analyze.py > $O/s12.log 2>&1
$PY $Cd/s13_analyze.py > $O/s13.log 2>&1
$PY $Cd/s14_select.py > $O/s14.log 2>&1
for c in real0 realinj null; do $PY $Cd/s16_run.py A $c > outputs/joint_unroll/S1_6/log_A_$c.txt 2>&1; done
