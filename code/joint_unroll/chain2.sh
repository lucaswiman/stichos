#!/bin/sh
cd /home/lucaswiman/personal/scrollprize; PY=".venv/bin/python -I"
for rc in "A real0" "A null" "B real0" "B null" "A realinj" "B realinj"; do set -- $rc; $PY code/joint_unroll/s16_run.py $1 $2 --minutes 20 > outputs/joint_unroll/S1_6/log_$1_$2.txt 2>&1; done
$PY code/joint_unroll/s16_run.py A realinj --minutes 20 --task_scale 0 --tag _regonly > outputs/joint_unroll/S1_6/log_A_realinj_regonly.txt 2>&1
