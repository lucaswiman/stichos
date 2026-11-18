#!/bin/bash
# usage: run_ablation.sh "name|args" "name|args" ...   (runs 2 at a time)
PY=/home/lucaswiman/personal/scrollprize/.venv/bin/python
T=/home/lucaswiman/personal/scrollprize/code/greek_htr/train.py
R=/home/lucaswiman/personal/scrollprize/outputs/greek_htr/runs
mkdir -p $R; cd /tmp
run() { IFS='|' read name a <<< "$1"; $PY -I $T --out $R/$name $a > $R/$name.log 2>&1; echo "DONE $name rc=$?"; }
while [ $# -gt 0 ]; do
  run "$1" & p1=$!; shift
  if [ $# -gt 0 ]; then run "$1" & shift; fi
  wait
done
echo ALLDONE
