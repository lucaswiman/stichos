#!/bin/bash
# Post-hoc weight averaging on existing runs of one Scroll 1 region. usage: swa_run.sh r1|r2
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; [ "$1" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
RUNS="i5_s0_cons i5_s1_cons i5_s2_cons i5_s3_cons pl_s0 pl_s1 i5_s0 i5_s1 i5_s2 i5_s3 pl_s0_i5w pl_s1_i5w pl_s0_i5wcons pl_s1_i5wcons i5_s0_consfib i5_s1_consfib"
for r in $RUNS; do [ -f $A/$r/step100.pt ] || continue
  [ -f $A/${r}_avg/step100.pt ] || $P code/scorer_loss/swa_posthoc.py $r
  [ -f $A/${r}_avg/eval.json ] || $P code/scorer_loss/a2_eval.py ${r}_avg --steps 0,100 > $A/eval_${r}_avg.txt 2>&1; echo "done $1 ${r}_avg $(date +%H:%M)"; done
