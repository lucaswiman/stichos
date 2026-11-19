#!/bin/bash
# Second batch of regulariser variants on one testbed. usage: reg_matrix2.sh r1|r2|a3   (resumable; two seeds per variant)
#   pl + 0.3 i5 + cons   pseudo-labels + small Idea 5 gradient, anchored by coarse agreement
#   pl + tv              pseudo-labels + total-variation penalty (edge-preserving smoothness)
#   i5 + cons + fib      Idea 5 gradient + coarse agreement + penalty on fibre-scale (40-67 um) structure
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1
V=("--loss pl --i5w 0.3 --cons 3 --tag _i5wcons" "--loss pl --tv 1 --tag _tv" "--loss i5 --cons 3 --fib 1 --tag _consfib")
if [ "$T" = a3 ]; then
  while [ ! -f outputs/scorer_loss/A3/spec_only_s1/metrics.json ]; do sleep 30; done      # wait for the first batch on this testbed
  N=(pl_i5wcons i5cons_tv_UNUSED i5cons_consfib); N[1]=pl_tv
  for i in 0 1 2; do for seed in 0 1; do run=${N[$i]}_s$seed
    [ -f outputs/scorer_loss/A3/$run/metrics.json ] || $P code/scorer_loss/a3_adapt.py ${V[$i]} --seed $seed > outputs/scorer_loss/A3/logs/$run.txt 2>&1; echo "done a3 $run $(date +%H:%M)"; done; done
else
  [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
  while [ ! -f $A/spec_s1_only/eval.json ]; do sleep 30; done
  N=(pl_sS_i5wcons pl_sS_tv i5_sS_consfib)
  for i in 0 1 2; do for seed in 0 1; do arm=${N[$i]/S/$seed}
    [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py ${V[$i]} --seed $seed > $A/train_$arm.txt 2>&1
    [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done $T $arm $(date +%H:%M)"; done; done
fi
