#!/bin/bash
# Regulariser variants on one testbed. usage: reg_matrix.sh r1|r2|a3   (resumable; two seeds per variant)
#   pl + spec          pseudo-labels + spectral term (less speckle-scale, more stroke-scale structure)
#   i5 + cons + spec   Idea 5 gradient + coarse agreement + spectral term
#   pl + i5w           pseudo-labels + 0.3 x Idea 5 gradient (handwriting prior as an auxiliary term)
#   spec + cons only   no handwriting model and no pseudo-labels: spectral term + coarse agreement
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1
V=("--loss pl --spec 3 --tag _spec" "--loss i5 --cons 3 --spec 3 --tag _consspec" "--loss pl --i5w 0.3 --tag _i5w" "--loss spec --spec 3 --cons 3 --tag _only")
if [ "$T" = a3 ]; then
  N=(pl_spec i5cons_consspec pl_i5w spec_only)
  for i in 0 1 2 3; do for seed in 0 1; do run=${N[$i]}_s$seed
    [ -f outputs/scorer_loss/A3/$run/metrics.json ] || $P code/scorer_loss/a3_adapt.py ${V[$i]} --seed $seed > outputs/scorer_loss/A3/logs/$run.txt 2>&1; echo "done a3 $run $(date +%H:%M)"; done; done
else
  [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
  N=(pl_sS_spec i5_sS_consspec pl_sS_i5w spec_sS_only)
  for i in 0 1 2 3; do for seed in 0 1; do arm=${N[$i]/S/$seed}
    [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py ${V[$i]} --seed $seed > $A/train_$arm.txt 2>&1
    [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done $T $arm $(date +%H:%M)"; done; done
fi
