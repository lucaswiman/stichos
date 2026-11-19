#!/bin/bash
# Third batch: stabilisers and the patch-versus-gestalt rule, each one change from "Idea 5 gradient + coarse agreement". usage: reg_matrix3.sh r1|r2  (resumable; two seeds)
#   _cons_e     the base recipe again, also saving an exponential moving average of the weights (decay 0.9) as run ..._ema
#   _cons_n4    gradient averaged over 4 frames per step
#   _cons_lr3   learning rate 3e-4 instead of 1e-3 (plus the moving average)
#   _cons_gest  1.5 cm frames; ascend the lesser of the Idea 5 (1 cm crops) and gestalt (whole frame) improvements
#   _cons_eqv   plus agreement between the map and the map of a turned / mirrored copy of the same CT
#   _cons_same  coarse-agreement anchor = starting model through the same tiling
#   pplf        pseudo-labels filtered by the handwriting cleaner (plug-and-play form)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
while [ ! -f $A/i5_s1_consfib_avg/eval.json ]; do sleep 30; done      # after the post-hoc averaging evaluations on this region
V=("--loss i5 --cons 3 --ema 0.9 --tag _cons_e" "--loss i5 --cons 3 --nfr 4 --tag _cons_n4" "--loss i5 --cons 3 --lr 3e-4 --ema 0.9 --tag _cons_lr3" "--loss i5 --cons 3 --gest 0.5 --tag _cons_gest" "--loss i5 --cons 3 --eqv 1 --tag _cons_eqv" "--loss i5 --cons 3 --same --tag _cons_same" "--loss pplf")
N=(i5_sS_cons_e i5_sS_cons_n4 i5_sS_cons_lr3 i5_sS_cons_gest i5_sS_cons_eqv i5_sS_cons_same pplf_sS)
for i in 0 1 2 3 4 5 6; do for seed in 0 1; do arm=${N[$i]/S/$seed}
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py ${V[$i]} --seed $seed > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e > $A/eval_$e.txt 2>&1; done; echo "done $T $arm $(date +%H:%M)"; done; done
