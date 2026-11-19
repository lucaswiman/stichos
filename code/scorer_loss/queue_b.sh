#!/bin/bash
# Queue behind the second anchored batch: normalised-gradient anchor on three regions, then the per-scroll-first-layer model and its evaluation.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
until grep -q "^done" $S/anch2_run_r1.out 2>/dev/null && grep -q "^done" $S/anch2_run_r2.out && grep -q "^done" $S/anch2_run_r7.out && grep -q "^done" $S/anch2_run_r3.out; do sleep 30; done
for reg in r1 r2 r7; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; arm=ls_s0_gradanchbal_foldA
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag foldA --tag _gradanchbal_foldA --lsctr 1 --lscert 0.3 --anch 1 --anchbal 1 > $A/train_$arm.txt 2>&1
  ANCH_TAG=_bal $P code/scorer_loss/anch_eval.py gradanchbal=$A/$arm/step100.pt 2>&1 | grep -v "Warn\|vv = " > $S/anch3_$reg.txt; echo "done bal $reg $(date +%H:%M)"
done
unset A2_REGION
$P code/scoring_eval/l3_train_stems.py > outputs/scoring_eval/L3/train_stems_s0.log 2>&1; echo "stems trained $(date +%H:%M)"
K=outputs/scoring_eval/L3/ckpt/stems_s0
code/scorer_loss/ckpt_eval.sh stemmean=$K/step01200_stemmean.pt stem0814=$K/step01200_stem0814.pt stem0841=$K/step01200_stem0841.pt stem0009B=$K/step01200_stem0009B.pt; echo "stems evaluated $(date +%H:%M)"
