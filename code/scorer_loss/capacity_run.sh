#!/bin/bash
# Is the plateau the capacity of the 35,073 adapted weights? (2026-11-19) Dense labels from the standard map on the whole left half
# (--loss oracle --nlet -1, the ceiling arm of the earlier "bitter-lesson" batch), adapting ALL 34.5M weights (A2_ALLW=1) at two learning
# rates, against the existing 35k-weight run (oracle_s0_nall). Trained on region 1 (and region 3 at 1e-4); scored on r1's untouched right
# half and on other regions. -> outputs/scorer_loss/capacity.txt
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
unset A2_REGION; for lr in 1e-4 3e-4; do arm=oracle_s0_allw${lr}_nall; [ -f $S/A2/$arm/step100.pt ] || A2_ALLW=1 $P code/scorer_loss/a2_adapt.py --loss oracle --nlet -1 --seed 0 --lr $lr --tag _allw$lr > $S/A2/train_$arm.txt 2>&1; echo "trained r1 $lr $(date +%H:%M)"; done
export A2_REGION=r3; arm=oracle_s0_allw1e-4_nall; [ -f $S/A2_r3/$arm/step100.pt ] || A2_ALLW=1 $P code/scorer_loss/a2_adapt.py --loss oracle --nlet -1 --seed 0 --lr 1e-4 --tag _allw1e-4 > $S/A2_r3/train_$arm.txt 2>&1; echo "trained r3 $(date +%H:%M)"
args="cap35k_r1=$S/A2/oracle_s0_nall/step100.pt capall1e4_r1=$S/A2/oracle_s0_allw1e-4_nall/step100.pt capall3e4_r1=$S/A2/oracle_s0_allw3e-4_nall/step100.pt cap35k_r3=$S/A2_r3/oracle_s0_nall/step100.pt capall1e4_r3=$S/A2_r3/oracle_s0_allw1e-4_nall/step100.pt"
for reg in r1 r3 r5 r8 r9 r2 r4; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac; if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/capacity.txt; echo "scored $reg $(date +%H:%M)"
done
