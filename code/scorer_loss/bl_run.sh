#!/bin/bash
# Bitter-lesson training runs (see bl_eval.py). Waits for the seven new Scroll 1 regions. Resumable.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; C=$PWD/outputs/scoring_eval/L3/cache; CK=outputs/scoring_eval/L3/ckpt; L=outputs/scorer_loss
while [ ! -f $L/pilot_r9/canon.npy ]; do sleep 60; done
[ -f $C/s1_r3to9_lab.npy ] || $P code/scorer_loss/s1_tiles.py s1_r3to9 r3 r4 r5 r6 r7 r8 r9 > $L/bl_tiles.txt 2>&1
[ -f $C/s1_all_lab.npy ] || $P code/scorer_loss/s1_tiles.py s1_all r1 r2 r3 r4 r5 r6 r7 r8 r9 >> $L/bl_tiles.txt 2>&1
tr() { tag=$1; shift; [ -f $CK/main$tag/step01200.pt ] || env "$@" $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed ${SEED:-0} --tag $tag > $L/bl_train$tag.txt 2>&1; echo "trained main$tag $(date +%H:%M)"; }
SEED=0 tr _plusS1_s0 L3_EXTRA=$C/s1_r3to9; mv -n $CK/main_plusS1_s0 $CK/main_plusS1_s0.tmp 2>/dev/null; mv -n $CK/main_plusS1_s0.tmp $CK/main_plusS1_s0 2>/dev/null
for X in 0814 0841 0009B; do SEED=0 tr _no${X} L3_EXCLUDE=$X; SEED=0 tr _no${X}_plusS1 L3_EXCLUDE=$X L3_EXTRA=$C/s1_all; done
SEED=0 tr _S1only L3_ONLY_EXTRA=1 L3_EXTRA=$C/s1_r3to9
SEED=1 tr _plusS1_s1 L3_EXTRA=$C/s1_r3to9
# names expected by bl_eval.py
for X in 0814 0841 0009B; do ln -sfn main_no${X} $CK/no${X}_s0; ln -sfn main_no${X}_plusS1 $CK/no${X}_plusS1_s0; done; ln -sfn main_S1only $CK/S1only_s0
$P code/scorer_loss/bl_eval.py > $L/bl_eval.txt 2>&1
