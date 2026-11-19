#!/bin/bash
# Second training stream for the bitter-lesson runs (bl_run.sh): the runs that do not hold a scroll out. main_plusS1_s0 is here because its
# first attempt died with a CUDA out-of-memory error while the GPU was oversubscribed.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; C=$PWD/outputs/scoring_eval/L3/cache; CK=outputs/scoring_eval/L3/ckpt; L=outputs/scorer_loss
tr() { tag=$1; shift; [ -f $CK/main$tag/step01200.pt ] || env "$@" $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed ${SEED:-0} --tag $tag > $L/bl_train$tag.txt 2>&1; [ -f $CK/main$tag/step01200.pt ] && echo "trained main$tag $(date +%H:%M)" || echo "FAILED main$tag $(date +%H:%M)"; }
SEED=0 tr _plusS1_s0 L3_EXTRA=$C/s1_r3to9
SEED=0 tr _S1only L3_ONLY_EXTRA=1 L3_EXTRA=$C/s1_r3to9
SEED=1 tr _plusS1_s1 L3_EXTRA=$C/s1_r3to9
