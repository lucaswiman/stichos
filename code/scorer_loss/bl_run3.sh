#!/bin/bash
# Third pass for the bitter-lesson runs: after bl_run2.sh exits, retrain whatever failed (CUDA out-of-memory at start-up under GPU contention),
# retrying, then wait for bl_run.sh and rerun the evaluation (bl_eval.py caches finished rows).
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; C=$PWD/outputs/scoring_eval/L3/cache; CK=outputs/scoring_eval/L3/ckpt; L=outputs/scorer_loss
while kill -0 $1 2>/dev/null; do sleep 30; done
tr() { tag=$1; shift; for try in 1 2 3 4 5 6; do [ -f $CK/main$tag/step01200.pt ] && break; env "$@" $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed ${SEED:-0} --tag $tag > $L/bl_train$tag.txt 2>&1; [ -f $CK/main$tag/step01200.pt ] || sleep 120; done; [ -f $CK/main$tag/step01200.pt ] && echo "trained main$tag $(date +%H:%M)" || echo "FAILED main$tag $(date +%H:%M)"; }
SEED=0 tr _plusS1_s0 L3_EXTRA=$C/s1_r3to9
SEED=1 tr _plusS1_s1 L3_EXTRA=$C/s1_r3to9
while kill -0 $2 2>/dev/null; do sleep 30; done
for X in 0814 0841 0009B; do ln -sfn main_no${X} $CK/no${X}_s0; ln -sfn main_no${X}_plusS1 $CK/no${X}_plusS1_s0; done; ln -sfn main_S1only $CK/S1only_s0
$P code/scorer_loss/bl_eval.py > $L/bl_eval.txt 2>&1; echo "evaluated $(date +%H:%M)"
