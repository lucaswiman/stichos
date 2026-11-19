#!/bin/bash
# Context-prediction pilot (user idea): label-free pretraining with per-scroll first layers, then the body learns ink through frozen first layers,
# then Scroll 1 is read with its own pretrained first layer. Control: the same with one shared first layer.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; K=outputs/scoring_eval/L3/ckpt
until grep -q "^done" $S/anch2_run_r1.out 2>/dev/null && grep -q "^done" $S/anch2_run_r2.out && grep -q "^done" $S/anch2_run_r7.out && grep -q "^done" $S/anch2_run_r3.out; do sleep 30; done
$P code/scoring_eval/ssl_ctx.py --steps 1000 > outputs/scoring_eval/L3/train_ssl_s0.log 2>&1; echo "pretext trained $(date +%H:%M)"
$P code/scoring_eval/l3_train_stems.py --init $K/ssl_s0/step01000.pt --freeze_stems --tag _ssl > outputs/scoring_eval/L3/train_stems_ssl_s0.log 2>&1; echo "ink stage trained $(date +%H:%M)"
code/scorer_loss/ckpt_eval.sh sslS1=$K/stems_ssl_s0/step01200_stemS1.pt sslmean=$K/stems_ssl_s0/step01200_stemmean.pt ssl0814=$K/stems_ssl_s0/step01200_stem0814.pt; echo "evaluated $(date +%H:%M)"
