#!/bin/bash
# Joint ink + context-prediction training (l3_train_joint.py): per-scroll first layers, then the one-shared-first-layer control; then their
# starting agreement on six Scroll 1 regions (ckpt_eval.sh -> outputs/scorer_loss/ckpt_eval.txt).
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; K=outputs/scoring_eval/L3/ckpt
$P code/scoring_eval/l3_train_joint.py > outputs/scoring_eval/L3/train_joint_s0.log 2>&1; echo "joint trained $(date +%H:%M)"
code/scorer_loss/ckpt_eval.sh jointS1=$K/joint_s0/step01200_stemS1.pt jointmean=$K/joint_s0/step01200_stemmean.pt; echo "joint evaluated $(date +%H:%M)"
$P code/scoring_eval/l3_train_joint.py --shared_stem --tag _shared > outputs/scoring_eval/L3/train_joint_shared_s0.log 2>&1; echo "shared trained $(date +%H:%M)"
code/scorer_loss/ckpt_eval.sh jointshared=$K/joint_shared_s0/step01200_stemS1.pt; echo "shared evaluated $(date +%H:%M)"
