#!/bin/bash
# Strong starting models on labelled scrolls they never trained on, with the label-free loop (strong_test.py). -> outputs/scorer_loss/strong_test.txt
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
run() { $P code/scorer_loss/strong_test.py "$@" 2>&1 | grep -v "Warn\|warn" >> $S/strong_test.txt; }
run 0841 models/argus-v3/argus-v3.pth argus-v3
run 0841 models/ink9um/hybrid_3d2d-seed42/step-075000.pth ink9um
run 0009B models/ink9um/hybrid_3d2d-seed42/step-075000.pth ink9um
run 0841 outputs/scoring_eval/L3/ckpt/no0841_s0/step01200.pt weak-no0841
echo "done $(date +%H:%M)" >> $S/strong_test.txt
