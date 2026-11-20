#!/bin/bash
# Maps of the baseline, the independent models and the adapted argus checkpoints (section 34: lr 1e-4 arms, three lr 1e-3 checkpoints) on the
# label grid of PHerc. 1447 w058 / w060 (data/pherc1447_ymn_*, argus1447_labels_prep.py), for scoring against the refined labels (2026-11-20).
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; B=models/argus-v3/argus-v3.pth; L=$S/argus1447_labels_maps.txt
a="argus=ckpt:$B argus:rev=ckpt:$B tequila=ckpt:models/tequila/production/four_scrolls_scan_transfer_seed42.pth ink9um=ckpt:models/ink9um/hybrid_3d2d-seed42/step-075000.pth"
for arm in reinforce extend null; do for st in 050 100 150; do a="$a lr4${arm}0_$st=$S/pool/a1447lr4_${arm}_s0/step$st.pt"; done; done
a="$a extend1_050=$S/pool/a1447_extend_s1/step050.pt reinforce1_150=$S/pool/a1447_reinforce_s1/step150.pt null0_050=$S/pool/a1447_null_s0/step050.pt"
echo "start $(date +%H:%M)" > $L
SCAN_BASE=$B SCAN_MINV=0.9 $P code/unread/unread_scan.py data/pherc1447_ymn_w058,data/pherc1447_ymn_w060 $a 2>&1 | grep -v -i "warn" >> $L; echo "done $(date +%H:%M)" >> $L
