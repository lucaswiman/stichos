#!/bin/bash
# Follow-up (2026-11-20): same as argus1447_adapt.sh but lr 1e-4 (10x lower; 1e-3 collapsed every arm by step 50), seed 0 only.
# Adapt argus-v3 on PHerc1447 wraps w058+w060 (sections x1-x4) by label-free letter tracing; judge on held-out wrap w062 (2026-11-20).
# arms: reinforce (--gate 0.5 --and 0.5: dense frames, traced ink only where argus agrees), extend (--gate 1 --and 0: all frames, traced ink
# anywhere), null (extend on the depth-reversed sections x1r-x4r: no ink signal). 2 seeds, 150 steps, checkpoints 50/100/150.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; export A2_CKPT=models/argus-v3/argus-v3.pth; L=$S/argus1447_adapt_lr4.txt
run() { arm=$1; sd=$2; case $arm in reinforce) ex="--gate 0.5 --and 0.5"; regs=x1,x2,x3,x4;; extend) ex="--gate 1.0 --and 0"; regs=x1,x2,x3,x4;; null) ex="--gate 1.0 --and 0"; regs=x1r,x2r,x3r,x4r;; esac
  [ -f $S/pool/a1447lr4_${arm}_s$sd/step150.pt ] || $P code/scorer_loss/pool_trace.py --tag a1447lr4_${arm}_s$sd --regions $regs --full --steps 150 --ck 50,100,150 --fold foldA $ex --seed $sd --lr 1e-4 > $S/pool_a1447lr4_${arm}_s$sd.log 2>&1; }
echo "start $(date +%H:%M)" > $L
run reinforce 0 & run extend 0 & run null 0 & wait; echo "trained $(date +%H:%M)" >> $L
a=""; for arm in reinforce extend null; do for sd in 0; do for st in 050 100 150; do a="$a lr4${arm}${sd}_$st=$S/pool/a1447lr4_${arm}_s$sd/step$st.pt"; done; a="$a lr4${arm}${sd}_150:rev=$S/pool/a1447lr4_${arm}_s$sd/step150.pt"; done; done
SCAN_BASE=$A2_CKPT SCAN_MINV=0.9 $P code/unread/unread_scan.py data/pherc1447_w062 $a 2>&1 | grep -v -i "warn" >> $L; echo "done $(date +%H:%M)" >> $L
