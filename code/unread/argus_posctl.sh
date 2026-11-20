#!/bin/bash
# Positive control for section 34 (2026-11-20): start from HANDICAPPED argus-v3 (argus_posctl_prep.py: noise scale 0.7 on the 35k adapted
# weights) and adapt on section p1 of wrap w058, where the original argus finds letters. Judge on held-out wrap w062 against the original
# argus map (answer key). Arms: extend (--gate 1 --and 0), reinforce (--gate 0.5 --and 0.5), null (extend on depth-reversed p1r),
# ceiling (NOT label-free: --reflab, the original argus map of p1 as labels: what this adaptation can recover at best).
# lr 1e-4 (the rate that kept maps intact in the follow-up), 150 steps, checkpoints 50/100/150, seed 0.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; export A2_CKPT=$S/posctl/handicap.pt; L=$S/argus_posctl.txt
run() { arm=$1; case $arm in reinforce) ex="--gate 0.5 --and 0.5"; regs=p1;; extend) ex="--gate 1.0 --and 0"; regs=p1;; null) ex="--gate 1.0 --and 0"; regs=p1r;; ceiling) ex="--gate 1.0 --and 0 --reflab"; regs=p1;; esac
  [ -f $S/pool/posctl_${arm}/step150.pt ] || $P code/scorer_loss/pool_trace.py --tag posctl_${arm} --regions $regs --full --steps 150 --ck 50,100,150 --fold foldA $ex --seed 0 --lr 1e-4 > $S/pool_posctl_${arm}.log 2>&1; }
maps() { a=""; for arm in "$@"; do for st in 050 100 150; do a="$a pc${arm}_$st=$S/pool/posctl_${arm}/step$st.pt"; done; a="$a pc${arm}_150:rev=$S/pool/posctl_${arm}/step150.pt"; done
  SCAN_BASE=$A2_CKPT SCAN_MINV=0.9 $P code/unread/unread_scan.py data/pherc1447_w062 $a 2>&1 | grep -v -i "warn" >> $L; }
echo "start $(date +%H:%M)" > $L
run extend & run null & run ceiling & wait; echo "trained 3 $(date +%H:%M)" >> $L
run reinforce & 
SCAN_BASE=$A2_CKPT SCAN_MINV=0.9 $P code/unread/unread_scan.py data/pherc1447_w062 pchc=ckpt:$A2_CKPT pchc:rev=ckpt:$A2_CKPT 2>&1 | grep -v -i "warn" >> $L
maps extend null ceiling; wait; echo "trained 4 $(date +%H:%M)" >> $L; maps reinforce; echo "done $(date +%H:%M)" >> $L
